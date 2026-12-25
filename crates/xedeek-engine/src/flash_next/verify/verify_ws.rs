//! Standalone lazy `VerifyWorkspace` (`0 B` VRAM when unused) for `M=1..8`
//! speculative verification, device-side hot MoE batch grouping, and GDN/QSA/PLE rollback.

use xedeek_l0::{
    AttnKernels, DeviceBuffer, Event, EventPool, GdnKernels, GdnRestoreReplay36lParams,
};

use crate::flash_next::decode::moe::{run_flash_moe_step, FlashMoeRoutes};
use crate::flash_next::loader::experts::{execute_expert_swap, ExpertSwapMode};
use crate::flash_next::model_types::{BatchDecodeScratch, LayerDeviceWeights, LoadedModel};
use crate::flash_next::prep::budget::{MAX_FUSED_VERIFY_M, MAX_VERIFY_M};
use crate::flash_next::runtime_ops::ensure_kv_backing_for_range_slot;
use crate::flash_next::runtime_ple_lm::{readout_batch_lm, BatchLmOut};
use crate::moe::VerifyRouteBuffer;
pub use crate::moe::GPU_VERIFY_TOPK;
use crate::EngineError;

struct GdnReplayBuffers {
    conv_snap: DeviceBuffer,
    replay_qkv: DeviceBuffer,
    replay_a: DeviceBuffer,
    replay_b: DeviceBuffer,
    replay_ptrs: DeviceBuffer,
}

struct VerifyGpuBuffers {
    gdn_replay: Option<GdnReplayBuffers>,
    d_qsa_k_idx_snap: Option<DeviceBuffer>,
    d_qsa_replay_qk: Option<DeviceBuffer>,
    d_ple_conv_hist_snap: Option<DeviceBuffer>,
    batch_moe: BatchDecodeScratch,
    ev_gdn_src_ready: Event,
    ev_gdn_snap_stages: [Event; 3],
}

/// Active GDN state rollback strategy for the current speculative verify step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GdnVerifyMode {
    /// Standard BCS full snapshot (`conv_all` + `rec_all`) and in-place forward + replay.
    Standard,
    /// Zero-copy `M=2` ping-pong (`S_cur -> S_1`, `S_spec -> S_2`; 0 bytes copied on snapshot/accept/reject).
    PingPongM2,
    /// Out-of-place `M=3..4` ping-pong (`S_cur` untouched `S_0`, `S_spec -> S_m`; snapshots tiny `conv_all`
    /// only, skipping the 90 MiB `rec_all` BCS copy; O(1) flip on full accept, single replay on partial accept).
    PingPongBatched,
}

impl GdnVerifyMode {
    #[must_use]
    pub(crate) const fn select(num_gdn: usize, m: usize) -> Self {
        if num_gdn == 0 {
            Self::Standard
        } else if m == 2 {
            Self::PingPongM2
        } else if m == 3 || m == 4 {
            Self::PingPongBatched
        } else {
            Self::Standard
        }
    }
}

/// Returns whether `m` is eligible for `M=1..4` fused verify epilogues (`attn_hc`, `ab_conv1d`, `shared_gu`, `shared_dn`).
#[must_use]
pub(crate) const fn supports_fused_verify_m1_4(m: usize) -> bool {
    m >= 1 && m <= MAX_FUSED_VERIFY_M
}

#[derive(Default)]
struct VerifyQsaSnap {
    first_blk: usize,
    num_blks: usize,
    replayed: bool,
    straddled_migration: bool,
}

/// Standalone lazy workspace for speculative batch verification and rollback.
///
/// Allocates `0 B` VRAM until [`VerifyWorkspace::ensure_allocated`] is called.
pub struct VerifyWorkspace {
    gpu: Option<VerifyGpuBuffers>,
    tok_hist_snap: [i32; 2],
    last_verify_tokens: [i32; MAX_VERIFY_M],
    last_verify_pos_start: usize,
    last_verify_m: usize,
    qsa_snap: VerifyQsaSnap,
    verify_routes: VerifyRouteBuffer,
    gdn_snap_stage_pending: [bool; 3],
    gdn_snap_mid_layer: usize,
    promo_ev_pending: bool,
    last_verify_gdn_mode: GdnVerifyMode,
}

impl Default for VerifyWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifyWorkspace {
    /// Creates an empty `VerifyWorkspace` consuming `0 B` VRAM.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gpu: None,
            tok_hist_snap: [0, 0],
            last_verify_tokens: [0; MAX_VERIFY_M],
            last_verify_pos_start: 0,
            last_verify_m: 0,
            qsa_snap: VerifyQsaSnap {
                first_blk: 0,
                num_blks: 0,
                replayed: false,
                straddled_migration: false,
            },
            verify_routes: VerifyRouteBuffer::empty(),
            gdn_snap_stage_pending: [false; 3],
            gdn_snap_mid_layer: 0,
            promo_ev_pending: false,
            last_verify_gdn_mode: GdnVerifyMode::Standard,
        }
    }

    fn gpu(&self) -> Result<&VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))
    }

    fn gpu_mut(&mut self) -> Result<&mut VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))
    }

    /// Lazily allocates GPU/pinned verify & rollback buffers on first use.
    pub fn ensure_allocated(&mut self, model: &mut LoadedModel) -> Result<(), EngineError> {
        if self.gpu.is_some() {
            return Ok(());
        }
        model.ensure_gdn_rec_alt()?;
        let (ctx, cfg, num_gdn, n_qsa) = (
            model.runtime.context().clone(),
            model.config,
            model.num_gdn_layers,
            model.kv_layers.len(),
        );
        let alloc = |n| DeviceBuffer::alloc_aligned(&ctx, n);
        let gdn_replay = (num_gdn > 0)
            .then(|| -> Result<_, EngineError> {
                let (qkv, vh) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_num_v_heads as usize);
                let ptrs: Vec<u8> = model
                    .layers
                    .iter()
                    .filter_map(LayerDeviceWeights::gdn)
                    .flat_map(|g| [g.conv_w.addr, g.a_log.addr, g.dt_bias.addr])
                    .flat_map(u64::to_le_bytes)
                    .collect();
                Ok(GdnReplayBuffers {
                    conv_snap: alloc(num_gdn * 8 * qkv)?,
                    replay_qkv: alloc(num_gdn * MAX_VERIFY_M * qkv * 2)?,
                    replay_a: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                    replay_b: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                    replay_ptrs: crate::causal_target::upload_buf(
                        &ctx,
                        model.runtime.compute()?,
                        &ptrs,
                    )?,
                })
            })
            .transpose()?;
        let (d_qsa_k_idx_snap, d_qsa_replay_qk) =
            if n_qsa > 0 && cfg.qsa_indexer_heads > 0 && cfg.qsa_indexer_head_dim > 0 {
                let (hd, qkd) = (
                    cfg.qsa_indexer_head_dim as usize,
                    ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize,
                );
                (
                    Some(alloc(n_qsa * MAX_VERIFY_M * hd * 4)?),
                    Some(alloc(n_qsa * MAX_VERIFY_M * qkd * 2)?),
                )
            } else {
                (None, None)
            };
        let sp = EventPool::new(&ctx, 4)?;
        self.verify_routes.ensure_layers(model.layers.len());
        self.gpu = Some(VerifyGpuBuffers {
            gdn_replay,
            d_qsa_k_idx_snap,
            d_qsa_replay_qk,
            d_ple_conv_hist_snap: model
                .ple
                .is_some()
                .then(|| alloc(160 * cfg.hidden_size as usize))
                .transpose()?,
            batch_moe: BatchDecodeScratch::alloc(&ctx, MAX_VERIFY_M * GPU_VERIFY_TOPK * 4)?,
            ev_gdn_src_ready: sp.create_event()?,
            ev_gdn_snap_stages: [sp.create_event()?, sp.create_event()?, sp.create_event()?],
        });
        Ok(())
    }

    /// Returns the active GDN rollback mode for the current verify step.
    #[must_use]
    pub(crate) const fn gdn_verify_mode(&self) -> GdnVerifyMode {
        self.last_verify_gdn_mode
    }

    fn replay_gdn_layers(
        &self,
        model: &mut LoadedModel,
        rec_src: u64,
        rec_dst: u64,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let Some(gdn) = self.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let list = model.runtime.compute()?;
        GdnKernels::new(&model.catalog).gdn_restore_and_replay_36l(
            list,
            &GdnRestoreReplay36lParams {
                conv_snap: gdn.conv_snap.device_addr(),
                rec_snap: rec_src,
                conv_base: model.slots[0].gdn_conv_all.addr,
                rec_base: rec_dst,
                replay_qkv: gdn.replay_qkv.device_addr(),
                replay_a: gdn.replay_a.device_addr(),
                replay_b: gdn.replay_b.device_addr(),
                d_layer_weights: gdn.replay_ptrs.device_addr(),
                n_valid: n_valid as i32,
                replay_max_m: MAX_VERIFY_M as i32,
                pos_start: self.last_verify_pos_start as i32,
                num_v_heads: model.config.gdn_num_v_heads as i32,
                eps: model.config.rms_norm_eps,
                ..Default::default()
            },
            model.num_gdn_layers as i32,
            model.config.gdn_num_k_heads as i32,
            None,
            &[],
        )?;
        Ok(())
    }

    pub(crate) fn commit_verify(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let gdn_mode = self.last_verify_gdn_mode;
        if n_valid > self.last_verify_m || (gdn_mode == GdnVerifyMode::PingPongM2 && n_valid == 0) {
            return Err(EngineError::Runtime(format!(
                "commit_verify invalid n_valid={n_valid} (m={}, mode={gdn_mode:?})",
                self.last_verify_m
            )));
        }
        self.record_committed_routes(model, n_valid)?;
        self.last_verify_gdn_mode = GdnVerifyMode::Standard;
        if n_valid == self.last_verify_m {
            if gdn_mode != GdnVerifyMode::Standard {
                model.gdn_rec_swapped = !model.gdn_rec_swapped;
            }
            self.qsa_snap.straddled_migration = false;
            return Ok(());
        }
        if gdn_mode == GdnVerifyMode::PingPongBatched && model.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(model, 0)?;
            let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(0)?;
            if let Some(gdn) = self.gpu()?.gdn_replay.as_ref() {
                if n_valid == 0 {
                    let nb = model.num_gdn_layers * 8 * model.config.gdn_qkv_dim() as usize;
                    let list = model.runtime.compute()?;
                    model.slots[0].gdn_conv_all.copy_d2d_from_buf(
                        &mut model.state_arena,
                        list,
                        &gdn.conv_snap,
                        0,
                        nb,
                        None,
                        &[],
                    )?;
                } else {
                    self.replay_gdn_layers(model, s_cur, s_spec, n_valid)?;
                    model.gdn_rec_swapped = !model.gdn_rec_swapped;
                }
            }
        }
        self.restore_states(model, n_valid, gdn_mode != GdnVerifyMode::Standard)
    }

    pub(crate) fn prepare_kv_backing(
        &mut self,
        model: &mut LoadedModel,
        pos_start: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let straddles_sparse_cap = model.slots[0]
            .host_sparse_kv
            .as_ref()
            .is_some_and(|h| !h.migrated)
            && pos_start < model.qsa_vram_cap_tokens
            && (pos_start + m) > model.qsa_vram_cap_tokens;
        ensure_kv_backing_for_range_slot(model, 0, pos_start, m)?;
        if straddles_sparse_cap {
            self.qsa_snap.straddled_migration = true;
        }
        Ok(if straddles_sparse_cap {
            model.qsa_vram_cap_tokens - pos_start
        } else {
            0
        })
    }

    pub(crate) fn gdn_replay_targets(
        &mut self,
        model: &LoadedModel,
        gdn_idx: usize,
        replay_row: Option<usize>,
        m: usize,
    ) -> Result<(Option<xedeek_l0::DevBufMut<'_, u16>>, u64, u64), EngineError> {
        let Some(row) = replay_row else {
            return Ok((None, model.ws.gdn_a.addr, model.ws.gdn_b.addr));
        };
        let (gdn_qkv, gdn_vh) = (
            model.config.gdn_qkv_dim() as usize,
            model.config.gdn_num_v_heads as usize,
        );
        let gdn = self
            .gpu_mut()?
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
        let base = gdn_idx * MAX_VERIFY_M + row;
        let qkv_buf = gdn
            .replay_qkv
            .typed_subslice_mut::<u16>(base * gdn_qkv * 2, m * gdn_qkv)?;
        Ok((
            Some(qkv_buf),
            gdn.replay_a.device_addr() + (base * gdn_vh * 2) as u64,
            gdn.replay_b.device_addr() + (base * gdn_vh * 2) as u64,
        ))
    }

    pub(crate) fn qsa_idx_qk_replay_dst(
        &mut self,
        model: &LoadedModel,
        qsa_idx: usize,
        has_idx: bool,
        replay_row: usize,
        m: usize,
    ) -> Result<Option<xedeek_l0::DevBufMut<'_, u16>>, EngineError> {
        if !has_idx {
            return Ok(None);
        }
        let idx_qk_dim =
            ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
        let Some(rqk) = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?
            .d_qsa_replay_qk
            .as_mut()
        else {
            return Ok(None);
        };
        let off = (qsa_idx * MAX_VERIFY_M + replay_row) * idx_qk_dim * 2;
        self.qsa_snap.replayed = true;
        Ok(Some(rqk.typed_subslice_mut::<u16>(off, m * idx_qk_dim)?))
    }

    pub(crate) fn readout_lm_head(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        record_metrics: bool,
        t_lm: std::time::Instant,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let scratch = &mut self.gpu_mut()?.batch_moe;
        readout_batch_lm(model, scratch, m, record_metrics, t_lm, out)
    }

    pub(crate) fn run_moe_verify_batch(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
        replay_row: usize,
    ) -> Result<(), EngineError> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninitialized".into()))?;
        let routes = FlashMoeRoutes::Verify(self.verify_routes.slice_mut(layer, replay_row, m));
        // The grouped down projection rounds intermediate results differently at M=1.
        if m == 1 {
            // Order slot reads after the previous round's copy-queue promotion.
            if std::mem::take(&mut self.promo_ev_pending) {
                model
                    .runtime
                    .compute()?
                    .barrier(None, &[&model.staging.ev_promo])?;
            }
            return run_flash_moe_step(model, layer, 1, None, None, routes);
        }
        run_flash_moe_step(
            model,
            layer,
            m,
            Some(&mut gpu.batch_moe),
            Some(&mut self.promo_ev_pending),
            routes,
        )
    }

    pub(crate) fn wait_pending_promo(
        &mut self,
        model: &mut LoadedModel,
    ) -> Result<(), EngineError> {
        if self.promo_ev_pending {
            model.staging.ev_promo.wait()?;
            self.promo_ev_pending = false;
        }
        Ok(())
    }

    /// Waits on the staged BCS GDN snapshot covering `gdn_idx` before Layer `gdn_idx` mutates GDN state.
    pub fn wait_gdn_snapshot_for_layer(
        &mut self,
        model: &mut LoadedModel,
        gdn_idx: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = self.gpu.as_ref() else {
            return Ok(());
        };
        let stages = [true, gdn_idx >= 1, gdn_idx >= self.gdn_snap_mid_layer];
        for (s, need) in stages.into_iter().enumerate() {
            if need && self.gdn_snap_stage_pending[s] {
                self.gdn_snap_stage_pending[s] = false;
                model
                    .runtime
                    .compute()?
                    .barrier(None, &[&g.ev_gdn_snap_stages[s]])?;
            }
        }
        Ok(())
    }

    fn snapshot_gdn_state(
        &mut self,
        model: &mut LoadedModel,
        gdn_mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let num_gdn = model.num_gdn_layers;
        if !matches!(
            gdn_mode,
            GdnVerifyMode::PingPongBatched | GdnVerifyMode::Standard
        ) || num_gdn == 0
        {
            return Ok(());
        }
        let full_rec = gdn_mode == GdnVerifyMode::Standard;
        if full_rec {
            model.sync_gdn_rec_to_primary()?;
        }
        let (conv_lb, rec_lb) = (
            8 * model.config.gdn_qkv_dim() as usize,
            model.gdn_rec_layer_bytes,
        );
        let mid = if num_gdn > 2 {
            (num_gdn / 4).clamp(2, num_gdn)
        } else {
            num_gdn
        };
        self.gdn_snap_mid_layer = mid;
        let mut pending = [true, false, false];
        let g = self.gpu_mut()?;
        g.ev_gdn_src_ready.reset()?;
        model
            .runtime
            .compute()?
            .barrier(Some(&g.ev_gdn_src_ready), &[])?;
        let (gc, gr) = (model.slots[0].gdn_conv_all, model.slots[0].gdn_rec_all);
        let gdn = g
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
        let copy = model.runtime.copy()?;
        g.ev_gdn_snap_stages[0].reset()?;
        copy.copy_d2d_at(
            &mut gdn.conv_snap,
            0,
            model.state_arena.slab(gc.alloc.slab_idx)?,
            gc.alloc.offset + gc.inner_off,
            num_gdn * conv_lb,
            (!full_rec).then_some(&g.ev_gdn_snap_stages[0]),
            &[&g.ev_gdn_src_ready],
        )?;
        if full_rec {
            let (rec_slab, rec_off) = (
                model.state_arena.slab(gr.alloc.slab_idx)?,
                gr.alloc.offset + gr.inner_off,
            );
            let rec_snap = model
                .gdn_rec_alt
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
            for (s, (start_l, end_l)) in [(0, (0, 1)), (1, (1, mid)), (2, (mid, num_gdn))] {
                if end_l > start_l {
                    if s > 0 {
                        g.ev_gdn_snap_stages[s].reset()?;
                    }
                    copy.copy_d2d_at(
                        rec_snap,
                        start_l * rec_lb,
                        rec_slab,
                        rec_off + start_l * rec_lb,
                        (end_l - start_l) * rec_lb,
                        Some(&g.ev_gdn_snap_stages[s]),
                        &[],
                    )?;
                    pending[s] = true;
                }
            }
        }
        self.gdn_snap_stage_pending = pending;
        Ok(())
    }

    fn copy_qsa_k_idx_snap(
        &mut self,
        model: &mut LoadedModel,
        save: bool,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        if self.qsa_snap.num_blks == 0 {
            return Ok(());
        }
        let (fb, nb, replayed, pos0) = (
            self.qsa_snap.first_blk,
            self.qsa_snap.num_blks,
            self.qsa_snap.replayed,
            self.last_verify_pos_start as i32,
        );
        let g = self.gpu_mut()?;
        let Some(ks) = g.d_qsa_k_idx_snap.as_mut() else {
            return Ok(());
        };
        let hd = model.config.qsa_indexer_head_dim as usize;
        let (ss, cb, qkd, list) = (
            MAX_VERIFY_M * hd * 4,
            nb * hd * 4,
            ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize,
            model.runtime.compute()?,
        );
        for qsa in model.layers.iter().filter_map(LayerDeviceWeights::qsa) {
            let k_idx = model.slots[0].qsa_k_idx[qsa.qsa_idx];
            if k_idx.addr == 0 {
                continue;
            }
            let slice = k_idx.offset_bytes(fb * hd * 4);
            if save {
                slice.copy_d2d_to_buf(
                    &model.state_arena,
                    list,
                    ks,
                    qsa.qsa_idx * ss,
                    cb,
                    None,
                    &[],
                )?;
                continue;
            }
            slice.copy_d2d_from_buf(
                &mut model.state_arena,
                list,
                ks,
                qsa.qsa_idx * ss,
                cb,
                None,
                &[],
            )?;
            if let (true, Some(rqk)) = (n_valid > 0 && replayed, g.d_qsa_replay_qk.as_ref()) {
                AttnKernels::new(&model.catalog).qsa_indexer_prep_qk(
                    list,
                    &xedeek_l0::QsaIndexerPrepQkParams {
                        qk_f16: rqk.device_addr() + (qsa.qsa_idx * MAX_VERIFY_M * qkd * 2) as u64,
                        q_norm: qsa.idx_q_norm.opt_addr().unwrap_or(0),
                        k_norm: qsa.idx_k_norm.opt_addr().unwrap_or(0),
                        k_idx_cache: k_idx.opt_addr().unwrap_or(0),
                        m: n_valid as i32,
                        pos_start_imm: pos0,
                        compress: model.config.qsa_compress as i32,
                        eps: model.config.rms_norm_eps,
                        ..Default::default()
                    },
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn snapshot(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos_start.saturating_add(m) > model.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch invalid m={m} at pos={pos_start} (max_ctx={})",
                model.max_ctx
            )));
        }
        let _ = self.gpu()?;
        self.gdn_snap_stage_pending = [false; 3];
        let gdn_mode = GdnVerifyMode::select(model.num_gdn_layers, m);
        self.last_verify_gdn_mode = gdn_mode;
        self.snapshot_gdn_state(model, gdn_mode)?;
        self.tok_hist_snap = model.slots[0].tok_hist;
        if let (true, Some(ps)) = (
            model.ple.is_some(),
            self.gpu_mut()?.d_ple_conv_hist_snap.as_mut(),
        ) {
            model.slots[0].ple_conv_hist.copy_d2d_to_buf(
                &model.state_arena,
                model.runtime.compute()?,
                ps,
                0,
                160 * model.config.hidden_size as usize,
                None,
                &[],
            )?;
        }
        let vmax = model.config.vocab_size.saturating_sub(1) as i32;
        for (dst, &tok) in self.last_verify_tokens.iter_mut().zip(toks) {
            *dst = tok.clamp(0, vmax);
        }
        (self.last_verify_pos_start, self.last_verify_m) = (pos_start, m);
        self.qsa_snap = VerifyQsaSnap::default();
        self.verify_routes.mark_pending();
        if model.config.qsa_compress > 0 {
            let comp = model.config.qsa_compress as usize;
            let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
            (self.qsa_snap.first_blk, self.qsa_snap.num_blks) = (fb, lb - fb + 1);
            self.copy_qsa_k_idx_snap(model, true, 0)?;
        }
        Ok(())
    }

    pub(crate) fn record_committed_routes(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let swaps = self.verify_routes.commit_and_plan(
            &mut model.residency,
            model.layers.len(),
            model.config.num_experts_per_tok as usize,
            n_valid,
            model.enable_eplb,
        )?;
        for dec in swaps {
            execute_expert_swap(
                model,
                dec,
                ExpertSwapMode::VerifyCopy,
                &mut self.promo_ev_pending,
            )?;
        }
        Ok(())
    }

    pub(crate) fn restore_states(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
        skip_gdn: bool,
    ) -> Result<(), EngineError> {
        if !skip_gdn && model.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(model, model.num_gdn_layers - 1)?;
            if let Some(rec_snap) = model.gdn_rec_alt.as_ref().map(DeviceBuffer::device_addr) {
                self.replay_gdn_layers(model, rec_snap, model.slots[0].gdn_rec_all.addr, n_valid)?;
            }
        }
        self.copy_qsa_k_idx_snap(model, false, n_valid)?;
        let pos_start = self.last_verify_pos_start;
        model.slots[0].tok_hist = self.tok_hist_snap;
        model.slots[0].advance_tok_hist(&self.last_verify_tokens[..n_valid]);
        if let (true, Some(ps)) = (
            model.ple.is_some(),
            self.gpu()?.d_ple_conv_hist_snap.as_ref(),
        ) {
            let (sb, list) = (
                16 * model.config.hidden_size as usize,
                model.runtime.compute()?,
            );
            for t in n_valid..self.last_verify_m {
                let slot = (pos_start + t) % 10;
                model.slots[0]
                    .ple_conv_hist
                    .offset_bytes(slot * sb)
                    .copy_d2d_from_buf(
                        &mut model.state_arena,
                        list,
                        ps,
                        slot * sb,
                        sb,
                        None,
                        &[],
                    )?;
            }
        }
        let valid_end = pos_start + n_valid;
        if std::mem::take(&mut self.qsa_snap.straddled_migration)
            && valid_end <= model.qsa_vram_cap_tokens
        {
            crate::flash_next::sparse_qsa::restore_vram_kv_prefix_from_host(model, valid_end)?;
        } else if let Some(hsk) = model.slots[0]
            .host_sparse_kv
            .as_mut()
            .filter(|h| h.migrated)
        {
            hsk.invalidate_from(valid_end);
        }
        model.kv_alloc.truncate_to_tokens(valid_end);
        self.last_verify_m = n_valid;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::decode::supports_fused_verify_mb;

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn q8_verify_rows_preserve_target_scores() -> Result<(), EngineError> {
        check_target_scores(
            xedeek_core::model_registry::WeightPrecision::W4,
            crate::linear_dispatch::WeightQuant::Q8G128,
        )
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn native_verify_rows_preserve_target_scores() -> Result<(), EngineError> {
        check_target_scores(
            xedeek_core::model_registry::WeightPrecision::Native,
            crate::linear_dispatch::WeightQuant::F16,
        )
    }

    fn check_target_scores(
        weight_precision: xedeek_core::model_registry::WeightPrecision,
        expected: crate::linear_dispatch::WeightQuant,
    ) -> Result<(), EngineError> {
        use crate::flash_next::prefill::prefill_tokens;
        use crate::{load_flash_next_model, FlashNextLoadOptions};
        use std::{path::PathBuf, time::Instant};

        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
            .join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            weight_precision,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&dir, &opts)?;
        assert_eq!(model.lm_head.quant, expected);
        let mut vws = VerifyWorkspace::new();
        vws.ensure_allocated(&mut model)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let (winner, logits) = prefill_tokens(&mut model, &prompt, 0, true, true)?;
        let score = logits.unwrap()[winner as usize];

        // Duplicate the normalized row so the comparison only exercises the readout.
        let norm = model.ws.norm;
        let bytes = model.config.hidden_size as usize * 2;
        let list = model.runtime.compute()?;
        norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.staging.h_x_norm,
            0,
            bytes,
            None,
            &[],
        )?;
        norm.offset_bytes(bytes).copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.staging.h_x_norm,
            0,
            bytes,
            None,
            &[],
        )?;

        let mut vals = [0.0; 2 * GPU_VERIFY_TOPK];
        let mut ids = [-1; 2 * GPU_VERIFY_TOPK];
        let mut argmax = [-1; 2];
        let now = Instant::now();
        vws.readout_lm_head(
            &mut model,
            2,
            false,
            now,
            BatchLmOut::TopK64(&mut vals, &mut ids),
        )?;
        vws.readout_lm_head(&mut model, 2, false, now, BatchLmOut::Argmax(&mut argmax))?;
        assert_eq!(argmax, [winner; 2]);
        assert_eq!([ids[0], ids[GPU_VERIFY_TOPK]], argmax);
        assert_eq!(
            [vals[0].to_bits(), vals[GPU_VERIFY_TOPK].to_bits()],
            [score.to_bits(); 2]
        );
        Ok(())
    }

    #[test]
    fn gdn_verify_mode_and_fused_verify_m_gates_cover_m1_through_m5() {
        assert_eq!(GdnVerifyMode::select(0, 2), GdnVerifyMode::Standard);
        assert_eq!(GdnVerifyMode::select(30, 1), GdnVerifyMode::Standard);
        assert_eq!(GdnVerifyMode::select(30, 2), GdnVerifyMode::PingPongM2);
        assert_eq!(GdnVerifyMode::select(30, 3), GdnVerifyMode::PingPongBatched);
        assert_eq!(GdnVerifyMode::select(30, 4), GdnVerifyMode::PingPongBatched);
        assert_eq!(GdnVerifyMode::select(30, 5), GdnVerifyMode::Standard);

        assert!(!supports_fused_verify_mb(1));
        assert!(supports_fused_verify_mb(2));
        assert!(supports_fused_verify_mb(3));
        assert!(supports_fused_verify_mb(4));
        assert!(!supports_fused_verify_mb(5));

        assert!(!supports_fused_verify_m1_4(0));
        assert!(supports_fused_verify_m1_4(1));
        assert!(supports_fused_verify_m1_4(2));
        assert!(supports_fused_verify_m1_4(3));
        assert!(supports_fused_verify_m1_4(4));
        assert!(!supports_fused_verify_m1_4(5));
    }
}
