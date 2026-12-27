//! Standalone lazy `VerifyWorkspace` (`0 B` VRAM when unused) for `M=1..8`
//! speculative verification, device-side hot MoE batch grouping, and GDN/QSA/PLE rollback.

use xedeek_l0::{AttnKernels, DeviceBuffer, Event, EventPool};

use crate::causal_target::MAX_VERIFY_M;
use crate::flash_next::decode::moe::run_flash_moe_step;
use crate::flash_next::model_types::{BatchDecodeScratch, LayerDeviceWeights, LoadedModel};
use crate::flash_next::runtime_ops::{ensure_kv_backing_for_range_slot, readout_batch_lm};
use crate::gdn::dispatch_gdn_restore_and_replay;
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::BatchLmOut;
use crate::moe::MoePass;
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
        match (num_gdn > 0, m) {
            (true, 2) => Self::PingPongM2,
            (true, 3 | 4) => Self::PingPongBatched,
            _ => Self::Standard,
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
    gdn_snap_stage_pending: [bool; 3],
    gdn_snap_mid_layer: usize,
    last_verify_gdn_mode: GdnVerifyMode,
    working_set_freeze_held: bool,
}

impl LoadedModel {
    /// Re-entrantly freezes (`true`) or unfreezes (`false`) `L4` working-set refreshes, bank
    /// swaps, and active-`L4` LRU evictions across all active slots.
    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        for slot in &mut self.slots {
            if let Some(hsk) = slot.host_sparse_kv.as_mut() {
                hsk.set_working_set_frozen(frozen);
            }
        }
    }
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
            gdn_snap_stage_pending: [false; 3],
            gdn_snap_mid_layer: 0,
            last_verify_gdn_mode: GdnVerifyMode::Standard,
            working_set_freeze_held: false,
        }
    }

    /// Acquires a re-entrant `L4` working-set freeze for the verify -> commit_verify span.
    pub(crate) fn acquire_working_set_freeze(&mut self, model: &mut LoadedModel) {
        if !self.working_set_freeze_held {
            self.working_set_freeze_held = true;
            model.set_working_set_frozen(true);
        }
    }

    /// Releases any `L4` working-set freeze acquired by this workspace (idempotent).
    pub(crate) fn release_working_set_freeze(&mut self, model: &mut LoadedModel) {
        if self.working_set_freeze_held {
            self.working_set_freeze_held = false;
            model.set_working_set_frozen(false);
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
        model.moe.ensure_batch_scratch(&ctx)?;
        let mx = &cfg.mixer;
        let alloc = |n| DeviceBuffer::alloc_aligned(&ctx, n);
        let gdn_replay = (num_gdn > 0)
            .then(|| -> Result<_, EngineError> {
                let (qkv, vh) = (cfg.gdn_qkv_dim() as usize, mx.gdn_num_v_heads as usize);
                let ptrs: Vec<u8> = model
                    .layers
                    .iter()
                    .filter_map(LayerDeviceWeights::gdn)
                    .flat_map(|g| [g.conv_w.addr(), g.a_log.addr(), g.dt_bias.addr()])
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
            if n_qsa > 0 && mx.qsa_indexer_heads > 0 && mx.qsa_indexer_head_dim > 0 {
                let (hd, qkd) = (
                    mx.qsa_indexer_head_dim as usize,
                    ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize,
                );
                (
                    Some(alloc(n_qsa * MAX_VERIFY_M * hd * 4)?),
                    Some(alloc(n_qsa * MAX_VERIFY_M * qkd * 2)?),
                )
            } else {
                (None, None)
            };
        let sp = EventPool::new(&ctx, 4)?;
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
        let Some(g) = self.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let states = (
            g.conv_snap.device_addr(),
            rec_src,
            model.slots[0].gdn_conv_all.addr(),
            rec_dst,
        );
        let replay = (
            g.replay_qkv.device_addr(),
            g.replay_a.device_addr(),
            g.replay_b.device_addr(),
            g.replay_ptrs.device_addr(),
        );
        dispatch_gdn_restore_and_replay(
            &model.catalog,
            model.runtime.compute()?,
            &model.config,
            model.num_gdn_layers,
            states,
            replay,
            (n_valid, self.last_verify_pos_start),
        )
    }

    pub(crate) fn commit_verify(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let mode = self.last_verify_gdn_mode;
        if n_valid > self.last_verify_m || (mode == GdnVerifyMode::PingPongM2 && n_valid == 0) {
            return Err(EngineError::Runtime(format!(
                "commit_verify invalid n_valid={n_valid} (m={}, mode={mode:?})",
                self.last_verify_m
            )));
        }
        let res = self.commit_verify_inner(model, n_valid, mode);
        self.release_working_set_freeze(model);
        res
    }

    fn commit_verify_inner(
        &mut self,
        model: &mut LoadedModel,
        n_valid: usize,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let layers = std::sync::Arc::clone(&model.layers);
        model.moe.commit_verify_routes(
            n_valid,
            &mut model.weight_arena,
            &mut model.runtime,
            |l| layers[l].hot_experts,
        )?;
        self.last_verify_gdn_mode = GdnVerifyMode::Standard;
        if n_valid == self.last_verify_m {
            model.gdn_rec_swapped ^= mode != GdnVerifyMode::Standard;
            self.qsa_snap.straddled_migration = false;
            return Ok(());
        }
        if mode == GdnVerifyMode::PingPongBatched && model.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(model, 0)?;
            let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(0)?;
            if let Some(gdn) = self.gpu()?.gdn_replay.as_ref() {
                if n_valid == 0 {
                    let nb = model.num_gdn_layers * 8 * model.config.gdn_qkv_dim() as usize;
                    let (sa, cl) = (&mut model.state_arena, model.runtime.compute()?);
                    let c = model.slots[0].gdn_conv_all;
                    c.copy_d2d_from_buf(sa, cl, &gdn.conv_snap, 0, nb, None, &[])?;
                } else {
                    self.replay_gdn_layers(model, s_cur, s_spec, n_valid)?;
                    model.gdn_rec_swapped = !model.gdn_rec_swapped;
                }
            }
        }
        self.restore_states(model, n_valid, mode != GdnVerifyMode::Standard)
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
            return Ok((None, model.ws.gdn_a.addr(), model.ws.gdn_b.addr()));
        };
        let (gdn_qkv, gdn_vh) = (
            model.config.gdn_qkv_dim() as usize,
            model.config.mixer.gdn_num_v_heads as usize,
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
        let idx_qk_dim = ((model.config.mixer.qsa_indexer_heads + 1)
            * model.config.mixer.qsa_indexer_head_dim) as usize;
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
        let _ = self.gpu()?;
        // The grouped down projection rounds intermediate results differently at M=1.
        run_flash_moe_step(model, layer, m, m > 1, MoePass::VerifyAt(replay_row))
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
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let num_gdn = model.num_gdn_layers;
        if mode == GdnVerifyMode::PingPongM2 || num_gdn == 0 {
            return Ok(());
        }
        let full_rec = mode == GdnVerifyMode::Standard;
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
        let (gc, gr, sa) = (
            model.slots[0].gdn_conv_all,
            model.slots[0].gdn_rec_all,
            &model.state_arena,
        );
        let gdn = g
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
        let cp = model.runtime.copy()?;
        let (ev0, src_ev) = (&g.ev_gdn_snap_stages[0], [&g.ev_gdn_src_ready]);
        ev0.reset()?;
        let sig0 = (!full_rec).then_some(ev0);
        gc.copy_d2d_to_buf(
            sa,
            cp,
            &mut gdn.conv_snap,
            0,
            num_gdn * conv_lb,
            sig0,
            &src_ev,
        )?;
        if full_rec {
            let rec_snap = model
                .gdn_rec_alt
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
            for (s, (a, b)) in [(0, (0, 1)), (1, (1, mid)), (2, (mid, num_gdn))] {
                if b > a {
                    let ev = &g.ev_gdn_snap_stages[s];
                    if s > 0 {
                        ev.reset()?;
                    }
                    let (off, len) = (a * rec_lb, (b - a) * rec_lb);
                    gr.offset_bytes(off).copy_d2d_to_buf(
                        sa,
                        cp,
                        rec_snap,
                        off,
                        len,
                        Some(ev),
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
        let (fb, nb, replayed, pos0) = (
            self.qsa_snap.first_blk,
            self.qsa_snap.num_blks,
            self.qsa_snap.replayed,
            self.last_verify_pos_start as i32,
        );
        if nb == 0 {
            return Ok(());
        }
        let g = self.gpu_mut()?;
        let Some(ks) = g.d_qsa_k_idx_snap.as_mut() else {
            return Ok(());
        };
        let mx = &model.config.mixer;
        let hd = mx.qsa_indexer_head_dim as usize;
        let (ss, cb, qkd, list) = (
            MAX_VERIFY_M * hd * 4,
            nb * hd * 4,
            ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize,
            model.runtime.compute()?,
        );
        for qsa in model.layers.iter().filter_map(LayerDeviceWeights::qsa) {
            let k_idx = model.slots[0].qsa_k_idx[qsa.qsa_idx];
            if k_idx.addr() == 0 {
                continue;
            }
            let (sl, off, sa) = (
                k_idx.offset_bytes(fb * hd * 4),
                qsa.qsa_idx * ss,
                &mut model.state_arena,
            );
            if save {
                sl.copy_d2d_to_buf(sa, list, ks, off, cb, None, &[])?;
                continue;
            }
            sl.copy_d2d_from_buf(sa, list, ks, off, cb, None, &[])?;
            if let (true, Some(rqk)) = (n_valid > 0 && replayed, g.d_qsa_replay_qk.as_ref()) {
                let p = xedeek_l0::QsaIndexerPrepQkParams {
                    qk_f16: rqk.device_addr() + (qsa.qsa_idx * MAX_VERIFY_M * qkd * 2) as u64,
                    q_norm: qsa.idx_q_norm.opt_addr().unwrap_or(0),
                    k_norm: qsa.idx_k_norm.opt_addr().unwrap_or(0),
                    k_idx_cache: k_idx.opt_addr().unwrap_or(0),
                    m: n_valid as i32,
                    pos_start_imm: pos0,
                    compress: model.config.mixer.qsa_compress as i32,
                    eps: model.config.rms_norm_eps,
                    ..Default::default()
                };
                AttnKernels::new(&model.catalog).qsa_indexer_prep_qk(list, &p)?;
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
            let (sa, cl, len) = (
                &model.state_arena,
                model.runtime.compute()?,
                160 * model.config.hidden_size as usize,
            );
            model.slots[0]
                .ple_conv_hist
                .copy_d2d_to_buf(sa, cl, ps, 0, len, None, &[])?;
        }
        let vmax = model.config.vocab_size.saturating_sub(1) as i32;
        for (dst, &tok) in self.last_verify_tokens.iter_mut().zip(toks) {
            *dst = tok.clamp(0, vmax);
        }
        (self.last_verify_pos_start, self.last_verify_m) = (pos_start, m);
        self.qsa_snap = VerifyQsaSnap::default();
        model.moe.mark_verify_pending();
        if model.config.mixer.qsa_compress > 0 {
            let comp = model.config.mixer.qsa_compress as usize;
            let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
            (self.qsa_snap.first_blk, self.qsa_snap.num_blks) = (fb, lb - fb + 1);
            self.copy_qsa_k_idx_snap(model, true, 0)?;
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
                let dst = model.slots[0].gdn_rec_all.addr();
                self.replay_gdn_layers(model, rec_snap, dst, n_valid)?;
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
            let (sb, sa, cl, ph) = (
                16 * model.config.hidden_size as usize,
                &mut model.state_arena,
                model.runtime.compute()?,
                model.slots[0].ple_conv_hist,
            );
            for t in n_valid..self.last_verify_m {
                let off = ((pos_start + t) % 10) * sb;
                ph.offset_bytes(off)
                    .copy_d2d_from_buf(sa, cl, ps, off, sb, None, &[])?;
            }
        }
        let valid_end = pos_start + n_valid;
        if std::mem::take(&mut self.qsa_snap.straddled_migration)
            && valid_end <= model.qsa_vram_cap_tokens
        {
            crate::flash_next::decode::restore_vram_kv_prefix_from_host(model, valid_end)?;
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
            model.moe.h_x_norm_mut(),
            0,
            bytes,
            None,
            &[],
        )?;
        norm.offset_bytes(bytes).copy_h2d(
            &mut model.workspace_arena,
            list,
            model.moe.h_x_norm_mut(),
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

        assert!(!supports_fused_verify_m1_4(0));
        assert!(supports_fused_verify_m1_4(1));
        assert!(supports_fused_verify_m1_4(2));
        assert!(supports_fused_verify_m1_4(3));
        assert!(supports_fused_verify_m1_4(4));
        assert!(!supports_fused_verify_m1_4(5));
    }
}
