//! Lazy `VerifyWorkspace` (`0 B` VRAM when unused), `GdnVerifyMode::{PingPongM2, PingPongBatched}`,
//! `M=1..=8` speculative verification (`MAX_FUSED_VERIFY_M = 4` chunking), and 1-launch GDN/QSA/PLE
//! rollback for DHC-4 [`CompiledEngine`] targets paired with `Qwen4MtpRunner`.

use std::time::Instant;

use xedeek_l0::{AttnKernels, DevBufMut, DeviceBuffer, Event, EventPool, L0Context, PinnedHostBuffer};

use crate::causal_target::MAX_VERIFY_M;
use crate::gdn::{dispatch_gdn_restore_and_replay, gdn_layer_state_bytes};
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::BatchLmOut;
pub use crate::moe::GPU_VERIFY_TOPK;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::{CompiledEngine, CompiledKvStore, TokenMixerWeights};
use super::gdn::encode_gdn_replay_layer_ptrs;
use super::qsa::{ensure_tiered_kv_backing_slot, restore_vram_kv_prefix_from_host};

/// Host Top-K staging scratch shared by batched `M = B` decode and `M = 2..=8` verify.
pub(crate) struct BatchDecodeScratch {
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
}

impl BatchDecodeScratch {
    pub(crate) fn alloc(ctx: &L0Context, topk_bytes: usize) -> Result<Self, EngineError> {
        Ok(Self {
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
        })
    }
}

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
    /// Out-of-place `M=3..4` ping-pong (`S_cur` untouched `S_0`, `S_spec -> S_m`; skips 90 MiB `rec_all` copy).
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

/// Returns whether `m` is eligible for `M=1..4` fused verify epilogues.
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

/// Standalone lazy workspace for Qwen4 MTP speculative batch verification and rollback.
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

    pub(crate) fn acquire_working_set_freeze(&mut self, engine: &mut CompiledEngine) {
        if !self.working_set_freeze_held {
            self.working_set_freeze_held = true;
            engine.set_all_working_sets_frozen(true);
        }
    }

    pub(crate) fn release_working_set_freeze(&mut self, engine: &mut CompiledEngine) {
        if self.working_set_freeze_held {
            self.working_set_freeze_held = false;
            engine.set_all_working_sets_frozen(false);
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
    pub fn ensure_allocated(&mut self, engine: &mut CompiledEngine) -> Result<(), EngineError> {
        if self.gpu.is_some() {
            return Ok(());
        }
        engine.ensure_gdn_rec_alt()?;
        let (ctx, cfg, num_gdn) = (
            engine.runtime.context().clone(),
            engine.cfg,
            engine.num_gdn_layers,
        );
        let n_qsa = match &engine.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.kv_layers.len(),
            _ => 0,
        };
        if let Some(moe) = engine.moe.exec.as_mut() {
            moe.ensure_batch_scratch(&ctx)?;
        }
        let mx = &cfg.mixer;
        let alloc = |n| DeviceBuffer::alloc_aligned(&ctx, n);
        let gdn_replay = (num_gdn > 0)
            .then(|| -> Result<_, EngineError> {
                let (qkv, vh) = (cfg.gdn_qkv_dim() as usize, mx.gdn_num_v_heads as usize);
                let ptrs = encode_gdn_replay_layer_ptrs(&engine.layers, num_gdn);
                Ok(GdnReplayBuffers {
                    conv_snap: alloc(num_gdn * 8 * qkv)?,
                    replay_qkv: alloc(num_gdn * MAX_VERIFY_M * qkv * 2)?,
                    replay_a: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                    replay_b: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                    replay_ptrs: crate::causal_target::upload_buf(
                        &ctx,
                        engine.runtime.compute()?,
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
            d_ple_conv_hist_snap: engine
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

    #[must_use]
    pub(crate) const fn gdn_verify_mode(&self) -> GdnVerifyMode {
        self.last_verify_gdn_mode
    }

    pub(crate) fn gdn_replay_targets(
        &mut self,
        engine: &CompiledEngine,
        gdn_idx: usize,
        replay_row: Option<usize>,
        m: usize,
    ) -> Result<(Option<DevBufMut<'_, u16>>, u64, u64), EngineError> {
        let Some(row) = replay_row else {
            return Ok((None, engine.ws.d_gdn_a.addr(), engine.ws.d_gdn_b.addr()));
        };
        let (gdn_qkv, gdn_vh) = (
            engine.cfg.gdn_qkv_dim() as usize,
            engine.cfg.mixer.gdn_num_v_heads as usize,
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
        engine: &CompiledEngine,
        qsa_idx: usize,
        has_idx: bool,
        replay_row: usize,
        m: usize,
    ) -> Result<Option<DevBufMut<'_, u16>>, EngineError> {
        if !has_idx {
            return Ok(None);
        }
        let idx_qk_dim = ((engine.cfg.mixer.qsa_indexer_heads + 1)
            * engine.cfg.mixer.qsa_indexer_head_dim) as usize;
        if self.gpu()?.d_qsa_replay_qk.is_none() {
            return Ok(None);
        }
        self.qsa_snap.replayed = true;
        let Some(rqk) = self.gpu_mut()?.d_qsa_replay_qk.as_mut() else {
            return Ok(None);
        };
        let off = (qsa_idx * MAX_VERIFY_M + replay_row) * idx_qk_dim * 2;
        Ok(Some(rqk.typed_subslice_mut::<u16>(off, m * idx_qk_dim)?))
    }

    pub(crate) fn wait_gdn_snapshot_for_layer(
        &mut self,
        engine: &mut CompiledEngine,
        gdn_idx: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = self.gpu.as_ref() else {
            return Ok(());
        };
        let stages = [true, gdn_idx >= 1, gdn_idx >= self.gdn_snap_mid_layer];
        for (s, need) in stages.into_iter().enumerate() {
            if need && self.gdn_snap_stage_pending[s] {
                self.gdn_snap_stage_pending[s] = false;
                engine
                    .runtime
                    .compute()?
                    .barrier(None, &[&g.ev_gdn_snap_stages[s]])?;
            }
        }
        Ok(())
    }

    fn replay_gdn_layers(
        &self,
        engine: &mut CompiledEngine,
        rec_src: u64,
        rec_dst: u64,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = self.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let [conv_id, _] = engine
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        let conv_dst = engine
            .state_arena
            .slice(conv_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN conv slot 0".into()))?
            .addr();
        dispatch_gdn_restore_and_replay(
            &engine.catalog,
            engine.runtime.compute()?,
            &engine.cfg,
            engine.num_gdn_layers,
            (g.conv_snap.device_addr(), rec_src, conv_dst, rec_dst),
            (
                g.replay_qkv.device_addr(),
                g.replay_a.device_addr(),
                g.replay_b.device_addr(),
                g.replay_ptrs.device_addr(),
            ),
            (n_valid, self.last_verify_pos_start),
        )
    }

    fn snapshot_gdn_state(
        &mut self,
        engine: &mut CompiledEngine,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let num_gdn = engine.num_gdn_layers;
        if mode == GdnVerifyMode::PingPongM2 || num_gdn == 0 {
            return Ok(());
        }
        let full_rec = mode == GdnVerifyMode::Standard;
        if full_rec {
            engine.sync_gdn_rec_to_primary()?;
        }
        let (conv_lb, rec_lb) = gdn_layer_state_bytes(&engine.cfg);
        let mid = if num_gdn > 2 {
            (num_gdn / 4).clamp(2, num_gdn)
        } else {
            num_gdn
        };
        self.gdn_snap_mid_layer = mid;
        let mut pending = [true, false, false];
        let [conv_id, rec_id] = engine
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        let gc = engine
            .state_arena
            .slice(conv_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN conv slot 0".into()))?;
        let gr = engine
            .state_arena
            .slice(rec_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN rec slot 0".into()))?;
        let g = self.gpu_mut()?;
        g.ev_gdn_src_ready.reset()?;
        engine
            .runtime
            .compute()?
            .barrier(Some(&g.ev_gdn_src_ready), &[])?;
        let sa = engine.state_arena.arena();
        let gdn = g
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay buffers unallocated".into()))?;
        let cp = engine.runtime.copy()?;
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
            let rec_snap = engine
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
        engine: &mut CompiledEngine,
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
        let mx = &engine.cfg.mixer;
        let hd = mx.qsa_indexer_head_dim as usize;
        let (ss, cb, qkd) = (
            MAX_VERIFY_M * hd * 4,
            nb * hd * 4,
            ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize,
        );
        let qsa_layers: Vec<_> = engine
            .layers
            .iter()
            .filter_map(|l| match l.token_mixer {
                TokenMixerWeights::Qsa(q) => Some((q, engine.qsa_k_idx_slot(q.qsa_idx, 0))),
                _ => None,
            })
            .collect();
        let list = engine.runtime.compute()?;
        for (qsa, k_idx) in qsa_layers {
            if k_idx.addr() == 0 {
                continue;
            }
            let (sl, off, sa) = (
                k_idx.offset_bytes(fb * hd * 4),
                qsa.qsa_idx * ss,
                engine.state_arena.arena_mut(),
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
                    compress: engine.cfg.mixer.qsa_compress as i32,
                    eps: engine.cfg.rms_norm_eps,
                    ..Default::default()
                };
                AttnKernels::new(&engine.catalog).qsa_indexer_prep_qk(list, &p)?;
            }
        }
        Ok(())
    }

    fn snapshot(
        &mut self,
        engine: &mut CompiledEngine,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos_start.saturating_add(m) > engine.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch invalid m={m} at pos={pos_start} (max_ctx={})",
                engine.max_ctx
            )));
        }
        let _ = self.gpu()?;
        self.gdn_snap_stage_pending = [false; 3];
        let gdn_mode = GdnVerifyMode::select(engine.num_gdn_layers, m);
        self.last_verify_gdn_mode = gdn_mode;
        self.snapshot_gdn_state(engine, gdn_mode)?;
        self.tok_hist_snap = engine.slot_tok_hist[0];
        if let (Some(ple_id), Some(ps)) = (
            engine.planes.ple.filter(|_| engine.ple.is_some()),
            self.gpu_mut()?.d_ple_conv_hist_snap.as_mut(),
        ) {
            let ph = engine
                .state_arena
                .slice(ple_id, 0)
                .ok_or_else(|| EngineError::Runtime("missing PLE conv_hist slot 0".into()))?;
            let (sa, cl, len) = (
                engine.state_arena.arena(),
                engine.runtime.compute()?,
                160 * engine.cfg.hidden_size as usize,
            );
            ph.copy_d2d_to_buf(sa, cl, ps, 0, len, None, &[])?;
        }
        let vmax = engine.cfg.vocab_size.saturating_sub(1) as i32;
        for (dst, &tok) in self.last_verify_tokens.iter_mut().zip(toks) {
            *dst = tok.clamp(0, vmax);
        }
        (self.last_verify_pos_start, self.last_verify_m) = (pos_start, m);
        self.qsa_snap = VerifyQsaSnap::default();
        if let Some(moe) = engine.moe.exec.as_mut() {
            moe.mark_verify_pending();
        }
        if engine.cfg.mixer.qsa_compress > 0 {
            let comp = engine.cfg.mixer.qsa_compress as usize;
            let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
            (self.qsa_snap.first_blk, self.qsa_snap.num_blks) = (fb, lb - fb + 1);
            self.copy_qsa_k_idx_snap(engine, true, 0)?;
        }
        Ok(())
    }

    fn prepare_kv_backing(
        &mut self,
        engine: &mut CompiledEngine,
        pos_start: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let (straddles, cap) = match &engine.kv_store {
            CompiledKvStore::Tiered(tkv) => (
                tkv.host_sparse_kv[0].as_ref().is_some_and(|h| !h.migrated)
                    && pos_start < tkv.qsa_vram_cap_tokens
                    && (pos_start + m) > tkv.qsa_vram_cap_tokens,
                tkv.qsa_vram_cap_tokens,
            ),
            _ => (false, engine.max_ctx),
        };
        ensure_tiered_kv_backing_slot(engine, 0, pos_start, m)?;
        if straddles {
            self.qsa_snap.straddled_migration = true;
        }
        Ok(if straddles { cap - pos_start } else { 0 })
    }

    pub(crate) fn commit_verify(
        &mut self,
        engine: &mut CompiledEngine,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let mode = self.last_verify_gdn_mode;
        if n_valid > self.last_verify_m || (mode == GdnVerifyMode::PingPongM2 && n_valid == 0) {
            return Err(EngineError::Runtime(format!(
                "commit_verify invalid n_valid={n_valid} (m={}, mode={mode:?})",
                self.last_verify_m
            )));
        }
        let res = self.commit_verify_inner(engine, n_valid, mode);
        self.release_working_set_freeze(engine);
        res
    }

    fn commit_verify_inner(
        &mut self,
        engine: &mut CompiledEngine,
        n_valid: usize,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let layers_hot: Vec<_> = engine
            .layers
            .iter()
            .map(|l| match l.channel_mixer {
                super::super::ChannelMixerWeights::PackedMoe(ref pm) => pm.hot_experts,
                _ => Default::default(),
            })
            .collect();
        if let Some(moe) = engine.moe.exec.as_mut() {
            moe.commit_verify_routes(
                n_valid,
                &mut engine.weight_arena,
                &mut engine.runtime,
                |l| layers_hot[l],
            )?;
        }
        self.last_verify_gdn_mode = GdnVerifyMode::Standard;
        if n_valid == self.last_verify_m {
            engine.gdn_rec_swapped ^= mode != GdnVerifyMode::Standard;
            self.qsa_snap.straddled_migration = false;
            return Ok(());
        }
        if mode == GdnVerifyMode::PingPongBatched && engine.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(engine, 0)?;
            let (s_cur, s_spec) = engine.gdn_rec_pingpong_addrs(0)?;
            if let Some(gdn) = self.gpu()?.gdn_replay.as_ref() {
                if n_valid == 0 {
                    let nb = engine.num_gdn_layers * 8 * engine.cfg.gdn_qkv_dim() as usize;
                    let [conv_id, _] = engine
                        .planes
                        .gdn
                        .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
                    let c = engine
                        .state_arena
                        .slice(conv_id, 0)
                        .ok_or_else(|| EngineError::Runtime("missing GDN conv".into()))?;
                    let (sa, cl) = (engine.state_arena.arena_mut(), engine.runtime.compute()?);
                    c.copy_d2d_from_buf(sa, cl, &gdn.conv_snap, 0, nb, None, &[])?;
                } else {
                    self.replay_gdn_layers(engine, s_cur, s_spec, n_valid)?;
                    engine.gdn_rec_swapped = !engine.gdn_rec_swapped;
                }
            }
        }
        self.restore_states(engine, n_valid, mode != GdnVerifyMode::Standard)
    }

    pub(crate) fn restore_states(
        &mut self,
        engine: &mut CompiledEngine,
        n_valid: usize,
        skip_gdn: bool,
    ) -> Result<(), EngineError> {
        if !skip_gdn && engine.num_gdn_layers > 0 {
            self.wait_gdn_snapshot_for_layer(engine, engine.num_gdn_layers - 1)?;
            if let Some(rec_snap) = engine.gdn_rec_alt.as_ref().map(DeviceBuffer::device_addr) {
                let [_, rec_id] = engine
                    .planes
                    .gdn
                    .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
                let dst = engine
                    .state_arena
                    .slice(rec_id, 0)
                    .ok_or_else(|| EngineError::Runtime("missing GDN rec".into()))?
                    .addr();
                self.replay_gdn_layers(engine, rec_snap, dst, n_valid)?;
            }
        }
        self.copy_qsa_k_idx_snap(engine, false, n_valid)?;
        let pos_start = self.last_verify_pos_start;
        engine.slot_tok_hist[0] = self.tok_hist_snap;
        engine.advance_slot_tok_hist(0, &self.last_verify_tokens[..n_valid]);
        if let (Some(ple_id), Some(ps)) = (
            engine.planes.ple.filter(|_| engine.ple.is_some()),
            self.gpu()?.d_ple_conv_hist_snap.as_ref(),
        ) {
            let ph = engine
                .state_arena
                .slice(ple_id, 0)
                .ok_or_else(|| EngineError::Runtime("missing PLE conv_hist".into()))?;
            let (sb, sa, cl) = (
                16 * engine.cfg.hidden_size as usize,
                engine.state_arena.arena_mut(),
                engine.runtime.compute()?,
            );
            for t in n_valid..self.last_verify_m {
                let off = ((pos_start + t) % 10) * sb;
                ph.offset_bytes(off)
                    .copy_d2d_from_buf(sa, cl, ps, off, sb, None, &[])?;
            }
        }
        let valid_end = pos_start + n_valid;
        let straddled = std::mem::take(&mut self.qsa_snap.straddled_migration);
        let cap = match &engine.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.qsa_vram_cap_tokens,
            _ => engine.max_ctx,
        };
        if straddled && valid_end <= cap {
            restore_vram_kv_prefix_from_host(engine, valid_end)?;
        } else if let CompiledKvStore::Tiered(tkv) = &mut engine.kv_store {
            if let Some(hsk) = tkv.host_sparse_kv[0].as_mut().filter(|h| h.migrated) {
                hsk.invalidate_from(valid_end);
            }
        }
        if let CompiledKvStore::Tiered(tkv) = &mut engine.kv_store {
            tkv.kv_alloc.truncate_to_tokens(valid_end);
        }
        self.last_verify_m = n_valid;
        Ok(())
    }

    pub(crate) fn readout_lm_head(
        &mut self,
        engine: &mut CompiledEngine,
        m: usize,
        record_metrics: bool,
        t_lm: Instant,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let scratch = &mut self.gpu_mut()?.batch_moe;
        engine.dhc_readout_batch_lm(scratch, m, record_metrics, t_lm, out)
    }
}

/// Runs batched `M=1..=8` Target verification with state snapshot and GPU Top-64 logits.
pub fn verify_batch_topk64(
    engine: &mut CompiledEngine,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<(), EngineError> {
    run_batch_verify_core(
        engine,
        vws,
        toks,
        pos_start,
        BatchLmOut::TopK64(out_topk_vals, out_topk_ids),
    )
}

/// Runs batched `M=1..=8` greedy Target verification using 32-WG 2-stage GPU argmax.
pub fn verify_batch_argmax(
    engine: &mut CompiledEngine,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    out_argmax_ids: &mut [i32],
) -> Result<(), EngineError> {
    run_batch_verify_core(
        engine,
        vws,
        toks,
        pos_start,
        BatchLmOut::Argmax(out_argmax_ids),
    )
}

/// Commits a verified prefix and rolls back the rejected suffix.
pub fn commit_verify(
    engine: &mut CompiledEngine,
    vws: &mut VerifyWorkspace,
    n_valid: usize,
) -> Result<(), EngineError> {
    vws.commit_verify(engine, n_valid)
}

fn run_batch_verify_core(
    engine: &mut CompiledEngine,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    output: BatchLmOut<'_>,
) -> Result<(), EngineError> {
    let m_tot = toks.len();
    if !(1..=MAX_VERIFY_M).contains(&m_tot) {
        return Err(EngineError::Runtime(format!(
            "verify_batch requires 1<=m<={MAX_VERIFY_M} (got {m_tot})"
        )));
    }
    let small = match &output {
        BatchLmOut::TopK64(v, i) => {
            v.len() < m_tot * GPU_VERIFY_TOPK || i.len() < m_tot * GPU_VERIFY_TOPK
        }
        BatchLmOut::Argmax(i) => i.len() < m_tot,
    };
    if small {
        return Err(EngineError::Runtime(
            "verify_batch output slice too small".into(),
        ));
    }
    vws.acquire_working_set_freeze(engine);
    let res = run_batch_verify_frozen(engine, vws, toks, pos_start, output);
    if res.is_err() {
        vws.release_working_set_freeze(engine);
    }
    res
}

fn run_batch_verify_frozen(
    engine: &mut CompiledEngine,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    mut output: BatchLmOut<'_>,
) -> Result<(), EngineError> {
    let m_tot = toks.len();
    vws.snapshot(engine, toks, pos_start)?;
    let vram_prefix = vws.prepare_kv_backing(engine, pos_start, m_tot)?;
    engine.ensure_mrope_pos_slot(0, pos_start + m_tot)?;
    let (mut clamped, vmax) = (
        [0; MAX_VERIFY_M],
        engine.cfg.vocab_size.saturating_sub(1) as i32,
    );
    for (dst, &tok) in clamped.iter_mut().zip(toks) {
        *dst = tok.clamp(0, vmax);
    }
    for (i, rows) in clamped[..m_tot].chunks(MAX_FUSED_VERIFY_M).enumerate() {
        let (row, pos, m) = (
            i * MAX_FUSED_VERIFY_M,
            pos_start + i * MAX_FUSED_VERIFY_M,
            rows.len(),
        );
        if let Some(sb) = engine.step_bytes.as_ref() {
            engine.step_tracker.record(StepEvent::GpuPass(sb, pos + m - 1));
        }
        engine.stage_dhc_embeddings_slot(0, rows, pos)?;
        engine.run_dhc_verify_chunk(vws, rows, pos, row, vram_prefix.saturating_sub(row))?;
        engine.advance_slot_tok_hist(0, rows);
        let t_lm = Instant::now();
        engine.run_dhc_final_collapse_rows(engine.ws.d_xhc, m)?;
        let lm_out = match &mut output {
            BatchLmOut::Argmax(ids) => BatchLmOut::Argmax(&mut ids[row..]),
            BatchLmOut::TopK64(v, ids) => {
                let s = row * GPU_VERIFY_TOPK;
                BatchLmOut::TopK64(&mut v[s..], &mut ids[s..])
            }
        };
        vws.readout_lm_head(engine, m, true, t_lm, lm_out)?;
    }
    Ok(())
}
