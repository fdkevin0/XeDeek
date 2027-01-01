//! Lazy `VerifyWorkspace` (`0 B` VRAM when unused), `GdnVerifyMode::{PingPongM2, PingPongBatched}`,
//! `M=1..=8` speculative verification (`MAX_FUSED_VERIFY_M = 4` chunking), and 1-launch GDN/QSA/PLE
//! rollback for DHC-4 [`CompiledEngine`] targets paired with embedded 1-layer MTP.

use std::time::Instant;

use xedeek_gpu::{AttnKernels, DeviceBuffer, Event, EventPool};

use crate::causal_target::MAX_VERIFY_M;
use crate::gdn::{
    dispatch_gdn_core, dispatch_gdn_restore_and_replay, gdn_layer_state_bytes, GdnDispatchEnv,
    GdnRecurrentMode, GdnStepArgs,
};
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::BatchLmOut;
use crate::moe::MoePass;
pub use crate::moe::GPU_VERIFY_TOPK;
use crate::ple::runtime::PleTarget;
use crate::telemetry::op_profiler::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

pub(crate) use super::dhc_exec::{supports_fused_verify_m1_4, BatchDecodeScratch, GdnVerifyMode};

use super::super::{CompiledEngine, CompiledKvStore, ExecBatch, FusedOp, TokenMixerWeights};
use super::dhc::{dhc_mixer_fuses_hc, dispatch_linear_or_hc_inject};
use super::gdn::encode_gdn_replay_layer_ptrs;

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
    d_xhc_chunk0: DeviceBuffer,
    batch_moe: BatchDecodeScratch,
    ev_gdn_src_ready: Event,
    ev_gdn_snap_stages: [Event; 3],
}

#[derive(Default)]
struct VerifyQsaSnap {
    first_blk: usize,
    num_blks: usize,
    replayed: bool,
    straddled_migration: bool,
}

/// Standalone lazy workspace for embedded MTP speculative batch verification and rollback (`0 B` VRAM until enabled).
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
        super::super::args!(Self; gpu: None, tok_hist_snap: [0, 0], last_verify_tokens: [0; MAX_VERIFY_M],
            last_verify_pos_start: 0, last_verify_m: 0,
            qsa_snap: super::super::args!(VerifyQsaSnap; first_blk: 0, num_blks: 0, replayed: false, straddled_migration: false),
            gdn_snap_stage_pending: [false; 3], gdn_snap_mid_layer: 0,
            last_verify_gdn_mode: GdnVerifyMode::Standard, working_set_freeze_held: false)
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
        engine.verify_ensure_allocated(self)
    }
}

impl CompiledEngine {
    fn set_vws_freeze(&mut self, vws: &mut VerifyWorkspace, frozen: bool) {
        if vws.working_set_freeze_held != frozen {
            vws.working_set_freeze_held = frozen;
            self.set_all_working_sets_frozen(frozen);
        }
    }

    fn verify_ensure_allocated(&mut self, vws: &mut VerifyWorkspace) -> Result<(), EngineError> {
        if vws.gpu.is_some() {
            return Ok(());
        }
        self.ensure_gdn_rec_alt()?;
        let (ctx, cfg, num_gdn) = (
            self.runtime.context().clone(),
            self.cfg,
            self.num_gdn_layers,
        );
        let n_qsa = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.kv_layers.len(),
            _ => 0,
        };
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.ensure_batch_scratch(&ctx)?;
        }
        let (mx, alloc) = (&cfg.mixer, |n| DeviceBuffer::alloc_aligned(&ctx, n));
        let gdn_replay = (num_gdn > 0).then(|| -> Result<_, EngineError> {
            let (qkv, vh) = (cfg.gdn_qkv_dim() as usize, mx.gdn_num_v_heads as usize);
            let ptrs = encode_gdn_replay_layer_ptrs(&self.layers, num_gdn);
            Ok(super::super::args!(GdnReplayBuffers; conv_snap: alloc(num_gdn * 8 * qkv)?,
                replay_qkv: alloc(num_gdn * MAX_VERIFY_M * qkv * 2)?,
                replay_a: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                replay_b: alloc(num_gdn * MAX_VERIFY_M * vh * 2)?,
                replay_ptrs: crate::causal_target::upload_buf(&ctx, self.runtime.compute()?, &ptrs)?))
        }).transpose()?;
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
        vws.gpu = Some(
            super::super::args!(VerifyGpuBuffers; gdn_replay: gdn_replay,
            d_qsa_k_idx_snap: d_qsa_k_idx_snap, d_qsa_replay_qk: d_qsa_replay_qk,
            d_ple_conv_hist_snap: self.ple.is_some().then(|| alloc(160 * cfg.hidden_size as usize)).transpose()?,
            d_xhc_chunk0: alloc(MAX_FUSED_VERIFY_M * 8 * cfg.hidden_size as usize)?,
            batch_moe: BatchDecodeScratch::alloc(&ctx, MAX_VERIFY_M * GPU_VERIFY_TOPK * 4)?,
            ev_gdn_src_ready: sp.create_event()?,
            ev_gdn_snap_stages: [sp.create_event()?, sp.create_event()?, sp.create_event()?]),
        );
        Ok(())
    }

    fn verify_wait_gdn_snap(
        &mut self,
        vws: &mut VerifyWorkspace,
        gdn_idx: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = vws.gpu.as_ref() else {
            return Ok(());
        };
        for (s, need) in [true, gdn_idx >= 1, gdn_idx >= vws.gdn_snap_mid_layer]
            .into_iter()
            .enumerate()
        {
            if need && vws.gdn_snap_stage_pending[s] {
                vws.gdn_snap_stage_pending[s] = false;
                self.runtime
                    .compute()?
                    .barrier(None, &[&g.ev_gdn_snap_stages[s]])?;
            }
        }
        Ok(())
    }

    fn verify_replay_gdn(
        &mut self,
        vws: &VerifyWorkspace,
        rec_src: u64,
        rec_dst: u64,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = vws.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let conv_dst = self.gdn_plane_slot0(0)?.addr();
        dispatch_gdn_restore_and_replay(
            &self.catalog,
            self.runtime.compute()?,
            &self.cfg,
            self.num_gdn_layers,
            (g.conv_snap.device_addr(), rec_src, conv_dst, rec_dst),
            (
                g.replay_qkv.device_addr(),
                g.replay_a.device_addr(),
                g.replay_b.device_addr(),
                g.replay_ptrs.device_addr(),
            ),
            (n_valid, vws.last_verify_pos_start),
        )
    }

    fn verify_snapshot_gdn(
        &mut self,
        vws: &mut VerifyWorkspace,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let num_gdn = self.num_gdn_layers;
        if mode == GdnVerifyMode::PingPongM2 || num_gdn == 0 {
            return Ok(());
        }
        let full_rec = mode == GdnVerifyMode::Standard;
        if full_rec {
            self.sync_gdn_rec_to_primary()?;
        }
        let ((conv_lb, rec_lb), mid) = (
            gdn_layer_state_bytes(&self.cfg),
            if num_gdn > 2 {
                (num_gdn / 4).clamp(2, num_gdn)
            } else {
                num_gdn
            },
        );
        vws.gdn_snap_mid_layer = mid;
        let (mut pending, (gc, gr)) = (
            [true, false, false],
            (self.gdn_plane_slot0(0)?, self.gdn_plane_slot0(1)?),
        );
        let g = vws.gpu_mut()?;
        g.ev_gdn_src_ready.reset()?;
        self.runtime
            .compute()?
            .barrier(Some(&g.ev_gdn_src_ready), &[])?;
        let gdn = g
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay unallocated".into()))?;
        let (cp, ev0, src_ev) = (
            self.runtime.copy()?,
            &g.ev_gdn_snap_stages[0],
            [&g.ev_gdn_src_ready],
        );
        ev0.reset()?;
        self.state_arena.copy_slice_d2d_to_buf(
            gc,
            cp,
            &mut gdn.conv_snap,
            (0, num_gdn * conv_lb),
            ((!full_rec).then_some(ev0), &src_ev),
        )?;
        if full_rec {
            let rec_snap = self
                .gdn_rec_alt
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN ping-pong unallocated".into()))?;
            for (s, (a, b)) in [(0, (0, 1)), (1, (1, mid)), (2, (mid, num_gdn))] {
                if b > a {
                    let ev = &g.ev_gdn_snap_stages[s];
                    if s > 0 {
                        ev.reset()?;
                    }
                    self.state_arena.copy_slice_d2d_to_buf(
                        gr.offset_bytes(a * rec_lb),
                        cp,
                        rec_snap,
                        (a * rec_lb, (b - a) * rec_lb),
                        (Some(ev), &[]),
                    )?;
                    pending[s] = true;
                }
            }
        }
        vws.gdn_snap_stage_pending = pending;
        Ok(())
    }

    fn verify_copy_qsa_k_idx_snap(
        &mut self,
        vws: &mut VerifyWorkspace,
        save: bool,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let (fb, nb, replayed, pos0) = (
            vws.qsa_snap.first_blk,
            vws.qsa_snap.num_blks,
            vws.qsa_snap.replayed,
            vws.last_verify_pos_start as i32,
        );
        if nb == 0 {
            return Ok(());
        }
        let g = vws.gpu_mut()?;
        let rqk_addr = g.d_qsa_replay_qk.as_ref().map(DeviceBuffer::device_addr);
        let Some(ks) = g.d_qsa_k_idx_snap.as_mut() else {
            return Ok(());
        };
        let mx = &self.cfg.mixer;
        let hd = mx.qsa_indexer_head_dim as usize;
        let (ss, cb, qkd) = (
            MAX_VERIFY_M * hd * 4,
            nb * hd * 4,
            ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize,
        );
        let qsa_layers: Vec<_> = self
            .layers
            .iter()
            .filter_map(|l| match l.token_mixer {
                TokenMixerWeights::Qsa(q) => Some((q, self.qsa_k_idx_slot(q.qsa_idx, 0))),
                _ => None,
            })
            .collect();
        let list = self.runtime.compute()?;
        for (qsa, k_idx) in qsa_layers {
            if k_idx.addr() == 0 {
                continue;
            }
            let (sl, off) = (k_idx.offset_bytes(fb * hd * 4), qsa.qsa_idx * ss);
            if save {
                self.state_arena
                    .copy_slice_d2d_to_buf(sl, list, ks, (off, cb), (None, &[]))?;
                continue;
            }
            self.state_arena
                .copy_slice_d2d_from_buf(sl, list, ks, off, cb)?;
            if let (true, Some(rqk)) = (n_valid > 0 && replayed, rqk_addr) {
                let p = super::super::pod!(xedeek_gpu::QsaIndexerPrepQkParams;
                    qk_f16 = rqk + (qsa.qsa_idx * MAX_VERIFY_M * qkd * 2) as u64,
                    q_norm = qsa.idx_q_norm.opt_addr().unwrap_or(0), k_norm = qsa.idx_k_norm.opt_addr().unwrap_or(0),
                    k_idx_cache = k_idx.opt_addr().unwrap_or(0), m = n_valid as i32,
                    pos_start_imm = pos0, compress = mx.qsa_compress as i32, eps = self.cfg.rms_norm_eps);
                AttnKernels::new(&self.catalog).qsa_indexer_prep_qk(list, &p)?;
            }
        }
        Ok(())
    }

    fn verify_copy_ple_snap(
        &mut self,
        vws: &mut VerifyWorkspace,
        save: bool,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let Some(ple_id) = self.planes.ple.filter(|_| self.ple.is_some()) else {
            return Ok(());
        };
        let ph = self
            .state_arena
            .slice(ple_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing PLE conv_hist".into()))?;
        let (sb, cl) = (16 * self.cfg.hidden_size as usize, self.runtime.compute()?);
        if save {
            if let Some(ps) = vws.gpu_mut()?.d_ple_conv_hist_snap.as_mut() {
                self.state_arena
                    .copy_slice_d2d_to_buf(ph, cl, ps, (0, 10 * sb), (None, &[]))?;
            }
        } else if let Some(ps) = vws.gpu()?.d_ple_conv_hist_snap.as_ref() {
            for t in n_valid..vws.last_verify_m {
                let off = ((vws.last_verify_pos_start + t) % 10) * sb;
                self.state_arena
                    .copy_slice_d2d_from_buf(ph.offset_bytes(off), cl, ps, off, sb)?;
            }
        }
        Ok(())
    }

    fn verify_snapshot(
        &mut self,
        vws: &mut VerifyWorkspace,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos_start.saturating_add(m) > self.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch invalid m={m} at pos={pos_start}"
            )));
        }
        let _ = vws.gpu()?;
        vws.gdn_snap_stage_pending = [false; 3];
        vws.last_verify_gdn_mode = GdnVerifyMode::select(self.num_gdn_layers, m);
        self.verify_snapshot_gdn(vws, vws.last_verify_gdn_mode)?;
        vws.tok_hist_snap = self.slot_tok_hist[0];
        self.verify_copy_ple_snap(vws, true, 0)?;
        let vmax = self.cfg.vocab_size.saturating_sub(1) as i32;
        for (dst, &tok) in vws.last_verify_tokens.iter_mut().zip(toks) {
            *dst = tok.clamp(0, vmax);
        }
        (vws.last_verify_pos_start, vws.last_verify_m, vws.qsa_snap) =
            (pos_start, m, VerifyQsaSnap::default());
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.mark_verify_pending();
        }
        if self.cfg.mixer.qsa_compress > 0 {
            let comp = self.cfg.mixer.qsa_compress as usize;
            let (fb, lb) = (pos_start / comp, (pos_start + m - 1) / comp);
            (vws.qsa_snap.first_blk, vws.qsa_snap.num_blks) = (fb, lb - fb + 1);
            self.verify_copy_qsa_k_idx_snap(vws, true, 0)?;
        }
        Ok(())
    }

    fn verify_prepare_kv_backing(
        &mut self,
        vws: &mut VerifyWorkspace,
        pos_start: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let (straddles, cap) = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => (
                tkv.host_sparse_kv[0].as_ref().is_some_and(|h| !h.migrated)
                    && pos_start < tkv.qsa_vram_cap_tokens
                    && (pos_start + m) > tkv.qsa_vram_cap_tokens,
                tkv.qsa_vram_cap_tokens,
            ),
            _ => (false, self.max_ctx),
        };
        self.ensure_tiered_kv_backing_slot(0, pos_start, m)?;
        if straddles {
            vws.qsa_snap.straddled_migration = true;
        }
        Ok(if straddles { cap - pos_start } else { 0 })
    }

    pub(crate) fn verify_commit(
        &mut self,
        vws: &mut VerifyWorkspace,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let mode = vws.last_verify_gdn_mode;
        if n_valid > vws.last_verify_m || (mode == GdnVerifyMode::PingPongM2 && n_valid == 0) {
            return Err(EngineError::Runtime(format!(
                "commit_verify invalid n_valid={n_valid}"
            )));
        }
        let res = self.verify_commit_inner(vws, n_valid, mode);
        self.set_vws_freeze(vws, false);
        res
    }

    fn verify_commit_inner(
        &mut self,
        vws: &mut VerifyWorkspace,
        n_valid: usize,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let layers_hot = self.packed_moe_hot_slices();
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.commit_verify_routes(n_valid, &mut self.weight_arena, &mut self.runtime, |l| {
                layers_hot[l]
            })?;
        }
        vws.last_verify_gdn_mode = GdnVerifyMode::Standard;
        if n_valid == vws.last_verify_m {
            self.gdn_rec_swapped ^= mode != GdnVerifyMode::Standard;
            vws.qsa_snap.straddled_migration = false;
            return Ok(());
        }
        if mode == GdnVerifyMode::PingPongBatched && self.num_gdn_layers > 0 {
            self.verify_wait_gdn_snap(vws, 0)?;
            let (s_cur, s_spec) = self.gdn_rec_pingpong_addrs(0)?;
            if let Some(gdn) = vws.gpu()?.gdn_replay.as_ref() {
                if n_valid == 0 {
                    let nb = self.num_gdn_layers * 8 * self.cfg.gdn_qkv_dim() as usize;
                    let c = self.gdn_plane_slot0(0)?;
                    self.state_arena.copy_slice_d2d_from_buf(
                        c,
                        self.runtime.compute()?,
                        &gdn.conv_snap,
                        0,
                        nb,
                    )?;
                } else {
                    self.verify_replay_gdn(vws, s_cur, s_spec, n_valid)?;
                    self.gdn_rec_swapped = !self.gdn_rec_swapped;
                }
            }
        }
        self.verify_restore_states(vws, n_valid, mode != GdnVerifyMode::Standard)
    }

    fn verify_restore_states(
        &mut self,
        vws: &mut VerifyWorkspace,
        n_valid: usize,
        skip_gdn: bool,
    ) -> Result<(), EngineError> {
        if !skip_gdn && self.num_gdn_layers > 0 {
            self.verify_wait_gdn_snap(vws, self.num_gdn_layers - 1)?;
            if let Some(rec_snap) = self.gdn_rec_alt.as_ref().map(DeviceBuffer::device_addr) {
                let dst = self.gdn_plane_slot0(1)?.addr();
                self.verify_replay_gdn(vws, rec_snap, dst, n_valid)?;
            }
        }
        self.verify_copy_qsa_k_idx_snap(vws, false, n_valid)?;
        let pos_start = vws.last_verify_pos_start;
        self.slot_tok_hist[0] = vws.tok_hist_snap;
        self.advance_slot_tok_hist(0, &vws.last_verify_tokens[..n_valid]);
        self.verify_copy_ple_snap(vws, false, n_valid)?;
        let valid_end = pos_start + n_valid;
        let straddled = std::mem::take(&mut vws.qsa_snap.straddled_migration);
        let cap = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.qsa_vram_cap_tokens,
            _ => self.max_ctx,
        };
        if straddled && valid_end <= cap {
            self.restore_vram_kv_prefix_from_host(valid_end)?;
        } else if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(hsk) = tkv.host_sparse_kv[0].as_mut().filter(|h| h.migrated) {
                hsk.invalidate_from(valid_end);
            }
        }
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            tkv.kv_alloc.truncate_to_tokens(valid_end);
        }
        vws.last_verify_m = n_valid;
        Ok(())
    }

    fn dispatch_verify_gdn_layer(
        &mut self,
        vws: &mut VerifyWorkspace,
        (l, gl, m, pos_start, replay_row, allow_fuse): (usize, usize, usize, usize, usize, bool),
    ) -> Result<(), EngineError> {
        let gdn_mode = vws.last_verify_gdn_mode;
        if gdn_mode != GdnVerifyMode::PingPongM2 {
            self.verify_wait_gdn_snap(vws, gl)?;
        }
        let TokenMixerWeights::Gdn(gdn) = self.layers[l].token_mixer else {
            return Err(EngineError::Runtime(format!("layer {l} missing GDN")));
        };
        let rec_mode = match gdn_mode {
            GdnVerifyMode::Standard => GdnRecurrentMode::Standard,
            GdnVerifyMode::PingPongM2 => {
                let (s, d) = self.gdn_rec_pingpong_addrs(gl)?;
                GdnRecurrentMode::PingPongM2(s, d)
            }
            GdnVerifyMode::PingPongBatched => {
                let (s, d) = self.gdn_rec_pingpong_addrs(gl)?;
                GdnRecurrentMode::PingPongBatched(s, d)
            }
        };
        let (conv_b, rec_b) = gdn_layer_state_bytes(&self.cfg);
        let conv_addr = self.gdn_plane_slot0(0)?.addr() + (gl * conv_b) as u64;
        let rec_addr = if self.gdn_rec_swapped {
            self.gdn_rec_alt
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing gdn_rec_alt".into()))?
                .device_addr()
        } else {
            self.gdn_plane_slot0(1)?.addr()
        } + (gl * rec_b) as u64;
        let (replay_qkv, a_dst, b_dst) = if gdn_mode == GdnVerifyMode::PingPongM2 {
            (None, self.ws.d_gdn_a.addr(), self.ws.d_gdn_b.addr())
        } else {
            let (qkv, vh) = (
                self.cfg.gdn_qkv_dim() as usize,
                self.cfg.mixer.gdn_num_v_heads as usize,
            );
            let r = vws
                .gpu_mut()?
                .gdn_replay
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN replay unallocated".into()))?;
            let base = gl * MAX_VERIFY_M + replay_row;
            (
                Some(
                    r.replay_qkv
                        .typed_subslice_mut::<u16>(base * qkv * 2, m * qkv)?,
                ),
                r.replay_a.device_addr() + (base * vh * 2) as u64,
                r.replay_b.device_addr() + (base * vh * 2) as u64,
            )
        };
        let (ws, cs, rs, ps) = (self.ws, [conv_addr], [rec_addr], [pos_start as i32]);
        let mut env = super::super::args!(GdnDispatchEnv; catalog: &self.catalog, cfg: &self.cfg,
            weight_arena: &self.weight_arena, ws_arena: &mut self.ws_arena,
            ws: [ws.d_norm, ws.d_gdn_qkv, ws.d_gdn_qkv_conv, ws.d_gdn_z, ws.d_gdn_out],
            gate_type: self.cfg.effective_gdn_gate_type(),
            profile_tags: Some([OP_TAG_GDN_QKV_Z, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_RECURRENT]));
        let sa = super::super::args!(GdnStepArgs; replay_qkv: replay_qkv, a_dst: a_dst, b_dst: b_dst,
            conv_states: &cs, rec_states: &rs, positions: &ps, step_m: m as i32,
            use_fused_ab_conv: allow_fuse, rec_mode: rec_mode);
        let list = self.runtime.compute()?;
        let mi = dispatch_gdn_core(&mut env, list, &gdn, sa)?;
        list.set_profile_tag(OP_TAG_GDN_OUT);
        let (ahc, fuse) = (
            self.dhc_hc[l][0],
            dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], allow_fuse),
        );
        dispatch_linear_or_hc_inject(
            (&self.catalog, &self.weight_arena, &mut self.ws_arena, &ws),
            list,
            ws.d_gdn_out,
            &gdn.out,
            mi,
            (fuse, ahc.post_addr(ws.d_hc_post), ahc.post_stride()),
        )
    }

    fn run_verify_qsa_layer(
        &mut self,
        vws: &mut VerifyWorkspace,
        layer: usize,
        batch: ExecBatch<'_>,
        (m, replay_row, vram_prefix_m): (usize, usize, usize),
        flags: super::super::DhcExecFlags,
    ) -> Result<(), EngineError> {
        let TokenMixerWeights::Qsa(qsa) = self.layers[layer].token_mixer else {
            return Err(EngineError::Runtime(format!("layer {layer} missing QSA")));
        };
        let idx_qk_dim =
            ((self.cfg.mixer.qsa_indexer_heads + 1) * self.cfg.mixer.qsa_indexer_head_dim) as usize;
        let replay_idx = if qsa.idx_qk_w.addr() != 0 && vws.gpu()?.d_qsa_replay_qk.is_some() {
            vws.qsa_snap.replayed = true;
            let rqk = vws.gpu_mut()?.d_qsa_replay_qk.as_mut().expect("checked");
            Some(rqk.typed_subslice_mut::<u16>(
                (qsa.qsa_idx * MAX_VERIFY_M + replay_row) * idx_qk_dim * 2,
                m * idx_qk_dim,
            )?)
        } else {
            None
        };
        let (ahc, fuse) = (
            self.dhc_hc[layer][0],
            dhc_mixer_fuses_hc(&self.cfg, &self.layers[layer], flags.allow_fuse_hc),
        );
        self.run_live_qsa_layer(
            &qsa,
            batch,
            replay_idx,
            (
                flags.use_planar_qkv,
                flags.use_split_gqa,
                flags.target_tile,
                vram_prefix_m,
            ),
            (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride()),
        )
    }

    fn run_verify_chunk(
        &mut self,
        vws: &mut VerifyWorkspace,
        rows: &[i32],
        pos_start: usize,
        replay_row: usize,
        vram_prefix_m: usize,
    ) -> Result<(), EngineError> {
        let (m, af) = (rows.len(), supports_fused_verify_m1_4(rows.len()));
        let flags = self.dhc_flags(
            [af, af, false, false, true, true, m > 1],
            Some(vws.last_verify_gdn_mode),
        );
        let batch = super::super::args!(ExecBatch::Single; slot: 0, m: m, pos_start: pos_start);
        self.run_dhc_ops_loop(
            batch,
            PleTarget::Slot(0, rows, pos_start),
            true,
            None,
            (MoePass::VerifyAt(replay_row), flags),
            |e, op| match op {
                FusedOp::GdnRecurrent { layer, gdn_idx, .. } => {
                    e.dispatch_verify_gdn_layer(
                        vws,
                        (
                            layer as usize,
                            gdn_idx as usize,
                            m,
                            pos_start,
                            replay_row,
                            flags.allow_fuse_hc,
                        ),
                    )?;
                    Ok(true)
                }
                FusedOp::QsaAttention { layer, .. } => {
                    e.run_verify_qsa_layer(
                        vws,
                        layer as usize,
                        batch,
                        (m, replay_row, vram_prefix_m),
                        flags,
                    )?;
                    Ok(true)
                }
                _ => Ok(false),
            },
        )
    }

    /// Runs batched `M=1..=8` Target verification with state snapshot and GPU Top-64 or argmax readout.
    pub(crate) fn verify_batch_core(
        &mut self,
        vws: &mut VerifyWorkspace,
        toks: &[i32],
        pos_start: usize,
        output: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        self.verify_batch_core_impl(vws, toks, pos_start, 0, None, output)
    }

    /// Runs batched `M=1..=8` Target verification skipping `lm_head` on forced interior rows
    /// `0..skip_lm_rows` and applying a GPU bitmask table `[m_tot - skip_lm_rows, stride]` on
    /// the remaining rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched masked DHC verification with forced-row LM-head skipping"
    )]
    pub(crate) fn verify_batch_core_masked(
        &mut self,
        vws: &mut VerifyWorkspace,
        toks: &[i32],
        pos_start: usize,
        skip_lm_rows: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.verify_batch_core_impl(
            vws,
            toks,
            pos_start,
            skip_lm_rows,
            Some(prepare_mask),
            BatchLmOut::TopK64(out_vals, out_ids),
        )
    }

    fn readout_verify_chunk_lm(
        &mut self,
        vws: &mut VerifyWorkspace,
        (lm_start, lm_rows, out_row): (usize, usize, usize),
        full_mask_words: &[u32],
        full_mask_stride: Option<usize>,
        output: &mut BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let t_lm = Instant::now();
        self.run_dhc_final_collapse_rows(self.dhc_xhc_row_slice(lm_start), lm_rows)?;
        if let (Some(stride), BatchLmOut::TopK64(v, ids)) = (full_mask_stride, &mut *output) {
            let mask_slice = &full_mask_words[out_row * stride..(out_row + lm_rows) * stride];
            return self.dhc_readout_batch_lm_masked(
                &mut vws.gpu_mut()?.batch_moe,
                lm_rows,
                true,
                t_lm,
                &mut |dst| {
                    dst.clear();
                    dst.extend_from_slice(mask_slice);
                    Some(stride)
                },
                (
                    &mut v[out_row * GPU_VERIFY_TOPK..],
                    &mut ids[out_row * GPU_VERIFY_TOPK..],
                ),
            );
        }
        let lm_out = match output {
            BatchLmOut::Argmax(ids) => BatchLmOut::Argmax(&mut ids[out_row..]),
            BatchLmOut::TopK64(v, ids) => BatchLmOut::TopK64(
                &mut v[out_row * GPU_VERIFY_TOPK..],
                &mut ids[out_row * GPU_VERIFY_TOPK..],
            ),
        };
        self.dhc_readout_batch_lm(&mut vws.gpu_mut()?.batch_moe, lm_rows, true, t_lm, lm_out)
    }

    fn verify_batch_core_impl(
        &mut self,
        vws: &mut VerifyWorkspace,
        toks: &[i32],
        pos_start: usize,
        skip_lm_rows: usize,
        prepare_mask: Option<MaskPrepFn<'_>>,
        mut output: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let m_tot = toks.len();
        let lm_tot = m_tot.saturating_sub(skip_lm_rows);
        let bad_out = match &output {
            BatchLmOut::TopK64(v, i) => {
                v.len() < lm_tot * GPU_VERIFY_TOPK || i.len() < lm_tot * GPU_VERIFY_TOPK
            }
            BatchLmOut::Argmax(i) => i.len() < lm_tot,
        };
        if !(1..=MAX_VERIFY_M).contains(&m_tot) || lm_tot == 0 || bad_out {
            return Err(EngineError::Runtime(format!(
                "verify_batch invalid m={m_tot} skip={skip_lm_rows} or small output"
            )));
        }
        let mut full_mask_words = Vec::new();
        let full_mask_stride = prepare_mask.and_then(|f| f(&mut full_mask_words));
        let row_b = 8 * self.cfg.hidden_size as usize;
        self.set_vws_freeze(vws, true);
        let res = (|| -> Result<(), EngineError> {
            self.verify_snapshot(vws, toks, pos_start)?;
            let vram_prefix = self.verify_prepare_kv_backing(vws, pos_start, m_tot)?;
            self.ensure_mrope_pos_slot(0, pos_start + m_tot)?;
            let (mut clamped, vmax) = (
                [0; MAX_VERIFY_M],
                self.cfg.vocab_size.saturating_sub(1) as i32,
            );
            for (dst, &tok) in clamped.iter_mut().zip(toks) {
                *dst = tok.clamp(0, vmax);
            }
            let multi_chunk = m_tot > MAX_FUSED_VERIFY_M;
            for (i, rows) in clamped[..m_tot].chunks(MAX_FUSED_VERIFY_M).enumerate() {
                let (row, pos, m) = (
                    i * MAX_FUSED_VERIFY_M,
                    pos_start + i * MAX_FUSED_VERIFY_M,
                    rows.len(),
                );
                if let Some(sb) = self.step_bytes.as_ref() {
                    self.step_tracker
                        .record(StepEvent::GpuPass(sb, pos + m - 1));
                }
                self.stage_dhc_embeddings_slot(0, rows, pos)?;
                self.run_verify_chunk(vws, rows, pos, row, vram_prefix.saturating_sub(row))?;
                self.advance_slot_tok_hist(0, rows);
                if multi_chunk && i == 0 {
                    let list = self.runtime.compute()?;
                    self.ws.d_xhc.copy_d2d_to_buf(
                        &self.ws_arena,
                        list,
                        &mut vws.gpu_mut()?.d_xhc_chunk0,
                        0,
                        m * row_b,
                        None,
                        &[],
                    )?;
                }
                let lm_start = skip_lm_rows.saturating_sub(row);
                if lm_start < m {
                    let lm_rows = m - lm_start;
                    let out_row = (row + lm_start) - skip_lm_rows;
                    self.readout_verify_chunk_lm(
                        vws,
                        (lm_start, lm_rows, out_row),
                        &full_mask_words,
                        full_mask_stride,
                        &mut output,
                    )?;
                }
            }
            if multi_chunk {
                // Reassemble contiguous `ws.d_xhc[0..m_tot]` so MTP sees all verified target rows.
                let m1 = m_tot - MAX_FUSED_VERIFY_M;
                let dst_chunk1 = self.dhc_xhc_row_slice(MAX_FUSED_VERIFY_M);
                let list = self.runtime.compute()?;
                self.ws.d_xhc.copy_d2d_same_arena(
                    &mut self.ws_arena,
                    dst_chunk1,
                    list,
                    m1 * row_b,
                    None,
                    &[],
                )?;
                self.ws.d_xhc.copy_d2d_from_buf(
                    &mut self.ws_arena,
                    list,
                    &vws.gpu()?.d_xhc_chunk0,
                    0,
                    MAX_FUSED_VERIFY_M * row_b,
                    None,
                    &[],
                )?;
            }
            Ok(())
        })();
        if res.is_err() {
            self.set_vws_freeze(vws, false);
        }
        res
    }
}

type MaskPrepFn<'a> = &'a mut dyn FnMut(&mut Vec<u32>) -> Option<usize>;
