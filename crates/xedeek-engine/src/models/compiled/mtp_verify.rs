//! Lazy `VerifyWorkspace` (`0 B` VRAM when unused), `GdnVerifyMode::{PingPongM2, PingPongBatched}`,
//! `M=1..=8` speculative verification (`MAX_FUSED_VERIFY_M = 4` chunking), and 1-launch GDN/QSA/PLE
//! rollback for DHC-4 [`CompiledEngine`] targets paired with embedded 1-layer MTP.

use std::time::Instant;

use xedeek_gpu::{AttnKernels, DeviceBuffer, Event, EventPool};

use crate::causal_target::MAX_VERIFY_M;
use crate::gdn::gdn_layer_state_bytes;
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::BatchLmOut;
use crate::moe::MoePass;
pub use crate::moe::GPU_VERIFY_TOPK;
use crate::ple::runtime::PleTarget;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::ops::dhc::dhc_mixer_fuses_hc;
use super::ops::gdn::{GdnSpecRollback, GdnVerifyMode};
use super::{
    args, pod, BatchDecodeScratch, CompiledEngine, CompiledKvStore, DhcExecFlags, ExecBatch,
    FusedOp, TokenMixerWeights,
};

struct VerifyGpuBuffers {
    gdn_replay: Option<GdnSpecRollback>,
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
        args!(Self; gpu: None, tok_hist_snap: [0, 0], last_verify_tokens: [0; MAX_VERIFY_M],
            last_verify_pos_start: 0, last_verify_m: 0,
            qsa_snap: args!(VerifyQsaSnap; first_blk: 0, num_blks: 0, replayed: false, straddled_migration: false),
            gdn_snap_stage_pending: [false; 3], gdn_snap_mid_layer: 0,
            last_verify_gdn_mode: GdnVerifyMode::Standard, working_set_freeze_held: false)
    }
    fn gpu(&self) -> Result<&VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninit".into()))
    }
    fn gpu_mut(&mut self) -> Result<&mut VerifyGpuBuffers, EngineError> {
        self.gpu
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("VerifyWorkspace uninit".into()))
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
        let (ctx, cfg, ng) = (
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
        let gdn_replay = (ng > 0)
            .then(|| {
                GdnSpecRollback::allocate(
                    &ctx,
                    self.runtime.compute()?,
                    &cfg,
                    &self.layers,
                    ng,
                    false,
                )
            })
            .transpose()?;
        let (d_qsa_k_idx_snap, d_qsa_replay_qk) =
            if n_qsa > 0 && mx.qsa_indexer_heads > 0 && mx.qsa_indexer_head_dim > 0 {
                let hd = mx.qsa_indexer_head_dim as usize;
                let qkd = ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize;
                (
                    Some(alloc(n_qsa * MAX_VERIFY_M * hd * 4)?),
                    Some(alloc(n_qsa * MAX_VERIFY_M * qkd * 2)?),
                )
            } else {
                (None, None)
            };
        let sp = EventPool::new(&ctx, 4)?;
        let ple_s = self
            .ple
            .is_some()
            .then(|| alloc(160 * cfg.hidden_size as usize))
            .transpose()?;
        let xhc0 = alloc(MAX_FUSED_VERIFY_M * 8 * cfg.hidden_size as usize)?;
        let bm = BatchDecodeScratch::alloc(&ctx, MAX_VERIFY_M * GPU_VERIFY_TOPK * 4)?;
        let stages = [sp.create_event()?, sp.create_event()?, sp.create_event()?];
        vws.gpu = Some(
            args!(VerifyGpuBuffers; gdn_replay: gdn_replay, d_qsa_k_idx_snap: d_qsa_k_idx_snap,
            d_qsa_replay_qk: d_qsa_replay_qk, d_ple_conv_hist_snap: ple_s, d_xhc_chunk0: xhc0,
            batch_moe: bm, ev_gdn_src_ready: sp.create_event()?, ev_gdn_snap_stages: stages),
        );
        Ok(())
    }

    fn verify_wait_gdn_snap(
        &mut self,
        vws: &mut VerifyWorkspace,
        gl: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = vws.gpu.as_ref() else {
            return Ok(());
        };
        let need = [true, gl >= 1, gl >= vws.gdn_snap_mid_layer];
        for (s, ok) in need.into_iter().enumerate() {
            if ok && vws.gdn_snap_stage_pending[s] {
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
        rsrc: u64,
        rdst: u64,
        n: usize,
    ) -> Result<(), EngineError> {
        let Some(g) = vws.gpu()?.gdn_replay.as_ref() else {
            return Ok(());
        };
        let st = (
            g.d_conv_snap.device_addr(),
            rsrc,
            self.gdn_plane_slot0(0)?.addr(),
            rdst,
        );
        let rp = (
            g.d_replay_qkv.device_addr(),
            g.d_replay_a.device_addr(),
            g.d_replay_b.device_addr(),
            g.d_layer_ptrs.device_addr(),
        );
        self.dispatch_gdn_replay(st, rp, n, vws.last_verify_pos_start)
    }

    fn verify_snapshot_gdn(
        &mut self,
        vws: &mut VerifyWorkspace,
        mode: GdnVerifyMode,
    ) -> Result<(), EngineError> {
        let ng = self.num_gdn_layers;
        if mode == GdnVerifyMode::PingPongM2 || ng == 0 {
            return Ok(());
        }
        let full = mode == GdnVerifyMode::Standard;
        if full {
            self.sync_gdn_rec_to_primary()?;
        }
        let (clb, rlb) = gdn_layer_state_bytes(&self.cfg);
        let mid = if ng > 2 { (ng / 4).clamp(2, ng) } else { ng };
        vws.gdn_snap_mid_layer = mid;
        let (mut pend, gc, gr) = (
            [true, false, false],
            self.gdn_plane_slot0(0)?,
            self.gdn_plane_slot0(1)?,
        );
        let g = vws.gpu_mut()?;
        g.ev_gdn_src_ready.reset()?;
        self.runtime
            .compute()?
            .barrier(Some(&g.ev_gdn_src_ready), &[])?;
        let gdn = g
            .gdn_replay
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("GDN replay unalloc".into()))?;
        let (cp, ev0, src_ev) = (
            self.runtime.copy()?,
            &g.ev_gdn_snap_stages[0],
            [&g.ev_gdn_src_ready],
        );
        ev0.reset()?;
        let ev_c = ((!full).then_some(ev0), &src_ev[..]);
        self.state_arena.copy_slice_d2d_to_buf(
            gc,
            cp,
            &mut gdn.d_conv_snap,
            (0, ng * clb),
            ev_c,
        )?;
        if full {
            let rec_s = self
                .gdn_rec_alt
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("GDN alt unalloc".into()))?;
            for (s, (a, b)) in [(0, (0, 1)), (1, (1, mid)), (2, (mid, ng))] {
                if b > a {
                    let ev = &g.ev_gdn_snap_stages[s];
                    if s > 0 {
                        ev.reset()?;
                    }
                    let sl = gr.offset_bytes(a * rlb);
                    self.state_arena.copy_slice_d2d_to_buf(
                        sl,
                        cp,
                        rec_s,
                        (a * rlb, (b - a) * rlb),
                        (Some(ev), &[]),
                    )?;
                    pend[s] = true;
                }
            }
        }
        vws.gdn_snap_stage_pending = pend;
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
        let rqk = g.d_qsa_replay_qk.as_ref().map(DeviceBuffer::device_addr);
        let Some(ks) = g.d_qsa_k_idx_snap.as_mut() else {
            return Ok(());
        };
        let (mx, hd) = (
            &self.cfg.mixer,
            self.cfg.mixer.qsa_indexer_head_dim as usize,
        );
        let (ss, cb, qkd) = (
            MAX_VERIFY_M * hd * 4,
            nb * hd * 4,
            ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize,
        );
        let qsa_ls: Vec<_> = self
            .layers
            .iter()
            .filter_map(|l| match l.token_mixer {
                TokenMixerWeights::Qsa(q) => Some((q, self.qsa_k_idx_slot(q.qsa_idx, 0))),
                _ => None,
            })
            .collect();
        let cl = self.runtime.compute()?;
        for (qsa, k_idx) in qsa_ls {
            if k_idx.addr() == 0 {
                continue;
            }
            let (sl, off) = (k_idx.offset_bytes(fb * hd * 4), qsa.qsa_idx * ss);
            if save {
                self.state_arena
                    .copy_slice_d2d_to_buf(sl, cl, ks, (off, cb), (None, &[]))?;
                continue;
            }
            self.state_arena
                .copy_slice_d2d_from_buf(sl, cl, ks, off, cb)?;
            if let (true, Some(rqk)) = (n_valid > 0 && replayed, rqk) {
                let p = pod!(xedeek_gpu::QsaIndexerPrepQkParams;
                    qk_f16 = rqk + (qsa.qsa_idx * MAX_VERIFY_M * qkd * 2) as u64,
                    q_norm = qsa.idx_q_norm.opt_addr().unwrap_or(0), k_norm = qsa.idx_k_norm.opt_addr().unwrap_or(0),
                    k_idx_cache = k_idx.opt_addr().unwrap_or(0), m = n_valid as i32,
                    pos_start_imm = pos0, compress = mx.qsa_compress as i32, eps = self.cfg.rms_norm_eps);
                AttnKernels::new(&self.catalog).qsa_indexer_prep_qk(cl, &p)?;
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
        let Some(pid) = self.planes.ple.filter(|_| self.ple.is_some()) else {
            return Ok(());
        };
        let ph = self
            .state_arena
            .slice(pid, 0)
            .ok_or_else(|| EngineError::Runtime("no PLE hist".into()))?;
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
        pos: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos.saturating_add(m) > self.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch invalid m={m} pos={pos}"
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
            (pos, m, VerifyQsaSnap::default());
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.mark_verify_pending();
        }
        if self.cfg.mixer.qsa_compress > 0 {
            let c = self.cfg.mixer.qsa_compress as usize;
            let (fb, lb) = (pos / c, (pos + m - 1) / c);
            (vws.qsa_snap.first_blk, vws.qsa_snap.num_blks) = (fb, lb - fb + 1);
            self.verify_copy_qsa_k_idx_snap(vws, true, 0)?;
        }
        Ok(())
    }

    fn verify_prepare_kv_backing(
        &mut self,
        vws: &mut VerifyWorkspace,
        pos: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let (straddles, cap) = match &self.kv_store {
            CompiledKvStore::Tiered(t) => (
                t.host_sparse_kv[0].as_ref().is_some_and(|h| !h.migrated)
                    && pos < t.qsa_vram_cap_tokens
                    && pos + m > t.qsa_vram_cap_tokens,
                t.qsa_vram_cap_tokens,
            ),
            _ => (false, self.max_ctx),
        };
        self.ensure_tiered_kv_backing_slot(0, pos, m)?;
        if straddles {
            vws.qsa_snap.straddled_migration = true;
        }
        Ok(if straddles { cap - pos } else { 0 })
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
        self.commit_moe_verify_routes(n_valid)?;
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
                    let (c, cl) = (self.gdn_plane_slot0(0)?, self.runtime.compute()?);
                    self.state_arena
                        .copy_slice_d2d_from_buf(c, cl, &gdn.d_conv_snap, 0, nb)?;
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
            if let Some(rs) = self.gdn_rec_alt.as_ref().map(DeviceBuffer::device_addr) {
                let dst = self.gdn_plane_slot0(1)?.addr();
                self.verify_replay_gdn(vws, rs, dst, n_valid)?;
            }
        }
        self.verify_copy_qsa_k_idx_snap(vws, false, n_valid)?;
        let pos0 = vws.last_verify_pos_start;
        self.slot_tok_hist[0] = vws.tok_hist_snap;
        self.advance_slot_tok_hist(0, &vws.last_verify_tokens[..n_valid]);
        self.verify_copy_ple_snap(vws, false, n_valid)?;
        let (end, straddled) = (
            pos0 + n_valid,
            std::mem::take(&mut vws.qsa_snap.straddled_migration),
        );
        let cap = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.qsa_vram_cap_tokens,
            _ => self.max_ctx,
        };
        if straddled && end <= cap {
            self.restore_vram_kv_prefix_from_host(end)?;
        } else if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(h) = tkv.host_sparse_kv[0].as_mut().filter(|h| h.migrated) {
                h.invalidate_from(end);
            }
        }
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            tkv.kv_alloc.truncate_to_tokens(end);
        }
        vws.last_verify_m = n_valid;
        Ok(())
    }

    fn run_verify_qsa_layer(
        &mut self,
        vws: &mut VerifyWorkspace,
        l: usize,
        batch: ExecBatch<'_>,
        (m, rrow, vram_pfx): (usize, usize, usize),
        fl: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let TokenMixerWeights::Qsa(qsa) = self.layers[l].token_mixer else {
            return Err(EngineError::Runtime(format!("layer {l} missing QSA")));
        };
        let qkd =
            ((self.cfg.mixer.qsa_indexer_heads + 1) * self.cfg.mixer.qsa_indexer_head_dim) as usize;
        let ridx = if qsa.idx_qk_w.addr() != 0 && vws.gpu()?.d_qsa_replay_qk.is_some() {
            vws.qsa_snap.replayed = true;
            let rqk = vws.gpu_mut()?.d_qsa_replay_qk.as_mut().expect("checked");
            Some(rqk.typed_subslice_mut::<u16>(
                (qsa.qsa_idx * MAX_VERIFY_M + rrow) * qkd * 2,
                m * qkd,
            )?)
        } else {
            None
        };
        let (ahc, fuse) = (
            self.dhc_hc[l][0],
            dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], fl.allow_fuse_hc),
        );
        let qf = (
            fl.use_planar_qkv,
            fl.use_split_gqa,
            fl.target_tile,
            vram_pfx,
        );
        let hc = (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride());
        self.run_live_qsa_layer(&qsa, batch, ridx, qf, hc)
    }

    fn run_verify_chunk(
        &mut self,
        vws: &mut VerifyWorkspace,
        rows: &[i32],
        pos: usize,
        rrow: usize,
        vram_pfx: usize,
    ) -> Result<(), EngineError> {
        let (m, af) = (rows.len(), (1..=MAX_FUSED_VERIFY_M).contains(&rows.len()));
        let gm = vws.last_verify_gdn_mode;
        let fl = self.dhc_flags([af, af, false, false, true, true, m > 1], Some(gm));
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start: pos,
        };
        std::mem::swap(&mut self.spec.gdn_rollback, &mut vws.gpu_mut()?.gdn_replay);
        let res = self.run_dhc_ops_loop(
            batch,
            PleTarget::Slot(0, rows, pos),
            true,
            None,
            (MoePass::VerifyAt(rrow), fl),
            |e, op| match op {
                FusedOp::GdnRecurrent { gdn_idx, .. } => {
                    if gm != GdnVerifyMode::PingPongM2 {
                        e.verify_wait_gdn_snap(vws, gdn_idx as usize)?;
                    }
                    Ok(false)
                }
                FusedOp::QsaAttention { layer, .. } => {
                    e.run_verify_qsa_layer(vws, layer as usize, batch, (m, rrow, vram_pfx), fl)?;
                    Ok(true)
                }
                _ => Ok(false),
            },
        );
        std::mem::swap(&mut self.spec.gdn_rollback, &mut vws.gpu_mut()?.gdn_replay);
        res
    }

    fn readout_verify_chunk_lm(
        &mut self,
        vws: &mut VerifyWorkspace,
        (lm_start, lm_rows, out_row): (usize, usize, usize),
        mask_w: &[u32],
        mask_st: Option<usize>,
        out: &mut BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let t_lm = Instant::now();
        self.run_dhc_final_collapse_rows(self.dhc_xhc_row_slice(lm_start), lm_rows)?;
        let lm_out = match out {
            BatchLmOut::Argmax(i) => BatchLmOut::Argmax(&mut i[out_row..]),
            BatchLmOut::TopK64(v, i) => BatchLmOut::TopK64(
                &mut v[out_row * GPU_VERIFY_TOPK..],
                &mut i[out_row * GPU_VERIFY_TOPK..],
            ),
        };
        let mut prep_fn = |dst: &mut Vec<u32>| {
            let st = mask_st?;
            dst.clear();
            dst.extend_from_slice(&mask_w[out_row * st..(out_row + lm_rows) * st]);
            Some(st)
        };
        let prep = mask_st.is_some().then_some(&mut prep_fn as MaskPrep<'_>);
        self.dhc_readout_batch(&mut vws.gpu_mut()?.batch_moe, lm_rows, t_lm, prep, lm_out)
    }

    /// Runs batched `M=1..=8` Target verification with state snapshot, optional forced-row
    /// `lm_head` skip, optional GPU bitmask, and Top-64 or argmax readout.
    pub(crate) fn verify_batch_core(
        &mut self,
        vws: &mut VerifyWorkspace,
        toks: &[i32],
        (pos0, skip): (usize, usize),
        prep: Option<MaskPrep<'_>>,
        mut out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let (m_tot, lm_tot) = (toks.len(), toks.len().saturating_sub(skip));
        let bad = match &out {
            BatchLmOut::TopK64(v, i) => {
                v.len() < lm_tot * GPU_VERIFY_TOPK || i.len() < lm_tot * GPU_VERIFY_TOPK
            }
            BatchLmOut::Argmax(i) => i.len() < lm_tot,
        };
        if !(1..=MAX_VERIFY_M).contains(&m_tot) || lm_tot == 0 || bad {
            return Err(EngineError::Runtime(format!(
                "verify_batch invalid m={m_tot} skip={skip}"
            )));
        }
        let mut mask_w = Vec::new();
        let mask_st = prep.and_then(|f| f(&mut mask_w));
        let row_b = 8 * self.cfg.hidden_size as usize;
        self.set_vws_freeze(vws, true);
        let res = (|| -> Result<(), EngineError> {
            self.verify_snapshot(vws, toks, pos0)?;
            let vram_pfx = self.verify_prepare_kv_backing(vws, pos0, m_tot)?;
            self.ensure_mrope_pos_slot(0, pos0 + m_tot)?;
            let cl = self.clamp_tokens(toks);
            let multi = m_tot > MAX_FUSED_VERIFY_M;
            for (i, rows) in cl.chunks(MAX_FUSED_VERIFY_M).enumerate() {
                let (row, pos, m) = (
                    i * MAX_FUSED_VERIFY_M,
                    pos0 + i * MAX_FUSED_VERIFY_M,
                    rows.len(),
                );
                if let Some(sb) = self.step_bytes.as_ref() {
                    self.step_tracker
                        .record(StepEvent::GpuPass(sb, pos + m - 1));
                }
                self.stage_dhc_embeddings_slot(0, rows, pos)?;
                self.run_verify_chunk(vws, rows, pos, row, vram_pfx.saturating_sub(row))?;
                self.advance_slot_tok_hist(0, rows);
                if multi && i == 0 {
                    let cl = self.runtime.compute()?;
                    let c0 = &mut vws.gpu_mut()?.d_xhc_chunk0;
                    self.ws.d_xhc.copy_d2d_to_buf(
                        &self.ws_arena,
                        cl,
                        c0,
                        0,
                        m * row_b,
                        None,
                        &[],
                    )?;
                }
                let lm_s = skip.saturating_sub(row);
                if lm_s < m {
                    let dims = (lm_s, m - lm_s, (row + lm_s) - skip);
                    self.readout_verify_chunk_lm(vws, dims, &mask_w, mask_st, &mut out)?;
                }
            }
            if multi {
                // Reassemble contiguous `ws.d_xhc[0..m_tot]` so MTP sees all verified target rows.
                let dst1 = self.dhc_xhc_row_slice(MAX_FUSED_VERIFY_M);
                self.ws_d2d(self.ws.d_xhc, dst1, (m_tot - MAX_FUSED_VERIFY_M) * row_b)?;
                let (cl, c0) = (self.runtime.compute()?, &vws.gpu()?.d_xhc_chunk0);
                let nb = MAX_FUSED_VERIFY_M * row_b;
                self.ws
                    .d_xhc
                    .copy_d2d_from_buf(&mut self.ws_arena, cl, c0, 0, nb, None, &[])?;
            }
            Ok(())
        })();
        if res.is_err() {
            self.set_vws_freeze(vws, false);
        }
        res
    }
}

type MaskPrep<'a> = &'a mut dyn FnMut(&mut Vec<u32>) -> Option<usize>;
