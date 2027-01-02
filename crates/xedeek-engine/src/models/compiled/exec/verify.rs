//! Speculative verify/commit, GDN/Mamba-2/GDP snapshot & rollback, WideResidual masked Top-64
//! verify, and embedded MTP host bridge for [`CompiledEngine`].

use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::gdn::{dispatch_gdn_restore_and_replay, gdn_layer_state_bytes};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::moe::MoePass;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::ops::mamba2::{plan_mamba2_commit, Mamba2CommitAction, Mamba2SpecRollback};
use super::super::ops::{dispatch_snapshot_gdn_slot0, GdnSpecRollback};
use super::super::{
    args, CompiledEngine, CompiledKvStore, CompiledLmMode, CompiledWsSlices, ExecBatch,
    WIDE_VERIFY_MAX_K,
};
use super::ResidualAdapter;

/// Borrowed view of host [`CompiledEngine`] resources needed by `EmbeddedMtpRunner`.
pub(crate) struct MtpHostRef<'a> {
    pub(crate) cfg: xedeek_core::ModelConfig,
    pub(crate) model_dir: &'a std::path::Path,
    pub(crate) catalog: &'a xedeek_gpu::KernelCatalog,
    pub(crate) runtime: &'a mut xedeek_gpu::L0Runtime,
    pub(crate) weight_arena: &'a xedeek_gpu::DeviceArena,
    pub(crate) ws_arena: &'a mut xedeek_gpu::DeviceArena,
    pub(crate) ws: CompiledWsSlices,
    pub(crate) lm_head: crate::linear_dispatch::LinearWeight,
    pub(crate) embed_tokens_f16: &'a [u8],
    pub(crate) moe: Option<&'a mut crate::moe::MoeExecutor>,
}

impl CompiledEngine {
    pub(crate) fn mtp_host(&mut self) -> MtpHostRef<'_> {
        args!(MtpHostRef; cfg: self.cfg, model_dir: &self.model_dir, catalog: &self.catalog,
            runtime: &mut self.runtime, weight_arena: &self.weight_arena, ws_arena: &mut self.ws_arena,
            ws: self.ws, lm_head: self.dhc_final.lm_head, embed_tokens_f16: &self.embed_tokens_f16,
            moe: self.moe.exec.as_mut())
    }

    pub(crate) fn record_step_event(&mut self, ev: StepEvent<'_>) {
        self.step_tracker.record(ev);
    }

    pub(crate) fn truncate_tiered_kv_pool_slot0(&mut self, pos: usize) {
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(p) = tkv.kv_pool.as_mut() {
                p.pool.truncate_to_tokens(0, pos);
            }
        }
    }

    pub(crate) fn ensure_gdn_rec_alt(&mut self) -> Result<(), EngineError> {
        if self.num_gdn_layers == 0 || self.gdn_rec_alt.is_some() {
            return Ok(());
        }
        let n = self.num_gdn_layers * gdn_layer_state_bytes(&self.cfg).1;
        self.gdn_rec_alt = Some(self.runtime.alloc_device_aligned(n)?);
        Ok(())
    }

    pub(crate) fn gdn_plane_slot0(&self, idx: usize) -> Result<DevSlice, EngineError> {
        let p = self
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("no GDN planes".into()))?;
        self.state_arena
            .slice(p[idx], 0)
            .ok_or_else(|| EngineError::Runtime("no GDN slot0".into()))
    }

    pub(crate) fn gdn_rec_pingpong_addrs(&self, gdn_idx: usize) -> Result<(u64, u64), EngineError> {
        let alt = self
            .gdn_rec_alt
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN alt unalloc".into()))?;
        let off = (gdn_idx * gdn_layer_state_bytes(&self.cfg).1) as u64;
        let (p, s) = (
            self.gdn_plane_slot0(1)?.addr() + off,
            alt.device_addr() + off,
        );
        Ok(if self.gdn_rec_swapped { (s, p) } else { (p, s) })
    }

    pub(crate) fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
        if !self.gdn_rec_swapped || self.num_gdn_layers == 0 {
            return Ok(());
        }
        let alt = self
            .gdn_rec_alt
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN alt unalloc".into()))?;
        let (rec, cl) = (self.gdn_plane_slot0(1)?, self.runtime.compute()?);
        let len = self.num_gdn_layers * gdn_layer_state_bytes(&self.cfg).1;
        self.state_arena
            .copy_slice_d2d_from_buf(rec, cl, alt, 0, len)?;
        self.gdn_rec_swapped = false;
        Ok(())
    }

    fn gdp_state_sizes(&self) -> (usize, usize, usize) {
        let gh = self.cfg.nemochonk.gdp_num_heads as usize;
        (4 * gh * 704 * 2, gh * 64 * 128 * 4, gh * 704 * 2)
    }

    fn snap_gdp(
        &mut self,
        col: usize,
        dst: DevSlice,
        st: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        let (cl, a) = (self.runtime.compute()?, &mut self.ws_arena);
        for (i, ids) in self.planes.gdp.iter().enumerate() {
            let d = dst.offset_bytes(i * st);
            self.state_arena
                .copy_plane_to_arena((ids[col], 0), (a, d), cl, len)?;
        }
        Ok(())
    }

    pub(crate) fn snapshot_gdp_conv_pre(&mut self, chunk_slot: usize) -> Result<(), EngineError> {
        let (cb, _, _) = self.gdp_state_sizes();
        let dst = self
            .ws
            .d_gdp_snap_conv
            .offset_bytes(chunk_slot * self.planes.gdp.len() * cb);
        self.snap_gdp(0, dst, cb, cb)
    }

    pub(crate) fn rollback_gdp_after_verify(
        &mut self,
        pos: usize,
        acc: usize,
        k: usize,
    ) -> Result<(), EngineError> {
        if acc >= k {
            return Ok(());
        }
        let ((cb, rb, tb), cl) = (self.gdp_state_sizes(), self.runtime.compute()?);
        let (n, two, a, sa) = (
            self.planes.gdp.len(),
            k >= 4,
            &self.ws_arena,
            &mut self.state_arena,
        );
        let mut cp =
            |id, off, src, len| sa.copy_from_arena_to_plane((id, 0, off), (a, src), cl, len);
        for (i, &[cid, rid]) in self.planes.gdp.iter().enumerate() {
            let rsrc = self
                .ws
                .d_gdp_snap_rec
                .offset_bytes((i * WIDE_VERIFY_MAX_K + acc) * rb);
            cp(rid, 0, rsrc, rb)?;
            let s0 = self.ws.d_gdp_snap_conv.offset_bytes(i * cb);
            let s1 = self.ws.d_gdp_snap_conv.offset_bytes((n + i) * cb);
            let (base, end_j) = if two && acc < 4 {
                // Chunk 1 overwrote conv ring taps; restore post-chunk-0 ring first, then roll
                // back taps `(acc + 1)..=3` to pre-chunk-0 (`s0`).
                cp(cid, 0, s1, cb)?;
                (s0, 3)
            } else {
                (if two { s1 } else { s0 }, k)
            };
            for j in (acc + 1)..=end_j {
                let s = ((pos + j) % 4) * tb;
                cp(cid, s, base.offset_bytes(s), tb)?;
            }
        }
        Ok(())
    }

    pub(crate) fn transfer_gdp_checkpoint(&mut self, save: bool) -> Result<(), EngineError> {
        let (cb, rb, _) = self.gdp_state_sizes();
        if save {
            self.cache
                .gdp_ckpt_bytes
                .resize(self.planes.gdp.len() * (cb + rb), 0);
        }
        if self.cache.h_gdp_ckpt_stage.is_none() {
            self.cache.h_gdp_ckpt_stage =
                Some(self.runtime.alloc_pinned_aligned(rb.max(cb).max(256))?);
        }
        let st = self
            .cache
            .h_gdp_ckpt_stage
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("no stage".into()))?;
        let (cl, mut off) = (self.runtime.compute()?, 0usize);
        for &[cid, rid] in &self.planes.gdp {
            for (id, len) in [(cid, cb), (rid, rb)] {
                let buf = &mut self.cache.gdp_ckpt_bytes[off..off + len];
                if save {
                    self.state_arena.copy_plane_slot_d2h(cl, st, id, 0, len)?;
                    buf.copy_from_slice(&st.as_bytes()[..len]);
                } else {
                    self.state_arena.copy_plane_slot_h2d(cl, st, id, 0, buf)?;
                }
                off += len;
            }
        }
        Ok(())
    }

    pub(crate) fn ws_d2d(
        &mut self,
        src: DevSlice,
        dst: DevSlice,
        bytes: usize,
    ) -> Result<(), EngineError> {
        let cl = self.runtime.compute()?;
        Ok(src.copy_d2d_same_arena(&mut self.ws_arena, dst, cl, bytes, None, &[])?)
    }

    pub(crate) fn forward_wide_verify_topk64_masked(
        &mut self,
        tokens: &[i32],
        pos: usize,
        skip: usize,
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.wait_pending_moe_promo()?;
        let m = tokens.len();
        let lm_rows = m
            .checked_sub(skip)
            .filter(|&n| n > 0 && m <= MAX_VERIFY_M)
            .ok_or_else(|| {
                EngineError::Runtime(format!("wide_verify invalid m={m} skip={skip}"))
            })?;
        let db = self.cfg.hidden_size as usize * 2;
        if m <= 4 {
            if m > 1 {
                self.snapshot_gdp_conv_pre(0)?;
            }
            let _ = self.run_wide_trunk_and_readout(tokens, pos, true, m > 1, &[])?;
        } else {
            // Split `m = 5..=8` into two <=4 chunks so the 4-tap GDP conv ring has lossless
            // pre-chunk-0 and pre-chunk-1 snapshots while assembling contiguous `ws.d_norm[0..m]`.
            self.snapshot_gdp_conv_pre(0)?;
            let _ = self.run_wide_trunk_and_readout(&tokens[..4], pos, true, true, &[])?;
            self.ws_d2d(self.ws.d_norm, self.ws.d_mtp_x, 4 * db)?;
            self.snapshot_gdp_conv_pre(1)?;
            let (_, rb, _) = self.gdp_state_sizes();
            let dst = self.ws.d_gdp_snap_rec.offset_bytes(3 * rb);
            self.snap_gdp(1, dst, WIDE_VERIFY_MAX_K * rb, rb)?;
            let orig = self.ws.d_gdp_snap_rec;
            if !orig.is_null() {
                self.ws.d_gdp_snap_rec = orig.offset_bytes(4 * rb);
            }
            let res = self.run_wide_trunk_and_readout(&tokens[4..], pos + 4, true, true, &[]);
            self.ws.d_gdp_snap_rec = orig;
            res?;
            let x4 = self.ws.d_mtp_x.offset_bytes(4 * db);
            self.ws_d2d(self.ws.d_norm, x4, (m - 4) * db)?;
            self.ws_d2d(self.ws.d_mtp_x, self.ws.d_norm, m * db)?;
        }
        self.readout_topk64_masked(ResidualAdapter::WideRes, (skip, lm_rows), prep, vals, ids)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared Top-64 prefill_aux and verify_batch execution path"
    )]
    pub(crate) fn forward_topk64(
        &mut self,
        tokens: &[i32],
        pos: usize,
        pass: MoePass,
        aux_ids: &[u32],
        capture_aux: bool,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let m = tokens.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "verify_batch invalid m={m} pos={pos}"
            )));
        }
        let a = self.residual_adapter();
        self.ensure_mrope_pos_slot(0, pos + m)?;
        let do_aux = capture_aux && !aux_ids.is_empty();
        if do_aux {
            let (ctx, h, nl) = (
                self.runtime.context().clone(),
                self.cfg.hidden_size as usize,
                self.layers.len() + 1,
            );
            self.spec
                .aux
                .ensure_allocated(&ctx, MAX_VERIFY_M, aux_ids, h, nl)?;
        }
        let rec_replay = pass == MoePass::Verify && self.num_gdn_layers > 0;
        if rec_replay {
            if self.spec.gdn_rollback.is_none() {
                let (ctx, cl) = (self.runtime.context().clone(), self.runtime.compute()?);
                self.spec.gdn_rollback = Some(GdnSpecRollback::allocate(
                    &ctx,
                    cl,
                    &self.cfg,
                    &self.layers,
                    self.num_gdn_layers,
                    true,
                )?);
            }
            self.snapshot_gdn_slot0()?;
        }
        if pass == MoePass::Verify && self.planes.mamba2.is_some() {
            self.snapshot_mamba2_slot0(tokens)?;
        }
        self.prepare_paged_write_slot(0, pos, pos + m)?;
        self.stage_embeddings(a, (0, pos), tokens)?;
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start: pos,
        };
        let fl = (do_aux, rec_replay, false);
        self.run_on_compute(batch, (CompiledLmMode::AllRows, pass), fl, &[], None)?;
        let (sl, re) = self.std_lm_in(m);
        self.lm_topk64_masked(sl, m, re, &mut |_| None, vals, ids)?;
        if pass == MoePass::Verify {
            (self.spec.last_verify_pos_start, self.spec.last_verify_m) = (pos, m);
        }
        self.cache.last_slot_argmax[0] = ids
            .get((m - 1) * LM_VERIFY_TOPK)
            .copied()
            .map(|t| (pos + m, t));
        Ok(self.spec.aux.addr())
    }

    fn gdn_slot0_pair(&self) -> Result<(u64, u64), EngineError> {
        Ok((
            self.gdn_plane_slot0(0)?.addr(),
            self.gdn_plane_slot0(1)?.addr(),
        ))
    }

    pub(crate) fn dispatch_gdn_replay(
        &mut self,
        st: (u64, u64, u64, u64),
        rp: (u64, u64, u64, u64),
        n_valid: usize,
        pos: usize,
    ) -> Result<(), EngineError> {
        let cl = self.runtime.compute()?;
        dispatch_gdn_restore_and_replay(
            &self.catalog,
            cl,
            &self.cfg,
            self.num_gdn_layers,
            st,
            rp,
            (n_valid, pos),
        )
    }

    fn snapshot_gdn_slot0(&mut self) -> Result<(), EngineError> {
        let Some(rb) = self
            .spec
            .gdn_rollback
            .as_ref()
            .filter(|_| self.planes.gdn.is_some())
        else {
            return Ok(());
        };
        let Some(rec) = rb.d_rec_snap.as_ref() else {
            return Ok(());
        };
        let dst = (rb.d_conv_snap.device_addr(), rec.device_addr());
        let (src, cl) = (self.gdn_slot0_pair()?, self.runtime.compute()?);
        dispatch_snapshot_gdn_slot0(&self.catalog, cl, &self.cfg, self.num_gdn_layers, src, dst)
    }

    fn replay_gdn_slot0(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let (c0, r0) = self.gdn_slot0_pair()?;
        let rb = self
            .spec
            .gdn_rollback
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("no GDN rb".into()))?;
        let rec = rb
            .d_rec_snap
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("no GDN rec snap".into()))?;
        let st = (rb.d_conv_snap.device_addr(), rec.device_addr(), c0, r0);
        let rp = (
            rb.d_replay_qkv.device_addr(),
            rb.d_replay_a.device_addr(),
            rb.d_replay_b.device_addr(),
            rb.d_layer_ptrs.device_addr(),
        );
        self.dispatch_gdn_replay(st, rp, n_valid, self.spec.last_verify_pos_start)
    }

    fn truncate_kv_and_dc(&mut self, end: usize) {
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.truncate_to_tokens(end);
        }
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.truncate_and_clear(end);
        }
    }

    pub(crate) fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let prev_m = self.spec.last_verify_m;
        if n_valid > prev_m {
            return Err(EngineError::Runtime(format!(
                "commit_verify {n_valid} > {prev_m}"
            )));
        }
        self.truncate_kv_and_dc(self.spec.last_verify_pos_start + n_valid);
        self.spec.last_verify_m = n_valid;
        if n_valid < prev_m && self.num_gdn_layers > 0 {
            self.replay_gdn_slot0(n_valid)?;
        }
        self.commit_moe_verify_routes(n_valid)?;
        if let Some(m2) = self.planes.mamba2 {
            self.rollback_mamba2_slot0(m2, prev_m, n_valid)?;
        }
        Ok(())
    }

    fn snapshot_mamba2_slot0(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        let Some(m2) = self.planes.mamba2 else {
            return Ok(());
        };
        if self.spec.mamba2_rollback.is_none() {
            let ctx = self.runtime.context().clone();
            self.spec.mamba2_rollback =
                Some(Mamba2SpecRollback::allocate(&ctx, &self.state_arena, m2)?);
        }
        if let Some(rb) = self.spec.mamba2_rollback.as_mut() {
            rb.snapshot_slot0(&self.state_arena, m2, self.runtime.compute()?, tokens)?;
        }
        Ok(())
    }

    fn rollback_mamba2_slot0(
        &mut self,
        m2: [usize; 2],
        prev_m: usize,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        let act = plan_mamba2_commit(prev_m, n_valid, self.spec.last_verify_pos_start);
        if matches!(act, Mamba2CommitAction::NoOp) {
            return Ok(());
        }
        let mut rtoks = [0i32; MAX_VERIFY_M];
        {
            let rb = self
                .spec
                .mamba2_rollback
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("no M2 rb".into()))?;
            rb.restore_slot0(&mut self.state_arena, m2, self.runtime.compute()?)?;
            rtoks[..n_valid].copy_from_slice(&rb.verify_tokens()[..n_valid]);
        }
        self.cache.last_slot_argmax[0] = None;
        if let Mamba2CommitAction::RestoreAndReplay { pos_start, n_valid } = act {
            self.truncate_kv_and_dc(pos_start);
            if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
                kv.ensure_tokens_slot(0, self.runtime.compute()?, pos_start + n_valid)?;
            }
            let a = self.residual_adapter();
            self.stage_embeddings(a, (0, pos_start), &rtoks[..n_valid])?;
            let pass = if n_valid == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            };
            let batch = ExecBatch::Single {
                slot: 0,
                m: n_valid,
                pos_start,
            };
            self.run_on_compute(
                batch,
                (CompiledLmMode::Skip, pass),
                (false, false, false),
                &[],
                None,
            )?;
        }
        Ok(())
    }
}
