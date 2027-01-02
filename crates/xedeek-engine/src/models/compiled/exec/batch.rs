//! Unified masked `B >= 1` continuous-batching decode driver, batched Top-64 LM readout,
//! prefix-cache metadata, and per-slot/engine state reset for [`CompiledEngine`].

use std::time::Instant;

use bytemuck::cast_slice;

use crate::causal_target::DevSlice;
use crate::lm_head::{BatchLmOut, LM_VERIFY_TOPK};
use crate::moe::{MoePass, GPU_VERIFY_TOPK};
use crate::ple::runtime::{DecodeSlotInput, PleTarget};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::ops::dispatch_attnres_lm_row;
use super::super::{
    args, BatchDecodeScratch, CompiledEngine, CompiledKvStore, CompiledLmMode, CompiledSlotState,
    ExecBatch, INKLING_UNPADDED_VOCAB,
};
use super::{dhc_lm_ctx, ResidualAdapter};

type MaskPrep<'a> = &'a mut dyn FnMut(&mut Vec<u32>) -> Option<usize>;

impl CompiledEngine {
    pub(super) fn readout_topk64_masked(
        &mut self,
        a: ResidualAdapter,
        (base, rows): (usize, usize),
        prep: MaskPrep<'_>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        match a {
            ResidualAdapter::Dhc4 => {
                let t = Instant::now();
                self.run_dhc_final_collapse_rows(self.dhc_xhc_row_slice(base), rows)?;
                let cap = self.max_slots.max(1) * GPU_VERIFY_TOPK * 4;
                let mut sc = match self.batch_scratch.take() {
                    Some(s) => s,
                    None => BatchDecodeScratch {
                        h_topk_vals: self.runtime.alloc_pinned_aligned(cap)?,
                        h_topk_ids: self.runtime.alloc_pinned_aligned(cap)?,
                    },
                };
                let out = BatchLmOut::TopK64(vals, ids);
                let res = self.dhc_readout_batch(&mut sc, rows, t, Some(prep), out);
                self.batch_scratch = Some(sc);
                res
            }
            ResidualAdapter::AttnRes => self.finish_attnres_topk64_at(base, rows, prep, vals, ids),
            ResidualAdapter::WideRes => {
                let d = self.cfg.hidden_size as usize;
                let sl = self.ws.d_norm.offset_bytes(base * d * 2);
                self.lm_topk64_masked(sl, rows, d, prep, vals, ids)
            }
            ResidualAdapter::Standard => {
                let (sl, re) = self.std_lm_in(rows);
                self.lm_topk64_masked(sl, rows, re, prep, vals, ids)
            }
        }
    }

    pub(crate) fn lm_topk64_masked(
        &mut self,
        slice: DevSlice,
        m: usize,
        row_elems: usize,
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (lm_in, cl) = (
            slice.as_typed_ref::<u16>(&self.ws_arena, m * row_elems)?,
            self.runtime.compute()?,
        );
        let lm = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lm.forward_verify_topk64_masked(&self.catalog, cl, lm_in, m, prep, vals, ids)
    }

    pub(crate) fn dhc_readout_batch(
        &mut self,
        sc: &mut BatchDecodeScratch,
        m: usize,
        t: Instant,
        prep: Option<MaskPrep<'_>>,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let (av, st) = (
            self.cfg.active_lm_head_vocab as usize,
            (&mut sc.h_topk_vals, &mut sc.h_topk_ids),
        );
        match (prep, out) {
            (Some(p), BatchLmOut::TopK64(vals, ids)) => dhc_lm_ctx!(self).readout_batch_masked(
                &mut self.bitmask_staging,
                st,
                m,
                av,
                p,
                vals,
                ids,
            )?,
            (_, out) => dhc_lm_ctx!(self).readout_batch(st, m, out)?,
        }
        self.step_tracker.record(StepEvent::LmHead(t.elapsed()));
        Ok(())
    }

    fn finish_attnres_topk64_at(
        &mut self,
        base: usize,
        b: usize,
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (h, av) = (
            self.cfg.hidden_size as usize,
            (self.cfg.active_lm_head_vocab as usize).min(INKLING_UNPADDED_VOCAB),
        );
        let (mut mw, ar) = (
            Vec::new(),
            self.attn_res
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("no AR".into()))?,
        );
        let stride = prep(&mut mw);
        let (cl, cat, wa, ws) = (
            self.runtime.compute()?,
            &self.catalog,
            &self.weight_arena,
            self.ws,
        );
        let cmp = |a: &(f32, i32), b: &(f32, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        for row in 0..b {
            let (r_in, a) = (
                ws.d_norm.offset_bytes((base + row) * h * 2),
                &mut self.ws_arena,
            );
            dispatch_attnres_lm_row(
                cat,
                cl,
                wa,
                a,
                &ws,
                &ar.globals.lm_head,
                (r_in, &self.cfg, true),
            )?;
            ws.d_logits
                .copy_d2h(a, cl, &mut ar.h_logits_f32, 0, av * 4, None, &[])?;
            cl.synchronize()?;
            let rm = stride.and_then(|st| mw.get(row * st..(row + 1) * st));
            let logits = cast_slice::<u8, f32>(&ar.h_logits_f32.as_bytes()[..av * 4]);
            let allow = |i: usize| {
                rm.is_none_or(|m| m.get(i >> 5).is_some_and(|&w| (w >> (i & 31)) & 1 != 0))
            };
            let mut ps: Vec<_> = logits
                .iter()
                .enumerate()
                .filter(|&(i, _)| allow(i))
                .map(|(i, &v)| (v, i as i32))
                .collect();
            let (tk, k) = (LM_VERIFY_TOPK, LM_VERIFY_TOPK.min(ps.len()));
            if k > 0 {
                ps.select_nth_unstable_by(k - 1, cmp);
                ps[..k].sort_unstable_by(cmp);
            }
            for j in 0..tk {
                (vals[row * tk + j], ids[row * tk + j]) =
                    ps.get(j).copied().unwrap_or((f32::NEG_INFINITY, -1));
            }
        }
        Ok(())
    }

    pub(crate) fn forward_batch_decode_masked(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (a, b) = (self.residual_adapter(), slots.len());
        let is_dhc = a == ResidualAdapter::Dhc4;
        let bad = b == 0
            || b > self.max_slots
            || tokens.len() != b
            || positions.len() != b
            || slots.iter().any(|&s| s >= self.max_slots)
            || (!is_dhc && positions.iter().any(|&p| p >= self.max_ctx))
            || (is_dhc && (vals.len() < b * GPU_VERIFY_TOPK || ids.len() < b * GPU_VERIFY_TOPK));
        if bad {
            return Err(EngineError::Runtime(format!("batch_decode invalid b={b}")));
        }
        for (&slot, &pos) in slots.iter().zip(positions) {
            self.prepare_slot_backing(a, (slot, pos, 1))?;
        }
        let batch = if b == 1 {
            ExecBatch::Single {
                slot: slots[0],
                m: 1,
                pos_start: positions[0],
            }
        } else {
            ExecBatch::Multi { slots, positions }
        };
        if is_dhc {
            let cl = self.clamp_tokens(tokens);
            let dec: Vec<_> = (0..b)
                .map(
                    |i| args!(DecodeSlotInput; slot_id: slots[i], tok_id: cl[i], pos: positions[i]),
                )
                .collect();
            if let Some(sb) = self.step_bytes.as_ref() {
                let p = positions.iter().copied().max().unwrap_or(0);
                self.step_tracker.record(StepEvent::GpuPass(sb, p));
            }
            self.stage_embeddings(a, (0, usize::MAX), &cl)?;
            let ple = if b == 1 {
                PleTarget::Slot(slots[0], &cl[..1], positions[0])
            } else {
                PleTarget::Batch(&dec)
            };
            let raw = if b == 1 {
                [true, true, false, false, true, false, false]
            } else {
                [false, false, false, false, true, false, true]
            };
            let fl = self.dhc_flags(raw, None);
            self.run_dhc_program_live(batch, ple, false, MoePass::Decode, fl)?;
            for i in 0..b {
                self.push_slot_tok_m1(slots[i], positions[i], cl[i]);
            }
        } else {
            let st_sp = if b == 1 {
                (slots[0], positions[0])
            } else {
                (0, usize::MAX)
            };
            self.stage_embeddings(a, st_sp, tokens)?;
            let lp = (CompiledLmMode::AllRows, MoePass::Decode);
            self.run_on_compute(batch, lp, (false, false, false), &[], None)?;
            for i in 0..b {
                self.record_slot_progress(a, (slots[i], positions[i]), &tokens[i..=i], true);
            }
        }
        self.readout_topk64_masked(a, (0, b), prep, vals, ids)
    }

    pub(crate) fn prefix_cache_meta(&self) -> crate::prefix_cache::store::HostCacheMeta {
        use crate::prefix_cache::store::{tiered_external_kv_kind, ExternalKvKind, HostCacheMeta};
        let (cap, ext) = match &self.kv_store {
            CompiledKvStore::Arena { .. } => (self.vram_kv_tokens, ExternalKvKind::None),
            CompiledKvStore::Paged(kv) => (
                self.max_ctx,
                ExternalKvKind::Paged {
                    bytes_per_page: kv.bytes_per_page(),
                },
            ),
            CompiledKvStore::Tiered(t) => (
                t.qsa_vram_cap_tokens,
                tiered_external_kv_kind(&self.cfg, t.kv_quant, t.kv_layers.len()),
            ),
        };
        let rewind = self.state_arena.can_rewind_in_place(1, 2) && self.ple.is_none();
        args!(HostCacheMeta; max_ctx: self.max_ctx, vram_kv_cap_tokens: cap,
            prefill_plan: self.prefill_plan, can_rewind_default: rewind, external_kv: ext)
    }

    pub(crate) fn prefix_model_fingerprint(&self, hf_dir: &std::path::Path) -> String {
        use crate::linear_dispatch::WeightQuant;
        use crate::prefix_cache::store::{
            compute_precision_digest, format_moe_pruning_fingerprint, prefill_arith_tag,
        };
        let dir_fp = if self.hf_fingerprint.is_empty() {
            xedeek_model_io::compute_hf_dir_fingerprint(hf_dir)
                .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
        } else {
            self.hf_fingerprint.clone()
        };
        let ple_info = |s: &crate::ple::table::PleTableState| {
            (
                s.backing.mode_name(),
                Some((s.key_proj.quant, s.val_proj.quant)),
            )
        };
        let (ple_tag, ple_q) = self.ple.as_deref().map_or(("none", None), ple_info);
        let lm_q = if self.is_dhc() {
            self.dhc_final.lm_head.quant
        } else if let Some(lm) = self.lm_head.as_ref() {
            WeightQuant::from_tensor_dtype(lm.dtype()).unwrap_or(WeightQuant::F16)
        } else {
            self.attn_res
                .as_ref()
                .map_or(WeightQuant::F16, |a| a.globals.lm_head.quant)
        };
        let fd = (
            self.dhc_final.final_dhc.active,
            self.dhc_final.final_dhc.quant,
        );
        let hcs = self
            .dhc_hc
            .iter()
            .map(|[a, m]| ((a.dhc.active, a.dhc.quant), (m.dhc.active, m.dhc.quant)));
        let prec = compute_precision_digest(lm_q, fd, ple_q, hcs);
        let moe_p = format_moe_pruning_fingerprint(self.moe.top_p, self.moe.min_k);
        let (kv_q, vcap, mf) = match &self.kv_store {
            CompiledKvStore::Arena { kv_quant, .. } => {
                (*kv_quant, self.vram_kv_tokens, String::new())
            }
            CompiledKvStore::Paged(kv) => (kv.view().kv_quant(), self.max_ctx, String::new()),
            CompiledKvStore::Tiered(t) => {
                let tag = t.mflashkv_overlay.as_deref().map_or_default(|o| {
                    format!("|mflashkv={}x{}", o.lookahead_layers, o.total_bytes())
                });
                (t.kv_quant, t.qsa_vram_cap_tokens, tag)
            }
        };
        let (ind, gd) = self.moe.exec.as_ref().map_or((false, None), |m| {
            (m.has_indirect_experts(), Some(m.quants()))
        });
        let (arith, sd) = (
            prefill_arith_tag(self.prefill_plan, ind),
            self.state_arena.descriptor_count(),
        );
        let (a, m, e) = (
            self.max_ctx,
            self.cfg.num_hidden_layers,
            self.cfg.hidden_size,
        );
        format!("xedeek-compiled-sa2|dir={dir_fp}|moe={gd:?}|kv={kv_q:?}|ple={ple_tag}|prec={prec:016x}{moe_p}{mf}|ctx={a}|vcap={vcap}|l={m}|h={e}|sd={sd}|arith={arith}")
    }

    pub(crate) fn reset_wide_state(&mut self) -> Result<(), EngineError> {
        self.wait_pending_moe_promo()?;
        self.state_arena.zero_all_slabs(self.runtime.compute()?)?;
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            tkv.kv_alloc.reset();
            if let Some(h) = tkv.host_sparse_kv.first_mut().and_then(Option::as_mut) {
                h.reset(self.max_ctx, false);
            }
        }
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = 0;
        }
        let c = &mut self.cache;
        c.slots[0].cached_tokens.clear();
        (c.slots[0].kv_high_water, c.gdp_ckpt_len, c.mtp_ckpt_len) = (0, 0, 0);
        c.nvme_cache.flush();
        Ok(())
    }

    pub(crate) fn reset_internal_states(&mut self) -> Result<(), EngineError> {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.await_pending_snapshot()?;
        }
        if self.is_wide_res() {
            return self.reset_wide_state();
        }
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.reset(true)?;
        }
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.reset();
        }
        for slot in 0..self.max_slots {
            self.reset_slot_local(slot)?;
        }
        self.clear_radix_prefix();
        self.gdn_rec_swapped = false;
        self.reset_moe_k_eff_stats()?;
        self.graph_replay.invalidate();
        (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
        Ok(())
    }

    fn reset_slot_local(&mut self, slot: usize) -> Result<(), EngineError> {
        match &mut self.kv_store {
            CompiledKvStore::Arena { .. } => {}
            CompiledKvStore::Paged(kv) => kv.reset_slot(slot),
            CompiledKvStore::Tiered(tkv) => {
                if let Some(p) = tkv.kv_pool.as_mut() {
                    p.pool.reset_slot(slot);
                }
                if slot == 0 {
                    tkv.kv_alloc.reset();
                    self.gdn_rec_swapped = false;
                }
                if let Some(h) = tkv.host_sparse_kv[slot].as_mut() {
                    h.reset(self.max_ctx, false);
                }
            }
        }
        self.state_arena
            .zero_slot_recurrent(self.runtime.compute()?, slot)?;
        if let Some(ar) = self.attn_res.as_mut() {
            let _ = ar.l1_slots[slot].0.clear_all();
            ar.l1_slots[slot].1.clear();
        }
        self.slot_tok_hist[slot] = [0, 0];
        let c = &mut self.cache;
        (
            c.slots[slot],
            c.last_slot_argmax[slot],
            self.slot_multimodal[slot],
        ) = (CompiledSlotState::default(), None, None);
        if let Some(dc) = c.dc_box.as_mut() {
            dc.clear_slot(slot);
        }
        self.state_arena.clear_slot_draft_policy(slot);
        Ok(())
    }

    pub(crate) fn reset_internal_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "reset_slot {slot} out of bounds"
            )));
        }
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.await_pending_snapshot_for_slot(slot)?;
        }
        if self.is_wide_res() {
            return self.reset_wide_state();
        }
        match (&self.kv_store, self.moe.exec.as_mut()) {
            (CompiledKvStore::Paged(_), Some(mx)) if slot == 0 => {
                mx.reset(false)?;
                (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
            }
            (CompiledKvStore::Paged(_), Some(mx)) => mx.flush_and_save(None)?,
            (CompiledKvStore::Tiered(_), Some(mx)) => {
                mx.wait_pending_promo()?;
                mx.reset_prefill_window(0);
            }
            _ => {}
        }
        self.reset_slot_local(slot)?;
        if self
            .graph_replay
            .recorded_key()
            .is_some_and(|(s, _)| s == slot)
        {
            self.graph_replay.invalidate();
        }
        Ok(())
    }
}
