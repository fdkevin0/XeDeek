//! Generalized Layer-by-Layer (`LBL`) MoE window prefill runner ([`LayerByLayerRunner`])
//! and unified slot-0 prompt prefill orchestrator for [`CompiledEngine`].

use xedeek_gpu::PinnedHostBuffer;

use crate::causal_target::DevSlice;
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::models::causal::run_prefill_chunks;
use crate::moe::{
    max_lbl_window_tokens, LblHostWorkspace, MoeGpuCtx, MoePass, LBL_WINDOW_TOKENS, PREFILL_CHUNK_M,
};
use crate::ple::runtime::{PleStage, PleTarget};
use crate::EngineError;

use super::super::ops::dhc::{
    dispatch_inject_moe_residual, fill_replicated_embeddings, make_packed_step,
};
use super::super::{args, CompiledEngine, ExecBatch, FusedOp, TokenMixerWeights, WsSlot};

macro_rules! lbl_moe_step {
    ($e:expr, $l:expr, $m:expr) => {{
        let (ws, hc, pm) = ($e.ws, $e.dhc_hc[$l][1], $e.layers[$l].packed_moe($l as u16)?);
        let moe = $e.moe.exec.as_mut().ok_or_else(|| EngineError::Runtime("no MoE".into()))?;
        let (q, p) = ((moe.quants(), $e.nvfp4_seq.as_ref()), ($e.moe.top_p, $e.moe.min_k));
        let step = make_packed_step(&$e.cfg, &ws, q, p, (&hc, pm), ($l, $m, false));
        let gpu = args!(MoeGpuCtx; weight_arena: &mut $e.weight_arena, ws_arena: &mut $e.ws_arena,
            runtime: &mut $e.runtime, catalog: &$e.catalog);
        (ws, hc, *pm, moe, step, gpu)
    }};
}

/// Pure window geometry and eligibility planner for Layer-by-Layer (`LBL`) MoE prefill.
#[derive(Debug, Clone, Copy)]
struct LayerByLayerRunner {
    win_m: usize,
    cap: usize,
    pos_start: usize,
    chunks: usize,
}

impl LayerByLayerRunner {
    const fn new(win_m: usize, cap: usize, pos_start: usize) -> Self {
        Self {
            win_m,
            cap,
            pos_start,
            chunks: win_m.div_ceil(cap),
        }
    }
    const fn should_use(seg_rem: usize, cap: usize, max_w: usize, all_res: bool) -> bool {
        !all_res && seg_rem > PREFILL_CHUNK_M && max_w > cap
    }
    const fn chunk_bounds(self, c: usize) -> (usize, usize) {
        let co = c * self.cap;
        let rem = self.win_m - co;
        (co, if rem < self.cap { rem } else { self.cap })
    }
}

impl CompiledEngine {
    fn transfer_lbl_chunk(
        &mut self,
        w: &mut LblHostWorkspace,
        (co, cm, sh, dhc): (usize, usize, bool, bool),
        to_dev: bool,
    ) -> Result<(), EngineError> {
        let (h, ws) = (self.cfg.hidden_size as usize, self.ws);
        let (a, cl) = (&mut self.ws_arena, self.runtime.compute()?);
        let mut xfer =
            |dev: DevSlice, host: &mut PinnedHostBuffer, st| -> Result<(), EngineError> {
                if to_dev {
                    dev.copy_h2d(a, cl, host, co * st, cm * st, None, &[])?;
                } else {
                    dev.copy_d2h(a, cl, host, co * st, cm * st, None, &[])?;
                }
                Ok(())
            };
        xfer(ws.d_xhc, &mut w.x_hc, 8 * h)?;
        if dhc {
            xfer(ws.d_hc_post, &mut w.mlp_post, 16)?;
        }
        if sh {
            xfer(ws.d_shared_out, &mut w.shared_out, 2 * h)?;
            xfer(ws.d_shared_hc_post, &mut w.shared_hc_post, 16)?;
        }
        Ok(())
    }

    fn run_lbl_layer_pre_moe(
        &mut self,
        layer: usize,
        cl: &[i32],
        pos: usize,
    ) -> Result<(), EngineError> {
        let (m, l) = (cl.len(), layer as u16);
        let tt = self.prefill_plan.is_target_tile(m);
        let fl = self.dhc_flags([tt, tt, m > 1 && !tt, !tt, tt, tt, tt], None);
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start: pos,
        };
        if layer == self.cfg.residual.ple_layer as usize
            && self.ple.is_some()
            && self.dhc_hc[layer][0].dhc.active
        {
            self.run_ple_stage(PleTarget::Slot(0, cl, pos), PleStage::Full)?;
        }
        let mix = |is_mlp| args!(FusedOp::DhcInputMix; layer: l, is_mlp: is_mlp, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost);
        self.run_dhc_op_non_qsa(mix(false), batch, MoePass::Prefill, fl)?;
        match self.layers[layer].token_mixer {
            TokenMixerWeights::Gdn(g) => {
                let op = args!(FusedOp::GdnRecurrent; layer: l, gdn_idx: g.gdn_idx as u16, src: WsSlot::Norm, acc: WsSlot::Xhc);
                self.run_dhc_op_non_qsa(op, batch, MoePass::Prefill, fl)?;
            }
            TokenMixerWeights::Qsa(_) => self.dispatch_live_qsa_op(l, batch, fl)?,
            _ => {}
        }
        for op in [
            args!(FusedOp::DhcBlockInject; layer: l, block_out: WsSlot::MlpOut),
            mix(true),
        ] {
            self.run_dhc_op_non_qsa(op, batch, MoePass::Prefill, fl)?;
        }
        Ok(())
    }

    fn lbl_phase_a(
        &mut self,
        r: LayerByLayerRunner,
        w: &mut LblHostWorkspace,
        layer: usize,
        c: usize,
        up: bool,
    ) -> Result<(), EngineError> {
        let (h, (co, cm), ws) = (self.cfg.hidden_size as usize, r.chunk_bounds(c), self.ws);
        if up {
            let (a, cl) = (&mut self.ws_arena, self.runtime.compute()?);
            ws.d_xhc
                .copy_h2d(a, cl, &w.x_hc, co * 8 * h, cm * 8 * h, None, &[])?;
        }
        self.run_lbl_layer_pre_moe(layer, &w.clamped_toks[co..co + cm], r.pos_start + co)?;
        if layer == self.cfg.residual.ple_layer as usize {
            self.advance_slot_tok_hist(0, &w.clamped_toks[co..co + cm]);
        }
        let (_, hc, pm, moe, step, mut gpu) = lbl_moe_step!(self, layer, cm);
        moe.lbl_phase_a_route_and_d2h(&step, &mut gpu, w, (co, c + 1 == r.chunks))?;
        self.transfer_lbl_chunk(
            w,
            (co, cm, pm.shared_expert().is_some(), hc.dhc.active),
            false,
        )
    }

    fn lbl_commit_layer(
        &mut self,
        r: LayerByLayerRunner,
        w: &mut LblHostWorkspace,
        (l, nl, ple_l, hist): (usize, usize, usize, [i32; 2]),
        toks: &[i32],
        on_hc: &mut impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let (h, is_last) = (self.cfg.hidden_size as usize, l + 1 == nl);
        let (ws, hc, pm, moe, step, mut gpu) = lbl_moe_step!(self, l, r.cap);
        let dims = (r.win_m, r.cap, r.chunks);
        let (gw0, cpu) =
            moe.run_lbl_phase_b(step.cfg, l, &pm.hot_experts, &step.io, &mut gpu, w, dims)?;
        let (sh, dhc) = (pm.shared_expert().is_some(), hc.dhc.active);
        for c in 0..r.chunks {
            let ((co, cm), gw) = (r.chunk_bounds(c), gw0 || w.chunk_has_hot[c]);
            self.transfer_lbl_chunk(w, (co, cm, sh, dhc), true)?;
            let (a, cl) = (&mut self.ws_arena, self.runtime.compute()?);
            let cpu_dst = if gw { ws.d_y_cpu } else { ws.d_moe_out };
            for (ok, dst, src) in [(gw, ws.d_moe_out, &w.hot_out), (cpu, cpu_dst, &w.y_cpu)] {
                if ok {
                    dst.copy_h2d(a, cl, src, co * 2 * h, cm * 2 * h, None, &[])?;
                }
            }
            let fl = (cm, gw || cpu, cpu && gw, false);
            dispatch_inject_moe_residual((&self.catalog, h, &ws), cl, &hc, &pm, fl)?;
            if is_last {
                on_hc(self, r.pos_start + co, &toks[co..co + cm])?;
            } else {
                if c == 0 && l + 1 == ple_l {
                    self.slot_tok_hist[0] = hist;
                }
                self.lbl_phase_a(r, w, l + 1, c, false)?;
            }
        }
        Ok(())
    }

    fn run_lbl_window(
        &mut self,
        toks: &[i32],
        pos: usize,
        comp: bool,
        wl: bool,
        on_hc: &mut impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.ensure_tiered_kv_backing_slot(0, pos, toks.len())?;
        let cap = self.prefill_plan.chunk_size();
        let want = toks
            .len()
            .div_ceil(cap)
            .saturating_mul(cap)
            .clamp(cap, LBL_WINDOW_TOKENS);
        let mut w = if let Some(mut w) = self.lbl_ws.take().filter(|w| w.cap_w >= want) {
            w.chunk_has_hot.resize(want.div_ceil(cap), false);
            w
        } else {
            self.runtime.compute()?.synchronize()?;
            let h = self.cfg.hidden_size as usize;
            let k = (self.cfg.moe.num_experts_per_tok as usize).max(1);
            LblHostWorkspace::alloc(&self.runtime, want, cap, h, k)?
        };
        let r = LayerByLayerRunner::new(toks.len(), cap, pos);
        let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
            let nl = self.layers.len();
            let (ple_l, hist) = (self.cfg.residual.ple_layer as usize, self.slot_tok_hist[0]);
            let (mm, dst) = (self.slot_multimodal[0].as_ref(), w.x_hc.as_bytes_mut());
            let (emb, cfg) = (&self.embed_tokens_f16, &self.cfg);
            fill_replicated_embeddings(emb, cfg, mm, toks, pos, dst, Some(&mut w.clamped_toks))?;
            if let Some(rp) = self.ple.as_deref_mut() {
                let head = &w.clamped_toks[..toks.len().min(64)];
                rp.cache
                    .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, hist, head, pos)?;
            }
            if nl > 0 {
                if ple_l == 0 {
                    self.slot_tok_hist[0] = hist;
                }
                for c in 0..r.chunks {
                    self.lbl_phase_a(r, &mut w, 0, c, true)?;
                }
            }
            for l in 0..nl {
                self.lbl_commit_layer(r, &mut w, (l, nl, ple_l, hist), toks, on_hc)?;
            }
            self.slot_tok_hist[0] = hist;
            self.advance_slot_tok_hist(0, &w.clamped_toks[..r.win_m]);
            if !comp {
                self.runtime.compute()?.synchronize()?;
                return Ok((0, None));
            }
            let last_cm = r.chunk_bounds(r.chunks - 1).1;
            self.dhc_last_token_lm_head(self.dhc_xhc_row_slice(last_cm - 1), wl)
        })();
        self.lbl_ws = Some(w);
        res
    }

    /// Prefills `prompt_ids` on slot 0 across all residual topologies (chunked, LBL, or PageTail).
    pub(crate) fn prefill_slot0(
        &mut self,
        ids: &[i32],
        pos: usize,
        comp: bool,
        wl: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if self.is_dhc() {
            return self.prefill_dhc_with_hc(ids, pos, comp, wl, |_, _, _| Ok(()));
        }
        let lim = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks("CompiledEngine", ids, pos, lim, comp, wl, |c, p, cl, w| {
            self.forward_chunk_slot(0, c, p, (cl, w, false), MoePass::Prefill)
        })
    }

    /// Prefills `token_ids` on DHC-4 models (supporting chunked, LBL, PageTail, and `on_hc` hooks).
    pub(crate) fn prefill_dhc_with_hc(
        &mut self,
        ids: &[i32],
        pos: usize,
        comp: bool,
        wl: bool,
        mut on_hc: impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if ids.is_empty() {
            return Err(EngineError::Runtime(
                "prefill_dhc requires non-empty prompt".into(),
            ));
        }
        let cap = self.prefill_plan.chunk_size();
        let gpu_only = self
            .moe
            .exec
            .as_ref()
            .is_none_or(|m| m.has_indirect_experts() || m.all_layers_resident());
        let (h, k) = (
            self.cfg.hidden_size as usize,
            self.cfg.moe.num_experts_per_tok as usize,
        );
        let (xb, pb) = (
            self.ws.d_xhc.alloc_bytes(),
            self.ws.d_pair_out.alloc_bytes(),
        );
        let max_lbl = if gpu_only {
            0
        } else {
            max_lbl_window_tokens(h, k, xb, pb)
        };
        let wide_end = self.prefill_plan.wide_end(pos + ids.len());
        let (mut off, mut last) = (0usize, (0i32, None));
        while off < ids.len() {
            let (cur, rem) = (pos + off, ids.len() - off);
            let seg = self.vram_cap_split(0, cur, rem).unwrap_or(rem);
            let use_lbl = LayerByLayerRunner::should_use(seg, cap, max_lbl, gpu_only);
            let take = seg.min(match wide_end {
                Some(end) if cur >= end => MAX_FUSED_VERIFY_M,
                Some(end) => cap.min(end - cur),
                None if use_lbl => max_lbl,
                None => cap,
            });
            let (done, chunk) = (off + take == ids.len(), &ids[off..off + take]);
            last = if use_lbl {
                self.run_lbl_window(chunk, cur, done && comp, done && wl, &mut on_hc)?
            } else {
                let out = self.forward_chunk_slot(
                    0,
                    chunk,
                    cur,
                    (done && comp, done && wl, false),
                    MoePass::Prefill,
                )?;
                on_hc(self, cur, chunk)?;
                out
            };
            off += take;
        }
        if comp {
            self.apply_prompt_hot_fill(false, pos + ids.len())?;
        }
        Ok(last)
    }
}
