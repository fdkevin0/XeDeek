//! Modular static [`FusedOp`] execution engine for [`CompiledEngine`], decomposed along two
//! orthogonal axes: zero-cost [`ResidualAdapter`] (1-stream Standard / AttnRes / 3-stream
//! WideResidual / 4-stream DHC-4) and optional [`lbl::LayerByLayerRunner`] MoE windowing.

mod batch;
mod lbl;
mod single;
mod verify;

use bytemuck::cast_slice;
use xedeek_gpu::{ComputeSink, DeviceBuffer, GraphArenaBindings, MiscKernels};

use crate::causal_target::{DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::update_l1_cached_tokens;
use crate::moe::{HotExpertSlices, MoePass};
use crate::ple::runtime::{PleStage, PleTarget};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::ops::dhc::{dhc_mixer_fuses_hc, dispatch_hc_input_norm, fill_replicated_embeddings};
use super::ops::{dispatch_fused_op, CompiledBackend, WideProbeCapture};
use super::{
    args, dispatch_ctx, ChannelMixerWeights, CompiledDispatchCtx, CompiledEngine, CompiledKvStore,
    CompiledLayerWeights, CompiledLmMode, CompiledStaticAddrs, DhcExecFlags, ExecBatch, FusedOp,
    NemoChonkBlockProbe, SparseOverrideSource, TokenMixerWeights,
};

/// Zero-cost static dispatch adapter capturing the residual-stream topology of a compiled model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResidualAdapter {
    Standard,
    AttnRes,
    WideRes,
    Dhc4,
}

impl ResidualAdapter {
    #[inline]
    pub(super) const fn detect(dhc: bool, wide: bool, ar: bool) -> Self {
        match (dhc, wide, ar) {
            (true, _, _) => Self::Dhc4,
            (_, true, _) => Self::WideRes,
            (_, _, true) => Self::AttnRes,
            _ => Self::Standard,
        }
    }
}

fn exec_tape<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    moe_fn: Option<super::ops::MockMoeHook<'_, S>>,
) -> Result<(), EngineError> {
    for (i, &op) in ops.iter().enumerate() {
        if i > 0 {
            sink.append_barrier()?;
        }
        dispatch_fused_op(op, ctx, &mut CompiledBackend::Sink(sink, moe_fn))?;
    }
    Ok(())
}

/// Executes a pre-compiled static `&[FusedOp]` tape directly onto any [`ComputeSink`].
pub(crate) fn execute_program<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    exec_tape(ops, ctx, sink, None)
}

#[cfg(test)]
pub(crate) fn execute_program_with_moe<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    moe_fn: super::ops::MockMoeHook<'_, S>,
) -> Result<(), EngineError> {
    exec_tape(ops, ctx, sink, Some(moe_fn))
}

pub(crate) fn record_decode_step_into_sink<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<GraphArenaBindings, EngineError> {
    let mut b = GraphArenaBindings::new();
    for id in [
        ctx.weight_arena.arena_id(),
        ctx.state_arena.arena_id(),
        ctx.ws_arena.arena_id(),
    ] {
        b.bind(id);
    }
    execute_program(ops, ctx, sink)?;
    Ok(b)
}

/// Collects MoE hot-expert weight slices in compact `moe_idx` order (`0..num_moe_layers`).
pub(crate) fn collect_moe_hot_slices(layers: &[CompiledLayerWeights]) -> Vec<HotExpertSlices> {
    let pick = |l: &CompiledLayerWeights| match l.channel_mixer {
        ChannelMixerWeights::PackedMoe(ref pm) => Some(pm.hot_experts),
        ChannelMixerWeights::Moe(ref mw) => Some(mw.experts),
        ChannelMixerWeights::LatentMoe(ref lm) if lm.moe_layer_idx.is_some() => Some(lm.hot),
        _ => None,
    };
    layers.iter().filter_map(pick).collect()
}

macro_rules! dhc_lm_ctx {
    ($s:expr) => {{
        let w = $s.ws;
        let ws = args!(crate::lm_head::LmHeadWsSlices; norm: w.d_norm, logits_f16: w.d_logits_f16,
            logits_f32: w.d_logits, out_token: w.d_out_token, argmax_vals: w.d_argmax_vals,
            argmax_idxs: w.d_argmax_idxs);
        args!(crate::lm_head::TargetLmCtx; cat: &$s.catalog, list: $s.runtime.compute()?,
            weight_arena: &$s.weight_arena, ws_arena: &mut $s.ws_arena,
            lm: $s.dhc_final.lm_head, ws: ws)
    }};
}
pub(super) use dhc_lm_ctx;

impl CompiledEngine {
    #[inline]
    pub(super) const fn residual_adapter(&self) -> ResidualAdapter {
        ResidualAdapter::detect(self.is_dhc(), self.is_wide_res(), self.attn_res.is_some())
    }

    pub(super) fn static_addrs(&self) -> CompiledStaticAddrs {
        let buf = |i: usize| self.static_bufs.get(i).map_or(0, DeviceBuffer::device_addr);
        let (c, s, pt) = match self.residual_adapter() {
            ResidualAdapter::Dhc4 => (self.ws.d_rope_cos.addr(), self.ws.d_rope_sin.addr(), 0),
            _ => (buf(0), buf(1), buf(2)),
        };
        let mut rope = [(c, s); MAX_VERIFY_M];
        for (dst, mm) in rope.iter_mut().zip(&self.slot_multimodal) {
            if let Some(m) = mm.as_ref() {
                *dst = m.rope_addrs();
            }
        }
        let st = self
            .moe
            .exec
            .as_ref()
            .map_or(0, crate::moe::MoeExecutor::d_slot_table_addr);
        args!(CompiledStaticAddrs; rope_addrs_per_slot: rope, page_table: pt, slot_table: st)
    }

    pub(super) fn std_lm_in(&self, rows: usize) -> (DevSlice, usize) {
        let h = self.cfg.hidden_size as usize;
        let sl = match (self.pad_k <= h, rows) {
            (true, _) => self.ws.d_norm,
            (false, 1) => self.ws.d_norm_pad_m1,
            _ => self.ws.d_norm_pad,
        };
        (sl, self.pad_k.max(h))
    }

    pub(super) fn bump_keff(&mut self, m: usize) {
        if let Some(ar) = self.attn_res.as_mut() {
            if ar.moe_top_p < 1.0 && ar.moe_min_k < self.cfg.moe.num_experts_per_tok as usize {
                ar.moe_k_eff_calls += (m * self.program.num_visits()) as u64;
            }
        }
    }

    pub(super) fn push_slot_tok_m1(&mut self, slot: usize, pos: usize, tok: i32) {
        let prev = if pos >= 1 {
            self.slot_tok_hist[slot][1]
        } else {
            0
        };
        self.slot_tok_hist[slot] = [prev, tok];
    }

    pub(crate) fn clamp_tokens(&self, toks: &[i32]) -> Vec<i32> {
        let vmax = self.cfg.vocab_size.saturating_sub(1) as i32;
        toks.iter().map(|&t| t.clamp(0, vmax)).collect()
    }

    pub(crate) fn dhc_xhc_row_slice(&self, row: usize) -> DevSlice {
        self.ws
            .d_xhc
            .offset_bytes(row * 8 * self.cfg.hidden_size as usize)
    }

    pub(crate) fn wait_pending_moe_promo(&mut self) -> Result<(), EngineError> {
        self.moe
            .exec
            .as_mut()
            .map_or(Ok(()), crate::moe::MoeExecutor::wait_pending_promo)
    }

    pub(crate) fn apply_prompt_hot_fill(&mut self, sk: bool, n: usize) -> Result<(), EngineError> {
        let hot = collect_moe_hot_slices(&self.layers);
        let (wa, rt) = (&mut self.weight_arena, &mut self.runtime);
        if let Some(m) = self.moe.exec.as_mut() {
            m.apply_prompt_hot_fill(sk, n, wa, rt, |l| hot[l])?;
        }
        Ok(())
    }

    pub(crate) fn commit_moe_verify_routes(&mut self, n: usize) -> Result<(), EngineError> {
        let hot = collect_moe_hot_slices(&self.layers);
        let (wa, rt) = (&mut self.weight_arena, &mut self.runtime);
        if let Some(m) = self.moe.exec.as_mut() {
            m.commit_verify_routes(n, wa, rt, |l| hot[l])?;
        }
        Ok(())
    }

    pub(super) fn prepare_slot_backing(
        &mut self,
        a: ResidualAdapter,
        (s, p, m): (usize, usize, usize),
    ) -> Result<(), EngineError> {
        if a == ResidualAdapter::Dhc4 {
            self.ensure_tiered_kv_backing_slot(s, p, m)?;
            return self.ensure_mrope_pos_slot(s, p + m);
        }
        self.ensure_mrope_pos_slot(s, p + m)?;
        self.prepare_paged_write_slot(s, p, p + m)?;
        if a == ResidualAdapter::AttnRes && p == 0 {
            self.reset_slot_sconv_rings(s)?;
        }
        Ok(())
    }

    fn copy_embed_stage_h2d(&mut self, dst: DevSlice, bytes: usize) -> Result<(), EngineError> {
        let (cl, wa) = (self.runtime.compute()?, &mut self.ws_arena);
        Ok(dst.copy_h2d(wa, cl, &self.h_embed_stage, 0, bytes, None, &[])?)
    }

    pub(super) fn stage_embeddings(
        &mut self,
        a: ResidualAdapter,
        (s, p): (usize, usize),
        toks: &[i32],
    ) -> Result<(), EngineError> {
        let (h, m, cfg) = (self.cfg.hidden_size as usize, toks.len(), &self.cfg);
        let mm = (p != usize::MAX)
            .then(|| self.slot_multimodal[s].as_ref())
            .flatten();
        match a {
            ResidualAdapter::Dhc4 => {
                if m == 0 || m > self.prefill_plan.chunk_size() {
                    return Err(EngineError::Runtime(format!("stage_dhc invalid m={m}")));
                }
                let (eb, emb) = (h * 2, &self.embed_tokens_f16);
                let bytes = (m * eb) as u64;
                self.step_tracker.record(StepEvent::EmbedRead(bytes));
                let dst = self.h_embed_stage.as_bytes_mut();
                fill_replicated_embeddings(emb, cfg, mm, toks, p, dst, None)?;
                self.copy_embed_stage_h2d(self.ws.d_xhc, m * 4 * eb)
            }
            ResidualAdapter::AttnRes => {
                self.h_embed_stage.as_bytes_mut()[..m * 4].copy_from_slice(cast_slice(toks));
                self.copy_embed_stage_h2d(self.ws.d_tokens, m * 4)?;
                let ar = self
                    .attn_res
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("no AR".into()))?;
                let (cl, ws) = (self.runtime.compute()?, self.ws);
                let er = ar.h_embed_tokens.as_typed_ref::<u16>()?;
                let mut sc = self.ws_arena.disjoint_scope();
                let ti = ws.d_tokens.borrow_ref(&mut sc, m)?;
                let out = ws.d_norm.borrow_mut(&mut sc, m * h)?;
                let k = MiscKernels::new(&self.catalog);
                Ok(k.embed_lookup(cl, er, ti, out, m as i32, h as i32, None, &[])?)
            }
            ResidualAdapter::Standard | ResidualAdapter::WideRes => {
                let (cl, emb, v) = (
                    self.runtime.compute()?,
                    &self.embed_tokens_f16,
                    cfg.vocab_size,
                );
                let (st, wa, d) = (
                    &mut self.h_embed_stage,
                    &mut self.ws_arena,
                    self.ws.d_residual,
                );
                if let Some(m_) = mm {
                    return m_.stage_1stream_to_dev(emb, v, h, toks, p, st, wa, cl, d);
                }
                stage_embed_to_dev(emb, v, h, toks, st, wa, cl, d)
            }
        }
    }

    pub(crate) fn stage_dhc_embeddings_slot(
        &mut self,
        s: usize,
        t: &[i32],
        p: usize,
    ) -> Result<(), EngineError> {
        self.stage_embeddings(ResidualAdapter::Dhc4, (s, p), t)
    }

    pub(super) fn record_slot_progress(
        &mut self,
        a: ResidualAdapter,
        (s, p): (usize, usize),
        toks: &[i32],
        clr: bool,
    ) {
        if a == ResidualAdapter::Dhc4 {
            if toks.len() == 1 {
                self.push_slot_tok_m1(s, p, toks[0]);
            } else {
                self.advance_slot_tok_hist(s, toks);
            }
            return;
        }
        let (m, st) = (toks.len(), &mut self.cache.slots[s]);
        if p == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, p, toks);
        st.kv_high_water = if a == ResidualAdapter::WideRes {
            p + m
        } else {
            st.kv_high_water.max(p + m)
        };
        self.publish_slot_radix_pages(s);
        if clr {
            self.cache.last_slot_argmax[s] = None;
        }
        self.bump_keff(m);
    }

    pub(crate) fn run_dhc_final_collapse_rows(
        &mut self,
        x: DevSlice,
        m: usize,
    ) -> Result<(), EngineError> {
        let (f, ws, cl) = (self.dhc_final, self.ws, self.runtime.compute()?);
        let env = (&self.catalog, &self.cfg, &self.weight_arena, &ws);
        let io = (f.mean_hc_weights, None, f.final_norm, x, ws.d_norm);
        dispatch_hc_input_norm(env, cl, &mut self.ws_arena, &f.final_dhc, io, m, false)
    }

    pub(crate) fn lm_head_mut(&mut self) -> Result<&mut crate::lm_head::LmHeadDevice, EngineError> {
        self.lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))
    }

    pub(crate) fn copy_last_h_slice_d2h(
        &mut self,
        off: usize,
        n: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let (db, cl) = (self.cfg.hidden_size as usize * 2, self.runtime.compute()?);
        let (nb, sl) = (n * db, self.ws.d_norm.offset_bytes(off * db));
        sl.copy_d2h(
            &self.ws_arena,
            cl,
            &mut self.h_embed_stage,
            0,
            nb,
            None,
            &[],
        )?;
        cl.synchronize()?;
        Ok(self.h_embed_stage.as_bytes()[..nb].to_vec())
    }

    fn exec_live_ops(
        &mut self,
        single_op: Option<FusedOp>,
        batch: ExecBatch<'_>,
        (lm, pass, fl): (CompiledLmMode, MoePass, DhcExecFlags),
        (aux, rep, gdp): (bool, bool, bool),
        (probes, p_out, track_eb): (&[usize], Option<&mut Vec<NemoChonkBlockProbe>>, bool),
    ) -> Result<(), EngineError> {
        let is_wide = single_op.is_none() && self.is_wide_res();
        if is_wide {
            let (s, p) = batch.slot_pos_at(0);
            self.ensure_tiered_kv_backing_slot(s, p, batch.m())?;
        }
        let mut wide_tkv = if is_wide && matches!(self.kv_store, CompiledKvStore::Tiered(_)) {
            match std::mem::replace(&mut self.kv_store, CompiledKvStore::empty_arena()) {
                CompiledKvStore::Tiered(tkv) => Some(tkv),
                other => {
                    self.kv_store = other;
                    None
                }
            }
        } else {
            None
        };
        let (addrs, eb) = (
            self.static_addrs(),
            self.step_bytes.as_ref().map_or(0, |s| s.expert_bytes),
        );
        let ops: &[FusedOp] = match &single_op {
            Some(op) => std::slice::from_ref(op),
            None => self.program.ops_for_m(batch.m()),
        };
        let res = {
            let mut dctx =
                dispatch_ctx!(self, addrs, batch, lm, pass, aux, rep, gdp, probes, None, fl);
            let cap = p_out.map(|p| args!(WideProbeCapture; stage: &mut self.h_embed_stage, probes: p, last_moe_probe: None));
            let (rt, mx) = (&mut self.runtime, self.moe.exec.as_mut());
            let (ax, lt) = (&mut self.spec.aux, &mut self.moe.total_layer_tokens);
            let tr = track_eb.then_some((&mut self.step_tracker, eb));
            let mut be: CompiledBackend<'_> =
                CompiledBackend::Live(rt, mx, ax, lt, cap, wide_tkv.as_deref_mut(), tr);
            ops.iter()
                .try_for_each(|&op| dispatch_fused_op(op, &mut dctx, &mut be))
        };
        if let Some(tkv) = wide_tkv {
            self.kv_store = CompiledKvStore::Tiered(tkv);
        }
        res?;
        if single_op.is_none() && !is_wide && !matches!(self.kv_store, CompiledKvStore::Paged(_)) {
            if let Some(mx) = self.moe.exec.as_mut() {
                mx.flush_and_save(None)?;
            }
        }
        Ok(())
    }

    pub(super) fn run_on_compute(
        &mut self,
        batch: ExecBatch<'_>,
        (lm, pass): (CompiledLmMode, MoePass),
        flags: (bool, bool, bool),
        probes: &[usize],
        p_out: Option<&mut Vec<NemoChonkBlockProbe>>,
    ) -> Result<(), EngineError> {
        let lp = (lm, pass, DhcExecFlags::default());
        self.exec_live_ops(None, batch, lp, flags, (probes, p_out, false))
    }

    pub(crate) fn dhc_flags(
        &self,
        [a, b, c, d, e, f, g]: [bool; 7],
        vm: Option<super::GdnVerifyMode>,
    ) -> DhcExecFlags {
        let mq = self
            .moe
            .exec
            .as_ref()
            .map_or((ExpertQuant::W4A16G128, ExpertQuant::W4A16G128), |m| {
                m.quants()
            });
        args!(DhcExecFlags; allow_fuse_hc: a, use_fused_ab_conv: b, use_chunked_gdn: c, use_planar_qkv: d,
            use_split_gqa: e, target_tile: f, use_batch_moe: g, gdn_verify_mode: vm, moe_quants: mq)
    }

    pub(crate) fn run_dhc_op_non_qsa(
        &mut self,
        op: FusedOp,
        batch: ExecBatch<'_>,
        pass: MoePass,
        fl: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let rep = fl
            .gdn_verify_mode
            .is_some_and(|gm| gm != super::GdnVerifyMode::PingPongM2);
        let lp = (CompiledLmMode::Skip, pass, fl);
        self.exec_live_ops(Some(op), batch, lp, (false, rep, false), (&[], None, true))
    }

    pub(crate) fn run_dhc_ops_loop(
        &mut self,
        batch: ExecBatch<'_>,
        ple_t: PleTarget<'_>,
        prefetch: bool,
        la: Option<(usize, usize)>,
        (pass, fl): (MoePass, DhcExecFlags),
        mut on_op: impl FnMut(&mut Self, FusedOp) -> Result<bool, EngineError>,
    ) -> Result<(), EngineError> {
        let ov = self.ple_overlap_active();
        if ov || (prefetch && self.ple.is_some()) {
            self.run_ple_stage(ple_t, PleStage::Prefetch)?;
        }
        for idx in 0..self.program.ops_for_m(batch.m()).len() {
            let op = self.program.ops_for_m(batch.m())[idx];
            if on_op(self, op)? {
                continue;
            }
            match op {
                FusedOp::PleInject { layer }
                    if self.ple.is_some()
                        && self
                            .dhc_hc
                            .get(layer as usize)
                            .is_some_and(|h| h[0].dhc.active) =>
                {
                    self.run_ple_stage(ple_t, if ov { PleStage::Gpu } else { PleStage::Full })?;
                }
                FusedOp::EmbedLookup { .. }
                | FusedOp::DhcFinalCollapse { .. }
                | FusedOp::LmHeadArgmax { .. }
                | FusedOp::PleInject { .. } => {}
                FusedOp::DhcInputMix {
                    layer,
                    is_mlp: false,
                    ..
                } => {
                    if let Some((s, p)) = la {
                        self.maybe_trigger_qsa_lookahead(s, layer as usize, p)?;
                    }
                    self.run_dhc_op_non_qsa(op, batch, pass, fl)?;
                }
                FusedOp::DhcMoeBlock { layer, .. } => {
                    self.run_dhc_op_non_qsa(op, batch, pass, fl)?;
                    if layer == 0 && ov {
                        self.run_ple_stage(ple_t, PleStage::Host)?;
                    }
                }
                other => self.run_dhc_op_non_qsa(other, batch, pass, fl)?,
            }
        }
        Ok(())
    }

    pub(super) fn dispatch_live_qsa_op(
        &mut self,
        l: u16,
        batch: ExecBatch<'_>,
        fl: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let i = l as usize;
        let TokenMixerWeights::Qsa(qsa) = self.layers[i].token_mixer else {
            return Err(EngineError::Runtime(format!("layer {i} missing QSA")));
        };
        let ahc = self.dhc_hc[i][0];
        let fuse = dhc_mixer_fuses_hc(&self.cfg, &self.layers[i], fl.allow_fuse_hc);
        let qf = (fl.use_planar_qkv, fl.use_split_gqa, fl.target_tile, 0);
        let hc = (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride());
        self.run_live_qsa_layer(&qsa, batch, None, qf, hc)
    }

    pub(super) fn run_dhc_program_live(
        &mut self,
        batch: ExecBatch<'_>,
        ple_t: PleTarget<'_>,
        prefetch: bool,
        pass: MoePass,
        fl: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let la = match (batch, &self.kv_store) {
            (
                ExecBatch::Single {
                    slot,
                    m: 1,
                    pos_start,
                },
                CompiledKvStore::Tiered(t),
            ) if t.host_sparse_kv[slot].as_ref().is_some_and(
                crate::kv::tiered::host_sparse::QsaHostSparseKv::has_active_lookahead,
            ) =>
            {
                Some((slot, pos_start))
            }
            _ => None,
        };
        let res = self.run_dhc_ops_loop(batch, ple_t, prefetch, la, (pass, fl), |e, op| {
            let FusedOp::QsaAttention { layer, .. } = op else {
                return Ok(false);
            };
            e.dispatch_live_qsa_op(layer, batch, fl)?;
            Ok(true)
        });
        if let (Some((slot, _)), CompiledKvStore::Tiered(t)) = (la, &mut self.kv_store) {
            if let Some(h) = t.host_sparse_kv[slot].as_mut() {
                if res.is_ok() {
                    h.decode_step = h.decode_step.wrapping_add(1);
                } else {
                    h.cancel_lookahead();
                }
            }
        }
        res
    }
}
