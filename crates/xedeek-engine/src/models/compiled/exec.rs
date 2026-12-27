//! Zero-`Box<dyn>` static [`FusedOp`] interpreter, continuous-batching `B > 1` decode, and
//! Level Zero [`CommandListGraph`] recording/replay for [`CompiledEngine`].

use xedeek_l0::{
    CommandListGraph, CommandQueue, ComputeSink, DeviceBuffer, Gqa64SinkKernels,
    GraphArenaBindings, MiscKernels, Mxfp4Kernels,
};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{update_l1_cached_tokens, validate_batch_decode};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    MoePass, ResidentMoeBufs, RoutedStep,
};
use crate::telemetry::op_profiler::{
    OP_TAG_ATTN_GQA, OP_TAG_DENSE_MLP, OP_TAG_MOE_ROUTER_PACK, OP_TAG_NORM_RESIDUAL,
};
use crate::EngineError;

use super::attnres::{
    dispatch_attnres_depth_norm, dispatch_attnres_final_lm, dispatch_attnres_lm_row,
    dispatch_loop_pass_prep, dispatch_moe_sconv_block, dispatch_oproj_sconv_res,
    dispatch_swa_rel_attn,
};
use super::{
    args, compiled_max_groups, compiled_moe_scratch, ctx_linear, ctx_rmsnorm, pod, ws_slot,
    CompiledDispatchCtx, CompiledEngine, CompiledLmMode, CompiledMoeAct, CompiledStaticAddrs,
    ExecBatch, FusedOp, SparseOverrideSource, WsSlot, ATTNRES_IO_OUT_OFF, GPT_OSS_SWIGLU_ALPHA,
    INKLING_UNPADDED_VOCAB,
};

/// Level Zero graph replay transport actually executed by [`CompiledEngine::replay_decode_step_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayPath {
    /// Replayed via `zeCommandListImmediateAppendCommandListsExp` on the immediate list.
    ImmediateExp,
    /// Replayed via `zeCommandQueueExecuteCommandLists` fallback queue.
    CommandQueue,
}

macro_rules! dispatch_ctx {
    ($s:expr, $addrs:expr, $batch:expr, $lm:expr) => {
        args!(CompiledDispatchCtx; catalog: &$s.catalog, cfg: &$s.cfg, weight_arena: &$s.weight_arena,
            state_arena: &$s.state_arena, ws_arena: &mut $s.ws_arena, norm_weights: &$s.norm_weights,
            layers: &$s.layers, kv_planes: &$s.kv_planes, ws: &$s.ws, addrs: $addrs,
            sparse_overrides: $s.dc_box.as_ref().map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: $s.pad_k, prefill_chunk_m: $s.prefill_chunk_m, batch: $batch, lm_mode: $lm,
            attn_res: $s.attn_res.as_ref().map(super::AttnResRuntime::exec_ctx))
    };
}

fn pad_rows<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    src: DevSlice,
    dst: DevSlice,
    sc: i32,
    dc: i32,
) -> Result<(), EngineError> {
    Ok(Gqa64SinkKernels::new(ctx.catalog).zero_pad_rows_f16(
        sink,
        src.addr(),
        dst.addr(),
        ctx.batch.m() as i32,
        sc,
        dc,
        None,
        &[],
    )?)
}

fn res_add<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    acc: WsSlot,
    addend: WsSlot,
) -> Result<(), EngineError> {
    let (m, h) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let mut sc = ctx.ws_arena.disjoint_scope();
    let a = ws_slot(ctx.ws, acc).borrow_mut::<u16>(&mut sc, m * h)?;
    let b = ws_slot(ctx.ws, addend).borrow_ref::<u16>(&mut sc, m * h)?;
    Ok(MiscKernels::new(ctx.catalog).residual_add_f16_inplace(
        sink,
        a,
        b,
        m as i32,
        h as i32,
        None,
        &[],
    )?)
}

fn dispatch_kv_write<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, qkv, q_rot, cap): (u16, u16, DevSlice, DevSlice, i32),
) -> Result<(), EngineError> {
    let (lw, qd, qkvd, gqa) = (
        &ctx.layers[l as usize],
        ctx.cfg.q_dim() as usize,
        ctx.cfg.qkv_dim() as usize,
        Gqa64SinkKernels::new(ctx.catalog),
    );
    let (iters, per_m) = ctx.batch.iters_per_m();
    for i in 0..iters {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let p = pod!(xedeek_l0::QkvBiasRopeKvwrite64Params;
            qkv = qkv.offset_bytes(i * qkvd * 2).addr(), qkv_bias = lw.qkv_bias.opt_addr().unwrap_or(0),
            rope_cos = ctx.addrs.rope_cos, rope_sin = ctx.addrs.rope_sin, q_out = q_rot.offset_bytes(i * qd * 2).addr(),
            k_pages = kv[0].addr(), k_scales = kv[1].addr(), v_pages = kv[2].addr(), v_scales = kv[3].addr(),
            page_table = ctx.addrs.page_table, pos_start = pos as i32, n_heads = ctx.cfg.num_attention_heads as i32,
            n_kv = ctx.cfg.num_key_value_heads as i32, swa_ring_cap = cap);
        gqa.qkv_bias_rope_kvwrite_64(sink, &p, per_m, None, &[])?;
    }
    Ok(())
}

fn dispatch_gqa<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, q_rot, out, w, cap): (u16, u16, DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    let (lw, qd, gqa) = (
        &ctx.layers[l as usize],
        ctx.cfg.q_dim() as usize,
        Gqa64SinkKernels::new(ctx.catalog),
    );
    let (iters, per_m) = ctx.batch.iters_per_m();
    for i in 0..iters {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let ov = (per_m == 1 && w == 0)
            .then(|| ctx.sparse_overrides.get(v as usize, slot))
            .flatten();
        let (pt, eff) = ov.map_or((ctx.addrs.page_table, pos as i32), |o| {
            (o.page_table_addr, o.sparse_pos)
        });
        let p = pod!(xedeek_l0::Gqa64SinkParams;
            q_rot = q_rot.offset_bytes(i * qd * 2).addr(), k_pages = kv[0].addr(), k_scales = kv[1].addr(),
            v_pages = kv[2].addr(), v_scales = kv[3].addr(), page_table = pt, sinks = lw.sinks.opt_addr().unwrap_or(0),
            out = out.offset_bytes(i * qd * 2).addr(), m = per_m, pos_start = eff,
            n_heads = ctx.cfg.num_attention_heads as i32, n_kv = ctx.cfg.num_key_value_heads as i32, swa_window = w, swa_ring_cap = cap);
        if per_m == 1 {
            gqa.gqa64_sink_decode(sink, &p, None, &[])?;
        } else {
            gqa.gqa64_sink_prefill(sink, &p, None, &[])?;
        }
    }
    Ok(())
}

fn dispatch_moe<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, src, acc, act): (u16, WsSlot, WsSlot, CompiledMoeAct),
) -> Result<(), EngineError> {
    let (m, lw, ne) = (
        ctx.batch.m(),
        &ctx.layers[l as usize],
        ctx.cfg.moe.num_experts as usize,
    );
    let (d_norm, d_res) = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, acc));
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    let ra = args!(xedeek_l0::GptOssRouterArgs; x: d_norm.addr(), router_w: lw.router_w.addr(), router_bias: lw.router_bias.opt_addr(),
        out_ids: ctx.ws.d_router_ids.addr(), out_wts: ctx.ws.d_router_wts.addr(), num_experts: ne as i32,
        hidden: ctx.cfg.hidden_size as i32, top_k: ctx.cfg.moe.num_experts_per_tok as i32, m: m as i32);
    Mxfp4Kernels::new(ctx.catalog).gpt_oss_router_topk(sink, &ra, None, &[])?;
    let activation = match act {
        CompiledMoeAct::SwiGlu => MoeActivation::SwiGlu {
            gate_cap: ctx.cfg.moe.swiglu_gate_cap,
            up_cap: ctx.cfg.moe.swiglu_up_cap,
        },
        CompiledMoeAct::GptOssSwiGlu => MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: ctx.cfg.moe.swiglu_limit,
        },
    };
    let sc = compiled_moe_scratch(ctx.ws);
    let mcfg = MoeExecConfig {
        activation,
        ..MoeExecConfig::from_model_cfg(
            ctx.cfg,
            ne,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            m,
            false,
        )
    };
    let pass = if m == 1 {
        MoePass::Decode
    } else {
        MoePass::Prefill
    };
    let step = args!(RoutedStep; moe_idx: l as usize, m: m, hot: &lw.experts, sc: &sc, d_norm: d_norm, d_res: d_res, pass: pass);
    let tgt = args!(MoeMetaTarget::Flat; base: ctx.ws.d_moe_meta.addr(), max_groups: compiled_max_groups(ctx.cfg, ctx.prefill_chunk_m), max_m: ctx.prefill_chunk_m);
    let bufs = args!(ResidentMoeBufs; d_slot_row: ctx.addrs.slot_table + ((l as usize) * ne * 2) as u64, d_batch_meta: None,
        prefill_target: tgt, biases: args!(HotExpertBiases; gu: lw.experts_gu_bias.opt_addr(), dn: lw.experts_dn_bias.opt_addr()));
    let _ = dispatch_resident_moe_step(ctx.catalog, sink, &mcfg, &step, bufs)?;
    Ok(())
}

fn dispatch_final_norm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (src, norm, nd): (WsSlot, u16, WsSlot),
) -> Result<(), EngineError> {
    if matches!(ctx.lm_mode, CompiledLmMode::Skip) {
        return Ok(());
    }
    let (m, h, all) = (
        ctx.batch.m(),
        ctx.cfg.hidden_size as usize,
        matches!(ctx.lm_mode, CompiledLmMode::AllRows),
    );
    let (r_src, r_dst, r_m) = if all {
        (
            ws_slot(ctx.ws, src),
            if ctx.pad_k > h && m == 1 {
                ctx.ws.d_norm_pad_m1
            } else {
                ctx.ws.d_norm
            },
            m as i32,
        )
    } else {
        (
            ws_slot(ctx.ws, src).offset_bytes((m - 1) * h * 2),
            if ctx.pad_k > h {
                ctx.ws.d_norm_pad_m1
            } else {
                ws_slot(ctx.ws, nd)
            },
            1,
        )
    };
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    ctx_rmsnorm(
        ctx,
        sink,
        r_src,
        ctx.norm_weights[norm as usize],
        r_dst,
        r_m,
    )?;
    if all && ctx.pad_k > h && m > 1 {
        pad_rows(
            ctx,
            sink,
            ctx.ws.d_norm,
            ctx.ws.d_norm_pad,
            h as i32,
            ctx.pad_k as i32,
        )?;
    }
    Ok(())
}

/// Executes a pre-compiled static `&[FusedOp]` tape directly onto any [`ComputeSink`].
#[expect(clippy::too_many_lines, reason = "flat static FusedOp dispatch match")]
pub(crate) fn execute_program<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    let m = ctx.batch.m() as i32;
    for &op in ops {
        let ws = ctx.ws;
        match op {
            FusedOp::EmbedLookup { .. } | FusedOp::LmHeadArgmax { .. } | FusedOp::Rope { .. } => {}
            FusedOp::RmsNorm { src, norm, dst } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                let nw = ctx.norm_weights[norm as usize];
                ctx_rmsnorm(ctx, sink, ws_slot(ws, src), nw, ws_slot(ws, dst), m)?;
            }
            FusedOp::AddResidual { acc, addend } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                res_add(ctx, sink, acc, addend)?;
            }
            FusedOp::FusedResidualRmsNorm {
                acc,
                addend,
                norm,
                norm_dst,
            } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                res_add(ctx, sink, acc, addend)?;
                let nw = ctx.norm_weights[norm as usize];
                ctx_rmsnorm(ctx, sink, ws_slot(ws, acc), nw, ws_slot(ws, norm_dst), m)?;
            }
            FusedOp::ZeroPadRows {
                src,
                dst,
                src_cols,
                dst_cols,
            } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                let (sc, dc) = (i32::from(src_cols), i32::from(dst_cols));
                pad_rows(ctx, sink, ws_slot(ws, src), ws_slot(ws, dst), sc, dc)?;
            }
            FusedOp::QkvProj { layer, src, dst } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let w = ctx.layers[layer as usize].qkv;
                ctx_linear(ctx, sink, &w, (ws_slot(ws, src), ws_slot(ws, dst)))?;
            }
            FusedOp::KvWrite {
                layer,
                visit,
                qkv,
                swa_ring_cap,
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let args = (layer, visit, ws_slot(ws, qkv), ws.d_q_rot, swa_ring_cap);
                dispatch_kv_write(ctx, sink, args)?;
            }
            FusedOp::FusedQkvRopeKvWrite {
                layer,
                visit,
                src,
                qkv,
                q_rot,
                swa_ring_cap,
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let (dq, dr, w) = (
                    ws_slot(ws, qkv),
                    ws_slot(ws, q_rot),
                    ctx.layers[layer as usize].qkv,
                );
                ctx_linear(ctx, sink, &w, (ws_slot(ws, src), dq))?;
                dispatch_kv_write(ctx, sink, (layer, visit, dq, dr, swa_ring_cap))?;
            }
            FusedOp::GqaAttention {
                layer,
                visit,
                q_rot,
                out,
                swa_window,
                swa_ring_cap,
                ..
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let args = (
                    layer,
                    visit,
                    ws_slot(ws, q_rot),
                    ws_slot(ws, out),
                    swa_window,
                    swa_ring_cap,
                );
                dispatch_gqa(ctx, sink, args)?;
            }
            FusedOp::LinearProj { layer, src, dst }
            | FusedOp::OProjAddResidual {
                layer,
                src,
                acc: dst,
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let lw = &ctx.layers[layer as usize];
                let io = (
                    ws_slot(ws, src),
                    ws_slot(ws, dst),
                    lw.o_bias,
                    matches!(op, FusedOp::OProjAddResidual { .. }),
                );
                lw.o_proj.linear_q8_bias_residual(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    io,
                    m,
                )?;
            }
            FusedOp::MoeBlock {
                layer,
                src,
                acc,
                act,
            } => dispatch_moe(ctx, sink, (layer, src, acc, act))?,
            FusedOp::DenseMlp { layer, src, acc } => {
                sink.set_profile_tag(OP_TAG_DENSE_MLP);
                let (gu, dn) = ctx.layers[layer as usize].dense_mlp.ok_or_else(|| {
                    EngineError::Runtime(format!("layer {layer} missing DenseMlp"))
                })?;
                let (s, a, mid) = (ws_slot(ws, src), ws_slot(ws, acc), ws.d_moe_mid);
                crate::linear_dispatch::dispatch_shared_gu_silu(
                    ctx.catalog,
                    sink,
                    gu.quant,
                    s.addr(),
                    gu.w.addr(),
                    gu.s.addr(),
                    0,
                    None,
                    mid.addr(),
                    m,
                    gu.out_features / 2,
                    gu.in_features,
                )?;
                dn.linear_f16_residual(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    (mid, a, Some(a)),
                    m,
                )?;
            }
            FusedOp::FusedFinalNormLmHead {
                src,
                norm,
                norm_dst,
            } => dispatch_final_norm(ctx, sink, (src, norm, norm_dst))?,
            FusedOp::LoopPassPrep(pi) => dispatch_loop_pass_prep(ctx, sink, pi)?,
            FusedOp::AttnResDepthNorm(l, bc, k, up) => {
                dispatch_attnres_depth_norm(ctx, sink, (l, bc, k, up))?;
            }
            FusedOp::SwaRelAttn {
                layer,
                visit,
                flags,
                swa_window,
                ..
            } => dispatch_swa_rel_attn(ctx, sink, (layer, visit, flags.0, flags.1, swa_window))?,
            FusedOp::OProjSconvRes(l, v, ar) => dispatch_oproj_sconv_res(ctx, sink, (l, v, ar))?,
            FusedOp::MoeSconvBlock(l, v) => dispatch_moe_sconv_block(ctx, sink, l, v)?,
            FusedOp::FusedAttnResFinalLmHead(bc) => dispatch_attnres_final_lm(ctx, sink, bc)?,
        }
    }
    Ok(())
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

impl CompiledEngine {
    fn static_addrs(&self) -> CompiledStaticAddrs {
        args!(CompiledStaticAddrs;
            rope_cos: self.static_bufs.first().map_or(0, DeviceBuffer::device_addr),
            rope_sin: self.static_bufs.get(1).map_or(0, DeviceBuffer::device_addr),
            page_table: self.static_bufs.get(2).map_or(0, DeviceBuffer::device_addr),
            slot_table: self.moe_exec.d_slot_table_addr())
    }

    fn stage_tokens_embed(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        let (h, m, list) = (
            self.cfg.hidden_size as usize,
            tokens.len(),
            self.runtime.compute()?,
        );
        if let Some(ar) = self.attn_res.as_ref() {
            for (i, &tok) in tokens.iter().enumerate() {
                self.h_embed_stage.as_bytes_mut()[i * 4..(i + 1) * 4]
                    .copy_from_slice(&tok.to_le_bytes());
            }
            self.ws.d_tokens.copy_h2d(
                &mut self.ws_arena,
                list,
                &self.h_embed_stage,
                0,
                m * 4,
                None,
                &[],
            )?;
            let er = ar.h_embed_tokens.as_typed_ref::<u16>()?;
            let mut sc = self.ws_arena.disjoint_scope();
            let ti = self.ws.d_tokens.borrow_ref::<i32>(&mut sc, m)?;
            let out = self.ws.d_norm.borrow_mut::<u16>(&mut sc, m * h)?;
            return Ok(MiscKernels::new(&self.catalog).embed_lookup(
                list,
                er,
                ti,
                out,
                m as i32,
                h as i32,
                None,
                &[],
            )?);
        }
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            h,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.ws.d_residual,
        )
    }

    fn run_on_compute(
        &mut self,
        batch: ExecBatch<'_>,
        lm_mode: CompiledLmMode,
    ) -> Result<(), EngineError> {
        let (addrs, ops, list) = (
            self.static_addrs(),
            self.program.ops_for_m(batch.m()),
            self.runtime.compute()?,
        );
        let mut dctx = dispatch_ctx!(self, addrs, batch, lm_mode);
        execute_program(ops, &mut dctx, list)
    }

    fn bump_keff(&mut self, m: usize) {
        if let Some(ar) = self.attn_res.as_mut() {
            if ar.moe_top_p < 1.0 && ar.moe_min_k < self.cfg.moe.num_experts_per_tok as usize {
                ar.moe_k_eff_calls += (m * self.program.num_visits()) as u64;
            }
        }
    }

    fn read_attnres_output(
        &mut self,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let av = self.cfg.active_lm_head_vocab as usize;
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let list = self.runtime.compute()?;
        self.ws.d_misc.copy_d2h(
            &self.ws_arena,
            list,
            &mut self.h_embed_stage,
            ATTNRES_IO_OUT_OFF,
            4,
            None,
            &[],
        )?;
        if want_logits {
            self.ws.d_logits.copy_d2h(
                &self.ws_arena,
                list,
                &mut ar.h_logits_f32,
                0,
                av * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;
        let tb: [u8; 4] = self.h_embed_stage.as_bytes()[ATTNRES_IO_OUT_OFF..ATTNRES_IO_OUT_OFF + 4]
            .try_into()
            .map_err(|_| EngineError::Runtime("bad out_token".into()))?;
        let logits = want_logits.then(|| {
            ar.h_logits_f32.as_bytes()[..av * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        });
        Ok((i32::from_le_bytes(tb), logits))
    }

    fn finish_attnres_batch_topk64(
        &mut self,
        b: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (h, av) = (
            self.cfg.hidden_size as usize,
            (self.cfg.active_lm_head_vocab as usize).min(INKLING_UNPADDED_VOCAB),
        );
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let list = self.runtime.compute()?;
        for row in 0..b {
            let r_in = self.ws.d_norm.offset_bytes(row * h * 2);
            dispatch_attnres_lm_row(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                &self.ws,
                &ar.globals.lm_head,
                (r_in, &self.cfg, true),
            )?;
            self.ws.d_logits.copy_d2h(
                &self.ws_arena,
                list,
                &mut ar.h_logits_f32,
                0,
                av * 4,
                None,
                &[],
            )?;
            list.synchronize()?;
            let mut ps: Vec<_> = ar.h_logits_f32.as_bytes()[..av * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i, c)| (f32::from_le_bytes(*c), i as i32))
                .collect();
            let k = LM_VERIFY_TOPK.min(ps.len());
            let cmp = |a: &(f32, i32), b: &(f32, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            ps.select_nth_unstable_by(k.saturating_sub(1), cmp);
            ps[..k].sort_unstable_by(cmp);
            for (j, &(v, id)) in ps[..k].iter().enumerate() {
                (
                    out_vals[row * LM_VERIFY_TOPK + j],
                    out_ids[row * LM_VERIFY_TOPK + j],
                ) = (v, id);
            }
        }
        Ok(())
    }

    /// Records a single-slot `M == 1` [`super::CompiledProgram`] decode step directly into a Level Zero
    /// [`CommandListGraph`], binding all live arena IDs and closing the graph.
    pub fn record_decode_step_graph(
        &mut self,
        slot: usize,
        pos: usize,
    ) -> Result<usize, EngineError> {
        if slot >= self.max_slots || pos >= self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "record_decode_step_graph invalid slot={slot} pos={pos}"
            )));
        }
        let (addrs, ctx) = (self.static_addrs(), self.runtime.context().clone());
        let graph = match self.graph_replay.graph.as_mut() {
            Some(g) => {
                g.reset()?;
                g
            }
            None => self
                .graph_replay
                .graph
                .insert(CommandListGraph::new_in_order(&ctx)?),
        };
        let batch = ExecBatch::Single {
            slot,
            m: 1,
            pos_start: pos,
        };
        let mut dctx = dispatch_ctx!(
            self,
            addrs,
            batch,
            CompiledLmMode::LastOnly {
                write_logits_f32: false
            }
        );
        let bindings = record_decode_step_into_sink(self.program.ops_for_m(1), &mut dctx, graph)?;
        for &id in bindings.bound_ids() {
            graph.bind_arena_id(id);
        }
        graph.close()?;
        self.graph_replay.recorded_key = Some((slot, pos));
        Ok(graph.launch_count())
    }

    /// Replays the recorded [`CommandListGraph`] via `replay_on_immediate` when
    /// `immediate_append_exp` is supported, falling back cleanly to `replay_on_queue`.
    pub fn replay_decode_step_graph(&mut self) -> Result<ReplayPath, EngineError> {
        let live = [
            self.weight_arena.arena_id(),
            self.state_arena.arena_id(),
            self.ws_arena.arena_id(),
        ];
        let graph = self
            .graph_replay
            .graph
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("no CommandListGraph recorded".into()))?;
        graph.verify_arena_ids(&live)?;
        if graph.supports_immediate_replay() {
            graph.replay_on_immediate(self.runtime.compute()?, None, &[])?;
            return Ok(ReplayPath::ImmediateExp);
        }
        let ctx = self.runtime.context().clone();
        let q = match self.graph_replay.fallback_queue.as_mut() {
            Some(q) => q,
            None => self
                .graph_replay
                .fallback_queue
                .insert(CommandQueue::new_compute(&ctx)?),
        };
        graph.replay_on_queue(q)?;
        q.synchronize()?;
        Ok(ReplayPath::CommandQueue)
    }

    fn std_lm_slice(&self, rows: usize) -> DevSlice {
        if self.pad_k <= self.cfg.hidden_size as usize {
            self.ws.d_norm
        } else if rows == 1 {
            self.ws.d_norm_pad_m1
        } else {
            self.ws.d_norm_pad
        }
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = tokens.len();
        if m == 0
            || m > self.prefill_chunk_m
            || slot >= self.max_slots
            || pos_start + m > self.max_ctx
        {
            return Err(EngineError::Runtime(format!(
                "forward_chunk_slot invalid slot={slot} m={m} pos={pos_start}"
            )));
        }
        if self.attn_res.is_some() && pos_start == 0 {
            self.reset_slot_sconv_rings(slot)?;
        }
        self.stage_tokens_embed(tokens)?;
        let lm = if compute_last {
            CompiledLmMode::LastOnly {
                write_logits_f32: want_logits,
            }
        } else {
            CompiledLmMode::Skip
        };
        self.run_on_compute(ExecBatch::Single { slot, m, pos_start }, lm)?;
        let st = &mut self.slots[slot];
        if pos_start == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        st.kv_high_water = st.kv_high_water.max(pos_start + m);
        self.bump_keff(m);
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            if let Some(ar) = self.attn_res.as_mut() {
                ar.l1_slots[slot].0.record_prefill(pos_start, tokens, None);
            }
            return Ok((0, None));
        }
        if self.attn_res.is_some() {
            let out = self.read_attnres_output(want_logits)?;
            if let Some(ar) = self.attn_res.as_mut() {
                let l1 = &mut ar.l1_slots[slot].0;
                if m == 1 {
                    l1.record_decode(pos_start, tokens[0], out.0);
                } else {
                    l1.record_prefill(pos_start, tokens, Some(out.0));
                }
            }
            return Ok(out);
        }
        let lm_in = self
            .std_lm_slice(1)
            .as_typed_ref::<u16>(&self.ws_arena, self.pad_k)?;
        let list = self.runtime.compute()?;
        let lmh = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lmh.forward_last_token(&self.catalog, list, lm_in, want_logits)
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = validate_batch_decode(
            "CompiledEngine",
            slots,
            tokens,
            positions,
            self.max_slots,
            self.max_ctx,
        )?;
        self.stage_tokens_embed(tokens)?;
        self.run_on_compute(
            ExecBatch::Multi { slots, positions },
            CompiledLmMode::AllRows,
        )?;
        for i in 0..b {
            let st = &mut self.slots[slots[i]];
            update_l1_cached_tokens(&mut st.cached_tokens, positions[i], &tokens[i..=i]);
            st.kv_high_water = st.kv_high_water.max(positions[i] + 1);
        }
        if self.attn_res.is_some() {
            self.bump_keff(b);
            self.finish_attnres_batch_topk64(b, out_vals, out_ids)?;
            if let Some(ar) = self.attn_res.as_mut() {
                for i in 0..b {
                    ar.l1_slots[slots[i]].0.record_decode(
                        positions[i],
                        tokens[i],
                        out_ids[i * LM_VERIFY_TOPK],
                    );
                }
            }
            return Ok(());
        }
        let lm_in = self
            .std_lm_slice(b)
            .as_typed_ref::<u16>(&self.ws_arena, b * self.pad_k)?;
        let list = self.runtime.compute()?;
        let lmh = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lmh.forward_verify_topk64(&self.catalog, list, lm_in, b, out_vals, out_ids)
    }
}
