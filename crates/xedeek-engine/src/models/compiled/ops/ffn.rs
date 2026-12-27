//! Stateless FFN primitive dispatchers (Sparse MoE and Dense SwiGLU MLP).

use xedeek_l0::{ComputeSink, GptOssRouterArgs, Mxfp4Kernels};

use crate::causal_target::ExpertQuant;
use crate::linear_dispatch::dispatch_shared_gu_silu;
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    MoePass, ResidentMoeBufs, RoutedStep,
};
use crate::telemetry::op_profiler::{OP_TAG_DENSE_MLP, OP_TAG_MOE_ROUTER_PACK};
use crate::EngineError;

use super::super::{
    args, compiled_max_groups, compiled_moe_scratch, ws_slot, CompiledDispatchCtx, CompiledMoeAct,
    WsSlot, GPT_OSS_SWIGLU_ALPHA,
};

pub(crate) fn dispatch_moe<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, src, acc, act): (u16, WsSlot, WsSlot, CompiledMoeAct),
) -> Result<(), EngineError> {
    let (m, mw, ne) = (
        ctx.batch.m(),
        ctx.layers[l as usize].moe(l)?,
        ctx.cfg.moe.num_experts as usize,
    );
    let (d_norm, d_res) = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, acc));
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    let ra = args!(GptOssRouterArgs; x: d_norm.addr(), router_w: mw.router_w.addr(), router_bias: mw.router_bias.opt_addr(),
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
    let (sc, pass) = (
        compiled_moe_scratch(ctx.ws),
        if m == 1 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        },
    );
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
    let step = args!(RoutedStep; moe_idx: l as usize, m: m, hot: &mw.experts, sc: &sc, d_norm: d_norm, d_res: d_res, pass: pass);
    let tgt = args!(MoeMetaTarget::Flat; base: ctx.ws.d_moe_meta.addr(), max_groups: compiled_max_groups(ctx.cfg, ctx.prefill_chunk_m), max_m: ctx.prefill_chunk_m);
    let bufs = args!(ResidentMoeBufs; d_slot_row: ctx.addrs.slot_table + ((l as usize) * ne * 2) as u64, d_batch_meta: None,
        prefill_target: tgt, biases: args!(HotExpertBiases; gu: mw.experts_gu_bias.opt_addr(), dn: mw.experts_dn_bias.opt_addr()));
    let _ = dispatch_resident_moe_step(ctx.catalog, sink, &mcfg, &step, bufs)?;
    Ok(())
}

pub(crate) fn dispatch_dense_mlp<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, acc): (u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_DENSE_MLP);
    let (gu, dn) = ctx.layers[layer as usize].dense_mlp(layer)?;
    let (s, a, mid, m) = (
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, acc),
        ctx.ws.d_moe_mid,
        ctx.batch.m() as i32,
    );
    dispatch_shared_gu_silu(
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
    Ok(dn.linear_f16_residual(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        (mid, a, Some(a)),
        m,
    )?)
}
