//! Stateless FFN primitive dispatchers (Sparse MoE, Dense SwiGLU MLP, and Shared Expert).

use xedeek_l0::{ComputeSink, GptOssRouterArgs, Mxfp4Kernels};

use crate::causal_target::ExpertQuant;
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    ResidentMoeBufs, RoutedStep, Router512Dispatch,
};
use crate::telemetry::op_profiler::{
    OP_TAG_DENSE_MLP, OP_TAG_MOE_ROUTER_PACK, OP_TAG_SHARED_EXPERT,
};
use crate::EngineError;

use super::super::{
    args, compiled_max_groups, compiled_moe_scratch, ws_slot, ChannelMixerWeights,
    CompiledDispatchCtx, CompiledMoeAct, CompiledRouterKind, DenseMlpWeights, MoeLayerWeights,
    WsSlot, GPT_OSS_SWIGLU_ALPHA,
};
use super::mla::{dispatch_router_noaux_tc, dispatch_separate_mlp_accum};
use super::CompiledBackend;

pub(crate) fn dispatch_resident_compiled_moe<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    step: &RoutedStep<'_>,
    mw: &MoeLayerWeights,
    act: CompiledMoeAct,
) -> Result<bool, EngineError> {
    let (ne, moe) = (ctx.cfg.moe.num_experts as usize, &ctx.cfg.moe);
    let activation = match act {
        CompiledMoeAct::SwiGlu => MoeActivation::SwiGlu {
            gate_cap: moe.swiglu_gate_cap,
            up_cap: moe.swiglu_up_cap,
        },
        CompiledMoeAct::GptOssSwiGlu => MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: moe.swiglu_limit,
        },
    };
    let dn_split_k = i32::from(
        mw.quants.0 != ExpertQuant::Mxfp4G32
            && ((moe.moe_intermediate_size as usize) / 128).is_multiple_of(4),
    ) * 4;
    let mcfg = MoeExecConfig {
        activation,
        dn_split_k,
        ..MoeExecConfig::from_model_cfg(ctx.cfg, ne, mw.quants, step.m, false)
    };
    let tgt = args!(MoeMetaTarget::Flat; base: ctx.ws.d_moe_meta.addr(), max_groups: compiled_max_groups(ctx.cfg, ctx.prefill_chunk_m), max_m: ctx.prefill_chunk_m);
    let bufs = args!(ResidentMoeBufs; d_slot_row: ctx.addrs.slot_table + (step.moe_idx * ne * 2) as u64, d_batch_meta: None,
        prefill_target: tgt, biases: args!(HotExpertBiases; gu: mw.experts_gu_bias.opt_addr(), dn: mw.experts_dn_bias.opt_addr()));
    dispatch_resident_moe_step(ctx.catalog, sink, &mcfg, step, bufs)
}

fn dispatch_router<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &MoeLayerWeights,
    d_norm: crate::causal_target::DevSlice,
    router: CompiledRouterKind,
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    match router {
        CompiledRouterKind::GptOss => {
            let ra = args!(GptOssRouterArgs; x: d_norm.addr(), router_w: mw.router_w.addr(), router_bias: mw.router_bias.opt_addr(),
                out_ids: ctx.ws.d_router_ids.addr(), out_wts: ctx.ws.d_router_wts.addr(), num_experts: ctx.cfg.moe.num_experts as i32,
                hidden: ctx.cfg.hidden_size as i32, top_k: ctx.cfg.moe.num_experts_per_tok as i32, m: ctx.batch.m() as i32);
            Ok(Mxfp4Kernels::new(ctx.catalog).gpt_oss_router_topk(sink, &ra, None, &[])?)
        }
        CompiledRouterKind::NoAuxTc => dispatch_router_noaux_tc(ctx, sink, mw, d_norm),
        CompiledRouterKind::Router512 => {
            let r = Router512Dispatch {
                x: d_norm.addr(),
                router_w: mw.router_w.addr(),
                router_bias: mw.router_bias.opt_addr(),
                router_logits: ctx.ws.d_router_logits.addr(),
                out_ids: ctx.ws.d_router_ids.addr(),
                out_wts: ctx.ws.d_router_wts.addr(),
                out_keff: Some(ctx.ws.d_router_keff.addr()),
                m: ctx.batch.m(),
                top_p: ctx.moe_top_p,
                min_k: ctx.moe_min_k,
                ..Router512Dispatch::from_config(ctx.cfg)
            };
            Ok(r.dispatch(ctx.catalog, sink)?)
        }
    }
}

pub(crate) fn dispatch_moe<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    backend: &mut CompiledBackend<'_, S>,
    (l, moe_idx, src, acc, router, act): (
        u16,
        u16,
        WsSlot,
        WsSlot,
        CompiledRouterKind,
        CompiledMoeAct,
    ),
) -> Result<(), EngineError> {
    let (m, mw) = (ctx.batch.m(), *ctx.layers[l as usize].moe(l)?);
    let (d_norm, d_res) = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, acc));
    match backend {
        CompiledBackend::Live(rt, _, _, _) => {
            dispatch_router(ctx, rt.compute()?, &mw, d_norm, router)?;
        }
        CompiledBackend::Sink(s, _) => dispatch_router(ctx, *s, &mw, d_norm, router)?,
    }
    let sc = compiled_moe_scratch(ctx.ws);
    let step = args!(RoutedStep; moe_idx: moe_idx as usize, m: m, hot: &mw.experts, sc: &sc, d_norm: d_norm, d_res: d_res, pass: ctx.moe_pass);
    backend.exec_routed_moe(ctx, &step, &mw, act)
}

pub(crate) fn dispatch_shared_expert<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, acc): (u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let Some(sh) = ctx.layers[layer as usize].moe(layer)?.shared_mlp else {
        return Ok(());
    };
    sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
    dispatch_separate_mlp_accum(ctx, sink, &sh, (src, acc))
}

pub(crate) fn dispatch_dense_mlp<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, acc): (u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_DENSE_MLP);
    let ChannelMixerWeights::Dense(dm) = ctx.layers[layer as usize].channel_mixer else {
        return Err(EngineError::Runtime(format!(
            "layer {layer} missing DenseMlp"
        )));
    };
    match dm {
        DenseMlpWeights::Fused { mlp, inter } => {
            let (s, a, mid, m) = (
                ws_slot(ctx.ws, src),
                ws_slot(ctx.ws, acc),
                ctx.ws.d_moe_mid,
                ctx.batch.m() as i32,
            );
            mlp.dispatch_from_norm(
                ctx.catalog,
                ctx.weight_arena,
                ctx.ws_arena,
                sink,
                s,
                mid,
                (ctx.ws.d_mla_mlp_up.addr() != 0).then_some(ctx.ws.d_mla_mlp_up),
                a,
                a,
                ctx.nvfp4_seq,
                m,
                ctx.cfg.hidden_size as i32,
                inter,
            )
        }
        DenseMlpWeights::Separate(mlp) => dispatch_separate_mlp_accum(ctx, sink, &mlp, (src, acc)),
    }
}
