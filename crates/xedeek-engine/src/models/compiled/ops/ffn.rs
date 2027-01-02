//! Stateless FFN primitive dispatchers (Sparse MoE, Dense SwiGLU & Relu2 MLP, Shared Expert,
//! and SplitPhase Latent MXFP4 MoE).

use xedeek_gpu::{
    ComputeSink, GptOssRouterArgs, MiscKernels, MoeKernels, MoeRouter512Stage2Params, Mxfp4Kernels,
};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::models::causal::rmsnorm_f16_typed;
#[cfg(test)]
use crate::moe::{
    dispatch_grouped_moe_pair, dispatch_moe_dn_m1, dispatch_moe_gu_m1, GroupedHotMeta,
    GroupedMoeDispatch, GroupedMoeIo, M1MoeDispatch,
};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    ResidentMoeBufs, RouteProbe, RoutedStep, Router512Dispatch, SplitRoutedStep,
};
use crate::telemetry::op_profiler::{
    OP_TAG_DENSE_MLP, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W4_DN, OP_TAG_NORM_RESIDUAL,
    OP_TAG_SHARED_EXPERT,
};
use crate::EngineError;

use super::super::{
    args, compiled_max_groups, compiled_moe_scratch, compiled_split_moe_scratch, pod, ws_slot,
    ChannelMixerWeights, CompiledDispatchCtx, CompiledMoeAct, CompiledRouterKind, DenseMlpWeights,
    LatentMoeWeights, MoeLayerWeights, WsSlot, GPT_OSS_SWIGLU_ALPHA,
};
use super::dsa::DsaExecEnv;
use super::mla::{dispatch_router_noaux_tc, dispatch_separate_mlp_accum};
use super::{ctx_linear, CompiledBackend};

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
        CompiledMoeAct::Relu2 => MoeActivation::ClampedRelu2 { clamp_scale: 0.0 },
    };
    let dn_split_k = i32::from(
        mw.quants.0 != ExpertQuant::Mxfp4G32
            && !matches!(act, CompiledMoeAct::Relu2)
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

/// Offline resident `MXFP4_G32` ClampedRelu2 fallback for `CompiledBackend::Sink`.
#[cfg(test)]
pub(crate) fn dispatch_resident_split_mxfp4<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    step: &SplitRoutedStep<'_>,
) -> Result<DevSlice, EngineError> {
    let quants = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
    let activation = MoeActivation::ClampedRelu2 {
        clamp_scale: ctx.cfg.nemochonk.relu2_clamp_scale,
    };
    let (sc, latent, inter, tk) = (
        step.sc,
        ctx.cfg.nemochonk.moe_latent_dim as i32,
        ctx.cfg.moe.moe_intermediate_size as i32,
        ctx.cfg.moe.num_experts_per_tok as i32,
    );
    if step.m == 1 {
        let m1 = args!(M1MoeDispatch; quants: quants, activation: activation, weights: step.hot.addrs(),
            biases: HotExpertBiases::default(), x: sc.d_x.addr(), mid: sc.d_moe_mid.addr(), y: sc.d_out.addr(),
            active_ids: sc.d_hot_ids.addr(), active_wts: sc.d_hot_wts.addr(), num_active: tk,
            hidden: latent, inter: inter, residual_add: None, w4_split_k: 0);
        dispatch_moe_gu_m1(ctx.catalog, sink, &m1)?;
        sink.append_barrier()?;
        dispatch_moe_dn_m1(ctx.catalog, sink, &m1, None)?;
    } else {
        let (g, mg) = (
            sc.d_grp.map(DevSlice::addr),
            compiled_max_groups(ctx.cfg, ctx.prefill_chunk_m) as i32,
        );
        let meta = args!(GroupedHotMeta; slots: g[0], cnt: g[1], tids: g[2], pids: g[3], wts: g[4], hcnt: g[5], hpids: g[6],
            num_groups: mg, group_stride: ctx.prefill_chunk_m as i32, tok_pair_stride: tk);
        let io = args!(GroupedMoeIo; x: sc.d_x.addr(), mid: sc.d_moe_mid.addr(), pair_out: sc.d_moe_pair_out.addr(),
            y: sc.d_out.addr(), residual_add: None);
        let grp = args!(GroupedMoeDispatch; quants: quants, activation: activation, weights: step.hot.addrs(),
            biases: HotExpertBiases::default(), meta: meta, io: io, m: step.m as i32, hidden: latent, inter: inter);
        dispatch_grouped_moe_pair(ctx.catalog, sink, &grp, None)?;
    }
    Ok(sc.d_out)
}

fn dispatch_router<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &MoeLayerWeights,
    d_norm: DevSlice,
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
        CompiledBackend::Live(rt, ..) => dispatch_router(ctx, rt.compute()?, &mw, d_norm, router)?,
        CompiledBackend::Sink(s, _) => {
            dispatch_router(ctx, *s, &mw, d_norm, router)?;
            s.append_barrier()?;
        }
    }
    let sc = compiled_moe_scratch(ctx.ws);
    let step = args!(RoutedStep; moe_idx: moe_idx as usize, m: m, hot: &mw.experts, sc: &sc, d_norm: d_norm, d_res: d_res, accumulate_out: true, pass: ctx.moe_pass);
    backend.exec_routed_moe(ctx, &step, &mw, act)
}

fn dispatch_relu2_accum<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (w1, w2): (
        crate::linear_dispatch::LinearWeight,
        crate::linear_dispatch::LinearWeight,
    ),
    inter: usize,
    clamp_scale: f32,
    (src, acc): (WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let (m, ws) = (ctx.batch.m(), *ctx.ws);
    let (x_in, d_acc) = (ws_slot(&ws, src), ws_slot(&ws, acc));
    ctx_linear(ctx, sink, &w1, (x_in, ws.d_moe_mid))?;
    sink.append_barrier()?;
    MiscKernels::new(ctx.catalog).clamped_relu2_inplace(
        sink,
        ws.d_moe_mid.addr(),
        (m * inter) as i32,
        clamp_scale,
        None,
        &[],
    )?;
    sink.append_barrier()?;
    Ok(w2.linear_f16_residual(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        (ws.d_moe_mid, d_acc, Some(d_acc)),
        m as i32,
    )?)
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
    if sh.gate.w.addr() == 0 {
        return dispatch_relu2_accum(
            ctx,
            sink,
            (sh.up, sh.down),
            ctx.cfg.moe.shared_inter as usize,
            0.0,
            (src, acc),
        );
    }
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
            let up = (ctx.ws.d_mla_mlp_up.addr() != 0).then_some(ctx.ws.d_mla_mlp_up);
            mlp.dispatch_from_norm(
                ctx.catalog,
                ctx.weight_arena,
                ctx.ws_arena,
                sink,
                s,
                mid,
                up,
                a,
                a,
                ctx.nvfp4_seq,
                m,
                ctx.cfg.hidden_size as i32,
                inter,
            )
        }
        DenseMlpWeights::Separate(mlp) => dispatch_separate_mlp_accum(ctx, sink, &mlp, (src, acc)),
        DenseMlpWeights::Relu2 { w1, w2 } => dispatch_relu2_accum(
            ctx,
            sink,
            (w1, w2),
            ctx.cfg.intermediate_size as usize,
            0.0,
            (src, acc),
        ),
    }
}

pub(crate) fn dispatch_dense_relu2<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, dst): (u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 { w1, w2 }) =
        ctx.layers[layer as usize].channel_mixer
    else {
        return Err(EngineError::Runtime(format!(
            "layer {layer} missing DenseRelu2"
        )));
    };
    let (m, ws) = (ctx.batch.m(), *ctx.ws);
    let (x_in, y_out) = (ws_slot(&ws, src), ws_slot(&ws, dst));
    sink.set_profile_tag(OP_TAG_DENSE_MLP);
    ctx_linear(ctx, sink, &w1, (x_in, ws.d_moe_mid))?;
    sink.append_barrier()?;
    MiscKernels::new(ctx.catalog).clamped_relu2_inplace(
        sink,
        ws.d_moe_mid.addr(),
        (m * ctx.cfg.intermediate_size as usize) as i32,
        ctx.cfg.nemochonk.relu2_clamp_scale,
        None,
        &[],
    )?;
    sink.append_barrier()?;
    ctx_linear(ctx, sink, &w2, (ws.d_moe_mid, y_out))
}

/// Launches router top-k + latent down-proj onto `sink` (shared by trunk `LatentMoeRoute` & MTP).
pub(crate) fn dispatch_latent_route_kernels<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    moe: &LatentMoeWeights,
    (x_shortcut, d_latent_in, m): (DevSlice, DevSlice, usize),
) -> Result<(), EngineError> {
    let (ws, bias_in_score, rb_addr) = (
        *env.ws,
        !env.cfg.nemochonk.router_bias_on_logits,
        moe.router_bias.opt_addr(),
    );
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    let tk = env.cfg.moe.num_experts_per_tok as i32;
    let rp = pod!(MoeRouter512Stage2Params;
        x = x_shortcut.addr(), logits_scratch = ws.d_router_logits.addr(),
        score_bias = if bias_in_score { rb_addr.unwrap_or(0) } else { 0 },
        out_ids = ws.d_router_ids.addr(), out_wts = ws.d_router_wts.addr(),
        m = m as i32, num_experts = env.cfg.moe.num_experts as i32,
        hidden = env.cfg.hidden_size as i32, top_k = tk, moe_min_k = tk,
        use_sigmoid = 1, norm_topk_prob = 1,
        route_scale = env.cfg.moe.route_scale, moe_top_p = 1.0);
    MoeKernels::new(env.catalog).moe_router_512_topk_prefill(
        sink,
        moe.router_w.addr(),
        (!bias_in_score).then_some(rb_addr).flatten(),
        &rp,
    )?;
    env.lin(sink, &moe.down_proj, (x_shortcut, d_latent_in), m as i32)
}

/// Runs clamped squared-ReLU shared expert MLP (`shared_w1 -> clamped_relu2 -> shared_w2`).
pub(crate) fn dispatch_latent_shared_raw<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    moe: &LatentMoeWeights,
    (x_in, y_out, m): (DevSlice, DevSlice, usize),
) -> Result<(), EngineError> {
    let (ws, m_i32) = (*env.ws, m as i32);
    sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
    env.lin(sink, &moe.shared_w1, (x_in, ws.d_moe_mid), m_i32)?;
    sink.append_barrier()?;
    MiscKernels::new(env.catalog).clamped_relu2_inplace(
        sink,
        ws.d_moe_mid.addr(),
        (m * env.cfg.moe.moe_intermediate_size as usize) as i32,
        env.cfg.nemochonk.relu2_clamp_scale,
        None,
        &[],
    )?;
    sink.append_barrier()?;
    env.lin(sink, &moe.shared_w2, (ws.d_moe_mid, y_out), m_i32)
}

/// Runs post-expert latent RMSNorm + up-projection (`expert_norm -> up_proj`).
pub(crate) fn dispatch_latent_finish_post<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    moe: &LatentMoeWeights,
    (latent_src, y_out, m): (DevSlice, DevSlice, usize),
) -> Result<(), EngineError> {
    let (ws, m_i32, latent) = (*env.ws, m as i32, env.cfg.nemochonk.moe_latent_dim as i32);
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    rmsnorm_f16_typed(
        env.catalog,
        sink,
        env.ws_arena,
        env.weight_arena,
        latent_src,
        moe.expert_norm,
        ws.d_wide_in,
        m_i32,
        latent,
        env.cfg.rms_norm_eps,
    )?;
    sink.append_barrier()?;
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
    env.lin(sink, &moe.up_proj, (ws.d_wide_in, y_out), m_i32)
}

pub(crate) fn dispatch_latent_moe_route<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    backend: &mut CompiledBackend<'_, S>,
    layer: u16,
    src: WsSlot,
) -> Result<(), EngineError> {
    let moe = *ctx.layers[layer as usize].latent_moe(layer)?;
    let (m, x_in) = (ctx.batch.m(), ws_slot(ctx.ws, src));
    let sc = compiled_split_moe_scratch(ctx.ws, ctx.cfg, ctx.prefill_chunk_m);
    let mut env = DsaExecEnv::from_ctx(ctx);
    match backend {
        CompiledBackend::Live(rt, ..) => {
            dispatch_latent_route_kernels(&mut env, rt.compute()?, &moe, (x_in, sc.d_x, m))?;
        }
        CompiledBackend::Sink(s, _) => {
            dispatch_latent_route_kernels(&mut env, *s, &moe, (x_in, sc.d_x, m))?;
        }
    }
    backend.begin_split_route(ctx.ws_arena, &sc, m)
}

pub(crate) fn dispatch_latent_shared_expert<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, dst): (u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let moe = *ctx.layers[layer as usize].latent_moe(layer)?;
    let (x_in, y_out, m) = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, dst), ctx.batch.m());
    dispatch_latent_shared_raw(&mut DsaExecEnv::from_ctx(ctx), sink, &moe, (x_in, y_out, m))
}

pub(crate) fn dispatch_latent_moe_finish<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    backend: &mut CompiledBackend<'_, S>,
    layer: u16,
    dst: WsSlot,
    want_probe: bool,
) -> Result<Option<RouteProbe>, EngineError> {
    let moe = *ctx.layers[layer as usize].latent_moe(layer)?;
    let (m, y_out) = (ctx.batch.m(), ws_slot(ctx.ws, dst));
    let sc = compiled_split_moe_scratch(ctx.ws, ctx.cfg, ctx.prefill_chunk_m);
    let step = args!(SplitRoutedStep; moe_layer_idx: moe.moe_layer_idx, hot: &moe.hot, cold_override: None, sc: &sc, m: m, want_probe: want_probe);
    let (latent_src, probe_out) = backend.finish_split_routed(ctx, &step)?;
    let mut env = DsaExecEnv::from_ctx(ctx);
    match backend {
        CompiledBackend::Live(rt, ..) => {
            dispatch_latent_finish_post(&mut env, rt.compute()?, &moe, (latent_src, y_out, m))?;
        }
        CompiledBackend::Sink(s, _) => {
            s.append_barrier()?;
            dispatch_latent_finish_post(&mut env, *s, &moe, (latent_src, y_out, m))?;
        }
    }
    Ok(probe_out)
}
