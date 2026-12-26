//! Unified `M=1` and `M=2..=8` Flash-Next MoE routing, hot/cold hybrid execution, and EPLB swap helpers.

use xedeek_core::ModelConfig;
use xedeek_l0::{ComputeSink, MiscKernels, MoeKernels, MoeRouterStage1SharedGuParams};

use crate::causal_target::{ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::decode::{dispatch_inject_hc_block, with_model_ctx, FlashDispatchCtx};
use crate::flash_next::loader::experts::{execute_expert_swap, ExpertSwapMode};
use crate::flash_next::model_types::{
    BatchDecodeScratch, LayerDeviceWeights, LoadedModel, MoeLayerMode, WorkspaceSlices,
};
use crate::linear_dispatch::{dispatch_shared_gu_silu, WeightQuant};
use crate::moe::{
    build_batch_hot_meta_dev, collect_batch_routed_pack, dispatch_grouped_moe_pair,
    dispatch_moe_dn_grouped, dispatch_moe_dn_m1, dispatch_moe_gu_grouped, dispatch_moe_gu_m1,
    eval_and_upload_cold_dev, partition_m1_routes, record_decode_rows,
    try_build_resident_prefill_meta_dev, ColdBatchRoutes, ColdEvalWork, ColdUploadBufs,
    GroupedHotMeta, GroupedMoeDispatch, GroupedMoeIo, HostColdLayerSource, HotExpertAddrs,
    M1MoeDispatch, MoeActivation, MoeMetaTarget, RoutedPack, Router512Dispatch, Router512Mode,
    VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_CHUNK_M, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::policy::SwapDecision;
use crate::telemetry::op_profiler::{
    OP_TAG_HC_INJECT, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN,
    OP_TAG_SHARED_EXPERT,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

const MAX_FUSED_ROUTER_SHARED_INTER: i32 = 1024;

#[must_use]
const fn supports_fused_router_shared_gu(
    has_shared: bool,
    q: WeightQuant,
    h: i32,
    si: i32,
    ne: i32,
) -> bool {
    has_shared
        && matches!(q, WeightQuant::W4A16G128)
        && h >= 2048
        && (h % 128) == 0
        && si > 0
        && si <= MAX_FUSED_ROUTER_SHARED_INTER
        && (si % 16) == 0
        && ne > 0
        && ne <= 512
}

/// Returns whether `m` is eligible for `M=2..4` fused verify router-to-meta and 1-stage MoE down paths.
#[must_use]
pub(crate) const fn supports_fused_verify_mb(m: usize) -> bool {
    m >= 2 && m <= 4
}

#[inline]
#[must_use]
pub(crate) const fn slot_row_addr_from(d_slot_table: u64, num_experts: usize, layer: usize) -> u64 {
    d_slot_table + ((layer * num_experts * 2) as u64)
}

#[inline]
pub(crate) fn make_grouped_moe_dispatch(
    cfg: &ModelConfig,
    quants: (ExpertQuant, ExpertQuant),
    weights: HotExpertAddrs,
    meta: GroupedHotMeta,
    io: GroupedMoeIo,
    m: usize,
) -> GroupedMoeDispatch {
    GroupedMoeDispatch {
        quants,
        activation: MoeActivation::SwiGlu {
            gate_cap: cfg.swiglu_gate_cap,
            up_cap: cfg.swiglu_up_cap,
        },
        weights,
        meta,
        io,
        m: m as i32,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe_intermediate_size as i32,
        ..Default::default()
    }
}

#[inline]
pub(crate) fn default_grouped_io(ws: &WorkspaceSlices) -> GroupedMoeIo {
    GroupedMoeIo {
        x: ws.norm.addr(),
        mid: ws.moe_mid.addr(),
        pair_out: ws.moe_pair_out.addr(),
        y: ws.moe_out.addr(),
        ..Default::default()
    }
}

/// Router pack + mode selector for [`dispatch_flash_router`].
#[derive(Clone, Copy)]
pub(crate) enum FlashRouterTarget {
    M1(bool, bool),
    Batch(u64, u64, bool, bool),
    Prefill(u64),
}

/// Unified [`ComputeSink`]-generic 512-expert router dispatch across decode, verify, and prefill.
/// Returns `(fused_shared_gu, batch_meta_ready)`.
pub(crate) fn dispatch_flash_router<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    layer: usize,
    m: usize,
    target: FlashRouterTarget,
) -> Result<(bool, bool), EngineError> {
    let (cfg, ws, shared) = (ctx.cfg, &ctx.ws, dl.shared_expert());
    let sr = slot_row_addr_from(ctx.d_slot_table, cfg.num_experts as usize, layer);
    let (out_ids, out_wts, out_keff, mode, allow_sh, fm) = match target {
        FlashRouterTarget::M1(has_hot, allow_fused) => {
            let (rp, hp, s) = (ws.routed_pack, ws.hot_pack, MAX_ROUTED_EXPERTS_CAP * 4);
            let mode = if has_hot {
                Router512Mode::M1HotPack {
                    d_slot_row: sr,
                    hot_slots: hp.addr(),
                    hot_wts: hp.offset_bytes(s).addr(),
                }
            } else {
                Router512Mode::Chunked
            };
            (
                rp.addr(),
                rp.offset_bytes(s).addr(),
                rp.offset_bytes(2 * s).addr(),
                mode,
                allow_fused,
                false,
            )
        }
        FlashRouterTarget::Batch(pa, dm, has_hot, allow_fused) => {
            let fm = allow_fused && supports_fused_verify_mb(m) && has_hot;
            let mode = if fm {
                Router512Mode::BatchMeta { d_slot_row: sr, dm }
            } else {
                Router512Mode::Chunked
            };
            (
                pa,
                pa + BATCH_ROUTED_WTS_OFF as u64,
                pa + BATCH_ROUTED_KEFF_OFF as u64,
                mode,
                allow_fused,
                fm,
            )
        }
        FlashRouterTarget::Prefill(base) => {
            let s = (PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64;
            (
                base,
                base + s,
                base + 2 * s,
                Router512Mode::Chunked,
                false,
                false,
            )
        }
    };
    let sh_inter = cfg.shared_inter.max(128) as i32;
    let shared_gu = shared
        .filter(|sh| {
            allow_sh
                && (1..=4).contains(&m)
                && supports_fused_router_shared_gu(
                    true,
                    sh.gu_quant,
                    cfg.hidden_size as i32,
                    sh_inter,
                    cfg.num_experts as i32,
                )
        })
        .map(|sh| MoeRouterStage1SharedGuParams {
            shared_gu_qw: sh.gu_w.addr(),
            shared_gu_sc: sh.gu_s.addr(),
            shared_mid: ws.shared_mid.addr(),
            sh_inter,
            ..Default::default()
        });
    let d = Router512Dispatch {
        x: ws.norm.addr(),
        router_w: dl.router_w.addr(),
        router_bias: dl.router_bias.opt_addr(),
        router_logits: ws.router_logits.addr(),
        out_ids,
        out_wts,
        out_keff: Some(out_keff),
        m,
        top_p: ctx.moe_top_p,
        min_k: ctx.moe_min_k,
        shared_gate_w: shared.and_then(|sh| sh.gate_w.opt_addr()),
        hc_post: Some((dl.mlp_hc.post_addr(ws.hc_post), dl.mlp_hc.dhc.active)),
        shared_hc_post: shared.is_some().then_some(ws.shared_hc_post.addr()),
        shared_gu,
        mode,
        ..Router512Dispatch::from_config(cfg)
    };
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    d.dispatch(ctx.catalog, sink)?;
    Ok((shared_gu.is_some(), fm))
}

pub(crate) fn dispatch_shared_expert<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    m: i32,
    skip_gu: bool,
    skip_dn: bool,
) -> Result<(), EngineError> {
    let Some(sh) = dl.shared_expert().copied() else {
        return Ok(());
    };
    if skip_gu && skip_dn {
        return Ok(());
    }
    let (h, si, ws) = (
        ctx.cfg.hidden_size as i32,
        ctx.cfg.shared_inter.max(128) as i32,
        ctx.ws,
    );
    sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
    if !skip_gu {
        dispatch_shared_gu_silu(
            ctx.catalog,
            sink,
            sh.gu_quant,
            ws.norm.addr(),
            sh.gu_w.addr(),
            sh.gu_s.addr(),
            sh.gu_gs.addr(),
            ctx.nvfp4_seq,
            ws.shared_mid.addr(),
            m,
            si,
            h,
        )?;
    }
    if !skip_dn {
        sh.dn.linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (ws.shared_mid, ws.shared_out),
            m,
        )?;
    }
    Ok(())
}

#[inline]
fn mlp_post_addrs(dl: &LayerDeviceWeights, ws: &WorkspaceSlices) -> (u64, Option<u64>, bool, bool) {
    let sh = dl.shared_expert();
    let has_sh_gate = sh.is_some_and(|s| s.gate_w.addr() != 0);
    let mlp_post = dl.mlp_hc.post_addr(ws.hc_post);
    let sh_post = sh.is_some().then_some(if has_sh_gate {
        ws.shared_hc_post.addr()
    } else {
        mlp_post
    });
    (mlp_post, sh_post, sh.is_some(), has_sh_gate)
}

fn dispatch_shared_and_hot_moe<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    (layer, m): (usize, usize),
    has_hot: bool,
    batch_meta: Option<(u64, u64, bool)>,
    (fused_sh_gu, fuse_hc): (bool, bool),
) -> Result<(), EngineError> {
    let sh = dl.shared_expert();
    let fuse_sh_dn = fuse_hc
        && (1..=4).contains(&m)
        && ctx.cfg.shared_inter.max(128) == ctx.cfg.moe_intermediate_size
        && sh.is_some_and(|s| s.dn.quant == WeightQuant::W4A16G128);
    dispatch_shared_expert(ctx, sink, dl, m as i32, fused_sh_gu, fuse_sh_dn)?;
    if !has_hot {
        return Ok(());
    }
    let (cfg, ws, moe_k) = (ctx.cfg, &ctx.ws, MoeKernels::new(ctx.catalog));
    let (mlp_post, sh_post, has_sh, has_sh_gate) = mlp_post_addrs(dl, ws);
    let shared_out = if has_sh && !fuse_sh_dn {
        ws.shared_out.addr()
    } else {
        0
    };
    let (shared_mid, shared_dn_qw, shared_dn_sc) =
        sh.filter(|_| fuse_sh_dn).map_or((0, 0, 0), |s| {
            (ws.shared_mid.addr(), s.dn.w.addr(), s.dn.s.addr())
        });
    let sh_args = [
        mlp_post,
        sh_post.unwrap_or(0),
        shared_out,
        shared_mid,
        shared_dn_qw,
        shared_dn_sc,
    ];
    let Some((pack_addr, dm, meta_ready)) = batch_meta else {
        let d = M1MoeDispatch {
            quants: (ctx.gu_quant, ctx.dn_quant),
            activation: MoeActivation::SwiGlu {
                gate_cap: cfg.swiglu_gate_cap,
                up_cap: cfg.swiglu_up_cap,
            },
            weights: dl.hot_experts.addrs(),
            x: ws.norm.addr(),
            mid: ws.moe_mid.addr(),
            y: ws.moe_out.addr(),
            active_ids: ws.hot_pack.addr(),
            active_wts: ws.hot_pack.offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4).addr(),
            num_active: cfg.num_experts_per_tok as i32,
            hidden: cfg.hidden_size as i32,
            inter: cfg.moe_intermediate_size as i32,
            ..Default::default()
        };
        sink.set_profile_tag(OP_TAG_MOE_W3_GU);
        dispatch_moe_gu_m1(ctx.catalog, sink, &d)?;
        sink.set_profile_tag(OP_TAG_MOE_W4_DN);
        if !fuse_hc {
            return Ok(dispatch_moe_dn_m1(ctx.catalog, sink, &d, None)?);
        }
        let [mlp_post, sh_post, shared_out, shared_mid, shared_dn_qw, shared_dn_sc] = sh_args;
        let a = xedeek_l0::MoeW4a16DownAccumHcInjectParams {
            x_mid: ws.moe_mid.addr(),
            experts_qw: d.weights.dn_qw,
            experts_sc: d.weights.dn_sc,
            active_expert_ids: d.active_ids,
            active_expert_weights: d.active_wts,
            x_hc: ws.x_hc.addr(),
            mlp_post,
            shared_out,
            sh_post,
            shared_mid,
            shared_dn_qw,
            shared_dn_sc,
            num_active: d.num_active,
            hidden: d.hidden,
            inter: d.inter,
            ..Default::default()
        };
        return Ok(moe_k.moe_w4a16_down_accum_hc_inject(sink, &a, 0, None, &[])?);
    };
    dispatch_grouped_hot_moe(
        ctx,
        sink,
        dl,
        (layer, m, pack_addr, dm, meta_ready),
        (fuse_hc, has_sh_gate),
        sh_args,
    )
}

fn dispatch_grouped_hot_moe<S: ComputeSink + ?Sized>(
    ctx: &FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    (layer, m, pack_addr, dm, meta_ready): (usize, usize, u64, u64, bool),
    (fuse_hc, has_sh_gate): (bool, bool),
    [mlp_post, sh_post, shared_out, shared_mid, shared_dn_qw, shared_dn_sc]: [u64; 6],
) -> Result<(), EngineError> {
    let (cfg, ws, top_k) = (ctx.cfg, &ctx.ws, ctx.cfg.num_experts_per_tok as usize);
    let meta = if meta_ready {
        GroupedHotMeta::from_batch_meta_addr(dm, m, top_k)
    } else {
        let sr = slot_row_addr_from(ctx.d_slot_table, cfg.num_experts as usize, layer);
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        let routed = (
            pack_addr,
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            Some(pack_addr + BATCH_ROUTED_KEFF_OFF as u64),
        );
        build_batch_hot_meta_dev(ctx.catalog, sink, routed, sr, dm, (m, top_k))?
    };
    let d = make_grouped_moe_dispatch(
        cfg,
        (ctx.gu_quant, ctx.dn_quant),
        dl.hot_experts.addrs(),
        meta,
        default_grouped_io(ws),
        m,
    );
    sink.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_grouped(ctx.catalog, sink, &d)?;
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
    if !fuse_hc {
        return Ok(dispatch_moe_dn_grouped(ctx.catalog, sink, &d, None)?);
    }
    let s1 = xedeek_l0::MoeGroupedDownStage1Params {
        x_mid: ws.moe_mid.addr(),
        experts_qw: d.weights.dn_qw,
        experts_sc: d.weights.dn_sc,
        group_slots: meta.slots,
        group_tok_cnt: meta.cnt,
        group_pair_ids: meta.pids,
        group_tok_wts: meta.wts,
        pair_out_half: ws.moe_pair_out.addr(),
        num_groups: meta.num_groups,
        hidden: d.hidden,
        inter: d.inter,
        ..Default::default()
    };
    let s2 = xedeek_l0::MoeDownReduceHcInjectParams {
        pair_out_half: ws.moe_pair_out.addr(),
        tok_hot_cnt: meta.hcnt,
        tok_hot_pair_ids: meta.hpids,
        x_hc: ws.x_hc.addr(),
        mlp_post,
        shared_out,
        sh_post,
        shared_mid,
        shared_dn_qw,
        shared_dn_sc,
        m: m as i32,
        top_k: meta.tok_pair_stride,
        hidden: d.hidden,
        inter: d.inter,
        mlp_post_stride: dl.mlp_hc.post_stride(),
        sh_post_stride: if dl.mlp_hc.dhc.active || has_sh_gate {
            4
        } else {
            0
        },
        ..Default::default()
    };
    Ok(MoeKernels::new(ctx.catalog).moe_w4a16_down_grouped_accum_hc_inject(sink, &s1, &s2)?)
}

/// Injects MoE + optional shared-expert + optional CPU cold residual into `ws.x_hc` on `sink`.
pub(crate) fn dispatch_inject_moe_residual<S: ComputeSink + ?Sized>(
    ctx: &FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    m: usize,
    gpu_wrote_moe_out: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let (dhc, h, ws) = (dl.mlp_hc.dhc.active, ctx.cfg.hidden_size as usize, &ctx.ws);
    let (mlp_post, sh_post, has_sh, has_sh_gate) = mlp_post_addrs(dl, ws);
    sink.set_profile_tag(OP_TAG_HC_INJECT);
    let (y_add, moe_active, misc) = (
        (gpu_wrote_moe_out && has_cold).then_some(ws.y_cpu.addr()),
        gpu_wrote_moe_out || has_cold,
        MiscKernels::new(ctx.catalog),
    );
    for ti in 0..if dhc { 1 } else { m } {
        let (bn, xhc, moe) = (
            if dhc { m as i32 } else { 1 },
            ws.x_hc.offset_bytes(ti * 8 * h).addr(),
            ws.moe_out.offset_bytes(ti * 2 * h).addr(),
        );
        let sh = has_sh.then_some(ws.shared_out.offset_bytes(ti * 2 * h).addr());
        let shp = if dhc {
            sh_post
        } else {
            has_sh.then_some(if has_sh_gate {
                ws.shared_hc_post.offset_bytes(ti * 16).addr()
            } else {
                mlp_post
            })
        };
        let yt = y_add.map(|b| b + (ti * 2 * h) as u64);
        if moe_active && (has_sh || yt.is_some()) {
            misc.hc_dual_block_inject_with_residual(
                sink, xhc, moe, mlp_post, sh, shp, xhc, h as i32, bn, yt,
            )?;
        } else if let Some((out, post)) = if moe_active {
            Some((moe, mlp_post))
        } else {
            sh.zip(shp)
        } {
            misc.hc_block_inject(sink, xhc, out, post, xhc, h as i32, bn, None)?;
        }
    }
    Ok(())
}

/// Dispatches a complete full-resident MoE layer (`M=1`, `M=2..=8`, or `M>8` prefill) on `sink`.
/// Shared by live resident decode/verify/prefill paths AND offline [`xedeek_l0::RecordingComputeSink`] tests.
pub(crate) fn dispatch_resident_flash_moe<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    (layer, m): (usize, usize),
    batch_addrs: Option<(u64, u64)>,
    prefill_addrs: (u64, u64),
    (allow_fused_verify, fuse_hc): (bool, bool),
) -> Result<bool, EngineError> {
    let (num_e, top_k) = (
        ctx.cfg.num_experts as usize,
        ctx.cfg.num_experts_per_tok as usize,
    );
    if m <= MAX_VERIFY_M && (m == 1 || batch_addrs.is_some()) {
        let ba = (m > 1).then_some(batch_addrs).flatten();
        let target = ba.map_or(
            FlashRouterTarget::M1(true, allow_fused_verify),
            |(pa, dm)| FlashRouterTarget::Batch(pa, dm, true, allow_fused_verify),
        );
        let (fused_sh_gu, fm) = dispatch_flash_router(ctx, sink, dl, layer, m, target)?;
        dispatch_shared_and_hot_moe(
            ctx,
            sink,
            dl,
            (layer, m),
            true,
            ba.map(|(p, d)| (p, d, fm)),
            (fused_sh_gu, fuse_hc),
        )?;
        if !fuse_hc {
            dispatch_inject_moe_residual(ctx, sink, dl, m, true, false)?;
        }
        return Ok(true);
    }
    dispatch_flash_router(
        ctx,
        sink,
        dl,
        layer,
        m,
        FlashRouterTarget::Prefill(prefill_addrs.0),
    )?;
    let s = (PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64;
    let sr = slot_row_addr_from(ctx.d_slot_table, num_e, layer);
    let Some(meta) = try_build_resident_prefill_meta_dev(
        ctx.catalog,
        sink,
        (
            prefill_addrs.0,
            prefill_addrs.0 + s,
            Some(prefill_addrs.0 + 2 * s),
        ),
        sr,
        MoeMetaTarget::flat_prefill(prefill_addrs.1),
        (m, num_e, top_k),
    )?
    else {
        return Ok(false);
    };
    dispatch_shared_expert(ctx, sink, dl, m as i32, false, false)?;
    let d = make_grouped_moe_dispatch(
        ctx.cfg,
        (ctx.gu_quant, ctx.dn_quant),
        dl.hot_experts.addrs(),
        meta,
        default_grouped_io(&ctx.ws),
        m,
    );
    dispatch_grouped_moe_pair(ctx.catalog, sink, &d, None)?;
    dispatch_inject_moe_residual(ctx, sink, dl, m, true, false)?;
    Ok(true)
}

pub(crate) fn inject_moe_residual(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    gpu_wrote: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    with_model_ctx(model, |ctx, list| {
        dispatch_inject_moe_residual(ctx, list, &layers[layer], m, gpu_wrote, has_cold)
    })
}

/// Route accounting mode for unified Flash-Next (`M=1` and `M=2..=8`) MoE steps.
pub(crate) enum FlashMoeRoutes<'a> {
    Prefill,
    Decode { promo_pending: Option<&'a mut bool> },
    Verify(&'a mut [VerifyRouteEntry]),
}

/// Runs a complete live `M=1` (`scratch = None`) or `M=2..=8` (`scratch = Some`) Flash-Next MoE step.
pub(crate) fn run_flash_moe_step(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    mut scratch: Option<&mut BatchDecodeScratch>,
    promo_ev_pending: Option<&mut bool>,
    routes: FlashMoeRoutes<'_>,
) -> Result<(), EngineError> {
    let (lcap, num_e, top_k) = (
        model.layer_hot_caps[layer] as usize,
        model.config.num_experts as usize,
        model.config.num_experts_per_tok as usize,
    );
    let (is_m1, record_metrics) = (
        scratch.is_none(),
        !matches!(routes, FlashMoeRoutes::Prefill),
    );
    let allow_fused = is_m1 || !matches!(routes, FlashMoeRoutes::Decode { .. });
    let fuse_hc = lcap > 0
        && allow_fused
        && model.dn_quant == ExpertQuant::W4A16G128
        && model.config.hc_count == 4;
    let (batch_addrs, layers) = (
        scratch.as_ref().map(|sc| sc.moe_addrs()),
        std::sync::Arc::clone(&model.layers),
    );
    let dl = &layers[layer];

    if MoeLayerMode::for_layer(lcap, num_e) == MoeLayerMode::ResidentGpu {
        with_model_ctx(model, |ctx, list| {
            dispatch_resident_flash_moe(
                ctx,
                list,
                dl,
                (layer, m),
                batch_addrs,
                (0, 0),
                (allow_fused, fuse_hc),
            )
        })?;
        let hot_u = if is_m1 { top_k } else { (m * top_k).min(num_e) } as u64;
        let eb = model.step_bytes.expert_bytes;
        model.step_tracker.record(StepEvent::Moe(
            record_metrics,
            !is_m1 && record_metrics,
            [hot_u, 0, 0],
            eb,
        ));
        return Ok(());
    }
    if let (false, true, Some(p)) = (is_m1, lcap > 0, promo_ev_pending) {
        if std::mem::take(p) {
            model
                .runtime
                .compute()?
                .barrier(None, &[&model.staging.ev_promo])?;
        }
    }
    let has_hot = lcap > 0;
    let target = batch_addrs.map_or(FlashRouterTarget::M1(has_hot, allow_fused), |(pa, dm)| {
        FlashRouterTarget::Batch(pa, dm, has_hot, allow_fused)
    });
    let (fused_sh_gu, fm) = with_model_ctx(model, |ctx, list| {
        dispatch_flash_router(ctx, list, dl, layer, m, target)
    })?;
    enqueue_route_d2h(model, layer, m, has_hot, scratch.as_deref_mut())?;
    with_model_ctx(model, |ctx, list| {
        dispatch_shared_and_hot_moe(
            ctx,
            list,
            dl,
            (layer, m),
            has_hot,
            batch_addrs.map(|(p, d)| (p, d, fm)),
            (fused_sh_gu, fuse_hc),
        )
    })?;
    if has_hot {
        model
            .runtime
            .compute()?
            .barrier(Some(&model.staging.ev_hot_moe), &[])?;
    }
    finish_hybrid_moe(
        model,
        (layer, m),
        (fuse_hc, record_metrics),
        scratch,
        routes,
    )
}

fn enqueue_route_d2h(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    has_hot: bool,
    scratch: Option<&mut BatchDecodeScratch>,
) -> Result<(), EngineError> {
    let list = model.runtime.compute()?;
    model.staging.ev_route.reset()?;
    if has_hot {
        model.staging.ev_hot_moe.reset()?;
    }
    if model.expert_banks[layer].host().is_some() {
        model.ws.norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.staging.h_x_norm,
            0,
            m * (model.config.hidden_size as usize) * 2,
            None,
            &[],
        )?;
    }
    match scratch {
        None => model.ws.routed_pack.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.staging.h_routed_pack,
            0,
            std::mem::size_of::<RoutedPack>(),
            Some(&model.staging.ev_route),
            &[],
        )?,
        Some(sc) => list.copy_d2h(
            &mut sc.h_batch_routed_pack,
            &sc.d_batch_routed_pack,
            SIZEOF_BATCH_ROUTED_PACK,
            Some(&model.staging.ev_route),
            &[],
        )?,
    }
    Ok(())
}

fn finish_hybrid_moe(
    model: &mut LoadedModel,
    (layer, m): (usize, usize),
    (fuse_hc, record_metrics): (bool, bool),
    scratch: Option<&mut BatchDecodeScratch>,
    mut routes: FlashMoeRoutes<'_>,
) -> Result<(), EngineError> {
    let t0 = std::time::Instant::now();
    model
        .staging
        .ev_route
        .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
    if record_metrics {
        model
            .step_tracker
            .record(StepEvent::RouteWait(t0.elapsed()));
    }
    let (num_e, top_k, mut cold) = (
        model.config.num_experts as usize,
        model.config.num_experts_per_tok as usize,
        ColdBatchRoutes::new(),
    );
    let m1_split;
    let (counts, is_verify, work) = match scratch {
        None => {
            let rp: RoutedPack = *bytemuck::from_bytes(
                &model.staging.h_routed_pack.as_bytes()[..std::mem::size_of::<RoutedPack>()],
            );
            let k = (rp.k_eff.max(0) as usize)
                .min(top_k)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let ids = &rp.ids[..k];
            let res = &mut model.residency;
            match &mut routes {
                FlashMoeRoutes::Prefill => {
                    res.record_prefill_token(layer as u32, ids, top_k as u32)?;
                }
                FlashMoeRoutes::Decode { .. } => {
                    res.record_decode_round(layer as u32, ids, 1, top_k)?;
                }
                FlashMoeRoutes::Verify(rows) => rows[0].capture(ids),
            }
            m1_split = partition_m1_routes(res, layer, num_e, true, ids, &rp.wts[..k], true)?;
            let ((hot_s, _), (eids, wts)) = (m1_split.hot(), m1_split.cold());
            let cu = eids.len() as u64;
            (
                (hot_s.len() as u64, cu, cu),
                matches!(routes, FlashMoeRoutes::Verify(_)),
                ColdEvalWork::M1 { eids, wts },
            )
        }
        Some(sc) => {
            let mut captured = [VerifyRouteEntry::default(); MAX_VERIFY_M];
            let hot_u = collect_batch_routed_pack(
                &mut model.residency,
                layer,
                (m, num_e, top_k),
                &sc.h_batch_routed_pack.as_bytes()[..SIZEOF_BATCH_ROUTED_PACK],
                &mut cold,
                |t, row_ids, res| {
                    match &mut routes {
                        FlashMoeRoutes::Prefill => {
                            res.record_prefill_token(layer as u32, row_ids, top_k as u32)?;
                        }
                        FlashMoeRoutes::Verify(rows) => rows[t].capture(row_ids),
                        FlashMoeRoutes::Decode { .. } => captured[t].capture(row_ids),
                    }
                    Ok(())
                },
            )?;
            if matches!(routes, FlashMoeRoutes::Decode { .. }) {
                record_decode_rows(
                    &mut model.residency,
                    layer,
                    top_k,
                    captured[..m].iter().map(|e| &e.ids[..e.k_eff as usize]),
                )?;
            }
            let (_, cu, cv) = cold.stats();
            (
                (hot_u, cu, cv),
                record_metrics,
                ColdEvalWork::Batch { m, cold: &cold },
            )
        }
    };
    finish_cold_and_rebalance(
        model,
        (layer, m),
        (fuse_hc, record_metrics, is_verify),
        counts,
        work,
        routes,
    )
}

fn finish_cold_and_rebalance(
    model: &mut LoadedModel,
    (layer, m): (usize, usize),
    (fuse_hc, record_metrics, is_verify): (bool, bool, bool),
    (hot_u, cold_u, cold_v): (u64, u64, u64),
    work: ColdEvalWork<'_>,
    routes: FlashMoeRoutes<'_>,
) -> Result<(), EngineError> {
    model.step_tracker.record(StepEvent::Moe(
        record_metrics,
        is_verify,
        [hot_u, cold_u, cold_v],
        model.step_bytes.expert_bytes,
    ));
    let (has_hot, has_sh) = (
        model.layer_hot_caps[layer] > 0,
        model.layers[layer].shared_expert().is_some(),
    );
    let has_cold = if let Some(host) = model.expert_banks[layer].host().filter(|_| cold_v > 0) {
        let src = HostColdLayerSource::new(
            host,
            model.expert_lens,
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        );
        let check_hot = (record_metrics && has_hot).then_some(&model.staging.ev_hot_moe);
        let (spec, d_dst) = (
            model.cold_moe_spec(),
            if has_hot {
                model.ws.y_cpu
            } else {
                model.ws.moe_out
            },
        );
        let mut bufs = ColdUploadBufs {
            h_x_norm: &model.staging.h_x_norm,
            h_y_cpu: &mut model.staging.h_y_cpu,
            ws_arena: &mut model.workspace_arena,
            list: model.runtime.compute()?,
            d_dst,
        };
        let st =
            eval_and_upload_cold_dev(&model.cpu_engine, &src, spec, work, check_hot, &mut bufs)?;
        if record_metrics {
            model.step_tracker.record(StepEvent::CpuCold(st.elapsed));
            if has_hot {
                model
                    .step_tracker
                    .record(StepEvent::CpuDominance(st.cpu_dominated));
            }
        }
        true
    } else {
        if !has_hot && !has_sh {
            model.ws.moe_out.fill_zero(
                &mut model.workspace_arena,
                model.runtime.compute()?,
                m * (model.config.hidden_size as usize) * 2,
            )?;
        }
        false
    };
    if fuse_hc {
        if has_cold {
            let (hc, y_cpu) = (model.layers[layer].mlp_hc, model.ws.y_cpu);
            with_model_ctx(model, |ctx, list| {
                dispatch_inject_hc_block(ctx, list, hc.dhc.active, y_cpu, hc.hc_post, m)
            })?;
        }
    } else {
        inject_moe_residual(model, layer, m, has_hot, has_cold)?;
    }
    if let FlashMoeRoutes::Decode {
        promo_pending: Some(p),
    } = routes
    {
        let mut decisions: Vec<SwapDecision> = Vec::new();
        model
            .residency
            .plan_rebalance(layer as u32, &mut decisions)?;
        for dec in &decisions {
            execute_expert_swap(model, dec, ExpertSwapMode::DecodeCompute, p)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::supports_fused_router_shared_gu;
    use crate::linear_dispatch::WeightQuant;

    #[test]
    fn supports_fused_router_shared_gu_accepts_qwen4_512_and_qwen38_640() {
        for (ok, has, q, h, si, ne) in [
            (true, true, WeightQuant::W4A16G128, 2048, 512, 256),
            (true, true, WeightQuant::W4A16G128, 2560, 640, 512),
            (true, true, WeightQuant::W4A16G128, 2560, 1024, 512),
            (false, true, WeightQuant::W4A16G128, 2560, 1040, 512),
            (false, true, WeightQuant::W4A16G128, 2560, 648, 512),
            (false, true, WeightQuant::Q8G128, 2560, 640, 512),
            (false, true, WeightQuant::W4A16G128, 2560, 640, 513),
            (false, false, WeightQuant::W4A16G128, 2560, 640, 512),
        ] {
            assert_eq!(supports_fused_router_shared_gu(has, q, h, si, ne), ok);
        }
    }
}
