//! Unified `M=1` and `M=2..=8` Flash-Next MoE routing, hot/cold hybrid execution, and EPLB swap helpers.

use xedeek_l0::{MiscKernels, MoeKernels, SharedGuFusedArgs};

use crate::causal_target::{ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::decode::inject_hc_block;
use crate::flash_next::loader::experts::{execute_expert_swap, ExpertSwapMode};
use crate::flash_next::model_config_types::{
    OP_TAG_HC_INJECT, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN,
    OP_TAG_SHARED_EXPERT,
};
use crate::flash_next::model_types::{
    BatchDecodeScratch, LayerDeviceWeights, LoadedModel, MoeLayerMode, WorkspaceSlices,
};
use crate::linear_dispatch::{dispatch_shared_gu_silu, WeightQuant};
use crate::moe::{
    build_batch_hot_meta_dev, collect_batch_routed_pack, dispatch_moe_dn_grouped,
    dispatch_moe_dn_m1, dispatch_moe_gu_grouped, dispatch_moe_gu_m1, dispatch_router_512_topk,
    eval_and_upload_cold_dev, partition_m1_routes, record_decode_rows, ColdBatchRoutes,
    ColdEvalWork, ColdUploadBufs, GroupedHotMeta, GroupedMoeDispatch, GroupedMoeIo,
    HostColdLayerSource, M1MoeDispatch, MoeActivation, RoutedPack, Router512Dispatch,
    Router512Mode, VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF,
    MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::policy::SwapDecision;
use crate::EngineError;

const MAX_FUSED_ROUTER_SHARED_INTER: i32 = 1024;

#[must_use]
const fn supports_fused_router_shared_gu(
    has_shared: bool,
    shared_gu_quant: WeightQuant,
    hidden: i32,
    sh_inter: i32,
    num_e: i32,
) -> bool {
    has_shared
        && matches!(shared_gu_quant, WeightQuant::W4A16G128)
        && hidden >= 2048
        && (hidden % 128) == 0
        && sh_inter > 0
        && sh_inter <= MAX_FUSED_ROUTER_SHARED_INTER
        && (sh_inter % 16) == 0
        && num_e > 0
        && num_e <= 512
}

#[must_use]
fn can_fuse_shared_dn(model: &LoadedModel, layer: usize, m: usize) -> bool {
    let inter = model.config.moe_intermediate_size as i32;
    let sh_inter = model.config.shared_inter.max(128) as i32;
    model.layers[layer].shared_expert().is_some_and(|sh| {
        sh_inter == inter && (1..=4).contains(&m) && sh.dn.quant == WeightQuant::W4A16G128
    })
}

/// Device byte address of `layer`'s row in `model.d_slot_table`.
#[inline]
#[must_use]
pub(crate) fn slot_row_addr(model: &LoadedModel, layer: usize) -> u64 {
    model.d_slot_table.device_addr() + ((layer * (model.config.num_experts as usize) * 2) as u64)
}

/// Unified 512-expert router dispatch across `M=1`, `M=2..=8` batch/verify, and prefill chunks.
pub(crate) fn launch_moe_router(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    (out_ids, out_wts, out_keff): (u64, u64, u64),
    mode: Router512Mode,
    allow_fused_shared_gu: bool,
) -> Result<bool, EngineError> {
    let (dl, cfg, ws) = (&model.layers[layer], &model.config, model.ws);
    let shared = dl.shared_expert();
    let sh_inter = cfg.shared_inter.max(128) as i32;
    let shared_gu = shared
        .filter(|sh| {
            allow_fused_shared_gu
                && (1..=4).contains(&m)
                && supports_fused_router_shared_gu(
                    true,
                    sh.gu_quant,
                    cfg.hidden_size as i32,
                    sh_inter,
                    cfg.num_experts as i32,
                )
        })
        .map(|sh| SharedGuFusedArgs {
            qw: sh.gu_w.addr,
            sc: sh.gu_s.addr,
            out_mid: ws.shared_mid.addr,
            sh_inter,
        });
    let d = Router512Dispatch {
        x: ws.norm.addr,
        router_w: dl.router_w.addr,
        router_bias: dl.router_bias.opt_addr(),
        router_logits: ws.router_logits.addr,
        out_ids,
        out_wts,
        out_keff: Some(out_keff),
        m,
        top_p: model.moe_top_p,
        min_k: model.moe_min_k,
        shared_gate_w: shared.and_then(|sh| sh.gate_w.opt_addr()),
        hc_post: Some((dl.mlp_hc.post_addr(ws.hc_post), dl.mlp_hc.dhc.active)),
        shared_hc_post: shared.is_some().then_some(ws.shared_hc_post.addr),
        shared_gu,
        mode,
        ..Router512Dispatch::from_config(cfg)
    };
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    dispatch_router_512_topk(&model.catalog, list, &d)?;
    Ok(shared_gu.is_some())
}

pub(crate) fn launch_shared_expert(
    model: &mut LoadedModel,
    layer: usize,
    m: i32,
    skip_gu: bool,
    skip_dn: bool,
) -> Result<(), EngineError> {
    let Some(sh) = model.layers[layer].shared_expert().copied() else {
        return Ok(());
    };
    if skip_gu && skip_dn {
        return Ok(());
    }
    let (h, si, ws) = (
        model.config.hidden_size as i32,
        model.config.shared_inter.max(128) as i32,
        model.ws,
    );
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_SHARED_EXPERT);
    if !skip_gu {
        dispatch_shared_gu_silu(
            &model.catalog,
            list,
            sh.gu_quant,
            ws.norm.addr,
            sh.gu_w.addr,
            sh.gu_s.addr,
            sh.gu_gs.addr,
            model.nvfp4_seq.as_ref(),
            ws.shared_mid.addr,
            m,
            si,
            h,
        )?;
    }
    if !skip_dn {
        sh.dn.linear_f16(
            &model.catalog,
            list,
            &model.weight_arena,
            &mut model.workspace_arena,
            (ws.shared_mid, ws.shared_out),
            m,
        )?;
    }
    Ok(())
}

type SharedDnTuple = Option<(u64, u64, u64)>;

#[inline]
fn mlp_post_addrs(dl: &LayerDeviceWeights, ws: &WorkspaceSlices) -> (u64, Option<u64>, bool, bool) {
    let sh = dl.shared_expert();
    let has_sh_gate = sh.is_some_and(|s| s.gate_w.addr != 0);
    let mlp_post = dl.mlp_hc.post_addr(ws.hc_post);
    let sh_post = sh.is_some().then_some(if has_sh_gate {
        ws.shared_hc_post.addr
    } else {
        mlp_post
    });
    (mlp_post, sh_post, sh.is_some(), has_sh_gate)
}

fn hc_shared_dn_args(
    dl: &LayerDeviceWeights,
    ws: &WorkspaceSlices,
    fuse_sh_dn: bool,
) -> (u64, Option<u64>, bool, Option<u64>, SharedDnTuple) {
    let (mlp_post, sh_post, has_sh, has_sh_gate) = mlp_post_addrs(dl, ws);
    let sh_dn = fuse_sh_dn
        .then(|| dl.shared_expert())
        .flatten()
        .map(|sh| (ws.shared_mid.addr, sh.dn.w.addr, sh.dn.s.addr));
    let sh_out = (has_sh && !fuse_sh_dn).then_some(ws.shared_out.addr);
    (mlp_post, sh_post, has_sh_gate, sh_out, sh_dn)
}

fn launch_moe_m1_hot(
    model: &mut LoadedModel,
    layer: usize,
    fuse_hc: bool,
    fuse_sh_dn: bool,
) -> Result<(), EngineError> {
    let (cfg, ws) = (&model.config, model.ws);
    let d = M1MoeDispatch {
        quants: (model.gu_quant, model.dn_quant),
        activation: MoeActivation::SwiGlu {
            gate_cap: cfg.swiglu_gate_cap,
            up_cap: cfg.swiglu_up_cap,
        },
        weights: model.layers[layer].hot_experts.addrs(),
        x: ws.norm.addr,
        mid: ws.moe_mid.addr,
        y: ws.moe_out.addr,
        active_ids: ws.hot_pack.addr,
        active_wts: ws.hot_pack.offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4).addr,
        num_active: cfg.num_experts_per_tok as i32,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe_intermediate_size as i32,
        ..Default::default()
    };
    let (mlp_post, sh_post, _, sh_out, sh_dn) =
        hc_shared_dn_args(&model.layers[layer], &ws, fuse_sh_dn);
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_m1(&model.catalog, list, &d)?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    if !fuse_hc {
        return Ok(dispatch_moe_dn_m1(&model.catalog, list, &d, None)?);
    }
    let (shared_mid, shared_dn_qw, shared_dn_sc) = sh_dn.unwrap_or((0, 0, 0));
    let a = xedeek_l0::MoeW4a16DownAccumHcInjectParams {
        x_mid: ws.moe_mid.addr,
        experts_qw: d.weights.dn_qw,
        experts_sc: d.weights.dn_sc,
        active_expert_ids: d.active_ids,
        active_expert_weights: d.active_wts,
        x_hc: ws.x_hc.addr,
        mlp_post,
        shared_out: sh_out.unwrap_or(0),
        sh_post: sh_post.unwrap_or(0),
        shared_mid,
        shared_dn_qw,
        shared_dn_sc,
        num_active: d.num_active,
        hidden: d.hidden,
        inter: d.inter,
        ..Default::default()
    };
    Ok(
        xedeek_l0::MoeKernels::new(&model.catalog).moe_w4a16_down_accum_hc_inject(
            list,
            &a,
            0,
            None,
            &[],
        )?,
    )
}

/// Builds a [`GroupedMoeDispatch`] for `layer` using `model`'s workspace and config.
pub(crate) fn grouped_moe_dispatch(
    model: &LoadedModel,
    layer: usize,
    m: usize,
    meta: GroupedHotMeta,
) -> GroupedMoeDispatch {
    let (cfg, ws) = (&model.config, model.ws);
    GroupedMoeDispatch {
        quants: (model.gu_quant, model.dn_quant),
        activation: MoeActivation::SwiGlu {
            gate_cap: cfg.swiglu_gate_cap,
            up_cap: cfg.swiglu_up_cap,
        },
        weights: model.layers[layer].hot_experts.addrs(),
        meta,
        io: GroupedMoeIo {
            x: ws.norm.addr,
            mid: ws.moe_mid.addr,
            pair_out: ws.moe_pair_out.addr,
            y: ws.moe_out.addr,
            ..Default::default()
        },
        m: m as i32,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe_intermediate_size as i32,
        ..Default::default()
    }
}

fn launch_moe_grouped_hot(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    (pack_addr, dm, meta_ready): (u64, u64, bool),
    (fuse_hc, fuse_sh_dn): (bool, bool),
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok as usize;
    let meta = if meta_ready {
        GroupedHotMeta::from_batch_meta_addr(dm, m, top_k)
    } else {
        let sr = slot_row_addr(model, layer);
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        let routed = (
            pack_addr,
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            Some(pack_addr + BATCH_ROUTED_KEFF_OFF as u64),
        );
        build_batch_hot_meta_dev(&model.catalog, list, routed, sr, dm, (m, top_k))?
    };
    let d = grouped_moe_dispatch(model, layer, m, meta);
    let (dl, ws, cfg) = (&model.layers[layer], model.ws, &model.config);
    let (mlp_post, sh_post, has_sh_gate, sh_out, sh_dn) = hc_shared_dn_args(dl, &ws, fuse_sh_dn);
    let (p_st, sh_st) = (
        dl.mlp_hc.post_stride(),
        if dl.mlp_hc.dhc.active || has_sh_gate {
            4
        } else {
            0
        },
    );
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_grouped(&model.catalog, list, &d)?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    if !fuse_hc {
        return Ok(dispatch_moe_dn_grouped(&model.catalog, list, &d, None)?);
    }
    let (shared_mid, shared_dn_qw, shared_dn_sc) = sh_dn.unwrap_or((0, 0, 0));
    let s1 = xedeek_l0::MoeGroupedDownStage1Params {
        x_mid: ws.moe_mid.addr,
        experts_qw: d.weights.dn_qw,
        experts_sc: d.weights.dn_sc,
        group_slots: meta.slots,
        group_tok_cnt: meta.cnt,
        group_pair_ids: meta.pids,
        group_tok_wts: meta.wts,
        pair_out_half: ws.moe_pair_out.addr,
        num_groups: meta.num_groups,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe_intermediate_size as i32,
        ..Default::default()
    };
    let s2 = xedeek_l0::MoeDownReduceHcInjectParams {
        pair_out_half: ws.moe_pair_out.addr,
        tok_hot_cnt: meta.hcnt,
        tok_hot_pair_ids: meta.hpids,
        x_hc: ws.x_hc.addr,
        mlp_post,
        shared_out: sh_out.unwrap_or(0),
        sh_post: sh_post.unwrap_or(0),
        shared_mid,
        shared_dn_qw,
        shared_dn_sc,
        m: m as i32,
        top_k: meta.tok_pair_stride,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe_intermediate_size as i32,
        mlp_post_stride: p_st,
        sh_post_stride: sh_st,
        ..Default::default()
    };
    Ok(MoeKernels::new(&model.catalog).moe_w4a16_down_grouped_accum_hc_inject(list, &s1, &s2)?)
}

/// Only ordinary decode can promote immediately. A verified row can still be rejected.
pub(crate) enum SingleMoeRoutes<'a> {
    Prefill,
    Decode { promo_pending: Option<&'a mut bool> },
    Verify(&'a mut VerifyRouteEntry),
}

/// Route accounting mode for batched (`M=2..=8`) Flash-Next MoE steps.
pub(super) enum BatchMoeRoutes<'a> {
    Prefill,
    Decode,
    Verify(&'a mut [VerifyRouteEntry]),
}

/// Configuration for [`run_batched_moe_step`].
pub(super) struct BatchMoeStep<'a> {
    pub(super) scratch: &'a mut BatchDecodeScratch,
    pub(super) layer: usize,
    pub(super) m: usize,
    pub(super) allow_fused_verify: bool,
    pub(super) fuse_hc_inject: bool,
    pub(super) record_metrics: bool,
    pub(super) promo_ev_pending: &'a mut bool,
    pub(super) routes: BatchMoeRoutes<'a>,
}

enum FlashMoeExec<'a> {
    Single(SingleMoeRoutes<'a>),
    Batch(BatchMoeStep<'a>),
}

pub(crate) fn run_single_moe_step(
    model: &mut LoadedModel,
    layer: usize,
    routes: SingleMoeRoutes<'_>,
) -> Result<(), EngineError> {
    run_flash_moe_step(model, layer, FlashMoeExec::Single(routes))
}

pub(super) fn run_batched_moe_step(
    model: &mut LoadedModel,
    step: BatchMoeStep<'_>,
) -> Result<(), EngineError> {
    let layer = step.layer;
    run_flash_moe_step(model, layer, FlashMoeExec::Batch(step))
}

/// Returns whether `m` is eligible for `M=2..4` fused verify router-to-meta and 1-stage MoE down paths.
#[must_use]
pub(crate) const fn supports_fused_verify_mb(m: usize) -> bool {
    m >= 2 && m <= 4
}

fn enqueue_flash_route_d2h(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    exec: &mut FlashMoeExec<'_>,
) -> Result<(), EngineError> {
    let list = model.runtime.compute()?;
    model.staging.ev_route.reset()?;
    if model.expert_banks[layer].host().is_some() {
        let nb = m * (model.config.hidden_size as usize) * 2;
        model.ws.norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.staging.h_x_norm,
            0,
            nb,
            None,
            &[],
        )?;
    }
    match exec {
        FlashMoeExec::Single(_) => model.ws.routed_pack.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.staging.h_routed_pack,
            0,
            std::mem::size_of::<RoutedPack>(),
            Some(&model.staging.ev_route),
            &[],
        )?,
        FlashMoeExec::Batch(b) => list.copy_d2h(
            &mut b.scratch.h_batch_routed_pack,
            &b.scratch.d_batch_routed_pack,
            SIZEOF_BATCH_ROUTED_PACK,
            Some(&model.staging.ev_route),
            &[],
        )?,
    }
    Ok(())
}

fn launch_flash_moe_gpu(
    model: &mut LoadedModel,
    layer: usize,
    (m, lcap, is_resident, fuse_hc): (usize, usize, bool, bool),
    exec: &mut FlashMoeExec<'_>,
) -> Result<(), EngineError> {
    let (fuse_sh_dn, sr) = (
        fuse_hc && can_fuse_shared_dn(model, layer, m),
        slot_row_addr(model, layer),
    );
    let (fused_sh_gu, fuse_meta) = match exec {
        FlashMoeExec::Single(_) => {
            let (rp, hp, s) = (
                model.ws.routed_pack,
                model.ws.hot_pack,
                MAX_ROUTED_EXPERTS_CAP * 4,
            );
            let pack = (
                rp.addr,
                rp.offset_bytes(s).addr,
                rp.offset_bytes(2 * s).addr,
            );
            let mode = if lcap > 0 {
                Router512Mode::M1HotPack {
                    d_slot_row: sr,
                    hot_slots: hp.addr,
                    hot_wts: hp.offset_bytes(s).addr,
                }
            } else {
                Router512Mode::Chunked
            };
            (launch_moe_router(model, layer, 1, pack, mode, true)?, false)
        }
        FlashMoeExec::Batch(b) => {
            // Consume the previous promotion before ev_route lets the host reuse ev_promo.
            if !is_resident && lcap > 0 && *b.promo_ev_pending {
                model
                    .runtime
                    .compute()?
                    .barrier(None, &[&model.staging.ev_promo])?;
                *b.promo_ev_pending = false;
            }
            let (pa, dm) = b.scratch.moe_addrs();
            let fm = b.allow_fused_verify && supports_fused_verify_mb(m) && lcap > 0;
            let pack = (
                pa,
                pa + BATCH_ROUTED_WTS_OFF as u64,
                pa + BATCH_ROUTED_KEFF_OFF as u64,
            );
            let mode = if fm {
                Router512Mode::BatchMeta { d_slot_row: sr, dm }
            } else {
                Router512Mode::Chunked
            };
            let gu = launch_moe_router(model, layer, m, pack, mode, b.allow_fused_verify)?;
            (gu, fm)
        }
    };
    if !is_resident {
        enqueue_flash_route_d2h(model, layer, m, exec)?;
    }
    launch_shared_expert(model, layer, m as i32, fused_sh_gu, fuse_sh_dn)?;
    if lcap > 0 {
        if !is_resident {
            model.staging.ev_hot_moe.reset()?;
        }
        match exec {
            FlashMoeExec::Single(_) => launch_moe_m1_hot(model, layer, fuse_hc, fuse_sh_dn)?,
            FlashMoeExec::Batch(b) => {
                let (pa, dm) = b.scratch.moe_addrs();
                launch_moe_grouped_hot(
                    model,
                    layer,
                    m,
                    (pa, dm, fuse_meta),
                    (fuse_hc, fuse_sh_dn),
                )?;
            }
        }
        if !is_resident {
            model
                .runtime
                .compute()?
                .barrier(Some(&model.staging.ev_hot_moe), &[])?;
        }
    }
    Ok(())
}

fn run_flash_moe_step(
    model: &mut LoadedModel,
    layer: usize,
    mut exec: FlashMoeExec<'_>,
) -> Result<(), EngineError> {
    let lcap = model.layer_hot_caps[layer] as usize;
    let (num_e, top_k) = (
        model.config.num_experts as usize,
        model.config.num_experts_per_tok as usize,
    );
    let is_resident = MoeLayerMode::for_layer(lcap, num_e) == MoeLayerMode::ResidentGpu;
    let (m, fuse_hc, record_metrics, res_verify) = match &exec {
        FlashMoeExec::Single(r) => (
            1,
            lcap > 0 && model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4,
            !matches!(r, SingleMoeRoutes::Prefill),
            false,
        ),
        FlashMoeExec::Batch(b) => (
            b.m,
            lcap > 0 && b.fuse_hc_inject,
            b.record_metrics,
            b.record_metrics,
        ),
    };
    launch_flash_moe_gpu(model, layer, (m, lcap, is_resident, fuse_hc), &mut exec)?;
    if is_resident {
        if !fuse_hc {
            inject_moe_residual(model, layer, m, true, false)?;
        }
        let hot_u = if matches!(exec, FlashMoeExec::Single(_)) {
            top_k
        } else {
            (m * top_k).min(num_e)
        } as u64;
        model.step_tracker.record_moe_step(
            record_metrics,
            res_verify,
            hot_u,
            0,
            0,
            model.step_bytes.expert_bytes,
        );
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    model
        .staging
        .ev_route
        .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
    if record_metrics {
        model.step_tracker.record_route_wait(t0.elapsed());
    }
    match exec {
        FlashMoeExec::Single(r) => finish_single_hybrid(model, layer, fuse_hc, record_metrics, r),
        FlashMoeExec::Batch(b) => finish_batch_hybrid(model, b, fuse_hc),
    }
}

fn finish_single_hybrid(
    model: &mut LoadedModel,
    layer: usize,
    fuse_hc: bool,
    record_metrics: bool,
    mut routes: SingleMoeRoutes<'_>,
) -> Result<(), EngineError> {
    let (num_e, top_k) = (
        model.config.num_experts as usize,
        model.config.num_experts_per_tok as usize,
    );
    let rp: RoutedPack = *bytemuck::from_bytes(
        &model.staging.h_routed_pack.as_bytes()[..std::mem::size_of::<RoutedPack>()],
    );
    let k_eff = (rp.k_eff.max(0) as usize)
        .min(top_k)
        .min(MAX_ROUTED_EXPERTS_CAP);
    let ids = &rp.ids[..k_eff];
    let is_verify = matches!(routes, SingleMoeRoutes::Verify(_));
    match &mut routes {
        SingleMoeRoutes::Prefill => {
            model
                .residency
                .record_prefill_token(layer as u32, ids, top_k as u32)?;
        }
        SingleMoeRoutes::Decode { .. } => {
            model
                .residency
                .record_decode_round(layer as u32, ids, 1, top_k)?;
        }
        SingleMoeRoutes::Verify(entry) => entry.capture(ids),
    }
    let split = partition_m1_routes(
        &model.residency,
        layer,
        num_e,
        true,
        ids,
        &rp.wts[..k_eff],
        true,
    )?;
    let ((hot_slots, _), (eids, wts)) = (split.hot(), split.cold());
    let (h, c) = (hot_slots.len() as u64, eids.len() as u64);
    finish_hybrid_cold_and_residual(
        model,
        (layer, 1),
        (fuse_hc, record_metrics, is_verify),
        (h, c, c),
        ColdEvalWork::M1 { eids, wts },
    )?;
    if let SingleMoeRoutes::Decode {
        promo_pending: Some(p),
    } = routes
    {
        maybe_apply_eplb_swap(model, layer, p)?;
    }
    Ok(())
}

fn finish_batch_hybrid(
    model: &mut LoadedModel,
    mut step: BatchMoeStep<'_>,
    fuse_hc: bool,
) -> Result<(), EngineError> {
    let (layer, m) = (step.layer, step.m);
    let (num_e, top_k) = (
        model.config.num_experts as usize,
        model.config.num_experts_per_tok as usize,
    );
    let mut pack_copy = [0u8; SIZEOF_BATCH_ROUTED_PACK];
    pack_copy
        .copy_from_slice(&step.scratch.h_batch_routed_pack.as_bytes()[..SIZEOF_BATCH_ROUTED_PACK]);
    let (mut cold, mut captured) = (
        ColdBatchRoutes::new(),
        [VerifyRouteEntry::default(); MAX_VERIFY_M],
    );
    let hot_unique = collect_batch_routed_pack(
        &mut model.residency,
        layer,
        (m, num_e, top_k),
        &pack_copy,
        &mut cold,
        |t, row_ids, res| {
            match &mut step.routes {
                BatchMoeRoutes::Prefill => {
                    res.record_prefill_token(layer as u32, row_ids, top_k as u32)?;
                }
                BatchMoeRoutes::Verify(rows) => rows[t].capture(row_ids),
                BatchMoeRoutes::Decode => captured[t].capture(row_ids),
            }
            Ok(())
        },
    )?;
    let (_, cold_u, cold_v) = cold.stats();
    finish_hybrid_cold_and_residual(
        model,
        (layer, m),
        (fuse_hc, step.record_metrics, step.record_metrics),
        (hot_unique, cold_u, cold_v),
        ColdEvalWork::Batch { m, cold: &cold },
    )?;
    if matches!(step.routes, BatchMoeRoutes::Decode) {
        let it = captured[..m].iter().map(|e| &e.ids[..e.k_eff as usize]);
        record_decode_rows(&mut model.residency, layer, top_k, it)?;
        if model.enable_eplb {
            maybe_apply_eplb_swap(model, layer, step.promo_ev_pending)?;
        }
    }
    Ok(())
}

fn maybe_apply_eplb_swap(
    model: &mut LoadedModel,
    layer: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let mut decisions: Vec<SwapDecision> = Vec::new();
    model
        .residency
        .plan_rebalance(layer as u32, &mut decisions)?;
    for dec in &decisions {
        execute_expert_swap(model, dec, ExpertSwapMode::DecodeCompute, promo_ev_pending)?;
    }
    Ok(())
}

fn finish_hybrid_cold_and_residual(
    model: &mut LoadedModel,
    (layer, m): (usize, usize),
    (fuse_hc, record_metrics, is_verify): (bool, bool, bool),
    (hot_u, cold_u, cold_v): (u64, u64, u64),
    work: ColdEvalWork<'_>,
) -> Result<(), EngineError> {
    model.step_tracker.record_moe_step(
        record_metrics,
        is_verify,
        hot_u,
        cold_u,
        cold_v,
        model.step_bytes.expert_bytes,
    );
    let (has_hot, has_sh) = (
        model.layer_hot_caps[layer] > 0,
        model.layers[layer].shared_expert().is_some(),
    );
    let has_work = match &work {
        ColdEvalWork::M1 { eids, .. } => !eids.is_empty(),
        ColdEvalWork::Batch { cold, .. } => cold.stats().2 > 0,
        ColdEvalWork::Prefill { .. } => true,
    };
    let has_cold = if let Some(host) = model.expert_banks[layer].host().filter(|_| has_work) {
        let (spec, lens) = (model.cold_moe_spec(), model.expert_lens);
        let (gg, dg) = (
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        );
        let src = HostColdLayerSource::new(host, lens, gg, dg);
        let check_hot = (record_metrics && has_hot).then_some(&model.staging.ev_hot_moe);
        let d_dst = if has_hot {
            model.ws.y_cpu
        } else {
            model.ws.moe_out
        };
        let list = model.runtime.compute()?;
        let mut bufs = ColdUploadBufs {
            h_x_norm: &model.staging.h_x_norm,
            h_y_cpu: &mut model.staging.h_y_cpu,
            ws_arena: &mut model.workspace_arena,
            list,
            d_dst,
        };
        let st =
            eval_and_upload_cold_dev(&model.cpu_engine, &src, spec, work, check_hot, &mut bufs)?;
        if record_metrics {
            model.step_tracker.record_cpu_cold(st.elapsed);
            if has_hot {
                model.step_tracker.record_cpu_dominance(st.cpu_dominated);
            }
        }
        true
    } else {
        if !has_hot && !has_sh {
            let slab = model
                .workspace_arena
                .slab_mut(model.ws.moe_out.alloc.slab_idx)?;
            let off = model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off;
            model.runtime.compute()?.fill_zero_at(
                slab,
                off,
                m * (model.config.hidden_size as usize) * 2,
                None,
                &[],
            )?;
        }
        false
    };
    if fuse_hc {
        if has_cold {
            let hc = model.layers[layer].mlp_hc;
            inject_hc_block(model, hc.dhc.active, model.ws.y_cpu, hc.hc_post, m)?;
        }
        return Ok(());
    }
    inject_moe_residual(model, layer, m, has_hot, has_cold)
}

/// Injects batched (`M = 1..=8`) MoE + optional shared-expert + optional CPU cold residual into `ws.x_hc`.
pub(crate) fn inject_moe_residual(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    gpu_wrote_moe_out: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let dhc = model.layers[layer].mlp_hc.dhc.active;
    let h = model.config.hidden_size as usize;
    let (mlp_post, sh_post, has_sh, has_sh_gate) = mlp_post_addrs(&model.layers[layer], &model.ws);
    let (ws, cat) = (model.ws, &model.catalog);
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    let y_add = (gpu_wrote_moe_out && has_cold).then_some(ws.y_cpu.addr);
    let moe_active = gpu_wrote_moe_out || has_cold;
    for ti in 0..if dhc { 1 } else { m } {
        let bn = if dhc { m as i32 } else { 1 };
        let xhc = ws.x_hc.offset_bytes(ti * 8 * h).addr;
        let moe = ws.moe_out.offset_bytes(ti * 2 * h).addr;
        let sh = has_sh.then_some(ws.shared_out.offset_bytes(ti * 2 * h).addr);
        let shp = if dhc {
            sh_post
        } else {
            has_sh.then_some(if has_sh_gate {
                ws.shared_hc_post.offset_bytes(ti * 16).addr
            } else {
                mlp_post
            })
        };
        let yt = y_add.map(|b| b + (ti * 2 * h) as u64);
        let misc = MiscKernels::new(cat);
        if moe_active && (has_sh || yt.is_some()) {
            misc.hc_dual_block_inject_with_residual(
                list, xhc, moe, mlp_post, sh, shp, xhc, h as i32, bn, yt,
            )?;
        } else if let Some((out, post)) = if moe_active {
            Some((moe, mlp_post))
        } else {
            sh.zip(shp)
        } {
            misc.hc_block_inject(list, xhc, out, post, xhc, h as i32, bn, None)?;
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
