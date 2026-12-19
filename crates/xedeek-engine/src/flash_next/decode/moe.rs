//! Single-token (`M=1`) MoE routing, hot/cold hybrid execution, and EPLB swap helpers.

use crate::policy::{ExpertResidencyTracker, SwapDecision};
use xedeek_l0::MoeKernels;

use crate::causal_target::ExpertQuant;
use crate::flash_next::kernels::{
    hc_block_inject, hc_dual_block_inject_with_residual, moe_router_512_topk_mb_with_batch_meta,
    moe_router_512_topk_with_hot_pack, moe_w4a16_down_grouped_accum_hc_inject, SharedGuFusedArgs,
};
use crate::flash_next::loader::experts::{execute_expert_swap, ExpertSwapMode};
use crate::flash_next::model_config_types::{
    OP_TAG_HC_INJECT, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN,
    OP_TAG_SHARED_EXPERT,
};
use crate::flash_next::model_types::{
    HostColdLayerSource, LayerDeviceWeights, LoadedModel, MoeLayerMode, WorkspaceSlices,
};
pub(crate) use crate::flash_next::moe_exec::MAX_COLD_GROUPS;
use crate::flash_next::moe_exec::{eval_cold_experts_batch, eval_cold_experts_m1};
use crate::flash_next::moe_packs::{
    RoutedPack, VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF,
    DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF,
    DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF,
    DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::linear_dispatch::{
    dispatch_moe_dn_grouped, dispatch_moe_dn_m1, dispatch_moe_gu_grouped, dispatch_moe_gu_m1,
    dispatch_shared_gu_silu, WeightQuant,
};
use crate::EngineError;

/// Maximum `shared_inter` eligible for fused router + `shared_gu` stage-1 dispatch (`1024`).
///
/// Both `launch_moe_router_stage1_shared_gu_gate_m1` and `launch_moe_router_stage1_with_shared_gu_impl`
/// assign one independent 16-row workgroup per tile (`sh_inter / 16`) with fixed per-WG SLM (`2-8 KiB`),
/// so `Qwen3.8-Flash-Next` (`sh_inter = 640`) executes cleanly with zero SLM/GRF growth.
pub(crate) const MAX_FUSED_ROUTER_SHARED_INTER: i32 = 1024;

/// Returns `true` when the layer's `shared_expert` gate+up projection can be fused into router stage 1.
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

/// Returns `true` when `shared_dn` can fuse into `moe_w4a16_down[_grouped]_accum_hc_inject`.
#[must_use]
pub(crate) fn can_fuse_shared_dn(model: &LoadedModel, layer: usize, m: usize) -> bool {
    let dl = &model.layers[layer];
    let inter = model.config.moe_intermediate_size as i32;
    let sh_inter = model.config.shared_inter.max(128) as i32;
    dl.shared_gu_w.addr != 0
        && sh_inter == inter
        && (1..=4).contains(&m)
        && dl.shared_dn.quant == WeightQuant::W4A16G128
}

fn launch_moe_m1_router(
    model: &mut LoadedModel,
    layer: usize,
    has_hot_slots: bool,
) -> Result<bool, EngineError> {
    let rp = model.ws.routed_pack;
    let hot_pack = has_hot_slots.then_some((
        model.ws.hot_pack.addr,
        model
            .ws
            .hot_pack
            .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
            .addr,
    ));
    launch_moe_router_impl(
        model,
        layer,
        1,
        (
            rp.addr,
            rp.offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4).addr,
            rp.offset_bytes(MAX_ROUTED_EXPERTS_CAP * 8).addr,
        ),
        None,
        hot_pack,
        true,
    )
}

pub(crate) fn launch_shared_expert(
    model: &mut LoadedModel,
    layer: usize,
    m: i32,
    skip_gu: bool,
    skip_dn: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    if dl.shared_gu_w.addr == 0 || (skip_gu && skip_dn) {
        return Ok(());
    }
    let hidden = model.config.hidden_size as i32;
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_SHARED_EXPERT);
    if !skip_gu {
        dispatch_shared_gu_silu(
            &model.catalog,
            list,
            dl.shared_gu_quant,
            model.ws.norm.addr,
            dl.shared_gu_w.addr,
            dl.shared_gu_s.addr,
            dl.shared_gu_gs.addr,
            model.nvfp4_seq.as_ref(),
            model.ws.shared_mid.addr,
            m,
            sh_inter,
            hidden,
        )?;
    }
    if !skip_dn {
        dl.shared_dn.linear_f16(
            &model.catalog,
            list,
            model.ws.shared_mid.addr,
            model.ws.shared_out.addr,
            m,
        )?;
    }
    Ok(())
}

fn dispatch_moe_m1_gu(model: &mut LoadedModel, layer: usize) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_m1(
        &model.catalog,
        list,
        model.gu_quant,
        model.ws.norm.addr,
        dl.hot_gu_qw.addr,
        dl.hot_gu_sc.addr,
        dl.hot_gu_gs.addr,
        model.ws.hot_pack.addr,
        model.ws.moe_mid.addr,
        model.config.num_experts_per_tok as i32,
        model.config.moe_intermediate_size as i32,
        model.config.hidden_size as i32,
        model.config.swiglu_gate_cap,
        model.config.swiglu_up_cap,
    )?;
    Ok(())
}

fn dispatch_moe_m1_dn(model: &mut LoadedModel, layer: usize) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hp_wts = model
        .ws
        .hot_pack
        .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
        .addr;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    dispatch_moe_dn_m1(
        &model.catalog,
        list,
        model.dn_quant,
        model.ws.moe_mid.addr,
        dl.hot_dn_qw.addr,
        dl.hot_dn_sc.addr,
        dl.hot_dn_gs.addr,
        model.ws.hot_pack.addr,
        hp_wts,
        model.ws.moe_out.addr,
        model.config.num_experts_per_tok as i32,
        model.config.hidden_size as i32,
        model.config.moe_intermediate_size as i32,
        None,
        0,
    )?;
    Ok(())
}

fn dispatch_moe_m1_dn_hc_inject(
    model: &mut LoadedModel,
    layer: usize,
    mlp_post: u64,
    sh_post: Option<u64>,
    has_shared: bool,
    fuse_shared_dn: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let inter = model.config.moe_intermediate_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let hp_wts = model
        .ws
        .hot_pack
        .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
        .addr;
    let sh_dn = fuse_shared_dn.then_some((
        model.ws.shared_mid.addr,
        dl.shared_dn.w.addr,
        dl.shared_dn.s.addr,
    ));
    let sh_out = (has_shared && !fuse_shared_dn).then_some(model.ws.shared_out.addr);
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    xedeek_l0::MoeKernels::new(&model.catalog).moe_w4a16_down_accum_hc_inject(
        list,
        &xedeek_l0::MoeDownAccumHcInjectArgs {
            x_mid: model.ws.moe_mid.addr,
            experts_qw: dl.hot_dn_qw.addr,
            experts_sc: dl.hot_dn_sc.addr,
            active_expert_ids: model.ws.hot_pack.addr,
            active_expert_weights: hp_wts,
            x_hc: model.ws.x_hc.addr,
            mlp_post,
            shared_out: sh_out,
            sh_post,
            shared_dn: sh_dn,
            num_active: top_k,
            hidden,
            inter,
            split_k: 0,
        },
        None,
        &[],
    )?;
    Ok(())
}

fn launch_moe_m1_hot_experts(model: &mut LoadedModel, layer: usize) -> Result<(), EngineError> {
    dispatch_moe_m1_gu(model, layer)?;
    dispatch_moe_m1_dn(model, layer)
}

pub(super) fn run_moe_m1(
    model: &mut LoadedModel,
    layer: usize,
    allow_eplb: bool,
    is_prefill: bool,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let routes = if is_prefill {
        SingleMoeRoutes::Prefill
    } else {
        SingleMoeRoutes::Decode {
            promo_pending: (allow_eplb && model.enable_eplb).then_some(promo_ev_pending),
        }
    };
    run_single_moe_step(model, layer, routes)
}

/// Only ordinary decode can promote immediately. A verified row can still be rejected.
pub(crate) enum SingleMoeRoutes<'a> {
    Prefill,
    Decode { promo_pending: Option<&'a mut bool> },
    Verify(&'a mut VerifyRouteEntry),
}

pub(crate) fn run_single_moe_step(
    model: &mut LoadedModel,
    layer: usize,
    routes: SingleMoeRoutes<'_>,
) -> Result<(), EngineError> {
    let lcap = model.layer_hot_caps[layer] as usize;
    match MoeLayerMode::for_layer(lcap, model.config.num_experts as usize) {
        MoeLayerMode::ResidentGpu => {
            run_moe_m1_resident(model, layer, matches!(routes, SingleMoeRoutes::Prefill))
        }
        MoeLayerMode::HybridOffload => run_moe_m1_hybrid(model, layer, routes),
    }
}

/// Computes `(mlp_post, sh_post, has_shared, has_sh_gate)` device addresses for `dl`.
#[inline]
fn mlp_post_addrs(dl: &LayerDeviceWeights, ws: &WorkspaceSlices) -> (u64, Option<u64>, bool, bool) {
    let has_shared = dl.shared_gu_w.addr != 0;
    let has_sh_gate = dl.shared_gate_w.addr != 0;
    let mlp_post = if dl.mlp_dhc.active {
        ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let sh_post = has_shared.then_some(if has_sh_gate {
        ws.shared_hc_post.addr
    } else {
        mlp_post
    });
    (mlp_post, sh_post, has_shared, has_sh_gate)
}

fn run_moe_m1_resident(
    model: &mut LoadedModel,
    layer: usize,
    is_prefill: bool,
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok as i32;
    let (mlp_post, sh_post, has_shared, _) = mlp_post_addrs(&model.layers[layer], &model.ws);

    let fuse_hc_inject = model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;
    let fuse_shared_dn = fuse_hc_inject && can_fuse_shared_dn(model, layer, 1);

    let fused_sh_gu = launch_moe_m1_router(model, layer, true)?;
    launch_shared_expert(model, layer, 1, fused_sh_gu, fuse_shared_dn)?;

    if fuse_hc_inject {
        dispatch_moe_m1_gu(model, layer)?;
        dispatch_moe_m1_dn_hc_inject(model, layer, mlp_post, sh_post, has_shared, fuse_shared_dn)?;
    } else {
        launch_moe_m1_hot_experts(model, layer)?;
    }
    model.step_tracker.record_moe_step(
        !is_prefill,
        false,
        top_k as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
    if fuse_hc_inject {
        return Ok(());
    }
    inject_moe_residual(model, layer, 1, true, false)
}

fn run_moe_m1_hybrid(
    model: &mut LoadedModel,
    layer: usize,
    mut routes: SingleMoeRoutes<'_>,
) -> Result<(), EngineError> {
    let is_prefill = matches!(routes, SingleMoeRoutes::Prefill);
    let is_verify = matches!(routes, SingleMoeRoutes::Verify(_));
    let hidden = model.config.hidden_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let num_e = model.config.num_experts as i32;
    let lcap = model.layer_hot_caps[layer];
    let (mlp_post, sh_post, has_shared, _) = mlp_post_addrs(&model.layers[layer], &model.ws);

    let fused_sh_gu = launch_moe_m1_router(model, layer, lcap > 0)?;
    {
        let list = model.runtime.compute()?;
        let ev_route = &model.ev_route;
        ev_route.reset()?;
        model.ws.norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.h_x_norm,
            0,
            (hidden as usize) * 2,
            None,
            &[],
        )?;
        model.ws.routed_pack.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.h_routed_pack,
            0,
            std::mem::size_of::<RoutedPack>(),
            Some(ev_route),
            &[],
        )?;
    }
    let fuse_hc_inject =
        lcap > 0 && model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;
    let fuse_shared_dn = fuse_hc_inject && can_fuse_shared_dn(model, layer, 1);
    launch_shared_expert(model, layer, 1, fused_sh_gu, fuse_shared_dn)?;
    if fuse_hc_inject {
        model.ev_hot_moe.reset()?;
        dispatch_moe_m1_gu(model, layer)?;
        dispatch_moe_m1_dn_hc_inject(model, layer, mlp_post, sh_post, has_shared, fuse_shared_dn)?;
        model
            .runtime
            .compute()?
            .barrier(Some(&model.ev_hot_moe), &[])?;
    } else if lcap > 0 {
        model.ev_hot_moe.reset()?;
        launch_moe_m1_hot_experts(model, layer)?;
        model
            .runtime
            .compute()?
            .barrier(Some(&model.ev_hot_moe), &[])?;
    } else {
        model.runtime.compute()?.fill_zero_at(
            model
                .workspace_arena
                .slab_mut(model.ws.moe_out.alloc.slab_idx)?,
            model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off,
            (hidden as usize) * 2,
            None,
            &[],
        )?;
    }

    let t_rw = std::time::Instant::now();
    model
        .ev_route
        .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
    if !is_prefill {
        model.step_tracker.record_route_wait(t_rw.elapsed());
    }
    let rp: RoutedPack =
        *bytemuck::from_bytes(&model.h_routed_pack.as_bytes()[..std::mem::size_of::<RoutedPack>()]);
    let k_eff = (rp.k_eff.max(0) as usize)
        .min(top_k as usize)
        .min(MAX_ROUTED_EXPERTS_CAP);

    let (mut cold_eids, mut cold_wts, mut hot_cnt) =
        (Vec::with_capacity(k_eff), Vec::with_capacity(k_eff), 0u64);
    let ids = &rp.ids[..k_eff];
    match &mut routes {
        SingleMoeRoutes::Prefill => {
            model
                .residency
                .record_prefill_token(layer as u32, ids, top_k as u32)?;
        }
        SingleMoeRoutes::Decode { .. } => {
            model
                .residency
                .record_decode_round(layer as u32, ids, 1, top_k as usize)?;
        }
        SingleMoeRoutes::Verify(entry) => entry.capture(ids),
    }
    for (&eid, &wt) in ids.iter().zip(rp.wts[..k_eff].iter()) {
        if eid >= num_e {
            return Err(EngineError::Runtime(format!(
                "router returned out-of-range expert id {eid} (num_e={num_e}) at layer={layer} k_eff={k_eff} ids={:?} wts={:?}",
                &rp.ids[..k_eff],
                &rp.wts[..k_eff]
            )));
        }
        if eid >= 0 {
            if model.residency.slot_of(layer as u32, eid as u32)? < 0 {
                cold_eids.push(eid as usize);
                cold_wts.push(wt);
            } else {
                hot_cnt += 1;
            }
        }
    }

    let has_cold = !cold_eids.is_empty();
    model.step_tracker.record_moe_step(
        !is_prefill,
        is_verify,
        hot_cnt,
        cold_eids.len() as u64,
        cold_eids.len() as u64,
        model.step_bytes.expert_bytes,
    );
    if has_cold {
        let t_cold = std::time::Instant::now();
        let spec = model.cold_moe_spec();
        let source = HostColdLayerSource::new(
            &model.host_layers[layer],
            model.expert_lens,
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        );
        let x_u16: &[u16] =
            bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..(hidden as usize) * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..(hidden as usize) * 2]);
        eval_cold_experts_m1(
            &model.cpu_engine,
            &source,
            spec,
            &cold_eids,
            &cold_wts,
            x_u16,
            y_u16,
        )?;
        if !is_prefill {
            model.step_tracker.record_cpu_cold(t_cold.elapsed());
            if lcap > 0 {
                model
                    .step_tracker
                    .record_cpu_dominance(model.ev_hot_moe.is_complete()?);
            }
        }
        let list = model.runtime.compute()?;
        model.ws.y_cpu.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_y_cpu,
            0,
            (hidden as usize) * 2,
            None,
            &[],
        )?;
    }

    if fuse_hc_inject {
        if has_cold {
            let list = model.runtime.compute()?;
            list.set_profile_tag(OP_TAG_HC_INJECT);
            hc_block_inject(
                &model.catalog,
                list,
                model.ws.x_hc.addr,
                model.ws.y_cpu.addr,
                mlp_post,
                model.ws.x_hc.addr,
                hidden,
                1,
                None,
            )?;
        }
    } else {
        inject_moe_residual(model, layer, 1, true, has_cold)?;
    }

    if let SingleMoeRoutes::Decode {
        promo_pending: Some(promo_ev_pending),
    } = routes
    {
        maybe_apply_eplb_swap(model, layer, promo_ev_pending)?;
    }
    Ok(())
}

pub(super) fn maybe_apply_eplb_swap(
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

/// Launches batched (`M = 1..=8`) MoE router top-k (+ optional fused `shared_gu` and/or `M=2..4` batch hot meta).
pub(crate) fn launch_moe_batch_router(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    pack_addr: u64,
    fused_meta_dm: Option<u64>,
    allow_fused_shared_gu: bool,
) -> Result<bool, EngineError> {
    launch_moe_router_impl(
        model,
        layer,
        m,
        (
            pack_addr,
            pack_addr + BATCH_ROUTED_WTS_OFF as u64,
            pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
        ),
        fused_meta_dm,
        None,
        allow_fused_shared_gu,
    )
}

fn launch_moe_router_impl(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    (pack_addr, wts_addr, keff_addr): (u64, u64, u64),
    fused_meta_dm: Option<u64>,
    m1_hot_pack: Option<(u64, u64)>,
    allow_fused_shared_gu: bool,
) -> Result<bool, EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let (top_k, num_e) = (
        model.config.num_experts_per_tok as i32,
        model.config.num_experts as i32,
    );
    let (has_shared, mlp_dhc_active) = (dl.shared_gu_w.addr != 0, dl.mlp_dhc.active);
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let mlp_post = if mlp_dhc_active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let shared_gu = (allow_fused_shared_gu
        && (1..=4).contains(&m)
        && supports_fused_router_shared_gu(
            has_shared,
            dl.shared_gu_quant,
            hidden,
            sh_inter,
            num_e,
        ))
    .then_some(SharedGuFusedArgs {
        qw: dl.shared_gu_w.addr,
        sc: dl.shared_gu_s.addr,
        out_mid: model.ws.shared_mid.addr,
        sh_inter,
    });
    let d_slot_row = model.d_slot_table.device_addr() + ((layer * (num_e as usize) * 2) as u64);
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    if (2..=4).contains(&m) {
        if let Some(dm) = fused_meta_dm {
            moe_router_512_topk_mb_with_batch_meta(
                &model.catalog,
                list,
                model.ws.norm.addr,
                dl.router_w.addr,
                dl.router_bias.opt_addr(),
                model.ws.router_logits.addr,
                pack_addr,
                wts_addr,
                Some(keff_addr),
                num_e,
                hidden,
                top_k,
                model.config.router_use_sigmoid,
                model.config.norm_topk_prob,
                model.config.route_scale,
                model.moe_top_p,
                model.moe_min_k,
                dl.shared_gate_w.opt_addr(),
                Some(mlp_post),
                has_shared.then_some(model.ws.shared_hc_post.addr),
                !mlp_dhc_active,
                d_slot_row,
                dm,
                shared_gu,
                m as i32,
            )?;
            return Ok(shared_gu.is_some());
        }
    }
    let (hot_slots, hot_wts) = m1_hot_pack.unzip();
    moe_router_512_topk_with_hot_pack(
        &model.catalog,
        list,
        model.ws.norm.addr,
        dl.router_w.addr,
        dl.router_bias.opt_addr(),
        model.ws.router_logits.addr,
        pack_addr,
        wts_addr,
        Some(keff_addr),
        num_e,
        hidden,
        top_k,
        model.config.router_use_sigmoid,
        model.config.norm_topk_prob,
        model.config.route_scale,
        model.moe_top_p,
        model.moe_min_k,
        dl.shared_gate_w.opt_addr(),
        Some(mlp_post),
        has_shared.then_some(model.ws.shared_hc_post.addr),
        m as i32,
        !mlp_dhc_active,
        m1_hot_pack.map(|_| d_slot_row),
        hot_slots,
        hot_wts,
        shared_gu,
    )?;
    Ok(shared_gu.is_some())
}

/// Launches batched (`M = 1..=8`) GPU hot-MoE meta build + grouped gate/up + grouped down (or fused HC-inject down).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors batched grouped MoE hot-expert kernel dispatch state"
)]
pub(crate) fn launch_moe_grouped_hot(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    pack_addr: u64,
    dm: u64,
    meta_ready: bool,
    fuse_hc_inject: bool,
    fuse_shared_dn: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let (hidden, inter) = (
        model.config.hidden_size as i32,
        model.config.moe_intermediate_size as i32,
    );
    let (top_k, num_e) = (
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
    );
    let (wts_addr, keff_addr) = (
        pack_addr + BATCH_ROUTED_WTS_OFF as u64,
        pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
    );
    let d_slot_row = model.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
    let n_grp = (m * top_k) as i32;
    let list = model.runtime.compute()?;
    if !meta_ready {
        list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        MoeKernels::new(&model.catalog).moe_build_batch_hot_meta_dev(
            list,
            pack_addr,
            wts_addr,
            Some(keff_addr),
            d_slot_row,
            dm,
            m as i32,
            top_k as i32,
            None,
            &[],
        )?;
    }
    list.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_grouped(
        &model.catalog,
        list,
        model.gu_quant,
        model.ws.norm.addr,
        dl.hot_gu_qw.addr,
        dl.hot_gu_sc.addr,
        dl.hot_gu_gs.addr,
        dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
        dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
        dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
        dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
        model.ws.moe_mid.addr,
        n_grp,
        inter,
        hidden,
        model.config.swiglu_gate_cap,
        model.config.swiglu_up_cap,
    )?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    if fuse_hc_inject {
        let mlp_dhc_active = dl.mlp_dhc.active;
        let (mlp_post, sh_post, has_shared, has_sh_gate) = mlp_post_addrs(dl, &model.ws);
        let mlp_post_stride = if mlp_dhc_active { 4 } else { 0 };
        let sh_post_stride = if mlp_dhc_active || has_sh_gate { 4 } else { 0 };
        let sh_dn = fuse_shared_dn.then_some((
            model.ws.shared_mid.addr,
            dl.shared_dn.w.addr,
            dl.shared_dn.s.addr,
        ));
        let sh_out = (has_shared && !fuse_shared_dn).then_some(model.ws.shared_out.addr);
        moe_w4a16_down_grouped_accum_hc_inject(
            &model.catalog,
            list,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
            dm + DEV_HOT_META_TOK_CNT_OFF as u64,
            dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
            model.ws.moe_pair_out.addr,
            model.ws.x_hc.addr,
            mlp_post,
            mlp_post_stride,
            sh_out,
            sh_post,
            sh_post_stride,
            sh_dn,
            m as i32,
            top_k as i32,
            n_grp,
            hidden,
            inter,
        )?;
    } else {
        dispatch_moe_dn_grouped(
            &model.catalog,
            list,
            model.dn_quant,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            dl.hot_dn_gs.addr,
            dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
            dm + DEV_HOT_META_TOK_CNT_OFF as u64,
            dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
            model.ws.moe_pair_out.addr,
            model.ws.moe_out.addr,
            m as i32,
            top_k as i32,
            n_grp,
            hidden,
            inter,
            None,
        )?;
    }
    Ok(())
}

/// Parses a host-pinned batch routed pack (`[ids, wts, keff]`), groups cold expert misses into
/// `cold_eids`/`cold_cnts` + `model.moe_scratch`, and invokes `on_row` for per-row route recording.
pub(crate) fn collect_batch_cold_routes<F>(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    pack_bytes: &[u8],
    cold_eids: &mut [usize],
    cold_cnts: &mut [usize],
    mut on_row: F,
) -> Result<(usize, u64, u64), EngineError>
where
    F: FnMut(usize, &[i32], &mut ExpertResidencyTracker) -> Result<(), EngineError>,
{
    let (top_k, num_e) = (
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
    );
    let ids_all: &[i32] = bytemuck::cast_slice(&pack_bytes[..BATCH_ROUTED_WTS_OFF]);
    let wts_all: &[f32] =
        bytemuck::cast_slice(&pack_bytes[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
    let keff_all: &[i32] =
        bytemuck::cast_slice(&pack_bytes[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
    if model.moe_scratch.cold_tok_ids.len() < cold_eids.len() * 8 {
        model
            .moe_scratch
            .cold_tok_ids
            .resize(cold_eids.len() * 8, 0);
        model.moe_scratch.cold_wts.resize(cold_eids.len() * 8, 0.0);
    }
    let mut n_cold = 0usize;
    let mut hot_seen_stack = [0u64; 8];
    let mut hot_seen_heap = if num_e > 512 {
        vec![0u64; num_e.div_ceil(64)]
    } else {
        Vec::new()
    };
    let hot_seen: &mut [u64] = if num_e > 512 {
        &mut hot_seen_heap
    } else {
        &mut hot_seen_stack
    };
    let (mut hot_unique, mut cold_visits) = (0u64, 0u64);
    for (t, &keff_raw) in keff_all.iter().enumerate().take(m) {
        let k_eff = (keff_raw.max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row = t * top_k;
        on_row(t, &ids_all[row..row + k_eff], &mut model.residency)?;
        for j in 0..k_eff {
            let eid = ids_all[row + j];
            if eid >= 0 && (eid as usize) < num_e {
                let eu = eid as usize;
                if model.residency.slot_of(layer as u32, eid as u32)? < 0 {
                    cold_visits += 1;
                    let pos = cold_eids[..n_cold]
                        .iter()
                        .position(|&e| e == eu)
                        .unwrap_or_else(|| {
                            let idx = n_cold;
                            cold_eids[idx] = eu;
                            cold_cnts[idx] = 0;
                            n_cold += 1;
                            idx
                        });
                    let c = cold_cnts[pos];
                    if c < 8 {
                        model.moe_scratch.cold_tok_ids[pos * 8 + c] = t;
                        model.moe_scratch.cold_wts[pos * 8 + c] = wts_all[row + j];
                        cold_cnts[pos] = c + 1;
                    }
                } else {
                    let mask = 1u64 << (eu & 63);
                    if let Some(slot) = hot_seen.get_mut(eu >> 6) {
                        if (*slot & mask) == 0 {
                            *slot |= mask;
                            hot_unique += 1;
                        }
                    }
                }
            }
        }
    }
    Ok((n_cold, hot_unique, cold_visits))
}

/// Evaluates batched cold experts on CPU `SpinPool`, records metrics, and uploads H2D (or zero-fills `moe_out`).
#[expect(
    clippy::too_many_arguments,
    reason = "coordinates cold CPU eval, metric recording, and H2D/zero-fill upload"
)]
pub(crate) fn eval_and_upload_cold_moe_batch(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    cold_eids: &[usize],
    cold_cnts: &[usize],
    record_metrics: bool,
    gpu_wrote_moe_out: bool,
    has_shared: bool,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as usize;
    if !cold_eids.is_empty() {
        let t_cold = std::time::Instant::now();
        let spec = model.cold_moe_spec();
        let source = HostColdLayerSource::new(
            &model.host_layers[layer],
            model.expert_lens,
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        );
        let x_u16: &[u16] = bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..m * hidden * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
        let (ctoks, cwts) = (
            &model.moe_scratch.cold_tok_ids[..],
            &model.moe_scratch.cold_wts[..],
        );
        eval_cold_experts_batch(
            &model.cpu_engine,
            &source,
            spec,
            m,
            cold_eids.len(),
            |i| {
                let cnt = cold_cnts[i].min(8);
                (
                    cold_eids[i],
                    &ctoks[i * 8..i * 8 + cnt],
                    &cwts[i * 8..i * 8 + cnt],
                )
            },
            x_u16,
            y_u16,
        )?;
        if record_metrics {
            model.step_tracker.record_cpu_cold(t_cold.elapsed());
            if gpu_wrote_moe_out {
                model
                    .step_tracker
                    .record_cpu_dominance(model.ev_hot_moe.is_complete()?);
            }
        }
        let list = model.runtime.compute()?;
        let dst = if gpu_wrote_moe_out {
            model.ws.y_cpu
        } else {
            model.ws.moe_out
        };
        dst.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_y_cpu,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
    } else if !gpu_wrote_moe_out && !has_shared {
        let slab = model
            .workspace_arena
            .slab_mut(model.ws.moe_out.alloc.slab_idx)?;
        model.runtime.compute()?.fill_zero_at(
            slab,
            model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off,
            m * hidden * 2,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Injects batched (`M = 1..=8`) MoE + optional shared-expert + optional CPU cold residual into `ws.x_hc`.
pub(crate) fn inject_moe_residual(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    gpu_wrote_moe_out: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let mlp_dhc_active = model.layers[layer].mlp_dhc.active;
    let hidden = model.config.hidden_size as usize;
    let (mlp_post, sh_post, has_shared, has_sh_gate) =
        mlp_post_addrs(&model.layers[layer], &model.ws);
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    let y_add = (gpu_wrote_moe_out && has_cold).then_some(model.ws.y_cpu.addr);
    let moe_active = gpu_wrote_moe_out || has_cold;
    let count = if mlp_dhc_active { 1 } else { m };
    for ti in 0..count {
        let batch_n = if mlp_dhc_active { m as i32 } else { 1 };
        let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * hidden * 2).addr;
        let moe_t = model.ws.moe_out.offset_bytes(ti * hidden * 2).addr;
        let sh_t = has_shared.then_some(model.ws.shared_out.offset_bytes(ti * hidden * 2).addr);
        let sh_p = if mlp_dhc_active {
            sh_post
        } else {
            has_shared.then_some(if has_sh_gate {
                model.ws.shared_hc_post.offset_bytes(ti * 16).addr
            } else {
                mlp_post
            })
        };
        let y_t = y_add.map(|base| base + (ti * hidden * 2) as u64);
        if moe_active && (has_shared || y_t.is_some()) {
            hc_dual_block_inject_with_residual(
                &model.catalog,
                list,
                xhc_t,
                moe_t,
                mlp_post,
                sh_t,
                sh_p,
                xhc_t,
                hidden as i32,
                batch_n,
                y_t,
            )?;
        } else if moe_active {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_t,
                moe_t,
                mlp_post,
                xhc_t,
                hidden as i32,
                batch_n,
                None,
            )?;
        } else if let (Some(so), Some(sp)) = (sh_t, sh_p) {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_t,
                so,
                sp,
                xhc_t,
                hidden as i32,
                batch_n,
                None,
            )?;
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
        // Qwen4-35B-A3B geometry
        assert!(supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2048,
            512,
            256,
        ));
        // Qwen3.8-Flash-Next 180B geometry (`shared_inter = 640`, `H = 2560`, `E = 512`)
        assert!(supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2560,
            640,
            512,
        ));
        // Upper bound and alignment / quant / expert-count rejection guards
        assert!(supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2560,
            1024,
            512,
        ));
        assert!(!supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2560,
            1040,
            512,
        ));
        assert!(!supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2560,
            648,
            512,
        ));
        assert!(!supports_fused_router_shared_gu(
            true,
            WeightQuant::Q8G128,
            2560,
            640,
            512,
        ));
        assert!(!supports_fused_router_shared_gu(
            true,
            WeightQuant::W4A16G128,
            2560,
            640,
            513,
        ));
        assert!(!supports_fused_router_shared_gu(
            false,
            WeightQuant::W4A16G128,
            2560,
            640,
            512,
        ));
    }
}
