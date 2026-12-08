//! Single-token (`M=1`) MoE routing, hot/cold hybrid execution, and EPLB swap helpers.

use crate::policy::{ExpertResidencyTracker, SwapDecision};
use xedeek_cpu_moe::{CpuExpertBatchGroup, CpuExpertView, CpuMoeEngine, MoeWeightFormat};

use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, ExpertQuant, Nvfp4ColdExpertGroup,
};
use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::kernels::{
    hc_block_inject, hc_dual_block_inject_with_residual, moe_router_512_topk_mb_with_batch_meta,
    moe_router_512_topk_with_hot_pack, moe_w4a16_down_grouped_accum_hc_inject,
    moe_w4a16_gate_up_swiglu, SharedGuFusedArgs,
};
use crate::flash_next::model_config_types::{
    MAX_FLASH_NEXT_BATCH_SIZE, OP_TAG_HC_INJECT, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU,
    OP_TAG_MOE_W4_DN, OP_TAG_SHARED_EXPERT,
};
use crate::flash_next::model_types::{HostLayerColdExperts, LoadedModel, MoeLayerMode};
use crate::flash_next::moe_packs::{
    RoutedPack, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
    MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::lm_head::{
    dispatch_moe_dn_grouped, dispatch_moe_gu_grouped, dispatch_shared_gu_silu, WeightQuant,
};
use crate::EngineError;

pub(crate) const MAX_COLD_GROUPS: usize = MAX_FLASH_NEXT_BATCH_SIZE * MAX_ROUTED_EXPERTS_CAP;

const EMPTY_BATCH_GROUP: CpuExpertBatchGroup<'static> = CpuExpertBatchGroup {
    expert: CpuExpertView {
        gate_up_qw: &[],
        gate_up_sc: &[],
        down_qw: &[],
        down_sc: &[],
    },
    num_tokens: 0,
    token_indices: [0; 8],
    route_weights: [0.0; 8],
};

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
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let num_e = model.config.num_experts as i32;
    let has_shared = dl.shared_gu_w.addr != 0;
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };

    let shared_gu =
        supports_fused_router_shared_gu(has_shared, dl.shared_gu_quant, hidden, sh_inter, num_e)
            .then_some(SharedGuFusedArgs {
                qw: dl.shared_gu_w.addr,
                sc: dl.shared_gu_s.addr,
                out_mid: model.ws.shared_mid.addr,
                sh_inter,
            });

    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    let d_slot_row = has_hot_slots
        .then_some(model.d_slot_table.device_addr() + ((layer * (num_e as usize) * 2) as u64));
    let hot_slots_opt = d_slot_row.map(|_| model.ws.hot_pack.addr);
    let hot_wts_opt = d_slot_row.map(|_| {
        model
            .ws
            .hot_pack
            .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
            .addr
    });
    moe_router_512_topk_with_hot_pack(
        &model.catalog,
        list,
        model.ws.norm.addr,
        dl.router_w.addr,
        dl.router_bias.opt_addr(),
        model.ws.router_logits.addr,
        model.ws.routed_pack.addr,
        model
            .ws
            .routed_pack
            .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
            .addr,
        Some(
            model
                .ws
                .routed_pack
                .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 8)
                .addr,
        ),
        num_e,
        hidden,
        top_k,
        model.config.router_use_sigmoid,
        model.config.norm_topk_prob,
        model.config.route_scale,
        1.0,
        top_k,
        dl.shared_gate_w.opt_addr(),
        Some(mlp_post),
        has_shared.then_some(model.ws.shared_hc_post.addr),
        1,
        !dl.mlp_dhc.active,
        d_slot_row,
        hot_slots_opt,
        hot_wts_opt,
        shared_gu,
    )?;
    Ok(shared_gu.is_some())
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
    let hidden = model.config.hidden_size as i32;
    let inter = model.config.moe_intermediate_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W3_GU);
    match model.gu_quant {
        ExpertQuant::W3A16G64 => xedeek_l0::MoeKernels::new(&model.catalog)
            .moe_w3a16_gate_up_swiglu(
                list,
                model.ws.norm.addr,
                dl.hot_gu_qw.addr,
                dl.hot_gu_sc.addr,
                model.ws.hot_pack.addr,
                model.ws.moe_mid.addr,
                top_k,
                inter,
                hidden,
                model.config.swiglu_gate_cap,
                model.config.swiglu_up_cap,
                0,
                None,
                &[],
            )?,
        ExpertQuant::W4A16G128 => moe_w4a16_gate_up_swiglu(
            &model.catalog,
            list,
            model.ws.norm.addr,
            dl.hot_gu_qw.addr,
            dl.hot_gu_sc.addr,
            model.ws.hot_pack.addr,
            model.ws.moe_mid.addr,
            top_k,
            inter,
            hidden,
            model.config.swiglu_gate_cap,
            model.config.swiglu_up_cap,
            0,
        )?,
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(&model.catalog)
            .moe_nvfp4_gate_up_swiglu(
                list,
                model.ws.norm.addr,
                dl.hot_gu_qw.addr,
                dl.hot_gu_sc.addr,
                dl.hot_gu_gs.addr,
                model.ws.hot_pack.addr,
                model.ws.moe_mid.addr,
                top_k,
                inter,
                hidden,
                model.config.swiglu_gate_cap,
                model.config.swiglu_up_cap,
                0,
                None,
                &[],
            )?,
    }
    Ok(())
}

fn dispatch_moe_m1_dn(model: &mut LoadedModel, layer: usize) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let inter = model.config.moe_intermediate_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let hp_wts = model
        .ws
        .hot_pack
        .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
        .addr;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_W4_DN);
    match model.dn_quant {
        ExpertQuant::W3A16G64 => crate::flash_next::kernels::moe_w3a16_down_accum(
            &model.catalog,
            list,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            model.ws.hot_pack.addr,
            hp_wts,
            model.ws.moe_out.addr,
            top_k,
            hidden,
            inter,
            None,
            0,
        )?,
        ExpertQuant::W4A16G128 => xedeek_l0::MoeKernels::new(&model.catalog).moe_w4a16_down_accum(
            list,
            model.ws.moe_mid.addr,
            dl.hot_dn_qw.addr,
            dl.hot_dn_sc.addr,
            model.ws.hot_pack.addr,
            hp_wts,
            model.ws.moe_out.addr,
            top_k,
            hidden,
            inter,
            None,
            0,
            None,
            &[],
        )?,
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(&model.catalog)
            .moe_nvfp4_down_accum(
                list,
                model.ws.moe_mid.addr,
                dl.hot_dn_qw.addr,
                dl.hot_dn_sc.addr,
                dl.hot_dn_gs.addr,
                model.ws.hot_pack.addr,
                hp_wts,
                model.ws.moe_out.addr,
                top_k,
                hidden,
                inter,
                None,
                0,
                None,
                &[],
            )?,
    }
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
        model.ws.moe_mid.addr,
        dl.hot_dn_qw.addr,
        dl.hot_dn_sc.addr,
        model.ws.hot_pack.addr,
        hp_wts,
        model.ws.x_hc.addr,
        mlp_post,
        sh_out,
        sh_post,
        sh_dn,
        top_k,
        hidden,
        inter,
        0,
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
    let lcap = model.layer_hot_caps[layer] as usize;
    match MoeLayerMode::for_layer(lcap, model.config.num_experts as usize) {
        MoeLayerMode::ResidentGpu => run_moe_m1_resident(model, layer, is_prefill),
        MoeLayerMode::HybridOffload => {
            run_moe_m1_hybrid(model, layer, allow_eplb, is_prefill, promo_ev_pending)
        }
    }
}

fn run_moe_m1_resident(
    model: &mut LoadedModel,
    layer: usize,
    is_prefill: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let has_shared = dl.shared_gu_w.addr != 0;
    let has_sh_gate = dl.shared_gate_w.addr != 0;
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let sh_post = has_shared.then_some(if has_sh_gate {
        model.ws.shared_hc_post.addr
    } else {
        mlp_post
    });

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
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    hc_dual_block_inject_with_residual(
        &model.catalog,
        list,
        model.ws.x_hc.addr,
        model.ws.moe_out.addr,
        mlp_post,
        has_shared.then_some(model.ws.shared_out.addr),
        sh_post,
        model.ws.x_hc.addr,
        hidden,
        1,
        None,
    )?;
    Ok(())
}

fn run_moe_m1_hybrid(
    model: &mut LoadedModel,
    layer: usize,
    allow_eplb: bool,
    is_prefill: bool,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let inter = model.config.moe_intermediate_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let num_e = model.config.num_experts as i32;
    let lcap = model.layer_hot_caps[layer];
    let has_shared = dl.shared_gu_w.addr != 0;
    let has_sh_gate = dl.shared_gate_w.addr != 0;
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };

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

    let sh_post = has_shared.then_some(if has_sh_gate {
        model.ws.shared_hc_post.addr
    } else {
        mlp_post
    });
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
    if is_prefill {
        model
            .residency
            .record_prefill_token(layer as u32, &rp.ids[..k_eff], top_k as u32)?;
    } else {
        model
            .residency
            .record_decode_round(layer as u32, &rp.ids[..k_eff], 1, top_k as usize)?;
    }
    for (&eid, &wt) in rp.ids[..k_eff].iter().zip(rp.wts[..k_eff].iter()) {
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
        false,
        hot_cnt,
        cold_eids.len() as u64,
        cold_eids.len() as u64,
        model.step_bytes.expert_bytes,
    );
    if has_cold {
        let t_cold = std::time::Instant::now();
        if model.gu_quant == ExpertQuant::Nvfp4G16 && model.dn_quant == ExpertQuant::Nvfp4G16 {
            let tok0 = [0usize; 1];
            eval_cold_nvfp4(model, layer, 1, &cold_eids, &tok0, &cold_wts, None)?;
        } else if let (Some(gf), Some(df)) = (
            expert_quant_cpu_moe_fmt(model.gu_quant),
            expert_quant_cpu_moe_fmt(model.dn_quant),
        ) {
            let x_u16: &[u16] =
                bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..(hidden as usize) * 2]);
            let y_u16: &mut [u16] = bytemuck::cast_slice_mut(
                &mut model.h_y_cpu.as_bytes_mut()[..(hidden as usize) * 2],
            );
            let mut cold_views = Vec::with_capacity(cold_eids.len());
            for &eu in &cold_eids {
                cold_views.push(model.host_layers[layer].view(
                    eu,
                    model.gu_qw_u32,
                    model.gu_sc_bytes / 2,
                    model.dn_qw_u32,
                    model.dn_sc_bytes / 2,
                )?);
            }
            model.cpu_engine.eval_cold_experts_f16(
                gf,
                df,
                x_u16,
                &cold_views,
                &cold_wts,
                hidden as usize,
                inter as usize,
                y_u16,
            )?;
        } else {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
                model.gu_quant, model.dn_quant
            )));
        }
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
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_HC_INJECT);
        hc_dual_block_inject_with_residual(
            &model.catalog,
            list,
            model.ws.x_hc.addr,
            model.ws.moe_out.addr,
            mlp_post,
            has_shared.then_some(model.ws.shared_out.addr),
            sh_post,
            model.ws.x_hc.addr,
            hidden,
            1,
            has_cold.then_some(model.ws.y_cpu.addr),
        )?;
    }

    if allow_eplb && !is_prefill && model.enable_eplb {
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
    if decisions.is_empty() {
        return Ok(());
    }
    let (gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b) = (
        model.gu_qw_u32 * 4,
        model.gu_sc_bytes,
        model.dn_qw_u32 * 4,
        model.dn_sc_bytes,
    );
    let (expert_bytes, num_e) = (
        gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b,
        model.config.num_experts as usize,
    );
    let row_bytes_len = num_e * 2;
    for dec in decisions {
        if *promo_ev_pending {
            model.ev_promo.wait()?;
            *promo_ev_pending = false;
        }
        let promote_eid = dec.promote_expert as usize;
        let [gu_qw_raw, gu_sc_raw, dn_qw_raw, dn_sc_raw] = model.host_layers[layer]
            .view_raw_bytes(promote_eid, gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b)?;
        let stage = model.h_promo_stage.as_bytes_mut();
        stage[..gu_qw_b].copy_from_slice(gu_qw_raw);
        stage[gu_qw_b..gu_qw_b + gu_sc_b].copy_from_slice(gu_sc_raw);
        stage[gu_qw_b + gu_sc_b..gu_qw_b + gu_sc_b + dn_qw_b].copy_from_slice(dn_qw_raw);
        stage[gu_qw_b + gu_sc_b + dn_qw_b..expert_bytes].copy_from_slice(dn_sc_raw);
        let mut stage_used = expert_bytes;
        let gu_gs_off = if model.layers[layer].hot_gu_gs.addr != 0 {
            let off = stage_used;
            let g = &model.layer_experts_gu_gs[layer];
            stage[off..off + 4].copy_from_slice(&g[2 * promote_eid].to_le_bytes());
            stage[off + 4..off + 8].copy_from_slice(&g[2 * promote_eid + 1].to_le_bytes());
            stage_used += 8;
            Some(off)
        } else {
            None
        };
        let dn_gs_off = if model.layers[layer].hot_dn_gs.addr != 0 {
            let off = stage_used;
            let d = &model.layer_experts_dn_gs[layer];
            stage[off..off + 4].copy_from_slice(&d[promote_eid].to_le_bytes());
            stage_used += 4;
            Some(off)
        } else {
            None
        };

        let slot = dec.vram_slot as usize;
        let dl = &model.layers[layer];
        let list = model.runtime.compute()?;
        dl.hot_gu_qw.offset_bytes(slot * gu_qw_b).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            0,
            gu_qw_b,
            None,
            &[],
        )?;
        dl.hot_gu_sc.offset_bytes(slot * gu_sc_b).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            gu_qw_b,
            gu_sc_b,
            None,
            &[],
        )?;
        dl.hot_dn_qw.offset_bytes(slot * dn_qw_b).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            gu_qw_b + gu_sc_b,
            dn_qw_b,
            None,
            &[],
        )?;
        dl.hot_dn_sc.offset_bytes(slot * dn_sc_b).copy_h2d(
            &mut model.weight_arena,
            list,
            &model.h_promo_stage,
            gu_qw_b + gu_sc_b + dn_qw_b,
            dn_sc_b,
            None,
            &[],
        )?;
        if let Some(off) = gu_gs_off {
            dl.hot_gu_gs.offset_bytes(slot * 8).copy_h2d(
                &mut model.weight_arena,
                list,
                &model.h_promo_stage,
                off,
                8,
                None,
                &[],
            )?;
        }
        if let Some(off) = dn_gs_off {
            dl.hot_dn_gs.offset_bytes(slot * 4).copy_h2d(
                &mut model.weight_arena,
                list,
                &model.h_promo_stage,
                off,
                4,
                None,
                &[],
            )?;
        }

        model.residency.begin_swap(&dec)?;
        model.residency.finish_swap(&dec)?;
        let row_base = layer * num_e;
        model.h_slot_table[row_base + (dec.evict_expert as usize)] = -1;
        model.h_slot_table[row_base + (dec.promote_expert as usize)] = dec.vram_slot;
        let row_off = if model.h_promo_stage.len() >= stage_used + row_bytes_len {
            stage_used
        } else {
            list.synchronize()?;
            0
        };
        let row_bytes: &[u8] =
            bytemuck::cast_slice(&model.h_slot_table[row_base..row_base + num_e]);
        model.h_promo_stage.as_bytes_mut()[row_off..row_off + row_bytes_len]
            .copy_from_slice(row_bytes);
        model.ev_promo.reset()?;
        list.copy_h2d_at(
            &mut model.d_slot_table,
            row_base * 2,
            &model.h_promo_stage,
            row_off,
            row_bytes_len,
            Some(&model.ev_promo),
            &[],
        )?;
        *promo_ev_pending = true;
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
    let (wts_addr, keff_addr) = (
        pack_addr + BATCH_ROUTED_WTS_OFF as u64,
        pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
    );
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
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    if (2..=4).contains(&m) {
        if let Some(dm) = fused_meta_dm {
            let d_slot_row =
                model.d_slot_table.device_addr() + ((layer * (num_e as usize) * 2) as u64);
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
                1.0,
                top_k,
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
        1.0,
        top_k,
        dl.shared_gate_w.opt_addr(),
        Some(mlp_post),
        has_shared.then_some(model.ws.shared_hc_post.addr),
        m as i32,
        !mlp_dhc_active,
        None,
        None,
        None,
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
        moe_build_batch_hot_meta_dev(
            &model.catalog,
            list,
            pack_addr,
            wts_addr,
            Some(keff_addr),
            d_slot_row,
            dm,
            m as i32,
            top_k as i32,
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
        let (has_shared, has_sh_gate, mlp_dhc_active) = (
            dl.shared_gu_w.addr != 0,
            dl.shared_gate_w.addr != 0,
            dl.mlp_dhc.active,
        );
        let mlp_post = if mlp_dhc_active {
            model.ws.hc_post.addr
        } else {
            dl.mlp_hc_post.addr
        };
        let mlp_post_stride = if mlp_dhc_active { 4 } else { 0 };
        let sh_post = has_shared.then_some(if has_sh_gate {
            model.ws.shared_hc_post.addr
        } else {
            mlp_post
        });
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
        let inter = model.config.moe_intermediate_size as usize;
        let t_cold = std::time::Instant::now();
        {
            if model.gu_quant == ExpertQuant::Nvfp4G16 && model.dn_quant == ExpertQuant::Nvfp4G16 {
                let LoadedModel {
                    config,
                    host_layers,
                    layer_experts_gu_gs,
                    layer_experts_dn_gs,
                    h_x_norm,
                    h_y_cpu,
                    moe_scratch,
                    gu_qw_u32,
                    gu_sc_bytes,
                    dn_qw_u32,
                    dn_sc_bytes,
                    ..
                } = model;
                eval_cold_nvfp4_raw(
                    config,
                    &host_layers[layer],
                    &layer_experts_gu_gs[layer],
                    &layer_experts_dn_gs[layer],
                    (*gu_qw_u32, *gu_sc_bytes, *dn_qw_u32, *dn_sc_bytes),
                    h_x_norm.as_bytes(),
                    h_y_cpu.as_bytes_mut(),
                    m,
                    cold_eids,
                    &moe_scratch.cold_tok_ids,
                    &moe_scratch.cold_wts,
                    Some(cold_cnts),
                )?;
            } else if let (Some(gu_fmt), Some(dn_fmt)) = (
                expert_quant_cpu_moe_fmt(model.gu_quant),
                expert_quant_cpu_moe_fmt(model.dn_quant),
            ) {
                let x_u16: &[u16] =
                    bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..m * hidden * 2]);
                let y_u16: &mut [u16] =
                    bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
                let ctx = ColdEvalCtx {
                    hl: &model.host_layers[layer],
                    eng: &model.cpu_engine,
                    gu_fmt,
                    dn_fmt,
                    lens: (
                        model.gu_qw_u32,
                        model.gu_sc_bytes / 2,
                        model.dn_qw_u32,
                        model.dn_sc_bytes / 2,
                    ),
                    ctoks: &model.moe_scratch.cold_tok_ids,
                    cwts: &model.moe_scratch.cold_wts,
                    m,
                    hidden,
                    inter,
                };
                if cold_eids.len() <= 24 {
                    eval_cold_cap::<24>(&ctx, cold_eids, cold_cnts, x_u16, y_u16)?;
                } else if cold_eids.len() <= 64 {
                    eval_cold_cap::<64>(&ctx, cold_eids, cold_cnts, x_u16, y_u16)?;
                } else {
                    eval_cold_cap::<MAX_COLD_GROUPS>(&ctx, cold_eids, cold_cnts, x_u16, y_u16)?;
                }
            } else {
                return Err(EngineError::Runtime(format!(
                    "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
                    model.gu_quant, model.dn_quant
                )));
            }
        }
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

fn eval_cold_nvfp4(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    cold_eids: &[usize],
    tok_ids: &[usize],
    wts: &[f32],
    cold_cnts: Option<&[usize]>,
) -> Result<(), EngineError> {
    eval_cold_nvfp4_raw(
        &model.config,
        &model.host_layers[layer],
        &model.layer_experts_gu_gs[layer],
        &model.layer_experts_dn_gs[layer],
        (
            model.gu_qw_u32,
            model.gu_sc_bytes,
            model.dn_qw_u32,
            model.dn_sc_bytes,
        ),
        model.h_x_norm.as_bytes(),
        model.h_y_cpu.as_bytes_mut(),
        m,
        cold_eids,
        tok_ids,
        wts,
        cold_cnts,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "disjoint LoadedModel field borrows for shared M=1 and batched NVFP4 cold eval"
)]
fn eval_cold_nvfp4_raw(
    config: &xedeek_core::ModelConfig,
    host_layer: &HostLayerColdExperts,
    gu_gs: &[f32],
    dn_gs: &[f32],
    lens: (usize, usize, usize, usize),
    h_x_norm: &[u8],
    h_y_cpu: &mut [u8],
    m: usize,
    cold_eids: &[usize],
    tok_ids: &[usize],
    wts: &[f32],
    cold_cnts: Option<&[usize]>,
) -> Result<(), EngineError> {
    let hidden = config.hidden_size as usize;
    let x_u16: &[u16] = bytemuck::cast_slice(&h_x_norm[..m * hidden * 2]);
    let y_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut h_y_cpu[..m * hidden * 2]);
    let mut groups = Vec::with_capacity(cold_eids.len());
    for (i, &eu) in cold_eids.iter().enumerate() {
        let (token_indices, route_weights) = match cold_cnts {
            Some(cnts) => {
                let cnt = cnts[i].min(8);
                (&tok_ids[i * 8..i * 8 + cnt], &wts[i * 8..i * 8 + cnt])
            }
            None => (tok_ids, &wts[i..=i]),
        };
        let expert = host_layer.view_nvfp4(
            eu,
            lens.0,
            lens.1,
            lens.2,
            lens.3,
            gu_gs[2 * eu],
            gu_gs[2 * eu + 1],
            dn_gs[eu],
        )?;
        groups.push(Nvfp4ColdExpertGroup {
            expert,
            token_indices,
            route_weights,
        });
    }
    eval_cold_nvfp4_experts_f16(
        x_u16,
        m,
        &groups,
        hidden,
        config.moe_intermediate_size as usize,
        config.swiglu_gate_cap,
        config.swiglu_up_cap,
        y_u16,
    )
}

struct ColdEvalCtx<'a> {
    hl: &'a HostLayerColdExperts,
    eng: &'a CpuMoeEngine,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    lens: (usize, usize, usize, usize),
    ctoks: &'a [usize],
    cwts: &'a [f32],
    m: usize,
    hidden: usize,
    inter: usize,
}

fn eval_cold_cap<const CAP: usize>(
    ctx: &ColdEvalCtx<'_>,
    cold_eids: &[usize],
    cold_cnts: &[usize],
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    let n_cpu = cold_eids.len();
    let mut groups = [EMPTY_BATCH_GROUP; CAP];
    for i in 0..n_cpu {
        let cnt = cold_cnts[i].min(8);
        let (mut token_indices, mut route_weights) = ([0usize; 8], [0.0f32; 8]);
        token_indices[..cnt].copy_from_slice(&ctx.ctoks[i * 8..i * 8 + cnt]);
        route_weights[..cnt].copy_from_slice(&ctx.cwts[i * 8..i * 8 + cnt]);
        groups[i] = CpuExpertBatchGroup {
            expert: ctx
                .hl
                .view(cold_eids[i], ctx.lens.0, ctx.lens.1, ctx.lens.2, ctx.lens.3)?,
            num_tokens: cnt,
            token_indices,
            route_weights,
        };
    }
    ctx.eng.eval_cold_experts_batch_f16(
        ctx.gu_fmt,
        ctx.dn_fmt,
        x_u16,
        ctx.m,
        &groups[..n_cpu],
        ctx.hidden,
        ctx.inter,
        y_u16,
    )?;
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
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as usize;
    let (has_shared, has_sh_gate, mlp_dhc_active) = (
        dl.shared_gu_w.addr != 0,
        dl.shared_gate_w.addr != 0,
        dl.mlp_dhc.active,
    );
    let mlp_post = if mlp_dhc_active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    let y_add = (gpu_wrote_moe_out && has_cold).then_some(model.ws.y_cpu.addr);
    let moe_active = gpu_wrote_moe_out || has_cold;
    let sh_post = has_shared.then_some(if has_sh_gate {
        model.ws.shared_hc_post.addr
    } else {
        mlp_post
    });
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
    use crate::lm_head::WeightQuant;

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
