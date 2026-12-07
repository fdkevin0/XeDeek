//! Single-token (`M=1`) MoE routing, hot/cold hybrid execution, and EPLB swap helpers.

use crate::policy::SwapDecision;

use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, ExpertQuant, Nvfp4ColdExpertGroup,
};
use crate::flash_next::kernels::{
    hc_block_inject, hc_dual_block_inject_with_residual, moe_router_512_topk_with_hot_pack,
    moe_w4a16_gate_up_swiglu, SharedGuFusedArgs,
};
use crate::flash_next::model_config_types::{
    OP_TAG_HC_INJECT, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN,
    OP_TAG_SHARED_EXPERT,
};
use crate::flash_next::model_types::{LoadedModel, MoeLayerMode};
use crate::flash_next::moe_packs::{RoutedPack, MAX_ROUTED_EXPERTS_CAP};
use crate::lm_head::{dispatch_shared_gu_silu, WeightQuant};
use crate::EngineError;

/// Maximum `shared_inter` eligible for fused router + `shared_gu` stage-1 dispatch (`1024`).
///
/// Both `launch_moe_router_stage1_shared_gu_gate_m1` and `launch_moe_router_stage1_with_shared_gu_impl`
/// assign one independent 16-row workgroup per tile (`sh_inter / 16`) with fixed per-WG SLM (`2-8 KiB`),
/// so `Qwen3.8-Flash-Next` (`sh_inter = 640`) executes cleanly with zero SLM/GRF growth.
pub(crate) const MAX_FUSED_ROUTER_SHARED_INTER: i32 = 1024;

/// Returns `true` when the layer's `shared_expert` gate+up projection can be fused into router stage 1.
#[must_use]
pub(crate) const fn supports_fused_router_shared_gu(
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

pub(super) fn launch_shared_expert(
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
    let inter = model.config.moe_intermediate_size as i32;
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
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let fuse_shared_dn = fuse_hc_inject
        && has_shared
        && sh_inter == inter
        && dl.shared_dn.quant == WeightQuant::W4A16G128;

    let fused_sh_gu = launch_moe_m1_router(model, layer, true)?;
    launch_shared_expert(model, layer, 1, fused_sh_gu, fuse_shared_dn)?;

    if fuse_hc_inject {
        dispatch_moe_m1_gu(model, layer)?;
        dispatch_moe_m1_dn_hc_inject(model, layer, mlp_post, sh_post, has_shared, fuse_shared_dn)?;
        model.step_tracker.record_moe_step(
            !is_prefill,
            false,
            top_k as u64,
            0,
            0,
            model.step_bytes.expert_bytes,
        );
        return Ok(());
    }

    launch_moe_m1_hot_experts(model, layer)?;

    model.step_tracker.record_moe_step(
        !is_prefill,
        false,
        top_k as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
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
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let fuse_shared_dn = fuse_hc_inject
        && has_shared
        && sh_inter == inter
        && model.layers[layer].shared_dn.quant == WeightQuant::W4A16G128;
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
        let x_u16: &[u16] =
            bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..(hidden as usize) * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..(hidden as usize) * 2]);
        let t_cold = std::time::Instant::now();
        if model.gu_quant == ExpertQuant::Nvfp4G16 && model.dn_quant == ExpertQuant::Nvfp4G16 {
            let gu_gs = &model.layer_experts_gu_gs[layer];
            let dn_gs = &model.layer_experts_dn_gs[layer];
            let tok0 = [0usize; 1];
            let mut groups = Vec::with_capacity(cold_eids.len());
            for (idx, &eu) in cold_eids.iter().enumerate() {
                let expert = model.host_layers[layer].view_nvfp4(
                    eu,
                    model.gu_qw_u32,
                    model.gu_sc_bytes,
                    model.dn_qw_u32,
                    model.dn_sc_bytes,
                    gu_gs[2 * eu],
                    gu_gs[2 * eu + 1],
                    dn_gs[eu],
                )?;
                groups.push(Nvfp4ColdExpertGroup {
                    expert,
                    token_indices: &tok0,
                    route_weights: &cold_wts[idx..=idx],
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                1,
                &groups,
                hidden as usize,
                inter as usize,
                model.config.swiglu_gate_cap,
                model.config.swiglu_up_cap,
                y_u16,
            )?;
        } else if let (Some(gf), Some(df)) = (
            expert_quant_cpu_moe_fmt(model.gu_quant),
            expert_quant_cpu_moe_fmt(model.dn_quant),
        ) {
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
