//! MoE execution paths for `HybridMoeTarget`:
//! - `M=1` 100% GPU-hot zero-sync fast path vs heterogeneous GPU-hot || CPU `SpinPool` + async BCS EPLB
//! - `M=2..8` verify batch (`moe_build_batch_hot_meta_dev` + `eval_cold_experts_batch_f16`)

use xedeek_cpu_moe::{CpuExpertBatchGroup, CpuExpertView};
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;

use crate::causal_target::{eval_cold_nvfp4_experts_f16, ExpertQuant, Nvfp4ColdExpertGroup};
use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::verify::verify_ws::{
    DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF,
    DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF,
    DEV_HOT_META_TOK_PAIRS_OFF,
};
use crate::hybrid_moe::loader::HybridMoeState;
use crate::hybrid_moe::moe_prefill_eplb::schedule_async_bcs_promotion;
use crate::hybrid_moe::types::HybridMoeLayerWeights;
use crate::kernels::{
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk, moe_w3a16_down_accum,
    moe_w4a16_gate_up_swiglu,
};
use crate::EngineError;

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

/// Dispatches `M=1` MoE for `layer`: zero-sync pure GPU when `hot_cap == num_experts`,
/// or overlapped GPU-hot || Zen 4 `SpinPool` cold path + async BCS EPLB when `hot_cap < num_experts`.
pub(crate) fn run_moe_m1(
    target: &mut HybridMoeState,
    layer: usize,
    allow_eplb: bool,
    defer_residency: bool,
) -> Result<(), EngineError> {
    let lw = target.layers[layer];
    let (hidden, inter) = (
        target.cfg.hidden_size as usize,
        target.cfg.moe_intermediate_size as usize,
    );
    let (num_e, top_k) = (
        target.cfg.num_experts as usize,
        target.cfg.num_experts_per_tok as usize,
    );
    let d_x = target.ws.d_norm.addr;
    let d_res = target.ws.d_residual.addr;

    let list = target.runtime.compute()?;
    moe_router_512_topk(
        &target.catalog,
        list,
        d_x,
        lw.router_w.addr,
        lw.router_bias.opt_addr(),
        target.ws.d_router_logits.addr,
        target.ws.d_router_ids.addr,
        target.ws.d_router_wts.addr,
        Some(target.ws.d_router_keff.addr),
        num_e as i32,
        hidden as i32,
        top_k as i32,
        target.cfg.router_use_sigmoid,
        target.cfg.norm_topk_prob,
        target.cfg.route_scale,
        target.moe_top_p,
        target.moe_min_k,
        None,
        None,
        None,
        1,
        false,
    )?;
    target.total_layer_tokens += 1;

    // Fast path: 100% GPU-hot (zero host sync per layer).
    if target.hot_cap == num_e {
        launch_m1_hot_experts(
            target,
            &lw,
            d_x,
            d_res,
            target.ws.d_router_ids.addr,
            target.ws.d_router_wts.addr,
            top_k as i32,
        )?;
        return Ok(());
    }

    let list = target.runtime.compute()?;
    target.ws.ev_route.reset()?;
    target.ws.d_norm.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_x_norm,
        0,
        hidden * 2,
        None,
        &[],
    )?;
    target.ws.d_router_ids.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_ids,
        0,
        top_k * 4,
        None,
        &[],
    )?;
    target.ws.d_router_wts.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_wts,
        0,
        top_k * 4,
        None,
        &[],
    )?;
    target.ws.d_router_keff.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_keff,
        0,
        4,
        Some(&target.ws.ev_route),
        &[],
    )?;

    if target.hot_cap > 0 {
        target.ws.ev_hot_moe.reset()?;
        let d_slot_row = target.ws.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
        xedeek_l0::MoeKernels::new(&target.catalog).moe_build_hot_pack_dev(
            list,
            target.ws.d_router_ids.addr,
            target.ws.d_router_wts.addr,
            Some(target.ws.d_router_keff.addr),
            d_slot_row,
            target.ws.d_hot_slots.addr,
            target.ws.d_hot_wts.addr,
            Some(target.ws.d_hot_cnt.addr),
            top_k as i32,
            None,
            &[],
        )?;
        launch_m1_hot_experts(
            target,
            &lw,
            d_x,
            d_res,
            target.ws.d_hot_slots.addr,
            target.ws.d_hot_wts.addr,
            top_k as i32,
        )?;
        target
            .runtime
            .compute()?
            .barrier(Some(&target.ws.ev_hot_moe), &[])?;
    }

    target
        .ws
        .ev_route
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
    let ids: &[i32] = bytemuck::cast_slice(&target.ws.h_router_ids.as_bytes()[..top_k * 4]);
    let wts: &[f32] = bytemuck::cast_slice(&target.ws.h_router_wts.as_bytes()[..top_k * 4]);
    let raw_keff = i32::from_le_bytes(
        target.ws.h_router_keff.as_bytes()[..4]
            .try_into()
            .unwrap_or([0; 4]),
    );
    let k_eff = (raw_keff.max(0) as usize)
        .min(top_k)
        .min(MAX_ROUTED_EXPERTS_CAP);

    if defer_residency {
        let entry = &mut target.last_verify_routes[layer * MAX_VERIFY_M];
        entry.k_eff = k_eff as u8;
        entry.ids[..k_eff].copy_from_slice(&ids[..k_eff]);
    } else {
        target
            .residency
            .record_decode_round(layer as u32, &ids[..k_eff], 1, top_k)?;
    }

    let mut cold_eids = Vec::with_capacity(k_eff);
    let mut cold_wts = Vec::with_capacity(k_eff);
    for (&eid, &wt) in ids[..k_eff].iter().zip(&wts[..k_eff]) {
        if eid >= 0
            && (eid as usize) < num_e
            && target.residency.slot_of(layer as u32, eid as u32)? < 0
        {
            cold_eids.push(eid as usize);
            cold_wts.push(wt);
        }
    }

    if !cold_eids.is_empty() {
        let x_u16: &[u16] = bytemuck::cast_slice(&target.ws.h_x_norm.as_bytes()[..hidden * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut target.ws.h_y_cpu.as_bytes_mut()[..hidden * 2]);
        if let (Some(gu_fmt), Some(dn_fmt)) = (
            crate::causal_target::expert_quant_cpu_moe_fmt(target.gu_quant),
            crate::causal_target::expert_quant_cpu_moe_fmt(target.dn_quant),
        ) {
            let mut cold_views = Vec::with_capacity(cold_eids.len());
            for &eid in &cold_eids {
                cold_views.push(target.expert_store.view(layer, eid)?);
            }
            target.cpu_engine.eval_cold_experts_f16(
                gu_fmt,
                dn_fmt,
                x_u16,
                &cold_views,
                &cold_wts,
                hidden,
                inter,
                y_u16,
            )?;
        } else if target.gu_quant == ExpertQuant::Nvfp4G16
            && target.dn_quant == ExpertQuant::Nvfp4G16
        {
            let tok0 = [0usize];
            let mut nv_groups = Vec::with_capacity(cold_eids.len());
            for (i, &eid) in cold_eids.iter().enumerate() {
                nv_groups.push(Nvfp4ColdExpertGroup {
                    expert: target.expert_store.view_nvfp4(layer, eid)?,
                    token_indices: &tok0,
                    route_weights: &cold_wts[i..=i],
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                1,
                &nv_groups,
                hidden,
                inter,
                target.cfg.swiglu_gate_cap,
                target.cfg.swiglu_up_cap,
                y_u16,
            )?;
        } else {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed cold-expert CPU fallback gu={:?} dn={:?}",
                target.gu_quant, target.dn_quant
            )));
        }
        let list = target.runtime.compute()?;
        target.ws.d_y_cpu.copy_h2d(
            &mut target.ws.arena,
            list,
            &target.ws.h_y_cpu,
            0,
            hidden * 2,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&target.catalog).residual_add_f16(
            list,
            d_res,
            target.ws.d_y_cpu.addr,
            d_res,
            1,
            hidden as i32,
            None,
            &[],
        )?;
    }

    if allow_eplb && !defer_residency && target.enable_eplb && target.hot_cap > 0 {
        schedule_async_bcs_promotion(target, layer, true)?;
    }
    Ok(())
}

/// Dispatches `M=2..8` grouped MoE verify/batch for `layer`.
pub(crate) fn run_moe_verify_batch(
    target: &mut HybridMoeState,
    layer: usize,
    m: usize,
    defer_residency: bool,
) -> Result<(), EngineError> {
    let lw = target.layers[layer];
    let (hidden, inter) = (
        target.cfg.hidden_size as usize,
        target.cfg.moe_intermediate_size as usize,
    );
    let (num_e, top_k) = (
        target.cfg.num_experts as usize,
        target.cfg.num_experts_per_tok as usize,
    );
    let d_x = target.ws.d_norm.addr;
    let d_res = target.ws.d_residual.addr;

    let list = target.runtime.compute()?;
    moe_router_512_topk(
        &target.catalog,
        list,
        d_x,
        lw.router_w.addr,
        lw.router_bias.opt_addr(),
        target.ws.d_router_logits.addr,
        target.ws.d_router_ids.addr,
        target.ws.d_router_wts.addr,
        Some(target.ws.d_router_keff.addr),
        num_e as i32,
        hidden as i32,
        top_k as i32,
        target.cfg.router_use_sigmoid,
        target.cfg.norm_topk_prob,
        target.cfg.route_scale,
        target.moe_top_p,
        target.moe_min_k,
        None,
        None,
        None,
        m as i32,
        false,
    )?;
    target.total_layer_tokens += m as u64;

    // Fast path: 100% GPU-hot (zero host sync per layer).
    if target.hot_cap == num_e {
        launch_batch_hot_experts(target, &lw, layer, m, d_x, d_res)?;
        return Ok(());
    }

    let list = target.runtime.compute()?;
    target.ws.ev_route.reset()?;
    target.ws.d_norm.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_x_norm,
        0,
        m * hidden * 2,
        None,
        &[],
    )?;
    target.ws.d_router_ids.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_ids,
        0,
        m * top_k * 4,
        None,
        &[],
    )?;
    target.ws.d_router_wts.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_wts,
        0,
        m * top_k * 4,
        None,
        &[],
    )?;
    target.ws.d_router_keff.copy_d2h(
        &target.ws.arena,
        list,
        &mut target.ws.h_router_keff,
        0,
        m * 4,
        Some(&target.ws.ev_route),
        &[],
    )?;

    if target.hot_cap > 0 {
        launch_batch_hot_experts(target, &lw, layer, m, d_x, d_res)?;
    }

    target
        .ws
        .ev_route
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
    let ids_all: &[i32] = bytemuck::cast_slice(&target.ws.h_router_ids.as_bytes()[..m * top_k * 4]);
    let wts_all: &[f32] = bytemuck::cast_slice(&target.ws.h_router_wts.as_bytes()[..m * top_k * 4]);
    let keff_all: &[i32] = bytemuck::cast_slice(&target.ws.h_router_keff.as_bytes()[..m * 4]);

    let mut cold_eids = [0usize; 64];
    let mut cold_toks = [[0usize; 8]; 64];
    let mut cold_wts = [[0.0f32; 8]; 64];
    let mut cold_cnt = [0usize; 64];
    let mut n_cold = 0usize;

    for t in 0..m {
        let k_eff = (keff_all[t].max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row = t * top_k;
        if defer_residency {
            let entry = &mut target.last_verify_routes[layer * MAX_VERIFY_M + t];
            entry.k_eff = k_eff as u8;
            entry.ids[..k_eff].copy_from_slice(&ids_all[row..row + k_eff]);
        } else {
            target.residency.record_prefill_token(
                layer as u32,
                &ids_all[row..row + k_eff],
                top_k as u32,
            )?;
        }
        for j in 0..k_eff {
            let eid = ids_all[row + j];
            if eid < 0 || (eid as usize) >= num_e {
                continue;
            }
            let eu = eid as usize;
            if target.residency.slot_of(layer as u32, eid as u32)? < 0 {
                let pos = cold_eids[..n_cold]
                    .iter()
                    .position(|&e| e == eu)
                    .unwrap_or_else(|| {
                        let idx = n_cold;
                        cold_eids[idx] = eu;
                        cold_cnt[idx] = 0;
                        n_cold += 1;
                        idx
                    });
                let c = cold_cnt[pos];
                cold_toks[pos][c] = t;
                cold_wts[pos][c] = wts_all[row + j];
                cold_cnt[pos] = c + 1;
            }
        }
    }

    if n_cold > 0 {
        let x_u16: &[u16] = bytemuck::cast_slice(&target.ws.h_x_norm.as_bytes()[..m * hidden * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut target.ws.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
        if let (Some(gu_fmt), Some(dn_fmt)) = (
            crate::causal_target::expert_quant_cpu_moe_fmt(target.gu_quant),
            crate::causal_target::expert_quant_cpu_moe_fmt(target.dn_quant),
        ) {
            let mut groups = [EMPTY_BATCH_GROUP; 64];
            for i in 0..n_cold {
                groups[i] = CpuExpertBatchGroup {
                    expert: target.expert_store.view(layer, cold_eids[i])?,
                    num_tokens: cold_cnt[i],
                    token_indices: cold_toks[i],
                    route_weights: cold_wts[i],
                };
            }
            target.cpu_engine.eval_cold_experts_batch_f16(
                gu_fmt,
                dn_fmt,
                x_u16,
                m,
                &groups[..n_cold],
                hidden,
                inter,
                y_u16,
            )?;
        } else if target.gu_quant == ExpertQuant::Nvfp4G16
            && target.dn_quant == ExpertQuant::Nvfp4G16
        {
            let mut nv_groups = Vec::with_capacity(n_cold);
            for i in 0..n_cold {
                let c = cold_cnt[i];
                nv_groups.push(Nvfp4ColdExpertGroup {
                    expert: target.expert_store.view_nvfp4(layer, cold_eids[i])?,
                    token_indices: &cold_toks[i][..c],
                    route_weights: &cold_wts[i][..c],
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                m,
                &nv_groups,
                hidden,
                inter,
                target.cfg.swiglu_gate_cap,
                target.cfg.swiglu_up_cap,
                y_u16,
            )?;
        } else {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed cold-expert CPU fallback gu={:?} dn={:?}",
                target.gu_quant, target.dn_quant
            )));
        }
        let list = target.runtime.compute()?;
        target.ws.d_y_cpu.copy_h2d(
            &mut target.ws.arena,
            list,
            &target.ws.h_y_cpu,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(&target.catalog).residual_add_f16(
            list,
            d_res,
            target.ws.d_y_cpu.addr,
            d_res,
            m as i32,
            hidden as i32,
            None,
            &[],
        )?;
    }
    Ok(())
}

fn launch_m1_hot_experts(
    target: &mut HybridMoeState,
    lw: &HybridMoeLayerWeights,
    d_x: u64,
    d_res: u64,
    d_ids: u64,
    d_wts: u64,
    num_active: i32,
) -> Result<(), EngineError> {
    let (hidden, inter) = (
        target.cfg.hidden_size as i32,
        target.cfg.moe_intermediate_size as i32,
    );
    let list = target.runtime.compute()?;
    match target.gu_quant {
        ExpertQuant::W3A16G64 => xedeek_l0::MoeKernels::new(&target.catalog)
            .moe_w3a16_gate_up_swiglu(
                list,
                d_x,
                lw.hot_gu_qw.addr,
                lw.hot_gu_sc.addr,
                d_ids,
                target.ws.d_moe_mid.addr,
                num_active,
                inter,
                hidden,
                target.cfg.swiglu_gate_cap,
                target.cfg.swiglu_up_cap,
                0,
                None,
                &[],
            )?,
        ExpertQuant::W4A16G128 => moe_w4a16_gate_up_swiglu(
            &target.catalog,
            list,
            d_x,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            d_ids,
            target.ws.d_moe_mid.addr,
            num_active,
            inter,
            hidden,
            target.cfg.swiglu_gate_cap,
            target.cfg.swiglu_up_cap,
            0,
        )?,
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(&target.catalog)
            .moe_nvfp4_gate_up_swiglu(
                list,
                d_x,
                lw.hot_gu_qw.addr,
                lw.hot_gu_sc.addr,
                lw.hot_gu_gs.addr,
                d_ids,
                target.ws.d_moe_mid.addr,
                num_active,
                inter,
                hidden,
                target.cfg.swiglu_gate_cap,
                target.cfg.swiglu_up_cap,
                0,
                None,
                &[],
            )?,
    }
    match target.dn_quant {
        ExpertQuant::W3A16G64 => moe_w3a16_down_accum(
            &target.catalog,
            list,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            d_ids,
            d_wts,
            d_res,
            num_active,
            hidden,
            inter,
            Some(d_res),
            0,
        )?,
        ExpertQuant::W4A16G128 => xedeek_l0::MoeKernels::new(&target.catalog)
            .moe_w4a16_down_accum(
                list,
                target.ws.d_moe_mid.addr,
                lw.hot_dn_qw.addr,
                lw.hot_dn_sc.addr,
                d_ids,
                d_wts,
                d_res,
                num_active,
                hidden,
                inter,
                Some(d_res),
                1,
                None,
                &[],
            )?,
        ExpertQuant::Nvfp4G16 => xedeek_l0::Nvfp4Kernels::new(&target.catalog)
            .moe_nvfp4_down_accum(
                list,
                target.ws.d_moe_mid.addr,
                lw.hot_dn_qw.addr,
                lw.hot_dn_sc.addr,
                lw.hot_dn_gs.addr,
                d_ids,
                d_wts,
                d_res,
                num_active,
                hidden,
                inter,
                Some(d_res),
                0,
                None,
                &[],
            )?,
    }
    Ok(())
}

fn launch_batch_hot_experts(
    target: &mut HybridMoeState,
    lw: &HybridMoeLayerWeights,
    layer: usize,
    m: usize,
    d_x: u64,
    d_res: u64,
) -> Result<(), EngineError> {
    let (hidden, inter) = (
        target.cfg.hidden_size as i32,
        target.cfg.moe_intermediate_size as i32,
    );
    let (num_e, top_k) = (
        target.cfg.num_experts as usize,
        target.cfg.num_experts_per_tok as usize,
    );
    let d_slot_row = target.ws.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
    let dm = target.ws.d_dev_hot_batch_meta.device_addr();
    let n_grp = (m * top_k) as i32;
    let list = target.runtime.compute()?;
    moe_build_batch_hot_meta_dev(
        &target.catalog,
        list,
        target.ws.d_router_ids.addr,
        target.ws.d_router_wts.addr,
        Some(target.ws.d_router_keff.addr),
        d_slot_row,
        dm,
        m as i32,
        top_k as i32,
    )?;
    if target.gu_quant == ExpertQuant::Nvfp4G16 {
        xedeek_l0::Nvfp4Kernels::new(&target.catalog).moe_nvfp4_gate_up_swiglu_grouped(
            list,
            d_x,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            lw.hot_gu_gs.addr,
            dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
            dm + (DEV_HOT_META_GROUP_TOKS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
            target.ws.d_moe_mid.addr,
            n_grp,
            PREFILL_META_GROUP_STRIDE as i32,
            inter,
            hidden,
            target.cfg.swiglu_gate_cap,
            target.cfg.swiglu_up_cap,
            None,
            &[],
        )?;
    } else {
        moe_gate_up_swiglu_grouped(
            &target.catalog,
            list,
            target.gu_quant == ExpertQuant::W3A16G64,
            d_x,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
            dm + (DEV_HOT_META_GROUP_TOKS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
            target.ws.d_moe_mid.addr,
            n_grp,
            inter,
            hidden,
            target.cfg.swiglu_gate_cap,
            target.cfg.swiglu_up_cap,
        )?;
    }
    if target.dn_quant == ExpertQuant::Nvfp4G16 {
        xedeek_l0::Nvfp4Kernels::new(&target.catalog).moe_nvfp4_down_grouped_accum(
            list,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            lw.hot_dn_gs.addr,
            dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
            dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_WTS_OFF as u64),
            dm + (DEV_HOT_META_TOK_CNT_OFF as u64),
            dm + (DEV_HOT_META_TOK_PAIRS_OFF as u64),
            target.ws.d_moe_pair_out.addr,
            d_res,
            m as i32,
            top_k as i32,
            n_grp,
            PREFILL_META_GROUP_STRIDE as i32,
            hidden,
            inter,
            Some(d_res),
            None,
            &[],
        )?;
    } else {
        moe_down_grouped_accum(
            &target.catalog,
            list,
            target.dn_quant == ExpertQuant::W3A16G64,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
            dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
            dm + (DEV_HOT_META_GROUP_WTS_OFF as u64),
            dm + (DEV_HOT_META_TOK_CNT_OFF as u64),
            dm + (DEV_HOT_META_TOK_PAIRS_OFF as u64),
            target.ws.d_moe_pair_out.addr,
            d_res,
            m as i32,
            top_k as i32,
            n_grp,
            hidden,
            inter,
            Some(d_res),
        )?;
    }
    Ok(())
}
