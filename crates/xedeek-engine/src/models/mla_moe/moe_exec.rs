//! Dense/shared MLP and hybrid GPU+CPU routed MoE execution for [`MlaMoeState`].

use bytemuck::cast_slice;
use xedeek_cpu_moe::CpuExpertPrefillGroup;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{ImmediateList, KernelCatalog, MiscKernels, MlaKernels, MlaRouterArgs, MoeKernels};

use crate::causal_target::expert_quant_cpu_moe_fmt;
use crate::flash_next::moe_packs::{
    moe_meta_addrs, MoeMetaMut, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::kernels::{moe_w3a16_down_accum, moe_w4a16_gate_up_swiglu};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped, LinearWeight, WeightQuant};
use crate::EngineError;

use super::state::{MlaLayerWeights, MlaMlpWeights, MlaMoeState};

/// Dispatches a `W4A16G128` or `Q8G128` linear projection for arbitrary `m`, using 8-row strips
/// for `Q8G128` when `m > 8` to maximize SLM weight reuse.
pub(crate) fn mla_linear(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight: &LinearWeight,
    x: u64,
    y: u64,
    m: usize,
    residual_add: Option<u64>,
    tmp: u64,
) -> Result<(), EngineError> {
    if weight.quant == WeightQuant::Q8G128 {
        let dst = if residual_add == Some(y) { tmp } else { y };
        let x_row_bytes = (weight.in_features as u64) * 2;
        let y_row_bytes = (weight.out_features as u64) * 2;
        let mut off = 0usize;
        while off < m {
            let strip = (m - off).min(8);
            weight.linear_f16(
                catalog,
                list,
                x + (off as u64) * x_row_bytes,
                dst + (off as u64) * y_row_bytes,
                strip as i32,
            )?;
            off += strip;
        }
        if let Some(res) = residual_add {
            MiscKernels::new(catalog).residual_add_f16(
                list,
                res,
                dst,
                y,
                m as i32,
                weight.out_features,
                None,
                &[],
            )?;
        }
        return Ok(());
    }
    weight.linear_f16_residual(catalog, list, x, y, m as i32, residual_add)?;
    Ok(())
}

/// Executes a dense prefix MLP or MoE shared expert (`gate`, `up`, `silu_mul`, `down + residual`).
pub(crate) fn run_mla_mlp_accum(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    mlp: &MlaMlpWeights,
    d_x: u64,
    d_gate: u64,
    d_up: u64,
    d_tmp: u64,
    d_res: u64,
    m: usize,
) -> Result<(), EngineError> {
    let inter = mlp.gate.out_features;
    mla_linear(catalog, list, &mlp.gate, d_x, d_gate, m, None, d_tmp)?;
    mla_linear(catalog, list, &mlp.up, d_x, d_up, m, None, d_tmp)?;
    MlaKernels::new(catalog).silu_mul_f16(
        list,
        d_gate,
        d_up,
        d_gate,
        m as i32,
        inter,
        None,
        &[],
    )?;
    mla_linear(
        catalog,
        list,
        &mlp.down,
        d_gate,
        d_res,
        m,
        Some(d_res),
        d_tmp,
    )
}

/// Completes any in-flight async BCS EPLB promotion so `d_slot_table` and VRAM slabs stay consistent.
pub(crate) fn flush_pending_mla_promotions(target: &mut MlaMoeState) -> Result<(), EngineError> {
    if let Some(sw) = target.pending_promo.take() {
        target.ws.ev_promo.wait()?;
        target.ws.ev_promo.reset()?;
        target.residency.finish_swap(&sw)?;
    }
    Ok(())
}

fn launch_m1_hot_experts(
    target: &mut MlaMoeState,
    lw: &MlaLayerWeights,
    d_x: u64,
    d_res: u64,
    d_slots: u64,
    d_wts: u64,
    num_active: i32,
) -> Result<(), EngineError> {
    let hidden = target.cfg.hidden_size as i32;
    let inter = target.cfg.moe_intermediate_size as i32;
    let list = target.runtime.compute()?;
    if target.gu_quant == crate::causal_target::ExpertQuant::W3A16G64 {
        MoeKernels::new(&target.catalog).moe_w3a16_gate_up_swiglu(
            list,
            d_x,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            d_slots,
            target.ws.d_moe_mid.addr,
            num_active,
            inter,
            hidden,
            0.0,
            0.0,
            0,
            None,
            &[],
        )?;
    } else {
        moe_w4a16_gate_up_swiglu(
            &target.catalog,
            list,
            d_x,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            d_slots,
            target.ws.d_moe_mid.addr,
            num_active,
            inter,
            hidden,
            0.0,
            0.0,
            0,
        )?;
    }
    if target.dn_quant == crate::causal_target::ExpertQuant::W3A16G64 {
        moe_w3a16_down_accum(
            &target.catalog,
            list,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            d_slots,
            d_wts,
            d_res,
            num_active,
            hidden,
            inter,
            Some(d_res),
            0,
        )?;
    } else {
        let dn_sk = if ((inter / 128) % 4) == 0 { 4 } else { 0 };
        MoeKernels::new(&target.catalog).moe_w4a16_down_accum(
            list,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            d_slots,
            d_wts,
            d_res,
            num_active,
            hidden,
            inter,
            Some(d_res),
            dn_sk,
            None,
            &[],
        )?;
    }
    Ok(())
}

fn schedule_async_mla_promotion(
    target: &mut MlaMoeState,
    layer: usize,
    moe_idx: usize,
) -> Result<(), EngineError> {
    if !target.enable_eplb
        || target.hot_cap == 0
        || target.hot_cap >= target.cfg.num_experts as usize
    {
        return Ok(());
    }
    flush_pending_mla_promotions(target)?;
    let mut decisions = Vec::new();
    target
        .residency
        .plan_rebalance(moe_idx as u32, &mut decisions)?;
    let Some(dec) = decisions.into_iter().next() else {
        return Ok(());
    };
    let lw = target.layers[layer];
    let raw = target
        .expert_store
        .view_raw_bytes(moe_idx, dec.promote_expert as usize)?;
    let num_e = target.cfg.num_experts as usize;
    let slot_row_off =
        target.gu_qw_bytes + target.gu_sc_bytes + target.dn_qw_bytes + target.dn_sc_bytes;
    {
        let stage = target.ws.h_promo_stage.as_bytes_mut();
        let mut off = 0usize;
        for chunk in raw {
            stage[off..off + chunk.len()].copy_from_slice(chunk);
            off += chunk.len();
        }
        let row_base = moe_idx * num_e;
        target.ws.h_slot_table[row_base + (dec.evict_expert as usize)] = -1;
        target.ws.h_slot_table[row_base + (dec.promote_expert as usize)] = dec.vram_slot;
        let row_bytes: &[u8] = cast_slice(&target.ws.h_slot_table[row_base..row_base + num_e]);
        stage[slot_row_off..slot_row_off + num_e * 2].copy_from_slice(row_bytes);
    }

    target.residency.begin_swap(&dec)?;
    target.ws.ev_promo.reset()?;
    let slot = dec.vram_slot as usize;
    let wait_ev = [&target.ws.ev_hot_moe];
    let copy_list = target.runtime.copy()?;
    let mut s_off = 0usize;
    lw.hot_gu_qw
        .offset_bytes(slot * target.gu_qw_bytes)
        .copy_h2d(
            &mut target.weight_arena,
            copy_list,
            &target.ws.h_promo_stage,
            s_off,
            target.gu_qw_bytes,
            None,
            &wait_ev,
        )?;
    s_off += target.gu_qw_bytes;
    lw.hot_gu_sc
        .offset_bytes(slot * target.gu_sc_bytes)
        .copy_h2d(
            &mut target.weight_arena,
            copy_list,
            &target.ws.h_promo_stage,
            s_off,
            target.gu_sc_bytes,
            None,
            &[],
        )?;
    s_off += target.gu_sc_bytes;
    lw.hot_dn_qw
        .offset_bytes(slot * target.dn_qw_bytes)
        .copy_h2d(
            &mut target.weight_arena,
            copy_list,
            &target.ws.h_promo_stage,
            s_off,
            target.dn_qw_bytes,
            None,
            &[],
        )?;
    s_off += target.dn_qw_bytes;
    lw.hot_dn_sc
        .offset_bytes(slot * target.dn_sc_bytes)
        .copy_h2d(
            &mut target.weight_arena,
            copy_list,
            &target.ws.h_promo_stage,
            s_off,
            target.dn_sc_bytes,
            None,
            &[],
        )?;

    copy_list.copy_h2d_at(
        &mut target.ws.d_slot_table,
        moe_idx * num_e * 2,
        &target.ws.h_promo_stage,
        slot_row_off,
        num_e * 2,
        Some(&target.ws.ev_promo),
        &[],
    )?;
    target.pending_promo = Some(dec);
    Ok(())
}

/// Runs `M=1` MLA routed MoE (`noaux_tc` router + zero-sync GPU fast path or overlapped GPU+CPU).
pub(crate) fn run_mla_moe_m1(
    target: &mut MlaMoeState,
    layer: usize,
    moe_idx: usize,
) -> Result<(), EngineError> {
    let lw = target.layers[layer];
    let hidden = target.cfg.hidden_size as usize;
    let inter = target.cfg.moe_intermediate_size as usize;
    let num_e = target.cfg.num_experts as usize;
    let top_k = target.cfg.num_experts_per_tok as usize;
    let d_x = target.ws.d_norm.addr;
    let d_res = target.ws.d_residual.addr;

    {
        let list = target.runtime.compute()?;
        MlaKernels::new(&target.catalog).router_noaux_tc(
            list,
            &MlaRouterArgs {
                x: d_x,
                gate_w: lw.router_w.addr,
                e_bias: lw.router_e_bias.opt_addr(),
                out_ids: target.ws.d_router_ids.addr,
                out_wts: target.ws.d_router_wts.addr,
                out_keff: Some(target.ws.d_router_keff.addr),
                m: 1,
                hidden: hidden as i32,
                num_experts: num_e as i32,
                top_k: top_k as i32,
                n_group: target.cfg.n_group as i32,
                topk_group: target.cfg.topk_group as i32,
                norm_topk_prob: target.cfg.norm_topk_prob,
                routed_scaling_factor: target.cfg.routed_scaling_factor,
            },
            None,
            &[],
        )?;
    }

    // Zero-sync pure GPU fast path when all experts are VRAM-resident.
    if target.hot_cap == num_e {
        return launch_m1_hot_experts(
            target,
            &lw,
            d_x,
            d_res,
            target.ws.d_router_ids.addr,
            target.ws.d_router_wts.addr,
            top_k as i32,
        );
    }

    flush_pending_mla_promotions(target)?;
    {
        let list = target.runtime.compute()?;
        target.ws.ev_route.reset()?;
        target.ws.d_norm.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_x_norm,
            0,
            hidden * 2,
            None,
            &[],
        )?;
        target.ws.d_router_ids.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_router_ids,
            0,
            top_k * 4,
            None,
            &[],
        )?;
        target.ws.d_router_wts.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_router_wts,
            0,
            top_k * 4,
            Some(&target.ws.ev_route),
            &[],
        )?;

        if target.hot_cap > 0 {
            target.ws.ev_hot_moe.reset()?;
            let d_slot_row = target.ws.d_slot_table.device_addr() + ((moe_idx * num_e * 2) as u64);
            MoeKernels::new(&target.catalog).moe_build_hot_pack_dev(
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
    }

    target
        .ws
        .ev_route
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
    let ids: &[i32] = cast_slice(&target.ws.h_router_ids.as_bytes()[..top_k * 4]);
    let wts: &[f32] = cast_slice(&target.ws.h_router_wts.as_bytes()[..top_k * 4]);

    target
        .residency
        .record_decode_round(moe_idx as u32, ids, 1, top_k)?;

    let mut cold_eids = Vec::with_capacity(top_k);
    let mut cold_wts = Vec::with_capacity(top_k);
    for (&eid, &wt) in ids.iter().zip(wts.iter()) {
        if eid >= 0
            && (eid as usize) < num_e
            && target.residency.slot_of(moe_idx as u32, eid as u32)? < 0
        {
            cold_eids.push(eid as usize);
            cold_wts.push(wt);
        }
    }

    if !cold_eids.is_empty() {
        let gu_fmt = expert_quant_cpu_moe_fmt(target.gu_quant).ok_or_else(|| {
            EngineError::Runtime("unsupported MLA cold gu_quant for CPU MoE".into())
        })?;
        let dn_fmt = expert_quant_cpu_moe_fmt(target.dn_quant).ok_or_else(|| {
            EngineError::Runtime("unsupported MLA cold dn_quant for CPU MoE".into())
        })?;
        let mut cold_views = Vec::with_capacity(cold_eids.len());
        for &eid in &cold_eids {
            cold_views.push(target.expert_store.view(moe_idx, eid)?);
        }
        let x_u16: &[u16] = cast_slice(&target.ws.h_x_norm.as_bytes()[..hidden * 2]);
        let y_u16: &mut [u16] = cast_slice_mut(&mut target.ws.h_y_cpu.as_bytes_mut()[..hidden * 2]);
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
        let list = target.runtime.compute()?;
        target.ws.d_y_cpu.copy_h2d(
            &mut target.ws_arena,
            list,
            &target.ws.h_y_cpu,
            0,
            hidden * 2,
            None,
            &[],
        )?;
        MiscKernels::new(&target.catalog).residual_add_f16(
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

    schedule_async_mla_promotion(target, layer, moe_idx)?;
    Ok(())
}

/// Runs `M > 1` chunked prefill MLA routed MoE (zero-sync GPU fast path or hybrid GPU+CPU).
pub(crate) fn run_mla_moe_prefill_chunk(
    target: &mut MlaMoeState,
    layer: usize,
    moe_idx: usize,
    m: usize,
) -> Result<(), EngineError> {
    let lw = target.layers[layer];
    let hidden = target.cfg.hidden_size as usize;
    let inter = target.cfg.moe_intermediate_size as usize;
    let num_e = target.cfg.num_experts as usize;
    let top_k = target.cfg.num_experts_per_tok as usize;
    let d_res = target.ws.d_residual.addr;
    let is_hybrid = target.hot_cap < num_e;

    {
        let list = target.runtime.compute()?;
        MlaKernels::new(&target.catalog).router_noaux_tc(
            list,
            &MlaRouterArgs {
                x: target.ws.d_norm.addr,
                gate_w: lw.router_w.addr,
                e_bias: lw.router_e_bias.opt_addr(),
                out_ids: target.ws.d_router_ids.addr,
                out_wts: target.ws.d_router_wts.addr,
                out_keff: Some(target.ws.d_router_keff.addr),
                m: m as i32,
                hidden: hidden as i32,
                num_experts: num_e as i32,
                top_k: top_k as i32,
                n_group: target.cfg.n_group as i32,
                topk_group: target.cfg.topk_group as i32,
                norm_topk_prob: target.cfg.norm_topk_prob,
                routed_scaling_factor: target.cfg.routed_scaling_factor,
            },
            None,
            &[],
        )?;
    }

    // 100%-resident zero-sync GPU fast path
    if !is_hybrid && m <= PREFILL_CHUNK_M && num_e <= 512 && top_k <= MAX_ROUTED_EXPERTS_CAP {
        let max_groups = resident_prefill_max_groups(m, top_k, num_e);
        if max_groups == 0 {
            return Ok(());
        }
        let addrs = moe_meta_addrs(
            target.ws.d_prefill_moe_meta.device_addr(),
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
        );
        let d_slot_row = target.ws.d_slot_table.device_addr() + ((moe_idx * num_e * 2) as u64);
        let list = target.runtime.compute()?;
        MoeKernels::new(&target.catalog).moe_build_prefill_hot_meta_dev(
            list,
            target.ws.d_router_ids.addr,
            target.ws.d_router_wts.addr,
            Some(target.ws.d_router_keff.addr),
            d_slot_row,
            addrs.slots,
            addrs.cnt,
            addrs.tids,
            addrs.pids,
            addrs.wts,
            addrs.hcnt,
            addrs.hpids,
            m as i32,
            num_e as i32,
            top_k as i32,
            max_groups as i32,
            None,
            &[],
        )?;
        dispatch_moe_gu_grouped(
            &target.catalog,
            list,
            target.gu_quant,
            target.ws.d_norm.addr,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            0,
            addrs.slots,
            addrs.cnt,
            addrs.tids,
            addrs.pids,
            target.ws.d_moe_mid.addr,
            max_groups as i32,
            inter as i32,
            hidden as i32,
            0.0,
            0.0,
        )?;
        dispatch_moe_dn_grouped(
            &target.catalog,
            list,
            target.dn_quant,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            0,
            addrs.slots,
            addrs.cnt,
            addrs.pids,
            addrs.wts,
            addrs.hcnt,
            addrs.hpids,
            target.ws.d_moe_part.addr,
            d_res,
            m as i32,
            MAX_ROUTED_EXPERTS_CAP as i32,
            max_groups as i32,
            hidden as i32,
            inter as i32,
            Some(d_res),
        )?;
        return Ok(());
    }

    // Hybrid GPU-hot + CPU-cold chunked prefill path
    flush_pending_mla_promotions(target)?;
    {
        let list = target.runtime.compute()?;
        target.ws.ev_route.reset()?;
        target.ws.d_norm.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_x_norm,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
        target.ws.d_router_ids.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_router_ids,
            0,
            m * top_k * 4,
            None,
            &[],
        )?;
        target.ws.d_router_wts.copy_d2h(
            &target.ws_arena,
            list,
            &mut target.ws.h_router_wts,
            0,
            m * top_k * 4,
            Some(&target.ws.ev_route),
            &[],
        )?;
    }
    target.ws.ev_route.wait()?;

    let ids: &[i32] = cast_slice(&target.ws.h_router_ids.as_bytes()[..m * top_k * 4]);
    let wts: &[f32] = cast_slice(&target.ws.h_router_wts.as_bytes()[..m * top_k * 4]);

    let mut hot_by_slot: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); target.hot_cap];
    let mut cold_by_eid: Vec<(usize, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut cold_pos = vec![usize::MAX; num_e];

    for tok in 0..m {
        for k in 0..top_k {
            let idx = tok * top_k + k;
            let eid = ids[idx];
            let wt = wts[idx];
            if eid < 0 || (eid as usize) >= num_e {
                continue;
            }
            let slot = target.residency.slot_of(moe_idx as u32, eid as u32)?;
            if slot >= 0 && (slot as usize) < target.hot_cap {
                hot_by_slot[slot as usize].push((tok, idx, wt));
            } else {
                let ue = eid as usize;
                let cp = cold_pos[ue];
                if cp == usize::MAX {
                    cold_pos[ue] = cold_by_eid.len();
                    cold_by_eid.push((ue, vec![tok], vec![wt]));
                } else {
                    cold_by_eid[cp].1.push(tok);
                    cold_by_eid[cp].2.push(wt);
                }
            }
        }
    }

    // Build GPU hot metadata and launch hot grouped MoE
    let mut num_groups = 0usize;
    {
        let meta_bytes = &mut target.ws.h_prefill_meta.as_bytes_mut()[..SIZEOF_PREFILL_MOE_META];
        meta_bytes.fill(0);
        let meta =
            MoeMetaMut::from_bytes_mut(meta_bytes, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M, m);
        for (slot, entries) in hot_by_slot.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let mut cursor = 0usize;
            while cursor < entries.len() {
                let take = (entries.len() - cursor).min(PREFILL_META_GROUP_STRIDE);
                let g = num_groups;
                meta.group_slots[g] = slot as i32;
                meta.group_tok_cnt[g] = take as i32;
                let g_base = g * PREFILL_META_GROUP_STRIDE;
                for (j, &(tok, pair_id, wt)) in entries[cursor..cursor + take].iter().enumerate() {
                    meta.group_tok_ids[g_base + j] = tok as i32;
                    meta.group_pair_ids[g_base + j] = pair_id as i32;
                    meta.group_tok_wts[g_base + j] = wt;
                    let hc = meta.tok_hot_cnt[tok] as usize;
                    if hc < MAX_ROUTED_EXPERTS_CAP {
                        meta.tok_hot_pair_ids[tok * MAX_ROUTED_EXPERTS_CAP + hc] = pair_id as i32;
                        meta.tok_hot_cnt[tok] = (hc + 1) as i32;
                    }
                }
                num_groups += 1;
                cursor += take;
            }
        }
    }

    if num_groups > 0 {
        let list = target.runtime.compute()?;
        list.copy_h2d(
            &mut target.ws.d_prefill_moe_meta,
            &target.ws.h_prefill_meta,
            SIZEOF_PREFILL_MOE_META,
            None,
            &[],
        )?;
        let addrs = moe_meta_addrs(
            target.ws.d_prefill_moe_meta.device_addr(),
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
        );
        dispatch_moe_gu_grouped(
            &target.catalog,
            list,
            target.gu_quant,
            target.ws.d_norm.addr,
            lw.hot_gu_qw.addr,
            lw.hot_gu_sc.addr,
            0,
            addrs.slots,
            addrs.cnt,
            addrs.tids,
            addrs.pids,
            target.ws.d_moe_mid.addr,
            num_groups as i32,
            inter as i32,
            hidden as i32,
            0.0,
            0.0,
        )?;
        dispatch_moe_dn_grouped(
            &target.catalog,
            list,
            target.dn_quant,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            0,
            addrs.slots,
            addrs.cnt,
            addrs.pids,
            addrs.wts,
            addrs.hcnt,
            addrs.hpids,
            target.ws.d_moe_part.addr,
            d_res,
            m as i32,
            MAX_ROUTED_EXPERTS_CAP as i32,
            num_groups as i32,
            hidden as i32,
            inter as i32,
            Some(d_res),
        )?;
    }

    if !cold_by_eid.is_empty() {
        let gu_fmt = expert_quant_cpu_moe_fmt(target.gu_quant).ok_or_else(|| {
            EngineError::Runtime("unsupported MLA cold gu_quant for CPU MoE".into())
        })?;
        let dn_fmt = expert_quant_cpu_moe_fmt(target.dn_quant).ok_or_else(|| {
            EngineError::Runtime("unsupported MLA cold dn_quant for CPU MoE".into())
        })?;
        let mut groups = Vec::with_capacity(cold_by_eid.len());
        for (eid, toks, rwts) in &cold_by_eid {
            groups.push(CpuExpertPrefillGroup {
                expert: target.expert_store.view(moe_idx, *eid)?,
                token_indices: toks,
                route_weights: rwts,
            });
        }
        let x_u16: &[u16] = cast_slice(&target.ws.h_x_norm.as_bytes()[..m * hidden * 2]);
        let y_u16: &mut [u16] =
            cast_slice_mut(&mut target.ws.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
        target.cpu_engine.eval_cold_experts_prefill_f16(
            gu_fmt, dn_fmt, x_u16, m, &groups, hidden, inter, y_u16,
        )?;
        let list = target.runtime.compute()?;
        target.ws.d_y_cpu.copy_h2d(
            &mut target.ws_arena,
            list,
            &target.ws.h_y_cpu,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
        MiscKernels::new(&target.catalog).residual_add_f16(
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

use bytemuck::cast_slice_mut;
