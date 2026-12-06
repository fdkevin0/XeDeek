//! Chunked prefill (`M > 8`) MoE execution and async BCS EPLB promotion helpers
//! for [`HybridMoeState`].

use xedeek_cpu_moe::CpuExpertPrefillGroup;

use crate::causal_target::{eval_cold_nvfp4_experts_f16, ExpertQuant, Nvfp4ColdExpertGroup};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, MoeMetaMut, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::hybrid_moe::loader::HybridMoeState;
use crate::kernels::{moe_router_512_topk, moe_router_512_topk_prefill};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::EngineError;

/// Completes any in-flight async BCS EPLB promotion so `d_slot_table` and VRAM slabs are consistent.
pub(crate) fn flush_pending_promotions(target: &mut HybridMoeState) -> Result<(), EngineError> {
    if let Some(sw) = target.pending_promo.take() {
        target.ws.ev_promo.wait()?;
        target.ws.ev_promo.reset()?;
        target.residency.finish_swap(&sw)?;
    }
    Ok(())
}

/// Dispatches `M > 8` chunked prefill MoE for `layer`.
pub(crate) fn run_moe_prefill_chunk(
    target: &mut HybridMoeState,
    layer: usize,
    m: usize,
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
    let d_res = target.ws.d_residual.addr;
    let is_hybrid = target.hot_cap < num_e;

    let list = target.runtime.compute()?;
    if m > 8 && m <= PREFILL_CHUNK_M {
        moe_router_512_topk_prefill(
            &target.catalog,
            list,
            target.ws.d_norm.addr,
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
    } else {
        let mut sub_off = 0usize;
        while sub_off < m {
            let sub_m = (m - sub_off).min(8);
            moe_router_512_topk(
                &target.catalog,
                list,
                target.ws.d_norm.offset_bytes(sub_off * hidden * 2).addr,
                lw.router_w.addr,
                lw.router_bias.opt_addr(),
                target.ws.d_router_logits.addr,
                target
                    .ws
                    .d_router_ids
                    .offset_bytes(sub_off * top_k * 4)
                    .addr,
                target
                    .ws
                    .d_router_wts
                    .offset_bytes(sub_off * top_k * 4)
                    .addr,
                Some(target.ws.d_router_keff.offset_bytes(sub_off * 4).addr),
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
                sub_m as i32,
                false,
            )?;
            sub_off += sub_m;
        }
    }
    target.total_layer_tokens += m as u64;

    // 100%-resident zero-sync GPU fast path: build prefill expert groups on-device and
    // skip all D2H routing copies, ev_route.wait() host stalls, and CPU cold-expert scans.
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
        let d_slot_row = target.ws.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
        xedeek_l0::MoeKernels::new(&target.catalog).moe_build_prefill_hot_meta_dev(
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
            lw.hot_gu_gs.addr,
            addrs.slots,
            addrs.cnt,
            addrs.tids,
            addrs.pids,
            target.ws.d_moe_mid.addr,
            max_groups as i32,
            inter as i32,
            hidden as i32,
            target.cfg.swiglu_gate_cap,
            target.cfg.swiglu_up_cap,
        )?;
        dispatch_moe_dn_grouped(
            &target.catalog,
            list,
            target.dn_quant,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            lw.hot_dn_gs.addr,
            addrs.slots,
            addrs.cnt,
            addrs.pids,
            addrs.wts,
            addrs.hcnt,
            addrs.hpids,
            target.ws.d_moe_pair_out.addr,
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

    target.ws.ev_route.reset()?;
    if is_hybrid {
        target.ws.d_norm.copy_d2h(
            &target.ws.arena,
            list,
            &mut target.ws.h_x_norm,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
    }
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
    target.ws.ev_route.wait()?;

    let num_groups = {
        let ids: &[i32] = bytemuck::cast_slice(&target.ws.h_router_ids.as_bytes()[..m * top_k * 4]);
        let wts: &[f32] = bytemuck::cast_slice(&target.ws.h_router_wts.as_bytes()[..m * top_k * 4]);
        let keff: &[i32] = bytemuck::cast_slice(&target.ws.h_router_keff.as_bytes()[..m * 4]);
        let sc = &mut target.ws.moe_scratch;
        let slot_row = &target.ws.h_slot_table[layer * num_e..(layer + 1) * num_e];
        let meta = MoeMetaMut::from_bytes_mut(
            &mut target.ws.h_prefill_moe_meta.as_bytes_mut()[..SIZEOF_PREFILL_MOE_META],
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            m,
        );
        sc.hot_eid_to_grp[..num_e].fill(-1);
        sc.cold_cnt[..num_e].fill(0);
        sc.cold_pairs.clear();
        let (mut num_groups, mut pair_cursor) = (0usize, 0usize);
        for ti in 0..m {
            let k_eff = (keff[ti].max(0) as usize)
                .min(top_k)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let row = ti * top_k;
            if is_hybrid {
                target.residency.record_prefill_token(
                    layer as u32,
                    &ids[row..row + k_eff],
                    top_k as u32,
                )?;
            }
            for j in 0..k_eff {
                let eid = ids[row + j];
                if eid < 0 || (eid as usize) >= num_e {
                    continue;
                }
                let (eu, wt) = (eid as usize, wts[row + j]);
                let slot = if target.hot_cap > 0 { slot_row[eu] } else { -1 };
                if slot >= 0 {
                    let mut g = sc.hot_eid_to_grp[eu];
                    if g < 0 || meta.group_tok_cnt[g as usize] >= PREFILL_META_GROUP_STRIDE as i32 {
                        if num_groups >= PREFILL_META_MAX_GROUPS {
                            continue;
                        }
                        g = num_groups as i16;
                        num_groups += 1;
                        sc.hot_eid_to_grp[eu] = g;
                        meta.group_slots[g as usize] = i32::from(slot);
                        meta.group_tok_cnt[g as usize] = 0;
                    }
                    let gu = g as usize;
                    let pos = meta.group_tok_cnt[gu] as usize;
                    meta.group_tok_cnt[gu] = (pos + 1) as i32;
                    let pid = pair_cursor as i32;
                    pair_cursor += 1;
                    let goff = gu * PREFILL_META_GROUP_STRIDE + pos;
                    meta.group_tok_ids[goff] = ti as i32;
                    meta.group_pair_ids[goff] = pid;
                    meta.group_tok_wts[goff] = wt;
                    let hc = meta.tok_hot_cnt[ti] as usize;
                    meta.tok_hot_pair_ids[ti * MAX_ROUTED_EXPERTS_CAP + hc] = pid;
                    meta.tok_hot_cnt[ti] = (hc + 1) as i32;
                } else {
                    sc.cold_cnt[eu] += 1;
                    sc.cold_pairs.push((ti, eid, wt));
                }
            }
        }
        sc.build_csr_cold(num_e);
        num_groups
    };

    if num_groups > 0 {
        let list = target.runtime.compute()?;
        list.copy_h2d(
            &mut target.ws.d_prefill_moe_meta,
            &target.ws.h_prefill_moe_meta,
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
            lw.hot_gu_gs.addr,
            addrs.slots,
            addrs.cnt,
            addrs.tids,
            addrs.pids,
            target.ws.d_moe_mid.addr,
            num_groups as i32,
            inter as i32,
            hidden as i32,
            target.cfg.swiglu_gate_cap,
            target.cfg.swiglu_up_cap,
        )?;
        dispatch_moe_dn_grouped(
            &target.catalog,
            list,
            target.dn_quant,
            target.ws.d_moe_mid.addr,
            lw.hot_dn_qw.addr,
            lw.hot_dn_sc.addr,
            lw.hot_dn_gs.addr,
            addrs.slots,
            addrs.cnt,
            addrs.pids,
            addrs.wts,
            addrs.hcnt,
            addrs.hpids,
            target.ws.d_moe_pair_out.addr,
            d_res,
            m as i32,
            MAX_ROUTED_EXPERTS_CAP as i32,
            num_groups as i32,
            hidden as i32,
            inter as i32,
            Some(d_res),
        )?;
    }

    if !target.ws.moe_scratch.cold_pairs.is_empty() {
        let x_u16: &[u16] = bytemuck::cast_slice(&target.ws.h_x_norm.as_bytes()[..m * hidden * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut target.ws.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
        if let (Some(gu_fmt), Some(dn_fmt)) = (
            crate::causal_target::expert_quant_cpu_moe_fmt(target.gu_quant),
            crate::causal_target::expert_quant_cpu_moe_fmt(target.dn_quant),
        ) {
            let mut cold_groups = Vec::with_capacity(num_e);
            for e in 0..num_e {
                let c = target.ws.moe_scratch.cold_cnt[e];
                if c <= 0 {
                    continue;
                }
                let off = target.ws.moe_scratch.cold_off[e] as usize;
                cold_groups.push(CpuExpertPrefillGroup {
                    expert: target.expert_store.view(layer, e)?,
                    token_indices: &target.ws.moe_scratch.cold_tok_ids[off..off + (c as usize)],
                    route_weights: &target.ws.moe_scratch.cold_wts[off..off + (c as usize)],
                });
            }
            target.cpu_engine.eval_cold_experts_prefill_f16(
                gu_fmt,
                dn_fmt,
                x_u16,
                m,
                &cold_groups,
                hidden,
                inter,
                y_u16,
            )?;
        } else if target.gu_quant == ExpertQuant::Nvfp4G16
            && target.dn_quant == ExpertQuant::Nvfp4G16
        {
            let mut nv_groups = Vec::with_capacity(num_e);
            for e in 0..num_e {
                let c = target.ws.moe_scratch.cold_cnt[e];
                if c <= 0 {
                    continue;
                }
                let off = target.ws.moe_scratch.cold_off[e] as usize;
                nv_groups.push(Nvfp4ColdExpertGroup {
                    expert: target.expert_store.view_nvfp4(layer, e)?,
                    token_indices: &target.ws.moe_scratch.cold_tok_ids[off..off + (c as usize)],
                    route_weights: &target.ws.moe_scratch.cold_wts[off..off + (c as usize)],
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

/// Commits `n_valid` verified tokens to TinyLFU residency and triggers async BCS EPLB swaps.
pub(crate) fn commit_eplb_routes(
    target: &mut HybridMoeState,
    n_valid: usize,
) -> Result<(), EngineError> {
    if !target.last_verify_routes_pending {
        return Ok(());
    }
    target.last_verify_routes_pending = false;
    let num_e = target.cfg.num_experts as usize;
    if n_valid == 0 || target.hot_cap >= num_e {
        return Ok(());
    }
    let top_k = target.cfg.num_experts_per_tok as usize;
    let mut rr = Vec::with_capacity(n_valid * top_k);
    for l in 0..(target.cfg.num_hidden_layers as usize) {
        rr.clear();
        for t in 0..n_valid {
            let e = &target.last_verify_routes[l * MAX_VERIFY_M + t];
            rr.extend(
                e.ids[..e.k_eff as usize]
                    .iter()
                    .copied()
                    .filter(|&id| id >= 0 && (id as usize) < num_e),
            );
        }
        if !rr.is_empty() {
            target
                .residency
                .record_decode_round(l as u32, &rr, n_valid, top_k)?;
        }
        if target.enable_eplb && target.hot_cap > 0 {
            schedule_async_bcs_promotion(target, l, false)?;
        }
    }
    Ok(())
}

pub(crate) fn schedule_async_bcs_promotion(
    target: &mut HybridMoeState,
    layer: usize,
    wait_hot_moe: bool,
) -> Result<(), EngineError> {
    let mut decisions = Vec::new();
    target
        .residency
        .plan_rebalance(layer as u32, &mut decisions)?;
    let Some(dec) = decisions.into_iter().next() else {
        return Ok(());
    };
    flush_pending_promotions(target)?;

    let (gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b) = (
        target.lens.gu_qw,
        target.lens.gu_sc,
        target.lens.dn_qw,
        target.lens.dn_sc,
    );
    let expert_bytes = gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b;
    let gu_is_nvfp4 = target.gu_quant == ExpertQuant::Nvfp4G16;
    let dn_is_nvfp4 = target.dn_quant == ExpertQuant::Nvfp4G16;
    let gs_off_gu = expert_bytes;
    let gs_off_dn = gs_off_gu + usize::from(gu_is_nvfp4) * 8;
    let slot_row_off = gs_off_dn + usize::from(dn_is_nvfp4) * 4;
    let num_e = target.cfg.num_experts as usize;
    {
        let [gu_qw_src, gu_sc_src, dn_qw_src, dn_sc_src] = target
            .expert_store
            .view_raw_bytes(layer, dec.promote_expert as usize)?;
        let st = target.ws.h_promo_stage.as_bytes_mut();
        st[..gu_qw_b].copy_from_slice(gu_qw_src);
        st[gu_qw_b..gu_qw_b + gu_sc_b].copy_from_slice(gu_sc_src);
        st[gu_qw_b + gu_sc_b..gu_qw_b + gu_sc_b + dn_qw_b].copy_from_slice(dn_qw_src);
        st[gu_qw_b + gu_sc_b + dn_qw_b..expert_bytes].copy_from_slice(dn_sc_src);
        if gu_is_nvfp4 {
            let pair = target
                .expert_store
                .gu_global_scale_pair(layer, dec.promote_expert as usize);
            st[gs_off_gu..gs_off_gu + 8].copy_from_slice(bytemuck::cast_slice(&pair));
        }
        if dn_is_nvfp4 {
            let s2 = target
                .expert_store
                .dn_global_scale(layer, dec.promote_expert as usize);
            st[gs_off_dn..gs_off_dn + 4].copy_from_slice(&s2.to_le_bytes());
        }
        let row_base = layer * num_e;
        target.ws.h_slot_table[row_base + (dec.evict_expert as usize)] = -1;
        target.ws.h_slot_table[row_base + (dec.promote_expert as usize)] = dec.vram_slot;
        let row_bytes: &[u8] =
            bytemuck::cast_slice(&target.ws.h_slot_table[row_base..row_base + num_e]);
        st[slot_row_off..slot_row_off + num_e * 2].copy_from_slice(row_bytes);
    }

    target.residency.begin_swap(&dec)?;
    target.ws.ev_promo.reset()?;
    let slot = dec.vram_slot as usize;
    let lw = target.layers[layer];
    let copy = target.runtime.copy()?;
    let wait_ev: [&xedeek_l0::Event; 1] = [&target.ws.ev_hot_moe];
    let wait = if wait_hot_moe { &wait_ev[..] } else { &[] };
    for (dst, src_off, stride, len, is_first) in [
        (lw.hot_gu_qw, 0, gu_qw_b, gu_qw_b, true),
        (lw.hot_gu_sc, gu_qw_b, gu_sc_b, gu_sc_b, false),
        (lw.hot_dn_qw, gu_qw_b + gu_sc_b, dn_qw_b, dn_qw_b, false),
        (
            lw.hot_dn_sc,
            gu_qw_b + gu_sc_b + dn_qw_b,
            dn_sc_b,
            dn_sc_b,
            false,
        ),
    ] {
        let slab = target.weight_arena.slab_mut(dst.alloc.slab_idx)?;
        copy.copy_h2d_at(
            slab,
            dst.alloc.offset + dst.inner_off + slot * stride,
            &target.ws.h_promo_stage,
            src_off,
            len,
            None,
            if is_first { wait } else { &[] },
        )?;
    }
    if gu_is_nvfp4 {
        let slab = target.weight_arena.slab_mut(lw.hot_gu_gs.alloc.slab_idx)?;
        copy.copy_h2d_at(
            slab,
            lw.hot_gu_gs.alloc.offset + lw.hot_gu_gs.inner_off + slot * 8,
            &target.ws.h_promo_stage,
            gs_off_gu,
            8,
            None,
            &[],
        )?;
    }
    if dn_is_nvfp4 {
        let slab = target.weight_arena.slab_mut(lw.hot_dn_gs.alloc.slab_idx)?;
        copy.copy_h2d_at(
            slab,
            lw.hot_dn_gs.alloc.offset + lw.hot_dn_gs.inner_off + slot * 4,
            &target.ws.h_promo_stage,
            gs_off_dn,
            4,
            None,
            &[],
        )?;
    }
    copy.copy_h2d_at(
        &mut target.ws.d_slot_table,
        layer * num_e * 2,
        &target.ws.h_promo_stage,
        slot_row_off,
        num_e * 2,
        Some(&target.ws.ev_promo),
        &[],
    )?;
    target.pending_promo = Some(dec);
    Ok(())
}
