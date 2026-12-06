//! Heterogeneous chunked prefill MoE dispatch (`M <= 512`) with zero-alloc CSR routing,
//! shared router/hot-MoE helpers for `LBL`, and 2-bank PCIe cold-expert wave streaming.

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceBuffer, ImmediateList, KernelCatalog};

use super::waves::{partition_cold_experts, run_cold_waves_core, ColdWaveTargets, MetaDst};
use crate::causal_target::ExpertQuant;
use crate::flash_next::kernels::{moe_router_512_topk, moe_router_512_topk_prefill};
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel, WorkspaceSlices};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, routed_pack_slices, GpuColdEntry, MoeMetaMut, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::flash_next::prefill::inject_mlp_hc;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped, dispatch_shared_gu_silu};
use crate::EngineError;

/// Tight pigeonhole upper bound on 8-token MoE groups when routing `m` tokens across
/// `num_experts` with `top_k` selections per token:
/// `sum_e ceil(c_e / 8) <= floor((7 * min(num_experts, m * top_k) + m * top_k) / 8)`.
#[must_use]
pub(crate) fn resident_prefill_max_groups(m: usize, top_k: usize, num_experts: usize) -> usize {
    let total_pairs = m.saturating_mul(top_k);
    if total_pairs == 0 || num_experts == 0 {
        return 0;
    }
    let active_e = num_experts.min(total_pairs);
    ((7 * active_e + total_pairs) / PREFILL_META_GROUP_STRIDE).clamp(1, PREFILL_META_MAX_GROUPS)
}

/// Enqueues chunk-batched `moe_router_512_topk_prefill` (2 launches total for `m > 8`)
/// or `moe_router_512_topk` (`m <= 8`).
fn launch_router_only(model: &mut LoadedModel, layer: usize, m: usize) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[layer];
    let hidden = model.config.hidden_size as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as i32;
    let has_shared = dl.shared_gu_w.addr != 0;
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let base_ids = model.d_prefill_routed_pack.device_addr();
    let base_wts = base_ids + ((PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64);
    let base_keff = base_wts + ((PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64);

    let list = model.runtime.compute()?;
    if m > 8 && m <= PREFILL_CHUNK_M {
        moe_router_512_topk_prefill(
            &model.catalog,
            list,
            model.ws.norm.addr,
            dl.router_w.addr,
            dl.router_bias.opt_addr(),
            model.ws.router_logits.addr,
            base_ids,
            base_wts,
            Some(base_keff),
            num_e,
            hidden as i32,
            top_k as i32,
            model.config.router_use_sigmoid,
            model.config.norm_topk_prob,
            model.config.route_scale,
            1.0,
            top_k as i32,
            dl.shared_gate_w.opt_addr(),
            Some(mlp_post),
            has_shared.then_some(model.ws.shared_hc_post.addr),
            m as i32,
            !dl.mlp_dhc.active,
        )?;
        return Ok(());
    }
    let mut sub_off = 0usize;
    while sub_off < m {
        let sub_m = (m - sub_off).min(8);
        let post_dev = if dl.mlp_dhc.active {
            mlp_post + ((sub_off * 4 * 4) as u64)
        } else {
            mlp_post
        };
        moe_router_512_topk(
            &model.catalog,
            list,
            model.ws.norm.offset_bytes(sub_off * hidden * 2).addr,
            dl.router_w.addr,
            dl.router_bias.opt_addr(),
            model.ws.router_logits.addr,
            base_ids + ((sub_off * top_k * 4) as u64),
            base_wts + ((sub_off * top_k * 4) as u64),
            Some(base_keff + ((sub_off * 4) as u64)),
            num_e,
            hidden as i32,
            top_k as i32,
            model.config.router_use_sigmoid,
            model.config.norm_topk_prob,
            model.config.route_scale,
            1.0,
            top_k as i32,
            dl.shared_gate_w.opt_addr(),
            Some(post_dev),
            has_shared.then_some(model.ws.shared_hc_post.offset_bytes(sub_off * 4 * 4).addr),
            sub_m as i32,
            !dl.mlp_dhc.active,
        )?;
        sub_off += sub_m;
    }
    Ok(())
}

/// Enqueues optional `shared_expert` MLP for `m <= 512` tokens.
fn launch_shared_only(model: &mut LoadedModel, layer: usize, m: usize) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    if dl.shared_gu_w.addr == 0 {
        return Ok(());
    }
    let hidden = model.config.hidden_size as i32;
    let sh_inter = model.config.shared_inter.max(128) as i32;
    let list = model.runtime.compute()?;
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
        m as i32,
        sh_inter,
        hidden,
    )?;
    dl.shared_dn.linear_f16(
        &model.catalog,
        list,
        model.ws.shared_mid.addr,
        model.ws.shared_out.addr,
        m as i32,
    )?;
    Ok(())
}

/// Enqueues `moe_router_512_topk` tiles + optional `shared_expert` for `m <= 512` tokens.
pub(crate) fn launch_router_and_shared(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
) -> Result<(), EngineError> {
    launch_router_only(model, layer, m)?;
    launch_shared_only(model, layer, m)
}

/// Launches grouped GPU hot MoE for `m <= 512` tokens using `d_prefill_moe_meta`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors grouped hot MoE launch operands for prefill and LBL"
)]
pub(crate) fn launch_hot_moe_chunk(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    dl: &LayerDeviceWeights,
    ws: &WorkspaceSlices,
    d_meta: &DeviceBuffer,
    cfg: &ModelConfig,
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    m: usize,
    num_groups: usize,
) -> Result<(), EngineError> {
    let (hidden, inter) = (cfg.hidden_size as i32, cfg.moe_intermediate_size as i32);
    let addrs = moe_meta_addrs(
        d_meta.device_addr(),
        PREFILL_META_MAX_GROUPS,
        PREFILL_CHUNK_M,
    );
    dispatch_moe_gu_grouped(
        catalog,
        list,
        gu_quant,
        ws.norm.addr,
        dl.hot_gu_qw.addr,
        dl.hot_gu_sc.addr,
        dl.hot_gu_gs.addr,
        addrs.slots,
        addrs.cnt,
        addrs.tids,
        addrs.pids,
        ws.moe_mid.addr,
        num_groups as i32,
        inter,
        hidden,
        cfg.swiglu_gate_cap,
        cfg.swiglu_up_cap,
    )?;
    dispatch_moe_dn_grouped(
        catalog,
        list,
        dn_quant,
        ws.moe_mid.addr,
        dl.hot_dn_qw.addr,
        dl.hot_dn_sc.addr,
        dl.hot_dn_gs.addr,
        addrs.slots,
        addrs.cnt,
        addrs.pids,
        addrs.wts,
        addrs.hcnt,
        addrs.hpids,
        ws.moe_pair_out.addr,
        ws.moe_out.addr,
        m as i32,
        MAX_ROUTED_EXPERTS_CAP as i32,
        num_groups as i32,
        hidden,
        inter,
        None,
    )?;
    Ok(())
}

pub(crate) fn run_moe_prefill(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[layer];
    let hidden = model.config.hidden_size as usize;
    let inter = model.config.moe_intermediate_size as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let lcap = model.layer_hot_caps[layer];
    let mlp_post = if dl.mlp_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };

    // Zero-sync full-resident fast path: when all experts for this layer are VRAM-resident
    // (0 cold experts), build `PrefillMoeMeta` on GPU directly from router outputs and launch
    // grouped hot MoE with zero D2H copies, zero `ev_route.wait()`, and zero H2D copies.
    if (lcap as usize) >= num_e
        && m <= PREFILL_CHUNK_M
        && num_e <= 512
        && top_k <= MAX_ROUTED_EXPERTS_CAP
    {
        let max_groups = resident_prefill_max_groups(m, top_k, num_e);
        if max_groups > 0 {
            launch_router_only(model, layer, m)?;
            launch_shared_only(model, layer, m)?;
            let base_ids = model.d_prefill_routed_pack.device_addr();
            let base_wts = base_ids + ((PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64);
            let base_keff = base_wts + ((PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64);
            let d_slot_row = model.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
            let addrs = moe_meta_addrs(
                model.d_prefill_moe_meta.device_addr(),
                PREFILL_META_MAX_GROUPS,
                PREFILL_CHUNK_M,
            );
            let list = model.runtime.compute()?;
            xedeek_l0::MoeKernels::new(&model.catalog).moe_build_prefill_hot_meta_dev(
                list,
                base_ids,
                base_wts,
                Some(base_keff),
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
            launch_hot_moe_chunk(
                &model.catalog,
                list,
                dl,
                &model.ws,
                &model.d_prefill_moe_meta,
                &model.config,
                model.gu_quant,
                model.dn_quant,
                m,
                max_groups,
            )?;
            return inject_mlp_hc(model, layer, m, true, false, mlp_post);
        }
    }

    launch_router_only(model, layer, m)?;
    let list = model.runtime.compute()?;
    model.ev_route.reset()?;
    model.ws.norm.copy_d2h(
        &model.workspace_arena,
        list,
        &mut model.h_x_norm,
        0,
        m * hidden * 2,
        None,
        &[],
    )?;
    list.copy_d2h(
        &mut model.h_prefill_routed_pack,
        &model.d_prefill_routed_pack,
        SIZEOF_PREFILL_ROUTED_PACK,
        Some(&model.ev_route),
        &[],
    )?;
    launch_shared_only(model, layer, m)?;
    model.ev_route.wait()?;

    let num_groups = {
        let (ids, wts, keff) = routed_pack_slices(
            &model.h_prefill_routed_pack.as_bytes()[..SIZEOF_PREFILL_ROUTED_PACK],
        );
        let sc = &mut model.moe_scratch;
        let slot_row = &model.h_slot_table[layer * num_e..(layer + 1) * num_e];
        let meta = MoeMetaMut::from_bytes_mut(
            &mut model.h_prefill_moe_meta.as_bytes_mut()[..SIZEOF_PREFILL_MOE_META],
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
            model.residency.record_prefill_token(
                layer as u32,
                &ids[row..row + k_eff],
                top_k as u32,
            )?;
            for j in 0..k_eff {
                let eid = ids[row + j];
                if eid < 0 || eid >= num_e as i32 {
                    continue;
                }
                let (eu, wt) = (eid as usize, wts[row + j]);
                let slot = if lcap > 0 { slot_row[eu] } else { -1 };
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

    partition_cold_experts(model, layer, (num_groups as f64) * 1.5, 1)?;
    {
        let sc = &mut model.moe_scratch;
        sc.gpu_cold_list.clear();
        for e in 0..num_e {
            let c = sc.cold_cnt[e];
            if c > 0 && sc.gpu_cold_mask[e] != 0 {
                sc.gpu_cold_list.push(GpuColdEntry {
                    eid: e,
                    off: sc.cold_off[e] as usize,
                    cnt: c as usize,
                });
            }
        }
    }

    let mut gpu_wrote_out = false;
    if num_groups > 0 {
        let list = model.runtime.compute()?;
        list.copy_h2d(
            &mut model.d_prefill_moe_meta,
            &model.h_prefill_moe_meta,
            SIZEOF_PREFILL_MOE_META,
            None,
            &[],
        )?;
        launch_hot_moe_chunk(
            &model.catalog,
            list,
            dl,
            &model.ws,
            &model.d_prefill_moe_meta,
            &model.config,
            model.gu_quant,
            model.dn_quant,
            m,
            num_groups,
        )?;
        gpu_wrote_out = true;
    }

    let (gpu_cold_wrote, has_cpu) = run_cold_waves_core(
        &model.cpu_engine,
        &model.catalog,
        &mut model.runtime,
        &mut model.workspace_arena,
        &model.host_layers[layer],
        &model.moe_scratch,
        [
            model.ws.pcie_gu_qw,
            model.ws.pcie_gu_sc,
            model.ws.pcie_dn_qw,
            model.ws.pcie_dn_sc,
        ],
        [model.ws.pcie_gu_gs, model.ws.pcie_dn_gs],
        (
            &model.layer_experts_gu_gs[layer],
            &model.layer_experts_dn_gs[layer],
        ),
        model.ws.moe_mid,
        &mut model.h_pcie_stage,
        &model.ev_dma,
        &model.ev_wave_compute,
        &model.ev_wave_meta,
        model.gu_quant,
        model.dn_quant,
        [
            model.gu_qw_u32 * 4,
            model.gu_sc_bytes,
            model.dn_qw_u32 * 4,
            model.dn_sc_bytes,
        ],
        (model.config.swiglu_gate_cap, model.config.swiglu_up_cap),
        (hidden, inter, num_e, (model.pcie_miss_cap / 2).max(1)),
        ColdWaveTargets {
            total_m: m,
            chunk_cap: PREFILL_CHUNK_M,
            top_k,
            prior_wrote_initial: gpu_wrote_out,
            upload_x_norm: false,
            upload_hot_out: false,
            download_moe_out: false,
            d_x_norm: model.ws.norm,
            d_moe_out: model.ws.moe_out,
            d_pair_out: model.ws.moe_pair_out,
            d_meta: MetaDst::DeviceBuf(&mut model.d_prefill_moe_meta),
            max_groups: PREFILL_META_MAX_GROUPS,
            max_m: PREFILL_CHUNK_M,
            meta_bytes: SIZEOF_PREFILL_MOE_META,
            max_wave_pairs: usize::MAX,
            x_norm_buf: &model.h_x_norm,
            y_cpu_buf: &mut model.h_y_cpu,
            hot_out_buf: None,
            h_wave_meta: &mut model.h_wave_meta,
        },
    )?;
    gpu_wrote_out |= gpu_cold_wrote;

    let list = model.runtime.compute()?;
    let y_cpu_add = if has_cpu {
        if gpu_wrote_out {
            model.ws.y_cpu.copy_h2d(
                &mut model.workspace_arena,
                list,
                &model.h_y_cpu,
                0,
                m * hidden * 2,
                None,
                &[],
            )?;
            true
        } else {
            model.ws.moe_out.copy_h2d(
                &mut model.workspace_arena,
                list,
                &model.h_y_cpu,
                0,
                m * hidden * 2,
                None,
                &[],
            )?;
            false
        }
    } else {
        if !gpu_wrote_out {
            list.fill_zero_at(
                model
                    .workspace_arena
                    .slab_mut(model.ws.moe_out.alloc.slab_idx)?,
                model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off,
                m * hidden * 2,
                None,
                &[],
            )?;
        }
        false
    };

    inject_mlp_hc(model, layer, m, true, y_cpu_add, mlp_post)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prefill::should_use_lbl_window;

    #[test]
    fn resident_prefill_max_groups_matches_exact_pigeonhole_bounds() {
        // Qwen4-35B-A3B: M=512, top_k=8, E=256 -> (7*256 + 4096)/8 = 736 groups.
        assert_eq!(resident_prefill_max_groups(512, 8, 256), 736);
        // Small chunk where m*top_k < E: M=8, top_k=8, E=256 -> active_e=64 -> 64 groups.
        assert_eq!(resident_prefill_max_groups(8, 8, 256), 64);
        // Single token: M=1, top_k=8, E=256 -> 8 groups.
        assert_eq!(resident_prefill_max_groups(1, 8, 256), 8);
        // Large E=512, M=512, top_k=8 -> (7*512 + 4096)/8 = 960 <= PREFILL_META_MAX_GROUPS.
        assert_eq!(resident_prefill_max_groups(512, 8, 512), 960);
        assert_eq!(resident_prefill_max_groups(0, 8, 256), 0);
    }

    #[test]
    fn should_use_lbl_window_skips_full_resident_and_preserves_cold_expert_lbl() {
        // Full-resident model skips LBL even for long prompts.
        assert!(!should_use_lbl_window(4096, 512, 4096, true));
        // Cold-expert model enables LBL when seg_rem > 512 and max_lbl_w > chunk_cap.
        assert!(should_use_lbl_window(4096, 512, 4096, false));
        // Short prompt <= PREFILL_CHUNK_M always uses chunked prefill.
        assert!(!should_use_lbl_window(512, 512, 4096, false));
        assert!(!should_use_lbl_window(4096, 512, 512, false));
    }
}
