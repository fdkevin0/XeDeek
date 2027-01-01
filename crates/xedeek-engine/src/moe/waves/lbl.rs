//! Phase B of Layer-by-Layer (LBL) prefill: hot GPU chunk dispatch followed by
//! window-wide 2-bank PCIe cold waves overlapped with CPU sparse-tail compute.

use std::collections::BTreeMap;

use bytemuck::cast_slice;
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::DeviceBuffer;

use crate::moe::cold::HotExpertSlices;
use crate::moe::kernels::dispatch_grouped_moe_pair;
use crate::moe::loader::OwnedLayerExperts;
use crate::moe::meta::{record_prefill_rows, GroupedHotMeta};
use crate::moe::packs::{
    LBL_META_MAX_GROUPS, PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS,
    SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::moe::plan::{
    plan_moe_step, plan_pcie_waves, ColdCpuWorkItem, ColdPlanMode, HotPlanMode, MoeRoutes,
    MoeStepConfig, ResidencySnapshot, WavePlanConfig,
};
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

use super::runner::run_cold_waves;
use super::staging::{
    align256, read_prefill_gpu_min_toks_env, ColdWaveEnv, ColdWaveMode, LblHostWorkspace, NO_WAIT,
};

fn lbl_wave_plan_config(
    env: &ColdWaveEnv<'_, '_>,
    win_m: usize,
    cap: usize,
    any_hot: bool,
) -> WavePlanConfig {
    let (h, tk) = (env.spec.hidden, env.top_k);
    let (io_b, base) = (align256(win_m * h * 2), env.io.moe_pair_out);
    let in_xhc = env.io.x_hc.alloc_bytes() >= SIZEOF_LBL_MOE_WAVE_META;
    let off_p = 2 * io_b + usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
    let mut mwp = (cap * tk)
        .min((base.alloc_bytes() - off_p) / (h * 2))
        .min(LBL_META_MAX_GROUPS * PREFILL_META_GROUP_STRIDE);
    if mwp >= 16 {
        mwp &= !7;
    }
    let io_us = (2.0 + f64::from(u8::from(any_hot))) * ((win_m * h * 2) as f64) / 22950.0;
    WavePlanConfig {
        expert_bytes: env.lens.total_bytes(),
        pcie_miss_cap: env.pk.pcie_miss_cap,
        can_stream: env.can_stream_waves(),
        ready_gpu_us: Some(io_us),
        min_gpu_experts: (env.pk.pcie_miss_cap / 2).max(1),
        override_min_toks: read_prefill_gpu_min_toks_env(),
        wave_max_pairs: mwp,
        wave_max_groups: LBL_META_MAX_GROUPS,
        wave_tok_step: (mwp / tk.max(1)).clamp(1, cap),
    }
}

fn submit_lbl_hot_chunk(
    env: &mut ColdWaveEnv<'_, '_>,
    hot: &HotExpertSlices,
    d_pref_meta: &mut DeviceBuffer,
    lbl_ws: &mut LblHostWorkspace,
    (co, cm, hbank, ng): (usize, usize, usize, usize),
) -> Result<(), EngineError> {
    let h = env.spec.hidden;
    let (xoff, xlen) = (co * 2 * h, cm * 2 * h);
    lbl_ws.hot_meta_ev[hbank].reset()?;
    env.gpu.h2d(env.io.norm, &lbl_ws.x_norm, xoff, xlen)?;
    let cl = env.gpu.runtime.compute()?;
    cl.copy_h2d(
        d_pref_meta,
        &lbl_ws.h_hot_meta[hbank],
        SIZEOF_PREFILL_MOE_META,
        Some(&lbl_ws.hot_meta_ev[hbank]),
        NO_WAIT,
    )?;
    let meta = GroupedHotMeta::from_prefill_base(
        d_pref_meta.device_addr(),
        PREFILL_META_MAX_GROUPS,
        PREFILL_CHUNK_M,
        ng,
    );
    let d = env
        .spec
        .grouped_dispatch(hot.addrs(), meta, env.io.grouped_io(), cm);
    dispatch_grouped_moe_pair(env.gpu.catalog, cl, &d, None)?;
    env.gpu
        .d2h(env.io.moe_out, &mut lbl_ws.hot_out, xoff, xlen, None)
}

/// Phase B of Layer-by-Layer prefill: plans and executes hot GPU experts chunk-by-chunk across the
/// window, then plans and overlaps 2-bank PCIe cold waves with Zen 4 CPU sparse tail execution.
#[expect(
    clippy::too_many_arguments,
    reason = "runs hot GPU grouped MoE per LBL chunk followed by concurrent PCIe/CPU cold waves"
)]
pub(crate) fn lbl_phase_b(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    residency: &mut ExpertResidencyTracker,
    slot_row: &[i16],
    d_pref_meta: &mut DeviceBuffer,
    (hot, owned): (HotExpertSlices, Option<&OwnedLayerExperts>),
    lbl_ws: &mut LblHostWorkspace,
    (layer, lcap, win_m, cap, chunks): (usize, usize, usize, usize, usize),
) -> Result<(bool, bool), EngineError> {
    let (tk, num_e) = (env.top_k, env.num_experts);
    let can_hot = lcap > 0 && hot.gu_qw.addr() != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);
    let mut window_cold: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let snap = ResidencySnapshot::new(layer, num_e, if can_hot { lcap } else { 0 }, slot_row);
    let chunk_cfg = MoeStepConfig {
        hot_mode: if can_hot {
            HotPlanMode::PrefillStride8 {
                max_groups: PREFILL_META_MAX_GROUPS,
            }
        } else {
            HotPlanMode::DeviceBuilt
        },
        cold_mode: ColdPlanMode::MultiTokenCsr(None),
        strict_bounds: false,
    };
    for c in 0..chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm, hbank) = (c * cap, (win_m - c * cap).min(cap), hm_cur & 1);
        if can_hot && hm_used[hbank] {
            lbl_ws.hot_meta_ev[hbank].wait()?;
            hm_used[hbank] = false;
        }
        let ids_all: &[i32] = cast_slice(&lbl_ws.routed_ids.as_bytes()[..win_m * tk * 4]);
        let wts_all: &[f32] = cast_slice(&lbl_ws.routed_wts.as_bytes()[..win_m * tk * 4]);
        let keff_all: &[i32] = cast_slice(&lbl_ws.routed_keff.as_bytes()[..win_m * 4]);
        let (c_ids, c_wts, c_keff) = (
            &ids_all[co * tk..(co + cm) * tk],
            &wts_all[co * tk..(co + cm) * tk],
            &keff_all[co..co + cm],
        );
        record_prefill_rows(residency, layer, cm, tk, c_ids, Some(c_keff))?;
        let plan = plan_moe_step(
            MoeRoutes {
                m: cm,
                top_k: tk,
                ids: c_ids,
                wts: c_wts,
                k_eff: Some(c_keff),
            },
            snap,
            0,
            chunk_cfg,
        )?;
        for item in plan.cold_cpu {
            let entry = window_cold.entry(item.expert_id).or_default();
            entry
                .0
                .extend(item.token_indices.into_iter().map(|t| co + t));
            entry.1.extend(item.route_weights);
        }
        let ng = if can_hot {
            plan.hot_gpu
                .encode_prefill_meta(lbl_ws.h_hot_meta[hbank].as_bytes_mut(), cm)
        } else {
            0
        };
        if ng == 0 {
            continue;
        }
        hm_cur += 1;
        submit_lbl_hot_chunk(env, &hot, d_pref_meta, lbl_ws, (co, cm, hbank, ng))?;
        hm_used[hbank] = true;
        lbl_ws.chunk_has_hot[c] = true;
        any_hot = true;
    }
    let window_items: Vec<ColdCpuWorkItem> = window_cold
        .into_iter()
        .map(
            |(expert_id, (token_indices, route_weights))| ColdCpuWorkItem {
                expert_id,
                token_indices,
                route_weights,
            },
        )
        .collect();
    let wave_cfg = lbl_wave_plan_config(env, win_m, cap, any_hot);
    let (schedule, cpu_tail) = plan_pcie_waves(
        window_items,
        win_m,
        any_hot,
        wave_cfg,
        residency.non_promotable_slice(layer as u32),
    )?;
    let mode = ColdWaveMode::Lbl {
        lbl_ws,
        win_m,
        cap,
        chunks,
        any_hot,
    };
    let res = run_cold_waves(env, cpu_engine, owned, &schedule, &cpu_tail, mode)?;
    for (u, ev) in hm_used.into_iter().zip(&lbl_ws.hot_meta_ev) {
        if u {
            ev.wait()?;
        }
    }
    Ok(res)
}
