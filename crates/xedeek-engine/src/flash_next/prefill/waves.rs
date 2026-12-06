//! Heterogeneous 2-bank ping-pong PCIe cold-expert streaming (`HeterogeneousMakespanPlanner`)
//! overlapped concurrently with Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`.

use crate::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement,
};
use xedeek_cpu_moe::{CpuExpertPrefillGroup, CpuMoeEngine};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, ImmediateList, KernelCatalog, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{eval_cold_nvfp4_experts_f16, ExpertQuant, Nvfp4ColdExpertGroup};
use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LoadedModel};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, GpuColdEntry, MoeMetaMut, PrefillMoeScratch, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_META_GROUP_STRIDE,
};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::EngineError;

pub(super) enum MetaDst<'a> {
    DeviceBuf(&'a mut DeviceBuffer),
    ArenaSlice(DevSlice),
}

impl MetaDst<'_> {
    pub(super) fn addr(&self) -> u64 {
        match self {
            Self::DeviceBuf(b) => b.device_addr(),
            Self::ArenaSlice(s) => s.addr,
        }
    }

    pub(super) fn copy_h2d(
        &mut self,
        arena: &mut DeviceArena,
        list: &mut ImmediateList,
        src: &PinnedHostBuffer,
        len: usize,
        sig: Option<&Event>,
        wait: &[&Event],
    ) -> Result<(), EngineError> {
        match self {
            Self::DeviceBuf(b) => list
                .copy_h2d(b, src, len, sig, wait)
                .map_err(EngineError::from),
            Self::ArenaSlice(s) => s
                .copy_h2d(arena, list, src, 0, len, sig, wait)
                .map_err(EngineError::from),
        }
    }
}

pub(super) struct ColdWaveTargets<'a> {
    pub(super) total_m: usize,
    pub(super) chunk_cap: usize,
    pub(super) top_k: usize,
    pub(super) prior_wrote_initial: bool,
    pub(super) upload_x_norm: bool,
    pub(super) upload_hot_out: bool,
    pub(super) download_moe_out: bool,
    pub(super) d_x_norm: DevSlice,
    pub(super) d_moe_out: DevSlice,
    pub(super) d_pair_out: DevSlice,
    pub(super) d_meta: MetaDst<'a>,
    pub(super) max_groups: usize,
    pub(super) max_m: usize,
    pub(super) meta_bytes: usize,
    pub(super) max_wave_pairs: usize,
    pub(super) x_norm_buf: &'a PinnedHostBuffer,
    pub(super) y_cpu_buf: &'a mut PinnedHostBuffer,
    pub(super) hot_out_buf: Option<&'a mut PinnedHostBuffer>,
    pub(super) h_wave_meta: &'a mut [PinnedHostBuffer; 2],
}

fn env_gpu_min_toks() -> i32 {
    std::env::var("XEDEEK_PREFILL_GPU_MIN_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(-1)
}

/// Partitions active cold experts between GPU PCIe streaming (`1`) and CPU (`0`).
pub(super) fn partition_cold_experts(
    model: &mut LoadedModel,
    layer: usize,
    ready_gpu_us: f64,
    min_gpu_experts: usize,
) -> Result<(), EngineError> {
    let num_e = model.config.num_experts as usize;
    let expert_bytes =
        model.gu_qw_u32 * 4 + model.gu_sc_bytes + model.dn_qw_u32 * 4 + model.dn_sc_bytes;
    let stage_stride = expert_bytes
        + usize::from(model.ws.pcie_gu_gs.addr != 0) * 8
        + usize::from(model.ws.pcie_dn_gs.addr != 0) * 4;
    let sc = &mut model.moe_scratch;
    sc.gpu_cold_mask[..num_e].fill(0);

    let can_stream = model.ws.pcie_gu_qw.addr != 0
        && model.pcie_miss_cap >= 2
        && expert_bytes > 0
        && model.h_pcie_stage.len() >= model.pcie_miss_cap * stage_stride;
    let override_toks = env_gpu_min_toks();
    if !can_stream || override_toks == 0 || num_e == 0 {
        return Ok(());
    }
    if override_toks > 0 {
        for e in 0..num_e {
            if sc.cold_cnt[e] >= override_toks {
                sc.gpu_cold_mask[e] = 1;
            }
        }
        return Ok(());
    }

    let _ = layer;
    let cold_storage = ExpertStorage::PinnedHost;
    sc.works.clear();
    for e in 0..num_e {
        let c = sc.cold_cnt[e];
        if c > 0 {
            sc.works.push(ExpertWork {
                expert_id: e as u32,
                routed_tokens: c,
                packed_bytes: expert_bytes,
                storage: cold_storage,
            });
        }
    }
    if sc.works.is_empty() {
        return Ok(());
    }

    sc.placements.resize(sc.works.len(), Placement::Cpu);
    let bank_experts = (model.pcie_miss_cap / 2).max(1);
    let mut profile = DeviceTopologyProfile::a770_7500f_prefill(expert_bytes, bank_experts);
    profile.costs.cpu_kernel = CostCurve {
        intercept: 35.0,
        slope: 9.0,
        knee: 16.0,
        tail_slope: 11.0,
    };
    profile.costs.mmap_stage = CostCurve::linear(110.0);
    profile.costs.h2d = CostCurve::linear(125.0);
    profile.costs.cpu_dma_overlap = CostCurve::linear(0.15);
    HeterogeneousMakespanPlanner::plan(
        &profile,
        &sc.works,
        BranchReadyUs {
            cpu: 0.0,
            gpu: ready_gpu_us.max(0.0),
            copy: 0.0,
        },
        &mut sc.placements,
    )?;

    if sc
        .placements
        .iter()
        .filter(|&&p| p == Placement::Gpu)
        .count()
        < min_gpu_experts.max(1)
    {
        return Ok(());
    }
    for (w, &p) in sc.works.iter().zip(&sc.placements) {
        if p == Placement::Gpu {
            sc.gpu_cold_mask[w.expert_id as usize] = 1;
        }
    }
    Ok(())
}

fn build_cpu_cold_groups<'a>(
    sc: &'a PrefillMoeScratch,
    host_layer: &'a HostLayerColdExperts,
    num_e: usize,
    lens_elems: [usize; 4],
) -> Result<Vec<CpuExpertPrefillGroup<'a>>, EngineError> {
    let [gu_qw_u32, gu_sc_f16, dn_qw_u32, dn_sc_f16] = lens_elems;
    let mut groups = Vec::with_capacity(num_e);
    for e in 0..num_e {
        let c = sc.cold_cnt[e];
        if c <= 0 || sc.gpu_cold_mask[e] != 0 {
            continue;
        }
        let off = sc.cold_off[e] as usize;
        let expert = host_layer.view(e, gu_qw_u32, gu_sc_f16, dn_qw_u32, dn_sc_f16)?;
        groups.push(CpuExpertPrefillGroup {
            expert,
            token_indices: &sc.cold_tok_ids[off..off + c as usize],
            route_weights: &sc.cold_wts[off..off + c as usize],
        });
    }
    Ok(groups)
}

fn build_nvfp4_cpu_cold_groups<'a>(
    sc: &'a PrefillMoeScratch,
    host_layer: &'a HostLayerColdExperts,
    num_e: usize,
    part_bytes: [usize; 4],
    layer_gs: (&[f32], &[f32]),
) -> Result<Vec<Nvfp4ColdExpertGroup<'a>>, EngineError> {
    let [gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b] = part_bytes;
    let mut groups = Vec::with_capacity(num_e);
    for e in 0..num_e {
        let c = sc.cold_cnt[e];
        if c <= 0 || sc.gpu_cold_mask[e] != 0 {
            continue;
        }
        let off = sc.cold_off[e] as usize;
        let expert = host_layer.view_nvfp4(
            e,
            gu_qw_b / 4,
            gu_sc_b,
            dn_qw_b / 4,
            dn_sc_b,
            layer_gs.0[2 * e],
            layer_gs.0[2 * e + 1],
            layer_gs.1[e],
        )?;
        groups.push(Nvfp4ColdExpertGroup {
            expert,
            token_indices: &sc.cold_tok_ids[off..off + c as usize],
            route_weights: &sc.cold_wts[off..off + c as usize],
        });
    }
    Ok(groups)
}

#[expect(
    clippy::too_many_arguments,
    reason = "stages one 2-bank PCIe cold-expert wave plus optional NVFP4 global scales"
)]
fn stage_and_copy_wave(
    runtime: &mut L0Runtime,
    arena: &mut DeviceArena,
    h_pcie_stage: &mut PinnedHostBuffer,
    host_layer: &HostLayerColdExperts,
    pcie_slices: [DevSlice; 4],
    pcie_gs: [DevSlice; 2],
    layer_gs: (&[f32], &[f32]),
    part_bytes: [usize; 4],
    wave: &[GpuColdEntry],
    bank: usize,
    bank_experts: usize,
    ev_dma: &Event,
    ev_compute_prev: &Event,
    bank_pending: &mut bool,
) -> Result<(), EngineError> {
    if *bank_pending {
        ev_compute_prev.wait()?;
        *bank_pending = false;
    }
    let [gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b] = part_bytes;
    let has_gu_gs = pcie_gs[0].addr != 0;
    let has_dn_gs = pcie_gs[1].addr != 0;
    let expert_bytes = gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b;
    let stage_stride = expert_bytes + usize::from(has_gu_gs) * 8 + usize::from(has_dn_gs) * 4;
    let slot_base = bank * bank_experts;
    let bank_off = slot_base * stage_stride;
    let off_gu_qw = bank_off;
    let off_gu_sc = off_gu_qw + bank_experts * gu_qw_b;
    let off_dn_qw = off_gu_sc + bank_experts * gu_sc_b;
    let off_dn_sc = off_dn_qw + bank_experts * dn_qw_b;
    let off_gu_gs = off_dn_sc + bank_experts * dn_sc_b;
    let off_dn_gs = off_gu_gs + usize::from(has_gu_gs) * bank_experts * 8;

    let stage = h_pcie_stage.as_bytes_mut();
    for (i, ge) in wave.iter().enumerate() {
        let [gu_qw_raw, gu_sc_raw, dn_qw_raw, dn_sc_raw] =
            host_layer.view_raw_bytes(ge.eid, gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b)?;
        stage[off_gu_qw + i * gu_qw_b..off_gu_qw + (i + 1) * gu_qw_b].copy_from_slice(gu_qw_raw);
        stage[off_gu_sc + i * gu_sc_b..off_gu_sc + (i + 1) * gu_sc_b].copy_from_slice(gu_sc_raw);
        stage[off_dn_qw + i * dn_qw_b..off_dn_qw + (i + 1) * dn_qw_b].copy_from_slice(dn_qw_raw);
        stage[off_dn_sc + i * dn_sc_b..off_dn_sc + (i + 1) * dn_sc_b].copy_from_slice(dn_sc_raw);
        if has_gu_gs {
            let g0 = layer_gs.0[2 * ge.eid].to_le_bytes();
            let g1 = layer_gs.0[2 * ge.eid + 1].to_le_bytes();
            stage[off_gu_gs + i * 8..off_gu_gs + i * 8 + 4].copy_from_slice(&g0);
            stage[off_gu_gs + i * 8 + 4..off_gu_gs + (i + 1) * 8].copy_from_slice(&g1);
        }
        if has_dn_gs {
            let d0 = layer_gs.1[ge.eid].to_le_bytes();
            stage[off_dn_gs + i * 4..off_dn_gs + (i + 1) * 4].copy_from_slice(&d0);
        }
    }

    ev_dma.reset()?;
    let copy_list = runtime.copy()?;
    let [p_gu_qw, p_gu_sc, p_dn_qw, p_dn_sc] = pcie_slices;
    let wn = wave.len();
    p_gu_qw.offset_bytes(slot_base * gu_qw_b).copy_h2d(
        arena,
        copy_list,
        h_pcie_stage,
        off_gu_qw,
        wn * gu_qw_b,
        None,
        &[],
    )?;
    p_gu_sc.offset_bytes(slot_base * gu_sc_b).copy_h2d(
        arena,
        copy_list,
        h_pcie_stage,
        off_gu_sc,
        wn * gu_sc_b,
        None,
        &[],
    )?;
    if has_gu_gs {
        pcie_gs[0].offset_bytes(slot_base * 8).copy_h2d(
            arena,
            copy_list,
            h_pcie_stage,
            off_gu_gs,
            wn * 8,
            None,
            &[],
        )?;
    }
    p_dn_qw.offset_bytes(slot_base * dn_qw_b).copy_h2d(
        arena,
        copy_list,
        h_pcie_stage,
        off_dn_qw,
        wn * dn_qw_b,
        None,
        &[],
    )?;
    if has_dn_gs {
        pcie_gs[1].offset_bytes(slot_base * 4).copy_h2d(
            arena,
            copy_list,
            h_pcie_stage,
            off_dn_gs,
            wn * 4,
            None,
            &[],
        )?;
    }
    p_dn_sc.offset_bytes(slot_base * dn_sc_b).copy_h2d(
        arena,
        copy_list,
        h_pcie_stage,
        off_dn_sc,
        wn * dn_sc_b,
        Some(ev_dma),
        &[],
    )?;
    Ok(())
}

fn measure_wave_subrange(
    wave: &[GpuColdEntry],
    cold_tok_ids: &[usize],
    cur: &[usize],
    tok_hi: usize,
    max_pairs: usize,
    max_groups: usize,
    ends: &mut [usize],
) -> bool {
    let (mut pairs, mut groups) = (0usize, 0usize);
    for (i, ge) in wave.iter().enumerate() {
        let slice = &cold_tok_ids[ge.off + cur[i]..ge.off + ge.cnt];
        let take = slice.partition_point(|&t| t < tok_hi);
        ends[i] = cur[i] + take;
        pairs += take;
        groups += take.div_ceil(PREFILL_META_GROUP_STRIDE);
    }
    pairs <= max_pairs && groups <= max_groups
}

/// Executes concurrent CPU sparse-tail evaluation + 2-bank PCIe wave streaming (`std::thread::scope`).
#[expect(
    clippy::too_many_arguments,
    reason = "orchestrates concurrent CPU sparse-tail and 2-bank PCIe GPU wave execution"
)]
pub(super) fn run_cold_waves_core(
    cpu_engine: &CpuMoeEngine,
    catalog: &KernelCatalog,
    runtime: &mut L0Runtime,
    arena: &mut DeviceArena,
    host_layer: &HostLayerColdExperts,
    sc: &PrefillMoeScratch,
    pcie_slices: [DevSlice; 4],
    pcie_gs: [DevSlice; 2],
    layer_gs: (&[f32], &[f32]),
    d_moe_mid: DevSlice,
    h_pcie_stage: &mut PinnedHostBuffer,
    ev_dma: &[Event; 2],
    ev_wave_compute: &[Event; 2],
    ev_wave_meta: &[Event; 2],
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    part_bytes: [usize; 4],
    caps: (f32, f32),
    dims: (usize, usize, usize, usize),
    mut t: ColdWaveTargets<'_>,
) -> Result<(bool, bool), EngineError> {
    let (hidden, inter, num_e, bank_experts) = dims;
    let total_m = t.total_m;
    let is_nvfp4_cpu = gu_quant == ExpertQuant::Nvfp4G16 && dn_quant == ExpertQuant::Nvfp4G16;
    let (cpu_groups, nvfp4_groups) = if is_nvfp4_cpu {
        (
            Vec::new(),
            build_nvfp4_cpu_cold_groups(sc, host_layer, num_e, part_bytes, layer_gs)?,
        )
    } else if crate::causal_target::expert_quant_cpu_moe_fmt(gu_quant).is_some()
        && crate::causal_target::expert_quant_cpu_moe_fmt(dn_quant).is_some()
    {
        let lens_elems = [
            part_bytes[0] / 4,
            part_bytes[1] / 2,
            part_bytes[2] / 4,
            part_bytes[3] / 2,
        ];
        (
            build_cpu_cold_groups(sc, host_layer, num_e, lens_elems)?,
            Vec::new(),
        )
    } else {
        let has_any_cpu = (0..num_e).any(|e| sc.cold_cnt[e] > 0 && sc.gpu_cold_mask[e] == 0);
        if has_any_cpu {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({gu_quant:?}, {dn_quant:?})"
            )));
        }
        (Vec::new(), Vec::new())
    };
    let has_cpu = !cpu_groups.is_empty() || !nvfp4_groups.is_empty();

    if sc.gpu_cold_list.is_empty() {
        if has_cpu {
            let x_u16: &[u16] =
                bytemuck::cast_slice(&t.x_norm_buf.as_bytes()[..total_m * hidden * 2]);
            let y_u16: &mut [u16] =
                bytemuck::cast_slice_mut(&mut t.y_cpu_buf.as_bytes_mut()[..total_m * hidden * 2]);
            if is_nvfp4_cpu {
                eval_cold_nvfp4_experts_f16(
                    x_u16,
                    total_m,
                    &nvfp4_groups,
                    hidden,
                    inter,
                    caps.0,
                    caps.1,
                    y_u16,
                )?;
            } else if let (Some(gf), Some(df)) = (
                crate::causal_target::expert_quant_cpu_moe_fmt(gu_quant),
                crate::causal_target::expert_quant_cpu_moe_fmt(dn_quant),
            ) {
                cpu_engine.eval_cold_experts_prefill_f16(
                    gf,
                    df,
                    x_u16,
                    total_m,
                    &cpu_groups,
                    hidden,
                    inter,
                    y_u16,
                )?;
            }
        }
        return Ok((false, has_cpu));
    }

    let tok_step = (t.max_wave_pairs / t.top_k.max(1)).clamp(1, t.chunk_cap);
    let x_u16: &[u16] = bytemuck::cast_slice(&t.x_norm_buf.as_bytes()[..total_m * hidden * 2]);
    let y_u16: &mut [u16] =
        bytemuck::cast_slice_mut(&mut t.y_cpu_buf.as_bytes_mut()[..total_m * hidden * 2]);
    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));

    std::thread::scope(|s| {
        let cpu_handle = has_cpu.then(|| {
            s.spawn(move || -> Result<(), EngineError> {
                if is_nvfp4_cpu {
                    eval_cold_nvfp4_experts_f16(
                        x_u16,
                        total_m,
                        &nvfp4_groups,
                        hidden,
                        inter,
                        caps.0,
                        caps.1,
                        y_u16,
                    )
                } else if let (Some(gf), Some(df)) = (
                    crate::causal_target::expert_quant_cpu_moe_fmt(gu_quant),
                    crate::causal_target::expert_quant_cpu_moe_fmt(dn_quant),
                ) {
                    cpu_engine
                        .eval_cold_experts_prefill_f16(
                            gf,
                            df,
                            x_u16,
                            total_m,
                            &cpu_groups,
                            hidden,
                            inter,
                            y_u16,
                        )
                        .map_err(EngineError::from)
                } else {
                    Ok(())
                }
            })
        });

        gpu_res = (|| -> Result<(), EngineError> {
            if t.upload_x_norm || t.upload_hot_out {
                let cl = runtime.compute()?;
                if t.upload_x_norm {
                    t.d_x_norm.copy_h2d(
                        arena,
                        cl,
                        t.x_norm_buf,
                        0,
                        total_m * hidden * 2,
                        None,
                        &[],
                    )?;
                }
                if t.upload_hot_out {
                    if let Some(ref hb) = t.hot_out_buf {
                        t.d_moe_out
                            .copy_h2d(arena, cl, hb, 0, total_m * hidden * 2, None, &[])?;
                    }
                }
            }
            let (mut pcie_used, mut meta_used, mut meta_cursor) =
                ([false, false], [false, false], 0usize);

            for (w, wave) in sc.gpu_cold_list.chunks(bank_experts).enumerate() {
                let pbank = w & 1;
                let mut p_pend = pcie_used[pbank];
                stage_and_copy_wave(
                    runtime,
                    arena,
                    h_pcie_stage,
                    host_layer,
                    pcie_slices,
                    pcie_gs,
                    layer_gs,
                    part_bytes,
                    wave,
                    pbank,
                    bank_experts,
                    &ev_dma[pbank],
                    &ev_wave_compute[pbank],
                    &mut p_pend,
                )?;

                let (mut cur, mut next_cur) = (vec![0usize; wave.len()], vec![0usize; wave.len()]);
                let (prior_wrote, mut need_dma_dep, mut tok_lo) =
                    (w > 0 || t.prior_wrote_initial, true, 0usize);

                while tok_lo < total_m {
                    let mut tok_hi = total_m;
                    if !measure_wave_subrange(
                        wave,
                        &sc.cold_tok_ids,
                        &cur,
                        tok_hi,
                        t.max_wave_pairs,
                        t.max_groups,
                        &mut next_cur,
                    ) {
                        let mut lo_hi = (tok_lo + tok_step).min(total_m);
                        let mut cand = vec![0usize; wave.len()];
                        if !measure_wave_subrange(
                            wave,
                            &sc.cold_tok_ids,
                            &cur,
                            lo_hi,
                            t.max_wave_pairs,
                            t.max_groups,
                            &mut cand,
                        ) {
                            lo_hi = tok_lo + 1;
                            let _ = measure_wave_subrange(
                                wave,
                                &sc.cold_tok_ids,
                                &cur,
                                lo_hi,
                                t.max_wave_pairs,
                                t.max_groups,
                                &mut cand,
                            );
                        }
                        tok_hi = lo_hi;
                        next_cur.copy_from_slice(&cand);
                        while tok_hi < total_m {
                            let try_hi = (tok_hi + tok_step).min(total_m);
                            if !measure_wave_subrange(
                                wave,
                                &sc.cold_tok_ids,
                                &cur,
                                try_hi,
                                t.max_wave_pairs,
                                t.max_groups,
                                &mut cand,
                            ) {
                                break;
                            }
                            tok_hi = try_hi;
                            next_cur.copy_from_slice(&cand);
                        }
                    }

                    let (sub_m, mbank) = (tok_hi - tok_lo, meta_cursor & 1);
                    meta_cursor += 1;
                    if meta_used[mbank] {
                        ev_wave_meta[mbank].wait()?;
                    }

                    let (mut w_groups, mut w_pairs) = (0usize, 0i32);
                    {
                        let meta = MoeMetaMut::from_bytes_mut(
                            &mut t.h_wave_meta[mbank].as_bytes_mut()[..t.meta_bytes],
                            t.max_groups,
                            t.max_m,
                            sub_m,
                        );
                        for (i, ge) in wave.iter().enumerate() {
                            let (slot, p_beg, p_end) =
                                ((pbank * bank_experts + i) as i32, cur[i], next_cur[i]);
                            for p in (p_beg..p_end).step_by(PREFILL_META_GROUP_STRIDE) {
                                let g_cnt = (p_end - p).min(PREFILL_META_GROUP_STRIDE);
                                meta.group_slots[w_groups] = slot;
                                meta.group_tok_cnt[w_groups] = g_cnt as i32;
                                let g_base = w_groups * PREFILL_META_GROUP_STRIDE;
                                for r in 0..g_cnt {
                                    let idx = ge.off + p + r;
                                    let rel_tok = sc.cold_tok_ids[idx] - tok_lo;
                                    let pid = w_pairs;
                                    w_pairs += 1;
                                    meta.group_tok_ids[g_base + r] = rel_tok as i32;
                                    meta.group_pair_ids[g_base + r] = pid;
                                    meta.group_tok_wts[g_base + r] = sc.cold_wts[idx];
                                    let th = meta.tok_hot_cnt[rel_tok] as usize;
                                    meta.tok_hot_pair_ids[rel_tok * MAX_ROUTED_EXPERTS_CAP + th] =
                                        pid;
                                    meta.tok_hot_cnt[rel_tok] = (th + 1) as i32;
                                }
                                w_groups += 1;
                            }
                            cur[i] = p_end;
                        }
                    }

                    let cl = runtime.compute()?;
                    let (y_dst, x_src) = (
                        t.d_moe_out.offset_bytes(tok_lo * hidden * 2),
                        t.d_x_norm.offset_bytes(tok_lo * hidden * 2),
                    );
                    let dep: &[&Event] = if need_dma_dep { &[&ev_dma[pbank]] } else { &[] };
                    need_dma_dep = false;

                    if w_groups == 0 {
                        if !prior_wrote {
                            cl.fill_zero_at(
                                arena.slab_mut(y_dst.alloc.slab_idx)?,
                                y_dst.alloc.offset + y_dst.inner_off,
                                sub_m * hidden * 2,
                                None,
                                dep,
                            )?;
                        } else if !dep.is_empty() {
                            cl.barrier(None, dep)?;
                        }
                    } else {
                        ev_wave_meta[mbank].reset()?;
                        t.d_meta.copy_h2d(
                            arena,
                            cl,
                            &t.h_wave_meta[mbank],
                            t.meta_bytes,
                            Some(&ev_wave_meta[mbank]),
                            dep,
                        )?;
                        meta_used[mbank] = true;
                        let addrs = moe_meta_addrs(t.d_meta.addr(), t.max_groups, t.max_m);
                        dispatch_moe_gu_grouped(
                            catalog,
                            cl,
                            gu_quant,
                            x_src.addr,
                            pcie_slices[0].addr,
                            pcie_slices[1].addr,
                            pcie_gs[0].addr,
                            addrs.slots,
                            addrs.cnt,
                            addrs.tids,
                            addrs.pids,
                            d_moe_mid.addr,
                            w_groups as i32,
                            inter as i32,
                            hidden as i32,
                            caps.0,
                            caps.1,
                        )?;
                        dispatch_moe_dn_grouped(
                            catalog,
                            cl,
                            dn_quant,
                            d_moe_mid.addr,
                            pcie_slices[2].addr,
                            pcie_slices[3].addr,
                            pcie_gs[1].addr,
                            addrs.slots,
                            addrs.cnt,
                            addrs.pids,
                            addrs.wts,
                            addrs.hcnt,
                            addrs.hpids,
                            t.d_pair_out.addr,
                            y_dst.addr,
                            sub_m as i32,
                            MAX_ROUTED_EXPERTS_CAP as i32,
                            w_groups as i32,
                            hidden as i32,
                            inter as i32,
                            prior_wrote.then_some(y_dst.addr),
                        )?;
                    }
                    tok_lo = tok_hi;
                }
                ev_wave_compute[pbank].reset()?;
                runtime
                    .compute()?
                    .barrier(Some(&ev_wave_compute[pbank]), &[])?;
                pcie_used[pbank] = true;
            }
            if t.download_moe_out {
                if let Some(hb) = t.hot_out_buf {
                    let cl = runtime.compute()?;
                    t.d_moe_out
                        .copy_d2h(arena, cl, hb, 0, total_m * hidden * 2, None, &[])?;
                    cl.synchronize()?;
                }
            }
            for b in 0..2 {
                if meta_used[b] {
                    ev_wave_meta[b].wait()?;
                }
            }
            Ok(())
        })();

        if let Some(ch) = cpu_handle {
            cpu_res = ch
                .join()
                .unwrap_or_else(|_| Err(EngineError::Runtime("cpu cold worker panicked".into())));
        }
    });

    gpu_res?;
    cpu_res?;
    Ok((true, has_cpu))
}
