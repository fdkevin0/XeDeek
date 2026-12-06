//! Heterogeneous CPU/GPU MoE wave makespan optimizer.

use crate::policy::error::PolicyError;
use crate::policy::makespan::profile::{
    BranchReadyUs, DeviceTopologyProfile, ExpertStorage, ExpertWork, Placement, StageCalibration,
    TopologyMemory,
};

/// Optimal CPU/GPU expert wave makespan planner via density-ordered prefix cuts.
pub struct HeterogeneousMakespanPlanner;

#[derive(Clone, Copy)]
struct Group {
    cpu: f64,
    gpu: f64,
    stage: f64,
    dma: f64,
    density: f64,
    streamed: bool,
    gpu_from: usize,
}

#[derive(Clone, Copy)]
struct Load {
    cpu_count: usize,
    gpu_count: usize,
    stream_count: usize,
    cpu: f64,
    gpu: f64,
    direct_gpu: f64,
    dma: f64,
    traffic: f64,
    first_gpu_access: f64,
}

struct PlanContext<'a> {
    p: &'a DeviceTopologyProfile,
    work: &'a [ExpertWork],
    ready: BranchReadyUs,
    bank_bytes: usize,
}

impl HeterogeneousMakespanPlanner {
    /// Computes optimal CPU/GPU [`Placement`] assignments and predicted makespan (us).
    pub fn plan(
        p: &DeviceTopologyProfile,
        work: &[ExpertWork],
        ready: BranchReadyUs,
        output: &mut [Placement],
    ) -> Result<f64, PolicyError> {
        if output.len() != work.len()
            || ready.cpu < 0.0
            || ready.gpu < 0.0
            || ready.copy < 0.0
            || !ready.cpu.is_finite()
            || !ready.gpu.is_finite()
            || !ready.copy.is_finite()
            || (p.memory == TopologyMemory::Shared
                && (!p.costs.shared_bytes_per_us.is_finite() || p.costs.shared_bytes_per_us <= 0.0))
        {
            return Err(PolicyError::InvalidArgument(
                "invalid makespan planner inputs",
            ));
        }

        let bank_bytes = p.staging_bank_bytes.min(p.usable_device_bytes);
        let banks = p
            .usable_device_bytes
            .checked_div(bank_bytes)
            .map_or(0, |cap| p.staging_banks.min(cap));

        let mut baseline = Load {
            cpu_count: 0,
            gpu_count: 0,
            stream_count: 0,
            cpu: 0.0,
            gpu: 0.0,
            direct_gpu: 0.0,
            dma: 0.0,
            traffic: 0.0,
            first_gpu_access: f64::INFINITY,
        };
        let mut groups = Vec::with_capacity(work.len());
        let mut order = Vec::with_capacity(work.len());

        for (idx, e) in work.iter().enumerate() {
            if e.routed_tokens < 0 || (e.routed_tokens > 0 && e.packed_bytes == 0) {
                return Err(PolicyError::InvalidArgument(
                    "invalid active expert size or token count",
                ));
            }
            let mapped = e.storage == ExpertStorage::MappedHost;
            let streamed = mapped || e.storage == ExpertStorage::PinnedHost;
            let size = (e.packed_bytes as f64) / (StageCalibration::REFERENCE_BYTES as f64);
            let mut g = Group {
                cpu: p.costs.cpu_kernel.eval(f64::from(e.routed_tokens)) * size,
                gpu: p.costs.gpu_kernel.eval(f64::from(e.routed_tokens)) * size,
                stage: if mapped {
                    p.costs.mmap_stage.eval(size)
                } else {
                    0.0
                },
                dma: if streamed {
                    p.costs.h2d.eval(size)
                } else {
                    0.0
                },
                density: if size > 0.0 {
                    f64::from(e.routed_tokens) / size
                } else {
                    0.0
                },
                streamed,
                gpu_from: usize::MAX,
            };
            if e.routed_tokens > 0 {
                baseline.traffic += e.packed_bytes as f64;
                if e.storage == ExpertStorage::GpuResident && !p.resident_host_mirror {
                    g.gpu_from = 0;
                    baseline.gpu_count += 1;
                    baseline.gpu += g.gpu;
                    baseline.direct_gpu += g.gpu;
                    baseline.first_gpu_access = ready.gpu;
                } else {
                    baseline.cpu_count += 1;
                    baseline.cpu += g.cpu;
                    if !streamed
                        || (banks > 0 && p.experts_per_bank > 0 && e.packed_bytes <= bank_bytes)
                    {
                        order.push(idx);
                    }
                }
            }
            groups.push(g);
        }

        let mut bank_free = vec![0.0f64; banks.min(work.len())];
        let mut best = f64::INFINITY;

        let ctx = PlanContext {
            p,
            work,
            ready,
            bank_bytes,
        };
        order.sort_by(|&a, &b| {
            groups[b]
                .density
                .total_cmp(&groups[a].density)
                .then_with(|| work[a].expert_id.cmp(&work[b].expert_id))
        });
        scan_cuts(
            &ctx,
            baseline,
            &order,
            &mut groups,
            &mut bank_free,
            &mut best,
            output,
        );

        if !is_partitioned_direct(&order, &groups) {
            let mut partitioned: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| !groups[i].streamed)
                .collect();
            partitioned.extend(order.iter().copied().filter(|&i| groups[i].streamed));
            scan_cuts(
                &ctx,
                baseline,
                &partitioned,
                &mut groups,
                &mut bank_free,
                &mut best,
                output,
            );
        }

        Ok(best)
    }
}

fn is_partitioned_direct(order: &[usize], groups: &[Group]) -> bool {
    let mut seen_streamed = false;
    for &i in order {
        if groups[i].streamed {
            seen_streamed = true;
        } else if seen_streamed {
            return false;
        }
    }
    true
}

fn scan_cuts(
    ctx: &PlanContext<'_>,
    baseline: Load,
    order: &[usize],
    groups: &mut [Group],
    bank_free: &mut [f64],
    best: &mut f64,
    output: &mut [Placement],
) {
    let previous_best = *best;
    let mut best_cut = 0usize;
    let mut load = baseline;
    for (i, &idx) in order.iter().enumerate() {
        groups[idx].gpu_from = i + 1;
    }
    *best = best.min(finish_cut(ctx, 0, &load, groups, bank_free, *best));

    for (i, &idx) in order.iter().enumerate() {
        let e = &ctx.work[idx];
        let g = &groups[idx];
        load.cpu_count -= 1;
        load.gpu_count += 1;
        load.cpu -= g.cpu;
        load.gpu += g.gpu;
        let first = if g.streamed {
            load.stream_count += 1;
            load.dma += g.dma;
            let mapped = e.storage == ExpertStorage::MappedHost;
            load.traffic += (e.packed_bytes as f64) * if mapped { 4.0 } else { 2.0 };
            if mapped {
                0.0
            } else {
                ctx.ready.copy
            }
        } else {
            load.direct_gpu += g.gpu;
            ctx.ready.gpu
        };
        load.first_gpu_access = load.first_gpu_access.min(first);
        let t = finish_cut(ctx, i + 1, &load, groups, bank_free, *best);
        if t < *best {
            *best = t;
            best_cut = i + 1;
        }
    }

    if *best < previous_best {
        for (i, g) in groups.iter().enumerate() {
            output[i] = if g.gpu_from <= best_cut {
                Placement::Gpu
            } else {
                Placement::Cpu
            };
        }
    }
}

fn finish_cut(
    ctx: &PlanContext<'_>,
    cut: usize,
    load: &Load,
    groups: &[Group],
    bank_free: &mut [f64],
    best: f64,
) -> f64 {
    let p = ctx.p;
    let work = ctx.work;
    let ready = ctx.ready;
    let bank_bytes = ctx.bank_bytes;
    let cpu_end = if load.cpu_count > 0 {
        ready.cpu + load.cpu
    } else {
        0.0
    };
    let mut lower = cpu_end.max(if load.gpu_count > 0 {
        ready.gpu + load.gpu
    } else {
        0.0
    });
    if p.memory == TopologyMemory::Shared && load.traffic > 0.0 {
        let first = if load.cpu_count > 0 {
            ready.cpu.min(load.first_gpu_access)
        } else {
            load.first_gpu_access
        };
        lower = lower.max(first + load.traffic / p.costs.shared_bytes_per_us);
    }
    if load.stream_count == 0 {
        return lower;
    }
    lower = lower.max(ready.copy + load.dma);
    if lower >= best || bank_free.is_empty() {
        return lower;
    }

    let mut gpu_end = ready.gpu + load.direct_gpu;
    let mut dma_end = ready.copy;
    let mut stage_end = 0.0f64;
    let (mut wave_stage, mut wave_dma, mut wave_gpu) = (0.0f64, 0.0f64, 0.0f64);
    let (mut bytes, mut count, mut bank) = (0usize, 0usize, 0usize);
    bank_free.fill(0.0);

    let flush = |stage_end: &mut f64,
                 dma_end: &mut f64,
                 gpu_end: &mut f64,
                 wave_stage: &mut f64,
                 wave_dma: &mut f64,
                 wave_gpu: &mut f64,
                 bytes: &mut usize,
                 count: &mut usize,
                 bank: &mut usize,
                 bank_free: &mut [f64]| {
        *stage_end = (*stage_end).max(bank_free[*bank]) + *wave_stage;
        let mut start = (*dma_end).max(*stage_end);
        if !p.copy_compute_overlap {
            start = start.max(*gpu_end);
        }
        let end = start + *wave_dma;
        let overlap = |from: f64, until: f64| (end.min(until) - start.max(from)).max(0.0);
        *dma_end = end
            + p.costs.cpu_dma_overlap.eval(overlap(ready.cpu, cpu_end))
            + p.costs.gpu_dma_overlap.eval(overlap(ready.gpu, *gpu_end));
        *gpu_end = (*gpu_end).max(*dma_end) + *wave_gpu;
        bank_free[*bank] = *gpu_end;
        *bank = (*bank + 1) % bank_free.len();
        *wave_stage = 0.0;
        *wave_dma = 0.0;
        *wave_gpu = 0.0;
        *bytes = 0;
        *count = 0;
    };

    for (i, g) in groups.iter().enumerate() {
        if !g.streamed || g.gpu_from > cut {
            continue;
        }
        if count == p.experts_per_bank || work[i].packed_bytes > bank_bytes - bytes {
            flush(
                &mut stage_end,
                &mut dma_end,
                &mut gpu_end,
                &mut wave_stage,
                &mut wave_dma,
                &mut wave_gpu,
                &mut bytes,
                &mut count,
                &mut bank,
                bank_free,
            );
        }
        count += 1;
        bytes += work[i].packed_bytes;
        wave_stage += g.stage;
        wave_dma += g.dma;
        wave_gpu += g.gpu;
    }
    if count > 0 {
        flush(
            &mut stage_end,
            &mut dma_end,
            &mut gpu_end,
            &mut wave_stage,
            &mut wave_dma,
            &mut wave_gpu,
            &mut bytes,
            &mut count,
            &mut bank,
            bank_free,
        );
    }
    lower.max(gpu_end)
}
