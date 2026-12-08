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

#[derive(Clone, Copy, Default)]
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

#[derive(Default)]
struct WaveState {
    stage_end: f64,
    dma_end: f64,
    gpu_end: f64,
    stage: f64,
    dma: f64,
    gpu: f64,
    bytes: usize,
    count: usize,
    bank: usize,
}

impl WaveState {
    fn new(gpu_end: f64, dma_end: f64) -> Self {
        Self {
            dma_end,
            gpu_end,
            ..Self::default()
        }
    }

    fn flush(&mut self, ctx: &PlanContext<'_>, cpu_end: f64, bank_free: &mut [f64]) {
        self.stage_end = self.stage_end.max(bank_free[self.bank]) + self.stage;
        let mut start = self.dma_end.max(self.stage_end);
        if !ctx.p.copy_compute_overlap {
            start = start.max(self.gpu_end);
        }
        let end = start + self.dma;
        let overlap = |from: f64, until: f64| (end.min(until) - start.max(from)).max(0.0);
        self.dma_end = end
            + ctx
                .p
                .costs
                .cpu_dma_overlap
                .eval(overlap(ctx.ready.cpu, cpu_end))
            + ctx
                .p
                .costs
                .gpu_dma_overlap
                .eval(overlap(ctx.ready.gpu, self.gpu_end));
        self.gpu_end = self.gpu_end.max(self.dma_end) + self.gpu;
        bank_free[self.bank] = self.gpu_end;
        self.bank = (self.bank + 1) % bank_free.len();
        (self.stage, self.dma, self.gpu, self.bytes, self.count) = (0.0, 0.0, 0.0, 0, 0);
    }

    fn push(
        &mut self,
        ctx: &PlanContext<'_>,
        e: &ExpertWork,
        g: &Group,
        cpu_end: f64,
        bank_free: &mut [f64],
    ) {
        if self.count == ctx.p.experts_per_bank || e.packed_bytes > ctx.bank_bytes - self.bytes {
            self.flush(ctx, cpu_end, bank_free);
        }
        self.count += 1;
        self.bytes += e.packed_bytes;
        self.stage += g.stage;
        self.dma += g.dma;
        self.gpu += g.gpu;
    }

    fn finish(mut self, ctx: &PlanContext<'_>, cpu_end: f64, bank_free: &mut [f64]) -> f64 {
        if self.count > 0 {
            self.flush(ctx, cpu_end, bank_free);
        }
        self.gpu_end
    }
}

impl HeterogeneousMakespanPlanner {
    /// Computes optimal CPU/GPU [`Placement`] assignments and predicted makespan (us).
    pub fn plan(
        p: &DeviceTopologyProfile,
        work: &[ExpertWork],
        ready: BranchReadyUs,
        output: &mut [Placement],
    ) -> Result<f64, PolicyError> {
        let valid_ready = [ready.cpu, ready.gpu, ready.copy]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0);
        if output.len() != work.len()
            || !valid_ready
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
            first_gpu_access: f64::INFINITY,
            ..Load::default()
        };
        let (mut groups, mut order) = (
            Vec::with_capacity(work.len()),
            Vec::with_capacity(work.len()),
        );

        for (idx, e) in work.iter().enumerate() {
            if e.routed_tokens < 0 || (e.routed_tokens > 0 && e.packed_bytes == 0) {
                return Err(PolicyError::InvalidArgument(
                    "invalid active expert size or token count",
                ));
            }
            let mapped = e.storage == ExpertStorage::MappedHost;
            let streamed = mapped || e.storage == ExpertStorage::PinnedHost;
            let size = (e.packed_bytes as f64) / (StageCalibration::REFERENCE_BYTES as f64);
            let toks = f64::from(e.routed_tokens);
            let mut g = Group {
                cpu: p.costs.cpu_kernel.eval(toks) * size,
                gpu: p.costs.gpu_kernel.eval(toks) * size,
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
                density: if size > 0.0 { toks / size } else { 0.0 },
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

        if order
            .windows(2)
            .any(|w| groups[w[0]].streamed && !groups[w[1]].streamed)
        {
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
    let (mut best_cut, mut load) = (0usize, baseline);
    for (i, &idx) in order.iter().enumerate() {
        groups[idx].gpu_from = i + 1;
    }
    *best = best.min(finish_cut(ctx, 0, &load, groups, bank_free, *best));

    for (i, &idx) in order.iter().enumerate() {
        let (e, g) = (&ctx.work[idx], &groups[idx]);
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
            (*best, best_cut) = (t, i + 1);
        }
    }

    if *best < previous_best {
        for (dst, g) in output.iter_mut().zip(groups.iter()) {
            *dst = if g.gpu_from <= best_cut {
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
    let (p, ready) = (ctx.p, ctx.ready);
    let cpu_end = if load.cpu_count > 0 {
        ready.cpu + load.cpu
    } else {
        0.0
    };
    let gpu_lb = if load.gpu_count > 0 {
        ready.gpu + load.gpu
    } else {
        0.0
    };
    let mut lower = cpu_end.max(gpu_lb);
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

    bank_free.fill(0.0);
    let mut wave = WaveState::new(ready.gpu + load.direct_gpu, ready.copy);
    for (e, g) in ctx
        .work
        .iter()
        .zip(groups)
        .filter(|(_, g)| g.streamed && g.gpu_from <= cut)
    {
        wave.push(ctx, e, g, cpu_end, bank_free);
    }
    lower.max(wave.finish(ctx, cpu_end, bank_free))
}
