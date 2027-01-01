//! Heterogeneous CPU/GPU MoE wave makespan planner.

use xedeek_gpu::GpuArchSpec;
use xedeek_sys::HardwareProfile;

use crate::policy::PolicyError;

/// Storage residency class of an expert weight tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertStorage {
    /// File-backed `mmap` host weights requiring staging + H2D DMA.
    MappedHost,
    /// Pinned host DDR5 weights requiring H2D DMA only.
    PinnedHost,
    /// Unified memory weights directly addressable by CPU and GPU.
    Shared,
    /// Resident in device VRAM.
    GpuResident,
}

/// Execution lane assignment produced by [`HeterogeneousMakespanPlanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Execute on the CPU lane.
    Cpu,
    /// Execute on the GPU lane (streaming first if host-backed).
    Gpu,
}

/// Workload descriptor for one active routed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertWork {
    /// Logical expert identifier (used for deterministic tie-breaking).
    pub expert_id: u32,
    /// Routed tokens hitting this expert in the current wave.
    pub routed_tokens: i32,
    /// Packed byte size of the expert weights.
    pub packed_bytes: usize,
    /// Current backing storage of the expert.
    pub storage: ExpertStorage,
}

/// Earliest ready time (us) for each hardware lane.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BranchReadyUs {
    /// CPU worker readiness time (us).
    pub cpu: f64,
    /// GPU compute queue readiness time (us).
    pub gpu: f64,
    /// Host-to-device copy engine readiness time (us).
    pub copy: f64,
}

/// Memory system topology class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyMemory {
    /// Discrete VRAM + host RAM connected via PCIe DMA.
    Dedicated,
    /// Shared unified physical memory (e.g. Strix Halo APU).
    Shared,
}

/// Piecewise-linear latency curve calibrated against empirical hardware benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CostCurve {
    /// Fixed launch/setup intercept (us).
    pub intercept: f64,
    /// Linear slope up to `knee`.
    pub slope: f64,
    /// Knee abscissa separating small-batch from saturated regime.
    pub knee: f64,
    /// Tail linear slope beyond `knee`.
    pub tail_slope: f64,
}

impl CostCurve {
    /// Creates a pure proportional curve `{ intercept: 0, slope, knee: 0, tail_slope: slope }`.
    #[must_use]
    pub const fn linear(slope: f64) -> Self {
        Self::pw(0.0, slope, 0.0, slope)
    }

    const fn pw(intercept: f64, slope: f64, knee: f64, tail_slope: f64) -> Self {
        Self {
            intercept,
            slope,
            knee,
            tail_slope,
        }
    }

    const fn with_knee_and_tail_mult(self, knee: f64, tail_mult: f64) -> Self {
        Self {
            knee,
            tail_slope: self.slope * tail_mult,
            ..self
        }
    }

    /// Evaluates the piecewise-linear curve at `x` (returns `0.0` when `x <= 0.0`).
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        if x > 0.0 {
            self.intercept
                + self.slope * x.min(self.knee)
                + self.tail_slope * (x - self.knee).max(0.0)
        } else {
            0.0
        }
    }
}

/// Calibrated per-stage service curves and reference payload size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageCalibration {
    /// CPU MoE kernel latency curve (abscissa = routed tokens).
    pub cpu_kernel: CostCurve,
    /// GPU MoE kernel latency curve (abscissa = routed tokens).
    pub gpu_kernel: CostCurve,
    /// H2D DMA latency curve (abscissa = normalized payload size).
    pub h2d: CostCurve,
    /// Host mmap->pinned staging latency curve (abscissa = normalized payload size).
    pub mmap_stage: CostCurve,
    /// CPU-DMA memory contention overlap curve.
    pub cpu_dma_overlap: CostCurve,
    /// GPU-DMA memory contention overlap curve.
    pub gpu_dma_overlap: CostCurve,
    /// Shared memory bandwidth ceiling (bytes/us) for unified topologies.
    pub shared_bytes_per_us: f64,
}

impl StageCalibration {
    /// Reference expert weight payload size (`2,176,000` bytes).
    pub const REFERENCE_BYTES: usize = 2_176_000;
}

/// Hardware topology and staging bank configuration for [`HeterogeneousMakespanPlanner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceTopologyProfile {
    /// Discrete vs unified memory architecture.
    pub memory: TopologyMemory,
    /// Total usable GPU streaming scratch bytes.
    pub usable_device_bytes: usize,
    /// Byte capacity of each streaming bank.
    pub staging_bank_bytes: usize,
    /// Number of streaming banks.
    pub staging_banks: usize,
    /// Maximum experts packed per streaming wave bank.
    pub experts_per_bank: usize,
    /// Whether H2D DMA overlaps concurrently with GPU kernel compute.
    pub copy_compute_overlap: bool,
    /// Whether `GpuResident` experts also have a CPU mirror.
    pub resident_host_mirror: bool,
    /// Empirical latency curves.
    pub costs: StageCalibration,
}

impl DeviceTopologyProfile {
    const fn dedicated(
        bank_bytes: usize,
        experts_per_bank: usize,
        resident_host_mirror: bool,
        costs: StageCalibration,
    ) -> Self {
        Self {
            memory: TopologyMemory::Dedicated,
            usable_device_bytes: 2 * bank_bytes,
            staging_bank_bytes: bank_bytes,
            staging_banks: 2,
            experts_per_bank,
            copy_compute_overlap: true,
            resident_host_mirror,
            costs,
        }
    }

    /// Builds a calibrated dedicated-VRAM decode/prefill topology profile from measured hardware
    /// bandwidths `(vram_bw_gb_s, pcie_h2d_gb_s, host_ram_gb_s)` and launch floors
    /// `(gpu_launch_us, cpu_launch_us)`.
    #[must_use]
    pub fn from_measured_bandwidths(
        (vram_bw_gb_s, pcie_h2d_gb_s, host_ram_gb_s): (f64, f64, f64),
        (gpu_launch_us, cpu_launch_us): (f64, f64),
        expert_bytes: usize,
        bank_experts: usize,
        resident_host_mirror: bool,
    ) -> Self {
        let ref_bytes = StageCalibration::REFERENCE_BYTES as f64;
        let vram_bw = vram_bw_gb_s.max(1.0);
        let pcie_bw = pcie_h2d_gb_s.max(1.0);
        let host_bw = host_ram_gb_s.max(1.0);
        let h2d_us = ref_bytes / (pcie_bw * 1_000.0);
        // Host mmap -> pinned staging reads and writes host DRAM (~0.55x sequential read peak).
        let mmap_stage_us = ref_bytes / (host_bw * 0.55 * 1_000.0);
        let gpu_sweep_us = ref_bytes / (vram_bw * 1_000.0);
        let cpu_sweep_us = ref_bytes / (host_bw * 1_000.0);
        let gpu_intercept = gpu_launch_us.max(4.0).max(gpu_sweep_us);
        let cpu_intercept = cpu_launch_us.max(15.0).max(cpu_sweep_us * 0.8);
        let gpu_slope = (gpu_sweep_us * 0.12).max(0.25);
        let cpu_slope = (cpu_sweep_us * 0.12).max(1.0);
        let bank_bytes = bank_experts.saturating_mul(expert_bytes);
        Self::dedicated(
            bank_bytes,
            bank_experts,
            resident_host_mirror,
            StageCalibration {
                cpu_kernel: CostCurve::pw(cpu_intercept, cpu_slope, 32.0, cpu_slope * 0.87),
                gpu_kernel: CostCurve::pw(gpu_intercept, gpu_slope, 32.0, gpu_slope * 0.5),
                h2d: CostCurve::linear(h2d_us),
                mmap_stage: CostCurve::linear(mmap_stage_us),
                cpu_dma_overlap: CostCurve::linear(0.03),
                gpu_dma_overlap: CostCurve::linear(0.02),
                shared_bytes_per_us: 0.0,
            },
        )
    }

    /// Builds a dedicated-VRAM topology profile from a calibrated [`HardwareProfile`],
    /// falling back to `0.65 * GpuArchSpec::theoretical_bw_gb_s` when uncalibrated.
    #[must_use]
    pub fn from_hardware_profile(
        profile: Option<&HardwareProfile>,
        gpu_arch: Option<&GpuArchSpec>,
        expert_bytes: usize,
        bank_experts: usize,
        resident_host_mirror: bool,
    ) -> Self {
        let fallback_spec = gpu_arch.unwrap_or(GpuArchSpec::default_fallback());
        let vram_bw = profile
            .map(|p| p.gpu.d2d_copy_gb_s)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or_else(|| fallback_spec.estimated_sustained_bw_gb_s());
        let pcie_bw = profile
            .map(|p| p.gpu.pcie_h2d_gb_s)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(20.0);
        let host_bw = profile
            .map(|p| {
                if p.cpu.host_ram_optimal_gb_s.is_finite() && p.cpu.host_ram_optimal_gb_s > 0.0 {
                    p.cpu.host_ram_optimal_gb_s
                } else {
                    p.cpu.host_ram_peak_gb_s
                }
            })
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(45.0);
        let gpu_launch = profile
            .map(|p| p.gpu.empty_launch_us)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(5.0);
        let cpu_launch = profile
            .map(|p| p.cpu.empty_launch_us)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(20.0);
        Self::from_measured_bandwidths(
            (vram_bw, pcie_bw, host_bw),
            (gpu_launch, cpu_launch),
            expert_bytes,
            bank_experts,
            resident_host_mirror,
        )
    }

    /// Cold-prefill dedicated-VRAM topology profile scaled to `expert_bytes` and `bank_experts`,
    /// derived from [`HardwareProfile`] (or `0.65 * GpuArchSpec::theoretical_bw_gb_s` fallback).
    #[must_use]
    pub fn prefill_from_hardware_profile(
        profile: Option<&HardwareProfile>,
        gpu_arch: Option<&GpuArchSpec>,
        expert_bytes: usize,
        bank_experts: usize,
    ) -> Self {
        let mut prof =
            Self::from_hardware_profile(profile, gpu_arch, expert_bytes, bank_experts, false);
        // Prefill concurrent CPU + PCIe DMA contends more strongly on host DRAM channels.
        prof.costs.cpu_dma_overlap = CostCurve::linear(0.15);
        prof.costs.cpu_kernel = prof.costs.cpu_kernel.with_knee_and_tail_mult(16.0, 1.2);
        prof
    }
}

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

struct PlanCtx<'a> {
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
        let (baseline, mut groups, mut order) =
            build_expert_groups(p, work, ready, banks, bank_bytes)?;

        let mut bank_free = vec![0.0f64; banks.min(work.len())];
        let mut best = f64::INFINITY;
        let ctx = PlanCtx {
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

fn build_expert_groups(
    p: &DeviceTopologyProfile,
    work: &[ExpertWork],
    ready: BranchReadyUs,
    banks: usize,
    bank_bytes: usize,
) -> Result<(Load, Vec<Group>, Vec<usize>), PolicyError> {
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
    Ok((baseline, groups, order))
}

fn scan_cuts(
    ctx: &PlanCtx<'_>,
    baseline: Load,
    order: &[usize],
    groups: &mut [Group],
    bank_free: &mut [f64],
    best: &mut f64,
    output: &mut [Placement],
) {
    let prev_best = *best;
    let (mut best_cut, mut load) = (0usize, baseline);
    for (i, &idx) in order.iter().enumerate() {
        groups[idx].gpu_from = i + 1;
    }
    *best = best.min(eval_cut(ctx, 0, &load, groups, bank_free, *best));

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
        let t = eval_cut(ctx, i + 1, &load, groups, bank_free, *best);
        if t < *best {
            (*best, best_cut) = (t, i + 1);
        }
    }

    if *best < prev_best {
        for (dst, g) in output.iter_mut().zip(groups.iter()) {
            *dst = if g.gpu_from <= best_cut {
                Placement::Gpu
            } else {
                Placement::Cpu
            };
        }
    }
}

fn eval_cut(
    ctx: &PlanCtx<'_>,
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
    let (mut stage_end, mut dma_end, mut gpu_end) =
        (0.0f64, ready.copy, ready.gpu + load.direct_gpu);
    let (mut stage, mut dma, mut gpu, mut bytes, mut count, mut bank) =
        (0.0, 0.0, 0.0, 0usize, 0usize, 0usize);
    let mut flush =
        |stage: &mut f64, dma: &mut f64, gpu: &mut f64, bytes: &mut usize, count: &mut usize| {
            stage_end = stage_end.max(bank_free[bank]) + *stage;
            let mut start = dma_end.max(stage_end);
            if !p.copy_compute_overlap {
                start = start.max(gpu_end);
            }
            let end = start + *dma;
            let overlap = |from: f64, until: f64| (end.min(until) - start.max(from)).max(0.0);
            dma_end = end
                + p.costs.cpu_dma_overlap.eval(overlap(ready.cpu, cpu_end))
                + p.costs.gpu_dma_overlap.eval(overlap(ready.gpu, gpu_end));
            gpu_end = gpu_end.max(dma_end) + *gpu;
            bank_free[bank] = gpu_end;
            bank = (bank + 1) % bank_free.len();
            (*stage, *dma, *gpu, *bytes, *count) = (0.0, 0.0, 0.0, 0, 0);
        };
    for (e, g) in ctx
        .work
        .iter()
        .zip(groups)
        .filter(|(_, g)| g.streamed && g.gpu_from <= cut)
    {
        if count == p.experts_per_bank || e.packed_bytes > ctx.bank_bytes - bytes {
            flush(&mut stage, &mut dma, &mut gpu, &mut bytes, &mut count);
        }
        count += 1;
        bytes += e.packed_bytes;
        stage += g.stage;
        dma += g.dma;
        gpu += g.gpu;
    }
    if count > 0 {
        flush(&mut stage, &mut dma, &mut gpu, &mut bytes, &mut count);
    }
    lower.max(gpu_end)
}
