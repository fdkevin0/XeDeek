//! Topology profiles and calibrated latency curves for [`HeterogeneousMakespanPlanner`](super::HeterogeneousMakespanPlanner).

/// Storage residency class of an expert weight tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertStorage {
    /// File-backed `mmap` host weights requiring CPU staging to pinned memory + H2D DMA.
    MappedHost,
    /// Pinned host DDR5 weights requiring H2D DMA only.
    PinnedHost,
    /// Unified memory (`Shared`) weights directly addressable by CPU and GPU.
    Shared,
    /// Resident in device VRAM.
    GpuResident,
}

/// Execution lane assignment produced by [`HeterogeneousMakespanPlanner`](super::HeterogeneousMakespanPlanner).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Execute this expert group on the CPU lane.
    Cpu,
    /// Execute this expert group on the GPU lane (streaming first if host-backed).
    Gpu,
}

/// Workload descriptor for one active routed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertWork {
    /// Logical expert identifier (used for deterministic tie-breaking).
    pub expert_id: u32,
    /// Number of routed tokens hitting this expert in the current wave.
    pub routed_tokens: i32,
    /// Packed byte size of the expert weights.
    pub packed_bytes: usize,
    /// Current backing storage of the expert.
    pub storage: ExpertStorage,
}

/// Earliest ready time (microseconds) for each hardware lane.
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
        Self {
            intercept: 0.0,
            slope,
            knee: 0.0,
            tail_slope: slope,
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

/// Hardware topology and staging bank configuration for [`HeterogeneousMakespanPlanner`](super::HeterogeneousMakespanPlanner).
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
    /// Intel Arc A770 16GB + AMD Ryzen 5 7500F decode topology profile.
    #[must_use]
    pub const fn a770_7500f() -> Self {
        let bank = 8 * StageCalibration::REFERENCE_BYTES;
        Self {
            memory: TopologyMemory::Dedicated,
            usable_device_bytes: 2 * bank,
            staging_bank_bytes: bank,
            staging_banks: 2,
            experts_per_bank: 8,
            copy_compute_overlap: true,
            resident_host_mirror: true,
            costs: StageCalibration {
                cpu_kernel: CostCurve {
                    intercept: 32.4,
                    slope: 4.6,
                    knee: 32.0,
                    tail_slope: 4.0,
                },
                gpu_kernel: CostCurve {
                    intercept: 5.2,
                    slope: 0.7,
                    knee: 32.0,
                    tail_slope: 0.35,
                },
                h2d: CostCurve::linear(95.0),
                mmap_stage: CostCurve::linear(70.0),
                cpu_dma_overlap: CostCurve::linear(0.03),
                gpu_dma_overlap: CostCurve::linear(0.02),
                shared_bytes_per_us: 0.0,
            },
        }
    }

    /// Calibrated A770 + 7500F cold prefill profile scaled to `expert_bytes`.
    #[must_use]
    pub const fn a770_7500f_prefill(expert_bytes: usize, bank_experts: usize) -> Self {
        let bank = bank_experts * expert_bytes;
        Self {
            memory: TopologyMemory::Dedicated,
            usable_device_bytes: 2 * bank,
            staging_bank_bytes: bank,
            staging_banks: 2,
            experts_per_bank: bank_experts,
            copy_compute_overlap: true,
            resident_host_mirror: false,
            costs: StageCalibration {
                cpu_kernel: CostCurve {
                    intercept: 20.0,
                    slope: 5.2,
                    knee: 16.0,
                    tail_slope: 6.4,
                },
                gpu_kernel: CostCurve {
                    intercept: 12.0,
                    slope: 0.7,
                    knee: 32.0,
                    tail_slope: 0.35,
                },
                h2d: CostCurve::linear(225.0),
                mmap_stage: CostCurve::linear(145.0),
                cpu_dma_overlap: CostCurve::linear(0.75),
                gpu_dma_overlap: CostCurve::linear(0.02),
                shared_bytes_per_us: 0.0,
            },
        }
    }
}
