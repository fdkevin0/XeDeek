//! Reusable CPU hardware probe, host RAM roofline sweep, Cold-L3 MoE ISA auto-tuner,
//! and PLE `ReadOnlyMmap` latency benchmark shared by `xedeek doctor` and `cpu_op_bench`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::mmap::ReadOnlyMmap;
use crate::simd_util::{prepare_x_bias_from_f32, prepare_x_f32, sum_u64_stream};
use crate::spin_pool::{detect_cpu_topology, CpuTopology, SpinPool};
use crate::types::{
    cpu_supports_avx2_moe, cpu_supports_avx512_moe, resolve_cpu_moe_isa, CpuIsaChoice, CpuMoeIsa,
    MoeWeightFormat,
};
use crate::w3a16_avx512::moe_gate_up_swiglu_w3a16;
use crate::w4a16_avx512::{moe_down_w4a16, moe_gate_up_swiglu_w4a16};

/// Cold-L3 rotation pool target (`256 MiB`, `>= 8x` Zen 4 32 MiB L3) to force true host DRAM reads.
pub const COLD_L3_TARGET_BYTES: usize = 256 * 1024 * 1024;
/// Temporary mmap file size for PLE random-row lookup benchmark (`64 MiB`).
pub const PLE_MMAP_BYTES: usize = 64 * 1024 * 1024;
/// Small PLE row width in bytes (`256` FP16 values = `512 B`).
pub const PLE_ROW_BYTES: usize = 512;
/// Number of random lookups per timed batch in the PLE benchmark.
pub const PLE_LOOKUPS_PER_BATCH: usize = 1_000;
/// Bandwidth knee fraction used to choose `optimal_moe_cpu_threads` (`93%` of peak RAM BW).
pub const OPTIMAL_THREAD_BW_KNEE_FRACTION: f64 = 0.93;
/// Knee fraction (`97%`) of peak real MoE expert GEMV GB/s used to pick CCX-optimal thread count.
pub const MOE_GEMV_THREAD_KNEE_FRACTION: f64 = 0.97;
/// Representative `1.08 MiB` Cold-L3 MoE expert spec used for CCX-aligned thread tuning.
pub const MOE_THREAD_SWEEP_SPEC: MoeOpSpec = MoeOpSpec {
    name: "moe_w4a16_g128_gate_up_swiglu_H2048_I512",
    fmt: MoeWeightFormat::W4A16G128,
    kind: MoeOpKind::GateUpSwiglu,
    hidden: 2048,
    inter: 512,
};
/// Default maximum absolute difference threshold for CPU differential correctness checks.
pub const CPU_DIFF_MAX_ABS_TOL: f32 = 1e-3;
/// Default minimum cosine similarity threshold for CPU differential correctness checks.
pub const CPU_DIFF_MIN_COS_SIM: f32 = 0.9999;

/// Deterministic SplitMix64 PRNG step for non-uniform CPU MoE inputs.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn next_range_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let bits = (splitmix64(state) >> 40) as u32;
    let unit = (bits as f32) / ((1u32 << 24) as f32);
    lo + unit * (hi - lo)
}

/// Detected x86-64 SIMD instruction-set feature flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuIsaFlags {
    /// AVX-512 Foundation (`avx512f`).
    pub avx512f: bool,
    /// AVX-512 Byte and Word (`avx512bw`).
    pub avx512bw: bool,
    /// AVX-512 Vector Length (`avx512vl`).
    pub avx512vl: bool,
    /// AVX-512 Vector Neural Network Instructions (`avx512vnni`).
    pub avx512vnni: bool,
    /// AVX2 (`avx2`).
    pub avx2: bool,
    /// Fused Multiply-Add (`fma`).
    pub fma: bool,
    /// FP16 conversion instructions (`f16c`).
    pub f16c: bool,
}

impl CpuIsaFlags {
    /// Detects CPU SIMD flags at runtime.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::is_x86_feature_detected!("avx512vl"),
                avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                f16c: std::is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::default()
        }
    }

    /// Formats detected flags as a comma-separated string (or `"none"`).
    #[must_use]
    pub fn summary(&self) -> String {
        let mut active = Vec::new();
        if self.avx512f {
            active.push("avx512f");
        }
        if self.avx512bw {
            active.push("avx512bw");
        }
        if self.avx512vl {
            active.push("avx512vl");
        }
        if self.avx512vnni {
            active.push("avx512vnni");
        }
        if self.avx2 {
            active.push("avx2");
        }
        if self.fma {
            active.push("fma");
        }
        if self.f16c {
            active.push("f16c");
        }
        if active.is_empty() {
            "none".into()
        } else {
            active.join(",")
        }
    }
}

/// Host CPU topology and ISA fingerprint detected at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuHostInfo {
    /// CPU model string from `/proc/cpuinfo` (or `"unknown"`).
    pub model: String,
    /// Detected SIMD ISA flags.
    pub isa_flags: CpuIsaFlags,
    /// Default active ISA resolved for this host.
    pub active_isa: CpuMoeIsa,
    /// Logical cores visible in the process `cpuset` / `sched_getaffinity` mask.
    pub visible_logical_cores: usize,
    /// Distinct physical cores visible to the process.
    pub physical_cores: usize,
    /// Number of L3 / CCD cache domains detected across visible cores.
    pub l3_domains: usize,
    /// L3 cache size reported by sysfs (or `"unknown"`).
    pub l3_size: String,
    /// Thread count selected for `SpinPool` benchmarks.
    pub spin_pool_threads: usize,
}

/// One measurement point from the host DRAM sequential-read thread-scaling sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreadScaleSample {
    /// Number of `SpinPool` threads used for this point.
    pub threads: usize,
    /// Cold-L3 buffer size in MiB.
    pub pool_mib: f64,
    /// Median pass duration in microseconds.
    pub median_us: f64,
    /// Minimum pass duration in microseconds.
    pub min_us: f64,
    /// 90th-percentile pass duration in microseconds.
    pub p90_us: f64,
    /// Achieved read bandwidth in GB/s (`1e9` bytes/s).
    pub achieved_gb_s: f64,
    /// Percentage of the sweep's peak bandwidth (`0.0..=100.0`).
    pub pct_of_peak: f64,
}

/// Projection kind for a Cold-L3 CPU MoE operator benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeOpKind {
    /// Fused `gate_up + SwiGLU` projection.
    GateUpSwiglu,
    /// `down_proj` accumulation.
    Down,
}

/// Static specification of one Cold-L3 CPU MoE benchmark operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeOpSpec {
    /// Operator name.
    pub name: &'static str,
    /// Weight quantization format (`W4A16G128` or `W3A16G64`).
    pub fmt: MoeWeightFormat,
    /// Projection kind (`GateUpSwiglu` or `Down`).
    pub kind: MoeOpKind,
    /// Model hidden dimension.
    pub hidden: usize,
    /// Expert intermediate dimension.
    pub inter: usize,
}

/// Full operator suite exercised by `cpu_op_bench`.
pub const CPU_OP_BENCH_SPECS: &[MoeOpSpec] = &[
    MoeOpSpec {
        name: "moe_w4a16_g128_gate_up_swiglu_H2048_I512",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2048,
        inter: 512,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_down_H2048_I512",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::Down,
        hidden: 2048,
        inter: 512,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_gate_up_swiglu_H2560_I768",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2560,
        inter: 768,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_down_H2560_I768",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::Down,
        hidden: 2560,
        inter: 768,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_gate_up_swiglu_H2048_I768",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2048,
        inter: 768,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_down_H2048_I768",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::Down,
        hidden: 2048,
        inter: 768,
    },
    MoeOpSpec {
        name: "moe_w3a16_g64_gate_up_swiglu_H2048_I512",
        fmt: MoeWeightFormat::W3A16G64,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2048,
        inter: 512,
    },
    MoeOpSpec {
        name: "moe_w3a16_g64_gate_up_swiglu_H2560_I768",
        fmt: MoeWeightFormat::W3A16G64,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2560,
        inter: 768,
    },
];

/// Focused Cold-L3 operator subset exercised by `run_cpu_doctor_probe` to pick W4A16 & W3A16 ISAs.
pub const DOCTOR_MOE_SPECS: &[MoeOpSpec] = &[
    MoeOpSpec {
        name: "moe_w4a16_g128_gate_up_swiglu_H2048_I512",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2048,
        inter: 512,
    },
    MoeOpSpec {
        name: "moe_w4a16_g128_down_H2048_I512",
        fmt: MoeWeightFormat::W4A16G128,
        kind: MoeOpKind::Down,
        hidden: 2048,
        inter: 512,
    },
    MoeOpSpec {
        name: "moe_w3a16_g64_gate_up_swiglu_H2048_I512",
        fmt: MoeWeightFormat::W3A16G64,
        kind: MoeOpKind::GateUpSwiglu,
        hidden: 2048,
        inter: 512,
    },
];

/// Correctness verification outcome for a CPU MoE operator (NaN canary + differential oracle).
#[derive(Debug, Clone, PartialEq)]
pub struct CpuOpCorrectnessResult {
    /// Whether all correctness gates (`nan_count == 0`, `max_abs_diff <= 1e-3`, `cos_sim >= 0.9999`) passed.
    pub passed: bool,
    /// Number of `NaN` or non-finite elements remaining in the canary-poisoned output buffer.
    pub nan_count: usize,
    /// Maximum absolute element-wise difference across all compared reference paths.
    pub max_abs_diff: f32,
    /// Minimum cosine similarity across all compared reference paths.
    pub cos_sim: f32,
    /// Optional diagnostic note describing the oracle comparisons or failure reason.
    pub note: Option<String>,
}

/// Measured performance of one Cold-L3 CPU MoE operator on a specific ISA.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuOpBenchSample {
    /// Operator name.
    pub op: String,
    /// Weight quantization format.
    pub fmt: MoeWeightFormat,
    /// Concrete ISA executed for this measurement.
    pub isa: CpuMoeIsa,
    /// Number of `SpinPool` threads used.
    pub threads: usize,
    /// Number of Cold-L3 rotation slots allocated.
    pub num_slots: usize,
    /// Total Cold-L3 rotation pool size in MiB.
    pub pool_mib: f64,
    /// Median duration per op in microseconds.
    pub median_us: f64,
    /// Minimum duration per op in microseconds.
    pub min_us: f64,
    /// 90th-percentile duration per op in microseconds.
    pub p90_us: f64,
    /// Weight + scale bytes read per op.
    pub bytes_per_op: u64,
    /// Achieved effective bandwidth in GB/s.
    pub achieved_gb_s: f64,
    /// Percentage of measured host DRAM ceiling.
    pub pct_of_host_ram_ceiling: f64,
    /// Optional NaN-canary + differential oracle correctness verification result.
    pub correctness: Option<CpuOpCorrectnessResult>,
}

/// Measured PLE `ReadOnlyMmap` random small-row lookup performance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleMmapBenchSample {
    /// Benchmark operator label (`"ple_mmap_random_lookup"`).
    pub op: &'static str,
    /// Backing mmap file size in MiB.
    pub file_mib: f64,
    /// Row width read per lookup in bytes.
    pub row_bytes: usize,
    /// Lookups executed per timed batch.
    pub lookups_per_batch: usize,
    /// Median latency per lookup in nanoseconds.
    pub ns_per_lookup: f64,
    /// Minimum latency per lookup in nanoseconds.
    pub min_ns_per_lookup: f64,
    /// 90th-percentile latency per lookup in nanoseconds.
    pub p90_ns_per_lookup: f64,
    /// Achieved effective bandwidth in GB/s.
    pub achieved_gb_s: f64,
}

/// Full result returned by [`run_cpu_doctor_probe`].
#[derive(Debug, Clone)]
pub struct CpuDoctorReport {
    /// Detected CPU host topology and ISA information.
    pub host: CpuHostInfo,
    /// Peak host DRAM sequential read bandwidth across the thread sweep in GB/s.
    pub host_ram_peak_gb_s: f64,
    /// Host DRAM read bandwidth at `optimal_moe_cpu_threads` in GB/s.
    pub host_ram_optimal_gb_s: f64,
    /// Auto-selected optimal thread count for cold-MoE DRAM streaming.
    pub optimal_moe_cpu_threads: usize,
    /// Auto-selected fastest ISA for `W4A16_G128` cold-MoE kernels.
    pub recommended_w4a16_isa: CpuIsaChoice,
    /// Auto-selected fastest ISA for `W3A16_G64` cold-MoE kernels.
    pub recommended_w3a16_isa: CpuIsaChoice,
    /// Measured `SpinPool` empty-barrier launch floor in microseconds.
    pub empty_launch_us: f64,
    /// Full thread-scaling sweep results.
    pub thread_scaling: Vec<ThreadScaleSample>,
    /// Cold-L3 MoE operator measurements across candidate ISAs.
    pub op_results: Vec<CpuOpBenchSample>,
    /// PLE `ReadOnlyMmap` random-lookup measurement (`None` if temp-file I/O failed).
    pub ple_result: Option<PleMmapBenchSample>,
}

/// Reads the first `model name` entry from `/proc/cpuinfo` (or `"unknown"`).
#[must_use]
pub fn read_cpu_model() -> String {
    let Ok(text) = fs::read_to_string("/proc/cpuinfo") else {
        return "unknown".into();
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("model name") {
            if let Some((_, val)) = rest.split_once(':') {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
        }
    }
    "unknown".into()
}

/// Detects the number of L3/CCD domains and per-domain L3 size from Linux sysfs.
#[must_use]
pub fn detect_l3_info(cpu_order: &[usize]) -> (usize, String) {
    let mut domains = BTreeSet::new();
    let mut l3_size = None;
    for &cpu in cpu_order {
        let shared_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
        if let Ok(text) = fs::read_to_string(&shared_path) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                domains.insert(trimmed.to_owned());
            }
        }
        if l3_size.is_none() {
            let size_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/size");
            if let Ok(text) = fs::read_to_string(&size_path) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    l3_size = Some(trimmed.to_owned());
                }
            }
        }
    }
    (
        domains.len().max(1),
        l3_size.unwrap_or_else(|| "unknown".into()),
    )
}

/// Collects host CPU model, SIMD flags, topology, and L3 domain metadata.
#[must_use]
pub fn detect_cpu_host_info(topo: &CpuTopology, spin_pool_threads: usize) -> CpuHostInfo {
    let (l3_domains, l3_size) = detect_l3_info(&topo.cpu_order);
    CpuHostInfo {
        model: read_cpu_model(),
        isa_flags: CpuIsaFlags::detect(),
        active_isa: resolve_cpu_moe_isa(),
        visible_logical_cores: topo.cpu_order.len(),
        physical_cores: topo.physical_cores,
        l3_domains,
        l3_size,
        spin_pool_threads,
    }
}

/// Computes `(median, min, p90)` from a non-empty sample slice.
#[must_use]
pub fn percentile_stats(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    let median = samples[n / 2];
    let min = samples[0];
    let p90 = samples[(n * 9 / 10).min(n - 1)];
    (median, min, p90)
}

/// Builds the sorted list of thread counts to sweep for host DRAM read scaling,
/// explicitly including cumulative CCX-aligned core counts (`1 CCX`, `2 CCXs`, ...).
#[must_use]
pub fn build_thread_sweep(topo: &CpuTopology, selected_threads: usize) -> Vec<usize> {
    let max_logical = topo.cpu_order.len().max(1);
    let mut set = BTreeSet::new();
    for t in [1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64] {
        if t <= max_logical {
            set.insert(t);
        }
    }
    let ccx_cum = topo.ccx_cumulative_physical_counts();
    for &c in &ccx_cum {
        if c <= max_logical {
            set.insert(c);
        }
    }
    set.insert(topo.physical_cores.clamp(1, max_logical));
    set.insert(selected_threads.clamp(1, max_logical));
    set.insert(max_logical);
    set.into_iter().collect()
}

/// Builds L3/CCD-aligned physical-core thread candidates (`1T/CCD`, `2T/CCD`, `3T/CCD`, plus
/// cumulative L3 domain boundaries) for real Cold-L3 MoE expert GEMV latency sweeping.
#[must_use]
pub fn build_moe_gemv_thread_candidates(topo: &CpuTopology) -> Vec<usize> {
    let phys = topo.physical_cores.max(1).min(topo.cpu_order.len().max(1));
    let mut set = BTreeSet::new();
    for t in [1, 2, 4, 6, 8, 12, 16, 24, 32] {
        if t <= phys {
            set.insert(t);
        }
    }
    let domains = topo.l3_domain_sizes.len();
    if domains > 1 {
        for mult in 1..=3 {
            let count = domains * mult;
            if count <= phys {
                set.insert(count);
            }
        }
    }
    let ccx_cum = topo.ccx_cumulative_physical_counts();
    for (idx, &c) in ccx_cum.iter().enumerate() {
        let ccx_num = idx + 1;
        // Sample 1..=4 domains individually, then power-of-two/half-step domain counts up to all physical cores.
        if (ccx_num <= 4 || ccx_num == 6 || ccx_num == 8 || ccx_num == 12 || ccx_num == 16)
            && c <= phys
        {
            set.insert(c);
        }
    }
    set.insert(phys);
    set.into_iter().collect()
}

/// Selects the optimal `SpinPool` thread count from a Cold-L3 MoE expert GEMV thread sweep,
/// choosing the smallest physical-core thread count reaching `>= 97%` of peak real MoE GB/s
/// (lowest latency per `1.08 MiB` expert, including `SpinPool` barrier tax).
#[must_use]
pub fn select_optimal_moe_gemv_threads(
    samples: &[ThreadScaleSample],
    physical_cores: usize,
) -> usize {
    let fallback = physical_cores.max(1);
    if samples.is_empty() {
        return fallback;
    }
    let peak_gb_s = samples
        .iter()
        .map(|s| s.achieved_gb_s)
        .fold(0.0_f64, f64::max);
    if !peak_gb_s.is_finite() || peak_gb_s <= 0.0 {
        return fallback;
    }
    let threshold = peak_gb_s * MOE_GEMV_THREAD_KNEE_FRACTION;
    let mut sorted: Vec<&ThreadScaleSample> = samples.iter().collect();
    sorted.sort_unstable_by_key(|s| s.threads);

    if let Some(best_phys) = sorted
        .iter()
        .find(|s| s.threads <= physical_cores && s.achieved_gb_s >= threshold)
    {
        return best_phys.threads;
    }
    sorted
        .into_iter()
        .max_by(|a, b| a.achieved_gb_s.total_cmp(&b.achieved_gb_s))
        .map_or(fallback, |s| s.threads)
}

/// Sweeps real Cold-L3 (`>= 256 MiB`) `1.08 MiB` MoE expert GEMV latency across CCX-aligned
/// thread counts using CCX-contiguous [`SpinPool`] pinning (including real barrier tax).
#[must_use]
pub fn run_moe_gemv_thread_sweep(
    isa: CpuMoeIsa,
    topo: &CpuTopology,
    iters: usize,
) -> Vec<ThreadScaleSample> {
    let spec = &MOE_THREAD_SWEEP_SPEC;
    let iters = iters.max(4);
    let (n_rows, k_cols) = (2 * spec.inter, spec.hidden);
    let qw_len = spec.fmt.qweight_u32_count(n_rows, k_cols);
    let sc_len = spec.fmt.scale_f16_count(n_rows, k_cols);
    let slot_bytes = qw_len * std::mem::size_of::<u32>() + sc_len * std::mem::size_of::<u16>();
    let num_slots = COLD_L3_TARGET_BYTES.div_ceil(slot_bytes.max(1)).max(2);
    let pool_mib = ((num_slots * slot_bytes) as f64) / (1024.0 * 1024.0);

    let mut qw_pool = vec![0u32; num_slots * qw_len];
    let mut sc_pool = vec![0u16; num_slots * sc_len];
    {
        let mut init_pool = SpinPool::with_topology(topo.physical_cores.max(1), topo);
        init_pool.run_chunks_mut(&mut qw_pool, 1024, |_tid, _nt, offset, chunk| {
            let mut rng =
                0x243f_6a88_85a3_08d3_u64 ^ (offset as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for slot in chunk.iter_mut() {
                *slot = splitmix64(&mut rng) as u32;
            }
        });
        init_pool.run_chunks_mut(&mut sc_pool, 1024, |_tid, _nt, offset, chunk| {
            let mut rng =
                0x1319_8a2e_0370_7344_u64 ^ (offset as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for slot in chunk.iter_mut() {
                let v = next_range_f32(&mut rng, 0.01, 0.08);
                *slot = half::f16::from_f32(v).to_bits();
            }
        });
    }

    let num_kg = k_cols / spec.fmt.group_size();
    let qw_tile_stride = num_kg * spec.fmt.u32_per_tile_group();
    let sc_tile_stride = num_kg * 16;
    let mut act_rng = 0xa409_3822_299f_31d0_u64;
    let x_f16: Vec<u16> = (0..k_cols)
        .map(|_| half::f16::from_f32(next_range_f32(&mut act_rng, -0.5, 0.5)).to_bits())
        .collect();
    let mut x_f32 = vec![0.0f32; k_cols];
    let mut x_bias = vec![0.0f32; num_kg];
    prepare_x_f32(isa, spec.fmt, &x_f16, &mut x_f32, &mut x_bias, k_cols);
    let mut out = vec![0.0f32; spec.inter];

    let candidates = build_moe_gemv_thread_candidates(topo);
    let warmup = 4usize;
    let mut rows = Vec::with_capacity(candidates.len());
    for (cand_idx, &threads) in candidates.iter().enumerate() {
        let mut pool = SpinPool::with_topology(threads, topo);
        pool.pin_main_thread();
        let slot_base = (cand_idx * (warmup + iters + 1)) % num_slots;
        for w in 0..warmup {
            let slot = (slot_base + w) % num_slots;
            run_moe_slot(
                &mut pool,
                spec,
                isa,
                &x_f32,
                &x_bias,
                &qw_pool[slot * qw_len..(slot + 1) * qw_len],
                &sc_pool[slot * sc_len..(slot + 1) * sc_len],
                qw_tile_stride,
                sc_tile_stride,
                &mut out,
            );
            black_box(out.as_ptr());
        }
        let mut samples_us = Vec::with_capacity(iters);
        for i in 0..iters {
            let slot = (slot_base + warmup + i) % num_slots;
            let t0 = Instant::now();
            run_moe_slot(
                &mut pool,
                spec,
                isa,
                &x_f32,
                &x_bias,
                &qw_pool[slot * qw_len..(slot + 1) * qw_len],
                &sc_pool[slot * sc_len..(slot + 1) * sc_len],
                qw_tile_stride,
                sc_tile_stride,
                &mut out,
            );
            black_box(out.as_ptr());
            samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
        let achieved_gb_s = if median_us > 0.0 {
            (slot_bytes as f64) / (median_us * 1_000.0)
        } else {
            0.0
        };
        rows.push(ThreadScaleSample {
            threads: pool.num_threads(),
            pool_mib,
            median_us,
            min_us,
            p90_us,
            achieved_gb_s,
            pct_of_peak: 0.0,
        });
    }
    let peak = rows.iter().map(|r| r.achieved_gb_s).fold(0.0_f64, f64::max);
    if peak > 0.0 {
        for r in &mut rows {
            r.pct_of_peak = (r.achieved_gb_s / peak) * 100.0;
        }
    }
    rows
}

/// Selects the optimal `SpinPool` thread count from a host DRAM read scaling sweep.
///
/// Picks the smallest thread count reaching `>= 93%` of peak measured RAM bandwidth,
/// preferring physical cores (`threads <= physical_cores`) before considering SMT counts.
#[must_use]
pub fn select_optimal_moe_threads(samples: &[ThreadScaleSample], physical_cores: usize) -> usize {
    let fallback = physical_cores.max(1);
    if samples.is_empty() {
        return fallback;
    }
    let peak_gb_s = samples
        .iter()
        .map(|s| s.achieved_gb_s)
        .fold(0.0_f64, f64::max);
    if !peak_gb_s.is_finite() || peak_gb_s <= 0.0 {
        return fallback;
    }
    let threshold = peak_gb_s * OPTIMAL_THREAD_BW_KNEE_FRACTION;

    let mut sorted: Vec<&ThreadScaleSample> = samples.iter().collect();
    sorted.sort_unstable_by_key(|s| s.threads);

    if let Some(best_phys) = sorted
        .iter()
        .find(|s| s.threads <= physical_cores && s.achieved_gb_s >= threshold)
    {
        return best_phys.threads;
    }
    if let Some(best_any) = sorted.iter().find(|s| s.achieved_gb_s >= threshold) {
        return best_any.threads;
    }
    sorted
        .into_iter()
        .max_by(|a, b| a.achieved_gb_s.total_cmp(&b.achieved_gb_s))
        .map_or(fallback, |s| s.threads)
}

/// Picks the fastest tested ISA for `fmt` from Cold-L3 benchmark samples.
#[must_use]
pub fn select_faster_isa(samples: &[CpuOpBenchSample], fmt: MoeWeightFormat) -> CpuIsaChoice {
    let candidates = [CpuMoeIsa::Avx512, CpuMoeIsa::Avx2, CpuMoeIsa::Scalar];
    let mut best: Option<(CpuMoeIsa, f64)> = None;

    for isa in candidates {
        let mut sum_gb_s = 0.0_f64;
        let mut count = 0usize;
        for sample in samples {
            if sample.fmt == fmt
                && sample.isa == isa
                && sample.achieved_gb_s.is_finite()
                && sample.correctness.as_ref().is_none_or(|c| c.passed)
            {
                sum_gb_s += sample.achieved_gb_s;
                count += 1;
            }
        }
        if count > 0 {
            let avg_gb_s = sum_gb_s / (count as f64);
            if best.is_none_or(|(_, best_bw)| avg_gb_s > best_bw) {
                best = Some((isa, avg_gb_s));
            }
        }
    }

    best.map_or(CpuIsaChoice::Auto, |(isa, _)| isa.to_isa_choice())
}

/// Returns the candidate ISAs to compare on the current host CPU.
#[must_use]
pub fn candidate_benchmark_isas() -> Vec<CpuMoeIsa> {
    if cpu_supports_avx512_moe() && cpu_supports_avx2_moe() {
        vec![CpuMoeIsa::Avx512, CpuMoeIsa::Avx2]
    } else {
        vec![resolve_cpu_moe_isa()]
    }
}

fn bench_host_ram_read_for_threads(
    buf: &[u64],
    isa: CpuMoeIsa,
    topo: &CpuTopology,
    threads: usize,
    iters: usize,
) -> ThreadScaleSample {
    let bytes = std::mem::size_of_val(buf);
    let mut pool = SpinPool::with_topology(threads, topo);
    pool.pin_main_thread();

    let run_pass = |pool: &mut SpinPool| -> u64 {
        let accum = AtomicU64::new(0);
        let len = buf.len();
        pool.run(|tid, nt| {
            let start = (len * tid) / nt;
            let end = (len * (tid + 1)) / nt;
            let local = sum_u64_stream(isa, &buf[start..end]);
            accum.fetch_add(local, Ordering::Relaxed);
        });
        black_box(accum.load(Ordering::Relaxed))
    };

    for _ in 0..2 {
        let _ = run_pass(&mut pool);
    }

    let mut samples_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = run_pass(&mut pool);
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
    let achieved_gb_s = if median_us > 0.0 {
        (bytes as f64) / (median_us * 1_000.0)
    } else {
        0.0
    };

    ThreadScaleSample {
        threads: pool.num_threads(),
        pool_mib: (bytes as f64) / (1024.0 * 1024.0),
        median_us,
        min_us,
        p90_us,
        achieved_gb_s,
        pct_of_peak: 0.0,
    }
}

/// Runs the Cold-L3 (`>= 256 MiB`) host DRAM sequential-read sweep across `SpinPool` thread counts.
#[must_use]
pub fn run_host_ram_sweep(
    isa: CpuMoeIsa,
    topo: &CpuTopology,
    selected_threads: usize,
    full_sweep: bool,
    iters: usize,
) -> (Vec<ThreadScaleSample>, f64) {
    let num_u64 = COLD_L3_TARGET_BYTES / std::mem::size_of::<u64>();
    let mut buf = vec![0u64; num_u64];
    {
        // Touch every page with non-zero data in parallel so Linux commits physical DRAM pages.
        let mut init_pool = SpinPool::with_topology(topo.physical_cores.max(1), topo);
        init_pool.run_chunks_mut(&mut buf, 512, |_tid, _nt, offset, chunk| {
            for (i, slot) in chunk.iter_mut().enumerate() {
                let idx = (offset + i) as u64;
                *slot = idx.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234_5678_9abc;
            }
        });
    }

    let sweep_iters = iters.clamp(6, 14);
    let counts = if full_sweep {
        build_thread_sweep(topo, selected_threads)
    } else {
        vec![selected_threads]
    };

    let mut rows: Vec<ThreadScaleSample> = counts
        .into_iter()
        .map(|t| bench_host_ram_read_for_threads(&buf, isa, topo, t, sweep_iters))
        .collect();

    let peak_gb_s = rows.iter().map(|r| r.achieved_gb_s).fold(0.0_f64, f64::max);
    if peak_gb_s > 0.0 {
        for r in &mut rows {
            r.pct_of_peak = (r.achieved_gb_s / peak_gb_s) * 100.0;
        }
    }
    (rows, peak_gb_s)
}

/// Measures the median empty `SpinPool::run` dispatch barrier latency in microseconds.
#[must_use]
pub fn measure_spin_pool_empty_launch_us(pool: &mut SpinPool, warmup: usize, iters: usize) -> f64 {
    let iters = iters.max(1);
    for _ in 0..warmup {
        pool.run(|tid, _| {
            black_box(tid);
        });
    }
    let mut samples_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        pool.run(|tid, _| {
            black_box(tid);
        });
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (median_us, _, _) = percentile_stats(&mut samples_us);
    median_us
}

fn compare_f32_outputs(actual: &[f32], reference: &[f32]) -> (usize, f32, f32) {
    let mut nan_count = 0usize;
    let mut max_abs_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_r = 0.0_f64;

    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            nan_count += 1;
            continue;
        }
        let diff = (a - r).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let af = f64::from(a);
        let rf = f64::from(r);
        dot += af * rf;
        norm_a += af * af;
        norm_r += rf * rf;
    }

    let cos_sim = if nan_count > 0 {
        0.0_f32
    } else if norm_a == 0.0 && norm_r == 0.0 {
        1.0_f32
    } else if norm_a == 0.0 || norm_r == 0.0 {
        0.0_f32
    } else {
        (dot / (norm_a.sqrt() * norm_r.sqrt())).clamp(-1.0, 1.0) as f32
    };

    (nan_count, max_abs_diff, cos_sim)
}

fn run_moe_slot(
    pool: &mut SpinPool,
    spec: &MoeOpSpec,
    isa: CpuMoeIsa,
    x_f32: &[f32],
    x_bias: &[f32],
    slot_qw: &[u32],
    slot_sc: &[u16],
    qw_tile_stride: usize,
    sc_tile_stride: usize,
    out: &mut [f32],
) {
    match (spec.kind, spec.fmt) {
        (MoeOpKind::GateUpSwiglu, MoeWeightFormat::W4A16G128) => {
            pool.run_chunks_mut(out, 16, |_tid, _nt, elem_off, chunk| {
                let tb = elem_off / 16;
                let ntiles = chunk.len() / 16;
                moe_gate_up_swiglu_w4a16(
                    isa,
                    x_f32,
                    x_bias,
                    &slot_qw[2 * tb * qw_tile_stride..],
                    &slot_sc[2 * tb * sc_tile_stride..],
                    chunk,
                    0,
                    ntiles,
                    spec.hidden,
                );
            });
        }
        (MoeOpKind::GateUpSwiglu, MoeWeightFormat::W3A16G64) => {
            pool.run_chunks_mut(out, 16, |_tid, _nt, elem_off, chunk| {
                let tb = elem_off / 16;
                let ntiles = chunk.len() / 16;
                moe_gate_up_swiglu_w3a16(
                    isa,
                    x_f32,
                    x_bias,
                    &slot_qw[2 * tb * qw_tile_stride..],
                    &slot_sc[2 * tb * sc_tile_stride..],
                    chunk,
                    0,
                    ntiles,
                    spec.hidden,
                );
            });
        }
        (MoeOpKind::Down, MoeWeightFormat::W4A16G128) => {
            pool.run_chunks_mut(out, 16, |_tid, _nt, elem_off, chunk| {
                let tb = elem_off / 16;
                let ntiles = chunk.len() / 16;
                moe_down_w4a16(
                    isa,
                    x_f32,
                    x_bias,
                    &slot_qw[tb * qw_tile_stride..],
                    &slot_sc[tb * sc_tile_stride..],
                    chunk,
                    0.5,
                    false,
                    0,
                    ntiles,
                    spec.inter,
                );
            });
        }
        (MoeOpKind::Down, MoeWeightFormat::W3A16G64) => {
            unreachable!("no W3A16 down spec")
        }
    }
}

fn verify_moe_slot_against_oracles(
    pool: &mut SpinPool,
    spec: &MoeOpSpec,
    isa: CpuMoeIsa,
    x_f32: &[f32],
    x_bias: &[f32],
    slot_qw: &[u32],
    slot_sc: &[u16],
    qw_tile_stride: usize,
    sc_tile_stride: usize,
    out_len: usize,
) -> CpuOpCorrectnessResult {
    // Canary NaN poisoning catches any unwritten tail/lane in the SIMD kernel.
    let mut out_actual = vec![f32::NAN; out_len];
    run_moe_slot(
        pool,
        spec,
        isa,
        x_f32,
        x_bias,
        slot_qw,
        slot_sc,
        qw_tile_stride,
        sc_tile_stride,
        &mut out_actual,
    );

    let mut out_scalar = vec![f32::NAN; out_len];
    run_moe_slot(
        pool,
        spec,
        CpuMoeIsa::Scalar,
        x_f32,
        x_bias,
        slot_qw,
        slot_sc,
        qw_tile_stride,
        sc_tile_stride,
        &mut out_scalar,
    );

    let (mut nan_count, mut max_abs_diff, mut cos_sim) =
        compare_f32_outputs(&out_actual, &out_scalar);
    let mut checks = vec!["scalar"];

    // When both AVX-512 and AVX2 are supported, cross-check AVX-512 <-> AVX2 directly too.
    if isa == CpuMoeIsa::Avx512 && cpu_supports_avx2_moe() {
        let mut out_avx2 = vec![f32::NAN; out_len];
        run_moe_slot(
            pool,
            spec,
            CpuMoeIsa::Avx2,
            x_f32,
            x_bias,
            slot_qw,
            slot_sc,
            qw_tile_stride,
            sc_tile_stride,
            &mut out_avx2,
        );
        let (n2, d2, c2) = compare_f32_outputs(&out_actual, &out_avx2);
        nan_count += n2;
        max_abs_diff = max_abs_diff.max(d2);
        cos_sim = cos_sim.min(c2);
        checks.push("avx2");
    }

    let passed =
        nan_count == 0 && max_abs_diff <= CPU_DIFF_MAX_ABS_TOL && cos_sim >= CPU_DIFF_MIN_COS_SIM;
    let vs_label = checks.join("+");
    let note = if passed {
        Some(format!("{} vs {vs_label}", isa.name()))
    } else {
        Some(format!(
            "{} vs {vs_label} failed (nan={nan_count}, max_diff={max_abs_diff:.3e}, cos={cos_sim:.6})",
            isa.name()
        ))
    };

    CpuOpCorrectnessResult {
        passed,
        nan_count,
        max_abs_diff,
        cos_sim,
        note,
    }
}

/// Benchmarks one Cold-L3 (`>= 256 MiB`) MoE operator across each ISA in `isas`,
/// running NaN-canary + differential correctness checks before timing.
#[must_use]
pub fn bench_moe_spec(
    pool: &mut SpinPool,
    spec: &MoeOpSpec,
    isas: &[CpuMoeIsa],
    warmup: usize,
    iters: usize,
    host_ram_ceiling_gb_s: f64,
) -> Vec<CpuOpBenchSample> {
    bench_moe_spec_with_verify(pool, spec, isas, warmup, iters, host_ram_ceiling_gb_s, true)
}

/// Benchmarks one Cold-L3 (`>= 256 MiB`) MoE operator across each ISA in `isas`,
/// with optional NaN-canary + differential correctness verification.
#[must_use]
pub fn bench_moe_spec_with_verify(
    pool: &mut SpinPool,
    spec: &MoeOpSpec,
    isas: &[CpuMoeIsa],
    warmup: usize,
    iters: usize,
    host_ram_ceiling_gb_s: f64,
    verify: bool,
) -> Vec<CpuOpBenchSample> {
    let iters = iters.max(1);
    let (n_rows, k_cols) = match spec.kind {
        MoeOpKind::GateUpSwiglu => (2 * spec.inter, spec.hidden),
        MoeOpKind::Down => (spec.hidden, spec.inter),
    };
    let qw_len = spec.fmt.qweight_u32_count(n_rows, k_cols);
    let sc_len = spec.fmt.scale_f16_count(n_rows, k_cols);
    let slot_bytes = qw_len * std::mem::size_of::<u32>() + sc_len * std::mem::size_of::<u16>();
    let num_slots = COLD_L3_TARGET_BYTES.div_ceil(slot_bytes.max(1)).max(2);
    let pool_bytes = num_slots * slot_bytes;

    let mut qw_pool = vec![0u32; num_slots * qw_len];
    let mut sc_pool = vec![0u16; num_slots * sc_len];
    pool.run_chunks_mut(&mut qw_pool, 1024, |_tid, _nt, offset, chunk| {
        let mut rng =
            0x243f_6a88_85a3_08d3_u64 ^ (offset as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for slot in chunk.iter_mut() {
            *slot = splitmix64(&mut rng) as u32;
        }
    });
    pool.run_chunks_mut(&mut sc_pool, 1024, |_tid, _nt, offset, chunk| {
        let mut rng =
            0x1319_8a2e_0370_7344_u64 ^ (offset as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for slot in chunk.iter_mut() {
            let v = next_range_f32(&mut rng, 0.01, 0.08);
            *slot = half::f16::from_f32(v).to_bits();
        }
    });

    let num_kg = k_cols / spec.fmt.group_size();
    let qw_tile_stride = num_kg * spec.fmt.u32_per_tile_group();
    let sc_tile_stride = num_kg * 16;

    let mut act_rng = 0xa409_3822_299f_31d0_u64;
    let x_f16: Vec<u16> = (0..k_cols)
        .map(|_| half::f16::from_f32(next_range_f32(&mut act_rng, -0.5, 0.5)).to_bits())
        .collect();
    let mut x_f32 = vec![0.0f32; k_cols];
    let mut x_bias = vec![0.0f32; num_kg];
    prepare_x_f32(
        resolve_cpu_moe_isa(),
        spec.fmt,
        &x_f16,
        &mut x_f32,
        &mut x_bias,
        k_cols,
    );
    if matches!(spec.kind, MoeOpKind::Down) {
        prepare_x_bias_from_f32(resolve_cpu_moe_isa(), spec.fmt, &x_f32, &mut x_bias, k_cols);
    }

    let out_len = match spec.kind {
        MoeOpKind::GateUpSwiglu => spec.inter,
        MoeOpKind::Down => spec.hidden,
    };
    let mut out = vec![f32::NAN; out_len];
    let threads = pool.num_threads();
    let mut results = Vec::with_capacity(isas.len());

    for (isa_idx, &isa) in isas.iter().enumerate() {
        let correctness = if verify {
            let slot_qw = &qw_pool[..qw_len];
            let slot_sc = &sc_pool[..sc_len];
            Some(verify_moe_slot_against_oracles(
                pool,
                spec,
                isa,
                &x_f32,
                &x_bias,
                slot_qw,
                slot_sc,
                qw_tile_stride,
                sc_tile_stride,
                out_len,
            ))
        } else {
            None
        };

        // Offset starting slot per ISA so consecutive runs never reuse L3-resident slots.
        let slot_base = (isa_idx * (warmup + iters + 1)) % num_slots;

        for w in 0..warmup {
            let slot = (slot_base + w) % num_slots;
            let slot_qw = &qw_pool[slot * qw_len..(slot + 1) * qw_len];
            let slot_sc = &sc_pool[slot * sc_len..(slot + 1) * sc_len];
            run_moe_slot(
                pool,
                spec,
                isa,
                &x_f32,
                &x_bias,
                slot_qw,
                slot_sc,
                qw_tile_stride,
                sc_tile_stride,
                &mut out,
            );
            black_box(out.as_ptr());
        }

        let mut samples_us = Vec::with_capacity(iters);
        for i in 0..iters {
            let slot = (slot_base + warmup + i) % num_slots;
            let slot_qw = &qw_pool[slot * qw_len..(slot + 1) * qw_len];
            let slot_sc = &sc_pool[slot * sc_len..(slot + 1) * sc_len];
            let t0 = Instant::now();
            run_moe_slot(
                pool,
                spec,
                isa,
                &x_f32,
                &x_bias,
                slot_qw,
                slot_sc,
                qw_tile_stride,
                sc_tile_stride,
                &mut out,
            );
            black_box(out.as_ptr());
            samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }

        let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
        let bytes_per_op = slot_bytes as u64;
        let achieved_gb_s = if median_us > 0.0 {
            (bytes_per_op as f64) / (median_us * 1_000.0)
        } else {
            0.0
        };
        let pct_of_host_ram_ceiling = if host_ram_ceiling_gb_s > 0.0 {
            (achieved_gb_s / host_ram_ceiling_gb_s) * 100.0
        } else {
            0.0
        };

        results.push(CpuOpBenchSample {
            op: spec.name.to_owned(),
            fmt: spec.fmt,
            isa,
            threads,
            num_slots,
            pool_mib: (pool_bytes as f64) / (1024.0 * 1024.0),
            median_us,
            min_us,
            p90_us,
            bytes_per_op,
            achieved_gb_s,
            pct_of_host_ram_ceiling,
            correctness,
        });
    }

    results
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Benchmarks `ReadOnlyMmap` random small-row lookup latency under `MADV_NOHUGEPAGE + MADV_RANDOM`.
pub fn bench_ple_mmap_random_lookup(
    warmup: usize,
    iters: usize,
) -> Result<PleMmapBenchSample, String> {
    let iters = iters.max(1);
    let path = env::temp_dir().join(format!("xedeek-cpu-doctor-ple-{}.bin", std::process::id()));
    let _guard = TempFileGuard { path: path.clone() };

    {
        let mut file = File::create(&path).map_err(|e| format!("create temp PLE file: {e}"))?;
        let chunk_bytes = 1024 * 1024;
        let mut chunk = vec![0u8; chunk_bytes];
        for (i, b) in chunk.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ 0xA5) & 0xFF) as u8;
        }
        let chunks = PLE_MMAP_BYTES / chunk_bytes;
        for _ in 0..chunks {
            file.write_all(&chunk)
                .map_err(|e| format!("write temp PLE file: {e}"))?;
        }
        file.flush()
            .map_err(|e| format!("flush temp PLE file: {e}"))?;
    }

    let mmap = ReadOnlyMmap::open(&path).map_err(|e| format!("open ReadOnlyMmap: {e}"))?;
    mmap.advise_nohugepage()
        .map_err(|e| format!("advise_nohugepage: {e}"))?;
    mmap.advise_random()
        .map_err(|e| format!("advise_random: {e}"))?;

    // Fault pages into OS page cache once so timed lookups measure RAM + TLB latency, not disk I/O.
    let bytes = mmap.as_bytes();
    let mut touch = 0u64;
    let mut p = 0usize;
    while p < bytes.len() {
        touch = touch.wrapping_add(u64::from(bytes[p]));
        p += 4096;
    }
    black_box(touch);

    let num_rows = mmap.len() / PLE_ROW_BYTES;
    let row_u32s = PLE_ROW_BYTES / std::mem::size_of::<u32>();
    let mut rng = 0x1234_5678_9abc_def1u64;

    let run_batch = |rng_state: &mut u64| -> Result<u32, String> {
        let mut checksum = 0u32;
        for _ in 0..PLE_LOOKUPS_PER_BATCH {
            let row = (xorshift64(rng_state) as usize) % num_rows;
            let slice = mmap
                .slice_u32(row * PLE_ROW_BYTES, row_u32s)
                .map_err(|e| format!("slice_u32: {e}"))?;
            let mut acc = 0u32;
            for &v in slice {
                acc = acc.wrapping_add(v);
            }
            checksum ^= acc;
        }
        Ok(black_box(checksum))
    };

    for _ in 0..warmup {
        let _ = run_batch(&mut rng)?;
    }

    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = run_batch(&mut rng)?;
        let ns_per_lookup = t0.elapsed().as_secs_f64() * 1e9 / (PLE_LOOKUPS_PER_BATCH as f64);
        samples_ns.push(ns_per_lookup);
    }

    let (ns_per_lookup, min_ns_per_lookup, p90_ns_per_lookup) = percentile_stats(&mut samples_ns);
    let achieved_gb_s = if ns_per_lookup > 0.0 {
        (PLE_ROW_BYTES as f64) / ns_per_lookup
    } else {
        0.0
    };

    Ok(PleMmapBenchSample {
        op: "ple_mmap_random_lookup",
        file_mib: (mmap.len() as f64) / (1024.0 * 1024.0),
        row_bytes: PLE_ROW_BYTES,
        lookups_per_batch: PLE_LOOKUPS_PER_BATCH,
        ns_per_lookup,
        min_ns_per_lookup,
        p90_ns_per_lookup,
        achieved_gb_s,
    })
}

/// Runs the full CPU doctor probe:
/// 1. Host RAM sequential read sweep (`>= 256 MiB` Cold-L3) to pick `optimal_moe_cpu_threads`.
/// 2. `SpinPool` empty-launch barrier latency measurement.
/// 3. Cold-L3 `W4A16_G128` & `W3A16_G64` ISA A/B benchmarks (`AVX-512` vs `AVX2`) to pick the faster ISA per format.
/// 4. PLE `ReadOnlyMmap` random small-row lookup latency benchmark.
#[must_use]
pub fn run_cpu_doctor_probe(threads_override: Option<usize>) -> CpuDoctorReport {
    let topo = detect_cpu_topology();
    let max_logical = topo.cpu_order.len().max(1);
    let active_isa = resolve_cpu_moe_isa();
    let initial_threads = threads_override
        .unwrap_or_else(|| topo.physical_cores.max(1))
        .clamp(1, max_logical);

    let (thread_scaling, host_ram_peak_gb_s) =
        run_host_ram_sweep(active_isa, &topo, initial_threads, true, 10);

    let optimal_moe_cpu_threads = threads_override.map_or_else(
        || {
            let moe_sweep = run_moe_gemv_thread_sweep(active_isa, &topo, 16);
            select_optimal_moe_gemv_threads(&moe_sweep, topo.physical_cores)
        },
        |t| t.clamp(1, max_logical),
    );

    let host_ram_optimal_gb_s = thread_scaling
        .iter()
        .find(|s| s.threads == optimal_moe_cpu_threads)
        .or_else(|| {
            thread_scaling
                .iter()
                .min_by_key(|s| s.threads.abs_diff(optimal_moe_cpu_threads))
        })
        .map_or(host_ram_peak_gb_s, |s| s.achieved_gb_s);

    let host = detect_cpu_host_info(&topo, optimal_moe_cpu_threads);
    let isas = candidate_benchmark_isas();

    let mut pool = SpinPool::with_topology(optimal_moe_cpu_threads, &topo);
    pool.pin_main_thread();

    let empty_launch_us = measure_spin_pool_empty_launch_us(&mut pool, 8, 64);

    let mut op_results = Vec::new();
    for spec in DOCTOR_MOE_SPECS {
        op_results.extend(bench_moe_spec(
            &mut pool,
            spec,
            &isas,
            4,
            20,
            host_ram_peak_gb_s,
        ));
    }

    let recommended_w4a16_isa = select_faster_isa(&op_results, MoeWeightFormat::W4A16G128);
    let recommended_w3a16_isa = select_faster_isa(&op_results, MoeWeightFormat::W3A16G64);
    let ple_result = bench_ple_mmap_random_lookup(4, 20).ok();

    CpuDoctorReport {
        host,
        host_ram_peak_gb_s,
        host_ram_optimal_gb_s,
        optimal_moe_cpu_threads,
        recommended_w4a16_isa,
        recommended_w3a16_isa,
        empty_launch_us,
        thread_scaling,
        op_results,
        ple_result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{cpu_moe_isa_policy, resolve_isa_choice, set_cpu_moe_isa_policy};

    fn scale_sample(threads: usize, achieved_gb_s: f64) -> ThreadScaleSample {
        ThreadScaleSample {
            threads,
            pool_mib: 256.0,
            median_us: 1000.0,
            min_us: 990.0,
            p90_us: 1020.0,
            achieved_gb_s,
            pct_of_peak: 0.0,
        }
    }

    fn op_sample(fmt: MoeWeightFormat, isa: CpuMoeIsa, achieved_gb_s: f64) -> CpuOpBenchSample {
        CpuOpBenchSample {
            op: "test_op".into(),
            fmt,
            isa,
            threads: 8,
            num_slots: 64,
            pool_mib: 256.0,
            median_us: 100.0,
            min_us: 95.0,
            p90_us: 105.0,
            bytes_per_op: 1_000_000,
            achieved_gb_s,
            pct_of_host_ram_ceiling: 80.0,
            correctness: None,
        }
    }

    #[test]
    fn select_optimal_moe_threads_picks_first_physical_knee_at_93_pct() {
        // Peak is 50.0 GB/s (93% knee = 46.5 GB/s). 8 physical cores:
        // 4T=38.0 (76%), 6T=47.0 (94% >= 93%), 8T=49.5 (99%), 16T(SMT)=50.0 (100%).
        let samples = vec![
            scale_sample(1, 18.0),
            scale_sample(2, 30.0),
            scale_sample(4, 38.0),
            scale_sample(6, 47.0),
            scale_sample(8, 49.5),
            scale_sample(16, 50.0),
        ];
        assert_eq!(select_optimal_moe_threads(&samples, 8), 6);
    }

    #[test]
    fn select_optimal_moe_threads_falls_back_to_smt_only_when_physical_below_knee() {
        // Peak is 60.0 GB/s (93% knee = 55.8 GB/s). Physical cores (<= 8) peak at 50.0 GB/s.
        let samples = vec![
            scale_sample(4, 35.0),
            scale_sample(8, 50.0),
            scale_sample(12, 57.0),
            scale_sample(16, 60.0),
        ];
        assert_eq!(select_optimal_moe_threads(&samples, 8), 12);
    }

    #[test]
    fn build_moe_gemv_thread_candidates_includes_ccx_aligned_counts() {
        // Mock Zen 2 EPYC: 15 CCXs x 4 cores = 60 physical cores (3 cores/CCX non-power-of-two case too).
        let topo_epyc = CpuTopology {
            physical_cores: 60,
            l3_domain_sizes: vec![4; 15],
            cpu_order: (0..120).collect(),
        };
        let cands = build_moe_gemv_thread_candidates(&topo_epyc);
        for required in [1, 4, 8, 12, 16, 24, 32, 48, 60] {
            assert!(
                cands.contains(&required),
                "missing CCX-aligned count {required} in {cands:?}"
            );
        }
        assert!(cands.iter().all(|&t| t <= 60));

        let topo_3core_ccx = CpuTopology {
            physical_cores: 12,
            l3_domain_sizes: vec![3, 3, 3, 3],
            cpu_order: (0..24).collect(),
        };
        let cands3 = build_moe_gemv_thread_candidates(&topo_3core_ccx);
        assert!(cands3.contains(&3));
        assert!(cands3.contains(&6));
        assert!(cands3.contains(&9));
        assert!(cands3.contains(&12));
    }

    #[test]
    fn build_moe_gemv_thread_candidates_includes_per_ccd_multiples() {
        let topo_epyc_7532 = CpuTopology {
            physical_cores: 26,
            l3_domain_sizes: vec![2, 4, 4, 3, 3, 2, 4, 4],
            cpu_order: (0..32).collect(),
        };
        let cands = build_moe_gemv_thread_candidates(&topo_epyc_7532);
        assert!(cands.contains(&8));
        assert!(cands.contains(&16));
        assert!(cands.contains(&24));
        assert!(cands.contains(&26));
        assert!(!cands.contains(&32));
    }

    #[test]
    fn select_optimal_moe_gemv_threads_prefers_lowest_latency_ccx_peak() {
        // Multi-CCX Zen 2 EPYC profile where 32T raw memcpy is fast, but real 1.08 MiB MoE GEMV
        // degrades above 12T due to cross-CCX SpinPool barrier overhead: 12T (41 GB/s) beats 32T (18 GB/s).
        let samples = vec![
            scale_sample(1, 7.5),
            scale_sample(4, 22.0),
            scale_sample(8, 38.0),
            scale_sample(12, 41.0),
            scale_sample(16, 39.2),
            scale_sample(24, 28.0),
            scale_sample(32, 18.5),
        ];
        assert_eq!(select_optimal_moe_gemv_threads(&samples, 60), 12);
    }

    #[test]
    fn select_faster_isa_picks_per_format_winner() {
        let samples = vec![
            op_sample(MoeWeightFormat::W4A16G128, CpuMoeIsa::Avx512, 42.0),
            op_sample(MoeWeightFormat::W4A16G128, CpuMoeIsa::Avx2, 48.5),
            op_sample(MoeWeightFormat::W3A16G64, CpuMoeIsa::Avx512, 51.2),
            op_sample(MoeWeightFormat::W3A16G64, CpuMoeIsa::Avx2, 44.0),
        ];
        assert_eq!(
            select_faster_isa(&samples, MoeWeightFormat::W4A16G128),
            CpuIsaChoice::Avx2
        );
        assert_eq!(
            select_faster_isa(&samples, MoeWeightFormat::W3A16G64),
            CpuIsaChoice::Avx512
        );
    }

    #[test]
    fn isa_policy_round_trip_and_safe_host_fallback() {
        // Pure fallback matrix across hypothetical CPU capabilities.
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Avx512, true, true),
            CpuMoeIsa::Avx512
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Avx512, false, true),
            CpuMoeIsa::Avx2
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Avx512, false, false),
            CpuMoeIsa::Scalar
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Avx2, true, true),
            CpuMoeIsa::Avx2
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Avx2, false, false),
            CpuMoeIsa::Scalar
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Scalar, true, true),
            CpuMoeIsa::Scalar
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Auto, true, true),
            CpuMoeIsa::Avx512
        );
        assert_eq!(
            resolve_isa_choice(CpuIsaChoice::Auto, false, true),
            CpuMoeIsa::Avx2
        );

        // Process-wide policy store/load round-trip, restoring Auto afterward.
        let prev = cpu_moe_isa_policy();
        set_cpu_moe_isa_policy(CpuIsaChoice::Avx2, CpuIsaChoice::Avx512);
        let cur = cpu_moe_isa_policy();
        assert_eq!(cur.w4a16, CpuIsaChoice::Avx2);
        assert_eq!(cur.w3a16, CpuIsaChoice::Avx512);
        set_cpu_moe_isa_policy(prev.w4a16, prev.w3a16);
    }

    #[test]
    fn select_faster_isa_skips_failed_correctness_candidate() {
        let mut fast_broken = op_sample(MoeWeightFormat::W4A16G128, CpuMoeIsa::Avx512, 99.0);
        fast_broken.correctness = Some(CpuOpCorrectnessResult {
            passed: false,
            nan_count: 1,
            max_abs_diff: 0.5,
            cos_sim: 0.0,
            note: Some("canary nan".into()),
        });
        let mut slower_ok = op_sample(MoeWeightFormat::W4A16G128, CpuMoeIsa::Avx2, 48.0);
        slower_ok.correctness = Some(CpuOpCorrectnessResult {
            passed: true,
            nan_count: 0,
            max_abs_diff: 1e-5,
            cos_sim: 1.0,
            note: Some("avx2 vs scalar".into()),
        });
        assert_eq!(
            select_faster_isa(&[fast_broken, slower_ok], MoeWeightFormat::W4A16G128),
            CpuIsaChoice::Avx2
        );
    }

    #[test]
    fn cpu_canary_and_differential_oracles_pass_w4a16_and_w3a16() {
        let topo = detect_cpu_topology();
        let mut pool = SpinPool::with_topology(2.min(topo.cpu_order.len().max(1)), &topo);
        let active_isa = resolve_cpu_moe_isa();

        let specs = [
            MoeOpSpec {
                name: "unit_w4a16_gu",
                fmt: MoeWeightFormat::W4A16G128,
                kind: MoeOpKind::GateUpSwiglu,
                hidden: 256,
                inter: 64,
            },
            MoeOpSpec {
                name: "unit_w4a16_dn",
                fmt: MoeWeightFormat::W4A16G128,
                kind: MoeOpKind::Down,
                hidden: 256,
                inter: 128,
            },
            MoeOpSpec {
                name: "unit_w3a16_gu",
                fmt: MoeWeightFormat::W3A16G64,
                kind: MoeOpKind::GateUpSwiglu,
                hidden: 256,
                inter: 64,
            },
        ];

        for spec in &specs {
            let (n_rows, k_cols) = match spec.kind {
                MoeOpKind::GateUpSwiglu => (2 * spec.inter, spec.hidden),
                MoeOpKind::Down => (spec.hidden, spec.inter),
            };
            let qw_len = spec.fmt.qweight_u32_count(n_rows, k_cols);
            let sc_len = spec.fmt.scale_f16_count(n_rows, k_cols);
            let mut rng = 0x517c_c1b7_2722_0a95_u64;
            let qw: Vec<u32> = (0..qw_len).map(|_| splitmix64(&mut rng) as u32).collect();
            let sc: Vec<u16> = (0..sc_len)
                .map(|_| half::f16::from_f32(next_range_f32(&mut rng, 0.01, 0.08)).to_bits())
                .collect();
            let x_f16: Vec<u16> = (0..k_cols)
                .map(|_| half::f16::from_f32(next_range_f32(&mut rng, -0.5, 0.5)).to_bits())
                .collect();
            let num_kg = k_cols / spec.fmt.group_size();
            let mut x_f32 = vec![0.0f32; k_cols];
            let mut x_bias = vec![0.0f32; num_kg];
            prepare_x_f32(
                active_isa,
                spec.fmt,
                &x_f16,
                &mut x_f32,
                &mut x_bias,
                k_cols,
            );
            if matches!(spec.kind, MoeOpKind::Down) {
                prepare_x_bias_from_f32(active_isa, spec.fmt, &x_f32, &mut x_bias, k_cols);
            }
            let out_len = match spec.kind {
                MoeOpKind::GateUpSwiglu => spec.inter,
                MoeOpKind::Down => spec.hidden,
            };
            let res = verify_moe_slot_against_oracles(
                &mut pool,
                spec,
                active_isa,
                &x_f32,
                &x_bias,
                &qw,
                &sc,
                num_kg * spec.fmt.u32_per_tile_group(),
                num_kg * 16,
                out_len,
            );
            assert!(res.passed, "{}: {:?}", spec.name, res);
            assert_eq!(res.nan_count, 0);
            assert!(res.max_abs_diff <= CPU_DIFF_MAX_ABS_TOL);
            assert!(res.cos_sim >= CPU_DIFF_MIN_COS_SIM);
        }
    }
}
