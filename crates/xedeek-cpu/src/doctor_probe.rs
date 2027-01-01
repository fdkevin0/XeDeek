//! CPU hardware probe, host DRAM roofline sweep, Cold-L3 MoE ISA auto-tuner, and PLE mmap benchmark.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use xedeek_sys::{
    detect_cpu_topology, host_mem_total_bytes, open_unlinked_temp_file, read_cpu_sysfs,
    CpuTopology, ReadOnlyMmap, SpinPool,
};

use crate::kernel_skeleton::{run_dn, run_gu, DownAccum, TileRange, TileWeights};
use crate::simd_util::{prepare_x_bias_from_f32, prepare_x_f32, sum_u64_stream};
use crate::types::{CpuIsa, CpuIsaChoice, MoeWeightFormat};
pub use xedeek_core::{
    evaluate_f32_differential, next_range_f32, percentile_stats, splitmix64, OpCorrectnessResult,
};

/// Minimum Cold-L3 rotation pool target (`256 MiB`) to force true host DRAM reads.
pub const MIN_COLD_L3_TARGET_BYTES: usize = 256 * 1024 * 1024;
/// Temporary mmap file size for PLE random-row lookup benchmark (`64 MiB`).
pub const PLE_MMAP_BYTES: usize = 64 * 1024 * 1024;
/// Small PLE row width in bytes (`256` FP16 values = `512 B`).
pub const PLE_ROW_BYTES: usize = 512;
/// Number of random lookups per timed batch in the PLE benchmark.
pub const PLE_LOOKUPS_PER_BATCH: usize = 1_000;
/// Knee fraction (`97%`) of peak real MoE expert GEMV GB/s used to pick CCX-optimal threads.
pub const MOE_GEMV_THREAD_KNEE_FRACTION: f64 = 0.97;
/// Representative Cold-L3 MoE expert spec used for CCX-aligned thread tuning.
pub const MOE_THREAD_SWEEP_SPEC: MoeOpSpec = MoeOpSpec::new(
    "moe_w4a16_g128_gate_up_swiglu_H2048_I512",
    MoeWeightFormat::W4A16G128,
    MoeOpKind::GateUpSwiglu,
    2048,
    512,
);
/// Default maximum absolute difference threshold for FP32-activation CPU differential checks.
pub const CPU_DIFF_MAX_ABS_TOL: f32 = 1e-3;
/// Base maximum absolute difference threshold for BF16-activation (`AVX512-BF16`) differential checks
/// (7-bit BF16 mantissa `2^-7 ≈ 7.81e-3` ULP on `O(1)` outputs).
pub const CPU_DIFF_BF16_MAX_ABS_TOL: f32 = 2.5e-2;
/// Peak-output relative tolerance for BF16-activation (`AVX512-BF16`) differential checks
/// (accommodates quadratic `silu(gate) * up` scaling on large `H=2048` dot products).
pub const CPU_DIFF_BF16_REL_TOL: f32 = 8e-3;
/// Default minimum cosine similarity threshold for CPU differential correctness checks.
pub const CPU_DIFF_MIN_COS_SIM: f32 = 0.9999;

fn diff_max_abs_tol(isa: CpuIsa, reference: &[f32]) -> f32 {
    if isa == CpuIsa::Avx512Bf16 {
        let ref_max_abs = reference
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        CPU_DIFF_BF16_MAX_ABS_TOL.max(ref_max_abs * CPU_DIFF_BF16_REL_TOL)
    } else {
        CPU_DIFF_MAX_ABS_TOL
    }
}

#[inline]
fn gb_per_sec(bytes: usize, us: f64) -> f64 {
    if us > 0.0 {
        (bytes as f64) / (us * 1_000.0)
    } else {
        0.0
    }
}

/// Detected x86-64 SIMD instruction-set feature flags.
#[expect(
    clippy::struct_excessive_bools,
    reason = "public x86-64 CPUID feature flag snapshot"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuIsaFlags {
    /// AVX-512 Foundation (`avx512f`).
    pub avx512f: bool,
    /// AVX-512 Byte and Word (`avx512bw`).
    pub avx512bw: bool,
    /// AVX-512 Vector Length (`avx512vl`).
    pub avx512vl: bool,
    /// AVX-512 VNNI (`avx512vnni`).
    pub avx512vnni: bool,
    /// AVX-512 BF16 (`avx512bf16`).
    pub avx512bf16: bool,
    /// AVX-512 VBMI (`avx512vbmi`).
    pub avx512vbmi: bool,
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
                avx512bf16: std::is_x86_feature_detected!("avx512bf16"),
                avx512vbmi: std::is_x86_feature_detected!("avx512vbmi"),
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
        let active: Vec<&str> = [
            ("avx512f", self.avx512f),
            ("avx512bw", self.avx512bw),
            ("avx512vl", self.avx512vl),
            ("avx512vnni", self.avx512vnni),
            ("avx512bf16", self.avx512bf16),
            ("avx512vbmi", self.avx512vbmi),
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
        ]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect();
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
    pub active_isa: CpuIsa,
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

/// One measurement point from a host DRAM or MoE GEMV thread-scaling sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThreadScaleSample {
    /// Number of `SpinPool` threads used.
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

impl MoeOpSpec {
    const fn new(
        name: &'static str,
        fmt: MoeWeightFormat,
        kind: MoeOpKind,
        hidden: usize,
        inter: usize,
    ) -> Self {
        Self {
            name,
            fmt,
            kind,
            hidden,
            inter,
        }
    }

    const fn dims(self) -> (usize, usize, usize) {
        match self.kind {
            MoeOpKind::GateUpSwiglu => (2 * self.inter, self.hidden, self.inter),
            MoeOpKind::Down => (self.hidden, self.inter, self.hidden),
        }
    }
}

/// Cold-L3 operator subset exercised by `run_cpu_doctor_probe` to pick W4A16 & W3A16 ISAs.
pub const DOCTOR_MOE_SPECS: &[MoeOpSpec] = &[
    MOE_THREAD_SWEEP_SPEC,
    MoeOpSpec::new(
        "moe_w4a16_g128_down_H2048_I512",
        MoeWeightFormat::W4A16G128,
        MoeOpKind::Down,
        2048,
        512,
    ),
    MoeOpSpec::new(
        "moe_w3a16_g64_gate_up_swiglu_H2048_I512",
        MoeWeightFormat::W3A16G64,
        MoeOpKind::GateUpSwiglu,
        2048,
        512,
    ),
];

/// Measured performance of one Cold-L3 CPU MoE operator on a specific ISA.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuOpBenchSample {
    /// Operator name.
    pub op: String,
    /// Weight quantization format.
    pub fmt: MoeWeightFormat,
    /// Concrete ISA executed for this measurement.
    pub isa: CpuIsa,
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
    /// Optional NaN-canary + differential oracle correctness result.
    pub correctness: Option<OpCorrectnessResult>,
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

impl CpuDoctorReport {
    /// Resolves the concrete CPU ISA selected by the dispatch policy for `fmt`.
    #[must_use]
    pub fn selected_isa_for(&self, fmt: MoeWeightFormat) -> CpuIsa {
        let choice = match fmt {
            MoeWeightFormat::W3A16G64 => self.recommended_w3a16_isa,
            MoeWeightFormat::W4A16G128 | MoeWeightFormat::W4A16G32Asym => {
                self.recommended_w4a16_isa
            }
            MoeWeightFormat::Q8G128
            | MoeWeightFormat::Mxfp4G32
            | MoeWeightFormat::Nvfp4G16
            | MoeWeightFormat::Mxfp8G32
            | MoeWeightFormat::Fp8E4M3
            | MoeWeightFormat::Iq4Xs
            | MoeWeightFormat::Q3K
            | MoeWeightFormat::Iq3Xxs
            | MoeWeightFormat::Iq3S
            | MoeWeightFormat::Q2K
            | MoeWeightFormat::Q2_0
            | MoeWeightFormat::Iq2Xxs
            | MoeWeightFormat::Iq2Xs
            | MoeWeightFormat::Iq2S => CpuIsaChoice::Auto,
        };
        let f = self.host.isa_flags;
        let base_avx512 = f.avx512f && f.avx512bw && f.avx512vl && f.f16c && f.fma;
        let supports_bf16 =
            (base_avx512 && f.avx512bf16) || self.host.active_isa == CpuIsa::Avx512Bf16;
        let supports_avx512 =
            base_avx512 || matches!(self.host.active_isa, CpuIsa::Avx512 | CpuIsa::Avx512Bf16);
        let supports_avx2 = (f.avx2 && f.f16c && f.fma)
            || matches!(
                self.host.active_isa,
                CpuIsa::Avx2 | CpuIsa::Avx512 | CpuIsa::Avx512Bf16
            );
        choice.resolve_with_caps(supports_bf16, supports_avx512, supports_avx2)
    }
}

/// Reads the first `model name` entry from `/proc/cpuinfo` (or `"unknown"`).
#[must_use]
pub fn read_cpu_model() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("model name")
                    .and_then(|rest| rest.split_once(':'))
                    .map(|(_, v)| v.trim())
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned)
            })
        })
        .unwrap_or_else(|| "unknown".into())
}

/// Parses a Linux sysfs cache size string (e.g. `"32768K"`, `"256M"`, `"1G"`, or raw bytes).
#[must_use]
pub fn parse_sysfs_cache_size_bytes(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (digits, mult) = match trimmed.as_bytes().last().copied() {
        Some(b'K' | b'k') => (&trimmed[..trimmed.len() - 1], 1024u64),
        Some(b'M' | b'm') => (&trimmed[..trimmed.len() - 1], 1024u64 * 1024),
        Some(b'G' | b'g') => (&trimmed[..trimmed.len() - 1], 1024u64 * 1024 * 1024),
        _ => (trimmed, 1u64),
    };
    digits.trim().parse::<u64>().ok()?.checked_mul(mult)
}

/// Detects aggregate L3 / last-level cache capacity across unique cache domains under `sys_cpu_dir`
/// (`/sys/devices/system/cpu/cpu*/cache/index3/{size,shared_cpu_list}`), deduplicating by `shared_cpu_list`.
#[must_use]
pub fn detect_total_llc_bytes_in(sys_cpu_dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(sys_cpu_dir) else {
        return 0;
    };
    let mut cpu_dirs: Vec<(usize, std::path::PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let id = name.strip_prefix("cpu")?.parse::<usize>().ok()?;
            Some((id, e.path()))
        })
        .collect();
    cpu_dirs.sort_unstable_by_key(|(id, _)| *id);

    let mut seen_domains = BTreeSet::new();
    let mut total_bytes = 0u64;
    for (_, cpu_dir) in cpu_dirs {
        let idx3 = cpu_dir.join("cache/index3");
        let Some(size_bytes) = fs::read_to_string(idx3.join("size"))
            .ok()
            .and_then(|s| parse_sysfs_cache_size_bytes(&s))
            .filter(|&b| b > 0)
        else {
            continue;
        };
        let domain_key = fs::read_to_string(idx3.join("shared_cpu_list"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        if seen_domains.insert(domain_key) {
            total_bytes = total_bytes.saturating_add(size_bytes);
        }
    }
    total_bytes
}

/// Detects aggregate L3 / last-level cache capacity on the local Linux host.
#[must_use]
pub fn detect_total_llc_bytes() -> u64 {
    detect_total_llc_bytes_in(Path::new("/sys/devices/system/cpu"))
}

/// Computes the Cold-L3 rotation buffer size: `max(256 MiB, 3 * total_llc_bytes).min(host_ram_bytes / 8)`.
#[must_use]
pub fn compute_cold_l3_target_bytes(total_llc_bytes: u64, host_ram_bytes: Option<u64>) -> usize {
    let desired = (MIN_COLD_L3_TARGET_BYTES as u64).max(total_llc_bytes.saturating_mul(3));
    let capped = match host_ram_bytes.filter(|&ram| ram > 0) {
        Some(ram) => desired.min(ram / 8),
        None => desired,
    };
    usize::try_from(capped).unwrap_or(usize::MAX).max(8)
}

/// Resolves the Cold-L3 probe buffer size for the local Linux host from sysfs LLC + `/proc/meminfo`.
#[must_use]
pub fn resolve_cold_l3_target_bytes() -> usize {
    compute_cold_l3_target_bytes(detect_total_llc_bytes(), host_mem_total_bytes())
}

/// Detects the number of L3/CCD domains and per-domain L3 size from Linux sysfs.
#[must_use]
pub fn detect_l3_info(cpu_order: &[usize]) -> (usize, String) {
    let mut domains = BTreeSet::new();
    let mut l3_size = None;
    for &cpu in cpu_order {
        if let Some(list) = read_cpu_sysfs(cpu, "cache/index3/shared_cpu_list") {
            domains.insert(list);
        }
        if l3_size.is_none() {
            l3_size = read_cpu_sysfs(cpu, "cache/index3/size");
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
        active_isa: CpuIsa::resolve_from_env(),
        visible_logical_cores: topo.cpu_order.len(),
        physical_cores: topo.physical_cores,
        l3_domains,
        l3_size,
        spin_pool_threads,
    }
}

/// Builds sorted thread counts for host DRAM read scaling, including cumulative CCX counts.
#[must_use]
pub fn build_thread_sweep(topo: &CpuTopology, selected_threads: usize) -> Vec<usize> {
    let max_logical = topo.cpu_order.len().max(1);
    let mut set: BTreeSet<usize> = [1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64]
        .into_iter()
        .chain(topo.ccx_cumulative_physical_counts())
        .filter(|&t| t <= max_logical)
        .collect();
    set.insert(topo.physical_cores.clamp(1, max_logical));
    set.insert(selected_threads.clamp(1, max_logical));
    set.insert(max_logical);
    set.into_iter().collect()
}

/// Builds L3/CCD-aligned physical-core thread candidates for Cold-L3 MoE expert GEMV sweeping.
#[must_use]
pub fn build_moe_gemv_thread_candidates(topo: &CpuTopology) -> Vec<usize> {
    let phys = topo.physical_cores.max(1).min(topo.cpu_order.len().max(1));
    let mut set: BTreeSet<usize> = [1, 2, 4, 6, 8, 12, 16, 24, 32]
        .into_iter()
        .filter(|&t| t <= phys)
        .collect();
    let domains = topo.l3_domain_sizes.len();
    if domains > 1 {
        set.extend((1..=3).map(|m| domains * m).filter(|&c| c <= phys));
    }
    for (idx, c) in topo
        .ccx_cumulative_physical_counts()
        .into_iter()
        .enumerate()
    {
        let ccx = idx + 1;
        if (ccx <= 4 || matches!(ccx, 6 | 8 | 12 | 16)) && c <= phys {
            set.insert(c);
        }
    }
    set.insert(phys);
    set.into_iter().collect()
}

/// Selects the smallest physical-core thread count reaching `>= 97%` of peak MoE GEMV GB/s.
#[must_use]
pub fn select_optimal_moe_gemv_threads(
    samples: &[ThreadScaleSample],
    physical_cores: usize,
) -> usize {
    let fallback = physical_cores.max(1);
    let peak = samples
        .iter()
        .map(|s| s.achieved_gb_s)
        .fold(0.0_f64, f64::max);
    if !peak.is_finite() || peak <= 0.0 {
        return fallback;
    }
    let threshold = peak * MOE_GEMV_THREAD_KNEE_FRACTION;
    let mut sorted: Vec<&ThreadScaleSample> = samples.iter().collect();
    sorted.sort_unstable_by_key(|s| s.threads);
    if let Some(best) = sorted
        .iter()
        .find(|s| s.threads <= physical_cores && s.achieved_gb_s >= threshold)
    {
        return best.threads;
    }
    sorted
        .into_iter()
        .max_by(|a, b| a.achieved_gb_s.total_cmp(&b.achieved_gb_s))
        .map_or(fallback, |s| s.threads)
}

/// Picks the fastest passing ISA for `fmt` from Cold-L3 benchmark samples.
#[must_use]
pub fn select_faster_isa(samples: &[CpuOpBenchSample], fmt: MoeWeightFormat) -> CpuIsaChoice {
    [
        CpuIsa::Avx512Bf16,
        CpuIsa::Avx512,
        CpuIsa::Avx2,
        CpuIsa::Scalar,
    ]
    .into_iter()
    .filter_map(|isa| {
        let mut vals = samples
            .iter()
            .filter(|s| {
                s.fmt == fmt
                    && s.isa == isa
                    && s.achieved_gb_s.is_finite()
                    && s.correctness.as_ref().is_none_or(|c| c.passed)
            })
            .map(|s| s.achieved_gb_s)
            .peekable();
        vals.peek()?;
        let (sum, cnt) = vals.fold((0.0_f64, 0usize), |(a, n), v| (a + v, n + 1));
        Some((isa, sum / cnt as f64))
    })
    .max_by(|a, b| a.1.total_cmp(&b.1))
    .map_or(CpuIsaChoice::Auto, |(isa, _)| isa.to_choice())
}

/// Returns the candidate ISAs to compare on the current host CPU.
#[must_use]
pub fn candidate_benchmark_isas() -> Vec<CpuIsa> {
    if CpuIsa::supports_avx512_bf16() && CpuIsa::supports_avx2() {
        vec![CpuIsa::Avx512Bf16, CpuIsa::Avx512, CpuIsa::Avx2]
    } else if CpuIsa::supports_avx512() && CpuIsa::supports_avx2() {
        vec![CpuIsa::Avx512, CpuIsa::Avx2]
    } else {
        vec![CpuIsa::resolve_from_env()]
    }
}

struct ColdL3MoeFixture {
    spec: MoeOpSpec,
    qw_len: usize,
    sc_len: usize,
    slot_bytes: usize,
    num_slots: usize,
    qw_tile_stride: usize,
    sc_tile_stride: usize,
    out_len: usize,
    qw_pool: Vec<u32>,
    sc_pool: Vec<u16>,
    x_f32: Vec<f32>,
    x_bias: Vec<f32>,
}

impl ColdL3MoeFixture {
    fn new(spec: MoeOpSpec, prep_isa: CpuIsa, init_pool: &mut SpinPool, min_slots: usize) -> Self {
        let (n_rows, k_cols, out_len) = spec.dims();
        let qw_len = spec.fmt.qweight_u32_count(n_rows, k_cols);
        let sc_len = spec.fmt.scale_f16_count(n_rows, k_cols);
        let slot_bytes = qw_len * 4 + sc_len * 2;
        let num_slots = if min_slots == 1 {
            1
        } else {
            resolve_cold_l3_target_bytes()
                .div_ceil(slot_bytes.max(1))
                .max(min_slots)
        };

        let mut qw_pool = vec![0u32; num_slots * qw_len];
        let mut sc_pool = vec![0u16; num_slots * sc_len];
        init_pool.run_chunks_mut(&mut qw_pool, 1024, |_, _, off, chunk| {
            let mut rng =
                0x243f_6a88_85a3_08d3_u64 ^ (off as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            chunk.fill_with(|| splitmix64(&mut rng) as u32);
        });
        init_pool.run_chunks_mut(&mut sc_pool, 1024, |_, _, off, chunk| {
            let mut rng =
                0x1319_8a2e_0370_7344_u64 ^ (off as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            chunk.fill_with(|| half::f16::from_f32(next_range_f32(&mut rng, 0.01, 0.08)).to_bits());
        });

        let num_kg = k_cols / spec.fmt.group_size();
        let mut act_rng = 0xa409_3822_299f_31d0_u64;
        let x_f16: Vec<u16> = (0..k_cols)
            .map(|_| half::f16::from_f32(next_range_f32(&mut act_rng, -0.5, 0.5)).to_bits())
            .collect();
        let mut x_f32 = vec![0.0f32; k_cols];
        let mut x_bias = vec![0.0f32; num_kg];
        prepare_x_f32(prep_isa, spec.fmt, &x_f16, &mut x_f32, &mut x_bias, k_cols);
        if matches!(spec.kind, MoeOpKind::Down) {
            prepare_x_bias_from_f32(prep_isa, spec.fmt, &x_f32, &mut x_bias, k_cols);
        }

        Self {
            spec,
            qw_len,
            sc_len,
            slot_bytes,
            num_slots,
            qw_tile_stride: num_kg * spec.fmt.u32_per_tile_group(),
            sc_tile_stride: num_kg * 16,
            out_len,
            qw_pool,
            sc_pool,
            x_f32,
            x_bias,
        }
    }

    fn pool_mib(&self) -> f64 {
        ((self.num_slots * self.slot_bytes) as f64) / (1024.0 * 1024.0)
    }

    fn run_slot(&self, pool: &mut SpinPool, isa: CpuIsa, slot: usize, out: &mut [f32]) {
        let slot_qw = &self.qw_pool[slot * self.qw_len..(slot + 1) * self.qw_len];
        let slot_sc = &self.sc_pool[slot * self.sc_len..(slot + 1) * self.sc_len];
        let (spec, qw_s, sc_s) = (self.spec, self.qw_tile_stride, self.sc_tile_stride);
        pool.run_chunks_mut(out, 16, |_tid, _nt, elem_off, chunk| {
            let (tb, ntiles) = (elem_off / 16, chunk.len() / 16);
            match spec.kind {
                MoeOpKind::GateUpSwiglu => run_gu(
                    isa,
                    spec.fmt,
                    &self.x_f32,
                    &self.x_bias,
                    TileWeights {
                        qw: &slot_qw[2 * tb * qw_s..],
                        sc: &slot_sc[2 * tb * sc_s..],
                    },
                    chunk,
                    TileRange {
                        begin: 0,
                        end: ntiles,
                        k: spec.hidden,
                    },
                ),
                MoeOpKind::Down => {
                    let h = chunk.len();
                    run_dn(
                        isa,
                        spec.fmt,
                        &self.x_f32,
                        &self.x_bias,
                        TileWeights {
                            qw: &slot_qw[tb * qw_s..],
                            sc: &slot_sc[tb * sc_s..],
                        },
                        DownAccum {
                            token_indices: &[0],
                            route_weights: &[0.5],
                            y: chunk,
                            hidden: h,
                            acc: false,
                        },
                        TileRange {
                            begin: 0,
                            end: ntiles,
                            k: spec.inter,
                        },
                    );
                }
            }
        });
    }

    fn run_slot0(&self, pool: &mut SpinPool, isa: CpuIsa) -> Vec<f32> {
        let mut out = vec![f32::NAN; self.out_len];
        self.run_slot(pool, isa, 0, &mut out);
        out
    }

    fn verify_slot0(&self, pool: &mut SpinPool, isa: CpuIsa) -> OpCorrectnessResult {
        let actual = self.run_slot0(pool, isa);
        let mut refs = vec![(CpuIsa::Scalar, "scalar")];
        if matches!(isa, CpuIsa::Avx512 | CpuIsa::Avx512Bf16) && CpuIsa::supports_avx2() {
            refs.push((CpuIsa::Avx2, "avx2"));
        }
        let (mut nan_count, mut max_abs_diff, mut cos_sim, mut all_passed) =
            (0usize, 0.0f32, 1.0f32, true);
        let mut labels = Vec::with_capacity(refs.len());
        for (ref_isa, label) in refs {
            let reference = self.run_slot0(pool, ref_isa);
            let max_abs_tol = diff_max_abs_tol(isa, &reference);
            let r = evaluate_f32_differential(
                &actual,
                &reference,
                max_abs_tol,
                CPU_DIFF_MIN_COS_SIM,
                label,
            );
            all_passed &= r.passed;
            nan_count += r.nan_count;
            max_abs_diff = max_abs_diff.max(r.max_abs_diff);
            cos_sim = cos_sim.min(r.cos_sim);
            labels.push(label);
        }
        let passed = all_passed && nan_count == 0 && cos_sim >= CPU_DIFF_MIN_COS_SIM;
        let vs = labels.join("+");
        OpCorrectnessResult {
            passed,
            nan_count,
            max_abs_diff,
            cos_sim,
            note: Some(if passed {
                format!("{} vs {vs}", isa.name())
            } else {
                format!(
                    "{} vs {vs} failed (nan={nan_count}, max_diff={max_abs_diff:.3e}, cos={cos_sim:.6})",
                    isa.name()
                )
            }),
        }
    }
}

fn try_measure_us_stats<E>(
    warmup: usize,
    iters: usize,
    mut f: impl FnMut(usize) -> Result<(), E>,
) -> Result<(f64, f64, f64), E> {
    for w in 0..warmup {
        f(w)?;
    }
    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        let t0 = Instant::now();
        f(warmup + i)?;
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    Ok(percentile_stats(&mut samples))
}

fn measure_us_stats(warmup: usize, iters: usize, mut f: impl FnMut(usize)) -> (f64, f64, f64) {
    let Ok(stats) = try_measure_us_stats::<std::convert::Infallible>(warmup, iters, |step| {
        f(step);
        Ok(())
    });
    stats
}

fn sweep_thread_scale(
    topo: &CpuTopology,
    candidates: Vec<usize>,
    bytes_per_pass: usize,
    pool_mib: f64,
    warmup: usize,
    iters: usize,
    mut run_step: impl FnMut(usize, &mut SpinPool, usize),
) -> (Vec<ThreadScaleSample>, f64) {
    let mut rows: Vec<ThreadScaleSample> = candidates
        .into_iter()
        .enumerate()
        .map(|(idx, threads)| {
            let mut pool = SpinPool::with_topology(threads, topo);
            pool.pin_main_thread();
            let (median_us, min_us, p90_us) =
                measure_us_stats(warmup, iters, |step| run_step(idx, &mut pool, step));
            ThreadScaleSample {
                threads: pool.num_threads(),
                pool_mib,
                median_us,
                min_us,
                p90_us,
                achieved_gb_s: gb_per_sec(bytes_per_pass, median_us),
                pct_of_peak: 0.0,
            }
        })
        .collect();
    let peak = rows.iter().map(|r| r.achieved_gb_s).fold(0.0_f64, f64::max);
    if peak > 0.0 {
        for r in &mut rows {
            r.pct_of_peak = (r.achieved_gb_s / peak) * 100.0;
        }
    }
    (rows, peak)
}

/// Sweeps Cold-L3 MoE expert GEMV latency across CCX-aligned thread counts.
#[must_use]
pub fn run_moe_gemv_thread_sweep(
    isa: CpuIsa,
    topo: &CpuTopology,
    iters: usize,
) -> Vec<ThreadScaleSample> {
    let iters = iters.max(4);
    let mut init_pool = SpinPool::with_topology(topo.physical_cores.max(1), topo);
    let fix = ColdL3MoeFixture::new(MOE_THREAD_SWEEP_SPEC, isa, &mut init_pool, 2);
    drop(init_pool);

    let mut out = vec![0.0f32; fix.out_len];
    let warmup = 4usize;
    sweep_thread_scale(
        topo,
        build_moe_gemv_thread_candidates(topo),
        fix.slot_bytes,
        fix.pool_mib(),
        warmup,
        iters,
        |idx, pool, step| {
            let slot = (idx * (warmup + iters + 1) + step) % fix.num_slots;
            fix.run_slot(pool, isa, slot, &mut out);
            black_box(out.as_ptr());
        },
    )
    .0
}

/// Runs the Cold-L3 (`>= 256 MiB`) host DRAM sequential-read sweep across `SpinPool` thread counts.
#[must_use]
pub fn run_host_ram_sweep(
    isa: CpuIsa,
    topo: &CpuTopology,
    selected_threads: usize,
    iters: usize,
) -> (Vec<ThreadScaleSample>, f64) {
    let target_bytes = resolve_cold_l3_target_bytes();
    let mut buf = vec![0u64; (target_bytes / 8).max(1)];
    {
        let mut init_pool = SpinPool::with_topology(topo.physical_cores.max(1), topo);
        init_pool.run_chunks_mut(&mut buf, 512, |_tid, _nt, offset, chunk| {
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = ((offset + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ 0x55aa_1234_5678_9abc;
            }
        });
    }
    let bytes = std::mem::size_of_val(buf.as_slice());
    let len = buf.len();
    sweep_thread_scale(
        topo,
        build_thread_sweep(topo, selected_threads),
        bytes,
        (bytes as f64) / (1024.0 * 1024.0),
        2,
        iters.clamp(6, 14),
        |_, pool, _| {
            let accum = AtomicU64::new(0);
            pool.run(|tid, nt| {
                let local = sum_u64_stream(isa, &buf[(len * tid) / nt..(len * (tid + 1)) / nt]);
                accum.fetch_add(local, Ordering::Relaxed);
            });
            black_box(accum.load(Ordering::Relaxed));
        },
    )
}

/// Measures the median empty `SpinPool::run` dispatch barrier latency in microseconds.
#[must_use]
pub fn measure_spin_pool_empty_launch_us(pool: &mut SpinPool, warmup: usize, iters: usize) -> f64 {
    measure_us_stats(warmup, iters.max(1), |_| {
        pool.run(|tid, _| {
            black_box(tid);
        });
    })
    .0
}

/// Benchmarks one Cold-L3 MoE operator across `isas` with NaN-canary + differential checks.
#[must_use]
pub fn bench_moe_spec(
    pool: &mut SpinPool,
    spec: &MoeOpSpec,
    isas: &[CpuIsa],
    warmup: usize,
    iters: usize,
    host_ram_ceiling_gb_s: f64,
) -> Vec<CpuOpBenchSample> {
    let iters = iters.max(1);
    let fix = ColdL3MoeFixture::new(*spec, CpuIsa::resolve_from_env(), pool, 2);
    let mut out = vec![f32::NAN; fix.out_len];
    let threads = pool.num_threads();

    isas.iter()
        .enumerate()
        .map(|(isa_idx, &isa)| {
            let correctness = Some(fix.verify_slot0(pool, isa));
            let slot_base = (isa_idx * (warmup + iters + 1)) % fix.num_slots;
            let (median_us, min_us, p90_us) = measure_us_stats(warmup, iters, |step| {
                fix.run_slot(pool, isa, (slot_base + step) % fix.num_slots, &mut out);
                black_box(out.as_ptr());
            });
            let achieved_gb_s = gb_per_sec(fix.slot_bytes, median_us);
            CpuOpBenchSample {
                op: spec.name.to_owned(),
                fmt: spec.fmt,
                isa,
                threads,
                num_slots: fix.num_slots,
                pool_mib: fix.pool_mib(),
                median_us,
                min_us,
                p90_us,
                bytes_per_op: fix.slot_bytes as u64,
                achieved_gb_s,
                pct_of_host_ram_ceiling: if host_ram_ceiling_gb_s > 0.0 {
                    (achieved_gb_s / host_ram_ceiling_gb_s) * 100.0
                } else {
                    0.0
                },
                correctness,
            }
        })
        .collect()
}

/// Benchmarks `ReadOnlyMmap` random small-row lookup latency under `MADV_NOHUGEPAGE + MADV_RANDOM`.
pub fn bench_ple_mmap_random_lookup(
    warmup: usize,
    iters: usize,
) -> Result<PleMmapBenchSample, String> {
    let mut file = open_unlinked_temp_file(&env::temp_dir())
        .map_err(|e| format!("create temp PLE file: {e}"))?;
    let chunk: Vec<u8> = (0usize..1024 * 1024)
        .map(|i| ((i.wrapping_mul(31) ^ 0xA5) & 0xFF) as u8)
        .collect();
    for _ in 0..(PLE_MMAP_BYTES / chunk.len()) {
        file.write_all(&chunk)
            .map_err(|e| format!("write temp PLE file: {e}"))?;
    }
    file.flush()
        .map_err(|e| format!("flush temp PLE file: {e}"))?;

    let mmap = ReadOnlyMmap::from_file(&file).map_err(|e| format!("open ReadOnlyMmap: {e}"))?;
    drop(file);
    mmap.advise_nohugepage()
        .map_err(|e| format!("advise_nohugepage: {e}"))?;
    mmap.advise_random()
        .map_err(|e| format!("advise_random: {e}"))?;
    black_box(
        mmap.as_bytes()
            .iter()
            .step_by(4096)
            .fold(0u64, |acc, &b| acc.wrapping_add(u64::from(b))),
    );

    let (num_rows, row_u32s) = (mmap.len() / PLE_ROW_BYTES, PLE_ROW_BYTES / 4);
    let mut rng = 0x1234_5678_9abc_def1u64;
    let (med_us, min_us, p90_us) = try_measure_us_stats(warmup, iters.max(1), |_| {
        let mut checksum = 0u32;
        for _ in 0..PLE_LOOKUPS_PER_BATCH {
            let row = (splitmix64(&mut rng) as usize) % num_rows;
            let slice = mmap
                .slice_u32(row * PLE_ROW_BYTES, row_u32s)
                .map_err(|e| format!("slice_u32: {e}"))?;
            checksum ^= slice.iter().fold(0u32, |a, &v| a.wrapping_add(v));
        }
        black_box(checksum);
        Ok::<(), String>(())
    })?;
    let scale = 1_000.0 / (PLE_LOOKUPS_PER_BATCH as f64);
    let (ns_per_lookup, min_ns_per_lookup, p90_ns_per_lookup) =
        (med_us * scale, min_us * scale, p90_us * scale);
    Ok(PleMmapBenchSample {
        op: "ple_mmap_random_lookup",
        file_mib: (mmap.len() as f64) / (1024.0 * 1024.0),
        row_bytes: PLE_ROW_BYTES,
        lookups_per_batch: PLE_LOOKUPS_PER_BATCH,
        ns_per_lookup,
        min_ns_per_lookup,
        p90_ns_per_lookup,
        achieved_gb_s: if ns_per_lookup > 0.0 {
            (PLE_ROW_BYTES as f64) / ns_per_lookup
        } else {
            0.0
        },
    })
}

/// Runs the full CPU doctor probe: host RAM sweep, `SpinPool` floor, Cold-L3 ISA A/B, and PLE mmap.
#[must_use]
pub fn run_cpu_doctor_probe(threads_override: Option<usize>) -> CpuDoctorReport {
    let topo = detect_cpu_topology();
    let max_logical = topo.cpu_order.len().max(1);
    let active_isa = CpuIsa::resolve_from_env();
    let initial_threads = threads_override
        .unwrap_or_else(|| topo.physical_cores.max(1))
        .clamp(1, max_logical);

    let (thread_scaling, host_ram_peak_gb_s) =
        run_host_ram_sweep(active_isa, &topo, initial_threads, 10);
    let optimal_moe_cpu_threads = threads_override.map_or_else(
        || {
            select_optimal_moe_gemv_threads(
                &run_moe_gemv_thread_sweep(active_isa, &topo, 16),
                topo.physical_cores,
            )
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
    let op_results: Vec<CpuOpBenchSample> = DOCTOR_MOE_SPECS
        .iter()
        .flat_map(|spec| bench_moe_spec(&mut pool, spec, &isas, 4, 20, host_ram_peak_gb_s))
        .collect();

    CpuDoctorReport {
        host,
        host_ram_peak_gb_s,
        host_ram_optimal_gb_s,
        optimal_moe_cpu_threads,
        recommended_w4a16_isa: select_faster_isa(&op_results, MoeWeightFormat::W4A16G128),
        recommended_w3a16_isa: select_faster_isa(&op_results, MoeWeightFormat::W3A16G64),
        empty_launch_us,
        thread_scaling,
        op_results,
        ple_result: bench_ple_mmap_random_lookup(4, 20).ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{cpu_moe_isa_policy, set_cpu_moe_isa_policy};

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

    fn op_sample(fmt: MoeWeightFormat, isa: CpuIsa, achieved_gb_s: f64) -> CpuOpBenchSample {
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

    fn assert_oracle_passes(pool: &mut SpinPool, isa: CpuIsa, spec: MoeOpSpec) {
        let fix = ColdL3MoeFixture::new(spec, isa, pool, 1);
        let res = fix.verify_slot0(pool, isa);
        assert!(res.passed, "{}: {:?}", spec.name, res.note);
        assert_eq!(res.nan_count, 0, "{}", spec.name);
        assert!(res.cos_sim >= CPU_DIFF_MIN_COS_SIM, "{}", spec.name);
    }

    #[test]
    fn build_moe_gemv_thread_candidates_includes_ccx_aligned_counts() {
        let cands = build_moe_gemv_thread_candidates(&CpuTopology {
            physical_cores: 60,
            l3_domain_sizes: vec![4; 15],
            cpu_order: (0..120).collect(),
        });
        assert!([1, 4, 8, 12, 16, 24, 32, 48, 60]
            .iter()
            .all(|r| cands.contains(r)));
        assert!(cands.iter().all(|&t| t <= 60));

        let cands3 = build_moe_gemv_thread_candidates(&CpuTopology {
            physical_cores: 12,
            l3_domain_sizes: vec![3, 3, 3, 3],
            cpu_order: (0..24).collect(),
        });
        assert!([3, 6, 9, 12].iter().all(|r| cands3.contains(r)));
    }

    #[test]
    fn build_moe_gemv_thread_candidates_includes_per_ccd_multiples() {
        let cands = build_moe_gemv_thread_candidates(&CpuTopology {
            physical_cores: 26,
            l3_domain_sizes: vec![2, 4, 4, 3, 3, 2, 4, 4],
            cpu_order: (0..32).collect(),
        });
        assert!([8, 16, 24, 26].iter().all(|r| cands.contains(r)));
        assert!(!cands.contains(&32));
    }

    #[test]
    fn select_optimal_moe_gemv_threads_prefers_lowest_latency_ccx_peak() {
        let samples = [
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
        let samples = [
            op_sample(MoeWeightFormat::W4A16G128, CpuIsa::Avx512, 42.0),
            op_sample(MoeWeightFormat::W4A16G128, CpuIsa::Avx2, 48.5),
            op_sample(MoeWeightFormat::W3A16G64, CpuIsa::Avx512, 51.2),
            op_sample(MoeWeightFormat::W3A16G64, CpuIsa::Avx2, 44.0),
        ];
        assert_eq!(
            select_faster_isa(&samples, MoeWeightFormat::W4A16G128),
            CpuIsaChoice::Fixed(CpuIsa::Avx2)
        );
        assert_eq!(
            select_faster_isa(&samples, MoeWeightFormat::W3A16G64),
            CpuIsaChoice::Fixed(CpuIsa::Avx512)
        );
    }

    #[test]
    fn isa_policy_round_trip_and_safe_host_fallback() {
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx512).resolve_with_caps(false, true, true),
            CpuIsa::Avx512
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx512).resolve_with_caps(false, false, true),
            CpuIsa::Avx2
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx512).resolve_with_caps(false, false, false),
            CpuIsa::Scalar
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx2).resolve_with_caps(false, true, true),
            CpuIsa::Avx2
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx2).resolve_with_caps(false, false, false),
            CpuIsa::Scalar
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Scalar).resolve_with_caps(false, true, true),
            CpuIsa::Scalar
        );
        assert_eq!(
            CpuIsaChoice::Auto.resolve_with_caps(false, true, true),
            CpuIsa::Avx512
        );
        assert_eq!(
            CpuIsaChoice::Auto.resolve_with_caps(false, false, true),
            CpuIsa::Avx2
        );
        assert_eq!(
            CpuIsaChoice::Auto.resolve_with_caps(true, true, true),
            CpuIsa::Avx512Bf16
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx512).resolve_with_caps(true, true, true),
            CpuIsa::Avx512Bf16
        );
        assert_eq!(
            CpuIsaChoice::Auto.resolve_with_caps(false, false, false),
            CpuIsa::Scalar
        );
        assert_eq!(
            CpuIsaChoice::Fixed(CpuIsa::Avx2).resolve_with_caps(true, true, true),
            CpuIsa::Avx2
        );
        assert_eq!(CpuIsa::Avx512Bf16.name(), "AVX-512 BF16");
        assert_eq!(
            CpuIsa::Avx512Bf16.to_choice(),
            CpuIsaChoice::Fixed(CpuIsa::Avx512Bf16)
        );

        let prev = cpu_moe_isa_policy();
        set_cpu_moe_isa_policy(
            CpuIsaChoice::Fixed(CpuIsa::Avx2),
            CpuIsaChoice::Fixed(CpuIsa::Avx512),
        );
        let cur = cpu_moe_isa_policy();
        assert_eq!(
            (cur.w4a16, cur.w3a16),
            (
                CpuIsaChoice::Fixed(CpuIsa::Avx2),
                CpuIsaChoice::Fixed(CpuIsa::Avx512)
            )
        );
        set_cpu_moe_isa_policy(prev.w4a16, prev.w3a16);
    }

    #[test]
    fn select_faster_isa_skips_failed_correctness_candidate() {
        let mut fast_broken = op_sample(MoeWeightFormat::W4A16G128, CpuIsa::Avx512, 99.0);
        fast_broken.correctness = Some(OpCorrectnessResult {
            passed: false,
            nan_count: 1,
            max_abs_diff: 0.5,
            cos_sim: 0.0,
            note: Some("canary nan".into()),
        });
        let mut slower_ok = op_sample(MoeWeightFormat::W4A16G128, CpuIsa::Avx2, 48.0);
        slower_ok.correctness = Some(OpCorrectnessResult {
            passed: true,
            nan_count: 0,
            max_abs_diff: 1e-5,
            cos_sim: 1.0,
            note: Some("avx2 vs scalar".into()),
        });
        assert_eq!(
            select_faster_isa(&[fast_broken, slower_ok], MoeWeightFormat::W4A16G128),
            CpuIsaChoice::Fixed(CpuIsa::Avx2)
        );
    }

    #[test]
    fn cpu_canary_and_differential_oracles_pass_w4a16_and_w3a16() {
        let topo = detect_cpu_topology();
        let mut pool = SpinPool::with_topology(2.min(topo.cpu_order.len().max(1)), &topo);
        let isa = CpuIsa::resolve_from_env();
        assert_oracle_passes(
            &mut pool,
            isa,
            MoeOpSpec::new(
                "unit_w4a16_gu",
                MoeWeightFormat::W4A16G128,
                MoeOpKind::GateUpSwiglu,
                256,
                64,
            ),
        );
        assert_oracle_passes(
            &mut pool,
            isa,
            MoeOpSpec::new(
                "unit_w4a16_dn",
                MoeWeightFormat::W4A16G128,
                MoeOpKind::Down,
                256,
                128,
            ),
        );
        assert_oracle_passes(
            &mut pool,
            isa,
            MoeOpSpec::new(
                "unit_w3a16_gu",
                MoeWeightFormat::W3A16G64,
                MoeOpKind::GateUpSwiglu,
                256,
                64,
            ),
        );
    }

    struct TempDirGuard(std::path::PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "xedeek_cpu_llc_{}_{}_{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("mkdir temp llc dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_fake_l3_cpu(root: &Path, cpu_id: usize, size: &str, shared_cpu_list: &str) {
        let dir = root.join(format!("cpu{cpu_id}/cache/index3"));
        fs::create_dir_all(&dir).expect("mkdir index3");
        fs::write(dir.join("size"), format!("{size}\n")).expect("write size");
        fs::write(dir.join("shared_cpu_list"), format!("{shared_cpu_list}\n"))
            .expect("write shared_cpu_list");
    }

    fn write_fake_l3_domain(root: &Path, cpus: &[usize], size: &str, shared_cpu_list: &str) {
        for &cpu_id in cpus {
            write_fake_l3_cpu(root, cpu_id, size, shared_cpu_list);
        }
    }

    #[test]
    fn dynamic_llc_probe_handles_32mib_256mib_multi_domain_and_small_ram_cap() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        assert_eq!(parse_sysfs_cache_size_bytes("32768K\n"), Some(32 * MIB));
        assert_eq!(parse_sysfs_cache_size_bytes("256M"), Some(256 * MIB));
        assert_eq!(parse_sysfs_cache_size_bytes("1G"), Some(GIB));
        assert_eq!(parse_sysfs_cache_size_bytes("invalid"), None);

        // 32 MiB LLC on 64 GiB RAM -> floored at 256 MiB.
        assert_eq!(
            compute_cold_l3_target_bytes(32 * MIB, Some(64 * GIB)),
            (256 * MIB) as usize
        );
        // 256 MiB LLC on 64 GiB RAM -> 3x LLC = 768 MiB.
        assert_eq!(
            compute_cold_l3_target_bytes(256 * MIB, Some(64 * GIB)),
            (768 * MIB) as usize
        );
        // Small-RAM capping: 256 MiB LLC on 4 GiB RAM -> capped at host_ram / 8 = 512 MiB.
        assert_eq!(
            compute_cold_l3_target_bytes(256 * MIB, Some(4 * GIB)),
            (512 * MIB) as usize
        );
        // Small-RAM capping below 256 MiB floor: 32 MiB LLC on 1 GiB RAM -> 128 MiB.
        assert_eq!(
            compute_cold_l3_target_bytes(32 * MIB, Some(GIB)),
            (128 * MIB) as usize
        );

        // Multi-domain deduplication: 4 unique 64 MiB L3 domains shared across 4 CPUs each = 256 MiB total.
        let tmp = TempDirGuard::new("multi_domain");
        write_fake_l3_domain(tmp.path(), &[0, 1, 2, 3], "65536K", "0-3");
        write_fake_l3_domain(tmp.path(), &[4, 5, 6, 7], "65536K", "4-7");
        write_fake_l3_domain(tmp.path(), &[8, 9, 10, 11], "65536K", "8-11");
        write_fake_l3_domain(tmp.path(), &[12, 13, 14, 15], "65536K", "12-15");
        let total_llc = detect_total_llc_bytes_in(tmp.path());
        assert_eq!(total_llc, 256 * MIB);
        assert_eq!(
            compute_cold_l3_target_bytes(total_llc, Some(64 * GIB)),
            (768 * MIB) as usize
        );
    }

    #[test]
    fn bf16_differential_tol_scales_with_output_amplitude_and_passes_doctor_swiglu_spec() {
        assert_eq!(
            diff_max_abs_tol(CpuIsa::Avx512, &[100.0]),
            CPU_DIFF_MAX_ABS_TOL
        );
        assert_eq!(
            diff_max_abs_tol(CpuIsa::Avx512Bf16, &[1.0]),
            CPU_DIFF_BF16_MAX_ABS_TOL
        );
        assert!(
            (diff_max_abs_tol(CpuIsa::Avx512Bf16, &[-30.0, 2.0]) - 30.0 * CPU_DIFF_BF16_REL_TOL)
                .abs()
                < 1e-6
        );
        let topo = detect_cpu_topology();
        let mut pool = SpinPool::with_topology(2.min(topo.cpu_order.len().max(1)), &topo);
        assert_oracle_passes(&mut pool, CpuIsa::resolve_from_env(), MOE_THREAD_SWEEP_SPEC);
    }
}
