//! Hardware profile persistence, ISA/thread dispatch policy, and first-principles
//! operator health classification for `xedeek doctor`.
//!
//! Persisted at `$XDG_STATE_HOME/xedeek/hardware_profile.json` via
//! [`HardwareProfileStore`], keyed by [`HardwareFingerprint`] so driver upgrades,
//! GPU swaps, or LXC `cpuset` changes automatically invalidate stale profiles.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::{write_atomic, CoreError};

/// Current JSON schema version for [`HardwareProfileStore`].
pub const HARDWARE_PROFILE_SCHEMA_VERSION: u32 = 1;

/// Half-duplex read/write bandwidth derating factor (`tRTW`/`tWTR` turnaround).
pub const READ_WRITE_SYMMETRIC_BW_FACTOR: f64 = 0.75;

/// Minimum Speed-of-Light efficiency percentage for bandwidth- and compute-bound operators.
pub const DEFAULT_OP_EFFICIENCY_THRESHOLD_PCT: f64 = 65.0;

/// Minimum Speed-of-Light efficiency percentage for launch-latency-bound operators.
pub const LATENCY_BOUND_EFFICIENCY_THRESHOLD_PCT: f64 = 50.0;

/// Unique host hardware & driver fingerprint used to key persisted [`HardwareProfile`] entries.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    /// GPU PCI vendor ID (e.g. `0x8086` for Intel, `0` if CPU-only).
    pub gpu_vendor_id: u32,
    /// GPU PCI device ID (e.g. `0x56a0` for Arc A770, `0` if CPU-only).
    pub gpu_device_id: u32,
    /// GPU driver version string (e.g. `"1.6.37020"` or kernel `xe` version).
    pub gpu_driver: String,
    /// Host CPU model name (e.g. `"AMD Ryzen 9 7950X 16-Core Processor"`).
    pub cpu_model: String,
    /// Number of logical cores visible in the process `cpuset` / `sched_getaffinity` mask.
    pub cpuset_cores: usize,
}

impl HardwareFingerprint {
    /// Returns `true` when the fingerprint has a non-empty CPU model and positive `cpuset_cores`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        !self.cpu_model.is_empty() && self.cpuset_cores > 0
    }
}

/// Preferred CPU SIMD instruction set for cold-MoE kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuIsaChoice {
    /// Select the highest ISA supported by the host CPU at runtime.
    #[default]
    Auto,
    /// Prefer AVX-512 (`avx512f + avx512bw + avx512vl + f16c + fma`), with safe host fallback.
    Avx512,
    /// Prefer AVX2 (`avx2 + f16c + fma`), with safe host fallback.
    Avx2,
    /// Portable scalar fallback.
    Scalar,
}

impl CpuIsaChoice {
    /// Canonical lowercase snake_case label matching serde representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for CpuIsaChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CpuIsaChoice {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            "avx2" => Ok(Self::Avx2),
            "scalar" => Ok(Self::Scalar),
            other => Err(CoreError::Validation(format!(
                "unknown CPU ISA choice '{other}' (expected auto, avx512, avx2, or scalar)"
            ))),
        }
    }
}

/// Auto-tuned runtime dispatch policy derived by `xedeek doctor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DispatchPolicy {
    /// Optimal `SpinPool` thread count for cold-MoE DRAM streaming (knee of RAM BW curve).
    pub optimal_moe_cpu_threads: usize,
    /// Preferred CPU ISA for `W4A16_G128` cold-MoE kernels.
    pub cpu_moe_w4a16_isa: CpuIsaChoice,
    /// Preferred CPU ISA for `W3A16_G64` cold-MoE kernels.
    pub cpu_moe_w3a16_isa: CpuIsaChoice,
}

/// Physical bottleneck regime governing an operator's Speed-of-Light (SoL) lower bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpRegime {
    /// Dominated by unidirectional memory reads (e.g. decode GEMV, MoE weights, KV reads).
    MemoryBandwidth,
    /// Dominated by symmetric read+write memory traffic subject to half-duplex `tRTW`/`tWTR` derating.
    ReadWriteSymmetric,
    /// Small-payload kernel dominated by hardware launch/dispatch latency floor.
    LatencyBound,
    /// Large-batch or high-arithmetic-intensity kernel dominated by peak FLOP/s throughput.
    ComputeBound,
}

/// Diagnostic health verdict for a probed operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpHealthStatus {
    /// Achieved efficiency meets or exceeds the regime's Speed-of-Light threshold.
    Ok,
    /// Hardware baseline is healthy, but the kernel underperforms its Speed-of-Light bound.
    Optimize,
    /// Hardware baseline is degraded or the measurement itself is invalid.
    Fault,
}

/// Hardware roofline baseline health passed to [`evaluate_op_health`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BaselineHealth {
    /// Underlying hardware roofline (VRAM/DRAM bandwidth, launch latency) is healthy.
    #[default]
    Healthy,
    /// Underlying hardware roofline is degraded (e.g. PCIe link downgrade, thermal/power throttle).
    Degraded,
}

/// Inputs to the unified first-principles operator health classifier [`evaluate_op_health`].
#[derive(Debug, Clone, Copy)]
pub struct OpHealthInput<'a> {
    /// Operator name (e.g. `"moe_w3_gu"`, `"hc_inject"`).
    pub name: &'a str,
    /// Target device identifier (e.g. `"gpu"`, `"cpu"`).
    pub device: &'a str,
    /// Physical bottleneck regime of the operator.
    pub regime: OpRegime,
    /// Effective memory bytes transferred per launch.
    pub bytes: u64,
    /// Floating-point operations executed per launch (`0` if not compute-bound).
    pub flops: u64,
    /// Measured median execution duration in microseconds.
    pub measured_us: f64,
    /// Measured hardware empty-launch floor in microseconds.
    pub empty_launch_us: f64,
    /// Measured hardware memory bandwidth ceiling in GB/s (`1e9` bytes/s).
    pub measured_bw_gb_s: f64,
    /// Hardware peak compute throughput in TFLOP/s (`1e12` FLOP/s; `0.0` if unused).
    pub peak_tflops: f64,
    /// Health state of the underlying hardware roofline baseline.
    pub baseline_health: BaselineHealth,
}

/// Per-operator Speed-of-Light health record stored in [`HardwareProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpDiagnostic {
    /// Operator name.
    pub name: String,
    /// Target device (`"gpu"` or `"cpu"`).
    pub device: String,
    /// Physical bottleneck regime.
    pub regime: OpRegime,
    /// Effective bytes transferred per launch.
    pub bytes: u64,
    /// Measured median duration in microseconds.
    pub measured_us: f64,
    /// First-principles Speed-of-Light lower bound in microseconds.
    pub sol_us: f64,
    /// Achieved effective memory bandwidth in GB/s.
    pub achieved_gb_s: f64,
    /// Efficiency relative to Speed-of-Light (`(sol_us / measured_us * 100.0).min(100.0)`).
    pub efficiency_pct: f64,
    /// Classification verdict.
    pub status: OpHealthStatus,
    /// Optional human-readable explanation or remediation hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Unified first-principles operator health classifier.
///
/// Computes the physical Speed-of-Light lower bound:
///
/// ```text
/// T_SOL = max(empty_launch_us, bytes / bw_regime_bytes_per_us, flops / peak_flops_per_us)
/// ```
///
/// where `bw_regime` is:
/// - `measured_bw_gb_s` for [`OpRegime::MemoryBandwidth`], [`OpRegime::LatencyBound`], and [`OpRegime::ComputeBound`]
/// - `0.75 * measured_bw_gb_s` for [`OpRegime::ReadWriteSymmetric`] (half-duplex `tRTW`/`tWTR`)
///
/// For [`OpRegime::LatencyBound`], `empty_launch_us` dominates as the floor so small-payload
/// kernels (e.g. `hc_inject`, `moe_router_stage2`, `ple_mmap`) are never falsely flagged as
/// bandwidth faults.
#[must_use]
pub fn evaluate_op_health(input: &OpHealthInput<'_>) -> OpDiagnostic {
    if !input.measured_us.is_finite() || input.measured_us <= 0.0 {
        return OpDiagnostic {
            name: input.name.to_owned(),
            device: input.device.to_owned(),
            regime: input.regime,
            bytes: input.bytes,
            measured_us: input.measured_us,
            sol_us: 0.0,
            achieved_gb_s: 0.0,
            efficiency_pct: 0.0,
            status: OpHealthStatus::Fault,
            note: Some("invalid non-positive or non-finite latency measurement".into()),
        };
    }

    let bw_regime_gb_s = match input.regime {
        OpRegime::ReadWriteSymmetric => input.measured_bw_gb_s * READ_WRITE_SYMMETRIC_BW_FACTOR,
        OpRegime::MemoryBandwidth | OpRegime::LatencyBound | OpRegime::ComputeBound => {
            input.measured_bw_gb_s
        }
    };

    // 1 GB/s = 1e9 B/s = 1_000 B/us.
    let bw_sol_us = if input.bytes > 0 && bw_regime_gb_s.is_finite() && bw_regime_gb_s > 0.0 {
        (input.bytes as f64) / (bw_regime_gb_s * 1_000.0)
    } else {
        0.0
    };

    // 1 TFLOP/s = 1e12 FLOP/s = 1_000_000 FLOP/us.
    let compute_sol_us =
        if input.flops > 0 && input.peak_tflops.is_finite() && input.peak_tflops > 0.0 {
            (input.flops as f64) / (input.peak_tflops * 1_000_000.0)
        } else {
            0.0
        };

    let launch_sol_us = if input.empty_launch_us.is_finite() && input.empty_launch_us > 0.0 {
        input.empty_launch_us
    } else {
        0.0
    };

    let sol_us = launch_sol_us.max(bw_sol_us).max(compute_sol_us);
    let achieved_gb_s = (input.bytes as f64) / (input.measured_us * 1_000.0);
    let efficiency_pct = if sol_us > 0.0 {
        ((sol_us / input.measured_us) * 100.0).min(100.0)
    } else {
        0.0
    };

    let threshold_pct = match input.regime {
        OpRegime::LatencyBound => LATENCY_BOUND_EFFICIENCY_THRESHOLD_PCT,
        OpRegime::MemoryBandwidth | OpRegime::ReadWriteSymmetric | OpRegime::ComputeBound => {
            DEFAULT_OP_EFFICIENCY_THRESHOLD_PCT
        }
    };

    let missing_bw_baseline = matches!(
        input.regime,
        OpRegime::MemoryBandwidth | OpRegime::ReadWriteSymmetric
    ) && input.bytes > 0
        && (!bw_regime_gb_s.is_finite() || bw_regime_gb_s <= 0.0);

    let (status, note) = if input.baseline_health == BaselineHealth::Degraded {
        (
            OpHealthStatus::Fault,
            Some("hardware roofline baseline is degraded".into()),
        )
    } else if missing_bw_baseline {
        (
            OpHealthStatus::Fault,
            Some("missing valid hardware memory bandwidth baseline".into()),
        )
    } else if efficiency_pct >= threshold_pct {
        (OpHealthStatus::Ok, None)
    } else {
        (
            OpHealthStatus::Optimize,
            Some(format!(
                "efficiency {efficiency_pct:.1}% below {threshold_pct:.0}% SoL target (measured {:.2} us vs SoL {:.2} us)",
                input.measured_us, sol_us
            )),
        )
    };

    OpDiagnostic {
        name: input.name.to_owned(),
        device: input.device.to_owned(),
        regime: input.regime,
        bytes: input.bytes,
        measured_us: input.measured_us,
        sol_us,
        achieved_gb_s,
        efficiency_pct,
        status,
        note,
    }
}

/// Measured GPU hardware capabilities and rooflines.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GpuProfile {
    /// GPU device name reported by Level Zero.
    pub name: String,
    /// Total execution units.
    pub total_eus: u32,
    /// Core clock frequency in MHz.
    pub core_clock_mhz: u32,
    /// Measured 256 MiB device-to-device copy total R+W bandwidth in GB/s.
    pub d2d_copy_gb_s: f64,
    /// Measured 64 MiB PCIe host-to-device bandwidth in GB/s.
    pub pcie_h2d_gb_s: f64,
    /// Measured 64 MiB PCIe device-to-host bandwidth in GB/s.
    pub pcie_d2h_gb_s: f64,
    /// Measured GPU empty-launch / minimal kernel dispatch floor in microseconds.
    pub empty_launch_us: f64,
    /// Optional estimated peak compute throughput in TFLOP/s (`0.0` if unmeasured).
    #[serde(default)]
    pub peak_tflops: f64,
}

/// Measured host CPU topology, memory roofline, and PLE mmap characteristics.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CpuProfile {
    /// Host CPU model name.
    pub model: String,
    /// Comma-separated detected x86 SIMD ISA flags (e.g. `"avx512f,avx512bw,..."`).
    pub isa_flags: String,
    /// Number of distinct physical cores visible to the process.
    pub physical_cores: usize,
    /// Number of logical threads visible to the process `cpuset`.
    pub logical_cores: usize,
    /// Number of L3 cache domains / CCDs detected.
    pub l3_domains: usize,
    /// Human-readable L3 cache size per domain (e.g. `"32768K"`).
    pub l3_size: String,
    /// Peak host DRAM read bandwidth across the thread sweep in GB/s.
    pub host_ram_peak_gb_s: f64,
    /// Host DRAM read bandwidth at the selected `optimal_moe_cpu_threads` knee in GB/s.
    pub host_ram_optimal_gb_s: f64,
    /// Measured `SpinPool` empty barrier launch floor in microseconds.
    pub empty_launch_us: f64,
    /// Measured PLE `ReadOnlyMmap` random small-row lookup latency in nanoseconds.
    pub ple_mmap_ns_per_lookup: f64,
}

/// Outcome of an OS / driver / runtime environment check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvCheckStatus {
    /// Environment check passed.
    Ok,
    /// Non-fatal warning that may degrade performance or headroom.
    Warn,
    /// Hard environment failure preventing optimal execution.
    Fail,
}

/// Single OS / driver / hardware environment check entry recorded by `xedeek doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvDiagnostic {
    /// Short machine-readable check name (e.g. `"xe_driver"`, `"pcie_link"`, `"thp_policy"`).
    pub name: String,
    /// Check outcome.
    pub status: EnvCheckStatus,
    /// Observed value or diagnostic summary.
    pub detail: String,
    /// Optional actionable fix when `status` is not [`EnvCheckStatus::Ok`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
}

/// Complete persisted hardware probe, auto-tuned dispatch policy, and operator health report.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Hardware and driver fingerprint identifying this machine configuration.
    pub fingerprint: HardwareFingerprint,
    /// Measured GPU hardware profile and rooflines.
    pub gpu: GpuProfile,
    /// Measured CPU hardware profile and rooflines.
    pub cpu: CpuProfile,
    /// Auto-tuned CPU thread and ISA dispatch policy.
    pub dispatch_policy: DispatchPolicy,
    /// Environment and OS configuration checks.
    #[serde(default)]
    pub env_checks: Vec<EnvDiagnostic>,
    /// Per-operator Speed-of-Light health diagnostics.
    #[serde(default)]
    pub op_health: Vec<OpDiagnostic>,
    /// RFC-3339 / ISO-8601 UTC timestamp when this profile was generated.
    pub updated_at_utc: String,
}

fn default_schema_version() -> u32 {
    HARDWARE_PROFILE_SCHEMA_VERSION
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HardwareProfileStoreFile {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    profiles: Vec<HardwareProfile>,
}

/// Persistent store of [`HardwareProfile`] records (`$XDG_STATE_HOME/xedeek/hardware_profile.json`).
///
/// Keyed by [`HardwareFingerprint`] with deterministic ordering and crash-safe atomic writes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HardwareProfileStore {
    profiles: BTreeMap<HardwareFingerprint, HardwareProfile>,
}

impl HardwareProfileStore {
    /// Creates an empty [`HardwareProfileStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads and validates a [`HardwareProfileStore`] from `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    /// Loads `path`, returning an empty store when the file does not exist.
    pub fn load_or_empty(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path = path.as_ref();
        match fs::read_to_string(path) {
            Ok(text) => Self::from_json_str(&text),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(Self::new()),
            Err(source) => Err(CoreError::Io {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    /// Atomically writes this store as pretty-printed JSON to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        let path = path.as_ref();
        let file = HardwareProfileStoreFile {
            schema_version: HARDWARE_PROFILE_SCHEMA_VERSION,
            profiles: self.profiles.values().cloned().collect(),
        };
        let mut formatted = serde_json::to_string_pretty(&file)?;
        formatted.push('\n');
        write_atomic(path, formatted.as_bytes()).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Inserts or replaces a validated [`HardwareProfile`] keyed by its [`HardwareFingerprint`].
    pub fn upsert(&mut self, profile: HardwareProfile) -> Result<(), CoreError> {
        if !profile.fingerprint.is_valid() {
            return Err(CoreError::Validation(
                "hardware profile fingerprint requires non-empty cpu_model and cpuset_cores > 0"
                    .into(),
            ));
        }
        let key = profile.fingerprint.clone();
        self.profiles.insert(key, profile);
        Ok(())
    }

    /// Looks up the stored [`HardwareProfile`] matching `fingerprint`, if any.
    #[must_use]
    pub fn lookup(&self, fingerprint: &HardwareFingerprint) -> Option<&HardwareProfile> {
        self.profiles.get(fingerprint)
    }

    /// Removes the profile for `fingerprint`, returning it if present.
    pub fn remove(&mut self, fingerprint: &HardwareFingerprint) -> Option<HardwareProfile> {
        self.profiles.remove(fingerprint)
    }

    /// Number of stored hardware profiles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    /// Returns `true` when no hardware profiles are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Iterates over stored hardware profiles in deterministic fingerprint order.
    pub fn iter(&self) -> impl Iterator<Item = &HardwareProfile> {
        self.profiles.values()
    }

    fn from_json_str(text: &str) -> Result<Self, CoreError> {
        let parsed: HardwareProfileStoreFile = serde_json::from_str(text)?;
        if parsed.schema_version != HARDWARE_PROFILE_SCHEMA_VERSION {
            return Err(CoreError::Validation(format!(
                "unsupported hardware_profile schema_version {} (expected {HARDWARE_PROFILE_SCHEMA_VERSION})",
                parsed.schema_version
            )));
        }
        let mut store = Self::new();
        for profile in parsed.profiles {
            store.upsert(profile)?;
        }
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;

    use super::*;
    use crate::XdgPaths;

    #[test]
    fn evaluate_op_health_memory_bandwidth_ok_and_optimize() {
        // 1.18 MB / 22 us on a 335 GB/s GPU => ~53.6 GB/s (~16% BW) => Optimize.
        let slow = evaluate_op_health(&OpHealthInput {
            name: "dhc_down",
            device: "gpu",
            regime: OpRegime::MemoryBandwidth,
            bytes: 1_180_000,
            flops: 0,
            measured_us: 22.0,
            empty_launch_us: 3.0,
            measured_bw_gb_s: 335.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Healthy,
        });
        assert_eq!(slow.status, OpHealthStatus::Optimize);
        assert!((slow.sol_us - (1_180_000.0 / 335_000.0)).abs() < 1e-6);
        assert!(slow.efficiency_pct < 20.0);
        assert!(slow.note.is_some());

        // Same payload at 4.2 us => ~281 GB/s (~84% BW) => Ok.
        let fast = evaluate_op_health(&OpHealthInput {
            name: "dhc_down",
            device: "gpu",
            regime: OpRegime::MemoryBandwidth,
            bytes: 1_180_000,
            flops: 0,
            measured_us: 4.2,
            empty_launch_us: 3.0,
            measured_bw_gb_s: 335.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Healthy,
        });
        assert_eq!(fast.status, OpHealthStatus::Ok);
        assert!(fast.efficiency_pct >= 80.0);
        assert!(fast.note.is_none());
    }

    #[test]
    fn evaluate_op_health_latency_bound_small_payload_is_ok() {
        // 9 KB / 7 us LatencyBound op with 5 us empty launch floor => sol_us = 5.0, eff = 71.4% => Ok.
        let diag = evaluate_op_health(&OpHealthInput {
            name: "hc_inject",
            device: "gpu",
            regime: OpRegime::LatencyBound,
            bytes: 9 * 1024,
            flops: 0,
            measured_us: 7.0,
            empty_launch_us: 5.0,
            measured_bw_gb_s: 335.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Healthy,
        });
        assert_eq!(diag.status, OpHealthStatus::Ok);
        assert!((diag.sol_us - 5.0).abs() < 1e-6);
        assert!((diag.efficiency_pct - (5.0 / 7.0 * 100.0)).abs() < 1e-6);

        // LatencyBound below 50% (e.g. 12 us vs 5 us floor => 41.7%) => Optimize.
        let sluggish = evaluate_op_health(&OpHealthInput {
            name: "moe_router_stage2",
            device: "gpu",
            regime: OpRegime::LatencyBound,
            bytes: 9 * 1024,
            flops: 0,
            measured_us: 12.0,
            empty_launch_us: 5.0,
            measured_bw_gb_s: 335.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Healthy,
        });
        assert_eq!(sluggish.status, OpHealthStatus::Optimize);
    }

    #[test]
    fn evaluate_op_health_read_write_symmetric_applies_half_duplex_derating() {
        // 4 MiB R+W on 400 GB/s GPU => derated BW = 300 GB/s => sol_us = 4_194_304 / 300_000 = 13.981 us.
        // At 18.0 us: 13.981 / 18.0 = 77.7% >= 65% => Ok (would be lower without 0.75 derating).
        let diag = evaluate_op_health(&OpHealthInput {
            name: "gdn_recurrent_m1",
            device: "gpu",
            regime: OpRegime::ReadWriteSymmetric,
            bytes: 4 * 1024 * 1024,
            flops: 0,
            measured_us: 18.0,
            empty_launch_us: 4.0,
            measured_bw_gb_s: 400.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Healthy,
        });
        let expected_sol = (4.0 * 1024.0 * 1024.0) / (300.0 * 1_000.0);
        assert!((diag.sol_us - expected_sol).abs() < 1e-6);
        assert_eq!(diag.status, OpHealthStatus::Ok);
    }

    #[test]
    fn evaluate_op_health_compute_bound_and_fault_states() {
        // 2e9 FLOPs at 100 TFLOP/s => compute_sol_us = 20 us. Measured 25 us => 80% => Ok.
        let compute_ok = evaluate_op_health(&OpHealthInput {
            name: "w4a16_dpas_m256",
            device: "gpu",
            regime: OpRegime::ComputeBound,
            bytes: 2 * 1024 * 1024,
            flops: 2_000_000_000,
            measured_us: 25.0,
            empty_launch_us: 4.0,
            measured_bw_gb_s: 400.0,
            peak_tflops: 100.0,
            baseline_health: BaselineHealth::Healthy,
        });
        assert!((compute_ok.sol_us - 20.0).abs() < 1e-6);
        assert_eq!(compute_ok.status, OpHealthStatus::Ok);

        // Degraded hardware baseline => Fault.
        let fault = evaluate_op_health(&OpHealthInput {
            name: "moe_w3_gu",
            device: "gpu",
            regime: OpRegime::MemoryBandwidth,
            bytes: 6_000_000,
            flops: 0,
            measured_us: 20.0,
            empty_launch_us: 4.0,
            measured_bw_gb_s: 335.0,
            peak_tflops: 0.0,
            baseline_health: BaselineHealth::Degraded,
        });
        assert_eq!(fault.status, OpHealthStatus::Fault);
    }

    #[test]
    fn hardware_profile_store_round_trips_under_isolated_xdg_state() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let state_home = dir.path().join("xdg-state");
        let state_home_str = state_home.to_string_lossy().into_owned();
        let vars = BTreeMap::from([("XDG_STATE_HOME", state_home_str.as_str())]);
        let xdg = XdgPaths::resolve_with(|k| vars.get(k).map(OsString::from), Some(1000));
        let path = xdg.hardware_profile_path();
        assert_eq!(
            path,
            state_home.join("xedeek").join("hardware_profile.json")
        );

        let empty = HardwareProfileStore::load_or_empty(&path).expect("load_or_empty");
        assert!(empty.is_empty());

        let fp = HardwareFingerprint {
            gpu_vendor_id: 0x8086,
            gpu_device_id: 0x56a0,
            gpu_driver: "1.6.37020".into(),
            cpu_model: "AMD Ryzen 9 7950X 16-Core Processor".into(),
            cpuset_cores: 16,
        };
        let profile = HardwareProfile {
            fingerprint: fp.clone(),
            gpu: GpuProfile {
                name: "Intel(R) Arc(TM) A770 Graphics".into(),
                total_eus: 512,
                core_clock_mhz: 2400,
                d2d_copy_gb_s: 340.5,
                pcie_h2d_gb_s: 24.8,
                pcie_d2h_gb_s: 23.1,
                empty_launch_us: 4.2,
                peak_tflops: 0.0,
            },
            cpu: CpuProfile {
                model: fp.cpu_model.clone(),
                isa_flags: "avx512f,avx512bw,avx512vl,avx2,fma,f16c".into(),
                physical_cores: 8,
                logical_cores: 16,
                l3_domains: 1,
                l3_size: "32768K".into(),
                host_ram_peak_gb_s: 52.4,
                host_ram_optimal_gb_s: 49.5,
                empty_launch_us: 1.8,
                ple_mmap_ns_per_lookup: 185.0,
            },
            dispatch_policy: DispatchPolicy {
                optimal_moe_cpu_threads: 8,
                cpu_moe_w4a16_isa: CpuIsaChoice::Avx2,
                cpu_moe_w3a16_isa: CpuIsaChoice::Avx512,
            },
            env_checks: vec![EnvDiagnostic {
                name: "xe_driver".into(),
                status: EnvCheckStatus::Ok,
                detail: "xe KMD active".into(),
                remediation: None,
            }],
            op_health: vec![evaluate_op_health(&OpHealthInput {
                name: "moe_w3_gu",
                device: "gpu",
                regime: OpRegime::MemoryBandwidth,
                bytes: 6_815_744,
                flops: 0,
                measured_us: 23.0,
                empty_launch_us: 4.2,
                measured_bw_gb_s: 340.5,
                peak_tflops: 0.0,
                baseline_health: BaselineHealth::Healthy,
            })],
            updated_at_utc: "2026-12-04T17:45:00Z".into(),
        };

        let mut store = HardwareProfileStore::new();
        store.upsert(profile.clone()).expect("upsert");
        store.save(&path).expect("save");

        let loaded = HardwareProfileStore::load(&path).expect("load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.lookup(&fp), Some(&profile));

        // Different cpuset_cores misses lookup.
        let mut other_fp = fp.clone();
        other_fp.cpuset_cores = 8;
        assert!(loaded.lookup(&other_fp).is_none());

        // Invalid fingerprint is rejected.
        let mut bad = profile;
        bad.fingerprint.cpu_model.clear();
        assert!(store.upsert(bad).is_err());

        // Unsupported schema_version is rejected.
        let bad_schema = r#"{"schema_version": 99, "profiles": []}"#;
        assert!(HardwareProfileStore::from_json_str(bad_schema).is_err());
    }
}
