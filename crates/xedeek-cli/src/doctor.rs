//! Hardware diagnostics, roofline baseline verification, VRAM calibration, and CPU/GPU dispatch
//! auto-tuning for `xedeek doctor [--tune] [--force]`.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use xedeek_core::{
    evaluate_op_health, BaselineHealth, CalibrationStore, CpuProfile, DaemonConfig, DispatchPolicy,
    EnvCheckStatus, EnvDiagnostic, GpuProfile, HardwareFingerprint, HardwareProfile,
    HardwareProfileStore, ModelRegistry, OpDiagnostic, OpHealthInput, OpHealthStatus, OpRegime,
    VramCalibrationRecord, XdgPaths,
};
use xedeek_cpu_moe::{run_cpu_doctor_probe, CpuDoctorReport};
use xedeek_l0::{
    resolve_kernels_path, run_gpu_doctor_probe, GpuDoctorReport, GpuOpRegime, L0Context, L0Runtime,
};
use xedeek_runtime::telemetry::{timestamp_iso8601_utc, DaemonStateKind};
use xedeek_server::DaemonStatusResponse;

use crate::calibrate::{calibrate_vram_limit, probe_sysfs_vram_and_driver};
use crate::cli::DoctorArgs;
use crate::client::DaemonControlClient;

/// Minimum healthy GPU D2D copy bandwidth in GB/s before flagging a hardware fault.
pub const MIN_HEALTHY_GPU_D2D_GB_S: f64 = 150.0;
/// Minimum healthy PCIe H2D/D2H bandwidth in GB/s before flagging a hardware fault.
pub const MIN_HEALTHY_PCIE_GB_S: f64 = 10.0;
/// Minimum healthy host DRAM read bandwidth in GB/s before flagging a hardware fault.
pub const MIN_HEALTHY_HOST_RAM_GB_S: f64 = 15.0;

/// Aggregate counts of environment and operator health verdicts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DoctorSummary {
    /// Environment checks with status `ok`.
    pub env_ok: usize,
    /// Environment checks with status `warn`.
    pub env_warn: usize,
    /// Environment checks with status `fail`.
    pub env_fail: usize,
    /// Probed operators with status `ok`.
    pub op_ok: usize,
    /// Probed operators with status `optimize`.
    pub op_optimize: usize,
    /// Probed operators with status `fault`.
    pub op_fault: usize,
}

impl DoctorSummary {
    /// Computes aggregate verdict counts from environment checks and operator diagnostics.
    #[must_use]
    pub fn from_diagnostics(env_checks: &[EnvDiagnostic], op_health: &[OpDiagnostic]) -> Self {
        let mut s = Self::default();
        for c in env_checks {
            match c.status {
                EnvCheckStatus::Ok => s.env_ok += 1,
                EnvCheckStatus::Warn => s.env_warn += 1,
                EnvCheckStatus::Fail => s.env_fail += 1,
            }
        }
        for op in op_health {
            match op.status {
                OpHealthStatus::Ok => s.op_ok += 1,
                OpHealthStatus::Optimize => s.op_optimize += 1,
                OpHealthStatus::Fault => s.op_fault += 1,
            }
        }
        s
    }
}

/// Complete report emitted by `xedeek doctor` (in either check or tune mode).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DoctorReport {
    /// Execution mode (`"check"` or `"tune"`).
    pub mode: String,
    /// Path to `hardware_profile.json` under `$XDG_STATE_HOME/xedeek/`.
    pub hardware_profile_path: String,
    /// Whether the local daemon control socket responded.
    pub daemon_running: bool,
    /// Daemon lifecycle state if reachable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daemon_state: Option<String>,
    /// Active model ID loaded in the daemon, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daemon_active_model: Option<String>,
    /// Environment, config, and hardware-baseline checks.
    pub env_checks: Vec<EnvDiagnostic>,
    /// Active or cached hardware profile and dispatch policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<HardwareProfile>,
    /// Active or cached VRAM no-eviction calibration record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<VramCalibrationRecord>,
    /// Aggregate verdict counts.
    pub summary: DoctorSummary,
}

/// Formats a Unix timestamp in seconds as UTC RFC-3339 (`YYYY-MM-DDTHH:MM:SSZ`).
pub use xedeek_runtime::telemetry::format_utc_rfc3339;

fn env_diag(
    name: &str,
    status: EnvCheckStatus,
    detail: impl Into<String>,
    remediation: Option<&str>,
) -> EnvDiagnostic {
    EnvDiagnostic {
        name: name.to_owned(),
        status,
        detail: detail.into(),
        remediation: remediation.map(str::to_owned),
    }
}

const fn map_gpu_regime(regime: GpuOpRegime) -> OpRegime {
    match regime {
        GpuOpRegime::MemoryBandwidth => OpRegime::MemoryBandwidth,
        GpuOpRegime::ReadWriteSymmetric => OpRegime::ReadWriteSymmetric,
        GpuOpRegime::LatencyBound => OpRegime::LatencyBound,
        GpuOpRegime::ComputeBound => OpRegime::ComputeBound,
    }
}

fn eval_op_with_correctness(
    input: &OpHealthInput<'_>,
    corr: Option<(bool, usize, f32, f32, Option<&str>)>,
) -> OpDiagnostic {
    let mut diag = evaluate_op_health(input);
    if let Some((false, nan_count, max_abs_diff, cos_sim, detail)) = corr {
        diag.status = OpHealthStatus::Fault;
        let base = format!(
            "correctness gate FAILED (nan_count={nan_count}, max_abs_diff={max_abs_diff:.3e}, cos_sim={cos_sim:.6})"
        );
        diag.note = Some(match detail.filter(|s| !s.is_empty()) {
            Some(note) => format!("{base}: {note}"),
            None => base,
        });
    }
    diag
}

const ZEBIN_REMEDIATION: &str = "download `xedeek_acm_g10.zebin_pack` (or `xedeek_bmg_g21.zebin_pack`) from https://github.com/fdkevin0/XeDeek/releases into `~/.local/share/xedeek/kernels/`, run `./scripts/build_zebin_pack.sh`, or set `XEDEEK_KERNELS_DIR`";
const DRM_REMEDIATION: &str =
    "verify Intel Arc kernel driver (`xe`/`i915`) and container `/dev/dri` passthrough";
const L0_REMEDIATION: &str = "install Intel Level Zero loader + GPU runtime (`libze_loader.so.1` / `intel-level-zero-gpu`) or set `XEDEEK_ZE_LOADER_PATH`";

fn check_zebin_pack() -> (EnvDiagnostic, bool) {
    let path = resolve_kernels_path();
    if path.is_file() {
        match (fs::metadata(&path), File::open(&path)) {
            (Ok(meta), Ok(_)) if meta.len() > 0 => (
                env_diag(
                    "zebin_pack",
                    EnvCheckStatus::Ok,
                    format!(
                        "{} ({:.1} MiB)",
                        path.display(),
                        meta.len() as f64 / (1024.0 * 1024.0)
                    ),
                    None,
                ),
                true,
            ),
            (Ok(_), Ok(_)) => (
                env_diag(
                    "zebin_pack",
                    EnvCheckStatus::Fail,
                    format!("{} is empty", path.display()),
                    Some(ZEBIN_REMEDIATION),
                ),
                false,
            ),
            (Err(err), _) | (_, Err(err)) => (
                env_diag(
                    "zebin_pack",
                    EnvCheckStatus::Fail,
                    format!("{} unreadable: {err}", path.display()),
                    Some("verify file permissions or set `XEDEEK_KERNELS_DIR`"),
                ),
                false,
            ),
        }
    } else if path.is_dir() {
        (
            env_diag(
                "zebin_pack",
                EnvCheckStatus::Ok,
                format!("kernel directory {}", path.display()),
                None,
            ),
            true,
        )
    } else {
        (
            env_diag(
                "zebin_pack",
                EnvCheckStatus::Fail,
                format!("missing at {}", path.display()),
                Some(ZEBIN_REMEDIATION),
            ),
            false,
        )
    }
}

fn check_drm_render_nodes_in(dri_dir: &Path) -> EnvDiagnostic {
    let Ok(entries) = fs::read_dir(dri_dir) else {
        return env_diag(
            "drm_render",
            EnvCheckStatus::Fail,
            format!("{} not accessible", dri_dir.display()),
            Some(DRM_REMEDIATION),
        );
    };
    let mut nodes: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    if nodes.is_empty() {
        return env_diag(
            "drm_render",
            EnvCheckStatus::Fail,
            format!("no renderD* devices found in {}", dri_dir.display()),
            Some(DRM_REMEDIATION),
        );
    }

    let (mut accessible, mut denied) = (Vec::new(), Vec::new());
    for node in &nodes {
        match fs::OpenOptions::new().read(true).write(true).open(node) {
            Ok(_) => accessible.push(node.display().to_string()),
            Err(err) => denied.push(format!("{} ({err})", node.display())),
        }
    }
    if accessible.is_empty() {
        env_diag(
            "drm_render",
            EnvCheckStatus::Fail,
            format!("unreadable render node(s): {}", denied.join(", ")),
            Some("add your user to the `render` and `video` groups (`sudo usermod -aG render,video $USER`) and re-login"),
        )
    } else {
        env_diag(
            "drm_render",
            EnvCheckStatus::Ok,
            format!("accessible: {}", accessible.join(", ")),
            None,
        )
    }
}

const DEFAULT_ZE_LOADER_SONAME: &str = "libze_loader.so.1";
const STANDARD_ZE_LOADER_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/local/lib",
    "/lib/x86_64-linux-gnu",
];

fn check_level_zero_loader_with(
    explicit_override: Option<&OsStr>,
    ld_library_path: Option<&OsStr>,
    standard_dirs: &[&Path],
) -> EnvDiagnostic {
    if let Some(raw) = explicit_override.filter(|s| !s.is_empty()) {
        let path = PathBuf::from(raw);
        return if path.is_file() {
            env_diag(
                "level_zero",
                EnvCheckStatus::Ok,
                format!("{} (via XEDEEK_ZE_LOADER_PATH)", path.display()),
                None,
            )
        } else {
            env_diag(
                "level_zero",
                EnvCheckStatus::Fail,
                format!("XEDEEK_ZE_LOADER_PATH missing at {}", path.display()),
                Some(L0_REMEDIATION),
            )
        };
    }
    if let Some(ld_paths) = ld_library_path {
        if let Some(found) = std::env::split_paths(ld_paths)
            .map(|d| d.join(DEFAULT_ZE_LOADER_SONAME))
            .find(|p| p.is_file())
        {
            return env_diag(
                "level_zero",
                EnvCheckStatus::Ok,
                format!("{} (via LD_LIBRARY_PATH)", found.display()),
                None,
            );
        }
    }
    if let Some(found) = standard_dirs
        .iter()
        .map(|d| d.join(DEFAULT_ZE_LOADER_SONAME))
        .find(|p| p.is_file())
    {
        return env_diag(
            "level_zero",
            EnvCheckStatus::Ok,
            found.display().to_string(),
            None,
        );
    }
    env_diag(
        "level_zero",
        EnvCheckStatus::Fail,
        format!("{DEFAULT_ZE_LOADER_SONAME} not found in standard library paths"),
        Some(L0_REMEDIATION),
    )
}

fn check_level_zero_loader() -> EnvDiagnostic {
    let std_dirs: Vec<&Path> = STANDARD_ZE_LOADER_DIRS.iter().map(Path::new).collect();
    check_level_zero_loader_with(
        std::env::var_os("XEDEEK_ZE_LOADER_PATH").as_deref(),
        std::env::var_os("LD_LIBRARY_PATH").as_deref(),
        &std_dirs,
    )
}

fn check_daemon_config(xdg: &XdgPaths) -> EnvDiagnostic {
    let path = xdg.daemon_config_path();
    if !path.exists() {
        return env_diag(
            "daemon_config",
            EnvCheckStatus::Warn,
            format!("not found at {} (using defaults)", path.display()),
            Some("run `xedeek daemon install` to initialize defaults"),
        );
    }
    match DaemonConfig::load(&path) {
        Ok(cfg) => env_diag(
            "daemon_config",
            EnvCheckStatus::Ok,
            format!(
                "{} (bind {}, batch={}, moe_threads={})",
                path.display(),
                cfg.bind_addr(),
                cfg.max_batch_size,
                cfg.moe_cpu_threads
            ),
            None,
        ),
        Err(err) => env_diag(
            "daemon_config",
            EnvCheckStatus::Fail,
            format!("invalid {}: {err}", path.display()),
            Some("fix JSON syntax/schema in daemon.json"),
        ),
    }
}

fn check_models_registry(xdg: &XdgPaths) -> EnvDiagnostic {
    let path = xdg.models_registry_path();
    if !path.exists() {
        return env_diag(
            "models_registry",
            EnvCheckStatus::Warn,
            format!("not found at {}", path.display()),
            Some("run `xedeek daemon install` to initialize models.json"),
        );
    }
    match ModelRegistry::load(&path) {
        Ok(reg) => env_diag(
            "models_registry",
            EnvCheckStatus::Ok,
            format!("{} ({} model(s))", path.display(), reg.len()),
            None,
        ),
        Err(err) => env_diag(
            "models_registry",
            EnvCheckStatus::Fail,
            format!("invalid {}: {err}", path.display()),
            Some("fix JSON syntax/schema in models.json"),
        ),
    }
}

fn check_calibration(xdg: &XdgPaths) -> (EnvDiagnostic, Option<VramCalibrationRecord>) {
    let path = xdg.calibration_path();
    match CalibrationStore::load_or_empty(&path) {
        Ok(store) => match store.iter().find(|r| r.is_valid()).cloned() {
            Some(rec) => (
                env_diag(
                    "calibration",
                    EnvCheckStatus::Ok,
                    format!(
                        "{} (safe_cap={} MiB, device={})",
                        path.display(),
                        rec.safe_cap_mb,
                        rec.device
                    ),
                    None,
                ),
                Some(rec),
            ),
            None => (
                env_diag(
                    "calibration",
                    EnvCheckStatus::Warn,
                    format!("not calibrated ({})", path.display()),
                    Some("run `xedeek doctor --tune` while GPU is idle"),
                ),
                None,
            ),
        },
        Err(err) => (
            env_diag(
                "calibration",
                EnvCheckStatus::Fail,
                format!("invalid {}: {err}", path.display()),
                Some("re-run `xedeek doctor --tune` to regenerate calibration.json"),
            ),
            None,
        ),
    }
}

fn check_hardware_profile_store(xdg: &XdgPaths) -> (EnvDiagnostic, Option<HardwareProfile>) {
    let path = xdg.hardware_profile_path();
    match HardwareProfileStore::load_or_empty(&path) {
        Ok(store) => {
            let latest = store
                .iter()
                .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
                .cloned();
            match latest {
                Some(prof) => (
                    env_diag(
                        "hardware_profile",
                        EnvCheckStatus::Ok,
                        format!(
                            "{} ({} profile(s), updated {})",
                            path.display(),
                            store.len(),
                            prof.updated_at_utc
                        ),
                        None,
                    ),
                    Some(prof),
                ),
                None => (
                    env_diag(
                        "hardware_profile",
                        EnvCheckStatus::Warn,
                        format!("no cached profile at {}", path.display()),
                        Some("run `xedeek doctor --tune` while GPU is idle to auto-tune"),
                    ),
                    None,
                ),
            }
        }
        Err(err) => (
            env_diag(
                "hardware_profile",
                EnvCheckStatus::Fail,
                format!("invalid {}: {err}", path.display()),
                Some("re-run `xedeek doctor --tune` to regenerate profile"),
            ),
            None,
        ),
    }
}

fn check_daemon_status(socket_path: &Path, status: Option<&DaemonStatusResponse>) -> EnvDiagnostic {
    match status {
        Some(st) => {
            let active = st
                .lifecycle
                .active_model
                .as_deref()
                .or(st.lifecycle.target_model.as_deref())
                .unwrap_or("none");
            env_diag(
                "daemon_status",
                EnvCheckStatus::Ok,
                format!(
                    "running (state={}, model={}, http://{}:{})",
                    st.lifecycle.state, active, st.host, st.port
                ),
                None,
            )
        }
        None => env_diag(
            "daemon_status",
            EnvCheckStatus::Warn,
            format!("daemon not reachable at {}", socket_path.display()),
            Some("start with `xedeek daemon start` if background serving is desired"),
        ),
    }
}

/// Evaluates GPU & CPU hardware baselines and builds a complete [`HardwareProfile`].
#[must_use]
pub fn build_hardware_profile(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    gpu_driver: String,
    zebin_pack_ok: bool,
    mut env_checks: Vec<EnvDiagnostic>,
    updated_at_utc: String,
) -> HardwareProfile {
    let ok_status = |ok: bool| {
        if ok {
            EnvCheckStatus::Ok
        } else {
            EnvCheckStatus::Fail
        }
    };
    let d2d_ok = gpu.d2d_copy_gb_s >= MIN_HEALTHY_GPU_D2D_GB_S;
    let pcie_ok =
        gpu.pcie_h2d_gb_s >= MIN_HEALTHY_PCIE_GB_S && gpu.pcie_d2h_gb_s >= MIN_HEALTHY_PCIE_GB_S;
    let ram_ok = cpu.host_ram_peak_gb_s >= MIN_HEALTHY_HOST_RAM_GB_S;

    env_checks.extend([
        env_diag(
            "gpu_d2d_bw",
            ok_status(d2d_ok),
            format!(
                "{:.1} GB/s (min healthy {:.0} GB/s)",
                gpu.d2d_copy_gb_s, MIN_HEALTHY_GPU_D2D_GB_S
            ),
            (!d2d_ok).then_some(
                "check GPU power/thermal state, Resizable BAR, and competing VRAM workloads",
            ),
        ),
        env_diag(
            "gpu_pcie_bw",
            ok_status(pcie_ok),
            format!(
                "H2D {:.1} GB/s, D2H {:.1} GB/s (min healthy {:.0} GB/s)",
                gpu.pcie_h2d_gb_s, gpu.pcie_d2h_gb_s, MIN_HEALTHY_PCIE_GB_S
            ),
            (!pcie_ok).then_some(
                "check PCIe link speed/width (`lspci -vv`) and IOMMU/passthrough settings",
            ),
        ),
        env_diag(
            "cpu_host_ram_bw",
            ok_status(ram_ok),
            format!(
                "peak {:.1} GB/s, optimal {:.1} GB/s @ {}T (min healthy {:.0} GB/s)",
                cpu.host_ram_peak_gb_s,
                cpu.host_ram_optimal_gb_s,
                cpu.optimal_moe_cpu_threads,
                MIN_HEALTHY_HOST_RAM_GB_S
            ),
            (!ram_ok)
                .then_some("check dual-channel RAM population, XMP/EXPO profile, and LXC cpuset"),
        ),
    ]);

    let gpu_baseline = if d2d_ok && pcie_ok && zebin_pack_ok {
        BaselineHealth::Healthy
    } else {
        BaselineHealth::Degraded
    };
    let cpu_baseline = if ram_ok {
        BaselineHealth::Healthy
    } else {
        BaselineHealth::Degraded
    };

    let mut op_health = Vec::with_capacity(gpu.ops.len() + cpu.op_results.len());
    for op in &gpu.ops {
        let corr = op.correctness.as_ref().map(|c| {
            (
                c.passed,
                c.nan_count,
                c.max_abs_diff,
                c.cos_sim,
                c.note.as_deref(),
            )
        });
        op_health.push(eval_op_with_correctness(
            &OpHealthInput {
                name: &op.name,
                device: "gpu",
                regime: map_gpu_regime(op.regime),
                bytes: op.bytes_per_launch,
                flops: 0,
                measured_us: op.median_us,
                empty_launch_us: gpu.empty_launch_us,
                measured_bw_gb_s: gpu.d2d_copy_gb_s,
                peak_tflops: 0.0,
                baseline_health: gpu_baseline,
            },
            corr,
        ));
    }

    let cpu_bw_ceiling = if cpu.host_ram_optimal_gb_s > 0.0 {
        cpu.host_ram_optimal_gb_s
    } else {
        cpu.host_ram_peak_gb_s
    };
    for sample in &cpu.op_results {
        let name = format!("{} [{}]", sample.op, sample.isa.name());
        let corr = sample.correctness.as_ref().map(|c| {
            (
                c.passed,
                c.nan_count,
                c.max_abs_diff,
                c.cos_sim,
                c.note.as_deref(),
            )
        });
        op_health.push(eval_op_with_correctness(
            &OpHealthInput {
                name: &name,
                device: "cpu",
                regime: OpRegime::MemoryBandwidth,
                bytes: sample.bytes_per_op,
                flops: 0,
                measured_us: sample.median_us,
                empty_launch_us: cpu.empty_launch_us,
                measured_bw_gb_s: cpu_bw_ceiling,
                peak_tflops: 0.0,
                baseline_health: cpu_baseline,
            },
            corr,
        ));
    }

    HardwareProfile {
        fingerprint: HardwareFingerprint {
            gpu_vendor_id: gpu.vendor_id,
            gpu_device_id: gpu.device_id,
            gpu_driver,
            cpu_model: cpu.host.model.clone(),
            cpuset_cores: cpu.host.visible_logical_cores.max(1),
        },
        gpu: GpuProfile {
            name: gpu.device_name.clone(),
            total_eus: gpu.total_eus,
            core_clock_mhz: gpu.core_clock_mhz,
            d2d_copy_gb_s: gpu.d2d_copy_gb_s,
            pcie_h2d_gb_s: gpu.pcie_h2d_gb_s,
            pcie_d2h_gb_s: gpu.pcie_d2h_gb_s,
            empty_launch_us: gpu.empty_launch_us,
            peak_tflops: 0.0,
        },
        cpu: CpuProfile {
            model: cpu.host.model.clone(),
            isa_flags: cpu.host.isa_flags.summary(),
            physical_cores: cpu.host.physical_cores,
            logical_cores: cpu.host.visible_logical_cores,
            l3_domains: cpu.host.l3_domains,
            l3_size: cpu.host.l3_size.clone(),
            host_ram_peak_gb_s: cpu.host_ram_peak_gb_s,
            host_ram_optimal_gb_s: cpu.host_ram_optimal_gb_s,
            empty_launch_us: cpu.empty_launch_us,
            ple_mmap_ns_per_lookup: cpu.ple_result.map_or(0.0, |ple| ple.ns_per_lookup),
        },
        dispatch_policy: DispatchPolicy {
            optimal_moe_cpu_threads: cpu.optimal_moe_cpu_threads,
            cpu_moe_w4a16_isa: cpu.recommended_w4a16_isa,
            cpu_moe_w3a16_isa: cpu.recommended_w3a16_isa,
        },
        env_checks,
        op_health,
        updated_at_utc,
    }
}

/// Renders a human-readable summary of [`DoctorReport`].
#[must_use]
pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== XeDeek Doctor ({}) ===\nProfile Path: {}\n\nEnv Checks:\n  {:<18} {:<6} DETAIL",
        report.mode, report.hardware_profile_path, "CHECK", "STATUS"
    );
    for c in &report.env_checks {
        let status = match c.status {
            EnvCheckStatus::Ok => "OK",
            EnvCheckStatus::Warn => "WARN",
            EnvCheckStatus::Fail => "FAIL",
        };
        let _ = writeln!(out, "  {:<18} {:<6} {}", c.name, status, c.detail);
        if let Some(ref fix) = c.remediation {
            let _ = writeln!(out, "  {:<18} {:<6} -> {fix}", "", "");
        }
    }

    if let Some(ref prof) = report.profile {
        let heading = if report.mode == "tune" {
            "Hardware Profile & Dispatch Policy"
        } else {
            "Cached Hardware Profile & Dispatch Policy"
        };
        let _ = writeln!(
            out,
            "\n{heading} (updated {}):\n  GPU      : {} ({} EUs @ {} MHz, driver={})\n  GPU BW   : D2D {:.1} GB/s | PCIe H2D {:.1} GB/s, D2H {:.1} GB/s | launch {:.2} us\n  CPU      : {} ({}P/{}L, {}x L3 {}, ISA={})\n  CPU BW   : RAM peak {:.1} GB/s, opt {:.1} GB/s | SpinPool {:.2} us | PLE mmap {:.1} ns\n  Dispatch : moe_cpu_threads={} | w4a16_isa={} | w3a16_isa={}",
            prof.updated_at_utc,
            prof.gpu.name, prof.gpu.total_eus, prof.gpu.core_clock_mhz, prof.fingerprint.gpu_driver,
            prof.gpu.d2d_copy_gb_s, prof.gpu.pcie_h2d_gb_s, prof.gpu.pcie_d2h_gb_s, prof.gpu.empty_launch_us,
            prof.cpu.model, prof.cpu.physical_cores, prof.cpu.logical_cores, prof.cpu.l3_domains, prof.cpu.l3_size, prof.cpu.isa_flags,
            prof.cpu.host_ram_peak_gb_s, prof.cpu.host_ram_optimal_gb_s, prof.cpu.empty_launch_us, prof.cpu.ple_mmap_ns_per_lookup,
            prof.dispatch_policy.optimal_moe_cpu_threads, prof.dispatch_policy.cpu_moe_w4a16_isa, prof.dispatch_policy.cpu_moe_w3a16_isa
        );

        if !prof.op_health.is_empty() {
            let _ = writeln!(
                out,
                "\nOp Health (OK / OPTIMIZE / FAULT):\n  {:<5} {:<44} {:<10} {:>8} {:>8} {:>8} {:>6}  STATUS",
                "DEV", "OP", "REGIME", "MEAS_US", "SOL_US", "BW_GBS", "EFF%"
            );
            for op in &prof.op_health {
                let regime = match op.regime {
                    OpRegime::MemoryBandwidth => "mem_bw",
                    OpRegime::ReadWriteSymmetric => "rw_sym",
                    OpRegime::LatencyBound => "latency",
                    OpRegime::ComputeBound => "compute",
                };
                let status = match op.status {
                    OpHealthStatus::Ok => "OK",
                    OpHealthStatus::Optimize => "OPTIMIZE",
                    OpHealthStatus::Fault => "FAULT",
                };
                let _ = writeln!(
                    out,
                    "  {:<5} {:<44} {:<10} {:>8.2} {:>8.2} {:>8.1} {:>5.1}%  {}",
                    op.device,
                    op.name,
                    regime,
                    op.measured_us,
                    op.sol_us,
                    op.achieved_gb_s,
                    op.efficiency_pct,
                    status
                );
                if op.status == OpHealthStatus::Fault {
                    if let Some(ref note) = op.note {
                        let _ = writeln!(out, "        -> {note}");
                    }
                }
            }
        }
    } else {
        let _ = writeln!(
            out,
            "\nCached Hardware Profile: none (run `xedeek doctor --tune` while GPU is idle)"
        );
    }

    if let Some(ref cal) = report.calibration {
        let _ = writeln!(
            out,
            "VRAM Cap : {} MiB ({:.2} GiB) | peak_no_evict={} MiB ({})",
            cal.safe_cap_mb,
            cal.safe_cap_mb as f64 / 1024.0,
            cal.peak_no_evict_mb,
            cal.device
        );
    }

    let _ = writeln!(
        out,
        "\nSummary: env(ok={}, warn={}, fail={}) | ops(ok={}, optimize={}, fault={})",
        report.summary.env_ok,
        report.summary.env_warn,
        report.summary.env_fail,
        report.summary.op_ok,
        report.summary.op_optimize,
        report.summary.op_fault
    );
    out
}

/// Runs `xedeek doctor` (non-intrusive check or `--tune` live probe) and returns the [`DoctorReport`].
pub async fn run_doctor(args: &DoctorArgs, xdg: &XdgPaths) -> Result<DoctorReport> {
    let socket_path = DaemonConfig::load_or_default(xdg.daemon_config_path()).map_or_else(
        |_| xdg.daemon_socket_path(),
        |cfg| cfg.effective_socket_path(xdg),
    );
    let daemon_status = DaemonControlClient::new(socket_path.clone())
        .status()
        .await
        .ok();
    let daemon_running = daemon_status.is_some();
    let daemon_state = daemon_status
        .as_ref()
        .map(|s| s.lifecycle.state.as_str().to_owned());
    let daemon_active_model = daemon_status.as_ref().and_then(|s| {
        s.lifecycle
            .active_model
            .clone()
            .or_else(|| s.lifecycle.target_model.clone())
    });

    if args.tune && !args.force {
        if let Some(ref st) = daemon_status {
            if st.lifecycle.state != DaemonStateKind::Unloaded {
                let active = daemon_active_model.as_deref().unwrap_or("<unknown>");
                bail!(
                    "cannot run `xedeek doctor --tune` while daemon has model '{active}' in state `{}` on GPU; run `xedeek unload` first, or pass --force",
                    st.lifecycle.state
                );
            }
        }
    }

    let (zebin_check, zebin_ok) = check_zebin_pack();
    let l0_check = check_level_zero_loader();
    let drm_check = check_drm_render_nodes_in(Path::new("/dev/dri"));
    let cfg_check = check_daemon_config(xdg);
    let models_check = check_models_registry(xdg);
    let (cal_check, cached_cal) = check_calibration(xdg);
    let (prof_check, cached_profile) = check_hardware_profile_store(xdg);
    let daemon_check = check_daemon_status(&socket_path, daemon_status.as_ref());
    let (profile_path, cal_path) = (xdg.hardware_profile_path(), xdg.calibration_path());

    if !args.tune {
        let env_checks = vec![
            zebin_check,
            l0_check,
            drm_check,
            cfg_check,
            models_check,
            cal_check,
            prof_check,
            daemon_check,
        ];
        let op_health = cached_profile
            .as_ref()
            .map_or(&[][..], |p| p.op_health.as_slice());
        let summary = DoctorSummary::from_diagnostics(&env_checks, op_health);
        return Ok(DoctorReport {
            mode: "check".into(),
            hardware_profile_path: profile_path.display().to_string(),
            daemon_running,
            daemon_state,
            daemon_active_model,
            env_checks,
            profile: cached_profile,
            calibration: cached_cal,
            summary,
        });
    }

    let cal_path_bg = cal_path.clone();
    let (cpu_report, gpu_report, gpu_driver, cal_record) = tokio::task::spawn_blocking(
        move || -> Result<(CpuDoctorReport, GpuDoctorReport, String, VramCalibrationRecord)> {
            let cpu = run_cpu_doctor_probe(None);
            let (gpu, driver) = {
                let ctx = L0Context::new()
                    .context("failed to initialize Level Zero context for GPU doctor probe")?;
                let max_alloc = ctx.device_info().max_mem_alloc_size;
                let mut rt = L0Runtime::new(ctx.clone());
                let gpu = run_gpu_doctor_probe(&ctx, &mut rt).context("GPU doctor probe failed")?;
                let (_, driver) = probe_sysfs_vram_and_driver(
                    Path::new("/sys/class/drm"),
                    Path::new("/proc/sys/kernel/osrelease"),
                    gpu.vendor_id,
                    gpu.device_id,
                    max_alloc,
                );
                (gpu, driver)
            };
            let cal = calibrate_vram_limit().context("VRAM calibration probe failed")?;
            if cal.safe_cap_mb == 0 {
                bail!(
                    "VRAM calibration failed ({}): peak_no_evict={} MiB, global={} MiB",
                    cal.stop_reason, cal.peak_no_evict_mb, cal.global_mb
                );
            }
            let rec = VramCalibrationRecord {
                device: cal.device,
                driver: cal.driver,
                peak_no_evict_mb: cal.peak_no_evict_mb,
                safe_cap_mb: cal.safe_cap_mb,
            };
            let mut cal_store = CalibrationStore::load_or_empty(&cal_path_bg).with_context(|| {
                format!(
                    "failed to load calibration store at {} (fix or remove the corrupt file before re-tuning)",
                    cal_path_bg.display()
                )
            })?;
            cal_store.upsert(rec.clone())?;
            cal_store
                .save(&cal_path_bg)
                .with_context(|| format!("failed to persist calibration store to {}", cal_path_bg.display()))?;
            Ok((cpu, gpu, driver, rec))
        },
    )
    .await
    .context("hardware doctor probe task panicked")??;

    let updated_at_utc = timestamp_iso8601_utc();
    let base_env_checks = vec![
        zebin_check,
        env_diag(
            "level_zero",
            EnvCheckStatus::Ok,
            format!("libze_loader.so.1 ready ({})", gpu_report.device_name),
            None,
        ),
        drm_check,
        cfg_check,
        models_check,
        env_diag(
            "calibration",
            EnvCheckStatus::Ok,
            format!(
                "{} (safe_cap={} MiB, peak_no_evict={} MiB, device={})",
                cal_path.display(),
                cal_record.safe_cap_mb,
                cal_record.peak_no_evict_mb,
                cal_record.device
            ),
            None,
        ),
        env_diag(
            "hardware_profile",
            EnvCheckStatus::Ok,
            format!("saved to {} ({updated_at_utc})", profile_path.display()),
            None,
        ),
        daemon_check,
    ];

    let profile = build_hardware_profile(
        &cpu_report,
        &gpu_report,
        gpu_driver,
        zebin_ok,
        base_env_checks,
        updated_at_utc,
    );
    let mut store = HardwareProfileStore::load_or_empty(&profile_path).with_context(|| {
        format!(
            "failed to load hardware profile at {} (fix or remove the corrupt file before re-tuning)",
            profile_path.display()
        )
    })?;
    store
        .upsert(profile.clone())
        .context("failed to validate generated hardware profile")?;
    store.save(&profile_path).with_context(|| {
        format!(
            "failed to persist hardware profile to {}",
            profile_path.display()
        )
    })?;

    let summary = DoctorSummary::from_diagnostics(&profile.env_checks, &profile.op_health);
    Ok(DoctorReport {
        mode: "tune".into(),
        hardware_profile_path: profile_path.display().to_string(),
        daemon_running,
        daemon_state,
        daemon_active_model,
        env_checks: profile.env_checks.clone(),
        profile: Some(profile),
        calibration: Some(cal_record),
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_utc_rfc3339_timestamps_accurately() {
        assert_eq!(format_utc_rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_rfc3339(1_735_689_600), "2025-01-01T00:00:00Z");
    }

    #[test]
    fn doctor_summary_tallies_env_and_op_statuses() {
        let envs = vec![
            env_diag("a", EnvCheckStatus::Ok, "ok", None),
            env_diag("b", EnvCheckStatus::Warn, "warn", None),
            env_diag("c", EnvCheckStatus::Fail, "fail", None),
        ];
        let mk_op = |name, measured_us, measured_bw_gb_s, baseline_health| {
            evaluate_op_health(&OpHealthInput {
                name,
                device: "gpu",
                regime: OpRegime::MemoryBandwidth,
                bytes: 4_000_000,
                flops: 0,
                measured_us,
                empty_launch_us: 4.0,
                measured_bw_gb_s,
                peak_tflops: 0.0,
                baseline_health,
            })
        };
        let ops = vec![
            mk_op("fast", 12.0, 340.0, BaselineHealth::Healthy),
            mk_op("slow", 40.0, 340.0, BaselineHealth::Healthy),
            mk_op("faulty", 12.0, 100.0, BaselineHealth::Degraded),
        ];
        let s = DoctorSummary::from_diagnostics(&envs, &ops);
        assert_eq!(
            (
                s.env_ok,
                s.env_warn,
                s.env_fail,
                s.op_ok,
                s.op_optimize,
                s.op_fault
            ),
            (1, 1, 1, 1, 1, 1)
        );
    }

    #[test]
    fn correctness_failure_forces_op_health_fault_with_diagnostic_note() {
        use xedeek_core::CpuIsaChoice;
        use xedeek_cpu_moe::{
            CpuHostInfo, CpuIsaFlags, CpuMoeIsa, CpuOpBenchSample, CpuOpCorrectnessResult,
            MoeWeightFormat,
        };
        use xedeek_l0::{GpuOpProbeSample, OpCorrectnessResult};

        let cpu = CpuDoctorReport {
            host: CpuHostInfo {
                model: "Test CPU".into(),
                isa_flags: CpuIsaFlags::default(),
                active_isa: CpuMoeIsa::Avx512,
                visible_logical_cores: 16,
                physical_cores: 8,
                l3_domains: 1,
                l3_size: "32M".into(),
                spin_pool_threads: 8,
            },
            host_ram_peak_gb_s: 60.0,
            host_ram_optimal_gb_s: 58.0,
            optimal_moe_cpu_threads: 8,
            recommended_w4a16_isa: CpuIsaChoice::Avx512,
            recommended_w3a16_isa: CpuIsaChoice::Avx512,
            empty_launch_us: 2.0,
            thread_scaling: vec![],
            op_results: vec![CpuOpBenchSample {
                op: "moe_w4a16_g128_gate_up_swiglu_H2048_I512".into(),
                fmt: MoeWeightFormat::W4A16G128,
                isa: CpuMoeIsa::Avx512,
                threads: 8,
                num_slots: 64,
                pool_mib: 256.0,
                median_us: 20.0,
                min_us: 19.0,
                p90_us: 21.0,
                bytes_per_op: 1_048_576,
                achieved_gb_s: 52.4,
                pct_of_host_ram_ceiling: 90.0,
                correctness: Some(CpuOpCorrectnessResult {
                    passed: false,
                    nan_count: 3,
                    max_abs_diff: 0.125,
                    cos_sim: 0.91,
                    note: Some("avx512 vs scalar failed".into()),
                }),
            }],
            ple_result: None,
        };
        let gpu = GpuDoctorReport {
            device_name: "Test Arc A770".into(),
            vendor_id: 0x8086,
            device_id: 0x56a0,
            total_eus: 512,
            core_clock_mhz: 2400,
            timer_resolution: 52,
            has_dedicated_bcs: true,
            d2d_copy_gb_s: 420.0,
            pcie_h2d_gb_s: 24.0,
            pcie_d2h_gb_s: 24.0,
            empty_launch_us: 4.0,
            ops: vec![GpuOpProbeSample {
                category: "ssm_gdn".into(),
                name: "gdn_recurrent_m1".into(),
                regime: GpuOpRegime::ReadWriteSymmetric,
                bytes_per_launch: 4_194_304,
                num_slots: 12,
                pool_mib: 48.0,
                median_us: 15.0,
                min_us: 14.5,
                p90_us: 15.5,
                achieved_gb_s: 279.6,
                pct_of_d2d_bw: 66.5,
                correctness: Some(OpCorrectnessResult {
                    passed: false,
                    nan_count: 16,
                    max_abs_diff: 0.042,
                    cos_sim: 0.985,
                    note: Some("gdn_m2_pingpong_out vs 2x_m1".into()),
                }),
            }],
        };

        let prof = build_hardware_profile(
            &cpu,
            &gpu,
            "xe".into(),
            true,
            vec![],
            "2026-12-05T00:00:00Z".into(),
        );
        assert_eq!(prof.op_health.len(), 2);
        assert_eq!(prof.op_health[0].status, OpHealthStatus::Fault);
        let gpu_note = prof.op_health[0].note.as_deref().unwrap_or("");
        assert!(
            gpu_note.contains("nan_count=16")
                && gpu_note.contains("max_abs_diff=")
                && gpu_note.contains("cos_sim=0.985000")
        );
        assert_eq!(prof.op_health[1].status, OpHealthStatus::Fault);
        let cpu_note = prof.op_health[1].note.as_deref().unwrap_or("");
        assert!(
            cpu_note.contains("nan_count=3")
                && cpu_note.contains("max_abs_diff=")
                && cpu_note.contains("cos_sim=0.910000")
        );
    }

    #[test]
    fn drm_and_level_zero_checks_report_actionable_remediation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = check_drm_render_nodes_in(&tmp.path().join("nonexistent"));
        assert_eq!(missing.status, EnvCheckStatus::Fail);
        assert!(missing.remediation.as_deref().unwrap_or("").contains("xe"));
        assert_eq!(
            check_drm_render_nodes_in(tmp.path()).status,
            EnvCheckStatus::Fail
        );

        fs::write(tmp.path().join("renderD128"), b"").expect("create fake render node");
        let ok_drm = check_drm_render_nodes_in(tmp.path());
        assert_eq!(ok_drm.status, EnvCheckStatus::Ok);
        assert!(ok_drm.detail.contains("renderD128"));

        let lib_dir = tmp.path().join("lib");
        fs::create_dir_all(&lib_dir).expect("mkdir lib");
        let fake_loader = lib_dir.join(DEFAULT_ZE_LOADER_SONAME);
        fs::write(&fake_loader, b"ELF").expect("write fake loader");

        let ok_l0 = check_level_zero_loader_with(None, None, &[lib_dir.as_path()]);
        assert_eq!(ok_l0.status, EnvCheckStatus::Ok);
        assert!(ok_l0.detail.contains(DEFAULT_ZE_LOADER_SONAME));

        let explicit_ok = check_level_zero_loader_with(Some(fake_loader.as_os_str()), None, &[]);
        assert_eq!(explicit_ok.status, EnvCheckStatus::Ok);
        assert!(explicit_ok.detail.contains("XEDEEK_ZE_LOADER_PATH"));

        let missing_explicit = check_level_zero_loader_with(
            Some(tmp.path().join("missing.so").as_os_str()),
            None,
            &[lib_dir.as_path()],
        );
        assert_eq!(missing_explicit.status, EnvCheckStatus::Fail);
        assert!(missing_explicit
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("libze_loader.so.1"));

        let missing_default = check_level_zero_loader_with(None, None, &[]);
        assert_eq!(missing_default.status, EnvCheckStatus::Fail);
        assert!(missing_default
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("intel-level-zero-gpu"));
    }
}
