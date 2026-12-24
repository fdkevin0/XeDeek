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
    HardwareProfileStore, ModelRegistry, OpCorrectnessResult, OpDiagnostic, OpHealthInput,
    OpHealthStatus, OpRegime, VramCalibrationRecord, XdgPaths,
};
use xedeek_cpu_moe::{run_cpu_doctor_probe, CpuDoctorReport};
use xedeek_l0::{
    resolve_kernels_path, run_gpu_doctor_probe, GpuDoctorReport, L0Context, L0Runtime,
};
use xedeek_runtime::telemetry::{timestamp_iso8601_utc, DaemonStateKind};
use xedeek_server::DaemonStatusResponse;

use crate::calibrate::{calibrate_vram_limit, probe_sysfs_vram_and_driver};
use crate::cli::DoctorArgs;
use crate::client::DaemonControlClient;

pub const MIN_HEALTHY_GPU_D2D_GB_S: f64 = 150.0;
pub const MIN_HEALTHY_PCIE_GB_S: f64 = 10.0;
pub const MIN_HEALTHY_HOST_RAM_GB_S: f64 = 15.0;

#[cfg(test)]
use xedeek_runtime::telemetry::format_utc_rfc3339;

const ZEBIN_FIX: &str = "download `xedeek_acm_g10.zebin_pack` (or `xedeek_bmg_g21.zebin_pack`) from https://github.com/fdkevin0/XeDeek/releases into `~/.local/share/xedeek/kernels/`, run `./scripts/build_zebin_pack.sh`, or set `XEDEEK_KERNELS_DIR`";
const DRM_FIX: &str =
    "verify Intel Arc kernel driver (`xe`/`i915`) and container `/dev/dri` passthrough";
const L0_FIX: &str = "install Intel Level Zero loader + GPU runtime (`libze_loader.so.1` / `intel-level-zero-gpu`) or set `XEDEEK_ZE_LOADER_PATH`";
const DEFAULT_ZE_LOADER_SONAME: &str = "libze_loader.so.1";
const STANDARD_ZE_LOADER_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/local/lib",
    "/lib/x86_64-linux-gnu",
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct DoctorSummary {
    pub env_ok: usize,
    pub env_warn: usize,
    pub env_fail: usize,
    pub op_ok: usize,
    pub op_optimize: usize,
    pub op_fault: usize,
}

impl DoctorSummary {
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

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DoctorReport {
    pub mode: String,
    pub hardware_profile_path: String,
    pub daemon_running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daemon_state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daemon_active_model: Option<String>,
    pub env_checks: Vec<EnvDiagnostic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<HardwareProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<VramCalibrationRecord>,
    pub summary: DoctorSummary,
}

fn diag(
    name: &str,
    status: EnvCheckStatus,
    detail: impl Into<String>,
    fix: Option<&str>,
) -> EnvDiagnostic {
    EnvDiagnostic {
        name: name.to_owned(),
        status,
        detail: detail.into(),
        remediation: fix.map(str::to_owned),
    }
}
fn ok_d(n: &str, d: impl Into<String>) -> EnvDiagnostic {
    diag(n, EnvCheckStatus::Ok, d, None)
}
fn warn_d(n: &str, d: impl Into<String>, f: &str) -> EnvDiagnostic {
    diag(n, EnvCheckStatus::Warn, d, Some(f))
}
fn fail_d(n: &str, d: impl Into<String>, f: &str) -> EnvDiagnostic {
    diag(n, EnvCheckStatus::Fail, d, Some(f))
}

fn eval_op_with_correctness(
    input: &OpHealthInput<'_>,
    corr: Option<&OpCorrectnessResult>,
) -> OpDiagnostic {
    let mut d = evaluate_op_health(input);
    if let Some(c) = corr.filter(|c| !c.passed) {
        d.status = OpHealthStatus::Fault;
        let base = format!(
            "correctness gate FAILED (nan_count={}, max_abs_diff={:.3e}, cos_sim={:.6})",
            c.nan_count, c.max_abs_diff, c.cos_sim
        );
        d.note = Some(
            c.note
                .as_deref()
                .filter(|s| !s.is_empty())
                .map_or(base.clone(), |n| format!("{base}: {n}")),
        );
    }
    d
}

fn check_zebin_pack() -> (EnvDiagnostic, bool) {
    let path = resolve_kernels_path();
    let disp = path.display();
    if path.is_file() {
        match (fs::metadata(&path), File::open(&path)) {
            (Ok(m), Ok(_)) if m.len() > 0 => (
                ok_d(
                    "zebin_pack",
                    format!("{disp} ({:.1} MiB)", m.len() as f64 / (1024.0 * 1024.0)),
                ),
                true,
            ),
            (Ok(_), Ok(_)) => (
                fail_d("zebin_pack", format!("{disp} is empty"), ZEBIN_FIX),
                false,
            ),
            (Err(e), _) | (_, Err(e)) => (
                fail_d(
                    "zebin_pack",
                    format!("{disp} unreadable: {e}"),
                    "verify file permissions or set `XEDEEK_KERNELS_DIR`",
                ),
                false,
            ),
        }
    } else if path.is_dir() {
        (ok_d("zebin_pack", format!("kernel directory {disp}")), true)
    } else {
        (
            fail_d("zebin_pack", format!("missing at {disp}"), ZEBIN_FIX),
            false,
        )
    }
}

fn check_drm_render_nodes_in(dri_dir: &Path) -> EnvDiagnostic {
    let Ok(entries) = fs::read_dir(dri_dir) else {
        return fail_d(
            "drm_render",
            format!("{} not accessible", dri_dir.display()),
            DRM_FIX,
        );
    };
    let mut nodes: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|s| s.starts_with("renderD"))
        })
        .collect();
    nodes.sort();
    if nodes.is_empty() {
        return fail_d(
            "drm_render",
            format!("no renderD* devices found in {}", dri_dir.display()),
            DRM_FIX,
        );
    }
    let (mut ok, mut denied) = (Vec::new(), Vec::new());
    for node in &nodes {
        match fs::OpenOptions::new().read(true).write(true).open(node) {
            Ok(_) => ok.push(node.display().to_string()),
            Err(e) => denied.push(format!("{} ({e})", node.display())),
        }
    }
    if ok.is_empty() {
        fail_d("drm_render", format!("unreadable render node(s): {}", denied.join(", ")), "add your user to the `render` and `video` groups (`sudo usermod -aG render,video $USER`) and re-login")
    } else {
        ok_d("drm_render", format!("accessible: {}", ok.join(", ")))
    }
}

fn check_level_zero_loader_with(
    explicit_override: Option<&OsStr>,
    ld_library_path: Option<&OsStr>,
    standard_dirs: &[&Path],
) -> EnvDiagnostic {
    if let Some(raw) = explicit_override.filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        return if p.is_file() {
            ok_d(
                "level_zero",
                format!("{} (via XEDEEK_ZE_LOADER_PATH)", p.display()),
            )
        } else {
            fail_d(
                "level_zero",
                format!("XEDEEK_ZE_LOADER_PATH missing at {}", p.display()),
                L0_FIX,
            )
        };
    }
    if let Some(p) = ld_library_path
        .into_iter()
        .flat_map(std::env::split_paths)
        .map(|d| d.join(DEFAULT_ZE_LOADER_SONAME))
        .find(|p| p.is_file())
    {
        return ok_d(
            "level_zero",
            format!("{} (via LD_LIBRARY_PATH)", p.display()),
        );
    }
    if let Some(p) = standard_dirs
        .iter()
        .map(|d| d.join(DEFAULT_ZE_LOADER_SONAME))
        .find(|p| p.is_file())
    {
        return ok_d("level_zero", p.display().to_string());
    }
    fail_d(
        "level_zero",
        format!("{DEFAULT_ZE_LOADER_SONAME} not found in standard library paths"),
        L0_FIX,
    )
}

fn check_optional_file<T, E: std::fmt::Display>(
    name: &str,
    path: &Path,
    load: impl FnOnce() -> std::result::Result<T, E>,
    ok_detail: impl FnOnce(&T) -> String,
    missing_detail: String,
    missing_fix: &str,
    invalid_fix: &str,
) -> (EnvDiagnostic, Option<T>) {
    if !path.exists() {
        return (warn_d(name, missing_detail, missing_fix), None);
    }
    match load() {
        Ok(val) => (ok_d(name, ok_detail(&val)), Some(val)),
        Err(e) => (
            fail_d(
                name,
                format!("invalid {}: {e}", path.display()),
                invalid_fix,
            ),
            None,
        ),
    }
}

fn check_config_files(
    xdg: &XdgPaths,
) -> (
    EnvDiagnostic,
    EnvDiagnostic,
    EnvDiagnostic,
    Option<VramCalibrationRecord>,
    EnvDiagnostic,
    Option<HardwareProfile>,
) {
    let cfg_p = xdg.daemon_config_path();
    let (cfg_d, _) = check_optional_file(
        "daemon_config",
        &cfg_p,
        || DaemonConfig::load(&cfg_p),
        |c| {
            format!(
                "{} (bind {}, batch={}, moe_threads={})",
                cfg_p.display(),
                c.bind_addr(),
                c.max_batch_size,
                c.moe_cpu_threads
            )
        },
        format!("not found at {} (using defaults)", cfg_p.display()),
        "run `xedeek daemon install` to initialize defaults",
        "fix JSON syntax/schema in daemon.json",
    );

    let reg_p = xdg.models_registry_path();
    let (reg_d, _) = check_optional_file(
        "models_registry",
        &reg_p,
        || ModelRegistry::load(&reg_p),
        |r| format!("{} ({} model(s))", reg_p.display(), r.len()),
        format!("not found at {}", reg_p.display()),
        "run `xedeek daemon install` to initialize models.json",
        "fix JSON syntax/schema in models.json",
    );

    let cal_p = xdg.calibration_path();
    let (cal_d, cal_v) = match CalibrationStore::load_or_empty(&cal_p) {
        Ok(s) => match s.iter().find(|r| r.is_valid()).cloned() {
            Some(r) => (
                ok_d(
                    "calibration",
                    format!(
                        "{} (safe_cap={} MiB, device={})",
                        cal_p.display(),
                        r.safe_cap_mb,
                        r.device
                    ),
                ),
                Some(r),
            ),
            None => (
                warn_d(
                    "calibration",
                    format!("not calibrated ({})", cal_p.display()),
                    "run `xedeek doctor --tune` while GPU is idle",
                ),
                None,
            ),
        },
        Err(e) => (
            fail_d(
                "calibration",
                format!("invalid {}: {e}", cal_p.display()),
                "re-run `xedeek doctor --tune` to regenerate calibration.json",
            ),
            None,
        ),
    };

    let prof_p = xdg.hardware_profile_path();
    let (prof_d, prof_v) = match HardwareProfileStore::load_or_empty(&prof_p) {
        Ok(s) => match s
            .iter()
            .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
            .cloned()
        {
            Some(p) => (
                ok_d(
                    "hardware_profile",
                    format!(
                        "{} ({} profile(s), updated {})",
                        prof_p.display(),
                        s.len(),
                        p.updated_at_utc
                    ),
                ),
                Some(p),
            ),
            None => (
                warn_d(
                    "hardware_profile",
                    format!("no cached profile at {}", prof_p.display()),
                    "run `xedeek doctor --tune` while GPU is idle to auto-tune",
                ),
                None,
            ),
        },
        Err(e) => (
            fail_d(
                "hardware_profile",
                format!("invalid {}: {e}", prof_p.display()),
                "re-run `xedeek doctor --tune` to regenerate profile",
            ),
            None,
        ),
    };
    (cfg_d, reg_d, cal_d, cal_v, prof_d, prof_v)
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
            ok_d(
                "daemon_status",
                format!(
                    "running (state={}, model={}, http://{}:{})",
                    st.lifecycle.state, active, st.host, st.port
                ),
            )
        }
        None => warn_d(
            "daemon_status",
            format!("daemon not reachable at {}", socket_path.display()),
            "start with `xedeek daemon start` if background serving is desired",
        ),
    }
}

fn append_bandwidth_checks(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    zebin_pack_ok: bool,
    env_checks: &mut Vec<EnvDiagnostic>,
) -> (BaselineHealth, BaselineHealth) {
    let ok_st = |ok| {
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
        diag(
            "gpu_d2d_bw",
            ok_st(d2d_ok),
            format!(
                "{:.1} GB/s (min healthy {:.0} GB/s)",
                gpu.d2d_copy_gb_s, MIN_HEALTHY_GPU_D2D_GB_S
            ),
            (!d2d_ok).then_some(
                "check GPU power/thermal state, Resizable BAR, and competing VRAM workloads",
            ),
        ),
        diag(
            "gpu_pcie_bw",
            ok_st(pcie_ok),
            format!(
                "H2D {:.1} GB/s, D2H {:.1} GB/s (min healthy {:.0} GB/s)",
                gpu.pcie_h2d_gb_s, gpu.pcie_d2h_gb_s, MIN_HEALTHY_PCIE_GB_S
            ),
            (!pcie_ok).then_some(
                "check PCIe link speed/width (`lspci -vv`) and IOMMU/passthrough settings",
            ),
        ),
        diag(
            "cpu_host_ram_bw",
            ok_st(ram_ok),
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

    let gpu_base = if d2d_ok && pcie_ok && zebin_pack_ok {
        BaselineHealth::Healthy
    } else {
        BaselineHealth::Degraded
    };
    let cpu_base = if ram_ok {
        BaselineHealth::Healthy
    } else {
        BaselineHealth::Degraded
    };
    (gpu_base, cpu_base)
}

fn evaluate_hardware_op_health(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    gpu_base: BaselineHealth,
    cpu_base: BaselineHealth,
) -> Vec<OpDiagnostic> {
    let mut op_health = Vec::with_capacity(gpu.ops.len() + cpu.op_results.len());
    for op in &gpu.ops {
        op_health.push(eval_op_with_correctness(
            &OpHealthInput {
                name: &op.name,
                device: "gpu",
                regime: op.regime,
                bytes: op.bytes_per_launch,
                flops: 0,
                measured_us: op.median_us,
                empty_launch_us: gpu.empty_launch_us,
                measured_bw_gb_s: gpu.d2d_copy_gb_s,
                peak_tflops: 0.0,
                baseline_health: gpu_base,
            },
            op.correctness.as_ref(),
        ));
    }

    let cpu_bw = if cpu.host_ram_optimal_gb_s > 0.0 {
        cpu.host_ram_optimal_gb_s
    } else {
        cpu.host_ram_peak_gb_s
    };
    for s in &cpu.op_results {
        let name = format!("{} [{}]", s.op, s.isa.name());
        op_health.push(eval_op_with_correctness(
            &OpHealthInput {
                name: &name,
                device: "cpu",
                regime: OpRegime::MemoryBandwidth,
                bytes: s.bytes_per_op,
                flops: 0,
                measured_us: s.median_us,
                empty_launch_us: cpu.empty_launch_us,
                measured_bw_gb_s: cpu_bw,
                peak_tflops: 0.0,
                baseline_health: cpu_base,
            },
            s.correctness.as_ref(),
        ));
    }
    op_health
}

#[must_use]
pub fn build_hardware_profile(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    gpu_driver: String,
    zebin_pack_ok: bool,
    mut env_checks: Vec<EnvDiagnostic>,
    updated_at_utc: String,
) -> HardwareProfile {
    let (gpu_base, cpu_base) = append_bandwidth_checks(cpu, gpu, zebin_pack_ok, &mut env_checks);
    let op_health = evaluate_hardware_op_health(cpu, gpu, gpu_base, cpu_base);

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
            ple_mmap_ns_per_lookup: cpu.ple_result.map_or(0.0, |p| p.ns_per_lookup),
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

#[must_use]
pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== XeDeek Doctor ({}) ===\nProfile Path: {}\n\nEnv Checks:\n  {:<18} {:<6} DETAIL",
        report.mode, report.hardware_profile_path, "CHECK", "STATUS"
    );
    for c in &report.env_checks {
        let st = match c.status {
            EnvCheckStatus::Ok => "OK",
            EnvCheckStatus::Warn => "WARN",
            EnvCheckStatus::Fail => "FAIL",
        };
        let _ = writeln!(out, "  {:<18} {:<6} {}", c.name, st, c.detail);
        if let Some(ref fix) = c.remediation {
            let _ = writeln!(out, "  {:<18} {:<6} -> {fix}", "", "");
        }
    }

    if let Some(ref p) = report.profile {
        let hdr = if report.mode == "tune" {
            "Hardware Profile & Dispatch Policy"
        } else {
            "Cached Hardware Profile & Dispatch Policy"
        };
        let _ = writeln!(
            out,
            "\n{hdr} (updated {}):\n  GPU      : {} ({} EUs @ {} MHz, driver={})\n  GPU BW   : D2D {:.1} GB/s | PCIe H2D {:.1} GB/s, D2H {:.1} GB/s | launch {:.2} us\n  CPU      : {} ({}P/{}L, {}x L3 {}, ISA={})\n  CPU BW   : RAM peak {:.1} GB/s, opt {:.1} GB/s | SpinPool {:.2} us | PLE mmap {:.1} ns\n  Dispatch : moe_cpu_threads={} | w4a16_isa={} | w3a16_isa={}",
            p.updated_at_utc, p.gpu.name, p.gpu.total_eus, p.gpu.core_clock_mhz, p.fingerprint.gpu_driver,
            p.gpu.d2d_copy_gb_s, p.gpu.pcie_h2d_gb_s, p.gpu.pcie_d2h_gb_s, p.gpu.empty_launch_us,
            p.cpu.model, p.cpu.physical_cores, p.cpu.logical_cores, p.cpu.l3_domains, p.cpu.l3_size, p.cpu.isa_flags,
            p.cpu.host_ram_peak_gb_s, p.cpu.host_ram_optimal_gb_s, p.cpu.empty_launch_us, p.cpu.ple_mmap_ns_per_lookup,
            p.dispatch_policy.optimal_moe_cpu_threads, p.dispatch_policy.cpu_moe_w4a16_isa, p.dispatch_policy.cpu_moe_w3a16_isa
        );
        if !p.op_health.is_empty() {
            let _ = writeln!(out, "\nOp Health (OK / OPTIMIZE / FAULT):\n  {:<5} {:<44} {:<10} {:>8} {:>8} {:>8} {:>6}  STATUS", "DEV", "OP", "REGIME", "MEAS_US", "SOL_US", "BW_GBS", "EFF%");
            for op in &p.op_health {
                let reg = match op.regime {
                    OpRegime::MemoryBandwidth => "mem_bw",
                    OpRegime::ReadWriteSymmetric => "rw_sym",
                    OpRegime::LatencyBound => "latency",
                    OpRegime::ComputeBound => "compute",
                };
                let st = match op.status {
                    OpHealthStatus::Ok => "OK",
                    OpHealthStatus::Optimize => "OPTIMIZE",
                    OpHealthStatus::Fault => "FAULT",
                };
                let _ = writeln!(
                    out,
                    "  {:<5} {:<44} {:<10} {:>8.2} {:>8.2} {:>8.1} {:>5.1}%  {}",
                    op.device,
                    op.name,
                    reg,
                    op.measured_us,
                    op.sol_us,
                    op.achieved_gb_s,
                    op.efficiency_pct,
                    st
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
    let s = &report.summary;
    let _ = writeln!(
        out,
        "\nSummary: env(ok={}, warn={}, fail={}) | ops(ok={}, optimize={}, fault={})",
        s.env_ok, s.env_warn, s.env_fail, s.op_ok, s.op_optimize, s.op_fault
    );
    out
}

struct DaemonProbeSnapshot {
    running: bool,
    state: Option<String>,
    active_model: Option<String>,
}

struct TuneBaseChecks {
    zebin_check: EnvDiagnostic,
    zebin_ok: bool,
    drm_check: EnvDiagnostic,
    cfg_check: EnvDiagnostic,
    models_check: EnvDiagnostic,
    daemon_check: EnvDiagnostic,
}

fn run_hardware_tune_probes(
    cal_path: &Path,
) -> Result<(
    CpuDoctorReport,
    GpuDoctorReport,
    String,
    VramCalibrationRecord,
)> {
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
            cal.stop_reason,
            cal.peak_no_evict_mb,
            cal.global_mb
        );
    }
    let rec = VramCalibrationRecord {
        device: cal.device,
        driver: cal.driver,
        peak_no_evict_mb: cal.peak_no_evict_mb,
        safe_cap_mb: cal.safe_cap_mb,
    };
    let mut store = CalibrationStore::load_or_empty(cal_path)
        .with_context(|| format!("failed to load calibration store at {}", cal_path.display()))?;
    store.upsert(rec.clone())?;
    store.save(cal_path).with_context(|| {
        format!(
            "failed to persist calibration store to {}",
            cal_path.display()
        )
    })?;
    Ok((cpu, gpu, driver, rec))
}

async fn run_doctor_tune(
    xdg: &XdgPaths,
    base: TuneBaseChecks,
    daemon: DaemonProbeSnapshot,
) -> Result<DoctorReport> {
    let (profile_path, cal_path) = (xdg.hardware_profile_path(), xdg.calibration_path());
    let cal_path_bg = cal_path.clone();
    let (cpu_report, gpu_report, gpu_driver, cal_record) =
        tokio::task::spawn_blocking(move || run_hardware_tune_probes(&cal_path_bg))
            .await
            .context("hardware doctor probe task panicked")??;

    let ts = timestamp_iso8601_utc();
    let base_checks = vec![
        base.zebin_check,
        ok_d(
            "level_zero",
            format!("libze_loader.so.1 ready ({})", gpu_report.device_name),
        ),
        base.drm_check,
        base.cfg_check,
        base.models_check,
        ok_d(
            "calibration",
            format!(
                "{} (safe_cap={} MiB, peak_no_evict={} MiB, device={})",
                cal_path.display(),
                cal_record.safe_cap_mb,
                cal_record.peak_no_evict_mb,
                cal_record.device
            ),
        ),
        ok_d(
            "hardware_profile",
            format!("saved to {} ({ts})", profile_path.display()),
        ),
        base.daemon_check,
    ];

    let profile = build_hardware_profile(
        &cpu_report,
        &gpu_report,
        gpu_driver,
        base.zebin_ok,
        base_checks,
        ts,
    );
    let mut store = HardwareProfileStore::load_or_empty(&profile_path).with_context(|| {
        format!(
            "failed to load hardware profile at {}",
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
        daemon_running: daemon.running,
        daemon_state: daemon.state,
        daemon_active_model: daemon.active_model,
        env_checks: profile.env_checks.clone(),
        profile: Some(profile),
        calibration: Some(cal_record),
        summary,
    })
}

pub async fn run_doctor(args: &DoctorArgs, xdg: &XdgPaths) -> Result<DoctorReport> {
    let socket_path = DaemonConfig::load_or_default(xdg.daemon_config_path()).map_or_else(
        |_| xdg.daemon_socket_path(),
        |cfg| cfg.effective_socket_path(xdg),
    );
    let daemon_status = DaemonControlClient::new(socket_path.clone())
        .status()
        .await
        .ok();
    let daemon = DaemonProbeSnapshot {
        running: daemon_status.is_some(),
        state: daemon_status
            .as_ref()
            .map(|s| s.lifecycle.state.as_str().to_owned()),
        active_model: daemon_status.as_ref().and_then(|s| {
            s.lifecycle
                .active_model
                .clone()
                .or_else(|| s.lifecycle.target_model.clone())
        }),
    };

    if args.tune && !args.force {
        if let Some(ref st) = daemon_status {
            if st.lifecycle.state != DaemonStateKind::Unloaded {
                let active = daemon.active_model.as_deref().unwrap_or("<unknown>");
                bail!("cannot run `xedeek doctor --tune` while daemon has model '{active}' in state `{}` on GPU; run `xedeek unload` first, or pass --force", st.lifecycle.state);
            }
        }
    }

    let (zebin_check, zebin_ok) = check_zebin_pack();
    let std_dirs: Vec<&Path> = STANDARD_ZE_LOADER_DIRS.iter().map(Path::new).collect();
    let l0_check = check_level_zero_loader_with(
        std::env::var_os("XEDEEK_ZE_LOADER_PATH").as_deref(),
        std::env::var_os("LD_LIBRARY_PATH").as_deref(),
        &std_dirs,
    );
    let drm_check = check_drm_render_nodes_in(Path::new("/dev/dri"));
    let (cfg_check, models_check, cal_check, cached_cal, prof_check, cached_profile) =
        check_config_files(xdg);
    let daemon_check = check_daemon_status(&socket_path, daemon_status.as_ref());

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
        let summary = DoctorSummary::from_diagnostics(
            &env_checks,
            cached_profile
                .as_ref()
                .map_or(&[][..], |p| p.op_health.as_slice()),
        );
        return Ok(DoctorReport {
            mode: "check".into(),
            hardware_profile_path: xdg.hardware_profile_path().display().to_string(),
            daemon_running: daemon.running,
            daemon_state: daemon.state,
            daemon_active_model: daemon.active_model,
            env_checks,
            profile: cached_profile,
            calibration: cached_cal,
            summary,
        });
    }

    run_doctor_tune(
        xdg,
        TuneBaseChecks {
            zebin_check,
            zebin_ok,
            drm_check,
            cfg_check,
            models_check,
            daemon_check,
        },
        daemon,
    )
    .await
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
        let envs = [
            ok_d("a", "ok"),
            warn_d("b", "warn", ""),
            fail_d("c", "fail", ""),
        ];
        let mk = |name, us, bw, base| {
            evaluate_op_health(&OpHealthInput {
                name,
                device: "gpu",
                regime: OpRegime::MemoryBandwidth,
                bytes: 4_000_000,
                flops: 0,
                measured_us: us,
                empty_launch_us: 4.0,
                measured_bw_gb_s: bw,
                peak_tflops: 0.0,
                baseline_health: base,
            })
        };
        let s = DoctorSummary::from_diagnostics(
            &envs,
            &[
                mk("fast", 12.0, 340.0, BaselineHealth::Healthy),
                mk("slow", 40.0, 340.0, BaselineHealth::Healthy),
                mk("faulty", 12.0, 100.0, BaselineHealth::Degraded),
            ],
        );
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
            CpuHostInfo, CpuIsaFlags, CpuMoeIsa, CpuOpBenchSample, MoeWeightFormat,
        };
        use xedeek_l0::GpuOpProbeSample;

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
            ple_result: None,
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
                correctness: Some(OpCorrectnessResult {
                    passed: false,
                    nan_count: 3,
                    max_abs_diff: 0.125,
                    cos_sim: 0.91,
                    note: Some("avx512 vs scalar failed".into()),
                }),
            }],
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
                regime: OpRegime::ReadWriteSymmetric,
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
        assert!(prof.op_health[0]
            .note
            .as_deref()
            .unwrap_or("")
            .contains("nan_count=16"));
        assert_eq!(prof.op_health[1].status, OpHealthStatus::Fault);
        assert!(prof.op_health[1]
            .note
            .as_deref()
            .unwrap_or("")
            .contains("nan_count=3"));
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

        assert_eq!(
            check_level_zero_loader_with(None, None, &[lib_dir.as_path()]).status,
            EnvCheckStatus::Ok
        );
        assert!(
            check_level_zero_loader_with(Some(fake_loader.as_os_str()), None, &[])
                .detail
                .contains("XEDEEK_ZE_LOADER_PATH")
        );
        assert!(check_level_zero_loader_with(
            Some(tmp.path().join("missing.so").as_os_str()),
            None,
            &[lib_dir.as_path()]
        )
        .remediation
        .as_deref()
        .unwrap_or("")
        .contains("libze_loader.so.1"));
        assert!(check_level_zero_loader_with(None, None, &[])
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("intel-level-zero-gpu"));
    }
}
