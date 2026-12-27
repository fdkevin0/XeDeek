//! Structured JSON report schema and zero-dependency Rich/Plain CLI renderer for `xedeek doctor`.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::IsTerminal as _;

use serde::Serialize;
use xedeek_core::{
    EnvCheckStatus, EnvDiagnostic, HardwareProfile, OpDiagnostic, OpHealthStatus, OpRegime,
    VramCalibrationRecord,
};

pub(crate) const EFFICIENCY_BAR_WIDTH: usize = 10;
const CARD_MIN_INNER_WIDTH: usize = 78;

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD: &str = "\x1b[1m";
const ANSI_DIM: &str = "\x1b[2m";
const ANSI_RED: &str = "\x1b[31m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_YELLOW: &str = "\x1b[33m";
const ANSI_CYAN: &str = "\x1b[36m";
const ANSI_BOLD_RED: &str = "\x1b[1;31m";
const ANSI_BOLD_CYAN: &str = "\x1b[1;36m";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RenderMode {
    Plain,
    Rich,
}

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
            *match c.status {
                EnvCheckStatus::Ok => &mut s.env_ok,
                EnvCheckStatus::Warn => &mut s.env_warn,
                EnvCheckStatus::Fail => &mut s.env_fail,
            } += 1;
        }
        for op in op_health {
            *match op.status {
                OpHealthStatus::Ok => &mut s.op_ok,
                OpHealthStatus::Optimize => &mut s.op_optimize,
                OpHealthStatus::Fault => &mut s.op_fault,
            } += 1;
        }
        s
    }
}

/// Structured kernel pack provenance emitted in [`DoctorReport`] JSON output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KernelPackDiagnostic {
    /// Load origin (`embedded-aot`, `embedded-spirv-cache`, `embedded-spirv-jit`, `env-override`, `dev-fallback`).
    pub origin: String,
    /// Short 16-hex-char SHA-256 ABI digest read from the active trailer or pack, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub abi_sha256: Option<String>,
    /// Compile-time expected 16-hex-char SHA-256 ABI digest (`EXPECTED_KERNEL_ABI_SHA256`).
    pub expected_abi_sha256: String,
    /// Embedded `XZFB` slices (e.g. `acm-g10 (aot)`, `spir64 (spirv-il)`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedded_slices: Vec<String>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernels: Option<KernelPackDiagnostic>,
    pub env_checks: Vec<EnvDiagnostic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<HardwareProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<VramCalibrationRecord>,
    pub summary: DoctorSummary,
}

#[must_use]
pub(crate) fn resolve_render_mode(
    is_tty: bool,
    no_color: Option<&OsStr>,
    clicolor_force: Option<&OsStr>,
) -> RenderMode {
    if no_color.is_some_and(|v| !v.is_empty()) {
        return RenderMode::Plain;
    }
    if clicolor_force.is_some_and(|v| !v.is_empty() && v != OsStr::new("0")) {
        return RenderMode::Rich;
    }
    if is_tty {
        RenderMode::Rich
    } else {
        RenderMode::Plain
    }
}

#[must_use]
pub(crate) fn detect_stdout_render_mode() -> RenderMode {
    resolve_render_mode(
        std::io::stdout().is_terminal(),
        std::env::var_os("NO_COLOR").as_deref(),
        std::env::var_os("CLICOLOR_FORCE").as_deref(),
    )
}

fn efficiency_bar_counts(efficiency_pct: f64, width: usize) -> (usize, usize) {
    let clamped = if efficiency_pct.is_nan() {
        0.0
    } else {
        efficiency_pct.clamp(0.0, 100.0)
    };
    let filled = ((clamped / 100.0) * width as f64).round() as usize;
    let filled = filled.min(width);
    (filled, width - filled)
}

/// Renders a fixed-width Unicode SoL efficiency progress bar (e.g. `████████░░`).
#[must_use]
pub(crate) fn format_efficiency_bar(efficiency_pct: f64, width: usize) -> String {
    let (filled, empty) = efficiency_bar_counts(efficiency_pct, width);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

fn build_card_rows(report: &DoctorReport) -> Vec<(&'static str, String)> {
    let mut rows = Vec::with_capacity(6);
    if let Some(ref p) = report.profile {
        let cap = report.calibration.as_ref().map_or_else(String::new, |c| {
            format!(
                " · cap {} MiB ({:.2} GiB)",
                c.safe_cap_mb,
                c.safe_cap_mb as f64 / 1024.0
            )
        });
        rows.push((
            "GPU",
            format!(
                "{} ({} EUs @ {} MHz){cap}",
                p.gpu.name, p.gpu.total_eus, p.gpu.core_clock_mhz
            ),
        ));
        rows.push((
            "CPU",
            format!(
                "{} ({}P/{}L, {}x L3 {}, {})",
                p.cpu.model,
                p.cpu.physical_cores,
                p.cpu.logical_cores,
                p.cpu.l3_domains,
                p.cpu.l3_size,
                p.cpu.isa_flags
            ),
        ));
        rows.push((
            "Bandwidth",
            format!(
                "VRAM D2D {:.1} GB/s · PCIe {:.1}/{:.1} GB/s · RAM {:.1} GB/s (peak {:.1})",
                p.gpu.d2d_copy_gb_s,
                p.gpu.pcie_h2d_gb_s,
                p.gpu.pcie_d2h_gb_s,
                p.cpu.host_ram_optimal_gb_s,
                p.cpu.host_ram_peak_gb_s
            ),
        ));
        rows.push((
            "Dispatch",
            format!(
                "moe_cpu_threads={} · w4a16={} · w3a16={} · launch {:.2}/{:.2} us",
                p.dispatch_policy.optimal_moe_cpu_threads,
                p.dispatch_policy.cpu_moe_w4a16_isa,
                p.dispatch_policy.cpu_moe_w3a16_isa,
                p.gpu.empty_launch_us,
                p.cpu.empty_launch_us
            ),
        ));
    } else {
        let gpu_line = report.calibration.as_ref().map_or_else(
            || "not tuned (run `xedeek doctor --tune` while GPU is idle)".to_owned(),
            |c| {
                format!(
                    "{} · cap {} MiB ({:.2} GiB)",
                    c.device,
                    c.safe_cap_mb,
                    c.safe_cap_mb as f64 / 1024.0
                )
            },
        );
        rows.push(("GPU", gpu_line));
    }

    let driver = report
        .profile
        .as_ref()
        .map(|p| p.fingerprint.gpu_driver.as_str())
        .or_else(|| {
            report
                .env_checks
                .iter()
                .find(|c| c.name == "drm_driver")
                .map(|c| c.detail.as_str())
        })
        .unwrap_or("unprobed");
    let kernel_desc = report.kernels.as_ref().map_or_else(
        || "none".to_owned(),
        |k| {
            let abi = k.abi_sha256.as_deref().unwrap_or(&k.expected_abi_sha256);
            format!("{} (abi {abi})", k.origin)
        },
    );
    if let Some(backend) = report.env_checks.iter().find(|c| c.name == "gpu_backend") {
        rows.push(("Backend", backend.detail.clone()));
    }
    rows.push(("Stack", format!("driver {driver} · kernels {kernel_desc}")));

    let daemon = if report.daemon_running {
        let st = report.daemon_state.as_deref().unwrap_or("running");
        let model = report.daemon_active_model.as_deref().unwrap_or("none");
        format!("running ({st}, model={model})")
    } else {
        "stopped".to_owned()
    };
    rows.push((
        "Daemon",
        format!("{daemon} · profile {}", report.hardware_profile_path),
    ));
    rows
}

fn write_rich_summary_card(out: &mut String, report: &DoctorReport) {
    let title = format!("XeDeek Doctor ({})", report.mode);
    let rows = build_card_rows(report);
    let label_width = rows
        .iter()
        .map(|(k, _)| k.chars().count())
        .max()
        .unwrap_or(9);
    let max_line = rows
        .iter()
        .map(|(_, v)| label_width + 2 + v.chars().count())
        .max()
        .unwrap_or(0)
        .max(title.chars().count() + 4);
    let inner = (max_line + 2).max(CARD_MIN_INNER_WIDTH);
    let right_bar = inner.saturating_sub(title.chars().count() + 3);

    let _ = writeln!(
        out,
        "{ANSI_CYAN}╭─ {ANSI_BOLD_CYAN}{title}{ANSI_RESET}{ANSI_CYAN} {}╮{ANSI_RESET}",
        "─".repeat(right_bar)
    );
    for (label, value) in rows {
        let content_len = label_width + 2 + value.chars().count();
        let pad = inner.saturating_sub(content_len + 2);
        let _ = writeln!(
            out,
            "{ANSI_CYAN}│{ANSI_RESET} {ANSI_BOLD}{label:<label_width$}{ANSI_RESET}  {value}{} {ANSI_CYAN}│{ANSI_RESET}",
            " ".repeat(pad)
        );
    }
    let _ = writeln!(out, "{ANSI_CYAN}╰{}╯{ANSI_RESET}", "─".repeat(inner));
}

fn write_rich_env_checks(out: &mut String, report: &DoctorReport) {
    let s = &report.summary;
    let _ = writeln!(
        out,
        "\n{ANSI_BOLD}Environment{ANSI_RESET}  {ANSI_DIM}({} ok · {} warn · {} fail){ANSI_RESET}",
        s.env_ok, s.env_warn, s.env_fail
    );
    let name_w = report
        .env_checks
        .iter()
        .map(|c| c.name.chars().count())
        .max()
        .unwrap_or(18)
        .max(18);
    for c in &report.env_checks {
        let (icon, color) = match c.status {
            EnvCheckStatus::Ok => ("✓", ANSI_GREEN),
            EnvCheckStatus::Warn => ("▲", ANSI_YELLOW),
            EnvCheckStatus::Fail => ("✗", ANSI_RED),
        };
        let _ = writeln!(
            out,
            "  {color}{icon}{ANSI_RESET} {:<name_w$}  {}",
            c.name, c.detail
        );
        if c.status != EnvCheckStatus::Ok {
            if let Some(ref fix) = c.remediation {
                let _ = writeln!(out, "    {color}└─{ANSI_RESET} {ANSI_DIM}{fix}{ANSI_RESET}");
            }
        }
    }
}

const fn regime_label(regime: OpRegime) -> &'static str {
    match regime {
        OpRegime::MemoryBandwidth => "mem_bw",
        OpRegime::ReadWriteSymmetric => "rw_sym",
        OpRegime::LatencyBound => "latency",
        OpRegime::ComputeBound => "compute",
    }
}

fn write_rich_op_health(out: &mut String, ops: &[OpDiagnostic]) {
    if ops.is_empty() {
        return;
    }
    let op_w = ops
        .iter()
        .map(|o| o.name.chars().count())
        .max()
        .unwrap_or(24)
        .max(24);
    let _ = writeln!(
        out,
        "\n{ANSI_BOLD}Op Health{ANSI_RESET}  {ANSI_DIM}(OK / OPTIMIZE / FAULT){ANSI_RESET}\n\
         {ANSI_DIM}  {:<5} {:<op_w$} {:<8} {:>8} {:>8} {:>8}  {:<18} STATUS{ANSI_RESET}",
        "DEV", "OP", "REGIME", "MEAS_US", "SOL_US", "BW_GBS", "EFFICIENCY"
    );
    let rule_w = 5 + 1 + op_w + 1 + 8 + 1 + 8 + 1 + 8 + 1 + 8 + 2 + 18 + 1 + 8;
    let _ = writeln!(out, "  {ANSI_DIM}{}{ANSI_RESET}", "─".repeat(rule_w));

    for op in ops {
        let (st_label, bar_color, st_color) = match op.status {
            OpHealthStatus::Ok => ("OK", ANSI_GREEN, ANSI_GREEN),
            OpHealthStatus::Optimize => ("OPTIMIZE", ANSI_YELLOW, ANSI_YELLOW),
            OpHealthStatus::Fault => ("FAULT", ANSI_RED, ANSI_BOLD_RED),
        };
        let (filled, empty) = efficiency_bar_counts(op.efficiency_pct, EFFICIENCY_BAR_WIDTH);
        let eff_pct = if op.efficiency_pct.is_finite() {
            op.efficiency_pct
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "  {:<5} {:<op_w$} {:<8} {:>8.2} {:>8.2} {:>8.1}  {bar_color}{}{ANSI_DIM}{}{ANSI_RESET} {:>5.1}%  {st_color}{st_label}{ANSI_RESET}",
            op.device,
            op.name,
            regime_label(op.regime),
            op.measured_us,
            op.sol_us,
            op.achieved_gb_s,
            "█".repeat(filled),
            "░".repeat(empty),
            eff_pct
        );
        if op.status == OpHealthStatus::Fault {
            if let Some(ref note) = op.note {
                let _ = writeln!(
                    out,
                    "        {ANSI_RED}└─{ANSI_RESET} {ANSI_DIM}{note}{ANSI_RESET}"
                );
            }
        }
    }
}

fn format_doctor_rich(report: &DoctorReport) -> String {
    let mut out = String::with_capacity(1024);
    write_rich_summary_card(&mut out, report);
    write_rich_env_checks(&mut out, report);
    if let Some(ref p) = report.profile {
        write_rich_op_health(&mut out, &p.op_health);
    }
    let s = &report.summary;
    let warn_c = if s.env_warn > 0 {
        ANSI_YELLOW
    } else {
        ANSI_DIM
    };
    let fail_c = if s.env_fail > 0 { ANSI_RED } else { ANSI_DIM };
    let opt_c = if s.op_optimize > 0 {
        ANSI_YELLOW
    } else {
        ANSI_DIM
    };
    let fault_c = if s.op_fault > 0 { ANSI_RED } else { ANSI_DIM };
    let _ = writeln!(
        out,
        "\n{ANSI_BOLD}Summary:{ANSI_RESET} env({ANSI_GREEN}ok={}{ANSI_RESET}, {warn_c}warn={}{ANSI_RESET}, {fail_c}fail={}{ANSI_RESET}) | ops({ANSI_GREEN}ok={}{ANSI_RESET}, {opt_c}optimize={}{ANSI_RESET}, {fault_c}fault={}{ANSI_RESET})",
        s.env_ok, s.env_warn, s.env_fail, s.op_ok, s.op_optimize, s.op_fault
    );
    out
}

fn format_doctor_plain(report: &DoctorReport) -> String {
    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "=== XeDeek Doctor ({}) ===\nProfile Path: {}\n\nEnvironment:\n  {:<18} {:<6} DETAIL",
        report.mode, report.hardware_profile_path, "CHECK", "STATUS"
    );
    for c in &report.env_checks {
        let st = match c.status {
            EnvCheckStatus::Ok => "OK",
            EnvCheckStatus::Warn => "WARN",
            EnvCheckStatus::Fail => "FAIL",
        };
        let _ = writeln!(out, "  {:<18} {:<6} {}", c.name, st, c.detail);
        if c.status != EnvCheckStatus::Ok {
            if let Some(ref fix) = c.remediation {
                let _ = writeln!(out, "  {:<18} {:<6} -> {fix}", "", "");
            }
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
            let _ = writeln!(
                out,
                "\nOp Health (OK / OPTIMIZE / FAULT):\n  {:<5} {:<44} {:<10} {:>8} {:>8} {:>8}  {:<18} STATUS",
                "DEV", "OP", "REGIME", "MEAS_US", "SOL_US", "BW_GBS", "EFFICIENCY"
            );
            for op in &p.op_health {
                let st = match op.status {
                    OpHealthStatus::Ok => "OK",
                    OpHealthStatus::Optimize => "OPTIMIZE",
                    OpHealthStatus::Fault => "FAULT",
                };
                let bar = format_efficiency_bar(op.efficiency_pct, EFFICIENCY_BAR_WIDTH);
                let _ = writeln!(
                    out,
                    "  {:<5} {:<44} {:<10} {:>8.2} {:>8.2} {:>8.1}  {bar} {:>5.1}%  {st}",
                    op.device,
                    op.name,
                    regime_label(op.regime),
                    op.measured_us,
                    op.sol_us,
                    op.achieved_gb_s,
                    op.efficiency_pct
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

/// Renders a [`DoctorReport`] using the specified terminal [`RenderMode`].
#[must_use]
pub(crate) fn format_doctor_report_with_mode(report: &DoctorReport, mode: RenderMode) -> String {
    match mode {
        RenderMode::Rich => format_doctor_rich(report),
        RenderMode::Plain => format_doctor_plain(report),
    }
}

/// Renders a [`DoctorReport`] for stdout, enabling Rich TTY formatting automatically when stdout
/// is a terminal (or `CLICOLOR_FORCE` is set) and degrading cleanly to ANSI-free plain text when
/// piped or when `NO_COLOR` is set.
#[must_use]
pub fn format_doctor_report(report: &DoctorReport) -> String {
    format_doctor_report_with_mode(report, detect_stdout_render_mode())
}

#[cfg(test)]
mod tests {
    use xedeek_core::{
        evaluate_op_health, BaselineHealth, CpuIsaChoice, CpuProfile, DispatchPolicy, GpuProfile,
        HardwareFingerprint, OpHealthInput,
    };

    use super::*;

    fn sample_profile(
        env_checks: Vec<EnvDiagnostic>,
        op_health: Vec<OpDiagnostic>,
    ) -> HardwareProfile {
        HardwareProfile {
            fingerprint: HardwareFingerprint {
                gpu_vendor_id: 0x8086,
                gpu_device_id: 0x56a0,
                gpu_driver: "l0-xe-7.0.0".into(),
                cpu_model: "AMD Ryzen 9 7950X".into(),
                cpuset_cores: 32,
            },
            gpu: GpuProfile {
                name: "Intel Arc A770".into(),
                total_eus: 512,
                core_clock_mhz: 2400,
                d2d_copy_gb_s: 420.0,
                pcie_h2d_gb_s: 24.0,
                pcie_d2h_gb_s: 24.0,
                empty_launch_us: 4.0,
                peak_tflops: 0.0,
            },
            cpu: CpuProfile {
                model: "AMD Ryzen 9 7950X".into(),
                isa_flags: "AVX-512".into(),
                physical_cores: 16,
                logical_cores: 32,
                l3_domains: 2,
                l3_size: "32M".into(),
                host_ram_peak_gb_s: 60.0,
                host_ram_optimal_gb_s: 58.0,
                empty_launch_us: 2.0,
                ple_mmap_ns_per_lookup: 12.0,
            },
            dispatch_policy: DispatchPolicy {
                optimal_moe_cpu_threads: 8,
                cpu_moe_w4a16_isa: CpuIsaChoice::Avx512,
                cpu_moe_w3a16_isa: CpuIsaChoice::Avx512,
            },
            env_checks,
            op_health,
            updated_at_utc: "2026-12-28T00:00:00Z".into(),
        }
    }

    fn sample_report() -> DoctorReport {
        let env_checks = vec![
            EnvDiagnostic {
                name: "zebin_pack".into(),
                status: EnvCheckStatus::Ok,
                detail: "origin=embedded-aot, abi_sha256=0123456789abcdef".into(),
                remediation: Some("should-not-render-on-ok".into()),
            },
            EnvDiagnostic {
                name: "drm_driver".into(),
                status: EnvCheckStatus::Warn,
                detail: "renderD128: bound to legacy i915.ko (Intel Arc 0x56a0)".into(),
                remediation: Some("i915.force_probe=!56a0 xe.force_probe=56a0".into()),
            },
            EnvDiagnostic {
                name: "level_zero".into(),
                status: EnvCheckStatus::Fail,
                detail: "libze_loader.so.1 not found".into(),
                remediation: Some("install intel-level-zero-gpu".into()),
            },
        ];
        let op_health = vec![
            OpDiagnostic {
                name: "gdn_recurrent_m1".into(),
                device: "gpu".into(),
                regime: OpRegime::ReadWriteSymmetric,
                bytes: 4_194_304,
                measured_us: 15.0,
                sol_us: 12.44,
                achieved_gb_s: 279.6,
                efficiency_pct: 82.9,
                status: OpHealthStatus::Ok,
                note: None,
            },
            OpDiagnostic {
                name: "moe_w4a16 [avx512]".into(),
                device: "cpu".into(),
                regime: OpRegime::MemoryBandwidth,
                bytes: 1_048_576,
                measured_us: 40.0,
                sol_us: 18.0,
                achieved_gb_s: 26.2,
                efficiency_pct: 45.0,
                status: OpHealthStatus::Optimize,
                note: None,
            },
            OpDiagnostic {
                name: "bad_kernel".into(),
                device: "gpu".into(),
                regime: OpRegime::MemoryBandwidth,
                bytes: 4_000_000,
                measured_us: 50.0,
                sol_us: 12.0,
                achieved_gb_s: 80.0,
                efficiency_pct: 24.0,
                status: OpHealthStatus::Fault,
                note: Some("correctness gate FAILED (nan_count=16)".into()),
            },
        ];
        let summary = DoctorSummary::from_diagnostics(&env_checks, &op_health);
        DoctorReport {
            mode: "check".into(),
            hardware_profile_path: "/tmp/xedeek/hardware_profile.json".into(),
            daemon_running: true,
            daemon_state: Some("ready".into()),
            daemon_active_model: Some("qwen4-35b-a3b".into()),
            kernels: Some(KernelPackDiagnostic {
                origin: "embedded-aot".into(),
                abi_sha256: Some("0123456789abcdef".into()),
                expected_abi_sha256: "0123456789abcdef".into(),
                embedded_slices: vec!["acm-g10 (aot)".into()],
            }),
            env_checks: env_checks.clone(),
            profile: Some(sample_profile(env_checks, op_health)),
            calibration: Some(VramCalibrationRecord {
                device: "Intel Arc A770".into(),
                driver: "l0-xe-7.0.0".into(),
                peak_no_evict_mb: 16000,
                safe_cap_mb: 15744,
            }),
            summary,
        }
    }

    #[test]
    fn doctor_summary_tallies_env_and_op_statuses() {
        let envs = [
            EnvDiagnostic {
                name: "a".into(),
                status: EnvCheckStatus::Ok,
                detail: "ok".into(),
                remediation: None,
            },
            EnvDiagnostic {
                name: "b".into(),
                status: EnvCheckStatus::Warn,
                detail: "warn".into(),
                remediation: Some(String::new()),
            },
            EnvDiagnostic {
                name: "c".into(),
                status: EnvCheckStatus::Fail,
                detail: "fail".into(),
                remediation: Some(String::new()),
            },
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
    fn render_mode_respects_tty_no_color_and_clicolor_force() {
        assert_eq!(resolve_render_mode(true, None, None), RenderMode::Rich);
        assert_eq!(resolve_render_mode(false, None, None), RenderMode::Plain);
        assert_eq!(
            resolve_render_mode(true, Some(OsStr::new("1")), None),
            RenderMode::Plain
        );
        assert_eq!(
            resolve_render_mode(true, Some(OsStr::new("1")), Some(OsStr::new("1"))),
            RenderMode::Plain
        );
        assert_eq!(
            resolve_render_mode(true, Some(OsStr::new("")), None),
            RenderMode::Rich
        );
        assert_eq!(
            resolve_render_mode(false, None, Some(OsStr::new("1"))),
            RenderMode::Rich
        );
        assert_eq!(
            resolve_render_mode(false, None, Some(OsStr::new("0"))),
            RenderMode::Plain
        );
    }

    #[test]
    fn efficiency_bar_handles_zero_mid_full_overflow_negative_and_nan() {
        assert_eq!(format_efficiency_bar(0.0, 10), "░░░░░░░░░░");
        assert_eq!(format_efficiency_bar(50.0, 10), "█████░░░░░");
        assert_eq!(format_efficiency_bar(82.9, 10), "████████░░");
        assert_eq!(format_efficiency_bar(100.0, 10), "██████████");
        assert_eq!(format_efficiency_bar(142.5, 10), "██████████");
        assert_eq!(format_efficiency_bar(-12.0, 10), "░░░░░░░░░░");
        assert_eq!(format_efficiency_bar(f64::NAN, 10), "░░░░░░░░░░");
        assert_eq!(format_efficiency_bar(f64::NEG_INFINITY, 10), "░░░░░░░░░░");
        assert_eq!(format_efficiency_bar(f64::INFINITY, 10), "██████████");
    }

    #[test]
    fn rich_renderer_emits_card_semantic_icons_remediation_and_efficiency_bars() {
        let report = sample_report();
        let rich = format_doctor_report_with_mode(&report, RenderMode::Rich);

        assert!(rich.contains('\x1b'));
        assert!(rich.contains("╭─") && rich.contains("╰─") && rich.contains("Intel Arc A770"));
        assert!(rich.contains("VRAM D2D 420.0 GB/s") && rich.contains("embedded-aot"));
        assert!(rich.contains("✓") && rich.contains("▲") && rich.contains("✗"));
        assert!(rich.contains("└─") && rich.contains("i915.force_probe=!56a0 xe.force_probe=56a0"));
        assert!(rich.contains("install intel-level-zero-gpu"));
        assert!(!rich.contains("should-not-render-on-ok"));
        assert!(rich.contains("████████") && rich.contains("82.9%"));
        assert!(rich.contains("correctness gate FAILED (nan_count=16)"));
    }

    #[test]
    fn summary_card_shows_predicted_gpu_backend_badge() {
        use super::super::hw_checks::{gpu_backend_diag, GpuBackendPrediction};
        let mut report = sample_report();
        report
            .env_checks
            .push(gpu_backend_diag(Ok(GpuBackendPrediction::XeDirect)));
        let rows = build_card_rows(&report);
        assert_eq!(
            rows.iter().find(|(label, _)| *label == "Backend"),
            Some(&("Backend", "Direct-xe (0 UMD)".to_owned()))
        );
    }

    #[test]
    fn plain_renderer_strips_ansi_and_preserves_structured_output() {
        let report = sample_report();
        let plain = format_doctor_report_with_mode(&report, RenderMode::Plain);

        assert!(!plain.contains('\x1b'));
        assert!(plain.contains("=== XeDeek Doctor (check) ==="));
        assert!(plain.contains("i915.force_probe=!56a0 xe.force_probe=56a0"));
        assert!(!plain.contains("should-not-render-on-ok"));
        assert!(plain.contains("████████░░  82.9%"));
        assert!(
            plain.contains("Summary: env(ok=1, warn=1, fail=1) | ops(ok=1, optimize=1, fault=1)")
        );
    }
}
