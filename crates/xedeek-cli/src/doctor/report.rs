//! Structured JSON report schema and zero-dependency Rich/Plain CLI renderer for `xedeek doctor`.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::IsTerminal as _;

use serde::Serialize;
use xedeek_sys::EnvCheckStatus::{Fail, Ok as OkS, Warn};
use xedeek_sys::{
    EnvCheckStatus, EnvDiagnostic, HardwareProfile, OpDiagnostic, OpHealthStatus, OpRegime,
    VramCalibrationRecord,
};

const BAR_WIDTH: usize = 8;
const CHECK_MAX_COLS: usize = 88;
const TUNE_MAX_COLS: usize = 96;
const OP_NAME_MAX_COLS: usize = 36;
const ROW_PREFIX_COLS: usize = 13; // "  ✓ label    "
const TUNE_FIX: &str = "run xedeek doctor --tune";
const GPU_CHECKS: [&str; 6] = [
    "drm_render",
    "gpu_backend",
    "level_zero",
    "drm_driver",
    "pcie_link",
    "rebar",
];
const RICH_ANSI: [&str; 8] = [
    "\x1b[0m",
    "\x1b[1m",
    "\x1b[2m",
    "\x1b[31m",
    "\x1b[32m",
    "\x1b[33m",
    "\x1b[1;31m",
    "\x1b[1;36m",
];
const PLAIN_ANSI: [&str; 8] = [""; 8];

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
                OkS => &mut s.env_ok,
                Warn => &mut s.env_warn,
                Fail => &mut s.env_fail,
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
    let force = clicolor_force.is_some_and(|v| !v.is_empty() && v != OsStr::new("0"));
    if no_color.is_some_and(|v| !v.is_empty()) || !(force || is_tty) {
        RenderMode::Plain
    } else {
        RenderMode::Rich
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

type Row = (&'static str, EnvCheckStatus, String, Option<String>);

fn bar_counts(pct: f64, width: usize) -> (usize, usize) {
    let c = if pct.is_nan() {
        0.0
    } else {
        pct.clamp(0.0, 100.0)
    };
    let filled = (((c / 100.0) * width as f64).round() as usize).min(width);
    (filled, width - filled)
}

fn truncate_cols(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_owned();
    }
    if max == 0 {
        return String::new();
    }
    let mut head: String = s.chars().take(max - 1).collect();
    head.push('…');
    head
}

fn compact_fix(raw: &str) -> String {
    let clean = raw.replace('`', "");
    if let Some(i) = clean.find("i915.force_probe=") {
        let params: Vec<&str> = clean[i..].split_whitespace().take(2).collect();
        return format!("xe.ko: {}", params.join(" "));
    }
    for (k, v) in [
        ("xedeek doctor --tune", TUNE_FIX),
        ("xedeek daemon start", "run xedeek daemon start"),
        (
            "XEDEEK_KERNELS_DIR",
            "get release binary or set XEDEEK_KERNELS_DIR",
        ),
        ("intel-level-zero-gpu", "install intel-level-zero-gpu"),
    ] {
        if clean.contains(k) {
            return v.into();
        }
    }
    clean
}

fn find<'a>(r: &'a DoctorReport, name: &str) -> Option<&'a EnvDiagnostic> {
    r.env_checks.iter().find(|c| c.name == name)
}

fn fix_of(c: Option<&EnvDiagnostic>) -> Option<String> {
    let raw = c.filter(|d| d.status != OkS)?.remediation.as_deref()?;
    Some(compact_fix(raw))
}

fn worst<'a>(r: &'a DoctorReport, names: &[&str]) -> (EnvCheckStatus, Option<&'a EnvDiagnostic>) {
    let rank = |s| usize::from(s == Warn) + usize::from(s == Fail) * 2;
    let best = names
        .iter()
        .filter_map(|n| find(r, n))
        .max_by_key(|d| rank(d.status));
    best.map_or((OkS, None), |d| (d.status, Some(d)))
}

fn after_colon(s: &str) -> &str {
    s.split_once(": ").map_or(s, |(_, x)| x)
}

fn compact_gpu_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let no_driver = trimmed.strip_suffix(" (xe.ko)").unwrap_or(trimmed);
    let cleaned = no_driver.replace("(R)", "").replace("(TM)", "");
    cleaned
        .strip_suffix(" Graphics")
        .unwrap_or(&cleaned)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn gpu_row(r: &DoctorReport, tune: bool) -> Row {
    let (st, culprit) = worst(r, &GPU_CHECKS);
    let fix = fix_of(culprit);
    if st == Fail {
        let d = culprit.map_or("unavailable", |c| c.detail.as_str());
        return ("gpu", st, d.into(), fix);
    }
    let drv = find(r, "drm_driver").map(|c| after_colon(&c.detail));
    let mut p: Vec<String> = Vec::with_capacity(5);
    if let Some(ref prof) = r.profile {
        let g = &prof.gpu;
        let name = compact_gpu_name(&g.name);
        let eu = format!("{name} ({} EU @ {}MHz)", g.total_eus, g.core_clock_mhz);
        p.push(if tune { eu } else { name });
    } else if let Some(ref cal) = r.calibration {
        p.push(compact_gpu_name(&cal.device));
    } else if let Some((_, x)) = drv.and_then(|s| s.split_once('(')) {
        p.extend(x.split(')').next().map(str::to_owned));
    }
    let backend = find(r, "gpu_backend").map(|b| {
        let d = b.detail.as_str();
        if d.starts_with("Direct-xe") {
            "Direct-xe"
        } else if d.starts_with("Level Zero") {
            "L0"
        } else {
            d
        }
    });
    if let Some(b) = drv {
        let k = if b.contains("i915") {
            "i915"
        } else {
            b.split_whitespace().next().unwrap_or(b)
        };
        if !(k == "xe" && backend == Some("Direct-xe")) {
            p.push(k.into());
        }
    }
    if let Some(s) = backend {
        p.push(s.into());
    }
    if tune {
        if let Some(ref c) = r.calibration {
            p.push(format!("cap {} MiB", c.safe_cap_mb));
        }
    } else {
        if let Some(c) = find(r, "pcie_link") {
            let l = after_colon(&c.detail).split(" (").next().unwrap_or("");
            let l = l.replace(" PCIe", "").replace(".0 GT/s", "GT/s");
            let tag = if c.status == OkS { "" } else { " (downgraded)" };
            p.push(format!("PCIe {l}{tag}"));
        }
        if let Some(c) = find(r, "rebar") {
            let sz = c.detail.split_once("BAR2 ").map_or("?", |(_, x)| x);
            let sz = sz.split(['/', '(']).next().unwrap_or("?").trim();
            let tag = if c.status == OkS { "" } else { " (capped)" };
            p.push(format!("ReBAR {sz}{tag}"));
        }
    }
    let detail = if p.is_empty() {
        "unprobed".into()
    } else {
        p.join(" · ")
    };
    ("gpu", st, detail, fix)
}

fn push_core_rows(rows: &mut Vec<Row>, r: &DoctorReport, tune: bool) {
    rows.push(gpu_row(r, tune));
    let cpu_d = find(r, "cpu").map(|c| c.detail.clone()).or_else(|| {
        let c = &r.profile.as_ref()?.cpu;
        Some(format!(
            "{} ({}P/{}L, {})",
            c.model, c.physical_cores, c.logical_cores, c.isa_flags
        ))
    });
    rows.push(("cpu", OkS, cpu_d.unwrap_or_else(|| "unprobed".into()), None));

    let kc = find(r, "zebin_pack");
    let kst = kc.map_or(OkS, |d| d.status);
    let kd = if kst != OkS {
        let raw = kc.map_or("missing", |x| x.detail.as_str());
        raw.split_once(", ").map_or(raw, |(_, rest)| rest).into()
    } else if let Some(ref k) = r.kernels {
        let abi = k.abi_sha256.as_deref().unwrap_or(&k.expected_abi_sha256);
        let sl: Vec<&str> = k
            .embedded_slices
            .iter()
            .map(|s| s.split(" (").next().unwrap_or(s))
            .collect();
        let h = if sl.is_empty() {
            k.origin.clone()
        } else {
            format!("{} [{}]", k.origin, sl.join(", "))
        };
        format!("{h} · abi {abi}")
    } else {
        kc.map_or("ok", |x| x.detail.as_str()).into()
    };
    rows.push(("kernels", kst, kd, fix_of(kc)));
}

fn push_check_rows(rows: &mut Vec<Row>, r: &DoctorReport) {
    let cfg_fail = ["daemon_config", "models_registry"]
        .into_iter()
        .filter_map(|n| find(r, n))
        .find(|c| c.status == Fail);
    if let Some(c) = cfg_fail {
        let d = format!("{}: {}", c.name, c.detail);
        rows.push(("service", Fail, d, fix_of(Some(c))));
    } else if !r.daemon_running {
        rows.push((
            "service",
            Warn,
            "stopped".into(),
            Some("run xedeek daemon start".into()),
        ));
    } else {
        let st = r.daemon_state.as_deref().unwrap_or("running");
        let model = r.daemon_active_model.as_deref().unwrap_or("none");
        let bind = find(r, "daemon_status")
            .and_then(|c| c.detail.split_once("http://"))
            .map(|(_, x)| x.trim_end_matches(')'));
        let d = bind.map_or_else(
            || format!("{st} · {model}"),
            |a| format!("{st} · {model} · {a}"),
        );
        rows.push(("service", OkS, d, None));
    }

    let tf = Some(TUNE_FIX.into());
    if let Some(c) = find(r, "hardware_profile").filter(|d| d.status != OkS) {
        let d = if c.status == Fail {
            &c.detail
        } else if c.detail.starts_with("outdated") {
            c.detail.split(" — ").next().unwrap_or(&c.detail)
        } else {
            "outdated"
        };
        rows.push(("profile", c.status, d.into(), tf));
    } else if let Some(c) = find(r, "calibration").filter(|d| d.status != OkS) {
        rows.push(("profile", c.status, "outdated (calibration)".into(), tf));
    } else if let Some(ref p) = r.profile {
        let cap = r
            .calibration
            .as_ref()
            .map_or_else(String::new, |c| format!(" · cap {} MiB", c.safe_cap_mb));
        let d = &p.dispatch_policy;
        let s = format!(
            "ok{cap} · {}T · w4={} w3={}",
            d.optimal_moe_cpu_threads, d.cpu_moe_w4a16_isa, d.cpu_moe_w3a16_isa
        );
        rows.push(("profile", OkS, s, None));
    } else {
        rows.push(("profile", Warn, "outdated".into(), tf));
    }
}

fn write_rows(out: &mut String, mode: &str, rows: &[Row], a: &[&str; 8], max_cols: usize) {
    let [rst, bold, dim, red, grn, yel, _, bcyan] = *a;
    let ok = rows.iter().filter(|r| r.1 == OkS).count();
    let warn = rows.iter().filter(|r| r.1 == Warn).count();
    let fail = rows.len() - ok - warn;
    let wc = if warn > 0 { yel } else { dim };
    let fc = if fail > 0 { red } else { dim };
    let _ = writeln!(out, "{bcyan}XeDeek Doctor ({mode}){rst}  {grn}{ok} ok{rst} · {wc}{warn} warn{rst} · {fc}{fail} fail{rst}");
    let budget = max_cols.saturating_sub(ROW_PREFIX_COLS);
    for (label, st, detail, fix) in rows {
        let (icon, col) = match st {
            OkS => ("✓", grn),
            Warn => ("▲", yel),
            Fail => ("✗", red),
        };
        let _ = write!(out, "  {col}{icon}{rst} {bold}{label:<7}{rst}  ");
        if let Some(fix) = fix.as_deref().filter(|_| *st != OkS) {
            let f = truncate_cols(fix, budget.saturating_sub(11));
            let d = truncate_cols(detail, budget.saturating_sub(f.chars().count() + 3));
            let _ = writeln!(out, "{d} {dim}→ {f}{rst}");
        } else {
            let _ = writeln!(out, "{}", truncate_cols(detail, budget));
        }
    }
}

fn op_label(name: &str) -> String {
    let s = name
        .replace("_H2048_I512", "")
        .replace("[AVX-512 BF16]", "[BF16]")
        .replace("[AVX-512]", "[AVX512]");
    truncate_cols(&s, OP_NAME_MAX_COLS)
}

fn write_op_health_table(out: &mut String, ops: &[OpDiagnostic], s: &DoctorSummary, a: &[&str; 8]) {
    if ops.is_empty() {
        return;
    }
    let [rst, bold, dim, red, grn, yel, bred, _] = *a;
    let op_w = ops
        .iter()
        .map(|o| op_label(&o.name).chars().count())
        .max()
        .unwrap_or(20)
        .clamp(20, OP_NAME_MAX_COLS);
    let oc = if s.op_optimize > 0 { yel } else { dim };
    let fc = if s.op_fault > 0 { red } else { dim };
    let rule = "─".repeat((59 + op_w).min(TUNE_MAX_COLS - 2));
    let _ = writeln!(
        out,
        "\n{bold}Op Health{rst}  {grn}{} ok{rst} · {oc}{} optimize{rst} · {fc}{} fault{rst}",
        s.op_ok, s.op_optimize, s.op_fault
    );
    let _ = writeln!(out, "{dim}  DEV {:<op_w$} REGIME    MEAS    SOL  GB/S EFFICIENCY      STATUS{rst}\n{dim}  {rule}{rst}", "OP");
    for op in ops {
        let reg = match op.regime {
            OpRegime::MemoryBandwidth => "mem_bw",
            OpRegime::ReadWriteSymmetric => "rw_sym",
            OpRegime::LatencyBound => "latency",
            OpRegime::ComputeBound => "compute",
        };
        let (st, bc, sc) = match op.status {
            OpHealthStatus::Ok => ("OK", grn, grn),
            OpHealthStatus::Optimize => ("OPTIMIZE", yel, yel),
            OpHealthStatus::Fault => ("FAULT", red, bred),
        };
        let (f, e) = bar_counts(op.efficiency_pct, BAR_WIDTH);
        let eff = if op.efficiency_pct.is_finite() {
            op.efficiency_pct
        } else {
            0.0
        };
        let name = op_label(&op.name);
        let (bf, be) = ("█".repeat(f), "░".repeat(e));
        let _ = writeln!(out, "  {:<3} {name:<op_w$} {reg:<7} {:>6.1} {:>6.1} {:>5.1} {bc}{bf}{rst}{dim}{be}{rst} {eff:>5.1}% {sc}{st}{rst}", op.device, op.measured_us, op.sol_us, op.achieved_gb_s);
        if let Some(note) = op
            .note
            .as_deref()
            .filter(|_| op.status == OpHealthStatus::Fault)
        {
            let _ = writeln!(
                out,
                "      {red}→ {}{rst}",
                truncate_cols(note, TUNE_MAX_COLS - 10)
            );
        }
    }
}

/// Renders a [`DoctorReport`] using the specified terminal [`RenderMode`].
#[must_use]
pub(crate) fn format_doctor_report_with_mode(report: &DoctorReport, mode: RenderMode) -> String {
    let ansi = if mode == RenderMode::Rich {
        &RICH_ANSI
    } else {
        &PLAIN_ANSI
    };
    let tune = report.mode == "tune";
    let mut rows = Vec::with_capacity(6);
    push_core_rows(&mut rows, report, tune);
    if let (true, Some(p)) = (tune, report.profile.as_ref()) {
        let (g, c, d) = (&p.gpu, &p.cpu, &p.dispatch_policy);
        let (bw_st, bw_c) = worst(report, &["gpu_d2d_bw", "gpu_pcie_bw", "cpu_host_ram_bw"]);
        let bw = format!(
            "VRAM {:.1} · PCIe {:.1}/{:.1} · RAM {:.1} GB/s (peak {:.1})",
            g.d2d_copy_gb_s,
            g.pcie_h2d_gb_s,
            g.pcie_d2h_gb_s,
            c.host_ram_optimal_gb_s,
            c.host_ram_peak_gb_s
        );
        let pol = format!(
            "threads={} · w4={} · w3={} · launch {:.1}/{:.1}us · PLE {:.0}ns",
            d.optimal_moe_cpu_threads,
            d.cpu_moe_w4a16_isa,
            d.cpu_moe_w3a16_isa,
            g.empty_launch_us,
            c.empty_launch_us,
            c.ple_mmap_ns_per_lookup
        );
        rows.push(("bw", bw_st, bw, fix_of(bw_c)));
        rows.push(("policy", OkS, pol, None));
    } else if !tune {
        push_check_rows(&mut rows, report);
    }
    if let Some(c) = find(report, "nvme_direct_io") {
        rows.push(("storage", c.status, c.detail.clone(), fix_of(Some(c))));
    }
    if tune {
        let saved = format!("saved {}", report.hardware_profile_path);
        rows.push(("profile", OkS, saved, None));
    }
    let mut out = String::with_capacity(if tune { 1024 } else { 512 });
    let cols = if tune { TUNE_MAX_COLS } else { CHECK_MAX_COLS };
    write_rows(&mut out, &report.mode, &rows, ansi, cols);
    if let (true, Some(p)) = (tune, report.profile.as_ref()) {
        write_op_health_table(&mut out, &p.op_health, &report.summary, ansi);
    }
    out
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
    use xedeek_sys::{
        evaluate_op_health, BaselineHealth, CpuIsa, CpuIsaChoice, CpuProfile, DispatchPolicy,
        GpuProfile, HardwareFingerprint, OpHealthInput,
    };

    use super::*;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for next in chars.by_ref() {
                    if next == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    fn max_visible_width(rendered: &str) -> usize {
        rendered
            .lines()
            .map(|l| strip_ansi(l).chars().count())
            .max()
            .unwrap_or(0)
    }

    fn env(name: &str, status: EnvCheckStatus, detail: &str, fix: Option<&str>) -> EnvDiagnostic {
        EnvDiagnostic {
            name: name.into(),
            status,
            detail: detail.into(),
            remediation: fix.map(str::to_owned),
        }
    }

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
                isa_flags: "avx512f,avx512bw,avx512vl,avx512bf16,avx2,fma,f16c".into(),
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
                cpu_moe_w4a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
                cpu_moe_w3a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            },
            env_checks,
            op_health,
            updated_at_utc: "2026-12-28T00:00:00Z".into(),
        }
    }

    fn sample_ops() -> Vec<OpDiagnostic> {
        vec![
            OpDiagnostic {
                name: "gdn_recurrent_m1".into(),
                device: "gpu".into(),
                regime: OpRegime::ReadWriteSymmetric,
                bytes: 4_194_304,
                measured_us: 18.0,
                sol_us: 17.98,
                achieved_gb_s: 233.0,
                efficiency_pct: 99.9,
                status: OpHealthStatus::Ok,
                note: None,
            },
            OpDiagnostic {
                name: "moe_w4a16_g128_gate_up_swiglu_H2048_I512 [AVX-512 BF16]".into(),
                device: "cpu".into(),
                regime: OpRegime::MemoryBandwidth,
                bytes: 1_048_576,
                measured_us: 40.0,
                sol_us: 20.0,
                achieved_gb_s: 26.2,
                efficiency_pct: 50.0,
                status: OpHealthStatus::Optimize,
                note: None,
            },
            OpDiagnostic {
                name: "bad_kernel".into(),
                device: "gpu".into(),
                regime: OpRegime::MemoryBandwidth,
                bytes: 4_000_000,
                measured_us: 50.0,
                sol_us: 13.5,
                achieved_gb_s: 80.0,
                efficiency_pct: 27.0,
                status: OpHealthStatus::Fault,
                note: Some("correctness gate FAILED (nan_count=16)".into()),
            },
        ]
    }

    fn sample_report(mode: &str) -> DoctorReport {
        let env_checks = vec![
            env(
                "zebin_pack",
                OkS,
                "origin=embedded-aot, abi_sha256=0123456789abcdef",
                Some("should-not-render-on-ok"),
            ),
            env(
                "drm_driver",
                OkS,
                "renderD128: xe (Intel Arc 0x56a0, acm-g10)",
                None,
            ),
            env("gpu_backend", OkS, "Direct-xe (0 UMD)", None),
            env(
                "pcie_link",
                OkS,
                "renderD128: 16.0 GT/s PCIe x16 (max 16.0 GT/s PCIe x16)",
                None,
            ),
            env(
                "rebar",
                OkS,
                "renderD128: BAR2 16.0 GiB / VRAM 16.0 GiB (Resizable BAR enabled)",
                None,
            ),
            env(
                "cpu",
                OkS,
                "AMD Ryzen 9 7950X (16P/32L, AVX-512 BF16)",
                None,
            ),
            env(
                "daemon_status",
                OkS,
                "running (state=ready, model=qwen4-35b-a3b, http://127.0.0.1:8080)",
                None,
            ),
            env(
                "hardware_profile",
                Warn,
                "outdated (backend, AVX512-BF16) — updated 2026-12-01T00:00:00Z",
                Some("run `xedeek doctor --tune`"),
            ),
        ];
        let op_health = sample_ops();
        let summary = DoctorSummary::from_diagnostics(&env_checks, &op_health);
        let profile = sample_profile(env_checks.clone(), op_health);
        DoctorReport {
            mode: mode.into(),
            hardware_profile_path: "/tmp/xedeek/hardware_profile.json".into(),
            daemon_running: true,
            daemon_state: Some("ready".into()),
            daemon_active_model: Some("qwen4-35b-a3b".into()),
            kernels: Some(KernelPackDiagnostic {
                origin: "embedded-aot".into(),
                abi_sha256: Some("0123456789abcdef".into()),
                expected_abi_sha256: "0123456789abcdef".into(),
                embedded_slices: vec!["acm-g10 (aot)".into(), "spir64 (spirv-il)".into()],
            }),
            summary,
            env_checks,
            profile: Some(profile),
            calibration: Some(VramCalibrationRecord {
                device: "Intel Arc A770".into(),
                driver: "l0-xe-7.0.0".into(),
                peak_no_evict_mb: 16000,
                safe_cap_mb: 15744,
            }),
        }
    }

    #[test]
    fn doctor_summary_tallies_env_and_op_statuses() {
        let envs = [
            env("a", OkS, "ok", None),
            env("b", Warn, "w", Some("")),
            env("c", Fail, "f", Some("")),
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
                mk("fast", 16.0, 340.0, BaselineHealth::Healthy),
                mk("slow", 40.0, 340.0, BaselineHealth::Healthy),
                mk("faulty", 16.0, 100.0, BaselineHealth::Degraded),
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
        assert_eq!(bar_counts(0.0, 10), (0, 10));
        assert_eq!(bar_counts(50.0, 10), (5, 5));
        assert_eq!(bar_counts(82.9, 10), (8, 2));
        assert_eq!(bar_counts(100.0, 10), (10, 0));
        assert_eq!(bar_counts(142.5, 10), (10, 0));
        assert_eq!(bar_counts(-12.0, 10), (0, 10));
        assert_eq!(bar_counts(f64::NAN, 10), (0, 10));
        assert_eq!(bar_counts(f64::NEG_INFINITY, 10), (0, 10));
        assert_eq!(bar_counts(f64::INFINITY, 10), (10, 0));
    }

    #[test]
    fn check_mode_is_compact_6_to_8_lines_under_88_cols_without_stale_ops() {
        let report = sample_report("check");
        let rich = format_doctor_report_with_mode(&report, RenderMode::Rich);
        let plain = format_doctor_report_with_mode(&report, RenderMode::Plain);

        assert!(rich.contains('\x1b') && !plain.contains('\x1b') && strip_ansi(&rich) == plain);
        assert!((6..=8).contains(&plain.lines().count()), "lines:\n{plain}");
        assert!(
            max_visible_width(&rich) <= CHECK_MAX_COLS,
            "width:\n{plain}"
        );
        assert!(!plain.contains("╭─") && !plain.contains("╰─"));
        assert!(!plain.contains("Op Health") && !plain.contains("gdn_recurrent_m1"));
        assert!(!plain.contains("should-not-render-on-ok"));
        assert!(
            plain.contains("✓ gpu")
                && plain.contains("Direct-xe")
                && plain.contains("ReBAR 16.0 GiB")
        );
        assert!(plain.contains("✓ cpu") && plain.contains("AVX-512 BF16"));
        assert!(plain.contains("✓ kernels") && plain.contains("embedded-aot [acm-g10, spir64]"));
        assert!(plain.contains("✓ service") && plain.contains("qwen4-35b-a3b"));
        assert!(
            plain.contains("▲ profile")
                && plain.contains("outdated (backend, AVX512-BF16) → run xedeek doctor --tune")
        );
    }

    #[test]
    fn check_mode_surfaces_inline_remediation_for_warn_and_fail_items() {
        let mut report = sample_report("check");
        report.env_checks[1] = env(
            "drm_driver",
            Warn,
            "renderD128: bound to legacy i915.ko (Intel Arc 0x56a0, acm-g10)",
            Some("switch to xe.ko by adding `i915.force_probe=!56a0 xe.force_probe=56a0`"),
        );
        report.daemon_running = false;
        let plain = format_doctor_report_with_mode(&report, RenderMode::Plain);
        assert!(max_visible_width(&plain) <= CHECK_MAX_COLS, "{plain}");
        assert!(
            plain.contains("▲ gpu")
                && plain.contains("→ xe.ko: i915.force_probe=!56a0 xe.force_probe=56a0")
        );
        assert!(plain.contains("▲ service") && plain.contains("stopped → run xedeek daemon start"));
    }

    #[test]
    fn check_mode_does_not_truncate_rebar_for_real_arc_names_or_unprobed_fallback() {
        let mut with_long_name = sample_report("check");
        with_long_name.profile.as_mut().unwrap().gpu.name =
            "Intel(R) Arc(TM) A770 Graphics (xe.ko)".into();
        let plain_long = format_doctor_report_with_mode(&with_long_name, RenderMode::Plain);
        assert!(
            max_visible_width(&plain_long) <= CHECK_MAX_COLS,
            "{plain_long}"
        );
        assert!(
            plain_long.contains("Intel Arc A770 · Direct-xe · PCIe 16GT/s x16 · ReBAR 16.0 GiB")
        );
        assert!(!plain_long.contains('…'), "{plain_long}");

        let mut unprobed = sample_report("check");
        unprobed.profile = None;
        unprobed.calibration = None;
        let plain_unprobed = format_doctor_report_with_mode(&unprobed, RenderMode::Plain);
        assert!(
            max_visible_width(&plain_unprobed) <= CHECK_MAX_COLS,
            "{plain_unprobed}"
        );
        assert!(
            plain_unprobed.contains("ReBAR 16.0 GiB"),
            "{plain_unprobed}"
        );
        assert!(!plain_unprobed.contains('…'), "{plain_unprobed}");
    }

    #[test]
    fn tune_mode_renders_live_bandwidth_and_op_table_within_96_cols() {
        let report = sample_report("tune");
        let rich = format_doctor_report_with_mode(&report, RenderMode::Rich);
        let plain = format_doctor_report_with_mode(&report, RenderMode::Plain);

        assert!(rich.contains('\x1b') && !plain.contains('\x1b') && strip_ansi(&rich) == plain);
        assert!(!plain.contains("╭─") && !plain.contains("╰─"));
        assert!(max_visible_width(&rich) <= TUNE_MAX_COLS, "width:\n{plain}");
        assert!(plain.contains("VRAM 420.0") && plain.contains("threads=8"));
        assert!(plain.contains("Op Health") && plain.contains("gdn_recurrent_m1"));
        assert!(plain.contains("moe_w4a16_g128_gate_up_swiglu [BF16]"));
        assert!(plain.contains("████████") && plain.contains("99.9%"));
        assert!(plain.contains("correctness gate FAILED (nan_count=16)"));
    }

    #[test]
    fn json_serialization_preserves_backward_compatible_schema() {
        let val = serde_json::to_value(sample_report("check")).expect("serialize DoctorReport");
        assert_eq!(val["mode"], "check");
        assert_eq!(val["daemon_running"], true);
        assert_eq!(val["kernels"]["origin"], "embedded-aot");
        assert!(val["env_checks"].is_array() && val["profile"]["op_health"].is_array());
        assert_eq!(val["calibration"]["safe_cap_mb"], 15744);
        assert_eq!(
            (
                val["summary"]["op_ok"].as_u64(),
                val["summary"]["op_optimize"].as_u64(),
                val["summary"]["op_fault"].as_u64()
            ),
            (Some(1), Some(1), Some(1))
        );
    }
}
