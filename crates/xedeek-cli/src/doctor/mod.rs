//! Hardware diagnostics, roofline baseline verification, VRAM calibration, and CPU/GPU dispatch
//! auto-tuning for `xedeek doctor [--tune] [--force]`.

#![forbid(unsafe_code)]

mod hw_checks;
mod report;

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use xedeek_core::{ModelRegistry, OpCorrectnessResult};
use xedeek_cpu::{read_cpu_model, run_cpu_doctor_probe, CpuDoctorReport, CpuIsa, CpuIsaFlags};
use xedeek_gpu::{
    aot_kernel_source_available, inspect_trailer, resolve_kernel_source,
    resolve_kernel_source_for_arch, resolve_pack_path_for_arch, run_gpu_doctor_probe_with_catalog,
    ActiveGpuBackend, FatBinaryTrailer, GpuArchSpec, GpuBackendSelection, GpuDoctorReport,
    KernelCatalog, KernelLoadOrigin, KernelSource, KernelUnit, L0Context, L0Runtime,
    PackPayloadKind, ZebinPack, EXPECTED_KERNEL_ABI_SHA256, EXPECTED_KERNEL_ABI_SHA256_HEX,
};
use xedeek_runtime::telemetry::{timestamp_iso8601_utc, DaemonStateKind};
use xedeek_server::{DaemonConfig, DaemonStatusResponse};
use xedeek_sys::{
    detect_cpu_topology, evaluate_op_health, BaselineHealth, CalibrationStore, CpuProfile,
    DispatchPolicy, EnvCheckStatus, EnvDiagnostic, GpuProfile, HardwareFingerprint,
    HardwareProfile, HardwareProfileStore, OpDiagnostic, OpHealthInput, OpHealthStatus, OpRegime,
    VramCalibrationRecord, XdgPaths,
};

use crate::calibrate::{calibrate_vram_limit, probe_sysfs_vram_and_driver};
use crate::cli::DoctorArgs;
use crate::client::DaemonControlClient;
use hw_checks::{
    collect_hardware_optimization_checks, gpu_backend_diag, parse_pcie_theoretical_bw_from_detail,
    predict_gpu_backend, probe_intel_drm_node_in, probe_primary_drm_identity_in, IntelDrmNode,
    PrimaryDrmIdentity,
};
pub use report::{format_doctor_report, DoctorReport, DoctorSummary, KernelPackDiagnostic};

/// Minimum healthy GPU D2D bandwidth as a percentage of theoretical peak (`30%`).
pub const MIN_HEALTHY_GPU_D2D_PEAK_PCT: f64 = 30.0;
/// Minimum healthy PCIe H2D/D2H bandwidth as a percentage of active link theoretical peak (`30%`).
pub const MIN_HEALTHY_PCIE_PEAK_PCT: f64 = 30.0;
/// Minimum healthy host DRAM read bandwidth as a percentage of single-channel DDR peak (`30%`).
pub const MIN_HEALTHY_HOST_RAM_PEAK_PCT: f64 = 30.0;
/// Conservative single-channel DDR4-3200 theoretical peak (`25.6 GB/s`) for relative DRAM checks.
pub const SINGLE_CHANNEL_DDR_PEAK_GB_S: f64 = 25.6;
/// Conservative PCIe Gen3 x8 theoretical unidirectional peak (`~7.88 GB/s`) when sysfs link speed is absent.
pub const FALLBACK_DISCRETE_PCIE_PEAK_GB_S: f64 = 8.0 * 8.0 * (128.0 / 130.0) / 8.0;

#[cfg(test)]
use xedeek_runtime::telemetry::format_utc_rfc3339;

const ZEBIN_FIX: &str = "download the self-contained `xedeek` release binary from https://github.com/fdkevin0/XeDeek/releases, build local packs via `./scripts/build_zebin_pack.sh`, or set `XEDEEK_KERNELS_DIR`";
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

fn env_ok(name: &str, detail: impl Into<String>) -> EnvDiagnostic {
    diag(name, EnvCheckStatus::Ok, detail, None)
}

fn configured_kv_cache_dir(cfg: &DaemonConfig) -> Option<PathBuf> {
    let sentinel = XdgPaths::resolve_with(
        |_| Some(OsString::from("/__xedeek_doctor_unset_kv__")),
        None,
    );
    let effective = cfg.effective_kv_cache_dir(&sentinel, "probe");
    (effective != sentinel.kv_cache_dir_for_model("probe"))
        .then(|| effective.parent().unwrap_or(&effective).to_path_buf())
}

fn replace_or_push_env_check(env_checks: &mut Vec<EnvDiagnostic>, check: EnvDiagnostic) {
    if let Some(slot) = env_checks.iter_mut().find(|c| c.name == check.name) {
        *slot = check;
    } else {
        env_checks.push(check);
    }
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

const fn slice_kind_label(kind: PackPayloadKind) -> &'static str {
    match kind {
        PackPayloadKind::AotZebin => "aot",
        PackPayloadKind::SpirvIl => "spirv-il",
    }
}

fn format_trailer_slices(trailer: &FatBinaryTrailer) -> Vec<String> {
    trailer
        .entries
        .iter()
        .map(|e| format!("{} ({})", e.device_arch, slice_kind_label(e.slice_kind)))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectedGpuArch<'a> {
    /// Offline check before probing live GPU hardware.
    Unprobed,
    /// Live GPU probed and mapped to a known AOT target architecture.
    Known(&'a str),
    /// Live GPU probed, but PCI device ID is unlisted (`expected_device_arch() == None`).
    Unknown,
}

impl<'a> DetectedGpuArch<'a> {
    const fn from_probed(arch: Option<&'a str>) -> Self {
        match arch {
            Some(a) => Self::Known(a),
            None => Self::Unknown,
        }
    }

    const fn as_aot_arch(self) -> Option<&'a str> {
        match self {
            Self::Known(a) => Some(a),
            Self::Unprobed | Self::Unknown => None,
        }
    }
}

fn infer_embedded_origin(
    trailer: &FatBinaryTrailer,
    detected_arch: DetectedGpuArch<'_>,
    live_origin: Option<KernelLoadOrigin>,
) -> KernelLoadOrigin {
    if let Some(origin) = live_origin {
        return origin;
    }
    let has_matching_aot = match detected_arch {
        DetectedGpuArch::Known(arch) => trailer
            .entries
            .iter()
            .any(|e| e.slice_kind == PackPayloadKind::AotZebin && e.device_arch == arch),
        DetectedGpuArch::Unprobed => trailer
            .entries
            .iter()
            .any(|e| e.slice_kind == PackPayloadKind::AotZebin),
        // Matches `read_embedded_kernel_pack(exe, None)`: unlisted PCI IDs never route to AOT.
        DetectedGpuArch::Unknown => false,
    };
    if has_matching_aot {
        KernelLoadOrigin::EmbeddedAot
    } else if trailer
        .entries
        .iter()
        .any(|e| e.slice_kind == PackPayloadKind::SpirvIl)
    {
        KernelLoadOrigin::EmbeddedSpirvJit
    } else {
        KernelLoadOrigin::EmbeddedAot
    }
}

fn check_trailer_diag(
    trailer: &FatBinaryTrailer,
    origin: KernelLoadOrigin,
) -> (EnvDiagnostic, bool, KernelPackDiagnostic) {
    use EnvCheckStatus::{Fail, Ok as OkS};
    let slices = format_trailer_slices(trailer);
    let trailer_abi = xedeek_core::hex_encode(&trailer.abi_sha256[..8]);
    let expected_abi = &EXPECTED_KERNEL_ABI_SHA256_HEX[..16];
    let info = KernelPackDiagnostic {
        origin: origin.as_str().to_owned(),
        abi_sha256: Some(trailer_abi.clone()),
        expected_abi_sha256: expected_abi.to_owned(),
        embedded_slices: slices.clone(),
    };
    if trailer.abi_sha256 != EXPECTED_KERNEL_ABI_SHA256 {
        let detail = format!(
            "origin={}, embedded XZFB ABI mismatch (binary={trailer_abi}, expected={expected_abi}; slices=[{}])",
            origin.as_str(),
            slices.join(", ")
        );
        return (
            diag("zebin_pack", Fail, detail, Some(ZEBIN_FIX)),
            false,
            info,
        );
    }
    let payload_bytes: u64 = trailer.entries.iter().map(|e| e.slice_len).sum();
    let payload_mib = payload_bytes as f64 / (1024.0 * 1024.0);
    let detail = format!(
        "origin={}, embedded XZFB [{}], abi_sha256={trailer_abi} ({payload_mib:.2} MiB)",
        origin.as_str(),
        slices.join(", ")
    );
    (diag("zebin_pack", OkS, detail, None), true, info)
}

fn empty_kernel_diag(origin: KernelLoadOrigin) -> KernelPackDiagnostic {
    KernelPackDiagnostic {
        origin: origin.as_str().to_owned(),
        abi_sha256: None,
        expected_abi_sha256: EXPECTED_KERNEL_ABI_SHA256_HEX[..16].to_owned(),
        embedded_slices: Vec::new(),
    }
}

fn check_pack_file_diag(
    path: &Path,
    origin: KernelLoadOrigin,
) -> (EnvDiagnostic, bool, KernelPackDiagnostic) {
    use EnvCheckStatus::{Fail, Ok as OkS};
    let expected_abi = &EXPECTED_KERNEL_ABI_SHA256_HEX[..16];
    let empty_info = empty_kernel_diag(origin);
    match inspect_trailer(path) {
        Ok(Some(trailer)) => return check_trailer_diag(&trailer, origin),
        Ok(None) => {}
        Err(e) => {
            let detail = format!(
                "origin={}, corrupt XZFB trailer in {}: {e}",
                origin.as_str(),
                path.display()
            );
            return (
                diag("zebin_pack", Fail, detail, Some(ZEBIN_FIX)),
                false,
                empty_info,
            );
        }
    }
    match ZebinPack::inspect_file(path) {
        Ok(hdr) => {
            let pack_abi = xedeek_core::hex_encode(&hdr.abi_sha256[..8]);
            let slice_desc = format!(
                "{} ({})",
                hdr.device_arch,
                slice_kind_label(hdr.payload_kind)
            );
            let mib = fs::metadata(path).map_or(0.0, |m| m.len() as f64 / (1024.0 * 1024.0));
            let info = KernelPackDiagnostic {
                abi_sha256: Some(pack_abi.clone()),
                ..empty_info
            };
            if hdr.abi_sha256 != EXPECTED_KERNEL_ABI_SHA256 {
                let detail = format!(
                    "origin={}, {} ({slice_desc}) ABI mismatch (pack={pack_abi}, expected={expected_abi})",
                    origin.as_str(),
                    path.display()
                );
                return (
                    diag("zebin_pack", Fail, detail, Some(ZEBIN_FIX)),
                    false,
                    info,
                );
            }
            let detail = format!(
                "origin={}, {} ({slice_desc}, abi_sha256={pack_abi}, {mib:.2} MiB)",
                origin.as_str(),
                path.display()
            );
            (diag("zebin_pack", OkS, detail, None), true, info)
        }
        Err(e) => {
            let detail = format!(
                "origin={}, invalid pack at {}: {e}",
                origin.as_str(),
                path.display()
            );
            (
                diag("zebin_pack", Fail, detail, Some(ZEBIN_FIX)),
                false,
                empty_info,
            )
        }
    }
}

fn check_path_source_diag(
    path: &Path,
    origin: KernelLoadOrigin,
    detected_arch: Option<&str>,
) -> (EnvDiagnostic, bool, KernelPackDiagnostic) {
    use EnvCheckStatus::{Fail, Ok as OkS};
    let expected_abi = &EXPECTED_KERNEL_ABI_SHA256_HEX[..16];
    if path.is_file() {
        return check_pack_file_diag(path, origin);
    }
    if path.is_dir() {
        if let Some(pack_file) = resolve_pack_path_for_arch(path, detected_arch) {
            return check_pack_file_diag(&pack_file, origin);
        }
        let detail = format!(
            "origin={}, kernel directory {} (expected abi_sha256={expected_abi})",
            origin.as_str(),
            path.display()
        );
        return (
            diag("zebin_pack", OkS, detail, None),
            true,
            empty_kernel_diag(origin),
        );
    }
    let detail = format!(
        "origin={}, missing at {} (expected abi_sha256={expected_abi})",
        origin.as_str(),
        path.display()
    );
    (
        diag("zebin_pack", Fail, detail, Some(ZEBIN_FIX)),
        false,
        empty_kernel_diag(origin),
    )
}

fn check_zebin_pack_with(
    source: &KernelSource,
    detected_arch: DetectedGpuArch<'_>,
    live_origin: Option<KernelLoadOrigin>,
) -> (EnvDiagnostic, bool, KernelPackDiagnostic) {
    use EnvCheckStatus::Fail;
    match source {
        KernelSource::EmbeddedSelf(exe) => match inspect_trailer(exe) {
            Ok(Some(trailer)) => {
                let origin = infer_embedded_origin(&trailer, detected_arch, live_origin);
                check_trailer_diag(&trailer, origin)
            }
            Ok(None) => (
                diag(
                    "zebin_pack",
                    Fail,
                    format!("embedded XZFB trailer missing in {}", exe.display()),
                    Some(ZEBIN_FIX),
                ),
                false,
                empty_kernel_diag(live_origin.unwrap_or(KernelLoadOrigin::EmbeddedAot)),
            ),
            Err(e) => (
                diag(
                    "zebin_pack",
                    Fail,
                    format!("corrupt embedded XZFB trailer in {}: {e}", exe.display()),
                    Some(ZEBIN_FIX),
                ),
                false,
                empty_kernel_diag(live_origin.unwrap_or(KernelLoadOrigin::EmbeddedAot)),
            ),
        },
        KernelSource::EnvOverride(path) => check_path_source_diag(
            path,
            live_origin.unwrap_or(KernelLoadOrigin::EnvOverride),
            detected_arch.as_aot_arch(),
        ),
        KernelSource::DevFallback(path) => check_path_source_diag(
            path,
            live_origin.unwrap_or(KernelLoadOrigin::DevFallback),
            detected_arch.as_aot_arch(),
        ),
    }
}

fn check_zebin_pack() -> (EnvDiagnostic, bool, KernelPackDiagnostic) {
    let source = resolve_kernel_source();
    check_zebin_pack_with(&source, DetectedGpuArch::Unprobed, None)
}

fn check_drm_render_nodes_in(dri_dir: &Path) -> EnvDiagnostic {
    use EnvCheckStatus::Fail;
    let Ok(entries) = fs::read_dir(dri_dir) else {
        return diag(
            "drm_render",
            Fail,
            format!("{} not accessible", dri_dir.display()),
            Some(DRM_FIX),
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
        return diag(
            "drm_render",
            Fail,
            format!("no renderD* devices found in {}", dri_dir.display()),
            Some(DRM_FIX),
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
        diag(
            "drm_render",
            Fail,
            format!("unreadable render node(s): {}", denied.join(", ")),
            Some("add your user to the `render` and `video` groups (`sudo usermod -aG render,video $USER`) and re-login"),
        )
    } else {
        env_ok("drm_render", format!("accessible: {}", ok.join(", ")))
    }
}

/// `xe_direct_ready`: the predicted backend never loads `libze_loader.so.1`, so a missing loader
/// is not a failure.
fn check_level_zero_loader_with(
    explicit_override: Option<&OsStr>,
    ld_library_path: Option<&OsStr>,
    standard_dirs: &[&Path],
    xe_direct_ready: bool,
) -> EnvDiagnostic {
    let found = if let Some(raw) = explicit_override.filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        if p.is_file() {
            Ok((p, " (via XEDEEK_ZE_LOADER_PATH)"))
        } else {
            Err(format!("XEDEEK_ZE_LOADER_PATH missing at {}", p.display()))
        }
    } else {
        ld_library_path
            .into_iter()
            .flat_map(std::env::split_paths)
            .map(|d| (d.join(DEFAULT_ZE_LOADER_SONAME), " (via LD_LIBRARY_PATH)"))
            .chain(
                standard_dirs
                    .iter()
                    .map(|d| (d.join(DEFAULT_ZE_LOADER_SONAME), "")),
            )
            .find(|(p, _)| p.is_file())
            .ok_or_else(|| {
                format!("{DEFAULT_ZE_LOADER_SONAME} not found in standard library paths")
            })
    };
    match found {
        Ok((p, suffix)) => env_ok("level_zero", format!("{}{suffix}", p.display())),
        Err(_) if xe_direct_ready => env_ok("level_zero", "not required: bypassed by xe_direct"),
        Err(detail) => diag("level_zero", EnvCheckStatus::Fail, detail, Some(L0_FIX)),
    }
}

fn check_store_file<T>(
    env_checks: &mut Vec<EnvDiagnostic>,
    name: &str,
    path: &Path,
    missing_detail: String,
    (missing_fix, invalid_fix): (&str, &str),
    load: impl FnOnce() -> Result<Option<(T, String)>, xedeek_core::CoreError>,
) -> Option<T> {
    let (d, val) = match load() {
        Ok(Some((v, detail))) => (
            env_ok(name, format!("{} ({detail})", path.display())),
            Some(v),
        ),
        Ok(None) => (
            diag(
                name,
                EnvCheckStatus::Warn,
                missing_detail,
                Some(missing_fix),
            ),
            None,
        ),
        Err(e) => (
            diag(
                name,
                EnvCheckStatus::Fail,
                format!("invalid {}: {e}", path.display()),
                Some(invalid_fix),
            ),
            None,
        ),
    };
    env_checks.push(d);
    val
}

fn check_config_files(
    xdg: &XdgPaths,
    env_checks: &mut Vec<EnvDiagnostic>,
) -> (
    Option<DaemonConfig>,
    Option<VramCalibrationRecord>,
    Option<HardwareProfile>,
) {
    let (cfg_p, reg_p, cal_p, prof_p) = (
        xdg.daemon_config_path(),
        xdg.models_registry_path(),
        xdg.calibration_path(),
        xdg.hardware_profile_path(),
    );
    let daemon_cfg = check_store_file(
        env_checks,
        "daemon_config",
        &cfg_p,
        format!("not found at {} (using defaults)", cfg_p.display()),
        (
            "run `xedeek daemon install` to initialize defaults",
            "fix JSON syntax/schema in daemon.json",
        ),
        || {
            cfg_p
                .exists()
                .then(|| {
                    let c = DaemonConfig::load(&cfg_p)?;
                    let detail = format!(
                        "bind {}, batch={}, moe_threads={}",
                        c.bind_addr(),
                        c.max_batch_size,
                        c.moe_cpu_threads
                    );
                    Ok((c, detail))
                })
                .transpose()
        },
    );
    check_store_file(
        env_checks,
        "models_registry",
        &reg_p,
        format!("not found at {}", reg_p.display()),
        (
            "run `xedeek daemon install` to initialize models.json",
            "fix JSON syntax/schema in models.json",
        ),
        || {
            reg_p
                .exists()
                .then(|| {
                    let r = ModelRegistry::load(&reg_p)?;
                    Ok(((), format!("{} model(s)", r.len())))
                })
                .transpose()
        },
    );
    let cal = check_store_file(
        env_checks,
        "calibration",
        &cal_p,
        format!("not calibrated ({})", cal_p.display()),
        (
            "run `xedeek doctor --tune` while GPU is idle",
            "re-run `xedeek doctor --tune` to regenerate calibration.json",
        ),
        || {
            Ok(CalibrationStore::load_or_empty(&cal_p)?
                .iter()
                .find(|r| r.is_valid())
                .cloned()
                .map(|r| {
                    let d = format!("safe_cap={} MiB, device={}", r.safe_cap_mb, r.device);
                    (r, d)
                }))
        },
    );
    let prof = check_store_file(
        env_checks,
        "hardware_profile",
        &prof_p,
        format!("no cached profile at {}", prof_p.display()),
        (
            "run `xedeek doctor --tune` while GPU is idle to auto-tune",
            "re-run `xedeek doctor --tune` to regenerate profile",
        ),
        || {
            let s = HardwareProfileStore::load_or_empty(&prof_p)?;
            Ok(s.iter()
                .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
                .cloned()
                .map(|p| {
                    let d = format!("{} profile(s), updated {}", s.len(), p.updated_at_utc);
                    (p, d)
                }))
        },
    );
    (daemon_cfg, cal, prof)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LiveProfileContext {
    gpu_vendor_id: Option<u32>,
    gpu_device_id: Option<u32>,
    gpu_driver: Option<String>,
    gpu_backend: Option<String>,
    cpu_model: String,
    cpuset_cores: usize,
    cpu_isa_flags: String,
}

fn format_live_driver(driver: &str, osrelease: Option<&str>) -> String {
    match osrelease.map(str::trim).filter(|s| !s.is_empty()) {
        Some(rel) => format!("l0-{driver}-{rel}"),
        None => format!("l0-{driver}"),
    }
}

fn collect_live_profile_context(
    drm_id: Option<&PrimaryDrmIdentity>,
    osrelease_path: &Path,
    gpu_backend: Option<String>,
) -> (LiveProfileContext, EnvDiagnostic) {
    let topo = detect_cpu_topology();
    let cpu_model = read_cpu_model();
    let isa_flags = CpuIsaFlags::detect();
    let active_isa = CpuIsa::resolve_from_env();
    let cpuset_cores = topo.cpu_order.len().max(1);
    let osrelease = fs::read_to_string(osrelease_path).ok();
    let gpu_driver = drm_id
        .and_then(|d| d.driver.as_deref())
        .map(|drv| format_live_driver(drv, osrelease.as_deref()));

    let ctx = LiveProfileContext {
        gpu_vendor_id: drm_id.map(|d| d.vendor_id),
        gpu_device_id: drm_id.map(|d| d.device_id),
        gpu_driver,
        gpu_backend,
        cpu_model: cpu_model.clone(),
        cpuset_cores,
        cpu_isa_flags: isa_flags.summary(),
    };
    let cpu_diag = env_ok(
        "cpu",
        format!(
            "{cpu_model} ({}P/{}L, {})",
            topo.physical_cores,
            cpuset_cores,
            active_isa.name()
        ),
    );
    (ctx, cpu_diag)
}

fn profile_outdated_reasons(
    profile: &HardwareProfile,
    live: &LiveProfileContext,
) -> Vec<&'static str> {
    let mut reasons = Vec::new();
    if let (Some(v), Some(d)) = (live.gpu_vendor_id, live.gpu_device_id) {
        if profile.fingerprint.gpu_vendor_id != v || profile.fingerprint.gpu_device_id != d {
            reasons.push("gpu");
        }
    }
    if let Some(ref drv) = live.gpu_driver {
        if profile.fingerprint.gpu_driver != *drv {
            reasons.push("driver");
        }
    }
    if let Some(ref backend) = live.gpu_backend {
        let cached_backend = profile
            .env_checks
            .iter()
            .find(|c| c.name == "gpu_backend")
            .map(|c| c.detail.as_str());
        if cached_backend != Some(backend.as_str()) {
            reasons.push("backend");
        }
    }
    if profile.fingerprint.cpu_model != live.cpu_model
        || profile.fingerprint.cpuset_cores != live.cpuset_cores
    {
        reasons.push("cpu");
    }
    if profile.cpu.isa_flags != live.cpu_isa_flags {
        if live.cpu_isa_flags.contains("avx512bf16")
            && !profile.cpu.isa_flags.contains("avx512bf16")
        {
            reasons.push("AVX512-BF16");
        } else {
            reasons.push("cpu_isa");
        }
    }
    reasons
}

fn mark_outdated_profile_check(
    env_checks: &mut Vec<EnvDiagnostic>,
    profile: Option<&HardwareProfile>,
    live: &LiveProfileContext,
) {
    let Some(prof) = profile else {
        return;
    };
    let reasons = profile_outdated_reasons(prof, live);
    if reasons.is_empty() {
        return;
    }
    replace_or_push_env_check(
        env_checks,
        diag(
            "hardware_profile",
            EnvCheckStatus::Warn,
            format!(
                "outdated ({}) — updated {}",
                reasons.join(", "),
                prof.updated_at_utc
            ),
            Some("run `xedeek doctor --tune`"),
        ),
    );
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
            env_ok(
                "daemon_status",
                format!(
                    "running (state={}, model={}, http://{}:{})",
                    st.lifecycle.state, active, st.host, st.port
                ),
            )
        }
        None => diag(
            "daemon_status",
            EnvCheckStatus::Warn,
            format!("daemon not reachable at {}", socket_path.display()),
            Some("start with `xedeek daemon start` if background serving is desired"),
        ),
    }
}

fn append_bandwidth_checks(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    zebin_pack_ok: bool,
    env_checks: &mut Vec<EnvDiagnostic>,
) -> (BaselineHealth, BaselineHealth) {
    let gpu_spec = GpuArchSpec::from_pci_id(gpu.vendor_id, gpu.device_id);
    let ram_peak_ref = SINGLE_CHANNEL_DDR_PEAK_GB_S;
    let d2d_peak_ref = match gpu_spec {
        Some(spec) => spec.theoretical_bw_gb_s,
        // Integrated / unlisted GPUs share host DRAM, so grade D2D relative to host RAM peak.
        None if cpu.host_ram_peak_gb_s > 0.0 => cpu.host_ram_peak_gb_s,
        None => ram_peak_ref,
    };
    let pcie_peak_ref = env_checks
        .iter()
        .find(|c| c.name == "pcie_link")
        .and_then(|c| parse_pcie_theoretical_bw_from_detail(&c.detail))
        .unwrap_or_else(|| {
            if gpu_spec.is_some_and(|s| s.is_discrete) {
                FALLBACK_DISCRETE_PCIE_PEAK_GB_S
            } else {
                d2d_peak_ref
            }
        });
    let pct_of = |val: f64, peak: f64| {
        if peak > 0.0 {
            (val / peak) * 100.0
        } else {
            0.0
        }
    };
    let d2d_pct = pct_of(gpu.d2d_copy_gb_s, d2d_peak_ref);
    let h2d_pct = pct_of(gpu.pcie_h2d_gb_s, pcie_peak_ref);
    let d2h_pct = pct_of(gpu.pcie_d2h_gb_s, pcie_peak_ref);
    let ram_pct = pct_of(cpu.host_ram_peak_gb_s, ram_peak_ref);

    let d2d_ok = d2d_pct >= MIN_HEALTHY_GPU_D2D_PEAK_PCT;
    let pcie_ok = h2d_pct >= MIN_HEALTHY_PCIE_PEAK_PCT && d2h_pct >= MIN_HEALTHY_PCIE_PEAK_PCT;
    let ram_ok = ram_pct >= MIN_HEALTHY_HOST_RAM_PEAK_PCT;
    for (name, ok, detail, fix) in [
        (
            "gpu_d2d_bw",
            d2d_ok,
            format!(
                "{:.1} GB/s ({:.0}% of {:.0} GB/s peak, min healthy {:.0}%)",
                gpu.d2d_copy_gb_s, d2d_pct, d2d_peak_ref, MIN_HEALTHY_GPU_D2D_PEAK_PCT
            ),
            "check GPU power/thermal state, Resizable BAR, and competing VRAM workloads",
        ),
        (
            "gpu_pcie_bw",
            pcie_ok,
            format!(
                "H2D {:.1} GB/s ({:.0}%), D2H {:.1} GB/s ({:.0}%) of {:.1} GB/s peak (min healthy {:.0}%)",
                gpu.pcie_h2d_gb_s,
                h2d_pct,
                gpu.pcie_d2h_gb_s,
                d2h_pct,
                pcie_peak_ref,
                MIN_HEALTHY_PCIE_PEAK_PCT
            ),
            "check PCIe link speed/width (`lspci -vv`) and IOMMU/passthrough settings",
        ),
        (
            "cpu_host_ram_bw",
            ram_ok,
            format!(
                "peak {:.1} GB/s ({:.0}% of {:.1} GB/s 1ch DDR ref), optimal {:.1} GB/s @ {}T (min healthy {:.0}%)",
                cpu.host_ram_peak_gb_s,
                ram_pct,
                ram_peak_ref,
                cpu.host_ram_optimal_gb_s,
                cpu.optimal_moe_cpu_threads,
                MIN_HEALTHY_HOST_RAM_PEAK_PCT
            ),
            "check dual-channel RAM population, XMP/EXPO profile, and LXC cpuset",
        ),
    ] {
        let st = if ok {
            EnvCheckStatus::Ok
        } else {
            EnvCheckStatus::Fail
        };
        env_checks.push(diag(name, st, detail, (!ok).then_some(fix)));
    }
    let bh = |ok| {
        if ok {
            BaselineHealth::Healthy
        } else {
            BaselineHealth::Degraded
        }
    };
    // PCIe transfer bottlenecks are reported via `gpu_pcie_bw` and must not fault pure-VRAM GPU ops.
    (bh(d2d_ok && zebin_pack_ok), bh(ram_ok))
}

fn evaluate_hardware_op_health(
    cpu: &CpuDoctorReport,
    gpu: &GpuDoctorReport,
    gpu_base: BaselineHealth,
    cpu_base: BaselineHealth,
) -> Vec<OpDiagnostic> {
    let cpu_bw = if cpu.host_ram_optimal_gb_s > 0.0 {
        cpu.host_ram_optimal_gb_s
    } else {
        cpu.host_ram_peak_gb_s
    };
    let gpu_base_in = OpHealthInput {
        name: "",
        device: "gpu",
        regime: OpRegime::MemoryBandwidth,
        bytes: 0,
        flops: 0,
        measured_us: 0.0,
        empty_launch_us: gpu.empty_launch_us,
        measured_bw_gb_s: gpu.d2d_copy_gb_s,
        peak_tflops: 0.0,
        baseline_health: gpu_base,
    };
    let cpu_base_in = OpHealthInput {
        device: "cpu",
        empty_launch_us: cpu.empty_launch_us,
        measured_bw_gb_s: cpu_bw,
        baseline_health: cpu_base,
        ..gpu_base_in
    };
    let gpu_iter = gpu.ops.iter().map(|o| {
        let inp = OpHealthInput {
            name: &o.name,
            regime: o.regime,
            bytes: o.bytes_per_launch,
            measured_us: o.median_us,
            ..gpu_base_in
        };
        eval_op_with_correctness(&inp, o.correctness.as_ref())
    });
    let cpu_iter = cpu
        .op_results
        .iter()
        .filter(|s| s.isa == cpu.selected_isa_for(s.fmt))
        .map(|s| {
            let name = format!("{} [{}]", s.op, s.isa.name());
            let inp = OpHealthInput {
                name: &name,
                bytes: s.bytes_per_op,
                measured_us: s.median_us,
                ..cpu_base_in
            };
            eval_op_with_correctness(&inp, s.correctness.as_ref())
        });
    gpu_iter.chain(cpu_iter).collect()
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

struct HardwareTuneOutput {
    cpu: CpuDoctorReport,
    gpu: GpuDoctorReport,
    driver: String,
    calibration: VramCalibrationRecord,
    kernel_source: KernelSource,
    detected_arch: Option<&'static str>,
    load_origin: Option<KernelLoadOrigin>,
    backend: ActiveGpuBackend,
}

fn run_hardware_tune_probes(cal_path: &Path) -> Result<HardwareTuneOutput> {
    let cpu = run_cpu_doctor_probe(None);
    let (gpu, driver, kernel_source, detected_arch, load_origin, backend) = {
        let ctx = L0Context::new()
            .context("failed to initialize Level Zero context for GPU doctor probe")?;
        let backend = ctx.active_backend();
        let detected_arch = ctx.device_info().expected_device_arch();
        let max_alloc = ctx.device_info().max_mem_alloc_size;
        let mut rt = L0Runtime::new(ctx.clone());
        let kernel_source = resolve_kernel_source_for_arch(detected_arch);
        let cat = KernelCatalog::load_from_source(&ctx, &kernel_source, &KernelUnit::ALL)
            .context("failed to load GPU kernel catalog for doctor probe")?;
        let load_origin = cat.load_origin();
        let gpu = run_gpu_doctor_probe_with_catalog(&ctx, &mut rt, &cat)
            .context("GPU doctor probe failed")?;
        let (_, driver) = probe_sysfs_vram_and_driver(
            Path::new("/sys/class/drm"),
            Path::new("/proc/sys/kernel/osrelease"),
            gpu.vendor_id,
            gpu.device_id,
            max_alloc,
        );
        (
            gpu,
            driver,
            kernel_source,
            detected_arch,
            load_origin,
            backend,
        )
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
    Ok(HardwareTuneOutput {
        cpu,
        gpu,
        driver,
        calibration: rec,
        kernel_source,
        detected_arch,
        load_origin,
        backend,
    })
}

async fn tune_and_persist_profile(
    xdg: &XdgPaths,
    mut env_checks: Vec<EnvDiagnostic>,
) -> Result<(HardwareProfile, VramCalibrationRecord, KernelPackDiagnostic)> {
    let (profile_path, cal_path) = (xdg.hardware_profile_path(), xdg.calibration_path());
    let cal_path_bg = cal_path.clone();
    let tune = tokio::task::spawn_blocking(move || run_hardware_tune_probes(&cal_path_bg))
        .await
        .context("hardware doctor probe task panicked")??;
    let ts = timestamp_iso8601_utc();
    let (zebin_check, zebin_ok, kernels_diag) = check_zebin_pack_with(
        &tune.kernel_source,
        DetectedGpuArch::from_probed(tune.detected_arch),
        tune.load_origin,
    );
    replace_or_push_env_check(&mut env_checks, zebin_check);
    // XeDirect never loads the loader; keep the offline `level_zero` verdict.
    if tune.backend == ActiveGpuBackend::LevelZero {
        replace_or_push_env_check(
            &mut env_checks,
            env_ok(
                "level_zero",
                format!("libze_loader.so.1 ready ({})", tune.gpu.device_name),
            ),
        );
    }
    replace_or_push_env_check(
        &mut env_checks,
        env_ok(
            "calibration",
            format!(
                "{} (safe_cap={} MiB, peak_no_evict={} MiB, device={})",
                cal_path.display(),
                tune.calibration.safe_cap_mb,
                tune.calibration.peak_no_evict_mb,
                tune.calibration.device
            ),
        ),
    );
    replace_or_push_env_check(
        &mut env_checks,
        env_ok(
            "hardware_profile",
            format!("saved to {} ({ts})", profile_path.display()),
        ),
    );
    let profile =
        build_hardware_profile(&tune.cpu, &tune.gpu, tune.driver, zebin_ok, env_checks, ts);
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
    Ok((profile, tune.calibration, kernels_diag))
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
                bail!("cannot run `xedeek doctor --tune` while daemon has model '{active}' in state `{}` on GPU; run `xedeek unload` first, or pass --force", st.lifecycle.state);
            }
        }
    }

    let (zebin_check, _zebin_ok, kernels_diag) = check_zebin_pack();
    let drm_dir = Path::new("/sys/class/drm");
    let drm_node = probe_intel_drm_node_in(drm_dir);
    let drm_id = probe_primary_drm_identity_in(drm_dir);
    let aot_available = matches!(drm_node, IntelDrmNode::Xe(Some(arch))
        if aot_kernel_source_available(&resolve_kernel_source_for_arch(Some(arch)), arch));
    let backend = GpuBackendSelection::from_env()
        .map(|selection| predict_gpu_backend(selection, drm_node, aot_available));
    let predicted_backend_label = backend.as_ref().ok().map(ToString::to_string);
    let std_dirs: Vec<&Path> = STANDARD_ZE_LOADER_DIRS.iter().map(Path::new).collect();
    let l0_check = check_level_zero_loader_with(
        std::env::var_os("XEDEEK_ZE_LOADER_PATH").as_deref(),
        std::env::var_os("LD_LIBRARY_PATH").as_deref(),
        &std_dirs,
        backend.as_ref().is_ok_and(|p| p.skips_level_zero_loader()),
    );
    let (live_ctx, cpu_check) = collect_live_profile_context(
        drm_id.as_ref(),
        Path::new("/proc/sys/kernel/osrelease"),
        predicted_backend_label,
    );
    let mut base_checks = vec![
        zebin_check,
        l0_check,
        check_drm_render_nodes_in(Path::new("/dev/dri")),
        gpu_backend_diag(backend),
        cpu_check,
    ];
    let (daemon_cfg, cached_cal, cached_profile) = check_config_files(xdg, &mut base_checks);
    if !args.tune {
        mark_outdated_profile_check(&mut base_checks, cached_profile.as_ref(), &live_ctx);
    }
    base_checks.push(check_daemon_status(&socket_path, daemon_status.as_ref()));
    let kv_cache_dir = daemon_cfg.as_ref().and_then(configured_kv_cache_dir);
    base_checks.extend(collect_hardware_optimization_checks(
        drm_dir,
        kv_cache_dir.as_deref(),
        Path::new("/proc/mounts"),
        Path::new("/sys/block"),
    ));
    let (mode, env_checks, profile, calibration, kernels) = if args.tune {
        let (profile, cal, live_kernels) = tune_and_persist_profile(xdg, base_checks).await?;
        let env_checks = profile.env_checks.clone();
        ("tune", env_checks, Some(profile), Some(cal), live_kernels)
    } else {
        (
            "check",
            base_checks,
            cached_profile,
            cached_cal,
            kernels_diag,
        )
    };
    let summary = DoctorSummary::from_diagnostics(
        &env_checks,
        profile.as_ref().map_or(&[][..], |p| p.op_health.as_slice()),
    );
    Ok(DoctorReport {
        mode: mode.into(),
        hardware_profile_path: xdg.hardware_profile_path().display().to_string(),
        daemon_running,
        daemon_state,
        daemon_active_model,
        kernels: Some(kernels),
        env_checks,
        profile,
        calibration,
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
    fn correctness_failure_forces_op_health_fault_with_diagnostic_note() {
        use xedeek_cpu::{CpuHostInfo, CpuIsa, CpuIsaFlags, CpuOpBenchSample, MoeWeightFormat};
        use xedeek_gpu::GpuOpProbeSample;
        use xedeek_sys::CpuIsaChoice;

        let cpu = CpuDoctorReport {
            host: CpuHostInfo {
                model: "Test CPU".into(),
                isa_flags: CpuIsaFlags::default(),
                active_isa: CpuIsa::Avx512,
                visible_logical_cores: 16,
                physical_cores: 8,
                l3_domains: 1,
                l3_size: "32M".into(),
                spin_pool_threads: 8,
            },
            host_ram_peak_gb_s: 60.0,
            host_ram_optimal_gb_s: 58.0,
            optimal_moe_cpu_threads: 8,
            recommended_w4a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            recommended_w3a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            empty_launch_us: 2.0,
            thread_scaling: vec![],
            ple_result: None,
            op_results: vec![CpuOpBenchSample {
                op: "moe_w4a16_g128_gate_up_swiglu_H2048_I512".into(),
                fmt: MoeWeightFormat::W4A16G128,
                isa: CpuIsa::Avx512,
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
            check_level_zero_loader_with(None, None, &[lib_dir.as_path()], false).status,
            EnvCheckStatus::Ok
        );
        assert!(
            check_level_zero_loader_with(Some(fake_loader.as_os_str()), None, &[], false)
                .detail
                .contains("XEDEEK_ZE_LOADER_PATH")
        );
        assert!(check_level_zero_loader_with(
            Some(tmp.path().join("missing.so").as_os_str()),
            None,
            &[lib_dir.as_path()],
            false
        )
        .remediation
        .as_deref()
        .unwrap_or("")
        .contains("libze_loader.so.1"));
        assert!(check_level_zero_loader_with(None, None, &[], false)
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("intel-level-zero-gpu"));
    }

    #[test]
    fn missing_level_zero_loader_is_ok_only_when_xe_direct_is_predicted() {
        use GpuBackendSelection::{Auto, LevelZero, XeDirect};
        let missing_loader = |selection, node, aot_available| {
            let backend = predict_gpu_backend(selection, node, aot_available);
            check_level_zero_loader_with(None, None, &[], backend.skips_level_zero_loader())
        };
        let acm = IntelDrmNode::Xe(Some("acm-g10"));

        let bypassed = missing_loader(XeDirect, acm, true);
        assert_eq!(bypassed.status, EnvCheckStatus::Ok);
        assert_eq!(bypassed.detail, "not required: bypassed by xe_direct");
        assert_eq!(bypassed.remediation, None);

        assert_eq!(missing_loader(Auto, acm, true).status, EnvCheckStatus::Ok);

        let i915 = missing_loader(Auto, IntelDrmNode::I915, true);
        assert_eq!(i915.status, EnvCheckStatus::Fail);
        assert_eq!(i915.remediation.as_deref(), Some(L0_FIX));
        let unsupported = missing_loader(Auto, IntelDrmNode::Xe(Some("acm-g11")), true);
        assert_eq!(unsupported.status, EnvCheckStatus::Fail);
        assert_eq!(
            missing_loader(Auto, acm, false).status,
            EnvCheckStatus::Fail
        );
        assert_eq!(
            missing_loader(LevelZero, acm, true).status,
            EnvCheckStatus::Fail
        );
        assert_eq!(
            missing_loader(Auto, IntelDrmNode::Xe(Some("bmg-g21")), true).status,
            EnvCheckStatus::Ok
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_override = tmp.path().join("missing.so");
        let bypassed_override =
            check_level_zero_loader_with(Some(missing_override.as_os_str()), None, &[], true);
        assert_eq!(bypassed_override.status, EnvCheckStatus::Ok);
        assert_eq!(bypassed_override.remediation, None);
    }

    fn write_test_fat_binary(dir: &Path) -> (PathBuf, PathBuf) {
        use xedeek_gpu::{
            embed_packs, PackCompression, SpirvBlob, SpirvBundle, SpirvPack, SpirvPackEntry,
            ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZebinBlob, ZebinBundle, ZebinPackEntry,
            SPIRV_MAGIC,
        };

        let aot_path = dir.join("xedeek_acm_g10.zebin_pack");
        let spv_path = dir.join("xedeek_spir64.zebin_pack");
        let elf_path = dir.join("xedeek");

        let aot = ZebinPack::new(
            "acm-g10",
            vec![ZebinPackEntry {
                unit: KernelUnit::NormsRope,
                bundle: ZebinBundle {
                    blobs: vec![ZebinBlob {
                        bytes: b"\x7fELF\x02\x01\x01\x00aot".to_vec(),
                        ze_info: ZeInfo {
                            version: "1.74".into(),
                            kernels: vec![ZeKernelInfo {
                                name: "test_norm".into(),
                                execution_env: ZeExecutionEnv {
                                    barrier_count: 0,
                                    grf_count: 128,
                                    simd_size: 1,
                                    slm_size: 0,
                                    ..ZeExecutionEnv::default()
                                },
                                payload_arguments: Vec::new(),
                                ..ZeKernelInfo::default()
                            }],
                        },
                    }],
                },
            }],
        )
        .expect("build aot pack");
        aot.write_to_file_with_compression(&aot_path, PackCompression::None)
            .expect("write aot");

        let spv_bytes: Vec<u8> = [SPIRV_MAGIC, 0x0001_0500, 0, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let spv = SpirvPack::new(vec![SpirvPackEntry {
            unit: KernelUnit::NormsRope,
            bundle: SpirvBundle {
                blobs: vec![SpirvBlob {
                    bytes: spv_bytes,
                    is_esimd: false,
                }],
            },
        }])
        .expect("build spirv pack");
        spv.write_to_file_with_compression(&spv_path, PackCompression::None)
            .expect("write spirv");

        fs::write(&elf_path, b"\x7fELF\x02\x01\x01\x00stub-binary").expect("write stub elf");
        embed_packs(&elf_path, &elf_path, &[aot_path.clone(), spv_path], false)
            .expect("embed packs");
        (elf_path, aot_path)
    }

    #[test]
    fn check_zebin_pack_reports_embedded_xzfb_slices_origin_abi_and_remediation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (elf_path, aot_path) = write_test_fat_binary(tmp.path());
        let short_abi = &EXPECTED_KERNEL_ABI_SHA256_HEX[..16];
        let src = KernelSource::EmbeddedSelf(elf_path.clone());

        let (diag_aot, ok_aot, info_aot) =
            check_zebin_pack_with(&src, DetectedGpuArch::Known("acm-g10"), None);
        assert!(ok_aot && diag_aot.status == EnvCheckStatus::Ok);
        assert_eq!(info_aot.origin, "embedded-aot");
        assert_eq!(info_aot.abi_sha256.as_deref(), Some(short_abi));
        assert_eq!(
            info_aot.embedded_slices,
            vec!["acm-g10 (aot)".to_owned(), "spir64 (spirv-il)".to_owned()]
        );
        assert!(diag_aot.detail.contains("embedded-aot"));
        assert!(diag_aot.detail.contains("acm-g10 (aot), spir64 (spirv-il)"));
        assert!(diag_aot.detail.contains(short_abi));

        let (_, ok_jit, info_jit) =
            check_zebin_pack_with(&src, DetectedGpuArch::Known("xe3-future"), None);
        assert!(ok_jit && info_jit.origin == "embedded-spirv-jit");

        let (_, ok_cache, info_cache) = check_zebin_pack_with(
            &src,
            DetectedGpuArch::Known("xe3-future"),
            Some(KernelLoadOrigin::EmbeddedSpirvCache),
        );
        assert!(ok_cache && info_cache.origin == "embedded-spirv-cache");

        let (diag_env, ok_env, info_env) = check_zebin_pack_with(
            &KernelSource::EnvOverride(aot_path),
            DetectedGpuArch::Unprobed,
            None,
        );
        assert!(ok_env && diag_env.status == EnvCheckStatus::Ok);
        assert_eq!(info_env.origin, "env-override");
        assert_eq!(info_env.abi_sha256.as_deref(), Some(short_abi));

        let mut drifted = fs::read(&elf_path).expect("read fat binary");
        let abi_byte_idx = drifted.len() - xedeek_gpu::FAT_BINARY_FOOTER_LEN + 24;
        drifted[abi_byte_idx] ^= 0xff;
        let drifted_path = tmp.path().join("xedeek-drifted");
        fs::write(&drifted_path, drifted).expect("write drifted");
        let (diag_bad, ok_bad, _) = check_zebin_pack_with(
            &KernelSource::EmbeddedSelf(drifted_path),
            DetectedGpuArch::Unprobed,
            None,
        );
        assert!(!ok_bad && diag_bad.status == EnvCheckStatus::Fail);
        assert!(diag_bad.detail.contains("ABI mismatch"));
        let fix = diag_bad.remediation.as_deref().unwrap_or("");
        assert!(fix.contains("releases") && !fix.contains(".local/share/xedeek/kernels"));

        let (diag_miss, ok_miss, info_miss) = check_zebin_pack_with(
            &KernelSource::DevFallback(tmp.path().join("missing.zebin_pack")),
            DetectedGpuArch::Unprobed,
            None,
        );
        assert!(!ok_miss && diag_miss.status == EnvCheckStatus::Fail);
        assert_eq!(info_miss.origin, "dev-fallback");
        assert!(info_miss.abi_sha256.is_none());
        assert!(!diag_miss
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains(".local/share/xedeek/kernels"));
    }

    #[test]
    fn infer_embedded_origin_distinguishes_unprobed_from_probed_unknown_gpu() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (elf_path, _) = write_test_fat_binary(tmp.path());
        let src = KernelSource::EmbeddedSelf(elf_path);

        let (_, ok_unprobed, info_unprobed) =
            check_zebin_pack_with(&src, DetectedGpuArch::Unprobed, None);
        assert!(ok_unprobed && info_unprobed.origin == "embedded-aot");

        let (diag_unknown, ok_unknown, info_unknown) =
            check_zebin_pack_with(&src, DetectedGpuArch::from_probed(None), None);
        assert!(ok_unknown && diag_unknown.status == EnvCheckStatus::Ok);
        assert_eq!(info_unknown.origin, "embedded-spirv-jit");
        assert!(diag_unknown.detail.contains("origin=embedded-spirv-jit"));

        let (_, ok_cached, info_cached) = check_zebin_pack_with(
            &src,
            DetectedGpuArch::Unknown,
            Some(KernelLoadOrigin::EmbeddedSpirvCache),
        );
        assert!(ok_cached && info_cached.origin == "embedded-spirv-cache");
    }

    #[test]
    fn op_health_grades_only_selected_cpu_isa_per_weight_format() {
        use xedeek_cpu::{CpuHostInfo, CpuIsa, CpuIsaFlags, CpuOpBenchSample, MoeWeightFormat};
        use xedeek_sys::CpuIsaChoice;

        let mk_cpu_op = |op: &str, fmt, isa, median_us| CpuOpBenchSample {
            op: op.into(),
            fmt,
            isa,
            threads: 8,
            num_slots: 64,
            pool_mib: 256.0,
            median_us,
            min_us: median_us * 0.95,
            p90_us: median_us * 1.05,
            bytes_per_op: 1_048_576,
            achieved_gb_s: 1_048_576.0 / (median_us * 1_000.0),
            pct_of_host_ram_ceiling: 80.0,
            correctness: None,
        };
        let cpu = CpuDoctorReport {
            host: CpuHostInfo {
                model: "AMD Ryzen 9 7950X".into(),
                isa_flags: CpuIsaFlags {
                    avx512f: true,
                    avx512bw: true,
                    avx512vl: true,
                    avx512vnni: true,
                    avx512bf16: true,
                    avx512vbmi: true,
                    avx2: true,
                    fma: true,
                    f16c: true,
                },
                active_isa: CpuIsa::Avx512Bf16,
                visible_logical_cores: 16,
                physical_cores: 8,
                l3_domains: 1,
                l3_size: "32M".into(),
                spin_pool_threads: 8,
            },
            host_ram_peak_gb_s: 60.0,
            host_ram_optimal_gb_s: 58.0,
            optimal_moe_cpu_threads: 8,
            recommended_w4a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            recommended_w3a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx2),
            empty_launch_us: 2.0,
            thread_scaling: vec![],
            ple_result: None,
            op_results: vec![
                // W4A16: Avx512Bf16 is selected (fast -> Ok); Avx512 & Avx2 are discarded (slow).
                mk_cpu_op(
                    "w4_gu",
                    MoeWeightFormat::W4A16G128,
                    CpuIsa::Avx512Bf16,
                    20.5,
                ),
                mk_cpu_op("w4_gu", MoeWeightFormat::W4A16G128, CpuIsa::Avx512, 80.0),
                mk_cpu_op("w4_gu", MoeWeightFormat::W4A16G128, CpuIsa::Avx2, 95.0),
                // W3A16: Avx2 is selected (fast -> Ok); Avx512Bf16 is discarded (slow).
                mk_cpu_op("w3_gu", MoeWeightFormat::W3A16G64, CpuIsa::Avx512Bf16, 90.0),
                mk_cpu_op("w3_gu", MoeWeightFormat::W3A16G64, CpuIsa::Avx2, 21.0),
            ],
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
            ops: vec![],
        };

        let prof = build_hardware_profile(
            &cpu,
            &gpu,
            "l0-xe-7.0.0".into(),
            true,
            vec![],
            "2026-12-28T00:00:00Z".into(),
        );
        let summary = DoctorSummary::from_diagnostics(&prof.env_checks, &prof.op_health);
        assert_eq!(prof.op_health.len(), 2);
        assert_eq!(prof.op_health[0].name, "w4_gu [AVX-512 BF16]");
        assert_eq!(prof.op_health[0].status, OpHealthStatus::Ok);
        assert_eq!(prof.op_health[1].name, "w3_gu [AVX2]");
        assert_eq!(prof.op_health[1].status, OpHealthStatus::Ok);
        assert_eq!(
            (summary.op_ok, summary.op_optimize, summary.op_fault),
            (2, 0, 0)
        );
    }

    #[test]
    fn profile_outdated_reasons_detects_driver_backend_and_avx512_bf16_drift() {
        let live = LiveProfileContext {
            gpu_vendor_id: Some(0x8086),
            gpu_device_id: Some(0x56a0),
            gpu_driver: Some("l0-xe-7.0.0".into()),
            gpu_backend: Some("Direct-xe (0 UMD)".into()),
            cpu_model: "AMD Ryzen 9 7950X".into(),
            cpuset_cores: 16,
            cpu_isa_flags: "avx512f,avx512bw,avx512vl,avx512bf16,avx2,fma,f16c".into(),
        };
        let fresh = HardwareProfile {
            fingerprint: HardwareFingerprint {
                gpu_vendor_id: 0x8086,
                gpu_device_id: 0x56a0,
                gpu_driver: "l0-xe-7.0.0".into(),
                cpu_model: "AMD Ryzen 9 7950X".into(),
                cpuset_cores: 16,
            },
            cpu: CpuProfile {
                isa_flags: live.cpu_isa_flags.clone(),
                ..CpuProfile::default()
            },
            env_checks: vec![env_ok("gpu_backend", "Direct-xe (0 UMD)")],
            ..HardwareProfile::default()
        };
        assert_eq!(profile_outdated_reasons(&fresh, &live), Vec::<&str>::new());

        let mut stale_driver = fresh.clone();
        stale_driver.fingerprint.gpu_driver = "l0-i915-6.8.0".into();
        assert_eq!(
            profile_outdated_reasons(&stale_driver, &live),
            vec!["driver"]
        );

        let mut stale_backend = fresh.clone();
        stale_backend.env_checks.clear();
        assert_eq!(
            profile_outdated_reasons(&stale_backend, &live),
            vec!["backend"]
        );

        let mut stale_bf16 = fresh;
        stale_bf16.cpu.isa_flags = "avx512f,avx512bw,avx512vl,avx2,fma,f16c".into();
        assert_eq!(
            profile_outdated_reasons(&stale_bf16, &live),
            vec!["AVX512-BF16"]
        );
    }

    fn healthy_test_cpu_report() -> CpuDoctorReport {
        use xedeek_cpu::{CpuHostInfo, CpuIsa, CpuIsaFlags};
        use xedeek_sys::CpuIsaChoice;

        CpuDoctorReport {
            host: CpuHostInfo {
                model: "Test CPU".into(),
                isa_flags: CpuIsaFlags::default(),
                active_isa: CpuIsa::Avx512,
                visible_logical_cores: 16,
                physical_cores: 8,
                l3_domains: 1,
                l3_size: "32M".into(),
                spin_pool_threads: 8,
            },
            host_ram_peak_gb_s: 60.0,
            host_ram_optimal_gb_s: 58.0,
            optimal_moe_cpu_threads: 8,
            recommended_w4a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            recommended_w3a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
            empty_launch_us: 2.0,
            thread_scaling: vec![],
            ple_result: None,
            op_results: vec![],
        }
    }

    fn test_gpu_report_with_bw(
        d2d_gb_s: f64,
        pcie_h2d_gb_s: f64,
        pcie_d2h_gb_s: f64,
    ) -> GpuDoctorReport {
        use xedeek_gpu::GpuOpProbeSample;

        GpuDoctorReport {
            device_name: "Test Arc A770".into(),
            vendor_id: 0x8086,
            device_id: 0x56a0,
            total_eus: 512,
            core_clock_mhz: 2400,
            timer_resolution: 52,
            has_dedicated_bcs: true,
            d2d_copy_gb_s: d2d_gb_s,
            pcie_h2d_gb_s,
            pcie_d2h_gb_s,
            empty_launch_us: 4.0,
            ops: vec![
                GpuOpProbeSample {
                    category: "gemv".into(),
                    name: "dense_q8_gemv".into(),
                    regime: OpRegime::MemoryBandwidth,
                    bytes_per_launch: 4_000_000,
                    num_slots: 12,
                    pool_mib: 48.0,
                    median_us: 17.5,
                    min_us: 17.0,
                    p90_us: 18.0,
                    achieved_gb_s: 228.6,
                    pct_of_d2d_bw: 65.9,
                    correctness: None,
                },
                GpuOpProbeSample {
                    category: "ssm_gdn".into(),
                    name: "gdn_recurrent_m1".into(),
                    regime: OpRegime::ReadWriteSymmetric,
                    bytes_per_launch: 4_000_000,
                    num_slots: 12,
                    pool_mib: 48.0,
                    median_us: 20.0,
                    min_us: 19.5,
                    p90_us: 20.5,
                    achieved_gb_s: 200.0,
                    pct_of_d2d_bw: 57.7,
                    correctness: None,
                },
            ],
        }
    }

    #[test]
    fn slow_pcie_does_not_fault_pure_vram_gpu_ops() {
        let cpu = healthy_test_cpu_report();
        let gpu = test_gpu_report_with_bw(346.7, 14.0, 1.96);

        let mut env_checks = Vec::new();
        let (gpu_base, cpu_base) = append_bandwidth_checks(&cpu, &gpu, true, &mut env_checks);
        assert_eq!(
            (gpu_base, cpu_base),
            (BaselineHealth::Healthy, BaselineHealth::Healthy)
        );

        let d2d_check = env_checks
            .iter()
            .find(|c| c.name == "gpu_d2d_bw")
            .expect("gpu_d2d_bw check");
        assert_eq!(d2d_check.status, EnvCheckStatus::Ok);

        let pcie_check = env_checks
            .iter()
            .find(|c| c.name == "gpu_pcie_bw")
            .expect("gpu_pcie_bw check");
        assert_eq!(pcie_check.status, EnvCheckStatus::Fail);
        assert!(pcie_check.remediation.is_some());

        let prof = build_hardware_profile(
            &cpu,
            &gpu,
            "xe".into(),
            true,
            vec![],
            "2026-12-31T00:00:00Z".into(),
        );
        let summary = DoctorSummary::from_diagnostics(&prof.env_checks, &prof.op_health);
        assert_eq!(prof.op_health.len(), 2);
        assert_eq!(prof.op_health[0].status, OpHealthStatus::Ok);
        assert_eq!(prof.op_health[1].status, OpHealthStatus::Ok);
        assert_eq!(summary.op_fault, 0);
        assert_eq!(summary.op_ok, 2);
    }

    #[test]
    fn degraded_d2d_or_zebin_pack_still_degrades_gpu_baseline() {
        let cpu = healthy_test_cpu_report();

        let slow_d2d_gpu = test_gpu_report_with_bw(90.0, 24.0, 24.0);
        let mut checks_d2d = Vec::new();
        let (gpu_base_d2d, _) = append_bandwidth_checks(&cpu, &slow_d2d_gpu, true, &mut checks_d2d);
        assert_eq!(gpu_base_d2d, BaselineHealth::Degraded);
        let prof_d2d = build_hardware_profile(
            &cpu,
            &slow_d2d_gpu,
            "xe".into(),
            true,
            vec![],
            "2026-12-31T00:00:00Z".into(),
        );
        assert_eq!(prof_d2d.op_health[0].status, OpHealthStatus::Fault);
        assert_eq!(prof_d2d.op_health[1].status, OpHealthStatus::Fault);

        let fast_gpu = test_gpu_report_with_bw(346.7, 24.0, 24.0);
        let mut checks_zebin = Vec::new();
        let (gpu_base_zebin, _) =
            append_bandwidth_checks(&cpu, &fast_gpu, false, &mut checks_zebin);
        assert_eq!(gpu_base_zebin, BaselineHealth::Degraded);
        let prof_zebin = build_hardware_profile(
            &cpu,
            &fast_gpu,
            "xe".into(),
            false,
            vec![],
            "2026-12-31T00:00:00Z".into(),
        );
        assert_eq!(prof_zebin.op_health[0].status, OpHealthStatus::Fault);
        assert_eq!(prof_zebin.op_health[1].status, OpHealthStatus::Fault);
    }

    #[test]
    fn relative_bandwidth_floors_accept_arc_igpu_and_pcie_gen3_hosts() {
        let mut cpu = healthy_test_cpu_report();
        cpu.host_ram_peak_gb_s = 50.0;
        cpu.host_ram_optimal_gb_s = 46.0;

        // Integrated Arc iGPU (unlisted PCI ID 0x7d55) sharing 50 GB/s DDR5 host RAM.
        let mut igpu = test_gpu_report_with_bw(34.0, 22.0, 20.0);
        igpu.device_name = "Intel(R) Arc(TM) Graphics (iGPU)".into();
        igpu.device_id = 0x7d55;
        let mut igpu_checks = Vec::new();
        let (igpu_base, cpu_base) = append_bandwidth_checks(&cpu, &igpu, true, &mut igpu_checks);
        assert_eq!(
            (igpu_base, cpu_base),
            (BaselineHealth::Healthy, BaselineHealth::Healthy)
        );
        assert!(igpu_checks.iter().all(|c| c.status == EnvCheckStatus::Ok));

        // Discrete GPU on PCIe Gen3 x8 link (7.88 GB/s theoretical -> 5.8 / 5.5 GB/s is healthy).
        let gen3_gpu = test_gpu_report_with_bw(346.7, 5.8, 5.5);
        let mut gen3_checks = vec![env_ok(
            "pcie_link",
            "renderD128: 8.0 GT/s PCIe x8 (max 8.0 GT/s PCIe x8)",
        )];
        let (gen3_base, _) = append_bandwidth_checks(&cpu, &gen3_gpu, true, &mut gen3_checks);
        assert_eq!(gen3_base, BaselineHealth::Healthy);
        let pcie_diag = gen3_checks
            .iter()
            .find(|c| c.name == "gpu_pcie_bw")
            .expect("gpu_pcie_bw");
        assert_eq!(pcie_diag.status, EnvCheckStatus::Ok);
    }
}
