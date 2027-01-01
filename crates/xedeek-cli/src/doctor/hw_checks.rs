//! Read-only Linux sysfs and storage diagnostics for `xedeek doctor`.
//!
//! All probes accept injectable fixture paths (`drm_dir`, `mounts_path`, `sys_block_dir`)
//! so offline unit tests stay deterministic without touching live GPU hardware or host state.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use xedeek_gpu::{
    intel_gpu_arch, xe_direct_supports_arch, xe_direct_supports_arch_auto, GpuBackendSelection,
    L0Error, INTEL_PCI_VENDOR_ID,
};
use xedeek_sys::{EnvCheckStatus, EnvDiagnostic};

const INTEL_VENDOR_ID: u32 = INTEL_PCI_VENDOR_ID;
const PCI_CLASS_BRIDGE: u64 = 0x060400;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const REBAR_CAPPED_THRESHOLD_BYTES: u64 = 256 * MIB;

const REBAR_FIX: &str =
    "enable `Above 4G Decoding` and `Resizable BAR` in motherboard BIOS/UEFI firmware";
const PCIE_LINK_FIX: &str =
    "check PCIe slot seating/lanes, BIOS PCIe Gen/ASPM settings, and `lspci -vv`";
const NVME_DIRECT_IO_FIX: &str =
    "point `kv_cache_dir` in daemon.json to a local NVMe ext4/xfs/btrfs/f2fs mount for O_DIRECT / io_uring KV streaming";
const GPU_BACKEND_FIX: &str =
    "unset `XEDEEK_GPU_BACKEND` (or set `auto`) to fall back to Level Zero automatically";

#[derive(Debug, Clone)]
struct DrmRenderDevice {
    node_name: String,
    dev_dir: PathBuf,
    vendor_id: u32,
    device_id: u32,
    arc_arch: Option<&'static str>,
    driver: Option<String>,
}

#[derive(Debug, Clone)]
struct PcieLinkReading {
    cur_speed_raw: String,
    cur_gt_s: f64,
    cur_width: u32,
    max_speed_raw: String,
    max_gt_s: f64,
    max_width: u32,
}

fn diag(
    name: &str,
    status: EnvCheckStatus,
    detail: impl Into<String>,
    fix: Option<String>,
) -> EnvDiagnostic {
    EnvDiagnostic {
        name: name.to_owned(),
        status,
        detail: detail.into(),
        remediation: fix,
    }
}

fn read_u64_sysfs(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let tok = text.trim();
    match tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => tok.parse().ok(),
    }
}

fn read_hex_u64_sysfs(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let tok = text.trim();
    let hex = tok
        .strip_prefix("0x")
        .or_else(|| tok.strip_prefix("0X"))
        .unwrap_or(tok);
    u64::from_str_radix(hex, 16).ok()
}

fn read_driver_name(dev_dir: &Path) -> Option<String> {
    let link = fs::read_link(dev_dir.join("driver")).ok()?;
    let name = link.file_name()?.to_string_lossy().into_owned();
    (!name.is_empty()).then_some(name)
}

fn discover_render_devices(drm_dir: &Path) -> Vec<DrmRenderDevice> {
    let mut entries: Vec<PathBuf> = fs::read_dir(drm_dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|s| s.starts_with("renderD"))
        })
        .collect();
    entries.sort();

    let mut devices = Vec::new();
    for entry in entries {
        let dev_dir = entry.join("device");
        if !dev_dir.is_dir() {
            continue;
        }
        let node_name = entry
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or("renderD?")
            .to_owned();
        let vendor_id = read_u64_sysfs(&dev_dir.join("vendor"))
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let device_id = read_u64_sysfs(&dev_dir.join("device"))
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let arc_arch = intel_gpu_arch(vendor_id, device_id);
        let driver = read_driver_name(&dev_dir);
        devices.push(DrmRenderDevice {
            node_name,
            dev_dir,
            vendor_id,
            device_id,
            arc_arch,
            driver,
        });
    }
    devices
}

fn discover_primary_render_device(drm_dir: &Path) -> Option<DrmRenderDevice> {
    let devices = discover_render_devices(drm_dir);
    devices
        .iter()
        .find(|d| d.arc_arch.is_some())
        .or_else(|| devices.iter().find(|d| d.vendor_id == INTEL_VENDOR_ID))
        .or_else(|| devices.first())
        .cloned()
}

/// Primary DRM render device PCI identity and bound kernel driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrimaryDrmIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: Option<String>,
}

/// Returns the primary Intel/DRM render device's PCI vendor/device ID and bound driver.
#[must_use]
pub(crate) fn probe_primary_drm_identity_in(drm_dir: &Path) -> Option<PrimaryDrmIdentity> {
    let dev = discover_primary_render_device(drm_dir)?;
    Some(PrimaryDrmIdentity {
        vendor_id: dev.vendor_id,
        device_id: dev.device_id,
        driver: dev.driver,
    })
}

/// Checks `/sys/class/drm/renderD*/device/{driver,vendor,device}` and warns if an
/// `xe`-capable Intel Arc discrete GPU is bound to legacy `i915.ko`.
#[must_use]
pub(crate) fn check_drm_driver_in(drm_dir: &Path) -> Option<EnvDiagnostic> {
    let dev = discover_primary_render_device(drm_dir)?;
    let driver = dev.driver?;
    let id_hex = format!("{:04x}", dev.device_id);
    if let Some(arch) = dev.arc_arch {
        if driver == "i915" {
            let fix = format!(
                "switch to xe.ko by adding `i915.force_probe=!{id_hex} xe.force_probe={id_hex}` to kernel parameters and rebooting"
            );
            return Some(diag(
                "drm_driver",
                EnvCheckStatus::Warn,
                format!(
                    "{}: bound to legacy i915.ko (Intel Arc 0x{id_hex}, {arch}); xe.ko recommended",
                    dev.node_name
                ),
                Some(fix),
            ));
        }
        return Some(diag(
            "drm_driver",
            EnvCheckStatus::Ok,
            format!("{}: {driver} (Intel Arc 0x{id_hex}, {arch})", dev.node_name),
            None,
        ));
    }
    Some(diag(
        "drm_driver",
        EnvCheckStatus::Ok,
        format!(
            "{}: {driver} (0x{:04x}:0x{id_hex})",
            dev.node_name, dev.vendor_id
        ),
        None,
    ))
}

/// Intel render node state as seen by `L0Context` backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntelDrmNode {
    /// First Intel render node bound to `xe.ko`, with its AOT arch when the PCI ID is listed.
    Xe(Option<&'static str>),
    /// No `xe.ko` node, but an Intel node bound to legacy `i915.ko`.
    I915,
    Absent,
}

/// Mirrors `L0Context` render-node selection: the first Intel node bound to `xe.ko` wins.
#[must_use]
pub(crate) fn probe_intel_drm_node_in(drm_dir: &Path) -> IntelDrmNode {
    let intel: Vec<DrmRenderDevice> = discover_render_devices(drm_dir)
        .into_iter()
        .filter(|d| d.vendor_id == INTEL_VENDOR_ID)
        .collect();
    let bound_to = |driver: &str| intel.iter().find(|d| d.driver.as_deref() == Some(driver));
    match (bound_to("xe"), bound_to("i915")) {
        (Some(xe), _) => IntelDrmNode::Xe(xe.arc_arch),
        (None, Some(_)) => IntelDrmNode::I915,
        (None, None) => IntelDrmNode::Absent,
    }
}

/// Why `XeDirect` cannot drive the host; mirrors `L0Context::backend_fallback_reason()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XeDirectBlocker {
    NoXeNode,
    I915,
    UnsupportedGpu,
    /// Encodable arch that `Auto` does not select until it is hardware-validated.
    Experimental(&'static str),
    SpirvOnly,
    ForcedLevelZero,
}

impl fmt::Display for XeDirectBlocker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoXeNode => f.write_str("no xe.ko render node"),
            Self::I915 => f.write_str("i915"),
            Self::UnsupportedGpu => f.write_str("unsupported GPU"),
            Self::Experimental(arch) => {
                write!(f, "experimental {arch}, opt in with XEDEEK_GPU_BACKEND=xe")
            }
            Self::SpirvOnly => f.write_str("SPIR-V only"),
            Self::ForcedLevelZero => f.write_str("XEDEEK_GPU_BACKEND=l0 override"),
        }
    }
}

/// Backend `L0Context::new()` is predicted to open on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuBackendPrediction {
    /// Zero-UMD direct `xe.ko`; `libze_loader.so.1` is never loaded.
    XeDirect,
    LevelZero(XeDirectBlocker),
    /// `XEDEEK_GPU_BACKEND=xe` never falls back, so `L0Context::new()` fails.
    XeDirectUnavailable(XeDirectBlocker),
}

impl GpuBackendPrediction {
    /// `true` when the predicted backend never loads `libze_loader.so.1`.
    #[must_use]
    pub(crate) const fn skips_level_zero_loader(self) -> bool {
        matches!(self, Self::XeDirect)
    }
}

impl fmt::Display for GpuBackendPrediction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::XeDirect => f.write_str("Direct-xe (0 UMD)"),
            Self::LevelZero(why) => write!(f, "Level Zero (fallback: {why})"),
            Self::XeDirectUnavailable(why) => write!(f, "Direct-xe unavailable ({why})"),
        }
    }
}

/// Predicts the `L0Context::new_with_backend` outcome; only `Auto` requires a
/// hardware-validated arch and an AOT slice for it.
#[must_use]
pub(crate) fn predict_gpu_backend(
    selection: GpuBackendSelection,
    node: IntelDrmNode,
    aot_available: bool,
) -> GpuBackendPrediction {
    let auto = match selection {
        GpuBackendSelection::LevelZero => {
            return GpuBackendPrediction::LevelZero(XeDirectBlocker::ForcedLevelZero)
        }
        GpuBackendSelection::Auto => true,
        GpuBackendSelection::XeDirect => false,
    };
    let blocker = match node {
        IntelDrmNode::Absent => Some(XeDirectBlocker::NoXeNode),
        IntelDrmNode::I915 => Some(XeDirectBlocker::I915),
        IntelDrmNode::Xe(arch) => match arch.filter(|a| xe_direct_supports_arch(a)) {
            None => Some(XeDirectBlocker::UnsupportedGpu),
            Some(a) if auto && !xe_direct_supports_arch_auto(a) => {
                Some(XeDirectBlocker::Experimental(a))
            }
            Some(_) if auto && !aot_available => Some(XeDirectBlocker::SpirvOnly),
            Some(_) => None,
        },
    };
    match (blocker, auto) {
        (None, _) => GpuBackendPrediction::XeDirect,
        (Some(why), true) => GpuBackendPrediction::LevelZero(why),
        (Some(why), false) => GpuBackendPrediction::XeDirectUnavailable(why),
    }
}

/// `gpu_backend` diagnostic; an invalid `XEDEEK_GPU_BACKEND` surfaces its parse error.
#[must_use]
pub(crate) fn gpu_backend_diag(backend: Result<GpuBackendPrediction, L0Error>) -> EnvDiagnostic {
    let fix = Some(GPU_BACKEND_FIX.to_owned());
    match backend {
        Ok(p @ GpuBackendPrediction::XeDirectUnavailable(_)) => {
            diag("gpu_backend", EnvCheckStatus::Fail, p.to_string(), fix)
        }
        Ok(p) => diag("gpu_backend", EnvCheckStatus::Ok, p.to_string(), None),
        Err(e) => diag("gpu_backend", EnvCheckStatus::Fail, e.to_string(), fix),
    }
}

fn parse_bar2_size_from_resource(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let line = text.lines().nth(2)?;
    let mut parts = line.split_whitespace();
    let start = u64::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()?;
    let end = u64::from_str_radix(parts.next()?.strip_prefix("0x")?, 16).ok()?;
    (end > start).then(|| end - start + 1)
}

fn read_bar2_bytes(dev_dir: &Path) -> Option<u64> {
    parse_bar2_size_from_resource(&dev_dir.join("resource")).or_else(|| {
        fs::metadata(dev_dir.join("resource2"))
            .ok()
            .map(|m| m.len())
            .filter(|&len| len > 0)
    })
}

fn read_expected_vram_bytes(dev_dir: &Path) -> Option<u64> {
    if let Some(vram) = read_u64_sysfs(&dev_dir.join("mem_info_vram_total")).filter(|&v| v > 0) {
        return Some(vram);
    }
    let resize_mask = read_hex_u64_sysfs(&dev_dir.join("resource2_resize")).filter(|&m| m != 0)?;
    let highest_bit = resize_mask.ilog2();
    1u64.checked_shl(20 + highest_bit)
}

fn format_iec_bytes(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else {
        format!("{} MiB", bytes / MIB)
    }
}

/// Compares sysfs BAR2 aperture against expected VRAM capacity and warns when Resizable BAR is capped.
#[must_use]
pub(crate) fn check_rebar_in(drm_dir: &Path) -> Option<EnvDiagnostic> {
    let dev = discover_primary_render_device(drm_dir)?;
    let bar2 = read_bar2_bytes(&dev.dev_dir)?;
    let expected_vram = read_expected_vram_bytes(&dev.dev_dir);

    if let Some(vram) = expected_vram {
        if bar2 < vram {
            return Some(diag(
                "rebar",
                EnvCheckStatus::Warn,
                format!(
                    "{}: BAR2 {} < VRAM {} (Resizable BAR disabled/capped)",
                    dev.node_name,
                    format_iec_bytes(bar2),
                    format_iec_bytes(vram)
                ),
                Some(REBAR_FIX.to_owned()),
            ));
        }
        return Some(diag(
            "rebar",
            EnvCheckStatus::Ok,
            format!(
                "{}: BAR2 {} / VRAM {} (Resizable BAR enabled)",
                dev.node_name,
                format_iec_bytes(bar2),
                format_iec_bytes(vram)
            ),
            None,
        ));
    }

    if dev.arc_arch.is_some() && bar2 <= REBAR_CAPPED_THRESHOLD_BYTES {
        return Some(diag(
            "rebar",
            EnvCheckStatus::Warn,
            format!(
                "{}: BAR2 {} (Resizable BAR appears disabled)",
                dev.node_name,
                format_iec_bytes(bar2)
            ),
            Some(REBAR_FIX.to_owned()),
        ));
    }

    (bar2 > REBAR_CAPPED_THRESHOLD_BYTES).then(|| {
        diag(
            "rebar",
            EnvCheckStatus::Ok,
            format!(
                "{}: BAR2 {} (Resizable BAR enabled)",
                dev.node_name,
                format_iec_bytes(bar2)
            ),
            None,
        )
    })
}

fn parse_gt_s(raw: &str) -> Option<f64> {
    let token = raw.split_whitespace().next()?;
    let val: f64 = token.parse().ok()?;
    (val.is_finite() && val > 0.0).then_some(val)
}

/// Theoretical unidirectional PCIe payload bandwidth (`GB/s`, `1e9` bytes/s) for `(gt_s, width)`.
#[must_use]
pub(crate) fn pcie_theoretical_bw_gb_s(gt_s: f64, width: u32) -> Option<f64> {
    if !gt_s.is_finite() || gt_s <= 0.0 || width == 0 {
        return None;
    }
    let w = f64::from(width);
    let bw = if gt_s <= 5.5 {
        // PCIe 1.0/2.0: 8b/10b encoding (10 bits per byte).
        gt_s * w / 10.0
    } else if gt_s <= 40.0 {
        // PCIe 3.0/4.0/5.0: 128b/130b encoding.
        gt_s * w * (128.0 / 130.0) / 8.0
    } else {
        // PCIe 6.0+: FLIT mode (~94% payload efficiency).
        gt_s * w * 0.94 / 8.0
    };
    Some(bw)
}

/// Extracts theoretical unidirectional PCIe bandwidth (`GB/s`) from a `pcie_link` diagnostic detail
/// formatted as `"{node}: {cur_gt_s} GT/s ... x{cur_width} (max ...)"`.
#[must_use]
pub(crate) fn parse_pcie_theoretical_bw_from_detail(detail: &str) -> Option<f64> {
    let (_, after_colon) = detail.split_once(": ")?;
    let cur_part = after_colon.split(" (").next()?.trim();
    let gt_s = parse_gt_s(cur_part)?;
    let width = cur_part
        .split_whitespace()
        .last()?
        .strip_prefix('x')?
        .parse::<u32>()
        .ok()?;
    pcie_theoretical_bw_gb_s(gt_s, width)
}

fn read_pcie_link(dir: &Path) -> Option<PcieLinkReading> {
    let cur_speed_raw = fs::read_to_string(dir.join("current_link_speed"))
        .ok()?
        .trim()
        .to_owned();
    let max_speed_raw = fs::read_to_string(dir.join("max_link_speed"))
        .ok()?
        .trim()
        .to_owned();
    let cur_gt_s = parse_gt_s(&cur_speed_raw)?;
    let max_gt_s = parse_gt_s(&max_speed_raw)?;
    let cur_width = read_u64_sysfs(&dir.join("current_link_width"))
        .and_then(|w| u32::try_from(w).ok())
        .filter(|&w| w > 0)?;
    let max_width = read_u64_sysfs(&dir.join("max_link_width"))
        .and_then(|w| u32::try_from(w).ok())
        .filter(|&w| w > 0)?;
    Some(PcieLinkReading {
        cur_speed_raw,
        cur_gt_s,
        cur_width,
        max_speed_raw,
        max_gt_s,
        max_width,
    })
}

fn is_intel_pci_bridge(dir: &Path) -> bool {
    read_u64_sysfs(&dir.join("vendor")) == Some(u64::from(INTEL_VENDOR_ID))
        && read_u64_sysfs(&dir.join("class")) == Some(PCI_CLASS_BRIDGE)
}

fn resolve_effective_pcie_link(dev: &DrmRenderDevice) -> Option<PcieLinkReading> {
    let direct = read_pcie_link(&dev.dev_dir)?;
    // Intel Arc DG2 endpoints sit behind an on-card Intel PCIe switch (`0x8086` bridge pair)
    // and report an internal `2.5 GT/s x1` endpoint link; inspect the upstream switch port instead.
    if dev.vendor_id == INTEL_VENDOR_ID && direct.max_width == 1 && direct.max_gt_s <= 2.5 {
        if let Ok(canon) = fs::canonicalize(&dev.dev_dir) {
            if let Some(parent) = canon.parent() {
                if let Some(grandparent) = parent.parent() {
                    if is_intel_pci_bridge(parent) && is_intel_pci_bridge(grandparent) {
                        if let Some(upstream) =
                            read_pcie_link(grandparent).filter(|r| r.max_width > 1)
                        {
                            return Some(upstream);
                        }
                    }
                }
            }
        }
    }
    Some(direct)
}

/// Compares PCIe `current_link_speed`/`current_link_width` against `max_link_*` and warns on downgrade.
#[must_use]
pub(crate) fn check_pcie_link_in(drm_dir: &Path) -> Option<EnvDiagnostic> {
    let dev = discover_primary_render_device(drm_dir)?;
    let link = resolve_effective_pcie_link(&dev)?;
    let speed_downgraded = link.cur_gt_s + 0.05 < link.max_gt_s;
    let width_downgraded = link.cur_width < link.max_width;
    if speed_downgraded || width_downgraded {
        return Some(diag(
            "pcie_link",
            EnvCheckStatus::Warn,
            format!(
                "{}: {} x{} (max {} x{}, downgraded)",
                dev.node_name,
                link.cur_speed_raw,
                link.cur_width,
                link.max_speed_raw,
                link.max_width
            ),
            Some(PCIE_LINK_FIX.to_owned()),
        ));
    }
    Some(diag(
        "pcie_link",
        EnvCheckStatus::Ok,
        format!(
            "{}: {} x{} (max {} x{})",
            dev.node_name, link.cur_speed_raw, link.cur_width, link.max_speed_raw, link.max_width
        ),
        None,
    ))
}

#[derive(Debug, Clone)]
struct MountEntry {
    source: String,
    mount_point: PathBuf,
    fs_type: String,
}

fn unescape_mount_field(raw: &str) -> String {
    raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\134", "\\")
}

fn parse_proc_mounts(mounts_path: &Path) -> Option<Vec<MountEntry>> {
    let text = fs::read_to_string(mounts_path).ok()?;
    let entries = text
        .lines()
        .filter_map(|line| {
            let mut cols = line.split_whitespace();
            let source = unescape_mount_field(cols.next()?);
            let mount_point = PathBuf::from(unescape_mount_field(cols.next()?));
            let fs_type = cols.next()?.to_owned();
            Some(MountEntry {
                source,
                mount_point,
                fs_type,
            })
        })
        .collect();
    Some(entries)
}

fn resolve_mount_lookup_path(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut missing_tail = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            return path.to_path_buf();
        };
        missing_tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return path.to_path_buf();
        };
        cur = parent;
    }
    let mut base = fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
    for part in missing_tail.into_iter().rev() {
        base.push(part);
    }
    base
}

fn find_mount_for_path<'a>(target: &Path, mounts: &'a [MountEntry]) -> Option<&'a MountEntry> {
    mounts
        .iter()
        .filter(|m| target == m.mount_point || target.starts_with(&m.mount_point))
        .max_by_key(|m| m.mount_point.as_os_str().len())
}

fn is_direct_io_unfriendly_fs(fs_type: &str) -> bool {
    matches!(
        fs_type,
        "tmpfs"
            | "ramfs"
            | "nfs"
            | "nfs4"
            | "cifs"
            | "smb3"
            | "sshfs"
            | "9p"
            | "virtiofs"
            | "overlay"
            | "ecryptfs"
            | "vboxsf"
            | "zfs"
    ) || fs_type.starts_with("fuse")
}

fn is_local_direct_io_fs(fs_type: &str) -> bool {
    matches!(fs_type, "ext4" | "xfs" | "btrfs" | "f2fs" | "ext3" | "ext2")
}

fn base_block_device(source: &str) -> Option<&str> {
    let dev = source.strip_prefix("/dev/")?;
    if dev.starts_with("nvme") || dev.starts_with("mmcblk") {
        if let Some((base, part)) = dev.rsplit_once('p') {
            if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                return Some(base);
            }
        }
        return Some(dev);
    }
    let trimmed = dev.trim_end_matches(|c: char| c.is_ascii_digit());
    (!trimmed.is_empty()).then_some(trimmed)
}

fn is_rotational_device(sys_block_dir: &Path, base_dev: &str) -> bool {
    read_u64_sysfs(&sys_block_dir.join(base_dev).join("queue/rotational")) == Some(1)
}

/// Validates that an explicitly configured `kv_cache_dir` resides on a local NVMe filesystem
/// supporting fast `O_DIRECT` transfers.
#[must_use]
pub(crate) fn check_nvme_direct_io_with(
    kv_cache_dir: Option<&Path>,
    mounts_path: &Path,
    sys_block_dir: &Path,
) -> Option<EnvDiagnostic> {
    let dir = kv_cache_dir?;
    let Some(mounts) = parse_proc_mounts(mounts_path) else {
        return Some(diag(
            "nvme_direct_io",
            EnvCheckStatus::Warn,
            format!(
                "{}: unable to inspect mount table {}",
                dir.display(),
                mounts_path.display()
            ),
            Some(NVME_DIRECT_IO_FIX.to_owned()),
        ));
    };
    let resolved = resolve_mount_lookup_path(dir);
    let Some(mount) = find_mount_for_path(&resolved, &mounts) else {
        return Some(diag(
            "nvme_direct_io",
            EnvCheckStatus::Warn,
            format!(
                "{}: no matching mount entry found (cannot verify local NVMe / O_DIRECT)",
                dir.display()
            ),
            Some(NVME_DIRECT_IO_FIX.to_owned()),
        ));
    };

    if is_direct_io_unfriendly_fs(&mount.fs_type) {
        return Some(diag(
            "nvme_direct_io",
            EnvCheckStatus::Warn,
            format!(
                "{}: mounted on `{}` ({}) — non-local/virtual filesystem may not support fast O_DIRECT",
                dir.display(),
                mount.fs_type,
                mount.source
            ),
            Some(NVME_DIRECT_IO_FIX.to_owned()),
        ));
    }

    if is_local_direct_io_fs(&mount.fs_type) {
        if let Some(base_dev) = base_block_device(&mount.source) {
            let rotational = is_rotational_device(sys_block_dir, base_dev);
            if base_dev.starts_with("nvme") && !rotational {
                return Some(diag(
                    "nvme_direct_io",
                    EnvCheckStatus::Ok,
                    format!(
                        "{}: local NVMe ({}, {}, O_DIRECT ready)",
                        dir.display(),
                        mount.source,
                        mount.fs_type
                    ),
                    None,
                ));
            }
            let kind = if rotational {
                "rotational HDD"
            } else {
                "non-NVMe block device"
            };
            return Some(diag(
                "nvme_direct_io",
                EnvCheckStatus::Warn,
                format!(
                    "{}: on {} ({}, {kind}) — cold KV streaming prefers local NVMe",
                    dir.display(),
                    mount.source,
                    mount.fs_type
                ),
                Some(NVME_DIRECT_IO_FIX.to_owned()),
            ));
        }
    }

    Some(diag(
        "nvme_direct_io",
        EnvCheckStatus::Warn,
        format!(
            "{}: mount `{}` ({}) could not be verified as local NVMe with O_DIRECT",
            dir.display(),
            mount.fs_type,
            mount.source
        ),
        Some(NVME_DIRECT_IO_FIX.to_owned()),
    ))
}

/// Runs all read-only hardware optimization checks (`drm_driver`, `rebar`, `pcie_link`, `nvme_direct_io`).
#[must_use]
pub(crate) fn collect_hardware_optimization_checks(
    drm_dir: &Path,
    kv_cache_dir: Option<&Path>,
    mounts_path: &Path,
    sys_block_dir: &Path,
) -> Vec<EnvDiagnostic> {
    [
        check_drm_driver_in(drm_dir),
        check_rebar_in(drm_dir),
        check_pcie_link_in(drm_dir),
        check_nvme_direct_io_with(kv_cache_dir, mounts_path, sys_block_dir),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    fn create_drm_fixture(
        root: &Path,
        node: &str,
        vendor: &str,
        device: &str,
        driver_name: &str,
    ) -> PathBuf {
        let dev_dir = root.join(node).join("device");
        fs::create_dir_all(&dev_dir).expect("mkdir drm device");
        fs::write(dev_dir.join("vendor"), format!("{vendor}\n")).expect("write vendor");
        fs::write(dev_dir.join("device"), format!("{device}\n")).expect("write device");
        let drv_target = root.join("drivers").join(driver_name);
        fs::create_dir_all(&drv_target).expect("mkdir driver");
        symlink(&drv_target, dev_dir.join("driver")).expect("symlink driver");
        dev_dir
    }

    fn write_bar2_resource(dev_dir: &Path, bar2_bytes: u64) {
        let start: u64 = 0x0000_00f8_0000_0000;
        let end = start + bar2_bytes - 1;
        let content = format!(
            "0x00000000de000000 0x00000000deffffff 0x0000000000140204\n\
             0x0000000000000000 0x0000000000000000 0x0000000000000000\n\
             0x{start:016x} 0x{end:016x} 0x000000000014220c\n"
        );
        fs::write(dev_dir.join("resource"), content).expect("write resource");
    }

    fn write_pcie_link(
        dir: &Path,
        cur_speed: &str,
        cur_width: u32,
        max_speed: &str,
        max_width: u32,
    ) {
        fs::write(dir.join("current_link_speed"), format!("{cur_speed}\n")).expect("cur speed");
        fs::write(dir.join("current_link_width"), format!("{cur_width}\n")).expect("cur width");
        fs::write(dir.join("max_link_speed"), format!("{max_speed}\n")).expect("max speed");
        fs::write(dir.join("max_link_width"), format!("{max_width}\n")).expect("max width");
    }

    #[test]
    fn drm_driver_warns_on_intel_arc_i915_with_real_pci_id_and_accepts_xe() {
        let tmp_i915 = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_i915.path(), "renderD128", "0x1002", "0x164e", "amdgpu");
        create_drm_fixture(tmp_i915.path(), "renderD129", "0x8086", "0x56a0", "i915");
        let warn = check_drm_driver_in(tmp_i915.path()).expect("i915 arc check");
        assert_eq!(warn.name, "drm_driver");
        assert_eq!(warn.status, EnvCheckStatus::Warn);
        assert!(warn.detail.contains("renderD129") && warn.detail.contains("0x56a0"));
        assert!(warn
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("i915.force_probe=!56a0 xe.force_probe=56a0"));

        let tmp_bmg = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_bmg.path(), "renderD128", "0x8086", "0xe20b", "i915");
        let bmg_warn = check_drm_driver_in(tmp_bmg.path()).expect("bmg i915 check");
        assert_eq!(bmg_warn.status, EnvCheckStatus::Warn);
        assert!(bmg_warn
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("i915.force_probe=!e20b xe.force_probe=e20b"));

        let tmp_xe = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_xe.path(), "renderD128", "0x8086", "0x56a0", "xe");
        let ok = check_drm_driver_in(tmp_xe.path()).expect("xe arc check");
        assert_eq!(ok.status, EnvCheckStatus::Ok);
        assert!(ok.detail.contains("xe") && ok.remediation.is_none());

        let tmp_igpu = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_igpu.path(), "renderD128", "0x8086", "0x9a49", "i915");
        let igpu_ok = check_drm_driver_in(tmp_igpu.path()).expect("non-arc i915 check");
        assert_eq!(igpu_ok.status, EnvCheckStatus::Ok);

        let empty = tempfile::tempdir().expect("tempdir");
        assert!(check_drm_driver_in(empty.path()).is_none());
    }

    #[test]
    fn intel_drm_node_probe_prefers_first_xe_node_and_reports_i915_fallback() {
        let tmp_i915 = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_i915.path(), "renderD128", "0x1002", "0x164e", "amdgpu");
        create_drm_fixture(tmp_i915.path(), "renderD129", "0x8086", "0x56a0", "i915");
        assert_eq!(probe_intel_drm_node_in(tmp_i915.path()), IntelDrmNode::I915);

        let tmp_xe = tempfile::tempdir().expect("tempdir");
        create_drm_fixture(tmp_xe.path(), "renderD128", "0x8086", "0x56a0", "i915");
        create_drm_fixture(tmp_xe.path(), "renderD129", "0x8086", "0xe20b", "xe");
        assert_eq!(
            probe_intel_drm_node_in(tmp_xe.path()),
            IntelDrmNode::Xe(Some("bmg-g21"))
        );

        let empty = tempfile::tempdir().expect("tempdir");
        assert_eq!(probe_intel_drm_node_in(empty.path()), IntelDrmNode::Absent);
    }

    #[test]
    fn gpu_backend_prediction_mirrors_auto_forced_xe_and_forced_l0_gating() {
        use GpuBackendSelection::{Auto, LevelZero, XeDirect};
        let acm = IntelDrmNode::Xe(Some("acm-g10"));
        let bmg = IntelDrmNode::Xe(Some("bmg-g21"));

        assert_eq!(
            predict_gpu_backend(Auto, acm, true),
            GpuBackendPrediction::XeDirect
        );
        assert_eq!(
            predict_gpu_backend(Auto, acm, false),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::SpirvOnly)
        );
        assert_eq!(
            predict_gpu_backend(XeDirect, acm, true),
            GpuBackendPrediction::XeDirect
        );
        assert_eq!(
            predict_gpu_backend(Auto, bmg, true),
            GpuBackendPrediction::XeDirect
        );
        assert_eq!(
            predict_gpu_backend(Auto, IntelDrmNode::Xe(Some("acm-g11")), true),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::UnsupportedGpu)
        );
        assert_eq!(
            predict_gpu_backend(Auto, IntelDrmNode::Xe(None), true),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::UnsupportedGpu)
        );
        assert_eq!(
            predict_gpu_backend(Auto, IntelDrmNode::I915, true),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::I915)
        );
        assert_eq!(
            predict_gpu_backend(Auto, IntelDrmNode::Absent, true),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::NoXeNode)
        );
        assert_eq!(
            predict_gpu_backend(LevelZero, acm, true),
            GpuBackendPrediction::LevelZero(XeDirectBlocker::ForcedLevelZero)
        );
        assert_eq!(
            predict_gpu_backend(XeDirect, bmg, false),
            GpuBackendPrediction::XeDirect
        );
        assert_eq!(
            predict_gpu_backend(XeDirect, IntelDrmNode::I915, true),
            GpuBackendPrediction::XeDirectUnavailable(XeDirectBlocker::I915)
        );

        let unavailable =
            gpu_backend_diag(Ok(predict_gpu_backend(XeDirect, IntelDrmNode::I915, true)));
        assert_eq!(unavailable.status, EnvCheckStatus::Fail);
        assert_eq!(unavailable.remediation.as_deref(), Some(GPU_BACKEND_FIX));
        let invalid = gpu_backend_diag(
            GpuBackendSelection::parse("vulkan")
                .map(|selection| predict_gpu_backend(selection, acm, true)),
        );
        assert_eq!(invalid.status, EnvCheckStatus::Fail);
        assert_eq!(invalid.remediation.as_deref(), Some(GPU_BACKEND_FIX));
    }

    #[test]
    fn rebar_detects_capped_bar2_via_vram_total_or_resize_mask_and_accepts_full_bar() {
        let tmp_capped = tempfile::tempdir().expect("tempdir");
        let dev = create_drm_fixture(tmp_capped.path(), "renderD128", "0x8086", "0x56a0", "xe");
        write_bar2_resource(&dev, 256 * MIB);
        fs::write(dev.join("mem_info_vram_total"), format!("{}\n", 16 * GIB)).expect("vram");
        let warn = check_rebar_in(tmp_capped.path()).expect("capped rebar");
        assert_eq!(warn.name, "rebar");
        assert_eq!(warn.status, EnvCheckStatus::Warn);
        assert!(warn.detail.contains("256 MiB") && warn.detail.contains("16.0 GiB"));
        assert!(warn
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Resizable BAR"));

        let tmp_resize = tempfile::tempdir().expect("tempdir");
        let dev_resize =
            create_drm_fixture(tmp_resize.path(), "renderD128", "0x8086", "0x56a0", "xe");
        write_bar2_resource(&dev_resize, 256 * MIB);
        fs::write(dev_resize.join("resource2_resize"), "0000000000007f00\n").expect("resize");
        let warn_resize = check_rebar_in(tmp_resize.path()).expect("resize mask rebar");
        assert_eq!(warn_resize.status, EnvCheckStatus::Warn);
        assert!(warn_resize.detail.contains("16.0 GiB"));

        let tmp_ok = tempfile::tempdir().expect("tempdir");
        let dev_ok = create_drm_fixture(tmp_ok.path(), "renderD128", "0x8086", "0x56a0", "xe");
        write_bar2_resource(&dev_ok, 16 * GIB);
        fs::write(dev_ok.join("resource2_resize"), "0000000000007f00\n").expect("resize");
        let ok = check_rebar_in(tmp_ok.path()).expect("full rebar");
        assert_eq!(ok.status, EnvCheckStatus::Ok);
        assert!(ok.detail.contains("16.0 GiB") && ok.remediation.is_none());
    }

    #[test]
    fn pcie_link_detects_speed_or_width_downgrade_and_resolves_dg2_upstream_bridge() {
        let tmp_down = tempfile::tempdir().expect("tempdir");
        let dev = create_drm_fixture(tmp_down.path(), "renderD128", "0x8086", "0xe20b", "xe");
        write_pcie_link(&dev, "8.0 GT/s PCIe", 8, "16.0 GT/s PCIe", 16);
        let warn = check_pcie_link_in(tmp_down.path()).expect("downgraded pcie");
        assert_eq!(warn.name, "pcie_link");
        assert_eq!(warn.status, EnvCheckStatus::Warn);
        assert!(warn.detail.contains("8.0 GT/s PCIe x8") && warn.detail.contains("downgraded"));
        assert!(warn.remediation.as_deref().unwrap_or("").contains("lspci"));

        let tmp_ok = tempfile::tempdir().expect("tempdir");
        let dev_ok = create_drm_fixture(tmp_ok.path(), "renderD128", "0x8086", "0xe20b", "xe");
        write_pcie_link(&dev_ok, "16.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
        let ok = check_pcie_link_in(tmp_ok.path()).expect("full pcie");
        assert_eq!(ok.status, EnvCheckStatus::Ok);
        assert!(ok.detail.contains("16.0 GT/s PCIe x16") && ok.remediation.is_none());

        let tmp_dg2 = tempfile::tempdir().expect("tempdir");
        let upstream = tmp_dg2.path().join("pci/0000:01:00.0");
        let downstream = upstream.join("0000:02:01.0");
        let gpu = downstream.join("0000:03:00.0");
        fs::create_dir_all(&gpu).expect("mkdir dg2 hierarchy");
        fs::write(upstream.join("vendor"), "0x8086\n").expect("upstream vendor");
        fs::write(upstream.join("class"), "0x060400\n").expect("upstream class");
        write_pcie_link(&upstream, "8.0 GT/s PCIe", 16, "16.0 GT/s PCIe", 16);
        fs::write(downstream.join("vendor"), "0x8086\n").expect("downstream vendor");
        fs::write(downstream.join("class"), "0x060400\n").expect("downstream class");
        fs::write(gpu.join("vendor"), "0x8086\n").expect("gpu vendor");
        fs::write(gpu.join("device"), "0x56a0\n").expect("gpu device");
        write_pcie_link(&gpu, "2.5 GT/s PCIe", 1, "2.5 GT/s PCIe", 1);
        let drm = tmp_dg2.path().join("drm");
        fs::create_dir_all(drm.join("renderD128")).expect("mkdir renderD128");
        symlink(&gpu, drm.join("renderD128/device")).expect("symlink gpu device");

        let dg2_warn = check_pcie_link_in(&drm).expect("dg2 upstream pcie");
        assert_eq!(dg2_warn.status, EnvCheckStatus::Warn);
        assert!(dg2_warn.detail.contains("8.0 GT/s PCIe x16"));
    }

    #[test]
    fn nvme_direct_io_flags_virtual_network_and_non_nvme_mounts_and_accepts_local_nvme() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mounts = tmp.path().join("mounts");
        let sys_block = tmp.path().join("sys_block");
        fs::create_dir_all(sys_block.join("nvme0n1/queue")).expect("nvme queue");
        fs::write(sys_block.join("nvme0n1/queue/rotational"), "0\n").expect("nvme rot");
        fs::create_dir_all(sys_block.join("sda/queue")).expect("sda queue");
        fs::write(sys_block.join("sda/queue/rotational"), "1\n").expect("sda rot");
        fs::write(
            &mounts,
            "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n\
             /dev/nvme0n1p3 /nvme xfs rw,noatime 0 0\n\
             /dev/sda1 /mnt/hdd ext4 rw,relatime 0 0\n\
             server:/export /mnt/nfs nfs4 rw 0 0\n\
             tmpfs /tmp/ram tmpfs rw 0 0\n",
        )
        .expect("write mounts");

        assert!(check_nvme_direct_io_with(None, &mounts, &sys_block).is_none());

        let ok = check_nvme_direct_io_with(Some(Path::new("/nvme/kv")), &mounts, &sys_block)
            .expect("nvme check");
        assert_eq!(ok.status, EnvCheckStatus::Ok);
        assert!(ok.detail.contains("local NVMe") && ok.remediation.is_none());

        let nfs_warn =
            check_nvme_direct_io_with(Some(Path::new("/mnt/nfs/kv")), &mounts, &sys_block)
                .expect("nfs check");
        assert_eq!(nfs_warn.status, EnvCheckStatus::Warn);
        assert!(nfs_warn.detail.contains("nfs4"));
        assert!(nfs_warn
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("O_DIRECT"));

        let tmpfs_warn =
            check_nvme_direct_io_with(Some(Path::new("/tmp/ram/kv")), &mounts, &sys_block)
                .expect("tmpfs check");
        assert_eq!(tmpfs_warn.status, EnvCheckStatus::Warn);
        assert!(tmpfs_warn.detail.contains("tmpfs"));

        let hdd_warn =
            check_nvme_direct_io_with(Some(Path::new("/mnt/hdd/kv")), &mounts, &sys_block)
                .expect("hdd check");
        assert_eq!(hdd_warn.status, EnvCheckStatus::Warn);
        assert!(hdd_warn.detail.contains("rotational HDD"));
    }
}
