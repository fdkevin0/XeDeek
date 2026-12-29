//! Multi-GPU / iGPU+dGPU DRM sysfs enumeration and device selection (`--device` / `XEDEEK_GPU_DEVICE`).

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{PoisonError, RwLock};

use crate::error::{L0Error, L0Result};
use crate::zebin_pack::intel_gpu_arch;

/// Environment variable selecting the target Intel GPU (`auto`, `<index>`, or `/dev/dri/renderD<N>`).
pub const GPU_DEVICE_ENV_VAR: &str = "XEDEEK_GPU_DEVICE";

const INTEL_VENDOR_ID: u32 = 0x8086;

static DEFAULT_DEVICE_OVERRIDE: RwLock<Option<GpuDeviceSelection>> = RwLock::new(None);

/// Requested Intel GPU target for [`crate::L0Context`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum GpuDeviceSelection {
    /// Automatically prefer a discrete Intel GPU (Arc dGPU) over an integrated GPU when both exist.
    #[default]
    Auto,
    /// Select the 0-based index into numerically sorted Intel DRM render nodes (or Level Zero GPUs).
    Index(usize),
    /// Select a specific Linux DRM render node path (e.g. `/dev/dri/renderD129`).
    RenderNode(PathBuf),
}

impl FromStr for GpuDeviceSelection {
    type Err = L0Error;

    fn from_str(raw: &str) -> L0Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.chars().all(|c| c.is_ascii_digit()) {
            let idx = trimmed.parse::<usize>().map_err(|_| {
                L0Error::InvalidArgument(format!("invalid GPU device index `{trimmed}`"))
            })?;
            return Ok(Self::Index(idx));
        }
        if let Some(suffix) = trimmed.strip_prefix("/dev/dri/renderD") {
            if !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) {
                return Ok(Self::RenderNode(PathBuf::from(trimmed)));
            }
        }
        if let Some(suffix) = trimmed.strip_prefix("renderD") {
            if !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) {
                return Ok(Self::RenderNode(Path::new("/dev/dri").join(trimmed)));
            }
        }
        Err(L0Error::InvalidArgument(format!(
            "invalid {GPU_DEVICE_ENV_VAR}=`{trimmed}` (expected `auto`, numeric index like `0`/`1`, or render node like `/dev/dri/renderD129`)"
        )))
    }
}

impl GpuDeviceSelection {
    /// Parses a GPU device selector (`auto`, `<index>`, `renderD<N>`, or `/dev/dri/renderD<N>`).
    pub fn parse(raw: &str) -> L0Result<Self> {
        raw.parse()
    }

    /// Parses `XEDEEK_GPU_DEVICE`, defaulting to [`Self::Auto`] when unset or blank.
    pub fn from_env() -> L0Result<Self> {
        std::env::var(GPU_DEVICE_ENV_VAR)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map_or(Ok(Self::Auto), |v| Self::parse(&v))
    }

    /// Resolves the effective device selection: process-wide CLI override (if set) > `XEDEEK_GPU_DEVICE` > `Auto`.
    pub fn effective() -> L0Result<Self> {
        if let Some(override_sel) = DEFAULT_DEVICE_OVERRIDE
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            return Ok(override_sel);
        }
        Self::from_env()
    }

    /// Formats this selection as a CLI / env argument string (`None` for `Auto`).
    #[must_use]
    pub fn as_cli_arg(&self) -> Option<String> {
        match self {
            Self::Auto => None,
            Self::Index(idx) => Some(idx.to_string()),
            Self::RenderNode(path) => Some(path.display().to_string()),
        }
    }
}

/// Sets or clears the process-wide default [`GpuDeviceSelection`] (used by CLI `--device`).
pub fn set_default_gpu_device_selection(selection: Option<GpuDeviceSelection>) {
    *DEFAULT_DEVICE_OVERRIDE
        .write()
        .unwrap_or_else(PoisonError::into_inner) = selection;
}

/// Discovered Intel DRM render node candidate from `/sys/class/drm/renderD*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrmGpuCandidate {
    /// Render node name (e.g. `"renderD128"`).
    pub node_name: String,
    /// Render device path (e.g. `"/dev/dri/renderD128"`).
    pub render_path: PathBuf,
    /// PCI vendor ID (`0x8086`).
    pub vendor_id: u32,
    /// PCI device ID (e.g. `0x56a0`).
    pub device_id: u32,
    /// Bound kernel driver (`"xe"`, `"i915"`, etc.).
    pub driver: Option<String>,
    /// PCI class code from sysfs `device/class` (e.g. `0x030000` VGA, `0x038000` Display).
    pub pci_class: Option<u32>,
    /// Dedicated local VRAM reported in sysfs, if exposed.
    pub vram_bytes: Option<u64>,
    /// PCI slot identifier from `device/uevent` (`PCI_SLOT_NAME=0000:03:00.0`), if present.
    pub pci_slot: Option<String>,
    /// Known Intel Arc discrete AOT architecture tag (`acm-g10`, `bmg-g21`, etc.), if any.
    pub arc_arch: Option<&'static str>,
    /// Whether this Intel GPU is classified as discrete (dGPU) vs integrated (iGPU).
    pub is_discrete: bool,
}

fn parse_render_node_num(name: &str) -> Option<u32> {
    name.strip_prefix("renderD")?.parse::<u32>().ok()
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let tok = text.trim();
    match tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => tok.parse().ok(),
    }
}

fn read_sysfs_driver(dev_dir: &Path) -> Option<String> {
    let link = fs::read_link(dev_dir.join("driver")).ok()?;
    let name = link.file_name()?.to_string_lossy().into_owned();
    (!name.is_empty()).then_some(name)
}

fn read_sysfs_pci_slot(dev_dir: &Path) -> Option<String> {
    let uevent = fs::read_to_string(dev_dir.join("uevent")).ok()?;
    uevent
        .lines()
        .find_map(|line| line.strip_prefix("PCI_SLOT_NAME="))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn is_non_root_pci_bus(slot: &str) -> bool {
    // Format: `<domain>:<bus>:<dev>.<fn>`, e.g. `0000:00:02.0` (iGPU) vs `0000:03:00.0` (dGPU).
    let mut parts = slot.split(':');
    let _domain = parts.next();
    let Some(bus) = parts.next() else {
        return false;
    };
    u32::from_str_radix(bus, 16).is_ok_and(|b| b != 0)
}

fn classify_intel_discrete(
    arc_arch: Option<&'static str>,
    vram_bytes: Option<u64>,
    pci_slot: Option<&str>,
) -> bool {
    arc_arch.is_some()
        || vram_bytes.is_some_and(|v| v > 0)
        || pci_slot.is_some_and(is_non_root_pci_bus)
}

/// Enumerates Intel DRM render nodes from `/sys/class/drm/renderD*`, sorted numerically.
#[must_use]
pub fn enumerate_intel_drm_devices() -> Vec<DrmGpuCandidate> {
    enumerate_intel_drm_devices_in(Path::new("/sys/class/drm"), Path::new("/dev/dri"))
}

/// Enumerates Intel DRM render nodes from injectable `sys_drm_dir` and `dev_dri_dir` paths.
#[must_use]
pub fn enumerate_intel_drm_devices_in(
    sys_drm_dir: &Path,
    dev_dri_dir: &Path,
) -> Vec<DrmGpuCandidate> {
    let mut entries: Vec<(u32, String, PathBuf)> = fs::read_dir(sys_drm_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let num = parse_render_node_num(&name)?;
            Some((num, name, entry.path()))
        })
        .collect();
    entries.sort_by_key(|(num, _, _)| *num);

    let mut out = Vec::new();
    for (_, node_name, path) in entries {
        let dev_dir = path.join("device");
        let Some(vendor_id) =
            read_sysfs_u64(&dev_dir.join("vendor")).and_then(|v| u32::try_from(v).ok())
        else {
            continue;
        };
        if vendor_id != INTEL_VENDOR_ID {
            continue;
        }
        let device_id = read_sysfs_u64(&dev_dir.join("device"))
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let pci_class = read_sysfs_u64(&dev_dir.join("class")).and_then(|v| u32::try_from(v).ok());
        let driver = read_sysfs_driver(&dev_dir);
        let vram_bytes = read_sysfs_u64(&dev_dir.join("lmem_total_bytes"))
            .or_else(|| read_sysfs_u64(&dev_dir.join("mem_info_vram_total")));
        let pci_slot = read_sysfs_pci_slot(&dev_dir);
        let arc_arch = intel_gpu_arch(vendor_id, device_id);
        let is_discrete = classify_intel_discrete(arc_arch, vram_bytes, pci_slot.as_deref());
        out.push(DrmGpuCandidate {
            render_path: dev_dri_dir.join(&node_name),
            node_name,
            vendor_id,
            device_id,
            driver,
            pci_class,
            vram_bytes,
            pci_slot,
            arc_arch,
            is_discrete,
        });
    }
    out
}

/// Selects a single [`DrmGpuCandidate`] from `candidates` according to `selection`.
///
/// In [`GpuDeviceSelection::Auto`] mode, discrete Intel GPUs (especially those bound to `xe`)
/// are preferred over integrated GPUs.
pub fn select_intel_drm_device(
    candidates: &[DrmGpuCandidate],
    selection: &GpuDeviceSelection,
) -> Result<DrmGpuCandidate, (&'static str, L0Error)> {
    match selection {
        GpuDeviceSelection::Auto => candidates
            .iter()
            .find(|c| c.is_discrete && c.driver.as_deref() == Some("xe"))
            .or_else(|| candidates.iter().find(|c| c.is_discrete))
            .or_else(|| {
                candidates
                    .iter()
                    .find(|c| c.driver.as_deref() == Some("xe"))
            })
            .or_else(|| candidates.first())
            .cloned()
            .ok_or(("no_render_node", L0Error::NoGpuDevice)),
        GpuDeviceSelection::Index(idx) => candidates.get(*idx).cloned().ok_or_else(|| {
            (
                "invalid_device",
                L0Error::InvalidArgument(format!(
                    "GPU device index {idx} out of range (discovered {} Intel DRM render node(s))",
                    candidates.len()
                )),
            )
        }),
        GpuDeviceSelection::RenderNode(target) => {
            let target_name = target.file_name().and_then(OsStr::to_str);
            candidates
                .iter()
                .find(|c| c.render_path == *target || target_name == Some(c.node_name.as_str()))
                .cloned()
                .ok_or_else(|| {
                    (
                        "invalid_device",
                        L0Error::InvalidArgument(format!(
                            "Intel GPU render node `{}` not found",
                            target.display()
                        )),
                    )
                })
        }
    }
}

/// Resolves the target Intel render node bound to `xe.ko` for `selection` via `/sys/class/drm/renderD*`.
pub(crate) fn find_xe_render_node_for(
    selection: &GpuDeviceSelection,
) -> Result<PathBuf, (&'static str, L0Error)> {
    let candidates = enumerate_intel_drm_devices();
    let chosen = select_intel_drm_device(&candidates, selection)?;
    match chosen.driver.as_deref() {
        Some("xe") => Ok(chosen.render_path),
        Some("i915") => Err((
            "i915",
            L0Error::InvalidArgument(format!(
                "render node `{}` is bound to i915, not xe.ko",
                chosen.render_path.display()
            )),
        )),
        other => Err((
            "no_xe_driver",
            L0Error::InvalidArgument(format!(
                "render node `{}` is bound to driver `{}` (expected `xe`)",
                chosen.render_path.display(),
                other.unwrap_or("unknown")
            )),
        )),
    }
}

/// Selects the target Level Zero GPU index from enumerated `(vendor_id, device_id, total_vram_bytes)`
/// tuples according to `selection` and optional DRM sysfs candidates.
pub(crate) fn select_level_zero_index(
    devices: &[(u32, u32, u64)],
    selection: &GpuDeviceSelection,
    drm_candidates: &[DrmGpuCandidate],
) -> L0Result<usize> {
    if devices.is_empty() {
        return Err(L0Error::NoGpuDevice);
    }
    match selection {
        GpuDeviceSelection::Index(idx) => {
            if *idx < devices.len() {
                Ok(*idx)
            } else {
                Err(L0Error::InvalidArgument(format!(
                    "GPU device index {idx} out of range (Level Zero discovered {} GPU(s))",
                    devices.len()
                )))
            }
        }
        GpuDeviceSelection::RenderNode(target) => {
            let cand =
                select_intel_drm_device(drm_candidates, selection).map_err(|(_, err)| err)?;
            let same_id_ordinal = drm_candidates
                .iter()
                .take_while(|c| c.node_name != cand.node_name)
                .filter(|c| c.vendor_id == cand.vendor_id && c.device_id == cand.device_id)
                .count();
            if let Some((idx, _)) = devices
                .iter()
                .enumerate()
                .filter(|(_, &(vid, did, _))| vid == cand.vendor_id && did == cand.device_id)
                .nth(same_id_ordinal)
            {
                return Ok(idx);
            }
            Err(L0Error::InvalidArgument(format!(
                "render node `{}` (PCI {:04x}:{:04x}) has no matching Level Zero GPU",
                target.display(),
                cand.vendor_id,
                cand.device_id
            )))
        }
        GpuDeviceSelection::Auto => {
            let best = devices
                .iter()
                .enumerate()
                .max_by_key(|&(idx, &(vid, did, vram))| {
                    let is_intel = u8::from(vid == INTEL_VENDOR_ID);
                    let is_arc_dgpu = u8::from(intel_gpu_arch(vid, did).is_some());
                    (is_arc_dgpu, is_intel, vram, usize::MAX - idx)
                })
                .map_or(0, |(idx, _)| idx);
            Ok(best)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "xedeek_gpu_devsel_{}_{}_{}",
                std::process::id(),
                tag,
                n
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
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

    struct FakeDrmNode<'a> {
        name: &'a str,
        vendor: &'a str,
        device: &'a str,
        driver: Option<&'a str>,
        class: Option<&'a str>,
        vram: Option<&'a str>,
        pci_slot: Option<&'a str>,
    }

    fn write_drm_fixture(root: &Path, nodes: &[FakeDrmNode<'_>]) {
        for n in nodes {
            let dev = root.join(n.name).join("device");
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), n.vendor).unwrap();
            fs::write(dev.join("device"), n.device).unwrap();
            if let Some(cls) = n.class {
                fs::write(dev.join("class"), cls).unwrap();
            }
            if let Some(vram) = n.vram {
                fs::write(dev.join("lmem_total_bytes"), vram).unwrap();
            }
            if let Some(slot) = n.pci_slot {
                fs::write(dev.join("uevent"), format!("PCI_SLOT_NAME={slot}\n")).unwrap();
            }
            if let Some(drv) = n.driver {
                let drv_target = root.join("_drivers").join(drv);
                fs::create_dir_all(&drv_target).unwrap();
                symlink(&drv_target, dev.join("driver")).unwrap();
            }
        }
    }

    fn make_dev_key(vendor_id: u32, device_id: u32, vram_gib: u64) -> (u32, u32, u64) {
        (vendor_id, device_id, vram_gib * 1024 * 1024 * 1024)
    }

    #[test]
    fn device_selection_parses_auto_index_and_render_node_paths() {
        assert_eq!(
            GpuDeviceSelection::parse("auto").unwrap(),
            GpuDeviceSelection::Auto
        );
        assert_eq!(
            GpuDeviceSelection::parse("AUTO").unwrap(),
            GpuDeviceSelection::Auto
        );
        assert_eq!(
            GpuDeviceSelection::parse(" ").unwrap(),
            GpuDeviceSelection::Auto
        );
        assert_eq!(
            GpuDeviceSelection::parse("0").unwrap(),
            GpuDeviceSelection::Index(0)
        );
        assert_eq!(
            GpuDeviceSelection::parse("2").unwrap(),
            GpuDeviceSelection::Index(2)
        );
        assert_eq!(
            GpuDeviceSelection::parse("/dev/dri/renderD129").unwrap(),
            GpuDeviceSelection::RenderNode(PathBuf::from("/dev/dri/renderD129"))
        );
        assert_eq!(
            GpuDeviceSelection::parse("renderD128").unwrap(),
            GpuDeviceSelection::RenderNode(PathBuf::from("/dev/dri/renderD128"))
        );
        assert!(GpuDeviceSelection::parse("gpu0").is_err());
        assert!(GpuDeviceSelection::parse("/dev/dri/card0").is_err());
        assert!(GpuDeviceSelection::parse("/dev/dri/renderD").is_err());
        assert!(GpuDeviceSelection::parse("-1").is_err());
    }

    #[test]
    fn sysfs_enumeration_and_auto_mode_prefer_discrete_arc_over_igpu() {
        let dir = TempDirGuard::new("igpu_dgpu");
        write_drm_fixture(
            dir.path(),
            &[
                // Non-Intel GPU on renderD128 should be skipped.
                FakeDrmNode {
                    name: "renderD128",
                    vendor: "0x10de\n",
                    device: "0x2684\n",
                    driver: Some("nvidia"),
                    class: Some("0x030000\n"),
                    vram: None,
                    pci_slot: Some("0000:01:00.0"),
                },
                // Intel iGPU on renderD129 (bus 00, no dedicated VRAM).
                FakeDrmNode {
                    name: "renderD129",
                    vendor: "0x8086\n",
                    device: "0xa780\n",
                    driver: Some("i915"),
                    class: Some("0x030000\n"),
                    vram: None,
                    pci_slot: Some("0000:00:02.0"),
                },
                // Intel Arc A770 dGPU on renderD130 (xe driver, discrete).
                FakeDrmNode {
                    name: "renderD130",
                    vendor: "0x8086\n",
                    device: "0x56a0\n",
                    driver: Some("xe"),
                    class: Some("0x038000\n"),
                    vram: Some("17179869184\n"),
                    pci_slot: Some("0000:03:00.0"),
                },
            ],
        );

        let cands = enumerate_intel_drm_devices_in(dir.path(), Path::new("/dev/dri"));
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].node_name, "renderD129");
        assert!(!cands[0].is_discrete);
        assert_eq!(cands[1].node_name, "renderD130");
        assert!(cands[1].is_discrete && cands[1].arc_arch == Some("acm-g10"));

        // Auto prefers discrete Arc dGPU on renderD130 over iGPU on renderD129.
        let auto = select_intel_drm_device(&cands, &GpuDeviceSelection::Auto).unwrap();
        assert_eq!(auto.render_path, PathBuf::from("/dev/dri/renderD130"));

        // Explicit index selects iGPU (0) or dGPU (1); out-of-range (2) errors.
        let by_idx0 = select_intel_drm_device(&cands, &GpuDeviceSelection::Index(0)).unwrap();
        assert_eq!(by_idx0.node_name, "renderD129");
        let by_idx1 = select_intel_drm_device(&cands, &GpuDeviceSelection::Index(1)).unwrap();
        assert_eq!(by_idx1.node_name, "renderD130");
        assert!(select_intel_drm_device(&cands, &GpuDeviceSelection::Index(2)).is_err());

        // Explicit render node path selects exact node; unknown node errors.
        let by_path = select_intel_drm_device(
            &cands,
            &GpuDeviceSelection::RenderNode(PathBuf::from("/dev/dri/renderD129")),
        )
        .unwrap();
        assert_eq!(by_path.device_id, 0xa780);
        assert!(select_intel_drm_device(
            &cands,
            &GpuDeviceSelection::RenderNode(PathBuf::from("/dev/dri/renderD199")),
        )
        .is_err());
    }

    #[test]
    fn level_zero_selection_prefers_dgpu_in_auto_and_maps_index_and_render_node() {
        let dir = TempDirGuard::new("l0_select");
        write_drm_fixture(
            dir.path(),
            &[
                FakeDrmNode {
                    name: "renderD128",
                    vendor: "0x8086\n",
                    device: "0xa780\n",
                    driver: Some("i915"),
                    class: None,
                    vram: None,
                    pci_slot: Some("0000:00:02.0"),
                },
                FakeDrmNode {
                    name: "renderD129",
                    vendor: "0x8086\n",
                    device: "0xe20b\n",
                    driver: Some("xe"),
                    class: None,
                    vram: Some("12884901888\n"),
                    pci_slot: Some("0000:03:00.0"),
                },
            ],
        );
        let drm = enumerate_intel_drm_devices_in(dir.path(), Path::new("/dev/dri"));
        let l0_devs = [
            make_dev_key(0x8086, 0xa780, 4),  // iGPU at index 0
            make_dev_key(0x8086, 0xe20b, 12), // Arc B580 dGPU at index 1
        ];

        assert_eq!(
            select_level_zero_index(&l0_devs, &GpuDeviceSelection::Auto, &drm).unwrap(),
            1
        );
        assert_eq!(
            select_level_zero_index(&l0_devs, &GpuDeviceSelection::Index(0), &drm).unwrap(),
            0
        );
        assert_eq!(
            select_level_zero_index(
                &l0_devs,
                &GpuDeviceSelection::RenderNode(PathBuf::from("/dev/dri/renderD129")),
                &drm,
            )
            .unwrap(),
            1
        );
        assert!(select_level_zero_index(&l0_devs, &GpuDeviceSelection::Index(5), &drm).is_err());
    }
}
