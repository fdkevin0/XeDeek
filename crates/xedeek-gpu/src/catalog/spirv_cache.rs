//! Derived native `.zebin_pack` disk cache for SPIR-V JIT fallback.
//!
//! Cache path contract:
//! `$XDG_CACHE_HOME/xedeek/kernels/<abi_sha256_hex16>_<device_id:04x>_<driver_ver:08x>.zebin_pack`
//! (falling back to `$HOME/.cache/xedeek/kernels/...` when `XDG_CACHE_HOME` is unset or empty).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use crate::context::DeviceInfo;
use crate::unit::{KernelUnit, EXPECTED_KERNEL_ABI_SHA256};
use crate::zebin::ZebinBundle;
use crate::zebin_pack::{PackCompression, ZebinPack, ZebinPackEntry};

/// Architecture tag stamped inside a derived native cache pack for `info`.
///
/// Uses the canonical Intel GPU arch tag when known (e.g. `"acm-g10"`), or a bounded
/// `"pci-<device_id:04x>"` tag for unrecognized/future Xe GPUs.
#[must_use]
pub(crate) fn derived_cache_arch(info: &DeviceInfo) -> String {
    info.expected_device_arch()
        .map_or_else(|| format!("pci-{:04x}", info.device_id), str::to_owned)
}

/// Deterministic filename for a derived native `.zebin_pack` cache keyed by
/// `(abi_sha256, device_id, driver_version)`.
#[must_use]
pub(crate) fn derived_cache_filename(
    abi_sha256: &[u8; 32],
    device_id: u32,
    driver_version: u32,
) -> String {
    format!(
        "{}_{device_id:04x}_{driver_version:08x}.zebin_pack",
        xedeek_core::hex_encode(&abi_sha256[..8])
    )
}

/// Resolve the derived SPIR-V cache directory from injected `XDG_CACHE_HOME` and `HOME` values.
#[must_use]
pub(crate) fn resolve_derived_cache_dir_with(
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(xdg) = xdg_cache_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("xedeek").join("kernels"));
    }
    home.filter(|v| !v.is_empty()).map(|h| {
        PathBuf::from(h)
            .join(".cache")
            .join("xedeek")
            .join("kernels")
    })
}

/// Resolve the full derived native cache file path from injected environment inputs
/// (testable seam with zero process-environment mutation).
#[must_use]
pub(crate) fn resolve_derived_cache_path_with(
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
    abi_sha256: &[u8; 32],
    device_id: u32,
    driver_version: u32,
) -> Option<PathBuf> {
    resolve_derived_cache_dir_with(xdg_cache_home, home).map(|dir| {
        dir.join(derived_cache_filename(
            abi_sha256,
            device_id,
            driver_version,
        ))
    })
}

/// Resolve the default derived native cache file path for `info` using `XDG_CACHE_HOME` / `HOME`.
#[must_use]
pub(crate) fn resolve_derived_cache_path(info: &DeviceInfo) -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CACHE_HOME");
    let home = std::env::var_os("HOME");
    resolve_derived_cache_path_with(
        xdg.as_deref(),
        home.as_deref(),
        &EXPECTED_KERNEL_ABI_SHA256,
        info.device_id,
        info.driver_version,
    )
}

/// Resolve the derived native cache file path inside an explicit cache directory override.
#[must_use]
pub fn derived_cache_path_in_dir(cache_dir: &Path, info: &DeviceInfo) -> PathBuf {
    cache_dir.join(derived_cache_filename(
        &EXPECTED_KERNEL_ABI_SHA256,
        info.device_id,
        info.driver_version,
    ))
}

/// Load a previously persisted derived native cache, strictly verifying `EXPECTED_KERNEL_ABI_SHA256`,
/// SHA-256 payload integrity, and `expected_arch`.
///
/// Missing, unreadable, corrupt, or ABI-mismatched cache files return an empty map so the caller
/// transparently rebuilds from SPIR-V IL.
pub(crate) fn load_derived_cache(
    cache_path: &Path,
    expected_arch: &str,
) -> BTreeMap<KernelUnit, ZebinBundle> {
    let Ok(pack) = ZebinPack::from_file(cache_path) else {
        return BTreeMap::new();
    };
    if pack.device_arch() != expected_arch {
        return BTreeMap::new();
    }
    pack.into_entries()
        .into_iter()
        .map(|entry| (entry.unit, entry.bundle))
        .collect()
}

/// Atomically persist `units` as an uncompressed `XZBP` v2 derived native cache pack.
///
/// Best-effort: silently ignores filesystem errors (for example, read-only cache directories)
/// so inference still succeeds after JIT compilation.
pub(crate) fn persist_derived_cache(
    cache_path: &Path,
    cache_arch: &str,
    units: &BTreeMap<KernelUnit, ZebinBundle>,
) {
    if units.is_empty() {
        return;
    }
    let entries: Vec<ZebinPackEntry> = units
        .iter()
        .map(|(&unit, bundle)| ZebinPackEntry {
            unit,
            bundle: bundle.clone(),
        })
        .collect();
    let Ok(pack) = ZebinPack::new(cache_arch, entries) else {
        return;
    };
    if let Some(parent) = cache_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let _ = pack.write_to_file_with_compression(cache_path, PackCompression::None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zebin::{ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZebinBlob};

    fn sample_device_info(device_id: u32, driver_version: u32) -> DeviceInfo {
        DeviceInfo {
            name: "Synthetic Intel Xe".into(),
            vendor_id: 0x8086,
            device_id,
            driver_version,
            total_vram_bytes: 0,
            max_mem_alloc_size: 0,
            total_eus: 0,
            core_clock_mhz: 0,
            timer_resolution: 0,
            kernel_timestamp_valid_bits: 0,
        }
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "xedeek_l0_cache_{label}_{}_{nanos}",
            std::process::id()
        ))
    }

    fn synthetic_bundle() -> ZebinBundle {
        ZebinBundle {
            blobs: vec![ZebinBlob {
                bytes: b"\x7fELF\x02\x01\x01\x00cached".to_vec(),
                ze_info: ZeInfo {
                    version: "1.74".into(),
                    kernels: vec![ZeKernelInfo {
                        name: "cached_kernel".into(),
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
        }
    }

    #[test]
    fn derived_cache_path_uses_xdg_or_home_and_keys_abi_device_driver() {
        let abi = [0xab; 32];
        let expected_name = "abababababababab_56a0_01039f1e.zebin_pack";
        assert_eq!(
            derived_cache_filename(&abi, 0x56a0, 0x0103_9f1e),
            expected_name
        );

        let xdg_path = resolve_derived_cache_path_with(
            Some(OsStr::new("/tmp/xdg-cache")),
            Some(OsStr::new("/home/alice")),
            &abi,
            0x56a0,
            0x0103_9f1e,
        );
        assert_eq!(
            xdg_path,
            Some(PathBuf::from("/tmp/xdg-cache/xedeek/kernels").join(expected_name))
        );

        let home_fallback = resolve_derived_cache_path_with(
            Some(OsStr::new("")),
            Some(OsStr::new("/home/alice")),
            &abi,
            0x56a0,
            0x0103_9f1e,
        );
        assert_eq!(
            home_fallback,
            Some(PathBuf::from("/home/alice/.cache/xedeek/kernels").join(expected_name))
        );

        assert_eq!(
            resolve_derived_cache_path_with(None, None, &abi, 0x56a0, 0x0103_9f1e),
            None
        );
        assert_eq!(
            derived_cache_arch(&sample_device_info(0x56a0, 1)),
            "acm-g10"
        );
        assert_eq!(
            derived_cache_arch(&sample_device_info(0xe299, 1)),
            "pci-e299"
        );
    }

    #[test]
    fn derived_cache_roundtrip_and_invalidates_on_abi_or_arch_mismatch() {
        let root = unique_temp_dir("abi_inv");
        let cache_path = root.join("derived.zebin_pack");
        let mut units = BTreeMap::new();
        units.insert(KernelUnit::NormsRope, synthetic_bundle());

        persist_derived_cache(&cache_path, "acm-g10", &units);
        let loaded = load_derived_cache(&cache_path, "acm-g10");
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains_key(&KernelUnit::NormsRope));

        // Different arch tag invalidates cache cleanly.
        assert!(load_derived_cache(&cache_path, "bmg-g21").is_empty());

        // ABI SHA-256 mismatch invalidates cache cleanly.
        let mut raw = fs::read(&cache_path).expect("read derived cache");
        raw[40] ^= 0x01;
        fs::write(&cache_path, &raw).expect("write drifted cache");
        assert!(load_derived_cache(&cache_path, "acm-g10").is_empty());

        // Missing file returns empty map cleanly.
        assert!(load_derived_cache(&root.join("missing.zebin_pack"), "acm-g10").is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
