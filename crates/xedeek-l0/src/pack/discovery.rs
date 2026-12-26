//! Deterministic 3-tier GPU kernel pack discovery.
//!
//! Priority order (strict, no silent fallback from Tier 1):
//! 1. `XEDEEK_KERNELS_DIR` environment override (`EnvOverride`)
//! 2. Embedded `XZFB` post-link trailer in `/proc/self/exe` (`EmbeddedSelf`)
//! 3. Local `./kernels/` development fallback (`DevFallback`)

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::pack::fat_binary::has_embedded_trailer;
use crate::pack::unit::{pack_filename_for_arch, DEFAULT_PACK_FILENAME, SPIRV_PACK_FILENAME};

/// Resolved source of compiled GPU kernels under the 3-tier discovery contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelSource {
    /// Tier 1: Explicit `XEDEEK_KERNELS_DIR` environment override (strict, never falls through).
    EnvOverride(PathBuf),
    /// Tier 2: Post-link `XZFB` trailer embedded in the running executable (`/proc/self/exe`).
    EmbeddedSelf(PathBuf),
    /// Tier 3: Local `./kernels/` development fallback (`xedeek_<arch>.zebin_pack` -> `xedeek_acm_g10.zebin_pack`).
    DevFallback(PathBuf),
}

impl KernelSource {
    /// Borrow the underlying filesystem path (override path, self executable, or dev `.zebin_pack`).
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::EnvOverride(p) | Self::EmbeddedSelf(p) | Self::DevFallback(p) => p,
        }
    }

    /// Consume this source and return its underlying path.
    #[must_use]
    pub fn into_path(self) -> PathBuf {
        match self {
            Self::EnvOverride(p) | Self::EmbeddedSelf(p) | Self::DevFallback(p) => p,
        }
    }
}

/// Resolve the kernel source using the default architecture (`acm-g10`).
#[must_use]
pub fn resolve_kernel_source() -> KernelSource {
    resolve_kernel_source_for_arch(None)
}

/// Resolve the kernel source for `arch` (e.g. `Some("bmg-g21")`), checking:
/// 1. `XEDEEK_KERNELS_DIR` (if set and non-empty),
/// 2. `/proc/self/exe` if it carries an `XZFB` trailer,
/// 3. `./kernels/xedeek_<arch>.zebin_pack` -> `./kernels/xedeek_acm_g10.zebin_pack`.
#[must_use]
pub fn resolve_kernel_source_for_arch(arch: Option<&str>) -> KernelSource {
    #[cfg(target_os = "linux")]
    let self_exe = Some(PathBuf::from("/proc/self/exe"));
    #[cfg(not(target_os = "linux"))]
    let self_exe = std::env::current_exe().ok();
    resolve_kernel_source_for_arch_with(
        arch,
        std::env::var_os("XEDEEK_KERNELS_DIR"),
        self_exe.as_deref(),
        None,
    )
}

/// Testable seam for [`resolve_kernel_source_for_arch`] with explicit injected inputs
/// (zero process-environment mutation).
#[must_use]
pub fn resolve_kernel_source_for_arch_with(
    arch: Option<&str>,
    env_override: Option<OsString>,
    self_exe: Option<&Path>,
    cwd: Option<&Path>,
) -> KernelSource {
    if let Some(dir) = env_override.filter(|d| !d.is_empty()) {
        return KernelSource::EnvOverride(PathBuf::from(dir));
    }

    if let Some(exe) = self_exe.filter(|p| has_embedded_trailer(p)) {
        return KernelSource::EmbeddedSelf(exe.to_path_buf());
    }

    let kernels_dir = cwd.unwrap_or_else(|| Path::new(".")).join("kernels");
    let arch_pack = arch.map(pack_filename_for_arch);
    let primary_name = arch_pack.as_deref().unwrap_or(DEFAULT_PACK_FILENAME);

    let primary = kernels_dir.join(primary_name);
    if primary.is_file() {
        return KernelSource::DevFallback(primary);
    }
    let spirv = kernels_dir.join(SPIRV_PACK_FILENAME);
    if spirv.is_file() {
        return KernelSource::DevFallback(spirv);
    }
    if primary_name != DEFAULT_PACK_FILENAME {
        let fallback = kernels_dir.join(DEFAULT_PACK_FILENAME);
        if fallback.is_file() {
            return KernelSource::DevFallback(fallback);
        }
    }
    KernelSource::DevFallback(primary)
}

/// Resolve the path to the active kernel pack, fat binary, or directory override.
#[must_use]
pub fn resolve_kernels_path() -> PathBuf {
    resolve_kernel_source().into_path()
}

/// Resolve the path to the active kernel pack, fat binary, or directory override for `arch`.
#[must_use]
pub fn resolve_kernels_path_for_arch(arch: Option<&str>) -> PathBuf {
    resolve_kernel_source_for_arch(arch).into_path()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::fat_binary::{FAT_BINARY_FOOTER_LEN, FAT_BINARY_MAGIC};
    use crate::pack::unit::BMG_G21_PACK_FILENAME;

    fn unique_test_root(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "xedeek_l0_disc_{name}_{}_{nanos}",
            std::process::id()
        ))
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create parent");
        std::fs::write(path, bytes).expect("write fixture");
    }

    fn write_stub_fat_binary(path: &Path) {
        let mut bytes = vec![0u8; 16 + FAT_BINARY_FOOTER_LEN];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[16..20].copy_from_slice(&FAT_BINARY_MAGIC);
        write_file(path, &bytes);
    }

    #[test]
    fn three_tier_priority_env_over_embedded_over_dev_fallback() {
        let root = unique_test_root("priority");
        let self_exe = root.join("bin/xedeek");
        let cwd = root.join("workspace");
        let dev_acm = cwd.join("kernels").join(DEFAULT_PACK_FILENAME);
        let dev_bmg = cwd.join("kernels").join(BMG_G21_PACK_FILENAME);

        write_stub_fat_binary(&self_exe);
        write_file(&dev_acm, b"acm");

        // Tier 1: XEDEEK_KERNELS_DIR wins over embedded trailer and ./kernels/.
        assert_eq!(
            resolve_kernel_source_for_arch_with(
                None,
                Some(OsString::from("/custom/override")),
                Some(&self_exe),
                Some(&cwd),
            ),
            KernelSource::EnvOverride(PathBuf::from("/custom/override"))
        );

        // Empty env falls through to Tier 2 (embedded XZFB trailer).
        assert_eq!(
            resolve_kernel_source_for_arch_with(
                Some("bmg-g21"),
                Some(OsString::new()),
                Some(&self_exe),
                Some(&cwd),
            ),
            KernelSource::EmbeddedSelf(self_exe.clone())
        );

        // Plain ELF without XZFB falls through to Tier 3 (./kernels/ dev fallback).
        write_file(&self_exe, b"\x7fELFplain-binary-without-trailer");
        assert_eq!(
            resolve_kernel_source_for_arch_with(Some("bmg-g21"), None, Some(&self_exe), Some(&cwd),),
            KernelSource::DevFallback(dev_acm.clone())
        );

        // Arch-specific pack in ./kernels/ wins over default acm-g10 pack.
        write_file(&dev_bmg, b"bmg");
        assert_eq!(
            resolve_kernel_source_for_arch_with(Some("bmg-g21"), None, Some(&self_exe), Some(&cwd),),
            KernelSource::DevFallback(dev_bmg)
        );
        assert_eq!(
            resolve_kernel_source_for_arch_with(Some("acm-g10"), None, Some(&self_exe), Some(&cwd),),
            KernelSource::DevFallback(dev_acm.clone())
        );

        // When no dev pack exists, returns expected ./kernels/ path for diagnostics.
        std::fs::remove_file(&dev_acm).expect("remove acm");
        assert_eq!(
            resolve_kernel_source_for_arch_with(None, None, Some(&self_exe), Some(&cwd)),
            KernelSource::DevFallback(dev_acm)
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
