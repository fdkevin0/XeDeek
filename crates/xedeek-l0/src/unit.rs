//! Logical compilation unit identifiers and kernel-pack path discovery.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Default pack filename probed inside a kernels directory (re-exported from `xedeek-core`).
pub use xedeek_core::KERNEL_PACK_FILENAME as DEFAULT_PACK_FILENAME;

/// Standalone `.zebin_pack` filename for Intel Arc Battlemage (`bmg-g21`, e.g. B580 / B570).
pub const BMG_G21_PACK_FILENAME: &str = "xedeek_bmg_g21.zebin_pack";

/// Formats the canonical `.zebin_pack` filename for an `ocloc` architecture tag
/// (e.g. `"acm-g10"` -> `"xedeek_acm_g10.zebin_pack"`, `"bmg-g21"` -> `"xedeek_bmg_g21.zebin_pack"`).
#[must_use]
pub fn pack_filename_for_arch(arch: &str) -> String {
    format!("xedeek_{}.zebin_pack", arch.replace('-', "_"))
}

/// Compilation unit identifier for the compiled `.o` `.zebin` bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelUnit {
    /// Hyper-Connections (HC/DHC), MoE router, QSA indexer, and PLE kernels.
    HcQsaPle,
    /// Gated DeltaNet conv1d, recurrent, chunked prefill, and replay kernels.
    GatedDeltanet,
    /// Head-dim=256 GQA attention, QK-norm/Partial-RoPE, and paged KV scatter/gather kernels.
    GqaRope,
    /// W4A16 GEMV/DPAS linear and fused gate-up SiLU kernels.
    W4a16Gemv,
    /// W3A16 MoE expert gate-up and down-projection kernels.
    MoeW3a16,
    /// W4A16 MoE expert gate-up, down-projection, and hot-pack kernels.
    MoeW4a16,
    /// RMSNorm, residual add, and Eagle3 norm-concat kernels.
    NormsRope,
    /// Embedding lookup, FP16/FP32 conversion, argmax, and Q8 LM-head kernels.
    EmbedSample,
    /// DFlash2 speculative draft model kernels.
    Dflash2,
    /// Flash decoding / XMX prefill attention kernels.
    FlashAttn,
    /// Sliding-window and relative-bias attention decode/verify kernels.
    SwaAttn,
    /// Looped-depth transformer auxiliary ops and MTP drafter kernels.
    LoopOps,
    /// Native lossless NVFP4_G16 dense linear and MoE expert kernels.
    Nvfp4,
    /// Native lossless MXFP4_G32 MoE expert and GptOss router kernels.
    Mxfp4,
    /// Head-dim=64 GQA attention with SWA ring buffer, learned sinks, and FP16 bias/pad epilogues.
    Gqa64Sink,
    /// Multi-Head Latent Attention (MLA) compressed KV, absorbed decode, XMX prefill, and `noaux_tc` router.
    Mla,
}

impl KernelUnit {
    /// The 9 required `.o` kernel units (excludes optional `dflash2`/`flash_attn`/`swa_attn`/`loop_ops`/`mxfp4`/`gqa64_sink`/`mla`).
    pub const REQUIRED: [KernelUnit; 9] = [
        Self::HcQsaPle,
        Self::GatedDeltanet,
        Self::GqaRope,
        Self::W4a16Gemv,
        Self::MoeW3a16,
        Self::MoeW4a16,
        Self::NormsRope,
        Self::EmbedSample,
        Self::Nvfp4,
    ];

    /// All 16 supported kernel units (9 core + `Dflash2` + `FlashAttn` + `SwaAttn` + `LoopOps` + `Mxfp4` + `Gqa64Sink` + `Mla`).
    pub const ALL: [KernelUnit; 16] = [
        Self::HcQsaPle,
        Self::GatedDeltanet,
        Self::GqaRope,
        Self::W4a16Gemv,
        Self::MoeW3a16,
        Self::MoeW4a16,
        Self::NormsRope,
        Self::EmbedSample,
        Self::Dflash2,
        Self::FlashAttn,
        Self::SwaAttn,
        Self::LoopOps,
        Self::Nvfp4,
        Self::Mxfp4,
        Self::Gqa64Sink,
        Self::Mla,
    ];

    /// Compiled object filename for unit extraction from CMake object outputs.
    #[inline]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::HcQsaPle => "esimd_hc_qsa_ple.cpp.o",
            Self::GatedDeltanet => "esimd_gated_deltanet.cpp.o",
            Self::GqaRope => "esimd_gqa_rope.cpp.o",
            Self::W4a16Gemv => "esimd_w4a16_gemv.cpp.o",
            Self::MoeW3a16 => "esimd_moe_w3a16.cpp.o",
            Self::MoeW4a16 => "esimd_moe_w4a16.cpp.o",
            Self::NormsRope => "esimd_norms_rope.cpp.o",
            Self::EmbedSample => "sycl_embed_sample.cpp.o",
            Self::Dflash2 => "esimd_dflash2.cpp.o",
            Self::FlashAttn => "esimd_flash_attn.cpp.o",
            Self::SwaAttn => "esimd_swa_attn.cpp.o",
            Self::LoopOps => "esimd_loop_ops.cpp.o",
            Self::Nvfp4 => "esimd_nvfp4.cpp.o",
            Self::Mxfp4 => "esimd_mxfp4.cpp.o",
            Self::Gqa64Sink => "esimd_gqa64_sink.cpp.o",
            Self::Mla => "esimd_mla.cpp.o",
        }
    }

    /// Stable numeric ID encoded in `.zebin_pack` (`XZBP`) unit headers.
    #[inline]
    pub const fn id(self) -> u32 {
        match self {
            Self::HcQsaPle => 0,
            Self::GatedDeltanet => 1,
            Self::GqaRope => 2,
            Self::W4a16Gemv => 3,
            Self::MoeW3a16 => 4,
            Self::MoeW4a16 => 5,
            Self::NormsRope => 6,
            Self::EmbedSample => 7,
            Self::Dflash2 => 8,
            Self::FlashAttn => 9,
            Self::SwaAttn => 10,
            Self::LoopOps => 11,
            Self::Nvfp4 => 12,
            Self::Mxfp4 => 13,
            Self::Gqa64Sink => 14,
            Self::Mla => 15,
        }
    }

    /// Decode a [`KernelUnit`] from its `.zebin_pack` numeric ID.
    #[inline]
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::HcQsaPle),
            1 => Some(Self::GatedDeltanet),
            2 => Some(Self::GqaRope),
            3 => Some(Self::W4a16Gemv),
            4 => Some(Self::MoeW3a16),
            5 => Some(Self::MoeW4a16),
            6 => Some(Self::NormsRope),
            7 => Some(Self::EmbedSample),
            8 => Some(Self::Dflash2),
            9 => Some(Self::FlashAttn),
            10 => Some(Self::SwaAttn),
            11 => Some(Self::LoopOps),
            12 => Some(Self::Nvfp4),
            13 => Some(Self::Mxfp4),
            14 => Some(Self::Gqa64Sink),
            15 => Some(Self::Mla),
            _ => None,
        }
    }
}

/// Resolve the path to `xedeek_acm_g10.zebin_pack` (or directory override).
///
/// Resolution order:
/// 1. `XEDEEK_KERNELS_DIR` environment variable (if set and non-empty).
/// 2. `<exe_dir>/xedeek_<arch>.zebin_pack` or `<exe_dir>/kernels/xedeek_<arch>.zebin_pack`.
/// 3. `<exe_dir>/../share/xedeek/kernels/xedeek_<arch>.zebin_pack`.
/// 4. `$XDG_DATA_HOME/xedeek/kernels/xedeek_<arch>.zebin_pack`
///    (fallback `~/.local/share/xedeek/kernels/xedeek_<arch>.zebin_pack`).
/// 5. Repo and CWD fallbacks (`<exe_dir>/../../kernels/...`, `./kernels/...`, `../kernels/...`,
///    `../../kernels/...`).
pub fn resolve_kernels_path() -> PathBuf {
    resolve_kernels_path_for_arch(None)
}

/// Resolve the path to the `.zebin_pack` matching `arch` (e.g. `Some("bmg-g21")` for Intel Arc
/// Battlemage B580), falling back to [`DEFAULT_PACK_FILENAME`] (`xedeek_acm_g10.zebin_pack`).
pub fn resolve_kernels_path_for_arch(arch: Option<&str>) -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let data_dir = resolve_xdg_data_dir_with(
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    );
    resolve_kernels_path_for_arch_with(
        arch,
        std::env::var_os("XEDEEK_KERNELS_DIR"),
        exe_dir.as_deref(),
        data_dir.as_deref(),
    )
}

/// Testable seam for [`resolve_kernels_path`] using explicit `env_override`, `exe_dir`, and
/// XDG `data_dir` (`$XDG_DATA_HOME/xedeek` or `~/.local/share/xedeek`).
#[must_use]
pub fn resolve_kernels_path_with(
    env_override: Option<OsString>,
    exe_dir: Option<&Path>,
    data_dir: Option<&Path>,
) -> PathBuf {
    resolve_kernels_path_for_arch_in(None, env_override, exe_dir, data_dir, None)
}

/// Testable seam for [`resolve_kernels_path_for_arch`] with explicit `arch`, `env_override`,
/// `exe_dir`, and XDG `data_dir`.
#[must_use]
pub fn resolve_kernels_path_for_arch_with(
    arch: Option<&str>,
    env_override: Option<OsString>,
    exe_dir: Option<&Path>,
    data_dir: Option<&Path>,
) -> PathBuf {
    resolve_kernels_path_for_arch_in(arch, env_override, exe_dir, data_dir, None)
}

#[cfg(test)]
pub(crate) fn resolve_kernels_path_in(
    env_override: Option<OsString>,
    exe_dir: Option<&Path>,
    data_dir: Option<&Path>,
    base_dir: Option<&Path>,
) -> PathBuf {
    resolve_kernels_path_for_arch_in(None, env_override, exe_dir, data_dir, base_dir)
}

pub(crate) fn resolve_kernels_path_for_arch_in(
    arch: Option<&str>,
    env_override: Option<OsString>,
    exe_dir: Option<&Path>,
    data_dir: Option<&Path>,
    base_dir: Option<&Path>,
) -> PathBuf {
    // 1. Explicit XEDEEK_KERNELS_DIR override.
    if let Some(dir) = env_override.filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }

    let arch_pack = arch.map(pack_filename_for_arch);
    let primary_name = arch_pack.as_deref().unwrap_or(DEFAULT_PACK_FILENAME);
    let filenames: &[&str] = if primary_name == DEFAULT_PACK_FILENAME {
        &[DEFAULT_PACK_FILENAME]
    } else {
        &[primary_name, DEFAULT_PACK_FILENAME]
    };

    for &pack_name in filenames {
        if let Some(exe_dir) = exe_dir {
            // 2. Sibling next to binary or in <exe_dir>/kernels/.
            for candidate in [
                exe_dir.join(pack_name),
                exe_dir.join("kernels").join(pack_name),
            ] {
                if candidate.exists() {
                    return candidate;
                }
            }
            // 3. FHS install layout: <prefix>/bin/xedeek -> <prefix>/share/xedeek/kernels/.
            let share_candidate = exe_dir.join("../share/xedeek/kernels").join(pack_name);
            if share_candidate.exists() {
                return share_candidate;
            }
        }

        // 4. XDG data dir: $XDG_DATA_HOME/xedeek/kernels/ or ~/.local/share/xedeek/kernels/.
        if let Some(data_dir) = data_dir {
            let xdg_candidate = data_dir.join("kernels").join(pack_name);
            if xdg_candidate.exists() {
                return xdg_candidate;
            }
        }

        // 5. Dev repo / CWD fallbacks.
        if let Some(exe_dir) = exe_dir {
            let repo_from_exe = exe_dir.join("../../kernels").join(pack_name);
            if repo_from_exe.exists() {
                return repo_from_exe;
            }
        }
        let cwd = base_dir.unwrap_or_else(|| Path::new("."));
        for rel in ["kernels", "../kernels", "../../kernels"] {
            let candidate = cwd.join(rel).join(pack_name);
            if candidate.exists() {
                return candidate;
            }
        }
    }

    let cwd = base_dir.unwrap_or_else(|| Path::new("."));
    cwd.join("kernels").join(primary_name)
}

fn resolve_xdg_data_dir_with(
    xdg_data_home: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let has_xdg = xdg_data_home.is_some_and(|v| !v.is_empty() && Path::new(v).is_absolute());
    let has_home = home.is_some_and(|v| !v.is_empty());
    if !has_xdg && !has_home {
        return None;
    }
    let xdg = xedeek_core::XdgPaths::resolve_with(
        |key| match key {
            "XDG_DATA_HOME" => xdg_data_home.map(OsString::from),
            "HOME" => home.map(OsString::from),
            _ => None,
        },
        None,
    );
    Some(xdg.data_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_root(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("xedeek_l0_{name}_{}_{nanos}", std::process::id()))
    }

    fn write_pack(path: &Path) {
        std::fs::create_dir_all(path.parent().expect("pack parent")).expect("create pack dir");
        std::fs::write(path, b"pack").expect("write pack");
    }

    #[test]
    fn resolve_kernels_path_follows_full_priority_order() {
        let root = unique_test_root("priority");
        let exe_dir = root.join("prefix/bin");
        let data_dir = root.join("xdg_data/xedeek");
        let cwd = root.join("workspace/crates/app");

        let p_exe_direct = exe_dir.join(DEFAULT_PACK_FILENAME);
        let p_exe_kernels = exe_dir.join("kernels").join(DEFAULT_PACK_FILENAME);
        let p_share = exe_dir
            .join("../share/xedeek/kernels")
            .join(DEFAULT_PACK_FILENAME);
        let p_xdg = data_dir.join("kernels").join(DEFAULT_PACK_FILENAME);
        let p_exe_repo = exe_dir.join("../../kernels").join(DEFAULT_PACK_FILENAME);
        let p_cwd_kernels = cwd.join("kernels").join(DEFAULT_PACK_FILENAME);
        let p_cwd_up2 = cwd.join("../../kernels").join(DEFAULT_PACK_FILENAME);

        write_pack(&p_exe_direct);
        write_pack(&p_exe_kernels);
        write_pack(&p_share);
        write_pack(&p_xdg);
        write_pack(&p_exe_repo);
        write_pack(&p_cwd_kernels);
        write_pack(&p_cwd_up2);

        // 1. XEDEEK_KERNELS_DIR wins over everything.
        assert_eq!(
            resolve_kernels_path_in(
                Some(OsString::from("/custom/pack")),
                Some(&exe_dir),
                Some(&data_dir),
                Some(&cwd),
            ),
            PathBuf::from("/custom/pack")
        );

        // 2a. Empty env falls through to <exe_dir>/xedeek_acm_g10.zebin_pack.
        assert_eq!(
            resolve_kernels_path_in(
                Some(OsString::new()),
                Some(&exe_dir),
                Some(&data_dir),
                Some(&cwd),
            ),
            p_exe_direct
        );

        // 2b. <exe_dir>/kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_exe_direct).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_exe_kernels
        );

        // 3. <exe_dir>/../share/xedeek/kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_exe_kernels).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_share
        );

        // 4. $XDG_DATA_HOME/xedeek/kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_share).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_xdg
        );

        // 5a. <exe_dir>/../../kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_xdg).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_exe_repo
        );

        // 5b. ./kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_exe_repo).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_cwd_kernels
        );

        // 5c. ../../kernels/xedeek_acm_g10.zebin_pack.
        std::fs::remove_file(&p_cwd_kernels).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_cwd_up2
        );

        // Fallback when none exist.
        std::fs::remove_file(&p_cwd_up2).unwrap();
        assert_eq!(
            resolve_kernels_path_in(None, Some(&exe_dir), Some(&data_dir), Some(&cwd)),
            p_cwd_kernels
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_kernels_path_with_public_seam_finds_xdg_data_dir() {
        let root = unique_test_root("public_seam");
        let exe_dir = root.join("empty_bin");
        let data_dir = root.join("xdg_data/xedeek");
        let p_xdg = data_dir.join("kernels").join(DEFAULT_PACK_FILENAME);
        std::fs::create_dir_all(&exe_dir).unwrap();
        write_pack(&p_xdg);

        assert_eq!(
            resolve_kernels_path_with(None, Some(&exe_dir), Some(&data_dir)),
            p_xdg
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_xdg_data_dir_with_respects_xdg_and_home_fallbacks() {
        use std::ffi::OsStr;
        assert_eq!(
            resolve_xdg_data_dir_with(
                Some(OsStr::new("/var/share")),
                Some(OsStr::new("/home/alice")),
            ),
            Some(PathBuf::from("/var/share/xedeek"))
        );
        assert_eq!(
            resolve_xdg_data_dir_with(
                Some(OsStr::new("relative/share")),
                Some(OsStr::new("/home/alice")),
            ),
            Some(PathBuf::from("/home/alice/.local/share/xedeek"))
        );
        assert_eq!(
            resolve_xdg_data_dir_with(None, Some(OsStr::new("/home/alice"))),
            Some(PathBuf::from("/home/alice/.local/share/xedeek"))
        );
        assert_eq!(resolve_xdg_data_dir_with(None, None), None);
    }

    #[test]
    fn resolve_kernels_path_for_arch_prefers_bmg_g21_and_falls_back_to_acm_g10() {
        assert_eq!(pack_filename_for_arch("acm-g10"), DEFAULT_PACK_FILENAME);
        assert_eq!(pack_filename_for_arch("bmg-g21"), BMG_G21_PACK_FILENAME);

        let root = unique_test_root("bmg_arch");
        let exe_dir = root.join("bin");
        let kdir = exe_dir.join("kernels");
        let p_acm = kdir.join(DEFAULT_PACK_FILENAME);
        let p_bmg = kdir.join(BMG_G21_PACK_FILENAME);
        write_pack(&p_acm);

        // Fallback to acm-g10 when only acm-g10 pack exists.
        assert_eq!(
            resolve_kernels_path_for_arch_in(
                Some("bmg-g21"),
                None,
                Some(&exe_dir),
                None,
                Some(&root)
            ),
            p_acm
        );
        // Once bmg-g21 pack exists, bmg-g21 selects it while acm-g10 keeps acm-g10.
        write_pack(&p_bmg);
        assert_eq!(
            resolve_kernels_path_for_arch_in(
                Some("bmg-g21"),
                None,
                Some(&exe_dir),
                None,
                Some(&root)
            ),
            p_bmg
        );
        assert_eq!(
            resolve_kernels_path_for_arch_in(
                Some("acm-g10"),
                None,
                Some(&exe_dir),
                None,
                Some(&root)
            ),
            p_acm
        );
        // resolve_pack_path_for_arch upgrades default acm-g10 path to sibling bmg-g21 pack.
        assert_eq!(
            crate::zebin_pack::resolve_pack_path_for_arch(&kdir, Some("bmg-g21")),
            Some(p_bmg.clone())
        );
        assert_eq!(
            crate::zebin_pack::resolve_pack_path_for_arch(&p_acm, Some("bmg-g21")),
            Some(p_bmg)
        );
        assert_eq!(
            crate::zebin_pack::resolve_pack_path_for_arch(&p_acm, Some("acm-g10")),
            Some(p_acm)
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
