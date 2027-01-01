//! Curated model short-alias catalog and hardware-aware recommendations for
//! `xedeek pull`, `xedeek run`, and `xedeek models --recommend`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use xedeek_core::ModelRegistry;
use xedeek_sys::{CalibrationStore, XdgPaths};

use crate::calibrate::probe_sysfs_vram_and_driver;

const INTEL_VENDOR_ID: u32 = 0x8086;
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Verified curated model entry grounded in `benchmarks/matrix.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuratedModel {
    /// Primary short alias accepted by `xedeek run`, `xedeek pull`, and `xedeek models --recommend`.
    pub alias: &'static str,
    /// Additional accepted aliases (e.g. full benchmark matrix keys).
    pub extra_aliases: &'static [&'static str],
    /// Human-readable model display name.
    pub display_name: &'static str,
    /// Canonical HuggingFace repository identifier.
    pub hf_repo: &'static str,
    /// Checkpoint quantization tier (e.g. `W3_GU_W4_DN`, `W4A16_G128`, `MXFP4_G32`).
    pub quant: &'static str,
    /// Minimum GPU VRAM (GiB) required to run this model smoothly.
    pub min_vram_gib: u32,
    /// Minimum host RAM (GiB) required (including cold MoE expert offload where applicable).
    pub min_ram_gib: u32,
    /// Verified peak VRAM footprint (GiB) on Intel Arc A770 16GB.
    pub peak_vram_gib: f64,
    /// Recommended context ceiling on an 8 GiB VRAM GPU (`0` if unsupported on 8 GiB).
    pub ctx_8g: usize,
    /// Recommended context ceiling on a 16 GiB VRAM GPU.
    pub ctx_16g: usize,
    /// Recommended context ceiling on >=24 GiB VRAM (or >=128 GiB host RAM for tiered KV).
    pub ctx_high: usize,
    /// Short capability note.
    pub summary: &'static str,
}

/// Authoritative curated short-alias table (all repo IDs verified in `benchmarks/matrix.json`).
pub const CURATED_MODELS: &[CuratedModel] = &[
    CuratedModel {
        alias: "nemotron-3.5-lightning",
        extra_aliases: &["nemotron-3.5-lightning-nvfp4", "nemotron-3.5-30b"],
        display_name: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
        hf_repo: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        quant: "NVFP4_G16+FP8_E4M3",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 15.43,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 32_768,
        summary:
            "Hybrid Mamba-2 + ReLU2 MoE (94.0 tok/s d0 / 89.1 tok/s d16k, 114/128 experts hot, native NVFP4+FP8)",
    },
    CuratedModel {
        alias: "qwen4-35b",
        extra_aliases: &["qwen4-35b-a3b"],
        display_name: "Qwen4-35B-A3B",
        hf_repo: "nvidia/Qwen4-35B-A3B-FP4-Local",
        quant: "NVFP4_G16+MXFP8_G32",
        min_vram_gib: 16,
        min_ram_gib: 32,
        peak_vram_gib: 15.41,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 32_768,
        summary:
            "Official NVIDIA ModelOpt QAD 35B MoE (45.9/48.9 tok/s Pure/MTP, 11.4s load, native NVFP4+MXFP8)",
    },
    CuratedModel {
        alias: "nemochonk-nano",
        extra_aliases: &["nemochonk-nano-95b"],
        display_name: "NemoChonk-Nano-95B",
        hf_repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        quant: "MXFP4_G32",
        min_vram_gib: 16,
        min_ram_gib: 64,
        peak_vram_gib: 15.0,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 65_536,
        summary: "95B MoE hybrid GPU+CPU with DSA long-context + MTP",
    },
    CuratedModel {
        alias: "glm-4.7-flash",
        extra_aliases: &[],
        display_name: "GLM-4.7-Flash",
        hf_repo: "Intel/GLM-4.7-Flash-int4-AutoRound",
        quant: "W4A16+F16",
        min_vram_gib: 16,
        min_ram_gib: 32,
        peak_vram_gib: 15.23,
        ctx_8g: 0,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "MLA MoE with compact KV cache (61.3 tok/s native W4A16+F16 on A770)",
    },
    CuratedModel {
        alias: "gpt-oss-20b",
        extra_aliases: &[],
        display_name: "gpt-oss-20b",
        hf_repo: "openai/gpt-oss-20b",
        quant: "MXFP4_G32+F16",
        min_vram_gib: 12,
        min_ram_gib: 24,
        peak_vram_gib: 11.99,
        ctx_8g: 0,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "Native MXFP4+F16 20B MoE (80.4 tok/s, 12.0 GiB VRAM)",
    },
    CuratedModel {
        alias: "qwen3.8-flash-next",
        extra_aliases: &["qwen3.8-flash-next-w3guw4dn"],
        display_name: "Qwen3.8-Flash-Next (180B W3/W4)",
        hf_repo: "fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound",
        quant: "W3_GU_W4_DN",
        min_vram_gib: 16,
        min_ram_gib: 80,
        peak_vram_gib: 15.26,
        ctx_8g: 0,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "180B MoE hybrid GPU+AVX-512/AVX2 CPU offload (native W3/W4, 6/6 qualify)",
    },
    CuratedModel {
        alias: "qwen3-coder-30b",
        extra_aliases: &["qwen3-coder-30b-a3b"],
        display_name: "Qwen3-Coder-30B-A3B",
        hf_repo: "Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound",
        quant: "W4A16_G128",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 15.36,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 32_768,
        summary: "30B coding MoE (139.5 tok/s on A770)",
    },
    CuratedModel {
        alias: "qwen3.5-35b",
        extra_aliases: &["qwen3.5-35b-a3b"],
        display_name: "Qwen3.5-35B-A3B",
        hf_repo: "Intel/Qwen3.5-35B-A3B-int4-AutoRound",
        quant: "W4A16_G128",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 15.48,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 32_768,
        summary: "35B hybrid GDN MoE (114.1 tok/s on A770)",
    },
    CuratedModel {
        alias: "qwen3-30b",
        extra_aliases: &["qwen3-30b-a3b"],
        display_name: "Qwen3-30B-A3B",
        hf_repo: "Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound",
        quant: "W4A16_G128",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 15.36,
        ctx_8g: 0,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "30B MoE general assistant (136.6 tok/s d0 / 111.6 tok/s d4k on A770)",
    },
    CuratedModel {
        alias: "qwen3.5-27b",
        extra_aliases: &[],
        display_name: "Qwen3.5-27B",
        hf_repo: "Intel/Qwen3.5-27B-int4-AutoRound",
        quant: "W4A16_G128",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 15.35,
        ctx_8g: 0,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "27B dense GDN (23.9 tok/s native W4A16+F16, 6/6 qualify)",
    },
    CuratedModel {
        alias: "inkling-2-mini",
        extra_aliases: &[],
        display_name: "Inkling-2-Mini",
        hf_repo: "thinkingmachines/Inkling-2-Mini",
        quant: "NVFP4_G16+MXFP8",
        min_vram_gib: 16,
        min_ram_gib: 24,
        peak_vram_gib: 14.19,
        ctx_8g: 0,
        ctx_16g: 16_384,
        ctx_high: 32_768,
        summary: "Native NVFP4+MXFP8 checkpoint (55.0 tok/s, 14.2 GiB VRAM, 6/6 qualify)",
    },
    CuratedModel {
        alias: "qwen3-8b",
        extra_aliases: &[],
        display_name: "Qwen3-8B",
        hf_repo: "Intel/Qwen3-8B-int4-AutoRound",
        quant: "W4A16_G128",
        min_vram_gib: 8,
        min_ram_gib: 16,
        peak_vram_gib: 5.71,
        ctx_8g: 16_384,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "Compact 8B dense (73.7 tok/s, 5.7 GiB VRAM, 3996 tok/s pp512)",
    },
    CuratedModel {
        alias: "llama-3.1-8b",
        extra_aliases: &["meta-llama-3.1-8b"],
        display_name: "Llama-3.1-8B-Instruct",
        hf_repo: "OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc",
        quant: "W4A16_G128",
        min_vram_gib: 8,
        min_ram_gib: 16,
        peak_vram_gib: 5.42,
        ctx_8g: 16_384,
        ctx_16g: 32_768,
        ctx_high: 65_536,
        summary: "Compact 8B Instruct (77.3 tok/s, 5.4 GiB VRAM, 3983 tok/s pp512)",
    },
];

/// Resolves a curated short alias (case-insensitively) to its canonical [`CuratedModel`].
#[must_use]
pub fn resolve_curated_alias(name: &str) -> Option<&'static CuratedModel> {
    let needle = name.trim();
    if needle.is_empty() {
        return None;
    }
    CURATED_MODELS.iter().find(|entry| {
        entry.alias.eq_ignore_ascii_case(needle)
            || entry
                .extra_aliases
                .iter()
                .any(|alt| alt.eq_ignore_ascii_case(needle))
    })
}

/// Checks whether any alias of `entry` is already registered in `registry`, returning the
/// registered model key if found.
#[must_use]
pub fn find_registered_for_curated<'a>(
    entry: &CuratedModel,
    registry: &'a ModelRegistry,
) -> Option<&'a str> {
    if let Some((key, _)) = registry.iter().find(|(k, _)| *k == entry.alias) {
        return Some(key);
    }
    for alt in entry.extra_aliases {
        if let Some((key, _)) = registry.iter().find(|(k, _)| *k == *alt) {
            return Some(key);
        }
    }
    None
}

/// Detected (or synthetically injected) GPU VRAM and host RAM capacity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareCapacity {
    /// Total discrete GPU VRAM in bytes (`0` if no GPU VRAM was detected).
    pub vram_bytes: u64,
    /// Total host system RAM in bytes (`0` if unavailable).
    pub host_ram_bytes: u64,
    /// Optional human-readable GPU / driver label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_label: Option<String>,
}

impl HardwareCapacity {
    /// Convenience constructor taking GiB counts (useful for deterministic unit tests).
    #[must_use]
    pub const fn from_gib(vram_gib: u64, host_ram_gib: u64, gpu_label: Option<String>) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self {
            vram_bytes: vram_gib * GIB,
            host_ram_bytes: host_ram_gib * GIB,
            gpu_label,
        }
    }

    /// GPU VRAM in GiB.
    #[must_use]
    pub fn vram_gib(&self) -> f64 {
        self.vram_bytes as f64 / GIB_F64
    }

    /// Host RAM in GiB.
    #[must_use]
    pub fn host_ram_gib(&self) -> f64 {
        self.host_ram_bytes as f64 / GIB_F64
    }
}

/// Parses `MemTotal:` from a Linux `/proc/meminfo`-formatted file and returns total RAM in bytes.
#[must_use]
pub fn read_host_ram_bytes_from(meminfo_path: &Path) -> Option<u64> {
    let text = fs::read_to_string(meminfo_path).ok()?;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

/// Probes local GPU VRAM and host RAM from sysfs, `/proc/meminfo`, and saved XeDeek state.
#[must_use]
pub fn probe_hardware_capacity(xdg: &XdgPaths) -> HardwareCapacity {
    probe_hardware_capacity_from(
        xdg,
        Path::new("/sys/class/drm"),
        Path::new("/proc/sys/kernel/osrelease"),
        Path::new("/proc/meminfo"),
    )
}

/// Injectable-path hardware capacity probe for offline testing without touching host sysfs/procfs.
#[must_use]
pub fn probe_hardware_capacity_from(
    xdg: &XdgPaths,
    drm_dir: &Path,
    osrelease_path: &Path,
    meminfo_path: &Path,
) -> HardwareCapacity {
    let host_ram_bytes = read_host_ram_bytes_from(meminfo_path).unwrap_or(0);
    let (mut vram_bytes, driver) =
        probe_sysfs_vram_and_driver(drm_dir, osrelease_path, INTEL_VENDOR_ID, 0, 0);
    let mut gpu_label = (vram_bytes > 0).then_some(driver);

    if vram_bytes == 0 {
        if let Ok(store) = CalibrationStore::load_or_empty(xdg.calibration_path()) {
            if let Some(rec) = store.iter().next() {
                let mb = rec.peak_no_evict_mb.max(rec.safe_cap_mb);
                if mb > 0 {
                    vram_bytes = (mb as u64) * 1024 * 1024;
                    gpu_label = Some(rec.device.clone());
                }
            }
        }
    }

    HardwareCapacity {
        vram_bytes,
        host_ram_bytes,
        gpu_label,
    }
}

/// Single recommended model entry emitted by `xedeek models --recommend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRecommendation {
    /// Curated short alias (e.g. `qwen4-35b`).
    pub alias: String,
    /// Display name (e.g. `Qwen4-35B-A3B`).
    pub display_name: String,
    /// Canonical HuggingFace repository ID.
    pub hf_repo: String,
    /// Quantization tier (e.g. `W3_GU_W4_DN`, `W4A16_G128`, `MXFP4_G32`).
    pub quant: String,
    /// Minimum VRAM (GiB).
    pub min_vram_gib: u32,
    /// Minimum host RAM (GiB).
    pub min_ram_gib: u32,
    /// Expected maximum context tokens for the probed hardware.
    pub expected_max_ctx: usize,
    /// Fit tier (`"optimal"` when headroom is comfortable, `"fits"` when near capacity).
    pub fit: String,
    /// Whether this model (or one of its aliases) is already registered in `models.json`.
    pub installed: bool,
    /// Short description.
    pub summary: String,
}

/// Complete recommendation output for `xedeek models --recommend [--json]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendationReport {
    /// Detected hardware summary.
    pub hardware: HardwareSummary,
    /// Ranked curated models that fit on this machine.
    pub recommendations: Vec<ModelRecommendation>,
}

/// Rounded hardware summary included in [`RecommendationReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSummary {
    /// Detected GPU VRAM in GiB.
    pub vram_gib: f64,
    /// Detected host system RAM in GiB.
    pub host_ram_gib: f64,
    /// Optional GPU / driver label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_label: Option<String>,
}

fn expected_ctx_for_hardware(entry: &CuratedModel, vram_gib: f64, ram_gib: f64) -> usize {
    if vram_gib >= 23.5 || (vram_gib >= 15.5 && ram_gib >= 120.0 && entry.ctx_high > entry.ctx_16g)
    {
        entry.ctx_high
    } else if vram_gib >= 11.5 {
        entry.ctx_16g
    } else {
        entry.ctx_8g
    }
}

/// Computes ranked curated model recommendations for `hw` without performing I/O.
#[must_use]
pub fn recommend_models(hw: &HardwareCapacity, registry: &ModelRegistry) -> RecommendationReport {
    let vram_gib = hw.vram_gib();
    let ram_gib = hw.host_ram_gib();
    let mut recommendations = Vec::new();

    for entry in CURATED_MODELS {
        let vram_ok = vram_gib >= f64::from(entry.min_vram_gib) - 0.75;
        let ram_ok = ram_gib >= f64::from(entry.min_ram_gib) - 2.0;
        let expected_max_ctx = expected_ctx_for_hardware(entry, vram_gib, ram_gib);
        if !vram_ok || !ram_ok || expected_max_ctx == 0 {
            continue;
        }
        let fit = if vram_gib >= entry.peak_vram_gib + 2.0
            && ram_gib >= f64::from(entry.min_ram_gib) + 8.0
        {
            "optimal"
        } else {
            "fits"
        };
        let installed = find_registered_for_curated(entry, registry).is_some();
        recommendations.push(ModelRecommendation {
            alias: entry.alias.to_owned(),
            display_name: entry.display_name.to_owned(),
            hf_repo: entry.hf_repo.to_owned(),
            quant: entry.quant.to_owned(),
            min_vram_gib: entry.min_vram_gib,
            min_ram_gib: entry.min_ram_gib,
            expected_max_ctx,
            fit: fit.to_owned(),
            installed,
            summary: entry.summary.to_owned(),
        });
    }

    RecommendationReport {
        hardware: HardwareSummary {
            vram_gib: (vram_gib * 100.0).round() / 100.0,
            host_ram_gib: (ram_gib * 100.0).round() / 100.0,
            gpu_label: hw.gpu_label.clone(),
        },
        recommendations,
    }
}

/// Renders [`RecommendationReport`] as an aligned terminal table.
#[must_use]
pub fn format_recommendations(report: &RecommendationReport) -> String {
    let mut out = String::new();
    let gpu = report
        .hardware
        .gpu_label
        .as_deref()
        .unwrap_or("no discrete Intel GPU detected");
    let _ = writeln!(
        out,
        "Hardware : {:.1} GiB VRAM ({gpu}) | {:.1} GiB Host RAM",
        report.hardware.vram_gib, report.hardware.host_ram_gib
    );
    if report.recommendations.is_empty() {
        let _ = writeln!(
            out,
            "No curated models fit the detected hardware (minimum: 8 GiB VRAM + 16 GiB RAM)."
        );
        let _ = writeln!(
            out,
            "Hint     : run `xedeek doctor` to verify GPU access or pull a smaller GGUF via `xedeek pull <org>/<repo>:<QUANT>`."
        );
        return out;
    }
    let _ = writeln!(
        out,
        "\n{:<20} {:<13} {:<10} {:<10} {:<9} {:<9} HF REPO",
        "ALIAS", "QUANT", "MAX_CTX", "VRAM/RAM", "FIT", "STATUS"
    );
    for rec in &report.recommendations {
        let status = if rec.installed {
            "installed"
        } else {
            "available"
        };
        let req = format!("{}G/{}G", rec.min_vram_gib, rec.min_ram_gib);
        let _ = writeln!(
            out,
            "{:<20} {:<13} {:<10} {:<10} {:<9} {:<9} {}",
            rec.alias, rec.quant, rec.expected_max_ctx, req, rec.fit, status, rec.hf_repo
        );
    }
    if let Some(top) = report.recommendations.first() {
        let _ = writeln!(out, "\nQuick start: xedeek run {}", top.alias);
    }
    out
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;
    use xedeek_core::ModelSpec;

    use super::*;

    fn aliases(report: &RecommendationReport) -> Vec<&str> {
        report
            .recommendations
            .iter()
            .map(|r| r.alias.as_str())
            .collect()
    }

    fn find_rec<'a>(report: &'a RecommendationReport, alias: &str) -> &'a ModelRecommendation {
        report
            .recommendations
            .iter()
            .find(|r| r.alias == alias)
            .unwrap_or_else(|| panic!("expected recommendation '{alias}'"))
    }

    #[test]
    fn curated_aliases_resolve_canonical_repos_case_insensitively() {
        let nemotron =
            resolve_curated_alias("nemotron-3.5-lightning").expect("nemotron-3.5-lightning");
        assert_eq!(
            nemotron.hf_repo,
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
        );
        assert_eq!(nemotron.quant, "NVFP4_G16+FP8_E4M3");
        assert_eq!(
            resolve_curated_alias("NEMOTRON-3.5-LIGHTNING-NVFP4").map(|m| m.hf_repo),
            Some(nemotron.hf_repo)
        );

        let qwen4 = resolve_curated_alias("qwen4-35b").expect("qwen4-35b");
        assert_eq!(qwen4.hf_repo, "nvidia/Qwen4-35B-A3B-FP4-Local");
        assert_eq!(qwen4.quant, "NVFP4_G16+MXFP8_G32");
        assert_eq!(
            resolve_curated_alias("QWEN4-35B-A3B").map(|m| m.hf_repo),
            Some(qwen4.hf_repo)
        );

        let nemo = resolve_curated_alias("nemochonk-nano").expect("nemochonk-nano");
        assert_eq!(nemo.hf_repo, "mistralai/NemoChonk-Nano-95B-A7B-Preview");

        let glm = resolve_curated_alias("glm-4.7-flash").expect("glm-4.7-flash");
        assert_eq!(glm.hf_repo, "Intel/GLM-4.7-Flash-int4-AutoRound");
        assert_eq!(glm.quant, "W4A16+F16");

        let gpt = resolve_curated_alias("gpt-oss-20b").expect("gpt-oss-20b");
        assert_eq!(gpt.hf_repo, "openai/gpt-oss-20b");
        assert_eq!(gpt.quant, "MXFP4_G32+F16");

        assert!(resolve_curated_alias("nonexistent-model").is_none());
        assert!(resolve_curated_alias("   ").is_none());
    }

    #[test]
    fn recommends_models_across_16g_64g_and_8g_32g_hardware_profiles() {
        let mut reg = ModelRegistry::new();
        reg.insert("qwen4-35b-a3b", ModelSpec::new("qwen4-35b-a3b"))
            .expect("insert");

        let hw_16_64 = HardwareCapacity::from_gib(16, 64, Some("Arc A770 16GB".into()));
        let rep_16_64 = recommend_models(&hw_16_64, &reg);
        let list_16_64 = aliases(&rep_16_64);
        assert!(list_16_64.contains(&"qwen4-35b"));
        assert!(list_16_64.contains(&"nemochonk-nano"));
        assert!(list_16_64.contains(&"glm-4.7-flash"));
        assert!(list_16_64.contains(&"gpt-oss-20b"));
        assert!(!list_16_64.contains(&"qwen3.8-flash-next"));
        assert!(find_rec(&rep_16_64, "qwen4-35b").installed);
        assert!(!find_rec(&rep_16_64, "gpt-oss-20b").installed);
        assert_eq!(find_rec(&rep_16_64, "gpt-oss-20b").expected_max_ctx, 32_768);

        let hw_8_32 = HardwareCapacity::from_gib(8, 32, Some("Arc A750 8GB".into()));
        let rep_8_32 = recommend_models(&hw_8_32, &reg);
        let list_8_32 = aliases(&rep_8_32);
        assert_eq!(list_8_32, vec!["qwen3-8b", "llama-3.1-8b"]);
        assert_eq!(find_rec(&rep_8_32, "qwen3-8b").expected_max_ctx, 16_384);
        assert_eq!(find_rec(&rep_8_32, "qwen3-8b").fit, "optimal");

        let hw_16_96 = HardwareCapacity::from_gib(16, 96, Some("Arc A770 16GB".into()));
        let rep_16_96 = recommend_models(&hw_16_96, &reg);
        assert!(aliases(&rep_16_96).contains(&"qwen3.8-flash-next"));

        let hw_none = HardwareCapacity::from_gib(0, 16, None);
        let rep_none = recommend_models(&hw_none, &reg);
        assert_eq!(rep_none.recommendations, Vec::new());
        assert!(format_recommendations(&rep_none).contains("No curated models fit"));
    }

    #[test]
    fn reads_host_ram_from_proc_meminfo_fixture() {
        let tmp = tempdir().expect("tempdir");
        let meminfo = tmp.path().join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal:       67108864 kB\nMemFree:        12345678 kB\n",
        )
        .expect("write meminfo");
        assert_eq!(
            read_host_ram_bytes_from(&meminfo),
            Some(64 * 1024 * 1024 * 1024)
        );
        assert_eq!(read_host_ram_bytes_from(&tmp.path().join("missing")), None);
    }
}
