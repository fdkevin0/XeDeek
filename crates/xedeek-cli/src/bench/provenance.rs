//! Software, hardware, and model provenance collection for `xedeek bench` reports.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use xedeek_core::{CalibrationStore, HardwareProfileStore, ModelSpec, XdgPaths};
use xedeek_cpu_moe::{detect_cpu_topology, read_cpu_model, CpuIsaFlags};
use xedeek_hf::{has_available_draft, inspect_hf_dir};
use xedeek_l0::resolve_kernels_path;
use xedeek_runtime::telemetry::{
    round_metric, timestamp_iso8601_utc, HostProber, TelemetryProbePaths,
};

use crate::bench::stats::CacheMode;
use crate::calibrate::probe_sysfs_vram_and_driver;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Full reproducibility provenance recorded in schema-v2 `BenchReport`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchProvenance {
    /// XeDeek CLI crate version (`CARGO_PKG_VERSION`).
    pub xedeek_version: String,
    /// Optional Git commit SHA when provided at build or runtime (`XEDEEK_GIT_SHA`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    /// UTC timestamp in RFC-3339 format when the benchmark started.
    pub timestamp_utc: String,
    /// Host CPU model string.
    pub cpu_model: String,
    /// Physical CPU core count.
    pub cpu_physical_cores: usize,
    /// Visible logical CPU core count.
    pub cpu_logical_cores: usize,
    /// Detected CPU SIMD ISA summary (e.g. `AVX-512F+VNNI+BF16`).
    pub cpu_isa: String,
    /// Total host RAM in GiB (`0.0` if unavailable).
    pub host_ram_total_gib: f64,
    /// GPU device name from cached hardware profile or calibration, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    /// Total GPU VRAM in GiB from sysfs or calibration, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gib: Option<f64>,
    /// Detected Linux GPU driver fingerprint (e.g. `l0-xe-7.0.0`), when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_driver: Option<String>,
    /// Resolved kernel pack path or archive description, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_pack: Option<String>,
    /// Logical model identifier or CLI argument passed to `xedeek bench`.
    pub model_id: String,
    /// Resolved HuggingFace model directory path, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    /// Model architecture family read from the HuggingFace directory manifest, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    /// Hidden transformer layer count read from the HuggingFace directory manifest, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_layers: Option<u32>,
    /// Effective maximum context length configured for the benchmark run.
    pub max_ctx: usize,
    /// Configured KV cache quantization mode (`"q8"` / `"q4"`), when specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// Configured speculative draft model path, when specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    /// Whether speculative decoding is enabled for this model configuration.
    pub spec_enabled: bool,
    /// Configured speculative draft burst length `K`, when specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_k: Option<usize>,
    /// Prefix-cache mode used during benchmark sweeps (`cold` or `warm`).
    pub cache_mode: CacheMode,
}

fn resolve_git_sha() -> Option<String> {
    option_env!("XEDEEK_GIT_SHA")
        .or(option_env!("GIT_SHA"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("XEDEEK_GIT_SHA")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
}

fn probe_kernel_pack_summary() -> Option<String> {
    let path = resolve_kernels_path();
    if path.is_file() {
        let size_mib = fs::metadata(&path)
            .ok()
            .map_or(0.0, |m| m.len() as f64 / (1024.0 * 1024.0));
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        Some(format!("{name} ({size_mib:.1} MiB)"))
    } else if path.is_dir() {
        Some(path.display().to_string())
    } else {
        None
    }
}

/// Collects non-intrusive host, GPU, kernel-pack, and model provenance for [`crate::bench::BenchReport`].
///
/// Never initializes Level Zero GPU hardware when `mock_engine` is `true`, and degrades
/// gracefully to `None` fields when optional sysfs or cached XDG profile files are absent.
#[must_use]
pub fn collect_bench_provenance(
    model_id: &str,
    spec: &ModelSpec,
    xdg: &XdgPaths,
    max_ctx: usize,
    cache_mode: CacheMode,
    mock_engine: bool,
) -> BenchProvenance {
    let topo = detect_cpu_topology();
    let cpu_model = read_cpu_model();
    let cpu_isa = CpuIsaFlags::detect().summary();

    let host_snap = HostProber::new(TelemetryProbePaths::default()).sample(true);
    let host_ram_total_gib = round_metric(host_snap.mem_total_bytes as f64 / GIB_F64, 2);

    let cached_profile = HardwareProfileStore::load_or_empty(xdg.hardware_profile_path())
        .ok()
        .and_then(|store| {
            store
                .iter()
                .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
                .cloned()
        });
    let cached_cal = CalibrationStore::load_or_empty(xdg.calibration_path())
        .ok()
        .and_then(|store| store.iter().find(|r| r.is_valid()).cloned());

    let mut gpu_name = cached_profile
        .as_ref()
        .map(|p| p.gpu.name.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            cached_cal
                .as_ref()
                .map(|c| c.device.clone())
                .filter(|s| !s.is_empty())
        });
    let mut gpu_driver = cached_profile
        .as_ref()
        .map(|p| p.fingerprint.gpu_driver.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            cached_cal
                .as_ref()
                .map(|c| c.driver.clone())
                .filter(|s| !s.is_empty())
        });
    let mut gpu_vram_total_gib = host_snap
        .gpu_vram_total_bytes
        .filter(|&b| b > 0)
        .map(|b| round_metric(b as f64 / GIB_F64, 2))
        .or_else(|| {
            cached_cal
                .as_ref()
                .filter(|c| c.peak_no_evict_mb > 0)
                .map(|c| round_metric(c.peak_no_evict_mb as f64 / 1024.0, 2))
        });

    if !mock_engine && (gpu_vram_total_gib.is_none() || gpu_driver.is_none()) {
        let (vendor_id, device_id) = cached_profile.as_ref().map_or((0, 0), |p| {
            (p.fingerprint.gpu_vendor_id, p.fingerprint.gpu_device_id)
        });
        let (vram_bytes, driver) = probe_sysfs_vram_and_driver(
            Path::new("/sys/class/drm"),
            Path::new("/proc/sys/kernel/osrelease"),
            vendor_id,
            device_id,
            0,
        );
        if gpu_vram_total_gib.is_none() && vram_bytes > 0 {
            gpu_vram_total_gib = Some(round_metric(vram_bytes as f64 / GIB_F64, 2));
        }
        if gpu_driver.is_none() && !driver.is_empty() {
            gpu_driver = Some(driver);
        }
    }

    if mock_engine && gpu_name.is_none() {
        gpu_name = Some("mock-engine".to_owned());
    }

    let (model_family, model_layers) =
        inspect_hf_dir(&spec.model).map_or((None, None), |manifest| {
            (
                Some(manifest.family.as_str().to_owned()),
                Some(manifest.config.num_hidden_layers),
            )
        });

    let model_path = (!spec.model.as_os_str().is_empty()).then(|| spec.model.display().to_string());
    let draft_model = spec
        .draft_model
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.display().to_string());
    let spec_enabled = spec
        .spec_enabled
        .unwrap_or_else(|| has_available_draft(&spec.model, spec.draft_model.as_deref()));

    BenchProvenance {
        xedeek_version: env!("CARGO_PKG_VERSION").to_owned(),
        git_sha: resolve_git_sha(),
        timestamp_utc: timestamp_iso8601_utc(),
        cpu_model,
        cpu_physical_cores: topo.physical_cores,
        cpu_logical_cores: topo.cpu_order.len(),
        cpu_isa,
        host_ram_total_gib,
        gpu_name,
        gpu_vram_total_gib,
        gpu_driver,
        kernel_pack: probe_kernel_pack_summary(),
        model_id: model_id.to_owned(),
        model_path,
        model_family,
        model_layers,
        max_ctx,
        kv_quant: spec.kv_quant.clone(),
        draft_model,
        spec_enabled,
        spec_k: spec.draft_k,
        cache_mode,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use tempfile::tempdir;
    use xedeek_core::{ModelSpec, XdgPaths};

    use super::collect_bench_provenance;
    use crate::bench::stats::CacheMode;

    #[test]
    fn provenance_detects_embedded_mtp_spec_enabled_and_respects_explicit_disable() {
        let tmp = tempdir().expect("tempdir");
        let xdg = XdgPaths {
            config_dir: tmp.path().join("config"),
            state_dir: tmp.path().join("state"),
            cache_dir: tmp.path().join("cache"),
            data_dir: tmp.path().join("data"),
            runtime_dir: tmp.path().join("run"),
        };
        let model_dir = tmp.path().join("inkling-2-mini");
        fs::create_dir_all(&model_dir).expect("mkdir");
        let hdr = br#"{"markov_head.markov_w1.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"fuse_weight":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}}"#;
        let mut bytes = Vec::with_capacity(8 + hdr.len() + 4);
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 4]);
        fs::write(model_dir.join("mtp.safetensors"), bytes).expect("write valid mtp.safetensors");

        let mut spec = ModelSpec::new(&model_dir);
        let prov_default =
            collect_bench_provenance("inkling-2-mini", &spec, &xdg, 8192, CacheMode::Cold, true);
        assert!(prov_default.spec_enabled);

        spec.spec_enabled = Some(false);
        let prov_disabled =
            collect_bench_provenance("inkling-2-mini", &spec, &xdg, 8192, CacheMode::Cold, true);
        assert!(!prov_disabled.spec_enabled);
    }
}
