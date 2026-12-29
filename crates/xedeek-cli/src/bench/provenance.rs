//! Software, hardware, and model provenance collection for `xedeek bench` reports.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use xedeek_core::ModelSpec;
use xedeek_cpu::{read_cpu_model, CpuIsaFlags};
use xedeek_gpu::resolve_kernels_path;
use xedeek_model_io::{has_available_draft, inspect_model_path};
use xedeek_runtime::telemetry::{
    round_metric, timestamp_iso8601_utc, HostProber, TelemetryProbePaths,
};
use xedeek_sys::detect_cpu_topology;
use xedeek_sys::{CalibrationStore, HardwareProfileStore, XdgPaths};

use crate::bench::stats::CacheMode;
use crate::calibrate::probe_sysfs_vram_and_driver;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchProvenance {
    pub xedeek_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    pub timestamp_utc: String,
    pub cpu_model: String,
    pub cpu_physical_cores: usize,
    pub cpu_logical_cores: usize,
    pub cpu_isa: String,
    pub host_ram_total_gib: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_driver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_pack: Option<String>,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_layers: Option<u32>,
    pub max_ctx: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_precision: Option<xedeek_core::model_registry::WeightPrecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    pub spec_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_k: Option<usize>,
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
        let mib = fs::metadata(&path)
            .ok()
            .map_or(0.0, |m| m.len() as f64 / (1024.0 * 1024.0));
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        Some(format!("{name} ({mib:.1} MiB)"))
    } else if path.is_dir() {
        Some(path.display().to_string())
    } else {
        None
    }
}

fn resolve_gpu_provenance(
    xdg: &XdgPaths,
    host_vram_total_bytes: Option<u64>,
    mock_engine: bool,
) -> (Option<String>, Option<f64>, Option<String>) {
    let cached_profile = HardwareProfileStore::load_or_empty(xdg.hardware_profile_path())
        .ok()
        .and_then(|s| {
            s.iter()
                .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
                .cloned()
        });
    let cached_cal = CalibrationStore::load_or_empty(xdg.calibration_path())
        .ok()
        .and_then(|s| s.iter().find(|r| r.is_valid()).cloned());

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
    let mut gpu_vram_total_gib = host_vram_total_bytes
        .filter(|&b| b > 0)
        .map(|b| round_metric(b as f64 / GIB_F64, 2))
        .or_else(|| {
            cached_cal
                .as_ref()
                .filter(|c| c.peak_no_evict_mb > 0)
                .map(|c| round_metric(c.peak_no_evict_mb as f64 / 1024.0, 2))
        });

    if !mock_engine && (gpu_vram_total_gib.is_none() || gpu_driver.is_none()) {
        let (vid, did) = cached_profile.as_ref().map_or((0, 0), |p| {
            (p.fingerprint.gpu_vendor_id, p.fingerprint.gpu_device_id)
        });
        let (vram, drv) = probe_sysfs_vram_and_driver(
            Path::new("/sys/class/drm"),
            Path::new("/proc/sys/kernel/osrelease"),
            vid,
            did,
            0,
        );
        if gpu_vram_total_gib.is_none() && vram > 0 {
            gpu_vram_total_gib = Some(round_metric(vram as f64 / GIB_F64, 2));
        }
        if gpu_driver.is_none() && !drv.is_empty() {
            gpu_driver = Some(drv);
        }
    }
    if mock_engine && gpu_name.is_none() {
        gpu_name = Some("mock-engine".to_owned());
    }
    (gpu_name, gpu_vram_total_gib, gpu_driver)
}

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
    let host_snap = HostProber::new(TelemetryProbePaths::default()).sample(true);
    let (gpu_name, gpu_vram_total_gib, gpu_driver) =
        resolve_gpu_provenance(xdg, host_snap.gpu_vram_total_bytes, mock_engine);

    let manifest = inspect_model_path(&spec.model).ok();
    let (model_family, model_layers) = manifest.as_ref().map_or((None, None), |m| {
        (
            Some(m.family.as_str().to_owned()),
            Some(m.config.num_hidden_layers),
        )
    });
    let spec_enabled = if mock_engine {
        spec.speculation_enabled(has_available_draft(
            &spec.model,
            spec.draft_model.as_deref(),
        ))
    } else {
        crate::engine::effective_spec_enabled(model_id, spec, xdg, manifest.as_ref())
    };

    BenchProvenance {
        xedeek_version: crate::XEDEEK_VERSION.to_owned(),
        git_sha: resolve_git_sha(),
        timestamp_utc: timestamp_iso8601_utc(),
        cpu_model: read_cpu_model(),
        cpu_physical_cores: topo.physical_cores,
        cpu_logical_cores: topo.cpu_order.len(),
        cpu_isa: CpuIsaFlags::detect().summary(),
        host_ram_total_gib: round_metric(host_snap.mem_total_bytes as f64 / GIB_F64, 2),
        gpu_name,
        gpu_vram_total_gib,
        gpu_driver,
        kernel_pack: probe_kernel_pack_summary(),
        model_id: model_id.to_owned(),
        model_path: (!spec.model.as_os_str().is_empty()).then(|| spec.model.display().to_string()),
        model_family,
        model_layers,
        max_ctx,
        kv_quant: spec.kv_quant.clone(),
        weight_precision: spec.weight_precision,
        draft_model: spec
            .draft_model
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.display().to_string()),
        spec_enabled,
        spec_k: spec.draft_k,
        cache_mode,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use tempfile::tempdir;
    use xedeek_core::ModelSpec;
    use xedeek_sys::XdgPaths;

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
        let model_dir = tmp.path().join("nemochonk-mtp");
        fs::create_dir_all(&model_dir).expect("mkdir");
        let hdr =
            br#"{"mtp_layers.0.gate.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = Vec::with_capacity(8 + hdr.len() + 2);
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 2]);
        fs::write(model_dir.join("model.safetensors"), bytes)
            .expect("write valid model.safetensors");

        let mut spec = ModelSpec::new(&model_dir);
        assert!(
            !collect_bench_provenance("nemochonk-mtp", &spec, &xdg, 8192, CacheMode::Cold, true)
                .spec_enabled
        );
        spec.weight_precision = Some(xedeek_core::model_registry::WeightPrecision::W4);
        assert!(
            collect_bench_provenance("nemochonk-mtp", &spec, &xdg, 8192, CacheMode::Cold, true)
                .spec_enabled
        );
        spec.spec_enabled = Some(false);
        assert!(
            !collect_bench_provenance("nemochonk-mtp", &spec, &xdg, 8192, CacheMode::Cold, true)
                .spec_enabled
        );
    }
}
