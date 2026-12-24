//! Direct HuggingFace Safetensors engine construction from [`ModelSpec`] + [`DaemonConfig`],
//! tokenizer loading, and speculative drafter VRAM reserve sizing.

pub mod mock;
pub mod traits;

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use xedeek_core::arch::EngineRoute;
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    CalibrationStore, DaemonConfig, DispatchPolicy, HardwareProfileStore, ModelConfig, ModelFamily,
    ModelSpec, VramCalibrationLookupStatus, XdgPaths,
};
use xedeek_engine::gpt_oss::{GptOssLoadOptions, GptOssRunner};
use xedeek_engine::inkling::{InklingLoadOptions, InklingRunner};
use xedeek_engine::mla_moe::{MlaLoadOptions, MlaMoeRunner};
use xedeek_engine::nemochonk::{NemoChonkLoadOptions, NemoChonkRunner};
use xedeek_engine::paged_causal::{PagedCausalOptions, PagedCausalRunner};
use xedeek_engine::policy::{
    evaluate_spec_roofline, SpecRooflineInput, SpecRooflineVerdict, SpecStrategy,
};
use xedeek_engine::spec_decode::{parse_adaptive_k_mode, SpecDecodeConfig};
use xedeek_engine::{
    CausalTarget, ColdExpertBackingOverride, FlashNextLoadOptions, FlashNextRunner,
    ManagedCausalEngine,
};
pub use xedeek_hf::is_supported_model_path;
use xedeek_hf::sniffer::ModelSniffer;
use xedeek_hf::tokenizer::ModelTokenizer;
use xedeek_hf::{
    build_byte_level_vocab, detect_draft_family, dir_has_embedded_mtp,
    estimate_draft_vram_reserve_bytes, has_available_draft, inspect_model_path, is_gguf_model_path,
    resolve_tokenizer_path, GgufLoader, HfDraftFamily, PleRamQuant,
};
use xedeek_server::{InferenceEngine, InferenceError, SessionConfig};

use crate::calibrate::probe_sysfs_vram_and_driver;
pub use crate::mock::{MockEngine, MockEngineConfig};
pub use crate::traits::ManagedEngine;

impl ManagedEngine for FlashNextRunner {
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
        self
    }
    fn load_ms(&self) -> f64 {
        Self::load_ms(self)
    }
    fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        Self::enter_idle(self).map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn set_vocab_pieces(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        Self::set_vocab_pieces(self, vocab).map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> std::result::Result<Option<xedeek_engine::OpProfileReport>, InferenceError> {
        Self::profile_decode_ops(
            self,
            prompt_ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
        )
        .map(Some)
        .map_err(|e| InferenceError::Execution(e.to_string()))
    }
}

impl<T: CausalTarget + 'static> ManagedEngine for ManagedCausalEngine<T> {
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
        self
    }
    fn load_ms(&self) -> f64 {
        Self::load_ms(self)
    }
    fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        Self::enter_idle(self).map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn set_vocab_pieces(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        Self::set_vocab_pieces(self, vocab).map_err(|e| InferenceError::Execution(e.to_string()))
    }
}

/// Derives a [`SessionConfig`] from a resolved [`ModelSpec`] and [`DaemonConfig`].
#[must_use]
pub fn session_config_from_spec(spec: &ModelSpec, daemon_cfg: &DaemonConfig) -> SessionConfig {
    SessionConfig {
        max_ctx: spec.max_ctx.unwrap_or(4096),
        default_max_tokens: spec.default_max_tokens.unwrap_or(0),
        eos_id: spec.eos_id.map_or(-1, |id| id as i32),
        max_batch_size: spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, 8),
        max_queued_requests: daemon_cfg.max_queued_requests,
        fail_fast_on_full: daemon_cfg.fail_fast_on_full,
    }
}

fn probe_active_gpu_fingerprint() -> Option<(String, String)> {
    let ctx = xedeek_l0::L0Context::new().ok()?;
    let info = ctx.device_info();
    let (_, driver) = probe_sysfs_vram_and_driver(
        Path::new("/sys/class/drm"),
        Path::new("/proc/sys/kernel/osrelease"),
        info.vendor_id,
        info.device_id,
        info.max_mem_alloc_size,
    );
    Some((info.name.clone(), driver))
}

fn resolve_vram_cap_bytes_for(
    spec: &ModelSpec,
    store: &CalibrationStore,
    active_gpu: Option<(&str, &str)>,
) -> Option<u64> {
    if let Some(gb) = spec.vram_cap_gb.filter(|&v| v > 0.0) {
        return Some((gb * 1024.0 * 1024.0 * 1024.0) as u64);
    }
    if store.is_empty() {
        return None;
    }
    let Some((device, driver)) = active_gpu else {
        tracing::warn!("calibration.json present but active GPU fingerprint unavailable; skipping persisted VRAM cap");
        return None;
    };
    let lookup = store.lookup(device, driver);
    match lookup.status {
        VramCalibrationLookupStatus::Matched => Some(lookup.safe_cap_bytes),
        VramCalibrationLookupStatus::Mismatched => {
            tracing::warn!(
                active_device = %device, active_driver = %driver,
                cached_device = %lookup.record.device, cached_driver = %lookup.record.driver,
                "calibration.json does not match active GPU/driver; run `xedeek doctor --tune` to refresh"
            );
            None
        }
        VramCalibrationLookupStatus::NotPresent => None,
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn resolve_vram_cap_bytes(spec: &ModelSpec, xdg: &XdgPaths) -> Option<u64> {
    if spec.vram_cap_gb.is_some_and(|v| v > 0.0) {
        return resolve_vram_cap_bytes_for(spec, &CalibrationStore::new(), None);
    }
    let store = match CalibrationStore::load_or_empty(xdg.calibration_path()) {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => return None,
        Err(err) => {
            tracing::warn!(path = %xdg.calibration_path().display(), error = %err, "failed to read calibration.json; falling back to auto VRAM probe");
            return None;
        }
    };
    let gpu = probe_active_gpu_fingerprint();
    resolve_vram_cap_bytes_for(
        spec,
        &store,
        gpu.as_ref().map(|(d, drv)| (d.as_str(), drv.as_str())),
    )
}

fn warn_ignored_spec_options(model_id: &str, family: ModelFamily, spec: &ModelSpec) {
    if spec.l2_cache_mb.is_some() {
        tracing::warn!(model = %model_id, "l2_cache_mb is deprecated and ignored in 2-tier (L1 VRAM + L2 NVMe) mode; configure kv_cache_disk_gb in daemon.json");
    }
    let caps = family.capabilities();
    let ignored: Vec<&'static str> = [
        (
            "ple_quant",
            !caps.supports_ple_quant && spec.ple_quant.is_some(),
        ),
        (
            "kv_quant",
            !caps.supports_kv_quant && spec.kv_quant.is_some(),
        ),
        (
            "vram_headroom_mb",
            !caps.supports_vram_headroom && spec.vram_headroom_mb.is_some(),
        ),
        (
            "moe_top_p",
            !caps.supports_moe_pruning && spec.moe_top_p.is_some(),
        ),
        (
            "moe_min_k",
            !caps.supports_moe_pruning && spec.moe_min_k.is_some(),
        ),
        (
            "max_batch_size",
            spec.max_batch_size.is_some_and(|b| b > caps.max_batch_size),
        ),
    ]
    .into_iter()
    .filter_map(|(n, bad)| bad.then_some(n))
    .collect();
    if !ignored.is_empty() {
        tracing::warn!(model = %model_id, family = family.as_str(), ignored_fields = %ignored.join(", "), "models.json specifies options unsupported by this model family");
    }
}

fn normalize_optional_path(path: Option<&Path>) -> Option<&Path> {
    path.filter(|p| !p.as_os_str().is_empty())
}

fn resolve_effective_draft_path(spec: &ModelSpec) -> Option<&Path> {
    let available = has_available_draft(&spec.model, spec.draft_model.as_deref());
    if !available || !spec.speculation_enabled(available) {
        return None;
    }
    normalize_optional_path(spec.draft_model.as_deref()).or(Some(spec.model.as_path()))
}

fn infer_spec_strategy(model_path: &Path, draft_path: &Path) -> SpecStrategy {
    if draft_path == model_path {
        return SpecStrategy::EmbeddedMtp;
    }
    match detect_draft_family(draft_path) {
        Ok(HfDraftFamily::Eagle3) => SpecStrategy::Eagle3,
        Ok(HfDraftFamily::Qwen4Mtp | HfDraftFamily::NemoChonkMtp) => SpecStrategy::EmbeddedMtp,
        Ok(HfDraftFamily::DFlash2) | Err(_) => SpecStrategy::DFlash2,
    }
}

fn validate_draft_for_family(
    model_id: &str,
    family: ModelFamily,
    model_path: &Path,
    effective_draft: Option<&Path>,
) -> Result<()> {
    let Some(dp) = effective_draft else {
        return Ok(());
    };
    match family {
        ModelFamily::InklingLoopedMoe => bail!(
            "speculative decoding (--draft-model) is not supported for Inkling-2-Mini ('{model_id}')"
        ),
        ModelFamily::FlashNextMoe if dp != model_path && !dir_has_embedded_mtp(dp) => bail!(
            "FlashNext ('{model_id}') only supports embedded Qwen4 MTP weights; external DFlash2 drafters are not supported ({})",
            dp.display()
        ),
        _ => Ok(()),
    }
}

fn gate_draft_by_roofline<'a>(
    model_id: &str,
    cfg: &ModelConfig,
    weight_dtype: Option<xedeek_core::TensorDType>,
    spec: &ModelSpec,
    effective_draft: Option<&'a Path>,
    draft_reserve_bytes: u64,
    vram_cap_bytes: u64,
) -> Option<&'a Path> {
    let draft_path = effective_draft?;
    let strategy = infer_spec_strategy(&spec.model, draft_path);
    let draft_k = spec.draft_k.unwrap_or(match strategy {
        SpecStrategy::EmbeddedMtp => 2,
        SpecStrategy::Eagle3 => 3,
        SpecStrategy::DFlash2 => 4,
    });
    let verdict = evaluate_spec_roofline(&SpecRooflineInput::from_model_config_with_dtype(
        cfg,
        weight_dtype,
        strategy,
        draft_k,
        draft_reserve_bytes,
        vram_cap_bytes,
    ));
    match verdict {
        SpecRooflineVerdict::Allow { .. } => Some(draft_path),
        SpecRooflineVerdict::Skip {
            predicted_speedup,
            reason,
            ..
        } => {
            if spec.spec_enabled == Some(true) {
                tracing::warn!(
                    model = %model_id,
                    strategy = strategy.as_str(),
                    predicted_speedup = format_args!("{predicted_speedup:.2}x"),
                    reason,
                    "speculative decoding explicitly forced despite negative roofline prediction"
                );
                Some(draft_path)
            } else {
                tracing::info!(
                    model = %model_id,
                    strategy = strategy.as_str(),
                    predicted_speedup = format_args!("{predicted_speedup:.2}x"),
                    reason,
                    "gating negative-speedup speculative path in auto mode (pass --spec to force)"
                );
                None
            }
        }
    }
}

/// Applies a per-load speculative decoding override to `spec`.
pub fn apply_spec_override(
    model_id: &str,
    spec: &mut ModelSpec,
    spec_enabled: Option<bool>,
) -> Result<()> {
    match spec_enabled.or(spec.spec_enabled) {
        None => Ok(()),
        Some(false) => {
            spec.draft_model = None;
            spec.spec_enabled = Some(false);
            Ok(())
        }
        Some(true) => {
            if !has_available_draft(&spec.model, spec.draft_model.as_deref()) {
                bail!("speculative decoding requested for '{model_id}', but no `draft_model` or embedded MTP weights are present");
            }
            spec.spec_enabled = Some(true);
            Ok(())
        }
    }
}

fn select_dispatch_policy_for(
    store: &HardwareProfileStore,
    cpu_model: &str,
    cpuset_cores: usize,
) -> Option<DispatchPolicy> {
    let target_cores = cpuset_cores.max(1);
    store
        .iter()
        .filter(|p| {
            p.fingerprint.cpu_model == cpu_model && p.fingerprint.cpuset_cores == target_cores
        })
        .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
        .map(|p| p.dispatch_policy)
}

fn resolve_dispatch_policy(xdg: &XdgPaths) -> Option<DispatchPolicy> {
    let store = HardwareProfileStore::load_or_empty(xdg.hardware_profile_path()).ok()?;
    if store.is_empty() {
        return None;
    }
    let cpu_model = xedeek_cpu_moe::read_cpu_model();
    let cpuset_cores = xedeek_cpu_moe::detect_cpu_topology().cpu_order.len().max(1);
    let policy = select_dispatch_policy_for(&store, &cpu_model, cpuset_cores);
    if policy.is_none() {
        tracing::warn!(cpu_model = %cpu_model, cpuset_cores, "no hardware_profile.json entry matches host CPU/cpuset; run `xedeek doctor --tune` to refresh");
    }
    policy
}

const fn effective_moe_cpu_threads(configured: usize, policy: Option<DispatchPolicy>) -> usize {
    if configured > 0 {
        return configured;
    }
    match policy {
        Some(p) if p.optimal_moe_cpu_threads > 0 => p.optimal_moe_cpu_threads,
        _ => 0,
    }
}

/// MXFP4_G32 + `clamped_relu2` prefill benefits from all physical cores on single-CCD hosts where
/// `hardware_profile.json` picks a smaller DDR5 bandwidth-knee count.
fn effective_nemochonk_cpu_threads(
    configured: usize,
    base_threads: usize,
    topo: &xedeek_cpu_moe::CpuTopology,
) -> usize {
    if configured > 0 {
        return configured;
    }
    if topo.l3_domain_sizes.len() <= 1 {
        topo.physical_cores.max(base_threads)
    } else {
        base_threads
    }
}

fn spec_decode_config(spec: &ModelSpec, has_draft: bool) -> SpecDecodeConfig {
    SpecDecodeConfig {
        draft_k: spec
            .draft_k
            .unwrap_or(if has_draft { 5 } else { 4 })
            .clamp(1, 7),
        adaptive_k: parse_adaptive_k_mode(spec.adaptive_k.as_deref().unwrap_or(if has_draft {
            "calibrated"
        } else {
            "streak"
        })),
        draft_conf: spec.draft_conf.unwrap_or(0.05),
        lookup_chain: if spec.lookup_chain.unwrap_or(true) {
            3
        } else {
            0
        },
        use_prompt_lookup: !spec.no_prompt_lookup.unwrap_or(false),
    }
}

struct EngineBuildContext<'a> {
    model_id: &'a str,
    model_path: &'a Path,
    spec: &'a ModelSpec,
    daemon_cfg: &'a DaemonConfig,
    xdg: &'a XdgPaths,
    kernels_dir: PathBuf,
    max_ctx: usize,
    weight_precision: WeightPrecision,
    ple_quant: PleRamQuant,
    kv_quant: KvQuantMode,
    kv_cache_dir: Option<PathBuf>,
    max_batch_size: usize,
    cpu_threads: usize,
    vram_cap_bytes: Option<u64>,
    effective_draft: Option<&'a Path>,
    draft_reserve: u64,
    spec_cfg: SpecDecodeConfig,
}

impl EngineBuildContext<'_> {
    fn load_flash_next(self, family: ModelFamily) -> Result<Arc<dyn ManagedEngine>> {
        let opts = FlashNextLoadOptions {
            weight_precision: self.weight_precision,
            kernels_dir: self.kernels_dir,
            ple_quant: self.ple_quant,
            max_ctx: self.max_ctx,
            vram_cap_bytes: self.vram_cap_bytes,
            cpu_threads: self.cpu_threads,
            vram_extra_reserve_bytes: self.draft_reserve,
            kv_cache_dir: self.kv_cache_dir,
            kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
            kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
            max_batch_size: self.max_batch_size,
            cold_expert_spill_dir: Some(self.xdg.cache_dir.clone()),
            cold_expert_backing: ColdExpertBackingOverride::parse_env(
                std::env::var("XEDEEK_COLD_EXPERT_MMAP").ok().as_deref(),
            ),
            moe_top_p: self.spec.moe_top_p.unwrap_or(1.0),
            moe_min_k: self.spec.moe_min_k.unwrap_or(0),
            qsa_nvme_threshold_tokens: env_usize("XEDEEK_QSA_NVME_THRESHOLD_TOKENS"),
            qsa_cold_window_pages: env_usize("XEDEEK_QSA_COLD_WINDOW_PAGES"),
            ..FlashNextLoadOptions::default()
        };
        Ok(Arc::new(
            FlashNextRunner::load_with_spec(
                self.model_path,
                &opts,
                self.effective_draft,
                self.spec_cfg,
            )
            .with_context(|| {
                format!(
                    "failed to load {} model from {}",
                    family.as_str(),
                    self.model_path.display()
                )
            })?,
        ))
    }

    fn load_paged_causal(self, family: ModelFamily) -> Result<Arc<dyn ManagedEngine>> {
        let prefill_chunk_m = if matches!(family, ModelFamily::Qwen3Dense) {
            512
        } else {
            256
        };
        let opts = PagedCausalOptions {
            kernels_dir: self.kernels_dir,
            max_ctx: self.max_ctx,
            prefill_chunk_m,
            weight_precision: self.weight_precision,
            kv_quant: self.kv_quant,
            kv_cache_dir: self.kv_cache_dir,
            kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
            kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
            max_batch_size: self.max_batch_size,
            hot_experts_per_layer: None,
            cpu_threads: self.cpu_threads,
            vram_cap_bytes: self.vram_cap_bytes,
            vram_headroom_bytes: self.spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
            vram_extra_reserve_bytes: self.draft_reserve,
            enable_eplb: true,
            moe_top_p: self.spec.moe_top_p.unwrap_or(1.0),
            moe_min_k: self.spec.moe_min_k.unwrap_or(2),
        };
        Ok(match self.effective_draft {
            Some(dp) if matches!(family, ModelFamily::Qwen3Dense) => {
                match detect_draft_family(dp).with_context(|| {
                    format!(
                        "failed to inspect HuggingFace draft directory at {}",
                        dp.display()
                    )
                })? {
                    HfDraftFamily::Eagle3 => Arc::new(PagedCausalRunner::load_with_eagle3(
                        self.model_path,
                        dp,
                        &opts,
                        self.spec_cfg,
                    )?),
                    HfDraftFamily::DFlash2 => Arc::new(PagedCausalRunner::load_with_dflash2(
                        self.model_path,
                        dp,
                        &opts,
                        self.spec_cfg,
                    )?),
                    other => bail!(
                        "unsupported dense draft family {other:?} at {} (expected EAGLE-3 or DFlash2)",
                        dp.display()
                    ),
                }
            }
            Some(dp) => Arc::new(PagedCausalRunner::load_with_dflash2(
                self.model_path,
                dp,
                &opts,
                self.spec_cfg,
            )?),
            None => Arc::new(PagedCausalRunner::load(self.model_path, &opts)?),
        })
    }

    fn load_nemochonk(self) -> Result<Arc<dyn ManagedEngine>> {
        let topo = xedeek_cpu_moe::detect_cpu_topology();
        let nemochonk_threads = effective_nemochonk_cpu_threads(
            self.daemon_cfg.moe_cpu_threads,
            self.cpu_threads,
            &topo,
        );
        let opts = NemoChonkLoadOptions {
            kernels_dir: self.kernels_dir,
            max_ctx: self.max_ctx,
            prefill_chunk_m: 128,
            hot_experts_per_layer: None,
            cpu_threads: nemochonk_threads,
            vram_cap_bytes: self.vram_cap_bytes,
            vram_headroom_bytes: self.spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
            enable_eplb: true,
            load_mtp: self.effective_draft.is_some(),
            mtp_draft_k: self.spec.draft_k.map_or(3, |k| k.clamp(1, 3)),
            mtp_adaptive_k: self.spec_cfg.adaptive_k,
            kv_cache_dir: self.kv_cache_dir,
        };
        Ok(Arc::new(NemoChonkRunner::load(self.model_path, &opts)?))
    }

    fn load_family(self, family: ModelFamily) -> Result<Arc<dyn ManagedEngine>> {
        match family {
            ModelFamily::FlashNextMoe => self.load_flash_next(family),
            ModelFamily::Qwen3Dense | ModelFamily::Qwen38Dense | ModelFamily::HybridMoe => {
                self.load_paged_causal(family)
            }
            ModelFamily::InklingLoopedMoe => {
                let opts = InklingLoadOptions {
                    kernels_dir: self.kernels_dir,
                    max_ctx: self.max_ctx,
                    moe_top_p: self.spec.moe_top_p.unwrap_or(1.0),
                    moe_min_k: self.spec.moe_min_k.unwrap_or(2),
                };
                Ok(Arc::new(ManagedCausalEngine::new(InklingRunner::load(
                    self.model_path,
                    &opts,
                )?)))
            }
            ModelFamily::GptOssMoe => Ok(Arc::new(GptOssRunner::load(
                self.model_path,
                &GptOssLoadOptions {
                    kernels_dir: self.kernels_dir,
                    max_ctx: self.max_ctx,
                    prefill_chunk_m: 256,
                },
            )?)),
            ModelFamily::MlaMoe => {
                let opts = MlaLoadOptions {
                    kernels_dir: self.kernels_dir,
                    max_ctx: self.max_ctx,
                    prefill_chunk_m: 256,
                    hot_experts_per_layer: None,
                    cpu_threads: self.cpu_threads,
                    vram_cap_bytes: self.vram_cap_bytes,
                    vram_headroom_bytes: self.spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
                    enable_eplb: true,
                    kv_cache_dir: self.kv_cache_dir,
                    kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
                    kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
                };
                Ok(Arc::new(MlaMoeRunner::load(self.model_path, &opts)?))
            }
            ModelFamily::NemoChonk => self.load_nemochonk(),
            ModelFamily::Eagle3Draft => bail!(
                "model '{}' at {} is an EAGLE-3 draft model and cannot be loaded as a target model",
                self.model_id,
                self.model_path.display()
            ),
        }
    }
}

/// Default production/mock engine builder for `xedeek-cli`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultEngineBuilder;

fn effective_roofline_weight_dtype(
    spec: &ModelSpec,
    manifest_gu_dtype: Option<xedeek_core::TensorDType>,
) -> Option<xedeek_core::TensorDType> {
    match spec.weight_precision {
        Some(xedeek_core::model_registry::WeightPrecision::Q8) => {
            Some(xedeek_core::TensorDType::Q8_0)
        }
        Some(xedeek_core::model_registry::WeightPrecision::W4) => {
            Some(xedeek_core::TensorDType::W4A16G128)
        }
        Some(xedeek_core::model_registry::WeightPrecision::Native) | None => manifest_gu_dtype,
    }
}

fn resolve_gated_draft<'a>(
    model_id: &str,
    cfg: &ModelConfig,
    manifest_gu_dtype: Option<xedeek_core::TensorDType>,
    spec: &'a ModelSpec,
    effective_draft: Option<&'a Path>,
    vram_cap_bytes: Option<u64>,
) -> (Option<&'a Path>, u64, SpecDecodeConfig) {
    let raw_draft_reserve = if effective_draft.is_none() {
        0
    } else {
        estimate_draft_vram_reserve_bytes(
            &spec.model,
            normalize_optional_path(spec.draft_model.as_deref()),
        )
    };
    let effective_draft = gate_draft_by_roofline(
        model_id,
        cfg,
        effective_roofline_weight_dtype(spec, manifest_gu_dtype),
        spec,
        effective_draft,
        raw_draft_reserve,
        vram_cap_bytes.unwrap_or(15 * 1024 * 1024 * 1024),
    );
    let draft_reserve = if effective_draft.is_some() {
        raw_draft_reserve
    } else {
        0
    };
    let spec_cfg = spec_decode_config(spec, effective_draft.is_some());
    (effective_draft, draft_reserve, spec_cfg)
}

/// Resolves whether speculative decoding will actually be active after applying the static
/// roofline cost gate (used by benchmark provenance reporting).
#[must_use]
pub fn effective_spec_enabled(
    model_id: &str,
    spec: &ModelSpec,
    xdg: &XdgPaths,
    manifest: Option<&xedeek_hf::HfDirManifest>,
) -> bool {
    let raw_draft = resolve_effective_draft_path(spec);
    let Some(m) = manifest else {
        return raw_draft.is_some();
    };
    let vram_cap_bytes = resolve_vram_cap_bytes(spec, xdg);
    resolve_gated_draft(
        model_id,
        &m.config,
        Some(m.gu_dtype),
        spec,
        raw_draft,
        vram_cap_bytes,
    )
    .0
    .is_some()
}

fn apply_dispatch_policy(xdg: &XdgPaths) -> Option<DispatchPolicy> {
    let policy = resolve_dispatch_policy(xdg);
    if let Some(p) = policy {
        xedeek_cpu_moe::set_cpu_moe_isa_policy(p.cpu_moe_w4a16_isa, p.cpu_moe_w3a16_isa);
        tracing::info!(
            optimal_moe_cpu_threads = p.optimal_moe_cpu_threads,
            w4a16_isa = %p.cpu_moe_w4a16_isa,
            w3a16_isa = %p.cpu_moe_w3a16_isa,
            "applied hardware_profile.json CPU MoE dispatch policy"
        );
    }
    policy
}

fn parse_quant_modes(spec: &ModelSpec) -> Result<(PleRamQuant, KvQuantMode)> {
    let ple_quant = match spec.ple_quant.as_deref() {
        Some(raw) => PleRamQuant::parse(raw)
            .map_err(|e| anyhow::anyhow!("invalid ple_quant `{raw}`: {e}"))?,
        None => PleRamQuant::Bf16Direct,
    };
    let kv_quant_str = spec.kv_quant.as_deref().unwrap_or("q8");
    let kv_quant = KvQuantMode::from_str(kv_quant_str)
        .map_err(|e| anyhow::anyhow!("invalid kv_quant `{kv_quant_str}`: {e}"))?;
    Ok((ple_quant, kv_quant))
}

impl DefaultEngineBuilder {
    /// Builds a [`ManagedEngine`] (or [`MockEngine`] when `mock_engine` is `true`)
    /// directly from a HuggingFace Safetensors directory specified by [`ModelSpec`].
    pub fn build(
        model_id: &str,
        spec: &ModelSpec,
        daemon_cfg: &DaemonConfig,
        xdg: &XdgPaths,
        mock_engine: bool,
    ) -> Result<Arc<dyn ManagedEngine>> {
        let effective_draft = resolve_effective_draft_path(spec);
        if mock_engine {
            return Ok(Arc::new(MockEngine::new(MockEngineConfig {
                model_name: model_id.to_owned(),
                max_ctx: spec.max_ctx.unwrap_or(32_768) as i32,
                dflash2_enabled: effective_draft.is_some(),
                ..MockEngineConfig::default()
            })));
        }

        let (ple_quant, kv_quant) = parse_quant_modes(spec)?;
        let dispatch_policy = apply_dispatch_policy(xdg);

        let model_path = &spec.model;
        if model_path.as_os_str().is_empty() {
            bail!("model '{model_id}' has an empty `model` path in models.json");
        }
        let kernels_dir = xedeek_l0::resolve_kernels_path();
        let max_ctx = spec.max_ctx.unwrap_or(4096);
        let weight_precision = spec.weight_precision.unwrap_or_default();
        let kv_cache_dir = (daemon_cfg.kv_cache_disk_gb > 0.0)
            .then(|| daemon_cfg.effective_kv_cache_dir(xdg, model_id));

        let manifest = match inspect_model_path(model_path) {
            Ok(m) => m,
            Err(inspect_err) if is_gguf_model_path(model_path) => {
                return Err(anyhow::Error::new(inspect_err).context(format!(
                    "failed to inspect GGUF checkpoint at {}",
                    model_path.display()
                )));
            }
            Err(legacy_err) => {
                let engine = load_sniffed_fallback(
                    model_id,
                    model_path,
                    spec,
                    daemon_cfg,
                    xdg,
                    dispatch_policy,
                    (
                        kernels_dir,
                        max_ctx,
                        weight_precision,
                        kv_quant,
                        kv_cache_dir,
                    ),
                    &legacy_err,
                )?;
                return Ok(finalize_loaded_engine(model_id, model_path, spec, engine));
            }
        };
        manifest.config.validate().with_context(|| {
            format!(
                "invalid HuggingFace model config in {}",
                model_path.display()
            )
        })?;

        let family = manifest.family;
        validate_draft_for_family(model_id, family, model_path, effective_draft)?;
        let vram_cap_bytes = resolve_vram_cap_bytes(spec, xdg);
        let (effective_draft, draft_reserve, spec_cfg) = resolve_gated_draft(
            model_id,
            &manifest.config,
            Some(manifest.gu_dtype),
            spec,
            effective_draft,
            vram_cap_bytes,
        );
        let max_batch_size = spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, family.capabilities().max_batch_size);
        let cpu_threads = effective_moe_cpu_threads(daemon_cfg.moe_cpu_threads, dispatch_policy);

        warn_ignored_spec_options(model_id, family, spec);
        xedeek_hf::precision::validate_precision(family, weight_precision)?;

        let build_ctx = EngineBuildContext {
            model_id,
            model_path,
            spec,
            daemon_cfg,
            xdg,
            kernels_dir,
            max_ctx,
            weight_precision,
            ple_quant,
            kv_quant,
            kv_cache_dir,
            max_batch_size,
            cpu_threads,
            vram_cap_bytes,
            effective_draft,
            draft_reserve,
            spec_cfg,
        };
        let engine = build_ctx.load_family(family)?;
        Ok(finalize_loaded_engine(model_id, model_path, spec, engine))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs sniffed fallback PagedCausalOptions from resolved daemon/spec/host settings"
)]
fn load_sniffed_fallback(
    model_id: &str,
    model_path: &Path,
    spec: &ModelSpec,
    daemon_cfg: &DaemonConfig,
    xdg: &XdgPaths,
    dispatch_policy: Option<DispatchPolicy>,
    (kernels_dir, max_ctx, weight_precision, kv_quant, kv_cache_dir): (
        PathBuf,
        usize,
        WeightPrecision,
        KvQuantMode,
        Option<PathBuf>,
    ),
    legacy_err: &xedeek_hf::HfError,
) -> Result<Arc<dyn ManagedEngine>> {
    let sniffed = ModelSniffer::sniff_dir(model_path).with_context(|| {
        format!(
            "failed to inspect HuggingFace model directory at {} (legacy error: {legacy_err})",
            model_path.display()
        )
    })?;
    match sniffed.plan.route() {
        EngineRoute::ComposableTier1 => {
            let opts = PagedCausalOptions {
                kernels_dir,
                max_ctx,
                prefill_chunk_m: 512,
                weight_precision,
                kv_quant,
                kv_cache_dir,
                kv_cache_disk_gb: daemon_cfg.kv_cache_disk_gb,
                kv_cache_ttl_hours: daemon_cfg.kv_cache_ttl_hours,
                max_batch_size: spec
                    .max_batch_size
                    .unwrap_or(daemon_cfg.max_batch_size)
                    .clamp(1, sniffed.plan.capabilities().max_batch_size),
                cpu_threads: effective_moe_cpu_threads(
                    daemon_cfg.moe_cpu_threads,
                    dispatch_policy,
                ),
                vram_cap_bytes: resolve_vram_cap_bytes(spec, xdg),
                vram_headroom_bytes: spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
                moe_top_p: spec.moe_top_p.unwrap_or(1.0),
                moe_min_k: spec.moe_min_k.unwrap_or(2),
                ..PagedCausalOptions::default()
            };
            tracing::info!(
                model = %model_id,
                layers = sniffed.plan.layers.len(),
                "routing auto-sniffed model to Tier-1 PagedCausalRunner::load_from_plan"
            );
            Ok(Arc::new(PagedCausalRunner::load_from_plan(
                model_path,
                &sniffed.plan,
                sniffed.fingerprint.as_deref(),
                &opts,
            )?))
        }
        other => bail!(
            "auto-sniffed model '{model_id}' at {} resolved to specialized route {other:?}, but legacy inspection failed: {legacy_err}",
            model_path.display()
        ),
    }
}

fn extract_vocab_pieces_for_spec(model_id: &str, spec: &ModelSpec) -> Option<Vec<Vec<u8>>> {
    let explicit_tok = normalize_optional_path(spec.tokenizer.as_deref());
    if explicit_tok.is_none() && is_gguf_model_path(&spec.model) {
        match GgufLoader::open(&spec.model)
            .map_err(anyhow::Error::new)
            .and_then(|g| {
                ModelTokenizer::from_gguf(&g, spec.chat_protocol).map_err(anyhow::Error::new)
            }) {
            Ok(tok) => return Some(tok.vocab_pieces()),
            Err(err) => {
                tracing::warn!(
                    model = %model_id,
                    path = %spec.model.display(),
                    error = %err,
                    "failed to extract vocab pieces from embedded GGUF tokenizer"
                );
                return None;
            }
        }
    }
    let tok_path = resolve_tokenizer_path(&spec.model, explicit_tok)?;
    match xedeek_hf::tokenizer::BpeTokenizer::from_file(&tok_path).map(|tok| tok.vocab_pieces()) {
        Ok(pieces) => Some(pieces),
        Err(err) => {
            tracing::warn!(
                model = %model_id,
                path = %tok_path.display(),
                error = %err,
                "failed to extract vocab pieces from tokenizer.json"
            );
            None
        }
    }
}

fn finalize_loaded_engine(
    model_id: &str,
    model_path: &Path,
    spec: &ModelSpec,
    engine: Arc<dyn ManagedEngine>,
) -> Arc<dyn ManagedEngine> {
    if let Some(pieces) = extract_vocab_pieces_for_spec(model_id, spec).filter(|p| !p.is_empty()) {
        if let Err(err) = engine.set_vocab_pieces(Arc::new(pieces)) {
            tracing::warn!(model = %model_id, error = %err, "failed to attach tokenizer vocab pieces for json_object grammar masking");
        }
    }
    let info = engine.runtime_info();
    tracing::info!(
        model = %model_path.display(), model_name = %info.model_name, spec = info.dflash2_enabled,
        load_ms = engine.load_ms(), max_ctx = info.max_ctx, hot_cap = info.hot_cap,
        vram_used_mib = info.vram_used_bytes / (1024 * 1024), "loaded engine"
    );
    engine
}

/// Builds an in-memory byte-level BPE tokenizer used when `--mock-engine` runs
/// without an external tokenizer file.
pub fn build_mock_tokenizer() -> Result<Arc<ModelTokenizer>> {
    let spec: Value = json!({
        "version": "2.0", "model": { "type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": [] },
        "added_tokens": [
            {"id": 300, "content": "<|endoftext|>", "special": true},
            {"id": 301, "content": "<|im_start|>", "special": true},
            {"id": 302, "content": "<|im_end|>", "special": true},
            {"id": 303, "content": "<think>", "special": false},
            {"id": 304, "content": "</think>", "special": false}
        ]
    });
    Ok(Arc::new(
        ModelTokenizer::with_metadata(
            spec,
            &json!({"eos_token":"<|im_end|>", "chat_template": include_str!("mock.jinja")}),
            None,
        )
        .context("failed to build mock tokenizer")?,
    ))
}

/// Loads the tokenizer configured on `spec` (using embedded GGUF metadata when `spec.tokenizer`
/// is omitted on a `.gguf` target, or auto-probing `<model>/tokenizer.json`), or synthesizes a
/// mock tokenizer when `mock_engine` is `true` and no tokenizer is present.
pub fn load_tokenizer_for_spec(spec: &ModelSpec, mock_engine: bool) -> Result<Arc<ModelTokenizer>> {
    let explicit_tok = normalize_optional_path(spec.tokenizer.as_deref());
    if explicit_tok.is_none() && is_gguf_model_path(&spec.model) {
        let gguf = GgufLoader::open(&spec.model).with_context(|| {
            format!("failed to open GGUF checkpoint at {}", spec.model.display())
        })?;
        return Ok(Arc::new(
            ModelTokenizer::from_gguf(&gguf, spec.chat_protocol).with_context(|| {
                format!(
                    "failed to load embedded GGUF tokenizer from {}",
                    spec.model.display()
                )
            })?,
        ));
    }
    if let Some(path) = resolve_tokenizer_path(&spec.model, explicit_tok) {
        let meta_dir = if spec.model.is_dir() {
            spec.model.as_path()
        } else {
            path.parent().unwrap_or(&path)
        };
        return Ok(Arc::new(
            ModelTokenizer::from_checkpoint(&path, meta_dir, spec.chat_protocol)
                .with_context(|| format!("failed to load tokenizer from {}", path.display()))?,
        ));
    }
    if mock_engine {
        return build_mock_tokenizer();
    }
    bail!("model spec requires a `tokenizer` path or `tokenizer.json` inside {} unless `--mock-engine` is active", spec.model.display())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::Path;

    use xedeek_core::{
        CpuIsaChoice, DispatchPolicy, HardwareFingerprint, HardwareProfile, HardwareProfileStore,
        XdgPaths,
    };

    use super::*;

    #[test]
    fn normalizes_empty_optional_paths_to_none() {
        assert_eq!(normalize_optional_path(None), None);
        assert_eq!(normalize_optional_path(Some(Path::new(""))), None);
        assert_eq!(
            normalize_optional_path(Some(Path::new("/models/qwen3-8b-dflash"))),
            Some(Path::new("/models/qwen3-8b-dflash"))
        );
    }

    #[test]
    fn resolves_saved_dispatch_policy_and_effective_threads() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let state_str = dir.path().join("state").to_string_lossy().into_owned();
        let vars = BTreeMap::from([("XDG_STATE_HOME", state_str.as_str())]);
        let xdg = XdgPaths::resolve_with(|k| vars.get(k).map(OsString::from), Some(1000));

        assert_eq!(
            (
                resolve_dispatch_policy(&xdg),
                effective_moe_cpu_threads(0, None),
                effective_moe_cpu_threads(6, None)
            ),
            (None, 0, 6)
        );

        let policy = DispatchPolicy {
            optimal_moe_cpu_threads: 8,
            cpu_moe_w4a16_isa: CpuIsaChoice::Avx2,
            cpu_moe_w3a16_isa: CpuIsaChoice::Avx512,
        };
        let mut store = HardwareProfileStore::new();
        store
            .upsert(HardwareProfile {
                fingerprint: HardwareFingerprint {
                    gpu_vendor_id: 0x8086,
                    gpu_device_id: 0x56a0,
                    gpu_driver: "l0-xe".into(),
                    cpu_model: "Other Host CPU".into(),
                    cpuset_cores: 16,
                },
                dispatch_policy: policy,
                updated_at_utc: "2026-12-04T17:50:00Z".into(),
                ..HardwareProfile::default()
            })
            .expect("upsert");

        assert_eq!(
            select_dispatch_policy_for(&store, "Other Host CPU", 16),
            Some(policy)
        );
        assert_eq!(
            select_dispatch_policy_for(&store, "Different CPU", 16),
            None
        );
        assert_eq!(
            select_dispatch_policy_for(&store, "Other Host CPU", 8),
            None
        );
        store.save(xdg.hardware_profile_path()).expect("save");
        assert_eq!(resolve_dispatch_policy(&xdg), None);

        store
            .upsert(HardwareProfile {
                fingerprint: HardwareFingerprint {
                    gpu_vendor_id: 0x8086,
                    gpu_device_id: 0x56a0,
                    gpu_driver: "l0-xe".into(),
                    cpu_model: xedeek_cpu_moe::read_cpu_model(),
                    cpuset_cores: xedeek_cpu_moe::detect_cpu_topology().cpu_order.len().max(1),
                },
                dispatch_policy: policy,
                updated_at_utc: "2026-12-04T17:55:00Z".into(),
                ..HardwareProfile::default()
            })
            .expect("upsert host profile");
        store.save(xdg.hardware_profile_path()).expect("save");

        let loaded = resolve_dispatch_policy(&xdg);
        assert_eq!(
            (
                loaded,
                effective_moe_cpu_threads(0, loaded),
                effective_moe_cpu_threads(12, loaded)
            ),
            (Some(policy), 8, 12)
        );
    }

    #[test]
    fn nemochonk_threads_uses_all_physical_cores_on_single_ccd_only() {
        let single_ccd = xedeek_cpu_moe::CpuTopology {
            physical_cores: 6,
            l3_domain_sizes: vec![6],
            cpu_order: vec![0, 1, 2, 3, 4, 5],
        };
        let multi_ccd = xedeek_cpu_moe::CpuTopology {
            physical_cores: 32,
            l3_domain_sizes: vec![4; 8],
            cpu_order: (0..32).collect(),
        };
        let unknown_l3 = xedeek_cpu_moe::CpuTopology {
            physical_cores: 8,
            l3_domain_sizes: Vec::new(),
            cpu_order: (0..8).collect(),
        };
        assert_eq!(effective_nemochonk_cpu_threads(0, 4, &single_ccd), 6);
        assert_eq!(effective_nemochonk_cpu_threads(0, 0, &single_ccd), 6);
        assert_eq!(effective_nemochonk_cpu_threads(3, 4, &single_ccd), 3);
        assert_eq!(effective_nemochonk_cpu_threads(0, 12, &multi_ccd), 12);
        assert_eq!(effective_nemochonk_cpu_threads(16, 12, &multi_ccd), 16);
        assert_eq!(effective_nemochonk_cpu_threads(0, 4, &unknown_l3), 8);
    }

    #[test]
    fn apply_spec_override_honors_default_disable_and_require() {
        let mut with_draft = ModelSpec::new("/models/qwen3-8b");
        with_draft.draft_model = Some(std::path::PathBuf::from("/models/qwen3-8b-dflash"));

        apply_spec_override("m", &mut with_draft, None).expect("default keeps draft");
        assert_eq!(
            with_draft.draft_model.as_deref(),
            Some(Path::new("/models/qwen3-8b-dflash"))
        );
        apply_spec_override("m", &mut with_draft, Some(true)).expect("require succeeds with draft");
        apply_spec_override("m", &mut with_draft, Some(false)).expect("disable clears draft");
        assert!(with_draft.draft_model.is_none() && with_draft.spec_enabled == Some(false));
        assert!(apply_spec_override("m", &mut with_draft, Some(true))
            .unwrap_err()
            .to_string()
            .contains("draft_model"));

        let mut persisted_off = ModelSpec::new("/models/qwen3-8b");
        persisted_off.draft_model = Some(std::path::PathBuf::from("/models/qwen3-8b-dflash"));
        persisted_off.spec_enabled = Some(false);
        let mut re_enabled = persisted_off.clone();
        apply_spec_override("m", &mut re_enabled, Some(true))
            .expect("explicit true overrides persisted false");
        assert_eq!(re_enabled.spec_enabled, Some(true));
        apply_spec_override("m", &mut persisted_off, None)
            .expect("None honors persisted spec_enabled=false");
        assert!(persisted_off.draft_model.is_none());
    }

    #[test]
    fn vram_cap_lookup_matches_device_and_driver_and_rejects_mismatch() {
        let mut store = CalibrationStore::new();
        store
            .upsert(xedeek_core::VramCalibrationRecord {
                device: "Intel(R) Arc(TM) A770 Graphics".into(),
                driver: "l0-xe-7.0.0".into(),
                peak_no_evict_mb: 16_000,
                safe_cap_mb: 15_744,
            })
            .expect("upsert");

        let mut spec = ModelSpec::new("/models/qwen4-35b-a3b");
        assert_eq!(
            resolve_vram_cap_bytes_for(
                &spec,
                &store,
                Some(("Intel(R) Arc(TM) A770 Graphics", "l0-xe-7.0.0"))
            ),
            Some(15_744 * 1024 * 1024)
        );
        assert_eq!(
            resolve_vram_cap_bytes_for(
                &spec,
                &store,
                Some(("Intel(R) Arc(TM) A770 Graphics", "l0-xe-6.12.0"))
            ),
            None
        );
        assert_eq!(resolve_vram_cap_bytes_for(&spec, &store, None), None);
        spec.vram_cap_gb = Some(12.0);
        assert_eq!(
            resolve_vram_cap_bytes_for(&spec, &store, None),
            Some(12 * 1024 * 1024 * 1024)
        );
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf_with_arch_and_tokenizer(arch: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&6u64.to_le_bytes()); // 6 KV pairs

        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, arch);

        push_gguf_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "gpt2");

        push_gguf_str(&mut buf, "tokenizer.ggml.pre");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "qwen2");

        push_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        push_gguf_str(&mut buf, "a");
        push_gguf_str(&mut buf, "b");
        push_gguf_str(&mut buf, "<|im_end|>");

        push_gguf_str(&mut buf, "tokenizer.ggml.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&3i32.to_le_bytes());

        push_gguf_str(&mut buf, "tokenizer.ggml.eos_token_id");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf
    }

    #[test]
    fn default_engine_builder_short_circuits_sniffer_for_gguf_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let xdg = XdgPaths {
            config_dir: dir.path().join("cfg"),
            state_dir: dir.path().join("state"),
            cache_dir: dir.path().join("cache"),
            data_dir: dir.path().join("data"),
            runtime_dir: dir.path().join("run"),
        };
        let bad_file = dir.path().join("deferred.gguf");
        std::fs::write(
            &bad_file,
            build_minimal_gguf_with_arch_and_tokenizer("deepseek2"),
        )
        .expect("write gguf");

        let file_err = DefaultEngineBuilder::build(
            "m-file",
            &ModelSpec::new(&bad_file),
            &DaemonConfig::default(),
            &xdg,
            false,
        )
        .err()
        .expect("must fail")
        .to_string();
        let file_chain = format!(
            "{:#}",
            DefaultEngineBuilder::build(
                "m-file",
                &ModelSpec::new(&bad_file),
                &DaemonConfig::default(),
                &xdg,
                false,
            )
            .err()
            .expect("must fail")
        );
        assert!(file_err.contains("GGUF"), "{file_err}");
        assert!(file_chain.contains("deepseek2"), "{file_chain}");
        assert!(!file_chain.to_ascii_lowercase().contains("safetensors"));

        let gguf_dir = dir.path().join("single_quant_dir");
        std::fs::create_dir_all(&gguf_dir).expect("mkdir");
        std::fs::write(
            gguf_dir.join("model.gguf"),
            build_minimal_gguf_with_arch_and_tokenizer("glm4moe"),
        )
        .expect("write dir gguf");
        let dir_chain = format!(
            "{:#}",
            DefaultEngineBuilder::build(
                "m-dir",
                &ModelSpec::new(&gguf_dir),
                &DaemonConfig::default(),
                &xdg,
                false,
            )
            .err()
            .expect("must fail")
        );
        assert!(dir_chain.contains("glm4moe"), "{dir_chain}");
        assert!(!dir_chain.to_ascii_lowercase().contains("safetensors"));
    }

    #[test]
    fn load_tokenizer_for_spec_supports_embedded_gguf_and_explicit_override() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("tok.gguf");
        std::fs::write(
            &gguf_path,
            build_minimal_gguf_with_arch_and_tokenizer("qwen3"),
        )
        .expect("write gguf");

        let spec = ModelSpec::new(&gguf_path);
        let tok = load_tokenizer_for_spec(&spec, false).expect("embedded gguf tokenizer");
        assert_eq!(tok.vocab_size(), 3);
        let pieces = extract_vocab_pieces_for_spec("tok", &spec).expect("vocab pieces");
        assert_eq!(pieces.len(), 3);

        let override_tok = dir.path().join("custom_tok.json");
        std::fs::write(
            &override_tok,
            serde_json::to_vec(&json!({
                "model": {
                    "type": "BPE",
                    "vocab": { "x": 0, "y": 1, "z": 2, "w": 3 },
                    "merges": []
                }
            }))
            .expect("json"),
        )
        .expect("write override tokenizer");
        let mut override_spec = ModelSpec::new(&gguf_path);
        override_spec.tokenizer = Some(override_tok);
        let loaded_override =
            load_tokenizer_for_spec(&override_spec, false).expect("explicit override tokenizer");
        assert_eq!(loaded_override.vocab_size(), 4);
    }

    #[test]
    fn roofline_gate_skips_negative_auto_spec_and_honors_explicit_force() {
        let model_dir = Path::new("/tmp/model");
        let draft_dir = Path::new("/tmp/dflash2-draft");
        let qwen3_8b = ModelConfig {
            family: ModelFamily::Qwen3Dense,
            num_hidden_layers: 36,
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            ..ModelConfig::default()
        };
        let mut auto_spec = ModelSpec::new(model_dir);
        auto_spec.draft_model = Some(draft_dir.to_path_buf());
        let auto_out = gate_draft_by_roofline(
            "qwen3-8b",
            &qwen3_8b,
            None,
            &auto_spec,
            Some(draft_dir),
            2 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
        );
        assert!(auto_out.is_none());

        let mut forced_spec = auto_spec;
        forced_spec.spec_enabled = Some(true);
        let forced_out = gate_draft_by_roofline(
            "qwen3-8b",
            &qwen3_8b,
            None,
            &forced_spec,
            Some(draft_dir),
            2 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
        );
        assert_eq!(forced_out, Some(draft_dir));

        let embedded_out = gate_draft_by_roofline(
            "flash-next",
            &ModelConfig::qwen38_flash_next(),
            None,
            &ModelSpec::new(model_dir),
            Some(model_dir),
            0,
            15 * 1024 * 1024 * 1024,
        );
        assert_eq!(embedded_out, Some(model_dir));
    }

    #[test]
    fn validate_draft_rejects_inkling_and_flash_next_external_dflash2() {
        let model = Path::new("/tmp/target-model");
        let draft = Path::new("/tmp/external-dflash2");
        assert!(
            validate_draft_for_family("inkling", ModelFamily::InklingLoopedMoe, model, None)
                .is_ok()
        );
        assert!(validate_draft_for_family(
            "inkling",
            ModelFamily::InklingLoopedMoe,
            model,
            Some(draft),
        )
        .unwrap_err()
        .to_string()
        .contains("Inkling"));
        assert!(validate_draft_for_family(
            "flash-next",
            ModelFamily::FlashNextMoe,
            model,
            Some(model),
        )
        .is_ok());
        assert!(validate_draft_for_family(
            "flash-next",
            ModelFamily::FlashNextMoe,
            model,
            Some(draft),
        )
        .unwrap_err()
        .to_string()
        .contains("DFlash2"));
        assert!(validate_draft_for_family(
            "qwen3.5-27b",
            ModelFamily::Qwen38Dense,
            model,
            Some(draft),
        )
        .is_ok());
    }
}
