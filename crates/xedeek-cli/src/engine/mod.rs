//! Direct HuggingFace Safetensors 5-family engine construction from [`ModelSpec`] + [`DaemonConfig`],
//! tokenizer loading, and speculative drafter VRAM reserve sizing.

pub mod mock;
pub mod traits;

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    CalibrationStore, DaemonConfig, DispatchPolicy, HardwareProfileStore, ModelFamily, ModelSpec,
    VramCalibrationLookupStatus, XdgPaths,
};
use xedeek_engine::gpt_oss::{GptOssLoadOptions, GptOssRunner};
use xedeek_engine::hybrid_moe::{HybridMoeOptions, HybridMoeRunner};
use xedeek_engine::inkling::{InklingLoadOptions, InklingRunner};
use xedeek_engine::mla_moe::{MlaLoadOptions, MlaMoeRunner};
use xedeek_engine::qwen38_dense::{Qwen38DenseOptions, Qwen38DenseRunner};
use xedeek_engine::qwen3_dense::{Qwen3DenseOptions, Qwen3DenseRunner};
use xedeek_engine::spec_decode::{parse_adaptive_k_mode, SpecDecodeConfig};
use xedeek_engine::{
    CausalTarget, ColdExpertBackingOverride, FlashNextLoadOptions, FlashNextRunner,
    ManagedCausalEngine,
};
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_hf::{
    detect_draft_family, estimate_draft_vram_reserve_bytes, has_available_draft, inspect_hf_dir,
    resolve_tokenizer_path, HfDraftFamily, PleRamQuant,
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
        FlashNextRunner::enter_idle(self).map_err(|err| InferenceError::Execution(err.to_string()))
    }

    fn set_vocab_pieces(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        FlashNextRunner::set_vocab_pieces(self, vocab)
            .map_err(|err| InferenceError::Execution(err.to_string()))
    }

    fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> std::result::Result<Option<xedeek_engine::OpProfileReport>, InferenceError> {
        FlashNextRunner::profile_decode_ops(
            self,
            prompt_ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
        )
        .map(Some)
        .map_err(|err| InferenceError::Execution(err.to_string()))
    }
}

impl<T: CausalTarget + 'static> ManagedEngine for ManagedCausalEngine<T> {
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
        self
    }

    fn load_ms(&self) -> f64 {
        ManagedCausalEngine::load_ms(self)
    }

    fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        ManagedCausalEngine::enter_idle(self)
            .map_err(|err| InferenceError::Execution(err.to_string()))
    }

    fn set_vocab_pieces(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        ManagedCausalEngine::set_vocab_pieces(self, vocab)
            .map_err(|err| InferenceError::Execution(err.to_string()))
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
        tracing::warn!(
            "calibration.json present but active GPU fingerprint unavailable; skipping persisted VRAM cap"
        );
        return None;
    };
    let lookup = store.lookup(device, driver);
    match lookup.status {
        VramCalibrationLookupStatus::Matched => Some(lookup.safe_cap_bytes),
        VramCalibrationLookupStatus::Mismatched => {
            tracing::warn!(
                active_device = %device,
                active_driver = %driver,
                cached_device = %lookup.record.device,
                cached_driver = %lookup.record.driver,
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
        Ok(store) => store,
        Err(err) => {
            tracing::warn!(
                path = %xdg.calibration_path().display(),
                error = %err,
                "failed to read calibration.json; falling back to auto VRAM probe"
            );
            return None;
        }
    };
    if store.is_empty() {
        return None;
    }
    let gpu = probe_active_gpu_fingerprint();
    let gpu_ref = gpu.as_ref().map(|(d, drv)| (d.as_str(), drv.as_str()));
    resolve_vram_cap_bytes_for(spec, &store, gpu_ref)
}

fn warn_ignored_spec_options(model_id: &str, family: ModelFamily, spec: &ModelSpec) {
    if spec.l2_cache_mb.is_some() {
        tracing::warn!(
            model = %model_id,
            "l2_cache_mb is deprecated and ignored in 2-tier (L1 VRAM + L2 NVMe) mode; configure kv_cache_disk_gb in daemon.json"
        );
    }
    let caps = family.capabilities();
    let checks: [(&str, bool); 5] = [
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
    ];
    let mut ignored: Vec<&'static str> = checks
        .into_iter()
        .filter_map(|(name, is_ignored)| is_ignored.then_some(name))
        .collect();
    if spec.max_batch_size.is_some_and(|b| b > caps.max_batch_size) {
        ignored.push("max_batch_size");
    }
    if !ignored.is_empty() {
        tracing::warn!(
            model = %model_id,
            family = family.as_str(),
            ignored_fields = %ignored.join(", "),
            "models.json specifies options unsupported by this model family"
        );
    }
}

fn normalize_optional_path(path: Option<&Path>) -> Option<&Path> {
    path.filter(|p| !p.as_os_str().is_empty())
}

/// Returns `true` when `path` is a local HuggingFace checkpoint directory containing `config.json`.
#[must_use]
pub fn is_hf_model_dir(path: &Path) -> bool {
    path.is_dir() && path.join("config.json").is_file()
}

fn resolve_effective_draft_path(spec: &ModelSpec) -> Option<&Path> {
    if spec.spec_enabled == Some(false) {
        return None;
    }
    if let Some(dp) = normalize_optional_path(spec.draft_model.as_deref()) {
        return Some(dp);
    }
    has_available_draft(&spec.model, None).then_some(spec.model.as_path())
}

/// Applies a per-load speculative decoding override to `spec`.
///
/// - `None`: honors `spec.spec_enabled` (enabling explicit `draft_model` or embedded MTP when unset).
/// - `Some(false)`: clears `spec.draft_model = None` and sets `spec.spec_enabled = Some(false)` so
///   drafter VRAM is reclaimed.
/// - `Some(true)`: requires either a configured `draft_model` or embedded MTP weights in `spec.model`.
///
/// # Errors
///
/// Returns an error if speculative decoding is explicitly required and neither `draft_model` nor
/// embedded MTP weights are present.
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
                bail!(
                    "speculative decoding requested for '{model_id}', \
                     but no `draft_model` or embedded MTP weights are present"
                );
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
        tracing::warn!(
            cpu_model = %cpu_model,
            cpuset_cores,
            "no hardware_profile.json entry matches host CPU/cpuset; run `xedeek doctor --tune` to refresh"
        );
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

fn spec_decode_config(spec: &ModelSpec, has_draft: bool) -> SpecDecodeConfig {
    let default_k = if has_draft { 5 } else { 4 };
    let default_adaptive = if has_draft { "calibrated" } else { "streak" };
    SpecDecodeConfig {
        draft_k: spec.draft_k.unwrap_or(default_k).clamp(1, 7),
        adaptive_k: parse_adaptive_k_mode(spec.adaptive_k.as_deref().unwrap_or(default_adaptive)),
        draft_conf: spec.draft_conf.unwrap_or(0.05),
        lookup_chain: if spec.lookup_chain.unwrap_or(true) {
            3
        } else {
            0
        },
        use_prompt_lookup: !spec.no_prompt_lookup.unwrap_or(false),
    }
}

/// Default production/mock engine builder for `xedeek-cli`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultEngineBuilder;

impl DefaultEngineBuilder {
    /// Builds a [`ManagedEngine`] (or [`MockEngine`] when `mock_engine` is `true`)
    /// directly from a HuggingFace Safetensors directory specified by [`ModelSpec`].
    pub fn build(
        &self,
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

        let ple_quant = match spec.ple_quant.as_deref() {
            Some(raw) => PleRamQuant::parse(raw)
                .map_err(|e| anyhow::anyhow!("invalid ple_quant `{raw}`: {e}"))?,
            None => PleRamQuant::Bf16Direct,
        };

        let dispatch_policy = resolve_dispatch_policy(xdg);
        if let Some(policy) = dispatch_policy {
            xedeek_cpu_moe::set_cpu_moe_isa_policy(
                policy.cpu_moe_w4a16_isa,
                policy.cpu_moe_w3a16_isa,
            );
            tracing::info!(
                optimal_moe_cpu_threads = policy.optimal_moe_cpu_threads,
                w4a16_isa = %policy.cpu_moe_w4a16_isa,
                w3a16_isa = %policy.cpu_moe_w3a16_isa,
                "applied hardware_profile.json CPU MoE dispatch policy"
            );
        }

        let model_path = &spec.model;
        if model_path.as_os_str().is_empty() {
            bail!("model '{model_id}' has an empty `model` path in models.json");
        }
        let manifest = inspect_hf_dir(model_path).with_context(|| {
            format!(
                "failed to inspect HuggingFace model directory at {}",
                model_path.display()
            )
        })?;
        manifest.config.validate().with_context(|| {
            format!(
                "invalid HuggingFace model config in {}",
                model_path.display()
            )
        })?;

        let kernels_dir = xedeek_l0::resolve_kernels_path();
        let max_ctx = spec.max_ctx.unwrap_or(4096);
        let kv_quant_str = spec.kv_quant.as_deref().unwrap_or("q8");
        let kv_quant = KvQuantMode::from_str(kv_quant_str)
            .map_err(|e| anyhow::anyhow!("invalid kv_quant `{kv_quant_str}`: {e}"))?;
        let spec_cfg = spec_decode_config(spec, effective_draft.is_some());
        let family = manifest.family;
        let caps = family.capabilities();
        let max_batch_size = spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, caps.max_batch_size);
        let cpu_threads = effective_moe_cpu_threads(daemon_cfg.moe_cpu_threads, dispatch_policy);
        let kv_cache_dir = (daemon_cfg.kv_cache_disk_gb > 0.0)
            .then(|| daemon_cfg.effective_kv_cache_dir(xdg, model_id));
        let kv_cache_disk_gb = daemon_cfg.kv_cache_disk_gb;
        let kv_cache_ttl_hours = daemon_cfg.kv_cache_ttl_hours;
        let draft_reserve = if spec.spec_enabled == Some(false) {
            0
        } else {
            estimate_draft_vram_reserve_bytes(
                model_path,
                normalize_optional_path(spec.draft_model.as_deref()),
            )
        };

        warn_ignored_spec_options(model_id, family, spec);

        let engine: Arc<dyn ManagedEngine> = match family {
            ModelFamily::FlashNextMoe => {
                let loader_opts = FlashNextLoadOptions {
                    kernels_dir,
                    ple_quant,
                    max_ctx,
                    vram_cap_bytes: resolve_vram_cap_bytes(spec, xdg),
                    cpu_threads,
                    vram_extra_reserve_bytes: draft_reserve,
                    kv_cache_dir,
                    kv_cache_disk_gb,
                    kv_cache_ttl_hours,
                    max_batch_size,
                    cold_expert_spill_dir: Some(xdg.cache_dir.clone()),
                    cold_expert_backing: ColdExpertBackingOverride::parse_env(
                        std::env::var("XEDEEK_COLD_EXPERT_MMAP").ok().as_deref(),
                    ),
                    qsa_nvme_threshold_tokens: env_usize("XEDEEK_QSA_NVME_THRESHOLD_TOKENS"),
                    qsa_cold_window_pages: env_usize("XEDEEK_QSA_COLD_WINDOW_PAGES"),
                    ..FlashNextLoadOptions::default()
                };
                Arc::new(
                    FlashNextRunner::load_with_spec(
                        model_path,
                        &loader_opts,
                        effective_draft,
                        spec_cfg,
                    )
                    .with_context(|| {
                        format!(
                            "failed to load {} model from {}",
                            family.as_str(),
                            model_path.display()
                        )
                    })?,
                )
            }
            ModelFamily::Qwen38Dense => {
                let dense_opts = Qwen38DenseOptions {
                    kernels_dir,
                    max_ctx,
                    prefill_chunk_m: 256,
                    kv_cache_dir,
                    kv_cache_disk_gb,
                    kv_cache_ttl_hours,
                    max_batch_size,
                };
                match effective_draft {
                    Some(dp) => Arc::new(Qwen38DenseRunner::load_with_dflash2(
                        model_path,
                        dp,
                        &dense_opts,
                        spec_cfg,
                    )?),
                    None => Arc::new(Qwen38DenseRunner::load(model_path, &dense_opts)?),
                }
            }
            ModelFamily::InklingLoopedMoe => {
                let ink_opts = InklingLoadOptions {
                    kernels_dir,
                    max_ctx,
                    moe_top_p: spec.moe_top_p.unwrap_or(1.0),
                    moe_min_k: spec.moe_min_k.unwrap_or(2),
                    dspark_mtp_path: effective_draft.map(Path::to_path_buf),
                };
                Arc::new(ManagedCausalEngine::new(InklingRunner::load(
                    model_path, &ink_opts,
                )?))
            }
            ModelFamily::HybridMoe => {
                let hm_opts = HybridMoeOptions {
                    kernels_dir,
                    max_ctx,
                    max_chunk_m: 256,
                    hot_experts_per_layer: None,
                    cpu_threads,
                    vram_cap_bytes: resolve_vram_cap_bytes(spec, xdg),
                    vram_headroom_bytes: spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
                    vram_extra_reserve_bytes: draft_reserve,
                    kv_quant,
                    enable_eplb: true,
                    moe_top_p: spec.moe_top_p.unwrap_or(1.0),
                    moe_min_k: spec.moe_min_k.unwrap_or(2),
                    kv_cache_dir,
                    kv_cache_disk_gb,
                    kv_cache_ttl_hours,
                    max_batch_size,
                };
                match effective_draft {
                    Some(dp) => Arc::new(HybridMoeRunner::load_with_dflash2(
                        model_path, &hm_opts, dp, spec_cfg,
                    )?),
                    None => Arc::new(HybridMoeRunner::load(model_path, &hm_opts)?),
                }
            }
            ModelFamily::Qwen3Dense => {
                let q3_opts = Qwen3DenseOptions {
                    kernels_dir,
                    max_ctx,
                    prefill_chunk_m: 512,
                    kv_quant,
                    kv_cache_dir,
                    kv_cache_disk_gb,
                    kv_cache_ttl_hours,
                    max_batch_size,
                };
                match effective_draft {
                    Some(dp) => match detect_draft_family(dp).with_context(|| {
                        format!(
                            "failed to inspect HuggingFace draft directory at {}",
                            dp.display()
                        )
                    })? {
                        HfDraftFamily::Eagle3 => Arc::new(Qwen3DenseRunner::load_with_eagle3(
                            model_path, dp, &q3_opts, spec_cfg,
                        )?),
                        HfDraftFamily::DFlash2 => Arc::new(Qwen3DenseRunner::load_with_dflash2(
                            model_path, dp, &q3_opts, spec_cfg,
                        )?),
                        other => bail!(
                            "unsupported dense draft family {other:?} at {} (expected EAGLE-3 or DFlash2)",
                            dp.display()
                        ),
                    },
                    None => Arc::new(Qwen3DenseRunner::load(model_path, &q3_opts)?),
                }
            }
            ModelFamily::GptOssMoe => {
                let goss_opts = GptOssLoadOptions {
                    kernels_dir,
                    max_ctx,
                    prefill_chunk_m: 256,
                };
                Arc::new(GptOssRunner::load(model_path, &goss_opts)?)
            }
            ModelFamily::MlaMoe => {
                let mla_opts = MlaLoadOptions {
                    kernels_dir,
                    max_ctx,
                    prefill_chunk_m: 256,
                    hot_experts_per_layer: None,
                    cpu_threads,
                    vram_cap_bytes: resolve_vram_cap_bytes(spec, xdg),
                    vram_headroom_bytes: spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
                    enable_eplb: true,
                    kv_cache_dir,
                    kv_cache_disk_gb,
                    kv_cache_ttl_hours,
                };
                Arc::new(MlaMoeRunner::load(model_path, &mla_opts)?)
            }
            ModelFamily::Eagle3Draft => {
                bail!(
                    "model '{model_id}' at {} is an EAGLE-3 draft model and cannot be loaded as a target model",
                    model_path.display()
                );
            }
        };

        if let Some(tok_path) = resolve_tokenizer_path(&spec.model, spec.tokenizer.as_deref()) {
            match BpeTokenizer::from_file(&tok_path).map(|tok| tok.vocab_pieces()) {
                Ok(pieces) if !pieces.is_empty() => {
                    if let Err(err) = engine.set_vocab_pieces(Arc::new(pieces)) {
                        tracing::warn!(
                            model = %model_id,
                            error = %err,
                            "failed to attach tokenizer vocab pieces for json_object grammar masking"
                        );
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        model = %model_id,
                        path = %tok_path.display(),
                        error = %err,
                        "failed to extract vocab pieces from tokenizer.json"
                    );
                }
            }
        }

        let info = engine.runtime_info();
        tracing::info!(
            model = %model_path.display(),
            model_name = %info.model_name,
            spec = info.dflash2_enabled,
            load_ms = engine.load_ms(),
            max_ctx = info.max_ctx,
            hot_cap = info.hot_cap,
            vram_used_mib = info.vram_used_bytes / (1024 * 1024),
            "loaded engine"
        );
        Ok(engine)
    }
}

fn byte_level_char(b: u8) -> String {
    let is_direct = |v: u8| matches!(v, 33..=126 | 161..=172 | 174..=255);
    let cp = if is_direct(b) {
        u32::from(b)
    } else {
        256 + (0..b).filter(|&v| !is_direct(v)).count() as u32
    };
    char::from_u32(cp).unwrap_or('?').to_string()
}

/// Builds an in-memory byte-level BPE tokenizer used when `--mock-engine` runs
/// without an external tokenizer file.
pub fn build_mock_tokenizer() -> Result<Arc<BpeTokenizer>> {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_char(b), json!(b));
    }
    let added = json!([
        {"id": 300, "content": "<|endoftext|>", "special": true},
        {"id": 301, "content": "<|im_start|>", "special": true},
        {"id": 302, "content": "<|im_end|>", "special": true},
        {"id": 303, "content": "<think>", "special": false},
        {"id": 304, "content": "</think>", "special": false}
    ]);
    let spec: Value = json!({
        "model": { "type": "BPE", "vocab": vocab, "merges": [] },
        "added_tokens": added
    });
    let tok = BpeTokenizer::from_json_value(spec).context("failed to build mock tokenizer")?;
    Ok(Arc::new(tok))
}

/// Loads the tokenizer configured on `spec` (auto-probing `<model>/tokenizer.json` and
/// `<model>/tokenizer-compat/tokenizer.json`), or synthesizes a mock tokenizer when
/// `mock_engine` is `true` and no tokenizer file is present.
pub fn load_tokenizer_for_spec(spec: &ModelSpec, mock_engine: bool) -> Result<Arc<BpeTokenizer>> {
    if let Some(path) = resolve_tokenizer_path(&spec.model, spec.tokenizer.as_deref()) {
        let tok = BpeTokenizer::from_file(&path)
            .with_context(|| format!("failed to load tokenizer from {}", path.display()))?;
        return Ok(Arc::new(tok));
    }
    if mock_engine {
        return build_mock_tokenizer();
    }
    bail!(
        "model spec requires a `tokenizer` path or `tokenizer.json` inside {} unless `--mock-engine` is active",
        spec.model.display()
    )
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

    use super::{
        apply_spec_override, effective_moe_cpu_threads, normalize_optional_path,
        resolve_dispatch_policy, select_dispatch_policy_for,
    };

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
        let state_home = dir.path().join("state");
        let state_str = state_home.to_string_lossy().into_owned();
        let vars = BTreeMap::from([("XDG_STATE_HOME", state_str.as_str())]);
        let xdg = XdgPaths::resolve_with(|k| vars.get(k).map(OsString::from), Some(1000));

        assert_eq!(resolve_dispatch_policy(&xdg), None);
        assert_eq!(effective_moe_cpu_threads(0, None), 0);
        assert_eq!(effective_moe_cpu_threads(6, None), 6);

        let policy = DispatchPolicy {
            optimal_moe_cpu_threads: 8,
            cpu_moe_w4a16_isa: CpuIsaChoice::Avx2,
            cpu_moe_w3a16_isa: CpuIsaChoice::Avx512,
        };
        let mismatched_profile = HardwareProfile {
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
        };
        let mut store = HardwareProfileStore::new();
        store.upsert(mismatched_profile).expect("upsert");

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

        let host_profile = HardwareProfile {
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
        };
        store.upsert(host_profile).expect("upsert host profile");
        store.save(xdg.hardware_profile_path()).expect("save");

        let loaded = resolve_dispatch_policy(&xdg);
        assert_eq!(loaded, Some(policy));
        assert_eq!(effective_moe_cpu_threads(0, loaded), 8);
        assert_eq!(effective_moe_cpu_threads(12, loaded), 12);
    }

    #[test]
    fn apply_spec_override_honors_default_disable_and_require() {
        let mut with_draft = xedeek_core::ModelSpec::new("/models/qwen3-8b");
        with_draft.draft_model = Some(std::path::PathBuf::from("/models/qwen3-8b-dflash"));

        apply_spec_override("m", &mut with_draft, None).expect("default keeps draft");
        assert_eq!(
            with_draft.draft_model.as_deref(),
            Some(Path::new("/models/qwen3-8b-dflash"))
        );

        apply_spec_override("m", &mut with_draft, Some(true)).expect("require succeeds with draft");
        assert_eq!(
            with_draft.draft_model.as_deref(),
            Some(Path::new("/models/qwen3-8b-dflash"))
        );

        apply_spec_override("m", &mut with_draft, Some(false)).expect("disable clears draft");
        assert!(with_draft.draft_model.is_none());
        assert_eq!(with_draft.spec_enabled, Some(false));

        let err = apply_spec_override("m", &mut with_draft, Some(true))
            .expect_err("require without draft fails");
        assert!(err.to_string().contains("draft_model"));

        let mut persisted_off = xedeek_core::ModelSpec::new("/models/qwen3-8b");
        persisted_off.draft_model = Some(std::path::PathBuf::from("/models/qwen3-8b-dflash"));
        persisted_off.spec_enabled = Some(false);

        let mut re_enabled = persisted_off.clone();
        apply_spec_override("m", &mut re_enabled, Some(true))
            .expect("explicit true overrides persisted false");
        assert_eq!(
            re_enabled.draft_model.as_deref(),
            Some(Path::new("/models/qwen3-8b-dflash"))
        );
        assert_eq!(re_enabled.spec_enabled, Some(true));

        apply_spec_override("m", &mut persisted_off, None)
            .expect("None honors persisted spec_enabled=false");
        assert!(persisted_off.draft_model.is_none());
    }

    #[test]
    fn vram_cap_lookup_matches_device_and_driver_and_rejects_mismatch() {
        let mut store = xedeek_core::CalibrationStore::new();
        store
            .upsert(xedeek_core::VramCalibrationRecord {
                device: "Intel(R) Arc(TM) A770 Graphics".into(),
                driver: "l0-xe-7.0.0".into(),
                peak_no_evict_mb: 16_000,
                safe_cap_mb: 15_744,
            })
            .expect("upsert");

        let spec = xedeek_core::ModelSpec::new("/models/qwen4-35b-a3b");
        assert_eq!(
            super::resolve_vram_cap_bytes_for(
                &spec,
                &store,
                Some(("Intel(R) Arc(TM) A770 Graphics", "l0-xe-7.0.0")),
            ),
            Some(15_744 * 1024 * 1024)
        );
        assert_eq!(
            super::resolve_vram_cap_bytes_for(
                &spec,
                &store,
                Some(("Intel(R) Arc(TM) A770 Graphics", "l0-xe-6.12.0")),
            ),
            None
        );
        assert_eq!(super::resolve_vram_cap_bytes_for(&spec, &store, None), None);

        let mut override_spec = spec;
        override_spec.vram_cap_gb = Some(12.0);
        assert_eq!(
            super::resolve_vram_cap_bytes_for(&override_spec, &store, None),
            Some(12 * 1024 * 1024 * 1024)
        );
    }
}
