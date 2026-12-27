//! Direct HuggingFace Safetensors engine construction from [`ModelSpec`] + [`DaemonConfig`],
//! tokenizer loading, and speculative drafter VRAM reserve sizing.

pub mod mock;
pub mod traits;

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    CalibrationStore, DaemonConfig, DispatchPolicy, DraftSupport, EffectiveCapabilities,
    HardwareProfileStore, ModelConfig, ModelSpec, VramCalibrationLookupStatus, XdgPaths,
};
use xedeek_engine::compiled::CompiledLoadOptions;
use xedeek_engine::mla_moe::MlaLoadOptions;
use xedeek_engine::nemochonk::NemoChonkLoadOptions;
use xedeek_engine::paged_causal::PagedCausalOptions;
use xedeek_engine::policy::{
    evaluate_spec_roofline, SpecRooflineInput, SpecRooflineVerdict, SpecStrategy,
};
use xedeek_engine::spec_decode::{parse_adaptive_k_mode, SpecDecodeConfig};
use xedeek_engine::{
    CausalTarget, ColdExpertBackingOverride, CompiledRunner, FlashNextLoadOptions, FlashNextRunner,
    ManagedCausalEngine, MlaMoeRunner, NemoChonkRunner, PagedCausalRunner,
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

macro_rules! managed_engine_core {
    () => {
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
            Self::set_vocab_pieces(self, vocab)
                .map_err(|e| InferenceError::Execution(e.to_string()))
        }
    };
}

impl ManagedEngine for FlashNextRunner {
    managed_engine_core!();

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
    managed_engine_core!();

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
        .map_err(|e| InferenceError::Execution(e.to_string()))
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
    let store = CalibrationStore::load_or_empty(xdg.calibration_path())
        .map_err(|err| {
            tracing::warn!(path = %xdg.calibration_path().display(), error = %err, "failed to read calibration.json; falling back to auto VRAM probe");
        })
        .ok()
        .filter(|s| !s.is_empty())?;
    let gpu = probe_active_gpu_fingerprint();
    resolve_vram_cap_bytes_for(
        spec,
        &store,
        gpu.as_ref().map(|(d, drv)| (d.as_str(), drv.as_str())),
    )
}

fn warn_ignored_spec_options(
    model_id: &str,
    label: &str,
    caps: EffectiveCapabilities,
    spec: &ModelSpec,
) {
    if spec.l2_cache_mb.is_some() {
        tracing::warn!(model = %model_id, "l2_cache_mb is deprecated and ignored in 2-tier (L1 VRAM + L2 NVMe) mode; configure kv_cache_disk_gb in daemon.json");
    }
    let ignored: Vec<_> = [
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
        tracing::warn!(model = %model_id, arch = label, ignored_fields = %ignored.join(", "), "models.json specifies options unsupported by this model plan/backend");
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

fn validate_zero_host_kv(
    model_id: &str,
    label: &str,
    caps: EffectiveCapabilities,
    zero_host_kv: bool,
    kv_cache_dir: Option<&Path>,
) -> Result<()> {
    if !zero_host_kv {
        return Ok(());
    }
    if !caps.supports_zero_host_kv {
        bail!("--zero-host-kv is not supported for {label} ('{model_id}')");
    }
    if kv_cache_dir.is_none_or(|p| p.as_os_str().is_empty()) {
        bail!(
            "--zero-host-kv requires an NVMe spill/cache directory for '{model_id}' (set kv_cache_disk_gb > 0 in daemon.json)"
        );
    }
    Ok(())
}

fn validate_draft(
    model_id: &str,
    label: &str,
    caps: EffectiveCapabilities,
    model_path: &Path,
    effective_draft: Option<&Path>,
) -> Result<()> {
    let Some(dp) = effective_draft else {
        return Ok(());
    };
    match caps.draft_support {
        DraftSupport::Unsupported => bail!(
            "speculative decoding (--draft-model) is not supported for {label} ('{model_id}')"
        ),
        DraftSupport::EmbeddedMtpOnly if dp != model_path && !dir_has_embedded_mtp(dp) => bail!(
            "{label} ('{model_id}') only supports embedded Qwen4 MTP weights; external DFlash2 drafters are not supported ({})",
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
            let forced = spec.spec_enabled == Some(true);
            let speedup = format!("{predicted_speedup:.2}x");
            if forced {
                tracing::warn!(model = %model_id, strategy = strategy.as_str(), predicted_speedup = %speedup, reason, "speculative decoding explicitly forced despite negative roofline prediction");
            } else {
                tracing::info!(model = %model_id, strategy = strategy.as_str(), predicted_speedup = %speedup, reason, "gating negative-speedup speculative path in auto mode (pass --spec to force)");
            }
            forced.then_some(draft_path)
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

/// Expands CPU MoE threads to all physical cores on single-CCD hosts for architectures whose
/// prefill benefits beyond the DDR5 bandwidth-knee count in `hardware_profile.json`.
fn effective_single_ccd_cpu_threads(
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
    let default_k = if has_draft { 5 } else { 4 };
    let default_mode = if has_draft { "calibrated" } else { "streak" };
    SpecDecodeConfig {
        draft_k: spec.draft_k.unwrap_or(default_k).clamp(1, 7),
        adaptive_k: parse_adaptive_k_mode(spec.adaptive_k.as_deref().unwrap_or(default_mode)),
        draft_conf: spec.draft_conf.unwrap_or(0.05),
        lookup_chain: usize::from(spec.lookup_chain.unwrap_or(true)) * 3,
        use_prompt_lookup: !spec.no_prompt_lookup.unwrap_or(false),
    }
}

struct EngineBuildContext<'a> {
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
    zero_host_kv: bool,
}

impl EngineBuildContext<'_> {
    fn vram_headroom_bytes(&self) -> usize {
        self.spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024
    }

    fn paged_causal_options(self, prefill_chunk_m: usize) -> PagedCausalOptions {
        let vram_headroom_bytes = self.vram_headroom_bytes();
        PagedCausalOptions {
            kernels_dir: self.kernels_dir,
            max_ctx: self.max_ctx,
            prefill_chunk_m,
            weight_precision: self.weight_precision,
            kv_quant: self.kv_quant,
            kv_cache_dir: self.kv_cache_dir,
            kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
            kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
            max_batch_size: self.max_batch_size,
            cpu_threads: self.cpu_threads,
            vram_cap_bytes: self.vram_cap_bytes,
            vram_headroom_bytes,
            vram_extra_reserve_bytes: self.draft_reserve,
            moe_top_p: self.spec.moe_top_p.unwrap_or(1.0),
            moe_min_k: self.spec.moe_min_k.unwrap_or(2),
            zero_host_kv: self.zero_host_kv,
            ..PagedCausalOptions::default()
        }
    }

    fn load_tier1_causal(self, caps: EffectiveCapabilities) -> Result<Arc<dyn ManagedEngine>> {
        let (model_path, effective_draft, spec_cfg) =
            (self.model_path, self.effective_draft, self.spec_cfg);
        let opts = self.paged_causal_options(caps.default_prefill_chunk_m);
        Ok(match effective_draft {
            Some(dp) if caps.draft_support == DraftSupport::Eagle3OrDFlash2 => {
                match detect_draft_family(dp).with_context(|| {
                    format!("failed to inspect HuggingFace draft directory at {}", dp.display())
                })? {
                    HfDraftFamily::Eagle3 => Arc::new(PagedCausalRunner::load_with_eagle3(model_path, dp, &opts, spec_cfg)?),
                    HfDraftFamily::DFlash2 => Arc::new(PagedCausalRunner::load_with_dflash2(model_path, dp, &opts, spec_cfg)?),
                    other => bail!("unsupported dense draft family {other:?} at {} (expected EAGLE-3 or DFlash2)", dp.display()),
                }
            }
            Some(dp) => Arc::new(PagedCausalRunner::load_with_dflash2(model_path, dp, &opts, spec_cfg)?),
            None => Arc::new(PagedCausalRunner::load(model_path, &opts)?),
        })
    }

    fn flash_next_options(&self) -> FlashNextLoadOptions {
        FlashNextLoadOptions {
            weight_precision: self.weight_precision,
            kernels_dir: self.kernels_dir.clone(),
            ple_quant: self.ple_quant,
            max_ctx: self.max_ctx,
            vram_cap_bytes: self.vram_cap_bytes,
            cpu_threads: self.cpu_threads,
            vram_extra_reserve_bytes: self.draft_reserve,
            kv_cache_dir: self.kv_cache_dir.clone(),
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
            zero_host_kv: self.zero_host_kv,
            ..FlashNextLoadOptions::default()
        }
    }

    fn load_route(
        self,
        route: EngineRoute,
        family_label: &str,
        caps: EffectiveCapabilities,
    ) -> Result<Arc<dyn ManagedEngine>> {
        let vram_headroom_bytes = self.vram_headroom_bytes();
        let prefill_chunk_m = caps.default_prefill_chunk_m;
        match route {
            EngineRoute::FlashNextSoL => {
                let opts = self.flash_next_options();
                Ok(Arc::new(
                    FlashNextRunner::load_with_spec(
                        self.model_path,
                        &opts,
                        self.effective_draft,
                        self.spec_cfg,
                    )
                    .with_context(|| {
                        format!(
                            "failed to load {family_label} model from {}",
                            self.model_path.display()
                        )
                    })?,
                ))
            }
            EngineRoute::ComposableTier1 => self.load_tier1_causal(caps),
            EngineRoute::Compiled => Ok(Arc::new(CompiledRunner::load(
                self.model_path,
                &CompiledLoadOptions {
                    kernels_dir: self.kernels_dir,
                    max_ctx: self.max_ctx,
                    prefill_chunk_m,
                    max_batch_size: self.max_batch_size,
                    kv_quant: self.kv_quant,
                    kv_cache_dir: self.kv_cache_dir,
                    kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
                    kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
                    hot_order_cache_dir: Some(self.xdg.cache_dir.clone()),
                    cpu_threads: self.cpu_threads,
                    zero_host_kv: self.zero_host_kv,
                    moe_top_p: self.spec.moe_top_p.unwrap_or(1.0),
                    moe_min_k: self.spec.moe_min_k.unwrap_or(2),
                    ..CompiledLoadOptions::default()
                },
            )?)),
            EngineRoute::MlaSpecialized => Ok(Arc::new(MlaMoeRunner::load(
                self.model_path,
                &MlaLoadOptions {
                    kernels_dir: self.kernels_dir,
                    max_ctx: self.max_ctx,
                    prefill_chunk_m,
                    cpu_threads: self.cpu_threads,
                    vram_cap_bytes: self.vram_cap_bytes,
                    vram_headroom_bytes,
                    kv_cache_dir: self.kv_cache_dir,
                    kv_cache_disk_gb: self.daemon_cfg.kv_cache_disk_gb,
                    kv_cache_ttl_hours: self.daemon_cfg.kv_cache_ttl_hours,
                    zero_host_kv: self.zero_host_kv,
                    ..MlaLoadOptions::default()
                },
            )?)),
            EngineRoute::NemoChonkSpecialized => {
                let cpu_threads = if caps.prefer_all_physical_cores_single_ccd {
                    let topo = xedeek_cpu_moe::detect_cpu_topology();
                    effective_single_ccd_cpu_threads(
                        self.daemon_cfg.moe_cpu_threads,
                        self.cpu_threads,
                        &topo,
                    )
                } else {
                    self.cpu_threads
                };
                Ok(Arc::new(NemoChonkRunner::load(
                    self.model_path,
                    &NemoChonkLoadOptions {
                        kernels_dir: self.kernels_dir,
                        max_ctx: self.max_ctx,
                        prefill_chunk_m,
                        cpu_threads,
                        vram_cap_bytes: self.vram_cap_bytes,
                        vram_headroom_bytes,
                        load_mtp: self.effective_draft.is_some(),
                        mtp_draft_k: self.spec.draft_k.map_or(3, |k| k.clamp(1, 3)),
                        mtp_adaptive_k: self.spec_cfg.adaptive_k,
                        kv_cache_dir: self.kv_cache_dir,
                        ..NemoChonkLoadOptions::default()
                    },
                )?))
            }
        }
    }
}

fn effective_weight_precision(
    spec: &ModelSpec,
    route: EngineRoute,
    is_gguf: bool,
) -> WeightPrecision {
    spec.weight_precision.unwrap_or(match route {
        EngineRoute::MlaSpecialized | EngineRoute::Compiled if is_gguf => WeightPrecision::Q8,
        _ => WeightPrecision::Native,
    })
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
    let raw_reserve = effective_draft.map_or(0, |_| {
        estimate_draft_vram_reserve_bytes(
            &spec.model,
            normalize_optional_path(spec.draft_model.as_deref()),
        )
    });
    let effective_draft = gate_draft_by_roofline(
        model_id,
        cfg,
        effective_roofline_weight_dtype(spec, manifest_gu_dtype),
        spec,
        effective_draft,
        raw_reserve,
        vram_cap_bytes.unwrap_or(15 * 1024 * 1024 * 1024),
    );
    let draft_reserve = if effective_draft.is_some() {
        raw_reserve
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
        let is_gguf = is_gguf_model_path(model_path);
        let mut ctx = EngineBuildContext {
            model_path,
            spec,
            daemon_cfg,
            xdg,
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: spec.max_ctx.unwrap_or(4096),
            weight_precision: spec.weight_precision.unwrap_or_default(),
            ple_quant,
            kv_quant,
            kv_cache_dir: (daemon_cfg.kv_cache_disk_gb > 0.0)
                .then(|| daemon_cfg.effective_kv_cache_dir(xdg, model_id)),
            max_batch_size: 1,
            cpu_threads: effective_moe_cpu_threads(daemon_cfg.moe_cpu_threads, dispatch_policy),
            vram_cap_bytes: None,
            effective_draft: None,
            draft_reserve: 0,
            spec_cfg: SpecDecodeConfig::default(),
            zero_host_kv: spec.zero_host_kv.unwrap_or(daemon_cfg.zero_host_kv),
        };

        let manifest = match inspect_model_path(model_path) {
            Ok(m) => m,
            Err(inspect_err) if is_gguf => {
                return Err(anyhow::Error::new(inspect_err).context(format!(
                    "failed to inspect GGUF checkpoint at {}",
                    model_path.display()
                )));
            }
            Err(legacy_err) => {
                let engine = load_sniffed_fallback(model_id, ctx, &legacy_err)?;
                return Ok(finalize_loaded_engine(model_id, model_path, spec, engine));
            }
        };
        let plan = ModelPlan::from_config(&manifest.config).with_context(|| {
            format!(
                "invalid HuggingFace model config in {}",
                model_path.display()
            )
        })?;
        let family = manifest.family;
        let Some(route) = EngineRoute::from_plan(&plan) else {
            bail!(
                "model '{model_id}' at {} is an {} draft model and cannot be loaded as a target model",
                model_path.display(),
                family.display_name()
            );
        };
        let caps = plan.effective_capabilities(route);
        validate_draft(
            model_id,
            family.display_name(),
            caps,
            model_path,
            effective_draft,
        )?;
        validate_zero_host_kv(
            model_id,
            family.display_name(),
            caps,
            ctx.zero_host_kv,
            ctx.kv_cache_dir.as_deref(),
        )?;
        ctx.vram_cap_bytes = resolve_vram_cap_bytes(spec, xdg);
        (ctx.effective_draft, ctx.draft_reserve, ctx.spec_cfg) = resolve_gated_draft(
            model_id,
            &manifest.config,
            Some(manifest.gu_dtype),
            spec,
            effective_draft,
            ctx.vram_cap_bytes,
        );
        ctx.max_batch_size = spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, caps.max_batch_size);

        warn_ignored_spec_options(model_id, family.as_str(), caps, spec);
        ctx.weight_precision = effective_weight_precision(spec, route, is_gguf);
        xedeek_hf::precision::validate_precision(family, ctx.weight_precision)?;

        let engine = ctx.load_route(route, family.as_str(), caps)?;
        Ok(finalize_loaded_engine(model_id, model_path, spec, engine))
    }
}

fn load_sniffed_fallback(
    model_id: &str,
    mut ctx: EngineBuildContext<'_>,
    legacy_err: &xedeek_hf::HfError,
) -> Result<Arc<dyn ManagedEngine>> {
    let model_path = ctx.model_path;
    let sniffed = ModelSniffer::sniff_dir(model_path).with_context(|| {
        format!(
            "failed to inspect HuggingFace model directory at {} (legacy error: {legacy_err})",
            model_path.display()
        )
    })?;
    match EngineRoute::from_plan(&sniffed.plan) {
        Some(EngineRoute::ComposableTier1) => {
            let caps = sniffed
                .plan
                .effective_capabilities(EngineRoute::ComposableTier1);
            validate_zero_host_kv(
                model_id,
                "auto-sniffed",
                caps,
                ctx.zero_host_kv,
                ctx.kv_cache_dir.as_deref(),
            )?;
            warn_ignored_spec_options(model_id, "auto-sniffed", caps, ctx.spec);
            ctx.max_batch_size = ctx
                .spec
                .max_batch_size
                .unwrap_or(ctx.daemon_cfg.max_batch_size)
                .clamp(1, caps.max_batch_size);
            ctx.vram_cap_bytes = resolve_vram_cap_bytes(ctx.spec, ctx.xdg);
            let opts = ctx.paged_causal_options(caps.default_prefill_chunk_m);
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
            "auto-sniffed model '{model_id}' at {} resolved to route {other:?}, but legacy inspection failed: {legacy_err}",
            model_path.display()
        ),
    }
}

fn load_embedded_gguf_tokenizer(path: &Path, spec: &ModelSpec) -> Result<ModelTokenizer> {
    let gguf = GgufLoader::open(path)
        .with_context(|| format!("failed to open GGUF checkpoint at {}", path.display()))?;
    ModelTokenizer::from_gguf(&gguf, spec.chat_protocol).with_context(|| {
        format!(
            "failed to load embedded GGUF tokenizer from {}",
            path.display()
        )
    })
}

fn extract_vocab_pieces_for_spec(model_id: &str, spec: &ModelSpec) -> Option<Vec<Vec<u8>>> {
    let explicit = normalize_optional_path(spec.tokenizer.as_deref());
    let (res, path, label) = if explicit.is_none() && is_gguf_model_path(&spec.model) {
        (
            load_embedded_gguf_tokenizer(&spec.model, spec).map(|t| t.vocab_pieces()),
            spec.model.clone(),
            "embedded GGUF tokenizer",
        )
    } else {
        let p = resolve_tokenizer_path(&spec.model, explicit)?;
        (
            xedeek_hf::tokenizer::BpeTokenizer::from_file(&p)
                .map(|t| t.vocab_pieces())
                .map_err(anyhow::Error::new),
            p,
            "tokenizer.json",
        )
    };
    res.map_err(|err| {
        tracing::warn!(model = %model_id, path = %path.display(), error = %err, "failed to extract vocab pieces from {label}");
    })
    .ok()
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
    let explicit = normalize_optional_path(spec.tokenizer.as_deref());
    if explicit.is_none() && is_gguf_model_path(&spec.model) {
        return Ok(Arc::new(load_embedded_gguf_tokenizer(&spec.model, spec)?));
    }
    if let Some(path) = resolve_tokenizer_path(&spec.model, explicit) {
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
        assert_eq!(effective_single_ccd_cpu_threads(0, 4, &single_ccd), 6);
        assert_eq!(effective_single_ccd_cpu_threads(0, 0, &single_ccd), 6);
        assert_eq!(effective_single_ccd_cpu_threads(3, 4, &single_ccd), 3);
        assert_eq!(effective_single_ccd_cpu_threads(0, 12, &multi_ccd), 12);
        assert_eq!(effective_single_ccd_cpu_threads(16, 12, &multi_ccd), 16);
        assert_eq!(effective_single_ccd_cpu_threads(0, 4, &unknown_l3), 8);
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

    fn caps_for_route(route: EngineRoute) -> EffectiveCapabilities {
        let b = route.backend_capabilities();
        EffectiveCapabilities {
            supports_ple_quant: b.supports_ple_quant,
            supports_kv_quant: b.supports_kv_quant,
            supports_vram_headroom: b.supports_vram_headroom,
            supports_moe_pruning: b.supports_moe_pruning,
            supports_zero_host_kv: b.supports_zero_host_kv,
            supports_inplace_rewind: b.supports_inplace_rewind,
            max_batch_size: b.max_batch_size,
            draft_support: b.draft_support,
            default_prefill_chunk_m: b.default_prefill_chunk_m,
            prefer_all_physical_cores_single_ccd: b.prefer_all_physical_cores_single_ccd,
        }
    }

    #[test]
    fn validate_draft_rejects_inkling_and_flash_next_external_dflash2() {
        let model = Path::new("/tmp/target-model");
        let draft = Path::new("/tmp/external-dflash2");
        let mut ink_cfg = ModelConfig {
            num_hidden_layers: 4,
            hidden_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            ..ModelConfig::default()
        };
        ink_cfg.residual.attnres_block_size = 2;
        ink_cfg.residual.loop_start_layer = 1;
        ink_cfg.residual.loop_end_layer = 3;
        ink_cfg.residual.loop_count = 2;
        ink_cfg.moe.num_experts = 64;
        ink_cfg.moe.num_experts_per_tok = 4;
        ink_cfg.moe.moe_intermediate_size = 1024;
        let ink_caps = ModelPlan::from_config(&ink_cfg)
            .expect("inkling plan")
            .effective_capabilities(EngineRoute::Compiled);
        let fn_caps = ModelPlan::from_config(&ModelConfig::qwen38_flash_next())
            .expect("flash-next plan")
            .effective_capabilities(EngineRoute::FlashNextSoL);
        let tier1_caps = caps_for_route(EngineRoute::ComposableTier1);

        assert!(validate_draft("inkling", "Inkling-2-Mini", ink_caps, model, None).is_ok());
        assert!(
            validate_draft("inkling", "Inkling-2-Mini", ink_caps, model, Some(draft))
                .unwrap_err()
                .to_string()
                .contains("Inkling")
        );
        assert!(validate_draft("flash-next", "FlashNext", fn_caps, model, Some(model)).is_ok());
        assert!(
            validate_draft("flash-next", "FlashNext", fn_caps, model, Some(draft))
                .unwrap_err()
                .to_string()
                .contains("DFlash2")
        );
        assert!(validate_draft(
            "qwen3.5-27b",
            "Qwen3.8-Dense",
            tier1_caps,
            model,
            Some(draft)
        )
        .is_ok());
    }

    #[test]
    fn effective_weight_precision_defaults_gguf_mla_and_gpt_oss_to_q8() {
        let unset = ModelSpec::new("/models/m.gguf");
        assert_eq!(
            effective_weight_precision(&unset, EngineRoute::MlaSpecialized, true),
            WeightPrecision::Q8
        );
        assert_eq!(
            effective_weight_precision(&unset, EngineRoute::Compiled, true),
            WeightPrecision::Q8
        );
        assert_eq!(
            effective_weight_precision(&unset, EngineRoute::MlaSpecialized, false),
            WeightPrecision::Native
        );
        assert_eq!(
            effective_weight_precision(&unset, EngineRoute::Compiled, false),
            WeightPrecision::Native
        );
        assert_eq!(
            effective_weight_precision(&unset, EngineRoute::ComposableTier1, true),
            WeightPrecision::Native
        );

        let mut explicit_w4 = unset;
        explicit_w4.weight_precision = Some(WeightPrecision::W4);
        assert_eq!(
            effective_weight_precision(&explicit_w4, EngineRoute::MlaSpecialized, true),
            WeightPrecision::W4
        );
    }

    #[test]
    fn validate_zero_host_kv_checks_plan_backend_support_and_nvme_dir() {
        let dir = Path::new("/tmp/xedeek-kv");
        let fn_caps = caps_for_route(EngineRoute::FlashNextSoL);
        let mla_caps = caps_for_route(EngineRoute::MlaSpecialized);
        let tier1_caps = caps_for_route(EngineRoute::ComposableTier1);
        let compiled_caps = caps_for_route(EngineRoute::Compiled);
        let nc_caps = caps_for_route(EngineRoute::NemoChonkSpecialized);

        assert!(validate_zero_host_kv("m", "FlashNext", fn_caps, true, Some(dir)).is_ok());
        assert!(validate_zero_host_kv("m", "MLA-MoE", mla_caps, true, Some(dir)).is_ok());
        assert!(validate_zero_host_kv("m", "Tier1", tier1_caps, true, Some(dir)).is_ok());
        assert!(validate_zero_host_kv("m", "Compiled", compiled_caps, true, Some(dir)).is_ok());
        assert!(validate_zero_host_kv("m", "NemoChonk", nc_caps, true, Some(dir)).is_err());
        assert!(validate_zero_host_kv("m", "FlashNext", fn_caps, true, None).is_err());
        assert!(validate_zero_host_kv("m", "NemoChonk", nc_caps, false, None).is_ok());
    }
}
