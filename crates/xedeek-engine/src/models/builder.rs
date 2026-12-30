//! Compiled engine assembly (`EngineBuilder`), VRAM calibration & dispatch-policy resolution,
//! KV residency planning, and static roofline speculative draft gating.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    DcBoxConfig, DraftSupport, EffectiveCapabilities, ModelConfig, ModelSpec, TensorDType,
};
use xedeek_model_io::sniffer::ModelSniffer;
use xedeek_model_io::{
    detect_draft_family, dir_has_embedded_mtp, estimate_draft_vram_reserve_bytes,
    has_available_draft, inspect_model_path, is_gguf_model_path, HfDirManifest, HfDraftFamily,
    PleRamQuant,
};
use xedeek_sys::{
    CalibrationStore, DispatchPolicy, HardwareProfileStore, VramCalibrationLookupStatus, XdgPaths,
};

use crate::causal_actor::CompiledRunner;
use crate::causal_target::{parse_adaptive_k_mode, SpecDecodeConfig};
use crate::models::compiled::CompiledLoadOptions;
use crate::policy::host_memory::ColdExpertBackingOverride;
use crate::policy::{evaluate_spec_roofline, SpecRooflineInput, SpecRooflineVerdict, SpecStrategy};
use crate::EngineError;

type GpuFingerprintProbe<'a> = Box<dyn FnOnce() -> Option<(String, String)> + 'a>;

/// Runtime default overrides supplied by the host daemon/CLI to [`EngineBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct EngineRuntimeDefaults<'a> {
    /// CPU thread count for hybrid MoE expert execution (`0` = auto-detect).
    pub moe_cpu_threads: usize,
    /// Pre-resolved per-model NVMe KV prefix cache directory (when disk caching is enabled).
    pub kv_cache_dir: Option<&'a Path>,
    /// Maximum NVMe KV prefix cache disk budget in GiB (`0.0` disables disk cache).
    pub kv_cache_disk_gb: f64,
    /// NVMe KV prefix cache entry time-to-live in hours.
    pub kv_cache_ttl_hours: f64,
    /// Default maximum continuous-batching concurrency.
    pub max_batch_size: usize,
    /// Default toggle enabling zero-Host-USM direct-to-NVMe cold KV spilling.
    pub zero_host_kv: bool,
    /// Optional default `DC-Box` dual-channel sparse KV page selection configuration.
    pub dc_box: Option<DcBoxConfig>,
}

/// Inputs required to assemble a [`CompiledRunner`] from a [`ModelSpec`] and [`EngineRuntimeDefaults`].
#[derive(Debug, Clone, Copy)]
pub struct EngineBuildConfig<'a> {
    /// Logical model identifier (used for diagnostics and cache subdirectories).
    pub model_id: &'a str,
    /// Resolved model specification from `models.json` or CLI flags.
    pub spec: &'a ModelSpec,
    /// Active runtime default settings.
    pub runtime: EngineRuntimeDefaults<'a>,
    /// XDG cache/state directory layout.
    pub xdg: &'a XdgPaths,
}

/// High-level builder assembling [`CompiledRunner`] from [`ModelSpec`] + [`EngineRuntimeDefaults`].
pub struct EngineBuilder<'a> {
    cfg: EngineBuildConfig<'a>,
    gpu_probe: Option<GpuFingerprintProbe<'a>>,
}

impl<'a> EngineBuilder<'a> {
    /// Creates an [`EngineBuilder`] from individual configuration inputs.
    #[must_use]
    pub fn new(
        model_id: &'a str,
        spec: &'a ModelSpec,
        runtime: EngineRuntimeDefaults<'a>,
        xdg: &'a XdgPaths,
    ) -> Self {
        Self::from_config(EngineBuildConfig {
            model_id,
            spec,
            runtime,
            xdg,
        })
    }

    /// Creates an [`EngineBuilder`] from a packaged [`EngineBuildConfig`].
    #[must_use]
    pub fn from_config(cfg: EngineBuildConfig<'a>) -> Self {
        Self {
            cfg,
            gpu_probe: None,
        }
    }

    /// Attaches a lazy `(device_name, driver_string)` probe used to match `calibration.json`.
    #[must_use]
    pub fn with_gpu_fingerprint_probe(
        mut self,
        probe: impl FnOnce() -> Option<(String, String)> + 'a,
    ) -> Self {
        self.gpu_probe = Some(Box::new(probe));
        self
    }

    /// Resolves budgets, validates capabilities/drafting/KV residency, and loads [`CompiledRunner`].
    pub fn build(self) -> Result<CompiledRunner, EngineError> {
        let cfg = self.cfg;
        let model_path = &cfg.spec.model;
        if model_path.as_os_str().is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "model '{}' has an empty `model` path in models.json",
                cfg.model_id
            )));
        }
        let (ple_quant, kv_quant) = parse_quant_modes(cfg.spec)?;
        let cpu_threads =
            effective_moe_cpu_threads(cfg.runtime.moe_cpu_threads, apply_dispatch_policy(cfg.xdg));
        let kv_cache_dir = (cfg.runtime.kv_cache_disk_gb > 0.0).then(|| {
            cfg.runtime.kv_cache_dir.map_or_else(
                || cfg.xdg.kv_cache_dir_for_model(cfg.model_id),
                Path::to_path_buf,
            )
        });
        let zero_host_kv = cfg.spec.zero_host_kv.unwrap_or(cfg.runtime.zero_host_kv);
        let is_gguf = is_gguf_model_path(model_path);

        let manifest = match inspect_model_path(model_path) {
            Ok(m) => m,
            Err(err) if is_gguf => {
                return Err(EngineError::Runtime(format!(
                    "failed to inspect GGUF checkpoint at {}: {err}",
                    model_path.display()
                )));
            }
            Err(legacy_err) => {
                return load_sniffed_fallback(
                    cfg,
                    &legacy_err,
                    (ple_quant, kv_quant, kv_cache_dir, zero_host_kv, cpu_threads),
                    self.gpu_probe,
                );
            }
        };
        let plan = ModelPlan::from_config(&manifest.config)?;
        let family = manifest.family;
        let Some(route) = EngineRoute::from_plan(&plan) else {
            return Err(EngineError::InvalidInput(format!(
                "model '{}' at {} is an {} draft model and cannot be loaded as a target model",
                cfg.model_id,
                model_path.display(),
                family.display_name()
            )));
        };
        let caps = plan.effective_capabilities(route);
        let raw_draft = resolve_effective_draft_path_for_caps(cfg.spec, caps.draft_support);
        validate_draft(
            cfg.model_id,
            family.display_name(),
            caps,
            model_path,
            raw_draft,
        )?;
        validate_zero_host_kv(
            cfg.model_id,
            family.display_name(),
            caps,
            zero_host_kv,
            kv_cache_dir.as_deref(),
        )?;
        let vram_cap = resolve_vram_cap_bytes(cfg.spec, cfg.xdg, self.gpu_probe);
        let (draft, draft_reserve, spec_cfg) = resolve_gated_draft(
            cfg.model_id,
            &manifest.config,
            Some(manifest.gu_dtype),
            cfg.spec,
            raw_draft,
            vram_cap,
        );
        warn_ignored_spec_options(cfg.model_id, family.as_str(), caps, cfg.spec);
        let wp = effective_weight_precision(cfg.spec);
        xedeek_model_io::precision::validate_precision(family, wp)?;
        let opts = build_compiled_options(
            cfg,
            caps,
            (ple_quant, kv_quant, wp),
            (kv_cache_dir, zero_host_kv, cpu_threads),
            (vram_cap, draft_reserve, draft.is_some()),
            spec_cfg,
        );
        match route {
            EngineRoute::Compiled => load_compiled_runner(model_path, &opts, caps, draft, spec_cfg),
        }
    }
}

/// Applies a per-load speculative decoding override to `spec`.
pub fn apply_spec_override(
    model_id: &str,
    spec: &mut ModelSpec,
    spec_enabled: Option<bool>,
) -> Result<(), EngineError> {
    match spec_enabled.or(spec.spec_enabled) {
        None => Ok(()),
        Some(false) => {
            spec.draft_model = None;
            spec.spec_enabled = Some(false);
            Ok(())
        }
        Some(true) => {
            if !has_available_draft(&spec.model, spec.draft_model.as_deref()) {
                return Err(EngineError::InvalidInput(format!(
                    "speculative decoding requested for '{model_id}', but no `draft_model` or embedded MTP weights are present"
                )));
            }
            spec.spec_enabled = Some(true);
            Ok(())
        }
    }
}

/// Returns the non-empty optional path slice if present.
#[must_use]
pub fn normalize_optional_path(path: Option<&Path>) -> Option<&Path> {
    path.filter(|p| !p.as_os_str().is_empty())
}

/// Resolves the effective draft model path (external or embedded MTP) before roofline gating.
#[must_use]
pub fn resolve_effective_draft_path(spec: &ModelSpec) -> Option<&Path> {
    let available = has_available_draft(&spec.model, spec.draft_model.as_deref());
    (available && spec.speculation_enabled(available))
        .then(|| normalize_optional_path(spec.draft_model.as_deref()).unwrap_or(&spec.model))
}

/// Resolves the effective draft path given model-plan `draft_support`.
///
/// Families with [`DraftSupport::EmbeddedMtp`] (such as NemoChonk) run their embedded MTP
/// drafter by default under `weight_precision=auto` unless explicitly disabled or forced to
/// `native`, whereas [`DraftSupport::EmbeddedMtpOnly`] (Qwen4) remains gated behind explicit
/// `w4`/`w4-conservative` or `spec_enabled=true`.
fn resolve_effective_draft_path_for_caps(
    spec: &ModelSpec,
    draft_support: DraftSupport,
) -> Option<&Path> {
    if let Some(dp) = resolve_effective_draft_path(spec) {
        return Some(dp);
    }
    (draft_support == DraftSupport::EmbeddedMtp
        && spec.spec_enabled.is_none()
        && spec.draft_model.is_none()
        && spec.weight_precision != Some(WeightPrecision::Native)
        && has_available_draft(&spec.model, None))
    .then_some(spec.model.as_path())
}

/// Resolves whether speculative decoding will be active after applying the static roofline gate.
#[must_use]
pub fn effective_spec_enabled(
    model_id: &str,
    spec: &ModelSpec,
    xdg: &XdgPaths,
    manifest: Option<&HfDirManifest>,
    gpu_fingerprint_probe: impl FnOnce() -> Option<(String, String)>,
) -> bool {
    let Some(m) = manifest else {
        return resolve_effective_draft_path(spec).is_some();
    };
    let draft_support = ModelPlan::from_config(&m.config)
        .ok()
        .and_then(|plan| {
            let route = EngineRoute::from_plan(&plan)?;
            Some(plan.effective_capabilities(route).draft_support)
        })
        .unwrap_or(DraftSupport::None);
    let raw_draft = resolve_effective_draft_path_for_caps(spec, draft_support);
    let vram_cap = resolve_vram_cap_bytes(spec, xdg, Some(Box::new(gpu_fingerprint_probe)));
    resolve_gated_draft(
        model_id,
        &m.config,
        Some(m.gu_dtype),
        spec,
        raw_draft,
        vram_cap,
    )
    .0
    .is_some()
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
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
                active_device = %device, active_driver = %driver,
                cached_device = %lookup.record.device, cached_driver = %lookup.record.driver,
                "calibration.json does not match active GPU/driver; run `xedeek doctor --tune` to refresh"
            );
            None
        }
        VramCalibrationLookupStatus::NotPresent => None,
    }
}

fn resolve_vram_cap_bytes(
    spec: &ModelSpec,
    xdg: &XdgPaths,
    gpu_probe: Option<GpuFingerprintProbe<'_>>,
) -> Option<u64> {
    if spec.vram_cap_gb.is_some_and(|v| v > 0.0) {
        return resolve_vram_cap_bytes_for(spec, &CalibrationStore::new(), None);
    }
    let store = CalibrationStore::load_or_empty(xdg.calibration_path())
        .map_err(|err| {
            tracing::warn!(path = %xdg.calibration_path().display(), error = %err, "failed to read calibration.json; falling back to auto VRAM probe");
        })
        .ok()
        .filter(|s| !s.is_empty())?;
    let gpu = gpu_probe.and_then(|probe| probe());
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

fn validate_zero_host_kv(
    model_id: &str,
    label: &str,
    caps: EffectiveCapabilities,
    zero_host_kv: bool,
    kv_cache_dir: Option<&Path>,
) -> Result<(), EngineError> {
    if !zero_host_kv {
        return Ok(());
    }
    if !caps.supports_zero_host_kv {
        return Err(EngineError::InvalidInput(format!(
            "--zero-host-kv is not supported for {label} ('{model_id}')"
        )));
    }
    if kv_cache_dir.is_none_or(|p| p.as_os_str().is_empty()) {
        return Err(EngineError::InvalidInput(format!(
            "--zero-host-kv requires an NVMe spill/cache directory for '{model_id}' (set kv_cache_disk_gb > 0 in daemon.json)"
        )));
    }
    Ok(())
}

fn validate_draft(
    model_id: &str,
    label: &str,
    caps: EffectiveCapabilities,
    model_path: &Path,
    effective_draft: Option<&Path>,
) -> Result<(), EngineError> {
    let Some(dp) = effective_draft else {
        return Ok(());
    };
    match caps.draft_support {
        DraftSupport::Unsupported => Err(EngineError::InvalidInput(format!(
            "speculative decoding (--draft-model) is not supported for {label} ('{model_id}')"
        ))),
        DraftSupport::EmbeddedMtpOnly if dp != model_path && !dir_has_embedded_mtp(dp) => {
            Err(EngineError::InvalidInput(format!(
                "{label} ('{model_id}') only supports embedded Qwen4 MTP weights; external DFlash2 drafters are not supported ({})",
                dp.display()
            )))
        }
        _ => Ok(()),
    }
}

fn gate_draft_by_roofline<'a>(
    model_id: &str,
    cfg: &ModelConfig,
    weight_dtype: Option<TensorDType>,
    spec: &ModelSpec,
    effective_draft: Option<&'a Path>,
    draft_reserve_bytes: u64,
    vram_cap_bytes: u64,
) -> Option<&'a Path> {
    let draft_path = effective_draft?;
    let strategy = if draft_path == spec.model {
        SpecStrategy::EmbeddedMtp
    } else {
        match detect_draft_family(draft_path) {
            Ok(HfDraftFamily::Eagle3) => SpecStrategy::Eagle3,
            Ok(HfDraftFamily::Qwen4Mtp | HfDraftFamily::NemoChonkMtp) => SpecStrategy::EmbeddedMtp,
            Ok(HfDraftFamily::DFlash2) | Err(_) => SpecStrategy::DFlash2,
        }
    };
    let draft_k = spec.draft_k.unwrap_or(match strategy {
        SpecStrategy::EmbeddedMtp => 2,
        SpecStrategy::Eagle3 => 3,
        SpecStrategy::DFlash2 => 4,
    });
    match evaluate_spec_roofline(&SpecRooflineInput::from_model_config_with_dtype(
        cfg,
        weight_dtype,
        strategy,
        draft_k,
        draft_reserve_bytes,
        vram_cap_bytes,
    )) {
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

fn resolve_gated_draft<'a>(
    model_id: &str,
    cfg: &ModelConfig,
    manifest_gu_dtype: Option<TensorDType>,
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
    let weight_dtype = match spec.weight_precision {
        Some(WeightPrecision::Q8) => Some(TensorDType::Q8_0),
        Some(WeightPrecision::W4 | WeightPrecision::W4Conservative) => Some(TensorDType::W4A16G128),
        Some(WeightPrecision::Auto | WeightPrecision::Native) | None => manifest_gu_dtype,
    };
    let gated = gate_draft_by_roofline(
        model_id,
        cfg,
        weight_dtype,
        spec,
        effective_draft,
        raw_reserve,
        vram_cap_bytes.unwrap_or(15 * 1024 * 1024 * 1024),
    );
    let (default_k, default_mode) = if gated.is_some() {
        (5, "calibrated")
    } else {
        (4, "streak")
    };
    let spec_cfg = SpecDecodeConfig {
        draft_k: spec.draft_k.unwrap_or(default_k).clamp(1, 7),
        adaptive_k: parse_adaptive_k_mode(spec.adaptive_k.as_deref().unwrap_or(default_mode)),
        draft_conf: spec.draft_conf.unwrap_or(0.05),
        lookup_chain: usize::from(spec.lookup_chain.unwrap_or(true)) * 3,
        use_prompt_lookup: !spec.no_prompt_lookup.unwrap_or(false),
    };
    (
        gated,
        if gated.is_some() { raw_reserve } else { 0 },
        spec_cfg,
    )
}

fn select_dispatch_policy_for(
    store: &HardwareProfileStore,
    cpu_model: &str,
    cpuset_cores: usize,
) -> Option<DispatchPolicy> {
    let target = cpuset_cores.max(1);
    store
        .iter()
        .filter(|p| p.fingerprint.cpu_model == cpu_model && p.fingerprint.cpuset_cores == target)
        .max_by(|a, b| a.updated_at_utc.cmp(&b.updated_at_utc))
        .map(|p| p.dispatch_policy)
}

fn resolve_dispatch_policy(xdg: &XdgPaths) -> Option<DispatchPolicy> {
    let store = HardwareProfileStore::load_or_empty(xdg.hardware_profile_path())
        .ok()
        .filter(|s| !s.is_empty())?;
    let (cpu_model, cpuset_cores) = (
        xedeek_cpu::read_cpu_model(),
        xedeek_sys::detect_cpu_topology().cpu_order.len().max(1),
    );
    let policy = select_dispatch_policy_for(&store, &cpu_model, cpuset_cores);
    if policy.is_none() {
        tracing::warn!(cpu_model = %cpu_model, cpuset_cores, "no hardware_profile.json entry matches host CPU/cpuset; run `xedeek doctor --tune` to refresh");
    }
    policy
}

fn apply_dispatch_policy(xdg: &XdgPaths) -> Option<DispatchPolicy> {
    let policy = resolve_dispatch_policy(xdg)?;
    xedeek_cpu::set_cpu_moe_isa_policy(policy.cpu_moe_w4a16_isa, policy.cpu_moe_w3a16_isa);
    tracing::info!(
        optimal_moe_cpu_threads = policy.optimal_moe_cpu_threads,
        w4a16_isa = %policy.cpu_moe_w4a16_isa,
        w3a16_isa = %policy.cpu_moe_w3a16_isa,
        "applied hardware_profile.json CPU MoE dispatch policy"
    );
    Some(policy)
}

const fn effective_moe_cpu_threads(configured: usize, policy: Option<DispatchPolicy>) -> usize {
    if configured > 0 {
        configured
    } else if let Some(p) = policy {
        p.optimal_moe_cpu_threads
    } else {
        0
    }
}

fn effective_single_ccd_cpu_threads(
    configured: usize,
    base_threads: usize,
    topo: &xedeek_sys::CpuTopology,
) -> usize {
    if configured > 0 {
        configured
    } else if topo.l3_domain_sizes.len() <= 1 {
        topo.physical_cores.max(base_threads)
    } else {
        base_threads
    }
}

const fn effective_weight_precision(spec: &ModelSpec) -> WeightPrecision {
    match spec.weight_precision {
        Some(wp) => wp,
        None => WeightPrecision::Auto,
    }
}

fn parse_quant_modes(spec: &ModelSpec) -> Result<(PleRamQuant, KvQuantMode), EngineError> {
    let ple = match spec.ple_quant.as_deref() {
        Some(raw) => PleRamQuant::parse(raw)
            .map_err(|e| EngineError::InvalidInput(format!("invalid ple_quant `{raw}`: {e}")))?,
        None => PleRamQuant::Bf16Direct,
    };
    let kv_str = spec.kv_quant.as_deref().unwrap_or("q8");
    let kv = KvQuantMode::from_str(kv_str)
        .map_err(|e| EngineError::InvalidInput(format!("invalid kv_quant `{kv_str}`: {e}")))?;
    Ok((ple, kv))
}

fn build_compiled_options(
    cfg: EngineBuildConfig<'_>,
    caps: EffectiveCapabilities,
    (ple_quant, kv_quant, weight_precision): (PleRamQuant, KvQuantMode, WeightPrecision),
    (kv_cache_dir, zero_host_kv, base_threads): (Option<PathBuf>, bool, usize),
    (vram_cap_bytes, draft_reserve, load_mtp): (Option<u64>, u64, bool),
    spec_cfg: SpecDecodeConfig,
) -> CompiledLoadOptions {
    let cpu_threads = if caps.prefer_all_physical_cores_single_ccd {
        effective_single_ccd_cpu_threads(
            cfg.runtime.moe_cpu_threads,
            base_threads,
            &xedeek_sys::detect_cpu_topology(),
        )
    } else {
        base_threads
    };
    CompiledLoadOptions {
        kernels_dir: xedeek_gpu::resolve_kernels_path(),
        max_ctx: cfg.spec.max_ctx.unwrap_or(4096),
        prefill_chunk_m: caps.default_prefill_chunk_m,
        weight_precision,
        max_batch_size: cfg
            .spec
            .max_batch_size
            .unwrap_or(cfg.runtime.max_batch_size)
            .clamp(1, caps.max_batch_size),
        kv_quant,
        kv_cache_dir,
        kv_cache_disk_gb: cfg.runtime.kv_cache_disk_gb,
        kv_cache_ttl_hours: cfg.runtime.kv_cache_ttl_hours,
        hot_order_cache_dir: Some(cfg.xdg.cache_dir.clone()),
        vram_cap_bytes,
        vram_headroom_bytes: cfg.spec.vram_headroom_mb.unwrap_or(512) * 1024 * 1024,
        vram_extra_reserve_bytes: draft_reserve,
        cpu_threads,
        dc_box: cfg.spec.dc_box.or(cfg.runtime.dc_box),
        zero_host_kv,
        moe_top_p: cfg.spec.moe_top_p.unwrap_or(1.0),
        moe_min_k: cfg
            .spec
            .moe_min_k
            .unwrap_or(if caps.supports_ple_quant { 0 } else { 2 }),
        load_mtp,
        mtp_draft_k: cfg.spec.draft_k.map_or(3, |k| k.clamp(1, 3)),
        mtp_adaptive_k: spec_cfg.adaptive_k,
        ple_quant,
        cold_expert_spill_dir: Some(cfg.xdg.cache_dir.clone()),
        cold_expert_backing: ColdExpertBackingOverride::parse_env(
            std::env::var("XEDEEK_COLD_EXPERT_MMAP").ok().as_deref(),
        ),
        qsa_nvme_threshold_tokens: env_usize("XEDEEK_QSA_NVME_THRESHOLD_TOKENS"),
        qsa_cold_window_pages: env_usize("XEDEEK_QSA_COLD_WINDOW_PAGES"),
        ..CompiledLoadOptions::default()
    }
}

fn load_sniffed_fallback(
    cfg: EngineBuildConfig<'_>,
    legacy_err: &xedeek_model_io::HfError,
    (ple, kv, kv_dir, zero_host, threads): (PleRamQuant, KvQuantMode, Option<PathBuf>, bool, usize),
    gpu_probe: Option<GpuFingerprintProbe<'_>>,
) -> Result<CompiledRunner, EngineError> {
    let mp = &cfg.spec.model;
    let sniffed = ModelSniffer::sniff_dir(mp).map_err(|err| {
        EngineError::Runtime(format!(
            "failed to inspect HuggingFace model directory at {} ({err}; legacy error: {legacy_err})",
            mp.display()
        ))
    })?;
    let Some(EngineRoute::Compiled) = EngineRoute::from_plan(&sniffed.plan) else {
        return Err(EngineError::Runtime(format!(
            "auto-sniffed model '{}' at {} resolved to unsupported route; legacy inspection failed: {legacy_err}",
            cfg.model_id, mp.display()
        )));
    };
    let caps = sniffed.plan.effective_capabilities(EngineRoute::Compiled);
    validate_zero_host_kv(
        cfg.model_id,
        "auto-sniffed",
        caps,
        zero_host,
        kv_dir.as_deref(),
    )?;
    warn_ignored_spec_options(cfg.model_id, "auto-sniffed", caps, cfg.spec);
    let opts = build_compiled_options(
        cfg,
        caps,
        (ple, kv, effective_weight_precision(cfg.spec)),
        (kv_dir, zero_host, threads),
        (
            resolve_vram_cap_bytes(cfg.spec, cfg.xdg, gpu_probe),
            0,
            false,
        ),
        SpecDecodeConfig::default(),
    );
    tracing::info!(model = %cfg.model_id, layers = sniffed.plan.layers.len(), "routing auto-sniffed model to CompiledRunner::load_from_plan");
    CompiledRunner::load_from_plan(mp, &sniffed.plan, sniffed.fingerprint.as_deref(), &opts)
}

fn load_compiled_runner(
    model_path: &Path,
    opts: &CompiledLoadOptions,
    caps: EffectiveCapabilities,
    effective_draft: Option<&Path>,
    spec_cfg: SpecDecodeConfig,
) -> Result<CompiledRunner, EngineError> {
    match effective_draft {
        Some(dp) if caps.draft_support == DraftSupport::Eagle3OrDFlash2 => {
            match detect_draft_family(dp)? {
                HfDraftFamily::Eagle3 => {
                    CompiledRunner::load_with_eagle3(model_path, dp, opts, spec_cfg)
                }
                HfDraftFamily::DFlash2 => {
                    CompiledRunner::load_with_dflash2(model_path, dp, opts, spec_cfg)
                }
                other => Err(EngineError::InvalidInput(format!(
                    "unsupported dense draft family {other:?} at {} (expected EAGLE-3 or DFlash2)",
                    dp.display()
                ))),
            }
        }
        Some(dp) if caps.draft_support == DraftSupport::EmbeddedMtpOnly => {
            CompiledRunner::load_with_spec(model_path, opts, Some(dp), spec_cfg)
        }
        Some(_) if caps.draft_support == DraftSupport::EmbeddedMtp => {
            CompiledRunner::load(model_path, opts)
        }
        Some(dp) => CompiledRunner::load_with_dflash2(model_path, dp, opts, spec_cfg),
        None => CompiledRunner::load(model_path, opts),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::Path;

    use xedeek_sys::{
        CpuIsa, CpuIsaChoice, DispatchPolicy, HardwareFingerprint, HardwareProfile,
        HardwareProfileStore, XdgPaths,
    };

    use super::*;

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
            cpu_moe_w4a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx2),
            cpu_moe_w3a16_isa: CpuIsaChoice::Fixed(CpuIsa::Avx512),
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
                    cpu_model: xedeek_cpu::read_cpu_model(),
                    cpuset_cores: xedeek_sys::detect_cpu_topology().cpu_order.len().max(1),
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
    fn single_ccd_threads_uses_all_physical_cores_on_single_ccd_only() {
        let single_ccd = xedeek_sys::CpuTopology {
            physical_cores: 6,
            l3_domain_sizes: vec![6],
            cpu_order: vec![0, 1, 2, 3, 4, 5],
        };
        let multi_ccd = xedeek_sys::CpuTopology {
            physical_cores: 32,
            l3_domain_sizes: vec![4; 8],
            cpu_order: (0..32).collect(),
        };
        let unknown_l3 = xedeek_sys::CpuTopology {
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
        with_draft.draft_model = Some(PathBuf::from("/models/qwen3-8b-dflash"));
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
        persisted_off.draft_model = Some(PathBuf::from("/models/qwen3-8b-dflash"));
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
            .upsert(xedeek_sys::VramCalibrationRecord {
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

    #[test]
    fn roofline_gate_skips_negative_auto_spec_and_honors_explicit_force() {
        let (model_dir, draft_dir) = (Path::new("/tmp/model"), Path::new("/tmp/dflash2-draft"));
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
        assert!(gate_draft_by_roofline(
            "qwen3-8b",
            &qwen3_8b,
            None,
            &auto_spec,
            Some(draft_dir),
            2 * 1024 * 1024 * 1024,
            15 * 1024 * 1024 * 1024,
        )
        .is_none());
        let mut forced = auto_spec;
        forced.spec_enabled = Some(true);
        assert_eq!(
            gate_draft_by_roofline(
                "qwen3-8b",
                &qwen3_8b,
                None,
                &forced,
                Some(draft_dir),
                2 * 1024 * 1024 * 1024,
                15 * 1024 * 1024 * 1024,
            ),
            Some(draft_dir)
        );
        assert_eq!(
            gate_draft_by_roofline(
                "flash-next",
                &ModelConfig::qwen38_flash_next(),
                None,
                &ModelSpec::new(model_dir),
                Some(model_dir),
                0,
                15 * 1024 * 1024 * 1024,
            ),
            Some(model_dir)
        );
    }

    #[test]
    fn validate_draft_zero_host_kv_and_weight_precision_enforce_capabilities() {
        let (model, draft) = (
            Path::new("/tmp/target-model"),
            Path::new("/tmp/external-dflash2"),
        );
        let mut ink_cfg = ModelConfig {
            num_hidden_layers: 4,
            hidden_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            ..ModelConfig::default()
        };
        (
            ink_cfg.residual.attnres_block_size,
            ink_cfg.residual.loop_start_layer,
            ink_cfg.residual.loop_end_layer,
            ink_cfg.residual.loop_count,
        ) = (2, 1, 3, 2);
        (
            ink_cfg.moe.num_experts,
            ink_cfg.moe.num_experts_per_tok,
            ink_cfg.moe.moe_intermediate_size,
        ) = (64, 4, 1024);
        let ink_caps = ModelPlan::from_config(&ink_cfg)
            .unwrap()
            .effective_capabilities(EngineRoute::Compiled);
        let fn_caps = ModelPlan::from_config(&ModelConfig::qwen38_flash_next())
            .unwrap()
            .effective_capabilities(EngineRoute::Compiled);
        let compiled_caps = caps_for_route(EngineRoute::Compiled);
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
        assert!(validate_draft("qwen", "Qwen", compiled_caps, model, Some(draft)).is_ok());

        let dir = Path::new("/tmp/xedeek-kv");
        let nc_caps = EffectiveCapabilities {
            supports_zero_host_kv: false,
            ..compiled_caps
        };
        assert!(validate_zero_host_kv("m", "FlashNext", fn_caps, true, Some(dir)).is_ok());
        assert!(validate_zero_host_kv("m", "NemoChonk", nc_caps, true, Some(dir)).is_err());
        assert!(validate_zero_host_kv("m", "FlashNext", fn_caps, true, None).is_err());
        assert!(validate_zero_host_kv("m", "NemoChonk", nc_caps, false, None).is_ok());

        let unset = ModelSpec::new("/models/m.gguf");
        assert_eq!(effective_weight_precision(&unset), WeightPrecision::Auto);
        let mut explicit_w4 = unset.clone();
        explicit_w4.weight_precision = Some(WeightPrecision::W4);
        assert_eq!(
            effective_weight_precision(&explicit_w4),
            WeightPrecision::W4
        );
        let mut explicit_native = unset;
        explicit_native.weight_precision = Some(WeightPrecision::Native);
        assert_eq!(
            effective_weight_precision(&explicit_native),
            WeightPrecision::Native
        );
    }

    #[test]
    fn embedded_mtp_activates_under_auto_for_nemochonk_only() {
        let dir = tempfile::tempdir().unwrap();
        let hdr =
            br#"{"mtp_layers.0.gate.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 16]);
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();

        let auto_spec = ModelSpec::new(dir.path());
        assert_eq!(
            resolve_effective_draft_path_for_caps(&auto_spec, DraftSupport::EmbeddedMtp),
            Some(dir.path())
        );
        assert_eq!(
            resolve_effective_draft_path_for_caps(&auto_spec, DraftSupport::EmbeddedMtpOnly),
            None
        );

        let mut explicit_off = auto_spec.clone();
        explicit_off.spec_enabled = Some(false);
        assert_eq!(
            resolve_effective_draft_path_for_caps(&explicit_off, DraftSupport::EmbeddedMtp),
            None
        );

        let mut native_spec = auto_spec;
        native_spec.weight_precision = Some(WeightPrecision::Native);
        assert_eq!(
            resolve_effective_draft_path_for_caps(&native_spec, DraftSupport::EmbeddedMtp),
            None
        );
    }
}
