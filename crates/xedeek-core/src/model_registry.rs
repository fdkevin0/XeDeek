//! Model registry (`models.json`) and per-model specifications for XeDeek v2.
//!
//! Maps logical `model_id` names to [`ModelSpec`] definitions, resolves relative asset paths
//! against [`DaemonConfig::models_dir`](crate::DaemonConfig::models_dir), and persists atomically.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{lexically_normalize, write_atomic, CoreError};

/// Per-model configuration entry stored in `models.json`.
///
/// Optional fields override daemon defaults when present.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Target HuggingFace Safetensors model directory path (relative to `models_dir` or absolute).
    pub model: PathBuf,
    /// Optional standalone HuggingFace speculative draft model directory (`DFlash2` / `EAGLE-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<PathBuf>,
    /// Optional default speculative decoding toggle (`None` = enabled when `draft_model` or embedded MTP is present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_enabled: Option<bool>,
    /// Optional PLE N-gram table mode (`"bf16"` default zero-copy mmap, or `"q8"` / `"w4"` in-RAM compression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_quant: Option<String>,
    /// Optional tokenizer JSON path override (auto-probes `<model>/tokenizer.json` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<PathBuf>,
    /// Optional maximum context length in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub max_ctx: Option<usize>,
    /// Optional KV cache quantization mode (`"q8"` or `"q4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// Optional speculative draft token count `K`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 7))]
    pub draft_k: Option<usize>,
    /// Optional adaptive-K policy (`"streak"`, `"calibrated"`, or `"off"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_k: Option<String>,
    /// Optional speculative draft confidence threshold in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub draft_conf: Option<f32>,
    /// Optional toggle for chained prompt-lookup + draft speculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lookup_chain: Option<bool>,
    /// Optional toggle disabling prompt-lookup speculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_prompt_lookup: Option<bool>,
    /// Optional L2 host KV cache budget in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_cache_mb: Option<usize>,
    /// Optional per-model maximum continuous-batching concurrency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 8))]
    pub max_batch_size: Option<usize>,
    /// Optional explicit VRAM cap in GiB (`0.0` = auto probe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub vram_cap_gb: Option<f64>,
    /// Optional VRAM headroom reserve in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_headroom_mb: Option<usize>,
    /// Optional MoE router top-p threshold in `(0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub moe_top_p: Option<f32>,
    /// Optional minimum active MoE experts per token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub moe_min_k: Option<usize>,
    /// Optional default max generation tokens (`0` = unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_max_tokens: Option<usize>,
    /// Optional explicit EOS token ID override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos_id: Option<u32>,
}

impl ModelSpec {
    /// Creates a minimal [`ModelSpec`] pointing at `model`.
    #[must_use]
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    /// Returns a copy of this spec with all relative asset paths (`model`, `draft_model`,
    /// `tokenizer`) resolved against `models_dir` and lexically normalized.
    #[must_use]
    pub fn resolve_paths(&self, models_dir: &Path) -> Self {
        let mut resolved = self.clone();
        resolved.model = resolve_against_models_dir(&self.model, models_dir);
        resolved.draft_model = self
            .draft_model
            .as_deref()
            .map(|p| resolve_against_models_dir(p, models_dir));
        resolved.tokenizer = self
            .tokenizer
            .as_deref()
            .map(|p| resolve_against_models_dir(p, models_dir));
        resolved
    }

    /// Validates all fields of this [`ModelSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] or [`CoreError::InvalidKvQuantMode`] if any field is
    /// invalid.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.model.as_os_str().is_empty() {
            return Err(CoreError::Validation(
                "model spec 'model' path must not be empty".into(),
            ));
        }
        if let Some(ref kv) = self.kv_quant {
            if !matches!(kv.as_str(), "q8" | "q4") {
                return Err(CoreError::InvalidKvQuantMode(kv.clone()));
            }
        }
        if let Some(ref ple_q) = self.ple_quant {
            if !matches!(ple_q.as_str(), "bf16" | "q8" | "w4") {
                return Err(CoreError::Validation(format!(
                    "unknown ple_quant mode '{ple_q}' (expected bf16, q8, or w4)"
                )));
            }
        }
        if let Some(ref adaptive) = self.adaptive_k {
            if !matches!(adaptive.as_str(), "streak" | "calibrated" | "off") {
                return Err(CoreError::Validation(format!(
                    "unknown adaptive_k mode '{adaptive}' (expected streak, calibrated, or off)"
                )));
            }
        }
        if let Some(max_ctx) = self.max_ctx {
            if max_ctx == 0 {
                return Err(CoreError::Validation("max_ctx must be >= 1".into()));
            }
        }
        if let Some(draft_conf) = self.draft_conf {
            if !draft_conf.is_finite() || !(0.0..=1.0).contains(&draft_conf) {
                return Err(CoreError::Validation(
                    "draft_conf must be finite and in 0.0..=1.0".into(),
                ));
            }
        }
        if let Some(max_batch) = self.max_batch_size {
            if max_batch == 0 {
                return Err(CoreError::Validation("max_batch_size must be >= 1".into()));
            }
        }
        if let Some(vram_cap_gb) = self.vram_cap_gb {
            if !vram_cap_gb.is_finite() || vram_cap_gb < 0.0 {
                return Err(CoreError::Validation(
                    "vram_cap_gb must be finite and >= 0".into(),
                ));
            }
        }
        if let Some(moe_top_p) = self.moe_top_p {
            if !moe_top_p.is_finite() || moe_top_p <= 0.0 || moe_top_p > 1.0 {
                return Err(CoreError::Validation(
                    "moe_top_p must be finite and in (0.0, 1.0]".into(),
                ));
            }
        }
        if let Some(moe_min_k) = self.moe_min_k {
            if moe_min_k == 0 {
                return Err(CoreError::Validation("moe_min_k must be >= 1".into()));
            }
        }
        Ok(())
    }
}

/// Persisted registry mapping `model_id -> ModelSpec` (`models.json`).
///
/// Backed by a [`BTreeMap`] so serialized JSON output has deterministic key ordering.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
#[schemars(title = "XeDeek Model Registry")]
pub struct ModelRegistry {
    models: BTreeMap<String, ModelSpec>,
}

impl ModelRegistry {
    /// Creates an empty [`ModelRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads and validates a [`ModelRegistry`] from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Io`], [`CoreError::Json`], or [`CoreError::Validation`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let registry: Self = serde_json::from_str(&text)?;
        registry.validate()?;
        Ok(registry)
    }

    /// Loads and validates `path`, returning an empty registry if the file does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Io`] (for errors other than `NotFound`), [`CoreError::Json`], or
    /// [`CoreError::Validation`].
    pub fn load_or_empty(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let path = path.as_ref();
        match fs::read_to_string(path) {
            Ok(text) => {
                let registry: Self = serde_json::from_str(&text)?;
                registry.validate()?;
                Ok(registry)
            }
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(Self::new()),
            Err(source) => Err(CoreError::Io {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    /// Validates and atomically persists this registry as pretty-printed JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`], [`CoreError::Json`], or [`CoreError::Io`].
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        self.validate()?;
        let path = path.as_ref();
        let mut formatted = serde_json::to_string_pretty(self)?;
        formatted.push('\n');
        write_atomic(path, formatted.as_bytes()).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })
    }

    /// Validates every model ID and [`ModelSpec`] in the registry.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] or [`CoreError::InvalidKvQuantMode`] on the first
    /// invalid entry.
    pub fn validate(&self) -> Result<(), CoreError> {
        for (model_id, spec) in &self.models {
            if model_id.trim().is_empty() {
                return Err(CoreError::Validation(
                    "model registry key must not be empty".into(),
                ));
            }
            spec.validate()?;
        }
        Ok(())
    }

    /// Looks up a [`ModelSpec`] by `model_id`.
    #[must_use]
    pub fn get(&self, model_id: &str) -> Option<&ModelSpec> {
        self.models.get(model_id)
    }

    /// Returns `true` if `model_id` exists in the registry.
    #[must_use]
    pub fn contains(&self, model_id: &str) -> bool {
        self.models.contains_key(model_id)
    }

    /// Validates and inserts or replaces `model_id`, returning any previous [`ModelSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] or [`CoreError::InvalidKvQuantMode`] if `model_id` is
    /// empty or `spec` fails validation.
    pub fn insert(
        &mut self,
        model_id: impl Into<String>,
        spec: ModelSpec,
    ) -> Result<Option<ModelSpec>, CoreError> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(CoreError::Validation(
                "model registry key must not be empty".into(),
            ));
        }
        spec.validate()?;
        Ok(self.models.insert(model_id, spec))
    }

    /// Removes `model_id` from the registry, returning its [`ModelSpec`] if present.
    pub fn remove(&mut self, model_id: &str) -> Option<ModelSpec> {
        self.models.remove(model_id)
    }

    /// Number of registered models.
    #[must_use]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Returns `true` when no models are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Iterates over `(model_id, spec)` pairs in sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ModelSpec)> {
        self.models.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Iterates over registered model identifiers in sorted order.
    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.models.keys().map(String::as_str)
    }
}

/// Resolves a model asset `path` against `models_dir` and lexically normalizes it.
///
/// Relative paths are joined onto `models_dir` (when non-empty); absolute paths are preserved.
#[must_use]
pub fn resolve_against_models_dir(path: &Path, models_dir: &Path) -> PathBuf {
    if path.as_os_str().is_empty() {
        return PathBuf::new();
    }
    if path.is_absolute() || models_dir.as_os_str().is_empty() {
        lexically_normalize(path)
    } else {
        lexically_normalize(&models_dir.join(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_and_preserves_absolute_asset_paths() {
        let spec = ModelSpec {
            model: PathBuf::from("qwen3.8-flash-next"),
            draft_model: Some(PathBuf::from("./drafts/../draft/dflash")),
            tokenizer: Some(PathBuf::from("qwen3.8-flash-next/tokenizer.json")),
            ..ModelSpec::default()
        };

        let resolved = spec.resolve_paths(Path::new("/srv/models"));
        assert_eq!(
            resolved.model,
            PathBuf::from("/srv/models/qwen3.8-flash-next")
        );
        assert_eq!(
            resolved.draft_model,
            Some(PathBuf::from("/srv/models/draft/dflash"))
        );
        assert_eq!(
            resolved.tokenizer,
            Some(PathBuf::from(
                "/srv/models/qwen3.8-flash-next/tokenizer.json"
            ))
        );

        let all_abs = ModelSpec {
            model: PathBuf::from("/abs/model-dir"),
            draft_model: Some(PathBuf::from("/abs/draft-dir")),
            tokenizer: Some(PathBuf::from("/abs/tokenizer.json")),
            ..ModelSpec::default()
        };
        let resolved_abs = all_abs.resolve_paths(Path::new("/srv/models"));
        assert_eq!(resolved_abs.model, PathBuf::from("/abs/model-dir"));
        assert_eq!(
            resolved_abs.draft_model,
            Some(PathBuf::from("/abs/draft-dir"))
        );
        assert_eq!(
            resolved_abs.tokenizer,
            Some(PathBuf::from("/abs/tokenizer.json"))
        );
    }

    #[test]
    fn registry_round_trips_atomically_with_sorted_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");

        assert!(ModelRegistry::load_or_empty(&path).unwrap().is_empty());

        let mut reg = ModelRegistry::new();
        let mut qwen = ModelSpec::new("qwen3.8-flash-next");
        qwen.draft_model = Some(PathBuf::from("qwen3.8-dflash"));
        qwen.spec_enabled = Some(false);
        qwen.ple_quant = Some("bf16".into());
        qwen.max_ctx = Some(65536);
        qwen.kv_quant = Some("q8".into());
        qwen.draft_k = Some(4);
        qwen.adaptive_k = Some("streak".into());
        qwen.draft_conf = Some(0.65);
        qwen.lookup_chain = Some(true);
        qwen.no_prompt_lookup = Some(false);
        qwen.l2_cache_mb = Some(2048);
        qwen.max_batch_size = Some(4);
        qwen.vram_cap_gb = Some(15.2);
        qwen.vram_headroom_mb = Some(512);
        qwen.moe_top_p = Some(0.95);
        qwen.moe_min_k = Some(2);
        qwen.default_max_tokens = Some(4096);
        qwen.eos_id = Some(151_645);

        let inkling = ModelSpec::new("inkling-2-mini");

        assert!(reg
            .insert("qwen3.8-flash-next", qwen.clone())
            .unwrap()
            .is_none());
        assert!(reg
            .insert("inkling-2-mini", inkling.clone())
            .unwrap()
            .is_none());
        assert_eq!(reg.len(), 2);
        assert!(!reg.is_empty());
        assert!(reg.contains("qwen3.8-flash-next"));

        reg.save(&path).unwrap();

        let loaded = ModelRegistry::load(&path).unwrap();
        assert_eq!(loaded, reg);
        assert_eq!(loaded.get("qwen3.8-flash-next"), Some(&qwen));
        let ids: Vec<&str> = loaded.model_ids().collect();
        assert_eq!(ids, vec!["inkling-2-mini", "qwen3.8-flash-next"]);
    }

    #[test]
    fn validates_model_spec_and_registry_invariants() {
        let mut reg = ModelRegistry::new();

        assert!(reg.insert("   ", ModelSpec::new("a-model")).is_err());
        assert!(ModelSpec::new("").validate().is_err());

        let mut bad_kv = ModelSpec::new("a-model");
        bad_kv.kv_quant = Some("fp16".into());
        assert!(bad_kv.validate().is_err());

        let mut bad_ple = ModelSpec::new("a-model");
        bad_ple.ple_quant = Some("fp8".into());
        assert!(bad_ple.validate().is_err());

        let mut bad_adaptive = ModelSpec::new("a-model");
        bad_adaptive.adaptive_k = Some("magic".into());
        assert!(bad_adaptive.validate().is_err());

        let mut bad_conf = ModelSpec::new("a-model");
        bad_conf.draft_conf = Some(1.5);
        assert!(bad_conf.validate().is_err());

        let mut bad_top_p = ModelSpec::new("a-model");
        bad_top_p.moe_top_p = Some(0.0);
        assert!(bad_top_p.validate().is_err());

        let mut bad_batch = ModelSpec::new("a-model");
        bad_batch.max_batch_size = Some(0);
        assert!(bad_batch.validate().is_err());

        let mut bad_ctx = ModelSpec::new("a-model");
        bad_ctx.max_ctx = Some(0);
        assert!(bad_ctx.validate().is_err());

        let mut bad_vram = ModelSpec::new("a-model");
        bad_vram.vram_cap_gb = Some(-2.0);
        assert!(bad_vram.validate().is_err());

        let mut bad_min_k = ModelSpec::new("a-model");
        bad_min_k.moe_min_k = Some(0);
        assert!(bad_min_k.validate().is_err());
    }

    #[test]
    fn json_schema_reflects_strict_model_registry_contract() {
        let schema = serde_json::to_value(schemars::schema_for!(ModelRegistry)).unwrap();
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"]["$ref"], "#/$defs/ModelSpec");
        let spec = &schema["$defs"]["ModelSpec"];
        assert_eq!(spec["additionalProperties"], false);
        assert_eq!(spec["required"], serde_json::json!(["model"]));
    }
}
