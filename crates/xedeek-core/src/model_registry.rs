//! Model registry (`models.json`) and per-model specifications for XeDeek v2.
//!
//! Maps logical `model_id` names to [`ModelSpec`] definitions, resolves relative asset paths
//! against [`DaemonConfig::models_dir`](crate::DaemonConfig::models_dir), and persists atomically.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::util::{ensure_valid, impl_btree_store, save_json_atomic};
use crate::{lexically_normalize, CoreError};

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
    /// Deprecated no-op legacy field (ignored in 2-tier L1 VRAM + L2 NVMe mode; stripped on save).
    #[serde(default, skip_serializing)]
    #[schemars(extend("deprecated" = true))]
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
        ensure_valid(
            !self.model.as_os_str().is_empty(),
            "model spec 'model' path must not be empty",
        )?;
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
        ensure_valid(self.max_ctx != Some(0), "max_ctx must be >= 1")?;
        ensure_valid(
            self.draft_conf
                .is_none_or(|v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "draft_conf must be finite and in 0.0..=1.0",
        )?;
        ensure_valid(
            self.max_batch_size != Some(0),
            "max_batch_size must be >= 1",
        )?;
        ensure_valid(
            self.vram_cap_gb.is_none_or(|v| v.is_finite() && v >= 0.0),
            "vram_cap_gb must be finite and >= 0",
        )?;
        ensure_valid(
            self.moe_top_p
                .is_none_or(|v| v.is_finite() && v > 0.0 && v <= 1.0),
            "moe_top_p must be finite and in (0.0, 1.0]",
        )?;
        ensure_valid(self.moe_min_k != Some(0), "moe_min_k must be >= 1")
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

impl_btree_store!(ModelRegistry, models, "ModelRegistry");

impl ModelRegistry {
    fn from_json_str(text: &str) -> Result<Self, CoreError> {
        let registry: Self = serde_json::from_str(text)?;
        registry.validate()?;
        Ok(registry)
    }

    /// Validates and atomically persists this registry as pretty-printed JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`], [`CoreError::Json`], or [`CoreError::Io`].
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        self.validate()?;
        save_json_atomic(path.as_ref(), self)
    }

    /// Validates every model ID and [`ModelSpec`] in the registry.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] or [`CoreError::InvalidKvQuantMode`] on the first
    /// invalid entry.
    pub fn validate(&self) -> Result<(), CoreError> {
        for (model_id, spec) in &self.models {
            ensure_valid(
                !model_id.trim().is_empty(),
                "model registry key must not be empty",
            )?;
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
        ensure_valid(
            !model_id.trim().is_empty(),
            "model registry key must not be empty",
        )?;
        spec.validate()?;
        Ok(self.models.insert(model_id, spec))
    }

    /// Removes `model_id` from the registry, returning its [`ModelSpec`] if present.
    pub fn remove(&mut self, model_id: &str) -> Option<ModelSpec> {
        self.models.remove(model_id)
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
    use crate::util::eq_path;

    fn assert_invalid_spec(mutate: impl FnOnce(&mut ModelSpec)) {
        let mut spec = ModelSpec::new("a-model");
        mutate(&mut spec);
        assert!(spec.validate().is_err());
    }

    #[test]
    fn resolves_relative_and_preserves_absolute_asset_paths() {
        let spec = ModelSpec {
            model: PathBuf::from("qwen3.8-flash-next"),
            draft_model: Some(PathBuf::from("./drafts/../draft/dflash")),
            tokenizer: Some(PathBuf::from("qwen3.8-flash-next/tokenizer.json")),
            ..ModelSpec::default()
        };
        let resolved = spec.resolve_paths(Path::new("/srv/models"));
        eq_path(&resolved.model, "/srv/models/qwen3.8-flash-next");
        eq_path(
            resolved.draft_model.as_deref().unwrap(),
            "/srv/models/draft/dflash",
        );
        eq_path(
            resolved.tokenizer.as_deref().unwrap(),
            "/srv/models/qwen3.8-flash-next/tokenizer.json",
        );

        let all_abs = ModelSpec {
            model: PathBuf::from("/abs/model-dir"),
            draft_model: Some(PathBuf::from("/abs/draft-dir")),
            tokenizer: Some(PathBuf::from("/abs/tokenizer.json")),
            ..ModelSpec::default()
        };
        let resolved_abs = all_abs.resolve_paths(Path::new("/srv/models"));
        eq_path(&resolved_abs.model, "/abs/model-dir");
        eq_path(
            resolved_abs.draft_model.as_deref().unwrap(),
            "/abs/draft-dir",
        );
        eq_path(
            resolved_abs.tokenizer.as_deref().unwrap(),
            "/abs/tokenizer.json",
        );
    }

    #[test]
    fn registry_round_trips_atomically_with_sorted_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");
        assert!(ModelRegistry::load_or_empty(&path).unwrap().is_empty());

        let mut reg = ModelRegistry::new();
        let qwen = ModelSpec {
            model: PathBuf::from("qwen3.8-flash-next"),
            draft_model: Some(PathBuf::from("qwen3.8-dflash")),
            spec_enabled: Some(false),
            ple_quant: Some("bf16".into()),
            tokenizer: None,
            max_ctx: Some(65536),
            kv_quant: Some("q8".into()),
            draft_k: Some(4),
            adaptive_k: Some("streak".into()),
            draft_conf: Some(0.65),
            lookup_chain: Some(true),
            no_prompt_lookup: Some(false),
            l2_cache_mb: None,
            max_batch_size: Some(4),
            vram_cap_gb: Some(15.2),
            vram_headroom_mb: Some(512),
            moe_top_p: Some(0.95),
            moe_min_k: Some(2),
            default_max_tokens: Some(4096),
            eos_id: Some(151_645),
        };
        assert!(reg
            .insert("qwen3.8-flash-next", qwen.clone())
            .unwrap()
            .is_none());
        assert!(reg
            .insert("inkling-2-mini", ModelSpec::new("inkling-2-mini"))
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

        // Legacy models.json files containing `l2_cache_mb` load cleanly and strip the field on save.
        let legacy_path = dir.path().join("legacy_models.json");
        std::fs::write(
            &legacy_path,
            r#"{"m":{"model":"m-dir","l2_cache_mb":4096}}"#,
        )
        .unwrap();
        let legacy = ModelRegistry::load(&legacy_path).unwrap();
        assert_eq!(legacy.get("m").and_then(|s| s.l2_cache_mb), Some(4096));
        legacy.save(&legacy_path).unwrap();
        let saved = std::fs::read_to_string(&legacy_path).unwrap();
        assert!(!saved.contains("l2_cache_mb"));
    }

    #[test]
    fn validates_model_spec_and_registry_invariants() {
        let mut reg = ModelRegistry::new();
        assert!(reg.insert("   ", ModelSpec::new("a-model")).is_err());
        assert!(ModelSpec::new("").validate().is_err());
        assert_invalid_spec(|s| s.kv_quant = Some("fp16".into()));
        assert_invalid_spec(|s| s.ple_quant = Some("fp8".into()));
        assert_invalid_spec(|s| s.adaptive_k = Some("magic".into()));
        assert_invalid_spec(|s| s.draft_conf = Some(1.5));
        assert_invalid_spec(|s| s.moe_top_p = Some(0.0));
        assert_invalid_spec(|s| s.max_batch_size = Some(0));
        assert_invalid_spec(|s| s.max_ctx = Some(0));
        assert_invalid_spec(|s| s.vram_cap_gb = Some(-2.0));
        assert_invalid_spec(|s| s.moe_min_k = Some(0));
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
