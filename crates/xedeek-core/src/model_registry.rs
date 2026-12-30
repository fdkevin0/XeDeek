//! Model registry (`models.json`) and per-model specifications for XeDeek v2.
//!
//! Maps logical `model_id` names to [`ModelSpec`] definitions, resolves relative asset paths
//! against a base models directory, and persists atomically.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::util::{ensure_valid, impl_btree_store};
use crate::{lexically_normalize, CoreError, DcBoxConfig};

/// Explicit chat encoder and output protocol selected for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ChatProtocol {
    /// Execute the checkpoint's Jinja template.
    Jinja,
    /// Jinja with structured content parts.
    JinjaParts,
    /// DeepSeek V3 Jinja with nullable assistant content and JSON string arguments.
    DeepseekV3,
    /// Inkling template with its native output channels.
    Inkling,
    /// OpenAI Harmony.
    Harmony,
    /// Qwen4 token-level encoding.
    Qwen4,
    /// Mistral 5 Instruct over Tekken v15.
    Mistral5,
}

/// Model weight precision policy. Supported targets depend on the engine family. KV precision is configured separately.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "kebab-case")]
pub enum WeightPrecision {
    /// Automatic Day-0 policy: prequantized weights run native straight-through; floating
    /// projections stay FP16 where supported or use visibly disclosed `[online RTN]`
    /// quantization when required to execute/fit.
    #[default]
    Auto,
    /// Strict "What You Load Is What You Run" policy: zero silent lossy integer quantization.
    #[serde(alias = "f16")]
    Native,
    /// `Q8_0` (`g128`) attention, MLP and output head.
    #[serde(alias = "q8_0", alias = "q8-0")]
    Q8,
    /// `W4A16_G128` projections with a `Q8_0` output head (and `Q8_0` indexer on WideResidual).
    #[serde(alias = "w4a16", alias = "w4a16_g128", alias = "w4a16-g128")]
    W4,
    /// Conservative mixed-precision `W4A16_G128`: compresses large matmuls while keeping
    /// sensitive gating/bottleneck/draft/indexer projections in `Q8_0`.
    #[serde(
        alias = "w4a16_g128_conservative",
        alias = "w4a16-g128-conservative",
        alias = "w4a16_conservative",
        alias = "w4a16-conservative",
        alias = "conservative"
    )]
    W4Conservative,
}

impl WeightPrecision {
    /// Stable registry spelling used by reports and cache keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Native => "native",
            Self::Q8 => "q8",
            Self::W4 => "w4",
            Self::W4Conservative => "w4-conservative",
        }
    }

    /// Parses legacy persisted `models.json` `"dense_quant"` values into [`WeightPrecision`].
    pub fn parse_legacy_dense_quant(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "q8_0" | "q8" | "q8-0" => Ok(Self::Q8),
            "w4a16_g128" | "w4a16-g128" | "w4a16" | "w4" => Ok(Self::W4),
            "w4a16_g128_conservative"
            | "w4a16-g128-conservative"
            | "w4a16_conservative"
            | "w4a16-conservative"
            | "conservative" => Ok(Self::W4Conservative),
            other => Err(format!(
                "invalid legacy dense_quant mode `{other}` (expected q8_0, w4a16_g128, or w4a16_g128_conservative)"
            )),
        }
    }
}

impl std::str::FromStr for WeightPrecision {
    type Err = serde::de::value::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        Self::deserialize(serde::de::value::StrDeserializer::new(&norm))
    }
}

impl std::fmt::Display for WeightPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-model configuration entry stored in `models.json`.
///
/// Optional fields override daemon defaults when present.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(deny_unknown_fields)
)]
pub struct ModelSpec {
    /// Target HuggingFace Safetensors directory or GGUF checkpoint file/directory path (relative to `models_dir` or absolute).
    pub model: PathBuf,
    /// Optional standalone HuggingFace speculative draft model directory (`DFlash2` / `EAGLE-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<PathBuf>,
    /// Optional default speculative decoding toggle (automatic activation requires a compatible explicit quantization profile).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_enabled: Option<bool>,
    /// Optional PLE N-gram table mode (`"bf16"` default zero-copy mmap, or `"q8"` / `"w4"` in-RAM compression).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_quant: Option<String>,
    /// Optional `tokenizer.json` path override (auto-probes `<model>/tokenizer.json` or embedded GGUF tokenizer metadata when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<PathBuf>,
    /// Override the chat protocol declared by the checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_protocol: Option<ChatProtocol>,
    /// Optional maximum context length in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
    pub max_ctx: Option<usize>,
    /// Weight conversion policy (`auto`, `native`, `q8`, `w4`, or `w4-conservative`; defaults to `auto`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_precision: Option<WeightPrecision>,
    /// Optional KV cache quantization mode (`"q8"` or `"q4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// Optional speculative draft token count `K`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 1, max = 7)))]
    pub draft_k: Option<usize>,
    /// Optional adaptive-K policy (`"streak"`, `"calibrated"`, or `"off"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_k: Option<String>,
    /// Optional speculative draft confidence threshold in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 0.0, max = 1.0)))]
    pub draft_conf: Option<f32>,
    /// Optional toggle for chained prompt-lookup + draft speculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lookup_chain: Option<bool>,
    /// Optional toggle disabling prompt-lookup speculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_prompt_lookup: Option<bool>,
    /// Deprecated no-op legacy field (ignored in 2-tier L1 VRAM + L2 NVMe mode; stripped on save).
    #[serde(default, skip_serializing)]
    #[cfg_attr(feature = "schema", schemars(extend("deprecated" = true)))]
    pub l2_cache_mb: Option<usize>,
    /// Optional per-model maximum continuous-batching concurrency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 1, max = 8)))]
    pub max_batch_size: Option<usize>,
    /// Optional explicit VRAM cap in GiB (`0.0` = auto probe).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 0.0)))]
    pub vram_cap_gb: Option<f64>,
    /// Optional VRAM headroom reserve in MiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_headroom_mb: Option<usize>,
    /// Optional MoE router top-p threshold in `(0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 0.0, max = 1.0)))]
    pub moe_top_p: Option<f32>,
    /// Optional minimum active MoE experts per token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
    pub moe_min_k: Option<usize>,
    /// Optional default max generation tokens (`0` = unlimited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_max_tokens: Option<usize>,
    /// Optional explicit EOS token ID override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos_id: Option<u32>,
    /// Optional toggle enabling zero-Host-USM direct-to-NVMe cold KV spilling (`0 B` persistent Host-USM KV cache).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_host_kv: Option<bool>,
    /// Optional per-model `DC-Box` dual-channel sparse KV page selection configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dc_box: Option<DcBoxConfig>,
}

const MODEL_SPEC_FIELDS: &[&str] = &[
    "model",
    "draft_model",
    "spec_enabled",
    "ple_quant",
    "tokenizer",
    "chat_protocol",
    "max_ctx",
    "weight_precision",
    "dense_quant",
    "kv_quant",
    "draft_k",
    "adaptive_k",
    "draft_conf",
    "lookup_chain",
    "no_prompt_lookup",
    "l2_cache_mb",
    "max_batch_size",
    "vram_cap_gb",
    "vram_headroom_mb",
    "moe_top_p",
    "moe_min_k",
    "default_max_tokens",
    "eos_id",
    "zero_host_kv",
    "dc_box",
];

struct ModelSpecVisitor;

impl<'de> Visitor<'de> for ModelSpecVisitor {
    type Value = ModelSpec;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("struct ModelSpec")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ModelSpec, A::Error> {
        let mut seen = [false; 25];
        let mut spec = ModelSpec::default();
        let mut legacy_dq: Option<String> = None;

        macro_rules! set_field {
            ($idx:expr, $name:expr, $slot:expr) => {{
                if seen[$idx] {
                    return Err(de::Error::duplicate_field($name));
                }
                seen[$idx] = true;
                $slot = map.next_value()?;
            }};
        }

        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "model" => set_field!(0, "model", spec.model),
                "draft_model" => set_field!(1, "draft_model", spec.draft_model),
                "spec_enabled" => set_field!(2, "spec_enabled", spec.spec_enabled),
                "ple_quant" => set_field!(3, "ple_quant", spec.ple_quant),
                "tokenizer" => set_field!(4, "tokenizer", spec.tokenizer),
                "chat_protocol" => set_field!(5, "chat_protocol", spec.chat_protocol),
                "max_ctx" => set_field!(6, "max_ctx", spec.max_ctx),
                "weight_precision" => set_field!(7, "weight_precision", spec.weight_precision),
                "dense_quant" => set_field!(8, "dense_quant", legacy_dq),
                "kv_quant" => set_field!(9, "kv_quant", spec.kv_quant),
                "draft_k" => set_field!(10, "draft_k", spec.draft_k),
                "adaptive_k" => set_field!(11, "adaptive_k", spec.adaptive_k),
                "draft_conf" => set_field!(12, "draft_conf", spec.draft_conf),
                "lookup_chain" => set_field!(13, "lookup_chain", spec.lookup_chain),
                "no_prompt_lookup" => set_field!(14, "no_prompt_lookup", spec.no_prompt_lookup),
                "l2_cache_mb" => set_field!(15, "l2_cache_mb", spec.l2_cache_mb),
                "max_batch_size" => set_field!(16, "max_batch_size", spec.max_batch_size),
                "vram_cap_gb" => set_field!(17, "vram_cap_gb", spec.vram_cap_gb),
                "vram_headroom_mb" => set_field!(18, "vram_headroom_mb", spec.vram_headroom_mb),
                "moe_top_p" => set_field!(19, "moe_top_p", spec.moe_top_p),
                "moe_min_k" => set_field!(20, "moe_min_k", spec.moe_min_k),
                "default_max_tokens" => {
                    set_field!(21, "default_max_tokens", spec.default_max_tokens);
                }
                "eos_id" => set_field!(22, "eos_id", spec.eos_id),
                "zero_host_kv" => set_field!(23, "zero_host_kv", spec.zero_host_kv),
                "dc_box" => set_field!(24, "dc_box", spec.dc_box),
                other => return Err(de::Error::unknown_field(other, MODEL_SPEC_FIELDS)),
            }
        }
        if !seen[0] {
            return Err(de::Error::missing_field("model"));
        }
        if let Some(raw_dq) = legacy_dq {
            let mapped =
                WeightPrecision::parse_legacy_dense_quant(&raw_dq).map_err(de::Error::custom)?;
            if spec.weight_precision.is_none() {
                spec.weight_precision = Some(mapped);
            }
        }
        Ok(spec)
    }
}

impl<'de> Deserialize<'de> for ModelSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_struct("ModelSpec", MODEL_SPEC_FIELDS, ModelSpecVisitor)
    }
}

impl ModelSpec {
    /// Draft loaders require an explicit conversion profile before automatic activation.
    /// Explicit requests are validated against the actual draft by its loader.
    #[must_use]
    pub fn speculation_enabled(&self, available: bool) -> bool {
        self.spec_enabled.unwrap_or(
            available
                && (matches!(
                    self.weight_precision,
                    Some(WeightPrecision::W4 | WeightPrecision::W4Conservative)
                ) || (self.weight_precision == Some(WeightPrecision::Q8)
                    && self.draft_model.is_none())),
        )
    }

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
            if !matches!(kv.as_str(), "q8" | "q4" | "k8v4") {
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
        ensure_valid(self.moe_min_k != Some(0), "moe_min_k must be >= 1")?;
        if let Some(dc_box) = &self.dc_box {
            dc_box.validate()?;
        }
        Ok(())
    }
}

/// Persisted registry mapping `model_id -> ModelSpec` (`models.json`).
///
/// Backed by a [`BTreeMap`] so serialized JSON output has deterministic key ordering.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
#[cfg_attr(feature = "schema", schemars(title = "XeDeek Model Registry"))]
pub struct ModelRegistry {
    models: BTreeMap<String, ModelSpec>,
}

impl_btree_store!(@map ModelRegistry, models, ModelSpec, "ModelRegistry");

impl ModelRegistry {
    /// Validates every model ID and [`ModelSpec`] in the registry.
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

    /// Validates and inserts or replaces `model_id`, returning any previous [`ModelSpec`].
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

    /// Iterates over registered model identifiers in sorted order.
    pub fn model_ids(&self) -> impl Iterator<Item = &str> {
        self.models.keys().map(String::as_str)
    }
}

/// Resolves a model asset `path` against `models_dir` and lexically normalizes it.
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

    #[test]
    fn resolves_paths_round_trips_and_validates() {
        let rel = ModelSpec {
            model: PathBuf::from("qwen3.8-flash-next"),
            draft_model: Some(PathBuf::from("./drafts/../draft/dflash")),
            tokenizer: Some(PathBuf::from("/abs/tokenizer.json")),
            ..ModelSpec::default()
        }
        .resolve_paths(Path::new("/srv/models"));
        eq_path(&rel.model, "/srv/models/qwen3.8-flash-next");
        eq_path(
            rel.draft_model.as_deref().unwrap(),
            "/srv/models/draft/dflash",
        );
        eq_path(rel.tokenizer.as_deref().unwrap(), "/abs/tokenizer.json");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models.json");
        assert!(ModelRegistry::load_or_empty(&path).unwrap().is_empty());

        let mut reg = ModelRegistry::new();
        let qwen = ModelSpec {
            draft_model: Some(PathBuf::from("qwen3.8-dflash")),
            max_ctx: Some(65536),
            kv_quant: Some("q8".into()),
            ple_quant: Some("bf16".into()),
            adaptive_k: Some("streak".into()),
            draft_conf: Some(0.65),
            ..ModelSpec::new("qwen3.8-flash-next")
        };
        assert!(reg
            .insert("qwen3.8-flash-next", qwen.clone())
            .unwrap()
            .is_none());
        assert!(reg
            .insert("inkling-2-mini", ModelSpec::new("inkling-2-mini"))
            .unwrap()
            .is_none());
        reg.save(&path).unwrap();
        let loaded = ModelRegistry::load(&path).unwrap();
        assert_eq!(loaded, reg);
        assert_eq!(
            loaded.model_ids().collect::<Vec<_>>(),
            vec!["inkling-2-mini", "qwen3.8-flash-next"]
        );

        // Legacy `l2_cache_mb` loads cleanly and is stripped on save.
        let legacy_path = dir.path().join("legacy.json");
        std::fs::write(
            &legacy_path,
            r#"{"m":{"model":"m-dir","l2_cache_mb":4096}}"#,
        )
        .unwrap();
        let legacy = ModelRegistry::load(&legacy_path).unwrap();
        assert_eq!(legacy.get("m").and_then(|s| s.l2_cache_mb), Some(4096));
        legacy.save(&legacy_path).unwrap();
        assert!(!std::fs::read_to_string(&legacy_path)
            .unwrap()
            .contains("l2_cache_mb"));

        let bad = |f: fn(&mut ModelSpec)| {
            let mut spec = ModelSpec::new("a-model");
            f(&mut spec);
            assert!(spec.validate().is_err());
        };
        assert!(reg.insert("   ", ModelSpec::new("a-model")).is_err());
        assert!(ModelSpec::new("").validate().is_err());
        bad(|s| s.kv_quant = Some("fp16".into()));
        bad(|s| s.ple_quant = Some("fp8".into()));
        bad(|s| s.adaptive_k = Some("magic".into()));
        bad(|s| s.draft_conf = Some(1.5));
        bad(|s| s.moe_top_p = Some(0.0));
        bad(|s| s.max_batch_size = Some(0));
        bad(|s| s.max_ctx = Some(0));
        bad(|s| s.vram_cap_gb = Some(-2.0));
        bad(|s| s.moe_min_k = Some(0));
        bad(|s| {
            s.dc_box = Some(DcBoxConfig {
                top_k_ub: 0,
                top_k_mid: 0,
                ..DcBoxConfig::default()
            });
        });

        #[cfg(feature = "schema")]
        {
            let schema = serde_json::to_value(schemars::schema_for!(ModelRegistry)).unwrap();
            assert_eq!(schema["$defs"]["ModelSpec"]["additionalProperties"], false);
            assert_eq!(
                schema["$defs"]["ModelSpec"]["required"],
                serde_json::json!(["model"])
            );
        }
    }

    #[test]
    fn weight_precision_variants_and_legacy_dense_quant_migration() {
        assert_eq!(WeightPrecision::default(), WeightPrecision::Auto);
        assert_eq!(WeightPrecision::Auto.as_str(), "auto");
        assert_eq!(WeightPrecision::Native.as_str(), "native");
        assert_eq!(WeightPrecision::Q8.as_str(), "q8");
        assert_eq!(WeightPrecision::W4.as_str(), "w4");
        assert_eq!(WeightPrecision::W4Conservative.as_str(), "w4-conservative");
        assert_eq!(
            "f16".parse::<WeightPrecision>().unwrap(),
            WeightPrecision::Native
        );
        assert_eq!(
            "auto".parse::<WeightPrecision>().unwrap(),
            WeightPrecision::Auto
        );
        assert_eq!(
            "q8_0".parse::<WeightPrecision>().unwrap(),
            WeightPrecision::Q8
        );
        assert_eq!(
            "w4a16_g128".parse::<WeightPrecision>().unwrap(),
            WeightPrecision::W4
        );
        assert_eq!(
            "w4-conservative".parse::<WeightPrecision>().unwrap(),
            WeightPrecision::W4Conservative
        );
        assert_eq!(
            "w4a16_g128_conservative"
                .parse::<WeightPrecision>()
                .unwrap(),
            WeightPrecision::W4Conservative
        );
        assert!("fp8".parse::<WeightPrecision>().is_err());

        let q8: ModelSpec = serde_json::from_str(r#"{"model":"m","dense_quant":"q8_0"}"#).unwrap();
        assert_eq!(q8.weight_precision, Some(WeightPrecision::Q8));
        assert!(!serde_json::to_string(&q8).unwrap().contains("dense_quant"));

        let w4: ModelSpec =
            serde_json::from_str(r#"{"model":"m","dense_quant":"w4a16_g128"}"#).unwrap();
        assert_eq!(w4.weight_precision, Some(WeightPrecision::W4));

        let w4c: ModelSpec =
            serde_json::from_str(r#"{"model":"m","dense_quant":"w4a16-conservative"}"#).unwrap();
        assert_eq!(w4c.weight_precision, Some(WeightPrecision::W4Conservative));

        let explicit_wins: ModelSpec = serde_json::from_str(
            r#"{"model":"m","weight_precision":"native","dense_quant":"w4a16_g128"}"#,
        )
        .unwrap();
        assert_eq!(
            explicit_wins.weight_precision,
            Some(WeightPrecision::Native)
        );
        assert!(!serde_json::to_string(&explicit_wins)
            .unwrap()
            .contains("dense_quant"));

        assert!(serde_json::from_str::<ModelSpec>(r#"{"model":"m","dense_quant":"fp8"}"#).is_err());
        assert!(serde_json::from_str::<ModelSpec>(r#"{"model":"m","unknown_key":1}"#).is_err());
        assert!(serde_json::from_str::<ModelSpec>(r#"{"dense_quant":"q8"}"#).is_err());

        let mut spec_auto = ModelSpec::new("m");
        assert!(!spec_auto.speculation_enabled(true));
        spec_auto.weight_precision = Some(WeightPrecision::W4Conservative);
        assert!(spec_auto.speculation_enabled(true));
        spec_auto.weight_precision = Some(WeightPrecision::Native);
        assert!(!spec_auto.speculation_enabled(true));
        spec_auto.spec_enabled = Some(true);
        assert!(spec_auto.speculation_enabled(true));
    }
}
