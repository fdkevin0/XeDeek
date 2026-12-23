//! Declarative target [`ModelFamily`] detection from HuggingFace `config.json` and Mistral
//! `params.json` metadata.
//!
//! Resolution runs in three explicit stages:
//! 1. Non-HuggingFace Mistral `params.json` schema check ([`ModelFamily::NemoChonk`]).
//! 2. Explicit `model_type` registry lookup ([`MODEL_TYPE_REGISTRY`]), which either selects a
//!    family directly, restricts detection to dense-only checkpoints (`llama`/`mistral`), permits
//!    structural capability inference (`qwen*`/`*eagle*`/`*dflash*`), or rejects unknown types.
//! 3. Priority-ordered structural capability rules ([`STRUCTURAL_FAMILY_RULES`]) evaluated against
//!    extracted [`StructuralCaps`] bitflags.

use serde_json::Value;
use xedeek_core::ModelFamily;

use super::manifest::{parse_raw_hf_config, raw_model_type, raw_text, RawHfConfig};
use crate::HfError;

/// Matcher predicate evaluated against a lowercased HuggingFace `model_type` string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelTypeMatch {
    /// Exact lowercase string match (e.g. `"deepseek_v3"`).
    Exact(&'static str),
    /// Lowercase prefix match (e.g. `"inkling"`, `"qwen"`).
    Prefix(&'static str),
    /// Lowercase substring match (e.g. `"eagle"`, `"dflash"`).
    Contains(&'static str),
}

impl ModelTypeMatch {
    fn matches(self, lower: &str) -> bool {
        match self {
            Self::Exact(pat) => lower == pat,
            Self::Prefix(pat) => lower.starts_with(pat),
            Self::Contains(pat) => lower.contains(pat),
        }
    }
}

/// Dispatch outcome for a recognized HuggingFace `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelTypeAction {
    /// Unconditionally selects a target [`ModelFamily`].
    Direct(ModelFamily),
    /// Restricts structural inference to standard dense transformers (rejects MoE / GDN markers).
    DenseOnly,
    /// Permits full structural capability inference across Qwen and draft checkpoints.
    Structural,
}

/// Declarative entry mapping a HuggingFace `model_type` pattern to its detection policy.
#[derive(Debug, Clone, Copy)]
struct ModelTypeRule {
    matcher: ModelTypeMatch,
    action: ModelTypeAction,
}

/// Explicit HuggingFace `model_type` registry evaluated in priority order.
const MODEL_TYPE_REGISTRY: &[ModelTypeRule] = &[
    ModelTypeRule {
        matcher: ModelTypeMatch::Prefix("inkling"),
        action: ModelTypeAction::Direct(ModelFamily::InklingLoopedMoe),
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Prefix("gpt_oss"),
        action: ModelTypeAction::Direct(ModelFamily::GptOssMoe),
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Exact("glm4_moe_lite"),
        action: ModelTypeAction::Direct(ModelFamily::MlaMoe),
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Exact("deepseek_v3"),
        action: ModelTypeAction::Direct(ModelFamily::MlaMoe),
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Exact("deepseek_v2"),
        action: ModelTypeAction::Direct(ModelFamily::MlaMoe),
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Exact("llama"),
        action: ModelTypeAction::DenseOnly,
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Exact("mistral"),
        action: ModelTypeAction::DenseOnly,
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Prefix("qwen"),
        action: ModelTypeAction::Structural,
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Contains("eagle"),
        action: ModelTypeAction::Structural,
    },
    ModelTypeRule {
        matcher: ModelTypeMatch::Contains("dflash"),
        action: ModelTypeAction::Structural,
    },
];

/// Structural capability bitflags extracted from a parsed HuggingFace `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StructuralCaps(u8);

impl StructuralCaps {
    const NONE: Self = Self(0);
    const LOOP: Self = Self(1 << 0);
    const GDN: Self = Self(1 << 1);
    const EXPERTS: Self = Self(1 << 2);
    const FLASH_MARKERS: Self = Self(1 << 3);
    const DENSE_CORE: Self = Self(1 << 4);

    const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn contains_all(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    const fn contains_any(self, mask: Self) -> bool {
        mask.0 == 0 || (self.0 & mask.0) != 0
    }

    fn from_raw(raw: &RawHfConfig, tcfg: &RawHfConfig) -> Self {
        let mut caps = Self::NONE;
        if tcfg.loop_config.is_some()
            || raw.loop_config.is_some()
            || tcfg.loop_repeats.unwrap_or(1) > 1
        {
            caps = caps.with(Self::LOOP);
        }
        if tcfg.linear_num_key_heads.is_some() {
            caps = caps.with(Self::GDN);
        }
        if tcfg.num_experts.unwrap_or(0) > 0 {
            caps = caps.with(Self::EXPERTS);
        }
        if tcfg.hc_count.is_some() || tcfg.ple_layer_ids.is_some() || tcfg.indexer_n_heads.is_some()
        {
            caps = caps.with(Self::FLASH_MARKERS);
        }
        if tcfg.num_hidden_layers.is_some()
            && tcfg.hidden_size.is_some()
            && tcfg.intermediate_size.is_some()
            && tcfg.num_attention_heads.is_some()
            && tcfg.num_key_value_heads.is_some()
            && tcfg.vocab_size.is_some()
        {
            caps = caps.with(Self::DENSE_CORE);
        }
        caps
    }
}

/// Scope filter controlling which `model_type` policy a structural rule applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleScope {
    /// Applies under both dense-only and structural policies.
    Any,
    /// Applies only to `DenseOnly` `model_type` entries (`llama`, `mistral`).
    DenseOnly,
    /// Applies only when full structural inference is allowed (`qwen*`, `*eagle*`, `*dflash*`, or absent).
    Structural,
}

impl RuleScope {
    const fn matches(self, dense_only: bool) -> bool {
        match self {
            Self::Any => true,
            Self::DenseOnly => dense_only,
            Self::Structural => !dense_only,
        }
    }
}

/// Outcome of a matched structural capability rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StructuralOutcome {
    Family(ModelFamily),
    Reject(&'static str),
}

/// Declarative structural capability rule evaluated in priority order.
#[derive(Debug, Clone, Copy)]
struct StructuralRule {
    scope: RuleScope,
    /// Every bit in `require_all` must be present in [`StructuralCaps`].
    require_all: StructuralCaps,
    /// When non-empty, at least one bit in `require_any` must be present in [`StructuralCaps`].
    require_any: StructuralCaps,
    outcome: StructuralOutcome,
}

/// Priority-ordered structural capability rules evaluated after [`MODEL_TYPE_REGISTRY`].
const STRUCTURAL_FAMILY_RULES: &[StructuralRule] = &[
    StructuralRule {
        scope: RuleScope::Any,
        require_all: StructuralCaps::LOOP,
        require_any: StructuralCaps::NONE,
        outcome: StructuralOutcome::Family(ModelFamily::InklingLoopedMoe),
    },
    StructuralRule {
        scope: RuleScope::DenseOnly,
        require_all: StructuralCaps::NONE,
        require_any: StructuralCaps::GDN.with(StructuralCaps::EXPERTS),
        outcome: StructuralOutcome::Reject(
            "llama/mistral checkpoints with MoE experts or linear attention are unsupported",
        ),
    },
    StructuralRule {
        scope: RuleScope::Structural,
        require_all: StructuralCaps::GDN,
        require_any: StructuralCaps::EXPERTS.with(StructuralCaps::FLASH_MARKERS),
        outcome: StructuralOutcome::Family(ModelFamily::FlashNextMoe),
    },
    StructuralRule {
        scope: RuleScope::Structural,
        require_all: StructuralCaps::GDN,
        require_any: StructuralCaps::NONE,
        outcome: StructuralOutcome::Family(ModelFamily::Qwen38Dense),
    },
    StructuralRule {
        scope: RuleScope::Structural,
        require_all: StructuralCaps::EXPERTS,
        require_any: StructuralCaps::NONE,
        outcome: StructuralOutcome::Family(ModelFamily::HybridMoe),
    },
    StructuralRule {
        scope: RuleScope::Any,
        require_all: StructuralCaps::DENSE_CORE,
        require_any: StructuralCaps::NONE,
        outcome: StructuralOutcome::Family(ModelFamily::Qwen3Dense),
    },
];

/// Returns `true` when `cfg` matches the Mistral 5 (`NemoChonk`) `params.json` layout.
pub(crate) fn is_nemochonk_params(cfg: &Value) -> bool {
    cfg.get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .is_some()
        && cfg.get("gdp").is_some()
        && cfg.get("dsa").is_some()
        && cfg.get("moe").is_some()
}

fn lookup_model_type_policy(
    raw: &RawHfConfig,
    tcfg: &RawHfConfig,
) -> Result<ModelTypeAction, HfError> {
    let Some(mtype) = raw_model_type(tcfg, raw) else {
        return Ok(ModelTypeAction::Structural);
    };
    let lower = mtype.to_ascii_lowercase();
    MODEL_TYPE_REGISTRY
        .iter()
        .find(|rule| rule.matcher.matches(&lower))
        .map(|rule| rule.action)
        .ok_or_else(|| {
            HfError::InvalidInput(format!("unsupported HuggingFace model_type {mtype:?}"))
        })
}

/// Auto-detects the XeDeek [`ModelFamily`] from a HuggingFace `config.json` or Mistral `params.json` value.
pub fn detect_model_family(hf_cfg: &Value) -> Result<ModelFamily, HfError> {
    if is_nemochonk_params(hf_cfg) {
        return Ok(ModelFamily::NemoChonk);
    }
    detect_model_family_raw(&parse_raw_hf_config(hf_cfg)?)
}

pub(crate) fn detect_model_family_raw(raw: &RawHfConfig) -> Result<ModelFamily, HfError> {
    let tcfg = raw_text(raw);
    let dense_only = match lookup_model_type_policy(raw, tcfg)? {
        ModelTypeAction::Direct(family) => return Ok(family),
        ModelTypeAction::DenseOnly => true,
        ModelTypeAction::Structural => false,
    };

    let caps = StructuralCaps::from_raw(raw, tcfg);
    for rule in STRUCTURAL_FAMILY_RULES {
        if rule.scope.matches(dense_only)
            && caps.contains_all(rule.require_all)
            && caps.contains_any(rule.require_any)
        {
            return match rule.outcome {
                StructuralOutcome::Family(family) => Ok(family),
                StructuralOutcome::Reject(msg) => Err(HfError::InvalidInput(msg.into())),
            };
        }
    }

    Err(HfError::InvalidInput(
        "could not detect supported XeDeek model family from config.json".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map};

    fn dense_core() -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("num_hidden_layers".into(), json!(28));
        m.insert("hidden_size".into(), json!(1024));
        m.insert("intermediate_size".into(), json!(3072));
        m.insert("num_attention_heads".into(), json!(16));
        m.insert("num_key_value_heads".into(), json!(8));
        m.insert("vocab_size".into(), json!(151_936));
        m
    }

    fn dense_with(extra: &[(&str, Value)]) -> Value {
        let mut m = dense_core();
        for (k, v) in extra {
            m.insert((*k).into(), v.clone());
        }
        Value::Object(m)
    }

    fn expect_invalid_input(cfg: &Value, expected_substr: &str) {
        let err = detect_model_family(cfg).expect_err(&format!("expected error for {cfg}"));
        match err {
            HfError::InvalidInput(msg) => assert!(
                msg.contains(expected_substr),
                "expected error containing {expected_substr:?}, got {msg:?}"
            ),
            other => panic!("expected HfError::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn explicit_model_type_registry_detects_direct_families_case_insensitively() {
        for (mtype, expected) in [
            ("inkling", ModelFamily::InklingLoopedMoe),
            ("inkling_2_mini", ModelFamily::InklingLoopedMoe),
            ("INKLING-V2", ModelFamily::InklingLoopedMoe),
            ("gpt_oss", ModelFamily::GptOssMoe),
            ("GPT_OSS_20B", ModelFamily::GptOssMoe),
            ("glm4_moe_lite", ModelFamily::MlaMoe),
            ("deepseek_v3", ModelFamily::MlaMoe),
            ("deepseek_v2", ModelFamily::MlaMoe),
            ("DeepSeek_V3", ModelFamily::MlaMoe),
        ] {
            assert_eq!(
                detect_model_family(&json!({ "model_type": mtype })).unwrap(),
                expected,
                "model_type={mtype}"
            );
            assert_eq!(
                detect_model_family(&json!({
                    "model_type": "wrapper_ignored_when_text_config_sets_it",
                    "text_config": { "model_type": mtype }
                }))
                .unwrap(),
                expected,
                "nested text_config.model_type={mtype}"
            );
        }
    }

    #[test]
    fn structural_rules_detect_every_target_family() {
        // Qwen3Dense: qwen*, llama, mistral, eagle, dflash, and omitted model_type.
        for mtype in [
            Some("qwen3"),
            Some("Qwen2"),
            Some("llama"),
            Some("Mistral"),
            Some("eagle3"),
            Some("qwen3_dflash"),
            None,
        ] {
            let cfg = match mtype {
                Some(mt) => dense_with(&[("model_type", json!(mt))]),
                None => dense_with(&[]),
            };
            assert_eq!(
                detect_model_family(&cfg).unwrap(),
                ModelFamily::Qwen3Dense,
                "dense model_type={mtype:?}"
            );
        }

        // HybridMoe: MoE experts without GDN linear attention.
        assert_eq!(
            detect_model_family(&json!({ "model_type": "qwen3_moe", "num_experts": 128 })).unwrap(),
            ModelFamily::HybridMoe
        );
        assert_eq!(
            detect_model_family(&json!({ "num_experts": 8 })).unwrap(),
            ModelFamily::HybridMoe
        );

        // Qwen38Dense: GDN linear attention without experts or Flash-Next markers.
        assert_eq!(
            detect_model_family(&json!({
                "model_type": "qwen3_5",
                "linear_num_key_heads": 16
            }))
            .unwrap(),
            ModelFamily::Qwen38Dense
        );
        assert_eq!(
            detect_model_family(&json!({
                "model_type": "qwen3_5",
                "linear_num_key_heads": 16,
                "num_experts": 0
            }))
            .unwrap(),
            ModelFamily::Qwen38Dense
        );

        // FlashNextMoe: GDN + experts or any Flash-Next marker (HC, PLE, or QSA indexer).
        for flash_cfg in [
            json!({ "model_type": "qwen3_5_moe", "linear_num_key_heads": 16, "num_experts": 256 }),
            json!({ "model_type": "qwen4", "linear_num_key_heads": 16, "hc_count": 4 }),
            json!({ "model_type": "qwen4", "linear_num_key_heads": 16, "ple_layer_ids": [1] }),
            json!({ "model_type": "qwen4", "linear_num_key_heads": 16, "indexer_n_heads": 4 }),
            json!({
                "model_type": "qwen3_5_vl",
                "text_config": { "linear_num_key_heads": 16, "num_experts": 128 }
            }),
        ] {
            assert_eq!(
                detect_model_family(&flash_cfg).unwrap(),
                ModelFamily::FlashNextMoe,
                "flash_cfg={flash_cfg}"
            );
        }

        // InklingLoopedMoe via structural loop markers (root loop_config, text_config.loop_config,
        // or loop_repeats > 1), taking precedence over GDN / experts.
        for loop_cfg in [
            json!({ "loop_config": { "loop_repeats": 2 } }),
            json!({ "text_config": { "loop_config": { "core_start": 2 } } }),
            json!({ "model_type": "qwen3", "loop_repeats": 2, "linear_num_key_heads": 16, "num_experts": 64 }),
        ] {
            assert_eq!(
                detect_model_family(&loop_cfg).unwrap(),
                ModelFamily::InklingLoopedMoe,
                "loop_cfg={loop_cfg}"
            );
        }
    }

    #[test]
    fn nemochonk_params_json_detection_and_missing_key_boundaries() {
        let valid_params = json!({
            "hybrid_layer_pattern": "M-M-M*EM",
            "gdp": { "n_qk_heads": 24 },
            "dsa": { "topk": 2048 },
            "moe": { "num_experts": 128 }
        });
        assert_eq!(
            detect_model_family(&valid_params).unwrap(),
            ModelFamily::NemoChonk
        );

        // Missing any required NemoChonk params.json key or non-string hybrid_layer_pattern must not
        // falsely match NemoChonk.
        for incomplete in [
            json!({ "gdp": {}, "dsa": {}, "moe": {} }),
            json!({ "hybrid_layer_pattern": 42, "gdp": {}, "dsa": {}, "moe": {} }),
            json!({ "hybrid_layer_pattern": "M-M*", "dsa": {}, "moe": {} }),
            json!({ "hybrid_layer_pattern": "M-M*", "gdp": {}, "moe": {} }),
            json!({ "hybrid_layer_pattern": "M-M*", "gdp": {}, "dsa": {} }),
        ] {
            expect_invalid_input(
                &incomplete,
                "could not detect supported XeDeek model family from config.json",
            );
        }
    }

    #[test]
    fn dense_only_and_unsupported_combinations_preserve_exact_errors() {
        // Unsupported model_type preserves original casing in error message.
        for bad_type in ["Gemma2", "phi3", "deepseek_v4", "llama2", "mistral_moe"] {
            expect_invalid_input(
                &dense_with(&[("model_type", json!(bad_type))]),
                &format!("unsupported HuggingFace model_type {bad_type:?}"),
            );
        }

        // Dense-only llama/mistral rejects MoE experts or linear attention.
        for mt in ["llama", "mistral", "LLAMA", "Mistral"] {
            expect_invalid_input(
                &dense_with(&[("model_type", json!(mt)), ("num_experts", json!(8))]),
                "llama/mistral checkpoints with MoE experts or linear attention are unsupported",
            );
            expect_invalid_input(
                &dense_with(&[
                    ("model_type", json!(mt)),
                    ("linear_num_key_heads", json!(16)),
                ]),
                "llama/mistral checkpoints with MoE experts or linear attention are unsupported",
            );
            // Zero experts is treated as dense, not MoE.
            assert_eq!(
                detect_model_family(&dense_with(&[
                    ("model_type", json!(mt)),
                    ("num_experts", json!(0)),
                ]))
                .unwrap(),
                ModelFamily::Qwen3Dense
            );
        }

        // loop_repeats == 1 is not looped; flash markers without GDN do not promote to FlashNextMoe.
        assert_eq!(
            detect_model_family(&dense_with(&[
                ("model_type", json!("qwen3")),
                ("loop_repeats", json!(1)),
                ("hc_count", json!(4)),
            ]))
            .unwrap(),
            ModelFamily::Qwen3Dense
        );

        // Incomplete dense core missing any required field returns fallback detection error.
        let required_keys = [
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
        ];
        for omitted in required_keys {
            let mut partial = dense_core();
            partial.remove(omitted);
            partial.insert("model_type".into(), json!("qwen3"));
            expect_invalid_input(
                &Value::Object(partial),
                "could not detect supported XeDeek model family from config.json",
            );
        }
        expect_invalid_input(
            &json!({}),
            "could not detect supported XeDeek model family from config.json",
        );
    }

    #[test]
    fn covers_every_model_family_variant() {
        // Exhaustively verify every ModelFamily variant's detection contract: 8 target families are
        // produced by detect_model_family, while Eagle3Draft is assigned exclusively by draft inspection.
        let all_variants = [
            ModelFamily::Qwen3Dense,
            ModelFamily::Eagle3Draft,
            ModelFamily::HybridMoe,
            ModelFamily::InklingLoopedMoe,
            ModelFamily::Qwen38Dense,
            ModelFamily::FlashNextMoe,
            ModelFamily::GptOssMoe,
            ModelFamily::MlaMoe,
            ModelFamily::NemoChonk,
        ];
        for family in all_variants {
            let detected = match family {
                ModelFamily::Qwen3Dense => detect_model_family(&dense_with(&[])).unwrap(),
                ModelFamily::Eagle3Draft => {
                    // Eagle config.json passes structural detection as Qwen3Dense; draft_parse
                    // assigns ModelFamily::Eagle3Draft when inspecting a drafter directory.
                    assert_eq!(
                        detect_model_family(&dense_with(&[("model_type", json!("eagle3"))]))
                            .unwrap(),
                        ModelFamily::Qwen3Dense
                    );
                    continue;
                }
                ModelFamily::HybridMoe => {
                    detect_model_family(&json!({ "num_experts": 64 })).unwrap()
                }
                ModelFamily::InklingLoopedMoe => {
                    detect_model_family(&json!({ "model_type": "inkling" })).unwrap()
                }
                ModelFamily::Qwen38Dense => {
                    detect_model_family(&json!({ "linear_num_key_heads": 16 })).unwrap()
                }
                ModelFamily::FlashNextMoe => detect_model_family(&json!({
                    "linear_num_key_heads": 16,
                    "num_experts": 128
                }))
                .unwrap(),
                ModelFamily::GptOssMoe => {
                    detect_model_family(&json!({ "model_type": "gpt_oss" })).unwrap()
                }
                ModelFamily::MlaMoe => {
                    detect_model_family(&json!({ "model_type": "deepseek_v3" })).unwrap()
                }
                ModelFamily::NemoChonk => detect_model_family(&json!({
                    "hybrid_layer_pattern": "M*E",
                    "gdp": {},
                    "dsa": {},
                    "moe": {}
                }))
                .unwrap(),
            };
            assert_eq!(detected, family);
        }
    }
}
