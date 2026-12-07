//! Parameter definitions, capability-aware filtering, stepping, and validation for `xedeek tui`.
//!
//! Splits parameters cleanly into two lifecycles:
//! - **Sampling (instant, 0 ms reload)**: sent per-request to `/v1/chat/completions`.
//! - **Engine (persisted to `models.json`, reload on save)**: dynamically filtered via
//!   [`ModelFamily::capabilities`].

use std::path::PathBuf;

use xedeek_core::{ModelFamily, ModelSpec};

/// Instant request-time sampling parameters (zero reload cost).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SamplingConfig {
    pub(super) temperature: f64,
    pub(super) top_p: f64,
    pub(super) top_k: i64,
    pub(super) min_p: f64,
    pub(super) max_tokens: usize,
    pub(super) enable_thinking: bool,
    pub(super) system_prompt: String,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            max_tokens: 2048,
            enable_thinking: true,
            system_prompt: String::new(),
        }
    }
}

/// Individual editable parameter inside `[1] Params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParamField {
    // --- Sampling (Instant, 0 ms reload) ---
    Temperature,
    TopP,
    TopK,
    MinP,
    MaxTokens,
    EnableThinking,
    SystemPrompt,
    // --- Engine (Persisted to models.json, reload on save) ---
    MaxCtx,
    SpecEnabled,
    DraftModel,
    DraftK,
    KvQuant,
    PleQuant,
    VramCapGb,
    L2CacheMb,
    MaxBatchSize,
    MoeTopP,
    MoeMinK,
    DefaultMaxTokens,
}

impl ParamField {
    pub(super) const fn is_engine(self) -> bool {
        !matches!(
            self,
            Self::Temperature
                | Self::TopP
                | Self::TopK
                | Self::MinP
                | Self::MaxTokens
                | Self::EnableThinking
                | Self::SystemPrompt
        )
    }

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Temperature => "temperature",
            Self::TopP => "top_p",
            Self::TopK => "top_k",
            Self::MinP => "min_p",
            Self::MaxTokens => "max_tokens",
            Self::EnableThinking => "enable_thinking",
            Self::SystemPrompt => "system_prompt",
            Self::MaxCtx => "max_ctx",
            Self::SpecEnabled => "spec_enabled",
            Self::DraftModel => "draft_model",
            Self::DraftK => "draft_k",
            Self::KvQuant => "kv_quant",
            Self::PleQuant => "ple_quant",
            Self::VramCapGb => "vram_cap_gb",
            Self::L2CacheMb => "l2_cache_mb",
            Self::MaxBatchSize => "max_batch_size",
            Self::MoeTopP => "moe_top_p",
            Self::MoeMinK => "moe_min_k",
            Self::DefaultMaxTokens => "default_max_tokens",
        }
    }

    pub(super) const fn hint(self) -> &'static str {
        match self {
            Self::Temperature => "float >= 0.0 (0 = greedy)",
            Self::TopP => "float in (0.0, 1.0]",
            Self::TopK => "integer >= 0 (0 = disabled)",
            Self::MinP => "float in [0.0, 1.0] (0 = off)",
            Self::MaxTokens => "positive integer (e.g. 2048)",
            Self::EnableThinking => "true | false",
            Self::SystemPrompt => "system instruction text (empty = none)",
            Self::MaxCtx => "positive integer or empty (default)",
            Self::SpecEnabled => "auto | true | false",
            Self::DraftModel => "relative/absolute path or empty (none)",
            Self::DraftK => "1..=7 or empty (default)",
            Self::KvQuant => "auto | q8 | q4",
            Self::PleQuant => "auto | bf16 | q8 | w4",
            Self::VramCapGb => "float >= 0.0 (0 = auto) or empty",
            Self::L2CacheMb => "integer >= 0 or empty (default)",
            Self::MaxBatchSize => "1..=8 or empty (default)",
            Self::MoeTopP => "float in (0.0, 1.0] or empty",
            Self::MoeMinK => "integer >= 1 or empty",
            Self::DefaultMaxTokens => "integer >= 0 (0 = unlimited) or empty",
        }
    }
}

/// Returns the ordered visible parameter list for `family`, dynamically filtering engine fields
/// using [`ModelFamily::capabilities`].
pub(super) fn visible_param_fields(family: Option<ModelFamily>) -> Vec<ParamField> {
    let mut fields = vec![
        ParamField::Temperature,
        ParamField::TopP,
        ParamField::TopK,
        ParamField::MinP,
        ParamField::MaxTokens,
        ParamField::EnableThinking,
        ParamField::SystemPrompt,
        ParamField::MaxCtx,
        ParamField::SpecEnabled,
        ParamField::DraftModel,
        ParamField::DraftK,
    ];
    if let Some(fam) = family {
        let caps = fam.capabilities();
        if caps.supports_kv_quant {
            fields.push(ParamField::KvQuant);
        }
        if caps.supports_ple_quant {
            fields.push(ParamField::PleQuant);
        }
        fields.push(ParamField::VramCapGb);
        if caps.supports_l2_cache {
            fields.push(ParamField::L2CacheMb);
        }
        if caps.max_batch_size > 1 {
            fields.push(ParamField::MaxBatchSize);
        }
        if caps.supports_moe_pruning {
            fields.push(ParamField::MoeTopP);
            fields.push(ParamField::MoeMinK);
        }
    } else {
        fields.extend([
            ParamField::KvQuant,
            ParamField::PleQuant,
            ParamField::VramCapGb,
            ParamField::L2CacheMb,
            ParamField::MaxBatchSize,
            ParamField::MoeTopP,
            ParamField::MoeMinK,
        ]);
    }
    fields.push(ParamField::DefaultMaxTokens);
    fields
}

pub(super) fn is_engine_field_dirty(
    field: ParamField,
    saved: &ModelSpec,
    edit: &ModelSpec,
) -> bool {
    match field {
        ParamField::MaxCtx => saved.max_ctx != edit.max_ctx,
        ParamField::SpecEnabled => saved.spec_enabled != edit.spec_enabled,
        ParamField::DraftModel => saved.draft_model != edit.draft_model,
        ParamField::DraftK => saved.draft_k != edit.draft_k,
        ParamField::KvQuant => saved.kv_quant != edit.kv_quant,
        ParamField::PleQuant => saved.ple_quant != edit.ple_quant,
        ParamField::VramCapGb => saved.vram_cap_gb != edit.vram_cap_gb,
        ParamField::L2CacheMb => saved.l2_cache_mb != edit.l2_cache_mb,
        ParamField::MaxBatchSize => saved.max_batch_size != edit.max_batch_size,
        ParamField::MoeTopP => saved.moe_top_p != edit.moe_top_p,
        ParamField::MoeMinK => saved.moe_min_k != edit.moe_min_k,
        ParamField::DefaultMaxTokens => saved.default_max_tokens != edit.default_max_tokens,
        _ => false,
    }
}

pub(super) fn format_param_display(
    field: ParamField,
    sampling: &SamplingConfig,
    spec: Option<&ModelSpec>,
) -> String {
    match field {
        ParamField::Temperature => format!("{:.2}", sampling.temperature),
        ParamField::TopP => format!("{:.2}", sampling.top_p),
        ParamField::TopK => sampling.top_k.to_string(),
        ParamField::MinP => format!("{:.2}", sampling.min_p),
        ParamField::MaxTokens => sampling.max_tokens.to_string(),
        ParamField::EnableThinking => bool_label(sampling.enable_thinking).to_owned(),
        ParamField::SystemPrompt => {
            if sampling.system_prompt.is_empty() {
                "(none)".to_owned()
            } else {
                truncate_inline(&sampling.system_prompt, 18)
            }
        }
        _ => {
            let Some(spec) = spec else {
                return "—".to_owned();
            };
            match field {
                ParamField::MaxCtx => opt_display(spec.max_ctx, "auto"),
                ParamField::SpecEnabled => match spec.spec_enabled {
                    None => "auto".to_owned(),
                    Some(v) => bool_label(v).to_owned(),
                },
                ParamField::DraftModel => spec.draft_model.as_ref().map_or_else(
                    || "none".to_owned(),
                    |p| truncate_inline(&p.display().to_string(), 18),
                ),
                ParamField::DraftK => opt_display(spec.draft_k, "auto"),
                ParamField::KvQuant => spec.kv_quant.clone().unwrap_or_else(|| "auto".to_owned()),
                ParamField::PleQuant => spec.ple_quant.clone().unwrap_or_else(|| "bf16".to_owned()),
                ParamField::VramCapGb => spec
                    .vram_cap_gb
                    .map_or_else(|| "auto".to_owned(), |v| format!("{v:.2}")),
                ParamField::L2CacheMb => opt_display(spec.l2_cache_mb, "auto"),
                ParamField::MaxBatchSize => opt_display(spec.max_batch_size, "auto"),
                ParamField::MoeTopP => spec
                    .moe_top_p
                    .map_or_else(|| "auto".to_owned(), |v| format!("{v:.2}")),
                ParamField::MoeMinK => opt_display(spec.moe_min_k, "auto"),
                ParamField::DefaultMaxTokens => opt_display(spec.default_max_tokens, "auto"),
                _ => "—".to_owned(),
            }
        }
    }
}

pub(super) fn raw_param_edit_value(
    field: ParamField,
    sampling: &SamplingConfig,
    spec: Option<&ModelSpec>,
) -> String {
    match field {
        ParamField::SystemPrompt => sampling.system_prompt.clone(),
        ParamField::DraftModel => spec
            .and_then(|s| s.draft_model.as_ref())
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        _ => {
            let displayed = format_param_display(field, sampling, spec);
            if matches!(displayed.as_str(), "auto" | "none" | "(none)" | "—") {
                String::new()
            } else {
                displayed
            }
        }
    }
}

pub(super) fn step_param_value(
    field: ParamField,
    dir: i32,
    family: Option<ModelFamily>,
    sampling: &mut SamplingConfig,
    spec: Option<&mut ModelSpec>,
) {
    let sign = f64::from(dir);
    match field {
        ParamField::Temperature => {
            let next = ((sampling.temperature + 0.05 * sign) * 100.0).round() / 100.0;
            sampling.temperature = next.clamp(0.0, 2.0);
        }
        ParamField::TopP => {
            let next = ((sampling.top_p + 0.05 * sign) * 100.0).round() / 100.0;
            sampling.top_p = next.clamp(0.05, 1.0);
        }
        ParamField::TopK => {
            sampling.top_k = (sampling.top_k + i64::from(dir) * 5).clamp(0, 200);
        }
        ParamField::MinP => {
            let next = ((sampling.min_p + 0.01 * sign) * 100.0).round() / 100.0;
            sampling.min_p = next.clamp(0.0, 1.0);
        }
        ParamField::MaxTokens => {
            let cur = sampling.max_tokens as isize;
            let step = if cur >= 2048 { 512 } else { 256 };
            sampling.max_tokens = (cur + (dir as isize) * step).clamp(64, 32_768) as usize;
        }
        ParamField::EnableThinking => {
            sampling.enable_thinking = !sampling.enable_thinking;
        }
        ParamField::SystemPrompt => {}
        _ => {
            let Some(spec) = spec else {
                return;
            };
            let max_batch = family.map_or(8, |f| f.capabilities().max_batch_size);
            match field {
                ParamField::MaxCtx => {
                    const STEPS: [usize; 7] =
                        [4096, 8192, 16_384, 32_768, 65_536, 131_072, 262_144];
                    spec.max_ctx = step_discrete_opt(spec.max_ctx, &STEPS, dir);
                }
                ParamField::SpecEnabled => {
                    spec.spec_enabled = match (spec.spec_enabled, dir > 0) {
                        (None, true) | (Some(false), false) => Some(true),
                        (Some(true), true) | (None, false) => Some(false),
                        (Some(false), true) | (Some(true), false) => None,
                    };
                }
                ParamField::DraftK => {
                    const STEPS: [usize; 7] = [1, 2, 3, 4, 5, 6, 7];
                    spec.draft_k = step_discrete_opt(spec.draft_k, &STEPS, dir);
                }
                ParamField::KvQuant => {
                    spec.kv_quant = cycle_opt_str(spec.kv_quant.as_deref(), &["q8", "q4"], dir);
                }
                ParamField::PleQuant => {
                    spec.ple_quant =
                        cycle_opt_str(spec.ple_quant.as_deref(), &["bf16", "q8", "w4"], dir);
                }
                ParamField::VramCapGb => {
                    let cur = spec.vram_cap_gb.unwrap_or(0.0);
                    let next = ((cur + 0.25 * sign) * 100.0).round() / 100.0;
                    spec.vram_cap_gb = (next > 0.0).then_some(next.min(64.0));
                }
                ParamField::L2CacheMb => {
                    const STEPS: [usize; 6] = [0, 512, 1024, 2048, 4096, 8192];
                    spec.l2_cache_mb = step_discrete_opt(spec.l2_cache_mb, &STEPS, dir);
                }
                ParamField::MaxBatchSize => {
                    let cur = spec.max_batch_size.unwrap_or(1) as isize;
                    spec.max_batch_size =
                        Some((cur + dir as isize).clamp(1, max_batch as isize) as usize);
                }
                ParamField::MoeTopP => {
                    let cur = f64::from(spec.moe_top_p.unwrap_or(1.0));
                    let next = ((cur + 0.02 * sign) * 100.0).round() / 100.0;
                    spec.moe_top_p = (next < 1.0).then_some(next.clamp(0.5, 1.0) as f32);
                }
                ParamField::MoeMinK => {
                    const STEPS: [usize; 6] = [1, 2, 4, 6, 8, 12];
                    spec.moe_min_k = step_discrete_opt(spec.moe_min_k, &STEPS, dir);
                }
                ParamField::DefaultMaxTokens => {
                    const STEPS: [usize; 5] = [0, 512, 1024, 2048, 4096];
                    spec.default_max_tokens =
                        step_discrete_opt(spec.default_max_tokens, &STEPS, dir);
                }
                _ => {}
            }
        }
    }
}

pub(super) fn apply_param_text(
    field: ParamField,
    raw: &str,
    sampling: &mut SamplingConfig,
    spec: Option<&mut ModelSpec>,
) -> Result<(), String> {
    let trimmed = raw.trim();
    match field {
        ParamField::Temperature => {
            let v: f64 = trimmed.parse().map_err(|_| "Invalid float".to_owned())?;
            if !v.is_finite() || v < 0.0 {
                return Err("temperature must be >= 0.0".to_owned());
            }
            sampling.temperature = v;
            Ok(())
        }
        ParamField::TopP => {
            let v: f64 = trimmed.parse().map_err(|_| "Invalid float".to_owned())?;
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err("top_p must be in (0.0, 1.0]".to_owned());
            }
            sampling.top_p = v;
            Ok(())
        }
        ParamField::TopK => {
            let v: i64 = trimmed.parse().map_err(|_| "Invalid integer".to_owned())?;
            if v < 0 {
                return Err("top_k must be >= 0".to_owned());
            }
            sampling.top_k = v;
            Ok(())
        }
        ParamField::MinP => {
            let v: f64 = trimmed.parse().map_err(|_| "Invalid float".to_owned())?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err("min_p must be in [0.0, 1.0]".to_owned());
            }
            sampling.min_p = v;
            Ok(())
        }
        ParamField::MaxTokens => {
            let v: usize = trimmed.parse().map_err(|_| "Invalid integer".to_owned())?;
            if v == 0 {
                return Err("max_tokens must be >= 1".to_owned());
            }
            sampling.max_tokens = v;
            Ok(())
        }
        ParamField::EnableThinking => {
            sampling.enable_thinking = parse_bool_str(trimmed)?;
            Ok(())
        }
        ParamField::SystemPrompt => {
            trimmed.clone_into(&mut sampling.system_prompt);
            Ok(())
        }
        _ => {
            let Some(spec) = spec else {
                return Err("No model spec loaded".to_owned());
            };
            apply_engine_param_text(field, trimmed, spec)
        }
    }
}

fn apply_engine_param_text(
    field: ParamField,
    trimmed: &str,
    spec: &mut ModelSpec,
) -> Result<(), String> {
    let is_auto = trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto");
    match field {
        ParamField::MaxCtx => {
            let v = parse_opt_usize(trimmed)?;
            if v == Some(0) {
                return Err("max_ctx must be >= 1".to_owned());
            }
            spec.max_ctx = v;
        }
        ParamField::SpecEnabled => {
            spec.spec_enabled = if is_auto {
                None
            } else {
                Some(parse_bool_str(trimmed)?)
            };
        }
        ParamField::DraftModel => {
            spec.draft_model = if is_auto || trimmed.eq_ignore_ascii_case("none") {
                None
            } else {
                Some(PathBuf::from(trimmed))
            };
        }
        ParamField::DraftK => {
            let v = parse_opt_usize(trimmed)?;
            if let Some(k) = v {
                if !(1..=7).contains(&k) {
                    return Err("draft_k must be in 1..=7".to_owned());
                }
            }
            spec.draft_k = v;
        }
        ParamField::KvQuant => {
            if is_auto {
                spec.kv_quant = None;
            } else {
                let lower = trimmed.to_ascii_lowercase();
                if !matches!(lower.as_str(), "q8" | "q4") {
                    return Err("kv_quant must be auto, q8, or q4".to_owned());
                }
                spec.kv_quant = Some(lower);
            }
        }
        ParamField::PleQuant => {
            if is_auto {
                spec.ple_quant = None;
            } else {
                let lower = trimmed.to_ascii_lowercase();
                if !matches!(lower.as_str(), "bf16" | "q8" | "w4") {
                    return Err("ple_quant must be auto, bf16, q8, or w4".to_owned());
                }
                spec.ple_quant = Some(lower);
            }
        }
        ParamField::VramCapGb => {
            if is_auto {
                spec.vram_cap_gb = None;
            } else {
                let v: f64 = trimmed.parse().map_err(|_| "Invalid float".to_owned())?;
                if !v.is_finite() || v < 0.0 {
                    return Err("vram_cap_gb must be finite and >= 0".to_owned());
                }
                spec.vram_cap_gb = Some(v);
            }
        }
        ParamField::L2CacheMb => {
            spec.l2_cache_mb = parse_opt_usize(trimmed)?;
        }
        ParamField::MaxBatchSize => {
            let v = parse_opt_usize(trimmed)?;
            if let Some(b) = v {
                if !(1..=8).contains(&b) {
                    return Err("max_batch_size must be in 1..=8".to_owned());
                }
            }
            spec.max_batch_size = v;
        }
        ParamField::MoeTopP => {
            if is_auto {
                spec.moe_top_p = None;
            } else {
                let v: f32 = trimmed.parse().map_err(|_| "Invalid float".to_owned())?;
                if !v.is_finite() || v <= 0.0 || v > 1.0 {
                    return Err("moe_top_p must be finite and in (0.0, 1.0]".to_owned());
                }
                spec.moe_top_p = Some(v);
            }
        }
        ParamField::MoeMinK => {
            let v = parse_opt_usize(trimmed)?;
            if v == Some(0) {
                return Err("moe_min_k must be >= 1".to_owned());
            }
            spec.moe_min_k = v;
        }
        ParamField::DefaultMaxTokens => {
            spec.default_max_tokens = parse_opt_usize(trimmed)?;
        }
        _ => {}
    }
    Ok(())
}

const fn bool_label(v: bool) -> &'static str {
    if v {
        "on"
    } else {
        "off"
    }
}

fn opt_display<T: std::fmt::Display>(v: Option<T>, default_label: &str) -> String {
    v.map_or_else(|| default_label.to_owned(), |x| x.to_string())
}

fn truncate_inline(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn parse_bool_str(raw: &str) -> Result<bool, String> {
    match raw.to_ascii_lowercase().as_str() {
        "true" | "on" | "1" | "yes" => Ok(true),
        "false" | "off" | "0" | "no" => Ok(false),
        _ => Err("Expected true|false (or on|off)".to_owned()),
    }
}

fn parse_opt_usize(raw: &str) -> Result<Option<usize>, String> {
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        Ok(None)
    } else {
        raw.parse::<usize>()
            .map(Some)
            .map_err(|_| "Invalid positive integer".to_owned())
    }
}

fn step_discrete_opt(cur: Option<usize>, steps: &[usize], dir: i32) -> Option<usize> {
    match cur {
        None => {
            if dir > 0 {
                steps.first().copied()
            } else {
                steps.last().copied()
            }
        }
        Some(val) => {
            let idx = steps
                .iter()
                .position(|&s| s >= val)
                .unwrap_or(steps.len() - 1);
            if dir > 0 {
                (idx + 1 < steps.len()).then(|| steps[idx + 1])
            } else if idx > 0 {
                Some(steps[idx - 1])
            } else {
                None
            }
        }
    }
}

fn cycle_opt_str(cur: Option<&str>, values: &[&str], dir: i32) -> Option<String> {
    let pos = cur.and_then(|c| values.iter().position(|&v| v == c));
    match (pos, dir > 0) {
        (None, true) => values.first().map(|s| (*s).to_owned()),
        (None, false) => values.last().map(|s| (*s).to_owned()),
        (Some(i), true) => values.get(i + 1).map(|s| (*s).to_owned()),
        (Some(0), false) => None,
        (Some(i), false) => Some(values[i - 1].to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_param_fields_filter_by_model_family_capabilities() {
        let flash = visible_param_fields(Some(ModelFamily::FlashNextMoe));
        assert!(flash.contains(&ParamField::PleQuant));
        assert!(!flash.contains(&ParamField::KvQuant));
        assert!(!flash.contains(&ParamField::MoeTopP));
        assert!(flash.contains(&ParamField::MaxBatchSize));

        let hybrid = visible_param_fields(Some(ModelFamily::HybridMoe));
        assert!(!hybrid.contains(&ParamField::PleQuant));
        assert!(hybrid.contains(&ParamField::KvQuant));
        assert!(hybrid.contains(&ParamField::MoeTopP));
        assert!(hybrid.contains(&ParamField::MoeMinK));

        let inkling = visible_param_fields(Some(ModelFamily::InklingLoopedMoe));
        assert!(!inkling.contains(&ParamField::L2CacheMb));
        assert!(!inkling.contains(&ParamField::MaxBatchSize));
        assert!(inkling.contains(&ParamField::MoeTopP));
    }
}
