//! HuggingFace `tokenizer.json` metadata probing and minimal schema normalization.

use serde_json::{json, Value};

/// Regex pre-tokenization pattern used by Qwen2 / Qwen3 / Qwen3.8 models.
pub const QWEN3_PRETOK_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Regex pre-tokenization pattern used by `o200k_base` / Inkling-2-Mini models.
pub const O200K_PRETOK_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer regex variant detected from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerMode {
    /// Qwen2 / Qwen3 / Qwen3.8 single-digit pre-tokenizer.
    Qwen3,
    /// OpenAI `o200k_base` / Inkling-2-Mini 1-to-3 digit & CamelCase pre-tokenizer.
    O200kBase,
}

/// Explicit chat template dialect detected from special tokens or sibling config files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExplicitTemplateDialect {
    /// Fall back to `PreTokenizerMode` / vocabulary-size / Jinja heuristics.
    Auto,
    /// Llama-3 / 3.1 / 3.2 / 3.3 (`<|start_header_id|>` / `<|eot_id|>`).
    Llama3,
    /// Mistral Instruct (`[INST]` / `[/INST]` / `</s>`).
    Mistral,
    /// Inkling native protocol (`<|message_model|>` / `<|content_model_end_sampling|>`).
    Inkling,
    /// OpenAI Harmony protocol (`<|start|>` / `<|channel|>` / `<|message|>` / `<|return|>`).
    Harmony,
    /// GLM-4 / GLM-4.7-Flash template (`[gMASK]<sop><|user|><|assistant|><|observation|>`).
    Glm4,
    /// DeepSeek-V3 / R1 template (`<｜begin▁of▁sentence｜><｜User｜><｜Assistant｜>`).
    DeepSeekV3,
}

fn json_has_o200k_regex(node: &Value) -> bool {
    match node {
        Value::Object(map) => {
            if let Some(Value::String(pat)) = map.get("Regex") {
                if pat.contains("\\p{Lu}") || pat.contains("\\p{N}{1,3}") {
                    return true;
                }
            }
            map.values().any(json_has_o200k_regex)
        }
        Value::Array(arr) => arr.iter().any(json_has_o200k_regex),
        _ => false,
    }
}

pub(crate) fn detect_pretokenizer_mode(val: &Value, vocab_size: usize) -> PreTokenizerMode {
    if let Some(pre) = val.get("pre_tokenizer").filter(|v| !v.is_null()) {
        if json_has_o200k_regex(pre) {
            PreTokenizerMode::O200kBase
        } else {
            PreTokenizerMode::Qwen3
        }
    } else if (199_000..210_000).contains(&vocab_size) {
        PreTokenizerMode::O200kBase
    } else {
        PreTokenizerMode::Qwen3
    }
}

pub(crate) fn compute_max_vocab_len(val: &Value) -> usize {
    let mut max_id: i64 = -1;
    if let Some(vocab) = val
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    {
        for v in vocab.values() {
            if let Some(id) = v.as_i64() {
                max_id = max_id.max(id);
            }
        }
    }
    if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let Some(id) = item.get("id").and_then(Value::as_i64) {
                max_id = max_id.max(id);
            }
        }
    }
    if max_id < 0 {
        0
    } else {
        (max_id as usize) + 1
    }
}

pub(crate) fn detect_qwen4_special_think(val: &Value) -> bool {
    val.get("added_tokens")
        .and_then(Value::as_array)
        .is_some_and(|added| {
            added.iter().any(|item| {
                item.get("content").and_then(Value::as_str) == Some("<think>")
                    && item.get("special").and_then(Value::as_bool) == Some(true)
            })
        })
}

pub(crate) fn detect_explicit_dialect(val: &Value) -> ExplicitTemplateDialect {
    let mut has_llama3_header = false;
    let mut has_llama3_eot = false;
    let mut has_mistral_inst = false;
    let mut has_mistral_end_inst = false;
    let mut has_inkling = false;
    let mut has_harmony_channel = false;
    let mut has_harmony_message = false;
    let mut has_harmony_return = false;
    let mut has_glm_user = false;
    let mut has_glm_assistant = false;
    let mut has_glm_marker = false;
    let mut has_ds_user = false;
    let mut has_ds_assistant = false;

    if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            match item.get("content").and_then(Value::as_str) {
                Some("<|start_header_id|>") => has_llama3_header = true,
                Some("<|eot_id|>") => has_llama3_eot = true,
                Some("[INST]") => has_mistral_inst = true,
                Some("[/INST]") => has_mistral_end_inst = true,
                Some("<|message_model|>" | "<|content_model_end_sampling|>") => {
                    has_inkling = true;
                }
                Some("<|channel|>") => has_harmony_channel = true,
                Some("<|message|>") => has_harmony_message = true,
                Some("<|return|>") => has_harmony_return = true,
                Some("<|user|>") => has_glm_user = true,
                Some("<|assistant|>") => has_glm_assistant = true,
                Some("[gMASK]" | "<|observation|>" | "<sop>") => has_glm_marker = true,
                Some("<｜User｜>") => has_ds_user = true,
                Some("<｜Assistant｜>") => has_ds_assistant = true,
                _ => {}
            }
        }
    }
    if !(has_mistral_inst && has_mistral_end_inst) {
        if let Some(vocab) = val
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(Value::as_object)
        {
            has_mistral_inst |= vocab.contains_key("[INST]");
            has_mistral_end_inst |= vocab.contains_key("[/INST]");
            has_glm_user |= vocab.contains_key("<|user|>");
            has_glm_assistant |= vocab.contains_key("<|assistant|>");
            has_glm_marker |=
                vocab.contains_key("[gMASK]") || vocab.contains_key("<|observation|>");
            has_ds_user |= vocab.contains_key("<｜User｜>");
            has_ds_assistant |= vocab.contains_key("<｜Assistant｜>");
        }
    }

    if has_llama3_header && has_llama3_eot {
        ExplicitTemplateDialect::Llama3
    } else if has_mistral_inst && has_mistral_end_inst {
        ExplicitTemplateDialect::Mistral
    } else if has_inkling {
        ExplicitTemplateDialect::Inkling
    } else if has_harmony_channel && has_harmony_message && has_harmony_return {
        ExplicitTemplateDialect::Harmony
    } else if has_glm_user && has_glm_assistant && has_glm_marker {
        ExplicitTemplateDialect::Glm4
    } else if has_ds_user && has_ds_assistant {
        ExplicitTemplateDialect::DeepSeekV3
    } else {
        ExplicitTemplateDialect::Auto
    }
}

pub(crate) fn detect_eos_id(val: &Value) -> i32 {
    let mut primary_eos_id = -1;
    let mut fallback_eos_id = -1;
    if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            let Some(id) = item.get("id").and_then(Value::as_i64) else {
                continue;
            };
            let Some(content) = item.get("content").and_then(Value::as_str) else {
                continue;
            };
            let id = id as i32;
            match content {
                "<|im_end|>"
                | "<|content_model_end_sampling|>"
                | "<|eot_id|>"
                | "<|return|>"
                | "<｜end▁of▁sentence｜>" => {
                    primary_eos_id = id;
                }
                "<|end_of_text|>" | "</s>" | "<|endoftext|>" if fallback_eos_id < 0 => {
                    fallback_eos_id = id;
                }
                _ => {}
            }
        }
    }
    if primary_eos_id >= 0 {
        return primary_eos_id;
    }
    if fallback_eos_id >= 0 {
        return fallback_eos_id;
    }
    val.get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .and_then(|vocab| vocab.get("</s>"))
        .and_then(Value::as_i64)
        .map_or(-1, |id| id as i32)
}

pub(crate) fn detect_eos_ids(
    val: &Value,
    primary_eos_id: i32,
    dialect: ExplicitTemplateDialect,
) -> Vec<i32> {
    let mut ids = Vec::new();
    if primary_eos_id >= 0 {
        ids.push(primary_eos_id);
    }
    let extra_tags: &[&str] = match dialect {
        ExplicitTemplateDialect::Glm4 => &["<|endoftext|>", "<|user|>", "<|observation|>"],
        ExplicitTemplateDialect::Llama3 => &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
        ExplicitTemplateDialect::DeepSeekV3 => &["<｜end▁of▁sentence｜>"],
        _ => &[],
    };
    if !extra_tags.is_empty() {
        if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
            for item in added {
                let Some(content) = item.get("content").and_then(Value::as_str) else {
                    continue;
                };
                if extra_tags.contains(&content) {
                    if let Some(id) = item.get("id").and_then(Value::as_i64) {
                        let id = id as i32;
                        if id >= 0 && !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
    }
    ids
}

pub(crate) fn normalize_minimal_tokenizer_json(
    val: &mut Value,
    mode: PreTokenizerMode,
    strip_unused_think_tokens: bool,
) {
    let Some(root) = val.as_object_mut() else {
        return;
    };
    // Always clear baked-in calibration truncation/padding (e.g. AutoRound `max_length: 2048`):
    // sequence length enforcement belongs strictly to the engine's `max_ctx` check.
    root.insert("truncation".into(), Value::Null);
    root.insert("padding".into(), Value::Null);
    let has_pre = root.get("pre_tokenizer").is_some_and(|v| !v.is_null());
    if !has_pre {
        let regex = match mode {
            PreTokenizerMode::Qwen3 => QWEN3_PRETOK_REGEX,
            PreTokenizerMode::O200kBase => O200K_PRETOK_REGEX,
        };
        root.insert(
            "pre_tokenizer".into(),
            json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": regex },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            }),
        );
    } else if let Some(pre) = root.get_mut("pre_tokenizer") {
        ensure_byte_level_after_split(pre);
    }

    // Qwen4 and Inkling-2-Mini mark structural markup tags as `"special": true`, which
    // causes `decode(..., skip_special_tokens=true)` to strip them before the streaming
    // thinking/tool-call parsers see them. EOS tokens (`<|im_end|>`, `<|endoftext|>`,
    // `<|content_model_end_sampling|>`) intentionally remain `"special": true`.
    const STRUCTURAL_TAGS: &[&str] = &[
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|message_model|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_tool_error|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|end_message|>",
        "<|start|>",
        "<|end|>",
        "<|channel|>",
        "<|message|>",
        "<|constrain|>",
        "<|call|>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁calls▁end｜>",
        "<｜tool▁call▁begin｜>",
        "<｜tool▁call▁end｜>",
        "<｜tool▁sep｜>",
    ];

    let mut added_to_vocab: Vec<(String, i64)> = Vec::new();
    if let Some(added) = root.get_mut("added_tokens").and_then(Value::as_array_mut) {
        if strip_unused_think_tokens {
            // Non-thinking Instruct checkpoints (e.g. Qwen3-Coder-30B-A3B-Instruct) often inherit
            // untrained `<think>`/`</think>` placeholder IDs from the base tokenizer; drop them
            // from `added_tokens` so literal `<think>` text encodes with trained BPE subwords.
            added.retain(|item| {
                !matches!(
                    item.get("content").and_then(Value::as_str),
                    Some("<think>" | "</think>")
                )
            });
        }
        for item in added.iter_mut() {
            if let Some(obj) = item.as_object_mut() {
                obj.entry("single_word").or_insert(Value::Bool(false));
                obj.entry("lstrip").or_insert(Value::Bool(false));
                obj.entry("rstrip").or_insert(Value::Bool(false));
                obj.entry("normalized").or_insert(Value::Bool(false));
                let is_structural = obj
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| STRUCTURAL_TAGS.contains(&c));
                if is_structural {
                    obj.insert("special".into(), Value::Bool(false));
                } else {
                    obj.entry("special").or_insert(Value::Bool(false));
                }
                if let (Some(content), Some(id)) = (
                    obj.get("content").and_then(Value::as_str),
                    obj.get("id").and_then(Value::as_i64),
                ) {
                    if !content.is_empty() && id >= 0 {
                        added_to_vocab.push((content.to_owned(), id));
                    }
                }
            }
        }
    }
    if !added_to_vocab.is_empty() {
        if let Some(vocab) = root
            .get_mut("model")
            .and_then(|m| m.get_mut("vocab"))
            .and_then(Value::as_object_mut)
        {
            for (content, id) in added_to_vocab {
                vocab.entry(content).or_insert_with(|| Value::from(id));
            }
        }
    }

    let has_decoder = root.get("decoder").is_some_and(|v| !v.is_null());
    if !has_decoder {
        root.insert(
            "decoder".into(),
            json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            }),
        );
    }
}

fn ensure_byte_level_after_split(pre: &mut Value) {
    let Some(obj) = pre.as_object_mut() else {
        return;
    };
    if obj.get("type").and_then(Value::as_str) == Some("Sequence") {
        if let Some(arr) = obj.get_mut("pretokenizers").and_then(Value::as_array_mut) {
            for item in arr.iter_mut() {
                if let Some(item_obj) = item.as_object_mut() {
                    if item_obj.get("type").and_then(Value::as_str) == Some("Split") {
                        item_obj
                            .entry("behavior")
                            .or_insert_with(|| Value::String("Isolated".into()));
                        item_obj.entry("invert").or_insert(Value::Bool(false));
                    }
                }
            }
            let has_byte_level_or_metaspace = arr.iter().any(|p| {
                matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("ByteLevel" | "Metaspace")
                )
            });
            if !has_byte_level_or_metaspace {
                arr.push(json!({
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }));
            }
        }
    }
}
