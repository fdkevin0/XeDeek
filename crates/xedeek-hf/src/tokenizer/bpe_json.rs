//! HuggingFace `tokenizer.json` metadata probing and minimal schema normalization.

use std::collections::HashMap;

use serde::Deserialize;
use serde_json::{json, Value};

/// Declarative formatting specification for a [`ChatTemplateStyle`] dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTemplateSpec {
    /// Leading BOS/header prefix emitted once before all turns.
    pub(crate) bos: &'static str,
    /// Opening delimiter before a role name (`"<|im_start|>"`, `"<|start_header_id|>"`).
    pub(crate) role_open: &'static str,
    /// Closing delimiter after a role name (`"\n"`, `"<|end_header_id|>\n\n"`).
    pub(crate) role_close: &'static str,
    /// Closing delimiter emitted at the end of a turn (`"<|im_end|>"`, `"<|eot_id|>"`).
    pub(crate) turn_end: &'static str,
    /// Trailing separator emitted after `turn_end` and after any cache breakpoint (`"\n"` for ChatML).
    pub(crate) turn_sep: &'static str,
    /// Generation prompt opener emitted before `generation_prefix(enable_thinking)`.
    pub(crate) gen_open: &'static str,
    /// Whether `enable_thinking = true` pre-opens `<think>` in the generation prompt.
    pub opens_think_prefix_when_enabled: bool,
    /// Whether tool calls use `<tool_call><function=...>...</function></tool_call>` XML syntax.
    pub uses_xml_tool_calls: bool,
    /// Whether tool results use a native `<|im_start|>tool` turn instead of `<tool_response>`.
    pub uses_native_tool_role: bool,
    /// Assistant generation prompt suffix emitted after `<|im_start|>assistant\n` when thinking is enabled.
    pub gen_prefix_thinking: &'static str,
    /// Assistant generation prompt suffix emitted after `<|im_start|>assistant\n` when thinking is disabled.
    pub gen_prefix_no_thinking: &'static str,
    /// Opening reasoning wrapper used when formatting historical assistant turns.
    pub history_think_open: &'static str,
    /// Closing reasoning wrapper used when formatting historical assistant turns.
    pub history_think_close: &'static str,
    /// Whether historical assistant turns always emit the `<think>...</think>` wrapper even when reasoning is empty.
    pub always_wrap_assistant_think: bool,
    /// Whether historical assistant reasoning is retained only after the last non-tool user query.
    pub reasoning_only_after_last_user_query: bool,
}

impl ChatTemplateSpec {
    /// Returns the assistant generation prompt suffix for `enable_thinking`.
    #[must_use]
    pub const fn generation_prefix(&self, enable_thinking: bool) -> &'static str {
        if enable_thinking {
            self.gen_prefix_thinking
        } else {
            self.gen_prefix_no_thinking
        }
    }

    /// Returns the assistant prefix emitted before cached spliced assistant tokens.
    #[must_use]
    pub const fn splice_prefix(
        &self,
        had_open_think_prefix: bool,
        enable_thinking: bool,
        has_reasoning: bool,
    ) -> &'static str {
        if had_open_think_prefix {
            self.gen_prefix_thinking
        } else if self.always_wrap_assistant_think || (!enable_thinking && !has_reasoning) {
            self.gen_prefix_no_thinking
        } else {
            ""
        }
    }
}

const BASE_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    bos: "",
    role_open: "",
    role_close: "",
    turn_end: "",
    turn_sep: "",
    gen_open: "",
    opens_think_prefix_when_enabled: false,
    uses_xml_tool_calls: false,
    uses_native_tool_role: false,
    gen_prefix_thinking: "",
    gen_prefix_no_thinking: "",
    history_think_open: "",
    history_think_close: "",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: false,
};

const CHATML_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    role_open: "<|im_start|>",
    role_close: "\n",
    turn_end: "<|im_end|>",
    turn_sep: "\n",
    gen_open: "<|im_start|>assistant\n",
    ..BASE_SPEC
};
const QWEN3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    gen_prefix_no_thinking: "<think>\n\n</think>\n\n",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    reasoning_only_after_last_user_query: true,
    ..CHATML_SPEC
};
const QWEN3_INSTRUCT_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    ..CHATML_SPEC
};
const INKLING_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    uses_native_tool_role: true,
    history_think_open: "<|content_thinking|>",
    history_think_close: "<|end_message|>",
    ..BASE_SPEC
};
const QWEN38_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: true,
    uses_xml_tool_calls: true,
    gen_prefix_thinking: "<think>\n",
    gen_prefix_no_thinking: "<think>\n\n</think>\n\n",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    always_wrap_assistant_think: true,
    ..CHATML_SPEC
};
const QWEN4_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: true,
    uses_xml_tool_calls: true,
    uses_native_tool_role: true,
    gen_prefix_thinking: "<think>",
    gen_prefix_no_thinking: "<think></think>",
    history_think_open: "<think>",
    history_think_close: "</think>",
    always_wrap_assistant_think: true,
    ..CHATML_SPEC
};
const LLAMA3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    bos: "<|begin_of_text|>",
    role_open: "<|start_header_id|>",
    role_close: "<|end_header_id|>\n\n",
    turn_end: "<|eot_id|>",
    gen_open: "<|start_header_id|>assistant<|end_header_id|>\n\n",
    ..BASE_SPEC
};
const HARMONY_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    uses_native_tool_role: true,
    history_think_open: "<|channel|>analysis<|message|>",
    history_think_close: "<|end|>",
    reasoning_only_after_last_user_query: true,
    ..BASE_SPEC
};
const GLM4_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    bos: "[gMASK]<sop>",
    gen_open: "<|assistant|>",
    opens_think_prefix_when_enabled: true,
    uses_native_tool_role: true,
    gen_prefix_thinking: "<think>",
    gen_prefix_no_thinking: "</think>",
    history_think_open: "<think>",
    history_think_close: "</think>",
    reasoning_only_after_last_user_query: true,
    ..BASE_SPEC
};
const DEEPSEEK_V3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    bos: "<｜begin▁of▁sentence｜>",
    gen_open: "<｜Assistant｜>",
    opens_think_prefix_when_enabled: true,
    gen_prefix_thinking: "<think>\n",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>",
    reasoning_only_after_last_user_query: true,
    ..BASE_SPEC
};
const MISTRAL5_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    bos: "<s>",
    uses_native_tool_role: true,
    history_think_open: "[THINK]",
    history_think_close: "[/THINK]",
    ..BASE_SPEC
};

/// Chat prompt formatting dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateStyle {
    /// Qwen3 hybrid-thinking ChatML (`<think>\n\n</think>\n\n` when thinking is disabled).
    Qwen3,
    /// Qwen3 non-thinking Instruct ChatML (e.g. `Qwen3-30B-A3B-Instruct-2507`; omits empty `<think>` tags).
    Qwen3Instruct,
    /// Inkling-2-Mini native protocol (`<|message_*|>` / `<|content_*|>` / `<|end_message|>` / `<|content_model_end_sampling|>`).
    Inkling,
    /// Qwen3.8 ChatML (`>= 240k` vocab; preserves `<think>` wrapper on assistant turns).
    Qwen38,
    /// Qwen4 ChatML (`>= 240k` vocab with special `<think>`/`<tool_call>`; uses `<think></think>` when off).
    Qwen4,
    /// Llama-3 / 3.1 / 3.2 / 3.3 header template (`<|begin_of_text|><|start_header_id|>...<|eot_id|>`).
    Llama3,
    /// Mistral Instruct template (`<s>[INST] ... [/INST]...</s>`).
    Mistral,
    /// OpenAI Harmony protocol (`gpt-oss`: `<|start|>` / `<|channel|>` / `<|message|>` / `<|end|>` / `<|call|>` / `<|return|>`).
    Harmony,
    /// GLM-4 / GLM-4.7-Flash template (`[gMASK]<sop><|system|><|user|><|assistant|><|observation|>`).
    Glm4,
    /// DeepSeek-V3 / R1 template (`<｜begin▁of▁sentence｜><｜User｜><｜Assistant｜>`).
    DeepSeekV3,
    /// Mistral 5 (`NemoChonk`) Tekken template (`<s>[SYSTEM_PROMPT]...[MODEL_SETTINGS]...[INST]...[/INST][THINK]...[/THINK]...</s>`).
    Mistral5,
}

impl ChatTemplateStyle {
    /// Returns the declarative [`ChatTemplateSpec`] for this dialect.
    #[must_use]
    pub const fn spec(self) -> &'static ChatTemplateSpec {
        match self {
            Self::Qwen3 => &QWEN3_SPEC,
            Self::Qwen3Instruct => &QWEN3_INSTRUCT_SPEC,
            Self::Inkling => &INKLING_SPEC,
            Self::Qwen38 => &QWEN38_SPEC,
            Self::Qwen4 => &QWEN4_SPEC,
            Self::Llama3 => &LLAMA3_SPEC,
            Self::Mistral => &BASE_SPEC,
            Self::Harmony => &HARMONY_SPEC,
            Self::Glm4 => &GLM4_SPEC,
            Self::DeepSeekV3 => &DEEPSEEK_V3_SPEC,
            Self::Mistral5 => &MISTRAL5_SPEC,
        }
    }

    /// Returns true when `enable_thinking = true` pre-opens `<think>` in the generation prompt.
    #[must_use]
    pub const fn opens_think_prefix_when_enabled(self) -> bool {
        self.spec().opens_think_prefix_when_enabled
    }

    /// Returns true when tool calls use `<tool_call><function=...>...</function></tool_call>` XML syntax.
    #[must_use]
    pub const fn uses_xml_tool_calls(self) -> bool {
        self.spec().uses_xml_tool_calls
    }

    /// Returns true when tool results use a native `<|im_start|>tool` turn instead of `<tool_response>`.
    #[must_use]
    pub const fn uses_native_tool_role(self) -> bool {
        self.spec().uses_native_tool_role
    }
}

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

#[derive(Deserialize, Default)]
struct AddedTokenMeta<'a> {
    #[serde(default)]
    id: Option<i64>,
    #[serde(default)]
    content: &'a str,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize, Default)]
struct ModelVocabMeta<'a> {
    #[serde(default, borrow)]
    vocab: HashMap<&'a str, i64>,
}

#[derive(Deserialize, Default)]
pub(crate) struct TokenizerMeta<'a> {
    #[serde(default, borrow)]
    added_tokens: Vec<AddedTokenMeta<'a>>,
    #[serde(default, borrow)]
    model: ModelVocabMeta<'a>,
}

impl<'a> TokenizerMeta<'a> {
    pub(crate) fn from_value(val: &'a Value) -> Self {
        Self::deserialize(val).unwrap_or_default()
    }

    pub(crate) fn max_vocab_len(&self) -> usize {
        let vocab_max = self.model.vocab.values().copied().max().unwrap_or(-1);
        let added_max = self
            .added_tokens
            .iter()
            .filter_map(|t| t.id)
            .max()
            .unwrap_or(-1);
        let max_id = vocab_max.max(added_max);
        if max_id < 0 {
            0
        } else {
            (max_id as usize) + 1
        }
    }

    pub(crate) fn has_qwen4_special_think(&self) -> bool {
        self.added_tokens
            .iter()
            .any(|t| t.content == "<think>" && t.special)
    }

    pub(crate) fn explicit_dialect(&self) -> Option<ChatTemplateStyle> {
        let in_added = |tok: &str| self.added_tokens.iter().any(|t| t.content == tok);
        let has = |tok: &str| in_added(tok) || self.model.vocab.contains_key(tok);
        match_dialect_markers(in_added, has, true)
    }

    pub(crate) fn eos_id(&self) -> i32 {
        let mut primary_eos_id = -1;
        let mut fallback_eos_id = -1;
        for item in &self.added_tokens {
            let Some(id) = item.id else { continue };
            let id = id as i32;
            match item.content {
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
        if primary_eos_id >= 0 {
            return primary_eos_id;
        }
        if fallback_eos_id >= 0 {
            return fallback_eos_id;
        }
        self.model
            .vocab
            .get("</s>")
            .copied()
            .map_or(-1, |id| id as i32)
    }

    pub(crate) fn eos_ids(
        &self,
        primary_eos_id: i32,
        dialect: Option<ChatTemplateStyle>,
    ) -> Vec<i32> {
        let mut ids = Vec::new();
        if primary_eos_id >= 0 {
            ids.push(primary_eos_id);
        }
        let extra_tags: &[&str] = match dialect {
            Some(ChatTemplateStyle::Glm4) => &["<|endoftext|>", "<|user|>", "<|observation|>"],
            Some(ChatTemplateStyle::Llama3) => &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
            Some(ChatTemplateStyle::DeepSeekV3) => &["<｜end▁of▁sentence｜>"],
            _ => &[],
        };
        if !extra_tags.is_empty() {
            for item in &self.added_tokens {
                if extra_tags.contains(&item.content) {
                    if let Some(id) = item.id {
                        let id = id as i32;
                        if id >= 0 && !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
        ids
    }
}

/// Single unified dialect matcher shared by `tokenizer.json` token probing and Jinja templates.
pub(crate) fn match_dialect_markers(
    has_added: impl Fn(&str) -> bool,
    has_any: impl Fn(&str) -> bool,
    strict_tokens: bool,
) -> Option<ChatTemplateStyle> {
    if has_added("<|start_header_id|>") && (!strict_tokens || has_added("<|eot_id|>")) {
        Some(ChatTemplateStyle::Llama3)
    } else if has_any("[INST]") && (!strict_tokens || has_any("[/INST]")) {
        if has_any("[MODEL_SETTINGS]") && has_any("[THINK]") {
            Some(ChatTemplateStyle::Mistral5)
        } else {
            Some(ChatTemplateStyle::Mistral)
        }
    } else if has_added("<|message_model|>") || has_added("<|content_model_end_sampling|>") {
        Some(ChatTemplateStyle::Inkling)
    } else if has_added("<|channel|>")
        && has_added("<|message|>")
        && (!strict_tokens || has_added("<|return|>"))
    {
        Some(ChatTemplateStyle::Harmony)
    } else if has_any("<|user|>")
        && (!strict_tokens || has_any("<|assistant|>"))
        && (has_any("[gMASK]") || has_any("<|observation|>") || has_added("<sop>"))
    {
        Some(ChatTemplateStyle::Glm4)
    } else if has_any("<｜User｜>") && has_any("<｜Assistant｜>") {
        Some(ChatTemplateStyle::DeepSeekV3)
    } else {
        None
    }
}

fn byte_level_json() -> Value {
    json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false})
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
    if root.get("pre_tokenizer").is_none_or(Value::is_null) {
        let regex = match mode {
            PreTokenizerMode::Qwen3 => QWEN3_PRETOK_REGEX,
            PreTokenizerMode::O200kBase => O200K_PRETOK_REGEX,
        };
        root.insert(
            "pre_tokenizer".into(),
            json!({
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
                    byte_level_json()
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
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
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

    if root.get("decoder").is_none_or(Value::is_null) {
        root.insert("decoder".into(), byte_level_json());
    }
}

fn ensure_byte_level_after_split(pre: &mut Value) {
    let Some(obj) = pre.as_object_mut() else {
        return;
    };
    if obj.get("type").and_then(Value::as_str) != Some("Sequence") {
        return;
    }
    let Some(arr) = obj.get_mut("pretokenizers").and_then(Value::as_array_mut) else {
        return;
    };
    for item_obj in arr.iter_mut().filter_map(Value::as_object_mut) {
        if item_obj.get("type").and_then(Value::as_str) == Some("Split") {
            item_obj
                .entry("behavior")
                .or_insert_with(|| Value::String("Isolated".into()));
            item_obj.entry("invert").or_insert(Value::Bool(false));
        }
    }
    if !arr.iter().any(|p| {
        matches!(
            p.get("type").and_then(Value::as_str),
            Some("ByteLevel" | "Metaspace")
        )
    }) {
        arr.push(byte_level_json());
    }
}
