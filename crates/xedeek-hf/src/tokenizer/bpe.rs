//! HuggingFace `tokenizers`-backed BPE tokenizer and UTF-8-safe incremental detokenizer.

use std::path::Path;

use serde_json::Value;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::tokenizer::bpe_json::{
    compute_max_vocab_len, detect_eos_id, detect_eos_ids, detect_explicit_dialect,
    detect_pretokenizer_mode, detect_qwen4_special_think, normalize_minimal_tokenizer_json,
    ExplicitTemplateDialect, PreTokenizerMode,
};

/// Declarative formatting specification for a [`ChatTemplateStyle`] dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTemplateSpec {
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

const QWEN3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: false,
    uses_xml_tool_calls: false,
    uses_native_tool_role: false,
    gen_prefix_thinking: "",
    gen_prefix_no_thinking: "<think>\n\n</think>\n\n",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: true,
};

const QWEN3_INSTRUCT_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: false,
    uses_xml_tool_calls: false,
    uses_native_tool_role: false,
    gen_prefix_thinking: "",
    gen_prefix_no_thinking: "",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: false,
};

const INKLING_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: false,
    uses_xml_tool_calls: false,
    uses_native_tool_role: true,
    gen_prefix_thinking: "",
    gen_prefix_no_thinking: "",
    history_think_open: "<|content_thinking|>",
    history_think_close: "<|end_message|>",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: false,
};

const QWEN38_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: true,
    uses_xml_tool_calls: true,
    uses_native_tool_role: false,
    gen_prefix_thinking: "<think>\n",
    gen_prefix_no_thinking: "<think>\n\n</think>\n\n",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>\n\n",
    always_wrap_assistant_think: true,
    reasoning_only_after_last_user_query: false,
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
    reasoning_only_after_last_user_query: false,
};

const LLAMA3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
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

const MISTRAL_SPEC: ChatTemplateSpec = ChatTemplateSpec {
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

const HARMONY_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: false,
    uses_xml_tool_calls: false,
    uses_native_tool_role: true,
    gen_prefix_thinking: "",
    gen_prefix_no_thinking: "",
    history_think_open: "<|channel|>analysis<|message|>",
    history_think_close: "<|end|>",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: true,
};

const GLM4_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: true,
    uses_xml_tool_calls: false,
    uses_native_tool_role: true,
    gen_prefix_thinking: "<think>",
    gen_prefix_no_thinking: "</think>",
    history_think_open: "<think>",
    history_think_close: "</think>",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: true,
};

const DEEPSEEK_V3_SPEC: ChatTemplateSpec = ChatTemplateSpec {
    opens_think_prefix_when_enabled: true,
    uses_xml_tool_calls: false,
    uses_native_tool_role: false,
    gen_prefix_thinking: "<think>\n",
    gen_prefix_no_thinking: "",
    history_think_open: "<think>\n",
    history_think_close: "\n</think>",
    always_wrap_assistant_think: false,
    reasoning_only_after_last_user_query: true,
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
            Self::Mistral => &MISTRAL_SPEC,
            Self::Harmony => &HARMONY_SPEC,
            Self::Glm4 => &GLM4_SPEC,
            Self::DeepSeekV3 => &DEEPSEEK_V3_SPEC,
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

/// Errors returned when loading, encoding, or decoding with [`BpeTokenizer`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// Failed to read a `tokenizer.json` file from disk.
    #[error("failed to read tokenizer file {path}: {source}")]
    Io {
        /// File path that failed to open/read.
        path: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Invalid JSON syntax or structure in `tokenizer.json`.
    #[error("invalid tokenizer JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// HuggingFace `tokenizers` backend error.
    #[error("tokenizer backend error: {0}")]
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// Byte-level BPE tokenizer backed by HuggingFace [`tokenizers::Tokenizer`].
#[derive(Clone)]
pub struct BpeTokenizer {
    inner: Tokenizer,
    eos_id: i32,
    eos_ids: Vec<i32>,
    vocab_size: usize,
    pretok_mode: PreTokenizerMode,
    explicit_dialect: ExplicitTemplateDialect,
    is_qwen4_tokenizer: bool,
    has_thinking_template: bool,
}

impl std::fmt::Debug for BpeTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BpeTokenizer")
            .field("eos_id", &self.eos_id)
            .field("vocab_size", &self.vocab_size)
            .field("pretok_mode", &self.pretok_mode)
            .field("chat_template_style", &self.chat_template_style())
            .finish_non_exhaustive()
    }
}

impl BpeTokenizer {
    /// Loads a [`BpeTokenizer`] from a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let p = path.as_ref();
        let bytes = std::fs::read(p).map_err(|source| TokenizerError::Io {
            path: p.display().to_string(),
            source,
        })?;
        let val: Value = serde_json::from_slice(&bytes)?;
        let (has_thinking, template_emits_think, dir_dialect) = p
            .parent()
            .map_or((true, true, ExplicitTemplateDialect::Auto), |dir| {
                detect_dir_template_hints(dir)
            });
        let strip_unused_think = !has_thinking && !template_emits_think;
        let mut tok = Self::from_json_value_inner(val, strip_unused_think)?;
        tok.has_thinking_template = has_thinking;
        if tok.explicit_dialect == ExplicitTemplateDialect::Auto {
            tok.explicit_dialect = dir_dialect;
        }
        if let Some(dir) = p.parent() {
            for id in detect_dir_eos_ids(dir) {
                if id >= 0 && !tok.eos_ids.contains(&id) {
                    tok.eos_ids.push(id);
                }
            }
            if tok.eos_id < 0 {
                if let Some(&first) = tok.eos_ids.first() {
                    tok.eos_id = first;
                }
            }
        }
        Ok(tok)
    }

    /// Loads a [`BpeTokenizer`] from a JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self, TokenizerError> {
        let val: Value = serde_json::from_str(json_str)?;
        Self::from_json_value(val)
    }

    /// Loads a [`BpeTokenizer`] from a parsed [`serde_json::Value`].
    pub fn from_json_value(val: Value) -> Result<Self, TokenizerError> {
        Self::from_json_value_inner(val, false)
    }

    fn from_json_value_inner(
        mut val: Value,
        strip_unused_think: bool,
    ) -> Result<Self, TokenizerError> {
        let vocab_size = compute_max_vocab_len(&val).max(1);
        let pretok_mode = detect_pretokenizer_mode(&val, vocab_size);
        let explicit_dialect = detect_explicit_dialect(&val);
        let eos_id = detect_eos_id(&val);
        let eos_ids = detect_eos_ids(&val, eos_id, explicit_dialect);
        let is_qwen4_tokenizer = detect_qwen4_special_think(&val);

        normalize_minimal_tokenizer_json(&mut val, pretok_mode, strip_unused_think);
        let serialized = serde_json::to_vec(&val)?;
        let inner = Tokenizer::from_bytes(&serialized).map_err(TokenizerError::Backend)?;
        let vocab_size = vocab_size.max(inner.get_vocab_size(true));

        Ok(Self {
            inner,
            eos_id,
            eos_ids,
            vocab_size,
            pretok_mode,
            explicit_dialect,
            is_qwen4_tokenizer,
            has_thinking_template: true,
        })
    }

    /// Encodes `text` into token IDs (matching added/special tokens atomically).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let enc = self
            .inner
            .encode(text, false)
            .map_err(TokenizerError::Backend)?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Decodes token IDs into UTF-8 text, ignoring negative or out-of-range IDs.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let u32_ids: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| id >= 0 && (id as usize) < self.vocab_size)
            .map(|id| id as u32)
            .collect();
        if u32_ids.is_empty() {
            return Ok(String::new());
        }
        self.inner
            .decode(&u32_ids, skip_special_tokens)
            .map_err(TokenizerError::Backend)
    }

    /// Infers the [`ChatTemplateStyle`] from special tokens, pre-tokenizer mode, vocabulary size, and sibling metadata.
    #[must_use]
    pub const fn chat_template_style(&self) -> ChatTemplateStyle {
        match self.explicit_dialect {
            ExplicitTemplateDialect::Llama3 => ChatTemplateStyle::Llama3,
            ExplicitTemplateDialect::Mistral => ChatTemplateStyle::Mistral,
            ExplicitTemplateDialect::Inkling => ChatTemplateStyle::Inkling,
            ExplicitTemplateDialect::Harmony => ChatTemplateStyle::Harmony,
            ExplicitTemplateDialect::Glm4 => ChatTemplateStyle::Glm4,
            ExplicitTemplateDialect::DeepSeekV3 => ChatTemplateStyle::DeepSeekV3,
            ExplicitTemplateDialect::Auto => match self.pretok_mode {
                PreTokenizerMode::O200kBase => ChatTemplateStyle::Inkling,
                PreTokenizerMode::Qwen3
                    if self.vocab_size >= 240_000 && self.is_qwen4_tokenizer =>
                {
                    ChatTemplateStyle::Qwen4
                }
                PreTokenizerMode::Qwen3 if self.vocab_size >= 240_000 => ChatTemplateStyle::Qwen38,
                PreTokenizerMode::Qwen3 if !self.has_thinking_template => {
                    ChatTemplateStyle::Qwen3Instruct
                }
                PreTokenizerMode::Qwen3 => ChatTemplateStyle::Qwen3,
            },
        }
    }

    /// Returns the primary EOS token ID (`-1` if none was found in `added_tokens`).
    #[must_use]
    pub const fn eos_token_id(&self) -> i32 {
        self.eos_id
    }

    /// Returns all EOS / turn-stop token IDs recognized by this checkpoint (primary first).
    #[must_use]
    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_ids
    }

    /// Returns the effective vocabulary size (`max_id + 1`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Extracts per-token raw byte pieces (`vocab_pieces[token_id]`) for grammar-constrained
    /// sampling (`response_format: {"type": "json_object"}`).
    ///
    /// Special tokens are left empty (`Vec::new()`) so grammar masks reject them mid-object.
    #[must_use]
    pub fn vocab_pieces(&self) -> Vec<Vec<u8>> {
        if self.vocab_size == 0 {
            return Vec::new();
        }
        let char_to_byte = crate::vocab::build_bpe_char_to_byte();
        let mut pieces = vec![Vec::new(); self.vocab_size];
        for (tok_str, id) in self.inner.get_vocab(false) {
            let idx = id as usize;
            if idx >= pieces.len() {
                continue;
            }
            let mut decoded = Vec::with_capacity(tok_str.len());
            let mut all_mapped = true;
            for ch in tok_str.chars() {
                if let Some(&b) = char_to_byte.get(&ch) {
                    decoded.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            pieces[idx] = if all_mapped {
                decoded
            } else {
                tok_str.into_bytes()
            };
        }
        for (id, added) in self.inner.get_added_tokens_decoder() {
            let idx = id as usize;
            if idx >= pieces.len() {
                continue;
            }
            if added.special {
                pieces[idx].clear();
            } else {
                pieces[idx] = added.content.into_bytes();
            }
        }
        pieces
    }
}

/// Sliding-window BPE detokenizer that holds back incomplete trailing UTF-8 sequences
/// (`U+FFFD`) in $O(1)$ amortized work per token so multi-byte CJK or emoji tokens never
/// split mid-stream.
#[derive(Debug)]
pub struct IncrementalDetokenizer<'a> {
    tok: &'a BpeTokenizer,
    all_ids: Vec<i32>,
    window_start: usize,
    window_emitted: String,
}

impl<'a> IncrementalDetokenizer<'a> {
    /// Window length at which we attempt to advance `window_start`.
    const WINDOW_SLIDE_THRESHOLD: usize = 16;
    /// Trailing context tokens preserved across window slides for decoder parity.
    const WINDOW_CONTEXT_TOKENS: usize = 4;
    /// Hard cap bounding decode work even on adversarial invalid UTF-8 byte streams.
    const WINDOW_HARD_CAP: usize = 64;

    /// Creates a new [`IncrementalDetokenizer`] bound to `tok`.
    #[must_use]
    pub const fn new(tok: &'a BpeTokenizer) -> Self {
        Self {
            tok,
            all_ids: Vec::new(),
            window_start: 0,
            window_emitted: String::new(),
        }
    }

    /// Appends newly generated token IDs and returns the newly valid UTF-8 delta.
    pub fn push(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.all_ids.extend_from_slice(ids);
        self.diff(false)
    }

    /// Flushes any trailing bytes at end-of-stream (including incomplete UTF-8).
    pub fn flush(&mut self) -> Result<String, TokenizerError> {
        self.diff(true)
    }

    /// Returns all token IDs pushed so far.
    #[must_use]
    pub fn token_ids(&self) -> &[i32] {
        &self.all_ids
    }

    fn diff(&mut self, is_final: bool) -> Result<String, TokenizerError> {
        if self.all_ids.len() <= self.window_start {
            return Ok(String::new());
        }
        let raw = self.tok.decode(&self.all_ids[self.window_start..], true)?;
        let mut safe = raw;
        let mut stripped_incomplete = false;
        if !is_final {
            while safe.ends_with('\u{FFFD}') {
                safe.truncate(safe.len() - '\u{FFFD}'.len_utf8());
                stripped_incomplete = true;
            }
        }
        let delta = if let Some(rest) = safe.strip_prefix(&self.window_emitted) {
            rest.to_owned()
        } else {
            let mut lcp = 0;
            for (a, b) in self.window_emitted.bytes().zip(safe.bytes()) {
                if a != b {
                    break;
                }
                lcp += 1;
            }
            while lcp > 0 && !safe.is_char_boundary(lcp) {
                lcp -= 1;
            }
            safe[lcp..].to_owned()
        };
        self.window_emitted = safe;

        if !is_final {
            self.maybe_slide_window(stripped_incomplete)?;
        }
        Ok(delta)
    }

    fn maybe_slide_window(&mut self, stripped_incomplete: bool) -> Result<(), TokenizerError> {
        let win_len = self.all_ids.len() - self.window_start;
        if win_len < Self::WINDOW_SLIDE_THRESHOLD {
            return Ok(());
        }
        if stripped_incomplete && win_len < Self::WINDOW_HARD_CAP {
            return Ok(());
        }

        // Probe split points near `all_ids.len() - WINDOW_CONTEXT_TOKENS` and only slide when
        // `decode(head) + decode(tail)` matches `window_emitted` exactly, guaranteeing zero
        // UTF-8 or BPE/space-prefix boundary drift.
        let target = self
            .all_ids
            .len()
            .saturating_sub(Self::WINDOW_CONTEXT_TOKENS);
        let min_probe = (self.window_start + 1).max(target.saturating_sub(4));
        for candidate in (min_probe..=target).rev() {
            let head = self
                .tok
                .decode(&self.all_ids[self.window_start..candidate], true)?;
            let mut tail = self.tok.decode(&self.all_ids[candidate..], true)?;
            if stripped_incomplete {
                while tail.ends_with('\u{FFFD}') {
                    tail.truncate(tail.len() - '\u{FFFD}'.len_utf8());
                }
            }
            if head.len() + tail.len() == self.window_emitted.len()
                && self.window_emitted.starts_with(&head)
                && self.window_emitted.ends_with(&tail)
            {
                self.window_start = candidate;
                self.window_emitted = tail;
                return Ok(());
            }
        }

        // Adversarial fallback: if a long stream of malformed bytes exceeds the hard cap,
        // advance past the oldest prefix to guarantee bounded O(1) decode work.
        if win_len >= Self::WINDOW_HARD_CAP {
            let forced = self.all_ids.len() - Self::WINDOW_CONTEXT_TOKENS;
            let mut tail = self.tok.decode(&self.all_ids[forced..], true)?;
            while tail.ends_with('\u{FFFD}') {
                tail.truncate(tail.len() - '\u{FFFD}'.len_utf8());
            }
            self.window_start = forced;
            self.window_emitted = tail;
        }
        Ok(())
    }
}

fn classify_template_str(template: &str) -> ExplicitTemplateDialect {
    if template.contains("<|start_header_id|>") {
        ExplicitTemplateDialect::Llama3
    } else if template.contains("[INST]") {
        ExplicitTemplateDialect::Mistral
    } else if template.contains("<|message_model|>") {
        ExplicitTemplateDialect::Inkling
    } else if template.contains("<|channel|>") && template.contains("<|message|>") {
        ExplicitTemplateDialect::Harmony
    } else if template.contains("[gMASK]") && template.contains("<|user|>") {
        ExplicitTemplateDialect::Glm4
    } else if template.contains("<｜User｜>") && template.contains("<｜Assistant｜>") {
        ExplicitTemplateDialect::DeepSeekV3
    } else {
        ExplicitTemplateDialect::Auto
    }
}

fn collect_json_eos_ids(val: &Value, out: &mut Vec<i32>) {
    let Some(eos) = val.get("eos_token_id") else {
        return;
    };
    if let Some(id) = eos.as_i64() {
        let id = id as i32;
        if id >= 0 && !out.contains(&id) {
            out.push(id);
        }
    } else if let Some(arr) = eos.as_array() {
        for item in arr {
            if let Some(id) = item.as_i64() {
                let id = id as i32;
                if id >= 0 && !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }
}

fn detect_dir_eos_ids(dir: &Path) -> Vec<i32> {
    let mut out = Vec::new();
    for file in ["generation_config.json", "config.json"] {
        if let Ok(raw) = std::fs::read_to_string(dir.join(file)) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                collect_json_eos_ids(&val, &mut out);
                if let Some(tcfg) = val.get("text_config") {
                    collect_json_eos_ids(tcfg, &mut out);
                }
            }
        }
    }
    out
}

fn template_emits_think_in_generation_prompt(template: &str) -> bool {
    match template.rfind("add_generation_prompt") {
        Some(pos) => template[pos..].contains("<think>"),
        None => template.contains("<think>"),
    }
}

fn detect_dir_template_hints(dir: &Path) -> (bool, bool, ExplicitTemplateDialect) {
    let mut has_thinking = true;
    let mut emits_think_in_gen_prompt = true;
    let mut dialect = ExplicitTemplateDialect::Auto;

    let jinja_path = dir.join("chat_template.jinja");
    if let Ok(template) = std::fs::read_to_string(&jinja_path) {
        has_thinking = template.contains("enable_thinking");
        emits_think_in_gen_prompt = template_emits_think_in_generation_prompt(&template);
        dialect = classify_template_str(&template);
    } else if let Ok(raw) = std::fs::read_to_string(dir.join("tokenizer_config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            if let Some(template) = val.get("chat_template").and_then(Value::as_str) {
                has_thinking = template.contains("enable_thinking");
                emits_think_in_gen_prompt = template_emits_think_in_generation_prompt(template);
                dialect = classify_template_str(template);
            }
        }
    }

    if dialect == ExplicitTemplateDialect::Auto {
        if let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                let mtype = val
                    .get("text_config")
                    .and_then(|t| t.get("model_type"))
                    .or_else(|| val.get("model_type"))
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase);
                dialect = match mtype.as_deref() {
                    Some("llama") => ExplicitTemplateDialect::Llama3,
                    Some("mistral") => ExplicitTemplateDialect::Mistral,
                    Some("gpt_oss") => ExplicitTemplateDialect::Harmony,
                    Some("glm4_moe_lite") => ExplicitTemplateDialect::Glm4,
                    Some("deepseek_v3" | "deepseek_v2") => ExplicitTemplateDialect::DeepSeekV3,
                    _ => ExplicitTemplateDialect::Auto,
                };
            }
        }
    }

    (has_thinking, emits_think_in_gen_prompt, dialect)
}
