//! HuggingFace `tokenizers`-backed BPE tokenizer and UTF-8-safe incremental detokenizer.

use std::path::Path;

use serde_json::Value;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::tokenizer::bpe_json::{
    detect_pretokenizer_mode, match_dialect_markers, normalize_minimal_tokenizer_json,
    PreTokenizerMode, TokenizerMeta,
};
pub use crate::tokenizer::bpe_json::{ChatTemplateSpec, ChatTemplateStyle};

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
    explicit_dialect: Option<ChatTemplateStyle>,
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
        Self::from_json_value_with_dir(val, p.parent())
    }

    /// Loads a [`BpeTokenizer`] from a JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self, TokenizerError> {
        let val: Value = serde_json::from_str(json_str)?;
        Self::from_json_value(val)
    }

    /// Loads a [`BpeTokenizer`] from a parsed [`serde_json::Value`].
    pub fn from_json_value(val: Value) -> Result<Self, TokenizerError> {
        Self::from_json_value_with_dir(val, None)
    }

    fn from_json_value_with_dir(
        mut val: Value,
        dir: Option<&Path>,
    ) -> Result<Self, TokenizerError> {
        if crate::tokenizer::tekken::is_tekken_json(&val) {
            val = crate::tokenizer::tekken::tekken_to_hf_tokenizer_json(val)
                .map_err(|e| TokenizerError::Backend(e.into()))?;
        }
        let (
            explicit_dialect,
            has_thinking_template,
            strip_unused_think,
            vocab_size,
            pretok_mode,
            mut eos_id,
            mut eos_ids,
            is_qwen4_tokenizer,
        ) = {
            let meta = TokenizerMeta::from_value(&val);
            let (explicit_dialect, has_thinking_template, template_emits_think) =
                detect_dialect_and_hints(&meta, dir);
            let vocab_size = meta.max_vocab_len().max(1);
            let pretok_mode = detect_pretokenizer_mode(&val, vocab_size);
            let eos_id = meta.eos_id();
            let eos_ids = meta.eos_ids(eos_id, explicit_dialect);
            (
                explicit_dialect,
                has_thinking_template,
                !has_thinking_template && !template_emits_think,
                vocab_size,
                pretok_mode,
                eos_id,
                eos_ids,
                meta.has_qwen4_special_think(),
            )
        };
        if let Some(dir) = dir {
            for id in detect_dir_eos_ids(dir) {
                if id >= 0 && !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
            if eos_id < 0 {
                if let Some(&first) = eos_ids.first() {
                    eos_id = first;
                }
            }
        }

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
            has_thinking_template,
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
        if let Some(style) = self.explicit_dialect {
            return style;
        }
        match self.pretok_mode {
            PreTokenizerMode::O200kBase => ChatTemplateStyle::Inkling,
            PreTokenizerMode::Qwen3 if self.vocab_size >= 240_000 && self.is_qwen4_tokenizer => {
                ChatTemplateStyle::Qwen4
            }
            PreTokenizerMode::Qwen3 if self.vocab_size >= 240_000 => ChatTemplateStyle::Qwen38,
            PreTokenizerMode::Qwen3 if !self.has_thinking_template => {
                ChatTemplateStyle::Qwen3Instruct
            }
            PreTokenizerMode::Qwen3 => ChatTemplateStyle::Qwen3,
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
        let mut safe = self.tok.decode(&self.all_ids[self.window_start..], true)?;
        let stripped_incomplete = !is_final && strip_trailing_fffd(&mut safe);
        let delta = if let Some(rest) = safe.strip_prefix(&self.window_emitted) {
            rest.to_owned()
        } else {
            let mut lcp = self
                .window_emitted
                .bytes()
                .zip(safe.bytes())
                .take_while(|(a, b)| a == b)
                .count();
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
        if win_len < Self::WINDOW_SLIDE_THRESHOLD
            || (stripped_incomplete && win_len < Self::WINDOW_HARD_CAP)
        {
            return Ok(());
        }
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
                strip_trailing_fffd(&mut tail);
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
        if win_len >= Self::WINDOW_HARD_CAP {
            let forced = self.all_ids.len() - Self::WINDOW_CONTEXT_TOKENS;
            let mut tail = self.tok.decode(&self.all_ids[forced..], true)?;
            strip_trailing_fffd(&mut tail);
            self.window_start = forced;
            self.window_emitted = tail;
        }
        Ok(())
    }
}

fn strip_trailing_fffd(s: &mut String) -> bool {
    let orig = s.len();
    while s.ends_with('\u{FFFD}') {
        s.truncate(s.len() - '\u{FFFD}'.len_utf8());
    }
    s.len() != orig
}

fn collect_json_eos_ids(val: &Value, out: &mut Vec<i32>) {
    let push_id = |id: i64, out: &mut Vec<i32>| {
        let id = id as i32;
        if id >= 0 && !out.contains(&id) {
            out.push(id);
        }
    };
    match val.get("eos_token_id") {
        Some(Value::Number(n)) => {
            if let Some(id) = n.as_i64() {
                push_id(id, out);
            }
        }
        Some(Value::Array(arr)) => {
            for id in arr.iter().filter_map(Value::as_i64) {
                push_id(id, out);
            }
        }
        _ => {}
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn detect_dir_eos_ids(dir: &Path) -> Vec<i32> {
    let mut out = Vec::new();
    for file in ["generation_config.json", "config.json"] {
        if let Some(val) = read_json(&dir.join(file)) {
            collect_json_eos_ids(&val, &mut out);
            if let Some(tcfg) = val.get("text_config") {
                collect_json_eos_ids(tcfg, &mut out);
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

/// Unified dialect & thinking-hint detector across `tokenizer.json`, sibling Jinja/config templates,
/// and `config.json` `model_type`.
fn detect_dialect_and_hints(
    meta: &TokenizerMeta<'_>,
    dir: Option<&Path>,
) -> (Option<ChatTemplateStyle>, bool, bool) {
    let mut dialect = meta.explicit_dialect();
    let Some(dir) = dir else {
        return (dialect, true, true);
    };
    let template = std::fs::read_to_string(dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| {
            read_json(&dir.join("tokenizer_config.json"))
                .and_then(|v| v.get("chat_template")?.as_str().map(str::to_owned))
        });
    let (has_thinking, emits_think) = match template {
        Some(t) => {
            if dialect.is_none() {
                let has = |tok: &str| t.contains(tok);
                dialect = match_dialect_markers(has, has, false);
            }
            (
                t.contains("enable_thinking"),
                template_emits_think_in_generation_prompt(&t),
            )
        }
        None => (true, true),
    };
    if dialect.is_none() {
        if let Some(cfg) = read_json(&dir.join("config.json")) {
            let mtype = cfg
                .get("text_config")
                .and_then(|t| t.get("model_type"))
                .or_else(|| cfg.get("model_type"))
                .and_then(Value::as_str)
                .map(str::to_ascii_lowercase);
            dialect = match mtype.as_deref() {
                Some("llama") => Some(ChatTemplateStyle::Llama3),
                Some("mistral") => Some(ChatTemplateStyle::Mistral),
                Some("gpt_oss") => Some(ChatTemplateStyle::Harmony),
                Some("glm4_moe_lite") => Some(ChatTemplateStyle::Glm4),
                Some("deepseek_v3" | "deepseek_v2") => Some(ChatTemplateStyle::DeepSeekV3),
                _ => None,
            };
        }
    }
    (dialect, has_thinking, emits_think)
}
