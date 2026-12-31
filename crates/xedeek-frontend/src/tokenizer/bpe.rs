//! HuggingFace `tokenizers`-backed BPE tokenizer and UTF-8-safe incremental detokenizer.

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;
use tokenizers::decoders::{Decode, Decoder};
use tokenizers::pipeline::Model;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use super::bpe_json::{prepare_vocab, TokenizerMeta};

/// Errors returned when loading, encoding, or decoding with [`BpeTokenizer`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// Invalid protocol declaration or chat request.
    #[error("chat encoding: {0}")]
    Chat(String),
    /// Invalid template or rejected request.
    #[error("chat template: {0}")]
    Template(#[from] minijinja::Error),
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
    vocab_size: usize,
    spm_metaspace: bool,
    byte_fallback: bool,
}

impl std::fmt::Debug for BpeTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BpeTokenizer")
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

fn json_has_spm_metaspace(decoder: &Value) -> bool {
    match decoder {
        Value::Object(obj) => {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "Metaspace" {
                return true;
            }
            if ty == "Replace"
                && obj.get("content").and_then(Value::as_str) == Some(" ")
                && obj
                    .get("pattern")
                    .and_then(|p| p.get("String"))
                    .and_then(Value::as_str)
                    == Some("\u{2581}")
            {
                return true;
            }
            obj.get("decoders")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(json_has_spm_metaspace))
        }
        _ => false,
    }
}

fn json_has_byte_fallback(val: &Value) -> bool {
    if val
        .get("model")
        .and_then(|m| m.get("byte_fallback"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return true;
    }
    fn scan_dec(dec: &Value) -> bool {
        let Some(obj) = dec.as_object() else {
            return false;
        };
        if obj.get("type").and_then(Value::as_str) == Some("ByteFallback") {
            return true;
        }
        obj.get("decoders")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(scan_dec))
    }
    val.get("decoder").is_some_and(scan_dec)
}

pub(crate) fn parse_spm_byte_token(tok_str: &str) -> Option<u8> {
    let hex = tok_str.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok())?
}

impl BpeTokenizer {
    /// Load a standalone vocabulary for grammar masking.
    pub fn from_file(path: &std::path::Path) -> Result<Self, TokenizerError> {
        let bytes = std::fs::read(path).map_err(|source| TokenizerError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_value(serde_json::from_slice(&bytes)?)
    }
    /// Load the tokenizer independently of any generation or chat metadata.
    pub fn from_json_value(val: Value) -> Result<Self, TokenizerError> {
        Self::from_json_value_with_policy(val, false)
    }

    pub(super) fn from_json_value_with_policy(
        mut val: Value,
        strip_unused_think: bool,
    ) -> Result<Self, TokenizerError> {
        if crate::tokenizer::tekken::is_tekken_json(&val) {
            val = crate::tokenizer::tekken::tekken_to_hf_tokenizer_json(val)
                .map_err(|e| TokenizerError::Backend(e.into()))?;
        }
        let spm_metaspace = val.get("decoder").is_some_and(json_has_spm_metaspace);
        let byte_fallback = json_has_byte_fallback(&val);
        // Capture declared IDs and special markers before changing any added tokens.
        let meta = TokenizerMeta::deserialize(&val)?;
        let vocab_size = meta.max_vocab_len();
        drop(meta);
        tk_convert::canonicalize_value(&mut val).map_err(|e| TokenizerError::Backend(e.into()))?;
        prepare_vocab(&mut val, strip_unused_think);
        let serialized = serde_json::to_string(&val)?;
        drop(val);
        let inner = tokenizers::from_json(&serialized).map_err(TokenizerError::Backend)?;
        Ok(Self {
            inner,
            vocab_size,
            spm_metaspace,
            byte_fallback,
        })
    }

    /// Look up a declared token without running the tokenizer.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.inner
            .token_to_id(token)
            .and_then(|id| i32::try_from(id).ok())
    }

    pub(super) fn role_eos(&self) -> Option<i32> {
        self.inner
            .get_token_for_role("eos_token")
            .and_then(|t| self.token_to_id(t))
    }

    pub(super) fn special_ids(&self, keep: &[&str]) -> Vec<i32> {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter_map(|(id, t)| {
                (t.special && !keep.contains(&t.content.as_str())).then_some(id as i32)
            })
            .collect()
    }

    /// Returns `true` when `text` contains any declared added/special token string.
    pub(super) fn contains_added_token(&self, text: &str) -> bool {
        self.inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .any(|(_, t)| !t.content.is_empty() && text.contains(t.content.as_str()))
    }

    /// Encodes `text` into token IDs (matching added/special tokens atomically).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        self.encode_with(text, &EncodeOptions::no_specials())
    }

    /// Encodes `text` with the tokenizer's configured post-processor special tokens
    /// (e.g. appending `<|endoftext|>` for causal embedding models such as `Qwen3-Embedding`).
    pub fn encode_with_special_tokens(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        self.encode_with(text, &EncodeOptions::default())
    }

    /// Encode user data without interpreting protocol delimiters.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        self.encode_with(
            text,
            &EncodeOptions::no_specials().with_encode_special_tokens(true),
        )
    }

    /// Encode user/system/tool message text in Jinja templates without matching any `added_tokens`
    /// (including `special: false` chat control tags such as `<think>` / `</think>`).
    pub(super) fn encode_literal_text(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let opts = EncodeOptions::no_specials().with_encode_special_tokens(true);
        let non_special: Vec<String> = self
            .inner
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter_map(|(_, t)| {
                (!t.special && t.content.chars().count() >= 2 && text.contains(t.content.as_str()))
                    .then_some(t.content)
            })
            .collect();
        if non_special.is_empty() {
            return self.encode_with(text, &opts);
        }
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = non_special
                .iter()
                .filter_map(|tok| rest.find(tok.as_str()).map(|pos| (pos, tok.as_str())))
                .min_by_key(|&(pos, tok)| pos + tok.len());
            let Some((pos, tok)) = next else {
                out.extend(self.encode_with(rest, &opts)?);
                break;
            };
            // Split strictly before the final char of `tok` (e.g. `<think` | `>`) so the added
            // vocabulary cannot match `tok` while preserving natural preceding BPE merges.
            let split = pos + tok.char_indices().last().map_or(1, |(idx, _)| idx);
            out.extend(self.encode_with(&rest[..split], &opts)?);
            rest = &rest[split..];
        }
        Ok(out)
    }

    fn encode_with(&self, text: &str, options: &EncodeOptions) -> Result<Vec<i32>, TokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut tokens = Vec::new();
        self.inner
            .encode_into(text, options, &mut tokens)
            .map_err(TokenizerError::Backend)?;
        Ok(tokens.into_iter().map(|t| t.id() as i32).collect())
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
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        // The byte-level fast path concatenates raw bytes and skips any custom decoder.
        match self.inner.get_decoder() {
            None | Some(Decoder::ByteLevel(_)) => self.inner.decode(&u32_ids, &options),
            Some(decoder) => decoder.decode(self.inner.decode_tokens(&u32_ids, &options)),
        }
        .map_err(TokenizerError::Backend)
    }

    /// Returns the effective vocabulary size (`max_id + 1`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Extracts per-token raw byte pieces (`vocab_pieces[token_id]`) for grammar-constrained
    /// sampling (`response_format: {"type": "json_object"}`).
    ///
    /// Special/control/unused tokens are left empty (`Vec::new()`) so grammar masks reject them
    /// mid-object; SentencePiece `▁` (`U+2581`) and `<0xNN>` byte-fallback tokens are decoded to
    /// raw `0x20` and `[0xNN]` bytes.
    #[must_use]
    pub fn vocab_pieces(&self) -> Vec<Vec<u8>> {
        let char_to_byte = matches!(self.inner.get_model(), Model::BPE(bpe) if bpe.is_byte_level())
            .then(xedeek_model_io::vocab::build_bpe_char_to_byte);
        let mut pieces = vec![Vec::new(); self.vocab_size];
        for (tok_str, id) in self.inner.get_vocab(false) {
            let Some(piece) = pieces.get_mut(id as usize) else {
                continue;
            };
            if let Some(ref map) = char_to_byte {
                *piece = tok_str
                    .chars()
                    .map(|ch| map.get(&ch).copied())
                    .collect::<Option<Vec<u8>>>()
                    .unwrap_or_else(|| tok_str.into_bytes());
            } else if self.byte_fallback
                && parse_spm_byte_token(&tok_str).is_some_and(|b| {
                    *piece = vec![b];
                    true
                })
            {
            } else if self.spm_metaspace && tok_str.contains('\u{2581}') {
                *piece = tok_str.replace('\u{2581}', " ").into_bytes();
            } else {
                *piece = tok_str.into_bytes();
            }
        }
        for (id, added) in self.inner.get_added_vocabulary().get_added_tokens_decoder() {
            if let Some(piece) = pieces.get_mut(id as usize) {
                if added.special {
                    piece.clear();
                } else {
                    *piece = added.content.into_bytes();
                }
            }
        }
        pieces
    }
}
