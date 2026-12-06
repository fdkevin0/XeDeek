//! Constrained structured-output logit masking (`json_object` and Draft 2020-12 `json_schema`)
//! powered by [`llguidance`] and [`toktrie`].

use std::fmt;
use std::sync::Arc;

use llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use llguidance::{JsonCompileOptions, Logger, Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};

/// Output format constraint enforced during token sampling.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormatMode {
    /// Unconstrained text generation (default).
    #[default]
    Text,
    /// Constrain generation to a valid RFC 8259 JSON object (`{ ... }`).
    JsonObject,
    /// Constrain generation to JSON matching the pre-validated JSON Schema Draft 2020-12 object.
    JsonSchema(Value),
}

/// Maximum token byte length accepted by [`TokTrie`] (`PARENT_BITS = 10` => `<= 1024`).
const MAX_TRIE_TOKEN_LEN: usize = 1024;

/// Synthetic special-token bytes used when marking EOS inside [`TokTrie`] so EOS never matches
/// normal JSON string content.
const EOS_SPECIAL_BYTES: &[u8] = b"\xFF<|eos|>";

/// Errors returned while validating a JSON Schema or initializing constrained-decoding state.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructuredOutputError {
    /// The supplied JSON Schema is malformed, non-object, unsatisfiable, or exceeds parser limits.
    InvalidSchema(String),
    /// Vocabulary or `llguidance` parser initialization failed.
    InitFailed(String),
}

impl fmt::Display for StructuredOutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchema(msg) => write!(f, "invalid JSON schema: {msg}"),
            Self::InitFailed(msg) => write!(f, "structured output initialization failed: {msg}"),
        }
    }
}

impl std::error::Error for StructuredOutputError {}

fn build_json_schema_init(schema: &Value) -> Result<GrammarInit, StructuredOutputError> {
    if !schema.is_object() {
        return Err(StructuredOutputError::InvalidSchema(
            "schema must be a JSON object".into(),
        ));
    }
    let mut normalized = schema.clone();
    if normalized.get("x-guidance").is_none() {
        let opts = JsonCompileOptions {
            coerce_one_of: true,
            ..JsonCompileOptions::default()
        };
        opts.apply_to(&mut normalized);
    }
    Ok(GrammarInit::Serialized(TopLevelGrammar::from_json_schema(
        normalized,
    )))
}

fn json_object_schema() -> Value {
    json!({ "type": "object" })
}

/// Validates a JSON Schema upfront without requiring a loaded tokenizer.
///
/// Compiles the schema through `llguidance` using the exact same options and limits applied during
/// token sampling so any unsupported, unsatisfiable, or broken-`$ref` schema is rejected at the
/// HTTP/API boundary.
///
/// # Errors
///
/// Returns [`StructuredOutputError::InvalidSchema`] if `schema` is not a JSON object or cannot be
/// compiled into a valid `llguidance` grammar within default limits.
pub fn validate_json_schema(schema: &Value) -> Result<(), StructuredOutputError> {
    let init = build_json_schema_init(schema)?;
    let mut logger = Logger::new(0, 0);
    init.to_cgrammar(None, &mut logger, ParserLimits::default(), Vec::new())
        .map(|_| ())
        .map_err(|err| StructuredOutputError::InvalidSchema(err.to_string()))
}

/// Reusable per-model [`llguidance::ParserFactory`] holding the precomputed [`TokTrie`] over a
/// model's vocabulary.
///
/// Building a [`StructuredOutputFactory`] once at model load amortizes trie construction across all
/// subsequent `json_object` and `json_schema` requests.
pub struct StructuredOutputFactory {
    factory: ParserFactory,
    vocab_len: usize,
    real_eos: Option<u32>,
    tok_eos: u32,
}

impl fmt::Debug for StructuredOutputFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredOutputFactory")
            .field("vocab_len", &self.vocab_len)
            .field("real_eos", &self.real_eos)
            .finish_non_exhaustive()
    }
}

impl StructuredOutputFactory {
    /// Builds a reusable [`StructuredOutputFactory`] from per-token decoded vocabulary byte pieces
    /// (`vocab_pieces[token_id]`) and an optional EOS token ID.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InitFailed`] if the vocabulary size exceeds `u32::MAX - 1`
    /// or `llguidance` fails to initialize its bias slicer.
    pub fn new(
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Self, StructuredOutputError> {
        let vocab_len = vocab_pieces.len();
        let real_eos = eos_id.filter(|&id| (id as usize) < vocab_len);
        let extra_eos = usize::from(real_eos.is_none());
        let total_tokens = vocab_len
            .checked_add(extra_eos)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                StructuredOutputError::InitFailed(format!("vocabulary too large: {vocab_len}"))
            })?;

        let mut words: Vec<Vec<u8>> = Vec::with_capacity(total_tokens as usize);
        for (idx, piece) in vocab_pieces.iter().enumerate() {
            if real_eos == Some(idx as u32) {
                words.push(EOS_SPECIAL_BYTES.to_vec());
            } else if piece.len() > MAX_TRIE_TOKEN_LEN {
                // TokTrie enforces a 1024-byte maximum token depth; mask out oversized pieces.
                words.push(Vec::new());
            } else {
                words.push(piece.clone());
            }
        }
        let tok_eos = if let Some(eos) = real_eos {
            eos
        } else {
            words.push(EOS_SPECIAL_BYTES.to_vec());
            vocab_len as u32
        };

        let info = TokRxInfo::new(total_tokens, tok_eos);
        let trie = TokTrie::from(&info, &words);
        let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&tok_env)
            .map_err(|err| StructuredOutputError::InitFailed(err.to_string()))?;
        factory.quiet();

        Ok(Self {
            factory,
            vocab_len,
            real_eos,
            tok_eos,
        })
    }

    /// Creates a [`StructuredOutputMask`] for `mode`, returning `Ok(None)` for
    /// [`ResponseFormatMode::Text`].
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if a `JsonSchema` is invalid or parser initialization
    /// fails.
    pub fn create_mask(
        &self,
        mode: &ResponseFormatMode,
    ) -> Result<Option<StructuredOutputMask>, StructuredOutputError> {
        match mode {
            ResponseFormatMode::Text => Ok(None),
            ResponseFormatMode::JsonObject => self.json_object_mask().map(Some),
            ResponseFormatMode::JsonSchema(schema) => self.json_schema_mask(schema).map(Some),
        }
    }

    /// Creates a [`StructuredOutputMask`] constraining output to a valid RFC 8259 JSON object.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if parser initialization fails.
    pub fn json_object_mask(&self) -> Result<StructuredOutputMask, StructuredOutputError> {
        self.json_schema_mask(&json_object_schema())
    }

    /// Creates a [`StructuredOutputMask`] constraining output to JSON conforming to `schema`.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InvalidSchema`] if `schema` is invalid or cannot be
    /// compiled.
    pub fn json_schema_mask(
        &self,
        schema: &Value,
    ) -> Result<StructuredOutputMask, StructuredOutputError> {
        let init = build_json_schema_init(schema)?;
        let parser = self
            .factory
            .create_parser_from_init_default(init)
            .map_err(|err| StructuredOutputError::InvalidSchema(err.to_string()))?;
        let matcher = Matcher::new(Ok(parser));
        StructuredOutputMask::from_matcher(matcher, self.vocab_len, self.real_eos, self.tok_eos)
    }
}

/// Vocabulary-aware logit masker enforcing RFC 8259 `json_object` or JSON Schema Draft 2020-12
/// structured outputs via [`llguidance`].
pub struct StructuredOutputMask {
    matcher: Matcher,
    next_mask: SimpleVob,
    vocab_len: usize,
    real_eos: Option<u32>,
    tok_eos: u32,
    complete: bool,
}

impl fmt::Debug for StructuredOutputMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredOutputMask")
            .field("vocab_len", &self.vocab_len)
            .field("real_eos", &self.real_eos)
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

impl StructuredOutputMask {
    fn from_matcher(
        mut matcher: Matcher,
        vocab_len: usize,
        real_eos: Option<u32>,
        tok_eos: u32,
    ) -> Result<Self, StructuredOutputError> {
        if let Some(err) = matcher.get_error() {
            return Err(StructuredOutputError::InitFailed(err));
        }
        let next_mask = matcher
            .compute_mask_or_eos()
            .map_err(|err| StructuredOutputError::InitFailed(err.to_string()))?;
        let complete = Self::compute_complete(&matcher, &next_mask, tok_eos);
        Ok(Self {
            matcher,
            next_mask,
            vocab_len,
            real_eos,
            tok_eos,
            complete,
        })
    }

    fn compute_complete(matcher: &Matcher, mask: &SimpleVob, tok_eos: u32) -> bool {
        if matcher.is_stopped() {
            return true;
        }
        mask.is_allowed(tok_eos) && mask.num_set() == 1
    }

    /// Creates a [`StructuredOutputMask`] for `mode`, returning `Ok(None)` for
    /// [`ResponseFormatMode::Text`].
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if vocabulary setup or schema compilation fails.
    pub fn from_mode(
        mode: &ResponseFormatMode,
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Option<Self>, StructuredOutputError> {
        if matches!(mode, ResponseFormatMode::Text) {
            return Ok(None);
        }
        let factory = StructuredOutputFactory::new(vocab_pieces, eos_id)?;
        factory.create_mask(mode)
    }

    /// Creates a [`StructuredOutputMask`] constraining output to a valid RFC 8259 JSON object.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if vocabulary setup or parser initialization fails.
    pub fn json_object(
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Self, StructuredOutputError> {
        let factory = StructuredOutputFactory::new(vocab_pieces, eos_id)?;
        factory.json_object_mask()
    }

    /// Creates a [`StructuredOutputMask`] constraining output to JSON conforming to `schema`.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if `schema` is invalid or vocabulary setup fails.
    pub fn json_schema(
        schema: &Value,
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Self, StructuredOutputError> {
        let factory = StructuredOutputFactory::new(vocab_pieces, eos_id)?;
        factory.json_schema_mask(schema)
    }

    /// Returns `true` once the constrained output has reached a terminal state where only EOS is
    /// valid (or EOS has already been consumed).
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Masks every disallowed token ID in `logits` to `f32::NEG_INFINITY`.
    pub fn mask_logits(&self, logits: &mut [f32]) {
        for (idx, slot) in logits.iter_mut().enumerate() {
            if idx >= self.vocab_len || !self.next_mask.is_allowed(idx as u32) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    /// Advances the grammar state after sampling `token_id`.
    ///
    /// Returns `true` if `token_id` was accepted by the grammar (including `eos_id` in an
    /// accepting/terminal state).
    pub fn advance_token(&mut self, token_id: u32) -> bool {
        if (token_id as usize) >= self.vocab_len || !self.next_mask.is_allowed(token_id) {
            return false;
        }
        if self.real_eos == Some(token_id) {
            // EOS was allowed by `next_mask` (either accepting or already stopped).
            if !self.matcher.is_stopped() && self.matcher.consume_token(token_id).is_err() {
                return false;
            }
            self.complete = true;
            if let Ok(mask) = self.matcher.compute_mask_or_eos() {
                self.next_mask = mask;
            }
            return true;
        }
        if self.matcher.consume_token(token_id).is_err() {
            return false;
        }
        let Ok(mask) = self.matcher.compute_mask_or_eos() else {
            return false;
        };
        self.complete = Self::compute_complete(&self.matcher, &mask, self.tok_eos);
        self.next_mask = mask;
        true
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_sync<T: Sync>() {}
    assert_send::<StructuredOutputFactory>();
    assert_sync::<StructuredOutputFactory>();
    assert_send::<StructuredOutputMask>();
};
