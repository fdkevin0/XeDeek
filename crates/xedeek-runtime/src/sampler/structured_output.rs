//! Constrained structured-output logit masking (`json_object` and Draft 2020-12 `json_schema`)
//! powered by [`llguidance`] and [`toktrie`].

use std::fmt;
use std::sync::Arc;

use llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use llguidance::{JsonCompileOptions, Logger, Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenizerEnv};

/// Canonical UTF-8 text-to-token encoder callback used by `llguidance` fast-forward
/// (`compute_ff_tokens()`) to preserve exact model BPE boundaries.
pub type CanonicalByteEncoder = Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

struct CanonicalTokEnv {
    trie: TokTrie,
    encode: CanonicalByteEncoder,
    vocab_len: usize,
}

impl TokenizerEnv for CanonicalTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<u32> {
        if let Ok(text) = std::str::from_utf8(s) {
            let ids = (self.encode)(text);
            if !ids.is_empty()
                && ids.iter().all(|&id| (id as usize) < self.vocab_len)
                && self.trie.decode_raw(&ids) == s
            {
                return ids;
            }
        }
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

fn encoder_is_byte_canonical(
    trie: &TokTrie,
    vocab_len: usize,
    encode: &CanonicalByteEncoder,
) -> bool {
    const PROBES: [&str; 2] = ["a", "{\"k\":\"v\"}"];
    PROBES.iter().all(|&probe| {
        let ids = encode(probe);
        !ids.is_empty()
            && ids.iter().all(|&id| (id as usize) < vocab_len)
            && trie.decode_raw(&ids) == probe.as_bytes()
    })
}

/// Token-ID boundaries allowing unconstrained reasoning (e.g. `[THINK]...[/THINK]` or
/// `<think>...</think>`) before activating a structured-output grammar mask, with an optional
/// token budget that forces `close_id` once reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkFence {
    /// Opening delimiter token ID (e.g. `[THINK]` on Mistral 5) when generation starts outside
    /// a reasoning block, or `Some(id)` to suppress nested openings while inside thinking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_id: Option<u32>,
    /// Closing delimiter token ID (e.g. `[/THINK]` or `</think>`) that terminates reasoning
    /// and activates the downstream grammar mask (or unconstrained answer generation).
    pub close_id: u32,
    /// `true` when the prompt already opened the reasoning block (e.g. ends with `<think>`).
    #[serde(default)]
    pub initially_in_think: bool,
    /// Optional maximum number of tokens allowed inside thinking before forcing `close_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<usize>,
}

impl ThinkFence {
    /// Optional reasoning prefix starting outside think mode: step 0 accepts either `open_id`
    /// (entering unconstrained thinking until `close_id`) or any initial constrained/text token.
    #[must_use]
    pub const fn optional(open_id: u32, close_id: u32) -> Self {
        Self {
            open_id: Some(open_id),
            close_id,
            initially_in_think: false,
            budget_tokens: None,
        }
    }

    /// Reasoning already opened by the prompt: generation stays unconstrained (with EOS masked)
    /// until `close_id` is sampled (or `budget_tokens` forces it), then transitions to answer/grammar.
    #[must_use]
    pub const fn inside(open_id: Option<u32>, close_id: u32) -> Self {
        Self {
            open_id,
            close_id,
            initially_in_think: true,
            budget_tokens: None,
        }
    }

    /// Sets a maximum token budget inside the thinking block before forcing `close_id`.
    #[must_use]
    pub const fn with_budget(mut self, budget_tokens: usize) -> Self {
        self.budget_tokens = Some(budget_tokens);
        self
    }
}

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
    /// Constrain generation to an `llguidance` Lark grammar (e.g. protocol-native tool calls).
    LarkGrammar(String),
    /// Allow reasoning delimited by [`ThinkFence`] (optionally bounded by `budget_tokens`)
    /// before enforcing `format`.
    AfterThink {
        /// Token-ID fence controlling when thinking ends and downstream masking activates.
        fence: ThinkFence,
        /// Underlying structured-output constraint enforced once reasoning closes or is skipped.
        format: Box<Self>,
    },
}

impl ResponseFormatMode {
    /// Returns the underlying format stripped of any [`Self::AfterThink`] wrapper.
    #[must_use]
    pub fn inner_format(&self) -> &Self {
        let mut cur = self;
        while let Self::AfterThink { format, .. } = cur {
            cur = format;
        }
        cur
    }

    /// Returns `true` when this mode enforces a grammar constraint or a thinking token budget.
    #[must_use]
    pub fn is_constrained(&self) -> bool {
        match self {
            Self::Text => false,
            Self::AfterThink { fence, format } => {
                fence.budget_tokens.is_some() || format.is_constrained()
            }
            Self::JsonObject | Self::JsonSchema(_) | Self::LarkGrammar(_) => true,
        }
    }

    /// Returns the JSON Schema payload if this mode constrains output against a schema.
    #[must_use]
    pub fn json_schema(&self) -> Option<&Value> {
        match self.inner_format() {
            Self::JsonSchema(schema) => Some(schema),
            _ => None,
        }
    }

    /// Returns the Lark grammar source if this mode constrains output with a Lark grammar.
    #[must_use]
    pub fn lark_grammar(&self) -> Option<&str> {
        match self.inner_format() {
            Self::LarkGrammar(lark) => Some(lark.as_str()),
            _ => None,
        }
    }

    /// Wraps a format in [`Self::AfterThink`] (leaving unconstrained [`Self::Text`] without a
    /// `budget_tokens` cap unchanged and replacing any existing fence without nesting).
    #[must_use]
    pub fn with_think_fence(self, fence: ThinkFence) -> Self {
        let mut inner = self;
        while let Self::AfterThink { format, .. } = inner {
            inner = *format;
        }
        if matches!(inner, Self::Text) && fence.budget_tokens.is_none() {
            return Self::Text;
        }
        Self::AfterThink {
            fence,
            format: Box::new(inner),
        }
    }
}

const MAX_TRIE_TOKEN_LEN: usize = 1024;
/// `toktrie::TrieNode` packs 24-bit token IDs (`0x00FF_FFFF` is `NO_TOKEN`).
const MAX_TRIE_VOCAB_SIZE: usize = 0x00FF_FFFF;
const EOS_SPECIAL_BYTES: &[u8] = b"\xFF<|eos|>";

/// Errors returned while validating a JSON Schema or initializing constrained-decoding state.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum StructuredOutputError {
    /// The supplied JSON Schema is malformed, non-object, unsatisfiable, or exceeds parser limits.
    #[error("invalid JSON schema: {0}")]
    InvalidSchema(String),
    /// The supplied Lark grammar is malformed, unsatisfiable, or exceeds parser limits.
    #[error("invalid Lark grammar: {0}")]
    InvalidGrammar(String),
    /// Vocabulary or `llguidance` parser initialization failed.
    #[error("structured output initialization failed: {0}")]
    InitFailed(String),
    /// Rolling back grammar/fence history failed.
    #[error("structured output rollback failed: {0}")]
    RollbackFailed(String),
}

fn build_json_schema_init(schema: &Value) -> Result<GrammarInit, StructuredOutputError> {
    if !schema.is_object() {
        return Err(StructuredOutputError::InvalidSchema(
            "schema must be a JSON object".into(),
        ));
    }
    let mut normalized = schema.clone();
    if normalized.get("x-guidance").is_none() {
        JsonCompileOptions {
            coerce_one_of: true,
            ..JsonCompileOptions::default()
        }
        .apply_to(&mut normalized);
    }
    Ok(GrammarInit::Serialized(TopLevelGrammar::from_json_schema(
        normalized,
    )))
}

fn build_lark_init(lark: &str) -> Result<GrammarInit, StructuredOutputError> {
    if lark.trim().is_empty() {
        return Err(StructuredOutputError::InvalidGrammar(
            "Lark grammar must not be empty".into(),
        ));
    }
    Ok(GrammarInit::Serialized(TopLevelGrammar::from_lark(
        lark.to_owned(),
    )))
}

/// Validates a JSON Schema upfront without requiring a loaded tokenizer.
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

/// Validates an `llguidance` Lark grammar upfront without requiring a loaded tokenizer.
///
/// # Errors
///
/// Returns [`StructuredOutputError::InvalidGrammar`] if `lark` is empty or cannot be compiled
/// into a valid `llguidance` grammar within default limits.
pub fn validate_lark_grammar(lark: &str) -> Result<(), StructuredOutputError> {
    let init = build_lark_init(lark)?;
    let mut logger = Logger::new(0, 0);
    init.to_cgrammar(None, &mut logger, ParserLimits::default(), Vec::new())
        .map(|_| ())
        .map_err(|err| StructuredOutputError::InvalidGrammar(err.to_string()))
}

/// Reusable per-model [`llguidance::ParserFactory`] holding the precomputed [`TokTrie`] over a
/// model's vocabulary.
pub struct StructuredOutputFactory {
    factory: ParserFactory,
    think_allowed: Arc<SimpleVob>,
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
    /// and an optional EOS token ID.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InitFailed`] if the vocabulary size exceeds `TokTrie`'s
    /// 24-bit token limit (`0x00FF_FFFF`) or `llguidance` fails to initialize its bias slicer.
    pub fn new(
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Self, StructuredOutputError> {
        Self::new_with_encoder(vocab_pieces, eos_id, None)
    }

    /// Builds a reusable [`StructuredOutputFactory`] with an optional canonical UTF-8 BPE encoder
    /// enabling multi-token `llguidance` fast-forward (`compute_ff_tokens()`).
    ///
    /// When `encoder` is `Some` and passes exact byte round-trip verification (ruling out
    /// prefix-space-injecting tokenizers), `llguidance` uses it for BPE-boundary-safe jump-forward;
    /// otherwise falls back cleanly to [`ApproximateTokEnv`].
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InitFailed`] if the vocabulary size exceeds `TokTrie`'s
    /// 24-bit token limit (`0x00FF_FFFF`) or `llguidance` fails to initialize its bias slicer.
    pub fn new_with_encoder(
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
        encoder: Option<CanonicalByteEncoder>,
    ) -> Result<Self, StructuredOutputError> {
        let vocab_len = vocab_pieces.len();
        let real_eos = eos_id.filter(|&id| (id as usize) < vocab_len);
        let total_tokens = vocab_len
            .checked_add(usize::from(real_eos.is_none()))
            .filter(|&n| n <= MAX_TRIE_VOCAB_SIZE)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                StructuredOutputError::InitFailed(format!("vocabulary too large: {vocab_len}"))
            })?;

        let mut words: Vec<Vec<u8>> = Vec::with_capacity(total_tokens as usize);
        for (idx, piece) in vocab_pieces.iter().enumerate() {
            if real_eos == Some(idx as u32) {
                words.push(EOS_SPECIAL_BYTES.to_vec());
            } else if piece.len() > MAX_TRIE_TOKEN_LEN
                || piece.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER)
            {
                // TokTrie enforces a 1024-byte max token depth and reserves leading 0xFF as
                // SPECIAL_TOKEN_MARKER; valid UTF-8/JSON never contains 0xFF, so mask both
                // oversized and 0xFF-prefixed pieces out instead of misclassifying ordinary
                // byte-level BPE tokens (e.g. Tekken rank 255 = [0xFF]) as special tokens.
                words.push(Vec::new());
            } else {
                words.push(piece.clone());
            }
        }
        let tok_eos = real_eos.unwrap_or_else(|| {
            words.push(EOS_SPECIAL_BYTES.to_vec());
            vocab_len as u32
        });

        let trie = TokTrie::from(&TokRxInfo::new(total_tokens, tok_eos), &words);
        let mut think_allowed = trie.alloc_token_set();
        for (idx, word) in words[..vocab_len].iter().enumerate() {
            if real_eos != Some(idx as u32) && !word.is_empty() {
                think_allowed.allow_token(idx as u32);
            }
        }
        let tok_env: TokEnv = match encoder {
            Some(encode) if encoder_is_byte_canonical(&trie, vocab_len, &encode) => {
                Arc::new(CanonicalTokEnv {
                    trie,
                    encode,
                    vocab_len,
                })
            }
            _ => Arc::new(ApproximateTokEnv::new(trie)),
        };
        let mut factory = ParserFactory::new_simple(&tok_env)
            .map_err(|err| StructuredOutputError::InitFailed(err.to_string()))?;
        factory.quiet();
        Ok(Self {
            factory,
            think_allowed: Arc::new(think_allowed),
            vocab_len,
            real_eos,
            tok_eos,
        })
    }

    /// Creates a [`StructuredOutputMask`] for `mode`, returning `Ok(None)` for unconstrained
    /// [`ResponseFormatMode::Text`].
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if a schema/grammar is invalid, a [`ThinkFence`] references
    /// out-of-range/conflicting token IDs, or parser initialization fails.
    pub fn create_mask(
        &self,
        mode: &ResponseFormatMode,
    ) -> Result<Option<StructuredOutputMask>, StructuredOutputError> {
        match mode {
            ResponseFormatMode::Text => Ok(None),
            ResponseFormatMode::JsonObject => self.json_object_mask().map(Some),
            ResponseFormatMode::JsonSchema(schema) => self.json_schema_mask(schema).map(Some),
            ResponseFormatMode::LarkGrammar(lark) => self.lark_grammar_mask(lark).map(Some),
            ResponseFormatMode::AfterThink { fence, format } => {
                let inner = format.inner_format();
                let mask = match self.create_mask(inner)? {
                    Some(mask) => mask,
                    None if fence.budget_tokens.is_some() => self.unconstrained_mask(),
                    None => return Ok(None),
                };
                mask.with_think_fence(*fence, &self.think_allowed).map(Some)
            }
        }
    }

    fn unconstrained_mask(&self) -> StructuredOutputMask {
        StructuredOutputMask {
            matcher: None,
            next_mask: None,
            optional_think_mask: None,
            in_think_mask: None,
            force_close_mask: None,
            phase: MaskPhase::Constrained,
            history: Vec::new(),
            vocab_len: self.vocab_len,
            real_eos: self.real_eos,
            tok_eos: self.tok_eos,
            complete: false,
        }
    }

    fn build_mask_from_init(
        &self,
        init: GrammarInit,
        compile_err: fn(String) -> StructuredOutputError,
    ) -> Result<StructuredOutputMask, StructuredOutputError> {
        let parser = self
            .factory
            .create_parser_from_init_default(init)
            .map_err(|err| compile_err(err.to_string()))?;
        let mut matcher = Matcher::new(Ok(parser));
        if let Some(err) = matcher.get_error() {
            return Err(StructuredOutputError::InitFailed(err));
        }
        let mut next_mask = matcher
            .compute_mask_or_eos()
            .map_err(|err| StructuredOutputError::InitFailed(err.to_string()))?;
        let complete = StructuredOutputMask::compute_complete(&matcher, &next_mask, self.tok_eos);
        sanitize_mask(&mut next_mask, self.real_eos, self.tok_eos);
        Ok(StructuredOutputMask {
            matcher: Some(matcher),
            next_mask: Some(next_mask),
            optional_think_mask: None,
            in_think_mask: None,
            force_close_mask: None,
            phase: MaskPhase::Constrained,
            history: Vec::new(),
            vocab_len: self.vocab_len,
            real_eos: self.real_eos,
            tok_eos: self.tok_eos,
            complete,
        })
    }

    /// Creates a [`StructuredOutputMask`] constraining output to a valid RFC 8259 JSON object.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if parser initialization fails.
    pub fn json_object_mask(&self) -> Result<StructuredOutputMask, StructuredOutputError> {
        self.json_schema_mask(&json!({ "type": "object" }))
    }

    /// Creates a [`StructuredOutputMask`] constraining output to JSON conforming to `schema`.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InvalidSchema`] if `schema` is invalid or cannot be compiled.
    pub fn json_schema_mask(
        &self,
        schema: &Value,
    ) -> Result<StructuredOutputMask, StructuredOutputError> {
        let init = build_json_schema_init(schema)?;
        self.build_mask_from_init(init, StructuredOutputError::InvalidSchema)
    }

    /// Creates a [`StructuredOutputMask`] constraining output to an `llguidance` Lark grammar.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::InvalidGrammar`] if `lark` is invalid or cannot be compiled.
    pub fn lark_grammar_mask(
        &self,
        lark: &str,
    ) -> Result<StructuredOutputMask, StructuredOutputError> {
        let init = build_lark_init(lark)?;
        self.build_mask_from_init(init, StructuredOutputError::InvalidGrammar)
    }
}

fn sanitize_mask(mask: &mut SimpleVob, real_eos: Option<u32>, tok_eos: u32) {
    if real_eos.is_none() {
        mask.disallow_token(tok_eos);
    }
}

fn fill_all_allowed_row(dst: &mut [u32], vocab_len: usize) {
    let full_words = vocab_len / 32;
    dst[..full_words].fill(u32::MAX);
    let rem = vocab_len % 32;
    let tail_start = full_words + usize::from(rem > 0);
    if rem > 0 {
        dst[full_words] = (1u32 << rem) - 1;
    }
    if tail_start < dst.len() {
        dst[tail_start..].fill(0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskPhase {
    AwaitingOptionalThink {
        open_id: u32,
        close_id: u32,
        budget_tokens: Option<usize>,
    },
    InThinking {
        open_id: Option<u32>,
        close_id: u32,
        budget_tokens: Option<usize>,
        think_tokens: usize,
    },
    Constrained,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaskStepRecord {
    prev_phase: MaskPhase,
    prev_complete: bool,
    matcher_consumed: bool,
}

/// Vocabulary-aware logit masker enforcing RFC 8259 `json_object`, JSON Schema Draft 2020-12,
/// or Lark grammar structured outputs via [`llguidance`], optionally preceded by a `[THINK]...[/THINK]`
/// or `<think>...</think>` reasoning span with an optional token budget.
pub struct StructuredOutputMask {
    matcher: Option<Matcher>,
    next_mask: Option<SimpleVob>,
    optional_think_mask: Option<SimpleVob>,
    in_think_mask: Option<SimpleVob>,
    force_close_mask: Option<SimpleVob>,
    phase: MaskPhase,
    history: Vec<MaskStepRecord>,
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
            .field("phase", &self.phase)
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

impl StructuredOutputMask {
    fn compute_complete(matcher: &Matcher, mask: &SimpleVob, tok_eos: u32) -> bool {
        matcher.is_stopped() || (mask.is_allowed(tok_eos) && mask.num_set() == 1)
    }

    fn active_vob(&self) -> Option<&SimpleVob> {
        match self.phase {
            MaskPhase::Constrained => self.next_mask.as_ref(),
            MaskPhase::AwaitingOptionalThink { .. } => self.optional_think_mask.as_ref(),
            MaskPhase::InThinking {
                budget_tokens,
                think_tokens,
                ..
            } => {
                if budget_tokens.is_some_and(|limit| think_tokens >= limit) {
                    self.force_close_mask.as_ref()
                } else {
                    self.in_think_mask.as_ref()
                }
            }
        }
    }

    fn with_think_fence(
        mut self,
        fence: ThinkFence,
        think_allowed: &SimpleVob,
    ) -> Result<Self, StructuredOutputError> {
        if (fence.close_id as usize) >= self.vocab_len || self.real_eos == Some(fence.close_id) {
            return Err(StructuredOutputError::InitFailed(format!(
                "invalid think close token ID {}",
                fence.close_id
            )));
        }
        if let Some(open_id) = fence.open_id {
            if (open_id as usize) >= self.vocab_len
                || open_id == fence.close_id
                || self.real_eos == Some(open_id)
            {
                return Err(StructuredOutputError::InitFailed(format!(
                    "invalid think open token ID {open_id}"
                )));
            }
        }
        let mut in_think = think_allowed.clone();
        in_think.allow_token(fence.close_id);
        if let Some(open_id) = fence.open_id {
            in_think.disallow_token(open_id);
        }
        sanitize_mask(&mut in_think, self.real_eos, self.tok_eos);
        self.in_think_mask = Some(in_think);

        if fence.budget_tokens.is_some() {
            let mut force_close = SimpleVob::alloc(self.vocab_len);
            force_close.allow_token(fence.close_id);
            self.force_close_mask = Some(force_close);
        }

        self.phase = if fence.initially_in_think {
            MaskPhase::InThinking {
                open_id: fence.open_id,
                close_id: fence.close_id,
                budget_tokens: fence.budget_tokens,
                think_tokens: 0,
            }
        } else {
            let Some(open_id) = fence.open_id else {
                return Err(StructuredOutputError::InitFailed(
                    "ThinkFence requires open_id when initially_in_think is false".into(),
                ));
            };
            if let Some(ref next_mask) = self.next_mask {
                let mut opt = next_mask.clone();
                opt.allow_token(open_id);
                self.optional_think_mask = Some(opt);
            }
            MaskPhase::AwaitingOptionalThink {
                open_id,
                close_id: fence.close_id,
                budget_tokens: fence.budget_tokens,
            }
        };
        Ok(self)
    }

    /// Creates a [`StructuredOutputMask`] for `mode`, returning `Ok(None)` for unconstrained
    /// [`ResponseFormatMode::Text`].
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError`] if vocabulary setup or grammar compilation fails.
    pub fn from_mode(
        mode: &ResponseFormatMode,
        vocab_pieces: &[Vec<u8>],
        eos_id: Option<u32>,
    ) -> Result<Option<Self>, StructuredOutputError> {
        if !mode.is_constrained() {
            return Ok(None);
        }
        StructuredOutputFactory::new(vocab_pieces, eos_id)?.create_mask(mode)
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
        StructuredOutputFactory::new(vocab_pieces, eos_id)?.json_object_mask()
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
        StructuredOutputFactory::new(vocab_pieces, eos_id)?.json_schema_mask(schema)
    }

    /// Vocabulary size covered by this mask (`0..vocab_len`).
    #[must_use]
    pub const fn vocab_len(&self) -> usize {
        self.vocab_len
    }

    /// Number of packed `u32` words per bitmask row (`ceil(vocab_len / 32)`).
    #[must_use]
    pub const fn row_stride_u32(&self) -> usize {
        self.vocab_len.div_ceil(32)
    }

    /// Returns `true` once only EOS is valid (or EOS has already been consumed).
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self.phase, MaskPhase::Constrained) && self.complete
    }

    /// Returns the packed little-endian `u32` bitmask slice (`ceil(vocab_len / 32)` words) for
    /// the current decoding state, or `None` when the current state is unconstrained.
    ///
    /// Bit `tok & 31` of word `tok >> 5` is `1` iff `tok < vocab_len` is permitted under the
    /// exact same rules as [`Self::mask_logits`]; all bits `>= vocab_len` are `0`.
    #[must_use]
    pub fn bitmask_u32(&self) -> Option<&[u32]> {
        let stride = self.row_stride_u32();
        self.active_vob().map(|vob| &vob.as_slice()[..stride])
    }

    /// Returns the number of allowed tokens in `0..vocab_len` for the current state, or `None`
    /// when the current state is unconstrained.
    #[must_use]
    pub fn popcount(&self) -> Option<usize> {
        self.active_vob().map(SimpleVob::num_set)
    }

    /// Returns the lowest allowed token ID in `0..vocab_len` when constrained, or `None` if
    /// unconstrained or no tokens are allowed.
    #[must_use]
    pub fn first_allowed_token(&self) -> Option<u32> {
        let words = self.bitmask_u32()?;
        for (word_idx, &word) in words.iter().enumerate() {
            if word != 0 {
                let id = word_idx * 32 + (word.trailing_zeros() as usize);
                return (id < self.vocab_len).then_some(id as u32);
            }
        }
        None
    }

    /// Computes forced fast-forward grammar tokens without advancing state.
    ///
    /// Returns an empty `Vec` unless the mask is in the active `Constrained` phase with an
    /// unfinished grammar (never forces tokens during `AwaitingOptionalThink` or `InThinking`).
    ///
    /// Uses `llguidance::Matcher::compute_ff_tokens()` when backed by a canonical tokenizer, and
    /// falls back to strictly unique (`popcount == 1`, non-EOS) forced-token chains so
    /// non-canonical BPE vocabularies remain 100% distribution-preserving.
    #[must_use]
    pub fn compute_ff_tokens(&mut self) -> Vec<u32> {
        const MAX_FF_CHAIN: usize = 64;
        if !matches!(self.phase, MaskPhase::Constrained) || self.complete {
            return Vec::new();
        }
        let Some(matcher) = self.matcher.as_mut() else {
            return Vec::new();
        };
        if matcher.is_stopped() {
            return Vec::new();
        }
        let vocab_len = self.vocab_len;
        let canonical: Vec<u32> = matcher
            .compute_ff_tokens()
            .into_iter()
            .take_while(|&tok| (tok as usize) < vocab_len)
            .collect();
        if !canonical.is_empty() {
            return canonical;
        }
        let mut forced = Vec::new();
        while forced.len() < MAX_FF_CHAIN
            && matches!(self.phase, MaskPhase::Constrained)
            && !self.complete
            && self.popcount() == Some(1)
        {
            let Some(tok) = self.first_allowed_token() else {
                break;
            };
            if self.real_eos == Some(tok) || !self.advance_token(tok) {
                break;
            }
            forced.push(tok);
        }
        if !forced.is_empty() {
            let _ = self.rollback(forced.len());
        }
        forced
    }

    /// Computes forced literal bytes from `llguidance` without advancing state (returns empty
    /// outside the active unfinished `Constrained` phase).
    #[must_use]
    pub fn compute_ff_bytes(&mut self) -> Vec<u8> {
        if !matches!(self.phase, MaskPhase::Constrained) || self.complete {
            return Vec::new();
        }
        let Some(matcher) = self.matcher.as_mut() else {
            return Vec::new();
        };
        if matcher.is_stopped() {
            return Vec::new();
        }
        matcher.compute_ff_bytes()
    }

    /// Rolls back the last `n` accepted [`Self::advance_token`] transitions losslessly across
    /// `AwaitingOptionalThink`, `InThinking` (including `think_tokens` budget counts), and
    /// `Constrained` grammar states.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::RollbackFailed`] if `n` exceeds the recorded step history
    /// or the underlying `llguidance` parser fails to roll back.
    pub fn rollback(&mut self, n: usize) -> Result<(), StructuredOutputError> {
        if n == 0 {
            return Ok(());
        }
        if n > self.history.len() {
            return Err(StructuredOutputError::RollbackFailed(format!(
                "cannot rollback {n} tokens with only {} recorded steps",
                self.history.len()
            )));
        }
        let start = self.history.len() - n;
        let matcher_steps = self.history[start..]
            .iter()
            .filter(|rec| rec.matcher_consumed)
            .count();
        if matcher_steps > 0 {
            let matcher = self.matcher.as_mut().ok_or_else(|| {
                StructuredOutputError::RollbackFailed(
                    "missing underlying matcher for rollback".into(),
                )
            })?;
            matcher
                .rollback(matcher_steps)
                .map_err(|err| StructuredOutputError::RollbackFailed(err.to_string()))?;
            let mut next_mask = matcher
                .compute_mask_or_eos()
                .map_err(|err| StructuredOutputError::RollbackFailed(err.to_string()))?;
            sanitize_mask(&mut next_mask, self.real_eos, self.tok_eos);
            self.next_mask = Some(next_mask);
        }
        let restored = self.history[start];
        self.history.truncate(start);
        self.phase = restored.prev_phase;
        self.complete = restored.prev_complete;
        Ok(())
    }

    /// Builds a flat `[draft_tokens.len() + 1, row_stride_u32]` GPU bitmask table for parallel
    /// `M = draft_tokens.len() + 1` speculative verification.
    ///
    /// Row `0` reflects the current state; row `i + 1` reflects the state after speculatively
    /// accepting `draft_tokens[0..=i]`. Once any draft token is rejected by the mask, its row
    /// and all subsequent rows are zero-filled. Always rolls back all speculative advances so
    /// caller state is preserved identically.
    ///
    /// # Errors
    ///
    /// Returns [`StructuredOutputError::RollbackFailed`] if rolling back speculative advances
    /// fails.
    pub fn lookahead_bitmasks(
        &mut self,
        draft_tokens: &[u32],
    ) -> Result<Vec<u32>, StructuredOutputError> {
        let m = draft_tokens.len() + 1;
        let stride = self.row_stride_u32();
        let mut table = vec![0u32; m * stride];
        let write_row = |mask: &Self, dst: &mut [u32]| {
            if let Some(words) = mask.bitmask_u32() {
                dst.copy_from_slice(words);
            } else {
                fill_all_allowed_row(dst, mask.vocab_len);
            }
        };
        write_row(self, &mut table[..stride]);

        let mut advanced = 0usize;
        for (i, &tok) in draft_tokens.iter().enumerate() {
            if !self.advance_token(tok) {
                break;
            }
            advanced += 1;
            let row_off = (i + 1) * stride;
            write_row(self, &mut table[row_off..row_off + stride]);
        }
        if advanced > 0 {
            self.rollback(advanced)?;
        }
        Ok(table)
    }

    /// Masks every disallowed token ID in `logits` to `f32::NEG_INFINITY`.
    pub fn mask_logits(&self, logits: &mut [f32]) {
        let Some(active) = self.active_vob() else {
            return;
        };
        let forced_close = match self.phase {
            MaskPhase::InThinking {
                close_id,
                budget_tokens,
                think_tokens,
                ..
            } if budget_tokens.is_some_and(|limit| think_tokens >= limit) => {
                Some(close_id as usize)
            }
            _ => None,
        };
        for (idx, slot) in logits.iter_mut().enumerate() {
            if idx >= self.vocab_len || !active.is_allowed(idx as u32) {
                *slot = f32::NEG_INFINITY;
            } else if forced_close == Some(idx) && !slot.is_finite() {
                *slot = 0.0;
            }
        }
    }

    fn record_phase_step(
        &mut self,
        next_phase: MaskPhase,
        prev_phase: MaskPhase,
        prev_complete: bool,
        matcher_consumed: bool,
    ) {
        self.phase = next_phase;
        self.history.push(MaskStepRecord {
            prev_phase,
            prev_complete,
            matcher_consumed,
        });
    }

    fn advance_matcher(
        &mut self,
        token_id: u32,
        prev_phase: MaskPhase,
        prev_complete: bool,
        next_phase: MaskPhase,
    ) -> bool {
        let Some(matcher) = self.matcher.as_mut() else {
            self.record_phase_step(next_phase, prev_phase, prev_complete, false);
            return true;
        };
        let is_eos = self.real_eos == Some(token_id);
        let did_consume = !is_eos || !matcher.is_stopped();
        if did_consume && matcher.consume_token(token_id).is_err() {
            return false;
        }
        match matcher.compute_mask_or_eos() {
            Ok(mut mask) => {
                self.complete = is_eos || Self::compute_complete(matcher, &mask, self.tok_eos);
                sanitize_mask(&mut mask, self.real_eos, self.tok_eos);
                self.next_mask = Some(mask);
                self.record_phase_step(next_phase, prev_phase, prev_complete, did_consume);
                true
            }
            Err(_) if is_eos => {
                self.complete = true;
                self.record_phase_step(next_phase, prev_phase, prev_complete, did_consume);
                true
            }
            Err(_) => {
                if did_consume {
                    let _ = matcher.rollback(1);
                }
                false
            }
        }
    }

    /// Advances the grammar state after sampling `token_id`, returning `true` if accepted.
    pub fn advance_token(&mut self, token_id: u32) -> bool {
        if (token_id as usize) >= self.vocab_len {
            return false;
        }
        let prev_phase = self.phase;
        let prev_complete = self.complete;
        let next_phase = match self.phase {
            MaskPhase::AwaitingOptionalThink {
                open_id,
                close_id,
                budget_tokens,
            } => {
                if token_id == open_id {
                    self.record_phase_step(
                        MaskPhase::InThinking {
                            open_id: Some(open_id),
                            close_id,
                            budget_tokens,
                            think_tokens: 0,
                        },
                        prev_phase,
                        prev_complete,
                        false,
                    );
                    return true;
                }
                if self
                    .next_mask
                    .as_ref()
                    .is_some_and(|m| !m.is_allowed(token_id))
                {
                    return false;
                }
                MaskPhase::Constrained
            }
            MaskPhase::InThinking {
                open_id,
                close_id,
                budget_tokens,
                think_tokens,
            } => {
                if token_id == close_id {
                    self.record_phase_step(
                        MaskPhase::Constrained,
                        prev_phase,
                        prev_complete,
                        false,
                    );
                    return true;
                }
                if budget_tokens.is_some_and(|limit| think_tokens >= limit) {
                    return false;
                }
                let allowed = self
                    .in_think_mask
                    .as_ref()
                    .is_some_and(|vob| vob.is_allowed(token_id));
                if allowed {
                    self.record_phase_step(
                        MaskPhase::InThinking {
                            open_id,
                            close_id,
                            budget_tokens,
                            think_tokens: think_tokens + 1,
                        },
                        prev_phase,
                        prev_complete,
                        false,
                    );
                }
                return allowed;
            }
            MaskPhase::Constrained => {
                if self
                    .next_mask
                    .as_ref()
                    .is_some_and(|m| !m.is_allowed(token_id))
                {
                    return false;
                }
                MaskPhase::Constrained
            }
        };
        self.advance_matcher(token_id, prev_phase, prev_complete, next_phase)
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_sync<T: Sync>() {}
    assert_send::<StructuredOutputFactory>();
    assert_sync::<StructuredOutputFactory>();
    assert_send::<StructuredOutputMask>();
};
