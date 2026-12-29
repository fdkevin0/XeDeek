//! Sampling hyperparameters, speculative verification results, and draft proposal distributions.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sampler::logprobs::MAX_TOP_LOGPROBS;
pub use crate::sampler::structured_output::ResponseFormatMode;
use crate::sampler::structured_output::{validate_json_schema, validate_lark_grammar};

/// Validation error returned by [`SamplingParams::validate`].
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SamplingParamsError {
    /// `temperature` must be finite and `>= 0.0`.
    #[error("invalid temperature {0}: must be finite and >= 0.0")]
    InvalidTemperature(f32),
    /// `top_p` must be finite and in `(0.0, 1.0]`.
    #[error("invalid top_p {0}: must be finite and in (0.0, 1.0]")]
    InvalidTopP(f32),
    /// `min_p` must be finite and in `[0.0, 1.0]`.
    #[error("invalid min_p {0}: must be finite and in [0.0, 1.0]")]
    InvalidMinP(f32),
    /// `repetition_penalty` must be finite and `> 0.0`.
    #[error("invalid repetition_penalty {0}: must be finite and > 0.0")]
    InvalidRepetitionPenalty(f32),
    /// `presence_penalty` must be finite.
    #[error("invalid presence_penalty {0}: must be finite")]
    InvalidPresencePenalty(f32),
    /// `frequency_penalty` must be finite.
    #[error("invalid frequency_penalty {0}: must be finite")]
    InvalidFrequencyPenalty(f32),
    /// `logit_bias` values must be finite.
    #[error("invalid logit_bias for token {token_id} ({bias}): must be finite")]
    InvalidLogitBias {
        /// Vocabulary token ID with an invalid bias.
        token_id: u32,
        /// Non-finite bias value.
        bias: f32,
    },
    /// `logprobs` top-K count must be in `0..=20`.
    #[error("invalid logprobs {0}: must be in 0..={MAX_TOP_LOGPROBS}")]
    InvalidLogprobs(u8),
    /// `response_format` JSON Schema is invalid or unsupported.
    #[error("invalid response_format json_schema: {0}")]
    InvalidJsonSchema(String),
    /// `response_format` Lark grammar is invalid or unsupported.
    #[error("invalid response_format lark_grammar: {0}")]
    InvalidLarkGrammar(String),
}

/// Hyperparameters governing penalty application, temperature scaling, and truncation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 1e-6` selects greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold in `(0, 1]`.
    pub top_p: f32,
    /// Top-K candidate truncation (`0` disables top-K).
    pub top_k: usize,
    /// Minimum probability threshold relative to the top token (`[0.0, 1.0]`; `0.0` disables).
    #[serde(default)]
    pub min_p: f32,
    /// HuggingFace / llama.cpp repetition penalty (`1.0` disables).
    pub repetition_penalty: f32,
    /// OpenAI presence penalty subtracted once for tokens in the recent window.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty subtracted per occurrence in the recent window.
    pub frequency_penalty: f32,
    /// Number of trailing history tokens considered for penalties.
    pub penalty_window: usize,
    /// Additive per-token-ID logit biases applied before sampling.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub logit_bias: BTreeMap<u32, f32>,
    /// Deterministic PRNG seed (`0` seeds from OS entropy).
    pub seed: u64,
    /// Optional OpenAI logprobs request (`Some(k)` enables per-token logprobs with `k` in `0..=20` top alternatives).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<u8>,
    /// Output format constraint applied during sampling (`Text` by default).
    #[serde(default)]
    pub response_format: ResponseFormatMode,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.05,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_window: 256,
            logit_bias: BTreeMap::new(),
            seed: 0,
            logprobs: None,
            response_format: ResponseFormatMode::Text,
        }
    }
}

impl SamplingParams {
    /// Returns pure greedy sampling parameters (no temperature, no penalties).
    ///
    /// # Example
    ///
    /// ```
    /// use xedeek_runtime::sampler::SamplingParams;
    ///
    /// let g = SamplingParams::greedy();
    /// assert!(g.is_pure_greedy());
    /// ```
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_window: 256,
            logit_bias: BTreeMap::new(),
            seed: 0,
            logprobs: None,
            response_format: ResponseFormatMode::Text,
        }
    }

    /// Validates that all floating-point hyperparameters are finite and within valid ranges.
    ///
    /// # Errors
    ///
    /// Returns [`SamplingParamsError`] if any parameter is `NaN`, infinite, or out of range.
    pub fn validate(&self) -> Result<(), SamplingParamsError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingParamsError::InvalidTemperature(self.temperature));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplingParamsError::InvalidTopP(self.top_p));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplingParamsError::InvalidMinP(self.min_p));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplingParamsError::InvalidRepetitionPenalty(
                self.repetition_penalty,
            ));
        }
        if !self.presence_penalty.is_finite() {
            return Err(SamplingParamsError::InvalidPresencePenalty(
                self.presence_penalty,
            ));
        }
        if !self.frequency_penalty.is_finite() {
            return Err(SamplingParamsError::InvalidFrequencyPenalty(
                self.frequency_penalty,
            ));
        }
        for (&token_id, &bias) in &self.logit_bias {
            if !bias.is_finite() {
                return Err(SamplingParamsError::InvalidLogitBias { token_id, bias });
            }
        }
        if let Some(k) = self.logprobs.filter(|&k| k > MAX_TOP_LOGPROBS) {
            return Err(SamplingParamsError::InvalidLogprobs(k));
        }
        if let Some(schema) = self.response_format.json_schema() {
            validate_json_schema(schema)
                .map_err(|err| SamplingParamsError::InvalidJsonSchema(err.to_string()))?;
        }
        if let Some(lark) = self.response_format.lark_grammar() {
            validate_lark_grammar(lark)
                .map_err(|err| SamplingParamsError::InvalidLarkGrammar(err.to_string()))?;
        }
        Ok(())
    }

    /// Returns `true` if sampling should select greedy argmax (`temperature <= 1e-6` or non-finite).
    #[must_use]
    pub fn is_greedy_temperature(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 1e-6
    }

    /// Returns `true` if sampling is pure greedy argmax with no active penalties,
    /// logit biases, logprobs extraction, or structured grammar constraints.
    #[must_use]
    pub fn is_pure_greedy(&self) -> bool {
        self.is_greedy_temperature()
            && self.logprobs.is_none()
            && self.logit_bias.is_empty()
            && !self.response_format.is_constrained()
            && (!self.repetition_penalty.is_finite()
                || self.repetition_penalty <= 0.0
                || (self.repetition_penalty - 1.0).abs() <= 1e-6)
            && (!self.presence_penalty.is_finite() || self.presence_penalty.abs() <= 1e-6)
            && (!self.frequency_penalty.is_finite() || self.frequency_penalty.abs() <= 1e-6)
    }
}

/// Result of verifying a single speculative draft token against the target distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecVerifyResult {
    /// `true` if the draft token was accepted.
    pub accepted: bool,
    /// Accepted draft token or resampled correction token.
    pub token: i32,
}

/// Fixed-capacity normalized proposal distribution `q(x)` used by Leviathan speculative sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftDist {
    /// Token IDs in `0..count`.
    pub ids: [i32; Self::MAX_ENTRIES],
    /// Normalized probabilities corresponding to `ids[0..count]`.
    pub probs: [f64; Self::MAX_ENTRIES],
    /// Number of active entries (`<= MAX_ENTRIES`).
    pub count: usize,
}

impl Default for DraftDist {
    fn default() -> Self {
        Self {
            ids: [0; Self::MAX_ENTRIES],
            probs: [0.0; Self::MAX_ENTRIES],
            count: 0,
        }
    }
}

impl DraftDist {
    /// Maximum supported entries in a draft proposal distribution (`64`).
    pub const MAX_ENTRIES: usize = 64;

    /// Returns `q(tok)` (or `0.0` if `tok` is not in the proposal support).
    #[must_use]
    pub fn prob_of(&self, tok: i32) -> f64 {
        let len = self.count.min(Self::MAX_ENTRIES);
        self.ids[..len]
            .iter()
            .position(|&id| id == tok)
            .map_or(0.0, |i| self.probs[i])
    }

    /// Constructs a degenerate point-mass proposal placing probability `1.0` on `tok`.
    ///
    /// # Example
    ///
    /// ```
    /// use xedeek_runtime::sampler::DraftDist;
    ///
    /// let d = DraftDist::point_mass(42);
    /// assert_eq!(d.prob_of(42), 1.0);
    /// assert_eq!(d.prob_of(7), 0.0);
    /// ```
    #[must_use]
    pub fn point_mass(tok: i32) -> Self {
        let mut d = Self::default();
        d.ids[0] = tok;
        d.probs[0] = 1.0;
        d.count = 1;
        d
    }
}
