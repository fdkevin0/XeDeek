//! NaN-safe, deterministic token sampling with repetition/presence/frequency penalties,
//! top-K/top-P truncation, and exact Leviathan speculative rejection sampling.
//!
//! Enforces `#![forbid(unsafe_code)]`, avoids NaN strict-weak-ordering issues
//! with total ordering via [`f32::total_cmp`], and uses [`rand_chacha::ChaCha20Rng`] for
//! reproducible cross-platform draws.
//!
//! # Example
//!
//! ```
//! use xedeek_runtime::sampler::{SamplingParams, TokenSampler};
//!
//! let mut sampler = TokenSampler::new(SamplingParams::greedy());
//! let mut logits = [-2.5f32, 1.2, 4.75, 4.75, -0.1];
//! assert_eq!(sampler.sample(&mut logits, &[]), 2);
//! ```

pub mod leviathan;
pub mod logprobs;
pub mod params;
pub mod penalties;
pub mod structured_output;
pub mod top_kp;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha20Rng;

pub use logprobs::{compute_token_logprob, TokenLogprob, MAX_TOP_LOGPROBS};
pub use params::{
    DraftDist, ResponseFormatMode, SamplingParams, SamplingParamsError, SpecVerifyResult,
};
pub use structured_output::{
    validate_json_schema, validate_lark_grammar, CanonicalByteEncoder, StructuredOutputError,
    StructuredOutputFactory, StructuredOutputMask, ThinkFence,
};

use crate::sampler::leviathan::verify_from_distribution;
use crate::sampler::penalties::{
    apply_logit_bias_candidates, apply_logit_bias_slice, apply_penalties_candidates,
    apply_penalties_slice,
};
use crate::sampler::top_kp::{
    argmax, build_target_distribution, desc_cmp, finalize_candidates_distribution, Candidate,
};

/// Stateful token sampler with reusable scratch buffers (zero hot-loop heap reallocations).
pub struct TokenSampler {
    params: SamplingParams,
    rng: ChaCha20Rng,
    candidates: Vec<Candidate>,
    probs: Vec<f64>,
    penalty_scratch: Vec<i32>,
}

impl std::fmt::Debug for TokenSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenSampler")
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

enum TopKPrep {
    Empty,
    Greedy(i32),
    Dist(usize),
}

fn draw_categorical(len: usize, u: f64, id_at: impl Fn(usize) -> i32, probs: &[f64]) -> i32 {
    if len == 0 {
        return 0;
    }
    if len == 1 {
        return id_at(0);
    }
    let mut acc = 0.0f64;
    for (i, &p) in probs[..len].iter().enumerate() {
        acc += p;
        if u < acc {
            return id_at(i);
        }
    }
    id_at(len - 1)
}

impl TokenSampler {
    /// Creates a new [`TokenSampler`] seeded deterministically from `params.seed` (or from OS
    /// entropy when `params.seed == 0`).
    #[must_use]
    pub fn new(params: SamplingParams) -> Self {
        let rng = if params.seed != 0 {
            ChaCha20Rng::seed_from_u64(params.seed)
        } else {
            rand::make_rng()
        };
        Self {
            params,
            rng,
            candidates: Vec::new(),
            probs: Vec::new(),
            penalty_scratch: Vec::new(),
        }
    }

    /// Returns the sampler's configuration parameters.
    #[must_use]
    pub const fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn sample_categorical(&mut self, keep: usize) -> i32 {
        let u = if keep > 1 {
            self.rng.random::<f64>()
        } else {
            0.0
        };
        draw_categorical(keep, u, |i| self.candidates[i].id, &self.probs)
    }

    /// Applies repetition, presence, and frequency penalties in place to `logits`.
    pub fn apply_penalties(&mut self, logits: &mut [f32], recent_tokens: &[i32]) {
        apply_penalties_slice(
            &self.params,
            logits,
            recent_tokens,
            &mut self.penalty_scratch,
        );
    }

    /// Applies configured per-token-ID logit biases in place to `logits`.
    pub fn apply_logit_bias(&self, logits: &mut [f32]) {
        apply_logit_bias_slice(&self.params, logits);
    }

    /// Samples a single token ID from `logits` (mutating `logits` in place for penalties and bias).
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[i32]) -> i32 {
        if logits.is_empty() {
            return 0;
        }
        self.apply_penalties(logits, recent_tokens);
        self.apply_logit_bias(logits);
        if self.params.is_greedy_temperature() {
            return argmax(logits);
        }
        let keep =
            build_target_distribution(&self.params, logits, &mut self.candidates, &mut self.probs);
        self.sample_categorical(keep)
    }

    fn prepare_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> TopKPrep {
        self.candidates.clear();
        self.candidates.extend(
            topk_vals
                .iter()
                .copied()
                .zip(topk_ids.iter().copied())
                .filter(|&(_, id)| id >= 0)
                .map(|(val, id)| Candidate { id, val }),
        );
        if self.candidates.is_empty() {
            return TopKPrep::Empty;
        }
        apply_penalties_candidates(
            &self.params,
            &mut self.candidates,
            recent_tokens,
            &mut self.penalty_scratch,
        );
        apply_logit_bias_candidates(&self.params, &mut self.candidates);
        self.candidates.sort_unstable_by(desc_cmp);
        if self.params.is_greedy_temperature() {
            return TopKPrep::Greedy(self.candidates[0].id);
        }
        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.candidates.truncate(self.params.top_k);
        }
        TopKPrep::Dist(finalize_candidates_distribution(
            &self.params,
            &self.candidates,
            &mut self.probs,
        ))
    }

    /// Samples a token from pre-extracted GPU top-K logits/IDs.
    pub fn sample_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> i32 {
        match self.prepare_topk(topk_vals, topk_ids, recent_tokens) {
            TopKPrep::Empty => 0,
            TopKPrep::Greedy(id) => id,
            TopKPrep::Dist(keep) => self.sample_categorical(keep),
        }
    }

    /// Builds a normalized [`DraftDist`] from top-K drafter logits/IDs without advancing the RNG.
    pub fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDist {
        let keep = match self.prepare_topk(topk_vals, topk_ids, recent_tokens) {
            TopKPrep::Empty | TopKPrep::Dist(0) => return DraftDist::point_mass(0),
            TopKPrep::Greedy(id) => return DraftDist::point_mass(id),
            TopKPrep::Dist(keep) => keep,
        };
        let mut out = DraftDist {
            count: keep.min(DraftDist::MAX_ENTRIES),
            ..DraftDist::default()
        };
        let mut sum = 0.0f64;
        for i in 0..out.count {
            out.ids[i] = self.candidates[i].id;
            out.probs[i] = self.probs[i];
            sum += self.probs[i];
        }
        if out.count < keep && sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for p in &mut out.probs[..out.count] {
                *p *= inv_sum;
            }
        }
        out
    }

    /// Draws one token from a pre-built normalized [`DraftDist`].
    pub fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        let len = dist.count.min(DraftDist::MAX_ENTRIES);
        let u = if len > 1 {
            self.rng.random::<f64>()
        } else {
            0.0
        };
        draw_categorical(len, u, |i| dist.ids[i], &dist.probs)
    }

    /// Exact Leviathan rejection sampling on GPU-extracted top-K candidates.
    ///
    /// Does not inject `draft_token` into `p_target`, so `p_target` remains strictly independent
    /// of `draft_token`.
    pub fn verify_draft_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        draft_token: i32,
        draft_dist: &DraftDist,
        recent_tokens: &[i32],
    ) -> SpecVerifyResult {
        match self.prepare_topk(topk_vals, topk_ids, recent_tokens) {
            TopKPrep::Empty => SpecVerifyResult {
                accepted: false,
                token: 0,
            },
            TopKPrep::Greedy(best) => SpecVerifyResult {
                accepted: best == draft_token,
                token: best,
            },
            TopKPrep::Dist(keep) => {
                let rng = &mut self.rng;
                verify_from_distribution(
                    &self.candidates,
                    &self.probs,
                    keep,
                    draft_token,
                    draft_dist,
                    || rng.random::<f64>(),
                )
            }
        }
    }
}
