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

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

pub use logprobs::{compute_token_logprob, TokenLogprob, MAX_TOP_LOGPROBS};
pub use params::{
    DraftDist, ResponseFormatMode, SamplingParams, SamplingParamsError, SpecVerifyResult,
};
pub use structured_output::{
    validate_json_schema, StructuredOutputError, StructuredOutputFactory, StructuredOutputMask,
};

use crate::sampler::leviathan::verify_from_distribution;
use crate::sampler::penalties::{apply_penalties_candidates, apply_penalties_slice};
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

impl TokenSampler {
    /// Creates a new [`TokenSampler`] seeded deterministically from `params.seed` (or from OS
    /// entropy when `params.seed == 0`).
    #[must_use]
    pub fn new(params: SamplingParams) -> Self {
        let rng = if params.seed != 0 {
            ChaCha20Rng::seed_from_u64(params.seed)
        } else {
            ChaCha20Rng::from_os_rng()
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

    #[inline]
    fn uniform01(&mut self) -> f64 {
        self.rng.random::<f64>()
    }

    fn sample_categorical(&mut self, keep: usize) -> i32 {
        if keep == 0 {
            return 0;
        }
        if keep == 1 {
            return self.candidates[0].id;
        }
        let u = self.uniform01();
        let mut acc = 0.0f64;
        for i in 0..keep {
            acc += self.probs[i];
            if u < acc {
                return self.candidates[i].id;
            }
        }
        self.candidates[keep - 1].id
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

    /// Samples a single token ID from `logits` (mutating `logits` in place for penalties).
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[i32]) -> i32 {
        if logits.is_empty() {
            return 0;
        }
        self.apply_penalties(logits, recent_tokens);
        if self.params.is_greedy_temperature() {
            return argmax(logits);
        }

        let keep =
            build_target_distribution(&self.params, logits, &mut self.candidates, &mut self.probs);
        self.sample_categorical(keep)
    }

    fn populate_topk_candidates(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> bool {
        let n = topk_vals.len().min(topk_ids.len());
        self.candidates.clear();
        self.candidates.reserve(n);
        for i in 0..n {
            if topk_ids[i] >= 0 {
                self.candidates.push(Candidate {
                    id: topk_ids[i],
                    val: topk_vals[i],
                });
            }
        }
        if self.candidates.is_empty() {
            return false;
        }
        apply_penalties_candidates(
            &self.params,
            &mut self.candidates,
            recent_tokens,
            &mut self.penalty_scratch,
        );
        self.candidates.sort_unstable_by(desc_cmp);
        true
    }

    /// Samples a token from pre-extracted GPU top-K logits/IDs.
    pub fn sample_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> i32 {
        if !self.populate_topk_candidates(topk_vals, topk_ids, recent_tokens) {
            return 0;
        }
        if self.params.is_greedy_temperature() {
            return self.candidates[0].id;
        }
        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.candidates.truncate(self.params.top_k);
        }
        let keep =
            finalize_candidates_distribution(&self.params, &self.candidates, &mut self.probs);
        self.sample_categorical(keep)
    }

    /// Builds a normalized [`DraftDist`] from top-K drafter logits/IDs without advancing the RNG.
    pub fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDist {
        if !self.populate_topk_candidates(topk_vals, topk_ids, recent_tokens) {
            return DraftDist::point_mass(0);
        }
        if self.params.is_greedy_temperature() {
            return DraftDist::point_mass(self.candidates[0].id);
        }
        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.candidates.truncate(self.params.top_k);
        }
        let keep =
            finalize_candidates_distribution(&self.params, &self.candidates, &mut self.probs);
        if keep == 0 {
            return DraftDist::point_mass(0);
        }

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
            for i in 0..out.count {
                out.probs[i] *= inv_sum;
            }
        }
        out
    }

    /// Draws one token from a pre-built normalized [`DraftDist`].
    pub fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        if dist.count == 0 {
            return 0;
        }
        if dist.count == 1 {
            return dist.ids[0];
        }
        let u = self.uniform01();
        let mut acc = 0.0f64;
        let len = dist.count.min(DraftDist::MAX_ENTRIES);
        for i in 0..len {
            acc += dist.probs[i];
            if u < acc {
                return dist.ids[i];
            }
        }
        dist.ids[len - 1]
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
        if !self.populate_topk_candidates(topk_vals, topk_ids, recent_tokens) {
            return SpecVerifyResult {
                accepted: false,
                token: 0,
            };
        }
        if self.params.is_greedy_temperature() {
            let best = self.candidates[0].id;
            return SpecVerifyResult {
                accepted: best == draft_token,
                token: best,
            };
        }
        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.candidates.truncate(self.params.top_k);
        }
        let keep =
            finalize_candidates_distribution(&self.params, &self.candidates, &mut self.probs);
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
