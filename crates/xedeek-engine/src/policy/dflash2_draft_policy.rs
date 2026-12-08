//! DFlash2 draft confidence pruning and zero-VRAM 3-gram tail chaining.

use crate::policy::ngram_ring::{NgramRingIndex, NGRAM_RING_CAP};

/// Maximum history and hash table capacity for [`ChainLookupIndex`].
pub const CHAIN_HIST_CAP: usize = NGRAM_RING_CAP;
const CHAIN_MIN_GRAM: usize = 3;
/// Default minimum suffix match length for [`ChainLookupIndex::extend_after_draft`].
pub const CHAIN_DEFAULT_MIN_MATCH_LEN: usize = 5;
const CHAIN_MAX_CHECK_LEN: u32 = 16;

/// Numerically stable softmax probability of `chosen_idx` over a top-K score slice.
#[must_use]
pub fn topk_softmax_prob(scores: &[f32], chosen_idx: usize) -> f32 {
    let Some(&chosen) = scores.get(chosen_idx) else {
        return 0.0;
    };
    let max_v = scores.iter().copied().fold(scores[0], f32::max);
    let denom: f32 = scores.iter().map(|&s| (s - max_v).exp()).sum();
    if denom.is_finite() && denom > 0.0 {
        (chosen - max_v).exp() / denom
    } else {
        0.0
    }
}

/// Truncates a draft burst at the first position `t >= min_k` where cumulative
/// probability falls below `draft_conf`.
///
/// Always keeps at least `min_k` tokens (clamped to `[1, step_probs.len()]`).
/// `draft_conf <= 0.0` disables truncation.
///
/// # Example
///
/// ```
/// use xedeek_engine::policy::truncate_draft_by_confidence;
///
/// let probs = [0.90f32, 0.80, 0.05, 0.95, 0.95];
/// assert_eq!(truncate_draft_by_confidence(&probs, 0.10, 1), 2);
/// assert_eq!(truncate_draft_by_confidence(&probs, 0.0, 1), 5);
/// ```
#[must_use]
pub fn truncate_draft_by_confidence(step_probs: &[f32], draft_conf: f32, min_k: usize) -> usize {
    if step_probs.is_empty() || draft_conf <= 0.0 {
        return step_probs.len();
    }
    let keep_min = min_k.clamp(1, step_probs.len());
    let mut cum_prob = 1.0f32;
    for (t, &p) in step_probs.iter().enumerate() {
        cum_prob *= p.clamp(0.0, 1.0);
        if t >= keep_min && cum_prob < draft_conf {
            return t;
        }
    }
    step_probs.len()
}

/// Zero-VRAM $O(1)$ 3-gram suffix matcher for chaining free continuation tokens
/// directly onto the tail of a DFlash2 neural draft burst.
#[derive(Clone, Debug, Default)]
pub struct ChainLookupIndex {
    ring: NgramRingIndex<3>,
}

impl ChainLookupIndex {
    /// Allocates a fresh 16,384-token rolling 3-gram ring index.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: NgramRingIndex::new(),
        }
    }

    /// Resets the history and invalidates table slots in $O(1)$ (unless generation wraps).
    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Appends one committed token to the rolling ring and indexes its trailing 3-gram.
    pub fn push(&mut self, tok: i32) {
        self.ring.push(tok);
    }

    /// Matches the trailing suffix of `[committed..., draft_tokens...]` against prior
    /// committed history and writes up to `out_append.len()` continuation tokens.
    ///
    /// Returns the number of tokens written into `out_append`.
    pub fn extend_after_draft(
        &self,
        draft_tokens: &[i32],
        out_append: &mut [i32],
        min_match_len: usize,
    ) -> usize {
        if draft_tokens.is_empty() || out_append.is_empty() {
            return 0;
        }
        let count = self.ring.count();
        let min_ml = min_match_len.max(CHAIN_MIN_GRAM) as u32;
        let total_len = count.saturating_add(draft_tokens.len() as u32);
        if total_len < min_ml || count < min_ml.saturating_add(1) {
            return 0;
        }
        let seq_at = |idx: u32| {
            if idx < count {
                self.ring.at(idx)
            } else {
                draft_tokens[(idx - count) as usize]
            }
        };
        let key = [
            seq_at(total_len - 3),
            seq_at(total_len - 2),
            seq_at(total_len - 1),
        ];
        let Some(best_cand) = self.ring.best_suffix_match(
            key,
            min_ml,
            CHAIN_MAX_CHECK_LEN,
            count,
            0,
            total_len,
            seq_at,
        ) else {
            return 0;
        };
        let out_n = out_append.len().min((count - best_cand) as usize);
        self.ring.copy_from(best_cand, &mut out_append[..out_n])
    }
}
