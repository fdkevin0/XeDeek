//! DFlash2 draft confidence pruning and zero-VRAM 3-gram tail chaining.

use crate::policy::ngram_ring::{NgramRingIndex, NGRAM_RING_CAP};

/// Maximum history and hash table capacity for [`ChainLookupIndex`].
pub const CHAIN_HIST_CAP: usize = NGRAM_RING_CAP;
const CHAIN_MIN_GRAM: usize = 3;
/// Default minimum suffix match length for [`ChainLookupIndex::extend_after_draft`].
pub const CHAIN_DEFAULT_MIN_MATCH_LEN: usize = 5;
const CHAIN_MAX_CHECK_LEN: usize = 16;

/// Numerically stable softmax probability of `chosen_idx` over a top-K score slice.
#[must_use]
pub fn topk_softmax_prob(scores: &[f32], chosen_idx: usize) -> f32 {
    if scores.is_empty() || chosen_idx >= scores.len() {
        return 0.0;
    }
    let mut max_v = scores[0];
    for &s in &scores[1..] {
        if s > max_v {
            max_v = s;
        }
    }
    let mut denom = 0.0f32;
    for &s in scores {
        denom += (s - max_v).exp();
    }
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    (scores[chosen_idx] - max_v).exp() / denom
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
    if step_probs.is_empty() {
        return 0;
    }
    if draft_conf <= 0.0 {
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

        let seq_at = |idx: u32| -> i32 {
            if idx < count {
                self.ring.at(idx)
            } else {
                draft_tokens[(idx - count) as usize]
            }
        };

        let Some(candidates) = self.ring.lookup_candidates([
            seq_at(total_len - 3),
            seq_at(total_len - 2),
            seq_at(total_len - 1),
        ]) else {
            return 0;
        };

        let win_lo = count.saturating_sub(CHAIN_HIST_CAP as u32);
        let mut best_cand = 0u32;
        let mut best_ml = 0u32;

        for &cand in candidates {
            if cand == 0 || cand >= count {
                continue;
            }
            if cand < min_ml || (cand - min_ml) < win_lo {
                continue;
            }
            let max_check = (CHAIN_MAX_CHECK_LEN as u32)
                .min(cand - win_lo)
                .min(total_len - win_lo);
            let mut ml = 0u32;
            while ml < max_check && self.ring.at(cand - 1 - ml) == seq_at(total_len - 1 - ml) {
                ml += 1;
            }
            if ml >= min_ml && ml > best_ml {
                best_ml = ml;
                best_cand = cand;
                if ml >= CHAIN_MAX_CHECK_LEN as u32 {
                    break;
                }
            }
        }

        if best_cand == 0 {
            return 0;
        }
        let avail = (count - best_cand) as usize;
        let out_n = out_append.len().min(avail);
        for (j, dst) in out_append[..out_n].iter_mut().enumerate() {
            *dst = self.ring.at(best_cand + j as u32);
        }
        out_n
    }
}
