//! Zero-VRAM $O(1)$ 4-gram suffix Prompt-Lookup drafter (~480 KiB host RAM).

use crate::policy::ngram_ring::{NgramRingIndex, NGRAM_RING_CAP};

/// Rolling history capacity for [`PromptLookupIndex`].
pub const PROMPT_LOOKUP_HIST_CAP: usize = NGRAM_RING_CAP;
const PROMPT_MIN_MATCH_LEN: u32 = 8;
const PROMPT_MAX_CHECK_LEN: u32 = 24;

/// Zero-VRAM $O(1)$ suffix 4-gram Prompt-Lookup drafter.
///
/// Indexes every 4-gram in a 16,384-token rolling ring with a 4-way recency
/// hash table. On an exact `>= 8` token suffix match, proposes up to 7
/// continuation tokens at ~0 ms draft cost.
#[derive(Clone, Debug, Default)]
pub struct PromptLookupIndex {
    ring: NgramRingIndex<4>,
}

impl PromptLookupIndex {
    /// Allocates a new 16,384-token rolling 4-gram lookup table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: NgramRingIndex::new(),
        }
    }

    /// Resets the rolling history and invalidates hash entries in $O(1)$.
    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Appends `tok` to the rolling ring and indexes its trailing 4-gram.
    pub fn push(&mut self, tok: i32) {
        self.ring.push(tok);
    }

    /// Returns bucketed draft length in `{bucket_k, 7}` (or `remaining` on tail), or `0` on miss.
    pub fn match_draft(&self, bucket_k: usize, remaining: usize, out_drafts: &mut [i32]) -> usize {
        let n = self.ring.count();
        if remaining < 2 || n < PROMPT_MIN_MATCH_LEN + 2 || out_drafts.is_empty() {
            return 0;
        }
        let min_need = bucket_k.min(remaining);
        let key = [
            self.ring.at(n - 4),
            self.ring.at(n - 3),
            self.ring.at(n - 2),
            self.ring.at(n - 1),
        ];
        let Some(best_cand) = self.ring.best_suffix_match(
            key,
            PROMPT_MIN_MATCH_LEN,
            PROMPT_MAX_CHECK_LEN,
            n - 1,
            min_need,
            n,
            |i| self.ring.at(i),
        ) else {
            return 0;
        };
        let avail = (n - 1 - best_cand) as usize;
        let out_k = if avail >= 7 && remaining >= 7 {
            7
        } else if avail >= min_need {
            min_need
        } else {
            return 0;
        };
        let write_n = out_k.min(out_drafts.len());
        self.ring.copy_from(best_cand, &mut out_drafts[..write_n])
    }
}
