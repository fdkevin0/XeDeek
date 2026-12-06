//! Recent prompt token-sequence LRU tracker for prefix-cache LCP forensics.

use std::collections::VecDeque;
use std::sync::Mutex;

pub use xedeek_core::fnv1a_32;

/// Longest common prefix comparison result from [`RecentPromptTracker`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LcpResult {
    /// Length in tokens of the longest shared prefix with any recent prompt.
    pub best_lcp: usize,
    /// First diverging token index (`None` when an exact match was found or empty history).
    pub first_diff_pos: Option<usize>,
    /// `true` if the tracker already held at least one prior prompt.
    pub had_history: bool,
    /// Number of client-dropped prefix tokens detected via sliding-window match.
    pub sliding_window_dropped_toks: Option<usize>,
}

/// Thread-safe 16-entry LRU tracker computing exact LCP & sliding-window
/// divergence across recent prompt token sequences.
///
/// # Example
///
/// ```
/// use xedeek_runtime::telemetry::RecentPromptTracker;
///
/// let tracker = RecentPromptTracker::new();
/// let r1 = tracker.match_and_record(&[10, 20, 30, 40], 0);
/// assert!(!r1.had_history);
/// let r2 = tracker.match_and_record(&[10, 20, 99, 40], 0);
/// assert_eq!(r2.best_lcp, 2);
/// assert_eq!(r2.first_diff_pos, Some(2));
/// ```
#[derive(Debug, Default)]
pub struct RecentPromptTracker {
    prompts: Mutex<VecDeque<Vec<i32>>>,
}

impl RecentPromptTracker {
    /// Maximum number of recent prompts retained in the LRU.
    pub const MAX_ENTRIES: usize = 16;
    /// Minimum contiguous slice length required to detect client sliding-window trimming.
    pub const SLIDING_WINDOW_MIN_MATCH: usize = 256;

    /// Creates a new empty [`RecentPromptTracker`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compares `prompt` against recent history and records it into the LRU.
    #[must_use]
    pub fn match_and_record(&self, prompt: &[i32], sys_len: usize) -> LcpResult {
        let mut guard = self
            .prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut res = LcpResult::default();

        if !guard.is_empty() {
            res.had_history = true;
            let mut best_lcp = 0usize;
            let mut best_exact = false;
            let mut initialized = false;

            for prev in guard.iter() {
                let lcp = prompt
                    .iter()
                    .zip(prev.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let exact = lcp == prompt.len() && lcp == prev.len();
                if !initialized || lcp > best_lcp || (lcp == best_lcp && exact && !best_exact) {
                    initialized = true;
                    best_lcp = lcp;
                    best_exact = exact;
                }
            }
            res.best_lcp = best_lcp;
            if !best_exact {
                res.first_diff_pos = Some(best_lcp);
            }

            let check_sliding = best_lcp < 64 || (sys_len > 0 && best_lcp <= sys_len + 3);
            let q_start = if sys_len > 0 && sys_len <= best_lcp {
                sys_len
            } else {
                0
            };
            if check_sliding && prompt.len() >= q_start + Self::SLIDING_WINDOW_MIN_MATCH {
                let needle = &prompt[q_start..q_start + Self::SLIDING_WINDOW_MIN_MATCH];
                for prev in guard.iter().rev() {
                    if prev.len() <= q_start + Self::SLIDING_WINDOW_MIN_MATCH {
                        continue;
                    }
                    let hay = &prev[q_start + 1..];
                    if let Some(pos) = hay.windows(needle.len()).position(|w| w == needle) {
                        res.sliding_window_dropped_toks = Some((q_start + 1 + pos) - q_start);
                        break;
                    }
                }
            }
        }

        if !prompt.is_empty() {
            if let Some(pos) = guard.iter().position(|p| p.as_slice() == prompt) {
                guard.remove(pos);
            }
            if guard.len() >= Self::MAX_ENTRIES {
                guard.pop_front();
            }
            guard.push_back(prompt.to_vec());
        }
        res
    }

    /// Returns the number of prompts currently retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` if no prompts are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
