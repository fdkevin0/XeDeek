//! Configuration, mode parsing, and sliding-window median estimator for [`AdaptiveKController`](super::AdaptiveKController).

use crate::policy::error::PolicyError;
use std::str::FromStr;

/// Adaptive draft-length selection mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveKMode {
    /// Locked at `base_k`.
    Off = 0,
    /// Upshifts after 3 consecutive full accepts; drops immediately on `< base_k` accepts.
    Streak = 1,
    /// Runtime-calibrated utility maximization `E[emitted(k)] / T(k)` with RLS slope.
    Calibrated = 2,
}

impl AdaptiveKMode {
    /// Canonical lowercase CLI mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Streak => "streak",
            Self::Calibrated => "calibrated",
        }
    }
}

impl std::fmt::Display for AdaptiveKMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AdaptiveKMode {
    type Err = PolicyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" => Ok(Self::Off),
            "streak" => Ok(Self::Streak),
            "calibrated" => Ok(Self::Calibrated),
            _ => Err(PolicyError::InvalidAdaptiveKMode(s.to_owned())),
        }
    }
}

/// Zero-allocation fixed-capacity sliding-window median estimator.
#[derive(Clone, Debug)]
pub struct MedianRing<const N: usize> {
    buf: [f64; N],
    head: usize,
    count: usize,
}

impl<const N: usize> Default for MedianRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> MedianRing<N> {
    /// Creates an empty median ring (`N > 0` enforced at compile time).
    #[must_use]
    pub const fn new() -> Self {
        const { assert!(N > 0, "MedianRing capacity must be > 0") };
        Self {
            buf: [0.0; N],
            head: 0,
            count: 0,
        }
    }

    /// Clears all recorded samples.
    pub fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    /// Pushes a positive finite timing sample, ignoring `<= 0` or `NaN`/`Inf`.
    pub fn push(&mut self, val: f64) {
        if !val.is_finite() || val <= 0.0 {
            return;
        }
        self.buf[self.head] = val;
        self.head = (self.head + 1) % N;
        if self.count < N {
            self.count += 1;
        }
    }

    /// Number of valid samples currently retained (`<= N`).
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns `true` if no valid samples have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Exact sliding-window median (`0.0` when empty).
    #[must_use]
    pub fn median(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let mut tmp = self.buf;
        tmp[..self.count].sort_by(f64::total_cmp);
        let mid = self.count / 2;
        if (self.count & 1) != 0 {
            tmp[mid]
        } else {
            f64::midpoint(tmp[mid - 1], tmp[mid])
        }
    }
}

/// Configuration for [`AdaptiveKController`](super::AdaptiveKController).
#[derive(Clone, Debug)]
pub struct AdaptiveKConfig {
    /// Control mode (`Off`, `Streak`, or `Calibrated`).
    pub mode: AdaptiveKMode,
    /// Base neural draft length (`1..=7`).
    pub base_k: usize,
    /// Lowest calibrated bucket (`1..=base_k`).
    pub min_k: usize,
    /// Highest bucket (`base_k..=7`).
    pub max_k: usize,
    /// Relative utility gain required to switch buckets (default `0.03`).
    pub hysteresis: f64,
    /// Minimum neural rounds between bucket switches (default `3`).
    pub cooldown_rounds: usize,
    /// Cold-start geometric acceptance probability prior (default `0.72`).
    pub prior_accept_p: f64,
    /// Prior pseudo-trials for Bayesian smoothing (default `2.0`).
    pub prior_weight: f64,
    /// Optional fixed verify slope override in ms/tok (`< 0.0` uses online RLS estimation).
    pub verify_slope_override: f64,
    /// Optional explicit candidate bucket list (`num_candidate_buckets == 0` uses `{min_k, base_k, max_k}`).
    pub candidate_buckets: [usize; 7],
    /// Number of populated entries in `candidate_buckets`.
    pub num_candidate_buckets: usize,
}

impl AdaptiveKConfig {
    /// Builds the bucket configuration `[4, 5, 7]` capped by `draft_k` and `block_size - 1`.
    #[must_use]
    pub fn for_draft_k(mode: AdaptiveKMode, draft_k: usize, block_size: usize) -> Self {
        let max_k = draft_k.min(block_size.saturating_sub(1)).max(1);
        let mut candidate_buckets = [0usize; 7];
        let mut num_candidate_buckets = 0usize;
        for bk in [4usize, 5, 7] {
            if bk <= max_k {
                candidate_buckets[num_candidate_buckets] = bk;
                num_candidate_buckets += 1;
            }
        }
        Self {
            mode,
            base_k: max_k,
            min_k: 4.min(max_k),
            max_k,
            candidate_buckets,
            num_candidate_buckets,
            ..Self::default()
        }
    }
}

impl Default for AdaptiveKConfig {
    fn default() -> Self {
        Self {
            mode: AdaptiveKMode::Streak,
            base_k: 4,
            min_k: 2,
            max_k: 7,
            hysteresis: 0.03,
            cooldown_rounds: 3,
            prior_accept_p: 0.72,
            prior_weight: 2.0,
            verify_slope_override: -1.0,
            candidate_buckets: [0; 7],
            num_candidate_buckets: 0,
        }
    }
}
