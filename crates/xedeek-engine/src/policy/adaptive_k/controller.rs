//! Online runtime-calibrated adaptive draft-length controller (`AdaptiveKController`).

use crate::policy::adaptive_k::config::{AdaptiveKConfig, AdaptiveKMode, MedianRing};
use crate::policy::adaptive_k::rls::{
    VerifySlopeRls, DEFAULT_RLS_SLOPE_MS, HUBER_DELTA_MS, MAX_OVERRIDE_SLOPE_MS, MAX_RLS_SLOPE_MS,
    MIN_RLS_SLOPE_MS, VERIFY_RLS_LAMBDA, VERIFY_RLS_MIN_SAMPLES, VERIFY_STALL_GATE,
};

/// Online runtime-calibrated adaptive draft-length controller.
///
/// # Example
///
/// ```
/// use xedeek_engine::policy::{AdaptiveKConfig, AdaptiveKController, AdaptiveKMode};
///
/// let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
///     mode: AdaptiveKMode::Streak,
///     base_k: 4,
///     ..Default::default()
/// });
/// for _ in 0..3 {
///     ctrl.observe_neural_round(4, 4, 0.0, 25.0, true);
/// }
/// assert_eq!(ctrl.current_k(), 7);
/// ```
#[derive(Clone, Debug)]
pub struct AdaptiveKController {
    cfg: AdaptiveKConfig,
    buckets: [usize; Self::MAX_K],
    num_buckets: usize,
    cur_k: usize,
    high_k: usize,
    high_streak: usize,
    cooldown: usize,
    round_ms: [MedianRing<{ Self::TIMING_WINDOW }>; Self::MAX_K + 1],
    verify_ms: [MedianRing<{ Self::TIMING_WINDOW }>; Self::MAX_K + 1],
    last_k: usize,
    k_choice_counts: [u64; 9],
    acc_ring: [usize; Self::ACCEPT_WINDOW],
    trial_ring: [usize; Self::ACCEPT_WINDOW],
    acc_head: usize,
    acc_count: usize,
    rls: VerifySlopeRls,
}

impl AdaptiveKController {
    /// Maximum supported neural draft length.
    pub const MAX_K: usize = 7;
    /// Sliding median timing window length.
    pub const TIMING_WINDOW: usize = 9;
    /// Empirical acceptance ring window length.
    pub const ACCEPT_WINDOW: usize = 10;
    /// Cold-start marginal verify slope prior (ms/tok).
    pub const DEFAULT_RLS_SLOPE_MS: f64 = DEFAULT_RLS_SLOPE_MS;
    /// Lower clamp on live RLS verify slope (ms/tok).
    pub const MIN_RLS_SLOPE_MS: f64 = MIN_RLS_SLOPE_MS;
    /// Upper clamp on live RLS verify slope (ms/tok).
    pub const MAX_RLS_SLOPE_MS: f64 = MAX_RLS_SLOPE_MS;
    /// Upper clamp on explicit slope overrides (ms/tok).
    pub const MAX_OVERRIDE_SLOPE_MS: f64 = MAX_OVERRIDE_SLOPE_MS;
    /// Exponential forgetting factor for within-request RLS.
    pub const VERIFY_RLS_LAMBDA: f64 = VERIFY_RLS_LAMBDA;
    /// Huber residual clamp (ms) bounding single-round leverage.
    pub const HUBER_DELTA_MS: f64 = HUBER_DELTA_MS;
    /// Stall rejection multiplier (`verify_ms > 1.75 * predicted`).
    pub const VERIFY_STALL_GATE: f64 = VERIFY_STALL_GATE;
    /// Minimum centered updates before trusting live RLS slope.
    pub const VERIFY_RLS_MIN_SAMPLES: u64 = VERIFY_RLS_MIN_SAMPLES;

    /// Constructs a new controller from explicit `cfg`.
    #[must_use]
    pub fn new(mut cfg: AdaptiveKConfig) -> Self {
        cfg.base_k = cfg.base_k.clamp(1, Self::MAX_K);
        cfg.min_k = cfg.min_k.clamp(1, cfg.base_k);
        cfg.max_k = cfg.max_k.clamp(cfg.base_k, Self::MAX_K);
        cfg.hysteresis = cfg.hysteresis.max(0.0);
        cfg.prior_accept_p = cfg.prior_accept_p.clamp(0.0, 1.0);
        cfg.prior_weight = cfg.prior_weight.max(0.0);
        let high_k = if cfg.base_k >= 3 && cfg.base_k < cfg.max_k {
            cfg.max_k
        } else {
            cfg.base_k
        };
        let rls = VerifySlopeRls::new(cfg.verify_slope_override);
        let mut ctrl = Self {
            cur_k: cfg.base_k,
            high_k,
            cfg,
            buckets: [0; Self::MAX_K],
            num_buckets: 1,
            high_streak: 0,
            cooldown: 0,
            round_ms: core::array::from_fn(|_| MedianRing::new()),
            verify_ms: core::array::from_fn(|_| MedianRing::new()),
            last_k: 0,
            k_choice_counts: [0; 9],
            acc_ring: [0; Self::ACCEPT_WINDOW],
            trial_ring: [0; Self::ACCEPT_WINDOW],
            acc_head: 0,
            acc_count: 0,
            rls,
        };
        ctrl.init_buckets();
        ctrl.reset();
        ctrl
    }

    /// Resets both per-request state and cross-request RLS accumulator.
    pub fn reset(&mut self) {
        self.reset_for_request();
        self.rls.reset_all();
    }

    /// Resets per-request state while preserving the cross-request centered RLS slope `beta1`.
    pub fn reset_for_request(&mut self) {
        self.cur_k = self.cfg.base_k;
        (
            self.high_streak,
            self.cooldown,
            self.acc_head,
            self.acc_count,
            self.last_k,
        ) = (0, 0, 0, 0, 0);
        self.rls.reset_request();
        self.k_choice_counts.fill(0);
        for (r, v) in self.round_ms.iter_mut().zip(&mut self.verify_ms) {
            r.reset();
            v.reset();
        }
    }

    /// Updates within-request Huber-clamped centered 1D forgetting RLS (`lambda = 0.98`).
    pub fn record_verify_timing(&mut self, verify_m: usize, verify_ms: f64) {
        self.rls.record(verify_m, verify_ms);
    }

    /// Number of centered RLS updates recorded.
    #[must_use]
    pub const fn verify_rls_samples(&self) -> u64 {
        self.rls.samples()
    }
    /// Returns `true` when RLS has enough samples and distinct `M` values to override the prior.
    #[must_use]
    pub fn verify_rls_ready(&self) -> bool {
        self.rls.ready()
    }
    /// Marginal verify latency slope in ms/tok.
    #[must_use]
    pub fn rls_slope_ms(&self) -> f64 {
        self.rls.slope_ms()
    }
    /// Histogram of proposed `k` values (`0..=8`) for the current request.
    #[must_use]
    pub const fn k_choice_counts(&self) -> &[u64; 9] {
        &self.k_choice_counts
    }
    /// Active mode.
    #[must_use]
    pub const fn mode(&self) -> AdaptiveKMode {
        self.cfg.mode
    }
    /// Configured base `k`.
    #[must_use]
    pub const fn base_k(&self) -> usize {
        self.cfg.base_k
    }
    /// Configured high `k` for `Streak` mode.
    #[must_use]
    pub const fn high_k(&self) -> usize {
        self.high_k
    }
    /// Currently active draft bucket `k`.
    #[must_use]
    pub const fn current_k(&self) -> usize {
        self.cur_k
    }
    /// Remaining cooldown rounds before the next calibrated switch.
    #[must_use]
    pub const fn cooldown_remaining(&self) -> usize {
        self.cooldown
    }
    /// Number of active candidate buckets.
    #[must_use]
    pub const fn num_buckets(&self) -> usize {
        self.num_buckets
    }
    /// Returns candidate bucket at index `idx`, or `0` if `idx >= self.num_buckets`.
    #[must_use]
    pub const fn bucket(&self, idx: usize) -> usize {
        if idx < self.num_buckets {
            self.buckets[idx]
        } else {
            0
        }
    }
    /// Returns `true` if `k` is in the active bucket set.
    #[must_use]
    pub fn is_cached_bucket(&self, k: usize) -> bool {
        self.buckets[..self.num_buckets].contains(&k)
    }

    /// Draft length to run on this round, clamped to `max_rem` with tail fallback to `base_k`.
    #[must_use]
    pub fn select_k(&self, max_rem: usize) -> usize {
        let bucket_k = if self.cur_k > self.cfg.base_k && max_rem < self.cur_k {
            self.cfg.base_k
        } else {
            self.cur_k
        };
        bucket_k.min(max_rem).max(1)
    }

    /// Closed-form geometric expected emitted tokens `1 + p + ... + p^k`.
    #[must_use]
    pub fn expected_emitted_for_p(k: usize, p: f64) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let pc = p.clamp(0.0, 1.0);
        if pc >= 0.999_999 {
            (k + 1) as f64
        } else {
            (1.0 - pc.powi((k + 1) as i32)) / (1.0 - pc)
        }
    }

    /// Jensen-unbiased empirical `E[emitted(k)]` averaged over recent rounds.
    #[must_use]
    pub fn expected_emitted(&self, k: usize) -> f64 {
        let p_pool = self.estimated_accept_prob();
        let prior_e = Self::expected_emitted_for_p(k, p_pool);
        if self.acc_count == 0 {
            return prior_e;
        }
        let sum_e: f64 = self.acc_ring[..self.acc_count]
            .iter()
            .zip(&self.trial_ring[..self.acc_count])
            .map(|(&a, &tr)| {
                let p_i = ((a as f64 + p_pool) / (tr as f64 + 1.0)).clamp(0.0, 1.0);
                Self::expected_emitted_for_p(k, p_i)
            })
            .sum();
        let emp_e = sum_e / (self.acc_count as f64);
        if self.acc_count < 4 {
            let w = (self.acc_count as f64) / 4.0;
            w * emp_e + (1.0 - w) * prior_e
        } else {
            emp_e
        }
    }

    /// Bayesian-smoothed geometric MLE for per-token acceptance probability `p`.
    #[must_use]
    pub fn estimated_accept_prob(&self) -> f64 {
        let acc: f64 = self.acc_ring[..self.acc_count]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let trials: f64 = self.trial_ring[..self.acc_count]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let trial_sum = self.cfg.prior_weight + trials;
        if trial_sum > 0.0 {
            ((self.cfg.prior_accept_p * self.cfg.prior_weight + acc) / trial_sum).clamp(0.0, 1.0)
        } else {
            self.cfg.prior_accept_p
        }
    }

    /// Per-request anchored linear round time estimate `T(k)`.
    #[must_use]
    pub fn estimate_round_ms(&self, k: usize) -> f64 {
        let kc = k.clamp(1, Self::MAX_K);
        let anchor_k = self.find_anchor_bucket();
        if anchor_k == 0 {
            return (self.rls_slope_ms() * (kc + 1) as f64).max(0.05);
        }
        (self.round_ms[anchor_k].median() + self.rls_slope_ms() * (kc as f64 - anchor_k as f64))
            .max(0.05)
    }

    /// Median total round time (ms) observed for bucket `k`.
    #[must_use]
    pub fn bucket_median_round_ms(&self, k: usize) -> f64 {
        bucket_median(&self.round_ms, k)
    }

    /// Median verify latency (ms) observed for bucket `k`.
    #[must_use]
    pub fn bucket_median_verify_ms(&self, k: usize) -> f64 {
        bucket_median(&self.verify_ms, k)
    }

    /// Predicted throughput utility (emitted tokens / ms) for candidate bucket `k`.
    #[must_use]
    pub fn utility(&self, k: usize) -> f64 {
        let t_ms = self.estimate_round_ms(k);
        if t_ms <= 0.0 {
            0.0
        } else {
            self.expected_emitted(k) / t_ms
        }
    }

    /// Updates state after a neural draft+verify round (`proposed_k < 0` or `> 8` ignored in histogram).
    pub fn observe_neural_round(
        &mut self,
        proposed_k: i32,
        accepted: i32,
        draft_ms: f64,
        verify_ms: f64,
        all_accepted: bool,
    ) {
        self.observe_neural_round_budgeted(
            proposed_k,
            proposed_k,
            accepted,
            draft_ms,
            verify_ms,
            all_accepted,
        );
    }

    /// Updates state after a neural draft+verify round while decoupling the planned draft
    /// budget (`planned_k`) from the post-truncation/post-chain verified burst (`verified_k`).
    pub fn observe_neural_round_budgeted(
        &mut self,
        planned_k: i32,
        verified_k: i32,
        accepted: i32,
        draft_ms: f64,
        verify_ms: f64,
        all_accepted: bool,
    ) {
        if (0..=8).contains(&planned_k) {
            self.k_choice_counts[planned_k as usize] += 1;
        }
        match self.cfg.mode {
            AdaptiveKMode::Off => {}
            AdaptiveKMode::Streak => self.observe_streak(planned_k, accepted, all_accepted),
            AdaptiveKMode::Calibrated => {
                self.observe_calibrated_budgeted(
                    planned_k, verified_k, accepted, draft_ms, verify_ms,
                );
            }
        }
    }

    /// Updates streak state after a prompt-lookup draft round.
    pub fn observe_lookup_round(&mut self, accepted: usize) {
        if self.cfg.mode != AdaptiveKMode::Streak {
            return;
        }
        if accepted >= self.cfg.base_k {
            self.high_streak = (self.high_streak + 1).min(3);
        } else if accepted == 0 {
            self.cur_k = self.cfg.base_k;
            self.high_streak = 0;
        }
    }

    fn observe_streak(&mut self, proposed_k: i32, accepted: i32, all_accepted: bool) {
        let base = self.cfg.base_k as i32;
        if self.cur_k == self.cfg.base_k {
            if all_accepted && proposed_k == base {
                self.high_streak += 1;
                if self.high_streak >= 3 && self.high_k > self.cfg.base_k {
                    self.cur_k = self.high_k;
                }
            } else if accepted < base - 1 {
                self.high_streak = 0;
            }
        } else if accepted < base {
            self.cur_k = self.cfg.base_k;
            self.high_streak = 0;
        }
    }

    fn observe_calibrated_budgeted(
        &mut self,
        planned_k: i32,
        verified_k: i32,
        accepted: i32,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        let pk = planned_k.clamp(1, Self::MAX_K as i32) as usize;
        let vk = verified_k.clamp(1, Self::MAX_K as i32) as usize;
        let acc = accepted.clamp(0, vk as i32) as usize;
        self.acc_ring[self.acc_head] = acc;
        self.trial_ring[self.acc_head] = (acc + 1).min(vk);
        self.acc_head = (self.acc_head + 1) % Self::ACCEPT_WINDOW;
        self.acc_count = (self.acc_count + 1).min(Self::ACCEPT_WINDOW);

        if verify_ms > 0.0 && verify_ms.is_finite() && verified_k > 0 {
            self.rls.record((verified_k as usize) + 1, verify_ms);
        }
        let total_ms = draft_ms.max(0.0) + verify_ms.max(0.0);
        if verified_k == planned_k && total_ms > 0.0 && total_ms.is_finite() {
            self.round_ms[pk].push(total_ms);
            if verify_ms > 0.0 && verify_ms.is_finite() {
                self.verify_ms[pk].push(verify_ms);
            }
            self.last_k = pk;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        if self.num_buckets <= 1 {
            return;
        }
        let (mut best_k, mut cur_util, mut best_util) = (self.cur_k, 0.0, -1.0);
        for &bk in &self.buckets[..self.num_buckets] {
            let u = self.utility(bk);
            if bk == self.cur_k {
                cur_util = u;
            }
            if u > best_util {
                (best_util, best_k) = (u, bk);
            }
        }
        if best_k != self.cur_k && best_util > cur_util * (1.0 + self.cfg.hysteresis) {
            self.cur_k = best_k;
            self.cooldown = self.cfg.cooldown_rounds;
        }
    }

    fn init_buckets(&mut self) {
        self.num_buckets = 0;
        let mut add = |k: usize| {
            if !self.buckets[..self.num_buckets].contains(&k) && self.num_buckets < Self::MAX_K {
                self.buckets[self.num_buckets] = k;
                self.num_buckets += 1;
            }
        };
        match self.cfg.mode {
            AdaptiveKMode::Off => add(self.cfg.base_k),
            AdaptiveKMode::Streak => {
                add(self.cfg.base_k);
                add(self.high_k);
            }
            AdaptiveKMode::Calibrated if self.cfg.num_candidate_buckets > 0 => {
                for &bk in
                    &self.cfg.candidate_buckets[..self.cfg.num_candidate_buckets.min(Self::MAX_K)]
                {
                    add(bk.clamp(self.cfg.min_k, self.cfg.max_k));
                }
                add(self.cfg.base_k);
            }
            AdaptiveKMode::Calibrated => {
                add(self.cfg.min_k);
                add(self.cfg.base_k);
                add(self.cfg.max_k);
            }
        }
        self.buckets[..self.num_buckets].sort_unstable();
    }

    fn find_anchor_bucket(&self) -> usize {
        if (1..=Self::MAX_K).contains(&self.last_k) && !self.round_ms[self.last_k].is_empty() {
            return self.last_k;
        }
        (1..=Self::MAX_K)
            .filter(|&k| !self.round_ms[k].is_empty())
            .max_by(|&a, &b| {
                self.round_ms[a]
                    .count()
                    .cmp(&self.round_ms[b].count())
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0)
    }
}

#[inline]
fn bucket_median(
    rings: &[MedianRing<{ AdaptiveKController::TIMING_WINDOW }>; AdaptiveKController::MAX_K + 1],
    k: usize,
) -> f64 {
    if (1..=AdaptiveKController::MAX_K).contains(&k) {
        rings[k].median()
    } else {
        0.0
    }
}
