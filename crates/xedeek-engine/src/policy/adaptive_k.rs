//! Online runtime-calibrated adaptive draft-length controller.

use crate::policy::PolicyError;
use std::str::FromStr;

const TIMING_WINDOW: usize = 9;
const ACCEPT_WINDOW: usize = 10;
const DEFAULT_RLS_SLOPE_MS: f64 = 5.0;
const MIN_RLS_SLOPE_MS: f64 = 1.0;
const MAX_RLS_SLOPE_MS: f64 = 15.0;
const MAX_OVERRIDE_SLOPE_MS: f64 = 50.0;
const VERIFY_RLS_LAMBDA: f64 = 0.98;
const HUBER_DELTA_MS: f64 = 10.0;
const VERIFY_STALL_GATE: f64 = 1.75;
const VERIFY_RLS_MIN_SAMPLES: u64 = 6;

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
        (self.head, self.count) = (0, 0);
    }

    /// Pushes a positive finite timing sample, ignoring `<= 0` or `NaN`/`Inf`.
    pub fn push(&mut self, val: f64) {
        if !val.is_finite() || val <= 0.0 {
            return;
        }
        self.buf[self.head] = val;
        self.head = (self.head + 1) % N;
        self.count = (self.count + 1).min(N);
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

/// Configuration for [`AdaptiveKController`].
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
        let (mut candidate_buckets, mut num_candidate_buckets) = ([0usize; 7], 0usize);
        for bk in [4usize, 5, 7].into_iter().filter(|&bk| bk <= max_k) {
            candidate_buckets[num_candidate_buckets] = bk;
            num_candidate_buckets += 1;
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

#[derive(Clone, Debug, Default)]
struct VerifySlopeRls {
    req_m_mean: f64,
    req_v_mean: f64,
    req_v_count: u64,
    rls_sxx: f64,
    rls_sxy: f64,
    rls_samples: u64,
    rls_m_mask: u32,
    override_val: Option<f64>,
}

impl VerifySlopeRls {
    fn new(config_override: f64) -> Self {
        let override_val = (config_override.is_finite() && config_override >= 0.0)
            .then(|| config_override.clamp(0.0, MAX_OVERRIDE_SLOPE_MS));
        Self {
            override_val,
            ..Self::default()
        }
    }

    fn record(&mut self, verify_m: usize, verify_ms: f64) {
        if verify_m == 0 || !verify_ms.is_finite() || verify_ms <= 0.0 {
            return;
        }
        let x = verify_m as f64;
        // Sample 0 initializes the request mean; replace sample 0 if a cold/paging spike drops >50%.
        if self.req_v_count == 0 || (self.req_v_count == 1 && verify_ms < 0.5 * self.req_v_mean) {
            if verify_m < 32 {
                self.rls_m_mask |= 1u32 << (verify_m as u32);
            }
            (self.req_m_mean, self.req_v_mean, self.req_v_count) = (x, verify_ms, 1);
            return;
        }
        let beta_cur = self.slope_ms();
        let dm_prev = x - self.req_m_mean;
        if verify_ms > VERIFY_STALL_GATE * (self.req_v_mean + beta_cur * dm_prev.max(0.0)) {
            return;
        }
        if verify_m < 32 {
            self.rls_m_mask |= 1u32 << (verify_m as u32);
        }
        let dv_prev = verify_ms - self.req_v_mean;
        self.req_v_count += 1;
        let inv_n = 1.0 / (self.req_v_count as f64);
        self.req_m_mean += dm_prev * inv_n;
        self.req_v_mean += dv_prev * inv_n;
        let (dm, dv) = (x - self.req_m_mean, verify_ms - self.req_v_mean);
        if dm_prev.abs() > 1e-9 {
            let resid = dv - beta_cur * dm;
            let dv_huber = if resid.abs() <= HUBER_DELTA_MS {
                dv
            } else {
                beta_cur * dm + resid.clamp(-HUBER_DELTA_MS, HUBER_DELTA_MS)
            };
            self.rls_sxx = VERIFY_RLS_LAMBDA * self.rls_sxx + dm_prev * dm;
            self.rls_sxy = VERIFY_RLS_LAMBDA * self.rls_sxy + dm_prev * dv_huber;
            self.rls_samples += 1;
        }
    }

    fn slope_ms(&self) -> f64 {
        if let Some(ov) = self.override_val {
            return ov;
        }
        if self.rls_samples < VERIFY_RLS_MIN_SAMPLES
            || self.rls_m_mask.count_ones() < 2
            || self.rls_sxx <= 1e-6
        {
            return DEFAULT_RLS_SLOPE_MS;
        }
        let beta1 = self.rls_sxy / self.rls_sxx;
        if beta1.is_finite() {
            beta1.clamp(MIN_RLS_SLOPE_MS, MAX_RLS_SLOPE_MS)
        } else {
            DEFAULT_RLS_SLOPE_MS
        }
    }
}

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
/// assert_eq!(ctrl.select_k(7), 7);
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
    round_ms: [MedianRing<TIMING_WINDOW>; Self::MAX_K + 1],
    verify_ms: [MedianRing<TIMING_WINDOW>; Self::MAX_K + 1],
    last_k: usize,
    k_choice_counts: [u64; 9],
    acc_ring: [usize; ACCEPT_WINDOW],
    trial_ring: [usize; ACCEPT_WINDOW],
    acc_head: usize,
    acc_count: usize,
    rls: VerifySlopeRls,
}

impl AdaptiveKController {
    /// Maximum supported neural draft length.
    pub const MAX_K: usize = 7;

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
            acc_ring: [0; ACCEPT_WINDOW],
            trial_ring: [0; ACCEPT_WINDOW],
            acc_head: 0,
            acc_count: 0,
            rls,
        };
        ctrl.init_buckets();
        ctrl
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
        (
            self.rls.req_m_mean,
            self.rls.req_v_mean,
            self.rls.req_v_count,
        ) = (0.0, 0.0, 0);
        self.k_choice_counts.fill(0);
        for (r, v) in self.round_ms.iter_mut().zip(&mut self.verify_ms) {
            r.reset();
            v.reset();
        }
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

    fn expected_emitted_for_p(k: usize, p: f64) -> f64 {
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
        let acc: f64 = self.acc_ring[..self.acc_count]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let trials: f64 = self.trial_ring[..self.acc_count]
            .iter()
            .map(|&v| v as f64)
            .sum();
        let trial_sum = self.cfg.prior_weight + trials;
        let p_pool = if trial_sum > 0.0 {
            ((self.cfg.prior_accept_p * self.cfg.prior_weight + acc) / trial_sum).clamp(0.0, 1.0)
        } else {
            self.cfg.prior_accept_p
        };
        let prior_e = Self::expected_emitted_for_p(k, p_pool);
        if self.acc_count == 0 {
            return prior_e;
        }
        let sum_e: f64 = self.acc_ring[..self.acc_count]
            .iter()
            .zip(&self.trial_ring[..self.acc_count])
            .map(|(&a, &tr)| {
                Self::expected_emitted_for_p(
                    k,
                    ((a as f64 + p_pool) / (tr as f64 + 1.0)).clamp(0.0, 1.0),
                )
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

    fn estimate_round_ms(&self, k: usize) -> f64 {
        let kc = k.clamp(1, Self::MAX_K);
        let anchor_k =
            if (1..=Self::MAX_K).contains(&self.last_k) && !self.round_ms[self.last_k].is_empty() {
                self.last_k
            } else {
                (1..=Self::MAX_K)
                    .filter(|&b| !self.round_ms[b].is_empty())
                    .max_by(|&a, &b| {
                        self.round_ms[a]
                            .count()
                            .cmp(&self.round_ms[b].count())
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap_or(0)
            };
        if anchor_k == 0 {
            (self.rls_slope_ms() * (kc + 1) as f64).max(0.05)
        } else {
            (self.round_ms[anchor_k].median() + self.rls_slope_ms() * (kc as f64 - anchor_k as f64))
                .max(0.05)
        }
    }

    /// Median total round time (ms) observed for bucket `k`.
    #[must_use]
    pub fn bucket_median_round_ms(&self, k: usize) -> f64 {
        if (1..=Self::MAX_K).contains(&k) {
            self.round_ms[k].median()
        } else {
            0.0
        }
    }

    /// Median verify latency (ms) observed for bucket `k`.
    #[must_use]
    pub(super) fn bucket_median_verify_ms(&self, k: usize) -> f64 {
        if (1..=Self::MAX_K).contains(&k) {
            self.verify_ms[k].median()
        } else {
            0.0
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

    /// Updates state after a neural draft+verify round decoupling `planned_k` from `verified_k`.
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
            AdaptiveKMode::Streak => {
                let base = self.cfg.base_k as i32;
                if self.cur_k == self.cfg.base_k {
                    if all_accepted && planned_k == base {
                        self.high_streak += 1;
                        if self.high_streak >= 3 && self.high_k > self.cfg.base_k {
                            self.cur_k = self.high_k;
                        }
                    } else if accepted < base - 1 {
                        self.high_streak = 0;
                    }
                } else if accepted < base {
                    (self.cur_k, self.high_streak) = (self.cfg.base_k, 0);
                }
            }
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
            (self.cur_k, self.high_streak) = (self.cfg.base_k, 0);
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
        self.acc_head = (self.acc_head + 1) % ACCEPT_WINDOW;
        self.acc_count = (self.acc_count + 1).min(ACCEPT_WINDOW);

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
            let t_ms = self.estimate_round_ms(bk);
            let u = if t_ms <= 0.0 {
                0.0
            } else {
                self.expected_emitted(bk) / t_ms
            };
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
}
