//! Runtime acceptance-rate + measured-ITL feedback gate complementing static
//! [`crate::policy::spec_roofline`] gating.
//!
//! Tracks rolling speculative acceptance rate, per-`K` round latency EMAs `t(k)`, and per-token
//! latency (`ITL = round_ms / emitted`) against the measured (or explicitly seeded) pure
//! autoregressive baseline `M=1` ITL `v(0)`:
//! - Computes the dynamic feasible draft floor `k_min_viable = min { k in min_k..=max_k | t(k)/(k+1) < v(0)/trip_speedup_threshold }`
//!   so cliff latency curves never step down or re-probe into mathematically losing `K` values.
//! - Dynamically shrinks draft length `K` across viable values when speculative efficiency degrades.
//! - Circuit-breaks back to ordinary `M=1` decode when net throughput drops below the baseline
//!   (or after consecutive zero-acceptance rounds), measuring live baseline ITL during cooldown.
//! - Periodically re-probes at `k_min_viable` with exponential backoff and cleanly disables
//!   speculation when no `K` is viable or after repeated failed probes.

use crate::policy::spec_roofline::SpecRooflineVerdict;

const MAX_WINDOW: usize = 16;
const MAX_SPEC_K: usize = 7;
const STALL_OUTLIER_MULT: f64 = 3.0;
const BASELINE_EMA_ALPHA: f64 = 0.20;
const ROUND_EMA_ALPHA: f64 = 0.20;
const MAX_BACKOFF_STEPS: usize = 256;

/// Configuration for [`SpecRuntimeGate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecRuntimeGateConfig {
    /// Maximum speculative draft length (`1..=7`).
    pub max_k: usize,
    /// Minimum speculative draft length before circuit-breaking to ordinary decode (`1..=max_k`).
    pub min_k: usize,
    /// Optional pure `M=1` decode ITL prior (ms/tok), typically seeded from `SpecRooflineVerdict`.
    pub baseline_itl_ms: Option<f64>,
    /// Rolling window size in speculative rounds (`2..=16`, default `8`).
    pub window_size: usize,
    /// Minimum speculative rounds after a state/K change before shrinking or tripping (default `4`).
    pub min_warmup_rounds: usize,
    /// Shrink `K` when rolling speedup falls below this threshold while `K > min_k` (default `1.05`).
    pub shrink_speedup_threshold: f64,
    /// Circuit-break to ordinary decode when rolling speedup falls below this threshold (default `0.98`).
    pub trip_speedup_threshold: f64,
    /// Grow `K` back toward `max_k` when rolling speedup exceeds this threshold (default `1.20`).
    pub recover_speedup_threshold: f64,
    /// Consecutive zero-acceptance rounds that trigger an immediate circuit break (default `6`).
    pub consec_zero_trip: u32,
    /// Ordinary `M=1` decode steps to wait before re-probing (`0` disables permanently on first trip).
    pub cooldown_steps: usize,
    /// Failed re-probes before cleanly disabling speculation for the remainder of the request.
    pub max_reprobe_failures: u32,
}

impl Default for SpecRuntimeGateConfig {
    fn default() -> Self {
        Self {
            max_k: 4,
            min_k: 1,
            baseline_itl_ms: None,
            window_size: 8,
            min_warmup_rounds: 4,
            shrink_speedup_threshold: 1.05,
            trip_speedup_threshold: 0.98,
            recover_speedup_threshold: 1.20,
            consec_zero_trip: 6,
            cooldown_steps: 16,
            max_reprobe_failures: 2,
        }
    }
}

/// Operating state of [`SpecRuntimeGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecGateState {
    /// Speculation is active with dynamic draft cap `max_k`.
    Active {
        /// Current upper bound on drafted tokens (`min_k..=cfg.max_k`).
        max_k: usize,
    },
    /// Circuit breaker tripped; running ordinary `M=1` decode during cooldown.
    CircuitOpen {
        /// Ordinary decode steps remaining before the next re-probe.
        remaining_cooldown: usize,
        /// Number of failed re-probes observed so far.
        reprobe_failures: u32,
    },
    /// Issuing a single minimal-cost (`min_k`) re-probe round to test if acceptance recovered.
    Reprobe {
        /// Number of prior failed re-probes.
        reprobe_failures: u32,
    },
    /// Cleanly disabled for the remainder of the request.
    Disabled,
}

/// Per-round execution plan returned by [`SpecRuntimeGate::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecGatePlan {
    /// Proceed with speculative drafting capped at `max_k`.
    Draft {
        /// Maximum number of candidate tokens to draft on this round (`>= 1`).
        max_k: usize,
        /// `true` when this round is a post-cooldown re-probe.
        is_probe: bool,
    },
    /// Bypass drafting and execute ordinary `M=1` target decode.
    BypassToOrdinary,
}

#[derive(Debug, Clone, Copy, Default)]
struct RoundSample {
    proposed_k: usize,
    accepted: usize,
    emitted: usize,
    round_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct RoundTimingEma {
    hat_ms: Option<f64>,
    samples: u64,
}

impl RoundTimingEma {
    fn seed(&mut self, prior_ms: f64) {
        if prior_ms.is_finite() && prior_ms > 0.0 && self.samples == 0 {
            self.hat_ms = Some(prior_ms);
        }
    }

    fn observe(&mut self, sample_ms: f64) {
        if !sample_ms.is_finite() || sample_ms <= 0.0 {
            return;
        }
        match (self.hat_ms, self.samples) {
            (_, 0) => {
                // First live measurement replaces any static prior directly.
                self.hat_ms = Some(sample_ms);
                self.samples = 1;
            }
            (Some(cur), 1) if sample_ms < 0.6 * cur => {
                self.hat_ms = Some(sample_ms);
            }
            (Some(cur), n) => {
                if n >= 2 && sample_ms > cur * STALL_OUTLIER_MULT {
                    return;
                }
                let alpha = (2.0 / (n as f64 + 2.0)).max(ROUND_EMA_ALPHA);
                self.hat_ms = Some((1.0 - alpha) * cur + alpha * sample_ms);
                self.samples = n.saturating_add(1);
            }
            (None, _) => {
                self.hat_ms = Some(sample_ms);
                self.samples = 1;
            }
        }
    }

    fn ms(&self) -> Option<f64> {
        self.hat_ms.filter(|v| v.is_finite() && *v > 0.0)
    }
}

/// Online rolling acceptance-rate and measured-ITL feedback gate for speculative decoding.
#[derive(Debug, Clone)]
pub struct SpecRuntimeGate {
    cfg: SpecRuntimeGateConfig,
    state: SpecGateState,
    ring: [RoundSample; MAX_WINDOW],
    ring_head: usize,
    ring_len: usize,
    rounds_since_change: usize,
    consec_zero: u32,
    measured_base_itl_ms: Option<f64>,
    measured_base_samples: u64,
    round_ms_by_k: [RoundTimingEma; MAX_SPEC_K + 1],
}

impl SpecRuntimeGate {
    /// Creates a new feedback gate from `cfg`.
    #[must_use]
    pub fn new(mut cfg: SpecRuntimeGateConfig) -> Self {
        cfg.max_k = cfg.max_k.clamp(1, MAX_SPEC_K);
        cfg.min_k = cfg.min_k.clamp(1, cfg.max_k);
        cfg.window_size = cfg.window_size.clamp(2, MAX_WINDOW);
        cfg.min_warmup_rounds = cfg.min_warmup_rounds.max(1);
        cfg.baseline_itl_ms = cfg.baseline_itl_ms.filter(|v| v.is_finite() && *v > 0.0);
        cfg.trip_speedup_threshold = if cfg.trip_speedup_threshold.is_finite() {
            cfg.trip_speedup_threshold.clamp(0.50, 1.50)
        } else {
            0.98
        };
        cfg.shrink_speedup_threshold = if cfg.shrink_speedup_threshold.is_finite() {
            cfg.shrink_speedup_threshold
                .max(cfg.trip_speedup_threshold)
                .min(2.0)
        } else {
            1.05
        };
        cfg.recover_speedup_threshold = if cfg.recover_speedup_threshold.is_finite() {
            cfg.recover_speedup_threshold
                .max(cfg.shrink_speedup_threshold + 0.05)
                .min(3.0)
        } else {
            1.20
        };
        Self {
            state: SpecGateState::Active { max_k: cfg.max_k },
            cfg,
            ring: [RoundSample::default(); MAX_WINDOW],
            ring_head: 0,
            ring_len: 0,
            rounds_since_change: 0,
            consec_zero: 0,
            measured_base_itl_ms: cfg.baseline_itl_ms,
            measured_base_samples: 0,
            round_ms_by_k: [RoundTimingEma::default(); MAX_SPEC_K + 1],
        }
    }

    /// Seeds a [`SpecRuntimeGate`] directly from a static [`SpecRooflineVerdict`].
    #[must_use]
    pub fn from_roofline(verdict: SpecRooflineVerdict, max_k: usize) -> Self {
        let target_step_ms = match verdict {
            SpecRooflineVerdict::Allow { target_step_ms, .. }
            | SpecRooflineVerdict::Skip { target_step_ms, .. } => target_step_ms,
        };
        Self::new(SpecRuntimeGateConfig {
            max_k,
            baseline_itl_ms: Some(target_step_ms),
            ..SpecRuntimeGateConfig::default()
        })
    }

    /// Resets per-request acceptance and circuit-breaker state while preserving learned hardware
    /// baseline ITL `v(0)` and per-`K` round latency EMAs `t(k)`.
    pub fn reset_for_request(&mut self) {
        self.clear_window();
        self.rounds_since_change = 0;
        self.consec_zero = 0;
        self.state = match self.max_viable_k() {
            Some(max_k) => SpecGateState::Active { max_k },
            None => SpecGateState::Disabled,
        };
    }

    /// Current controller state.
    #[must_use]
    pub const fn state(&self) -> SpecGateState {
        self.state
    }

    /// Returns `true` when a measured or explicitly seeded `M=1` baseline ITL is available.
    #[must_use]
    pub const fn has_baseline_itl(&self) -> bool {
        self.measured_base_itl_ms.is_some()
    }

    /// Current pure-decode baseline ITL estimate in ms/tok (`None` until measured or seeded).
    #[must_use]
    pub const fn baseline_itl_ms(&self) -> Option<f64> {
        self.measured_base_itl_ms
    }

    /// Learned (or explicitly seeded) total speculative round latency EMA `t(k)` in ms.
    #[must_use]
    pub fn round_timing_ms(&self, k: usize) -> Option<f64> {
        (1..=MAX_SPEC_K)
            .contains(&k)
            .then(|| self.round_ms_by_k[k].ms())
            .flatten()
    }

    /// Seeds a prior total round latency `t(k)` (ms) before live samples arrive, updating state
    /// immediately if the seeded curve rules out `max_k` or all `k in min_k..=max_k`.
    pub fn seed_round_timing_ms(&mut self, k: usize, round_ms: f64) {
        if !(1..=MAX_SPEC_K).contains(&k) {
            return;
        }
        self.round_ms_by_k[k].seed(round_ms);
        self.reconcile_state_with_viability();
    }

    /// Dynamic minimum viable draft length `k` in `min_k..=max_k` whose best-case (100%
    /// acceptance) ITL `t(k) / (k + 1)` beats `v(0) / trip_speedup_threshold`.
    ///
    /// Unmeasured `k` values (and all `k` before `v(0)` is calibrated) are treated conservatively
    /// as viable so they can be observed once rather than ruled out blindly. Returns `None` once
    /// every `k` in `min_k..=max_k` is proven unable to break even at 100% acceptance.
    #[must_use]
    pub fn k_min_viable(&self) -> Option<usize> {
        (self.cfg.min_k..=self.cfg.max_k).find(|&k| self.is_k_viable(k))
    }

    /// Rolling acceptance rate `accepted / proposed` across the active window (`0.0` when empty).
    #[must_use]
    pub fn rolling_accept_rate(&self) -> f64 {
        let (acc, prop) = self.ring[..self.ring_len]
            .iter()
            .fold((0usize, 0usize), |(a, p), s| {
                (a + s.accepted, p + s.proposed_k)
            });
        if prop == 0 {
            0.0
        } else {
            (acc as f64) / (prop as f64)
        }
    }

    /// Rolling effective speculative ITL (`sum(round_ms) / sum(emitted)`) in ms/tok.
    #[must_use]
    pub fn rolling_spec_itl_ms(&self) -> Option<f64> {
        let (ms, tok) = self.ring[..self.ring_len]
            .iter()
            .fold((0.0f64, 0usize), |(m, t), s| {
                (m + s.round_ms, t + s.emitted)
            });
        (tok > 0 && ms.is_finite() && ms > 0.0).then_some(ms / (tok as f64))
    }

    /// Rolling net decode speedup `baseline_itl_ms / rolling_spec_itl_ms` (`None` until observed).
    #[must_use]
    pub fn rolling_speedup(&self) -> Option<f64> {
        let base = self.baseline_itl_ms()?;
        let spec = self.rolling_spec_itl_ms()?;
        Some(base / spec)
    }

    /// Plans the draft cap or ordinary-decode bypass for the upcoming decode step.
    #[must_use]
    pub fn plan(&self, avail_k: usize) -> SpecGatePlan {
        if avail_k == 0 {
            return SpecGatePlan::BypassToOrdinary;
        }
        match self.state {
            SpecGateState::Active { max_k } => {
                let Some(min_k) = self.k_min_viable() else {
                    return SpecGatePlan::BypassToOrdinary;
                };
                if avail_k < min_k {
                    return SpecGatePlan::BypassToOrdinary;
                }
                SpecGatePlan::Draft {
                    max_k: max_k.max(min_k).min(avail_k),
                    is_probe: false,
                }
            }
            SpecGateState::Reprobe { .. } => {
                let Some(probe_k) = self.k_min_viable() else {
                    return SpecGatePlan::BypassToOrdinary;
                };
                if avail_k < probe_k {
                    return SpecGatePlan::BypassToOrdinary;
                }
                SpecGatePlan::Draft {
                    max_k: probe_k,
                    is_probe: true,
                }
            }
            SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled => {
                SpecGatePlan::BypassToOrdinary
            }
        }
    }

    /// Records one completed speculative verify round and updates `K` / circuit-breaker state.
    pub fn observe_spec_round(
        &mut self,
        proposed_k: usize,
        accepted: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        if proposed_k == 0 {
            return;
        }
        let acc = accepted.min(proposed_k);
        let emitted = acc + 1;
        let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
            draft_ms
        } else {
            0.0
        };
        let v_ms = if verify_ms.is_finite() && verify_ms > 0.0 {
            verify_ms
        } else {
            return;
        };
        let round_ms = d_ms + v_ms;
        if proposed_k <= MAX_SPEC_K {
            self.round_ms_by_k[proposed_k].observe(round_ms);
        }

        match self.state {
            SpecGateState::Reprobe { reprobe_failures } => {
                self.finish_reprobe(reprobe_failures, acc, emitted, round_ms);
            }
            SpecGateState::Active { max_k } => {
                self.observe_active_round(
                    max_k,
                    RoundSample {
                        proposed_k,
                        accepted: acc,
                        emitted,
                        round_ms,
                    },
                );
            }
            SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled => {}
        }
    }

    /// Records one ordinary `M=1` target decode step, updating live baseline ITL and cooldown.
    pub fn observe_ordinary_step(&mut self, step_ms: f64) {
        if step_ms.is_finite() && step_ms > 0.0 {
            self.update_baseline_itl(step_ms);
        }
        if self.k_min_viable().is_none() {
            self.disable_permanently();
            return;
        }
        if let SpecGateState::Active { max_k } = self.state {
            if !self.is_k_viable(max_k) {
                self.reconcile_state_with_viability();
            }
            return;
        }
        if let SpecGateState::CircuitOpen {
            remaining_cooldown,
            reprobe_failures,
        } = self.state
        {
            let next_rem = remaining_cooldown.saturating_sub(1);
            self.state = if next_rem == 0 {
                SpecGateState::Reprobe { reprobe_failures }
            } else {
                SpecGateState::CircuitOpen {
                    remaining_cooldown: next_rem,
                    reprobe_failures,
                }
            };
        }
    }

    fn is_k_viable(&self, k: usize) -> bool {
        if k < self.cfg.min_k || k > self.cfg.max_k {
            return false;
        }
        let Some(base_itl) = self.measured_base_itl_ms else {
            return true;
        };
        let Some(round_ms) = self.round_ms_by_k[k].ms() else {
            return true;
        };
        (round_ms / ((k + 1) as f64)) < (base_itl / self.cfg.trip_speedup_threshold)
    }

    fn next_viable_below(&self, max_k: usize) -> Option<usize> {
        (self.cfg.min_k..max_k).rev().find(|&k| self.is_k_viable(k))
    }

    fn next_viable_above(&self, max_k: usize) -> Option<usize> {
        ((max_k + 1)..=self.cfg.max_k).find(|&k| self.is_k_viable(k))
    }

    fn max_viable_k(&self) -> Option<usize> {
        (self.cfg.min_k..=self.cfg.max_k)
            .rev()
            .find(|&k| self.is_k_viable(k))
    }

    fn disable_permanently(&mut self) {
        self.clear_window();
        self.rounds_since_change = 0;
        self.consec_zero = 0;
        self.state = SpecGateState::Disabled;
    }

    fn reconcile_state_with_viability(&mut self) {
        let Some(max_viable) = self.max_viable_k() else {
            self.disable_permanently();
            return;
        };
        if let SpecGateState::Active { max_k } = self.state {
            if !self.is_k_viable(max_k) {
                let next_k = self.next_viable_below(max_k).unwrap_or(max_viable);
                self.state = SpecGateState::Active { max_k: next_k };
                self.clear_window();
                self.rounds_since_change = 0;
            }
        }
    }

    fn clear_window(&mut self) {
        self.ring_head = 0;
        self.ring_len = 0;
    }

    fn median_round_ms(&self) -> f64 {
        if self.ring_len == 0 {
            return 0.0;
        }
        let mut vals = [0.0f64; MAX_WINDOW];
        for (dst, s) in vals[..self.ring_len]
            .iter_mut()
            .zip(&self.ring[..self.ring_len])
        {
            *dst = s.round_ms;
        }
        vals[..self.ring_len].sort_by(f64::total_cmp);
        vals[self.ring_len / 2]
    }

    fn push_sample(&mut self, sample: RoundSample) {
        if self.ring_len >= 3 {
            let med = self.median_round_ms();
            if med > 0.0 && sample.round_ms > med * STALL_OUTLIER_MULT {
                return;
            }
        }
        self.ring[self.ring_head] = sample;
        self.ring_head = (self.ring_head + 1) % self.cfg.window_size;
        self.ring_len = (self.ring_len + 1).min(self.cfg.window_size);
    }

    fn update_baseline_itl(&mut self, step_ms: f64) {
        match (self.measured_base_itl_ms, self.measured_base_samples) {
            (_, 0) => {
                // First live ordinary measurement replaces any static roofline prior directly.
                self.measured_base_itl_ms = Some(step_ms);
                self.measured_base_samples = 1;
            }
            (Some(cur), n) => {
                if n >= 2 && step_ms > cur * STALL_OUTLIER_MULT {
                    return;
                }
                let alpha = (2.0 / (n as f64 + 2.0)).max(BASELINE_EMA_ALPHA);
                self.measured_base_itl_ms = Some((1.0 - alpha) * cur + alpha * step_ms);
                self.measured_base_samples = n.saturating_add(1);
            }
            (None, _) => {
                self.measured_base_itl_ms = Some(step_ms);
                self.measured_base_samples = 1;
            }
        }
    }

    fn enter_circuit_open(&mut self, reprobe_failures: u32) {
        self.clear_window();
        self.rounds_since_change = 0;
        self.consec_zero = 0;
        if self.cfg.cooldown_steps == 0
            || reprobe_failures >= self.cfg.max_reprobe_failures
            || self.k_min_viable().is_none()
        {
            self.state = SpecGateState::Disabled;
            return;
        }
        let backoff = self
            .cfg
            .cooldown_steps
            .saturating_mul(1usize << reprobe_failures.min(4))
            .min(MAX_BACKOFF_STEPS);
        self.state = SpecGateState::CircuitOpen {
            remaining_cooldown: backoff,
            reprobe_failures,
        };
    }

    fn observe_active_round(&mut self, max_k: usize, sample: RoundSample) {
        if self.k_min_viable().is_none() {
            self.disable_permanently();
            return;
        }
        if !self.is_k_viable(max_k) {
            if let Some(lower_k) = self.next_viable_below(max_k) {
                self.state = SpecGateState::Active { max_k: lower_k };
                self.clear_window();
                self.rounds_since_change = 0;
            } else {
                self.enter_circuit_open(0);
            }
            return;
        }
        self.push_sample(sample);
        self.rounds_since_change = self.rounds_since_change.saturating_add(1);
        if sample.accepted == 0 {
            self.consec_zero = self.consec_zero.saturating_add(1);
        } else {
            self.consec_zero = 0;
        }
        if self.cfg.consec_zero_trip > 0 && self.consec_zero >= self.cfg.consec_zero_trip {
            self.enter_circuit_open(0);
            return;
        }
        if self.rounds_since_change < self.cfg.min_warmup_rounds {
            return;
        }
        let Some(speedup) = self.rolling_speedup() else {
            return;
        };
        if speedup < self.cfg.trip_speedup_threshold {
            if let Some(lower_k) = self.next_viable_below(max_k) {
                self.state = SpecGateState::Active { max_k: lower_k };
                self.clear_window();
                self.rounds_since_change = 0;
            } else {
                self.enter_circuit_open(0);
            }
        } else if speedup < self.cfg.shrink_speedup_threshold {
            if let Some(lower_k) = self.next_viable_below(max_k) {
                self.state = SpecGateState::Active { max_k: lower_k };
                self.clear_window();
                self.rounds_since_change = 0;
            }
        } else if speedup >= self.cfg.recover_speedup_threshold
            && self.rolling_accept_rate() >= 0.50
        {
            if let Some(higher_k) = self.next_viable_above(max_k) {
                self.state = SpecGateState::Active { max_k: higher_k };
                self.clear_window();
                self.rounds_since_change = 0;
            }
        }
    }

    fn finish_reprobe(
        &mut self,
        reprobe_failures: u32,
        accepted: usize,
        emitted: usize,
        round_ms: f64,
    ) {
        let Some(probe_k) = self.k_min_viable() else {
            self.disable_permanently();
            return;
        };
        let probe_itl = round_ms / (emitted as f64);
        let probe_ok = self.measured_base_itl_ms.is_some_and(|base_itl| {
            accepted >= 1
                && probe_itl > 0.0
                && (base_itl / probe_itl) >= self.cfg.trip_speedup_threshold
        });
        if probe_ok {
            self.clear_window();
            self.rounds_since_change = 0;
            self.consec_zero = 0;
            self.state = SpecGateState::Active { max_k: probe_k };
        } else {
            self.enter_circuit_open(reprobe_failures.saturating_add(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_rounds(
        gate: &mut SpecRuntimeGate,
        n: usize,
        k: usize,
        accepted: usize,
        draft_ms: f64,
        verify_ms: f64,
    ) {
        for _ in 0..n {
            gate.observe_spec_round(k, accepted, draft_ms, verify_ms);
        }
    }

    fn ordinary_steps(gate: &mut SpecRuntimeGate, n: usize, step_ms: f64) {
        for _ in 0..n {
            gate.observe_ordinary_step(step_ms);
        }
    }

    #[test]
    fn cliff_curve_anchors_k_min_viable_to_three_and_preserves_across_requests() {
        let mut gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: None,
            min_warmup_rounds: 2,
            consec_zero_trip: 6,
            cooldown_steps: 3,
            max_reprobe_failures: 2,
            ..SpecRuntimeGateConfig::default()
        });
        // Real M=1 baseline calibration (10.6 ms); before per-k observation all k are candidate.
        gate.observe_ordinary_step(10.6);
        assert_eq!(gate.k_min_viable(), Some(1));

        // Cliff curve: v(0)=10.6, verify=(28, 31, 33) + MTP draft=(0.85, 1.50, 2.15)
        // -> t(1)=28.85 (14.43ms/tok), t(2)=32.50 (10.83ms/tok), t(3)=35.15 (8.79ms/tok).
        // Low-acceptance rounds at k=3 shrink to k=2 (unmeasured); one round proves k=2 unviable,
        // one round proves k=1 unviable, immediately tripping CircuitOpen without k=1 warmup burn.
        spec_rounds(&mut gate, 2, 3, 1, 2.15, 33.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 2 });
        gate.observe_spec_round(2, 1, 1.50, 31.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 1 });
        gate.observe_spec_round(1, 1, 0.85, 28.0);
        assert_eq!(gate.k_min_viable(), Some(3));
        assert_eq!(
            gate.state(),
            SpecGateState::CircuitOpen {
                remaining_cooldown: 3,
                reprobe_failures: 0,
            }
        );

        // Cooldown ends -> Reprobe directly at k_min_viable = 3 (never k=1!).
        ordinary_steps(&mut gate, 3, 10.6);
        assert_eq!(
            gate.plan(3),
            SpecGatePlan::Draft {
                max_k: 3,
                is_probe: true,
            }
        );
        // Tail availability below k_min_viable bypasses to ordinary decode.
        assert_eq!(gate.plan(2), SpecGatePlan::BypassToOrdinary);

        // Successful k=3 probe restores Active { max_k: 3 }.
        gate.observe_spec_round(3, 3, 2.15, 33.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 3 });

        // Subsequent loss at k=3 goes straight to CircuitOpen, skipping k=2 and k=1 entirely.
        spec_rounds(&mut gate, 2, 3, 1, 2.15, 33.0);
        assert_eq!(
            gate.state(),
            SpecGateState::CircuitOpen {
                remaining_cooldown: 3,
                reprobe_failures: 0,
            }
        );

        // Request reset preserves learned hardware timings (v0 & t(k)) so request 2 never replays k=1.
        gate.reset_for_request();
        assert_eq!(gate.k_min_viable(), Some(3));
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 3 });
        assert!((gate.round_timing_ms(1).unwrap() - 28.85).abs() < 1e-6);
        spec_rounds(&mut gate, 2, 3, 1, 2.15, 33.0);
        assert_eq!(
            gate.state(),
            SpecGateState::CircuitOpen {
                remaining_cooldown: 3,
                reprobe_failures: 0,
            }
        );
    }

    #[test]
    fn impossible_cliff_disables_with_zero_wasted_probes() {
        let mut gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: None,
            min_warmup_rounds: 2,
            cooldown_steps: 4,
            max_reprobe_failures: 2,
            ..SpecRuntimeGateConfig::default()
        });
        gate.observe_ordinary_step(10.6);

        // v(0)=10.6, t(1)=28 (14.0), t(2)=35 (11.67), t(3)=45 (11.25) -> all > 10.6 / 0.98.
        gate.observe_spec_round(3, 3, 0.0, 45.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 2 });
        gate.observe_spec_round(2, 2, 0.0, 35.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 1 });
        gate.observe_spec_round(1, 1, 0.0, 28.0);

        assert_eq!(gate.k_min_viable(), None);
        assert_eq!(gate.state(), SpecGateState::Disabled);
        assert_eq!(gate.plan(3), SpecGatePlan::BypassToOrdinary);

        // Next request immediately skips speculation with zero probes.
        gate.reset_for_request();
        assert_eq!(gate.k_min_viable(), None);
        assert_eq!(gate.state(), SpecGateState::Disabled);
        assert_eq!(gate.plan(3), SpecGatePlan::BypassToOrdinary);

        // Pre-seeded impossible curve disables before even round 1.
        let mut seeded = SpecRuntimeGate::new(SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: Some(10.6),
            ..SpecRuntimeGateConfig::default()
        });
        seeded.seed_round_timing_ms(1, 28.0);
        seeded.seed_round_timing_ms(2, 35.0);
        seeded.seed_round_timing_ms(3, 45.0);
        assert_eq!(seeded.k_min_viable(), None);
        assert_eq!(seeded.state(), SpecGateState::Disabled);
        assert_eq!(seeded.plan(3), SpecGatePlan::BypassToOrdinary);
    }

    #[test]
    fn smooth_monotonic_curve_keeps_k_min_viable_one_and_normal_step_down() {
        let mut gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: None,
            min_warmup_rounds: 2,
            cooldown_steps: 2,
            max_reprobe_failures: 2,
            ..SpecRuntimeGateConfig::default()
        });
        gate.observe_ordinary_step(10.6);

        // Smooth curve: v(0)=10.6, t(1)=13 (6.5), t(2)=15 (5.0), t(3)=17 (4.25).
        gate.seed_round_timing_ms(1, 13.0);
        gate.seed_round_timing_ms(2, 15.0);
        gate.seed_round_timing_ms(3, 17.0);
        assert_eq!(gate.k_min_viable(), Some(1));

        // Low acceptance steps down 3 -> 2 -> 1 -> CircuitOpen -> Reprobe(k=1).
        spec_rounds(&mut gate, 2, 3, 0, 2.0, 15.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 2 });
        spec_rounds(&mut gate, 2, 2, 0, 1.5, 13.5);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 1 });
        spec_rounds(&mut gate, 2, 1, 0, 1.0, 12.0);
        assert_eq!(
            gate.state(),
            SpecGateState::CircuitOpen {
                remaining_cooldown: 2,
                reprobe_failures: 0,
            }
        );

        ordinary_steps(&mut gate, 2, 10.6);
        assert_eq!(
            gate.plan(3),
            SpecGatePlan::Draft {
                max_k: 1,
                is_probe: true,
            }
        );
        gate.observe_spec_round(1, 1, 1.0, 12.0);
        assert_eq!(gate.state(), SpecGateState::Active { max_k: 1 });
    }
}
