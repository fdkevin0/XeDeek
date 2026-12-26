//! Dual-loop optimal-stopping dynamic draft-length controller for native Qwen4 MTP (`k in 0..=3`).
//!
//! Separates draft-step latencies (`d1_ms`, `d_self_ms`) from monotone verify latencies
//! (`v0_ms`, `v1_ms`, shared `v_slope_ms`) so pre-draft lookahead gates on total marginal cost
//! while post-draft keep/drop treats the finished draft call as sunk cost.

use crate::policy::AdaptiveKMode;

/// Maximum autoregressive draft length supported by native Qwen4 MTP (`M = k + 1 <= 4`).
pub const MTP_MAX_K: usize = 3;

const MIN_DELTA_T_MS: f64 = 0.05;
const TIMING_STALL_GATE: f64 = 2.5;
const DRAFT_STALL_FLOOR_MS: f64 = 10.0;
const DEFAULT_PROBE_INTERVAL: usize = 12;
const DEFAULT_V0_MS: f64 = 7.65;
const DEFAULT_V1_MS: f64 = 9.35;
const DEFAULT_V_SLOPE_MS: f64 = 1.45;
const DEFAULT_D1_MS: f64 = 0.85;
const DEFAULT_D_SELF_MS: f64 = 0.65;
const PROB_GAMMA: f64 = 1.85;
const LOOKAHEAD_DISCOUNT: f64 = 0.75;
const CAL_LR: f64 = 0.04;
const S1_EMA_ALPHA: f64 = 0.05;
const BYPASS_MIN_ROUNDS: u32 = 12;
const BYPASS_MARGIN: f64 = 0.10;
const BYPASS_CONSEC_ZERO: u32 = 10;

/// Fast-loop per-draft-step optimal stopping decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftStepDecision {
    Continue,
    StopKeep,
    StopDrop,
}

/// Per-round state accumulated during the fast-loop draft chain.
#[derive(Clone, Copy, Debug)]
pub struct MtpDraftSession {
    survival: f64,
    expected_emitted: f64,
    accepted_k: usize,
}

impl MtpDraftSession {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            survival: 1.0,
            expected_emitted: 1.0,
            accepted_k: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EmaTiming {
    hat: f64,
    cnt: u64,
}

impl EmaTiming {
    const fn new(prior: f64) -> Self {
        Self { hat: prior, cnt: 0 }
    }

    fn observe(&mut self, sample_ms: f64, stall_floor_ms: f64) {
        if !sample_ms.is_finite() || sample_ms <= 0.0 {
            return;
        }
        if self.cnt == 0 || (self.cnt == 1 && sample_ms < 0.6 * self.hat) {
            (self.hat, self.cnt) = (sample_ms, 1);
            return;
        }
        if self.cnt >= 2 && sample_ms > (TIMING_STALL_GATE * self.hat).max(stall_floor_ms) {
            return;
        }
        let alpha = (2.0 / (self.cnt as f64 + 2.0)).max(0.15);
        self.hat = (1.0 - alpha) * self.hat + alpha * sample_ms;
        self.cnt = self.cnt.saturating_add(1);
    }
}

#[inline]
fn clamp_prob(p: f64) -> f64 {
    if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Dual-loop optimal-stopping controller for Qwen4 MTP (`k in 0..=3`).
#[derive(Clone, Debug)]
pub struct MtpAdaptiveKController {
    mode: AdaptiveKMode,
    max_k: usize,
    probe_interval: usize,
    v0: EmaTiming,
    v1: EmaTiming,
    v_slope: EmaTiming,
    d1: EmaTiming,
    d_self: EmaTiming,
    cal_scale: f64,
    s1_accept_ema: f64,
    rounds_since_exit: u32,
    consec_zero: u32,
    bypass_active: bool,
    bypass_steps: usize,
}

impl MtpAdaptiveKController {
    #[must_use]
    pub fn new(mode: AdaptiveKMode, max_k: usize) -> Self {
        Self {
            mode,
            max_k: max_k.clamp(1, MTP_MAX_K),
            probe_interval: DEFAULT_PROBE_INTERVAL,
            v0: EmaTiming::new(DEFAULT_V0_MS),
            v1: EmaTiming::new(DEFAULT_V1_MS),
            v_slope: EmaTiming::new(DEFAULT_V_SLOPE_MS),
            d1: EmaTiming::new(DEFAULT_D1_MS),
            d_self: EmaTiming::new(DEFAULT_D_SELF_MS),
            cal_scale: 1.0,
            s1_accept_ema: 0.60,
            rounds_since_exit: 0,
            consec_zero: 0,
            bypass_active: false,
            bypass_steps: 0,
        }
    }

    /// Overrides initial hardware timing priors before live EMA calibration converges.
    #[must_use]
    pub const fn with_initial_timings(
        mut self,
        v0_ms: f64,
        v1_ms: f64,
        v_slope_ms: f64,
        d1_ms: f64,
        d_self_ms: f64,
    ) -> Self {
        self.v0.hat = v0_ms;
        self.v1.hat = v1_ms;
        self.v_slope.hat = v_slope_ms;
        self.d1.hat = d1_ms;
        self.d_self.hat = d_self_ms;
        self
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, AdaptiveKMode::Off)
    }

    /// Resets prompt/language-dependent state while preserving hardware verify latency estimates.
    pub fn reset_for_request(&mut self) {
        (self.d1, self.d_self) = (
            EmaTiming::new(DEFAULT_D1_MS),
            EmaTiming::new(DEFAULT_D_SELF_MS),
        );
        (self.cal_scale, self.s1_accept_ema) = (1.0, 0.60);
        (self.rounds_since_exit, self.consec_zero) = (0, 0);
        (self.bypass_active, self.bypass_steps) = (false, 0);
    }

    #[must_use]
    pub fn estimated_v_ms(&self, k: usize) -> f64 {
        let pick = |a: EmaTiming, b: EmaTiming, da: f64, db: f64| match (a.cnt > 0, b.cnt > 0) {
            (true, _) => a.hat,
            (false, true) => (da * (b.hat / db)).max(MIN_DELTA_T_MS),
            (false, false) => da,
        };
        let (v0, v1) = (
            pick(self.v0, self.v1, DEFAULT_V0_MS, DEFAULT_V1_MS),
            pick(self.v1, self.v0, DEFAULT_V1_MS, DEFAULT_V0_MS),
        );
        let slope = if self.v_slope.cnt > 0 {
            self.v_slope.hat
        } else {
            (DEFAULT_V_SLOPE_MS * (v1 / DEFAULT_V1_MS)).max(MIN_DELTA_T_MS)
        };
        match k.min(MTP_MAX_K) {
            0 => v0,
            1 => v1,
            n => v1 + ((n - 1) as f64) * slope,
        }
    }

    #[must_use]
    pub fn estimated_t_ms(&self, k: usize) -> f64 {
        let idx = k.min(MTP_MAX_K);
        let draft = if idx == 0 {
            0.0
        } else {
            self.d1.hat + ((idx - 1) as f64) * self.d_self.hat
        };
        self.estimated_v_ms(idx) + draft
    }

    #[must_use]
    pub fn delta_v_ms(&self, j: usize) -> f64 {
        let jc = j.clamp(1, MTP_MAX_K);
        (self.estimated_v_ms(jc) - self.estimated_v_ms(jc - 1)).max(MIN_DELTA_T_MS)
    }

    #[must_use]
    pub fn delta_t_ms(&self, j: usize) -> f64 {
        let jc = j.clamp(1, MTP_MAX_K);
        let d = if jc == 1 {
            self.d1.hat
        } else {
            self.d_self.hat
        };
        (d + self.delta_v_ms(jc)).max(MIN_DELTA_T_MS)
    }

    #[must_use]
    pub fn break_even_alpha_1(&self) -> f64 {
        (self.delta_t_ms(1) / self.estimated_t_ms(0)).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn calibrated_alpha(&self, p: f64) -> f64 {
        (clamp_prob(p).powf(PROB_GAMMA) * self.cal_scale).clamp(0.0, 1.0)
    }

    /// Plans `(budget_k, is_probe)` for the upcoming round given `avail_k` remaining slots.
    #[must_use]
    pub fn plan_max_k(&self, avail_k: usize) -> (usize, bool) {
        let cap = self.max_k.min(avail_k);
        if cap == 0 || !self.is_enabled() || !self.bypass_active {
            (cap, false)
        } else if self.bypass_steps >= self.probe_interval {
            (1, true)
        } else {
            (0, false)
        }
    }

    /// Fast-loop Bellman optimal-stopping check separating sunk draft cost from unsunk verify delta.
    pub fn evaluate_step(
        &self,
        s: &mut MtpDraftSession,
        p_j: f32,
        budget_k: usize,
    ) -> DraftStepDecision {
        let (j, max_j) = (s.accepted_k + 1, budget_k.min(MTP_MAX_K));
        if j > max_j {
            return DraftStepDecision::StopDrop;
        }
        let s_j = s.survival * self.calibrated_alpha(f64::from(p_j));
        if j >= 2
            && s_j
                <= (s.expected_emitted / (self.estimated_t_ms(j - 1) + self.d_self.hat))
                    * self.delta_v_ms(j)
        {
            return DraftStepDecision::StopDrop;
        }
        (s.accepted_k, s.survival, s.expected_emitted) = (j, s_j, s.expected_emitted + s_j);
        if j >= max_j
            || s.survival * LOOKAHEAD_DISCOUNT
                <= (s.expected_emitted / self.estimated_t_ms(j)) * self.delta_t_ms(j + 1)
        {
            DraftStepDecision::StopKeep
        } else {
            DraftStepDecision::Continue
        }
    }

    /// Slow-loop update after a speculative verify round with `step_probs[0..k]` and `accepted` hits.
    #[expect(
        clippy::too_many_arguments,
        reason = "separates step-1 draft, self-HC draft, and verify timing signals"
    )]
    pub fn observe_spec_round(
        &mut self,
        step_probs: &[f32],
        accepted: usize,
        d1_ms: f64,
        d_self_ms: f64,
        d_self_steps: usize,
        verify_ms: f64,
        is_probe: bool,
    ) {
        let k = step_probs.len().min(MTP_MAX_K);
        if k == 0 {
            return;
        }
        let acc = accepted.min(k);
        self.observe_verify_timing(k, verify_ms);
        self.d1.observe(d1_ms, DRAFT_STALL_FLOOR_MS);
        if d_self_steps > 0 {
            self.d_self
                .observe(d_self_ms / d_self_steps as f64, DRAFT_STALL_FLOOR_MS);
        }
        if !self.is_enabled() {
            return;
        }
        if !is_probe && !self.bypass_active {
            for (i, &p) in step_probs[..(acc + 1).min(k)].iter().enumerate() {
                let base = clamp_prob(f64::from(p)).powf(PROB_GAMMA);
                let pred = (base * self.cal_scale).clamp(0.0, 1.0);
                self.cal_scale = (self.cal_scale
                    + CAL_LR * base * (f64::from(u8::from(i < acc)) - pred))
                    .clamp(0.45, 1.50);
            }
        }
        let be1 = self.break_even_alpha_1();
        if self.bypass_active {
            if is_probe {
                self.bypass_steps = 0;
                if acc >= 1 {
                    (self.bypass_active, self.rounds_since_exit, self.consec_zero) = (false, 0, 0);
                    self.s1_accept_ema = be1.max(0.45);
                }
            }
            return;
        }
        self.rounds_since_exit = self.rounds_since_exit.saturating_add(1);
        self.s1_accept_ema = (1.0 - S1_EMA_ALPHA) * self.s1_accept_ema
            + S1_EMA_ALPHA * f64::from(u8::from(acc >= 1));
        self.consec_zero = if acc == 0 {
            self.consec_zero.saturating_add(1)
        } else {
            0
        };
        if (self.rounds_since_exit >= BYPASS_MIN_ROUNDS
            && self.s1_accept_ema < (be1 - BYPASS_MARGIN).max(0.05))
            || self.consec_zero >= BYPASS_CONSEC_ZERO
        {
            (self.bypass_active, self.bypass_steps, self.consec_zero) = (true, 0, 0);
        }
    }

    /// Slow-loop update after a `k = 0` (`M = 1`) decode step.
    pub fn observe_bypass_round(&mut self, round_ms: f64, was_controller_bypass: bool) {
        self.observe_verify_timing(0, round_ms);
        if was_controller_bypass && self.bypass_active {
            self.bypass_steps = self.bypass_steps.saturating_add(1);
        }
    }

    fn observe_verify_timing(&mut self, k: usize, verify_ms: f64) {
        if k > MTP_MAX_K || !verify_ms.is_finite() || verify_ms <= 0.0 {
            return;
        }
        match k {
            0 => self.v0.observe(verify_ms, 0.0),
            1 => self.v1.observe(verify_ms, 0.0),
            n => {
                let base_v1 = self.estimated_v_ms(1);
                let slope = ((verify_ms - base_v1) / ((n - 1) as f64)).max(MIN_DELTA_T_MS);
                if slope <= (base_v1 * 0.6).max(MIN_DELTA_T_MS) {
                    self.v_slope.observe(slope, 0.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DraftStepDecision::{Continue, StopDrop, StopKeep};
    use super::*;

    #[test]
    fn bellman_stopping_separates_sunk_draft_and_lookahead() {
        let c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3);
        assert!((c.break_even_alpha_1() - (2.55 / 7.65)).abs() < 1e-4);

        let mut s = MtpDraftSession::new();
        assert_eq!(c.evaluate_step(&mut s, 0.50, 3), StopKeep);
        assert_eq!(s.accepted_k, 1);

        let mut s = MtpDraftSession::new();
        assert_eq!(c.evaluate_step(&mut s, 0.96, 3), Continue);
        assert_eq!(c.evaluate_step(&mut s, 0.94, 3), Continue);
        assert_eq!(c.evaluate_step(&mut s, 0.90, 3), StopKeep);
        assert_eq!(s.accepted_k, 3);

        let mut s = MtpDraftSession::new();
        assert_eq!(c.evaluate_step(&mut s, 0.95, 3), Continue);
        assert_eq!(c.evaluate_step(&mut s, 0.65, 3), StopKeep);
        assert_eq!(s.accepted_k, 2);

        let mut s = MtpDraftSession::new();
        assert_eq!(c.evaluate_step(&mut s, 0.95, 3), Continue);
        assert_eq!(c.evaluate_step(&mut s, 0.25, 3), StopDrop);
        assert_eq!(s.accepted_k, 1);
    }

    fn repeat_spec_rounds(
        c: &mut MtpAdaptiveKController,
        n: u32,
        (probs, accepted, d_first, d_self, self_steps, v_ms, is_probe): (
            &[f32],
            usize,
            f64,
            f64,
            usize,
            f64,
            bool,
        ),
    ) {
        for _ in 0..n {
            c.observe_spec_round(probs, accepted, d_first, d_self, self_steps, v_ms, is_probe);
        }
    }

    fn repeat_bypass_rounds(c: &mut MtpAdaptiveKController, n: u32, v_ms: f64, warm_kv: bool) {
        for _ in 0..n {
            c.observe_bypass_round(v_ms, warm_kv);
        }
    }

    #[test]
    fn circuit_breaker_and_cold_kv_probe_isolation() {
        let mut c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3);
        c.probe_interval = 3;
        repeat_spec_rounds(&mut c, 4, (&[0.60], 0, 0.90, 0.0, 0, 9.35, false));
        assert!(!c.bypass_active);
        repeat_spec_rounds(
            &mut c,
            20,
            (&[0.95, 0.80, 0.70], 1, 0.90, 2.30, 2, 12.25, false),
        );
        assert!(!c.bypass_active);
        repeat_spec_rounds(
            &mut c,
            BYPASS_CONSEC_ZERO,
            (&[0.40], 0, 0.90, 0.0, 0, 9.35, false),
        );
        assert!(c.bypass_active);
        let cal_before = c.cal_scale;
        repeat_bypass_rounds(&mut c, 3, 7.65, true);
        assert_eq!(c.plan_max_k(3), (1, true));
        c.observe_spec_round(&[0.85], 0, 0.90, 0.0, 0, 9.35, true);
        assert!(c.bypass_active && (c.cal_scale - cal_before).abs() < 1e-12);
        repeat_bypass_rounds(&mut c, 3, 7.65, true);
        c.observe_spec_round(&[0.85], 1, 0.90, 0.0, 0, 9.35, true);
        assert!(!c.bypass_active && c.plan_max_k(3) == (3, false));
    }

    #[test]
    fn timing_invariants_and_off_mode() {
        let mut c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3);
        c.observe_spec_round(&[0.90], 1, 0.40, 0.35, 1, 46.75, false);
        c.observe_spec_round(&[0.90], 1, 0.40, 0.35, 1, 46.75, false);
        c.observe_spec_round(&[0.90], 1, 0.40, 0.35, 1, 300.0, false);
        assert!((c.estimated_v_ms(1) - 46.75).abs() < 1e-6);

        c.observe_spec_round(&[0.9, 0.9], 2, 1.40, 1.50, 1, 48.25, false);
        c.observe_spec_round(&[0.9, 0.9, 0.9], 3, 1.40, 3.00, 2, 49.75, false);
        assert!(c.d_self.hat > 0.50);
        assert!((c.delta_v_ms(2) - c.delta_v_ms(3)).abs() < 1e-9);

        c.reset_for_request();
        assert!((c.estimated_v_ms(1) - 46.75).abs() < 1e-6 && (c.cal_scale - 1.0).abs() < 1e-9);

        let mut off = MtpAdaptiveKController::new(AdaptiveKMode::Off, 2);
        repeat_spec_rounds(&mut off, 15, (&[0.10, 0.10], 0, 0.90, 1.15, 1, 10.8, false));
        assert!(!off.bypass_active && off.plan_max_k(3) == (2, false));
    }
}
