//! Dual-loop optimal-stopping dynamic draft-length controller for native MTP (`k in 0..=3`).
//!
//! Combines:
//! - Fast-loop Bellman optimal stopping separating sunk draft cost (`d1_ms`, `d_self_ms`) from
//!   monotone verify cost (`v0_ms`, `v1_ms`, shared `v_slope_ms`).
//! - Sole macro-gating and circuit-breaking via [`SpecRuntimeGate`] (dynamic `K` shrinkage,
//!   measured-ITL negative-ROI circuit-breaking, cooldown baseline measurement, exponential-backoff
//!   re-probing, and clean disable).

use crate::policy::{
    AdaptiveKMode, SpecGatePlan, SpecGateState, SpecRuntimeGate, SpecRuntimeGateConfig,
};
use crate::spec_driver::DraftRoundCtx;
use crate::EngineError;

/// Maximum autoregressive draft length supported by native Qwen4 / NemoChonk MTP (`M = k + 1 <= 4`).
pub const MTP_MAX_K: usize = 3;

const MIN_DELTA_T_MS: f64 = 0.05;
const TIMING_STALL_GATE: f64 = 2.5;
const DRAFT_STALL_FLOOR_MS: f64 = 10.0;
/// Dimensionless cold-start timing ratios relative to Roofline single-token `v0_ms` prior
/// (immediately replaced by online EMA observations from live hardware steps).
const COLD_START_V0_FALLBACK_MS: f64 = 8.0;
const COLD_START_V1_RATIO: f64 = 1.22;
const COLD_START_V_SLOPE_RATIO: f64 = 0.19;
const COLD_START_D1_RATIO: f64 = 0.11;
const COLD_START_D_SELF_RATIO: f64 = 0.085;
const PROB_GAMMA: f64 = 1.85;
const LOOKAHEAD_DISCOUNT: f64 = 0.75;
const CAL_LR: f64 = 0.04;

/// Samples one MTP Top-64 draft step using [`CoupledSampler`](crate::spec_driver::CoupledSampler)
/// when coupled sampling is active, falling back to legacy [`TokenSampler`](xedeek_runtime::sampler::TokenSampler).
///
/// Writes the resulting [`DraftDist`](xedeek_runtime::sampler::DraftDist) into `ctx.ddists[step]`
/// and returns `(draft_tok, draft_prob)`.
pub(crate) fn sample_mtp_topk_draft(
    ctx: &mut DraftRoundCtx<'_, '_, '_>,
    step: usize,
    (vals, ids): (&[f32], &[i32]),
    draft_rec: &mut Vec<i32>,
    penalty_window: usize,
) -> Result<(i32, f32), EngineError> {
    if ctx.is_greedy() && !ctx.has_mask() {
        return Err(EngineError::Runtime("TopK64 draft without sampler".into()));
    }
    Ok(ctx.sample_topk_step(step, vals, ids, draft_rec, penalty_window))
}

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

fn default_mtp_gate_config(max_k: usize, baseline_itl_ms: Option<f64>) -> SpecRuntimeGateConfig {
    SpecRuntimeGateConfig {
        max_k,
        min_k: 1,
        baseline_itl_ms,
        ..SpecRuntimeGateConfig::default()
    }
}

/// Dual-loop optimal-stopping controller for native MTP (`k in 0..=3`) backed by [`SpecRuntimeGate`].
#[derive(Clone, Debug)]
pub struct MtpAdaptiveKController {
    mode: AdaptiveKMode,
    max_k: usize,
    gate: SpecRuntimeGate,
    v0_prior_ms: f64,
    v0: EmaTiming,
    v1: EmaTiming,
    v_slope: EmaTiming,
    d1: EmaTiming,
    d_self: EmaTiming,
    cal_scale: f64,
}

impl MtpAdaptiveKController {
    /// Constructs a controller with scale-invariant Roofline cold-start priors derived from
    /// `active_weight_bytes / vram_bw_gb_s` (plus per-layer launch floor), converging via live EMA.
    #[must_use]
    pub fn from_roofline(
        mode: AdaptiveKMode,
        max_k: usize,
        active_weight_bytes: u64,
        vram_bw_gb_s: f64,
        num_layers: usize,
    ) -> Self {
        let bw = vram_bw_gb_s.max(1.0);
        let transfer_ms = (active_weight_bytes as f64) / (bw * 1e6);
        let launch_ms = 0.04 * (num_layers as f64);
        let v0_prior = (transfer_ms + launch_ms).max(1.0);
        Self::from_v0_prior(mode, max_k, v0_prior)
    }

    fn from_v0_prior(mode: AdaptiveKMode, max_k: usize, v0_prior_ms: f64) -> Self {
        let clamped_k = max_k.clamp(1, MTP_MAX_K);
        let v0 = if v0_prior_ms.is_finite() && v0_prior_ms > 0.0 {
            v0_prior_ms
        } else {
            COLD_START_V0_FALLBACK_MS
        };
        Self {
            mode,
            max_k: clamped_k,
            // Do not seed SpecRuntimeGate with a static prior: wait for live M=1 calibration
            // so slower or offloaded models never falsely trip on cold-start estimates.
            gate: SpecRuntimeGate::new(default_mtp_gate_config(clamped_k, None)),
            v0_prior_ms: v0,
            v0: EmaTiming::new(v0),
            v1: EmaTiming::new(v0 * COLD_START_V1_RATIO),
            v_slope: EmaTiming::new(v0 * COLD_START_V_SLOPE_RATIO),
            d1: EmaTiming::new(v0 * COLD_START_D1_RATIO),
            d_self: EmaTiming::new(v0 * COLD_START_D_SELF_RATIO),
            cal_scale: 1.0,
        }
    }

    #[must_use]
    pub fn new(mode: AdaptiveKMode, max_k: usize) -> Self {
        Self::from_v0_prior(mode, max_k, COLD_START_V0_FALLBACK_MS)
    }

    /// Replaces the embedded [`SpecRuntimeGate`] configuration (clamping `max_k` to `MTP_MAX_K`).
    #[cfg(test)]
    #[must_use]
    pub fn with_gate_config(mut self, mut cfg: SpecRuntimeGateConfig) -> Self {
        cfg.max_k = cfg.max_k.clamp(1, self.max_k);
        self.gate = SpecRuntimeGate::new(cfg);
        self
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, AdaptiveKMode::Off)
    }

    /// Returns `true` once a live `M=1` or explicitly seeded baseline ITL exists in the gate.
    #[must_use]
    pub const fn has_baseline_itl(&self) -> bool {
        self.gate.has_baseline_itl()
    }

    /// Current pure-decode baseline ITL estimate in ms/tok from [`SpecRuntimeGate`].
    #[cfg(test)]
    #[must_use]
    pub const fn baseline_itl_ms(&self) -> Option<f64> {
        self.gate.baseline_itl_ms()
    }

    /// Dynamic minimum viable draft length from [`SpecRuntimeGate`] (`None` if no `k` can win).
    #[cfg(test)]
    #[must_use]
    pub fn k_min_viable(&self) -> Option<usize> {
        self.gate.k_min_viable()
    }

    /// Current operating state of the embedded [`SpecRuntimeGate`].
    #[cfg(test)]
    #[must_use]
    pub const fn gate_state(&self) -> SpecGateState {
        self.gate.state()
    }

    /// Resets prompt/language-dependent state while preserving learned hardware draft/verify
    /// timing EMAs and [`SpecRuntimeGate`]'s baseline + per-`K` timing curves.
    pub fn reset_for_request(&mut self) {
        self.cal_scale = 1.0;
        self.gate.reset_for_request();
    }

    #[must_use]
    pub fn estimated_v_ms(&self, k: usize) -> f64 {
        let p_v0 = self.v0_prior_ms;
        let p_v1 = p_v0 * COLD_START_V1_RATIO;
        let p_slope = p_v0 * COLD_START_V_SLOPE_RATIO;
        let pick = |a: EmaTiming, b: EmaTiming, da: f64, db: f64| match (a.cnt > 0, b.cnt > 0) {
            (true, _) => a.hat,
            (false, true) => (da * (b.hat / db)).max(MIN_DELTA_T_MS),
            (false, false) => da,
        };
        let (v0, v1) = (
            pick(self.v0, self.v1, p_v0, p_v1),
            pick(self.v1, self.v0, p_v1, p_v0),
        );
        let slope = if self.v_slope.cnt > 0 {
            self.v_slope.hat
        } else {
            (p_slope * (v1 / p_v1)).max(MIN_DELTA_T_MS)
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

    #[cfg(test)]
    #[must_use]
    pub fn break_even_alpha_1(&self) -> f64 {
        (self.delta_t_ms(1) / self.estimated_t_ms(0)).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn calibrated_alpha(&self, p: f64) -> f64 {
        (clamp_prob(p).powf(PROB_GAMMA) * self.cal_scale).clamp(0.0, 1.0)
    }

    /// Plans `(budget_k, is_probe)` for the upcoming round given `avail_k` remaining slots,
    /// consulting [`SpecRuntimeGate`] as the sole macro-gating and circuit-breaker authority.
    #[must_use]
    pub fn plan_max_k(&self, avail_k: usize) -> (usize, bool) {
        let cap = self.max_k.min(avail_k);
        if cap == 0 || !self.is_enabled() {
            return (cap, false);
        }
        match self.gate.plan(cap) {
            SpecGatePlan::Draft { max_k, is_probe } => (max_k, is_probe),
            SpecGatePlan::BypassToOrdinary => (0, false),
        }
    }

    /// Returns whether `SpecRuntimeGate` permits a zero-cost `PromptLookupIndex` burst of length
    /// `k` (`1..=7`): always allowed when adaptive gating is off, and gated out once the runtime
    /// circuit breaker permanently disables speculation for the request.
    #[must_use]
    pub fn allows_lookup(&self, k: usize) -> bool {
        if k == 0 {
            return false;
        }
        if !self.is_enabled() {
            return true;
        }
        !matches!(self.gate.state(), SpecGateState::Disabled)
    }

    /// Records a completed `PromptLookupIndex` verification burst (`draft_ms = 0.0`) without
    /// perturbing neural MTP calibration (`d1`, `d_self`, `cal_scale`).
    pub fn observe_lookup_round(&mut self, k: usize, accepted: usize, verify_ms: f64) {
        if k == 0 || !self.is_enabled() {
            return;
        }
        self.gate.observe_spec_round(k, accepted, 0.0, verify_ms);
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
        let floor_k = self.gate.k_min_viable().unwrap_or(1).min(max_j);
        let s_j = s.survival * self.calibrated_alpha(f64::from(p_j));
        if j > floor_k
            && s_j
                <= (s.expected_emitted / (self.estimated_t_ms(j - 1) + self.d_self.hat))
                    * self.delta_v_ms(j)
        {
            return DraftStepDecision::StopDrop;
        }
        (s.accepted_k, s.survival, s.expected_emitted) = (j, s_j, s.expected_emitted + s_j);
        if j >= max_j
            || (j >= floor_k
                && s.survival * LOOKAHEAD_DISCOUNT
                    <= (s.expected_emitted / self.estimated_t_ms(j)) * self.delta_t_ms(j + 1))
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
        if !is_probe && matches!(self.gate.state(), SpecGateState::Active { .. }) {
            for (i, &p) in step_probs[..(acc + 1).min(k)].iter().enumerate() {
                let base = clamp_prob(f64::from(p)).powf(PROB_GAMMA);
                let pred = (base * self.cal_scale).clamp(0.0, 1.0);
                self.cal_scale = (self.cal_scale
                    + CAL_LR * base * (f64::from(u8::from(i < acc)) - pred))
                    .clamp(0.45, 1.50);
            }
        }
        self.gate
            .observe_spec_round(k, acc, d1_ms + d_self_ms, verify_ms);
    }

    /// Slow-loop update after a `k = 0` (`M = 1`) decode step.
    pub fn observe_bypass_round(&mut self, round_ms: f64, was_controller_bypass: bool) {
        self.observe_verify_timing(0, round_ms);
        if !self.is_enabled() {
            return;
        }
        if was_controller_bypass || matches!(self.gate.state(), SpecGateState::Active { .. }) {
            self.gate.observe_ordinary_step(round_ms);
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
        let expected_be = COLD_START_D1_RATIO + (COLD_START_V1_RATIO - 1.0);
        assert!((c.break_even_alpha_1() - expected_be).abs() < 1e-4);

        let r = MtpAdaptiveKController::from_roofline(
            AdaptiveKMode::Calibrated,
            3,
            8_000_000_000,
            400.0,
            40,
        );
        // 8 GB / 400 GB/s = 20.0 ms + 40 * 0.04 ms = 21.6 ms.
        assert!((r.estimated_v_ms(0) - 21.6).abs() < 1e-6);
        assert!((r.break_even_alpha_1() - expected_be).abs() < 1e-4);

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
    fn spec_runtime_gate_shrinks_k_circuit_breaks_and_isolates_probes() {
        let mut c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3).with_gate_config(
            SpecRuntimeGateConfig {
                max_k: 3,
                min_k: 1,
                baseline_itl_ms: Some(7.65),
                min_warmup_rounds: 2,
                consec_zero_trip: 6,
                cooldown_steps: 3,
                max_reprobe_failures: 2,
                ..SpecRuntimeGateConfig::default()
            },
        );
        // High-ROI rounds keep K = 3 active.
        repeat_spec_rounds(
            &mut c,
            3,
            (&[0.95, 0.90, 0.85], 2, 0.85, 1.30, 2, 12.25, false),
        );
        assert_eq!(c.plan_max_k(3), (3, false));

        // Negative-ROI rounds fill the rolling window and step K down: 3 -> 2 -> 1.
        repeat_spec_rounds(
            &mut c,
            6,
            (&[0.50, 0.40, 0.30], 1, 0.85, 1.30, 2, 15.0, false),
        );
        assert_eq!(c.plan_max_k(3), (2, false));
        repeat_spec_rounds(&mut c, 2, (&[0.50, 0.40], 1, 0.85, 0.65, 1, 15.0, false));
        assert_eq!(c.plan_max_k(3), (1, false));

        // Consecutive zero-acceptance rounds trip CircuitOpen immediately.
        repeat_spec_rounds(&mut c, 6, (&[0.40], 0, 0.85, 0.0, 0, 9.35, false));
        assert!(matches!(c.gate_state(), SpecGateState::CircuitOpen { .. }));
        assert_eq!(c.plan_max_k(3), (0, false));

        // Cooldown ticks on controller bypasses and triggers a min_k=1 probe isolating cal_scale.
        let cal_before = c.cal_scale;
        repeat_bypass_rounds(&mut c, 3, 7.65, true);
        assert_eq!(c.plan_max_k(3), (1, true));
        c.observe_spec_round(&[0.85], 0, 0.85, 0.0, 0, 9.35, true);
        assert!(matches!(
            c.gate_state(),
            SpecGateState::CircuitOpen {
                reprobe_failures: 1,
                ..
            }
        ));
        assert!((c.cal_scale - cal_before).abs() < 1e-12);

        // Exponential backoff (3 * 2 = 6 steps) then a successful probe restores Active { max_k: 1 }.
        repeat_bypass_rounds(&mut c, 6, 7.65, true);
        assert_eq!(c.plan_max_k(3), (1, true));
        c.observe_spec_round(&[0.85], 1, 0.85, 0.0, 0, 9.35, true);
        assert_eq!(c.gate_state(), SpecGateState::Active { max_k: 1 });
        assert_eq!(c.plan_max_k(3), (1, false));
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
        assert_eq!(c.gate_state(), SpecGateState::Active { max_k: 3 });

        let mut off = MtpAdaptiveKController::new(AdaptiveKMode::Off, 2);
        repeat_spec_rounds(&mut off, 15, (&[0.10, 0.10], 0, 0.90, 1.15, 1, 10.8, false));
        assert_eq!(off.gate_state(), SpecGateState::Active { max_k: 2 });
        assert_eq!(off.plan_max_k(3), (2, false));
    }

    #[test]
    fn cold_start_does_not_mistrip_slower_model_on_hardcoded_prior() {
        let mut c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3);
        assert!(!c.has_baseline_itl());
        assert_eq!(c.baseline_itl_ms(), None);

        // On a 10.6 ms model, 8.075 ms/tok (k=3, acc=1 -> 16.15ms / 2) is a 1.31x speedup,
        // but a hardcoded 7.65 ms prior would compute 0.947x < 0.98 and falsely shrink/trip.
        repeat_spec_rounds(
            &mut c,
            8,
            (&[0.70, 0.60, 0.50], 1, 0.85, 1.30, 2, 14.0, false),
        );
        assert_eq!(c.gate_state(), SpecGateState::Active { max_k: 3 });
        assert_eq!(c.plan_max_k(3), (3, false));

        // Live M=1 step calibrates real baseline ITL (10.64 ms) and preserves healthy K=3.
        c.observe_bypass_round(10.64, false);
        assert!(c.has_baseline_itl());
        assert!((c.baseline_itl_ms().unwrap() - 10.64).abs() < 1e-6);
        repeat_spec_rounds(
            &mut c,
            4,
            (&[0.70, 0.60, 0.50], 1, 0.85, 1.30, 2, 14.0, false),
        );
        assert_eq!(c.gate_state(), SpecGateState::Active { max_k: 3 });
    }

    #[test]
    fn mtp_cliff_curve_anchors_floor_and_preserves_learned_timings() {
        let mut c = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3).with_gate_config(
            SpecRuntimeGateConfig {
                max_k: 3,
                min_k: 1,
                baseline_itl_ms: None,
                min_warmup_rounds: 2,
                cooldown_steps: 2,
                max_reprobe_failures: 2,
                ..SpecRuntimeGateConfig::default()
            },
        );
        c.observe_bypass_round(10.6, false);

        // Learn cliff curve: t(3)=35.15, t(2)=32.50, t(1)=28.85 vs v(0)=10.6 -> k_min_viable=3.
        repeat_spec_rounds(&mut c, 2, (&[0.6, 0.5, 0.4], 1, 0.85, 1.30, 2, 33.0, false));
        c.observe_spec_round(&[0.6, 0.5], 1, 0.85, 0.65, 1, 31.0, false);
        c.observe_spec_round(&[0.6], 1, 0.85, 0.0, 0, 28.0, false);
        assert_eq!(c.k_min_viable(), Some(3));
        assert!(matches!(c.gate_state(), SpecGateState::CircuitOpen { .. }));

        // Cooldown reprobes directly at k=3 (not k=1).
        repeat_bypass_rounds(&mut c, 2, 10.6, true);
        assert_eq!(c.plan_max_k(3), (3, true));

        // Fast-loop Bellman stopping never truncates below k_min_viable = 3.
        let mut sess = MtpDraftSession::new();
        assert_eq!(c.evaluate_step(&mut sess, 0.50, 3), Continue);
        assert_eq!(c.evaluate_step(&mut sess, 0.25, 3), Continue);
        assert_eq!(c.evaluate_step(&mut sess, 0.25, 3), StopKeep);
        assert_eq!(sess.accepted_k, 3);

        // Reset across requests keeps learned d1/d_self/v0/t(k) and skips k=1 death loop.
        let d1_before = c.d1.hat;
        let d_self_before = c.d_self.hat;
        c.reset_for_request();
        assert_eq!(c.k_min_viable(), Some(3));
        assert!((c.d1.hat - d1_before).abs() < 1e-12);
        assert!((c.d_self.hat - d_self_before).abs() < 1e-12);
        assert_eq!(c.plan_max_k(3), (3, false));
        repeat_spec_rounds(&mut c, 2, (&[0.6, 0.5, 0.4], 1, 0.85, 1.30, 2, 33.0, false));
        assert!(matches!(c.gate_state(), SpecGateState::CircuitOpen { .. }));
    }
}
