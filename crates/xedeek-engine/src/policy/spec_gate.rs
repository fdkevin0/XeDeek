//! Runtime acceptance-rate + measured-ITL feedback gate complementing static
//! [`crate::policy::spec_roofline`] gating.
//!
//! Tracks rolling speculative acceptance rate and per-token latency (`ITL = round_ms / emitted`)
//! against the measured (or roofline-seeded) pure autoregressive baseline `M=1` ITL:
//! - Dynamically shrinks draft length `K` when speculative efficiency degrades.
//! - Circuit-breaks back to ordinary `M=1` decode when net throughput drops below the baseline
//!   (or after consecutive zero-acceptance rounds), measuring live baseline ITL during cooldown.
//! - Periodically re-probes at `min_k` with exponential backoff and cleanly disables speculation
//!   for the remainder of the request after repeated failed probes.

use crate::policy::spec_roofline::SpecRooflineVerdict;

const MAX_WINDOW: usize = 16;
const MAX_SPEC_K: usize = 7;
const STALL_OUTLIER_MULT: f64 = 3.0;
const BASELINE_EMA_ALPHA: f64 = 0.20;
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
    inferred_base_ms: f64,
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

    /// Resets per-request acceptance and circuit-breaker state while keeping live baseline ITL.
    pub fn reset_for_request(&mut self) {
        self.state = SpecGateState::Active {
            max_k: self.cfg.max_k,
        };
        self.clear_window();
        self.rounds_since_change = 0;
        self.consec_zero = 0;
    }

    /// Current controller state.
    #[must_use]
    pub const fn state(&self) -> SpecGateState {
        self.state
    }

    /// Current pure-decode baseline ITL estimate in ms/tok (measured live or seeded from roofline).
    #[must_use]
    pub fn baseline_itl_ms(&self) -> Option<f64> {
        if let Some(b) = self.measured_base_itl_ms {
            return Some(b);
        }
        if self.ring_len == 0 {
            return None;
        }
        let sum: f64 = self.ring[..self.ring_len]
            .iter()
            .map(|s| s.inferred_base_ms)
            .sum();
        let mean = sum / (self.ring_len as f64);
        (mean.is_finite() && mean > 0.0).then_some(mean)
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
            SpecGateState::Active { max_k } => SpecGatePlan::Draft {
                max_k: max_k.min(avail_k),
                is_probe: false,
            },
            SpecGateState::Reprobe { .. } => SpecGatePlan::Draft {
                max_k: self.cfg.min_k.min(avail_k),
                is_probe: true,
            },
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
        // Conservative lower-bound estimate of single-token target latency when no prior/M=1 sample exists.
        let inferred_base_ms = v_ms / (1.0 + 0.12 * (proposed_k as f64));

        match self.state {
            SpecGateState::Reprobe { reprobe_failures } => {
                self.finish_reprobe(reprobe_failures, acc, emitted, round_ms, inferred_base_ms);
            }
            SpecGateState::Active { max_k } => {
                self.observe_active_round(
                    max_k,
                    RoundSample {
                        proposed_k,
                        accepted: acc,
                        emitted,
                        round_ms,
                        inferred_base_ms,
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
        if self.cfg.cooldown_steps == 0 || reprobe_failures >= self.cfg.max_reprobe_failures {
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
            if max_k > self.cfg.min_k {
                self.state = SpecGateState::Active { max_k: max_k - 1 };
                self.clear_window();
                self.rounds_since_change = 0;
            } else {
                self.enter_circuit_open(0);
            }
        } else if speedup < self.cfg.shrink_speedup_threshold && max_k > self.cfg.min_k {
            self.state = SpecGateState::Active { max_k: max_k - 1 };
            self.clear_window();
            self.rounds_since_change = 0;
        } else if speedup >= self.cfg.recover_speedup_threshold
            && self.rolling_accept_rate() >= 0.50
            && max_k < self.cfg.max_k
        {
            self.state = SpecGateState::Active { max_k: max_k + 1 };
            self.clear_window();
            self.rounds_since_change = 0;
        }
    }

    fn finish_reprobe(
        &mut self,
        reprobe_failures: u32,
        accepted: usize,
        emitted: usize,
        round_ms: f64,
        inferred_base_ms: f64,
    ) {
        let probe_itl = round_ms / (emitted as f64);
        let base_itl = self.measured_base_itl_ms.unwrap_or(inferred_base_ms);
        let probe_ok = accepted >= 1
            && probe_itl > 0.0
            && (base_itl / probe_itl) >= self.cfg.trip_speedup_threshold;
        if probe_ok {
            self.clear_window();
            self.rounds_since_change = 0;
            self.consec_zero = 0;
            self.state = SpecGateState::Active {
                max_k: self.cfg.min_k,
            };
        } else {
            self.enter_circuit_open(reprobe_failures.saturating_add(1));
        }
    }
}
