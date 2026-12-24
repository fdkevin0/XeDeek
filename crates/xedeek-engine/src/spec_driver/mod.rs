//! Shared speculative-decoding round machinery used by the DFlash2 (`causal_actor`,
//! `flash_next`), EAGLE-3, and prefix-cached runners: prompt-lookup / chain indexes,
//! drafting helpers, lossless verification, and per-round adaptive-k / cooldown policy.

use std::time::Instant;

use crate::causal_target::{SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M};
use crate::dflash2::loader::DFLASH2_TOPK;
use crate::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::{
    dflash2_survival_cutoff, sample_dflash2_stochastic_draft, truncate_draft_by_confidence,
    AdaptiveKController, ChainLookupIndex, DraftStepSampler, PromptLookupIndex,
    CHAIN_DEFAULT_MIN_MATCH_LEN,
};
use crate::EngineError;
use xedeek_runtime::api::{GenerateRequest, StopTokens};
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};

/// State at a committed speculative boundary. The sampler owns the RNG cursor, which
/// cannot be reconstructed from token counts after draft and rejection sampling.
pub(crate) struct SpecContinuation {
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) generated: Vec<i32>,
    pub(crate) recent: Vec<i32>,
    pub(crate) sampler: Option<TokenSampler>,
    pub(crate) t_dec: Instant,
    pub(crate) stats: SpeculativeStats,
    pub(crate) cache_tier: i32,
    pub(crate) cached_tokens: usize,
    pub(crate) restore_ms: f64,
}

struct SamplerBridge<'a>(&'a mut TokenSampler);
impl DraftStepSampler for SamplerBridge<'_> {
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDist {
        self.0
            .build_draft_dist_from_topk(topk_vals, topk_ids, recent_tokens)
    }
    fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        self.0.sample_from_draft_dist(dist)
    }
}

/// Clamps maximum speculative burst `k` (`<= 7`) to remaining target and draft context.
#[inline]
pub(crate) fn clamp_spec_max_k(
    target_max_ctx: usize,
    draft_max_ctx: usize,
    block_size: usize,
    cur_pos: usize,
) -> usize {
    7.min(target_max_ctx.saturating_sub(cur_pos + 1))
        .min(draft_max_ctx.saturating_sub(cur_pos + block_size))
}

/// Repenalty window of recently seen tokens (prompt tail) for stochastic sampling.
pub(crate) fn initial_recent(prompt: &[i32], sampling: &SamplingParams, extra: usize) -> Vec<i32> {
    let mut recent = Vec::new();
    if !sampling.is_pure_greedy() && sampling.penalty_window > 0 {
        recent.reserve(prompt.len().min(sampling.penalty_window) + extra);
        copy_recent_window(&mut recent, prompt, sampling.penalty_window);
    }
    recent
}

pub(crate) fn copy_recent_window(dst: &mut Vec<i32>, src: &[i32], window: usize) {
    dst.clear();
    if window > 0 && !src.is_empty() {
        dst.extend_from_slice(&src[src.len().saturating_sub(window)..]);
    }
}

#[inline]
pub(crate) fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

#[inline]
pub(crate) const fn prefill_tail_len(suffix_len: usize) -> usize {
    if suffix_len > 128 {
        64
    } else {
        suffix_len
    }
}

pub(crate) fn new_sampler_from_params(sampling: &SamplingParams) -> Option<TokenSampler> {
    (!sampling.is_pure_greedy()).then(|| TokenSampler::new(sampling.clone()))
}

pub(crate) fn new_sampler(req: &GenerateRequest) -> Option<TokenSampler> {
    new_sampler_from_params(&req.sampling)
}

pub(crate) fn sample_or_argmax(
    sampler: Option<&mut TokenSampler>,
    argmax: i32,
    logits: Option<Vec<f32>>,
    recent: &[i32],
) -> i32 {
    match (sampler, logits) {
        (Some(smp), Some(mut l)) => smp.sample(&mut l, recent),
        _ => argmax,
    }
}

/// A target-only step must keep sampling with the same history even when the draft no longer fits.
pub(crate) fn decode_target_only(
    sampler: Option<&mut TokenSampler>,
    recent: &[i32],
    decode: impl FnOnce(bool) -> Result<(i32, Option<Vec<f32>>), EngineError>,
) -> Result<i32, EngineError> {
    let (argmax, logits) = decode(sampler.is_some())?;
    Ok(sample_or_argmax(sampler, argmax, logits, recent))
}

/// Prompt-lookup and optional chain-lookup indexes of one request, borrowed from the runner's state.
pub(crate) struct SpecIndexes<'a> {
    lookup: &'a mut PromptLookupIndex,
    chain: Option<&'a mut ChainLookupIndex>,
    use_lookup: bool,
    lookup_chain: usize,
}

impl<'a> SpecIndexes<'a> {
    pub(crate) fn new(
        lookup: &'a mut PromptLookupIndex,
        chain: &'a mut ChainLookupIndex,
        cfg: &SpecDecodeConfig,
    ) -> Self {
        Self {
            lookup,
            chain: (cfg.use_prompt_lookup && cfg.lookup_chain > 0).then_some(chain),
            use_lookup: cfg.use_prompt_lookup,
            lookup_chain: cfg.lookup_chain,
        }
    }

    pub(crate) fn prompt_lookup_only(lookup: &'a mut PromptLookupIndex, use_lookup: bool) -> Self {
        Self {
            lookup,
            chain: None,
            use_lookup,
            lookup_chain: 0,
        }
    }

    pub(crate) fn push(&mut self, tok: i32) {
        if self.use_lookup {
            self.lookup.push(tok);
        }
        if let Some(chain) = self.chain.as_deref_mut() {
            chain.push(tok);
        }
    }

    /// Appends `tok` to `generated` (and `recent` when `track_recent`) and both indexes.
    pub(crate) fn emit(
        &mut self,
        generated: &mut Vec<i32>,
        recent: &mut Vec<i32>,
        track_recent: bool,
        tok: i32,
    ) {
        generated.push(tok);
        self.push(tok);
        if track_recent {
            recent.push(tok);
        }
    }

    /// Indexes `prompt` and emits the prefill-produced `first_tok` (already in `recent` if sampled).
    pub(crate) fn begin(&mut self, prompt: &[i32], generated: &mut Vec<i32>, first_tok: i32) {
        for &t in prompt {
            self.push(t);
        }
        generated.push(first_tok);
        self.push(first_tok);
    }

    /// Fills the anchor and matching continuation, including single-token hits for Inkling.
    pub(crate) fn lookup_draft_greedy(
        &mut self,
        max_dk: usize,
        max_rem: usize,
        cur_tok: i32,
        batch: &mut [i32; 8],
    ) -> usize {
        if !self.use_lookup {
            return 0;
        }
        let k = self.lookup.match_draft(max_dk, max_rem, &mut batch[1..]);
        if k > 0 {
            batch[0] = cur_tok;
        }
        k
    }

    /// Fills `batch[1..]` from the prompt-lookup index; returns `k >= 2` on a hit, else `0`.
    pub(crate) fn lookup_draft(
        &mut self,
        max_dk: usize,
        max_rem: usize,
        cur_tok: i32,
        batch: &mut [i32; 8],
        ddists: &mut [DraftDist; 8],
        greedy: bool,
    ) -> usize {
        let k = self.lookup_draft_greedy(max_dk, max_rem, cur_tok, batch);
        if k < 2 {
            return 0;
        }
        if !greedy {
            for (d, &t) in ddists.iter_mut().zip(&batch[1..=k]) {
                *d = DraftDist::point_mass(t);
            }
        }
        k
    }

    /// Appends chain-lookup continuations after `k` neural draft tokens (`max_rem` bounds the
    /// total burst); returns the new `k`.
    pub(crate) fn extend_chain(
        &mut self,
        k: usize,
        max_rem: usize,
        batch: &mut [i32; 8],
        ddists: &mut [DraftDist; 8],
        greedy: bool,
    ) -> usize {
        let Some(chain) = self.chain.as_deref_mut() else {
            return k;
        };
        if k >= max_rem {
            return k;
        }
        let mut app = [0i32; 7];
        let n = chain.extend_after_draft(
            &batch[1..=k],
            &mut app[..self.lookup_chain.min(max_rem - k)],
            CHAIN_DEFAULT_MIN_MATCH_LEN,
        );
        batch[1 + k..1 + k + n].copy_from_slice(&app[..n]);
        if !greedy {
            for t in k..k + n {
                ddists[t] = DraftDist::point_mass(batch[t + 1]);
            }
        }
        k + n
    }
}

/// Confidence-truncates / stochastically re-samples a DFlash2 block draft already written
/// to `batch[1..=k]`, then chain-extends it. Returns the final burst length.
#[allow(
    clippy::too_many_arguments,
    reason = "per-round scratch buffers are owned by the runner loops"
)]
pub(crate) fn finish_dflash2_draft(
    dflash2: &mut DFlash2Runner,
    idx: &mut SpecIndexes<'_>,
    sampler: Option<&mut TokenSampler>,
    cur_tok: i32,
    mut k: usize,
    max_rem: usize,
    cutoff: f32,
    penalty_window: usize,
    recent: &[i32],
    draft_recent: &mut Vec<i32>,
    step_probs: &[f32],
    batch: &mut [i32; 8],
    ddists: &mut [DraftDist; 8],
) -> usize {
    let greedy = sampler.is_none();
    let min_keep = k.min(2);
    match sampler {
        None if cutoff > 0.0 => {
            k = truncate_draft_by_confidence(&step_probs[..k], cutoff, min_keep);
        }
        None => {}
        Some(smp) => {
            copy_recent_window(draft_recent, recent, penalty_window);
            let (u_vals, u_ids, gates, selector) = dflash2.draft_outputs_and_selector_mut();
            k = sample_dflash2_stochastic_draft(
                &mut SamplerBridge(smp),
                selector,
                cur_tok,
                u_vals,
                u_ids,
                Some(gates),
                k,
                DFLASH2_TOPK,
                cutoff,
                draft_recent,
                penalty_window > 0,
                &mut batch[1..],
                ddists,
                min_keep,
            );
        }
    }
    idx.extend_chain(k, max_rem, batch, ddists, greedy)
}

/// Outcome of verifying one drafted burst.
pub(crate) struct Verified {
    pub accepted: usize,
    pub all_accepted: bool,
    pub hit_eos: bool,
    pub cur_tok: i32,
}

/// Counts the leading greedy-accepted draft tokens (`verify_argmax[i] == draft_tokens[i]`).
#[inline]
pub(crate) fn count_greedy_accepted(draft_tokens: &[i32], verify_argmax: &[i32]) -> usize {
    draft_tokens
        .iter()
        .zip(verify_argmax.iter())
        .take_while(|(d, v)| d == v)
        .count()
}

/// Records draft and prompt-lookup round counters on `stats`.
#[inline]
pub(crate) fn record_draft_round_stats(
    stats: &mut SpeculativeStats,
    used_lookup: bool,
    k: usize,
    accepted: usize,
) {
    if used_lookup {
        stats.lookup_rounds += 1;
        stats.lookup_accepted += accepted;
    }
    stats.total_draft_proposed += k;
    stats.total_draft_accepted += accepted;
}

/// Emits greedy-verified argmax tokens `verify_argmax[..=accepted]` into `generated` and `idx`,
/// advancing `cur_pos` and stopping at any terminal token, `max_new_tokens`, or `max_ctx`.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors greedy verify_round state transitions"
)]
pub(crate) fn emit_greedy_verified(
    idx: &mut SpecIndexes<'_>,
    verify_argmax: &[i32],
    accepted: usize,
    generated: &mut Vec<i32>,
    cur_pos: &mut usize,
    max_new_tokens: usize,
    max_ctx: usize,
    stops: StopTokens<'_>,
    mut cur_tok: i32,
) -> Verified {
    let start = generated.len();
    let mut hit_eos = false;
    for &tok in &verify_argmax[..=accepted] {
        generated.push(tok);
        idx.push(tok);
        cur_tok = tok;
        *cur_pos += 1;
        hit_eos = stops.contains(tok);
        if hit_eos || generated.len() >= max_new_tokens || *cur_pos >= max_ctx {
            break;
        }
    }
    Verified {
        accepted: accepted.min(generated.len() - start),
        all_accepted: generated.len() - start == verify_argmax.len(),
        hit_eos,
        cur_tok,
    }
}

/// Greedy or Leviathan verification of `batch[1..=k]` against Target top-k rows
/// (`vvals`/`vids`), emitting accepted tokens plus the correction/bonus token.
#[allow(
    clippy::too_many_arguments,
    reason = "per-round scratch buffers are owned by the runner loops"
)]
pub(crate) fn verify_round(
    idx: &mut SpecIndexes<'_>,
    k: usize,
    batch: &[i32; 8],
    vvals: &[f32],
    vids: &[i32],
    ddists: &[DraftDist; 8],
    mut sampler: Option<&mut TokenSampler>,
    recent: &mut Vec<i32>,
    generated: &mut Vec<i32>,
    max_new_tokens: usize,
    stops: StopTokens<'_>,
    mut cur_tok: i32,
) -> Verified {
    let track_recent = sampler.is_some();
    let (mut accepted, mut all_accepted, mut hit_eos) = (0usize, true, false);
    for (i, &draft_tok) in batch[1..=k].iter().enumerate() {
        let r = i * LM_VERIFY_TOPK;
        let (acc, tok) = match sampler.as_deref_mut() {
            Some(smp) => {
                let res = smp.verify_draft_from_topk(
                    &vvals[r..r + LM_VERIFY_TOPK],
                    &vids[r..r + LM_VERIFY_TOPK],
                    draft_tok,
                    &ddists[i],
                    recent,
                );
                (res.accepted, res.token)
            }
            None => (vids[r] == draft_tok, vids[r]),
        };
        idx.emit(generated, recent, track_recent, tok);
        cur_tok = tok;
        accepted += usize::from(acc);
        hit_eos = stops.contains(tok);
        if !acc || hit_eos || generated.len() >= max_new_tokens {
            all_accepted = false;
            break;
        }
    }
    if all_accepted && generated.len() < max_new_tokens {
        let r = k * LM_VERIFY_TOPK;
        cur_tok = sampler.map_or(vids[r], |smp| {
            smp.sample_from_topk(
                &vvals[r..r + LM_VERIFY_TOPK],
                &vids[r..r + LM_VERIFY_TOPK],
                recent,
            )
        });
        idx.emit(generated, recent, track_recent, cur_tok);
        hit_eos = stops.contains(cur_tok);
    }
    Verified {
        accepted,
        all_accepted,
        hit_eos,
        cur_tok,
    }
}

/// One verified round as seen by the policy.
pub(crate) struct RoundReport {
    pub used_lookup: bool,
    pub planned_k: usize,
    pub k: usize,
    pub accepted: usize,
    pub all_accepted: bool,
    pub draft_ms: f64,
    pub verify_ms: f64,
}

/// Lookup cooldown and survival cutoff carried across rounds.
pub(crate) struct RoundPolicy {
    cooldown: usize,
    cutoff: f32,
    draft_conf: f32,
}

impl RoundPolicy {
    pub(crate) fn new(draft_conf: f32) -> Self {
        Self {
            cooldown: 0,
            cutoff: draft_conf,
            draft_conf,
        }
    }

    pub(crate) fn lookup_ready(&self) -> bool {
        self.cooldown == 0
    }

    pub(crate) fn cutoff(&self) -> f32 {
        self.cutoff
    }

    /// Feeds one round into `adaptive`, the cooldown/cutoff, and `stats` (lookup + draft counters).
    pub(crate) fn observe(
        &mut self,
        adaptive: &mut AdaptiveKController,
        stats: &mut SpeculativeStats,
        r: &RoundReport,
    ) {
        record_draft_round_stats(stats, r.used_lookup, r.k, r.accepted);
        if r.used_lookup {
            if r.accepted == 0 {
                self.cooldown = 2;
            }
            adaptive.observe_lookup_round(r.accepted);
        } else {
            self.cooldown = self.cooldown.saturating_sub(1);
            adaptive.observe_neural_round_budgeted(
                r.planned_k as i32,
                r.k as i32,
                r.accepted as i32,
                r.draft_ms,
                r.verify_ms,
                r.all_accepted,
            );
            self.cutoff = dflash2_survival_cutoff(adaptive, r.planned_k, self.draft_conf);
        }
    }
}

/// Configuration for [`RooflineCostGate`] negative-speedup detection.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RooflineGateConfig {
    /// Baseline target-only `M=1` decode latency in milliseconds (`t_decode`).
    pub(crate) baseline_decode_ms: f64,
    /// Exponential moving average smoothing factor (`0.0..=1.0`).
    pub(crate) ema_alpha: f64,
    /// Minimum speculative rounds observed before bypass may engage.
    pub(crate) min_rounds: usize,
    /// Hysteresis multiplier: bypass engages when `spec_ms_per_tok >= t_decode * bypass_margin`.
    pub(crate) bypass_margin: f64,
    /// Target-only steps between periodic speculative recovery probes (`0` disables probing).
    pub(crate) probe_interval: usize,
}

impl Default for RooflineGateConfig {
    fn default() -> Self {
        Self {
            baseline_decode_ms: 10.0,
            ema_alpha: 0.25,
            min_rounds: 4,
            bypass_margin: 1.0,
            probe_interval: 8,
        }
    }
}

/// Explicit roofline cost gate detecting negative speculative speedup via
/// `(t_draft + t_verify) / emitted_tokens < t_decode`.
///
/// When smoothed effective ms/token exceeds `t_decode * bypass_margin`, the gate temporarily
/// bypasses speculation in favor of target-only `M=1` decoding and periodically probes
/// speculation again every `probe_interval` target-only steps so transient low-acceptance
/// stretches recover automatically.
#[derive(Debug, Clone)]
pub(crate) struct RooflineCostGate {
    cfg: RooflineGateConfig,
    t_decode_ms: f64,
    ema_round_ms: f64,
    ema_emitted: f64,
    spec_rounds: usize,
    bypass_active: bool,
    bypass_steps: usize,
}

impl RooflineCostGate {
    /// Creates a new roofline cost gate from `cfg`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "constructed by roofline-gated speculative loops and offline unit tests"
        )
    )]
    pub(crate) fn new(cfg: RooflineGateConfig) -> Self {
        let baseline = if cfg.baseline_decode_ms.is_finite() && cfg.baseline_decode_ms > 0.0 {
            cfg.baseline_decode_ms
        } else {
            1.0
        };
        let alpha = if cfg.ema_alpha.is_finite() {
            cfg.ema_alpha.clamp(0.01, 1.0)
        } else {
            0.25
        };
        let margin = if cfg.bypass_margin.is_finite() && cfg.bypass_margin > 0.0 {
            cfg.bypass_margin
        } else {
            1.0
        };
        Self {
            cfg: RooflineGateConfig {
                baseline_decode_ms: baseline,
                ema_alpha: alpha,
                bypass_margin: margin,
                ..cfg
            },
            t_decode_ms: baseline,
            ema_round_ms: 0.0,
            ema_emitted: 0.0,
            spec_rounds: 0,
            bypass_active: false,
            bypass_steps: 0,
        }
    }

    /// Pure single-round roofline profitability check:
    /// returns `true` iff `(draft_ms + verify_ms) / emitted_tokens < decode_ms`.
    #[inline]
    pub(crate) fn is_round_profitable(
        draft_ms: f64,
        verify_ms: f64,
        emitted_tokens: usize,
        decode_ms: f64,
    ) -> bool {
        if emitted_tokens == 0
            || !decode_ms.is_finite()
            || decode_ms <= 0.0
            || !draft_ms.is_finite()
            || !verify_ms.is_finite()
            || draft_ms < 0.0
            || verify_ms < 0.0
        {
            return false;
        }
        ((draft_ms + verify_ms) / (emitted_tokens as f64)) < decode_ms
    }

    /// Returns `true` when the upcoming round should run speculation (normal mode or recovery probe).
    #[inline]
    pub(crate) fn should_speculate(&self) -> bool {
        !self.bypass_active
            || (self.cfg.probe_interval > 0 && self.bypass_steps >= self.cfg.probe_interval)
    }

    /// Returns `true` while negative-speedup bypass is currently engaged.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_bypassed(&self) -> bool {
        self.bypass_active
    }

    /// Smoothed effective milliseconds per emitted token during speculative rounds.
    #[inline]
    pub(crate) fn effective_ms_per_tok(&self) -> Option<f64> {
        if self.spec_rounds == 0 || self.ema_emitted <= 0.0 {
            None
        } else {
            Some(self.ema_round_ms / self.ema_emitted)
        }
    }

    /// Estimated speedup ratio `t_decode / effective_spec_ms_per_tok` (`> 1.0` means profitable).
    #[cfg(test)]
    #[inline]
    pub(crate) fn estimated_speedup(&self) -> Option<f64> {
        self.effective_ms_per_tok()
            .filter(|&ms| ms > 0.0)
            .map(|ms| self.t_decode_ms / ms)
    }

    /// Updates smoothed round latency & emitted-token rate and toggles bypass if needed.
    pub(crate) fn observe_spec_round(&mut self, draft_ms: f64, verify_ms: f64, emitted: usize) {
        if !draft_ms.is_finite() || !verify_ms.is_finite() || draft_ms < 0.0 || verify_ms < 0.0 {
            return;
        }
        let round_ms = draft_ms + verify_ms;
        let emitted_f = emitted.max(1) as f64;
        if self.spec_rounds == 0 {
            self.ema_round_ms = round_ms;
            self.ema_emitted = emitted_f;
        } else {
            let a = self.cfg.ema_alpha;
            self.ema_round_ms = (1.0 - a) * self.ema_round_ms + a * round_ms;
            self.ema_emitted = (1.0 - a) * self.ema_emitted + a * emitted_f;
        }
        self.spec_rounds += 1;

        if self.bypass_active {
            // Probe round: exit bypass immediately if the probe was profitable.
            if Self::is_round_profitable(draft_ms, verify_ms, emitted, self.t_decode_ms) {
                self.bypass_active = false;
                self.bypass_steps = 0;
                self.ema_round_ms = round_ms;
                self.ema_emitted = emitted_f;
            } else {
                self.bypass_steps = 0;
            }
        } else if self.spec_rounds >= self.cfg.min_rounds {
            if let Some(ms_per_tok) = self.effective_ms_per_tok() {
                if ms_per_tok >= self.t_decode_ms * self.cfg.bypass_margin {
                    self.bypass_active = true;
                    self.bypass_steps = 0;
                }
            }
        }
    }

    /// Records a target-only `M=1` decode step, updating the baseline `t_decode` EMA and
    /// advancing the bypass probe counter.
    pub(crate) fn observe_decode_round(&mut self, decode_ms: f64) {
        if decode_ms.is_finite() && decode_ms > 0.0 {
            let a = self.cfg.ema_alpha;
            self.t_decode_ms = (1.0 - a) * self.t_decode_ms + a * decode_ms;
        }
        if self.bypass_active {
            self.bypass_steps += 1;
        }
    }
}

/// Metadata returned by [`SpecSession::draft_round`] describing the burst written into
/// `batch[1..=k]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftedBurst {
    /// Actual number of drafted candidate tokens in `batch[1..=k]` (`1..MAX_VERIFY_M`).
    pub(crate) k: usize,
    /// Planned burst length prior to confidence truncation / chain extension.
    pub(crate) planned_k: usize,
    /// `true` when the burst came from `PromptLookupIndex` rather than the neural drafter.
    pub(crate) used_lookup: bool,
}

/// Per-round inputs and scratch buffers passed to [`SpecSession::draft_round`].
pub(crate) struct DraftRoundCtx<'a, 'idx, 's> {
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) rem_gen: usize,
    pub(crate) stops: StopTokens<'s>,
    pub(crate) idx: &'a mut SpecIndexes<'idx>,
    pub(crate) sampler: Option<&'a mut TokenSampler>,
    pub(crate) recent: &'a [i32],
    pub(crate) batch: &'a mut [i32; MAX_VERIFY_M],
    pub(crate) ddists: &'a mut [DraftDist; MAX_VERIFY_M],
}

/// Verified burst metadata passed to [`SpecSession::commit_or_rollback`].
pub(crate) struct VerifyCommit<'a> {
    pub(crate) pos_before: usize,
    pub(crate) emitted_tokens: &'a [i32],
    pub(crate) k: usize,
    pub(crate) used_lookup: bool,
}

/// Controls how [`SpecSession::commit_or_rollback`] wall time is attributed between
/// `verify_ms` and `draft_ms`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum CommitAccounting {
    /// Attribute the entire `commit_or_rollback` wall time to `verify_ms`.
    #[default]
    VerifyAll,
    /// Explicitly attribute sub-steps (e.g. target KV commit vs draft auxiliary append).
    Split { draft_ms: f64, verify_ms: f64 },
}

/// Completed speculative round summary passed to [`SpecSession::on_spec_round_complete`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpecRoundSummary {
    pub(crate) used_lookup: bool,
    pub(crate) planned_k: usize,
    pub(crate) k: usize,
    pub(crate) accepted: usize,
    pub(crate) all_accepted: bool,
    pub(crate) draft_ms: f64,
    pub(crate) verify_ms: f64,
}

/// Unified zero-overhead speculative decoding session combining a target verifier, drafter,
/// commit/rollback hook, and round-policy observer.
///
/// Runners whose target and drafter share GPU runtime/workspace state (such as `causal_actor`,
/// `EAGLE-3`, `NemoChonk` embedded MTP, and `flash_next` `SpeculativeDecoder`) implement this
/// directly with zero borrow friction; decoupled targets and drafters (including offline mocks)
/// compose via [`SpecTarget`] + [`SpecDrafter`] + [`SpecPair`].
pub(crate) trait SpecSession {
    /// Maximum context length supported by the target.
    fn max_ctx(&self) -> usize;

    /// Drafts `1..=max_rem` candidate tokens into `ctx.batch[1..=k]` (setting
    /// `ctx.batch[0] = ctx.cur_tok`) and populates `ctx.ddists[..k]` when `ctx.sampler.is_some()`.
    ///
    /// Returning `Ok(None)` falls back to target-only `M=1` decoding for this step.
    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError>;

    /// Verifies `batch[..=k]` at `pos`, writing top-k logits/IDs into `vvals`/`vids`
    /// (stride [`LM_VERIFY_TOPK`]; greedy fast paths only need `vids[row * LM_VERIFY_TOPK]`).
    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError>;

    /// Commits `commit.emitted_tokens` starting at `commit.pos_before` and rolls back any
    /// uncommitted speculative KV/recurrent state beyond `pos_before + emitted_tokens.len()`.
    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError>;

    /// Executes a target-only `M=1` decode step at `pos` without mutating `recent` or `generated`
    /// (the unified driver handles emission into `generated`, `recent`, and `SpecIndexes`).
    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError>;

    /// Updates adaptive-K / controller state and session-specific counters after a verified round.
    fn on_spec_round_complete(
        &mut self,
        _summary: &SpecRoundSummary,
        _stats: &mut SpeculativeStats,
    ) {
    }

    /// Updates bypass counters and target-only hooks after a target-only `M=1` step.
    fn on_target_only_step(
        &mut self,
        _step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        _stats: &mut SpeculativeStats,
    ) {
    }

    /// Optional hook invoked after a target-only step when the loop will continue to another step
    /// (e.g. copying hidden state into host carry storage in `NemoChonk`).
    fn on_target_only_continue(&mut self, _emitted_tok: i32) -> Result<(), EngineError> {
        Ok(())
    }

    /// Optional hook invoked immediately after a non-empty token batch is accepted by `on_batch`.
    fn on_batch_emitted(&mut self, _emitted: usize) {}

    /// Invoked right before returning [`SpecLoopOutcome::Yielded`] so the session can reset
    /// transient draft context and truncate uncommitted KV pages cleanly.
    fn on_yield(&mut self, _cur_pos: usize) {}
}

/// Decoupled target verifier trait for standalone runners and offline mock testing.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "decoupled target seam composed via SpecPair for standalone and offline mock tests"
    )
)]
pub(crate) trait SpecTarget {
    /// Maximum context length supported by the target.
    fn max_ctx(&self) -> usize;

    /// Verifies `batch` starting at `pos`, writing top-k logits/IDs (stride [`LM_VERIFY_TOPK`]).
    fn verify_batch_topk(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError>;

    /// Commits `emitted` tokens starting at `pos_before` and rolls back the remaining
    /// `(proposed_k + 1) - emitted` speculative positions.
    fn commit_or_rollback(
        &mut self,
        pos_before: usize,
        emitted: usize,
        proposed_k: usize,
    ) -> Result<(), EngineError>;

    /// Target-only `M=1` decode step returning `(argmax_tok, optional_full_logits)`.
    fn decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;

    /// Optional hook invoked when the loop yields at `cur_pos`.
    fn on_yield(&mut self, _cur_pos: usize) {}
}

/// Decoupled speculative drafter trait for standalone runners and offline mock testing.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "decoupled drafter seam composed via SpecPair for standalone and offline mock tests"
    )
)]
pub(crate) trait SpecDrafter {
    /// Produces `1..=max_k` draft tokens in `ctx.batch[1..=k]` (setting `ctx.batch[0] = cur_tok`)
    /// or `Ok(None)` to fall back to target-only `M=1` decoding.
    fn draft(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        target_max_ctx: usize,
    ) -> Result<Option<DraftedBurst>, EngineError>;

    /// Called after each verified burst commits/rolls back.
    fn on_commit(&mut self, _commit: &VerifyCommit<'_>) -> Result<(), EngineError> {
        Ok(())
    }

    /// Called after each target-only `M=1` fallback step.
    fn on_target_only(&mut self, _tok: i32, _pos_after: usize) {}

    /// Called when the loop yields at `cur_pos`.
    fn on_yield(&mut self, _cur_pos: usize) {}
}

/// Zero-overhead adapter combining any standalone [`SpecTarget`] and [`SpecDrafter`] into a
/// [`SpecSession`] runnable by [`run_spec_loop`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "decoupled target/drafter adapter used by offline mock tests and standalone runners"
    )
)]
pub(crate) struct SpecPair<T, D> {
    pub(crate) target: T,
    pub(crate) drafter: D,
}

impl<T, D> SpecPair<T, D> {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "decoupled target/drafter constructor used by standalone and offline tests"
        )
    )]
    pub(crate) const fn new(target: T, drafter: D) -> Self {
        Self { target, drafter }
    }
}

impl<T: SpecTarget, D: SpecDrafter> SpecSession for SpecPair<T, D> {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.target.max_ctx()
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.drafter.draft(ctx, self.target.max_ctx())
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.target
            .verify_batch_topk(batch, pos, greedy, vvals, vids)
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.target
            .commit_or_rollback(commit.pos_before, commit.emitted_tokens.len(), commit.k)?;
        self.drafter.on_commit(commit)?;
        Ok(CommitAccounting::VerifyAll)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        decode_target_only(sampler, recent, |want_logits| {
            self.target.decode_one(cur_tok, pos, want_logits)
        })
    }

    fn on_spec_round_complete(&mut self, summary: &SpecRoundSummary, stats: &mut SpeculativeStats) {
        record_draft_round_stats(stats, summary.used_lookup, summary.k, summary.accepted);
        stats.k_choice_counts[summary.k.min(stats.k_choice_counts.len() - 1)] += 1;
    }

    fn on_target_only_step(
        &mut self,
        _step_ms: f64,
        emitted_tok: i32,
        pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        stats.k_choice_counts[0] += 1;
        self.drafter.on_target_only(emitted_tok, pos_after);
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.drafter.on_yield(cur_pos);
        self.target.on_yield(cur_pos);
    }
}

/// Mutable per-request decode state threaded through [`run_spec_loop`].
pub(crate) struct SpecLoopState<'a> {
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) max_gen: usize,
    pub(crate) stops: StopTokens<'a>,
    pub(crate) sampler: Option<&'a mut TokenSampler>,
    pub(crate) recent: &'a mut Vec<i32>,
    pub(crate) generated: &'a mut Vec<i32>,
    pub(crate) stats: &'a mut SpeculativeStats,
}

/// Termination reason returned by [`run_spec_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecLoopOutcome {
    /// Reached `max_gen`, `max_ctx`, a stop token, or stream cancellation.
    Finished,
    /// Interrupted cleanly at a committed round boundary because `should_yield()` returned `true`.
    Yielded,
}

/// Unified lossless speculative decoding loop shared across runners.
///
/// Consolidates yield checks, optional [`RooflineCostGate`] negative-speedup bypass,
/// drafting, greedy/stochastic Leviathan verification (`verify_round`), primary + secondary
/// stop-token truncation, target/draft commit & rollback sequencing, statistics accounting,
/// and target-only `M=1` fallback.
pub(crate) fn run_spec_loop<S, F, Y>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut SpecLoopState<'_>,
    mut roofline_gate: Option<&mut RooflineCostGate>,
    mut on_batch: F,
    mut should_yield: Y,
) -> Result<SpecLoopOutcome, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let greedy = state.sampler.is_none();
    let max_ctx = session.max_ctx();
    let mut batch = [0i32; MAX_VERIFY_M];
    let mut ddists = [DraftDist::default(); MAX_VERIFY_M];
    let mut vvals = [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK];
    let mut vids = [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK];

    while state.generated.len() < state.max_gen && state.cur_pos < max_ctx {
        if should_yield() {
            session.on_yield(state.cur_pos);
            return Ok(SpecLoopOutcome::Yielded);
        }

        let rem_gen = state.max_gen - state.generated.len();
        let allow_spec = roofline_gate
            .as_deref()
            .is_none_or(RooflineCostGate::should_speculate);

        let td0 = Instant::now();
        let drafted = if allow_spec {
            let mut dctx = DraftRoundCtx {
                cur_tok: state.cur_tok,
                cur_pos: state.cur_pos,
                rem_gen,
                stops: state.stops,
                idx,
                sampler: state.sampler.as_deref_mut(),
                recent: state.recent,
                batch: &mut batch,
                ddists: &mut ddists,
            };
            session.draft_round(&mut dctx)?
        } else {
            None
        };
        let mut round_draft_ms = ms_since(td0);

        if let Some(burst) = drafted {
            debug_assert!((1..MAX_VERIFY_M).contains(&burst.k));
            state.stats.draft_ms += round_draft_ms;
            let vm = burst.k + 1;
            let tv0 = Instant::now();
            session.verify_batch(
                &batch[..vm],
                state.cur_pos,
                greedy,
                &mut vvals[..vm * LM_VERIFY_TOPK],
                &mut vids[..vm * LM_VERIFY_TOPK],
            )?;
            let gen_before = state.generated.len();
            let pos_before = state.cur_pos;
            let v = verify_round(
                idx,
                burst.k,
                &batch,
                &vvals[..vm * LM_VERIFY_TOPK],
                &vids[..vm * LM_VERIFY_TOPK],
                &ddists,
                state.sampler.as_deref_mut(),
                state.recent,
                state.generated,
                state.max_gen,
                state.stops,
                state.cur_tok,
            );
            let mut round_verify_ms = ms_since(tv0);
            state.cur_tok = v.cur_tok;
            let emitted = state.generated.len() - gen_before;
            state.cur_pos += emitted;

            let tc0 = Instant::now();
            let accounting = session.commit_or_rollback(&VerifyCommit {
                pos_before,
                emitted_tokens: &state.generated[gen_before..],
                k: burst.k,
                used_lookup: burst.used_lookup,
            })?;
            match accounting {
                CommitAccounting::VerifyAll => {
                    round_verify_ms += ms_since(tc0);
                }
                CommitAccounting::Split {
                    draft_ms,
                    verify_ms,
                } => {
                    round_draft_ms += draft_ms;
                    state.stats.draft_ms += draft_ms;
                    round_verify_ms += verify_ms;
                }
            }
            state.stats.verify_ms += round_verify_ms;
            state.stats.verify_rounds += 1;
            state.stats.total_emitted += emitted;

            let summary = SpecRoundSummary {
                used_lookup: burst.used_lookup,
                planned_k: burst.planned_k,
                k: burst.k,
                accepted: v.accepted,
                all_accepted: v.all_accepted,
                draft_ms: round_draft_ms,
                verify_ms: round_verify_ms,
            };
            session.on_spec_round_complete(&summary, state.stats);
            if let Some(gate) = roofline_gate.as_deref_mut() {
                gate.observe_spec_round(round_draft_ms, round_verify_ms, emitted);
            }
            if emitted > 0 {
                if !on_batch(&state.generated[gen_before..]) {
                    state.stats.cancelled = true;
                    break;
                }
                session.on_batch_emitted(emitted);
            }
            if v.hit_eos {
                break;
            }
        } else {
            let tv0 = Instant::now();
            let next_tok = session.decode_target_only_step(
                state.cur_tok,
                state.cur_pos,
                state.sampler.as_deref_mut(),
                state.recent,
            )?;
            let step_ms = ms_since(tv0);
            idx.emit(state.generated, state.recent, !greedy, next_tok);
            state.cur_tok = next_tok;
            state.cur_pos += 1;
            state.stats.verify_ms += step_ms;
            state.stats.verify_rounds += 1;
            state.stats.total_emitted += 1;
            session.on_target_only_step(step_ms, next_tok, state.cur_pos, state.stats);
            if let Some(gate) = roofline_gate.as_deref_mut() {
                gate.observe_decode_round(step_ms);
            }
            let hit_eos = state.stops.contains(next_tok);
            if !on_batch(&[next_tok]) {
                state.stats.cancelled = true;
                break;
            }
            session.on_batch_emitted(1);
            if hit_eos || state.generated.len() >= state.max_gen || state.cur_pos >= max_ctx {
                break;
            }
            session.on_target_only_continue(next_tok)?;
        }
    }

    Ok(SpecLoopOutcome::Finished)
}

#[cfg(test)]
mod tests;
