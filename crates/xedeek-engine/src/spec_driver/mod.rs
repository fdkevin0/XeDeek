//! Shared speculative-decoding round machinery used by the DFlash2 (`causal_actor`),
//! EAGLE-3, `NemoChonk`, and `flash_next` MTP runners: prompt-lookup / chain indexes,
//! drafting helpers, lossless verification, and per-round adaptive-k / cooldown policy.

pub(crate) mod coupled;
pub(crate) mod mtp_k;
pub use coupled::{CoupledSampler, CoupledSamplingMode, PenaltyHistoryRing, Philox4x32};
pub(crate) use mtp_k::{
    sample_mtp_topk_draft, DraftStepDecision, MtpAdaptiveKController, MtpDraftSession,
};

use std::time::Instant;

use crate::causal_target::{SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::{
    dflash2_survival_cutoff, AdaptiveKController, AdaptiveKMode, ChainLookupIndex,
    PromptLookupIndex, SpecGatePlan, SpecRuntimeGate, SpecRuntimeGateConfig,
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
    lookup: Option<&'a mut PromptLookupIndex>,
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
            lookup: Some(lookup),
            chain: (cfg.use_prompt_lookup && cfg.lookup_chain > 0).then_some(chain),
            use_lookup: cfg.use_prompt_lookup,
            lookup_chain: cfg.lookup_chain,
        }
    }

    pub(crate) fn prompt_lookup_only(lookup: &'a mut PromptLookupIndex, use_lookup: bool) -> Self {
        Self {
            lookup: Some(lookup),
            chain: None,
            use_lookup,
            lookup_chain: 0,
        }
    }

    pub(crate) const fn disabled() -> Self {
        Self {
            lookup: None,
            chain: None,
            use_lookup: false,
            lookup_chain: 0,
        }
    }

    pub(crate) fn push(&mut self, tok: i32) {
        if self.use_lookup {
            if let Some(lookup) = self.lookup.as_deref_mut() {
                lookup.push(tok);
            }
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
        let Some(lookup) = self.lookup.as_deref_mut() else {
            return 0;
        };
        let k = lookup.match_draft(max_dk, max_rem, &mut batch[1..]);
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

/// Outcome of verifying one drafted burst.
pub(crate) struct Verified {
    pub accepted: usize,
    pub all_accepted: bool,
    pub hit_eos: bool,
    pub cur_tok: i32,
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

/// Greedy or Leviathan verification of `batch[1..=k]` against Target top-k rows
/// (`vvals`/`vids`), emitting accepted tokens plus the correction/bonus token.
#[expect(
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

/// Lossless coupled verification of `batch[1..=k]` against Target top-k rows (`vvals`/`vids`)
/// starting at `pos_before`, sharing [`CoupledSampler`]'s Philox RNG stream and
/// [`PenaltyHistoryRing`] with draft proposal.
#[expect(
    clippy::too_many_arguments,
    reason = "per-round scratch buffers mirror verify_round"
)]
pub(crate) fn verify_round_coupled(
    idx: &mut SpecIndexes<'_>,
    pos_before: usize,
    k: usize,
    batch: &[i32; 8],
    vvals: &[f32],
    vids: &[i32],
    ddists: &[DraftDist; 8],
    coupled: &mut CoupledSampler,
    recent: &mut Vec<i32>,
    generated: &mut Vec<i32>,
    max_new_tokens: usize,
    stops: StopTokens<'_>,
    mut cur_tok: i32,
) -> Verified {
    let (mut accepted, mut all_accepted, mut hit_eos) = (0usize, true, false);
    for (i, &draft_tok) in batch[1..=k].iter().enumerate() {
        let r = i * LM_VERIFY_TOPK;
        let res = coupled.verify_from_topk(
            pos_before + i,
            &vvals[r..r + LM_VERIFY_TOPK],
            &vids[r..r + LM_VERIFY_TOPK],
            draft_tok,
            &ddists[i],
        );
        idx.emit(generated, recent, true, res.token);
        cur_tok = res.token;
        accepted += usize::from(res.accepted);
        hit_eos = stops.contains(res.token);
        if !res.accepted || hit_eos || generated.len() >= max_new_tokens {
            all_accepted = false;
            break;
        }
    }
    if all_accepted && generated.len() < max_new_tokens {
        let r = k * LM_VERIFY_TOPK;
        cur_tok = coupled.sample_from_topk(
            pos_before + k,
            &vvals[r..r + LM_VERIFY_TOPK],
            &vids[r..r + LM_VERIFY_TOPK],
        );
        idx.emit(generated, recent, true, cur_tok);
        hit_eos = stops.contains(cur_tok);
    }
    coupled.compact_history();
    Verified {
        accepted,
        all_accepted,
        hit_eos,
        cur_tok,
    }
}

/// One verified round as seen by the policy.
/// Completed speculative round report passed to [`RoundPolicy::observe`] and
/// [`SpecSession::on_spec_round_complete`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct RoundReport {
    pub used_lookup: bool,
    pub planned_k: usize,
    pub k: usize,
    pub accepted: usize,
    pub all_accepted: bool,
    pub draft_ms: f64,
    pub verify_ms: f64,
}

/// Lookup cooldown, survival cutoff, and optional runtime ITL feedback gate carried across rounds.
pub(crate) struct RoundPolicy {
    cooldown: usize,
    cutoff: f32,
    draft_conf: f32,
    gate: Option<SpecRuntimeGate>,
}

impl RoundPolicy {
    pub(crate) fn new(draft_conf: f32) -> Self {
        Self {
            cooldown: 0,
            cutoff: draft_conf,
            draft_conf,
            gate: None,
        }
    }

    /// Creates a [`RoundPolicy`] paired with a [`SpecRuntimeGate`] for dynamic `K` shrinking
    /// and negative-ROI circuit-breaking back to ordinary `M=1` decode.
    pub(crate) fn with_gate(draft_conf: f32, gate: SpecRuntimeGate) -> Self {
        Self {
            cooldown: 0,
            cutoff: draft_conf,
            draft_conf,
            gate: Some(gate),
        }
    }

    /// Convenience constructor enabling clean-disable runtime gating for external drafters when
    /// `mode != AdaptiveKMode::Off`.
    pub(crate) fn for_external_drafter(draft_conf: f32, mode: AdaptiveKMode, max_k: usize) -> Self {
        if mode == AdaptiveKMode::Off {
            Self::new(draft_conf)
        } else {
            Self::with_gate(
                draft_conf,
                SpecRuntimeGate::new(SpecRuntimeGateConfig {
                    max_k,
                    min_k: 1,
                    // External drafters (DFlash2/EAGLE-3) keep aux queues tied to target steps,
                    // so circuit-breaking cleanly disables speculation for the rest of the request.
                    cooldown_steps: 0,
                    ..SpecRuntimeGateConfig::default()
                }),
            )
        }
    }

    pub(crate) fn lookup_ready(&self) -> bool {
        self.cooldown == 0
    }

    pub(crate) fn cutoff(&self) -> f32 {
        self.cutoff
    }

    /// Returns the runtime-gated draft cap (`None` when the circuit breaker requests ordinary
    /// `M=1` decode, `Some(k)` otherwise).
    #[must_use]
    pub(crate) fn plan_max_k(&self, avail_k: usize) -> Option<usize> {
        let Some(gate) = self.gate.as_ref() else {
            return (avail_k > 0).then_some(avail_k);
        };
        match gate.plan(avail_k) {
            SpecGatePlan::Draft { max_k, .. } if max_k > 0 => Some(max_k),
            SpecGatePlan::Draft { .. } | SpecGatePlan::BypassToOrdinary => None,
        }
    }

    /// Feeds one ordinary `M=1` decode step latency into the runtime feedback gate.
    pub(crate) fn observe_ordinary_step(&mut self, step_ms: f64) {
        if let Some(gate) = self.gate.as_mut() {
            gate.observe_ordinary_step(step_ms);
        }
    }

    /// Returns a reference to the attached [`SpecRuntimeGate`], if any.
    #[cfg(test)]
    pub(crate) fn gate(&self) -> Option<&SpecRuntimeGate> {
        self.gate.as_ref()
    }

    /// Feeds one round into `adaptive`, the cooldown/cutoff, the runtime feedback gate, and `stats`.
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
            if let Some(gate) = self.gate.as_mut() {
                gate.observe_spec_round(r.k, r.accepted, r.draft_ms, r.verify_ms);
            }
            self.cutoff = dflash2_survival_cutoff(adaptive, r.planned_k, self.draft_conf);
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
    pub(crate) coupled: Option<&'a mut CoupledSampler>,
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

    /// Executes a target-only `M=1` decode step using [`CoupledSampler`] when coupled sampling is active.
    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        _coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.decode_target_only_step(cur_tok, pos, None, &[])
    }

    /// Updates adaptive-K / controller state and session-specific counters after a verified round.
    fn on_spec_round_complete(&mut self, _report: &RoundReport, _stats: &mut SpeculativeStats) {}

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

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) the target's `L4` working set across
    /// an entire speculative round (`draft_round -> verify_batch -> commit_or_rollback`).
    fn set_working_set_frozen(&mut self, _frozen: bool) {}
}

/// Decoupled target verifier trait for offline mock testing.
#[cfg(test)]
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

    /// Optional re-entrant freeze hook suppressing `L4` working-set refresh/eviction across a round.
    fn set_working_set_frozen(&mut self, _frozen: bool) {}
}

/// Decoupled speculative drafter trait for offline mock testing.
#[cfg(test)]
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

/// Zero-overhead adapter combining a mock [`SpecTarget`] and [`SpecDrafter`] into a
/// [`SpecSession`] runnable by [`run_spec_loop`].
#[cfg(test)]
pub(crate) struct SpecPair<T, D> {
    pub(crate) target: T,
    pub(crate) drafter: D,
}

#[cfg(test)]
impl<T, D> SpecPair<T, D> {
    pub(crate) const fn new(target: T, drafter: D) -> Self {
        Self { target, drafter }
    }
}

#[cfg(test)]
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

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        let (argmax, logits) = self.target.decode_one(cur_tok, pos, true)?;
        Ok(logits.map_or(argmax, |mut l| coupled.sample_full_logits(pos, &mut l)))
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        record_draft_round_stats(stats, report.used_lookup, report.k, report.accepted);
        stats.k_choice_counts[report.k.min(stats.k_choice_counts.len() - 1)] += 1;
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

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.target.set_working_set_frozen(frozen);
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

/// Mutable per-request decode state threaded through [`run_coupled_spec_loop`].
pub(crate) struct CoupledSpecLoopState<'a> {
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) max_gen: usize,
    pub(crate) stops: StopTokens<'a>,
    pub(crate) coupled: &'a mut CoupledSampler,
    pub(crate) recent: &'a mut Vec<i32>,
    pub(crate) generated: &'a mut Vec<i32>,
    pub(crate) stats: &'a mut SpeculativeStats,
}

enum ActiveSampler<'a> {
    Legacy(Option<&'a mut TokenSampler>),
    Coupled(&'a mut CoupledSampler),
}

impl ActiveSampler<'_> {
    const fn is_greedy(&self) -> bool {
        matches!(self, Self::Legacy(None))
    }
}

struct CoreLoopState<'a> {
    cur_tok: i32,
    cur_pos: usize,
    max_gen: usize,
    stops: StopTokens<'a>,
    sampler: ActiveSampler<'a>,
    recent: &'a mut Vec<i32>,
    generated: &'a mut Vec<i32>,
    stats: &'a mut SpeculativeStats,
}

/// Termination reason returned by [`run_spec_loop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecLoopOutcome {
    /// Reached `max_gen`, `max_ctx`, a stop token, or stream cancellation.
    Finished,
    /// Interrupted cleanly at a committed round boundary because `should_yield()` returned `true`.
    Yielded,
}

struct SpecLoopScratch {
    batch: [i32; MAX_VERIFY_M],
    ddists: [DraftDist; MAX_VERIFY_M],
    vvals: [f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    vids: [i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
}

fn execute_spec_burst<S, F>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut CoreLoopState<'_>,
    scratch: &mut SpecLoopScratch,
    (burst, mut round_draft_ms): (DraftedBurst, f64),
    on_batch: &mut F,
) -> Result<bool, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
{
    debug_assert!((1..MAX_VERIFY_M).contains(&burst.k));
    state.stats.draft_ms += round_draft_ms;
    let greedy = state.sampler.is_greedy();
    let vm = burst.k + 1;
    let tv0 = Instant::now();
    session.verify_batch(
        &scratch.batch[..vm],
        state.cur_pos,
        greedy,
        &mut scratch.vvals[..vm * LM_VERIFY_TOPK],
        &mut scratch.vids[..vm * LM_VERIFY_TOPK],
    )?;
    let gen_before = state.generated.len();
    let pos_before = state.cur_pos;
    let v = match &mut state.sampler {
        ActiveSampler::Legacy(smp) => verify_round(
            idx,
            burst.k,
            &scratch.batch,
            &scratch.vvals[..vm * LM_VERIFY_TOPK],
            &scratch.vids[..vm * LM_VERIFY_TOPK],
            &scratch.ddists,
            smp.as_deref_mut(),
            state.recent,
            state.generated,
            state.max_gen,
            state.stops,
            state.cur_tok,
        ),
        ActiveSampler::Coupled(coupled) => verify_round_coupled(
            idx,
            pos_before,
            burst.k,
            &scratch.batch,
            &scratch.vvals[..vm * LM_VERIFY_TOPK],
            &scratch.vids[..vm * LM_VERIFY_TOPK],
            &scratch.ddists,
            coupled,
            state.recent,
            state.generated,
            state.max_gen,
            state.stops,
            state.cur_tok,
        ),
    };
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

    let report = RoundReport {
        used_lookup: burst.used_lookup,
        planned_k: burst.planned_k,
        k: burst.k,
        accepted: v.accepted,
        all_accepted: v.all_accepted,
        draft_ms: round_draft_ms,
        verify_ms: round_verify_ms,
    };
    session.on_spec_round_complete(&report, state.stats);
    if emitted > 0 {
        if !on_batch(&state.generated[gen_before..]) {
            state.stats.cancelled = true;
            return Ok(true);
        }
        session.on_batch_emitted(emitted);
    }
    Ok(v.hit_eos)
}

fn execute_target_only_step<S, F>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut CoreLoopState<'_>,
    max_ctx: usize,
    on_batch: &mut F,
) -> Result<bool, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
{
    let greedy = state.sampler.is_greedy();
    let tv0 = Instant::now();
    let next_tok = match &mut state.sampler {
        ActiveSampler::Legacy(smp) => session.decode_target_only_step(
            state.cur_tok,
            state.cur_pos,
            smp.as_deref_mut(),
            state.recent,
        )?,
        ActiveSampler::Coupled(coupled) => {
            session.decode_target_only_coupled(state.cur_tok, state.cur_pos, coupled)?
        }
    };
    let step_ms = ms_since(tv0);
    idx.emit(state.generated, state.recent, !greedy, next_tok);
    state.cur_tok = next_tok;
    state.cur_pos += 1;
    state.stats.verify_ms += step_ms;
    state.stats.verify_rounds += 1;
    state.stats.total_emitted += 1;
    session.on_target_only_step(step_ms, next_tok, state.cur_pos, state.stats);
    let hit_eos = state.stops.contains(next_tok);
    if !on_batch(&[next_tok]) {
        state.stats.cancelled = true;
        return Ok(true);
    }
    session.on_batch_emitted(1);
    if hit_eos || state.generated.len() >= state.max_gen || state.cur_pos >= max_ctx {
        return Ok(true);
    }
    session.on_target_only_continue(next_tok)?;
    Ok(false)
}

struct SessionFreezeGuard<'a, S: SpecSession>(&'a mut S);

impl<'a, S: SpecSession> SessionFreezeGuard<'a, S> {
    fn new(session: &'a mut S) -> Self {
        session.set_working_set_frozen(true);
        Self(session)
    }
}

impl<S: SpecSession> Drop for SessionFreezeGuard<'_, S> {
    fn drop(&mut self) {
        self.0.set_working_set_frozen(false);
    }
}

fn run_spec_loop_core<S, F, Y>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut CoreLoopState<'_>,
    mut on_batch: F,
    mut should_yield: Y,
) -> Result<SpecLoopOutcome, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let max_ctx = session.max_ctx();
    let mut scratch = SpecLoopScratch {
        batch: [0i32; MAX_VERIFY_M],
        ddists: [DraftDist::default(); MAX_VERIFY_M],
        vvals: [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        vids: [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    };

    while state.generated.len() < state.max_gen && state.cur_pos < max_ctx {
        if should_yield() {
            session.on_yield(state.cur_pos);
            return Ok(SpecLoopOutcome::Yielded);
        }

        let rem_gen = state.max_gen - state.generated.len();
        let td0 = Instant::now();
        let history_mark = match &state.sampler {
            ActiveSampler::Coupled(c) => Some(c.history_mark()),
            ActiveSampler::Legacy(_) => None,
        };
        // Freeze L4 working-set refreshes/swaps/evictions across the full speculative round
        // (`draft_round -> verify_batch -> commit_or_rollback`), unfreezing on every exit path.
        let spec_break = {
            let frozen = SessionFreezeGuard::new(session);
            let drafted = {
                let (sampler, coupled) = match &mut state.sampler {
                    ActiveSampler::Legacy(s) => (s.as_deref_mut(), None),
                    ActiveSampler::Coupled(c) => (None, Some(&mut **c)),
                };
                let mut dctx = DraftRoundCtx {
                    cur_tok: state.cur_tok,
                    cur_pos: state.cur_pos,
                    rem_gen,
                    stops: state.stops,
                    idx,
                    sampler,
                    coupled,
                    recent: state.recent,
                    batch: &mut scratch.batch,
                    ddists: &mut scratch.ddists,
                };
                frozen.0.draft_round(&mut dctx)?
            };
            if let (Some(mark), ActiveSampler::Coupled(c)) = (history_mark, &mut state.sampler) {
                c.rollback_history(mark);
            }
            let round_draft_ms = ms_since(td0);
            if let Some(burst) = drafted {
                Some(execute_spec_burst(
                    frozen.0,
                    idx,
                    state,
                    &mut scratch,
                    (burst, round_draft_ms),
                    &mut on_batch,
                )?)
            } else {
                None
            }
        };

        let should_break = match spec_break {
            Some(b) => b,
            None => execute_target_only_step(session, idx, state, max_ctx, &mut on_batch)?,
        };
        if should_break {
            break;
        }
    }

    Ok(SpecLoopOutcome::Finished)
}

/// Unified lossless speculative decoding loop shared across runners.
///
/// Consolidates yield checks, drafting, greedy/stochastic Leviathan verification (`verify_round`),
/// primary + secondary stop-token truncation, target/draft commit & rollback sequencing,
/// statistics accounting, and target-only `M=1` fallback.
pub(crate) fn run_spec_loop<S, F, Y>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut SpecLoopState<'_>,
    on_batch: F,
    should_yield: Y,
) -> Result<SpecLoopOutcome, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let mut core = CoreLoopState {
        cur_tok: state.cur_tok,
        cur_pos: state.cur_pos,
        max_gen: state.max_gen,
        stops: state.stops,
        sampler: ActiveSampler::Legacy(state.sampler.as_deref_mut()),
        recent: state.recent,
        generated: state.generated,
        stats: state.stats,
    };
    let out = run_spec_loop_core(session, idx, &mut core, on_batch, should_yield)?;
    (state.cur_tok, state.cur_pos) = (core.cur_tok, core.cur_pos);
    Ok(out)
}

/// Runs the unified speculative loop with deterministic coupled sampling ([`CoupledSampler`]),
/// automatically rolling back the shared [`PenaltyHistoryRing`] between draft and verify.
pub(crate) fn run_coupled_spec_loop<S, F, Y>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    state: &mut CoupledSpecLoopState<'_>,
    on_batch: F,
    should_yield: Y,
) -> Result<SpecLoopOutcome, EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let mut core = CoreLoopState {
        cur_tok: state.cur_tok,
        cur_pos: state.cur_pos,
        max_gen: state.max_gen,
        stops: state.stops,
        sampler: ActiveSampler::Coupled(state.coupled),
        recent: state.recent,
        generated: state.generated,
        stats: state.stats,
    };
    let out = run_spec_loop_core(session, idx, &mut core, on_batch, should_yield)?;
    (state.cur_tok, state.cur_pos) = (core.cur_tok, core.cur_pos);
    Ok(out)
}

/// Runs either [`run_coupled_spec_loop`] (when `coupled` is `Some`) or greedy [`run_spec_loop`]
/// (when `coupled` is `None`), returning `(outcome, cur_tok, cur_pos)`.
pub(crate) fn run_spec_loop_auto<S, F, Y>(
    session: &mut S,
    idx: &mut SpecIndexes<'_>,
    mut state: SpecLoopState<'_>,
    coupled: Option<&mut CoupledSampler>,
    on_batch: F,
    should_yield: Y,
) -> Result<(SpecLoopOutcome, i32, usize), EngineError>
where
    S: SpecSession,
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    if let Some(c) = coupled {
        let mut cstate = CoupledSpecLoopState {
            cur_tok: state.cur_tok,
            cur_pos: state.cur_pos,
            max_gen: state.max_gen,
            stops: state.stops,
            coupled: c,
            recent: state.recent,
            generated: state.generated,
            stats: state.stats,
        };
        let out = run_coupled_spec_loop(session, idx, &mut cstate, on_batch, should_yield)?;
        Ok((out, cstate.cur_tok, cstate.cur_pos))
    } else {
        let out = run_spec_loop(session, idx, &mut state, on_batch, should_yield)?;
        Ok((out, state.cur_tok, state.cur_pos))
    }
}

#[cfg(test)]
mod tests;
