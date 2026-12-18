//! Shared speculative-decoding round machinery used by the DFlash2 (`causal_actor`,
//! `flash_next`), EAGLE-3, and prefix-cached runners: prompt-lookup / chain indexes,
//! drafting helpers, lossless verification, and per-round adaptive-k / cooldown policy.

use std::time::Instant;

use crate::causal_target::{SpecDecodeConfig, SpeculativeStats};
use crate::dflash2::loader::DFLASH2_TOPK;
use crate::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::{
    dflash2_survival_cutoff, sample_dflash2_stochastic_draft, truncate_draft_by_confidence,
    AdaptiveKController, ChainLookupIndex, DraftStepSampler, PromptLookupIndex,
    CHAIN_DEFAULT_MIN_MATCH_LEN,
};
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};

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
pub(crate) const fn is_eos_tok(eos_id: i32, tok: i32) -> bool {
    eos_id >= 0 && tok == eos_id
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

/// Prompt-lookup and chain-lookup indexes of one request, borrowed from the runner's state.
pub(crate) struct SpecIndexes<'a> {
    lookup: &'a mut PromptLookupIndex,
    chain: &'a mut ChainLookupIndex,
    use_lookup: bool,
    use_chain: bool,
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
            chain,
            use_lookup: cfg.use_prompt_lookup,
            use_chain: cfg.use_prompt_lookup && cfg.lookup_chain > 0,
            lookup_chain: cfg.lookup_chain,
        }
    }

    pub(crate) fn push(&mut self, tok: i32) {
        if self.use_lookup {
            self.lookup.push(tok);
        }
        if self.use_chain {
            self.chain.push(tok);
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
        if !self.use_lookup {
            return 0;
        }
        let k = self.lookup.match_draft(max_dk, max_rem, &mut batch[1..]);
        if k < 2 {
            return 0;
        }
        batch[0] = cur_tok;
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
        if !self.use_chain || k >= max_rem {
            return k;
        }
        let mut app = [0i32; 7];
        let n = self.chain.extend_after_draft(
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
    eos_id: i32,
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
        if acc {
            accepted += 1;
            if is_eos_tok(eos_id, tok) || generated.len() >= max_new_tokens {
                (all_accepted, hit_eos) = (false, is_eos_tok(eos_id, tok));
                break;
            }
        } else {
            (cur_tok, all_accepted, hit_eos) = (tok, false, is_eos_tok(eos_id, tok));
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
        hit_eos |= is_eos_tok(eos_id, cur_tok);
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
        if r.used_lookup {
            stats.lookup_rounds += 1;
            stats.lookup_accepted += r.accepted;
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
        stats.total_draft_proposed += r.k;
        stats.total_draft_accepted += r.accepted;
    }
}
