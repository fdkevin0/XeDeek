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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_verify_and_round_stats_match_expected_semantics() {
        assert_eq!(count_greedy_accepted(&[10, 20, 30], &[10, 20, 99]), 2);
        assert_eq!(count_greedy_accepted(&[10, 20], &[10, 20]), 2);
        assert_eq!(count_greedy_accepted(&[10, 20], &[5, 20]), 0);

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
        let mut generated = Vec::new();
        idx.begin(&[1, 2, 3, 4], &mut generated, 5);
        assert_eq!(generated, vec![5]);

        let mut cur_pos = 4;
        let v = emit_greedy_verified(
            &mut idx,
            &[10, 20, 99, 100],
            2,
            &mut generated,
            &mut cur_pos,
            10,
            64,
            99.into(),
            5,
        );
        assert_eq!(v.accepted, 2);
        assert!(!v.all_accepted);
        assert!(v.hit_eos);
        assert_eq!(v.cur_tok, 99);
        assert_eq!(generated, vec![5, 10, 20, 99]);
        assert_eq!(cur_pos, 7);

        let mut stats = SpeculativeStats::default();
        record_draft_round_stats(&mut stats, true, 4, 3);
        record_draft_round_stats(&mut stats, false, 5, 2);
        assert_eq!(stats.lookup_rounds, 1);
        assert_eq!(stats.lookup_accepted, 3);
        assert_eq!(stats.total_draft_proposed, 9);
        assert_eq!(stats.total_draft_accepted, 5);
    }

    #[test]
    fn target_only_step_requests_logits_for_penalties_and_preserves_greedy_fast_path() {
        let mut sampler = TokenSampler::new(SamplingParams {
            repetition_penalty: 2.0,
            seed: 42,
            ..SamplingParams::greedy()
        });
        let penalized = decode_target_only(Some(&mut sampler), &[0], |want_logits| {
            assert!(want_logits);
            Ok((0, Some(vec![3.0, 2.0])))
        })
        .unwrap();
        assert_eq!(penalized, 1);

        let greedy = decode_target_only(None, &[0], |want_logits| {
            assert!(!want_logits);
            Ok((0, None))
        })
        .unwrap();
        assert_eq!(greedy, 0);
    }

    #[test]
    fn secondary_stop_cuts_a_verified_burst_before_the_bonus_and_kv_commit() {
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = vec![5];
        let stops = StopTokens::new(99, &[20]);
        let mut ids = [0; LM_VERIFY_TOPK * 4];
        ids[0] = 10;
        ids[LM_VERIFY_TOPK] = 20;
        ids[LM_VERIFY_TOPK * 2] = 30;
        ids[LM_VERIFY_TOPK * 3] = 40;
        let v = verify_round(
            &mut idx,
            3,
            &[5, 10, 20, 30, 0, 0, 0, 0],
            &[],
            &ids,
            &[DraftDist::default(); 8],
            None,
            &mut Vec::new(),
            &mut generated,
            8,
            stops,
            5,
        );
        assert_eq!(generated, [5, 10, 20]);
        assert_eq!(
            (v.cur_tok, v.accepted, v.all_accepted, v.hit_eos),
            (20, 2, false, true)
        );

        let mut dspark = vec![5];
        let mut pos = 4;
        let v = emit_greedy_verified(
            &mut idx,
            &[10, 20, 30, 40],
            3,
            &mut dspark,
            &mut pos,
            8,
            64,
            stops,
            5,
        );
        assert_eq!(dspark, [5, 10, 20]);
        assert_eq!((pos, v.accepted, v.hit_eos), (6, 2, true));
    }

    #[test]
    fn secondary_stop_applies_to_corrections_and_bonus_tokens_without_primary_eos() {
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut ids = [0; LM_VERIFY_TOPK * 2];
        ids[0] = 7;
        ids[LM_VERIFY_TOPK] = 8;
        let mut round = |draft, stop| {
            let mut generated = vec![5];
            let result = verify_round(
                &mut idx,
                1,
                &[5, draft, 0, 0, 0, 0, 0, 0],
                &[],
                &ids,
                &[DraftDist::default(); 8],
                None,
                &mut Vec::new(),
                &mut generated,
                8,
                StopTokens::new(-1, &[stop]),
                5,
            );
            (generated, result.accepted, result.hit_eos)
        };
        assert_eq!(round(9, 7), (vec![5, 7], 0, true));
        assert_eq!(round(7, 8), (vec![5, 7, 8], 1, true));
        assert_eq!(round(7, 9), (vec![5, 7, 8], 1, false));
    }

    #[test]
    fn prompt_lookup_only_indexes_and_matches_repeated_suffix() {
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
        let prompt = [
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 99, 10, 11, 12, 13, 14, 15, 16,
        ];
        let mut generated = Vec::new();
        idx.begin(&prompt, &mut generated, 17);

        let mut batch = [0i32; 8];
        assert_eq!(idx.lookup_draft_greedy(1, 4, 17, &mut batch), 1);
        assert_eq!(&batch[..2], &[17, 18]);
        let mut ddists = [DraftDist::default(); 8];
        assert_eq!(
            idx.lookup_draft(1, 4, 17, &mut batch, &mut ddists, false),
            0
        );
        assert_eq!(ddists[0].count, 0);

        let k = idx.lookup_draft_greedy(4, 4, 17, &mut batch);
        assert_eq!(k, 4);
        assert_eq!(&batch[..=4], &[17, 18, 19, 20, 21]);
    }
}
