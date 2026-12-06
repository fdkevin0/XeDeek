//! Shared DFlash2 speculative decoding round helpers used across both
//! `flash_next` and `causal_actor` (`ManagedCausalEngine`) runners.

use crate::policy::{
    sample_dflash2_stochastic_draft, truncate_draft_by_confidence, AdaptiveKConfig,
    ChainLookupIndex, DraftDistribution, DraftStepSampler, PromptLookupIndex,
    CHAIN_DEFAULT_MIN_MATCH_LEN,
};
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use crate::causal_target::AdaptiveKMode;
use crate::dflash2::loader::DFLASH2_TOPK;
use crate::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;

pub(crate) struct SamplerBridge<'a>(pub(crate) &'a mut TokenSampler);
impl DraftStepSampler for SamplerBridge<'_> {
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDistribution {
        let d = self
            .0
            .build_draft_dist_from_topk(topk_vals, topk_ids, recent_tokens);
        DraftDistribution {
            count: d.count,
            ids: d.ids,
            probs: d.probs,
        }
    }
    fn sample_from_draft_dist(&mut self, dist: &DraftDistribution) -> i32 {
        self.0.sample_from_draft_dist(&DraftDist {
            count: dist.count,
            ids: dist.ids,
            probs: dist.probs,
        })
    }
}

pub(crate) fn make_adaptive_k_config(
    mode: AdaptiveKMode,
    draft_k: usize,
    block_size: usize,
) -> AdaptiveKConfig {
    AdaptiveKConfig::for_draft_k(mode, draft_k, block_size)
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

pub(crate) fn push_spec_tok(
    generated: &mut Vec<i32>,
    lookup: &mut PromptLookupIndex,
    chain: &mut ChainLookupIndex,
    use_lookup: bool,
    use_chain: bool,
    recent: &mut Vec<i32>,
    track_recent: bool,
    tok: i32,
) {
    generated.push(tok);
    if use_lookup {
        lookup.push(tok);
    }
    if use_chain {
        chain.push(tok);
    }
    if track_recent {
        recent.push(tok);
    }
}

pub(crate) fn finish_draft_and_chain(
    dflash2: &mut DFlash2Runner,
    chain: &mut ChainLookupIndex,
    sampler: Option<&mut TokenSampler>,
    cur_tok: i32,
    mut k: usize,
    max_rem: usize,
    lookup_chain: usize,
    use_chain: bool,
    cutoff: f32,
    penalty_window: usize,
    recent: &[i32],
    draft_recent: &mut Vec<i32>,
    step_probs: &[f32],
    batch: &mut [i32; 8],
    pdists: &mut [DraftDistribution; 8],
    ddists: &mut [DraftDist; 8],
) -> usize {
    let greedy = sampler.is_none();
    let min_keep = k.min(2);
    if greedy {
        if cutoff > 0.0 {
            k = truncate_draft_by_confidence(&step_probs[..k], cutoff, min_keep);
        }
    } else if let Some(smp) = sampler {
        draft_recent.clear();
        if penalty_window > 0 && !recent.is_empty() {
            draft_recent.extend_from_slice(&recent[recent.len().saturating_sub(penalty_window)..]);
        }
        let (u_vals, u_ids, gates, selector) = dflash2.draft_outputs_and_selector_mut();
        let mut bridge = SamplerBridge(smp);
        k = sample_dflash2_stochastic_draft(
            &mut bridge,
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
            pdists,
            min_keep,
        );
        for (dst, src) in ddists[..k].iter_mut().zip(pdists[..k].iter()) {
            *dst = DraftDist {
                count: src.count,
                ids: src.ids,
                probs: src.probs,
            };
        }
    }
    let neural_k = k;
    if use_chain && k < max_rem {
        let mut app = [0i32; 7];
        let n_app = chain.extend_after_draft(
            &batch[1..=k],
            &mut app[..lookup_chain.min(max_rem - k)],
            CHAIN_DEFAULT_MIN_MATCH_LEN,
        );
        batch[1 + k..1 + k + n_app].copy_from_slice(&app[..n_app]);
        k += n_app;
        if !greedy {
            for (t, dist) in ddists.iter_mut().enumerate().take(k).skip(neural_k) {
                *dist = DraftDist::point_mass(batch[t + 1]);
            }
        }
    }
    k
}

pub(crate) fn verify_draft_round(
    k: usize,
    batch: &[i32; 8],
    vvals: &[f32],
    vids: &[i32],
    ddists: &[DraftDist; 8],
    mut sampler: Option<&mut TokenSampler>,
    lookup: &mut PromptLookupIndex,
    chain: &mut ChainLookupIndex,
    use_lookup: bool,
    use_chain: bool,
    recent: &mut Vec<i32>,
    generated: &mut Vec<i32>,
    max_new_tokens: usize,
    eos_id: i32,
    mut cur_tok: i32,
) -> (usize, bool, bool, i32) {
    let track_recent = sampler.is_some();
    let (mut accepted, mut all_acc, mut hit_eos) = (0usize, true, false);
    for (i, &draft_tok) in batch[1..=k].iter().enumerate() {
        let r = i * LM_VERIFY_TOPK;
        let (acc, tok) = if let Some(smp) = sampler.as_deref_mut() {
            let res = smp.verify_draft_from_topk(
                &vvals[r..r + LM_VERIFY_TOPK],
                &vids[r..r + LM_VERIFY_TOPK],
                draft_tok,
                &ddists[i],
                recent,
            );
            (res.accepted, res.token)
        } else {
            (vids[r] == draft_tok, vids[r])
        };
        push_spec_tok(
            generated,
            lookup,
            chain,
            use_lookup,
            use_chain,
            recent,
            track_recent,
            tok,
        );
        if acc {
            accepted += 1;
            if (eos_id >= 0 && tok == eos_id) || generated.len() >= max_new_tokens {
                all_acc = false;
                hit_eos = eos_id >= 0 && tok == eos_id;
                break;
            }
        } else {
            (cur_tok, all_acc) = (tok, false);
            if eos_id >= 0 && tok == eos_id {
                hit_eos = true;
            }
            break;
        }
    }
    if all_acc && generated.len() < max_new_tokens {
        let r = k * LM_VERIFY_TOPK;
        cur_tok = sampler.map_or(vids[r], |smp| {
            smp.sample_from_topk(
                &vvals[r..r + LM_VERIFY_TOPK],
                &vids[r..r + LM_VERIFY_TOPK],
                recent,
            )
        });
        push_spec_tok(
            generated,
            lookup,
            chain,
            use_lookup,
            use_chain,
            recent,
            track_recent,
            cur_tok,
        );
        if eos_id >= 0 && cur_tok == eos_id {
            hit_eos = true;
        }
    }
    (accepted, all_acc, hit_eos, cur_tok)
}
