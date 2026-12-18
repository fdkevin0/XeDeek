//! DFlash2/MTP speculative decoding loop integrated with [`PrefixCacheManager`]
//! so multi-turn and shared-prefix requests skip cold prefill while preserving
//! lossless Target verification.

use std::time::Instant;

use xedeek_runtime::api::{PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::SamplingParams;

use super::{build_checkpoints, CacheLookupOutcome, PrefixCacheManager};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::spec_decode::{
    sample_tail_from_vws, SpeculativeBackend, SpeculativeDecoder, SpeculativeStats,
};
use crate::flash_next::verify::{prefill_prompt_with_aux, prefill_prompt_with_mtp};
use crate::spec_driver::{
    initial_recent, ms_since, new_sampler_from_params, prefill_tail_len, sample_or_argmax,
    SpecIndexes,
};
use crate::EngineError;

/// Output telemetry returned by [`run_speculative_with_cache`].
pub(crate) type SpecRunOutput = crate::causal_target::CustomSpecOutput;

/// Live Slot-0 speculative state yielded when a 2nd concurrent request arrives (`B: 1 -> >= 2`).
pub(crate) struct YieldedSpecState {
    pub cur_tok: i32,
    pub cur_pos: usize,
    pub generated: Vec<i32>,
    pub recent_tokens: Vec<i32>,
    pub stats: SpeculativeStats,
    pub cache_tier: i32,
    pub cached_tokens: usize,
    pub restore_ms: f64,
}

/// Outcome of an interruptible `B == 1` speculative run.
pub(crate) enum SpecRunOutcome {
    Finished(SpecRunOutput),
    Yielded(YieldedSpecState),
}

fn prefill_checkpoints(
    model: &mut LoadedModel,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    restored_len: usize,
    prior_lcp: usize,
    cache_plan: &PromptCachePlan,
    allow_nvme: bool,
) -> Result<usize, EngineError> {
    let mut off = restored_len;
    if model.active_multimodal.is_none() {
        for cp in build_checkpoints(prompt_ids.len(), restored_len, prior_lcp, cache_plan) {
            prefill_tokens(model, &prompt_ids[off..cp], off, false, false)?;
            cache.save_checkpoint(model, &prompt_ids[..cp], None, None, allow_nvme)?;
            off = cp;
        }
    }
    Ok(off)
}

fn finish_outcome(
    cache: &mut PrefixCacheManager,
    spec: &SpeculativeDecoder,
    is_multimodal: bool,
    prompt_ids: &[i32],
    generated: Vec<i32>,
    stats: SpeculativeStats,
    outcome: CacheLookupOutcome,
    next_argmax: Option<i32>,
) -> SpecRunOutcome {
    if !is_multimodal {
        cache.record_l1_resident(
            prompt_ids,
            &generated,
            next_argmax,
            spec.dflash2().map(DFlash2Runner::ctx_len),
        );
        cache.record_recent_prompt(prompt_ids);
    }
    SpecRunOutcome::Finished(SpecRunOutput {
        generated,
        stats,
        cache_tier: outcome.cache_tier,
        cached_tokens: outcome.cached_tokens,
        restore_ms: outcome.restore_ms,
    })
}

/// Executes prefix-cached DFlash2/MTP speculative generation for `prompt_ids`.
pub(crate) fn run_speculative_with_cache<F>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    cache_plan: &PromptCachePlan,
    max_new_tokens: usize,
    stops: StopTokens<'_>,
    sampling: &SamplingParams,
    on_batch: F,
) -> Result<SpecRunOutput, EngineError>
where
    F: FnMut(&[i32]) -> bool,
{
    match run_speculative_with_cache_interruptible(
        model,
        spec,
        cache,
        prompt_ids,
        cache_plan,
        max_new_tokens,
        stops,
        sampling,
        on_batch,
        || false,
    )? {
        SpecRunOutcome::Finished(out) => Ok(out),
        SpecRunOutcome::Yielded(_) => unreachable!("non-interruptible spec run never yields"),
    }
}

/// Executes prefix-cached speculative generation on Slot `0`, yielding cleanly after
/// the current committed verify round whenever `should_yield()` returns `true`.
pub(crate) fn run_speculative_with_cache_interruptible<F, Y>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    cache_plan: &PromptCachePlan,
    max_new_tokens: usize,
    stops: StopTokens<'_>,
    sampling: &SamplingParams,
    mut on_batch: F,
    mut should_yield: Y,
) -> Result<SpecRunOutcome, EngineError>
where
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let mut stats = SpeculativeStats::default();
    if prompt_ids.is_empty() || max_new_tokens == 0 {
        return Ok(SpecRunOutcome::Finished(SpecRunOutput::default()));
    }
    let is_multimodal = model.active_multimodal.is_some();
    let pure_greedy = sampling.is_pure_greedy();
    let allow_nvme = !is_multimodal && cache.effective_allow_nvme(cache_plan);
    let prior_lcp = if is_multimodal {
        0
    } else {
        cache.best_recent_lcp(prompt_ids)
    };
    let outcome = if is_multimodal {
        spec.reset_draft_context(0);
        CacheLookupOutcome::default()
    } else {
        match &mut spec.backend {
            SpeculativeBackend::DFlash2(dflash2) => cache.lookup_and_restore(
                model,
                prompt_ids,
                !pure_greedy,
                Some((dflash2, &mut spec.vws)),
            )?,
            SpeculativeBackend::Qwen4Mtp(mtp, _) => {
                // `need_logits = true` ensures at least the final prompt token runs so Target
                // produces fresh `target_hc_hidden` for the first MTP draft step.
                let o = cache.lookup_and_restore(model, prompt_ids, true, None)?;
                mtp.reset_context(o.cached_tokens);
                o
            }
        }
    };
    let restored_len = outcome.cached_tokens;

    spec.reset_round_state();
    let mut sampler = new_sampler_from_params(sampling);
    let mut recent_tokens = initial_recent(prompt_ids, sampling, max_new_tokens);

    let tp0 = Instant::now();
    if max_new_tokens == 1 {
        let (tok, next_argmax) = if let Some(tok) = outcome.exact_next_token {
            stats.prefill_ms = outcome.restore_ms;
            (tok, tok)
        } else {
            let off = prefill_checkpoints(
                model,
                cache,
                prompt_ids,
                restored_len,
                prior_lcp,
                cache_plan,
                allow_nvme,
            )?;
            let (argmax_tok, logits_opt) =
                prefill_tokens(model, &prompt_ids[off..], off, true, !pure_greedy)?;
            stats.prefill_ms = ms_since(tp0);
            let tok = sample_or_argmax(sampler.as_mut(), argmax_tok, logits_opt, &recent_tokens);
            if !is_multimodal {
                let _ =
                    cache.save_checkpoint(model, prompt_ids, Some(argmax_tok), None, allow_nvme);
            }
            (tok, argmax_tok)
        };
        if !on_batch(&[tok]) {
            stats.cancelled = true;
        }
        stats.total_emitted = 1;
        return Ok(finish_outcome(
            cache,
            spec,
            is_multimodal,
            prompt_ids,
            vec![tok],
            stats,
            outcome,
            Some(next_argmax),
        ));
    }

    let (cur_tok, tail_save) = if restored_len == prompt_ids.len() {
        stats.prefill_ms = outcome.restore_ms;
        let tok = outcome
            .exact_next_token
            .ok_or_else(|| EngineError::Runtime("exact prefix hit missing next_token".into()))?;
        (tok, None)
    } else {
        let off = prefill_checkpoints(
            model,
            cache,
            prompt_ids,
            restored_len,
            prior_lcp,
            cache_plan,
            allow_nvme,
        )?;
        let tail_len = prefill_tail_len(prompt_ids.len() - off);
        let (argmax_tok, aux_tail) = match &mut spec.backend {
            SpeculativeBackend::DFlash2(dflash2) => {
                let argmax = prefill_prompt_with_aux(
                    model,
                    &mut spec.vws,
                    dflash2,
                    &prompt_ids[off..],
                    off,
                )?;
                let last_take = ((tail_len - 1) % MAX_VERIFY_M) + 1;
                let aux = cache.capture_tail_aux(
                    model,
                    &spec.vws,
                    dflash2,
                    prompt_ids.len() - last_take,
                    last_take,
                )?;
                (argmax, aux)
            }
            SpeculativeBackend::Qwen4Mtp(mtp, _) => {
                mtp.reset_context(off);
                let argmax =
                    prefill_prompt_with_mtp(model, &mut spec.vws, mtp, &prompt_ids[off..], off)?;
                (argmax, None)
            }
        };
        let tok = match sampler.as_mut() {
            Some(smp) => sample_tail_from_vws(&spec.vws, tail_len, smp, &mut recent_tokens)?,
            None => argmax_tok,
        };
        stats.prefill_ms = ms_since(tp0);
        (tok, Some((argmax_tok, aux_tail)))
    };
    model.step_tracker.account_prefill_untracked(
        &model.step_bytes,
        restored_len,
        prompt_ids.len().saturating_sub(restored_len),
    );

    let mut generated = Vec::with_capacity(max_new_tokens);
    SpecIndexes::new(&mut spec.lookup, &mut spec.chain_lookup, &spec.cfg).begin(
        prompt_ids,
        &mut generated,
        cur_tok,
    );
    let batch_ok = on_batch(&[cur_tok]);
    model.step_tracker.mark_first_token();
    if !batch_ok || stops.contains(cur_tok) {
        let next_argmax = tail_save.as_ref().map_or(cur_tok, |(argmax, _)| *argmax);
        if !is_multimodal {
            if let Some((argmax_tok, aux_tail)) = tail_save {
                let _ = cache.save_checkpoint(
                    model,
                    prompt_ids,
                    Some(argmax_tok),
                    aux_tail,
                    allow_nvme,
                );
            }
        }
        stats.cancelled = !batch_ok;
        stats.total_emitted = 1;
        stats.k_choice_counts = *spec.adaptive_ctrl.k_choice_counts();
        return Ok(finish_outcome(
            cache,
            spec,
            is_multimodal,
            prompt_ids,
            generated,
            stats,
            outcome,
            Some(next_argmax),
        ));
    }

    // Stage only the BCS D2H transfer before decode mutates GPU state; assemble Vec<u8> + L2 NVMe write after decode finishes.
    let staged_tail = if is_multimodal {
        None
    } else {
        tail_save.as_ref().and_then(|(argmax_tok, aux_tail)| {
            cache
                .stage_prompt_checkpoint(
                    model,
                    prompt_ids,
                    Some(*argmax_tok),
                    aux_tail.clone(),
                    allow_nvme,
                )
                .ok()
                .flatten()
        })
    };

    let yielded = spec.run_decode_loop_interruptible(
        model,
        cur_tok,
        prompt_ids.len(),
        max_new_tokens,
        stops,
        sampling,
        sampler.as_mut(),
        &mut generated,
        &mut recent_tokens,
        true,
        &mut on_batch,
        &mut stats,
        &mut should_yield,
    )?;
    if let Some(staged) = staged_tail {
        cache.finalize_staged_checkpoint(staged);
    }
    if let Some((y_tok, y_pos)) = yielded {
        return Ok(SpecRunOutcome::Yielded(YieldedSpecState {
            cur_tok: y_tok,
            cur_pos: y_pos,
            generated,
            recent_tokens,
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        }));
    }
    let next_argmax = generated.last().copied().filter(|_| pure_greedy);
    Ok(finish_outcome(
        cache,
        spec,
        is_multimodal,
        prompt_ids,
        generated,
        stats,
        outcome,
        next_argmax,
    ))
}
