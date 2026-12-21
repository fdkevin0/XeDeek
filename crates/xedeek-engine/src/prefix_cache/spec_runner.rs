//! DFlash2/MTP speculative decoding loop integrated with [`PrefixCacheManager`]
//! so multi-turn and shared-prefix requests skip cold prefill while preserving
//! lossless Target verification.

use std::time::Instant;

use xedeek_runtime::api::{PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::SamplingParams;

use super::{CacheLookupOutcome, PrefixCacheManager};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::spec_decode::{SpeculativeBackend, SpeculativeDecoder, SpeculativeStats};
use crate::spec_driver::{
    initial_recent, ms_since, new_sampler_from_params, prefill_tail_len, sample_or_argmax,
    SpecContinuation, SpecIndexes,
};
use crate::EngineError;

/// Output telemetry returned by [`run_speculative_with_cache`].
pub(crate) type SpecRunOutput = crate::causal_target::CustomSpecOutput;

/// Outcome of an interruptible `B == 1` speculative run.
pub(crate) enum SpecRunOutcome {
    Finished(SpecRunOutput),
    Yielded(Box<SpecContinuation>),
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
        for cp in model.prefill_plan.checkpoints(
            prompt_ids.len(),
            restored_len,
            prior_lcp,
            cache_plan,
            allow_nvme,
        ) {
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
                // An exact greedy hit has no pending HC. The first target-only step supplies it.
                let o = cache.lookup_and_restore(model, prompt_ids, !pure_greedy, None)?;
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
        let (tok, argmax_tok) = spec.prefill_prompt(
            model,
            &prompt_ids[off..],
            off,
            sampler.as_mut(),
            &mut recent_tokens,
        )?;
        let aux_tail = if let Some(dflash2) = spec.dflash2() {
            let tail_len = prefill_tail_len(prompt_ids.len() - off);
            let last_take = ((tail_len - 1) % MAX_VERIFY_M) + 1;
            cache.capture_tail_aux(
                model,
                &spec.vws,
                dflash2,
                prompt_ids.len() - last_take,
                last_take,
            )?
        } else {
            None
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
        return Ok(SpecRunOutcome::Yielded(Box::new(SpecContinuation {
            cur_tok: y_tok,
            cur_pos: y_pos,
            generated,
            recent: recent_tokens,
            sampler,
            t_dec: Instant::now(),
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        })));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_flash_next_model, spec_decode::SpecDecodeConfig, FlashNextLoadOptions};
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model with embedded MTP"]
    fn mtp_streams_the_full_vocab_first_draw_but_caches_the_target_argmax(
    ) -> Result<(), EngineError> {
        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
            .join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&dir, &opts)?;
        let mut spec = SpeculativeDecoder::new(&mut model, &dir, SpecDecodeConfig::default())?;
        let mut cache = PrefixCacheManager::new(&dir, &mut model, &opts, None)?;
        let prompt = [
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
        ];
        let sampling = SamplingParams {
            temperature: 3.0,
            seed: 42,
            ..SamplingParams::greedy()
        };

        let (argmax, logits) = prefill_tokens(&mut model, &prompt, 0, true, true)?;
        let (first, _) = spec.generate(&mut model, &prompt, 1, -1, &sampling)?;
        // An accidental return to sampling the verifier's Top-64 cannot produce this token.
        let mut logits = logits.unwrap();
        let score = logits[first[0] as usize];
        let (_, cutoff, _) = logits.select_nth_unstable_by(63, |a, b| b.total_cmp(a));
        assert!(score < *cutoff);

        let (direct, stats) =
            spec.generate_stream(&mut model, &prompt, 4, first[0], &sampling, |_| true)?;
        assert_eq!(direct, first);
        assert_eq!(stats.verify_rounds, 0);
        let mut streamed = Vec::new();
        let out = run_speculative_with_cache(
            &mut model,
            &mut spec,
            &mut cache,
            &prompt,
            &PromptCachePlan::default(),
            4,
            StopTokens::new(-1, &first),
            &sampling,
            |batch| {
                streamed.extend_from_slice(batch);
                true
            },
        )?;
        assert_eq!(streamed, first);
        assert_eq!(out.generated, first);
        assert!(!out.stats.cancelled);
        assert_eq!(out.stats.verify_rounds, 0);
        let hit = cache.lookup_and_restore(&mut model, &prompt, false, None)?;
        assert_eq!(hit.cached_tokens, prompt.len());
        assert_eq!(hit.exact_next_token, Some(argmax));
        Ok(())
    }
}
