//! DFlash2 speculative decoding loop integrated with [`PrefixCacheManager`]
//! so multi-turn and shared-prefix requests skip cold prefill while preserving
//! lossless Target verification.

use std::time::Instant;

use xedeek_runtime::api::PromptCachePlan;
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

use super::types::AuxTailSnapshot;
use super::{build_checkpoints, CacheLookupOutcome, PrefixCacheManager};
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::spec_decode::{
    push_spec_tok, sample_tail_from_vws, SpeculativeBackend, SpeculativeDecoder, SpeculativeStats,
};
use crate::flash_next::verify::{prefill_prompt_with_aux, prefill_prompt_with_mtp};
use crate::EngineError;

/// Output telemetry returned by [`run_speculative_with_cache`].
pub(crate) struct SpecRunOutput {
    pub generated: Vec<i32>,
    pub stats: SpeculativeStats,
    pub cache_tier: i32,
    pub cached_tokens: usize,
    pub restore_ms: f64,
}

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

/// Outcome of an interruptible `B == 1` DFlash2 speculative run.
pub(crate) enum SpecRunOutcome {
    Finished(SpecRunOutput),
    Yielded(YieldedSpecState),
}

fn prefill_dflash2_tail(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    restored_len: usize,
    prior_lcp: usize,
    cache_plan: &PromptCachePlan,
    sampler: Option<&mut TokenSampler>,
    recent_tokens: &mut Vec<i32>,
    allow_l3: bool,
) -> Result<(i32, i32, Option<AuxTailSnapshot>), EngineError> {
    let is_multimodal = model.active_multimodal.is_some();
    let cps = if is_multimodal {
        Vec::new()
    } else {
        build_checkpoints(prompt_ids.len(), restored_len, prior_lcp, cache_plan)
    };
    let mut off = restored_len;
    for cp in cps {
        prefill_tokens(model, &prompt_ids[off..cp], off, false, false)?;
        cache.save_checkpoint(model, &prompt_ids[..cp], None, None, allow_l3)?;
        off = cp;
    }
    let suffix_len = prompt_ids.len() - off;
    let (argmax_tok, aux_tail) = match &mut spec.backend {
        SpeculativeBackend::DFlash2(dflash2) => {
            let argmax_tok =
                prefill_prompt_with_aux(model, &mut spec.vws, dflash2, &prompt_ids[off..], off)?;
            let tail_len = if suffix_len > 128 { 64 } else { suffix_len };
            let last_take = ((tail_len - 1) % MAX_VERIFY_M) + 1;
            let aux_tail = cache.capture_tail_aux(
                model,
                &spec.vws,
                dflash2,
                prompt_ids.len() - last_take,
                last_take,
            )?;
            (argmax_tok, aux_tail)
        }
        SpeculativeBackend::Qwen4Mtp(mtp) => {
            mtp.reset_context(off);
            let argmax_tok =
                prefill_prompt_with_mtp(model, &mut spec.vws, mtp, &prompt_ids[off..], off)?;
            (argmax_tok, None)
        }
    };
    let tok = if let Some(smp) = sampler {
        let tail_len = if suffix_len > 128 { 64 } else { suffix_len };
        sample_tail_from_vws(&spec.vws, tail_len, smp, recent_tokens)?
    } else {
        argmax_tok
    };
    Ok((tok, argmax_tok, aux_tail))
}

/// Executes prefix-cached DFlash2 speculative generation for `prompt_ids`.
pub(crate) fn run_speculative_with_cache<F>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    cache_plan: &PromptCachePlan,
    max_new_tokens: usize,
    eos_id: i32,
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
        eos_id,
        sampling,
        on_batch,
        || false,
    )? {
        SpecRunOutcome::Finished(out) => Ok(out),
        SpecRunOutcome::Yielded(_) => unreachable!("non-interruptible spec run never yields"),
    }
}

/// Executes prefix-cached DFlash2 speculative generation on Slot `0`, yielding cleanly after
/// the current committed verify round whenever `should_yield()` returns `true`.
pub(crate) fn run_speculative_with_cache_interruptible<F, Y>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    cache_plan: &PromptCachePlan,
    max_new_tokens: usize,
    eos_id: i32,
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
        return Ok(SpecRunOutcome::Finished(SpecRunOutput {
            generated: Vec::new(),
            stats,
            cache_tier: 0,
            cached_tokens: 0,
            restore_ms: 0.0,
        }));
    }
    let is_multimodal = model.active_multimodal.is_some();
    let (pure_greedy, allow_l3, prior_lcp) = (
        sampling.is_pure_greedy(),
        !is_multimodal && cache.effective_allow_l3(cache_plan),
        if is_multimodal {
            0
        } else {
            cache.best_recent_lcp(prompt_ids)
        },
    );
    let outcome = if is_multimodal {
        match &mut spec.backend {
            SpeculativeBackend::DFlash2(dflash2) => dflash2.reset_context(),
            SpeculativeBackend::Qwen4Mtp(mtp) => mtp.reset_context(0),
        }
        CacheLookupOutcome {
            cached_tokens: 0,
            cache_tier: 0,
            restore_ms: 0.0,
            exact_next_token: None,
        }
    } else {
        match &mut spec.backend {
            SpeculativeBackend::DFlash2(dflash2) => {
                let o = cache.lookup_and_restore(
                    model,
                    prompt_ids,
                    !pure_greedy,
                    Some((dflash2, &mut spec.vws)),
                )?;
                if o.cache_tier == 0 {
                    dflash2.reset_context();
                }
                o
            }
            SpeculativeBackend::Qwen4Mtp(mtp) => {
                // For MTP we require at least the final prompt token to run so Target produces fresh
                // `target_hc_hidden` for the first draft step (`need_logits = true` prevents exact-hit skip).
                let o = cache.lookup_and_restore(model, prompt_ids, true, None)?;
                mtp.reset_context(o.cached_tokens);
                o
            }
        }
    };
    let restored_len = outcome.cached_tokens;

    spec.adaptive_ctrl.reset_for_request();
    spec.lookup.reset();
    spec.chain_lookup.reset();
    let mut sampler = (!pure_greedy).then(|| TokenSampler::new(sampling.clone()));
    let mut recent_tokens = Vec::new();
    if !pure_greedy && sampling.penalty_window > 0 {
        let start = prompt_ids.len().saturating_sub(sampling.penalty_window);
        recent_tokens.reserve((prompt_ids.len() - start) + max_new_tokens);
        recent_tokens.extend_from_slice(&prompt_ids[start..]);
    }

    let tp0 = Instant::now();
    if max_new_tokens == 1 {
        let (cur_tok, keep_df2) = if let (true, Some(tok)) =
            (restored_len == prompt_ids.len(), outcome.exact_next_token)
        {
            stats.prefill_ms = outcome.restore_ms;
            (tok, outcome.cache_tier != 0)
        } else {
            let cps = if is_multimodal {
                Vec::new()
            } else {
                build_checkpoints(prompt_ids.len(), restored_len, prior_lcp, cache_plan)
            };
            let mut off = restored_len;
            for cp in cps {
                prefill_tokens(model, &prompt_ids[off..cp], off, false, false)?;
                cache.save_checkpoint(model, &prompt_ids[..cp], None, None, allow_l3)?;
                off = cp;
            }
            let (argmax_tok, logits_opt) =
                prefill_tokens(model, &prompt_ids[off..], off, true, !pure_greedy)?;
            stats.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
            let tok = match (sampler.as_mut(), logits_opt) {
                (Some(smp), Some(mut logits)) => smp.sample(&mut logits, &recent_tokens),
                _ => argmax_tok,
            };
            if !on_batch(&[tok]) {
                stats.cancelled = true;
            }
            if !is_multimodal {
                let _ = cache.save_checkpoint(model, prompt_ids, Some(argmax_tok), None, allow_l3);
                cache.record_l1_resident(
                    prompt_ids,
                    &[tok],
                    outcome.cache_tier == 1 && cache.l1_dflash2_synced(),
                );
                cache.record_recent_prompt(prompt_ids);
            }
            stats.total_emitted = 1;
            return Ok(SpecRunOutcome::Finished(SpecRunOutput {
                generated: vec![tok],
                stats,
                cache_tier: outcome.cache_tier,
                cached_tokens: restored_len,
                restore_ms: outcome.restore_ms,
            }));
        };
        if !on_batch(&[cur_tok]) {
            stats.cancelled = true;
        }
        cache.record_l1_resident(prompt_ids, &[cur_tok], keep_df2);
        cache.record_recent_prompt(prompt_ids);
        stats.total_emitted = 1;
        return Ok(SpecRunOutcome::Finished(SpecRunOutput {
            generated: vec![cur_tok],
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        }));
    }

    let (cur_tok, tail_save) = if restored_len == prompt_ids.len() {
        stats.prefill_ms = outcome.restore_ms;
        let tok = outcome
            .exact_next_token
            .ok_or_else(|| EngineError::Runtime("exact prefix hit missing next_token".into()))?;
        (tok, None)
    } else {
        let (tok, argmax_tok, aux_tail) = prefill_dflash2_tail(
            model,
            spec,
            cache,
            prompt_ids,
            restored_len,
            prior_lcp,
            cache_plan,
            sampler.as_mut(),
            &mut recent_tokens,
            allow_l3,
        )?;
        stats.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        (tok, Some((argmax_tok, aux_tail)))
    };
    model.step_tracker.account_prefill_untracked(
        &model.step_bytes,
        restored_len,
        prompt_ids.len().saturating_sub(restored_len),
    );

    let mut generated = Vec::with_capacity(max_new_tokens);
    let use_chain = spec.cfg.use_prompt_lookup && spec.cfg.lookup_chain > 0;
    for &t in prompt_ids {
        if spec.cfg.use_prompt_lookup {
            spec.lookup.push(t);
        }
        if use_chain {
            spec.chain_lookup.push(t);
        }
    }
    push_spec_tok(
        &mut generated,
        &mut spec.lookup,
        &mut spec.chain_lookup,
        spec.cfg.use_prompt_lookup,
        use_chain,
        &mut recent_tokens,
        false,
        cur_tok,
    );
    let batch_ok = on_batch(&[cur_tok]);
    model.step_tracker.mark_first_token();
    if !batch_ok || (eos_id >= 0 && cur_tok == eos_id) {
        if !is_multimodal {
            if let Some((argmax_tok, aux_tail)) = tail_save {
                let _ =
                    cache.save_checkpoint(model, prompt_ids, Some(argmax_tok), aux_tail, allow_l3);
            }
        }
        stats.cancelled = !batch_ok;
        stats.total_emitted = 1;
        stats.k_choice_counts = *spec.adaptive_ctrl.k_choice_counts();
        if !is_multimodal {
            cache.record_l1_resident(prompt_ids, &generated, true);
            cache.record_recent_prompt(prompt_ids);
        }
        return Ok(SpecRunOutcome::Finished(SpecRunOutput {
            generated,
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        }));
    }

    // Stage only the BCS D2H transfer before decode mutates GPU state; assemble Vec<u8> + L2/L3 after decode finishes.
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
                    allow_l3,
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
        eos_id,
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
        cache.invalidate_l1();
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
    if !is_multimodal {
        cache.record_l1_resident(prompt_ids, &generated, true);
        cache.record_recent_prompt(prompt_ids);
    }
    Ok(SpecRunOutcome::Finished(SpecRunOutput {
        generated,
        stats,
        cache_tier: outcome.cache_tier,
        cached_tokens: restored_len,
        restore_ms: outcome.restore_ms,
    }))
}
