//! Native Qwen4 MTP speculative decoding loop integrated with [`PrefixCacheManager`]
//! so multi-turn and shared-prefix requests skip cold prefill while preserving
//! lossless Target verification.

use std::time::Instant;

use xedeek_runtime::api::{PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::SamplingParams;

use crate::drafters::qwen4_mtp::spec_decode::{SpeculativeDecoder, SpeculativeStats};
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::prefix_cache_host::FlashPrefixHost as Host;
use crate::prefix_cache::{CacheLookupOutcome, PrefixCacheManager};
use crate::spec_driver::{
    initial_recent, ms_since, new_sampler_from_params, sample_or_argmax, SpecContinuation,
};
use crate::telemetry::step_metrics::StepEvent;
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
            cache.save_checkpoint(Host(model), &prompt_ids[..cp], None, allow_nvme)?;
            off = cp;
        }
    }
    Ok(off)
}

/// Bundled per-request parameters for prefix-cached speculative generation.
pub(crate) struct SpecCacheRunReq<'a> {
    pub(crate) prompt_ids: &'a [i32],
    pub(crate) cache_plan: &'a PromptCachePlan,
    pub(crate) max_new_tokens: usize,
    pub(crate) stops: StopTokens<'a>,
    pub(crate) sampling: &'a SamplingParams,
}

struct SpecPrepCtx {
    is_multimodal: bool,
    pure_greedy: bool,
    allow_nvme: bool,
    prior_lcp: usize,
    outcome: CacheLookupOutcome,
}

fn finish_outcome(
    cache: &mut PrefixCacheManager,
    is_multimodal: bool,
    prompt_ids: &[i32],
    out: SpecRunOutput,
    next_argmax: Option<i32>,
) -> SpecRunOutcome {
    if !is_multimodal {
        cache.record_l1_resident(prompt_ids, &out.generated, next_argmax);
        cache.record_recent_prompt(prompt_ids);
    }
    SpecRunOutcome::Finished(out)
}

fn prepare_prefix_for_spec(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
) -> Result<SpecPrepCtx, EngineError> {
    let is_multimodal = model.active_multimodal.is_some();
    let pure_greedy = req.sampling.is_pure_greedy();
    let allow_nvme = !is_multimodal && cache.effective_allow_nvme(req.cache_plan);
    let prior_lcp = if is_multimodal {
        0
    } else {
        cache.best_recent_lcp(req.prompt_ids)
    };
    let outcome = if is_multimodal {
        spec.reset_draft_context(0);
        CacheLookupOutcome::default()
    } else {
        // An exact greedy hit has no pending HC. The first target-only step supplies it.
        let o = cache.lookup_and_restore(Host(model), req.prompt_ids, !pure_greedy)?;
        spec.reset_draft_context(o.cached_tokens);
        o
    };
    Ok(SpecPrepCtx {
        is_multimodal,
        pure_greedy,
        allow_nvme,
        prior_lcp,
        outcome,
    })
}

fn run_single_token_spec<F>(
    model: &mut LoadedModel,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    prep: &SpecPrepCtx,
    mut on_batch: F,
) -> Result<SpecRunOutcome, EngineError>
where
    F: FnMut(&[i32]) -> bool,
{
    let mut stats = SpeculativeStats::default();
    let mut sampler = new_sampler_from_params(req.sampling);
    let recent_tokens = initial_recent(req.prompt_ids, req.sampling, req.max_new_tokens);
    let tp0 = Instant::now();
    let (tok, next_argmax) = if let Some(tok) = prep.outcome.exact_next_token {
        stats.prefill_ms = prep.outcome.restore_ms;
        (tok, tok)
    } else {
        let off = prefill_checkpoints(
            model,
            cache,
            req.prompt_ids,
            prep.outcome.cached_tokens,
            prep.prior_lcp,
            req.cache_plan,
            prep.allow_nvme,
        )?;
        let (argmax_tok, logits_opt) =
            prefill_tokens(model, &req.prompt_ids[off..], off, true, !prep.pure_greedy)?;
        stats.prefill_ms = ms_since(tp0);
        let tok = sample_or_argmax(sampler.as_mut(), argmax_tok, logits_opt, &recent_tokens);
        if !prep.is_multimodal {
            let _ = cache.save_checkpoint(
                Host(model),
                req.prompt_ids,
                Some(argmax_tok),
                prep.allow_nvme,
            );
        }
        (tok, argmax_tok)
    };
    if !on_batch(&[tok]) {
        stats.cancelled = true;
    }
    stats.total_emitted = 1;
    let out = SpecRunOutput {
        generated: vec![tok],
        stats,
        cache_tier: prep.outcome.cache_tier,
        cached_tokens: prep.outcome.cached_tokens,
        restore_ms: prep.outcome.restore_ms,
    };
    Ok(finish_outcome(
        cache,
        prep.is_multimodal,
        req.prompt_ids,
        out,
        Some(next_argmax),
    ))
}

struct MultiTokenPrefill {
    cur_tok: i32,
    tail_argmax: Option<i32>,
    prefill_ms: f64,
}

fn prefill_for_multi_token_spec(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    prep: &SpecPrepCtx,
    (sampler, recent_tokens): (
        Option<&mut xedeek_runtime::sampler::TokenSampler>,
        &mut Vec<i32>,
    ),
) -> Result<MultiTokenPrefill, EngineError> {
    let restored_len = prep.outcome.cached_tokens;
    if restored_len == req.prompt_ids.len() {
        let tok = prep
            .outcome
            .exact_next_token
            .ok_or_else(|| EngineError::Runtime("exact prefix hit missing next_token".into()))?;
        return Ok(MultiTokenPrefill {
            cur_tok: tok,
            tail_argmax: None,
            prefill_ms: prep.outcome.restore_ms,
        });
    }
    let tp0 = Instant::now();
    let off = prefill_checkpoints(
        model,
        cache,
        req.prompt_ids,
        restored_len,
        prep.prior_lcp,
        req.cache_plan,
        prep.allow_nvme,
    )?;
    let (tok, argmax_tok) =
        spec.prefill_prompt(model, &req.prompt_ids[off..], off, sampler, recent_tokens)?;
    Ok(MultiTokenPrefill {
        cur_tok: tok,
        tail_argmax: Some(argmax_tok),
        prefill_ms: ms_since(tp0),
    })
}

/// Executes prefix-cached MTP speculative generation for `req.prompt_ids`.
pub(crate) fn run_speculative_with_cache<F>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    on_batch: F,
) -> Result<SpecRunOutput, EngineError>
where
    F: FnMut(&[i32]) -> bool,
{
    match run_speculative_with_cache_interruptible(model, spec, cache, req, on_batch, || false)? {
        SpecRunOutcome::Finished(out) => Ok(out),
        SpecRunOutcome::Yielded(_) => unreachable!("non-interruptible spec run never yields"),
    }
}

fn finish_early_stop_spec(
    model: &mut LoadedModel,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    prep: &SpecPrepCtx,
    (cur_tok, tail_argmax, batch_ok): (i32, Option<i32>, bool),
    (generated, mut stats): (Vec<i32>, SpeculativeStats),
) -> SpecRunOutcome {
    let next_argmax = tail_argmax.unwrap_or(cur_tok);
    if !prep.is_multimodal {
        if let Some(argmax_tok) = tail_argmax {
            let _ = cache.save_checkpoint(
                Host(model),
                req.prompt_ids,
                Some(argmax_tok),
                prep.allow_nvme,
            );
        }
    }
    stats.cancelled = !batch_ok;
    stats.total_emitted = 1;
    let out = SpecRunOutput {
        generated,
        stats,
        cache_tier: prep.outcome.cache_tier,
        cached_tokens: prep.outcome.cached_tokens,
        restore_ms: prep.outcome.restore_ms,
    };
    finish_outcome(
        cache,
        prep.is_multimodal,
        req.prompt_ids,
        out,
        Some(next_argmax),
    )
}

fn finalize_multi_token_spec(
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    prep: &SpecPrepCtx,
    yielded: Option<(i32, usize)>,
    (generated, recent, sampler, stats): (
        Vec<i32>,
        Vec<i32>,
        Option<xedeek_runtime::sampler::TokenSampler>,
        SpeculativeStats,
    ),
) -> SpecRunOutcome {
    let restored_len = prep.outcome.cached_tokens;
    if let Some((y_tok, y_pos)) = yielded {
        return SpecRunOutcome::Yielded(Box::new(SpecContinuation {
            cur_tok: y_tok,
            cur_pos: y_pos,
            generated,
            recent,
            sampler,
            t_dec: Instant::now(),
            stats,
            cache_tier: prep.outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: prep.outcome.restore_ms,
        }));
    }
    let next_argmax = generated.last().copied().filter(|_| prep.pure_greedy);
    let out = SpecRunOutput {
        generated,
        stats,
        cache_tier: prep.outcome.cache_tier,
        cached_tokens: restored_len,
        restore_ms: prep.outcome.restore_ms,
    };
    finish_outcome(cache, prep.is_multimodal, req.prompt_ids, out, next_argmax)
}

/// Executes prefix-cached speculative generation on Slot `0`, yielding cleanly after
/// the current committed verify round whenever `should_yield()` returns `true`.
pub(crate) fn run_speculative_with_cache_interruptible<F, Y>(
    model: &mut LoadedModel,
    spec: &mut SpeculativeDecoder,
    cache: &mut PrefixCacheManager,
    req: &SpecCacheRunReq<'_>,
    mut on_batch: F,
    mut should_yield: Y,
) -> Result<SpecRunOutcome, EngineError>
where
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    if req.prompt_ids.is_empty() || req.max_new_tokens == 0 {
        return Ok(SpecRunOutcome::Finished(SpecRunOutput::default()));
    }
    let prep = prepare_prefix_for_spec(model, spec, cache, req)?;
    spec.reset_round_state();
    if req.max_new_tokens == 1 {
        return run_single_token_spec(model, cache, req, &prep, on_batch);
    }

    let mut stats = SpeculativeStats::default();
    let mut sampler = new_sampler_from_params(req.sampling);
    let mut recent_tokens = initial_recent(req.prompt_ids, req.sampling, req.max_new_tokens);
    let MultiTokenPrefill {
        cur_tok,
        tail_argmax,
        prefill_ms,
    } = prefill_for_multi_token_spec(
        model,
        spec,
        cache,
        req,
        &prep,
        (sampler.as_mut(), &mut recent_tokens),
    )?;
    stats.prefill_ms = prefill_ms;
    let restored_len = prep.outcome.cached_tokens;
    model.step_tracker.record(StepEvent::PrefillUntracked(
        &model.step_bytes,
        restored_len,
        req.prompt_ids.len().saturating_sub(restored_len),
    ));

    let mut generated = Vec::with_capacity(req.max_new_tokens);
    generated.push(cur_tok);
    let batch_ok = on_batch(&[cur_tok]);
    model.step_tracker.record(StepEvent::FirstToken);
    if !batch_ok || req.stops.contains(cur_tok) {
        return Ok(finish_early_stop_spec(
            model,
            cache,
            req,
            &prep,
            (cur_tok, tail_argmax, batch_ok),
            (generated, stats),
        ));
    }

    // Stage only the BCS D2H transfer before decode mutates GPU state; assemble Vec<u8> + L2 NVMe write after decode finishes.
    let staged_tail = (!prep.is_multimodal)
        .then_some(tail_argmax)
        .flatten()
        .and_then(|argmax_tok| {
            cache
                .stage_prompt_checkpoint(
                    Host(model),
                    req.prompt_ids,
                    Some(argmax_tok),
                    prep.allow_nvme,
                )
                .ok()
                .flatten()
        });

    let yielded = spec.run_decode_loop_interruptible(
        model,
        cur_tok,
        req.prompt_ids.len(),
        req.max_new_tokens,
        req.stops,
        req.sampling,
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
    Ok(finalize_multi_token_spec(
        cache,
        req,
        &prep,
        yielded,
        (generated, recent_tokens, sampler, stats),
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
        let mut cache = PrefixCacheManager::new(
            &dir,
            Host(&mut model),
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        )?;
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
        let cache_plan = PromptCachePlan::default();
        let req = SpecCacheRunReq {
            prompt_ids: &prompt,
            cache_plan: &cache_plan,
            max_new_tokens: 4,
            stops: StopTokens::new(-1, &first),
            sampling: &sampling,
        };
        let out = run_speculative_with_cache(&mut model, &mut spec, &mut cache, &req, |batch| {
            streamed.extend_from_slice(batch);
            true
        })?;
        assert_eq!(streamed, first);
        assert_eq!(out.generated, first);
        assert!(!out.stats.cancelled);
        assert_eq!(out.stats.verify_rounds, 0);
        let hit = cache.lookup_and_restore(Host(&mut model), &prompt, false)?;
        assert_eq!(hit.cached_tokens, prompt.len());
        assert_eq!(hit.exact_next_token, Some(argmax));
        Ok(())
    }
}
