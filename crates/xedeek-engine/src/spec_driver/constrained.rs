//! Constrained structured-output Jump-Forward helpers (`harvest_forced_tokens`,
//! `validate_grammar_draft_prefix`) and [`DraftBackend`] orchestration shared across
//! speculative and standalone decoding loops.

use std::time::Instant;

use xedeek_runtime::api::{GenerateRequest, PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::{SamplingParams, StructuredOutputMask, TokenSampler};

use crate::causal_target::{
    CustomSpecOutput, CustomSpecRunOutcome, SpecContinuation, SpecDecodeConfig, SpeculativeStats,
};
use crate::policy::AdaptiveKController;
use crate::EngineError;

use super::{
    copy_recent_window, initial_recent, ms_since, run_spec_loop_constrained, CoupledSampler,
    CoupledSamplingMode, DraftRoundCtx, DraftedBurst, RoundPolicy, RoundReport, SpecIndexes,
    SpecLoopOutcome, SpecLoopState, SpecSession,
};

/// Safe fallback token ID when all GPU-masked Top-64 candidate IDs are `-1`.
#[must_use]
pub(crate) fn fallback_masked_token(mask: Option<&StructuredOutputMask>, eos_id: i32) -> i32 {
    mask.and_then(StructuredOutputMask::first_allowed_token)
        .map_or_else(|| eos_id.max(0), |id| id as i32)
}

/// Harvests zero-entropy forced tokens from `mask` (respecting `rem_gen`, `rem_ctx`, stop
/// tokens, and terminal grammar completion), advancing `mask` across all harvested tokens.
///
/// Returns `(forced_tokens, terminated)` where `terminated` is `true` if generation must stop
/// immediately after emitting `forced_tokens`.
pub(crate) fn harvest_forced_tokens(
    mask: &mut StructuredOutputMask,
    rem_gen: usize,
    rem_ctx: usize,
    stops: StopTokens<'_>,
    has_eos: bool,
) -> (Vec<i32>, bool) {
    if rem_gen == 0 {
        return (Vec::new(), true);
    }
    let ff = mask.compute_ff_tokens();
    if ff.is_empty() {
        return (Vec::new(), false);
    }
    let mut forced = Vec::with_capacity(ff.len().min(rem_gen));
    let mut terminated = false;
    for tok_u32 in ff {
        if forced.len() >= rem_gen {
            terminated = true;
            break;
        }
        if !mask.advance_token(tok_u32) {
            break;
        }
        let tok = tok_u32 as i32;
        forced.push(tok);
        if stops.contains(tok)
            || (!has_eos && mask.is_complete())
            || forced.len() >= rem_gen
            || forced.len() >= rem_ctx
        {
            terminated = true;
            break;
        }
    }
    (forced, terminated)
}

/// Validates a speculative candidate prefix (e.g. from `PromptLookupIndex`) against `mask`,
/// returning the longest grammar-valid prefix length while preserving `mask` state identically.
pub(crate) fn validate_grammar_draft_prefix(
    mask: &mut StructuredOutputMask,
    candidates: &[i32],
) -> usize {
    let mut valid = 0usize;
    for &tok in candidates {
        let Ok(tok_u32) = u32::try_from(tok) else {
            break;
        };
        if !mask.advance_token(tok_u32) {
            break;
        }
        valid += 1;
        if mask.is_complete() {
            break;
        }
    }
    if valid > 0 {
        let _ = mask.rollback(valid);
    }
    valid
}

/// Appends one packed bitmask row for `mask`'s current state onto `dst`, returning `row_stride_u32`.
pub(crate) fn push_mask_row(mask: &StructuredOutputMask, dst: &mut Vec<u32>) -> usize {
    let stride = mask.row_stride_u32();
    let start = dst.len();
    dst.resize(start + stride, 0u32);
    if let Some(words) = mask.bitmask_u32() {
        dst[start..start + stride].copy_from_slice(words);
    } else {
        let vocab_len = mask.vocab_len();
        let full = vocab_len / 32;
        dst[start..start + full].fill(u32::MAX);
        let rem = vocab_len % 32;
        if rem > 0 {
            dst[start + full] = (1u32 << rem) - 1;
        }
    }
    stride
}

/// Borrowed per-request inputs passed to [`run_draft_backend_interruptible`].
#[derive(Clone, Copy)]
pub(crate) struct DraftRunReq<'a> {
    pub(crate) prompt_ids: &'a [i32],
    pub(crate) cache_plan: &'a PromptCachePlan,
    pub(crate) stops: StopTokens<'a>,
    pub(crate) sampling: &'a SamplingParams,
}

impl<'a> DraftRunReq<'a> {
    #[inline]
    pub(crate) fn from_generate(req: &'a GenerateRequest) -> Self {
        Self {
            prompt_ids: &req.prompt_ids,
            cache_plan: &req.cache_plan,
            stops: req.stop_tokens(),
            sampling: &req.sampling,
        }
    }
}

/// Prefill outcome returned by [`DraftBackend::prefill`] before entering the unified loop.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DraftPrefillOutcome {
    pub(crate) cur_tok: i32,
    pub(crate) cache_tier: i32,
    pub(crate) cached_tokens: usize,
    pub(crate) restore_ms: f64,
    pub(crate) prefill_ms: f64,
}

/// Unified zero-overhead speculative drafter backend orchestrated by
/// [`run_draft_backend_interruptible`] across Embedded MTP, `EAGLE-3`, and `DFlash2`.
pub(crate) trait DraftBackend: SpecSession {
    /// Whether stochastic sampling uses [`CoupledSampler`] (`true`: MTP, EAGLE-3) vs legacy
    /// [`TokenSampler`] (`false`: DFlash2).
    fn uses_coupled_sampler(&self) -> bool {
        true
    }

    /// Whether [`CoupledSampler`] is initialized before [`Self::prefill`] (`true`: EAGLE-3)
    /// vs after prefill using `recent` (`false`: Embedded MTP, which samples full-vocab prefill
    /// logits via [`TokenSampler`]).
    fn couple_prefill_token(&self) -> bool {
        true
    }

    /// Resets per-request draft state and prefills `req.prompt_ids`, returning the first emitted
    /// token and prefix-cache telemetry.
    fn prefill(
        &mut self,
        req: &DraftRunReq<'_>,
        max_gen: usize,
        coupled: Option<&mut CoupledSampler>,
        sampler: Option<&mut TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<DraftPrefillOutcome, EngineError>;

    /// Prefills `req.prompt_ids` with an optional [`StructuredOutputMask`] applied to the first
    /// token's logits (default delegates to [`Self::prefill`]).
    fn prefill_constrained(
        &mut self,
        req: &DraftRunReq<'_>,
        max_gen: usize,
        coupled: Option<&mut CoupledSampler>,
        sampler: Option<&mut TokenSampler>,
        _mask: Option<&StructuredOutputMask>,
        recent: &mut Vec<i32>,
    ) -> Result<DraftPrefillOutcome, EngineError> {
        self.prefill(req, max_gen, coupled, sampler, recent)
    }

    /// Invoked right after the prefill token is streamed to `on_batch`.
    fn on_first_token_emitted(&mut self, _max_gen: usize) {}

    /// Invoked immediately before entering the decode loop (after early-exit checks).
    fn before_decode_loop(&mut self, _req: &DraftRunReq<'_>) -> Result<(), EngineError> {
        Ok(())
    }

    /// Invoked after the decode loop exits (both `Finished` and `Yielded`).
    fn after_decode_loop(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Finalizes request state and populates backend-owned stats on early exit or completion.
    fn on_complete(
        &mut self,
        _req: &DraftRunReq<'_>,
        _generated: &[i32],
        _stats: &mut SpeculativeStats,
        _early_exit: bool,
    ) {
    }
}

/// Executes a complete interruptible speculative request through any [`DraftBackend`].
pub(crate) fn run_draft_backend_interruptible<B: DraftBackend>(
    backend: &mut B,
    idx: &mut SpecIndexes<'_>,
    req: &DraftRunReq<'_>,
    max_gen: usize,
    on_batch: &mut dyn FnMut(&[i32]) -> bool,
    should_yield: &mut dyn FnMut() -> bool,
) -> Result<CustomSpecRunOutcome, EngineError> {
    run_draft_backend_interruptible_constrained(
        backend,
        idx,
        req,
        max_gen,
        None,
        -1,
        on_batch,
        should_yield,
    )
}

/// Executes a complete interruptible speculative request with an optional [`StructuredOutputMask`].
#[expect(
    clippy::too_many_arguments,
    reason = "orchestrates prefill, constrained mask, and unified speculative loop"
)]
pub(crate) fn run_draft_backend_interruptible_constrained<B: DraftBackend>(
    backend: &mut B,
    idx: &mut SpecIndexes<'_>,
    req: &DraftRunReq<'_>,
    max_gen: usize,
    mut mask: Option<StructuredOutputMask>,
    eos_id: i32,
    on_batch: &mut dyn FnMut(&[i32]) -> bool,
    should_yield: &mut dyn FnMut() -> bool,
) -> Result<CustomSpecRunOutcome, EngineError> {
    if req.prompt_ids.is_empty() || max_gen == 0 {
        return Ok(CustomSpecRunOutcome::Finished(CustomSpecOutput::default()));
    }
    let greedy = req.sampling.is_pure_greedy();
    let use_coupled = !greedy && backend.uses_coupled_sampler();
    let mut recent = initial_recent(req.prompt_ids, req.sampling, max_gen);
    let mut sampler = (!greedy && (!use_coupled || !backend.couple_prefill_token()))
        .then(|| TokenSampler::new(req.sampling.clone()));
    let mut coupled = (use_coupled && backend.couple_prefill_token()).then(|| {
        CoupledSampler::new(
            req.sampling.clone(),
            CoupledSamplingMode::GumbelMax,
            req.prompt_ids,
        )
    });

    let pf = backend.prefill_constrained(
        req,
        max_gen,
        coupled.as_mut(),
        sampler.as_mut(),
        mask.as_ref(),
        &mut recent,
    )?;
    if let Some(m) = mask.as_mut() {
        let _ = m.advance_token(pf.cur_tok.max(0) as u32);
    }
    let mut generated = Vec::with_capacity(max_gen);
    idx.begin(req.prompt_ids, &mut generated, pf.cur_tok);
    let batch_ok = on_batch(&[pf.cur_tok]);
    backend.on_first_token_emitted(max_gen);

    let mut stats = SpeculativeStats {
        prefill_ms: pf.prefill_ms,
        ..Default::default()
    };
    let done_grammar = eos_id < 0 && mask.as_ref().is_some_and(StructuredOutputMask::is_complete);
    if max_gen == 1 || !batch_ok || req.stops.contains(pf.cur_tok) || done_grammar {
        stats.cancelled = !batch_ok;
        backend.on_complete(req, &generated, &mut stats, true);
        return Ok(CustomSpecRunOutcome::Finished(CustomSpecOutput {
            generated,
            stats,
            cache_tier: pf.cache_tier,
            cached_tokens: pf.cached_tokens,
            restore_ms: pf.restore_ms,
        }));
    }

    backend.before_decode_loop(req)?;
    if use_coupled && coupled.is_none() {
        coupled = Some(CoupledSampler::new(
            req.sampling.clone(),
            CoupledSamplingMode::GumbelMax,
            &recent,
        ));
    }
    let t_dec = Instant::now();
    let loop_state = SpecLoopState {
        cur_tok: pf.cur_tok,
        cur_pos: req.prompt_ids.len(),
        max_gen,
        stops: req.stops,
        sampler: if use_coupled { None } else { sampler.as_mut() },
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let (outcome, next_tok, next_pos) = run_spec_loop_constrained(
        backend,
        idx,
        loop_state,
        coupled.as_mut(),
        mask.as_mut(),
        eos_id,
        on_batch,
        should_yield,
    )?;
    backend.after_decode_loop()?;
    stats.decode_ms += ms_since(t_dec);

    if outcome == SpecLoopOutcome::Yielded {
        return Ok(CustomSpecRunOutcome::Yielded(Box::new(SpecContinuation {
            cur_tok: next_tok,
            cur_pos: next_pos,
            generated,
            recent,
            sampler,
            t_dec: Instant::now(),
            stats,
            cache_tier: pf.cache_tier,
            cached_tokens: pf.cached_tokens,
            restore_ms: pf.restore_ms,
        })));
    }
    backend.on_complete(req, &generated, &mut stats, false);
    Ok(CustomSpecRunOutcome::Finished(CustomSpecOutput {
        generated,
        stats,
        cache_tier: pf.cache_tier,
        cached_tokens: pf.cached_tokens,
        restore_ms: pf.restore_ms,
    }))
}

/// Non-interruptible wrapper over [`run_draft_backend_interruptible`].
pub(crate) fn run_draft_backend<B: DraftBackend>(
    backend: &mut B,
    idx: &mut SpecIndexes<'_>,
    req: &DraftRunReq<'_>,
    max_gen: usize,
    on_batch: &mut dyn FnMut(&[i32]) -> bool,
) -> Result<CustomSpecOutput, EngineError> {
    match run_draft_backend_interruptible(backend, idx, req, max_gen, on_batch, &mut || false)? {
        CustomSpecRunOutcome::Finished(out) => Ok(out),
        CustomSpecRunOutcome::Yielded(_) => unreachable!("non-interruptible backend never yields"),
    }
}

/// Shared adaptive-K, runtime-gate, prompt-lookup, and penalty-window control state used by
/// standalone external drafters (`EAGLE-3` and `DFlash2`).
pub(crate) struct ExternalDraftControl<'a> {
    adaptive: &'a mut AdaptiveKController,
    policy: RoundPolicy,
    max_dk: usize,
    penalty_window: usize,
    draft_recent: Vec<i32>,
}

impl<'a> ExternalDraftControl<'a> {
    pub(crate) fn new(
        adaptive: &'a mut AdaptiveKController,
        cfg: &SpecDecodeConfig,
        max_dk: usize,
        penalty_window: usize,
    ) -> Self {
        Self {
            adaptive,
            policy: RoundPolicy::for_external_drafter(
                cfg.draft_conf.clamp(0.0, 1.0),
                cfg.adaptive_k,
                max_dk,
            ),
            max_dk,
            penalty_window,
            draft_recent: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn cutoff(&self) -> f32 {
        self.policy.cutoff()
    }

    pub(crate) fn reset_for_request(&mut self) {
        self.adaptive.reset_for_request();
    }

    pub(crate) fn copy_recent(&mut self, recent: &[i32]) {
        copy_recent_window(&mut self.draft_recent, recent, self.penalty_window);
    }

    pub(crate) fn sample_topk_step(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        step: usize,
        vals: &[f32],
        ids: &[i32],
    ) -> (i32, f32) {
        ctx.sample_topk_step(step, vals, ids, &mut self.draft_recent, self.penalty_window)
    }

    pub(crate) fn with_recent_mut<R>(
        &mut self,
        recent: &[i32],
        f: impl FnOnce(&mut Vec<i32>, bool) -> R,
    ) -> R {
        copy_recent_window(&mut self.draft_recent, recent, self.penalty_window);
        f(&mut self.draft_recent, self.penalty_window > 0)
    }

    /// Checks remaining context, runtime gate, and prompt-lookup index.
    ///
    /// Returns `None` for target-only fallback, `Some(Ok(burst))` on a prompt-lookup hit, or
    /// `Some(Err((planned_k, max_rem)))` after writing `ctx.batch[0] = ctx.cur_tok`.
    pub(crate) fn plan_or_lookup(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        max_k: usize,
        lookup_sets_planned_k: bool,
    ) -> Option<Result<DraftedBurst, (usize, usize)>> {
        if max_k < 1 {
            return None;
        }
        let max_rem = self.policy.plan_max_k(ctx.rem_gen.min(max_k))?;
        let greedy = ctx.is_greedy();
        if self.policy.lookup_ready() {
            let k = ctx.idx.lookup_draft(
                self.max_dk,
                max_rem,
                ctx.cur_tok,
                ctx.batch,
                ctx.ddists,
                greedy,
            );
            if k > 0 {
                return Some(Ok(DraftedBurst {
                    k,
                    planned_k: if lookup_sets_planned_k { k } else { 0 },
                    used_lookup: true,
                }));
            }
        }
        let planned_k = self.adaptive.select_k(max_rem);
        ctx.batch[0] = ctx.cur_tok;
        Some(Err((planned_k, max_rem)))
    }

    pub(crate) fn observe_round(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.policy.observe(self.adaptive, stats, report);
    }

    pub(crate) fn observe_ordinary(&mut self, step_ms: f64) {
        self.policy.observe_ordinary_step(step_ms);
    }

    pub(crate) fn finish_stats(&self, stats: &mut SpeculativeStats, early_exit: bool) {
        if !early_exit {
            stats.k_choice_counts = *self.adaptive.k_choice_counts();
        }
    }
}
