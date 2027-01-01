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
    run_spec_loop_constrained, CoupledSampler, CoupledSamplingMode, DraftRoundCtx, DraftedBurst,
    RoundPolicy, RoundReport, SpecIndexes, SpecLoopOutcome, SpecLoopState, SpecSession,
};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_target::MAX_VERIFY_M;
    use crate::lm_head::LM_VERIFY_TOPK;
    use crate::policy::PromptLookupIndex;
    use crate::spec_driver::{CommitAccounting, SpecLoopOutcome, VerifyCommit};
    use std::sync::Arc;
    use xedeek_runtime::sampler::{CanonicalByteEncoder, StructuredOutputFactory};

    fn greedy_encode_vocab(vocab: &[Vec<u8>], text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < bytes.len() {
            let mut best: Option<(usize, u32)> = None;
            for (id, p) in vocab.iter().enumerate() {
                if !p.is_empty()
                    && bytes[off..].starts_with(p)
                    && best.is_none_or(|(len, _)| p.len() > len)
                {
                    best = Some((p.len(), id as u32));
                }
            }
            let Some((len, id)) = best else {
                return Vec::new();
            };
            out.push(id);
            off += len;
        }
        out
    }

    fn build_multi_node_vocab_and_schema() -> (Vec<Vec<u8>>, serde_json::Value, i32) {
        let vocab: Vec<Vec<u8>> = vec![
            b"{".to_vec(),      // 0
            b"}".to_vec(),      // 1
            b"[".to_vec(),      // 2
            b"]".to_vec(),      // 3
            b",".to_vec(),      // 4
            b":".to_vec(),      // 5
            b"\"".to_vec(),     // 6
            b"a".to_vec(),      // 7
            b"k".to_vec(),      // 8
            b"v".to_vec(),      // 9
            b"nodes".to_vec(),  // 10
            b"id".to_vec(),     // 11
            b"host".to_vec(),   // 12
            b"port".to_vec(),   // 13
            b"role".to_vec(),   // 14
            b"worker".to_vec(), // 15
            b"node-0".to_vec(), // 16
            b"1".to_vec(),      // 17
            b"2".to_vec(),      // 18
            b"3".to_vec(),      // 19
            b".int".to_vec(),   // 20
            b"808".to_vec(),    // 21
            b"n".to_vec(),      // 22 (prefix ambiguity)
            b"p".to_vec(),      // 23 (prefix ambiguity)
            Vec::new(),         // 24: EOS
        ];
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "host": { "type": "string" },
                            "port": { "type": "integer" },
                            "role": { "type": "string", "enum": ["worker"] }
                        },
                        "required": ["id", "host", "port", "role"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["nodes"],
            "additionalProperties": false
        });
        (vocab, schema, 24)
    }

    fn multi_node_target_logits(step: usize, vocab_len: usize) -> Vec<f32> {
        // Deterministic target sequence emitting 3 nodes (`node-01`, `node-02`, `node-03`) so
        // node-02/node-03 trigger PromptLookup hits over node-01's repeated schema structure.
        const TARGET: &[usize] = &[
            0, 6, 10, 6, 5, 2, // {"nodes":[
            0, 6, 11, 6, 5, 6, 16, 17, 6, 4, 6, 12, 6, 5, 6, 16, 17, 20, 6, 4, 6, 13, 6, 5, 21, 17,
            4, 6, 14, 6, 5, 6, 15, 6, 1, 4, // node-01,
            0, 6, 11, 6, 5, 6, 16, 18, 6, 4, 6, 12, 6, 5, 6, 16, 18, 20, 6, 4, 6, 13, 6, 5, 21, 18,
            4, 6, 14, 6, 5, 6, 15, 6, 1, 4, // node-02,
            0, 6, 11, 6, 5, 6, 16, 19, 6,
            4, // start of node-03 (truncated by EOS/close below)
        ];
        const TAIL: &[usize] = &[
            6, 12, 6, 5, 6, 16, 19, 20, 6, 4, 6, 13, 6, 5, 21, 19, 4, 6, 14, 6, 5, 6, 15, 6, 1, 3,
            1, 24,
        ];
        let desired = if step < TARGET.len() {
            TARGET[step]
        } else {
            TAIL.get(step - TARGET.len()).copied().unwrap_or(24)
        };
        let mut logits = vec![-2.0f32; vocab_len];
        logits[desired] = 10.0;
        logits
    }

    fn masked_topk_row_from_words(
        logits: &[f32],
        row_words: &[u32],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) {
        let mut scored: Vec<(f32, i32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(id, &v)| {
                let allowed = (row_words[id / 32] >> (id % 32)) & 1 != 0;
                allowed.then_some((v, id as i32))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        out_vals[..LM_VERIFY_TOPK].fill(f32::NEG_INFINITY);
        out_ids[..LM_VERIFY_TOPK].fill(-1);
        for (i, &(v, id)) in scored.iter().take(LM_VERIFY_TOPK).enumerate() {
            out_vals[i] = v;
            out_ids[i] = id;
        }
    }

    struct MultiNodeSpecSession {
        vocab_len: usize,
        prompt_len: usize,
        max_ctx: usize,
        kv_len: usize,
        rejected_lookup_count: usize,
        accepted_lookup_count: usize,
        round_idx: usize,
    }

    impl SpecSession for MultiNodeSpecSession {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        fn draft_round(
            &mut self,
            ctx: &mut DraftRoundCtx<'_, '_, '_>,
        ) -> Result<Option<crate::spec_driver::DraftedBurst>, EngineError> {
            self.round_idx += 1;
            if ctx.forced_len == 0 {
                let lk = ctx.try_prompt_lookup_draft(7, (MAX_VERIFY_M - 1).min(ctx.rem_gen - 1));
                if lk >= 2 {
                    // Alternate rejecting (mimicking `allows_lookup(lk) == false`) and accepting
                    // lookup bursts so both rollback-on-reject and partial-accept-rollback run.
                    if self.rejected_lookup_count <= self.accepted_lookup_count {
                        self.rejected_lookup_count += 1;
                        ctx.rollback_masked_draft();
                    } else {
                        self.accepted_lookup_count += 1;
                        return Ok(Some(crate::spec_driver::DraftedBurst {
                            k: lk,
                            planned_k: lk,
                            used_lookup: true,
                        }));
                    }
                }
            }
            if ctx.forced_len > 2 {
                return Ok(None);
            }
            let max_k = (MAX_VERIFY_M - 1)
                .saturating_sub(ctx.forced_len)
                .min(ctx.rem_gen.saturating_sub(ctx.forced_len + 1))
                .min(2);
            if max_k == 0 {
                return Ok(None);
            }
            ctx.begin_masked_draft();
            let mut k = 0usize;
            for step in 0..max_k {
                let Some(words) = ctx.current_draft_bitmask() else {
                    break;
                };
                // Pick an arbitrary grammar-valid token (intentionally causing partial rejects!).
                let pick = (0..self.vocab_len)
                    .rev()
                    .find(|&id| (words[id / 32] >> (id % 32)) & 1 != 0)
                    .unwrap_or(0) as i32;
                ctx.batch[ctx.forced_len + step + 1] = pick;
                k = step + 1;
                if !ctx.commit_masked_draft_token(pick) {
                    break;
                }
            }
            Ok(Some(crate::spec_driver::DraftedBurst {
                k,
                planned_k: max_k,
                used_lookup: false,
            }))
        }

        fn verify_batch(
            &mut self,
            _: &[i32],
            _: usize,
            _: bool,
            _: &mut [f32],
            _: &mut [i32],
        ) -> Result<(), EngineError> {
            unreachable!("constrained path uses verify_batch_masked")
        }

        fn verify_batch_masked(
            &mut self,
            batch: &[i32],
            pos: usize,
            skip_lm_rows: usize,
            _greedy: bool,
            prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
            vvals: &mut [f32],
            vids: &mut [i32],
        ) -> Result<(), EngineError> {
            let mut words = Vec::new();
            let Some(stride) = prepare_mask(&mut words) else {
                return Ok(());
            };
            let lm_rows = batch.len() - skip_lm_rows;
            for row in 0..lm_rows {
                let gen_step = (pos + skip_lm_rows + row + 1) - self.prompt_len;
                let logits = multi_node_target_logits(gen_step, self.vocab_len);
                masked_topk_row_from_words(
                    &logits,
                    &words[row * stride..(row + 1) * stride],
                    &mut vvals[row * LM_VERIFY_TOPK..],
                    &mut vids[row * LM_VERIFY_TOPK..],
                );
            }
            Ok(())
        }

        fn commit_or_rollback(
            &mut self,
            commit: &VerifyCommit<'_>,
        ) -> Result<CommitAccounting, EngineError> {
            self.kv_len = commit.pos_before + commit.emitted_tokens.len();
            Ok(CommitAccounting::VerifyAll)
        }

        fn decode_target_only_masked_topk64(
            &mut self,
            _cur_tok: i32,
            pos: usize,
            prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
            out_vals: &mut [f32],
            out_ids: &mut [i32],
        ) -> Result<bool, EngineError> {
            let mut words = Vec::new();
            let stride = prepare_mask(&mut words).expect("mask stride");
            let gen_step = (pos + 1) - self.prompt_len;
            let logits = multi_node_target_logits(gen_step, self.vocab_len);
            masked_topk_row_from_words(&logits, &words[..stride], out_vals, out_ids);
            self.kv_len = pos + 1;
            Ok(true)
        }

        fn decode_target_only_step(
            &mut self,
            _: i32,
            _: usize,
            _: Option<&mut TokenSampler>,
            _: &[i32],
        ) -> Result<i32, EngineError> {
            unreachable!("masked target-only handles constrained steps")
        }
    }

    fn run_token_by_token_reference(
        factory: &StructuredOutputFactory,
        schema: &serde_json::Value,
        vocab_len: usize,
        eos_id: i32,
        max_gen: usize,
    ) -> Vec<i32> {
        let mut mask = factory.json_schema_mask(schema).expect("ref mask");
        let mut out = Vec::new();
        for step in 0..max_gen {
            let mut logits = multi_node_target_logits(step, vocab_len);
            mask.mask_logits(&mut logits);
            let tok = crate::causal_target::argmax_tie_smallest(&logits);
            out.push(tok);
            assert!(mask.advance_token(tok as u32));
            if tok == eos_id {
                break;
            }
        }
        out
    }

    fn run_multi_node_spec(
        factory: &StructuredOutputFactory,
        schema: &serde_json::Value,
        vocab_len: usize,
        eos_id: i32,
        max_gen: usize,
    ) -> (Vec<i32>, usize, usize) {
        let prompt = [0i32, 6, 10];
        let mut mask = factory.json_schema_mask(schema).expect("spec mask");
        let mut first_logits = multi_node_target_logits(0, vocab_len);
        mask.mask_logits(&mut first_logits);
        let first_tok = crate::causal_target::argmax_tie_smallest(&first_logits);
        assert!(mask.advance_token(first_tok as u32));

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
        let mut generated = Vec::new();
        let mut recent = Vec::new();
        let mut stats = SpeculativeStats::default();
        idx.begin(&prompt, &mut generated, first_tok);

        let mut session = MultiNodeSpecSession {
            vocab_len,
            prompt_len: prompt.len(),
            max_ctx: 256,
            kv_len: prompt.len(),
            rejected_lookup_count: 0,
            accepted_lookup_count: 0,
            round_idx: 0,
        };
        let (outcome, _, _) = run_spec_loop_constrained(
            &mut session,
            &mut idx,
            SpecLoopState {
                cur_tok: first_tok,
                cur_pos: prompt.len(),
                max_gen,
                stops: StopTokens::from(eos_id),
                sampler: None,
                recent: &mut recent,
                generated: &mut generated,
                stats: &mut stats,
            },
            None,
            Some(&mut mask),
            eos_id,
            |_| true,
            || false,
        )
        .expect("spec loop");
        assert_eq!(outcome, SpecLoopOutcome::Finished);
        (
            generated,
            session.rejected_lookup_count,
            session.accepted_lookup_count,
        )
    }

    #[test]
    fn multi_node_json_schema_prompt_lookup_rejection_and_jump_forward_matches_reference() {
        let (vocab, schema, eos_id) = build_multi_node_vocab_and_schema();
        let vocab_arc = Arc::new(vocab.clone());
        let enc: CanonicalByteEncoder = Arc::new(move |text| greedy_encode_vocab(&vocab_arc, text));
        let factory =
            StructuredOutputFactory::new_with_encoder(&vocab, Some(eos_id as u32), Some(enc))
                .expect("canonical factory");

        let reference = run_token_by_token_reference(&factory, &schema, vocab.len(), eos_id, 160);
        let (spec_tokens, rejected_lookups, accepted_lookups) =
            run_multi_node_spec(&factory, &schema, vocab.len(), eos_id, 160);

        assert_eq!(spec_tokens, reference);
        assert!(rejected_lookups >= 1);
        assert!(accepted_lookups >= 1);
        let bytes: Vec<u8> = spec_tokens
            .iter()
            .copied()
            .filter(|&id| id != eos_id)
            .flat_map(|id| vocab[id as usize].iter().copied())
            .collect();
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(parsed["nodes"].as_array().expect("nodes").len(), 3);
        assert_eq!(parsed["nodes"][1]["id"], "node-02");
        assert_eq!(parsed["nodes"][1]["port"], 8082);
        assert_eq!(parsed["nodes"][2]["id"], "node-03");
        assert_eq!(parsed["nodes"][2]["port"], 8083);
    }
}
