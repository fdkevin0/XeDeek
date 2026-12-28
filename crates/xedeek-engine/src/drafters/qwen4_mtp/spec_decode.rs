//! Lossless speculative decoder (`SpeculativeDecoder`) pairing DHC-4 [`CompiledEngine`]
//! with native Qwen4 MTP (`NEXTN`, `k=0..=3`, `M=1..=4` verify) over a shared `VerifyWorkspace`
//! and lossless `TokenSampler` verification.

use std::path::Path;
use std::time::Instant;

use xedeek_hf::dir_has_embedded_mtp;
use xedeek_runtime::api::{PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

use super::runner::{
    MtpDraftOutput, MtpReadoutMode, MtpTargetHcSrc, Qwen4MtpRunner, MTP_MAX_DRAFT_K,
};
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::models::compiled::ops::dhc_exec::SingleTokenDecodeOpts;
use crate::models::compiled::ops::mtp_verify::{
    commit_verify, verify_batch_argmax, verify_batch_topk64, VerifyWorkspace, GPU_VERIFY_TOPK,
};
use crate::models::compiled::prefix_host::CompiledPrefixHost as Host;
use crate::models::compiled::{CompiledEngine, CompiledKvStore};
use crate::prefix_cache::{CacheLookupOutcome, PrefixCacheManager};
use crate::spec_driver::{
    copy_recent_window, decode_target_only, initial_recent, ms_since, new_sampler_from_params,
    run_spec_loop_auto, sample_mtp_topk_draft, sample_or_argmax, CommitAccounting, CoupledSampler,
    CoupledSamplingMode, DraftRoundCtx, DraftStepDecision, DraftedBurst, MtpAdaptiveKController,
    MtpDraftSession, RoundReport, SpecContinuation, SpecIndexes, SpecLoopOutcome, SpecLoopState,
    SpecSession, VerifyCommit,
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

/// Bundled per-request parameters for prefix-cached speculative generation.
pub(crate) struct SpecCacheRunReq<'a> {
    pub(crate) prompt_ids: &'a [i32],
    pub(crate) cache_plan: &'a PromptCachePlan,
    pub(crate) max_new_tokens: usize,
    pub(crate) stops: StopTokens<'a>,
    pub(crate) sampling: &'a SamplingParams,
}

/// Prefills `prompt_ids` while feeding shifted `(tok[i+1], target_hc_hidden[i])` pairs into
/// [`Qwen4MtpRunner`]'s 1-layer QSA KV cache and saving `target_hc_hidden[last]` for the first draft.
fn prefill_prompt_with_mtp(
    model: &mut CompiledEngine,
    mtp: &mut Qwen4MtpRunner,
    prompt_ids: &[i32],
    pos_start: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let end = pos_start + prompt_ids.len();
    let start = end - crate::spec_driver::prefill_tail_len(prompt_ids.len());
    mtp.reset_context(start);
    // The draft context is bounded, but the target must keep its ordinary chunking and arithmetic.
    model.prefill_dhc_with_hc(
        prompt_ids,
        pos_start,
        true,
        want_logits,
        |model, pos, tokens| {
            let skip = start.saturating_sub(pos);
            if skip >= tokens.len() {
                return Ok(());
            }
            mtp.feed_pending_hc(model, tokens[skip])?;
            let row_bytes = 8 * model.cfg.hidden_size as usize;
            let hc = model.ws.d_xhc.offset_bytes(skip * row_bytes);
            mtp.prefill_context(model, &tokens[skip + 1..], hc)?;
            mtp.save_last_target_hc(model, tokens.len() - 1)?;
            Ok(())
        },
    )
}

/// Lossless speculative decoder pairing Target [`CompiledEngine`] with native `Qwen4MtpRunner`.
pub struct SpeculativeDecoder {
    pub(crate) mtp: Box<Qwen4MtpRunner>,
    pub(crate) mtp_ctrl: Box<MtpAdaptiveKController>,
    pub(crate) vws: VerifyWorkspace,
}

impl SpeculativeDecoder {
    /// Loads embedded Qwen4 MTP weights from `draft_dir` into `model`'s `L0Context`.
    pub fn new(
        model: &mut CompiledEngine,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let path = draft_dir.as_ref();
        if !dir_has_embedded_mtp(path) {
            return Err(EngineError::InvalidInput(format!(
                "Qwen4 speculative decoding requires embedded Qwen4 MTP weights: {}",
                path.display()
            )));
        }
        let mtp = Qwen4MtpRunner::load_for_model(model, path, model.max_ctx)?;
        // Map generic default `draft_k == 5` to `k = 1` (fixed) or `MTP_MAX_DRAFT_K` (adaptive).
        let dk = match cfg.draft_k {
            1..=MTP_MAX_DRAFT_K => cfg.draft_k,
            k if k == SpecDecodeConfig::default().draft_k => {
                if cfg.adaptive_k == AdaptiveKMode::Off {
                    1
                } else {
                    MTP_MAX_DRAFT_K
                }
            }
            k => {
                return Err(EngineError::InvalidInput(format!(
                    "Qwen4 MTP requires 1<=draft_k<={MTP_MAX_DRAFT_K} (got {k})"
                )))
            }
        };
        Ok(Self {
            mtp: Box::new(mtp),
            mtp_ctrl: Box::new(MtpAdaptiveKController::new(cfg.adaptive_k, dk)),
            vws: VerifyWorkspace::new(),
        })
    }

    /// Total GPU VRAM bytes allocated by the active MTP drafter.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.mtp.vram_bytes()
    }

    /// Resets the MTP drafter's KV context for a fresh or resumed sequence.
    pub fn reset_draft_context(&mut self, kv_base_pos: usize) {
        self.mtp.reset_context(kv_base_pos);
    }

    /// Resets per-request adaptive-k controller state.
    pub(crate) fn reset_round_state(&mut self) {
        self.mtp_ctrl.reset_for_request();
    }

    /// Return both the emitted token and the target argmax retained for prefix checkpoints.
    pub(crate) fn prefill_prompt(
        &mut self,
        model: &mut CompiledEngine,
        prompt: &[i32],
        pos: usize,
        mut sampler: Option<&mut TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<(i32, i32), EngineError> {
        let (argmax, logits) =
            prefill_prompt_with_mtp(model, &mut self.mtp, prompt, pos, sampler.is_some())?;
        let token = sample_or_argmax(sampler.as_deref_mut(), argmax, logits, recent);
        if sampler.is_some() {
            recent.push(token);
        }
        Ok((token, argmax))
    }

    /// Generates up to `max_new_tokens` tokens using lossless speculative decoding.
    pub fn generate<'a>(
        &mut self,
        model: &mut CompiledEngine,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        stops: impl Into<StopTokens<'a>>,
        sampling: &SamplingParams,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError> {
        self.generate_stream(model, prompt_ids, max_new_tokens, stops, sampling, |_| true)
    }

    /// Generates up to `max_new_tokens` tokens, invoking `on_batch` per emitted token batch (`false` cancels).
    pub fn generate_stream<'a, F>(
        &mut self,
        model: &mut CompiledEngine,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        stops: impl Into<StopTokens<'a>>,
        sampling: &SamplingParams,
        mut on_batch: F,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError>
    where
        F: FnMut(&[i32]) -> bool,
    {
        let (stops, mut stats) = (stops.into(), SpeculativeStats::default());
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok((Vec::new(), stats));
        }
        model.reset_internal_states()?;
        self.reset_draft_context(0);
        self.reset_round_state();

        let mut smp = new_sampler_from_params(sampling);
        let mut recent = initial_recent(prompt_ids, sampling, max_new_tokens);
        let tp0 = Instant::now();
        let cur = if max_new_tokens == 1 {
            let (argmax, l_opt) = model.prefill_dhc_with_hc(
                prompt_ids,
                0,
                true,
                !sampling.is_pure_greedy(),
                |_, _, _| Ok(()),
            )?;
            sample_or_argmax(smp.as_mut(), argmax, l_opt, &recent)
        } else {
            self.prefill_prompt(model, prompt_ids, 0, smp.as_mut(), &mut recent)?
                .0
        };
        stats.prefill_ms = ms_since(tp0);
        let ok = on_batch(&[cur]);
        if !ok || max_new_tokens == 1 || stops.contains(cur) {
            (stats.cancelled, stats.total_emitted) = (!ok, 1);
            return Ok((vec![cur], stats));
        }
        let mut gen = Vec::with_capacity(max_new_tokens);
        gen.push(cur);
        let _ = self.run_decode_loop_interruptible(
            model,
            cur,
            prompt_ids.len(),
            max_new_tokens,
            stops,
            sampling,
            smp.as_mut(),
            &mut gen,
            &mut recent,
            false,
            &mut on_batch,
            &mut stats,
            &mut || false,
        )?;
        Ok((gen, stats))
    }

    /// Runs the speculative verify/draft loop, checking `should_yield()` after each committed round.
    #[expect(
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        reason = "preserves cross-module interruptible speculative decode signature"
    )]
    pub(crate) fn run_decode_loop_interruptible<F, Y>(
        &mut self,
        model: &mut CompiledEngine,
        cur_tok: i32,
        start_pos: usize,
        max_new_tokens: usize,
        stops: StopTokens<'_>,
        sampling: &SamplingParams,
        sampler: Option<&mut TokenSampler>,
        generated: &mut Vec<i32>,
        recent: &mut Vec<i32>,
        track_metrics: bool,
        on_batch: &mut F,
        stats: &mut SpeculativeStats,
        should_yield: &mut Y,
    ) -> Result<Option<(i32, usize)>, EngineError>
    where
        F: FnMut(&[i32]) -> bool,
        Y: FnMut() -> bool,
    {
        self.vws.ensure_allocated(model)?;
        let dynamic = self.mtp_ctrl.is_enabled();
        let readout = match (sampler.is_none(), dynamic) {
            (false, _) => MtpReadoutMode::TopK64,
            (true, true) => MtpReadoutMode::GreedyWithProb,
            (true, false) => MtpReadoutMode::GreedyArgmax,
        };
        let t_dec0 = Instant::now();
        let mut session = FlashNextSpecSession {
            mtp: &mut self.mtp,
            mtp_ctrl: &mut self.mtp_ctrl,
            vws: &mut self.vws,
            model,
            penalty_window: sampling.penalty_window,
            track_metrics,
            dynamic,
            readout,
            round: MtpRoundState::default(),
            pend_toks: [0i32; 8],
            pend_len: 0,
            draft_rec: Vec::new(),
        };
        let mut coupled = sampler
            .is_some()
            .then(|| CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, recent));
        let loop_state = SpecLoopState {
            cur_tok,
            cur_pos: start_pos,
            max_gen: max_new_tokens,
            stops,
            sampler: None,
            recent,
            generated,
            stats,
        };
        let (out, next_tok, next_pos) = run_spec_loop_auto(
            &mut session,
            &mut SpecIndexes::disabled(),
            loop_state,
            coupled.as_mut(),
            on_batch,
            should_yield,
        )?;
        let yielded = (out == SpecLoopOutcome::Yielded).then_some((next_tok, next_pos));
        if let Some(mx) = model.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        stats.decode_ms += ms_since(t_dec0);
        Ok(yielded)
    }
}

fn prefill_checkpoints(
    model: &mut CompiledEngine,
    cache: &mut PrefixCacheManager,
    prompt_ids: &[i32],
    restored_len: usize,
    prior_lcp: usize,
    cache_plan: &PromptCachePlan,
    allow_nvme: bool,
) -> Result<usize, EngineError> {
    let mut off = restored_len;
    if !model.slot_multimodal.first().is_some_and(Option::is_some) {
        for cp in model.prefill_plan.checkpoints(
            prompt_ids.len(),
            restored_len,
            prior_lcp,
            cache_plan,
            allow_nvme,
        ) {
            model.prefill_dhc_with_hc(&prompt_ids[off..cp], off, false, false, |_, _, _| Ok(()))?;
            if cache_plan.sys_prefix_len > 0 && cp == cache_plan.sys_prefix_len {
                cache.pin_root_prefix(&prompt_ids[..cp], &[]);
            }
            cache.save_checkpoint(Host(model), &prompt_ids[..cp], &[], None, allow_nvme)?;
            off = cp;
        }
    }
    Ok(off)
}

fn finish_outcome(
    cache: &mut PrefixCacheManager,
    is_multimodal: bool,
    prompt_ids: &[i32],
    out: SpecRunOutput,
    next_argmax: Option<i32>,
) -> SpecRunOutcome {
    if !is_multimodal {
        cache.record_l1_resident(prompt_ids, &[], &out.generated, next_argmax);
        cache.record_recent_prompt(prompt_ids, &[]);
    }
    SpecRunOutcome::Finished(out)
}

/// Executes prefix-cached MTP speculative generation for `req.prompt_ids`.
#[cfg(test)]
pub(crate) fn run_speculative_with_cache<F>(
    model: &mut CompiledEngine,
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

/// Executes prefix-cached speculative generation on Slot `0`, yielding cleanly after
/// the current committed verify round whenever `should_yield()` returns `true`.
#[expect(
    clippy::too_many_lines,
    reason = "single linear prefix-cached speculative decode pipeline without single-use shuttle structs"
)]
pub(crate) fn run_speculative_with_cache_interruptible<F, Y>(
    model: &mut CompiledEngine,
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
    let is_multimodal = model.slot_multimodal.first().is_some_and(Option::is_some);
    let pure_greedy = req.sampling.is_pure_greedy();
    let allow_nvme = !is_multimodal && cache.effective_allow_nvme(req.cache_plan);
    let prior_lcp = if is_multimodal {
        0
    } else {
        cache.best_recent_lcp(req.prompt_ids, &[])
    };
    let outcome = if is_multimodal {
        spec.reset_draft_context(0);
        CacheLookupOutcome::default()
    } else {
        // An exact greedy hit has no pending HC. The first target-only step supplies it.
        let o = cache.lookup_and_restore(Host(model), req.prompt_ids, &[], !pure_greedy)?;
        spec.reset_draft_context(o.cached_tokens);
        o
    };
    spec.reset_round_state();

    let mut stats = SpeculativeStats::default();
    let mut sampler = new_sampler_from_params(req.sampling);
    let mut recent_tokens = initial_recent(req.prompt_ids, req.sampling, req.max_new_tokens);
    let restored_len = outcome.cached_tokens;

    if req.max_new_tokens == 1 {
        let tp0 = Instant::now();
        let (tok, next_argmax) = if let Some(tok) = outcome.exact_next_token {
            stats.prefill_ms = outcome.restore_ms;
            (tok, tok)
        } else {
            let off = prefill_checkpoints(
                model,
                cache,
                req.prompt_ids,
                restored_len,
                prior_lcp,
                req.cache_plan,
                allow_nvme,
            )?;
            let (argmax_tok, logits_opt) = model.prefill_dhc_with_hc(
                &req.prompt_ids[off..],
                off,
                true,
                !pure_greedy,
                |_, _, _| Ok(()),
            )?;
            stats.prefill_ms = ms_since(tp0);
            let tok = sample_or_argmax(sampler.as_mut(), argmax_tok, logits_opt, &recent_tokens);
            if !is_multimodal {
                let _ = cache.save_checkpoint(
                    Host(model),
                    req.prompt_ids,
                    &[],
                    Some(argmax_tok),
                    allow_nvme,
                );
            }
            (tok, argmax_tok)
        };
        stats.cancelled = !on_batch(&[tok]);
        stats.total_emitted = 1;
        let out = SpecRunOutput {
            generated: vec![tok],
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        };
        return Ok(finish_outcome(
            cache,
            is_multimodal,
            req.prompt_ids,
            out,
            Some(next_argmax),
        ));
    }

    let (cur_tok, tail_argmax, prefill_ms) = if restored_len == req.prompt_ids.len() {
        let tok = outcome
            .exact_next_token
            .ok_or_else(|| EngineError::Runtime("exact prefix hit missing next_token".into()))?;
        (tok, None, outcome.restore_ms)
    } else {
        let tp0 = Instant::now();
        let off = prefill_checkpoints(
            model,
            cache,
            req.prompt_ids,
            restored_len,
            prior_lcp,
            req.cache_plan,
            allow_nvme,
        )?;
        let (tok, argmax_tok) = spec.prefill_prompt(
            model,
            &req.prompt_ids[off..],
            off,
            sampler.as_mut(),
            &mut recent_tokens,
        )?;
        (tok, Some(argmax_tok), ms_since(tp0))
    };
    stats.prefill_ms = prefill_ms;
    if let Some(sb) = model.step_bytes.as_ref() {
        model.step_tracker.record(StepEvent::PrefillUntracked(
            sb,
            restored_len,
            req.prompt_ids.len().saturating_sub(restored_len),
        ));
    }

    let mut generated = Vec::with_capacity(req.max_new_tokens);
    generated.push(cur_tok);
    let batch_ok = on_batch(&[cur_tok]);
    model.step_tracker.record(StepEvent::FirstToken);
    if !batch_ok || req.stops.contains(cur_tok) {
        if !is_multimodal {
            if let Some(argmax_tok) = tail_argmax {
                let _ = cache.save_checkpoint(
                    Host(model),
                    req.prompt_ids,
                    &[],
                    Some(argmax_tok),
                    allow_nvme,
                );
            }
        }
        stats.cancelled = !batch_ok;
        stats.total_emitted = 1;
        let out = SpecRunOutput {
            generated,
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored_len,
            restore_ms: outcome.restore_ms,
        };
        return Ok(finish_outcome(
            cache,
            is_multimodal,
            req.prompt_ids,
            out,
            Some(tail_argmax.unwrap_or(cur_tok)),
        ));
    }

    // Stage only the BCS D2H transfer before decode mutates GPU state; assemble Vec<u8> + L2 NVMe write after decode finishes.
    let staged_tail = (!is_multimodal)
        .then_some(tail_argmax)
        .flatten()
        .and_then(|argmax_tok| {
            cache
                .stage_prompt_checkpoint(
                    Host(model),
                    req.prompt_ids,
                    &[],
                    Some(argmax_tok),
                    allow_nvme,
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
    if let Some((cur_tok, cur_pos)) = yielded {
        return Ok(SpecRunOutcome::Yielded(Box::new(SpecContinuation {
            cur_tok,
            cur_pos,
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
    let out = SpecRunOutput {
        generated,
        stats,
        cache_tier: outcome.cache_tier,
        cached_tokens: restored_len,
        restore_ms: outcome.restore_ms,
    };
    Ok(finish_outcome(
        cache,
        is_multimodal,
        req.prompt_ids,
        out,
        next_argmax,
    ))
}

#[derive(Default)]
struct MtpRoundState {
    ctrl_bypass: bool,
    is_probe: bool,
    round_probs: [f32; MTP_MAX_DRAFT_K],
    d1_ms: f64,
    d_self_ms: f64,
    d_self_steps: usize,
}

struct FlashNextSpecSession<'a> {
    mtp: &'a mut Qwen4MtpRunner,
    mtp_ctrl: &'a mut MtpAdaptiveKController,
    vws: &'a mut VerifyWorkspace,
    model: &'a mut CompiledEngine,
    penalty_window: usize,
    track_metrics: bool,
    dynamic: bool,
    readout: MtpReadoutMode,
    round: MtpRoundState,
    pend_toks: [i32; 8],
    pend_len: usize,
    draft_rec: Vec<i32>,
}

impl FlashNextSpecSession<'_> {
    fn sample_draft(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        step: usize,
        out: MtpDraftOutput,
    ) -> Result<(i32, f32), EngineError> {
        match out {
            MtpDraftOutput::Greedy { tok, prob } => Ok((tok, prob)),
            MtpDraftOutput::TopK64(topk) => {
                let (vals, ids) = *topk;
                sample_mtp_topk_draft(
                    ctx,
                    step,
                    (&vals, &ids),
                    &mut self.draft_rec,
                    self.penalty_window,
                )
            }
        }
    }

    fn finish_target_only_bypass(&mut self, pos: usize, next: i32) -> Result<(), EngineError> {
        // A target-only step discards the pending rows even when the draft KV filled.
        self.mtp.reset_kv_for_bypass(pos);
        self.mtp.save_last_target_hc(self.model, 0)?;
        self.pend_len = 0;
        self.mtp.observe_target_tokens(&[next]);
        Ok(())
    }
}

impl SpecSession for FlashNextSpecSession<'_> {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.model.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.round = MtpRoundState::default();
        let (s0, ctx_k) = (
            self.pend_len.max(1),
            self.model.max_ctx.saturating_sub(ctx.cur_pos + 1),
        );
        let avail_k = match (
            self.mtp.remaining_ctx().checked_sub(s0),
            ctx.rem_gen.checked_sub(1),
            ctx_k,
        ) {
            (Some(rem), Some(g), c) if g >= 1 && c >= 1 => {
                MTP_MAX_DRAFT_K.min(g).min(c).min(rem + 1)
            }
            _ => 0,
        };
        if avail_k == 0 || (self.pend_len == 0 && !self.mtp.has_pending_hc()) {
            return Ok(None);
        }
        let (budget_k, is_probe) = self.mtp_ctrl.plan_max_k(avail_k);
        self.round.is_probe = is_probe;
        if budget_k == 0 {
            self.round.ctrl_bypass = true;
            return Ok(None);
        }
        let td0 = Instant::now();
        if ctx.coupled.is_none() && ctx.sampler.is_some() {
            copy_recent_window(&mut self.draft_rec, ctx.recent, self.penalty_window);
        }
        let (src0, toks0) = if self.pend_len > 0 {
            (
                MtpTargetHcSrc::ModelWs(self.model.ws.d_xhc),
                &self.pend_toks[..self.pend_len],
            )
        } else {
            (MtpTargetHcSrc::Pending, std::slice::from_ref(&ctx.cur_tok))
        };
        let mut first = Some(self.mtp.draft(self.model, toks0, src0, self.readout)?);
        self.round.d1_ms = ms_since(td0);
        self.pend_len = 0;
        let committed_kv = self.mtp.kv_len();
        ctx.batch[0] = ctx.cur_tok;
        let (mut ak, mut session) = (0usize, MtpDraftSession::new());
        for step in 0..budget_k {
            let out = if let Some(o0) = first.take() {
                o0
            } else {
                let prev = ctx.batch[step];
                if !self.mtp.is_valid_draft_token(prev) || ctx.stops.contains(prev) {
                    break;
                }
                let ts0 = Instant::now();
                let o =
                    self.mtp
                        .draft(self.model, &[prev], MtpTargetHcSrc::SelfRow, self.readout)?;
                self.round.d_self_ms += ms_since(ts0);
                self.round.d_self_steps += 1;
                o
            };
            let (tok, prob) = self.sample_draft(ctx, step, out)?;
            let decision = if self.dynamic {
                self.mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if decision == DraftStepDecision::StopDrop {
                break;
            }
            (ctx.batch[step + 1], self.round.round_probs[step], ak) = (tok, prob, step + 1);
            if decision == DraftStepDecision::StopKeep {
                break;
            }
        }
        self.mtp.truncate_kv(committed_kv);
        if self.track_metrics {
            self.model.step_tracker.record(StepEvent::DraftPass);
        }
        Ok(Some(DraftedBurst {
            k: ak,
            planned_k: 0,
            used_lookup: false,
        }))
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        if greedy {
            let mut am = [0i32; 8];
            verify_batch_argmax(self.model, self.vws, batch, pos, &mut am[..batch.len()])?;
            for (i, &id) in am[..batch.len()].iter().enumerate() {
                vids[i * GPU_VERIFY_TOPK] = id;
            }
            Ok(())
        } else {
            verify_batch_topk64(self.model, self.vws, batch, pos, vvals, vids)
        }
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens.len();
        let mut commit_ms = 0.0;
        if emitted > 0 {
            let tc0 = Instant::now();
            commit_verify(self.model, self.vws, emitted)?;
            let el = tc0.elapsed();
            if self.track_metrics {
                self.model.step_tracker.record(StepEvent::Commit(el));
            }
            commit_ms = el.as_secs_f64() * 1000.0;
            self.pend_len = emitted.min(self.pend_toks.len());
            self.pend_toks[..self.pend_len]
                .copy_from_slice(&commit.emitted_tokens[..self.pend_len]);
        }
        self.mtp.observe_target_tokens(commit.emitted_tokens);
        Ok(CommitAccounting::Split {
            draft_ms: 0.0,
            verify_ms: commit_ms,
        })
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        // Drain any in-flight VerifyCopy EPLB promotion before M=1 decode touches slot tables or staging.
        if let Some(mx) = self.model.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        let next = decode_target_only(sampler, recent, |want_logits| {
            self.model.forward_dhc_single_token_slot(
                0,
                cur_tok,
                pos,
                SingleTokenDecodeOpts::decode(want_logits),
            )
        })?;
        self.finish_target_only_bypass(pos, next)?;
        Ok(next)
    }

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        if let Some(mx) = self.model.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        let (argmax, logits) = self.model.forward_dhc_single_token_slot(
            0,
            cur_tok,
            pos,
            SingleTokenDecodeOpts::decode(true),
        )?;
        let next = logits.map_or(argmax, |mut l| coupled.sample_full_logits(pos, &mut l));
        self.finish_target_only_bypass(pos, next)?;
        Ok(next)
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.mtp_ctrl.observe_spec_round(
            &self.round.round_probs[..report.k.min(MTP_MAX_DRAFT_K)],
            report.accepted,
            self.round.d1_ms,
            self.round.d_self_ms,
            self.round.d_self_steps,
            report.verify_ms,
            self.round.is_probe,
        );
        stats.k_choice_counts[report.k.min(stats.k_choice_counts.len() - 1)] += 1;
        stats.total_draft_proposed += report.k;
        stats.total_draft_accepted += report.accepted;
        if self.track_metrics {
            self.model
                .step_tracker
                .record(StepEvent::AcceptLen(report.accepted));
        }
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        self.mtp_ctrl
            .observe_bypass_round(step_ms, self.round.ctrl_bypass);
        stats.k_choice_counts[0] += 1;
        if self.track_metrics {
            self.model.step_tracker.record(StepEvent::AcceptLen(0));
        }
    }

    fn on_batch_emitted(&mut self, _emitted: usize) {
        if self.track_metrics {
            self.model.step_tracker.record(StepEvent::StepEmitted);
        }
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.mtp.reset_context(cur_pos);
        if let CompiledKvStore::Tiered(tkv) = &mut self.model.kv_store {
            if let Some(pool) = tkv.kv_pool.as_mut() {
                pool.pool.truncate_to_tokens(0, cur_pos);
            }
        }
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.model.set_all_working_sets_frozen(frozen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::compiled::CompiledLoadOptions;
    use crate::policy::{SpecGateState, SpecRuntimeGateConfig};
    use std::path::PathBuf;

    struct OfflineQwen4MtpHarness {
        vocab: usize,
        max_ctx: usize,
        draft_bias: f32,
        synth_verify_ms: f64,
        synth_draft_ms: f64,
        synth_base_ms: f64,
        ctrl: MtpAdaptiveKController,
        round: MtpRoundState,
        bypass_calls: usize,
    }

    impl OfflineQwen4MtpHarness {
        fn new(
            vocab: usize,
            draft_bias: f32,
            ctrl: MtpAdaptiveKController,
            timings: (f64, f64, f64),
        ) -> Self {
            Self {
                vocab,
                max_ctx: 256,
                draft_bias,
                synth_draft_ms: timings.0,
                synth_verify_ms: timings.1,
                synth_base_ms: timings.2,
                ctrl,
                round: MtpRoundState::default(),
                bypass_calls: 0,
            }
        }

        fn target_logits(&self, tok: i32, pos: usize) -> Vec<f32> {
            let mut logits = vec![-12.0f32; self.vocab];
            let a = ((tok.unsigned_abs() as usize * 13 + pos * 5 + 3) % (self.vocab - 4)) + 1;
            let b = ((a + 7) % (self.vocab - 4)) + 1;
            let c = ((a + 19) % (self.vocab - 4)) + 1;
            logits[a] = 3.1;
            logits[b] = 2.5;
            logits[c] = 1.9;
            logits
        }

        fn topk_row(
            &self,
            tok: i32,
            pos: usize,
            bias: f32,
        ) -> ([f32; GPU_VERIFY_TOPK], [i32; GPU_VERIFY_TOPK]) {
            let mut logits = self.target_logits(tok, pos);
            let mut pairs: Vec<(i32, f32)> = logits
                .drain(..)
                .enumerate()
                .map(|(i, v)| (i as i32, v))
                .collect();
            pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            if bias != 0.0 && !pairs.is_empty() {
                pairs[0].1 -= bias;
                pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            }
            let (mut vals, mut ids) = (
                [f32::NEG_INFINITY; GPU_VERIFY_TOPK],
                [0i32; GPU_VERIFY_TOPK],
            );
            for (i, &(id, v)) in pairs.iter().take(GPU_VERIFY_TOPK).enumerate() {
                vals[i] = v;
                ids[i] = id;
            }
            (vals, ids)
        }
    }

    impl SpecSession for OfflineQwen4MtpHarness {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        fn draft_round(
            &mut self,
            ctx: &mut DraftRoundCtx<'_, '_, '_>,
        ) -> Result<Option<DraftedBurst>, EngineError> {
            self.round = MtpRoundState::default();
            let avail_k = MTP_MAX_DRAFT_K
                .min(ctx.rem_gen.saturating_sub(1))
                .min(self.max_ctx.saturating_sub(ctx.cur_pos + 1));
            if avail_k == 0 {
                return Ok(None);
            }
            let (budget_k, is_probe) = self.ctrl.plan_max_k(avail_k);
            self.round.is_probe = is_probe;
            if budget_k == 0 {
                self.round.ctrl_bypass = true;
                return Ok(None);
            }
            ctx.batch[0] = ctx.cur_tok;
            let mut ak = 0usize;
            let mut session = MtpDraftSession::new();
            let mut draft_rec = Vec::new();
            for step in 0..budget_k {
                let prev = ctx.batch[step];
                let (vals, ids) = self.topk_row(prev, ctx.cur_pos + step, self.draft_bias);
                let (tok, prob) = if ctx.coupled.is_some() || ctx.sampler.is_some() {
                    sample_mtp_topk_draft(ctx, step, (&vals, &ids), &mut draft_rec, 0)?
                } else {
                    (ids[0], 0.92)
                };
                let decision = if self.ctrl.is_enabled() {
                    self.ctrl.evaluate_step(&mut session, prob, budget_k)
                } else {
                    DraftStepDecision::Continue
                };
                if decision == DraftStepDecision::StopDrop {
                    break;
                }
                ctx.batch[step + 1] = tok;
                self.round.round_probs[step] = prob;
                ak = step + 1;
                if decision == DraftStepDecision::StopKeep {
                    break;
                }
            }
            self.round.d1_ms = self.synth_draft_ms;
            self.round.d_self_ms = self.synth_draft_ms * ak.saturating_sub(1) as f64;
            self.round.d_self_steps = ak.saturating_sub(1);
            Ok(Some(DraftedBurst {
                k: ak,
                planned_k: budget_k,
                used_lookup: false,
            }))
        }

        fn verify_batch(
            &mut self,
            batch: &[i32],
            pos: usize,
            _greedy: bool,
            vvals: &mut [f32],
            vids: &mut [i32],
        ) -> Result<(), EngineError> {
            for (row, &tok) in batch.iter().enumerate() {
                let (vals, ids) = self.topk_row(tok, pos + row, 0.0);
                let off = row * GPU_VERIFY_TOPK;
                vvals[off..off + GPU_VERIFY_TOPK].copy_from_slice(&vals);
                vids[off..off + GPU_VERIFY_TOPK].copy_from_slice(&ids);
            }
            Ok(())
        }

        fn commit_or_rollback(
            &mut self,
            _commit: &VerifyCommit<'_>,
        ) -> Result<CommitAccounting, EngineError> {
            Ok(CommitAccounting::Split {
                draft_ms: 0.0,
                verify_ms: self.synth_verify_ms,
            })
        }

        fn decode_target_only_step(
            &mut self,
            cur_tok: i32,
            pos: usize,
            _sampler: Option<&mut TokenSampler>,
            _recent: &[i32],
        ) -> Result<i32, EngineError> {
            self.bypass_calls += 1;
            Ok(self.topk_row(cur_tok, pos, 0.0).1[0])
        }

        fn decode_target_only_coupled(
            &mut self,
            cur_tok: i32,
            pos: usize,
            coupled: &mut CoupledSampler,
        ) -> Result<i32, EngineError> {
            self.bypass_calls += 1;
            let mut logits = self.target_logits(cur_tok, pos);
            Ok(coupled.sample_full_logits(pos, &mut logits))
        }

        fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
            self.ctrl.observe_spec_round(
                &self.round.round_probs[..report.k.min(MTP_MAX_DRAFT_K)],
                report.accepted,
                self.round.d1_ms,
                self.round.d_self_ms,
                self.round.d_self_steps,
                self.synth_verify_ms,
                self.round.is_probe,
            );
            stats.k_choice_counts[report.k.min(stats.k_choice_counts.len() - 1)] += 1;
            stats.total_draft_proposed += report.k;
            stats.total_draft_accepted += report.accepted;
        }

        fn on_target_only_step(
            &mut self,
            _step_ms: f64,
            _emitted_tok: i32,
            _pos_after: usize,
            stats: &mut SpeculativeStats,
        ) {
            self.ctrl
                .observe_bypass_round(self.synth_base_ms, self.round.ctrl_bypass);
            stats.k_choice_counts[0] += 1;
        }
    }

    fn target_only_coupled_seq(
        vocab: usize,
        prompt: &[i32],
        first_tok: i32,
        max_gen: usize,
        sampling: &SamplingParams,
    ) -> Vec<i32> {
        let probe = OfflineQwen4MtpHarness::new(
            vocab,
            0.0,
            MtpAdaptiveKController::new(AdaptiveKMode::Off, 1),
            (1.0, 1.0, 1.0),
        );
        let mut recent = initial_recent(prompt, sampling, max_gen);
        recent.push(first_tok);
        let mut coupled =
            CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, &recent);
        let mut out = vec![first_tok];
        let (mut cur, mut pos) = (first_tok, prompt.len());
        while out.len() < max_gen {
            let mut logits = probe.target_logits(cur, pos);
            let next = coupled.sample_full_logits(pos, &mut logits);
            out.push(next);
            cur = next;
            pos += 1;
        }
        out
    }

    fn run_qwen4_harness_split(
        harness: &mut OfflineQwen4MtpHarness,
        prompt: &[i32],
        first_tok: i32,
        max_gen: usize,
        sampling: &SamplingParams,
        yield_after_rounds: usize,
    ) -> (Vec<i32>, SpeculativeStats) {
        let mut recent = initial_recent(prompt, sampling, max_gen);
        if !sampling.is_pure_greedy() {
            recent.push(first_tok);
        }
        let mut generated = vec![first_tok];
        let mut stats = SpeculativeStats::default();
        let (mut cur_tok, mut cur_pos) = (first_tok, prompt.len());
        let mut did_yield = false;
        loop {
            let rounds = std::cell::Cell::new(0usize);
            let mut coupled = (!sampling.is_pure_greedy()).then(|| {
                CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, &recent)
            });
            let st = SpecLoopState {
                cur_tok,
                cur_pos,
                max_gen,
                stops: StopTokens::new(-1, &[]),
                sampler: None,
                recent: &mut recent,
                generated: &mut generated,
                stats: &mut stats,
            };
            let (out, next_tok, next_pos) = run_spec_loop_auto(
                harness,
                &mut SpecIndexes::disabled(),
                st,
                coupled.as_mut(),
                |_| {
                    rounds.set(rounds.get() + 1);
                    true
                },
                || yield_after_rounds > 0 && !did_yield && rounds.get() >= yield_after_rounds,
            )
            .unwrap();
            (cur_tok, cur_pos) = (next_tok, next_pos);
            if out == SpecLoopOutcome::Yielded {
                did_yield = true;
            } else {
                break;
            }
        }
        (generated, stats)
    }

    #[test]
    fn qwen4_mtp_coupled_sampling_parity_across_yield_resume_and_gate_circuit_break() {
        let (vocab, prompt, first_tok, max_gen) = (128, [4, 9, 15, 22, 31], 17, 26);
        let sampling = SamplingParams {
            temperature: 1.15,
            top_p: 0.92,
            top_k: 32,
            repetition_penalty: 1.18,
            penalty_window: 24,
            seed: 0x4E57_2026,
            ..SamplingParams::greedy()
        };
        let baseline = target_only_coupled_seq(vocab, &prompt, first_tok, max_gen, &sampling);

        // 1. Coupled MTP with non-zero draft divergence + mid-request yield/resume matches baseline bit-exact.
        let mut h_yield = OfflineQwen4MtpHarness::new(
            vocab,
            0.35,
            MtpAdaptiveKController::new(AdaptiveKMode::Off, 3),
            (0.85, 9.35, 7.65),
        );
        let (gen_yield, stats_yield) =
            run_qwen4_harness_split(&mut h_yield, &prompt, first_tok, max_gen, &sampling, 2);
        assert_eq!(gen_yield, baseline);
        assert!(stats_yield.total_draft_accepted > 0);

        // 2. Negative-ROI / zero-acceptance draft triggers SpecRuntimeGate circuit-break to M=1
        //    target-only coupled decode (`sample_full_logits`) while preserving 100% trajectory parity!
        let gate_ctrl = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3).with_gate_config(
            SpecRuntimeGateConfig {
                max_k: 3,
                min_k: 1,
                baseline_itl_ms: Some(7.65),
                min_warmup_rounds: 2,
                consec_zero_trip: 3,
                cooldown_steps: 4,
                max_reprobe_failures: 1,
                ..SpecRuntimeGateConfig::default()
            },
        );
        let mut h_trip = OfflineQwen4MtpHarness::new(vocab, 8.0, gate_ctrl, (1.5, 16.0, 7.65));
        let (gen_trip, stats_trip) =
            run_qwen4_harness_split(&mut h_trip, &prompt, first_tok, max_gen, &sampling, 0);
        assert_eq!(gen_trip, baseline);
        assert!(h_trip.bypass_calls >= 4);
        assert!(stats_trip.k_choice_counts[0] >= 4);
        assert!(matches!(
            h_trip.ctrl.gate_state(),
            SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled
        ));

        // 3. Greedy fast path (temperature == 0) remains bit-exact and skips CoupledSampler.
        let greedy = SamplingParams::greedy();
        let mut h_greedy_off = OfflineQwen4MtpHarness::new(
            vocab,
            0.0,
            MtpAdaptiveKController::new(AdaptiveKMode::Off, 3),
            (0.85, 9.35, 7.65),
        );
        let mut h_greedy_div = OfflineQwen4MtpHarness::new(
            vocab,
            6.0,
            MtpAdaptiveKController::new(AdaptiveKMode::Off, 2),
            (0.85, 9.35, 7.65),
        );
        let (g_a, s_a) =
            run_qwen4_harness_split(&mut h_greedy_off, &prompt, first_tok, 16, &greedy, 0);
        let (g_b, _) =
            run_qwen4_harness_split(&mut h_greedy_div, &prompt, first_tok, 16, &greedy, 0);
        assert_eq!(g_a, g_b);
        assert_eq!(s_a.total_draft_accepted, s_a.total_draft_proposed);
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn mtp_resumes_after_local_kv_exhaustion() -> Result<(), EngineError> {
        let root = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
        let path = root.join("qwen4-35b-a3b");
        let opts = CompiledLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..CompiledLoadOptions::default()
        };
        let mut model = CompiledEngine::load(&path, &opts)?;
        let prompt = [100; crate::kv::KV_PAGE_TOKENS];
        // Leave one free draft row after shifted prefill, keeping the target context large.
        let mtp = Qwen4MtpRunner::load_for_model(&mut model, &path, prompt.len())?;
        assert_eq!(mtp.remaining_ctx(), prompt.len());
        let mode = AdaptiveKMode::Off;
        let mut decoder = SpeculativeDecoder {
            mtp: Box::new(mtp),
            mtp_ctrl: Box::new(MtpAdaptiveKController::new(mode, 1)),
            vws: VerifyWorkspace::new(),
        };
        let (ids, stats) =
            decoder.generate(&mut model, &prompt, 16, -1, &SamplingParams::greedy())?;
        assert_eq!(ids.len(), 16);
        assert!(stats.k_choice_counts[0] > 0);
        assert!(
            stats.k_choice_counts[1] > 1,
            "K counts {:?}",
            stats.k_choice_counts
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model with embedded MTP"]
    fn mtp_streams_the_full_vocab_first_draw_but_caches_the_target_argmax(
    ) -> Result<(), EngineError> {
        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
            .join("qwen4-35b-a3b");
        let opts = CompiledLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..CompiledLoadOptions::default()
        };
        let mut model = CompiledEngine::load(&dir, &opts)?;
        let mut spec = SpeculativeDecoder::new(&mut model, &dir, SpecDecodeConfig::default())?;
        let mut cache = model.prefix_cache.take().expect("prefix_cache");
        let prompt = [
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
        ];
        let sampling = SamplingParams {
            temperature: 3.0,
            seed: 42,
            ..SamplingParams::greedy()
        };

        let (argmax, logits) =
            model.prefill_dhc_with_hc(&prompt, 0, true, true, |_, _, _| Ok(()))?;
        let (first, _) = spec.generate(&mut model, &prompt, 1, -1, &sampling)?;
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
        let hit = cache.lookup_and_restore(Host(&mut model), &prompt, &[], false)?;
        assert_eq!(hit.cached_tokens, prompt.len());
        assert_eq!(hit.exact_next_token, Some(argmax));
        Ok(())
    }
}
