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
use crate::causal_target::CausalTarget;
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::lm_head::BatchLmOut;
use crate::models::compiled::ops::dhc_exec::SingleTokenDecodeOpts;
use crate::models::compiled::ops::mtp_verify::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::models::compiled::CompiledEngine;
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
            let hc = model.dhc_xhc_row_slice(skip);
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
        let mtp = Qwen4MtpRunner::load_for_model(model, path, model.max_ctx())?;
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
        model.wait_pending_moe_promo()?;
        stats.decode_ms += ms_since(t_dec0);
        Ok(yielded)
    }
}

/// Executes prefix-cached MTP speculative generation for `req.prompt_ids`.
#[cfg(test)]
pub(crate) fn run_speculative_with_cache<F>(
    model: &mut CompiledEngine,
    spec: &mut SpeculativeDecoder,
    req: &SpecCacheRunReq<'_>,
    on_batch: F,
) -> Result<SpecRunOutput, EngineError>
where
    F: FnMut(&[i32]) -> bool,
{
    match run_speculative_with_cache_interruptible(model, spec, req, on_batch, || false)? {
        SpecRunOutcome::Finished(out) => Ok(out),
        SpecRunOutcome::Yielded(_) => unreachable!("non-interruptible spec run never yields"),
    }
}

/// Executes prefix-cached speculative generation on Slot `0`, yielding cleanly after
/// the current committed verify round whenever `should_yield()` returns `true`.
#[expect(
    clippy::too_many_lines,
    reason = "single linear prefix-cached speculative decode pipeline"
)]
pub(crate) fn run_speculative_with_cache_interruptible<F, Y>(
    model: &mut CompiledEngine,
    spec: &mut SpeculativeDecoder,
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
    let pure_greedy = req.sampling.is_pure_greedy();
    // An exact greedy hit has no pending HC. The first target-only step supplies it.
    let (outcome, allow_nvme, prior_lcp) =
        model.prefix_begin_spec_slot0(req.prompt_ids, req.cache_plan, pure_greedy)?;
    spec.reset_draft_context(outcome.cached_tokens);
    spec.reset_round_state();

    let (mut stats, mut sampler) = (
        SpeculativeStats::default(),
        new_sampler_from_params(req.sampling),
    );
    let mut recent = initial_recent(req.prompt_ids, req.sampling, req.max_new_tokens);
    let restored = outcome.cached_tokens;
    let done = |m: &mut CompiledEngine, generated: Vec<i32>, stats, next_argmax| {
        m.finish_prefix_slot0(req.prompt_ids, &generated, next_argmax);
        SpecRunOutcome::Finished(SpecRunOutput {
            generated,
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored,
            restore_ms: outcome.restore_ms,
        })
    };

    let (cur_tok, tail_argmax, prefill_ms) = if restored == req.prompt_ids.len() {
        let tok = outcome
            .exact_next_token
            .ok_or_else(|| EngineError::Runtime("exact prefix hit missing next_token".into()))?;
        (tok, None, outcome.restore_ms)
    } else {
        let tp0 = Instant::now();
        let off = model.prefill_dhc_checkpoints_slot0(
            req.prompt_ids,
            restored,
            prior_lcp,
            req.cache_plan,
            allow_nvme,
        )?;
        let (tok, argmax) = if req.max_new_tokens == 1 {
            let (am, lo) = model.prefill_dhc_with_hc(
                &req.prompt_ids[off..],
                off,
                true,
                !pure_greedy,
                |_, _, _| Ok(()),
            )?;
            (sample_or_argmax(sampler.as_mut(), am, lo, &recent), am)
        } else {
            spec.prefill_prompt(
                model,
                &req.prompt_ids[off..],
                off,
                sampler.as_mut(),
                &mut recent,
            )?
        };
        (tok, Some(argmax), ms_since(tp0))
    };
    stats.prefill_ms = prefill_ms;
    if req.max_new_tokens > 1 {
        model.on_prefill_done(restored, req.prompt_ids.len().saturating_sub(restored));
    }

    let mut generated = Vec::with_capacity(req.max_new_tokens);
    generated.push(cur_tok);
    let batch_ok = on_batch(&[cur_tok]);
    if req.max_new_tokens > 1 {
        model.on_first_token();
    }
    if req.max_new_tokens == 1 || !batch_ok || req.stops.contains(cur_tok) {
        if let Some(am) = tail_argmax {
            model.save_prefix_slot0(req.prompt_ids, Some(am), allow_nvme);
        }
        (stats.cancelled, stats.total_emitted) = (!batch_ok, 1);
        return Ok(done(
            model,
            generated,
            stats,
            Some(tail_argmax.unwrap_or(cur_tok)),
        ));
    }

    // Stage only the BCS D2H transfer before decode mutates GPU state; assemble Vec<u8> + L2 NVMe write after decode finishes.
    let staged_tail =
        tail_argmax.and_then(|a| model.stage_prefix_slot0(req.prompt_ids, a, allow_nvme));
    let yielded = spec.run_decode_loop_interruptible(
        model,
        cur_tok,
        req.prompt_ids.len(),
        req.max_new_tokens,
        req.stops,
        req.sampling,
        sampler.as_mut(),
        &mut generated,
        &mut recent,
        true,
        &mut on_batch,
        &mut stats,
        &mut should_yield,
    )?;
    if let Some(staged) = staged_tail {
        model.finalize_staged_prefix(staged);
    }
    if let Some((cur_tok, cur_pos)) = yielded {
        return Ok(SpecRunOutcome::Yielded(Box::new(SpecContinuation {
            cur_tok,
            cur_pos,
            generated,
            recent,
            sampler,
            t_dec: Instant::now(),
            stats,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored,
            restore_ms: outcome.restore_ms,
        })));
    }
    let next_argmax = generated.last().copied().filter(|_| pure_greedy);
    Ok(done(model, generated, stats, next_argmax))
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
        self.model.max_ctx()
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.round = MtpRoundState::default();
        let (s0, ctx_k) = (
            self.pend_len.max(1),
            self.model.max_ctx().saturating_sub(ctx.cur_pos + 1),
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
                MtpTargetHcSrc::ModelWs(self.model.dhc_xhc_row_slice(0)),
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
            self.model.record_step_event(StepEvent::DraftPass);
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
            self.model.verify_batch_core(
                self.vws,
                batch,
                pos,
                BatchLmOut::Argmax(&mut am[..batch.len()]),
            )?;
            for (i, &id) in am[..batch.len()].iter().enumerate() {
                vids[i * GPU_VERIFY_TOPK] = id;
            }
            Ok(())
        } else {
            self.model
                .verify_batch_core(self.vws, batch, pos, BatchLmOut::TopK64(vvals, vids))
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
            self.model.verify_commit(self.vws, emitted)?;
            let el = tc0.elapsed();
            if self.track_metrics {
                self.model.record_step_event(StepEvent::Commit(el));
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
        self.model.wait_pending_moe_promo()?;
        let next = decode_target_only(sampler, recent, |w| {
            self.model.forward_dhc_single_token_slot(
                0,
                cur_tok,
                pos,
                SingleTokenDecodeOpts::decode(w),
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
        self.model.wait_pending_moe_promo()?;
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
                .record_step_event(StepEvent::AcceptLen(report.accepted));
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
            self.model.record_step_event(StepEvent::AcceptLen(0));
        }
    }

    fn on_batch_emitted(&mut self, _emitted: usize) {
        if self.track_metrics {
            self.model.on_step_emitted();
        }
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.mtp.reset_context(cur_pos);
        self.model.truncate_tiered_kv_pool_slot0(cur_pos);
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.model.set_all_working_sets_frozen(frozen);
    }
}

impl crate::causal_target::CustomSpecRunner<CompiledEngine> for SpeculativeDecoder {
    fn vram_bytes(&self) -> u64 {
        Self::vram_bytes(self)
    }

    fn run_interruptible(
        &mut self,
        target: &mut CompiledEngine,
        req: &xedeek_runtime::api::GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<crate::causal_target::CustomSpecRunOutcome, EngineError> {
        let spec_req = SpecCacheRunReq {
            prompt_ids: &req.prompt_ids,
            cache_plan: &req.cache_plan,
            max_new_tokens: max_gen,
            stops: req.stop_tokens(),
            sampling: &req.sampling,
        };
        let res = run_speculative_with_cache_interruptible(
            target,
            self,
            &spec_req,
            on_batch,
            should_yield,
        );
        res.map(|o| match o {
            SpecRunOutcome::Finished(out) => {
                crate::causal_target::CustomSpecRunOutcome::Finished(out)
            }
            SpecRunOutcome::Yielded(cont) => {
                crate::causal_target::CustomSpecRunOutcome::Yielded(cont)
            }
        })
    }

    fn resume_slot0(
        &mut self,
        target: &mut CompiledEngine,
        cont: &mut SpecContinuation,
        req: &xedeek_runtime::api::GenerateRequest,
        max_gen: usize,
        mut on_batch: &mut dyn FnMut(&[i32]) -> bool,
        mut should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        self.reset_draft_context(cont.cur_pos);
        self.reset_round_state();
        let res = self.run_decode_loop_interruptible(
            target,
            cont.cur_tok,
            cont.cur_pos,
            max_gen,
            req.stop_tokens(),
            &req.sampling,
            cont.sampler.as_mut(),
            &mut cont.generated,
            &mut cont.recent,
            true,
            &mut on_batch,
            &mut cont.stats,
            &mut should_yield,
        )?;
        if let Some((y_tok, y_pos)) = res {
            (cont.cur_tok, cont.cur_pos, cont.t_dec) = (y_tok, y_pos, Instant::now());
            Ok(true)
        } else {
            target.record_recent_prompt(&req.prompt_ids, &[]);
            Ok(false)
        }
    }
}

#[cfg(test)]
#[path = "spec_decode_tests.rs"]
mod tests;
