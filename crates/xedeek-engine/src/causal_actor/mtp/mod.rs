//! Embedded 1-layer DHC-4 MTP (`NEXTN`) speculative decoder orchestrated via
//! [`crate::spec_driver::DraftBackend`].

pub(crate) mod loader;
pub(crate) mod runner;

use std::path::Path;
use std::time::Instant;

use xedeek_model_io::dir_has_embedded_mtp;
use xedeek_runtime::api::{GenerateRequest, PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

use self::runner::{
    EmbeddedMtpRunner, MtpDraftOutput, MtpReadoutMode, MtpTargetHcSrc, MTP_MAX_DRAFT_K,
};
use crate::causal_target::{
    AdaptiveKMode, CausalTarget, CustomSpecRunOutcome, CustomSpecRunner, SpecContinuation,
    SpecDecodeConfig, SpeculativeStats,
};
use crate::lm_head::BatchLmOut;
use crate::models::compiled::ops::dhc_exec::SingleTokenDecodeOpts;
use crate::models::compiled::ops::mtp_verify::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::models::compiled::CompiledEngine;
use crate::prefix_cache::store::StagedSnapshot;
use crate::spec_driver::{
    copy_recent_window, ms_since, prefill_tail_len, run_draft_backend,
    run_draft_backend_interruptible, run_spec_loop_auto, sample_mtp_topk_draft, sample_or_argmax,
    CommitAccounting, CoupledSampler, CoupledSamplingMode, DraftBackend, DraftPrefillOutcome,
    DraftRoundCtx, DraftRunReq, DraftStepDecision, DraftedBurst, MtpAdaptiveKController,
    MtpDraftSession, RoundReport, SpecIndexes, SpecLoopOutcome, SpecLoopState, SpecSession,
    VerifyCommit,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

fn prefill_prompt_with_mtp(
    model: &mut CompiledEngine,
    mtp: &mut EmbeddedMtpRunner,
    prompt_ids: &[i32],
    pos_start: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let end = pos_start + prompt_ids.len();
    let start = end - prefill_tail_len(prompt_ids.len());
    mtp.reset_context(false);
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

/// Lossless speculative decoder pairing DHC-4 [`CompiledEngine`] with embedded 1-layer MTP.
pub struct SpeculativeDecoder {
    pub(crate) mtp: Box<EmbeddedMtpRunner>,
    pub(crate) mtp_ctrl: Box<MtpAdaptiveKController>,
    pub(crate) vws: VerifyWorkspace,
}

impl SpeculativeDecoder {
    /// Loads embedded MTP weights from `draft_dir` into `model`'s `L0Context`.
    pub fn new(
        model: &mut CompiledEngine,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let path = draft_dir.as_ref();
        if !dir_has_embedded_mtp(path) {
            return Err(EngineError::InvalidInput(format!(
                "embedded MTP speculative decoding requires mtp.* weights: {}",
                path.display()
            )));
        }
        let mtp = EmbeddedMtpRunner::load_for_model(model, path, model.max_ctx())?;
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
                    "embedded MTP requires 1<=draft_k<={MTP_MAX_DRAFT_K} (got {k})"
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
    pub fn reset_draft_context(&mut self, _kv_base_pos: usize) {
        self.mtp.reset_context(false);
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

    /// Generates up to `max_new_tokens` tokens, invoking `on_batch` per emitted batch (`false` cancels).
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
        let plan = PromptCachePlan::default();
        let req = DraftRunReq {
            prompt_ids,
            cache_plan: &plan,
            stops: stops.into(),
            sampling,
        };
        let mut backend = self.make_backend(model, sampling, false);
        let out = run_draft_backend(
            &mut backend,
            &mut SpecIndexes::disabled(),
            &req,
            max_new_tokens,
            &mut on_batch,
        )?;
        Ok((out.generated, out.stats))
    }

    fn make_backend<'a>(
        &'a mut self,
        model: &'a mut CompiledEngine,
        sampling: &SamplingParams,
        use_cache: bool,
    ) -> EmbeddedMtpBackend<'a> {
        let dynamic = self.mtp_ctrl.is_enabled();
        let readout = match (sampling.is_pure_greedy(), dynamic) {
            (false, _) => MtpReadoutMode::TopK64,
            (true, true) => MtpReadoutMode::GreedyWithProb,
            (true, false) => MtpReadoutMode::GreedyArgmax,
        };
        EmbeddedMtpBackend {
            mtp: &mut self.mtp,
            mtp_ctrl: &mut self.mtp_ctrl,
            vws: &mut self.vws,
            model,
            penalty_window: sampling.penalty_window,
            use_cache,
            dynamic,
            readout,
            round: MtpRoundState::default(),
            pend_toks: [0i32; 8],
            pend_len: 0,
            draft_rec: Vec::new(),
            allow_nvme: false,
            tail_argmax: None,
            staged_tail: None,
        }
    }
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

struct EmbeddedMtpBackend<'a> {
    mtp: &'a mut EmbeddedMtpRunner,
    mtp_ctrl: &'a mut MtpAdaptiveKController,
    vws: &'a mut VerifyWorkspace,
    model: &'a mut CompiledEngine,
    penalty_window: usize,
    use_cache: bool,
    dynamic: bool,
    readout: MtpReadoutMode,
    round: MtpRoundState,
    pend_toks: [i32; 8],
    pend_len: usize,
    draft_rec: Vec<i32>,
    allow_nvme: bool,
    tail_argmax: Option<i32>,
    staged_tail: Option<StagedSnapshot>,
}

impl EmbeddedMtpBackend<'_> {
    fn prefill_initial_token(
        &mut self,
        prompt: &[i32],
        pos: usize,
        max_new_tokens: usize,
        mut sampler: Option<&mut TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<(i32, i32), EngineError> {
        let (argmax, logits) = if max_new_tokens == 1 {
            self.model.prefill_dhc_with_hc(
                prompt,
                pos,
                true,
                sampler.is_some(),
                |_, _, _| Ok(()),
            )?
        } else {
            prefill_prompt_with_mtp(self.model, self.mtp, prompt, pos, sampler.is_some())?
        };
        let token = sample_or_argmax(sampler.as_deref_mut(), argmax, logits, recent);
        if max_new_tokens > 1 && sampler.is_some() {
            recent.push(token);
        }
        Ok((token, argmax))
    }

    fn run_target_only_dhc(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
        pick: impl FnOnce(i32, Option<Vec<f32>>) -> i32,
    ) -> Result<i32, EngineError> {
        self.model.wait_pending_moe_promo()?;
        let (argmax, logits) = self.model.forward_dhc_single_token_slot(
            0,
            cur_tok,
            pos,
            SingleTokenDecodeOpts::decode(want_logits),
        )?;
        let next = pick(argmax, logits);
        self.mtp.reset_context(true);
        self.mtp.save_last_target_hc(self.model, 0)?;
        self.pend_len = 0;
        self.mtp.observe_target_tokens(&[next]);
        Ok(next)
    }
}

impl SpecSession for EmbeddedMtpBackend<'_> {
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
            let (tok, prob) = match out {
                MtpDraftOutput::Greedy { tok, prob } => (tok, prob),
                MtpDraftOutput::TopK64(topk) => {
                    let (vals, ids) = *topk;
                    sample_mtp_topk_draft(
                        ctx,
                        step,
                        (&vals, &ids),
                        &mut self.draft_rec,
                        self.penalty_window,
                    )?
                }
            };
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
        if self.use_cache {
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
            if self.use_cache {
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
        self.run_target_only_dhc(cur_tok, pos, sampler.is_some(), |a, l| {
            sample_or_argmax(sampler, a, l, recent)
        })
    }

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.run_target_only_dhc(cur_tok, pos, true, |a, l| {
            l.map_or(a, |mut v| coupled.sample_full_logits(pos, &mut v))
        })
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
        if self.use_cache {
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
        if self.use_cache {
            self.model.record_step_event(StepEvent::AcceptLen(0));
        }
    }

    fn on_batch_emitted(&mut self, _emitted: usize) {
        if self.use_cache {
            self.model.on_step_emitted();
        }
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.mtp.reset_context(false);
        self.model.truncate_tiered_kv_pool_slot0(cur_pos);
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.model.set_all_working_sets_frozen(frozen);
    }
}

impl DraftBackend for EmbeddedMtpBackend<'_> {
    fn couple_prefill_token(&self) -> bool {
        false
    }

    fn prefill(
        &mut self,
        req: &DraftRunReq<'_>,
        max_gen: usize,
        _coupled: Option<&mut CoupledSampler>,
        sampler: Option<&mut TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<DraftPrefillOutcome, EngineError> {
        if !self.use_cache {
            self.model.reset_internal_states()?;
            self.mtp.reset_context(false);
            self.mtp_ctrl.reset_for_request();
            let tp0 = Instant::now();
            let (cur_tok, _) =
                self.prefill_initial_token(req.prompt_ids, 0, max_gen, sampler, recent)?;
            return Ok(DraftPrefillOutcome {
                cur_tok,
                cache_tier: 0,
                cached_tokens: 0,
                restore_ms: 0.0,
                prefill_ms: ms_since(tp0),
            });
        }
        let pure_greedy = req.sampling.is_pure_greedy();
        let (outcome, allow_nvme, prior_lcp) =
            self.model
                .prefix_begin_spec_slot0(req.prompt_ids, req.cache_plan, pure_greedy)?;
        self.allow_nvme = allow_nvme;
        self.mtp.reset_context(false);
        self.mtp_ctrl.reset_for_request();
        let restored = outcome.cached_tokens;
        let (cur_tok, tail_argmax, prefill_ms) = if restored == req.prompt_ids.len() {
            let tok = outcome.exact_next_token.ok_or_else(|| {
                EngineError::Runtime("exact prefix hit missing next_token".into())
            })?;
            (tok, None, outcome.restore_ms)
        } else {
            let tp0 = Instant::now();
            let off = self.model.prefill_checkpoints_slot0(
                req.prompt_ids,
                restored,
                prior_lcp,
                req.cache_plan,
                allow_nvme,
            )?;
            let (tok, argmax) =
                self.prefill_initial_token(&req.prompt_ids[off..], off, max_gen, sampler, recent)?;
            (tok, Some(argmax), ms_since(tp0))
        };
        self.tail_argmax = tail_argmax;
        if max_gen > 1 {
            self.model
                .on_prefill_done(restored, req.prompt_ids.len().saturating_sub(restored));
        }
        Ok(DraftPrefillOutcome {
            cur_tok,
            cache_tier: outcome.cache_tier,
            cached_tokens: restored,
            restore_ms: outcome.restore_ms,
            prefill_ms,
        })
    }

    fn on_first_token_emitted(&mut self, max_gen: usize) {
        if self.use_cache && max_gen > 1 {
            self.model.on_first_token();
        }
    }

    fn before_decode_loop(&mut self, req: &DraftRunReq<'_>) -> Result<(), EngineError> {
        if self.use_cache {
            self.staged_tail = self.tail_argmax.and_then(|a| {
                self.model
                    .stage_prefix_slot0(req.prompt_ids, a, self.allow_nvme)
            });
        }
        self.vws.ensure_allocated(self.model)
    }

    fn after_decode_loop(&mut self) -> Result<(), EngineError> {
        self.model.wait_pending_moe_promo()?;
        if let Some(staged) = self.staged_tail.take() {
            self.model.finalize_staged_prefix(staged);
        }
        Ok(())
    }

    fn on_complete(
        &mut self,
        req: &DraftRunReq<'_>,
        generated: &[i32],
        stats: &mut SpeculativeStats,
        early_exit: bool,
    ) {
        if early_exit {
            stats.total_emitted = 1;
            if self.use_cache {
                if let Some(am) = self.tail_argmax {
                    self.model
                        .save_prefix_slot0(req.prompt_ids, Some(am), self.allow_nvme);
                }
                let next_am = Some(
                    self.tail_argmax
                        .unwrap_or_else(|| generated.first().copied().unwrap_or(0)),
                );
                self.model
                    .finish_prefix_slot0(req.prompt_ids, generated, next_am);
            }
        } else if self.use_cache {
            let next_am = generated
                .last()
                .copied()
                .filter(|_| req.sampling.is_pure_greedy());
            self.model
                .finish_prefix_slot0(req.prompt_ids, generated, next_am);
        }
    }
}

impl CustomSpecRunner<CompiledEngine> for SpeculativeDecoder {
    fn vram_bytes(&self) -> u64 {
        Self::vram_bytes(self)
    }

    fn run_interruptible(
        &mut self,
        target: &mut CompiledEngine,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<CustomSpecRunOutcome, EngineError> {
        let dreq = DraftRunReq::from_generate(req);
        let mut backend = self.make_backend(target, &req.sampling, true);
        run_draft_backend_interruptible(
            &mut backend,
            &mut SpecIndexes::disabled(),
            &dreq,
            max_gen,
            on_batch,
            should_yield,
        )
    }

    fn resume_slot0(
        &mut self,
        target: &mut CompiledEngine,
        cont: &mut SpecContinuation,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        self.mtp.reset_context(false);
        self.mtp_ctrl.reset_for_request();
        self.vws.ensure_allocated(target)?;
        let mut backend = self.make_backend(target, &req.sampling, true);
        let mut coupled = cont.sampler.is_some().then(|| {
            CoupledSampler::new(
                req.sampling.clone(),
                CoupledSamplingMode::GumbelMax,
                &cont.recent,
            )
        });
        let t_dec = Instant::now();
        let loop_state = SpecLoopState {
            cur_tok: cont.cur_tok,
            cur_pos: cont.cur_pos,
            max_gen,
            stops: req.stop_tokens(),
            sampler: None,
            recent: &mut cont.recent,
            generated: &mut cont.generated,
            stats: &mut cont.stats,
        };
        let (out, y_tok, y_pos) = run_spec_loop_auto(
            &mut backend,
            &mut SpecIndexes::disabled(),
            loop_state,
            coupled.as_mut(),
            on_batch,
            should_yield,
        )?;
        backend.model.wait_pending_moe_promo()?;
        cont.stats.decode_ms += ms_since(t_dec);
        if out == SpecLoopOutcome::Yielded {
            (cont.cur_tok, cont.cur_pos, cont.t_dec) = (y_tok, y_pos, Instant::now());
            Ok(true)
        } else {
            target.record_recent_prompt(&req.prompt_ids, &[]);
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests;
