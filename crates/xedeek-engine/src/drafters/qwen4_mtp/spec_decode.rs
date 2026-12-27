//! Lossless speculative decoder (`SpeculativeDecoder`) pairing Flash-Next Target `LoadedModel`
//! with native Qwen4 MTP (`NEXTN`, `k=0..=3`, `M=1..=4` verify) over a shared `VerifyWorkspace`
//! and lossless `TokenSampler` verification.

use std::path::Path;
use std::time::Instant;

use xedeek_hf::dir_has_embedded_mtp;
use xedeek_runtime::api::StopTokens;
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};

use super::runner::{
    MtpDraftOutput, MtpReadoutMode, MtpTargetHcSrc, Qwen4MtpRunner, MTP_MAX_DRAFT_K,
};
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::flash_next::decode::{forward_single_token, SingleTokenDecodeOpts};
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::{prefill_tokens, prefill_with_hc};
use crate::flash_next::runtime_ops::reset_states;
use crate::flash_next::verify::target_verify::{
    commit_verify, verify_batch_argmax, verify_batch_topk64,
};
use crate::flash_next::verify::verify_ws::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::spec_driver::{
    copy_recent_window, decode_target_only, initial_recent, ms_since, new_sampler_from_params,
    run_spec_loop, sample_or_argmax, CommitAccounting, DraftRoundCtx, DraftStepDecision,
    DraftedBurst, MtpAdaptiveKController, MtpDraftSession, RoundReport, SpecIndexes,
    SpecLoopOutcome, SpecLoopState, SpecSession, VerifyCommit,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

/// Prefills `prompt_ids` while feeding shifted `(tok[i+1], target_hc_hidden[i])` pairs into
/// [`Qwen4MtpRunner`]'s 1-layer QSA KV cache and saving `target_hc_hidden[last]` for the first draft.
fn prefill_prompt_with_mtp(
    model: &mut LoadedModel,
    mtp: &mut Qwen4MtpRunner,
    prompt_ids: &[i32],
    pos_start: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let end = pos_start + prompt_ids.len();
    let start = end - crate::spec_driver::prefill_tail_len(prompt_ids.len());
    mtp.reset_context(start);
    // The draft context is bounded, but the target must keep its ordinary chunking and arithmetic.
    prefill_with_hc(
        model,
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
            let row_bytes = 8 * model.config.hidden_size as usize;
            let hc = model.ws.x_hc.offset_bytes(skip * row_bytes);
            mtp.prefill_context(model, &tokens[skip + 1..], hc)?;
            mtp.save_last_target_hc(model, tokens.len() - 1)?;
            Ok(())
        },
    )
}

/// Lossless speculative decoder pairing Target `LoadedModel` with native `Qwen4MtpRunner`.
pub struct SpeculativeDecoder {
    pub(crate) mtp: Box<Qwen4MtpRunner>,
    pub(crate) mtp_ctrl: Box<MtpAdaptiveKController>,
    pub(crate) vws: VerifyWorkspace,
}

impl SpeculativeDecoder {
    /// Loads embedded Qwen4 MTP weights from `draft_dir` into `model`'s `L0Context`.
    pub fn new(
        model: &mut LoadedModel,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let path = draft_dir.as_ref();
        if !dir_has_embedded_mtp(path) {
            return Err(EngineError::InvalidInput(format!(
                "FlashNext speculative decoding requires embedded Qwen4 MTP weights: {}",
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
        model: &mut LoadedModel,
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
        model: &mut LoadedModel,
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
        model: &mut LoadedModel,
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
        reset_states(model)?;
        self.reset_draft_context(0);
        self.reset_round_state();

        let mut smp = new_sampler_from_params(sampling);
        let mut recent = initial_recent(prompt_ids, sampling, max_new_tokens);
        let tp0 = Instant::now();
        let cur = if max_new_tokens == 1 {
            let (argmax, l_opt) =
                prefill_tokens(model, prompt_ids, 0, true, !sampling.is_pure_greedy())?;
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
        reason = "cross-module interruptible speculative decode loop called from flash_next_actor and prefix_cache"
    )]
    pub(crate) fn run_decode_loop_interruptible<F, Y>(
        &mut self,
        model: &mut LoadedModel,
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
        let mut loop_state = SpecLoopState {
            cur_tok,
            cur_pos: start_pos,
            max_gen: max_new_tokens,
            stops,
            sampler,
            recent,
            generated,
            stats,
        };
        let out = run_spec_loop(
            &mut session,
            &mut SpecIndexes::disabled(),
            &mut loop_state,
            on_batch,
            should_yield,
        )?;
        let yielded =
            (out == SpecLoopOutcome::Yielded).then_some((loop_state.cur_tok, loop_state.cur_pos));
        model.moe.wait_pending_promo()?;
        stats.decode_ms += ms_since(t_dec0);
        Ok(yielded)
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

struct FlashNextSpecSession<'a> {
    mtp: &'a mut Qwen4MtpRunner,
    mtp_ctrl: &'a mut MtpAdaptiveKController,
    vws: &'a mut VerifyWorkspace,
    model: &'a mut LoadedModel,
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
        out: MtpDraftOutput,
        sampler: Option<&mut TokenSampler>,
        ddist_slot: &mut DraftDist,
    ) -> Result<(i32, f32), EngineError> {
        match out {
            MtpDraftOutput::Greedy { tok, prob } => Ok((tok, prob)),
            MtpDraftOutput::TopK64(topk) => {
                let (vals, ids) = *topk;
                let s = sampler
                    .ok_or_else(|| EngineError::Runtime("TopK64 draft without sampler".into()))?;
                let dist = s.build_draft_dist_from_topk(&vals, &ids, &self.draft_rec);
                let tok = s.sample_from_draft_dist(&dist);
                let prob = dist.prob_of(tok) as f32;
                *ddist_slot = dist;
                if self.penalty_window > 0 {
                    self.draft_rec.push(tok);
                }
                Ok((tok, prob))
            }
        }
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
        if ctx.sampler.is_some() {
            copy_recent_window(&mut self.draft_rec, ctx.recent, self.penalty_window);
        }
        let (src0, toks0) = if self.pend_len > 0 {
            (
                MtpTargetHcSrc::ModelWs(self.model.ws.x_hc),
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
            let (tok, prob) =
                self.sample_draft(out, ctx.sampler.as_deref_mut(), &mut ctx.ddists[step])?;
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
        self.model.moe.wait_pending_promo()?;
        let next = decode_target_only(sampler, recent, |want_logits| {
            forward_single_token(
                self.model,
                cur_tok,
                pos,
                SingleTokenDecodeOpts::decode(want_logits),
            )
        })?;
        // A target-only step discards the pending rows even when the draft KV filled.
        self.mtp.reset_kv_for_bypass(pos);
        self.mtp.save_last_target_hc(self.model, 0)?;
        self.pend_len = 0;
        self.mtp.observe_target_tokens(&[next]);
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
        if let Some(pool) = self.model.kv_pool.as_mut() {
            pool.pool.truncate_to_tokens(0, cur_pos);
        }
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.model.set_working_set_frozen(frozen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_flash_next_model, FlashNextLoadOptions};
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn mtp_resumes_after_local_kv_exhaustion() -> Result<(), EngineError> {
        let root = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
        let path = root.join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&path, &opts)?;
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
}
