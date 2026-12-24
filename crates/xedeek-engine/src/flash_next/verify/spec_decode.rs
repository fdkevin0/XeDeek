//! Lossless speculative decoder (`SpeculativeDecoder`) pairing Flash-Next Target `LoadedModel`
//! with native Qwen4 MTP (`NEXTN`, `k=0..=3`, `M=1..=4` verify) over a shared `VerifyWorkspace`
//! and lossless `TokenSampler` verification.

use std::path::Path;
use std::time::Instant;

use xedeek_hf::dir_has_embedded_mtp;
use xedeek_runtime::api::StopTokens;
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

use super::mtp_k::{DraftStepDecision, MtpAdaptiveKController, MtpDraftSession};
use super::mtp_runner::{MtpDraftOutput, MtpReadoutMode, Qwen4MtpRunner, MTP_MAX_DRAFT_K};
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::flash_next::decode::{forward_single_token, SingleTokenDecodeOpts};
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::runtime_ops::reset_states;
use crate::flash_next::verify::target_verify::{
    commit_verify, prefill_prompt_with_mtp, verify_batch_argmax, verify_batch_topk64,
};
use crate::flash_next::verify::verify_ws::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::spec_driver::{
    copy_recent_window, decode_target_only, initial_recent, ms_since, new_sampler_from_params,
    run_spec_loop, sample_or_argmax, CommitAccounting, DraftRoundCtx, DraftedBurst, RoundReport,
    SpecIndexes, SpecLoopOutcome, SpecLoopState, SpecSession, VerifyCommit,
};
use crate::EngineError;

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
                "FlashNext speculative decoding only supports embedded Qwen4 MTP weights \
                 (external DFlash2 drafters are not supported): {}",
                path.display()
            )));
        }
        let mtp = Qwen4MtpRunner::load_for_model(model, path, model.max_ctx)?;
        // Map the generic default `draft_k == 5` to `k = 1` when adaptive-k is off, or full
        // dynamic range `k in 0..=MTP_MAX_DRAFT_K` when adaptive-k is enabled.
        let dk = if (1..=MTP_MAX_DRAFT_K).contains(&cfg.draft_k) {
            cfg.draft_k
        } else if cfg.draft_k == SpecDecodeConfig::default().draft_k {
            if cfg.adaptive_k == AdaptiveKMode::Off {
                1
            } else {
                MTP_MAX_DRAFT_K
            }
        } else {
            let k = cfg.draft_k;
            return Err(EngineError::InvalidInput(format!(
                "Qwen4 MTP requires 1<=draft_k<={MTP_MAX_DRAFT_K} (got {k})"
            )));
        };
        let mtp_ctrl = MtpAdaptiveKController::new(cfg.adaptive_k, dk);
        Ok(Self {
            mtp: Box::new(mtp),
            mtp_ctrl: Box::new(mtp_ctrl),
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
        let stops = stops.into();
        let mut stats = SpeculativeStats::default();
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok((Vec::new(), stats));
        }
        reset_states(model)?;
        self.reset_draft_context(0);
        self.reset_round_state();

        let greedy = sampling.is_pure_greedy();
        let mut smp = new_sampler_from_params(sampling);
        let mut recent = initial_recent(prompt_ids, sampling, max_new_tokens);

        let tp0 = Instant::now();
        if max_new_tokens == 1 {
            let (argmax, l_opt) = prefill_tokens(model, prompt_ids, 0, true, !greedy)?;
            stats.prefill_ms = ms_since(tp0);
            let tok = sample_or_argmax(smp.as_mut(), argmax, l_opt, &recent);
            stats.cancelled = !on_batch(&[tok]);
            stats.total_emitted = 1;
            return Ok((vec![tok], stats));
        }

        let (cur, _) = self.prefill_prompt(model, prompt_ids, 0, smp.as_mut(), &mut recent)?;
        stats.prefill_ms = ms_since(tp0);

        let mut gen = Vec::with_capacity(max_new_tokens);
        gen.push(cur);
        let ok = on_batch(&[cur]);
        if !ok || stops.contains(cur) {
            stats.cancelled = !ok;
            stats.total_emitted = 1;
            return Ok((gen, stats));
        }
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
        let greedy = sampler.is_none();
        let mtp_dynamic = self.mtp_ctrl.is_enabled();
        let mtp_readout = if !greedy {
            MtpReadoutMode::TopK64
        } else if mtp_dynamic {
            MtpReadoutMode::GreedyWithProb
        } else {
            MtpReadoutMode::GreedyArgmax
        };

        let t_dec0 = Instant::now();
        let mut idx = SpecIndexes::disabled();
        let (outcome, final_tok, final_pos) = {
            let mut session = FlashNextSpecSession {
                mtp: &mut self.mtp,
                mtp_ctrl: &mut self.mtp_ctrl,
                vws: &mut self.vws,
                model,
                penalty_window: sampling.penalty_window,
                track_metrics,
                state: MtpRoundState::new(mtp_dynamic, mtp_readout),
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
                &mut idx,
                &mut loop_state,
                on_batch,
                should_yield,
            )?;
            (out, loop_state.cur_tok, loop_state.cur_pos)
        };

        self.vws.wait_pending_promo(model)?;
        stats.decode_ms += ms_since(t_dec0);
        Ok((outcome == SpecLoopOutcome::Yielded).then_some((final_tok, final_pos)))
    }
}

struct MtpRoundState {
    dynamic: bool,
    readout: MtpReadoutMode,
    ctrl_bypass: bool,
    is_probe: bool,
    round_probs: [f32; MTP_MAX_DRAFT_K],
    d1_ms: f64,
    d_self_ms: f64,
    d_self_steps: usize,
}

impl MtpRoundState {
    const fn new(dynamic: bool, readout: MtpReadoutMode) -> Self {
        Self {
            dynamic,
            readout,
            ctrl_bypass: false,
            is_probe: false,
            round_probs: [0.0f32; MTP_MAX_DRAFT_K],
            d1_ms: 0.0,
            d_self_ms: 0.0,
            d_self_steps: 0,
        }
    }

    fn reset_round(&mut self) {
        self.ctrl_bypass = false;
        self.is_probe = false;
        self.round_probs = [0.0f32; MTP_MAX_DRAFT_K];
        self.d1_ms = 0.0;
        self.d_self_ms = 0.0;
        self.d_self_steps = 0;
    }
}

struct FlashNextSpecSession<'a> {
    mtp: &'a mut Qwen4MtpRunner,
    mtp_ctrl: &'a mut MtpAdaptiveKController,
    vws: &'a mut VerifyWorkspace,
    model: &'a mut LoadedModel,
    penalty_window: usize,
    track_metrics: bool,
    state: MtpRoundState,
    pend_toks: [i32; 8],
    pend_len: usize,
    draft_rec: Vec<i32>,
}

fn sample_mtp_draft_output(
    out: MtpDraftOutput,
    sampler: Option<&mut TokenSampler>,
    draft_rec: &mut Vec<i32>,
    penalty_window: usize,
    ddist_slot: &mut xedeek_runtime::sampler::DraftDist,
) -> Result<(i32, f32), EngineError> {
    match out {
        MtpDraftOutput::Greedy { tok, prob } => Ok((tok, prob)),
        MtpDraftOutput::TopK64(topk) => {
            let (vals, ids) = *topk;
            let s = sampler
                .ok_or_else(|| EngineError::Runtime("TopK64 draft without sampler".into()))?;
            let dist = s.build_draft_dist_from_topk(&vals, &ids, draft_rec);
            let tok = s.sample_from_draft_dist(&dist);
            let prob = dist.prob_of(tok) as f32;
            *ddist_slot = dist;
            if penalty_window > 0 {
                draft_rec.push(tok);
            }
            Ok((tok, prob))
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
        self.state.reset_round();
        let s0 = self.pend_len.max(1);
        let ctx_k = self.model.max_ctx.saturating_sub(ctx.cur_pos + 1);
        let m_rem = self.mtp.remaining_ctx();
        let avail_k = if m_rem >= s0 && ctx.rem_gen >= 2 && ctx_k >= 1 {
            MTP_MAX_DRAFT_K
                .min(ctx.rem_gen - 1)
                .min(ctx_k)
                .min(m_rem - s0 + 1)
        } else {
            0
        };
        if avail_k == 0 || (self.pend_len == 0 && !self.mtp.has_pending_hc()) {
            return Ok(None);
        }
        let (budget_k, is_probe) = self.mtp_ctrl.plan_max_k(avail_k);
        self.state.is_probe = is_probe;
        if budget_k == 0 {
            self.state.ctrl_bypass = true;
            return Ok(None);
        }
        let td0 = Instant::now();
        if ctx.sampler.is_some() {
            copy_recent_window(&mut self.draft_rec, ctx.recent, self.penalty_window);
        }
        let mut first = Some(if self.pend_len > 0 {
            let hc = self.model.ws.x_hc;
            self.mtp.draft_from_verify_hc(
                self.model,
                &self.pend_toks[..self.pend_len],
                hc,
                self.state.readout,
            )?
        } else {
            self.mtp
                .draft_from_pending_hc(self.model, ctx.cur_tok, self.state.readout)?
        });
        self.state.d1_ms = ms_since(td0);
        self.pend_len = 0;
        let committed_kv = self.mtp.kv_len();
        ctx.batch[0] = ctx.cur_tok;
        let mut ak = 0usize;
        let mut session = MtpDraftSession::new();
        for step in 0..budget_k {
            let out = if let Some(o0) = first.take() {
                o0
            } else {
                let prev = ctx.batch[step];
                if !self.mtp.is_valid_draft_token(prev) || ctx.stops.contains(prev) {
                    break;
                }
                let ts0 = Instant::now();
                let o = self
                    .mtp
                    .draft_step_from_self_hc(self.model, prev, self.state.readout)?;
                self.state.d_self_ms += ms_since(ts0);
                self.state.d_self_steps += 1;
                o
            };
            let (tok, prob) = sample_mtp_draft_output(
                out,
                ctx.sampler.as_deref_mut(),
                &mut self.draft_rec,
                self.penalty_window,
                &mut ctx.ddists[step],
            )?;
            let decision = if self.state.dynamic {
                self.mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if decision == DraftStepDecision::StopDrop {
                break;
            }
            ctx.batch[step + 1] = tok;
            self.state.round_probs[step] = prob;
            ak = step + 1;
            if decision == DraftStepDecision::StopKeep {
                break;
            }
        }
        self.mtp.truncate_kv(committed_kv);
        if self.track_metrics {
            self.model.step_tracker.record_draft_pass();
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
        let vm = batch.len();
        if greedy {
            let mut am = [0i32; 8];
            verify_batch_argmax(self.model, self.vws, batch, pos, &mut am[..vm])?;
            for (i, &id) in am[..vm].iter().enumerate() {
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
        let mut commit_ms = 0.0f64;
        if emitted > 0 {
            let tc0 = Instant::now();
            commit_verify(self.model, self.vws, emitted)?;
            let el = tc0.elapsed();
            if self.track_metrics {
                self.model.step_tracker.record_commit(el);
            }
            commit_ms = el.as_secs_f64() * 1000.0;
        }
        self.mtp.observe_target_tokens(commit.emitted_tokens);
        if emitted > 0 {
            self.pend_len = emitted.min(self.pend_toks.len());
            self.pend_toks[..self.pend_len]
                .copy_from_slice(&commit.emitted_tokens[..self.pend_len]);
        }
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
        self.vws.wait_pending_promo(self.model)?;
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
            &self.state.round_probs[..report.k.min(MTP_MAX_DRAFT_K)],
            report.accepted,
            self.state.d1_ms,
            self.state.d_self_ms,
            self.state.d_self_steps,
            report.verify_ms,
            self.state.is_probe,
        );
        stats.k_choice_counts[report.k.min(stats.k_choice_counts.len() - 1)] += 1;
        stats.total_draft_proposed += report.k;
        stats.total_draft_accepted += report.accepted;
        if self.track_metrics {
            self.model.step_tracker.record_accept_len(report.accepted);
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
            .observe_bypass_round(step_ms, self.state.ctrl_bypass);
        stats.k_choice_counts[0] += 1;
        if self.track_metrics {
            self.model.step_tracker.record_accept_len(0);
        }
    }

    fn on_batch_emitted(&mut self, _emitted: usize) {
        if self.track_metrics {
            self.model.step_tracker.mark_step_emitted();
        }
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.mtp.reset_context(cur_pos);
        if let Some(pool) = self.model.kv_pool.as_mut() {
            pool.pool.truncate_to_tokens(0, cur_pos);
        }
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
