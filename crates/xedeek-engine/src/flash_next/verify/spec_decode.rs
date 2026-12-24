//! Lossless speculative decoder (`SpeculativeDecoder`) supporting both
//! DFlash2 block-diffusion drafters and native Qwen4 MTP (`NEXTN`, `k=1..=3`, `M=2..=4`)
//! drafters over a shared `VerifyWorkspace` and lossless `TokenSampler` verification.

use std::path::Path;
use std::time::Instant;

use crate::policy::{AdaptiveKConfig, AdaptiveKController, ChainLookupIndex, PromptLookupIndex};
use xedeek_hf::dir_has_embedded_mtp;
use xedeek_runtime::api::StopTokens;
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

use super::mtp_k::{DraftStepDecision, MtpAdaptiveKController, MtpDraftSession};
use super::mtp_runner::{MtpDraftOutput, MtpReadoutMode, Qwen4MtpRunner, MTP_MAX_DRAFT_K};
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::decode::forward_single_token;
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::prep::budget::PrefillPlan;
use crate::flash_next::runtime_ops::reset_states;
use crate::flash_next::verify::target_verify::{
    commit_verify, prefill_prompt_with_aux, prefill_prompt_with_mtp, verify_batch_argmax,
    verify_batch_topk64,
};
use crate::flash_next::verify::verify_ws::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::flash_next::verify::{draft_step_for_model, load_dflash2_for_model};
use crate::spec_driver::{
    clamp_spec_max_k, copy_recent_window, decode_target_only, finish_dflash2_draft, initial_recent,
    ms_since, new_sampler_from_params, prefill_tail_len, run_spec_loop, sample_or_argmax,
    CommitAccounting, DraftRoundCtx, DraftedBurst, RoundPolicy, RoundReport, SpecIndexes,
    SpecLoopOutcome, SpecLoopState, SpecRoundSummary, SpecSession, VerifyCommit,
};
use crate::EngineError;

/// Concrete speculative draft backend owned by [`SpeculativeDecoder`].
pub(crate) enum SpeculativeBackend {
    /// Block-diffusion DFlash2 drafter (`k=1..7`).
    DFlash2(Box<DFlash2Runner>),
    /// Native Qwen4 MTP (`NEXTN`) drafter (`k=0..=3`, `M=1..=4` verify) with dynamic-K controller.
    Qwen4Mtp(Box<Qwen4MtpRunner>, Box<MtpAdaptiveKController>),
}

/// Lossless speculative decoder pairing Target `LoadedModel` with either `DFlash2Runner`
/// or native `Qwen4MtpRunner`.
pub struct SpeculativeDecoder {
    pub(crate) backend: SpeculativeBackend,
    pub(crate) vws: VerifyWorkspace,
    pub(crate) cfg: SpecDecodeConfig,
    pub(crate) lookup: PromptLookupIndex,
    pub(crate) chain_lookup: ChainLookupIndex,
    pub(crate) adaptive_ctrl: AdaptiveKController,
}

impl SpeculativeDecoder {
    /// Loads `draft_dir` into `model`'s `L0Context` (auto-detecting Qwen4 MTP vs DFlash2).
    pub fn new(
        model: &mut LoadedModel,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let path = draft_dir.as_ref();
        let (backend, norm_cfg, ak_cfg) = if dir_has_embedded_mtp(path) {
            let mtp = Qwen4MtpRunner::load_for_model(model, path, model.max_ctx)?;
            // Map DFlash2's default `draft_k == 5` to `k = 1` when adaptive-k is off, or full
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
            let mc = SpecDecodeConfig {
                draft_k: dk,
                adaptive_k: cfg.adaptive_k,
                draft_conf: 0.0,
                lookup_chain: 0,
                use_prompt_lookup: false,
            };
            let ak = AdaptiveKConfig::for_draft_k(AdaptiveKMode::Off, dk, dk + 1);
            let mtp_ctrl = MtpAdaptiveKController::new(cfg.adaptive_k, dk);
            (
                SpeculativeBackend::Qwen4Mtp(Box::new(mtp), Box::new(mtp_ctrl)),
                mc,
                ak,
            )
        } else {
            if !(1..=7).contains(&cfg.draft_k) {
                let k = cfg.draft_k;
                return Err(EngineError::InvalidInput(format!(
                    "SpeculativeDecoder (DFlash2) requires 1<=draft_k<=7 (got {k})"
                )));
            }
            let df2 = load_dflash2_for_model(model, path, model.max_ctx)?;
            let dh = df2.config().hidden_size;
            let th = model.config.hidden_size;
            if dh != th {
                return Err(EngineError::Runtime(format!(
                    "DFlash2 hidden_size {dh} != Target hidden_size {th}"
                )));
            }
            let ak = AdaptiveKConfig::for_draft_k(cfg.adaptive_k, cfg.draft_k, df2.block_size());
            let dc = SpecDecodeConfig {
                draft_conf: cfg.draft_conf.clamp(0.0, 1.0),
                lookup_chain: cfg.lookup_chain.min(7),
                ..cfg
            };
            // DFlash2 captures its own auxiliary tail. Choose its arithmetic before
            // constructing the cache, even on a target with embedded MTP weights.
            model.prefill_plan = PrefillPlan::Chunked(model.prefill_plan.chunk_size());
            (SpeculativeBackend::DFlash2(Box::new(df2)), dc, ak)
        };
        Ok(Self {
            backend,
            vws: VerifyWorkspace::new(),
            cfg: norm_cfg,
            lookup: PromptLookupIndex::new(),
            chain_lookup: ChainLookupIndex::new(),
            adaptive_ctrl: AdaptiveKController::new(ak_cfg),
        })
    }

    /// Returns `true` when backed by a native Qwen4 MTP drafter.
    #[must_use]
    pub const fn is_mtp(&self) -> bool {
        matches!(self.backend, SpeculativeBackend::Qwen4Mtp(_, _))
    }

    /// Total GPU VRAM bytes allocated by the active draft backend.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        match &self.backend {
            SpeculativeBackend::DFlash2(d) => d.vram_bytes(),
            SpeculativeBackend::Qwen4Mtp(m, _) => m.vram_bytes(),
        }
    }

    /// Resets the draft backend's KV/ring context for a fresh or resumed sequence.
    pub fn reset_draft_context(&mut self, kv_base_pos: usize) {
        match &mut self.backend {
            SpeculativeBackend::DFlash2(d) => d.reset_context(),
            SpeculativeBackend::Qwen4Mtp(m, _) => m.reset_context(kv_base_pos),
        }
    }

    /// Resets per-request adaptive-k and prompt/chain lookup indexes.
    pub(crate) fn reset_round_state(&mut self) {
        self.adaptive_ctrl.reset_for_request();
        if let SpeculativeBackend::Qwen4Mtp(_, ctrl) = &mut self.backend {
            ctrl.reset_for_request();
        }
        self.lookup.reset();
        self.chain_lookup.reset();
    }

    /// Returns immutable access to the underlying `DFlash2Runner`, or `None` when backed by MTP.
    #[must_use]
    pub fn dflash2(&self) -> Option<&DFlash2Runner> {
        match &self.backend {
            SpeculativeBackend::DFlash2(d) => Some(d),
            SpeculativeBackend::Qwen4Mtp(_, _) => None,
        }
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
        let (token, argmax) = match &mut self.backend {
            SpeculativeBackend::DFlash2(d) => {
                let argmax = prefill_prompt_with_aux(model, &mut self.vws, d, prompt, pos)?;
                let token = if let Some(s) = sampler.as_deref_mut() {
                    let mut vals = [0.0f32; GPU_VERIFY_TOPK];
                    let mut ids = [0i32; GPU_VERIFY_TOPK];
                    self.vws.read_tail_topk64(
                        prefill_tail_len(prompt.len()),
                        &mut vals,
                        &mut ids,
                    )?;
                    s.sample_from_topk(&vals, &ids, recent)
                } else {
                    argmax
                };
                (token, argmax)
            }
            SpeculativeBackend::Qwen4Mtp(mtp, _) => {
                let (argmax, logits) =
                    prefill_prompt_with_mtp(model, mtp, prompt, pos, sampler.is_some())?;
                let token = sample_or_argmax(sampler.as_deref_mut(), argmax, logits, recent);
                (token, argmax)
            }
        };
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
        SpecIndexes::new(&mut self.lookup, &mut self.chain_lookup, &self.cfg)
            .begin(prompt_ids, &mut gen, cur);
        let ok = on_batch(&[cur]);
        if !ok || stops.contains(cur) {
            stats.cancelled = !ok;
            stats.total_emitted = 1;
            stats.k_choice_counts = *self.adaptive_ctrl.k_choice_counts();
            return Ok((gen, stats));
        }
        self.run_decode_loop(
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
        )?;
        Ok((gen, stats))
    }

    pub(crate) fn run_decode_loop<F>(
        &mut self,
        model: &mut LoadedModel,
        cur_tok: i32,
        prompt_len: usize,
        max_new_tokens: usize,
        stops: StopTokens<'_>,
        sampling: &SamplingParams,
        sampler: Option<&mut TokenSampler>,
        generated: &mut Vec<i32>,
        recent_tokens: &mut Vec<i32>,
        track_step_metrics: bool,
        on_batch: &mut F,
        stats: &mut SpeculativeStats,
    ) -> Result<(), EngineError>
    where
        F: FnMut(&[i32]) -> bool,
    {
        let _ = self.run_decode_loop_interruptible(
            model,
            cur_tok,
            prompt_len,
            max_new_tokens,
            stops,
            sampling,
            sampler,
            generated,
            recent_tokens,
            track_step_metrics,
            on_batch,
            stats,
            &mut || false,
        )?;
        Ok(())
    }

    /// Runs the speculative verify/draft loop, checking `should_yield()` after each committed round.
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
        // A lone slot may come straight from batched prefill, without ever
        // having run speculative prefill or restored an auxiliary checkpoint.
        let aux_ids = match &self.backend {
            SpeculativeBackend::DFlash2(draft) => draft.config().aux_layers(),
            SpeculativeBackend::Qwen4Mtp(_, _) => &[],
        };
        self.vws.ensure_allocated(model, aux_ids)?;
        let greedy = sampler.is_none();
        let is_mtp = self.is_mtp();
        let mtp_dynamic = matches!(
            &self.backend,
            SpeculativeBackend::Qwen4Mtp(_, ctrl) if ctrl.is_enabled()
        );
        let mtp_readout = if !greedy {
            MtpReadoutMode::TopK64
        } else if mtp_dynamic {
            MtpReadoutMode::GreedyWithProb
        } else {
            MtpReadoutMode::GreedyArgmax
        };

        let t_dec0 = Instant::now();
        let mut idx = SpecIndexes::new(&mut self.lookup, &mut self.chain_lookup, &self.cfg);
        let (outcome, final_tok, final_pos) = {
            let mut session = FlashNextSpecSession {
                backend: &mut self.backend,
                vws: &mut self.vws,
                cfg: self.cfg,
                adaptive_ctrl: &mut self.adaptive_ctrl,
                model,
                penalty_window: sampling.penalty_window,
                track_metrics,
                is_mtp,
                mtp_dynamic,
                mtp_readout,
                policy: RoundPolicy::new(self.cfg.draft_conf),
                pend_toks: [0i32; 8],
                pend_len: 0,
                step_probs: [0.0f32; 8],
                draft_rec: Vec::new(),
                mtp_ctrl_bypass: false,
                mtp_round_probs: [0.0f32; MTP_MAX_DRAFT_K],
                mtp_d1_ms: 0.0,
                mtp_d_self_ms: 0.0,
                mtp_d_self_steps: 0,
                mtp_is_probe: false,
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
                None,
                on_batch,
                should_yield,
            )?;
            (out, loop_state.cur_tok, loop_state.cur_pos)
        };

        self.vws.wait_pending_promo(model)?;
        stats.decode_ms += ms_since(t_dec0);
        if !is_mtp {
            let src = self.adaptive_ctrl.k_choice_counts();
            for (dst, &s) in stats.k_choice_counts.iter_mut().zip(src) {
                *dst += s;
            }
        }
        Ok((outcome == SpecLoopOutcome::Yielded).then_some((final_tok, final_pos)))
    }
}

struct FlashNextSpecSession<'a> {
    backend: &'a mut SpeculativeBackend,
    vws: &'a mut VerifyWorkspace,
    cfg: SpecDecodeConfig,
    adaptive_ctrl: &'a mut AdaptiveKController,
    model: &'a mut LoadedModel,
    penalty_window: usize,
    track_metrics: bool,
    is_mtp: bool,
    mtp_dynamic: bool,
    mtp_readout: MtpReadoutMode,
    policy: RoundPolicy,
    pend_toks: [i32; 8],
    pend_len: usize,
    step_probs: [f32; 8],
    draft_rec: Vec<i32>,
    mtp_ctrl_bypass: bool,
    mtp_round_probs: [f32; MTP_MAX_DRAFT_K],
    mtp_d1_ms: f64,
    mtp_d_self_ms: f64,
    mtp_d_self_steps: usize,
    mtp_is_probe: bool,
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
        let greedy = ctx.sampler.is_none();
        self.mtp_ctrl_bypass = false;
        self.mtp_round_probs = [0.0f32; MTP_MAX_DRAFT_K];
        self.mtp_d1_ms = 0.0;
        self.mtp_d_self_ms = 0.0;
        self.mtp_d_self_steps = 0;
        self.mtp_is_probe = false;

        match self.backend {
            SpeculativeBackend::Qwen4Mtp(mtp, mtp_ctrl) => {
                let s0 = self.pend_len.max(1);
                let ctx_k = self.model.max_ctx.saturating_sub(ctx.cur_pos + 1);
                let m_rem = mtp.remaining_ctx();
                let avail_k = if m_rem >= s0 && ctx.rem_gen >= 2 && ctx_k >= 1 {
                    MTP_MAX_DRAFT_K
                        .min(ctx.rem_gen - 1)
                        .min(ctx_k)
                        .min(m_rem - s0 + 1)
                } else {
                    0
                };
                if avail_k == 0 || (self.pend_len == 0 && !mtp.has_pending_hc()) {
                    return Ok(None);
                }
                let (budget_k, is_probe) = mtp_ctrl.plan_max_k(avail_k);
                self.mtp_is_probe = is_probe;
                if budget_k == 0 {
                    self.mtp_ctrl_bypass = true;
                    return Ok(None);
                }
                let td0 = Instant::now();
                if !greedy {
                    copy_recent_window(&mut self.draft_rec, ctx.recent, self.penalty_window);
                }
                let mut first = Some(if self.pend_len > 0 {
                    let hc = self.model.ws.x_hc.addr;
                    mtp.draft_from_verify_hc(
                        self.model,
                        &self.pend_toks[..self.pend_len],
                        hc,
                        self.mtp_readout,
                    )?
                } else {
                    mtp.draft_from_pending_hc(self.model, ctx.cur_tok, self.mtp_readout)?
                });
                self.mtp_d1_ms = ms_since(td0);
                self.pend_len = 0;
                let committed_kv = mtp.kv_len();
                ctx.batch[0] = ctx.cur_tok;
                let mut ak = 0usize;
                let mut session = MtpDraftSession::new();
                for step in 0..budget_k {
                    let out = if let Some(o0) = first.take() {
                        o0
                    } else {
                        let prev = ctx.batch[step];
                        if !mtp.is_valid_draft_token(prev) || ctx.stops.contains(prev) {
                            break;
                        }
                        let ts0 = Instant::now();
                        let o = mtp.draft_step_from_self_hc(self.model, prev, self.mtp_readout)?;
                        self.mtp_d_self_ms += ms_since(ts0);
                        self.mtp_d_self_steps += 1;
                        o
                    };
                    let (tok, prob) = match out {
                        MtpDraftOutput::Greedy { tok, prob } => (tok, prob),
                        MtpDraftOutput::TopK64(topk) => {
                            let (vals, ids) = *topk;
                            let s = ctx.sampler.as_deref_mut().ok_or_else(|| {
                                EngineError::Runtime("TopK64 draft without sampler".into())
                            })?;
                            let dist = s.build_draft_dist_from_topk(&vals, &ids, &self.draft_rec);
                            let tok = s.sample_from_draft_dist(&dist);
                            let prob = dist.prob_of(tok) as f32;
                            ctx.ddists[step] = dist;
                            if self.penalty_window > 0 {
                                self.draft_rec.push(tok);
                            }
                            (tok, prob)
                        }
                    };
                    let decision = if self.mtp_dynamic {
                        mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
                    } else {
                        DraftStepDecision::Continue
                    };
                    if decision == DraftStepDecision::StopDrop {
                        break;
                    }
                    ctx.batch[step + 1] = tok;
                    self.mtp_round_probs[step] = prob;
                    ak = step + 1;
                    if decision == DraftStepDecision::StopKeep {
                        break;
                    }
                }
                mtp.truncate_kv(committed_kv);
                if self.track_metrics {
                    self.model.step_tracker.record_draft_pass();
                }
                Ok(Some(DraftedBurst {
                    k: ak,
                    planned_k: 0,
                    used_lookup: false,
                }))
            }
            SpeculativeBackend::DFlash2(df2) => {
                let ctx_k = clamp_spec_max_k(
                    self.model.max_ctx,
                    df2.max_ctx(),
                    df2.block_size(),
                    ctx.cur_pos,
                );
                if ctx_k < 1 {
                    return Ok(None);
                }
                let max_rem = ctx.rem_gen.min(ctx_k);
                let max_dk = self.cfg.draft_k.min(df2.block_size() - 1);
                let mut k_lu = 0;
                if self.policy.lookup_ready() {
                    k_lu = ctx.idx.lookup_draft(
                        max_dk,
                        max_rem,
                        ctx.cur_tok,
                        ctx.batch,
                        ctx.ddists,
                        greedy,
                    );
                }
                if k_lu > 0 {
                    return Ok(Some(DraftedBurst {
                        k: k_lu,
                        planned_k: 0,
                        used_lookup: true,
                    }));
                }
                let pk = self.adaptive_ctrl.select_k(max_rem);
                ctx.batch[0] = ctx.cur_tok;
                let p =
                    (greedy && self.policy.cutoff() > 0.0).then_some(&mut self.step_probs[..pk]);
                draft_step_for_model(
                    df2,
                    self.model,
                    ctx.cur_tok,
                    ctx.cur_pos,
                    pk,
                    &mut ctx.batch[1..],
                    p,
                    greedy,
                )?;
                if self.track_metrics {
                    self.model.step_tracker.record_draft_pass();
                }
                let k = finish_dflash2_draft(
                    df2,
                    ctx.idx,
                    ctx.sampler.as_deref_mut(),
                    ctx.cur_tok,
                    pk,
                    max_rem,
                    self.policy.cutoff(),
                    self.penalty_window,
                    ctx.recent,
                    &mut self.draft_rec,
                    &self.step_probs,
                    ctx.batch,
                    ctx.ddists,
                );
                Ok(Some(DraftedBurst {
                    k,
                    planned_k: pk,
                    used_lookup: false,
                }))
            }
        }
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
        if self.is_mtp && greedy {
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
        match self.backend {
            SpeculativeBackend::Qwen4Mtp(mtp, _) => {
                mtp.observe_target_tokens(commit.emitted_tokens);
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
            SpeculativeBackend::DFlash2(df2) => {
                let mut aux_ms = 0.0f64;
                if emitted > 0 {
                    let td0 = Instant::now();
                    let list = self.model.runtime.compute()?;
                    let aux = self.vws.d_aux_hidden_addr();
                    df2.append_context_aux(
                        &self.model.catalog,
                        list,
                        aux,
                        emitted,
                        commit.pos_before,
                    )?;
                    aux_ms = ms_since(td0);
                }
                Ok(CommitAccounting::Split {
                    draft_ms: aux_ms,
                    verify_ms: commit_ms,
                })
            }
        }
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
            forward_single_token(self.model, cur_tok, pos, true, want_logits, true, false)
        })?;
        if let SpeculativeBackend::Qwen4Mtp(mtp, _) = self.backend {
            // A target-only step discards the pending rows even when the draft KV filled.
            mtp.reset_kv_for_bypass(pos);
            mtp.save_last_target_hc(self.model, 0)?;
            self.pend_len = 0;
            mtp.observe_target_tokens(&[next]);
        }
        Ok(next)
    }

    fn on_spec_round_complete(&mut self, summary: &SpecRoundSummary, stats: &mut SpeculativeStats) {
        match self.backend {
            SpeculativeBackend::Qwen4Mtp(_, mtp_ctrl) => {
                mtp_ctrl.observe_spec_round(
                    &self.mtp_round_probs[..summary.k.min(MTP_MAX_DRAFT_K)],
                    summary.accepted,
                    self.mtp_d1_ms,
                    self.mtp_d_self_ms,
                    self.mtp_d_self_steps,
                    summary.verify_ms,
                    self.mtp_is_probe,
                );
                stats.k_choice_counts[summary.k.min(stats.k_choice_counts.len() - 1)] += 1;
                stats.total_draft_proposed += summary.k;
                stats.total_draft_accepted += summary.accepted;
            }
            SpeculativeBackend::DFlash2(_) => {
                self.policy.observe(
                    self.adaptive_ctrl,
                    stats,
                    &RoundReport {
                        used_lookup: summary.used_lookup,
                        planned_k: summary.planned_k,
                        k: summary.k,
                        accepted: summary.accepted,
                        all_accepted: summary.all_accepted,
                        draft_ms: summary.draft_ms,
                        verify_ms: summary.verify_ms,
                    },
                );
            }
        }
        if self.track_metrics {
            self.model.step_tracker.record_accept_len(summary.accepted);
        }
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        if let SpeculativeBackend::Qwen4Mtp(_, mtp_ctrl) = self.backend {
            mtp_ctrl.observe_bypass_round(step_ms, self.mtp_ctrl_bypass);
            stats.k_choice_counts[0] += 1;
        }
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
        match self.backend {
            SpeculativeBackend::DFlash2(d) => d.reset_context(),
            SpeculativeBackend::Qwen4Mtp(m, _) => m.reset_context(cur_pos),
        }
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
            backend: SpeculativeBackend::Qwen4Mtp(
                Box::new(mtp),
                Box::new(MtpAdaptiveKController::new(mode, 1)),
            ),
            vws: VerifyWorkspace::new(),
            cfg: SpecDecodeConfig {
                draft_k: 1,
                adaptive_k: mode,
                ..SpecDecodeConfig::default()
            },
            lookup: PromptLookupIndex::new(),
            chain_lookup: ChainLookupIndex::new(),
            adaptive_ctrl: AdaptiveKController::new(AdaptiveKConfig::for_draft_k(mode, 1, 2)),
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
