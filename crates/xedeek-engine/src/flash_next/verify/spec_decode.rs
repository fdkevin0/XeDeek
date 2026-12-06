//! Lossless speculative decoder (`SpeculativeDecoder`) supporting both
//! DFlash2 block-diffusion drafters and native Qwen4 MTP (`NEXTN`, `k=1..=3`, `M=2..=4`)
//! drafters over a shared `VerifyWorkspace` and lossless `TokenSampler` verification.

use std::path::Path;
use std::time::Instant;

use crate::policy::{
    dflash2_survival_cutoff, AdaptiveKController, ChainLookupIndex, DraftDistribution,
    PromptLookupIndex,
};
use xedeek_hf::dir_has_embedded_mtp;
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};

use super::mtp_runner::{MtpDraftOutput, Qwen4MtpRunner, MTP_MAX_DRAFT_K};
pub(crate) use crate::causal_actor::spec_helpers::push_spec_tok;
use crate::causal_actor::spec_helpers::{
    clamp_spec_max_k, finish_draft_and_chain, make_adaptive_k_config, verify_draft_round,
};
pub use crate::causal_target::{
    parse_adaptive_k_mode, AdaptiveKMode, SpecDecodeConfig, SpeculativeStats,
};
use crate::dflash2::DFlash2Runner;
use crate::flash_next::decode::forward_single_token;
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::runtime_ops::reset_states;
use crate::flash_next::verify::target_verify::{
    commit_verify, prefill_prompt_with_aux, prefill_prompt_with_mtp, verify_batch_argmax,
    verify_batch_topk64,
};
use crate::flash_next::verify::verify_ws::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::flash_next::verify::{draft_step_for_model, load_dflash2_for_model};
use crate::EngineError;

pub(crate) fn sample_tail_from_vws(
    vws: &VerifyWorkspace,
    tail_len: usize,
    sampler: &mut TokenSampler,
    recent_tokens: &mut Vec<i32>,
) -> Result<i32, EngineError> {
    let mut vals = [0.0f32; GPU_VERIFY_TOPK];
    let mut ids = [0i32; GPU_VERIFY_TOPK];
    vws.read_tail_topk64(tail_len, &mut vals, &mut ids)?;
    let tok = sampler.sample_from_topk(&vals, &ids, recent_tokens);
    recent_tokens.push(tok);
    Ok(tok)
}

/// Concrete speculative draft backend owned by [`SpeculativeDecoder`].
pub(crate) enum SpeculativeBackend {
    /// Block-diffusion DFlash2 drafter (`k=1..7`).
    DFlash2(Box<DFlash2Runner>),
    /// Native Qwen4 MTP (`NEXTN`) drafter (`k=1..=3`, `M=2..=4` verify).
    Qwen4Mtp(Box<Qwen4MtpRunner>),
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
    /// Loads `draft_dir` into `model`'s `L0Context` (auto-detecting Qwen4 MTP vs DFlash2)
    /// and validates shape compatibility.
    pub fn new(
        model: &mut LoadedModel,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let draft_path = draft_dir.as_ref();
        let is_mtp = dir_has_embedded_mtp(draft_path);
        if is_mtp {
            let mtp = Qwen4MtpRunner::load_for_model(model, draft_path, model.max_ctx)?;
            // Default `SpecDecodeConfig::default().draft_k == 5` targets DFlash2; map that
            // default to MTP's zero-copy M=2 fast path (`k = 1`), while rejecting invalid `0`
            // or values beyond `7` rather than silently mutating caller intent.
            let draft_k = if (1..=MTP_MAX_DRAFT_K).contains(&cfg.draft_k) {
                cfg.draft_k
            } else if cfg.draft_k == SpecDecodeConfig::default().draft_k {
                1
            } else {
                return Err(EngineError::InvalidInput(format!(
                    "Qwen4 MTP drafter requires 1<=draft_k<={MTP_MAX_DRAFT_K} (got {})",
                    cfg.draft_k
                )));
            };
            let ak_cfg = make_adaptive_k_config(AdaptiveKMode::Off, draft_k, draft_k + 1);
            return Ok(Self {
                backend: SpeculativeBackend::Qwen4Mtp(Box::new(mtp)),
                vws: VerifyWorkspace::new(),
                cfg: SpecDecodeConfig {
                    draft_k,
                    adaptive_k: AdaptiveKMode::Off,
                    draft_conf: 0.0,
                    lookup_chain: 0,
                    use_prompt_lookup: false,
                },
                lookup: PromptLookupIndex::new(),
                chain_lookup: ChainLookupIndex::new(),
                adaptive_ctrl: AdaptiveKController::new(ak_cfg),
            });
        }

        if !(1..=7).contains(&cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "SpeculativeDecoder (DFlash2) requires 1<=draft_k<=7 (got {})",
                cfg.draft_k
            )));
        }
        let dflash2 = load_dflash2_for_model(model, draft_path, model.max_ctx)?;
        if dflash2.config().hidden_size != model.config.hidden_size {
            return Err(EngineError::Runtime(format!(
                "DFlash2 hidden_size {} != Target hidden_size {}",
                dflash2.config().hidden_size,
                model.config.hidden_size
            )));
        }
        let ak_cfg = make_adaptive_k_config(cfg.adaptive_k, cfg.draft_k, dflash2.block_size());
        Ok(Self {
            backend: SpeculativeBackend::DFlash2(Box::new(dflash2)),
            vws: VerifyWorkspace::new(),
            cfg: SpecDecodeConfig {
                draft_conf: cfg.draft_conf.clamp(0.0, 1.0),
                lookup_chain: cfg.lookup_chain.min(7),
                ..cfg
            },
            lookup: PromptLookupIndex::new(),
            chain_lookup: ChainLookupIndex::new(),
            adaptive_ctrl: AdaptiveKController::new(ak_cfg),
        })
    }

    /// Returns `true` when backed by a native Qwen4 MTP drafter.
    #[must_use]
    pub const fn is_mtp(&self) -> bool {
        matches!(self.backend, SpeculativeBackend::Qwen4Mtp(_))
    }

    /// Total GPU VRAM bytes allocated by the active draft backend.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        match &self.backend {
            SpeculativeBackend::DFlash2(d) => d.vram_bytes(),
            SpeculativeBackend::Qwen4Mtp(m) => m.vram_bytes(),
        }
    }

    /// Resets the draft backend's KV/ring context for a fresh or resumed sequence.
    pub fn reset_draft_context(&mut self, kv_base_pos: usize) {
        match &mut self.backend {
            SpeculativeBackend::DFlash2(d) => d.reset_context(),
            SpeculativeBackend::Qwen4Mtp(m) => m.reset_context(kv_base_pos),
        }
    }

    /// Returns immutable access to the underlying `DFlash2Runner`, or `None` when backed by MTP.
    #[must_use]
    pub fn dflash2(&self) -> Option<&DFlash2Runner> {
        match &self.backend {
            SpeculativeBackend::DFlash2(d) => Some(d),
            SpeculativeBackend::Qwen4Mtp(_) => None,
        }
    }

    /// Generates up to `max_new_tokens` tokens using lossless speculative decoding.
    pub fn generate(
        &mut self,
        model: &mut LoadedModel,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        eos_id: i32,
        sampling: &SamplingParams,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError> {
        self.generate_stream(model, prompt_ids, max_new_tokens, eos_id, sampling, |_| {
            true
        })
    }

    /// Generates up to `max_new_tokens` tokens, invoking `on_batch` per emitted token batch (`false` cancels).
    pub fn generate_stream<F>(
        &mut self,
        model: &mut LoadedModel,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        eos_id: i32,
        sampling: &SamplingParams,
        mut on_batch: F,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError>
    where
        F: FnMut(&[i32]) -> bool,
    {
        let mut stats = SpeculativeStats::default();
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok((Vec::new(), stats));
        }
        reset_states(model)?;
        self.reset_draft_context(0);
        self.adaptive_ctrl.reset_for_request();
        self.lookup.reset();
        self.chain_lookup.reset();

        let pure_greedy = sampling.is_pure_greedy();
        let mut sampler = (!pure_greedy).then(|| TokenSampler::new(sampling.clone()));
        let mut recent_tokens = Vec::new();
        if !pure_greedy && sampling.penalty_window > 0 {
            let start = prompt_ids.len().saturating_sub(sampling.penalty_window);
            recent_tokens.reserve((prompt_ids.len() - start) + max_new_tokens);
            recent_tokens.extend_from_slice(&prompt_ids[start..]);
        }

        let tp0 = Instant::now();
        if max_new_tokens == 1 {
            let (argmax_tok, logits_opt) =
                prefill_tokens(model, prompt_ids, 0, true, !pure_greedy)?;
            stats.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
            let cur_tok = match (sampler.as_mut(), logits_opt) {
                (Some(smp), Some(mut logits)) => smp.sample(&mut logits, &recent_tokens),
                _ => argmax_tok,
            };
            if !on_batch(&[cur_tok]) {
                stats.cancelled = true;
            }
            stats.total_emitted = 1;
            return Ok((vec![cur_tok], stats));
        }

        let mut cur_tok = match &mut self.backend {
            SpeculativeBackend::DFlash2(dflash2) => {
                prefill_prompt_with_aux(model, &mut self.vws, dflash2, prompt_ids, 0)?
            }
            SpeculativeBackend::Qwen4Mtp(mtp) => {
                prefill_prompt_with_mtp(model, &mut self.vws, mtp, prompt_ids, 0)?
            }
        };
        stats.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        if let Some(smp) = sampler.as_mut() {
            let tail_len = if prompt_ids.len() > 128 {
                64
            } else {
                prompt_ids.len()
            };
            cur_tok = sample_tail_from_vws(&self.vws, tail_len, smp, &mut recent_tokens)?;
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        let use_chain = self.cfg.use_prompt_lookup && self.cfg.lookup_chain > 0;
        for &t in prompt_ids {
            if self.cfg.use_prompt_lookup {
                self.lookup.push(t);
            }
            if use_chain {
                self.chain_lookup.push(t);
            }
        }
        push_spec_tok(
            &mut generated,
            &mut self.lookup,
            &mut self.chain_lookup,
            self.cfg.use_prompt_lookup,
            use_chain,
            &mut recent_tokens,
            false,
            cur_tok,
        );
        let batch_ok = on_batch(&[cur_tok]);
        if !batch_ok || (eos_id >= 0 && cur_tok == eos_id) {
            stats.cancelled = !batch_ok;
            stats.total_emitted = 1;
            stats.k_choice_counts = *self.adaptive_ctrl.k_choice_counts();
            return Ok((generated, stats));
        }
        self.run_decode_loop(
            model,
            cur_tok,
            prompt_ids.len(),
            max_new_tokens,
            eos_id,
            sampling,
            sampler.as_mut(),
            &mut generated,
            &mut recent_tokens,
            false,
            &mut on_batch,
            &mut stats,
        )?;
        Ok((generated, stats))
    }

    pub(crate) fn run_decode_loop<F>(
        &mut self,
        model: &mut LoadedModel,
        cur_tok: i32,
        prompt_len: usize,
        max_new_tokens: usize,
        eos_id: i32,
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
            eos_id,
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
        eos_id: i32,
        sampling: &SamplingParams,
        sampler: Option<&mut TokenSampler>,
        generated: &mut Vec<i32>,
        recent_tokens: &mut Vec<i32>,
        track_step_metrics: bool,
        on_batch: &mut F,
        stats: &mut SpeculativeStats,
        should_yield: &mut Y,
    ) -> Result<Option<(i32, usize)>, EngineError>
    where
        F: FnMut(&[i32]) -> bool,
        Y: FnMut() -> bool,
    {
        match &mut self.backend {
            SpeculativeBackend::Qwen4Mtp(mtp) => run_mtp_decode_loop_interruptible(
                mtp,
                &mut self.vws,
                self.cfg,
                &mut self.lookup,
                &mut self.chain_lookup,
                model,
                cur_tok,
                start_pos,
                max_new_tokens,
                eos_id,
                sampling,
                sampler,
                generated,
                recent_tokens,
                track_step_metrics,
                on_batch,
                stats,
                should_yield,
            ),
            SpeculativeBackend::DFlash2(dflash2) => run_dflash2_decode_loop_interruptible(
                dflash2,
                &mut self.vws,
                self.cfg,
                &mut self.lookup,
                &mut self.chain_lookup,
                &mut self.adaptive_ctrl,
                model,
                cur_tok,
                start_pos,
                max_new_tokens,
                eos_id,
                sampling,
                sampler,
                generated,
                recent_tokens,
                track_step_metrics,
                on_batch,
                stats,
                should_yield,
            ),
        }
    }
}

fn run_mtp_decode_loop_interruptible<F, Y>(
    mtp: &mut Qwen4MtpRunner,
    vws: &mut VerifyWorkspace,
    cfg: SpecDecodeConfig,
    lookup: &mut PromptLookupIndex,
    chain_lookup: &mut ChainLookupIndex,
    model: &mut LoadedModel,
    mut cur_tok: i32,
    start_pos: usize,
    max_new_tokens: usize,
    eos_id: i32,
    sampling: &SamplingParams,
    mut sampler: Option<&mut TokenSampler>,
    generated: &mut Vec<i32>,
    recent_tokens: &mut Vec<i32>,
    track_step_metrics: bool,
    on_batch: &mut F,
    stats: &mut SpeculativeStats,
    should_yield: &mut Y,
) -> Result<Option<(i32, usize)>, EngineError>
where
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let pure_greedy = sampler.is_none();
    let configured_k = cfg.draft_k.clamp(1, MTP_MAX_DRAFT_K);
    let mut cur_pos = start_pos;
    let mut pending_verify_toks = [0i32; 8];
    let mut pending_verify_len = 0usize;
    let (mut batch, mut draft_dists) = ([0i32; 8], [DraftDist::default(); 8]);
    let (mut verify_topk_vals, mut verify_topk_ids) =
        ([0.0f32; 8 * GPU_VERIFY_TOPK], [0i32; 8 * GPU_VERIFY_TOPK]);
    let mut draft_recent_tokens = Vec::new();
    let t_dec0 = Instant::now();
    let mut yielded = None;

    while generated.len() < max_new_tokens {
        if should_yield() {
            mtp.reset_context(cur_pos);
            if let Some(pool) = model.kv_pool.as_mut() {
                pool.truncate_to_tokens(0, cur_pos);
            }
            yielded = Some((cur_tok, cur_pos));
            break;
        }

        let rem = max_new_tokens - generated.len();
        let step0_slots = pending_verify_len.max(1);
        let max_k_by_ctx = model.max_ctx.saturating_sub(cur_pos + 1);
        let max_k_by_mtp = mtp.remaining_ctx().saturating_sub(step0_slots) + 1;
        let target_k = if mtp.remaining_ctx() >= step0_slots && rem >= 2 && max_k_by_ctx >= 1 {
            configured_k
                .min(rem - 1)
                .min(max_k_by_ctx)
                .min(max_k_by_mtp)
        } else {
            0
        };
        let can_spec = target_k >= 1 && (pending_verify_len > 0 || mtp.has_pending_hc());

        if !can_spec {
            let tv0 = Instant::now();
            let (argmax_tok, logits_opt) =
                forward_single_token(model, cur_tok, cur_pos, true, !pure_greedy, true, false)?;
            stats.verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
            let next_tok = match (sampler.as_deref_mut(), logits_opt) {
                (Some(smp), Some(mut logits)) => smp.sample(&mut logits, recent_tokens),
                _ => argmax_tok,
            };
            mtp.save_last_target_hc(model, 0)?;
            pending_verify_len = 0;
            push_spec_tok(
                generated,
                lookup,
                chain_lookup,
                false,
                false,
                recent_tokens,
                !pure_greedy,
                next_tok,
            );
            mtp.observe_target_tokens(&[next_tok]);
            (cur_tok, cur_pos) = (next_tok, cur_pos + 1);
            stats.verify_rounds += 1;
            stats.total_emitted += 1;
            if track_step_metrics {
                model.step_tracker.record_accept_len(0);
            }
            if !on_batch(&[next_tok]) {
                stats.cancelled = true;
                break;
            }
            if track_step_metrics {
                model.step_tracker.mark_step_emitted();
            }
            if eos_id >= 0 && next_tok == eos_id {
                break;
            }
            continue;
        }

        // 1. MTP k=1..=3 draft steps:
        //    Step j=0 feeds committed tokens + Target `x_hc` -> `mtp_hc_0` & `draft_1`.
        //    Steps j=1..target_k feed `mtp_hc_{j-1}` + `emb(draft_j)` -> `mtp_hc_j` & `draft_{j+1}`.
        let td0 = Instant::now();
        if !pure_greedy {
            draft_recent_tokens.clear();
            if sampling.penalty_window > 0 && !recent_tokens.is_empty() {
                let start = recent_tokens.len().saturating_sub(sampling.penalty_window);
                draft_recent_tokens.extend_from_slice(&recent_tokens[start..]);
            }
        }
        let draft_out0 = if pending_verify_len > 0 {
            let hc_addr = model.ws.x_hc.addr;
            mtp.draft_from_verify_hc(
                model,
                &pending_verify_toks[..pending_verify_len],
                hc_addr,
                pure_greedy,
            )?
        } else {
            mtp.draft_from_pending_hc(model, cur_tok, pure_greedy)?
        };
        pending_verify_len = 0;
        // All MTP KV slots written by step j=0 come from committed Target hidden states.
        // Speculative slots written by j>=1 are rolled back after drafting so the next round
        // overwrites them with exact Target hidden states for the accepted prefix.
        let committed_mtp_kv_len = mtp.kv_len();

        batch[0] = cur_tok;
        let mut first_out = Some(draft_out0);
        let mut actual_k = 0usize;
        for step in 0..target_k {
            let out = if let Some(out0) = first_out.take() {
                out0
            } else {
                let prev_tok = batch[step];
                if !mtp.is_valid_draft_token(prev_tok) || (eos_id >= 0 && prev_tok == eos_id) {
                    break;
                }
                mtp.draft_step_from_self_hc(model, prev_tok, pure_greedy)?
            };
            let draft_tok = match out {
                MtpDraftOutput::Greedy(tok) => tok,
                MtpDraftOutput::TopK64(topk) => {
                    let (vals, ids) = *topk;
                    let smp = sampler.as_deref_mut().ok_or_else(|| {
                        EngineError::Runtime("TopK64 draft requested without sampler".into())
                    })?;
                    let dist = smp.build_draft_dist_from_topk(&vals, &ids, &draft_recent_tokens);
                    let tok = smp.sample_from_draft_dist(&dist);
                    draft_dists[step] = dist;
                    if sampling.penalty_window > 0 {
                        draft_recent_tokens.push(tok);
                    }
                    tok
                }
            };
            batch[step + 1] = draft_tok;
            actual_k = step + 1;
        }
        mtp.truncate_kv(committed_mtp_kv_len);
        stats.draft_ms += td0.elapsed().as_secs_f64() * 1000.0;
        if track_step_metrics {
            model.step_tracker.record_draft_pass();
        }

        // 2. Target M = actual_k + 1 verification (`[cur_tok, draft_1, ..., draft_k]`).
        let verify_m = actual_k + 1;
        let tv0 = Instant::now();
        if pure_greedy {
            let mut argmax_ids = [0i32; 8];
            verify_batch_argmax(
                model,
                vws,
                &batch[..verify_m],
                cur_pos,
                &mut argmax_ids[..verify_m],
            )?;
            for (i, &id) in argmax_ids[..verify_m].iter().enumerate() {
                verify_topk_ids[i * GPU_VERIFY_TOPK] = id;
            }
        } else {
            verify_batch_topk64(
                model,
                vws,
                &batch[..verify_m],
                cur_pos,
                &mut verify_topk_vals,
                &mut verify_topk_ids,
            )?;
        }
        stats.verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

        // 3. Lossless greedy / stochastic rejection sampling.
        let gen_before = generated.len();
        let (accepted, _all_accepted, hit_eos, next_cur_tok) = verify_draft_round(
            actual_k,
            &batch,
            &verify_topk_vals,
            &verify_topk_ids,
            &draft_dists,
            sampler.as_deref_mut(),
            lookup,
            chain_lookup,
            false,
            false,
            recent_tokens,
            generated,
            max_new_tokens,
            eos_id,
            cur_tok,
        );
        cur_tok = next_cur_tok;
        let emitted = generated.len() - gen_before;
        mtp.observe_target_tokens(&generated[gen_before..]);
        cur_pos += emitted;
        if emitted > 0 {
            let tc0 = Instant::now();
            commit_verify(model, vws, emitted)?;
            let commit_el = tc0.elapsed();
            if track_step_metrics {
                model.step_tracker.record_commit(commit_el);
            }
            stats.verify_ms += commit_el.as_secs_f64() * 1000.0;
            pending_verify_len = emitted.min(pending_verify_toks.len());
            pending_verify_toks[..pending_verify_len]
                .copy_from_slice(&generated[gen_before..gen_before + pending_verify_len]);
        }

        stats.verify_rounds += 1;
        stats.total_draft_proposed += actual_k;
        stats.total_draft_accepted += accepted;
        stats.total_emitted += emitted;
        stats.k_choice_counts[actual_k.min(stats.k_choice_counts.len() - 1)] += 1;
        if track_step_metrics {
            model.step_tracker.record_accept_len(accepted);
        }
        if emitted > 0 {
            if !on_batch(&generated[gen_before..]) {
                stats.cancelled = true;
                break;
            }
            if track_step_metrics {
                model.step_tracker.mark_step_emitted();
            }
        }
        if hit_eos {
            break;
        }
    }
    vws.wait_pending_promo(model)?;
    stats.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;
    Ok(yielded)
}

fn run_dflash2_decode_loop_interruptible<F, Y>(
    dflash2: &mut DFlash2Runner,
    vws: &mut VerifyWorkspace,
    cfg: SpecDecodeConfig,
    lookup: &mut PromptLookupIndex,
    chain_lookup: &mut ChainLookupIndex,
    adaptive_ctrl: &mut AdaptiveKController,
    model: &mut LoadedModel,
    mut cur_tok: i32,
    start_pos: usize,
    max_new_tokens: usize,
    eos_id: i32,
    sampling: &SamplingParams,
    mut sampler: Option<&mut TokenSampler>,
    generated: &mut Vec<i32>,
    recent_tokens: &mut Vec<i32>,
    track_step_metrics: bool,
    on_batch: &mut F,
    stats: &mut SpeculativeStats,
    should_yield: &mut Y,
) -> Result<Option<(i32, usize)>, EngineError>
where
    F: FnMut(&[i32]) -> bool,
    Y: FnMut() -> bool,
{
    let (pure_greedy, use_chain) = (
        sampler.is_none(),
        cfg.use_prompt_lookup && cfg.lookup_chain > 0,
    );
    let (mut cur_pos, mut lookup_cooldown, mut survival_cutoff) =
        (start_pos, 0usize, cfg.draft_conf);
    let max_draft_k = cfg.draft_k.min(dflash2.block_size() - 1);
    let (mut batch, mut step_probs, mut draft_dists) =
        ([0i32; 8], [0.0f32; 8], [DraftDist::default(); 8]);
    let mut draft_dists_pol: [DraftDistribution; 8] =
        core::array::from_fn(|_| DraftDistribution::default());
    let (mut verify_topk_vals, mut verify_topk_ids) =
        ([0.0f32; 8 * GPU_VERIFY_TOPK], [0i32; 8 * GPU_VERIFY_TOPK]);
    let mut draft_recent_tokens = Vec::new();
    let t_dec0 = Instant::now();
    let mut yielded = None;

    while generated.len() < max_new_tokens {
        if should_yield() {
            dflash2.reset_context();
            if let Some(pool) = model.kv_pool.as_mut() {
                pool.truncate_to_tokens(0, cur_pos);
            }
            yielded = Some((cur_tok, cur_pos));
            break;
        }
        let max_ctx_k = clamp_spec_max_k(
            model.max_ctx,
            dflash2.max_ctx(),
            dflash2.block_size(),
            cur_pos,
        );
        if max_ctx_k < 1 {
            let tv0 = Instant::now();
            let (next_tok, _) =
                forward_single_token(model, cur_tok, cur_pos, true, false, true, false)?;
            stats.verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
            push_spec_tok(
                generated,
                lookup,
                chain_lookup,
                cfg.use_prompt_lookup,
                use_chain,
                recent_tokens,
                !pure_greedy,
                next_tok,
            );
            (cur_tok, cur_pos) = (next_tok, cur_pos + 1);
            stats.verify_rounds += 1;
            stats.total_emitted += 1;
            if track_step_metrics {
                model.step_tracker.record_accept_len(0);
            }
            if !on_batch(&[next_tok]) {
                stats.cancelled = true;
                break;
            }
            if track_step_metrics {
                model.step_tracker.mark_step_emitted();
            }
            if eos_id >= 0 && next_tok == eos_id {
                break;
            }
            continue;
        }

        let max_rem = (max_new_tokens - generated.len()).min(max_ctx_k);
        let (mut k, mut planned_k, mut used_lookup, mut round_draft_ms) =
            (0usize, 0usize, false, 0.0);
        if cfg.use_prompt_lookup && lookup_cooldown == 0 {
            let tl0 = Instant::now();
            let k_lookup = lookup.match_draft(max_draft_k, max_rem, &mut batch[1..]);
            stats.draft_ms += tl0.elapsed().as_secs_f64() * 1000.0;
            if k_lookup >= 2 {
                (k, batch[0], used_lookup) = (k_lookup, cur_tok, true);
                if !pure_greedy {
                    for (i, dist) in draft_dists[..k].iter_mut().enumerate() {
                        *dist = DraftDist::point_mass(batch[i + 1]);
                    }
                }
            }
        }
        if !used_lookup {
            planned_k = adaptive_ctrl.select_k(max_rem);
            (k, batch[0]) = (planned_k, cur_tok);
            let td0 = Instant::now();
            let need_probs = pure_greedy && survival_cutoff > 0.0;
            draft_step_for_model(
                dflash2,
                model,
                cur_tok,
                cur_pos,
                k,
                &mut batch[1..],
                need_probs.then_some(&mut step_probs[..k]),
                pure_greedy,
            )?;
            if track_step_metrics {
                model.step_tracker.record_draft_pass();
            }
            k = finish_draft_and_chain(
                dflash2,
                chain_lookup,
                sampler.as_deref_mut(),
                cur_tok,
                k,
                max_rem,
                cfg.lookup_chain,
                use_chain,
                survival_cutoff,
                sampling.penalty_window,
                recent_tokens,
                &mut draft_recent_tokens,
                &step_probs,
                &mut batch,
                &mut draft_dists_pol,
                &mut draft_dists,
            );
            round_draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
            stats.draft_ms += round_draft_ms;
        }

        let tv0 = Instant::now();
        verify_batch_topk64(
            model,
            vws,
            &batch[..=k],
            cur_pos,
            &mut verify_topk_vals,
            &mut verify_topk_ids,
        )?;
        let mut round_verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
        stats.verify_ms += round_verify_ms;

        let (gen_before, pos_before) = (generated.len(), cur_pos);
        let (accepted, all_accepted, hit_eos, next_cur_tok) = verify_draft_round(
            k,
            &batch,
            &verify_topk_vals,
            &verify_topk_ids,
            &draft_dists,
            sampler.as_deref_mut(),
            lookup,
            chain_lookup,
            cfg.use_prompt_lookup,
            use_chain,
            recent_tokens,
            generated,
            max_new_tokens,
            eos_id,
            cur_tok,
        );
        cur_tok = next_cur_tok;
        let emitted = generated.len() - gen_before;
        cur_pos += emitted;
        if emitted > 0 {
            let tc0 = Instant::now();
            commit_verify(model, vws, emitted)?;
            let commit_el = tc0.elapsed();
            if track_step_metrics {
                model.step_tracker.record_commit(commit_el);
            }
            let commit_ms = commit_el.as_secs_f64() * 1000.0;
            round_verify_ms += commit_ms;
            stats.verify_ms += commit_ms;

            let td0 = Instant::now();
            let aux_addr = vws.d_aux_hidden_addr();
            let list = model.runtime.compute()?;
            dflash2.append_context_aux(&model.catalog, list, aux_addr, emitted, pos_before)?;
            let aux_ms = td0.elapsed().as_secs_f64() * 1000.0;
            round_draft_ms += aux_ms;
            stats.draft_ms += aux_ms;
        }

        if used_lookup {
            stats.lookup_rounds += 1;
            stats.lookup_accepted += accepted;
            if accepted == 0 {
                lookup_cooldown = 2;
            }
            adaptive_ctrl.observe_lookup_round(accepted);
        } else {
            lookup_cooldown = lookup_cooldown.saturating_sub(1);
            adaptive_ctrl.observe_neural_round_budgeted(
                planned_k as i32,
                k as i32,
                accepted as i32,
                round_draft_ms,
                round_verify_ms,
                all_accepted,
            );
            survival_cutoff = dflash2_survival_cutoff(adaptive_ctrl, planned_k, cfg.draft_conf);
        }
        stats.verify_rounds += 1;
        stats.total_draft_proposed += k;
        stats.total_draft_accepted += accepted;
        stats.total_emitted += emitted;
        if track_step_metrics {
            model.step_tracker.record_accept_len(accepted);
        }
        if emitted > 0 {
            if !on_batch(&generated[gen_before..]) {
                stats.cancelled = true;
                break;
            }
            if track_step_metrics {
                model.step_tracker.mark_step_emitted();
            }
        }
        if hit_eos {
            break;
        }
    }
    vws.wait_pending_promo(model)?;
    stats.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;
    let ctrl_counts = adaptive_ctrl.k_choice_counts();
    for (dst, &src) in stats.k_choice_counts.iter_mut().zip(ctrl_counts.iter()) {
        *dst += src;
    }
    Ok(yielded)
}
