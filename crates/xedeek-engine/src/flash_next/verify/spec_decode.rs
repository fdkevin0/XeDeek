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

#[inline]
fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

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

fn copy_recent_window(dst: &mut Vec<i32>, src: &[i32], window: usize) {
    dst.clear();
    if window > 0 && !src.is_empty() {
        dst.extend_from_slice(&src[src.len().saturating_sub(window)..]);
    }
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
    /// Loads `draft_dir` into `model`'s `L0Context` (auto-detecting Qwen4 MTP vs DFlash2).
    pub fn new(
        model: &mut LoadedModel,
        draft_dir: impl AsRef<Path>,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let path = draft_dir.as_ref();
        let (backend, norm_cfg, ak_cfg) = if dir_has_embedded_mtp(path) {
            let mtp = Qwen4MtpRunner::load_for_model(model, path, model.max_ctx)?;
            // Map DFlash2's default `draft_k == 5` to MTP's zero-copy M=2 fast path (`k = 1`).
            let dk = if (1..=MTP_MAX_DRAFT_K).contains(&cfg.draft_k) {
                cfg.draft_k
            } else if cfg.draft_k == SpecDecodeConfig::default().draft_k {
                1
            } else {
                let k = cfg.draft_k;
                return Err(EngineError::InvalidInput(format!(
                    "Qwen4 MTP requires 1<=draft_k<={MTP_MAX_DRAFT_K} (got {k})"
                )));
            };
            let mc = SpecDecodeConfig {
                draft_k: dk,
                adaptive_k: AdaptiveKMode::Off,
                draft_conf: 0.0,
                lookup_chain: 0,
                use_prompt_lookup: false,
            };
            let ak = make_adaptive_k_config(AdaptiveKMode::Off, dk, dk + 1);
            (SpeculativeBackend::Qwen4Mtp(Box::new(mtp)), mc, ak)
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
            let ak = make_adaptive_k_config(cfg.adaptive_k, cfg.draft_k, df2.block_size());
            let dc = SpecDecodeConfig {
                draft_conf: cfg.draft_conf.clamp(0.0, 1.0),
                lookup_chain: cfg.lookup_chain.min(7),
                ..cfg
            };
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

        let greedy = sampling.is_pure_greedy();
        let mut smp = (!greedy).then(|| TokenSampler::new(sampling.clone()));
        let mut recent = Vec::new();
        if !greedy && sampling.penalty_window > 0 {
            recent.reserve(prompt_ids.len().min(sampling.penalty_window) + max_new_tokens);
            copy_recent_window(&mut recent, prompt_ids, sampling.penalty_window);
        }

        let tp0 = Instant::now();
        if max_new_tokens == 1 {
            let (argmax, l_opt) = prefill_tokens(model, prompt_ids, 0, true, !greedy)?;
            stats.prefill_ms = ms_since(tp0);
            let tok = match (smp.as_mut(), l_opt) {
                (Some(s), Some(mut l)) => s.sample(&mut l, &recent),
                _ => argmax,
            };
            stats.cancelled = !on_batch(&[tok]);
            stats.total_emitted = 1;
            return Ok((vec![tok], stats));
        }

        let mut cur = match &mut self.backend {
            SpeculativeBackend::DFlash2(d) => {
                prefill_prompt_with_aux(model, &mut self.vws, d, prompt_ids, 0)?
            }
            SpeculativeBackend::Qwen4Mtp(m) => {
                prefill_prompt_with_mtp(model, &mut self.vws, m, prompt_ids, 0)?
            }
        };
        stats.prefill_ms = ms_since(tp0);
        if let Some(s) = smp.as_mut() {
            let tl = if prompt_ids.len() > 128 {
                64
            } else {
                prompt_ids.len()
            };
            cur = sample_tail_from_vws(&self.vws, tl, s, &mut recent)?;
        }

        let mut gen = Vec::with_capacity(max_new_tokens);
        let ul = self.cfg.use_prompt_lookup;
        let uc = ul && self.cfg.lookup_chain > 0;
        for &t in prompt_ids {
            if ul {
                self.lookup.push(t);
            }
            if uc {
                self.chain_lookup.push(t);
            }
        }
        let (lu, ch) = (&mut self.lookup, &mut self.chain_lookup);
        push_spec_tok(&mut gen, lu, ch, ul, uc, &mut recent, false, cur);
        let ok = on_batch(&[cur]);
        if !ok || (eos_id >= 0 && cur == eos_id) {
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
            eos_id,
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
        mut cur_tok: i32,
        start_pos: usize,
        max_new_tokens: usize,
        eos_id: i32,
        sampling: &SamplingParams,
        mut sampler: Option<&mut TokenSampler>,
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
        let greedy = sampler.is_none();
        let is_mtp = self.is_mtp();
        let ul = !is_mtp && self.cfg.use_prompt_lookup;
        let uc = ul && self.cfg.lookup_chain > 0;
        let mtp_k = self.cfg.draft_k.clamp(1, MTP_MAX_DRAFT_K);

        let mut pos = start_pos;
        let mut yielded = None;
        let mut pend_toks = [0i32; 8];
        let mut pend_len = 0usize;
        let mut lu_cool = 0usize;
        let mut cutoff = self.cfg.draft_conf;
        let mut batch = [0i32; 8];
        let mut step_probs = [0.0f32; 8];
        let mut ddists = [DraftDist::default(); 8];
        let mut pdists: [DraftDistribution; 8] =
            core::array::from_fn(|_| DraftDistribution::default());
        let mut v_vals = [0.0f32; 8 * GPU_VERIFY_TOPK];
        let mut v_ids = [0i32; 8 * GPU_VERIFY_TOPK];
        let mut draft_rec = Vec::new();
        let t_dec0 = Instant::now();

        while generated.len() < max_new_tokens {
            if should_yield() {
                self.reset_draft_context(pos);
                if let Some(pool) = model.kv_pool.as_mut() {
                    pool.truncate_to_tokens(0, pos);
                }
                yielded = Some((cur_tok, pos));
                break;
            }

            let rem = max_new_tokens - generated.len();
            let draft_round = match &mut self.backend {
                SpeculativeBackend::Qwen4Mtp(mtp) => {
                    let s0 = pend_len.max(1);
                    let ctx_k = model.max_ctx.saturating_sub(pos + 1);
                    let m_rem = mtp.remaining_ctx();
                    let tk = if m_rem >= s0 && rem >= 2 && ctx_k >= 1 {
                        mtp_k
                            .min(rem - 1)
                            .min(ctx_k)
                            .min(m_rem.saturating_sub(s0) + 1)
                    } else {
                        0
                    };
                    if tk == 0 || (pend_len == 0 && !mtp.has_pending_hc()) {
                        None
                    } else {
                        let td0 = Instant::now();
                        if !greedy {
                            copy_recent_window(&mut draft_rec, recent, sampling.penalty_window);
                        }
                        let mut first = Some(if pend_len > 0 {
                            let hc = model.ws.x_hc.addr;
                            mtp.draft_from_verify_hc(model, &pend_toks[..pend_len], hc, greedy)?
                        } else {
                            mtp.draft_from_pending_hc(model, cur_tok, greedy)?
                        });
                        pend_len = 0;
                        let committed_kv = mtp.kv_len();
                        batch[0] = cur_tok;
                        let mut ak = 0usize;
                        for step in 0..tk {
                            let out = if let Some(o0) = first.take() {
                                o0
                            } else {
                                let prev = batch[step];
                                if !mtp.is_valid_draft_token(prev)
                                    || (eos_id >= 0 && prev == eos_id)
                                {
                                    break;
                                }
                                mtp.draft_step_from_self_hc(model, prev, greedy)?
                            };
                            batch[step + 1] = match out {
                                MtpDraftOutput::Greedy(tok) => tok,
                                MtpDraftOutput::TopK64(topk) => {
                                    let (vals, ids) = *topk;
                                    let s = sampler.as_deref_mut().ok_or_else(|| {
                                        EngineError::Runtime("TopK64 draft without sampler".into())
                                    })?;
                                    let dist =
                                        s.build_draft_dist_from_topk(&vals, &ids, &draft_rec);
                                    let tok = s.sample_from_draft_dist(&dist);
                                    ddists[step] = dist;
                                    if sampling.penalty_window > 0 {
                                        draft_rec.push(tok);
                                    }
                                    tok
                                }
                            };
                            ak = step + 1;
                        }
                        mtp.truncate_kv(committed_kv);
                        let dt = ms_since(td0);
                        stats.draft_ms += dt;
                        if track_metrics {
                            model.step_tracker.record_draft_pass();
                        }
                        Some((ak, 0usize, false, dt))
                    }
                }
                SpeculativeBackend::DFlash2(df2) => {
                    let ctx_k =
                        clamp_spec_max_k(model.max_ctx, df2.max_ctx(), df2.block_size(), pos);
                    if ctx_k < 1 {
                        None
                    } else {
                        let max_rem = rem.min(ctx_k);
                        let max_dk = self.cfg.draft_k.min(df2.block_size() - 1);
                        let mut hit = None;
                        if self.cfg.use_prompt_lookup && lu_cool == 0 {
                            let tl0 = Instant::now();
                            let k_lu = self.lookup.match_draft(max_dk, max_rem, &mut batch[1..]);
                            stats.draft_ms += ms_since(tl0);
                            if k_lu >= 2 {
                                batch[0] = cur_tok;
                                if !greedy {
                                    for (i, d) in ddists[..k_lu].iter_mut().enumerate() {
                                        *d = DraftDist::point_mass(batch[i + 1]);
                                    }
                                }
                                hit = Some((k_lu, 0usize, true, 0.0));
                            }
                        }
                        if hit.is_some() {
                            hit
                        } else {
                            let pk = self.adaptive_ctrl.select_k(max_rem);
                            batch[0] = cur_tok;
                            let td0 = Instant::now();
                            let p = (greedy && cutoff > 0.0).then_some(&mut step_probs[..pk]);
                            draft_step_for_model(
                                df2,
                                model,
                                cur_tok,
                                pos,
                                pk,
                                &mut batch[1..],
                                p,
                                greedy,
                            )?;
                            if track_metrics {
                                model.step_tracker.record_draft_pass();
                            }
                            let (ch, smp) = (&mut self.chain_lookup, sampler.as_deref_mut());
                            let lc = self.cfg.lookup_chain;
                            let pw = sampling.penalty_window;
                            let k = finish_draft_and_chain(
                                df2,
                                ch,
                                smp,
                                cur_tok,
                                pk,
                                max_rem,
                                lc,
                                uc,
                                cutoff,
                                pw,
                                recent,
                                &mut draft_rec,
                                &step_probs,
                                &mut batch,
                                &mut pdists,
                                &mut ddists,
                            );
                            let dt = ms_since(td0);
                            stats.draft_ms += dt;
                            Some((k, pk, false, dt))
                        }
                    }
                }
            };

            let gen0 = generated.len();
            let (accepted, hit_eos) = if let Some((k, pk, used_lu, mut d_ms)) = draft_round {
                let vm = k + 1;
                let tv0 = Instant::now();
                if is_mtp && greedy {
                    let mut am = [0i32; 8];
                    verify_batch_argmax(model, &mut self.vws, &batch[..vm], pos, &mut am[..vm])?;
                    for (i, &id) in am[..vm].iter().enumerate() {
                        v_ids[i * GPU_VERIFY_TOPK] = id;
                    }
                } else {
                    let vws = &mut self.vws;
                    verify_batch_topk64(model, vws, &batch[..vm], pos, &mut v_vals, &mut v_ids)?;
                }
                let mut v_ms = ms_since(tv0);
                stats.verify_ms += v_ms;

                let pos0 = pos;
                let (lu, ch, smp) = (
                    &mut self.lookup,
                    &mut self.chain_lookup,
                    sampler.as_deref_mut(),
                );
                let (acc, all_acc, hit_eos, next_tok) = verify_draft_round(
                    k,
                    &batch,
                    &v_vals,
                    &v_ids,
                    &ddists,
                    smp,
                    lu,
                    ch,
                    ul,
                    uc,
                    recent,
                    generated,
                    max_new_tokens,
                    eos_id,
                    cur_tok,
                );
                cur_tok = next_tok;
                let emitted = generated.len() - gen0;
                pos += emitted;
                if emitted > 0 {
                    let tc0 = Instant::now();
                    commit_verify(model, &mut self.vws, emitted)?;
                    let el = tc0.elapsed();
                    if track_metrics {
                        model.step_tracker.record_commit(el);
                    }
                    let cms = el.as_secs_f64() * 1000.0;
                    v_ms += cms;
                    stats.verify_ms += cms;
                }
                match &mut self.backend {
                    SpeculativeBackend::Qwen4Mtp(mtp) => {
                        mtp.observe_target_tokens(&generated[gen0..]);
                        if emitted > 0 {
                            pend_len = emitted.min(pend_toks.len());
                            pend_toks[..pend_len]
                                .copy_from_slice(&generated[gen0..gen0 + pend_len]);
                        }
                        stats.k_choice_counts[k.min(stats.k_choice_counts.len() - 1)] += 1;
                    }
                    SpeculativeBackend::DFlash2(df2) => {
                        if emitted > 0 {
                            let td0 = Instant::now();
                            let list = model.runtime.compute()?;
                            let aux = self.vws.d_aux_hidden_addr();
                            df2.append_context_aux(&model.catalog, list, aux, emitted, pos0)?;
                            let ams = ms_since(td0);
                            d_ms += ams;
                            stats.draft_ms += ams;
                        }
                        if used_lu {
                            stats.lookup_rounds += 1;
                            stats.lookup_accepted += acc;
                            if acc == 0 {
                                lu_cool = 2;
                            }
                            self.adaptive_ctrl.observe_lookup_round(acc);
                        } else {
                            lu_cool = lu_cool.saturating_sub(1);
                            let ac = &mut self.adaptive_ctrl;
                            ac.observe_neural_round_budgeted(
                                pk as i32, k as i32, acc as i32, d_ms, v_ms, all_acc,
                            );
                            cutoff = dflash2_survival_cutoff(ac, pk, self.cfg.draft_conf);
                        }
                    }
                }
                stats.total_draft_proposed += k;
                stats.total_draft_accepted += acc;
                (acc, hit_eos)
            } else {
                let tv0 = Instant::now();
                // Drain any in-flight VerifyCopy EPLB promotion before M=1 decode touches slot tables or staging.
                self.vws.wait_pending_promo(model)?;
                let wl = is_mtp && !greedy;
                let (am, l_opt) = forward_single_token(model, cur_tok, pos, true, wl, true, false)?;
                stats.verify_ms += ms_since(tv0);
                let next = match (wl, sampler.as_deref_mut(), l_opt) {
                    (true, Some(s), Some(mut l)) => s.sample(&mut l, recent),
                    _ => am,
                };
                if let SpeculativeBackend::Qwen4Mtp(mtp) = &mut self.backend {
                    mtp.save_last_target_hc(model, 0)?;
                    pend_len = 0;
                    mtp.observe_target_tokens(&[next]);
                }
                let (lu, ch) = (&mut self.lookup, &mut self.chain_lookup);
                push_spec_tok(generated, lu, ch, ul, uc, recent, !greedy, next);
                cur_tok = next;
                pos += 1;
                (0, eos_id >= 0 && next == eos_id)
            };

            let emitted = generated.len() - gen0;
            stats.verify_rounds += 1;
            stats.total_emitted += emitted;
            if track_metrics {
                model.step_tracker.record_accept_len(accepted);
            }
            if emitted > 0 {
                if !on_batch(&generated[gen0..]) {
                    stats.cancelled = true;
                    break;
                }
                if track_metrics {
                    model.step_tracker.mark_step_emitted();
                }
            }
            if hit_eos {
                break;
            }
        }

        self.vws.wait_pending_promo(model)?;
        stats.decode_ms += ms_since(t_dec0);
        if !is_mtp {
            let src = self.adaptive_ctrl.k_choice_counts();
            for (dst, &s) in stats.k_choice_counts.iter_mut().zip(src) {
                *dst += s;
            }
        }
        Ok(yielded)
    }
}
