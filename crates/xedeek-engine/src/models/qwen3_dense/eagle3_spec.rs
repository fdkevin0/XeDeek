//! Lossless linear-chain EAGLE-3 speculative decoding loop (`k = 1..7`) with
//! synchronized L2 radix prefix caching, `PromptLookupIndex`, `ChainLookupIndex`,
//! `AdaptiveKController`, and greedy + stochastic Leviathan verification.

use std::path::Path;
use std::time::Instant;

use crate::kv::KV_PAGE_TOKENS;
use crate::policy::{
    dflash2_step_concentration, topk_softmax_prob, topk_token_unary_prob, AdaptiveKConfig,
    AdaptiveKController, ChainLookupIndex, PromptLookupIndex,
};
use xedeek_runtime::api::GenerateRequest;

use crate::causal_target::{CustomSpecOutput, SpecDecodeConfig, SpeculativeStats};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::qwen3_dense::eagle3::{
    DraftTopkOut, Eagle3Drafter, Eagle3Exec, Eagle3LoadSpec, NvmeBoundaryRestore,
    EAGLE_AUX_QUEUE_CAP, EAGLE_CHUNK_M,
};
use crate::qwen3_dense::loader::DenseLoaded;
use crate::spec_driver::{
    copy_recent_window, initial_recent, new_sampler, run_spec_loop, sample_or_argmax,
    CommitAccounting, DraftRoundCtx, DraftedBurst, RoundPolicy, RoundReport, SpecIndexes,
    SpecLoopState, SpecRoundSummary, SpecSession, VerifyCommit,
};
use crate::EngineError;

struct Eagle3SpecState<'a> {
    eagle: &'a mut Eagle3Drafter,
    aux_layers: &'a [u32],
    max_ctx: usize,
    max_draft_k: usize,
    penalty_window: usize,
    adaptive: AdaptiveKController,
    policy: RoundPolicy,
    eagle_kv_pos: usize,
    aux_in_queue: usize,
    history: Vec<i32>,
    dvals: [f32; LM_VERIFY_TOPK],
    dids: [i32; LM_VERIFY_TOPK],
    draft_recent: Vec<i32>,
    last_aux_addr: u64,
}

impl<'a> Eagle3SpecState<'a> {
    fn new(
        eagle: &'a mut Eagle3Drafter,
        aux_layers: &'a [u32],
        cfg: &SpecDecodeConfig,
        (max_ctx, penalty_window, eagle_kv_pos): (usize, usize, usize),
        history: Vec<i32>,
    ) -> Self {
        Self {
            eagle,
            aux_layers,
            max_ctx,
            max_draft_k: cfg.draft_k.min(7),
            penalty_window,
            adaptive: AdaptiveKController::new(AdaptiveKConfig::for_draft_k(
                cfg.adaptive_k,
                cfg.draft_k,
                8,
            )),
            policy: RoundPolicy::new(cfg.draft_conf.clamp(0.0, 1.0)),
            eagle_kv_pos,
            aux_in_queue: 1,
            history,
            dvals: [0.0f32; LM_VERIFY_TOPK],
            dids: [0i32; LM_VERIFY_TOPK],
            draft_recent: Vec::new(),
            last_aux_addr: 0,
        }
    }

    fn k_choice_counts(&self) -> [u64; 9] {
        *self.adaptive.k_choice_counts()
    }
}

struct Eagle3PrefillResult {
    cur_tok: i32,
    logits_opt: Option<Vec<f32>>,
    cached_tokens: usize,
    restore_ms: f64,
    prefill_ms: f64,
}

fn pick_eagle3_draft_token(
    st: &mut Eagle3SpecState<'_>,
    ctx: &mut DraftRoundCtx<'_, '_, '_>,
    step: usize,
    survival: &mut f32,
) -> bool {
    let (win, cutoff) = (st.penalty_window, st.policy.cutoff());
    if let Some(smp) = ctx.sampler.as_deref_mut() {
        let dist = smp.build_draft_dist_from_topk(&st.dvals, &st.dids, &st.draft_recent);
        if step >= 1
            && cutoff > 0.0
            && *survival * dflash2_step_concentration(&st.dvals, &st.dids, &dist) < cutoff
        {
            return false;
        }
        let d_tok = smp.sample_from_draft_dist(&dist);
        ctx.ddists[step] = dist;
        ctx.batch[step + 1] = d_tok;
        if win > 0 {
            st.draft_recent.push(d_tok);
        }
        if cutoff > 0.0 {
            *survival *= topk_token_unary_prob(&st.dvals, &st.dids, d_tok).clamp(0.0, 1.0);
        }
    } else {
        if step >= 1 && cutoff > 0.0 {
            let p0 = topk_softmax_prob(&st.dvals, 0);
            if *survival * p0 < cutoff {
                return false;
            }
            *survival *= p0;
        } else if cutoff > 0.0 {
            *survival *= topk_softmax_prob(&st.dvals, 0);
        }
        ctx.batch[step + 1] = st.dids[0];
    }
    true
}

impl DenseLoaded {
    fn flush_eagle_queue_if_needed(
        &mut self,
        st: &mut Eagle3SpecState<'_>,
    ) -> Result<(), EngineError> {
        if st.aux_in_queue <= 8 {
            return Ok(());
        }
        let flush_n = st.aux_in_queue - 1;
        let mut exec = Eagle3Exec {
            embed_mmap: &self.embed_tokens_f16,
            catalog: &self.catalog,
            list: self.runtime.compute()?,
        };
        st.eagle.flush_aux_queue(
            &mut exec,
            &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + flush_n],
            st.eagle_kv_pos,
            true,
        )?;
        st.eagle_kv_pos += flush_n;
        st.aux_in_queue = 1;
        Ok(())
    }

    fn eagle3_draft_round(
        &mut self,
        st: &mut Eagle3SpecState<'_>,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let max_k = 7.min(st.max_ctx.saturating_sub(ctx.cur_pos + 1));
        if max_k < 1 {
            return Ok(None);
        }
        let greedy = ctx.sampler.is_none();
        let max_rem = ctx.rem_gen.min(max_k);
        if st.policy.lookup_ready() {
            let k = ctx.idx.lookup_draft(
                st.max_draft_k,
                max_rem,
                ctx.cur_tok,
                ctx.batch,
                ctx.ddists,
                greedy,
            );
            if k > 0 {
                return Ok(Some(DraftedBurst {
                    k,
                    planned_k: k,
                    used_lookup: true,
                }));
            }
        }

        self.flush_eagle_queue_if_needed(st)?;
        let n_pending = ctx.cur_pos - st.eagle_kv_pos;
        let k_plan = st.adaptive.select_k(max_rem);
        ctx.batch[0] = ctx.cur_tok;
        copy_recent_window(&mut st.draft_recent, ctx.recent, st.penalty_window);
        let (mut survival, mut actual_k) = (1.0f32, 0usize);
        for s in 0..k_plan {
            let mut exec = Eagle3Exec {
                embed_mmap: &self.embed_tokens_f16,
                catalog: &self.catalog,
                list: self.runtime.compute()?,
            };
            let mut out = DraftTopkOut {
                vals: &mut st.dvals,
                ids: &mut st.dids,
            };
            if s == 0 {
                st.eagle.draft_step_from_queue(
                    &mut exec,
                    &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + n_pending],
                    st.eagle_kv_pos,
                    k_plan > 1,
                    &mut out,
                )?;
                st.eagle_kv_pos += n_pending;
                st.aux_in_queue = 0;
            } else {
                st.eagle.draft_step_next(
                    &mut exec,
                    ctx.batch[s],
                    ctx.cur_pos + s - 1,
                    s + 1 < k_plan,
                    &mut out,
                )?;
            }
            if !pick_eagle3_draft_token(st, ctx, s, &mut survival) {
                break;
            }
            actual_k = s + 1;
        }
        let final_k = ctx
            .idx
            .extend_chain(actual_k, max_rem, ctx.batch, ctx.ddists, greedy);
        Ok(Some(DraftedBurst {
            k: final_k,
            planned_k: final_k,
            used_lookup: false,
        }))
    }

    fn eagle3_commit_or_rollback(
        &mut self,
        st: &mut Eagle3SpecState<'_>,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        st.history.extend_from_slice(commit.emitted_tokens);
        let emitted = commit.emitted_tokens.len();
        if emitted > 0 {
            self.kv.truncate_to_tokens(commit.pos_before + emitted);
            if !commit.used_lookup {
                st.eagle.truncate_kv(commit.pos_before);
                st.eagle_kv_pos = commit.pos_before;
                st.aux_in_queue = 0;
            }
            if st.aux_in_queue + emitted > EAGLE_AUX_QUEUE_CAP {
                let mut exec = Eagle3Exec {
                    embed_mmap: &self.embed_tokens_f16,
                    catalog: &self.catalog,
                    list: self.runtime.compute()?,
                };
                st.eagle.flush_aux_queue(
                    &mut exec,
                    &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + st.aux_in_queue],
                    st.eagle_kv_pos,
                    false,
                )?;
                st.eagle_kv_pos += st.aux_in_queue;
                st.aux_in_queue = 0;
            }
            let list = self.runtime.compute()?;
            st.eagle.push_aux_to_queue(
                &self.catalog,
                list,
                st.last_aux_addr,
                emitted,
                st.aux_in_queue,
            )?;
            st.aux_in_queue += emitted;
        }
        Ok(CommitAccounting::VerifyAll)
    }
}

impl SpecSession for (&mut DenseLoaded, Eagle3SpecState<'_>) {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.1.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.0.eagle3_draft_round(&mut self.1, ctx)
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.1.last_aux_addr =
            self.0
                .verify_batch_topk64(batch, pos, self.1.aux_layers, true, vvals, vids)?;
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.0.eagle3_commit_or_rollback(&mut self.1, commit)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut xedeek_runtime::sampler::TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        let (nt, nl) = self
            .0
            .forward_chunk(&[cur_tok], pos, true, sampler.is_some(), false)?;
        Ok(sample_or_argmax(sampler, nt, nl, recent))
    }

    fn on_spec_round_complete(&mut self, summary: &SpecRoundSummary, stats: &mut SpeculativeStats) {
        self.1.policy.observe(
            &mut self.1.adaptive,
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

    fn on_target_only_step(
        &mut self,
        _step_ms: f64,
        emitted_tok: i32,
        _pos_after: usize,
        _stats: &mut SpeculativeStats,
    ) {
        self.1.history.push(emitted_tok);
    }
}

impl DenseLoaded {
    pub(crate) fn load_eagle3(
        &mut self,
        draft_path: &Path,
        opts: &super::Qwen3DenseOptions,
    ) -> Result<Eagle3Drafter, EngineError> {
        let ctx = self.runtime.context().clone();
        let list = self.runtime.compute()?;
        Eagle3Drafter::load(
            &ctx,
            list,
            &Eagle3LoadSpec {
                draft_dir: draft_path,
                target_cfg: &self.cfg,
                target_fp: &self.hf_fingerprint,
                max_ctx: self.max_ctx,
                kv_quant: opts.kv_quant,
                target_cache: &self.nvme_cache,
            },
        )
    }

    fn restore_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
    ) -> Result<(usize, usize, f64), EngineError> {
        let reset = |t: &mut Self, e: &mut Eagle3Drafter| {
            t.kv.reset();
            e.reset_kv();
            Ok((0, 0, 0.0))
        };
        let Some(stage) = self.nvme_stage.as_mut() else {
            return reset(self, eagle);
        };
        let Some(loaded) = eagle.load_nvme_checkpoint(prompt_ids, self.kv.bytes_per_page()) else {
            return reset(self, eagle);
        };
        let Some(segs) = loaded.segments() else {
            return reset(self, eagle);
        };
        let cached_tokens = loaded.token_count();
        let blocks = cached_tokens / KV_PAGE_TOKENS;
        let list = self.runtime.compute()?;
        self.kv
            .restore_slot_pages_h2d(0, list, stage, cached_tokens, segs[0])?;
        let mut exec = Eagle3Exec {
            embed_mmap: &self.embed_tokens_f16,
            catalog: &self.catalog,
            list,
        };
        if !eagle.restore_nvme_with_boundary(
            &mut exec,
            stage,
            &NvmeBoundaryRestore {
                cached_tokens,
                kv_bytes: segs[1],
                b_aux: segs[2],
                next_tok: prompt_ids[cached_tokens],
            },
        )? {
            self.kv.reset();
            return Ok((0, 0, 0.0));
        }
        Ok((cached_tokens, blocks, loaded.elapsed_ms()))
    }

    fn save_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        final_b_aux: &[u8],
    ) -> Result<(), EngineError> {
        if full_blocks <= cached_blocks {
            return Ok(());
        }
        let prefix = &prompt_ids[..full_blocks * KV_PAGE_TOKENS];
        let Some(stage) = self.nvme_stage.as_mut() else {
            return Ok(());
        };
        eagle.save_nvme_checkpoint(&self.kv, &mut self.runtime, stage, prefix, final_b_aux)
    }

    fn prefill_eagle3_prompt(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        aux_layers: &[u32],
        greedy: bool,
    ) -> Result<Eagle3PrefillResult, EngineError> {
        let aux_row_bytes = eagle.aux_row_bytes();
        let tp0 = Instant::now();
        let (cached_tokens, cached_blocks, restore_ms) =
            self.restore_eagle_nvme(eagle, prompt_ids)?;
        let ctx = self.runtime.context().clone();
        let prefill_cap = self.prefill_chunk_m.min(EAGLE_CHUNK_M);
        self.aux.ensure_allocated(
            &ctx,
            prefill_cap,
            aux_layers,
            self.cfg.hidden_size as usize,
            self.cfg.num_hidden_layers as usize + 1,
        )?;

        let full_blocks = prompt_ids.len().saturating_sub(1) / KV_PAGE_TOKENS;
        let final_b_end = full_blocks
            .checked_sub(1)
            .filter(|_| full_blocks > cached_blocks)
            .map(|b| b * KV_PAGE_TOKENS + (KV_PAGE_TOKENS - 1));
        let mut final_b_aux = Vec::new();
        let (mut off, mut cur_tok, mut logits_opt) = (cached_tokens, 0i32, None);
        while off < prompt_ids.len() {
            let m = (prompt_ids.len() - off).min(prefill_cap);
            let is_last = off + m == prompt_ids.len();
            let (tok, lopt) = self.forward_chunk(
                &prompt_ids[off..off + m],
                off,
                is_last,
                is_last && !greedy,
                true,
            )?;
            let aux_addr = self.aux.addr();
            if let Some(b_end) = final_b_end.filter(|&e| e >= off && e < off + m) {
                let list = self.runtime.compute()?;
                let src_row = aux_addr + ((b_end - off) * aux_row_bytes) as u64;
                final_b_aux = eagle.capture_boundary_aux(&self.catalog, list, src_row)?;
            }
            let mut exec = Eagle3Exec {
                embed_mmap: &self.embed_tokens_f16,
                catalog: &self.catalog,
                list: self.runtime.compute()?,
            };
            if is_last {
                if m > 1 {
                    eagle.prefill_kv_chunk(
                        &mut exec,
                        &prompt_ids[off + 1..off + m],
                        aux_addr,
                        off,
                    )?;
                }
                let last_aux = aux_addr + ((m - 1) * aux_row_bytes) as u64;
                eagle.push_aux_to_queue(exec.catalog, exec.list, last_aux, 1, 0)?;
                cur_tok = tok;
                logits_opt = lopt;
            } else {
                eagle.prefill_kv_chunk(
                    &mut exec,
                    &prompt_ids[off + 1..off + 1 + m],
                    aux_addr,
                    off,
                )?;
            }
            off += m;
        }
        self.save_eagle_nvme(eagle, prompt_ids, cached_blocks, full_blocks, &final_b_aux)?;
        Ok(Eagle3PrefillResult {
            cur_tok,
            logits_opt,
            cached_tokens,
            restore_ms,
            prefill_ms: tp0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub(crate) fn run_eagle3_speculative(
        &mut self,
        eagle: &mut Eagle3Drafter,
        cfg: SpecDecodeConfig,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        let greedy = req.sampling.is_pure_greedy();
        let aux_layers = eagle.aux_layer_ids();
        let max_ctx = self.max_ctx.min(eagle.max_ctx);
        let prefill = self.prefill_eagle3_prompt(eagle, prompt_ids, &aux_layers, greedy)?;
        let (mut cur_tok, cached_tokens, restore_ms) =
            (prefill.cur_tok, prefill.cached_tokens, prefill.restore_ms);

        let mut sampler = new_sampler(req);
        let mut recent = initial_recent(prompt_ids, &req.sampling, 0);
        if let (Some(smp), Some(mut l)) = (sampler.as_mut(), prefill.logits_opt) {
            cur_tok = smp.sample(&mut l, &recent);
            recent.push(cur_tok);
        }

        let (mut lookup, mut chain) = (PromptLookupIndex::new(), ChainLookupIndex::new());
        let mut idx = SpecIndexes::new(&mut lookup, &mut chain, &cfg);
        let mut generated = Vec::with_capacity(max_gen);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        // Exclude the prefill-emitted token so `fill_custom_spec` computes `(N - 1) / decode_s`.
        let mut stats = SpeculativeStats {
            prefill_ms: prefill.prefill_ms,
            total_emitted: 0,
            ..Default::default()
        };
        let batch_ok = on_batch(&[cur_tok]);
        if !batch_ok || req.is_eos_token(cur_tok) {
            stats.cancelled = !batch_ok;
            return Ok(CustomSpecOutput {
                generated,
                stats,
                cache_tier: if cached_tokens > 0 { 2 } else { 0 },
                cached_tokens,
                restore_ms,
            });
        }

        let mut history = prompt_ids.clone();
        history.push(cur_tok);
        let t_dec = Instant::now();
        let mut session = (
            self,
            Eagle3SpecState::new(
                eagle,
                &aux_layers,
                &cfg,
                (max_ctx, req.sampling.penalty_window, prompt_ids.len() - 1),
                history,
            ),
        );
        let mut loop_state = SpecLoopState {
            cur_tok,
            cur_pos: prompt_ids.len(),
            max_gen,
            stops: req.stop_tokens(),
            sampler: sampler.as_mut(),
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_spec_loop(
            &mut session,
            &mut idx,
            &mut loop_state,
            None,
            on_batch,
            || false,
        )?;
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        stats.k_choice_counts = session.1.k_choice_counts();
        Ok(CustomSpecOutput {
            generated,
            stats,
            cache_tier: if cached_tokens > 0 { 2 } else { 0 },
            cached_tokens,
            restore_ms,
        })
    }
}
