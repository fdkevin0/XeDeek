//! Lossless linear-chain EAGLE-3 speculative decoding loop (`k = 1..7`) with
//! synchronized L2 radix prefix caching, `PromptLookupIndex`, `ChainLookupIndex`,
//! `AdaptiveKController`, and greedy + stochastic Leviathan verification.

use std::time::Instant;

use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::TokenSampler;

use super::eagle3::{Eagle3Drafter, Eagle3Exec, EAGLE_AUX_QUEUE_CAP};
use crate::causal_target::{CustomSpecOutput, SpecDecodeConfig, SpeculativeStats};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::{
    dflash2_step_concentration, topk_softmax_prob, topk_token_unary_prob, AdaptiveKConfig,
    AdaptiveKController, ChainLookupIndex, PromptLookupIndex,
};
use crate::spec_driver::{
    copy_recent_window, initial_recent, run_coupled_spec_loop, run_spec_loop, CommitAccounting,
    CoupledSampler, CoupledSamplingMode, CoupledSpecLoopState, DraftRoundCtx, DraftedBurst,
    RoundPolicy, RoundReport, SpecIndexes, SpecLoopState, SpecSession, VerifyCommit,
};
use crate::EngineError;

pub(crate) struct Eagle3PrefillResult {
    pub(crate) cur_tok: i32,
    pub(crate) logits_opt: Option<Vec<f32>>,
    pub(crate) cached_tokens: usize,
    pub(crate) restore_ms: f64,
    pub(crate) prefill_ms: f64,
}

/// Target verifier interface decoupled from concrete model runners for [`run_eagle3_speculative`].
pub(crate) trait Eagle3Target {
    fn eagle3_max_ctx(&self) -> usize;
    fn eagle3_exec(&mut self) -> Result<Eagle3Exec<'_>, EngineError>;
    fn eagle3_truncate_kv(&mut self, pos: usize);
    fn eagle3_prefill(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        aux_layers: &[u32],
        greedy: bool,
    ) -> Result<Eagle3PrefillResult, EngineError>;
    fn eagle3_verify_batch_topk64(
        &mut self,
        batch: &[i32],
        pos: usize,
        aux_layers: &[u32],
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<u64, EngineError>;
    fn eagle3_decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    fn eagle3_set_working_set_frozen(&mut self, _frozen: bool) {}
}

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
            policy: RoundPolicy::for_external_drafter(
                cfg.draft_conf.clamp(0.0, 1.0),
                cfg.adaptive_k,
                cfg.draft_k.min(7),
            ),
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

fn pick_eagle3_draft_token(
    st: &mut Eagle3SpecState<'_>,
    ctx: &mut DraftRoundCtx<'_, '_, '_>,
    step: usize,
    survival: &mut f32,
) -> bool {
    let (win, cutoff) = (st.penalty_window, st.policy.cutoff());
    if let Some(coupled) = ctx.coupled.as_deref_mut() {
        let (d_tok, dist) = coupled.draft_from_topk(ctx.cur_pos + step, &st.dvals, &st.dids);
        if step >= 1
            && cutoff > 0.0
            && *survival * dflash2_step_concentration(&st.dvals, &st.dids, &dist) < cutoff
        {
            return false;
        }
        ctx.ddists[step] = dist;
        ctx.batch[step + 1] = d_tok;
        if cutoff > 0.0 {
            *survival *= topk_token_unary_prob(&st.dvals, &st.dids, d_tok).clamp(0.0, 1.0);
        }
    } else if let Some(smp) = ctx.sampler.as_deref_mut() {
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
        if cutoff > 0.0 {
            *survival *= topk_softmax_prob(&st.dvals, 0);
            if step >= 1 && *survival < cutoff {
                return false;
            }
        }
        ctx.batch[step + 1] = st.dids[0];
    }
    true
}

fn eagle3_draft_round<T: Eagle3Target>(
    target: &mut T,
    st: &mut Eagle3SpecState<'_>,
    ctx: &mut DraftRoundCtx<'_, '_, '_>,
) -> Result<Option<DraftedBurst>, EngineError> {
    let max_k = 7.min(st.max_ctx.saturating_sub(ctx.cur_pos + 1));
    if max_k < 1 {
        return Ok(None);
    }
    let greedy = ctx.sampler.is_none() && ctx.coupled.is_none();
    let Some(max_rem) = st.policy.plan_max_k(ctx.rem_gen.min(max_k)) else {
        return Ok(None);
    };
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

    if st.aux_in_queue > 8 {
        let flush_n = st.aux_in_queue - 1;
        let mut exec = target.eagle3_exec()?;
        st.eagle.flush_aux_queue(
            &mut exec,
            &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + flush_n],
            st.eagle_kv_pos,
            true,
        )?;
        st.eagle_kv_pos += flush_n;
        st.aux_in_queue = 1;
    }
    let n_pending = ctx.cur_pos - st.eagle_kv_pos;
    let k_plan = st.adaptive.select_k(max_rem);
    ctx.batch[0] = ctx.cur_tok;
    copy_recent_window(&mut st.draft_recent, ctx.recent, st.penalty_window);
    let (mut survival, mut actual_k) = (1.0f32, 0usize);
    for s in 0..k_plan {
        let mut exec = target.eagle3_exec()?;
        let out = (&mut st.dvals, &mut st.dids);
        if s == 0 {
            st.eagle.draft_step_from_queue(
                &mut exec,
                &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + n_pending],
                st.eagle_kv_pos,
                k_plan > 1,
                out,
            )?;
            st.eagle_kv_pos += n_pending;
            st.aux_in_queue = 0;
        } else {
            st.eagle.draft_step_next(
                &mut exec,
                ctx.batch[s],
                ctx.cur_pos + s - 1,
                s + 1 < k_plan,
                out,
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

fn eagle3_commit_or_rollback<T: Eagle3Target>(
    target: &mut T,
    st: &mut Eagle3SpecState<'_>,
    commit: &VerifyCommit<'_>,
) -> Result<CommitAccounting, EngineError> {
    st.history.extend_from_slice(commit.emitted_tokens);
    let emitted = commit.emitted_tokens.len();
    if emitted > 0 {
        target.eagle3_truncate_kv(commit.pos_before + emitted);
        if !commit.used_lookup {
            st.eagle.truncate_kv(commit.pos_before);
            st.eagle_kv_pos = commit.pos_before;
            st.aux_in_queue = 0;
        }
        if st.aux_in_queue + emitted > EAGLE_AUX_QUEUE_CAP {
            let mut exec = target.eagle3_exec()?;
            st.eagle.flush_aux_queue(
                &mut exec,
                &st.history[st.eagle_kv_pos + 1..st.eagle_kv_pos + 1 + st.aux_in_queue],
                st.eagle_kv_pos,
                false,
            )?;
            st.eagle_kv_pos += st.aux_in_queue;
            st.aux_in_queue = 0;
        }
        let exec = target.eagle3_exec()?;
        st.eagle.push_aux_to_queue(
            exec.catalog,
            exec.list,
            st.last_aux_addr,
            emitted,
            st.aux_in_queue,
        )?;
        st.aux_in_queue += emitted;
    }
    Ok(CommitAccounting::VerifyAll)
}

impl<T: Eagle3Target> SpecSession for (&mut T, Eagle3SpecState<'_>) {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.1.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        eagle3_draft_round(self.0, &mut self.1, ctx)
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
                .eagle3_verify_batch_topk64(batch, pos, self.1.aux_layers, vvals, vids)?;
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        eagle3_commit_or_rollback(self.0, &mut self.1, commit)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        let (nt, nl) = self.0.eagle3_decode_one(cur_tok, pos, sampler.is_some())?;
        Ok(crate::spec_driver::sample_or_argmax(
            sampler, nt, nl, recent,
        ))
    }

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        let (nt, nl) = self.0.eagle3_decode_one(cur_tok, pos, true)?;
        Ok(nl.map_or(nt, |mut l| coupled.sample_full_logits(pos, &mut l)))
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.1.policy.observe(&mut self.1.adaptive, stats, report);
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        emitted_tok: i32,
        _pos_after: usize,
        _stats: &mut SpeculativeStats,
    ) {
        self.1.policy.observe_ordinary_step(step_ms);
        self.1.history.push(emitted_tok);
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.0.eagle3_set_working_set_frozen(frozen);
    }
}

pub(crate) fn run_eagle3_speculative<T: Eagle3Target>(
    target: &mut T,
    eagle: &mut Eagle3Drafter,
    cfg: SpecDecodeConfig,
    req: &GenerateRequest,
    max_gen: usize,
    on_batch: &mut dyn FnMut(&[i32]) -> bool,
) -> Result<CustomSpecOutput, EngineError> {
    let prompt_ids = &req.prompt_ids;
    let greedy = req.sampling.is_pure_greedy();
    let aux_layers = eagle.aux_layer_ids();
    let max_ctx = target.eagle3_max_ctx().min(eagle.max_ctx);
    let prefill = target.eagle3_prefill(eagle, prompt_ids, &aux_layers, greedy)?;
    let (mut cur_tok, cached_tokens, restore_ms) =
        (prefill.cur_tok, prefill.cached_tokens, prefill.restore_ms);

    let mut coupled = (!greedy).then(|| {
        CoupledSampler::new(
            req.sampling.clone(),
            CoupledSamplingMode::GumbelMax,
            prompt_ids,
        )
    });
    let mut recent = initial_recent(prompt_ids, &req.sampling, 0);
    if let (Some(c), Some(mut l)) = (coupled.as_mut(), prefill.logits_opt) {
        cur_tok = c.sample_full_logits(prompt_ids.len().saturating_sub(1), &mut l);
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
        target,
        Eagle3SpecState::new(
            eagle,
            &aux_layers,
            &cfg,
            (max_ctx, req.sampling.penalty_window, prompt_ids.len() - 1),
            history,
        ),
    );
    if let Some(c) = coupled.as_mut() {
        let mut loop_state = CoupledSpecLoopState {
            cur_tok,
            cur_pos: prompt_ids.len(),
            max_gen,
            stops: req.stop_tokens(),
            coupled: c,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_coupled_spec_loop(&mut session, &mut idx, &mut loop_state, on_batch, || false)?;
    } else {
        let mut loop_state = SpecLoopState {
            cur_tok,
            cur_pos: prompt_ids.len(),
            max_gen,
            stops: req.stop_tokens(),
            sampler: None,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_spec_loop(&mut session, &mut idx, &mut loop_state, on_batch, || false)?;
    }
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
