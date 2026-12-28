//! Generic causal GPU actor (`ManagedCausalEngine`) and shared DFlash2 speculative
//! decoding helpers for all [`CompiledEngine`] architectures.

#[cfg(test)]
#[path = "tests.rs"]
mod actor_tests;
pub mod causal_engine;
pub(crate) mod slot_pool;

use std::path::Path;
use std::time::Instant;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_core::arch::ModelPlan;
use xedeek_runtime::api::{GenMetrics, GenerateRequest, PromptCachePlan, TokenBatch};
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use crate::causal_target::{
    fill_custom_spec, send_stream_event, CachedParityOutput, CausalTarget, CustomSpecOutput,
    SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M,
};
use crate::drafters::dflash2::{loader::DFLASH2_TOPK, DFlash2Runner};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::compiled::{CompiledEngine, CompiledLoadOptions};
use crate::policy::{
    sample_dflash2_stochastic_draft, truncate_draft_by_confidence, AdaptiveKConfig,
    AdaptiveKController, ChainLookupIndex, DraftStepSampler, PromptLookupIndex,
};
use crate::prefix_cache::PrefixCacheStats;
use crate::qwen4_mtp::spec_decode::SpeculativeDecoder;
use crate::spec_driver::{
    clamp_spec_max_k, copy_recent_window, decode_target_only, initial_recent, new_sampler,
    run_spec_loop, CommitAccounting, DraftRoundCtx, DraftedBurst, RoundPolicy, RoundReport,
    SpecContinuation, SpecIndexes, SpecLoopOutcome, SpecLoopState, SpecSession, VerifyCommit,
};
use crate::EngineError;

pub use causal_engine::ManagedCausalEngine;

/// High-level Safe Rust runner for compiled static fused-opcode models (`CompiledEngine`).
pub type CompiledRunner = ManagedCausalEngine<CompiledEngine>;

impl CompiledRunner {
    /// Loads a [`xedeek_core::arch::EngineRoute::Compiled`] checkpoint (Safetensors or GGUF)
    /// into [`CompiledEngine`] directly on the immortal `xedeek-gpu` thread.
    pub fn load(
        model_path: impl AsRef<Path>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        Self::load_with_spec(model_path, opts, None, SpecDecodeConfig::default())
    }

    /// Loads a compiled target with an optional embedded Qwen4 MTP drafter on `xedeek-gpu`.
    pub fn load_with_spec(
        model_path: impl AsRef<Path>,
        opts: &CompiledLoadOptions,
        draft_path: Option<&Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let model_buf = model_path.as_ref().to_path_buf();
        let opts_owned = opts.clone();
        let draft_buf = draft_path.map(Path::to_path_buf);
        Self::spawn_with_init(move || {
            if draft_buf.is_some() {
                xedeek_hf::precision::require_w4_draft(opts_owned.weight_precision)?;
            }
            let mut engine = CompiledEngine::load(&model_buf, &opts_owned)?;
            let custom_spec: Option<
                Box<dyn crate::causal_target::CustomSpecRunner<CompiledEngine>>,
            > = if let Some(dp) = draft_buf.as_deref() {
                Some(Box::new(SpeculativeDecoder::new(
                    &mut engine,
                    dp,
                    spec_cfg,
                )?))
            } else {
                None
            };
            engine.pin_caller_thread();
            Ok((engine, None, custom_spec))
        })
    }

    /// Loads any linear standard-residual [`ModelPlan`] (GQA-128, GDN + GQA-256, DenseMlp, or SparseMoE).
    pub fn load_from_plan(
        model_path: impl AsRef<Path>,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        let model_buf = model_path.as_ref().to_path_buf();
        let plan_owned = plan.clone();
        let fp_owned = fingerprint.map(str::to_owned);
        let opts_owned = opts.clone();
        Self::spawn_with_init(move || {
            let engine = CompiledEngine::load_from_plan(
                &model_buf,
                &plan_owned,
                fp_owned.as_deref(),
                &opts_owned,
            )?;
            engine.pin_caller_thread();
            Ok((engine, None, None))
        })
    }

    /// Loads a compiled target paired with a `DFlash2` block-diffusion drafter.
    pub fn load_with_dflash2(
        model_path: impl AsRef<Path>,
        draft_path: impl AsRef<Path>,
        opts: &CompiledLoadOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let (model_buf, draft_buf, opts_owned) = (
            model_path.as_ref().to_path_buf(),
            draft_path.as_ref().to_path_buf(),
            opts.clone(),
        );
        Self::spawn_with_init(move || {
            let (target, dflash2) =
                CompiledEngine::load_with_dflash2(&model_buf, &draft_buf, &opts_owned)?;
            target.pin_caller_thread();
            Ok((target, Some((dflash2, spec_cfg)), None))
        })
    }

    /// Loads a compiled target paired with a 1-layer linear-chain `EAGLE-3` drafter.
    pub fn load_with_eagle3(
        model_path: impl AsRef<Path>,
        draft_path: impl AsRef<Path>,
        opts: &CompiledLoadOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let (model_buf, draft_buf, opts_owned) = (
            model_path.as_ref().to_path_buf(),
            draft_path.as_ref().to_path_buf(),
            opts.clone(),
        );
        Self::spawn_with_init(move || {
            let engine =
                CompiledEngine::load_with_eagle3(&model_buf, &draft_buf, &opts_owned, spec_cfg)?;
            engine.pin_caller_thread();
            Ok((engine, None, None))
        })
    }

    /// Resets GPU/host sequence state and invalidates L1 tracking.
    pub fn reset(&self) -> Result<(), EngineError> {
        self.with_target_mut(CausalTarget::reset_state)
    }

    /// Blocks until all queued async L2 NVMe writes finish hitting disk.
    pub fn flush_nvme_cache(&self) -> Result<(), EngineError> {
        self.with_target_mut(|e| {
            e.flush_nvme_cache();
            Ok(())
        })
    }

    /// Returns current 2-tier (L1 VRAM / L2 NVMe) prefix cache counters.
    pub fn prefix_cache_stats(&self) -> Result<PrefixCacheStats, EngineError> {
        self.with_target_mut(|e| Ok(e.prefix_cache_stats()))
    }

    /// Runs 2-tier (L1/L2 NVMe) prefix-cached prefill + greedy decode, returning full FP32 logits.
    pub fn forward_greedy_parity_cached(
        &self,
        prompt_ids: &[i32],
        cache_plan: &PromptCachePlan,
        gen_steps: usize,
    ) -> Result<CachedParityOutput, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let (ids, plan) = (prompt_ids.to_vec(), cache_plan.clone());
        self.with_target_mut(move |e| e.forward_greedy_parity_cached(&ids, &plan, gen_steps))
    }
}

pub(crate) struct DFlashSpecState {
    dflash2: DFlash2Runner,
    cfg: SpecDecodeConfig,
    aux_layers: Vec<u32>,
    lookup: PromptLookupIndex,
    chain: ChainLookupIndex,
    adaptive: AdaptiveKController,
}

impl DFlashSpecState {
    pub(crate) fn new(dflash2: DFlash2Runner, cfg: SpecDecodeConfig) -> Self {
        let ak = AdaptiveKConfig::for_draft_k(cfg.adaptive_k, cfg.draft_k, dflash2.block_size());
        let aux_layers = dflash2.aux_layer_ids();
        Self {
            dflash2,
            cfg: SpecDecodeConfig {
                draft_conf: cfg.draft_conf.clamp(0.0, 1.0),
                lookup_chain: cfg.lookup_chain.min(7),
                ..cfg
            },
            aux_layers,
            lookup: PromptLookupIndex::new(),
            chain: ChainLookupIndex::new(),
            adaptive: AdaptiveKController::new(ak),
        }
    }
}

struct CausalDFlashSession<'a, T: CausalTarget> {
    target: &'a mut T,
    dflash2: &'a mut DFlash2Runner,
    aux_layers: &'a [u32],
    adaptive: &'a mut AdaptiveKController,
    policy: RoundPolicy,
    target_max_ctx: usize,
    draft_max_ctx: usize,
    max_dk: usize,
    penalty_window: usize,
    draft_recent: Vec<i32>,
    probs: [f32; MAX_VERIFY_M],
    last_aux_addr: u64,
}

impl<T: CausalTarget> SpecSession for CausalDFlashSession<'_, T> {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.target_max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let max_k = clamp_spec_max_k(
            self.target_max_ctx,
            self.draft_max_ctx,
            self.dflash2.block_size(),
            ctx.cur_pos,
        );
        if max_k < 1 {
            return Ok(None);
        }
        let greedy = ctx.sampler.is_none();
        let Some(max_rem) = self.policy.plan_max_k(ctx.rem_gen.min(max_k)) else {
            return Ok(None);
        };
        let mut k = 0usize;
        if self.policy.lookup_ready() {
            k = ctx.idx.lookup_draft(
                self.max_dk,
                max_rem,
                ctx.cur_tok,
                ctx.batch,
                ctx.ddists,
                greedy,
            );
        }
        if k > 0 {
            return Ok(Some(DraftedBurst {
                k,
                planned_k: 0,
                used_lookup: true,
            }));
        }
        let planned_k = self.adaptive.select_k(max_rem);
        ctx.batch[0] = ctx.cur_tok;
        let mut tref = self
            .target
            .dflash_target_ref()
            .ok_or_else(|| EngineError::Runtime("missing dflash_target_ref".into()))?;
        self.dflash2.draft_step_ref(
            &mut tref,
            ctx.cur_tok,
            ctx.cur_pos,
            planned_k,
            &mut ctx.batch[1..],
            (greedy && self.policy.cutoff() > 0.0).then_some(&mut self.probs[..planned_k]),
            greedy,
        )?;
        let final_k = finish_dflash2_draft(
            self.dflash2,
            ctx.idx,
            ctx.sampler.as_deref_mut(),
            ctx.cur_tok,
            planned_k,
            max_rem,
            self.policy.cutoff(),
            self.penalty_window,
            ctx.recent,
            &mut self.draft_recent,
            &self.probs,
            ctx.batch,
            ctx.ddists,
        );
        Ok(Some(DraftedBurst {
            k: final_k,
            planned_k,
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
        self.last_aux_addr =
            self.target
                .verify_batch_topk64(batch, pos, self.aux_layers, true, vvals, vids)?;
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens.len();
        if emitted > 0 {
            self.target.commit_verify(emitted)?;
            append_dflash_aux(
                self.target,
                self.dflash2,
                self.last_aux_addr,
                emitted,
                commit.pos_before,
            )?;
        }
        Ok(CommitAccounting::VerifyAll)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut xedeek_runtime::sampler::TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        decode_target_only(sampler, recent, |want_logits| {
            self.target.decode_one(cur_tok, pos, want_logits)
        })
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.policy.observe(self.adaptive, stats, report);
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        _stats: &mut SpeculativeStats,
    ) {
        self.policy.observe_ordinary_step(step_ms);
    }

    fn on_yield(&mut self, _cur_pos: usize) {
        self.dflash2.reset_context();
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.target.set_working_set_frozen(frozen);
    }
}

pub(crate) struct SpecReqCtx<'a> {
    pub(crate) req: &'a GenerateRequest,
    pub(crate) max_gen: usize,
    pub(crate) tx: &'a mpsc::Sender<TokenBatch>,
    pub(crate) cancel: &'a CancellationToken,
}

pub(crate) fn run_dflash2_spec<T: CausalTarget>(
    target: &mut T,
    spec: &mut DFlashSpecState,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let ctx = SpecReqCtx {
        req,
        max_gen,
        tx,
        cancel,
    };
    let _ = run_dflash2_spec_interruptible(target, spec, &ctx, metrics, &mut || false)?;
    Ok(())
}

struct PrefillDFlashOut {
    cur_tok: i32,
    last_take: usize,
    vvals: [f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    vids: [i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
}

fn prefill_dflash2_prompt<T: CausalTarget>(
    target: &mut T,
    spec: &mut DFlashSpecState,
    req: &GenerateRequest,
    metrics: &mut GenMetrics,
) -> Result<PrefillDFlashOut, EngineError> {
    let prompt_ids = &req.prompt_ids;
    let restore = target.try_restore_prefix(
        prompt_ids,
        prompt_ids.len().saturating_sub(prompt_ids.len().min(64)),
        false,
    )?;
    if restore.cached_tokens == 0 {
        target.reset_state()?;
    }
    spec.dflash2.reset_context();
    spec.adaptive.reset_for_request();
    spec.lookup.reset();
    spec.chain.reset();
    (
        metrics.cache_tier,
        metrics.cached_tokens,
        metrics.prefix_restore_ms,
    ) = (
        restore.cache_tier,
        restore.cached_tokens as i32,
        restore.restore_ms,
    );

    let tp0 = Instant::now();
    let cps =
        crate::kv::build_checkpoints(prompt_ids.len(), restore.cached_tokens, 0, &req.cache_plan);
    let aux_start = if prompt_ids.len() - restore.cached_tokens > 128 {
        let fast_end = prompt_ids.len() - 64;
        let mut off = restore.cached_tokens;
        for &cp in &cps {
            if cp > off && cp <= fast_end {
                target.prefill(&prompt_ids[off..cp], off, false, false)?;
                let _ = target.save_prefix_checkpoint(&prompt_ids[..cp]);
                off = cp;
            }
        }
        if off < fast_end {
            target.prefill(&prompt_ids[off..fast_end], off, false, false)?;
            let _ = target.save_prefix_checkpoint(&prompt_ids[..fast_end]);
        }
        fast_end
    } else {
        restore.cached_tokens
    };
    let (mut vvals, mut vids) = (
        [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    );
    let (mut off, mut cur_tok, mut last_take) = (aux_start, 0i32, 0usize);
    while off < prompt_ids.len() {
        let next_cp = cps.iter().copied().find(|&cp| cp > off);
        let mut take = (prompt_ids.len() - off).min(MAX_VERIFY_M);
        let hit_cp = next_cp.is_some_and(|cp| cp <= off + take);
        if let Some(cp) = next_cp.filter(|&cp| cp <= off + take) {
            take = cp - off;
        }
        let aux_addr = target.prefill_aux_topk64(
            &prompt_ids[off..off + take],
            off,
            &spec.aux_layers,
            &mut vvals[..take * LM_VERIFY_TOPK],
            &mut vids[..take * LM_VERIFY_TOPK],
        )?;
        append_dflash_aux(target, &mut spec.dflash2, aux_addr, take, off)?;
        if hit_cp {
            let _ = target.save_prefix_checkpoint(&prompt_ids[..off + take]);
        }
        last_take = take;
        if off + take == prompt_ids.len() {
            cur_tok = vids[(take - 1) * LM_VERIFY_TOPK];
        }
        off += take;
    }
    let _ = target.save_prefix_checkpoint(prompt_ids);
    metrics.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
    Ok(PrefillDFlashOut {
        cur_tok,
        last_take,
        vvals,
        vids,
    })
}

pub(crate) fn run_dflash2_spec_interruptible<T: CausalTarget>(
    target: &mut T,
    spec: &mut DFlashSpecState,
    ctx: &SpecReqCtx<'_>,
    metrics: &mut GenMetrics,
    should_yield: &mut dyn FnMut() -> bool,
) -> Result<Option<SpecContinuation>, EngineError> {
    let SpecReqCtx {
        req,
        max_gen,
        tx,
        cancel,
    } = *ctx;
    let prompt_ids = &req.prompt_ids;
    let pf = prefill_dflash2_prompt(target, spec, req, metrics)?;
    let mut cur_tok = pf.cur_tok;

    let mut sampler = new_sampler(req);
    let mut recent = initial_recent(prompt_ids, &req.sampling, 0);
    if let Some(smp) = sampler.as_mut() {
        let row = pf.last_take.saturating_sub(1) * LM_VERIFY_TOPK;
        cur_tok = smp.sample_from_topk(
            &pf.vvals[row..row + LM_VERIFY_TOPK],
            &pf.vids[row..row + LM_VERIFY_TOPK],
            &recent,
        );
        recent.push(cur_tok);
    }

    let mut idx = SpecIndexes::new(&mut spec.lookup, &mut spec.chain, &spec.cfg);
    let mut generated = Vec::with_capacity(max_gen);
    idx.begin(prompt_ids, &mut generated, cur_tok);
    if !send_stream_event(tx, TokenBatch::from_tokens(vec![cur_tok]), cancel)
        || req.is_eos_token(cur_tok)
    {
        metrics.generated = generated;
        metrics.cancelled = cancel.is_cancelled() || tx.is_closed();
        return Ok(None);
    }

    let (target_max_ctx, draft_max_ctx, max_dk) = (
        target.max_ctx(),
        spec.dflash2.max_ctx(),
        spec.cfg.draft_k.min(spec.dflash2.block_size() - 1),
    );
    let mut stats = SpeculativeStats {
        prefill_ms: metrics.prefill_ms,
        ..Default::default()
    };
    let t_dec = Instant::now();
    let mut session = CausalDFlashSession {
        target,
        dflash2: &mut spec.dflash2,
        aux_layers: &spec.aux_layers,
        adaptive: &mut spec.adaptive,
        policy: RoundPolicy::for_external_drafter(spec.cfg.draft_conf, spec.cfg.adaptive_k, max_dk),
        target_max_ctx,
        draft_max_ctx,
        max_dk,
        penalty_window: req.sampling.penalty_window,
        draft_recent: Vec::new(),
        probs: [0.0f32; MAX_VERIFY_M],
        last_aux_addr: 0,
    };

    let (outcome, final_tok, final_pos) = {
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
        let out = run_spec_loop(
            &mut session,
            &mut idx,
            &mut loop_state,
            |batch| send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel),
            should_yield,
        )?;
        (out, loop_state.cur_tok, loop_state.cur_pos)
    };

    stats.k_choice_counts = *spec.adaptive.k_choice_counts();
    Ok(finalize_dflash2_spec_run(
        outcome,
        (final_tok, final_pos, t_dec),
        (generated, recent, sampler, stats),
        metrics,
    ))
}

fn finalize_dflash2_spec_run(
    outcome: SpecLoopOutcome,
    (final_tok, final_pos, t_dec): (i32, usize, Instant),
    (generated, recent, sampler, mut stats): (
        Vec<i32>,
        Vec<i32>,
        Option<xedeek_runtime::sampler::TokenSampler>,
        SpeculativeStats,
    ),
    metrics: &mut GenMetrics,
) -> Option<SpecContinuation> {
    if outcome == SpecLoopOutcome::Yielded {
        return Some(SpecContinuation {
            cur_tok: final_tok,
            cur_pos: final_pos,
            generated,
            recent,
            sampler,
            t_dec,
            stats,
            cache_tier: metrics.cache_tier,
            cached_tokens: metrics.cached_tokens.max(0) as usize,
            restore_ms: metrics.prefix_restore_ms,
        });
    }
    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    fill_custom_spec(
        metrics,
        CustomSpecOutput {
            generated,
            stats,
            cache_tier: metrics.cache_tier,
            cached_tokens: metrics.cached_tokens as usize,
            restore_ms: metrics.prefix_restore_ms,
        },
    );
    None
}

struct SamplerBridge<'a>(&'a mut TokenSampler);
impl DraftStepSampler for SamplerBridge<'_> {
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDist {
        self.0
            .build_draft_dist_from_topk(topk_vals, topk_ids, recent_tokens)
    }
    fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        self.0.sample_from_draft_dist(dist)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-round scratch buffers are owned by the runner loops"
)]
fn finish_dflash2_draft(
    dflash2: &mut DFlash2Runner,
    idx: &mut SpecIndexes<'_>,
    sampler: Option<&mut TokenSampler>,
    cur_tok: i32,
    mut k: usize,
    max_rem: usize,
    cutoff: f32,
    penalty_window: usize,
    recent: &[i32],
    draft_recent: &mut Vec<i32>,
    step_probs: &[f32],
    batch: &mut [i32; 8],
    ddists: &mut [DraftDist; 8],
) -> usize {
    let greedy = sampler.is_none();
    let min_keep = k.min(2);
    match sampler {
        None if cutoff > 0.0 => {
            k = truncate_draft_by_confidence(&step_probs[..k], cutoff, min_keep);
        }
        None => {}
        Some(smp) => {
            copy_recent_window(draft_recent, recent, penalty_window);
            let (u_vals, u_ids, gates, selector) = dflash2.draft_outputs_and_selector_mut();
            k = sample_dflash2_stochastic_draft(
                &mut SamplerBridge(smp),
                selector,
                cur_tok,
                u_vals,
                u_ids,
                Some(gates),
                k,
                DFLASH2_TOPK,
                cutoff,
                draft_recent,
                penalty_window > 0,
                &mut batch[1..],
                ddists,
                min_keep,
            );
        }
    }
    idx.extend_chain(k, max_rem, batch, ddists, greedy)
}

fn append_dflash_aux<T: CausalTarget>(
    target: &mut T,
    dflash2: &mut DFlash2Runner,
    _aux_addr: u64,
    m: usize,
    pos_start: usize,
) -> Result<(), EngineError> {
    let tref = target
        .dflash_target_ref()
        .ok_or_else(|| EngineError::Runtime("missing dflash_target_ref".into()))?;
    let aux_hidden = tref
        .aux_hidden
        .ok_or_else(|| EngineError::Runtime("missing aux_hidden buffer".into()))?;
    let list = tref.runtime.compute()?;
    dflash2.append_context_aux(tref.catalog, list, aux_hidden, m, pos_start)?;
    list.synchronize().map_err(EngineError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_max_k_clamped_by_target_and_draft_remaining_context() {
        // Target max_ctx=16 limits max_k even when draft max_ctx=4096 has plenty of room.
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 8), 7);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 12), 3);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 14), 1);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 15), 0);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 20), 0);

        // Draft max_ctx=32 limits max_k even when target max_ctx=4096 has room.
        assert_eq!(clamp_spec_max_k(4096, 32, 8, 20), 4);
        assert_eq!(clamp_spec_max_k(4096, 32, 8, 24), 0);

        // Edge case target_max_ctx=1..=8: remaining budget never exceeds target_max_ctx - (cur_pos + 1).
        assert_eq!(clamp_spec_max_k(1, 4096, 8, 0), 0);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 0), 7);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 1), 6);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 7), 0);
    }
}
