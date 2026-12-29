//! [`DraftBackend`] + [`CustomSpecRunner`] integration for [`DFlash2Runner`].

use std::path::Path;
use std::time::Instant;

use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use super::loader::DFLASH2_TOPK;
use super::DFlash2Runner;
use crate::causal_target::{
    CausalTarget, CustomSpecRunOutcome, CustomSpecRunner, SpecDecodeConfig, SpeculativeStats,
    MAX_VERIFY_M,
};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::compiled::{CompiledEngine, CompiledLoadOptions};
use crate::policy::{
    sample_dflash2_stochastic_draft, truncate_draft_by_confidence, AdaptiveKConfig,
    AdaptiveKController, ChainLookupIndex, DraftStepSampler, PromptLookupIndex,
};
use crate::spec_driver::{
    clamp_spec_max_k, decode_target_only, ms_since, run_draft_backend_interruptible,
    CommitAccounting, CoupledSampler, DraftBackend, DraftPrefillOutcome, DraftRoundCtx,
    DraftRunReq, DraftedBurst, ExternalDraftControl, RoundReport, SpecIndexes, SpecSession,
    VerifyCommit,
};
use crate::EngineError;

/// Loads a [`CompiledEngine`] target paired with a [`DFlash2Runner`] block-diffusion drafter.
pub(crate) fn load_compiled_with_dflash2(
    model_path: &Path,
    draft_path: &Path,
    opts: &CompiledLoadOptions,
) -> Result<(CompiledEngine, DFlash2Runner), EngineError> {
    xedeek_model_io::precision::require_w4_draft(opts.weight_precision)?;
    let mut target = CompiledEngine::load(model_path, opts)?;
    let (ctx, list, cfg, max_ctx, lm_dt) = target.drafter_load_ctx(true)?;
    let lm_dt = lm_dt.ok_or_else(|| EngineError::Runtime("missing target LM head".into()))?;
    let dflash2 = DFlash2Runner::load_with_ctx_and_target(
        &ctx,
        list,
        draft_path,
        Some((model_path, lm_dt)),
        max_ctx,
    )?;
    if dflash2.config().hidden_size != cfg.hidden_size {
        return Err(EngineError::Runtime("DFlash2 hidden_size mismatch".into()));
    }
    Ok((target, dflash2))
}

/// Reusable `DFlash2` speculative runner implementing [`CustomSpecRunner`] for any [`CausalTarget`].
pub(crate) struct DFlash2SpecRunner {
    dflash2: DFlash2Runner,
    cfg: SpecDecodeConfig,
    aux_layers: Vec<u32>,
    lookup: PromptLookupIndex,
    chain: ChainLookupIndex,
    adaptive: AdaptiveKController,
}

impl DFlash2SpecRunner {
    pub(crate) fn new_for_target<T: CausalTarget>(
        target: &mut T,
        dflash2: DFlash2Runner,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if !(1..=7).contains(&cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "draft_k must be in 1..=7 (got {})",
                cfg.draft_k
            )));
        }
        if target.dflash_target_ref().is_none() {
            return Err(EngineError::Runtime(
                "target does not implement dflash_target_ref".into(),
            ));
        }
        let ak = AdaptiveKConfig::for_draft_k(cfg.adaptive_k, cfg.draft_k, dflash2.block_size());
        let aux_layers = dflash2.aux_layer_ids();
        Ok(Self {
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
        })
    }

    #[must_use]
    pub(crate) const fn vram_bytes(&self) -> u64 {
        self.dflash2.vram_bytes()
    }
}

impl<T: CausalTarget> CustomSpecRunner<T> for DFlash2SpecRunner {
    fn vram_bytes(&self) -> u64 {
        Self::vram_bytes(self)
    }

    fn run_interruptible(
        &mut self,
        target: &mut T,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<CustomSpecRunOutcome, EngineError> {
        self.lookup.reset();
        self.chain.reset();
        let max_dk = self.cfg.draft_k.min(self.dflash2.block_size() - 1);
        let mut backend = DFlash2Backend {
            target_max_ctx: target.max_ctx(),
            draft_max_ctx: self.dflash2.max_ctx(),
            target,
            dflash2: &mut self.dflash2,
            aux_layers: &self.aux_layers,
            ctrl: ExternalDraftControl::new(
                &mut self.adaptive,
                &self.cfg,
                max_dk,
                req.sampling.penalty_window,
            ),
            probs: [0.0f32; MAX_VERIFY_M],
        };
        let mut idx = SpecIndexes::new(&mut self.lookup, &mut self.chain, &self.cfg);
        run_draft_backend_interruptible(
            &mut backend,
            &mut idx,
            &DraftRunReq::from_generate(req),
            max_gen,
            on_batch,
            should_yield,
        )
    }
}

struct SamplerBridge<'a>(&'a mut TokenSampler);
impl DraftStepSampler for SamplerBridge<'_> {
    fn build_draft_dist_from_topk(&mut self, v: &[f32], i: &[i32], rec: &[i32]) -> DraftDist {
        self.0.build_draft_dist_from_topk(v, i, rec)
    }
    fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        self.0.sample_from_draft_dist(dist)
    }
}

fn append_dflash_aux<T: CausalTarget>(
    target: &mut T,
    dflash2: &mut DFlash2Runner,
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

struct DFlash2Backend<'a, T: CausalTarget> {
    target: &'a mut T,
    dflash2: &'a mut DFlash2Runner,
    aux_layers: &'a [u32],
    ctrl: ExternalDraftControl<'a>,
    target_max_ctx: usize,
    draft_max_ctx: usize,
    probs: [f32; MAX_VERIFY_M],
}

impl<T: CausalTarget> SpecSession for DFlash2Backend<'_, T> {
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
        let (planned_k, max_rem) = match self.ctrl.plan_or_lookup(ctx, max_k, false) {
            None => return Ok(None),
            Some(Ok(hit)) => return Ok(Some(hit)),
            Some(Err(plan)) => plan,
        };
        let (greedy, cutoff) = (ctx.sampler.is_none(), self.ctrl.cutoff());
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
            (greedy && cutoff > 0.0).then_some(&mut self.probs[..planned_k]),
            greedy,
        )?;
        let min_keep = planned_k.min(2);
        let k = match ctx.sampler.as_deref_mut() {
            None if cutoff > 0.0 => {
                truncate_draft_by_confidence(&self.probs[..planned_k], cutoff, min_keep)
            }
            None => planned_k,
            Some(smp) => {
                let (uv, ui, gates, sel) = self.dflash2.draft_outputs_and_selector_mut();
                self.ctrl
                    .with_recent_mut(ctx.recent, |draft_recent, track_pen| {
                        sample_dflash2_stochastic_draft(
                            &mut SamplerBridge(smp),
                            sel,
                            ctx.cur_tok,
                            uv,
                            ui,
                            Some(gates),
                            planned_k,
                            DFLASH2_TOPK,
                            cutoff,
                            draft_recent,
                            track_pen,
                            &mut ctx.batch[1..],
                            ctx.ddists,
                            min_keep,
                        )
                    })
            }
        };
        Ok(Some(DraftedBurst {
            k: ctx
                .idx
                .extend_chain(k, max_rem, ctx.batch, ctx.ddists, greedy),
            planned_k,
            used_lookup: false,
        }))
    }

    fn verify_batch(
        &mut self,
        b: &[i32],
        pos: usize,
        _g: bool,
        vv: &mut [f32],
        vi: &mut [i32],
    ) -> Result<(), EngineError> {
        self.target
            .verify_batch_topk64(b, pos, self.aux_layers, true, vv, vi)?;
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens.len();
        if emitted > 0 {
            self.target.commit_verify(emitted)?;
            append_dflash_aux(self.target, self.dflash2, emitted, commit.pos_before)?;
        }
        Ok(CommitAccounting::VerifyAll)
    }

    fn decode_target_only_step(
        &mut self,
        tok: i32,
        pos: usize,
        smp: Option<&mut TokenSampler>,
        rec: &[i32],
    ) -> Result<i32, EngineError> {
        decode_target_only(smp, rec, |w| self.target.decode_one(tok, pos, w))
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.ctrl.observe_round(report, stats);
    }

    fn on_target_only_step(&mut self, step_ms: f64, _t: i32, _p: usize, _s: &mut SpeculativeStats) {
        self.ctrl.observe_ordinary(step_ms);
    }

    fn on_yield(&mut self, _cur_pos: usize) {
        self.dflash2.reset_context();
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.target.set_working_set_frozen(frozen);
    }
}

impl<T: CausalTarget> DraftBackend for DFlash2Backend<'_, T> {
    fn uses_coupled_sampler(&self) -> bool {
        false
    }

    fn prefill(
        &mut self,
        req: &DraftRunReq<'_>,
        _max_gen: usize,
        _coupled: Option<&mut CoupledSampler>,
        sampler: Option<&mut TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<DraftPrefillOutcome, EngineError> {
        let prompt = req.prompt_ids;
        let restore = self.target.try_restore_prefix(
            prompt,
            prompt.len().saturating_sub(prompt.len().min(64)),
            false,
        )?;
        if restore.cached_tokens == 0 {
            self.target.reset_state()?;
        }
        self.dflash2.reset_context();
        self.ctrl.reset_for_request();

        let tp0 = Instant::now();
        let cps =
            crate::kv::build_checkpoints(prompt.len(), restore.cached_tokens, 0, req.cache_plan);
        let aux_start = if prompt.len() - restore.cached_tokens > 128 {
            let fast_end = prompt.len() - 64;
            let mut off = restore.cached_tokens;
            for &cp in &cps {
                if cp > off && cp <= fast_end {
                    self.target.prefill(&prompt[off..cp], off, false, false)?;
                    let _ = self.target.save_prefix_checkpoint(&prompt[..cp]);
                    off = cp;
                }
            }
            if off < fast_end {
                self.target
                    .prefill(&prompt[off..fast_end], off, false, false)?;
                let _ = self.target.save_prefix_checkpoint(&prompt[..fast_end]);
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
        while off < prompt.len() {
            let next_cp = cps.iter().copied().find(|&cp| cp > off);
            let take = next_cp
                .map_or(MAX_VERIFY_M, |cp| cp - off)
                .min(prompt.len() - off)
                .min(MAX_VERIFY_M);
            let _ = self.target.prefill_aux_topk64(
                &prompt[off..off + take],
                off,
                self.aux_layers,
                &mut vvals[..take * LM_VERIFY_TOPK],
                &mut vids[..take * LM_VERIFY_TOPK],
            )?;
            append_dflash_aux(self.target, self.dflash2, take, off)?;
            if next_cp == Some(off + take) {
                let _ = self.target.save_prefix_checkpoint(&prompt[..off + take]);
            }
            last_take = take;
            if off + take == prompt.len() {
                cur_tok = vids[(take - 1) * LM_VERIFY_TOPK];
            }
            off += take;
        }
        let _ = self.target.save_prefix_checkpoint(prompt);
        let prefill_ms = ms_since(tp0);
        if let Some(smp) = sampler {
            let r = last_take.saturating_sub(1) * LM_VERIFY_TOPK;
            cur_tok = smp.sample_from_topk(
                &vvals[r..r + LM_VERIFY_TOPK],
                &vids[r..r + LM_VERIFY_TOPK],
                recent,
            );
            recent.push(cur_tok);
        }
        Ok(DraftPrefillOutcome {
            cur_tok,
            cache_tier: restore.cache_tier,
            cached_tokens: restore.cached_tokens,
            restore_ms: restore.restore_ms,
            prefill_ms,
        })
    }

    fn on_complete(
        &mut self,
        _req: &DraftRunReq<'_>,
        _gen: &[i32],
        stats: &mut SpeculativeStats,
        early: bool,
    ) {
        self.ctrl.finish_stats(stats, early);
    }
}
