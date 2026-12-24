//! Looped `Inkling-2-Mini` runner and built-in 3L `DSparkMtpDrafter`.

pub(crate) mod dspark;
pub(crate) mod forward;
pub(crate) mod loader;
pub(crate) mod state;

use std::time::Instant;

use crate::policy::PromptLookupIndex;
use xedeek_core::ModelConfig;
use xedeek_runtime::api::{GenerateRequest, StopTokens};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use xedeek_runtime::sampler::TokenSampler;

use crate::causal_target::{CausalTarget, CustomSpecOutput, SpeculativeStats, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::spec_driver::{
    ms_since, record_draft_round_stats, run_spec_loop, CommitAccounting, DraftRoundCtx,
    DraftedBurst, SpecIndexes, SpecLoopState, SpecRoundSummary, SpecSession, VerifyCommit,
};
use crate::EngineError;

use state::INKLING_BATCH_M;
pub use state::{InklingLoadOptions, InklingRunner};

impl InklingRunner {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Returns `true` when the built-in 3L DSpark MTP drafter is loaded.
    #[must_use]
    pub const fn has_dspark_mtp(&self) -> bool {
        self.dspark.is_some()
    }

    /// Target weight + KV + workspace VRAM in bytes.
    #[must_use]
    pub const fn target_vram_bytes(&self) -> u64 {
        self.weight_vram_bytes + self.kv_vram_bytes + self.workspace_vram_bytes
    }

    /// Total DSpark drafter VRAM in bytes (`0` if not loaded).
    #[must_use]
    pub fn dspark_vram_bytes(&self) -> u64 {
        self.dspark.as_ref().map_or(0, |d| {
            d.weight_vram_bytes + d.kv_vram_bytes + d.ws_vram_bytes
        })
    }

    /// Lossless greedy speculative decoding using built-in 3L DSpark MTP + `PromptLookupIndex`.
    pub fn generate_spec_dspark<'a>(
        &mut self,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        draft_k: usize,
        use_prompt_lookup: bool,
        stops: impl Into<StopTokens<'a>>,
        mut on_batch: impl FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError> {
        if !self.has_dspark_mtp() {
            return Err(EngineError::Runtime(
                "DSpark MTP drafter is not loaded".into(),
            ));
        }
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Err(EngineError::Runtime(
                "generate_spec_dspark requires non-empty prompt and max_new_tokens > 0".into(),
            ));
        }
        let clamped_k = draft_k.clamp(1, MAX_VERIFY_M - 1);
        let mut stats = SpeculativeStats::default();

        if let Some(ds) = self.dspark.as_mut() {
            ds.capture_taps = true;
        }
        let res = self.run_dspark_loop(
            DsparkLoopParams {
                prompt_ids,
                max_new_tokens,
                clamped_k,
                use_prompt_lookup,
                stops: stops.into(),
            },
            &mut stats,
            &mut on_batch,
        );
        if let Some(ds) = self.dspark.as_mut() {
            ds.capture_taps = false;
        }
        let _ = self.runtime.compute().and_then(|l| l.synchronize());
        res.map(|gen| (gen, stats))
    }

    fn set_dspark_capture_taps(&mut self, enable: bool) {
        if let Some(ds) = self.dspark.as_mut() {
            ds.capture_taps = enable;
        }
    }

    fn run_dspark_loop(
        &mut self,
        params: DsparkLoopParams<'_, '_>,
        stats: &mut SpeculativeStats,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Vec<i32>, EngineError> {
        let t_pre0 = Instant::now();
        let (next_tok, _) = self.prefill_tokens(params.prompt_ids, 0, true, false)?;
        stats.prefill_ms = ms_since(t_pre0);

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, params.use_prompt_lookup);
        let mut generated = Vec::with_capacity(params.max_new_tokens);
        idx.begin(params.prompt_ids, &mut generated, next_tok);
        if !on_batch(&[next_tok]) {
            stats.cancelled = true;
            return Ok(generated);
        }

        let t_dec0 = Instant::now();
        if !params.stops.contains(next_tok) {
            let mut recent = Vec::new();
            let mut state = SpecLoopState {
                cur_tok: next_tok,
                cur_pos: params.prompt_ids.len(),
                max_gen: params.max_new_tokens,
                stops: params.stops,
                sampler: None,
                recent: &mut recent,
                generated: &mut generated,
                stats,
            };
            let mut session = (
                self,
                DsparkSpecState {
                    clamped_k: params.clamped_k,
                },
            );
            let _ = run_spec_loop(&mut session, &mut idx, &mut state, on_batch, || false)?;
        }
        stats.decode_ms = ms_since(t_dec0);
        Ok(generated)
    }
}

#[derive(Clone, Copy)]
struct DsparkLoopParams<'p, 's> {
    prompt_ids: &'p [i32],
    max_new_tokens: usize,
    clamped_k: usize,
    use_prompt_lookup: bool,
    stops: StopTokens<'s>,
}

struct DsparkSpecState {
    clamped_k: usize,
}

impl SpecSession for (&mut InklingRunner, DsparkSpecState) {
    fn max_ctx(&self) -> usize {
        self.0.max_ctx()
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let max_k = (MAX_VERIFY_M - 1)
            .min(ctx.rem_gen.saturating_sub(1))
            .min(self.0.max_ctx().saturating_sub(ctx.cur_pos + 1));
        if max_k < 1 {
            return Ok(None);
        }
        let planned_k = self.1.clamped_k.min(max_k);
        let mut k = ctx
            .idx
            .lookup_draft_greedy(planned_k, max_k, ctx.cur_tok, ctx.batch);
        let used_lookup = k > 0;
        if k == 0 {
            k = planned_k;
            ctx.batch[0] = ctx.cur_tok;
            self.0
                .draft_dspark_block(ctx.cur_tok, ctx.cur_pos, k, &mut ctx.batch[1..])?;
        }
        Ok(Some(DraftedBurst {
            k,
            planned_k,
            used_lookup,
        }))
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        _vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        let mut out = [0i32; MAX_VERIFY_M];
        self.0.verify_batch(batch, pos, &mut out[..batch.len()])?;
        for (row, &tok) in out[..batch.len()].iter().enumerate() {
            vids[row * LM_VERIFY_TOPK] = tok;
        }
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens.len();
        let m = commit.k + 1;
        if emitted < m {
            self.0
                .restore_swa_kv(commit.pos_before + emitted, m - emitted)?;
        }
        self.0
            .commit_dspark_ctx(emitted, INKLING_BATCH_M, commit.pos_before)?;
        Ok(CommitAccounting::VerifyAll)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        _sampler: Option<&mut TokenSampler>,
        _recent: &[i32],
    ) -> Result<i32, EngineError> {
        self.0.set_dspark_capture_taps(false);
        let (tok, _) = self.0.decode_one_token(cur_tok, pos, false)?;
        Ok(tok)
    }

    fn on_spec_round_complete(&mut self, summary: &SpecRoundSummary, stats: &mut SpeculativeStats) {
        record_draft_round_stats(stats, summary.used_lookup, summary.k, summary.accepted);
    }
}

impl CausalTarget for InklingRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let vram_used_bytes = self.target_vram_bytes() + self.dspark_vram_bytes();
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::Nvfp4G16
                || lw.experts_dn_quant == xedeek_core::TensorDType::Nvfp4G16
        });
        let has_w4a16 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::W4A16G128
                || lw.experts_dn_quant == xedeek_core::TensorDType::W4A16G128
        });
        let moe_quant = match (has_nvfp4, has_w4a16) {
            (true, true) => "mixed_nvfp4_w4a16",
            (true, false) => "nvfp4_g16",
            _ => "w4a16_g128",
        };
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.num_experts as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant: moe_quant.into(),
            vram_used_bytes,
            vram_cap_bytes: vram_used_bytes,
            dflash2_enabled: self.has_dspark_mtp(),
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        reset_state(self => InklingRunner::reset_state(self));
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.decode_one_token(tok, pos, wl));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    fn has_custom_speculative(&self) -> bool {
        self.has_dspark_mtp()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if !self.has_dspark_mtp() || !req.sampling.is_pure_greedy() || max_gen <= 1 {
            return Ok(None);
        }
        let (generated, stats) = self.generate_spec_dspark(
            &req.prompt_ids,
            max_gen,
            self.dspark_draft_k,
            true,
            req.stop_tokens(),
            on_batch,
        )?;
        Ok(Some(CustomSpecOutput {
            generated,
            stats,
            cache_tier: 0,
            cached_tokens: 0,
            restore_ms: 0.0,
        }))
    }
}
