//! Generic causal GPU actor (`ManagedCausalEngine`) and [`CompiledRunner`].

#[cfg(test)]
#[path = "tests.rs"]
mod actor_tests;
pub mod causal_engine;
pub(crate) mod slot_pool;

use std::path::Path;

use xedeek_core::arch::ModelPlan;
use xedeek_runtime::api::PromptCachePlan;

use crate::causal_target::{CachedParityOutput, CausalTarget, SpecDecodeConfig};
use crate::drafters::dflash2::{load_compiled_with_dflash2, DFlash2SpecRunner};
use crate::drafters::eagle3_compiled::load_compiled_with_eagle3;
use crate::drafters::mtp::SpeculativeDecoder;
use crate::models::compiled::{CompiledEngine, CompiledLoadOptions};
use crate::prefix_cache::PrefixCacheStats;
use crate::EngineError;

use causal_engine::AttachedSpec;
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

    /// Loads a compiled target with an optional embedded MTP drafter on `xedeek-gpu`.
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
                xedeek_model_io::precision::require_w4_draft(opts_owned.weight_precision)?;
            }
            let mut engine = CompiledEngine::load(&model_buf, &opts_owned)?;
            let spec = if let Some(dp) = draft_buf.as_deref() {
                Some(AttachedSpec::resumable(Box::new(SpeculativeDecoder::new(
                    &mut engine,
                    dp,
                    spec_cfg,
                )?)))
            } else {
                None
            };
            engine.pin_caller_thread();
            Ok((engine, spec))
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
            Ok((engine, None))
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
            let (mut target, dflash2) =
                load_compiled_with_dflash2(&model_buf, &draft_buf, &opts_owned)?;
            let runner = DFlash2SpecRunner::new_for_target(&mut target, dflash2, spec_cfg)?;
            target.pin_caller_thread();
            Ok((target, Some(AttachedSpec::external(Box::new(runner)))))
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
            let (engine, runner) =
                load_compiled_with_eagle3(&model_buf, &draft_buf, &opts_owned, spec_cfg)?;
            engine.pin_caller_thread();
            Ok((engine, Some(AttachedSpec::eagle3(Box::new(runner)))))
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

#[cfg(test)]
mod tests {
    use crate::spec_driver::clamp_spec_max_k;

    #[test]
    fn spec_max_k_clamped_by_target_and_draft_remaining_context() {
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 8), 7);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 12), 3);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 14), 1);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 15), 0);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 20), 0);

        assert_eq!(clamp_spec_max_k(4096, 32, 8, 20), 4);
        assert_eq!(clamp_spec_max_k(4096, 32, 8, 24), 0);

        assert_eq!(clamp_spec_max_k(1, 4096, 8, 0), 0);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 0), 7);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 1), 6);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 7), 0);
    }
}
