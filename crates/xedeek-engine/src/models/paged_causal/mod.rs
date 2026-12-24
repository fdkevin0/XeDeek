//! Unified Tier-1 [`ModelPlan`]-driven paged-KV causal runner covering dense GQA-128
//! (`Qwen3`/`Qwen2.5`/`Llama`/`Mistral`), hybrid GDN + PRoPE GQA-256 (`Qwen3.8-27B`), and
//! HybridMoE (`Qwen3-30B-A3B`) with L2 NVMe prefix caching, `DFlash2`, and `EAGLE-3`.

mod eagle3;
mod eagle3_spec;
mod forward;
mod gdn;
mod loader;
mod moe_budget;
pub mod types;

use std::path::Path;

use xedeek_core::arch::ModelPlan;
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, CustomSpecOutput, DFlashTargetRef, SpecDecodeConfig};
use crate::moe::MoePass;
use crate::EngineError;

use eagle3::Eagle3Drafter;
use types::PagedCausalState;

pub use types::{
    gdn_slot_state_bytes, PagedCausalMoeStats, PagedCausalOptions, MAX_GDN_BATCH_SIZE,
    MAX_PAGED_CAUSAL_BATCH_SIZE,
};

/// Unified [`CausalTarget`] implementation driven by zero-overhead per-layer static enums
/// (`Gqa128` / `Gqa256Gated` / `Gdn` × `Dense` / `HybridMoe`) with optional `EAGLE-3` drafter.
pub struct PagedCausalTarget {
    state: PagedCausalState,
    eagle3: Option<Box<Eagle3Drafter>>,
    eagle3_cfg: SpecDecodeConfig,
}

impl PagedCausalTarget {
    /// Returns cumulative L2 NVMe prefix cache hits for the target model.
    #[must_use]
    pub fn kv_nvme_hits(&self) -> u64 {
        self.state.kv_nvme_hits()
    }

    /// Returns cumulative atomic L2 NVMe prefix cache hits for EAGLE-3 if active.
    #[must_use]
    pub fn eagle3_nvme_hits(&self) -> u64 {
        self.eagle3.as_deref().map_or(0, Eagle3Drafter::nvme_hits)
    }

    /// Returns cumulative MoE routing and EPLB residency statistics (zeroed for dense models).
    #[must_use]
    pub fn moe_runtime_stats(&self) -> PagedCausalMoeStats {
        self.state.moe_runtime_stats()
    }

    /// Returns active hot experts pinned in VRAM per MoE layer (`0` for dense models).
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.state.hot_cap()
    }
}

impl CausalTarget for PagedCausalTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let mut info = self.state.runtime_info();
        if let Some(e) = self.eagle3.as_ref() {
            info.vram_used_bytes = info.vram_used_bytes.saturating_add(e.vram_bytes);
        }
        info
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.state.load_ms);
        enter_idle(self => self.state.enter_idle());
        prefill(self, ids, pos, cl, wl => self.state.prefill(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.state.forward_chunk_slot(0, &[tok], pos, true, wl, false, MoePass::Decode));
        slot0_prefix_forward;
        clear_prefix_cache(self => self.state.flush_nvme());
        verify_batch_topk64(self, t, p, a, c, v, i => self.state.verify_batch_topk64(t, p, a, c, v, i));
        commit_verify(self, n => self.state.commit_verify(n));
        max_batch_size(self => self.state.max_batch_size());
        can_fit_slot(self, slot, n => self.state.can_fit_slot(slot, n));
        try_restore_prefix_slot(self, slot, ids, max_t, nl => self.state.try_restore_nvme_slot(slot, ids, max_t, nl));
        save_prefix_checkpoint_slot(self, slot, ids => self.state.save_nvme_slot(slot, ids));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => self.state.forward_chunk_slot(slot, ids, pos, cl, wl, false, MoePass::Prefill));
        decode_batch_topk64(self, sl, t, p, v, i => self.state.forward_batch_decode(sl, t, p, v, i));
    }

    fn prefill_aux_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.state.forward_topk64(
            tokens,
            pos_start,
            MoePass::Prefill,
            aux_layer_ids,
            true,
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.state.reset_all_state()?;
        if let Some(e) = self.eagle3.as_mut() {
            e.reset_kv();
        }
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.state.reset_single_slot(slot)?;
        if slot == 0 {
            if let Some(e) = self.eagle3.as_mut() {
                e.reset_kv();
            }
        }
        Ok(())
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        self.state.dflash_target_ref()
    }

    fn has_custom_speculative(&self) -> bool {
        self.eagle3.is_some()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        let Some(eagle) = self.eagle3.as_mut() else {
            return Ok(None);
        };
        let out =
            self.state
                .run_eagle3_speculative(eagle, self.eagle3_cfg, req, max_gen, on_batch)?;
        Ok(Some(out))
    }
}

impl Drop for PagedCausalTarget {
    fn drop(&mut self) {
        self.state.flush_on_drop();
    }
}

/// High-level Safe Rust runner for all Tier-1 paged-KV causal models (`Qwen3Dense`, `Qwen38Dense`, `HybridMoe`).
pub type PagedCausalRunner = ManagedCausalEngine<PagedCausalTarget>;

impl PagedCausalRunner {
    /// Loads a Tier-1 paged-KV checkpoint (`Safetensors` or `GGUF`) without speculative decoding.
    pub fn load(
        model_path: impl AsRef<Path>,
        opts: &PagedCausalOptions,
    ) -> Result<Self, EngineError> {
        Ok(Self::new(PagedCausalTarget {
            state: PagedCausalState::load(model_path.as_ref(), opts)?,
            eagle3: None,
            eagle3_cfg: SpecDecodeConfig::default(),
        }))
    }

    /// Loads any Tier-1 [`ModelPlan`] (GQA-128, GDN + GQA-256, DenseMlp, or SparseMoE).
    pub fn load_from_plan(
        model_path: impl AsRef<Path>,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &PagedCausalOptions,
    ) -> Result<Self, EngineError> {
        Ok(Self::new(PagedCausalTarget {
            state: PagedCausalState::load_from_plan(model_path.as_ref(), plan, fingerprint, opts)?,
            eagle3: None,
            eagle3_cfg: SpecDecodeConfig::default(),
        }))
    }

    /// Loads a Tier-1 target paired with a `DFlash2` block-diffusion drafter.
    pub fn load_with_dflash2(
        model_path: impl AsRef<Path>,
        draft_path: impl AsRef<Path>,
        opts: &PagedCausalOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut state = PagedCausalState::load(model_path.as_ref(), opts)?;
        let dflash2 = state.load_dflash2(draft_path.as_ref(), model_path.as_ref())?;
        Self::with_dflash2(
            PagedCausalTarget {
                state,
                eagle3: None,
                eagle3_cfg: SpecDecodeConfig::default(),
            },
            dflash2,
            spec_cfg,
        )
    }

    /// Loads a Tier-1 target paired with a 1-layer linear-chain `EAGLE-3` drafter.
    pub fn load_with_eagle3(
        model_path: impl AsRef<Path>,
        draft_path: impl AsRef<Path>,
        opts: &PagedCausalOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if !(1..=7).contains(&spec_cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "EAGLE-3 draft_k must be in 1..=7 (got {})",
                spec_cfg.draft_k
            )));
        }
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut state = PagedCausalState::load(model_path.as_ref(), opts)?;
        let eagle3 = state.load_eagle3(draft_path.as_ref(), opts)?;
        Ok(Self::new(PagedCausalTarget {
            state,
            eagle3: Some(Box::new(eagle3)),
            eagle3_cfg: spec_cfg,
        }))
    }
}

#[cfg(test)]
mod offline_tests;
