//! Qwen3 dense target runner (`0.6B` / `8B` / `14B`) supporting `Q8_0`/`Q4_0` paged KV + L2 NVMe
//! `DirectBlockIo` prefix cache, `DFlash2` block-diffusion drafting, and 1L linear-chain `EAGLE-3`.

mod eagle3;
mod eagle3_spec;
mod forward;
mod loader;

use std::path::Path;

use xedeek_core::arch::ModelPlan;
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, CustomSpecOutput, DFlashTargetRef, SpecDecodeConfig};
use crate::EngineError;

use eagle3::Eagle3Drafter;
use loader::DenseLoaded;

pub use loader::Qwen3DenseOptions;

/// [`CausalTarget`] implementation for dense Qwen3 (`head_dim == 128`) with optional EAGLE-3 drafter.
pub struct Qwen3DenseTarget {
    target: DenseLoaded,
    eagle3: Option<Box<Eagle3Drafter>>,
    eagle3_cfg: SpecDecodeConfig,
}

impl Qwen3DenseTarget {
    /// Returns cumulative L2 NVMe prefix cache hits for Target.
    #[must_use]
    pub fn kv_nvme_hits(&self) -> u64 {
        self.target.kv_nvme_hits()
    }

    /// Returns cumulative atomic L2 NVMe prefix cache hits for EAGLE-3 if active.
    #[must_use]
    pub fn eagle3_nvme_hits(&self) -> u64 {
        self.eagle3.as_deref().map_or(0, Eagle3Drafter::nvme_hits)
    }
}

impl CausalTarget for Qwen3DenseTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let mut info = self.target.runtime_info();
        if let Some(e) = self.eagle3.as_ref() {
            info.vram_used_bytes = info.vram_used_bytes.saturating_add(e.vram_bytes);
        }
        info
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.target.load_ms);
        enter_idle(self => self.target.enter_idle());
        prefill(self, ids, pos, cl, wl => self.target.prefill(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.target.forward_chunk(&[tok], pos, true, wl, false));
        slot0_prefix_forward;
        verify_batch_topk64(self, t, p, a, c, v, i => self.target.verify_batch_topk64(t, p, a, c, v, i));
        commit_verify(self, n => self.target.commit_verify(n));
        max_batch_size(self => self.target.max_batch_size());
        can_fit_slot(self, slot, n => self.target.can_fit_slot(slot, n));
        try_restore_prefix_slot(self, slot, ids, max_t, _nl => self.target.try_restore_prefix_slot(slot, ids, max_t));
        save_prefix_checkpoint_slot(self, slot, ids => self.target.save_prefix_checkpoint_slot(slot, ids));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => self.target.forward_chunk_slot(slot, ids, pos, cl, wl, false));
        decode_batch_topk64(self, sl, t, p, v, i => self.target.forward_batch_decode(sl, t, p, v, i));
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.target.reset_kv();
        if let Some(e) = self.eagle3.as_mut() {
            e.reset_kv();
        }
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.target.flush_nvme();
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(self.target.dflash_target_ref())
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
            self.target
                .run_eagle3_speculative(eagle, self.eagle3_cfg, req, max_gen, on_batch)?;
        Ok(Some(out))
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.target.reset_slot(slot);
        if slot == 0 {
            if let Some(e) = self.eagle3.as_mut() {
                e.reset_kv();
            }
        }
        Ok(())
    }
}

/// High-level Safe Rust runner for Qwen3 dense models (`0.6B` / `8B` / `14B`).
pub type Qwen3DenseRunner = ManagedCausalEngine<Qwen3DenseTarget>;

impl Qwen3DenseRunner {
    /// Loads a dense Qwen3 HuggingFace Safetensors directory without speculative decoding.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &Qwen3DenseOptions) -> Result<Self, EngineError> {
        Ok(Self::new(Qwen3DenseTarget {
            target: DenseLoaded::load(hf_dir.as_ref(), opts)?,
            eagle3: None,
            eagle3_cfg: SpecDecodeConfig::default(),
        }))
    }

    /// Loads any GQA-128 + DenseMlp HuggingFace model from a sniffed [`ModelPlan`].
    pub fn load_from_plan(
        hf_dir: impl AsRef<Path>,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &Qwen3DenseOptions,
    ) -> Result<Self, EngineError> {
        Ok(Self::new(Qwen3DenseTarget {
            target: DenseLoaded::load_from_plan(hf_dir.as_ref(), plan, fingerprint, opts)?,
            eagle3: None,
            eagle3_cfg: SpecDecodeConfig::default(),
        }))
    }

    /// Loads a dense Qwen3 Target HF directory paired with a `DFlash2` block-diffusion drafter.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        draft_dir: impl AsRef<Path>,
        opts: &Qwen3DenseOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = DenseLoaded::load(hf_dir.as_ref(), opts)?;
        let dflash2 = target.load_dflash2(draft_dir.as_ref(), hf_dir.as_ref())?;
        Self::with_dflash2(
            Qwen3DenseTarget {
                target,
                eagle3: None,
                eagle3_cfg: SpecDecodeConfig::default(),
            },
            dflash2,
            spec_cfg,
        )
    }

    /// Loads a dense Qwen3 Target HF directory paired with a 1-layer linear-chain `EAGLE-3` drafter.
    pub fn load_with_eagle3(
        hf_dir: impl AsRef<Path>,
        draft_dir: impl AsRef<Path>,
        opts: &Qwen3DenseOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if !(1..=7).contains(&spec_cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "EAGLE-3 draft_k must be in 1..=7 (got {})",
                spec_cfg.draft_k
            )));
        }
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = DenseLoaded::load(hf_dir.as_ref(), opts)?;
        let eagle3 = target.load_eagle3(draft_dir.as_ref(), opts)?;
        Ok(Self::new(Qwen3DenseTarget {
            target,
            eagle3: Some(Box::new(eagle3)),
            eagle3_cfg: spec_cfg,
        }))
    }
}
