//! Qwen3 dense target runner (`0.6B` / `8B` / `14B`) supporting `Q8_0`/`Q4_0` paged KV + L2 radix cache,
//! `DFlash2` block-diffusion drafting, and 1L linear-chain `EAGLE-3` (`greedy` + `stochastic`).

mod eagle3;
mod eagle3_spec;
mod forward;
mod loader;

use std::path::Path;

use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{
    CausalTarget, CustomSpecOutput, DFlashTargetRef, PrefixRestore, SpecDecodeConfig,
};
use crate::EngineError;

use eagle3::Eagle3Drafter;
use loader::DenseLoaded;

pub use loader::Qwen3DenseOptions;
pub(crate) use loader::{build_rope_tables, stage_embed_rows, upload_buf};

/// [`CausalTarget`] implementation for dense Qwen3 (`head_dim == 128`) with optional EAGLE-3 drafter.
pub struct Qwen3DenseTarget {
    target: DenseLoaded,
    eagle3: Option<Box<Eagle3Drafter>>,
    eagle3_cfg: SpecDecodeConfig,
}

impl Qwen3DenseTarget {
    /// Returns `(capacity_pages, cached_blocks, l2_hits)` from Target's `PagedKvDevice` L2 pool.
    #[must_use]
    pub fn kv_l2_stats(&self) -> (usize, usize, u64) {
        self.target.kv_l2_stats()
    }

    /// Returns `(capacity_pages, cached_blocks, l2_hits)` from EAGLE-3's L2 pool if active.
    #[must_use]
    pub fn eagle3_l2_stats(&self) -> (usize, usize, u64) {
        self.eagle3.as_ref().map_or((0, 0, 0), |e| e.kv_l2_stats())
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

    fn load_ms(&self) -> f64 {
        self.target.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.target.enter_idle()
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.target.reset_kv();
        if let Some(e) = self.eagle3.as_mut() {
            e.reset_kv();
        }
        Ok(())
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target
            .prefill(prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target
            .forward_chunk(&[token_id], pos, true, want_logits, false)
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.target
            .try_restore_prefix_slot(0, prompt_ids, max_restore_tokens)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.target.save_prefix_checkpoint_slot(0, tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.target.clear_prefix_cache();
        if let Some(e) = self.eagle3.as_mut() {
            e.clear_prefix_cache();
        }
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(self.target.dflash_target_ref())
    }

    fn verify_batch_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.target.verify_batch_topk64(
            tokens,
            pos_start,
            aux_layer_ids,
            capture_aux,
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        self.target.commit_verify(n_valid)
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

    fn max_batch_size(&self) -> usize {
        self.target.max_batch_size()
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.target.can_fit_slot(slot, total_tokens)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.target.reset_kv_slot(slot);
        if slot == 0 {
            if let Some(e) = self.eagle3.as_mut() {
                e.reset_kv();
            }
        }
        Ok(())
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.target
            .try_restore_prefix_slot(slot, prompt_ids, max_restore_tokens)
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.target.save_prefix_checkpoint_slot(slot, tokens)
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target
            .forward_chunk_slot(slot, chunk_ids, pos_start, compute_last, want_logits, false)
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.target
            .forward_batch_decode(slots, tokens, positions, out_topk_vals, out_topk_ids)
    }
}

/// High-level Safe Rust runner for Qwen3 dense models (`0.6B` / `8B` / `14B`).
pub type Qwen3DenseRunner = ManagedCausalEngine<Qwen3DenseTarget>;

impl Qwen3DenseRunner {
    /// Loads a dense Qwen3 HuggingFace Safetensors directory without speculative decoding.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &Qwen3DenseOptions) -> Result<Self, EngineError> {
        let target = DenseLoaded::load(hf_dir.as_ref(), opts)?;
        Ok(Self::new(Qwen3DenseTarget {
            target,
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
        let mut target = DenseLoaded::load(hf_dir.as_ref(), opts)?;
        let eagle3 = target.load_eagle3(draft_dir.as_ref(), opts.kv_quant, opts.l2_cache_mb)?;
        Ok(Self::new(Qwen3DenseTarget {
            target,
            eagle3: Some(Box::new(eagle3)),
            eagle3_cfg: spec_cfg,
        }))
    }
}
