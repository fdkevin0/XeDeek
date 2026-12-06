//! Qwen3.8 dense target runner (`27B` hybrid `48` GDN + `16` Full-Attn `head_dim=256`,
//! 25% Partial-RoPE, Swish/Sigmoid gates) with lazy GDN snapshot/replay rollback and `DFlash2`.

mod forward;
mod l2_cache;
mod loader;

use std::path::Path;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DFlashTargetRef, PrefixRestore, SpecDecodeConfig};
use crate::EngineError;

use loader::Qwen38DenseLoaded;

pub use loader::{gdn_slot_state_bytes, Qwen38DenseOptions, MAX_QWEN38_DENSE_BATCH_SIZE};

/// [`CausalTarget`] implementation for `Qwen3.8-27B` hybrid GDN + Full-Attn.
pub struct Qwen38DenseTarget {
    inner: Qwen38DenseLoaded,
}

impl CausalTarget for Qwen38DenseTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.inner.runtime_info()
    }

    fn load_ms(&self) -> f64 {
        self.inner.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.inner.enter_idle()
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.inner.reset_state()
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.inner
            .prefill(prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.inner
            .forward_chunk(&[token_id], pos, true, want_logits)
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(self.inner.dflash_target_ref())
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
        self.inner.verify_batch_topk64(
            tokens,
            pos_start,
            aux_layer_ids,
            capture_aux,
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        self.inner.commit_verify(n_valid)
    }

    fn max_batch_size(&self) -> usize {
        self.inner.max_batch_size()
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.inner.can_fit_slot(slot, total_tokens)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.inner.reset_slot(slot)
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.inner
            .try_restore_prefix_slot(0, prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.inner.save_prefix_checkpoint_slot(0, tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.inner.clear_prefix_cache();
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.inner
            .try_restore_prefix_slot(slot, prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.inner.save_prefix_checkpoint_slot(slot, tokens)
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.inner
            .forward_chunk_slot(slot, chunk_ids, pos_start, compute_last, want_logits)
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.inner
            .forward_batch_decode(slots, tokens, positions, out_topk_vals, out_topk_ids)
    }
}

/// High-level Safe Rust runner for `Qwen3.8-27B` dense hybrid GDN + Full-Attn.
pub type Qwen38DenseRunner = ManagedCausalEngine<Qwen38DenseTarget>;

impl Qwen38DenseRunner {
    /// Loads a `Qwen3.8-27B` HuggingFace Safetensors directory without speculative decoding.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &Qwen38DenseOptions) -> Result<Self, EngineError> {
        let inner = Qwen38DenseLoaded::load(hf_dir.as_ref(), opts)?;
        Ok(Self::new(Qwen38DenseTarget { inner }))
    }

    /// Loads `Qwen3.8-27B` paired with a `DFlash2` drafter HF directory.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        draft_dir: impl AsRef<Path>,
        opts: &Qwen38DenseOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let mut inner = Qwen38DenseLoaded::load(hf_dir.as_ref(), opts)?;
        let dflash2 = inner.load_dflash2(draft_dir.as_ref(), hf_dir.as_ref())?;
        Self::with_dflash2(Qwen38DenseTarget { inner }, dflash2, spec_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_dense_batch_options_and_gdn_slot_state_sizing() {
        let opts = Qwen38DenseOptions::default();
        assert_eq!(opts.max_batch_size, 1);
        assert_eq!(MAX_QWEN38_DENSE_BATCH_SIZE, 4);

        // Qwen3.8-27B: 48 GDN layers, qkv=10240, nv=48, hd=128
        let (conv_b, rec_b) = gdn_slot_state_bytes(48, 10_240, 48, 128);
        assert_eq!(conv_b, 48 * 4 * 10_240 * 2);
        assert_eq!(rec_b, 48 * 48 * 128 * 128 * 4);
        assert_eq!(conv_b * MAX_QWEN38_DENSE_BATCH_SIZE, 15_728_640);
        assert_eq!(rec_b * MAX_QWEN38_DENSE_BATCH_SIZE, 603_979_776);
    }
}
