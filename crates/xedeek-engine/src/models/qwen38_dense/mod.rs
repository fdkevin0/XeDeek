//! Qwen3.8 dense target runner (`27B` hybrid `48` GDN + `16` Full-Attn `head_dim=256`,
//! 25% Partial-RoPE, Swish/Sigmoid gates) with lazy GDN snapshot/replay rollback and `DFlash2`.

mod forward;
mod loader;

use std::path::Path;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DFlashTargetRef, PrefixRestore, SpecDecodeConfig};
use crate::lm_head::WeightQuant;
use crate::models::causal::make_dflash_target_ref;
use crate::EngineError;

use loader::GdnSpecRollback;
pub use loader::{
    gdn_slot_state_bytes, Qwen38DenseOptions, Qwen38DenseTarget, MAX_QWEN38_DENSE_BATCH_SIZE,
};

impl CausalTarget for Qwen38DenseTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let spec_vram = self
            .spec_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes);
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.mlp.is_nvfp4()
                || lw.gdn_qkv.quant == WeightQuant::Nvfp4G16
                || lw.gdn_out.quant == WeightQuant::Nvfp4G16
                || lw.qkv.quant == WeightQuant::Nvfp4G16
                || lw.o_proj.quant == WeightQuant::Nvfp4G16
        });
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: if has_nvfp4 {
                "dense_nvfp4".into()
            } else {
                "dense_w4a16".into()
            },
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes() + spec_vram,
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    fn load_ms(&self) -> f64 {
        self.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.reset_all_state()
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.prefill_tokens(prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(0, &[token_id], pos, true, want_logits)
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(make_dflash_target_ref(
            &mut self.runtime,
            &self.catalog,
            &self.embed_tokens_f16,
            &self.lm_head,
            &self.cfg,
        ))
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
        self.verify_batch_impl(
            tokens,
            pos_start,
            aux_layer_ids,
            capture_aux,
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        self.commit_verify_impl(n_valid)
    }

    fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        slot < self.kv.max_slots() && self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.reset_single_slot(slot)
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_nvme_slot(0, prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_nvme_slot(0, tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.nvme_cache.flush();
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_nvme_slot(slot, prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        self.save_nvme_slot(slot, tokens)
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(slot, chunk_ids, pos_start, compute_last, want_logits)
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.forward_batch_decode(slots, tokens, positions, out_topk_vals, out_topk_ids)
    }
}

/// High-level Safe Rust runner for `Qwen3.8-27B` dense hybrid GDN + Full-Attn.
pub type Qwen38DenseRunner = ManagedCausalEngine<Qwen38DenseTarget>;

impl Qwen38DenseRunner {
    /// Loads a `Qwen3.8-27B` HuggingFace Safetensors directory without speculative decoding.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &Qwen38DenseOptions) -> Result<Self, EngineError> {
        Ok(Self::new(Qwen38DenseTarget::load(hf_dir.as_ref(), opts)?))
    }

    /// Loads `Qwen3.8-27B` paired with a `DFlash2` drafter HF directory.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        draft_dir: impl AsRef<Path>,
        opts: &Qwen38DenseOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let mut target = Qwen38DenseTarget::load(hf_dir.as_ref(), opts)?;
        let dflash2 = target.load_dflash2(draft_dir.as_ref(), hf_dir.as_ref())?;
        Self::with_dflash2(target, dflash2, spec_cfg)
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

        let (conv_b, rec_b) = gdn_slot_state_bytes(48, 10_240, 48, 128);
        assert_eq!(conv_b, 48 * 4 * 10_240 * 2);
        assert_eq!(rec_b, 48 * 48 * 128 * 128 * 4);
        assert_eq!(conv_b * MAX_QWEN38_DENSE_BATCH_SIZE, 15_728_640);
        assert_eq!(rec_b * MAX_QWEN38_DENSE_BATCH_SIZE, 603_979_776);
    }
}
