//! Unified Tier-1 [`xedeek_core::arch::ModelPlan`]-driven paged-KV causal runner covering dense GQA-128
//! (`Qwen3`/`Qwen2.5`/`Llama`/`Mistral`), hybrid GDN + PRoPE GQA-256 (`Qwen3.8-27B`), and
//! HybridMoE (`Qwen3-30B-A3B`) with L2 NVMe prefix caching, `DFlash2`, and `EAGLE-3`.

mod forward;
mod gdn;
mod loader;
mod moe_budget;
pub mod types;

use xedeek_runtime::api::{GenerateRequest, MultimodalEmbedding};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{CausalTarget, CustomSpecOutput, DFlashTargetRef};
use crate::moe::MoePass;
use crate::EngineError;

pub use crate::gdn::gdn_slot_state_bytes;
pub use types::{
    PagedCausalMoeStats, PagedCausalOptions, PagedCausalTarget, MAX_GDN_BATCH_SIZE,
    MAX_PAGED_CAUSAL_BATCH_SIZE,
};

impl CausalTarget for PagedCausalTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let mut info = PagedCausalTarget::runtime_info(self);
        if let Some(e) = self.eagle3.as_ref() {
            info.vram_used_bytes = info.vram_used_bytes.saturating_add(e.0.vram_bytes);
        }
        info
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms());
        enter_idle(self => self.enter_idle());
        prefill(self, ids, pos, cl, wl => self.prefill(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.forward_chunk_slot(0, &[tok], pos, true, wl, false, MoePass::Decode));
        slot0_prefix_forward;
        clear_prefix_cache(self => self.flush_nvme());
        verify_batch_topk64(self, t, p, a, c, v, i => self.verify_batch_topk64(t, p, a, c, v, i));
        commit_verify(self, n => self.commit_verify(n));
        max_batch_size(self => self.max_batch_size());
        can_fit_slot(self, slot, n => self.can_fit_slot(slot, n));
        try_restore_prefix_slot(self, slot, ids, max_t, nl => self.try_restore_nvme_slot(slot, ids, max_t, nl));
        save_prefix_checkpoint_slot(self, slot, ids => self.save_nvme_slot(slot, ids));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => self.forward_chunk_slot(slot, ids, pos, cl, wl, false, MoePass::Prefill));
        decode_batch_topk64(self, sl, t, p, v, i => self.forward_batch_decode(sl, t, p, v, i));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn prefill_aux_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.forward_topk64(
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
        self.reset_all_state()?;
        if let Some(e) = self.eagle3.as_mut() {
            e.0.reset_kv();
        }
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.reset_single_slot(slot)?;
        if slot == 0 {
            if let Some(e) = self.eagle3.as_mut() {
                e.0.reset_kv();
            }
        }
        Ok(())
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        PagedCausalTarget::dflash_target_ref(self)
    }

    fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        PagedCausalTarget::set_multimodal_inputs_slot(self, slot, prompt_len, max_gen, inputs)
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        PagedCausalTarget::set_working_set_frozen(self, frozen);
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
        let Some(mut eagle) = self.eagle3.take() else {
            return Ok(None);
        };
        let res = crate::drafters::eagle3_spec::run_eagle3_speculative(
            self,
            &mut eagle.0,
            eagle.1,
            req,
            max_gen,
            on_batch,
        );
        self.eagle3 = Some(eagle);
        res.map(Some)
    }
}

impl Drop for PagedCausalTarget {
    fn drop(&mut self) {
        self.flush_on_drop();
    }
}

#[cfg(test)]
mod offline_tests;
