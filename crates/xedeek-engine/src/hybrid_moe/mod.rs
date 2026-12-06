//! Hybrid GPU-hot + Zen 4 CPU-cold Sparse MoE runner (`Qwen3-30B-A3B` `128E/top8`).
//!
//! Reuses [`crate::causal_actor`] (`ManagedCausalEngine`), [`CausalTarget`],
//! `PagedKvDevice`, `LmHeadDevice`, `AuxCaptureBuf`, `DFlashTargetRef`, owned
//! `OwnedExpertStore`, and dense attention / MoE kernel dispatch helpers.

mod forward;
mod hot_order;
mod loader;
mod moe_exec;
mod moe_prefill_eplb;
pub mod types;
mod workspace;

use std::path::Path;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DFlashTargetRef, PrefixRestore, SpecDecodeConfig};
use crate::dflash2::DFlash2Runner;
use crate::EngineError;

use forward::{
    commit_verify_impl, decode_one_impl, forward_batch_decode_impl, prefill_chunk_slot_impl,
    prefill_impl, verify_batch_impl,
};
use hot_order::save_persisted_hot_order;
use loader::{load_state, HybridMoeState};
use moe_prefill_eplb::{commit_eplb_routes, flush_pending_promotions};

pub use types::{HybridMoeOptions, HybridMoeRuntimeStats, MAX_HYBRID_MOE_BATCH_SIZE};

/// Pure Safe Rust `Qwen3-30B-A3B` (`128E/top8`) target engine implementing [`CausalTarget`].
pub struct HybridMoeTarget {
    state: HybridMoeState,
}

impl HybridMoeTarget {
    /// Loads a Sparse MoE HuggingFace Safetensors directory onto Arc A770 + Zen 4 CPU.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &HybridMoeOptions) -> Result<Self, EngineError> {
        Ok(Self {
            state: load_state(hf_dir, opts)?,
        })
    }

    /// Returns cumulative MoE routing and EPLB statistics.
    #[must_use]
    pub fn runtime_stats(&self) -> HybridMoeRuntimeStats {
        let mut agg = HybridMoeRuntimeStats {
            total_layer_tokens: self.state.total_layer_tokens,
            ..Default::default()
        };
        for l in 0..self.state.cfg.num_hidden_layers {
            if let Ok(st) = self.state.residency.stats(l) {
                agg.total_routed += st.total_routed;
                agg.vram_hits += st.vram_hits;
                agg.cpu_misses += st.cpu_misses;
                agg.eplb_promotions += st.decode_promotions + st.prefill_promotions;
            }
        }
        agg
    }

    /// Returns active hot experts pinned in VRAM per layer.
    #[must_use]
    pub const fn hot_cap(&self) -> usize {
        self.state.hot_cap
    }

    fn load_dflash2(
        &mut self,
        draft_dir: impl AsRef<Path>,
        target_hf_dir: impl AsRef<Path>,
    ) -> Result<DFlash2Runner, EngineError> {
        let ctx = self.state.runtime.context().clone();
        let lm_dtype = self.state.lm_head.dtype();
        let list = self.state.runtime.compute()?;
        DFlash2Runner::load_with_ctx_and_target(
            &ctx,
            list,
            draft_dir,
            Some((target_hf_dir.as_ref(), lm_dtype)),
            self.state.max_ctx,
        )
    }
}

/// Thread-safe Sparse MoE inference engine (`InferenceEngine` + `DFlash2Runner` + `PagedKvDevice`).
pub type HybridMoeRunner = ManagedCausalEngine<HybridMoeTarget>;

impl HybridMoeRunner {
    /// Loads a Sparse MoE HuggingFace Safetensors directory (e.g. `Qwen3-30B-A3B`) onto Arc A770 + Zen 4 CPU.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &HybridMoeOptions) -> Result<Self, EngineError> {
        let target = HybridMoeTarget::load(hf_dir, opts)?;
        Ok(Self::new(target))
    }

    /// Loads a Sparse MoE HF target paired with a `DFlash2` speculative drafter HF directory.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        opts: &HybridMoeOptions,
        draft_dir: impl AsRef<Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let mut target = HybridMoeTarget::load(hf_dir.as_ref(), opts)?;
        let dflash2 = target.load_dflash2(draft_dir, hf_dir.as_ref())?;
        Self::with_dflash2(target, dflash2, spec_cfg)
    }
}

impl CausalTarget for HybridMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let s = &self.state;
        let moe_quant = if s.gu_quant == s.dn_quant {
            s.gu_quant.label().to_string()
        } else {
            format!("{}+{}", s.gu_quant.label(), s.dn_quant.label())
        };
        ModelRuntimeInfo {
            model_name: s.model_name.clone(),
            max_ctx: s.max_ctx as i32,
            hot_cap: s.hot_cap as i32,
            num_experts: s.cfg.num_experts as i32,
            moe_quant,
            vram_used_bytes: s.weight_vram_bytes
                + s.kv.vram_bytes()
                + s.lm_head.vram_bytes()
                + s.aux.vram_bytes()
                + s.ws.vram_bytes,
            vram_cap_bytes: s.vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    fn load_ms(&self) -> f64 {
        self.state.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        flush_pending_promotions(&mut self.state)?;
        if let Some(ref path) = self.state.hot_order_path {
            let _ = save_persisted_hot_order(path, &self.state.residency);
        }
        self.state.runtime.enter_idle().map_err(EngineError::from)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        flush_pending_promotions(&mut self.state)?;
        self.state.kv.reset();
        self.state.residency.reset_prefill_window(0);
        self.state.last_verify_m = 0;
        self.state.last_verify_pos_start = 0;
        self.state.last_verify_routes_pending = false;
        Ok(())
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        prefill_impl(
            &mut self.state,
            prompt_ids,
            pos_start,
            compute_last,
            want_logits,
        )
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        decode_one_impl(&mut self.state, token_id, pos, want_logits)
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        let l2_ids = self.state.kv.match_l2_prefix(prompt_ids, cap);
        if l2_ids.is_empty() {
            return Ok(PrefixRestore::default());
        }
        let t0 = std::time::Instant::now();
        let list = self.state.runtime.compute()?;
        let cached_tokens = self.state.kv.restore_l2_pages(list, &l2_ids)?;
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: None,
        })
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        if !self.state.kv.l2_enabled() {
            return Ok(());
        }
        let list = self.state.runtime.compute()?;
        let _ = self.state.kv.save_l2_pages(list, tokens)?;
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.state.kv.clear_l2();
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(DFlashTargetRef {
            runtime: &mut self.state.runtime,
            catalog: &self.state.catalog,
            embed_mmap: &self.state.embed_tokens_f16,
            lm_head_w: self.state.lm_head.weight_addr(),
            lm_head_s: self.state.lm_head.scale_addr(),
            lm_head_dtype: self.state.lm_head.dtype(),
            lm_head_global_scale: self.state.lm_head.global_scale(),
            vocab_size: self.state.cfg.vocab_size,
            active_vocab: self.state.cfg.active_lm_head_vocab,
            logits_f32_scratch: Some(self.state.lm_head.logits_f32_addr()),
        })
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
        if self.state.last_verify_routes_pending && self.state.last_verify_m > 0 {
            let prev_m = self.state.last_verify_m;
            commit_eplb_routes(&mut self.state, prev_m)?;
        }
        verify_batch_impl(
            &mut self.state,
            tokens,
            pos_start,
            aux_layer_ids,
            capture_aux,
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        commit_verify_impl(&mut self.state, n_valid)
    }

    fn max_batch_size(&self) -> usize {
        self.state.kv.max_slots()
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.state.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        flush_pending_promotions(&mut self.state)?;
        self.state.kv.reset_slot(slot);
        if slot == 0 {
            self.state.last_verify_m = 0;
            self.state.last_verify_pos_start = 0;
            self.state.last_verify_routes_pending = false;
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
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        let l2_ids = self.state.kv.match_l2_prefix(prompt_ids, cap);
        if l2_ids.is_empty() {
            return Ok(PrefixRestore::default());
        }
        let t0 = std::time::Instant::now();
        let list = self.state.runtime.compute()?;
        let cached_tokens = self.state.kv.restore_l2_pages_slot(slot, list, &l2_ids)?;
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: None,
        })
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if !self.state.kv.l2_enabled() {
            return Ok(());
        }
        let list = self.state.runtime.compute()?;
        let _ = self.state.kv.save_l2_pages_slot(slot, list, tokens)?;
        Ok(())
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        prefill_chunk_slot_impl(
            &mut self.state,
            slot,
            chunk_ids,
            pos_start,
            compute_last,
            want_logits,
        )
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        forward_batch_decode_impl(
            &mut self.state,
            slots,
            tokens,
            positions,
            out_topk_vals,
            out_topk_ids,
        )
    }
}

impl Drop for HybridMoeTarget {
    fn drop(&mut self) {
        let _ = flush_pending_promotions(&mut self.state);
        if let Some(ref path) = self.state.hot_order_path {
            let _ = save_persisted_hot_order(path, &self.state.residency);
        }
        let _ = self.state.runtime.enter_idle();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::{ModelConfig, TensorDType};

    #[test]
    fn resolve_hot_capacity_fits_128_pure_gpu_and_drops_with_350mib_reserve() {
        let cfg = ModelConfig {
            num_hidden_layers: 48,
            hidden_size: 2048,
            intermediate_size: 768,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 151_936,
            active_lm_head_vocab: 151_936,
            family: xedeek_core::ModelFamily::HybridMoe,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..Default::default()
        };
        cfg.validate().unwrap();

        let expert_bytes = 2_433_024;
        let opts_full = HybridMoeOptions {
            max_ctx: 2048,
            vram_cap_bytes: Some(15_930_000_000),
            ..Default::default()
        };
        let device_vram = 16 * 1024 * 1024 * 1024u64;
        let full = types::resolve_vram_budget(
            &cfg,
            &opts_full,
            TensorDType::Q8_0,
            expert_bytes,
            2048,
            device_vram,
        )
        .unwrap();
        assert_eq!(full.hot_cap, 128);
        assert_eq!(full.shared_kv_pages, 32);

        let opts_draft = HybridMoeOptions {
            vram_extra_reserve_bytes: 350 * 1024 * 1024,
            ..opts_full
        };
        let draft = types::resolve_vram_budget(
            &cfg,
            &opts_draft,
            TensorDType::Q8_0,
            expert_bytes,
            2048,
            device_vram,
        )
        .unwrap();
        assert!(
            (120..128).contains(&draft.hot_cap),
            "unexpected cap_draft={}",
            draft.hot_cap
        );
    }

    #[test]
    fn resolve_vram_budget_uses_shared_kv_pool_preserving_hot_residency() {
        let cfg = ModelConfig {
            num_hidden_layers: 48,
            hidden_size: 2048,
            intermediate_size: 768,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 151_936,
            active_lm_head_vocab: 151_936,
            family: xedeek_core::ModelFamily::HybridMoe,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..Default::default()
        };
        cfg.validate().unwrap();
        let expert_bytes = 2_433_024;
        let device_vram = 16 * 1024 * 1024 * 1024u64;
        // 15.38 GiB usable cap on Arc A770 at B=4, max_ctx=8192 (Q8_0 KV, W4 LM head):
        // shared KV pool keeps all 128/128 experts resident while fitting >= 8192 shared tokens.
        let opts_b1 = HybridMoeOptions {
            max_ctx: 8192,
            max_batch_size: 1,
            vram_cap_bytes: Some(16_514_146_304),
            ..Default::default()
        };
        let opts_b4 = HybridMoeOptions {
            max_batch_size: 4,
            ..opts_b1.clone()
        };
        let b1 = types::resolve_vram_budget(
            &cfg,
            &opts_b1,
            TensorDType::W4A16G128,
            expert_bytes,
            8192,
            device_vram,
        )
        .unwrap();
        let b4 = types::resolve_vram_budget(
            &cfg,
            &opts_b4,
            TensorDType::W4A16G128,
            expert_bytes,
            8192,
            device_vram,
        )
        .unwrap();
        assert_eq!(b1.hot_cap, 128);
        assert_eq!(b4.hot_cap, 128);
        assert!(
            b4.shared_kv_pages >= 128 && b4.shared_kv_pages <= 512,
            "shared KV pool pages={} must hold >= max_ctx (128 pages) and <= B*max_ctx (512)",
            b4.shared_kv_pages
        );
    }
}
