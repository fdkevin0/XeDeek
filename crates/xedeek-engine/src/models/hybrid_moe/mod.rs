//! Hybrid GPU-hot + Zen 4 CPU-cold Sparse MoE runner (`Qwen3-30B-A3B` `128E/top8`).
//!
//! Reuses `crate::causal_actor` (`ManagedCausalEngine`), [`CausalTarget`],
//! `PagedKvDevice`, `LmHeadDevice`, `AuxCaptureBuf`, `DFlashTargetRef`, and the shared
//! `HybridMoeExec` engine.

mod forward;
mod hot_order;
mod loader;
pub mod types;
mod workspace;

use std::path::Path;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DFlashTargetRef, PrefixRestore, SpecDecodeConfig};
use crate::models::causal::{load_dflash2_for_target, make_dflash_target_ref};
use crate::models::hybrid_moe_exec::MoePass;
use crate::models::nvme_cache::{restore_paged_kv_nvme_slot, save_paged_kv_nvme_slot};
use crate::EngineError;

use forward::{
    commit_verify_impl, decode_one_impl, forward_batch_decode_impl, forward_topk64_impl,
    prefill_chunk_slot_impl, prefill_impl,
};
use loader::{load_state, HybridMoeState};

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
        let (total_routed, vram_hits, cpu_misses, eplb_promotions) =
            self.state.moe_exec.aggregate_stats();
        HybridMoeRuntimeStats {
            total_layer_tokens: self.state.total_layer_tokens,
            total_routed,
            vram_hits,
            cpu_misses,
            eplb_promotions,
        }
    }

    /// Returns active hot experts pinned in VRAM per layer.
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.state.moe_exec.runtime_meta().0
    }
}

/// Thread-safe Sparse MoE inference engine (`InferenceEngine` + `DFlash2Runner` + `PagedKvDevice`).
pub type HybridMoeRunner = ManagedCausalEngine<HybridMoeTarget>;

impl HybridMoeRunner {
    /// Loads a Sparse MoE HuggingFace Safetensors directory (e.g. `Qwen3-30B-A3B`) onto Arc A770 + Zen 4 CPU.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &HybridMoeOptions) -> Result<Self, EngineError> {
        Ok(Self::new(HybridMoeTarget::load(hf_dir, opts)?))
    }

    /// Loads a Sparse MoE HF target paired with a `DFlash2` speculative drafter HF directory.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        opts: &HybridMoeOptions,
        draft_dir: impl AsRef<Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = HybridMoeTarget::load(hf_dir.as_ref(), opts)?;
        let dflash2 = load_dflash2_for_target(
            &mut target.state.runtime,
            &target.state.lm_head,
            &target.state.cfg,
            draft_dir.as_ref(),
            hf_dir.as_ref(),
            target.state.max_ctx,
        )?;
        Self::with_dflash2(target, dflash2, spec_cfg)
    }
}

impl CausalTarget for HybridMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let s = &self.state;
        let (hot_cap, moe_vram, moe_quant) = s.moe_exec.runtime_meta();
        ModelRuntimeInfo {
            model_name: s.model_name.clone(),
            max_ctx: s.max_ctx as i32,
            hot_cap: hot_cap as i32,
            num_experts: s.cfg.num_experts as i32,
            moe_quant,
            vram_used_bytes: s.weight_vram_bytes
                + s.kv.vram_bytes()
                + s.lm_head.vram_bytes()
                + s.aux.vram_bytes()
                + s.ws.vram_bytes
                + moe_vram,
            vram_cap_bytes: s.vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.state.load_ms);
        prefill(self, ids, pos, cl, wl => prefill_impl(&mut self.state, ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => decode_one_impl(&mut self.state, tok, pos, wl));
        slot0_prefix_forward;
        clear_prefix_cache(self => self.state.nvme_cache.flush());
        commit_verify(self, n => commit_verify_impl(&mut self.state, n));
        max_batch_size(self => self.state.kv.max_slots());
        can_fit_slot(self, slot, n => self.state.kv.can_fit_tokens_slot(slot, n));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => prefill_chunk_slot_impl(&mut self.state, slot, ids, pos, cl, wl));
        decode_batch_topk64(self, sl, t, p, v, i => forward_batch_decode_impl(&mut self.state, sl, t, p, v, i));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.state
            .moe_exec
            .flush_and_save(self.state.hot_order_path.as_deref())?;
        self.state.runtime.enter_idle().map_err(EngineError::from)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.state.moe_exec.reset(true)?;
        self.state.kv.reset();
        self.state.last_verify_m = 0;
        self.state.last_verify_pos_start = 0;
        Ok(())
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        let s = &mut self.state;
        Some(make_dflash_target_ref(
            &mut s.runtime,
            &s.catalog,
            &s.embed_tokens_f16,
            &s.lm_head,
            &s.cfg,
        ))
    }

    fn prefill_aux_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        forward_topk64_impl(
            &mut self.state,
            tokens,
            pos_start,
            MoePass::Prefill,
            Some(aux_layer_ids),
            out_topk_vals,
            out_topk_ids,
        )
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
        forward_topk64_impl(
            &mut self.state,
            tokens,
            pos_start,
            MoePass::Verify,
            capture_aux.then_some(aux_layer_ids),
            out_topk_vals,
            out_topk_ids,
        )
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot == 0 {
            self.state.moe_exec.reset(false)?;
            self.state.last_verify_m = 0;
            self.state.last_verify_pos_start = 0;
        } else {
            self.state.moe_exec.flush_and_save(None)?;
        }
        self.state.kv.reset_slot(slot);
        Ok(())
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let list = self.state.runtime.compute()?;
        restore_paged_kv_nvme_slot(
            &self.state.nvme_cache,
            &mut self.state.kv,
            &mut self.state.nvme_stage,
            list,
            slot,
            prompt_ids,
            max_restore_tokens,
        )
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        let list = self.state.runtime.compute()?;
        save_paged_kv_nvme_slot(
            &self.state.nvme_cache,
            &self.state.kv,
            &mut self.state.nvme_stage,
            list,
            slot,
            tokens,
        )
    }
}

impl Drop for HybridMoeTarget {
    fn drop(&mut self) {
        let _ = self
            .state
            .moe_exec
            .flush_and_save(self.state.hot_order_path.as_deref());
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
        let proj = |lm, qkv, o| {
            types::projection_bytes(&cfg, cfg.vocab_size as usize, lm, [(qkv, o); 48]).unwrap()
        };
        let projections = proj(
            TensorDType::Q8_0,
            TensorDType::W4A16G128,
            TensorDType::W4A16G128,
        );
        let full = types::resolve_vram_budget(
            &cfg,
            &opts_full,
            projections,
            expert_bytes,
            2048,
            device_vram,
        )
        .unwrap();
        assert_eq!(full.hot_cap, 128);
        assert_eq!(full.shared_kv_pages, 32);

        let mixed = proj(TensorDType::F16, TensorDType::F16, TensorDType::W4A16G128);
        assert_eq!(mixed, 1_836_580_864);
        let native =
            types::resolve_vram_budget(&cfg, &opts_full, mixed, expert_bytes, 2048, device_vram)
                .unwrap();
        assert!(native.hot_cap < full.hot_cap);

        let opts_draft = HybridMoeOptions {
            vram_extra_reserve_bytes: 350 * 1024 * 1024,
            ..opts_full
        };
        let draft = types::resolve_vram_budget(
            &cfg,
            &opts_draft,
            projections,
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
        let projections = types::projection_bytes(
            &cfg,
            cfg.vocab_size as usize,
            TensorDType::W4A16G128,
            [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
        )
        .unwrap();
        let b1 = types::resolve_vram_budget(
            &cfg,
            &opts_b1,
            projections,
            expert_bytes,
            8192,
            device_vram,
        )
        .unwrap();
        let b4 = types::resolve_vram_budget(
            &cfg,
            &opts_b4,
            projections,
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

    #[test]
    fn resolve_vram_budget_accounts_for_gguf_w4a16_g32_asym_and_q8_non_expert_weights() {
        let cfg = ModelConfig {
            num_hidden_layers: 48,
            hidden_size: 2048,
            intermediate_size: 768,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 151_901, // exercises GGUF 64-row padding -> 151_936
            active_lm_head_vocab: 151_901,
            family: xedeek_core::ModelFamily::HybridMoe,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..Default::default()
        };
        cfg.validate().unwrap();

        // `W4A16G32Asym` (`5.00 bpw`): per expert `(2*768*2048 + 2048*768) * 5 / 8 = 2,949,120` B.
        let expert_bytes = 2_949_120;
        let under_est_w4_g128 = types::projection_bytes(
            &cfg,
            cfg.vocab_size as usize,
            TensorDType::W4A16G32Asym,
            [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
        )
        .unwrap();
        let exact_gguf_q8_qkv = types::projection_bytes(
            &cfg,
            (cfg.vocab_size as usize).next_multiple_of(64),
            TensorDType::Q8_0,
            [(TensorDType::Q8_0, TensorDType::Q8_0); 48],
        )
        .unwrap();
        assert!(exact_gguf_q8_qkv > under_est_w4_g128 + 300 * 1024 * 1024);

        let opts = HybridMoeOptions {
            max_ctx: 4096,
            vram_cap_bytes: Some(15_932_313_600),
            ..Default::default()
        };
        let device_vram = 16 * 1024 * 1024 * 1024u64;
        let old_plan = types::resolve_vram_budget(
            &cfg,
            &opts,
            under_est_w4_g128,
            expert_bytes,
            4096,
            device_vram,
        )
        .unwrap();
        let exact_plan = types::resolve_vram_budget(
            &cfg,
            &opts,
            exact_gguf_q8_qkv,
            expert_bytes,
            4096,
            device_vram,
        )
        .unwrap();
        assert!(exact_plan.hot_cap < old_plan.hot_cap);
        let kv_bytes = exact_plan.shared_kv_pages * 48 * 2 * (4 * 64 * 128 + 4 * 64 * 2);
        let total_budgeted = exact_gguf_q8_qkv
            + exact_plan.hot_cap * 48 * expert_bytes
            + kv_bytes
            + 32 * 1024 * 1024;
        assert!((total_budgeted as u64) <= exact_plan.vram_cap_bytes);
    }
}
