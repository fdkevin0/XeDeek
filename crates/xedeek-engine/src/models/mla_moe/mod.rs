//! Unified Multi-Head Latent Attention (MLA) Sparse MoE runner (`GLM-4.7-Flash`, `DeepSeek-V3 / R1`).

mod forward;
mod loader;
mod state;

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DevSlice, PrefixRestore};
use crate::models::hybrid_moe_exec::MoePass;
use crate::models::nvme_cache::{
    l1_lcp_prefix_len, restore_arena_segments, save_device_segments, SegmentSrc,
};
use crate::EngineError;

use state::{MlaLayerWeights, MlaMoeState};
pub use state::{
    MlaLoadOptions, MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
};

fn mla_kv_segments(layers: &[MlaLayerWeights], n_tok: usize) -> Vec<(DevSlice, usize)> {
    let (c_i8_l, c_sc_l, k_pe_l) = (
        n_tok * MLA_KV_LORA_RANK,
        n_tok * MLA_KV_GROUPS * 2,
        n_tok * MLA_ROPE_DIM * 2,
    );
    let mut segs = Vec::with_capacity(layers.len() * 3);
    for lw in layers {
        segs.push((lw.kv_c_i8, c_i8_l));
        segs.push((lw.kv_c_sc, c_sc_l));
        segs.push((lw.kv_k_pe, k_pe_l));
    }
    segs
}

/// Public [`CausalTarget`] facade for Unified MLA Sparse MoE models (`GLM-4.7-Flash`, `DeepSeek-V3`).
pub struct MlaMoeTarget {
    state: MlaMoeState,
}

impl MlaMoeTarget {
    /// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
    pub fn load(hf_dir: &Path, opts: &MlaLoadOptions) -> Result<Self, EngineError> {
        Ok(Self {
            state: loader::load_state(hf_dir, opts)?,
        })
    }

    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.state.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    /// Number of VRAM-pinned hot experts per MoE layer.
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.state.moe_exec.runtime_meta().0
    }
}

impl CausalTarget for MlaMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let st = &self.state;
        let (hot_cap, _, moe_quant) = st.moe_exec.runtime_meta();
        ModelRuntimeInfo {
            model_name: st.model_name.clone(),
            max_ctx: st.max_ctx as i32,
            hot_cap: hot_cap as i32,
            num_experts: st.cfg.num_experts as i32,
            moe_quant,
            vram_used_bytes: st.vram_used_bytes,
            vram_cap_bytes: st.vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.state.load_ms);
        prefill(self, ids, pos, cl, wl => forward::prefill_tokens(&mut self.state, ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => forward::forward_chunk(&mut self.state, &[tok], pos, true, wl, MoePass::Decode));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.state.moe_exec.flush_and_save(None)?;
        self.state.runtime.enter_idle()?;
        Ok(())
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.state.moe_exec.flush_and_save(None)?;
        self.state.cached_tokens.clear();
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let st = &mut self.state;
        let lcp = l1_lcp_prefix_len(&st.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp > 0 {
            st.cached_tokens.truncate(lcp);
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }

        if let Some((restore, tokens)) = restore_arena_segments(
            &st.nvme_cache,
            &mut st.kv_arena,
            &mut st.ws.h_nvme_stage,
            &mut st.runtime,
            prompt_ids,
            max_restore_tokens,
            need_logits,
            |n_tok| Some(mla_kv_segments(&st.layers, n_tok)),
        )? {
            st.cached_tokens.clear();
            st.cached_tokens.extend_from_slice(&tokens);
            return Ok(restore);
        }

        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint(&mut self, prefix_tokens: &[i32]) -> Result<(), EngineError> {
        let st = &mut self.state;
        if prefix_tokens.is_empty()
            || st.cached_tokens.len() < prefix_tokens.len()
            || &st.cached_tokens[..prefix_tokens.len()] != prefix_tokens
            || !st.nvme_cache.can_store_exact(prefix_tokens, false)
        {
            return Ok(());
        }
        let srcs: Vec<_> = mla_kv_segments(&st.layers, prefix_tokens.len())
            .into_iter()
            .map(|(slice, len)| SegmentSrc::ArenaSlice {
                arena: &st.kv_arena,
                slice,
                len,
            })
            .collect();
        save_device_segments(
            &st.nvme_cache,
            &mut st.runtime,
            &mut st.ws.h_nvme_stage,
            prefix_tokens,
            None,
            &srcs,
        )
    }

    fn clear_prefix_cache(&mut self) {
        self.state.cached_tokens.clear();
        self.state.nvme_cache.flush();
    }
}

/// High-level Safe Rust runner for Unified MLA Sparse MoE models (`GLM-4.7-Flash`, `DeepSeek-V3`).
pub type MlaMoeRunner = ManagedCausalEngine<MlaMoeTarget>;

impl MlaMoeRunner {
    /// Loads a `ModelFamily::MlaMoe` HuggingFace Safetensors directory.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &MlaLoadOptions) -> Result<Self, EngineError> {
        Ok(Self::new(MlaMoeTarget::load(hf_dir.as_ref(), opts)?))
    }
}
