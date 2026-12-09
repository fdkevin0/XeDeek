//! Unified Multi-Head Latent Attention (MLA) Sparse MoE runner (`GLM-4.7-Flash`, `DeepSeek-V3 / R1`).

mod forward;
mod loader;
mod state;

use std::path::Path;
use std::time::Instant;

use xedeek_core::ModelConfig;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, PrefixRestore};
use crate::models::nvme_cache::{
    copy_dev_slice_d2h_chunked, copy_dev_slice_h2d_chunked, l1_lcp_prefix_len,
};
use crate::EngineError;

use state::MlaMoeState;
pub use state::{
    MlaLoadOptions, MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
};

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

    fn load_ms(&self) -> f64 {
        self.state.load_ms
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

        if let Some(meta) = st
            .nvme_cache
            .find_longest(prompt_ids, max_restore_tokens, need_logits)
        {
            let t0 = Instant::now();
            let (n_tok, n_layers) = (meta.token_count as usize, st.layers.len());
            let (c_i8_l, c_sc_l, k_pe_l) = (
                n_tok * MLA_KV_LORA_RANK,
                n_tok * MLA_KV_GROUPS * 2,
                n_tok * MLA_ROPE_DIM * 2,
            );
            let layer_stride = c_i8_l + c_sc_l + k_pe_l;
            if let Some(blob) = st.nvme_cache.load_bytes(&meta, n_layers * layer_stride) {
                let list = st.runtime.compute()?;
                for (l, lw) in st.layers.iter().enumerate() {
                    let base = l * layer_stride;
                    copy_dev_slice_h2d_chunked(
                        &mut st.kv_arena,
                        list,
                        lw.kv_c_i8,
                        &blob[base..base + c_i8_l],
                        &mut st.ws.h_nvme_stage,
                    )?;
                    copy_dev_slice_h2d_chunked(
                        &mut st.kv_arena,
                        list,
                        lw.kv_c_sc,
                        &blob[base + c_i8_l..base + c_i8_l + c_sc_l],
                        &mut st.ws.h_nvme_stage,
                    )?;
                    copy_dev_slice_h2d_chunked(
                        &mut st.kv_arena,
                        list,
                        lw.kv_k_pe,
                        &blob[base + c_i8_l + c_sc_l..base + layer_stride],
                        &mut st.ws.h_nvme_stage,
                    )?;
                }
                st.cached_tokens.clear();
                st.cached_tokens.extend_from_slice(&meta.tokens);
                return Ok(PrefixRestore {
                    cache_tier: 2,
                    cached_tokens: n_tok,
                    restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    exact_next_token: meta.has_next_token.then_some(meta.next_token),
                });
            }
        }

        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint(&mut self, prefix_tokens: &[i32]) -> Result<(), EngineError> {
        let st = &mut self.state;
        if !st.nvme_cache.enabled()
            || prefix_tokens.is_empty()
            || st.cached_tokens.len() < prefix_tokens.len()
            || &st.cached_tokens[..prefix_tokens.len()] != prefix_tokens
            || st.nvme_cache.has_exact(prefix_tokens, false)
        {
            return Ok(());
        }
        let (n_tok, n_layers) = (prefix_tokens.len(), st.layers.len());
        let layer_stride = n_tok * (MLA_KV_LORA_RANK + MLA_KV_GROUPS * 2 + MLA_ROPE_DIM * 2);
        let mut blob = Vec::with_capacity(n_layers * layer_stride);
        let list = st.runtime.compute()?;
        for lw in &st.layers {
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_c_i8,
                n_tok * MLA_KV_LORA_RANK,
                &mut st.ws.h_nvme_stage,
                &mut blob,
            )?;
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_c_sc,
                n_tok * MLA_KV_GROUPS * 2,
                &mut st.ws.h_nvme_stage,
                &mut blob,
            )?;
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_k_pe,
                n_tok * MLA_ROPE_DIM * 2,
                &mut st.ws.h_nvme_stage,
                &mut blob,
            )?;
        }
        st.nvme_cache.store_bytes(prefix_tokens, blob, None);
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.state.cached_tokens.clear();
        self.state.nvme_cache.flush();
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        forward::prefill_tokens(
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
        forward::forward_chunk(&mut self.state, &[token_id], pos, true, want_logits)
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
