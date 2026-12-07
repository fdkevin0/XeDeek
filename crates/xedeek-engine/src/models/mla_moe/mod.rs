//! Unified Multi-Head Latent Attention (MLA) Sparse MoE runner (`GLM-4.7-Flash`, `DeepSeek-V3 / R1`).

mod forward;
mod loader;
mod moe_exec;
mod state;

use std::path::Path;
use std::time::Instant;

use xedeek_core::ModelConfig;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, PrefixRestore};
use crate::EngineError;

use state::{copy_dev_slice_d2h_chunked, copy_dev_slice_h2d_chunked, MlaL2Snapshot, MlaMoeState};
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
    pub const fn hot_cap(&self) -> usize {
        self.state.hot_cap
    }
}

impl CausalTarget for MlaMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let st = &self.state;
        let moe_quant = format!("{:?}/{:?}", st.gu_quant, st.dn_quant).to_ascii_lowercase();
        ModelRuntimeInfo {
            model_name: st.model_name.clone(),
            max_ctx: st.max_ctx as i32,
            hot_cap: st.hot_cap as i32,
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
        moe_exec::flush_pending_mla_promotions(&mut self.state)?;
        self.state.runtime.enter_idle()?;
        Ok(())
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        moe_exec::flush_pending_mla_promotions(&mut self.state)?;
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
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        if cap > 0 && !st.cached_tokens.is_empty() {
            let lcp = st
                .cached_tokens
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(cap);
            if lcp > 0 {
                st.cached_tokens.truncate(lcp);
                return Ok(PrefixRestore {
                    cache_tier: 1,
                    cached_tokens: lcp,
                    restore_ms: 0.0,
                    exact_next_token: None,
                });
            }
        }

        if let Some(snap) = st
            .l2_cache
            .match_longest(prompt_ids, max_restore_tokens, need_logits)
        {
            let t0 = Instant::now();
            let n_tok = snap.tokens.len();
            let c_i8_per_l = n_tok * MLA_KV_LORA_RANK;
            let c_sc_per_l = n_tok * MLA_KV_GROUPS * 2;
            let k_pe_per_l = n_tok * MLA_ROPE_DIM * 2;
            let list = st.runtime.compute()?;
            for (l, lw) in st.layers.iter().enumerate() {
                copy_dev_slice_h2d_chunked(
                    &mut st.kv_arena,
                    list,
                    lw.kv_c_i8,
                    &snap.c_kv_i8[l * c_i8_per_l..(l + 1) * c_i8_per_l],
                    &mut st.ws.h_l2_stage,
                )?;
                copy_dev_slice_h2d_chunked(
                    &mut st.kv_arena,
                    list,
                    lw.kv_c_sc,
                    &snap.c_kv_sc[l * c_sc_per_l..(l + 1) * c_sc_per_l],
                    &mut st.ws.h_l2_stage,
                )?;
                copy_dev_slice_h2d_chunked(
                    &mut st.kv_arena,
                    list,
                    lw.kv_k_pe,
                    &snap.k_pe_f16[l * k_pe_per_l..(l + 1) * k_pe_per_l],
                    &mut st.ws.h_l2_stage,
                )?;
            }
            st.cached_tokens.clear();
            st.cached_tokens.extend_from_slice(&snap.tokens);
            return Ok(PrefixRestore {
                cache_tier: 2,
                cached_tokens: n_tok,
                restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
                exact_next_token: snap.exact_next_token,
            });
        }

        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint(&mut self, prefix_tokens: &[i32]) -> Result<(), EngineError> {
        let st = &mut self.state;
        if !st.l2_cache.enabled()
            || prefix_tokens.is_empty()
            || st.cached_tokens.len() < prefix_tokens.len()
            || &st.cached_tokens[..prefix_tokens.len()] != prefix_tokens
        {
            return Ok(());
        }
        let n_tok = prefix_tokens.len();
        let n_layers = st.layers.len();
        let mut c_kv_i8 = Vec::with_capacity(n_layers * n_tok * MLA_KV_LORA_RANK);
        let mut c_kv_sc = Vec::with_capacity(n_layers * n_tok * MLA_KV_GROUPS * 2);
        let mut k_pe_f16 = Vec::with_capacity(n_layers * n_tok * MLA_ROPE_DIM * 2);
        let list = st.runtime.compute()?;
        for lw in &st.layers {
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_c_i8,
                n_tok * MLA_KV_LORA_RANK,
                &mut st.ws.h_l2_stage,
                &mut c_kv_i8,
            )?;
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_c_sc,
                n_tok * MLA_KV_GROUPS * 2,
                &mut st.ws.h_l2_stage,
                &mut c_kv_sc,
            )?;
            copy_dev_slice_d2h_chunked(
                &st.kv_arena,
                list,
                lw.kv_k_pe,
                n_tok * MLA_ROPE_DIM * 2,
                &mut st.ws.h_l2_stage,
                &mut k_pe_f16,
            )?;
        }
        let _ = st.l2_cache.insert(MlaL2Snapshot {
            tokens: prefix_tokens.to_vec(),
            c_kv_i8,
            c_kv_sc,
            k_pe_f16,
            exact_next_token: None,
            lru_tick: 0,
        });
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.state.cached_tokens.clear();
        self.state.l2_cache.clear();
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
        let target = MlaMoeTarget::load(hf_dir.as_ref(), opts)?;
        Ok(Self::new(target))
    }
}
