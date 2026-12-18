//! Mistral 5 (`NemoChonk`, e.g. `mistralai/NemoChonk-Nano-95B-A7B-Preview`) Safe Rust runner.
//!
//! Features:
//! - Native lossless `MXFP4_G32` routed experts split between VRAM hot pool (`TinyLFU` + async BCS
//!   promotion) and host RAM cold store (`xedeek-cpu-moe` AVX-512/AVX2)
//! - FP32 3-stream Wide Residual state (avoids FP16 overflow at `L2 > 1200`)
//! - 32 GDP (Gated Delta Product, Householder `R=3`) layers with 0-spill GRF recurrence
//! - 8 DSA NoPE MQA-1 (`head_dim=256`, `n_kv_heads=1`) layers with Lightning Indexer + radix top-K
//! - Shortcut Latent MoE overlapping cold CPU `MXFP4_G32` evaluation with GPU mixer + shared expert
//! - Embedded Depth-3 MoE MTP layer (`mtp_layers.0`)

mod forward;
mod loader;
mod spec;
mod state;

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, CustomSpecOutput, PrefixRestore};
use crate::policy::hot_order::save_persisted_hot_order;
use crate::EngineError;

pub use state::{
    NemoChonkBlockProbe, NemoChonkLoadOptions, NemoChonkMtpOutput, NemoChonkProbeOutput,
    NemoChonkTarget,
};

impl NemoChonkTarget {
    /// Model configuration parsed from `params.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Hot `MXFP4_G32` experts pinned per MoE layer in VRAM.
    #[must_use]
    pub const fn hot_cap(&self) -> usize {
        self.hot_cap
    }

    /// Whether the embedded Depth-3 MoE MTP layer (`mtp_layers.0`) is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn flush_and_save_hot_order(&mut self) -> Result<(), EngineError> {
        self.drain_pending_promo()?;
        if let Some(ref path) = self.hot_order_path {
            if self.residency.stats(0).is_ok_and(|s| s.total_routed > 0) {
                let _ = save_persisted_hot_order(path, &self.residency);
            }
        }
        Ok(())
    }
}

impl CausalTarget for NemoChonkTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.hot_cap as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant: "mxfp4_g32".into(),
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            dflash2_enabled: self.has_mtp(),
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.forward_chunk(&[tok], pos, true, wl));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.flush_and_save_hot_order()?;
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.reset_recurrent_and_kv_state()
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_impl(prompt_ids, max_restore_tokens)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_impl(tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.gdp_checkpoint_len = 0;
        self.mtp_checkpoint_len = 0;
    }

    fn has_custom_speculative(&self) -> bool {
        self.has_mtp()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if !self.has_mtp() || max_gen <= 1 {
            return Ok(None);
        }
        self.generate_spec_mtp(req, max_gen, on_batch).map(Some)
    }
}

impl Drop for NemoChonkTarget {
    fn drop(&mut self) {
        let _ = self.flush_and_save_hot_order();
        let _ = self.runtime.enter_idle();
    }
}

/// High-level Safe Rust runner for Mistral 5 (`NemoChonk`).
pub type NemoChonkRunner = ManagedCausalEngine<NemoChonkTarget>;

impl NemoChonkRunner {
    /// Loads a Mistral 5 (`NemoChonk`) HuggingFace Safetensors directory into hybrid VRAM + host RAM.
    pub fn load(
        hf_dir: impl AsRef<Path>,
        opts: &NemoChonkLoadOptions,
    ) -> Result<Self, EngineError> {
        let target = NemoChonkTarget::load(hf_dir.as_ref(), opts)?;
        Ok(Self::new(target))
    }
}
