//! `openai/gpt-oss-20b` (`MXFP4_G32` + `head_dim=64` SWA/Sink + YaRN RoPE) runner.

mod forward;
mod loader;
mod state;

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, PrefixRestore};
use crate::EngineError;

pub use state::{GptOssLoadOptions, GptOssTarget};

impl GptOssTarget {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }
}

impl CausalTarget for GptOssTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.num_experts as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant: "mxfp4_g32".into(),
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_used_bytes,
            dflash2_enabled: false,
        }
    }

    fn load_ms(&self) -> f64 {
        self.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle()?;
        Ok(())
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.cached_tokens.clear();
        self.kv_high_water = 0;
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        if cap == 0 || self.cached_tokens.is_empty() {
            return Ok(PrefixRestore::default());
        }
        let lcp = self
            .cached_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(cap);
        if lcp == 0 {
            return Ok(PrefixRestore::default());
        }
        // SWA ring holds `[kv_high_water - swa_ring_cap .. kv_high_water)`; ensure the full
        // `[lcp - swa_window .. lcp)` window required by tokens at `>= lcp` is still intact.
        let swa_window = self.cfg.swa_window_size as usize;
        if self.swa_ring_cap > 0 && self.kv_high_water > self.swa_ring_cap {
            let oldest_valid = self.kv_high_water - self.swa_ring_cap;
            if lcp.saturating_sub(swa_window) < oldest_valid {
                return Ok(PrefixRestore::default());
            }
        }
        self.cached_tokens.truncate(lcp);
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: lcp,
            restore_ms: 0.0,
            exact_next_token: None,
        })
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.kv_high_water = 0;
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
        self.forward_chunk(&[token_id], pos, true, want_logits)
    }
}

/// High-level Safe Rust runner for `openai/gpt-oss-20b` (`MXFP4_G32`).
pub type GptOssRunner = ManagedCausalEngine<GptOssTarget>;

impl GptOssRunner {
    /// Loads a `GptOssMoe` HuggingFace Safetensors directory 100% into VRAM.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &GptOssLoadOptions) -> Result<Self, EngineError> {
        let target = GptOssTarget::load(hf_dir.as_ref(), opts)?;
        Ok(Self::new(target))
    }
}
