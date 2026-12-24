//! Looped `Inkling-2-Mini` runner.

pub(crate) mod forward;
pub(crate) mod loader;
pub(crate) mod state;

use xedeek_core::ModelConfig;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::CausalTarget;
use crate::EngineError;

pub use state::{InklingLoadOptions, InklingRunner};

impl InklingRunner {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Target weight + KV + workspace VRAM in bytes.
    #[must_use]
    pub const fn target_vram_bytes(&self) -> u64 {
        self.weight_vram_bytes + self.kv_vram_bytes + self.workspace_vram_bytes
    }
}

impl CausalTarget for InklingRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let vram_used_bytes = self.target_vram_bytes();
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::Nvfp4G16
                || lw.experts_dn_quant == xedeek_core::TensorDType::Nvfp4G16
        });
        let has_w4a16 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::W4A16G128
                || lw.experts_dn_quant == xedeek_core::TensorDType::W4A16G128
        });
        let moe_quant = match (has_nvfp4, has_w4a16) {
            (true, true) => "mixed_nvfp4_w4a16",
            (true, false) => "nvfp4_g16",
            _ => "w4a16_g128",
        };
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.num_experts as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant: moe_quant.into(),
            vram_used_bytes,
            vram_cap_bytes: vram_used_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        reset_state(self => InklingRunner::reset_state(self));
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.decode_one_token(tok, pos, wl));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }
}
