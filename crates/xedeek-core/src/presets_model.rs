//! Built-in architecture presets for [`crate::ModelConfig`].

use crate::{AttnGateType, ModelConfig, ModelFamily, MoeConfig, ResidualConfig, TokenMixerConfig};

impl ModelConfig {
    /// Qwen3.8-Flash-Next 180B hybrid GDN / QSA / MoE / Hyper-Connections / PLE preset.
    #[must_use]
    pub fn qwen38_flash_next() -> Self {
        Self {
            family: ModelFamily::FlashNextMoe,
            num_hidden_layers: 48,
            hidden_size: 2560,
            intermediate_size: 640,
            num_attention_heads: 24,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 248_320,
            active_lm_head_vocab: 248_320,
            max_position_embeddings: 262_144,
            rope_theta: 10_000_000.0,
            mixer: TokenMixerConfig {
                full_attn_stride: 4,
                gdn_num_k_heads: 16,
                gdn_num_v_heads: 48,
                gdn_head_dim: 128,
                gdn_conv_k: 4,
                partial_rotary_dim: 64,
                attn_gate_type: AttnGateType::Sigmoid,
                gdn_gate_type: AttnGateType::Sigmoid,
                qsa_indexer_heads: 4,
                qsa_indexer_head_dim: 128,
                qsa_compress: 4,
                qsa_budget: 2048,
                ..TokenMixerConfig::default()
            },
            residual: ResidualConfig {
                hc_count: 4,
                hc_lowrank: 320,
                ple_layer: 1,
                ple_ngram: 3,
                ple_heads: 16,
                ple_dim: 160,
                ..ResidualConfig::default()
            },
            moe: MoeConfig {
                num_experts: 512,
                num_experts_per_tok: 10,
                moe_intermediate_size: 640,
                num_shared_experts: 1,
                shared_inter: 640,
                ..MoeConfig::default()
            },
            ..Self::default()
        }
    }

    /// Qwen4-35B-A3B hybrid GDN / QSA / 256E MoE / Hyper-Connections / PLE preset.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        let mut c = Self::qwen38_flash_next();
        (c.num_hidden_layers, c.hidden_size, c.intermediate_size) = (40, 2048, 512);
        (c.num_attention_heads, c.max_position_embeddings) = (16, 1_048_576);
        c.mixer.gdn_num_v_heads = 32;
        (c.residual.hc_lowrank, c.residual.ple_dim) = (256, 128);
        (c.moe.num_experts, c.moe.num_experts_per_tok) = (256, 8);
        (c.moe.moe_intermediate_size, c.moe.shared_inter) = (512, 512);
        c
    }
}
