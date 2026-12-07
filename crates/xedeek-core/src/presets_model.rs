//! Built-in architecture presets for [`crate::ModelConfig`].

use crate::{AttnGateType, ModelConfig, ModelFamily};

impl ModelConfig {
    /// Qwen3-0.6B dense draft preset (default `pruned_vocab = 24576`).
    #[must_use]
    pub fn qwen3_0_6b(pruned_vocab: u32) -> Self {
        Self {
            family: ModelFamily::Qwen3Dense,
            num_hidden_layers: 28,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            active_lm_head_vocab: pruned_vocab,
            tie_word_embeddings: true,
            ..Self::default()
        }
    }

    /// Qwen3-8B dense preset.
    #[must_use]
    pub fn qwen3_8b() -> Self {
        Self {
            family: ModelFamily::Qwen3Dense,
            num_hidden_layers: 36,
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            ..Self::default()
        }
    }

    /// Qwen3-14B dense preset.
    #[must_use]
    pub fn qwen3_14b() -> Self {
        Self {
            family: ModelFamily::Qwen3Dense,
            num_hidden_layers: 40,
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_attention_heads: 40,
            num_key_value_heads: 8,
            ..Self::default()
        }
    }

    /// Qwen3-14B EAGLE-3 single-layer drafter preset.
    #[must_use]
    pub fn qwen3_14b_eagle3(draft_vocab: u32, norm_before_res: bool) -> Self {
        Self {
            family: ModelFamily::Eagle3Draft,
            num_hidden_layers: 1,
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_attention_heads: 40,
            num_key_value_heads: 8,
            active_lm_head_vocab: draft_vocab,
            norm_before_residual: norm_before_res,
            has_qk_norm: false,
            qkv_input_dim: 10_240,
            num_aux_layers: 3,
            aux_layer_ids: [2, 20, 37, 0, 0, 0, 0, 0],
            ..Self::default()
        }
    }

    /// Qwen3-30B-A3B Sparse MoE preset.
    #[must_use]
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            family: ModelFamily::HybridMoe,
            num_hidden_layers: 48,
            hidden_size: 2048,
            intermediate_size: 768,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..Self::default()
        }
    }

    /// Inkling-2-Mini looped Sparse MoE preset.
    #[must_use]
    pub fn inkling2_mini() -> Self {
        Self {
            family: ModelFamily::InklingLoopedMoe,
            num_hidden_layers: 24,
            hidden_size: 2304,
            intermediate_size: 1152,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            vocab_size: 201_024,
            active_lm_head_vocab: 201_024,
            max_position_embeddings: 1_048_576,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 1152,
            loop_start_layer: 6,
            loop_end_layer: 18,
            loop_count: 3,
            swa_window_size: 1024,
            global_attn_stride: 6,
            sconv_taps: 4,
            controller_rank: 64,
            swiglu_gate_cap: 4.0,
            swiglu_up_cap: 25.0,
            final_logit_softcap: 30.0,
            qk_clip: 22.627,
            rel_pos_clip: 8.0,
            ..Self::default()
        }
    }

    /// Qwen3.8-27B hybrid GDN + Full attention preset.
    #[must_use]
    pub fn qwen38_27b() -> Self {
        Self {
            family: ModelFamily::Qwen38Dense,
            num_hidden_layers: 64,
            hidden_size: 5120,
            intermediate_size: 17_408,
            num_attention_heads: 24,
            num_key_value_heads: 4,
            head_dim: 256,
            vocab_size: 248_320,
            active_lm_head_vocab: 248_320,
            max_position_embeddings: 262_144,
            rope_theta: 10_000_000.0,
            full_attn_stride: 4,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 48,
            gdn_head_dim: 128,
            gdn_conv_k: 4,
            partial_rotary_dim: 64,
            attn_gate_type: AttnGateType::Swish,
            gdn_gate_type: AttnGateType::Swish,
            ..Self::default()
        }
    }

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
            num_experts: 512,
            num_experts_per_tok: 10,
            moe_intermediate_size: 640,
            num_shared_experts: 1,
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
            hc_count: 4,
            hc_lowrank: 320,
            shared_inter: 640,
            ple_layer: 1,
            ple_ngram: 3,
            ple_heads: 16,
            ple_dim: 160,
            ..Self::default()
        }
    }

    /// Qwen4-35B-A3B hybrid GDN / QSA / 256E MoE / Hyper-Connections / PLE preset.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            family: ModelFamily::FlashNextMoe,
            num_hidden_layers: 40,
            hidden_size: 2048,
            intermediate_size: 512,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 248_320,
            active_lm_head_vocab: 248_320,
            max_position_embeddings: 1_048_576,
            rope_theta: 10_000_000.0,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            num_shared_experts: 1,
            full_attn_stride: 4,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 32,
            gdn_head_dim: 128,
            gdn_conv_k: 4,
            partial_rotary_dim: 64,
            attn_gate_type: AttnGateType::Sigmoid,
            gdn_gate_type: AttnGateType::Sigmoid,
            qsa_indexer_heads: 4,
            qsa_indexer_head_dim: 128,
            qsa_compress: 4,
            qsa_budget: 2048,
            hc_count: 4,
            hc_lowrank: 256,
            shared_inter: 512,
            ple_layer: 1,
            ple_ngram: 3,
            ple_heads: 16,
            ple_dim: 128,
            ..Self::default()
        }
    }

    /// OpenAI `gpt-oss-20b` (`21B-A3.6B`) native `MXFP4_G32` Sparse MoE preset.
    #[must_use]
    pub fn gpt_oss_20b() -> Self {
        Self {
            family: ModelFamily::GptOssMoe,
            num_hidden_layers: 24,
            hidden_size: 2880,
            intermediate_size: 2880,
            num_attention_heads: 64,
            num_key_value_heads: 8,
            head_dim: 64,
            vocab_size: 201_088,
            active_lm_head_vocab: 201_088,
            max_position_embeddings: 131_072,
            rms_norm_eps: 1e-5,
            rope_theta: 150_000.0,
            has_qk_norm: false,
            num_experts: 32,
            num_experts_per_tok: 4,
            moe_intermediate_size: 2880,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            swa_window_size: 128,
            global_attn_stride: 2,
            has_attention_bias: true,
            swiglu_limit: 7.0,
            rope_yarn: Some(crate::RopeYarnParams {
                factor: 32.0,
                original_max_pos: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                truncate: false,
                ..crate::RopeYarnParams::default()
            }),
            ..Self::default()
        }
    }

    /// `zai-org/GLM-4.7-Flash` (`30B-A3B`, `glm4_moe_lite`) Unified MLA Sparse MoE preset.
    #[must_use]
    pub fn glm47_flash() -> Self {
        Self {
            family: ModelFamily::MlaMoe,
            num_hidden_layers: 47,
            hidden_size: 2048,
            intermediate_size: 10_240,
            num_attention_heads: 20,
            num_key_value_heads: 20,
            head_dim: 256,
            vocab_size: 154_880,
            active_lm_head_vocab: 154_880,
            max_position_embeddings: 202_752,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            has_qk_norm: false,
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1536,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            num_shared_experts: 1,
            shared_inter: 1536,
            router_use_sigmoid: true,
            q_lora_rank: 768,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            first_k_dense_replace: 1,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 1.8,
            rope_interleave: true,
            mscale_all_dim: 0.0,
            ..Self::default()
        }
    }

    /// `deepseek-ai/DeepSeek-V3` (`671B-A37B`, `deepseek_v3`) Unified MLA Sparse MoE preset.
    #[must_use]
    pub fn deepseek_v3() -> Self {
        Self {
            family: ModelFamily::MlaMoe,
            num_hidden_layers: 61,
            hidden_size: 7168,
            intermediate_size: 18_432,
            num_attention_heads: 128,
            num_key_value_heads: 128,
            head_dim: 192,
            vocab_size: 129_280,
            active_lm_head_vocab: 129_280,
            max_position_embeddings: 163_840,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            has_qk_norm: false,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 2048,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            num_shared_experts: 1,
            shared_inter: 2048,
            router_use_sigmoid: true,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            first_k_dense_replace: 3,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            rope_interleave: true,
            mscale_all_dim: 1.0,
            rope_yarn: Some(crate::RopeYarnParams {
                factor: 40.0,
                original_max_pos: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                truncate: true,
                mscale: 1.0,
                mscale_all_dim: 1.0,
            }),
            ..Self::default()
        }
    }
}
