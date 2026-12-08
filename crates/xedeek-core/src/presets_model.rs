//! Built-in architecture presets for [`crate::ModelConfig`].

use crate::{AttnGateType, ModelConfig, ModelFamily, RopeYarnParams};

impl ModelConfig {
    fn with_dims(
        mut self,
        layers: u32,
        hidden: u32,
        inter: u32,
        q_heads: u32,
        kv_heads: u32,
    ) -> Self {
        self.num_hidden_layers = layers;
        self.hidden_size = hidden;
        self.intermediate_size = inter;
        self.num_attention_heads = q_heads;
        self.num_key_value_heads = kv_heads;
        self
    }

    fn with_vocab(mut self, vocab: u32, max_pos: u32) -> Self {
        self.vocab_size = vocab;
        self.active_lm_head_vocab = vocab;
        self.max_position_embeddings = max_pos;
        self
    }

    fn with_moe(mut self, experts: u32, per_tok: u32, moe_inter: u32) -> Self {
        self.num_experts = experts;
        self.num_experts_per_tok = per_tok;
        self.moe_intermediate_size = moe_inter;
        self
    }

    /// Qwen3-0.6B dense draft preset (default `pruned_vocab = 24576`).
    #[must_use]
    pub fn qwen3_0_6b(pruned_vocab: u32) -> Self {
        Self {
            active_lm_head_vocab: pruned_vocab,
            tie_word_embeddings: true,
            ..Self::default().with_dims(28, 1024, 3072, 16, 8)
        }
    }

    /// Qwen3-8B dense preset.
    #[must_use]
    pub fn qwen3_8b() -> Self {
        Self::default().with_dims(36, 4096, 12_288, 32, 8)
    }

    /// Qwen3-14B dense preset.
    #[must_use]
    pub fn qwen3_14b() -> Self {
        Self::default().with_dims(40, 5120, 17_408, 40, 8)
    }

    /// Qwen3-14B EAGLE-3 single-layer drafter preset.
    #[must_use]
    pub fn qwen3_14b_eagle3(draft_vocab: u32, norm_before_res: bool) -> Self {
        Self {
            family: ModelFamily::Eagle3Draft,
            num_hidden_layers: 1,
            active_lm_head_vocab: draft_vocab,
            norm_before_residual: norm_before_res,
            has_qk_norm: false,
            qkv_input_dim: 10_240,
            num_aux_layers: 3,
            aux_layer_ids: [2, 20, 37, 0, 0, 0, 0, 0],
            ..Self::qwen3_14b()
        }
    }

    /// Qwen3-30B-A3B Sparse MoE preset.
    #[must_use]
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            family: ModelFamily::HybridMoe,
            ..Self::default()
                .with_dims(48, 2048, 768, 32, 4)
                .with_moe(128, 8, 768)
        }
    }

    /// Inkling-2-Mini looped Sparse MoE preset.
    #[must_use]
    pub fn inkling2_mini() -> Self {
        Self {
            family: ModelFamily::InklingLoopedMoe,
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
                .with_dims(24, 2304, 1152, 24, 8)
                .with_vocab(201_024, 1_048_576)
                .with_moe(128, 8, 1152)
        }
    }

    /// Qwen3.8-27B hybrid GDN + Full attention preset.
    #[must_use]
    pub fn qwen38_27b() -> Self {
        Self {
            family: ModelFamily::Qwen38Dense,
            head_dim: 256,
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
                .with_dims(64, 5120, 17_408, 24, 4)
                .with_vocab(248_320, 262_144)
        }
    }

    /// Qwen3.8-Flash-Next 180B hybrid GDN / QSA / MoE / Hyper-Connections / PLE preset.
    #[must_use]
    pub fn qwen38_flash_next() -> Self {
        Self {
            family: ModelFamily::FlashNextMoe,
            num_shared_experts: 1,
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
            ..Self::qwen38_27b()
                .with_dims(48, 2560, 640, 24, 2)
                .with_moe(512, 10, 640)
        }
    }

    /// Qwen4-35B-A3B hybrid GDN / QSA / 256E MoE / Hyper-Connections / PLE preset.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            max_position_embeddings: 1_048_576,
            gdn_num_v_heads: 32,
            hc_lowrank: 256,
            shared_inter: 512,
            ple_dim: 128,
            ..Self::qwen38_flash_next()
                .with_dims(40, 2048, 512, 16, 2)
                .with_moe(256, 8, 512)
        }
    }

    /// OpenAI `gpt-oss-20b` (`21B-A3.6B`) native `MXFP4_G32` Sparse MoE preset.
    #[must_use]
    pub fn gpt_oss_20b() -> Self {
        Self {
            family: ModelFamily::GptOssMoe,
            head_dim: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 150_000.0,
            has_qk_norm: false,
            swa_window_size: 128,
            global_attn_stride: 2,
            has_attention_bias: true,
            swiglu_limit: 7.0,
            rope_yarn: Some(RopeYarnParams {
                factor: 32.0,
                truncate: false,
                ..RopeYarnParams::default()
            }),
            ..Self::default()
                .with_dims(24, 2880, 2880, 64, 8)
                .with_vocab(201_088, 131_072)
                .with_moe(32, 4, 2880)
        }
    }

    /// `zai-org/GLM-4.7-Flash` (`30B-A3B`, `glm4_moe_lite`) Unified MLA Sparse MoE preset.
    #[must_use]
    pub fn glm47_flash() -> Self {
        Self {
            family: ModelFamily::MlaMoe,
            head_dim: 256,
            rms_norm_eps: 1e-5,
            has_qk_norm: false,
            num_shared_experts: 1,
            shared_inter: 1536,
            router_use_sigmoid: true,
            q_lora_rank: 768,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            first_k_dense_replace: 1,
            routed_scaling_factor: 1.8,
            rope_interleave: true,
            ..Self::default()
                .with_dims(47, 2048, 10_240, 20, 20)
                .with_vocab(154_880, 202_752)
                .with_moe(64, 4, 1536)
        }
    }

    /// `deepseek-ai/DeepSeek-V3` (`671B-A37B`, `deepseek_v3`) Unified MLA Sparse MoE preset.
    #[must_use]
    pub fn deepseek_v3() -> Self {
        Self {
            head_dim: 192,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            shared_inter: 2048,
            q_lora_rank: 1536,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            first_k_dense_replace: 3,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            mscale_all_dim: 1.0,
            rope_yarn: Some(RopeYarnParams {
                factor: 40.0,
                mscale_all_dim: 1.0,
                ..RopeYarnParams::default()
            }),
            ..Self::glm47_flash()
                .with_dims(61, 7168, 18_432, 128, 128)
                .with_vocab(129_280, 163_840)
                .with_moe(256, 8, 2048)
        }
    }
}
