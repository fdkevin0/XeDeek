//! Validated runtime model configuration (`ModelConfig`) and built-in architecture presets.

use crate::rope::RopeYarnParams;
use crate::{AttnGateType, CoreError};

/// Maximum number of EAGLE-3 / DFlash auxiliary hidden-state layers (`8`).
pub const EAGLE3_MAX_AUX_LAYERS: usize = 8;

/// Default multimodal image-placeholder token ID (`<|image_pad|>`) shared across PLE zeroing
/// and OpenAI vision prompt expansion.
pub const IMAGE_PAD_TOKEN_ID: i32 = 248_056;

/// Typed configuration for a DFlash1/DFlash2 block-diffusion speculative drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DFlash2Config {
    /// Draft block size `B` (8 or 16).
    pub block_size: u32,
    /// Grouped dynamic conv group size (`16`; `0` when no gated conv).
    pub conv_group_size: u32,
    /// Context sliding window (`2048`).
    pub sliding_window: u32,
    /// Candidate selector codebook rank (`256`; `0` when no selector).
    pub selector_rank: u32,
    /// Unary top-k candidates (`16`; `0` when no selector).
    pub selector_top_k: u32,
    /// `true` if `A`/`B`/`H_proj` selector tensors are present.
    pub has_selector: bool,
    /// Mask token ID (e.g. `151669`).
    pub mask_token_id: u32,
    /// `true` if `attention_conv`/`mlp_conv` are present (DFlash v2).
    pub has_gated_conv: bool,
    /// `true` if causal block masking is enabled in DFlash1/2.
    pub causal_block_mask: bool,
}

impl DFlash2Config {
    /// Returns `true` if gated dynamic convolutions are enabled.
    #[must_use]
    pub const fn gated_conv_enabled(&self) -> bool {
        self.has_gated_conv
    }

    /// Returns `true` if causal block masking is enabled.
    #[must_use]
    pub const fn causal_block_enabled(&self) -> bool {
        self.causal_block_mask
    }
}

/// Declarative runtime capability profile for a [`ModelFamily`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFamilyCapabilities {
    /// Whether the engine supports PLE N-gram RAM quantization (`ple_quant`).
    pub supports_ple_quant: bool,
    /// Whether the engine supports configurable KV cache quantization (`kv_quant`).
    pub supports_kv_quant: bool,
    /// Whether the engine supports configurable VRAM headroom (`vram_headroom_mb`).
    pub supports_vram_headroom: bool,
    /// Whether the engine supports host L2 KV prefix caching (`l2_cache_mb`).
    pub supports_l2_cache: bool,
    /// Whether the engine supports dynamic MoE router pruning (`moe_top_p`, `moe_min_k`).
    pub supports_moe_pruning: bool,
    /// Maximum continuous-batching concurrency supported by this family.
    pub max_batch_size: usize,
}

/// Typed model architecture family carried directly on [`ModelConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ModelFamily {
    /// Standard dense transformer (Qwen3-0.6B / 8B / 14B).
    #[default]
    Qwen3Dense,
    /// EAGLE-3 single-layer feature-fusion speculative drafter.
    Eagle3Draft,
    /// Non-looped Sparse MoE transformer (Qwen3-30B-A3B).
    HybridMoe,
    /// Looped Sparse MoE with sliding-window attention (Inkling-2-Mini).
    InklingLoopedMoe,
    /// Dense hybrid GDN + Full-Attention model (Qwen3.8-27B / Qwen3.5-27B).
    Qwen38Dense,
    /// Hybrid GDN + QSA + Sparse MoE + Hyper-Connections / PLE (Qwen3.8-Flash-Next, Qwen4-35B-A3B).
    FlashNextMoe,
    /// OpenAI `gpt-oss` Sparse MoE with native `MXFP4_G32`, `head_dim=64` SWA/Sink, and Harmony protocol.
    GptOssMoe,
    /// Multi-Head Latent Attention (MLA) Sparse MoE (`GLM-4.7-Flash` `glm4_moe_lite`, `DeepSeek-V3 / R1`).
    MlaMoe,
}

impl ModelFamily {
    /// Canonical lowercase identifier for CLI/JSON/provenance reporting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3Dense => "qwen3-dense",
            Self::Eagle3Draft => "eagle3-draft",
            Self::HybridMoe => "hybrid-moe",
            Self::InklingLoopedMoe => "inkling-moe",
            Self::Qwen38Dense => "qwen38-dense",
            Self::FlashNextMoe => "flash-next-moe",
            Self::GptOssMoe => "gpt-oss-moe",
            Self::MlaMoe => "mla-moe",
        }
    }

    /// Declarative runtime capability profile for this model family.
    #[must_use]
    pub const fn capabilities(self) -> ModelFamilyCapabilities {
        match self {
            Self::FlashNextMoe => ModelFamilyCapabilities {
                supports_ple_quant: true,
                supports_kv_quant: false,
                supports_vram_headroom: false,
                supports_l2_cache: true,
                supports_moe_pruning: false,
                max_batch_size: 8,
            },
            Self::Qwen38Dense => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: false,
                supports_vram_headroom: false,
                supports_l2_cache: true,
                supports_moe_pruning: false,
                max_batch_size: 4,
            },
            Self::InklingLoopedMoe => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: false,
                supports_vram_headroom: false,
                supports_l2_cache: false,
                supports_moe_pruning: true,
                max_batch_size: 1,
            },
            Self::Qwen3Dense => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: true,
                supports_vram_headroom: false,
                supports_l2_cache: true,
                supports_moe_pruning: false,
                max_batch_size: 8,
            },
            Self::HybridMoe => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: true,
                supports_vram_headroom: true,
                supports_l2_cache: true,
                supports_moe_pruning: true,
                max_batch_size: 8,
            },
            Self::MlaMoe => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: false,
                supports_vram_headroom: true,
                supports_l2_cache: true,
                supports_moe_pruning: false,
                max_batch_size: 1,
            },
            Self::Eagle3Draft | Self::GptOssMoe => ModelFamilyCapabilities {
                supports_ple_quant: false,
                supports_kv_quant: false,
                supports_vram_headroom: false,
                supports_l2_cache: false,
                supports_moe_pruning: false,
                max_batch_size: 1,
            },
        }
    }

    /// Returns `true` if this family uses Sparse MoE layers.
    #[must_use]
    pub const fn is_moe(self) -> bool {
        matches!(
            self,
            Self::HybridMoe
                | Self::InklingLoopedMoe
                | Self::FlashNextMoe
                | Self::GptOssMoe
                | Self::MlaMoe
        )
    }

    /// Returns `true` if this family uses Multi-Head Latent Attention (MLA).
    #[must_use]
    pub const fn is_mla(self) -> bool {
        matches!(self, Self::MlaMoe)
    }

    /// Returns `true` if this family uses the Qwen3.8/Qwen4 hybrid GDN + Full/QSA architecture.
    #[must_use]
    pub const fn is_qwen38(self) -> bool {
        matches!(self, Self::Qwen38Dense | Self::FlashNextMoe)
    }

    /// Returns `true` if this family uses a looped transformer core.
    #[must_use]
    pub const fn is_looped(self) -> bool {
        matches!(self, Self::InklingLoopedMoe)
    }

    /// Returns `true` if this family is an EAGLE-3 speculative drafter.
    #[must_use]
    pub const fn is_eagle3(self) -> bool {
        matches!(self, Self::Eagle3Draft)
    }
}

impl core::fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified runtime configuration for Qwen3, EAGLE-3, Sparse MoE, Inkling-2-Mini, and Qwen3.8 models.
///
/// Decouples `hidden_size` from `q_dim = num_attention_heads * head_dim` because models such as
/// Qwen3-0.6B have `hidden_size = 1024` while `q_dim = 2048`.
///
/// # Example
///
/// ```
/// use xedeek_core::ModelConfig;
///
/// let cfg = ModelConfig::qwen38_flash_next();
/// cfg.validate().expect("built-in preset is valid");
/// assert_eq!(cfg.num_full_attn_layers(), 12);
/// assert!(cfg.is_gdn_layer(0));
/// assert!(!cfg.is_gdn_layer(3));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    /// Model architecture family (makes mutually incompatible extensions unrepresentable).
    pub family: ModelFamily,
    /// Number of physical transformer layers.
    pub num_hidden_layers: u32,
    /// Residual stream width.
    pub hidden_size: u32,
    /// Dense MLP intermediate width.
    pub intermediate_size: u32,
    /// Number of query attention heads.
    pub num_attention_heads: u32,
    /// Number of key/value attention heads.
    pub num_key_value_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Full vocabulary size.
    pub vocab_size: u32,
    /// Active LM head vocabulary size (may be pruned for draft models).
    pub active_lm_head_vocab: u32,
    /// Maximum positional embedding length.
    pub max_position_embeddings: u32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base frequency theta.
    pub rope_theta: f32,
    /// `true` if embeddings are tied to LM head.
    pub tie_word_embeddings: bool,

    // EAGLE-3 metadata
    /// `true` if hidden norm is applied before the residual add.
    pub norm_before_residual: bool,
    /// `true` for QK-norm, `false` otherwise.
    pub has_qk_norm: bool,
    /// Explicit QKV input dimension (`0` defaults to `hidden_size`).
    pub qkv_input_dim: u32,
    /// Number of auxiliary target layers fused by EAGLE-3.
    pub num_aux_layers: u32,
    /// Auxiliary target layer indices.
    pub aux_layer_ids: [u32; EAGLE3_MAX_AUX_LAYERS],

    // Sparse MoE metadata
    /// Total routed experts per MoE layer.
    pub num_experts: u32,
    /// Active experts per token (`top_k`).
    pub num_experts_per_tok: u32,
    /// Per-expert MLP intermediate size.
    pub moe_intermediate_size: u32,
    /// `true` to renormalize top-k routing probabilities.
    pub norm_topk_prob: bool,
    /// Sparse MoE layer stride.
    pub decoder_sparse_step: u32,
    /// Number of shared experts.
    pub num_shared_experts: u32,

    // Looped / Inkling-2-Mini metadata
    /// First physical layer in the looped core.
    pub loop_start_layer: u32,
    /// Exclusive end physical layer in the looped core.
    pub loop_end_layer: u32,
    /// Loop pass count.
    pub loop_count: u32,
    /// Sliding-window attention size (`0` = full).
    pub swa_window_size: u32,
    /// Global attention stride.
    pub global_attn_stride: u32,
    /// Short conv tap count.
    pub sconv_taps: u32,
    /// Cross-pass controller rank.
    pub controller_rank: u32,
    /// Softcap for SwiGLU gate (`0.0` = uncapped).
    pub swiglu_gate_cap: f32,
    /// Softcap for SwiGLU up (`0.0` = uncapped).
    pub swiglu_up_cap: f32,
    /// Final logit softcap (`0.0` = disabled).
    pub final_logit_softcap: f32,
    /// QK clip threshold (`0.0` = disabled).
    pub qk_clip: f32,
    /// Relative position bias clip (`0.0` = disabled).
    pub rel_pos_clip: f32,
    /// MoE routing scale factor (must be `> 0.0`).
    pub route_scale: f32,
    /// `true` for sigmoid router, `false` for softmax router.
    pub router_use_sigmoid: bool,
    /// AttnRes block boundary stride.
    pub attnres_block_size: u32,

    // Qwen3.8 / Qwen4 hybrid GDN metadata
    /// Stride of full-attention layers (`4` -> 3 GDN : 1 Full).
    pub full_attn_stride: u32,
    /// GDN key head count.
    pub gdn_num_k_heads: u32,
    /// GDN value head count.
    pub gdn_num_v_heads: u32,
    /// GDN head dimension.
    pub gdn_head_dim: u32,
    /// GDN conv1d kernel size.
    pub gdn_conv_k: u32,
    /// Partial RoPE dimension (`0` = full `head_dim`).
    pub partial_rotary_dim: u32,
    /// Full-attention output gate activation.
    pub attn_gate_type: AttnGateType,
    /// GDN (`linear_attn`) output gate activation (`None` falls back to `attn_gate_type`).
    pub gdn_gate_type: AttnGateType,
    /// QSA indexer head count.
    pub qsa_indexer_heads: u32,
    /// QSA indexer head dimension.
    pub qsa_indexer_head_dim: u32,
    /// QSA compression factor.
    pub qsa_compress: u32,
    /// QSA sparse budget.
    pub qsa_budget: u32,
    /// Hyper-Connections stream count.
    pub hc_count: u32,
    /// Hyper-Connections low-rank dimension.
    pub hc_lowrank: u32,
    /// Shared expert intermediate width.
    pub shared_inter: u32,
    /// PLE layer index.
    pub ple_layer: u32,
    /// PLE n-gram length.
    pub ple_ngram: u32,
    /// PLE head count.
    pub ple_heads: u32,
    /// PLE per-head dimension.
    pub ple_dim: u32,

    // GptOss extensions
    /// Whether `self_attn.{q,k,v,o}_proj` carry additive FP16 biases (`gpt-oss`).
    pub has_attention_bias: bool,
    /// Clamped SwiGLU limit (`7.0` for `gpt-oss`; `0.0` disables clamping).
    pub swiglu_limit: f32,
    /// Optional YaRN long-context RoPE parameters (`None` = standard RoPE).
    pub rope_yarn: Option<RopeYarnParams>,

    // Unified MLA (`GLM-4.7-Flash` / `DeepSeek-V3`) extensions
    /// Query LoRA compression rank (`768` GLM-4.7-Flash, `1536` DeepSeek-V3).
    pub q_lora_rank: u32,
    /// KV latent compression rank (`512`).
    pub kv_lora_rank: u32,
    /// Non-RoPE query/key head dimension (`192` GLM-4.7-Flash, `128` DeepSeek-V3).
    pub qk_nope_head_dim: u32,
    /// RoPE query/key head dimension (`64`).
    pub qk_rope_head_dim: u32,
    /// Value head dimension (`256` GLM-4.7-Flash, `128` DeepSeek-V3).
    pub v_head_dim: u32,
    /// Number of leading dense MLP layers before Sparse MoE begins (`1` GLM, `3` DeepSeek).
    pub first_k_dense_replace: u32,
    /// `noaux_tc` MoE router expert group count (`1` GLM, `8` DeepSeek).
    pub n_group: u32,
    /// `noaux_tc` MoE router retained group count (`1` GLM, `4` DeepSeek).
    pub topk_group: u32,
    /// `noaux_tc` MoE routed weight scaling factor (`1.8` GLM, `2.5` DeepSeek).
    pub routed_scaling_factor: f32,
    /// Whether MLA RoPE pairs even/odd interleaved channels (`true` for GLM-4.7-Flash & DeepSeek-V3).
    pub rope_interleave: bool,
    /// DeepSeek-V3 YaRN `mscale_all_dim` exponent (`1.0` DeepSeek-V3, `0.0` GLM-4.7-Flash).
    pub mscale_all_dim: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            family: ModelFamily::Qwen3Dense,
            num_hidden_layers: 0,
            hidden_size: 0,
            intermediate_size: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            head_dim: 128,
            vocab_size: 151_936,
            active_lm_head_vocab: 151_936,
            max_position_embeddings: 40_960,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: false,
            norm_before_residual: false,
            has_qk_norm: true,
            qkv_input_dim: 0,
            num_aux_layers: 0,
            aux_layer_ids: [0; EAGLE3_MAX_AUX_LAYERS],
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            num_shared_experts: 0,
            loop_start_layer: 0,
            loop_end_layer: 0,
            loop_count: 1,
            swa_window_size: 0,
            global_attn_stride: 0,
            sconv_taps: 0,
            controller_rank: 0,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            final_logit_softcap: 0.0,
            qk_clip: 0.0,
            rel_pos_clip: 0.0,
            route_scale: 1.0,
            router_use_sigmoid: false,
            attnres_block_size: 0,
            full_attn_stride: 0,
            gdn_num_k_heads: 0,
            gdn_num_v_heads: 0,
            gdn_head_dim: 0,
            gdn_conv_k: 0,
            partial_rotary_dim: 0,
            attn_gate_type: AttnGateType::None,
            gdn_gate_type: AttnGateType::None,
            qsa_indexer_heads: 0,
            qsa_indexer_head_dim: 0,
            qsa_compress: 0,
            qsa_budget: 0,
            hc_count: 0,
            hc_lowrank: 0,
            shared_inter: 0,
            ple_layer: 0,
            ple_ngram: 0,
            ple_heads: 0,
            ple_dim: 0,
            has_attention_bias: false,
            swiglu_limit: 0.0,
            rope_yarn: None,
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
            first_k_dense_replace: 0,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 1.0,
            rope_interleave: false,
            mscale_all_dim: 0.0,
        }
    }
}

impl ModelConfig {
    /// Returns this configuration's concrete [`ModelFamily`].
    #[must_use]
    pub const fn model_family(&self) -> ModelFamily {
        self.family
    }

    /// Returns the effective GDN (`linear_attn`) output gate activation, falling back to
    /// `attn_gate_type` when `gdn_gate_type` is unset (`AttnGateType::None`).
    #[must_use]
    pub const fn effective_gdn_gate_type(&self) -> AttnGateType {
        match self.gdn_gate_type {
            AttnGateType::None => self.attn_gate_type,
            other => other,
        }
    }

    /// Query projection width `num_attention_heads * head_dim`.
    #[must_use]
    pub const fn q_dim(&self) -> u32 {
        self.num_attention_heads * self.head_dim
    }

    /// Key/value projection width `num_key_value_heads * head_dim`.
    #[must_use]
    pub const fn kv_dim(&self) -> u32 {
        self.num_key_value_heads * self.head_dim
    }

    /// Fused QKV projection width `q_dim() + 2 * kv_dim()`.
    #[must_use]
    pub const fn qkv_dim(&self) -> u32 {
        self.q_dim() + 2 * self.kv_dim()
    }

    /// GDN fused QKV width `(2 * gdn_num_k_heads + gdn_num_v_heads) * gdn_head_dim`.
    #[must_use]
    pub const fn gdn_qkv_dim(&self) -> u32 {
        (2 * self.gdn_num_k_heads + self.gdn_num_v_heads) * self.gdn_head_dim
    }

    /// GDN value projection width `gdn_num_v_heads * gdn_head_dim`.
    #[must_use]
    pub const fn gdn_v_dim(&self) -> u32 {
        self.gdn_num_v_heads * self.gdn_head_dim
    }

    /// Returns `true` if `layer_idx` uses Gated DeltaNet instead of full/QSA attention.
    #[must_use]
    pub const fn is_gdn_layer(&self, layer_idx: u32) -> bool {
        self.family.is_qwen38()
            && self.full_attn_stride > 1
            && !(layer_idx + 1).is_multiple_of(self.full_attn_stride)
    }

    /// Returns `true` when `layer_idx` uses sliding-window attention (`GptOssMoe` / `Inkling`).
    #[must_use]
    pub const fn is_swa_layer(&self, layer_idx: u32) -> bool {
        self.swa_window_size > 0
            && self.global_attn_stride > 1
            && !(layer_idx + 1).is_multiple_of(self.global_attn_stride)
    }

    /// Number of layers that maintain a full-attention KV cache.
    #[must_use]
    pub const fn num_full_attn_layers(&self) -> u32 {
        if matches!(self.family, ModelFamily::GptOssMoe)
            && self.swa_window_size > 0
            && self.global_attn_stride > 1
        {
            return self.num_hidden_layers / self.global_attn_stride;
        }
        if !self.family.is_qwen38() || self.full_attn_stride <= 1 {
            return self.logical_num_layers();
        }
        self.num_hidden_layers / self.full_attn_stride
    }

    /// Effective input width of the QKV projection (`qkv_input_dim` if non-zero, else `hidden_size`).
    #[must_use]
    pub const fn effective_qkv_in_dim(&self) -> u32 {
        if self.qkv_input_dim != 0 {
            self.qkv_input_dim
        } else {
            self.hidden_size
        }
    }

    /// Normalizes `active_lm_head_vocab` to `vocab_size` when unset (`0`).
    pub const fn normalize_active_vocab(&mut self) {
        if self.active_lm_head_vocab == 0 {
            self.active_lm_head_vocab = self.vocab_size;
        }
    }

    /// Active auxiliary target layer indices (`&self.aux_layer_ids[..count]`).
    #[must_use]
    pub fn aux_layers(&self) -> &[u32] {
        let count = (self.num_aux_layers as usize).min(self.aux_layer_ids.len());
        &self.aux_layer_ids[..count]
    }

    /// Input width of the EAGLE-3 feature-fusion FC layer (`0` for non-EAGLE-3 models).
    #[must_use]
    pub const fn eagle_fc_in_dim(&self) -> u32 {
        if self.family.is_eagle3() {
            self.num_aux_layers * self.hidden_size
        } else {
            0
        }
    }

    /// Grouped-query attention ratio `num_attention_heads / num_key_value_heads`
    /// (`0` if `num_key_value_heads == 0`).
    #[must_use]
    pub const fn gqa_ratio(&self) -> u32 {
        if self.num_key_value_heads == 0 {
            return 0;
        }
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Total logical layers executed per token (accounting for looped cores).
    #[must_use]
    pub const fn logical_num_layers(&self) -> u32 {
        if !self.family.is_looped()
            || self.loop_count <= 1
            || self.loop_end_layer <= self.loop_start_layer
        {
            return self.num_hidden_layers;
        }
        self.num_hidden_layers
            + (self.loop_count - 1) * (self.loop_end_layer - self.loop_start_layer)
    }

    /// Returns `true` when `layer_idx` uses a dense SwiGLU MLP instead of Sparse MoE (`MlaMoe`).
    #[must_use]
    pub const fn is_dense_mlp_layer(&self, layer_idx: u32) -> bool {
        self.family.is_mla() && layer_idx < self.first_k_dense_replace
    }

    /// Total MLA Q/K head dimension (`qk_nope_head_dim + qk_rope_head_dim`).
    #[must_use]
    pub const fn mla_qk_head_dim(&self) -> u32 {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Effective MLA attention softmax scale (`(d_nope + d_rope)^(-0.5) * mscale_attn^2`).
    #[must_use]
    pub fn mla_softmax_scale(&self) -> f32 {
        let qk = f64::from(self.mla_qk_head_dim().max(1));
        let base = 1.0 / qk.sqrt();
        let mult = self.rope_yarn.map_or(1.0, |y| y.softmax_scale_multiplier());
        (base * mult) as f32
    }

    /// Bytes per token for a Q8_0 KV cache across all full-attention layers.
    #[must_use]
    pub const fn kv_bytes_per_token(&self) -> usize {
        if self.family.is_mla() {
            // Compressed MLA KV: c_kv[512] Q8_0_G32 (512B i8 + 32B f16 scales) + k_pe[64] FP16 (128B).
            return (self.num_hidden_layers as usize) * 672;
        }
        (self.num_full_attn_layers() as usize)
            * 2
            * (self.num_key_value_heads as usize)
            * ((self.head_dim as usize) + core::mem::size_of::<u16>())
    }

    /// Validates all dimensional, alignment, MoE, looped, EAGLE-3, and Qwen3.8 invariants.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidConfig`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.validate_dimensions()?;
        self.validate_mlp_and_moe()?;
        self.validate_float_params()?;
        self.validate_family_extensions()
    }

    fn validate_dimensions(&self) -> Result<(), CoreError> {
        let Some(q_dim) = self.num_attention_heads.checked_mul(self.head_dim) else {
            return Err(CoreError::InvalidConfig("ModelConfig q_dim overflow"));
        };
        let Some(kv_dim) = self.num_key_value_heads.checked_mul(self.head_dim) else {
            return Err(CoreError::InvalidConfig("ModelConfig kv_dim overflow"));
        };
        let dim_align = if self.family == ModelFamily::GptOssMoe {
            64
        } else {
            128
        };
        if self.num_hidden_layers == 0
            || self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self.hidden_size.is_multiple_of(dim_align)
            || !q_dim.is_multiple_of(128)
            || !kv_dim.is_multiple_of(128)
            || !self.effective_qkv_in_dim().is_multiple_of(dim_align)
            || self.active_lm_head_vocab == 0
            || self.active_lm_head_vocab > self.vocab_size
        {
            return Err(CoreError::InvalidConfig("Invalid ModelConfig dimensions"));
        }
        Ok(())
    }

    fn validate_mlp_and_moe(&self) -> Result<(), CoreError> {
        let dim_align = if self.family == ModelFamily::GptOssMoe {
            64
        } else {
            128
        };
        if self.family.is_moe() {
            if self.num_experts == 0
                || self.num_experts_per_tok == 0
                || self.num_experts_per_tok > self.num_experts
                || self.moe_intermediate_size == 0
                || !self.moe_intermediate_size.is_multiple_of(dim_align)
                || self.decoder_sparse_step == 0
            {
                return Err(CoreError::InvalidConfig("Invalid MoE ModelConfig fields"));
            }
            if self.intermediate_size != 0 && !self.intermediate_size.is_multiple_of(dim_align) {
                return Err(CoreError::InvalidConfig(
                    "Invalid intermediate_size in MoE ModelConfig",
                ));
            }
        } else if self.intermediate_size == 0 || !self.intermediate_size.is_multiple_of(128) {
            return Err(CoreError::InvalidConfig(
                "Invalid dense intermediate_size in ModelConfig",
            ));
        }
        Ok(())
    }

    fn validate_float_params(&self) -> Result<(), CoreError> {
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps < 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta < 0.0
            || !self.swiglu_gate_cap.is_finite()
            || self.swiglu_gate_cap < 0.0
            || !self.swiglu_up_cap.is_finite()
            || self.swiglu_up_cap < 0.0
            || !self.swiglu_limit.is_finite()
            || self.swiglu_limit < 0.0
            || !self.final_logit_softcap.is_finite()
            || self.final_logit_softcap < 0.0
            || !self.qk_clip.is_finite()
            || self.qk_clip < 0.0
            || !self.rel_pos_clip.is_finite()
            || self.rel_pos_clip < 0.0
            || !self.route_scale.is_finite()
            || self.route_scale <= 0.0
            || !self.routed_scaling_factor.is_finite()
            || self.routed_scaling_factor <= 0.0
            || !self.mscale_all_dim.is_finite()
            || self.mscale_all_dim < 0.0
        {
            return Err(CoreError::InvalidConfig(
                "Invalid softcap, norm/rope parameter, or routing scale in ModelConfig",
            ));
        }
        Ok(())
    }

    fn validate_family_extensions(&self) -> Result<(), CoreError> {
        if self.family.is_looped()
            && (self.loop_start_layer >= self.loop_end_layer
                || self.loop_end_layer > self.num_hidden_layers
                || self.loop_count == 0)
        {
            return Err(CoreError::InvalidConfig(
                "Invalid looped transformer ModelConfig fields",
            ));
        }

        let max_aux = EAGLE3_MAX_AUX_LAYERS as u32;
        if self.family.is_eagle3() {
            let Some(two_hidden) = self.hidden_size.checked_mul(2) else {
                return Err(CoreError::InvalidConfig(
                    "ModelConfig EAGLE-3 hidden_size overflow",
                ));
            };
            if self.num_aux_layers == 0
                || self.num_aux_layers > max_aux
                || self.effective_qkv_in_dim() != two_hidden
            {
                return Err(CoreError::InvalidConfig(
                    "Invalid EAGLE-3 ModelConfig fields",
                ));
            }
        } else if self.num_aux_layers > max_aux {
            return Err(CoreError::InvalidConfig("Invalid aux_layer_ids count"));
        }

        if self.family.is_qwen38() {
            if self.gdn_num_k_heads == 0
                || self.gdn_num_v_heads == 0
                || !self.gdn_num_v_heads.is_multiple_of(self.gdn_num_k_heads)
                || self.gdn_head_dim == 0
                || self.gdn_conv_k == 0
                || self.partial_rotary_dim > self.head_dim
                || !self.partial_rotary_dim.is_multiple_of(2)
            {
                return Err(CoreError::InvalidConfig(
                    "Invalid Qwen3.8 GDN/RoPE fields in ModelConfig",
                ));
            }
            if self.shared_inter != 0 && !self.shared_inter.is_multiple_of(128) {
                return Err(CoreError::InvalidConfig(
                    "Invalid Qwen3.8 shared_inter in ModelConfig",
                ));
            }
            if self.qsa_indexer_heads != 0 && self.qsa_indexer_head_dim == 0 {
                return Err(CoreError::InvalidConfig(
                    "Invalid Qwen3.8 QSA indexer dimensions in ModelConfig",
                ));
            }
            if self.ple_heads != 0
                && (self.ple_dim == 0
                    || self.ple_ngram == 0
                    || self.ple_layer >= self.num_hidden_layers)
            {
                return Err(CoreError::InvalidConfig(
                    "Invalid Qwen3.8 PLE parameters in ModelConfig",
                ));
            }
        }

        if self.family.is_mla()
            && (self.kv_lora_rank != 512
                || self.qk_rope_head_dim != 64
                || self.qk_nope_head_dim == 0
                || !self.qk_nope_head_dim.is_multiple_of(64)
                || self.v_head_dim == 0
                || !self.v_head_dim.is_multiple_of(16)
                || self.q_lora_rank == 0
                || !self.q_lora_rank.is_multiple_of(128)
                || !self.num_attention_heads.is_multiple_of(4)
                || self.first_k_dense_replace > self.num_hidden_layers
                || self.n_group == 0
                || self.n_group > 16
                || !self.num_experts.is_multiple_of(self.n_group)
                || self.topk_group == 0
                || self.topk_group > self.n_group)
        {
            return Err(CoreError::InvalidConfig(
                "Invalid MLA ModelConfig parameters",
            ));
        }
        Ok(())
    }
}
