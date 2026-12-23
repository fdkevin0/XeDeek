//! Validated runtime model configuration (`ModelConfig`) and built-in architecture presets.

use crate::rope::{RopeFreqs, RopeLlama3Params, RopeYarnParams};
use crate::util::define_config_with_defaults;
use crate::{AttnGateType, CoreError};

/// Maximum number of EAGLE-3 / DFlash auxiliary hidden-state layers (`8`).
pub const EAGLE3_MAX_AUX_LAYERS: usize = 8;

/// Default Qwen4-VL image-placeholder token ID (`<|image_pad|>`) used for Flash-Next PLE zeroing.
///
/// OpenAI server multimodal prompt expansion resolves vision special token IDs dynamically from
/// the active tokenizer rather than relying on this constant.
pub const IMAGE_PAD_TOKEN_ID: i32 = 248_056;

/// Maximum number of fused decoder blocks supported in [`NemoChonkConfig`] (`64`).
pub const NEMOCHONK_MAX_BLOCKS: usize = 64;

/// Token-mixing operator for a fused Mistral 5 (`NemoChonk`) decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NemoChonkMixerKind {
    /// Gated DeltaProduct (`GDP`) linear attention (`M` in `hybrid_layer_pattern`).
    #[default]
    Gdp,
    /// Dynamic Sparse Multi-Query Attention (`DSA` NoPE MQA-1, `*` in `hybrid_layer_pattern`).
    Dsa,
}

/// Channel-mixing operator for a fused Mistral 5 (`NemoChonk`) decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NemoChonkFfnKind {
    /// Mixer-only block with no trailing FFN.
    #[default]
    None,
    /// Dense non-gated clamped squared-ReLU FFN (`-` in `hybrid_layer_pattern`).
    Dense,
    /// Latent Shortcut MoE + shared expert (`E` in `hybrid_layer_pattern`).
    Moe,
}

/// Single fused decoder block descriptor parsed from `hybrid_layer_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NemoChonkBlock {
    /// Token-mixing operator (`Gdp` or `Dsa`).
    pub mixer: NemoChonkMixerKind,
    /// Trailing channel-mixing operator (`None`, `Dense`, or `Moe`).
    pub ffn: NemoChonkFfnKind,
    /// Megatron sublayer index carrying this block's mixer weights.
    pub mixer_sublayer: u8,
    /// Megatron sublayer index carrying this block's FFN/MoE weights (unused when `ffn == None`).
    pub ffn_sublayer: u8,
}

/// Typed architecture parameters for Mistral 5 (`NemoChonk`) hybrid GDP/DSA + Latent MXFP4 MoE models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NemoChonkConfig {
    /// Number of fused decoder blocks (`40` for Nano).
    pub num_blocks: u32,
    /// Number of raw Megatron sublayers in `hybrid_layer_pattern` (`72` for Nano).
    pub num_sublayers: u32,
    /// Fixed-capacity fused block schedule (`blocks[..num_blocks as usize]`).
    pub blocks: [NemoChonkBlock; NEMOCHONK_MAX_BLOCKS],
    /// Number of parallel Wide Residual streams (`3`).
    pub num_residual_streams: u32,
    /// Wide Residual retention `max_forget` parameter (`0.1`).
    pub wide_residual_max_forget: f32,
    /// GDP query/key/value head count (`24`).
    pub gdp_num_heads: u32,
    /// GDP query/key per-head dimension (`128`).
    pub gdp_qk_head_dim: u32,
    /// GDP value per-head dimension (`64`).
    pub gdp_v_head_dim: u32,
    /// GDP Householder update steps per token (`3`).
    pub gdp_num_householder: u32,
    /// GDP causal depthwise conv1d kernel size (`4`).
    pub gdp_conv_k: u32,
    /// DSA Lightning Indexer top-k sparse budget (`2048`).
    pub dsa_topk: u32,
    /// DSA Lightning Indexer head count (`4`).
    pub dsa_idx_heads: u32,
    /// DSA Lightning Indexer head dimension (`128`).
    pub dsa_idx_head_dim: u32,
    /// DSA Lightning Indexer LayerNorm epsilon (`1e-6`).
    pub dsa_idx_norm_eps: f32,
    /// Latent MoE bottleneck projection width (`768`).
    pub moe_latent_dim: u32,
    /// Clamped squared-ReLU tanh clamp scale (`16.0`).
    pub relu2_clamp_scale: f32,
    /// Whether `router_biases` are added to raw logits (`true`) or sigmoid scores (`false`).
    pub router_bias_on_logits: bool,
    /// Built-in sequential MTP speculation depth (`3`; `0` when absent).
    pub mtp_depth: u32,
}

impl NemoChonkConfig {
    /// Zeroed/default sentinel used on non-NemoChonk [`ModelConfig`] instances.
    pub const DEFAULT: Self = Self {
        num_blocks: 0,
        num_sublayers: 0,
        blocks: [NemoChonkBlock {
            mixer: NemoChonkMixerKind::Gdp,
            ffn: NemoChonkFfnKind::None,
            mixer_sublayer: 0,
            ffn_sublayer: 0,
        }; NEMOCHONK_MAX_BLOCKS],
        num_residual_streams: 3,
        wide_residual_max_forget: 0.1,
        gdp_num_heads: 0,
        gdp_qk_head_dim: 0,
        gdp_v_head_dim: 0,
        gdp_num_householder: 3,
        gdp_conv_k: 4,
        dsa_topk: 0,
        dsa_idx_heads: 0,
        dsa_idx_head_dim: 0,
        dsa_idx_norm_eps: 1e-6,
        moe_latent_dim: 0,
        relu2_clamp_scale: 16.0,
        router_bias_on_logits: false,
        mtp_depth: 0,
    };
}

const fn nemochonk_dsa_blocks(nc: &NemoChonkConfig) -> u32 {
    let mut count = 0u32;
    let mut i = 0usize;
    let len = nc.num_blocks as usize;
    while i < len && i < NEMOCHONK_MAX_BLOCKS {
        if matches!(nc.blocks[i].mixer, NemoChonkMixerKind::Dsa) {
            count += 1;
        }
        i += 1;
    }
    count
}

fn validate_nemochonk(cfg: &ModelConfig) -> Result<(), CoreError> {
    let nc = &cfg.nemochonk;
    ensure_cfg(
        nc.num_blocks > 0
            && nc.num_blocks == cfg.num_hidden_layers
            && (nc.num_blocks as usize) <= NEMOCHONK_MAX_BLOCKS
            && nc.num_residual_streams == 3
            && nc.wide_residual_max_forget.is_finite()
            && (0.0..=1.0).contains(&nc.wide_residual_max_forget)
            && nc.gdp_num_heads > 0
            && nc.gdp_qk_head_dim == 128
            && nc.gdp_v_head_dim == 64
            && nc.gdp_num_householder == 3
            && nc.gdp_conv_k == 4
            && nc.dsa_topk > 0
            && nc.dsa_idx_heads > 0
            && nc.dsa_idx_head_dim == 128
            && nc.dsa_idx_norm_eps.is_finite()
            && nc.dsa_idx_norm_eps > 0.0
            && nc.moe_latent_dim > 0
            && nc.moe_latent_dim.is_multiple_of(64)
            && nc.relu2_clamp_scale.is_finite()
            && nc.relu2_clamp_scale > 0.0
            && cfg.num_key_value_heads == 1
            && cfg.head_dim == 256
            && (1..=16).contains(&cfg.num_attention_heads)
            && cfg.hidden_size > 0
            && cfg.hidden_size <= 4096
            && cfg.hidden_size.is_multiple_of(64)
            && (1..=512).contains(&cfg.num_experts)
            && (1..=16).contains(&cfg.num_experts_per_tok),
        "Invalid NemoChonk ModelConfig parameters",
    )
}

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
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative per-family capability feature flags"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFamilyCapabilities {
    /// Whether the engine supports PLE N-gram RAM quantization (`ple_quant`).
    pub supports_ple_quant: bool,
    /// Whether the engine supports configurable KV cache quantization (`kv_quant`).
    pub supports_kv_quant: bool,
    /// Whether the engine supports configurable VRAM headroom (`vram_headroom_mb`).
    pub supports_vram_headroom: bool,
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
    /// Mistral 5 (`NemoChonk`) hybrid GDP/DSA + 3-stream Wide Residual + Latent MXFP4 MoE.
    NemoChonk,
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
            Self::NemoChonk => "nemochonk-moe",
        }
    }

    /// Declarative runtime capability profile for this model family.
    #[must_use]
    pub const fn capabilities(self) -> ModelFamilyCapabilities {
        const fn caps(
            [ple, kv, headroom, prune]: [bool; 4],
            max_batch_size: usize,
        ) -> ModelFamilyCapabilities {
            ModelFamilyCapabilities {
                supports_ple_quant: ple,
                supports_kv_quant: kv,
                supports_vram_headroom: headroom,
                supports_moe_pruning: prune,
                max_batch_size,
            }
        }
        // Columns: [ple_quant, kv_quant, vram_headroom, moe_pruning]
        match self {
            Self::FlashNextMoe => caps([true, false, false, true], 8),
            Self::Qwen38Dense => caps([false, false, false, false], 4),
            Self::InklingLoopedMoe => caps([false, false, false, true], 1),
            Self::Qwen3Dense => caps([false, true, false, false], 8),
            Self::HybridMoe => caps([false, true, true, true], 8),
            Self::MlaMoe | Self::NemoChonk => caps([false, false, true, false], 1),
            Self::Eagle3Draft | Self::GptOssMoe => caps([false; 4], 1),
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
                | Self::NemoChonk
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

define_config_with_defaults! {
    /// Unified runtime configuration for Qwen3, EAGLE-3, Sparse MoE, Inkling, Qwen3.8, GptOss, and MLA models.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ModelConfig {
        /// Model architecture family (makes mutually incompatible extensions unrepresentable).
        pub family: ModelFamily = ModelFamily::Qwen3Dense,
        /// Number of physical transformer layers.
        pub num_hidden_layers: u32 = 0,
        /// Residual stream width.
        pub hidden_size: u32 = 0,
        /// Dense MLP intermediate width.
        pub intermediate_size: u32 = 0,
        /// Number of query attention heads.
        pub num_attention_heads: u32 = 0,
        /// Number of key/value attention heads.
        pub num_key_value_heads: u32 = 0,
        /// Per-head dimension.
        pub head_dim: u32 = 128,
        /// Full vocabulary size.
        pub vocab_size: u32 = 151_936,
        /// Active LM head vocabulary size (may be pruned for draft models).
        pub active_lm_head_vocab: u32 = 151_936,
        /// Maximum positional embedding length.
        pub max_position_embeddings: u32 = 40_960,
        /// RMSNorm epsilon.
        pub rms_norm_eps: f32 = 1e-6,
        /// RoPE base frequency theta.
        pub rope_theta: f32 = 1_000_000.0,
        /// `true` if embeddings are tied to LM head.
        pub tie_word_embeddings: bool = false,

        // EAGLE-3 metadata
        /// `true` if hidden norm is applied before the residual add.
        pub norm_before_residual: bool = false,
        /// `true` for QK-norm, `false` otherwise.
        pub has_qk_norm: bool = true,
        /// Explicit QKV input dimension (`0` defaults to `hidden_size`).
        pub qkv_input_dim: u32 = 0,
        /// Number of auxiliary target layers fused by EAGLE-3.
        pub num_aux_layers: u32 = 0,
        /// Auxiliary target layer indices.
        pub aux_layer_ids: [u32; EAGLE3_MAX_AUX_LAYERS] = [0; EAGLE3_MAX_AUX_LAYERS],

        // Sparse MoE metadata
        /// Total routed experts per MoE layer.
        pub num_experts: u32 = 0,
        /// Active experts per token (`top_k`).
        pub num_experts_per_tok: u32 = 0,
        /// Per-expert MLP intermediate size.
        pub moe_intermediate_size: u32 = 0,
        /// `true` to renormalize top-k routing probabilities.
        pub norm_topk_prob: bool = true,
        /// Sparse MoE layer stride.
        pub decoder_sparse_step: u32 = 1,
        /// Number of shared experts.
        pub num_shared_experts: u32 = 0,

        // Looped / Inkling-2-Mini metadata
        /// First physical layer in the looped core.
        pub loop_start_layer: u32 = 0,
        /// Exclusive end physical layer in the looped core.
        pub loop_end_layer: u32 = 0,
        /// Loop pass count.
        pub loop_count: u32 = 1,
        /// Sliding-window attention size (`0` = full).
        pub swa_window_size: u32 = 0,
        /// Global attention stride.
        pub global_attn_stride: u32 = 0,
        /// Short conv tap count.
        pub sconv_taps: u32 = 0,
        /// Cross-pass controller rank.
        pub controller_rank: u32 = 0,
        /// Softcap for SwiGLU gate (`0.0` = uncapped).
        pub swiglu_gate_cap: f32 = 0.0,
        /// Softcap for SwiGLU up (`0.0` = uncapped).
        pub swiglu_up_cap: f32 = 0.0,
        /// Final logit softcap (`0.0` = disabled).
        pub final_logit_softcap: f32 = 0.0,
        /// QK clip threshold (`0.0` = disabled).
        pub qk_clip: f32 = 0.0,
        /// Relative position bias clip (`0.0` = disabled).
        pub rel_pos_clip: f32 = 0.0,
        /// MoE routing scale factor (must be `> 0.0`).
        pub route_scale: f32 = 1.0,
        /// `true` for sigmoid router, `false` for softmax router.
        pub router_use_sigmoid: bool = false,
        /// AttnRes block boundary stride.
        pub attnres_block_size: u32 = 0,

        // Qwen3.8 / Qwen4 hybrid GDN metadata
        /// Stride of full-attention layers (`4` -> 3 GDN : 1 Full).
        pub full_attn_stride: u32 = 0,
        /// GDN key head count.
        pub gdn_num_k_heads: u32 = 0,
        /// GDN value head count.
        pub gdn_num_v_heads: u32 = 0,
        /// GDN head dimension.
        pub gdn_head_dim: u32 = 0,
        /// GDN conv1d kernel size.
        pub gdn_conv_k: u32 = 0,
        /// Partial RoPE dimension (`0` = full `head_dim`).
        pub partial_rotary_dim: u32 = 0,
        /// Full-attention output gate activation.
        pub attn_gate_type: AttnGateType = AttnGateType::None,
        /// GDN (`linear_attn`) output gate activation (`None` falls back to `attn_gate_type`).
        pub gdn_gate_type: AttnGateType = AttnGateType::None,
        /// QSA indexer head count.
        pub qsa_indexer_heads: u32 = 0,
        /// QSA indexer head dimension.
        pub qsa_indexer_head_dim: u32 = 0,
        /// QSA compression factor.
        pub qsa_compress: u32 = 0,
        /// QSA sparse budget.
        pub qsa_budget: u32 = 0,
        /// Hyper-Connections stream count.
        pub hc_count: u32 = 0,
        /// Hyper-Connections low-rank dimension.
        pub hc_lowrank: u32 = 0,
        /// Shared expert intermediate width.
        pub shared_inter: u32 = 0,
        /// PLE layer index.
        pub ple_layer: u32 = 0,
        /// PLE n-gram length.
        pub ple_ngram: u32 = 0,
        /// PLE head count.
        pub ple_heads: u32 = 0,
        /// PLE per-head dimension.
        pub ple_dim: u32 = 0,

        // GptOss / Qwen2 / Llama-3.1 extensions
        /// Whether `self_attn.{q,k,v,o}_proj` carry additive FP16 biases (`gpt-oss`).
        pub has_attention_bias: bool = false,
        /// Whether `self_attn.{q,k,v}_proj` carry additive FP16 biases without `o_proj` bias (`Qwen2/2.5`).
        pub has_qkv_bias: bool = false,
        /// Clamped SwiGLU limit (`7.0` for `gpt-oss`; `0.0` disables clamping).
        pub swiglu_limit: f32 = 0.0,
        /// Optional YaRN long-context RoPE parameters (`None` = standard RoPE).
        pub rope_yarn: Option<RopeYarnParams> = None,
        /// Optional Llama-3.1 smooth wavelength RoPE scaling parameters (`None` = disabled).
        pub rope_llama3: Option<RopeLlama3Params> = None,
        /// Optional pre-baked per-dimension RoPE wavelength divisors (`rope_freqs.weight` in GGUF).
        pub rope_freqs: Option<RopeFreqs> = None,

        // Unified MLA (`GLM-4.7-Flash` / `DeepSeek-V3`) extensions
        /// Query LoRA compression rank (`768` GLM-4.7-Flash, `1536` DeepSeek-V3).
        pub q_lora_rank: u32 = 0,
        /// KV latent compression rank (`512`).
        pub kv_lora_rank: u32 = 0,
        /// Non-RoPE query/key head dimension (`192` GLM-4.7-Flash, `128` DeepSeek-V3).
        pub qk_nope_head_dim: u32 = 0,
        /// RoPE query/key head dimension (`64`).
        pub qk_rope_head_dim: u32 = 0,
        /// Value head dimension (`256` GLM-4.7-Flash, `128` DeepSeek-V3).
        pub v_head_dim: u32 = 0,
        /// Number of leading dense MLP layers before Sparse MoE begins (`1` GLM, `3` DeepSeek).
        pub first_k_dense_replace: u32 = 0,
        /// `noaux_tc` MoE router expert group count (`1` GLM, `8` DeepSeek).
        pub n_group: u32 = 1,
        /// `noaux_tc` MoE router retained group count (`1` GLM, `4` DeepSeek).
        pub topk_group: u32 = 1,
        /// `noaux_tc` MoE routed weight scaling factor (`1.8` GLM, `2.5` DeepSeek).
        pub routed_scaling_factor: f32 = 1.0,
        /// Whether MLA RoPE pairs even/odd interleaved channels (`true` for GLM-4.7-Flash & DeepSeek-V3).
        pub rope_interleave: bool = false,
        /// DeepSeek-V3 YaRN `mscale_all_dim` exponent (`1.0` DeepSeek-V3, `0.0` GLM-4.7-Flash).
        pub mscale_all_dim: f32 = 0.0,

        // Mistral 5 (NemoChonk) extensions
        /// Mistral 5 (`NemoChonk`) hybrid GDP/DSA + Wide Residual + Latent MXFP4 MoE configuration.
        pub nemochonk: NemoChonkConfig = NemoChonkConfig::DEFAULT,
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
        if matches!(self.family, ModelFamily::NemoChonk) {
            return nemochonk_dsa_blocks(&self.nemochonk);
        }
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

    /// Validates all dimensional, alignment, MoE, looped, EAGLE-3, Qwen3.8, and MLA invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        let align = if matches!(self.family, ModelFamily::GptOssMoe) {
            64
        } else {
            128
        };
        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or(CoreError::InvalidConfig("ModelConfig q_dim overflow"))?;
        let kv_dim = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or(CoreError::InvalidConfig("ModelConfig kv_dim overflow"))?;
        ensure_cfg(
            self.num_hidden_layers > 0
                && self.hidden_size > 0
                && self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.head_dim > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && self.hidden_size.is_multiple_of(align)
                && q_dim.is_multiple_of(128)
                && kv_dim.is_multiple_of(128)
                && self.effective_qkv_in_dim().is_multiple_of(align)
                && self.active_lm_head_vocab > 0
                && self.active_lm_head_vocab <= self.vocab_size,
            "Invalid ModelConfig dimensions",
        )?;

        if self.family.is_moe() {
            ensure_cfg(
                self.num_experts > 0
                    && self.num_experts_per_tok > 0
                    && self.num_experts_per_tok <= self.num_experts
                    && self.moe_intermediate_size > 0
                    && self.moe_intermediate_size.is_multiple_of(align)
                    && self.decoder_sparse_step > 0,
                "Invalid MoE ModelConfig fields",
            )?;
            ensure_cfg(
                self.intermediate_size == 0 || self.intermediate_size.is_multiple_of(align),
                "Invalid intermediate_size in MoE ModelConfig",
            )?;
        } else {
            ensure_cfg(
                self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(128),
                "Invalid dense intermediate_size in ModelConfig",
            )?;
        }

        let non_neg = [
            self.rms_norm_eps,
            self.rope_theta,
            self.swiglu_gate_cap,
            self.swiglu_up_cap,
            self.swiglu_limit,
            self.final_logit_softcap,
            self.qk_clip,
            self.rel_pos_clip,
            self.mscale_all_dim,
        ];
        ensure_cfg(
            non_neg.into_iter().all(|v| v.is_finite() && v >= 0.0)
                && [self.route_scale, self.routed_scaling_factor]
                    .into_iter()
                    .all(|v| v.is_finite() && v > 0.0),
            "Invalid softcap, norm/rope parameter, or routing scale in ModelConfig",
        )?;

        if let Some(ref rf) = self.rope_freqs {
            let eff_rot_dim = if self.family.is_mla() {
                self.qk_rope_head_dim
            } else if self.partial_rotary_dim > 0 {
                self.partial_rotary_dim
            } else {
                self.head_dim
            } as usize;
            ensure_cfg(
                rf.is_valid_for_rot_dim(eff_rot_dim),
                "Invalid rope_freqs in ModelConfig",
            )?;
        }

        self.validate_family_extensions()
    }

    fn validate_family_extensions(&self) -> Result<(), CoreError> {
        let max_aux = EAGLE3_MAX_AUX_LAYERS as u32;
        if self.family.is_eagle3() {
            let two_hidden = self
                .hidden_size
                .checked_mul(2)
                .ok_or(CoreError::InvalidConfig(
                    "ModelConfig EAGLE-3 hidden_size overflow",
                ))?;
            ensure_cfg(
                self.num_aux_layers > 0
                    && self.num_aux_layers <= max_aux
                    && self.effective_qkv_in_dim() == two_hidden,
                "Invalid EAGLE-3 ModelConfig fields",
            )?;
        } else {
            ensure_cfg(
                self.num_aux_layers <= max_aux,
                "Invalid aux_layer_ids count",
            )?;
        }

        match self.family {
            ModelFamily::InklingLoopedMoe => ensure_cfg(
                self.loop_start_layer < self.loop_end_layer
                    && self.loop_end_layer <= self.num_hidden_layers
                    && self.loop_count > 0,
                "Invalid looped transformer ModelConfig fields",
            ),
            ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe => {
                ensure_cfg(
                    self.gdn_num_k_heads > 0
                        && self.gdn_num_v_heads > 0
                        && self.gdn_num_v_heads.is_multiple_of(self.gdn_num_k_heads)
                        && self.gdn_head_dim > 0
                        && self.gdn_conv_k > 0
                        && self.partial_rotary_dim <= self.head_dim
                        && self.partial_rotary_dim.is_multiple_of(2),
                    "Invalid Qwen3.8 GDN/RoPE fields in ModelConfig",
                )?;
                ensure_cfg(
                    self.shared_inter == 0 || self.shared_inter.is_multiple_of(128),
                    "Invalid Qwen3.8 shared_inter in ModelConfig",
                )?;
                ensure_cfg(
                    self.qsa_indexer_heads == 0 || self.qsa_indexer_head_dim > 0,
                    "Invalid Qwen3.8 QSA indexer dimensions in ModelConfig",
                )?;
                ensure_cfg(
                    self.ple_heads == 0
                        || (self.ple_dim > 0
                            && self.ple_ngram > 0
                            && self.ple_layer < self.num_hidden_layers),
                    "Invalid Qwen3.8 PLE parameters in ModelConfig",
                )
            }
            ModelFamily::MlaMoe => ensure_cfg(
                self.kv_lora_rank == 512
                    && self.qk_rope_head_dim == 64
                    && self.qk_nope_head_dim > 0
                    && self.qk_nope_head_dim.is_multiple_of(64)
                    && self.v_head_dim > 0
                    && self.v_head_dim.is_multiple_of(16)
                    && self.q_lora_rank > 0
                    && self.q_lora_rank.is_multiple_of(128)
                    && self.num_attention_heads.is_multiple_of(4)
                    && self.first_k_dense_replace <= self.num_hidden_layers
                    && (1..=16).contains(&self.n_group)
                    && self.num_experts.is_multiple_of(self.n_group)
                    && (1..=self.n_group).contains(&self.topk_group),
                "Invalid MLA ModelConfig parameters",
            ),
            ModelFamily::NemoChonk => validate_nemochonk(self),
            ModelFamily::Qwen3Dense
            | ModelFamily::Eagle3Draft
            | ModelFamily::HybridMoe
            | ModelFamily::GptOssMoe => Ok(()),
        }
    }
}

fn ensure_cfg(ok: bool, msg: &'static str) -> Result<(), CoreError> {
    if ok {
        Ok(())
    } else {
        Err(CoreError::InvalidConfig(msg))
    }
}
