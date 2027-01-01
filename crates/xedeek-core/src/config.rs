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

/// Maximum number of physical layers supported in [`Mamba2Config`] hybrid patterns (`128`).
pub const NEMOTRON_H_MAX_LAYERS: usize = 128;

/// Single-sublayer block type in a `nemotron_h` hybrid Mamba-2 / Attention / MoE / MLP schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NemotronHLayerKind {
    /// Mamba-2 selective state-space mixer (`'M'` / `"mamba"`).
    #[default]
    Mamba,
    /// NoPE Grouped-Query Attention (`'*'` / `"attention"`).
    Attention,
    /// Sparse Mixture-of-Experts (`'E'` / `"moe"`).
    Moe,
    /// Dense squared-ReLU MLP (`'-'` / `"mlp"`).
    Mlp,
}

impl NemotronHLayerKind {
    /// Parses a single character from `hybrid_override_pattern` (`M`, `*`, `E`, `-`).
    #[must_use]
    pub const fn from_pattern_char(ch: char) -> Option<Self> {
        match ch {
            'M' => Some(Self::Mamba),
            '*' => Some(Self::Attention),
            'E' => Some(Self::Moe),
            '-' => Some(Self::Mlp),
            _ => None,
        }
    }

    /// Parses a HuggingFace `layers_block_type` string (`"mamba"`, `"attention"`, `"moe"`, `"mlp"`).
    #[must_use]
    pub fn from_block_type(s: &str) -> Option<Self> {
        match s {
            "mamba" => Some(Self::Mamba),
            "attention" => Some(Self::Attention),
            "moe" => Some(Self::Moe),
            "mlp" => Some(Self::Mlp),
            _ => None,
        }
    }
}

define_config_with_defaults! {
    /// Mamba-2 selective state-space (SSD) parameters and per-layer hybrid pattern (`nemotron_h`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Mamba2Config {
        /// Number of Mamba-2 SSM heads (`64` for Nemotron-3.5-Lightning / Cascade-3).
        pub num_heads: u32 = 0,
        /// Per-head inner dimension (`64`).
        pub head_dim: u32 = 0,
        /// SSM recurrent state size (`128`).
        pub ssm_state_size: u32 = 0,
        /// Number of B/C sharing groups (`8`).
        pub n_groups: u32 = 0,
        /// Causal depthwise `conv1d` kernel width (`4`).
        pub conv_k: u32 = 4,
        /// Whether depthwise `conv1d` carries additive bias (`true` for `nemotron_h`).
        pub use_conv_bias: bool = true,
        /// Optional lower clamp on `dt` (active when `dt_max > 0.0`).
        pub dt_min: f32 = 0.0,
        /// Optional upper clamp on `dt` (`0.0` = unclamped `(0.0, +inf)`).
        pub dt_max: f32 = 0.0,
        /// Number of active layers in `pattern` (`0` when not a Mamba-2 hybrid model).
        pub num_pattern_layers: u32 = 0,
        /// Fixed-capacity per-layer hybrid pattern (`pattern[..num_pattern_layers as usize]`).
        pub pattern: [NemotronHLayerKind; NEMOTRON_H_MAX_LAYERS] =
            [NemotronHLayerKind::Mamba; NEMOTRON_H_MAX_LAYERS],
    }
}

impl Mamba2Config {
    /// Returns `true` when Mamba-2 SSD layers are configured.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.num_heads > 0
            || self.head_dim > 0
            || self.ssm_state_size > 0
            || self.num_pattern_layers > 0
    }

    /// Inner channel width `num_heads * head_dim` (`4096`).
    #[must_use]
    pub const fn d_inner(&self) -> u32 {
        self.num_heads * self.head_dim
    }

    /// Depthwise `conv1d` channel width `d_inner + 2 * n_groups * ssm_state_size` (`6144`).
    #[must_use]
    pub const fn conv_dim(&self) -> u32 {
        self.d_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    /// Fused `in_proj` output width `d_inner + conv_dim + num_heads` (`10304`).
    #[must_use]
    pub const fn in_proj_dim(&self) -> u32 {
        self.d_inner() + self.conv_dim() + self.num_heads
    }

    /// Gated RMSNorm group width `d_inner / n_groups` (`512`).
    #[must_use]
    pub const fn group_size(&self) -> u32 {
        match self.d_inner().checked_div(self.n_groups) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Counts layers matching `kind` inside `pattern[..num_pattern_layers]`.
    #[must_use]
    pub const fn count_kind(&self, kind: NemotronHLayerKind) -> u32 {
        let mut count = 0u32;
        let mut i = 0usize;
        let len = self.num_pattern_layers as usize;
        while i < len && i < NEMOTRON_H_MAX_LAYERS {
            if self.pattern[i] as u8 == kind as u8 {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Populates `pattern` and `num_pattern_layers` from a slice.
    pub fn set_pattern(&mut self, kinds: &[NemotronHLayerKind]) -> Result<(), CoreError> {
        if kinds.is_empty() || kinds.len() > NEMOTRON_H_MAX_LAYERS {
            return Err(CoreError::InvalidConfig(
                "Mamba2Config pattern length out of range 1..=128",
            ));
        }
        self.pattern[..kinds.len()].copy_from_slice(kinds);
        self.num_pattern_layers = kinds.len() as u32;
        Ok(())
    }
}

/// Additive attention projection bias mode for `self_attn.{q,k,v,o}_proj`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttnBias {
    /// No additive attention projection biases.
    #[default]
    None,
    /// Additive biases on `q_proj`, `k_proj`, and `v_proj` only (`Qwen2` / `Qwen2.5`).
    QkvOnly,
    /// Additive biases on `q_proj`, `k_proj`, `v_proj`, and `o_proj` (`gpt-oss`).
    All,
}

impl AttnBias {
    /// Constructs an [`AttnBias`] from QKV and output-projection bias flags.
    #[must_use]
    pub const fn from_flags(has_qkv: bool, has_o: bool) -> Self {
        match (has_qkv, has_o) {
            (_, true) => Self::All,
            (true, false) => Self::QkvOnly,
            (false, false) => Self::None,
        }
    }

    /// Returns `true` if `q_proj`, `k_proj`, and `v_proj` carry additive biases.
    #[must_use]
    pub const fn has_qkv(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` if `o_proj` carries an additive bias.
    #[must_use]
    pub const fn has_o(self) -> bool {
        matches!(self, Self::All)
    }
}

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

define_config_with_defaults! {
    /// Typed architecture parameters for Mistral 5 (`NemoChonk`) hybrid GDP/DSA + Latent MXFP4 MoE models.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct NemoChonkConfig {
        /// Number of fused decoder blocks (`40` for Nano).
        pub num_blocks: u32 = 0,
        /// Number of raw Megatron sublayers in `hybrid_layer_pattern` (`72` for Nano).
        pub num_sublayers: u32 = 0,
        /// Fixed-capacity fused block schedule (`blocks[..num_blocks as usize]`).
        pub blocks: [NemoChonkBlock; NEMOCHONK_MAX_BLOCKS] =
            [NemoChonkBlock::default(); NEMOCHONK_MAX_BLOCKS],
        /// Number of parallel Wide Residual streams (`3`).
        pub num_residual_streams: u32 = 3,
        /// Wide Residual retention `max_forget` parameter (`0.1`).
        pub wide_residual_max_forget: f32 = 0.1,
        /// GDP query/key/value head count (`24`).
        pub gdp_num_heads: u32 = 0,
        /// GDP query/key per-head dimension (`128`).
        pub gdp_qk_head_dim: u32 = 0,
        /// GDP value per-head dimension (`64`).
        pub gdp_v_head_dim: u32 = 0,
        /// GDP Householder update steps per token (`3`).
        pub gdp_num_householder: u32 = 3,
        /// GDP causal depthwise conv1d kernel size (`4`).
        pub gdp_conv_k: u32 = 4,
        /// DSA Lightning Indexer top-k sparse budget (`2048`).
        pub dsa_topk: u32 = 0,
        /// DSA Lightning Indexer head count (`4`).
        pub dsa_idx_heads: u32 = 0,
        /// DSA Lightning Indexer head dimension (`128`).
        pub dsa_idx_head_dim: u32 = 0,
        /// DSA Lightning Indexer LayerNorm epsilon (`1e-6`).
        pub dsa_idx_norm_eps: f32 = 1e-6,
        /// Latent MoE bottleneck projection width (`768`).
        pub moe_latent_dim: u32 = 0,
        /// Clamped squared-ReLU tanh clamp scale (`16.0`).
        pub relu2_clamp_scale: f32 = 16.0,
        /// Whether `router_biases` are added to raw logits (`true`) or sigmoid scores (`false`).
        pub router_bias_on_logits: bool = false,
    }
}

define_config_with_defaults! {
    /// Attention, GDN, QSA, MLA, and RoPE token-mixing parameters on [`ModelConfig`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct TokenMixerConfig {
        /// `true` for per-head QK-norm, `false` otherwise.
        pub has_qk_norm: bool = true,
        /// Additive attention projection bias mode (`None`, `QkvOnly`, or `All`).
        pub attn_bias: AttnBias = AttnBias::None,
        /// Sliding-window attention size (`0` = full).
        pub swa_window_size: u32 = 0,
        /// Global attention stride.
        pub global_attn_stride: u32 = 0,
        /// Stride of full-attention layers (`4` -> 3 GDN : 1 Full).
        pub full_attn_stride: u32 = 0,
        /// Full-attention output gate activation.
        pub attn_gate_type: AttnGateType = AttnGateType::None,
        /// QK clip threshold (`0.0` = disabled).
        pub qk_clip: f32 = 0.0,
        /// Relative position bias clip (`0.0` = disabled).
        pub rel_pos_clip: f32 = 0.0,
        /// Short conv tap count.
        pub sconv_taps: u32 = 0,
        /// `true` when attention layers carry learned softmax sinks (`gpt-oss`).
        pub attn_sinks: bool = false,
        /// `true` when the attention decode path supports mutable `M == 1` command-list patching.
        pub supports_mutable_m1_graph: bool = false,
        /// GDN key head count.
        pub gdn_num_k_heads: u32 = 0,
        /// GDN value head count.
        pub gdn_num_v_heads: u32 = 0,
        /// GDN head dimension.
        pub gdn_head_dim: u32 = 0,
        /// GDN conv1d kernel size.
        pub gdn_conv_k: u32 = 0,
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
        /// Partial RoPE dimension (`0` = full `head_dim`).
        pub partial_rotary_dim: u32 = 0,
        /// Whether MLA RoPE pairs even/odd interleaved channels (`true` for GLM-4.7-Flash & DeepSeek-V3).
        pub rope_interleave: bool = false,
        /// DeepSeek-V3 YaRN `mscale_all_dim` exponent (`1.0` DeepSeek-V3, `0.0` GLM-4.7-Flash).
        pub mscale_all_dim: f32 = 0.0,
        /// Optional YaRN long-context RoPE parameters (`None` = standard RoPE).
        pub rope_yarn: Option<RopeYarnParams> = None,
        /// Optional Llama-3.1 smooth wavelength RoPE scaling parameters (`None` = disabled).
        pub rope_llama3: Option<RopeLlama3Params> = None,
        /// Optional pre-baked per-dimension RoPE wavelength divisors (`rope_freqs.weight` in GGUF).
        pub rope_freqs: Option<RopeFreqs> = None,
        /// 3-axis `[T, H, W]` M-RoPE rotary pair section (`[11, 11, 10]` for Qwen4-VL).
        pub mrope_section: [u32; 3] = [11, 11, 10],
        /// Whether M-RoPE axes are interleaved (`true`) or contiguous blocks (`false`).
        pub mrope_interleaved: bool = true,
        /// Mamba-2 SSD and `nemotron_h` hybrid layer pattern parameters.
        pub mamba2: Mamba2Config,
    }
}

define_config_with_defaults! {
    /// Residual topology, looped schedule, Hyper-Connections, PLE, and output softcap parameters.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ResidualConfig {
        /// `true` if hidden norm is applied before the residual add.
        pub norm_before_residual: bool = false,
        /// Hyper-Connections stream count.
        pub hc_count: u32 = 0,
        /// Hyper-Connections low-rank dimension.
        pub hc_lowrank: u32 = 0,
        /// AttnRes block boundary stride.
        pub attnres_block_size: u32 = 0,
        /// First physical layer in the looped core.
        pub loop_start_layer: u32 = 0,
        /// Exclusive end physical layer in the looped core.
        pub loop_end_layer: u32 = 0,
        /// Loop pass count.
        pub loop_count: u32 = 1,
        /// Cross-pass controller rank.
        pub controller_rank: u32 = 0,
        /// PLE layer index.
        pub ple_layer: u32 = 0,
        /// PLE n-gram length.
        pub ple_ngram: u32 = 0,
        /// PLE head count.
        pub ple_heads: u32 = 0,
        /// PLE per-head dimension.
        pub ple_dim: u32 = 0,
        /// Final logit softcap (`0.0` = disabled).
        pub final_logit_softcap: f32 = 0.0,
    }
}

define_config_with_defaults! {
    /// Sparse Mixture-of-Experts routing, sizing, and activation-cap parameters.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct MoeConfig {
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
        /// Shared expert intermediate width.
        pub shared_inter: u32 = 0,
        /// Softcap for SwiGLU gate (`0.0` = uncapped).
        pub swiglu_gate_cap: f32 = 0.0,
        /// Softcap for SwiGLU up (`0.0` = uncapped).
        pub swiglu_up_cap: f32 = 0.0,
        /// Clamped SwiGLU limit (`7.0` for `gpt-oss`; `0.0` disables clamping).
        pub swiglu_limit: f32 = 0.0,
        /// MoE routing scale factor (must be `> 0.0`).
        pub route_scale: f32 = 1.0,
        /// `true` for sigmoid router, `false` for softmax router.
        pub router_use_sigmoid: bool = false,
        /// `true` for additive-bias MoE routing (`gpt-oss`) instead of standard `Router512` / hybrid offload.
        pub uses_bias_router: bool = false,
        /// Number of leading dense MLP layers before Sparse MoE begins (`1` GLM, `3` DeepSeek).
        pub first_k_dense_replace: u32 = 0,
        /// `noaux_tc` MoE router expert group count (`1` GLM, `8` DeepSeek).
        pub n_group: u32 = 1,
        /// `noaux_tc` MoE router retained group count (`1` GLM, `4` DeepSeek).
        pub topk_group: u32 = 1,
        /// `noaux_tc` MoE routed weight scaling factor (`1.8` GLM, `2.5` DeepSeek / Nemotron-H).
        pub routed_scaling_factor: f32 = 1.0,
        /// `true` for non-gated squared-ReLU (`relu(up_proj(x))^2`) MLP / MoE (`nemotron_h`).
        pub mlp_use_relu2: bool = false,
    }
}

define_config_with_defaults! {
    /// Multi-Token Prediction (`MTP`) and speculative feature-fusion (`EAGLE-3` / `DFlash`) metadata.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct MtpConfig {
        /// Explicit QKV input dimension (`0` defaults to `hidden_size`).
        pub qkv_input_dim: u32 = 0,
        /// Number of auxiliary target layers fused by EAGLE-3 / DFlash.
        pub num_aux_layers: u32 = 0,
        /// Auxiliary target layer indices.
        pub aux_layer_ids: [u32; EAGLE3_MAX_AUX_LAYERS] = [0; EAGLE3_MAX_AUX_LAYERS],
        /// Built-in sequential MTP speculation depth (`3` for NemoChonk; `0` when absent).
        pub depth: u32 = 0,
    }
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
    let (nc, moe) = (&cfg.nemochonk, &cfg.moe);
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
            && (1..=512).contains(&moe.num_experts)
            && (1..=16).contains(&moe.num_experts_per_tok),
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

/// Typed model architecture family carried directly on [`ModelConfig`] for diagnostic,
/// logging, and CLI display metadata.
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
    /// NVIDIA `nemotron_h` hybrid Mamba-2 SSD + NoPE GQA-128 + ReLU^2 MoE/MLP.
    NemotronH,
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
            Self::NemotronH => "nemotron-h",
        }
    }

    /// Human-readable display name for CLI diagnostics and error messages.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Qwen3Dense => "Qwen3-Dense",
            Self::Eagle3Draft => "EAGLE-3",
            Self::HybridMoe => "Hybrid-MoE",
            Self::InklingLoopedMoe => "Inkling-2-Mini",
            Self::Qwen38Dense => "Qwen3.8-Dense",
            Self::FlashNextMoe => "FlashNext",
            Self::GptOssMoe => "gpt-oss",
            Self::MlaMoe => "MLA-MoE",
            Self::NemoChonk => "NemoChonk",
            Self::NemotronH => "Nemotron-H",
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
                | Self::NemotronH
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
    /// Unified runtime configuration for Qwen3, EAGLE-3, Sparse MoE, Inkling, Qwen3.8, GptOss, MLA, and NemoChonk models.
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
        /// Attention, GDN, QSA, MLA, and RoPE token-mixing configuration.
        pub mixer: TokenMixerConfig,
        /// Residual stream, looped schedule, Hyper-Connections, PLE, and softcap configuration.
        pub residual: ResidualConfig,
        /// Sparse Mixture-of-Experts routing, sizing, and activation-cap configuration.
        pub moe: MoeConfig,
        /// Multi-Token Prediction and speculative feature-fusion configuration.
        pub mtp: MtpConfig,
        /// Mistral 5 (`NemoChonk`) hybrid GDP/DSA + Wide Residual + Latent MXFP4 MoE configuration.
        pub nemochonk: NemoChonkConfig,
    }
}

impl ModelConfig {
    /// Returns the effective GDN (`linear_attn`) output gate activation, falling back to
    /// `mixer.attn_gate_type` when `mixer.gdn_gate_type` is unset (`AttnGateType::None`).
    #[must_use]
    pub const fn effective_gdn_gate_type(&self) -> AttnGateType {
        match self.mixer.gdn_gate_type {
            AttnGateType::None => self.mixer.attn_gate_type,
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
        (2 * self.mixer.gdn_num_k_heads + self.mixer.gdn_num_v_heads) * self.mixer.gdn_head_dim
    }

    /// GDN value projection width `gdn_num_v_heads * gdn_head_dim`.
    #[must_use]
    pub const fn gdn_v_dim(&self) -> u32 {
        self.mixer.gdn_num_v_heads * self.mixer.gdn_head_dim
    }

    /// Returns `true` when structural GDN (`linear_attn`) dimensions are configured.
    #[must_use]
    pub const fn has_gdn(&self) -> bool {
        self.mixer.gdn_num_k_heads > 0
            || self.mixer.gdn_num_v_heads > 0
            || self.mixer.gdn_head_dim > 0
            || self.mixer.gdn_conv_k > 0
    }

    /// Returns `true` when structural Mamba-2 SSD (`nemotron_h`) parameters are configured.
    #[must_use]
    pub const fn has_mamba2(&self) -> bool {
        self.mixer.mamba2.is_enabled()
    }

    /// Returns `true` when structural Multi-Head Latent Attention (`MLA`) ranks are configured.
    #[must_use]
    pub const fn has_mla(&self) -> bool {
        self.mixer.kv_lora_rank > 0 || self.mixer.q_lora_rank > 0
    }

    /// Returns `true` when structural Sparse MoE fields are configured.
    #[must_use]
    pub const fn has_moe(&self) -> bool {
        self.moe.num_experts > 0
            || self.moe.num_experts_per_tok > 0
            || self.moe.moe_intermediate_size > 0
    }

    /// Returns `true` when structural Wide-Residual GDP/DSA fused blocks are configured.
    #[must_use]
    pub const fn has_nemochonk_blocks(&self) -> bool {
        self.nemochonk.num_blocks > 0
            || self.nemochonk.gdp_num_heads > 0
            || self.nemochonk.dsa_topk > 0
            || self.nemochonk.moe_latent_dim > 0
    }

    /// Returns `true` when a looped transformer schedule is configured.
    #[must_use]
    pub const fn is_looped_schedule(&self) -> bool {
        self.residual.loop_count > 1
            && self.residual.loop_end_layer > self.residual.loop_start_layer
    }

    /// Returns `true` when feature-fusion QKV input widening (`mtp.qkv_input_dim > 0`) is configured.
    #[must_use]
    pub const fn is_feature_fusion_draft(&self) -> bool {
        self.mtp.qkv_input_dim > 0
    }

    /// Returns `true` if `layer_idx` uses Gated DeltaNet instead of full/QSA attention.
    #[must_use]
    pub const fn is_gdn_layer(&self, layer_idx: u32) -> bool {
        self.has_gdn()
            && self.mixer.full_attn_stride > 1
            && !(layer_idx + 1).is_multiple_of(self.mixer.full_attn_stride)
    }

    /// Returns `true` when `layer_idx` uses sliding-window attention (`swa_window_size > 0`).
    #[must_use]
    pub const fn is_swa_layer(&self, layer_idx: u32) -> bool {
        self.mixer.swa_window_size > 0
            && self.mixer.global_attn_stride > 1
            && !(layer_idx + 1).is_multiple_of(self.mixer.global_attn_stride)
    }

    /// Number of layers that maintain a full-attention KV cache.
    #[must_use]
    pub const fn num_full_attn_layers(&self) -> u32 {
        if self.has_nemochonk_blocks() {
            return nemochonk_dsa_blocks(&self.nemochonk);
        }
        if self.has_mamba2() {
            return self.mixer.mamba2.count_kind(NemotronHLayerKind::Attention);
        }
        if !self.is_looped_schedule()
            && self.mixer.swa_window_size > 0
            && self.mixer.global_attn_stride > 1
        {
            return self.num_hidden_layers / self.mixer.global_attn_stride;
        }
        if self.has_gdn() && self.mixer.full_attn_stride > 1 {
            return self.num_hidden_layers / self.mixer.full_attn_stride;
        }
        self.logical_num_layers()
    }

    /// Effective input width of the QKV projection (`mtp.qkv_input_dim` if non-zero, else `hidden_size`).
    #[must_use]
    pub const fn effective_qkv_in_dim(&self) -> u32 {
        if self.mtp.qkv_input_dim != 0 {
            self.mtp.qkv_input_dim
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

    /// Active auxiliary target layer indices (`&self.mtp.aux_layer_ids[..count]`).
    #[must_use]
    pub fn aux_layers(&self) -> &[u32] {
        let count = (self.mtp.num_aux_layers as usize).min(self.mtp.aux_layer_ids.len());
        &self.mtp.aux_layer_ids[..count]
    }

    /// Input width of the EAGLE-3 feature-fusion FC layer (`0` for non-feature-fusion models).
    #[must_use]
    pub const fn eagle_fc_in_dim(&self) -> u32 {
        if self.is_feature_fusion_draft() {
            self.mtp.num_aux_layers * self.hidden_size
        } else {
            0
        }
    }

    /// Total logical layers executed per token (accounting for looped cores).
    #[must_use]
    pub const fn logical_num_layers(&self) -> u32 {
        let r = &self.residual;
        if !self.is_looped_schedule() {
            return self.num_hidden_layers;
        }
        self.num_hidden_layers + (r.loop_count - 1) * (r.loop_end_layer - r.loop_start_layer)
    }

    /// Returns `true` when `layer_idx` uses a dense SwiGLU MLP instead of Sparse MoE.
    #[must_use]
    pub const fn is_dense_mlp_layer(&self, layer_idx: u32) -> bool {
        self.has_moe() && layer_idx < self.moe.first_k_dense_replace
    }

    /// Total MLA Q/K head dimension (`qk_nope_head_dim + qk_rope_head_dim`).
    #[must_use]
    pub const fn mla_qk_head_dim(&self) -> u32 {
        self.mixer.qk_nope_head_dim + self.mixer.qk_rope_head_dim
    }

    /// Effective MLA attention softmax scale (`(d_nope + d_rope)^(-0.5) * mscale_attn^2`).
    #[must_use]
    pub fn mla_softmax_scale(&self) -> f32 {
        let qk = f64::from(self.mla_qk_head_dim().max(1));
        let base = 1.0 / qk.sqrt();
        let mult = self
            .mixer
            .rope_yarn
            .map_or(1.0, |y| y.softmax_scale_multiplier());
        (base * mult) as f32
    }

    /// Bytes per token for a Q8_0 KV cache across all full-attention layers.
    #[must_use]
    pub const fn kv_bytes_per_token(&self) -> usize {
        if self.has_mla() {
            // Compressed MLA KV: c_kv[512] Q8_0_G32 (512B i8 + 32B f16 scales) + k_pe[64] FP16 (128B).
            return (self.num_hidden_layers as usize) * 672;
        }
        (self.num_full_attn_layers() as usize)
            * 2
            * (self.num_key_value_heads as usize)
            * ((self.head_dim as usize) + core::mem::size_of::<u16>())
    }

    /// Validates all dimensional, alignment, MoE, looped, feature-fusion, GDN, MLA, and Wide-Residual invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        let (m, r, moe) = (&self.mixer, &self.residual, &self.moe);
        let align = if self.head_dim == 64
            || m.attn_sinks
            || moe.swiglu_limit > 0.0
            || self.has_nemochonk_blocks()
            || self.has_mamba2()
        {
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

        if self.has_moe() {
            ensure_cfg(
                moe.num_experts > 0
                    && moe.num_experts_per_tok > 0
                    && moe.num_experts_per_tok <= moe.num_experts
                    && moe.moe_intermediate_size > 0
                    && moe.moe_intermediate_size.is_multiple_of(align)
                    && moe.decoder_sparse_step > 0,
                "Invalid MoE ModelConfig fields",
            )?;
            ensure_cfg(
                self.intermediate_size == 0 || self.intermediate_size.is_multiple_of(align),
                "Invalid intermediate_size in MoE ModelConfig",
            )?;
        } else if !self.has_mamba2() {
            ensure_cfg(
                self.intermediate_size > 0 && self.intermediate_size.is_multiple_of(128),
                "Invalid dense intermediate_size in ModelConfig",
            )?;
        } else {
            ensure_cfg(
                self.intermediate_size == 0 || self.intermediate_size.is_multiple_of(align),
                "Invalid Mamba-2 dense intermediate_size in ModelConfig",
            )?;
        }

        let non_neg = [
            self.rms_norm_eps,
            self.rope_theta,
            moe.swiglu_gate_cap,
            moe.swiglu_up_cap,
            moe.swiglu_limit,
            r.final_logit_softcap,
            m.qk_clip,
            m.rel_pos_clip,
            m.mscale_all_dim,
        ];
        ensure_cfg(
            non_neg.into_iter().all(|v| v.is_finite() && v >= 0.0)
                && [moe.route_scale, moe.routed_scaling_factor]
                    .into_iter()
                    .all(|v| v.is_finite() && v > 0.0),
            "Invalid softcap, norm/rope parameter, or routing scale in ModelConfig",
        )?;

        if let Some(ref rf) = m.rope_freqs {
            let eff_rot_dim = match (self.has_mla(), m.partial_rotary_dim) {
                (true, _) => m.qk_rope_head_dim,
                (false, d) if d > 0 => d,
                _ => self.head_dim,
            } as usize;
            ensure_cfg(
                rf.is_valid_for_rot_dim(eff_rot_dim),
                "Invalid rope_freqs in ModelConfig",
            )?;
        }

        self.validate_structural_extensions()
    }

    fn validate_structural_extensions(&self) -> Result<(), CoreError> {
        let (m, r, moe, mtp) = (&self.mixer, &self.residual, &self.moe, &self.mtp);
        let max_aux = EAGLE3_MAX_AUX_LAYERS as u32;
        if self.is_feature_fusion_draft() {
            let two_hidden = self
                .hidden_size
                .checked_mul(2)
                .ok_or(CoreError::InvalidConfig(
                    "ModelConfig EAGLE-3 hidden_size overflow",
                ))?;
            ensure_cfg(
                mtp.num_aux_layers > 0
                    && mtp.num_aux_layers <= max_aux
                    && self.effective_qkv_in_dim() == two_hidden,
                "Invalid EAGLE-3 ModelConfig fields",
            )?;
        } else {
            ensure_cfg(mtp.num_aux_layers <= max_aux, "Invalid aux_layer_ids count")?;
        }

        if r.loop_count != 1 || r.loop_start_layer > 0 || r.loop_end_layer > 0 {
            ensure_cfg(
                r.loop_start_layer < r.loop_end_layer
                    && r.loop_end_layer <= self.num_hidden_layers
                    && r.loop_count > 0,
                "Invalid looped transformer ModelConfig fields",
            )?;
        }

        if self.has_gdn() {
            ensure_cfg(
                m.gdn_num_k_heads > 0
                    && m.gdn_num_v_heads > 0
                    && m.gdn_num_v_heads.is_multiple_of(m.gdn_num_k_heads)
                    && m.gdn_head_dim > 0
                    && m.gdn_conv_k > 0,
                "Invalid GDN fields in ModelConfig",
            )?;
            ensure_cfg(
                moe.shared_inter == 0 || moe.shared_inter.is_multiple_of(128),
                "Invalid shared_inter in ModelConfig",
            )?;
        }
        ensure_cfg(
            m.partial_rotary_dim <= self.head_dim && m.partial_rotary_dim.is_multiple_of(2),
            "Invalid partial_rotary_dim in ModelConfig",
        )?;
        ensure_cfg(
            m.qsa_indexer_heads == 0 || m.qsa_indexer_head_dim > 0,
            "Invalid QSA indexer dimensions in ModelConfig",
        )?;
        ensure_cfg(
            r.ple_heads == 0
                || (r.ple_dim > 0 && r.ple_ngram > 0 && r.ple_layer < self.num_hidden_layers),
            "Invalid PLE parameters in ModelConfig",
        )?;

        if self.has_mla() {
            ensure_cfg(
                m.kv_lora_rank == 512
                    && m.qk_rope_head_dim == 64
                    && m.qk_nope_head_dim > 0
                    && m.qk_nope_head_dim.is_multiple_of(64)
                    && m.v_head_dim > 0
                    && m.v_head_dim.is_multiple_of(16)
                    && m.q_lora_rank > 0
                    && m.q_lora_rank.is_multiple_of(128)
                    && self.num_attention_heads.is_multiple_of(4)
                    && moe.first_k_dense_replace <= self.num_hidden_layers
                    && (1..=16).contains(&moe.n_group)
                    && moe.num_experts.is_multiple_of(moe.n_group)
                    && (1..=moe.n_group).contains(&moe.topk_group),
                "Invalid MLA ModelConfig parameters",
            )?;
        }

        if self.has_nemochonk_blocks() {
            validate_nemochonk(self)?;
        }
        if self.has_mamba2() {
            validate_mamba2(self)?;
        }
        Ok(())
    }
}

fn validate_mamba2(cfg: &ModelConfig) -> Result<(), CoreError> {
    let mb = &cfg.mixer.mamba2;
    let d_inner = mb
        .num_heads
        .checked_mul(mb.head_dim)
        .ok_or(CoreError::InvalidConfig("Mamba2 d_inner overflow"))?;
    let conv_dim = mb.conv_dim();
    ensure_cfg(
        mb.num_pattern_layers > 0
            && mb.num_pattern_layers == cfg.num_hidden_layers
            && (mb.num_pattern_layers as usize) <= NEMOTRON_H_MAX_LAYERS
            && mb.num_heads > 0
            && mb.head_dim > 0
            && mb.head_dim.is_multiple_of(16)
            && d_inner.is_multiple_of(64)
            && mb.ssm_state_size == 128
            && mb.n_groups > 0
            && mb.num_heads.is_multiple_of(mb.n_groups)
            && (d_inner / mb.n_groups).is_multiple_of(16)
            && mb.conv_k == 4
            && conv_dim.is_multiple_of(64)
            && mb.dt_min.is_finite()
            && mb.dt_max.is_finite()
            && mb.dt_min >= 0.0
            && mb.dt_max >= 0.0
            && (mb.dt_max == 0.0 || mb.dt_min <= mb.dt_max),
        "Invalid Mamba-2 ModelConfig parameters",
    )
}

fn ensure_cfg(ok: bool, msg: &'static str) -> Result<(), CoreError> {
    if ok {
        Ok(())
    } else {
        Err(CoreError::InvalidConfig(msg))
    }
}
