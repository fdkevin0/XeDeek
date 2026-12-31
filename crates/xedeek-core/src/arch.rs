//! Declarative model architecture IR (`ModelPlan`) and canonical runner route classification.

use std::collections::BTreeSet;

use crate::config::{
    ModelConfig, MtpConfig, NemoChonkFfnKind, NemoChonkMixerKind, NemotronHLayerKind,
};
use crate::error::CoreError;
use crate::roles::{AttnGateType, TensorDType, WeightQuant};
use crate::rope::{RopeFreqs, RopeLlama3Params, RopeYarnParams};

/// Speculative decoding drafter modes supported structurally or by a runner backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftSupport {
    /// Speculative decoding is not supported for this architecture/backend.
    Unsupported,
    /// Only embedded MTP weights are supported; external drafters are rejected.
    EmbeddedMtpOnly,
    /// Embedded MTP speculation is supported.
    EmbeddedMtp,
    /// External EAGLE-3 or DFlash2 drafters are supported.
    Eagle3OrDFlash2,
    /// External DFlash2 drafters are supported.
    DFlash2,
    /// Both embedded MTP and external (`EAGLE-3` / `DFlash2`) drafters are supported.
    All,
    /// No speculative drafter path is wired for this architecture/backend.
    None,
}

impl DraftSupport {
    /// Intersects structural draft compatibility with a runner backend's wired draft support.
    #[must_use]
    pub const fn intersect(self, backend: Self) -> Self {
        use DraftSupport::{
            All, DFlash2, Eagle3OrDFlash2, EmbeddedMtp, EmbeddedMtpOnly, None as NoDraft,
            Unsupported,
        };
        match (self, backend) {
            (Unsupported, _) | (_, Unsupported) => Unsupported,
            (s, All) | (All, s) => s,
            (EmbeddedMtpOnly, EmbeddedMtpOnly | EmbeddedMtp) | (EmbeddedMtp, EmbeddedMtpOnly) => {
                EmbeddedMtpOnly
            }
            (EmbeddedMtp, EmbeddedMtp) => EmbeddedMtp,
            (Eagle3OrDFlash2, Eagle3OrDFlash2) => Eagle3OrDFlash2,
            (Eagle3OrDFlash2 | DFlash2, DFlash2) | (DFlash2, Eagle3OrDFlash2) => DFlash2,
            _ => NoDraft,
        }
    }
}

/// Architecture-intrinsic capabilities derived purely from [`ModelPlan`] structure,
/// independent of which runner backend executes the plan.
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative structural capability flags derived from ModelPlan"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuralCapabilities {
    /// Plan contains at least one Per-Layer Embedding (`PLE`) layer.
    pub supports_ple_quant: bool,
    /// Plan uses KV-paged GQA/QSA/DSA attention with `head_dim ∈ {128, 256}`, unlocking
    /// `KvQuantMode::{Q8_0, Q4_0, K8V4}` structurally.
    pub supports_kv_quant: bool,
    /// Plan contains Sparse Mixture-of-Experts layers (`ChannelMixerSpec::SparseMoe`).
    pub supports_moe: bool,
    /// Plan has paged/tiered KV cache layers eligible for zero-Host-USM direct-to-NVMe spilling.
    pub supports_zero_host_kv: bool,
    /// Plan has no recurrent state (`Gdn` / `SConv` / `Gdp` / `Ple`), so in-place KV rewind is exact.
    pub supports_inplace_rewind: bool,
    /// Structural speculative drafter compatibility derived from `plan.mtp` and architecture traits.
    pub draft_support: DraftSupport,
}

impl StructuralCapabilities {
    /// Intersects structural capabilities with a runner backend's implementation limits.
    #[must_use]
    pub const fn intersect(self, backend: BackendCapabilities) -> EffectiveCapabilities {
        let max_batch_size = if self.supports_inplace_rewind {
            backend.max_batch_size
        } else if backend.max_recurrent_batch_size < backend.max_batch_size {
            backend.max_recurrent_batch_size
        } else {
            backend.max_batch_size
        };
        let default_prefill_chunk_m = if backend.default_prefill_chunk_m == 512
            && (self.supports_moe || !self.supports_inplace_rewind)
        {
            256
        } else {
            backend.default_prefill_chunk_m
        };
        EffectiveCapabilities {
            supports_ple_quant: self.supports_ple_quant && backend.supports_ple_quant,
            supports_kv_quant: self.supports_kv_quant && backend.supports_kv_quant,
            supports_vram_headroom: self.supports_moe && backend.supports_vram_headroom,
            supports_moe_pruning: self.supports_moe && backend.supports_moe_pruning,
            supports_zero_host_kv: self.supports_zero_host_kv && backend.supports_zero_host_kv,
            supports_inplace_rewind: self.supports_inplace_rewind
                && backend.supports_inplace_rewind,
            max_batch_size,
            draft_support: self.draft_support.intersect(backend.draft_support),
            default_prefill_chunk_m,
            prefer_all_physical_cores_single_ccd: self.supports_moe
                && backend.prefer_all_physical_cores_single_ccd,
        }
    }
}

/// Implementation limits of a specific [`EngineRoute`] runner backend.
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative per-backend capability implementation flags"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Backend wires PLE N-gram RAM quantization (`ple_quant`).
    pub supports_ple_quant: bool,
    /// Backend wires configurable KV cache quantization (`kv_quant`).
    pub supports_kv_quant: bool,
    /// Backend wires configurable VRAM headroom (`vram_headroom_mb`) for hybrid hot/cold MoE.
    pub supports_vram_headroom: bool,
    /// Backend wires dynamic MoE router pruning (`moe_top_p`, `moe_min_k`).
    pub supports_moe_pruning: bool,
    /// Backend wires zero-Host-USM direct-to-NVMe cold KV spilling (`--zero-host-kv`).
    pub supports_zero_host_kv: bool,
    /// Backend supports exact in-place KV rewind when the plan has no recurrent state.
    pub supports_inplace_rewind: bool,
    /// Maximum continuous-batching concurrency for append-only KV plans.
    pub max_batch_size: usize,
    /// Maximum continuous-batching concurrency for plans with recurrent state (`Gdn`/`Gdp`/`SConv`/`Ple`).
    pub max_recurrent_batch_size: usize,
    /// Speculative decoding drafter modes wired in this backend.
    pub draft_support: DraftSupport,
    /// Default prefill chunk token width (`M`) for this backend.
    pub default_prefill_chunk_m: usize,
    /// Whether CPU MoE prefill should expand to all physical cores on single-CCD hosts.
    pub prefer_all_physical_cores_single_ccd: bool,
}

impl BackendCapabilities {
    /// Returns the implementation capability profile for `route`.
    #[must_use]
    pub const fn for_route(route: EngineRoute) -> Self {
        match route {
            EngineRoute::Compiled => Self {
                supports_ple_quant: true,
                supports_kv_quant: true,
                supports_vram_headroom: true,
                supports_moe_pruning: true,
                supports_zero_host_kv: true,
                supports_inplace_rewind: true,
                max_batch_size: 8,
                max_recurrent_batch_size: 4,
                draft_support: DraftSupport::All,
                default_prefill_chunk_m: 512,
                prefer_all_physical_cores_single_ccd: false,
            },
        }
    }
}

/// Effective runtime capabilities computed as `StructuralCapabilities ∩ BackendCapabilities`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative effective capability feature flags"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveCapabilities {
    /// Whether the engine supports PLE N-gram RAM quantization (`ple_quant`).
    pub supports_ple_quant: bool,
    /// Whether the engine supports configurable KV cache quantization (`kv_quant`).
    pub supports_kv_quant: bool,
    /// Whether the engine supports configurable VRAM headroom (`vram_headroom_mb`).
    pub supports_vram_headroom: bool,
    /// Whether the engine supports dynamic MoE router pruning (`moe_top_p`, `moe_min_k`).
    pub supports_moe_pruning: bool,
    /// Whether the engine supports zero-Host-USM direct-to-NVMe cold KV spilling (`--zero-host-kv`).
    pub supports_zero_host_kv: bool,
    /// Whether exact in-place KV rewind is supported without snapshot rollback.
    pub supports_inplace_rewind: bool,
    /// Maximum continuous-batching concurrency supported for this plan and backend.
    pub max_batch_size: usize,
    /// Speculative decoding drafter support for this plan and backend.
    pub draft_support: DraftSupport,
    /// Default prefill chunk token width (`M`) for this plan and backend.
    pub default_prefill_chunk_m: usize,
    /// Whether CPU MoE prefill should expand to all physical cores on single-CCD hosts.
    pub prefer_all_physical_cores_single_ccd: bool,
}

/// Canonical runner route derived purely from declarative [`ModelPlan`] features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineRoute {
    /// Compiled static fused-opcode engine (`CompiledRunner` / `CompiledEngine`).
    Compiled,
}

impl EngineRoute {
    /// Classifies a declarative [`ModelPlan`] into its canonical target runner route
    /// purely from structural plan features (`None` for draft-only feature-fusion models).
    #[must_use]
    pub fn from_plan(plan: &ModelPlan) -> Option<Self> {
        if plan.is_draft_only() {
            return None;
        }
        Some(Self::Compiled)
    }

    /// Returns the backend implementation capability profile for this route.
    #[must_use]
    pub const fn backend_capabilities(self) -> BackendCapabilities {
        BackendCapabilities::for_route(self)
    }
}

/// Complete declarative intermediate representation of a transformer model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPlan {
    /// Core hidden, vocabulary, context, and normalization dimensions.
    pub dims: CoreDims,
    /// Rotary positional embedding configuration.
    pub rope: RopeSpec,
    /// Residual stream topology across layers.
    pub residual: ResidualSpec,
    /// Execution schedule over physical layers.
    pub schedule: ScheduleSpec,
    /// Explicit per-layer execution plan (length equals physical layer count).
    pub layers: Vec<LayerPlan>,
    /// Physical layer indices carrying Per-Layer Embedding (`PLE`) tables.
    pub ple_layers: Vec<u32>,
    /// Short-convolution tap count (`> 0` when layers carry recurrent `SConv` ring state).
    pub sconv_taps: u32,
    /// Multi-Token Prediction (`MTP`) and feature-fusion draft metadata.
    pub mtp: MtpConfig,
    /// Optional final logit softcapping threshold (`tanh(x / cap) * cap`).
    pub logit_softcap: Option<f32>,
    /// Model-wide quantization defaults and checkpoint pre-quantization metadata.
    pub quant: ModelQuantSpec,
    /// Discovered Safetensors key prefixes and top-level weight names.
    pub tensor_map: TensorNamingSpec,
}

/// Core model dimensions and embedding/normalization parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoreDims {
    /// Residual stream width (`hidden_size`).
    pub hidden_size: u32,
    /// Full vocabulary size (`vocab_size`).
    pub vocab_size: u32,
    /// Active LM head vocabulary size (`<= vocab_size`).
    pub active_vocab_size: u32,
    /// Maximum positional embedding length (`max_position_embeddings`).
    pub max_position_embeddings: u32,
    /// RMSNorm epsilon (`>= 0.0`).
    pub rms_norm_eps: f32,
    /// Whether input token embeddings are tied to the LM head weights.
    pub tie_word_embeddings: bool,
    /// Whether layer, Q/K, and final RMSNorm weights use zero-centered `+1.0` offset (`Qwen3.8`).
    pub norm_add_one: bool,
}

impl Default for CoreDims {
    fn default() -> Self {
        Self {
            hidden_size: 0,
            vocab_size: 151_936,
            active_vocab_size: 151_936,
            max_position_embeddings: 40_960,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            norm_add_one: false,
        }
    }
}

/// Rotary Positional Embedding (`RoPE`) configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeSpec {
    /// RoPE base frequency (`rope_theta`).
    pub theta: f32,
    /// Partial rotary dimension (`0` applies RoPE to the full head dimension).
    pub partial_rotary_dim: u32,
    /// Whether RoPE pairs even/odd interleaved channels.
    pub interleave: bool,
    /// Optional YaRN long-context RoPE scaling parameters.
    pub yarn: Option<RopeYarnParams>,
    /// Optional Llama-3.1 smooth wavelength RoPE scaling parameters.
    pub llama3: Option<RopeLlama3Params>,
    /// Optional pre-baked per-dimension RoPE wavelength divisors (`rope_freqs.weight`).
    pub freqs: Option<RopeFreqs>,
    /// Whether multimodal 3D/mRoPE position indexing is enabled.
    pub mrope: bool,
    /// 3-axis `[T, H, W]` M-RoPE rotary pair section (`[11, 11, 10]` for Qwen4-VL).
    pub mrope_section: [u32; 3],
    /// Whether M-RoPE axes are interleaved (`true`) or contiguous blocks (`false`).
    pub mrope_interleaved: bool,
}

impl Default for RopeSpec {
    fn default() -> Self {
        Self {
            theta: 1_000_000.0,
            partial_rotary_dim: 0,
            interleave: false,
            yarn: None,
            llama3: None,
            freqs: None,
            mrope: false,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
        }
    }
}

/// Model-wide residual stream topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResidualSpec {
    /// Standard single-stream Pre-RMSNorm residual connection.
    #[default]
    Standard,
    /// Multi-stream dynamic/static Hyper-Connections (`DHC`).
    DynamicHc {
        /// Number of parallel residual streams (e.g. `4` for DHC-4).
        streams: u32,
        /// Low-rank bottleneck width for dynamic mixing projections.
        lowrank: u32,
        /// Whether a final stream-collapse mixer is present before the final norm.
        has_final_mixer: bool,
    },
    /// Block-wise depth attention residual (`AttnRes`).
    AttnRes {
        /// Number of layers per AttnRes block boundary.
        block_size: u32,
    },
    /// Static multi-stream Wide Residual connection (`NemoChonk`).
    WideResidual {
        /// Number of parallel FP32 residual streams (e.g. `3`).
        streams: u32,
    },
}

/// Execution schedule over physical transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScheduleSpec {
    /// Execute physical layers `0..layers.len()` once in order.
    #[default]
    Linear,
    /// Execute a core slice `start..end` repeatedly `repeats` times.
    Looped {
        /// Inclusive start physical layer index of the looped core.
        start: u32,
        /// Exclusive end physical layer index of the looped core.
        end: u32,
        /// Number of passes over `start..end` (`>= 1`).
        repeats: u32,
    },
}

/// Declarative specification of a single physical transformer layer.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerPlan {
    /// Zero-based physical layer index.
    pub layer_idx: u32,
    /// Token-mixing operator for this layer.
    pub token_mixer: TokenMixerSpec,
    /// Channel-mixing operator for this layer.
    pub channel_mixer: ChannelMixerSpec,
}

/// Attention context window mode for GQA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttnWindow {
    /// Unbounded causal full attention.
    #[default]
    Full,
    /// Sliding-window attention with the given window size in tokens.
    Sliding(u32),
}

/// Per-layer token-mixing operator specification.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenMixerSpec {
    /// No token mixer (channel-mixer-only layer, e.g. `E`/`-` layers in `nemotron_h`).
    None,
    /// Grouped-Query Attention (covering GQA, SWA, QSA, output gates, biases, and sinks).
    Gqa {
        /// Number of query attention heads.
        n_heads: u32,
        /// Number of key/value attention heads.
        n_kv_heads: u32,
        /// Per-head dimension.
        head_dim: u32,
        /// Whether per-head RMSNorm is applied to Q and K projections.
        qk_norm: bool,
        /// Whether Q/K/V projections carry additive biases.
        attn_bias: bool,
        /// Whether `o_proj` also carries an additive bias (`false` for QKV-only bias like Qwen2/2.5).
        has_o_bias: bool,
        /// Optional attention output gate activation.
        output_gate: AttnGateType,
        /// Whether `q_proj` stores per-head interleaved `[Q, gate]` (`Qwen3.8` full-attn layers).
        interleaved_q_gate: bool,
        /// Full or sliding-window attention span.
        window: AttnWindow,
        /// Whether learned softmax attention sinks are present (`gpt-oss`).
        sinks: bool,
        /// Whether a Query-Sparse Attention (`QSA`) indexer is present.
        qsa_indexer: bool,
        /// Optional earlier layer index whose KV cache is reused (`HySparse2` / YOCO cross-decoder).
        kv_source_layer: Option<u32>,
    },
    /// Gated DeltaNet (`linear_attn`) recurrent/WY token mixer.
    Gdn {
        /// Number of key heads.
        n_k_heads: u32,
        /// Number of value heads.
        n_v_heads: u32,
        /// Per-head dimension.
        head_dim: u32,
        /// Causal depthwise `conv1d` kernel width.
        conv_k: u32,
        /// Output gating activation.
        gate_type: AttnGateType,
    },
    /// Multi-Head Latent Attention (`MLA`).
    Mla {
        /// Number of attention heads.
        n_heads: u32,
        /// Query LoRA compression rank (`q_lora_rank`).
        q_lora_rank: u32,
        /// Key/value latent compression rank (`kv_lora_rank`).
        kv_lora_rank: u32,
        /// Non-RoPE Q/K head dimension.
        qk_nope_head_dim: u32,
        /// RoPE Q/K head dimension.
        qk_rope_head_dim: u32,
        /// Value head dimension.
        v_head_dim: u32,
    },
    /// Gated DeltaProduct (`GDP`) Householder linear attention (`NemoChonk`).
    Gdp {
        /// Number of GDP heads.
        n_heads: u32,
        /// Per-head query/key dimension.
        qk_head_dim: u32,
        /// Per-head value dimension.
        v_head_dim: u32,
        /// Causal depthwise `conv1d` kernel width.
        conv_k: u32,
    },
    /// Mamba-2 selective state-space (SSD) token mixer (`nemotron_h`).
    Mamba2 {
        /// Number of SSM heads (`64`).
        n_heads: u32,
        /// Per-head inner dimension (`64`).
        head_dim: u32,
        /// Recurrent SSM state width (`128`).
        ssm_state_size: u32,
        /// Number of B/C sharing groups (`8`).
        n_groups: u32,
        /// Causal depthwise `conv1d` kernel width (`4`).
        conv_k: u32,
        /// Whether depthwise `conv1d` carries additive bias.
        use_conv_bias: bool,
    },
}

/// Per-layer channel-mixing operator specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ChannelMixerSpec {
    /// No trailing channel mixer (mixer-only decoder block).
    None,
    /// Dense SwiGLU feed-forward network.
    DenseMlp {
        /// MLP intermediate width.
        intermediate_size: u32,
        /// Whether linear projections carry additive biases.
        bias: bool,
    },
    /// Sparse Mixture-of-Experts with optional shared expert(s).
    SparseMoe {
        /// Total number of routed experts.
        num_experts: u32,
        /// Number of active experts selected per token.
        top_k: u32,
        /// Per-expert MLP intermediate width.
        moe_intermediate_size: u32,
        /// Gate/up projection quantization format.
        gu_dtype: TensorDType,
        /// Down projection quantization format.
        dn_dtype: TensorDType,
        /// Whether top-k routing weights are renormalized to sum to 1.
        norm_topk_prob: bool,
        /// MoE routing scale factor (`> 0.0`).
        route_scale: f32,
        /// Whether the MoE router uses sigmoid `noaux_tc` scoring instead of softmax.
        router_use_sigmoid: bool,
        /// `noaux_tc` expert group count (`>= 1`).
        n_group: u32,
        /// `noaux_tc` retained group count (`1..=n_group`).
        topk_group: u32,
        /// `noaux_tc` post-normalization routed weight scaling factor (`> 0.0`).
        routed_scaling_factor: f32,
        /// Always-active shared expert intermediate width (`0` when absent).
        shared_inter: u32,
        /// Optional SwiGLU gate softcap (`0.0` = uncapped).
        swiglu_gate_cap: f32,
        /// Optional SwiGLU up softcap (`0.0` = uncapped).
        swiglu_up_cap: f32,
        /// Optional earlier layer index whose routed expert bank is shared (`MiMiMo` expert-tied loop).
        tied_expert_layer: Option<u32>,
    },
}

/// Model-wide quantization defaults and checkpoint pre-quantization metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelQuantSpec {
    /// Whether weights are pre-quantized in the checkpoint.
    pub prequant: bool,
    /// Optional FP8 block quantization size (e.g. `Some(128)`).
    pub fp8_block_size: Option<u32>,
    /// Storage/runtime dtype of the LM head projection.
    pub lm_head: TensorDType,
    /// Default quantization format for dense linear projections.
    pub default_linear: WeightQuant,
}

impl Default for ModelQuantSpec {
    fn default() -> Self {
        Self {
            prequant: true,
            fp8_block_size: None,
            lm_head: TensorDType::Q8_0,
            default_linear: WeightQuant::W4A16G128,
        }
    }
}

/// Discovered Safetensors key prefixes and top-level weight tensor names.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorNamingSpec {
    /// Layer key prefix ending with a dot (e.g. `"model.layers."`).
    pub layer_prefix: String,
    /// Token embedding weight tensor name.
    pub embed_key: String,
    /// Optional LM head weight tensor name (`None` when tied to `embed_key`).
    pub lm_head_key: Option<String>,
    /// Final RMSNorm weight tensor name.
    pub final_norm_key: String,
}

impl Default for TensorNamingSpec {
    fn default() -> Self {
        Self {
            layer_prefix: "model.layers.".to_owned(),
            embed_key: "model.embed_tokens.weight".to_owned(),
            lm_head_key: Some("lm_head.weight".to_owned()),
            final_norm_key: "model.norm.weight".to_owned(),
        }
    }
}

impl ModelPlan {
    /// Lowers a validated [`ModelConfig`] into its canonical declarative [`ModelPlan`].
    pub fn from_config(cfg: &ModelConfig) -> Result<Self, CoreError> {
        cfg.validate()?;
        let active_vocab_size = if cfg.active_lm_head_vocab == 0 {
            cfg.vocab_size
        } else {
            cfg.active_lm_head_vocab
        };
        let norm_add_one = cfg.has_gdn();
        let (m, r) = (&cfg.mixer, &cfg.residual);
        let residual = if cfg.has_nemochonk_blocks() {
            ResidualSpec::WideResidual {
                streams: cfg.nemochonk.num_residual_streams,
            }
        } else if r.hc_count > 0 {
            ResidualSpec::DynamicHc {
                streams: r.hc_count,
                lowrank: r.hc_lowrank.max(1),
                has_final_mixer: true,
            }
        } else if r.attnres_block_size > 0 {
            ResidualSpec::AttnRes {
                block_size: r.attnres_block_size,
            }
        } else {
            ResidualSpec::Standard
        };
        let schedule = if cfg.is_looped_schedule() {
            ScheduleSpec::Looped {
                start: r.loop_start_layer,
                end: r.loop_end_layer,
                repeats: r.loop_count,
            }
        } else {
            ScheduleSpec::Linear
        };
        let moe_dt = if cfg.has_nemochonk_blocks() || m.attn_sinks || cfg.moe.swiglu_limit > 0.0 {
            TensorDType::Mxfp4G32
        } else if cfg.has_mamba2() {
            TensorDType::W4A16G32Asym
        } else {
            TensorDType::W4A16G128
        };
        let layers = (0..cfg.num_hidden_layers)
            .map(|l| layer_plan_from_config(cfg, l, moe_dt))
            .collect();
        let plan = Self {
            dims: CoreDims {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                active_vocab_size,
                max_position_embeddings: cfg.max_position_embeddings,
                rms_norm_eps: cfg.rms_norm_eps,
                tie_word_embeddings: cfg.tie_word_embeddings,
                norm_add_one,
            },
            rope: RopeSpec {
                theta: cfg.rope_theta,
                partial_rotary_dim: m.partial_rotary_dim,
                interleave: m.rope_interleave,
                yarn: m.rope_yarn,
                llama3: m.rope_llama3,
                freqs: m.rope_freqs,
                mrope: false,
                mrope_section: m.mrope_section,
                mrope_interleaved: m.mrope_interleaved,
            },
            residual,
            schedule,
            layers,
            ple_layers: if r.ple_dim > 0 {
                vec![r.ple_layer]
            } else {
                Vec::new()
            },
            sconv_taps: m.sconv_taps,
            mtp: cfg.mtp,
            logit_softcap: (r.final_logit_softcap > 0.0).then_some(r.final_logit_softcap),
            quant: ModelQuantSpec::default(),
            tensor_map: TensorNamingSpec::default(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Returns `true` when this plan describes a feature-fusion draft-only model (e.g. EAGLE-3)
    /// that cannot be loaded as a standalone target runner.
    #[must_use]
    pub const fn is_draft_only(&self) -> bool {
        self.mtp.qkv_input_dim > 0 && self.mtp.num_aux_layers > 0
    }

    /// Returns `true` if any layer or model feature maintains recurrent / non-append-only state
    /// (`Gdn`, `Gdp`, `Mamba2`, `SConv`, or `Ple`) that cannot be rewound purely by truncating paged KV.
    #[must_use]
    pub fn has_recurrent_state(&self) -> bool {
        self.sconv_taps > 0
            || !self.ple_layers.is_empty()
            || self.layers.iter().any(|l| {
                matches!(
                    l.token_mixer,
                    TokenMixerSpec::Gdn { .. }
                        | TokenMixerSpec::Gdp { .. }
                        | TokenMixerSpec::Mamba2 { .. }
                )
            })
    }

    /// Returns `true` if any layer uses Multi-Head Latent Attention (`MLA`).
    #[must_use]
    pub fn has_mla(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.token_mixer, TokenMixerSpec::Mla { .. }))
    }

    /// Returns `true` if any MoE layer stores routed experts in `Mxfp4G32`.
    #[must_use]
    pub fn has_mxfp4_moe(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l.channel_mixer,
                ChannelMixerSpec::SparseMoe {
                    gu_dtype: TensorDType::Mxfp4G32,
                    ..
                } | ChannelMixerSpec::SparseMoe {
                    dn_dtype: TensorDType::Mxfp4G32,
                    ..
                }
            )
        })
    }

    /// Canonical target runner route classification derived purely from structural plan features.
    #[must_use]
    pub fn route(&self) -> EngineRoute {
        EngineRoute::from_plan(self).unwrap_or(EngineRoute::Compiled)
    }

    /// Derives architecture-intrinsic capabilities purely from [`ModelPlan`] structure.
    #[must_use]
    pub fn structural_capabilities(&self) -> StructuralCapabilities {
        let is_wide_res = matches!(self.residual, ResidualSpec::WideResidual { .. });
        let has_kv_cache = self.layers.iter().any(|l| {
            matches!(
                l.token_mixer,
                TokenMixerSpec::Gqa { .. } | TokenMixerSpec::Mla { .. }
            )
        });
        let supports_kv_quant = !is_wide_res
            && self.layers.iter().any(|l| {
                matches!(
                    l.token_mixer,
                    TokenMixerSpec::Gqa {
                        head_dim: 128 | 256,
                        ..
                    }
                )
            });
        let supports_moe = self
            .layers
            .iter()
            .any(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }));
        let has_recurrent = self.has_recurrent_state();
        let draft_support = if self.is_draft_only() {
            DraftSupport::None
        } else if matches!(self.schedule, ScheduleSpec::Looped { .. }) {
            DraftSupport::Unsupported
        } else if self.mtp.depth > 0 {
            DraftSupport::EmbeddedMtp
        } else if matches!(self.residual, ResidualSpec::DynamicHc { .. }) {
            DraftSupport::EmbeddedMtpOnly
        } else if is_wide_res {
            DraftSupport::EmbeddedMtp
        } else if !has_recurrent && !supports_moe && supports_kv_quant {
            DraftSupport::Eagle3OrDFlash2
        } else if supports_kv_quant {
            DraftSupport::DFlash2
        } else {
            DraftSupport::None
        };
        StructuralCapabilities {
            supports_ple_quant: !self.ple_layers.is_empty(),
            supports_kv_quant,
            supports_moe,
            supports_zero_host_kv: !is_wide_res && has_kv_cache,
            supports_inplace_rewind: !has_recurrent,
            draft_support,
        }
    }

    /// Computes effective runtime capabilities as `self.structural_capabilities() ∩ BackendCapabilities::for_route(route)`
    /// with plan-specific refinements (e.g. `WideResidual` single-slot / 128-chunk limits on `Compiled`).
    #[must_use]
    pub fn effective_capabilities(&self, route: EngineRoute) -> EffectiveCapabilities {
        let mut eff = self
            .structural_capabilities()
            .intersect(BackendCapabilities::for_route(route));
        if matches!(self.residual, ResidualSpec::DynamicHc { .. }) {
            eff.supports_kv_quant = false;
            eff.supports_vram_headroom = false;
            eff.max_batch_size = 8;
            eff.default_prefill_chunk_m = 512;
        } else if matches!(self.residual, ResidualSpec::WideResidual { .. }) {
            eff.supports_moe_pruning = false;
            eff.max_batch_size = 1;
            eff.default_prefill_chunk_m = 128;
            eff.prefer_all_physical_cores_single_ccd = eff.supports_vram_headroom;
        }
        eff
    }

    /// Validates all global, schedule, residual, per-layer, and PLE invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.validate_global()?;
        for (idx, layer) in self.layers.iter().enumerate() {
            ensure_plan(
                layer.layer_idx as usize == idx,
                "layer_idx must match contiguous 0..num_layers ordering",
            )?;
            self.validate_token_mixer(idx, &layer.token_mixer)?;
            self.validate_channel_mixer(idx, &layer.channel_mixer)?;
        }
        let mut seen_ple = BTreeSet::new();
        for &l in &self.ple_layers {
            ensure_plan(
                (l as usize) < self.layers.len() && seen_ple.insert(l),
                "PLE layer index out of range or duplicate",
            )?;
        }
        Ok(())
    }

    fn validate_global(&self) -> Result<(), CoreError> {
        let (d, r) = (&self.dims, &self.rope);
        ensure_plan(
            !self.layers.is_empty(),
            "ModelPlan must have at least one layer",
        )?;
        ensure_plan(
            d.hidden_size > 0 && d.hidden_size.is_multiple_of(64),
            "hidden_size must be positive and a multiple of 64",
        )?;
        ensure_plan(
            d.vocab_size > 0 && d.active_vocab_size > 0 && d.active_vocab_size <= d.vocab_size,
            "active_vocab_size must be in 1..=vocab_size",
        )?;
        ensure_plan(
            d.max_position_embeddings > 0 && d.rms_norm_eps.is_finite() && d.rms_norm_eps >= 0.0,
            "invalid max_position_embeddings or rms_norm_eps",
        )?;
        ensure_plan(
            r.theta.is_finite() && r.theta >= 0.0 && r.partial_rotary_dim.is_multiple_of(2),
            "invalid rope theta or partial_rotary_dim",
        )?;
        if let Some(cap) = self.logit_softcap {
            ensure_plan(
                cap.is_finite() && cap > 0.0,
                "logit_softcap must be finite and positive",
            )?;
        }
        match self.residual {
            ResidualSpec::Standard => {}
            ResidualSpec::DynamicHc {
                streams, lowrank, ..
            } => ensure_plan(
                streams > 0 && lowrank > 0,
                "DynamicHc requires positive streams and lowrank",
            )?,
            ResidualSpec::AttnRes { block_size } => {
                ensure_plan(block_size > 0, "AttnRes requires positive block_size")?;
            }
            ResidualSpec::WideResidual { streams } => {
                ensure_plan(streams > 0, "WideResidual requires positive streams")?;
            }
        }
        if let ScheduleSpec::Looped {
            start,
            end,
            repeats,
        } = self.schedule
        {
            ensure_plan(
                start < end && (end as usize) <= self.layers.len() && repeats > 0,
                "Looped schedule requires start < end <= num_layers and repeats > 0",
            )?;
        }
        Ok(())
    }

    fn validate_gqa_mixer(
        &self,
        idx: usize,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        window: AttnWindow,
        kv_source_layer: Option<u32>,
    ) -> Result<(), CoreError> {
        ensure_plan(
            n_heads > 0
                && n_kv_heads > 0
                && head_dim > 0
                && n_heads.is_multiple_of(n_kv_heads)
                && n_heads.checked_mul(head_dim).is_some()
                && self.rope.partial_rotary_dim <= head_dim,
            "invalid GQA dimensions",
        )?;
        if let Some(ref rf) = self.rope.freqs {
            let eff_rot = if self.rope.partial_rotary_dim > 0 {
                self.rope.partial_rotary_dim
            } else {
                head_dim
            } as usize;
            ensure_plan(rf.is_valid_for_rot_dim(eff_rot), "invalid rope_freqs")?;
        }
        if let AttnWindow::Sliding(w) = window {
            ensure_plan(w > 0, "Sliding attention window must be positive")?;
        }
        if let Some(src) = kv_source_layer {
            let ok = (src as usize) < idx
                && matches!(
                    self.layers[src as usize].token_mixer,
                    TokenMixerSpec::Gqa {
                        n_kv_heads: s_kv,
                        head_dim: s_hd,
                        ..
                    } if s_kv == n_kv_heads && s_hd == head_dim
                );
            ensure_plan(
                ok,
                "kv_source_layer must reference an earlier GQA layer with matching KV dims",
            )?;
        }
        Ok(())
    }

    fn validate_token_mixer(&self, idx: usize, mixer: &TokenMixerSpec) -> Result<(), CoreError> {
        match mixer {
            TokenMixerSpec::None => {}
            TokenMixerSpec::Gqa {
                n_heads,
                n_kv_heads,
                head_dim,
                window,
                kv_source_layer,
                ..
            } => self.validate_gqa_mixer(
                idx,
                *n_heads,
                *n_kv_heads,
                *head_dim,
                *window,
                *kv_source_layer,
            )?,
            TokenMixerSpec::Gdn {
                n_k_heads,
                n_v_heads,
                head_dim,
                conv_k,
                ..
            } => ensure_plan(
                *n_k_heads > 0
                    && *n_v_heads > 0
                    && *head_dim > 0
                    && *conv_k > 0
                    && n_v_heads.is_multiple_of(*n_k_heads),
                "invalid GDN dimensions",
            )?,
            TokenMixerSpec::Mla {
                n_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
            } => ensure_plan(
                *n_heads > 0
                    && *q_lora_rank > 0
                    && *kv_lora_rank > 0
                    && *qk_nope_head_dim > 0
                    && *qk_rope_head_dim > 0
                    && qk_rope_head_dim.is_multiple_of(2)
                    && *v_head_dim > 0,
                "invalid MLA dimensions",
            )?,
            TokenMixerSpec::Gdp {
                n_heads,
                qk_head_dim,
                v_head_dim,
                conv_k,
            } => ensure_plan(
                *n_heads > 0 && *qk_head_dim > 0 && *v_head_dim > 0 && *conv_k > 0,
                "invalid GDP dimensions",
            )?,
            TokenMixerSpec::Mamba2 {
                n_heads,
                head_dim,
                ssm_state_size,
                n_groups,
                conv_k,
                ..
            } => ensure_plan(
                *n_heads > 0
                    && *head_dim > 0
                    && head_dim.is_multiple_of(16)
                    && *ssm_state_size == 128
                    && *n_groups > 0
                    && n_heads.is_multiple_of(*n_groups)
                    && *conv_k == 4,
                "invalid Mamba2 dimensions",
            )?,
        }
        Ok(())
    }

    fn validate_channel_mixer(
        &self,
        idx: usize,
        mixer: &ChannelMixerSpec,
    ) -> Result<(), CoreError> {
        match mixer {
            ChannelMixerSpec::None => Ok(()),
            ChannelMixerSpec::DenseMlp {
                intermediate_size, ..
            } => ensure_plan(
                *intermediate_size > 0,
                "DenseMlp intermediate_size must be positive",
            ),
            ChannelMixerSpec::SparseMoe {
                num_experts,
                top_k,
                moe_intermediate_size,
                gu_dtype,
                dn_dtype,
                route_scale,
                n_group,
                topk_group,
                routed_scaling_factor,
                swiglu_gate_cap,
                swiglu_up_cap,
                tied_expert_layer,
                ..
            } => {
                ensure_plan(
                    *num_experts > 0
                        && *top_k > 0
                        && *top_k <= *num_experts
                        && *moe_intermediate_size > 0
                        && route_scale.is_finite()
                        && *route_scale > 0.0
                        && *n_group > 0
                        && *topk_group > 0
                        && *topk_group <= *n_group
                        && routed_scaling_factor.is_finite()
                        && *routed_scaling_factor > 0.0
                        && swiglu_gate_cap.is_finite()
                        && *swiglu_gate_cap >= 0.0
                        && swiglu_up_cap.is_finite()
                        && *swiglu_up_cap >= 0.0,
                    "invalid SparseMoe dimensions",
                )?;
                if let Some(src) = *tied_expert_layer {
                    let ok = (src as usize) < idx
                        && matches!(
                            self.layers[src as usize].channel_mixer,
                            ChannelMixerSpec::SparseMoe {
                                num_experts: s_ne,
                                moe_intermediate_size: s_mi,
                                gu_dtype: s_gu,
                                dn_dtype: s_dn,
                                ..
                            } if s_ne == *num_experts
                                && s_mi == *moe_intermediate_size
                                && s_gu == *gu_dtype
                                && s_dn == *dn_dtype
                        );
                    ensure_plan(
                        ok,
                        "tied_expert_layer must reference an earlier SparseMoe layer with matching expert shape/quant",
                    )?;
                }
                Ok(())
            }
        }
    }
}

fn sparse_moe_from_config(cfg: &ModelConfig, moe_dt: TensorDType) -> ChannelMixerSpec {
    let moe = &cfg.moe;
    let n_group = moe.n_group.max(1);
    ChannelMixerSpec::SparseMoe {
        num_experts: moe.num_experts,
        top_k: moe.num_experts_per_tok,
        moe_intermediate_size: moe.moe_intermediate_size,
        gu_dtype: moe_dt,
        dn_dtype: moe_dt,
        norm_topk_prob: moe.norm_topk_prob,
        route_scale: moe.route_scale,
        router_use_sigmoid: moe.router_use_sigmoid,
        n_group,
        topk_group: moe.topk_group.clamp(1, n_group),
        routed_scaling_factor: moe.routed_scaling_factor,
        shared_inter: if moe.num_shared_experts > 0 {
            moe.shared_inter
        } else {
            0
        },
        swiglu_gate_cap: moe.swiglu_gate_cap,
        swiglu_up_cap: moe.swiglu_up_cap,
        tied_expert_layer: None,
    }
}

fn nemochonk_layer_plan(cfg: &ModelConfig, l: u32, moe_dt: TensorDType) -> LayerPlan {
    let nc = &cfg.nemochonk;
    let blk = nc.blocks[l as usize];
    let token_mixer = match blk.mixer {
        NemoChonkMixerKind::Gdp => TokenMixerSpec::Gdp {
            n_heads: nc.gdp_num_heads,
            qk_head_dim: nc.gdp_qk_head_dim,
            v_head_dim: nc.gdp_v_head_dim,
            conv_k: nc.gdp_conv_k,
        },
        NemoChonkMixerKind::Dsa => TokenMixerSpec::Gqa {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: 1,
            head_dim: 256,
            qk_norm: false,
            attn_bias: false,
            has_o_bias: false,
            output_gate: AttnGateType::None,
            interleaved_q_gate: false,
            window: AttnWindow::Full,
            sinks: false,
            qsa_indexer: true,
            kv_source_layer: None,
        },
    };
    let channel_mixer = match blk.ffn {
        NemoChonkFfnKind::None => ChannelMixerSpec::None,
        NemoChonkFfnKind::Dense => ChannelMixerSpec::DenseMlp {
            intermediate_size: cfg.intermediate_size,
            bias: false,
        },
        NemoChonkFfnKind::Moe => sparse_moe_from_config(cfg, moe_dt),
    };
    LayerPlan {
        layer_idx: l,
        token_mixer,
        channel_mixer,
    }
}

fn nemotron_h_layer_plan(cfg: &ModelConfig, l: u32, moe_dt: TensorDType) -> LayerPlan {
    let mb = &cfg.mixer.mamba2;
    let (token_mixer, channel_mixer) = match mb.pattern[l as usize] {
        NemotronHLayerKind::Mamba => (
            TokenMixerSpec::Mamba2 {
                n_heads: mb.num_heads,
                head_dim: mb.head_dim,
                ssm_state_size: mb.ssm_state_size,
                n_groups: mb.n_groups,
                conv_k: mb.conv_k,
                use_conv_bias: mb.use_conv_bias,
            },
            ChannelMixerSpec::None,
        ),
        NemotronHLayerKind::Attention => (
            TokenMixerSpec::Gqa {
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                qk_norm: false,
                attn_bias: false,
                has_o_bias: false,
                output_gate: AttnGateType::None,
                interleaved_q_gate: false,
                window: AttnWindow::Full,
                sinks: false,
                qsa_indexer: false,
                kv_source_layer: None,
            },
            ChannelMixerSpec::None,
        ),
        NemotronHLayerKind::Moe => (TokenMixerSpec::None, sparse_moe_from_config(cfg, moe_dt)),
        NemotronHLayerKind::Mlp => (
            TokenMixerSpec::None,
            ChannelMixerSpec::DenseMlp {
                intermediate_size: cfg.intermediate_size,
                bias: false,
            },
        ),
    };
    LayerPlan {
        layer_idx: l,
        token_mixer,
        channel_mixer,
    }
}

fn layer_plan_from_config(cfg: &ModelConfig, l: u32, moe_dt: TensorDType) -> LayerPlan {
    if cfg.has_nemochonk_blocks() {
        return nemochonk_layer_plan(cfg, l, moe_dt);
    }
    if cfg.has_mamba2() {
        return nemotron_h_layer_plan(cfg, l, moe_dt);
    }
    let m = &cfg.mixer;
    let token_mixer = if cfg.has_mla() {
        TokenMixerSpec::Mla {
            n_heads: cfg.num_attention_heads,
            q_lora_rank: m.q_lora_rank,
            kv_lora_rank: m.kv_lora_rank,
            qk_nope_head_dim: m.qk_nope_head_dim,
            qk_rope_head_dim: m.qk_rope_head_dim,
            v_head_dim: m.v_head_dim,
        }
    } else if cfg.is_gdn_layer(l) {
        TokenMixerSpec::Gdn {
            n_k_heads: m.gdn_num_k_heads,
            n_v_heads: m.gdn_num_v_heads,
            head_dim: m.gdn_head_dim,
            conv_k: m.gdn_conv_k,
            gate_type: cfg.effective_gdn_gate_type(),
        }
    } else {
        TokenMixerSpec::Gqa {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            qk_norm: m.has_qk_norm,
            attn_bias: m.attn_bias.has_qkv(),
            has_o_bias: m.attn_bias.has_o(),
            output_gate: m.attn_gate_type,
            interleaved_q_gate: m.attn_gate_type != AttnGateType::None
                && matches!(cfg.head_dim, 128 | 256),
            window: if cfg.is_swa_layer(l) {
                AttnWindow::Sliding(m.swa_window_size)
            } else {
                AttnWindow::Full
            },
            sinks: m.attn_sinks || cfg.moe.swiglu_limit > 0.0,
            qsa_indexer: m.qsa_indexer_heads > 0,
            kv_source_layer: None,
        }
    };
    let channel_mixer = if cfg.has_moe() && !cfg.is_dense_mlp_layer(l) {
        sparse_moe_from_config(cfg, moe_dt)
    } else {
        ChannelMixerSpec::DenseMlp {
            intermediate_size: cfg.intermediate_size,
            bias: false,
        }
    };
    LayerPlan {
        layer_idx: l,
        token_mixer,
        channel_mixer,
    }
}

#[inline]
fn ensure_plan(cond: bool, msg: &'static str) -> Result<(), CoreError> {
    cond.then_some(()).ok_or(CoreError::InvalidConfig(msg))
}
