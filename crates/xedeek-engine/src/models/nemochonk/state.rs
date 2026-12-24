//! Device weights, hybrid hot/cold MXFP4 expert state, and workspace for [`super::NemoChonkTarget`].

use std::path::PathBuf;

use xedeek_core::ModelConfig;
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_l0::{DeviceArena, Event, EventPool, KernelCatalog, L0Runtime, PinnedHostBuffer};

use crate::causal_target::{AdaptiveKMode, DevSlice};
use crate::flash_next::prep::budget::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::flash_next::verify::mtp_k::MtpAdaptiveKController;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::policy::{ExpertResidencyTracker, SwapDecision};

/// Maximum tokens per prefill chunk (`M <= 128` keeps FP32 3-stream + GDP workspace compact).
pub(crate) const NEMOCHONK_PREFILL_CHUNK_M: usize = 128;
/// Maximum active routed experts per token supported in scratch buffers.
pub(crate) const NEMOCHONK_MAX_TOPK: usize = 16;
/// Maximum KV split factor for DSA MQA-1 decode.
pub(crate) const NEMOCHONK_DSA_MAX_SPLITS: usize = 32;
/// Maximum embedded Depth-3 MoE MTP draft burst (`k in 1..=3`, `M = k + 1 <= 4`).
pub(crate) const NEMOCHONK_MTP_MAX_K: usize = 3;

/// Loader and runtime options for [`super::NemoChonkRunner`].
#[derive(Debug, Clone)]
pub struct NemoChonkLoadOptions {
    /// Directory or `.zebin_pack` file containing compiled ESIMD kernels.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=128`).
    pub prefill_chunk_m: usize,
    /// Hot `MXFP4_G32` experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM cap).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold `MXFP4_G32` expert evaluation (`0` = auto-detect).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe device budget).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// Whether to load the embedded Depth-3 MoE MTP layer (`mtp_layers.0`) if present.
    pub load_mtp: bool,
    /// Maximum embedded MTP draft length (`1..=3`; default `3`).
    pub mtp_draft_k: usize,
    /// Dynamic draft-length policy for embedded MTP (`Calibrated` by default, `Off` for fixed `mtp_draft_k`).
    pub mtp_adaptive_k: AdaptiveKMode,
    /// Optional cache directory for persisting `hot_order_<fingerprint>.bin` (`XDHOT02`).
    pub kv_cache_dir: Option<PathBuf>,
}

impl Default for NemoChonkLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: NEMOCHONK_PREFILL_CHUNK_M,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            enable_eplb: true,
            load_mtp: true,
            mtp_draft_k: NEMOCHONK_MTP_MAX_K,
            mtp_adaptive_k: AdaptiveKMode::Calibrated,
            kv_cache_dir: None,
        }
    }
}

/// Precomputed static Wide Residual 3-stream connection weights (each `[3]` FP32 on device).
#[derive(Debug, Clone, Copy)]
pub(crate) struct WideResConn {
    pub(crate) read_w: DevSlice,
    pub(crate) write_w: DevSlice,
    pub(crate) ret_w: DevSlice,
}

/// Device-resident weights and recurrent state slices for one GDP (`M`) mixer block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GdpWeights {
    pub(crate) wqkv: LinearWeight,
    pub(crate) w_dbg: LinearWeight,
    pub(crate) qkv_conv_w: DevSlice,
    pub(crate) a_log: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) o_norm: DevSlice,
    pub(crate) wo: LinearWeight,
    pub(crate) conv_state: DevSlice,
    pub(crate) rec_state: DevSlice,
}

/// Device-resident weights and planar FP16 KV + indexer-K cache slices for one DSA (`*`) block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DsaWeights {
    pub(crate) wqkv: LinearWeight,
    pub(crate) wo: LinearWeight,
    pub(crate) idx_q_norm_w: DevSlice,
    pub(crate) idx_q_norm_b: DevSlice,
    pub(crate) idx_k_norm_w: DevSlice,
    pub(crate) idx_k_norm_b: DevSlice,
    pub(crate) idx_wq_b: LinearWeight,
    pub(crate) idx_wk: LinearWeight,
    pub(crate) idx_weights_proj: LinearWeight,
    pub(crate) k_cache: DevSlice,
    pub(crate) v_cache: DevSlice,
    pub(crate) ik_cache: DevSlice,
}

/// Device-resident weights for one dense FFN (`-`) block (`w1 -> clamped_relu2 -> w2`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseFfnWeights {
    pub(crate) w1: LinearWeight,
    pub(crate) w2: LinearWeight,
}

/// Device-resident weights and hot `MXFP4_G32` pool slices for one Latent Shortcut MoE (`E`) block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeWeights {
    /// Trunk MoE layer index (`Some(0..num_moe_layers)`), or `None` for the embedded MTP layer.
    pub(crate) moe_layer_idx: Option<usize>,
    pub(crate) shortcut_read_w: DevSlice,
    pub(crate) shortcut_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) down_proj: LinearWeight,
    pub(crate) expert_norm: DevSlice,
    pub(crate) up_proj: LinearWeight,
    pub(crate) shared_w1: LinearWeight,
    pub(crate) shared_w2: LinearWeight,
    pub(crate) hot_w1_qw: DevSlice,
    pub(crate) hot_w1_sc: DevSlice,
    pub(crate) hot_w2_qw: DevSlice,
    pub(crate) hot_w2_sc: DevSlice,
}

/// Orthogonal token-mixer device weights for one [`NemoChonkBlockWeights`] block.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "stored inline in a 40-element Vec at load time to avoid per-layer heap indirection while keeping Copy"
)]
pub(crate) enum NemoChonkMixerWeights {
    Gdp(GdpWeights),
    Dsa(DsaWeights),
}

/// Orthogonal FFN device weights for one [`NemoChonkBlockWeights`] block.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "stored inline in a 40-element Vec at load time to avoid per-layer heap indirection while keeping Copy"
)]
pub(crate) enum NemoChonkFfnWeights {
    None,
    Dense {
        conn: WideResConn,
        norm: DevSlice,
        weights: DenseFfnWeights,
    },
    Moe {
        conn: WideResConn,
        norm: DevSlice,
        weights: MoeWeights,
    },
}

/// Device-resident weights for one fused decoder block (`0..40`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct NemoChonkBlockWeights {
    pub(crate) attn_conn: WideResConn,
    pub(crate) attn_norm: DevSlice,
    pub(crate) mixer: NemoChonkMixerWeights,
    pub(crate) ffn: NemoChonkFfnWeights,
}

impl NemoChonkBlockWeights {
    #[inline]
    pub(crate) const fn gdp(&self) -> Option<&GdpWeights> {
        match &self.mixer {
            NemoChonkMixerWeights::Gdp(g) => Some(g),
            NemoChonkMixerWeights::Dsa(_) => None,
        }
    }

    #[inline]
    pub(crate) const fn is_gdp(&self) -> bool {
        matches!(self.mixer, NemoChonkMixerWeights::Gdp(_))
    }

    #[inline]
    pub(crate) const fn moe(&self) -> Option<&MoeWeights> {
        match &self.ffn {
            NemoChonkFfnWeights::Moe { weights, .. } => Some(weights),
            NemoChonkFfnWeights::None | NemoChonkFfnWeights::Dense { .. } => None,
        }
    }

    #[inline]
    pub(crate) const fn moe_with_conn(&self) -> Option<(WideResConn, &MoeWeights)> {
        match &self.ffn {
            NemoChonkFfnWeights::Moe { conn, weights, .. } => Some((*conn, weights)),
            NemoChonkFfnWeights::None | NemoChonkFfnWeights::Dense { .. } => None,
        }
    }
}

/// Host-resident native `MXFP4_G32` expert weights for one MoE layer (zero dequantization).
pub(crate) struct ColdMxfp4Layer {
    pub(crate) w1_qw: Vec<u32>,
    pub(crate) w1_sc: Vec<u8>,
    pub(crate) w2_qw: Vec<u32>,
    pub(crate) w2_sc: Vec<u8>,
}

/// Embedded Depth-3 MoE MTP layer (`mtp_layers.0`) weights (dense in VRAM, experts in host RAM).
pub(crate) struct MtpLayerDevice {
    pub(crate) norm_e: DevSlice,
    pub(crate) norm_h: DevSlice,
    pub(crate) linear_e: LinearWeight,
    pub(crate) linear_h: LinearWeight,
    pub(crate) out_norm: DevSlice,
    pub(crate) attn_norm: DevSlice,
    pub(crate) dsa: DsaWeights,
    pub(crate) ffn_norm: DevSlice,
    pub(crate) moe: MoeWeights,
    pub(crate) cold: ColdMxfp4Layer,
}

/// Diagnostic probe snapshot captured from selected blocks during golden parity verification.
#[derive(Debug, Clone)]
pub struct NemoChonkBlockProbe {
    /// Block index (`0..40`).
    pub block_idx: usize,
    /// Last-token top-K routed expert IDs (if MoE block).
    pub moe_top_ids: Vec<i32>,
    /// Last-token top-K routed expert weights (if MoE block).
    pub moe_top_wts: Vec<f32>,
    /// Last-token final hidden state slice after this block (not populated unless requested).
    pub streams_l2: [f32; 3],
}

/// Output of [`NemoChonkTarget::forward_with_probes`].
#[derive(Debug, Clone)]
pub struct NemoChonkProbeOutput {
    /// Greedy argmax next token ID.
    pub next_token: i32,
    /// Optional FP32 logits for the last token.
    pub logits: Option<Vec<f32>>,
    /// All-token final post-norm hidden states (`[m, dim]` FP16 bytes).
    pub hidden_f16: Vec<u8>,
    /// Per-block diagnostic probes.
    pub probes: Vec<NemoChonkBlockProbe>,
}

/// Output of [`NemoChonkTarget::forward_mtp_step`].
#[derive(Debug, Clone)]
pub struct NemoChonkMtpOutput {
    /// Greedy argmax predicted next token ID.
    pub pred_token: i32,
    /// Post-MTP hidden states (`[m, dim]` FP16 bytes).
    pub hidden_f16: Vec<u8>,
    /// Optional FP32 logits for the last token.
    pub logits: Option<Vec<f32>>,
}

/// Reusable GPU scratch and pinned host staging buffers for [`NemoChonkTarget`].
pub(crate) struct NemoChonkWorkspace {
    pub(crate) d_embed: DevSlice,
    pub(crate) d_streams: DevSlice,
    pub(crate) d_attn_in: DevSlice,
    pub(crate) d_shortcut_in: DevSlice,
    pub(crate) d_ffn_in: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_qkv_conv: DevSlice,
    pub(crate) d_dbg: DevSlice,
    pub(crate) d_mixer_mid: DevSlice,
    pub(crate) d_mixer_out: DevSlice,
    pub(crate) d_idx_q_norm: DevSlice,
    pub(crate) d_idx_q: DevSlice,
    pub(crate) d_idx_k_raw: DevSlice,
    pub(crate) d_idx_w: DevSlice,
    pub(crate) d_idx_scores: DevSlice,
    pub(crate) d_idx_topk: DevSlice,
    pub(crate) d_dsa_part_o: DevSlice,
    pub(crate) d_dsa_part_ml: DevSlice,
    pub(crate) d_dense_mid: DevSlice,
    pub(crate) d_shared_mid: DevSlice,
    pub(crate) d_shared_out: DevSlice,
    pub(crate) d_latent_in: DevSlice,
    pub(crate) d_latent_out: DevSlice,
    pub(crate) d_latent_norm: DevSlice,
    pub(crate) d_routed_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_hot_ids: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    pub(crate) d_grp_slots: DevSlice,
    pub(crate) d_grp_cnt: DevSlice,
    pub(crate) d_grp_tok_ids: DevSlice,
    pub(crate) d_grp_pair_ids: DevSlice,
    pub(crate) d_grp_wts: DevSlice,
    pub(crate) d_tok_cnt: DevSlice,
    pub(crate) d_tok_pair_ids: DevSlice,
    pub(crate) d_mtp_x: DevSlice,
    pub(crate) d_mtp_res: DevSlice,
    pub(crate) d_mtp_h_a: DevSlice,
    pub(crate) d_mtp_h_b: DevSlice,
    pub(crate) d_last_h: DevSlice,
    /// Per-GDP-layer pre-verify `conv_state` snapshots (`4 * H * 704 * 2` each, empty if `!has_mtp`).
    pub(crate) d_gdp_conv_snaps: Vec<DevSlice>,
    /// Per-GDP-layer post-step `rec_state` snapshots (`3 * H * 64 * 128 * 4` each, empty if `!has_mtp`).
    pub(crate) d_gdp_rec_snaps: Vec<DevSlice>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_router_ids: PinnedHostBuffer,
    pub(crate) h_router_wts: PinnedHostBuffer,
    pub(crate) h_latent_in: PinnedHostBuffer,
    pub(crate) h_y_cpu: PinnedHostBuffer,
    pub(crate) h_hot_ids: PinnedHostBuffer,
    pub(crate) h_hot_wts: PinnedHostBuffer,
    pub(crate) h_grp_meta: PinnedHostBuffer,
    pub(crate) h_promo_stage: PinnedHostBuffer,
    pub(crate) h_gdp_ckpt_stage: PinnedHostBuffer,
    pub(crate) _ev_pool: EventPool,
    pub(crate) ev_route: Event,
    pub(crate) ev_hot_moe: Event,
    pub(crate) ev_promo: Event,
}

/// Hybrid GPU-hot + CPU-cold `MXFP4_G32` Mistral 5 (`NemoChonk`) target implementing
/// [`crate::CausalTarget`].
pub struct NemoChonkTarget {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) hot_cap: usize,
    pub(crate) enable_eplb: bool,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) state_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) readout_w: DevSlice,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) blocks: Vec<NemoChonkBlockWeights>,
    pub(crate) cold_layers: Vec<ColdMxfp4Layer>,
    pub(crate) residency: ExpertResidencyTracker,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) pending_promo: Option<SwapDecision>,
    pub(crate) cpu_engine: CpuMoeEngine,
    pub(crate) mtp: Option<MtpLayerDevice>,
    pub(crate) mtp_seq_pos: usize,
    pub(crate) mtp_ctrl: MtpAdaptiveKController,
    pub(crate) mtp_draft_k: usize,
    pub(crate) ws: NemoChonkWorkspace,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) seq_pos: usize,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) gdp_checkpoint_len: usize,
    pub(crate) gdp_checkpoint_bytes: Vec<u8>,
    pub(crate) mtp_checkpoint_len: usize,
    pub(crate) mtp_checkpoint_h_last: Vec<u8>,
}
