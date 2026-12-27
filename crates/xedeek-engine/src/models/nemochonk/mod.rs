//! Mistral 5 (`NemoChonk`, e.g. `mistralai/NemoChonk-Nano-95B-A7B-Preview`) Safe Rust runner.
//!
//! Features:
//! - Native lossless `MXFP4_G32` routed experts split between VRAM hot pool (`TinyLFU` + async BCS
//!   promotion) and host RAM cold store (`xedeek-cpu-moe` AVX-512/AVX2)
//! - FP32 3-stream Wide Residual state (avoids FP16 overflow at `L2 > 1200`)
//! - 32 GDP (Gated Delta Product, Householder `R=3`) layers with 0-spill GRF recurrence
//! - 8 DSA NoPE MQA-1 (`head_dim=256`, `n_kv_heads=1`) layers with Lightning Indexer + radix top-K
//! - Shortcut Latent MoE overlapping cold CPU `MXFP4_G32` evaluation with GPU mixer + shared expert
//! - Embedded Depth-3 MoE MTP layer (`mtp_layers.0`)

mod forward;
mod loader;
mod nvme_prefix;
#[cfg(test)]
mod offline_tests;
mod spec;

use std::path::PathBuf;

use xedeek_core::{ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind};
use xedeek_l0::{DeviceArena, KernelCatalog, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::{define_arena_workspace, ArenaPlanner};
use crate::causal_target::{
    AdaptiveKMode, CausalTarget, CustomSpecOutput, DevSlice, ExpertByteLens, ExpertQuant,
    PrefixRestore,
};
use crate::kv::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::kv::MIN_EXACT_PREFIX_LEN;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::moe::{HotExpertSlices, MoeExecutor, OwnedLayerExperts, SplitMoeScratch};
use crate::policy::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::spec_driver::MtpAdaptiveKController;
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

/// Maximum tokens per prefill chunk (`M <= 128` keeps FP32 3-stream + GDP workspace compact).
pub(crate) const NEMOCHONK_PREFILL_CHUNK_M: usize = 128;
/// Maximum active routed experts per token supported in scratch buffers.
pub(crate) const NEMOCHONK_MAX_TOPK: usize = 16;
/// Maximum KV split factor for DSA MQA-1 decode.
pub(crate) const NEMOCHONK_DSA_MAX_SPLITS: usize = 32;
/// Maximum embedded Depth-3 MoE MTP draft burst (`k in 1..=3`, `M = k + 1 <= 4`).
pub(crate) const NEMOCHONK_MTP_MAX_K: usize = 3;

/// Loader and runtime options for [`crate::NemoChonkRunner`].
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
    /// Optional cache directory for persisting `hot_order_<fingerprint>.bin` (`XDHOT02`) and
    /// L2 NVMe `DirectBlockIo` multi-session prefix checkpoints.
    pub kv_cache_dir: Option<PathBuf>,
    /// L2 NVMe prefix cache disk quota in GiB (default `32.0`).
    pub kv_cache_disk_gb: f64,
    /// L2 NVMe prefix cache TTL in hours (`0.0` = no expiry; default `72.0`).
    pub kv_cache_ttl_hours: f64,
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
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
        }
    }
}

define_arena_workspace! {
    /// Per-GDP-layer recurrent state slices inside `state_arena`.
    pub(crate) struct GdpStateSlices {
        spec: GdpStateSpec,
        plan: GdpStatePlan,
        fields: { conv_state, rec_state }
    }
}

define_arena_workspace! {
    /// Per-DSA-layer KV and Lightning Indexer K cache slices inside `state_arena`.
    pub(crate) struct DsaStateSlices {
        spec: DsaStateSpec,
        plan: DsaStatePlan,
        fields: { k_cache, v_cache, ik_cache }
    }
}

define_arena_workspace! {
    /// Per-GDP-layer MTP verify snapshot slices inside `ws_arena`.
    pub(crate) struct GdpSnapSlices {
        spec: GdpSnapSpec,
        plan: GdpSnapPlan,
        fields: { conv, rec }
    }
}

define_arena_workspace! {
    /// Named device scratch slices for [`NemoChonkWorkspace`] (exact reservation order).
    pub(crate) struct NemoChonkWsSlices {
        spec: NemoChonkWsSpec,
        plan: NemoChonkWsPlan,
        fields: {
            d_embed, d_streams, d_attn_in, d_shortcut_in, d_ffn_in, d_qkv, d_qkv_conv, d_dbg,
            d_mixer_mid, d_mixer_out, d_idx_q_norm, d_idx_q, d_idx_k_raw, d_idx_w, d_idx_scores,
            d_idx_topk, d_dsa_part_o, d_dsa_part_ml, d_dense_mid, d_shared_mid, d_shared_out,
            d_latent_in, d_latent_out, d_latent_norm, d_routed_out, d_y_cpu, d_router_ids,
            d_router_wts, d_hot_ids, d_hot_wts, d_moe_mid, d_moe_pair_out, d_grp_slots,
            d_grp_cnt, d_grp_tok_ids, d_grp_pair_ids, d_grp_wts, d_tok_cnt, d_tok_pair_ids,
            d_mtp_x, d_mtp_res, d_mtp_h_a, d_mtp_h_b, d_last_h,
        }
    }
}

#[inline]
pub(crate) const fn nemochonk_moe_scratch(ws: &NemoChonkWsSlices) -> SplitMoeScratch {
    SplitMoeScratch {
        d_x: ws.d_latent_in,
        d_out: ws.d_latent_out,
        d_y_cpu: ws.d_y_cpu,
        d_router_ids: ws.d_router_ids,
        d_router_wts: ws.d_router_wts,
        d_hot_ids: ws.d_hot_ids,
        d_hot_wts: ws.d_hot_wts,
        d_moe_mid: ws.d_moe_mid,
        d_moe_pair_out: ws.d_moe_pair_out,
        d_grp: [
            ws.d_grp_slots,
            ws.d_grp_cnt,
            ws.d_grp_tok_ids,
            ws.d_grp_pair_ids,
            ws.d_grp_wts,
            ws.d_tok_cnt,
            ws.d_tok_pair_ids,
        ],
    }
}

/// Derived architectural dimensions for NemoChonk loading, arena planning, and offline tests.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NemoChonkDims {
    pub(crate) dim: usize,
    pub(crate) dense_inter: usize,
    pub(crate) moe_inter: usize,
    pub(crate) latent: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) gdp_heads: usize,
    pub(crate) idx_heads: usize,
    pub(crate) idx_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) num_blocks: usize,
    pub(crate) num_dsa: usize,
    pub(crate) num_gdp: usize,
    pub(crate) num_moe: usize,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) has_mtp: bool,
    pub(crate) wide_residual_max_forget: f32,
}

impl NemoChonkDims {
    pub(crate) fn from_config(
        cfg: &ModelConfig,
        max_ctx: usize,
        prefill_chunk_m: usize,
        has_mtp: bool,
    ) -> Self {
        let nc = cfg.nemochonk;
        let num_blocks = nc.num_blocks as usize;
        let active = &nc.blocks[..num_blocks];
        let num_dsa = active
            .iter()
            .filter(|b| matches!(b.mixer, NemoChonkMixerKind::Dsa))
            .count();
        Self {
            dim: cfg.hidden_size as usize,
            dense_inter: cfg.intermediate_size as usize,
            moe_inter: cfg.moe.moe_intermediate_size as usize,
            latent: nc.moe_latent_dim as usize,
            n_heads: cfg.num_attention_heads as usize,
            head_dim: cfg.head_dim as usize,
            gdp_heads: nc.gdp_num_heads as usize,
            idx_heads: nc.dsa_idx_heads as usize,
            idx_dim: nc.dsa_idx_head_dim as usize,
            dsa_topk: nc.dsa_topk as usize,
            num_experts: cfg.moe.num_experts as usize,
            top_k: cfg.moe.num_experts_per_tok as usize,
            num_blocks,
            num_dsa,
            num_gdp: num_blocks.saturating_sub(num_dsa),
            num_moe: active
                .iter()
                .filter(|b| matches!(b.ffn, NemoChonkFfnKind::Moe))
                .count(),
            max_ctx: max_ctx.clamp(16, cfg.max_position_embeddings as usize),
            prefill_chunk_m: prefill_chunk_m.clamp(1, NEMOCHONK_PREFILL_CHUNK_M),
            has_mtp,
            wide_residual_max_forget: nc.wide_residual_max_forget,
        }
    }

    #[inline]
    pub(crate) const fn gdp_conv_bytes(&self) -> usize {
        4 * self.gdp_heads * 704 * 2
    }
    #[inline]
    pub(crate) const fn gdp_rec_bytes(&self) -> usize {
        self.gdp_heads * 64 * 128 * 4
    }
    #[inline]
    pub(crate) const fn dsa_kv_bytes(&self) -> usize {
        self.max_ctx * self.head_dim * 2
    }
    #[inline]
    pub(crate) const fn dsa_ik_bytes(&self) -> usize {
        self.max_ctx * self.idx_dim * 2
    }
    #[inline]
    pub(crate) const fn max_qkv_dim(&self) -> usize {
        let (gdp, dsa) = (
            self.gdp_heads * 704,
            self.n_heads * self.head_dim + 2 * self.head_dim,
        );
        if gdp > dsa {
            gdp
        } else {
            dsa
        }
    }
    #[inline]
    pub(crate) const fn max_mixer_mid(&self) -> usize {
        let (gdp, dsa) = (self.gdp_heads * 64, self.n_heads * self.head_dim);
        if gdp > dsa {
            gdp
        } else {
            dsa
        }
    }
    #[inline]
    pub(crate) const fn max_groups(&self) -> usize {
        let pairs = self.prefill_chunk_m * self.top_k;
        if pairs < self.num_experts {
            pairs
        } else {
            self.num_experts
        }
    }
    #[inline]
    pub(crate) fn expert_lens(&self) -> ExpertByteLens {
        ExpertByteLens::compute_non_gated(
            ExpertQuant::Mxfp4G32,
            ExpertQuant::Mxfp4G32,
            self.latent,
            self.moe_inter,
        )
    }
}

pub(crate) const fn nemochonk_ws_spec(d: &NemoChonkDims) -> NemoChonkWsSpec {
    let (m, dim, mg, gs) = (d.prefill_chunk_m, d.dim, d.max_groups(), d.prefill_chunk_m);
    NemoChonkWsSpec {
        d_embed: m * dim * 2,
        d_streams: m * 3 * dim * 4,
        d_attn_in: m * dim * 2,
        d_shortcut_in: m * dim * 2,
        d_ffn_in: m * dim * 2,
        d_qkv: m * d.max_qkv_dim() * 2,
        d_qkv_conv: m * (d.gdp_heads * 704) * 2,
        d_dbg: m * (d.gdp_heads * 68) * 2,
        d_mixer_mid: m * d.max_mixer_mid() * 2,
        d_mixer_out: m * dim * 2,
        d_idx_q_norm: m * dim * 2,
        d_idx_q: m * d.idx_heads * d.idx_dim * 2,
        d_idx_k_raw: m * d.idx_dim * 2,
        d_idx_w: m * d.idx_heads.next_multiple_of(16) * 2,
        d_idx_scores: m * d.max_ctx * 4,
        d_idx_topk: m * d.dsa_topk * 4,
        d_dsa_part_o: NEMOCHONK_DSA_MAX_SPLITS * d.n_heads * d.head_dim * 4,
        d_dsa_part_ml: NEMOCHONK_DSA_MAX_SPLITS * d.n_heads * 2 * 4,
        d_dense_mid: m * d.dense_inter * 2,
        d_shared_mid: m * d.moe_inter * 2,
        d_shared_out: m * dim * 2,
        d_latent_in: m * d.latent * 2,
        d_latent_out: m * d.latent * 2,
        d_latent_norm: m * d.latent * 2,
        d_routed_out: m * dim * 2,
        d_y_cpu: m * d.latent * 2,
        d_router_ids: m * d.top_k * 4,
        d_router_wts: m * d.top_k * 4,
        d_hot_ids: NEMOCHONK_MAX_TOPK * 4,
        d_hot_wts: NEMOCHONK_MAX_TOPK * 4,
        d_moe_mid: m * d.top_k * d.moe_inter * 2,
        d_moe_pair_out: m * d.top_k * d.latent * 2,
        d_grp_slots: mg * 4,
        d_grp_cnt: mg * 4,
        d_grp_tok_ids: mg * gs * 4,
        d_grp_pair_ids: mg * gs * 4,
        d_grp_wts: mg * gs * 4,
        d_tok_cnt: m * 4,
        d_tok_pair_ids: m * d.top_k * 4,
        d_mtp_x: m * dim * 2,
        d_mtp_res: m * dim * 2,
        d_mtp_h_a: m * dim * 2,
        d_mtp_h_b: dim * 2,
        d_last_h: m * dim * 2,
    }
}

pub(crate) type StateArenaPlan = (Vec<GdpStatePlan>, Vec<DsaStatePlan>, Option<DsaStatePlan>);
pub(crate) type StateArenaSlices = (
    Vec<GdpStateSlices>,
    Vec<DsaStateSlices>,
    Option<DsaStateSlices>,
);

/// Pass-1 offline reservation plan for `state_arena` (GDP recurrent states + DSA KV/IK caches).
pub(crate) fn plan_state_arena(
    d: &NemoChonkDims,
) -> Result<(ArenaPlanner, StateArenaPlan), EngineError> {
    let mut planner = ArenaPlanner::default_arena();
    let gdp_spec = GdpStateSpec {
        conv_state: d.gdp_conv_bytes(),
        rec_state: d.gdp_rec_bytes(),
    };
    let dsa_spec = DsaStateSpec {
        k_cache: d.dsa_kv_bytes(),
        v_cache: d.dsa_kv_bytes(),
        ik_cache: d.dsa_ik_bytes(),
    };
    let gdp = (0..d.num_gdp)
        .map(|_| planner.reserve_layout::<GdpStateSlices>(gdp_spec))
        .collect::<Result<Vec<_>, _>>()?;
    let dsa = (0..d.num_dsa)
        .map(|_| planner.reserve_layout::<DsaStateSlices>(dsa_spec))
        .collect::<Result<Vec<_>, _>>()?;
    let mtp_dsa = d
        .has_mtp
        .then(|| planner.reserve_layout::<DsaStateSlices>(dsa_spec))
        .transpose()?;
    Ok((planner, (gdp, dsa, mtp_dsa)))
}

/// Pass-1 offline reservation plan for `ws_arena` (44 named scratch buffers + optional GDP snaps).
pub(crate) fn plan_workspace_arena(
    d: &NemoChonkDims,
) -> Result<(ArenaPlanner, NemoChonkWsPlan, Vec<GdpSnapPlan>), EngineError> {
    let mut planner = ArenaPlanner::default_arena();
    let fixed = planner.reserve_layout::<NemoChonkWsSlices>(nemochonk_ws_spec(d))?;
    let snap_spec = GdpSnapSpec {
        conv: d.gdp_conv_bytes(),
        rec: NEMOCHONK_MTP_MAX_K * d.gdp_rec_bytes(),
    };
    let gdp_snaps = if d.has_mtp && d.num_gdp > 0 {
        (0..d.num_gdp)
            .map(|_| planner.reserve_layout::<GdpSnapSlices>(snap_spec))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    Ok((planner, fixed, gdp_snaps))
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
    pub(crate) state: GdpStateSlices,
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
    pub(crate) state: DsaStateSlices,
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
    pub(crate) hot: HotExpertSlices,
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
    pub(crate) const fn dsa(&self) -> Option<&DsaWeights> {
        match &self.mixer {
            NemoChonkMixerWeights::Dsa(d) => Some(d),
            NemoChonkMixerWeights::Gdp(_) => None,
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

/// Copyable device handles for the embedded Depth-3 MoE MTP layer (`mtp_layers.0`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MtpDeviceWeights {
    pub(crate) norm_e: DevSlice,
    pub(crate) norm_h: DevSlice,
    pub(crate) linear_e: LinearWeight,
    pub(crate) linear_h: LinearWeight,
    pub(crate) out_norm: DevSlice,
    pub(crate) attn_norm: DevSlice,
    pub(crate) dsa: DsaWeights,
    pub(crate) ffn_norm: DevSlice,
    pub(crate) moe: MoeWeights,
}

/// Embedded Depth-3 MoE MTP layer (`mtp_layers.0`): dense weights in VRAM, experts in host RAM.
pub(crate) struct MtpLayerDevice {
    pub(crate) w: MtpDeviceWeights,
    pub(crate) cold: OwnedLayerExperts,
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
    pub(crate) s: NemoChonkWsSlices,
    /// Per-GDP-layer pre-verify `conv_state` + post-step `rec_state` snapshots (empty if `!has_mtp`).
    pub(crate) d_gdp_snaps: Vec<GdpSnapSlices>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_gdp_ckpt_stage: PinnedHostBuffer,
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
    pub(crate) weight_arena: DeviceArena,
    pub(crate) state_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) readout_w: DevSlice,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) blocks: Vec<NemoChonkBlockWeights>,
    pub(crate) moe_exec: MoeExecutor,
    pub(crate) hot_order_path: Option<PathBuf>,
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
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) h_nvme_stage: Option<PinnedHostBuffer>,
}

impl NemoChonkTarget {
    /// Model configuration parsed from `params.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Hot `MXFP4_G32` experts pinned per MoE layer in VRAM.
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.moe_exec.runtime_meta().0
    }

    /// Whether the embedded Depth-3 MoE MTP layer (`mtp_layers.0`) is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn flush_and_save_hot_order(&mut self) -> Result<(), EngineError> {
        let path = (self.moe_exec.aggregate_stats().0 > 0)
            .then_some(self.hot_order_path.as_deref())
            .flatten();
        self.moe_exec.flush_and_save(path)
    }
}

impl CausalTarget for NemoChonkTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.hot_cap() as i32,
            num_experts: self.cfg.moe.num_experts as i32,
            moe_quant: "mxfp4_g32".into(),
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            dflash2_enabled: self.has_mtp(),
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.forward_chunk(&[tok], pos, true, wl));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.flush_and_save_hot_order()?;
        self.nvme_cache.flush();
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.reset_recurrent_and_kv_state()
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let l1_best = self.l1_restorable_len(prompt_ids, max_restore_tokens);
        let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
        if self.nvme_cache.enabled() && cap >= MIN_EXACT_PREFIX_LEN && l1_best < cap {
            let r = self.try_restore_nvme_prefix(prompt_ids, cap, need_logits, false, l1_best)?;
            if r.cached_tokens > 0 {
                return Ok(r);
            }
        }
        self.try_restore_prefix_impl(prompt_ids, max_restore_tokens)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_impl(tokens)?;
        self.save_nvme_prefix(tokens, false)
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.gdp_checkpoint_len = 0;
        self.mtp_checkpoint_len = 0;
        self.nvme_cache.flush();
    }

    fn has_custom_speculative(&self) -> bool {
        self.has_mtp()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if !self.has_mtp() || max_gen <= 1 {
            return Ok(None);
        }
        let cap = req.prompt_ids.len().saturating_sub(1);
        let l1_spec = self.l1_spec_restorable_len(&req.prompt_ids);
        let nvme_restore =
            if self.nvme_cache.enabled() && cap >= MIN_EXACT_PREFIX_LEN && l1_spec < cap {
                self.try_restore_nvme_prefix(&req.prompt_ids, cap, true, true, l1_spec)?
            } else {
                PrefixRestore::default()
            };
        let mut out = self.generate_spec_mtp(req, max_gen, on_batch)?;
        if nvme_restore.cached_tokens > 0 {
            out.cache_tier = 2;
            out.restore_ms += nvme_restore.restore_ms;
        }
        let _ = self.save_nvme_prefix(&req.prompt_ids, true);
        Ok(Some(out))
    }
}

impl NemoChonkTarget {
    fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let mut b = [0u64; NUM_OP_CLASSES];
        let (h, tk) = (
            u64::from(self.cfg.hidden_size),
            u64::from(self.cfg.moe.num_experts_per_tok),
        );
        let lens = self.moe_exec.expert_lens();
        let (gu_b, dn_b) = (lens.gu_bytes() as u64, lens.dn_bytes() as u64);
        let dsa_span = ((pos + 1).min(self.cfg.nemochonk.dsa_topk.max(1) as usize)) as u64;
        let dsa_kv_tok = 2 * u64::from(self.cfg.head_dim) * 2
            + u64::from(self.cfg.nemochonk.dsa_idx_head_dim) * 2;
        for blk in &self.blocks {
            b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[blk.attn_norm]) + 12 * h;
            match &blk.mixer {
                NemoChonkMixerWeights::Gdp(gdp) => {
                    b[OpClass::GdpRecurrent as usize] += gdp.wqkv.vram_bytes()
                        + gdp.w_dbg.vram_bytes()
                        + gdp.wo.vram_bytes()
                        + DevSlice::total_bytes(&[
                            gdp.qkv_conv_w,
                            gdp.a_log,
                            gdp.dt_bias,
                            gdp.o_norm,
                        ])
                        + 2 * DevSlice::total_bytes(&[gdp.state.conv_state, gdp.state.rec_state]);
                }
                NemoChonkMixerWeights::Dsa(dsa) => {
                    b[OpClass::DsaAttn as usize] += dsa.wqkv.vram_bytes()
                        + dsa.wo.vram_bytes()
                        + dsa.idx_wq_b.vram_bytes()
                        + dsa.idx_wk.vram_bytes()
                        + dsa.idx_weights_proj.vram_bytes()
                        + DevSlice::total_bytes(&[
                            dsa.idx_q_norm_w,
                            dsa.idx_q_norm_b,
                            dsa.idx_k_norm_w,
                            dsa.idx_k_norm_b,
                        ])
                        + dsa_span * dsa_kv_tok;
                }
            }
            match &blk.ffn {
                NemoChonkFfnWeights::None => {}
                NemoChonkFfnWeights::Dense { norm, weights, .. } => {
                    b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[*norm]) + 8 * h;
                    b[OpClass::DenseMlp as usize] +=
                        weights.w1.vram_bytes() + weights.w2.vram_bytes();
                }
                NemoChonkFfnWeights::Moe { norm, weights, .. } => {
                    b[OpClass::NormResidual as usize] +=
                        DevSlice::total_bytes(&[*norm, weights.shortcut_norm, weights.expert_norm])
                            + 12 * h;
                    b[OpClass::MoeRouterPack as usize] +=
                        DevSlice::total_bytes(&[weights.router_w, weights.router_bias])
                            + weights.down_proj.vram_bytes();
                    b[OpClass::MoeW3Gu as usize] += tk * gu_b;
                    b[OpClass::MoeW4Dn as usize] += tk * dn_b + weights.up_proj.vram_bytes();
                    b[OpClass::SharedExpert as usize] +=
                        weights.shared_w1.vram_bytes() + weights.shared_w2.vram_bytes();
                }
            }
        }
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[self.final_norm]) + 8 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            self.lm_head.vram_bytes() + 4 * u64::from(self.cfg.active_lm_head_vocab);
        b
    }
}

impl Drop for NemoChonkTarget {
    fn drop(&mut self) {
        let _ = self.flush_and_save_hot_order();
        self.nvme_cache.flush();
        let _ = self.runtime.enter_idle();
    }
}
