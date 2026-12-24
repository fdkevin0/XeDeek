//! Device weights, workspace buffers, and state for [`super::MlaMoeTarget`].

use std::path::PathBuf;

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime, PinnedHostBuffer};

use crate::causal_target::DevSlice;
use crate::flash_next::prep::budget::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::hybrid_moe_exec::{HotExpertSlices, HybridMoeExec, MoeDeviceScratch};
use crate::models::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};

/// Compressed MLA KV latent rank (`512`).
pub const MLA_KV_LORA_RANK: usize = 512;
/// Compressed MLA RoPE head dimension (`64`).
pub const MLA_ROPE_DIM: usize = 64;
/// Compressed MLA `Q8_0_G32` groups per token (`512 / 32 = 16`).
pub const MLA_KV_GROUPS: usize = MLA_KV_LORA_RANK / 32;
/// Total compressed KV bytes per token per layer (`512 + 32 + 128 = 672 B`).
pub const MLA_KV_BYTES_PER_TOK_LAYER: usize = 672;
/// Maximum Split-KV split count allocated in workspace (`64`).
pub(crate) const MLA_MAX_SPLITS: usize = 64;

/// Configuration options for loading a Unified MLA (`GLM-4.7-Flash`, `DeepSeek-V3`) runner.
#[derive(Debug, Clone)]
pub struct MlaLoadOptions {
    /// Directory or `.zebin_pack` file containing compiled ESIMD kernels.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
}

impl Default for MlaLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: 256,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            enable_eplb: true,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
        }
    }
}

/// Device-resident SwiGLU MLP weights (used for dense prefix layers and MoE shared experts).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaMlpWeights {
    pub(crate) gate: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) down: LinearWeight,
}

/// Device-resident routed + optional shared MoE FFN weights for an MLA MoE layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaMoeFfnWeights {
    pub(crate) moe_layer_idx: usize,
    pub(crate) router_w: DevSlice,
    pub(crate) router_e_bias: DevSlice,
    pub(crate) hot: HotExpertSlices,
    pub(crate) shared_mlp: Option<MlaMlpWeights>,
}

/// Orthogonal per-layer channel mixer for MLA models (`Dense` leading layers vs `Moe` layers).
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "Copy layer descriptor stored once per layer in Vec<MlaLayerWeights>; nearly all layers are Moe"
)]
pub(crate) enum MlaChannelMixer {
    Dense(MlaMlpWeights),
    Moe(MlaMoeFfnWeights),
}

/// Device-resident weights and compressed KV slices for one MLA transformer layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaLayerWeights {
    pub(crate) in_norm: DevSlice,
    pub(crate) q_a_proj: LinearWeight,
    pub(crate) q_a_norm: DevSlice,
    pub(crate) q_b_proj: LinearWeight,
    pub(crate) kv_a_proj: LinearWeight,
    /// `true` when `q_a_proj` and `kv_a_proj` are both `W4a16G128` and packed contiguously in VRAM
    /// so `m <= 8` can dispatch a single fused `w4a16_linear_split` launch.
    pub(crate) qkv_a_fused: bool,
    pub(crate) kv_a_norm: DevSlice,
    pub(crate) kv_b_proj: LinearWeight,
    pub(crate) w_uk_t_q8: DevSlice,
    pub(crate) w_uk_t_sc: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) post_norm: DevSlice,
    pub(crate) kv_c_i8: DevSlice,
    pub(crate) kv_c_sc: DevSlice,
    pub(crate) kv_k_pe: DevSlice,
    pub(crate) ffn: MlaChannelMixer,
}

/// Reusable GPU scratch + host embed/L2 staging buffers for [`super::MlaMoeTarget`].
pub(crate) struct MlaWorkspace {
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_q_a: DevSlice,
    pub(crate) d_q_a_norm: DevSlice,
    pub(crate) d_q_b: DevSlice,
    pub(crate) d_kv_a: DevSlice,
    pub(crate) d_q_abs: DevSlice,
    pub(crate) d_o_latent: DevSlice,
    pub(crate) d_o_h: DevSlice,
    pub(crate) d_proj_tmp: DevSlice,
    pub(crate) d_mlp_gate: DevSlice,
    pub(crate) d_mlp_up: DevSlice,
    pub(crate) d_part_o: DevSlice,
    pub(crate) d_part_m: DevSlice,
    pub(crate) d_part_l: DevSlice,
    pub(crate) moe: MoeDeviceScratch,
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_nvme_stage: PinnedHostBuffer,
}

/// End-to-end Safe Rust execution state for Unified MLA Sparse MoE models
/// (`GLM-4.7-Flash` `glm4_moe_lite`, `DeepSeek-V3 / R1` `deepseek_v3`).
pub(crate) struct MlaMoeState {
    pub(crate) cfg: ModelConfig,
    pub(crate) model_name: String,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) load_ms: f64,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) layers: Vec<MlaLayerWeights>,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) moe_exec: HybridMoeExec,
    pub(crate) ws: MlaWorkspace,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) nvme_cache: NvmeStateCache,
}
