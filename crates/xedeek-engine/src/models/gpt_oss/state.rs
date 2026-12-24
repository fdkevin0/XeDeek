//! Device state, layer weights, and scratch workspace for `GptOssRunner` (`openai/gpt-oss-20b`).

use std::path::PathBuf;

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime, PinnedHostBuffer};

use crate::causal_target::DevSlice;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;

/// Maximum tokens per prefill chunk (`M <= 256`, `~42 MiB` workspace, `0 B` GTT spill).
pub(crate) const GPT_OSS_PREFILL_CHUNK_M: usize = 256;
/// Fixed tokens per KV cache page matching `esimd_gqa64_sink.cpp::kPageTokens`.
pub(crate) const GPT_OSS_KV_PAGE_TOKENS: usize = 64;
/// Head dimension for `GptOssMoe` (`esimd_gqa64_sink.cpp::kHeadDim`).
pub(crate) const GPT_OSS_HEAD_DIM: usize = 64;
/// Clamped SwiGLU sigmoid slope used by `openai/gpt-oss-20b`.
pub(crate) const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;

/// Loader and runtime options for [`super::GptOssRunner`].
#[derive(Debug, Clone)]
pub struct GptOssLoadOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` (or `.cpp.o` kernel bundles).
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
}

impl Default for GptOssLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: GPT_OSS_PREFILL_CHUNK_M,
        }
    }
}

/// Orthogonal attention span for a `GptOssMoe` layer (`Full` causal vs `Sliding` ring window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GptOssAttnWindow {
    Full,
    Sliding { window: i32, ring_cap: i32 },
}

impl GptOssAttnWindow {
    /// Returns `(swa_window, swa_ring_cap)` in the ESIMD kernel ABI (`(0, 0)` for full attention).
    #[inline]
    #[must_use]
    pub(crate) const fn kernel_args(self) -> (i32, i32) {
        match self {
            Self::Full => (0, 0),
            Self::Sliding { window, ring_cap } => (window, ring_cap),
        }
    }
}

/// Device-resident weights and KV cache slices for one `GptOssMoe` transformer layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GptOssLayer {
    pub(crate) input_ln: DevSlice,
    pub(crate) post_ln: DevSlice,
    pub(crate) qkv: LinearWeight,
    pub(crate) qkv_bias: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) o_bias: DevSlice,
    pub(crate) sinks: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts_gu_qw: DevSlice,
    pub(crate) experts_gu_sc: DevSlice,
    pub(crate) experts_gu_bias: DevSlice,
    pub(crate) experts_dn_qw: DevSlice,
    pub(crate) experts_dn_sc: DevSlice,
    pub(crate) experts_dn_bias: DevSlice,
    pub(crate) window: GptOssAttnWindow,
    pub(crate) k_pages: DevSlice,
    pub(crate) k_scales: DevSlice,
    pub(crate) v_pages: DevSlice,
    pub(crate) v_scales: DevSlice,
}

/// Scratch workspace and host staging buffers for [`GptOssTarget`].
pub(crate) struct GptOssWorkspace {
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) d_page_table: DeviceBuffer,
    pub(crate) d_slot_table_identity: DeviceBuffer,
    pub(crate) d_norm_pad_m1: DeviceBuffer,
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_norm_pad: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_q_rot: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_pair_out: DevSlice,
    pub(crate) d_grp_slots: DevSlice,
    pub(crate) d_grp_cnt: DevSlice,
    pub(crate) d_grp_tok_ids: DevSlice,
    pub(crate) d_grp_pair_ids: DevSlice,
    pub(crate) d_grp_wts: DevSlice,
    pub(crate) d_tok_cnt: DevSlice,
    pub(crate) d_tok_pair_ids: DevSlice,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

/// 100%-VRAM-resident `openai/gpt-oss-20b` (`MXFP4_G32`) target implementing [`crate::CausalTarget`].
pub struct GptOssTarget {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) pad_k: usize,
    #[expect(
        dead_code,
        reason = "owns device weight arena slabs referenced via DevSlice"
    )]
    pub(crate) weight_arena: DeviceArena,
    #[expect(
        dead_code,
        reason = "owns device KV cache arena slabs referenced via DevSlice"
    )]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) layers: Vec<GptOssLayer>,
    pub(crate) ws: GptOssWorkspace,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) swa_ring_cap: usize,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) kv_high_water: usize,
}
