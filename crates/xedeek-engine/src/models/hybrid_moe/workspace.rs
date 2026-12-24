//! Device scratch arena and RoPE table initialization for [`super::HybridMoeTarget`].

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::DevSlice;
use crate::models::hybrid_moe_exec::MoeDeviceScratch;
use crate::models::loader::upload_rope_tables_arena;
use crate::workspace_layout::{define_arena_workspace, ArenaLayout};
use crate::EngineError;

define_arena_workspace! {
    /// Named GPU scratch slices for [`HybridMoeWorkspace`] (exact reservation order).
    struct HybridMoeWsSlices {
        spec: HybridMoeWsSpec,
        plan: HybridMoeWsPlan,
        fields: {
            d_rope_cos,
            d_rope_sin,
            d_residual,
            d_norm,
            d_qkv,
            d_qkv_planar,
            d_q_rot,
            d_attn_out,
            d_moe_mid,
            d_moe_pair_out,
            d_y_cpu,
            d_router_logits,
            d_router_ids,
            d_router_wts,
            d_router_keff,
            d_hot_slots,
            d_hot_wts,
            d_hot_cnt,
        }
    }
}

pub(crate) struct HybridMoeWorkspace {
    pub(crate) arena: DeviceArena,
    pub(crate) vram_bytes: u64,
    pub(crate) d_rope_cos: DevSlice,
    pub(crate) d_rope_sin: DevSlice,
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_qkv_planar: DevSlice,
    pub(crate) d_q_rot: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_router_logits: DevSlice,
    pub(crate) moe: MoeDeviceScratch,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

impl HybridMoeWorkspace {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        max_ctx: usize,
        max_chunk_m: usize,
        need_qkv_planar: bool,
    ) -> Result<Self, EngineError> {
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.moe_intermediate_size as usize;
        let q_dim = cfg.q_dim() as usize;
        let qkv_dim = cfg.qkv_dim() as usize;
        let top_k = cfg.num_experts_per_tok as usize;
        let num_e = cfg.num_experts as usize;
        let rope_bytes = max_ctx * ((cfg.head_dim as usize) / 2) * 4;

        let (mut arena, dev) = HybridMoeWsSlices::allocate(
            ctx,
            DeviceArena::for_device(ctx),
            HybridMoeWsSpec {
                d_rope_cos: rope_bytes,
                d_rope_sin: rope_bytes,
                d_residual: max_chunk_m * hidden * 2,
                d_norm: max_chunk_m * hidden * 2,
                d_qkv: max_chunk_m * qkv_dim * 2,
                d_qkv_planar: if need_qkv_planar {
                    max_chunk_m * qkv_dim * 2
                } else {
                    0
                },
                d_q_rot: max_chunk_m * q_dim * 2,
                d_attn_out: max_chunk_m * q_dim * 2,
                d_moe_mid: max_chunk_m * top_k * inter * 2,
                d_moe_pair_out: max_chunk_m * top_k * hidden * 2,
                d_y_cpu: max_chunk_m * hidden * 2,
                d_router_logits: max_chunk_m * num_e * 4,
                d_router_ids: max_chunk_m * top_k * 4,
                d_router_wts: max_chunk_m * top_k * 4,
                d_router_keff: max_chunk_m * 4,
                d_hot_slots: top_k * 4,
                d_hot_wts: top_k * 4,
                d_hot_cnt: 4,
            },
        )?;

        upload_rope_tables_arena(
            ctx,
            &mut arena,
            list,
            dev.d_rope_cos,
            dev.d_rope_sin,
            max_ctx,
            cfg.head_dim as usize,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;

        let vram_bytes = arena.total_allocated_bytes() as u64;
        let moe = MoeDeviceScratch {
            d_moe_mid: dev.d_moe_mid,
            d_moe_pair_out: dev.d_moe_pair_out,
            d_y_cpu: dev.d_y_cpu,
            d_router_ids: dev.d_router_ids,
            d_router_wts: dev.d_router_wts,
            d_router_keff: dev.d_router_keff,
            d_hot_slots: dev.d_hot_slots,
            d_hot_wts: dev.d_hot_wts,
            d_hot_cnt: dev.d_hot_cnt,
        };
        Ok(Self {
            d_rope_cos: dev.d_rope_cos,
            d_rope_sin: dev.d_rope_sin,
            d_residual: dev.d_residual,
            d_norm: dev.d_norm,
            d_qkv: dev.d_qkv,
            d_qkv_planar: dev.d_qkv_planar,
            d_q_rot: dev.d_q_rot,
            d_attn_out: dev.d_attn_out,
            d_router_logits: dev.d_router_logits,
            moe,
            arena,
            vram_bytes,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * hidden * 2)?,
        })
    }
}
