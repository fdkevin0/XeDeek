//! Device scratch arena and RoPE table initialization for [`super::HybridMoeTarget`].

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};

use crate::arena_upload::{opt_slice, reserve_if};
use crate::causal_target::DevSlice;
use crate::models::hybrid_moe_exec::MoeDeviceScratch;
use crate::models::loader::upload_rope_tables_arena;
use crate::EngineError;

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

        let mut arena = DeviceArena::for_device(ctx);
        let a_cos = arena.reserve(rope_bytes)?;
        let a_sin = arena.reserve(rope_bytes)?;
        let a_res = arena.reserve(max_chunk_m * hidden * 2)?;
        let a_norm = arena.reserve(max_chunk_m * hidden * 2)?;
        let a_qkv = arena.reserve(max_chunk_m * qkv_dim * 2)?;
        let a_qkv_planar = reserve_if(&mut arena, need_qkv_planar, max_chunk_m * qkv_dim * 2)?;
        let a_qrot = arena.reserve(max_chunk_m * q_dim * 2)?;
        let a_attn = arena.reserve(max_chunk_m * q_dim * 2)?;
        let a_mid = arena.reserve(max_chunk_m * top_k * inter * 2)?;
        let a_pair = arena.reserve(max_chunk_m * top_k * hidden * 2)?;
        let a_ycpu = arena.reserve(max_chunk_m * hidden * 2)?;
        let a_rlog = arena.reserve(max_chunk_m * num_e * 4)?;
        let a_rids = arena.reserve(max_chunk_m * top_k * 4)?;
        let a_rwts = arena.reserve(max_chunk_m * top_k * 4)?;
        let a_rkeff = arena.reserve(max_chunk_m * 4)?;
        let a_hslots = arena.reserve(top_k * 4)?;
        let a_hwts = arena.reserve(top_k * 4)?;
        let a_hcnt = arena.reserve(4)?;
        arena.materialize(ctx)?;

        let d_rope_cos = DevSlice::from_alloc(&arena, a_cos)?;
        let d_rope_sin = DevSlice::from_alloc(&arena, a_sin)?;
        upload_rope_tables_arena(
            ctx,
            &mut arena,
            list,
            d_rope_cos,
            d_rope_sin,
            max_ctx,
            cfg.head_dim as usize,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;

        let vram_bytes = arena.total_allocated_bytes() as u64;
        let moe = MoeDeviceScratch {
            d_moe_mid: DevSlice::from_alloc(&arena, a_mid)?,
            d_moe_pair_out: DevSlice::from_alloc(&arena, a_pair)?,
            d_y_cpu: DevSlice::from_alloc(&arena, a_ycpu)?,
            d_router_ids: DevSlice::from_alloc(&arena, a_rids)?,
            d_router_wts: DevSlice::from_alloc(&arena, a_rwts)?,
            d_router_keff: DevSlice::from_alloc(&arena, a_rkeff)?,
            d_hot_slots: DevSlice::from_alloc(&arena, a_hslots)?,
            d_hot_wts: DevSlice::from_alloc(&arena, a_hwts)?,
            d_hot_cnt: DevSlice::from_alloc(&arena, a_hcnt)?,
        };
        Ok(Self {
            d_rope_cos,
            d_rope_sin,
            d_residual: DevSlice::from_alloc(&arena, a_res)?,
            d_norm: DevSlice::from_alloc(&arena, a_norm)?,
            d_qkv: DevSlice::from_alloc(&arena, a_qkv)?,
            d_qkv_planar: opt_slice(&arena, a_qkv_planar)?,
            d_q_rot: DevSlice::from_alloc(&arena, a_qrot)?,
            d_attn_out: DevSlice::from_alloc(&arena, a_attn)?,
            d_router_logits: DevSlice::from_alloc(&arena, a_rlog)?,
            moe,
            arena,
            vram_bytes,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * hidden * 2)?,
        })
    }
}
