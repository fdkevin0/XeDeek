//! Workspace device arena, pinned host staging buffers, and Neox RoPE table initialization
//! for [`super::HybridMoeTarget`].

use xedeek_core::ModelConfig;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, L0Context, PinnedHostBuffer,
};

use crate::causal_target::{DevSlice, ZERO_ALLOC};
use crate::flash_next::moe_packs::{PrefillMoeScratch, SIZEOF_PREFILL_MOE_META};
use crate::flash_next::verify::verify_ws::DEV_HOT_META_SIZE_BYTES;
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
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_logits: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_router_keff: DevSlice,
    pub(crate) d_hot_slots: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_hot_cnt: DevSlice,
    pub(crate) d_slot_table: DeviceBuffer,
    pub(crate) d_dev_hot_batch_meta: DeviceBuffer,
    pub(crate) d_prefill_moe_meta: DeviceBuffer,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_x_norm: PinnedHostBuffer,
    pub(crate) h_y_cpu: PinnedHostBuffer,
    pub(crate) h_router_ids: PinnedHostBuffer,
    pub(crate) h_router_wts: PinnedHostBuffer,
    pub(crate) h_router_keff: PinnedHostBuffer,
    pub(crate) h_prefill_moe_meta: PinnedHostBuffer,
    pub(crate) h_promo_stage: PinnedHostBuffer,
    pub(crate) h_slot_table: Vec<i16>,
    pub(crate) ev_route: Event,
    pub(crate) ev_hot_moe: Event,
    pub(crate) ev_promo: Event,
    pub(crate) moe_scratch: PrefillMoeScratch,
}

impl HybridMoeWorkspace {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        max_ctx: usize,
        max_chunk_m: usize,
        expert_bytes: usize,
        need_qkv_planar: bool,
        h_slot_table: Vec<i16>,
    ) -> Result<Self, EngineError> {
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.moe_intermediate_size as usize;
        let q_dim = cfg.q_dim() as usize;
        let qkv_dim = cfg.qkv_dim() as usize;
        let top_k = cfg.num_experts_per_tok as usize;
        let num_e = cfg.num_experts as usize;
        let n_layers = cfg.num_hidden_layers as usize;
        let half_dim = (cfg.head_dim as usize) / 2;
        let rope_bytes = max_ctx * half_dim * 4;

        let mut arena = DeviceArena::for_device(ctx);
        let a_cos = arena.reserve(rope_bytes)?;
        let a_sin = arena.reserve(rope_bytes)?;
        let a_res = arena.reserve(max_chunk_m * hidden * 2)?;
        let a_norm = arena.reserve(max_chunk_m * hidden * 2)?;
        let a_qkv = arena.reserve(max_chunk_m * qkv_dim * 2)?;
        let a_qkv_planar = if need_qkv_planar {
            arena.reserve(max_chunk_m * qkv_dim * 2)?
        } else {
            ZERO_ALLOC
        };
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
        let (cos_b, sin_b) = build_rope_tables(max_ctx, cfg.head_dim as usize, cfg.rope_theta);
        upload_arena_slice(&mut arena, list, ctx, d_rope_cos, &cos_b)?;
        upload_arena_slice(&mut arena, list, ctx, d_rope_sin, &sin_b)?;

        let mut d_slot_table = DeviceBuffer::alloc_aligned(ctx, n_layers * num_e * 2)?;
        let st_bytes: &[u8] = bytemuck::cast_slice(&h_slot_table);
        let mut st_stage = PinnedHostBuffer::alloc_aligned(ctx, st_bytes.len())?;
        st_stage.write_bytes(st_bytes)?;
        list.copy_h2d(&mut d_slot_table, &st_stage, st_bytes.len(), None, &[])?;

        let d_dev_hot_batch_meta = DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES)?;
        let d_prefill_moe_meta = DeviceBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_MOE_META)?;
        list.synchronize()?;

        let vram_bytes = (arena.total_allocated_bytes()
            + d_slot_table.len()
            + d_dev_hot_batch_meta.len()
            + d_prefill_moe_meta.len()) as u64;

        let ev_pool = EventPool::new(ctx, 4)?;
        let promo_stage_bytes = (expert_bytes + 12 + num_e * 2).max(64);
        Ok(Self {
            d_rope_cos,
            d_rope_sin,
            d_residual: DevSlice::from_alloc(&arena, a_res)?,
            d_norm: DevSlice::from_alloc(&arena, a_norm)?,
            d_qkv: DevSlice::from_alloc(&arena, a_qkv)?,
            d_qkv_planar: if a_qkv_planar == ZERO_ALLOC {
                DevSlice::null()
            } else {
                DevSlice::from_alloc(&arena, a_qkv_planar)?
            },
            d_q_rot: DevSlice::from_alloc(&arena, a_qrot)?,
            d_attn_out: DevSlice::from_alloc(&arena, a_attn)?,
            d_moe_mid: DevSlice::from_alloc(&arena, a_mid)?,
            d_moe_pair_out: DevSlice::from_alloc(&arena, a_pair)?,
            d_y_cpu: DevSlice::from_alloc(&arena, a_ycpu)?,
            d_router_logits: DevSlice::from_alloc(&arena, a_rlog)?,
            d_router_ids: DevSlice::from_alloc(&arena, a_rids)?,
            d_router_wts: DevSlice::from_alloc(&arena, a_rwts)?,
            d_router_keff: DevSlice::from_alloc(&arena, a_rkeff)?,
            d_hot_slots: DevSlice::from_alloc(&arena, a_hslots)?,
            d_hot_wts: DevSlice::from_alloc(&arena, a_hwts)?,
            d_hot_cnt: DevSlice::from_alloc(&arena, a_hcnt)?,
            arena,
            vram_bytes,
            d_slot_table,
            d_dev_hot_batch_meta,
            d_prefill_moe_meta,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * hidden * 2)?,
            h_x_norm: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * hidden * 2)?,
            h_y_cpu: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * hidden * 2)?,
            h_router_ids: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * top_k * 4)?,
            h_router_wts: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * top_k * 4)?,
            h_router_keff: PinnedHostBuffer::alloc_aligned(ctx, max_chunk_m * 4)?,
            h_prefill_moe_meta: PinnedHostBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_MOE_META)?,
            h_promo_stage: PinnedHostBuffer::alloc_aligned(ctx, promo_stage_bytes)?,
            h_slot_table,
            ev_route: ev_pool.create_event()?,
            ev_hot_moe: ev_pool.create_event()?,
            ev_promo: ev_pool.create_event()?,
            moe_scratch: PrefillMoeScratch::new(num_e),
        })
    }
}

pub(crate) fn upload_arena_slice(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ctx: &L0Context,
    dst: DevSlice,
    bytes: &[u8],
) -> Result<(), EngineError> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut stage = PinnedHostBuffer::alloc_aligned(ctx, bytes.len())?;
    stage.write_bytes(bytes)?;
    dst.copy_h2d(arena, list, &stage, 0, bytes.len(), None, &[])?;
    list.synchronize()?;
    Ok(())
}

fn build_rope_tables(max_ctx: usize, head_dim: usize, theta: f32) -> (Vec<u8>, Vec<u8>) {
    let half = head_dim / 2;
    let theta_d = f64::from(theta);
    let dim_d = head_dim as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta_d.powf((2.0 * (i as f64)) / dim_d))
        .collect();
    let (mut cos_b, mut sin_b) = (
        Vec::with_capacity(max_ctx * half * 4),
        Vec::with_capacity(max_ctx * half * 4),
    );
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &f in &inv_freq {
            let ang = p * f;
            cos_b.extend_from_slice(&(ang.cos() as f32).to_le_bytes());
            sin_b.extend_from_slice(&(ang.sin() as f32).to_le_bytes());
        }
    }
    (cos_b, sin_b)
}
