//! Device state, 48-visit schedule, and unified workspace allocation for `Inkling-2-Mini`.

use std::path::PathBuf;

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_l0::{
    DeviceArena, KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer, INKLING_ATTNRES_MAX_BLOCKS,
    INKLING_CROSS_PASS_RANK, INKLING_SCONV_RING_SLOTS,
};

use crate::arena_upload::{define_arena_workspace, ArenaPlanner};
use crate::causal_target::DevSlice;
use crate::linear_dispatch::LinearWeight;
use crate::moe::{DEV_HOT_META_SIZE_BYTES, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::EngineError;

pub(crate) const INKLING_UNPADDED_VOCAB: usize = 200_058;
/// Maximum batch size for chunked batched prefill (`M <= 256`, `~49 MiB` workspace, `0 MB` GTT spill).
pub(crate) const INKLING_BATCH_M: usize = 256;
/// Worst-case grouped MoE bucket bound for `M <= 256, E = 128, top_k = 8` (`128 + 256 = 384`).
pub(crate) const INKLING_MAX_MOE_GROUPS: usize = 384;
/// Byte size of the flat device `PrefillMoeMeta` buffer for Inkling chunked prefill.
pub(crate) const INKLING_PREFILL_MOE_META_BYTES: usize = INKLING_MAX_MOE_GROUPS
    * (4 + 4 + PREFILL_META_GROUP_STRIDE * 12)
    + INKLING_BATCH_M * (4 + MAX_ROUTED_EXPERTS_CAP * 4);

/// Options for loading [`InklingRunner`].
#[derive(Debug, Clone)]
pub struct InklingLoadOptions {
    /// Path to `kernels/` directory or `.zebin_pack` archive.
    pub kernels_dir: PathBuf,
    /// Maximum context length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Dynamic MoE top-p threshold (`1.0` = fixed top-k, `0.85` = dynamic).
    pub moe_top_p: f32,
    /// Minimum experts retained when `moe_top_p < 1.0`.
    pub moe_min_k: usize,
}

impl Default for InklingLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            moe_top_p: 1.0,
            moe_min_k: 8,
        }
    }
}

/// Device weight slices for one physical Inkling-2-Mini transformer layer.
#[derive(Debug, Clone)]
pub(crate) struct InklingLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) k_in_norm: DevSlice,
    pub(crate) v_in_norm: DevSlice,
    pub(crate) sconv_w_static: DevSlice,
    pub(crate) k_sconv_w: DevSlice,
    pub(crate) v_sconv_w: DevSlice,
    pub(crate) k_sconv_proj: DevSlice,
    pub(crate) v_sconv_proj: DevSlice,
    pub(crate) mlp_sconv_w: DevSlice,
    pub(crate) qkv: LinearWeight,
    pub(crate) wk: LinearWeight,
    pub(crate) wv: LinearWeight,
    pub(crate) q_clip_scale: DevSlice,
    pub(crate) rel_clip_scale: DevSlice,
    pub(crate) rel_bias: DevSlice,
    pub(crate) rel_buckets: i32,
    pub(crate) d_rel_proj: i32,
    pub(crate) o_proj: LinearWeight,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts_gu_quant: TensorDType,
    pub(crate) experts_dn_quant: TensorDType,
    pub(crate) experts_gate_up_w: DevSlice,
    pub(crate) experts_gate_up_s: DevSlice,
    pub(crate) experts_gu_gs: DevSlice,
    pub(crate) experts_down_w: DevSlice,
    pub(crate) experts_down_s: DevSlice,
    pub(crate) experts_dn_gs: DevSlice,
    pub(crate) attnres_q: DevSlice,
    pub(crate) mlp_query: DevSlice,
    pub(crate) ctrl_w_down: DevSlice,
    pub(crate) ctrl_w_up_forget: DevSlice,
    pub(crate) ctrl_w_up_gain: DevSlice,
}

/// One logical visit in the 48-visit looped Inkling-2-Mini schedule (`L0..5, 3x L6..17, L18..23`).
#[derive(Debug, Clone)]
pub(crate) struct InklingVisit {
    pub(crate) phys_layer: usize,
    pub(crate) pass_idx: usize,
    pub(crate) is_global: bool,
    pub(crate) max_kv_slots: usize,
    pub(crate) k_cache: DevSlice,
    pub(crate) k_scales: DevSlice,
    pub(crate) v_cache: DevSlice,
    pub(crate) v_scales: DevSlice,
    pub(crate) sconv_ring: DevSlice,
    pub(crate) mlp_sconv_ring: DevSlice,
    pub(crate) k_sconv_ring: DevSlice,
    pub(crate) v_sconv_ring: DevSlice,
}

define_arena_workspace! {
    /// Per-visit Q8_0 KV cache slices inside `kv_arena`.
    struct InklingKvLayerSlices {
        spec: InklingKvLayerSpec,
        plan: InklingKvLayerPlan,
        fields: {
            k_cache,
            k_scales,
            v_cache,
            v_scales,
        }
    }
}

define_arena_workspace! {
    /// Per-visit short-convolution ring slices inside `workspace_arena`.
    struct InklingVisitRingSlices {
        spec: InklingVisitRingSpec,
        plan: InklingVisitRingPlan,
        fields: {
            sconv_ring,
            mlp_sconv_ring,
            k_sconv_ring,
            v_sconv_ring,
        }
    }
}

define_arena_workspace! {
    /// Unified scratch workspace for `M=1` decode and `M<=256` chunked prefill.
    pub(crate) struct InklingWorkspace {
        spec: InklingWorkspaceSpec,
        plan: InklingWorkspacePlan,
        fields: {
            d_tokens,
            d_out_tokens,
            d_residual,
            d_res_post_attn,
            d_prelude,
            d_saved,
            d_prior_last,
            d_attn_in_0,
            d_attn_in_1,
            d_attn_in_2,
            d_norm,
            d_conv_out,
            d_qrgs,
            d_k_proj,
            d_v_proj,
            d_attn_out,
            d_block_states,
            d_expert_ids,
            d_expert_weights,
            d_moe_mid,
            d_moe_pair_out,
            d_ctrl_msg,
            d_ctrl_cat,
            d_ctrl_d,
            d_router_logits,
            d_logits,
            d_logits_f16,
            d_argmax_vals,
            d_argmax_idxs,
            d_moe_k_eff_accum,
            d_slot_table_id,
            d_dev_hot_batch_meta,
            d_prefill_moe_meta,
        }
    }
}

/// Pure Safe Rust `Inkling-2-Mini` Looped MoE runner.
pub struct InklingRunner {
    pub(crate) model_name: String,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) cfg: ModelConfig,
    pub(crate) max_ctx: usize,
    pub(crate) attnres_block_size: usize,
    pub(crate) load_ms: f64,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
    pub(crate) workspace_vram_bytes: u64,
    pub(crate) weight_arena: DeviceArena,
    #[expect(dead_code, reason = "owns resident Inkling Q8 KV slabs")]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    pub(crate) h_embed_tokens: PinnedHostBuffer,
    pub(crate) h_io_buf: PinnedHostBuffer,
    pub(crate) h_logits_f32: PinnedHostBuffer,
    pub(crate) d_embed_norm: DevSlice,
    pub(crate) d_output_query: DevSlice,
    pub(crate) d_cross_pass_q: DevSlice,
    pub(crate) d_cross_pass_kv_q: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) lm_head: LinearWeight,
    pub(crate) layers: Vec<InklingLayerWeights>,
    pub(crate) visits: Vec<InklingVisit>,
    pub(crate) ws: InklingWorkspace,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
    pub(crate) moe_k_eff_calls: u64,
}

pub(crate) fn alloc_visits(
    ctx: &L0Context,
    cfg: &ModelConfig,
    max_ctx: usize,
) -> Result<(DeviceArena, Vec<InklingVisit>, u64), EngineError> {
    let (n_layers, loop_s, loop_e, loop_c) = (
        cfg.num_hidden_layers as usize,
        cfg.loop_start_layer as usize,
        cfg.loop_end_layer as usize,
        cfg.loop_count as usize,
    );
    let (swa_win, glob_stride) = (
        cfg.swa_window_size as usize,
        cfg.global_attn_stride as usize,
    );
    let is_glob =
        |l: usize| swa_win == 0 || (glob_stride > 0 && (l + 1).is_multiple_of(glob_stride));
    let mut schedule = Vec::with_capacity(cfg.logical_num_layers() as usize);
    schedule.extend((0..loop_s).map(|l| (l, 0)));
    for p in 0..loop_c {
        schedule.extend((loop_s..loop_e).map(|l| (l, p)));
    }
    schedule.extend((loop_e..n_layers).map(|l| (l, 0)));

    let mut planner = ArenaPlanner::for_device(ctx);
    let (kv_dim, n_kv_heads) = (cfg.kv_dim() as usize, cfg.num_key_value_heads as usize);
    let mut kv_plans = Vec::with_capacity(schedule.len());
    let mut kv_bytes = 0u64;
    for &(l, _) in &schedule {
        let g = is_glob(l);
        let slots = if g { max_ctx } else { swa_win };
        // Per-head Q8_0: int8[slots, num_kv_heads, 128] + f32[slots, num_kv_heads].
        let (data_b, scale_b) = (slots * kv_dim, slots * n_kv_heads * 4);
        let plan = planner.reserve_layout::<InklingKvLayerSlices>(InklingKvLayerSpec {
            k_cache: data_b,
            k_scales: scale_b,
            v_cache: data_b,
            v_scales: scale_b,
        })?;
        kv_plans.push((g, slots, plan));
        kv_bytes += (2 * (data_b + scale_b)) as u64;
    }
    let materialized = planner.materialize(ctx)?;
    let mut visits = Vec::with_capacity(schedule.len());
    for ((l, p), (g, slots, plan)) in schedule.into_iter().zip(kv_plans) {
        let kv = materialized.resolve_layout::<InklingKvLayerSlices>(plan)?;
        visits.push(InklingVisit {
            phys_layer: l,
            pass_idx: p,
            is_global: g,
            max_kv_slots: slots,
            k_cache: kv.k_cache,
            k_scales: kv.k_scales,
            v_cache: kv.v_cache,
            v_scales: kv.v_scales,
            sconv_ring: DevSlice::null(),
            mlp_sconv_ring: DevSlice::null(),
            k_sconv_ring: DevSlice::null(),
            v_sconv_ring: DevSlice::null(),
        });
    }
    Ok((materialized.into_arena(), visits, kv_bytes))
}

pub(crate) fn alloc_workspace(
    ctx: &L0Context,
    cfg: &ModelConfig,
    mut visits: Vec<InklingVisit>,
    max_qrgs: usize,
) -> Result<(DeviceArena, InklingWorkspace, Vec<InklingVisit>, u64), EngineError> {
    let mut planner = ArenaPlanner::for_device(ctx);
    let (h, q, kv, tk, inter, vocab, ne) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.num_experts_per_tok as usize,
        cfg.moe_intermediate_size as usize,
        cfg.active_lm_head_vocab as usize,
        cfg.num_experts as usize,
    );
    let (qrgs, rank) = (max_qrgs.max(6560), INKLING_CROSS_PASS_RANK as usize);
    let (m, pairs) = (INKLING_BATCH_M, INKLING_BATCH_M * tk);

    let ws_plan = planner.reserve_layout::<InklingWorkspace>(InklingWorkspaceSpec {
        d_tokens: m * 4,
        d_out_tokens: 4,
        d_residual: m * h * 2,
        d_res_post_attn: m * h * 2,
        d_prelude: m * h * 2,
        d_saved: m * h * 2,
        d_prior_last: m * h * 2,
        d_attn_in_0: m * h * 2,
        d_attn_in_1: m * h * 2,
        d_attn_in_2: m * h * 2,
        d_norm: m * h * 2,
        d_conv_out: m * h * 2,
        d_qrgs: m * qrgs * 2,
        d_k_proj: m * kv * 2,
        d_v_proj: m * kv * 2,
        d_attn_out: m * q * 2,
        d_block_states: INKLING_ATTNRES_MAX_BLOCKS * m * h * 2,
        d_expert_ids: pairs * 4,
        d_expert_weights: pairs * 4,
        d_moe_mid: pairs * inter * 2,
        d_moe_pair_out: pairs * h * 2,
        d_ctrl_msg: m * 3 * h * 2,
        d_ctrl_cat: m * 3 * 2 * h * 2,
        d_ctrl_d: m * 3 * rank * 4,
        d_router_logits: m * ne * 4,
        d_logits: vocab * 4,
        d_logits_f16: vocab * 2,
        d_argmax_vals: 64 * 4,
        d_argmax_idxs: 64 * 4,
        d_moe_k_eff_accum: 4,
        d_slot_table_id: ne * 2,
        d_dev_hot_batch_meta: DEV_HOT_META_SIZE_BYTES,
        d_prefill_moe_meta: INKLING_PREFILL_MOE_META_BYTES,
    })?;

    let (rb, kv_rb) = (
        INKLING_SCONV_RING_SLOTS * h * 2,
        INKLING_SCONV_RING_SLOTS * kv * 2,
    );
    let ring_spec = InklingVisitRingSpec {
        sconv_ring: rb,
        mlp_sconv_ring: rb,
        k_sconv_ring: kv_rb,
        v_sconv_ring: kv_rb,
    };
    let mut ring_plans = Vec::with_capacity(visits.len());
    for _ in 0..visits.len() {
        ring_plans.push(planner.reserve_layout::<InklingVisitRingSlices>(ring_spec)?);
    }

    let materialized = planner.materialize(ctx)?;
    let ws = materialized.resolve_layout::<InklingWorkspace>(ws_plan)?;
    let rings = materialized.resolve_vec::<InklingVisitRingSlices>(ring_plans)?;
    for (v, r) in visits.iter_mut().zip(rings) {
        v.sconv_ring = r.sconv_ring;
        v.mlp_sconv_ring = r.mlp_sconv_ring;
        v.k_sconv_ring = r.k_sconv_ring;
        v.v_sconv_ring = r.v_sconv_ring;
    }
    let arena = materialized.into_arena();
    let ws_bytes = arena.total_allocated_bytes() as u64;
    Ok((arena, ws, visits, ws_bytes))
}
