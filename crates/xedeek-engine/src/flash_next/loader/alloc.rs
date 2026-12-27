//! Paged KV cache, host-pinned sparse KV mirror, and aliased device workspace allocation.

use std::path::Path;
use std::sync::Arc;

use xedeek_core::{build_rope_cos_sin_f32, ModelConfig};
use xedeek_hf::mflashkv::MFlashKvOverlay;
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::arena_upload::ArenaLayout;
use crate::causal_target::{align64, upload_bytes_arena, with_upload_ring};
use crate::flash_next::model_config_types::{FlashNextLoadOptions, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::model_types::{BatchDecodeScratch, DevSlice, SlotState, WorkspaceSlices};
use crate::kv::paged::{KvSlotAllocator, QsaLayerKvBuffers};
use crate::kv::tiered::host_sparse::{
    alloc_host_sparse_kv_slot, host_sparse_kv_vram_cap_for_layers, FlashNextKvPool,
    HostSparseKvPlan,
};
use crate::model_loader::flash_budget::{BaseWsSlices, WorkspaceAllocConfig};
use crate::moe::{GPU_VERIFY_TOPK, PREFILL_CHUNK_M};
use crate::EngineError;

pub(crate) type KvSlotsAlloc = (
    Vec<QsaLayerKvBuffers>,
    usize,
    KvSlotAllocator,
    Option<FlashNextKvPool>,
    Option<BatchDecodeScratch>,
    Vec<SlotState>,
);

/// Allocates paged VRAM KV cache, optional host-pinned sparse KV mirror, and unified [`SlotState`]s.
#[expect(
    clippy::too_many_arguments,
    reason = "assembles per-layer VRAM KV buffers and per-slot states in one loader pass"
)]
pub(crate) fn alloc_kv_and_slots(
    cfg: &ModelConfig,
    num_kv_layers: usize,
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    spill_root: &Path,
    opts: &FlashNextLoadOptions,
    mflashkv_overlay: Option<&Arc<MFlashKvOverlay>>,
    state_slices: ([Vec<DevSlice>; 3], Vec<Vec<DevSlice>>),
) -> Result<KvSlotsAlloc, EngineError> {
    let n_slots = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let vram_cap_floor = host_sparse_kv_vram_cap_for_layers(num_kv_layers);
    let (plan_ctx, host_sparse) = if opts.zero_host_kv {
        (max_ctx.min(vram_cap_floor), false)
    } else {
        (max_ctx, max_ctx > vram_cap_floor)
    };
    let plan = HostSparseKvPlan::plan_with_layers(cfg, num_kv_layers, plan_ctx, host_sparse)?;
    let (vl, dev) = (plan.vram_layout, |n| DeviceBuffer::alloc_aligned(ctx, n));
    let (db, sb) = (
        vl.data_bytes_per_layer * n_slots,
        vl.scale_elems_per_layer * 2 * n_slots,
    );
    let mut kv_layers = Vec::with_capacity(vl.num_kv_layers);
    for _ in 0..vl.num_kv_layers {
        kv_layers.push(QsaLayerKvBuffers {
            k_pages: dev(db)?,
            v_pages: dev(db)?,
            k_scales: dev(sb)?,
            v_scales: dev(sb)?,
        });
    }

    let pt_vals: Vec<i32> = (0..vl.max_pages as i32).collect();
    let pt_b: &[u8] = bytemuck::cast_slice(&pt_vals);
    let mut pt_stage = PinnedHostBuffer::alloc_aligned(ctx, pt_b.len())?;
    pt_stage.write_bytes(pt_b)?;
    let ([gcs, grs, phs], kidxs) = state_slices;
    let mut slots = Vec::with_capacity(n_slots);
    for (((gc, gr), ph), ki) in gcs.into_iter().zip(grs).zip(phs).zip(kidxs) {
        let mut d_kv_page_table = dev(vl.page_table_bytes)?;
        list.copy_h2d(&mut d_kv_page_table, &pt_stage, pt_b.len(), None, &[])?;
        let host_sparse_kv = plan
            .host_sparse_kv
            .then(|| {
                alloc_host_sparse_kv_slot(
                    cfg,
                    ctx,
                    list,
                    &plan,
                    max_ctx,
                    spill_root,
                    opts.qsa_nvme_threshold_tokens,
                    opts.qsa_cold_window_pages,
                    opts.l4_working_set,
                    mflashkv_overlay.cloned(),
                )
            })
            .transpose()?;
        slots.push(SlotState {
            d_kv_page_table,
            host_sparse_kv,
            gdn_conv_all: gc,
            gdn_rec_all: gr,
            qsa_k_idx: ki,
            ple_conv_hist: ph,
            tok_hist: [0, 0],
            active_multimodal: None,
        });
    }
    if !plan.host_sparse_kv {
        list.synchronize()?;
    }
    let kv_alloc = KvSlotAllocator::new(vl.max_pages)?;
    let kv_pool = (n_slots > 1)
        .then(|| FlashNextKvPool::new(ctx, vl.max_pages * n_slots, vl.max_pages, n_slots))
        .transpose()?;
    let batch_scratch = (n_slots > 1)
        .then(|| BatchDecodeScratch::alloc(ctx, n_slots * GPU_VERIFY_TOPK * 4))
        .transpose()?;
    Ok((
        kv_layers,
        plan.vram_cap_tokens,
        kv_alloc,
        kv_pool,
        batch_scratch,
        slots,
    ))
}

fn phase_slices<const N: usize>(base: DevSlice, sizes: [usize; N]) -> [DevSlice; N] {
    let (mut out, mut off) = ([base; N], 0usize);
    for (dst, sz) in out.iter_mut().zip(sizes) {
        *dst = base.offset_bytes(off);
        off += align64(sz);
    }
    out
}

pub(crate) fn alias_workspace_phases(base: &BaseWsSlices, dims: [usize; 10]) -> WorkspaceSlices {
    let [h_b, hc_b, m_lr, m_upk, gqkv_b, gv_b, gvh_b, qkv_b, q_b, lf32] = dims;
    let p = base.moe_pair_out;
    let [ple_emb, ple_key, ple_val] = phase_slices(p, [h_b, hc_b, 0]);
    let [hc_normed, hc_mid, hc_mid_pad, hc_gate] = phase_slices(p, [hc_b, m_lr, m_upk, 0]);
    let [attn_proj, gdn_qkv, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_out] =
        phase_slices(p, [h_b, gqkv_b, gqkv_b, gv_b, gvh_b, gvh_b, 0]);
    let [_, qkv, q_rot, attn_gate, attn_out, qsa_idx_qk_f16] =
        phase_slices(p, [h_b, qkv_b, q_b, q_b, q_b, 0]);
    let [logits_f32, logits_f16] = phase_slices(p, [lf32, 0]);
    WorkspaceSlices {
        base: *base,
        ple_emb,
        ple_key,
        ple_val,
        hc_normed,
        hc_mid,
        hc_mid_pad,
        hc_gate,
        attn_proj,
        gdn_qkv,
        gdn_qkv_conv,
        gdn_z,
        gdn_a,
        gdn_b,
        gdn_out,
        qkv,
        q_rot,
        attn_gate,
        attn_out,
        qsa_idx_qk_f16,
        logits_f32,
        logits_f16,
    }
}

/// Reserves, materializes, and populates `workspace_arena` (including precomputed Partial RoPE).
pub(crate) fn alloc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    ws_cfg: WorkspaceAllocConfig,
) -> Result<(DeviceArena, WorkspaceSlices), EngineError> {
    let half_rot = if cfg.mixer.partial_rotary_dim > 0 {
        cfg.mixer.partial_rotary_dim as usize
    } else {
        cfg.head_dim as usize
    } / 2;
    let (spec, dims) = ws_cfg.ws_spec(cfg, PREFILL_CHUNK_M);
    let (mut a, base) = BaseWsSlices::allocate(ctx, DeviceArena::for_device(ctx), spec)?;
    let (cos_b, sin_b) = build_rope_cos_sin_f32(ws_cfg.max_ctx, half_rot * 2, cfg.rope_theta, None);
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut a, list, ring, base.rope_cos, &cos_b)?;
        upload_bytes_arena(&mut a, list, ring, base.rope_sin, &sin_b)
    })?;
    Ok((a, alias_workspace_phases(&base, dims)))
}
