//! Paged KV cache, host-pinned sparse KV mirror, and aliased device workspace allocation.

use std::path::Path;

use xedeek_core::{build_rope_cos_sin_f32, ModelConfig};
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::arena_upload::ArenaLayout;
use crate::causal_target::{upload_buf, upload_bytes_arena, with_upload_ring, MAX_VERIFY_M};
use crate::flash_next::model_config_types::{FlashNextLoadOptions, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::model_types::{
    align64, BaseWsSlices, BatchDecodeScratch, DevSlice, FlashNextKvPool, FlashNextWsSpec,
    QsaHostSparseKv, SlotState, WorkspaceSlices,
};
use crate::flash_next::prep::budget::host_sparse_kv_vram_cap_for_layers;
use crate::flash_next::prep::kv_paged::{HostSparseKvPlan, KvSlotAllocator, KV_PAGE_TOKENS};
use crate::flash_next::prep::qsa_cold_pool::{
    QsaColdBlockPool, QsaColdPoolConfig, DEFAULT_QSA_COLD_WINDOW_PAGES,
    DEFAULT_QSA_COLD_WRITE_RING_PAGES, DEFAULT_QSA_NVME_THRESHOLD_TOKENS,
};
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::kv::paged::QsaLayerKvBuffers;
use crate::moe::{DispatchPack, RoutedPack, GPU_VERIFY_TOPK, PREFILL_CHUNK_M};
use crate::EngineError;

fn alloc_host_sparse_kv_slot(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    plan: &HostSparseKvPlan,
    (max_ctx, spill_root, opts): (usize, &Path, &FlashNextLoadOptions),
) -> Result<QsaHostSparseKv, EngineError> {
    let (Some(hl), Some(sl)) = (plan.host_layout, plan.stage_layout) else {
        return Err(EngineError::Runtime(
            "missing host/stage KV layout for sparse mode".into(),
        ));
    };
    let nvme_th = opts
        .qsa_nvme_threshold_tokens
        .unwrap_or(DEFAULT_QSA_NVME_THRESHOLD_TOKENS);
    let qsa_b = (if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
    } else {
        2048
    })
    .min(plan.vram_cap_tokens)
    .max(1);
    let pin = |n| PinnedHostBuffer::alloc_aligned(ctx, n);
    let up_i32 = |l: &mut ImmediateList, v: &[i32]| upload_buf(ctx, l, bytemuck::cast_slice(v));

    let (cold_pool, d_host_page_table, d_read_page_table) = if max_ctx > nvme_th
        && hl.num_kv_layers > 0
    {
        let (pkb, psb) = (
            hl.num_kv_heads * KV_PAGE_TOKENS * hl.data_bytes_per_ht,
            hl.num_kv_heads * KV_PAGE_TOKENS * hl.scale_halves_per_ht * 2,
        );
        let window_pages = opts
            .qsa_cold_window_pages
            .unwrap_or(DEFAULT_QSA_COLD_WINDOW_PAGES)
            .max(sl.max_pages);
        let pool = QsaColdBlockPool::new(&QsaColdPoolConfig {
            spill_root: spill_root.to_path_buf(),
            num_kv_layers: hl.num_kv_layers,
            max_pages: hl.max_pages,
            page_k_b: pkb,
            page_s_b: psb,
            vram_cap_pages: plan.vram_cap_tokens.div_ceil(KV_PAGE_TOKENS),
            write_ring_pages: DEFAULT_QSA_COLD_WRITE_RING_PAGES,
            window_pages,
        })?;
        let (d_w, d_r) = (
            up_i32(list, &pool.build_write_page_table())?,
            up_i32(list, &pool.build_read_page_table())?,
        );
        let mib = (pool.window_pages() * hl.num_kv_layers * 2 * (pkb + psb)) as f64 / 1_048_576.0;
        tracing::info!(
            max_ctx,
            nvme_threshold = nvme_th,
            window_pages = pool.window_pages(),
            write_ring_pages = pool.write_ring_pages(),
            host_usm_mib = format_args!("{mib:.1}"),
            "QSA NVMe cold sparse KV block streaming enabled"
        );
        (Some(pool), d_w, Some(d_r))
    } else {
        let pt: Vec<i32> = (0..hl.max_pages as i32).collect();
        (None, up_i32(list, &pt)?, None)
    };
    let slot_caches = (0..hl.num_kv_layers)
        .map(|_| {
            let mut sc = HostSparseKvSlotCache::default();
            sc.ensure_initialized(max_ctx, plan.slot_cache_begin, plan.slot_cache_cap);
            sc
        })
        .collect();
    Ok(QsaHostSparseKv {
        host_layout: hl,
        host_cap_tokens: 0,
        host_k_pages: Vec::new(),
        host_v_pages: Vec::new(),
        host_k_scales: Vec::new(),
        host_v_scales: Vec::new(),
        d_host_page_table,
        d_read_page_table,
        cold_pool,
        stage_k_pages: pin(sl.data_bytes_per_layer)?,
        stage_v_pages: pin(sl.data_bytes_per_layer)?,
        stage_k_scales: pin(sl.scale_elems_per_layer * 2)?,
        stage_v_scales: pin(sl.scale_elems_per_layer * 2)?,
        h_qsa_indices: pin(MAX_VERIFY_M * qsa_b * 4)?,
        h_qsa_count: pin(MAX_VERIFY_M * 4)?,
        h_qsa_upload_buf: None,
        qsa_sel_scratch: Vec::with_capacity(qsa_b),
        slot_caches,
        slot_cache_begin: plan.slot_cache_begin,
        migrated: false,
    })
}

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
    state_slices: ([Vec<DevSlice>; 3], Vec<Vec<DevSlice>>),
) -> Result<KvSlotsAlloc, EngineError> {
    let n_slots = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let host_sparse = max_ctx > host_sparse_kv_vram_cap_for_layers(num_kv_layers);
    let plan = HostSparseKvPlan::plan_with_layers(cfg, num_kv_layers, max_ctx, host_sparse)?;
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
            .then(|| alloc_host_sparse_kv_slot(cfg, ctx, list, &plan, (max_ctx, spill_root, opts)))
            .transpose()?;
        slots.push(SlotState {
            d_kv_page_table,
            host_sparse_kv,
            gdn_conv_all: gc,
            gdn_rec_all: gr,
            qsa_k_idx: ki,
            ple_conv_hist: ph,
            tok_hist: [0, 0],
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

/// Named dimensions and feature flags for [`alloc_workspace`].
#[derive(Clone, Copy)]
pub(crate) struct WorkspaceAllocConfig {
    pub(crate) max_ctx: usize,
    pub(crate) dhc_lowrank: usize,
    pub(crate) dhc_up_k: usize,
    pub(crate) pcie_miss_cap: usize,
    pub(crate) expert_bytes: [usize; 4],
    pub(crate) need_qkv_planar: bool,
    pub(crate) nvfp4_gu: bool,
    pub(crate) nvfp4_dn: bool,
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

pub(crate) fn flash_next_ws_spec(
    cfg: &ModelConfig,
    ws_cfg: WorkspaceAllocConfig,
    max_m: usize,
) -> (FlashNextWsSpec, [usize; 10]) {
    let nz = |v: u32, d: usize| if v > 0 { v as usize } else { d };
    let (h, top_k, m, vocab) = (
        cfg.hidden_size as usize,
        cfg.num_experts_per_tok as usize,
        max_m,
        cfg.active_lm_head_vocab as usize,
    );
    let (half_rot, qsa_b) = (
        nz(cfg.partial_rotary_dim, cfg.head_dim as usize) / 2,
        nz(cfg.qsa_budget, 2048),
    );
    let max_blk = if cfg.qsa_compress > 0 {
        ws_cfg.max_ctx.div_ceil(cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let idx_d = if cfg.qsa_indexer_heads > 0 {
        ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize
    } else {
        128
    };
    let (sh_i, m_lr, m_upk) = (
        nz(cfg.shared_inter, 128),
        m * ws_cfg.dhc_lowrank.max(1) * 2,
        m * ws_cfg.dhc_up_k.max(128) * 2,
    );
    let (gqkv_b, gv_b, gvh_b) = (
        m * (cfg.gdn_qkv_dim() as usize) * 2,
        m * (cfg.gdn_v_dim() as usize) * 2,
        m * (cfg.gdn_num_v_heads as usize) * 2,
    );
    let (h_b, hc_b, qkv_b, q_b, lf32) = (
        m * h * 2,
        m * 4 * h * 2,
        m * (cfg.qkv_dim() as usize) * 2,
        m * (cfg.q_dim() as usize) * 2,
        MAX_VERIFY_M * vocab * 4,
    );
    let phase_b = (3 * align64(h_b) + 2 * align64(hc_b))
        .max(2 * align64(hc_b) + align64(m_lr) + align64(m_upk))
        .max(align64(h_b) + 2 * align64(gqkv_b) + 2 * align64(gv_b) + 2 * align64(gvh_b))
        .max(align64(h_b) + align64(qkv_b) + 3 * align64(q_b) + align64(m * idx_d * 2))
        .max(align64(m * top_k * h * 4))
        .max(align64(lf32) + align64(MAX_VERIFY_M * vocab * 2));
    let (rp, m16, cap, ep, hp) = (
        ws_cfg.max_ctx * half_rot * 4,
        m * 16,
        ws_cfg.pcie_miss_cap,
        ws_cfg.expert_bytes,
        ws_cfg.pcie_miss_cap >= 2,
    );
    let opt = |c: bool, n: usize| if c { n } else { 0 };
    let spec = FlashNextWsSpec {
        rope_cos: rp,
        rope_sin: rp,
        x_hc: hc_b,
        x_in: h_b,
        norm: h_b,
        hc_post: m16,
        moe_pair_out: phase_b,
        gqa_split_scratch: xedeek_l0::AttnKernels::gqa_decode_256_split_scratch_bytes(
            MAX_VERIFY_M,
            cfg.num_attention_heads as usize,
        ),
        qsa_q_idx: MAX_VERIFY_M * 2048,
        qsa_k_idx_causal: MAX_VERIFY_M * 512,
        qsa_scores: MAX_VERIFY_M * max_blk * 4,
        qsa_indices: MAX_VERIFY_M * qsa_b * 4,
        qsa_count: MAX_VERIFY_M * 4,
        shared_mid: m * sh_i * 2,
        shared_out: h_b,
        shared_hc_post: m16,
        moe_mid: m * top_k * (cfg.moe_intermediate_size as usize) * 2,
        moe_out: h_b,
        y_cpu: h_b,
        router_logits: m * (cfg.num_experts as usize) * 4,
        routed_pack: std::mem::size_of::<RoutedPack>(),
        hot_pack: std::mem::size_of::<DispatchPack>(),
        out_token: MAX_VERIFY_M * 4,
        argmax_vals: 2048,
        argmax_idxs: 2048,
        pcie_gu_qw: opt(hp, cap * ep[0]),
        pcie_gu_sc: opt(hp, cap * ep[1]),
        pcie_gu_gs: opt(hp && ws_cfg.nvfp4_gu, cap * 8),
        pcie_dn_qw: opt(hp, cap * ep[2]),
        pcie_dn_sc: opt(hp, cap * ep[3]),
        pcie_dn_gs: opt(hp && ws_cfg.nvfp4_dn, cap * 4),
        qkv_planar: opt(ws_cfg.need_qkv_planar, qkv_b),
    };
    let dims = [
        h_b, hc_b, m_lr, m_upk, gqkv_b, gv_b, gvh_b, qkv_b, q_b, lf32,
    ];
    (spec, dims)
}

/// Reserves, materializes, and populates `workspace_arena` (including precomputed Partial RoPE).
pub(crate) fn alloc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    ws_cfg: WorkspaceAllocConfig,
) -> Result<(DeviceArena, WorkspaceSlices), EngineError> {
    let half_rot = if cfg.partial_rotary_dim > 0 {
        cfg.partial_rotary_dim as usize
    } else {
        cfg.head_dim as usize
    } / 2;
    let (spec, dims) = flash_next_ws_spec(cfg, ws_cfg, PREFILL_CHUNK_M);
    let (mut a, base) = BaseWsSlices::allocate(ctx, DeviceArena::for_device(ctx), spec)?;
    let (cos_b, sin_b) = build_rope_cos_sin_f32(ws_cfg.max_ctx, half_rot * 2, cfg.rope_theta, None);
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut a, list, ring, base.rope_cos, &cos_b)?;
        upload_bytes_arena(&mut a, list, ring, base.rope_sin, &sin_b)
    })?;
    Ok((a, alias_workspace_phases(&base, dims)))
}
