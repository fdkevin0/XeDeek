//! Paged KV cache, host-pinned sparse KV mirror, and aliased device workspace allocation.

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::with_upload_ring;
use crate::flash_next::loader::ple::upload_bytes_arena;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{
    align64, BatchDecodeScratch, DevSlice, FlashNextKvPool, QsaHostSparseKv, QsaLayerKvBuffers,
    WorkspaceSlices,
};
use crate::flash_next::moe_packs::{DispatchPack, RoutedPack};
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::prep::budget::{
    host_sparse_kv_vram_cap_for_layers, MAX_VERIFY_M, PREFILL_CHUNK_M,
};
use crate::flash_next::prep::kv_paged::{HostSparseKvPlan, KvSlotAllocator, KV_PAGE_TOKENS};
use crate::flash_next::prep::qsa_cold_pool::{
    QsaColdBlockPool, QsaColdPoolConfig, DEFAULT_QSA_COLD_WINDOW_PAGES,
    DEFAULT_QSA_COLD_WRITE_RING_PAGES, DEFAULT_QSA_NVME_THRESHOLD_TOKENS,
};
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::EngineError;

/// Output bundle returned by [`alloc_kv_buffers`].
pub(crate) struct AllocatedKvBuffers {
    pub(crate) kv_layers: Vec<QsaLayerKvBuffers>,
    pub(crate) d_kv_page_table: DeviceBuffer,
    pub(crate) extra_kv_page_tables: Vec<DeviceBuffer>,
    pub(crate) vram_cap_tokens: usize,
    pub(crate) host_sparse_kv: Option<QsaHostSparseKv>,
    pub(crate) extra_host_sparse_kv: Vec<Option<QsaHostSparseKv>>,
    pub(crate) kv_alloc: KvSlotAllocator,
    pub(crate) kv_pool: Option<FlashNextKvPool>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "initializes Host-USM page tables, staging buffers, and optional 1M NVMe cold pool"
)]
fn alloc_one_host_sparse_kv(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    plan: &HostSparseKvPlan,
    spill_root: &Path,
    qsa_nvme_threshold_tokens: Option<usize>,
    qsa_cold_window_pages: Option<usize>,
) -> Result<QsaHostSparseKv, EngineError> {
    let host_layout = plan
        .host_layout
        .ok_or_else(|| EngineError::Runtime("missing host KV layout for sparse mode".into()))?;
    let stage_layout = plan
        .stage_layout
        .ok_or_else(|| EngineError::Runtime("missing stage KV layout for sparse mode".into()))?;

    let nvme_threshold = qsa_nvme_threshold_tokens.unwrap_or(DEFAULT_QSA_NVME_THRESHOLD_TOKENS);
    let enable_nvme_pool = max_ctx > nvme_threshold && host_layout.num_kv_layers > 0;
    let (cold_pool, d_host_page_table, d_read_page_table) = if enable_nvme_pool {
        let page_k_b = host_layout.num_kv_heads * KV_PAGE_TOKENS * host_layout.data_bytes_per_ht;
        let page_s_b =
            host_layout.num_kv_heads * KV_PAGE_TOKENS * host_layout.scale_halves_per_ht * 2;
        let vram_cap_pages = plan.vram_cap_tokens.div_ceil(KV_PAGE_TOKENS);
        let pool = QsaColdBlockPool::new(&QsaColdPoolConfig {
            spill_root: spill_root.to_path_buf(),
            num_kv_layers: host_layout.num_kv_layers,
            max_pages: host_layout.max_pages,
            page_k_b,
            page_s_b,
            vram_cap_pages,
            write_ring_pages: DEFAULT_QSA_COLD_WRITE_RING_PAGES,
            window_pages: qsa_cold_window_pages
                .unwrap_or(DEFAULT_QSA_COLD_WINDOW_PAGES)
                .max(stage_layout.max_pages),
        })?;
        let write_pt = pool.build_write_page_table();
        let write_pt_bytes: Vec<u8> = write_pt.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let mut d_write_pt = DeviceBuffer::alloc_aligned(ctx, write_pt_bytes.len())?;
        let mut h_write_stage = PinnedHostBuffer::alloc_aligned(ctx, write_pt_bytes.len())?;
        h_write_stage.write_bytes(&write_pt_bytes)?;
        list.copy_h2d(
            &mut d_write_pt,
            &h_write_stage,
            write_pt_bytes.len(),
            None,
            &[],
        )?;

        let read_pt = pool.build_read_page_table();
        let read_pt_bytes: Vec<u8> = read_pt.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let mut d_read_pt = DeviceBuffer::alloc_aligned(ctx, read_pt_bytes.len())?;
        let mut h_read_stage = PinnedHostBuffer::alloc_aligned(ctx, read_pt_bytes.len())?;
        h_read_stage.write_bytes(&read_pt_bytes)?;
        list.copy_h2d(
            &mut d_read_pt,
            &h_read_stage,
            read_pt_bytes.len(),
            None,
            &[],
        )?;
        list.synchronize()?;

        let host_usm_mib =
            (pool.window_pages() * host_layout.num_kv_layers * 2 * (page_k_b + page_s_b)) as f64
                / (1024.0 * 1024.0);
        tracing::info!(
            max_ctx,
            nvme_threshold,
            window_pages = pool.window_pages(),
            write_ring_pages = pool.write_ring_pages(),
            host_usm_mib = format_args!("{host_usm_mib:.1}"),
            "QSA NVMe cold sparse KV block streaming enabled"
        );
        (Some(pool), d_write_pt, Some(d_read_pt))
    } else {
        let mut d_host_page_table = DeviceBuffer::alloc_aligned(ctx, host_layout.page_table_bytes)?;
        let h_pt: Vec<u8> = (0..host_layout.max_pages as i32)
            .flat_map(i32::to_le_bytes)
            .collect();
        let mut h_pt_stage = PinnedHostBuffer::alloc_aligned(ctx, h_pt.len())?;
        h_pt_stage.write_bytes(&h_pt)?;
        list.copy_h2d(&mut d_host_page_table, &h_pt_stage, h_pt.len(), None, &[])?;
        list.synchronize()?;
        (None, d_host_page_table, None)
    };

    let qsa_budget = (if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
    } else {
        2048
    })
    .min(plan.vram_cap_tokens)
    .max(1);
    let mut slot_caches = Vec::with_capacity(host_layout.num_kv_layers);
    for _ in 0..host_layout.num_kv_layers {
        let mut sc = HostSparseKvSlotCache::default();
        sc.ensure_initialized(max_ctx, plan.slot_cache_begin, plan.slot_cache_cap);
        slot_caches.push(sc);
    }

    Ok(QsaHostSparseKv {
        host_layout,
        host_cap_tokens: 0,
        host_k_pages: Vec::new(),
        host_v_pages: Vec::new(),
        host_k_scales: Vec::new(),
        host_v_scales: Vec::new(),
        d_host_page_table,
        d_read_page_table,
        cold_pool,
        stage_k_pages: PinnedHostBuffer::alloc_aligned(ctx, stage_layout.data_bytes_per_layer)?,
        stage_v_pages: PinnedHostBuffer::alloc_aligned(ctx, stage_layout.data_bytes_per_layer)?,
        stage_k_scales: PinnedHostBuffer::alloc_aligned(
            ctx,
            stage_layout.scale_elems_per_layer * 2,
        )?,
        stage_v_scales: PinnedHostBuffer::alloc_aligned(
            ctx,
            stage_layout.scale_elems_per_layer * 2,
        )?,
        h_qsa_indices: PinnedHostBuffer::alloc_aligned(ctx, MAX_VERIFY_M * qsa_budget * 4)?,
        h_qsa_count: PinnedHostBuffer::alloc_aligned(ctx, MAX_VERIFY_M * 4)?,
        h_qsa_upload_buf: None,
        qsa_sel_scratch: Vec::with_capacity(qsa_budget),
        slot_caches,
        slot_cache_begin: plan.slot_cache_begin,
        migrated: false,
    })
}

/// Allocates paged VRAM KV cache and optional host-pinned sparse KV mirror for `num_kv_layers`
/// across `max_batch_size` (`1..=8`) concurrent slots (`max_batch_size == 1` has zero overhead).
#[expect(
    clippy::too_many_arguments,
    reason = "allocates paged VRAM KV, multi-slot page pools, and optional NVMe cold KV streaming"
)]
pub(crate) fn alloc_kv_buffers(
    cfg: &ModelConfig,
    num_kv_layers: usize,
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    max_batch_size: usize,
    spill_root: &Path,
    qsa_nvme_threshold_tokens: Option<usize>,
    qsa_cold_window_pages: Option<usize>,
) -> Result<AllocatedKvBuffers, EngineError> {
    let slots = max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let host_sparse = max_ctx > host_sparse_kv_vram_cap_for_layers(num_kv_layers);
    let plan = HostSparseKvPlan::plan_with_layers(cfg, num_kv_layers, max_ctx, host_sparse)?;
    let vram_layout = plan.vram_layout;

    let mut kv_layers = Vec::with_capacity(vram_layout.num_kv_layers);
    for _ in 0..vram_layout.num_kv_layers {
        kv_layers.push(QsaLayerKvBuffers {
            k_pages: DeviceBuffer::alloc_aligned(ctx, vram_layout.data_bytes_per_layer * slots)?,
            v_pages: DeviceBuffer::alloc_aligned(ctx, vram_layout.data_bytes_per_layer * slots)?,
            k_scales: DeviceBuffer::alloc_aligned(
                ctx,
                vram_layout.scale_elems_per_layer * 2 * slots,
            )?,
            v_scales: DeviceBuffer::alloc_aligned(
                ctx,
                vram_layout.scale_elems_per_layer * 2 * slots,
            )?,
        });
    }
    let mut d_kv_page_table = DeviceBuffer::alloc_aligned(ctx, vram_layout.page_table_bytes)?;
    let pt_host: Vec<u8> = (0..vram_layout.max_pages as i32)
        .flat_map(i32::to_le_bytes)
        .collect();
    let mut pt_stage = PinnedHostBuffer::alloc_aligned(ctx, pt_host.len())?;
    pt_stage.write_bytes(&pt_host)?;
    list.copy_h2d(&mut d_kv_page_table, &pt_stage, pt_host.len(), None, &[])?;

    let mut extra_kv_page_tables = Vec::with_capacity(slots.saturating_sub(1));
    for _ in 1..slots {
        let mut pt = DeviceBuffer::alloc_aligned(ctx, vram_layout.page_table_bytes)?;
        list.copy_h2d(&mut pt, &pt_stage, pt_host.len(), None, &[])?;
        extra_kv_page_tables.push(pt);
    }

    let kv_alloc = KvSlotAllocator::new(vram_layout.max_pages)?;
    let kv_pool = if slots > 1 {
        Some(FlashNextKvPool::new(
            ctx,
            vram_layout.max_pages * slots,
            vram_layout.max_pages,
            slots,
        )?)
    } else {
        None
    };

    if !plan.host_sparse_kv {
        list.synchronize()?;
        return Ok(AllocatedKvBuffers {
            kv_layers,
            d_kv_page_table,
            extra_kv_page_tables,
            vram_cap_tokens: plan.vram_cap_tokens,
            host_sparse_kv: None,
            extra_host_sparse_kv: Vec::new(),
            kv_alloc,
            kv_pool,
        });
    }

    let host_sparse_kv = Some(alloc_one_host_sparse_kv(
        cfg,
        ctx,
        list,
        max_ctx,
        &plan,
        spill_root,
        qsa_nvme_threshold_tokens,
        qsa_cold_window_pages,
    )?);
    let mut extra_host_sparse_kv = Vec::with_capacity(slots.saturating_sub(1));
    for _ in 1..slots {
        extra_host_sparse_kv.push(Some(alloc_one_host_sparse_kv(
            cfg,
            ctx,
            list,
            max_ctx,
            &plan,
            spill_root,
            qsa_nvme_threshold_tokens,
            qsa_cold_window_pages,
        )?));
    }

    Ok(AllocatedKvBuffers {
        kv_layers,
        d_kv_page_table,
        extra_kv_page_tables,
        vram_cap_tokens: plan.vram_cap_tokens,
        host_sparse_kv,
        extra_host_sparse_kv,
        kv_alloc,
        kv_pool,
    })
}

/// Allocates lightweight batched-decode MoE + TopK64 scratch (`None` when `max_batch_size == 1`).
pub(crate) fn alloc_batch_decode_scratch(
    ctx: &L0Context,
    max_batch_size: usize,
) -> Result<Option<BatchDecodeScratch>, EngineError> {
    if max_batch_size <= 1 {
        return Ok(None);
    }
    let slots = max_batch_size.clamp(2, MAX_FLASH_NEXT_BATCH_SIZE);
    Ok(Some(BatchDecodeScratch {
        d_batch_routed_pack: DeviceBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?,
        h_batch_routed_pack: PinnedHostBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?,
        d_dev_hot_batch_meta: DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES)?,
        h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, slots * GPU_VERIFY_TOPK * 4)?,
        h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, slots * GPU_VERIFY_TOPK * 4)?,
    }))
}

/// Reserves, materializes, and populates `workspace_arena` (including precomputed Partial RoPE).
#[expect(
    clippy::too_many_arguments,
    reason = "workspace arena allocation takes geometry, batching, and NVFP4 scratch flags"
)]
pub(crate) fn alloc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    dhc_lr: usize,
    dhc_upk: usize,
    pcie_miss_cap: usize,
    expert_parts: [usize; 4],
    max_batch_size: usize,
    need_qkv_planar: bool,
    gu_is_nvfp4: bool,
    dn_is_nvfp4: bool,
) -> Result<(DeviceArena, WorkspaceSlices), EngineError> {
    let mut arena = DeviceArena::for_device(ctx);
    let hidden = cfg.hidden_size as usize;
    let top_k = cfg.num_experts_per_tok as usize;
    let prefill_m = PREFILL_CHUNK_M;
    let half_rot = (if cfg.partial_rotary_dim > 0 {
        cfg.partial_rotary_dim
    } else {
        cfg.head_dim
    } / 2) as usize;
    let qsa_budget = if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
    } else {
        2048
    };
    let max_blocks = if cfg.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let idx_qk_dim = if cfg.qsa_indexer_heads > 0 {
        ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize
    } else {
        128
    };
    let shared_inter = if cfg.shared_inter > 0 {
        cfg.shared_inter as usize
    } else {
        128
    };
    let vocab = cfg.active_lm_head_vocab as usize;
    let lr = dhc_lr.max(1);
    let upk = dhc_upk.max(128);

    let phase_ple = 3 * align64(prefill_m * hidden * 2) + 2 * align64(prefill_m * 4 * hidden * 2);
    let phase_dhc = 2 * align64(prefill_m * 4 * hidden * 2)
        + align64(prefill_m * lr * 2)
        + align64(prefill_m * upk * 2);
    let phase_gdn = align64(prefill_m * hidden * 2)
        + 2 * align64(prefill_m * (cfg.gdn_qkv_dim() as usize) * 2)
        + 2 * align64(prefill_m * (cfg.gdn_v_dim() as usize) * 2)
        + 2 * align64(prefill_m * (cfg.gdn_num_v_heads as usize) * 2);
    let phase_qsa = align64(prefill_m * hidden * 2)
        + align64(prefill_m * (cfg.qkv_dim() as usize) * 2)
        + 3 * align64(prefill_m * (cfg.q_dim() as usize) * 2)
        + align64(prefill_m * idx_qk_dim * 2);
    let phase_moe = align64(prefill_m * top_k * hidden * 4);
    let phase_bytes = phase_ple
        .max(phase_dhc)
        .max(phase_gdn)
        .max(phase_qsa)
        .max(phase_moe);

    let h_rcos = arena.reserve(max_ctx * half_rot * 4)?;
    let h_rsin = arena.reserve(max_ctx * half_rot * 4)?;
    let h_xhc = arena.reserve(prefill_m * 4 * hidden * 2)?;
    let h_xin = arena.reserve(prefill_m * hidden * 2)?;
    let h_norm = arena.reserve(prefill_m * hidden * 2)?;
    let h_hcp = arena.reserve(prefill_m * 4 * 4)?;
    let h_phase = arena.reserve(phase_bytes)?;
    let h_iq = arena.reserve(MAX_VERIFY_M * 4 * 128 * 4)?;
    let h_ikc = arena.reserve(MAX_VERIFY_M * 128 * 4)?;
    let h_isc = arena.reserve(MAX_VERIFY_M * max_blocks * 4)?;
    let h_iidx = arena.reserve(MAX_VERIFY_M * qsa_budget * 4)?;
    let h_icnt = arena.reserve(MAX_VERIFY_M * 4)?;
    let h_gqa_split = arena.reserve(xedeek_l0::AttnKernels::gqa_decode_256_split_scratch_bytes(
        MAX_VERIFY_M,
        cfg.num_attention_heads as usize,
    ))?;
    let h_smid = arena.reserve(prefill_m * shared_inter * 2)?;
    let h_sout = arena.reserve(prefill_m * hidden * 2)?;
    let h_shpost = arena.reserve(prefill_m * 4 * 4)?;
    let h_mmid = arena.reserve(prefill_m * top_k * (cfg.moe_intermediate_size as usize) * 2)?;
    let h_mout = arena.reserve(prefill_m * hidden * 2)?;
    let h_ycpu = arena.reserve(prefill_m * hidden * 2)?;
    let h_rlogits = arena.reserve(prefill_m * (cfg.num_experts as usize) * 4)?;
    let h_rpack = arena.reserve(std::mem::size_of::<RoutedPack>())?;
    let h_hpack = arena.reserve(std::mem::size_of::<DispatchPack>())?;
    let h_logits_f32 = arena.reserve(vocab * 4)?;
    let logits_f16_rows = max_batch_size.clamp(1, MAX_VERIFY_M);
    let h_logits_f16 = arena.reserve(logits_f16_rows * vocab * 2)?;
    let h_outtok = arena.reserve(4)?;
    let h_amv = arena.reserve(8 * 64 * 4)?;
    let h_ami = arena.reserve(8 * 64 * 4)?;
    let pcie_allocs = if pcie_miss_cap >= 2 {
        Some((
            arena.reserve(pcie_miss_cap * expert_parts[0])?,
            arena.reserve(pcie_miss_cap * expert_parts[1])?,
            arena.reserve(pcie_miss_cap * expert_parts[2])?,
            arena.reserve(pcie_miss_cap * expert_parts[3])?,
        ))
    } else {
        None
    };
    let h_pcie_gu_gs = (pcie_miss_cap >= 2 && gu_is_nvfp4)
        .then(|| arena.reserve(pcie_miss_cap * 8))
        .transpose()?;
    let h_pcie_dn_gs = (pcie_miss_cap >= 2 && dn_is_nvfp4)
        .then(|| arena.reserve(pcie_miss_cap * 4))
        .transpose()?;
    let h_qkv_planar = need_qkv_planar
        .then(|| arena.reserve(prefill_m * (cfg.qkv_dim() as usize) * 2))
        .transpose()?;

    arena.materialize(ctx)?;
    let phase = DevSlice::from_alloc(&arena, h_phase)?;
    let rope_cos = DevSlice::from_alloc(&arena, h_rcos)?;
    let rope_sin = DevSlice::from_alloc(&arena, h_rsin)?;

    let rot_dim = (2 * half_rot) as f64;
    let freqs: Vec<f64> = (0..half_rot)
        .map(|i| 1.0_f64 / f64::from(cfg.rope_theta).powf(((2 * i) as f64) / rot_dim))
        .collect();
    let mut cos_bytes = Vec::with_capacity(max_ctx * half_rot * 4);
    let mut sin_bytes = Vec::with_capacity(max_ctx * half_rot * 4);
    for pos in 0..max_ctx {
        let pos_f = pos as f64;
        for &freq in &freqs {
            let angle = pos_f * freq;
            cos_bytes.extend_from_slice(&(angle.cos() as f32).to_le_bytes());
            sin_bytes.extend_from_slice(&(angle.sin() as f32).to_le_bytes());
        }
    }
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut arena, list, ring, rope_cos, &cos_bytes)?;
        upload_bytes_arena(&mut arena, list, ring, rope_sin, &sin_bytes)?;
        Ok(())
    })?;

    let ple_emb = phase;
    let ple_key = ple_emb.offset_bytes(align64(prefill_m * hidden * 2));
    let ple_val = ple_key.offset_bytes(align64(prefill_m * 4 * hidden * 2));

    let hc_normed = phase;
    let hc_mid = hc_normed.offset_bytes(align64(prefill_m * 4 * hidden * 2));
    let hc_mid_pad = hc_mid.offset_bytes(align64(prefill_m * lr * 2));
    let hc_gate = hc_mid_pad.offset_bytes(align64(prefill_m * upk * 2));

    let attn_proj = phase;
    let gdn_qkv = attn_proj.offset_bytes(align64(prefill_m * hidden * 2));
    let gdn_qkv_conv = gdn_qkv.offset_bytes(align64(prefill_m * (cfg.gdn_qkv_dim() as usize) * 2));
    let gdn_z = gdn_qkv_conv.offset_bytes(align64(prefill_m * (cfg.gdn_qkv_dim() as usize) * 2));
    let gdn_a = gdn_z.offset_bytes(align64(prefill_m * (cfg.gdn_v_dim() as usize) * 2));
    let gdn_b = gdn_a.offset_bytes(align64(prefill_m * (cfg.gdn_num_v_heads as usize) * 2));
    let gdn_out = gdn_b.offset_bytes(align64(prefill_m * (cfg.gdn_num_v_heads as usize) * 2));

    let qkv = attn_proj.offset_bytes(align64(prefill_m * hidden * 2));
    let q_rot = qkv.offset_bytes(align64(prefill_m * (cfg.qkv_dim() as usize) * 2));
    let attn_gate = q_rot.offset_bytes(align64(prefill_m * (cfg.q_dim() as usize) * 2));
    let attn_out = attn_gate.offset_bytes(align64(prefill_m * (cfg.q_dim() as usize) * 2));
    let qsa_idx_qk_f16 = attn_out.offset_bytes(align64(prefill_m * (cfg.q_dim() as usize) * 2));

    let ws = WorkspaceSlices {
        rope_cos,
        rope_sin,
        x_hc: DevSlice::from_alloc(&arena, h_xhc)?,
        x_in: DevSlice::from_alloc(&arena, h_xin)?,
        norm: DevSlice::from_alloc(&arena, h_norm)?,
        hc_post: DevSlice::from_alloc(&arena, h_hcp)?,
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
        gqa_split_scratch: DevSlice::from_alloc(&arena, h_gqa_split)?,
        moe_pair_out: phase,
        qsa_q_idx: DevSlice::from_alloc(&arena, h_iq)?,
        qsa_k_idx_causal: DevSlice::from_alloc(&arena, h_ikc)?,
        qsa_scores: DevSlice::from_alloc(&arena, h_isc)?,
        qsa_indices: DevSlice::from_alloc(&arena, h_iidx)?,
        qsa_count: DevSlice::from_alloc(&arena, h_icnt)?,
        shared_mid: DevSlice::from_alloc(&arena, h_smid)?,
        shared_out: DevSlice::from_alloc(&arena, h_sout)?,
        shared_hc_post: DevSlice::from_alloc(&arena, h_shpost)?,
        moe_mid: DevSlice::from_alloc(&arena, h_mmid)?,
        moe_out: DevSlice::from_alloc(&arena, h_mout)?,
        y_cpu: DevSlice::from_alloc(&arena, h_ycpu)?,
        router_logits: DevSlice::from_alloc(&arena, h_rlogits)?,
        routed_pack: DevSlice::from_alloc(&arena, h_rpack)?,
        hot_pack: DevSlice::from_alloc(&arena, h_hpack)?,
        logits_f32: DevSlice::from_alloc(&arena, h_logits_f32)?,
        logits_f16: DevSlice::from_alloc(&arena, h_logits_f16)?,
        out_token: DevSlice::from_alloc(&arena, h_outtok)?,
        argmax_vals: DevSlice::from_alloc(&arena, h_amv)?,
        argmax_idxs: DevSlice::from_alloc(&arena, h_ami)?,
        pcie_gu_qw: pcie_allocs.map_or(Ok(DevSlice::null()), |(a, _, _, _)| {
            DevSlice::from_alloc(&arena, a)
        })?,
        pcie_gu_sc: pcie_allocs.map_or(Ok(DevSlice::null()), |(_, b, _, _)| {
            DevSlice::from_alloc(&arena, b)
        })?,
        pcie_gu_gs: h_pcie_gu_gs
            .map(|a| DevSlice::from_alloc(&arena, a))
            .transpose()?
            .unwrap_or_default(),
        pcie_dn_qw: pcie_allocs.map_or(Ok(DevSlice::null()), |(_, _, c, _)| {
            DevSlice::from_alloc(&arena, c)
        })?,
        pcie_dn_sc: pcie_allocs.map_or(Ok(DevSlice::null()), |(_, _, _, d)| {
            DevSlice::from_alloc(&arena, d)
        })?,
        pcie_dn_gs: h_pcie_dn_gs
            .map(|a| DevSlice::from_alloc(&arena, a))
            .transpose()?
            .unwrap_or_default(),
        qkv_planar: h_qkv_planar
            .map(|a| DevSlice::from_alloc(&arena, a))
            .transpose()?
            .unwrap_or_default(),
    };
    Ok((arena, ws))
}
