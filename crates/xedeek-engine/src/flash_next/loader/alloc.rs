//! Paged KV cache, host-pinned sparse KV mirror, and aliased device workspace allocation.

use std::path::Path;

use xedeek_core::{build_rope_cos_sin_f32, ModelConfig};
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{upload_buf, upload_bytes_arena, with_upload_ring};
use crate::flash_next::model_config_types::{FlashNextLoadOptions, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::model_types::{
    align64, BatchDecodeScratch, DevSlice, FlashNextKvPool, QsaHostSparseKv, QsaLayerKvBuffers,
    WorkspaceSlices,
};
use crate::flash_next::moe_packs::{DispatchPack, RoutedPack, GPU_VERIFY_TOPK};
use crate::flash_next::prep::budget::{
    host_sparse_kv_vram_cap_for_layers, MAX_VERIFY_M, PREFILL_CHUNK_M,
};
use crate::flash_next::prep::kv_paged::{HostSparseKvPlan, KvSlotAllocator, KV_PAGE_TOKENS};
use crate::flash_next::prep::qsa_cold_pool::{
    QsaColdBlockPool, QsaColdPoolConfig, DEFAULT_QSA_COLD_WINDOW_PAGES,
    DEFAULT_QSA_COLD_WRITE_RING_PAGES, DEFAULT_QSA_NVME_THRESHOLD_TOKENS,
};
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::workspace_layout::{define_arena_workspace, ArenaLayout};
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
    pub(crate) batch_scratch: Option<BatchDecodeScratch>,
}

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

/// Allocates paged VRAM KV cache and optional host-pinned sparse KV mirror for `num_kv_layers`.
pub(crate) fn alloc_kv_buffers(
    cfg: &ModelConfig,
    num_kv_layers: usize,
    ctx: &L0Context,
    list: &mut ImmediateList,
    max_ctx: usize,
    spill_root: &Path,
    opts: &FlashNextLoadOptions,
) -> Result<AllocatedKvBuffers, EngineError> {
    let slots = opts.max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let host_sparse = max_ctx > host_sparse_kv_vram_cap_for_layers(num_kv_layers);
    let plan = HostSparseKvPlan::plan_with_layers(cfg, num_kv_layers, max_ctx, host_sparse)?;
    let (vl, dev) = (plan.vram_layout, |n| DeviceBuffer::alloc_aligned(ctx, n));
    let (db, sb) = (
        vl.data_bytes_per_layer * slots,
        vl.scale_elems_per_layer * 2 * slots,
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
    let mut pts = Vec::with_capacity(slots);
    for _ in 0..slots {
        let mut pt = dev(vl.page_table_bytes)?;
        list.copy_h2d(&mut pt, &pt_stage, pt_b.len(), None, &[])?;
        pts.push(pt);
    }
    let (extra_kv_page_tables, d_kv_page_table) =
        (pts.split_off(1), pts.pop().expect("slots >= 1"));
    let kv_alloc = KvSlotAllocator::new(vl.max_pages)?;
    let kv_pool = (slots > 1)
        .then(|| FlashNextKvPool::new(ctx, vl.max_pages * slots, vl.max_pages, slots))
        .transpose()?;

    let (host_sparse_kv, extra_host_sparse_kv) = if plan.host_sparse_kv {
        let mut hsks = Vec::with_capacity(slots);
        for _ in 0..slots {
            hsks.push(Some(alloc_host_sparse_kv_slot(
                cfg,
                ctx,
                list,
                &plan,
                (max_ctx, spill_root, opts),
            )?));
        }
        let extra = hsks.split_off(1);
        (hsks.pop().flatten(), extra)
    } else {
        list.synchronize()?;
        (None, Vec::new())
    };
    let batch_scratch = (slots > 1)
        .then(|| BatchDecodeScratch::alloc(ctx, slots * GPU_VERIFY_TOPK * 4))
        .transpose()?;
    Ok(AllocatedKvBuffers {
        kv_layers,
        d_kv_page_table,
        extra_kv_page_tables,
        vram_cap_tokens: plan.vram_cap_tokens,
        host_sparse_kv,
        extra_host_sparse_kv,
        kv_alloc,
        kv_pool,
        batch_scratch,
    })
}

fn phase_slices<const N: usize>(base: DevSlice, sizes: [usize; N]) -> [DevSlice; N] {
    let (mut out, mut off) = ([base; N], 0usize);
    for (dst, sz) in out.iter_mut().zip(sizes) {
        *dst = base.offset_bytes(off);
        off += align64(sz);
    }
    out
}

define_arena_workspace! {
    /// Named GPU workspace slices for `flash_next` (exact Pass-1 reservation order).
    struct FlashNextWsSlices {
        spec: FlashNextWsSpec,
        plan: FlashNextWsPlan,
        fields: {
            rope_cos,
            rope_sin,
            x_hc,
            x_in,
            norm,
            hc_post,
            phase,
            gqa_split_scratch,
            qsa_q_idx,
            qsa_k_idx_causal,
            qsa_scores,
            qsa_indices,
            qsa_count,
            shared_mid,
            shared_out,
            shared_hc_post,
            moe_mid,
            moe_out,
            y_cpu,
            router_logits,
            routed_pack,
            hot_pack,
            out_token,
            argmax_vals,
            argmax_idxs,
            pcie_gu_qw,
            pcie_gu_sc,
            pcie_gu_gs,
            pcie_dn_qw,
            pcie_dn_sc,
            pcie_dn_gs,
            qkv_planar,
        }
    }
}

struct WorkspacePhaseSizes {
    half_rot: usize,
    m: usize,
    lr: usize,
    upk: usize,
    h_b: usize,
    hc_b: usize,
    gqkv_b: usize,
    gv_b: usize,
    gvh_b: usize,
    qkv_b: usize,
    q_b: usize,
    lf32: usize,
    phase_b: usize,
    qsa_b: usize,
    max_blk: usize,
    sh_i: usize,
}

fn compute_workspace_phase_sizes(
    cfg: &ModelConfig,
    (max_ctx, dhc_lr, dhc_upk): (usize, usize, usize),
) -> WorkspacePhaseSizes {
    let nz = |v: u32, d: usize| if v > 0 { v as usize } else { d };
    let (h, top_k, m, vocab) = (
        cfg.hidden_size as usize,
        cfg.num_experts_per_tok as usize,
        PREFILL_CHUNK_M,
        cfg.active_lm_head_vocab as usize,
    );
    let (half_rot, qsa_b) = (
        nz(cfg.partial_rotary_dim, cfg.head_dim as usize) / 2,
        nz(cfg.qsa_budget, 2048),
    );
    let max_blk = if cfg.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.qsa_compress as usize).max(1)
    } else {
        1
    };
    let idx_d = if cfg.qsa_indexer_heads > 0 {
        ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize
    } else {
        128
    };
    let (sh_i, lr, upk) = (nz(cfg.shared_inter, 128), dhc_lr.max(1), dhc_upk.max(128));
    let (gqkv_b, gv_b, gvh_b) = (
        m * (cfg.gdn_qkv_dim() as usize) * 2,
        m * (cfg.gdn_v_dim() as usize) * 2,
        m * (cfg.gdn_num_v_heads as usize) * 2,
    );
    let (h_b, hc_b, qkv_b, q_b) = (
        m * h * 2,
        m * 4 * h * 2,
        m * (cfg.qkv_dim() as usize) * 2,
        m * (cfg.q_dim() as usize) * 2,
    );
    // LM projection follows the final mixer, so logits can reuse layer scratch.
    let lf32 = MAX_VERIFY_M * vocab * 4;
    let phase_b = (3 * align64(h_b) + 2 * align64(hc_b))
        .max(2 * align64(hc_b) + align64(m * lr * 2) + align64(m * upk * 2))
        .max(align64(h_b) + 2 * align64(gqkv_b) + 2 * align64(gv_b) + 2 * align64(gvh_b))
        .max(align64(h_b) + align64(qkv_b) + 3 * align64(q_b) + align64(m * idx_d * 2))
        .max(align64(m * top_k * h * 4))
        .max(align64(lf32) + align64(MAX_VERIFY_M * vocab * 2));
    WorkspacePhaseSizes {
        half_rot,
        m,
        lr,
        upk,
        h_b,
        hc_b,
        gqkv_b,
        gv_b,
        gvh_b,
        qkv_b,
        q_b,
        lf32,
        phase_b,
        qsa_b,
        max_blk,
        sh_i,
    }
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

fn build_workspace_spec(
    cfg: &ModelConfig,
    ws_cfg: WorkspaceAllocConfig,
) -> (FlashNextWsSpec, WorkspacePhaseSizes) {
    let s =
        compute_workspace_phase_sizes(cfg, (ws_cfg.max_ctx, ws_cfg.dhc_lowrank, ws_cfg.dhc_up_k));
    let top_k = cfg.num_experts_per_tok as usize;
    let gqa_b = xedeek_l0::AttnKernels::gqa_decode_256_split_scratch_bytes(
        MAX_VERIFY_M,
        cfg.num_attention_heads as usize,
    );
    let (rp, m16) = (ws_cfg.max_ctx * s.half_rot * 4, s.m * 16);
    let cap = ws_cfg.pcie_miss_cap;
    let ep = ws_cfg.expert_bytes;
    let hp = cap >= 2;
    let opt_sz = |c: bool, n: usize| if c { n } else { 0 };
    let spec = FlashNextWsSpec {
        rope_cos: rp,
        rope_sin: rp,
        x_hc: s.hc_b,
        x_in: s.h_b,
        norm: s.h_b,
        hc_post: m16,
        phase: s.phase_b,
        gqa_split_scratch: gqa_b,
        qsa_q_idx: MAX_VERIFY_M * 2048,
        qsa_k_idx_causal: MAX_VERIFY_M * 512,
        qsa_scores: MAX_VERIFY_M * s.max_blk * 4,
        qsa_indices: MAX_VERIFY_M * s.qsa_b * 4,
        qsa_count: MAX_VERIFY_M * 4,
        shared_mid: s.m * s.sh_i * 2,
        shared_out: s.h_b,
        shared_hc_post: m16,
        moe_mid: s.m * top_k * (cfg.moe_intermediate_size as usize) * 2,
        moe_out: s.h_b,
        y_cpu: s.h_b,
        router_logits: s.m * (cfg.num_experts as usize) * 4,
        routed_pack: std::mem::size_of::<RoutedPack>(),
        hot_pack: std::mem::size_of::<DispatchPack>(),
        out_token: MAX_VERIFY_M * 4,
        argmax_vals: 2048,
        argmax_idxs: 2048,
        pcie_gu_qw: opt_sz(hp, cap * ep[0]),
        pcie_gu_sc: opt_sz(hp, cap * ep[1]),
        pcie_gu_gs: opt_sz(hp && ws_cfg.nvfp4_gu, cap * 8),
        pcie_dn_qw: opt_sz(hp, cap * ep[2]),
        pcie_dn_sc: opt_sz(hp, cap * ep[3]),
        pcie_dn_gs: opt_sz(hp && ws_cfg.nvfp4_dn, cap * 4),
        qkv_planar: opt_sz(ws_cfg.need_qkv_planar, s.qkv_b),
    };
    (spec, s)
}

fn assemble_workspace_slices(w: &FlashNextWsSlices, s: &WorkspacePhaseSizes) -> WorkspaceSlices {
    let [ple_emb, ple_key, ple_val] = phase_slices(w.phase, [s.h_b, s.hc_b, 0]);
    let [hc_normed, hc_mid, hc_mid_pad, hc_gate] =
        phase_slices(w.phase, [s.hc_b, s.m * s.lr * 2, s.m * s.upk * 2, 0]);
    let [attn_proj, gdn_qkv, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_out] = phase_slices(
        w.phase,
        [s.h_b, s.gqkv_b, s.gqkv_b, s.gv_b, s.gvh_b, s.gvh_b, 0],
    );
    let [_, qkv, q_rot, attn_gate, attn_out, qsa_idx_qk_f16] =
        phase_slices(w.phase, [s.h_b, s.qkv_b, s.q_b, s.q_b, s.q_b, 0]);
    let [logits_f32, logits_f16] = phase_slices(w.phase, [s.lf32, 0]);
    WorkspaceSlices {
        rope_cos: w.rope_cos,
        rope_sin: w.rope_sin,
        x_hc: w.x_hc,
        x_in: w.x_in,
        norm: w.norm,
        hc_post: w.hc_post,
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
        gqa_split_scratch: w.gqa_split_scratch,
        moe_pair_out: w.phase,
        qsa_q_idx: w.qsa_q_idx,
        qsa_k_idx_causal: w.qsa_k_idx_causal,
        qsa_scores: w.qsa_scores,
        qsa_indices: w.qsa_indices,
        qsa_count: w.qsa_count,
        shared_mid: w.shared_mid,
        shared_out: w.shared_out,
        shared_hc_post: w.shared_hc_post,
        moe_mid: w.moe_mid,
        moe_out: w.moe_out,
        y_cpu: w.y_cpu,
        router_logits: w.router_logits,
        routed_pack: w.routed_pack,
        hot_pack: w.hot_pack,
        logits_f32,
        logits_f16,
        out_token: w.out_token,
        argmax_vals: w.argmax_vals,
        argmax_idxs: w.argmax_idxs,
        pcie_gu_qw: w.pcie_gu_qw,
        pcie_gu_sc: w.pcie_gu_sc,
        pcie_gu_gs: w.pcie_gu_gs,
        pcie_dn_qw: w.pcie_dn_qw,
        pcie_dn_sc: w.pcie_dn_sc,
        pcie_dn_gs: w.pcie_dn_gs,
        qkv_planar: w.qkv_planar,
    }
}

/// Reserves, materializes, and populates `workspace_arena` (including precomputed Partial RoPE).
pub(crate) fn alloc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    ws_cfg: WorkspaceAllocConfig,
) -> Result<(DeviceArena, WorkspaceSlices), EngineError> {
    let (spec, sizes) = build_workspace_spec(cfg, ws_cfg);
    let (mut a, w) = FlashNextWsSlices::allocate(ctx, DeviceArena::for_device(ctx), spec)?;
    let (cos_b, sin_b) =
        build_rope_cos_sin_f32(ws_cfg.max_ctx, sizes.half_rot * 2, cfg.rope_theta, None);
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut a, list, ring, w.rope_cos, &cos_b)?;
        upload_bytes_arena(&mut a, list, ring, w.rope_sin, &sin_b)
    })?;
    let ws = assemble_workspace_slices(&w, &sizes);
    Ok((a, ws))
}
