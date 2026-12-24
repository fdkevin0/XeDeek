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
    let (vl, dev, pin) = (
        plan.vram_layout,
        |n| DeviceBuffer::alloc_aligned(ctx, n),
        |n| PinnedHostBuffer::alloc_aligned(ctx, n),
    );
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
    let mut pt_stage = pin(pt_b.len())?;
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
        let up_i32 = |l: &mut ImmediateList, v: &[i32]| upload_buf(ctx, l, bytemuck::cast_slice(v));
        let mut hsks = Vec::with_capacity(slots);
        for _ in 0..slots {
            let (cold_pool, d_host_page_table, d_read_page_table) =
                if max_ctx > nvme_th && hl.num_kv_layers > 0 {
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
                    let mib = (pool.window_pages() * hl.num_kv_layers * 2 * (pkb + psb)) as f64
                        / 1_048_576.0;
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
            hsks.push(Some(QsaHostSparseKv {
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
            }));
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

/// Reserves, materializes, and populates `workspace_arena` (including precomputed Partial RoPE).
pub(crate) fn alloc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    dims: (usize, usize, usize, usize),
    ep: [usize; 4],
    flags: (bool, bool, bool),
) -> Result<(DeviceArena, WorkspaceSlices), EngineError> {
    let ((max_ctx, dhc_lr, dhc_upk, cap), (need_planar, gn, dn)) = (dims, flags);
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
    let gqa_b = xedeek_l0::AttnKernels::gqa_decode_256_split_scratch_bytes(
        MAX_VERIFY_M,
        cfg.num_attention_heads as usize,
    );
    let (rp, m16) = (max_ctx * half_rot * 4, m * 16);
    let (mm, rl, sm) = (
        m * top_k * (cfg.moe_intermediate_size as usize) * 2,
        m * (cfg.num_experts as usize) * 4,
        m * sh_i * 2,
    );
    let (iq, ik, isc, ii, ic) = (
        MAX_VERIFY_M * 2048,
        MAX_VERIFY_M * 512,
        MAX_VERIFY_M * max_blk * 4,
        MAX_VERIFY_M * qsa_b * 4,
        MAX_VERIFY_M * 4,
    );
    let (rpk, hpk, am) = (
        std::mem::size_of::<RoutedPack>(),
        std::mem::size_of::<DispatchPack>(),
        2048,
    );
    let hp = cap >= 2;
    let opt_sz = |c: bool, n: usize| if c { n } else { 0 };
    let (mut a, w) = FlashNextWsSlices::allocate(
        ctx,
        DeviceArena::for_device(ctx),
        FlashNextWsSpec {
            rope_cos: rp,
            rope_sin: rp,
            x_hc: hc_b,
            x_in: h_b,
            norm: h_b,
            hc_post: m16,
            phase: phase_b,
            gqa_split_scratch: gqa_b,
            qsa_q_idx: iq,
            qsa_k_idx_causal: ik,
            qsa_scores: isc,
            qsa_indices: ii,
            qsa_count: ic,
            shared_mid: sm,
            shared_out: h_b,
            shared_hc_post: m16,
            moe_mid: mm,
            moe_out: h_b,
            y_cpu: h_b,
            router_logits: rl,
            routed_pack: rpk,
            hot_pack: hpk,
            out_token: MAX_VERIFY_M * 4,
            argmax_vals: am,
            argmax_idxs: am,
            pcie_gu_qw: opt_sz(hp, cap * ep[0]),
            pcie_gu_sc: opt_sz(hp, cap * ep[1]),
            pcie_gu_gs: opt_sz(hp && gn, cap * 8),
            pcie_dn_qw: opt_sz(hp, cap * ep[2]),
            pcie_dn_sc: opt_sz(hp, cap * ep[3]),
            pcie_dn_gs: opt_sz(hp && dn, cap * 4),
            qkv_planar: opt_sz(need_planar, qkv_b),
        },
    )?;
    let (cos_b, sin_b) = build_rope_cos_sin_f32(max_ctx, half_rot * 2, cfg.rope_theta, None);
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut a, list, ring, w.rope_cos, &cos_b)?;
        upload_bytes_arena(&mut a, list, ring, w.rope_sin, &sin_b)
    })?;

    let [ple_emb, ple_key, ple_val] = phase_slices(w.phase, [h_b, hc_b, 0]);
    let [hc_normed, hc_mid, hc_mid_pad, hc_gate] =
        phase_slices(w.phase, [hc_b, m * lr * 2, m * upk * 2, 0]);
    let [attn_proj, gdn_qkv, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_out] =
        phase_slices(w.phase, [h_b, gqkv_b, gqkv_b, gv_b, gvh_b, gvh_b, 0]);
    let [_, qkv, q_rot, attn_gate, attn_out, qsa_idx_qk_f16] =
        phase_slices(w.phase, [h_b, qkv_b, q_b, q_b, q_b, 0]);
    let [logits_f32, logits_f16] = phase_slices(w.phase, [lf32, 0]);
    let ws = WorkspaceSlices {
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
    };
    Ok((a, ws))
}
