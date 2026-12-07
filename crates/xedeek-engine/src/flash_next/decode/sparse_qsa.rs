//! Native `> qsa_vram_cap_tokens` zero-sync USM sparse QSA execution and straddle migration helpers.

use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::kernels::{
    gqa_usm_sparse_decode_256, qsa_indexer_prep_qk_batched, qsa_indexer_score_topk_batched,
    QsaIndexerLaunchParams,
};
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel, QsaHostSparseKv};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::runtime_ops::pinned_addr;
use crate::EngineError;

use super::sparse_qsa_nvme::{
    dispatch_nvme_sliding_window_row_slot, dispatch_nvme_streamed_sparse_decode,
    gather_host_kv_for_layer, kv_page_byte_strides, upload_vram_prefix_from_cold_pool,
};

#[inline]
pub(crate) fn sparse_budget_for(model: &LoadedModel) -> usize {
    let qsa_budget = if model.config.qsa_budget > 0 {
        model.config.qsa_budget as usize
    } else {
        2048
    };
    qsa_budget.min(model.qsa_vram_cap_tokens).max(1)
}

/// Copies newly written dense VRAM KV pages `[pos_start..pos_start + m_dense)` to host DDR5 on straddle batches.
pub(crate) fn mirror_vram_kv_pages_to_host(
    model: &mut LoadedModel,
    qi: usize,
    pos_start: usize,
    m_dense: usize,
) -> Result<(), EngineError> {
    if m_dense == 0 {
        return Ok(());
    }
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);
    let p0 = pos_start / KV_PAGE_TOKENS;
    let p1 = (pos_start + m_dense - 1) / KV_PAGE_TOKENS;
    if model
        .host_sparse_kv
        .as_ref()
        .is_some_and(QsaHostSparseKv::is_nvme_streaming)
    {
        if model
            .host_sparse_kv
            .as_ref()
            .and_then(|h| h.cold_pool.as_ref())
            .is_some_and(|p| p.needs_sync_before_write(pos_start, m_dense))
        {
            model.runtime.synchronize_active()?;
        }
        if let Some(hsk) = model.host_sparse_kv.as_mut() {
            hsk.prepare_cold_write_range(pos_start, m_dense)?;
        }
        let write_ring = model
            .host_sparse_kv
            .as_ref()
            .and_then(|h| h.cold_pool.as_ref())
            .map_or(
                1,
                crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool::write_ring_pages,
            );
        let list = model.runtime.compute()?;
        let kv = &model.kv_layers[qi];
        let hsk = model
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        for p in p0..=p1 {
            let slot = p % write_ring;
            list.copy_d2h_at(
                &mut hsk.host_k_pages[qi],
                slot * page_k_b,
                &kv.k_pages,
                p * page_k_b,
                page_k_b,
                None,
                &[],
            )?;
            list.copy_d2h_at(
                &mut hsk.host_v_pages[qi],
                slot * page_k_b,
                &kv.v_pages,
                p * page_k_b,
                page_k_b,
                None,
                &[],
            )?;
            list.copy_d2h_at(
                &mut hsk.host_k_scales[qi],
                slot * page_s_b,
                &kv.k_scales,
                p * page_s_b,
                page_s_b,
                None,
                &[],
            )?;
            list.copy_d2h_at(
                &mut hsk.host_v_scales[qi],
                slot * page_s_b,
                &kv.v_scales,
                p * page_s_b,
                page_s_b,
                None,
                &[],
            )?;
        }
        return Ok(());
    }
    let np = p1 - p0 + 1;
    let k_bytes = np * page_k_b;
    let s_bytes = np * page_s_b;
    let list = model.runtime.compute()?;
    let kv = &model.kv_layers[qi];
    let hsk = model
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    list.copy_d2h_at(
        &mut hsk.host_k_pages[qi],
        p0 * page_k_b,
        &kv.k_pages,
        p0 * page_k_b,
        k_bytes,
        None,
        &[],
    )?;
    list.copy_d2h_at(
        &mut hsk.host_v_pages[qi],
        p0 * page_k_b,
        &kv.v_pages,
        p0 * page_k_b,
        k_bytes,
        None,
        &[],
    )?;
    list.copy_d2h_at(
        &mut hsk.host_k_scales[qi],
        p0 * page_s_b,
        &kv.k_scales,
        p0 * page_s_b,
        s_bytes,
        None,
        &[],
    )?;
    list.copy_d2h_at(
        &mut hsk.host_v_scales[qi],
        p0 * page_s_b,
        &kv.v_scales,
        p0 * page_s_b,
        s_bytes,
        None,
        &[],
    )?;
    Ok(())
}

/// Restores lower VRAM staging pages from host KV on straddle rollback (`valid_end <= qsa_vram_cap_tokens`)
/// and resets `migrated = false` + slot caches.
pub(crate) fn restore_vram_kv_prefix_from_host(
    model: &mut LoadedModel,
    valid_end: usize,
) -> Result<(), EngineError> {
    let Some(hsk) = model.host_sparse_kv.as_ref() else {
        return Ok(());
    };
    let max_restore_pages = if hsk
        .slot_caches
        .first()
        .is_none_or(|sc| sc.max_cached_pos() < 0)
    {
        model.kv_alloc.max_pages()
    } else {
        sparse_budget_for(model).div_ceil(KV_PAGE_TOKENS)
    };
    let valid_pages = valid_end.div_ceil(KV_PAGE_TOKENS);
    let restore_pages = valid_pages.min(max_restore_pages);
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);

    if restore_pages > 0 {
        let is_nvme_streaming = model
            .host_sparse_kv
            .as_ref()
            .is_some_and(QsaHostSparseKv::is_nvme_streaming);
        if is_nvme_streaming {
            let n_kv = model.kv_layers.len();
            for qi in 0..n_kv {
                upload_vram_prefix_from_cold_pool(model, qi, restore_pages)?;
            }
        } else {
            let k_bytes = restore_pages * page_k_b;
            let s_bytes = restore_pages * page_s_b;
            let list = model.runtime.compute()?;
            let hsk = model
                .host_sparse_kv
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            if hsk.host_k_pages.len() == model.kv_layers.len() {
                for (qi, kv) in model.kv_layers.iter_mut().enumerate() {
                    list.copy_h2d_at(
                        &mut kv.k_pages,
                        0,
                        &hsk.host_k_pages[qi],
                        0,
                        k_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_h2d_at(
                        &mut kv.v_pages,
                        0,
                        &hsk.host_v_pages[qi],
                        0,
                        k_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_h2d_at(
                        &mut kv.k_scales,
                        0,
                        &hsk.host_k_scales[qi],
                        0,
                        s_bytes,
                        None,
                        &[],
                    )?;
                    list.copy_h2d_at(
                        &mut kv.v_scales,
                        0,
                        &hsk.host_v_scales[qi],
                        0,
                        s_bytes,
                        None,
                        &[],
                    )?;
                }
            }
        }
    }

    if let Some(hsk) = model.host_sparse_kv.as_mut() {
        for sc in &mut hsk.slot_caches {
            sc.reset();
        }
        if let Some(ref mut pool) = hsk.cold_pool {
            pool.invalidate_from_pos(valid_end);
        }
        hsk.migrated = false;
    }
    Ok(())
}

/// Stages `<= sparse_budget` selected tokens from host DDR5 into lower VRAM pages `[0..stage_pages)` for `m > 8` prefill chunks.
pub(crate) fn stage_host_sparse_kv_layer(
    model: &mut LoadedModel,
    qi: usize,
    pos_start: usize,
    m: usize,
    use_indexer_indices: bool,
) -> Result<usize, EngineError> {
    let sparse_budget = sparse_budget_for(model);
    let max_hist = sparse_budget.saturating_sub(m);
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);

    let list = model.runtime.compute()?;
    let hsk = model
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;

    if use_indexer_indices {
        model.ev_qsa_sync.reset()?;
        model.ws.qsa_count.copy_d2h(
            &model.workspace_arena,
            list,
            &mut hsk.h_qsa_count,
            0,
            4,
            None,
            &[],
        )?;
        model.ws.qsa_indices.copy_d2h(
            &model.workspace_arena,
            list,
            &mut hsk.h_qsa_indices,
            0,
            sparse_budget * 4,
            Some(&model.ev_qsa_sync),
            &[],
        )?;
    } else {
        model.ev_qsa_sync.reset()?;
        list.barrier(Some(&model.ev_qsa_sync), &[])?;
    }
    model
        .ev_qsa_sync
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;

    hsk.slot_caches[qi].reset();
    hsk.qsa_sel_scratch.clear();
    if use_indexer_indices {
        let raw_cnt_bytes: [u8; 4] = hsk.h_qsa_count.as_bytes()[..4]
            .try_into()
            .map_err(|_| EngineError::SparseSlotCache("short h_qsa_count read"))?;
        let raw_n = i32::from_le_bytes(raw_cnt_bytes).clamp(0, sparse_budget as i32) as usize;
        let idx_slice: &[i32] =
            bytemuck::try_cast_slice(&hsk.h_qsa_indices.as_bytes()[..raw_n * 4])
                .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
        for &idx in idx_slice {
            if hsk.qsa_sel_scratch.len() >= max_hist {
                break;
            }
            if idx >= 0 && (idx as usize) < pos_start {
                hsk.qsa_sel_scratch.push(idx);
            }
        }
    } else {
        let hist_begin = pos_start.saturating_sub(max_hist);
        for p in hist_begin..pos_start {
            hsk.qsa_sel_scratch.push(p as i32);
        }
    }
    let n_base = hsk.qsa_sel_scratch.len();
    for t in 0..m {
        hsk.qsa_sel_scratch.push((pos_start + t) as i32);
    }
    let n_total = hsk.qsa_sel_scratch.len();
    gather_host_kv_for_layer(hsk, qi, n_kvh, hd)?;

    let n_pages = n_total.div_ceil(KV_PAGE_TOKENS);
    let k_bytes = n_pages * page_k_b;
    let s_bytes = n_pages * page_s_b;
    let kv = &mut model.kv_layers[qi];
    list.copy_h2d_at(
        &mut kv.k_pages,
        0,
        &hsk.stage_k_pages,
        0,
        k_bytes,
        None,
        &[],
    )?;
    list.copy_h2d_at(
        &mut kv.v_pages,
        0,
        &hsk.stage_v_pages,
        0,
        k_bytes,
        None,
        &[],
    )?;
    list.copy_h2d_at(
        &mut kv.k_scales,
        0,
        &hsk.stage_k_scales,
        0,
        s_bytes,
        None,
        &[],
    )?;
    list.copy_h2d_at(
        &mut kv.v_scales,
        0,
        &hsk.stage_v_scales,
        0,
        s_bytes,
        None,
        &[],
    )?;
    Ok(n_base)
}

/// Runs zero-sync in-VRAM Sparse QSA (`!host_migrated && pos_start >= sparse_budget`) for `m` rows.
///
/// Executes `qknorm_prope_kvwrite`, batched causal indexer `prep_qk` + `score_topk`,
/// and gather-free `gqa_sparse_decode_256` 100% on GPU with zero host round-trips.
pub(crate) fn run_in_vram_sparse_qsa(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    m: usize,
    has_gate: bool,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    let qi = dl.qsa_idx as usize;
    let sparse_budget = sparse_budget_for(model);
    let compress = model.config.qsa_compress.max(1) as i32;
    let max_blocks = model.max_ctx.div_ceil(compress as usize).max(1) as i32;
    let n_heads = model.config.num_attention_heads as i32;
    let n_kv = model.config.num_key_value_heads as i32;
    let eps = model.config.rms_norm_eps;
    let kv = &model.kv_layers[qi];
    let (kp, ks, vp, vs, pt) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
        model.d_kv_page_table.device_addr(),
    );
    let (rope_cos, rope_sin) = model.rope_addrs();
    let list = model.runtime.compute()?;
    xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
        list,
        model.ws.qkv.addr,
        dl.q_norm.opt_addr(),
        dl.k_norm.opt_addr(),
        rope_cos,
        rope_sin,
        model.ws.q_rot.addr,
        kp,
        ks,
        vp,
        vs,
        pt,
        m as i32,
        pos_start as i32,
        None,
        n_heads,
        n_kv,
        eps,
        None,
        &[],
    )?;
    qsa_indexer_prep_qk_batched(
        &model.catalog,
        list,
        idx_qk_src,
        dl.idx_q_norm.opt_addr(),
        dl.idx_k_norm.opt_addr(),
        Some(model.ws.qsa_q_idx.addr),
        dl.qsa_k_idx_cache.opt_addr(),
        Some(model.ws.qsa_k_idx_causal.addr),
        m as i32,
        pos_start as i32,
        None,
        compress,
        eps,
    )?;
    qsa_indexer_score_topk_batched(
        &model.catalog,
        list,
        model.ws.qsa_q_idx.addr,
        dl.qsa_k_idx_cache.addr,
        Some(model.ws.qsa_k_idx_causal.addr),
        dl.idx_wt.opt_addr(),
        model.ws.qsa_scores.addr,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        m as i32,
        max_blocks,
        sparse_budget as i32,
        pos_start as i32,
        None,
        QsaIndexerLaunchParams {
            compress,
            budget: sparse_budget as i32,
            ..Default::default()
        },
    )?;
    xedeek_l0::AttnKernels::new(&model.catalog).gqa_sparse_decode_256(
        list,
        model.ws.q_rot.addr,
        has_gate.then_some(model.ws.attn_gate.addr),
        kp,
        ks,
        vp,
        vs,
        pt,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        sparse_budget as i32,
        model.ws.attn_out.addr,
        m as i32,
        n_heads,
        n_kv,
        gate_type,
        None,
        &[],
    )?;
    Ok(())
}

/// Runs zero-sync USM host-sparse QSA attention for `m - m_dense` rows (`1 <= m - m_dense <= 8`) when `hsk.migrated` is true.
///
/// Writes `[pos_start + m_dense .. pos_start + m)` KV tokens to host-pinned USM pages,
/// runs batched causal indexer `prep_qk` + `score_topk` on GPU (`ZERO ev_qsa_sync.wait()`),
/// and dispatches `gqa_usm_sparse_decode_256` reading `[0..vram_cap)` directly from GDDR6
/// and `[vram_cap..N)` directly from GPU-mapped Host USM (`ZERO CPU gather/scatter/H2D`).
pub(crate) fn run_host_sparse_qsa_rows(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    m: usize,
    m_dense: usize,
) -> Result<(), EngineError> {
    let m_sparse = m.saturating_sub(m_dense);
    if m_sparse == 0 {
        return Ok(());
    }
    if m_sparse > MAX_VERIFY_M {
        return Err(EngineError::Runtime(format!(
            "run_host_sparse_qsa_rows m_sparse={m_sparse} > MAX_VERIFY_M={MAX_VERIFY_M}"
        )));
    }

    let qi = dl.qsa_idx as usize;
    let has_indexer =
        model.config.qsa_indexer_heads > 0 && dl.idx_qk_w.addr != 0 && dl.qsa_k_idx_cache.addr != 0;
    let sparse_budget = sparse_budget_for(model);
    let qkv_dim = model.config.qkv_dim() as usize;
    let q_dim = model.config.q_dim() as usize;
    let n_heads = model.config.num_attention_heads as i32;
    let n_kv = model.config.num_key_value_heads as i32;
    let eps = model.config.rms_norm_eps;
    let compress = model.config.qsa_compress as i32;
    let idx_qk_dim = if has_indexer {
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize
    } else {
        0
    };
    let gate_type = model.config.attn_gate_type;
    let has_gate = dl.gate_w.addr != 0 && gate_type != xedeek_l0::AttnGateType::None;
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);
    let ctx = model.runtime.context().clone();

    let (rope_cos, rope_sin) = model.rope_addrs();
    let list = model.runtime.compute()?;
    let (kp_h, ks_h, vp_h, vs_h, pt_h) = {
        let hsk = model
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        (
            pinned_addr(&hsk.host_k_pages[qi]),
            pinned_addr(&hsk.host_k_scales[qi]),
            pinned_addr(&hsk.host_v_pages[qi]),
            pinned_addr(&hsk.host_v_scales[qi]),
            hsk.d_host_page_table.device_addr(),
        )
    };

    // 1. Write new KV tokens [pos_start + m_dense .. pos_start + m) into host-pinned USM KV pages.
    xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
        list,
        model.ws.qkv.offset_bytes(m_dense * qkv_dim * 2).addr,
        dl.q_norm.opt_addr(),
        dl.k_norm.opt_addr(),
        rope_cos,
        rope_sin,
        model.ws.q_rot.offset_bytes(m_dense * q_dim * 2).addr,
        kp_h,
        ks_h,
        vp_h,
        vs_h,
        pt_h,
        m_sparse as i32,
        (pos_start + m_dense) as i32,
        None,
        n_heads,
        n_kv,
        eps,
        None,
        &[],
    )?;

    // 2. Keep [0..qsa_vram_cap_tokens) resident in GDDR6 VRAM without eviction; restore once if invalidated
    //    by >16K chunked prefill staging or >16K prefix-cache restore.
    let vram_prefix_tokens = model.qsa_vram_cap_tokens.min(pos_start + m_dense);
    let need_vram_restore = model.host_sparse_kv.as_ref().is_some_and(|hsk| {
        vram_prefix_tokens > hsk.slot_cache_begin
            && hsk.slot_caches[qi].slot_cap() > 0
            && hsk.slot_caches[qi].max_cached_pos() < 0
    });
    let is_nvme_streaming = model
        .host_sparse_kv
        .as_ref()
        .is_some_and(QsaHostSparseKv::is_nvme_streaming);
    if need_vram_restore {
        let n_pages = vram_prefix_tokens.div_ceil(KV_PAGE_TOKENS);
        if is_nvme_streaming {
            upload_vram_prefix_from_cold_pool(model, qi, n_pages)?;
        } else {
            let k_bytes = n_pages * page_k_b;
            let s_bytes = n_pages * page_s_b;
            let list = model.runtime.compute()?;
            let hsk = model
                .host_sparse_kv
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            let kv = &mut model.kv_layers[qi];
            list.copy_h2d_at(
                &mut kv.k_pages,
                0,
                &hsk.host_k_pages[qi],
                0,
                k_bytes,
                None,
                &[],
            )?;
            list.copy_h2d_at(
                &mut kv.v_pages,
                0,
                &hsk.host_v_pages[qi],
                0,
                k_bytes,
                None,
                &[],
            )?;
            list.copy_h2d_at(
                &mut kv.k_scales,
                0,
                &hsk.host_k_scales[qi],
                0,
                s_bytes,
                None,
                &[],
            )?;
            list.copy_h2d_at(
                &mut kv.v_scales,
                0,
                &hsk.host_v_scales[qi],
                0,
                s_bytes,
                None,
                &[],
            )?;
        }
        if let Some(hsk) = model.host_sparse_kv.as_mut() {
            hsk.slot_caches[qi].seed_identity_prefix(vram_prefix_tokens);
        }
    }
    let effective_vram_cap = {
        let hsk = model
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        if (vram_prefix_tokens > hsk.slot_cache_begin && hsk.slot_caches[qi].slot_cap() > 0)
            || hsk.slot_caches[qi].max_cached_pos() >= 0
        {
            vram_prefix_tokens
        } else {
            0
        }
    };

    let kv = &model.kv_layers[qi];
    let (kp_v, ks_v, vp_v, vs_v, pt_v) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
        model.d_kv_page_table.device_addr(),
    );

    if has_indexer {
        let list = model.runtime.compute()?;
        // 3a. Batched causal indexer prep + score_topk on GPU.
        let max_blocks = model.max_ctx.div_ceil(compress.max(1) as usize).max(1) as i32;
        qsa_indexer_prep_qk_batched(
            &model.catalog,
            list,
            idx_qk_src + (m_dense * idx_qk_dim * 2) as u64,
            dl.idx_q_norm.opt_addr(),
            dl.idx_k_norm.opt_addr(),
            Some(model.ws.qsa_q_idx.addr),
            dl.qsa_k_idx_cache.opt_addr(),
            Some(model.ws.qsa_k_idx_causal.addr),
            m_sparse as i32,
            (pos_start + m_dense) as i32,
            None,
            compress,
            eps,
        )?;
        qsa_indexer_score_topk_batched(
            &model.catalog,
            list,
            model.ws.qsa_q_idx.addr,
            dl.qsa_k_idx_cache.addr,
            Some(model.ws.qsa_k_idx_causal.addr),
            dl.idx_wt.opt_addr(),
            model.ws.qsa_scores.addr,
            model.ws.qsa_indices.addr,
            model.ws.qsa_count.addr,
            m_sparse as i32,
            max_blocks,
            sparse_budget as i32,
            (pos_start + m_dense) as i32,
            None,
            QsaIndexerLaunchParams {
                compress,
                budget: sparse_budget as i32,
                ..Default::default()
            },
        )?;
        if is_nvme_streaming {
            return dispatch_nvme_streamed_sparse_decode(
                model,
                0,
                qi,
                m_sparse,
                sparse_budget,
                effective_vram_cap,
                model.ws.q_rot.offset_bytes(m_dense * q_dim * 2).addr,
                has_gate.then_some(model.ws.attn_gate.offset_bytes(m_dense * q_dim * 2).addr),
                model.ws.attn_out.offset_bytes(m_dense * q_dim * 2).addr,
                n_heads,
                n_kv,
                gate_type,
            );
        }
        gqa_usm_sparse_decode_256(
            &model.catalog,
            list,
            model.ws.q_rot.offset_bytes(m_dense * q_dim * 2).addr,
            has_gate.then_some(model.ws.attn_gate.offset_bytes(m_dense * q_dim * 2).addr),
            kp_v,
            ks_v,
            vp_v,
            vs_v,
            pt_v,
            effective_vram_cap as i32,
            kp_h,
            ks_h,
            vp_h,
            vs_h,
            pt_h,
            model.ws.qsa_indices.addr,
            model.ws.qsa_count.addr,
            sparse_budget as i32,
            model.ws.attn_out.offset_bytes(m_dense * q_dim * 2).addr,
            m_sparse as i32,
            n_heads,
            n_kv,
            gate_type,
        )?;
        return Ok(());
    }

    // 3b. Indexer-free sliding-window fallback (still zero CPU KV gather/scatter and zero ev_qsa_sync.wait).
    const ROW_COUNTS_ALIGNED_BYTES: usize = 64;
    let row_slot_stride = (sparse_budget + 15) & !15;
    let row_slots_bytes = m_sparse * row_slot_stride * 4;
    let upload_bytes = row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES;
    let d_scratch = model.ws.attn_proj;
    let d_scratch_cap = model.ws.q_rot.addr.saturating_sub(d_scratch.addr) as usize;
    if d_scratch_cap < upload_bytes {
        return Err(EngineError::Runtime(format!(
            "run_host_sparse_qsa_rows d_scratch_cap={d_scratch_cap} < upload_bytes={upload_bytes}"
        )));
    }
    let need_upload_realloc = model
        .host_sparse_kv
        .as_ref()
        .and_then(|h| h.h_qsa_upload_buf.as_ref())
        .is_none_or(|b| b.len() < upload_bytes);
    if need_upload_realloc {
        model.runtime.synchronize_active()?;
        let alloc_bytes = upload_bytes.max(262_144);
        let hsk = model
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        hsk.h_qsa_upload_buf = Some(PinnedHostBuffer::alloc_aligned(&ctx, alloc_bytes)?);
    }
    let pt_read = if is_nvme_streaming {
        let mut cold_pages = Vec::new();
        let max_hist = sparse_budget.saturating_sub(1);
        for s in 0..m_sparse {
            let pos_t = pos_start + m_dense + s;
            let hist_begin = pos_t.saturating_sub(max_hist);
            for p in hist_begin..=pos_t {
                if p >= effective_vram_cap {
                    cold_pages.push(p / KV_PAGE_TOKENS);
                }
            }
        }
        let hsk = model
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        if let Some(ref mut pool) = hsk.cold_pool {
            pool.ensure_layer_pages_resident(
                qi,
                &cold_pages,
                hsk.host_k_pages[qi].as_bytes_mut(),
                hsk.host_v_pages[qi].as_bytes_mut(),
                hsk.host_k_scales[qi].as_bytes_mut(),
                hsk.host_v_scales[qi].as_bytes_mut(),
            )?;
        }
        hsk.d_read_page_table
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing d_read_page_table".into()))?
            .device_addr()
    } else {
        pt_h
    };
    let list = model.runtime.compute()?;
    let hsk = model
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    let h_upload = hsk
        .h_qsa_upload_buf
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf not initialized".into()))?;
    {
        let h_sub = &mut h_upload.as_bytes_mut()[..upload_bytes];
        let (h_slots_bytes, h_counts_bytes) = h_sub.split_at_mut(row_slots_bytes);
        let h_row_slots: &mut [i32] = bytemuck::try_cast_slice_mut(h_slots_bytes)
            .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_slots"))?;
        let h_row_counts: &mut [i32] =
            bytemuck::try_cast_slice_mut(&mut h_counts_bytes[..m_sparse * 4])
                .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_counts"))?;
        let max_hist = sparse_budget.saturating_sub(1);
        for (s, row_cnt) in h_row_counts.iter_mut().enumerate().take(m_sparse) {
            let pos_t = pos_start + m_dense + s;
            let hist_begin = pos_t.saturating_sub(max_hist);
            let cnt = pos_t - hist_begin + 1;
            let dst_start = s * row_slot_stride;
            if let Some(ref pool) = hsk.cold_pool {
                let raw: Vec<i32> = (hist_begin..=pos_t).map(|p| p as i32).collect();
                pool.remap_positions_for_decode(
                    qi,
                    &raw,
                    effective_vram_cap,
                    &mut h_row_slots[dst_start..dst_start + cnt],
                )?;
            } else {
                for (j, p) in (hist_begin..=pos_t).enumerate() {
                    h_row_slots[dst_start + j] = p as i32;
                }
            }
            *row_cnt = cnt as i32;
        }
    }
    d_scratch.copy_h2d(
        &mut model.workspace_arena,
        list,
        h_upload,
        0,
        upload_bytes,
        None,
        &[],
    )?;
    let d_row_counts = d_scratch.addr + row_slots_bytes as u64;
    gqa_usm_sparse_decode_256(
        &model.catalog,
        list,
        model.ws.q_rot.offset_bytes(m_dense * q_dim * 2).addr,
        has_gate.then_some(model.ws.attn_gate.offset_bytes(m_dense * q_dim * 2).addr),
        kp_v,
        ks_v,
        vp_v,
        vs_v,
        pt_v,
        effective_vram_cap as i32,
        kp_h,
        ks_h,
        vp_h,
        vs_h,
        pt_read,
        d_scratch.addr,
        d_row_counts,
        row_slot_stride as i32,
        model.ws.attn_out.offset_bytes(m_dense * q_dim * 2).addr,
        m_sparse as i32,
        n_heads,
        n_kv,
        gate_type,
    )?;
    Ok(())
}

/// Runs `m = 1` in-VRAM sparse QSA for one row of an `M = B` batched decode on `slot`.
pub(crate) fn run_in_vram_sparse_qsa_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: crate::flash_next::model_types::DevSlice,
    pos: usize,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    let qi = dl.qsa_idx as usize;
    let sparse_budget = sparse_budget_for(model);
    let compress = model.config.qsa_compress.max(1) as i32;
    let max_blocks = model.max_ctx.div_ceil(compress as usize).max(1) as i32;
    let n_heads = model.config.num_attention_heads as i32;
    let n_kv = model.config.num_key_value_heads as i32;
    let eps = model.config.rms_norm_eps;
    let kv = &model.kv_layers[qi];
    let (kp, ks, vp, vs, pt) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
        model.kv_page_table_addr(slot),
    );
    let (rope_cos, rope_sin) = model.rope_addrs();
    let list = model.runtime.compute()?;
    xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
        list,
        qkv_addr,
        dl.q_norm.opt_addr(),
        dl.k_norm.opt_addr(),
        rope_cos,
        rope_sin,
        q_rot_addr,
        kp,
        ks,
        vp,
        vs,
        pt,
        1,
        pos as i32,
        None,
        n_heads,
        n_kv,
        eps,
        None,
        &[],
    )?;
    qsa_indexer_prep_qk_batched(
        &model.catalog,
        list,
        idx_qk_addr,
        dl.idx_q_norm.opt_addr(),
        dl.idx_k_norm.opt_addr(),
        Some(model.ws.qsa_q_idx.addr),
        k_idx_cache.opt_addr(),
        Some(model.ws.qsa_k_idx_causal.addr),
        1,
        pos as i32,
        None,
        compress,
        eps,
    )?;
    qsa_indexer_score_topk_batched(
        &model.catalog,
        list,
        model.ws.qsa_q_idx.addr,
        k_idx_cache.addr,
        Some(model.ws.qsa_k_idx_causal.addr),
        dl.idx_wt.opt_addr(),
        model.ws.qsa_scores.addr,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        1,
        max_blocks,
        sparse_budget as i32,
        pos as i32,
        None,
        QsaIndexerLaunchParams {
            compress,
            budget: sparse_budget as i32,
            ..Default::default()
        },
    )?;
    xedeek_l0::AttnKernels::new(&model.catalog).gqa_sparse_decode_256(
        list,
        q_rot_addr,
        gate_addr,
        kp,
        ks,
        vp,
        vs,
        pt,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        sparse_budget as i32,
        attn_out_addr,
        1,
        n_heads,
        n_kv,
        gate_type,
        None,
        &[],
    )?;
    Ok(())
}

/// Runs `m = 1` host-migrated USM sparse QSA for one row of an `M = B` batched decode on `slot`.
pub(crate) fn run_host_sparse_qsa_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: crate::flash_next::model_types::DevSlice,
    pos: usize,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    let qi = dl.qsa_idx as usize;
    let has_indexer =
        model.config.qsa_indexer_heads > 0 && dl.idx_qk_w.addr != 0 && k_idx_cache.addr != 0;
    let sparse_budget = sparse_budget_for(model);
    let n_heads = model.config.num_attention_heads as i32;
    let n_kv = model.config.num_key_value_heads as i32;
    let eps = model.config.rms_norm_eps;
    let compress = model.config.qsa_compress.max(1) as i32;
    let (kp_h, ks_h, vp_h, vs_h, pt_h, is_nvme_streaming) = {
        let hsk = model
            .host_sparse_kv_slot(slot)
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv for slot".into()))?;
        (
            pinned_addr(&hsk.host_k_pages[qi]),
            pinned_addr(&hsk.host_k_scales[qi]),
            pinned_addr(&hsk.host_v_pages[qi]),
            pinned_addr(&hsk.host_v_scales[qi]),
            hsk.d_host_page_table.device_addr(),
            hsk.is_nvme_streaming(),
        )
    };
    let kv = &model.kv_layers[qi];
    let (kp_v, ks_v, vp_v, vs_v, pt_v) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
        model.kv_page_table_addr(slot),
    );
    let (rope_cos, rope_sin) = model.rope_addrs();
    {
        let list = model.runtime.compute()?;
        xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
            list,
            qkv_addr,
            dl.q_norm.opt_addr(),
            dl.k_norm.opt_addr(),
            rope_cos,
            rope_sin,
            q_rot_addr,
            kp_h,
            ks_h,
            vp_h,
            vs_h,
            pt_h,
            1,
            pos as i32,
            None,
            n_heads,
            n_kv,
            eps,
            None,
            &[],
        )?;
        if !has_indexer && !is_nvme_streaming {
            // Fallback: attend directly over slot's host USM KV via dense decode.
            xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
                list,
                q_rot_addr,
                gate_addr,
                kp_h,
                ks_h,
                vp_h,
                vs_h,
                pt_h,
                attn_out_addr,
                1,
                pos as i32,
                None,
                n_heads,
                n_kv,
                gate_type,
                None,
                &[],
            )?;
            return Ok(());
        }
    }
    if !has_indexer {
        return dispatch_nvme_sliding_window_row_slot(
            model,
            slot,
            qi,
            pos,
            sparse_budget,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            n_heads,
            n_kv,
            gate_type,
        );
    }
    let max_blocks = model.max_ctx.div_ceil(compress as usize).max(1) as i32;
    {
        let list = model.runtime.compute()?;
        qsa_indexer_prep_qk_batched(
            &model.catalog,
            list,
            idx_qk_addr,
            dl.idx_q_norm.opt_addr(),
            dl.idx_k_norm.opt_addr(),
            Some(model.ws.qsa_q_idx.addr),
            k_idx_cache.opt_addr(),
            Some(model.ws.qsa_k_idx_causal.addr),
            1,
            pos as i32,
            None,
            compress,
            eps,
        )?;
        qsa_indexer_score_topk_batched(
            &model.catalog,
            list,
            model.ws.qsa_q_idx.addr,
            k_idx_cache.addr,
            Some(model.ws.qsa_k_idx_causal.addr),
            dl.idx_wt.opt_addr(),
            model.ws.qsa_scores.addr,
            model.ws.qsa_indices.addr,
            model.ws.qsa_count.addr,
            1,
            max_blocks,
            sparse_budget as i32,
            pos as i32,
            None,
            QsaIndexerLaunchParams {
                compress,
                budget: sparse_budget as i32,
                ..Default::default()
            },
        )?;
    }
    if is_nvme_streaming {
        return dispatch_nvme_streamed_sparse_decode(
            model,
            slot,
            qi,
            1,
            sparse_budget,
            0,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            n_heads,
            n_kv,
            gate_type,
        );
    }
    // Read directly from slot's host-pinned USM KV (`effective_vram_cap = 0`) so other active slots'
    // VRAM KV pages are never touched or clobbered.
    let list = model.runtime.compute()?;
    gqa_usm_sparse_decode_256(
        &model.catalog,
        list,
        q_rot_addr,
        gate_addr,
        kp_v,
        ks_v,
        vp_v,
        vs_v,
        pt_v,
        0,
        kp_h,
        ks_h,
        vp_h,
        vs_h,
        pt_h,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        sparse_budget as i32,
        attn_out_addr,
        1,
        n_heads,
        n_kv,
        gate_type,
    )?;
    Ok(())
}

/// Stages `<= sparse_budget` selected tokens from `slot`'s host DDR5 into `slot`'s VRAM pages
/// (mapping logical pages through `slot`'s physical page table when `kv_pool` is active).
pub(crate) fn stage_host_sparse_kv_layer_slot(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    pos_start: usize,
    m: usize,
    use_indexer_indices: bool,
) -> Result<usize, EngineError> {
    if slot == 0 && model.kv_pool.is_none() {
        return stage_host_sparse_kv_layer(model, qi, pos_start, m, use_indexer_indices);
    }
    let sparse_budget = sparse_budget_for(model);
    let max_hist = sparse_budget.saturating_sub(m);
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);

    {
        let list = model.runtime.compute()?;
        let hsk = if slot == 0 {
            model.host_sparse_kv.as_mut()
        } else {
            model
                .extra_host_sparse_kv
                .get_mut(slot - 1)
                .and_then(Option::as_mut)
        }
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;

        if use_indexer_indices {
            model.ev_qsa_sync.reset()?;
            model.ws.qsa_count.copy_d2h(
                &model.workspace_arena,
                list,
                &mut hsk.h_qsa_count,
                0,
                4,
                None,
                &[],
            )?;
            model.ws.qsa_indices.copy_d2h(
                &model.workspace_arena,
                list,
                &mut hsk.h_qsa_indices,
                0,
                sparse_budget * 4,
                Some(&model.ev_qsa_sync),
                &[],
            )?;
        } else {
            model.ev_qsa_sync.reset()?;
            list.barrier(Some(&model.ev_qsa_sync), &[])?;
        }
    }
    model
        .ev_qsa_sync
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;

    let (n_base, n_total) = {
        let hsk = model
            .host_sparse_kv_slot_mut(slot)
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        hsk.slot_caches[qi].reset();
        hsk.qsa_sel_scratch.clear();
        if use_indexer_indices {
            let raw_cnt_bytes: [u8; 4] = hsk.h_qsa_count.as_bytes()[..4]
                .try_into()
                .map_err(|_| EngineError::SparseSlotCache("short h_qsa_count read"))?;
            let raw_n = i32::from_le_bytes(raw_cnt_bytes).clamp(0, sparse_budget as i32) as usize;
            let idx_slice: &[i32] =
                bytemuck::try_cast_slice(&hsk.h_qsa_indices.as_bytes()[..raw_n * 4])
                    .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
            for &idx in idx_slice {
                if hsk.qsa_sel_scratch.len() >= max_hist {
                    break;
                }
                if idx >= 0 && (idx as usize) < pos_start {
                    hsk.qsa_sel_scratch.push(idx);
                }
            }
        } else {
            let hist_begin = pos_start.saturating_sub(max_hist);
            for p in hist_begin..pos_start {
                hsk.qsa_sel_scratch.push(p as i32);
            }
        }
        let n_base = hsk.qsa_sel_scratch.len();
        for t in 0..m {
            hsk.qsa_sel_scratch.push((pos_start + t) as i32);
        }
        let n_total = hsk.qsa_sel_scratch.len();
        gather_host_kv_for_layer(hsk, qi, n_kvh, hd)?;
        (n_base, n_total)
    };

    let n_pages = n_total.div_ceil(KV_PAGE_TOKENS);
    if let Some(pool) = model.kv_pool.as_mut() {
        pool.pool.ensure_tokens(slot, n_total)?;
        crate::flash_next::runtime_ops::sync_kv_page_table_slot(model, slot)?;
    }
    let page_table: Vec<i32> = model.kv_page_table_host_slot(slot).to_vec();
    let list = model.runtime.compute()?;
    let hsk = if slot == 0 {
        model.host_sparse_kv.as_ref()
    } else {
        model
            .extra_host_sparse_kv
            .get(slot - 1)
            .and_then(Option::as_ref)
    }
    .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    let kv = &mut model.kv_layers[qi];
    for (lp, &phys_i32) in page_table.iter().take(n_pages).enumerate() {
        let phys = usize::try_from(phys_i32)
            .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
        list.copy_h2d_at(
            &mut kv.k_pages,
            phys * page_k_b,
            &hsk.stage_k_pages,
            lp * page_k_b,
            page_k_b,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.v_pages,
            phys * page_k_b,
            &hsk.stage_v_pages,
            lp * page_k_b,
            page_k_b,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.k_scales,
            phys * page_s_b,
            &hsk.stage_k_scales,
            lp * page_s_b,
            page_s_b,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.v_scales,
            phys * page_s_b,
            &hsk.stage_v_scales,
            lp * page_s_b,
            page_s_b,
            None,
            &[],
        )?;
    }
    Ok(n_base)
}
