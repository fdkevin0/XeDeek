//! Native `> qsa_vram_cap_tokens` zero-sync USM sparse QSA execution and straddle migration helpers.

use xedeek_l0::AttnGateType;

use crate::flash_next::kernels::{
    qsa_indexer_prep_qk_batched, qsa_indexer_score_topk_batched, QsaIndexerLaunchParams,
};
use crate::flash_next::model_types::{DevSlice, LayerDeviceWeights, LoadedModel};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::EngineError;

use super::sparse_qsa_nvme::{
    copy_kv_d2h_host, copy_kv_h2d_pages, dispatch_nvme_sliding_window,
    dispatch_nvme_streamed_sparse_decode, dispatch_usm_sparse_decode, ensure_qsa_upload_buf,
    gather_host_kv_for_layer, hsk_mut, hsk_ref, hsk_stage_bufs, kv_page_byte_strides, rt_err,
    slot_hsk, split_upload_i32_mut, sync_qsa_indexer_d2h, upload_and_dispatch_usm,
    upload_vram_prefix_layer, DecodeCtx, KvPlaneAddrs, QsaCall, SparseDecodeTarget,
    ROW_COUNTS_ALIGNED_BYTES,
};

#[inline]
pub(crate) fn sparse_budget_for(model: &LoadedModel) -> usize {
    let b = if model.config.qsa_budget > 0 {
        model.config.qsa_budget as usize
    } else {
        2048
    };
    b.min(model.qsa_vram_cap_tokens).max(1)
}

fn run_qsa_indexer_batched(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    call: QsaCall,
    budget: usize,
) -> Result<(), EngineError> {
    let compress = model.config.qsa_compress.max(1) as i32;
    let max_blocks = model.max_ctx.div_ceil(compress as usize).max(1) as i32;
    let eps = model.config.rms_norm_eps;
    let list = model.runtime.compute()?;
    let (m, pos, ws) = (call.m as i32, call.pos_start as i32, &model.ws);
    qsa_indexer_prep_qk_batched(
        &model.catalog,
        list,
        call.idx_qk,
        dl.idx_q_norm.opt_addr(),
        dl.idx_k_norm.opt_addr(),
        Some(ws.qsa_q_idx.addr),
        call.k_idx_cache.opt_addr(),
        Some(ws.qsa_k_idx_causal.addr),
        m,
        pos,
        None,
        compress,
        eps,
    )?;
    let lp = QsaIndexerLaunchParams {
        compress,
        budget: budget as i32,
        ..Default::default()
    };
    qsa_indexer_score_topk_batched(
        &model.catalog,
        list,
        ws.qsa_q_idx.addr,
        call.k_idx_cache.addr,
        Some(ws.qsa_k_idx_causal.addr),
        dl.idx_wt.opt_addr(),
        ws.qsa_scores.addr,
        ws.qsa_indices.addr,
        ws.qsa_count.addr,
        m,
        max_blocks,
        budget as i32,
        pos,
        None,
        lp,
    )?;
    Ok(())
}

fn launch_qknorm_prope_kvwrite(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    call: QsaCall,
    dst: KvPlaneAddrs,
) -> Result<(), EngineError> {
    let (n_heads, n_kv, eps) = (
        model.config.num_attention_heads as i32,
        model.config.num_key_value_heads as i32,
        model.config.rms_norm_eps,
    );
    let (rc, rs) = model.rope_addrs();
    let list = model.runtime.compute()?;
    xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
        list,
        call.qkv,
        dl.q_norm.opt_addr(),
        dl.k_norm.opt_addr(),
        rc,
        rs,
        call.target.q_rot,
        dst.p[0],
        dst.p[1],
        dst.p[2],
        dst.p[3],
        dst.pt,
        call.m as i32,
        call.pos_start as i32,
        None,
        n_heads,
        n_kv,
        eps,
        None,
        &[],
    )?;
    Ok(())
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
    let strides = kv_page_byte_strides(model);
    let (p0, p1) = (
        pos_start / KV_PAGE_TOKENS,
        (pos_start + m_dense - 1) / KV_PAGE_TOKENS,
    );
    let need_sync = model
        .host_sparse_kv
        .as_ref()
        .and_then(|h| h.cold_pool.as_ref())
        .is_some_and(|p| p.needs_sync_before_write(pos_start, m_dense));
    if need_sync {
        model.runtime.synchronize_active()?;
    }
    if let Some(h) = model
        .host_sparse_kv
        .as_mut()
        .filter(|h| h.is_nvme_streaming())
    {
        h.prepare_cold_write_range(pos_start, m_dense)?;
    }
    let list = model.runtime.compute()?;
    let kv = &model.kv_layers[qi];
    let hsk = model
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| rt_err("missing host_sparse_kv"))?;
    if let Some(ring) = hsk
        .cold_pool
        .as_ref()
        .map(QsaColdBlockPool::write_ring_pages)
    {
        for p in p0..=p1 {
            copy_kv_d2h_host(list, hsk, qi, kv, (p % ring, p, 1), strides)?;
        }
    } else {
        copy_kv_d2h_host(list, hsk, qi, kv, (p0, p0, p1 - p0 + 1), strides)?;
    }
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
    let max_restore = if hsk
        .slot_caches
        .first()
        .is_none_or(|sc| sc.max_cached_pos() < 0)
    {
        model.kv_alloc.max_pages()
    } else {
        sparse_budget_for(model).div_ceil(KV_PAGE_TOKENS)
    };
    let n_pages = valid_end.div_ceil(KV_PAGE_TOKENS).min(max_restore);
    let is_nvme = hsk.is_nvme_streaming();
    if n_pages > 0 && (is_nvme || hsk.host_k_pages.len() == model.kv_layers.len()) {
        for qi in 0..model.kv_layers.len() {
            upload_vram_prefix_layer(model, qi, n_pages, is_nvme)?;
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

/// Runs zero-sync in-VRAM Sparse QSA (`!host_migrated && pos_start >= sparse_budget`) for `m` rows.
pub(crate) fn run_in_vram_sparse_qsa(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    m: usize,
    has_gate: bool,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let gate = has_gate.then_some(model.ws.attn_gate.addr);
    let target = SparseDecodeTarget::from_model(
        model,
        model.ws.q_rot.addr,
        gate,
        model.ws.attn_out.addr,
        gate_type,
    );
    let call = QsaCall {
        slot: 0,
        qkv: model.ws.qkv.addr,
        target,
        idx_qk: idx_qk_src,
        k_idx_cache: dl.qsa_k_idx_cache,
        pos_start,
        m,
    };
    run_in_vram_sparse_qsa_impl(model, dl, call)
}

/// Runs `m = 1` in-VRAM sparse QSA for one row of an `M = B` batched decode on `slot`.
#[expect(
    clippy::too_many_arguments,
    reason = "pub(crate) batched-decode row-slot entry point matching decode/{mod,batch}.rs callers"
)]
pub(crate) fn run_in_vram_sparse_qsa_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: DevSlice,
    pos: usize,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let target =
        SparseDecodeTarget::from_model(model, q_rot_addr, gate_addr, attn_out_addr, gate_type);
    let call = QsaCall {
        slot,
        qkv: qkv_addr,
        target,
        idx_qk: idx_qk_addr,
        k_idx_cache,
        pos_start: pos,
        m: 1,
    };
    run_in_vram_sparse_qsa_impl(model, dl, call)
}

fn run_in_vram_sparse_qsa_impl(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    call: QsaCall,
) -> Result<(), EngineError> {
    let (qi, budget, t) = (dl.qsa_idx as usize, sparse_budget_for(model), call.target);
    let vram = KvPlaneAddrs::vram(model, qi, call.slot);
    launch_qknorm_prope_kvwrite(model, dl, call, vram)?;
    run_qsa_indexer_batched(model, dl, call, budget)?;
    let list = model.runtime.compute()?;
    xedeek_l0::AttnKernels::new(&model.catalog).gqa_sparse_decode_256_split(
        list,
        t.q_rot,
        t.gate,
        vram.p[0],
        vram.p[1],
        vram.p[2],
        vram.p[3],
        vram.pt,
        model.ws.qsa_indices.addr,
        model.ws.qsa_count.addr,
        budget as i32,
        model.ws.gqa_split_scratch.addr,
        t.attn_out,
        call.m as i32,
        t.n_heads,
        t.n_kv,
        t.gate_type,
        None,
        &[],
    )?;
    Ok(())
}

/// Runs zero-sync USM host-sparse QSA attention for `m - m_dense` rows (`1 <= m - m_dense <= 8`) when `hsk.migrated` is true.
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
        return Err(rt_err(&format!(
            "run_host_sparse_qsa_rows m_sparse={m_sparse} > {MAX_VERIFY_M}"
        )));
    }
    let has_idx =
        model.config.qsa_indexer_heads > 0 && dl.idx_qk_w.addr != 0 && dl.qsa_k_idx_cache.addr != 0;
    let idx_dim = if has_idx {
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize
    } else {
        0
    };
    let gate_type = model.config.attn_gate_type;
    let has_gate = dl.gate_w.addr != 0 && gate_type != AttnGateType::None;
    let row_off = m_dense * (model.config.q_dim() as usize) * 2;
    let q_rot = model.ws.q_rot.offset_bytes(row_off).addr;
    let gate = has_gate.then_some(model.ws.attn_gate.offset_bytes(row_off).addr);
    let attn_out = model.ws.attn_out.offset_bytes(row_off).addr;
    let target = SparseDecodeTarget::from_model(model, q_rot, gate, attn_out, gate_type);
    let call = QsaCall {
        slot: 0,
        qkv: model
            .ws
            .qkv
            .offset_bytes(m_dense * (model.config.qkv_dim() as usize) * 2)
            .addr,
        target,
        idx_qk: idx_qk_src + (m_dense * idx_dim * 2) as u64,
        k_idx_cache: dl.qsa_k_idx_cache,
        pos_start: pos_start + m_dense,
        m: m_sparse,
    };
    run_host_sparse_qsa_impl(model, dl, call, true)
}

/// Runs `m = 1` host-migrated USM sparse QSA for one row of an `M = B` batched decode on `slot`.
#[expect(
    clippy::too_many_arguments,
    reason = "pub(crate) batched-decode row-slot entry point matching decode/{mod,batch}.rs callers"
)]
pub(crate) fn run_host_sparse_qsa_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: DevSlice,
    pos: usize,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let target =
        SparseDecodeTarget::from_model(model, q_rot_addr, gate_addr, attn_out_addr, gate_type);
    let call = QsaCall {
        slot,
        qkv: qkv_addr,
        target,
        idx_qk: idx_qk_addr,
        k_idx_cache,
        pos_start: pos,
        m: 1,
    };
    run_host_sparse_qsa_impl(model, dl, call, false)
}

fn run_host_sparse_qsa_impl(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    call: QsaCall,
    use_vram_prefix: bool,
) -> Result<(), EngineError> {
    let (qi, budget, t) = (dl.qsa_idx as usize, sparse_budget_for(model), call.target);
    let has_idx =
        model.config.qsa_indexer_heads > 0 && dl.idx_qk_w.addr != 0 && call.k_idx_cache.addr != 0;
    let (host, is_nvme) = {
        let h = hsk_ref(model, call.slot)?;
        (KvPlaneAddrs::host(h, qi), h.is_nvme_streaming())
    };
    launch_qknorm_prope_kvwrite(model, dl, call, host)?;

    let vram_cap = if use_vram_prefix {
        ensure_vram_prefix_resident(model, qi, call.pos_start, is_nvme)?
    } else {
        0
    };
    let vram = KvPlaneAddrs::vram(model, qi, call.slot);
    let ctx = DecodeCtx {
        slot: call.slot,
        qi,
        budget,
        vram_cap,
        target: t,
    };

    if has_idx {
        run_qsa_indexer_batched(model, dl, call, budget)?;
        return if is_nvme {
            dispatch_nvme_streamed_sparse_decode(model, &ctx, call.m)
        } else {
            let (di, dc) = (model.ws.qsa_indices.addr, model.ws.qsa_count.addr);
            dispatch_usm_sparse_decode(model, &ctx, 0, vram, host, (di, dc, budget, call.m))
        };
    }
    if is_nvme {
        return dispatch_nvme_sliding_window(model, &ctx, call.pos_start, call.m);
    }
    if !use_vram_prefix {
        let list = model.runtime.compute()?;
        xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
            list,
            t.q_rot,
            t.gate,
            host.p[0],
            host.p[1],
            host.p[2],
            host.p[3],
            host.pt,
            t.attn_out,
            1,
            call.pos_start as i32,
            None,
            t.n_heads,
            t.n_kv,
            t.gate_type,
            None,
            &[],
        )?;
        return Ok(());
    }

    // Indexer-free sliding-window fallback (zero CPU KV gather/scatter and zero ev_qsa_sync.wait).
    let stride = (budget + 15) & !15;
    let row_slots_bytes = call.m * stride * 4;
    ensure_qsa_upload_buf(model, 0, row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES, true)?;
    {
        let h_up = hsk_mut(model, 0)?
            .h_qsa_upload_buf
            .as_mut()
            .ok_or_else(|| rt_err("h_qsa_upload_buf not initialized"))?;
        let (h_slots, h_counts) = split_upload_i32_mut(h_up, row_slots_bytes, call.m)?;
        let max_hist = budget.saturating_sub(1);
        for (s, row_cnt) in h_counts.iter_mut().enumerate().take(call.m) {
            let (pt, hb) = (
                call.pos_start + s,
                (call.pos_start + s).saturating_sub(max_hist),
            );
            for (j, p) in (hb..=pt).enumerate() {
                h_slots[s * stride + j] = p as i32;
            }
            *row_cnt = (pt - hb + 1) as i32;
        }
    }
    upload_and_dispatch_usm(
        model,
        &ctx,
        0,
        vram,
        host,
        (row_slots_bytes, stride, call.m),
    )
}

fn ensure_vram_prefix_resident(
    model: &mut LoadedModel,
    qi: usize,
    pos_start: usize,
    is_nvme: bool,
) -> Result<usize, EngineError> {
    let prefix = model.qsa_vram_cap_tokens.min(pos_start);
    let need = model.host_sparse_kv.as_ref().is_some_and(|h| {
        let sc = &h.slot_caches[qi];
        prefix > h.slot_cache_begin && sc.slot_cap() > 0 && sc.max_cached_pos() < 0
    });
    if need {
        upload_vram_prefix_layer(model, qi, prefix.div_ceil(KV_PAGE_TOKENS), is_nvme)?;
        if let Some(h) = model.host_sparse_kv.as_mut() {
            h.slot_caches[qi].seed_identity_prefix(prefix);
        }
    }
    let h = hsk_ref(model, 0)?;
    let sc = &h.slot_caches[qi];
    Ok(
        if (prefix > h.slot_cache_begin && sc.slot_cap() > 0) || sc.max_cached_pos() >= 0 {
            prefix
        } else {
            0
        },
    )
}

/// Stages `<= sparse_budget` selected tokens from `slot`'s host DDR5 into `slot`'s VRAM pages.
pub(crate) fn stage_host_sparse_kv_layer_slot(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    pos_start: usize,
    m: usize,
    use_indexer_indices: bool,
) -> Result<usize, EngineError> {
    let budget = sparse_budget_for(model);
    let max_hist = budget.saturating_sub(m);
    let dims = (
        model.config.num_key_value_heads as usize,
        model.config.head_dim as usize,
    );
    let strides = kv_page_byte_strides(model);
    sync_qsa_indexer_d2h(model, slot, 1, budget, use_indexer_indices)?;

    let (n_base, n_total) = {
        let h = hsk_mut(model, slot)?;
        h.slot_caches[qi].reset();
        h.qsa_sel_scratch.clear();
        if use_indexer_indices {
            let cnt_b: [u8; 4] = h.h_qsa_count.as_bytes()[..4]
                .try_into()
                .map_err(|_| EngineError::SparseSlotCache("short h_qsa_count read"))?;
            let raw_n = i32::from_le_bytes(cnt_b).clamp(0, budget as i32) as usize;
            let idxs: &[i32] =
                bytemuck::try_cast_slice(&h.h_qsa_indices.as_bytes()[..raw_n * 4])
                    .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
            let valid = idxs
                .iter()
                .copied()
                .filter(|&i| i >= 0 && (i as usize) < pos_start);
            h.qsa_sel_scratch.extend(valid.take(max_hist));
        } else {
            h.qsa_sel_scratch
                .extend((pos_start.saturating_sub(max_hist)..pos_start).map(|p| p as i32));
        }
        let n_base = h.qsa_sel_scratch.len();
        h.qsa_sel_scratch
            .extend((0..m).map(|t| (pos_start + t) as i32));
        let n_total = h.qsa_sel_scratch.len();
        gather_host_kv_for_layer(h, qi, dims)?;
        (n_base, n_total)
    };

    let n_pages = n_total.div_ceil(KV_PAGE_TOKENS);
    let contiguous = slot == 0 && model.kv_pool.is_none();
    let pt = if contiguous {
        Vec::new()
    } else {
        if let Some(pool) = model.kv_pool.as_mut() {
            pool.pool.ensure_tokens(slot, n_total)?;
            crate::flash_next::runtime_ops::sync_kv_page_table_slot(model, slot)?;
        }
        model.kv_page_table_host_slot(slot).to_vec()
    };
    let list = model.runtime.compute()?;
    let stage = hsk_stage_bufs(slot_hsk(
        model.host_sparse_kv.as_ref(),
        &model.extra_host_sparse_kv,
        slot,
    )?);
    let kv = &mut model.kv_layers[qi];
    if contiguous {
        copy_kv_h2d_pages(list, kv, stage, (0, 0, n_pages), strides)?;
    } else {
        for (lp, &phys_i32) in pt.iter().take(n_pages).enumerate() {
            let phys = usize::try_from(phys_i32)
                .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
            copy_kv_h2d_pages(list, kv, stage, (phys, lp, 1), strides)?;
        }
    }
    Ok(n_base)
}
