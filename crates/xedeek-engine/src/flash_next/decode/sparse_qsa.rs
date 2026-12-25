//! Native `> qsa_vram_cap_tokens` zero-sync USM sparse QSA execution and straddle migration helpers.

use xedeek_l0::{AttnGateType, AttnKernels, GqaSparseDecode256Params, PagedKvBufs};

use crate::flash_next::kernels::{
    dispatch_gqa_256, dispatch_qknorm_prope_kvwrite, dispatch_qsa_indexer,
};
use crate::flash_next::model_types::{DevSlice, LoadedModel, QsaLayerDeviceWeights};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::runtime_ops::copy_kv_quad_d2h;
use crate::EngineError;

use super::sparse_qsa_nvme::{
    copy_kv_h2d_pages, dispatch_nvme_sparse_decode, dispatch_usm_sparse_decode,
    ensure_qsa_upload_buf, gather_host_kv_for_layer, host_kv_bufs, hsk_mut, hsk_ref,
    kv_page_byte_strides, split_upload_i32_mut, sync_qsa_indexer_d2h, upload_and_dispatch_usm,
    upload_vram_prefix_layer, UsmDecodeCtx, ROW_COUNTS_ALIGNED_BYTES,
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

#[derive(Clone, Copy)]
struct SparseRowArgs {
    slot: usize,
    qkv: u64,
    q_rot: u64,
    gate: Option<u64>,
    attn_out: u64,
    idx_qk: u64,
    k_idx_cache: DevSlice,
    pos_start: usize,
    m: usize,
}

fn kvwrite_and_index(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    a: SparseRowArgs,
    dst: PagedKvBufs,
    run_idx: bool,
    budget: usize,
) -> Result<(), EngineError> {
    let (rope, ws, comp) = (
        model.rope_addrs(),
        model.ws,
        model.config.qsa_compress.max(1) as usize,
    );
    let list = model.runtime.compute()?;
    dispatch_qknorm_prope_kvwrite(
        &model.catalog,
        list,
        &model.weight_arena,
        &model.config,
        (qsa.q_norm, qsa.k_norm),
        rope,
        (a.qkv, a.q_rot),
        dst,
        None,
        (a.m as i32, a.pos_start as i32),
    )?;
    if run_idx {
        let max_blk = model.max_ctx.div_ceil(comp).max(1) as i32;
        dispatch_qsa_indexer(
            &model.catalog,
            list,
            &model.config,
            &ws,
            qsa,
            (a.idx_qk, a.k_idx_cache),
            (a.m as i32, a.pos_start as i32, budget as i32, max_blk),
            true,
        )?;
    }
    Ok(())
}

/// Copies newly written VRAM KV pages `[pos_start..pos_start + vram_m)` to host DDR5 on straddle batches.
pub(crate) fn mirror_vram_kv_pages_to_host(
    model: &mut LoadedModel,
    qi: usize,
    pos_start: usize,
    vram_m: usize,
) -> Result<(), EngineError> {
    if vram_m == 0 {
        return Ok(());
    }
    let (pk, ps) = kv_page_byte_strides(model);
    let (p0, p1) = (
        pos_start / KV_PAGE_TOKENS,
        (pos_start + vram_m - 1) / KV_PAGE_TOKENS,
    );
    if model.slots[0]
        .host_sparse_kv
        .as_ref()
        .and_then(|h| h.cold_pool.as_ref())
        .is_some_and(|p| p.needs_sync_before_write(pos_start, vram_m))
    {
        model.runtime.synchronize_active()?;
    }
    if let Some(h) = model.slots[0]
        .host_sparse_kv
        .as_mut()
        .filter(|h| h.is_nvme_streaming())
    {
        h.prepare_cold_write_range(pos_start, vram_m)?;
    }
    let list = model.runtime.compute()?;
    let kv = &model.kv_layers[qi];
    let hsk = model.slots[0]
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    if let Some(ring) = hsk
        .cold_pool
        .as_ref()
        .map(QsaColdBlockPool::write_ring_pages)
    {
        for p in p0..=p1 {
            copy_kv_quad_d2h(
                list,
                hsk,
                kv,
                qi,
                [(p % ring) * pk, p * pk, pk],
                [(p % ring) * ps, p * ps, ps],
            )?;
        }
    } else {
        let n = p1 - p0 + 1;
        copy_kv_quad_d2h(
            list,
            hsk,
            kv,
            qi,
            [p0 * pk, p0 * pk, n * pk],
            [p0 * ps, p0 * ps, n * ps],
        )?;
    }
    Ok(())
}

/// Restores lower VRAM staging pages from host KV on straddle rollback (`valid_end <= qsa_vram_cap_tokens`)
/// and resets `migrated = false` + slot caches.
pub(crate) fn restore_vram_kv_prefix_from_host(
    model: &mut LoadedModel,
    valid_end: usize,
) -> Result<(), EngineError> {
    let Some(hsk) = model.slots[0].host_sparse_kv.as_ref() else {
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
    let (n_pages, is_nvme) = (
        valid_end.div_ceil(KV_PAGE_TOKENS).min(max_restore),
        hsk.is_nvme_streaming(),
    );
    if n_pages > 0 && (is_nvme || hsk.host_k_pages.len() == model.kv_layers.len()) {
        for qi in 0..model.kv_layers.len() {
            upload_vram_prefix_layer(model, qi, n_pages, is_nvme)?;
        }
    }
    if let Some(hsk) = model.slots[0].host_sparse_kv.as_mut() {
        hsk.slot_caches
            .iter_mut()
            .for_each(crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache::reset);
        if let Some(ref mut pool) = hsk.cold_pool {
            pool.invalidate_from_pos(valid_end);
        }
        hsk.migrated = false;
    }
    Ok(())
}

fn projected_rows(
    model: &LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    rows: std::ops::Range<usize>,
) -> SparseRowArgs {
    let k_idx_cache = model.slots[0].qsa_k_idx[qsa.qsa_idx];
    let has_idx =
        model.config.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && k_idx_cache.addr() != 0;
    let idx_dim = usize::from(has_idx)
        * ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
    let has_gate = qsa.gate_w.addr() != 0 && model.config.attn_gate_type != AttnGateType::None;
    let row_off = rows.start * (model.config.q_dim() as usize) * 2;
    SparseRowArgs {
        slot: 0,
        qkv: model
            .ws
            .qkv
            .offset_bytes(rows.start * (model.config.qkv_dim() as usize) * 2)
            .addr(),
        q_rot: model.ws.q_rot.offset_bytes(row_off).addr(),
        gate: has_gate.then_some(model.ws.attn_gate.offset_bytes(row_off).addr()),
        attn_out: model.ws.attn_out.offset_bytes(row_off).addr(),
        idx_qk: idx_qk_src + (rows.start * idx_dim * 2) as u64,
        k_idx_cache,
        pos_start: pos_start + rows.start,
        m: rows.len(),
    }
}

pub(crate) fn run_in_vram_sparse_qsa(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    rows: std::ops::Range<usize>,
) -> Result<(), EngineError> {
    let a = projected_rows(model, qsa, idx_qk_src, pos_start, rows);
    run_in_vram_sparse_qsa_impl(model, qsa, a)
}

/// Runs `m = 1` sparse QSA (host-migrated or in-VRAM) for one row of a decode/prefill batch on `slot`.
pub(crate) fn run_sparse_qsa_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    (qkv, q_rot, gate, attn_out, idx_qk): (u64, u64, Option<u64>, u64, u64),
    k_idx_cache: DevSlice,
    pos_start: usize,
    host_migrated: bool,
) -> Result<(), EngineError> {
    let a = SparseRowArgs {
        slot,
        qkv,
        q_rot,
        gate,
        attn_out,
        idx_qk,
        k_idx_cache,
        pos_start,
        m: 1,
    };
    if host_migrated {
        run_host_sparse_qsa_impl(model, qsa, a, false)
    } else {
        run_in_vram_sparse_qsa_impl(model, qsa, a)
    }
}

fn run_in_vram_sparse_qsa_impl(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    a: SparseRowArgs,
) -> Result<(), EngineError> {
    let budget = sparse_budget_for(model);
    let vram =
        model.kv_layers[qsa.qsa_idx].paged_bufs(model.slots[a.slot].d_kv_page_table.device_addr());
    kvwrite_and_index(model, qsa, a, vram, true, budget)?;
    let (cfg, list) = (&model.config, model.runtime.compute()?);
    Ok(
        AttnKernels::new(&model.catalog).gqa_sparse_decode_256_split(
            list,
            &GqaSparseDecode256Params {
                q_rot: a.q_rot,
                attn_gate: a.gate.unwrap_or(0),
                k_pages: vram.k_pages,
                k_scales: vram.k_scales,
                v_pages: vram.v_pages,
                v_scales: vram.v_scales,
                page_table: vram.page_table,
                row_slots: model.ws.qsa_indices.addr(),
                row_counts: model.ws.qsa_count.addr(),
                out: a.attn_out,
                m: a.m as i32,
                n_heads: cfg.num_attention_heads as i32,
                n_kv_heads: cfg.num_key_value_heads as i32,
                row_slot_stride: budget as i32,
                ..Default::default()
            },
            cfg.attn_gate_type,
            model.ws.gqa_split_scratch.addr(),
            None,
            &[],
        )?,
    )
}

/// Runs zero-sync USM host-sparse QSA attention for `m - vram_m` rows (`1 <= m - vram_m <= 8`) when `hsk.migrated` is true.
pub(crate) fn run_host_sparse_qsa_rows(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    m: usize,
    vram_m: usize,
) -> Result<(), EngineError> {
    let m_sparse = m.saturating_sub(vram_m);
    if m_sparse == 0 {
        return Ok(());
    }
    if m_sparse > MAX_VERIFY_M {
        return Err(EngineError::Runtime(format!(
            "run_host_sparse_qsa_rows m_sparse={m_sparse} > {MAX_VERIFY_M}"
        )));
    }
    let a = projected_rows(model, qsa, idx_qk_src, pos_start, vram_m..m);
    run_host_sparse_qsa_impl(model, qsa, a, true)
}

fn run_host_sparse_qsa_impl(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    a: SparseRowArgs,
    use_vram_prefix: bool,
) -> Result<(), EngineError> {
    let (qi, budget) = (qsa.qsa_idx, sparse_budget_for(model));
    let has_idx =
        model.config.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && a.k_idx_cache.addr() != 0;
    let (host, is_nvme) = {
        let h = hsk_ref(&model.slots[a.slot])?;
        (host_kv_bufs(h, Some(qi), false)?, h.is_nvme_streaming())
    };
    kvwrite_and_index(model, qsa, a, host, has_idx, budget)?;
    let vram_cap = if use_vram_prefix {
        let prefix = model.qsa_vram_cap_tokens.min(a.pos_start);
        let (cap_ok, uncached) = {
            let h = hsk_ref(&model.slots[0])?;
            let sc = &h.slot_caches[qi];
            (
                prefix > h.slot_cache_begin && sc.slot_cap() > 0,
                sc.max_cached_pos() < 0,
            )
        };
        if cap_ok && uncached {
            upload_vram_prefix_layer(model, qi, prefix.div_ceil(KV_PAGE_TOKENS), is_nvme)?;
            if let Some(h) = model.slots[0].host_sparse_kv.as_mut() {
                h.slot_caches[qi].seed_identity_prefix(prefix);
            }
        }
        if cap_ok || !uncached {
            prefix
        } else {
            0
        }
    } else {
        0
    };
    let vram = model.kv_layers[qi].paged_bufs(model.slots[a.slot].d_kv_page_table.device_addr());
    let ctx = UsmDecodeCtx {
        slot: a.slot,
        qi,
        budget,
        vram_cap,
        q_rot: a.q_rot,
        gate: a.gate,
        attn_out: a.attn_out,
    };
    if is_nvme {
        return dispatch_nvme_sparse_decode(model, &ctx, a.pos_start, a.m, has_idx);
    }
    if has_idx {
        let (di, dc) = (model.ws.qsa_indices.addr(), model.ws.qsa_count.addr());
        return dispatch_usm_sparse_decode(model, &ctx, 0, (vram, host), (di, dc, budget, a.m));
    }
    if !use_vram_prefix {
        let sp = model.ws.gqa_split_scratch.addr();
        return Ok(dispatch_gqa_256(
            &model.catalog,
            model.runtime.compute()?,
            &model.config,
            host,
            (a.q_rot, a.gate, a.attn_out, sp),
            (1, a.pos_start as i32),
            false,
        )?);
    }
    let stride = (budget + 15) & !15;
    let row_slots_bytes = a.m * stride * 4;
    ensure_qsa_upload_buf(model, 0, row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES, true)?;
    {
        let h_up = hsk_mut(model, 0)?
            .h_qsa_upload_buf
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf not initialized".into()))?;
        let (h_slots, h_counts) = split_upload_i32_mut(h_up, row_slots_bytes, a.m)?;
        let max_hist = budget.saturating_sub(1);
        for (s, row_cnt) in h_counts.iter_mut().enumerate().take(a.m) {
            let (pt, hb) = (a.pos_start + s, (a.pos_start + s).saturating_sub(max_hist));
            for (j, p) in (hb..=pt).enumerate() {
                h_slots[s * stride + j] = p as i32;
            }
            *row_cnt = (pt - hb + 1) as i32;
        }
    }
    upload_and_dispatch_usm(model, &ctx, 0, (vram, host), (row_slots_bytes, stride, a.m))
}

/// Stages `<= sparse_budget` selected tokens from `slot`'s host DDR5 into `slot`'s VRAM pages.
pub(crate) fn stage_host_sparse_kv_layer_slot(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    pos_start: usize,
    m: usize,
    use_idx: bool,
) -> Result<usize, EngineError> {
    let (budget, strides) = (sparse_budget_for(model), kv_page_byte_strides(model));
    let (max_hist, dims) = (
        budget.saturating_sub(m),
        (
            model.config.num_key_value_heads as usize,
            model.config.head_dim as usize,
        ),
    );
    sync_qsa_indexer_d2h(model, slot, 1, budget, use_idx)?;
    let (n_base, n_total) = {
        let h = hsk_mut(model, slot)?;
        h.slot_caches[qi].reset();
        h.qsa_sel_scratch.clear();
        if use_idx {
            let cnt_b: [u8; 4] = h.h_qsa_count.as_bytes()[..4]
                .try_into()
                .map_err(|_| EngineError::SparseSlotCache("short h_qsa_count read"))?;
            let raw_n = i32::from_le_bytes(cnt_b).clamp(0, budget as i32) as usize;
            let idxs: &[i32] =
                bytemuck::try_cast_slice(&h.h_qsa_indices.as_bytes()[..raw_n * 4])
                    .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
            h.qsa_sel_scratch.extend(
                idxs.iter()
                    .copied()
                    .filter(|&i| i >= 0 && (i as usize) < pos_start)
                    .take(max_hist),
            );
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
    let (n_pages, contiguous) = (
        n_total.div_ceil(KV_PAGE_TOKENS),
        slot == 0 && model.kv_pool.is_none(),
    );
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
    let h = hsk_ref(&model.slots[slot])?;
    let stage = [
        &h.stage_k_pages,
        &h.stage_v_pages,
        &h.stage_k_scales,
        &h.stage_v_scales,
    ];
    let kv = &mut model.kv_layers[qi];
    if contiguous {
        copy_kv_h2d_pages(list, kv, stage, (0, 0, n_pages), strides)?;
    } else {
        for (lp, &phys_i32) in pt.iter().take(n_pages).enumerate() {
            let p = usize::try_from(phys_i32)
                .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
            copy_kv_h2d_pages(list, kv, stage, (p, lp, 1), strides)?;
        }
    }
    Ok(n_base)
}
