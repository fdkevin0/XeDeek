//! NVMe-streamed QSA cold KV dispatch, chunked gather, and VRAM-prefix upload helpers.

use std::collections::{BTreeMap, HashMap};

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::kernels::gqa_usm_sparse_decode_256;
use crate::flash_next::model_types::{LoadedModel, QsaHostSparseKv};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::{
    gather_host_kv_token_pairs, gather_host_kv_tokens,
};
use crate::flash_next::runtime_ops::pinned_addr;
use crate::EngineError;

const ROW_COUNTS_ALIGNED_BYTES: usize = 64;

#[inline]
pub(super) fn kv_page_byte_strides(model: &LoadedModel) -> (usize, usize) {
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let data_ht = KvQ4G32Spec::data_bytes_per_head_token(model.kv_quant, hd);
    let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(model.kv_quant, hd);
    (
        n_kvh * KV_PAGE_TOKENS * data_ht,
        n_kvh * KV_PAGE_TOKENS * scale_ht * 2,
    )
}

#[inline]
pub(super) fn as_u16_slice(bytes: &[u8]) -> Result<&[u16], EngineError> {
    bytemuck::try_cast_slice(bytes)
        .map_err(|_| EngineError::SparseSlotCache("unaligned KV scale slice"))
}

#[inline]
pub(super) fn as_u16_slice_mut(bytes: &mut [u8]) -> Result<&mut [u16], EngineError> {
    bytemuck::try_cast_slice_mut(bytes)
        .map_err(|_| EngineError::SparseSlotCache("unaligned mutable KV scale slice"))
}

/// Streams `logical_positions` from `pool` (write-ring, LRU cache, or chunked `<= lru_cap` NVMe
/// batches) and packs them directly into destination slots `0..logical_positions.len()` of
/// `stage_{k,v}_{pages,scales}`.
///
/// Never exceeds `pool.lru_cap()` within a single `ensure_layer_pages_resident` batch regardless
/// of how many unique cold pages `logical_positions` spans.
#[expect(
    clippy::too_many_arguments,
    reason = "streams cold pages in <= lru_cap chunks from host window into contiguous stage slices"
)]
fn gather_cold_positions_chunked(
    pool: &mut QsaColdBlockPool,
    qi: usize,
    logical_positions: &[i32],
    host_k: &mut [u8],
    host_v: &mut [u8],
    host_ks: &mut [u8],
    host_vs: &mut [u8],
    stage_k: &mut [u8],
    stage_v: &mut [u8],
    stage_ks: &mut [u8],
    stage_vs: &mut [u8],
    n_kvh: usize,
    hd: usize,
) -> Result<(), EngineError> {
    if logical_positions.is_empty() {
        return Ok(());
    }
    let lru_cap = pool.lru_cap().max(1);
    let mut resident_pairs: Vec<(usize, usize)> = Vec::new();
    let mut missing_by_page: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();

    for (dst_idx, &pos_i32) in logical_positions.iter().enumerate() {
        if pos_i32 < 0 {
            return Err(EngineError::SparseSlotCache(
                "negative token position in chunked cold gather",
            ));
        }
        let pos = pos_i32 as usize;
        let lpage = pos / KV_PAGE_TOKENS;
        let toff = pos % KV_PAGE_TOKENS;
        if let Some(phys_slot) = pool.resident_slot_of(qi, lpage) {
            resident_pairs.push((phys_slot * KV_PAGE_TOKENS + toff, dst_idx));
        } else {
            missing_by_page
                .entry(lpage)
                .or_default()
                .push((toff, dst_idx));
        }
    }

    if !resident_pairs.is_empty() {
        gather_host_kv_token_pairs(
            host_k,
            as_u16_slice(host_ks)?,
            host_v,
            as_u16_slice(host_vs)?,
            stage_k,
            as_u16_slice_mut(stage_ks)?,
            stage_v,
            as_u16_slice_mut(stage_vs)?,
            &resident_pairs,
            n_kvh,
            hd,
        )?;
    }

    if missing_by_page.is_empty() {
        return Ok(());
    }

    let missing_pages: Vec<usize> = missing_by_page.keys().copied().collect();
    let mut chunk_pairs: Vec<(usize, usize)> = Vec::new();
    for page_chunk in missing_pages.chunks(lru_cap) {
        pool.ensure_layer_pages_resident(qi, page_chunk, host_k, host_v, host_ks, host_vs)?;
        chunk_pairs.clear();
        for &lpage in page_chunk {
            let phys_slot =
                pool.resident_slot_of(qi, lpage)
                    .ok_or(EngineError::SparseSlotCache(
                        "cold QSA page missing after chunked load",
                    ))?;
            if let Some(entries) = missing_by_page.get(&lpage) {
                for &(toff, dst_idx) in entries {
                    chunk_pairs.push((phys_slot * KV_PAGE_TOKENS + toff, dst_idx));
                }
            }
        }
        gather_host_kv_token_pairs(
            host_k,
            as_u16_slice(host_ks)?,
            host_v,
            as_u16_slice(host_vs)?,
            stage_k,
            as_u16_slice_mut(stage_ks)?,
            stage_v,
            as_u16_slice_mut(stage_vs)?,
            &chunk_pairs,
            n_kvh,
            hd,
        )?;
    }
    Ok(())
}

/// Packs one decode row's cold tokens (`>= effective_vram_cap`, deduplicated) into contiguous
/// `stage_{k,v}_{pages,scales}` via chunked `<= lru_cap` NVMe reads and writes remapped positions
/// into `out_remapped` so `gqa_usm_sparse_decode_256` can read VRAM `< effective_vram_cap` and
/// `stage_*` via `d_read_page_table` (`vram_cap_pages * 64 + packed_idx`).
#[expect(
    clippy::too_many_arguments,
    reason = "packs row cold tokens into stage buffers and remaps decode indices against d_read_page_table"
)]
fn pack_and_remap_decode_row_via_stage(
    pool: &mut QsaColdBlockPool,
    qi: usize,
    raw_row: &[i32],
    effective_vram_cap: usize,
    host_k: &mut [u8],
    host_v: &mut [u8],
    host_ks: &mut [u8],
    host_vs: &mut [u8],
    stage_k: &mut [u8],
    stage_v: &mut [u8],
    stage_ks: &mut [u8],
    stage_vs: &mut [u8],
    n_kvh: usize,
    hd: usize,
    out_remapped: &mut [i32],
) -> Result<(), EngineError> {
    if out_remapped.len() < raw_row.len() {
        return Err(EngineError::SparseSlotCache(
            "stage decode remap output slice too small",
        ));
    }
    let mut cold_pos_to_packed: HashMap<i32, usize> = HashMap::new();
    let mut unique_cold_positions: Vec<i32> = Vec::new();
    for &pos_i32 in raw_row {
        if pos_i32 >= 0 && (pos_i32 as usize) >= effective_vram_cap {
            cold_pos_to_packed.entry(pos_i32).or_insert_with(|| {
                let idx = unique_cold_positions.len();
                unique_cold_positions.push(pos_i32);
                idx
            });
        }
    }

    let needed_stage_pages = unique_cold_positions.len().div_ceil(KV_PAGE_TOKENS);
    if needed_stage_pages > pool.window_pages() {
        return Err(EngineError::SparseSlotCache(
            "stage-packed cold tokens exceed d_read_page_table window_pages",
        ));
    }

    gather_cold_positions_chunked(
        pool,
        qi,
        &unique_cold_positions,
        host_k,
        host_v,
        host_ks,
        host_vs,
        stage_k,
        stage_v,
        stage_ks,
        stage_vs,
        n_kvh,
        hd,
    )?;

    let vram_base_tokens = pool.vram_cap_pages() * KV_PAGE_TOKENS;
    for (&pos_i32, dst) in raw_row.iter().zip(out_remapped.iter_mut()) {
        if pos_i32 < 0 || (pos_i32 as usize) < effective_vram_cap {
            *dst = pos_i32;
        } else {
            let packed_idx = cold_pos_to_packed[&pos_i32];
            *dst = (vram_base_tokens + packed_idx) as i32;
        }
    }
    Ok(())
}

/// Gathers selected logical tokens from host-pinned KV into staging buffers, streaming
/// any missing cold pages from NVMe in `<= lru_cap` chunks when `hsk.cold_pool` is active.
pub(super) fn gather_host_kv_for_layer(
    hsk: &mut QsaHostSparseKv,
    qi: usize,
    n_kvh: usize,
    hd: usize,
) -> Result<(), EngineError> {
    if let Some(ref mut pool) = hsk.cold_pool {
        return gather_cold_positions_chunked(
            pool,
            qi,
            &hsk.qsa_sel_scratch,
            hsk.host_k_pages[qi].as_bytes_mut(),
            hsk.host_v_pages[qi].as_bytes_mut(),
            hsk.host_k_scales[qi].as_bytes_mut(),
            hsk.host_v_scales[qi].as_bytes_mut(),
            hsk.stage_k_pages.as_bytes_mut(),
            hsk.stage_v_pages.as_bytes_mut(),
            hsk.stage_k_scales.as_bytes_mut(),
            hsk.stage_v_scales.as_bytes_mut(),
            n_kvh,
            hd,
        );
    }
    gather_host_kv_tokens(
        hsk.host_k_pages[qi].as_bytes(),
        as_u16_slice(hsk.host_k_scales[qi].as_bytes())?,
        hsk.host_v_pages[qi].as_bytes(),
        as_u16_slice(hsk.host_v_scales[qi].as_bytes())?,
        hsk.stage_k_pages.as_bytes_mut(),
        as_u16_slice_mut(hsk.stage_k_scales.as_bytes_mut())?,
        hsk.stage_v_pages.as_bytes_mut(),
        as_u16_slice_mut(hsk.stage_v_scales.as_bytes_mut())?,
        &hsk.qsa_sel_scratch,
        n_kvh,
        hd,
    )
}

/// Restores `[0..n_pages)` from the NVMe-backed cold pool into GDDR6 VRAM in staging-sized chunks.
pub(super) fn upload_vram_prefix_from_cold_pool(
    model: &mut LoadedModel,
    qi: usize,
    n_pages: usize,
) -> Result<(), EngineError> {
    if n_pages == 0 {
        return Ok(());
    }
    let (page_k_b, page_s_b) = kv_page_byte_strides(model);
    let stage_pages = model
        .host_sparse_kv
        .as_ref()
        .map_or(1, |h| (h.stage_k_pages.len() / page_k_b).max(1));
    let mut p_off = 0usize;
    while p_off < n_pages {
        let chunk = (n_pages - p_off).min(stage_pages);
        let k_bytes = chunk * page_k_b;
        let s_bytes = chunk * page_s_b;
        let mut dk = vec![0u8; k_bytes];
        let mut dv = vec![0u8; k_bytes];
        let mut dks = vec![0u8; s_bytes];
        let mut dvs = vec![0u8; s_bytes];
        {
            let hsk = model
                .host_sparse_kv
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            hsk.read_logical_kv_pages(qi, p_off, chunk, &mut dk, &mut dv, &mut dks, &mut dvs)?;
            hsk.stage_k_pages.as_bytes_mut()[..k_bytes].copy_from_slice(&dk);
            hsk.stage_v_pages.as_bytes_mut()[..k_bytes].copy_from_slice(&dv);
            hsk.stage_k_scales.as_bytes_mut()[..s_bytes].copy_from_slice(&dks);
            hsk.stage_v_scales.as_bytes_mut()[..s_bytes].copy_from_slice(&dvs);
        }
        let list = model.runtime.compute()?;
        let hsk = model
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        let kv = &mut model.kv_layers[qi];
        list.copy_h2d_at(
            &mut kv.k_pages,
            p_off * page_k_b,
            &hsk.stage_k_pages,
            0,
            k_bytes,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.v_pages,
            p_off * page_k_b,
            &hsk.stage_v_pages,
            0,
            k_bytes,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.k_scales,
            p_off * page_s_b,
            &hsk.stage_k_scales,
            0,
            s_bytes,
            None,
            &[],
        )?;
        list.copy_h2d_at(
            &mut kv.v_scales,
            p_off * page_s_b,
            &hsk.stage_v_scales,
            0,
            s_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        p_off += chunk;
    }
    Ok(())
}

/// Streams cold pages selected by the GPU QSA indexer into the bounded Host-USM LRU cache,
/// remaps logical token positions against `d_read_page_table`, and invokes `gqa_usm_sparse_decode_256`.
#[expect(
    clippy::too_many_arguments,
    reason = "bridges indexer D2H top-k indices, NVMe cold block streaming, and gqa_usm_sparse_decode_256"
)]
pub(super) fn dispatch_nvme_streamed_sparse_decode(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    m_sparse: usize,
    sparse_budget: usize,
    effective_vram_cap: usize,
    q_rot_base: u64,
    gate_base: Option<u64>,
    attn_out_base: u64,
    n_heads: i32,
    n_kv: i32,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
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
        model.ev_qsa_sync.reset()?;
        model.ws.qsa_count.copy_d2h(
            &model.workspace_arena,
            list,
            &mut hsk.h_qsa_count,
            0,
            m_sparse * 4,
            None,
            &[],
        )?;
        model.ws.qsa_indices.copy_d2h(
            &model.workspace_arena,
            list,
            &mut hsk.h_qsa_indices,
            0,
            m_sparse * sparse_budget * 4,
            Some(&model.ev_qsa_sync),
            &[],
        )?;
    }
    model
        .ev_qsa_sync
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;

    let (row_counts, raw_rows, lru_cap) = {
        let hsk = model
            .host_sparse_kv_slot(slot)
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        let cnt_slice: &[i32] =
            bytemuck::try_cast_slice(&hsk.h_qsa_count.as_bytes()[..m_sparse * 4])
                .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_count"))?;
        let idx_slice: &[i32] =
            bytemuck::try_cast_slice(&hsk.h_qsa_indices.as_bytes()[..m_sparse * sparse_budget * 4])
                .map_err(|_| EngineError::SparseSlotCache("unaligned h_qsa_indices"))?;
        let mut counts = Vec::with_capacity(m_sparse);
        let mut rows = Vec::with_capacity(m_sparse);
        for (r, &raw_cnt) in cnt_slice.iter().enumerate().take(m_sparse) {
            let cnt = raw_cnt.clamp(0, sparse_budget as i32) as usize;
            counts.push(cnt);
            let base = r * sparse_budget;
            rows.push(idx_slice[base..base + cnt].to_vec());
        }
        let lru_cap = hsk.cold_pool.as_ref().map_or(0, QsaColdBlockPool::lru_cap);
        (counts, rows, lru_cap)
    };

    dispatch_nvme_remapped_rows(
        model,
        slot,
        qi,
        &row_counts,
        &raw_rows,
        sparse_budget,
        effective_vram_cap,
        lru_cap,
        q_rot_base,
        gate_base,
        attn_out_base,
        n_heads,
        n_kv,
        gate_type,
    )
}

/// Indexer-free sliding-window fallback for `m_sparse` NVMe-streamed decode/verify rows on slot `0`.
#[expect(
    clippy::too_many_arguments,
    reason = "invokes gqa_usm_sparse_decode_256 with remapped sliding-window rows"
)]
pub(super) fn dispatch_nvme_sliding_window_rows(
    model: &mut LoadedModel,
    qi: usize,
    pos_start: usize,
    m_sparse: usize,
    sparse_budget: usize,
    effective_vram_cap: usize,
    q_rot_base: u64,
    gate_base: Option<u64>,
    attn_out_base: u64,
    n_heads: i32,
    n_kv: i32,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    model.runtime.synchronize_active()?;
    let max_hist = sparse_budget.saturating_sub(1);
    let mut counts = Vec::with_capacity(m_sparse);
    let mut rows = Vec::with_capacity(m_sparse);
    for s in 0..m_sparse {
        let pos_t = pos_start + s;
        let hist_begin = pos_t.saturating_sub(max_hist);
        let raw: Vec<i32> = (hist_begin..=pos_t).map(|p| p as i32).collect();
        counts.push(raw.len());
        rows.push(raw);
    }
    let lru_cap = model
        .host_sparse_kv
        .as_ref()
        .and_then(|h| h.cold_pool.as_ref())
        .map_or(0, QsaColdBlockPool::lru_cap);
    dispatch_nvme_remapped_rows(
        model,
        0,
        qi,
        &counts,
        &rows,
        sparse_budget,
        effective_vram_cap,
        lru_cap,
        q_rot_base,
        gate_base,
        attn_out_base,
        n_heads,
        n_kv,
        gate_type,
    )
}

/// Indexer-free sliding-window fallback for a single NVMe-streamed batched decode slot.
#[expect(
    clippy::too_many_arguments,
    reason = "invokes gqa_usm_sparse_decode_256 with remapped sliding-window positions"
)]
pub(super) fn dispatch_nvme_sliding_window_row_slot(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    pos: usize,
    sparse_budget: usize,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    n_heads: i32,
    n_kv: i32,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    model.runtime.synchronize_active()?;
    let hist_begin = pos.saturating_sub(sparse_budget.saturating_sub(1));
    let raw: Vec<i32> = (hist_begin..=pos).map(|p| p as i32).collect();
    let counts = [raw.len()];
    let rows = [raw];
    let lru_cap = model
        .host_sparse_kv_slot(slot)
        .and_then(|h| h.cold_pool.as_ref())
        .map_or(0, QsaColdBlockPool::lru_cap);
    dispatch_nvme_remapped_rows(
        model,
        slot,
        qi,
        &counts,
        &rows,
        sparse_budget,
        0,
        lru_cap,
        q_rot_addr,
        gate_addr,
        attn_out_addr,
        n_heads,
        n_kv,
        gate_type,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "streams cold pages and dispatches remapped gqa_usm_sparse_decode_256 chunks"
)]
fn dispatch_nvme_remapped_rows(
    model: &mut LoadedModel,
    slot: usize,
    qi: usize,
    row_counts: &[usize],
    raw_rows: &[Vec<i32>],
    sparse_budget: usize,
    effective_vram_cap: usize,
    lru_cap: usize,
    q_rot_base: u64,
    gate_base: Option<u64>,
    attn_out_base: u64,
    n_heads: i32,
    n_kv: i32,
    gate_type: xedeek_l0::AttnGateType,
) -> Result<(), EngineError> {
    let m_sparse = raw_rows.len();
    let q_dim = model.config.q_dim() as usize;
    let n_kvh = model.config.num_key_value_heads as usize;
    let hd = model.config.head_dim as usize;
    let ctx = model.runtime.context().clone();

    let row_slot_stride = (sparse_budget + 15) & !15;
    let d_scratch = model.ws.attn_proj;
    let d_scratch_cap = model.ws.q_rot.addr.saturating_sub(d_scratch.addr) as usize;
    let full_upload_bytes = m_sparse * row_slot_stride * 4 + ROW_COUNTS_ALIGNED_BYTES;
    if d_scratch_cap < full_upload_bytes {
        return Err(EngineError::Runtime(format!(
            "dispatch_nvme_streamed_sparse_decode d_scratch_cap={d_scratch_cap} < upload_bytes={full_upload_bytes}"
        )));
    }
    let need_upload_realloc = model
        .host_sparse_kv_slot(slot)
        .and_then(|h| h.h_qsa_upload_buf.as_ref())
        .is_none_or(|b| b.len() < full_upload_bytes);
    if need_upload_realloc {
        let alloc_bytes = full_upload_bytes.max(262_144);
        if let Some(hsk) = model.host_sparse_kv_slot_mut(slot) {
            hsk.h_qsa_upload_buf = Some(PinnedHostBuffer::alloc_aligned(&ctx, alloc_bytes)?);
        }
    }

    let mut all_cold_pages: Vec<usize> = Vec::new();
    for row in raw_rows {
        for &pos in row {
            if pos >= 0 && (pos as usize) >= effective_vram_cap {
                all_cold_pages.push((pos as usize) / KV_PAGE_TOKENS);
            }
        }
    }
    all_cold_pages.sort_unstable();
    all_cold_pages.dedup();

    let single_batch = all_cold_pages.len() <= lru_cap;
    let (kp_v, ks_v, vp_v, vs_v, pt_v) = {
        let kv = &model.kv_layers[qi];
        (
            kv.k_pages.device_addr(),
            kv.k_scales.device_addr(),
            kv.v_pages.device_addr(),
            kv.v_scales.device_addr(),
            model.kv_page_table_addr(slot),
        )
    };

    let row_ranges: Vec<std::ops::Range<usize>> = if single_batch {
        std::iter::once(0..m_sparse).collect()
    } else {
        (0..m_sparse).map(|r| r..r + 1).collect()
    };

    for (chunk_idx, range) in row_ranges.into_iter().enumerate() {
        if chunk_idx > 0 {
            model.runtime.synchronize_active()?;
        }
        let chunk_m = range.len();
        let row_slots_bytes = chunk_m * row_slot_stride * 4;
        let upload_bytes = row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES;

        let (kp_h, ks_h, vp_h, vs_h, pt_h, used_stage) = {
            let hsk = model
                .host_sparse_kv_slot_mut(slot)
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            let chunk_pages: Vec<usize> = if single_batch {
                all_cold_pages.clone()
            } else {
                let mut pages: Vec<usize> = raw_rows[range.start]
                    .iter()
                    .filter_map(|&p| {
                        (p >= 0 && (p as usize) >= effective_vram_cap)
                            .then_some((p as usize) / KV_PAGE_TOKENS)
                    })
                    .collect();
                pages.sort_unstable();
                pages.dedup();
                pages
            };

            let use_stage = chunk_pages.len() > lru_cap;
            if use_stage {
                let r = range.start;
                let cnt = row_counts[r];
                let pool = hsk
                    .cold_pool
                    .as_mut()
                    .ok_or_else(|| EngineError::Runtime("missing QsaColdBlockPool".into()))?;
                let h_upload = hsk.h_qsa_upload_buf.as_mut().ok_or_else(|| {
                    EngineError::Runtime("h_qsa_upload_buf not initialized".into())
                })?;
                let (h_slots_bytes, h_counts_bytes) =
                    h_upload.as_bytes_mut()[..upload_bytes].split_at_mut(row_slots_bytes);
                let h_row_slots: &mut [i32] = bytemuck::try_cast_slice_mut(h_slots_bytes)
                    .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_slots"))?;
                let h_row_counts: &mut [i32] =
                    bytemuck::try_cast_slice_mut(&mut h_counts_bytes[..4])
                        .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_counts"))?;
                h_row_counts[0] = cnt as i32;
                pack_and_remap_decode_row_via_stage(
                    pool,
                    qi,
                    &raw_rows[r],
                    effective_vram_cap,
                    hsk.host_k_pages[qi].as_bytes_mut(),
                    hsk.host_v_pages[qi].as_bytes_mut(),
                    hsk.host_k_scales[qi].as_bytes_mut(),
                    hsk.host_v_scales[qi].as_bytes_mut(),
                    hsk.stage_k_pages.as_bytes_mut(),
                    hsk.stage_v_pages.as_bytes_mut(),
                    hsk.stage_k_scales.as_bytes_mut(),
                    hsk.stage_v_scales.as_bytes_mut(),
                    n_kvh,
                    hd,
                    &mut h_row_slots[..cnt],
                )?;
                let pt_h = hsk
                    .d_read_page_table
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing d_read_page_table".into()))?
                    .device_addr();
                (
                    pinned_addr(&hsk.stage_k_pages),
                    pinned_addr(&hsk.stage_k_scales),
                    pinned_addr(&hsk.stage_v_pages),
                    pinned_addr(&hsk.stage_v_scales),
                    pt_h,
                    true,
                )
            } else {
                if let Some(ref mut pool) = hsk.cold_pool {
                    pool.ensure_layer_pages_resident(
                        qi,
                        &chunk_pages,
                        hsk.host_k_pages[qi].as_bytes_mut(),
                        hsk.host_v_pages[qi].as_bytes_mut(),
                        hsk.host_k_scales[qi].as_bytes_mut(),
                        hsk.host_v_scales[qi].as_bytes_mut(),
                    )?;
                }
                let h_upload = hsk.h_qsa_upload_buf.as_mut().ok_or_else(|| {
                    EngineError::Runtime("h_qsa_upload_buf not initialized".into())
                })?;
                let (h_slots_bytes, h_counts_bytes) =
                    h_upload.as_bytes_mut()[..upload_bytes].split_at_mut(row_slots_bytes);
                let h_row_slots: &mut [i32] = bytemuck::try_cast_slice_mut(h_slots_bytes)
                    .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_slots"))?;
                let h_row_counts: &mut [i32] =
                    bytemuck::try_cast_slice_mut(&mut h_counts_bytes[..chunk_m * 4])
                        .map_err(|_| EngineError::SparseSlotCache("unaligned upload row_counts"))?;
                let pool = hsk
                    .cold_pool
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing QsaColdBlockPool".into()))?;
                for (local_r, r) in range.clone().enumerate() {
                    let cnt = row_counts[r];
                    h_row_counts[local_r] = cnt as i32;
                    let dst_start = local_r * row_slot_stride;
                    pool.remap_positions_for_decode(
                        qi,
                        &raw_rows[r],
                        effective_vram_cap,
                        &mut h_row_slots[dst_start..dst_start + cnt],
                    )?;
                }
                let pt_h = hsk
                    .d_read_page_table
                    .as_ref()
                    .ok_or_else(|| EngineError::Runtime("missing d_read_page_table".into()))?
                    .device_addr();
                (
                    pinned_addr(&hsk.host_k_pages[qi]),
                    pinned_addr(&hsk.host_k_scales[qi]),
                    pinned_addr(&hsk.host_v_pages[qi]),
                    pinned_addr(&hsk.host_v_scales[qi]),
                    pt_h,
                    false,
                )
            }
        };

        let list = model.runtime.compute()?;
        let h_upload = if slot == 0 {
            model.host_sparse_kv.as_ref()
        } else {
            model
                .extra_host_sparse_kv
                .get(slot - 1)
                .and_then(Option::as_ref)
        }
        .and_then(|h| h.h_qsa_upload_buf.as_ref())
        .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf missing".into()))?;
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
        let row_byte_off = (range.start * q_dim * 2) as u64;
        if chunk_m <= crate::flash_next::prep::budget::MAX_VERIFY_M {
            xedeek_l0::AttnKernels::new(&model.catalog).gqa_usm_sparse_decode_256_split(
                list,
                q_rot_base + row_byte_off,
                gate_base.map(|a| a + row_byte_off),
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
                d_scratch.addr,
                d_row_counts,
                row_slot_stride as i32,
                model.ws.gqa_split_scratch.addr,
                attn_out_base + row_byte_off,
                chunk_m as i32,
                n_heads,
                n_kv,
                gate_type,
                None,
                &[],
            )?;
        } else {
            gqa_usm_sparse_decode_256(
                &model.catalog,
                list,
                q_rot_base + row_byte_off,
                gate_base.map(|a| a + row_byte_off),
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
                d_scratch.addr,
                d_row_counts,
                row_slot_stride as i32,
                attn_out_base + row_byte_off,
                chunk_m as i32,
                n_heads,
                n_kv,
                gate_type,
            )?;
        }
        if used_stage {
            // `stage_{k,v}` is shared across QSA layers, so ensure this GPU read completes before
            // a subsequent layer or row can reuse the staging buffer.
            model.runtime.synchronize_active()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prep::qsa_cold_pool::QsaColdPoolConfig;

    const TEST_N_KVH: usize = 2;
    const TEST_HD: usize = 32;
    const TEST_PAGE_K_B: usize = TEST_N_KVH * KV_PAGE_TOKENS * TEST_HD;
    const TEST_PAGE_S_B: usize = TEST_N_KVH * KV_PAGE_TOKENS * 2;

    fn page_pattern(lpage: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let seed = (lpage as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let fill = |len: usize, salt: u64| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    let v = seed
                        .wrapping_add(salt)
                        .wrapping_add((i as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
                    ((v >> 24) ^ (v >> 56) ^ (i as u64)) as u8
                })
                .collect()
        };
        (
            fill(TEST_PAGE_K_B, 0x11),
            fill(TEST_PAGE_K_B, 0x22),
            fill(TEST_PAGE_S_B, 0x33),
            fill(TEST_PAGE_S_B, 0x44),
        )
    }

    struct OverflowFixture {
        pool: QsaColdBlockPool,
        host_k: Vec<u8>,
        host_v: Vec<u8>,
        host_ks: Vec<u8>,
        host_vs: Vec<u8>,
    }

    impl OverflowFixture {
        /// Builds a pool with `write_ring = 16, window = 32 => lru_cap = 16`, populates
        /// `num_pages` logical pages (`0..num_pages`), and spills everything except the last
        /// 16 write-ring pages to NVMe.
        fn build(num_pages: usize, vram_cap_pages: usize) -> Self {
            let mut pool = QsaColdBlockPool::new(&QsaColdPoolConfig {
                spill_root: std::env::temp_dir(),
                num_kv_layers: 1,
                max_pages: num_pages.max(64),
                vram_cap_pages,
                page_k_b: TEST_PAGE_K_B,
                page_s_b: TEST_PAGE_S_B,
                write_ring_pages: 16,
                window_pages: 32,
            })
            .expect("create overflow fixture pool");
            let write_pt = pool.build_write_page_table();
            let mut host_k = vec![0u8; pool.window_pages() * TEST_PAGE_K_B];
            let mut host_v = vec![0u8; pool.window_pages() * TEST_PAGE_K_B];
            let mut host_ks = vec![0u8; pool.window_pages() * TEST_PAGE_S_B];
            let mut host_vs = vec![0u8; pool.window_pages() * TEST_PAGE_S_B];
            for (lpage, &slot_i32) in write_pt.iter().enumerate().take(num_pages) {
                let mut ks_in = [host_k.as_mut_slice()];
                let mut vs_in = [host_v.as_mut_slice()];
                let mut ksc_in = [host_ks.as_mut_slice()];
                let mut vsc_in = [host_vs.as_mut_slice()];
                pool.prepare_write_range(
                    lpage * KV_PAGE_TOKENS,
                    KV_PAGE_TOKENS,
                    &mut ks_in,
                    &mut vs_in,
                    &mut ksc_in,
                    &mut vsc_in,
                )
                .expect("prepare_write_range");
                let slot = slot_i32 as usize;
                let (pk, pv, pks, pvs) = page_pattern(lpage);
                host_k[slot * TEST_PAGE_K_B..(slot + 1) * TEST_PAGE_K_B].copy_from_slice(&pk);
                host_v[slot * TEST_PAGE_K_B..(slot + 1) * TEST_PAGE_K_B].copy_from_slice(&pv);
                host_ks[slot * TEST_PAGE_S_B..(slot + 1) * TEST_PAGE_S_B].copy_from_slice(&pks);
                host_vs[slot * TEST_PAGE_S_B..(slot + 1) * TEST_PAGE_S_B].copy_from_slice(&pvs);
            }
            Self {
                pool,
                host_k,
                host_v,
                host_ks,
                host_vs,
            }
        }
    }

    fn build_reference_stage(positions: &[i32]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let stage_pages = positions.len().div_ceil(KV_PAGE_TOKENS).max(1);
        let mut rk = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut rv = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut rks = vec![0u8; stage_pages * TEST_PAGE_S_B];
        let mut rvs = vec![0u8; stage_pages * TEST_PAGE_S_B];
        for (dst_i, &pos_i32) in positions.iter().enumerate() {
            let pos = pos_i32 as usize;
            let (pk, pv, pks, pvs) = page_pattern(pos / KV_PAGE_TOKENS);
            let src_off = pos % KV_PAGE_TOKENS;
            let dst_page = dst_i / KV_PAGE_TOKENS;
            let dst_off = dst_i % KV_PAGE_TOKENS;
            for h in 0..TEST_N_KVH {
                let sk = (h * KV_PAGE_TOKENS + src_off) * TEST_HD;
                let ss = (h * KV_PAGE_TOKENS + src_off) * 2;
                let dk = dst_page * TEST_PAGE_K_B + (h * KV_PAGE_TOKENS + dst_off) * TEST_HD;
                let ds = dst_page * TEST_PAGE_S_B + (h * KV_PAGE_TOKENS + dst_off) * 2;
                rk[dk..dk + TEST_HD].copy_from_slice(&pk[sk..sk + TEST_HD]);
                rv[dk..dk + TEST_HD].copy_from_slice(&pv[sk..sk + TEST_HD]);
                rks[ds..ds + 2].copy_from_slice(&pks[ss..ss + 2]);
                rvs[ds..ds + 2].copy_from_slice(&pvs[ss..ss + 2]);
            }
        }
        (rk, rv, rks, rvs)
    }

    fn assert_stage_remapped_matches_reference(
        read_pt: &[i32],
        stage_k: &[u8],
        stage_v: &[u8],
        stage_ks: &[u8],
        stage_vs: &[u8],
        logical_pos: usize,
        remapped_pos: i32,
    ) {
        let remapped = remapped_pos as usize;
        let phys_page = read_pt[remapped / KV_PAGE_TOKENS] as usize;
        let toff = remapped % KV_PAGE_TOKENS;
        let (pk, pv, pks, pvs) = page_pattern(logical_pos / KV_PAGE_TOKENS);
        let src_off = logical_pos % KV_PAGE_TOKENS;
        for h in 0..TEST_N_KVH {
            let sk = (h * KV_PAGE_TOKENS + src_off) * TEST_HD;
            let ss = (h * KV_PAGE_TOKENS + src_off) * 2;
            let dk = phys_page * TEST_PAGE_K_B + (h * KV_PAGE_TOKENS + toff) * TEST_HD;
            let ds = phys_page * TEST_PAGE_S_B + (h * KV_PAGE_TOKENS + toff) * 2;
            assert_eq!(&stage_k[dk..dk + TEST_HD], &pk[sk..sk + TEST_HD]);
            assert_eq!(&stage_v[dk..dk + TEST_HD], &pv[sk..sk + TEST_HD]);
            assert_eq!(&stage_ks[ds..ds + 2], &pks[ss..ss + 2]);
            assert_eq!(&stage_vs[ds..ds + 2], &pvs[ss..ss + 2]);
        }
    }

    #[test]
    fn gather_cold_positions_chunked_handles_unique_pages_exceeding_lru_cap() {
        // 64 pages total (pages 0..48 spilled to NVMe, 48..64 live in write ring), lru_cap = 16.
        let mut fx = OverflowFixture::build(64, 4);
        assert_eq!(fx.pool.lru_cap(), 16);

        // Pre-warm 2 spilled pages (pages 1 and 5) in LRU so the test covers all 3 sources
        // simultaneously: pre-cached LRU + live write ring (page 63) + 40 uncached NVMe pages (> 2x lru_cap!).
        fx.pool
            .ensure_layer_pages_resident(
                0,
                &[1, 5],
                &mut fx.host_k,
                &mut fx.host_v,
                &mut fx.host_ks,
                &mut fx.host_vs,
            )
            .expect("prewarm pages 1 and 5");

        let positions: Vec<i32> = (0..42)
            .map(|p| (p * KV_PAGE_TOKENS + (p % 17)) as i32)
            .chain(std::iter::once((63 * KV_PAGE_TOKENS + 9) as i32))
            .collect();
        let stage_pages = positions.len().div_ceil(KV_PAGE_TOKENS);
        let mut stage_k = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut stage_v = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut stage_ks = vec![0u8; stage_pages * TEST_PAGE_S_B];
        let mut stage_vs = vec![0u8; stage_pages * TEST_PAGE_S_B];

        gather_cold_positions_chunked(
            &mut fx.pool,
            0,
            &positions,
            &mut fx.host_k,
            &mut fx.host_v,
            &mut fx.host_ks,
            &mut fx.host_vs,
            &mut stage_k,
            &mut stage_v,
            &mut stage_ks,
            &mut stage_vs,
            TEST_N_KVH,
            TEST_HD,
        )
        .expect("chunked gather across 43 unique pages (> lru_cap=16)");

        let (ref_k, ref_v, ref_ks, ref_vs) = build_reference_stage(&positions);
        assert_eq!(stage_k, ref_k);
        assert_eq!(stage_v, ref_v);
        assert_eq!(stage_ks, ref_ks);
        assert_eq!(stage_vs, ref_vs);
    }

    #[test]
    fn pack_and_remap_decode_row_via_stage_handles_unique_pages_exceeding_lru_cap() {
        // 64 pages total, vram_cap_pages = 4 (tokens 0..256 in VRAM), lru_cap = 16.
        let mut fx = OverflowFixture::build(64, 4);
        let read_pt = fx.pool.build_read_page_table();
        let vram_cap_tokens = 4 * KV_PAGE_TOKENS;

        // Build a single decode row with:
        // - 2 VRAM tokens (< 256): 7 and 200
        // - 40 distinct cold pages (pages 4..44, far exceeding lru_cap = 16) + 1 duplicate cold token + 1 ring token (page 63).
        let mut raw_row: Vec<i32> = vec![7, 200];
        raw_row.extend((4..44).map(|p| (p * KV_PAGE_TOKENS + (p % 13)) as i32));
        raw_row.push((4 * KV_PAGE_TOKENS + 4) as i32); // duplicate of page 4 token
        raw_row.push((63 * KV_PAGE_TOKENS + 31) as i32);

        let stage_pages = raw_row.len().div_ceil(KV_PAGE_TOKENS);
        let mut stage_k = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut stage_v = vec![0u8; stage_pages * TEST_PAGE_K_B];
        let mut stage_ks = vec![0u8; stage_pages * TEST_PAGE_S_B];
        let mut stage_vs = vec![0u8; stage_pages * TEST_PAGE_S_B];
        let mut remapped = vec![0i32; raw_row.len()];

        pack_and_remap_decode_row_via_stage(
            &mut fx.pool,
            0,
            &raw_row,
            vram_cap_tokens,
            &mut fx.host_k,
            &mut fx.host_v,
            &mut fx.host_ks,
            &mut fx.host_vs,
            &mut stage_k,
            &mut stage_v,
            &mut stage_ks,
            &mut stage_vs,
            TEST_N_KVH,
            TEST_HD,
            &mut remapped,
        )
        .expect("stage-backed decode remap across 41 unique cold pages (> lru_cap=16)");

        // VRAM tokens stay untouched (< vram_cap_tokens).
        assert_eq!(remapped[0], 7);
        assert_eq!(remapped[1], 200);
        // Duplicate cold token maps to the exact same packed slot as its first occurrence.
        assert_eq!(remapped[42], remapped[2]);
        // Every sampled cold token resolves via `read_pt` into `stage_*` bit-exact!
        assert!(remapped[2] as usize >= vram_cap_tokens);
        assert!(remapped[21] as usize >= vram_cap_tokens);
        assert!(remapped[41] as usize >= vram_cap_tokens);
        assert!(remapped[43] as usize >= vram_cap_tokens);
        assert_stage_remapped_matches_reference(
            &read_pt,
            &stage_k,
            &stage_v,
            &stage_ks,
            &stage_vs,
            raw_row[2] as usize,
            remapped[2],
        );
        assert_stage_remapped_matches_reference(
            &read_pt,
            &stage_k,
            &stage_v,
            &stage_ks,
            &stage_vs,
            raw_row[21] as usize,
            remapped[21],
        );
        assert_stage_remapped_matches_reference(
            &read_pt,
            &stage_k,
            &stage_v,
            &stage_ks,
            &stage_vs,
            raw_row[41] as usize,
            remapped[41],
        );
        assert_stage_remapped_matches_reference(
            &read_pt,
            &stage_k,
            &stage_v,
            &stage_ks,
            &stage_vs,
            raw_row[43] as usize,
            remapped[43],
        );
    }
}
