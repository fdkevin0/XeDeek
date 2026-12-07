//! NVMe-streamed QSA cold KV dispatch, gather, and VRAM-prefix upload helpers.

use xedeek_core::quant::kv_q4::KvQ4G32Spec;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::PinnedHostBuffer;

use crate::flash_next::kernels::gqa_usm_sparse_decode_256;
use crate::flash_next::model_types::{LoadedModel, QsaHostSparseKv};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::gather_host_kv_tokens;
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

/// Gathers selected logical tokens from host-pinned KV into staging buffers, streaming
/// any missing cold pages from NVMe when `hsk.cold_pool` is active.
pub(super) fn gather_host_kv_for_layer(
    hsk: &mut QsaHostSparseKv,
    qi: usize,
    n_kvh: usize,
    hd: usize,
) -> Result<(), EngineError> {
    if hsk.cold_pool.is_some() {
        let pages: Vec<usize> = hsk
            .qsa_sel_scratch
            .iter()
            .filter_map(|&p| (p >= 0).then_some((p as usize) / KV_PAGE_TOKENS))
            .collect();
        let mut remapped = Vec::with_capacity(hsk.qsa_sel_scratch.len());
        if let Some(ref mut pool) = hsk.cold_pool {
            pool.ensure_layer_pages_resident(
                qi,
                &pages,
                hsk.host_k_pages[qi].as_bytes_mut(),
                hsk.host_v_pages[qi].as_bytes_mut(),
                hsk.host_k_scales[qi].as_bytes_mut(),
                hsk.host_v_scales[qi].as_bytes_mut(),
            )?;
            pool.remap_positions_for_gather(qi, &hsk.qsa_sel_scratch, &mut remapped)?;
        }
        return gather_host_kv_tokens(
            hsk.host_k_pages[qi].as_bytes(),
            as_u16_slice(hsk.host_k_scales[qi].as_bytes())?,
            hsk.host_v_pages[qi].as_bytes(),
            as_u16_slice(hsk.host_v_scales[qi].as_bytes())?,
            hsk.stage_k_pages.as_bytes_mut(),
            as_u16_slice_mut(hsk.stage_k_scales.as_bytes_mut())?,
            hsk.stage_v_pages.as_bytes_mut(),
            as_u16_slice_mut(hsk.stage_v_scales.as_bytes_mut())?,
            &remapped,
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

    let single_batch = m_sparse == 1 || all_cold_pages.len() <= lru_cap;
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

        let (kp_h, ks_h, vp_h, vs_h, pt_h) = {
            let hsk = model
                .host_sparse_kv_slot_mut(slot)
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            let chunk_pages: Vec<usize> = if single_batch {
                all_cold_pages.clone()
            } else {
                raw_rows[range.start]
                    .iter()
                    .filter_map(|&p| {
                        (p >= 0 && (p as usize) >= effective_vram_cap)
                            .then_some((p as usize) / KV_PAGE_TOKENS)
                    })
                    .collect()
            };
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
            let h_upload = hsk
                .h_qsa_upload_buf
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf not initialized".into()))?;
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
            )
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
    Ok(())
}
