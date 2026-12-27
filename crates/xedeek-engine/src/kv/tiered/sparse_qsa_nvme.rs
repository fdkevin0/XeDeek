//! NVMe-streamed QSA cold KV dispatch, chunked gather, and VRAM-prefix upload helpers.

use std::collections::{BTreeMap, HashMap};

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    DeviceArena, Event, ImmediateList, KernelCatalog, L0Runtime, PagedKvBufs, PinnedHostBuffer,
};

use crate::causal_target::DevSlice;
use crate::kv::paged::QsaLayerKvBuffers;
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;
use EngineError::SparseSlotCache as CacheErr;

use super::host_sparse::QsaHostSparseKv;
use super::qsa_cold_pool::QsaColdBlockPool;
use super::sparse_slot_cache::gather_kv_byte_pairs;

pub(super) const ROW_COUNTS_ALIGNED_BYTES: usize = 64;

/// Attention row operands for sparse QSA decode/verify execution.
#[derive(Clone, Copy)]
pub(crate) struct SparseAttnRow {
    pub(crate) q_rot: u64,
    pub(crate) gate: Option<u64>,
    pub(crate) attn_out: u64,
    pub(crate) pos_start: usize,
    pub(crate) m: usize,
}

/// Concrete borrowed runtime environment for tiered VRAM + Host-USM + NVMe QSA KV execution.
pub(crate) struct TieredKvEnv<'a> {
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) kv_quant: KvQuantMode,
    pub(crate) qsa_vram_cap_tokens: usize,
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) runtime: &'a mut L0Runtime,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ev_qsa_sync: &'a Event,
    /// `[qsa_indices, qsa_count, upload_scratch]`.
    pub(crate) scratch: [DevSlice; 3],
    /// `(upload_scratch_cap, gqa_split_scratch)`.
    pub(crate) scratch_meta: (usize, u64),
    pub(crate) kv_layers: &'a mut [QsaLayerKvBuffers],
    pub(crate) d_kv_page_table: u64,
    pub(crate) hsk: &'a mut QsaHostSparseKv,
}

#[inline]
pub(super) fn env_kv_strides(env: &TieredKvEnv<'_>) -> (usize, usize) {
    crate::kv::paged::kv_page_byte_strides(
        env.kv_quant,
        env.cfg.num_key_value_heads as usize,
        env.cfg.head_dim as usize,
    )
}

#[inline]
pub(super) fn env_vram_bufs(env: &TieredKvEnv<'_>, qi: usize) -> PagedKvBufs {
    env.kv_layers[qi].paged_bufs(env.d_kv_page_table)
}

macro_rules! kv4 {
    ($h:expr, $q:expr, $m:ident) => {
        [
            $h.host_k_pages[$q].$m(),
            $h.host_v_pages[$q].$m(),
            $h.host_k_scales[$q].$m(),
            $h.host_v_scales[$q].$m(),
        ]
    };
    (stage $h:expr) => {
        [
            $h.stage_k_pages.as_bytes_mut(),
            $h.stage_v_pages.as_bytes_mut(),
            $h.stage_k_scales.as_bytes_mut(),
            $h.stage_v_scales.as_bytes_mut(),
        ]
    };
}

pub(super) fn copy_kv_h2d_pages(
    list: &mut ImmediateList,
    kv: &mut QsaLayerKvBuffers,
    src: [&PinnedHostBuffer; 4],
    (dp, sp, n): (usize, usize, usize),
    (pk, ps): (usize, usize),
) -> Result<(), EngineError> {
    for (dev, host, st) in [
        (&mut kv.k_pages, src[0], pk),
        (&mut kv.v_pages, src[1], pk),
        (&mut kv.k_scales, src[2], ps),
        (&mut kv.v_scales, src[3], ps),
    ] {
        list.copy_h2d_at(dev, dp * st, host, sp * st, n * st, None, &[])?;
    }
    Ok(())
}

/// Copies GPU indexer `(qsa_count, qsa_indices)` to host (or inserts a barrier if `!copy_indices`)
/// and waits on `ev_qsa_sync`.
pub(super) fn sync_qsa_indexer_d2h(
    env: &mut TieredKvEnv<'_>,
    m: usize,
    budget: usize,
    copy_indices: bool,
) -> Result<(), EngineError> {
    {
        let list = env.runtime.compute()?;
        env.ev_qsa_sync.reset()?;
        if copy_indices {
            let (arena, ev) = (&*env.ws_arena, Some(env.ev_qsa_sync));
            env.scratch[1].copy_d2h(arena, list, &mut env.hsk.h_qsa_count, 0, m * 4, None, &[])?;
            env.scratch[0].copy_d2h(
                arena,
                list,
                &mut env.hsk.h_qsa_indices,
                0,
                m * budget * 4,
                ev,
                &[],
            )?;
        } else {
            list.barrier(Some(env.ev_qsa_sync), &[])?;
        }
    }
    Ok(env.ev_qsa_sync.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?)
}

pub(super) fn ensure_qsa_upload_buf(
    env: &mut TieredKvEnv<'_>,
    upload_bytes: usize,
    sync_on_realloc: bool,
) -> Result<(), EngineError> {
    if env.scratch_meta.0 < upload_bytes {
        return Err(EngineError::Runtime(format!(
            "qsa upload d_scratch_cap={} < {upload_bytes}",
            env.scratch_meta.0
        )));
    }
    if env
        .hsk
        .h_qsa_upload_buf
        .as_ref()
        .is_none_or(|b| b.len() < upload_bytes)
    {
        if sync_on_realloc {
            env.runtime.synchronize_active()?;
        }
        let ctx = env.runtime.context().clone();
        env.hsk.h_qsa_upload_buf = Some(PinnedHostBuffer::alloc_aligned(
            &ctx,
            upload_bytes.max(262_144),
        )?);
    }
    Ok(())
}

pub(super) fn split_upload_i32_mut(
    buf: &mut PinnedHostBuffer,
    row_slots_bytes: usize,
    counts_len: usize,
) -> Result<(&mut [i32], &mut [i32]), EngineError> {
    let (sb, cb) = buf.as_bytes_mut()[..row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES]
        .split_at_mut(row_slots_bytes);
    Ok((
        bytemuck::try_cast_slice_mut(sb).map_err(|_| CacheErr("unaligned upload row_slots"))?,
        bytemuck::try_cast_slice_mut(&mut cb[..counts_len * 4])
            .map_err(|_| CacheErr("unaligned upload row_counts"))?,
    ))
}

pub(super) fn dispatch_usm_sparse_decode(
    env: &mut TieredKvEnv<'_>,
    (row, vram_cap, row_off): (SparseAttnRow, usize, u64),
    (vram, host): (PagedKvBufs, PagedKvBufs),
    (d_idx, d_cnt, stride, m_sparse): (u64, u64, usize, usize),
) -> Result<(), EngineError> {
    let (cfg, list) = (env.cfg, env.runtime.compute()?);
    Ok(
        xedeek_l0::AttnKernels::new(env.catalog).gqa_usm_sparse_decode_256_split(
            list,
            &xedeek_l0::GqaUsmSparseDecode256Params {
                q_rot: row.q_rot + row_off,
                attn_gate: row.gate.map_or(0, |a| a + row_off),
                k_pages_v: vram.k_pages,
                k_scales_v: vram.k_scales,
                v_pages_v: vram.v_pages,
                v_scales_v: vram.v_scales,
                page_table_v: vram.page_table,
                k_pages_h: host.k_pages,
                k_scales_h: host.k_scales,
                v_pages_h: host.v_pages,
                v_scales_h: host.v_scales,
                page_table_h: host.page_table,
                row_slots: d_idx,
                row_counts: d_cnt,
                out: row.attn_out + row_off,
                m: m_sparse as i32,
                n_heads: cfg.num_attention_heads as i32,
                n_kv_heads: cfg.num_key_value_heads as i32,
                row_slot_stride: stride as i32,
                vram_cap_tokens: vram_cap as i32,
                ..Default::default()
            },
            cfg.mixer.attn_gate_type,
            env.kv_quant,
            env.scratch_meta.1,
            None,
            &[],
        )?,
    )
}

pub(super) fn upload_and_dispatch_usm(
    env: &mut TieredKvEnv<'_>,
    meta: (SparseAttnRow, usize, u64),
    kv: (PagedKvBufs, PagedKvBufs),
    (row_slots_bytes, stride, chunk_m): (usize, usize, usize),
) -> Result<(), EngineError> {
    let d_scratch = env.scratch[2];
    {
        let list = env.runtime.compute()?;
        let h_up = env
            .hsk
            .h_qsa_upload_buf
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf missing".into()))?;
        d_scratch.copy_h2d(
            env.ws_arena,
            list,
            h_up,
            0,
            row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES,
            None,
            &[],
        )?;
    }
    dispatch_usm_sparse_decode(
        env,
        meta,
        kv,
        (
            d_scratch.addr(),
            d_scratch.addr() + row_slots_bytes as u64,
            stride,
            chunk_m,
        ),
    )
}

fn gather_cold_positions_chunked(
    pool: &mut QsaColdBlockPool,
    qi: usize,
    positions: &[i32],
    host: &mut [&mut [u8]; 4],
    stage: &mut [&mut [u8]; 4],
    dims: (usize, usize),
) -> Result<(), EngineError> {
    if positions.is_empty() {
        return Ok(());
    }
    let lru_cap = pool.lru_cap().max(1);
    let (mut resident, mut missing) = (Vec::new(), BTreeMap::<usize, Vec<(usize, usize)>>::new());
    for (dst_idx, &p_i32) in positions.iter().enumerate() {
        let pos = usize::try_from(p_i32)
            .map_err(|_| CacheErr("negative token position in chunked cold gather"))?;
        let (lp, toff) = (pos / KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS);
        if let Some(phys) = pool.resident_slot_of(qi, lp) {
            resident.push((phys * KV_PAGE_TOKENS + toff, dst_idx));
        } else {
            missing.entry(lp).or_default().push((toff, dst_idx));
        }
    }
    if !resident.is_empty() {
        gather_kv_byte_pairs([host[0], host[1], host[2], host[3]], stage, &resident, dims)?;
    }
    let missing_pages: Vec<usize> = missing.keys().copied().collect();
    let mut pairs = Vec::new();
    for chunk in missing_pages.chunks(lru_cap) {
        pool.ensure_layer_pages_resident(qi, chunk, host)?;
        pairs.clear();
        for &lp in chunk {
            let phys = pool
                .resident_slot_of(qi, lp)
                .ok_or(CacheErr("cold QSA page missing after chunked load"))?;
            if let Some(entries) = missing.get(&lp) {
                pairs.extend(
                    entries
                        .iter()
                        .map(|&(toff, d)| (phys * KV_PAGE_TOKENS + toff, d)),
                );
            }
        }
        gather_kv_byte_pairs([host[0], host[1], host[2], host[3]], stage, &pairs, dims)?;
    }
    Ok(())
}

fn pack_and_remap_decode_row_via_stage(
    pool: &mut QsaColdBlockPool,
    (qi, vram_cap, dims): (usize, usize, (usize, usize)),
    raw_row: &[i32],
    host: &mut [&mut [u8]; 4],
    stage: &mut [&mut [u8]; 4],
    out: &mut [i32],
) -> Result<(), EngineError> {
    if out.len() < raw_row.len() {
        return Err(CacheErr("stage decode remap output slice too small"));
    }
    let (mut cold_to_packed, mut unique_cold) = (HashMap::new(), Vec::new());
    for &p in raw_row {
        if p >= 0 && (p as usize) >= vram_cap {
            cold_to_packed.entry(p).or_insert_with(|| {
                unique_cold.push(p);
                unique_cold.len() - 1
            });
        }
    }
    if unique_cold.len().div_ceil(KV_PAGE_TOKENS) > pool.window_pages() {
        return Err(CacheErr("stage-packed cold tokens exceed window_pages"));
    }
    gather_cold_positions_chunked(pool, qi, &unique_cold, host, stage, dims)?;
    let vram_base = pool.vram_cap_pages() * KV_PAGE_TOKENS;
    for (&p, dst) in raw_row.iter().zip(out.iter_mut()) {
        *dst = if p < 0 || (p as usize) < vram_cap {
            p
        } else {
            (vram_base + cold_to_packed[&p]) as i32
        };
    }
    Ok(())
}

/// Gathers selected logical tokens from host-pinned KV into staging buffers.
pub(super) fn gather_host_kv_for_layer(
    hsk: &mut QsaHostSparseKv,
    qi: usize,
    dims: (usize, usize),
) -> Result<(), EngineError> {
    let mut stage = kv4!(stage hsk);
    if let Some(ref mut pool) = hsk.cold_pool {
        let mut host = kv4!(hsk, qi, as_bytes_mut);
        return gather_cold_positions_chunked(
            pool,
            qi,
            &hsk.qsa_sel_scratch,
            &mut host,
            &mut stage,
            dims,
        );
    }
    let pairs: Vec<_> = hsk
        .qsa_sel_scratch
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            usize::try_from(p)
                .map(|u| (u, i))
                .map_err(|_| CacheErr("negative token position"))
        })
        .collect::<Result<_, _>>()?;
    gather_kv_byte_pairs(kv4!(hsk, qi, as_bytes), &mut stage, &pairs, dims)
}

/// Restores `[0..n_pages)` for layer `qi` from either NVMe cold pool or contiguous Host-USM into VRAM.
pub(super) fn upload_vram_prefix_layer(
    env: &mut TieredKvEnv<'_>,
    qi: usize,
    n_pages: usize,
) -> Result<(), EngineError> {
    if n_pages == 0 {
        return Ok(());
    }
    let strides @ (pk, ps) = env_kv_strides(env);
    if !env.hsk.is_nvme_streaming() {
        let list = env.runtime.compute()?;
        return copy_kv_h2d_pages(
            list,
            &mut env.kv_layers[qi],
            env.hsk.planes(Some(qi)),
            (0, 0, n_pages),
            strides,
        );
    }
    let stage_pages = (env.hsk.stage_k_pages.len() / pk).max(1);
    let mut p_off = 0usize;
    while p_off < n_pages {
        let chunk = (n_pages - p_off).min(stage_pages);
        {
            let h = &mut *env.hsk;
            let pool = h
                .cold_pool
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing QsaColdBlockPool".into()))?;
            let mut st = [
                &mut h.stage_k_pages.as_bytes_mut()[..chunk * pk],
                &mut h.stage_v_pages.as_bytes_mut()[..chunk * pk],
                &mut h.stage_k_scales.as_bytes_mut()[..chunk * ps],
                &mut h.stage_v_scales.as_bytes_mut()[..chunk * ps],
            ];
            pool.read_logical_planes(qi, p_off, chunk, kv4!(h, qi, as_bytes), &mut st)?;
        }
        let list = env.runtime.compute()?;
        copy_kv_h2d_pages(
            list,
            &mut env.kv_layers[qi],
            env.hsk.planes(None),
            (p_off, 0, chunk),
            strides,
        )?;
        list.synchronize()?;
        p_off += chunk;
    }
    Ok(())
}

fn collect_nvme_raw_rows(
    env: &mut TieredKvEnv<'_>,
    budget: usize,
    pos_start: usize,
    m_sparse: usize,
    use_indexer: bool,
) -> Result<Vec<Vec<i32>>, EngineError> {
    if !use_indexer {
        env.runtime.synchronize_active()?;
        let max_hist = budget.saturating_sub(1);
        return Ok((0..m_sparse)
            .map(|s| {
                ((pos_start + s).saturating_sub(max_hist)..=(pos_start + s))
                    .map(|p| p as i32)
                    .collect()
            })
            .collect());
    }
    sync_qsa_indexer_d2h(env, m_sparse, budget, true)?;
    let cnts: &[i32] = bytemuck::try_cast_slice(&env.hsk.h_qsa_count.as_bytes()[..m_sparse * 4])
        .map_err(|_| CacheErr("unaligned h_qsa_count"))?;
    let idxs: &[i32] =
        bytemuck::try_cast_slice(&env.hsk.h_qsa_indices.as_bytes()[..m_sparse * budget * 4])
            .map_err(|_| CacheErr("unaligned h_qsa_indices"))?;
    Ok(cnts
        .iter()
        .enumerate()
        .take(m_sparse)
        .map(|(r, &c)| idxs[r * budget..r * budget + c.clamp(0, budget as i32) as usize].to_vec())
        .collect())
}

fn collect_cold_pages(rows: &[Vec<i32>], vram_cap: usize) -> Vec<usize> {
    let mut pages: Vec<_> = rows
        .iter()
        .flatten()
        .filter_map(|&p| {
            (p >= 0 && (p as usize) >= vram_cap).then_some((p as usize) / KV_PAGE_TOKENS)
        })
        .collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

fn gather_cold_positions_frozen_no_evict(
    pool: &mut QsaColdBlockPool,
    qi: usize,
    positions: &[i32],
    host: [&[u8]; 4],
    stage: &mut [&mut [u8]; 4],
    dims: (usize, usize),
    (pk, ps): (usize, usize),
) -> Result<(), EngineError> {
    if positions.is_empty() {
        return Ok(());
    }
    let (mut resident, mut missing) = (Vec::new(), BTreeMap::<usize, Vec<(usize, usize)>>::new());
    for (dst_idx, &p_i32) in positions.iter().enumerate() {
        let pos = usize::try_from(p_i32)
            .map_err(|_| CacheErr("negative token position in frozen cold gather"))?;
        let (lp, toff) = (pos / KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS);
        if let Some(phys) = pool.resident_slot_of(qi, lp) {
            resident.push((phys * KV_PAGE_TOKENS + toff, dst_idx));
        } else {
            missing.entry(lp).or_default().push((toff, dst_idx));
        }
    }
    if !resident.is_empty() {
        gather_kv_byte_pairs(host, stage, &resident, dims)?;
    }
    if missing.is_empty() {
        return Ok(());
    }
    let (mut dk, mut dv, mut dks, mut dvs) =
        (vec![0u8; pk], vec![0u8; pk], vec![0u8; ps], vec![0u8; ps]);
    for (lp, entries) in missing {
        pool.read_logical_planes(qi, lp, 1, host, &mut [&mut dk, &mut dv, &mut dks, &mut dvs])?;
        gather_kv_byte_pairs([&dk, &dv, &dks, &dvs], stage, &entries, dims)?;
    }
    Ok(())
}

fn pack_and_remap_decode_row_via_stage_frozen(
    pool: &mut QsaColdBlockPool,
    (qi, vram_cap, dims, strides): (usize, usize, (usize, usize), (usize, usize)),
    raw_row: &[i32],
    host: [&[u8]; 4],
    stage: &mut [&mut [u8]; 4],
    out: &mut [i32],
) -> Result<(), EngineError> {
    if out.len() < raw_row.len() {
        return Err(CacheErr("stage decode remap output slice too small"));
    }
    let (mut cold_to_packed, mut unique_cold) = (HashMap::new(), Vec::new());
    for &p in raw_row {
        if p >= 0 && (p as usize) >= vram_cap {
            cold_to_packed.entry(p).or_insert_with(|| {
                unique_cold.push(p);
                unique_cold.len() - 1
            });
        }
    }
    if unique_cold.len().div_ceil(KV_PAGE_TOKENS) > pool.window_pages() {
        return Err(CacheErr("stage-packed cold tokens exceed window_pages"));
    }
    gather_cold_positions_frozen_no_evict(pool, qi, &unique_cold, host, stage, dims, strides)?;
    let vram_base = pool.vram_cap_pages() * KV_PAGE_TOKENS;
    for (&p, dst) in raw_row.iter().zip(out.iter_mut()) {
        *dst = if p < 0 || (p as usize) < vram_cap {
            p
        } else {
            (vram_base + cold_to_packed[&p]) as i32
        };
    }
    Ok(())
}

fn prepare_nvme_decode_chunk(
    h: &mut QsaHostSparseKv,
    (qi, vram_cap, dims, strides): (usize, usize, (usize, usize), (usize, usize)),
    (frozen, frozen_all_resident, lru_cap, stride): (bool, bool, usize, usize),
    raw_rows: &[Vec<i32>],
    range: std::ops::Range<usize>,
    pages: &[usize],
) -> Result<(PagedKvBufs, bool), EngineError> {
    let (chunk_m, row_slots_bytes) = (range.len(), range.len() * stride * 4);
    let pool = h
        .cold_pool
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing QsaColdBlockPool".into()))?;
    let h_up = h
        .h_qsa_upload_buf
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("h_qsa_upload_buf missing".into()))?;
    let (h_slots, h_counts) = split_upload_i32_mut(h_up, row_slots_bytes, chunk_m)?;
    let mut host_b = kv4!(h, qi, as_bytes_mut);
    if !frozen {
        if let Some(ref mut la) = h.lookahead {
            let _ = la.reap_for_qsa_layer(qi, h.decode_step, pool, &mut host_b)?;
        }
    }
    if frozen && !frozen_all_resident {
        let r = &raw_rows[range.start];
        h_counts[0] = r.len() as i32;
        let mut st_b = kv4!(stage h);
        pack_and_remap_decode_row_via_stage_frozen(
            pool,
            (qi, vram_cap, dims, strides),
            r,
            [host_b[0], host_b[1], host_b[2], host_b[3]],
            &mut st_b,
            &mut h_slots[..r.len()],
        )?;
        return Ok((h.kv_bufs(None, true)?, true));
    }
    if pages.len() > lru_cap && !frozen {
        let r = &raw_rows[range.start];
        h_counts[0] = r.len() as i32;
        let mut st_b = kv4!(stage h);
        pack_and_remap_decode_row_via_stage(
            pool,
            (qi, vram_cap, dims),
            r,
            &mut host_b,
            &mut st_b,
            &mut h_slots[..r.len()],
        )?;
        return Ok((h.kv_bufs(None, true)?, true));
    }
    if !frozen {
        pool.ensure_layer_pages_resident(qi, pages, &mut host_b)?;
    }
    for (lr, r) in range.enumerate() {
        let rr = &raw_rows[r];
        h_counts[lr] = rr.len() as i32;
        pool.remap_positions_for_decode(
            qi,
            rr,
            vram_cap,
            &mut h_slots[lr * stride..lr * stride + rr.len()],
        )?;
    }
    Ok((h.kv_bufs(Some(qi), true)?, false))
}

/// Streams cold pages (either GPU-indexer selected or sliding-window) and dispatches remapped USM sparse decode.
pub(super) fn dispatch_nvme_sparse_decode(
    env: &mut TieredKvEnv<'_>,
    (qi, budget, vram_cap): (usize, usize, usize),
    row: SparseAttnRow,
    use_indexer: bool,
) -> Result<(), EngineError> {
    let raw_rows = collect_nvme_raw_rows(env, budget, row.pos_start, row.m, use_indexer)?;
    let (q_dim, dims, strides, stride) = (
        env.cfg.q_dim() as usize,
        (
            env.cfg.num_key_value_heads as usize,
            env.cfg.head_dim as usize,
        ),
        env_kv_strides(env),
        (budget + 15) & !15,
    );
    ensure_qsa_upload_buf(env, row.m * stride * 4 + ROW_COUNTS_ALIGNED_BYTES, false)?;
    let frozen = env.hsk.is_working_set_frozen();
    let lru_cap = env
        .hsk
        .cold_pool
        .as_ref()
        .map_or(0, QsaColdBlockPool::lru_cap);
    let all_pages = collect_cold_pages(&raw_rows, vram_cap);
    let frozen_all_resident = frozen
        && env.hsk.cold_pool.as_ref().is_some_and(|pool| {
            all_pages
                .iter()
                .all(|&lp| pool.resident_slot_of(qi, lp).is_some())
        });
    let single_batch = if frozen {
        frozen_all_resident
    } else {
        all_pages.len() <= lru_cap
    };
    let vram = env_vram_bufs(env, qi);

    for ci in 0..if single_batch { 1 } else { row.m } {
        if ci > 0 {
            env.runtime.synchronize_active()?;
        }
        let range = if single_batch { 0..row.m } else { ci..ci + 1 };
        let (chunk_m, row_slots_bytes) = (range.len(), range.len() * stride * 4);
        let sub_pages;
        let pages = if single_batch {
            all_pages.as_slice()
        } else {
            sub_pages = collect_cold_pages(&raw_rows[range.clone()], vram_cap);
            sub_pages.as_slice()
        };
        let (host, used_stage) = prepare_nvme_decode_chunk(
            env.hsk,
            (qi, vram_cap, dims, strides),
            (frozen, frozen_all_resident, lru_cap, stride),
            &raw_rows,
            range.clone(),
            pages,
        )?;
        upload_and_dispatch_usm(
            env,
            (row, vram_cap, (range.start * q_dim * 2) as u64),
            (vram, host),
            (row_slots_bytes, stride, chunk_m),
        )?;
        if used_stage {
            // `stage_{k,v}` is shared across QSA layers; synchronize before any reuse.
            env.runtime.synchronize_active()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::qsa_cold_pool::test_support::{
        assert_plane_tok, make_pool, SimHost, HD, N_KVH, STRIDES,
    };
    use super::*;

    fn build_fx(
        n_pages: usize,
        vp: usize,
        st_pages: usize,
    ) -> (QsaColdBlockPool, SimHost, [Vec<u8>; 4]) {
        let mut pool = make_pool(1, n_pages.max(64), vp);
        let wpt = pool.build_write_page_table();
        let mut host = SimHost::new(1, pool.window_pages());
        host.write_pages(&mut pool, &wpt, &(0..n_pages).collect::<Vec<_>>());
        (
            pool,
            host,
            std::array::from_fn(|p| vec![0u8; st_pages * STRIDES[p]]),
        )
    }

    fn st_mut(s: &mut [Vec<u8>; 4]) -> [&mut [u8]; 4] {
        let [a, b, c, d] = s;
        [a, b, c, d]
    }

    fn assert_stage_eq(stage: &[Vec<u8>; 4], positions: &[i32]) {
        let refs = [&stage[0][..], &stage[1], &stage[2], &stage[3]];
        for (i, &pos) in positions.iter().enumerate() {
            assert_plane_tok(
                refs,
                0,
                i / KV_PAGE_TOKENS,
                i % KV_PAGE_TOKENS,
                pos as usize,
            );
        }
    }

    #[test]
    fn gather_cold_positions_chunked_handles_unique_pages_exceeding_lru_cap() {
        let pos: Vec<i32> = (0..42)
            .map(|p| (p * KV_PAGE_TOKENS + (p % 17)) as i32)
            .chain(std::iter::once((63 * KV_PAGE_TOKENS + 9) as i32))
            .collect();
        let (mut pool, mut host, mut stage) = build_fx(64, 4, pos.len().div_ceil(KV_PAGE_TOKENS));
        assert_eq!(pool.lru_cap(), 16);
        host.ensure(&mut pool, 0, &[1, 5]);
        let (mut h, mut st) = (host.planes_mut(0), st_mut(&mut stage));
        gather_cold_positions_chunked(&mut pool, 0, &pos, &mut h, &mut st, (N_KVH, HD)).unwrap();
        assert_stage_eq(&stage, &pos);
    }

    #[test]
    fn pack_and_remap_decode_row_via_stage_handles_unique_pages_exceeding_lru_cap() {
        let vtok = 4 * KV_PAGE_TOKENS;
        let mut raw = vec![7i32, 200];
        raw.extend((4..44).map(|p| (p * KV_PAGE_TOKENS + (p % 13)) as i32));
        raw.extend([
            (4 * KV_PAGE_TOKENS + 4) as i32,
            (63 * KV_PAGE_TOKENS + 31) as i32,
        ]);

        let (mut pool, mut host, mut stage) = build_fx(64, 4, raw.len().div_ceil(KV_PAGE_TOKENS));
        let (rpt, mut rem) = (pool.build_read_page_table(), vec![0i32; raw.len()]);
        let (mut h, mut st) = (host.planes_mut(0), st_mut(&mut stage));
        pack_and_remap_decode_row_via_stage(
            &mut pool,
            (0, vtok, (N_KVH, HD)),
            &raw,
            &mut h,
            &mut st,
            &mut rem,
        )
        .unwrap();

        assert_eq!((rem[0], rem[1], rem[42]), (7, 200, rem[2]));
        let refs = [&stage[0][..], &stage[1], &stage[2], &stage[3]];
        let chk = |i: usize| {
            let r = rem[i] as usize;
            assert!(r >= vtok);
            assert_plane_tok(
                refs,
                0,
                rpt[r / KV_PAGE_TOKENS] as usize,
                r % KV_PAGE_TOKENS,
                raw[i] as usize,
            );
        };
        chk(2);
        chk(21);
        chk(41);
        chk(43);
    }
}
