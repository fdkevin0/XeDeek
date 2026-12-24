//! NVMe-streamed QSA cold KV dispatch, chunked gather, and VRAM-prefix upload helpers.

use std::collections::{BTreeMap, HashMap};

use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{AttnGateType, DeviceBuffer, ImmediateList, PinnedHostBuffer};

use crate::flash_next::model_types::{DevSlice, LoadedModel, QsaHostSparseKv, QsaLayerKvBuffers};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::gather_kv_byte_pairs;
use crate::flash_next::runtime_ops::pinned_addr;
use crate::EngineError;
use EngineError::SparseSlotCache as CacheErr;

pub(super) const ROW_COUNTS_ALIGNED_BYTES: usize = 64;

#[inline]
pub(super) fn rt_err(msg: &str) -> EngineError {
    EngineError::Runtime(msg.into())
}

#[inline]
pub(super) fn hsk_ref(model: &LoadedModel, slot: usize) -> Result<&QsaHostSparseKv, EngineError> {
    model
        .host_sparse_kv_slot(slot)
        .ok_or_else(|| rt_err("missing host_sparse_kv"))
}

#[inline]
pub(super) fn hsk_mut(
    model: &mut LoadedModel,
    slot: usize,
) -> Result<&mut QsaHostSparseKv, EngineError> {
    model
        .host_sparse_kv_slot_mut(slot)
        .ok_or_else(|| rt_err("missing host_sparse_kv"))
}

#[inline]
pub(super) fn slot_hsk<'a>(
    s0: Option<&'a QsaHostSparseKv>,
    extra: &'a [Option<QsaHostSparseKv>],
    slot: usize,
) -> Result<&'a QsaHostSparseKv, EngineError> {
    let opt = if slot == 0 {
        s0
    } else {
        extra.get(slot - 1).and_then(Option::as_ref)
    };
    opt.ok_or_else(|| rt_err("missing host_sparse_kv"))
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

#[inline]
pub(super) fn hsk_stage_bufs(h: &QsaHostSparseKv) -> [&PinnedHostBuffer; 4] {
    [
        &h.stage_k_pages,
        &h.stage_v_pages,
        &h.stage_k_scales,
        &h.stage_v_scales,
    ]
}

/// Device addresses `[k_pages, k_scales, v_pages, v_scales]` + page table `pt`.
#[derive(Clone, Copy)]
pub(super) struct KvPlaneAddrs {
    pub(super) p: [u64; 4],
    pub(super) pt: u64,
}

impl KvPlaneAddrs {
    #[inline]
    pub(super) fn vram(model: &LoadedModel, qi: usize, slot: usize) -> Self {
        let kv = &model.kv_layers[qi];
        let p =
            [&kv.k_pages, &kv.k_scales, &kv.v_pages, &kv.v_scales].map(DeviceBuffer::device_addr);
        Self {
            p,
            pt: model.kv_page_table_addr(slot),
        }
    }

    #[inline]
    pub(super) fn host(h: &QsaHostSparseKv, qi: usize) -> Self {
        let p = [
            &h.host_k_pages[qi],
            &h.host_k_scales[qi],
            &h.host_v_pages[qi],
            &h.host_v_scales[qi],
        ]
        .map(pinned_addr);
        Self {
            p,
            pt: h.d_host_page_table.device_addr(),
        }
    }

    #[inline]
    fn with_read_pt(mut self, h: &QsaHostSparseKv) -> Result<Self, EngineError> {
        self.pt = h
            .d_read_page_table
            .as_ref()
            .ok_or_else(|| rt_err("missing d_read_page_table"))?
            .device_addr();
        Ok(self)
    }

    #[inline]
    fn stage(h: &QsaHostSparseKv) -> Result<Self, EngineError> {
        let p = [
            &h.stage_k_pages,
            &h.stage_k_scales,
            &h.stage_v_pages,
            &h.stage_v_scales,
        ]
        .map(pinned_addr);
        Self { p, pt: 0 }.with_read_pt(h)
    }

    #[inline]
    pub(super) const fn to_paged_kv_bufs(self) -> xedeek_l0::PagedKvBufs {
        xedeek_l0::PagedKvBufs {
            k_pages: self.p[0],
            k_scales: self.p[1],
            v_pages: self.p[2],
            v_scales: self.p[3],
            page_table: self.pt,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct SparseDecodeTarget {
    pub(super) q_rot: u64,
    pub(super) gate: Option<u64>,
    pub(super) attn_out: u64,
    pub(super) n_heads: i32,
    pub(super) n_kv: i32,
    pub(super) gate_type: AttnGateType,
}

impl SparseDecodeTarget {
    #[inline]
    pub(super) fn from_model(
        m: &LoadedModel,
        q_rot: u64,
        gate: Option<u64>,
        attn_out: u64,
        gate_type: AttnGateType,
    ) -> Self {
        Self {
            q_rot,
            gate,
            attn_out,
            n_heads: m.config.num_attention_heads as i32,
            n_kv: m.config.num_key_value_heads as i32,
            gate_type,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct QsaCall {
    pub(super) slot: usize,
    pub(super) qkv: u64,
    pub(super) target: SparseDecodeTarget,
    pub(super) idx_qk: u64,
    pub(super) k_idx_cache: DevSlice,
    pub(super) pos_start: usize,
    pub(super) m: usize,
}

#[derive(Clone, Copy)]
pub(super) struct DecodeCtx {
    pub(super) slot: usize,
    pub(super) qi: usize,
    pub(super) budget: usize,
    pub(super) vram_cap: usize,
    pub(super) target: SparseDecodeTarget,
}

#[inline]
pub(super) fn kv_page_byte_strides(model: &LoadedModel) -> (usize, usize) {
    crate::kv::paged::kv_page_byte_strides(
        model.kv_quant,
        model.config.num_key_value_heads as usize,
        model.config.head_dim as usize,
    )
}

pub(super) fn copy_kv_h2d_pages(
    list: &mut ImmediateList,
    kv: &mut QsaLayerKvBuffers,
    src: [&PinnedHostBuffer; 4],
    (dp, sp, n): (usize, usize, usize),
    (pk, ps): (usize, usize),
) -> Result<(), EngineError> {
    let pairs = [
        (&mut kv.k_pages, src[0], pk),
        (&mut kv.v_pages, src[1], pk),
        (&mut kv.k_scales, src[2], ps),
        (&mut kv.v_scales, src[3], ps),
    ];
    for (dev, host, st) in pairs {
        list.copy_h2d_at(dev, dp * st, host, sp * st, n * st, None, &[])?;
    }
    Ok(())
}

pub(super) fn copy_kv_d2h_host(
    list: &mut ImmediateList,
    hsk: &mut QsaHostSparseKv,
    qi: usize,
    kv: &QsaLayerKvBuffers,
    (dp, sp, n): (usize, usize, usize),
    (pk, ps): (usize, usize),
) -> Result<(), EngineError> {
    let pairs = [
        (&mut hsk.host_k_pages[qi], &kv.k_pages, pk),
        (&mut hsk.host_v_pages[qi], &kv.v_pages, pk),
        (&mut hsk.host_k_scales[qi], &kv.k_scales, ps),
        (&mut hsk.host_v_scales[qi], &kv.v_scales, ps),
    ];
    for (host, dev, st) in pairs {
        list.copy_d2h_at(host, dp * st, dev, sp * st, n * st, None, &[])?;
    }
    Ok(())
}

/// Copies GPU indexer `(qsa_count, qsa_indices)` to host (or inserts a barrier if `!copy_indices`)
/// and waits on `ev_qsa_sync`.
pub(super) fn sync_qsa_indexer_d2h(
    model: &mut LoadedModel,
    slot: usize,
    m: usize,
    budget: usize,
    copy_indices: bool,
) -> Result<(), EngineError> {
    {
        let list = model.runtime.compute()?;
        let hsk_opt = if slot == 0 {
            model.host_sparse_kv.as_mut()
        } else {
            model
                .extra_host_sparse_kv
                .get_mut(slot - 1)
                .and_then(Option::as_mut)
        };
        let hsk = hsk_opt.ok_or_else(|| rt_err("missing host_sparse_kv"))?;
        model.ev_qsa_sync.reset()?;
        if copy_indices {
            let (arena, ev) = (&model.workspace_arena, Some(&model.ev_qsa_sync));
            model
                .ws
                .qsa_count
                .copy_d2h(arena, list, &mut hsk.h_qsa_count, 0, m * 4, None, &[])?;
            model.ws.qsa_indices.copy_d2h(
                arena,
                list,
                &mut hsk.h_qsa_indices,
                0,
                m * budget * 4,
                ev,
                &[],
            )?;
        } else {
            list.barrier(Some(&model.ev_qsa_sync), &[])?;
        }
    }
    model
        .ev_qsa_sync
        .wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
    Ok(())
}

pub(super) fn ensure_qsa_upload_buf(
    model: &mut LoadedModel,
    slot: usize,
    upload_bytes: usize,
    sync_on_realloc: bool,
) -> Result<(), EngineError> {
    let cap = model.ws.q_rot.addr.saturating_sub(model.ws.attn_proj.addr) as usize;
    if cap < upload_bytes {
        return Err(rt_err(&format!(
            "qsa upload d_scratch_cap={cap} < {upload_bytes}"
        )));
    }
    let need = model
        .host_sparse_kv_slot(slot)
        .and_then(|h| h.h_qsa_upload_buf.as_ref())
        .is_none_or(|b| b.len() < upload_bytes);
    if need {
        if sync_on_realloc {
            model.runtime.synchronize_active()?;
        }
        let ctx = model.runtime.context().clone();
        let buf = PinnedHostBuffer::alloc_aligned(&ctx, upload_bytes.max(262_144))?;
        hsk_mut(model, slot)?.h_qsa_upload_buf = Some(buf);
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
    let slots =
        bytemuck::try_cast_slice_mut(sb).map_err(|_| CacheErr("unaligned upload row_slots"))?;
    let counts = bytemuck::try_cast_slice_mut(&mut cb[..counts_len * 4])
        .map_err(|_| CacheErr("unaligned upload row_counts"))?;
    Ok((slots, counts))
}

pub(super) fn dispatch_usm_sparse_decode(
    model: &mut LoadedModel,
    ctx: &DecodeCtx,
    row_off: u64,
    vram: KvPlaneAddrs,
    host: KvPlaneAddrs,
    (d_idx, d_cnt, stride, m_sparse): (u64, u64, usize, usize),
) -> Result<(), EngineError> {
    let (t, list) = (ctx.target, model.runtime.compute()?);
    xedeek_l0::AttnKernels::new(&model.catalog).gqa_usm_sparse_decode_256_split(
        list,
        &xedeek_l0::GqaUsmSparseDecode256Params {
            q_rot: t.q_rot + row_off,
            attn_gate: t.gate.map_or(0, |a| a + row_off),
            k_pages_v: vram.p[0],
            k_scales_v: vram.p[1],
            v_pages_v: vram.p[2],
            v_scales_v: vram.p[3],
            page_table_v: vram.pt,
            k_pages_h: host.p[0],
            k_scales_h: host.p[1],
            v_pages_h: host.p[2],
            v_scales_h: host.p[3],
            page_table_h: host.pt,
            row_slots: d_idx,
            row_counts: d_cnt,
            out: t.attn_out + row_off,
            m: m_sparse as i32,
            n_heads: t.n_heads,
            n_kv_heads: t.n_kv,
            row_slot_stride: stride as i32,
            vram_cap_tokens: ctx.vram_cap as i32,
            ..Default::default()
        },
        t.gate_type,
        model.ws.gqa_split_scratch.addr,
        None,
        &[],
    )?;
    Ok(())
}

pub(super) fn upload_and_dispatch_usm(
    model: &mut LoadedModel,
    ctx: &DecodeCtx,
    row_off: u64,
    vram: KvPlaneAddrs,
    host: KvPlaneAddrs,
    (row_slots_bytes, stride, chunk_m): (usize, usize, usize),
) -> Result<(), EngineError> {
    let d_scratch = model.ws.attn_proj;
    let upload_bytes = row_slots_bytes + ROW_COUNTS_ALIGNED_BYTES;
    {
        let list = model.runtime.compute()?;
        let h = slot_hsk(
            model.host_sparse_kv.as_ref(),
            &model.extra_host_sparse_kv,
            ctx.slot,
        )?;
        let h_up = h
            .h_qsa_upload_buf
            .as_ref()
            .ok_or_else(|| rt_err("h_qsa_upload_buf missing"))?;
        d_scratch.copy_h2d(
            &mut model.workspace_arena,
            list,
            h_up,
            0,
            upload_bytes,
            None,
            &[],
        )?;
    }
    let d_cnt = d_scratch.addr + row_slots_bytes as u64;
    dispatch_usm_sparse_decode(
        model,
        ctx,
        row_off,
        vram,
        host,
        (d_scratch.addr, d_cnt, stride, chunk_m),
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
    let mut resident = Vec::new();
    let mut missing: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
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

#[derive(Clone, Copy)]
struct StageRemapSpec {
    qi: usize,
    vram_cap: usize,
    dims: (usize, usize),
}

fn pack_and_remap_decode_row_via_stage(
    pool: &mut QsaColdBlockPool,
    spec: StageRemapSpec,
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
        if p >= 0 && (p as usize) >= spec.vram_cap {
            cold_to_packed.entry(p).or_insert_with(|| {
                unique_cold.push(p);
                unique_cold.len() - 1
            });
        }
    }
    if unique_cold.len().div_ceil(KV_PAGE_TOKENS) > pool.window_pages() {
        return Err(CacheErr("stage-packed cold tokens exceed window_pages"));
    }
    gather_cold_positions_chunked(pool, spec.qi, &unique_cold, host, stage, spec.dims)?;
    let vram_base = pool.vram_cap_pages() * KV_PAGE_TOKENS;
    for (&p, dst) in raw_row.iter().zip(out.iter_mut()) {
        *dst = if p < 0 || (p as usize) < spec.vram_cap {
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
    model: &mut LoadedModel,
    qi: usize,
    n_pages: usize,
    is_nvme: bool,
) -> Result<(), EngineError> {
    if n_pages == 0 {
        return Ok(());
    }
    let strides @ (pk, ps) = kv_page_byte_strides(model);
    if !is_nvme {
        let list = model.runtime.compute()?;
        let h = model
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| rt_err("missing host_sparse_kv"))?;
        let src = [
            &h.host_k_pages[qi],
            &h.host_v_pages[qi],
            &h.host_k_scales[qi],
            &h.host_v_scales[qi],
        ];
        return copy_kv_h2d_pages(
            list,
            &mut model.kv_layers[qi],
            src,
            (0, 0, n_pages),
            strides,
        );
    }
    let stage_pages = model
        .host_sparse_kv
        .as_ref()
        .map_or(1, |h| (h.stage_k_pages.len() / pk).max(1));
    let mut p_off = 0usize;
    while p_off < n_pages {
        let chunk = (n_pages - p_off).min(stage_pages);
        {
            let h = model
                .host_sparse_kv
                .as_mut()
                .ok_or_else(|| rt_err("missing host_sparse_kv"))?;
            let pool = h
                .cold_pool
                .as_mut()
                .ok_or_else(|| rt_err("missing QsaColdBlockPool"))?;
            let mut st = [
                &mut h.stage_k_pages.as_bytes_mut()[..chunk * pk],
                &mut h.stage_v_pages.as_bytes_mut()[..chunk * pk],
                &mut h.stage_k_scales.as_bytes_mut()[..chunk * ps],
                &mut h.stage_v_scales.as_bytes_mut()[..chunk * ps],
            ];
            pool.read_logical_planes(qi, p_off, chunk, kv4!(h, qi, as_bytes), &mut st)?;
        }
        let list = model.runtime.compute()?;
        let h = model
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| rt_err("missing host_sparse_kv"))?;
        copy_kv_h2d_pages(
            list,
            &mut model.kv_layers[qi],
            hsk_stage_bufs(h),
            (p_off, 0, chunk),
            strides,
        )?;
        list.synchronize()?;
        p_off += chunk;
    }
    Ok(())
}

/// Streams cold pages selected by the GPU QSA indexer and dispatches remapped USM sparse decode.
pub(super) fn dispatch_nvme_streamed_sparse_decode(
    model: &mut LoadedModel,
    ctx: &DecodeCtx,
    m_sparse: usize,
) -> Result<(), EngineError> {
    sync_qsa_indexer_d2h(model, ctx.slot, m_sparse, ctx.budget, true)?;
    let rows = {
        let h = hsk_ref(model, ctx.slot)?;
        let cnts: &[i32] = bytemuck::try_cast_slice(&h.h_qsa_count.as_bytes()[..m_sparse * 4])
            .map_err(|_| CacheErr("unaligned h_qsa_count"))?;
        let idxs: &[i32] =
            bytemuck::try_cast_slice(&h.h_qsa_indices.as_bytes()[..m_sparse * ctx.budget * 4])
                .map_err(|_| CacheErr("unaligned h_qsa_indices"))?;
        cnts.iter()
            .enumerate()
            .take(m_sparse)
            .map(|(r, &c)| {
                idxs[r * ctx.budget..r * ctx.budget + c.clamp(0, ctx.budget as i32) as usize]
                    .to_vec()
            })
            .collect::<Vec<_>>()
    };
    dispatch_nvme_remapped_rows(model, ctx, &rows)
}

/// Indexer-free sliding-window fallback for NVMe-streamed decode/verify rows.
pub(super) fn dispatch_nvme_sliding_window(
    model: &mut LoadedModel,
    ctx: &DecodeCtx,
    pos_start: usize,
    m_sparse: usize,
) -> Result<(), EngineError> {
    model.runtime.synchronize_active()?;
    let max_hist = ctx.budget.saturating_sub(1);
    let rows: Vec<Vec<i32>> = (0..m_sparse)
        .map(|s| {
            ((pos_start + s).saturating_sub(max_hist)..=(pos_start + s))
                .map(|p| p as i32)
                .collect()
        })
        .collect();
    dispatch_nvme_remapped_rows(model, ctx, &rows)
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

fn dispatch_nvme_remapped_rows(
    model: &mut LoadedModel,
    ctx: &DecodeCtx,
    raw_rows: &[Vec<i32>],
) -> Result<(), EngineError> {
    let m_sparse = raw_rows.len();
    let (q_dim, dims) = (
        model.config.q_dim() as usize,
        (
            model.config.num_key_value_heads as usize,
            model.config.head_dim as usize,
        ),
    );
    let stride = (ctx.budget + 15) & !15;
    ensure_qsa_upload_buf(
        model,
        ctx.slot,
        m_sparse * stride * 4 + ROW_COUNTS_ALIGNED_BYTES,
        false,
    )?;
    let lru_cap = hsk_ref(model, ctx.slot)?
        .cold_pool
        .as_ref()
        .map_or(0, QsaColdBlockPool::lru_cap);
    let all_pages = collect_cold_pages(raw_rows, ctx.vram_cap);
    let single_batch = all_pages.len() <= lru_cap;
    let vram = KvPlaneAddrs::vram(model, ctx.qi, ctx.slot);

    for ci in 0..if single_batch { 1 } else { m_sparse } {
        if ci > 0 {
            model.runtime.synchronize_active()?;
        }
        let range = if single_batch {
            0..m_sparse
        } else {
            ci..ci + 1
        };
        let (chunk_m, row_slots_bytes) = (range.len(), range.len() * stride * 4);
        let (host, used_stage) = {
            let h = hsk_mut(model, ctx.slot)?;
            let pages = if single_batch {
                all_pages.clone()
            } else {
                collect_cold_pages(&raw_rows[range.clone()], ctx.vram_cap)
            };
            let pool = h
                .cold_pool
                .as_mut()
                .ok_or_else(|| rt_err("missing QsaColdBlockPool"))?;
            let h_up = h
                .h_qsa_upload_buf
                .as_mut()
                .ok_or_else(|| rt_err("h_qsa_upload_buf missing"))?;
            let (h_slots, h_counts) = split_upload_i32_mut(h_up, row_slots_bytes, chunk_m)?;
            let mut host_b = kv4!(h, ctx.qi, as_bytes_mut);
            if pages.len() > lru_cap {
                let row = &raw_rows[range.start];
                h_counts[0] = row.len() as i32;
                let mut st_b = kv4!(stage h);
                pack_and_remap_decode_row_via_stage(
                    pool,
                    StageRemapSpec {
                        qi: ctx.qi,
                        vram_cap: ctx.vram_cap,
                        dims,
                    },
                    row,
                    &mut host_b,
                    &mut st_b,
                    &mut h_slots[..row.len()],
                )?;
                (KvPlaneAddrs::stage(h)?, true)
            } else {
                pool.ensure_layer_pages_resident(ctx.qi, &pages, &mut host_b)?;
                for (lr, r) in range.clone().enumerate() {
                    let row = &raw_rows[r];
                    h_counts[lr] = row.len() as i32;
                    let dst = &mut h_slots[lr * stride..lr * stride + row.len()];
                    pool.remap_positions_for_decode(ctx.qi, row, ctx.vram_cap, dst)?;
                }
                (KvPlaneAddrs::host(h, ctx.qi).with_read_pt(h)?, false)
            }
        };
        let off = (range.start * q_dim * 2) as u64;
        upload_and_dispatch_usm(
            model,
            ctx,
            off,
            vram,
            host,
            (row_slots_bytes, stride, chunk_m),
        )?;
        if used_stage {
            // `stage_{k,v}` is shared across QSA layers; synchronize before any reuse.
            model.runtime.synchronize_active()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prep::qsa_cold_pool::test_support::{
        assert_plane_tok, make_pool, SimHost, HD, N_KVH, STRIDES,
    };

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
            StageRemapSpec {
                qi: 0,
                vram_cap: vtok,
                dims: (N_KVH, HD),
            },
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
