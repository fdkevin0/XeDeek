//! Generic GPU/host prefix state D2H snapshot capture and H2D restoration over
//! [`crate::state::StateArena`] segments plus optional external `Paged`/`Tiered` KV caches.

use xedeek_gpu::{DeviceBuffer, ImmediateList, L0Result, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::api::MultimodalSpanKey;

use super::store::{
    compute_state_layout, compute_state_layout_with_kv_pages, ColdExtentCapture, ExternalKvKind,
    ExternalKvTransfer, HostCacheMeta, LayerOffsets, PrefixCacheHost, PrefixSnapshot,
    StagedPayload, StagedSnapshot, StateLayout, SKETCH_TOP_K,
};
use crate::causal_target::{align64, DevSlice};
use crate::kv::nvme::ColdBoxDirectory;
use crate::kv::nvme_cache::copy_host_to_dev_at_chunked;
use crate::kv::KV_PAGE_TOKENS;
use crate::state::StateArena;
use crate::EngineError;

const STAGE_CAP_BYTES: usize = 256 * 1024 * 1024;
const LARGE_STAGE_HEADROOM_BYTES: usize = 48 * 1024 * 1024;

/// Effective pinned staging ceiling: keeps `STAGE_CAP_BYTES` (`256 MiB`) as the PCIe-saturating
/// upper cap on large-RAM hosts while capping downward to `host_ram_bytes / 16` on small-RAM hosts.
pub(crate) fn effective_stage_cap_bytes(host_ram_bytes: Option<u64>) -> usize {
    let cap = match host_ram_bytes.filter(|&ram| ram > 0) {
        Some(ram) => (STAGE_CAP_BYTES as u64).min(ram / 16),
        None => STAGE_CAP_BYTES as u64,
    };
    usize::try_from(cap).unwrap_or(STAGE_CAP_BYTES).max(4096)
}

pub(crate) fn ensure_stage_buf<'a>(
    stage: &'a mut Option<PinnedHostBuffer>,
    rt: &mut L0Runtime,
    want_bytes: usize,
) -> Result<&'a mut PinnedHostBuffer, EngineError> {
    let stage_cap = effective_stage_cap_bytes(xedeek_sys::host_mem_total_bytes());
    let capped = want_bytes.clamp(4096, stage_cap);
    if stage.as_ref().is_none_or(|b| b.len() < capped) {
        let alloc_bytes = if let Some(prev) = stage.as_ref() {
            (prev.len() * 2).max(capped).min(stage_cap)
        } else if capped >= 64 * 1024 * 1024 {
            (capped + LARGE_STAGE_HEADROOM_BYTES).min(stage_cap)
        } else {
            capped
        };
        rt.synchronize_active()?;
        *stage = Some(rt.alloc_pinned_aligned(alloc_bytes)?);
    }
    Ok(stage.as_mut().expect("stage buffer initialized"))
}

struct KvPairPlan<'a> {
    page_table: &'a [i32],
    vram_pages: usize,
    page_bytes: usize,
    vram_bytes: usize,
    use_paged: bool,
}

impl KvPairPlan<'_> {
    fn for_each_span(
        &self,
        k_off: usize,
        v_off: usize,
        mut f: impl FnMut(usize, usize, usize, usize) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        if self.vram_bytes == 0 {
            return Ok(());
        }
        if self.use_paged {
            for (lp, &phys_i32) in self.page_table.iter().take(self.vram_pages).enumerate() {
                let phys = usize::try_from(phys_i32)
                    .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                let pb = self.page_bytes;
                f(phys * pb, k_off + lp * pb, v_off + lp * pb, pb)?;
            }
        } else {
            f(0, k_off, v_off, self.vram_bytes)?;
        }
        Ok(())
    }
}

fn tiered_kv_dims(
    meta: HostCacheMeta,
    layout: &StateLayout,
    skip_vram: bool,
) -> (usize, usize, usize, usize, usize) {
    let ExternalKvKind::Tiered {
        page_k_bytes,
        page_s_bytes,
        ..
    } = meta.external_kv
    else {
        return (0, 0, 0, 0, 0);
    };
    let vram_pages = meta
        .vram_kv_cap_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .min(layout.kv_num_pages);
    let (vk, vs) = if skip_vram {
        (0, 0)
    } else {
        (vram_pages * page_k_bytes, vram_pages * page_s_bytes)
    };
    (vram_pages, page_k_bytes, page_s_bytes, vk, vs)
}

struct D2hBatch<'a> {
    st: &'a mut PinnedHostBuffer,
    total_bytes: usize,
    stage_off: usize,
    regions: Vec<(usize, usize, usize)>,
    host_copies: Vec<(usize, Vec<u8>)>,
    overflow: Option<Vec<u8>>,
}

impl<'a> D2hBatch<'a> {
    fn new(st: &'a mut PinnedHostBuffer, total_bytes: usize) -> Self {
        Self {
            st,
            total_bytes,
            stage_off: 0,
            regions: Vec::with_capacity(80),
            host_copies: Vec::new(),
            overflow: None,
        }
    }

    fn flush_stage(&mut self, rt: &mut L0Runtime) -> Result<(), EngineError> {
        if self.regions.is_empty() {
            return Ok(());
        }
        rt.copy()?.synchronize()?;
        let dst = self
            .overflow
            .get_or_insert_with(|| vec![0u8; self.total_bytes]);
        let src = self.st.as_bytes();
        for (buf_off, st_off, len) in self.regions.drain(..) {
            dst[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
        }
        self.stage_off = 0;
        Ok(())
    }

    fn queue_d2h(
        &mut self,
        rt: &mut L0Runtime,
        buf_off: usize,
        len: usize,
        mut append: impl FnMut(
            &mut ImmediateList,
            &mut PinnedHostBuffer,
            usize,
            usize,
            usize,
        ) -> L0Result<()>,
    ) -> Result<(), EngineError> {
        let cap = self.st.len();
        let mut done = 0usize;
        while done < len {
            let take = (len - done).min(cap);
            if self.stage_off + take > cap {
                self.flush_stage(rt)?;
            }
            let st_off = self.stage_off;
            append(rt.copy()?, self.st, st_off, done, take)?;
            self.regions.push((buf_off + done, st_off, take));
            self.stage_off = align64(st_off + take);
            done += take;
        }
        Ok(())
    }

    fn queue_slice(
        &mut self,
        rt: &mut L0Runtime,
        arena: &StateArena,
        src: DevSlice,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        if len == 0 {
            return Ok(());
        }
        self.queue_d2h(rt, buf_off, len, |l, s, so, d, t| {
            arena.copy_slice_d2h(src.offset_bytes(d), l, s, so, t)
        })
    }

    fn queue_kv_pair_vram(
        &mut self,
        rt: &mut L0Runtime,
        (k_buf, v_buf): (&DeviceBuffer, &DeviceBuffer),
        plan: &KvPairPlan<'_>,
        (k_off, v_off): (usize, usize),
    ) -> Result<(), EngineError> {
        plan.for_each_span(k_off, v_off, |dev_off, ko, vo, len| {
            for (src, buf_off) in [(k_buf, ko), (v_buf, vo)] {
                self.queue_d2h(rt, buf_off, len, |l, s, so, d, t| {
                    l.copy_d2h_at(s, so, src, dev_off + d, t, None, &[])
                })?;
            }
            Ok(())
        })
    }

    fn push_host(&mut self, buf_off: usize, data: &[u8]) {
        if let Some(dst) = self.overflow.as_mut() {
            dst[buf_off..buf_off + data.len()].copy_from_slice(data);
        } else {
            self.host_copies.push((buf_off, data.to_vec()));
        }
    }

    fn finish(mut self, rt: &mut L0Runtime) -> Result<StagedPayload, EngineError> {
        if self.overflow.is_some() {
            self.flush_stage(rt)?;
            let mut buf = self.overflow.expect("checked");
            for (buf_off, data) in self.host_copies {
                buf[buf_off..buf_off + data.len()].copy_from_slice(&data);
            }
            return Ok(StagedPayload::Assembled(buf));
        }
        if !self.regions.is_empty() {
            rt.copy()?.synchronize()?;
        }
        Ok(StagedPayload::Staged {
            regions: self.regions,
            host_copies: self.host_copies,
        })
    }
}

fn restore_kv_pair_vram(
    rt: &mut L0Runtime,
    st: &mut PinnedHostBuffer,
    (k_buf, v_buf): (&mut DeviceBuffer, &mut DeviceBuffer),
    buf: &[u8],
    plan: &KvPairPlan<'_>,
    (k_off, v_off): (usize, usize),
) -> Result<(), EngineError> {
    let list = rt.compute()?;
    plan.for_each_span(k_off, v_off, |dev_off, ko, vo, len| {
        copy_host_to_dev_at_chunked(list, k_buf, dev_off, st, &buf[ko..ko + len])?;
        copy_host_to_dev_at_chunked(list, v_buf, dev_off, st, &buf[vo..vo + len])
    })
}

struct TieredXferCtx<'a> {
    kv_k_len: usize,
    kv_s_len: usize,
    page_k_b: usize,
    page_s_b: usize,
    vram_k_b: usize,
    vram_s_b: usize,
    host_start_page: usize,
    host_pages: usize,
    k_plan: KvPairPlan<'a>,
    s_plan: KvPairPlan<'a>,
}

impl<'a> TieredXferCtx<'a> {
    fn new(
        layout: &StateLayout,
        page_table: &'a [i32],
        use_paged: bool,
        (vram_pages, page_k_b, page_s_b, vram_k_b, vram_s_b): (usize, usize, usize, usize, usize),
        host_start_page: usize,
    ) -> Self {
        let mk = |page_bytes, vram_bytes| KvPairPlan {
            page_table,
            vram_pages,
            page_bytes,
            vram_bytes,
            use_paged,
        };
        Self {
            kv_k_len: layout.kv_k_bytes_per_layer,
            kv_s_len: layout.kv_s_bytes_per_layer,
            page_k_b,
            page_s_b,
            vram_k_b,
            vram_s_b,
            host_start_page,
            host_pages: layout.kv_num_pages.saturating_sub(host_start_page),
            k_plan: mk(page_k_b, vram_k_b),
            s_plan: mk(page_s_b, vram_s_b),
        }
    }
}

fn stage_one_tiered_layer_d2h<H: PrefixCacheHost>(
    batch: &mut D2hBatch<'_>,
    host: &mut H,
    slot: usize,
    ctx: &TieredXferCtx<'_>,
    (qi, lo): (usize, &LayerOffsets),
) -> Result<(), EngineError> {
    if let (rt, _, ExternalKvTransfer::Tiered(kv_layers)) = host.state_transfer_mut() {
        let kv = &kv_layers[qi];
        batch.queue_kv_pair_vram(rt, (&kv.k_pages, &kv.v_pages), &ctx.k_plan, (lo.k, lo.v))?;
        batch.queue_kv_pair_vram(
            rt,
            (&kv.k_scales, &kv.v_scales),
            &ctx.s_plan,
            (lo.k_scales, lo.v_scales),
        )?;
    }
    if ctx.kv_k_len > ctx.vram_k_b || ctx.kv_s_len > ctx.vram_s_b {
        host.read_host_kv_overflow(
            slot,
            qi,
            (ctx.host_start_page, ctx.host_pages),
            (ctx.page_k_b, ctx.page_s_b),
            (ctx.vram_k_b, ctx.kv_k_len, ctx.vram_s_b, ctx.kv_s_len),
            |k, v, ks, vs| {
                for (off, data) in [
                    (lo.k + ctx.vram_k_b, k),
                    (lo.v + ctx.vram_k_b, v),
                    (lo.k_scales + ctx.vram_s_b, ks),
                    (lo.v_scales + ctx.vram_s_b, vs),
                ] {
                    if !data.is_empty() {
                        batch.push_host(off, data);
                    }
                }
            },
        )?;
    }
    Ok(())
}

fn stage_cold_hot_spans_d2h<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    qi: usize,
    (page_k_b, page_s_b): (usize, usize),
    cap: &ColdExtentCapture,
    lo: &LayerOffsets,
    mut push: impl FnMut(usize, &[u8]),
) -> Result<(), EngineError> {
    let mut copy_span =
        |start_page: usize, num_pages: usize, dst_page_off: usize| -> Result<(), EngineError> {
            if num_pages == 0 {
                return Ok(());
            }
            let (k_b, s_b) = (num_pages * page_k_b, num_pages * page_s_b);
            let (k_dst, s_dst) = (dst_page_off * page_k_b, dst_page_off * page_s_b);
            host.read_host_kv_overflow(
                slot,
                qi,
                (start_page, num_pages),
                (page_k_b, page_s_b),
                (0, k_b, 0, s_b),
                |k, v, ks, vs| {
                    push(lo.k + k_dst, k);
                    push(lo.v + k_dst, v);
                    push(lo.k_scales + s_dst, ks);
                    push(lo.v_scales + s_dst, vs);
                },
            )
        };
    copy_span(0, cap.hot_sink_pages, 0)?;
    copy_span(
        cap.hot_tail_start_page,
        cap.hot_tail_pages,
        cap.hot_sink_pages,
    )
}

fn stage_want_bytes(ext: ExternalKvKind, base: usize) -> usize {
    match ext {
        ExternalKvKind::Paged { bytes_per_page } => base.max(bytes_per_page),
        _ => base,
    }
    .max(4096)
}

/// Captures GPU/host state of `slot` into `stage` via batched BCS D2H `synchronize()`.
pub(crate) fn stage_snapshot_d2h_slot<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    stage: &mut Option<PinnedHostBuffer>,
    tokens: &[i32],
    multimodal_spans: Vec<MultimodalSpanKey>,
    next_token: Option<i32>,
) -> Result<StagedSnapshot, EngineError> {
    let cold_cap = host.capture_cold_extents(slot, tokens.len())?;
    let layout = match cold_cap.as_ref() {
        Some(cap) => compute_state_layout_with_kv_pages(host, tokens.len(), cap.hot_pages_count()),
        None => compute_state_layout(host, tokens.len()),
    };
    let (meta, sm) = (host.cache_meta(), host.slot_meta(slot));
    let skip_vram = sm.migrated || cold_cap.is_some();
    let dims = tiered_kv_dims(meta, &layout, skip_vram);
    let (migrated, use_paged_vram, tok_hist) = (sm.migrated, sm.use_paged_vram, sm.tok_hist);
    let page_table = if use_paged_vram && !skip_vram {
        sm.page_table.to_vec()
    } else {
        Vec::new()
    };
    let (arena_segs, offs) = (
        host.arena_snapshot_segments(slot, tokens.len()),
        layout.offsets(),
    );
    let tiered_vram_b = layout.external_kv_layers
        * (usize::from(dims.3 > 0) * 2 * align64(dims.3)
            + usize::from(dims.4 > 0) * 2 * align64(dims.4));
    let d2h_bytes = layout.arena_total_bytes + tiered_vram_b + offs.paged_kv.map_or(0, |(_, l)| l);

    let payload = if let Some(cap) = cold_cap.as_ref().filter(|_| d2h_bytes == 0) {
        let mut assembled = vec![0u8; layout.total_bytes];
        for (qi, lo) in offs.layers.iter().enumerate() {
            stage_cold_hot_spans_d2h(host, slot, qi, (dims.1, dims.2), cap, lo, |off, data| {
                assembled[off..off + data.len()].copy_from_slice(data);
            })?;
        }
        StagedPayload::Assembled(assembled)
    } else {
        if slot == 0 && !arena_segs.is_empty() {
            host.sync_gdn_rec_to_primary()?;
        }
        let stage_buf = ensure_stage_buf(
            stage,
            host.state_transfer_mut().0,
            stage_want_bytes(meta.external_kv, d2h_bytes),
        )?;
        if d2h_bytes > 0 || migrated {
            host.state_transfer_mut().0.compute()?.synchronize()?;
        }
        let mut batch = D2hBatch::new(stage_buf, layout.total_bytes);
        if !arena_segs.is_empty() {
            let (rt, arena, _) = host.state_transfer_mut();
            let arena = arena.ok_or_else(|| EngineError::Runtime("missing StateArena".into()))?;
            for (seg, &(off, len)) in arena_segs.iter().zip(&offs.arena) {
                batch.queue_slice(rt, arena, seg.slice, off, len)?;
            }
        }
        if let Some((kv_off, _)) = offs.paged_kv {
            batch.flush_stage(host.state_transfer_mut().0)?;
            if let (rt, _, ExternalKvTransfer::Paged(kv)) = host.state_transfer_mut() {
                let bytes =
                    kv.capture_slot_pages_d2h(slot, rt.compute()?, batch.st, tokens.len())?;
                batch.push_host(kv_off, &bytes);
            }
        } else if let Some(cap) = cold_cap.as_ref() {
            for (qi, lo) in offs.layers.iter().enumerate() {
                stage_cold_hot_spans_d2h(
                    host,
                    slot,
                    qi,
                    (dims.1, dims.2),
                    cap,
                    lo,
                    |off, data| batch.push_host(off, data),
                )?;
            }
        } else if !offs.layers.is_empty() {
            let qsa_ctx = TieredXferCtx::new(
                &layout,
                &page_table,
                use_paged_vram,
                dims,
                if migrated { 0 } else { dims.0 },
            );
            for (qi, lo) in offs.layers.iter().enumerate() {
                stage_one_tiered_layer_d2h(&mut batch, host, slot, &qsa_ctx, (qi, lo))?;
            }
        }
        batch.finish(host.state_transfer_mut().0)?
    };
    let hot_expert_sketch = host.extract_hot_sketch(SKETCH_TOP_K);
    Ok(StagedSnapshot {
        tokens: tokens.to_vec(),
        multimodal_spans,
        next_token,
        tok_hist,
        layout,
        payload,
        hot_expert_sketch,
        cold_extents: cold_cap.map(|c| c.payload),
    })
}

fn restore_one_tiered_layer<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    stage_buf: &mut PinnedHostBuffer,
    buf: &[u8],
    ctx: &TieredXferCtx<'_>,
    (qi, lo): (usize, &LayerOffsets),
) -> Result<(), EngineError> {
    if let (rt, _, ExternalKvTransfer::Tiered(kv_layers)) = host.state_transfer_mut() {
        let kv = &mut kv_layers[qi];
        restore_kv_pair_vram(
            rt,
            stage_buf,
            (&mut kv.k_pages, &mut kv.v_pages),
            buf,
            &ctx.k_plan,
            (lo.k, lo.v),
        )?;
        restore_kv_pair_vram(
            rt,
            stage_buf,
            (&mut kv.k_scales, &mut kv.v_scales),
            buf,
            &ctx.s_plan,
            (lo.k_scales, lo.v_scales),
        )?;
    }
    if ctx.kv_k_len > ctx.vram_k_b || ctx.kv_s_len > ctx.vram_s_b {
        host.write_host_kv_overflow(
            slot,
            qi,
            (
                ctx.vram_k_b / ctx.page_k_b,
                ctx.kv_k_len.saturating_sub(ctx.vram_k_b) / ctx.page_k_b,
            ),
            (ctx.vram_k_b, ctx.vram_s_b),
            [
                &buf[lo.k + ctx.vram_k_b..lo.k + ctx.kv_k_len],
                &buf[lo.v + ctx.vram_k_b..lo.v + ctx.kv_k_len],
                &buf[lo.k_scales + ctx.vram_s_b..lo.k_scales + ctx.kv_s_len],
                &buf[lo.v_scales + ctx.vram_s_b..lo.v_scales + ctx.kv_s_len],
            ],
        )?;
    }
    Ok(())
}

fn restore_cold_hot_spans<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    qi: usize,
    (pk, ps): (usize, usize),
    box_dir: &ColdBoxDirectory,
    buf: &[u8],
    lo: &LayerOffsets,
) -> Result<(), EngineError> {
    let (sn, ts, tn) = (
        box_dir.hot_sink_pages as usize,
        box_dir.hot_tail_start_page as usize,
        box_dir.hot_tail_pages as usize,
    );
    for (start_p, num_p, src_p) in [(0, sn, 0), (ts, tn, sn)] {
        if num_p == 0 {
            continue;
        }
        let ((ko, kb), (so, sb)) = ((src_p * pk, num_p * pk), (src_p * ps, num_p * ps));
        host.write_host_kv_overflow(
            slot,
            qi,
            (start_p, num_p),
            (start_p * pk, start_p * ps),
            [
                &buf[lo.k + ko..lo.k + ko + kb],
                &buf[lo.v + ko..lo.v + ko + kb],
                &buf[lo.k_scales + so..lo.k_scales + so + sb],
                &buf[lo.v_scales + so..lo.v_scales + so + sb],
            ],
        )?;
    }
    Ok(())
}

/// Restores a [`PrefixSnapshot`] into `slot`'s GPU/host state, leaving all other active slots untouched.
pub(crate) fn restore_snapshot_slot<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    stage: &mut Option<PinnedHostBuffer>,
    snap: PrefixSnapshot,
) -> Result<(), EngineError> {
    let PrefixSnapshot {
        tokens,
        tok_hist,
        layout,
        state_bytes,
        hot_expert_sketch,
        cold_mount,
        ..
    } = snap;
    let buf = state_bytes.as_slice();
    let (meta, sm) = (host.cache_meta(), host.slot_meta(slot));
    let is_cold = cold_mount.is_some();
    let restore_to_host =
        is_cold || (sm.has_host_sparse_kv && tokens.len() > meta.vram_kv_cap_tokens);
    let dims = tiered_kv_dims(meta, &layout, restore_to_host);
    let arena_segs = host.arena_snapshot_segments(slot, tokens.len());
    let offs = layout.offsets();
    let needs_gpu_h2d =
        !arena_segs.is_empty() || offs.paged_kv.is_some() || dims.3 > 0 || dims.4 > 0;

    let mut stage_buf = needs_gpu_h2d
        .then(|| {
            ensure_stage_buf(
                stage,
                host.state_transfer_mut().0,
                stage_want_bytes(meta.external_kv, layout.max_transfer_bytes()),
            )
        })
        .transpose()?;

    if let Some(st) = stage_buf.as_deref_mut() {
        let (rt, arena, _) = host.state_transfer_mut();
        if let Some(arena) = arena {
            for (seg, &(off, len)) in arena_segs.iter().zip(&offs.arena) {
                let copy_b = len.min(seg.slice.alloc_bytes());
                if copy_b > 0 {
                    arena.copy_slice_h2d_chunked(
                        rt.compute()?,
                        seg.slice,
                        &buf[off..off + copy_b],
                        st,
                    )?;
                }
                if seg.slice.alloc_bytes() > copy_b
                    && matches!(seg.kind, crate::state::StateKind::AppendOnlyPaged { .. })
                {
                    let list = rt.compute()?;
                    arena.fill_slice_zero(
                        seg.slice.offset_bytes(copy_b),
                        list,
                        seg.slice.alloc_bytes() - copy_b,
                    )?;
                    list.synchronize()?;
                }
            }
        }
    }

    let (use_paged_vram, page_table) =
        host.prepare_restore_kv_backing(slot, tokens.len(), restore_to_host)?;
    if let Some((kv_off, kv_len)) = offs.paged_kv {
        if let Some(st) = stage_buf.as_deref_mut() {
            let (rt, _, ext) = host.state_transfer_mut();
            if let ExternalKvTransfer::Paged(kv) = ext {
                kv.restore_slot_pages_h2d(
                    slot,
                    rt.compute()?,
                    st,
                    tokens.len(),
                    &buf[kv_off..kv_off + kv_len],
                )?;
            }
        }
    } else if let Some((box_dir, guard)) = cold_mount {
        for (qi, lo) in offs.layers.iter().enumerate() {
            restore_cold_hot_spans(host, slot, qi, (dims.1, dims.2), &box_dir, buf, lo)?;
        }
        if !host.mount_cold_extents(slot, tokens.len(), &box_dir, guard)? {
            return Err(EngineError::Runtime(
                "host does not support cold extent mounting".into(),
            ));
        }
    } else if let Some(st) = stage_buf.as_mut() {
        let qsa_ctx = TieredXferCtx::new(&layout, &page_table, use_paged_vram, dims, 0);
        for (qi, lo) in offs.layers.iter().enumerate() {
            restore_one_tiered_layer(host, slot, st, buf, &qsa_ctx, (qi, lo))?;
        }
    }

    host.finish_restore_metadata(
        slot,
        tok_hist,
        (tokens.len(), state_bytes.len()),
        &hot_expert_sketch,
        use_paged_vram,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_cap_stays_at_256mib_on_large_ram_and_caps_downward_on_small_ram() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        assert_eq!(effective_stage_cap_bytes(Some(128 * GIB)), STAGE_CAP_BYTES);
        assert_eq!(effective_stage_cap_bytes(Some(64 * GIB)), STAGE_CAP_BYTES);
        assert_eq!(effective_stage_cap_bytes(Some(4 * GIB)), STAGE_CAP_BYTES);
        assert_eq!(
            effective_stage_cap_bytes(Some(2 * GIB)),
            (128 * MIB) as usize
        );
        assert_eq!(
            effective_stage_cap_bytes(Some(512 * MIB)),
            (32 * MIB) as usize
        );
        assert_eq!(effective_stage_cap_bytes(None), STAGE_CAP_BYTES);
    }
}
