//! GPU/host prefix state D2H snapshot capture and H2D restoration.

use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Result, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::api::MultimodalSpanKey;

use super::store::{
    compute_state_layout, compute_state_layout_with_qsa_pages, ColdExtentCapture, HostCacheMeta,
    LayerOffsets, PrefixCacheHost, PrefixSnapshot, StagedPayload, StagedSnapshot, StateLayout,
    SKETCH_TOP_K,
};
use crate::causal_target::{align64, DevSlice};
use crate::kv::nvme::ColdBoxDirectory;
use crate::kv::nvme_cache::{copy_dev_slice_h2d_chunked, copy_host_to_dev_at_chunked};
use crate::kv::paged::kv_page_byte_strides;
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

const STAGE_CAP_BYTES: usize = 256 * 1024 * 1024;
const LARGE_STAGE_HEADROOM_BYTES: usize = 48 * 1024 * 1024;

pub(crate) fn ensure_stage_buf<'a>(
    stage: &'a mut Option<PinnedHostBuffer>,
    rt: &mut L0Runtime,
    want_bytes: usize,
) -> Result<&'a mut PinnedHostBuffer, EngineError> {
    let capped = want_bytes.clamp(4096, STAGE_CAP_BYTES);
    if stage.as_ref().is_none_or(|b| b.len() < capped) {
        let alloc_bytes = if let Some(prev) = stage.as_ref() {
            (prev.len() * 2).max(capped).min(STAGE_CAP_BYTES)
        } else if capped >= 64 * 1024 * 1024 {
            (capped + LARGE_STAGE_HEADROOM_BYTES).min(STAGE_CAP_BYTES)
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

fn kv_page_dims(
    meta: HostCacheMeta<'_>,
    layout: StateLayout,
    skip_vram: bool,
) -> (usize, usize, usize, usize, usize) {
    let (page_k, page_s) = kv_page_byte_strides(
        meta.kv_quant,
        meta.config.num_key_value_heads as usize,
        meta.config.head_dim as usize,
    );
    let vram_pages = meta
        .qsa_vram_cap_tokens
        .div_ceil(KV_PAGE_TOKENS)
        .min(layout.qsa_num_pages);
    let (vk, vs) = if skip_vram {
        (0, 0)
    } else {
        (vram_pages * page_k, vram_pages * page_s)
    };
    (vram_pages, page_k, page_s, vk, vs)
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
        arena: &DeviceArena,
        src: DevSlice,
        buf_off: usize,
        len: usize,
    ) -> Result<(), EngineError> {
        if len == 0 {
            return Ok(());
        }
        self.queue_d2h(rt, buf_off, len, |l, s, so, d, t| {
            src.offset_bytes(d).copy_d2h(arena, l, s, so, t, None, &[])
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

    fn finish(self, rt: &mut L0Runtime) -> Result<StagedPayload, EngineError> {
        if !self.regions.is_empty() {
            rt.copy()?.synchronize()?;
        }
        if let Some(mut buf) = self.overflow {
            let src = self.st.as_bytes();
            for (buf_off, st_off, len) in self.regions {
                buf[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
            }
            for (buf_off, data) in self.host_copies {
                buf[buf_off..buf_off + data.len()].copy_from_slice(&data);
            }
            return Ok(StagedPayload::Assembled(buf));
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

fn calc_stage_d2h_bytes(
    qsa_k_idx: &[DevSlice],
    has_ple: bool,
    layout: StateLayout,
    vram_k_b: usize,
    vram_s_b: usize,
) -> usize {
    let kv_b = if vram_k_b > 0 {
        2 * align64(vram_k_b)
    } else {
        0
    } + if vram_s_b > 0 {
        2 * align64(vram_s_b)
    } else {
        0
    };
    let idx_b = align64(layout.qsa_idx_bytes_per_layer);
    let layers_b: usize = qsa_k_idx
        .iter()
        .map(|k| kv_b + usize::from(k.addr() != 0 && layout.qsa_idx_bytes_per_layer > 0) * idx_b)
        .sum();
    align64(layout.gdn_conv_bytes)
        + align64(layout.gdn_rec_bytes)
        + layers_b
        + usize::from(has_ple && layout.ple_hist_bytes > 0) * align64(layout.ple_hist_bytes)
}

struct QsaXferCtx<'a> {
    layout: StateLayout,
    page_k_b: usize,
    page_s_b: usize,
    vram_k_b: usize,
    vram_s_b: usize,
    host_start_page: usize,
    host_pages: usize,
    k_plan: KvPairPlan<'a>,
    s_plan: KvPairPlan<'a>,
}

impl<'a> QsaXferCtx<'a> {
    fn new(
        layout: StateLayout,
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
            layout,
            page_k_b,
            page_s_b,
            vram_k_b,
            vram_s_b,
            host_start_page,
            host_pages: layout.qsa_num_pages.saturating_sub(host_start_page),
            k_plan: mk(page_k_b, vram_k_b),
            s_plan: mk(page_s_b, vram_s_b),
        }
    }
}

fn stage_one_qsa_layer_d2h<H: PrefixCacheHost>(
    batch: &mut D2hBatch<'_>,
    host: &mut H,
    slot: usize,
    ctx: &QsaXferCtx<'_>,
    (qi, k_idx, lo): (usize, DevSlice, &LayerOffsets),
) -> Result<(), EngineError> {
    let (k_len, s_len) = (
        ctx.layout.qsa_k_bytes_per_layer,
        ctx.layout.qsa_s_bytes_per_layer,
    );
    {
        let (rt, arena, kv_layers) = host.state_transfer_mut();
        let kv = &kv_layers[qi];
        batch.queue_kv_pair_vram(rt, (&kv.k_pages, &kv.v_pages), &ctx.k_plan, (lo.k, lo.v))?;
        batch.queue_kv_pair_vram(
            rt,
            (&kv.k_scales, &kv.v_scales),
            &ctx.s_plan,
            (lo.k_scales, lo.v_scales),
        )?;
        if let Some(idx_off) = lo.k_idx {
            batch.queue_slice(
                rt,
                arena,
                k_idx,
                idx_off,
                ctx.layout.qsa_idx_bytes_per_layer,
            )?;
        }
    }
    if k_len > ctx.vram_k_b || s_len > ctx.vram_s_b {
        host.read_host_kv_overflow(
            slot,
            qi,
            (ctx.host_start_page, ctx.host_pages),
            (ctx.page_k_b, ctx.page_s_b),
            (ctx.vram_k_b, k_len, ctx.vram_s_b, s_len),
            |k, v, ks, vs| {
                if !k.is_empty() {
                    batch.push_host(lo.k + ctx.vram_k_b, k);
                    batch.push_host(lo.v + ctx.vram_k_b, v);
                }
                if !ks.is_empty() {
                    batch.push_host(lo.k_scales + ctx.vram_s_b, ks);
                    batch.push_host(lo.v_scales + ctx.vram_s_b, vs);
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

/// Captures GPU/host state of `slot` into `stage` via a single batched BCS D2H `synchronize()`.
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
        Some(cap) => compute_state_layout_with_qsa_pages(host, tokens.len(), cap.hot_pages_count()),
        None => compute_state_layout(host, tokens.len()),
    };
    let (meta, sm) = (host.cache_meta(), host.slot_meta(slot));
    let skip_vram = sm.migrated || cold_cap.is_some();
    let dims = kv_page_dims(meta, layout, skip_vram);
    let (has_ple, migrated, use_paged_vram) = (meta.has_ple, sm.migrated, sm.use_paged_vram);
    let page_table = if use_paged_vram && !skip_vram {
        sm.page_table.to_vec()
    } else {
        Vec::new()
    };
    let d2h_bytes = calc_stage_d2h_bytes(sm.qsa_k_idx, has_ple, layout, dims.3, dims.4);
    let (gdn_conv, gdn_rec, ple_hist, slot_tok_hist) = (
        sm.gdn_conv_all,
        sm.gdn_rec_all,
        sm.ple_conv_hist,
        sm.tok_hist,
    );
    let qsa_layers: Vec<(usize, DevSlice)> = sm.qsa_k_idx.iter().copied().enumerate().collect();
    let offs = layout.offsets(qsa_layers.iter().map(|(_, k_idx)| k_idx.addr() != 0));

    let payload = if let Some(cap) = cold_cap.as_ref().filter(|_| d2h_bytes == 0) {
        let mut assembled = vec![0u8; layout.total_bytes];
        for (&(qi, _), lo) in qsa_layers.iter().zip(&offs.layers) {
            stage_cold_hot_spans_d2h(host, slot, qi, (dims.1, dims.2), cap, lo, |off, data| {
                assembled[off..off + data.len()].copy_from_slice(data);
            })?;
        }
        StagedPayload::Assembled(assembled)
    } else {
        if slot == 0 && layout.gdn_rec_bytes > 0 {
            host.sync_gdn_rec_to_primary()?;
        }
        let stage_buf = ensure_stage_buf(stage, host.state_transfer_mut().0, d2h_bytes.max(4096))?;
        if d2h_bytes > 0 || migrated {
            host.state_transfer_mut().0.compute()?.synchronize()?;
        }
        let mut batch = D2hBatch::new(stage_buf, layout.total_bytes);
        {
            let (rt, arena, _) = host.state_transfer_mut();
            batch.queue_slice(rt, arena, gdn_conv, offs.gdn_conv, layout.gdn_conv_bytes)?;
            batch.queue_slice(rt, arena, gdn_rec, offs.gdn_rec, layout.gdn_rec_bytes)?;
        }
        if let Some(cap) = cold_cap.as_ref() {
            for (&(qi, k_idx), lo) in qsa_layers.iter().zip(&offs.layers) {
                if let Some(idx_off) = lo.k_idx {
                    let (rt, arena, _) = host.state_transfer_mut();
                    batch.queue_slice(rt, arena, k_idx, idx_off, layout.qsa_idx_bytes_per_layer)?;
                }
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
        } else {
            let host_start = if migrated { 0 } else { dims.0 };
            let qsa_ctx = QsaXferCtx::new(layout, &page_table, use_paged_vram, dims, host_start);
            for (&(qi, k_idx), lo) in qsa_layers.iter().zip(&offs.layers) {
                stage_one_qsa_layer_d2h(&mut batch, host, slot, &qsa_ctx, (qi, k_idx, lo))?;
            }
        }
        if has_ple {
            let (rt, arena, _) = host.state_transfer_mut();
            batch.queue_slice(rt, arena, ple_hist, offs.ple_hist, layout.ple_hist_bytes)?;
        }
        batch.finish(host.state_transfer_mut().0)?
    };
    let hot_expert_sketch = host.extract_hot_sketch(SKETCH_TOP_K);
    Ok(StagedSnapshot {
        tokens: tokens.to_vec(),
        multimodal_spans,
        next_token,
        tok_hist: slot_tok_hist,
        layout,
        payload,
        hot_expert_sketch,
        cold_extents: cold_cap.map(|c| c.payload),
    })
}

fn restore_qsa_k_idx_slice<H: PrefixCacheHost>(
    host: &mut H,
    stage_buf: &mut PinnedHostBuffer,
    k_idx: DevSlice,
    buf: &[u8],
    idx_off: usize,
    idx_bytes: usize,
) -> Result<(), EngineError> {
    let copy_b = idx_bytes.min(k_idx.alloc_bytes());
    let (rt, arena, _) = host.state_transfer_mut();
    if copy_b > 0 {
        copy_dev_slice_h2d_chunked(
            arena,
            rt.compute()?,
            k_idx,
            &buf[idx_off..idx_off + copy_b],
            stage_buf,
        )?;
    }
    if k_idx.alloc_bytes() > copy_b {
        let list = rt.compute()?;
        k_idx
            .offset_bytes(copy_b)
            .fill_zero(arena, list, k_idx.alloc_bytes() - copy_b)?;
        list.synchronize()?;
    }
    Ok(())
}

fn restore_one_qsa_layer<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    stage_buf: &mut PinnedHostBuffer,
    buf: &[u8],
    ctx: &QsaXferCtx<'_>,
    (qi, k_idx, lo): (usize, DevSlice, &LayerOffsets),
) -> Result<(), EngineError> {
    let (k_len, s_len) = (
        ctx.layout.qsa_k_bytes_per_layer,
        ctx.layout.qsa_s_bytes_per_layer,
    );
    {
        let (rt, _, kv_layers) = host.state_transfer_mut();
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
    if k_len > ctx.vram_k_b || s_len > ctx.vram_s_b {
        host.write_host_kv_overflow(
            slot,
            qi,
            (
                ctx.vram_k_b / ctx.page_k_b,
                k_len.saturating_sub(ctx.vram_k_b) / ctx.page_k_b,
            ),
            (ctx.vram_k_b, ctx.vram_s_b),
            [
                &buf[lo.k + ctx.vram_k_b..lo.k + k_len],
                &buf[lo.v + ctx.vram_k_b..lo.v + k_len],
                &buf[lo.k_scales + ctx.vram_s_b..lo.k_scales + s_len],
                &buf[lo.v_scales + ctx.vram_s_b..lo.v_scales + s_len],
            ],
        )?;
    }
    if let Some(idx_off) = lo.k_idx {
        restore_qsa_k_idx_slice(
            host,
            stage_buf,
            k_idx,
            buf,
            idx_off,
            ctx.layout.qsa_idx_bytes_per_layer,
        )?;
    }
    Ok(())
}

fn restore_cold_hot_spans<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    qi: usize,
    (page_k_b, page_s_b): (usize, usize),
    box_dir: &ColdBoxDirectory,
    buf: &[u8],
    lo: &LayerOffsets,
) -> Result<(), EngineError> {
    let sink_n = box_dir.hot_sink_pages as usize;
    let tail_start = box_dir.hot_tail_start_page as usize;
    let tail_n = box_dir.hot_tail_pages as usize;
    let mut write_span =
        |start_page: usize, num_pages: usize, src_page_off: usize| -> Result<(), EngineError> {
            if num_pages == 0 {
                return Ok(());
            }
            let (k_off, k_b) = (src_page_off * page_k_b, num_pages * page_k_b);
            let (s_off, s_b) = (src_page_off * page_s_b, num_pages * page_s_b);
            host.write_host_kv_overflow(
                slot,
                qi,
                (start_page, num_pages),
                (start_page * page_k_b, start_page * page_s_b),
                [
                    &buf[lo.k + k_off..lo.k + k_off + k_b],
                    &buf[lo.v + k_off..lo.v + k_off + k_b],
                    &buf[lo.k_scales + s_off..lo.k_scales + s_off + s_b],
                    &buf[lo.v_scales + s_off..lo.v_scales + s_off + s_b],
                ],
            )
        };
    write_span(0, sink_n, 0)?;
    write_span(tail_start, tail_n, sink_n)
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
    let has_ple = meta.has_ple;
    let is_cold = cold_mount.is_some();
    let restore_to_host =
        is_cold || (sm.has_host_sparse_kv && tokens.len() > meta.qsa_vram_cap_tokens);
    let dims = kv_page_dims(meta, layout, restore_to_host);
    let (gdn_conv, gdn_rec, ple_hist) = (sm.gdn_conv_all, sm.gdn_rec_all, sm.ple_conv_hist);
    let qsa_layers: Vec<(usize, DevSlice)> = sm.qsa_k_idx.iter().copied().enumerate().collect();
    let offs = layout.offsets(qsa_layers.iter().map(|(_, k_idx)| k_idx.addr() != 0));
    let needs_gpu_h2d = layout.gdn_conv_bytes > 0
        || layout.gdn_rec_bytes > 0
        || (layout.ple_hist_bytes > 0 && has_ple)
        || dims.3 > 0
        || dims.4 > 0
        || offs.layers.iter().any(|lo| lo.k_idx.is_some());

    let mut stage_buf = if needs_gpu_h2d {
        let max_xfer = layout
            .gdn_rec_bytes
            .max(layout.gdn_conv_bytes)
            .max(layout.qsa_k_bytes_per_layer)
            .max(layout.qsa_idx_bytes_per_layer)
            .max(layout.ple_hist_bytes);
        Some(ensure_stage_buf(
            stage,
            host.state_transfer_mut().0,
            max_xfer,
        )?)
    } else {
        None
    };

    if let Some(st) = stage_buf.as_deref_mut() {
        let (rt, arena, _) = host.state_transfer_mut();
        for (sl, off, len) in [
            (gdn_conv, offs.gdn_conv, layout.gdn_conv_bytes),
            (gdn_rec, offs.gdn_rec, layout.gdn_rec_bytes),
        ] {
            if len > 0 {
                copy_dev_slice_h2d_chunked(arena, rt.compute()?, sl, &buf[off..off + len], st)?;
            }
        }
    }

    let (use_paged_vram, page_table) =
        host.prepare_restore_kv_backing(slot, tokens.len(), restore_to_host)?;
    if let Some((box_dir, guard)) = cold_mount {
        for (&(qi, k_idx), lo) in qsa_layers.iter().zip(&offs.layers) {
            restore_cold_hot_spans(host, slot, qi, (dims.1, dims.2), &box_dir, buf, lo)?;
            if let (Some(idx_off), Some(st)) = (lo.k_idx, stage_buf.as_deref_mut()) {
                restore_qsa_k_idx_slice(
                    host,
                    st,
                    k_idx,
                    buf,
                    idx_off,
                    layout.qsa_idx_bytes_per_layer,
                )?;
            }
        }
        if !host.mount_cold_extents(slot, tokens.len(), &box_dir, guard)? {
            return Err(EngineError::Runtime(
                "host does not support cold extent mounting".into(),
            ));
        }
    } else if let Some(st) = stage_buf.as_deref_mut() {
        let qsa_ctx = QsaXferCtx::new(layout, &page_table, use_paged_vram, dims, 0);
        for (&(qi, k_idx), lo) in qsa_layers.iter().zip(&offs.layers) {
            restore_one_qsa_layer(host, slot, st, buf, &qsa_ctx, (qi, k_idx, lo))?;
        }
    }

    if layout.ple_hist_bytes > 0 && has_ple {
        if let Some(st) = stage_buf {
            let (rt, arena, _) = host.state_transfer_mut();
            copy_dev_slice_h2d_chunked(
                arena,
                rt.compute()?,
                ple_hist,
                &buf[offs.ple_hist..offs.ple_hist + layout.ple_hist_bytes],
                st,
            )?;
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
