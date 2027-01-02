//! Hardware BCS ↔ CCS asynchronous L2 prefix-cache snapshot capture and H2D restoration over
//! [`crate::state::StateArena`] segments plus optional external `Paged`/`Tiered` KV caches.
//!
//! At prefill end, CCS copies only the tiny mutable tail (live recurrent states, circular rings,
//! and any partial KV page `tokens % 64 != 0`) into a dedicated GPU staging buffer, flushes L3
//! and emits a VRAM semaphore signal (`ImmediateList::signal_for_copy`), and immediately resumes
//! Token-1 Decode with zero host wait. Hardware BCS (`XY_BLOCK_COPY_BLT`) waits on that VRAM
//! semaphore in hardware and asynchronously D2H-copies all immutable full KV pages plus the
//! staged mutable tail into pinned host RAM in parallel with Token-1 Decode.

use std::time::Instant;

use xedeek_gpu::{DeviceBuffer, Event, ImmediateList, L0Result, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::api::MultimodalSpanKey;

use super::store::{
    compute_state_layout, compute_state_layout_with_kv_pages, ArenaSplitPlan, CaptureOutcome,
    ColdExtentCapture, ExternalKvKind, ExternalKvTransfer, HostCacheMeta, LayerOffsets,
    MutableTailPlan, PagedDeinterleaveRegion, PagedTailPlan, PendingBcsSnapshot, PendingFence,
    PrefixCacheHost, PrefixSnapshot, StagedPayload, StagedSnapshot, StateLayout, StateOffsets,
    TieredTailPlan, SKETCH_TOP_K,
};
use crate::causal_target::{align64, DevSlice};
use crate::kv::nvme::ColdBoxDirectory;
use crate::kv::nvme_cache::copy_host_to_dev_at_chunked;
use crate::kv::paged::PagedKvDevice;
use crate::kv::KV_PAGE_TOKENS;
use crate::state::{SnapshotSegment, StateArena, StateKind};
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

/// Exact upper bound on GPU VRAM mutable-tail staging bytes (`recurrent + SWA rings + 1 KV page`).
#[must_use]
pub(crate) fn mutable_tail_upper_bound(
    meta: HostCacheMeta,
    arena_segs: &[SnapshotSegment],
) -> usize {
    let mut bytes = 0usize;
    for seg in arena_segs {
        let probe_len = match seg.kind {
            StateKind::AppendOnlyPaged { token_bias, .. } => (1isize - token_bias).max(1) as usize,
            _ => 1,
        };
        let (_, mut_b) = seg
            .kind
            .snapshot_immutable_mutable_split(probe_len, meta.max_ctx);
        if mut_b > 0 {
            bytes += align64(mut_b);
        }
    }
    bytes += match meta.external_kv {
        ExternalKvKind::None => 0,
        ExternalKvKind::Paged { bytes_per_page } => align64(bytes_per_page),
        ExternalKvKind::Tiered {
            num_layers,
            page_k_bytes,
            page_s_bytes,
        } => num_layers * (2 * align64(page_k_bytes) + 2 * align64(page_s_bytes)),
    };
    bytes
}

/// Owned host/device staging buffers and hardware CCS↔BCS interlock events.
#[derive(Default)]
pub(crate) struct AsyncSnapshotBuffers {
    stage_host: Option<PinnedHostBuffer>,
    stage_gpu: Option<DeviceBuffer>,
    ev_ccs_ready: Option<Event>,
    ev_bcs_done: Option<Event>,
}

impl AsyncSnapshotBuffers {
    /// Pre-allocates pinned host staging, GPU mutable-tail staging, and CCS↔BCS events at load time.
    pub(crate) fn preallocate(
        &mut self,
        rt: &mut L0Runtime,
        host_want: usize,
        gpu_want: usize,
    ) -> Result<(), EngineError> {
        if host_want > 0 {
            let _ = ensure_stage_buf(&mut self.stage_host, rt, host_want)?;
        }
        if gpu_want > 0 {
            let _ = self.ensure_gpu_stage(rt, gpu_want)?;
        }
        self.ensure_events(rt)
    }

    fn ensure_events(&mut self, rt: &L0Runtime) -> Result<(), EngineError> {
        if self.ev_ccs_ready.is_none() || self.ev_bcs_done.is_none() {
            let pool = rt.create_event_pool(2)?;
            // Each `Event` holds an `Arc` to the pool inner, keeping it alive for both events.
            self.ev_ccs_ready = Some(pool.create_event()?);
            self.ev_bcs_done = Some(pool.create_event()?);
        }
        Ok(())
    }

    fn ensure_gpu_stage(
        &mut self,
        rt: &L0Runtime,
        want_bytes: usize,
    ) -> Result<&mut DeviceBuffer, EngineError> {
        let want = align64(want_bytes).max(4096);
        if self.stage_gpu.as_ref().is_none_or(|b| b.len() < want) {
            self.stage_gpu = Some(rt.alloc_device_aligned(want)?);
        }
        Ok(self.stage_gpu.as_mut().expect("gpu stage initialized"))
    }

    pub(crate) fn is_bcs_done(&self) -> Result<bool, EngineError> {
        match self.ev_bcs_done.as_ref() {
            Some(ev) => Ok(ev.is_complete()?),
            None => Ok(true),
        }
    }

    pub(crate) fn wait_bcs_done(&self) -> Result<(), EngineError> {
        if let Some(ev) = self.ev_bcs_done.as_ref() {
            ev.wait()?;
        }
        Ok(())
    }

    pub(crate) fn host_stage_bytes(&self) -> Option<&[u8]> {
        self.stage_host.as_ref().map(PinnedHostBuffer::as_bytes)
    }

    /// Restores a [`PrefixSnapshot`] into `slot`'s GPU/host state using `self`'s pinned staging buffer.
    pub(crate) fn restore_snapshot_slot<H: PrefixCacheHost>(
        &mut self,
        host: &mut H,
        slot: usize,
        snap: PrefixSnapshot,
    ) -> Result<(), EngineError> {
        restore_snapshot_slot(host, slot, &mut self.stage_host, snap)
    }

    /// Captures GPU/host state of `slot` asynchronously using CCS mutable-tail D2D staging +
    /// hardware VRAM semaphore signal + parallel BCS D2H (`XY_BLOCK_COPY_BLT`) with zero host wait.
    pub(crate) fn stage_snapshot_async_slot<H: PrefixCacheHost>(
        &mut self,
        host: &mut H,
        slot: usize,
        tokens: &[i32],
        multimodal_spans: Vec<MultimodalSpanKey>,
        next_token: Option<i32>,
    ) -> Result<CaptureOutcome, EngineError> {
        let t0 = Instant::now();
        let cold_cap = host.capture_cold_extents(slot, tokens.len())?;
        let layout = match cold_cap.as_ref() {
            Some(cap) => {
                compute_state_layout_with_kv_pages(host, tokens.len(), cap.hot_pages_count())
            }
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
        let mut_plan = plan_mutable_tail(
            meta,
            &arena_segs,
            &offs,
            dims,
            use_paged_vram,
            &page_table,
            tokens.len(),
            skip_vram,
        )?;

        #[cfg(test)]
        if let Some(offline_res) = host.try_offline_async_capture(
            slot,
            tokens,
            &multimodal_spans,
            next_token,
            tok_hist,
            &layout,
            &offs,
            &mut_plan,
        ) {
            return offline_res;
        }

        let d2h_bytes = mut_plan.host_stage_bytes;
        let (payload, is_in_flight) = if d2h_bytes == 0 {
            let assembled = capture_zero_dma_payload(
                host,
                slot,
                &layout,
                &offs,
                dims,
                migrated,
                cold_cap.as_ref(),
            )?;
            (StagedPayload::Assembled(assembled), false)
        } else {
            self.capture_gpu_async_payload(
                host,
                slot,
                tokens.len(),
                (meta, migrated, use_paged_vram, dims),
                (&layout, &offs, &arena_segs, &page_table, &mut_plan),
                cold_cap.as_ref(),
            )?
        };

        let hot_expert_sketch = host.extract_hot_sketch(SKETCH_TOP_K);
        let staged = StagedSnapshot {
            tokens: tokens.to_vec(),
            multimodal_spans,
            next_token,
            tok_hist,
            layout,
            payload,
            hot_expert_sketch,
            cold_extents: cold_cap.map(|c| c.payload),
        };
        let host_stall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        tracing::debug!(
            slot,
            tokens = tokens.len(),
            d2h_bytes,
            mutable_gpu_bytes = mut_plan.mutable_gpu_bytes,
            async_bcs = is_in_flight,
            host_stall_ms = format_args!("{host_stall_ms:.3}"),
            "prefix_cache L2 snapshot handoff"
        );
        Ok(finish_capture_outcome(
            slot,
            staged,
            is_in_flight,
            host_stall_ms,
        ))
    }

    fn capture_gpu_async_payload<H: PrefixCacheHost>(
        &mut self,
        host: &mut H,
        slot: usize,
        num_tokens: usize,
        (meta, migrated, use_paged_vram, dims): (
            HostCacheMeta,
            bool,
            bool,
            (usize, usize, usize, usize, usize),
        ),
        (layout, offs, arena_segs, page_table, mut_plan): (
            &StateLayout,
            &StateOffsets,
            &[SnapshotSegment],
            &[i32],
            &MutableTailPlan,
        ),
        cold_cap: Option<&ColdExtentCapture>,
    ) -> Result<(StagedPayload, bool), EngineError> {
        if slot == 0 && !arena_segs.is_empty() {
            host.sync_gdn_rec_to_primary()?;
        }
        {
            let rt = host.state_transfer_mut().0;
            self.ensure_events(rt)?;
            let _ = ensure_stage_buf(
                &mut self.stage_host,
                rt,
                stage_want_bytes(meta.external_kv, mut_plan.host_stage_bytes),
            )?;
            if mut_plan.mutable_gpu_bytes > 0 {
                let _ = self.ensure_gpu_stage(rt, mut_plan.mutable_gpu_bytes)?;
            }
        }
        let ev_ccs_ready = self
            .ev_ccs_ready
            .as_ref()
            .expect("ev_ccs_ready initialized");
        let ev_bcs_done = self.ev_bcs_done.as_ref().expect("ev_bcs_done initialized");
        ev_ccs_ready.reset()?;
        ev_bcs_done.reset()?;

        // Only host-sparse migrated slots read CPU-accessible `host_k_pages` written by CCS.
        if migrated {
            host.state_transfer_mut().0.compute()?.synchronize()?;
        }
        // Phase 1 (CCS): stage ONLY the tiny mutable tail into `stage_gpu` (zero host wait).
        if mut_plan.mutable_gpu_bytes > 0 {
            let stage_gpu = self.stage_gpu.as_mut().expect("gpu stage initialized");
            enqueue_ccs_mutable_tail_stage(
                host, slot, num_tokens, arena_segs, mut_plan, stage_gpu,
            )?;
        }
        // Phase 2 (CCS -> BCS VRAM interlock): flush CCS L3 & signal VRAM semaphore (zero wait).
        host.state_transfer_mut()
            .0
            .compute()?
            .signal_for_copy(ev_ccs_ready)?;

        // Phase 3 (Hardware BCS): wait on `ev_ccs_ready` in hardware, then D2H immutable + tail.
        let stage_host = self.stage_host.as_mut().expect("host stage initialized");
        let mut batch = D2hBatch::new(stage_host, layout.total_bytes, Some(ev_ccs_ready));
        enqueue_bcs_immutable_sources(
            &mut batch,
            host,
            slot,
            num_tokens,
            (migrated, use_paged_vram, dims),
            (layout, offs, arena_segs, page_table, mut_plan),
            cold_cap,
        )?;
        if let Some(stage_gpu) = self
            .stage_gpu
            .as_ref()
            .filter(|_| mut_plan.mutable_gpu_bytes > 0)
        {
            batch.queue_mutable_stage_d2h(
                host.state_transfer_mut().0,
                stage_gpu,
                mut_plan,
                offs,
            )?;
        }
        batch.finish_async_or_sync(host.state_transfer_mut().0, ev_bcs_done)
    }
}

fn finish_capture_outcome(
    slot: usize,
    staged: StagedSnapshot,
    is_in_flight: bool,
    host_stall_ms: f64,
) -> CaptureOutcome {
    if is_in_flight {
        CaptureOutcome::InFlight {
            pending: PendingBcsSnapshot {
                slot,
                staged,
                fence: PendingFence::LiveGpu,
            },
            host_stall_ms,
        }
    } else {
        CaptureOutcome::Ready {
            staged,
            host_stall_ms,
        }
    }
}

fn capture_zero_dma_payload<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    layout: &StateLayout,
    offs: &StateOffsets,
    dims: (usize, usize, usize, usize, usize),
    migrated: bool,
    cold_cap: Option<&ColdExtentCapture>,
) -> Result<Vec<u8>, EngineError> {
    let mut assembled = vec![0u8; layout.total_bytes];
    if let Some(cap) = cold_cap {
        for (qi, lo) in offs.layers.iter().enumerate() {
            stage_cold_hot_spans_d2h(host, slot, qi, (dims.1, dims.2), cap, lo, |off, data| {
                assembled[off..off + data.len()].copy_from_slice(data);
            })?;
        }
        return Ok(assembled);
    }
    if migrated && !offs.layers.is_empty() {
        host.state_transfer_mut().0.compute()?.synchronize()?;
        for (qi, lo) in offs.layers.iter().enumerate() {
            host.read_host_kv_overflow(
                slot,
                qi,
                (0, layout.kv_num_pages),
                (dims.1, dims.2),
                (
                    0,
                    layout.kv_k_bytes_per_layer,
                    0,
                    layout.kv_s_bytes_per_layer,
                ),
                |k, v, ks, vs| {
                    for (off, data) in [(lo.k, k), (lo.v, v), (lo.k_scales, ks), (lo.v_scales, vs)]
                    {
                        if !data.is_empty() {
                            assembled[off..off + data.len()].copy_from_slice(data);
                        }
                    }
                },
            )?;
        }
    }
    Ok(assembled)
}

fn enqueue_bcs_immutable_sources<H: PrefixCacheHost>(
    batch: &mut D2hBatch<'_>,
    host: &mut H,
    slot: usize,
    num_tokens: usize,
    (migrated, use_paged_vram, dims): (bool, bool, (usize, usize, usize, usize, usize)),
    (layout, offs, arena_segs, page_table, mut_plan): (
        &StateLayout,
        &StateOffsets,
        &[SnapshotSegment],
        &[i32],
        &MutableTailPlan,
    ),
    cold_cap: Option<&ColdExtentCapture>,
) -> Result<(), EngineError> {
    if !arena_segs.is_empty() {
        let (rt, arena, _) = host.state_transfer_mut();
        let arena = arena.ok_or_else(|| EngineError::Runtime("missing StateArena".into()))?;
        for a in &mut_plan.arena {
            if a.imm_len > 0 {
                batch.queue_slice(rt, arena, arena_segs[a.seg_idx].slice, a.buf_off, a.imm_len)?;
            }
        }
    }
    if let Some((kv_off, _)) = offs.paged_kv {
        let full_pages = num_tokens / KV_PAGE_TOKENS;
        if let (rt, _, ExternalKvTransfer::Paged(kv)) = host.state_transfer_mut() {
            batch.queue_paged_full_pages(rt, kv, slot, kv_off, full_pages)?;
        }
    } else if let Some(cap) = cold_cap {
        for (qi, lo) in offs.layers.iter().enumerate() {
            stage_cold_hot_spans_d2h(host, slot, qi, (dims.1, dims.2), cap, lo, |off, data| {
                batch.push_host(off, data);
            })?;
        }
    } else if !offs.layers.is_empty() {
        let imm_pages = mut_plan.immutable_vram_pages;
        let imm_dims = (
            imm_pages,
            dims.1,
            dims.2,
            imm_pages * dims.1,
            imm_pages * dims.2,
        );
        let qsa_ctx = TieredXferCtx::new(
            layout,
            page_table,
            use_paged_vram,
            imm_dims,
            if migrated { 0 } else { dims.0 },
        );
        // Overflow host pages start after ALL VRAM pages (`dims.0`), not just `imm_pages`.
        let full_vram_ctx = TieredXferCtx {
            vram_k_b: dims.3,
            vram_s_b: dims.4,
            ..qsa_ctx
        };
        for (qi, lo) in offs.layers.iter().enumerate() {
            stage_one_tiered_layer_d2h(batch, host, slot, &full_vram_ctx, (qi, lo))?;
        }
    }
    Ok(())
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

/// Computes the exact split between immutable full VRAM pages (safe for parallel BCS D2H) and
/// mutable tail slices (staged on CCS into `stage_gpu` before Token-1 Decode starts).
#[expect(
    clippy::too_many_arguments,
    reason = "pure deterministic snapshot transfer planner shared by live GPU and offline tests"
)]
pub(crate) fn plan_mutable_tail(
    meta: HostCacheMeta,
    arena_segs: &[SnapshotSegment],
    offs: &StateOffsets,
    dims: (usize, usize, usize, usize, usize),
    use_paged_vram: bool,
    page_table: &[i32],
    num_tokens: usize,
    skip_vram: bool,
) -> Result<MutableTailPlan, EngineError> {
    let mut gpu_cur = 0usize;
    let mut host_cur = 0usize;
    let mut arena = Vec::with_capacity(arena_segs.len());
    for (seg_idx, (seg, &(buf_off, len))) in arena_segs.iter().zip(&offs.arena).enumerate() {
        let (imm_raw, _) = seg
            .kind
            .snapshot_immutable_mutable_split(num_tokens, meta.max_ctx);
        let imm_len = imm_raw.min(len);
        let mut_len = len - imm_len;
        let gpu_off = gpu_cur;
        if mut_len > 0 {
            gpu_cur = align64(gpu_cur + mut_len);
        }
        if imm_len > 0 {
            host_cur = align64(host_cur + imm_len);
        }
        arena.push(ArenaSplitPlan {
            seg_idx,
            buf_off,
            imm_len,
            mut_len,
            gpu_off,
        });
    }

    let full_pages = num_tokens / KV_PAGE_TOKENS;
    let has_partial = num_tokens > 0 && !num_tokens.is_multiple_of(KV_PAGE_TOKENS);

    let paged_tail = if let Some((kv_off, _)) = offs.paged_kv {
        let ExternalKvKind::Paged { bytes_per_page } = meta.external_kv else {
            return Err(EngineError::InvalidKvPlan(
                "paged_kv offset without ExternalKvKind::Paged",
            ));
        };
        if full_pages > 0 {
            host_cur = align64(host_cur + full_pages * bytes_per_page);
        }
        if has_partial {
            let gpu_off = gpu_cur;
            gpu_cur = align64(gpu_cur + bytes_per_page);
            Some(PagedTailPlan {
                buf_off: kv_off + full_pages * bytes_per_page,
                full_pages,
                page_bytes: bytes_per_page,
                gpu_off,
            })
        } else {
            None
        }
    } else {
        None
    };

    let (immutable_vram_pages, tiered_tail) = plan_tiered_tail(
        offs.layers.len(),
        dims,
        use_paged_vram,
        page_table,
        (full_pages, has_partial, skip_vram),
        &mut gpu_cur,
        &mut host_cur,
    )?;

    if gpu_cur > 0 {
        host_cur = align64(host_cur + gpu_cur);
    }

    Ok(MutableTailPlan {
        arena,
        paged_tail,
        tiered_tail,
        mutable_gpu_bytes: gpu_cur,
        immutable_vram_pages,
        host_stage_bytes: host_cur,
    })
}

fn plan_tiered_tail(
    num_layers: usize,
    (vram_pages, page_k_b, page_s_b, _, _): (usize, usize, usize, usize, usize),
    use_paged_vram: bool,
    page_table: &[i32],
    (full_pages, has_partial, skip_vram): (usize, bool, bool),
    gpu_cur: &mut usize,
    host_cur: &mut usize,
) -> Result<(usize, Option<TieredTailPlan>), EngineError> {
    if skip_vram || num_layers == 0 || vram_pages == 0 {
        return Ok((0, None));
    }
    let (immutable_vram_pages, tiered_tail) =
        if has_partial && full_pages < vram_pages {
            let tail_phys =
                if use_paged_vram {
                    usize::try_from(*page_table.get(full_pages).ok_or(
                        EngineError::InvalidKvPlan("tiered partial tail page exceeds page_table"),
                    )?)
                    .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?
                } else {
                    full_pages
                };
            let mut layer_gpu_offs = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let ok = *gpu_cur;
                *gpu_cur = align64(*gpu_cur + page_k_b);
                let ov = *gpu_cur;
                *gpu_cur = align64(*gpu_cur + page_k_b);
                let oks = *gpu_cur;
                *gpu_cur = align64(*gpu_cur + page_s_b);
                let ovs = *gpu_cur;
                *gpu_cur = align64(*gpu_cur + page_s_b);
                layer_gpu_offs.push([ok, ov, oks, ovs]);
            }
            (
                full_pages,
                Some(TieredTailPlan {
                    imm_pages: full_pages,
                    tail_logical_page: full_pages,
                    tail_phys_page: tail_phys,
                    page_k_b,
                    page_s_b,
                    layer_gpu_offs,
                }),
            )
        } else {
            (vram_pages, None)
        };
    if immutable_vram_pages > 0 {
        let per_layer_imm = if use_paged_vram {
            immutable_vram_pages * (2 * align64(page_k_b) + 2 * align64(page_s_b))
        } else {
            2 * align64(immutable_vram_pages * page_k_b)
                + 2 * align64(immutable_vram_pages * page_s_b)
        };
        *host_cur += num_layers * per_layer_imm;
    }
    Ok((immutable_vram_pages, tiered_tail))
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

pub(crate) fn tiered_kv_dims(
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
    paged_runs: Vec<PagedDeinterleaveRegion>,
    host_copies: Vec<(usize, Vec<u8>)>,
    overflow: Option<Vec<u8>>,
    pending_wait: Option<&'a Event>,
}

impl<'a> D2hBatch<'a> {
    fn new(st: &'a mut PinnedHostBuffer, total_bytes: usize, wait: Option<&'a Event>) -> Self {
        Self {
            st,
            total_bytes,
            stage_off: 0,
            regions: Vec::with_capacity(80),
            paged_runs: Vec::new(),
            host_copies: Vec::new(),
            overflow: None,
            pending_wait: wait,
        }
    }

    fn take_wait(&mut self) -> Option<&'a Event> {
        self.pending_wait.take()
    }

    fn flush_stage(&mut self, rt: &mut L0Runtime) -> Result<(), EngineError> {
        if self.regions.is_empty() && self.paged_runs.is_empty() {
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
        for run in self.paged_runs.drain(..) {
            run.spec.deinterleave(
                &src[run.stage_off..run.stage_off + run.len],
                &mut dst[run.buf_off..run.buf_off + run.len],
            );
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
            &[&Event],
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
            let w_ev = self.take_wait();
            let waits = w_ev.as_slice();
            append(rt.copy()?, self.st, st_off, done, take, waits)?;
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
        self.queue_d2h(rt, buf_off, len, |l, s, so, d, t, w| {
            arena.copy_slice_d2h(src.offset_bytes(d), l, s, (so, t), (None, w))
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
                self.queue_d2h(rt, buf_off, len, |l, s, so, d, t, w| {
                    l.copy_d2h_at(s, so, src, dev_off + d, t, None, w)
                })?;
            }
            Ok(())
        })
    }

    fn queue_paged_full_pages(
        &mut self,
        rt: &mut L0Runtime,
        kv: &PagedKvDevice,
        slot: usize,
        kv_off: usize,
        full_pages: usize,
    ) -> Result<(), EngineError> {
        if full_pages == 0 {
            return Ok(());
        }
        let page_bytes = kv.bytes_per_page();
        let cap = self.st.len();
        let batch_pages = (cap / page_bytes).max(1);
        let mut p_start = 0usize;
        while p_start < full_pages {
            let take_pages = (full_pages - p_start).min(batch_pages);
            let take_bytes = take_pages * page_bytes;
            if self.stage_off + take_bytes > cap {
                self.flush_stage(rt)?;
            }
            let st_off = self.stage_off;
            let w_ev = self.take_wait();
            let waits = w_ev.as_slice();
            let copied = kv.enqueue_full_pages_d2h(
                slot,
                rt.copy()?,
                self.st,
                st_off,
                (p_start, take_pages),
                waits,
            )?;
            let mut spec = kv.deinterleave_spec(slot, p_start + take_pages)?;
            spec.page_table.drain(..p_start);
            self.paged_runs.push(PagedDeinterleaveRegion {
                buf_off: kv_off + p_start * page_bytes,
                stage_off: st_off,
                len: copied,
                spec,
            });
            self.stage_off = align64(st_off + copied);
            p_start += take_pages;
        }
        Ok(())
    }

    fn queue_mutable_stage_d2h(
        &mut self,
        rt: &mut L0Runtime,
        stage_gpu: &DeviceBuffer,
        mut_plan: &MutableTailPlan,
        offs: &StateOffsets,
    ) -> Result<(), EngineError> {
        let total = mut_plan.mutable_gpu_bytes;
        if total == 0 {
            return Ok(());
        }
        let cap = self.st.len();
        if self.stage_off + total <= cap {
            // Fast path: ONE contiguous hardware BCS DMA from GPU staging -> pinned host RAM!
            let base_off = self.stage_off;
            let w_ev = self.take_wait();
            let waits = w_ev.as_slice();
            rt.copy()?
                .copy_d2h_at(self.st, base_off, stage_gpu, 0, total, None, waits)?;
            self.stage_off = align64(base_off + total);
            register_mutable_stage_regions(base_off, mut_plan, offs, &mut self.regions);
            return Ok(());
        }
        // Overflow fallback (>256 MiB snapshot): stream each staged slice individually.
        let mut slices = Vec::new();
        register_mutable_stage_regions(0, mut_plan, offs, &mut slices);
        for (buf_off, gpu_off, len) in slices {
            self.queue_d2h(rt, buf_off, len, |l, s, so, d, t, w| {
                l.copy_d2h_at(s, so, stage_gpu, gpu_off + d, t, None, w)
            })?;
        }
        Ok(())
    }

    fn push_host(&mut self, buf_off: usize, data: &[u8]) {
        if let Some(dst) = self.overflow.as_mut() {
            dst[buf_off..buf_off + data.len()].copy_from_slice(data);
        } else {
            self.host_copies.push((buf_off, data.to_vec()));
        }
    }

    fn finish_async_or_sync(
        mut self,
        rt: &mut L0Runtime,
        ev_bcs_done: &Event,
    ) -> Result<(StagedPayload, bool), EngineError> {
        if self.overflow.is_some() {
            self.flush_stage(rt)?;
            let mut buf = self.overflow.expect("checked");
            for (buf_off, data) in self.host_copies {
                buf[buf_off..buf_off + data.len()].copy_from_slice(&data);
            }
            return Ok((StagedPayload::Assembled(buf), false));
        }
        let w_ev = self.take_wait();
        let waits = w_ev.as_slice();
        // Signal hardware BCS completion fence and submit the BCS batch asynchronously
        // (zero host wait!).
        rt.copy()?.barrier(Some(ev_bcs_done), waits)?;
        Ok((
            StagedPayload::Staged {
                regions: self.regions,
                paged_runs: self.paged_runs,
                host_copies: self.host_copies,
            },
            true,
        ))
    }
}

/// Maps every staged slice inside `stage_gpu[0..mutable_gpu_bytes]` to its `(buf_off, host_off, len)`
/// inside `stage_host[host_base..]`.
pub(crate) fn register_mutable_stage_regions(
    host_base: usize,
    mut_plan: &MutableTailPlan,
    offs: &StateOffsets,
    out: &mut Vec<(usize, usize, usize)>,
) {
    for a in &mut_plan.arena {
        if a.mut_len > 0 {
            out.push((a.buf_off + a.imm_len, host_base + a.gpu_off, a.mut_len));
        }
    }
    if let Some(pt) = &mut_plan.paged_tail {
        out.push((pt.buf_off, host_base + pt.gpu_off, pt.page_bytes));
    }
    if let Some(tt) = &mut_plan.tiered_tail {
        let k_off_delta = tt.tail_logical_page * tt.page_k_b;
        let s_off_delta = tt.tail_logical_page * tt.page_s_b;
        for (lo, g) in offs.layers.iter().zip(&tt.layer_gpu_offs) {
            out.push((lo.k + k_off_delta, host_base + g[0], tt.page_k_b));
            out.push((lo.v + k_off_delta, host_base + g[1], tt.page_k_b));
            out.push((lo.k_scales + s_off_delta, host_base + g[2], tt.page_s_b));
            out.push((lo.v_scales + s_off_delta, host_base + g[3], tt.page_s_b));
        }
    }
}

fn enqueue_ccs_mutable_tail_stage<H: PrefixCacheHost>(
    host: &mut H,
    slot: usize,
    tokens_len: usize,
    arena_segs: &[SnapshotSegment],
    mut_plan: &MutableTailPlan,
    stage_gpu: &mut DeviceBuffer,
) -> Result<(), EngineError> {
    if mut_plan.mutable_gpu_bytes == 0 {
        return Ok(());
    }
    let (rt, arena_opt, ext) = host.state_transfer_mut();
    let compute = rt.compute()?;
    if let Some(arena) = arena_opt {
        for a in &mut_plan.arena {
            if a.mut_len > 0 {
                let seg = arena_segs[a.seg_idx];
                arena.copy_slice_d2d_to_buf(
                    seg.slice.offset_bytes(a.imm_len),
                    compute,
                    stage_gpu,
                    (a.gpu_off, a.mut_len),
                    (None, &[]),
                )?;
            }
        }
    }
    match ext {
        ExternalKvTransfer::None => {}
        ExternalKvTransfer::Paged(kv) => {
            if let Some(pt) = &mut_plan.paged_tail {
                let copied = kv.stage_partial_tail_page_d2d(
                    slot, compute, stage_gpu, pt.gpu_off, tokens_len,
                )?;
                debug_assert_eq!(copied, pt.page_bytes);
            }
        }
        ExternalKvTransfer::Tiered(kv_layers) => {
            if let Some(tt) = &mut_plan.tiered_tail {
                let k_src = tt.tail_phys_page * tt.page_k_b;
                let s_src = tt.tail_phys_page * tt.page_s_b;
                for (kv, g) in kv_layers.iter().zip(&tt.layer_gpu_offs) {
                    compute.copy_d2d_at(
                        stage_gpu,
                        g[0],
                        &kv.k_pages,
                        k_src,
                        tt.page_k_b,
                        None,
                        &[],
                    )?;
                    compute.copy_d2d_at(
                        stage_gpu,
                        g[1],
                        &kv.v_pages,
                        k_src,
                        tt.page_k_b,
                        None,
                        &[],
                    )?;
                    compute.copy_d2d_at(
                        stage_gpu,
                        g[2],
                        &kv.k_scales,
                        s_src,
                        tt.page_s_b,
                        None,
                        &[],
                    )?;
                    compute.copy_d2d_at(
                        stage_gpu,
                        g[3],
                        &kv.v_scales,
                        s_src,
                        tt.page_s_b,
                        None,
                        &[],
                    )?;
                }
            }
        }
    }
    Ok(())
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
    #[cfg(test)]
    if let Some(res) = host.try_offline_restore(slot, &snap) {
        return res;
    }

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
    use crate::kv::PrefillPlan;
    use crate::state::RollbackKind;

    fn sample_meta(external_kv: ExternalKvKind) -> HostCacheMeta {
        HostCacheMeta {
            max_ctx: 4096,
            vram_kv_cap_tokens: 4096,
            prefill_plan: PrefillPlan::Chunked(512),
            can_rewind_default: false,
            external_kv,
        }
    }

    fn seg(idx: usize, kind: StateKind, tokens: usize) -> SnapshotSegment {
        SnapshotSegment {
            descriptor_idx: idx,
            slice: DevSlice::null(),
            byte_len: kind.snapshot_byte_len(tokens, 4096, crate::state::SnapshotMask::Full),
            kind,
        }
    }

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

    #[test]
    fn mutable_tail_plan_splits_recurrent_and_partial_kv_page_from_immutable_full_pages() {
        let gdn = StateKind::RecurrentFixed {
            byte_len: 512,
            ring: None,
            rollback: RollbackKind::SnapshotReplay,
        };
        let k_idx = StateKind::AppendOnlyPaged {
            page_tokens: 4,
            bytes_per_tok: 16,
            ring_cap: None,
            window: None,
            token_bias: 0,
        };
        let swa = StateKind::AppendOnlyPaged {
            page_tokens: 64,
            bytes_per_tok: 16,
            ring_cap: Some(128),
            window: Some(64),
            token_bias: 0,
        };
        let meta = sample_meta(ExternalKvKind::Tiered {
            num_layers: 2,
            page_k_bytes: 256,
            page_s_bytes: 64,
        });

        // 130 tokens = 2 full 64-tok pages (immutable) + 1 partial tail page (mutable).
        // k_idx (4-tok blocks): 130 = 32 full blocks (2048 B immutable) + 1 partial block (64 B mutable).
        let segs_130 = vec![seg(0, gdn, 130), seg(1, k_idx, 130), seg(2, swa, 130)];
        let layout_130 = super::super::store::compute_state_layout_from_parts(meta, &segs_130, 3);
        let offs_130 = layout_130.offsets();
        let dims_130 = tiered_kv_dims(meta, &layout_130, false);
        let pt = [10i32, 3, 7];
        let plan_130 =
            plan_mutable_tail(meta, &segs_130, &offs_130, dims_130, true, &pt, 130, false).unwrap();

        assert_eq!(
            (plan_130.arena[0].imm_len, plan_130.arena[0].mut_len),
            (0, 512)
        );
        assert_eq!(
            (plan_130.arena[1].imm_len, plan_130.arena[1].mut_len),
            (2048, 64)
        );
        assert_eq!(
            (plan_130.arena[2].imm_len, plan_130.arena[2].mut_len),
            (0, 2048)
        );
        assert_eq!(plan_130.immutable_vram_pages, 2);
        let tt = plan_130.tiered_tail.as_ref().unwrap();
        assert_eq!(
            (tt.imm_pages, tt.tail_logical_page, tt.tail_phys_page),
            (2, 2, 7)
        );
        assert_eq!(
            plan_130.mutable_gpu_bytes,
            512 + 64 + 2048 + 2 * (2 * 256 + 2 * 64)
        );
        assert!(plan_130.mutable_gpu_bytes <= mutable_tail_upper_bound(meta, &segs_130));

        // 128 tokens (exact page boundary): zero partial KV page and zero partial k_idx tail!
        let segs_128 = vec![seg(0, gdn, 128), seg(1, k_idx, 128)];
        let layout_128 = super::super::store::compute_state_layout_from_parts(meta, &segs_128, 2);
        let offs_128 = layout_128.offsets();
        let dims_128 = tiered_kv_dims(meta, &layout_128, false);
        let plan_128 =
            plan_mutable_tail(meta, &segs_128, &offs_128, dims_128, true, &pt, 128, false).unwrap();
        assert_eq!(
            (plan_128.arena[1].imm_len, plan_128.arena[1].mut_len),
            (2048, 0)
        );
        assert_eq!(plan_128.immutable_vram_pages, 2);
        assert_eq!(plan_128.tiered_tail, None);
        assert_eq!(plan_128.mutable_gpu_bytes, 512);
    }
}
