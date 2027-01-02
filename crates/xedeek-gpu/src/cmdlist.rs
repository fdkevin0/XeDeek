//! In-order asynchronous `ImmediateList` (Level Zero immediate command list or direct `xe.ko`
//! command stream) and Linux `xe` `gt-c0` idle queue draining.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::context::{L0Context, ListSync};
use crate::error::{ze_check, L0Error, L0Result};
use crate::event::{ticks_delta, ticks_to_ns, Event, EventPool, TimestampEventPool};
use crate::ffi::{
    ze_command_list_handle_t, ze_command_queue_desc_t, ze_event_handle_t, ze_result_t,
    PfnZeCommandListImmediateAppendCommandListsExp, ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
    ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
};
use crate::memory::{ArenaAlloc, DeviceArena, DeviceBuffer, GpuSpan, PinnedHostBuffer};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs, LaunchTarget};
use crate::xe_direct::stream::XeStreamQueue;
use crate::xe_direct::sync::{XeEngine, XeSignal, XeWait};

/// Hardware engine class targeted by an `ImmediateList`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueKind {
    /// Compute command streamer (supports kernels, fills, and copies).
    Compute,
    /// Dedicated Blitter/Copy-Engine (BCS) if present, else compute fallback.
    Copy,
}

/// Cumulative Level Zero transfer, launch, and synchronization counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct L0Counters {
    /// Total host-to-device bytes copied.
    pub h2d_bytes: u64,
    /// Total device-to-host bytes copied.
    pub d2h_bytes: u64,
    /// Total device-to-device bytes copied.
    pub d2d_bytes: u64,
    /// Total GPU kernel launches enqueued/executed.
    pub kernel_launches: u64,
    /// Total `Event::wait_bounded_spin` calls.
    pub event_waits: u64,
    /// Total `Event::wait_bounded_spin` calls satisfied during the spin loop.
    pub spin_wait_hits: u64,
    /// Total `Event::wait_bounded_spin` calls that fell back to `zeEventHostSynchronize`.
    pub event_futex_fallbacks: u64,
    /// Alias of `event_futex_fallbacks` (total OS futex synchronization fallbacks).
    pub spin_wait_fallbacks: u64,
    /// Buffers dropped while GPU work submitted after their allocation was still unsynchronized.
    pub unsynced_buffer_drops: u64,
}

impl L0Counters {
    /// Returns the saturating per-field delta from `start` to `self`.
    #[must_use]
    pub const fn delta_since(&self, start: &Self) -> Self {
        Self {
            h2d_bytes: self.h2d_bytes.saturating_sub(start.h2d_bytes),
            d2h_bytes: self.d2h_bytes.saturating_sub(start.d2h_bytes),
            d2d_bytes: self.d2d_bytes.saturating_sub(start.d2d_bytes),
            kernel_launches: self.kernel_launches.saturating_sub(start.kernel_launches),
            event_waits: self.event_waits.saturating_sub(start.event_waits),
            spin_wait_hits: self.spin_wait_hits.saturating_sub(start.spin_wait_hits),
            event_futex_fallbacks: self
                .event_futex_fallbacks
                .saturating_sub(start.event_futex_fallbacks),
            spin_wait_fallbacks: self
                .spin_wait_fallbacks
                .saturating_sub(start.spin_wait_fallbacks),
            unsynced_buffer_drops: self
                .unsynced_buffer_drops
                .saturating_sub(start.unsynced_buffer_drops),
        }
    }
}

/// Single hardware-timestamped kernel launch record captured by [`ImmediateList`].
#[derive(Debug, Clone)]
pub struct KernelTimestampRecord {
    /// Caller-assigned op class tag active when this kernel was enqueued.
    pub tag: u8,
    /// Native Level Zero kernel symbol name.
    pub kernel_name: String,
    /// Masked GPU start tick.
    pub start_tick: u64,
    /// Masked GPU end tick.
    pub end_tick: u64,
    /// Measured GPU execution duration in nanoseconds.
    pub duration_ns: f64,
}

/// Aggregated hardware GPU timestamps drained from one synchronized decode step.
#[derive(Debug, Clone, Default)]
pub struct StepGpuTimestamps {
    /// Per-launch timestamp records in enqueue order.
    pub records: Vec<KernelTimestampRecord>,
    /// Total GPU wall span `(last_kernel_end - first_kernel_start)` in nanoseconds.
    pub gpu_span_ns: f64,
    /// Sum of individual kernel execution durations in nanoseconds.
    pub kernel_sum_ns: f64,
    /// GPU inter-kernel dispatch / `PIPE_CONTROL` bubble time (`max(0, gpu_span_ns - kernel_sum_ns)`).
    pub gpu_bubbles_ns: f64,
    /// Number of launches dropped because the timestamp pool capacity was exceeded.
    pub dropped_launches: usize,
    /// Device `timer_resolution` used for conversion.
    pub timer_resolution: u64,
    /// Device `kernel_timestamp_valid_bits` used for masking.
    pub valid_bits: u32,
}

/// Result of a device-to-device (D2D) GDDR6 memory copy bandwidth microbenchmark.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct D2dBandwidthReport {
    /// Buffer size copied per iteration in bytes (e.g. `256 MiB`).
    pub copy_bytes: usize,
    /// Number of warmup iterations executed before timing.
    pub warmup_iters: usize,
    /// Number of timed iterations executed.
    pub measure_iters: usize,
    /// Median host wall-clock duration per D2D copy in milliseconds.
    pub median_ms: f64,
    /// Mean host wall-clock duration per D2D copy in milliseconds.
    pub mean_ms: f64,
    /// Total read+write bandwidth (`2 * copy_bytes / median_dt`) in GB/s (`1e9` bytes/s).
    pub total_rw_gb_s: f64,
    /// Unidirectional throughput (`copy_bytes / median_dt`) in GB/s (`1e9` bytes/s).
    pub unidirectional_gb_s: f64,
    /// Median GPU hardware timestamp duration per D2D copy in milliseconds.
    pub gpu_ts_median_ms: f64,
    /// Total read+write bandwidth derived from GPU hardware timestamps in GB/s (`1e9` bytes/s).
    pub gpu_ts_total_rw_gb_s: f64,
    /// Device `timer_resolution` reported by Level Zero 1.2.
    pub timer_resolution: u64,
    /// Device `kernel_timestamp_valid_bits` reported by Level Zero 1.2.
    pub kernel_timestamp_valid_bits: u32,
}

#[derive(Default)]
struct ProfileTag(u8);

impl ProfileTag {
    #[inline]
    fn set(&mut self, tag: u8) {
        self.0 = tag;
    }

    #[inline]
    const fn get(&self) -> u8 {
        self.0
    }
}

struct KernelTimestampRecorder {
    pool: TimestampEventPool,
    entries: Vec<(u8, String)>,
    dropped: usize,
    tag: ProfileTag,
}

impl KernelTimestampRecorder {
    fn new(ctx: &L0Context, capacity: u32) -> L0Result<Self> {
        Ok(Self {
            pool: TimestampEventPool::new(ctx, capacity)?,
            entries: Vec::with_capacity(capacity as usize),
            dropped: 0,
            tag: ProfileTag::default(),
        })
    }

    #[inline]
    fn set_tag(&mut self, tag: u8) {
        self.tag.set(tag);
    }

    fn record_launch(&mut self, kernel_name: &str) -> Option<&Event> {
        let idx = self.entries.len();
        if idx >= self.pool.capacity() {
            self.dropped += 1;
            return None;
        }
        self.entries.push((self.tag.get(), kernel_name.to_owned()));
        self.pool.event(idx)
    }

    fn drain(&mut self) -> L0Result<StepGpuTimestamps> {
        let count = self.entries.len();
        let (res, valid_bits) = (self.pool.timer_resolution(), self.pool.valid_bits());
        let mut records = Vec::with_capacity(count);
        let (mut kernel_sum_ns, mut first_start, mut last_end) = (0.0f64, None, None);

        for (idx, (tag, kernel_name)) in self.entries.drain(..).enumerate() {
            let ev = self.pool.event(idx).ok_or_else(|| {
                L0Error::InvalidArgument(format!("timestamp event index {idx} out of bounds"))
            })?;
            ev.wait()?;
            let (start_tick, end_tick) = ev.query_kernel_timestamp_ticks()?;
            let duration_ns = ticks_to_ns(ticks_delta(start_tick, end_tick, valid_bits), res);
            kernel_sum_ns += duration_ns;
            first_start.get_or_insert(start_tick);
            last_end = Some(end_tick);
            records.push(KernelTimestampRecord {
                tag,
                kernel_name,
                start_tick,
                end_tick,
                duration_ns,
            });
        }
        self.pool.reset_prefix(count)?;
        let gpu_span_ns = match (first_start, last_end) {
            (Some(s), Some(e)) => ticks_to_ns(ticks_delta(s, e, valid_bits), res),
            _ => 0.0,
        };
        Ok(StepGpuTimestamps {
            records,
            gpu_span_ns,
            kernel_sum_ns,
            gpu_bubbles_ns: (gpu_span_ns - kernel_sum_ns).max(0.0),
            dropped_launches: std::mem::take(&mut self.dropped),
            timer_resolution: res,
            valid_bits,
        })
    }

    fn clear_without_query(&mut self) -> L0Result<()> {
        let count = self.entries.len();
        self.entries.clear();
        self.dropped = 0;
        self.pool.reset_prefix(count)
    }
}

/// Backend command submission object behind an [`ImmediateList`] / `CommandQueue`.
pub(crate) enum ListImpl {
    /// Level Zero immediate command list.
    Ze(ze_command_list_handle_t),
    /// Direct `xe.ko` in-order command stream shared weakly with signaled events for lazy flush.
    Xe(Arc<Mutex<XeStreamQueue>>),
}

/// Safe RAII wrapper over an in-order asynchronous immediate command list.
///
/// Immediate command lists bypass deferred queue submission overhead and match the
/// low-latency ULLS path on Linux `xe` (`~2.46 µs` null-kernel latency on Arc A770).
/// Under `XeDirect`, commands batch into WC VRAM batch buffers and submit on `synchronize`,
/// on any signaled event, or when a batch fills.
pub struct ImmediateList {
    ctx: L0Context,
    imp: ListImpl,
    kind: QueueKind,
    ordinal: u32,
    h2d_bytes: u64,
    d2h_bytes: u64,
    d2d_bytes: u64,
    kernel_launches: u64,
    sync: Arc<ListSync>,
    profiler: Option<KernelTimestampRecorder>,
}

// SAFETY: Level Zero command lists require external synchronization for concurrent appends;
// `&mut self` on append methods enforces single-writer access at compile time.
unsafe impl Send for ImmediateList {}

impl fmt::Debug for ImmediateList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImmediateList")
            .field("kind", &self.kind)
            .field("ordinal", &self.ordinal)
            .finish_non_exhaustive()
    }
}

macro_rules! impl_copy_pair {
    (
        $fn_full:ident, $fn_at:ident, $dir:expr,
        $dst_ty:ty, $src_ty:ty, $src:ident => $inline:expr,
        $doc_full:literal, $doc_at:literal
    ) => {
        #[doc = $doc_full]
        pub fn $fn_full(
            &mut self,
            dst: &mut $dst_ty,
            src: &$src_ty,
            len: usize,
            signal: Option<&Event>,
            wait: &[&Event],
        ) -> L0Result<()> {
            self.$fn_at(dst, 0, src, 0, len, signal, wait)
        }

        #[doc = $doc_at]
        #[expect(
            clippy::too_many_arguments,
            reason = "ergonomic low-level DMA copy with dst/src offsets, len, and event sync"
        )]
        pub fn $fn_at(
            &mut self,
            dst: &mut $dst_ty,
            dst_offset: usize,
            $src: &$src_ty,
            src_offset: usize,
            len: usize,
            signal: Option<&Event>,
            wait: &[&Event],
        ) -> L0Result<()> {
            self.copy_region(
                $dir,
                dst.span(),
                dst_offset,
                $src.span(),
                src_offset,
                len,
                $inline,
                signal,
                wait,
            )
        }
    };
}

impl ImmediateList {
    /// Create a new in-order asynchronous immediate command list for `kind`.
    pub fn new(ctx: &L0Context, kind: QueueKind) -> L0Result<Self> {
        let ordinals = ctx.queue_ordinals();
        let ordinal = match kind {
            QueueKind::Compute => ordinals.compute,
            QueueKind::Copy => ordinals.copy,
        };
        Self::with_ordinal(ctx, kind, ordinal, 0)
    }

    /// Create an immediate command list targeting an explicit queue group `ordinal` and `index`.
    ///
    /// Under `XeDirect`, `ordinal`/`index` are recorded for replay checks only; the list owns
    /// dedicated CCS (and, for copies, BCS) exec queues.
    pub(crate) fn with_ordinal(
        ctx: &L0Context,
        kind: QueueKind,
        ordinal: u32,
        index: u32,
    ) -> L0Result<Self> {
        let imp = match ctx.xe() {
            Some(xe) => {
                let home = match kind {
                    QueueKind::Copy if ctx.queue_ordinals().has_dedicated_bcs => XeEngine::Bcs,
                    QueueKind::Copy | QueueKind::Compute => XeEngine::Ccs,
                };
                ListImpl::Xe(Arc::new(Mutex::new(XeStreamQueue::new(xe, home)?)))
            }
            None => ListImpl::Ze(ze_create_immediate_list(ctx, ordinal, index)?),
        };
        Ok(Self {
            ctx: ctx.clone(),
            imp,
            kind,
            ordinal,
            h2d_bytes: 0,
            d2h_bytes: 0,
            d2d_bytes: 0,
            kernel_launches: 0,
            sync: ctx.inner.sync.register_list(),
            profiler: None,
        })
    }

    /// Returns `true` if this immediate command list has unsynchronized commands in flight.
    #[inline]
    pub fn has_in_flight_work(&self) -> bool {
        self.sync.has_in_flight_since(0)
    }

    /// Enable per-kernel hardware timestamp profiling with a preallocated pool of `capacity` events.
    pub fn enable_kernel_profiling(&mut self, capacity: u32) -> L0Result<()> {
        self.profiler = Some(KernelTimestampRecorder::new(&self.ctx, capacity)?);
        Ok(())
    }

    /// Disable per-kernel hardware timestamp profiling and release its event pool.
    pub fn disable_kernel_profiling(&mut self) {
        self.profiler = None;
    }

    /// Set the caller-defined op class tag attached to subsequent kernel launches.
    ///
    /// Zero-overhead when profiling is disabled (single `Option` branch).
    #[inline]
    pub fn set_profile_tag(&mut self, tag: u8) {
        if let Some(prof) = self.profiler.as_mut() {
            prof.set_tag(tag);
        }
    }

    /// Drain and reset all hardware kernel timestamps collected since the last drain.
    ///
    /// Caller must ensure `self.synchronize()` has completed before calling this method.
    pub fn drain_kernel_timestamps(&mut self) -> L0Result<Option<StepGpuTimestamps>> {
        self.profiler
            .as_mut()
            .map(KernelTimestampRecorder::drain)
            .transpose()
    }

    /// Discard any recorded events since the last drain and reset them for the next step.
    pub fn clear_kernel_timestamps(&mut self) -> L0Result<()> {
        if let Some(prof) = self.profiler.as_mut() {
            prof.clear_without_query()?;
        }
        Ok(())
    }

    /// Engine class (`Compute` or `Copy`) of this immediate command list.
    #[inline]
    pub fn kind(&self) -> QueueKind {
        self.kind
    }

    /// Append a closed regular command list onto this immediate command list via
    /// `zeCommandListImmediateAppendCommandListsExp`, validating context and ordinal parity.
    ///
    /// # Safety
    /// Caller must ensure `raw_list` is a live closed regular command list created in `expected_ctx`
    /// on `list_ordinal`, and `append_fn` is a valid `zeCommandListImmediateAppendCommandListsExp` pointer.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal command-list graph replay handoff encapsulating ImmediateList state"
    )]
    pub(crate) unsafe fn append_closed_command_list_exp(
        &mut self,
        expected_ctx: &L0Context,
        list_ordinal: u32,
        mut raw_list: ze_command_list_handle_t,
        launch_count: u64,
        append_fn: PfnZeCommandListImmediateAppendCommandListsExp,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.check_replay_target(expected_ctx, list_ordinal)?;
        let ListImpl::Ze(handle) = self.imp else {
            return Err(L0Error::InvalidArgument(
                "Level Zero graph replay on a non-Level Zero ImmediateList".into(),
            ));
        };
        with_sync_events(
            "zeCommandListImmediateAppendCommandListsExp",
            signal,
            wait,
            |sig, n_wait, p_wait| {
                // SAFETY: Caller upheld `raw_list` and `append_fn` validity; context and ordinal
                // were verified above and `handle` + event handles are live.
                unsafe { append_fn(handle, 1, &raw mut raw_list, sig, n_wait, p_wait) }
            },
        )?;
        record_list_submit(&self.ctx, &self.sync, signal);
        self.kernel_launches = self.kernel_launches.saturating_add(launch_count);
        Ok(())
    }

    /// Replay a closed `XeDirect` graph onto this list's command stream.
    pub(crate) fn replay_xe_graph(
        &mut self,
        expected_ctx: &L0Context,
        list_ordinal: u32,
        launch_count: u64,
        signal: Option<&Event>,
        wait: &[&Event],
        replay: impl FnOnce(&mut XeStreamQueue, Option<&XeSignal>, &[XeWait]) -> L0Result<()>,
    ) -> L0Result<()> {
        self.check_replay_target(expected_ctx, list_ordinal)?;
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            signal,
            wait,
            signal.is_some(),
            |_, _| Err(xe_only("graph replay")),
            replay,
        )?;
        self.kernel_launches = self.kernel_launches.saturating_add(launch_count);
        Ok(())
    }

    fn check_replay_target(&self, expected_ctx: &L0Context, list_ordinal: u32) -> L0Result<()> {
        if !Arc::ptr_eq(&self.ctx.inner, &expected_ctx.inner) {
            return Err(L0Error::InvalidArgument(
                "CommandListGraph belongs to a different L0Context than the replay ImmediateList"
                    .into(),
            ));
        }
        if self.ordinal != list_ordinal {
            return Err(L0Error::InvalidArgument(format!(
                "CommandListGraph ordinal {list_ordinal} does not match ImmediateList ordinal {}",
                self.ordinal
            )));
        }
        Ok(())
    }

    impl_copy_pair!(
        copy_h2d,
        copy_h2d_at,
        CopyDir::H2d,
        DeviceBuffer,
        PinnedHostBuffer,
        src => Some(src.as_bytes()),
        "Enqueue an asynchronous host-to-device copy (`src[0..len]` -> `dst[0..len]`).",
        "Enqueue an asynchronous host-to-device copy (`src[src_offset..]` -> `dst[dst_offset..]`)."
    );

    impl_copy_pair!(
        copy_d2h,
        copy_d2h_at,
        CopyDir::D2h,
        PinnedHostBuffer,
        DeviceBuffer,
        src => None,
        "Enqueue an asynchronous device-to-host copy (`src[0..len]` -> `dst[0..len]`).",
        "Enqueue an asynchronous device-to-host copy (`src[src_offset..]` -> `dst[dst_offset..]`)."
    );

    impl_copy_pair!(
        copy_d2d,
        copy_d2d_at,
        CopyDir::D2d,
        DeviceBuffer,
        DeviceBuffer,
        src => None,
        "Enqueue an asynchronous device-to-device copy (`src[0..len]` -> `dst[0..len]`).",
        "Enqueue an asynchronous device-to-device copy (`src[src_offset..]` -> `dst[dst_offset..]`)."
    );

    /// Enqueue an asynchronous device-to-device copy between two [`ArenaAlloc`] slices.
    #[expect(
        clippy::too_many_arguments,
        reason = "ergonomic low-level arena D2D copy with dst/src offsets, len, and event sync"
    )]
    pub fn copy_d2d_arena(
        &mut self,
        arena: &mut DeviceArena,
        dst: ArenaAlloc,
        dst_offset: usize,
        src: ArenaAlloc,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (dst_addr, src_addr) =
            resolve_arena_d2d_addrs(arena, dst, dst_offset, src, src_offset, len)?;
        let dst_place = arena.slab(dst.slab_idx)?.span().placement;
        let src_place = arena.slab(src.slab_idx)?.span().placement;
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            signal,
            wait,
            signal.is_some(),
            |ctx, handle| {
                // SAFETY: `resolve_arena_d2d_addrs` verified live `DeviceBuffer` slabs, bounds, and
                // non-overlapping `[dst, dst+len)` vs `[src, src+len)` ranges.
                unsafe {
                    append_copy_raw(
                        ctx,
                        handle,
                        "zeCommandListAppendMemoryCopy(D2D_arena)",
                        dst_addr as *mut c_void,
                        src_addr as *const c_void,
                        len,
                        signal,
                        wait,
                    )
                }
            },
            |stream, sig, waits| {
                stream.copy(
                    (dst_addr, dst_place),
                    (src_addr, src_place),
                    len,
                    sig,
                    waits,
                )
            },
        )?;
        self.d2d_bytes = self.d2d_bytes.saturating_add(len as u64);
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "internal typed copy dispatch")]
    fn copy_region(
        &mut self,
        dir: CopyDir,
        dst: GpuSpan,
        dst_offset: usize,
        src: GpuSpan,
        src_offset: usize,
        len: usize,
        src_host_bytes: Option<&[u8]>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_copy_range(src_offset, dst_offset, len, src.len, dst.len)?;
        let (dst_addr, src_addr) = (dst.addr + dst_offset as u64, src.addr + src_offset as u64);
        let inline_slice = src_host_bytes.map(|b| &b[src_offset..src_offset + len]);
        let (api_name, counter) = match dir {
            CopyDir::H2d => ("zeCommandListAppendMemoryCopy(H2D)", &mut self.h2d_bytes),
            CopyDir::D2h => ("zeCommandListAppendMemoryCopy(D2H)", &mut self.d2h_bytes),
            CopyDir::D2d => ("zeCommandListAppendMemoryCopy(D2D)", &mut self.d2d_bytes),
        };
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            signal,
            wait,
            signal.is_some(),
            |ctx, handle| {
                // SAFETY: `validate_copy_range` verified bounds; distinct `&mut`/`&` borrows prevent aliasing.
                unsafe {
                    append_copy_raw(
                        ctx,
                        handle,
                        api_name,
                        dst_addr as *mut c_void,
                        src_addr as *const c_void,
                        len,
                        signal,
                        wait,
                    )
                }
            },
            |stream, sig, waits| match inline_slice {
                Some(bytes) => stream.copy_h2d(
                    (dst_addr, dst.placement),
                    (src_addr, src.placement),
                    bytes,
                    sig,
                    waits,
                ),
                None => stream.copy(
                    (dst_addr, dst.placement),
                    (src_addr, src.placement),
                    len,
                    sig,
                    waits,
                ),
            },
        )?;
        *counter = counter.saturating_add(len as u64);
        Ok(())
    }

    /// Flushes any buffered `Direct-xe` ring commands to the GPU doorbell without blocking.
    ///
    /// No-op on Level Zero immediate lists, which submit each appended command eagerly.
    pub fn flush(&mut self) -> L0Result<()> {
        if let ListImpl::Xe(stream) = &self.imp {
            stream
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .flush()?;
        }
        Ok(())
    }

    /// Asynchronously zero-fill an entire `DeviceBuffer` on the GPU, avoiding
    /// single-threaded CPU page zeroing (`UMLoad` 41%–96% allocation tax).
    pub fn fill_zero(
        &mut self,
        dst: &mut DeviceBuffer,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.fill_zero_at(dst, 0, dst.len(), signal, wait)
    }

    /// Asynchronously zero-fill `dst[dst_offset..dst_offset + len]` on the GPU.
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; `dst` and referenced [`Event`]s must remain alive until completion.
    pub fn fill_zero_at(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_fill_range(dst_offset, len, dst.len())?;
        let dst_addr = dst.device_addr() + dst_offset as u64;
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            signal,
            wait,
            signal.is_some(),
            |ctx, handle| {
                // SAFETY: `validate_fill_range` verified `[dst_offset..dst_offset + len)` inside live `dst`.
                unsafe {
                    append_fill_zero_raw(ctx, handle, dst_addr as *mut c_void, len, signal, wait)
                }
            },
            |stream, sig, waits| stream.fill_zero(dst_addr, len, sig, waits),
        )
    }

    /// Enqueue an execution/memory barrier on this immediate command list.
    pub fn barrier(&mut self, signal: Option<&Event>, wait: &[&Event]) -> L0Result<()> {
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            signal,
            wait,
            signal.is_some(),
            |ctx, handle| append_barrier_raw(ctx, handle, signal, wait),
            XeStreamQueue::barrier,
        )
    }

    /// Flush CCS L3/LLC caches to GDDR6 VRAM and emit a GPU-to-GPU VRAM semaphore signal so
    /// a hardware BCS `QueueKind::Copy` list can wait on `signal` without host stalls or
    /// parking the persistent CCS ring.
    ///
    /// Under `LevelZero`, appends an in-order device barrier signaling `signal`.
    pub fn signal_for_copy(&mut self, signal: &Event) -> L0Result<()> {
        if self.kind != QueueKind::Compute {
            return Err(L0Error::InvalidArgument(
                "signal_for_copy requires a Compute (CCS) ImmediateList".into(),
            ));
        }
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            Some(signal),
            &[],
            true,
            |ctx, handle| append_barrier_raw(ctx, handle, Some(signal), &[]),
            |stream, sig, _| {
                let s = sig.ok_or_else(|| xe_only("signal_for_copy event"))?;
                stream.signal_vram_for_bcs(s)
            },
        )?;
        signal.mark_xe_vram_flushed();
        Ok(())
    }

    /// Configure group size + arguments and enqueue a kernel launch on this Compute list.
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; all buffers addressed by `args`, `kernel`, and referenced
    /// [`Event`]s must remain valid until [`Self::synchronize`] or a signal [`Event::wait`].
    pub fn launch(
        &mut self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_launch(self.kind, group_count, args)?;
        let eff_signal = signal.or_else(|| {
            self.profiler
                .as_mut()
                .and_then(|prof| prof.record_launch(kernel.name()))
        });
        // Flush immediately only for non-timestamp caller signals (e.g. async BCS H2D overlap);
        // timestamp events stay batched and flush lazily on `synchronize()` or `Event::wait()`.
        let eager_flush =
            signal.is_some_and(|ev| ev.xe_signal().is_some_and(|s| s.timestamp_va.is_none()));
        submit_op(
            &self.ctx,
            &mut self.imp,
            &self.sync,
            eff_signal,
            wait,
            eager_flush,
            |ctx, handle| {
                append_launch_raw(
                    ctx,
                    handle,
                    kernel,
                    group_size,
                    group_count,
                    args,
                    eff_signal,
                    wait,
                )
            },
            |stream, sig, waits| {
                let LaunchTarget::Xe(loaded) = kernel.prepare_launch(group_size, args)? else {
                    return Err(xe_only("Level Zero kernel launch"));
                };
                stream.launch(
                    loaded,
                    [group_size.x, group_size.y, group_size.z],
                    [group_count.x, group_count.y, group_count.z],
                    &args.to_xe_args()?,
                    sig,
                    waits,
                )
            },
        )?;
        self.kernel_launches = self.kernel_launches.saturating_add(1);
        Ok(())
    }

    /// Block the host until every command appended to this immediate list has completed.
    pub fn synchronize(&self) -> L0Result<()> {
        match &self.imp {
            ListImpl::Ze(handle) => {
                let ze = self.ctx.ze()?;
                // SAFETY: `handle` is a live immediate command list owned by `self`.
                let rc = unsafe { (ze.lib.ze_command_list_host_synchronize)(*handle, u64::MAX) };
                ze_check("zeCommandListHostSynchronize", rc)?;
            }
            ListImpl::Xe(stream) => stream
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .synchronize()?,
        }
        self.sync.mark_all_completed();
        Ok(())
    }
}

/// Error for a backend-mismatched operation (e.g. a Level Zero handle on an `XeDirect` list).
pub(crate) fn xe_only(what: &str) -> L0Error {
    L0Error::InvalidArgument(format!("{what} is not available on this GPU backend"))
}

/// Translate events into direct `xe.ko` signal/wait targets, flushing any other stream that
/// produced a wait event so cross-queue waits never deadlock on an unsubmitted batch.
pub(crate) fn xe_sync(
    signal: Option<&Event>,
    wait: &[&Event],
    current_stream: Option<&Arc<Mutex<XeStreamQueue>>>,
) -> L0Result<(Option<XeSignal>, Vec<XeWait>)> {
    let foreign = || xe_only("Level Zero event");
    let sig = signal
        .map(|e| e.xe_signal().ok_or_else(foreign))
        .transpose()?;
    let mut waits = Vec::with_capacity(wait.len());
    for ev in wait {
        ev.flush_xe_producer(current_stream)?;
        waits.push(ev.xe_wait().ok_or_else(foreign)?);
    }
    Ok((sig, waits))
}

/// Append one command through the active backend and record the submission.
#[expect(
    clippy::too_many_arguments,
    reason = "backend-neutral append with event sync"
)]
pub(crate) fn submit_op(
    ctx: &L0Context,
    imp: &mut ListImpl,
    sync: &Arc<ListSync>,
    signal: Option<&Event>,
    wait: &[&Event],
    flush: bool,
    ze: impl FnOnce(&L0Context, ze_command_list_handle_t) -> L0Result<()>,
    xe: impl FnOnce(&mut XeStreamQueue, Option<&XeSignal>, &[XeWait]) -> L0Result<()>,
) -> L0Result<()> {
    match imp {
        ListImpl::Ze(handle) => ze(ctx, *handle)?,
        ListImpl::Xe(stream_arc) => {
            let (sig, waits) = xe_sync(signal, wait, Some(stream_arc))?;
            let eager_flush = flush && sig.as_ref().is_none_or(|s| s.timestamp_va.is_none());
            {
                let mut stream = stream_arc.lock().unwrap_or_else(PoisonError::into_inner);
                xe(&mut stream, sig.as_ref(), &waits)?;
                if eager_flush {
                    stream.flush()?;
                }
            }
            if !eager_flush {
                if let Some(ev) = signal {
                    ev.bind_xe_producer(stream_arc);
                }
            }
        }
    }
    record_list_submit(ctx, sync, signal);
    Ok(())
}

pub(crate) fn ze_create_immediate_list(
    ctx: &L0Context,
    ordinal: u32,
    index: u32,
) -> L0Result<ze_command_list_handle_t> {
    let ze = ctx.ze()?;
    let desc = ze_command_queue_desc_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        p_next: ptr::null(),
        ordinal,
        index,
        flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
    };
    let mut handle: ze_command_list_handle_t = ptr::null_mut();
    // SAFETY: `ze.context` and `ze.device` are live handles; `desc` and `handle` pointers are valid.
    let rc = unsafe {
        (ze.lib.ze_command_list_create_immediate)(
            ze.context,
            ze.device,
            &raw const desc,
            &raw mut handle,
        )
    };
    ze_check("zeCommandListCreateImmediate", rc)?;
    Ok(handle)
}

pub(crate) fn record_list_submit(ctx: &L0Context, sync: &Arc<ListSync>, signal: Option<&Event>) {
    let seq = sync.record_submit(ctx.inner.sync.next_submit_epoch());
    if let Some(ev) = signal {
        ev.bind_list_sync(sync, seq);
    }
}

impl Drop for ImmediateList {
    fn drop(&mut self) {
        let inner = &self.ctx.inner;
        for (val, dst) in [
            (self.h2d_bytes, &inner.flushed_h2d_bytes),
            (self.d2h_bytes, &inner.flushed_d2h_bytes),
            (self.d2d_bytes, &inner.flushed_d2d_bytes),
            (self.kernel_launches, &inner.flushed_kernel_launches),
        ] {
            if val > 0 {
                dst.fetch_add(val, Ordering::Relaxed);
            }
        }
        if let (ListImpl::Ze(handle), Ok(ze)) = (&self.imp, self.ctx.ze()) {
            // SAFETY: `handle` is live and exclusively owned by `self`; drain before destroying.
            unsafe {
                let _ = (ze.lib.ze_command_list_host_synchronize)(*handle, u64::MAX);
                let _ = (ze.lib.ze_command_list_destroy)(*handle);
            }
        }
        // The `XeDirect` stream drains itself when dropped.
        self.sync.mark_all_completed();
    }
}

/// High-level Level Zero execution runtime owning lazy Compute and BCS Copy immediate lists.
///
/// Calling [`L0Runtime::enter_idle`] drains and releases both immediate command lists so
/// the Linux `xe` kernel driver can drop the GPU out of the high-power `gt-c0` state
/// between HTTP requests (avoiding the `llama.cpp #24946` idle power lock).
pub struct L0Runtime {
    ctx: L0Context,
    compute: Option<ImmediateList>,
    copy: Option<ImmediateList>,
}

impl fmt::Debug for L0Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L0Runtime")
            .field("ctx", &self.ctx)
            .field("compute_active", &self.compute.is_some())
            .field("copy_active", &self.copy.is_some())
            .finish_non_exhaustive()
    }
}

impl L0Runtime {
    /// Create a runtime around `ctx` with lazily initialized Compute and BCS Copy lists.
    pub fn new(ctx: L0Context) -> Self {
        Self {
            ctx,
            compute: None,
            copy: None,
        }
    }

    /// Borrow the underlying [`L0Context`].
    #[inline]
    pub fn context(&self) -> &L0Context {
        &self.ctx
    }

    /// Returns `true` if the active driver supports `ZE_experimental_mutable_command_list`.
    pub fn supports_mutable_command_list_exp(&self) -> L0Result<bool> {
        Ok(self
            .ctx
            .graph_capabilities()?
            .supports_mutable_command_list_exp())
    }

    /// Allocate a 64-byte aligned GPU device USM buffer in this runtime's context.
    pub fn alloc_device_aligned(&self, len: usize) -> L0Result<DeviceBuffer> {
        DeviceBuffer::alloc_aligned(&self.ctx, len)
    }

    /// Allocate a 64-byte aligned pinned host USM buffer in this runtime's context.
    pub fn alloc_pinned_aligned(&self, len: usize) -> L0Result<PinnedHostBuffer> {
        PinnedHostBuffer::alloc_aligned(&self.ctx, len)
    }

    /// Create an [`EventPool`] with `count` events in this runtime's context.
    pub fn create_event_pool(&self, count: u32) -> L0Result<EventPool> {
        EventPool::new(&self.ctx, count)
    }

    /// Return a mutable reference to the Compute immediate list, creating it lazily if idle.
    pub fn compute(&mut self) -> L0Result<&mut ImmediateList> {
        if self.compute.is_none() {
            self.compute = Some(ImmediateList::new(&self.ctx, QueueKind::Compute)?);
        }
        Ok(self.compute.as_mut().expect("compute list initialized"))
    }

    /// Return a mutable reference to the dedicated BCS Copy immediate list, creating it lazily.
    pub fn copy(&mut self) -> L0Result<&mut ImmediateList> {
        if self.copy.is_none() {
            self.copy = Some(ImmediateList::new(&self.ctx, QueueKind::Copy)?);
        }
        Ok(self.copy.as_mut().expect("copy list initialized"))
    }

    /// Drain all in-flight GPU work and destroy idle immediate command lists so the
    /// Linux `xe` driver can exit `gt-c0` high-power residency.
    pub fn enter_idle(&mut self) -> L0Result<()> {
        for slot in [&mut self.compute, &mut self.copy] {
            if let Some(list) = slot.take() {
                list.synchronize()?;
                drop(list);
            }
        }
        Ok(())
    }

    /// Synchronizes both active `compute` and `copy` immediate command lists if
    /// initialized, without destroying them.
    pub fn synchronize_active(&mut self) -> L0Result<()> {
        for list in [&self.compute, &self.copy].into_iter().flatten() {
            list.synchronize()?;
        }
        Ok(())
    }

    /// Returns `true` when both Compute and BCS Copy command lists are released (idle).
    #[inline]
    pub fn is_idle(&self) -> bool {
        self.compute.is_none() && self.copy.is_none()
    }

    /// Returns cumulative Level Zero DMA byte, kernel launch, and event sync counters.
    #[must_use]
    pub fn counters(&self) -> L0Counters {
        let inner = &self.ctx.inner;
        let sum = |f: fn(&ImmediateList) -> u64, flushed: &std::sync::atomic::AtomicU64| {
            flushed
                .load(Ordering::Relaxed)
                .saturating_add(self.compute.as_ref().map_or(0, f))
                .saturating_add(self.copy.as_ref().map_or(0, f))
        };
        let fallbacks = inner.event_futex_fallbacks.load(Ordering::Relaxed);
        L0Counters {
            h2d_bytes: sum(|l| l.h2d_bytes, &inner.flushed_h2d_bytes),
            d2h_bytes: sum(|l| l.d2h_bytes, &inner.flushed_d2h_bytes),
            d2d_bytes: sum(|l| l.d2d_bytes, &inner.flushed_d2d_bytes),
            kernel_launches: sum(|l| l.kernel_launches, &inner.flushed_kernel_launches),
            event_waits: inner.event_waits.load(Ordering::Relaxed),
            spin_wait_hits: inner.spin_wait_hits.load(Ordering::Relaxed),
            event_futex_fallbacks: fallbacks,
            spin_wait_fallbacks: fallbacks,
            unsynced_buffer_drops: self.ctx.unsynced_buffer_drops(),
        }
    }
}

/// Measure sustained device-to-device (D2D) GDDR6 copy bandwidth on the Compute queue.
///
/// Allocates two `copy_bytes` device buffers (e.g. `256 MiB`), commits both in VRAM via
/// `fill_zero`, executes `3` warmup copies, then times `measure_iters` copies using both
/// host wall clock (`Instant::now()`) and hardware GPU kernel timestamps
/// (`zeEventQueryKernelTimestamp`) to cross-check `timer_resolution` calibration.
pub fn measure_d2d_copy_bandwidth_gb_s(
    ctx: &L0Context,
    copy_bytes: usize,
    measure_iters: usize,
) -> L0Result<D2dBandwidthReport> {
    if copy_bytes == 0 || measure_iters == 0 {
        return Err(L0Error::InvalidArgument(
            "copy_bytes and measure_iters must be > 0".into(),
        ));
    }
    let warmup_iters = 3usize;
    let mut src = DeviceBuffer::alloc_aligned(ctx, copy_bytes)?;
    let mut dst = DeviceBuffer::alloc_aligned(ctx, copy_bytes)?;
    let mut list = ImmediateList::new(ctx, QueueKind::Compute)?;
    let ts_pool = TimestampEventPool::new(ctx, 1)?;
    let ts_ev = ts_pool
        .event(0)
        .ok_or_else(|| L0Error::InvalidArgument("timestamp pool missing slot 0".into()))?;

    list.fill_zero(&mut src, None, &[])?;
    list.fill_zero(&mut dst, None, &[])?;
    list.synchronize()?;
    for _ in 0..warmup_iters {
        list.copy_d2d(&mut dst, &src, copy_bytes, None, &[])?;
    }
    list.synchronize()?;

    let mut host_ms_samples = Vec::with_capacity(measure_iters);
    let mut gpu_ms_samples = Vec::with_capacity(measure_iters);
    let info = ctx.device_info();
    for _ in 0..measure_iters {
        ts_ev.reset()?;
        let t0 = Instant::now();
        list.copy_d2d(&mut dst, &src, copy_bytes, Some(ts_ev), &[])?;
        list.synchronize()?;
        host_ms_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        ts_ev.wait()?;
        let (s_tick, e_tick) = ts_ev.query_kernel_timestamp_ticks()?;
        let gpu_ns = ticks_to_ns(
            ticks_delta(s_tick, e_tick, info.kernel_timestamp_valid_bits),
            info.timer_resolution,
        );
        gpu_ms_samples.push(gpu_ns / 1_000_000.0);
    }

    host_ms_samples.sort_unstable_by(f64::total_cmp);
    gpu_ms_samples.sort_unstable_by(f64::total_cmp);
    let median_ms = host_ms_samples[measure_iters / 2];
    let mean_ms = host_ms_samples.iter().sum::<f64>() / (measure_iters as f64);
    let gpu_ts_median_ms = gpu_ms_samples[measure_iters / 2];
    let bytes_f = copy_bytes as f64;
    let unidirectional_gb_s = if median_ms > 0.0 {
        bytes_f / (median_ms * 1_000_000.0)
    } else {
        0.0
    };
    let gpu_ts_total_rw_gb_s = if gpu_ts_median_ms > 0.0 {
        (2.0 * bytes_f) / (gpu_ts_median_ms * 1_000_000.0)
    } else {
        0.0
    };

    Ok(D2dBandwidthReport {
        copy_bytes,
        warmup_iters,
        measure_iters,
        median_ms,
        mean_ms,
        total_rw_gb_s: unidirectional_gb_s * 2.0,
        unidirectional_gb_s,
        gpu_ts_median_ms,
        gpu_ts_total_rw_gb_s,
        timer_resolution: info.timer_resolution,
        kernel_timestamp_valid_bits: info.kernel_timestamp_valid_bits,
    })
}

#[derive(Clone, Copy)]
enum CopyDir {
    H2d,
    D2h,
    D2d,
}

#[inline]
fn with_sync_events<F>(
    api_name: &'static str,
    signal: Option<&Event>,
    wait: &[&Event],
    f: F,
) -> L0Result<()>
where
    F: FnOnce(ze_event_handle_t, u32, *mut ze_event_handle_t) -> ze_result_t,
{
    if signal.is_some_and(Event::is_synthetic) || wait.iter().any(|e| e.is_synthetic()) {
        return Err(L0Error::InvalidArgument(format!(
            "{api_name}: synthetic Event cannot be submitted to a live GPU command list"
        )));
    }
    let mut wait_raw: Vec<ze_event_handle_t> = wait.iter().map(|e| e.raw()).collect();
    let (n_wait, p_wait) = if wait_raw.is_empty() {
        (0, ptr::null_mut())
    } else {
        (wait_raw.len() as u32, wait_raw.as_mut_ptr())
    };
    let rc = f(signal.map_or(ptr::null_mut(), Event::raw), n_wait, p_wait);
    ze_check(api_name, rc)
}

/// # Safety
/// Caller must ensure `dst_ptr` and `src_ptr` point to valid, non-overlapping live memory
/// ranges of at least `len` bytes and that `handle` is live.
#[expect(clippy::too_many_arguments, reason = "raw Level Zero copy wrapper")]
pub(crate) unsafe fn append_copy_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    api_name: &'static str,
    dst_ptr: *mut c_void,
    src_ptr: *const c_void,
    len: usize,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let lib = &ctx.ze()?.lib;
    with_sync_events(api_name, signal, wait, |sig, n_wait, p_wait| {
        // SAFETY: Caller upheld pointer validity, non-overlap, `len` bounds, and live handles.
        unsafe {
            (lib.ze_command_list_append_memory_copy)(
                handle, dst_ptr, src_ptr, len, sig, n_wait, p_wait,
            )
        }
    })
}

/// # Safety
/// Caller must ensure `dst_ptr` points to a valid live device buffer range of at least `len`
/// bytes and that `handle` is live.
pub(crate) unsafe fn append_fill_zero_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    dst_ptr: *mut c_void,
    len: usize,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let lib = &ctx.ze()?.lib;
    let zero: u8 = 0;
    with_sync_events(
        "zeCommandListAppendMemoryFill(zero)",
        signal,
        wait,
        |sig, n_wait, p_wait| {
            // SAFETY: Caller upheld `dst_ptr` range validity for `len` bytes and live handles.
            unsafe {
                (lib.ze_command_list_append_memory_fill)(
                    handle,
                    dst_ptr,
                    (&raw const zero).cast(),
                    1,
                    len,
                    sig,
                    n_wait,
                    p_wait,
                )
            }
        },
    )
}

pub(crate) fn append_barrier_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let lib = &ctx.ze()?.lib;
    with_sync_events(
        "zeCommandListAppendBarrier",
        signal,
        wait,
        |sig, n_wait, p_wait| {
            // SAFETY: `handle` and all signal/wait event handles are live.
            unsafe { (lib.ze_command_list_append_barrier)(handle, sig, n_wait, p_wait) }
        },
    )
}

/// Backend-neutral launch checks shared by immediate lists and graphs.
pub(crate) fn validate_launch(
    kind: QueueKind,
    group_count: GroupCount,
    args: &LaunchArgs,
) -> L0Result<()> {
    if args.has_synthetic() {
        return Err(L0Error::InvalidArgument(
            "cannot launch synthetic device buffer on a live GPU command list".into(),
        ));
    }
    if kind != QueueKind::Compute {
        return Err(L0Error::InvalidArgument(
            "cannot launch compute kernel on a Copy-only BCS command list".into(),
        ));
    }
    if group_count.x == 0 || group_count.y == 0 || group_count.z == 0 {
        return Err(L0Error::InvalidArgument(format!(
            "group count dimensions must be > 0, got {group_count:?}"
        )));
    }
    Ok(())
}

/// Append a validated launch (see [`validate_launch`]) to a Level Zero command list.
#[expect(clippy::too_many_arguments, reason = "raw Level Zero launch wrapper")]
pub(crate) fn append_launch_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    kernel: &Kernel,
    group_size: GroupSize,
    group_count: GroupCount,
    args: &LaunchArgs,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let LaunchTarget::Ze(kernel_handle) = kernel.prepare_launch(group_size, args)? else {
        return Err(xe_only("xe_direct kernel launch"));
    };
    let lib = &ctx.ze()?.lib;
    let raw_count = group_count.to_raw();
    with_sync_events(
        "zeCommandListAppendLaunchKernel",
        signal,
        wait,
        |sig, n_wait, p_wait| {
            // SAFETY: `kernel` was configured and validated against `.ze_info`; `handle`, `raw_count`, and event handles are valid.
            unsafe {
                (lib.ze_command_list_append_launch_kernel)(
                    handle,
                    kernel_handle,
                    &raw const raw_count,
                    sig,
                    n_wait,
                    p_wait,
                )
            }
        },
    )
}

fn validate_non_overlapping_same_slab(
    dst_start: usize,
    src_start: usize,
    len: usize,
) -> L0Result<()> {
    let dst_end = dst_start
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D dst range overflow".into()))?;
    let src_end = src_start
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D src range overflow".into()))?;
    if dst_start < src_end && src_start < dst_end {
        return Err(L0Error::InvalidArgument(format!(
            "arena D2D copy ranges overlap on the same slab: dst [{dst_start}..{dst_end}) vs src [{src_start}..{src_end})"
        )));
    }
    Ok(())
}

pub(crate) fn resolve_arena_d2d_addrs(
    arena: &DeviceArena,
    dst: ArenaAlloc,
    dst_offset: usize,
    src: ArenaAlloc,
    src_offset: usize,
    len: usize,
) -> L0Result<(u64, u64)> {
    validate_copy_range(src_offset, dst_offset, len, src.size, dst.size)?;
    // Use `arena.slab(...)` rather than `device_addr(...)` so synthetic offline arenas cannot
    // reach live `zeCommandListAppendMemoryCopy`.
    let dst_slab = arena.slab(dst.slab_idx)?;
    let src_slab = arena.slab(src.slab_idx)?;
    let dst_start = dst
        .offset
        .checked_add(dst_offset)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D dst offset overflow".into()))?;
    let src_start = src
        .offset
        .checked_add(src_offset)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D src offset overflow".into()))?;
    validate_copy_range(src_start, dst_start, len, src_slab.len(), dst_slab.len())?;
    if dst.slab_idx == src.slab_idx {
        validate_non_overlapping_same_slab(dst_start, src_start, len)?;
    }
    let dst_addr = dst_slab
        .device_addr()
        .checked_add(dst_start as u64)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D dst address overflow".into()))?;
    let src_addr = src_slab
        .device_addr()
        .checked_add(src_start as u64)
        .ok_or_else(|| L0Error::InvalidArgument("arena D2D src address overflow".into()))?;
    Ok((dst_addr, src_addr))
}

fn validate_range(label: &str, offset: usize, len: usize, bound: usize) -> L0Result<()> {
    if len == 0 {
        return Err(L0Error::InvalidArgument(format!(
            "{label} length must be > 0"
        )));
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument(format!("{label} range overflow")))?;
    if end > bound {
        return Err(L0Error::InvalidArgument(format!(
            "{label} range [{offset}..{end}) exceeds bounds ({bound})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_copy_range(
    src_offset: usize,
    dst_offset: usize,
    len: usize,
    src_len: usize,
    dst_len: usize,
) -> L0Result<()> {
    validate_range("source copy", src_offset, len, src_len)?;
    validate_range("destination copy", dst_offset, len, dst_len)
}

pub(crate) fn validate_fill_range(dst_offset: usize, len: usize, dst_len: usize) -> L0Result<()> {
    validate_range("fill", dst_offset, len, dst_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_offset_copy_and_fill_bounds() {
        assert!(validate_copy_range(0, 0, 0, 64, 64).is_err());
        assert!(validate_copy_range(32, 0, 33, 64, 64).is_err());
        assert!(validate_copy_range(0, 32, 33, 64, 64).is_err());
        assert!(validate_copy_range(usize::MAX, 0, 1, 64, 64).is_err());
        assert!(validate_copy_range(16, 32, 32, 64, 64).is_ok());

        assert!(validate_fill_range(0, 0, 64).is_err());
        assert!(validate_fill_range(32, 33, 64).is_err());
        assert!(validate_fill_range(32, 32, 64).is_ok());
    }

    #[test]
    fn arena_d2d_rejects_synthetic_arena_and_overlapping_same_slab() {
        let mut arena = DeviceArena::new();
        let a = arena.reserve(256).unwrap();
        let b = arena.reserve(256).unwrap();
        arena.materialize_synthetic(0x1000_0000).unwrap();
        assert!(resolve_arena_d2d_addrs(&arena, b, 0, a, 0, 128).is_err());

        assert!(validate_non_overlapping_same_slab(0, 0, 64).is_err());
        assert!(validate_non_overlapping_same_slab(32, 0, 64).is_err());
        assert!(validate_non_overlapping_same_slab(0, 32, 64).is_err());
        assert!(validate_non_overlapping_same_slab(0, 64, 64).is_ok());
        assert!(validate_non_overlapping_same_slab(64, 0, 64).is_ok());
    }

    #[test]
    fn counters_delta_computes_saturating_differences() {
        let start = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            d2d_bytes: 256,
            kernel_launches: 10,
            event_waits: 5,
            spin_wait_hits: 4,
            event_futex_fallbacks: 1,
            spin_wait_fallbacks: 1,
            unsynced_buffer_drops: 1,
        };
        let end = L0Counters {
            h2d_bytes: 4096,
            d2h_bytes: 1536,
            d2d_bytes: 256,
            kernel_launches: 42,
            event_waits: 9,
            spin_wait_hits: 7,
            event_futex_fallbacks: 2,
            spin_wait_fallbacks: 2,
            unsynced_buffer_drops: 3,
        };
        let delta = end.delta_since(&start);
        assert_eq!(delta.h2d_bytes, 3072);
        assert_eq!(delta.d2h_bytes, 1024);
        assert_eq!(delta.d2d_bytes, 0);
        assert_eq!(delta.kernel_launches, 32);
        assert_eq!(delta.event_waits, 4);
        assert_eq!(delta.spin_wait_hits, 3);
        assert_eq!(delta.event_futex_fallbacks, 1);
        assert_eq!(delta.spin_wait_fallbacks, 1);
        assert_eq!(delta.unsynced_buffer_drops, 2);
    }
}
