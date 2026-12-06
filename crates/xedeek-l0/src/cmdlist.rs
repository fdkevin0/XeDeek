//! In-order asynchronous Level Zero `ImmediateList` and Linux `xe` `gt-c0` idle queue draining.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::context::L0Context;
use crate::error::{ze_check, L0Error, L0Result};
use crate::event::{ticks_delta, ticks_to_ns, Event, EventPool, TimestampEventPool};
use crate::ffi::{
    ze_command_list_handle_t, ze_command_queue_desc_t, ze_event_handle_t,
    ZE_COMMAND_QUEUE_FLAG_IN_ORDER, ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
    ZE_COMMAND_QUEUE_PRIORITY_NORMAL, ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
};
use crate::memory::{ArenaAlloc, DeviceArena, DeviceBuffer, PinnedHostBuffer};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs};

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
        let res = self.pool.timer_resolution();
        let valid_bits = self.pool.valid_bits();
        let mut records = Vec::with_capacity(count);
        let mut kernel_sum_ns = 0.0f64;
        let mut first_start: Option<u64> = None;
        let mut last_end: Option<u64> = None;

        for (idx, (tag, kernel_name)) in self.entries.drain(..).enumerate() {
            let ev = self.pool.event(idx).ok_or_else(|| {
                L0Error::InvalidArgument(format!("timestamp event index {idx} out of bounds"))
            })?;
            ev.wait()?;
            let (start_tick, end_tick) = ev.query_kernel_timestamp_ticks()?;
            let dt_ticks = ticks_delta(start_tick, end_tick, valid_bits);
            let duration_ns = ticks_to_ns(dt_ticks, res);
            kernel_sum_ns += duration_ns;
            if first_start.is_none() {
                first_start = Some(start_tick);
            }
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
        let dropped_launches = std::mem::take(&mut self.dropped);

        let gpu_span_ns = match (first_start, last_end) {
            (Some(s), Some(e)) => ticks_to_ns(ticks_delta(s, e, valid_bits), res),
            _ => 0.0,
        };
        let gpu_bubbles_ns = (gpu_span_ns - kernel_sum_ns).max(0.0);

        Ok(StepGpuTimestamps {
            records,
            gpu_span_ns,
            kernel_sum_ns,
            gpu_bubbles_ns,
            dropped_launches,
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

/// Safe RAII wrapper over an in-order asynchronous Level Zero immediate command list.
///
/// Immediate command lists bypass deferred queue submission overhead and match the
/// low-latency ULLS path on Linux `xe` (`~2.46 µs` null-kernel latency on Arc A770).
pub struct ImmediateList {
    ctx: L0Context,
    handle: ze_command_list_handle_t,
    kind: QueueKind,
    ordinal: u32,
    h2d_bytes: u64,
    d2h_bytes: u64,
    d2d_bytes: u64,
    kernel_launches: u64,
    profiler: Option<KernelTimestampRecorder>,
}

// SAFETY: Level Zero command lists require external synchronization for concurrent appends;
// `&mut self` on append methods enforces single-writer access at compile time.
unsafe impl Send for ImmediateList {}

impl fmt::Debug for ImmediateList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImmediateList")
            .field("handle", &self.handle)
            .field("kind", &self.kind)
            .field("ordinal", &self.ordinal)
            .finish_non_exhaustive()
    }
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
    pub fn with_ordinal(
        ctx: &L0Context,
        kind: QueueKind,
        ordinal: u32,
        index: u32,
    ) -> L0Result<Self> {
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
        // SAFETY: `ctx.inner.context` and `ctx.inner.device` are live handles; `desc` and `handle` pointers are valid.
        let rc = unsafe {
            (ctx.inner.lib.ze_command_list_create_immediate)(
                ctx.inner.context,
                ctx.inner.device,
                &raw const desc,
                &raw mut handle,
            )
        };
        ze_check("zeCommandListCreateImmediate", rc)?;
        Ok(Self {
            ctx: ctx.clone(),
            handle,
            kind,
            ordinal,
            h2d_bytes: 0,
            d2h_bytes: 0,
            d2d_bytes: 0,
            kernel_launches: 0,
            profiler: None,
        })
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
        match self.profiler.as_mut() {
            Some(prof) => prof.drain().map(Some),
            None => Ok(None),
        }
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

    /// Hardware command queue group ordinal backing this list.
    #[inline]
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Enqueue an asynchronous host-to-device copy (`src[0..len]` -> `dst[0..len]`).
    ///
    /// # Synchronization
    ///
    /// The copy executes asynchronously on the GPU. Callers must keep `dst`, `src`,
    /// `signal`, and `wait` alive and avoid mutating/reading conflicting ranges until
    /// [`Self::synchronize`] or a dependent [`Event::wait`] completes.
    pub fn copy_h2d(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &PinnedHostBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.copy_h2d_at(dst, 0, src, 0, len, signal, wait)
    }

    /// Enqueue an asynchronous host-to-device copy (`src[src_offset..]` -> `dst[dst_offset..]`).
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; callers must synchronize before dropping or mutating
    /// `dst`, `src`, or referenced [`Event`]s.
    pub fn copy_h2d_at(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_offset: usize,
        src: &PinnedHostBuffer,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_copy_range(src_offset, dst_offset, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `dst_offset + len <= dst.len()`.
        let dst_ptr = unsafe {
            dst.as_mut_ptr()
                .cast::<u8>()
                .add(dst_offset)
                .cast::<c_void>()
        };
        // SAFETY: `validate_copy_range` verified `src_offset + len <= src.len()`.
        let src_ptr = unsafe {
            src.as_void_ptr()
                .cast::<u8>()
                .add(src_offset)
                .cast::<c_void>()
        };
        append_copy_raw(
            &self.ctx,
            self.handle,
            "zeCommandListAppendMemoryCopy(H2D)",
            dst_ptr,
            src_ptr,
            len,
            signal,
            wait,
        )?;
        self.h2d_bytes = self.h2d_bytes.saturating_add(len as u64);
        Ok(())
    }

    /// Enqueue an asynchronous device-to-host copy (`src[0..len]` -> `dst[0..len]`).
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; callers must synchronize before reading/dropping `dst`,
    /// dropping/mutating `src`, or dropping referenced [`Event`]s.
    pub fn copy_d2h(
        &mut self,
        dst: &mut PinnedHostBuffer,
        src: &DeviceBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.copy_d2h_at(dst, 0, src, 0, len, signal, wait)
    }

    /// Enqueue an asynchronous device-to-host copy (`src[src_offset..]` -> `dst[dst_offset..]`).
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; callers must synchronize before reading/dropping `dst`,
    /// dropping/mutating `src`, or dropping referenced [`Event`]s.
    pub fn copy_d2h_at(
        &mut self,
        dst: &mut PinnedHostBuffer,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_copy_range(src_offset, dst_offset, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `dst_offset + len <= dst.len()`.
        let dst_ptr = unsafe {
            dst.as_mut_void_ptr()
                .cast::<u8>()
                .add(dst_offset)
                .cast::<c_void>()
        };
        // SAFETY: `validate_copy_range` verified `src_offset + len <= src.len()`.
        let src_ptr = unsafe { src.as_ptr().cast::<u8>().add(src_offset).cast::<c_void>() };
        append_copy_raw(
            &self.ctx,
            self.handle,
            "zeCommandListAppendMemoryCopy(D2H)",
            dst_ptr,
            src_ptr,
            len,
            signal,
            wait,
        )?;
        self.d2h_bytes = self.d2h_bytes.saturating_add(len as u64);
        Ok(())
    }

    /// Enqueue an asynchronous device-to-device copy (`src[0..len]` -> `dst[0..len]`).
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; callers must keep `dst`, `src`, and referenced [`Event`]s
    /// alive until completion.
    pub fn copy_d2d(
        &mut self,
        dst: &mut DeviceBuffer,
        src: &DeviceBuffer,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.copy_d2d_at(dst, 0, src, 0, len, signal, wait)
    }

    /// Enqueue an asynchronous device-to-device copy (`src[src_offset..]` -> `dst[dst_offset..]`).
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; callers must keep `dst`, `src`, and referenced [`Event`]s
    /// alive until completion.
    pub fn copy_d2d_at(
        &mut self,
        dst: &mut DeviceBuffer,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_copy_range(src_offset, dst_offset, len, src.len(), dst.len())?;
        // SAFETY: `validate_copy_range` verified `dst_offset + len <= dst.len()`.
        let dst_ptr = unsafe {
            dst.as_mut_ptr()
                .cast::<u8>()
                .add(dst_offset)
                .cast::<c_void>()
        };
        // SAFETY: `validate_copy_range` verified `src_offset + len <= src.len()`.
        let src_ptr = unsafe { src.as_ptr().cast::<u8>().add(src_offset).cast::<c_void>() };
        append_copy_raw(
            &self.ctx,
            self.handle,
            "zeCommandListAppendMemoryCopy(D2D)",
            dst_ptr,
            src_ptr,
            len,
            signal,
            wait,
        )?;
        self.d2d_bytes = self.d2d_bytes.saturating_add(len as u64);
        Ok(())
    }

    /// Enqueue an asynchronous device-to-device copy between two [`ArenaAlloc`] slices,
    /// supporting copies within the same slab as well as across slabs.
    ///
    /// # Synchronization
    ///
    /// Executes asynchronously; `arena` slabs and referenced [`Event`]s must outlive the copy.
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
        append_copy_raw(
            &self.ctx,
            self.handle,
            "zeCommandListAppendMemoryCopy(D2D_arena)",
            dst_addr as *mut c_void,
            src_addr as *const c_void,
            len,
            signal,
            wait,
        )?;
        self.d2d_bytes = self.d2d_bytes.saturating_add(len as u64);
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
        // SAFETY: `validate_fill_range` verified `[dst_offset..dst_offset + len)` bounds.
        let dst_ptr = unsafe {
            dst.as_mut_ptr()
                .cast::<u8>()
                .add(dst_offset)
                .cast::<c_void>()
        };
        append_fill_zero_raw(&self.ctx, self.handle, dst_ptr, len, signal, wait)
    }

    /// Enqueue an execution/memory barrier on this immediate command list.
    pub fn barrier(&mut self, signal: Option<&Event>, wait: &[&Event]) -> L0Result<()> {
        append_barrier_raw(&self.ctx, self.handle, signal, wait)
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
        if signal.is_none() {
            if let Some(ts_ev) = self
                .profiler
                .as_mut()
                .and_then(|prof| prof.record_launch(kernel.name()))
            {
                append_launch_raw(
                    &self.ctx,
                    self.handle,
                    self.kind,
                    kernel,
                    group_size,
                    group_count,
                    args,
                    Some(ts_ev),
                    wait,
                )?;
                self.kernel_launches = self.kernel_launches.saturating_add(1);
                return Ok(());
            }
        }
        append_launch_raw(
            &self.ctx,
            self.handle,
            self.kind,
            kernel,
            group_size,
            group_count,
            args,
            signal,
            wait,
        )?;
        self.kernel_launches = self.kernel_launches.saturating_add(1);
        Ok(())
    }

    /// Block the host until every command appended to this immediate list has completed.
    pub fn synchronize(&self) -> L0Result<()> {
        // SAFETY: `self.handle` is a live immediate command list owned by `self`.
        let rc =
            unsafe { (self.ctx.inner.lib.ze_command_list_host_synchronize)(self.handle, u64::MAX) };
        ze_check("zeCommandListHostSynchronize", rc)
    }
}

impl Drop for ImmediateList {
    fn drop(&mut self) {
        if self.h2d_bytes > 0 {
            self.ctx
                .inner
                .flushed_h2d_bytes
                .fetch_add(self.h2d_bytes, Ordering::Relaxed);
        }
        if self.d2h_bytes > 0 {
            self.ctx
                .inner
                .flushed_d2h_bytes
                .fetch_add(self.d2h_bytes, Ordering::Relaxed);
        }
        if self.d2d_bytes > 0 {
            self.ctx
                .inner
                .flushed_d2d_bytes
                .fetch_add(self.d2d_bytes, Ordering::Relaxed);
        }
        if self.kernel_launches > 0 {
            self.ctx
                .inner
                .flushed_kernel_launches
                .fetch_add(self.kernel_launches, Ordering::Relaxed);
        }
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is live and exclusively owned by `self`; drain before destroying.
            unsafe {
                let _ =
                    (self.ctx.inner.lib.ze_command_list_host_synchronize)(self.handle, u64::MAX);
                let _ = (self.ctx.inner.lib.ze_command_list_destroy)(self.handle);
            }
        }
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
        match self.compute {
            Some(ref mut list) => Ok(list),
            None => Ok(self
                .compute
                .insert(ImmediateList::new(&self.ctx, QueueKind::Compute)?)),
        }
    }

    /// Return a mutable reference to the dedicated BCS Copy immediate list, creating it lazily.
    pub fn copy(&mut self) -> L0Result<&mut ImmediateList> {
        match self.copy {
            Some(ref mut list) => Ok(list),
            None => Ok(self
                .copy
                .insert(ImmediateList::new(&self.ctx, QueueKind::Copy)?)),
        }
    }

    /// Drain all in-flight GPU work and destroy idle immediate command lists so the
    /// Linux `xe` driver can exit `gt-c0` high-power residency.
    pub fn enter_idle(&mut self) -> L0Result<()> {
        if let Some(list) = self.compute.take() {
            list.synchronize()?;
            drop(list);
        }
        if let Some(list) = self.copy.take() {
            list.synchronize()?;
            drop(list);
        }
        Ok(())
    }

    /// Synchronizes both active `compute` and `copy` immediate command lists if
    /// initialized, without destroying them.
    pub fn synchronize_active(&mut self) -> L0Result<()> {
        if let Some(list) = self.compute.as_ref() {
            list.synchronize()?;
        }
        if let Some(list) = self.copy.as_ref() {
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
        let compute_h2d = self.compute.as_ref().map_or(0, |l| l.h2d_bytes);
        let compute_d2h = self.compute.as_ref().map_or(0, |l| l.d2h_bytes);
        let compute_d2d = self.compute.as_ref().map_or(0, |l| l.d2d_bytes);
        let compute_launches = self.compute.as_ref().map_or(0, |l| l.kernel_launches);
        let copy_h2d = self.copy.as_ref().map_or(0, |l| l.h2d_bytes);
        let copy_d2h = self.copy.as_ref().map_or(0, |l| l.d2h_bytes);
        let copy_d2d = self.copy.as_ref().map_or(0, |l| l.d2d_bytes);
        let copy_launches = self.copy.as_ref().map_or(0, |l| l.kernel_launches);
        let fallbacks = inner.event_futex_fallbacks.load(Ordering::Relaxed);
        L0Counters {
            h2d_bytes: inner
                .flushed_h2d_bytes
                .load(Ordering::Relaxed)
                .saturating_add(compute_h2d)
                .saturating_add(copy_h2d),
            d2h_bytes: inner
                .flushed_d2h_bytes
                .load(Ordering::Relaxed)
                .saturating_add(compute_d2h)
                .saturating_add(copy_d2h),
            d2d_bytes: inner
                .flushed_d2d_bytes
                .load(Ordering::Relaxed)
                .saturating_add(compute_d2d)
                .saturating_add(copy_d2d),
            kernel_launches: inner
                .flushed_kernel_launches
                .load(Ordering::Relaxed)
                .saturating_add(compute_launches)
                .saturating_add(copy_launches),
            event_waits: inner.event_waits.load(Ordering::Relaxed),
            spin_wait_hits: inner.spin_wait_hits.load(Ordering::Relaxed),
            event_futex_fallbacks: fallbacks,
            spin_wait_fallbacks: fallbacks,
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
        let host_ms = t0.elapsed().as_secs_f64() * 1000.0;
        ts_ev.wait()?;
        let (s_tick, e_tick) = ts_ev.query_kernel_timestamp_ticks()?;
        let gpu_ns = ticks_to_ns(
            ticks_delta(s_tick, e_tick, info.kernel_timestamp_valid_bits),
            info.timer_resolution,
        );
        host_ms_samples.push(host_ms);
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
    let total_rw_gb_s = unidirectional_gb_s * 2.0;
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
        total_rw_gb_s,
        unidirectional_gb_s,
        gpu_ts_median_ms,
        gpu_ts_total_rw_gb_s,
        timer_resolution: info.timer_resolution,
        kernel_timestamp_valid_bits: info.kernel_timestamp_valid_bits,
    })
}

fn append_copy_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    api_name: &'static str,
    dst_ptr: *mut c_void,
    src_ptr: *const c_void,
    len: usize,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let mut wait_raw = collect_wait_events(wait);
    // SAFETY: Caller validated `dst_ptr`/`src_ptr` ranges for `len` bytes; `handle` and event handles are live.
    let rc = unsafe {
        (ctx.inner.lib.ze_command_list_append_memory_copy)(
            handle,
            dst_ptr,
            src_ptr,
            len,
            signal.map_or(ptr::null_mut(), Event::raw),
            wait_raw.len() as u32,
            if wait_raw.is_empty() {
                ptr::null_mut()
            } else {
                wait_raw.as_mut_ptr()
            },
        )
    };
    ze_check(api_name, rc)
}

fn append_fill_zero_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    dst_ptr: *mut c_void,
    len: usize,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let zero: u8 = 0;
    let mut wait_raw = collect_wait_events(wait);
    // SAFETY: Caller validated `dst_ptr` range for `len` bytes; `zero` pattern and event handles are valid for this call.
    let rc = unsafe {
        (ctx.inner.lib.ze_command_list_append_memory_fill)(
            handle,
            dst_ptr,
            (&raw const zero).cast(),
            1,
            len,
            signal.map_or(ptr::null_mut(), Event::raw),
            wait_raw.len() as u32,
            if wait_raw.is_empty() {
                ptr::null_mut()
            } else {
                wait_raw.as_mut_ptr()
            },
        )
    };
    ze_check("zeCommandListAppendMemoryFill(zero)", rc)
}

fn append_barrier_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
    let mut wait_raw = collect_wait_events(wait);
    // SAFETY: `handle` and all signal/wait event handles are live.
    let rc = unsafe {
        (ctx.inner.lib.ze_command_list_append_barrier)(
            handle,
            signal.map_or(ptr::null_mut(), Event::raw),
            wait_raw.len() as u32,
            if wait_raw.is_empty() {
                ptr::null_mut()
            } else {
                wait_raw.as_mut_ptr()
            },
        )
    };
    ze_check("zeCommandListAppendBarrier", rc)
}

fn append_launch_raw(
    ctx: &L0Context,
    handle: ze_command_list_handle_t,
    kind: QueueKind,
    kernel: &Kernel,
    group_size: GroupSize,
    group_count: GroupCount,
    args: &LaunchArgs,
    signal: Option<&Event>,
    wait: &[&Event],
) -> L0Result<()> {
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

    kernel.configure(group_size, args)?;
    let raw_count = group_count.to_raw();
    let mut wait_raw = collect_wait_events(wait);
    // SAFETY: `kernel` was configured and validated against `.ze_info`; `handle`, `raw_count`, and event handles are valid.
    let rc = unsafe {
        (ctx.inner.lib.ze_command_list_append_launch_kernel)(
            handle,
            kernel.raw(),
            &raw const raw_count,
            signal.map_or(ptr::null_mut(), Event::raw),
            wait_raw.len() as u32,
            if wait_raw.is_empty() {
                ptr::null_mut()
            } else {
                wait_raw.as_mut_ptr()
            },
        )
    };
    ze_check("zeCommandListAppendLaunchKernel", rc)
}

fn resolve_arena_d2d_addrs(
    arena: &DeviceArena,
    dst: ArenaAlloc,
    dst_offset: usize,
    src: ArenaAlloc,
    src_offset: usize,
    len: usize,
) -> L0Result<(u64, u64)> {
    validate_copy_range(src_offset, dst_offset, len, src.size, dst.size)?;
    let dst_base = arena.device_addr(dst)?;
    let src_base = arena.device_addr(src)?;
    Ok((dst_base + dst_offset as u64, src_base + src_offset as u64))
}

fn validate_copy_range(
    src_offset: usize,
    dst_offset: usize,
    len: usize,
    src_len: usize,
    dst_len: usize,
) -> L0Result<()> {
    if len == 0 {
        return Err(L0Error::InvalidArgument("copy length must be > 0".into()));
    }
    let src_end = src_offset
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument("source copy range overflow".into()))?;
    let dst_end = dst_offset
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument("destination copy range overflow".into()))?;
    if src_end > src_len || dst_end > dst_len {
        return Err(L0Error::InvalidArgument(format!(
            "copy range [{src_offset}..{src_end}) -> [{dst_offset}..{dst_end}) exceeds bounds (src={src_len}, dst={dst_len})"
        )));
    }
    Ok(())
}

fn validate_fill_range(dst_offset: usize, len: usize, dst_len: usize) -> L0Result<()> {
    if len == 0 {
        return Err(L0Error::InvalidArgument("fill length must be > 0".into()));
    }
    let dst_end = dst_offset
        .checked_add(len)
        .ok_or_else(|| L0Error::InvalidArgument("fill range overflow".into()))?;
    if dst_end > dst_len {
        return Err(L0Error::InvalidArgument(format!(
            "fill range [{dst_offset}..{dst_end}) exceeds buffer length {dst_len}"
        )));
    }
    Ok(())
}

fn collect_wait_events(wait: &[&Event]) -> Vec<ze_event_handle_t> {
    wait.iter().map(|e| e.raw()).collect()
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
    }
}
