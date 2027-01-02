//! Host-visible `EventPool` and `Event` with `20 µs` bounded-spin polling.
//!
//! Polling with `std::hint::spin_loop()` for a short bounded window before falling back
//! to `zeEventHostSynchronize` (or `DRM_IOCTL_XE_WAIT_USER_FENCE` under `XeDirect`)
//! eliminates OS futex wakeup jitter on microsecond-scale GPU kernels.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::context::{L0Context, ListSync};
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_event_desc_t, ze_event_handle_t, ze_event_pool_desc_t, ze_event_pool_handle_t,
    ze_kernel_timestamp_result_t, ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
    ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, ZE_EVENT_SCOPE_FLAG_HOST, ZE_RESULT_NOT_READY,
    ZE_RESULT_SUCCESS, ZE_STRUCTURE_TYPE_EVENT_DESC, ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
};
use crate::xe_direct::stream::XeStreamQueue;
use crate::xe_direct::sync::{XeEventSlots, XeSignal, XeWait};

/// Default bounded-spin polling window (`20 µs`) before OS futex fallback.
pub(crate) const DEFAULT_SPIN_BUDGET: Duration = Duration::from_micros(20);
/// Router wait bounded-spin polling window (`250 µs`) before OS futex fallback.
pub const ROUTE_SPIN_BUDGET_US: u64 = 250;

enum PoolImpl {
    Ze(ze_event_pool_handle_t),
    Xe(XeEventSlots),
}

struct EventPoolInner {
    ctx: L0Context,
    imp: PoolImpl,
    capacity: u32,
    next_index: AtomicU32,
}

// SAFETY: Level Zero event pool handles are opaque driver objects safe to transfer across threads.
unsafe impl Send for EventPoolInner {}
// SAFETY: Event index allocation uses atomics and `zeEventCreate` is thread-safe per pool.
unsafe impl Sync for EventPoolInner {}

impl EventPoolInner {
    fn xe_slots(&self) -> Option<&XeEventSlots> {
        match &self.imp {
            PoolImpl::Xe(slots) => Some(slots),
            PoolImpl::Ze(_) => None,
        }
    }
}

impl Drop for EventPoolInner {
    fn drop(&mut self) {
        if let (PoolImpl::Ze(handle), Ok(ze)) = (&self.imp, self.ctx.ze()) {
            // SAFETY: All `Event` handles hold an `Arc<EventPoolInner>`, so the pool
            // is destroyed strictly after every event created from it.
            unsafe {
                let _ = (ze.lib.ze_event_pool_destroy)(*handle);
            }
        }
    }
}

/// Preallocated host-visible Level Zero event pool.
#[derive(Clone)]
pub struct EventPool {
    inner: Arc<EventPoolInner>,
}

impl fmt::Debug for EventPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventPool")
            .field("capacity", &self.inner.capacity)
            .field("allocated", &self.inner.next_index.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl EventPool {
    /// Create a host-visible event pool with `capacity` event slots.
    pub fn new(ctx: &L0Context, capacity: u32) -> L0Result<Self> {
        Self::with_flags(ctx, capacity, ZE_EVENT_POOL_FLAG_HOST_VISIBLE)
    }

    /// Create a host-visible kernel-timestamp event pool with `capacity` event slots.
    pub(crate) fn new_kernel_timestamp(ctx: &L0Context, capacity: u32) -> L0Result<Self> {
        Self::with_flags(
            ctx,
            capacity,
            ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP,
        )
    }

    fn with_flags(ctx: &L0Context, capacity: u32, flags: u32) -> L0Result<Self> {
        if capacity == 0 {
            return Err(L0Error::InvalidArgument(
                "event pool capacity must be > 0".into(),
            ));
        }
        let imp = match ctx.xe() {
            Some(xe) => PoolImpl::Xe(XeEventSlots::new(
                xe.device(),
                capacity,
                flags & ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP != 0,
            )?),
            None => PoolImpl::Ze(ze_create_event_pool(ctx, capacity, flags)?),
        };
        Ok(Self {
            inner: Arc::new(EventPoolInner {
                ctx: ctx.clone(),
                imp,
                capacity,
                next_index: AtomicU32::new(0),
            }),
        })
    }

    /// Total capacity of this event pool.
    #[inline]
    pub fn capacity(&self) -> u32 {
        self.inner.capacity
    }

    /// Allocate the next available `Event` from this pool.
    pub fn create_event(&self) -> L0Result<Event> {
        let index = self
            .inner
            .next_index
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < self.inner.capacity).then_some(cur + 1)
            })
            .map_err(|_| L0Error::EventPoolExhausted {
                capacity: self.inner.capacity,
            })?;
        let imp = match &self.inner.imp {
            // Fresh slots read 0, so target 1 means "unsignaled".
            PoolImpl::Xe(_) => EventImpl::Xe {
                index,
                target: Cell::new(1),
            },
            PoolImpl::Ze(pool) => EventImpl::Ze(ze_create_event(&self.inner.ctx, *pool, index)?),
        };
        Ok(Event {
            pool: Some(Arc::clone(&self.inner)),
            imp,
            bound_sync: RefCell::new(None),
            xe_producer: RefCell::new(None),
            xe_vram_flushed: Cell::new(false),
        })
    }
}

fn ze_create_event_pool(
    ctx: &L0Context,
    capacity: u32,
    flags: u32,
) -> L0Result<ze_event_pool_handle_t> {
    let ze = ctx.ze()?;
    let desc = ze_event_pool_desc_t {
        stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        p_next: ptr::null(),
        flags,
        count: capacity,
    };
    let mut device = ze.device;
    let mut handle: ze_event_pool_handle_t = ptr::null_mut();
    // SAFETY: `ze.context` and `device` are valid live handles and `desc`/`handle` pointers are valid.
    let rc = unsafe {
        (ze.lib.ze_event_pool_create)(
            ze.context,
            &raw const desc,
            1,
            &raw mut device,
            &raw mut handle,
        )
    };
    ze_check("zeEventPoolCreate", rc)?;
    Ok(handle)
}

fn ze_create_event(
    ctx: &L0Context,
    pool: ze_event_pool_handle_t,
    index: u32,
) -> L0Result<ze_event_handle_t> {
    let ze = ctx.ze()?;
    let desc = ze_event_desc_t {
        stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
        p_next: ptr::null(),
        index,
        signal: ZE_EVENT_SCOPE_FLAG_HOST,
        wait: ZE_EVENT_SCOPE_FLAG_HOST,
    };
    let mut handle: ze_event_handle_t = ptr::null_mut();
    // SAFETY: `pool` is a valid live event pool and `index < capacity`.
    let rc = unsafe { (ze.lib.ze_event_create)(pool, &raw const desc, &raw mut handle) };
    ze_check("zeEventCreate", rc)?;
    Ok(handle)
}

static NEXT_SYNTHETIC_EVENT_ID: AtomicU64 = AtomicU64::new(1);

enum EventImpl {
    Ze(ze_event_handle_t),
    /// Slot `index` of the pool's [`XeEventSlots`]; signaled once its fence reaches `target`.
    /// Each reset of a signaled event bumps `target`, so stale in-flight writes never re-signal it.
    Xe {
        index: u32,
        target: Cell<u64>,
    },
    /// Offline synthetic event token for [`crate::RecordingComputeSink`] hazard synchronization tests.
    Synthetic(u64),
}

/// RAII handle for a single host-visible event.
pub struct Event {
    pool: Option<Arc<EventPoolInner>>,
    imp: EventImpl,
    bound_sync: RefCell<Option<(Weak<ListSync>, u64)>>,
    xe_producer: RefCell<Option<Weak<Mutex<XeStreamQueue>>>>,
    xe_vram_flushed: Cell<bool>,
}

// SAFETY: Level Zero event handles are opaque driver objects safe to send across threads.
// `Event` is intentionally `!Sync` because `zeEventHostReset` mutates event state through `&self`.
unsafe impl Send for Event {}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event").finish_non_exhaustive()
    }
}

impl Event {
    /// Construct an offline synthetic [`Event`] for [`crate::RecordingComputeSink`] tests.
    ///
    /// Rejected with [`L0Error::InvalidArgument`] if passed to live GPU command lists.
    pub fn synthetic() -> Self {
        let id = NEXT_SYNTHETIC_EVENT_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            pool: None,
            imp: EventImpl::Synthetic(id),
            bound_sync: RefCell::new(None),
            xe_producer: RefCell::new(None),
            xe_vram_flushed: Cell::new(false),
        }
    }

    /// Returns `true` if this event was created via [`Self::synthetic`] without GPU backing.
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        matches!(self.imp, EventImpl::Synthetic(_))
    }

    /// Stable synchronization identity token for offline hazard tracking.
    #[inline]
    pub(crate) fn sync_token(&self) -> u64 {
        match self.imp {
            EventImpl::Synthetic(id) => (1u64 << 63) | id,
            EventImpl::Ze(_) | EventImpl::Xe { .. } => std::ptr::from_ref::<Self>(self) as u64,
        }
    }

    fn require_pool(&self) -> L0Result<&Arc<EventPoolInner>> {
        self.pool.as_ref().ok_or_else(|| {
            L0Error::InvalidArgument("synthetic Event cannot be used on a live GPU backend".into())
        })
    }

    pub(crate) fn bind_list_sync(&self, sync: &Arc<ListSync>, seq: u64) {
        *self.bound_sync.borrow_mut() = Some((Arc::downgrade(sync), seq));
    }

    pub(crate) fn bind_xe_producer(&self, stream: &Arc<Mutex<XeStreamQueue>>) {
        *self.xe_producer.borrow_mut() = Some(Arc::downgrade(stream));
    }

    /// Flush the producing `XeStreamQueue` if this event was recorded in an unsubmitted batch
    /// on a stream other than `skip`.
    pub(crate) fn flush_xe_producer(
        &self,
        skip: Option<&Arc<Mutex<XeStreamQueue>>>,
    ) -> L0Result<()> {
        let stream_opt = {
            let guard = self.xe_producer.borrow();
            guard.as_ref().and_then(Weak::upgrade)
        };
        let Some(stream) = stream_opt else {
            *self.xe_producer.borrow_mut() = None;
            return Ok(());
        };
        if skip.is_some_and(|s| Arc::ptr_eq(s, &stream)) {
            return Ok(());
        }
        *self.xe_producer.borrow_mut() = None;
        let res = stream
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .flush();
        res
    }
    fn notify_signaled(&self) {
        if let Some((w, seq)) = self.bound_sync.borrow_mut().take() {
            if let Some(s) = w.upgrade() {
                s.mark_completed_up_to(seq);
            }
        }
    }

    fn xe_parts(&self) -> Option<(&XeEventSlots, u32, u64)> {
        match (
            &self.imp,
            self.pool.as_deref().and_then(EventPoolInner::xe_slots),
        ) {
            (EventImpl::Xe { index, target }, Some(slots)) => Some((slots, *index, target.get())),
            _ => None,
        }
    }

    /// Signal written by the GPU under `XeDirect` (`None` for Level Zero events).
    pub(crate) fn xe_signal(&self) -> Option<XeSignal> {
        self.xe_parts()
            .map(|(slots, index, target)| slots.signal(index, target))
    }

    /// Marks this event as signaled after a full CCS L3/LLC flush to GDDR6 VRAM.
    pub(crate) fn mark_xe_vram_flushed(&self) {
        self.xe_vram_flushed.set(true);
    }

    /// GPU-side VRAM wait under `XeDirect` (`None` for Level Zero events).
    pub(crate) fn xe_wait(&self) -> Option<XeWait> {
        self.xe_parts()
            .map(|(slots, index, target)| slots.wait(index, target, self.xe_vram_flushed.get()))
    }

    /// Non-blocking status check (`true` if signaled, `false` if still in flight).
    pub fn is_complete(&self) -> L0Result<bool> {
        if let Some((slots, index, target)) = self.xe_parts() {
            self.flush_xe_producer(None)?;
            let done = slots.host_value(index) >= target;
            if done {
                self.notify_signaled();
            }
            return Ok(done);
        }
        let ze = self.require_pool()?.ctx.ze()?;
        // SAFETY: `self.raw()` is a live event handle kept alive by `self.pool`.
        let rc = unsafe { (ze.lib.ze_event_query_status)(self.raw()) };
        match rc {
            ZE_RESULT_SUCCESS => {
                self.notify_signaled();
                Ok(true)
            }
            ZE_RESULT_NOT_READY => Ok(false),
            other => Err(L0Error::ZeCall {
                api: "zeEventQueryStatus",
                code: other,
            }),
        }
    }

    /// Reset this event to the unsignaled state for reuse.
    pub fn reset(&self) -> L0Result<()> {
        *self.bound_sync.borrow_mut() = None;
        *self.xe_producer.borrow_mut() = None;
        self.xe_vram_flushed.set(false);
        if let EventImpl::Xe { index, target } = &self.imp {
            if self
                .pool
                .as_deref()
                .and_then(EventPoolInner::xe_slots)
                .is_some_and(|slots| slots.host_value(*index) >= target.get())
            {
                target.set(target.get() + 1);
            }
            return Ok(());
        }
        if self.is_synthetic() {
            return Ok(());
        }
        let ze = self.require_pool()?.ctx.ze()?;
        // SAFETY: `self.raw()` is a live event handle kept alive by `self.pool`.
        let rc = unsafe { (ze.lib.ze_event_host_reset)(self.raw()) };
        ze_check("zeEventHostReset", rc)
    }

    /// Wait using the default `20 µs` bounded-spin window before OS futex fallback.
    pub fn wait(&self) -> L0Result<()> {
        self.wait_bounded_spin(DEFAULT_SPIN_BUDGET)
    }

    /// Spin-poll `zeEventQueryStatus` with `std::hint::spin_loop()` for up to
    /// `max_spin_us` microseconds before falling back to blocking `zeEventHostSynchronize`.
    #[inline]
    pub fn wait_bounded_spin_us(&self, max_spin_us: u64) -> L0Result<()> {
        self.wait_bounded_spin(Duration::from_micros(max_spin_us))
    }

    /// Spin-poll `zeEventQueryStatus` with `std::hint::spin_loop()` for up to
    /// `spin_budget`, then fall back to blocking `zeEventHostSynchronize(u64::MAX)`.
    pub(crate) fn wait_bounded_spin(&self, spin_budget: Duration) -> L0Result<()> {
        let pool = self.require_pool()?;
        pool.ctx.inner.event_waits.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        loop {
            if self.is_complete()? {
                pool.ctx
                    .inner
                    .spin_wait_hits
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            if start.elapsed() >= spin_budget {
                break;
            }
            std::hint::spin_loop();
        }
        pool.ctx
            .inner
            .event_futex_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        if let Some((slots, index, target)) = self.xe_parts() {
            slots.wait_host(index, target)?;
        } else {
            let ze = pool.ctx.ze()?;
            // SAFETY: `self.raw()` is a live event handle kept alive by `self.pool`.
            let rc = unsafe { (ze.lib.ze_event_host_synchronize)(self.raw(), u64::MAX) };
            ze_check("zeEventHostSynchronize", rc)?;
        }
        self.notify_signaled();
        Ok(())
    }

    /// Query hardware global kernel execution timestamps `(kernel_start_tick, kernel_end_tick)`
    /// masked to the device's `kernel_timestamp_valid_bits`.
    ///
    /// Caller must ensure this event was created from a `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` pool
    /// and has already been signaled by a completed GPU command.
    pub(crate) fn query_kernel_timestamp_ticks(&self) -> L0Result<(u64, u64)> {
        let pool = self.require_pool()?;
        let mask = valid_bits_mask(pool.ctx.device_info().kernel_timestamp_valid_bits);
        if let Some((slots, index, _)) = self.xe_parts() {
            let (start, end) = slots.timestamps(index)?;
            return Ok((start & mask, end & mask));
        }
        let ze = pool.ctx.ze()?;
        let mut res = ze_kernel_timestamp_result_t::default();
        // SAFETY: `self.raw()` is a live event handle kept alive by `self.pool` and `res` is valid.
        let rc = unsafe { (ze.lib.ze_event_query_kernel_timestamp)(self.raw(), &raw mut res) };
        ze_check("zeEventQueryKernelTimestamp", rc)?;
        Ok((res.global.kernel_start & mask, res.global.kernel_end & mask))
    }

    /// Level Zero event handle (null for `XeDirect` and synthetic events).
    #[inline]
    pub(crate) fn raw(&self) -> ze_event_handle_t {
        match self.imp {
            EventImpl::Ze(handle) => handle,
            EventImpl::Xe { .. } | EventImpl::Synthetic(_) => ptr::null_mut(),
        }
    }
}

/// Bitmask for a `valid_bits`-wide hardware timestamp counter (`0` or `>= 64` maps to `u64::MAX`).
#[inline]
#[must_use]
pub(crate) const fn valid_bits_mask(valid_bits: u32) -> u64 {
    if valid_bits == 0 || valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    }
}

/// Wrap-safe tick delta `(end - start) & mask` for a `valid_bits`-wide device timestamp counter.
#[inline]
#[must_use]
pub(crate) const fn ticks_delta(start: u64, end: u64, valid_bits: u32) -> u64 {
    let mask = valid_bits_mask(valid_bits);
    end.wrapping_sub(start) & mask
}

/// Convert a device timestamp tick count to nanoseconds using Level Zero 1.2 `timer_resolution`.
///
/// Under `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2`, `timer_resolution` is reported in cycles/sec
/// (Hz, e.g. `19_200_000` on Intel Arc). Legacy drivers reporting ns/tick (`< 1_000_000`) are
/// handled transparently.
#[inline]
#[must_use]
pub(crate) fn ticks_to_ns(ticks: u64, timer_resolution: u64) -> f64 {
    if timer_resolution == 0 {
        0.0
    } else if timer_resolution >= 1_000_000 {
        (ticks as f64) * 1_000_000_000.0 / (timer_resolution as f64)
    } else {
        (ticks as f64) * (timer_resolution as f64)
    }
}

/// Preallocated pool of `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` events for per-kernel profiling.
#[derive(Debug)]
pub struct TimestampEventPool {
    _pool: EventPool,
    events: Vec<Event>,
    timer_resolution: u64,
    valid_bits: u32,
}

impl TimestampEventPool {
    /// Allocate a kernel-timestamp event pool with `capacity` pre-created [`Event`] handles.
    pub fn new(ctx: &L0Context, capacity: u32) -> L0Result<Self> {
        let pool = EventPool::new_kernel_timestamp(ctx, capacity)?;
        let mut events = Vec::with_capacity(capacity as usize);
        for _ in 0..capacity {
            events.push(pool.create_event()?);
        }
        let info = ctx.device_info();
        Ok(Self {
            _pool: pool,
            events,
            timer_resolution: info.timer_resolution,
            valid_bits: info.kernel_timestamp_valid_bits,
        })
    }

    /// Total number of preallocated timestamp events in this pool.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.events.len()
    }

    /// Borrow the preallocated timestamp [`Event`] at `index`.
    #[inline]
    #[must_use]
    pub fn event(&self, index: usize) -> Option<&Event> {
        self.events.get(index)
    }

    /// Reset the first `count` events in this pool for reuse on the next step.
    pub(crate) fn reset_prefix(&self, count: usize) -> L0Result<()> {
        for ev in self.events.iter().take(count) {
            ev.reset()?;
        }
        Ok(())
    }

    /// Device timer resolution (`ze_device_properties_t.timerResolution`).
    #[inline]
    #[must_use]
    pub const fn timer_resolution(&self) -> u64 {
        self.timer_resolution
    }

    /// Valid bit width of hardware kernel timestamps (`kernelTimestampValidBits`).
    #[inline]
    #[must_use]
    pub const fn valid_bits(&self) -> u32 {
        self.valid_bits
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let (EventImpl::Ze(handle), Some(pool)) = (&self.imp, &self.pool) {
            if let Ok(ze) = pool.ctx.ze() {
                // SAFETY: `self.pool` keeps the parent `EventPool` alive until after destroy.
                unsafe {
                    let _ = (ze.lib.ze_event_destroy)(*handle);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_ticks_conversion_and_wraparound_are_exact() {
        assert_eq!(valid_bits_mask(32), 0xffff_ffff);
        assert_eq!(valid_bits_mask(36), 0x000f_ffff_ffff);
        assert_eq!(valid_bits_mask(64), u64::MAX);
        assert_eq!(ticks_delta(0xffff_ff00, 0x0000_0100, 32), 0x200);
        // 19.2 MHz Intel Arc timer: 19_200 ticks = 1 ms = 1_000_000 ns.
        let ns = ticks_to_ns(19_200, 19_200_000);
        assert!((ns - 1_000_000.0).abs() < 1e-6);
        // Legacy ns/tick fallback: 10 ticks * 83 ns/tick = 830 ns.
        let legacy_ns = ticks_to_ns(10, 83);
        assert!((legacy_ns - 830.0).abs() < 1e-6);
    }
}
