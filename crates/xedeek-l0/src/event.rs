//! Host-visible Level Zero `EventPool` and `Event` with `20 µs` bounded-spin polling.
//!
//! Polling with `std::hint::spin_loop()` for a short bounded window before falling back
//! to `zeEventHostSynchronize` eliminates OS futex wakeup jitter on microsecond-scale
//! GPU kernels.

use std::cell::RefCell;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crate::context::{L0Context, ListSync};
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_event_desc_t, ze_event_handle_t, ze_event_pool_desc_t, ze_event_pool_handle_t,
    ze_kernel_timestamp_result_t, ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
    ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, ZE_EVENT_SCOPE_FLAG_HOST, ZE_RESULT_NOT_READY,
    ZE_RESULT_SUCCESS, ZE_STRUCTURE_TYPE_EVENT_DESC, ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
};

/// Default bounded-spin polling window (`20 µs`) before OS futex fallback.
pub const DEFAULT_SPIN_BUDGET: Duration = Duration::from_micros(20);
/// Router wait bounded-spin polling window (`250 µs`) before OS futex fallback.
pub const ROUTE_SPIN_BUDGET_US: u64 = 250;

struct EventPoolInner {
    ctx: L0Context,
    handle: ze_event_pool_handle_t,
    capacity: u32,
    next_index: AtomicU32,
}

// SAFETY: Level Zero event pool handles are opaque driver objects safe to transfer across threads.
unsafe impl Send for EventPoolInner {}
// SAFETY: Event index allocation uses atomics and `zeEventCreate` is thread-safe per pool.
unsafe impl Sync for EventPoolInner {}

impl Drop for EventPoolInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: All `Event` handles hold an `Arc<EventPoolInner>`, so the pool
            // is destroyed strictly after every event created from it.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_event_pool_destroy)(self.handle);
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
            .field("handle", &self.inner.handle)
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
    pub fn new_kernel_timestamp(ctx: &L0Context, capacity: u32) -> L0Result<Self> {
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
        let desc = ze_event_pool_desc_t {
            stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
            p_next: ptr::null(),
            flags,
            count: capacity,
        };
        let mut device = ctx.inner.device;
        let mut handle: ze_event_pool_handle_t = ptr::null_mut();
        // SAFETY: `ctx.inner.context` and `device` are valid live handles and `desc`/`handle` pointers are valid.
        let rc = unsafe {
            (ctx.inner.lib.ze_event_pool_create)(
                ctx.inner.context,
                &raw const desc,
                1,
                &raw mut device,
                &raw mut handle,
            )
        };
        ze_check("zeEventPoolCreate", rc)?;
        Ok(Self {
            inner: Arc::new(EventPoolInner {
                ctx: ctx.clone(),
                handle,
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
        let desc = ze_event_desc_t {
            stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
            p_next: ptr::null(),
            index,
            signal: ZE_EVENT_SCOPE_FLAG_HOST,
            wait: ZE_EVENT_SCOPE_FLAG_HOST,
        };
        let mut handle: ze_event_handle_t = ptr::null_mut();
        // SAFETY: `self.inner.handle` is a valid live event pool and `index < capacity`.
        let rc = unsafe {
            (self.inner.ctx.inner.lib.ze_event_create)(
                self.inner.handle,
                &raw const desc,
                &raw mut handle,
            )
        };
        ze_check("zeEventCreate", rc)?;
        Ok(Event {
            pool: Arc::clone(&self.inner),
            handle,
            bound_sync: RefCell::new(None),
        })
    }
}

/// RAII handle for a single host-visible Level Zero event.
pub struct Event {
    pool: Arc<EventPoolInner>,
    handle: ze_event_handle_t,
    bound_sync: RefCell<Option<(Weak<ListSync>, u64)>>,
}

// SAFETY: Level Zero event handles are opaque driver objects safe to send across threads.
// `Event` is intentionally `!Sync` because `zeEventHostReset` mutates event state through `&self`.
unsafe impl Send for Event {}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event")
            .field("handle", &self.handle)
            .finish_non_exhaustive()
    }
}

impl Event {
    pub(crate) fn bind_list_sync(&self, sync: &Arc<ListSync>, seq: u64) {
        *self.bound_sync.borrow_mut() = Some((Arc::downgrade(sync), seq));
    }
    fn notify_signaled(&self) {
        if let Some((w, seq)) = self.bound_sync.borrow_mut().take() {
            if let Some(s) = w.upgrade() {
                s.mark_completed_up_to(seq);
            }
        }
    }

    /// Non-blocking status check (`true` if signaled, `false` if still in flight).
    pub fn is_complete(&self) -> L0Result<bool> {
        // SAFETY: `self.handle` is a live event handle kept alive by `self.pool`.
        let rc = unsafe { (self.pool.ctx.inner.lib.ze_event_query_status)(self.handle) };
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
        // SAFETY: `self.handle` is a live event handle kept alive by `self.pool`.
        let rc = unsafe { (self.pool.ctx.inner.lib.ze_event_host_reset)(self.handle) };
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
    pub fn wait_bounded_spin(&self, spin_budget: Duration) -> L0Result<()> {
        self.pool
            .ctx
            .inner
            .event_waits
            .fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        loop {
            if self.is_complete()? {
                self.pool
                    .ctx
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
        self.pool
            .ctx
            .inner
            .event_futex_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        // SAFETY: `self.handle` is a live event handle kept alive by `self.pool`.
        let rc =
            unsafe { (self.pool.ctx.inner.lib.ze_event_host_synchronize)(self.handle, u64::MAX) };
        ze_check("zeEventHostSynchronize", rc)?;
        self.notify_signaled();
        Ok(())
    }

    /// Query hardware global kernel execution timestamps `(kernel_start_tick, kernel_end_tick)`
    /// masked to the device's `kernel_timestamp_valid_bits`.
    ///
    /// Caller must ensure this event was created from a `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` pool
    /// and has already been signaled by a completed GPU command.
    pub fn query_kernel_timestamp_ticks(&self) -> L0Result<(u64, u64)> {
        let mut res = ze_kernel_timestamp_result_t::default();
        // SAFETY: `self.handle` is a live event handle kept alive by `self.pool` and `res` is valid.
        let rc = unsafe {
            (self.pool.ctx.inner.lib.ze_event_query_kernel_timestamp)(self.handle, &raw mut res)
        };
        ze_check("zeEventQueryKernelTimestamp", rc)?;
        let mask = valid_bits_mask(self.pool.ctx.device_info().kernel_timestamp_valid_bits);
        Ok((res.global.kernel_start & mask, res.global.kernel_end & mask))
    }

    #[inline]
    pub(crate) fn raw(&self) -> ze_event_handle_t {
        self.handle
    }
}

/// Bitmask for a `valid_bits`-wide hardware timestamp counter (`0` or `>= 64` maps to `u64::MAX`).
#[inline]
#[must_use]
pub const fn valid_bits_mask(valid_bits: u32) -> u64 {
    if valid_bits == 0 || valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    }
}

/// Wrap-safe tick delta `(end - start) & mask` for a `valid_bits`-wide device timestamp counter.
#[inline]
#[must_use]
pub const fn ticks_delta(start: u64, end: u64, valid_bits: u32) -> u64 {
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
pub fn ticks_to_ns(ticks: u64, timer_resolution: u64) -> f64 {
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
    pub fn reset_prefix(&self, count: usize) -> L0Result<()> {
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
        if !self.handle.is_null() {
            // SAFETY: `self.pool` keeps the parent `EventPool` alive until after destroy.
            unsafe {
                let _ = (self.pool.ctx.inner.lib.ze_event_destroy)(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_budget_constants_match_expected_windows() {
        assert_eq!(DEFAULT_SPIN_BUDGET, Duration::from_micros(20));
        assert_eq!(ROUTE_SPIN_BUDGET_US, 250);
    }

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
