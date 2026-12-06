//! Safe RAII USM device buffers, 2-pass `DeviceArena`, and `PinnedHostPool`.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::Mutex;

use crate::context::L0Context;
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_device_mem_alloc_desc_t, ze_host_mem_alloc_desc_t, ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
};

/// Default 64-byte alignment matching Intel Arc LSC block load/store requirements.
pub const DEFAULT_USM_ALIGNMENT: usize = 64;
/// Default 256-byte sub-allocation alignment for [`DeviceArena`] slabs.
pub const DEFAULT_ARENA_ALIGNMENT: usize = 256;
/// Maximum slab size (`2 GiB`) for [`DeviceArena`] 2-pass VRAM packing.
pub const DEFAULT_MAX_SLAB_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// RAII handle for a Level Zero device USM allocation (`zeMemAllocDevice`).
///
/// Freed automatically via `zeMemFree` (after evicting if resident) on `Drop`.
pub struct DeviceBuffer {
    ctx: L0Context,
    ptr: *mut c_void,
    len: usize,
    resident: Mutex<bool>,
}

// SAFETY: Device USM allocations are owned by `DeviceBuffer` and safe to move across threads.
unsafe impl Send for DeviceBuffer {}
// SAFETY: Shared references only inspect immutable metadata/device addresses or serialize residency under `Mutex`.
unsafe impl Sync for DeviceBuffer {}

impl fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("resident", &self.resident)
            .finish_non_exhaustive()
    }
}

impl DeviceBuffer {
    /// Allocate `len` bytes of device-local VRAM with `alignment` (must be power of two).
    pub fn alloc(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<Self> {
        validate_alloc_args(len, alignment)?;
        let desc = ze_device_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `ctx.inner.context` and `ctx.inner.device` are live handles; `len > 0` and `alignment` is a power of two.
        let rc = unsafe {
            (ctx.inner.lib.ze_mem_alloc_device)(
                ctx.inner.context,
                &raw const desc,
                len,
                alignment,
                ctx.inner.device,
                &raw mut raw,
            )
        };
        ze_check("zeMemAllocDevice", rc)?;
        if raw.is_null() {
            return Err(L0Error::InvalidArgument(
                "zeMemAllocDevice succeeded but returned a null pointer".into(),
            ));
        }
        Ok(Self {
            ctx: ctx.clone(),
            ptr: raw,
            len,
            resident: Mutex::new(false),
        })
    }

    /// Allocate `len` bytes of device-local VRAM with 64-byte LSC alignment.
    pub fn alloc_aligned(ctx: &L0Context, len: usize) -> L0Result<Self> {
        Self::alloc(ctx, len, DEFAULT_USM_ALIGNMENT)
    }

    /// Pin this device allocation in GPU memory via `zeContextMakeMemoryResident`.
    pub fn make_resident(&self) -> L0Result<()> {
        let mut guard = self
            .resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard {
            return Ok(());
        }
        // SAFETY: `self.ptr` is a live device USM allocation of `self.len` bytes in `self.ctx`.
        let rc = unsafe {
            (self.ctx.inner.lib.ze_context_make_memory_resident)(
                self.ctx.inner.context,
                self.ctx.inner.device,
                self.ptr,
                self.len,
            )
        };
        ze_check("zeContextMakeMemoryResident", rc)?;
        *guard = true;
        Ok(())
    }

    /// Evict a resident device allocation via `zeContextEvictMemory`.
    pub fn evict(&self) -> L0Result<()> {
        let mut guard = self
            .resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !*guard {
            return Ok(());
        }
        // SAFETY: `self.ptr` is a live device USM allocation of `self.len` bytes in `self.ctx`.
        let rc = unsafe {
            (self.ctx.inner.lib.ze_context_evict_memory)(
                self.ctx.inner.context,
                self.ctx.inner.device,
                self.ptr,
                self.len,
            )
        };
        ze_check("zeContextEvictMemory", rc)?;
        *guard = false;
        Ok(())
    }

    /// Returns `true` if [`DeviceBuffer::make_resident`] is currently active.
    #[inline]
    pub fn is_resident(&self) -> bool {
        *self
            .resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Size of this device allocation in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw GPU virtual address as `u64` (useful for kernel pointer arguments).
    #[inline]
    pub fn device_addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.ptr.cast_const()
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let was_resident = *self
                .resident
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if was_resident {
                // SAFETY: `self.ptr` is still live and was made resident in `self.ctx`.
                unsafe {
                    let _ = (self.ctx.inner.lib.ze_context_evict_memory)(
                        self.ctx.inner.context,
                        self.ctx.inner.device,
                        self.ptr,
                        self.len,
                    );
                }
            }
            // SAFETY: `self.ptr` was allocated with `zeMemAllocDevice` in `self.ctx`.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_mem_free)(self.ctx.inner.context, self.ptr);
            }
        }
    }
}

/// RAII handle for a Level Zero page-locked (pinned) host USM allocation (`zeMemAllocHost`).
///
/// Eliminates the ~33.9% synchronous page-pinning overhead on H2D/D2H transfers.
pub struct PinnedHostBuffer {
    ctx: L0Context,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Pinned host USM buffer is exclusively owned and safe to move across threads.
unsafe impl Send for PinnedHostBuffer {}
// SAFETY: Shared references only expose immutable `&[u8]` views of the host allocation.
unsafe impl Sync for PinnedHostBuffer {}

impl fmt::Debug for PinnedHostBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedHostBuffer")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PinnedHostBuffer {
    /// Allocate `len` bytes of pinned host USM memory with `alignment` (power of two).
    pub fn alloc(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<Self> {
        validate_alloc_args(len, alignment)?;
        let desc = ze_host_mem_alloc_desc_t {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `ctx.inner.context` is live; `len > 0` and `alignment` is a power of two.
        let rc = unsafe {
            (ctx.inner.lib.ze_mem_alloc_host)(
                ctx.inner.context,
                &raw const desc,
                len,
                alignment,
                &raw mut raw,
            )
        };
        ze_check("zeMemAllocHost", rc)?;
        if raw.is_null() {
            return Err(L0Error::InvalidArgument(
                "zeMemAllocHost succeeded but returned a null pointer".into(),
            ));
        }
        Ok(Self {
            ctx: ctx.clone(),
            ptr: raw.cast::<u8>(),
            len,
        })
    }

    /// Allocate `len` bytes of pinned host USM memory with 64-byte alignment.
    pub fn alloc_aligned(ctx: &L0Context, len: usize) -> L0Result<Self> {
        Self::alloc(ctx, len, DEFAULT_USM_ALIGNMENT)
    }

    /// Size of this pinned host buffer in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the pinned host buffer as an immutable byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` bytes for the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Borrow the pinned host buffer as a mutable byte slice.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is valid for `self.len` bytes with exclusive `&mut self` access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Copy `src` bytes into the start of this pinned host buffer.
    pub fn write_bytes(&mut self, src: &[u8]) -> L0Result<()> {
        if src.len() > self.len {
            return Err(L0Error::InvalidArgument(format!(
                "write_bytes length {} exceeds buffer length {}",
                src.len(),
                self.len
            )));
        }
        self.as_bytes_mut()[..src.len()].copy_from_slice(src);
        Ok(())
    }

    #[inline]
    pub(crate) fn as_void_ptr(&self) -> *const c_void {
        self.ptr.cast::<c_void>()
    }

    #[inline]
    pub(crate) fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.ptr.cast::<c_void>()
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated with `zeMemAllocHost` in `self.ctx`.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_mem_free)(
                    self.ctx.inner.context,
                    self.ptr.cast::<c_void>(),
                );
            }
        }
    }
}

/// Sub-allocation handle inside a [`DeviceArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaAlloc {
    /// Index of the backing slab inside [`DeviceArena`].
    pub slab_idx: usize,
    /// Byte offset from the start of the backing slab.
    pub offset: usize,
    /// Reserved size in bytes.
    pub size: usize,
}

/// 2-Pass Slabbed Device VRAM Arena (`<= 2 GiB` 256B-aligned resident slabs).
///
/// Pass 1 ([`DeviceArena::reserve`] / [`DeviceArena::reserve_aligned`]) packs arbitrary
/// tensor reservations into `<= max_slab_bytes` slabs offline with zero driver calls.
/// Pass 2 ([`DeviceArena::materialize`]) allocates each slab via `zeMemAllocDevice` and
/// pins it via `zeContextMakeMemoryResident`.
pub struct DeviceArena {
    max_slab_bytes: usize,
    slab_sizes: Vec<usize>,
    slabs: Vec<DeviceBuffer>,
}

impl Default for DeviceArena {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DeviceArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceArena")
            .field("max_slab_bytes", &self.max_slab_bytes)
            .field("slab_count", &self.slab_sizes.len())
            .field("materialized_slabs", &self.slabs.len())
            .field("total_reserved_bytes", &self.total_reserved_bytes())
            .finish_non_exhaustive()
    }
}

impl DeviceArena {
    /// Create a new 2-pass arena using [`DEFAULT_MAX_SLAB_BYTES`] (`2 GiB`).
    pub fn new() -> Self {
        Self {
            max_slab_bytes: DEFAULT_MAX_SLAB_BYTES,
            slab_sizes: Vec::new(),
            slabs: Vec::new(),
        }
    }

    /// Create a new 2-pass arena capped to `min(2 GiB, device.max_mem_alloc_size)`.
    pub fn for_device(ctx: &L0Context) -> Self {
        let dev_max = usize::try_from(ctx.device_info().max_mem_alloc_size).unwrap_or(usize::MAX);
        let cap = if dev_max >= DEFAULT_ARENA_ALIGNMENT {
            DEFAULT_MAX_SLAB_BYTES.min(dev_max)
        } else {
            DEFAULT_MAX_SLAB_BYTES
        };
        Self {
            max_slab_bytes: cap,
            slab_sizes: Vec::new(),
            slabs: Vec::new(),
        }
    }

    /// Create a new 2-pass arena with an explicit slab byte ceiling (`>= 256`).
    pub fn with_max_slab_bytes(max_slab_bytes: usize) -> L0Result<Self> {
        if max_slab_bytes < DEFAULT_ARENA_ALIGNMENT {
            return Err(L0Error::InvalidArgument(format!(
                "max_slab_bytes ({max_slab_bytes}) must be >= {DEFAULT_ARENA_ALIGNMENT}"
            )));
        }
        Ok(Self {
            max_slab_bytes,
            slab_sizes: Vec::new(),
            slabs: Vec::new(),
        })
    }

    /// Pass 1: reserve `bytes` with [`DEFAULT_ARENA_ALIGNMENT`] (256B) alignment.
    pub fn reserve(&mut self, bytes: usize) -> L0Result<ArenaAlloc> {
        self.reserve_aligned(bytes, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Pass 1: reserve `bytes` with `max(align, 256)` alignment (must be power of two).
    pub fn reserve_aligned(&mut self, bytes: usize, align: usize) -> L0Result<ArenaAlloc> {
        if !self.slabs.is_empty() {
            return Err(L0Error::InvalidArgument(
                "cannot reserve into an already materialized DeviceArena".into(),
            ));
        }
        validate_alloc_args(bytes, align)?;
        let eff_align = align.max(DEFAULT_ARENA_ALIGNMENT);
        let aligned_size = align_up(bytes, DEFAULT_ARENA_ALIGNMENT)?;
        if aligned_size > self.max_slab_bytes {
            return Err(L0Error::InvalidArgument(format!(
                "reservation ({aligned_size} B) exceeds max_slab_bytes ({})",
                self.max_slab_bytes
            )));
        }

        let need_new_slab = match self.slab_sizes.last().copied() {
            None => true,
            Some(cur) => {
                let aligned_off = align_up(cur, eff_align)?;
                aligned_off
                    .checked_add(aligned_size)
                    .is_none_or(|end| end > self.max_slab_bytes)
            }
        };
        if need_new_slab {
            self.slab_sizes.push(0);
        }

        let slab_idx = self.slab_sizes.len() - 1;
        let offset = align_up(self.slab_sizes[slab_idx], eff_align)?;
        self.slab_sizes[slab_idx] = offset + aligned_size;
        Ok(ArenaAlloc {
            slab_idx,
            offset,
            size: bytes,
        })
    }

    /// Pass 2: allocate all reserved slabs on the GPU and make them memory-resident.
    pub fn materialize(&mut self, ctx: &L0Context) -> L0Result<()> {
        if !self.slabs.is_empty() {
            return Err(L0Error::InvalidArgument(
                "DeviceArena is already materialized".into(),
            ));
        }
        let mut slabs = Vec::with_capacity(self.slab_sizes.len());
        for &sz in &self.slab_sizes {
            let buf = DeviceBuffer::alloc(ctx, sz, DEFAULT_ARENA_ALIGNMENT)?;
            buf.make_resident()?;
            slabs.push(buf);
        }
        self.slabs = slabs;
        Ok(())
    }

    /// Number of slabs reserved (or allocated).
    #[inline]
    pub fn slab_count(&self) -> usize {
        self.slab_sizes.len()
    }

    /// Total bytes reserved across all slabs (Pass 1).
    pub fn total_reserved_bytes(&self) -> usize {
        self.slab_sizes.iter().sum()
    }

    /// Total bytes currently materialized in GPU VRAM (Pass 2).
    pub fn total_allocated_bytes(&self) -> usize {
        self.slabs.iter().map(DeviceBuffer::len).sum()
    }

    /// Resolve a sub-allocation handle to its absolute 64-bit GPU USM virtual address.
    pub fn device_addr(&self, alloc: ArenaAlloc) -> L0Result<u64> {
        let slab = self.slab(alloc.slab_idx)?;
        let end = alloc
            .offset
            .checked_add(alloc.size)
            .ok_or_else(|| L0Error::InvalidArgument("arena offset overflow".into()))?;
        if end > slab.len() {
            return Err(L0Error::InvalidArgument(format!(
                "arena slice [{}, {end}) exceeds slab {} length {}",
                alloc.offset,
                alloc.slab_idx,
                slab.len()
            )));
        }
        Ok(slab.device_addr() + alloc.offset as u64)
    }

    /// Borrow an allocated slab by index.
    pub fn slab(&self, slab_idx: usize) -> L0Result<&DeviceBuffer> {
        self.slabs.get(slab_idx).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "slab index {slab_idx} out of bounds (materialized={})",
                self.slabs.len()
            ))
        })
    }

    /// Mutably borrow an allocated slab by index.
    pub fn slab_mut(&mut self, slab_idx: usize) -> L0Result<&mut DeviceBuffer> {
        let len = self.slabs.len();
        self.slabs.get_mut(slab_idx).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "slab index {slab_idx} out of bounds (materialized={len})"
            ))
        })
    }

    /// Apply `f` mutably to every materialized slab in index order.
    pub fn for_each_slab_mut<F>(&mut self, mut f: F) -> L0Result<()>
    where
        F: FnMut(&mut DeviceBuffer) -> L0Result<()>,
    {
        for slab in &mut self.slabs {
            f(slab)?;
        }
        Ok(())
    }

    /// Evict and free all materialized slabs and clear all Pass 1 reservations.
    pub fn reset(&mut self) {
        self.slabs.clear();
        self.slab_sizes.clear();
    }
}

/// Pool of preallocated page-locked [`PinnedHostBuffer`] slots for double-buffered
/// async H2D uploads over the dedicated BCS copy engine.
pub struct PinnedHostPool {
    alignment: usize,
    slots: Vec<PinnedHostBuffer>,
}

impl fmt::Debug for PinnedHostPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedHostPool")
            .field("alignment", &self.alignment)
            .field("num_slots", &self.slots.len())
            .field("total_bytes", &self.total_bytes())
            .finish_non_exhaustive()
    }
}

impl PinnedHostPool {
    /// Allocate `num_slots` pinned host buffers of `slot_bytes` bytes each.
    pub fn new(
        ctx: &L0Context,
        num_slots: usize,
        slot_bytes: usize,
        alignment: usize,
    ) -> L0Result<Self> {
        if num_slots == 0 {
            return Err(L0Error::InvalidArgument(
                "PinnedHostPool num_slots must be > 0".into(),
            ));
        }
        validate_alloc_args(slot_bytes, alignment)?;
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(PinnedHostBuffer::alloc(ctx, slot_bytes, alignment)?);
        }
        Ok(Self { alignment, slots })
    }

    /// Allocate `num_slots` pinned host buffers with 256-byte alignment.
    pub fn with_default_alignment(
        ctx: &L0Context,
        num_slots: usize,
        slot_bytes: usize,
    ) -> L0Result<Self> {
        Self::new(ctx, num_slots, slot_bytes, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Number of staging slots in this pool.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Total pinned host bytes across all slots.
    pub fn total_bytes(&self) -> usize {
        self.slots.iter().map(PinnedHostBuffer::len).sum()
    }

    /// Borrow staging slot `idx`.
    pub fn slot(&self, idx: usize) -> L0Result<&PinnedHostBuffer> {
        self.slots.get(idx).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "pinned pool slot {idx} out of bounds (num_slots={})",
                self.slots.len()
            ))
        })
    }

    /// Mutably borrow staging slot `idx`.
    pub fn slot_mut(&mut self, idx: usize) -> L0Result<&mut PinnedHostBuffer> {
        let len = self.slots.len();
        self.slots.get_mut(idx).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "pinned pool slot {idx} out of bounds (num_slots={len})"
            ))
        })
    }

    /// Borrow all slots as an immutable slice.
    #[inline]
    pub fn slots(&self) -> &[PinnedHostBuffer] {
        &self.slots
    }

    /// Borrow all slots as a mutable slice (enables `split_at_mut` for double buffering).
    #[inline]
    pub fn slots_mut(&mut self) -> &mut [PinnedHostBuffer] {
        &mut self.slots
    }
}

fn align_up(value: usize, align: usize) -> L0Result<usize> {
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| L0Error::InvalidArgument("alignment size overflow".into()))
}

fn validate_alloc_args(len: usize, alignment: usize) -> L0Result<()> {
    if len == 0 {
        return Err(L0Error::InvalidArgument(
            "allocation size must be > 0".into(),
        ));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(L0Error::InvalidArgument(format!(
            "alignment {alignment} must be a non-zero power of two"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_size_and_non_power_of_two_alignment() {
        assert!(validate_alloc_args(0, 64).is_err());
        assert!(validate_alloc_args(64, 0).is_err());
        assert!(validate_alloc_args(64, 48).is_err());
        assert!(validate_alloc_args(64, 64).is_ok());
    }

    #[test]
    fn device_arena_packs_256b_aligned_and_splits_slabs() {
        let mut arena = DeviceArena::with_max_slab_bytes(1024).expect("arena");
        let a = arena.reserve(100).expect("a");
        assert_eq!(
            a,
            ArenaAlloc {
                slab_idx: 0,
                offset: 0,
                size: 100
            }
        );
        let b = arena.reserve(300).expect("b");
        assert_eq!(
            b,
            ArenaAlloc {
                slab_idx: 0,
                offset: 256,
                size: 300
            }
        );
        // 256 + 512 = 768 used in slab 0; 300 -> 512 needs 1280 > 1024 -> slab 1
        let c = arena.reserve(300).expect("c");
        assert_eq!(
            c,
            ArenaAlloc {
                slab_idx: 1,
                offset: 0,
                size: 300
            }
        );
        assert_eq!(arena.slab_count(), 2);
        assert_eq!(arena.total_reserved_bytes(), 768 + 512);
        // Oversized reservation fails cleanly.
        assert!(arena.reserve(1025).is_err());
    }
}
