//! Safe RAII USM device buffers, 2-pass `DeviceArena`, and `PinnedHostPool`.

pub mod typed_buf;

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::Mutex;

use xedeek_core::MemoryClass;

use self::typed_buf::{
    full_region_elem_count, sub_region_addr, ArenaAccess, ArenaId, DevBufMut, DevBufRef,
    TypedArenaSlice,
};
use crate::context::L0Context;
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_device_mem_alloc_desc_t, ze_host_mem_alloc_desc_t, ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
};
use crate::xe_direct::{XeBuffer, XeBufferPlacement};

/// Default 64-byte alignment matching Intel Arc LSC block load/store requirements.
pub const DEFAULT_USM_ALIGNMENT: usize = 64;
/// Default 256-byte sub-allocation alignment for [`DeviceArena`] slabs.
pub const DEFAULT_ARENA_ALIGNMENT: usize = 256;
/// Maximum slab size (`2 GiB`) for [`DeviceArena`] 2-pass VRAM packing.
pub const DEFAULT_MAX_SLAB_BYTES: usize = 2 * 1024 * 1024 * 1024;

macro_rules! impl_usm_sync_guard {
    ($ty:ident) => {
        impl $ty {
            /// Size of this allocation in bytes.
            #[inline]
            pub fn len(&self) -> usize {
                self.len
            }
            /// Returns `true` if `len() == 0`.
            #[inline]
            pub fn is_empty(&self) -> bool {
                self.len == 0
            }
            /// Returns `true` if GPU work submitted after allocation is still unsynchronized.
            pub fn has_unsynced_gpu_work(&self) -> bool {
                self.ctx.has_in_flight_work_since(self.alloc_epoch)
            }
            /// Free only if no GPU work submitted since allocation is still in flight.
            pub fn free_checked(self) -> Result<(), (Self, L0Error)> {
                if self.has_unsynced_gpu_work() {
                    let msg = concat!(stringify!($ty), "::free_checked refused: unsynced GPU work");
                    return Err((self, L0Error::InvalidArgument(msg.into())));
                }
                Ok(())
            }
            fn note_drop(&self) {
                if self.has_unsynced_gpu_work() {
                    self.ctx
                        .inner
                        .sync
                        .unsynced_buffer_drops
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    };
}
impl_usm_sync_guard!(DeviceBuffer);
impl_usm_sync_guard!(PinnedHostBuffer);

/// GPU-visible address range of a buffer tagged with its backing placement.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuSpan {
    pub(crate) addr: u64,
    pub(crate) len: usize,
    pub(crate) placement: XeBufferPlacement,
}

enum DeviceMem {
    /// Level Zero device USM pointer (`zeMemAllocDevice`).
    Ze(*mut c_void),
    /// Direct `xe.ko` buffer object bound into the context VM.
    Xe(Box<XeBuffer>),
}

/// RAII handle for a device allocation: Level Zero device USM (`zeMemAllocDevice`) or a
/// `MemoryClass`-placed `xe.ko` buffer object under the `XeDirect` backend.
///
/// Freed automatically (after evicting if resident) on `Drop`.
pub struct DeviceBuffer {
    ctx: L0Context,
    mem: DeviceMem,
    len: usize,
    arena_id: ArenaId,
    alloc_epoch: u64,
    resident: Mutex<bool>,
}

// SAFETY: Device USM allocations are owned by `DeviceBuffer` and safe to move across threads.
unsafe impl Send for DeviceBuffer {}
// SAFETY: Shared references only inspect immutable metadata/device addresses or serialize residency under `Mutex`.
unsafe impl Sync for DeviceBuffer {}

impl fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("addr", &self.device_addr())
            .field("len", &self.len)
            .field("arena_id", &self.arena_id)
            .field("resident", &self.resident)
            .finish_non_exhaustive()
    }
}

impl DeviceBuffer {
    /// Allocate `len` bytes of [`MemoryClass::L3ResidentState`] VRAM with `alignment` (power of two).
    pub fn alloc(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<Self> {
        Self::alloc_with_class(ctx, len, alignment, MemoryClass::L3ResidentState)
    }

    /// Allocate `len` bytes with `alignment` (power of two) placed per `class`.
    ///
    /// Under `XeDirect`, `class` selects DG2 placement, PAT, and `2 MiB` pages (e.g.
    /// `StreamingWeight` binds `PAT=UC` to protect L3); Level Zero exposes no such control.
    pub fn alloc_with_class(
        ctx: &L0Context,
        len: usize,
        alignment: usize,
        class: MemoryClass,
    ) -> L0Result<Self> {
        validate_alloc_args(len, alignment)?;
        let mem = match ctx.xe() {
            Some(xe) => DeviceMem::Xe(Box::new(XeBuffer::alloc_classified_aligned(
                xe.device(),
                len,
                class,
                alignment as u64,
            )?)),
            None => DeviceMem::Ze(ze_alloc_device(ctx, len, alignment)?),
        };
        Ok(Self {
            ctx: ctx.clone(),
            mem,
            len,
            arena_id: ArenaId::next(),
            alloc_epoch: ctx.submit_epoch(),
            resident: Mutex::new(false),
        })
    }

    /// Allocate `len` bytes with 64-byte LSC alignment placed per `class`.
    pub fn alloc_aligned_with_class(
        ctx: &L0Context,
        len: usize,
        class: MemoryClass,
    ) -> L0Result<Self> {
        Self::alloc_with_class(ctx, len, DEFAULT_USM_ALIGNMENT, class)
    }

    /// Allocate `len` bytes of device-local VRAM with 64-byte LSC alignment.
    pub fn alloc_aligned(ctx: &L0Context, len: usize) -> L0Result<Self> {
        Self::alloc(ctx, len, DEFAULT_USM_ALIGNMENT)
    }

    /// Pin this device allocation in GPU memory via `zeContextMakeMemoryResident`.
    ///
    /// No-op under `XeDirect`: the LR-mode VM keeps every bound BO resident.
    pub fn make_resident(&self) -> L0Result<()> {
        self.set_residency(true)
    }

    /// Evict a resident device allocation via `zeContextEvictMemory` (no-op under `XeDirect`).
    pub fn evict(&self) -> L0Result<()> {
        self.set_residency(false)
    }

    fn set_residency(&self, target: bool) -> L0Result<()> {
        let mut guard = self
            .resident
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == target {
            return Ok(());
        }
        if let DeviceMem::Ze(raw) = self.mem {
            let ze = self.ctx.ze()?;
            let (api, f) = if target {
                (
                    "zeContextMakeMemoryResident",
                    ze.lib.ze_context_make_memory_resident,
                )
            } else {
                ("zeContextEvictMemory", ze.lib.ze_context_evict_memory)
            };
            // SAFETY: `raw` is a live device USM allocation of `self.len` bytes in `self.ctx`.
            ze_check(api, unsafe { f(ze.context, ze.device, raw, self.len) })?;
        }
        *guard = target;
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

    /// Unique ownership identifier assigned to this device allocation.
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Raw GPU virtual address as `u64` (useful for kernel pointer arguments).
    #[inline]
    pub fn device_addr(&self) -> u64 {
        match &self.mem {
            DeviceMem::Ze(raw) => *raw as u64,
            DeviceMem::Xe(bo) => bo.gpu_va(),
        }
    }

    pub(crate) fn span(&self) -> GpuSpan {
        GpuSpan {
            addr: self.device_addr(),
            len: self.len,
            placement: match &self.mem {
                DeviceMem::Ze(_) => XeBufferPlacement::Vram,
                DeviceMem::Xe(bo) => bo.placement(),
            },
        }
    }

    /// Borrow the entire device buffer as a bounds-checked read-only [`DevBufRef`].
    pub fn as_typed_ref<T>(&self) -> L0Result<DevBufRef<'_, T>> {
        let addr = self.device_addr();
        let len_elems = full_region_elem_count::<T>(addr, self.len)?;
        DevBufRef::new_checked(addr, len_elems, self.arena_id, false)
    }

    /// Mutably borrow the entire device buffer as an exclusive [`DevBufMut`].
    pub fn as_typed_mut<T>(&mut self) -> L0Result<DevBufMut<'_, T>> {
        let addr = self.device_addr();
        let len_elems = full_region_elem_count::<T>(addr, self.len)?;
        DevBufMut::new_checked(addr, len_elems, self.arena_id, false)
    }

    /// Borrow a byte-offset sub-region of this device buffer as a read-only [`DevBufRef`].
    pub fn typed_subslice_ref<T>(
        &self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'_, T>> {
        let addr = sub_region_addr::<T>(self.device_addr(), self.len, byte_offset, len_elems)?;
        DevBufRef::new_checked(addr, len_elems, self.arena_id, false)
    }

    /// Mutably borrow a byte-offset sub-region of this device buffer as an exclusive [`DevBufMut`].
    pub fn typed_subslice_mut<T>(
        &mut self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'_, T>> {
        let addr = sub_region_addr::<T>(self.device_addr(), self.len, byte_offset, len_elems)?;
        DevBufMut::new_checked(addr, len_elems, self.arena_id, false)
    }
}

fn ze_alloc_device(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<*mut c_void> {
    let ze = ctx.ze()?;
    let desc = ze_device_mem_alloc_desc_t {
        stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        p_next: ptr::null(),
        flags: 0,
        ordinal: 0,
    };
    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: `ze.context` and `ze.device` are live handles; `len > 0` and `alignment` is a power of two.
    let rc = unsafe {
        (ze.lib.ze_mem_alloc_device)(
            ze.context,
            &raw const desc,
            len,
            alignment,
            ze.device,
            &raw mut raw,
        )
    };
    check_alloc_ptr("zeMemAllocDevice", rc, raw)?;
    Ok(raw)
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        self.note_drop();
        let DeviceMem::Ze(raw) = self.mem else {
            return;
        };
        let Ok(ze) = self.ctx.ze() else {
            return;
        };
        let was_resident = *self
            .resident
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if was_resident {
            // SAFETY: `raw` is still live and was made resident in `self.ctx`.
            unsafe {
                let _ = (ze.lib.ze_context_evict_memory)(ze.context, ze.device, raw, self.len);
            }
        }
        // SAFETY: `raw` was allocated with `zeMemAllocDevice` in `self.ctx`.
        unsafe {
            let _ = (ze.lib.ze_mem_free)(ze.context, raw);
        }
    }
}

/// RAII handle for page-locked host memory: Level Zero host USM (`zeMemAllocHost`) or, under
/// `XeDirect`, a CPU-mapped coherent system BO with a GPU VA for direct BCS DMA.
///
/// Eliminates the ~33.9% synchronous page-pinning overhead on H2D/D2H transfers.
pub struct PinnedHostBuffer {
    ctx: L0Context,
    /// CPU pointer to `len` mapped bytes.
    ptr: *mut u8,
    /// Backing `xe.ko` BO under `XeDirect` (`None` = Level Zero host USM).
    xe_bo: Option<Box<XeBuffer>>,
    len: usize,
    arena_id: ArenaId,
    alloc_epoch: u64,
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
    /// Allocate `len` bytes of pinned host memory with `alignment` (power of two).
    pub fn alloc(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<Self> {
        validate_alloc_args(len, alignment)?;
        let (ptr, xe_bo) = match ctx.xe() {
            Some(xe) => {
                // SVM-bind at `gpu_va == cpu_ptr as u64` so callers passing
                // `pinned.as_bytes().as_ptr() as u64` directly to GPU kernels match Level Zero USM.
                let mut bo = XeBuffer::alloc_host_svm(xe.device(), len, alignment as u64)?;
                let cpu = bo.as_mut_slice().map(<[u8]>::as_mut_ptr).ok_or_else(|| {
                    L0Error::InvalidArgument("xe host BO is not CPU-mapped".into())
                })?;
                (cpu, Some(Box::new(bo)))
            }
            None => (ze_alloc_host(ctx, len, alignment)?, None),
        };
        Ok(Self {
            ctx: ctx.clone(),
            ptr,
            xe_bo,
            len,
            arena_id: ArenaId::next(),
            alloc_epoch: ctx.submit_epoch(),
        })
    }

    /// Allocate `len` bytes of pinned host USM memory with 64-byte alignment.
    pub fn alloc_aligned(ctx: &L0Context, len: usize) -> L0Result<Self> {
        Self::alloc(ctx, len, DEFAULT_USM_ALIGNMENT)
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

    /// Borrow this pinned host USM allocation as a bounds-checked read-only [`DevBufRef`]
    /// for kernels with `ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST` enabled.
    pub fn as_typed_ref<T>(&self) -> L0Result<DevBufRef<'_, T>> {
        let addr = self.span().addr;
        let len_elems = full_region_elem_count::<T>(addr, self.len)?;
        DevBufRef::new_checked(addr, len_elems, self.arena_id, false)
    }

    /// GPU-visible span (host USM pointer under Level Zero, bound GPU VA under `XeDirect`).
    pub(crate) fn span(&self) -> GpuSpan {
        GpuSpan {
            addr: self
                .xe_bo
                .as_deref()
                .map_or(self.ptr as u64, XeBuffer::gpu_va),
            len: self.len,
            placement: XeBufferPlacement::System,
        }
    }
}

fn ze_alloc_host(ctx: &L0Context, len: usize, alignment: usize) -> L0Result<*mut u8> {
    let ze = ctx.ze()?;
    let desc = ze_host_mem_alloc_desc_t {
        stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
        p_next: ptr::null(),
        flags: 0,
    };
    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: `ze.context` is live; `len > 0` and `alignment` is a power of two.
    let rc = unsafe {
        (ze.lib.ze_mem_alloc_host)(ze.context, &raw const desc, len, alignment, &raw mut raw)
    };
    check_alloc_ptr("zeMemAllocHost", rc, raw)?;
    Ok(raw.cast::<u8>())
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        self.note_drop();
        if self.xe_bo.is_some() {
            return;
        }
        if let Ok(ze) = self.ctx.ze() {
            // SAFETY: `self.ptr` was allocated with `zeMemAllocHost` in `self.ctx`.
            unsafe {
                let _ = (ze.lib.ze_mem_free)(ze.context, self.ptr.cast::<c_void>());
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
/// Pass 1 ([`DeviceArena::reserve`] / [`DeviceArena::reserve_aligned`] /
/// [`DeviceArena::reserve_typed`]) packs arbitrary tensor reservations into `<= max_slab_bytes`
/// slabs offline with zero driver calls.
/// Pass 2 ([`DeviceArena::materialize`]) allocates each slab via `zeMemAllocDevice` and
/// pins it via `zeContextMakeMemoryResident`.
///
/// Each arena owns a monotonic [`ArenaId`] that rotates on [`DeviceArena::reset`], so
/// [`TypedArenaSlice`] handles from another arena or from before a reset are deterministically
/// rejected by [`DeviceArena::resolve_ref`] and [`DeviceArena::resolve_mut`].
pub struct DeviceArena {
    arena_id: ArenaId,
    max_slab_bytes: usize,
    class: MemoryClass,
    slab_sizes: Vec<usize>,
    slab_classes: Vec<MemoryClass>,
    slabs: Vec<DeviceBuffer>,
    synthetic_slab_bases: Vec<u64>,
}

impl Default for DeviceArena {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DeviceArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceArena")
            .field("arena_id", &self.arena_id)
            .field("max_slab_bytes", &self.max_slab_bytes)
            .field("class", &self.class)
            .field("slab_count", &self.slab_sizes.len())
            .field("materialized_slabs", &self.slabs.len())
            .field("synthetic_slabs", &self.synthetic_slab_bases.len())
            .field("total_reserved_bytes", &self.total_reserved_bytes())
            .finish_non_exhaustive()
    }
}

impl DeviceArena {
    fn from_cap(max_slab_bytes: usize, class: MemoryClass) -> Self {
        Self {
            arena_id: ArenaId::next(),
            max_slab_bytes,
            class,
            slab_sizes: Vec::new(),
            slab_classes: Vec::new(),
            slabs: Vec::new(),
            synthetic_slab_bases: Vec::new(),
        }
    }

    /// Create a new 2-pass [`MemoryClass::L3ResidentState`] arena using [`DEFAULT_MAX_SLAB_BYTES`] (`2 GiB`).
    pub fn new() -> Self {
        Self::new_with_class(MemoryClass::L3ResidentState)
    }

    /// Create a new 2-pass arena whose slabs are placed per `class` (`2 GiB` slabs).
    pub fn new_with_class(class: MemoryClass) -> Self {
        Self::from_cap(DEFAULT_MAX_SLAB_BYTES, class)
    }

    /// Create a new 2-pass [`MemoryClass::L3ResidentState`] arena capped to
    /// `min(2 GiB, device.max_mem_alloc_size)`.
    pub fn for_device(ctx: &L0Context) -> Self {
        Self::for_device_with_class(ctx, MemoryClass::L3ResidentState)
    }

    /// Create a new 2-pass `class` arena capped to `min(2 GiB, device.max_mem_alloc_size)`.
    pub fn for_device_with_class(ctx: &L0Context, class: MemoryClass) -> Self {
        let dev_max = usize::try_from(ctx.device_info().max_mem_alloc_size).unwrap_or(usize::MAX);
        let cap = if dev_max >= DEFAULT_ARENA_ALIGNMENT {
            DEFAULT_MAX_SLAB_BYTES.min(dev_max)
        } else {
            DEFAULT_MAX_SLAB_BYTES
        };
        Self::from_cap(cap, class)
    }

    /// Create a new 2-pass arena with an explicit slab byte ceiling (`>= 256`).
    pub fn with_max_slab_bytes(max_slab_bytes: usize) -> L0Result<Self> {
        Self::with_config_and_class(max_slab_bytes, MemoryClass::L3ResidentState)
    }

    /// Create a new 2-pass arena with an explicit slab byte ceiling (`>= 256`) and slab `class`.
    pub fn with_config_and_class(max_slab_bytes: usize, class: MemoryClass) -> L0Result<Self> {
        if max_slab_bytes < DEFAULT_ARENA_ALIGNMENT {
            return Err(L0Error::InvalidArgument(format!(
                "max_slab_bytes ({max_slab_bytes}) must be >= {DEFAULT_ARENA_ALIGNMENT}"
            )));
        }
        Ok(Self::from_cap(max_slab_bytes, class))
    }

    /// Memory class used when materializing newly opened slabs.
    #[inline]
    pub const fn memory_class(&self) -> MemoryClass {
        self.class
    }

    /// Update the active [`MemoryClass`] used for subsequent Pass-1 reservations.
    #[inline]
    pub fn set_memory_class(&mut self, class: MemoryClass) {
        self.class = class;
    }

    /// Current monotonic ownership/generation identifier of this arena (rotates on [`Self::reset`]).
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Returns `true` if Pass-2 slabs have been materialized (live GPU or offline synthetic).
    #[inline]
    pub fn is_materialized(&self) -> bool {
        !self.slabs.is_empty() || !self.synthetic_slab_bases.is_empty()
    }

    /// Pass 1: reserve `bytes` with [`DEFAULT_ARENA_ALIGNMENT`] (256B) alignment.
    pub fn reserve(&mut self, bytes: usize) -> L0Result<ArenaAlloc> {
        self.reserve_aligned(bytes, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Pass 1: reserve `bytes` with `max(align, 256)` alignment (must be power of two).
    pub fn reserve_aligned(&mut self, bytes: usize, align: usize) -> L0Result<ArenaAlloc> {
        if self.is_materialized() {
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
        let target_slab = self
            .slab_sizes
            .iter()
            .zip(&self.slab_classes)
            .enumerate()
            .rev()
            .find(|(_, (&cur, &cls))| {
                cls == self.class
                    && align_up(cur, eff_align)
                        .ok()
                        .and_then(|off| off.checked_add(aligned_size))
                        .is_some_and(|end| end <= self.max_slab_bytes)
            })
            .map(|(idx, _)| idx);
        let slab_idx = target_slab.unwrap_or_else(|| {
            self.slab_sizes.push(0);
            self.slab_classes.push(self.class);
            self.slab_sizes.len() - 1
        });
        let offset = align_up(self.slab_sizes[slab_idx], eff_align)?;
        self.slab_sizes[slab_idx] = offset + aligned_size;
        Ok(ArenaAlloc {
            slab_idx,
            offset,
            size: bytes,
        })
    }

    /// Pass 1: reserve `len_elems` elements of `T` with `max(align_of::<T>(), 256)` alignment,
    /// returning a [`TypedArenaSlice<T>`] bound to this arena's current [`ArenaId`].
    pub fn reserve_typed<T>(&mut self, len_elems: usize) -> L0Result<TypedArenaSlice<T>> {
        self.reserve_typed_aligned(len_elems, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Pass 1: reserve `len_elems` elements of `T` with explicit power-of-two `align`
    /// (`max(align, align_of::<T>(), 256)`), returning a [`TypedArenaSlice<T>`].
    pub fn reserve_typed_aligned<T>(
        &mut self,
        len_elems: usize,
        align: usize,
    ) -> L0Result<TypedArenaSlice<T>> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(L0Error::InvalidArgument(
                "cannot reserve zero-sized element type in DeviceArena".into(),
            ));
        }
        if len_elems == 0 {
            return Err(L0Error::InvalidArgument(
                "typed arena reservation len_elems must be > 0".into(),
            ));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(L0Error::InvalidArgument(format!(
                "alignment {align} must be a non-zero power of two"
            )));
        }
        let bytes = len_elems.checked_mul(elem_size).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "typed arena reservation byte overflow ({len_elems} * {elem_size})"
            ))
        })?;
        let eff_align = align.max(std::mem::align_of::<T>());
        let alloc = self.reserve_aligned(bytes, eff_align)?;
        Ok(TypedArenaSlice::new(alloc, self.arena_id, len_elems))
    }

    /// Pass 2: allocate all reserved slabs on the GPU and make them memory-resident.
    pub fn materialize(&mut self, ctx: &L0Context) -> L0Result<()> {
        if self.is_materialized() {
            return Err(L0Error::InvalidArgument(
                "DeviceArena is already materialized".into(),
            ));
        }
        let mut slabs = Vec::with_capacity(self.slab_sizes.len());
        for (&sz, &cls) in self.slab_sizes.iter().zip(&self.slab_classes) {
            let buf = DeviceBuffer::alloc_with_class(ctx, sz, DEFAULT_ARENA_ALIGNMENT, cls)?;
            buf.make_resident()?;
            slabs.push(buf);
        }
        self.slabs = slabs;
        Ok(())
    }

    /// Offline Pass 2: assign synthetic 256B-aligned virtual slab bases starting at `base_addr`
    /// for CPU-only testing of [`Self::device_addr`], [`Self::resolve_ref`], and
    /// [`Self::resolve_mut`] without `libze_loader.so.1` or an Intel Arc GPU.
    ///
    /// Synthetic slabs never produce [`DeviceBuffer`] handles, so [`Self::slab`] / [`Self::slab_mut`]
    /// continue to reject GPU copy/command-list operations on an offline arena.
    pub fn materialize_synthetic(&mut self, base_addr: u64) -> L0Result<()> {
        if self.is_materialized() {
            return Err(L0Error::InvalidArgument(
                "DeviceArena is already materialized".into(),
            ));
        }
        if base_addr == 0 {
            return Err(L0Error::InvalidArgument(
                "synthetic arena base_addr must be non-zero".into(),
            ));
        }
        let align = DEFAULT_ARENA_ALIGNMENT as u64;
        if !base_addr.is_multiple_of(align) {
            return Err(L0Error::InvalidArgument(format!(
                "synthetic arena base_addr 0x{base_addr:x} must be {DEFAULT_ARENA_ALIGNMENT}-byte aligned"
            )));
        }
        let mut bases = Vec::with_capacity(self.slab_sizes.len());
        let mut cursor = base_addr;
        for &sz in &self.slab_sizes {
            let sz_u64 = u64::try_from(sz)
                .map_err(|_| L0Error::InvalidArgument("slab size exceeds u64".into()))?;
            let end = cursor.checked_add(sz_u64).ok_or_else(|| {
                L0Error::InvalidArgument(format!(
                    "synthetic arena address overflow at 0x{cursor:x} + {sz}"
                ))
            })?;
            bases.push(cursor);
            cursor = end;
        }
        self.synthetic_slab_bases = bases;
        Ok(())
    }

    /// Returns `true` if this arena was materialized synthetically for offline CPU-only testing.
    #[inline]
    pub fn is_synthetic(&self) -> bool {
        !self.synthetic_slab_bases.is_empty()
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
        let (base_addr, slab_len) = if let Some(slab) = self.slabs.get(alloc.slab_idx) {
            (slab.device_addr(), slab.len())
        } else if let Some(&base) = self.synthetic_slab_bases.get(alloc.slab_idx) {
            let len = self.slab_sizes.get(alloc.slab_idx).copied().unwrap_or(0);
            (base, len)
        } else {
            let len = self.slabs.len().max(self.synthetic_slab_bases.len());
            return Err(bounds_err(
                "slab index",
                alloc.slab_idx,
                "materialized",
                len,
            ));
        };
        let end = alloc
            .offset
            .checked_add(alloc.size)
            .ok_or_else(|| L0Error::InvalidArgument("arena offset overflow".into()))?;
        if end > slab_len {
            return Err(L0Error::InvalidArgument(format!(
                "arena slice [{}, {end}) exceeds slab {} length {slab_len}",
                alloc.offset, alloc.slab_idx
            )));
        }
        let off_u64 = u64::try_from(alloc.offset)
            .map_err(|_| L0Error::InvalidArgument("arena offset exceeds u64".into()))?;
        base_addr
            .checked_add(off_u64)
            .ok_or_else(|| L0Error::InvalidArgument("arena device address overflow".into()))
    }

    pub(crate) fn check_arena_id(&self, expected: ArenaId) -> L0Result<()> {
        if expected != self.arena_id {
            return Err(L0Error::InvalidArgument(format!(
                "handle belongs to {expected}, but DeviceArena is {} (wrong arena or stale after reset)",
                self.arena_id
            )));
        }
        Ok(())
    }

    pub(crate) fn resolve_slice_addr<T>(&self, slice: TypedArenaSlice<T>) -> L0Result<u64> {
        self.check_arena_id(slice.arena_id())?;
        if slice.byte_len() > slice.alloc().size {
            return Err(L0Error::InvalidArgument(format!(
                "TypedArenaSlice byte_len ({}) exceeds reservation size ({})",
                slice.byte_len(),
                slice.alloc().size
            )));
        }
        self.device_addr(slice.alloc())
    }

    /// Open a checked disjoint multi-slice borrow scope over this arena.
    ///
    /// Allows simultaneously borrowing read-only [`DevBufRef`] and non-overlapping mutable
    /// [`DevBufMut`] views from different reservations in the same [`DeviceArena`] while
    /// statically tying every returned view's lifetime to this `&mut DeviceArena` borrow.
    #[inline]
    pub fn disjoint_scope(&mut self) -> ArenaAccess<'_> {
        ArenaAccess::new(self)
    }

    /// Resolve a [`TypedArenaSlice<T>`] into a bounds-checked read-only [`DevBufRef<'_, T>`].
    ///
    /// Rejects handles from another arena, stale handles after [`Self::reset`], unmaterialized
    /// arenas, and misaligned or out-of-bounds slices.
    pub fn resolve_ref<T>(&self, slice: TypedArenaSlice<T>) -> L0Result<DevBufRef<'_, T>> {
        let addr = self.resolve_slice_addr(slice)?;
        DevBufRef::new_checked(addr, slice.len(), self.arena_id, self.is_synthetic())
    }

    /// Resolve a [`TypedArenaSlice<T>`] into an exclusive mutable [`DevBufMut<'_, T>`].
    ///
    /// Rejects handles from another arena, stale handles after [`Self::reset`], unmaterialized
    /// arenas, and misaligned or out-of-bounds slices.
    pub fn resolve_mut<T>(&mut self, slice: TypedArenaSlice<T>) -> L0Result<DevBufMut<'_, T>> {
        let addr = self.resolve_slice_addr(slice)?;
        DevBufMut::new_checked(addr, slice.len(), self.arena_id, self.is_synthetic())
    }

    /// Resolve a sub-range `[byte_offset..byte_offset + len_elems * size_of::<T>())` inside
    /// `alloc` into a bounds-checked read-only [`DevBufRef<'_, T>`].
    pub fn resolve_alloc_ref<T>(
        &self,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'_, T>> {
        let base_addr = self.device_addr(alloc)?;
        let addr = typed_buf::sub_region_addr::<T>(base_addr, alloc.size, byte_offset, len_elems)?;
        DevBufRef::new_checked(addr, len_elems, self.arena_id, self.is_synthetic())
    }

    /// Resolve a sub-range of `alloc` into a read-only [`DevBufRef<'_, T>`] after verifying
    /// `expected_arena` matches this arena's current [`ArenaId`].
    pub fn resolve_alloc_ref_checked<T>(
        &self,
        expected_arena: ArenaId,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'_, T>> {
        self.check_arena_id(expected_arena)?;
        self.resolve_alloc_ref(alloc, byte_offset, len_elems)
    }

    /// Resolve a sub-range `[byte_offset..byte_offset + len_elems * size_of::<T>())` inside
    /// `alloc` into an exclusive mutable [`DevBufMut<'_, T>`].
    pub fn resolve_alloc_mut<T>(
        &mut self,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'_, T>> {
        let base_addr = self.device_addr(alloc)?;
        let addr = typed_buf::sub_region_addr::<T>(base_addr, alloc.size, byte_offset, len_elems)?;
        DevBufMut::new_checked(addr, len_elems, self.arena_id, self.is_synthetic())
    }

    /// Resolve a sub-range of `alloc` into an exclusive mutable [`DevBufMut<'_, T>`] after
    /// verifying `expected_arena` matches this arena's current [`ArenaId`].
    pub fn resolve_alloc_mut_checked<T>(
        &mut self,
        expected_arena: ArenaId,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'_, T>> {
        self.check_arena_id(expected_arena)?;
        self.resolve_alloc_mut(alloc, byte_offset, len_elems)
    }

    /// Borrow an allocated slab by index.
    pub fn slab(&self, slab_idx: usize) -> L0Result<&DeviceBuffer> {
        let len = self.slabs.len();
        self.slabs
            .get(slab_idx)
            .ok_or_else(|| bounds_err("slab index", slab_idx, "materialized", len))
    }

    /// Mutably borrow an allocated slab by index.
    pub fn slab_mut(&mut self, slab_idx: usize) -> L0Result<&mut DeviceBuffer> {
        let len = self.slabs.len();
        self.slabs
            .get_mut(slab_idx)
            .ok_or_else(|| bounds_err("slab index", slab_idx, "materialized", len))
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

    /// Returns `true` if materialized slabs may still be referenced by unsynchronized GPU work.
    pub fn has_unsynced_gpu_work(&self) -> bool {
        self.slabs
            .first()
            .is_some_and(DeviceBuffer::has_unsynced_gpu_work)
    }

    /// Evict and free materialized slabs and rotate [`Self::arena_id`], failing if GPU work is unsynced.
    pub fn reset(&mut self) -> L0Result<()> {
        if self.has_unsynced_gpu_work() {
            return Err(L0Error::InvalidArgument(
                "DeviceArena::reset: unsynced GPU work".into(),
            ));
        }
        self.slabs.clear();
        self.synthetic_slab_bases.clear();
        self.slab_sizes.clear();
        self.slab_classes.clear();
        self.arena_id = ArenaId::next();
        Ok(())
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
        let slots = (0..num_slots)
            .map(|_| PinnedHostBuffer::alloc(ctx, slot_bytes, alignment))
            .collect::<L0Result<Vec<_>>>()?;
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
        let len = self.slots.len();
        self.slots
            .get(idx)
            .ok_or_else(|| bounds_err("pinned pool slot", idx, "num_slots", len))
    }

    /// Mutably borrow staging slot `idx`.
    pub fn slot_mut(&mut self, idx: usize) -> L0Result<&mut PinnedHostBuffer> {
        let len = self.slots.len();
        self.slots
            .get_mut(idx)
            .ok_or_else(|| bounds_err("pinned pool slot", idx, "num_slots", len))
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

fn check_alloc_ptr(api: &'static str, rc: u32, raw: *mut c_void) -> L0Result<()> {
    ze_check(api, rc)?;
    if raw.is_null() {
        return Err(L0Error::InvalidArgument(format!(
            "{api} succeeded but returned a null pointer"
        )));
    }
    Ok(())
}

fn bounds_err(kind: &str, idx: usize, limit_name: &str, len: usize) -> L0Error {
    L0Error::InvalidArgument(format!("{kind} {idx} out of bounds ({limit_name}={len})"))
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

    #[test]
    fn device_arena_class_defaults_to_l3_resident_state_and_survives_reset() {
        assert_eq!(
            DeviceArena::new().memory_class(),
            MemoryClass::L3ResidentState
        );
        let mut weights = DeviceArena::new_with_class(MemoryClass::StreamingWeight);
        weights.reserve(4096).expect("reserve");
        weights.reset().expect("reset");
        assert_eq!(weights.memory_class(), MemoryClass::StreamingWeight);
        let scratch = DeviceArena::with_config_and_class(1024, MemoryClass::L3ResidentScratch)
            .expect("arena");
        assert_eq!(scratch.memory_class(), MemoryClass::L3ResidentScratch);
        assert!(DeviceArena::with_config_and_class(64, MemoryClass::StreamingWeight).is_err());
    }
}
