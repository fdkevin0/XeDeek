//! Unforgeable, typed, bounds-checked GPU device buffer view handles.
//!
//! [`DevBufRef`] and [`DevBufMut`] carry a 64-bit USM device address, element count,
//! ownership/generation tag ([`ArenaId`]), and borrow lifetime `'a` tied to the owning
//! [`crate::DeviceBuffer`], [`crate::DeviceArena`], or [`SyntheticDeviceRegion`].
//!
//! - [`DevBufRef<'a, T>`](DevBufRef) is `Copy` (shared read-only view).
//! - [`DevBufMut<'a, T>`](DevBufMut) is intentionally **non-`Copy` and non-`Clone`** so safe Rust
//!   cannot alias two mutable GPU views of the same memory; callers obtain disjoint mutable views
//!   through [`DevBufMut::split_at_mut`] / [`DevBufMut::into_split_at_mut`].
//! - [`TypedArenaSlice<T>`] pairs a Pass-1 [`ArenaAlloc`] with its owning [`ArenaId`] so
//!   [`crate::DeviceArena::resolve_ref`] and [`crate::DeviceArena::resolve_mut`] reject
//!   cross-arena handles and stale handles after [`crate::DeviceArena::reset`].

use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use super::ArenaAlloc;
use crate::error::{L0Error, L0Result};

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

/// Unique, monotonically increasing ownership and generation identifier for a
/// [`crate::DeviceArena`], [`crate::DeviceBuffer`], or [`SyntheticDeviceRegion`].
///
/// Calling [`crate::DeviceArena::reset`] rotates the arena's [`ArenaId`], causing any
/// [`TypedArenaSlice`] captured before the reset to fail resolution with
/// [`L0Error::InvalidArgument`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaId(NonZeroU64);

impl ArenaId {
    /// Allocate the next globally unique non-zero [`ArenaId`].
    pub(crate) fn next() -> Self {
        loop {
            let raw = NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed);
            if let Some(nz) = NonZeroU64::new(raw) {
                return Self(nz);
            }
        }
    }

    /// Return the underlying non-zero numeric identifier.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ArenaId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "arena#{}", self.0)
    }
}

/// Validate element size, address non-nullness, alignment, and byte-span arithmetic for a typed
/// device view of `len_elems` elements of `T` starting at `addr`.
pub(crate) fn validate_typed_view<T>(addr: u64, len_elems: usize) -> L0Result<usize> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 {
        return Err(L0Error::InvalidArgument(
            "typed device buffer views do not support zero-sized element types".into(),
        ));
    }
    if addr == 0 {
        return Err(L0Error::InvalidArgument(
            "typed device buffer view base address must be non-zero".into(),
        ));
    }
    let elem_align = std::mem::align_of::<T>() as u64;
    if !addr.is_multiple_of(elem_align) {
        return Err(L0Error::InvalidArgument(format!(
            "typed device buffer address 0x{addr:x} is not aligned to {elem_align} bytes for `{}`",
            std::any::type_name::<T>()
        )));
    }
    let byte_len = len_elems.checked_mul(elem_size).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer byte length overflow ({len_elems} * {elem_size})"
        ))
    })?;
    let byte_len_u64 = u64::try_from(byte_len).map_err(|_| {
        L0Error::InvalidArgument("typed device buffer byte length exceeds u64".into())
    })?;
    if addr.checked_add(byte_len_u64).is_none() {
        return Err(L0Error::InvalidArgument(format!(
            "typed device buffer address range overflow (0x{addr:x} + {byte_len})"
        )));
    }
    Ok(byte_len)
}

/// Validate a sub-range `[offset..offset + len)` within `total_elems` and compute the shifted address.
fn checked_subrange_addr<T>(
    base_addr: u64,
    total_elems: usize,
    offset: usize,
    len: usize,
) -> L0Result<u64> {
    let end = offset.checked_add(len).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer subslice overflow: offset={offset}, len={len}"
        ))
    })?;
    if end > total_elems {
        return Err(L0Error::InvalidArgument(format!(
            "typed device buffer subslice [{offset}..{end}) exceeds length {total_elems}"
        )));
    }
    let elem_size = std::mem::size_of::<T>();
    let byte_offset = offset.checked_mul(elem_size).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer offset overflow ({offset} * {elem_size})"
        ))
    })?;
    let byte_offset_u64 = u64::try_from(byte_offset)
        .map_err(|_| L0Error::InvalidArgument("typed device buffer offset exceeds u64".into()))?;
    base_addr.checked_add(byte_offset_u64).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer address overflow (0x{base_addr:x} + {byte_offset})"
        ))
    })
}

/// Validate framing an entire raw byte region `[base_addr, base_addr + total_bytes)` as `&[T]`.
pub(crate) fn full_region_elem_count<T>(base_addr: u64, total_bytes: usize) -> L0Result<usize> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 {
        return Err(L0Error::InvalidArgument(
            "typed device buffer views do not support zero-sized element types".into(),
        ));
    }
    if !total_bytes.is_multiple_of(elem_size) {
        return Err(L0Error::InvalidArgument(format!(
            "buffer size {total_bytes} bytes is not a multiple of element size {elem_size} for `{}`",
            std::any::type_name::<T>()
        )));
    }
    let len_elems = total_bytes / elem_size;
    let _ = validate_typed_view::<T>(base_addr, len_elems)?;
    Ok(len_elems)
}

/// Validate framing a byte-offset sub-region `[byte_offset..byte_offset + len_elems * size_of::<T>())`.
pub(crate) fn sub_region_addr<T>(
    base_addr: u64,
    total_bytes: usize,
    byte_offset: usize,
    len_elems: usize,
) -> L0Result<u64> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 {
        return Err(L0Error::InvalidArgument(
            "typed device buffer views do not support zero-sized element types".into(),
        ));
    }
    let byte_len = len_elems.checked_mul(elem_size).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer byte length overflow ({len_elems} * {elem_size})"
        ))
    })?;
    let end_bytes = byte_offset.checked_add(byte_len).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer byte range overflow ({byte_offset} + {byte_len})"
        ))
    })?;
    if end_bytes > total_bytes {
        return Err(L0Error::InvalidArgument(format!(
            "typed device buffer byte range [{byte_offset}..{end_bytes}) exceeds region length {total_bytes}"
        )));
    }
    let byte_offset_u64 = u64::try_from(byte_offset)
        .map_err(|_| L0Error::InvalidArgument("byte offset exceeds u64".into()))?;
    let addr = base_addr.checked_add(byte_offset_u64).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer address overflow (0x{base_addr:x} + {byte_offset})"
        ))
    })?;
    let _ = validate_typed_view::<T>(addr, len_elems)?;
    Ok(addr)
}

/// Read-only, bounds-checked, typed view over a GPU device USM buffer (`Copy`).
///
/// Bound to lifetime `'a` of the owning [`crate::DeviceBuffer`], [`crate::DeviceArena`], or
/// [`SyntheticDeviceRegion`] and tagged with its [`ArenaId`].
///
/// ```
/// use xedeek_l0::SyntheticDeviceRegion;
///
/// let region = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let view = region.as_typed_ref::<f32>().unwrap();
/// let alias = view; // DevBufRef is Copy
/// assert_eq!(view.len(), 16);
/// assert_eq!(alias.byte_len(), 64);
/// let tail = view.offset(4).unwrap();
/// assert_eq!(tail.device_addr(), 0x1000_0010);
/// assert_eq!(tail.len(), 12);
/// ```
pub struct DevBufRef<'a, T> {
    addr: u64,
    len_elems: usize,
    arena_id: ArenaId,
    synthetic: bool,
    _marker: PhantomData<&'a T>,
}

impl<T> Clone for DevBufRef<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for DevBufRef<'_, T> {}

impl<T> PartialEq for DevBufRef<'_, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.addr == other.addr
            && self.len_elems == other.len_elems
            && self.arena_id == other.arena_id
            && self.synthetic == other.synthetic
    }
}

impl<T> Eq for DevBufRef<'_, T> {}

impl<T> fmt::Debug for DevBufRef<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DevBufRef")
            .field("type", &std::any::type_name::<T>())
            .field("addr", &format_args!("0x{:x}", self.addr))
            .field("len_elems", &self.len_elems)
            .field("arena_id", &self.arena_id)
            .finish()
    }
}

impl<'a, T> DevBufRef<'a, T> {
    pub(crate) fn new_checked(
        addr: u64,
        len_elems: usize,
        arena_id: ArenaId,
        synthetic: bool,
    ) -> L0Result<Self> {
        let _ = validate_typed_view::<T>(addr, len_elems)?;
        Ok(Self {
            addr,
            len_elems,
            arena_id,
            synthetic,
            _marker: PhantomData,
        })
    }

    /// Returns `true` if this view originates from an offline synthetic backing rather than live
    /// GPU USM memory.
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        self.synthetic
    }

    /// Number of `T` elements covered by this view.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len_elems
    }

    /// Byte length (`self.len() * size_of::<T>()`) covered by this view.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len_elems * std::mem::size_of::<T>()
    }

    /// Returns `true` if this view covers zero elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len_elems == 0
    }

    /// Ownership/generation identifier of the backing buffer or arena.
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Escape hatch returning the raw 64-bit GPU USM virtual address for kernel `LaunchArgs`
    /// during incremental migration away from untyped `u64` pointers.
    #[inline]
    pub const fn device_addr(&self) -> u64 {
        self.addr
    }

    /// Exclusive end GPU virtual address (`device_addr() + byte_len() as u64`).
    #[inline]
    pub const fn end_addr(&self) -> u64 {
        self.addr + (self.byte_len() as u64)
    }

    /// Return a bounds-checked sub-view covering `[offset..offset + len)`.
    pub fn subslice(&self, offset: usize, len: usize) -> L0Result<Self> {
        let new_addr = checked_subrange_addr::<T>(self.addr, self.len_elems, offset, len)?;
        Ok(Self {
            addr: new_addr,
            len_elems: len,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        })
    }

    /// Return a bounds-checked tail sub-view starting `elems` elements from the beginning.
    pub fn offset(&self, elems: usize) -> L0Result<Self> {
        if elems > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer offset {elems} exceeds length {}",
                self.len_elems
            )));
        }
        self.subslice(elems, self.len_elems - elems)
    }

    /// Split this read-only view into `[0..mid)` and `[mid..len())`.
    pub fn split_at(&self, mid: usize) -> L0Result<(Self, Self)> {
        if mid > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer split_at({mid}) exceeds length {}",
                self.len_elems
            )));
        }
        let left = self.subslice(0, mid)?;
        let right = self.subslice(mid, self.len_elems - mid)?;
        Ok((left, right))
    }

    /// Reinterpret this read-only typed view as a byte view (`DevBufRef<'a, u8>`).
    #[inline]
    pub const fn cast_bytes(&self) -> DevBufRef<'a, u8> {
        DevBufRef {
            addr: self.addr,
            len_elems: self.byte_len(),
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        }
    }
}

/// Exclusive, mutable, bounds-checked, typed view over a GPU device USM buffer.
///
/// Intentionally **non-`Copy` and non-`Clone`** so safe Rust statically prevents aliased mutable
/// views of the same GPU memory. Use [`Self::reborrow`] for sequential launches, [`Self::as_ref`]
/// for temporary read-only access, and [`Self::split_at_mut`] / [`Self::into_split_at_mut`] for
/// provably disjoint mutable sub-views.
///
/// # Anti-aliasing guarantee
///
/// Attempting to copy-alias a `DevBufMut` fails to compile:
///
/// ```compile_fail
/// use xedeek_l0::SyntheticDeviceRegion;
///
/// let mut region = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let mut view = region.as_typed_mut::<f32>().unwrap();
/// let moved = view;
/// // ERROR: use of moved value `view` (DevBufMut is not Copy)
/// let _ = (view.device_addr(), moved.device_addr());
/// ```
///
/// Holding an overlapping read-only [`DevBufRef`] via [`DevBufMut::as_ref`] while reborrowing
/// mutably also fails to compile:
///
/// ```compile_fail
/// use xedeek_l0::SyntheticDeviceRegion;
///
/// let mut region = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let mut view = region.as_typed_mut::<f32>().unwrap();
/// let ro = view.as_ref();
/// let rw = view.reborrow();
/// let _ = (ro.device_addr(), rw.device_addr());
/// ```
///
/// Disjoint mutable views are obtained safely via [`DevBufMut::split_at_mut`]:
///
/// ```
/// use xedeek_l0::SyntheticDeviceRegion;
///
/// let mut region = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let mut view = region.as_typed_mut::<f32>().unwrap();
/// let (left, right) = view.split_at_mut(6).unwrap();
/// assert_eq!(left.len(), 6);
/// assert_eq!(right.len(), 10);
/// assert_eq!(left.end_addr(), right.device_addr());
/// ```
pub struct DevBufMut<'a, T> {
    addr: u64,
    len_elems: usize,
    arena_id: ArenaId,
    synthetic: bool,
    _marker: PhantomData<&'a mut T>,
}

impl<T> PartialEq for DevBufMut<'_, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.addr == other.addr
            && self.len_elems == other.len_elems
            && self.arena_id == other.arena_id
            && self.synthetic == other.synthetic
    }
}

impl<T> Eq for DevBufMut<'_, T> {}

impl<T> fmt::Debug for DevBufMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DevBufMut")
            .field("type", &std::any::type_name::<T>())
            .field("addr", &format_args!("0x{:x}", self.addr))
            .field("len_elems", &self.len_elems)
            .field("arena_id", &self.arena_id)
            .finish()
    }
}

impl<'a, T> DevBufMut<'a, T> {
    pub(crate) fn new_checked(
        addr: u64,
        len_elems: usize,
        arena_id: ArenaId,
        synthetic: bool,
    ) -> L0Result<Self> {
        let _ = validate_typed_view::<T>(addr, len_elems)?;
        Ok(Self {
            addr,
            len_elems,
            arena_id,
            synthetic,
            _marker: PhantomData,
        })
    }

    /// Returns `true` if this view originates from an offline synthetic backing rather than live
    /// GPU USM memory.
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        self.synthetic
    }

    /// Number of `T` elements covered by this mutable view.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len_elems
    }

    /// Byte length (`self.len() * size_of::<T>()`) covered by this mutable view.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len_elems * std::mem::size_of::<T>()
    }

    /// Returns `true` if this view covers zero elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len_elems == 0
    }

    /// Ownership/generation identifier of the backing buffer or arena.
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Escape hatch returning the raw 64-bit GPU USM virtual address for kernel `LaunchArgs`
    /// during incremental migration away from untyped `u64` pointers.
    #[inline]
    pub const fn device_addr(&self) -> u64 {
        self.addr
    }

    /// Exclusive end GPU virtual address (`device_addr() + byte_len() as u64`).
    #[inline]
    pub const fn end_addr(&self) -> u64 {
        self.addr + (self.byte_len() as u64)
    }

    /// Downgrade `&self` to a read-only [`DevBufRef`] tied to this borrow's lifetime.
    #[inline]
    pub const fn as_ref(&self) -> DevBufRef<'_, T> {
        DevBufRef {
            addr: self.addr,
            len_elems: self.len_elems,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        }
    }

    /// Consume `self` and convert into a read-only [`DevBufRef<'a, T>`](DevBufRef) with the
    /// original lifetime `'a`.
    #[inline]
    pub const fn into_ref(self) -> DevBufRef<'a, T> {
        DevBufRef {
            addr: self.addr,
            len_elems: self.len_elems,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        }
    }

    /// Reborrow `&mut self` as a shorter-lived [`DevBufMut`] so sequential kernel launches can
    /// accept `DevBufMut` by value without moving the caller's view.
    #[inline]
    pub fn reborrow(&mut self) -> DevBufMut<'_, T> {
        DevBufMut {
            addr: self.addr,
            len_elems: self.len_elems,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        }
    }

    /// Reborrow a bounds-checked mutable sub-view covering `[offset..offset + len)`.
    pub fn subslice(&mut self, offset: usize, len: usize) -> L0Result<DevBufMut<'_, T>> {
        let new_addr = checked_subrange_addr::<T>(self.addr, self.len_elems, offset, len)?;
        Ok(DevBufMut {
            addr: new_addr,
            len_elems: len,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        })
    }

    /// Consume `self` and return a bounds-checked mutable sub-view preserving lifetime `'a`.
    pub fn into_subslice(self, offset: usize, len: usize) -> L0Result<Self> {
        let new_addr = checked_subrange_addr::<T>(self.addr, self.len_elems, offset, len)?;
        Ok(Self {
            addr: new_addr,
            len_elems: len,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        })
    }

    /// Reborrow a bounds-checked mutable tail sub-view starting `elems` elements from the beginning.
    pub fn offset(&mut self, elems: usize) -> L0Result<DevBufMut<'_, T>> {
        if elems > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer offset {elems} exceeds length {}",
                self.len_elems
            )));
        }
        let rem = self.len_elems - elems;
        self.subslice(elems, rem)
    }

    /// Consume `self` and return a bounds-checked mutable tail sub-view preserving lifetime `'a`.
    pub fn into_offset(self, elems: usize) -> L0Result<Self> {
        if elems > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer offset {elems} exceeds length {}",
                self.len_elems
            )));
        }
        let rem = self.len_elems - elems;
        self.into_subslice(elems, rem)
    }

    /// Split `&mut self` into two strictly disjoint mutable views `[0..mid)` and `[mid..len())`.
    ///
    /// On error (`mid > self.len()`), `self` remains intact.
    pub fn split_at_mut(&mut self, mid: usize) -> L0Result<(DevBufMut<'_, T>, DevBufMut<'_, T>)> {
        if mid > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer split_at_mut({mid}) exceeds length {}",
                self.len_elems
            )));
        }
        let right_addr =
            checked_subrange_addr::<T>(self.addr, self.len_elems, mid, self.len_elems - mid)?;
        let left = DevBufMut {
            addr: self.addr,
            len_elems: mid,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        };
        let right = DevBufMut {
            addr: right_addr,
            len_elems: self.len_elems - mid,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        };
        Ok((left, right))
    }

    /// Consume `self` and split into two strictly disjoint mutable views preserving lifetime `'a`.
    pub fn into_split_at_mut(self, mid: usize) -> L0Result<(Self, Self)> {
        if mid > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed device buffer into_split_at_mut({mid}) exceeds length {}",
                self.len_elems
            )));
        }
        let right_addr =
            checked_subrange_addr::<T>(self.addr, self.len_elems, mid, self.len_elems - mid)?;
        let left = Self {
            addr: self.addr,
            len_elems: mid,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        };
        let right = Self {
            addr: right_addr,
            len_elems: self.len_elems - mid,
            arena_id: self.arena_id,
            synthetic: self.synthetic,
            _marker: PhantomData,
        };
        Ok((left, right))
    }
}

/// Owned, typed sub-allocation handle inside a [`crate::DeviceArena`].
///
/// Created during Pass 1 via [`crate::DeviceArena::reserve_typed`] or
/// [`crate::DeviceArena::reserve_typed_aligned`] and resolved into a borrowed
/// [`DevBufRef`] or [`DevBufMut`] after materialization via [`crate::DeviceArena::resolve_ref`]
/// or [`crate::DeviceArena::resolve_mut`]. Carries the arena's [`ArenaId`] generation so handles
/// from a different arena or from before [`crate::DeviceArena::reset`] are rejected.
pub struct TypedArenaSlice<T> {
    alloc: ArenaAlloc,
    arena_id: ArenaId,
    len_elems: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for TypedArenaSlice<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TypedArenaSlice<T> {}

impl<T> PartialEq for TypedArenaSlice<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.alloc == other.alloc
            && self.arena_id == other.arena_id
            && self.len_elems == other.len_elems
    }
}

impl<T> Eq for TypedArenaSlice<T> {}

impl<T> fmt::Debug for TypedArenaSlice<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedArenaSlice")
            .field("type", &std::any::type_name::<T>())
            .field("alloc", &self.alloc)
            .field("arena_id", &self.arena_id)
            .field("len_elems", &self.len_elems)
            .finish()
    }
}

impl<T> TypedArenaSlice<T> {
    #[inline]
    pub(crate) const fn new(alloc: ArenaAlloc, arena_id: ArenaId, len_elems: usize) -> Self {
        Self {
            alloc,
            arena_id,
            len_elems,
            _marker: PhantomData,
        }
    }

    /// Underlying raw [`ArenaAlloc`] slab offset and byte length.
    #[inline]
    pub const fn alloc(&self) -> ArenaAlloc {
        self.alloc
    }

    /// [`ArenaId`] of the owning [`crate::DeviceArena`] generation at reservation time.
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Number of `T` elements reserved by this slice.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len_elems
    }

    /// Exact byte length (`len() * size_of::<T>()`) of the typed elements.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.len_elems * std::mem::size_of::<T>()
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len_elems == 0
    }

    /// Derive a bounds-checked sub-handle covering `[offset..offset + len)` inside the same slab.
    pub fn subslice(&self, offset: usize, len: usize) -> L0Result<Self> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 {
            return Err(L0Error::InvalidArgument(
                "typed arena slices do not support zero-sized element types".into(),
            ));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "typed arena subslice overflow: offset={offset}, len={len}"
            ))
        })?;
        if end > self.len_elems {
            return Err(L0Error::InvalidArgument(format!(
                "typed arena subslice [{offset}..{end}) exceeds length {}",
                self.len_elems
            )));
        }
        let byte_off = offset.checked_mul(elem_size).ok_or_else(|| {
            L0Error::InvalidArgument("typed arena subslice byte offset overflow".into())
        })?;
        let byte_len = len.checked_mul(elem_size).ok_or_else(|| {
            L0Error::InvalidArgument("typed arena subslice byte length overflow".into())
        })?;
        let new_offset =
            self.alloc.offset.checked_add(byte_off).ok_or_else(|| {
                L0Error::InvalidArgument("typed arena slab offset overflow".into())
            })?;
        Ok(Self {
            alloc: ArenaAlloc {
                slab_idx: self.alloc.slab_idx,
                offset: new_offset,
                size: byte_len,
            },
            arena_id: self.arena_id,
            len_elems: len,
            _marker: PhantomData,
        })
    }
}

/// Offline synthetic device memory backing for CPU-only tests of [`DevBufRef`] and [`DevBufMut`].
///
/// Carries no live Level Zero pointer and cannot be passed to GPU copy/command-list APIs.
#[derive(Debug)]
pub struct SyntheticDeviceRegion {
    arena_id: ArenaId,
    base_addr: u64,
    byte_len: usize,
}

impl SyntheticDeviceRegion {
    /// Construct a validated synthetic device memory region `[base_addr, base_addr + byte_len)`.
    pub fn new(base_addr: u64, byte_len: usize) -> L0Result<Self> {
        if base_addr == 0 {
            return Err(L0Error::InvalidArgument(
                "synthetic device region base address must be non-zero".into(),
            ));
        }
        if byte_len == 0 {
            return Err(L0Error::InvalidArgument(
                "synthetic device region byte_len must be > 0".into(),
            ));
        }
        let len_u64 = u64::try_from(byte_len).map_err(|_| {
            L0Error::InvalidArgument("synthetic device region length exceeds u64".into())
        })?;
        if base_addr.checked_add(len_u64).is_none() {
            return Err(L0Error::InvalidArgument(format!(
                "synthetic device region address overflow (0x{base_addr:x} + {byte_len})"
            )));
        }
        Ok(Self {
            arena_id: ArenaId::next(),
            base_addr,
            byte_len,
        })
    }

    /// Current ownership/generation identifier of this synthetic region.
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena_id
    }

    /// Base synthetic 64-bit GPU virtual address.
    #[inline]
    pub const fn device_addr(&self) -> u64 {
        self.base_addr
    }

    /// Total size of this region in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Advance the region's generation tag to a fresh [`ArenaId`].
    pub fn reset(&mut self) {
        self.arena_id = ArenaId::next();
    }

    /// Borrow the entire region as a typed read-only [`DevBufRef`].
    pub fn as_typed_ref<T>(&self) -> L0Result<DevBufRef<'_, T>> {
        let len_elems = full_region_elem_count::<T>(self.base_addr, self.byte_len)?;
        DevBufRef::new_checked(self.base_addr, len_elems, self.arena_id, true)
    }

    /// Mutably borrow the entire region as an exclusive [`DevBufMut`].
    pub fn as_typed_mut<T>(&mut self) -> L0Result<DevBufMut<'_, T>> {
        let len_elems = full_region_elem_count::<T>(self.base_addr, self.byte_len)?;
        DevBufMut::new_checked(self.base_addr, len_elems, self.arena_id, true)
    }

    /// Borrow a byte-offset sub-region as a typed read-only [`DevBufRef`].
    pub fn typed_subslice_ref<T>(
        &self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'_, T>> {
        let addr = sub_region_addr::<T>(self.base_addr, self.byte_len, byte_offset, len_elems)?;
        DevBufRef::new_checked(addr, len_elems, self.arena_id, true)
    }

    /// Mutably borrow a byte-offset sub-region as an exclusive [`DevBufMut`].
    pub fn typed_subslice_mut<T>(
        &mut self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'_, T>> {
        let addr = sub_region_addr::<T>(self.base_addr, self.byte_len, byte_offset, len_elems)?;
        DevBufMut::new_checked(addr, len_elems, self.arena_id, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_ids_are_strictly_monotonic_and_unique() {
        let a = ArenaId::next();
        let b = ArenaId::next();
        let c = ArenaId::next();
        assert!(a.get() < b.get());
        assert!(b.get() < c.get());
        assert_eq!(a.to_string(), format!("arena#{}", a.get()));
    }

    #[test]
    fn validate_typed_view_rejects_zst_null_misaligned_and_overflow() {
        let id = ArenaId::next();
        assert!(DevBufRef::<()>::new_checked(0x1000, 4, id, true).is_err());
        assert!(DevBufRef::<f32>::new_checked(0, 4, id, true).is_err());
        assert!(DevBufRef::<u64>::new_checked(0x1004, 2, id, true).is_err());
        assert!(DevBufRef::<u64>::new_checked(0x1000, usize::MAX, id, true).is_err());
        assert!(DevBufRef::<u64>::new_checked(u64::MAX - 7, 2, id, true).is_err());
        let ok = DevBufRef::<u64>::new_checked(0x1008, 4, id, true).unwrap();
        assert_eq!(ok.byte_len(), 32);
        assert_eq!(ok.end_addr(), 0x1028);
    }

    #[test]
    fn checked_subrange_rejects_overflow_and_oob() {
        let id = ArenaId::next();
        let v = DevBufRef::<u32>::new_checked(0x2000, 8, id, true).unwrap();
        assert!(v.subslice(usize::MAX, 1).is_err());
        assert!(v.subslice(5, 4).is_err());
        assert!(v.offset(9).is_err());
        assert!(v.split_at(9).is_err());
        let empty = v.subslice(8, 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.device_addr(), v.end_addr());
    }
}
