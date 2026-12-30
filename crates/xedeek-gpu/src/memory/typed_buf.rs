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

use super::{ArenaAlloc, DeviceArena};
use crate::ensure_l0_arg;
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
            if let Some(nz) = NonZeroU64::new(NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed)) {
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

#[inline]
fn checked_elem_bytes<T>(count: usize, kind: &str) -> L0Result<(usize, usize)> {
    let elem_size = std::mem::size_of::<T>();
    ensure_l0_arg!(
        elem_size != 0,
        "{kind} do not support zero-sized element types"
    );
    let bytes = count.checked_mul(elem_size).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "{kind} byte length overflow ({count} * {elem_size})"
        ))
    })?;
    Ok((elem_size, bytes))
}

#[inline]
fn checked_addr_add(base_addr: u64, byte_offset: usize, kind: &str) -> L0Result<u64> {
    let off = u64::try_from(byte_offset)
        .map_err(|_| L0Error::InvalidArgument(format!("{kind} byte offset exceeds u64")))?;
    base_addr.checked_add(off).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "{kind} address overflow (0x{base_addr:x} + {byte_offset})"
        ))
    })
}

/// Validate `[offset..offset + len)` within `total_elems` and return `(byte_offset, byte_len)`.
fn checked_subrange_bytes<T>(
    total_elems: usize,
    offset: usize,
    len: usize,
    kind: &str,
) -> L0Result<(usize, usize)> {
    let (_, byte_len) = checked_elem_bytes::<T>(len, kind)?;
    let (_, byte_off) = checked_elem_bytes::<T>(offset, kind)?;
    let end = offset.checked_add(len).ok_or_else(|| {
        L0Error::InvalidArgument(format!("{kind} overflow: offset={offset}, len={len}"))
    })?;
    ensure_l0_arg!(
        end <= total_elems,
        "{kind} [{offset}..{end}) exceeds length {total_elems}"
    );
    Ok((byte_off, byte_len))
}

/// Validate element size, address non-nullness, alignment, and byte-span arithmetic for a typed
/// device view of `len_elems` elements of `T` starting at `addr`.
pub(crate) fn validate_typed_view<T>(addr: u64, len_elems: usize) -> L0Result<usize> {
    let (_, byte_len) = checked_elem_bytes::<T>(len_elems, "typed device buffer views")?;
    ensure_l0_arg!(
        addr != 0,
        "typed device buffer view base address must be non-zero"
    );
    let align = std::mem::align_of::<T>() as u64;
    ensure_l0_arg!(
        addr.is_multiple_of(align),
        "typed device buffer address 0x{addr:x} is not aligned to {align} bytes for `{}`",
        std::any::type_name::<T>()
    );
    let _ = checked_addr_add(addr, byte_len, "typed device buffer")?;
    Ok(byte_len)
}

/// Validate framing an entire raw byte region `[base_addr, base_addr + total_bytes)` as `&[T]`.
pub(crate) fn full_region_elem_count<T>(base_addr: u64, total_bytes: usize) -> L0Result<usize> {
    let (elem_size, _) = checked_elem_bytes::<T>(0, "typed device buffer views")?;
    ensure_l0_arg!(
        total_bytes.is_multiple_of(elem_size),
        "buffer size {total_bytes} bytes is not a multiple of element size {elem_size} for `{}`",
        std::any::type_name::<T>()
    );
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
    let (_, byte_len) = checked_elem_bytes::<T>(len_elems, "typed device buffer views")?;
    let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "typed device buffer byte range overflow ({byte_offset} + {byte_len})"
        ))
    })?;
    ensure_l0_arg!(
        end <= total_bytes,
        "typed device buffer byte range [{byte_offset}..{end}) exceeds region length {total_bytes}"
    );
    let addr = checked_addr_add(base_addr, byte_offset, "typed device buffer")?;
    let _ = validate_typed_view::<T>(addr, len_elems)?;
    Ok(addr)
}

/// Internal validated view metadata shared by [`DevBufRef`] and [`DevBufMut`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct BufMeta {
    addr: u64,
    len_elems: usize,
    arena_id: ArenaId,
    synthetic: bool,
}

impl BufMeta {
    fn new_checked<T>(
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
        })
    }

    #[inline]
    const fn byte_len<T>(self) -> usize {
        self.len_elems * std::mem::size_of::<T>()
    }

    #[inline]
    const fn end_addr<T>(self) -> u64 {
        self.addr + (self.byte_len::<T>() as u64)
    }

    fn subslice<T>(self, offset: usize, len: usize) -> L0Result<Self> {
        let (byte_off, _) = checked_subrange_bytes::<T>(
            self.len_elems,
            offset,
            len,
            "typed device buffer subslice",
        )?;
        let addr = checked_addr_add(self.addr, byte_off, "typed device buffer")?;
        Ok(Self {
            addr,
            len_elems: len,
            ..self
        })
    }

    fn offset<T>(self, elems: usize) -> L0Result<Self> {
        ensure_l0_arg!(
            elems <= self.len_elems,
            "typed device buffer offset {elems} exceeds length {}",
            self.len_elems
        );
        self.subslice::<T>(elems, self.len_elems - elems)
    }

    fn split_at<T>(self, mid: usize, op: &str) -> L0Result<(Self, Self)> {
        ensure_l0_arg!(
            mid <= self.len_elems,
            "typed device buffer {op}({mid}) exceeds length {}",
            self.len_elems
        );
        let right = self.subslice::<T>(mid, self.len_elems - mid)?;
        Ok((
            Self {
                len_elems: mid,
                ..self
            },
            right,
        ))
    }

    #[inline]
    const fn cast_bytes<T>(self) -> Self {
        Self {
            len_elems: self.byte_len::<T>(),
            ..self
        }
    }
}

macro_rules! impl_dev_buf_common {
    ($ty:ident, $name:literal) => {
        impl<T> PartialEq for $ty<'_, T> {
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.meta == other.meta
            }
        }
        impl<T> Eq for $ty<'_, T> {}
        impl<T> fmt::Debug for $ty<'_, T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct($name)
                    .field("type", &std::any::type_name::<T>())
                    .field("addr", &format_args!("0x{:x}", self.meta.addr))
                    .field("len_elems", &self.meta.len_elems)
                    .field("arena_id", &self.meta.arena_id)
                    .finish()
            }
        }
        impl<'a, T> $ty<'a, T> {
            #[inline]
            const fn from_meta(meta: BufMeta) -> Self {
                Self {
                    meta,
                    _marker: PhantomData,
                }
            }
            pub(crate) fn new_checked(
                addr: u64,
                len_elems: usize,
                arena_id: ArenaId,
                synthetic: bool,
            ) -> L0Result<Self> {
                BufMeta::new_checked::<T>(addr, len_elems, arena_id, synthetic).map(Self::from_meta)
            }
            /// Returns `true` if this view originates from an offline synthetic backing rather than live GPU USM memory.
            #[inline]
            pub const fn is_synthetic(&self) -> bool {
                self.meta.synthetic
            }
            /// Number of `T` elements covered by this view.
            #[inline]
            pub const fn len(&self) -> usize {
                self.meta.len_elems
            }
            /// Byte length (`self.len() * size_of::<T>()`) covered by this view.
            #[inline]
            pub const fn byte_len(&self) -> usize {
                self.meta.byte_len::<T>()
            }
            /// Returns `true` if this view covers zero elements.
            #[inline]
            pub const fn is_empty(&self) -> bool {
                self.meta.len_elems == 0
            }
            /// Ownership/generation identifier of the backing buffer or arena.
            #[inline]
            pub const fn arena_id(&self) -> ArenaId {
                self.meta.arena_id
            }
            /// Raw 64-bit GPU USM virtual address for kernel `LaunchArgs`.
            #[inline]
            pub const fn device_addr(&self) -> u64 {
                self.meta.addr
            }
            /// Exclusive end GPU virtual address (`device_addr() + byte_len() as u64`).
            #[inline]
            pub const fn end_addr(&self) -> u64 {
                self.meta.end_addr::<T>()
            }
        }
    };
}

/// Read-only, bounds-checked, typed view over a GPU device USM buffer (`Copy`).
///
/// Bound to lifetime `'a` of the owning [`crate::DeviceBuffer`], [`crate::DeviceArena`], or
/// [`SyntheticDeviceRegion`] and tagged with its [`ArenaId`].
///
/// ```
/// use xedeek_gpu::SyntheticDeviceRegion;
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
    meta: BufMeta,
    _marker: PhantomData<&'a T>,
}

impl<T> Clone for DevBufRef<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for DevBufRef<'_, T> {}
impl_dev_buf_common!(DevBufRef, "DevBufRef");

impl<'a, T> DevBufRef<'a, T> {
    /// Return a bounds-checked sub-view covering `[offset..offset + len)`.
    pub fn subslice(&self, offset: usize, len: usize) -> L0Result<Self> {
        self.meta.subslice::<T>(offset, len).map(Self::from_meta)
    }

    /// Return a bounds-checked tail sub-view starting `elems` elements from the beginning.
    pub fn offset(&self, elems: usize) -> L0Result<Self> {
        self.meta.offset::<T>(elems).map(Self::from_meta)
    }

    /// Split this read-only view into `[0..mid)` and `[mid..len())`.
    pub fn split_at(&self, mid: usize) -> L0Result<(Self, Self)> {
        let (l, r) = self.meta.split_at::<T>(mid, "split_at")?;
        Ok((Self::from_meta(l), Self::from_meta(r)))
    }

    /// Reinterpret this read-only typed view as a byte view (`DevBufRef<'a, u8>`).
    #[inline]
    pub const fn cast_bytes(&self) -> DevBufRef<'a, u8> {
        DevBufRef::from_meta(self.meta.cast_bytes::<T>())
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
/// use xedeek_gpu::SyntheticDeviceRegion;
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
/// use xedeek_gpu::SyntheticDeviceRegion;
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
/// use xedeek_gpu::SyntheticDeviceRegion;
///
/// let mut region = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let mut view = region.as_typed_mut::<f32>().unwrap();
/// let (left, right) = view.split_at_mut(6).unwrap();
/// assert_eq!(left.len(), 6);
/// assert_eq!(right.len(), 10);
/// assert_eq!(left.end_addr(), right.device_addr());
/// ```
pub struct DevBufMut<'a, T> {
    meta: BufMeta,
    _marker: PhantomData<&'a mut T>,
}

impl_dev_buf_common!(DevBufMut, "DevBufMut");

impl<'a, T> DevBufMut<'a, T> {
    /// Downgrade `&self` to a read-only [`DevBufRef`] tied to this borrow's lifetime.
    #[inline]
    pub const fn as_ref(&self) -> DevBufRef<'_, T> {
        DevBufRef::from_meta(self.meta)
    }

    /// Consume `self` and convert into a read-only [`DevBufRef<'a, T>`](DevBufRef) with lifetime `'a`.
    #[inline]
    pub const fn into_ref(self) -> DevBufRef<'a, T> {
        DevBufRef::from_meta(self.meta)
    }

    /// Reborrow `&mut self` as a shorter-lived [`DevBufMut`] for sequential kernel launches.
    #[inline]
    pub fn reborrow(&mut self) -> DevBufMut<'_, T> {
        DevBufMut::from_meta(self.meta)
    }

    /// Reborrow a bounds-checked mutable sub-view covering `[offset..offset + len)`.
    pub fn subslice(&mut self, offset: usize, len: usize) -> L0Result<DevBufMut<'_, T>> {
        self.meta
            .subslice::<T>(offset, len)
            .map(DevBufMut::from_meta)
    }

    /// Consume `self` and return a bounds-checked mutable sub-view preserving lifetime `'a`.
    pub fn into_subslice(self, offset: usize, len: usize) -> L0Result<Self> {
        self.meta.subslice::<T>(offset, len).map(Self::from_meta)
    }

    /// Reborrow a bounds-checked mutable tail sub-view starting `elems` elements from the beginning.
    pub fn offset(&mut self, elems: usize) -> L0Result<DevBufMut<'_, T>> {
        self.meta.offset::<T>(elems).map(DevBufMut::from_meta)
    }

    /// Consume `self` and return a bounds-checked mutable tail sub-view preserving lifetime `'a`.
    pub fn into_offset(self, elems: usize) -> L0Result<Self> {
        self.meta.offset::<T>(elems).map(Self::from_meta)
    }

    /// Split `&mut self` into two strictly disjoint mutable views `[0..mid)` and `[mid..len())`.
    pub fn split_at_mut(&mut self, mid: usize) -> L0Result<(DevBufMut<'_, T>, DevBufMut<'_, T>)> {
        let (l, r) = self.meta.split_at::<T>(mid, "split_at_mut")?;
        Ok((DevBufMut::from_meta(l), DevBufMut::from_meta(r)))
    }

    /// Consume `self` and split into two strictly disjoint mutable views preserving lifetime `'a`.
    pub fn into_split_at_mut(self, mid: usize) -> L0Result<(Self, Self)> {
        let (l, r) = self.meta.split_at::<T>(mid, "into_split_at_mut")?;
        Ok((Self::from_meta(l), Self::from_meta(r)))
    }
}

/// Owned, typed sub-allocation handle inside a [`crate::DeviceArena`].
///
/// Created during Pass 1 via [`crate::DeviceArena::reserve_typed`] or
/// [`crate::DeviceArena::reserve_typed_aligned`] and resolved into a borrowed
/// [`DevBufRef`] or [`DevBufMut`] after materialization via [`crate::DeviceArena::resolve_ref`]
/// or [`crate::DeviceArena::resolve_mut`].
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
        (self.alloc, self.arena_id, self.len_elems)
            == (other.alloc, other.arena_id, other.len_elems)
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
        let (byte_off, byte_len) =
            checked_subrange_bytes::<T>(self.len_elems, offset, len, "typed arena subslice")?;
        let new_offset =
            self.alloc.offset.checked_add(byte_off).ok_or_else(|| {
                L0Error::InvalidArgument("typed arena slab offset overflow".into())
            })?;
        Ok(Self::new(
            ArenaAlloc {
                slab_idx: self.alloc.slab_idx,
                offset: new_offset,
                size: byte_len,
            },
            self.arena_id,
            len,
        ))
    }
}

const ARENA_ACCESS_INLINE_CAP: usize = 16;

/// Checked, zero-allocation (up to 16 active spans) disjoint multi-slice borrow scope over a
/// single [`DeviceArena`].
///
/// Created via [`DeviceArena::disjoint_scope`], which borrows `&'a mut DeviceArena` exclusively.
/// Every [`DevBufRef<'a, T>`](DevBufRef) and [`DevBufMut<'a, T>`](DevBufMut) handed out by this
/// scope inherits lifetime `'a` from the underlying arena borrow.
///
/// ```compile_fail
/// use xedeek_gpu::DeviceArena;
///
/// let mut arena = DeviceArena::new();
/// let a = arena.reserve_typed::<u16>(64).unwrap();
/// let b = arena.reserve_typed::<u16>(64).unwrap();
/// arena.materialize_synthetic(0x4000_0000).unwrap();
///
/// let mut scope = arena.disjoint_scope();
/// let x = scope.ref_slice(a).unwrap();
/// let y = scope.mut_slice(b).unwrap();
/// drop(scope);
/// // ERROR: `arena` is still mutably borrowed for `'a` while `x` and `y` remain alive.
/// arena.reset()?;
/// let _ = (x.device_addr(), y.device_addr());
/// ```
pub struct ArenaAccess<'a> {
    arena: &'a DeviceArena,
    inline: [BorrowSpan; ARENA_ACCESS_INLINE_CAP],
    inline_len: usize,
    overflow: Vec<BorrowSpan>,
}

#[derive(Debug, Clone, Copy, Default)]
struct BorrowSpan {
    slab_idx: usize,
    start: usize,
    end: usize,
    is_mut: bool,
}

impl<'a> ArenaAccess<'a> {
    #[inline]
    pub(crate) fn new(arena: &'a mut DeviceArena) -> Self {
        Self {
            arena: &*arena,
            inline: [BorrowSpan::default(); ARENA_ACCESS_INLINE_CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Ownership/generation identifier of the borrowed [`DeviceArena`].
    #[inline]
    pub const fn arena_id(&self) -> ArenaId {
        self.arena.arena_id()
    }

    fn record_span(
        &mut self,
        slab_idx: usize,
        start: usize,
        byte_len: usize,
        is_mut: bool,
    ) -> L0Result<()> {
        if byte_len == 0 {
            return Ok(());
        }
        let end = start.checked_add(byte_len).ok_or_else(|| {
            L0Error::InvalidArgument(format!("arena borrow byte overflow ({start} + {byte_len})"))
        })?;
        for span in self.inline[..self.inline_len].iter().chain(&self.overflow) {
            ensure_l0_arg!(
                !(span.slab_idx == slab_idx && (is_mut || span.is_mut) && span.start < end && start < span.end),
                "overlapping arena borrow on slab {slab_idx}: requested {} [{start}..{end}) conflicts with active {} [{}..{})",
                if is_mut { "mutable" } else { "shared" },
                if span.is_mut { "mutable" } else { "shared" },
                span.start, span.end
            );
        }
        let entry = BorrowSpan {
            slab_idx,
            start,
            end,
            is_mut,
        };
        if self.inline_len < ARENA_ACCESS_INLINE_CAP {
            self.inline[self.inline_len] = entry;
            self.inline_len += 1;
        } else {
            self.overflow.push(entry);
        }
        Ok(())
    }

    fn borrow_meta<T>(
        &mut self,
        addr: u64,
        len_elems: usize,
        slab_idx: usize,
        start: usize,
        is_mut: bool,
    ) -> L0Result<BufMeta> {
        let meta = BufMeta::new_checked::<T>(
            addr,
            len_elems,
            self.arena.arena_id(),
            self.arena.is_synthetic(),
        )?;
        self.record_span(slab_idx, start, meta.byte_len::<T>(), is_mut)?;
        Ok(meta)
    }

    fn borrow_slice<T>(&mut self, slice: TypedArenaSlice<T>, is_mut: bool) -> L0Result<BufMeta> {
        let addr = self.arena.resolve_slice_addr(slice)?;
        self.borrow_meta::<T>(
            addr,
            slice.len(),
            slice.alloc().slab_idx,
            slice.alloc().offset,
            is_mut,
        )
    }

    fn borrow_alloc<T>(
        &mut self,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
        is_mut: bool,
    ) -> L0Result<BufMeta> {
        let base_addr = self.arena.device_addr(alloc)?;
        let addr = sub_region_addr::<T>(base_addr, alloc.size, byte_offset, len_elems)?;
        let start = alloc
            .offset
            .checked_add(byte_offset)
            .ok_or_else(|| L0Error::InvalidArgument("arena borrow offset overflow".into()))?;
        self.borrow_meta::<T>(addr, len_elems, alloc.slab_idx, start, is_mut)
    }

    /// Borrow a [`TypedArenaSlice<T>`] as a read-only [`DevBufRef<'a, T>`].
    pub fn ref_slice<T>(&mut self, slice: TypedArenaSlice<T>) -> L0Result<DevBufRef<'a, T>> {
        self.borrow_slice(slice, false).map(DevBufRef::from_meta)
    }
    /// Borrow a [`TypedArenaSlice<T>`] as an exclusive mutable [`DevBufMut<'a, T>`].
    pub fn mut_slice<T>(&mut self, slice: TypedArenaSlice<T>) -> L0Result<DevBufMut<'a, T>> {
        self.borrow_slice(slice, true).map(DevBufMut::from_meta)
    }
    /// Borrow a byte-offset sub-range of `alloc` as a read-only [`DevBufRef<'a, T>`].
    pub fn ref_alloc<T>(
        &mut self,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'a, T>> {
        self.borrow_alloc::<T>(alloc, byte_offset, len_elems, false)
            .map(DevBufRef::from_meta)
    }
    /// Borrow a byte-offset sub-range of `alloc` as an exclusive mutable [`DevBufMut<'a, T>`].
    pub fn mut_alloc<T>(
        &mut self,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'a, T>> {
        self.borrow_alloc::<T>(alloc, byte_offset, len_elems, true)
            .map(DevBufMut::from_meta)
    }
    /// Borrow a byte-offset sub-range of `alloc` as a read-only [`DevBufRef<'a, T>`] after checking `expected_arena`.
    pub fn ref_alloc_checked<T>(
        &mut self,
        expected_arena: ArenaId,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'a, T>> {
        self.arena.check_arena_id(expected_arena)?;
        self.ref_alloc(alloc, byte_offset, len_elems)
    }
    /// Borrow a byte-offset sub-range of `alloc` as an exclusive mutable [`DevBufMut<'a, T>`] after checking `expected_arena`.
    pub fn mut_alloc_checked<T>(
        &mut self,
        expected_arena: ArenaId,
        alloc: ArenaAlloc,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'a, T>> {
        self.arena.check_arena_id(expected_arena)?;
        self.mut_alloc(alloc, byte_offset, len_elems)
    }
}

/// Offline synthetic device memory backing for CPU-only tests of [`DevBufRef`] and [`DevBufMut`].
#[derive(Debug)]
pub struct SyntheticDeviceRegion {
    arena_id: ArenaId,
    base_addr: u64,
    byte_len: usize,
}

impl SyntheticDeviceRegion {
    /// Construct a validated synthetic device memory region `[base_addr, base_addr + byte_len)`.
    pub fn new(base_addr: u64, byte_len: usize) -> L0Result<Self> {
        ensure_l0_arg!(
            base_addr != 0,
            "synthetic device region base address must be non-zero"
        );
        ensure_l0_arg!(
            byte_len != 0,
            "synthetic device region byte_len must be > 0"
        );
        let _ = checked_addr_add(base_addr, byte_len, "synthetic device region")?;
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
    fn full_meta<T>(&self) -> L0Result<BufMeta> {
        let len = full_region_elem_count::<T>(self.base_addr, self.byte_len)?;
        BufMeta::new_checked::<T>(self.base_addr, len, self.arena_id, true)
    }
    fn subslice_meta<T>(&self, byte_offset: usize, len_elems: usize) -> L0Result<BufMeta> {
        let addr = sub_region_addr::<T>(self.base_addr, self.byte_len, byte_offset, len_elems)?;
        BufMeta::new_checked::<T>(addr, len_elems, self.arena_id, true)
    }
    /// Borrow the entire region as a typed read-only [`DevBufRef`].
    pub fn as_typed_ref<T>(&self) -> L0Result<DevBufRef<'_, T>> {
        self.full_meta::<T>().map(DevBufRef::from_meta)
    }
    /// Mutably borrow the entire region as an exclusive [`DevBufMut`].
    pub fn as_typed_mut<T>(&mut self) -> L0Result<DevBufMut<'_, T>> {
        self.full_meta::<T>().map(DevBufMut::from_meta)
    }
    /// Borrow a byte-offset sub-region as a typed read-only [`DevBufRef`].
    pub fn typed_subslice_ref<T>(
        &self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufRef<'_, T>> {
        self.subslice_meta::<T>(byte_offset, len_elems)
            .map(DevBufRef::from_meta)
    }
    /// Mutably borrow a byte-offset sub-region as an exclusive [`DevBufMut`].
    pub fn typed_subslice_mut<T>(
        &mut self,
        byte_offset: usize,
        len_elems: usize,
    ) -> L0Result<DevBufMut<'_, T>> {
        self.subslice_meta::<T>(byte_offset, len_elems)
            .map(DevBufMut::from_meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_ids_are_strictly_monotonic_and_unique() {
        let (a, b, c) = (ArenaId::next(), ArenaId::next(), ArenaId::next());
        assert!(a.get() < b.get() && b.get() < c.get());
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
        assert_eq!((ok.byte_len(), ok.end_addr()), (32, 0x1028));
    }

    #[test]
    fn checked_subrange_rejects_overflow_and_oob() {
        let v = DevBufRef::<u32>::new_checked(0x2000, 8, ArenaId::next(), true).unwrap();
        assert!(v.subslice(usize::MAX, 1).is_err());
        assert!(v.subslice(5, 4).is_err());
        assert!(v.offset(9).is_err());
        assert!(v.split_at(9).is_err());
        let empty = v.subslice(8, 0).unwrap();
        assert!(empty.is_empty() && empty.device_addr() == v.end_addr());
    }
}
