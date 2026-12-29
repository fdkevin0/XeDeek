//! Raw mutable pointer wrapper for disjoint parallel writes across worker threads.

/// `Send + Sync` wrapper around `*mut T` for callers upholding strictly disjoint index ranges.
#[derive(Clone, Copy)]
pub struct SyncMutPtr<T>(*mut T);

impl<T> SyncMutPtr<T> {
    /// Wraps a raw mutable pointer.
    #[inline]
    #[must_use]
    pub fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    /// Returns the underlying raw mutable pointer.
    #[inline]
    #[must_use]
    pub fn ptr(&self) -> *mut T {
        self.0
    }
}

// SAFETY: Callers uphold strictly disjoint per-task / per-thread index ranges.
unsafe impl<T> Send for SyncMutPtr<T> {}
// SAFETY: Callers uphold strictly disjoint per-task / per-thread index ranges.
unsafe impl<T> Sync for SyncMutPtr<T> {}
