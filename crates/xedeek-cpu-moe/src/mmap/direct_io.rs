//! Shared quarantined `O_DIRECT` + `io_uring` + 4 KiB-aligned DMA bounce-pool primitives
//! backing both [`super::direct_ple::DirectPleReader`] and [`super::direct_block::DirectBlockIo`].

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::ptr::NonNull;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

use crate::error::CpuMoeError;

/// Alignment granularity in bytes for `O_DIRECT` buffers and files (`4 KiB`).
pub(crate) const DIRECT_IO_ALIGN: usize = 4096;

/// Reusable 4 KiB-aligned DMA bounce buffer pool (`0` per-batch heap allocations in steady state).
pub(crate) struct AlignedDmaPool {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `AlignedDmaPool` exclusively owns its allocation and is only mutated through `&mut`.
unsafe impl Send for AlignedDmaPool {}
// SAFETY: Shared references only allow read access after all in-flight kernel I/O completes.
unsafe impl Sync for AlignedDmaPool {}

impl AlignedDmaPool {
    pub(crate) fn new(total_bytes: usize) -> Result<Self, CpuMoeError> {
        let size = total_bytes
            .max(DIRECT_IO_ALIGN)
            .next_multiple_of(DIRECT_IO_ALIGN);
        let layout = Layout::from_size_align(size, DIRECT_IO_ALIGN)
            .map_err(|_| CpuMoeError::InvalidArgument("invalid DMA bounce pool layout"))?;
        // SAFETY: `layout.size() > 0` and alignment is a power of two (`4096`).
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Ok(Self { ptr, layout })
    }

    pub(crate) fn ensure_size(&mut self, required_bytes: usize) -> Result<(), CpuMoeError> {
        if required_bytes <= self.layout.size() {
            return Ok(());
        }
        *self = Self::new(required_bytes)?;
        Ok(())
    }

    #[inline]
    pub(crate) fn slot_mut(&mut self, slot: usize, slot_bytes: usize) -> &mut [u8] {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()` and no concurrent I/O.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[inline]
    pub(crate) fn slot_slice(&self, slot: usize, slot_bytes: usize) -> &[u8] {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()` and completed I/O.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[inline]
    pub(crate) fn slot_ptr_mut(&mut self, slot: usize, slot_bytes: usize) -> *mut u8 {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()`.
        unsafe { self.ptr.as_ptr().add(off) }
    }

    #[cfg(target_os = "linux")]
    #[inline]
    pub(crate) fn slot_ptr(&self, slot: usize, slot_bytes: usize) -> *const u8 {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()`.
        unsafe { self.ptr.as_ptr().add(off) }
    }
}

impl Drop for AlignedDmaPool {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Active kernel I/O submission backend (`io_uring` on Linux with graceful `pread`/`pwrite` fallback).
#[cfg(target_os = "linux")]
pub(crate) enum DirectIoBackend {
    IoUring(Box<io_uring::IoUring>),
    Fallback,
}

#[cfg(not(target_os = "linux"))]
pub(crate) enum DirectIoBackend {
    Fallback,
}

impl DirectIoBackend {
    #[inline]
    #[must_use]
    pub(crate) const fn is_io_uring(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self, Self::IoUring(_))
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

/// Initializes a Linux `io_uring` instance of depth `queue_depth`, falling back gracefully when
/// `io_uring_setup` is unavailable (e.g., restricted container seccomp profiles).
pub(crate) fn init_io_uring(queue_depth: usize) -> DirectIoBackend {
    #[cfg(target_os = "linux")]
    {
        match io_uring::IoUring::new(queue_depth as u32) {
            Ok(ring) => DirectIoBackend::IoUring(Box::new(ring)),
            Err(_) => DirectIoBackend::Fallback,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = queue_depth;
        DirectIoBackend::Fallback
    }
}

/// Opens `path` read-only with `O_DIRECT | O_CLOEXEC`, falling back to buffered `O_CLOEXEC` when
/// the filesystem rejects `O_DIRECT` with `EINVAL` (such as `tmpfs`). Returns `(file, direct_io)`.
pub(crate) fn open_direct_read(path: &Path) -> io::Result<(File, bool)> {
    #[cfg(target_os = "linux")]
    {
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => Ok((file, true)),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                let file = OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_CLOEXEC)
                    .open(path)?;
                Ok((file, false))
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok((File::open(path)?, false))
    }
}

/// Opens `path` for truncated write with `O_DIRECT | O_CLOEXEC`, falling back on `EINVAL`.
pub(crate) fn open_direct_write(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        match OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => Ok(file),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(path),
            Err(err) => Err(err),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn submit_nonblocking(ring: &mut io_uring::IoUring) -> Result<(), CpuMoeError> {
    loop {
        match ring.submit() {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn submit_and_wait_all(ring: &mut io_uring::IoUring, want: usize) -> io::Result<()> {
    loop {
        match ring.submit_and_wait(want) {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}
