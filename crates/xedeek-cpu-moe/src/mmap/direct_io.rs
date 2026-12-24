//! Shared quarantined `O_DIRECT` + `io_uring` + 4 KiB-aligned DMA bounce-pool primitives
//! backing both [`super::direct_ple::DirectPleReader`] and [`super::direct_block::DirectBlockIo`].

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::ptr::NonNull;

use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};

use crate::error::CpuMoeError;

/// Alignment granularity in bytes for `O_DIRECT` buffers and files (`4 KiB`).
pub(crate) const DIRECT_IO_ALIGN: usize = 4096;

/// Direction for batched `O_DIRECT` + `io_uring` transfers.
#[derive(Clone, Copy)]
pub(crate) enum IoDir {
    Read,
    Write,
}

/// Reusable 4 KiB-aligned DMA bounce buffer pool (`0` per-batch heap allocations in steady state).
pub(crate) struct AlignedDmaPool {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `AlignedDmaPool` exclusively owns its allocation and is only mutated through `&mut`.
unsafe impl Send for AlignedDmaPool {}
// SAFETY: Shared references only allow read access after all in-flight kernel I/O completes.
unsafe impl Sync for AlignedDmaPool {}

#[inline]
pub(crate) const fn align_up_4k(bytes: usize) -> usize {
    let n = if bytes < DIRECT_IO_ALIGN {
        DIRECT_IO_ALIGN
    } else {
        bytes
    };
    n.next_multiple_of(DIRECT_IO_ALIGN)
}

impl AlignedDmaPool {
    pub(crate) fn new(total_bytes: usize) -> Result<Self, CpuMoeError> {
        let size = align_up_4k(total_bytes);
        let layout = Layout::from_size_align(size, DIRECT_IO_ALIGN)
            .map_err(|_| CpuMoeError::InvalidArgument("invalid DMA bounce pool layout"))?;
        // SAFETY: `layout.size() > 0` and alignment is a power of two (`4096`).
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Ok(Self { ptr, layout })
    }

    pub(crate) fn new_slots(
        count: usize,
        min_slot_bytes: usize,
    ) -> Result<(Self, usize), CpuMoeError> {
        let slot_bytes = align_up_4k(min_slot_bytes);
        let total = count
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DMA bounce pool size overflow",
            ))?;
        Ok((Self::new(total)?, slot_bytes))
    }

    pub(crate) fn ensure_slots(
        &mut self,
        count: usize,
        min_slot_bytes: usize,
    ) -> Result<usize, CpuMoeError> {
        let slot_bytes = align_up_4k(min_slot_bytes);
        let needed = count
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DMA bounce pool size overflow",
            ))?;
        if needed > self.layout.size() {
            *self = Self::new(needed)?;
        }
        Ok(slot_bytes)
    }

    #[inline]
    fn checked_slot_offset(&self, slot: usize, slot_bytes: usize) -> usize {
        let off = slot
            .checked_mul(slot_bytes)
            .expect("DMA bounce pool slot offset overflow");
        let end = off
            .checked_add(slot_bytes)
            .expect("DMA bounce pool slot end overflow");
        assert!(
            end <= self.layout.size(),
            "DMA bounce pool slot [{off}..{end}) exceeds allocation size {}",
            self.layout.size()
        );
        off
    }

    #[inline]
    pub(crate) fn slot_mut(&mut self, slot: usize, slot_bytes: usize) -> &mut [u8] {
        let off = self.checked_slot_offset(slot, slot_bytes);
        // SAFETY: `checked_slot_offset` verified `[off..off + slot_bytes)` is in bounds; `&mut self` prevents aliasing.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[inline]
    pub(crate) fn slot_slice(&self, slot: usize, slot_bytes: usize) -> &[u8] {
        let off = self.checked_slot_offset(slot, slot_bytes);
        // SAFETY: `checked_slot_offset` verified `[off..off + slot_bytes)` is in bounds; `&self` prevents mutation.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[inline]
    pub(crate) fn slot_ptr_mut(&mut self, slot: usize, slot_bytes: usize) -> *mut u8 {
        let off = self.checked_slot_offset(slot, slot_bytes);
        // SAFETY: `checked_slot_offset` verified `[off..off + slot_bytes)` is in bounds.
        unsafe { self.ptr.as_ptr().add(off) }
    }
}

impl Drop for AlignedDmaPool {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Active kernel I/O submission backend (`io_uring` on Linux with graceful `pread`/`pwrite` fallback).
pub(crate) enum DirectIoBackend {
    IoUring(Box<io_uring::IoUring>),
    Fallback,
}

impl DirectIoBackend {
    /// Initializes a Linux `io_uring` instance of depth `queue_depth`, falling back gracefully
    /// when `io_uring_setup` is unavailable (e.g., restricted container seccomp profiles).
    pub(crate) fn new(queue_depth: usize) -> Self {
        match io_uring::IoUring::new(queue_depth as u32) {
            Ok(ring) => Self::IoUring(Box::new(ring)),
            Err(_) => Self::Fallback,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_io_uring(&self) -> bool {
        matches!(self, Self::IoUring(_))
    }

    /// Submits a non-blocking `io_uring` read batch (`(file, aligned_off, aligned_len)`) into
    /// `bounce` slots `0..reqs.len()`. Returns `Ok(Some(pushed))` if submitted via `io_uring`,
    /// or `Ok(None)` when on the synchronous `Fallback` backend.
    ///
    /// # Safety
    /// Caller must keep `bounce` (without reallocating, dropping, or reading/writing submitted
    /// slots) and every submitted `&File` alive until `reap_async_reads` completes for all
    /// `pushed` operations.
    pub(crate) unsafe fn submit_async_reads<'a>(
        &mut self,
        bounce: &mut AlignedDmaPool,
        slot_bytes: usize,
        reqs: impl ExactSizeIterator<Item = (&'a File, u64, usize)>,
    ) -> Result<Option<usize>, CpuMoeError> {
        let Self::IoUring(ref mut ring) = self else {
            return Ok(None);
        };
        let mut pushed = 0usize;
        for (slot, (file, aligned_off, aligned_len)) in reqs.enumerate() {
            if aligned_len > slot_bytes {
                return Err(CpuMoeError::InvalidArgument(
                    "io_uring read length exceeds DMA bounce slot capacity",
                ));
            }
            let ptr = bounce.slot_ptr_mut(slot, slot_bytes);
            // SAFETY: `aligned_len <= slot_bytes`, `slot_ptr_mut` verified slot bounds, and caller
            // guarantees `bounce` and `file` stay live until `reap_async_reads` completes.
            if unsafe {
                push_rw_sqe(
                    ring,
                    IoDir::Read,
                    file,
                    ptr,
                    aligned_len as u32,
                    aligned_off,
                    slot as u64,
                )
            }
            .is_err()
            {
                break;
            }
            pushed += 1;
        }
        if pushed == 0 {
            return Err(CpuMoeError::Io(io::Error::other(
                "io_uring submission queue unexpectedly full",
            )));
        }
        submit_ring(ring, 0)?;
        Ok(Some(pushed))
    }

    /// Reaps `count` in-flight `io_uring` read CQEs, validating each completed slot against
    /// `min_bytes(slot)`.
    pub(crate) fn reap_async_reads(
        &mut self,
        count: usize,
        min_bytes: impl Fn(usize) -> Option<usize>,
    ) -> Result<(), CpuMoeError> {
        let Self::IoUring(ref mut ring) = self else {
            return Ok(());
        };
        reap_cqes(ring, count, |slot, res| {
            min_bytes(slot)
                .filter(|&min_req| (res as usize) < min_req)
                .map(|min_req| {
                    io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("short O_DIRECT read: got {res} bytes, need at least {min_req}"),
                    )
                })
        })
    }

    /// Executes a complete batch of offset-0 reads or writes between `files` and `bounce` slots,
    /// handling partial transfers cleanly under `io_uring` or falling back to `pread`/`pwrite`.
    pub(crate) fn run_rw_batch(
        &mut self,
        dir: IoDir,
        bounce: &mut AlignedDmaPool,
        slot_bytes: usize,
        files: &[(&File, usize)],
    ) -> Result<(), CpuMoeError> {
        if let Self::IoUring(ref mut ring) = self {
            let mut offsets = vec![0usize; files.len()];
            loop {
                let mut submitted = 0usize;
                for (idx, &(file, total_len)) in files.iter().enumerate() {
                    let off = offsets[idx];
                    if off >= total_len {
                        continue;
                    }
                    let rem = (total_len - off) as u32;
                    // SAFETY: `off + rem == total_len <= slot_bytes`; `bounce` and `file` stay live until `reap_cqes` finishes.
                    unsafe {
                        let ptr = bounce.slot_ptr_mut(idx, slot_bytes).add(off);
                        push_rw_sqe(ring, dir, file, ptr, rem, off as u64, idx as u64).map_err(
                            |_| CpuMoeError::InvalidArgument("io_uring submission queue full"),
                        )?;
                    }
                    submitted += 1;
                }
                if submitted == 0 {
                    return Ok(());
                }
                reap_cqes(ring, submitted, |idx, res| {
                    if res == 0 {
                        Some(match dir {
                            IoDir::Read => io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "unexpected EOF on io_uring block read",
                            ),
                            IoDir::Write => io::Error::new(
                                io::ErrorKind::WriteZero,
                                "io_uring write returned 0 bytes",
                            ),
                        })
                    } else {
                        offsets[idx] = offsets[idx].saturating_add(res as usize);
                        None
                    }
                })?;
            }
        }

        for (idx, &(file, total_len)) in files.iter().enumerate() {
            match dir {
                IoDir::Read => {
                    let dst = &mut bounce.slot_mut(idx, slot_bytes)[..total_len];
                    pread_at_least(file, 0, dst, total_len)?;
                }
                IoDir::Write => {
                    let src = &bounce.slot_slice(idx, slot_bytes)[..total_len];
                    pwrite_all(file, 0, src)?;
                }
            }
        }
        Ok(())
    }
}

fn open_with_direct_fallback(path: &Path, write: bool) -> io::Result<(File, bool)> {
    let make_opts = |flags| {
        let mut o = OpenOptions::new();
        if write {
            o.write(true).create(true).truncate(true);
        } else {
            o.read(true);
        }
        o.custom_flags(flags);
        o
    };
    match make_opts(libc::O_DIRECT | libc::O_CLOEXEC).open(path) {
        Ok(file) => Ok((file, true)),
        Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
            Ok((make_opts(libc::O_CLOEXEC).open(path)?, false))
        }
        Err(err) => Err(err),
    }
}

/// Opens `path` read-only with `O_DIRECT | O_CLOEXEC`, falling back to buffered `O_CLOEXEC` when
/// the filesystem rejects `O_DIRECT` with `EINVAL` (such as `tmpfs`). Returns `(file, direct_io)`.
pub(crate) fn open_direct_read(path: &Path) -> io::Result<(File, bool)> {
    open_with_direct_fallback(path, false)
}

/// Opens `path` for truncated write with `O_DIRECT | O_CLOEXEC`, falling back on `EINVAL`.
pub(crate) fn open_direct_write(path: &Path) -> io::Result<File> {
    open_with_direct_fallback(path, true).map(|(f, _)| f)
}

/// Positional read into `buf` at `offset` requiring at least `min_required` bytes (supports
/// 4 KiB-aligned `O_DIRECT` bounce buffers where `buf.len() >= min_required`).
pub(crate) fn pread_at_least(
    file: &File,
    offset: u64,
    buf: &mut [u8],
    min_required: usize,
) -> io::Result<()> {
    let mut total = 0usize;
    while total < min_required {
        match file.read_at(&mut buf[total..], offset + total as u64) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    if total < min_required {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("short pread: got {total} bytes, need at least {min_required}"),
        ));
    }
    Ok(())
}

/// Positional write of the full `buf` slice starting at `offset`.
pub(crate) fn pwrite_all(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match file.write_at(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "pwrite returned 0 bytes",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset += n as u64;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// # Safety
/// `ptr` must point to a buffer of at least `len` bytes that remains valid (and unaliased for
/// writes) alongside `file` until the pushed SQE is reaped from `ring`.
unsafe fn push_rw_sqe(
    ring: &mut io_uring::IoUring,
    dir: IoDir,
    file: &File,
    ptr: *mut u8,
    len: u32,
    offset: u64,
    user_data: u64,
) -> Result<(), io_uring::squeue::PushError> {
    let fd = io_uring::types::Fd(file.as_raw_fd());
    let entry = match dir {
        IoDir::Read => io_uring::opcode::Read::new(fd, ptr, len)
            .offset(offset)
            .build(),
        IoDir::Write => io_uring::opcode::Write::new(fd, ptr.cast_const(), len)
            .offset(offset)
            .build(),
    }
    .user_data(user_data);
    // SAFETY: Caller guarantees `ptr..ptr+len` and `file` outlive completion of this SQE.
    unsafe { ring.submission().push(&entry) }
}

fn submit_ring(ring: &mut io_uring::IoUring, want: usize) -> io::Result<()> {
    loop {
        let res = if want == 0 {
            ring.submit()
        } else {
            ring.submit_and_wait(want)
        };
        match res {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

fn reap_cqes(
    ring: &mut io_uring::IoUring,
    count: usize,
    mut on_cqe: impl FnMut(usize, i32) -> Option<io::Error>,
) -> Result<(), CpuMoeError> {
    let mut completed = 0usize;
    let mut first_err: Option<io::Error> = None;
    while completed < count {
        submit_ring(ring, count - completed)?;
        for cqe in ring.completion() {
            completed += 1;
            let slot = cqe.user_data() as usize;
            let res = cqe.result();
            if res < 0 {
                first_err.get_or_insert_with(|| io::Error::from_raw_os_error(-res));
            } else if let Some(err) = on_cqe(slot, res) {
                first_err.get_or_insert(err);
            }
        }
    }
    match first_err {
        Some(err) => Err(err.into()),
        None => Ok(()),
    }
}

/// Calls `mmap.advise(advice)`, ignoring `EINVAL`/`ENOSYS` on filesystems that disallow the hint.
pub(crate) fn advise_ignore_unsupported(
    mmap: &memmap2::Mmap,
    advice: memmap2::Advice,
) -> Result<(), CpuMoeError> {
    if let Err(err) = mmap.advise(advice) {
        let code = err.raw_os_error();
        if code != Some(libc::EINVAL) && code != Some(libc::ENOSYS) {
            return Err(err.into());
        }
    }
    Ok(())
}
