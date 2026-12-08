//! Shared quarantined `O_DIRECT` + `io_uring` + 4 KiB-aligned DMA bounce-pool primitives
//! backing both [`super::direct_ple::DirectPleReader`] and [`super::direct_block::DirectBlockIo`].

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::ptr::NonNull;

#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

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
        if required_bytes > self.layout.size() {
            *self = Self::new(required_bytes)?;
        }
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

    #[cfg(target_os = "linux")]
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
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Active kernel I/O submission backend (`io_uring` on Linux with graceful `pread`/`pwrite` fallback).
pub(crate) enum DirectIoBackend {
    #[cfg(target_os = "linux")]
    IoUring(Box<io_uring::IoUring>),
    Fallback,
}

impl DirectIoBackend {
    /// Initializes a Linux `io_uring` instance of depth `queue_depth`, falling back gracefully
    /// when `io_uring_setup` is unavailable (e.g., restricted container seccomp profiles).
    pub(crate) fn new(queue_depth: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            match io_uring::IoUring::new(queue_depth as u32) {
                Ok(ring) => Self::IoUring(Box::new(ring)),
                Err(_) => Self::Fallback,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = queue_depth;
            Self::Fallback
        }
    }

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

    /// Submits a non-blocking `io_uring` read batch (`(file, aligned_off, aligned_len)`) into
    /// `bounce` slots `0..reqs.len()`. Returns `Ok(Some(pushed))` if submitted via `io_uring`,
    /// or `Ok(None)` when on the synchronous `Fallback` backend.
    pub(crate) fn submit_async_reads<'a>(
        &mut self,
        bounce: &mut AlignedDmaPool,
        slot_bytes: usize,
        reqs: impl ExactSizeIterator<Item = (&'a File, u64, usize)>,
    ) -> Result<Option<usize>, CpuMoeError> {
        #[cfg(target_os = "linux")]
        if let Self::IoUring(ref mut ring) = self {
            let mut pushed = 0usize;
            for (slot, (file, aligned_off, aligned_len)) in reqs.enumerate() {
                let ptr = bounce.slot_ptr_mut(slot, slot_bytes);
                let sqe = io_uring::opcode::Read::new(
                    io_uring::types::Fd(file.as_raw_fd()),
                    ptr,
                    aligned_len as u32,
                )
                .offset(aligned_off)
                .build()
                .user_data(slot as u64);
                // SAFETY: `ptr` points into `bounce` with length `aligned_len <= slot_bytes` and
                // caller keeps both `bounce` and `file` live until `reap_async_reads` completes.
                if unsafe { ring.submission().push(&sqe) }.is_err() {
                    break;
                }
                pushed += 1;
            }
            if pushed == 0 {
                return Err(CpuMoeError::Io(io::Error::other(
                    "io_uring submission queue unexpectedly full",
                )));
            }
            submit_nonblocking(ring)?;
            return Ok(Some(pushed));
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (bounce, slot_bytes, reqs);
        Ok(None)
    }

    /// Reaps `count` in-flight `io_uring` read CQEs, validating each completed slot against
    /// `min_bytes(slot)`.
    pub(crate) fn reap_async_reads(
        &mut self,
        count: usize,
        min_bytes: impl Fn(usize) -> Option<usize>,
    ) -> Result<(), CpuMoeError> {
        #[cfg(target_os = "linux")]
        if let Self::IoUring(ref mut ring) = self {
            let mut completed = 0usize;
            let mut first_err: Option<io::Error> = None;
            while completed < count {
                submit_and_wait_all(ring, count - completed)?;
                let mut cq = ring.completion();
                for cqe in &mut cq {
                    completed += 1;
                    let slot = cqe.user_data() as usize;
                    let res = cqe.result();
                    if res < 0 {
                        first_err.get_or_insert_with(|| io::Error::from_raw_os_error(-res));
                    } else if let Some(min_req) = min_bytes(slot) {
                        if (res as usize) < min_req {
                            first_err.get_or_insert_with(|| {
                                io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!("short O_DIRECT read: got {res} bytes, need at least {min_req}"),
                                )
                            });
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err.into());
            }
            return Ok(());
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (count, min_bytes);
        Ok(())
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
        #[cfg(target_os = "linux")]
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
                    let fd = io_uring::types::Fd(file.as_raw_fd());
                    let entry = match dir {
                        IoDir::Read => {
                            // SAFETY: `off + rem == total_len <= slot_bytes`; `bounce` stays live until reaped.
                            let ptr = unsafe { bounce.slot_ptr_mut(idx, slot_bytes).add(off) };
                            io_uring::opcode::Read::new(fd, ptr, rem)
                                .offset(off as u64)
                                .build()
                                .user_data(idx as u64)
                        }
                        IoDir::Write => {
                            // SAFETY: `off + rem == total_len <= slot_bytes`; `bounce` stays live until reaped.
                            let ptr = unsafe { bounce.slot_ptr(idx, slot_bytes).add(off) };
                            io_uring::opcode::Write::new(fd, ptr, rem)
                                .offset(off as u64)
                                .build()
                                .user_data(idx as u64)
                        }
                    };
                    // SAFETY: SQE pointers reference `bounce` which outlives `submit_and_wait_all`.
                    unsafe {
                        ring.submission().push(&entry).map_err(|_| {
                            CpuMoeError::InvalidArgument("io_uring submission queue full")
                        })?;
                    }
                    submitted += 1;
                }
                if submitted == 0 {
                    return Ok(());
                }
                submit_and_wait_all(ring, submitted)?;
                let mut cq = ring.completion();
                let mut first_err: Option<io::Error> = None;
                for _ in 0..submitted {
                    let cqe = cq.next().ok_or_else(|| {
                        io::Error::other("io_uring completion queue missing entry")
                    })?;
                    let idx = cqe.user_data() as usize;
                    let res = cqe.result();
                    match res.cmp(&0) {
                        std::cmp::Ordering::Less => {
                            first_err.get_or_insert_with(|| io::Error::from_raw_os_error(-res));
                        }
                        std::cmp::Ordering::Equal => {
                            first_err.get_or_insert_with(|| match dir {
                                IoDir::Read => io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    "unexpected EOF on io_uring block read",
                                ),
                                IoDir::Write => io::Error::new(
                                    io::ErrorKind::WriteZero,
                                    "io_uring write returned 0 bytes",
                                ),
                            });
                        }
                        std::cmp::Ordering::Greater => {
                            offsets[idx] = offsets[idx].saturating_add(res as usize);
                        }
                    }
                }
                drop(cq);
                if let Some(err) = first_err {
                    return Err(err.into());
                }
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

fn open_with_direct_fallback(
    path: &Path,
    make_opts: impl Fn() -> OpenOptions,
) -> io::Result<(File, bool)> {
    #[cfg(target_os = "linux")]
    {
        match make_opts()
            .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => Ok((file, true)),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                let file = make_opts().custom_flags(libc::O_CLOEXEC).open(path)?;
                Ok((file, false))
            }
            Err(err) => Err(err),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok((make_opts().open(path)?, false))
    }
}

/// Opens `path` read-only with `O_DIRECT | O_CLOEXEC`, falling back to buffered `O_CLOEXEC` when
/// the filesystem rejects `O_DIRECT` with `EINVAL` (such as `tmpfs`). Returns `(file, direct_io)`.
pub(crate) fn open_direct_read(path: &Path) -> io::Result<(File, bool)> {
    open_with_direct_fallback(path, || {
        let mut o = OpenOptions::new();
        o.read(true);
        o
    })
}

/// Opens `path` for truncated write with `O_DIRECT | O_CLOEXEC`, falling back on `EINVAL`.
pub(crate) fn open_direct_write(path: &Path) -> io::Result<File> {
    open_with_direct_fallback(path, || {
        let mut o = OpenOptions::new();
        o.write(true).create(true).truncate(true);
        o
    })
    .map(|(f, _)| f)
}

/// Positional read into `buf` at `offset` requiring at least `min_required` bytes (supports
/// 4 KiB-aligned `O_DIRECT` bounce buffers where `buf.len() >= min_required`).
pub(crate) fn pread_at_least(
    file: &File,
    offset: u64,
    buf: &mut [u8],
    min_required: usize,
) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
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
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        let mut total = 0usize;
        while total < min_required {
            let n = f.read(&mut buf[total..])?;
            if n == 0 {
                break;
            }
            total += n;
        }
        if total < min_required {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        Ok(())
    }
}

/// Positional write of the full `buf` slice starting at `offset`.
pub(crate) fn pwrite_all(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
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
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(buf)
    }
}

#[cfg(target_os = "linux")]
fn submit_nonblocking(ring: &mut io_uring::IoUring) -> Result<(), CpuMoeError> {
    loop {
        match ring.submit() {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
}

#[cfg(target_os = "linux")]
fn submit_and_wait_all(ring: &mut io_uring::IoUring, want: usize) -> io::Result<()> {
    loop {
        match ring.submit_and_wait(want) {
            Ok(_) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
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
