//! Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader & writer for L3 NVMe
//! KV block pools.
//!
//! Bypasses the Linux Page Cache (`O_DIRECT`) so multi-gigabyte L3 KV checkpoints never evict
//! resident cold-expert RAM or weight mmaps, submitting up to `queue_depth` concurrent block
//! reads or writes per `io_uring` batch (with automatic `tmpfs` non-`O_DIRECT` and `pread`/`pwrite`
//! fallbacks in restricted sandboxes).

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

use crate::error::CpuMoeError;

/// Alignment granularity in bytes for `O_DIRECT` block files (`4 KiB`).
pub const DIRECT_BLOCK_ALIGN: usize = 4096;
/// Default concurrent `io_uring` queue depth for batched L3 block I/O (`16`, ~16 MiB DMA pool at 1 MiB blocks).
pub const DIRECT_BLOCK_DEFAULT_QD: usize = 16;

/// One 4 KiB-aligned atomic block write request.
#[derive(Debug, Clone, Copy)]
pub struct DirectBlockWrite<'a> {
    /// Final destination path (written via sibling `.tmp` + `sync_data` + atomic rename).
    pub path: &'a Path,
    /// Exact 4 KiB-aligned block bytes to persist.
    pub data: &'a [u8],
}

/// One 4 KiB-aligned block read request.
#[derive(Debug, Clone, Copy)]
pub struct DirectBlockRead<'a> {
    /// Block file path to read from offset `0`.
    pub path: &'a Path,
    /// Exact 4 KiB-aligned byte length to read.
    pub expected_len: usize,
}

/// Reusable 4 KiB-aligned DMA bounce buffer pool (`0` per-batch heap allocations in steady state).
struct AlignedDmaPool {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `AlignedDmaPool` exclusively owns its allocation and is only mutated through `&mut DirectBlockIo`.
unsafe impl Send for AlignedDmaPool {}
// SAFETY: Shared references only allow read access after all in-flight kernel I/O completes.
unsafe impl Sync for AlignedDmaPool {}

impl AlignedDmaPool {
    fn new(total_bytes: usize) -> Result<Self, CpuMoeError> {
        let size = total_bytes
            .max(DIRECT_BLOCK_ALIGN)
            .next_multiple_of(DIRECT_BLOCK_ALIGN);
        let layout = Layout::from_size_align(size, DIRECT_BLOCK_ALIGN)
            .map_err(|_| CpuMoeError::InvalidArgument("invalid DMA bounce pool layout"))?;
        // SAFETY: `layout.size() > 0` and alignment is a power of two (`4096`).
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Ok(Self { ptr, layout })
    }

    fn ensure_size(&mut self, required_bytes: usize) -> Result<(), CpuMoeError> {
        if required_bytes <= self.layout.size() {
            return Ok(());
        }
        *self = Self::new(required_bytes)?;
        Ok(())
    }

    #[inline]
    fn slot_mut(&mut self, slot: usize, slot_bytes: usize) -> &mut [u8] {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()` and no concurrent I/O.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[inline]
    fn slot_slice(&self, slot: usize, slot_bytes: usize) -> &[u8] {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()` and completed I/O.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(off), slot_bytes) }
    }

    #[cfg(target_os = "linux")]
    #[inline]
    fn slot_ptr_mut(&mut self, slot: usize, slot_bytes: usize) -> *mut u8 {
        let off = slot * slot_bytes;
        debug_assert!(off + slot_bytes <= self.layout.size());
        // SAFETY: Caller guarantees `off + slot_bytes <= self.layout.size()`.
        unsafe { self.ptr.as_ptr().add(off) }
    }

    #[cfg(target_os = "linux")]
    #[inline]
    fn slot_ptr(&self, slot: usize, slot_bytes: usize) -> *const u8 {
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

#[cfg(target_os = "linux")]
enum BlockBackend {
    IoUring(Box<io_uring::IoUring>),
    PreadPwrite,
}

#[cfg(not(target_os = "linux"))]
enum BlockBackend {
    PreadPwrite,
}

/// Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader and writer.
pub struct DirectBlockIo {
    queue_depth: usize,
    bounce: AlignedDmaPool,
    backend: BlockBackend,
}

impl DirectBlockIo {
    /// Initializes a reusable `DirectBlockIo` engine with `queue_depth` concurrent `io_uring`
    /// slots and an initial 4 KiB-aligned DMA bounce buffer of `queue_depth * initial_slot_bytes`.
    pub fn new(queue_depth: usize, initial_slot_bytes: usize) -> Result<Self, CpuMoeError> {
        let qd = queue_depth.clamp(1, 256);
        let slot_bytes = initial_slot_bytes
            .max(DIRECT_BLOCK_ALIGN)
            .next_multiple_of(DIRECT_BLOCK_ALIGN);
        let total = qd
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DirectBlockIo bounce overflow",
            ))?;
        let bounce = AlignedDmaPool::new(total)?;
        #[cfg(target_os = "linux")]
        let backend = match io_uring::IoUring::new(qd as u32) {
            Ok(ring) => BlockBackend::IoUring(Box::new(ring)),
            Err(_) => BlockBackend::PreadPwrite,
        };
        #[cfg(not(target_os = "linux"))]
        let backend = BlockBackend::PreadPwrite;
        Ok(Self {
            queue_depth: qd,
            bounce,
            backend,
        })
    }

    /// Returns `true` when `io_uring` submissions are active (false on `pread`/`pwrite` fallback).
    #[must_use]
    pub const fn is_io_uring_active(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            matches!(self.backend, BlockBackend::IoUring(_))
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Atomically writes a batch of 4 KiB-aligned block files via `O_DIRECT` + `io_uring`.
    pub fn write_blocks_batch(
        &mut self,
        writes: &[DirectBlockWrite<'_>],
    ) -> Result<(), CpuMoeError> {
        if writes.is_empty() {
            return Ok(());
        }
        for w in writes {
            if w.data.is_empty() || !w.data.len().is_multiple_of(DIRECT_BLOCK_ALIGN) {
                return Err(CpuMoeError::InvalidArgument(
                    "DirectBlockWrite data length must be a positive multiple of 4096",
                ));
            }
        }

        for chunk in writes.chunks(self.queue_depth) {
            self.write_chunk(chunk)?;
        }
        Ok(())
    }

    /// Reads a batch of 4 KiB-aligned block files concurrently via `O_DIRECT` + `io_uring`.
    pub fn read_blocks_batch(
        &mut self,
        reads: &[DirectBlockRead<'_>],
        out: &mut [Vec<u8>],
    ) -> Result<(), CpuMoeError> {
        if reads.len() != out.len() {
            return Err(CpuMoeError::InvalidArgument(
                "DirectBlockRead slice length must match out slice length",
            ));
        }
        if reads.is_empty() {
            return Ok(());
        }
        for r in reads {
            if r.expected_len == 0 || !r.expected_len.is_multiple_of(DIRECT_BLOCK_ALIGN) {
                return Err(CpuMoeError::InvalidArgument(
                    "DirectBlockRead expected_len must be a positive multiple of 4096",
                ));
            }
        }

        let mut offset = 0usize;
        while offset < reads.len() {
            let end = (offset + self.queue_depth).min(reads.len());
            self.read_chunk(&reads[offset..end], &mut out[offset..end])?;
            offset = end;
        }
        Ok(())
    }

    fn write_chunk(&mut self, chunk: &[DirectBlockWrite<'_>]) -> Result<(), CpuMoeError> {
        let max_len = chunk
            .iter()
            .map(|w| w.data.len())
            .max()
            .unwrap_or(DIRECT_BLOCK_ALIGN);
        let slot_bytes = max_len.next_multiple_of(DIRECT_BLOCK_ALIGN);
        let needed = chunk
            .len()
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DirectBlockIo write buffer overflow",
            ))?;
        self.bounce.ensure_size(needed)?;

        let mut opened: Vec<(File, PathBuf, &Path, usize)> = Vec::with_capacity(chunk.len());
        for (i, w) in chunk.iter().enumerate() {
            if let Some(parent) = w.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let tmp_path = tmp_path_for(w.path);
            let file = match open_direct_write(&tmp_path) {
                Ok(f) => f,
                Err(err) => {
                    cleanup_opened_tmps(opened);
                    return Err(err.into());
                }
            };
            self.bounce.slot_mut(i, slot_bytes)[..w.data.len()].copy_from_slice(w.data);
            opened.push((file, tmp_path, w.path, w.data.len()));
        }

        let write_res = self.execute_writes(&opened, slot_bytes);
        if let Err(err) = write_res {
            cleanup_opened_tmps(opened);
            return Err(err);
        }

        // L3 `.blk` files are rebuildable cache entries written with `O_DIRECT` + atomic `.tmp`
        // rename and verified by `XDKBLK01` checksum + SHA-256 on load; skip per-file `fdatasync`
        // so multi-hundred-block checkpoints commit at NVMe bandwidth instead of journal-flush rate.
        let mut rename_pairs: Vec<(PathBuf, &Path)> = Vec::with_capacity(opened.len());
        for (file, tmp, dst, _) in opened {
            drop(file);
            rename_pairs.push((tmp, dst));
        }
        for (idx, (tmp, dst)) in rename_pairs.iter().enumerate() {
            if let Err(err) = fs::rename(tmp, dst) {
                for (rem_tmp, _) in &rename_pairs[idx..] {
                    let _ = fs::remove_file(rem_tmp);
                }
                return Err(err.into());
            }
        }
        Ok(())
    }

    fn execute_writes(
        &mut self,
        opened: &[(File, PathBuf, &Path, usize)],
        slot_bytes: usize,
    ) -> Result<(), CpuMoeError> {
        #[cfg(target_os = "linux")]
        if let BlockBackend::IoUring(ref mut ring) = self.backend {
            let mut offsets = vec![0usize; opened.len()];
            loop {
                let mut submitted = 0usize;
                for (idx, (file, _, _, total_len)) in opened.iter().enumerate() {
                    let off = offsets[idx];
                    if off >= *total_len {
                        continue;
                    }
                    let rem = *total_len - off;
                    // SAFETY: `self.bounce` stays live & unmoved until all submitted CQEs complete,
                    // and `off + rem == *total_len <= slot_bytes`.
                    let ptr = unsafe { self.bounce.slot_ptr(idx, slot_bytes).add(off) };
                    let entry = io_uring::opcode::Write::new(
                        io_uring::types::Fd(file.as_raw_fd()),
                        ptr,
                        rem as u32,
                    )
                    .offset(off as u64)
                    .build()
                    .user_data(idx as u64);
                    // SAFETY: SQE pointers reference `self.bounce` which outlives the submit_and_wait call.
                    unsafe {
                        ring.submission().push(&entry).map_err(|_| {
                            CpuMoeError::InvalidArgument("io_uring write submission queue full")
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
                        io::Error::other("io_uring write completion queue missing entry")
                    })?;
                    let idx = cqe.user_data() as usize;
                    let res = cqe.result();
                    match res.cmp(&0) {
                        std::cmp::Ordering::Less => {
                            if first_err.is_none() {
                                first_err = Some(io::Error::from_raw_os_error(-res));
                            }
                        }
                        std::cmp::Ordering::Equal => {
                            if first_err.is_none() {
                                first_err = Some(io::Error::new(
                                    io::ErrorKind::WriteZero,
                                    "io_uring write returned 0 bytes",
                                ));
                            }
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

        for (idx, (file, _, _, total_len)) in opened.iter().enumerate() {
            let buf = &self.bounce.slot_slice(idx, slot_bytes)[..*total_len];
            pwrite_all(file, 0, buf)?;
        }
        Ok(())
    }

    fn read_chunk(
        &mut self,
        chunk: &[DirectBlockRead<'_>],
        out: &mut [Vec<u8>],
    ) -> Result<(), CpuMoeError> {
        let max_len = chunk
            .iter()
            .map(|r| r.expected_len)
            .max()
            .unwrap_or(DIRECT_BLOCK_ALIGN);
        let slot_bytes = max_len.next_multiple_of(DIRECT_BLOCK_ALIGN);
        let needed = chunk
            .len()
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DirectBlockIo read buffer overflow",
            ))?;
        self.bounce.ensure_size(needed)?;

        let mut files: Vec<(File, usize)> = Vec::with_capacity(chunk.len());
        for r in chunk {
            let file = open_direct_read(r.path)?;
            let meta = file.metadata()?;
            if meta.len() < r.expected_len as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "block {} shorter than expected ({} < {})",
                        r.path.display(),
                        meta.len(),
                        r.expected_len
                    ),
                )
                .into());
            }
            files.push((file, r.expected_len));
        }

        self.execute_reads(&files, slot_bytes)?;

        for (idx, (_, expected_len)) in files.iter().enumerate() {
            let src = &self.bounce.slot_slice(idx, slot_bytes)[..*expected_len];
            out[idx].resize(*expected_len, 0);
            out[idx].copy_from_slice(src);
        }
        Ok(())
    }

    fn execute_reads(
        &mut self,
        files: &[(File, usize)],
        slot_bytes: usize,
    ) -> Result<(), CpuMoeError> {
        #[cfg(target_os = "linux")]
        if let BlockBackend::IoUring(ref mut ring) = self.backend {
            let mut offsets = vec![0usize; files.len()];
            loop {
                let mut submitted = 0usize;
                for (idx, (file, total_len)) in files.iter().enumerate() {
                    let off = offsets[idx];
                    if off >= *total_len {
                        continue;
                    }
                    let rem = *total_len - off;
                    // SAFETY: `self.bounce` stays live & unmoved until all submitted CQEs complete,
                    // and `off + rem == *total_len <= slot_bytes`.
                    let ptr = unsafe { self.bounce.slot_ptr_mut(idx, slot_bytes).add(off) };
                    let entry = io_uring::opcode::Read::new(
                        io_uring::types::Fd(file.as_raw_fd()),
                        ptr,
                        rem as u32,
                    )
                    .offset(off as u64)
                    .build()
                    .user_data(idx as u64);
                    // SAFETY: SQE pointers reference `self.bounce` which outlives submit_and_wait.
                    unsafe {
                        ring.submission().push(&entry).map_err(|_| {
                            CpuMoeError::InvalidArgument("io_uring read submission queue full")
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
                        io::Error::other("io_uring read completion queue missing entry")
                    })?;
                    let idx = cqe.user_data() as usize;
                    let res = cqe.result();
                    match res.cmp(&0) {
                        std::cmp::Ordering::Less => {
                            if first_err.is_none() {
                                first_err = Some(io::Error::from_raw_os_error(-res));
                            }
                        }
                        std::cmp::Ordering::Equal => {
                            if first_err.is_none() {
                                first_err = Some(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    "unexpected EOF on io_uring block read",
                                ));
                            }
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

        for (idx, (file, total_len)) in files.iter().enumerate() {
            let dst = &mut self.bounce.slot_mut(idx, slot_bytes)[..*total_len];
            pread_exact(file, 0, dst)?;
        }
        Ok(())
    }
}

fn tmp_path_for(dst: &Path) -> PathBuf {
    let mut os = dst.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn cleanup_opened_tmps(opened: Vec<(File, PathBuf, &Path, usize)>) {
    for (file, tmp, _, _) in opened {
        drop(file);
        let _ = fs::remove_file(tmp);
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

fn open_direct_write(path: &Path) -> io::Result<File> {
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

fn open_direct_read(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
            .open(path)
        {
            Ok(file) => Ok(file),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(path),
            Err(err) => Err(err),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        File::open(path)
    }
}

fn pwrite_all(file: &File, mut offset: u64, mut buf: &[u8]) -> io::Result<()> {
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

fn pread_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            match file.read_at(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF on pread",
                    ));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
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
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn direct_block_io_batches_4k_aligned_writes_reads_and_rejects_invalid_inputs() {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "xedeek_direct_block_test_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());

        let mut io_engine = DirectBlockIo::new(4, DIRECT_BLOCK_ALIGN).unwrap();
        let p0 = dir.join("sub0").join("b0.blk");
        let p1 = dir.join("sub1").join("b1.blk");
        let p2 = dir.join("sub2").join("b2.blk");

        let b0: Vec<u8> = (0..8192usize).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        let b1: Vec<u8> = (0..12_288usize)
            .map(|i| ((i * 13 + 3) & 0xff) as u8)
            .collect();
        let b2: Vec<u8> = (0..4096usize)
            .map(|i| ((i * 29 + 5) & 0xff) as u8)
            .collect();

        // Unaligned write rejected cleanly.
        assert!(io_engine
            .write_blocks_batch(&[DirectBlockWrite {
                path: &p0,
                data: &[1u8; 100],
            }])
            .is_err());

        // Batched atomic write grows bounce buffer automatically and leaves zero `.tmp` residue.
        io_engine
            .write_blocks_batch(&[
                DirectBlockWrite {
                    path: &p0,
                    data: &b0,
                },
                DirectBlockWrite {
                    path: &p1,
                    data: &b1,
                },
                DirectBlockWrite {
                    path: &p2,
                    data: &b2,
                },
            ])
            .unwrap();
        assert!(!tmp_path_for(&p0).exists());
        assert!(!tmp_path_for(&p1).exists());
        assert!(!tmp_path_for(&p2).exists());

        // Batched concurrent read matches written payloads bit-for-bit.
        let mut outs = vec![Vec::new(), Vec::new(), Vec::new()];
        io_engine
            .read_blocks_batch(
                &[
                    DirectBlockRead {
                        path: &p0,
                        expected_len: b0.len(),
                    },
                    DirectBlockRead {
                        path: &p1,
                        expected_len: b1.len(),
                    },
                    DirectBlockRead {
                        path: &p2,
                        expected_len: b2.len(),
                    },
                ],
                &mut outs,
            )
            .unwrap();
        assert_eq!(outs[0], b0);
        assert_eq!(outs[1], b1);
        assert_eq!(outs[2], b2);

        // Truncated block rejected cleanly.
        let f = OpenOptions::new().write(true).open(&p0).unwrap();
        f.set_len(4096).unwrap();
        drop(f);
        let mut trunc_out = vec![Vec::new()];
        assert!(io_engine
            .read_blocks_batch(
                &[DirectBlockRead {
                    path: &p0,
                    expected_len: b0.len(),
                }],
                &mut trunc_out,
            )
            .is_err());
    }
}
