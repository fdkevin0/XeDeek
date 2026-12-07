//! Quarantined `O_DIRECT` + `io_uring` batched reader for large HuggingFace PLE safetensors shards.
//!
//! Bypasses the Linux Page Cache (`O_DIRECT`) so multi-tens-of-GiB PLE tables never evict
//! resident cold-expert heap banks, submitting up to [`DIRECT_PLE_MAX_BATCH`] sector-aligned reads
//! in a single `io_uring` batch (with automatic `tmpfs` non-`O_DIRECT` and `pread` fallbacks for
//! restricted sandboxes and unit tests).

use std::fs::File;
use std::io;
use std::path::Path;

#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;

use super::direct_io::{
    init_io_uring, open_direct_read, AlignedDmaPool, DirectIoBackend, DIRECT_IO_ALIGN,
};
#[cfg(target_os = "linux")]
use super::direct_io::{submit_and_wait_all, submit_nonblocking};
use crate::error::CpuMoeError;

/// Alignment and sector block size in bytes for `O_DIRECT` I/O (`4 KiB`).
pub const DIRECT_PLE_BLOCK_BYTES: usize = DIRECT_IO_ALIGN;
/// Default and maximum concurrent queue depth per `io_uring` batch submission (`256`).
pub const DIRECT_PLE_MAX_BATCH: usize = 256;

/// Descriptor for one raw unaligned byte-range read from an opened shard file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectReadReq {
    /// Index into [`DirectPleReader`]'s opened shard file list.
    pub file_idx: usize,
    /// Unaligned byte offset inside that shard file.
    pub byte_offset: u64,
    /// Exact byte length to copy out (`<= max_row_bytes`).
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingSlotMeta {
    file_idx: usize,
    aligned_off: u64,
    aligned_len: usize,
    in_buf_off: usize,
    byte_len: usize,
}

struct OpenedShard {
    file: File,
    file_len: u64,
    direct_io: bool,
}

/// Computes the 4 KiB-aligned bounce slot byte size guaranteed to cover any unaligned read of up to
/// `max_row_bytes`, including rows straddling a 4 KiB sector boundary.
#[inline]
#[must_use]
pub const fn direct_ple_slot_bytes(max_row_bytes: usize) -> usize {
    let min_bytes = if max_row_bytes == 0 {
        DIRECT_PLE_BLOCK_BYTES
    } else {
        max_row_bytes + DIRECT_PLE_BLOCK_BYTES
    };
    min_bytes.next_multiple_of(DIRECT_PLE_BLOCK_BYTES)
}

/// Computes `(aligned_off, aligned_len, in_buf_off)` for one unaligned byte range.
#[inline]
#[must_use]
pub const fn align_direct_range(byte_offset: u64, byte_len: usize) -> (u64, usize, usize) {
    let mask = (DIRECT_PLE_BLOCK_BYTES as u64) - 1;
    let aligned_off = byte_offset & !mask;
    let in_buf_off = (byte_offset - aligned_off) as usize;
    let end_off = byte_offset + (byte_len as u64);
    let aligned_end = end_off.next_multiple_of(DIRECT_PLE_BLOCK_BYTES as u64);
    let aligned_len = (aligned_end - aligned_off) as usize;
    (aligned_off, aligned_len, in_buf_off)
}

/// Batched `O_DIRECT` + `io_uring` shard reader with reusable 4 KiB-aligned DMA bounce buffers.
pub struct DirectPleReader {
    files: Vec<OpenedShard>,
    bounce: AlignedDmaPool,
    slot_bytes: usize,
    max_row_bytes: usize,
    batch_cap: usize,
    backend: DirectIoBackend,
    pending_meta: Vec<PendingSlotMeta>,
    pending_count: usize,
    pending_submitted: bool,
}

impl DirectPleReader {
    /// Opens `paths` with `O_RDONLY | O_DIRECT | O_CLOEXEC` (gracefully falling back without
    /// `O_DIRECT` if `EINVAL`, e.g. on `tmpfs`) and initializes a reusable `io_uring` ring and
    /// 4 KiB-aligned bounce buffer pool (`pread` fallback if `io_uring_setup` is unavailable).
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::InvalidArgument`] if `paths` is empty or `max_row_bytes == 0`,
    /// or [`CpuMoeError::Io`] if opening a shard file fails.
    pub fn open<P: AsRef<Path>>(
        paths: &[P],
        max_row_bytes: usize,
        batch_cap: usize,
    ) -> Result<Self, CpuMoeError> {
        if paths.is_empty() {
            return Err(CpuMoeError::InvalidArgument(
                "DirectPleReader requires at least one shard path",
            ));
        }
        if max_row_bytes == 0 {
            return Err(CpuMoeError::InvalidArgument(
                "DirectPleReader max_row_bytes must be positive",
            ));
        }
        let cap = batch_cap.clamp(1, DIRECT_PLE_MAX_BATCH);
        let slot_bytes = direct_ple_slot_bytes(max_row_bytes);
        let total_bounce = cap
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument("bounce buffer size overflow"))?;

        let mut files = Vec::with_capacity(paths.len());
        for p in paths {
            files.push(open_shard_direct(p.as_ref())?);
        }
        let bounce = AlignedDmaPool::new(total_bounce)?;
        let backend = init_io_uring(cap);

        Ok(Self {
            files,
            bounce,
            slot_bytes,
            max_row_bytes,
            batch_cap: cap,
            backend,
            pending_meta: vec![PendingSlotMeta::default(); cap],
            pending_count: 0,
            pending_submitted: false,
        })
    }

    /// Number of opened shard files.
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Byte length of shard `file_idx`, or `None` if out of range.
    #[must_use]
    pub fn file_len(&self, file_idx: usize) -> Option<u64> {
        self.files.get(file_idx).map(|f| f.file_len)
    }

    /// Returns `true` when backed by Linux `io_uring` (vs `pread` fallback).
    #[must_use]
    pub fn is_io_uring_active(&self) -> bool {
        self.backend.is_io_uring()
    }

    /// Returns `true` when every opened shard succeeded with `O_DIRECT`.
    #[must_use]
    pub fn is_direct_io_active(&self) -> bool {
        !self.files.is_empty() && self.files.iter().all(|f| f.direct_io)
    }

    /// Maximum queue depth submitted per `io_uring` batch.
    #[must_use]
    pub const fn batch_cap(&self) -> usize {
        self.batch_cap
    }

    /// Number of currently in-flight async prefetch requests awaiting [`Self::collect_prefetch`].
    #[must_use]
    pub const fn pending_prefetch_count(&self) -> usize {
        self.pending_count
    }

    /// Submits up to `batch_cap` reads asynchronously (non-blocking under `io_uring`) so NVMe DMA
    /// overlaps with Layer-0 compute. Reap results with [`Self::collect_prefetch`].
    ///
    /// Returns the number of requests queued (`reqs.len().min(batch_cap)`).
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::InvalidArgument`] or [`CpuMoeError::MmapOutOfBounds`] on invalid
    /// requests, or [`CpuMoeError::Io`] if `io_uring` submission fails.
    pub fn submit_prefetch(&mut self, reqs: &[DirectReadReq]) -> Result<usize, CpuMoeError> {
        if self.pending_count > 0 {
            self.drain_pending_discard();
        }
        let count = reqs.len().min(self.batch_cap);
        if count == 0 {
            return Ok(0);
        }
        for (slot, &req) in reqs[..count].iter().enumerate() {
            self.pending_meta[slot] = self.validate_req(req)?;
        }
        self.pending_count = count;
        self.pending_submitted = false;

        #[cfg(target_os = "linux")]
        if let DirectIoBackend::IoUring(ref mut ring) = self.backend {
            let mut pushed = 0usize;
            for slot in 0..count {
                let meta = self.pending_meta[slot];
                let fd = self.files[meta.file_idx].file.as_raw_fd();
                let ptr = self.bounce.slot_ptr_mut(slot, self.slot_bytes);
                let sqe = io_uring::opcode::Read::new(
                    io_uring::types::Fd(fd),
                    ptr,
                    meta.aligned_len as u32,
                )
                .offset(meta.aligned_off)
                .build()
                .user_data(slot as u64);
                // SAFETY: `ptr` points into `self.bounce` (valid until `collect_prefetch` or `Drop`
                // reaps all CQEs) with length `meta.aligned_len <= self.slot_bytes`, and `fd`
                // stays open inside `self.files` for the lifetime of `self`.
                let push_res = unsafe { ring.submission().push(&sqe) };
                if push_res.is_err() {
                    break;
                }
                pushed += 1;
            }
            if pushed == 0 {
                self.pending_count = 0;
                return Err(CpuMoeError::Io(io::Error::other(
                    "io_uring submission queue unexpectedly full",
                )));
            }
            self.pending_count = pushed;
            submit_nonblocking(ring)?;
            self.pending_submitted = true;
            return Ok(pushed);
        }

        Ok(count)
    }

    /// Waits for all in-flight reads from [`Self::submit_prefetch`] and copies each exact unaligned
    /// row slice into `dst[i * dst_stride .. i * dst_stride + byte_len]`.
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::BufferLengthMismatch`] if `dst` is too small, or [`CpuMoeError::Io`]
    /// if any underlying read failed or returned fewer bytes than requested.
    pub fn collect_prefetch(
        &mut self,
        dst_stride: usize,
        dst: &mut [u8],
    ) -> Result<usize, CpuMoeError> {
        let count = self.pending_count;
        if count == 0 {
            return Ok(0);
        }
        let needed = count
            .checked_mul(dst_stride)
            .ok_or(CpuMoeError::InvalidArgument("dst length overflow"))?;
        if dst.len() < needed {
            self.drain_pending_discard();
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "direct_ple_dst",
                expected: needed,
                actual: dst.len(),
            });
        }
        let res = self.finish_pending_into_bounce(count);
        self.pending_count = 0;
        self.pending_submitted = false;
        res?;
        for slot in 0..count {
            let meta = self.pending_meta[slot];
            if dst_stride < meta.byte_len {
                return Err(CpuMoeError::BufferLengthMismatch {
                    what: "direct_ple_dst_stride",
                    expected: meta.byte_len,
                    actual: dst_stride,
                });
            }
            let src = self.bounce.slot_slice(slot, self.slot_bytes);
            let out = &mut dst[slot * dst_stride..slot * dst_stride + meta.byte_len];
            out.copy_from_slice(&src[meta.in_buf_off..meta.in_buf_off + meta.byte_len]);
        }
        Ok(count)
    }

    /// Reads all requests in `reqs` in batched `io_uring` chunks of up to `batch_cap`, writing
    /// request `i`'s exact unaligned bytes into `dst[i * dst_stride .. i * dst_stride + byte_len]`.
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::BufferLengthMismatch`], [`CpuMoeError::InvalidArgument`],
    /// [`CpuMoeError::MmapOutOfBounds`], or [`CpuMoeError::Io`] on validation or I/O failure.
    pub fn read_batch(
        &mut self,
        reqs: &[DirectReadReq],
        dst_stride: usize,
        dst: &mut [u8],
    ) -> Result<(), CpuMoeError> {
        if reqs.is_empty() {
            return Ok(());
        }
        let needed = reqs
            .len()
            .checked_mul(dst_stride)
            .ok_or(CpuMoeError::InvalidArgument("dst length overflow"))?;
        if dst.len() < needed {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "direct_ple_dst",
                expected: needed,
                actual: dst.len(),
            });
        }
        let mut off = 0usize;
        while off < reqs.len() {
            let queued = self.submit_prefetch(&reqs[off..])?;
            let out_slice = &mut dst[off * dst_stride..(off + queued) * dst_stride];
            let collected = self.collect_prefetch(dst_stride, out_slice)?;
            debug_assert_eq!(collected, queued);
            off += queued;
        }
        Ok(())
    }

    fn validate_req(&self, req: DirectReadReq) -> Result<PendingSlotMeta, CpuMoeError> {
        let shard = self
            .files
            .get(req.file_idx)
            .ok_or(CpuMoeError::InvalidArgument(
                "DirectReadReq file_idx out of range",
            ))?;
        if req.byte_len > self.max_row_bytes {
            return Err(CpuMoeError::InvalidArgument(
                "DirectReadReq byte_len exceeds max_row_bytes",
            ));
        }
        let end = req.byte_offset.checked_add(req.byte_len as u64).ok_or(
            CpuMoeError::MmapOutOfBounds {
                offset: req.byte_offset as usize,
                len: req.byte_len,
                file_len: shard.file_len as usize,
            },
        )?;
        if end > shard.file_len {
            return Err(CpuMoeError::MmapOutOfBounds {
                offset: req.byte_offset as usize,
                len: req.byte_len,
                file_len: shard.file_len as usize,
            });
        }
        let (aligned_off, aligned_len, in_buf_off) =
            align_direct_range(req.byte_offset, req.byte_len);
        if aligned_len > self.slot_bytes {
            return Err(CpuMoeError::InvalidArgument(
                "aligned direct read exceeds bounce slot size",
            ));
        }
        Ok(PendingSlotMeta {
            file_idx: req.file_idx,
            aligned_off,
            aligned_len,
            in_buf_off,
            byte_len: req.byte_len,
        })
    }

    fn finish_pending_into_bounce(&mut self, count: usize) -> Result<(), CpuMoeError> {
        #[cfg(target_os = "linux")]
        if let DirectIoBackend::IoUring(ref mut ring) = self.backend {
            if self.pending_submitted {
                let mut completed = 0usize;
                let mut first_err: Option<io::Error> = None;
                while completed < count {
                    let want = count - completed;
                    submit_and_wait_all(ring, want)?;
                    let mut cq = ring.completion();
                    for cqe in &mut cq {
                        completed += 1;
                        let slot = cqe.user_data() as usize;
                        let res = cqe.result();
                        if res < 0 {
                            if first_err.is_none() {
                                first_err = Some(io::Error::from_raw_os_error(-res));
                            }
                        } else if let Some(meta) = self.pending_meta.get(slot) {
                            let min_bytes = meta.in_buf_off + meta.byte_len;
                            if (res as usize) < min_bytes && first_err.is_none() {
                                first_err = Some(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "short O_DIRECT read: got {res} bytes, need at least {min_bytes}"
                                    ),
                                ));
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err.into());
                }
                return Ok(());
            }
        }

        for slot in 0..count {
            let meta = self.pending_meta[slot];
            let dst_ptr = self.bounce.slot_ptr_mut(slot, self.slot_bytes);
            pread_into_aligned(
                &self.files[meta.file_idx].file,
                dst_ptr,
                meta.aligned_len,
                meta.aligned_off,
                meta.in_buf_off + meta.byte_len,
            )?;
        }
        Ok(())
    }

    fn drain_pending_discard(&mut self) {
        let count = self.pending_count;
        if count > 0 {
            let _ = self.finish_pending_into_bounce(count);
            self.pending_count = 0;
            self.pending_submitted = false;
        }
    }
}

impl Drop for DirectPleReader {
    fn drop(&mut self) {
        // Reap every in-flight kernel read before `self.bounce` and `self.files` drop.
        self.drain_pending_discard();
    }
}

fn open_shard_direct(path: &Path) -> Result<OpenedShard, CpuMoeError> {
    let (file, direct_io) = open_direct_read(path)?;
    let file_len = file.metadata()?.len();
    Ok(OpenedShard {
        file,
        file_len,
        direct_io,
    })
}

fn pread_into_aligned(
    file: &File,
    dst_ptr: *mut u8,
    aligned_len: usize,
    aligned_off: u64,
    min_required: usize,
) -> Result<(), CpuMoeError> {
    #[cfg(target_os = "linux")]
    {
        let fd = file.as_raw_fd();
        let mut total = 0usize;
        while total < min_required {
            let rem = aligned_len.saturating_sub(total);
            if rem == 0 {
                break;
            }
            // SAFETY: `dst_ptr.add(total)` is inside the live 4 KiB-aligned bounce slot with at
            // least `rem` writable bytes, and `fd` is an open read-only file descriptor.
            let n = unsafe {
                libc::pread(
                    fd,
                    dst_ptr.add(total).cast::<libc::c_void>(),
                    rem,
                    (aligned_off + total as u64) as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err.into());
            }
            if n == 0 {
                break;
            }
            total += n as usize;
        }
        if total < min_required {
            return Err(CpuMoeError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("short pread: got {total} bytes, need at least {min_required}"),
            )));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(aligned_off))?;
        // SAFETY: `dst_ptr` points to a valid `aligned_len`-byte buffer.
        let buf = unsafe { std::slice::from_raw_parts_mut(dst_ptr, aligned_len) };
        let mut total = 0usize;
        while total < min_required {
            let n = clone.read(&mut buf[total..])?;
            if n == 0 {
                break;
            }
            total += n;
        }
        if total < min_required {
            return Err(CpuMoeError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read",
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn align_direct_range_and_slot_bytes_cover_4k_boundaries() {
        assert_eq!(direct_ple_slot_bytes(320), 8192);
        assert_eq!(direct_ple_slot_bytes(4096), 8192);
        assert_eq!(direct_ple_slot_bytes(5000), 12288);

        assert_eq!(align_direct_range(0, 320), (0, 4096, 0));
        assert_eq!(align_direct_range(4096, 320), (4096, 4096, 0));
        // Straddles the 4 KiB sector boundary (3968..4288 -> 2 sectors = 8192 B).
        assert_eq!(align_direct_range(3968, 320), (0, 8192, 3968));
        assert_eq!(align_direct_range(4095, 2), (0, 8192, 4095));
    }

    #[test]
    fn direct_ple_reader_handles_aligned_straddling_eof_and_async_prefetch() {
        let file_size: usize = 4096 * 3 + 512;
        let payload: Vec<u8> = (0..file_size)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5) ^ 0xA5) & 0xFF) as u8)
            .collect();
        let path =
            std::env::temp_dir().join(format!("xedeek-direct-ple-test-{}.bin", std::process::id()));
        let _guard = TempFileGuard(path.clone());
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&payload).unwrap();
            f.flush().unwrap();
        }

        let mut reader = DirectPleReader::open(&[path.as_path()], 320, 16).unwrap();
        assert_eq!(reader.file_count(), 1);
        assert_eq!(reader.file_len(0), Some(file_size as u64));

        // Cover: 4 KiB-aligned start, unaligned interior, 4 KiB-boundary straddle, and EOF tail.
        let reqs = [
            DirectReadReq {
                file_idx: 0,
                byte_offset: 0,
                byte_len: 320,
            },
            DirectReadReq {
                file_idx: 0,
                byte_offset: 777,
                byte_len: 320,
            },
            DirectReadReq {
                file_idx: 0,
                byte_offset: 3968,
                byte_len: 320,
            },
            DirectReadReq {
                file_idx: 0,
                byte_offset: (file_size - 320) as u64,
                byte_len: 320,
            },
        ];

        let mut dst = vec![0u8; reqs.len() * 320];
        reader.read_batch(&reqs, 320, &mut dst).unwrap();
        assert_eq!(&dst[0..320], &payload[0..320]);
        assert_eq!(&dst[320..640], &payload[777..777 + 320]);
        assert_eq!(&dst[640..960], &payload[3968..3968 + 320]);
        assert_eq!(&dst[960..1280], &payload[file_size - 320..file_size]);

        // Async 2-phase Layer-0 prefetch + collect matches synchronous batch identically.
        let queued = reader.submit_prefetch(&reqs).unwrap();
        assert_eq!(queued, 4);
        assert_eq!(reader.pending_prefetch_count(), 4);
        let mut async_dst = vec![0u8; reqs.len() * 320];
        let collected = reader.collect_prefetch(320, &mut async_dst).unwrap();
        assert_eq!(collected, 4);
        assert_eq!(reader.pending_prefetch_count(), 0);
        assert_eq!(async_dst, dst);

        // Out-of-bounds read is rejected cleanly before submitting any SQE.
        let oob = [DirectReadReq {
            file_idx: 0,
            byte_offset: (file_size - 100) as u64,
            byte_len: 320,
        }];
        assert!(reader.read_batch(&oob, 320, &mut dst[..320]).is_err());
    }
}
