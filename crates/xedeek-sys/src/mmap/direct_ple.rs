//! Quarantined `O_DIRECT` + `io_uring` batched reader for large HuggingFace PLE safetensors shards.
//!
//! Bypasses the Linux Page Cache (`O_DIRECT`) so multi-tens-of-GiB PLE tables never evict
//! resident cold-expert heap banks, submitting up to [`DIRECT_PLE_MAX_BATCH`] sector-aligned reads
//! in a single `io_uring` batch (with automatic `tmpfs` non-`O_DIRECT` and `pread` fallbacks for
//! restricted sandboxes and unit tests).

use std::fs::File;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use super::apst::touch_io_activity;
use super::direct_io::{
    open_direct_read, pread_at_least, AlignedDmaPool, DirectIoBackend, DIRECT_IO_ALIGN,
};
use crate::error::SysError;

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
    (
        aligned_off,
        (aligned_end - aligned_off) as usize,
        in_buf_off,
    )
}

/// Batched `O_DIRECT` + `io_uring` shard reader with reusable 4 KiB-aligned DMA bounce buffers.
pub struct DirectPleReader {
    files: Vec<OpenedShard>,
    bounce: AlignedDmaPool,
    slot_bytes: usize,
    max_row_bytes: usize,
    batch_cap: usize,
    backend: DirectIoBackend,
    activity_tracker: Option<Arc<AtomicU64>>,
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
    /// Returns [`SysError::InvalidArgument`] if `paths` is empty or `max_row_bytes == 0`,
    /// or [`SysError::Io`] if opening a shard file fails.
    pub fn open<P: AsRef<Path>>(
        paths: &[P],
        max_row_bytes: usize,
        batch_cap: usize,
    ) -> Result<Self, SysError> {
        if paths.is_empty() {
            return Err(SysError::InvalidArgument(
                "DirectPleReader requires at least one shard path",
            ));
        }
        if max_row_bytes == 0 {
            return Err(SysError::InvalidArgument(
                "DirectPleReader max_row_bytes must be positive",
            ));
        }
        let cap = batch_cap.clamp(1, DIRECT_PLE_MAX_BATCH);
        let (bounce, slot_bytes) =
            AlignedDmaPool::new_slots(cap, direct_ple_slot_bytes(max_row_bytes))?;

        let mut files = Vec::with_capacity(paths.len());
        for p in paths {
            let (file, direct_io) = open_direct_read(p.as_ref())?;
            let file_len = file.metadata()?.len();
            files.push(OpenedShard {
                file,
                file_len,
                direct_io,
            });
        }
        Ok(Self {
            files,
            bounce,
            slot_bytes,
            max_row_bytes,
            batch_cap: cap,
            backend: DirectIoBackend::new(cap),
            activity_tracker: None,
            pending_meta: vec![PendingSlotMeta::default(); cap],
            pending_count: 0,
            pending_submitted: false,
        })
    }

    /// Attaches a shared NVMe I/O activity tracker updated on reads and async prefetches.
    pub fn set_activity_tracker(&mut self, tracker: Arc<AtomicU64>) {
        self.activity_tracker = Some(tracker);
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
    pub fn submit_prefetch(&mut self, reqs: &[DirectReadReq]) -> Result<usize, SysError> {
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

        let files = &self.files;
        let meta_iter = self.pending_meta[..count]
            .iter()
            .map(|m| (&files[m.file_idx].file, m.aligned_off, m.aligned_len));
        // SAFETY: `self.bounce` and `self.files` live on `self` and are drained in
        // `collect_prefetch`, subsequent `submit_prefetch`, and `Drop::drop` before deallocation.
        match unsafe {
            self.backend
                .submit_async_reads(&mut self.bounce, self.slot_bytes, meta_iter)
        } {
            Ok(Some(pushed)) => {
                self.pending_count = pushed;
                self.pending_submitted = true;
                touch_io_activity(self.activity_tracker.as_ref());
                Ok(pushed)
            }
            Ok(None) => {
                touch_io_activity(self.activity_tracker.as_ref());
                Ok(count)
            }
            Err(err) => {
                self.pending_count = 0;
                Err(err)
            }
        }
    }

    /// Waits for all in-flight reads from [`Self::submit_prefetch`] and copies each exact unaligned
    /// row slice into `dst[i * dst_stride .. i * dst_stride + byte_len]`.
    pub fn collect_prefetch(
        &mut self,
        dst_stride: usize,
        dst: &mut [u8],
    ) -> Result<usize, SysError> {
        let count = self.pending_count;
        if count == 0 {
            return Ok(0);
        }
        if let Err(err) = check_dst_capacity(count, dst_stride, dst.len()) {
            self.drain_pending_discard();
            return Err(err);
        }
        let res = self.finish_pending_into_bounce(count);
        self.pending_count = 0;
        self.pending_submitted = false;
        res?;
        for slot in 0..count {
            let meta = self.pending_meta[slot];
            if dst_stride < meta.byte_len {
                return Err(SysError::BufferLengthMismatch {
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
    pub fn read_batch(
        &mut self,
        reqs: &[DirectReadReq],
        dst_stride: usize,
        dst: &mut [u8],
    ) -> Result<(), SysError> {
        if reqs.is_empty() {
            return Ok(());
        }
        check_dst_capacity(reqs.len(), dst_stride, dst.len())?;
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

    fn validate_req(&self, req: DirectReadReq) -> Result<PendingSlotMeta, SysError> {
        let shard = self
            .files
            .get(req.file_idx)
            .ok_or(SysError::InvalidArgument(
                "DirectReadReq file_idx out of range",
            ))?;
        if req.byte_len > self.max_row_bytes {
            return Err(SysError::InvalidArgument(
                "DirectReadReq byte_len exceeds max_row_bytes",
            ));
        }
        let oob = || SysError::MmapOutOfBounds {
            offset: req.byte_offset as usize,
            len: req.byte_len,
            file_len: shard.file_len as usize,
        };
        let end = req
            .byte_offset
            .checked_add(req.byte_len as u64)
            .ok_or_else(oob)?;
        if end > shard.file_len {
            return Err(oob());
        }
        let (aligned_off, aligned_len, in_buf_off) =
            align_direct_range(req.byte_offset, req.byte_len);
        if aligned_len > self.slot_bytes {
            return Err(SysError::InvalidArgument(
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

    fn finish_pending_into_bounce(&mut self, count: usize) -> Result<(), SysError> {
        let res = if self.pending_submitted {
            let pending = &self.pending_meta;
            self.backend.reap_async_reads(count, |slot| {
                pending.get(slot).map(|m| m.in_buf_off + m.byte_len)
            })
        } else {
            let mut err = Ok(());
            for slot in 0..count {
                let meta = self.pending_meta[slot];
                let buf = &mut self.bounce.slot_mut(slot, self.slot_bytes)[..meta.aligned_len];
                if let Err(io_err) = pread_at_least(
                    &self.files[meta.file_idx].file,
                    meta.aligned_off,
                    buf,
                    meta.in_buf_off + meta.byte_len,
                ) {
                    err = Err(io_err.into());
                    break;
                }
            }
            err
        };
        touch_io_activity(self.activity_tracker.as_ref());
        res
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

fn check_dst_capacity(count: usize, dst_stride: usize, dst_len: usize) -> Result<(), SysError> {
    let needed = count
        .checked_mul(dst_stride)
        .ok_or(SysError::InvalidArgument("dst length overflow"))?;
    if dst_len < needed {
        return Err(SysError::BufferLengthMismatch {
            what: "direct_ple_dst",
            expected: needed,
            actual: dst_len,
        });
    }
    Ok(())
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
        let tracker = crate::mmap::new_io_activity_tracker();
        reader.set_activity_tracker(Arc::clone(&tracker));
        assert_eq!(reader.file_count(), 1);
        assert_eq!(reader.file_len(0), Some(file_size as u64));

        let req = |byte_offset, byte_len| DirectReadReq {
            file_idx: 0,
            byte_offset,
            byte_len,
        };
        let reqs = [
            req(0, 320),
            req(777, 320),
            req(3968, 320),
            req((file_size - 320) as u64, 320),
        ];

        let mut dst = vec![0u8; reqs.len() * 320];
        reader.read_batch(&reqs, 320, &mut dst).unwrap();
        assert_eq!(&dst[0..320], &payload[0..320]);
        assert_eq!(&dst[320..640], &payload[777..777 + 320]);
        assert_eq!(&dst[640..960], &payload[3968..3968 + 320]);
        assert_eq!(&dst[960..1280], &payload[file_size - 320..file_size]);

        assert_eq!(reader.submit_prefetch(&reqs).unwrap(), 4);
        assert_eq!(reader.pending_prefetch_count(), 4);
        let mut async_dst = vec![0u8; reqs.len() * 320];
        assert_eq!(reader.collect_prefetch(320, &mut async_dst).unwrap(), 4);
        assert_eq!(reader.pending_prefetch_count(), 0);
        assert_eq!(async_dst, dst);
        assert!(tracker.load(std::sync::atomic::Ordering::Acquire) > 0);

        let oob = [req((file_size - 100) as u64, 320)];
        assert!(reader.read_batch(&oob, 320, &mut dst[..320]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn direct_ple_reader_and_readonly_mmap_follow_relative_hf_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("models--org--ple/blobs");
        let snap_ngram = dir
            .path()
            .join("models--org--ple/snapshots/0123456789abcdef/ngram");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap_ngram).unwrap();

        let file_size: usize = 4096 * 2 + 256;
        let payload: Vec<u8> = (0..file_size)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let blob_path = blobs.join("deadbeef01234567");
        std::fs::write(&blob_path, &payload).unwrap();

        let symlink_path = snap_ngram.join("ple-shard.bin");
        std::os::unix::fs::symlink("../../../blobs/deadbeef01234567", &symlink_path).unwrap();

        let mmap = crate::mmap::ReadOnlyMmap::open(&symlink_path).unwrap();
        assert_eq!(mmap.as_bytes(), payload.as_slice());

        let mut reader = DirectPleReader::open(&[symlink_path.as_path()], 320, 8).unwrap();
        assert_eq!(reader.file_len(0), Some(file_size as u64));
        let reqs = [
            DirectReadReq {
                file_idx: 0,
                byte_offset: 0,
                byte_len: 320,
            },
            DirectReadReq {
                file_idx: 0,
                byte_offset: 3968,
                byte_len: 320,
            },
        ];
        let mut dst = vec![0u8; 640];
        reader.read_batch(&reqs, 320, &mut dst).unwrap();
        assert_eq!(&dst[0..320], &payload[0..320]);
        assert_eq!(&dst[320..640], &payload[3968..3968 + 320]);
    }
}
