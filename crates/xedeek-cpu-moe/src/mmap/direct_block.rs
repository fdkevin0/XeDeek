//! Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader & writer for L2 NVMe
//! KV block pools.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use super::apst::touch_io_activity;
use super::direct_io::{
    open_direct_read, open_direct_write, pread_at_least, AlignedDmaPool, DirectIoBackend, IoDir,
    DIRECT_IO_ALIGN,
};
use crate::error::CpuMoeError;

/// Alignment granularity in bytes for `O_DIRECT` block files (`4 KiB`).
pub const DIRECT_BLOCK_ALIGN: usize = DIRECT_IO_ALIGN;
/// Default concurrent `io_uring` queue depth for batched L3 block I/O (`16`, ~16 MiB DMA pool at 1 MiB blocks).
pub const DIRECT_BLOCK_DEFAULT_QD: usize = 16;

/// One 4 KiB-aligned atomic block write request.
#[derive(Debug, Clone, Copy)]
pub struct DirectBlockWrite<'a> {
    /// Final destination path (written via sibling `.tmp` + atomic rename).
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

struct PendingBlockRead {
    file: File,
    aligned_off: u64,
    aligned_len: usize,
    req_offset_in_aligned: usize,
    req_len: usize,
}

/// Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader and writer.
pub struct DirectBlockIo {
    queue_depth: usize,
    bounce: AlignedDmaPool,
    backend: DirectIoBackend,
    activity_tracker: Option<Arc<AtomicU64>>,
    pending_reads: Vec<PendingBlockRead>,
    pending_slot_bytes: usize,
    pending_submitted: bool,
}

impl DirectBlockIo {
    /// Initializes a reusable `DirectBlockIo` engine with `queue_depth` concurrent `io_uring`
    /// slots and an initial 4 KiB-aligned DMA bounce buffer of `queue_depth * initial_slot_bytes`.
    pub fn new(queue_depth: usize, initial_slot_bytes: usize) -> Result<Self, CpuMoeError> {
        Self::new_internal(queue_depth, initial_slot_bytes, None)
    }

    /// Initializes a reusable `DirectBlockIo` engine pre-wired to a shared NVMe I/O activity
    /// tracker updated on every synchronous or async I/O.
    pub fn new_with_activity_tracker(
        queue_depth: usize,
        initial_slot_bytes: usize,
        tracker: Arc<AtomicU64>,
    ) -> Result<Self, CpuMoeError> {
        Self::new_internal(queue_depth, initial_slot_bytes, Some(tracker))
    }

    fn new_internal(
        queue_depth: usize,
        initial_slot_bytes: usize,
        activity_tracker: Option<Arc<AtomicU64>>,
    ) -> Result<Self, CpuMoeError> {
        let qd = queue_depth.clamp(1, 256);
        let (bounce, _) = AlignedDmaPool::new_slots(qd, initial_slot_bytes)?;
        Ok(Self {
            queue_depth: qd,
            bounce,
            backend: DirectIoBackend::new(qd),
            activity_tracker,
            pending_reads: Vec::with_capacity(qd),
            pending_slot_bytes: 0,
            pending_submitted: false,
        })
    }

    /// Attaches a shared NVMe I/O activity tracker updated on every synchronous or async I/O.
    pub fn set_activity_tracker(&mut self, tracker: Arc<AtomicU64>) {
        self.activity_tracker = Some(tracker);
    }

    /// Returns `true` when `io_uring` submissions are active (false on `pread`/`pwrite` fallback).
    #[must_use]
    pub const fn is_io_uring_active(&self) -> bool {
        self.backend.is_io_uring()
    }

    /// Number of currently pending asynchronous block reads awaiting [`Self::reap_read_blocks_async`].
    #[must_use]
    pub fn pending_async_reads(&self) -> usize {
        self.pending_reads.len()
    }

    /// Submits up to `queue_depth` aligned block reads asynchronously via `io_uring` (or queues
    /// them for `pread` on the `Fallback` backend). Reap results with [`Self::reap_read_blocks_async`].
    pub fn submit_read_blocks_async(
        &mut self,
        reqs: &[DirectBlockRead<'_>],
    ) -> Result<usize, CpuMoeError> {
        if !self.pending_reads.is_empty() {
            self.drain_pending_discard();
        }
        let count = reqs.len().min(self.queue_depth);
        if count == 0 {
            return Ok(0);
        }
        let mut opened = Vec::with_capacity(count);
        let mut max_len = 0usize;
        for r in &reqs[..count] {
            validate_block_len(
                r.expected_len,
                "DirectBlockRead expected_len must be a positive multiple of 4096",
            )?;
            let file = open_validated_block_read(r.path, r.expected_len)?;
            max_len = max_len.max(r.expected_len);
            opened.push(PendingBlockRead {
                file,
                aligned_off: 0,
                aligned_len: r.expected_len,
                req_offset_in_aligned: 0,
                req_len: r.expected_len,
            });
        }

        let slot_bytes = self.bounce.ensure_slots(count, max_len)?;
        self.pending_reads = opened;
        self.pending_slot_bytes = slot_bytes;
        self.pending_submitted = false;

        let meta_iter = self
            .pending_reads
            .iter()
            .map(|m| (&m.file, m.aligned_off, m.aligned_len));
        // SAFETY: `self.bounce` and `self.pending_reads` (owning every submitted `File`) stay live
        // and unmodified until drained in `reap_read_blocks_async`, any subsequent I/O method, or `Drop`.
        match unsafe {
            self.backend
                .submit_async_reads(&mut self.bounce, slot_bytes, meta_iter)
        } {
            Ok(Some(pushed)) => {
                self.pending_reads.truncate(pushed);
                self.pending_submitted = true;
                touch_io_activity(self.activity_tracker.as_ref());
                Ok(pushed)
            }
            Ok(None) => {
                touch_io_activity(self.activity_tracker.as_ref());
                Ok(count)
            }
            Err(err) => {
                self.pending_reads.clear();
                Err(err)
            }
        }
    }

    /// Reaps all pending asynchronous block reads from [`Self::submit_read_blocks_async`] and
    /// copies each exact read slice into the corresponding `out_bufs[i]`.
    pub fn reap_read_blocks_async(
        &mut self,
        out_bufs: &mut [&mut [u8]],
    ) -> Result<(), CpuMoeError> {
        let count = self.pending_reads.len();
        if out_bufs.len() != count {
            self.drain_pending_discard();
            return Err(CpuMoeError::InvalidArgument(
                "DirectBlockIo reap out_bufs length must match pending async reads",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let res = self.finish_pending_into_bounce();
        let pending = std::mem::take(&mut self.pending_reads);
        self.pending_submitted = false;
        res?;

        for (slot, (meta, dst)) in pending.iter().zip(out_bufs.iter_mut()).enumerate() {
            if dst.len() < meta.req_len {
                return Err(CpuMoeError::BufferLengthMismatch {
                    what: "direct_block_async_out",
                    expected: meta.req_len,
                    actual: dst.len(),
                });
            }
            let src = self.bounce.slot_slice(slot, self.pending_slot_bytes);
            let start = meta.req_offset_in_aligned;
            dst[..meta.req_len].copy_from_slice(&src[start..start + meta.req_len]);
        }
        Ok(())
    }

    /// Atomically writes a batch of 4 KiB-aligned block files via `O_DIRECT` + `io_uring`.
    pub fn write_blocks_batch(
        &mut self,
        writes: &[DirectBlockWrite<'_>],
    ) -> Result<(), CpuMoeError> {
        if !self.pending_reads.is_empty() {
            self.drain_pending_discard();
        }
        for w in writes {
            validate_block_len(
                w.data.len(),
                "DirectBlockWrite data length must be a positive multiple of 4096",
            )?;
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
        if !self.pending_reads.is_empty() {
            self.drain_pending_discard();
        }
        if reads.len() != out.len() {
            return Err(CpuMoeError::InvalidArgument(
                "DirectBlockRead slice length must match out slice length",
            ));
        }
        for r in reads {
            validate_block_len(
                r.expected_len,
                "DirectBlockRead expected_len must be a positive multiple of 4096",
            )?;
        }
        for (r_chunk, o_chunk) in reads
            .chunks(self.queue_depth)
            .zip(out.chunks_mut(self.queue_depth))
        {
            self.read_chunk(r_chunk, o_chunk)?;
        }
        Ok(())
    }

    fn finish_pending_into_bounce(&mut self) -> Result<(), CpuMoeError> {
        let count = self.pending_reads.len();
        let res = if self.pending_submitted {
            let pending = &self.pending_reads;
            self.backend.reap_async_reads(count, |slot| {
                pending
                    .get(slot)
                    .map(|m| m.req_offset_in_aligned + m.req_len)
            })
        } else {
            let mut err = Ok(());
            for (slot, meta) in self.pending_reads.iter().enumerate() {
                let buf =
                    &mut self.bounce.slot_mut(slot, self.pending_slot_bytes)[..meta.aligned_len];
                if let Err(io_err) = pread_at_least(
                    &meta.file,
                    meta.aligned_off,
                    buf,
                    meta.req_offset_in_aligned + meta.req_len,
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
        if !self.pending_reads.is_empty() {
            let _ = self.finish_pending_into_bounce();
            self.pending_reads.clear();
            self.pending_submitted = false;
        }
    }

    fn write_chunk(&mut self, chunk: &[DirectBlockWrite<'_>]) -> Result<(), CpuMoeError> {
        let max_len = chunk.iter().map(|w| w.data.len()).max().unwrap_or(0);
        let slot_bytes = self.bounce.ensure_slots(chunk.len(), max_len)?;

        let mut opened: Vec<(Option<File>, PathBuf, &Path, usize)> =
            Vec::with_capacity(chunk.len());
        for (i, w) in chunk.iter().enumerate() {
            if let Some(parent) = w.path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            let tmp_path = tmp_path_for(w.path);
            let file = match open_direct_write(&tmp_path) {
                Ok(f) => f,
                Err(err) => {
                    cleanup_opened_tmps(&mut opened);
                    return Err(err.into());
                }
            };
            self.bounce.slot_mut(i, slot_bytes)[..w.data.len()].copy_from_slice(w.data);
            opened.push((Some(file), tmp_path, w.path, w.data.len()));
        }

        let refs: Vec<(&File, usize)> = opened
            .iter()
            .filter_map(|(f, _, _, len)| f.as_ref().map(|file| (file, *len)))
            .collect();
        if let Err(err) =
            self.backend
                .run_rw_batch(IoDir::Write, &mut self.bounce, slot_bytes, &refs)
        {
            cleanup_opened_tmps(&mut opened);
            return Err(err);
        }
        touch_io_activity(self.activity_tracker.as_ref());

        // L3 `.blk` files are rebuildable cache entries verified by `XDKBLK01` checksum + SHA-256
        // on load; skip per-file `fdatasync` so checkpoints commit at NVMe bandwidth.
        for (file, _, _, _) in &mut opened {
            file.take();
        }
        for (idx, (_, tmp, dst, _)) in opened.iter().enumerate() {
            if let Err(err) = fs::rename(tmp, dst) {
                for (_, rem_tmp, _, _) in &opened[idx..] {
                    let _ = fs::remove_file(rem_tmp);
                }
                return Err(err.into());
            }
        }
        Ok(())
    }

    fn read_chunk(
        &mut self,
        chunk: &[DirectBlockRead<'_>],
        out: &mut [Vec<u8>],
    ) -> Result<(), CpuMoeError> {
        let max_len = chunk.iter().map(|r| r.expected_len).max().unwrap_or(0);
        let slot_bytes = self.bounce.ensure_slots(chunk.len(), max_len)?;

        let mut files: Vec<(File, usize)> = Vec::with_capacity(chunk.len());
        for r in chunk {
            let file = open_validated_block_read(r.path, r.expected_len)?;
            files.push((file, r.expected_len));
        }

        let refs: Vec<(&File, usize)> = files.iter().map(|(f, len)| (f, *len)).collect();
        self.backend
            .run_rw_batch(IoDir::Read, &mut self.bounce, slot_bytes, &refs)?;
        touch_io_activity(self.activity_tracker.as_ref());
        for (idx, (_, expected_len)) in files.iter().enumerate() {
            let src = &self.bounce.slot_slice(idx, slot_bytes)[..*expected_len];
            out[idx].resize(*expected_len, 0);
            out[idx].copy_from_slice(src);
        }
        Ok(())
    }
}

impl Drop for DirectBlockIo {
    fn drop(&mut self) {
        // Reap every in-flight kernel read before `self.bounce` and `self.pending_reads` drop.
        self.drain_pending_discard();
    }
}

fn open_validated_block_read(path: &Path, expected_len: usize) -> Result<File, CpuMoeError> {
    let (file, _) = open_direct_read(path)?;
    let len = file.metadata()?.len();
    if len < expected_len as u64 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "block {} shorter than expected ({len} < {expected_len})",
                path.display()
            ),
        )
        .into());
    }
    Ok(file)
}

fn validate_block_len(len: usize, msg: &'static str) -> Result<(), CpuMoeError> {
    if len == 0 || !len.is_multiple_of(DIRECT_BLOCK_ALIGN) {
        return Err(CpuMoeError::InvalidArgument(msg));
    }
    Ok(())
}

fn tmp_path_for(dst: &Path) -> PathBuf {
    let mut os = dst.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn cleanup_opened_tmps(opened: &mut [(Option<File>, PathBuf, &Path, usize)]) {
    for (file, tmp, _, _) in opened {
        file.take();
        let _ = fs::remove_file(tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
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
        let (p0, p1, p2) = (
            dir.join("sub0").join("b0.blk"),
            dir.join("sub1").join("b1.blk"),
            dir.join("sub2").join("b2.blk"),
        );
        let b0: Vec<u8> = (0..8192usize).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        let b1: Vec<u8> = (0..12_288usize)
            .map(|i| ((i * 13 + 3) & 0xff) as u8)
            .collect();
        let b2: Vec<u8> = (0..4096usize)
            .map(|i| ((i * 29 + 5) & 0xff) as u8)
            .collect();

        assert!(io_engine
            .write_blocks_batch(&[DirectBlockWrite {
                path: &p0,
                data: &[1u8; 100]
            }])
            .is_err());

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

        let mut outs = vec![Vec::new(); 3];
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

        let f = OpenOptions::new().write(true).open(&p0).unwrap();
        f.set_len(4096).unwrap();
        drop(f);
        let mut trunc_out = vec![Vec::new()];
        assert!(io_engine
            .read_blocks_batch(
                &[DirectBlockRead {
                    path: &p0,
                    expected_len: b0.len()
                }],
                &mut trunc_out,
            )
            .is_err());
    }

    #[test]
    fn direct_block_io_async_submit_reap_activity_tracker_and_drop_while_pending() {
        static NEXT_ASYNC_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ASYNC_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "xedeek_direct_block_async_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let _guard = TempDirGuard(dir.clone());

        let (p0, p1) = (dir.join("a0.blk"), dir.join("a1.blk"));
        let b0: Vec<u8> = (0..8192usize)
            .map(|i| ((i.wrapping_mul(11) ^ 0x5A) & 0xff) as u8)
            .collect();
        let b1: Vec<u8> = (0..4096usize)
            .map(|i| ((i.wrapping_mul(17) ^ 0xA5) & 0xff) as u8)
            .collect();

        let tracker = crate::mmap::new_io_activity_tracker();
        let mut io_engine = DirectBlockIo::new(4, DIRECT_BLOCK_ALIGN).expect("new io");
        io_engine.set_activity_tracker(Arc::clone(&tracker));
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
            ])
            .expect("write blocks");
        assert!(tracker.load(Ordering::Acquire) > 0);

        let reqs = [
            DirectBlockRead {
                path: &p0,
                expected_len: b0.len(),
            },
            DirectBlockRead {
                path: &p1,
                expected_len: b1.len(),
            },
        ];
        assert_eq!(
            io_engine.submit_read_blocks_async(&reqs).expect("submit"),
            2
        );
        assert_eq!(io_engine.pending_async_reads(), 2);

        let mut out0 = vec![0u8; b0.len()];
        let mut out1 = vec![0u8; b1.len()];
        let mut bufs: [&mut [u8]; 2] = [&mut out0, &mut out1];
        io_engine.reap_read_blocks_async(&mut bufs).expect("reap");
        assert_eq!(io_engine.pending_async_reads(), 0);
        assert_eq!(out0, b0);
        assert_eq!(out1, b1);

        // Mismatched `out_bufs` drains pending SQEs cleanly instead of leaving stale state.
        assert_eq!(
            io_engine.submit_read_blocks_async(&reqs).expect("submit2"),
            2
        );
        let mut short_bufs: [&mut [u8]; 1] = [&mut out0];
        assert!(io_engine.reap_read_blocks_async(&mut short_bufs).is_err());
        assert_eq!(io_engine.pending_async_reads(), 0);

        // Dropping while async reads are still pending drains in-flight SQEs safely.
        assert_eq!(
            io_engine
                .submit_read_blocks_async(&reqs[..1])
                .expect("submit3"),
            1
        );
        assert_eq!(io_engine.pending_async_reads(), 1);
        drop(io_engine);
    }
}
