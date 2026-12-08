//! Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader & writer for L3 NVMe
//! KV block pools.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use super::direct_io::{
    open_direct_read, open_direct_write, AlignedDmaPool, DirectIoBackend, IoDir, DIRECT_IO_ALIGN,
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

/// Quarantined 4 KiB-aligned `O_DIRECT` + `io_uring` batched block reader and writer.
pub struct DirectBlockIo {
    queue_depth: usize,
    bounce: AlignedDmaPool,
    backend: DirectIoBackend,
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
        Ok(Self {
            queue_depth: qd,
            bounce: AlignedDmaPool::new(total)?,
            backend: DirectIoBackend::new(qd),
        })
    }

    /// Returns `true` when `io_uring` submissions are active (false on `pread`/`pwrite` fallback).
    #[must_use]
    pub const fn is_io_uring_active(&self) -> bool {
        self.backend.is_io_uring()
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

    fn ensure_chunk_slots(&mut self, count: usize, max_len: usize) -> Result<usize, CpuMoeError> {
        let slot_bytes = max_len
            .max(DIRECT_BLOCK_ALIGN)
            .next_multiple_of(DIRECT_BLOCK_ALIGN);
        let needed = count
            .checked_mul(slot_bytes)
            .ok_or(CpuMoeError::InvalidArgument(
                "DirectBlockIo buffer overflow",
            ))?;
        self.bounce.ensure_size(needed)?;
        Ok(slot_bytes)
    }

    fn write_chunk(&mut self, chunk: &[DirectBlockWrite<'_>]) -> Result<(), CpuMoeError> {
        let max_len = chunk.iter().map(|w| w.data.len()).max().unwrap_or(0);
        let slot_bytes = self.ensure_chunk_slots(chunk.len(), max_len)?;

        let mut opened: Vec<(File, PathBuf, &Path, usize)> = Vec::with_capacity(chunk.len());
        for (i, w) in chunk.iter().enumerate() {
            if let Some(parent) = w.path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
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

        let refs: Vec<(&File, usize)> = opened.iter().map(|(f, _, _, len)| (f, *len)).collect();
        if let Err(err) =
            self.backend
                .run_rw_batch(IoDir::Write, &mut self.bounce, slot_bytes, &refs)
        {
            cleanup_opened_tmps(opened);
            return Err(err);
        }

        // L3 `.blk` files are rebuildable cache entries verified by `XDKBLK01` checksum + SHA-256
        // on load; skip per-file `fdatasync` so checkpoints commit at NVMe bandwidth.
        let rename_pairs: Vec<(PathBuf, &Path)> = opened
            .into_iter()
            .map(|(file, tmp, dst, _)| {
                drop(file);
                (tmp, dst)
            })
            .collect();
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

    fn read_chunk(
        &mut self,
        chunk: &[DirectBlockRead<'_>],
        out: &mut [Vec<u8>],
    ) -> Result<(), CpuMoeError> {
        let max_len = chunk.iter().map(|r| r.expected_len).max().unwrap_or(0);
        let slot_bytes = self.ensure_chunk_slots(chunk.len(), max_len)?;

        let mut files: Vec<(File, usize)> = Vec::with_capacity(chunk.len());
        for r in chunk {
            let (file, _) = open_direct_read(r.path)?;
            let len = file.metadata()?.len();
            if len < r.expected_len as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "block {} shorter than expected ({len} < {})",
                        r.path.display(),
                        r.expected_len
                    ),
                )
                .into());
            }
            files.push((file, r.expected_len));
        }

        let refs: Vec<(&File, usize)> = files.iter().map(|(f, len)| (f, *len)).collect();
        self.backend
            .run_rw_batch(IoDir::Read, &mut self.bounce, slot_bytes, &refs)?;
        for (idx, (_, expected_len)) in files.iter().enumerate() {
            let src = &self.bounce.slot_slice(idx, slot_bytes)[..*expected_len];
            out[idx].resize(*expected_len, 0);
            out[idx].copy_from_slice(src);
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
}
