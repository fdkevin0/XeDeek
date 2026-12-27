//! Quarantined Linux `O_DIRECT` + `io_uring` file reader for zero-copy `USERPTR` transfers.
//!
//! Reads `4 KiB`-aligned disk extents straight into a caller-owned `4 KiB`-aligned host
//! buffer (such as [`super::XeUserptrBuffer`]) with zero intermediate Linux Page Cache or
//! CPU staging copies.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use io_uring::{opcode, types, IoUring};

use crate::error::{L0Error, L0Result};

use super::device::PAGE_ALIGN_4K;

/// Linux `O_DIRECT` flag on x86_64/arm64 (`0o40000` / `0x4000`).
const LINUX_O_DIRECT: i32 = 0x4000;
/// Linux `O_CLOEXEC` flag (`0o2000000` / `0x80000`).
const LINUX_O_CLOEXEC: i32 = 0x8_0000;

/// Create/truncate `path` and write `data` (`4 KiB`-aligned address & length) via `O_DIRECT`,
/// followed by `sync_all`, ensuring zero Linux Page Cache residency.
pub fn write_o_direct_file(path: &Path, data: &[u8]) -> L0Result<()> {
    let align = PAGE_ALIGN_4K as usize;
    if data.is_empty()
        || !data.len().is_multiple_of(align)
        || !(data.as_ptr() as usize).is_multiple_of(align)
    {
        return Err(L0Error::InvalidArgument(format!(
            "O_DIRECT write buffer (ptr=0x{:x}, len={}) must be non-zero and 4 KiB aligned",
            data.as_ptr() as usize,
            data.len()
        )));
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(LINUX_O_DIRECT | LINUX_O_CLOEXEC)
        .open(path)?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}

/// Open `path` read-only with `O_DIRECT | O_CLOEXEC` (fails if filesystem rejects `O_DIRECT`).
pub fn open_o_direct_read(path: &Path) -> L0Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(LINUX_O_DIRECT | LINUX_O_CLOEXEC)
        .open(path)?;
    Ok(file)
}

/// Reusable Linux `io_uring` submission ring for concurrent `O_DIRECT` reads directly
/// into `4 KiB`-aligned host or `USERPTR`-bound buffers.
pub struct IoUringDirectReader {
    ring: IoUring,
    queue_depth: usize,
}

impl IoUringDirectReader {
    /// Initialize an `io_uring` ring with `queue_depth` concurrent submission slots.
    pub fn new(queue_depth: u32) -> L0Result<Self> {
        if queue_depth == 0 {
            return Err(L0Error::InvalidArgument(
                "io_uring queue_depth must be > 0".into(),
            ));
        }
        let ring = IoUring::new(queue_depth)?;
        Ok(Self {
            ring,
            queue_depth: queue_depth as usize,
        })
    }

    /// Read `dst.len()` bytes starting at file offset `0` via concurrent `io_uring` `O_DIRECT`
    /// SQEs of size `chunk_bytes` directly into `dst` (which must be `4 KiB`-aligned).
    pub fn read_exact_into(
        &mut self,
        file: &File,
        dst: &mut [u8],
        chunk_bytes: usize,
    ) -> L0Result<()> {
        let align = PAGE_ALIGN_4K as usize;
        if dst.is_empty()
            || !dst.len().is_multiple_of(align)
            || !(dst.as_ptr() as usize).is_multiple_of(align)
        {
            return Err(L0Error::InvalidArgument(format!(
                "io_uring O_DIRECT dst (ptr=0x{:x}, len={}) must be non-zero and 4 KiB aligned",
                dst.as_ptr() as usize,
                dst.len()
            )));
        }
        if chunk_bytes == 0 || !chunk_bytes.is_multiple_of(align) {
            return Err(L0Error::InvalidArgument(format!(
                "io_uring chunk_bytes {chunk_bytes} must be a non-zero multiple of 4096"
            )));
        }

        let fd = types::Fd(file.as_raw_fd());
        let total = dst.len();
        let base_ptr = dst.as_mut_ptr();
        let mut offset = 0usize;

        while offset < total {
            let mut in_flight = 0usize;
            while offset < total && in_flight < self.queue_depth {
                let len = (total - offset).min(chunk_bytes);
                let len_u32 = u32::try_from(len)
                    .map_err(|_| L0Error::InvalidArgument("chunk len exceeds u32::MAX".into()))?;
                // SAFETY: `offset + len <= total`, so `base_ptr.add(offset)` points into `dst`.
                let slice_ptr = unsafe { base_ptr.add(offset) };
                let sqe = opcode::Read::new(fd, slice_ptr, len_u32)
                    .offset(offset as u64)
                    .build()
                    .user_data(len as u64);
                // SAFETY: `dst` stays live and exclusively borrowed until all `in_flight` CQEs
                // are reaped by `submit_and_wait(in_flight)` below before returning.
                unsafe {
                    self.ring.submission().push(&sqe).map_err(|_| {
                        L0Error::InvalidArgument("io_uring submission queue full".into())
                    })?;
                }
                offset += len;
                in_flight += 1;
            }

            self.ring.submit_and_wait(in_flight)?;
            let mut reaped = 0usize;
            let mut first_err: Option<L0Error> = None;
            {
                let cq = self.ring.completion();
                for cqe in cq {
                    reaped += 1;
                    let res = cqe.result();
                    let expected = cqe.user_data() as i32;
                    if res < 0 && first_err.is_none() {
                        first_err = Some(L0Error::Io(io::Error::from_raw_os_error(-res)));
                    } else if res != expected && first_err.is_none() {
                        first_err = Some(L0Error::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("short O_DIRECT io_uring read: got {res}, expected {expected}"),
                        )));
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            if reaped != in_flight {
                return Err(L0Error::Io(io::Error::other(format!(
                    "io_uring reaped {reaped} CQEs, expected {in_flight}"
                ))));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xe_direct::mem::PageAlignedBuffer;

    struct RemoveOnDrop(std::path::PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn verify_io_uring_o_direct_roundtrip() {
        let mut src = PageAlignedBuffer::alloc_zeroed(16384).expect("src");
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ 0x5A) as u8;
        }
        let path = std::env::temp_dir().join(format!(
            "xedeek_io_uring_unit_{}_{}.bin",
            std::process::id(),
            src[17]
        ));
        let _guard = RemoveOnDrop(path.clone());
        write_o_direct_file(&path, &src).expect("write O_DIRECT");
        let file = open_o_direct_read(&path).expect("open O_DIRECT");
        let mut dst = PageAlignedBuffer::alloc_zeroed(16384).expect("dst");
        let mut reader = IoUringDirectReader::new(4).expect("io_uring");
        reader
            .read_exact_into(&file, &mut dst, 4096)
            .expect("io_uring read");
        assert_eq!(&*dst, &*src);
    }

    #[test]
    fn io_uring_o_direct_roundtrips_page_aligned_buffer_offline() {
        verify_io_uring_o_direct_roundtrip();
    }
}
