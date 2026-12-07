//! Safe read-only `mmap` wrapper for large HuggingFace `.safetensors` weight files
//! and unlinked `O_TMPFILE` spill mappings for large cold-expert banks.

mod direct_block;
mod direct_io;
mod direct_ple;
mod spill;

pub use direct_block::{
    DirectBlockIo, DirectBlockRead, DirectBlockWrite, DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD,
};
pub use direct_ple::{
    align_direct_range, direct_ple_slot_bytes, DirectPleReader, DirectReadReq,
    DIRECT_PLE_BLOCK_BYTES, DIRECT_PLE_MAX_BATCH,
};
pub use spill::{fs_available_bytes, TempFileMmap, TempFileMmapWriter};

use std::fs::File;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use memmap2::{Advice, Mmap, MmapOptions};

use crate::error::CpuMoeError;

/// Global refcount of active CPU cold-expert inference calls (`eval_cold_experts_*`).
/// Background `xedeek-prewarm` threads yield while this is non-zero so NVMe page faulting
/// never competes with `SpinPool` for CPU cores or DDR5 bandwidth.
static INFERENCE_ACTIVE: AtomicUsize = AtomicUsize::new(0);

/// Global count of live background `xedeek-prewarm` worker threads.
static ACTIVE_PREWARM_THREADS: AtomicUsize = AtomicUsize::new(0);

/// RAII guard marking an active CPU MoE inference call so background prewarm threads yield.
pub struct InferenceActiveGuard {
    _private: (),
}

impl InferenceActiveGuard {
    /// Increments the active-inference refcount until this guard is dropped.
    #[inline]
    #[must_use]
    pub fn acquire() -> Self {
        INFERENCE_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self { _private: () }
    }
}

impl Drop for InferenceActiveGuard {
    #[inline]
    fn drop(&mut self) {
        INFERENCE_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Returns the current number of active CPU MoE inference guards.
#[inline]
#[must_use]
pub fn inference_active_count() -> usize {
    INFERENCE_ACTIVE.load(Ordering::Acquire)
}

/// Returns `true` when no background `xedeek-prewarm` worker threads are running.
#[inline]
#[must_use]
pub fn is_prewarm_complete() -> bool {
    ACTIVE_PREWARM_THREADS.load(Ordering::Acquire) == 0
}

struct PrewarmThreadGuard;

impl Drop for PrewarmThreadGuard {
    fn drop(&mut self) {
        ACTIVE_PREWARM_THREADS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Parses `MemAvailable` in bytes from Linux `/proc/meminfo` text.
#[must_use]
pub fn parse_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Returns Linux `MemAvailable` in bytes from `/proc/meminfo`, or `None` if unavailable.
#[must_use]
pub fn host_mem_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available_bytes(&text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Read-only memory-mapped file handle with explicit kernel paging hints (`madvise`).
///
/// Designed for zero-copy DDR5 streaming over multi-gigabyte weight files
/// without copying tensors into heap buffers.
pub struct ReadOnlyMmap {
    mmap: Arc<Mmap>,
    prewarm_stop: Arc<AtomicBool>,
    prewarm_handles: Mutex<Vec<JoinHandle<()>>>,
}

impl ReadOnlyMmap {
    /// Opens `path` read-only and maps the entire file into the process address space.
    ///
    /// # Safety Contract
    ///
    /// As with all `memmap2::Mmap` mappings, the backing file must not be truncated
    /// or mutated externally while mapped.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CpuMoeError> {
        let file = File::open(path)?;
        Self::from_file(&file)
    }

    /// Maps an already-opened read-only `File`.
    pub fn from_file(file: &File) -> Result<Self, CpuMoeError> {
        // SAFETY: The caller provides a read-only weight file that
        // remains immutable for the lifetime of the mapping.
        let mmap = unsafe { MmapOptions::new().map(file)? };
        Ok(Self {
            mmap: Arc::new(mmap),
            prewarm_stop: Arc::new(AtomicBool::new(false)),
            prewarm_handles: Mutex::new(Vec::new()),
        })
    }

    /// Advises the kernel that access will be random (`MADV_RANDOM`) to disable
    /// wasteful readahead across sparse cold-expert lookups.
    pub fn advise_random(&self) -> Result<(), CpuMoeError> {
        self.mmap.advise(Advice::Random)?;
        Ok(())
    }

    /// Advises the kernel to back this mapping with Transparent Huge Pages (`MADV_HUGEPAGE`),
    /// ignoring `EINVAL`/`ENOSYS` when the backing filesystem disallows read-only file THP.
    pub fn advise_hugepage(&self) -> Result<(), CpuMoeError> {
        if let Err(err) = self.mmap.advise(Advice::HugePage) {
            let code = err.raw_os_error();
            if code != Some(libc::EINVAL) && code != Some(libc::ENOSYS) {
                return Err(err.into());
            }
        }
        Ok(())
    }

    /// Advises the kernel not to back this mapping with Transparent Huge Pages (`MADV_NOHUGEPAGE`),
    /// ignoring `EINVAL`/`ENOSYS` when unsupported.
    pub fn advise_nohugepage(&self) -> Result<(), CpuMoeError> {
        if let Err(err) = self.mmap.advise(Advice::NoHugePage) {
            let code = err.raw_os_error();
            if code != Some(libc::EINVAL) && code != Some(libc::ENOSYS) {
                return Err(err.into());
            }
        }
        Ok(())
    }

    /// Merges `[start, end)` byte ranges into sorted, non-overlapping 4 KiB page-aligned spans
    /// clamped to `self.len()`.
    #[must_use]
    pub fn merge_page_ranges(&self, ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        merge_page_ranges_with_len(ranges, self.mmap.len())
    }

    /// Spawns `num_threads` low-overhead background prewarm worker(s) to populate
    /// page cache and PTEs sequentially across the entire mapping, then applies `MADV_RANDOM`.
    pub fn prewarm_background_then_advise_random(&self, num_threads: usize) {
        let len = self.mmap.len();
        let _ = self.advise_hugepage();
        self.prewarm_ranges_then_advise_random(vec![(0, len)], num_threads);
    }

    /// Spawns `num_threads` background prewarm worker(s) to populate page cache only for
    /// `ranges` (skipping VRAM-resident or unused ranges), then applies `MADV_RANDOM`.
    pub fn prewarm_ranges_then_advise_random(
        &self,
        ranges: Vec<(usize, usize)>,
        num_threads: usize,
    ) {
        let merged = merge_page_ranges_with_len(ranges, self.mmap.len());
        if merged.is_empty() {
            let _ = self.advise_random();
            return;
        }
        let total_bytes: usize = merged.iter().map(|(s, e)| e - s).sum();
        let n_threads = num_threads
            .clamp(1, 4)
            .min(total_bytes.div_ceil(16 * 1024 * 1024).max(1));
        let remaining = Arc::new(AtomicUsize::new(n_threads));
        let next_idx = Arc::new(AtomicUsize::new(0));
        let merged = Arc::new(merged);
        if let Ok(mut handles) = self.prewarm_handles.lock() {
            // Reserve all thread slots upfront so `is_prewarm_complete()` is immediately `false`
            // and cannot momentarily flicker to `true` between worker spawns.
            ACTIVE_PREWARM_THREADS.fetch_add(n_threads, Ordering::AcqRel);
            for tid in 0..n_threads {
                let mmap = Arc::clone(&self.mmap);
                let stop = Arc::clone(&self.prewarm_stop);
                let rem = Arc::clone(&remaining);
                let idx = Arc::clone(&next_idx);
                let spans = Arc::clone(&merged);
                if let Ok(h) = thread::Builder::new()
                    .name(format!("xedeek-prewarm-{tid}"))
                    .spawn(move || {
                        let _prewarm_guard = PrewarmThreadGuard;
                        loop {
                            if !wait_for_inference_idle(&stop) {
                                break;
                            }
                            let i = idx.fetch_add(1, Ordering::Relaxed);
                            let Some(&(start, end)) = spans.get(i) else {
                                break;
                            };
                            // Do NOT call `madvise(MADV_SEQUENTIAL)` per span: mutating `VM_SEQ_READ`
                            // on sub-ranges splits the kernel `vm_area_struct` across 2 MiB PMD
                            // boundaries and blocks file-backed THP (`FilePmdMapped`).
                            prewarm_range(&mmap, start, end, &stop);
                        }
                        if rem.fetch_sub(1, Ordering::AcqRel) == 1 && !stop.load(Ordering::Relaxed)
                        {
                            let _ = mmap.advise(Advice::Random);
                        }
                    })
                {
                    handles.push(h);
                } else {
                    ACTIVE_PREWARM_THREADS.fetch_sub(1, Ordering::AcqRel);
                    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _ = self.mmap.advise(Advice::Random);
                    }
                }
            }
        }
    }

    /// Advises the kernel that `[offset, offset + len)` will be needed soon
    /// (`MADV_WILLNEED`) to warm page cache ahead of cold-expert access.
    pub fn advise_willneed(&self, offset: usize, len: usize) -> Result<(), CpuMoeError> {
        let end = offset
            .checked_add(len)
            .ok_or(CpuMoeError::MmapOutOfBounds {
                offset,
                len,
                file_len: self.mmap.len(),
            })?;
        if end > self.mmap.len() {
            return Err(CpuMoeError::MmapOutOfBounds {
                offset,
                len,
                file_len: self.mmap.len(),
            });
        }
        if len > 0 {
            self.mmap.advise_range(Advice::WillNeed, offset, len)?;
        }
        Ok(())
    }

    /// Total mapped size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    /// Returns `true` if the mapped file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Returns the mapped file contents as a byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Returns the base pointer of the mapping.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.mmap.as_ptr()
    }

    /// Returns an aligned `&[u32]` slice of `count` elements at `byte_offset`.
    pub fn slice_u32(&self, byte_offset: usize, count: usize) -> Result<&[u32], CpuMoeError> {
        self.slice_typed::<u32>(byte_offset, count)
    }

    /// Returns an aligned `&[u16]` slice of `count` elements at `byte_offset`.
    pub fn slice_u16(&self, byte_offset: usize, count: usize) -> Result<&[u16], CpuMoeError> {
        self.slice_typed::<u16>(byte_offset, count)
    }

    fn slice_typed<T>(&self, byte_offset: usize, count: usize) -> Result<&[T], CpuMoeError> {
        let byte_len =
            count
                .checked_mul(std::mem::size_of::<T>())
                .ok_or(CpuMoeError::MmapOutOfBounds {
                    offset: byte_offset,
                    len: usize::MAX,
                    file_len: self.mmap.len(),
                })?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(CpuMoeError::MmapOutOfBounds {
                offset: byte_offset,
                len: byte_len,
                file_len: self.mmap.len(),
            })?;
        if end > self.mmap.len() {
            return Err(CpuMoeError::MmapOutOfBounds {
                offset: byte_offset,
                len: byte_len,
                file_len: self.mmap.len(),
            });
        }
        let align = std::mem::align_of::<T>();
        if count == 0 {
            return Ok(&[]);
        }
        // SAFETY: `byte_offset + byte_len <= self.mmap.len()` was just verified,
        // and we verify pointer alignment before forming `&[T]`.
        let ptr = unsafe { self.mmap.as_ptr().add(byte_offset) };
        if !(ptr as usize).is_multiple_of(align) {
            return Err(CpuMoeError::MmapMisaligned {
                offset: byte_offset,
                align,
            });
        }
        // SAFETY: `ptr` is non-null, `align`-aligned, valid for `count * size_of::<T>()`
        // bytes within the immutable read-only `Mmap` for lifetime `&self`.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), count) })
    }
}

impl Deref for ReadOnlyMmap {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.mmap
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        self.prewarm_stop.store(true, Ordering::Release);
        if let Ok(mut handles) = self.prewarm_handles.lock() {
            for h in handles.drain(..) {
                let _ = h.join();
            }
        }
    }
}

/// Aligns `[start, end)` ranges to 4 KiB page boundaries, clamps to `max_len`, and merges overlaps.
#[must_use]
pub fn merge_page_ranges_with_len(
    ranges: Vec<(usize, usize)>,
    max_len: usize,
) -> Vec<(usize, usize)> {
    const PAGE_BYTES: usize = 4096;
    if max_len == 0 || ranges.is_empty() {
        return Vec::new();
    }
    let mut aligned: Vec<(usize, usize)> = ranges
        .into_iter()
        .filter_map(|(s, e)| {
            if s >= e || s >= max_len {
                return None;
            }
            let ps = s & !(PAGE_BYTES - 1);
            let pe = e
                .min(max_len)
                .div_ceil(PAGE_BYTES)
                .saturating_mul(PAGE_BYTES)
                .min(max_len);
            (ps < pe).then_some((ps, pe))
        })
        .collect();
    if aligned.is_empty() {
        return aligned;
    }
    aligned.sort_unstable();
    let mut merged = Vec::with_capacity(aligned.len());
    let mut cur = aligned[0];
    for &(s, e) in &aligned[1..] {
        if s <= cur.1 {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

/// Yields while CPU MoE inference is active; returns `false` if `stop` was signaled.
fn wait_for_inference_idle(stop: &AtomicBool) -> bool {
    const YIELD_SLEEP: Duration = Duration::from_millis(5);
    loop {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        if INFERENCE_ACTIVE.load(Ordering::Acquire) == 0 {
            return true;
        }
        thread::sleep(YIELD_SLEEP);
    }
}

fn prewarm_range(mmap: &Mmap, start: usize, end: usize, stop: &AtomicBool) {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    const PAGE_BYTES: usize = 4096;
    let mut off = start;
    while off < end {
        if !wait_for_inference_idle(stop) {
            return;
        }
        let chunk_len = CHUNK_BYTES.min(end - off);
        if mmap
            .advise_range(Advice::PopulateRead, off, chunk_len)
            .is_err()
        {
            let ptr = mmap.as_ptr();
            let mut p = off;
            while p < off + chunk_len {
                // SAFETY: `p < off + chunk_len <= end <= mmap.len()` is within the live mapping.
                let _ = unsafe { std::ptr::read_volatile(ptr.add(p)) };
                p += PAGE_BYTES;
            }
        }
        off += chunk_len;
    }
}

#[cfg(test)]
mod tests {
    use super::parse_meminfo_available_bytes;

    #[test]
    fn parse_meminfo_extracts_available_bytes() {
        let sample = "\
MemTotal:       131072000 kB
MemFree:         10240000 kB
MemAvailable:    65536000 kB
Buffers:           512000 kB
";
        assert_eq!(
            parse_meminfo_available_bytes(sample),
            Some(65_536_000 * 1024)
        );
    }

    #[test]
    fn parse_meminfo_handles_missing_or_malformed_field() {
        assert_eq!(parse_meminfo_available_bytes(""), None);
        assert_eq!(
            parse_meminfo_available_bytes("MemTotal: 1024 kB\nMemFree: 512 kB\n"),
            None
        );
        assert_eq!(
            parse_meminfo_available_bytes("MemAvailable: not_a_number kB\n"),
            None
        );
        assert_eq!(parse_meminfo_available_bytes("MemAvailable:\n"), None);
    }

    #[test]
    fn parse_meminfo_rejects_byte_overflow() {
        let overflow = format!("MemAvailable: {} kB\n", u64::MAX);
        assert_eq!(parse_meminfo_available_bytes(&overflow), None);
    }
}
