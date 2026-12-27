//! On-demand NVMe sparse KV block pool (`QsaColdBlockPool`) for 1M-context QSA layers.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use xedeek_core::fnv1a_64;
use xedeek_cpu_moe::{
    ApstKeepaliveConfig, DirectBlockIo, DirectBlockRead, DirectBlockWrite, NvmeApstKeepalive,
    DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD,
};

use crate::kv::dc_box::working_set::{open_tracked_block_io, spawn_apst_keepalive_in_dir};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;
use EngineError::{InvalidKvPlan as KvErr, SparseSlotCache as CacheErr};

/// Default `max_ctx` threshold (`128K` tokens) above which QSA cold KV spills to NVMe.
pub const DEFAULT_QSA_NVME_THRESHOLD_TOKENS: usize = 131_072;
/// Default number of live write-tail ring pages (`16` pages = `1,024` tokens >= `PREFILL_CHUNK_M`).
pub const DEFAULT_QSA_COLD_WRITE_RING_PAGES: usize = 16;
/// Default bounded Pinned Host-USM window size in 64-token pages (`512` pages = `32,768` tokens).
pub const DEFAULT_QSA_COLD_WINDOW_PAGES: usize = 512;

const QKV_BLOCK_MAGIC: [u8; 8] = *b"XDKQKV01";
const QKV_HEADER_BYTES: usize = 24;

#[derive(Default)]
struct QsaColdPoolStats {
    spills: u64,
    nvme_blocks_written: u64,
    nvme_blocks_read: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_evictions: u64,
    async_prefetches_submitted: u64,
    async_prefetches_reaped: u64,
    async_prefetches_cancelled: u64,
}

struct PendingAsyncPrefetch {
    qi: usize,
    pages: Vec<usize>,
}

#[derive(Clone, Copy, Default)]
struct LruSlot {
    page: Option<usize>,
    last_use: u64,
    pinned_epoch: u64,
}

struct LayerLruCache {
    slot_begin: usize,
    page_to_slot: HashMap<usize, usize>,
    slots: Vec<LruSlot>,
    clock: u64,
    batch_epoch: u64,
}

impl LayerLruCache {
    fn new(slot_begin: usize, cap: usize) -> Self {
        Self {
            slot_begin,
            page_to_slot: HashMap::with_capacity(cap),
            slots: vec![LruSlot::default(); cap],
            clock: 0,
            batch_epoch: 1,
        }
    }

    fn reset(&mut self) {
        self.page_to_slot.clear();
        self.slots.fill(LruSlot::default());
        (self.clock, self.batch_epoch) = (0, 1);
    }

    fn begin_batch(&mut self) {
        self.batch_epoch = self.batch_epoch.wrapping_add(1);
        if self.batch_epoch == 0 {
            for s in &mut self.slots {
                s.pinned_epoch = 0;
            }
            self.batch_epoch = 1;
        }
    }

    fn get(&self, lpage: usize) -> Option<usize> {
        self.page_to_slot.get(&lpage).copied()
    }

    fn get_and_pin(&mut self, lpage: usize) -> Option<usize> {
        let &phys = self.page_to_slot.get(&lpage)?;
        self.clock = self.clock.wrapping_add(1);
        let s = &mut self.slots[phys - self.slot_begin];
        (s.last_use, s.pinned_epoch) = (self.clock, self.batch_epoch);
        Some(phys)
    }

    fn invalidate(&mut self, lpage: usize) {
        if let Some(phys) = self.page_to_slot.remove(&lpage) {
            self.slots[phys - self.slot_begin] = LruSlot::default();
        }
    }

    fn invalidate_above(&mut self, max_valid: usize) {
        for s in &mut self.slots {
            if let Some(p) = s.page.filter(|&p| p > max_valid) {
                self.page_to_slot.remove(&p);
                *s = LruSlot::default();
            }
        }
    }

    fn allocate_and_pin(&mut self, lpage: usize) -> Result<(usize, bool), EngineError> {
        if let Some(slot) = self.get_and_pin(lpage) {
            return Ok((slot, false));
        }
        let ep = self.batch_epoch;
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pinned_epoch != ep);
        let idx = victim
            .min_by_key(|(_, s)| (s.page.is_some(), s.last_use))
            .map(|(i, _)| i)
            .ok_or(CacheErr("QSA cold block pool LRU slots exhausted"))?;
        let ev = self.slots[idx]
            .page
            .is_some_and(|o| self.page_to_slot.remove(&o).is_some());
        let phys = self.slot_begin + idx;
        self.clock = self.clock.wrapping_add(1);
        self.slots[idx] = LruSlot {
            page: Some(lpage),
            last_use: self.clock,
            pinned_epoch: ep,
        };
        self.page_to_slot.insert(lpage, phys);
        Ok((phys, ev))
    }
}

/// Geometry and pool parameters for [`QsaColdBlockPool::new`].
#[derive(Debug, Clone)]
pub(crate) struct QsaColdPoolConfig {
    pub(crate) spill_root: PathBuf,
    pub(crate) num_kv_layers: usize,
    pub(crate) max_pages: usize,
    pub(crate) page_k_b: usize,
    pub(crate) page_s_b: usize,
    pub(crate) vram_cap_pages: usize,
    pub(crate) write_ring_pages: usize,
    pub(crate) window_pages: usize,
}

/// Validates that a writable NVMe spill directory is configured for `--zero-host-kv` mode.
pub(crate) fn validate_zero_host_spill_dir(spill_dir: Option<&Path>) -> Result<&Path, EngineError> {
    let dir = spill_dir.ok_or(KvErr(
        "zero_host_kv requires a writable NVMe spill directory",
    ))?;
    if dir.as_os_str().is_empty() {
        return Err(KvErr(
            "zero_host_kv requires a non-empty NVMe spill directory",
        ));
    }
    if dir.exists() && !dir.is_dir() {
        return Err(KvErr("zero_host_kv spill path is not a directory"));
    }
    Ok(dir)
}

/// Manages bounded Pinned Host-USM KV pages (or `0 B` Host-USM in `zero_host_kv` mode) +
/// on-demand `DirectBlockIo` NVMe cold KV streaming.
pub(crate) struct QsaColdBlockPool {
    pool_dir: PathBuf,
    io: DirectBlockIo,
    io_activity: Arc<AtomicU64>,
    apst_keepalive: Option<NvmeApstKeepalive>,
    pending_async: Option<PendingAsyncPrefetch>,
    zero_host_kv: bool,
    num_kv_layers: usize,
    max_pages: usize,
    strides: [usize; 4],
    payload_bytes: usize,
    block_disk_bytes: usize,
    vram_cap_pages: usize,
    write_ring_pages: usize,
    window_pages: usize,
    ring_slots: Vec<Option<usize>>,
    spilled_per_layer: Vec<Vec<bool>>,
    lru_caches: Vec<LayerLruCache>,
    stats: QsaColdPoolStats,
}

impl QsaColdBlockPool {
    /// Creates an isolated auto-cleaned NVMe spill pool under `cfg.spill_root`.
    pub(crate) fn new(cfg: &QsaColdPoolConfig) -> Result<Self, EngineError> {
        Self::new_with_mode(cfg, false)
    }

    /// Creates a `zero_host_kv` NVMe spill pool with `0 B` Host-USM cold cache budget.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "direct VRAM-to-NVMe zero-host spill constructor")
    )]
    pub(crate) fn new_zero_host(cfg: &QsaColdPoolConfig) -> Result<Self, EngineError> {
        Self::new_with_mode(cfg, true)
    }

    /// Creates an isolated auto-cleaned NVMe spill pool under `cfg.spill_root` with optional
    /// `zero_host_kv` mode (`0 B` Host-USM pinned window, direct VRAM-hot -> `DirectBlockIo` NVMe).
    pub(crate) fn new_with_mode(
        cfg: &QsaColdPoolConfig,
        zero_host_kv: bool,
    ) -> Result<Self, EngineError> {
        let (nl, mp, kb, sb) = (cfg.num_kv_layers, cfg.max_pages, cfg.page_k_b, cfg.page_s_b);
        if nl == 0 || mp == 0 || kb == 0 || sb == 0 {
            return Err(KvErr("QsaColdBlockPool requires positive dimensions"));
        }
        let (ring, win) = if zero_host_kv {
            let _ = validate_zero_host_spill_dir(Some(cfg.spill_root.as_path()))?;
            if cfg.vram_cap_pages == 0 {
                return Err(KvErr(
                    "zero_host_kv requires a positive VRAM hot window (vram_cap_pages > 0)",
                ));
            }
            (0, 0)
        } else {
            let ring = cfg.write_ring_pages.max(DEFAULT_QSA_COLD_WRITE_RING_PAGES);
            let min_win = ring.saturating_add(16);
            let win = cfg.window_pages.max(min_win).min(mp.max(min_win));
            (ring, win)
        };
        let payload_bytes = kb
            .checked_mul(2)
            .and_then(|v| v.checked_add(sb.checked_mul(2)?))
            .ok_or(KvErr("QSA block payload size overflow"))?;
        let block_disk_bytes = QKV_HEADER_BYTES
            .checked_add(payload_bytes)
            .and_then(|v| v.checked_next_multiple_of(DIRECT_BLOCK_ALIGN))
            .ok_or(KvErr("QSA block disk size overflow"))?;

        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pool_dir = cfg
            .spill_root
            .join(format!("xedeek_qsa_kv_{}_{id}", std::process::id()));
        for qi in 0..nl {
            fs::create_dir_all(pool_dir.join(format!("l{qi:02}")))
                .map_err(|e| EngineError::Runtime(format!("create QSA pool dir failed: {e}")))?;
        }
        let (io, io_activity) = open_tracked_block_io(DIRECT_BLOCK_DEFAULT_QD, block_disk_bytes)?;
        let lru_caches = if zero_host_kv {
            Vec::new()
        } else {
            (0..nl)
                .map(|_| LayerLruCache::new(ring, win - ring))
                .collect()
        };
        Ok(Self {
            pool_dir,
            io,
            io_activity,
            apst_keepalive: None,
            pending_async: None,
            zero_host_kv,
            num_kv_layers: nl,
            max_pages: mp,
            strides: [kb, kb, sb, sb],
            payload_bytes,
            block_disk_bytes,
            vram_cap_pages: cfg.vram_cap_pages,
            write_ring_pages: ring,
            window_pages: win,
            ring_slots: vec![None; ring],
            spilled_per_layer: vec![vec![false; mp]; nl],
            lru_caches,
            stats: QsaColdPoolStats::default(),
        })
    }

    /// Enables or disables the optional NVMe APST keepalive probe wired to this pool's
    /// `DirectBlockIo` activity tracker. Returns `true` when keepalive is active.
    pub(crate) fn enable_apst_keepalive(
        &mut self,
        cfg: ApstKeepaliveConfig,
    ) -> Result<bool, EngineError> {
        self.apst_keepalive = None;
        self.apst_keepalive =
            spawn_apst_keepalive_in_dir(&self.pool_dir, cfg, Arc::clone(&self.io_activity))
                .map_err(|e| {
                    EngineError::Runtime(format!("QSA APST keepalive spawn failed: {e}"))
                })?;
        Ok(self.apst_keepalive.is_some())
    }

    /// Shared monotonic/epoch millisecond activity tracker updated on every `DirectBlockIo` I/O.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn io_activity_tracker(&self) -> &Arc<AtomicU64> {
        &self.io_activity
    }

    /// Number of in-flight asynchronous reads queued in `DirectBlockIo`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn pending_async_reads(&self) -> usize {
        self.io.pending_async_reads()
    }

    /// Submits asynchronous `DirectBlockIo::submit_read_blocks_async` reads for spilled,
    /// non-resident pages in `logical_pages` targeting QSA layer `qi`.
    pub(crate) fn submit_prefetch_layer_pages(
        &mut self,
        qi: usize,
        logical_pages: &[usize],
    ) -> Result<usize, EngineError> {
        if self.zero_host_kv {
            return Err(KvErr(
                "Host-USM cold cache is disabled in zero_host_kv mode",
            ));
        }
        if qi >= self.num_kv_layers {
            return Err(KvErr("QSA async prefetch layer index out of bounds"));
        }
        self.cancel_pending_prefetch();
        let lru_cap = self.lru_cap();
        let mut to_fetch = Vec::with_capacity(logical_pages.len().min(lru_cap));
        for &lp in logical_pages {
            if to_fetch.len() >= lru_cap {
                break;
            }
            if lp < self.max_pages
                && self.resident_slot_of(qi, lp).is_none()
                && self.spilled_per_layer[qi][lp]
                && !to_fetch.contains(&lp)
            {
                to_fetch.push(lp);
            }
        }
        if to_fetch.is_empty() {
            return Ok(0);
        }
        to_fetch.sort_unstable();
        let paths: Vec<PathBuf> = to_fetch.iter().map(|&lp| self.block_path(qi, lp)).collect();
        let len = self.block_disk_bytes;
        let reads: Vec<DirectBlockRead<'_>> = paths
            .iter()
            .map(|path| DirectBlockRead {
                path,
                expected_len: len,
            })
            .collect();
        let submitted = self.io.submit_read_blocks_async(&reads)?;
        if submitted > 0 {
            to_fetch.truncate(submitted);
            self.pending_async = Some(PendingAsyncPrefetch {
                qi,
                pages: to_fetch,
            });
            self.stats.async_prefetches_submitted += submitted as u64;
        }
        Ok(submitted)
    }

    /// Reaps any in-flight asynchronous prefetch for layer `qi` via `DirectBlockIo::reap_read_blocks_async`
    /// and decodes the completed pages into `host`'s Host-USM LRU slots.
    pub(crate) fn reap_prefetch_layer_pages(
        &mut self,
        qi: usize,
        host: &mut [&mut [u8]; 4],
    ) -> Result<Vec<usize>, EngineError> {
        if self.zero_host_kv {
            return Err(KvErr(
                "Host-USM cold cache is disabled in zero_host_kv mode",
            ));
        }
        let Some(pending) = self.pending_async.take() else {
            return Ok(Vec::new());
        };
        if pending.qi != qi {
            self.pending_async = Some(pending);
            self.cancel_pending_prefetch();
            return Ok(Vec::new());
        }
        let n = pending.pages.len();
        let mut raw_bufs = vec![vec![0u8; self.block_disk_bytes]; n];
        let mut slices: Vec<&mut [u8]> = raw_bufs.iter_mut().map(Vec::as_mut_slice).collect();
        self.io.reap_read_blocks_async(&mut slices)?;
        self.stats.nvme_blocks_read += n as u64;
        self.stats.async_prefetches_reaped += n as u64;

        self.lru_caches[qi].begin_batch();
        let mut loaded = Vec::with_capacity(n);
        for (&lp, raw) in pending.pages.iter().zip(&raw_bufs) {
            if self.ring_slots[lp % self.write_ring_pages] == Some(lp) {
                loaded.push(lp);
                continue;
            }
            let (phys, ev) = self.lru_caches[qi].allocate_and_pin(lp)?;
            self.stats.cache_evictions += u64::from(ev);
            self.decode_slot_into(qi, lp, phys, raw, host)?;
            loaded.push(lp);
        }
        Ok(loaded)
    }

    /// Cleanly drains and discards any in-flight asynchronous `DirectBlockIo` reads.
    pub(crate) fn cancel_pending_prefetch(&mut self) {
        let had_pending = self.pending_async.take().is_some();
        let n = self.io.pending_async_reads();
        if n > 0 {
            let mut discard = vec![vec![0u8; self.block_disk_bytes]; n];
            let mut slices: Vec<&mut [u8]> = discard.iter_mut().map(Vec::as_mut_slice).collect();
            let _ = self.io.reap_read_blocks_async(&mut slices);
        }
        if had_pending || n > 0 {
            self.stats.async_prefetches_cancelled += 1;
        }
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "zero-host mode query for VRAM-to-NVMe spill paths"
        )
    )]
    #[inline]
    #[must_use]
    pub(crate) const fn is_zero_host_kv(&self) -> bool {
        self.zero_host_kv
    }
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Host-USM cold budget query (0 B in zero_host_kv mode)"
        )
    )]
    #[inline]
    #[must_use]
    pub(crate) const fn host_usm_budget_bytes(&self) -> usize {
        if self.zero_host_kv {
            0
        } else {
            self.window_pages * self.num_kv_layers * self.payload_bytes
        }
    }
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "4 KiB aligned on-disk block size query")
    )]
    #[inline]
    #[must_use]
    pub(crate) const fn block_disk_bytes(&self) -> usize {
        self.block_disk_bytes
    }
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "spilled-page query for direct NVMe cold readback")
    )]
    #[inline]
    #[must_use]
    pub(crate) fn is_page_spilled(&self, qi: usize, lpage: usize) -> bool {
        self.spilled_per_layer
            .get(qi)
            .and_then(|v| v.get(lpage))
            .copied()
            .unwrap_or(false)
    }
    #[inline]
    #[must_use]
    pub(crate) const fn window_pages(&self) -> usize {
        self.window_pages
    }
    #[inline]
    #[must_use]
    pub(crate) const fn write_ring_pages(&self) -> usize {
        self.write_ring_pages
    }
    #[inline]
    #[must_use]
    pub(crate) const fn lru_cap(&self) -> usize {
        self.window_pages.saturating_sub(self.write_ring_pages)
    }
    #[inline]
    #[must_use]
    pub(crate) const fn vram_cap_pages(&self) -> usize {
        self.vram_cap_pages
    }

    /// Builds the static write page-table (`lpage -> lpage % write_ring_pages`).
    /// Returns an empty table in `zero_host_kv` mode (no Host-USM write ring).
    #[must_use]
    pub(crate) fn build_write_page_table(&self) -> Vec<i32> {
        if self.write_ring_pages == 0 {
            return Vec::new();
        }
        (0..self.max_pages)
            .map(|p| (p % self.write_ring_pages) as i32)
            .collect()
    }

    /// Builds the static read page-table (`table[vram_cap_pages + slot] == slot`).
    /// Returns an empty table in `zero_host_kv` mode (no Host-USM cold cache).
    #[must_use]
    pub(crate) fn build_read_page_table(&self) -> Vec<i32> {
        if self.zero_host_kv {
            return Vec::new();
        }
        let mut table = vec![0i32; self.vram_cap_pages + self.window_pages];
        for (slot, dst) in table[self.vram_cap_pages..].iter_mut().enumerate() {
            *dst = slot as i32;
        }
        table
    }

    /// Returns `true` if writing `[pos_start..pos_start + m)` requires spilling or preloading a boundary page.
    #[must_use]
    pub(crate) fn needs_sync_before_write(&self, pos_start: usize, m: usize) -> bool {
        if m == 0 || self.zero_host_kv {
            return false;
        }
        let (p0, p1) = (
            pos_start / KV_PAGE_TOKENS,
            (pos_start + m - 1) / KV_PAGE_TOKENS,
        );
        let r = self.write_ring_pages;
        (p0..=p1).any(|lp| self.ring_slots[lp % r].is_some_and(|old| old != lp))
            || (!pos_start.is_multiple_of(KV_PAGE_TOKENS)
                && self.ring_slots[p0 % r] != Some(p0)
                && self.spilled_per_layer[0].get(p0).copied().unwrap_or(false))
    }

    /// Spills colliding write-ring slots, reloads partial boundary pages, and marks `[p0..=p1]` active.
    pub(crate) fn prepare_write_range(
        &mut self,
        pos_start: usize,
        m: usize,
        host: &mut [Vec<&mut [u8]>; 4],
    ) -> Result<usize, EngineError> {
        if self.zero_host_kv {
            return Err(KvErr(
                "Host-USM cold cache is disabled in zero_host_kv mode",
            ));
        }
        if m == 0 {
            return Ok(0);
        }
        let (p0, p1) = (
            pos_start / KV_PAGE_TOKENS,
            (pos_start + m - 1) / KV_PAGE_TOKENS,
        );
        if p1 >= self.max_pages {
            return Err(KvErr("QSA write page exceeds max_pages"));
        }
        let mut colliding = Vec::new();
        for lpage in p0..=p1 {
            let slot = lpage % self.write_ring_pages;
            if let Some(old) = self.ring_slots[slot].filter(|&old| old != lpage) {
                colliding.push((slot, old));
            }
            for cache in &mut self.lru_caches {
                cache.invalidate(lpage);
            }
        }
        if !colliding.is_empty() {
            let mut enc = Vec::with_capacity(colliding.len() * self.num_kv_layers);
            for qi in 0..self.num_kv_layers {
                let src = [&*host[0][qi], &*host[1][qi], &*host[2][qi], &*host[3][qi]];
                for &(slot, old) in &colliding {
                    enc.push((
                        self.block_path(qi, old),
                        self.encode_slot(qi, old, slot, src),
                    ));
                }
            }
            self.write_encoded_batch(&enc)?;
            for qi in 0..self.num_kv_layers {
                for &(_, old) in &colliding {
                    self.spilled_per_layer[qi][old] = true;
                }
            }
        }
        if !pos_start.is_multiple_of(KV_PAGE_TOKENS) {
            let slot = p0 % self.write_ring_pages;
            if self.ring_slots[slot] != Some(p0) && self.spilled_per_layer[0][p0] {
                let paths: Vec<_> = (0..self.num_kv_layers)
                    .map(|qi| self.block_path(qi, p0))
                    .collect();
                let [hk, hv, hks, hvs] = host;
                for (qi, raw) in self.read_raw_batch(&paths)?.iter().enumerate() {
                    let mut dst = [&mut *hk[qi], &mut *hv[qi], &mut *hks[qi], &mut *hvs[qi]];
                    self.decode_slot_into(qi, p0, slot, raw, &mut dst)?;
                }
            }
        }
        for lpage in p0..=p1 {
            self.ring_slots[lpage % self.write_ring_pages] = Some(lpage);
        }
        Ok(colliding.len())
    }

    /// Spills contiguous logical pages `[start_page .. start_page + num_pages)` for layer `qi` to NVMe.
    pub(crate) fn spill_layer_contiguous_pages(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        planes: [&[u8]; 4],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        if qi >= self.num_kv_layers || start_page + num_pages > self.max_pages {
            return Err(KvErr("spill_layer_contiguous_pages out of bounds"));
        }
        let enc: Vec<_> = (0..num_pages)
            .map(|i| {
                let lp = start_page + i;
                (self.block_path(qi, lp), self.encode_slot(qi, lp, i, planes))
            })
            .collect();
        self.write_encoded_batch(&enc)?;
        for lp in start_page..start_page + num_pages {
            self.spilled_per_layer[qi][lp] = true;
            if let Some(cache) = self.lru_caches.get_mut(qi) {
                cache.invalidate(lp);
            }
            if !self.ring_slots.is_empty() {
                // After rollback, contiguous migration reuses the old write ring as DMA scratch.
                let slot = &mut self.ring_slots[lp % self.write_ring_pages];
                if *slot == Some(lp) {
                    *slot = None;
                }
            }
        }
        Ok(())
    }

    /// Spills arbitrary `logical_pages` directly from a VRAM-hot staging slice to `4096 B`-aligned
    /// `DirectBlockIo` NVMe storage without allocating any persistent Host-USM cold pool.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "direct VRAM-to-NVMe zero-host spill entry point")
    )]
    pub(crate) fn spill_vram_pages_direct(
        &mut self,
        qi: usize,
        logical_pages: &[usize],
        planes: [&[u8]; 4],
    ) -> Result<usize, EngineError> {
        if logical_pages.is_empty() {
            return Ok(0);
        }
        if qi >= self.num_kv_layers {
            return Err(KvErr("spill_vram_pages_direct layer index out of bounds"));
        }
        for (p, b) in self.strides.into_iter().enumerate() {
            if planes[p].len() < logical_pages.len() * b {
                return Err(KvErr("spill_vram_pages_direct plane slice too small"));
            }
        }
        let mut enc = Vec::with_capacity(logical_pages.len());
        for (i, &lp) in logical_pages.iter().enumerate() {
            if lp >= self.max_pages {
                return Err(KvErr("spill_vram_pages_direct logical page out of bounds"));
            }
            enc.push((self.block_path(qi, lp), self.encode_slot(qi, lp, i, planes)));
        }
        self.write_encoded_batch(&enc)?;
        for &lp in logical_pages {
            self.spilled_per_layer[qi][lp] = true;
            if let Some(cache) = self.lru_caches.get_mut(qi) {
                cache.invalidate(lp);
            }
            if !self.ring_slots.is_empty() {
                let slot = &mut self.ring_slots[lp % self.write_ring_pages];
                if *slot == Some(lp) {
                    *slot = None;
                }
            }
        }
        Ok(logical_pages.len())
    }

    /// Reads arbitrary spilled `logical_pages` directly from `4096 B`-aligned `DirectBlockIo` NVMe
    /// storage into `dst` (reusable VRAM-H2D staging buffer), verifying headers and FNV-1a checksums.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "direct NVMe-to-VRAM zero-host readback entry point"
        )
    )]
    pub(crate) fn read_cold_pages_direct(
        &mut self,
        qi: usize,
        logical_pages: &[usize],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<usize, EngineError> {
        if logical_pages.is_empty() {
            return Ok(0);
        }
        if qi >= self.num_kv_layers {
            return Err(KvErr("read_cold_pages_direct layer index out of bounds"));
        }
        for (p, b) in self.strides.into_iter().enumerate() {
            if dst[p].len() < logical_pages.len() * b {
                return Err(KvErr("read_cold_pages_direct destination slice too small"));
            }
        }
        let mut paths = Vec::with_capacity(logical_pages.len());
        for &lp in logical_pages {
            if lp >= self.max_pages {
                return Err(KvErr("read_cold_pages_direct logical page out of bounds"));
            }
            if !self.spilled_per_layer[qi][lp] {
                return Err(CacheErr("QSA cold KV page not spilled on NVMe"));
            }
            paths.push(self.block_path(qi, lp));
        }
        let raw_blocks = self.read_raw_batch(&paths)?;
        for (i, (&lp, raw)) in logical_pages.iter().zip(&raw_blocks).enumerate() {
            self.decode_slot_into(qi, lp, i, raw, dst)?;
        }
        Ok(logical_pages.len())
    }

    /// Ensures every logical page in `logical_pages` is resident in `host` (`[k, v, ks, vs]`) for layer `qi`.
    pub(crate) fn ensure_layer_pages_resident(
        &mut self,
        qi: usize,
        logical_pages: &[usize],
        host: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        if self.zero_host_kv {
            return Err(KvErr(
                "Host-USM cold cache is disabled in zero_host_kv mode",
            ));
        }
        if qi >= self.num_kv_layers {
            return Err(KvErr("QSA layer index out of bounds"));
        }
        self.lru_caches[qi].begin_batch();
        let mut seen = HashSet::with_capacity(logical_pages.len());
        let (mut misses, mut paths) = (Vec::new(), Vec::new());
        for &lp in logical_pages {
            if !seen.insert(lp) {
                continue;
            }
            if lp >= self.max_pages {
                return Err(KvErr("QSA cold read page exceeds max_pages"));
            }
            if self.ring_slots[lp % self.write_ring_pages] == Some(lp)
                || self.lru_caches[qi].get_and_pin(lp).is_some()
            {
                self.stats.cache_hits += 1;
                continue;
            }
            if !self.spilled_per_layer[qi][lp] {
                return Err(CacheErr("QSA KV page neither in ring nor spilled"));
            }
            let (phys, ev) = self.lru_caches[qi].allocate_and_pin(lp)?;
            self.stats.cache_evictions += u64::from(ev);
            self.stats.cache_misses += 1;
            misses.push((lp, phys));
            paths.push(self.block_path(qi, lp));
        }
        if !misses.is_empty() {
            for (&(lp, phys), raw) in misses.iter().zip(self.read_raw_batch(&paths)?.iter()) {
                self.decode_slot_into(qi, lp, phys, raw, host)?;
            }
        }
        Ok(())
    }

    /// Returns the resident physical Host-USM slot `0..window_pages` for `(qi, lpage)`.
    #[inline]
    pub(crate) fn resident_slot_of(&self, qi: usize, lpage: usize) -> Option<usize> {
        if self.zero_host_kv {
            return None;
        }
        let ring = lpage % self.write_ring_pages;
        if self.ring_slots[ring] == Some(lpage) {
            return Some(ring);
        }
        self.lru_caches.get(qi).and_then(|c| c.get(lpage))
    }

    /// Remaps `positions` for `gqa_usm_sparse_decode_256` with `d_read_page_table`.
    pub(crate) fn remap_positions_for_decode(
        &self,
        qi: usize,
        positions: &[i32],
        effective_vram_cap: usize,
        out: &mut [i32],
    ) -> Result<(), EngineError> {
        if out.len() < positions.len() {
            return Err(CacheErr("remap_positions_for_decode output too small"));
        }
        for (dst, &pos_i32) in out.iter_mut().zip(positions.iter()) {
            if pos_i32 < 0 || (pos_i32 as usize) < effective_vram_cap {
                *dst = pos_i32;
                continue;
            }
            let pos = pos_i32 as usize;
            let phys = self
                .resident_slot_of(qi, pos / KV_PAGE_TOKENS)
                .ok_or(CacheErr("cold QSA page missing from resident window"))?;
            *dst = ((self.vram_cap_pages + phys) * KV_PAGE_TOKENS + pos % KV_PAGE_TOKENS) as i32;
        }
        Ok(())
    }

    /// Reads logical pages `[start_page .. start_page + num_pages)` for layer `qi` into `[k, v, ks, vs]`.
    pub(crate) fn read_logical_planes(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        host: [&[u8]; 4],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        if qi >= self.num_kv_layers || start_page + num_pages > self.max_pages {
            return Err(KvErr("read_logical_pages out of bounds"));
        }
        let (mut reqs, mut paths) = (Vec::new(), Vec::new());
        for i in 0..num_pages {
            let lp = start_page + i;
            if let Some(slot) = self.resident_slot_of(qi, lp) {
                for (p, b) in self.strides.into_iter().enumerate() {
                    dst[p][i * b..(i + 1) * b].copy_from_slice(&host[p][slot * b..(slot + 1) * b]);
                }
            } else if self.spilled_per_layer[qi][lp] {
                reqs.push((i, lp));
                paths.push(self.block_path(qi, lp));
            } else {
                for (p, b) in self.strides.into_iter().enumerate() {
                    dst[p][i * b..(i + 1) * b].fill(0);
                }
            }
        }
        if !reqs.is_empty() {
            for (&(i, lp), raw) in reqs.iter().zip(self.read_raw_batch(&paths)?.iter()) {
                self.decode_slot_into(qi, lp, i, raw, dst)?;
            }
        }
        Ok(())
    }

    /// Invalidates pages strictly past `valid_end` on speculative verify rollback.
    pub(crate) fn invalidate_from_pos(&mut self, valid_end: usize) {
        self.cancel_pending_prefetch();
        if valid_end == 0 {
            self.reset();
            return;
        }
        let max_valid = (valid_end - 1) / KV_PAGE_TOKENS;
        for slot in &mut self.ring_slots {
            if slot.is_some_and(|p| p > max_valid) {
                *slot = None;
            }
        }
        for cache in &mut self.lru_caches {
            cache.invalidate_above(max_valid);
        }
        self.unlink_spilled_from(max_valid + 1);
    }

    /// Clears all in-memory page mappings and removes spilled NVMe block files for a fresh sequence.
    pub(crate) fn reset(&mut self) {
        self.cancel_pending_prefetch();
        self.ring_slots.fill(None);
        for cache in &mut self.lru_caches {
            cache.reset();
        }
        self.unlink_spilled_from(0);
    }

    fn unlink_spilled_from(&mut self, first_page: usize) {
        let dir = &self.pool_dir;
        for (qi, flags) in self.spilled_per_layer.iter_mut().enumerate() {
            for (p, spilled) in flags.iter_mut().enumerate().skip(first_page) {
                if *spilled {
                    *spilled = false;
                    let _ = fs::remove_file(Self::block_path_in(dir, qi, p));
                }
            }
        }
    }

    fn write_encoded_batch(&mut self, enc: &[(PathBuf, Vec<u8>)]) -> Result<(), EngineError> {
        self.cancel_pending_prefetch();
        let writes: Vec<_> = enc
            .iter()
            .map(|(path, data)| DirectBlockWrite { path, data })
            .collect();
        self.io.write_blocks_batch(&writes)?;
        self.stats.spills += 1;
        self.stats.nvme_blocks_written += enc.len() as u64;
        Ok(())
    }

    fn read_raw_batch(&mut self, paths: &[PathBuf]) -> Result<Vec<Vec<u8>>, EngineError> {
        self.cancel_pending_prefetch();
        let len = self.block_disk_bytes;
        let reads: Vec<_> = paths
            .iter()
            .map(|path| DirectBlockRead {
                path,
                expected_len: len,
            })
            .collect();
        let mut raw = vec![Vec::new(); reads.len()];
        self.io.read_blocks_batch(&reads, &mut raw)?;
        self.stats.nvme_blocks_read += reads.len() as u64;
        Ok(raw)
    }

    fn block_path(&self, qi: usize, lpage: usize) -> PathBuf {
        Self::block_path_in(&self.pool_dir, qi, lpage)
    }

    fn block_path_in(dir: &Path, qi: usize, lpage: usize) -> PathBuf {
        dir.join(format!("l{qi:02}"))
            .join(format!("p{lpage:06}.qkv"))
    }

    fn encode_slot(&self, qi: usize, lpage: usize, slot: usize, src: [&[u8]; 4]) -> Vec<u8> {
        let mut buf = vec![0u8; self.block_disk_bytes];
        let mut off = QKV_HEADER_BYTES;
        for (p, b) in self.strides.into_iter().enumerate() {
            buf[off..off + b].copy_from_slice(&src[p][slot * b..(slot + 1) * b]);
            off += b;
        }
        let sum = fnv1a_64(&buf[QKV_HEADER_BYTES..QKV_HEADER_BYTES + self.payload_bytes]);
        buf[0..8].copy_from_slice(&QKV_BLOCK_MAGIC);
        buf[8..12].copy_from_slice(&(qi as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(lpage as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    fn decode_slot_into(
        &self,
        expected_qi: usize,
        expected_lpage: usize,
        slot: usize,
        raw: &[u8],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        let u32_at =
            |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap_or([0; 4])) as usize;
        if raw.len() < QKV_HEADER_BYTES + self.payload_bytes
            || raw[0..8] != QKV_BLOCK_MAGIC
            || u32_at(8) != expected_qi
            || u32_at(12) != expected_lpage
        {
            return Err(CacheErr("corrupt QSA NVMe KV block header"));
        }
        let stored = u64::from_le_bytes(raw[16..24].try_into().unwrap_or([0; 8]));
        let mut rest = &raw[QKV_HEADER_BYTES..QKV_HEADER_BYTES + self.payload_bytes];
        if fnv1a_64(rest) != stored {
            return Err(CacheErr("corrupt QSA NVMe KV block checksum"));
        }
        for (p, b) in self.strides.into_iter().enumerate() {
            let (plane, tail) = rest.split_at(b);
            dst[p][slot * b..(slot + 1) * b].copy_from_slice(plane);
            rest = tail;
        }
        Ok(())
    }
}

impl Drop for QsaColdBlockPool {
    fn drop(&mut self) {
        self.cancel_pending_prefetch();
        self.apst_keepalive = None;
        if self.stats.nvme_blocks_written > 0 || self.stats.nvme_blocks_read > 0 {
            tracing::debug!(
                dir = %self.pool_dir.display(),
                spilled_blocks = self.stats.nvme_blocks_written,
                read_blocks = self.stats.nvme_blocks_read,
                lru_hits = self.stats.cache_hits,
                lru_misses = self.stats.cache_misses,
                lru_evictions = self.stats.cache_evictions,
                async_submitted = self.stats.async_prefetches_submitted,
                async_reaped = self.stats.async_prefetches_reaped,
                async_cancelled = self.stats.async_prefetches_cancelled,
                "QSA NVMe cold KV pool teardown"
            );
        }
        let _ = fs::remove_dir_all(&self.pool_dir);
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) const N_KVH: usize = 2;
    pub(crate) const HD: usize = 32;
    pub(crate) const STRIDES: [usize; 4] = [
        N_KVH * KV_PAGE_TOKENS * HD,
        N_KVH * KV_PAGE_TOKENS * HD,
        N_KVH * KV_PAGE_TOKENS * 2,
        N_KVH * KV_PAGE_TOKENS * 2,
    ];
    pub(crate) const TOK_B: [usize; 4] = [HD, HD, 2, 2];

    pub(crate) fn page_bytes(qi: usize, lp: usize) -> [Vec<u8>; 4] {
        let seed = ((qi as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((lp as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let salts = [0x11u64, 0x22, 0x33, 0x44];
        std::array::from_fn(|p| {
            (0..STRIDES[p])
                .map(|i| {
                    let m = (i as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
                    let v = seed.wrapping_add(salts[p]).wrapping_add(m);
                    ((v >> 24) ^ (v >> 56) ^ (i as u64)) as u8
                })
                .collect()
        })
    }

    pub(crate) fn make_pool(
        layers: usize,
        max_pages: usize,
        vram_cap_pages: usize,
    ) -> QsaColdBlockPool {
        QsaColdBlockPool::new(&QsaColdPoolConfig {
            spill_root: std::env::temp_dir(),
            num_kv_layers: layers,
            max_pages,
            vram_cap_pages,
            page_k_b: STRIDES[0],
            page_s_b: STRIDES[2],
            write_ring_pages: 16,
            window_pages: 32,
        })
        .unwrap()
    }

    pub(crate) fn assert_plane_tok(
        pl: [&[u8]; 4],
        qi: usize,
        phys: usize,
        toff: usize,
        pos: usize,
    ) {
        let (pat, so) = (page_bytes(qi, pos / KV_PAGE_TOKENS), pos % KV_PAGE_TOKENS);
        for h in 0..N_KVH {
            for p in 0..4 {
                let s = (h * KV_PAGE_TOKENS + so) * TOK_B[p];
                let d = phys * STRIDES[p] + (h * KV_PAGE_TOKENS + toff) * TOK_B[p];
                assert_eq!(&pl[p][d..d + TOK_B[p]], &pat[p][s..s + TOK_B[p]]);
            }
        }
    }

    pub(crate) struct SimHost(pub(crate) [Vec<Vec<u8>>; 4]);

    impl SimHost {
        pub(crate) fn new(layers: usize, win: usize) -> Self {
            Self(std::array::from_fn(|p| {
                vec![vec![0u8; win * STRIDES[p]]; layers]
            }))
        }

        pub(crate) fn planes_mut(&mut self, qi: usize) -> [&mut [u8]; 4] {
            let [k, v, ks, vs] = &mut self.0;
            [&mut k[qi], &mut v[qi], &mut ks[qi], &mut vs[qi]]
        }

        pub(crate) fn prep_write(&mut self, pool: &mut QsaColdBlockPool, start: usize, cnt: usize) {
            let mut pl = self
                .0
                .each_mut()
                .map(|p| p.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
            pool.prepare_write_range(start, cnt, &mut pl).unwrap();
        }

        pub(crate) fn ensure(&mut self, pool: &mut QsaColdBlockPool, qi: usize, pages: &[usize]) {
            let mut pl = self.planes_mut(qi);
            pool.ensure_layer_pages_resident(qi, pages, &mut pl)
                .unwrap();
        }

        pub(crate) fn write_pages(
            &mut self,
            pool: &mut QsaColdBlockPool,
            wpt: &[i32],
            lpages: &[usize],
        ) {
            for &lp in lpages {
                self.prep_write(pool, lp * KV_PAGE_TOKENS, KV_PAGE_TOKENS);
                let slot = wpt[lp] as usize;
                for qi in 0..self.0[0].len() {
                    let pat = page_bytes(qi, lp);
                    for p in 0..4 {
                        let b = STRIDES[p];
                        self.0[p][qi][slot * b..(slot + 1) * b].copy_from_slice(&pat[p]);
                    }
                }
            }
        }

        pub(crate) fn assert_tok(&self, rpt: &[i32], qi: usize, pos: usize, remapped: i32) {
            let r = remapped as usize;
            assert_eq!(r % KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS);
            let pl = [
                &self.0[0][qi][..],
                &self.0[1][qi],
                &self.0[2][qi],
                &self.0[3][qi],
            ];
            assert_plane_tok(
                pl,
                qi,
                rpt[r / KV_PAGE_TOKENS] as usize,
                r % KV_PAGE_TOKENS,
                pos,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use std::io::Write as _;

    #[test]
    fn qsa_cold_pool_remigration_reads_the_committed_boundary_page() {
        let mut pool = make_pool(1, 512, 256);
        let (wpt, rpt) = (pool.build_write_page_table(), pool.build_read_page_table());
        let mut host = SimHost::new(1, pool.window_pages());
        let cap = 256 * KV_PAGE_TOKENS;
        host.write_pages(&mut pool, &wpt, &[255, 256]);
        pool.invalidate_from_pos(cap + 1);
        assert_eq!(pool.resident_slot_of(0, 256), Some(0));
        assert_eq!(pool.resident_slot_of(0, 255), Some(15));
        pool.invalidate_from_pos(cap);
        assert_eq!(pool.resident_slot_of(0, 256), None);

        // The last contiguous migration window overwrites ring slot 15 with page 239.
        let pages: [_; 32] = std::array::from_fn(|i| page_bytes(0, 224 + i));
        host.0 = std::array::from_fn(|p| {
            let plane = pages.iter().flat_map(|page| &page[p]).copied().collect();
            vec![plane]
        });
        let [k, v, ks, vs] = host.planes_mut(0);
        pool.spill_layer_contiguous_pages(0, 224, 32, [k, v, ks, vs])
            .unwrap();
        host.prep_write(&mut pool, cap, 1);
        host.ensure(&mut pool, 0, &[255]);
        let mut rem = [0];
        pool.remap_positions_for_decode(0, &[(cap - 1) as i32], 0, &mut rem)
            .unwrap();
        host.assert_tok(&rpt, 0, cap - 1, rem[0]);
    }

    #[test]
    fn qsa_cold_pool_1m_spill_stream_and_remap_parity_vs_contiguous_ram() {
        let (max_p, vp) = (1_048_576 / KV_PAGE_TOKENS, 256);
        let vtok = vp * KV_PAGE_TOKENS;
        let mut pool = make_pool(2, max_p, vp);
        let (wpt, rpt) = (pool.build_write_page_table(), pool.build_read_page_table());
        assert_eq!((wpt.len(), rpt.len()), (max_p, vp + 32));
        assert_eq!(
            (pool.window_pages(), pool.write_ring_pages(), pool.lru_cap()),
            (32, 16, 16)
        );

        let mut host = SimHost::new(2, 32);
        assert_eq!(host.0[0][0].len() * 512, max_p * STRIDES[0]);
        host.write_pages(&mut pool, &wpt, &[0, 256, 4_096, 8_192, 16_382, 16_383]);
        assert_eq!(pool.stats.nvme_blocks_written, 6);
        let rs = |lp| pool.resident_slot_of(0, lp);
        assert_eq!(
            (rs(8_192), rs(16_382), rs(16_383)),
            (Some(0), Some(14), Some(15))
        );
        assert_eq!((rs(256), rs(4_096)), (None, None));

        let sel = [42_i32, 16_389, 262_177, 524_300, 1_048_575];
        host.ensure(&mut pool, 1, &[256, 4_096, 8_192, 16_383]);
        assert_eq!(
            (pool.stats.nvme_blocks_read, pool.stats.cache_misses),
            (2, 2)
        );

        let mut rem = [0_i32; 5];
        pool.remap_positions_for_decode(1, &sel, vtok, &mut rem)
            .unwrap();
        assert_eq!(rem[0], 42);
        assert!(rem[1..].iter().all(|&p| p as usize >= vtok));
        host.assert_tok(&rpt, 1, 16_389, rem[1]);
        host.assert_tok(&rpt, 1, 262_177, rem[2]);
        host.assert_tok(&rpt, 1, 524_300, rem[3]);
        host.assert_tok(&rpt, 1, 1_048_575, rem[4]);
    }

    #[test]
    fn qsa_cold_pool_lru_hit_eviction_rollback_corruption_and_drop_cleanup() {
        let mut pool = make_pool(1, 512, 16);
        let dir = pool.pool_dir.clone();
        assert!(dir.exists());
        let (wpt, rpt) = (pool.build_write_page_table(), pool.build_read_page_table());
        let mut host = SimHost::new(1, pool.window_pages());
        let colliding: [usize; 18] = std::array::from_fn(|i| i * 16);
        host.write_pages(&mut pool, &wpt, &colliding);
        assert_eq!(
            (
                pool.stats.nvme_blocks_written,
                pool.resident_slot_of(0, 272)
            ),
            (17, Some(0))
        );

        host.ensure(&mut pool, 0, &colliding[..16]);
        let s = &pool.stats;
        assert_eq!(
            (s.nvme_blocks_read, s.cache_misses, s.cache_hits),
            (16, 16, 0)
        );
        host.ensure(&mut pool, 0, &[16]);
        assert_eq!(
            (pool.stats.nvme_blocks_read, pool.stats.cache_hits),
            (16, 1)
        );
        host.ensure(&mut pool, 0, &[256]);
        assert_eq!(
            (pool.stats.nvme_blocks_read, pool.stats.cache_evictions),
            (17, 1)
        );
        assert!(pool.resident_slot_of(0, 0).is_none());
        assert!(pool.resident_slot_of(0, 16).is_some() && pool.resident_slot_of(0, 256).is_some());

        host.ensure(&mut pool, 0, &[0]);
        let mut rem = [0_i32; 1];
        pool.remap_positions_for_decode(0, &[13], 0, &mut rem)
            .unwrap();
        host.assert_tok(&rpt, 0, 13, rem[0]);

        let p256 = pool.block_path(0, 256);
        assert!(p256.exists());
        pool.invalidate_from_pos(17 * KV_PAGE_TOKENS);
        assert!(!p256.exists());
        assert_eq!(
            (pool.resident_slot_of(0, 256), pool.resident_slot_of(0, 272)),
            (None, None)
        );

        assert!(pool.needs_sync_before_write(16 * KV_PAGE_TOKENS + 5, 1));
        host.prep_write(&mut pool, 16 * KV_PAGE_TOKENS + 5, 1);
        assert_eq!(pool.resident_slot_of(0, 16), Some(0));
        let pat16 = page_bytes(0, 16);
        let h0 = [
            &host.0[0][0][..STRIDES[0]],
            &host.0[1][0][..STRIDES[1]],
            &host.0[2][0][..STRIDES[2]],
            &host.0[3][0][..STRIDES[3]],
        ];
        assert_eq!(h0, [&pat16[0][..], &pat16[1], &pat16[2], &pat16[3]]);

        let p0 = pool.block_path(0, 0);
        let mut raw = fs::read(&p0).unwrap();
        raw[QKV_HEADER_BYTES] ^= 0x01;
        fs::File::create(&p0).unwrap().write_all(&raw).unwrap();
        pool.lru_caches[0].reset();
        let mut dst: [Vec<u8>; 4] = std::array::from_fn(|p| vec![0u8; STRIDES[p]]);
        let [dk, dv, dks, dvs] = &mut dst;
        let hp = [
            &host.0[0][0][..],
            &host.0[1][0],
            &host.0[2][0],
            &host.0[3][0],
        ];
        assert!(pool
            .read_logical_planes(0, 0, 1, hp, &mut [dk, dv, dks, dvs])
            .is_err());

        drop(pool);
        assert!(!dir.exists());
    }

    fn concat_pages(qi: usize, pages: &[usize]) -> [Vec<u8>; 4] {
        let pats: Vec<[Vec<u8>; 4]> = pages.iter().map(|&lp| page_bytes(qi, lp)).collect();
        std::array::from_fn(|p| pats.iter().flat_map(|pat| &pat[p]).copied().collect())
    }

    fn assert_aligned_disk_blocks(pool: &QsaColdBlockPool, qi: usize, pages: &[usize]) {
        for &lp in pages {
            let meta = fs::metadata(pool.block_path(qi, lp)).unwrap();
            assert_eq!(meta.len() as usize, pool.block_disk_bytes());
            assert_eq!(meta.len() as usize % DIRECT_BLOCK_ALIGN, 0);
            assert!(pool.is_page_spilled(qi, lp));
        }
    }

    #[test]
    fn qsa_cold_pool_zero_host_direct_nvme_spill_and_readback_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let mut pool = QsaColdBlockPool::new_zero_host(&QsaColdPoolConfig {
            spill_root: tmp.path().to_path_buf(),
            num_kv_layers: 2,
            max_pages: 8_192,
            vram_cap_pages: 64,
            page_k_b: STRIDES[0],
            page_s_b: STRIDES[2],
            write_ring_pages: 16,
            window_pages: 32,
        })
        .unwrap();
        let dir = pool.pool_dir.clone();
        assert!(pool.is_zero_host_kv());
        assert_eq!(pool.host_usm_budget_bytes(), 0);
        assert_eq!(
            (pool.window_pages(), pool.write_ring_pages(), pool.lru_cap()),
            (0, 0, 0)
        );
        assert_eq!(pool.block_disk_bytes() % DIRECT_BLOCK_ALIGN, 0);
        assert_eq!(pool.build_write_page_table(), [] as [i32; 0]);
        assert_eq!(pool.build_read_page_table(), [] as [i32; 0]);
        assert_eq!(pool.resident_slot_of(0, 0), None);
        assert!(!pool.needs_sync_before_write(0, KV_PAGE_TOKENS));

        let l0_pages = [3, 19, 4_096];
        let l1_pages = [7, 512];
        let l0_src = concat_pages(0, &l0_pages);
        let l1_src = concat_pages(1, &l1_pages);
        assert_eq!(
            pool.spill_vram_pages_direct(
                0,
                &l0_pages,
                [&l0_src[0], &l0_src[1], &l0_src[2], &l0_src[3]],
            )
            .unwrap(),
            3
        );
        assert_eq!(
            pool.spill_vram_pages_direct(
                1,
                &l1_pages,
                [&l1_src[0], &l1_src[1], &l1_src[2], &l1_src[3]],
            )
            .unwrap(),
            2
        );
        assert_aligned_disk_blocks(&pool, 0, &l0_pages);
        assert_aligned_disk_blocks(&pool, 1, &l1_pages);

        let read_order = [4_096, 3, 19];
        let exp_order = concat_pages(0, &read_order);
        let mut dst: [Vec<u8>; 4] = std::array::from_fn(|p| vec![0u8; 3 * STRIDES[p]]);
        let [dk, dv, dks, dvs] = &mut dst;
        assert_eq!(
            pool.read_cold_pages_direct(0, &read_order, &mut [dk, dv, dks, dvs])
                .unwrap(),
            3
        );
        assert_eq!(dst, exp_order);

        let mut single: [Vec<u8>; 4] = std::array::from_fn(|p| vec![0u8; STRIDES[p]]);
        let [sk, sv, sks, svs] = &mut single;
        pool.read_logical_planes(1, 512, 1, [&[], &[], &[], &[]], &mut [sk, sv, sks, svs])
            .unwrap();
        assert_eq!(single, page_bytes(1, 512));

        let mut empty_host: [&mut [u8]; 4] = [&mut [], &mut [], &mut [], &mut []];
        assert!(pool
            .ensure_layer_pages_resident(0, &[3], &mut empty_host)
            .is_err());
        assert!(pool.submit_prefetch_layer_pages(0, &[3]).is_err());

        let p4096 = pool.block_path(0, 4_096);
        assert!(p4096.exists());
        pool.invalidate_from_pos(20 * KV_PAGE_TOKENS);
        assert!(!p4096.exists());
        assert!(!pool.is_page_spilled(0, 4_096));
        assert!(pool.is_page_spilled(0, 19));

        drop(pool);
        assert!(!dir.exists());
    }

    #[test]
    fn qsa_cold_pool_zero_host_rejects_missing_or_invalid_spill_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let file_path = tmp.path().join("not_a_dir");
        fs::write(&file_path, b"x").unwrap();

        assert!(validate_zero_host_spill_dir(None).is_err());
        assert!(validate_zero_host_spill_dir(Some(Path::new(""))).is_err());
        assert!(validate_zero_host_spill_dir(Some(&file_path)).is_err());
        assert!(validate_zero_host_spill_dir(Some(tmp.path())).is_ok());

        let base_cfg = |spill_root: PathBuf, vram_cap_pages: usize| QsaColdPoolConfig {
            spill_root,
            num_kv_layers: 1,
            max_pages: 64,
            vram_cap_pages,
            page_k_b: STRIDES[0],
            page_s_b: STRIDES[2],
            write_ring_pages: 16,
            window_pages: 32,
        };
        assert!(QsaColdBlockPool::new_zero_host(&base_cfg(PathBuf::new(), 16)).is_err());
        assert!(QsaColdBlockPool::new_zero_host(&base_cfg(file_path, 16)).is_err());
        assert!(QsaColdBlockPool::new_zero_host(&base_cfg(tmp.path().to_path_buf(), 0)).is_err());
    }
}
