//! On-demand NVMe sparse KV block pool (`QsaColdBlockPool`) for 1M-context QSA layers.
//!
//! Keeps a bounded pinned Host-USM window (`write_ring_pages + lru_cache_pages`, default `512`
//! 64-token pages = `32,768` tokens) regardless of `max_ctx` (up to `1,048,576` tokens),
//! spilling completed cold 64-token Q8_0 KV pages to an auto-cleaned NVMe directory via
//! [`xedeek_cpu_moe::DirectBlockIo`] (`io_uring + O_DIRECT`) and streaming selected top-K cold
//! pages back on demand with `O(1)` page-table / `row_slots` remapping.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use xedeek_core::fnv1a_64;
use xedeek_cpu_moe::{
    DirectBlockIo, DirectBlockRead, DirectBlockWrite, DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD,
};

use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

/// Default `max_ctx` threshold (`128K` tokens) above which QSA cold KV spills to NVMe.
/// Contexts `<= 128K` stay on the contiguous Host-USM fast path with zero extra sync/I/O.
pub const DEFAULT_QSA_NVME_THRESHOLD_TOKENS: usize = 131_072;
/// Default number of live write-tail ring pages (`16` pages = `1,024` tokens >= `PREFILL_CHUNK_M`).
pub const DEFAULT_QSA_COLD_WRITE_RING_PAGES: usize = 16;
/// Default bounded Pinned Host-USM window size in 64-token pages (`512` pages = `32,768` tokens).
pub const DEFAULT_QSA_COLD_WINDOW_PAGES: usize = 512;

const QKV_BLOCK_MAGIC: [u8; 8] = *b"XDKQKV01";
const QKV_HEADER_BYTES: usize = 24;

/// Telemetry counters for [`QsaColdBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct QsaColdPoolStats {
    pub(crate) spills: u64,
    pub(crate) nvme_blocks_written: u64,
    pub(crate) nvme_blocks_read: u64,
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) cache_evictions: u64,
}

#[derive(Debug)]
struct LayerLruCache {
    slot_begin: usize,
    slot_cap: usize,
    page_to_slot: HashMap<usize, usize>,
    slot_to_page: Vec<Option<usize>>,
    slot_last_use: Vec<u64>,
    slot_pinned_epoch: Vec<u64>,
    clock: u64,
    batch_epoch: u64,
}

impl LayerLruCache {
    fn new(slot_begin: usize, slot_cap: usize) -> Self {
        Self {
            slot_begin,
            slot_cap,
            page_to_slot: HashMap::with_capacity(slot_cap),
            slot_to_page: vec![None; slot_cap],
            slot_last_use: vec![0; slot_cap],
            slot_pinned_epoch: vec![0; slot_cap],
            clock: 0,
            batch_epoch: 1,
        }
    }

    fn reset(&mut self) {
        self.page_to_slot.clear();
        self.slot_to_page.fill(None);
        self.slot_last_use.fill(0);
        self.slot_pinned_epoch.fill(0);
        self.clock = 0;
        self.batch_epoch = 1;
    }

    fn begin_batch(&mut self) {
        self.batch_epoch = self.batch_epoch.wrapping_add(1);
        if self.batch_epoch == 0 {
            self.slot_pinned_epoch.fill(0);
            self.batch_epoch = 1;
        }
    }

    fn get_and_pin(&mut self, lpage: usize) -> Option<usize> {
        let &phys_slot = self.page_to_slot.get(&lpage)?;
        let idx = phys_slot - self.slot_begin;
        self.clock = self.clock.wrapping_add(1);
        self.slot_last_use[idx] = self.clock;
        self.slot_pinned_epoch[idx] = self.batch_epoch;
        Some(phys_slot)
    }

    fn peek(&self, lpage: usize) -> Option<usize> {
        self.page_to_slot.get(&lpage).copied()
    }

    fn invalidate(&mut self, lpage: usize) {
        if let Some(phys_slot) = self.page_to_slot.remove(&lpage) {
            let idx = phys_slot - self.slot_begin;
            self.slot_to_page[idx] = None;
            self.slot_last_use[idx] = 0;
            self.slot_pinned_epoch[idx] = 0;
        }
    }

    fn invalidate_above(&mut self, max_valid_page: usize) {
        for idx in 0..self.slot_cap {
            if let Some(p) = self.slot_to_page[idx] {
                if p > max_valid_page {
                    self.page_to_slot.remove(&p);
                    self.slot_to_page[idx] = None;
                    self.slot_last_use[idx] = 0;
                    self.slot_pinned_epoch[idx] = 0;
                }
            }
        }
    }

    /// Allocates or LRU-evicts an unpinned slot for `lpage`, returning `(phys_slot, evicted)`.
    fn allocate_and_pin(&mut self, lpage: usize) -> Result<(usize, bool), EngineError> {
        if let Some(slot) = self.get_and_pin(lpage) {
            return Ok((slot, false));
        }
        let mut victim: Option<(usize, u64)> = None;
        for idx in 0..self.slot_cap {
            if self.slot_pinned_epoch[idx] == self.batch_epoch {
                continue;
            }
            if self.slot_to_page[idx].is_none() {
                victim = Some((idx, 0));
                break;
            }
            let ts = self.slot_last_use[idx];
            if victim.is_none_or(|(_, best_ts)| ts < best_ts) {
                victim = Some((idx, ts));
            }
        }
        let Some((idx, _)) = victim else {
            return Err(EngineError::SparseSlotCache(
                "QSA cold block pool LRU slots exhausted within single batch",
            ));
        };
        let evicted = if let Some(old_page) = self.slot_to_page[idx] {
            self.page_to_slot.remove(&old_page);
            true
        } else {
            false
        };
        let phys_slot = self.slot_begin + idx;
        self.clock = self.clock.wrapping_add(1);
        self.slot_to_page[idx] = Some(lpage);
        self.slot_last_use[idx] = self.clock;
        self.slot_pinned_epoch[idx] = self.batch_epoch;
        self.page_to_slot.insert(lpage, phys_slot);
        Ok((phys_slot, evicted))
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

/// Manages bounded Pinned Host-USM KV pages + on-demand `DirectBlockIo` NVMe cold KV streaming.
pub(crate) struct QsaColdBlockPool {
    pool_dir: PathBuf,
    io: DirectBlockIo,
    num_kv_layers: usize,
    max_pages: usize,
    page_k_b: usize,
    page_s_b: usize,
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
        if cfg.num_kv_layers == 0 || cfg.max_pages == 0 || cfg.page_k_b == 0 || cfg.page_s_b == 0 {
            return Err(EngineError::InvalidKvPlan(
                "QsaColdBlockPool requires positive layer, page, and stride dimensions",
            ));
        }
        let write_ring_pages = cfg.write_ring_pages.max(DEFAULT_QSA_COLD_WRITE_RING_PAGES);
        let min_window = write_ring_pages.saturating_add(16);
        let window_pages = cfg
            .window_pages
            .max(min_window)
            .min(cfg.max_pages.max(min_window));
        let lru_cap = window_pages - write_ring_pages;

        let payload_bytes = cfg
            .page_k_b
            .checked_mul(2)
            .and_then(|v| v.checked_add(cfg.page_s_b.checked_mul(2)?))
            .ok_or(EngineError::InvalidKvPlan(
                "QSA block payload size overflow",
            ))?;
        let block_disk_bytes = QKV_HEADER_BYTES
            .checked_add(payload_bytes)
            .and_then(|v| v.checked_next_multiple_of(DIRECT_BLOCK_ALIGN))
            .ok_or(EngineError::InvalidKvPlan("QSA block disk size overflow"))?;

        static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        let pool_dir = cfg
            .spill_root
            .join(format!("xedeek_qsa_kv_{}_{id}", std::process::id()));
        fs::create_dir_all(&pool_dir)
            .map_err(|e| EngineError::Runtime(format!("create QSA cold pool dir failed: {e}")))?;
        for qi in 0..cfg.num_kv_layers {
            fs::create_dir_all(pool_dir.join(format!("l{qi:02}")))
                .map_err(|e| EngineError::Runtime(format!("create QSA layer dir failed: {e}")))?;
        }

        let io = DirectBlockIo::new(DIRECT_BLOCK_DEFAULT_QD, block_disk_bytes)?;
        let mut lru_caches = Vec::with_capacity(cfg.num_kv_layers);
        for _ in 0..cfg.num_kv_layers {
            lru_caches.push(LayerLruCache::new(write_ring_pages, lru_cap));
        }

        Ok(Self {
            pool_dir,
            io,
            num_kv_layers: cfg.num_kv_layers,
            max_pages: cfg.max_pages,
            page_k_b: cfg.page_k_b,
            page_s_b: cfg.page_s_b,
            payload_bytes,
            block_disk_bytes,
            vram_cap_pages: cfg.vram_cap_pages,
            write_ring_pages,
            window_pages,
            ring_slots: vec![None; write_ring_pages],
            spilled_per_layer: vec![vec![false; cfg.max_pages]; cfg.num_kv_layers],
            lru_caches,
            stats: QsaColdPoolStats::default(),
        })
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
        self.window_pages - self.write_ring_pages
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn stats(&self) -> QsaColdPoolStats {
        self.stats
    }

    /// Builds the static write page-table (`max_pages` entries mapping `lpage -> lpage % write_ring_pages`).
    #[must_use]
    pub(crate) fn build_write_page_table(&self) -> Vec<i32> {
        (0..self.max_pages)
            .map(|p| (p % self.write_ring_pages) as i32)
            .collect()
    }

    /// Builds the static read page-table (`vram_cap_pages + window_pages` entries where
    /// `table[vram_cap_pages + slot] == slot` so remapped cold tokens always satisfy `>= vram_cap`).
    #[must_use]
    pub(crate) fn build_read_page_table(&self) -> Vec<i32> {
        let mut table = vec![0i32; self.vram_cap_pages + self.window_pages];
        for slot in 0..self.window_pages {
            table[self.vram_cap_pages + slot] = slot as i32;
        }
        table
    }

    /// Returns `true` if writing `[pos_start..pos_start + m)` requires spilling an occupied
    /// write-ring slot or preloading a partial boundary page from NVMe before GPU writes begin.
    #[must_use]
    pub(crate) fn needs_sync_before_write(&self, pos_start: usize, m: usize) -> bool {
        if m == 0 {
            return false;
        }
        let p0 = pos_start / KV_PAGE_TOKENS;
        let p1 = (pos_start + m - 1) / KV_PAGE_TOKENS;
        for lpage in p0..=p1 {
            let slot = lpage % self.write_ring_pages;
            if let Some(old) = self.ring_slots[slot] {
                if old != lpage {
                    return true;
                }
            }
        }
        if !pos_start.is_multiple_of(KV_PAGE_TOKENS) {
            let slot = p0 % self.write_ring_pages;
            if self.ring_slots[slot] != Some(p0)
                && self.spilled_per_layer[0].get(p0).copied().unwrap_or(false)
            {
                return true;
            }
        }
        false
    }

    /// Spills any colliding dirty write-ring slots across all layers to NVMe via one batched
    /// `DirectBlockIo` write, reloads a partially filled boundary page if needed, and marks
    /// `[p0..=p1]` active in `ring_slots` (invalidating any stale LRU read-cache copies).
    pub(crate) fn prepare_write_range(
        &mut self,
        pos_start: usize,
        m: usize,
        host_k: &mut [&mut [u8]],
        host_v: &mut [&mut [u8]],
        host_ks: &mut [&mut [u8]],
        host_vs: &mut [&mut [u8]],
    ) -> Result<usize, EngineError> {
        if m == 0 {
            return Ok(0);
        }
        let p0 = pos_start / KV_PAGE_TOKENS;
        let p1 = (pos_start + m - 1) / KV_PAGE_TOKENS;
        if p1 >= self.max_pages {
            return Err(EngineError::InvalidKvPlan(
                "QSA write page exceeds max_pages",
            ));
        }

        let mut colliding: Vec<(usize, usize)> = Vec::new();
        for lpage in p0..=p1 {
            let slot = lpage % self.write_ring_pages;
            if let Some(old_page) = self.ring_slots[slot] {
                if old_page != lpage {
                    colliding.push((slot, old_page));
                }
            }
            for cache in &mut self.lru_caches {
                cache.invalidate(lpage);
            }
        }

        let spilled_pages = colliding.len();
        if !colliding.is_empty() {
            let total_blocks = colliding.len() * self.num_kv_layers;
            let mut encoded: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(total_blocks);
            for qi in 0..self.num_kv_layers {
                for &(slot, old_page) in &colliding {
                    let k_off = slot * self.page_k_b;
                    let s_off = slot * self.page_s_b;
                    let buf = self.encode_block(
                        qi,
                        old_page,
                        &host_k[qi][k_off..k_off + self.page_k_b],
                        &host_v[qi][k_off..k_off + self.page_k_b],
                        &host_ks[qi][s_off..s_off + self.page_s_b],
                        &host_vs[qi][s_off..s_off + self.page_s_b],
                    );
                    encoded.push((self.block_path(qi, old_page), buf));
                }
            }
            let writes: Vec<DirectBlockWrite<'_>> = encoded
                .iter()
                .map(|(path, data)| DirectBlockWrite { path, data })
                .collect();
            self.io.write_blocks_batch(&writes)?;
            for qi in 0..self.num_kv_layers {
                for &(_, old_page) in &colliding {
                    self.spilled_per_layer[qi][old_page] = true;
                }
            }
            self.stats.spills += 1;
            self.stats.nvme_blocks_written += total_blocks as u64;
        }

        // If appending into the middle of a previously spilled boundary page, preload its
        // existing prefix tokens into the write-ring slot before GPU writes the tail tokens.
        if !pos_start.is_multiple_of(KV_PAGE_TOKENS) {
            let slot = p0 % self.write_ring_pages;
            if self.ring_slots[slot] != Some(p0) && self.spilled_per_layer[0][p0] {
                let mut paths = Vec::with_capacity(self.num_kv_layers);
                for qi in 0..self.num_kv_layers {
                    paths.push(self.block_path(qi, p0));
                }
                let reads: Vec<DirectBlockRead<'_>> = paths
                    .iter()
                    .map(|p| DirectBlockRead {
                        path: p,
                        expected_len: self.block_disk_bytes,
                    })
                    .collect();
                let mut raw_bufs = vec![Vec::new(); reads.len()];
                self.io.read_blocks_batch(&reads, &mut raw_bufs)?;
                let k_off = slot * self.page_k_b;
                let s_off = slot * self.page_s_b;
                for (qi, raw) in raw_bufs.iter().enumerate() {
                    self.decode_block_into(
                        qi,
                        p0,
                        raw,
                        &mut host_k[qi][k_off..k_off + self.page_k_b],
                        &mut host_v[qi][k_off..k_off + self.page_k_b],
                        &mut host_ks[qi][s_off..s_off + self.page_s_b],
                        &mut host_vs[qi][s_off..s_off + self.page_s_b],
                    )?;
                }
                self.stats.nvme_blocks_read += self.num_kv_layers as u64;
            }
        }

        for lpage in p0..=p1 {
            self.ring_slots[lpage % self.write_ring_pages] = Some(lpage);
        }
        Ok(spilled_pages)
    }

    /// Spills contiguous logical pages `[start_page .. start_page + num_pages)` for layer `qi`
    /// straight to NVMe (used by VRAM->Host migration and prefix-cache restore).
    pub(crate) fn spill_layer_contiguous_pages(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        k_bytes: &[u8],
        v_bytes: &[u8],
        ks_bytes: &[u8],
        vs_bytes: &[u8],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        let end_page = start_page + num_pages;
        if qi >= self.num_kv_layers || end_page > self.max_pages {
            return Err(EngineError::InvalidKvPlan(
                "spill_layer_contiguous_pages out of bounds",
            ));
        }
        let mut encoded: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(num_pages);
        for i in 0..num_pages {
            let lpage = start_page + i;
            let k_off = i * self.page_k_b;
            let s_off = i * self.page_s_b;
            let buf = self.encode_block(
                qi,
                lpage,
                &k_bytes[k_off..k_off + self.page_k_b],
                &v_bytes[k_off..k_off + self.page_k_b],
                &ks_bytes[s_off..s_off + self.page_s_b],
                &vs_bytes[s_off..s_off + self.page_s_b],
            );
            encoded.push((self.block_path(qi, lpage), buf));
        }
        let writes: Vec<DirectBlockWrite<'_>> = encoded
            .iter()
            .map(|(path, data)| DirectBlockWrite { path, data })
            .collect();
        self.io.write_blocks_batch(&writes)?;
        for i in 0..num_pages {
            let lpage = start_page + i;
            self.spilled_per_layer[qi][lpage] = true;
            self.lru_caches[qi].invalidate(lpage);
        }
        self.stats.spills += 1;
        self.stats.nvme_blocks_written += num_pages as u64;
        Ok(())
    }

    /// Ensures every logical page in `logical_pages` is resident in `host_{k,v,ks,vs}` for layer
    /// `qi` (either in the live write ring or in the per-layer LRU read cache), batch-reading any
    /// missed pages via `DirectBlockIo`.
    pub(crate) fn ensure_layer_pages_resident(
        &mut self,
        qi: usize,
        logical_pages: &[usize],
        host_k: &mut [u8],
        host_v: &mut [u8],
        host_ks: &mut [u8],
        host_vs: &mut [u8],
    ) -> Result<(), EngineError> {
        if qi >= self.num_kv_layers {
            return Err(EngineError::InvalidKvPlan("QSA layer index out of bounds"));
        }
        self.lru_caches[qi].begin_batch();

        let mut seen = HashSet::with_capacity(logical_pages.len());
        let mut misses: Vec<(usize, usize, PathBuf)> = Vec::new();
        for &lpage in logical_pages {
            if !seen.insert(lpage) {
                continue;
            }
            if lpage >= self.max_pages {
                return Err(EngineError::InvalidKvPlan(
                    "QSA cold read page exceeds max_pages",
                ));
            }
            if self.ring_slots[lpage % self.write_ring_pages] == Some(lpage) {
                self.stats.cache_hits += 1;
                continue;
            }
            if self.lru_caches[qi].get_and_pin(lpage).is_some() {
                self.stats.cache_hits += 1;
                continue;
            }
            if !self.spilled_per_layer[qi][lpage] {
                return Err(EngineError::SparseSlotCache(
                    "requested QSA KV page neither resident in ring nor spilled to NVMe",
                ));
            }
            let (phys_slot, evicted) = self.lru_caches[qi].allocate_and_pin(lpage)?;
            if evicted {
                self.stats.cache_evictions += 1;
            }
            self.stats.cache_misses += 1;
            misses.push((lpage, phys_slot, self.block_path(qi, lpage)));
        }

        if misses.is_empty() {
            return Ok(());
        }

        let reads: Vec<DirectBlockRead<'_>> = misses
            .iter()
            .map(|(_, _, path)| DirectBlockRead {
                path,
                expected_len: self.block_disk_bytes,
            })
            .collect();
        let mut raw_bufs = vec![Vec::new(); reads.len()];
        self.io.read_blocks_batch(&reads, &mut raw_bufs)?;

        for ((lpage, phys_slot, _), raw) in misses.iter().zip(raw_bufs.iter()) {
            let k_off = phys_slot * self.page_k_b;
            let s_off = phys_slot * self.page_s_b;
            self.decode_block_into(
                qi,
                *lpage,
                raw,
                &mut host_k[k_off..k_off + self.page_k_b],
                &mut host_v[k_off..k_off + self.page_k_b],
                &mut host_ks[s_off..s_off + self.page_s_b],
                &mut host_vs[s_off..s_off + self.page_s_b],
            )?;
        }
        self.stats.nvme_blocks_read += misses.len() as u64;
        Ok(())
    }

    /// Returns the resident physical Host-USM slot `0..window_pages` for `(qi, lpage)`.
    #[inline]
    pub(crate) fn resident_slot_of(&self, qi: usize, lpage: usize) -> Option<usize> {
        let ring_slot = lpage % self.write_ring_pages;
        if self.ring_slots[ring_slot] == Some(lpage) {
            return Some(ring_slot);
        }
        self.lru_caches.get(qi).and_then(|c| c.peek(lpage))
    }

    /// Remaps `positions` for `gqa_usm_sparse_decode_256` with `d_read_page_table`:
    /// tokens `< effective_vram_cap` stay unchanged (read directly from GDDR6 VRAM);
    /// tokens `>= effective_vram_cap` remap to `(vram_cap_pages + phys_slot) * 64 + (pos % 64)`.
    pub(crate) fn remap_positions_for_decode(
        &self,
        qi: usize,
        positions: &[i32],
        effective_vram_cap: usize,
        out: &mut [i32],
    ) -> Result<(), EngineError> {
        if out.len() < positions.len() {
            return Err(EngineError::SparseSlotCache(
                "remap_positions_for_decode output buffer too small",
            ));
        }
        for (dst, &pos_i32) in out.iter_mut().zip(positions.iter()) {
            if pos_i32 < 0 {
                *dst = pos_i32;
                continue;
            }
            let pos = pos_i32 as usize;
            if pos < effective_vram_cap {
                *dst = pos_i32;
                continue;
            }
            let lpage = pos / KV_PAGE_TOKENS;
            let off = pos % KV_PAGE_TOKENS;
            let phys_slot =
                self.resident_slot_of(qi, lpage)
                    .ok_or(EngineError::SparseSlotCache(
                        "cold QSA page missing from resident window",
                    ))?;
            *dst = ((self.vram_cap_pages + phys_slot) * KV_PAGE_TOKENS + off) as i32;
        }
        Ok(())
    }

    /// Remaps `positions` directly into `[0..window_pages * 64)` for `gather_host_kv_tokens`.
    pub(crate) fn remap_positions_for_gather(
        &self,
        qi: usize,
        positions: &[i32],
        out: &mut Vec<i32>,
    ) -> Result<(), EngineError> {
        out.clear();
        out.reserve(positions.len());
        for &pos_i32 in positions {
            if pos_i32 < 0 {
                return Err(EngineError::SparseSlotCache(
                    "negative token position in gather remap",
                ));
            }
            let pos = pos_i32 as usize;
            let lpage = pos / KV_PAGE_TOKENS;
            let off = pos % KV_PAGE_TOKENS;
            let phys_slot =
                self.resident_slot_of(qi, lpage)
                    .ok_or(EngineError::SparseSlotCache(
                        "cold QSA page missing during gather remap",
                    ))?;
            out.push((phys_slot * KV_PAGE_TOKENS + off) as i32);
        }
        Ok(())
    }

    /// Reads logical pages `[start_page .. start_page + num_pages)` for layer `qi` into
    /// contiguous destination slices (combining live write-ring/LRU RAM and NVMe reads).
    #[expect(
        clippy::too_many_arguments,
        reason = "copies K/V pages and scales from ring/LRU/NVMe into contiguous snapshot or restore slices"
    )]
    pub(crate) fn read_logical_pages(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        host_k: &[u8],
        host_v: &[u8],
        host_ks: &[u8],
        host_vs: &[u8],
        dst_k: &mut [u8],
        dst_v: &mut [u8],
        dst_ks: &mut [u8],
        dst_vs: &mut [u8],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        let end_page = start_page + num_pages;
        if qi >= self.num_kv_layers || end_page > self.max_pages {
            return Err(EngineError::InvalidKvPlan(
                "read_logical_pages out of bounds",
            ));
        }

        let mut nvme_reqs: Vec<(usize, usize, PathBuf)> = Vec::new();
        for i in 0..num_pages {
            let lpage = start_page + i;
            let dk = i * self.page_k_b;
            let ds = i * self.page_s_b;
            if let Some(slot) = self.resident_slot_of(qi, lpage) {
                let sk = slot * self.page_k_b;
                let ss = slot * self.page_s_b;
                dst_k[dk..dk + self.page_k_b].copy_from_slice(&host_k[sk..sk + self.page_k_b]);
                dst_v[dk..dk + self.page_k_b].copy_from_slice(&host_v[sk..sk + self.page_k_b]);
                dst_ks[ds..ds + self.page_s_b].copy_from_slice(&host_ks[ss..ss + self.page_s_b]);
                dst_vs[ds..ds + self.page_s_b].copy_from_slice(&host_vs[ss..ss + self.page_s_b]);
            } else if self.spilled_per_layer[qi][lpage] {
                nvme_reqs.push((i, lpage, self.block_path(qi, lpage)));
            } else {
                dst_k[dk..dk + self.page_k_b].fill(0);
                dst_v[dk..dk + self.page_k_b].fill(0);
                dst_ks[ds..ds + self.page_s_b].fill(0);
                dst_vs[ds..ds + self.page_s_b].fill(0);
            }
        }

        if !nvme_reqs.is_empty() {
            let reads: Vec<DirectBlockRead<'_>> = nvme_reqs
                .iter()
                .map(|(_, _, path)| DirectBlockRead {
                    path,
                    expected_len: self.block_disk_bytes,
                })
                .collect();
            let mut raw_bufs = vec![Vec::new(); reads.len()];
            self.io.read_blocks_batch(&reads, &mut raw_bufs)?;
            for ((i, lpage, _), raw) in nvme_reqs.iter().zip(raw_bufs.iter()) {
                let dk = i * self.page_k_b;
                let ds = i * self.page_s_b;
                self.decode_block_into(
                    qi,
                    *lpage,
                    raw,
                    &mut dst_k[dk..dk + self.page_k_b],
                    &mut dst_v[dk..dk + self.page_k_b],
                    &mut dst_ks[ds..ds + self.page_s_b],
                    &mut dst_vs[ds..ds + self.page_s_b],
                )?;
            }
            self.stats.nvme_blocks_read += nvme_reqs.len() as u64;
        }
        Ok(())
    }

    /// Invalidates pages strictly past `valid_end` on speculative verify rollback.
    pub(crate) fn invalidate_from_pos(&mut self, valid_end: usize) {
        if valid_end == 0 {
            self.reset();
            return;
        }
        let max_valid_page = (valid_end - 1) / KV_PAGE_TOKENS;
        for slot in &mut self.ring_slots {
            if slot.is_some_and(|p| p > max_valid_page) {
                *slot = None;
            }
        }
        for cache in &mut self.lru_caches {
            cache.invalidate_above(max_valid_page);
        }
        let pool_dir = &self.pool_dir;
        for (qi, layer_flags) in self.spilled_per_layer.iter_mut().enumerate() {
            for (p, spilled) in layer_flags.iter_mut().enumerate().skip(max_valid_page + 1) {
                if *spilled {
                    *spilled = false;
                    let _ = fs::remove_file(Self::block_path_in(pool_dir, qi, p));
                }
            }
        }
    }

    /// Clears all in-memory page mappings and removes spilled NVMe block files for a fresh sequence.
    pub(crate) fn reset(&mut self) {
        self.ring_slots.fill(None);
        for cache in &mut self.lru_caches {
            cache.reset();
        }
        let pool_dir = &self.pool_dir;
        for (qi, layer_flags) in self.spilled_per_layer.iter_mut().enumerate() {
            for (p, spilled) in layer_flags.iter_mut().enumerate() {
                if *spilled {
                    *spilled = false;
                    let _ = fs::remove_file(Self::block_path_in(pool_dir, qi, p));
                }
            }
        }
    }

    fn block_path(&self, qi: usize, lpage: usize) -> PathBuf {
        Self::block_path_in(&self.pool_dir, qi, lpage)
    }

    fn block_path_in(pool_dir: &std::path::Path, qi: usize, lpage: usize) -> PathBuf {
        pool_dir
            .join(format!("l{qi:02}"))
            .join(format!("p{lpage:06}.qkv"))
    }

    fn encode_block(
        &self,
        qi: usize,
        lpage: usize,
        k: &[u8],
        v: &[u8],
        ks: &[u8],
        vs: &[u8],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; self.block_disk_bytes];
        let mut off = QKV_HEADER_BYTES;
        buf[off..off + self.page_k_b].copy_from_slice(k);
        off += self.page_k_b;
        buf[off..off + self.page_k_b].copy_from_slice(v);
        off += self.page_k_b;
        buf[off..off + self.page_s_b].copy_from_slice(ks);
        off += self.page_s_b;
        buf[off..off + self.page_s_b].copy_from_slice(vs);

        let checksum = fnv1a_64(&buf[QKV_HEADER_BYTES..QKV_HEADER_BYTES + self.payload_bytes]);
        buf[0..8].copy_from_slice(&QKV_BLOCK_MAGIC);
        buf[8..12].copy_from_slice(&(qi as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(lpage as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates block header/checksum and unpacks K/V data and scales in one pass"
    )]
    fn decode_block_into(
        &self,
        expected_qi: usize,
        expected_lpage: usize,
        raw: &[u8],
        dst_k: &mut [u8],
        dst_v: &mut [u8],
        dst_ks: &mut [u8],
        dst_vs: &mut [u8],
    ) -> Result<(), EngineError> {
        if raw.len() < QKV_HEADER_BYTES + self.payload_bytes
            || raw[0..8] != QKV_BLOCK_MAGIC
            || u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize != expected_qi
            || u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize != expected_lpage
        {
            return Err(EngineError::SparseSlotCache(
                "corrupt QSA NVMe KV block header",
            ));
        }
        let stored_sum = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let payload = &raw[QKV_HEADER_BYTES..QKV_HEADER_BYTES + self.payload_bytes];
        if fnv1a_64(payload) != stored_sum {
            return Err(EngineError::SparseSlotCache(
                "corrupt QSA NVMe KV block checksum",
            ));
        }
        let mut off = 0usize;
        dst_k.copy_from_slice(&payload[off..off + self.page_k_b]);
        off += self.page_k_b;
        dst_v.copy_from_slice(&payload[off..off + self.page_k_b]);
        off += self.page_k_b;
        dst_ks.copy_from_slice(&payload[off..off + self.page_s_b]);
        off += self.page_s_b;
        dst_vs.copy_from_slice(&payload[off..off + self.page_s_b]);
        Ok(())
    }
}

impl Drop for QsaColdBlockPool {
    fn drop(&mut self) {
        if self.stats.nvme_blocks_written > 0 || self.stats.nvme_blocks_read > 0 {
            tracing::debug!(
                dir = %self.pool_dir.display(),
                spilled_blocks = self.stats.nvme_blocks_written,
                read_blocks = self.stats.nvme_blocks_read,
                lru_hits = self.stats.cache_hits,
                lru_misses = self.stats.cache_misses,
                lru_evictions = self.stats.cache_evictions,
                "QSA NVMe cold KV pool teardown"
            );
        }
        let _ = fs::remove_dir_all(&self.pool_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prep::sparse_slot_cache::gather_host_kv_tokens;
    use std::io::Write as _;

    const TEST_NUM_QSA: usize = 2;
    const TEST_N_KVH: usize = 2;
    const TEST_HD: usize = 32;
    // Q8_0 layout: data_ht = hd = 32 B/head-tok, scale_ht = 1 u16 = 2 B/head-tok.
    const TEST_PAGE_K_B: usize = TEST_N_KVH * KV_PAGE_TOKENS * TEST_HD;
    const TEST_PAGE_S_B: usize = TEST_N_KVH * KV_PAGE_TOKENS * 2;
    const TEST_TOK_K_B: usize = TEST_HD;
    const TEST_TOK_S_B: usize = 2;

    fn deterministic_page_bytes(qi: usize, lpage: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let seed = ((qi as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((lpage as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let fill = |len: usize, salt: u64| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    let v = seed
                        .wrapping_add(salt)
                        .wrapping_add((i as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
                    ((v >> 24) ^ (v >> 56) ^ (i as u64)) as u8
                })
                .collect()
        };
        (
            fill(TEST_PAGE_K_B, 0x11),
            fill(TEST_PAGE_K_B, 0x22),
            fill(TEST_PAGE_S_B, 0x33),
            fill(TEST_PAGE_S_B, 0x44),
        )
    }

    struct SimHostBuffers {
        k: Vec<Vec<u8>>,
        v: Vec<Vec<u8>>,
        ks: Vec<Vec<u8>>,
        vs: Vec<Vec<u8>>,
    }

    impl SimHostBuffers {
        fn new(num_qsa: usize, window_pages: usize) -> Self {
            Self {
                k: vec![vec![0u8; window_pages * TEST_PAGE_K_B]; num_qsa],
                v: vec![vec![0u8; window_pages * TEST_PAGE_K_B]; num_qsa],
                ks: vec![vec![0u8; window_pages * TEST_PAGE_S_B]; num_qsa],
                vs: vec![vec![0u8; window_pages * TEST_PAGE_S_B]; num_qsa],
            }
        }

        fn prepare_write_range(
            &mut self,
            pool: &mut QsaColdBlockPool,
            pos_start: usize,
            count: usize,
        ) {
            let mut k_slices: Vec<&mut [u8]> = self.k.iter_mut().map(Vec::as_mut_slice).collect();
            let mut v_slices: Vec<&mut [u8]> = self.v.iter_mut().map(Vec::as_mut_slice).collect();
            let mut ks_slices: Vec<&mut [u8]> = self.ks.iter_mut().map(Vec::as_mut_slice).collect();
            let mut vs_slices: Vec<&mut [u8]> = self.vs.iter_mut().map(Vec::as_mut_slice).collect();
            pool.prepare_write_range(
                pos_start,
                count,
                &mut k_slices,
                &mut v_slices,
                &mut ks_slices,
                &mut vs_slices,
            )
            .expect("prepare_write_range");
        }

        fn write_logical_page(
            &mut self,
            pool: &mut QsaColdBlockPool,
            write_pt: &[i32],
            lpage: usize,
        ) {
            let pos_start = lpage * KV_PAGE_TOKENS;
            self.prepare_write_range(pool, pos_start, KV_PAGE_TOKENS);
            let slot = write_pt[lpage] as usize;
            let k_off = slot * TEST_PAGE_K_B;
            let s_off = slot * TEST_PAGE_S_B;
            for qi in 0..self.k.len() {
                let (pk, pv, pks, pvs) = deterministic_page_bytes(qi, lpage);
                self.k[qi][k_off..k_off + TEST_PAGE_K_B].copy_from_slice(&pk);
                self.v[qi][k_off..k_off + TEST_PAGE_K_B].copy_from_slice(&pv);
                self.ks[qi][s_off..s_off + TEST_PAGE_S_B].copy_from_slice(&pks);
                self.vs[qi][s_off..s_off + TEST_PAGE_S_B].copy_from_slice(&pvs);
            }
        }

        fn write_logical_pages(
            &mut self,
            pool: &mut QsaColdBlockPool,
            write_pt: &[i32],
            lpages: &[usize],
        ) {
            for &lpage in lpages {
                self.write_logical_page(pool, write_pt, lpage);
            }
        }

        fn assert_remapped_token_matches_reference(
            &self,
            read_pt: &[i32],
            qi: usize,
            logical_pos: usize,
            remapped_pos: i32,
        ) {
            let remapped = remapped_pos as usize;
            let rpage = remapped / KV_PAGE_TOKENS;
            let toff = remapped % KV_PAGE_TOKENS;
            assert_eq!(toff, logical_pos % KV_PAGE_TOKENS);
            let phys_slot = read_pt[rpage] as usize;
            let (ref_k, ref_v, ref_ks, ref_vs) =
                deterministic_page_bytes(qi, logical_pos / KV_PAGE_TOKENS);

            for h in 0..TEST_N_KVH {
                let k_rel = (h * KV_PAGE_TOKENS + toff) * TEST_TOK_K_B;
                let s_rel = (h * KV_PAGE_TOKENS + toff) * TEST_TOK_S_B;
                let k_abs = phys_slot * TEST_PAGE_K_B + k_rel;
                let s_abs = phys_slot * TEST_PAGE_S_B + s_rel;
                assert_eq!(
                    &self.k[qi][k_abs..k_abs + TEST_TOK_K_B],
                    &ref_k[k_rel..k_rel + TEST_TOK_K_B]
                );
                assert_eq!(
                    &self.v[qi][k_abs..k_abs + TEST_TOK_K_B],
                    &ref_v[k_rel..k_rel + TEST_TOK_K_B]
                );
                assert_eq!(
                    &self.ks[qi][s_abs..s_abs + TEST_TOK_S_B],
                    &ref_ks[s_rel..s_rel + TEST_TOK_S_B]
                );
                assert_eq!(
                    &self.vs[qi][s_abs..s_abs + TEST_TOK_S_B],
                    &ref_vs[s_rel..s_rel + TEST_TOK_S_B]
                );
            }
        }
    }

    fn copy_token_from_reference(
        qi: usize,
        logical_pos: usize,
        dst_k: &mut [u8],
        dst_v: &mut [u8],
        dst_ks: &mut [u8],
        dst_vs: &mut [u8],
        dst_tok_idx: usize,
    ) {
        let (ref_k, ref_v, ref_ks, ref_vs) =
            deterministic_page_bytes(qi, logical_pos / KV_PAGE_TOKENS);
        let src_off = logical_pos % KV_PAGE_TOKENS;
        let dst_page = dst_tok_idx / KV_PAGE_TOKENS;
        let dst_off = dst_tok_idx % KV_PAGE_TOKENS;
        for h in 0..TEST_N_KVH {
            let src_k = (h * KV_PAGE_TOKENS + src_off) * TEST_TOK_K_B;
            let src_s = (h * KV_PAGE_TOKENS + src_off) * TEST_TOK_S_B;
            let dk = dst_page * TEST_PAGE_K_B + (h * KV_PAGE_TOKENS + dst_off) * TEST_TOK_K_B;
            let ds = dst_page * TEST_PAGE_S_B + (h * KV_PAGE_TOKENS + dst_off) * TEST_TOK_S_B;
            dst_k[dk..dk + TEST_TOK_K_B].copy_from_slice(&ref_k[src_k..src_k + TEST_TOK_K_B]);
            dst_v[dk..dk + TEST_TOK_K_B].copy_from_slice(&ref_v[src_k..src_k + TEST_TOK_K_B]);
            dst_ks[ds..ds + TEST_TOK_S_B].copy_from_slice(&ref_ks[src_s..src_s + TEST_TOK_S_B]);
            dst_vs[ds..ds + TEST_TOK_S_B].copy_from_slice(&ref_vs[src_s..src_s + TEST_TOK_S_B]);
        }
    }

    #[test]
    fn qsa_cold_pool_1m_spill_stream_and_remap_parity_vs_contiguous_ram() {
        let max_pages = 1_048_576 / KV_PAGE_TOKENS; // 16,384 pages = 1M logical tokens
        let vram_cap_pages = 256; // 16,384 VRAM tokens
        let vram_cap_tokens = vram_cap_pages * KV_PAGE_TOKENS;
        let write_ring_pages = 16;
        let window_pages = 32; // Tiny 32-page Host-USM window (16 write ring + 16 LRU)

        let mut pool = QsaColdBlockPool::new(&QsaColdPoolConfig {
            spill_root: std::env::temp_dir(),
            num_kv_layers: TEST_NUM_QSA,
            max_pages,
            vram_cap_pages,
            page_k_b: TEST_PAGE_K_B,
            page_s_b: TEST_PAGE_S_B,
            write_ring_pages,
            window_pages,
        })
        .expect("create 1M QsaColdBlockPool");

        let write_pt = pool.build_write_page_table();
        let read_pt = pool.build_read_page_table();
        assert_eq!(write_pt.len(), max_pages);
        assert_eq!(read_pt.len(), vram_cap_pages + window_pages);
        assert_eq!(pool.window_pages(), window_pages);
        assert_eq!(pool.write_ring_pages(), write_ring_pages);
        assert_eq!(pool.lru_cap(), 16);

        // Host-USM stays bounded at window_pages (512x smaller than 1M contiguous).
        let mut host = SimHostBuffers::new(TEST_NUM_QSA, window_pages);
        assert_eq!(host.k[0].len(), window_pages * TEST_PAGE_K_B);
        assert_eq!(host.k[0].len() * 512, max_pages * TEST_PAGE_K_B);

        // Write sparse pages across the full 1M context including colliding ring slots (`% 16`):
        // pages 0, 256, 4096, 8192 all collide on ring slot 0; 16382 (slot 14), 16383 (slot 15) stay live in ring.
        host.write_logical_page(&mut pool, &write_pt, 0);
        host.write_logical_page(&mut pool, &write_pt, 256);
        host.write_logical_page(&mut pool, &write_pt, 4_096);
        host.write_logical_page(&mut pool, &write_pt, 8_192);
        host.write_logical_page(&mut pool, &write_pt, 16_382);
        host.write_logical_page(&mut pool, &write_pt, 16_383);

        // Ring collisions on slot 0 must have spilled pages 0, 256, 4096 across both layers (6 NVMe blocks).
        assert_eq!(pool.stats().nvme_blocks_written, 6);
        // Page 8192 is still live in write ring slot 0; 16382 in slot 14; 16383 in slot 15.
        assert_eq!(pool.resident_slot_of(0, 8_192), Some(0));
        assert_eq!(pool.resident_slot_of(0, 16_382), Some(14));
        assert_eq!(pool.resident_slot_of(0, 16_383), Some(15));
        assert_eq!(pool.resident_slot_of(0, 256), None);
        assert_eq!(pool.resident_slot_of(0, 4_096), None);

        // Sparse decode selection mixes:
        // - VRAM prefix token (pos 42 < 16384 -> stays 42 unchanged)
        // - NVMe-spilled cold tokens (page 256 @ 16389, page 4096 @ 262177)
        // - Live write-ring cold tokens (page 8192 @ 524300, page 16383 @ 1_048_575 = last token of 1M!)
        let sel = [42_i32, 16_389, 262_177, 524_300, 1_048_575];
        let cold_pages = [256usize, 4_096, 8_192, 16_383];
        pool.ensure_layer_pages_resident(
            1,
            &cold_pages,
            &mut host.k[1],
            &mut host.v[1],
            &mut host.ks[1],
            &mut host.vs[1],
        )
        .expect("stream cold pages for layer 1");

        // Only 2 pages (256, 4096) missed to NVMe; 8192 and 16383 hit the live write ring directly.
        assert_eq!(pool.stats().nvme_blocks_read, 2);
        assert_eq!(pool.stats().cache_misses, 2);

        let mut remapped = [0_i32; 5];
        pool.remap_positions_for_decode(1, &sel, vram_cap_tokens, &mut remapped)
            .expect("remap_positions_for_decode");

        // VRAM token stays untouched (< vram_cap_tokens); every cold token remaps >= vram_cap_tokens
        // and indexes exact bit-for-bit K/V/Ks/Vs via `read_pt`!
        assert_eq!(remapped[0], 42);
        assert!(remapped[1] as usize >= vram_cap_tokens);
        assert!(remapped[2] as usize >= vram_cap_tokens);
        assert!(remapped[3] as usize >= vram_cap_tokens);
        assert!(remapped[4] as usize >= vram_cap_tokens);
        host.assert_remapped_token_matches_reference(&read_pt, 1, 16_389, remapped[1]);
        host.assert_remapped_token_matches_reference(&read_pt, 1, 262_177, remapped[2]);
        host.assert_remapped_token_matches_reference(&read_pt, 1, 524_300, remapped[3]);
        host.assert_remapped_token_matches_reference(&read_pt, 1, 1_048_575, remapped[4]);

        // Verify `remap_positions_for_gather` + `gather_host_kv_tokens` matches contiguous RAM reference bit-for-bit.
        let gather_sel = [16_389_i32, 262_177, 1_048_575];
        let mut gather_remapped = Vec::new();
        pool.remap_positions_for_gather(1, &gather_sel, &mut gather_remapped)
            .expect("remap_positions_for_gather");
        let mut stage_k = vec![0u8; TEST_PAGE_K_B];
        let mut stage_v = vec![0u8; TEST_PAGE_K_B];
        let mut stage_ks = vec![0u8; TEST_PAGE_S_B];
        let mut stage_vs = vec![0u8; TEST_PAGE_S_B];
        gather_host_kv_tokens(
            &host.k[1],
            bytemuck::cast_slice(&host.ks[1]),
            &host.v[1],
            bytemuck::cast_slice(&host.vs[1]),
            &mut stage_k,
            bytemuck::cast_slice_mut(&mut stage_ks),
            &mut stage_v,
            bytemuck::cast_slice_mut(&mut stage_vs),
            &gather_remapped,
            TEST_N_KVH,
            TEST_HD,
        )
        .expect("gather_host_kv_tokens");

        let mut ref_k = vec![0u8; TEST_PAGE_K_B];
        let mut ref_v = vec![0u8; TEST_PAGE_K_B];
        let mut ref_ks = vec![0u8; TEST_PAGE_S_B];
        let mut ref_vs = vec![0u8; TEST_PAGE_S_B];
        copy_token_from_reference(
            1,
            16_389,
            &mut ref_k,
            &mut ref_v,
            &mut ref_ks,
            &mut ref_vs,
            0,
        );
        copy_token_from_reference(
            1,
            262_177,
            &mut ref_k,
            &mut ref_v,
            &mut ref_ks,
            &mut ref_vs,
            1,
        );
        copy_token_from_reference(
            1,
            1_048_575,
            &mut ref_k,
            &mut ref_v,
            &mut ref_ks,
            &mut ref_vs,
            2,
        );

        assert_eq!(stage_k, ref_k);
        assert_eq!(stage_v, ref_v);
        assert_eq!(stage_ks, ref_ks);
        assert_eq!(stage_vs, ref_vs);
    }

    #[test]
    fn qsa_cold_pool_lru_hit_eviction_rollback_corruption_and_drop_cleanup() {
        // Minimum valid geometry: write_ring=16, window=32 => lru_cap=16.
        let mut pool = QsaColdBlockPool::new(&QsaColdPoolConfig {
            spill_root: std::env::temp_dir(),
            num_kv_layers: 1,
            max_pages: 512,
            vram_cap_pages: 16,
            page_k_b: TEST_PAGE_K_B,
            page_s_b: TEST_PAGE_S_B,
            write_ring_pages: 16,
            window_pages: 32,
        })
        .expect("create minimal QsaColdBlockPool");
        let pool_dir = pool.pool_dir.clone();
        assert!(pool_dir.exists());
        assert_eq!(pool.write_ring_pages(), 16);
        assert_eq!(pool.lru_cap(), 16);

        let write_pt = pool.build_write_page_table();
        let read_pt = pool.build_read_page_table();
        let mut host = SimHostBuffers::new(1, pool.window_pages());

        // Write 18 pages that all map to ring slot 0 (`p % 16 == 0`):
        // pages 0, 16, ..., 256 (17 pages) spill to NVMe; page 272 stays live in ring slot 0.
        let colliding_pages = [
            0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272,
        ];
        host.write_logical_pages(&mut pool, &write_pt, &colliding_pages);
        assert_eq!(pool.stats().nvme_blocks_written, 17);
        assert_eq!(pool.resident_slot_of(0, 272), Some(0));

        // 1. Load 16 spilled pages (0..=240 step 16) filling the 16-slot LRU -> 16 misses, 16 NVMe reads.
        let lru_fill = &colliding_pages[..16];
        pool.ensure_layer_pages_resident(
            0,
            lru_fill,
            &mut host.k[0],
            &mut host.v[0],
            &mut host.ks[0],
            &mut host.vs[0],
        )
        .expect("fill 16-slot LRU");
        assert_eq!(pool.stats().nvme_blocks_read, 16);
        assert_eq!(pool.stats().cache_misses, 16);
        assert_eq!(pool.stats().cache_hits, 0);

        // 2. Re-access page 16 -> pure LRU hit, zero extra NVMe reads!
        pool.ensure_layer_pages_resident(
            0,
            &[16],
            &mut host.k[0],
            &mut host.v[0],
            &mut host.ks[0],
            &mut host.vs[0],
        )
        .expect("hit page 16");
        assert_eq!(pool.stats().nvme_blocks_read, 16);
        assert_eq!(pool.stats().cache_hits, 1);

        // 3. Load page 256 -> evicts LRU page 0 (oldest untouched slot).
        pool.ensure_layer_pages_resident(
            0,
            &[256],
            &mut host.k[0],
            &mut host.v[0],
            &mut host.ks[0],
            &mut host.vs[0],
        )
        .expect("load page 256 evicting 0");
        assert_eq!(pool.stats().nvme_blocks_read, 17);
        assert_eq!(pool.stats().cache_evictions, 1);
        assert_eq!(pool.resident_slot_of(0, 0), None);
        assert!(pool.resident_slot_of(0, 16).is_some());
        assert!(pool.resident_slot_of(0, 256).is_some());

        // 4. Reload evicted page 0 -> matches deterministic reference bit-exact.
        pool.ensure_layer_pages_resident(
            0,
            &[0],
            &mut host.k[0],
            &mut host.v[0],
            &mut host.ks[0],
            &mut host.vs[0],
        )
        .expect("reload page 0");
        let mut remapped = [0_i32; 1];
        pool.remap_positions_for_decode(0, &[13], 0, &mut remapped)
            .expect("remap page 0 token 13");
        host.assert_remapped_token_matches_reference(&read_pt, 0, 13, remapped[0]);

        // 5. Rollback to `valid_end = 17 * KV_PAGE_TOKENS` invalidates page 256 (unlinks `.qkv`) & ring page 272.
        let p256_path = pool.block_path(0, 256);
        assert!(p256_path.exists());
        pool.invalidate_from_pos(17 * KV_PAGE_TOKENS);
        assert!(!p256_path.exists());
        assert_eq!(pool.resident_slot_of(0, 256), None);
        assert_eq!(pool.resident_slot_of(0, 272), None);

        // 6. Unaligned resume into spilled boundary page 16 reloads prefix tokens into ring slot 0.
        assert!(pool.needs_sync_before_write(16 * KV_PAGE_TOKENS + 5, 1));
        host.prepare_write_range(&mut pool, 16 * KV_PAGE_TOKENS + 5, 1);
        assert_eq!(pool.resident_slot_of(0, 16), Some(0));
        let (ref_k16, ref_v16, ref_ks16, ref_vs16) = deterministic_page_bytes(0, 16);
        assert_eq!(&host.k[0][..TEST_PAGE_K_B], ref_k16.as_slice());
        assert_eq!(&host.v[0][..TEST_PAGE_K_B], ref_v16.as_slice());
        assert_eq!(&host.ks[0][..TEST_PAGE_S_B], ref_ks16.as_slice());
        assert_eq!(&host.vs[0][..TEST_PAGE_S_B], ref_vs16.as_slice());

        // 7. Corrupt 1 byte of spilled page 0 on disk -> evict LRU and confirm `read_logical_pages` rejects checksum mismatch.
        let p0_path = pool.block_path(0, 0);
        let mut raw = fs::read(&p0_path).expect("read p0 raw");
        raw[QKV_HEADER_BYTES] ^= 0x01;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&p0_path)
            .expect("open p0 for corruption test");
        f.write_all(&raw).expect("write corrupted p0");
        drop(f);
        pool.lru_caches[0].reset();
        let mut dk = vec![0u8; TEST_PAGE_K_B];
        let mut dv = vec![0u8; TEST_PAGE_K_B];
        let mut dks = vec![0u8; TEST_PAGE_S_B];
        let mut dvs = vec![0u8; TEST_PAGE_S_B];
        let err = pool.read_logical_pages(
            0,
            0,
            1,
            &host.k[0],
            &host.v[0],
            &host.ks[0],
            &host.vs[0],
            &mut dk,
            &mut dv,
            &mut dks,
            &mut dvs,
        );
        assert!(err.is_err());

        // 8. Dropping the pool auto-cleans the temporary NVMe directory.
        drop(pool);
        assert!(!pool_dir.exists());
    }
}
