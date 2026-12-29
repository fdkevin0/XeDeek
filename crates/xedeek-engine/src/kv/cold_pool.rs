//! Bounded Pinned Host-USM write-ring + LRU cache (or `0 B` Host-USM `zero_host_kv` direct spill)
//! backed by [`ColdBlockStore`].

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use xedeek_cpu_moe::ApstKeepaliveConfig;

use crate::kv::cold_store::{unpack_quad_payload, ColdBlockKey, ColdBlockStore, ColdPageGeometry};
use crate::kv::{validate_zero_host_spill_dir, KV_PAGE_TOKENS};
use crate::EngineError;
use EngineError::{InvalidKvPlan as KvErr, SparseSlotCache as CacheErr};

/// Default `max_ctx` threshold (`128K` tokens) above which tiered cold KV spills to NVMe.
pub const DEFAULT_COLD_NVME_THRESHOLD_TOKENS: usize = 131_072;
/// Default number of live write-tail ring pages (`16` pages = `1,024` tokens >= `PREFILL_CHUNK_M`).
pub const DEFAULT_COLD_WRITE_RING_PAGES: usize = 16;
/// Default bounded Pinned Host-USM window size in 64-token pages (`512` pages = `32,768` tokens).
pub const DEFAULT_COLD_WINDOW_PAGES: usize = 512;

/// Geometry and pool parameters for [`ColdBlockPool`].
#[derive(Debug, Clone)]
pub(crate) struct ColdPoolConfig {
    pub(crate) spill_root: PathBuf,
    pub(crate) num_kv_layers: usize,
    pub(crate) max_pages: usize,
    pub(crate) page_k_b: usize,
    pub(crate) page_s_b: usize,
    pub(crate) vram_cap_pages: usize,
    pub(crate) write_ring_pages: usize,
    pub(crate) window_pages: usize,
}

#[derive(Default)]
struct ColdPoolStats {
    spills: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_evictions: u64,
    async_prefetches_submitted: u64,
    async_prefetches_reaped: u64,
    async_prefetches_cancelled: u64,
}

struct ColdSlotLru {
    slot_begin: usize,
    page_to_slot: HashMap<usize, usize>,
    slots: Vec<(Option<usize>, u64, u64)>,
    clock: u64,
    batch_epoch: u64,
}

impl ColdSlotLru {
    fn new(slot_begin: usize, cap: usize) -> Self {
        Self {
            slot_begin,
            page_to_slot: HashMap::with_capacity(cap),
            slots: vec![(None, 0, 0); cap],
            clock: 0,
            batch_epoch: 1,
        }
    }

    fn reset(&mut self) {
        self.page_to_slot.clear();
        self.slots.fill((None, 0, 0));
        (self.clock, self.batch_epoch) = (0, 1);
    }

    fn begin_batch(&mut self) {
        self.batch_epoch = self.batch_epoch.wrapping_add(1);
        if self.batch_epoch == 0 {
            self.slots.iter_mut().for_each(|s| s.2 = 0);
            self.batch_epoch = 1;
        }
    }

    #[inline]
    fn get(&self, lpage: usize) -> Option<usize> {
        self.page_to_slot.get(&lpage).copied()
    }

    fn get_and_pin(&mut self, lpage: usize) -> Option<usize> {
        let &phys = self.page_to_slot.get(&lpage)?;
        self.clock = self.clock.wrapping_add(1);
        let s = &mut self.slots[phys - self.slot_begin];
        (s.1, s.2) = (self.clock, self.batch_epoch);
        Some(phys)
    }

    fn invalidate(&mut self, lpage: usize) {
        if let Some(phys) = self.page_to_slot.remove(&lpage) {
            self.slots[phys - self.slot_begin] = (None, 0, 0);
        }
    }

    fn invalidate_above(&mut self, max_valid: usize) {
        for s in &mut self.slots {
            if let Some(p) = s.0.filter(|&p| p > max_valid) {
                self.page_to_slot.remove(&p);
                *s = (None, 0, 0);
            }
        }
    }

    fn allocate_and_pin(&mut self, lpage: usize) -> Result<(usize, bool), EngineError> {
        if let Some(slot) = self.get_and_pin(lpage) {
            return Ok((slot, false));
        }
        let ep = self.batch_epoch;
        let idx = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.2 != ep)
            .min_by_key(|(_, s)| (s.0.is_some(), s.1))
            .map(|(i, _)| i)
            .ok_or(CacheErr("cold block pool LRU slots exhausted"))?;
        let ev = self.slots[idx]
            .0
            .is_some_and(|o| self.page_to_slot.remove(&o).is_some());
        let phys = self.slot_begin + idx;
        self.clock = self.clock.wrapping_add(1);
        self.slots[idx] = (Some(lpage), self.clock, ep);
        self.page_to_slot.insert(lpage, phys);
        Ok((phys, ev))
    }
}

/// Bounded Pinned Host-USM write-ring + LRU cache (or `0 B` Host-USM `zero_host_kv` direct spill)
/// backed by [`ColdBlockStore`].
pub(crate) struct ColdBlockPool {
    store: ColdBlockStore,
    pending_async: Option<(usize, Vec<ColdBlockKey>)>,
    zero_host_kv: bool,
    num_kv_layers: usize,
    max_pages: usize,
    strides: [usize; 4],
    vram_cap_pages: usize,
    write_ring_pages: usize,
    window_pages: usize,
    ring_slots: Vec<Option<usize>>,
    spilled_per_layer: Vec<Vec<bool>>,
    lru_caches: Vec<ColdSlotLru>,
    stats: ColdPoolStats,
}

impl ColdBlockPool {
    /// Creates an isolated auto-cleaned NVMe spill pool under `cfg.spill_root`.
    pub(crate) fn new(cfg: &ColdPoolConfig, zero_host_kv: bool) -> Result<Self, EngineError> {
        let (nl, mp, kb, sb) = (cfg.num_kv_layers, cfg.max_pages, cfg.page_k_b, cfg.page_s_b);
        if nl == 0 || mp == 0 || kb == 0 || sb == 0 {
            return Err(KvErr("ColdBlockPool requires positive dimensions"));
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
            let ring = cfg.write_ring_pages.max(DEFAULT_COLD_WRITE_RING_PAGES);
            let min_win = ring.saturating_add(16);
            (ring, cfg.window_pages.max(min_win).min(mp.max(min_win)))
        };
        let strides = [kb, kb, sb, sb];
        let store = ColdBlockStore::new_temp(
            &cfg.spill_root,
            ColdPageGeometry::RawQuad {
                plane_bytes: strides,
            },
            mp,
        )?;
        let lru_caches = if zero_host_kv {
            Vec::new()
        } else {
            (0..nl)
                .map(|_| ColdSlotLru::new(ring, win - ring))
                .collect()
        };
        Ok(Self {
            store,
            pending_async: None,
            zero_host_kv,
            num_kv_layers: nl,
            max_pages: mp,
            strides,
            vram_cap_pages: cfg.vram_cap_pages,
            write_ring_pages: ring,
            window_pages: win,
            ring_slots: vec![None; ring],
            spilled_per_layer: vec![vec![false; mp]; nl],
            lru_caches,
            stats: ColdPoolStats::default(),
        })
    }

    #[inline]
    const fn key(layer: usize, lpage: usize) -> ColdBlockKey {
        ColdBlockKey::new(layer as u16, 0, lpage as u32)
    }

    #[inline]
    fn slot_planes<'a>(&self, src: [&'a [u8]; 4], slot: usize) -> [&'a [u8]; 4] {
        std::array::from_fn(|p| &src[p][slot * self.strides[p]..(slot + 1) * self.strides[p]])
    }

    /// Enables or disables the optional NVMe APST keepalive probe wired to this pool's store.
    pub(crate) fn enable_apst_keepalive(
        &mut self,
        cfg: ApstKeepaliveConfig,
    ) -> Result<bool, EngineError> {
        Ok(self.store.enable_apst_keepalive(cfg)?)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn store(&self) -> &ColdBlockStore {
        &self.store
    }

    #[inline]
    pub(crate) const fn window_pages(&self) -> usize {
        self.window_pages
    }
    #[inline]
    pub(crate) const fn write_ring_pages(&self) -> usize {
        self.write_ring_pages
    }
    #[inline]
    pub(crate) const fn lru_cap(&self) -> usize {
        self.window_pages.saturating_sub(self.write_ring_pages)
    }
    #[inline]
    pub(crate) const fn vram_cap_pages(&self) -> usize {
        self.vram_cap_pages
    }

    fn require_host_mode(&self) -> Result<(), EngineError> {
        if self.zero_host_kv {
            Err(KvErr(
                "Host-USM cold cache is disabled in zero_host_kv mode",
            ))
        } else {
            Ok(())
        }
    }

    /// Submits async `DirectBlockIo` reads for spilled, non-resident pages in `logical_pages`.
    pub(crate) fn submit_prefetch_layer_pages(
        &mut self,
        layer: usize,
        logical_pages: &[usize],
    ) -> Result<usize, EngineError> {
        self.require_host_mode()?;
        if layer >= self.num_kv_layers {
            return Err(KvErr("async prefetch layer index out of bounds"));
        }
        self.cancel_pending_prefetch();
        let cap = self.lru_cap();
        let mut to_fetch = Vec::with_capacity(logical_pages.len().min(cap));
        for &lp in logical_pages {
            if to_fetch.len() >= cap {
                break;
            }
            if lp < self.max_pages
                && self.resident_slot_of(layer, lp).is_none()
                && self.spilled_per_layer[layer][lp]
                && !to_fetch.contains(&lp)
            {
                to_fetch.push(lp);
            }
        }
        if to_fetch.is_empty() {
            return Ok(0);
        }
        to_fetch.sort_unstable();
        let mut keys: Vec<_> = to_fetch
            .into_iter()
            .map(|lp| Self::key(layer, lp))
            .collect();
        let submitted = self.store.submit_read_keys_async(&keys)?;
        if submitted > 0 {
            keys.truncate(submitted);
            self.pending_async = Some((layer, keys));
            self.stats.async_prefetches_submitted += submitted as u64;
        }
        Ok(submitted)
    }

    /// Reaps any in-flight async prefetch for `layer` and unpacks completed pages into Host-USM LRU slots.
    pub(crate) fn reap_prefetch_layer_pages(
        &mut self,
        layer: usize,
        host: &mut [&mut [u8]; 4],
    ) -> Result<Vec<usize>, EngineError> {
        self.require_host_mode()?;
        let Some((p_layer, keys)) = self.pending_async.take() else {
            return Ok(Vec::new());
        };
        if p_layer != layer {
            self.pending_async = Some((p_layer, keys));
            self.cancel_pending_prefetch();
            return Ok(Vec::new());
        }
        let payloads = self.store.reap_read_keys_async(&keys)?;
        self.stats.async_prefetches_reaped += payloads.len() as u64;
        self.lru_caches[layer].begin_batch();
        let mut loaded = Vec::with_capacity(payloads.len());
        for (&key, payload) in keys.iter().zip(&payloads) {
            let lp = key.page_id as usize;
            if self.ring_slots[lp % self.write_ring_pages] != Some(lp) {
                let (phys, ev) = self.lru_caches[layer].allocate_and_pin(lp)?;
                self.stats.cache_evictions += u64::from(ev);
                self.store.unpack_quad_into_slot(payload, phys, host)?;
            }
            loaded.push(lp);
        }
        Ok(loaded)
    }

    /// Cleanly drains and discards any in-flight asynchronous `DirectBlockIo` reads.
    pub(crate) fn cancel_pending_prefetch(&mut self) {
        let had = self.pending_async.take().is_some();
        let drained = self.store.cancel_pending_async_reads();
        if had || drained > 0 {
            self.stats.async_prefetches_cancelled += 1;
        }
    }

    /// Builds the static write page-table (`lpage -> lpage % write_ring_pages`, empty in `zero_host_kv`).
    #[must_use]
    pub(crate) fn build_write_page_table(&self) -> Vec<i32> {
        if self.write_ring_pages == 0 {
            Vec::new()
        } else {
            (0..self.max_pages)
                .map(|p| (p % self.write_ring_pages) as i32)
                .collect()
        }
    }

    /// Builds the static read page-table (`table[vram_cap_pages + slot] == slot`, empty in `zero_host_kv`).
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
        self.require_host_mode()?;
        if m == 0 {
            return Ok(0);
        }
        let (p0, p1) = (
            pos_start / KV_PAGE_TOKENS,
            (pos_start + m - 1) / KV_PAGE_TOKENS,
        );
        if p1 >= self.max_pages {
            return Err(KvErr("cold pool write page exceeds max_pages"));
        }
        let mut colliding = Vec::new();
        for lp in p0..=p1 {
            let slot = lp % self.write_ring_pages;
            if let Some(old) = self.ring_slots[slot].filter(|&old| old != lp) {
                colliding.push((slot, old));
            }
            self.lru_caches.iter_mut().for_each(|c| c.invalidate(lp));
        }
        if !colliding.is_empty() {
            let mut batch = Vec::with_capacity(colliding.len() * self.num_kv_layers);
            for qi in 0..self.num_kv_layers {
                let src = [&*host[0][qi], &*host[1][qi], &*host[2][qi], &*host[3][qi]];
                for &(slot, old) in &colliding {
                    batch.push((Self::key(qi, old), self.slot_planes(src, slot)));
                }
            }
            self.write_quad_batch(&batch)?;
            for qi in 0..self.num_kv_layers {
                for &(_, old) in &colliding {
                    self.spilled_per_layer[qi][old] = true;
                }
            }
        }
        let bslot = p0 % self.write_ring_pages;
        if !pos_start.is_multiple_of(KV_PAGE_TOKENS)
            && self.ring_slots[bslot] != Some(p0)
            && self.spilled_per_layer[0][p0]
        {
            let reqs: Vec<_> = (0..self.num_kv_layers)
                .map(|qi| (qi, Self::key(qi, p0)))
                .collect();
            let ([hk, hv, hks, hvs], strides) = (host, self.strides);
            self.cancel_pending_prefetch();
            self.store.fetch_keys_with(&reqs, |qi, payload| {
                unpack_quad_payload(
                    payload,
                    strides,
                    bslot,
                    &mut [&mut *hk[qi], &mut *hv[qi], &mut *hks[qi], &mut *hvs[qi]],
                );
                Ok::<(), EngineError>(())
            })?;
        }
        for lp in p0..=p1 {
            self.ring_slots[lp % self.write_ring_pages] = Some(lp);
        }
        Ok(colliding.len())
    }

    /// Spills contiguous logical pages `[start_page .. start_page + num_pages)` for `layer` to NVMe.
    pub(crate) fn spill_layer_contiguous_pages(
        &mut self,
        layer: usize,
        start_page: usize,
        num_pages: usize,
        planes: [&[u8]; 4],
    ) -> Result<(), EngineError> {
        let pages: Vec<_> = (start_page..start_page + num_pages).collect();
        self.spill_layer_pages(layer, &pages, planes).map(|_| ())
    }

    /// Spills arbitrary `logical_pages` directly from staging slices to `4096 B`-aligned NVMe storage.
    pub(crate) fn spill_layer_pages(
        &mut self,
        layer: usize,
        logical_pages: &[usize],
        planes: [&[u8]; 4],
    ) -> Result<usize, EngineError> {
        if logical_pages.is_empty() {
            return Ok(0);
        }
        if layer >= self.num_kv_layers
            || self
                .strides
                .into_iter()
                .enumerate()
                .any(|(p, b)| planes[p].len() < logical_pages.len() * b)
        {
            return Err(KvErr("spill_layer_pages bounds or slice length mismatch"));
        }
        let mut batch = Vec::with_capacity(logical_pages.len());
        for (i, &lp) in logical_pages.iter().enumerate() {
            if lp >= self.max_pages {
                return Err(KvErr("spill_layer_pages logical page out of bounds"));
            }
            batch.push((Self::key(layer, lp), self.slot_planes(planes, i)));
        }
        self.write_quad_batch(&batch)?;
        for &lp in logical_pages {
            self.spilled_per_layer[layer][lp] = true;
            if let Some(c) = self.lru_caches.get_mut(layer) {
                c.invalidate(lp);
            }
            if !self.ring_slots.is_empty()
                && self.ring_slots[lp % self.write_ring_pages] == Some(lp)
            {
                self.ring_slots[lp % self.write_ring_pages] = None;
            }
        }
        Ok(logical_pages.len())
    }

    /// Ensures every logical page in `logical_pages` is resident in `host` (`[k, v, ks, vs]`) for `layer`.
    pub(crate) fn ensure_layer_pages_resident(
        &mut self,
        layer: usize,
        logical_pages: &[usize],
        host: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        self.require_host_mode()?;
        if layer >= self.num_kv_layers {
            return Err(KvErr("cold pool layer index out of bounds"));
        }
        self.lru_caches[layer].begin_batch();
        let (mut seen, mut reqs) = (HashSet::with_capacity(logical_pages.len()), Vec::new());
        for &lp in logical_pages {
            if !seen.insert(lp) {
                continue;
            }
            if lp >= self.max_pages {
                return Err(KvErr("cold read page exceeds max_pages"));
            }
            if self.ring_slots[lp % self.write_ring_pages] == Some(lp)
                || self.lru_caches[layer].get_and_pin(lp).is_some()
            {
                self.stats.cache_hits += 1;
                continue;
            }
            if !self.spilled_per_layer[layer][lp] {
                return Err(CacheErr("cold KV page neither in ring nor spilled"));
            }
            let (phys, ev) = self.lru_caches[layer].allocate_and_pin(lp)?;
            self.stats.cache_evictions += u64::from(ev);
            self.stats.cache_misses += 1;
            reqs.push((phys, Self::key(layer, lp)));
        }
        self.fetch_keys_into_slots(&reqs, host)
    }

    /// Returns the resident physical Host-USM slot `0..window_pages` for `(layer, lpage)`.
    #[inline]
    pub(crate) fn resident_slot_of(&self, layer: usize, lpage: usize) -> Option<usize> {
        if self.zero_host_kv {
            return None;
        }
        let ring = lpage % self.write_ring_pages;
        if self.ring_slots[ring] == Some(lpage) {
            return Some(ring);
        }
        self.lru_caches.get(layer).and_then(|c| c.get(lpage))
    }

    /// Remaps `positions` for `gqa_usm_sparse_decode_256` with `d_read_page_table`.
    pub(crate) fn remap_positions_for_decode(
        &self,
        layer: usize,
        positions: &[i32],
        effective_vram_cap: usize,
        out: &mut [i32],
    ) -> Result<(), EngineError> {
        if out.len() < positions.len() {
            return Err(CacheErr("remap_positions_for_decode output too small"));
        }
        for (dst, &pos_i32) in out.iter_mut().zip(positions) {
            if pos_i32 < 0 || (pos_i32 as usize) < effective_vram_cap {
                *dst = pos_i32;
                continue;
            }
            let pos = pos_i32 as usize;
            let phys = self
                .resident_slot_of(layer, pos / KV_PAGE_TOKENS)
                .ok_or(CacheErr("cold KV page missing from resident window"))?;
            *dst = ((self.vram_cap_pages + phys) * KV_PAGE_TOKENS + pos % KV_PAGE_TOKENS) as i32;
        }
        Ok(())
    }

    /// Reads logical pages `[start_page .. start_page + num_pages)` for `layer` into `dst`.
    pub(crate) fn read_logical_planes(
        &mut self,
        layer: usize,
        start_page: usize,
        num_pages: usize,
        host: [&[u8]; 4],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        if layer >= self.num_kv_layers || start_page + num_pages > self.max_pages {
            return Err(KvErr("read_logical_planes out of bounds"));
        }
        let mut reqs = Vec::new();
        for i in 0..num_pages {
            let lp = start_page + i;
            if let Some(slot) = self.resident_slot_of(layer, lp) {
                for (p, b) in self.strides.into_iter().enumerate() {
                    dst[p][i * b..(i + 1) * b].copy_from_slice(&host[p][slot * b..(slot + 1) * b]);
                }
            } else if self.spilled_per_layer[layer][lp] {
                reqs.push((i, Self::key(layer, lp)));
            } else {
                for (p, b) in self.strides.into_iter().enumerate() {
                    dst[p][i * b..(i + 1) * b].fill(0);
                }
            }
        }
        self.fetch_keys_into_slots(&reqs, dst)
    }

    /// Invalidates pages strictly past `valid_end` on speculative verify rollback.
    pub(crate) fn invalidate_from_pos(&mut self, valid_end: usize) {
        self.cancel_pending_prefetch();
        if valid_end == 0 {
            return self.reset();
        }
        let max_valid = (valid_end - 1) / KV_PAGE_TOKENS;
        for slot in &mut self.ring_slots {
            if slot.is_some_and(|p| p > max_valid) {
                *slot = None;
            }
        }
        self.lru_caches
            .iter_mut()
            .for_each(|c| c.invalidate_above(max_valid));
        self.unlink_spilled_from(max_valid + 1);
    }

    /// Clears all in-memory page mappings and removes spilled NVMe block files for a fresh sequence.
    pub(crate) fn reset(&mut self) {
        self.cancel_pending_prefetch();
        self.ring_slots.fill(None);
        self.lru_caches.iter_mut().for_each(ColdSlotLru::reset);
        self.unlink_spilled_from(0);
    }

    fn unlink_spilled_from(&mut self, first_page: usize) {
        for (layer, flags) in self.spilled_per_layer.iter_mut().enumerate() {
            for (p, spilled) in flags.iter_mut().enumerate().skip(first_page) {
                if *spilled {
                    *spilled = false;
                    self.store.remove_block(Self::key(layer, p));
                }
            }
        }
    }

    fn write_quad_batch(
        &mut self,
        batch: &[(ColdBlockKey, [&[u8]; 4])],
    ) -> Result<(), EngineError> {
        self.cancel_pending_prefetch();
        self.store.write_quad_pages(batch)?;
        self.stats.spills += 1;
        Ok(())
    }

    fn fetch_keys_into_slots(
        &mut self,
        reqs: &[(usize, ColdBlockKey)],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), EngineError> {
        if reqs.is_empty() {
            return Ok(());
        }
        let strides = self.strides;
        self.cancel_pending_prefetch();
        self.store.fetch_keys_with(reqs, |slot, payload| {
            unpack_quad_payload(payload, strides, slot, dst);
            Ok(())
        })
    }
}

impl Drop for ColdBlockPool {
    fn drop(&mut self) {
        self.cancel_pending_prefetch();
        let st = self.store.stats();
        if st.pages_written > 0 || st.pages_read > 0 {
            tracing::debug!(
                dir = %self.store.root_dir().display(),
                spilled_blocks = st.pages_written,
                read_blocks = st.pages_read,
                lru_hits = self.stats.cache_hits,
                lru_misses = self.stats.cache_misses,
                lru_evictions = self.stats.cache_evictions,
                async_submitted = self.stats.async_prefetches_submitted,
                async_reaped = self.stats.async_prefetches_reaped,
                async_cancelled = self.stats.async_prefetches_cancelled,
                "NVMe cold KV pool teardown"
            );
        }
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
    ) -> ColdBlockPool {
        ColdBlockPool::new(
            &ColdPoolConfig {
                spill_root: std::env::temp_dir(),
                num_kv_layers: layers,
                max_pages,
                vram_cap_pages,
                page_k_b: STRIDES[0],
                page_s_b: STRIDES[2],
                write_ring_pages: 16,
                window_pages: 32,
            },
            false,
        )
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

        pub(crate) fn prep_write(&mut self, pool: &mut ColdBlockPool, start: usize, cnt: usize) {
            let mut pl = self
                .0
                .each_mut()
                .map(|p| p.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
            pool.prepare_write_range(start, cnt, &mut pl).unwrap();
        }

        pub(crate) fn ensure(&mut self, pool: &mut ColdBlockPool, qi: usize, pages: &[usize]) {
            let mut pl = self.planes_mut(qi);
            pool.ensure_layer_pages_resident(qi, pages, &mut pl)
                .unwrap();
        }

        pub(crate) fn write_pages(
            &mut self,
            pool: &mut ColdBlockPool,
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
    use std::fs;
    use std::io::Write as _;
    use std::path::Path;

    use crate::kv::cold_store::COLD_BLOCK_HEADER_BYTES;
    use xedeek_cpu_moe::DIRECT_BLOCK_ALIGN;

    fn concat_pages(qi: usize, pages: &[usize]) -> [Vec<u8>; 4] {
        let pats: Vec<[Vec<u8>; 4]> = pages.iter().map(|&lp| page_bytes(qi, lp)).collect();
        std::array::from_fn(|p| pats.iter().flat_map(|pat| &pat[p]).copied().collect())
    }

    fn assert_aligned_disk_blocks(pool: &ColdBlockPool, qi: usize, pages: &[usize]) {
        for &lp in pages {
            let meta = fs::metadata(pool.store.block_path(ColdBlockPool::key(qi, lp))).unwrap();
            assert_eq!(meta.len() as usize, pool.store.disk_block_bytes());
            assert_eq!(meta.len() as usize % DIRECT_BLOCK_ALIGN, 0);
            assert!(pool.spilled_per_layer[qi][lp]);
        }
    }

    fn read_cold_pages_direct(
        pool: &mut ColdBlockPool,
        layer: usize,
        pages: &[usize],
        dst: &mut [&mut [u8]; 4],
    ) -> Result<usize, EngineError> {
        let reqs: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(i, &lp)| (i, ColdBlockPool::key(layer, lp)))
            .collect();
        pool.fetch_keys_into_slots(&reqs, dst)?;
        Ok(pages.len())
    }

    #[test]
    fn cold_pool_remigration_and_1m_spill_remap_parity() {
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
        host.write_pages(&mut pool, &wpt, &[0, 256, 4_096, 8_192, 16_382, 16_383]);
        assert_eq!(pool.store.stats().pages_written, 6);
        assert_eq!(
            (
                pool.resident_slot_of(0, 8_192),
                pool.resident_slot_of(0, 16_383),
                pool.resident_slot_of(0, 256)
            ),
            (Some(0), Some(15), None)
        );
        let sel = [42_i32, 16_389, 262_177, 524_300, 1_048_575];
        host.ensure(&mut pool, 1, &[256, 4_096, 8_192, 16_383]);
        assert_eq!(
            (pool.store.stats().pages_read, pool.stats.cache_misses),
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
    fn cold_pool_lru_hit_eviction_rollback_corruption_and_drop_cleanup() {
        let mut pool = make_pool(1, 512, 16);
        let dir = pool.store.root_dir().to_path_buf();
        assert!(dir.exists());
        let (wpt, rpt) = (pool.build_write_page_table(), pool.build_read_page_table());
        let mut host = SimHost::new(1, pool.window_pages());
        let colliding: [usize; 18] = std::array::from_fn(|i| i * 16);
        host.write_pages(&mut pool, &wpt, &colliding);
        assert_eq!(
            (
                pool.store.stats().pages_written,
                pool.resident_slot_of(0, 272)
            ),
            (17, Some(0))
        );
        host.ensure(&mut pool, 0, &colliding[..16]);
        assert_eq!(
            (
                pool.store.stats().pages_read,
                pool.stats.cache_misses,
                pool.stats.cache_hits
            ),
            (16, 16, 0)
        );
        host.ensure(&mut pool, 0, &[16]);
        assert_eq!(
            (pool.store.stats().pages_read, pool.stats.cache_hits),
            (16, 1)
        );
        host.ensure(&mut pool, 0, &[256]);
        assert_eq!(
            (pool.store.stats().pages_read, pool.stats.cache_evictions),
            (17, 1)
        );
        assert!(pool.resident_slot_of(0, 0).is_none());

        host.ensure(&mut pool, 0, &[0]);
        let mut rem = [0_i32; 1];
        pool.remap_positions_for_decode(0, &[13], 0, &mut rem)
            .unwrap();
        host.assert_tok(&rpt, 0, 13, rem[0]);

        let p256 = pool.store.block_path(ColdBlockPool::key(0, 256));
        assert!(p256.exists());
        pool.invalidate_from_pos(17 * KV_PAGE_TOKENS);
        assert!(!p256.exists());
        assert!(pool.needs_sync_before_write(16 * KV_PAGE_TOKENS + 5, 1));
        host.prep_write(&mut pool, 16 * KV_PAGE_TOKENS + 5, 1);
        assert_eq!(pool.resident_slot_of(0, 16), Some(0));

        let p0 = pool.store.block_path(ColdBlockPool::key(0, 0));
        let mut raw = fs::read(&p0).unwrap();
        raw[COLD_BLOCK_HEADER_BYTES] ^= 0x01;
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

    #[test]
    fn cold_pool_zero_host_direct_nvme_spill_and_validation() {
        let tmp = tempfile::tempdir().unwrap();
        let file_path = tmp.path().join("not_a_dir");
        fs::write(&file_path, b"x").unwrap();
        assert!(validate_zero_host_spill_dir(None).is_err());
        assert!(validate_zero_host_spill_dir(Some(Path::new(""))).is_err());
        assert!(validate_zero_host_spill_dir(Some(&file_path)).is_err());
        assert!(validate_zero_host_spill_dir(Some(tmp.path())).is_ok());

        let base_cfg = |spill_root: PathBuf, vram_cap_pages: usize| ColdPoolConfig {
            spill_root,
            num_kv_layers: 2,
            max_pages: 8_192,
            vram_cap_pages,
            page_k_b: STRIDES[0],
            page_s_b: STRIDES[2],
            write_ring_pages: 16,
            window_pages: 32,
        };
        assert!(ColdBlockPool::new(&base_cfg(PathBuf::new(), 16), true).is_err());
        assert!(ColdBlockPool::new(&base_cfg(file_path, 16), true).is_err());
        assert!(ColdBlockPool::new(&base_cfg(tmp.path().to_path_buf(), 0), true).is_err());

        let mut pool = ColdBlockPool::new(&base_cfg(tmp.path().to_path_buf(), 64), true).unwrap();
        let dir = pool.store.root_dir().to_path_buf();
        assert_eq!(
            (pool.window_pages(), pool.write_ring_pages(), pool.lru_cap()),
            (0, 0, 0)
        );
        assert_eq!(pool.store.disk_block_bytes() % DIRECT_BLOCK_ALIGN, 0);
        assert!(
            pool.build_write_page_table().is_empty() && pool.build_read_page_table().is_empty()
        );

        let l0_pages = [3, 19, 4_096];
        let l0_src = concat_pages(0, &l0_pages);
        assert_eq!(
            pool.spill_layer_pages(
                0,
                &l0_pages,
                [&l0_src[0], &l0_src[1], &l0_src[2], &l0_src[3]]
            )
            .unwrap(),
            3
        );
        assert_aligned_disk_blocks(&pool, 0, &l0_pages);

        let read_order = [4_096, 3, 19];
        let mut dst: [Vec<u8>; 4] = std::array::from_fn(|p| vec![0u8; 3 * STRIDES[p]]);
        let [dk, dv, dks, dvs] = &mut dst;
        assert_eq!(
            read_cold_pages_direct(&mut pool, 0, &read_order, &mut [dk, dv, dks, dvs]).unwrap(),
            3
        );
        assert_eq!(dst, concat_pages(0, &read_order));

        let mut empty_host: [&mut [u8]; 4] = [&mut [], &mut [], &mut [], &mut []];
        assert!(pool
            .ensure_layer_pages_resident(0, &[3], &mut empty_host)
            .is_err());
        assert!(pool.submit_prefetch_layer_pages(0, &[3]).is_err());
        pool.invalidate_from_pos(20 * KV_PAGE_TOKENS);
        assert!(!pool.spilled_per_layer[0][4_096] && pool.spilled_per_layer[0][19]);
        drop(pool);
        assert!(!dir.exists());
    }
}
