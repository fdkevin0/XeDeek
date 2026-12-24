//! Pinned-Clock sparse VRAM KV slot cache and host paged KV gather routine.

use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::EngineError;
use EngineError::SparseSlotCache as CacheErr;

/// Lifetime hit/miss/eviction/invalidation counters for [`HostSparseKvSlotCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SparseSlotCacheStats {
    /// Total slot cache hits.
    pub hits: u64,
    /// Total slot cache misses (inserts).
    pub misses: u64,
    /// Total clock evictions of previously occupied slots.
    pub evictions: u64,
    /// Total positions invalidated by `invalidate_from`.
    pub invalidations: u64,
}

#[derive(Debug, Clone, Copy)]
struct ClockSlot {
    pos: i32,
    pinned_gen: u32,
    ref_bit: u8,
}

impl ClockSlot {
    const EMPTY: Self = Self {
        pos: -1,
        pinned_gen: 0,
        ref_bit: 0,
    };
}

/// Per-QSA-layer Pinned-Clock VRAM KV slot cache over `[slot_begin .. slot_begin + slot_cap)`.
#[derive(Debug, Clone, Default)]
pub struct HostSparseKvSlotCache {
    slot_begin: usize,
    slot_cap: usize,
    cursor: usize,
    batch_gen: u32,
    max_cached_pos: i32,
    stats: SparseSlotCacheStats,
    pos_to_slot: Vec<i32>,
    slots: Vec<ClockSlot>,
}

impl HostSparseKvSlotCache {
    /// Initializes or reconfigures storage for `max_positions` and `[slot_begin .. slot_begin + slot_cap)`.
    pub fn ensure_initialized(&mut self, max_positions: usize, slot_begin: usize, slot_cap: usize) {
        if max_positions == 0 || slot_cap == 0 {
            self.pos_to_slot.clear();
            self.slots.clear();
            (self.slot_begin, self.slot_cap) = (0, 0);
            self.reset_cursors();
            return;
        }
        if self.pos_to_slot.len() == max_positions
            && self.slot_begin == slot_begin
            && self.slots.len() == slot_cap
        {
            return;
        }
        (self.slot_begin, self.slot_cap) = (slot_begin, slot_cap);
        self.pos_to_slot = vec![-1; max_positions];
        self.slots = vec![ClockSlot::EMPTY; slot_cap];
        self.reset_cursors();
    }

    /// Returns `true` when the cache has a non-empty slot ring.
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.slot_cap > 0 && !self.slots.is_empty()
    }
    /// Base VRAM slot index managed by this cache.
    #[must_use]
    pub const fn slot_begin(&self) -> usize {
        self.slot_begin
    }
    /// Number of VRAM slots managed by this cache.
    #[must_use]
    pub const fn slot_cap(&self) -> usize {
        self.slot_cap
    }
    /// Highest cached logical position (`-1` when empty).
    #[must_use]
    pub const fn max_cached_pos(&self) -> i32 {
        self.max_cached_pos
    }
    /// Returns cumulative cache counters.
    #[must_use]
    pub const fn stats(&self) -> SparseSlotCacheStats {
        self.stats
    }
    /// Resets hit/miss/eviction/invalidation counters without clearing cached mappings.
    pub fn reset_stats(&mut self) {
        self.stats = SparseSlotCacheStats::default();
    }

    /// Clears all cached mappings while preserving allocated capacity.
    pub fn reset(&mut self) {
        if self.max_cached_pos >= 0 && !self.pos_to_slot.is_empty() {
            let n = self.pos_to_slot.len().min(self.max_cached_pos as usize + 1);
            self.pos_to_slot[..n].fill(-1);
            self.slots.fill(ClockSlot::EMPTY);
        }
        self.reset_cursors();
    }

    /// Pre-warms `[slot_begin .. min(n_tok, slot_begin + slot_cap))` as identity-mapped VRAM slots.
    pub fn seed_identity_prefix(&mut self, n_tok: usize) {
        self.reset();
        let end = n_tok.min(self.slot_begin + self.slot_cap);
        if self.slot_cap == 0 || end <= self.slot_begin {
            return;
        }
        if end > self.pos_to_slot.len() {
            self.pos_to_slot.resize(end, -1);
        }
        for pos in self.slot_begin..end {
            self.pos_to_slot[pos] = pos as i32;
            self.slots[pos - self.slot_begin] = ClockSlot {
                pos: pos as i32,
                pinned_gen: 0,
                ref_bit: 1,
            };
        }
        let filled = end - self.slot_begin;
        self.cursor = if filled < self.slot_cap { filled } else { 0 };
        self.max_cached_pos = (end - 1) as i32;
    }

    /// Starts a new intra-batch pinning epoch so earlier rows in the batch cannot be evicted.
    pub fn begin_batch(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1);
        if self.batch_gen == 0 {
            for s in &mut self.slots {
                s.pinned_gen = 0;
            }
            self.batch_gen = 1;
        }
    }

    /// Returns `true` if `pos` is currently resident and pinned in the active batch epoch.
    #[must_use]
    pub fn is_pinned_in_batch(&self, pos: i32) -> bool {
        let s = self.slot_of(pos);
        s >= self.slot_begin as i32
            && self.slots[(s as usize) - self.slot_begin].pinned_gen == self.batch_gen
    }

    /// Returns the mapped VRAM slot for `pos`, or `-1` if absent.
    #[must_use]
    pub fn slot_of(&self, pos: i32) -> i32 {
        usize::try_from(pos)
            .ok()
            .and_then(|u| self.pos_to_slot.get(u).copied())
            .unwrap_or(-1)
    }

    /// Looks up `pos` or inserts it using second-chance Clock eviction, returning `(vram_slot, is_miss)`.
    pub fn lookup_or_insert(&mut self, pos: i32) -> Result<(i32, bool), EngineError> {
        if pos < 0 || self.slot_cap == 0 {
            return Err(CacheErr(
                "lookup_or_insert requires pos >= 0 and initialized cache",
            ));
        }
        let upos = pos as usize;
        if upos >= self.pos_to_slot.len() {
            self.pos_to_slot.resize(upos + 1, -1);
        }
        let existing = self.pos_to_slot[upos];
        if existing >= self.slot_begin as i32 {
            let s = &mut self.slots[(existing as usize) - self.slot_begin];
            (s.pinned_gen, s.ref_bit) = (self.batch_gen, 1);
            self.stats.hits += 1;
            return Ok((existing, false));
        }

        let mut victim = None;
        for _ in 0..(2 * self.slot_cap) {
            let idx = self.cursor;
            self.cursor = (idx + 1) % self.slot_cap;
            let s = &mut self.slots[idx];
            if s.pinned_gen == self.batch_gen {
                continue;
            }
            if s.pos >= 0 && s.ref_bit != 0 {
                s.ref_bit = 0;
                continue;
            }
            victim = Some(idx);
            break;
        }
        let uv = victim.ok_or(CacheErr("all slots are pinned in the current batch"))?;
        if self.slots[uv].pos >= 0 {
            self.pos_to_slot[self.slots[uv].pos as usize] = -1;
            self.stats.evictions += 1;
        }
        let vram_slot = (self.slot_begin + uv) as i32;
        self.slots[uv] = ClockSlot {
            pos,
            pinned_gen: self.batch_gen,
            ref_bit: 1,
        };
        self.pos_to_slot[upos] = vram_slot;
        self.max_cached_pos = self.max_cached_pos.max(pos);
        self.stats.misses += 1;
        Ok((vram_slot, true))
    }

    /// Invalidates all cached positions `>= first_pos` (used on speculative verify rollback).
    pub fn invalidate_from(&mut self, first_pos: i32) {
        if self.max_cached_pos < 0 || first_pos > self.max_cached_pos {
            return;
        }
        let first = first_pos.max(0);
        let span = (self.max_cached_pos - first + 1) as usize;
        if span <= self.slot_cap && (self.max_cached_pos as usize) < self.pos_to_slot.len() {
            for p in first..=self.max_cached_pos {
                let s = self.pos_to_slot[p as usize];
                if s >= self.slot_begin as i32 {
                    self.clear_entry(p as usize, (s as usize) - self.slot_begin);
                }
            }
            let mut new_max = first - 1;
            while new_max >= 0 && self.pos_to_slot[new_max as usize] < 0 {
                new_max -= 1;
            }
            self.max_cached_pos = new_max;
        } else {
            let mut new_max = -1;
            for idx in 0..self.slot_cap {
                let p = self.slots[idx].pos;
                if p >= first {
                    self.clear_entry(p as usize, idx);
                } else {
                    new_max = new_max.max(p);
                }
            }
            self.max_cached_pos = new_max;
        }
    }

    #[inline]
    fn clear_entry(&mut self, pos: usize, idx: usize) {
        if let Some(entry) = self.pos_to_slot.get_mut(pos) {
            *entry = -1;
        }
        self.slots[idx] = ClockSlot::EMPTY;
        self.stats.invalidations += 1;
    }

    #[inline]
    fn reset_cursors(&mut self) {
        (self.cursor, self.batch_gen, self.max_cached_pos) = (0, 1, -1);
    }
}

type KvSrc<'a> = (&'a [u8], &'a [u16], &'a [u8], &'a [u16]);
type KvDst<'a> = (&'a mut [u8], &'a mut [u16], &'a mut [u8], &'a mut [u16]);

fn gather_kv_pairs_core(
    (sk, sks, sv, svs): KvSrc<'_>,
    (dk, dks, dv, dvs): &mut KvDst<'_>,
    pairs: impl Iterator<Item = (usize, usize)>,
    (max_src, max_dst, n_kvh, hd): (usize, usize, usize, usize),
) -> Result<(), EngineError> {
    if n_kvh == 0 || hd == 0 {
        return Err(CacheErr("n_kv_heads and head_dim must be > 0"));
    }
    let min_s = ((max_src / KV_PAGE_TOKENS) + 1) * n_kvh * KV_PAGE_TOKENS;
    let min_d = ((max_dst / KV_PAGE_TOKENS) + 1) * n_kvh * KV_PAGE_TOKENS;
    if sks.len() < min_s || svs.len() < min_s || sk.len() < min_s * hd || sv.len() < min_s * hd {
        return Err(CacheErr("source KV page/scale slices too small"));
    }
    if dks.len() < min_d || dvs.len() < min_d || dk.len() < min_d * hd || dv.len() < min_d * hd {
        return Err(CacheErr(
            "destination staging KV page/scale slices too small",
        ));
    }
    for (src_pos, dst_i) in pairs {
        let (sp, ss) = (src_pos / KV_PAGE_TOKENS, src_pos % KV_PAGE_TOKENS);
        let (dp, ds) = (dst_i / KV_PAGE_TOKENS, dst_i % KV_PAGE_TOKENS);
        for kvh in 0..n_kvh {
            let so = (sp * n_kvh + kvh) * KV_PAGE_TOKENS + ss;
            let doff = (dp * n_kvh + kvh) * KV_PAGE_TOKENS + ds;
            (dks[doff], dvs[doff]) = (sks[so], svs[so]);
            dk[doff * hd..(doff + 1) * hd].copy_from_slice(&sk[so * hd..(so + 1) * hd]);
            dv[doff * hd..(doff + 1) * hd].copy_from_slice(&sv[so * hd..(so + 1) * hd]);
        }
    }
    Ok(())
}

/// Raw-byte `[k, v, ks, vs]` scatter helper used by host/NVMe sparse QSA staging.
pub(crate) fn gather_kv_byte_pairs(
    src: [&[u8]; 4],
    dst: &mut [&mut [u8]; 4],
    pairs: &[(usize, usize)],
    (n_kvh, hd): (usize, usize),
) -> Result<(), EngineError> {
    let [dk, dv, dks, dvs] = dst;
    let sks = bytemuck::try_cast_slice(src[2]).map_err(|_| CacheErr("unaligned KV scale slice"))?;
    let svs = bytemuck::try_cast_slice(src[3]).map_err(|_| CacheErr("unaligned KV scale slice"))?;
    let dks = bytemuck::try_cast_slice_mut(dks)
        .map_err(|_| CacheErr("unaligned mutable KV scale slice"))?;
    let dvs = bytemuck::try_cast_slice_mut(dvs)
        .map_err(|_| CacheErr("unaligned mutable KV scale slice"))?;
    gather_host_kv_token_pairs(src[0], sks, src[1], svs, dk, dks, dv, dvs, pairs, n_kvh, hd)
}

/// Gathers `selected_positions` from paged Q8_0 host KV storage into contiguous staging pages.
///
/// Output tokens are packed into destination pages `0..ceil(selected_positions.len() / 64)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public K/V data and scale gather helper re-exported at crate root"
)]
pub fn gather_host_kv_tokens(
    src_k_pages: &[u8],
    src_k_scales: &[u16],
    src_v_pages: &[u8],
    src_v_scales: &[u16],
    dst_k_pages: &mut [u8],
    dst_k_scales: &mut [u16],
    dst_v_pages: &mut [u8],
    dst_v_scales: &mut [u16],
    selected_positions: &[i32],
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(), EngineError> {
    if selected_positions.is_empty() {
        return if n_kv_heads == 0 || head_dim == 0 {
            Err(CacheErr("n_kv_heads and head_dim must be > 0"))
        } else {
            Ok(())
        };
    }
    let max_src = selected_positions.iter().try_fold(0usize, |m, &p| {
        usize::try_from(p)
            .map(|u| m.max(u))
            .map_err(|_| CacheErr("selected_positions contains negative token index"))
    })?;
    let mut dst = (dst_k_pages, dst_k_scales, dst_v_pages, dst_v_scales);
    let pairs = selected_positions
        .iter()
        .enumerate()
        .map(|(i, &p)| (p as usize, i));
    gather_kv_pairs_core(
        (src_k_pages, src_k_scales, src_v_pages, src_v_scales),
        &mut dst,
        pairs,
        (max_src, selected_positions.len() - 1, n_kv_heads, head_dim),
    )
}

/// Scatters `(src_phys_pos, dst_packed_idx)` token pairs from paged Q8_0 host KV storage
/// into exact destination slots of contiguous staging pages.
#[expect(
    clippy::too_many_arguments,
    reason = "scatters K/V data and scales for chunked NVMe-streamed sparse KV gathers"
)]
pub fn gather_host_kv_token_pairs(
    src_k_pages: &[u8],
    src_k_scales: &[u16],
    src_v_pages: &[u8],
    src_v_scales: &[u16],
    dst_k_pages: &mut [u8],
    dst_k_scales: &mut [u16],
    dst_v_pages: &mut [u8],
    dst_v_scales: &mut [u16],
    src_dst_pairs: &[(usize, usize)],
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<(), EngineError> {
    if src_dst_pairs.is_empty() {
        return if n_kv_heads == 0 || head_dim == 0 {
            Err(CacheErr("n_kv_heads and head_dim must be > 0"))
        } else {
            Ok(())
        };
    }
    let (ms, md) = src_dst_pairs
        .iter()
        .fold((0, 0), |(ms, md), &(s, d)| (ms.max(s), md.max(d)));
    let mut dst = (dst_k_pages, dst_k_scales, dst_v_pages, dst_v_scales);
    gather_kv_pairs_core(
        (src_k_pages, src_k_scales, src_v_pages, src_v_scales),
        &mut dst,
        src_dst_pairs.iter().copied(),
        (ms, md, n_kv_heads, head_dim),
    )
}
