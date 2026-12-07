//! Pinned-Clock sparse VRAM KV slot cache and host paged KV gather routine.

use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::EngineError;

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
    slot_to_pos: Vec<i32>,
    pinned_gen: Vec<u32>,
    ref_bit: Vec<u8>,
}

impl HostSparseKvSlotCache {
    /// Initializes or reconfigures storage for `max_positions` and `[slot_begin .. slot_begin + slot_cap)`.
    pub fn ensure_initialized(&mut self, max_positions: usize, slot_begin: usize, slot_cap: usize) {
        if max_positions == 0 || slot_cap == 0 {
            self.clear_storage();
            return;
        }
        if self.pos_to_slot.len() == max_positions
            && self.slot_begin == slot_begin
            && self.slot_to_pos.len() == slot_cap
        {
            return;
        }
        self.slot_begin = slot_begin;
        self.slot_cap = slot_cap;
        self.pos_to_slot = vec![-1; max_positions];
        self.slot_to_pos = vec![-1; slot_cap];
        self.pinned_gen = vec![0; slot_cap];
        self.ref_bit = vec![0; slot_cap];
        self.cursor = 0;
        self.batch_gen = 1;
        self.max_cached_pos = -1;
    }

    /// Returns `true` when the cache has a non-empty slot ring.
    #[must_use]
    pub fn initialized(&self) -> bool {
        self.slot_cap > 0 && !self.slot_to_pos.is_empty()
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
            let n_clear = self
                .pos_to_slot
                .len()
                .min((self.max_cached_pos as usize) + 1);
            self.pos_to_slot[..n_clear].fill(-1);
            self.slot_to_pos.fill(-1);
            self.pinned_gen.fill(0);
            self.ref_bit.fill(0);
        }
        self.cursor = 0;
        self.batch_gen = 1;
        self.max_cached_pos = -1;
    }

    /// Pre-warms `[slot_begin .. min(n_tok, slot_begin + slot_cap))` as identity-mapped
    /// VRAM slots (`pos -> vram_slot = pos`) after VRAM->Host migration when `d_kv_page_table`
    /// is identity-mapped, avoiding redundant PCIe copies for KV pages still in GDDR6.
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
            let idx = pos - self.slot_begin;
            self.pos_to_slot[pos] = pos as i32;
            self.slot_to_pos[idx] = pos as i32;
            self.ref_bit[idx] = 1;
            self.pinned_gen[idx] = 0;
        }
        let filled = end - self.slot_begin;
        self.cursor = if filled < self.slot_cap { filled } else { 0 };
        self.max_cached_pos = (end - 1) as i32;
    }

    /// Starts a new intra-batch pinning epoch so earlier rows in the batch cannot be evicted.
    pub fn begin_batch(&mut self) {
        self.batch_gen = self.batch_gen.wrapping_add(1);
        if self.batch_gen == 0 {
            self.pinned_gen.fill(0);
            self.batch_gen = 1;
        }
    }

    /// Returns `true` if `pos` is currently resident and pinned in the active batch epoch.
    #[must_use]
    pub fn is_pinned_in_batch(&self, pos: i32) -> bool {
        if pos < 0 {
            return false;
        }
        let Some(&vram_slot) = self.pos_to_slot.get(pos as usize) else {
            return false;
        };
        if vram_slot < self.slot_begin as i32 {
            return false;
        }
        let idx = (vram_slot as usize) - self.slot_begin;
        self.pinned_gen[idx] == self.batch_gen
    }

    /// Returns the mapped VRAM slot for `pos`, or `-1` if absent.
    #[must_use]
    pub fn slot_of(&self, pos: i32) -> i32 {
        if pos < 0 {
            return -1;
        }
        self.pos_to_slot.get(pos as usize).copied().unwrap_or(-1)
    }

    /// Looks up `pos` or inserts it using second-chance Clock eviction, returning `(vram_slot, is_miss)`.
    pub fn lookup_or_insert(&mut self, pos: i32) -> Result<(i32, bool), EngineError> {
        if pos < 0 || self.slot_cap == 0 {
            return Err(EngineError::SparseSlotCache(
                "lookup_or_insert requires pos >= 0 and initialized cache",
            ));
        }
        let upos = pos as usize;
        if upos >= self.pos_to_slot.len() {
            self.pos_to_slot.resize(upos + 1, -1);
        }
        let existing = self.pos_to_slot[upos];
        if existing >= self.slot_begin as i32 {
            let idx = (existing as usize) - self.slot_begin;
            self.pinned_gen[idx] = self.batch_gen;
            self.ref_bit[idx] = 1;
            self.stats.hits += 1;
            return Ok((existing, false));
        }

        let mut victim = None;
        let max_probes = 2 * self.slot_cap;
        for _ in 0..max_probes {
            let idx = self.cursor;
            self.cursor = if self.cursor + 1 < self.slot_cap {
                self.cursor + 1
            } else {
                0
            };
            if self.pinned_gen[idx] == self.batch_gen {
                continue;
            }
            if self.slot_to_pos[idx] >= 0 && self.ref_bit[idx] != 0 {
                self.ref_bit[idx] = 0;
                continue;
            }
            victim = Some(idx);
            break;
        }

        let uv = victim.ok_or(EngineError::SparseSlotCache(
            "all slots are pinned in the current batch",
        ))?;
        let old_pos = self.slot_to_pos[uv];
        if old_pos >= 0 {
            self.pos_to_slot[old_pos as usize] = -1;
            self.stats.evictions += 1;
        }
        let vram_slot = (self.slot_begin + uv) as i32;
        self.slot_to_pos[uv] = pos;
        self.pos_to_slot[upos] = vram_slot;
        self.pinned_gen[uv] = self.batch_gen;
        self.ref_bit[uv] = 1;
        if pos > self.max_cached_pos {
            self.max_cached_pos = pos;
        }
        self.stats.misses += 1;
        Ok((vram_slot, true))
    }

    /// Invalidates all cached positions `>= first_pos` (used on speculative verify rollback).
    pub fn invalidate_from(&mut self, first_pos: i32) {
        if self.max_cached_pos < 0 || first_pos > self.max_cached_pos {
            return;
        }
        let clamped_first = first_pos.max(0);
        let span = (self.max_cached_pos - clamped_first + 1) as usize;
        if span <= self.slot_cap && (self.max_cached_pos as usize) < self.pos_to_slot.len() {
            for p in clamped_first..=self.max_cached_pos {
                let vram_slot = self.pos_to_slot[p as usize];
                if vram_slot >= self.slot_begin as i32 {
                    let idx = (vram_slot as usize) - self.slot_begin;
                    self.pos_to_slot[p as usize] = -1;
                    self.slot_to_pos[idx] = -1;
                    self.pinned_gen[idx] = 0;
                    self.ref_bit[idx] = 0;
                    self.stats.invalidations += 1;
                }
            }
            let mut new_max = clamped_first - 1;
            while new_max >= 0 && self.pos_to_slot[new_max as usize] < 0 {
                new_max -= 1;
            }
            self.max_cached_pos = new_max;
        } else {
            let mut new_max = -1;
            for idx in 0..self.slot_cap {
                let p = self.slot_to_pos[idx];
                if p >= clamped_first {
                    if (p as usize) < self.pos_to_slot.len() {
                        self.pos_to_slot[p as usize] = -1;
                    }
                    self.slot_to_pos[idx] = -1;
                    self.pinned_gen[idx] = 0;
                    self.ref_bit[idx] = 0;
                    self.stats.invalidations += 1;
                } else if p > new_max {
                    new_max = p;
                }
            }
            self.max_cached_pos = new_max;
        }
    }

    fn clear_storage(&mut self) {
        self.pos_to_slot.clear();
        self.slot_to_pos.clear();
        self.pinned_gen.clear();
        self.ref_bit.clear();
        self.slot_begin = 0;
        self.slot_cap = 0;
        self.cursor = 0;
        self.batch_gen = 1;
        self.max_cached_pos = -1;
    }
}

/// Gathers `selected_positions` from paged Q8_0 host KV storage into contiguous staging pages.
///
/// Output tokens are packed into destination pages `0..ceil(selected_positions.len() / 64)`.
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
    if n_kv_heads == 0 || head_dim == 0 {
        return Err(EngineError::SparseSlotCache(
            "n_kv_heads and head_dim must be > 0",
        ));
    }
    let n_sel = selected_positions.len();
    if n_sel == 0 {
        return Ok(());
    }

    let mut max_pos = 0usize;
    for &p in selected_positions {
        if p < 0 {
            return Err(EngineError::SparseSlotCache(
                "selected_positions contains negative token index",
            ));
        }
        max_pos = max_pos.max(p as usize);
    }

    let needed_src_pages = (max_pos / KV_PAGE_TOKENS) + 1;
    let needed_dst_pages = n_sel.div_ceil(KV_PAGE_TOKENS);
    let min_src_scales = needed_src_pages * n_kv_heads * KV_PAGE_TOKENS;
    let min_dst_scales = needed_dst_pages * n_kv_heads * KV_PAGE_TOKENS;
    if src_k_scales.len() < min_src_scales
        || src_v_scales.len() < min_src_scales
        || src_k_pages.len() < min_src_scales * head_dim
        || src_v_pages.len() < min_src_scales * head_dim
    {
        return Err(EngineError::SparseSlotCache(
            "source KV page/scale slices too small for selected positions",
        ));
    }
    if dst_k_scales.len() < min_dst_scales
        || dst_v_scales.len() < min_dst_scales
        || dst_k_pages.len() < min_dst_scales * head_dim
        || dst_v_pages.len() < min_dst_scales * head_dim
    {
        return Err(EngineError::SparseSlotCache(
            "destination staging KV page/scale slices too small",
        ));
    }

    for (dst_i, &src_pos_i32) in selected_positions.iter().enumerate() {
        let src_pos = src_pos_i32 as usize;
        let src_page = src_pos / KV_PAGE_TOKENS;
        let src_slot = src_pos % KV_PAGE_TOKENS;
        let dst_page = dst_i / KV_PAGE_TOKENS;
        let dst_slot = dst_i % KV_PAGE_TOKENS;
        for kvh in 0..n_kv_heads {
            let src_s_off = (src_page * n_kv_heads + kvh) * KV_PAGE_TOKENS + src_slot;
            let dst_s_off = (dst_page * n_kv_heads + kvh) * KV_PAGE_TOKENS + dst_slot;
            dst_k_scales[dst_s_off] = src_k_scales[src_s_off];
            dst_v_scales[dst_s_off] = src_v_scales[src_s_off];
            let src_d_off = src_s_off * head_dim;
            let dst_d_off = dst_s_off * head_dim;
            dst_k_pages[dst_d_off..dst_d_off + head_dim]
                .copy_from_slice(&src_k_pages[src_d_off..src_d_off + head_dim]);
            dst_v_pages[dst_d_off..dst_d_off + head_dim]
                .copy_from_slice(&src_v_pages[src_d_off..src_d_off + head_dim]);
        }
    }

    Ok(())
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
    if n_kv_heads == 0 || head_dim == 0 {
        return Err(EngineError::SparseSlotCache(
            "n_kv_heads and head_dim must be > 0",
        ));
    }
    if src_dst_pairs.is_empty() {
        return Ok(());
    }

    let mut max_src = 0usize;
    let mut max_dst = 0usize;
    for &(src_pos, dst_idx) in src_dst_pairs {
        max_src = max_src.max(src_pos);
        max_dst = max_dst.max(dst_idx);
    }

    let needed_src_pages = (max_src / KV_PAGE_TOKENS) + 1;
    let needed_dst_pages = (max_dst / KV_PAGE_TOKENS) + 1;
    let min_src_scales = needed_src_pages * n_kv_heads * KV_PAGE_TOKENS;
    let min_dst_scales = needed_dst_pages * n_kv_heads * KV_PAGE_TOKENS;
    if src_k_scales.len() < min_src_scales
        || src_v_scales.len() < min_src_scales
        || src_k_pages.len() < min_src_scales * head_dim
        || src_v_pages.len() < min_src_scales * head_dim
    {
        return Err(EngineError::SparseSlotCache(
            "source KV page/scale slices too small for scattered pairs",
        ));
    }
    if dst_k_scales.len() < min_dst_scales
        || dst_v_scales.len() < min_dst_scales
        || dst_k_pages.len() < min_dst_scales * head_dim
        || dst_v_pages.len() < min_dst_scales * head_dim
    {
        return Err(EngineError::SparseSlotCache(
            "destination staging KV page/scale slices too small for scattered pairs",
        ));
    }

    for &(src_pos, dst_i) in src_dst_pairs {
        let src_page = src_pos / KV_PAGE_TOKENS;
        let src_slot = src_pos % KV_PAGE_TOKENS;
        let dst_page = dst_i / KV_PAGE_TOKENS;
        let dst_slot = dst_i % KV_PAGE_TOKENS;
        for kvh in 0..n_kv_heads {
            let src_s_off = (src_page * n_kv_heads + kvh) * KV_PAGE_TOKENS + src_slot;
            let dst_s_off = (dst_page * n_kv_heads + kvh) * KV_PAGE_TOKENS + dst_slot;
            dst_k_scales[dst_s_off] = src_k_scales[src_s_off];
            dst_v_scales[dst_s_off] = src_v_scales[src_s_off];
            let src_d_off = src_s_off * head_dim;
            let dst_d_off = dst_s_off * head_dim;
            dst_k_pages[dst_d_off..dst_d_off + head_dim]
                .copy_from_slice(&src_k_pages[src_d_off..src_d_off + head_dim]);
            dst_v_pages[dst_d_off..dst_d_off + head_dim]
                .copy_from_slice(&src_v_pages[src_d_off..src_d_off + head_dim]);
        }
    }

    Ok(())
}
