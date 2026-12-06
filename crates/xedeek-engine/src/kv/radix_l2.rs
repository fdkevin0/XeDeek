//! Pure-Rust Radix Prefix Tree and index-based LRU slab allocator for Host L2 KV pages.
//!
//! Eliminates legacy `std::list` node allocations and duplicate 264-byte keys by
//! storing each [`PrefixBlockKey`] once in a fixed slab and chaining LRU links and
//! an open-addressed hash table via `usize`/`u32` slot indices.

use crate::kv::error::KvError;

/// Number of tokens in a single L2 KV prefix block.
pub const KV_PAGE_TOKENS: usize = 64;

const NONE: usize = usize::MAX;
const BUCKET_EMPTY: u32 = u32::MAX;

/// Deterministic 64-token block key with exact token equality and chained prefix hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixBlockKey {
    /// Chained 64-bit hash of the preceding prefix block (`0` for block 0).
    pub parent_hash: u64,
    /// Exact 64-token slice for collision-free prefix matching.
    pub tokens: [i32; KV_PAGE_TOKENS],
}

impl PrefixBlockKey {
    /// Creates a new block key from `parent_hash` and an exact 64-token array.
    #[must_use]
    pub const fn new(parent_hash: u64, tokens: [i32; KV_PAGE_TOKENS]) -> Self {
        Self {
            parent_hash,
            tokens,
        }
    }

    /// SplitMix64 mixing function matching the legacy C++ `PrefixBlockKeyHash::mix64`.
    #[inline]
    #[must_use]
    pub const fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// Computes the deterministic 64-bit chained block hash for this key.
    #[must_use]
    pub fn hash64(&self) -> u64 {
        let mut h = Self::mix64(self.parent_hash ^ 0x243f_6a88_85a3_08d3);
        for &tok in &self.tokens {
            h = Self::mix64(h ^ u64::from(tok as u32));
        }
        h
    }
}

/// Result returned by [`RadixPrefixIndex::match_prefix`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RadixMatchResult {
    /// Number of contiguous 64-token blocks matched from index 0.
    pub matched_blocks: usize,
    /// L2 page IDs corresponding to each matched block, in prefix order.
    pub l2_page_ids: Vec<usize>,
    /// Chained `self_hash` of the final matched block (`0` if `matched_blocks == 0`).
    pub last_hash: u64,
}

/// Result returned by [`RadixPrefixIndex::insert_block`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InsertResult {
    /// Physical L2 page ID assigned to (or already holding) the block.
    pub l2_page_id: usize,
    /// Chained 64-bit hash of the inserted block, to pass as `parent_hash` for the next block.
    pub self_hash: u64,
    /// `true` if a new entry was inserted; `false` if the block was already cached.
    pub inserted_new: bool,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    key: PrefixBlockKey,
    l2_page_id: usize,
    self_hash: u64,
    pin_count: u32,
    prev: usize,
    next: usize,
    occupied: bool,
}

/// Pure in-memory Radix Prefix Tree + index-based LRU slab allocator for Host L2 KV.
///
/// Each [`PrefixBlockKey`] is stored exactly once in the pre-allocated slab; the hash
/// bucket array and intrusive doubly-linked LRU list store only slot indices.
///
/// # Example
///
/// ```
/// use xedeek_engine::kv::{PrefixBlockKey, RadixPrefixIndex, KV_PAGE_TOKENS};
///
/// let mut idx = RadixPrefixIndex::new(3).unwrap();
/// let block0: [i32; KV_PAGE_TOKENS] = core::array::from_fn(|i| 100 + i as i32);
/// let r0 = idx.insert_block(0, &block0).unwrap();
/// assert!(r0.inserted_new);
///
/// let m = idx.match_prefix(&block0);
/// assert_eq!(m.matched_blocks, 1);
/// assert_eq!(m.l2_page_ids, vec![r0.l2_page_id]);
/// assert_eq!(m.last_hash, r0.self_hash);
/// ```
#[derive(Debug)]
pub struct RadixPrefixIndex {
    max_pages: usize,
    free_pages: Vec<usize>,
    free_slots: Vec<usize>,
    slots: Vec<Slot>,
    /// Open-addressed hash table storing `slot_idx as u32` (`BUCKET_EMPTY` if vacant).
    buckets: Vec<u32>,
    head: usize,
    tail: usize,
    cached_count: usize,
}

impl RadixPrefixIndex {
    /// Creates an index managing `max_l2_pages` host L2 KV pages.
    pub fn new(max_l2_pages: usize) -> Result<Self, KvError> {
        if max_l2_pages == 0 || max_l2_pages > (u32::MAX as usize) {
            return Err(KvError::RadixInvalidCapacity(max_l2_pages));
        }
        let Some(bucket_cap) = max_l2_pages
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .map(|c| c.max(8))
        else {
            return Err(KvError::RadixInvalidCapacity(max_l2_pages));
        };
        let empty_key = PrefixBlockKey::new(0, [0; KV_PAGE_TOKENS]);
        let slots = vec![
            Slot {
                key: empty_key,
                l2_page_id: 0,
                self_hash: 0,
                pin_count: 0,
                prev: NONE,
                next: NONE,
                occupied: false,
            };
            max_l2_pages
        ];
        // Reverse order matches C++ stack pop order (page 0 allocated first).
        let free_pages: Vec<usize> = (0..max_l2_pages).rev().collect();
        let free_slots: Vec<usize> = (0..max_l2_pages).rev().collect();

        Ok(Self {
            max_pages: max_l2_pages,
            free_pages,
            free_slots,
            slots,
            buckets: vec![BUCKET_EMPTY; bucket_cap],
            head: NONE,
            tail: NONE,
            cached_count: 0,
        })
    }

    /// Total L2 page capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.max_pages
    }

    /// Number of currently cached 64-token blocks.
    #[must_use]
    pub const fn cached_blocks(&self) -> usize {
        self.cached_count
    }

    /// Number of unallocated L2 pages remaining.
    #[must_use]
    pub fn free_blocks(&self) -> usize {
        self.free_pages.len()
    }

    /// Finds the longest contiguous prefix of 64-token blocks present in L2.
    ///
    /// Any trailing `< 64` tokens are ignored. Matched blocks are promoted to MRU.
    pub fn match_prefix(&mut self, token_ids: &[i32]) -> RadixMatchResult {
        let mut res = RadixMatchResult::default();
        let mut parent_h = 0u64;

        for &tokens in token_ids.as_chunks::<KV_PAGE_TOKENS>().0 {
            let key = PrefixBlockKey::new(parent_h, tokens);
            let Some(slot_idx) = self.find_slot(&key) else {
                break;
            };
            self.touch_lru(slot_idx);
            let slot = &self.slots[slot_idx];
            res.l2_page_ids.push(slot.l2_page_id);
            res.matched_blocks += 1;
            parent_h = slot.self_hash;
            res.last_hash = parent_h;
        }
        res
    }

    /// Inserts or looks up a full 64-token block under `parent_hash`.
    ///
    /// Promotes existing hits to MRU. If the pool is full, evicts the least-recently-used
    /// unpinned block; returns [`KvError::RadixAllPagesPinned`] if every page is pinned.
    pub fn insert_block(
        &mut self,
        parent_hash: u64,
        block_tokens: &[i32; KV_PAGE_TOKENS],
    ) -> Result<InsertResult, KvError> {
        let key = PrefixBlockKey::new(parent_hash, *block_tokens);
        if let Some(slot_idx) = self.find_slot(&key) {
            self.touch_lru(slot_idx);
            let slot = &self.slots[slot_idx];
            return Ok(InsertResult {
                l2_page_id: slot.l2_page_id,
                self_hash: slot.self_hash,
                inserted_new: false,
            });
        }

        let (slot_idx, page_id) = if let Some(page_id) = self.free_pages.pop() {
            let slot_idx = self
                .free_slots
                .pop()
                .expect("free_slots matches free_pages invariant");
            (slot_idx, page_id)
        } else {
            self.evict_one_lru()?
        };

        let self_hash = key.hash64();
        self.slots[slot_idx] = Slot {
            key,
            l2_page_id: page_id,
            self_hash,
            pin_count: 0,
            prev: NONE,
            next: NONE,
            occupied: true,
        };
        self.link_front(slot_idx);
        self.bucket_insert(slot_idx, self_hash);
        self.cached_count += 1;

        Ok(InsertResult {
            l2_page_id: page_id,
            self_hash,
            inserted_new: true,
        })
    }

    /// Increments the pin count for `key`, preventing LRU eviction. Returns `true` if found.
    pub fn pin(&mut self, key: &PrefixBlockKey) -> bool {
        if let Some(slot_idx) = self.find_slot(key) {
            self.slots[slot_idx].pin_count = self.slots[slot_idx].pin_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Decrements the pin count for `key`. Returns `true` if found.
    pub fn unpin(&mut self, key: &PrefixBlockKey) -> bool {
        if let Some(slot_idx) = self.find_slot(key) {
            self.slots[slot_idx].pin_count = self.slots[slot_idx].pin_count.saturating_sub(1);
            true
        } else {
            false
        }
    }

    fn find_slot(&self, key: &PrefixBlockKey) -> Option<usize> {
        let mask = self.buckets.len() - 1;
        let h = key.hash64();
        let mut pos = (h as usize) & mask;
        loop {
            let entry = self.buckets[pos];
            if entry == BUCKET_EMPTY {
                return None;
            }
            let slot_idx = entry as usize;
            let slot = &self.slots[slot_idx];
            if slot.occupied && slot.self_hash == h && slot.key == *key {
                return Some(slot_idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn bucket_insert(&mut self, slot_idx: usize, self_hash: u64) {
        let slot_u32 = u32::try_from(slot_idx).expect("slot_idx fits in u32");
        let mask = self.buckets.len() - 1;
        let mut pos = (self_hash as usize) & mask;
        while self.buckets[pos] != BUCKET_EMPTY {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = slot_u32;
    }

    fn bucket_remove(&mut self, slot_idx: usize, self_hash: u64) {
        let slot_u32 = u32::try_from(slot_idx).expect("slot_idx fits in u32");
        let mask = self.buckets.len() - 1;
        let mut pos = (self_hash as usize) & mask;
        while self.buckets[pos] != slot_u32 {
            debug_assert_ne!(self.buckets[pos], BUCKET_EMPTY);
            pos = (pos + 1) & mask;
        }

        // Backward-shift deletion avoids tombstones across arbitrary insert/evict churn.
        self.buckets[pos] = BUCKET_EMPTY;
        let mut probe = (pos + 1) & mask;
        while self.buckets[probe] != BUCKET_EMPTY {
            let candidate_entry = self.buckets[probe];
            let candidate_slot = candidate_entry as usize;
            let ideal = (self.slots[candidate_slot].self_hash as usize) & mask;
            let dist_to_probe = probe.wrapping_sub(ideal) & mask;
            let dist_to_gap = probe.wrapping_sub(pos) & mask;
            if dist_to_probe >= dist_to_gap {
                self.buckets[pos] = candidate_entry;
                self.buckets[probe] = BUCKET_EMPTY;
                pos = probe;
            }
            probe = (probe + 1) & mask;
        }
    }

    fn unlink(&mut self, slot_idx: usize) {
        let prev = self.slots[slot_idx].prev;
        let next = self.slots[slot_idx].next;
        if prev == NONE {
            self.head = next;
        } else {
            self.slots[prev].next = next;
        }
        if next == NONE {
            self.tail = prev;
        } else {
            self.slots[next].prev = prev;
        }
        self.slots[slot_idx].prev = NONE;
        self.slots[slot_idx].next = NONE;
    }

    fn link_front(&mut self, slot_idx: usize) {
        self.slots[slot_idx].prev = NONE;
        self.slots[slot_idx].next = self.head;
        if self.head == NONE {
            self.tail = slot_idx;
        } else {
            self.slots[self.head].prev = slot_idx;
        }
        self.head = slot_idx;
    }

    fn touch_lru(&mut self, slot_idx: usize) {
        if self.head == slot_idx {
            return;
        }
        self.unlink(slot_idx);
        self.link_front(slot_idx);
    }

    fn evict_one_lru(&mut self) -> Result<(usize, usize), KvError> {
        let mut cur = self.tail;
        while cur != NONE {
            if self.slots[cur].pin_count == 0 {
                let page_id = self.slots[cur].l2_page_id;
                let hash = self.slots[cur].self_hash;
                self.unlink(cur);
                self.bucket_remove(cur, hash);
                self.slots[cur].occupied = false;
                self.cached_count -= 1;
                return Ok((cur, page_id));
            }
            cur = self.slots[cur].prev;
        }
        Err(KvError::RadixAllPagesPinned)
    }
}
