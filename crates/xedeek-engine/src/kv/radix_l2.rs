//! Pure-Rust Radix Prefix Tree and index-based LRU slab allocator for Host L2 KV pages.
//!
//! Stores each [`PrefixBlockKey`] once in a fixed slab (`slot_idx == l2_page_id`) and chains
//! LRU links and an open-addressed hash table via `usize`/`u32` slot indices.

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
    pub const fn new(parent_hash: u64, tokens: [i32; KV_PAGE_TOKENS]) -> Self {
        Self {
            parent_hash,
            tokens,
        }
    }

    /// SplitMix64 mixing function matching the legacy C++ `PrefixBlockKeyHash::mix64`.
    pub const fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// Computes the deterministic 64-bit chained block hash for this key.
    pub fn hash64(&self) -> u64 {
        let init = Self::mix64(self.parent_hash ^ 0x243f_6a88_85a3_08d3);
        self.tokens
            .iter()
            .fold(init, |h, &t| Self::mix64(h ^ u64::from(t as u32)))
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
    self_hash: u64,
    pin_count: u32,
    prev: usize,
    next: usize,
}

impl Slot {
    const EMPTY: Self = Self {
        key: PrefixBlockKey::new(0, [0; KV_PAGE_TOKENS]),
        self_hash: 0,
        pin_count: 0,
        prev: NONE,
        next: NONE,
    };
}

/// Pure in-memory Radix Prefix Tree + index-based LRU slab allocator for Host L2 KV.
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
    slots: Vec<Slot>,
    buckets: Vec<u32>,
    next_free: usize,
    head: usize,
    tail: usize,
}

impl RadixPrefixIndex {
    /// Creates an index managing `max_l2_pages` host L2 KV pages.
    pub fn new(max_l2_pages: usize) -> Result<Self, KvError> {
        let bucket_cap = (max_l2_pages > 0 && u32::try_from(max_l2_pages).is_ok())
            .then(|| max_l2_pages.checked_mul(2)?.checked_next_power_of_two())
            .flatten()
            .map(|c| c.max(8))
            .ok_or(KvError::RadixInvalidCapacity(max_l2_pages))?;
        Ok(Self {
            slots: vec![Slot::EMPTY; max_l2_pages],
            buckets: vec![BUCKET_EMPTY; bucket_cap],
            next_free: 0,
            head: NONE,
            tail: NONE,
        })
    }

    /// Total L2 page capacity.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    /// Number of currently cached 64-token blocks.
    pub const fn cached_blocks(&self) -> usize {
        self.next_free
    }
    /// Number of unallocated L2 pages remaining.
    pub fn free_blocks(&self) -> usize {
        self.slots.len() - self.next_free
    }

    /// Finds the longest contiguous prefix of 64-token blocks present in L2, promoting hits to MRU.
    pub fn match_prefix(&mut self, token_ids: &[i32]) -> RadixMatchResult {
        let mut res = RadixMatchResult::default();
        for &tokens in token_ids.as_chunks::<KV_PAGE_TOKENS>().0 {
            let Some(i) = self.find_slot(&PrefixBlockKey::new(res.last_hash, tokens)) else {
                break;
            };
            self.touch_lru(i);
            res.l2_page_ids.push(i);
            res.matched_blocks += 1;
            res.last_hash = self.slots[i].self_hash;
        }
        res
    }

    /// Inserts or looks up a 64-token block under `parent_hash`, evicting LRU unpinned pages when full.
    pub fn insert_block(
        &mut self,
        parent_hash: u64,
        block_tokens: &[i32; KV_PAGE_TOKENS],
    ) -> Result<InsertResult, KvError> {
        let key = PrefixBlockKey::new(parent_hash, *block_tokens);
        if let Some(i) = self.find_slot(&key) {
            self.touch_lru(i);
            let self_hash = self.slots[i].self_hash;
            return Ok(InsertResult {
                l2_page_id: i,
                self_hash,
                inserted_new: false,
            });
        }
        let i = if self.next_free < self.slots.len() {
            self.next_free += 1;
            self.next_free - 1
        } else {
            self.evict_one_lru()?
        };
        let self_hash = key.hash64();
        self.slots[i] = Slot {
            key,
            self_hash,
            ..Slot::EMPTY
        };
        self.link_front(i);
        self.bucket_insert(i, self_hash);
        Ok(InsertResult {
            l2_page_id: i,
            self_hash,
            inserted_new: true,
        })
    }

    fn adjust_pin(&mut self, key: &PrefixBlockKey, up: bool) -> bool {
        let Some(i) = self.find_slot(key) else {
            return false;
        };
        let p = &mut self.slots[i].pin_count;
        *p = if up {
            p.saturating_add(1)
        } else {
            p.saturating_sub(1)
        };
        true
    }

    /// Increments the pin count for `key`, preventing LRU eviction. Returns `true` if found.
    pub fn pin(&mut self, key: &PrefixBlockKey) -> bool {
        self.adjust_pin(key, true)
    }
    /// Decrements the pin count for `key`. Returns `true` if found.
    pub fn unpin(&mut self, key: &PrefixBlockKey) -> bool {
        self.adjust_pin(key, false)
    }

    fn find_slot(&self, key: &PrefixBlockKey) -> Option<usize> {
        let (mask, h) = (self.buckets.len() - 1, key.hash64());
        let mut pos = (h as usize) & mask;
        while self.buckets[pos] != BUCKET_EMPTY {
            let i = self.buckets[pos] as usize;
            if self.slots[i].self_hash == h && self.slots[i].key == *key {
                return Some(i);
            }
            pos = (pos + 1) & mask;
        }
        None
    }

    fn bucket_insert(&mut self, i: usize, h: u64) {
        let mask = self.buckets.len() - 1;
        let mut pos = (h as usize) & mask;
        while self.buckets[pos] != BUCKET_EMPTY {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = i as u32;
    }

    fn bucket_remove(&mut self, i: usize, h: u64) {
        let (target, mask) = (i as u32, self.buckets.len() - 1);
        let mut pos = (h as usize) & mask;
        while self.buckets[pos] != target {
            debug_assert_ne!(self.buckets[pos], BUCKET_EMPTY);
            pos = (pos + 1) & mask;
        }
        // Backward-shift deletion avoids tombstones across arbitrary insert/evict churn.
        self.buckets[pos] = BUCKET_EMPTY;
        let mut probe = (pos + 1) & mask;
        while self.buckets[probe] != BUCKET_EMPTY {
            let entry = self.buckets[probe];
            let ideal = (self.slots[entry as usize].self_hash as usize) & mask;
            if (probe.wrapping_sub(ideal) & mask) >= (probe.wrapping_sub(pos) & mask) {
                self.buckets[pos] = entry;
                self.buckets[probe] = BUCKET_EMPTY;
                pos = probe;
            }
            probe = (probe + 1) & mask;
        }
    }

    fn unlink(&mut self, i: usize) {
        let (prev, next) = (self.slots[i].prev, self.slots[i].next);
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
        self.slots[i].prev = NONE;
        self.slots[i].next = NONE;
    }

    fn link_front(&mut self, i: usize) {
        self.slots[i].prev = NONE;
        self.slots[i].next = self.head;
        if self.head == NONE {
            self.tail = i;
        } else {
            self.slots[self.head].prev = i;
        }
        self.head = i;
    }

    fn touch_lru(&mut self, i: usize) {
        if self.head != i {
            self.unlink(i);
            self.link_front(i);
        }
    }

    fn evict_one_lru(&mut self) -> Result<usize, KvError> {
        let mut cur = self.tail;
        while cur != NONE {
            if self.slots[cur].pin_count == 0 {
                let hash = self.slots[cur].self_hash;
                self.unlink(cur);
                self.bucket_remove(cur, hash);
                return Ok(cur);
            }
            cur = self.slots[cur].prev;
        }
        Err(KvError::RadixAllPagesPinned)
    }
}
