//! In-memory L3 prefix index state, content-addressed block refcounting, longest-prefix
//! matching, and GC planning.
//!
//! Pure memory operations live here so [`NvmePrefixStore`](crate::kv::nvme::NvmePrefixStore)
//! never holds the index mutex while unlinking `.blk` files or fsyncing `index.bin`.

use crate::kv::nvme::format::{encode_index, DiskCheckpointMeta, PrefixHash};
use crate::kv::nvme::hgdsf::{is_expired, select_eviction_victim};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
struct BlockRef {
    refcount: u32,
    disk_bytes: u64,
}

/// Pure in-memory L3 index tracking cached checkpoints and refcounted unique `.blk` pool files.
#[derive(Debug, Default)]
pub struct NvmeIndex {
    entries: HashMap<PrefixHash, DiskCheckpointMeta>,
    block_refs: HashMap<PrefixHash, BlockRef>,
    /// Total physical bytes of unique live `.blk` files referenced by at least one checkpoint.
    total_disk_bytes: u64,
    dirty: bool,
}

impl NvmeIndex {
    /// Creates an empty index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of indexed prefix checkpoints.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no checkpoints are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of unique physical `.blk` blocks currently referenced in the block pool.
    #[must_use]
    pub fn unique_blocks(&self) -> usize {
        self.block_refs.len()
    }

    /// Total physical SSD bytes accounted for by all unique live `.blk` files.
    #[must_use]
    pub const fn total_disk_bytes(&self) -> u64 {
        self.total_disk_bytes
    }

    /// Whether in-memory metadata (such as hit counts) has unpersisted edits.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns `true` if `block_hash` is already persisted and live in the content-addressed pool.
    #[must_use]
    pub fn has_block(&self, block_hash: PrefixHash) -> bool {
        self.block_refs.contains_key(&block_hash)
    }

    fn retain_blocks(&mut self, block_hashes: &[PrefixHash], block_disk_sizes: &[u64]) {
        for (&bh, &sz) in block_hashes.iter().zip(block_disk_sizes.iter()) {
            if let Some(br) = self.block_refs.get_mut(&bh) {
                br.refcount = br.refcount.saturating_add(1);
            } else {
                self.block_refs.insert(
                    bh,
                    BlockRef {
                        refcount: 1,
                        disk_bytes: sz,
                    },
                );
                self.total_disk_bytes = self.total_disk_bytes.saturating_add(sz);
            }
        }
    }

    fn release_blocks(&mut self, block_hashes: &[PrefixHash], unlinked: &mut Vec<PrefixHash>) {
        for &bh in block_hashes {
            let remove = if let Some(br) = self.block_refs.get_mut(&bh) {
                br.refcount = br.refcount.saturating_sub(1);
                br.refcount == 0
            } else {
                false
            };
            if remove {
                if let Some(br) = self.block_refs.remove(&bh) {
                    self.total_disk_bytes = self.total_disk_bytes.saturating_sub(br.disk_bytes);
                }
                unlinked.push(bh);
            }
        }
    }

    /// Inserts a validated checkpoint during startup load and retains its `.blk` refcounts.
    pub fn insert_loaded(
        &mut self,
        hash: PrefixHash,
        meta: DiskCheckpointMeta,
        block_disk_sizes: &[u64],
    ) {
        self.retain_blocks(&meta.block_hashes, block_disk_sizes);
        if let Some(prev) = self.entries.insert(hash, meta) {
            let mut ignored = Vec::new();
            self.release_blocks(&prev.block_hashes, &mut ignored);
        }
    }

    /// Upserts a newly written checkpoint, retaining new block refcounts and returning any
    /// newly unreferenced block hashes (`refcount == 0`) to unlink outside the lock.
    pub fn upsert_written(
        &mut self,
        hash: PrefixHash,
        mut meta: DiskCheckpointMeta,
        block_disk_sizes: &[u64],
    ) -> Vec<PrefixHash> {
        meta.hash = Some(hash);
        let mut unlinked = Vec::new();
        self.retain_blocks(&meta.block_hashes, block_disk_sizes);
        if let Some(prev) = self.entries.get_mut(&hash) {
            if prev.created_epoch_s > 0 {
                meta.created_epoch_s = prev.created_epoch_s;
            }
            if prev.hit_count > meta.hit_count {
                meta.hit_count = prev.hit_count;
            }
            if meta.hot_expert_sketch.is_empty() && !prev.hot_expert_sketch.is_empty() {
                meta.hot_expert_sketch = core::mem::take(&mut prev.hot_expert_sketch);
            }
            let old_blocks = core::mem::take(&mut prev.block_hashes);
            *prev = meta;
            self.release_blocks(&old_blocks, &mut unlinked);
        } else {
            self.entries.insert(hash, meta);
        }
        self.dirty = true;
        unlinked
    }

    /// Updates `last_access_epoch_s` and increments `hit_count` on a cache hit.
    pub fn record_hit(&mut self, hash: PrefixHash, now_s: i64) {
        if let Some(entry) = self.entries.get_mut(&hash) {
            entry.last_access_epoch_s = now_s;
            entry.hit_count = entry.hit_count.saturating_add(1);
            self.dirty = true;
        }
    }

    /// Finds the longest non-expired exact prefix match in RAM.
    #[must_use]
    pub fn find_longest_prefix(
        &self,
        model_fingerprint: &str,
        tokens: &[i32],
        need_logits: bool,
        need_aux: bool,
        min_auxless_len: usize,
        auxless_penalty_tokens: usize,
        now_s: i64,
        ttl_seconds: i64,
    ) -> Option<DiskCheckpointMeta> {
        let total = tokens.len();
        if total == 0 {
            return None;
        }

        let mut best: Option<&DiskCheckpointMeta> = None;
        let mut best_len = 0usize;
        let mut best_score = 0usize;

        for entry in self.entries.values() {
            if entry.model_fingerprint != model_fingerprint {
                continue;
            }
            if is_expired(entry, now_s, ttl_seconds) {
                continue;
            }
            let elen = entry.tokens.len();
            if elen == 0 || elen > total {
                continue;
            }

            let has_complete_aux = entry.has_aux
                && entry.aux_start_pos >= 0
                && (entry.aux_start_pos as u64).saturating_add(u64::from(entry.aux_rows))
                    == u64::from(entry.token_count)
                && entry.aux_rows >= entry.token_count.min(2048);

            if elen == total {
                if need_logits || !entry.has_next_token {
                    continue;
                }
                if need_aux && !has_complete_aux {
                    continue;
                }
            }
            if need_aux && !has_complete_aux && (min_auxless_len == 0 || elen < min_auxless_len) {
                continue;
            }

            let mut score = elen;
            if need_aux
                && !has_complete_aux
                && auxless_penalty_tokens > 0
                && total > elen
                && (total - elen) < auxless_penalty_tokens
            {
                score = elen.saturating_sub(auxless_penalty_tokens);
            }
            if score < best_score || (score == best_score && elen <= best_len) {
                continue;
            }

            if tokens.starts_with(&entry.tokens) {
                best_len = elen;
                best_score = score;
                best = Some(entry);
            }
        }

        best.cloned()
    }

    /// Removes TTL-expired and H-GDSF-evicted checkpoints from memory, decrementing `.blk`
    /// refcounts and returning `(evicted_checkpoints, unreferenced_block_hashes_to_unlink)`.
    pub fn plan_gc(
        &mut self,
        now_s: i64,
        ttl_seconds: i64,
        max_disk_bytes: u64,
        protected_hash: Option<PrefixHash>,
    ) -> (usize, Vec<PrefixHash>) {
        let mut evicted_entries = 0usize;
        let mut unlink_blocks = Vec::new();

        // Phase 1: Sliding TTL expiry (never self-evict a protected newly-written checkpoint).
        let expired: Vec<PrefixHash> = self
            .entries
            .iter()
            .filter(|&(&hash, meta)| {
                protected_hash != Some(hash) && is_expired(meta, now_s, ttl_seconds)
            })
            .map(|(&hash, _)| hash)
            .collect();

        for hash in expired {
            if let Some(meta) = self.entries.remove(&hash) {
                self.release_blocks(&meta.block_hashes, &mut unlink_blocks);
                evicted_entries += 1;
            }
        }

        // Phase 2: Aged H-GDSF eviction until unique physical block bytes fit `max_disk_bytes`.
        while self.total_disk_bytes > max_disk_bytes {
            let Some(victim) = select_eviction_victim(self.entries.iter(), now_s, protected_hash)
            else {
                break;
            };
            if let Some(meta) = self.entries.remove(&victim) {
                self.release_blocks(&meta.block_hashes, &mut unlink_blocks);
                evicted_entries += 1;
            }
        }

        if evicted_entries > 0 {
            self.dirty = true;
        }
        (evicted_entries, unlink_blocks)
    }

    /// Encodes the current index snapshot into `index.bin` v5 bytes in deterministic `PrefixHash` order.
    #[must_use]
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut ordered: Vec<(PrefixHash, &DiskCheckpointMeta)> =
            self.entries.iter().map(|(&h, m)| (h, m)).collect();
        ordered.sort_unstable_by_key(|&(h, _)| h);
        encode_index(ordered.into_iter().map(|(_, m)| m))
    }

    /// Clears the dirty flag after `index.bin` has been durably persisted.
    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }
}
