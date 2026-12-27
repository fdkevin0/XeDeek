//! In-memory L2 NVMe prefix index state, content-addressed block refcounting, longest-prefix
//! matching, and GC planning.

use crate::kv::nvme::format::{
    encode_index, spans_match_prefix, DiskCheckpointMeta, PoolBlockKind, PrefixHash,
};
use crate::kv::nvme::hgdsf::{is_expired, select_eviction_victim};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use xedeek_runtime::api::MultimodalSpanKey;

#[derive(Debug, Clone, Copy)]
struct BlockRef {
    refcount: u32,
    disk_bytes: u64,
    kind: PoolBlockKind,
}

/// Pure in-memory L2 NVMe index tracking cached checkpoints and refcounted unique `.blk`/`.box` files.
#[derive(Debug, Default)]
pub struct NvmeIndex {
    entries: HashMap<PrefixHash, DiskCheckpointMeta>,
    block_refs: HashMap<PrefixHash, BlockRef>,
    total_disk_bytes: u64,
    generation: u64,
    persisted_generation: u64,
    next_checkpoint_gen: u64,
}

impl NvmeIndex {
    /// Creates an empty index.
    pub fn new() -> Self {
        Self::default()
    }
    /// Number of indexed prefix checkpoints.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    /// Returns `true` if no checkpoints are indexed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Number of unique physical `.blk` blocks currently referenced in the block pool.
    pub fn unique_blocks(&self) -> usize {
        self.block_refs.len()
    }
    /// Total physical SSD bytes accounted for by all unique live `.blk` files.
    pub const fn total_disk_bytes(&self) -> u64 {
        self.total_disk_bytes
    }
    /// Whether in-memory metadata (such as hit counts) has unpersisted edits.
    pub const fn is_dirty(&self) -> bool {
        self.generation != self.persisted_generation
    }
    /// Returns `true` if `block_hash` is already persisted and live in the content-addressed pool.
    pub fn has_block(&self, block_hash: PrefixHash) -> bool {
        self.block_refs.contains_key(&block_hash)
    }
    /// Returns the live `(kind, disk_bytes)` of `block_hash` if present in the pool.
    pub fn block_info(&self, block_hash: PrefixHash) -> Option<(PoolBlockKind, u64)> {
        self.block_refs
            .get(&block_hash)
            .map(|r| (r.kind, r.disk_bytes))
    }
    /// Allocates the next strictly increasing checkpoint generation ID (`>= 1`).
    pub fn alloc_checkpoint_gen(&mut self) -> u64 {
        self.next_checkpoint_gen = self.next_checkpoint_gen.saturating_add(1).max(1);
        self.next_checkpoint_gen
    }
    /// Looks up a checkpoint by its exact [`PrefixHash`].
    pub fn get(&self, hash: PrefixHash) -> Option<&DiskCheckpointMeta> {
        self.entries.get(&hash)
    }

    pub(super) fn mark_changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Returns the generation and bytes to publish together, skipping unchanged snapshots.
    pub fn dirty_snapshot(&self) -> Option<(u64, Vec<u8>)> {
        self.is_dirty()
            .then(|| (self.generation, self.encode_snapshot()))
    }

    /// Acknowledges only the snapshot written to disk. Hits during publication stay dirty.
    pub fn mark_persisted(&mut self, generation: u64) {
        if self.generation == generation {
            self.persisted_generation = generation;
        }
    }

    fn retain_typed_blocks(&mut self, blocks: &[(PrefixHash, PoolBlockKind, u64)]) {
        for &(bh, kind, disk_bytes) in blocks {
            match self.block_refs.entry(bh) {
                Entry::Occupied(mut e) => e.get_mut().refcount = e.get().refcount.saturating_add(1),
                Entry::Vacant(e) => {
                    e.insert(BlockRef {
                        refcount: 1,
                        disk_bytes,
                        kind,
                    });
                    self.total_disk_bytes = self.total_disk_bytes.saturating_add(disk_bytes);
                }
            }
        }
    }

    fn release_blocks(
        &mut self,
        hashes: impl IntoIterator<Item = PrefixHash>,
        unlinked: &mut Vec<(PrefixHash, PoolBlockKind)>,
    ) {
        for bh in hashes {
            if let Entry::Occupied(mut e) = self.block_refs.entry(bh) {
                e.get_mut().refcount = e.get().refcount.saturating_sub(1);
                if e.get().refcount == 0 {
                    let removed = e.remove();
                    self.total_disk_bytes =
                        self.total_disk_bytes.saturating_sub(removed.disk_bytes);
                    unlinked.push((bh, removed.kind));
                }
            }
        }
    }

    fn release_meta_blocks(
        &mut self,
        meta: &DiskCheckpointMeta,
        unlinked: &mut Vec<(PrefixHash, PoolBlockKind)>,
    ) {
        let all = meta
            .block_hashes
            .iter()
            .chain(&meta.box_block_hashes)
            .chain(&meta.cold_kv_block_hashes)
            .copied();
        self.release_blocks(all, unlinked);
    }

    fn evict_entry(
        &mut self,
        hash: PrefixHash,
        unlink: &mut Vec<(PrefixHash, PoolBlockKind)>,
    ) -> usize {
        usize::from(self.entries.remove(&hash).is_some_and(|meta| {
            self.release_meta_blocks(&meta, unlink);
            true
        }))
    }

    /// Inserts a validated checkpoint during startup load and retains its `.blk`/`.box` refcounts.
    pub fn insert_loaded(
        &mut self,
        hash: PrefixHash,
        meta: DiskCheckpointMeta,
        blocks: &[(PrefixHash, PoolBlockKind, u64)],
    ) {
        self.next_checkpoint_gen = self.next_checkpoint_gen.max(meta.checkpoint_gen);
        self.retain_typed_blocks(blocks);
        if let Some(prev) = self.entries.insert(hash, meta) {
            self.release_meta_blocks(&prev, &mut Vec::new());
            self.mark_changed();
        }
    }

    /// Upserts a newly written checkpoint and returns unreferenced `(hash, kind)` blocks (`refcount == 0`).
    pub fn upsert_written(
        &mut self,
        hash: PrefixHash,
        mut meta: DiskCheckpointMeta,
        blocks: &[(PrefixHash, PoolBlockKind, u64)],
    ) -> Vec<(PrefixHash, PoolBlockKind)> {
        meta.hash = Some(hash);
        if meta.checkpoint_gen == 0 {
            meta.checkpoint_gen = self.alloc_checkpoint_gen();
        } else {
            self.next_checkpoint_gen = self.next_checkpoint_gen.max(meta.checkpoint_gen);
        }
        let mut unlinked = Vec::new();
        self.retain_typed_blocks(blocks);
        if let Some(prev) = self.entries.get_mut(&hash) {
            if prev.created_epoch_s > 0 {
                meta.created_epoch_s = prev.created_epoch_s;
            }
            meta.hit_count = meta.hit_count.max(prev.hit_count);
            if meta.hot_expert_sketch.is_empty() {
                meta.hot_expert_sketch = core::mem::take(&mut prev.hot_expert_sketch);
            }
            let old = core::mem::replace(prev, meta);
            self.release_meta_blocks(&old, &mut unlinked);
        } else {
            self.entries.insert(hash, meta);
        }
        self.mark_changed();
        unlinked
    }

    /// Updates `last_access_epoch_s` and increments `hit_count` on a cache hit.
    pub fn record_hit(&mut self, hash: PrefixHash, now_s: i64) {
        if let Some(e) = self.entries.get_mut(&hash) {
            e.last_access_epoch_s = now_s;
            e.hit_count = e.hit_count.saturating_add(1);
            self.mark_changed();
        }
    }

    /// Finds the longest non-expired exact prefix match in RAM.
    #[expect(
        clippy::too_many_arguments,
        reason = "public prefix index lookup API forwarding query criteria"
    )]
    pub fn find_longest_prefix(
        &self,
        model_fingerprint: &str,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        need_aux: bool,
        min_auxless_len: usize,
        auxless_penalty_tokens: usize,
        now_s: i64,
        ttl_seconds: i64,
    ) -> Option<DiskCheckpointMeta> {
        if tokens.is_empty() {
            return None;
        }
        let q = PrefixQuery {
            fp: model_fingerprint,
            tokens,
            spans,
            need_logits,
            need_aux,
            min_auxless_len,
            auxless_penalty_tokens,
            now_s,
            ttl_seconds,
        };
        let mut best: Option<((usize, usize), &DiskCheckpointMeta)> = None;
        for e in self.entries.values() {
            let Some(key) = score_prefix_candidate(e, &q) else {
                continue;
            };
            if best.is_none_or(|(bk, _)| key > bk) && tokens.starts_with(&e.tokens) {
                best = Some((key, e));
            }
        }
        best.map(|(_, e)| e.clone())
    }

    /// Removes TTL-expired and H-GDSF-evicted checkpoints, skipping `protected_hash`,
    /// `pinned_root`, and any hash in `mounted`, returning `(evicted, blocks_to_unlink)`.
    pub fn plan_gc(
        &mut self,
        now_s: i64,
        ttl_seconds: i64,
        max_disk_bytes: u64,
        protected_hash: Option<PrefixHash>,
        pinned_root: Option<PrefixHash>,
        mounted: &HashSet<PrefixHash>,
    ) -> (usize, Vec<(PrefixHash, PoolBlockKind)>) {
        let (mut evicted, mut unlink) = (0usize, Vec::new());
        let is_protected = |h: PrefixHash| {
            protected_hash == Some(h) || pinned_root == Some(h) || mounted.contains(&h)
        };
        let expired: Vec<_> = self
            .entries
            .iter()
            .filter(|&(&h, m)| !is_protected(h) && is_expired(m, now_s, ttl_seconds))
            .map(|(&h, _)| h)
            .collect();
        for hash in expired {
            evicted += self.evict_entry(hash, &mut unlink);
        }
        while self.total_disk_bytes > max_disk_bytes {
            let candidates = self
                .entries
                .iter()
                .filter(|&(&h, _)| pinned_root != Some(h) && !mounted.contains(&h));
            let Some(victim) = select_eviction_victim(candidates, now_s, protected_hash) else {
                break;
            };
            evicted += self.evict_entry(victim, &mut unlink);
        }
        if evicted > 0 {
            self.mark_changed();
        }
        (evicted, unlink)
    }

    /// Encodes the current index snapshot into `index.bin` v7 bytes in deterministic `PrefixHash` order.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut ordered: Vec<_> = self.entries.iter().map(|(&h, m)| (h, m)).collect();
        ordered.sort_unstable_by_key(|&(h, _)| h);
        encode_index(ordered.into_iter().map(|(_, m)| m))
    }
}

/// Query parameters shared by [`NvmeIndex`] and pending write-queue lookup.
pub(crate) struct PrefixQuery<'a> {
    pub(crate) fp: &'a str,
    pub(crate) tokens: &'a [i32],
    pub(crate) spans: &'a [MultimodalSpanKey],
    pub(crate) need_logits: bool,
    pub(crate) need_aux: bool,
    pub(crate) min_auxless_len: usize,
    pub(crate) auxless_penalty_tokens: usize,
    pub(crate) now_s: i64,
    pub(crate) ttl_seconds: i64,
}

/// Evaluates whether `e` is a valid non-expired prefix candidate for `q`, returning its
/// ranking key `(effective_len, exact_len)` before checking `q.tokens.starts_with(&e.tokens)`.
pub(crate) fn score_prefix_candidate(
    e: &DiskCheckpointMeta,
    q: &PrefixQuery<'_>,
) -> Option<(usize, usize)> {
    let total = q.tokens.len();
    let elen = e.tokens.len();
    if e.model_fingerprint != q.fp
        || is_expired(e, q.now_s, q.ttl_seconds)
        || elen == 0
        || elen > total
        || !spans_match_prefix(q.spans, elen, &e.multimodal_spans)
    {
        return None;
    }
    let aux_end = (e.aux_start_pos as u64).saturating_add(u64::from(e.aux_rows));
    let aux_ok = e.has_aux
        && e.aux_start_pos >= 0
        && aux_end == u64::from(e.token_count)
        && e.aux_rows >= e.token_count.min(2048);
    if elen == total && (q.need_logits || !e.has_next_token || (q.need_aux && !aux_ok)) {
        return None;
    }
    if q.need_aux && !aux_ok && (q.min_auxless_len == 0 || elen < q.min_auxless_len) {
        return None;
    }
    let pen = q.auxless_penalty_tokens;
    let penalized = q.need_aux && !aux_ok && pen > 0 && total > elen && (total - elen) < pen;
    Some((elen.saturating_sub(usize::from(penalized) * pen), elen))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::nvme::decode_index;

    #[test]
    fn hit_between_snapshot_and_publication_remains_dirty() {
        let mut idx = NvmeIndex::new();
        let hash = PrefixHash::compute("fp", &[1]);
        idx.upsert_written(hash, DiskCheckpointMeta::new("fp", vec![1], 0), &[]);
        let (first, _) = idx.dirty_snapshot().unwrap();
        idx.record_hit(hash, 42);
        idx.mark_persisted(first);

        let (next, bytes) = idx.dirty_snapshot().unwrap();
        let hit = &decode_index(&bytes).unwrap()[0];
        assert_eq!((hit.hit_count, hit.last_access_epoch_s), (2, 42));
        idx.mark_persisted(next);
        assert!(idx.dirty_snapshot().is_none());
    }
}
