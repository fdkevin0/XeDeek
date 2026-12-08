//! Generic byte-budgeted host-RAM radix L2 prefix snapshot cache, chunked D2H/H2D
//! staging helpers, and shared L1/paged-KV prefix restore helpers.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, PinnedHostBuffer};

use crate::causal_target::{DevSlice, PrefixRestore};
use crate::kv::paged::PagedKvDevice;
use crate::kv::{RadixPrefixIndex, KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::EngineError;

/// Reusable pinned staging cap for L2 D2H/H2D transfers (`16 MiB`).
pub(crate) const L2_STAGE_CAP_BYTES: usize = 16 * 1024 * 1024;

/// Host-RAM prefix checkpoint stored inside [`RadixSnapshotCache`].
pub(crate) trait L2Snapshot: Clone {
    /// Exact token sequence represented by this snapshot.
    fn tokens(&self) -> &[i32];
    /// Total heap byte footprint charged against the cache budget.
    fn byte_size(&self) -> usize;
    /// Optional greedy next token at the exact prompt boundary.
    fn exact_next_token(&self) -> Option<i32>;
    /// Updates the stored greedy next token.
    fn set_exact_next_token(&mut self, tok: Option<i32>);
    /// Monotonic LRU clock value.
    fn lru_tick(&self) -> u64;
    /// Updates the monotonic LRU clock value.
    fn set_lru_tick(&mut self, tick: u64);
}

/// Byte-budgeted host-RAM radix L2 prefix cache shared across hybrid-state runners
/// (`Qwen3.8-27B` GDN+Full-Attn, `GLM-4.7-Flash` / `DeepSeek-V3` MLA).
pub(crate) struct RadixSnapshotCache<S: L2Snapshot> {
    max_bytes: usize,
    used_bytes: usize,
    radix: Option<RadixPrefixIndex>,
    entries: HashMap<u64, Arc<S>>,
    page_entries: HashMap<usize, Vec<u64>>,
    page_hashes: HashMap<usize, u64>,
    short_entries: Vec<u64>,
    clock: u64,
    next_id: u64,
    hits: u64,
}

impl<S: L2Snapshot> RadixSnapshotCache<S> {
    pub(crate) fn new(l2_cache_mb: usize) -> Result<Self, EngineError> {
        let max_bytes = l2_cache_mb.saturating_mul(1024 * 1024);
        let radix = if max_bytes > 0 {
            let max_pages = (l2_cache_mb * 16).clamp(512, 65_536);
            Some(
                RadixPrefixIndex::new(max_pages)
                    .map_err(|e| EngineError::Runtime(format!("L2 radix init: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self {
            max_bytes,
            used_bytes: 0,
            radix,
            entries: HashMap::new(),
            page_entries: HashMap::new(),
            page_hashes: HashMap::new(),
            short_entries: Vec::new(),
            clock: 0,
            next_id: 1,
            hits: 0,
        })
    }

    #[must_use]
    pub(crate) const fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    #[must_use]
    pub(crate) const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.page_entries.clear();
        self.page_hashes.clear();
        self.short_entries.clear();
        self.used_bytes = 0;
        self.hits = 0;
        if let Some(r) = self.radix.as_mut() {
            if let Ok(fresh) = RadixPrefixIndex::new(r.capacity()) {
                *r = fresh;
            }
        }
    }

    /// Returns `true` if `tokens` is already stored (and bumps its LRU timestamp), upgrading
    /// `exact_next_token` if the caller supplies one and the stored snapshot lacked it.
    pub(crate) fn touch_if_exact(&mut self, tokens: &[i32], exact_next_token: Option<i32>) -> bool {
        let Some(id) = self.find_exact_id(tokens) else {
            return false;
        };
        if let Some(tok) = exact_next_token {
            if let Some(existing) = self
                .entries
                .get(&id)
                .filter(|s| s.exact_next_token().is_none())
            {
                self.clock += 1;
                let mut updated = (**existing).clone();
                updated.set_exact_next_token(Some(tok));
                updated.set_lru_tick(self.clock);
                self.entries.insert(id, Arc::new(updated));
                return true;
            }
        }
        self.touch(id);
        true
    }

    /// Returns `true` when storing a checkpoint of `tokens` (`snap_bytes`) would force evicting
    /// a cached prefix boundary within `<= KV_PAGE_TOKENS` of `tokens.len()`.
    #[must_use]
    pub(crate) fn should_skip_for_nearby_prefix(&self, tokens: &[i32], snap_bytes: usize) -> bool {
        if self.used_bytes.saturating_add(snap_bytes) <= self.max_bytes {
            return false;
        }
        self.entries.values().any(|existing| {
            let etoks = existing.tokens();
            let elen = etoks.len();
            elen < tokens.len()
                && tokens.len() - elen <= KV_PAGE_TOKENS
                && tokens.starts_with(etoks)
        })
    }

    /// Inserts `snap` into the L2 radix store, evicting LRU entries as needed.
    pub(crate) fn insert(&mut self, mut snap: S) -> bool {
        let bytes = snap.byte_size();
        if self.max_bytes == 0
            || snap.tokens().len() < MIN_EXACT_PREFIX_LEN
            || bytes > self.max_bytes
        {
            return false;
        }
        if self.touch_if_exact(snap.tokens(), snap.exact_next_token()) {
            return true;
        }
        if self.should_skip_for_nearby_prefix(snap.tokens(), bytes) {
            return false;
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes && !self.entries.is_empty() {
            self.evict_oldest();
        }
        if self.used_bytes.saturating_add(bytes) > self.max_bytes {
            return false;
        }
        self.clock += 1;
        snap.set_lru_tick(self.clock);
        let id = self.next_id;
        self.next_id += 1;

        if snap.tokens().len() >= KV_PAGE_TOKENS {
            let Some(radix) = self.radix.as_mut() else {
                return false;
            };
            let mut parent_h = 0u64;
            let mut last_page = None;
            for block in snap.tokens().as_chunks::<KV_PAGE_TOKENS>().0 {
                let Ok(ins) = radix.insert_block(parent_h, block) else {
                    return false;
                };
                if let Some(&prev_h) = self.page_hashes.get(&ins.l2_page_id) {
                    if prev_h != ins.self_hash {
                        self.page_entries.remove(&ins.l2_page_id);
                    }
                }
                self.page_hashes.insert(ins.l2_page_id, ins.self_hash);
                parent_h = ins.self_hash;
                last_page = Some(ins.l2_page_id);
            }
            if let Some(lp) = last_page {
                self.page_entries.entry(lp).or_default().push(id);
            }
        } else {
            self.short_entries.push(id);
        }

        self.used_bytes += bytes;
        self.entries.insert(id, Arc::new(snap));
        true
    }

    /// Finds the longest cached snapshot up to `max_restore_tokens` matching `prompt_ids`.
    pub(crate) fn match_longest(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Option<Arc<S>> {
        let cap = max_restore_tokens.min(prompt_ids.len());
        let max_len = if need_logits {
            cap.min(prompt_ids.len().saturating_sub(1))
        } else {
            cap
        };
        if max_len < MIN_EXACT_PREFIX_LEN || self.entries.is_empty() {
            return None;
        }
        let is_usable = |s: &S| -> bool {
            let etoks = s.tokens();
            let elen = etoks.len();
            if elen > max_len || !prompt_ids.starts_with(etoks) {
                return false;
            }
            if elen == prompt_ids.len() && (need_logits || s.exact_next_token().is_none()) {
                return false;
            }
            true
        };
        let mut best: Option<(u64, Arc<S>)> = None;
        if let Some(radix) = self.radix.as_mut() {
            let matched = radix.match_prefix(&prompt_ids[..max_len]);
            for &page_id in matched.l2_page_ids.iter().rev() {
                if let Some(ids) = self.page_entries.get(&page_id) {
                    for &id in ids {
                        if let Some(snap) = self.entries.get(&id).filter(|s| is_usable(s)) {
                            if best
                                .as_ref()
                                .is_none_or(|(_, b)| snap.tokens().len() > b.tokens().len())
                            {
                                best = Some((id, Arc::clone(snap)));
                            }
                        }
                    }
                }
                if best.is_some() {
                    break;
                }
            }
        }
        if best.is_none() {
            for &id in &self.short_entries {
                if let Some(snap) = self.entries.get(&id).filter(|s| is_usable(s)) {
                    if best
                        .as_ref()
                        .is_none_or(|(_, b)| snap.tokens().len() > b.tokens().len())
                    {
                        best = Some((id, Arc::clone(snap)));
                    }
                }
            }
        }
        if let Some((id, snap)) = best {
            self.touch(id);
            self.hits += 1;
            Some(snap)
        } else {
            None
        }
    }

    fn find_exact_id(&mut self, tokens: &[i32]) -> Option<u64> {
        if tokens.len() >= KV_PAGE_TOKENS {
            let radix = self.radix.as_mut()?;
            let matched = radix.match_prefix(tokens);
            let last_page = *matched.l2_page_ids.last()?;
            self.page_entries
                .get(&last_page)?
                .iter()
                .copied()
                .find(|id| self.entries.get(id).is_some_and(|s| s.tokens() == tokens))
        } else {
            self.short_entries
                .iter()
                .copied()
                .find(|id| self.entries.get(id).is_some_and(|s| s.tokens() == tokens))
        }
    }

    fn touch(&mut self, id: u64) {
        self.clock += 1;
        if let Some(existing) = self.entries.get(&id) {
            let mut updated = (**existing).clone();
            updated.set_lru_tick(self.clock);
            self.entries.insert(id, Arc::new(updated));
        }
    }

    fn evict_oldest(&mut self) {
        let Some((&victim_id, _)) = self.entries.iter().min_by_key(|(_, s)| s.lru_tick()) else {
            return;
        };
        if let Some(victim) = self.entries.remove(&victim_id) {
            self.used_bytes = self.used_bytes.saturating_sub(victim.byte_size());
            self.short_entries.retain(|&id| id != victim_id);
            self.page_entries.retain(|_, ids| {
                ids.retain(|&id| id != victim_id);
                !ids.is_empty()
            });
        }
    }
}

/// Computes the longest common prefix length of `cached_tokens` and `prompt_ids`, capped below
/// `prompt_ids.len()` so at least the final token is always evaluated for logits.
#[must_use]
pub(crate) fn l1_lcp_prefix_len(
    cached_tokens: &[i32],
    prompt_ids: &[i32],
    max_restore_tokens: usize,
) -> usize {
    let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
    if cap == 0 || cached_tokens.is_empty() {
        return 0;
    }
    cached_tokens
        .iter()
        .zip(prompt_ids.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(cap)
}

/// Restores matching 64-token L2 pages from `kv` into `slot`.
pub(crate) fn restore_paged_kv_l2_slot(
    kv: &mut PagedKvDevice,
    list: &mut ImmediateList,
    slot: usize,
    prompt_ids: &[i32],
    max_restore_tokens: usize,
) -> Result<PrefixRestore, EngineError> {
    let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
    let l2_ids = kv.match_l2_prefix(prompt_ids, cap);
    if l2_ids.is_empty() {
        return Ok(PrefixRestore::default());
    }
    let t0 = Instant::now();
    let cached_tokens = kv.restore_l2_pages_slot(slot, list, &l2_ids)?;
    Ok(PrefixRestore {
        cache_tier: 2,
        cached_tokens,
        restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
        exact_next_token: None,
    })
}

/// Copies a full [`DeviceBuffer`] to host RAM in `stage.len()`-bounded chunks.
pub(crate) fn copy_dev_to_host_chunked(
    list: &mut ImmediateList,
    src: &DeviceBuffer,
    stage: &mut PinnedHostBuffer,
) -> Result<Vec<u8>, EngineError> {
    let total = src.len();
    let mut out = vec![0u8; total];
    let chunk_cap = stage.len().max(1);
    let mut off = 0usize;
    while off < total {
        let len = (total - off).min(chunk_cap);
        list.copy_d2h_at(stage, 0, src, off, len, None, &[])?;
        list.synchronize()?;
        out[off..off + len].copy_from_slice(&stage.as_bytes()[..len]);
        off += len;
    }
    Ok(out)
}

/// Restores a full [`DeviceBuffer`] from host RAM in `stage.len()`-bounded chunks.
pub(crate) fn copy_host_to_dev_chunked(
    list: &mut ImmediateList,
    dst: &mut DeviceBuffer,
    stage: &mut PinnedHostBuffer,
    src: &[u8],
) -> Result<(), EngineError> {
    if dst.len() != src.len() {
        return Err(EngineError::Runtime(format!(
            "L2 state restore size mismatch: host={} device={}",
            src.len(),
            dst.len()
        )));
    }
    let total = src.len();
    let chunk_cap = stage.len().max(1);
    let mut off = 0usize;
    while off < total {
        let len = (total - off).min(chunk_cap);
        stage.as_bytes_mut()[..len].copy_from_slice(&src[off..off + len]);
        list.copy_h2d_at(dst, off, stage, 0, len, None, &[])?;
        list.synchronize()?;
        off += len;
    }
    Ok(())
}

/// Copies `slice[0..total_bytes]` from a [`DeviceArena`] to `dst` using chunked pinned staging.
pub(crate) fn copy_dev_slice_d2h_chunked(
    arena: &DeviceArena,
    list: &mut ImmediateList,
    slice: DevSlice,
    total_bytes: usize,
    stage: &mut PinnedHostBuffer,
    dst: &mut Vec<u8>,
) -> Result<(), EngineError> {
    let cap = stage.as_bytes().len().max(1);
    let mut off = 0usize;
    while off < total_bytes {
        let n = (total_bytes - off).min(cap);
        slice
            .offset_bytes(off)
            .copy_d2h(arena, list, stage, 0, n, None, &[])?;
        list.synchronize()?;
        dst.extend_from_slice(&stage.as_bytes()[..n]);
        off += n;
    }
    Ok(())
}

/// Copies `src` into `slice` inside a [`DeviceArena`] using chunked pinned staging.
pub(crate) fn copy_dev_slice_h2d_chunked(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    slice: DevSlice,
    src: &[u8],
    stage: &mut PinnedHostBuffer,
) -> Result<(), EngineError> {
    let cap = stage.as_bytes().len().max(1);
    let mut off = 0usize;
    while off < src.len() {
        let n = (src.len() - off).min(cap);
        stage.as_bytes_mut()[..n].copy_from_slice(&src[off..off + n]);
        slice
            .offset_bytes(off)
            .copy_h2d(arena, list, stage, 0, n, None, &[])?;
        list.synchronize()?;
        off += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone)]
    struct TestSnap {
        tokens: Vec<i32>,
        payload: Vec<u8>,
        exact_next_token: Option<i32>,
        lru_tick: u64,
    }

    impl L2Snapshot for TestSnap {
        fn tokens(&self) -> &[i32] {
            &self.tokens
        }
        fn byte_size(&self) -> usize {
            self.payload.len() + self.tokens.len() * 4
        }
        fn exact_next_token(&self) -> Option<i32> {
            self.exact_next_token
        }
        fn set_exact_next_token(&mut self, tok: Option<i32>) {
            self.exact_next_token = tok;
        }
        fn lru_tick(&self) -> u64 {
            self.lru_tick
        }
        fn set_lru_tick(&mut self, tick: u64) {
            self.lru_tick = tick;
        }
    }

    fn mk_snap(tokens: Vec<i32>, payload_bytes: usize, tag: u8, exact: Option<i32>) -> TestSnap {
        TestSnap {
            tokens,
            payload: vec![tag; payload_bytes],
            exact_next_token: exact,
            lru_tick: 0,
        }
    }

    #[test]
    fn radix_prefix_match_restores_non_page_aligned_turn_boundary() {
        let mut cache = RadixSnapshotCache::new(4).expect("init 4 MiB cache");
        assert!(cache.enabled());

        let sys_32: Vec<i32> = (100..132).collect();
        let turn_142: Vec<i32> = (100..242).collect();
        let mut full_150 = turn_142.clone();
        full_150.extend(900..908);

        assert!(cache.insert(mk_snap(sys_32.clone(), 16 * 1024, 1, None)));
        assert!(cache.insert(mk_snap(turn_142.clone(), 64 * 1024, 2, None)));
        assert!(cache.insert(mk_snap(full_150.clone(), 64 * 1024, 3, Some(42))));
        assert_eq!(cache.entries.len(), 3);

        let mut turn2 = turn_142.clone();
        turn2.extend(500..540);
        let hit = cache
            .match_longest(&turn2, turn2.len(), false)
            .expect("should hit turn_142 boundary");
        assert_eq!(hit.tokens, turn_142);
        assert_eq!(hit.payload[0], 2);
        assert_eq!(cache.hits, 1);

        let exact_hit = cache
            .match_longest(&full_150, full_150.len(), false)
            .expect("should hit exact full_150");
        assert_eq!(exact_hit.tokens, full_150);
        assert_eq!(exact_hit.exact_next_token, Some(42));

        let logits_hit = cache
            .match_longest(&full_150, full_150.len(), true)
            .expect("falls back to turn_142 when logits needed");
        assert_eq!(logits_hit.tokens, turn_142);

        let mut other_user = sys_32.clone();
        other_user.extend(700..740);
        let sys_hit = cache
            .match_longest(&other_user, other_user.len(), false)
            .expect("should hit sys_32 short entry");
        assert_eq!(sys_hit.tokens, sys_32);
        assert_eq!(cache.hits, 4);

        let cap_hit = cache
            .match_longest(&turn_142, turn_142.len(), false)
            .expect("falls back to sys_32 when exact entry has no next_token");
        assert_eq!(cap_hit.tokens, sys_32);
    }

    #[test]
    fn tight_budget_preserves_nearby_turn_boundary_over_tail_eviction() {
        let mut cache = RadixSnapshotCache::new(1).expect("init 1 MiB cache");
        let turn_142: Vec<i32> = (1..143).collect();
        let mut full_148 = turn_142.clone();
        full_148.extend(900..906);

        assert!(cache.insert(mk_snap(turn_142.clone(), 768 * 1024, 7, None)));
        assert!(!cache.insert(mk_snap(full_148, 768 * 1024, 8, Some(99))));
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.used_bytes <= cache.max_bytes());

        let mut turn2 = turn_142.clone();
        turn2.extend(500..520);
        let hit = cache
            .match_longest(&turn2, turn2.len(), false)
            .expect("turn_142 preserved");
        assert_eq!(hit.tokens, turn_142);

        cache.clear();
        assert_eq!(cache.entries.len(), 0);
        assert_eq!(cache.used_bytes, 0);
    }

    #[test]
    fn dflash2_fast_end_checkpoint_hits_on_turn2_even_with_sys_prefix() {
        let mut cache = RadixSnapshotCache::new(16).expect("init 16 MiB cache");
        let sys_26: Vec<i32> = (10..36).collect();
        let fast_end_192: Vec<i32> = (10..202).collect();
        let full_256: Vec<i32> = (10..266).collect();

        assert!(cache.insert(mk_snap(sys_26, 64 * 1024, 1, None)));
        assert!(cache.insert(mk_snap(fast_end_192.clone(), 512 * 1024, 2, None)));
        assert!(cache.insert(mk_snap(full_256, 512 * 1024, 3, Some(77))));

        let mut turn2 = fast_end_192.clone();
        turn2.extend(500..608);
        let hit = cache
            .match_longest(&turn2, turn2.len() - 64, false)
            .expect("should hit fast_end_192");
        assert_eq!(hit.tokens, fast_end_192);
    }
}
