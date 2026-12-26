//! Process-local bounded LRU cache for CPU-encoded [`VisionEmbedding`] payloads.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::vision::encoder::VisionEmbedding;

/// Default maximum resident FP16 embedding bytes (`256 MiB`).
pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum resident cached visual embeddings.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 256;

/// Collision-proof key scoping a cached visual embedding to image bytes, model ID, and
/// active [`VisionConfig`](crate::vision::VisionConfig) preprocessing/architecture settings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisionCacheKey {
    /// 128-bit XXH3 content hash of the raw encoded image bytes (`ImageHeaderMeta::content_hash`).
    pub content_hash: [u8; 16],
    /// Logical model identifier served by the session.
    pub model_id: Arc<str>,
    /// Deterministic fingerprint of [`VisionConfig::fingerprint`](crate::vision::VisionConfig::fingerprint).
    pub vision_config_fingerprint: u64,
}

/// Point-in-time observability snapshot of [`VisionEmbeddingCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VisionCacheStats {
    /// Total cache hits served without re-running CPU ViT.
    pub hits: u64,
    /// Total cache misses requiring CPU ViT encoding.
    pub misses: u64,
    /// Total resident entries evicted to satisfy byte or entry limits.
    pub evictions: u64,
    /// Current number of resident cached embeddings.
    pub entries: usize,
    /// Current resident embedding buffer bytes.
    pub current_bytes: usize,
    /// Configured maximum resident bytes.
    pub max_bytes: usize,
    /// Configured maximum resident entries.
    pub max_entries: usize,
}

#[derive(Debug)]
struct CacheEntry {
    value: Arc<VisionEmbedding>,
    bytes: usize,
    generation: u64,
}

#[derive(Debug, Default)]
struct CacheInner {
    map: HashMap<VisionCacheKey, CacheEntry>,
    order: VecDeque<(VisionCacheKey, u64)>,
    current_bytes: usize,
    next_generation: u64,
}

impl CacheInner {
    fn next_gen(&mut self) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1);
        self.next_generation
    }

    fn maybe_compact(&mut self) {
        let threshold = self.map.len().saturating_mul(4).saturating_add(64);
        if self.order.len() <= threshold {
            return;
        }
        self.order.retain(|(key, gen_tok)| {
            self.map
                .get(key)
                .is_some_and(|entry| entry.generation == *gen_tok)
        });
    }

    fn get(&mut self, key: &VisionCacheKey) -> Option<Arc<VisionEmbedding>> {
        let gen_tok = self.next_gen();
        let value = self.map.get_mut(key).map(|entry| {
            entry.generation = gen_tok;
            Arc::clone(&entry.value)
        });
        if value.is_some() {
            self.order.push_back((key.clone(), gen_tok));
            self.maybe_compact();
        }
        value
    }

    fn insert(
        &mut self,
        key: VisionCacheKey,
        value: Arc<VisionEmbedding>,
        bytes: usize,
        max_bytes: usize,
        max_entries: usize,
    ) -> u64 {
        let gen_tok = self.next_gen();
        if let Some(existing) = self.map.get_mut(&key) {
            let prev_bytes = existing.bytes;
            existing.value = value;
            existing.bytes = bytes;
            existing.generation = gen_tok;
            self.current_bytes = self
                .current_bytes
                .saturating_sub(prev_bytes)
                .saturating_add(bytes);
            self.order.push_back((key, gen_tok));
        } else {
            self.map.insert(
                key.clone(),
                CacheEntry {
                    value,
                    bytes,
                    generation: gen_tok,
                },
            );
            self.current_bytes = self.current_bytes.saturating_add(bytes);
            self.order.push_back((key, gen_tok));
        }

        let mut evicted = 0u64;
        while self.current_bytes > max_bytes || self.map.len() > max_entries {
            let Some((old_key, old_gen)) = self.order.pop_front() else {
                break;
            };
            let is_live = self
                .map
                .get(&old_key)
                .is_some_and(|entry| entry.generation == old_gen);
            if is_live {
                if let Some(removed) = self.map.remove(&old_key) {
                    self.current_bytes = self.current_bytes.saturating_sub(removed.bytes);
                    evicted += 1;
                }
            }
        }
        self.maybe_compact();
        evicted
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.current_bytes = 0;
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn current_bytes(&self) -> usize {
        self.current_bytes
    }
}

/// Process-local, dual-bounded (`max_bytes` + `max_entries`) safe-Rust LRU cache storing
/// zero-copy `Arc<VisionEmbedding>` values.
///
/// Uses a single unpoisoned [`Mutex`] around an amortized $O(1)$ generation-stamped LRU queue
/// plus lock-free atomic hit/miss/eviction counters.
#[derive(Debug)]
pub struct VisionEmbeddingCache {
    max_bytes: usize,
    max_entries: usize,
    inner: Mutex<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl Default for VisionEmbeddingCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_VISION_CACHE_MAX_BYTES,
            DEFAULT_VISION_CACHE_MAX_ENTRIES,
        )
    }
}

impl VisionEmbeddingCache {
    /// Creates an empty [`VisionEmbeddingCache`] bounded by `max_bytes` and `max_entries`.
    #[must_use]
    pub fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries,
            inner: Mutex::new(CacheInner::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    fn lock_inner(&self) -> MutexGuard<'_, CacheInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Looks up `key`, promoting it to most-recently-used on hit and updating hit/miss counters.
    #[must_use]
    pub fn get(&self, key: &VisionCacheKey) -> Option<Arc<VisionEmbedding>> {
        let hit = self.lock_inner().get(key);
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Inserts `value` under `key`, evicting least-recently-used entries until both `max_bytes`
    /// and `max_entries` hold.
    ///
    /// Returns `false` without mutating or evicting resident entries if `max_entries == 0` or
    /// `value.approx_bytes() > max_bytes`.
    pub fn insert(&self, key: VisionCacheKey, value: Arc<VisionEmbedding>) -> bool {
        let bytes = value.approx_bytes();
        if self.max_entries == 0 || bytes > self.max_bytes {
            return false;
        }
        let evicted = self
            .lock_inner()
            .insert(key, value, bytes, self.max_bytes, self.max_entries);
        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }
        true
    }

    /// Removes all resident entries while preserving cumulative hit/miss/eviction counters.
    pub fn clear(&self) {
        self.lock_inner().clear();
    }

    /// Current number of resident entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock_inner().len()
    }

    /// Returns `true` if no entries are currently resident.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current resident FP16 embedding bytes.
    #[must_use]
    pub fn current_bytes(&self) -> usize {
        self.lock_inner().current_bytes()
    }

    /// Returns a point-in-time [`VisionCacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> VisionCacheStats {
        let inner = self.lock_inner();
        VisionCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            entries: inner.len(),
            current_bytes: inner.current_bytes(),
            max_bytes: self.max_bytes,
            max_entries: self.max_entries,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use crate::vision::VisionConfig;

    use super::*;

    fn make_key(tag: u8, model: &str, fp: u64) -> VisionCacheKey {
        VisionCacheKey {
            content_hash: [tag; 16],
            model_id: Arc::from(model),
            vision_config_fingerprint: fp,
        }
    }

    fn make_embedding(num_u16: usize, fill: u16) -> Arc<VisionEmbedding> {
        Arc::new(VisionEmbedding {
            embeddings_f16: Arc::from(vec![fill; num_u16]),
            num_tokens: num_u16.max(1),
            grid_thw: [1, 2, 2],
            encode_ms: 1.5,
        })
    }

    fn run_concurrent_cache_workload(
        cache: &Arc<VisionEmbeddingCache>,
        num_threads: usize,
        iters_per_thread: usize,
        key_space: usize,
    ) -> (u64, u64) {
        let barrier = Arc::new(Barrier::new(num_threads));
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let c = Arc::clone(cache);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let mut local_hits = 0u64;
                let mut local_misses = 0u64;
                b.wait();
                for step in 0..iters_per_thread {
                    let tag = ((tid * 7 + step) % key_space) as u8;
                    let key = make_key(tag, "qwen4-vl", 42);
                    if c.get(&key).is_some() {
                        local_hits += 1;
                    } else {
                        local_misses += 1;
                        let emb = make_embedding(8, u16::from(tag));
                        let _ = c.insert(key, emb);
                    }
                }
                (local_hits, local_misses)
            }));
        }
        handles
            .into_iter()
            .fold((0u64, 0u64), |(h_acc, m_acc), handle| {
                let (h, m) = handle.join().expect("worker thread must not panic");
                (h_acc + h, m_acc + m)
            })
    }

    #[test]
    fn byte_cap_lru_eviction_hit_promotion_and_reinsert_accounting() {
        // Each 8-u16 embedding occupies 16 bytes; cap of 32 bytes holds at most 2 entries.
        let cache = VisionEmbeddingCache::new(32, 16);
        let k_a = make_key(1, "m1", 10);
        let k_b = make_key(2, "m1", 10);
        let k_c = make_key(3, "m1", 10);
        let emb_a = make_embedding(8, 0x1111);
        let emb_b = make_embedding(8, 0x2222);
        let emb_c = make_embedding(8, 0x3333);

        assert!(cache.insert(k_a.clone(), Arc::clone(&emb_a)));
        assert!(cache.insert(k_b.clone(), Arc::clone(&emb_b)));
        assert_eq!((cache.len(), cache.current_bytes()), (2, 32));

        // Hit A to promote it ahead of B.
        let hit_a = cache.get(&k_a).expect("A must hit");
        assert!(Arc::ptr_eq(&hit_a, &emb_a));

        // Inserting C (16 B) exceeds 32 B and must evict LRU entry B while retaining A.
        assert!(cache.insert(k_c.clone(), Arc::clone(&emb_c)));
        assert!(cache.get(&k_b).is_none());
        assert!(cache.get(&k_a).is_some());
        assert!(cache.get(&k_c).is_some());
        assert_eq!(cache.stats().evictions, 1);

        // Re-inserting existing key A with larger payload (24 B) adjusts bytes before evicting C.
        let emb_a_large = make_embedding(12, 0x4444);
        assert!(cache.insert(k_a.clone(), Arc::clone(&emb_a_large)));
        assert_eq!((cache.len(), cache.current_bytes()), (1, 24));
        assert!(cache.get(&k_c).is_none());
        assert!(Arc::ptr_eq(
            &cache.get(&k_a).expect("updated A must remain"),
            &emb_a_large
        ));
        assert_eq!(cache.stats().evictions, 2);
    }

    #[test]
    fn entry_cap_eviction_and_zero_capacity_bypass() {
        let cache = VisionEmbeddingCache::new(4096, 2);
        let k1 = make_key(1, "m1", 1);
        let k2 = make_key(2, "m1", 1);
        let k3 = make_key(3, "m1", 1);

        assert!(cache.insert(k1.clone(), make_embedding(4, 1)));
        assert!(cache.insert(k2.clone(), make_embedding(4, 2)));
        assert!(cache.insert(k3.clone(), make_embedding(4, 3)));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());
        assert!(cache.get(&k3).is_some());

        let disabled = VisionEmbeddingCache::new(4096, 0);
        assert!(!disabled.insert(k1.clone(), make_embedding(4, 1)));
        assert!(disabled.is_empty());
        assert_eq!(disabled.stats().evictions, 0);
    }

    #[test]
    fn oversized_entry_bypasses_without_evicting_resident_entries() {
        let cache = VisionEmbeddingCache::new(32, 8);
        let k_small = make_key(1, "m1", 7);
        let k_huge = make_key(2, "m1", 7);
        let emb_small = make_embedding(8, 0x3C00); // 16 bytes
        let emb_huge = make_embedding(20, 0x3C00); // 40 bytes > 32 bytes

        assert!(cache.insert(k_small.clone(), Arc::clone(&emb_small)));
        assert!(!cache.insert(k_huge.clone(), emb_huge));
        assert_eq!((cache.len(), cache.current_bytes()), (1, 16));
        assert_eq!(cache.stats().evictions, 0);
        assert!(cache.get(&k_huge).is_none());
        assert!(Arc::ptr_eq(
            &cache.get(&k_small).expect("resident entry must survive"),
            &emb_small
        ));
    }

    #[test]
    fn key_isolation_across_hash_model_config_and_zero_copy_hit() {
        let cache = VisionEmbeddingCache::default();
        let cfg_a = VisionConfig::qwen4_35b_a3b();
        let mut cfg_b = cfg_a.clone();
        cfg_b.max_pixels = 512 * 512;

        let k_base = make_key(9, "model-a", cfg_a.fingerprint());
        let k_diff_hash = make_key(10, "model-a", cfg_a.fingerprint());
        let k_diff_model = make_key(9, "model-b", cfg_a.fingerprint());
        let k_diff_cfg = make_key(9, "model-a", cfg_b.fingerprint());

        let emb = make_embedding(16, 0x3C00);
        assert!(cache.insert(k_base.clone(), Arc::clone(&emb)));

        let got = cache.get(&k_base).expect("exact key must hit");
        assert!(Arc::ptr_eq(&got, &emb));
        assert!(Arc::ptr_eq(&got.embeddings_f16, &emb.embeddings_f16));
        assert!(cache.get(&k_diff_hash).is_none());
        assert!(cache.get(&k_diff_model).is_none());
        assert!(cache.get(&k_diff_cfg).is_none());
        assert_eq!((cache.stats().hits, cache.stats().misses), (1, 3));
    }

    #[test]
    fn concurrent_read_write_preserves_bounds_and_exact_counters() {
        // 8-u16 entries = 16 B each -> max_bytes = 64 holds at most 4 entries; key_space = 12 forces evictions + compaction.
        let cache = Arc::new(VisionEmbeddingCache::new(64, 4));
        let (hits, misses) = run_concurrent_cache_workload(&cache, 6, 80, 12);
        let stats = cache.stats();

        assert_eq!(hits + misses, 480);
        assert_eq!(stats.hits, hits);
        assert_eq!(stats.misses, misses);
        assert!(stats.entries <= stats.max_entries);
        assert!(stats.current_bytes <= stats.max_bytes);
        assert!(stats.evictions > 0);
    }
}
