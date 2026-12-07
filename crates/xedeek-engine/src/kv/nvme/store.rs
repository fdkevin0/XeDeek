//! Asynchronous L3 NVMe content-addressed 4 KiB-aligned KV block pool store.
//!
//! All disk I/O (batched `O_DIRECT` + `io_uring` `.blk` writes/reads, directory `sync_all`,
//! and unreferenced `.blk` unlinks) runs **outside** the in-memory index mutex so hot-path
//! `find_longest_prefix` lookups never stall behind NVMe I/O.

use crate::kv::error::KvError;
pub use crate::kv::nvme::format::NvmePrefixStoreConfig;
use crate::kv::nvme::format::{
    block_disk_bytes, expected_block_payload_lens, DiskCheckpointMeta, PrefixHash, DIRECT_IO_ALIGN,
    KV_BLOCK_DATA_BYTES,
};
use crate::kv::nvme::index::NvmeIndex;
use crate::kv::nvme::io::{
    block_path_for_hash, blocks_dir, cleanup_torn_files, index_path, load_index_from_disk,
    map_block_io_err, read_and_verify_blocks_direct, write_blocks_direct,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use xedeek_cpu_moe::{DirectBlockIo, DIRECT_BLOCK_DEFAULT_QD};

const INDEX_DEBOUNCE: Duration = Duration::from_millis(1500);
const INDEX_PERSIST_BATCH: usize = 8;
const MAX_PENDING_PREFETCH_JOBS: usize = 8;

struct WriteJob {
    meta: DiskCheckpointMeta,
    hash: PrefixHash,
    state_slab: Option<Arc<Vec<u8>>>,
    aux_hidden: Option<Arc<[u16]>>,
    state_bytes: usize,
    queued_bytes: usize,
}

struct PrefetchJob {
    model_fingerprint: String,
    blocks: Vec<(PrefixHash, usize)>,
}

#[derive(Default)]
struct WriteQueueState {
    queue: VecDeque<WriteJob>,
    prefetch_queue: VecDeque<PrefetchJob>,
    pending_bytes: usize,
    stop: bool,
    busy: bool,
    flush_requested: bool,
    unpersisted_writes: usize,
}

struct PrefetchCache {
    blocks: HashMap<PrefixHash, (Arc<Vec<u8>>, u64)>,
    used_bytes: usize,
    max_bytes: usize,
    clock: u64,
}

impl PrefetchCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            blocks: HashMap::new(),
            used_bytes: 0,
            max_bytes,
            clock: 0,
        }
    }

    fn contains(&self, hash: PrefixHash) -> bool {
        self.blocks.contains_key(&hash)
    }

    fn get(&mut self, hash: PrefixHash) -> Option<Arc<Vec<u8>>> {
        let entry = self.blocks.get_mut(&hash)?;
        self.clock = self.clock.wrapping_add(1);
        entry.1 = self.clock;
        Some(Arc::clone(&entry.0))
    }

    fn insert(&mut self, hash: PrefixHash, payload: Vec<u8>) {
        let sz = payload.len();
        if self.max_bytes == 0 || sz > self.max_bytes {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = self.blocks.get_mut(&hash) {
            entry.1 = self.clock;
            return;
        }
        while self.used_bytes.saturating_add(sz) > self.max_bytes {
            let Some((&victim, _)) = self.blocks.iter().min_by_key(|(_, (_, ts))| *ts) else {
                break;
            };
            if let Some((buf, _)) = self.blocks.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(buf.len());
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(sz);
        self.blocks.insert(hash, (Arc::new(payload), self.clock));
    }

    fn remove_blocks(&mut self, hashes: &[PrefixHash]) {
        for &hash in hashes {
            if let Some((buf, _)) = self.blocks.remove(&hash) {
                self.used_bytes = self.used_bytes.saturating_sub(buf.len());
            }
        }
    }
}

struct SharedState {
    config: NvmePrefixStoreConfig,
    index_mutex: Mutex<NvmeIndex>,
    /// Serializes `index.bin` atomic writes without blocking `index_mutex`.
    persist_mutex: Mutex<()>,
    /// Foreground batched `DirectBlockIo` isolated from background writes/prefetches.
    read_io: Mutex<DirectBlockIo>,
    /// Bounded LRU cache of background-prefetched verified block payloads.
    prefetch_cache: Mutex<PrefetchCache>,
    queue_mutex: Mutex<WriteQueueState>,
    queue_cv: Condvar,
    flush_cv: Condvar,
    hits: AtomicU64,
    stores: AtomicU64,
    dropped_writes: AtomicU64,
    write_errors: AtomicU64,
    blocks_written: AtomicU64,
    blocks_deduped: AtomicU64,
    prefetch_hits: AtomicU64,
}

/// Persistent L3 NVMe SSD content-addressed KV block pool with batched `O_DIRECT` + `io_uring`
/// I/O, cross-session prefix deduplication, refcounted H-GDSF eviction, and background prefetch.
pub struct NvmePrefixStore {
    shared: Arc<SharedState>,
    writer_thread: Option<JoinHandle<()>>,
}

impl NvmePrefixStore {
    /// Alignment granularity (4 KiB) for `.blk` pool files.
    pub const DIRECT_IO_ALIGN: usize = DIRECT_IO_ALIGN;

    /// Computes the deterministic 128-bit prefix hash for `(model_fingerprint, tokens)`.
    #[must_use]
    pub fn compute_prefix_hash(model_fingerprint: &str, tokens: &[i32]) -> PrefixHash {
        PrefixHash::compute(model_fingerprint, tokens)
    }

    /// Opens or initializes an [`NvmePrefixStore`] in `config.cache_dir`.
    pub fn new(config: NvmePrefixStoreConfig) -> Result<Self, KvError> {
        if config.cache_dir.as_os_str().is_empty() {
            return Err(KvError::NvmeEmptyCacheDir);
        }
        fs::create_dir_all(blocks_dir(&config.cache_dir))?;
        cleanup_torn_files(&config.cache_dir);

        let slot_bytes = block_disk_bytes(KV_BLOCK_DATA_BYTES);
        let read_io =
            DirectBlockIo::new(DIRECT_BLOCK_DEFAULT_QD, slot_bytes).map_err(map_block_io_err)?;
        let worker_io =
            DirectBlockIo::new(DIRECT_BLOCK_DEFAULT_QD, slot_bytes).map_err(map_block_io_err)?;
        let prefetch_cap = config.prefetch_cache_bytes;

        let shared = Arc::new(SharedState {
            config,
            index_mutex: Mutex::new(NvmeIndex::new()),
            persist_mutex: Mutex::new(()),
            read_io: Mutex::new(read_io),
            prefetch_cache: Mutex::new(PrefetchCache::new(prefetch_cap)),
            queue_mutex: Mutex::new(WriteQueueState::default()),
            queue_cv: Condvar::new(),
            flush_cv: Condvar::new(),
            hits: AtomicU64::new(0),
            stores: AtomicU64::new(0),
            dropped_writes: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
            blocks_written: AtomicU64::new(0),
            blocks_deduped: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
        });

        load_index_from_disk(
            &shared.config.cache_dir,
            &shared.index_mutex,
            &shared.persist_mutex,
        );
        let _ = run_gc(&shared, None, true);

        let worker_shared = Arc::clone(&shared);
        let writer_thread = thread::Builder::new()
            .name("xedeek-nvme-writer".to_owned())
            .spawn(move || writer_loop(&worker_shared, worker_io))?;

        Ok(Self {
            shared,
            writer_thread: Some(writer_thread),
        })
    }

    /// Zero-copy asynchronous write-behind store with content-addressed block deduplication.
    pub fn store_async(
        &self,
        mut meta: DiskCheckpointMeta,
        state_slab: Option<Arc<Vec<u8>>>,
        state_bytes: usize,
        aux_hidden: Option<Arc<[u16]>>,
    ) {
        if meta.tokens.is_empty() {
            return;
        }
        meta.token_count = u32::try_from(meta.tokens.len()).unwrap_or(u32::MAX);
        let hash = meta
            .hash
            .unwrap_or_else(|| PrefixHash::compute(&meta.model_fingerprint, &meta.tokens));
        meta.hash = Some(hash);
        meta.state_bytes = state_bytes as u64;

        let aux_n = aux_hidden.as_ref().map_or(0, |a| a.len());
        meta.aux_elems = aux_n as u64;
        meta.has_aux = meta.has_aux && aux_n > 0;

        let now = now_epoch_s(&self.shared.config);
        if meta.created_epoch_s == 0 {
            meta.created_epoch_s = now;
        }
        if meta.last_access_epoch_s == 0 {
            meta.last_access_epoch_s = now;
        }
        if meta.hit_count == 0 {
            meta.hit_count = 1;
        }

        let job_bytes = state_bytes.saturating_add(aux_n.saturating_mul(2));
        let job = WriteJob {
            meta,
            hash,
            state_slab,
            aux_hidden,
            state_bytes,
            queued_bytes: job_bytes,
        };

        let mut q = self
            .shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let cfg = &self.shared.config;
        if q.stop || (cfg.max_pending_writes > 0 && q.queue.len() >= cfg.max_pending_writes) {
            self.shared.dropped_writes.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if cfg.max_pending_write_bytes > 0
            && !q.queue.is_empty()
            && (job_bytes > cfg.max_pending_write_bytes
                || q.pending_bytes > cfg.max_pending_write_bytes - job_bytes)
        {
            self.shared.dropped_writes.fetch_add(1, Ordering::Relaxed);
            return;
        }
        q.pending_bytes = q.pending_bytes.saturating_add(job_bytes);
        q.queue.push_back(job);
        self.shared.queue_cv.notify_one();
    }

    /// Non-blocking hint to warm all blocks of `meta` into the bounded in-memory prefetch cache.
    pub fn prefetch_session_blocks(&self, meta: &DiskCheckpointMeta) {
        if meta.block_hashes.is_empty() || self.shared.config.prefetch_cache_bytes == 0 {
            return;
        }
        let Ok(state_bytes) = usize::try_from(meta.state_bytes) else {
            return;
        };
        let Some(aux_bytes) = expected_aux_bytes(meta) else {
            return;
        };
        let Ok(expected_lens) = expected_block_payload_lens(state_bytes, aux_bytes) else {
            return;
        };
        if meta.block_hashes.len() != expected_lens.len() {
            return;
        }
        let blocks: Vec<(PrefixHash, usize)> = meta
            .block_hashes
            .iter()
            .copied()
            .zip(expected_lens)
            .collect();

        let mut q = self
            .shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if q.stop || q.prefetch_queue.len() >= MAX_PENDING_PREFETCH_JOBS {
            return;
        }
        q.prefetch_queue.push_back(PrefetchJob {
            model_fingerprint: meta.model_fingerprint.clone(),
            blocks,
        });
        self.shared.queue_cv.notify_one();
    }

    /// Blocks until all queued async writes, prefetches, and dirty `index.bin` updates finish.
    pub fn flush(&self) {
        let mut q = self
            .shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        q.flush_requested = true;
        self.shared.queue_cv.notify_one();
        while !q.queue.is_empty() || !q.prefetch_queue.is_empty() || q.busy || q.flush_requested {
            q = self
                .shared
                .flush_cv
                .wait(q)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Finds the longest non-expired exact prefix match in the in-memory index.
    #[must_use]
    pub fn find_longest_prefix(
        &self,
        model_fingerprint: &str,
        tokens: &[i32],
        need_logits: bool,
        need_aux: bool,
        min_auxless_len: usize,
        auxless_penalty_tokens: usize,
    ) -> Option<DiskCheckpointMeta> {
        let now_s = now_epoch_s(&self.shared.config);
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .find_longest_prefix(
                model_fingerprint,
                tokens,
                need_logits,
                need_aux,
                min_auxless_len,
                auxless_penalty_tokens,
                now_s,
                self.shared.config.ttl_seconds,
            )
    }

    /// Concurrently reads and verifies all `.blk` blocks of `meta` into `dst_state` and `dst_aux`.
    pub fn load_blob(
        &self,
        meta: &DiskCheckpointMeta,
        dst_state: &mut [u8],
        state_bytes: usize,
        mut dst_aux: Option<&mut [u16]>,
    ) -> Result<(), KvError> {
        let hash = meta
            .hash
            .ok_or_else(|| KvError::NvmeInvalidHash(String::new()))?;
        let file_state_bytes = usize::try_from(meta.state_bytes)
            .map_err(|_| KvError::NvmeSizeMismatch("meta state_bytes overflows usize"))?;
        let aux_bytes =
            expected_aux_bytes(meta).ok_or(KvError::NvmeSizeMismatch("meta aux_bytes overflow"))?;
        if file_state_bytes > state_bytes || file_state_bytes > dst_state.len() {
            return Err(KvError::NvmeSizeMismatch(
                "state destination slice smaller than checkpoint",
            ));
        }
        if let Some(aux_slice) = dst_aux.as_ref() {
            if aux_slice.len().saturating_mul(2) != aux_bytes {
                return Err(KvError::NvmeSizeMismatch(
                    "aux destination slice length mismatch",
                ));
            }
        }

        let expected_lens = expected_block_payload_lens(file_state_bytes, aux_bytes)?;
        if meta.block_hashes.len() != expected_lens.len() {
            return Err(KvError::NvmeCorruptBlob(
                "checkpoint block_hashes count mismatch",
            ));
        }
        let state_block_count = file_state_bytes.div_ceil(KV_BLOCK_DATA_BYTES);
        let needed_blocks = if dst_aux.is_some() {
            meta.block_hashes.len()
        } else {
            state_block_count
        };

        let mut cached: Vec<Option<Arc<Vec<u8>>>> = vec![None; needed_blocks];
        let mut missing_reqs: Vec<(PrefixHash, usize)> = Vec::new();
        let mut prefetch_hit_count = 0u64;
        {
            let mut pc = self
                .shared
                .prefetch_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for i in 0..needed_blocks {
                let bh = meta.block_hashes[i];
                let exp_len = expected_lens[i];
                if let Some(buf) = pc.get(bh) {
                    if buf.len() == exp_len {
                        cached[i] = Some(buf);
                        prefetch_hit_count += 1;
                        continue;
                    }
                }
                missing_reqs.push((bh, exp_len));
            }
        }

        let t0 = Instant::now();
        let fetched = if missing_reqs.is_empty() {
            HashMap::new()
        } else {
            let mut io = self
                .shared
                .read_io
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            read_and_verify_blocks_direct(
                &mut io,
                &self.shared.config.cache_dir,
                &meta.model_fingerprint,
                &missing_reqs,
            )?
        };
        let blocks_read = fetched.len();

        let mut state_off = 0usize;
        for i in 0..state_block_count {
            let bh = meta.block_hashes[i];
            let payload = resolve_payload(cached[i].as_ref(), &fetched, bh)?;
            dst_state[state_off..state_off + payload.len()].copy_from_slice(payload);
            state_off += payload.len();
        }
        if let Some(aux_slice) = dst_aux.as_mut() {
            let mut elem_off = 0usize;
            for i in state_block_count..needed_blocks {
                let bh = meta.block_hashes[i];
                let payload = resolve_payload(cached[i].as_ref(), &fetched, bh)?;
                let (pairs, rem) = payload.as_chunks::<2>();
                if !rem.is_empty() || elem_off + pairs.len() > aux_slice.len() {
                    return Err(KvError::NvmeCorruptBlob(
                        "aux block payload alignment mismatch",
                    ));
                }
                for (out, &le) in aux_slice[elem_off..elem_off + pairs.len()]
                    .iter_mut()
                    .zip(pairs)
                {
                    *out = u16::from_le_bytes(le);
                }
                elem_off += pairs.len();
            }
        }

        if prefetch_hit_count > 0 {
            self.shared
                .prefetch_hits
                .fetch_add(prefetch_hit_count, Ordering::Relaxed);
        }
        self.shared.hits.fetch_add(1, Ordering::Relaxed);
        let now_s = now_epoch_s(&self.shared.config);
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_hit(hash, now_s);
        tracing::info!(
            tokens = meta.token_count,
            blocks_read,
            prefetch_hits = prefetch_hit_count,
            elapsed_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "L3 NVMe block pool restore complete"
        );
        Ok(())
    }

    /// Evicts expired and lowest-utility H-GDSF entries until within `max_disk_bytes`.
    pub fn gc(&self) -> usize {
        run_gc(&self.shared, None, true)
    }

    /// Number of cached checkpoints currently in the L3 index.
    #[must_use]
    pub fn l3_entries(&self) -> usize {
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Total unique `.blk` disk usage in bytes tracked by the L3 index.
    #[must_use]
    pub fn l3_disk_bytes(&self) -> u64 {
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .total_disk_bytes()
    }

    /// Number of unique `.blk` files currently live in the content-addressed block pool.
    #[must_use]
    pub fn l3_unique_blocks(&self) -> usize {
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .unique_blocks()
    }

    /// Total successful `load_blob` hits.
    #[must_use]
    pub fn l3_hits(&self) -> u64 {
        self.shared.hits.load(Ordering::Relaxed)
    }

    /// Total completed background checkpoint stores.
    #[must_use]
    pub fn l3_stores(&self) -> u64 {
        self.shared.stores.load(Ordering::Relaxed)
    }

    /// Total new `.blk` blocks physically written to SSD.
    #[must_use]
    pub fn l3_blocks_written(&self) -> u64 {
        self.shared.blocks_written.load(Ordering::Relaxed)
    }

    /// Total block writes skipped via cross-session / incremental content deduplication.
    #[must_use]
    pub fn l3_blocks_deduped(&self) -> u64 {
        self.shared.blocks_deduped.load(Ordering::Relaxed)
    }

    /// Total block reads satisfied directly from the background prefetch cache.
    #[must_use]
    pub fn l3_prefetch_hits(&self) -> u64 {
        self.shared.prefetch_hits.load(Ordering::Relaxed)
    }

    /// Configured cache root directory.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.shared.config.cache_dir
    }
}

impl fmt::Debug for NvmePrefixStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvmePrefixStore")
            .field("cache_dir", &self.shared.config.cache_dir)
            .field("hits", &self.shared.hits.load(Ordering::Relaxed))
            .field("stores", &self.shared.stores.load(Ordering::Relaxed))
            .field(
                "blocks_written",
                &self.shared.blocks_written.load(Ordering::Relaxed),
            )
            .field(
                "blocks_deduped",
                &self.shared.blocks_deduped.load(Ordering::Relaxed),
            )
            .field(
                "prefetch_hits",
                &self.shared.prefetch_hits.load(Ordering::Relaxed),
            )
            .field(
                "dropped_writes",
                &self.shared.dropped_writes.load(Ordering::Relaxed),
            )
            .field(
                "write_errors",
                &self.shared.write_errors.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl Drop for NvmePrefixStore {
    fn drop(&mut self) {
        {
            let mut q = self
                .shared
                .queue_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.stop = true;
            self.shared.queue_cv.notify_all();
        }
        if let Some(handle) = self.writer_thread.take() {
            let _ = handle.join();
        }
        persist_index_if_dirty(&self.shared);
    }
}

fn expected_aux_bytes(meta: &DiskCheckpointMeta) -> Option<usize> {
    if meta.has_aux {
        usize::try_from(meta.aux_elems)
            .ok()
            .and_then(|n| n.checked_mul(2))
    } else {
        Some(0)
    }
}

fn resolve_payload<'a>(
    cached: Option<&'a Arc<Vec<u8>>>,
    fetched: &'a HashMap<PrefixHash, Vec<u8>>,
    bh: PrefixHash,
) -> Result<&'a [u8], KvError> {
    if let Some(buf) = cached {
        Ok(buf.as_slice())
    } else {
        fetched
            .get(&bh)
            .map(Vec::as_slice)
            .ok_or(KvError::NvmeCorruptBlob("missing fetched block payload"))
    }
}

fn now_epoch_s(cfg: &NvmePrefixStoreConfig) -> i64 {
    if let Some(clock) = &cfg.clock_epoch_s {
        return clock();
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn persist_index_if_dirty(shared: &SharedState) {
    let _persist_guard = shared
        .persist_mutex
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let snapshot = {
        let idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if idx.is_dirty() {
            Some(idx.encode_snapshot())
        } else {
            None
        }
    };
    if let Some(bytes) = snapshot {
        if xedeek_core::write_atomic(&index_path(&shared.config.cache_dir), &bytes).is_ok() {
            shared
                .index_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .mark_clean();
        }
    }
}

fn unlink_blocks_and_evict_prefetch(shared: &SharedState, blocks: &[PrefixHash]) {
    if blocks.is_empty() {
        return;
    }
    shared
        .prefetch_cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove_blocks(blocks);
    for &bh in blocks {
        let _ = fs::remove_file(block_path_for_hash(&shared.config.cache_dir, bh));
    }
}

fn run_gc(shared: &SharedState, protected_hash: Option<PrefixHash>, persist_index: bool) -> usize {
    let now_s = now_epoch_s(&shared.config);
    let _persist_guard = shared
        .persist_mutex
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    // Update in-memory refcounts under lock, then unlink refcount==0 `.blk` files outside lock.
    let (evicted_count, unlink_blocks, snapshot) = {
        let mut idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (evicted, unlink_blocks) = idx.plan_gc(
            now_s,
            shared.config.ttl_seconds,
            shared.config.max_disk_bytes,
            protected_hash,
        );
        let snap = if persist_index && idx.is_dirty() {
            Some(idx.encode_snapshot())
        } else {
            None
        };
        (evicted, unlink_blocks, snap)
    };

    unlink_blocks_and_evict_prefetch(shared, &unlink_blocks);
    if let Some(bytes) = snapshot {
        if xedeek_core::write_atomic(&index_path(&shared.config.cache_dir), &bytes).is_ok() {
            shared
                .index_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .mark_clean();
        }
    }
    evicted_count
}

fn writer_loop(shared: &SharedState, mut worker_io: DirectBlockIo) {
    loop {
        let mut q = shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(job) = q.queue.pop_front() {
            q.pending_bytes = q.pending_bytes.saturating_sub(job.queued_bytes);
            q.busy = true;
            drop(q);

            let wrote = process_write_job(shared, &mut worker_io, job);

            let mut q = shared
                .queue_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.busy = false;
            if wrote {
                q.unpersisted_writes += 1;
            }
            // Persist `index.bin` immediately when the write queue drains (so crash/restart never
            // loses committed blocks), while still batching rapid bursts up to `INDEX_PERSIST_BATCH`.
            let persist_now = q.unpersisted_writes >= INDEX_PERSIST_BATCH
                || (q.unpersisted_writes > 0 && q.queue.is_empty());
            if persist_now {
                q.unpersisted_writes = 0;
                drop(q);
                persist_index_if_dirty(shared);
                let q = shared
                    .queue_mutex
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if q.queue.is_empty() && q.prefetch_queue.is_empty() && !q.flush_requested {
                    shared.flush_cv.notify_all();
                }
            } else if q.queue.is_empty() && q.prefetch_queue.is_empty() && !q.flush_requested {
                shared.flush_cv.notify_all();
            }
            continue;
        }

        if let Some(pjob) = q.prefetch_queue.pop_front() {
            q.busy = true;
            drop(q);

            process_prefetch_job(shared, &mut worker_io, pjob);

            let mut q = shared
                .queue_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.busy = false;
            if q.queue.is_empty() && q.prefetch_queue.is_empty() && !q.flush_requested {
                shared.flush_cv.notify_all();
            }
            continue;
        }

        if q.flush_requested {
            drop(q);
            persist_index_if_dirty(shared);
            let mut q = shared
                .queue_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.unpersisted_writes = 0;
            q.flush_requested = false;
            shared.flush_cv.notify_all();
            continue;
        }
        if q.stop {
            return;
        }
        if q.unpersisted_writes > 0 {
            let (new_q, wait_res) = shared
                .queue_cv
                .wait_timeout(q, INDEX_DEBOUNCE)
                .unwrap_or_else(PoisonError::into_inner);
            q = new_q;
            if wait_res.timed_out()
                && q.queue.is_empty()
                && q.prefetch_queue.is_empty()
                && !q.stop
                && !q.flush_requested
            {
                q.unpersisted_writes = 0;
                drop(q);
                persist_index_if_dirty(shared);
            }
        } else {
            drop(
                shared
                    .queue_cv
                    .wait(q)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }
    }
}

fn build_checkpoint_chunks<'a>(
    state_slice: &'a [u8],
    state_bytes: usize,
    aux_hidden: Option<&[u16]>,
) -> Vec<Cow<'a, [u8]>> {
    let aux_bytes = aux_hidden.map_or(0, |a| a.len().saturating_mul(2));
    let mut chunks = Vec::with_capacity(
        state_bytes.div_ceil(KV_BLOCK_DATA_BYTES) + aux_bytes.div_ceil(KV_BLOCK_DATA_BYTES),
    );

    let mut off = 0usize;
    while off < state_bytes {
        let len = (state_bytes - off).min(KV_BLOCK_DATA_BYTES);
        let end = off + len;
        if end <= state_slice.len() {
            chunks.push(Cow::Borrowed(&state_slice[off..end]));
        } else {
            let mut padded = vec![0u8; len];
            if off < state_slice.len() {
                let avail = state_slice.len() - off;
                padded[..avail].copy_from_slice(&state_slice[off..]);
            }
            chunks.push(Cow::Owned(padded));
        }
        off = end;
    }

    if let Some(aux) = aux_hidden {
        let elems_per_block = KV_BLOCK_DATA_BYTES / 2;
        for slice in aux.chunks(elems_per_block) {
            let mut bytes = Vec::with_capacity(slice.len() * 2);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            chunks.push(Cow::Owned(bytes));
        }
    }
    chunks
}

fn process_write_job(
    shared: &SharedState,
    worker_io: &mut DirectBlockIo,
    mut job: WriteJob,
) -> bool {
    let t0 = Instant::now();
    let tokens = job.meta.token_count;
    let aux_slice = if job.meta.has_aux {
        job.aux_hidden.as_deref()
    } else {
        None
    };
    let state_slice = job.state_slab.as_deref().map_or(&[][..], Vec::as_slice);
    let chunks = build_checkpoint_chunks(state_slice, job.state_bytes, aux_slice);

    let mut block_hashes = Vec::with_capacity(chunks.len());
    let mut block_disk_sizes = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let bh = PrefixHash::compute_block(&job.meta.model_fingerprint, chunk.as_ref());
        block_hashes.push(bh);
        block_disk_sizes.push(block_disk_bytes(chunk.len()) as u64);
    }

    // Partition into missing blocks (to batch-write) vs already-resident deduplicated blocks.
    let mut written_set: HashSet<PrefixHash> = HashSet::new();
    let mut to_write: Vec<(PrefixHash, &[u8])> = Vec::new();
    let mut deduped = 0u64;
    {
        let idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (&bh, chunk) in block_hashes.iter().zip(chunks.iter()) {
            if idx.has_block(bh) || !written_set.insert(bh) {
                deduped += 1;
            } else {
                to_write.push((bh, chunk.as_ref()));
            }
        }
    }

    if let Err(err) = write_blocks_direct(worker_io, &shared.config.cache_dir, &to_write) {
        shared.write_errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(hash = %job.hash, error = %err, "L3 NVMe block batch write failed");
        return false;
    }
    let mut physically_written = to_write.len() as u64;

    // Linearize against any concurrent foreground `gc()` that may have evicted a deduped block
    // between our initial check and index upsert.
    let orphaned = loop {
        let mut evicted_mid_flight: Vec<(PrefixHash, &[u8])> = Vec::new();
        {
            let mut idx = shared
                .index_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut seen_extra: HashSet<PrefixHash> = HashSet::new();
            for (&bh, chunk) in block_hashes.iter().zip(chunks.iter()) {
                if !written_set.contains(&bh) && !idx.has_block(bh) && seen_extra.insert(bh) {
                    evicted_mid_flight.push((bh, chunk.as_ref()));
                }
            }
            if evicted_mid_flight.is_empty() {
                job.meta.block_hashes = block_hashes;
                job.meta.payload_bytes = block_disk_sizes.iter().copied().sum();
                break idx.upsert_written(job.hash, job.meta, &block_disk_sizes);
            }
        }
        if let Err(err) =
            write_blocks_direct(worker_io, &shared.config.cache_dir, &evicted_mid_flight)
        {
            shared.write_errors.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(hash = %job.hash, error = %err, "L3 NVMe retry block write failed");
            return false;
        }
        for &(bh, _) in &evicted_mid_flight {
            written_set.insert(bh);
        }
        physically_written = physically_written.saturating_add(evicted_mid_flight.len() as u64);
        deduped = deduped.saturating_sub(evicted_mid_flight.len() as u64);
    };

    drop(chunks);
    drop(job.state_slab);
    drop(job.aux_hidden);

    unlink_blocks_and_evict_prefetch(shared, &orphaned);
    shared
        .blocks_written
        .fetch_add(physically_written, Ordering::Relaxed);
    shared.blocks_deduped.fetch_add(deduped, Ordering::Relaxed);
    shared.stores.fetch_add(1, Ordering::Relaxed);
    let _ = run_gc(shared, Some(job.hash), false);
    let (unique_blocks, disk_bytes) = {
        let idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        (idx.unique_blocks(), idx.total_disk_bytes())
    };
    tracing::info!(
        tokens,
        blocks_written = physically_written,
        blocks_deduped = deduped,
        unique_blocks,
        disk_mb = format_args!("{:.1}", disk_bytes as f64 / (1024.0 * 1024.0)),
        elapsed_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
        "L3 NVMe block pool store complete"
    );
    true
}

fn process_prefetch_job(shared: &SharedState, worker_io: &mut DirectBlockIo, job: PrefetchJob) {
    let to_read: Vec<(PrefixHash, usize)> = {
        let pc = shared
            .prefetch_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        job.blocks
            .into_iter()
            .filter(|&(bh, _)| !pc.contains(bh))
            .collect()
    };
    if to_read.is_empty() {
        return;
    }
    let Ok(verified) = read_and_verify_blocks_direct(
        worker_io,
        &shared.config.cache_dir,
        &job.model_fingerprint,
        &to_read,
    ) else {
        return;
    };
    let mut pc = shared
        .prefetch_cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    for (bh, payload) in verified {
        pc.insert(bh, payload);
    }
}
