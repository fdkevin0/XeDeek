//! Asynchronous L3 NVMe SSD prefix store with lock-free disk `fsync`/unlink.
//!
//! All disk I/O (`sync_data`, `.tmp` rename, directory `sync_all`, and victim
//! `.xck` unlinks) happens **outside** the in-memory index mutex so hot-path
//! `find_longest_prefix` lookups never stall behind NVMe flushes.

use crate::kv::error::KvError;
pub use crate::kv::nvme::format::NvmePrefixStoreConfig;
use crate::kv::nvme::format::{
    checked_align_up_4k, DiskCheckpointMeta, PrefixHash, BLOB_HEADER_BYTES, DIRECT_IO_ALIGN,
};
use crate::kv::nvme::index::NvmeIndex;
use crate::kv::nvme::io::{
    blob_path_for_hash, blobs_dir, cleanup_torn_files, fsync_dir_best_effort, index_path,
    load_index_from_disk, read_blob_from_disk, write_blob_tmp,
};
use std::collections::VecDeque;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const INDEX_DEBOUNCE: Duration = Duration::from_millis(1500);
const INDEX_PERSIST_BATCH: usize = 8;

struct WriteJob {
    meta: DiskCheckpointMeta,
    hash: PrefixHash,
    state_slab: Option<Arc<Vec<u8>>>,
    aux_hidden: Option<Arc<[u16]>>,
    state_bytes: usize,
    queued_bytes: usize,
}

#[derive(Default)]
struct WriteQueueState {
    queue: VecDeque<WriteJob>,
    pending_bytes: usize,
    stop: bool,
    writing: bool,
    flush_requested: bool,
    unpersisted_writes: usize,
}

struct SharedState {
    config: NvmePrefixStoreConfig,
    index_mutex: Mutex<NvmeIndex>,
    /// Serializes `index.bin` atomic writes without blocking `index_mutex`.
    persist_mutex: Mutex<()>,
    queue_mutex: Mutex<WriteQueueState>,
    queue_cv: Condvar,
    flush_cv: Condvar,
    hits: AtomicU64,
    stores: AtomicU64,
    dropped_writes: AtomicU64,
    write_errors: AtomicU64,
}

/// Persistent L3 NVMe SSD prefix cache store with async write-behind, atomic
/// crash-safe `.xck`/`index.bin` updates, sliding TTL, and H-GDSF eviction.
pub struct NvmePrefixStore {
    shared: Arc<SharedState>,
    writer_thread: Option<JoinHandle<()>>,
}

impl NvmePrefixStore {
    /// Alignment granularity (4 KiB) for `.xck` blobs.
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
        fs::create_dir_all(blobs_dir(&config.cache_dir))?;
        cleanup_torn_files(&config.cache_dir);

        let shared = Arc::new(SharedState {
            config,
            index_mutex: Mutex::new(NvmeIndex::new()),
            persist_mutex: Mutex::new(()),
            queue_mutex: Mutex::new(WriteQueueState::default()),
            queue_cv: Condvar::new(),
            flush_cv: Condvar::new(),
            hits: AtomicU64::new(0),
            stores: AtomicU64::new(0),
            dropped_writes: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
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
            .spawn(move || writer_loop(&worker_shared))?;

        Ok(Self {
            shared,
            writer_thread: Some(writer_thread),
        })
    }

    /// Zero-copy asynchronous write-behind store retaining `Arc` ownership of `state_slab` and `aux_hidden`.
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

    /// Blocks until all queued async writes and dirty `index.bin` updates hit disk.
    pub fn flush(&self) {
        let mut q = self
            .shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        q.flush_requested = true;
        self.shared.queue_cv.notify_one();
        while !q.queue.is_empty() || q.writing || q.flush_requested {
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

    /// Reads and validates a `.xck` blob into `dst_state` (and `dst_aux` if provided).
    pub fn load_blob(
        &self,
        meta: &DiskCheckpointMeta,
        dst_state: &mut [u8],
        state_bytes: usize,
        dst_aux: Option<&mut [u16]>,
    ) -> Result<(), KvError> {
        let hash = meta
            .hash
            .ok_or_else(|| KvError::NvmeInvalidHash(String::new()))?;
        read_blob_from_disk(
            &self.shared.config.cache_dir,
            meta,
            hash,
            dst_state,
            state_bytes,
            dst_aux,
        )?;
        self.shared.hits.fetch_add(1, Ordering::Relaxed);
        let now_s = now_epoch_s(&self.shared.config);
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_hit(hash, now_s);
        Ok(())
    }

    /// Evicts expired and lowest-utility H-GDSF entries until within `max_disk_bytes`.
    pub fn gc(&self) -> usize {
        run_gc(&self.shared, None, true)
    }

    /// Number of cached entries currently in the L3 index.
    #[must_use]
    pub fn l3_entries(&self) -> usize {
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Total `.xck` disk usage in bytes tracked by the L3 index.
    #[must_use]
    pub fn l3_disk_bytes(&self) -> u64 {
        self.shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .total_disk_bytes()
    }

    /// Total successful `load_blob` hits.
    #[must_use]
    pub fn l3_hits(&self) -> u64 {
        self.shared.hits.load(Ordering::Relaxed)
    }

    /// Total completed background `.xck` writes.
    #[must_use]
    pub fn l3_stores(&self) -> u64 {
        self.shared.stores.load(Ordering::Relaxed)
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

fn run_gc(shared: &SharedState, protected_hash: Option<PrefixHash>, persist_index: bool) -> usize {
    let now_s = now_epoch_s(&shared.config);
    let _persist_guard = shared
        .persist_mutex
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    // Update in-memory index under lock, then drop lock before any disk unlink/fsync.
    let (victims, snapshot) = {
        let mut idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let victims = idx.plan_gc(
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
        (victims, snap)
    };

    let evicted_count = victims.len();
    for hash in victims {
        let _ = fs::remove_file(blob_path_for_hash(&shared.config.cache_dir, hash));
    }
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

fn writer_loop(shared: &SharedState) {
    loop {
        let mut q = shared
            .queue_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(job) = q.queue.pop_front() {
            q.pending_bytes = q.pending_bytes.saturating_sub(job.queued_bytes);
            q.writing = true;
            drop(q);

            let wrote = process_write_job(shared, job);

            let mut q = shared
                .queue_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.writing = false;
            if wrote {
                q.unpersisted_writes += 1;
            }
            let batch_due = q.unpersisted_writes >= INDEX_PERSIST_BATCH;
            if batch_due {
                q.unpersisted_writes = 0;
                drop(q);
                persist_index_if_dirty(shared);
            } else if q.queue.is_empty() && !q.flush_requested {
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
            if wait_res.timed_out() && q.queue.is_empty() && !q.stop && !q.flush_requested {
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

fn process_write_job(shared: &SharedState, mut job: WriteJob) -> bool {
    let final_path = blob_path_for_hash(&shared.config.cache_dir, job.hash);
    if let Some(parent) = final_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            shared.write_errors.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(path = %parent.display(), error = %err, "L3 NVMe cache create_dir_all failed");
            return false;
        }
    }
    let tmp_path = final_path.with_extension("xck.tmp");

    let aux_elems = job.aux_hidden.as_ref().map_or(0, |a| a.len());
    let Some(total_file_bytes) = aux_elems
        .checked_mul(2)
        .and_then(|aux_bytes| {
            BLOB_HEADER_BYTES
                .checked_add(job.state_bytes)?
                .checked_add(aux_bytes)
        })
        .and_then(checked_align_up_4k)
    else {
        shared.write_errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(hash = %job.hash, "L3 NVMe cache blob size arithmetic overflow");
        return false;
    };
    let aux_bytes = aux_elems * 2;

    if let Err(err) = write_blob_tmp(
        &tmp_path,
        job.hash,
        job.state_slab.as_ref(),
        job.state_bytes,
        job.aux_hidden.as_ref(),
        total_file_bytes,
        aux_bytes,
    ) {
        shared.write_errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(path = %tmp_path.display(), error = %err, "L3 NVMe cache blob write failed");
        let _ = fs::remove_file(&tmp_path);
        return false;
    }
    if let Err(err) = fs::rename(&tmp_path, &final_path) {
        shared.write_errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(from = %tmp_path.display(), to = %final_path.display(), error = %err, "L3 NVMe cache blob rename failed");
        let _ = fs::remove_file(&tmp_path);
        return false;
    }
    if let Some(parent) = final_path.parent() {
        fsync_dir_best_effort(parent);
    }

    job.meta.payload_bytes = total_file_bytes as u64;
    drop(job.state_slab);
    drop(job.aux_hidden);

    {
        let mut idx = shared
            .index_mutex
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        idx.upsert_written(job.hash, job.meta);
    }
    shared.stores.fetch_add(1, Ordering::Relaxed);
    let _ = run_gc(shared, Some(job.hash), false);
    true
}
