//! Asynchronous L2 NVMe content-addressed 4 KiB-aligned KV block pool store.
//!
//! All disk I/O (batched `O_DIRECT` + `io_uring` `.blk` writes/reads, directory `sync_all`,
//! and unreferenced `.blk` unlinks) runs **outside** the in-memory index mutex so hot-path
//! `find_longest_prefix` lookups never stall behind NVMe I/O. Pending write-behind jobs are
//! read-through visible until committed to `NvmeIndex`, guaranteeing linearizable
//! read-your-writes consistency with zero persistent host-RAM KV pool.

use crate::kv::error::KvError;
pub use crate::kv::nvme::format::NvmePrefixStoreConfig;
use crate::kv::nvme::format::{
    block_disk_bytes, decode_index, fnv1a_64, BlockHeader, DiskCheckpointMeta, PoolBlockKind,
    PrefixHash, BLOCK_HEADER_BYTES, DIRECT_IO_ALIGN, KV_BLOCK_DATA_BYTES,
};
use crate::kv::nvme::hgdsf::is_expired;
use crate::kv::nvme::index::{score_prefix_candidate, NvmeIndex, PrefixQuery};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use xedeek_cpu_moe::{
    CpuMoeError, DirectBlockIo, DirectBlockRead, DirectBlockWrite, DIRECT_BLOCK_DEFAULT_QD,
};
use xedeek_runtime::api::MultimodalSpanKey;

const INDEX_DEBOUNCE: Duration = Duration::from_millis(1500);
const INDEX_PERSIST_BATCH: usize = 8;
const MAX_PENDING_PREFETCH_JOBS: usize = 8;

macro_rules! check_blk {
    ($c:expr, $m:expr) => {
        if !($c) {
            return Err(KvError::NvmeCorruptBlob($m));
        }
    };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wait_cv<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(g).unwrap_or_else(PoisonError::into_inner)
}

#[derive(Default)]
struct Counter(AtomicU64);

impl Counter {
    fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
    fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }
}

fn pool_block_path(dir: &Path, bh: PrefixHash, kind: PoolBlockKind) -> PathBuf {
    dir.join(format!("blocks/{}/{bh}.{}", bh.shard_prefix(), kind.ext()))
}

#[cfg(test)]
fn block_path(dir: &Path, bh: PrefixHash) -> PathBuf {
    pool_block_path(dir, bh, PoolBlockKind::Blk)
}

fn walk_files(dir: &Path, f: &mut impl FnMut(&Path)) {
    if let Ok(entries) = fs::read_dir(dir) {
        for p in entries.flatten().map(|e| e.path()) {
            if p.is_dir() {
                walk_files(&p, f);
            } else if p.is_file() {
                f(&p);
            }
        }
    }
}

fn map_io_err(err: CpuMoeError) -> KvError {
    match err {
        CpuMoeError::Io(e) if e.kind() == ErrorKind::UnexpectedEof => {
            KvError::NvmeCorruptBlob("truncated block file")
        }
        CpuMoeError::Io(e) => KvError::Io(e),
        CpuMoeError::InvalidArgument(msg) => KvError::NvmeCorruptBlob(msg),
        other => KvError::Io(std::io::Error::other(other.to_string())),
    }
}

fn write_pool_blocks(
    io: &mut DirectBlockIo,
    dir: &Path,
    blocks: &[(PrefixHash, PoolBlockKind, &[u8])],
) -> Result<(), KvError> {
    if blocks.is_empty() {
        return Ok(());
    }
    let encoded: Vec<_> = blocks
        .iter()
        .map(|&(bh, kind, p)| {
            let total = block_disk_bytes(p.len());
            let hdr = BlockHeader {
                payload_bytes: p.len() as u32,
                total_file_bytes: total as u32,
                payload_checksum: fnv1a_64(p),
                hash_bytes: bh.to_hex_bytes(),
            };
            let mut buf = vec![0u8; total];
            buf[..BLOCK_HEADER_BYTES].copy_from_slice(&hdr.encode_with_magic(kind.magic()));
            buf[BLOCK_HEADER_BYTES..BLOCK_HEADER_BYTES + p.len()].copy_from_slice(p);
            (pool_block_path(dir, bh, kind), buf)
        })
        .collect();
    let writes: Vec<_> = encoded
        .iter()
        .map(|(path, data)| DirectBlockWrite { path, data })
        .collect();
    io.write_blocks_batch(&writes).map_err(map_io_err)
}

fn read_verify_pool_blocks(
    io: &mut DirectBlockIo,
    dir: &Path,
    fp: &str,
    reqs: &[(PrefixHash, PoolBlockKind, usize)],
) -> Result<HashMap<PrefixHash, Vec<u8>>, KvError> {
    if reqs.is_empty() {
        return Ok(HashMap::new());
    }
    let (mut seen, mut uniq) = (HashMap::new(), Vec::with_capacity(reqs.len()));
    for &(bh, kind, plen) in reqs {
        if let Some(&(prev_kind, prev_len)) = seen.get(&bh) {
            check_blk!(
                prev_kind == kind && prev_len == plen,
                "conflicting expected block kind or payload length"
            );
            continue;
        }
        seen.insert(bh, (kind, plen));
        uniq.push((
            bh,
            kind,
            plen,
            pool_block_path(dir, bh, kind),
            block_disk_bytes(plen),
        ));
    }
    let reads: Vec<_> = uniq
        .iter()
        .map(|(_, _, _, path, len)| DirectBlockRead {
            path,
            expected_len: *len,
        })
        .collect();
    let mut raws = vec![Vec::new(); reads.len()];
    io.read_blocks_batch(&reads, &mut raws)
        .map_err(map_io_err)?;

    let mut out = HashMap::with_capacity(uniq.len());
    for ((bh, kind, exp_p, _, exp_f), raw) in uniq.into_iter().zip(raws) {
        check_blk!(
            raw.len() == exp_f && raw.len() >= BLOCK_HEADER_BYTES,
            "block file size mismatch"
        );
        let hdr = BlockHeader::decode_with_magic(&raw[..BLOCK_HEADER_BYTES], kind.magic())?;
        check_blk!(
            hdr.hash_bytes == bh.to_hex_bytes(),
            "block hash header mismatch"
        );
        let sz_ok = hdr.payload_bytes as usize == exp_p && hdr.total_file_bytes as usize == exp_f;
        check_blk!(sz_ok, "block payload size mismatch");
        let p = &raw[BLOCK_HEADER_BYTES..BLOCK_HEADER_BYTES + exp_p];
        check_blk!(
            fnv1a_64(p) == hdr.payload_checksum,
            "block payload checksum mismatch"
        );
        check_blk!(
            PrefixHash::compute_pool_block(kind, fp, p) == bh,
            "block content hash mismatch"
        );
        out.insert(bh, p.to_vec());
    }
    Ok(out)
}

fn read_verify_blocks(
    io: &mut DirectBlockIo,
    dir: &Path,
    fp: &str,
    reqs: &[(PrefixHash, usize)],
) -> Result<HashMap<PrefixHash, Vec<u8>>, KvError> {
    let typed: Vec<_> = reqs
        .iter()
        .map(|&(bh, plen)| (bh, PoolBlockKind::Blk, plen))
        .collect();
    read_verify_pool_blocks(io, dir, fp, &typed)
}

type PoolBlockEntry = (PrefixHash, PoolBlockKind, u64);

fn disk_block_entries(
    dir: &Path,
    m: &DiskCheckpointMeta,
) -> Option<(PrefixHash, Vec<PoolBlockEntry>)> {
    let hash = m.hash?;
    let (_, _, state_lens) = m.validated_block_lens().ok()?;
    let (_, box_lens) = m.validated_box_lens().ok()?;
    let cold_lens = m.validated_cold_kv_lens().ok()?;
    let mut entries = Vec::with_capacity(state_lens.len() + box_lens.len() + cold_lens.len());
    for (hashes, lens, kind) in [
        (&m.block_hashes, &state_lens, PoolBlockKind::Blk),
        (&m.box_block_hashes, &box_lens, PoolBlockKind::Box),
        (&m.cold_kv_block_hashes, &cold_lens, PoolBlockKind::Blk),
    ] {
        for (&bh, &plen) in hashes.iter().zip(lens) {
            let exp = block_disk_bytes(plen) as u64;
            fs::metadata(pool_block_path(dir, bh, kind))
                .ok()
                .filter(|fm| fm.len() == exp)?;
            entries.push((bh, kind, exp));
        }
    }
    Some((hash, entries))
}

/// Cold session extents persisted atomically alongside an `O(1)` hot state slab.
#[derive(Debug, Clone, Default)]
pub struct ColdExtentPayload {
    /// Serialized `.box` metadata (e.g. encoded [`crate::kv::nvme::ColdBoxDirectory`]).
    pub box_payload: Vec<u8>,
    /// Exact unpadded payload byte size of each cold KV `.blk` page extent.
    pub cold_kv_page_bytes: u32,
    /// Logical cold KV page count indexed by `box_payload`.
    pub cold_kv_page_count: u32,
    /// Pre-existing immutable `.blk` hashes already present in the store (zero-copy re-save).
    pub existing_cold_kv_hashes: Vec<PrefixHash>,
    /// Newly spilled raw cold KV page payloads (`each.len() == cold_kv_page_bytes`).
    pub cold_kv_pages: Vec<Vec<u8>>,
}

struct WriteJob {
    meta: DiskCheckpointMeta,
    state_slab: Option<Arc<Vec<u8>>>,
    aux_hidden: Option<Arc<[u16]>>,
    cold_extents: Option<ColdExtentPayload>,
    queued_bytes: usize,
}

type PrefetchJob = (String, Vec<(PrefixHash, usize)>);

#[derive(Default)]
struct WriteQueueState {
    queue: VecDeque<WriteJob>,
    in_flight: Option<WriteJob>,
    prefetch_queue: VecDeque<PrefetchJob>,
    pending_bytes: usize,
    stop: bool,
    busy: bool,
    flush_requested: bool,
    unpersisted_writes: usize,
}

impl WriteQueueState {
    fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.prefetch_queue.is_empty() && !self.flush_requested
    }

    fn iter_pending_newest_first(&self) -> impl Iterator<Item = &WriteJob> {
        self.queue.iter().rev().chain(self.in_flight.iter())
    }
}

#[derive(Default)]
struct PrefetchCache {
    blocks: HashMap<PrefixHash, (Arc<Vec<u8>>, u64)>,
    used_bytes: usize,
    max_bytes: usize,
    clock: u64,
}

impl PrefetchCache {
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
            self.remove_one(victim);
        }
        self.used_bytes = self.used_bytes.saturating_add(sz);
        self.blocks.insert(hash, (Arc::new(payload), self.clock));
    }

    fn remove_one(&mut self, hash: PrefixHash) {
        if let Some((buf, _)) = self.blocks.remove(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(buf.len());
        }
    }
}

#[derive(Default)]
struct StoreCounters {
    hits: Counter,
    stores: Counter,
    dropped_writes: Counter,
    write_errors: Counter,
    blocks_written: Counter,
    blocks_deduped: Counter,
    prefetch_hits: Counter,
}

#[derive(Default)]
struct IndexPublication {
    // A zero-ref block may still belong to the last published index or a mounted guard.
    retired: HashMap<PrefixHash, PoolBlockKind>,
    failed: bool,
}

struct SharedState {
    config: NvmePrefixStoreConfig,
    index_mutex: Mutex<NvmeIndex>,
    pinned_root: Mutex<Option<PrefixHash>>,
    // Active mounted cold-session checkpoint refcounts protecting entries from plan_gc.
    mounted_refs: Mutex<HashMap<PrefixHash, usize>>,
    // Active mounted `.blk`/`.box` block refcounts protecting files from unlink_blocks.
    mounted_block_refs: Mutex<HashMap<PrefixHash, usize>>,
    // The writer and synchronous gc() serialize block changes and publication here.
    publication: Mutex<IndexPublication>,
    read_io: Mutex<DirectBlockIo>,
    prefetch_cache: Mutex<PrefetchCache>,
    queue_mutex: Mutex<WriteQueueState>,
    queue_cv: Condvar,
    flush_cv: Condvar,
    stats: StoreCounters,
}

impl SharedState {
    fn now_s(&self) -> i64 {
        self.config.clock_epoch_s.as_ref().map_or_else(
            || {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs() as i64)
            },
            |clock| clock(),
        )
    }

    fn persist_index(&self) {
        self.publish(&mut lock(&self.publication));
    }

    fn publish(&self, publication: &mut IndexPublication) -> bool {
        let Some((generation, bytes)) = lock(&self.index_mutex).dirty_snapshot() else {
            return true;
        };
        if let Err(err) =
            xedeek_core::write_atomic(&self.config.cache_dir.join("index.bin"), &bytes)
        {
            publication.failed = true;
            self.stats.write_errors.add(1);
            tracing::warn!(error = %err, "L2 NVMe index publication failed");
            return false;
        }
        lock(&self.index_mutex).mark_persisted(generation);
        publication.failed = false;
        self.unlink_blocks(&mut publication.retired);
        true
    }

    fn load_and_clean_disk(&self) -> Result<(), KvError> {
        let dir = &self.config.cache_dir;
        let _ = fs::remove_file(dir.join("index.bin.tmp"));
        let decoded = match fs::read(dir.join("index.bin")) {
            Ok(bytes) => decode_index(&bytes).unwrap_or_default(),
            Err(err) if err.kind() == ErrorKind::NotFound => Vec::new(),
            Err(err) => return Err(err.into()),
        };
        let mut idx = NvmeIndex::new();
        for mut m in decoded {
            if let Some((hash, entries)) = disk_block_entries(dir, &m) {
                m.payload_bytes = entries.iter().map(|&(_, _, sz)| sz).sum();
                idx.insert_loaded(hash, m, &entries);
            } else {
                idx.mark_changed();
            }
        }
        let mut stale = Vec::new();
        walk_files(&dir.join("blocks"), &mut |p| {
            let ext = p.extension().and_then(|e| e.to_str());
            let kind = match ext {
                Some("blk") => Some(PoolBlockKind::Blk),
                Some("box") => Some(PoolBlockKind::Box),
                _ => None,
            };
            let stem = p.file_stem().and_then(|s| s.to_str());
            let live = kind
                .zip(stem.and_then(|s| PrefixHash::from_hex(s).ok()))
                .is_some_and(|(k, h)| idx.block_info(h).is_some_and(|(lk, _)| lk == k));
            if ext == Some("tmp") || (kind.is_some() && !live) {
                stale.push(p.to_path_buf());
            }
        });
        *lock(&self.index_mutex) = idx;
        let mut publication = lock(&self.publication);
        self.plan_gc(&mut publication.retired, None);
        if self.publish(&mut publication) {
            for p in stale {
                let _ = fs::remove_file(p);
            }
        }
        Ok(())
    }

    fn unlink_blocks(&self, blocks: &mut HashMap<PrefixHash, PoolBlockKind>) {
        if blocks.is_empty() {
            return;
        }
        // A restore opens blocks in batches. Wait for a reader admitted before
        // eviction to finish. Later readers validate against the updated index.
        drop(lock(&self.read_io));
        let mounted_blocks: HashSet<PrefixHash> =
            lock(&self.mounted_block_refs).keys().copied().collect();
        let to_remove: Vec<(PrefixHash, PoolBlockKind)> = blocks
            .iter()
            .filter(|&(bh, _)| !mounted_blocks.contains(bh))
            .map(|(&bh, &kind)| (bh, kind))
            .collect();
        if to_remove.is_empty() {
            return;
        }
        {
            let mut pc = lock(&self.prefetch_cache);
            for &(bh, _) in &to_remove {
                pc.remove_one(bh);
            }
        }
        for (bh, kind) in to_remove {
            blocks.remove(&bh);
            let _ = fs::remove_file(pool_block_path(&self.config.cache_dir, bh, kind));
        }
    }

    fn plan_gc(
        &self,
        retired: &mut HashMap<PrefixHash, PoolBlockKind>,
        protected: Option<PrefixHash>,
    ) -> usize {
        let now_s = self.now_s();
        let pinned = *lock(&self.pinned_root);
        let mut idx = lock(&self.index_mutex);
        let mounted: HashSet<PrefixHash> = lock(&self.mounted_refs).keys().copied().collect();
        let (evicted, unlink) = idx.plan_gc(
            now_s,
            self.config.ttl_seconds,
            self.config.max_disk_bytes,
            protected,
            pinned,
            &mounted,
        );
        retired.extend(unlink);
        evicted
    }
}

/// RAII pin keeping a mounted cold checkpoint and its `.blk`/`.box` extents immune to GC
/// while a live session lazily reads cold pages by reference.
pub struct MountedCheckpointGuard {
    shared: Arc<SharedState>,
    hash: PrefixHash,
    checkpoint_gen: u64,
    model_fingerprint: String,
    box_bytes: usize,
    box_block_hashes: Vec<PrefixHash>,
    box_block_lens: Vec<usize>,
    cold_kv_block_hashes: Vec<PrefixHash>,
    cold_kv_page_bytes: usize,
}

impl MountedCheckpointGuard {
    /// Content-addressed prefix hash of the mounted checkpoint.
    #[must_use]
    pub const fn checkpoint_hash(&self) -> PrefixHash {
        self.hash
    }

    /// Monotonic generation ID of the mounted checkpoint.
    #[must_use]
    pub const fn checkpoint_gen(&self) -> u64 {
        self.checkpoint_gen
    }

    /// Content-addressed `.box` block hashes pinned by this guard.
    #[must_use]
    pub fn box_block_hashes(&self) -> &[PrefixHash] {
        &self.box_block_hashes
    }

    /// Content-addressed immutable `.blk` cold KV page hashes pinned by this guard.
    #[must_use]
    pub fn cold_kv_block_hashes(&self) -> &[PrefixHash] {
        &self.cold_kv_block_hashes
    }

    /// Exact unpadded payload byte size of each cold KV `.blk` extent.
    #[must_use]
    pub const fn cold_kv_page_bytes(&self) -> usize {
        self.cold_kv_page_bytes
    }

    /// Reads and verifies the full `.box` metadata payload from NVMe via `DirectBlockIo`.
    pub fn read_box_payload(&self) -> Result<Vec<u8>, KvError> {
        if self.box_bytes == 0 {
            return Ok(Vec::new());
        }
        let reqs: Vec<_> = self
            .box_block_hashes
            .iter()
            .copied()
            .zip(self.box_block_lens.iter().copied())
            .map(|(bh, len)| (bh, PoolBlockKind::Box, len))
            .collect();
        let fetched = {
            let mut io = lock(&self.shared.read_io);
            read_verify_pool_blocks(
                &mut io,
                &self.shared.config.cache_dir,
                &self.model_fingerprint,
                &reqs,
            )?
        };
        let mut out = Vec::with_capacity(self.box_bytes);
        for &bh in &self.box_block_hashes {
            let chunk = fetched
                .get(&bh)
                .ok_or(KvError::NvmeCorruptBlob("missing fetched .box block"))?;
            out.extend_from_slice(chunk);
        }
        Ok(out)
    }

    /// Lazily reads and verifies one cold KV `.blk` extent at `extent_idx` via `DirectBlockIo`.
    pub fn read_cold_kv_block(&self, extent_idx: usize) -> Result<Vec<u8>, KvError> {
        let mut blocks = self.read_cold_kv_blocks(&[extent_idx])?;
        blocks
            .pop()
            .ok_or(KvError::NvmeCorruptBlob("missing cold KV extent payload"))
    }

    /// Lazily reads and verifies a batch of cold KV `.blk` extents via `DirectBlockIo`.
    pub fn read_cold_kv_blocks(&self, extent_indices: &[usize]) -> Result<Vec<Vec<u8>>, KvError> {
        if extent_indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut hashes = Vec::with_capacity(extent_indices.len());
        let mut reqs = Vec::with_capacity(extent_indices.len());
        for &idx in extent_indices {
            let &bh = self
                .cold_kv_block_hashes
                .get(idx)
                .ok_or(KvError::NvmeSizeMismatch(
                    "cold KV extent index out of bounds",
                ))?;
            hashes.push(bh);
            reqs.push((bh, PoolBlockKind::Blk, self.cold_kv_page_bytes));
        }
        let fetched = {
            let mut io = lock(&self.shared.read_io);
            read_verify_pool_blocks(
                &mut io,
                &self.shared.config.cache_dir,
                &self.model_fingerprint,
                &reqs,
            )?
        };
        hashes
            .into_iter()
            .map(|bh| {
                fetched
                    .get(&bh)
                    .cloned()
                    .ok_or(KvError::NvmeCorruptBlob("missing fetched cold KV block"))
            })
            .collect()
    }
}

impl fmt::Debug for MountedCheckpointGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MountedCheckpointGuard")
            .field("hash", &self.hash)
            .field("checkpoint_gen", &self.checkpoint_gen)
            .field("box_blocks", &self.box_block_hashes.len())
            .field("cold_kv_blocks", &self.cold_kv_block_hashes.len())
            .finish_non_exhaustive()
    }
}

fn dec_ref(map: &mut HashMap<PrefixHash, usize>, key: PrefixHash) {
    if let Some(cnt) = map.get_mut(&key) {
        if *cnt <= 1 {
            map.remove(&key);
        } else {
            *cnt -= 1;
        }
    }
}

impl Drop for MountedCheckpointGuard {
    fn drop(&mut self) {
        dec_ref(&mut lock(&self.shared.mounted_refs), self.hash);
        let mut mb = lock(&self.shared.mounted_block_refs);
        for &bh in self
            .box_block_hashes
            .iter()
            .chain(&self.cold_kv_block_hashes)
        {
            dec_ref(&mut mb, bh);
        }
    }
}

/// Persistent L2 NVMe SSD content-addressed KV block pool with batched `O_DIRECT` + `io_uring`
/// I/O, cross-session prefix deduplication, refcounted H-GDSF eviction, linearizable async
/// write-behind read-through, and background prefetch.
pub struct NvmePrefixStore {
    shared: Arc<SharedState>,
    writer_thread: Option<JoinHandle<()>>,
}

impl NvmePrefixStore {
    /// Alignment granularity (4 KiB) for `.blk` pool files.
    pub const DIRECT_IO_ALIGN: usize = DIRECT_IO_ALIGN;

    /// Computes the deterministic 128-bit prefix hash for `(model_fingerprint, tokens)`.
    pub fn compute_prefix_hash(model_fingerprint: &str, tokens: &[i32]) -> PrefixHash {
        PrefixHash::compute(model_fingerprint, tokens)
    }

    /// Opens an [`NvmePrefixStore`] when `cache_dir` is non-empty and `disk_gb > 0.0`.
    pub fn open_optional(
        cache_dir: Option<&Path>,
        disk_gb: f64,
        ttl_hours: f64,
    ) -> Result<Option<Self>, KvError> {
        let Some(dir) = cache_dir.filter(|p| !p.as_os_str().is_empty() && disk_gb > 0.0) else {
            return Ok(None);
        };
        let cfg = NvmePrefixStoreConfig {
            cache_dir: dir.to_path_buf(),
            max_disk_bytes: (disk_gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64,
            ttl_seconds: (ttl_hours.max(0.0) * 3600.0) as i64,
            ..NvmePrefixStoreConfig::default()
        };
        Self::new(cfg).map(Some)
    }

    /// Opens or initializes an [`NvmePrefixStore`] in `config.cache_dir`.
    /// Share one store per directory so all fingerprints use the same index and writer.
    pub fn new(config: NvmePrefixStoreConfig) -> Result<Self, KvError> {
        if config.cache_dir.as_os_str().is_empty() {
            return Err(KvError::NvmeEmptyCacheDir);
        }
        fs::create_dir_all(config.cache_dir.join("blocks"))?;
        let slot = block_disk_bytes(KV_BLOCK_DATA_BYTES);
        let new_io = || DirectBlockIo::new(DIRECT_BLOCK_DEFAULT_QD, slot).map_err(map_io_err);
        let (read_io, worker_io, max_bytes) = (new_io()?, new_io()?, config.prefetch_cache_bytes);
        let shared = Arc::new(SharedState {
            config,
            index_mutex: Mutex::new(NvmeIndex::new()),
            pinned_root: Mutex::new(None),
            mounted_refs: Mutex::new(HashMap::new()),
            mounted_block_refs: Mutex::new(HashMap::new()),
            publication: Mutex::new(IndexPublication::default()),
            read_io: Mutex::new(read_io),
            prefetch_cache: Mutex::new(PrefetchCache {
                max_bytes,
                ..Default::default()
            }),
            queue_mutex: Mutex::new(WriteQueueState::default()),
            queue_cv: Condvar::new(),
            flush_cv: Condvar::new(),
            stats: StoreCounters::default(),
        });
        shared.load_and_clean_disk()?;

        let ws = Arc::clone(&shared);
        let wt = thread::Builder::new()
            .name("xedeek-nvme-writer".into())
            .spawn(move || writer_loop(&ws, worker_io))?;
        Ok(Self {
            shared,
            writer_thread: Some(wt),
        })
    }

    /// Zero-copy asynchronous write-behind store with content-addressed block deduplication.
    pub fn store_async(
        &self,
        meta: DiskCheckpointMeta,
        state_slab: Option<Arc<Vec<u8>>>,
        state_bytes: usize,
        aux_hidden: Option<Arc<[u16]>>,
    ) {
        self.enqueue_write(meta, state_slab, state_bytes, aux_hidden, None);
    }

    /// Asynchronous generation-isolated store persisting an `O(1)` hot state slab alongside
    /// `.box` metadata and immutable `.blk` cold KV page extents.
    pub fn store_cold_async(
        &self,
        meta: DiskCheckpointMeta,
        hot_state_slab: Option<Arc<Vec<u8>>>,
        hot_state_bytes: usize,
        aux_hidden: Option<Arc<[u16]>>,
        extents: ColdExtentPayload,
    ) {
        self.enqueue_write(
            meta,
            hot_state_slab,
            hot_state_bytes,
            aux_hidden,
            Some(extents),
        );
    }

    fn enqueue_write(
        &self,
        mut meta: DiskCheckpointMeta,
        state_slab: Option<Arc<Vec<u8>>>,
        state_bytes: usize,
        aux_hidden: Option<Arc<[u16]>>,
        cold_extents: Option<ColdExtentPayload>,
    ) {
        if meta.tokens.is_empty() {
            return;
        }
        let hash = meta.hash.unwrap_or_else(|| {
            PrefixHash::compute_with_multimodal(
                &meta.model_fingerprint,
                &meta.tokens,
                &meta.multimodal_spans,
            )
        });
        let (aux_n, now) = (
            aux_hidden.as_ref().map_or(0, |a| a.len()),
            self.shared.now_s(),
        );
        meta.token_count = u32::try_from(meta.tokens.len()).unwrap_or(u32::MAX);
        meta.hash = Some(hash);
        meta.block_hashes.clear();
        meta.box_block_hashes.clear();
        meta.cold_kv_block_hashes.clear();
        meta.state_bytes = state_bytes as u64;
        meta.aux_elems = aux_n as u64;
        meta.has_aux = meta.has_aux && aux_n > 0;
        if !meta.has_aux {
            meta.num_aux_layers = 0;
        }
        if let Some(ext) = cold_extents.as_ref() {
            meta.box_bytes = ext.box_payload.len() as u64;
            meta.cold_kv_page_bytes = ext.cold_kv_page_bytes;
            meta.cold_kv_page_count = ext.cold_kv_page_count;
        } else {
            meta.box_bytes = 0;
            meta.cold_kv_page_bytes = 0;
            meta.cold_kv_page_count = 0;
        }
        if meta.created_epoch_s == 0 {
            meta.created_epoch_s = now;
        }
        if meta.last_access_epoch_s == 0 {
            meta.last_access_epoch_s = now;
        }
        meta.hit_count = meta.hit_count.max(1);

        let cold_queued = cold_extents.as_ref().map_or(0, |e| {
            e.box_payload
                .len()
                .saturating_add(e.cold_kv_pages.iter().map(Vec::len).sum())
        });
        let queued_bytes = state_bytes
            .saturating_add(aux_n.saturating_mul(2))
            .saturating_add(cold_queued);
        let mut q = lock(&self.shared.queue_mutex);
        let cfg = &self.shared.config;
        let full = q.stop
            || (cfg.max_pending_writes > 0 && q.queue.len() >= cfg.max_pending_writes)
            || (cfg.max_pending_write_bytes > 0
                && !q.queue.is_empty()
                && (queued_bytes > cfg.max_pending_write_bytes
                    || q.pending_bytes > cfg.max_pending_write_bytes - queued_bytes));
        if full {
            self.shared.stats.dropped_writes.add(1);
            return;
        }
        // Two writes can have identical metadata but different payloads. Keep the
        // identity unique across store reopenings while a caller still holds a lookup.
        static NEXT_WRITE_ID: AtomicU64 = AtomicU64::new(1);
        meta.write_id = NEXT_WRITE_ID.fetch_add(1, Ordering::Relaxed);
        q.pending_bytes = q.pending_bytes.saturating_add(queued_bytes);
        q.queue.push_back(WriteJob {
            meta,
            state_slab,
            aux_hidden,
            cold_extents,
            queued_bytes,
        });
        self.shared.queue_cv.notify_one();
    }

    /// Non-blocking hint to warm all blocks of `meta` into the bounded in-memory prefetch cache.
    pub fn prefetch_session_blocks(&self, meta: &DiskCheckpointMeta) {
        if meta.block_hashes.is_empty() || self.shared.config.prefetch_cache_bytes == 0 {
            return;
        }
        let Ok((_, _, lens)) = meta.validated_block_lens() else {
            return;
        };
        let mut q = lock(&self.shared.queue_mutex);
        if q.stop || q.prefetch_queue.len() >= MAX_PENDING_PREFETCH_JOBS {
            return;
        }
        let blocks = meta.block_hashes.iter().copied().zip(lens).collect();
        q.prefetch_queue
            .push_back((meta.model_fingerprint.clone(), blocks));
        self.shared.queue_cv.notify_one();
    }

    /// Waits for queued writes and prefetches and attempts to publish the dirty index.
    /// A failed publication retains the previous blocks and leaves edits pending for retry.
    pub fn flush(&self) {
        let mut q = lock(&self.shared.queue_mutex);
        q.flush_requested = true;
        self.shared.queue_cv.notify_one();
        while !q.is_idle() || q.busy {
            q = wait_cv(&self.shared.flush_cv, q);
        }
    }

    /// Returns `true` if an exact non-expired checkpoint for `(model_fingerprint, tokens, spans)` is
    /// already indexed or queued for write, satisfying `need_next_token` and `need_aux`.
    pub fn has_exact(
        &self,
        model_fingerprint: &str,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        need_next_token: bool,
        need_aux: bool,
    ) -> bool {
        if tokens.is_empty() {
            return false;
        }
        let hash = PrefixHash::compute_with_multimodal(model_fingerprint, tokens, spans);
        let (now_s, ttl) = (self.shared.now_s(), self.shared.config.ttl_seconds);
        let satisfies = |m: &DiskCheckpointMeta| -> bool {
            m.model_fingerprint == model_fingerprint
                && m.multimodal_spans == spans
                && !is_expired(m, now_s, ttl)
                && (!need_next_token || m.has_next_token)
                && (!need_aux || m.has_aux)
        };
        if lock(&self.shared.queue_mutex)
            .iter_pending_newest_first()
            .any(|j| j.meta.hash == Some(hash) && satisfies(&j.meta))
        {
            return true;
        }
        lock(&self.shared.index_mutex)
            .get(hash)
            .is_some_and(satisfies)
    }

    /// Finds the longest non-expired exact prefix match across pending writes and the index.
    #[expect(
        clippy::too_many_arguments,
        reason = "public prefix store lookup API forwarding query criteria and multimodal spans"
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
    ) -> Option<DiskCheckpointMeta> {
        let (now_s, ttl_seconds) = (self.shared.now_s(), self.shared.config.ttl_seconds);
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
        // Check pending write-behind jobs first (never nested with `index_mutex`).
        let mut best: Option<((usize, usize), DiskCheckpointMeta)> = None;
        {
            let wq = lock(&self.shared.queue_mutex);
            for job in wq.iter_pending_newest_first() {
                if let Some(key) = score_prefix_candidate(&job.meta, &q) {
                    if best.as_ref().is_none_or(|(bk, _)| key > *bk)
                        && tokens.starts_with(&job.meta.tokens)
                    {
                        best = Some((key, job.meta.clone()));
                    }
                }
            }
        }
        if let Some(indexed) = lock(&self.shared.index_mutex).find_longest_prefix(
            model_fingerprint,
            tokens,
            spans,
            need_logits,
            need_aux,
            min_auxless_len,
            auxless_penalty_tokens,
            now_s,
            ttl_seconds,
        ) {
            if let Some(key) = score_prefix_candidate(&indexed, &q) {
                if best.as_ref().is_none_or(|(bk, _)| key > *bk) {
                    best = Some((key, indexed));
                }
            }
        }
        best.map(|(_, m)| m)
    }

    /// Concurrently reads and verifies all `.blk` blocks of `meta` into `dst_state` and `dst_aux`,
    /// serving pending in-flight writes directly for linearizable read-your-writes consistency.
    /// Eviction or loss of a pending write before admission is a cache miss (`NotFound`).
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
        if self.try_load_pending(hash, meta, dst_state, state_bytes, dst_aux.as_deref_mut())? {
            return Ok(());
        }

        // A queued write can commit, fail or be superseded between lookup and load.
        // Only its own committed blocks can be paired with the caller's next token.
        let committed;
        let meta = if meta.block_hashes.is_empty() {
            committed = lock(&self.shared.index_mutex)
                .get(hash)
                .filter(|entry| entry.write_id == meta.write_id)
                .cloned()
                .ok_or_else(|| {
                    std::io::Error::new(ErrorKind::NotFound, "NVMe write no longer available")
                })?;
            &committed
        } else {
            meta
        };

        let (file_state, aux_b, lens) = meta.validated_block_lens()?;
        let sz_err = KvError::NvmeSizeMismatch;
        if file_state > state_bytes || file_state > dst_state.len() {
            return Err(sz_err("state destination slice smaller than checkpoint"));
        }
        if dst_aux
            .as_ref()
            .is_some_and(|a| a.len().saturating_mul(2) != aux_b)
        {
            return Err(sz_err("aux destination slice length mismatch"));
        }

        let state_blocks = file_state.div_ceil(KV_BLOCK_DATA_BYTES);
        let needed = if dst_aux.is_some() {
            meta.block_hashes.len()
        } else {
            state_blocks
        };
        let t0 = Instant::now();
        let blocks = self.fetch_committed_blocks(hash, meta, &lens, needed)?;
        scatter_loaded_blocks(
            &meta.block_hashes,
            &blocks,
            &mut dst_state[..file_state],
            dst_aux,
            (state_blocks, needed),
        )?;

        if blocks.pf_hits > 0 {
            self.shared.stats.prefetch_hits.add(blocks.pf_hits);
        }
        self.shared.stats.hits.add(1);
        lock(&self.shared.index_mutex).record_hit(hash, self.shared.now_s());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            tokens = meta.token_count,
            blocks_read = blocks.fetched.len(),
            prefetch_hits = blocks.pf_hits,
            elapsed_ms = format_args!("{ms:.1}"),
            "L2 NVMe block pool restore complete"
        );
        Ok(())
    }

    fn try_load_pending(
        &self,
        hash: PrefixHash,
        meta: &DiskCheckpointMeta,
        dst_state: &mut [u8],
        state_bytes: usize,
        dst_aux: Option<&mut [u16]>,
    ) -> Result<bool, KvError> {
        if !meta.block_hashes.is_empty() {
            return Ok(false);
        }
        // A disk match names exact blocks. A newer queued checkpoint with the
        // same prefix may carry different state and auxiliary metadata.
        let pending = {
            let wq = lock(&self.shared.queue_mutex);
            let found = wq
                .iter_pending_newest_first()
                .find(|j| j.meta == *meta)
                .map(|j| {
                    (
                        j.meta.state_bytes as usize,
                        j.state_slab.clone(),
                        j.aux_hidden.clone(),
                    )
                });
            found
        };
        let Some((p_state_len, slab_opt, aux_opt)) = pending else {
            return Ok(false);
        };
        let sz_err = KvError::NvmeSizeMismatch;
        if p_state_len > state_bytes || p_state_len > dst_state.len() {
            return Err(sz_err("state destination slice smaller than checkpoint"));
        }
        if let Some(slab) = slab_opt {
            let copy_len = p_state_len.min(slab.len());
            dst_state[..copy_len].copy_from_slice(&slab[..copy_len]);
            if copy_len < p_state_len {
                dst_state[copy_len..p_state_len].fill(0);
            }
        } else {
            dst_state[..p_state_len].fill(0);
        }
        if let Some(dst_a) = dst_aux {
            let Some(src_a) = aux_opt.as_deref() else {
                return Err(sz_err("aux destination slice length mismatch"));
            };
            if src_a.len() != dst_a.len() {
                return Err(sz_err("aux destination slice length mismatch"));
            }
            dst_a.copy_from_slice(src_a);
        }
        self.shared.stats.hits.add(1);
        lock(&self.shared.index_mutex).record_hit(hash, self.shared.now_s());
        Ok(true)
    }

    fn fetch_committed_blocks(
        &self,
        hash: PrefixHash,
        meta: &DiskCheckpointMeta,
        lens: &[usize],
        needed: usize,
    ) -> Result<FetchedBlocks, KvError> {
        let (mut cached, mut missing, mut pf_hits) = (vec![None; needed], Vec::new(), 0u64);
        {
            let mut pc = lock(&self.shared.prefetch_cache);
            for (slot, (&bh, &len)) in cached.iter_mut().zip(meta.block_hashes.iter().zip(lens)) {
                if let Some(buf) = pc.get(bh).filter(|b| b.len() == len) {
                    *slot = Some(buf);
                    pf_hits += 1;
                } else {
                    missing.push((bh, len));
                }
            }
        }
        let fetched = if missing.is_empty() {
            HashMap::new()
        } else {
            let mut io = lock(&self.shared.read_io);
            // Pair admission with the reader barrier in unlink_blocks(). Cached
            // payloads already have their own Arc and need no disk protection.
            let live = lock(&self.shared.index_mutex)
                .get(hash)
                .is_some_and(|current| current.block_hashes == meta.block_hashes);
            if !live {
                return Err(
                    std::io::Error::new(ErrorKind::NotFound, "NVMe checkpoint evicted").into(),
                );
            }
            let dir = &self.shared.config.cache_dir;
            read_verify_blocks(&mut io, dir, &meta.model_fingerprint, &missing)?
        };
        Ok(FetchedBlocks {
            cached,
            fetched,
            pf_hits,
        })
    }

    /// Mounts a cold checkpoint's `.box` and `.blk` extents by reference and returns an RAII
    /// [`MountedCheckpointGuard`] preventing `plan_gc` / `unlink_blocks` from removing them
    /// while the session is live.
    pub fn mount_cold_extents(
        &self,
        meta: &DiskCheckpointMeta,
    ) -> Result<MountedCheckpointGuard, KvError> {
        let hash = meta
            .hash
            .ok_or_else(|| KvError::NvmeInvalidHash(String::new()))?;
        if meta.block_hashes.is_empty() && meta.box_block_hashes.is_empty() {
            self.flush();
        }
        let idx = lock(&self.shared.index_mutex);
        let entry = idx
            .get(hash)
            .filter(|e| meta.checkpoint_gen == 0 || e.checkpoint_gen == meta.checkpoint_gen)
            .ok_or_else(|| {
                std::io::Error::new(ErrorKind::NotFound, "NVMe cold checkpoint not available")
            })?;
        if !entry.has_cold_extents() {
            return Err(KvError::NvmeCorruptBlob(
                "checkpoint has no cold extents to mount",
            ));
        }
        let (box_bytes, box_block_lens) = entry.validated_box_lens()?;
        let _ = entry.validated_cold_kv_lens()?;
        *lock(&self.shared.mounted_refs).entry(hash).or_insert(0) += 1;
        {
            let mut mb = lock(&self.shared.mounted_block_refs);
            for &bh in entry
                .box_block_hashes
                .iter()
                .chain(&entry.cold_kv_block_hashes)
            {
                *mb.entry(bh).or_insert(0) += 1;
            }
        }
        Ok(MountedCheckpointGuard {
            shared: Arc::clone(&self.shared),
            hash,
            checkpoint_gen: entry.checkpoint_gen,
            model_fingerprint: entry.model_fingerprint.clone(),
            box_bytes,
            box_block_hashes: entry.box_block_hashes.clone(),
            box_block_lens,
            cold_kv_block_hashes: entry.cold_kv_block_hashes.clone(),
            cold_kv_page_bytes: entry.cold_kv_page_bytes as usize,
        })
    }

    /// Number of distinct checkpoints currently pinned by active [`MountedCheckpointGuard`]s.
    pub fn mounted_checkpoint_count(&self) -> usize {
        lock(&self.shared.mounted_refs).len()
    }

    /// Returns `true` if `hash` currently has at least one live [`MountedCheckpointGuard`].
    pub fn is_checkpoint_mounted(&self, hash: PrefixHash) -> bool {
        lock(&self.shared.mounted_refs).contains_key(&hash)
    }

    /// Evicts expired and lowest-utility H-GDSF entries until within `max_disk_bytes`.
    pub fn gc(&self) -> usize {
        let mut publication = lock(&self.shared.publication);
        let evicted = self.shared.plan_gc(&mut publication.retired, None);
        self.shared.publish(&mut publication);
        // Re-attempt unlink of any previously deferred blocks whose mount guards dropped.
        if !publication.failed {
            self.shared.unlink_blocks(&mut publication.retired);
        }
        evicted
    }
    /// Pins (or unpins with `None`) a conversation root checkpoint against TTL and H-GDSF eviction.
    pub fn set_pinned_root(&self, hash: Option<PrefixHash>) {
        *lock(&self.shared.pinned_root) = hash;
    }
    /// Returns the currently pinned root checkpoint hash, if any.
    pub fn pinned_root(&self) -> Option<PrefixHash> {
        *lock(&self.shared.pinned_root)
    }
    /// Number of cached checkpoints currently in the L2 NVMe index.
    pub fn entries(&self) -> usize {
        lock(&self.shared.index_mutex).len()
    }
    /// Total unique `.blk` disk usage in bytes tracked by the L2 NVMe index.
    pub fn disk_bytes(&self) -> u64 {
        lock(&self.shared.index_mutex).total_disk_bytes()
    }
    /// Number of unique `.blk` files currently live in the content-addressed block pool.
    pub fn unique_blocks(&self) -> usize {
        lock(&self.shared.index_mutex).unique_blocks()
    }
    /// Total successful `load_blob` hits.
    pub fn hits(&self) -> u64 {
        self.shared.stats.hits.get()
    }
    /// Total completed background checkpoint stores.
    pub fn stores(&self) -> u64 {
        self.shared.stats.stores.get()
    }
    /// Total new `.blk` blocks physically written to SSD.
    pub fn blocks_written(&self) -> u64 {
        self.shared.stats.blocks_written.get()
    }
    /// Total block writes skipped via cross-session / incremental content deduplication.
    pub fn blocks_deduped(&self) -> u64 {
        self.shared.stats.blocks_deduped.get()
    }
    /// Total block reads satisfied directly from the background prefetch cache.
    pub fn prefetch_hits(&self) -> u64 {
        self.shared.stats.prefetch_hits.get()
    }
    /// Configured cache root directory.
    pub fn cache_dir(&self) -> &Path {
        &self.shared.config.cache_dir
    }
}

impl fmt::Debug for NvmePrefixStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.shared.stats;
        f.debug_struct("NvmePrefixStore")
            .field("cache_dir", &self.shared.config.cache_dir)
            .field("hits", &s.hits.get())
            .field("stores", &s.stores.get())
            .field("blocks_written", &s.blocks_written.get())
            .field("blocks_deduped", &s.blocks_deduped.get())
            .field("prefetch_hits", &s.prefetch_hits.get())
            .field("dropped_writes", &s.dropped_writes.get())
            .field("write_errors", &s.write_errors.get())
            .finish_non_exhaustive()
    }
}

impl Drop for NvmePrefixStore {
    fn drop(&mut self) {
        lock(&self.shared.queue_mutex).stop = true;
        self.shared.queue_cv.notify_all();
        if let Some(handle) = self.writer_thread.take() {
            let _ = handle.join();
        }
        self.shared.persist_index();
    }
}

enum WorkerTask {
    Write(Box<WriteJob>),
    Prefetch(PrefetchJob),
    Flush,
}

struct FetchedBlocks {
    cached: Vec<Option<Arc<Vec<u8>>>>,
    fetched: HashMap<PrefixHash, Vec<u8>>,
    pf_hits: u64,
}

fn scatter_loaded_blocks(
    block_hashes: &[PrefixHash],
    blocks: &FetchedBlocks,
    mut dst_state: &mut [u8],
    dst_aux: Option<&mut [u16]>,
    (state_blocks, needed): (usize, usize),
) -> Result<(), KvError> {
    let resolve = |i: usize| -> Result<&[u8], KvError> {
        let opt = blocks.cached[i]
            .as_deref()
            .or_else(|| blocks.fetched.get(&block_hashes[i]));
        opt.map(Vec::as_slice)
            .ok_or(KvError::NvmeCorruptBlob("missing fetched block payload"))
    };
    for i in 0..state_blocks {
        let p = resolve(i)?;
        let (head, rest) = dst_state.split_at_mut(p.len());
        head.copy_from_slice(p);
        dst_state = rest;
    }
    if let Some(mut aux_rem) = dst_aux {
        for i in state_blocks..needed {
            let (pairs, rem) = resolve(i)?.as_chunks::<2>();
            let ok = rem.is_empty() && pairs.len() <= aux_rem.len();
            check_blk!(ok, "aux block payload alignment mismatch");
            let (head, rest) = aux_rem.split_at_mut(pairs.len());
            for (out, &le) in head.iter_mut().zip(pairs) {
                *out = u16::from_le_bytes(le);
            }
            aux_rem = rest;
        }
    }
    Ok(())
}

fn writer_loop(shared: &SharedState, mut worker_io: DirectBlockIo) {
    loop {
        let task = {
            let mut q = lock(&shared.queue_mutex);
            if let Some(job) = q.queue.pop_front() {
                q.pending_bytes = q.pending_bytes.saturating_sub(job.queued_bytes);
                q.in_flight = Some(WriteJob {
                    meta: job.meta.clone(),
                    state_slab: job.state_slab.clone(),
                    aux_hidden: job.aux_hidden.clone(),
                    cold_extents: None,
                    queued_bytes: 0,
                });
                q.busy = true;
                WorkerTask::Write(Box::new(job))
            } else if let Some(pjob) = q.prefetch_queue.pop_front() {
                q.busy = true;
                WorkerTask::Prefetch(pjob)
            } else if q.flush_requested {
                WorkerTask::Flush
            } else if q.stop {
                return;
            } else if q.unpersisted_writes > 0 {
                let (mut q, res) = shared
                    .queue_cv
                    .wait_timeout(q, INDEX_DEBOUNCE)
                    .unwrap_or_else(PoisonError::into_inner);
                if res.timed_out() && q.is_idle() && !q.stop {
                    q.unpersisted_writes = 0;
                    drop(q);
                    shared.persist_index();
                }
                continue;
            } else {
                drop(wait_cv(&shared.queue_cv, q));
                continue;
            }
        };

        let wrote = match task {
            WorkerTask::Write(job) => Some(process_write_job(shared, &mut worker_io, *job)),
            WorkerTask::Prefetch((fp, blocks)) => {
                let _guard = lock(&shared.publication);
                let to_read: Vec<_> = {
                    let pc = lock(&shared.prefetch_cache);
                    blocks
                        .into_iter()
                        .filter(|&(bh, _)| !pc.contains(bh))
                        .collect()
                };
                if !to_read.is_empty() {
                    let dir = &shared.config.cache_dir;
                    if let Ok(v) = read_verify_blocks(&mut worker_io, dir, &fp, &to_read) {
                        let mut pc = lock(&shared.prefetch_cache);
                        for (bh, p) in v {
                            pc.insert(bh, p);
                        }
                    }
                }
                None
            }
            WorkerTask::Flush => {
                shared.persist_index();
                let mut q = lock(&shared.queue_mutex);
                q.unpersisted_writes = 0;
                q.flush_requested = false;
                shared.flush_cv.notify_all();
                continue;
            }
        };

        let mut q = lock(&shared.queue_mutex);
        q.in_flight = None;
        q.busy = false;
        if let Some(ok) = wrote {
            q.unpersisted_writes += usize::from(ok);
            // Batch index publication and reclamation until the queue drains or a batch fills.
            let flush_idx = q.unpersisted_writes >= INDEX_PERSIST_BATCH
                || (q.unpersisted_writes > 0 && q.queue.is_empty());
            if flush_idx {
                q.unpersisted_writes = 0;
                drop(q);
                shared.persist_index();
                q = lock(&shared.queue_mutex);
            }
        }
        if q.is_idle() {
            shared.flush_cv.notify_all();
        }
    }
}

fn build_chunks<'a>(
    state: &'a [u8],
    state_bytes: usize,
    aux: Option<&[u16]>,
) -> Vec<Cow<'a, [u8]>> {
    let aux_b = aux.map_or(0, |a| a.len().saturating_mul(2));
    let cap = state_bytes.div_ceil(KV_BLOCK_DATA_BYTES) + aux_b.div_ceil(KV_BLOCK_DATA_BYTES);
    let mut out = Vec::with_capacity(cap);
    for off in (0..state_bytes).step_by(KV_BLOCK_DATA_BYTES) {
        let len = (state_bytes - off).min(KV_BLOCK_DATA_BYTES);
        if off + len <= state.len() {
            out.push(Cow::Borrowed(&state[off..off + len]));
        } else {
            let mut pad = vec![0u8; len];
            let avail = state.len().saturating_sub(off);
            pad[..avail].copy_from_slice(&state[off..off + avail]);
            out.push(Cow::Owned(pad));
        }
    }
    if let Some(a) = aux {
        for s in a.chunks(KV_BLOCK_DATA_BYTES / 2) {
            out.push(Cow::Owned(s.iter().flat_map(|v| v.to_le_bytes()).collect()));
        }
    }
    out
}

fn build_box_chunks(payload: &[u8]) -> Vec<&[u8]> {
    if payload.is_empty() {
        return Vec::new();
    }
    payload.chunks(KV_BLOCK_DATA_BYTES).collect()
}

struct PreparedWriteBlocks<'a> {
    state_hashes: Vec<PrefixHash>,
    box_hashes: Vec<PrefixHash>,
    cold_kv_hashes: Vec<PrefixHash>,
    existing_cold_hashes: Vec<PrefixHash>,
    all_entries: Vec<(PrefixHash, PoolBlockKind, u64)>,
    new_payloads: Vec<(PrefixHash, PoolBlockKind, &'a [u8])>,
}

fn prepare_write_blocks<'a>(
    fp: &str,
    state_chunks: &'a [Cow<'a, [u8]>],
    cold_extents: Option<&'a ColdExtentPayload>,
) -> Result<PreparedWriteBlocks<'a>, KvError> {
    let mut state_hashes = Vec::with_capacity(state_chunks.len());
    let mut all_entries = Vec::with_capacity(state_chunks.len());
    let mut new_payloads = Vec::with_capacity(state_chunks.len());
    for c in state_chunks {
        let bh = PrefixHash::compute_block(fp, c);
        state_hashes.push(bh);
        all_entries.push((bh, PoolBlockKind::Blk, block_disk_bytes(c.len()) as u64));
        new_payloads.push((bh, PoolBlockKind::Blk, c.as_ref()));
    }
    let Some(ext) = cold_extents else {
        return Ok(PreparedWriteBlocks {
            state_hashes,
            box_hashes: Vec::new(),
            cold_kv_hashes: Vec::new(),
            existing_cold_hashes: Vec::new(),
            all_entries,
            new_payloads,
        });
    };
    let box_chunks = build_box_chunks(&ext.box_payload);
    let mut box_hashes = Vec::with_capacity(box_chunks.len());
    for c in box_chunks {
        let bh = PrefixHash::compute_box(fp, c);
        box_hashes.push(bh);
        all_entries.push((bh, PoolBlockKind::Box, block_disk_bytes(c.len()) as u64));
        new_payloads.push((bh, PoolBlockKind::Box, c));
    }
    let exp_pb = ext.cold_kv_page_bytes as usize;
    let total_cold = ext.existing_cold_kv_hashes.len() + ext.cold_kv_pages.len();
    if total_cold > 0 && !(1..=KV_BLOCK_DATA_BYTES).contains(&exp_pb) {
        return Err(KvError::NvmeSizeMismatch("invalid cold_kv_page_bytes"));
    }
    let mut cold_kv_hashes = Vec::with_capacity(total_cold);
    for &bh in &ext.existing_cold_kv_hashes {
        cold_kv_hashes.push(bh);
        all_entries.push((bh, PoolBlockKind::Blk, block_disk_bytes(exp_pb) as u64));
    }
    for page in &ext.cold_kv_pages {
        if page.len() != exp_pb {
            return Err(KvError::NvmeSizeMismatch(
                "cold KV page length does not match cold_kv_page_bytes",
            ));
        }
        let bh = PrefixHash::compute_block(fp, page);
        cold_kv_hashes.push(bh);
        all_entries.push((bh, PoolBlockKind::Blk, block_disk_bytes(exp_pb) as u64));
        new_payloads.push((bh, PoolBlockKind::Blk, page.as_slice()));
    }
    Ok(PreparedWriteBlocks {
        state_hashes,
        box_hashes,
        cold_kv_hashes,
        existing_cold_hashes: ext.existing_cold_kv_hashes.clone(),
        all_entries,
        new_payloads,
    })
}

fn existing_cold_extents_present(
    shared: &SharedState,
    retired: &HashMap<PrefixHash, PoolBlockKind>,
    hashes: &[PrefixHash],
) -> bool {
    if hashes.is_empty() {
        return true;
    }
    let idx = lock(&shared.index_mutex);
    hashes.iter().all(|bh| {
        idx.block_info(*bh)
            .is_some_and(|(k, _)| k == PoolBlockKind::Blk)
            || retired.get(bh) == Some(&PoolBlockKind::Blk)
    })
}

fn process_write_job(
    shared: &SharedState,
    worker_io: &mut DirectBlockIo,
    mut job: WriteJob,
) -> bool {
    let (t0, tokens) = (Instant::now(), job.meta.token_count);
    let hash = job.meta.hash.expect("store_async populates meta.hash");
    let aux = if job.meta.has_aux {
        job.aux_hidden.as_deref()
    } else {
        None
    };
    let state = job.state_slab.as_deref().map_or(&[][..], Vec::as_slice);
    let chunks = build_chunks(state, job.meta.state_bytes as usize, aux);
    let fp = &job.meta.model_fingerprint;
    let prepared = match prepare_write_blocks(fp, &chunks, job.cold_extents.as_ref()) {
        Ok(p) => p,
        Err(err) => {
            shared.stats.write_errors.add(1);
            tracing::warn!(%hash, error = %err, "L2 NVMe cold extent preparation failed");
            return false;
        }
    };

    // A later write in this batch can reference a retired block again. Reuse the
    // existing file and cancel retirement only after all missing writes succeed.
    let mut publication = lock(&shared.publication);
    if !existing_cold_extents_present(shared, &publication.retired, &prepared.existing_cold_hashes)
    {
        shared.stats.write_errors.add(1);
        tracing::warn!(%hash, "L2 NVMe existing cold KV extent missing");
        return false;
    }
    let missing_blocks = |retired: &HashMap<PrefixHash, PoolBlockKind>| {
        let idx = lock(&shared.index_mutex);
        let mut seen = HashSet::new();
        prepared
            .new_payloads
            .iter()
            .copied()
            .filter(|&(bh, _, _)| {
                !idx.has_block(bh) && !retired.contains_key(&bh) && seen.insert(bh)
            })
            .collect::<Vec<_>>()
    };
    let mut to_write = missing_blocks(&publication.retired);
    // Retired files no longer count against the live quota. Until publication
    // recovers, only accept checkpoints that reuse existing files.
    if publication.failed && !to_write.is_empty() {
        if !shared.publish(&mut publication) {
            shared.stats.dropped_writes.add(1);
            return false;
        }
        // Publishing may have reclaimed a block this checkpoint also needs.
        to_write = missing_blocks(&publication.retired);
    }
    if let Err(err) = write_pool_blocks(worker_io, &shared.config.cache_dir, &to_write) {
        shared.stats.write_errors.add(1);
        tracing::warn!(%hash, error = %err, "L2 NVMe block batch write failed");
        return false;
    }
    let written = to_write.len() as u64;
    let total_blocks = prepared.all_entries.len() as u64;
    let deduped = total_blocks.saturating_sub(written);
    let PreparedWriteBlocks {
        state_hashes,
        box_hashes,
        cold_kv_hashes,
        all_entries,
        ..
    } = prepared;
    drop(chunks);
    drop((job.state_slab, job.aux_hidden, job.cold_extents));

    for &(bh, _, _) in &all_entries {
        publication.retired.remove(&bh);
    }
    job.meta.block_hashes = state_hashes;
    job.meta.box_block_hashes = box_hashes;
    job.meta.cold_kv_block_hashes = cold_kv_hashes;
    job.meta.payload_bytes = all_entries.iter().map(|&(_, _, sz)| sz).sum();
    publication
        .retired
        .extend(lock(&shared.index_mutex).upsert_written(hash, job.meta, &all_entries));
    shared.plan_gc(&mut publication.retired, Some(hash));
    drop(publication);
    shared.stats.blocks_written.add(written);
    shared.stats.blocks_deduped.add(deduped);
    shared.stats.stores.add(1);
    let (unique_blocks, disk_bytes) = {
        let idx = lock(&shared.index_mutex);
        (idx.unique_blocks(), idx.total_disk_bytes())
    };
    let (disk_mb, ms) = (
        disk_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    tracing::info!(
        tokens,
        blocks_written = written,
        blocks_deduped = deduped,
        unique_blocks,
        disk_mb = format_args!("{disk_mb:.1}"),
        elapsed_ms = format_args!("{ms:.1}"),
        "L2 NVMe block pool store complete"
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(dir: &Path, max_disk_bytes: u64) -> NvmePrefixStore {
        NvmePrefixStore::new(NvmePrefixStoreConfig {
            cache_dir: dir.to_path_buf(),
            max_disk_bytes,
            clock_epoch_s: Some(Arc::new(|| 100)),
            ..Default::default()
        })
        .unwrap()
    }

    // The state and aux sections deliberately reference the same physical block.
    fn enqueue(store: &NvmePrefixStore, value: u16) {
        enqueue_pair(store, value, value);
    }

    fn enqueue_pair(store: &NvmePrefixStore, state: u16, aux: u16) {
        let mut meta = DiskCheckpointMeta::new("fp", vec![1], 2);
        meta.has_aux = true;
        store.store_async(
            meta,
            Some(Arc::new(state.to_le_bytes().to_vec())),
            2,
            Some(Arc::from([aux])),
        );
    }

    fn lookup(store: &NvmePrefixStore) -> DiskCheckpointMeta {
        store
            .find_longest_prefix("fp", &[1, 2], &[], false, false, 0, 0)
            .unwrap()
    }

    fn read(store: &NvmePrefixStore, meta: &DiskCheckpointMeta) -> (u16, u16) {
        let (mut state, mut aux) = ([0; 2], [0]);
        store
            .load_blob(meta, &mut state, 2, Some(&mut aux))
            .unwrap();
        (u16::from_le_bytes(state), aux[0])
    }

    // Rename of a regular file over a directory fails even when tests run as root.
    fn block_publication(dir: &Path) {
        let index = dir.join("index.bin");
        fs::rename(&index, dir.join("previous.bin")).unwrap();
        fs::create_dir(index).unwrap();
    }

    fn restore_index(dir: &Path) {
        let index = dir.join("index.bin");
        fs::remove_dir(&index).unwrap();
        fs::rename(dir.join("previous.bin"), index).unwrap();
    }

    fn assert_io_not_found(res: Result<(), KvError>) {
        let Err(KvError::Io(err)) = res else {
            panic!("expected KvError::Io(NotFound), got {res:?}");
        };
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn pending_lookup_never_reads_another_write_for_the_same_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        let store = open(tmp.path(), u64::MAX);
        let writer = lock(&store.shared.publication);
        enqueue(&store, 10);
        let first = lookup(&store);
        enqueue(&store, 20);
        let second = lookup(&store);
        assert_eq!(read(&store, &first), (10, 10));
        assert_eq!(read(&store, &second), (20, 20));
        drop(writer);
        store.flush();
        assert_eq!(read(&store, &second), (20, 20));
        assert_io_not_found(store.load_blob(&first, &mut [0; 2], 2, None));
    }

    #[test]
    fn dropped_overwrite_cannot_pair_new_token_with_previous_state() {
        let tmp = tempfile::tempdir().unwrap();
        let store = open(tmp.path(), u64::MAX);
        enqueue(&store, 10);
        store.flush();
        block_publication(tmp.path());
        enqueue(&store, 20);
        store.flush();

        let writer = lock(&store.shared.publication);
        let mut meta = DiskCheckpointMeta::new("fp", vec![1], 2);
        meta.has_next_token = true;
        meta.next_token = 123;
        store.store_async(meta, Some(Arc::new(30u16.to_le_bytes().to_vec())), 2, None);
        let pending = lookup(&store);
        assert_eq!(pending.next_token, 123);
        drop(writer);
        store.flush();

        assert_io_not_found(store.load_blob(&pending, &mut [0; 2], 2, None));
        assert_eq!(read(&store, &lookup(&store)), (20, 20));
    }

    #[test]
    fn failed_overwrite_leaves_previous_checkpoint_recoverable_on_restart() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let store = open(dir, u64::MAX);
        enqueue(&store, 10);
        store.flush();
        let old = lookup(&store);

        block_publication(dir);
        let writer = lock(&store.shared.publication);
        enqueue(&store, 20);
        assert_eq!(read(&store, &old), (10, 10));
        assert_eq!(read(&store, &lookup(&store)), (20, 20));
        drop(writer);
        store.flush();
        let orphan = block_path(dir, lookup(&store).block_hashes[0]);
        assert!(orphan.is_file());
        drop(store);

        restore_index(dir);
        let reopened = open(dir, u64::MAX);
        assert_eq!(read(&reopened, &lookup(&reopened)), (10, 10));
        assert!(!orphan.exists());
    }

    #[test]
    fn failed_publication_bounds_new_blocks_until_writes_can_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let quota = 2 * block_disk_bytes(2) as u64;
        let store = open(dir, quota);
        enqueue(&store, 10);
        store.flush();
        let published = block_path(dir, lookup(&store).block_hashes[0]);

        block_publication(dir);
        enqueue(&store, 20);
        store.flush();
        let pending = block_path(dir, lookup(&store).block_hashes[0]);
        enqueue(&store, 30);
        store.flush();
        enqueue(&store, 40);
        store.flush();
        assert_eq!(store.blocks_written(), 2);
        assert!(published.is_file() && pending.is_file());
        assert!(!block_path(dir, PrefixHash::compute_block("fp", &30u16.to_le_bytes())).exists());
        assert_eq!(read(&store, &lookup(&store)), (20, 20));

        // The first write after recovery also needs the block retired by the retry.
        restore_index(dir);
        enqueue_pair(&store, 30, 10);
        store.flush();
        assert!(published.is_file() && !pending.exists());
        drop(store);
        let reopened = open(dir, quota);
        assert_eq!(read(&reopened, &lookup(&reopened)), (30, 10));
    }

    #[test]
    fn reusing_retired_block_before_retry_cancels_its_removal() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let store = open(dir, u64::MAX);
        enqueue(&store, 10);
        store.flush();
        block_publication(dir);
        enqueue(&store, 20);
        store.flush();
        let obsolete = block_path(dir, lookup(&store).block_hashes[0]);
        enqueue(&store, 10);
        store.flush();
        restore_index(dir);
        store.flush();

        assert_eq!(store.blocks_written(), 2);
        assert_eq!(read(&store, &lookup(&store)), (10, 10));
        assert!(!obsolete.exists());
    }

    #[test]
    fn gc_defers_unlink_until_index_retry_succeeds() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        // The writer protects its newest checkpoint until an explicit GC.
        let store = open(dir, 0);
        enqueue(&store, 10);
        store.flush();
        let old = lookup(&store);
        let block = block_path(dir, old.block_hashes[0]);
        block_publication(dir);
        assert_eq!(store.gc(), 1);
        assert!(block.is_file());
        assert!(store.load_blob(&old, &mut [0; 2], 2, None).is_err());

        restore_index(dir);
        store.flush();
        let bytes = fs::read(dir.join("index.bin")).unwrap();
        assert_eq!(decode_index(&bytes).unwrap(), []);
        assert!(!block.exists());
    }
}
