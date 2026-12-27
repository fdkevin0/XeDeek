//! Shared L2 NVMe `DirectBlockIo` prefix state cache, chunked pinned-host D2H/H2D staging
//! helpers, and L1 resident longest-common-prefix helper for `CausalTarget` model runners.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::api::MultimodalSpanKey;

use crate::causal_target::{DevSlice, PrefixRestore};
use crate::kv::paged::PagedKvDevice;
use crate::kv::{DiskCheckpointMeta, NvmePrefixStore, KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::EngineError;

/// Reusable pinned staging cap for L2 NVMe D2H/H2D transfers (`16 MiB`).
pub(crate) const NVME_STAGE_CAP_BYTES: usize = 16 * 1024 * 1024;

/// Default L2 NVMe prefix cache disk quota in GiB for standalone runner options.
pub(crate) const DEFAULT_NVME_CACHE_DISK_GB: f64 = 32.0;
/// Default L2 NVMe prefix cache TTL in hours for standalone runner options.
pub(crate) const DEFAULT_NVME_CACHE_TTL_HOURS: f64 = 72.0;

/// Thin model-agnostic L2 NVMe prefix state cache backed by [`NvmePrefixStore`].
///
/// Holds zero persistent KV data in host RAM; checkpoints stream between VRAM and the
/// content-addressed `1 MiB` `O_DIRECT` + `io_uring` `.blk` pool via a small reusable pinned
/// staging buffer.
pub(crate) struct NvmeStateCache {
    store: Option<Arc<NvmePrefixStore>>,
    fingerprint: String,
    hits: AtomicU64,
}

impl NvmeStateCache {
    /// Opens the cache and, when enabled, allocates its pinned staging buffer of `stage_bytes`.
    pub(crate) fn open_staged(
        opts: (Option<&Path>, f64, f64),
        fingerprint: String,
        ctx: &L0Context,
        stage_bytes: usize,
    ) -> Result<(Self, Option<PinnedHostBuffer>), EngineError> {
        let cache = Self::open(opts.0, opts.1, opts.2, fingerprint)?;
        let stage = cache
            .enabled()
            .then(|| PinnedHostBuffer::alloc_aligned(ctx, stage_bytes))
            .transpose()?;
        Ok((cache, stage))
    }

    pub(crate) fn open(
        cache_dir: Option<&Path>,
        disk_gb: f64,
        ttl_hours: f64,
        fingerprint: String,
    ) -> Result<Self, EngineError> {
        let store = NvmePrefixStore::open_optional(cache_dir, disk_gb, ttl_hours)
            .map_err(|e| EngineError::Runtime(format!("L2 NVMe init failed: {e}")))?;
        Ok(Self {
            store: store.map(Arc::new),
            fingerprint,
            hits: AtomicU64::new(0),
        })
    }

    /// A draft uses its own checkpoint layout and hit counter but shares the
    /// directory's single index, quota and background writer with the target.
    pub(crate) fn with_fingerprint(&self, fingerprint: String) -> Self {
        Self {
            store: self.store.clone(),
            fingerprint,
            hits: AtomicU64::new(0),
        }
    }

    /// Clones the read-only NVMe store handle with the same fingerprint (for lock-fast probes).
    pub(crate) fn clone_handle(&self) -> Self {
        self.with_fingerprint(self.fingerprint.clone())
    }

    #[must_use]
    pub(crate) const fn enabled(&self) -> bool {
        self.store.is_some()
    }

    #[must_use]
    pub(crate) fn store(&self) -> Option<&NvmePrefixStore> {
        self.store.as_deref()
    }

    #[must_use]
    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    #[must_use]
    pub(crate) fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub(crate) fn flush(&self) {
        if let Some(store) = self.store.as_ref() {
            store.flush();
        }
    }

    #[must_use]
    pub(crate) fn has_exact(
        &self,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        need_next_token: bool,
    ) -> bool {
        self.store
            .as_ref()
            .is_some_and(|s| s.has_exact(&self.fingerprint, tokens, spans, need_next_token, false))
    }

    /// Returns `true` when `cache` is enabled, `tokens` meets the minimum prefix length, and no
    /// matching exact checkpoint is already present.
    #[must_use]
    pub(crate) fn can_store_exact(&self, tokens: &[i32], need_next_token: bool) -> bool {
        self.enabled()
            && tokens.len() >= MIN_EXACT_PREFIX_LEN
            && !self.has_exact(tokens, &[], need_next_token)
    }

    /// Finds the longest cached prefix of `prompt_ids` (`<= max_restore_tokens`), computes its
    /// segment byte lengths via `plan_lens(token_count)`, and loads + validates the flat blob.
    pub(crate) fn find_and_load_segments(
        &self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
        plan_lens: impl FnOnce(usize) -> Option<Vec<usize>>,
    ) -> Option<LoadedSegmentBlob> {
        if !self.enabled() {
            return None;
        }
        let meta = self.find_longest(prompt_ids, &[], max_restore_tokens, need_logits)?;
        let lens = plan_lens(meta.token_count as usize)?;
        let total = checked_segment_total(&lens)?;
        let started_at = Instant::now();
        let blob = self.load_bytes(&meta, total)?;
        Some(LoadedSegmentBlob {
            meta,
            blob,
            lens,
            started_at,
        })
    }

    /// Finds the longest cached prefix of `(prompt_ids, spans)` with length `<= max_restore_tokens`.
    pub(crate) fn find_longest(
        &self,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Option<DiskCheckpointMeta> {
        let store = self.store.as_ref()?;
        let cap = max_restore_tokens.min(prompt_ids.len());
        if cap < MIN_EXACT_PREFIX_LEN {
            return None;
        }
        // When capped strictly below `prompt_ids.len()`, extend the search slice by 1 token with
        // `need_logits = true` so checkpoints of length `<= cap` match even without `next_token`
        // while `cap + 1` is excluded.
        let (search, eff_need_logits) = if cap < prompt_ids.len() {
            (&prompt_ids[..=cap], true)
        } else {
            (prompt_ids, need_logits)
        };
        store.find_longest_prefix(
            &self.fingerprint,
            search,
            spans,
            eff_need_logits,
            false,
            0,
            0,
        )
    }

    /// Loads and verifies `meta`'s raw state payload, ensuring its byte length equals `expected_len`.
    fn load_bytes(&self, meta: &DiskCheckpointMeta, expected_len: usize) -> Option<Vec<u8>> {
        let store = self.store.as_ref()?;
        if meta.state_bytes as usize != expected_len {
            return None;
        }
        let mut buf = vec![0u8; expected_len];
        store.load_blob(meta, &mut buf, expected_len, None).ok()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(buf)
    }

    /// Queues an asynchronous content-addressed write of `bytes` keyed by `(fingerprint, tokens)`.
    pub(crate) fn store_bytes(
        &self,
        tokens: &[i32],
        bytes: Vec<u8>,
        exact_next_token: Option<i32>,
    ) {
        let Some(store) = self.store.as_ref() else {
            return;
        };
        if tokens.len() < MIN_EXACT_PREFIX_LEN {
            return;
        }
        let len = bytes.len();
        let mut meta =
            DiskCheckpointMeta::new(self.fingerprint.clone(), tokens.to_vec(), len as u64);
        meta.has_next_token = exact_next_token.is_some();
        meta.next_token = exact_next_token.unwrap_or(0);
        store.store_async(meta, Some(Arc::new(bytes)), len, None);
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

/// Computes the checked total byte length of a flat multi-segment checkpoint payload.
#[must_use]
pub(crate) fn checked_segment_total(lens: &[usize]) -> Option<usize> {
    lens.iter()
        .try_fold(0usize, |acc, &len| acc.checked_add(len))
}

/// Splits `blob` into contiguous slices matching `lens`, returning `None` if `blob.len()` does
/// not match the exact checked sum of `lens`.
#[must_use]
pub(crate) fn split_segments<'a>(blob: &'a [u8], lens: &[usize]) -> Option<Vec<&'a [u8]>> {
    let total = checked_segment_total(lens)?;
    if blob.len() != total {
        return None;
    }
    let mut out = Vec::with_capacity(lens.len());
    let mut off = 0usize;
    for &len in lens {
        out.push(&blob[off..off + len]);
        off += len;
    }
    Some(out)
}

/// Loaded multi-segment NVMe checkpoint with validated segment byte lengths.
pub(crate) struct LoadedSegmentBlob {
    pub(crate) meta: DiskCheckpointMeta,
    blob: Vec<u8>,
    lens: Vec<usize>,
    started_at: Instant,
}

impl LoadedSegmentBlob {
    /// Number of cached prefix tokens represented by this checkpoint.
    #[must_use]
    pub(crate) const fn token_count(&self) -> usize {
        self.meta.token_count as usize
    }

    /// Cached next-token ID stored in metadata, if any.
    #[must_use]
    pub(crate) fn exact_next_token_meta(&self) -> Option<i32> {
        self.meta.has_next_token.then_some(self.meta.next_token)
    }

    /// Contiguous byte slices for each segment in declaration order.
    #[must_use]
    pub(crate) fn segments(&self) -> Option<Vec<&[u8]>> {
        split_segments(&self.blob, &self.lens)
    }

    /// Milliseconds elapsed since the NVMe payload read began.
    #[must_use]
    pub(crate) fn elapsed_ms(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64() * 1000.0
    }
}

/// Read-only device or host source for one segment of a flat multi-segment NVMe checkpoint.
pub(crate) enum SegmentSrc<'a> {
    /// Paged KV cache pages for `(kv, slot, n_tokens)`.
    PagedKv {
        kv: &'a PagedKvDevice,
        slot: usize,
        n_tokens: usize,
    },
    /// Full standalone [`DeviceBuffer`].
    DeviceBuf(&'a DeviceBuffer),
    /// Slice inside a [`DeviceArena`] with explicit byte length.
    ArenaSlice {
        arena: &'a DeviceArena,
        slice: DevSlice,
        len: usize,
    },
    /// Pre-captured host bytes (e.g. EAGLE-3 boundary aux row).
    HostBytes(&'a [u8]),
}

impl SegmentSrc<'_> {
    #[must_use]
    fn byte_len(&self) -> usize {
        match *self {
            Self::PagedKv { kv, n_tokens, .. } => {
                n_tokens.div_ceil(KV_PAGE_TOKENS) * kv.bytes_per_page()
            }
            Self::DeviceBuf(buf) => buf.len(),
            Self::ArenaSlice { len, .. } => len,
            Self::HostBytes(bytes) => bytes.len(),
        }
    }
}

/// Captures `segments` in order into a flat blob and writes it asynchronously to `cache`.
pub(crate) fn save_device_segments(
    cache: &NvmeStateCache,
    runtime: &mut L0Runtime,
    stage: &mut PinnedHostBuffer,
    tokens: &[i32],
    exact_next_token: Option<i32>,
    segments: &[SegmentSrc<'_>],
) -> Result<(), EngineError> {
    if !cache.can_store_exact(tokens, exact_next_token.is_some()) {
        return Ok(());
    }
    let lens: Vec<usize> = segments.iter().map(SegmentSrc::byte_len).collect();
    let total = checked_segment_total(&lens)
        .ok_or_else(|| EngineError::Runtime("L2 NVMe segment total byte length overflow".into()))?;
    let list = runtime.compute()?;
    let mut blob = if matches!(segments.first(), Some(SegmentSrc::PagedKv { .. })) {
        Vec::new()
    } else {
        Vec::with_capacity(total)
    };
    for seg in segments {
        match *seg {
            SegmentSrc::PagedKv { kv, slot, n_tokens } => {
                if blob.is_empty() {
                    let mut first = kv.capture_slot_pages_d2h(slot, list, stage, n_tokens)?;
                    first.reserve(total.saturating_sub(first.len()));
                    blob = first;
                } else {
                    let bytes = kv.capture_slot_pages_d2h(slot, list, stage, n_tokens)?;
                    blob.extend_from_slice(&bytes);
                }
            }
            SegmentSrc::DeviceBuf(buf) => {
                copy_dev_to_host_into(list, buf, stage, &mut blob)?;
            }
            SegmentSrc::ArenaSlice { arena, slice, len } => {
                copy_dev_slice_d2h_chunked(arena, list, slice, len, stage, &mut blob)?;
            }
            SegmentSrc::HostBytes(bytes) => {
                blob.extend_from_slice(bytes);
            }
        }
    }
    cache.store_bytes(tokens, blob, exact_next_token);
    Ok(())
}

/// Restores paged KV `slot` followed by `extra` [`DeviceBuffer`] segments from L2 NVMe.
/// Returns `(PrefixRestore, raw_meta_next_token)`.
#[expect(
    clippy::too_many_arguments,
    reason = "multi-segment paged KV + extra DeviceBuffer restore operands"
)]
pub(crate) fn restore_paged_kv_with_buffers(
    cache: &NvmeStateCache,
    kv: &mut PagedKvDevice,
    extra: &mut [&mut DeviceBuffer],
    stage: &mut Option<PinnedHostBuffer>,
    runtime: &mut L0Runtime,
    slot: usize,
    prompt_ids: &[i32],
    max_restore_tokens: usize,
    need_logits: bool,
) -> Result<(PrefixRestore, Option<i32>), EngineError> {
    let Some(stage_buf) = stage.as_mut() else {
        return Ok((PrefixRestore::default(), None));
    };
    let Some(loaded) =
        cache.find_and_load_segments(prompt_ids, max_restore_tokens, need_logits, |n_tok| {
            if !kv.can_fit_tokens_slot(slot, n_tok) {
                return None;
            }
            let mut lens = Vec::with_capacity(1 + extra.len());
            lens.push(n_tok.div_ceil(KV_PAGE_TOKENS) * kv.bytes_per_page());
            lens.extend(extra.iter().map(|buf| buf.len()));
            Some(lens)
        })
    else {
        return Ok((PrefixRestore::default(), None));
    };
    let Some(segs) = loaded.segments() else {
        return Ok((PrefixRestore::default(), None));
    };
    let list = runtime.compute()?;
    let n_tok = loaded.token_count();
    kv.restore_slot_pages_h2d(slot, list, stage_buf, n_tok, segs[0])?;
    for (buf, seg) in extra.iter_mut().zip(&segs[1..]) {
        copy_host_to_dev_chunked(list, buf, stage_buf, seg)?;
    }
    let meta_next_tok = loaded.exact_next_token_meta();
    let exact_next_token = (n_tok == prompt_ids.len())
        .then_some(meta_next_tok)
        .flatten();
    Ok((
        PrefixRestore {
            cache_tier: 2,
            cached_tokens: n_tok,
            restore_ms: loaded.elapsed_ms(),
            exact_next_token,
        },
        meta_next_tok,
    ))
}

/// Restores a sequence of [`DevSlice`] segments inside `arena` from L2 NVMe.
/// Returns `Some((PrefixRestore, restored_tokens))` on hit, or `None` on miss.
#[expect(
    clippy::too_many_arguments,
    reason = "multi-segment arena DevSlice restore operands"
)]
pub(crate) fn restore_arena_segments(
    cache: &NvmeStateCache,
    arena: &mut DeviceArena,
    stage: &mut PinnedHostBuffer,
    runtime: &mut L0Runtime,
    prompt_ids: &[i32],
    max_restore_tokens: usize,
    need_logits: bool,
    plan_segments: impl FnOnce(usize) -> Option<Vec<(DevSlice, usize)>>,
) -> Result<Option<(PrefixRestore, Vec<i32>)>, EngineError> {
    let mut planned = None;
    let Some(loaded) =
        cache.find_and_load_segments(prompt_ids, max_restore_tokens, need_logits, |n_tok| {
            let segs = plan_segments(n_tok)?;
            let lens = segs.iter().map(|&(_, len)| len).collect();
            planned = Some(segs);
            Some(lens)
        })
    else {
        return Ok(None);
    };
    let (Some(planned), Some(slices)) = (planned, loaded.segments()) else {
        return Ok(None);
    };
    let list = runtime.compute()?;
    for ((dev_slice, _), bytes) in planned.into_iter().zip(slices) {
        copy_dev_slice_h2d_chunked(arena, list, dev_slice, bytes, stage)?;
    }
    let restore = PrefixRestore {
        cache_tier: 2,
        cached_tokens: loaded.token_count(),
        restore_ms: loaded.elapsed_ms(),
        exact_next_token: loaded.exact_next_token_meta(),
    };
    Ok(Some((restore, loaded.meta.tokens)))
}

/// Restores the longest matching L2 NVMe paged-KV checkpoint into `kv` `slot` using batched H2D.
pub(crate) fn restore_paged_kv_nvme_slot(
    cache: &NvmeStateCache,
    kv: &mut PagedKvDevice,
    stage: &mut Option<PinnedHostBuffer>,
    list: &mut ImmediateList,
    slot: usize,
    prompt_ids: &[i32],
    max_restore_tokens: usize,
) -> Result<PrefixRestore, EngineError> {
    let Some(stage_buf) = stage.as_mut() else {
        return Ok(PrefixRestore::default());
    };
    let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
    let Some(loaded) = cache.find_and_load_segments(prompt_ids, cap, true, |n_tok| {
        kv.can_fit_tokens_slot(slot, n_tok)
            .then(|| vec![n_tok.div_ceil(KV_PAGE_TOKENS) * kv.bytes_per_page()])
    }) else {
        return Ok(PrefixRestore::default());
    };
    let Some(segs) = loaded.segments() else {
        return Ok(PrefixRestore::default());
    };
    let n_tok = loaded.token_count();
    kv.restore_slot_pages_h2d(slot, list, stage_buf, n_tok, segs[0])?;
    Ok(PrefixRestore {
        cache_tier: 2,
        cached_tokens: n_tok,
        restore_ms: loaded.elapsed_ms(),
        exact_next_token: None,
    })
}

/// Captures `tokens` from `kv` `slot` via batched D2H and writes it asynchronously to L2 NVMe.
pub(crate) fn save_paged_kv_nvme_slot(
    cache: &NvmeStateCache,
    kv: &PagedKvDevice,
    stage: &mut Option<PinnedHostBuffer>,
    list: &mut ImmediateList,
    slot: usize,
    tokens: &[i32],
) -> Result<(), EngineError> {
    if !cache.can_store_exact(tokens, false) {
        return Ok(());
    }
    let Some(stage_buf) = stage.as_mut() else {
        return Ok(());
    };
    let bytes = kv.capture_slot_pages_d2h(slot, list, stage_buf, tokens.len())?;
    cache.store_bytes(tokens, bytes, None);
    Ok(())
}

/// Appends a full [`DeviceBuffer`] into `dst` in `stage.len()`-bounded chunks.
fn copy_dev_to_host_into(
    list: &mut ImmediateList,
    src: &DeviceBuffer,
    stage: &mut PinnedHostBuffer,
    dst: &mut Vec<u8>,
) -> Result<(), EngineError> {
    let total = src.len();
    let chunk_cap = stage.len().max(1);
    let mut off = 0usize;
    while off < total {
        let len = (total - off).min(chunk_cap);
        list.copy_d2h_at(stage, 0, src, off, len, None, &[])?;
        list.synchronize()?;
        dst.extend_from_slice(&stage.as_bytes()[..len]);
        off += len;
    }
    Ok(())
}

/// Copies `src` into `dst` at `dev_off` in `stage.len()`-bounded chunks.
pub(crate) fn copy_host_to_dev_at_chunked(
    list: &mut ImmediateList,
    dst: &mut DeviceBuffer,
    dev_off: usize,
    stage: &mut PinnedHostBuffer,
    src: &[u8],
) -> Result<(), EngineError> {
    let cap = stage.len().max(1);
    for (i, chunk) in src.chunks(cap).enumerate() {
        stage.as_bytes_mut()[..chunk.len()].copy_from_slice(chunk);
        list.copy_h2d_at(dst, dev_off + i * cap, stage, 0, chunk.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

/// Restores a full [`DeviceBuffer`] from host RAM in `stage.len()`-bounded chunks.
fn copy_host_to_dev_chunked(
    list: &mut ImmediateList,
    dst: &mut DeviceBuffer,
    stage: &mut PinnedHostBuffer,
    src: &[u8],
) -> Result<(), EngineError> {
    if dst.len() != src.len() {
        return Err(EngineError::Runtime(format!(
            "L2 NVMe state restore size mismatch: host={} device={}",
            src.len(),
            dst.len()
        )));
    }
    copy_host_to_dev_at_chunked(list, dst, 0, stage, src)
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

    #[test]
    fn target_and_draft_share_one_manifest_but_restore_separate_layouts() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = [1; MIN_EXACT_PREFIX_LEN];
        let target = NvmeStateCache::open(Some(dir.path()), 1.0, 0.0, "target".into()).unwrap();
        let draft = target.with_fingerprint("draft".into());
        target.store_bytes(&tokens, vec![11], Some(2));
        draft.store_bytes(&tokens, vec![22, 33], Some(3));
        target.flush();
        assert_eq!(target.store().unwrap().entries(), 2);
        drop(draft);
        drop(target);

        let target = NvmeStateCache::open(Some(dir.path()), 1.0, 0.0, "target".into()).unwrap();
        let draft = target.with_fingerprint("draft".into());
        let t = target
            .find_longest(&tokens, &[], tokens.len(), false)
            .unwrap();
        assert_eq!(target.load_bytes(&t, 1).unwrap(), [11]);
        assert_eq!((target.hits(), draft.hits()), (1, 0));
        let d = draft
            .find_longest(&tokens, &[], tokens.len(), false)
            .unwrap();
        assert_eq!(draft.load_bytes(&d, 2).unwrap(), [22, 33]);
        assert_eq!((target.hits(), draft.hits()), (1, 1));
    }

    #[test]
    fn nvme_state_cache_prefix_boundaries_and_caps() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "test-fp".into())
            .expect("open NvmeStateCache");
        assert!(cache.enabled());

        let sys_32: Vec<i32> = (100..132).collect();
        let turn_142: Vec<i32> = (100..242).collect();
        let mut full_150 = turn_142.clone();
        full_150.extend(900..908);

        cache.store_bytes(&sys_32, vec![1u8; 4096], None);
        cache.store_bytes(&turn_142, vec![2u8; 8192], None);
        cache.store_bytes(&full_150, vec![3u8; 8192], Some(42));

        let mut turn2 = turn_142.clone();
        turn2.extend(500..540);
        let hit = cache
            .find_longest(&turn2, &[], turn2.len(), false)
            .expect("should hit turn_142 boundary");
        assert_eq!(hit.tokens, turn_142);
        assert_eq!(cache.load_bytes(&hit, 8192).expect("load")[0], 2);

        let capped = cache
            .find_longest(&turn2, &[], turn_142.len(), false)
            .expect("exact cap strictly below prompt len must still hit");
        assert_eq!(capped.tokens, turn_142);

        let exact = cache
            .find_longest(&full_150, &[], full_150.len(), false)
            .expect("exact hit with next_token");
        assert_eq!((exact.tokens, exact.next_token), (full_150.clone(), 42));

        let logits_hit = cache
            .find_longest(&full_150, &[], full_150.len(), true)
            .expect("need_logits falls back to turn_142");
        assert_eq!(logits_hit.tokens, turn_142);
    }

    #[test]
    fn segment_framing_total_overflow_and_splitting() {
        assert_eq!(checked_segment_total(&[]), Some(0));
        assert_eq!(checked_segment_total(&[16, 0, 48]), Some(64));
        assert_eq!(checked_segment_total(&[usize::MAX, 1]), None);

        let payload: Vec<u8> = (0u8..10).collect();
        let segs = split_segments(&payload, &[3, 0, 5, 2]).expect("exact split");
        assert_eq!(
            segs,
            vec![
                &payload[0..3],
                &payload[3..3],
                &payload[3..8],
                &payload[8..10]
            ]
        );

        assert!(split_segments(&payload, &[3, 5]).is_none());
        assert!(split_segments(&payload, &[3, 5, 3]).is_none());
        assert!(split_segments(&payload, &[usize::MAX, 1]).is_none());
        assert_eq!(
            split_segments(&[], &[]).expect("empty split"),
            Vec::<&[u8]>::new()
        );
    }

    #[test]
    fn find_and_load_segments_validates_lengths_and_can_store_exact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "seg-fp".into())
            .expect("open NvmeStateCache");

        let short_prefix: Vec<i32> = (0..8).collect();
        assert!(!cache.can_store_exact(&short_prefix, false));

        let prefix: Vec<i32> = (100..132).collect();
        assert!(cache.can_store_exact(&prefix, false));

        let mut blob = Vec::new();
        blob.extend_from_slice(&[0xAA; 128]);
        blob.extend_from_slice(&[0xBB; 64]);
        blob.extend_from_slice(&[0xCC; 32]);
        cache.store_bytes(&prefix, blob, Some(77));

        assert!(!cache.can_store_exact(&prefix, false));
        assert!(!cache.can_store_exact(&prefix, true));

        let mut query = prefix.clone();
        query.extend(200..204);
        let loaded = cache
            .find_and_load_segments(&query, query.len(), false, |n_tok| {
                (n_tok == 32).then(|| vec![128, 64, 32])
            })
            .expect("multi-segment load should succeed");
        assert_eq!(loaded.token_count(), 32);
        assert_eq!(loaded.exact_next_token_meta(), Some(77));
        let segs = loaded.segments().expect("valid segment slices");
        assert_eq!(segs.len(), 3);
        assert!(segs[0].iter().all(|&b| b == 0xAA) && segs[0].len() == 128);
        assert!(segs[1].iter().all(|&b| b == 0xBB) && segs[1].len() == 64);
        assert!(segs[2].iter().all(|&b| b == 0xCC) && segs[2].len() == 32);

        // Mismatched total length or rejected token count must fail cleanly.
        assert!(cache
            .find_and_load_segments(&query, query.len(), false, |_| Some(vec![128, 64, 31]))
            .is_none());
        assert!(cache
            .find_and_load_segments(&query, query.len(), false, |_| None)
            .is_none());
    }
}
