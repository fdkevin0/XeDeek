//! Shared L2 NVMe `DirectBlockIo` prefix state cache, chunked pinned-host D2H/H2D staging
//! helpers, and L1 resident longest-common-prefix helper for `CausalTarget` model runners.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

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
    store: Option<NvmePrefixStore>,
    fingerprint: String,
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
        Ok(Self { store, fingerprint })
    }

    #[must_use]
    pub(crate) const fn enabled(&self) -> bool {
        self.store.is_some()
    }

    #[must_use]
    pub(crate) fn store(&self) -> Option<&NvmePrefixStore> {
        self.store.as_ref()
    }

    #[must_use]
    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    #[must_use]
    pub(crate) fn hits(&self) -> u64 {
        self.store.as_ref().map_or(0, NvmePrefixStore::hits)
    }

    pub(crate) fn flush(&self) {
        if let Some(store) = self.store.as_ref() {
            store.flush();
        }
    }

    #[must_use]
    pub(crate) fn has_exact(&self, tokens: &[i32], need_next_token: bool) -> bool {
        self.store
            .as_ref()
            .is_some_and(|s| s.has_exact(&self.fingerprint, tokens, need_next_token, false))
    }

    /// Finds the longest cached prefix of `prompt_ids` with length `<= max_restore_tokens`.
    pub(crate) fn find_longest(
        &self,
        prompt_ids: &[i32],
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
        store.find_longest_prefix(&self.fingerprint, search, eff_need_logits, false, 0, 0)
    }

    /// Loads and verifies `meta`'s raw state payload, ensuring its byte length equals `expected_len`.
    pub(crate) fn load_bytes(
        &self,
        meta: &DiskCheckpointMeta,
        expected_len: usize,
    ) -> Option<Vec<u8>> {
        let store = self.store.as_ref()?;
        if meta.state_bytes as usize != expected_len {
            return None;
        }
        let mut buf = vec![0u8; expected_len];
        store
            .load_blob(meta, &mut buf, expected_len, None)
            .ok()
            .map(|()| buf)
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
    if !cache.enabled() {
        return Ok(PrefixRestore::default());
    }
    let cap = max_restore_tokens.min(prompt_ids.len().saturating_sub(1));
    let Some(meta) = cache.find_longest(prompt_ids, cap, true) else {
        return Ok(PrefixRestore::default());
    };
    let n_tok = meta.token_count as usize;
    if !kv.can_fit_tokens_slot(slot, n_tok) {
        return Ok(PrefixRestore::default());
    }
    let expected = n_tok.div_ceil(KV_PAGE_TOKENS) * kv.bytes_per_page();
    let Some(stage_buf) = stage.as_mut() else {
        return Ok(PrefixRestore::default());
    };
    let t0 = Instant::now();
    let Some(bytes) = cache.load_bytes(&meta, expected) else {
        return Ok(PrefixRestore::default());
    };
    kv.restore_slot_pages_h2d(slot, list, stage_buf, n_tok, &bytes)?;
    Ok(PrefixRestore {
        cache_tier: 2,
        cached_tokens: n_tok,
        restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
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
    if !cache.enabled() || tokens.len() < MIN_EXACT_PREFIX_LEN || cache.has_exact(tokens, false) {
        return Ok(());
    }
    let Some(stage_buf) = stage.as_mut() else {
        return Ok(());
    };
    let bytes = kv.capture_slot_pages_d2h(slot, list, stage_buf, tokens.len())?;
    cache.store_bytes(tokens, bytes, None);
    Ok(())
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
pub(crate) fn copy_host_to_dev_chunked(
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
            .find_longest(&turn2, turn2.len(), false)
            .expect("should hit turn_142 boundary");
        assert_eq!(hit.tokens, turn_142);
        assert_eq!(cache.load_bytes(&hit, 8192).expect("load")[0], 2);

        let capped = cache
            .find_longest(&turn2, turn_142.len(), false)
            .expect("exact cap strictly below prompt len must still hit");
        assert_eq!(capped.tokens, turn_142);

        let exact = cache
            .find_longest(&full_150, full_150.len(), false)
            .expect("exact hit with next_token");
        assert_eq!((exact.tokens, exact.next_token), (full_150.clone(), 42));

        let logits_hit = cache
            .find_longest(&full_150, full_150.len(), true)
            .expect("need_logits falls back to turn_142");
        assert_eq!(logits_hit.tokens, turn_142);
    }
}
