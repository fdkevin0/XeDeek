//! Cross-request 2-tier (L1 VRAM in-place + L2 NVMe `DirectBlockIo`) prefix cache manager
//! (`PrefixCacheManager`), backed by [`crate::kv::NvmePrefixStore`] and [`store::PrefixCacheHost`].

pub(crate) mod probe;
pub mod radix;
pub(crate) mod rewind;
pub(crate) mod state_l1;
pub(crate) mod store;
mod transfer;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use xedeek_runtime::api::{MultimodalSpanKey, PromptCachePlan};

use crate::kv::nvme::spans_for_prefix;
use crate::kv::nvme_cache::NvmeStateCache;
use crate::kv::PrefixHash;
use crate::EngineError;
pub use probe::PrefixCacheProbe;
#[cfg(test)]
use rewind::eval_l1_match;
pub use rewind::RewindKeepConfig;
use rewind::{eval_l1_rewind_decision, lcp_with_spans, L1ResidentView, L1RewindDecision};
use store::{
    finalize_staged_checkpoint, load_nvme_snapshot, match_nvme_meta, CaptureOutcome,
    PendingBcsSnapshot, PendingFence, PrefixCacheHost, PrefixSnapshot, MIN_EXACT_PREFIX_LEN,
};
use transfer::{mutable_tail_upper_bound, AsyncSnapshotBuffers};

pub use crate::causal_target::PrefixRestore as CacheLookupOutcome;

const MAX_RECENT_PROMPTS: usize = 8;

/// Runtime telemetry counters for `PrefixCacheManager`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    /// Cumulative L1 VRAM in-place reuse hits (including `l1_rewinds`).
    pub l1_hits: u64,
    /// Cumulative L1 in-place `rewind_keep` fast-path hits (zero D2H/NVMe park copy).
    pub l1_rewinds: u64,
    /// Token length of the pinned shared conversation root checkpoint (`0` if unpinned).
    pub pinned_root_tokens: usize,
    /// Cumulative L2 NVMe `DirectBlockIo` hits.
    pub l2_hits: u64,
    /// Current number of entries indexed in L2 NVMe SSD.
    pub l2_entries: usize,
    /// Current `.blk` disk usage in bytes on L2 NVMe SSD.
    pub l2_disk_bytes: u64,
    /// Current unique content-addressed `.blk` files live in the L2 NVMe block pool.
    pub l2_unique_blocks: usize,
    /// Cumulative physical `.blk` blocks written to SSD.
    pub l2_blocks_written: u64,
    /// Cumulative block writes skipped via content-addressed deduplication.
    pub l2_blocks_deduped: u64,
    /// Cumulative block reads served from the L2 NVMe background prefetch cache.
    pub l2_prefetch_hits: u64,
    /// Cumulative L2 snapshots offloaded asynchronously via hardware BCS ↔ CCS interlock.
    pub l2_async_snapshots: u64,
    /// Host-side handoff stall duration in ms for the most recent L2 snapshot (`< 0.5 ms` target).
    pub last_snapshot_stall_ms: f64,
    /// Peak host-side handoff stall duration in ms across L2 snapshots.
    pub max_snapshot_stall_ms: f64,
    /// Cumulative zero-copy Radix KV prefix restore hits (`0 ms`, zero KV copy).
    pub radix_zero_copy_hits: u64,
    /// Cumulative physical KV pages mapped zero-copy via the Radix prefix index.
    pub radix_zero_copy_pages: u64,
    /// Live physical KV pages currently shared across 2+ holders (`refcount > 1`).
    pub radix_shared_pages: usize,
    /// Cumulative single-page COW forks triggered before mutating a shared KV page.
    pub radix_cow_forks: u64,
    /// Current physical KV pages pinned inside the L1 Radix prefix index.
    pub radix_cached_pages: usize,
}

/// Manages 2-tier L1 VRAM in-place sequence reuse and L2 NVMe `DirectBlockIo` persistence.
pub struct PrefixCacheManager {
    nvme: NvmeStateCache,
    probe: Arc<PrefixCacheProbe>,
    bufs: AsyncSnapshotBuffers,
    pending_bcs: Option<PendingBcsSnapshot>,
    l1_resident_tokens: Vec<i32>,
    l1_resident_spans: Vec<MultimodalSpanKey>,
    // The remaining resident tokens entered the cache through decode.
    l1_prompt_len: usize,
    l1_next_argmax: Option<i32>,
    recent_prompts: VecDeque<(Vec<i32>, Vec<MultimodalSpanKey>)>,
    pinned_root: Option<(PrefixHash, usize)>,
    rewind_cfg: RewindKeepConfig,
    l1_hits: u64,
    l1_rewinds: u64,
    l2_hits: u64,
    l2_async_snapshots: u64,
    last_snapshot_stall_ms: f64,
    max_snapshot_stall_ms: f64,
}

impl Drop for PrefixCacheManager {
    fn drop(&mut self) {
        let _ = self.await_pending_snapshot();
    }
}

impl PrefixCacheManager {
    /// Initializes 2-tier (L1 VRAM + L2 NVMe) prefix cache state directly from precomputed metadata.
    pub(crate) fn new_with_meta(
        meta: store::HostCacheMeta,
        fingerprint: String,
        arena_segs: &[crate::state::SnapshotSegment],
        rt: &mut xedeek_gpu::L0Runtime,
        nvme_dir: Option<&Path>,
        (nvme_disk_gb, nvme_ttl_hours): (f64, f64),
        rewind_cfg: RewindKeepConfig,
    ) -> Result<Self, EngineError> {
        let nvme = NvmeStateCache::open(nvme_dir, nvme_disk_gb, nvme_ttl_hours, fingerprint)?;
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            meta.prefill_plan,
            meta.max_ctx,
            meta.can_rewind_default,
        ));
        let mut bufs = AsyncSnapshotBuffers::default();
        if nvme.enabled() {
            let layout = store::compute_state_layout_from_parts(meta, arena_segs, meta.max_ctx);
            let host_want = match meta.external_kv {
                store::ExternalKvKind::Paged { bytes_per_page } => {
                    layout.max_transfer_bytes().max(bytes_per_page)
                }
                _ => layout.max_transfer_bytes(),
            };
            let gpu_want = mutable_tail_upper_bound(meta, arena_segs);
            bufs.preallocate(rt, host_want, gpu_want)?;
        }
        Ok(Self {
            nvme,
            probe,
            bufs,
            pending_bcs: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::with_capacity(MAX_RECENT_PROMPTS),
            pinned_root: None,
            rewind_cfg,
            l1_hits: 0,
            l1_rewinds: 0,
            l2_hits: 0,
            l2_async_snapshots: 0,
            last_snapshot_stall_ms: 0.0,
            max_snapshot_stall_ms: 0.0,
        })
    }

    /// Derives a sibling `NvmeStateCache` handle with an alternate model fingerprint.
    #[must_use]
    pub(crate) fn with_nvme_fingerprint(&self, fingerprint: String) -> NvmeStateCache {
        self.nvme.with_fingerprint(fingerprint)
    }

    /// Cumulative L2 NVMe prefix cache hits.
    #[must_use]
    pub const fn l2_hits(&self) -> u64 {
        self.l2_hits
    }

    /// Returns a lock-fast read-only probe synchronized with this manager's L1/L2 cache state.
    #[must_use]
    pub(crate) fn probe(&self) -> Arc<PrefixCacheProbe> {
        Arc::clone(&self.probe)
    }

    /// Returns `true` when `PromptCachePlan` permits spilling checkpoints to L2 NVMe.
    #[must_use]
    pub fn effective_allow_nvme(&self, plan: &PromptCachePlan) -> bool {
        self.nvme.enabled() && (plan.allow_nvme_spill || *plan == PromptCachePlan::default())
    }

    /// Non-blocking poll: if an in-flight hardware BCS snapshot has completed, materializes
    /// and submits it to L2 NVMe immediately without stalling. Returns `Ok(true)` if finalized.
    pub(crate) fn poll_pending_snapshot(&mut self) -> Result<bool, EngineError> {
        let Some(ref pending) = self.pending_bcs else {
            return Ok(false);
        };
        let done = match &pending.fence {
            PendingFence::LiveGpu => self.bufs.is_bcs_done()?,
            #[cfg(test)]
            PendingFence::OfflineTest(f) => f.is_complete(),
        };
        if !done {
            return Ok(false);
        }
        self.await_pending_snapshot()?;
        Ok(true)
    }

    /// Blocks until any in-flight hardware BCS snapshot finishes D2H transfer, then commits
    /// it to L2 NVMe and releases the staging buffers for reuse.
    pub(crate) fn await_pending_snapshot(&mut self) -> Result<(), EngineError> {
        let Some(pending) = self.pending_bcs.take() else {
            return Ok(());
        };
        match pending.fence {
            PendingFence::LiveGpu => {
                self.bufs.wait_bcs_done()?;
                finalize_staged_checkpoint(
                    pending.staged,
                    self.bufs.host_stage_bytes(),
                    self.nvme.store(),
                    self.nvme.fingerprint(),
                );
            }
            #[cfg(test)]
            PendingFence::OfflineTest(mut f) => {
                let stage_bytes = f.wait_and_read_stage()?;
                finalize_staged_checkpoint(
                    pending.staged,
                    Some(&stage_bytes),
                    self.nvme.store(),
                    self.nvme.fingerprint(),
                );
            }
        }
        Ok(())
    }

    /// Awaits an in-flight BCS snapshot only if it is reading from `slot`'s VRAM pages.
    pub(crate) fn await_pending_snapshot_for_slot(
        &mut self,
        slot: usize,
    ) -> Result<(), EngineError> {
        if self.pending_bcs.as_ref().is_some_and(|p| p.slot == slot) {
            self.await_pending_snapshot()?;
        }
        Ok(())
    }

    /// Returns `true` when an async hardware BCS snapshot is currently in flight.
    #[cfg(test)]
    pub(crate) const fn has_pending_bcs_snapshot(&self) -> bool {
        self.pending_bcs.is_some()
    }

    /// Invalidates L1 resident sequence tracking (called whenever `reset_states` runs directly).
    pub fn invalidate_l1(&mut self) {
        self.l1_resident_tokens.clear();
        self.l1_resident_spans.clear();
        self.l1_prompt_len = 0;
        self.l1_next_argmax = None;
        self.probe.clear_l1();
    }

    /// Pins the shared conversation root checkpoint `(tokens, spans)` against L2 NVMe TTL/H-GDSF
    /// eviction so multi-turn leaf checkpoints never evict a long shared system prompt.
    ///
    /// Replaces any previously pinned root cleanly; returns `false` if `tokens` is shorter than
    /// `MIN_EXACT_PREFIX_LEN`.
    pub fn pin_root_prefix(&mut self, tokens: &[i32], spans: &[MultimodalSpanKey]) -> bool {
        if tokens.len() < MIN_EXACT_PREFIX_LEN {
            return false;
        }
        let prefix_spans = spans_for_prefix(spans, tokens.len());
        let hash =
            PrefixHash::compute_with_multimodal(self.nvme.fingerprint(), tokens, &prefix_spans);
        self.pinned_root = Some((hash, tokens.len()));
        if let Some(store) = self.nvme.store() {
            store.set_pinned_root(Some(hash));
        }
        true
    }

    /// Pins the system-prompt root declared by `plan.sys_prefix_len` when present in `prompt_ids`.
    #[cfg(test)]
    pub fn pin_root_for_plan(
        &mut self,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        plan: &PromptCachePlan,
    ) -> bool {
        if plan.sys_prefix_len < MIN_EXACT_PREFIX_LEN || plan.sys_prefix_len > prompt_ids.len() {
            return false;
        }
        self.pin_root_prefix(&prompt_ids[..plan.sys_prefix_len], spans)
    }

    /// Clears any pinned root checkpoint so it becomes eligible for normal L2 eviction.
    pub fn unpin_root_prefix(&mut self) {
        self.pinned_root = None;
        if let Some(store) = self.nvme.store() {
            store.set_pinned_root(None);
        }
    }

    /// Token length of the currently pinned conversation root (`0` if unpinned).
    #[must_use]
    pub const fn pinned_root_tokens(&self) -> usize {
        match self.pinned_root {
            Some((_, len)) => len,
            None => 0,
        }
    }

    /// Clears L1 residency, unpins any pinned root, clears recent prompts, and flushes L2 NVMe.
    pub fn clear_cache_state(&mut self) {
        self.invalidate_l1();
        self.unpin_root_prefix();
        self.recent_prompts.clear();
        self.flush_nvme();
    }

    /// Awaits any in-flight BCS snapshot and flushes pending async L2 NVMe writes to disk.
    pub fn flush_nvme(&mut self) {
        let _ = self.await_pending_snapshot();
        self.nvme.flush();
    }

    /// Returns aggregate L1/L2 prefix cache statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = PrefixCacheStats {
            l1_hits: self.l1_hits,
            l1_rewinds: self.l1_rewinds,
            pinned_root_tokens: self.pinned_root_tokens(),
            l2_hits: self.l2_hits,
            l2_async_snapshots: self.l2_async_snapshots,
            last_snapshot_stall_ms: self.last_snapshot_stall_ms,
            max_snapshot_stall_ms: self.max_snapshot_stall_ms,
            ..Default::default()
        };
        if let Some(n) = self.nvme.store() {
            s.l2_entries = n.entries();
            s.l2_disk_bytes = n.disk_bytes();
            s.l2_unique_blocks = n.unique_blocks();
            s.l2_blocks_written = n.blocks_written();
            s.l2_blocks_deduped = n.blocks_deduped();
            s.l2_prefetch_hits = n.prefetch_hits();
        }
        s
    }

    /// The last emitted token has not entered KV yet. Only the unmodified target
    /// argmax can answer a later exact greedy hit, even if sampling chose another token.
    pub fn record_l1_resident(
        &mut self,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        generated: &[i32],
        next_argmax: Option<i32>,
    ) {
        self.l1_resident_tokens.clear();
        self.l1_prompt_len = prompt_ids.len();
        self.l1_resident_tokens.extend_from_slice(prompt_ids);
        if generated.len() > 1 {
            self.l1_resident_tokens
                .extend_from_slice(&generated[..generated.len() - 1]);
        }
        self.l1_resident_spans = spans_for_prefix(spans, self.l1_resident_tokens.len());
        self.l1_next_argmax = next_argmax;
        self.probe.update_l1(
            &self.l1_resident_tokens,
            &self.l1_resident_spans,
            self.l1_prompt_len,
            self.l1_next_argmax,
        );
        let _ = self.poll_pending_snapshot();
    }

    /// Records `(prompt_ids, spans)` in the recent-prompt window for LCP checkpoint prediction.
    pub fn record_recent_prompt(&mut self, prompt_ids: &[i32], spans: &[MultimodalSpanKey]) {
        if prompt_ids.len() < MIN_EXACT_PREFIX_LEN {
            return;
        }
        if self.recent_prompts.len() >= MAX_RECENT_PROMPTS {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back((
            prompt_ids.to_vec(),
            spans_for_prefix(spans, prompt_ids.len()),
        ));
    }

    /// Longest common prefix length between `(prompt_ids, spans)` and recent prompts.
    #[must_use]
    pub fn best_recent_lcp(&self, prompt_ids: &[i32], spans: &[MultimodalSpanKey]) -> usize {
        self.recent_prompts
            .iter()
            .map(|(prev_ids, prev_spans)| lcp_with_spans(prev_ids, prev_spans, prompt_ids, spans))
            .max()
            .unwrap_or(0)
    }

    /// Finds the longest L1/L2 prefix match for `(prompt_ids, spans)` and restores GPU/host state.
    pub(crate) fn lookup_and_restore(
        &mut self,
        host: impl PrefixCacheHost,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> Result<CacheLookupOutcome, EngineError> {
        self.lookup_and_restore_slot(host, 0, prompt_ids, spans, need_logits, true)
    }

    fn restore_snap_into_outcome<H: PrefixCacheHost>(
        &mut self,
        host: &mut H,
        slot: usize,
        prompt_ids: &[i32],
        snap: PrefixSnapshot,
        t0: Instant,
    ) -> Result<CacheLookupOutcome, EngineError> {
        let cached_tokens = snap.tokens.len();
        let exact_next_token = (cached_tokens == prompt_ids.len())
            .then_some(snap.next_token)
            .flatten();
        self.bufs.restore_snapshot_slot(host, slot, snap)?;
        Ok(CacheLookupOutcome {
            cache_tier: 2,
            cached_tokens,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token,
        })
    }

    /// Returns `true` when L2 NVMe holds a valid checkpoint strictly longer than `min_len`.
    #[must_use]
    pub(crate) fn has_longer_nvme(
        &self,
        plan: crate::kv::PrefillPlan,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        min_len: usize,
    ) -> bool {
        prompt_ids.len() > min_len
            && prompt_ids.len() >= MIN_EXACT_PREFIX_LEN
            && match_nvme_meta(&self.nvme, plan, prompt_ids, spans, need_logits, min_len).is_some()
    }

    /// Returns `true` when slot-0 live L1 residency matches strictly longer than `min_len`.
    #[must_use]
    pub(crate) fn l1_match_len(
        &self,
        plan: crate::kv::PrefillPlan,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        can_rewind: impl FnOnce(usize, usize) -> bool,
    ) -> usize {
        let view = L1ResidentView {
            tokens: &self.l1_resident_tokens,
            spans: &self.l1_resident_spans,
            prompt_len: self.l1_prompt_len,
            next_argmax: self.l1_next_argmax,
        };
        eval_l1_rewind_decision(
            &view,
            (prompt_ids, spans),
            plan,
            self.rewind_cfg,
            need_logits,
            true,
            can_rewind,
        )
        .cached_tokens()
    }

    /// Finds the longest L1 VRAM (exact/append or in-place `rewind_keep`) or L2 NVMe prefix
    /// match for `(prompt_ids, spans)` and restores into `slot`.
    pub(crate) fn lookup_and_restore_slot(
        &mut self,
        mut host: impl PrefixCacheHost,
        slot: usize,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<CacheLookupOutcome, EngineError> {
        // Materialize any in-flight BCS snapshot before L2 lookup, L1 rewind, slot reset,
        // or H2D restore reuses `stage_host` or mutates `slot`'s VRAM pages.
        self.await_pending_snapshot()?;
        let plan = host.cache_meta().prefill_plan;
        let l1_decision = {
            let view = L1ResidentView {
                tokens: &self.l1_resident_tokens,
                spans: &self.l1_resident_spans,
                prompt_len: self.l1_prompt_len,
                next_argmax: self.l1_next_argmax,
            };
            eval_l1_rewind_decision(
                &view,
                (prompt_ids, spans),
                plan,
                self.rewind_cfg,
                need_logits,
                allow_l1 && slot == 0,
                |res_len, keep_len| host.can_rewind_l1_in_place(res_len, keep_len),
            )
        };
        // Consuming slot 0 invalidates the previous L1 mapping before any fallible restore or prefill.
        if allow_l1 && slot == 0 {
            self.invalidate_l1();
        }
        let l1_len = l1_decision.cached_tokens();

        if prompt_ids.len() > l1_len && prompt_ids.len() >= MIN_EXACT_PREFIX_LEN {
            let nvme_meta =
                match_nvme_meta(&self.nvme, plan, prompt_ids, spans, need_logits, l1_len);
            if let Some(meta) = nvme_meta {
                let t0 = Instant::now();
                if let Some(snap) = self
                    .nvme
                    .store()
                    .and_then(|n| load_nvme_snapshot(n, &host, &meta))
                {
                    let out =
                        self.restore_snap_into_outcome(&mut host, slot, prompt_ids, snap, t0)?;
                    self.l2_hits += 1;
                    return Ok(out);
                }
            }
        }

        match l1_decision {
            L1RewindDecision::ExactOrAppend {
                cached_tokens,
                exact_next_token,
            } => {
                self.l1_hits += 1;
                host.on_l1_hit(cached_tokens);
                return Ok(CacheLookupOutcome {
                    cache_tier: 1,
                    cached_tokens,
                    restore_ms: 0.0,
                    exact_next_token,
                });
            }
            L1RewindDecision::RewindInPlace { keep_tokens, .. } => {
                host.rewind_l1_in_place(keep_tokens)?;
                self.l1_hits += 1;
                self.l1_rewinds += 1;
                return Ok(CacheLookupOutcome {
                    cache_tier: 1,
                    cached_tokens: keep_tokens,
                    restore_ms: 0.0,
                    exact_next_token: None,
                });
            }
            L1RewindDecision::Miss => {}
        }

        host.reset_for_miss(slot, allow_l1)?;
        Ok(CacheLookupOutcome::default())
    }

    /// Captures and stores a checkpoint of slot `0` at `(tokens, spans)` into L2 NVMe when permitted.
    pub(crate) fn save_checkpoint(
        &mut self,
        host: impl PrefixCacheHost,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        next_token: Option<i32>,
        allow_nvme: bool,
    ) -> Result<(), EngineError> {
        self.save_checkpoint_slot(host, 0, tokens, spans, next_token, allow_nvme)
    }

    /// Asynchronously captures a checkpoint of `slot` at `(tokens, spans)` into L2 NVMe using
    /// CCS mutable-tail staging + hardware BCS D2H with zero host stall on Token-1 Decode.
    pub(crate) fn save_checkpoint_slot(
        &mut self,
        mut host: impl PrefixCacheHost,
        slot: usize,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        next_token: Option<i32>,
        allow_nvme: bool,
    ) -> Result<(), EngineError> {
        let _ = self.poll_pending_snapshot()?;
        if !allow_nvme || self.nvme.store().is_none() {
            return Ok(());
        }
        if tokens.len() < MIN_EXACT_PREFIX_LEN || tokens.len() > host.cache_meta().max_ctx {
            return Ok(());
        }
        let prefix_spans = spans_for_prefix(spans, tokens.len());
        if self.pending_bcs.as_ref().is_some_and(|p| {
            p.staged.tokens == tokens
                && p.staged.multimodal_spans == prefix_spans
                && (next_token.is_none() || p.staged.next_token.is_some())
        }) {
            return Ok(());
        }
        if self.nvme.store().is_some_and(|nvme| {
            nvme.has_exact(
                self.nvme.fingerprint(),
                tokens,
                &prefix_spans,
                next_token.is_some(),
                false,
            )
        }) {
            return Ok(());
        }
        // Await any prior in-flight BCS snapshot strictly before reusing `stage_host`/`stage_gpu`.
        self.await_pending_snapshot()?;
        match self.bufs.stage_snapshot_async_slot(
            &mut host,
            slot,
            tokens,
            prefix_spans,
            next_token,
        )? {
            CaptureOutcome::Ready {
                staged,
                host_stall_ms,
            } => {
                self.record_snapshot_stall(host_stall_ms, false);
                finalize_staged_checkpoint(
                    staged,
                    self.bufs.host_stage_bytes(),
                    self.nvme.store(),
                    self.nvme.fingerprint(),
                );
            }
            CaptureOutcome::InFlight {
                pending,
                host_stall_ms,
            } => {
                self.record_snapshot_stall(host_stall_ms, true);
                self.pending_bcs = Some(pending);
            }
        }
        Ok(())
    }

    fn record_snapshot_stall(&mut self, stall_ms: f64, is_async: bool) {
        if is_async {
            self.l2_async_snapshots += 1;
        }
        self.last_snapshot_stall_ms = stall_ms;
        if stall_ms > self.max_snapshot_stall_ms {
            self.max_snapshot_stall_ms = stall_ms;
        }
    }

    /// Taking slot zero for a request consumes the previous mapping before any
    /// fallible restore or prefill can overwrite it. Only completion publishes a new one.
    #[cfg(test)]
    fn take_l1_match(
        &mut self,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> CacheLookupOutcome {
        let (matched_len, exact_next_token) = eval_l1_match(
            &self.l1_resident_tokens,
            &self.l1_resident_spans,
            self.l1_next_argmax,
            prompt_ids,
            spans,
            need_logits,
            allow_l1,
        );
        self.invalidate_l1();
        if matched_len == 0 {
            return CacheLookupOutcome::default();
        }
        CacheLookupOutcome {
            cache_tier: 1,
            cached_tokens: matched_len,
            restore_ms: 0.0,
            exact_next_token,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::PrefillPlan;

    const PROMPT: [i32; MIN_EXACT_PREFIX_LEN] = [11; MIN_EXACT_PREFIX_LEN];

    fn memory_only_cache() -> PrefixCacheManager {
        let nvme = NvmeStateCache::open(None, 0.0, 0.0, String::new()).unwrap();
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            PrefillPlan::Chunked(512),
            4096,
            false,
        ));
        PrefixCacheManager {
            nvme,
            probe,
            bufs: AsyncSnapshotBuffers::default(),
            pending_bcs: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::new(),
            pinned_root: None,
            rewind_cfg: RewindKeepConfig::default(),
            l1_hits: 0,
            l1_rewinds: 0,
            l2_hits: 0,
            l2_async_snapshots: 0,
            last_snapshot_stall_ms: 0.0,
            max_snapshot_stall_ms: 0.0,
        }
    }

    fn span(offset: usize, num_tokens: usize, tag: u8) -> MultimodalSpanKey {
        MultimodalSpanKey {
            token_offset: offset,
            num_tokens,
            grid_thw: [1, 4, 4],
            content_hash: [tag; 16],
        }
    }

    #[test]
    fn exact_hit_after_sampling_uses_the_target_argmax_and_consumes_the_mapping() {
        let mut cache = memory_only_cache();
        cache.record_l1_resident(&PROMPT, &[], &[7], Some(42));
        let hit = cache.take_l1_match(&PROMPT, &[], false, true);
        assert_eq!(hit.exact_next_token, Some(42));
        // A failed restore or decode never publishes a replacement mapping.
        assert_eq!(
            cache.take_l1_match(&PROMPT, &[], false, true).cached_tokens,
            0
        );
    }

    #[test]
    fn sampled_verify_round_without_raw_argmax_only_reuses_the_committed_prefix() {
        let mut cache = memory_only_cache();
        let committed = [PROMPT.as_slice(), &[7]].concat();
        cache.record_l1_resident(&PROMPT, &[], &[7, 9], None);
        assert_eq!(
            cache
                .take_l1_match(&committed, &[], false, true)
                .cached_tokens,
            0
        );
        cache.record_l1_resident(&PROMPT, &[], &[7, 9], None);
        let extended = [PROMPT.as_slice(), &[7, 15]].concat();
        let hit = cache.take_l1_match(&extended, &[], false, true);
        assert_eq!(hit.cached_tokens, committed.len());
        assert_eq!(hit.exact_next_token, None);
    }

    #[test]
    fn exact_greedy_l1_hit_is_accepted_under_both_fast_and_strict_bitwise() {
        let prompt_len = PROMPT.len();
        assert!(PrefillPlan::Chunked(512).accepts_resident(prompt_len, prompt_len, prompt_len));
        assert!(PrefillPlan::PageTail.accepts_resident(prompt_len, prompt_len, prompt_len));

        let mut cache = memory_only_cache();
        cache.record_l1_resident(&PROMPT, &[], &[42], Some(42));
        let fast_compat =
            PrefillPlan::Chunked(512).accepts_resident(cache.l1_prompt_len, prompt_len, prompt_len);
        let fast_hit = cache.take_l1_match(&PROMPT, &[], false, fast_compat);
        assert_eq!(
            (
                fast_hit.cache_tier,
                fast_hit.cached_tokens,
                fast_hit.exact_next_token
            ),
            (1, prompt_len, Some(42))
        );

        cache.record_l1_resident(&PROMPT, &[], &[42], Some(42));
        let strict_compat =
            PrefillPlan::PageTail.accepts_resident(cache.l1_prompt_len, prompt_len, prompt_len);
        let strict_hit = cache.take_l1_match(&PROMPT, &[], false, strict_compat);
        assert_eq!(
            (
                strict_hit.cache_tier,
                strict_hit.cached_tokens,
                strict_hit.exact_next_token
            ),
            (1, prompt_len, Some(42))
        );
    }

    #[test]
    fn l1_and_recent_lcp_reject_same_res_different_image_and_literal_image_pad() {
        let mut cache = memory_only_cache();
        let span_a = span(4, 4, 0xAA);
        let span_b = span(4, 4, 0xBB);
        let span_c = span(PROMPT.len() + 2, 4, 0xCC);
        let turn2 = [PROMPT.as_slice(), &[7, 8, 9, 10, 11, 12, 13, 14]].concat();

        // Record Turn 1 with image A in L1 and recent prompts.
        cache.record_l1_resident(&PROMPT, &[span_a], &[7], Some(7));
        cache.record_recent_prompt(&PROMPT, &[span_a]);
        let probe = cache.probe();

        // Read-only probe hits for same image A and does NOT consume L1.
        assert_eq!(probe.match_len(&PROMPT, &[span_a], false), PROMPT.len());
        assert_eq!(
            probe.match_len(&turn2, &[span_a, span_c], true),
            PROMPT.len()
        );
        // Different image B of identical resolution MUST miss both probe and LCP.
        assert_eq!(probe.match_len(&PROMPT, &[span_b], false), 0);
        assert_eq!(probe.match_len(&turn2, &[span_b], true), 0);
        assert_eq!(cache.best_recent_lcp(&PROMPT, &[span_b]), 4);
        // Literal `<|image_pad|>` text prompt (no spans) MUST miss cached image A.
        assert_eq!(probe.match_len(&PROMPT, &[], false), 0);
        assert_eq!(cache.best_recent_lcp(&PROMPT, &[]), 4);
        // Multi-image `[A] -> [A, C]` hits at `PROMPT.len()` (prefix covering A).
        assert_eq!(
            cache.best_recent_lcp(&turn2, &[span_a, span_c]),
            PROMPT.len()
        );

        // Consuming L1 match with `[A, C]` succeeds after multiple non-consuming probe calls.
        let hit = cache.take_l1_match(&turn2, &[span_a, span_c], true, true);
        assert_eq!((hit.cache_tier, hit.cached_tokens), (1, PROMPT.len()));
        assert_eq!(probe.match_len(&PROMPT, &[span_a], false), 0);

        // Reverse: text-only cached prompt MUST miss a multimodal prompt with identical token IDs.
        cache.record_l1_resident(&PROMPT, &[], &[7], Some(7));
        assert_eq!(probe.match_len(&PROMPT, &[span_a], false), 0);
        assert_eq!(
            cache
                .take_l1_match(&PROMPT, &[span_a], false, true)
                .cached_tokens,
            0
        );
    }

    #[test]
    fn prefix_cache_probe_matches_l2_nvme_without_mutating_hit_counters() {
        let dir = tempfile::tempdir().expect("tempdir");
        let nvme = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "probe-fp".into()).unwrap();
        let probe =
            PrefixCacheProbe::new(nvme.clone_handle(), PrefillPlan::Chunked(512), 4096, false);
        let span_a = span(4, 4, 0x11);
        let span_b = span(4, 4, 0x22);
        let span_c = span(PROMPT.len() + 2, 4, 0x33);

        let mut meta = crate::kv::DiskCheckpointMeta::new("probe-fp", PROMPT.to_vec(), 64);
        meta.has_next_token = true;
        meta.next_token = 99;
        meta.multimodal_spans = vec![span_a];
        nvme.store()
            .unwrap()
            .store_async(meta, Some(Arc::new(vec![7u8; 64])), 64, None);
        nvme.flush();

        let turn2 = [PROMPT.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]].concat();
        assert_eq!(probe.match_len(&PROMPT, &[span_a], false), PROMPT.len());
        assert_eq!(probe.match_len(&PROMPT, &[span_a], true), 0);
        assert_eq!(
            probe.match_len(&turn2, &[span_a, span_c], true),
            PROMPT.len()
        );
        assert_eq!(probe.match_len(&PROMPT, &[span_b], false), 0);
        assert_eq!(probe.match_len(&PROMPT, &[], false), 0);
        assert_eq!(nvme.store().unwrap().hits(), 0);
    }

    fn store_sized_nvme_entry(cache: &NvmeStateCache, tokens: &[i32], byte_val: u8, bytes: usize) {
        let meta =
            crate::kv::DiskCheckpointMeta::new(cache.fingerprint(), tokens.to_vec(), bytes as u64);
        cache.store().unwrap().store_async(
            meta,
            Some(Arc::new(vec![byte_val; bytes])),
            bytes,
            None,
        );
    }

    #[test]
    fn root_pinning_protects_shared_system_prompt_against_leaf_eviction_and_unpins_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Disk quota ~2.5 MiB: holds ~2 unique 1 MiB checkpoints at a time.
        let nvme =
            NvmeStateCache::open(Some(dir.path()), 2.5 / 1024.0, 24.0, "pin-fp".into()).unwrap();
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            PrefillPlan::Chunked(512),
            4096,
            true,
        ));
        let mut mgr = PrefixCacheManager {
            nvme: nvme.clone_handle(),
            probe,
            bufs: AsyncSnapshotBuffers::default(),
            pending_bcs: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::new(),
            pinned_root: None,
            rewind_cfg: RewindKeepConfig::default(),
            l1_hits: 0,
            l1_rewinds: 0,
            l2_hits: 0,
            l2_async_snapshots: 0,
            last_snapshot_stall_ms: 0.0,
            max_snapshot_stall_ms: 0.0,
        };

        let root: Vec<i32> = (100..132).collect();
        let mut leaf1 = root.clone();
        leaf1.extend(1..20);
        let mut leaf2 = root.clone();
        leaf2.extend(50..70);
        let mut leaf3 = root.clone();
        leaf3.extend(90..110);

        let plan = PromptCachePlan {
            sys_prefix_len: root.len(),
            allow_nvme_spill: true,
            ..PromptCachePlan::default()
        };
        assert!(mgr.pin_root_for_plan(&leaf1, &[], &plan));
        assert_eq!(mgr.stats().pinned_root_tokens, root.len());

        // Store pinned root + 3 distinct 1 MiB leaf checkpoints exceeding the 2.5 MiB cap.
        store_sized_nvme_entry(&nvme, &root, 0x11, 1024 * 1024);
        nvme.flush();
        store_sized_nvme_entry(&nvme, &leaf1, 0x22, 1024 * 1024);
        nvme.flush();
        store_sized_nvme_entry(&nvme, &leaf2, 0x33, 1024 * 1024);
        nvme.flush();
        store_sized_nvme_entry(&nvme, &leaf3, 0x44, 1024 * 1024);
        nvme.flush();

        // Pinned root MUST survive all leaf evictions while older leaf1/leaf2 are reclaimed.
        assert!(nvme.has_exact(&root, &[], false));
        assert!(!nvme.has_exact(&leaf1, &[], false));

        // Replacing pin with leaf3 + explicit GC unpins root; clear_cache_state clears pin cleanly.
        assert!(mgr.pin_root_prefix(&leaf3, &[]));
        assert_eq!(mgr.pinned_root_tokens(), leaf3.len());
        mgr.clear_cache_state();
        assert_eq!(mgr.pinned_root_tokens(), 0);
        assert_eq!(nvme.store().unwrap().pinned_root(), None);
    }

    struct RewindProbeHost {
        can_rewind: bool,
        rewound_to: Vec<usize>,
        misses: usize,
        l1_hits: usize,
    }

    impl PrefixCacheHost for &mut RewindProbeHost {
        fn cache_meta(&self) -> store::HostCacheMeta {
            store::HostCacheMeta {
                max_ctx: 4096,
                vram_kv_cap_tokens: 4096,
                prefill_plan: PrefillPlan::Chunked(512),
                can_rewind_default: self.can_rewind,
                external_kv: store::ExternalKvKind::None,
            }
        }
        fn slot_meta(&self, _: usize) -> store::SlotTransferMeta<'_> {
            unreachable!("no NVMe D2H/H2D should occur on L1 rewind fast path")
        }
        fn arena_snapshot_segments(
            &self,
            _: usize,
            _: usize,
        ) -> Vec<crate::state::SnapshotSegment> {
            Vec::new()
        }
        fn state_transfer_mut(
            &mut self,
        ) -> (
            &mut xedeek_gpu::L0Runtime,
            Option<&mut crate::state::StateArena>,
            store::ExternalKvTransfer<'_>,
        ) {
            unreachable!("no GPU DMA should occur on L1 rewind fast path")
        }
        fn on_l1_hit(&mut self, _: usize) {
            self.l1_hits += 1;
        }
        fn can_rewind_l1_in_place(&self, resident: usize, keep: usize) -> bool {
            self.can_rewind && keep < resident
        }
        fn rewind_l1_in_place(&mut self, keep_tokens: usize) -> Result<(), EngineError> {
            self.rewound_to.push(keep_tokens);
            Ok(())
        }
        fn reset_for_miss(&mut self, _: usize, _: bool) -> Result<(), EngineError> {
            self.misses += 1;
            Ok(())
        }
        fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn read_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            _: (usize, usize),
            _: (usize, usize),
            _: (usize, usize, usize, usize),
            _: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn extract_hot_sketch(&self, _: usize) -> Vec<u16> {
            Vec::new()
        }
        fn prepare_restore_kv_backing(
            &mut self,
            _: usize,
            _: usize,
            _: bool,
        ) -> Result<(bool, Vec<i32>), EngineError> {
            Ok((false, Vec::new()))
        }
        fn write_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            _: (usize, usize),
            _: (usize, usize),
            _: [&[u8]; 4],
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn finish_restore_metadata(
            &mut self,
            _: usize,
            _: [i32; 2],
            _: (usize, usize),
            _: &[u16],
            _: bool,
        ) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[test]
    fn lookup_and_restore_uses_rewind_keep_in_place_without_nvme_copy() {
        let mut cache = memory_only_cache();
        let shared: Vec<i32> = (1..129).collect();
        let think_suffix: Vec<i32> = (9000..9032).collect();
        cache.record_l1_resident(&shared, &[], &think_suffix, Some(77));

        let mut turn2 = shared.clone();
        turn2.extend(500..520);
        let mut host = RewindProbeHost {
            can_rewind: true,
            rewound_to: Vec::new(),
            misses: 0,
            l1_hits: 0,
        };
        let out = cache
            .lookup_and_restore(&mut host, &turn2, &[], false)
            .unwrap();
        assert_eq!(
            (out.cache_tier, out.cached_tokens, out.exact_next_token),
            (1, 128, None)
        );
        assert_eq!(host.rewound_to, vec![128]);
        assert_eq!(host.misses, 0);
        assert_eq!((cache.stats().l1_hits, cache.stats().l1_rewinds), (1, 1));

        // Non-rewindable GDN host must miss and invoke `reset_for_miss` instead of corrupting state.
        cache.record_l1_resident(&shared, &[], &think_suffix, Some(77));
        let mut gdn_host = RewindProbeHost {
            can_rewind: false,
            rewound_to: Vec::new(),
            misses: 0,
            l1_hits: 0,
        };
        let miss = cache
            .lookup_and_restore(&mut gdn_host, &turn2, &[], false)
            .unwrap();
        assert_eq!((miss.cache_tier, miss.cached_tokens), (0, 0));
        assert_eq!(gdn_host.misses, 1);
        assert_eq!(gdn_host.rewound_to, Vec::<usize>::new());
    }

    struct ColdSessionMockHost {
        cfg: xedeek_core::ModelConfig,
        page_k_b: usize,
        page_s_b: usize,
        total_pages: usize,
        pages_k: Vec<Vec<u8>>,
        pages_v: Vec<Vec<u8>>,
        pages_ks: Vec<Vec<u8>>,
        pages_vs: Vec<Vec<u8>>,
        restored_hot_ranges: Vec<(usize, usize)>,
        mounted: Option<(
            crate::kv::ColdBoxDirectory,
            crate::kv::MountedCheckpointGuard,
        )>,
    }

    impl ColdSessionMockHost {
        fn new(total_pages: usize) -> Self {
            let mut cfg = xedeek_core::ModelConfig {
                num_key_value_heads: 2,
                head_dim: 128,
                ..Default::default()
            };
            cfg.mixer.qsa_indexer_heads = 0;
            cfg.mixer.qsa_compress = 0;
            let (page_k_b, page_s_b) = crate::kv::paged::kv_page_byte_strides(
                xedeek_core::quant::kv_q4::KvQuantMode::Q8_0,
                2,
                128,
            );
            let make = |n: usize, len: usize, base: u8| -> Vec<Vec<u8>> {
                (0..n)
                    .map(|p| vec![base.wrapping_add(p as u8); len])
                    .collect()
            };
            Self {
                cfg,
                page_k_b,
                page_s_b,
                total_pages,
                pages_k: make(total_pages, page_k_b, 0x10),
                pages_v: make(total_pages, page_k_b, 0x30),
                pages_ks: make(total_pages, page_s_b, 0x50),
                pages_vs: make(total_pages, page_s_b, 0x70),
                restored_hot_ranges: Vec::new(),
                mounted: None,
            }
        }

        fn empty_like(&self) -> Self {
            Self {
                cfg: self.cfg,
                page_k_b: self.page_k_b,
                page_s_b: self.page_s_b,
                total_pages: self.total_pages,
                pages_k: vec![vec![0u8; self.page_k_b]; self.total_pages],
                pages_v: vec![vec![0u8; self.page_k_b]; self.total_pages],
                pages_ks: vec![vec![0u8; self.page_s_b]; self.total_pages],
                pages_vs: vec![vec![0u8; self.page_s_b]; self.total_pages],
                restored_hot_ranges: Vec::new(),
                mounted: None,
            }
        }
    }

    impl PrefixCacheHost for &mut ColdSessionMockHost {
        fn cache_meta(&self) -> store::HostCacheMeta {
            store::HostCacheMeta {
                max_ctx: 4096,
                vram_kv_cap_tokens: 256,
                prefill_plan: PrefillPlan::Chunked(512),
                can_rewind_default: false,
                external_kv: store::ExternalKvKind::Tiered {
                    num_layers: 1,
                    page_k_bytes: self.page_k_b,
                    page_s_bytes: self.page_s_b,
                },
            }
        }
        fn slot_meta(&self, _: usize) -> store::SlotTransferMeta<'_> {
            store::SlotTransferMeta {
                tok_hist: [42, 99],
                has_host_sparse_kv: true,
                migrated: true,
                use_paged_vram: false,
                page_table: &[],
            }
        }
        fn arena_snapshot_segments(
            &self,
            _: usize,
            _: usize,
        ) -> Vec<crate::state::SnapshotSegment> {
            Vec::new()
        }
        fn state_transfer_mut(
            &mut self,
        ) -> (
            &mut xedeek_gpu::L0Runtime,
            Option<&mut crate::state::StateArena>,
            store::ExternalKvTransfer<'_>,
        ) {
            unreachable!("O(1) cold-NVMe host path must not require GPU DMA")
        }
        fn on_l1_hit(&mut self, _: usize) {}
        fn reset_for_miss(&mut self, _: usize, _: bool) -> Result<(), EngineError> {
            self.mounted = None;
            Ok(())
        }
        fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn read_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            (start_page, num_pages): (usize, usize),
            _: (usize, usize),
            _: (usize, usize, usize, usize),
            on_slices: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
        ) -> Result<(), EngineError> {
            let concat = |src: &[Vec<u8>]| -> Vec<u8> {
                src[start_page..start_page + num_pages]
                    .iter()
                    .flat_map(|v| v.iter().copied())
                    .collect()
            };
            let (k, v, ks, vs) = (
                concat(&self.pages_k),
                concat(&self.pages_v),
                concat(&self.pages_ks),
                concat(&self.pages_vs),
            );
            on_slices(&k, &v, &ks, &vs);
            Ok(())
        }
        fn extract_hot_sketch(&self, _: usize) -> Vec<u16> {
            Vec::new()
        }
        fn prepare_restore_kv_backing(
            &mut self,
            _: usize,
            _: usize,
            _: bool,
        ) -> Result<(bool, Vec<i32>), EngineError> {
            self.mounted = None;
            Ok((false, Vec::new()))
        }
        fn write_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            (start_page, num_pages): (usize, usize),
            _: (usize, usize),
            [k, v, ks, vs]: [&[u8]; 4],
        ) -> Result<(), EngineError> {
            self.restored_hot_ranges.push((start_page, num_pages));
            for i in 0..num_pages {
                let lp = start_page + i;
                let (pk, ps) = (self.page_k_b, self.page_s_b);
                self.pages_k[lp].copy_from_slice(&k[i * pk..(i + 1) * pk]);
                self.pages_v[lp].copy_from_slice(&v[i * pk..(i + 1) * pk]);
                self.pages_ks[lp].copy_from_slice(&ks[i * ps..(i + 1) * ps]);
                self.pages_vs[lp].copy_from_slice(&vs[i * ps..(i + 1) * ps]);
            }
            Ok(())
        }
        fn finish_restore_metadata(
            &mut self,
            _: usize,
            _: [i32; 2],
            _: (usize, usize),
            _: &[u16],
            _: bool,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn capture_cold_extents(
            &mut self,
            _: usize,
            num_tokens: usize,
        ) -> Result<Option<store::ColdExtentCapture>, EngineError> {
            let total_pages = num_tokens.div_ceil(crate::kv::KV_PAGE_TOKENS);
            let (sink_pages, tail_pages) = (1usize, 2usize);
            let tail_start = total_pages - tail_pages;
            let page_bytes = 2 * (self.page_k_b + self.page_s_b);
            let mut entries = Vec::new();
            let mut pages = Vec::new();
            for lp in sink_pages..tail_start {
                let mut packed = Vec::with_capacity(page_bytes);
                packed.extend_from_slice(&self.pages_k[lp]);
                packed.extend_from_slice(&self.pages_v[lp]);
                packed.extend_from_slice(&self.pages_ks[lp]);
                packed.extend_from_slice(&self.pages_vs[lp]);
                entries.push((0u16, lp as u32));
                pages.push(packed);
            }
            let dir = crate::kv::ColdBoxDirectory {
                num_kv_layers: 1,
                total_pages: total_pages as u32,
                hot_sink_pages: sink_pages as u32,
                hot_tail_start_page: tail_start as u32,
                hot_tail_pages: tail_pages as u32,
                cold_entries: entries,
                dc_box_summary: vec![0xCC; 16],
            };
            Ok(Some(store::ColdExtentCapture {
                hot_sink_pages: sink_pages,
                hot_tail_start_page: tail_start,
                hot_tail_pages: tail_pages,
                payload: crate::kv::ColdExtentPayload {
                    box_payload: dir.encode(),
                    cold_kv_page_bytes: page_bytes as u32,
                    cold_kv_page_count: pages.len() as u32,
                    existing_cold_kv_hashes: Vec::new(),
                    cold_kv_pages: pages,
                },
            }))
        }
        fn mount_cold_extents(
            &mut self,
            _: usize,
            _: usize,
            box_dir: &crate::kv::ColdBoxDirectory,
            guard: crate::kv::MountedCheckpointGuard,
        ) -> Result<bool, EngineError> {
            self.mounted = Some((box_dir.clone(), guard));
            Ok(true)
        }
    }

    #[test]
    fn prefix_cache_cold_session_saves_o1_hot_state_and_lazily_mounts_extents() {
        let dir = tempfile::tempdir().unwrap();
        let nvme =
            NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "cold-mock-fp".into()).unwrap();
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            PrefillPlan::Chunked(512),
            4096,
            false,
        ));
        let mut mgr = PrefixCacheManager {
            nvme: nvme.clone_handle(),
            probe,
            bufs: AsyncSnapshotBuffers::default(),
            pending_bcs: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::new(),
            pinned_root: None,
            rewind_cfg: RewindKeepConfig::default(),
            l1_hits: 0,
            l1_rewinds: 0,
            l2_hits: 0,
            l2_async_snapshots: 0,
            last_snapshot_stall_ms: 0.0,
            max_snapshot_stall_ms: 0.0,
        };
        let tokens: Vec<i32> = (1..=1024).collect(); // 16 pages: 1 sink + 13 cold + 2 tail
        let mut src_host = ColdSessionMockHost::new(16);
        mgr.save_checkpoint(&mut src_host, &tokens, &[], Some(777), true)
            .unwrap();
        mgr.flush_nvme();

        let store = nvme.store().unwrap();
        let meta = store
            .find_longest_prefix("cold-mock-fp", &tokens, &[], false, false, 0, 0)
            .unwrap();
        assert_eq!(meta.qsa_num_pages, 3); // O(1): only 1 sink + 2 tail pages in hot slab!
        assert_eq!(meta.cold_kv_page_count, 13);
        assert_eq!(meta.cold_kv_block_hashes.len(), 13);

        let mut dst_host = src_host.empty_like();
        let out = mgr
            .lookup_and_restore(&mut dst_host, &tokens, &[], false)
            .unwrap();
        assert_eq!(
            (out.cache_tier, out.cached_tokens, out.exact_next_token),
            (2, 1024, Some(777))
        );
        // Only L0 sink (0..1) and L1_hot tail (14..16) were restored eagerly; cold pages 1..14 remain zeroed!
        assert_eq!(dst_host.restored_hot_ranges, vec![(0, 1), (14, 2)]);
        assert_eq!(dst_host.pages_k[0], src_host.pages_k[0]);
        assert_eq!(dst_host.pages_k[15], src_host.pages_k[15]);
        assert_eq!(dst_host.pages_k[5], vec![0u8; src_host.page_k_b]);

        // Cold extents are lazily mounted and pinned against GC until host resets/drops.
        let hash = meta.hash.unwrap();
        assert!(store.is_checkpoint_mounted(hash));
        let (mounted_dir, guard) = dst_host.mounted.as_ref().unwrap();
        assert_eq!(mounted_dir.cold_entries.len(), 13);
        let page5_raw = guard.read_cold_kv_block(4).unwrap(); // cold index 4 == logical page 5
        assert_eq!(
            &page5_raw[..src_host.page_k_b],
            src_host.pages_k[5].as_slice()
        );

        (&mut dst_host).reset_for_miss(0, true).unwrap();
        assert!(!store.is_checkpoint_mounted(hash));
    }

    #[derive(Clone, Copy)]
    enum OfflineBcsSrc {
        LiveKvK { slot: usize, page: usize },
        LiveKvV { slot: usize, page: usize },
        LiveKvKs { slot: usize, page: usize },
        LiveKvVs { slot: usize, page: usize },
        GpuStage { gpu_off: usize, len: usize },
    }

    struct OfflineBcsJob {
        src: OfflineBcsSrc,
        host_off: usize,
    }

    struct OfflineBcsSimState {
        page_k_b: usize,
        page_s_b: usize,
        rec_bytes: usize,
        recurrent: Vec<Vec<u8>>,
        kv_k: Vec<Vec<Vec<u8>>>,
        kv_v: Vec<Vec<Vec<u8>>>,
        kv_ks: Vec<Vec<Vec<u8>>>,
        kv_vs: Vec<Vec<Vec<u8>>>,
        stage_gpu: Vec<u8>,
        stage_host: Vec<u8>,
        ccs_d2d_ops: usize,
        ccs_signals: u64,
        ccs_syncs: usize,
        bcs_waits: usize,
        bcs_completions: usize,
    }

    impl OfflineBcsSimState {
        fn new(slots: usize, pages_per_slot: usize) -> Self {
            let (page_k_b, page_s_b, rec_bytes) = (256, 64, 512);
            let mk_pages = |base: u8| -> Vec<Vec<Vec<u8>>> {
                (0..slots)
                    .map(|s| {
                        (0..pages_per_slot)
                            .map(|p| vec![base.wrapping_add((s * 16 + p) as u8); page_k_b])
                            .collect()
                    })
                    .collect()
            };
            let mk_scales = |base: u8| -> Vec<Vec<Vec<u8>>> {
                (0..slots)
                    .map(|s| {
                        (0..pages_per_slot)
                            .map(|p| vec![base.wrapping_add((s * 16 + p) as u8); page_s_b])
                            .collect()
                    })
                    .collect()
            };
            let recurrent = (0..slots)
                .map(|s| vec![0x90u8.wrapping_add(s as u8); rec_bytes])
                .collect();
            Self {
                page_k_b,
                page_s_b,
                rec_bytes,
                recurrent,
                kv_k: mk_pages(0x10),
                kv_v: mk_pages(0x30),
                kv_ks: mk_scales(0x50),
                kv_vs: mk_scales(0x70),
                stage_gpu: Vec::new(),
                stage_host: Vec::new(),
                ccs_d2d_ops: 0,
                ccs_signals: 0,
                ccs_syncs: 0,
                bcs_waits: 0,
                bcs_completions: 0,
            }
        }

        fn mutate_token1_decode(&mut self, slot: usize, tail_page: usize, tag: u8) {
            self.recurrent[slot].fill(tag);
            self.kv_k[slot][tail_page].fill(tag);
            self.kv_v[slot][tail_page].fill(tag);
            self.kv_ks[slot][tail_page].fill(tag);
            self.kv_vs[slot][tail_page].fill(tag);
        }

        fn wipe_slot(&mut self, slot: usize) {
            self.recurrent[slot].fill(0);
            for p in 0..self.kv_k[slot].len() {
                self.kv_k[slot][p].fill(0);
                self.kv_v[slot][p].fill(0);
                self.kv_ks[slot][p].fill(0);
                self.kv_vs[slot][p].fill(0);
            }
        }
    }

    struct DeferredOfflineFence {
        sim: Arc<std::sync::Mutex<OfflineBcsSimState>>,
        wait_seq: u64,
        jobs: Vec<OfflineBcsJob>,
        done: bool,
    }

    impl store::OfflineBcsFence for DeferredOfflineFence {
        fn is_complete(&self) -> bool {
            self.done
        }

        fn wait_and_read_stage(&mut self) -> Result<Vec<u8>, EngineError> {
            let mut s = self.sim.lock().unwrap();
            assert!(
                s.ccs_signals >= self.wait_seq,
                "BCS waited on unsignaled CCS VRAM semaphore"
            );
            s.bcs_waits += 1;
            if !self.done {
                for job in &self.jobs {
                    let bytes: Vec<u8> = match job.src {
                        OfflineBcsSrc::LiveKvK { slot, page } => s.kv_k[slot][page].clone(),
                        OfflineBcsSrc::LiveKvV { slot, page } => s.kv_v[slot][page].clone(),
                        OfflineBcsSrc::LiveKvKs { slot, page } => s.kv_ks[slot][page].clone(),
                        OfflineBcsSrc::LiveKvVs { slot, page } => s.kv_vs[slot][page].clone(),
                        OfflineBcsSrc::GpuStage { gpu_off, len } => {
                            s.stage_gpu[gpu_off..gpu_off + len].to_vec()
                        }
                    };
                    let end = job.host_off + bytes.len();
                    s.stage_host[job.host_off..end].copy_from_slice(&bytes);
                }
                s.bcs_completions += 1;
                self.done = true;
            }
            Ok(s.stage_host.clone())
        }
    }

    struct OfflineAsyncBcsHost {
        sim: Arc<std::sync::Mutex<OfflineBcsSimState>>,
        page_k_b: usize,
        page_s_b: usize,
        rec_bytes: usize,
    }

    impl OfflineAsyncBcsHost {
        fn new(slots: usize, pages_per_slot: usize) -> Self {
            let sim = OfflineBcsSimState::new(slots, pages_per_slot);
            Self {
                page_k_b: sim.page_k_b,
                page_s_b: sim.page_s_b,
                rec_bytes: sim.rec_bytes,
                sim: Arc::new(std::sync::Mutex::new(sim)),
            }
        }

        fn counters(&self) -> (usize, u64, usize, usize, usize) {
            let s = self.sim.lock().unwrap();
            (
                s.ccs_d2d_ops,
                s.ccs_signals,
                s.ccs_syncs,
                s.bcs_waits,
                s.bcs_completions,
            )
        }

        fn slot_snapshot(&self, slot: usize) -> (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
            let s = self.sim.lock().unwrap();
            (
                s.recurrent[slot].clone(),
                s.kv_k[slot].clone(),
                s.kv_ks[slot].clone(),
            )
        }
    }

    impl PrefixCacheHost for &mut OfflineAsyncBcsHost {
        fn cache_meta(&self) -> store::HostCacheMeta {
            store::HostCacheMeta {
                max_ctx: 4096,
                vram_kv_cap_tokens: 4096,
                prefill_plan: PrefillPlan::Chunked(512),
                can_rewind_default: false,
                external_kv: store::ExternalKvKind::Tiered {
                    num_layers: 1,
                    page_k_bytes: self.page_k_b,
                    page_s_bytes: self.page_s_b,
                },
            }
        }
        fn slot_meta(&self, _: usize) -> store::SlotTransferMeta<'_> {
            store::SlotTransferMeta {
                tok_hist: [11, 22],
                has_host_sparse_kv: false,
                migrated: false,
                use_paged_vram: false,
                page_table: &[],
            }
        }
        fn arena_snapshot_segments(
            &self,
            _: usize,
            n_tok: usize,
        ) -> Vec<crate::state::SnapshotSegment> {
            let kind = crate::state::StateKind::RecurrentFixed {
                byte_len: self.rec_bytes,
                ring: None,
                rollback: crate::state::RollbackKind::SnapshotReplay,
            };
            vec![crate::state::SnapshotSegment {
                descriptor_idx: 0,
                slice: crate::causal_target::DevSlice::null(),
                byte_len: if n_tok == 0 { 0 } else { self.rec_bytes },
                kind,
            }]
        }
        fn state_transfer_mut(
            &mut self,
        ) -> (
            &mut xedeek_gpu::L0Runtime,
            Option<&mut crate::state::StateArena>,
            store::ExternalKvTransfer<'_>,
        ) {
            unreachable!("offline async BCS mock runs via try_offline_async_capture")
        }
        fn on_l1_hit(&mut self, _: usize) {}
        fn reset_for_miss(&mut self, slot: usize, _: bool) -> Result<(), EngineError> {
            self.sim.lock().unwrap().wipe_slot(slot);
            Ok(())
        }
        fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn read_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            _: (usize, usize),
            _: (usize, usize),
            _: (usize, usize, usize, usize),
            _: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn extract_hot_sketch(&self, _: usize) -> Vec<u16> {
            Vec::new()
        }
        fn prepare_restore_kv_backing(
            &mut self,
            _: usize,
            _: usize,
            _: bool,
        ) -> Result<(bool, Vec<i32>), EngineError> {
            Ok((false, Vec::new()))
        }
        fn write_host_kv_overflow(
            &mut self,
            _: usize,
            _: usize,
            _: (usize, usize),
            _: (usize, usize),
            _: [&[u8]; 4],
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn finish_restore_metadata(
            &mut self,
            _: usize,
            _: [i32; 2],
            _: (usize, usize),
            _: &[u16],
            _: bool,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn try_offline_async_capture(
            &mut self,
            slot: usize,
            tokens: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            next_token: Option<i32>,
            tok_hist: [i32; 2],
            layout: &store::StateLayout,
            offs: &store::StateOffsets,
            mut_plan: &store::MutableTailPlan,
        ) -> Option<Result<CaptureOutcome, EngineError>> {
            let mut s = self.sim.lock().unwrap();
            s.stage_gpu.resize(mut_plan.mutable_gpu_bytes.max(64), 0);
            s.stage_host.resize(mut_plan.host_stage_bytes.max(64), 0);

            // CCS Phase 1: immediately copy mutable tail (recurrent + partial KV page) into stage_gpu.
            for a in &mut_plan.arena {
                if a.mut_len > 0 {
                    let src = s.recurrent[slot][a.imm_len..a.imm_len + a.mut_len].to_vec();
                    s.stage_gpu[a.gpu_off..a.gpu_off + a.mut_len].copy_from_slice(&src);
                    s.ccs_d2d_ops += 1;
                }
            }
            if let Some(tt) = &mut_plan.tiered_tail {
                let p = tt.tail_phys_page;
                let g = tt.layer_gpu_offs[0];
                let k = s.kv_k[slot][p].clone();
                let v = s.kv_v[slot][p].clone();
                let ks = s.kv_ks[slot][p].clone();
                let vs = s.kv_vs[slot][p].clone();
                s.stage_gpu[g[0]..g[0] + tt.page_k_b].copy_from_slice(&k);
                s.stage_gpu[g[1]..g[1] + tt.page_k_b].copy_from_slice(&v);
                s.stage_gpu[g[2]..g[2] + tt.page_s_b].copy_from_slice(&ks);
                s.stage_gpu[g[3]..g[3] + tt.page_s_b].copy_from_slice(&vs);
                s.ccs_d2d_ops += 4;
            }
            // CCS Phase 2: signal VRAM semaphore with ZERO host CCS sync!
            s.ccs_signals += 1;
            let wait_seq = s.ccs_signals;

            // BCS Phase 3: enqueue deferred hardware D2H jobs (immutable full pages + staged tail).
            let mut host_off = 0usize;
            let mut regions = Vec::new();
            let mut jobs = Vec::new();
            let lo = offs.layers[0];
            for p in 0..mut_plan.immutable_vram_pages {
                for (src, buf_off, len) in [
                    (
                        OfflineBcsSrc::LiveKvK { slot, page: p },
                        lo.k + p * self.page_k_b,
                        self.page_k_b,
                    ),
                    (
                        OfflineBcsSrc::LiveKvV { slot, page: p },
                        lo.v + p * self.page_k_b,
                        self.page_k_b,
                    ),
                    (
                        OfflineBcsSrc::LiveKvKs { slot, page: p },
                        lo.k_scales + p * self.page_s_b,
                        self.page_s_b,
                    ),
                    (
                        OfflineBcsSrc::LiveKvVs { slot, page: p },
                        lo.v_scales + p * self.page_s_b,
                        self.page_s_b,
                    ),
                ] {
                    jobs.push(OfflineBcsJob { src, host_off });
                    regions.push((buf_off, host_off, len));
                    host_off = crate::causal_target::align64(host_off + len);
                }
            }
            if mut_plan.mutable_gpu_bytes > 0 {
                jobs.push(OfflineBcsJob {
                    src: OfflineBcsSrc::GpuStage {
                        gpu_off: 0,
                        len: mut_plan.mutable_gpu_bytes,
                    },
                    host_off,
                });
                transfer::register_mutable_stage_regions(host_off, mut_plan, offs, &mut regions);
            }
            drop(s);

            let staged = store::StagedSnapshot {
                tokens: tokens.to_vec(),
                multimodal_spans: multimodal_spans.to_vec(),
                next_token,
                tok_hist,
                layout: layout.clone(),
                payload: store::StagedPayload::Staged {
                    regions,
                    paged_runs: Vec::new(),
                    host_copies: Vec::new(),
                },
                hot_expert_sketch: Vec::new(),
                cold_extents: None,
            };
            let fence = DeferredOfflineFence {
                sim: Arc::clone(&self.sim),
                wait_seq,
                jobs,
                done: false,
            };
            Some(Ok(CaptureOutcome::InFlight {
                pending: PendingBcsSnapshot {
                    slot,
                    staged,
                    fence: PendingFence::OfflineTest(Box::new(fence)),
                },
                host_stall_ms: 0.05,
            }))
        }

        fn try_offline_restore(
            &mut self,
            slot: usize,
            snap: &PrefixSnapshot,
        ) -> Option<Result<(), EngineError>> {
            let mut s = self.sim.lock().unwrap();
            let offs = snap.layout.offsets();
            let buf = snap.state_bytes.as_slice();
            let (rec_off, rec_len) = offs.arena[0];
            s.recurrent[slot].copy_from_slice(&buf[rec_off..rec_off + rec_len]);
            let lo = offs.layers[0];
            for p in 0..snap.layout.kv_num_pages {
                let (ko, so) = (p * self.page_k_b, p * self.page_s_b);
                s.kv_k[slot][p].copy_from_slice(&buf[lo.k + ko..lo.k + ko + self.page_k_b]);
                s.kv_v[slot][p].copy_from_slice(&buf[lo.v + ko..lo.v + ko + self.page_k_b]);
                s.kv_ks[slot][p]
                    .copy_from_slice(&buf[lo.k_scales + so..lo.k_scales + so + self.page_s_b]);
                s.kv_vs[slot][p]
                    .copy_from_slice(&buf[lo.v_scales + so..lo.v_scales + so + self.page_s_b]);
            }
            Some(Ok(()))
        }
    }

    fn nvme_manager_in(dir: &Path, fp: &str) -> (PrefixCacheManager, NvmeStateCache) {
        let nvme = NvmeStateCache::open(Some(dir), 1.0, 24.0, fp.into()).unwrap();
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            PrefillPlan::Chunked(512),
            4096,
            false,
        ));
        let mgr = PrefixCacheManager {
            nvme: nvme.clone_handle(),
            probe,
            bufs: AsyncSnapshotBuffers::default(),
            pending_bcs: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::new(),
            pinned_root: None,
            rewind_cfg: RewindKeepConfig::default(),
            l1_hits: 0,
            l1_rewinds: 0,
            l2_hits: 0,
            l2_async_snapshots: 0,
            last_snapshot_stall_ms: 0.0,
            max_snapshot_stall_ms: 0.0,
        };
        (mgr, nvme)
    }

    #[test]
    fn async_bcs_snapshot_handoff_isolates_token1_mutation_and_roundtrips_bit_exact() {
        let dir = tempfile::tempdir().unwrap();
        let (mut mgr, _nvme) = nvme_manager_in(dir.path(), "bcs-async-roundtrip");
        let mut host = OfflineAsyncBcsHost::new(2, 4);
        let (orig_rec, orig_k, orig_ks) = host.slot_snapshot(0);
        let tokens: Vec<i32> = (1..=130).collect(); // 2 full pages [0..2) + 1 partial tail page [2]

        mgr.save_checkpoint_slot(&mut host, 0, &tokens, &[], Some(777), true)
            .unwrap();

        // CCS staged recurrent + partial tail page and emitted VRAM signal with ZERO host sync or BCS wait.
        assert_eq!(host.counters(), (5, 1, 0, 0, 0));
        assert!(mgr.has_pending_bcs_snapshot());
        assert_eq!(mgr.stats().l2_async_snapshots, 1);

        // Immediately overwrite live VRAM recurrent state & partial tail page (Token-1 Decode on CCS)
        // WHILE hardware BCS D2H is still in flight!
        host.sim.lock().unwrap().mutate_token1_decode(0, 2, 0xEE);

        // Restoring into clean slot 1 awaits the in-flight BCS fence, commits to L2 NVMe, and restores.
        host.sim.lock().unwrap().wipe_slot(1);
        mgr.flush_nvme();
        assert_eq!(host.counters(), (5, 1, 0, 1, 1));
        assert!(!mgr.has_pending_bcs_snapshot());

        let out = mgr
            .lookup_and_restore_slot(&mut host, 1, &tokens, &[], false, false)
            .unwrap();
        assert_eq!(
            (out.cache_tier, out.cached_tokens, out.exact_next_token),
            (2, 130, Some(777))
        );
        let (restored_rec, restored_k, restored_ks) = host.slot_snapshot(1);
        assert_eq!(restored_rec, orig_rec);
        assert_eq!(&restored_k[..3], &orig_k[..3]);
        assert_eq!(&restored_ks[..3], &orig_ks[..3]);
    }

    #[test]
    fn async_bcs_staging_buffer_reuse_awaits_prior_fence_before_launching_next() {
        let dir = tempfile::tempdir().unwrap();
        let (mut mgr, nvme) = nvme_manager_in(dir.path(), "bcs-async-reuse");
        let mut host = OfflineAsyncBcsHost::new(2, 4);
        let tok1: Vec<i32> = (10..140).collect();
        let tok2: Vec<i32> = (200..335).collect();

        mgr.save_checkpoint_slot(&mut host, 0, &tok1, &[], Some(11), true)
            .unwrap();
        assert_eq!(host.counters(), (5, 1, 0, 0, 0));
        assert!(mgr.has_pending_bcs_snapshot());

        // Starting snapshot #2 must await snapshot #1's BCS fence before reusing staging buffers.
        mgr.save_checkpoint_slot(&mut host, 1, &tok2, &[], Some(22), true)
            .unwrap();
        assert_eq!(host.counters(), (10, 2, 0, 1, 1));
        assert!(mgr.has_pending_bcs_snapshot());
        assert_eq!(mgr.stats().l2_async_snapshots, 2);

        mgr.flush_nvme();
        assert_eq!(host.counters(), (10, 2, 0, 2, 2));
        assert!(nvme.has_exact(&tok1, &[], true));
        assert!(nvme.has_exact(&tok2, &[], true));
    }

    #[test]
    fn async_bcs_slot_eviction_and_drop_await_in_flight_snapshot_before_freeing_vram() {
        let dir = tempfile::tempdir().unwrap();
        let (mut mgr, nvme) = nvme_manager_in(dir.path(), "bcs-async-evict-drop");
        let mut host = OfflineAsyncBcsHost::new(2, 4);
        let (orig_rec0, orig_k0, _) = host.slot_snapshot(0);
        let tok0: Vec<i32> = (1..=130).collect();
        let tok1: Vec<i32> = (500..635).collect();

        mgr.save_checkpoint_slot(&mut host, 0, &tok0, &[], Some(5), true)
            .unwrap();
        assert_eq!(host.counters(), (5, 1, 0, 0, 0));

        // Evicting an unrelated slot (slot 1) must NOT stall on slot 0's in-flight BCS snapshot.
        mgr.await_pending_snapshot_for_slot(1).unwrap();
        assert_eq!(host.counters(), (5, 1, 0, 0, 0));
        assert!(mgr.has_pending_bcs_snapshot());

        // Evicting slot 0 awaits BCS fence BEFORE wiping slot 0's immutable VRAM full pages.
        mgr.await_pending_snapshot_for_slot(0).unwrap();
        host.sim.lock().unwrap().wipe_slot(0);
        assert_eq!(host.counters(), (5, 1, 0, 1, 1));
        assert!(!mgr.has_pending_bcs_snapshot());

        // Launch snapshot on slot 1 and immediately drop `mgr` (graceful shutdown): Drop awaits BCS!
        mgr.save_checkpoint_slot(&mut host, 1, &tok1, &[], Some(9), true)
            .unwrap();
        assert_eq!(host.counters(), (10, 2, 0, 1, 1));
        drop(mgr);

        assert_eq!(host.counters(), (10, 2, 0, 2, 2));
        nvme.flush();
        assert!(nvme.has_exact(&tok0, &[], true));
        assert!(nvme.has_exact(&tok1, &[], true));

        // Verify slot 0's persisted L2 snapshot retained pre-wipe full pages + recurrent state.
        let (mut mgr2, _) = nvme_manager_in(dir.path(), "bcs-async-evict-drop");
        let out = mgr2
            .lookup_and_restore_slot(&mut host, 0, &tok0, &[], false, false)
            .unwrap();
        assert_eq!((out.cache_tier, out.cached_tokens), (2, 130));
        let (restored_rec0, restored_k0, _) = host.slot_snapshot(0);
        assert_eq!(restored_rec0, orig_rec0);
        assert_eq!(&restored_k0[..3], &orig_k0[..3]);
    }
}
