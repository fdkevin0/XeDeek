//! Cross-request 2-tier (L1 VRAM in-place + L2 NVMe `DirectBlockIo`) prefix cache manager
//! (`PrefixCacheManager`), backed by [`crate::kv::NvmePrefixStore`] and [`store::PrefixCacheHost`].

pub(crate) mod probe;
pub(crate) mod store;
mod transfer;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use xedeek_l0::PinnedHostBuffer;
use xedeek_runtime::api::{MultimodalSpanKey, PromptCachePlan};

use crate::kv::nvme::spans_for_prefix;
use crate::kv::nvme_cache::NvmeStateCache;
use crate::EngineError;
use probe::eval_l1_match;
pub(crate) use probe::PrefixCacheProbe;
use store::{
    compute_state_layout, finalize_staged_checkpoint, load_nvme_snapshot, match_nvme_meta,
    PrefixCacheHost, PrefixSnapshot, StagedSnapshot, MIN_EXACT_PREFIX_LEN,
};
use transfer::{ensure_stage_buf, restore_snapshot_slot, stage_snapshot_d2h_slot};

pub use crate::causal_target::PrefixRestore as CacheLookupOutcome;

const MAX_RECENT_PROMPTS: usize = 8;

/// Runtime telemetry counters for [`PrefixCacheManager`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    /// Cumulative L1 VRAM in-place reuse hits.
    pub l1_hits: u64,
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
}

/// Computes the longest common prefix length of two prompts, clamped at the first mismatched
/// multimodal span offset so two different images of identical resolution never share an LCP.
#[must_use]
fn lcp_with_spans(
    prev_ids: &[i32],
    prev_spans: &[MultimodalSpanKey],
    query_ids: &[i32],
    query_spans: &[MultimodalSpanKey],
) -> usize {
    let mut lcp = prev_ids
        .iter()
        .zip(query_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let mut pi = prev_spans.iter().filter(|s| s.token_offset < lcp);
    let mut qi = query_spans.iter().filter(|s| s.token_offset < lcp);
    loop {
        match (pi.next(), qi.next()) {
            (Some(p), Some(q)) if p == q => {}
            (Some(p), Some(q)) => {
                lcp = lcp.min(p.token_offset.min(q.token_offset));
                break;
            }
            (Some(p), None) => {
                lcp = lcp.min(p.token_offset);
                break;
            }
            (None, Some(q)) => {
                lcp = lcp.min(q.token_offset);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

/// Manages 2-tier L1 VRAM in-place sequence reuse and L2 NVMe `DirectBlockIo` persistence.
pub struct PrefixCacheManager {
    nvme: NvmeStateCache,
    probe: Arc<PrefixCacheProbe>,
    stage: Option<PinnedHostBuffer>,
    l1_resident_tokens: Vec<i32>,
    l1_resident_spans: Vec<MultimodalSpanKey>,
    // The remaining resident tokens entered the cache through decode.
    l1_prompt_len: usize,
    l1_next_argmax: Option<i32>,
    recent_prompts: VecDeque<(Vec<i32>, Vec<MultimodalSpanKey>)>,
    l1_hits: u64,
    l2_hits: u64,
}

impl PrefixCacheManager {
    /// Initializes 2-tier (L1 VRAM + L2 NVMe) prefix cache state for `host`.
    pub(crate) fn new(
        q3a_path: impl AsRef<Path>,
        mut host: impl PrefixCacheHost,
        nvme_dir: Option<&Path>,
        nvme_disk_gb: f64,
        nvme_ttl_hours: f64,
    ) -> Result<Self, EngineError> {
        let nvme = NvmeStateCache::open(
            nvme_dir,
            nvme_disk_gb,
            nvme_ttl_hours,
            host.model_fingerprint(q3a_path.as_ref()),
        )?;
        let meta = host.cache_meta();
        let probe = Arc::new(PrefixCacheProbe::new(
            nvme.clone_handle(),
            meta.prefill_plan,
            meta.max_ctx,
        ));
        let mut stage = None;
        if nvme.enabled() {
            let layout = compute_state_layout(&host, meta.max_ctx);
            let want = layout
                .gdn_rec_bytes
                .max(layout.gdn_conv_bytes)
                .max(layout.qsa_k_bytes_per_layer)
                .max(layout.ple_hist_bytes);
            if want > 0 {
                ensure_stage_buf(&mut stage, host.state_transfer_mut().0, want)?;
            }
        }
        Ok(Self {
            nvme,
            probe,
            stage,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::with_capacity(MAX_RECENT_PROMPTS),
            l1_hits: 0,
            l2_hits: 0,
        })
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

    pub(crate) fn finalize_staged_checkpoint(&mut self, staged: StagedSnapshot) {
        finalize_staged_checkpoint(
            staged,
            self.stage.as_ref(),
            self.nvme.store(),
            self.nvme.fingerprint(),
        );
    }

    /// Invalidates L1 resident sequence tracking (called whenever `reset_states` runs directly).
    pub fn invalidate_l1(&mut self) {
        self.l1_resident_tokens.clear();
        self.l1_resident_spans.clear();
        self.l1_prompt_len = 0;
        self.l1_next_argmax = None;
        self.probe.clear_l1();
    }

    /// Flushes any pending async L2 NVMe writes to disk.
    pub fn flush_nvme(&self) {
        self.nvme.flush();
    }

    /// Returns aggregate L1/L2 prefix cache statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = PrefixCacheStats {
            l1_hits: self.l1_hits,
            l2_hits: self.l2_hits,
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
        snap: &PrefixSnapshot,
        t0: Instant,
    ) -> Result<CacheLookupOutcome, EngineError> {
        restore_snapshot_slot(host, slot, &mut self.stage, snap)?;
        let cached_tokens = snap.tokens.len();
        Ok(CacheLookupOutcome {
            cache_tier: 2,
            cached_tokens,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: (cached_tokens == prompt_ids.len())
                .then_some(snap.next_token)
                .flatten(),
        })
    }

    /// Finds the longest L1 VRAM or L2 NVMe prefix match for `(prompt_ids, spans)` and restores into `slot`.
    pub(crate) fn lookup_and_restore_slot(
        &mut self,
        mut host: impl PrefixCacheHost,
        slot: usize,
        prompt_ids: &[i32],
        spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<CacheLookupOutcome, EngineError> {
        let plan = host.cache_meta().prefill_plan;
        let compatible = plan.accepts_resident(
            self.l1_prompt_len,
            self.l1_resident_tokens.len(),
            prompt_ids.len(),
        );
        let l1 = self.take_l1_match(
            prompt_ids,
            spans,
            need_logits,
            allow_l1 && slot == 0 && compatible,
        );
        let l1_len = l1.cached_tokens;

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
                        self.restore_snap_into_outcome(&mut host, slot, prompt_ids, &snap, t0)?;
                    self.l2_hits += 1;
                    return Ok(out);
                }
            }
        }

        if l1_len > 0 {
            self.l1_hits += 1;
            host.on_l1_hit(l1_len);
            return Ok(l1);
        }

        host.reset_for_miss(slot, allow_l1)?;
        Ok(CacheLookupOutcome::default())
    }

    fn stage_checkpoint_slot(
        &mut self,
        mut host: impl PrefixCacheHost,
        slot: usize,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        next_token: Option<i32>,
        allow_nvme: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        let Some(nvme) = self.nvme.store().filter(|_| allow_nvme) else {
            return Ok(None);
        };
        if tokens.len() < MIN_EXACT_PREFIX_LEN || tokens.len() > host.cache_meta().max_ctx {
            return Ok(None);
        }
        let prefix_spans = spans_for_prefix(spans, tokens.len());
        if nvme.has_exact(
            self.nvme.fingerprint(),
            tokens,
            &prefix_spans,
            next_token.is_some(),
            false,
        ) {
            return Ok(None);
        }
        stage_snapshot_d2h_slot(
            &mut host,
            slot,
            &mut self.stage,
            tokens,
            prefix_spans,
            next_token,
        )
        .map(Some)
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

    /// Captures and stores a checkpoint of `slot` at `(tokens, spans)` into L2 NVMe when permitted.
    pub(crate) fn save_checkpoint_slot(
        &mut self,
        host: impl PrefixCacheHost,
        slot: usize,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        next_token: Option<i32>,
        allow_nvme: bool,
    ) -> Result<(), EngineError> {
        if let Some(staged) =
            self.stage_checkpoint_slot(host, slot, tokens, spans, next_token, allow_nvme)?
        {
            self.finalize_staged_checkpoint(staged);
        }
        Ok(())
    }

    pub(crate) fn stage_prompt_checkpoint(
        &mut self,
        host: impl PrefixCacheHost,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        next_token: Option<i32>,
        allow_nvme: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        self.stage_checkpoint_slot(host, 0, tokens, spans, next_token, allow_nvme)
    }

    /// Taking slot zero for a request consumes the previous mapping before any
    /// fallible restore or prefill can overwrite it. Only completion publishes a new one.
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
        ));
        PrefixCacheManager {
            nvme,
            probe,
            stage: None,
            l1_resident_tokens: Vec::new(),
            l1_resident_spans: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            recent_prompts: VecDeque::new(),
            l1_hits: 0,
            l2_hits: 0,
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
        let probe = PrefixCacheProbe::new(nvme.clone_handle(), PrefillPlan::Chunked(512), 4096);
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
}
