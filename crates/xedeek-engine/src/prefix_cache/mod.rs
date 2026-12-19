//! Cross-request 2-tier (L1 VRAM in-place + L2 NVMe `DirectBlockIo`) prefix cache manager
//! (`PrefixCacheManager`) for `FlashNextRunner`, backed by [`crate::kv::NvmePrefixStore`].

pub(crate) mod spec_runner;
mod store;
mod transfer;

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use xedeek_l0::PinnedHostBuffer;
use xedeek_runtime::api::PromptCachePlan;

use crate::dflash2::DFlash2Runner;
use crate::flash_next::model_types::{FlashNextLoadOptions, LoadedModel};
use crate::flash_next::prep::budget::PrefillPlan;
use crate::flash_next::runtime_ops::{reset_slot_state, reset_states};
use crate::flash_next::verify::VerifyWorkspace;
use crate::models::nvme_cache::NvmeStateCache;
use crate::EngineError;
use store::{
    compute_state_layout, finalize_staged_checkpoint, load_nvme_snapshot, match_nvme_meta,
    AuxTailSnapshot, PrefixSnapshot, StagedSnapshot,
};
use transfer::{
    capture_tail_aux, ensure_stage_buf, restore_snapshot_slot, stage_snapshot_d2h_slot,
};

pub use crate::causal_target::PrefixRestore as CacheLookupOutcome;
pub use store::{build_checkpoints, compute_model_fingerprint, MIN_EXACT_PREFIX_LEN};

const MAX_RECENT_PROMPTS: usize = 8;

impl PrefillPlan {
    fn last_chunk_boundary(self, len: usize) -> usize {
        len - len % self.chunk_size()
    }

    // Earlier pages are rounded by wide kernels. Only a whole chunk can be
    // restored before the final page without changing its reduction widths.
    fn checkpoint(self, len: usize, total: usize) -> usize {
        match self.wide_end(total) {
            Some(end) if len < end => self.last_chunk_boundary(len),
            _ => len,
        }
    }

    fn accepts_resident(self, prompt: usize, stored: usize, total: usize) -> bool {
        self.wide_end(prompt) == self.wide_end(total)
            || (stored == prompt && self.checkpoint(stored, total) == stored)
    }

    pub(crate) fn checkpoints(
        self,
        total: usize,
        restored: usize,
        prior_lcp: usize,
        plan: &PromptCachePlan,
        allow_nvme: bool,
    ) -> Vec<usize> {
        let mut cuts = build_checkpoints(total, restored, prior_lcp, plan);
        if self == Self::PageTail {
            for len in &mut cuts {
                *len = self.checkpoint(*len, total);
            }
            // A first turn has no LCP hint. Its exact snapshot stops being
            // reusable once the next turn crosses the open page.
            let boundary = self.last_chunk_boundary(total);
            if allow_nvme && boundary > restored && boundary < total {
                let at = cuts.partition_point(|&len| len < boundary);
                cuts.insert(at, boundary);
            }
            cuts.retain(|&len| len > restored);
            cuts.dedup();
        }
        cuts
    }
}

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

/// Manages 2-tier L1 VRAM in-place sequence reuse and L2 NVMe `DirectBlockIo` persistence.
pub struct PrefixCacheManager {
    nvme: NvmeStateCache,
    stage: Option<PinnedHostBuffer>,
    l1_resident_tokens: Vec<i32>,
    // The remaining resident tokens entered the cache through decode.
    l1_prompt_len: usize,
    l1_next_argmax: Option<i32>,
    l1_dflash2_synced: bool,
    recent_prompts: VecDeque<Vec<i32>>,
    l1_hits: u64,
    l2_hits: u64,
}

impl PrefixCacheManager {
    /// Initializes 2-tier (L1 VRAM + L2 NVMe) prefix cache state for `model` using `opts`.
    pub fn new(
        q3a_path: impl AsRef<Path>,
        model: &mut LoadedModel,
        opts: &FlashNextLoadOptions,
        draft: Option<&DFlash2Runner>,
    ) -> Result<Self, EngineError> {
        let nvme = NvmeStateCache::open(
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
            compute_model_fingerprint(
                q3a_path.as_ref(),
                model,
                draft.map(|d| d.config().aux_layers()),
            ),
        )?;
        let mut stage = None;
        if nvme.enabled() {
            let layout = compute_state_layout(model, model.max_ctx);
            let want = layout
                .gdn_rec_bytes
                .max(layout.gdn_conv_bytes)
                .max(layout.qsa_k_bytes_per_layer)
                .max(layout.ple_hist_bytes);
            if want > 0 {
                ensure_stage_buf(&mut stage, model, want)?;
            }
        }
        Ok(Self {
            nvme,
            stage,
            l1_resident_tokens: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            l1_dflash2_synced: false,
            recent_prompts: VecDeque::with_capacity(MAX_RECENT_PROMPTS),
            l1_hits: 0,
            l2_hits: 0,
        })
    }

    /// Returns `true` when `PromptCachePlan` permits spilling checkpoints to L2 NVMe.
    #[must_use]
    pub fn effective_allow_nvme(&self, plan: &PromptCachePlan) -> bool {
        self.nvme.enabled() && (plan.allow_nvme_spill || *plan == PromptCachePlan::default())
    }

    pub(crate) fn capture_tail_aux(
        &mut self,
        model: &mut LoadedModel,
        vws: &VerifyWorkspace,
        dflash2: &DFlash2Runner,
        pos_start: usize,
        m: usize,
    ) -> Result<Option<AuxTailSnapshot>, EngineError> {
        capture_tail_aux(model, &mut self.stage, vws, dflash2, pos_start, m)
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
        self.l1_prompt_len = 0;
        self.l1_next_argmax = None;
        self.l1_dflash2_synced = false;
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
        generated: &[i32],
        next_argmax: Option<i32>,
        draft_ctx_len: Option<usize>,
    ) {
        self.l1_resident_tokens.clear();
        self.l1_prompt_len = prompt_ids.len();
        self.l1_resident_tokens.extend_from_slice(prompt_ids);
        if generated.len() > 1 {
            self.l1_resident_tokens
                .extend_from_slice(&generated[..generated.len() - 1]);
        }
        self.l1_next_argmax = next_argmax;
        self.l1_dflash2_synced = draft_ctx_len == Some(self.l1_resident_tokens.len());
    }

    /// Records `prompt_ids` in the recent-prompt window for LCP checkpoint prediction.
    pub fn record_recent_prompt(&mut self, prompt_ids: &[i32]) {
        if prompt_ids.len() < MIN_EXACT_PREFIX_LEN {
            return;
        }
        if self.recent_prompts.len() >= MAX_RECENT_PROMPTS {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(prompt_ids.to_vec());
    }

    /// Longest common prefix length between `prompt_ids` and recent prompts.
    #[must_use]
    pub fn best_recent_lcp(&self, prompt_ids: &[i32]) -> usize {
        self.recent_prompts
            .iter()
            .map(|prev| {
                prev.iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    /// Finds the longest L1/L2 prefix match for `prompt_ids` and restores GPU/host state.
    pub(crate) fn lookup_and_restore(
        &mut self,
        model: &mut LoadedModel,
        prompt_ids: &[i32],
        need_logits: bool,
        dflash2_ctx: Option<(&mut DFlash2Runner, &mut VerifyWorkspace)>,
    ) -> Result<CacheLookupOutcome, EngineError> {
        self.lookup_and_restore_slot(model, 0, prompt_ids, need_logits, dflash2_ctx, true)
    }

    fn restore_snap_into_outcome(
        &mut self,
        model: &mut LoadedModel,
        slot: usize,
        prompt_ids: &[i32],
        snap: &PrefixSnapshot,
        dflash2_ctx: Option<(&mut DFlash2Runner, &mut VerifyWorkspace)>,
        t0: Instant,
    ) -> Result<CacheLookupOutcome, EngineError> {
        restore_snapshot_slot(model, slot, &mut self.stage, snap, dflash2_ctx)?;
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

    /// Finds the longest L1 VRAM or L2 NVMe prefix match for `prompt_ids` and restores into `slot`.
    pub(crate) fn lookup_and_restore_slot(
        &mut self,
        model: &mut LoadedModel,
        slot: usize,
        prompt_ids: &[i32],
        need_logits: bool,
        mut dflash2_ctx: Option<(&mut DFlash2Runner, &mut VerifyWorkspace)>,
        allow_l1: bool,
    ) -> Result<CacheLookupOutcome, EngineError> {
        let is_dflash2 = dflash2_ctx.is_some();
        let draft_synced = self.l1_dflash2_synced;
        let compatible = model.prefill_plan.accepts_resident(
            self.l1_prompt_len,
            self.l1_resident_tokens.len(),
            prompt_ids.len(),
        );
        let l1 = self.take_l1_match(
            prompt_ids,
            need_logits,
            is_dflash2,
            allow_l1 && slot == 0 && compatible,
        );
        let l1_len = l1.cached_tokens;
        if let Some((df2, _)) = dflash2_ctx
            .as_mut()
            .filter(|_| !draft_synced || l1_len == 0)
        {
            df2.reset_context();
        }

        if prompt_ids.len() > l1_len && prompt_ids.len() >= MIN_EXACT_PREFIX_LEN {
            let nvme_meta = match_nvme_meta(
                &self.nvme,
                model.prefill_plan,
                prompt_ids,
                need_logits,
                is_dflash2,
                l1_len,
            );
            if let Some(meta) = nvme_meta {
                let t0 = Instant::now();
                if let Some(snap) = self
                    .nvme
                    .store()
                    .and_then(|n| load_nvme_snapshot(n, model, &meta))
                {
                    let out = self.restore_snap_into_outcome(
                        model,
                        slot,
                        prompt_ids,
                        &snap,
                        dflash2_ctx,
                        t0,
                    )?;
                    self.l2_hits += 1;
                    return Ok(out);
                }
            }
        }

        if l1_len > 0 {
            self.l1_hits += 1;
            model.residency.reset_prefill_window(l1_len as u32);
            return Ok(l1);
        }

        if allow_l1 && slot == 0 && model.max_batch_size <= 1 {
            reset_states(model)?;
        } else {
            reset_slot_state(model, slot)?;
        }
        Ok(CacheLookupOutcome::default())
    }

    fn stage_checkpoint_slot(
        &mut self,
        model: &mut LoadedModel,
        slot: usize,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_nvme: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        let Some(nvme) = self.nvme.store().filter(|_| allow_nvme) else {
            return Ok(None);
        };
        if tokens.len() < MIN_EXACT_PREFIX_LEN || tokens.len() > model.max_ctx {
            return Ok(None);
        }
        if nvme.has_exact(
            self.nvme.fingerprint(),
            tokens,
            next_token.is_some(),
            aux_tail.is_some(),
        ) {
            return Ok(None);
        }
        stage_snapshot_d2h_slot(model, slot, &mut self.stage, tokens, next_token, aux_tail)
            .map(Some)
    }

    /// Captures and stores a checkpoint of slot `0` at `tokens` into L2 NVMe when permitted.
    pub(crate) fn save_checkpoint(
        &mut self,
        model: &mut LoadedModel,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_nvme: bool,
    ) -> Result<(), EngineError> {
        self.save_checkpoint_slot(model, 0, tokens, next_token, aux_tail, allow_nvme)
    }

    /// Captures and stores a checkpoint of `slot` at `tokens` into L2 NVMe when permitted.
    pub(crate) fn save_checkpoint_slot(
        &mut self,
        model: &mut LoadedModel,
        slot: usize,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_nvme: bool,
    ) -> Result<(), EngineError> {
        if let Some(staged) =
            self.stage_checkpoint_slot(model, slot, tokens, next_token, aux_tail, allow_nvme)?
        {
            self.finalize_staged_checkpoint(staged);
        }
        Ok(())
    }

    pub(crate) fn stage_prompt_checkpoint(
        &mut self,
        model: &mut LoadedModel,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_nvme: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        self.stage_checkpoint_slot(model, 0, tokens, next_token, aux_tail, allow_nvme)
    }

    /// Taking slot zero for a request consumes the previous mapping before any
    /// fallible restore or prefill can overwrite it. Only completion publishes a new one.
    fn take_l1_match(
        &mut self,
        prompt_ids: &[i32],
        need_logits: bool,
        is_dflash2: bool,
        allow_l1: bool,
    ) -> CacheLookupOutcome {
        let len = self.l1_resident_tokens.len();
        let exact = len == prompt_ids.len();
        let exact_next_token = self
            .l1_next_argmax
            .filter(|_| exact && !need_logits && (!is_dflash2 || self.l1_dflash2_synced));
        let matches = allow_l1
            && len >= MIN_EXACT_PREFIX_LEN
            && (!exact || exact_next_token.is_some())
            && prompt_ids.starts_with(&self.l1_resident_tokens);
        self.invalidate_l1();
        if !matches {
            return CacheLookupOutcome::default();
        }
        CacheLookupOutcome {
            cache_tier: 1,
            cached_tokens: len,
            restore_ms: 0.0,
            exact_next_token,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROMPT: [i32; MIN_EXACT_PREFIX_LEN] = [11; MIN_EXACT_PREFIX_LEN];

    fn memory_only_cache() -> PrefixCacheManager {
        PrefixCacheManager {
            nvme: NvmeStateCache::open(None, 0.0, 0.0, String::new()).unwrap(),
            stage: None,
            l1_resident_tokens: Vec::new(),
            l1_prompt_len: 0,
            l1_next_argmax: None,
            l1_dflash2_synced: false,
            recent_prompts: VecDeque::new(),
            l1_hits: 0,
            l2_hits: 0,
        }
    }

    #[test]
    fn prefill_hints_keep_complete_chunks_and_cuts_in_the_open_page() {
        let hints = PromptCachePlan {
            sys_prefix_len: 96,
            turn_prefix_len: 512,
            explicit_breakpoints: vec![600, 640, 672],
            ..Default::default()
        };
        let plan = PrefillPlan::PageTail;
        assert_eq!(plan.checkpoints(674, 0, 592, &hints, true), [512, 640, 672]);
        assert_eq!(plan.checkpoints(674, 512, 592, &hints, true), [640, 672]);
        assert_eq!(plan.checkpoints(27, 0, 26, &hints, true), [26]);
        assert_eq!(
            PrefillPlan::Chunked(512).checkpoints(674, 0, 592, &hints, true),
            [96, 512, 592, 600, 640, 672]
        );
    }

    #[test]
    fn first_turn_without_hints_keeps_a_reusable_chunk() {
        let hints = PromptCachePlan {
            allow_nvme_spill: true,
            ..Default::default()
        };
        let plan = PrefillPlan::PageTail;
        let none: [usize; 0] = [];
        assert_eq!(plan.checkpoints(6863, 0, 0, &hints, true), [6656]);
        assert_eq!(plan.checkpoints(6863, 0, 0, &hints, false), none);
        assert_eq!(plan.checkpoints(6656, 0, 0, &hints, true), none);
        assert_eq!(plan.checkpoints(6863, 6656, 0, &hints, true), none);
    }

    #[test]
    fn decoded_suffix_must_not_cross_a_wide_prefill_boundary() {
        let plan = PrefillPlan::PageTail;
        assert!(plan.accepts_resident(23, 24, 50));
        assert!(!plan.accepts_resident(63, 64, 64));
        assert!(!plan.accepts_resident(448, 512, 674));
        assert!(plan.accepts_resident(512, 512, 674));
        assert!(plan.accepts_resident(640, 652, 674));
        assert!(!plan.accepts_resident(600, 600, 674));
        assert!(PrefillPlan::Chunked(512).accepts_resident(448, 512, 674));
    }

    #[test]
    fn exact_hit_after_sampling_uses_the_target_argmax_and_consumes_the_mapping() {
        let mut cache = memory_only_cache();
        cache.record_l1_resident(&PROMPT, &[7], Some(42), None);
        let hit = cache.take_l1_match(&PROMPT, false, false, true);
        assert_eq!(hit.exact_next_token, Some(42));
        // A failed restore or decode never publishes a replacement mapping.
        assert_eq!(
            cache
                .take_l1_match(&PROMPT, false, false, true)
                .cached_tokens,
            0
        );
    }

    #[test]
    fn sampled_verify_round_without_raw_argmax_only_reuses_the_committed_prefix() {
        let mut cache = memory_only_cache();
        let committed = [PROMPT.as_slice(), &[7]].concat();
        cache.record_l1_resident(&PROMPT, &[7, 9], None, None);
        assert_eq!(
            cache
                .take_l1_match(&committed, false, false, true)
                .cached_tokens,
            0
        );
        cache.record_l1_resident(&PROMPT, &[7, 9], None, None);
        let extended = [PROMPT.as_slice(), &[7, 15]].concat();
        let hit = cache.take_l1_match(&extended, false, false, true);
        assert_eq!(hit.cached_tokens, committed.len());
        assert_eq!(hit.exact_next_token, None);
    }

    #[test]
    fn target_only_extension_invalidates_exact_dflash2_reuse() {
        let mut cache = memory_only_cache();
        let extended = [PROMPT.as_slice(), &[7]].concat();
        cache.record_l1_resident(&PROMPT, &[7], Some(7), Some(PROMPT.len()));
        let hit = cache.take_l1_match(&extended, false, true, true);
        assert_eq!(hit.cached_tokens, PROMPT.len());
        cache.record_l1_resident(&extended, &[9], Some(9), Some(PROMPT.len()));
        assert_eq!(
            cache
                .take_l1_match(&extended, false, true, true)
                .cached_tokens,
            0
        );
        cache.record_l1_resident(&extended, &[9], Some(9), Some(extended.len()));
        assert_eq!(
            cache
                .take_l1_match(&extended, false, true, true)
                .exact_next_token,
            Some(9)
        );
    }
}
