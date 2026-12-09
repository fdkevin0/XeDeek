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
use crate::flash_next::runtime_ops::{reset_slot_state, reset_states};
use crate::flash_next::verify::VerifyWorkspace;
use crate::kv::NvmePrefixStore;
use crate::EngineError;
use store::{
    compute_state_layout, finalize_staged_checkpoint, load_nvme_snapshot, match_nvme_meta,
    open_nvme_store, AuxTailSnapshot, PrefixSnapshot, StagedSnapshot,
};
use transfer::{
    capture_tail_aux, ensure_stage_buf, restore_snapshot_slot, stage_snapshot_d2h_slot,
};

pub use crate::causal_target::PrefixRestore as CacheLookupOutcome;
pub use store::{build_checkpoints, compute_model_fingerprint, MIN_EXACT_PREFIX_LEN};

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

/// Manages 2-tier L1 VRAM in-place sequence reuse and L2 NVMe `DirectBlockIo` persistence.
pub struct PrefixCacheManager {
    model_fingerprint: String,
    nvme: Option<NvmePrefixStore>,
    stage: Option<PinnedHostBuffer>,
    l1_resident_tokens: Vec<i32>,
    l1_last_first_tok: Option<i32>,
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
    ) -> Result<Self, EngineError> {
        let nvme = open_nvme_store(opts)?;
        let mut stage = None;
        if nvme.is_some() {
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
            model_fingerprint: compute_model_fingerprint(q3a_path.as_ref(), model),
            nvme,
            stage,
            l1_resident_tokens: Vec::new(),
            l1_last_first_tok: None,
            l1_dflash2_synced: false,
            recent_prompts: VecDeque::with_capacity(MAX_RECENT_PROMPTS),
            l1_hits: 0,
            l2_hits: 0,
        })
    }

    /// Returns `true` when `PromptCachePlan` permits spilling checkpoints to L2 NVMe.
    #[must_use]
    pub fn effective_allow_nvme(&self, plan: &PromptCachePlan) -> bool {
        self.nvme.is_some() && (plan.allow_nvme_spill || *plan == PromptCachePlan::default())
    }

    /// Returns whether live DFlash2 context matches the resident L1 prefix tokens.
    #[must_use]
    pub const fn l1_dflash2_synced(&self) -> bool {
        self.l1_dflash2_synced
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
            self.nvme.as_ref(),
            &self.model_fingerprint,
        );
    }

    /// Invalidates L1 resident sequence tracking (called whenever `reset_states` runs directly).
    pub fn invalidate_l1(&mut self) {
        self.l1_resident_tokens.clear();
        self.l1_last_first_tok = None;
        self.l1_dflash2_synced = false;
    }

    /// Flushes any pending async L2 NVMe writes to disk.
    pub fn flush_nvme(&self) {
        if let Some(nvme) = self.nvme.as_ref() {
            nvme.flush();
        }
    }

    /// Non-blocking hint to warm L2 NVMe blocks for the longest cached prefix of `prompt_ids`.
    pub fn prefetch_nvme_prefix(&self, prompt_ids: &[i32]) {
        if let Some(nvme) = self.nvme.as_ref() {
            if let Some(meta) =
                match_nvme_meta(nvme, &self.model_fingerprint, prompt_ids, false, false, 0)
            {
                nvme.prefetch_session_blocks(&meta);
            }
        }
    }

    /// Returns aggregate L1/L2 prefix cache statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = PrefixCacheStats {
            l1_hits: self.l1_hits,
            l2_hits: self.l2_hits,
            ..Default::default()
        };
        if let Some(n) = self.nvme.as_ref() {
            s.l2_entries = n.entries();
            s.l2_disk_bytes = n.disk_bytes();
            s.l2_unique_blocks = n.unique_blocks();
            s.l2_blocks_written = n.blocks_written();
            s.l2_blocks_deduped = n.blocks_deduped();
            s.l2_prefetch_hits = n.prefetch_hits();
        }
        s
    }

    /// Records the live GPU/host resident sequence after a completed request.
    pub fn record_l1_resident(
        &mut self,
        prompt_ids: &[i32],
        generated: &[i32],
        dflash2_synced: bool,
    ) {
        self.l1_resident_tokens.clear();
        self.l1_resident_tokens.extend_from_slice(prompt_ids);
        if generated.len() > 1 {
            self.l1_resident_tokens
                .extend_from_slice(&generated[..generated.len() - 1]);
        }
        self.l1_last_first_tok = generated.last().copied();
        self.l1_dflash2_synced = dflash2_synced;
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
        let l1_len = if allow_l1 && slot == 0 {
            self.match_l1_len(prompt_ids, need_logits, is_dflash2)
        } else {
            self.invalidate_l1();
            0
        };

        if prompt_ids.len() > l1_len && prompt_ids.len() >= MIN_EXACT_PREFIX_LEN {
            let nvme_meta = self.nvme.as_ref().and_then(|n| {
                match_nvme_meta(
                    n,
                    &self.model_fingerprint,
                    prompt_ids,
                    need_logits,
                    is_dflash2,
                    l1_len,
                )
            });
            if let Some(meta) = nvme_meta {
                let t0 = Instant::now();
                if let Some(snap) = self
                    .nvme
                    .as_ref()
                    .and_then(|n| load_nvme_snapshot(n, model, &meta))
                {
                    let df2_pass = dflash2_ctx.as_mut().map(|(d, v)| (&mut **d, &mut **v));
                    let out = self
                        .restore_snap_into_outcome(model, slot, prompt_ids, &snap, df2_pass, t0)?;
                    self.l2_hits += 1;
                    return Ok(out);
                }
            }
        }

        if l1_len > 0 {
            self.l1_hits += 1;
            model.residency.reset_prefill_window(l1_len as u32);
            return Ok(CacheLookupOutcome {
                cache_tier: 1,
                cached_tokens: l1_len,
                restore_ms: 0.0,
                exact_next_token: (l1_len == prompt_ids.len())
                    .then_some(self.l1_last_first_tok)
                    .flatten(),
            });
        }

        self.invalidate_l1();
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
        let Some(nvme) = self.nvme.as_ref().filter(|_| allow_nvme) else {
            return Ok(None);
        };
        if tokens.len() < MIN_EXACT_PREFIX_LEN || tokens.len() > model.max_ctx {
            return Ok(None);
        }
        if nvme.has_exact(
            &self.model_fingerprint,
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

    fn match_l1_len(&self, prompt_ids: &[i32], need_logits: bool, is_dflash2: bool) -> usize {
        let len = self.l1_resident_tokens.len();
        if len < MIN_EXACT_PREFIX_LEN
            || len > prompt_ids.len()
            || !prompt_ids.starts_with(&self.l1_resident_tokens)
        {
            return 0;
        }
        if len == prompt_ids.len()
            && (need_logits
                || self.l1_last_first_tok.is_none()
                || (is_dflash2 && !self.l1_dflash2_synced))
        {
            return 0;
        }
        len
    }
}
