//! Cross-request L1/L2/L3 prefix cache manager (`PrefixCacheManager`) for
//! `FlashNextRunner`, backed by `crate::kv::{RadixPrefixIndex, NvmePrefixStore}`.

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
    compute_state_layout, finalize_staged_checkpoint, load_l3_snapshot, match_l3_meta,
    open_nvme_store, AuxTailSnapshot, L2SnapshotStore, PrefixSnapshot, StagedSnapshot,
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
    /// Cumulative L1 in-place reuse hits.
    pub l1_hits: u64,
    /// Cumulative L2 host RAM radix hits.
    pub l2_hits: u64,
    /// Cumulative L3 NVMe SSD hits.
    pub l3_hits: u64,
    /// Current number of cached snapshots in L2 host RAM.
    pub l2_entries: usize,
    /// Current host RAM bytes occupied by L2 snapshots.
    pub l2_used_bytes: usize,
    /// Current number of entries indexed in L3 NVMe SSD.
    pub l3_entries: usize,
    /// Current `.blk` disk usage in bytes on L3 NVMe SSD.
    pub l3_disk_bytes: u64,
    /// Current unique content-addressed `.blk` files live in the L3 block pool.
    pub l3_unique_blocks: usize,
    /// Cumulative physical `.blk` blocks written to SSD.
    pub l3_blocks_written: u64,
    /// Cumulative block writes skipped via content-addressed deduplication.
    pub l3_blocks_deduped: u64,
    /// Cumulative block reads served from the L3 background prefetch cache.
    pub l3_prefetch_hits: u64,
}

/// Manages L1 in-place sequence reuse, L2 host-RAM radix checkpoints, and L3 NVMe persistence.
pub struct PrefixCacheManager {
    model_fingerprint: String,
    l2: L2SnapshotStore,
    nvme: Option<NvmePrefixStore>,
    stage: Option<PinnedHostBuffer>,
    l1_resident_tokens: Vec<i32>,
    l1_last_first_tok: Option<i32>,
    l1_dflash2_synced: bool,
    recent_prompts: VecDeque<Vec<i32>>,
    l1_hits: u64,
    l2_hits: u64,
    l3_hits: u64,
}

impl PrefixCacheManager {
    /// Initializes L1/L2/L3 prefix cache state for `model` using `opts`.
    pub fn new(
        q3a_path: impl AsRef<Path>,
        model: &mut LoadedModel,
        opts: &FlashNextLoadOptions,
    ) -> Result<Self, EngineError> {
        let l2_mb = opts.l2_cache_mb;
        let nvme = open_nvme_store(opts)?;
        let mut stage = None;
        if l2_mb > 0 || nvme.is_some() {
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
            l2: L2SnapshotStore::new(l2_mb)?,
            nvme,
            stage,
            l1_resident_tokens: Vec::new(),
            l1_last_first_tok: None,
            l1_dflash2_synced: false,
            recent_prompts: VecDeque::with_capacity(MAX_RECENT_PROMPTS),
            l1_hits: 0,
            l2_hits: 0,
            l3_hits: 0,
        })
    }

    /// Returns `true` when `PromptCachePlan` permits spilling checkpoints to L3 NVMe.
    #[must_use]
    pub fn effective_allow_l3(&self, plan: &PromptCachePlan) -> bool {
        self.nvme.is_some() && (plan.allow_l3_spill || *plan == PromptCachePlan::default())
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
            &mut self.l2,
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

    /// Clears L2 in-memory snapshots (useful for testing L3 persistence fallback in-process).
    pub fn clear_l2(&mut self) {
        self.l2.clear();
    }

    /// Flushes any pending async L3 NVMe writes to disk.
    pub fn flush_l3(&self) {
        if let Some(nvme) = self.nvme.as_ref() {
            nvme.flush();
        }
    }

    /// Non-blocking hint to warm L3 NVMe blocks for the longest cached prefix of `prompt_ids`.
    pub fn prefetch_l3_prefix(&self, prompt_ids: &[i32]) {
        if let Some(nvme) = self.nvme.as_ref() {
            if let Some(meta) =
                match_l3_meta(nvme, &self.model_fingerprint, prompt_ids, false, false, 0)
            {
                nvme.prefetch_session_blocks(&meta);
            }
        }
    }

    /// Returns aggregate L1/L2/L3 cache statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = PrefixCacheStats {
            l1_hits: self.l1_hits,
            l2_hits: self.l2_hits,
            l3_hits: self.l3_hits,
            l2_entries: self.l2.len(),
            l2_used_bytes: self.l2.used_bytes(),
            ..Default::default()
        };
        if let Some(n) = self.nvme.as_ref() {
            s.l3_entries = n.l3_entries();
            s.l3_disk_bytes = n.l3_disk_bytes();
            s.l3_unique_blocks = n.l3_unique_blocks();
            s.l3_blocks_written = n.l3_blocks_written();
            s.l3_blocks_deduped = n.l3_blocks_deduped();
            s.l3_prefetch_hits = n.l3_prefetch_hits();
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

    /// Finds the longest L1/L2/L3 prefix match for `prompt_ids` and restores GPU/host state.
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
        cache_tier: i32,
    ) -> Result<CacheLookupOutcome, EngineError> {
        let t0 = Instant::now();
        restore_snapshot_slot(model, slot, &mut self.stage, snap, dflash2_ctx)?;
        let cached_tokens = snap.tokens.len();
        Ok(CacheLookupOutcome {
            cache_tier,
            cached_tokens,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: (cached_tokens == prompt_ids.len())
                .then_some(snap.next_token)
                .flatten(),
        })
    }

    /// Finds the longest prefix match for `prompt_ids` and restores it into `slot`.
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
            let l2_hit =
                self.l2
                    .match_longest_up_to(prompt_ids, prompt_ids.len(), need_logits, is_dflash2);
            let l2_len = l2_hit.as_ref().map_or(0, |(_, s)| s.tokens.len());
            let best_floor = l1_len.max(l2_len);

            let l3_meta = (best_floor < prompt_ids.len())
                .then(|| {
                    self.nvme.as_ref().and_then(|n| {
                        match_l3_meta(
                            n,
                            &self.model_fingerprint,
                            prompt_ids,
                            need_logits,
                            is_dflash2,
                            best_floor,
                        )
                    })
                })
                .flatten();
            if let Some(meta) = l3_meta.filter(|m| (m.token_count as usize) > l2_len) {
                let tick = self.l2.next_tick();
                if let Some(snap) = self
                    .nvme
                    .as_ref()
                    .and_then(|n| load_l3_snapshot(n, model, &meta, tick))
                {
                    let df2_pass = dflash2_ctx.as_mut().map(|(d, v)| (&mut **d, &mut **v));
                    let out = self
                        .restore_snap_into_outcome(model, slot, prompt_ids, &snap, df2_pass, 3)?;
                    self.l2.insert(snap);
                    self.l3_hits += 1;
                    return Ok(out);
                }
            }

            if let Some((entry_id, snap)) = l2_hit.filter(|(_, s)| s.tokens.len() > l1_len) {
                self.l2.touch(entry_id);
                let out =
                    self.restore_snap_into_outcome(model, slot, prompt_ids, &snap, dflash2_ctx, 2)?;
                self.l2_hits += 1;
                return Ok(out);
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
        allow_l3: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        let l3_capable = allow_l3 && self.nvme.is_some();
        if tokens.len() < MIN_EXACT_PREFIX_LEN
            || tokens.len() > model.max_ctx
            || (self.l2.max_bytes() == 0 && !l3_capable)
        {
            return Ok(None);
        }
        if let Some((existing_id, existing)) = self.l2.find_exact(tokens) {
            let needs_upgrade = (next_token.is_some() && existing.next_token.is_none())
                || (aux_tail.is_some() && existing.aux_tail.is_none());
            if !needs_upgrade {
                self.l2.touch(existing_id);
                return Ok(None);
            }
        }
        let tick = self.l2.next_tick();
        stage_snapshot_d2h_slot(
            model,
            slot,
            &mut self.stage,
            tokens,
            next_token,
            aux_tail,
            tick,
            allow_l3,
        )
        .map(Some)
    }

    /// Captures and stores a checkpoint of slot `0` at `tokens` into L2 and (when permitted) L3.
    pub(crate) fn save_checkpoint(
        &mut self,
        model: &mut LoadedModel,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_l3: bool,
    ) -> Result<(), EngineError> {
        self.save_checkpoint_slot(model, 0, tokens, next_token, aux_tail, allow_l3)
    }

    /// Captures and stores a checkpoint of `slot` at `tokens` into L2 and (when permitted) L3.
    pub(crate) fn save_checkpoint_slot(
        &mut self,
        model: &mut LoadedModel,
        slot: usize,
        tokens: &[i32],
        next_token: Option<i32>,
        aux_tail: Option<AuxTailSnapshot>,
        allow_l3: bool,
    ) -> Result<(), EngineError> {
        if let Some(staged) =
            self.stage_checkpoint_slot(model, slot, tokens, next_token, aux_tail, allow_l3)?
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
        allow_l3: bool,
    ) -> Result<Option<StagedSnapshot>, EngineError> {
        self.stage_checkpoint_slot(model, 0, tokens, next_token, aux_tail, allow_l3)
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
