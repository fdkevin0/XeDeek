//! Unified [`PrefixCacheHost`] adapter for [`CompiledEngine`] backed by [`crate::state::StateArena`]
//! snapshots, optional `Paged`/`Tiered` KV stores, `HostSparse` overflow, and `ColdExtentCapture`.

use std::time::{Duration, Instant};

use xedeek_gpu::L0Runtime;
use xedeek_runtime::api::GenMetrics;
use xedeek_runtime::telemetry::{global_host_prober, RequestResourceSnapshot};

use crate::kv::dc_box::{DEFAULT_L4_LOCAL_WINDOW_TOKENS, DEFAULT_L4_SINK_TOKENS};
use crate::kv::nvme::{ColdBoxDirectory, MountedCheckpointGuard};
use crate::kv::KV_PAGE_TOKENS;
use crate::prefix_cache::store::{
    ColdExtentCapture, ExternalKvTransfer, HostCacheMeta, PrefixCacheHost, SlotTransferMeta,
    StagedSnapshot, SKETCH_TOP_K,
};
use crate::prefix_cache::CacheLookupOutcome;
use crate::state::{SnapshotMask, SnapshotSegment, StateArena};
use crate::telemetry::step_metrics::{
    EngineStepTracker, PleCacheStats, StepDelta, StepEvent, StepResourceSnapshot,
    SLOT_PROC_CACHE_TTL,
};
use crate::EngineError;
use xedeek_runtime::api::PromptCachePlan;

use super::{CompiledEngine, CompiledKvStore};

impl CompiledEngine {
    fn hsk_mut(
        &mut self,
        slot: usize,
    ) -> Result<&mut crate::kv::tiered::host_sparse::QsaHostSparseKv, EngineError> {
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Err(EngineError::Runtime("missing TieredKvDevice".into()));
        };
        tkv.host_sparse_kv[slot]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))
    }
}

impl PrefixCacheHost for &mut CompiledEngine {
    fn cache_meta(&self) -> HostCacheMeta {
        self.prefix_cache_meta()
    }

    fn slot_meta(&self, slot: usize) -> SlotTransferMeta<'_> {
        let tok_hist = self.slot_tok_hist.get(slot).copied().unwrap_or([0, 0]);
        let (has_host_sparse_kv, migrated, use_paged_vram, page_table) = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => {
                let hsk = tkv.host_sparse_kv.get(slot).and_then(Option::as_ref);
                (
                    hsk.is_some(),
                    hsk.is_some_and(|h| h.migrated),
                    tkv.kv_pool.is_some(),
                    tkv.page_table_slot(slot),
                )
            }
            _ => (false, false, false, self.kv_store.page_table_slot(slot)),
        };
        super::args!(SlotTransferMeta; tok_hist: tok_hist, has_host_sparse_kv: has_host_sparse_kv,
            migrated: migrated, use_paged_vram: use_paged_vram, page_table: page_table)
    }

    fn arena_snapshot_segments(&self, slot: usize, n_tok: usize) -> Vec<SnapshotSegment> {
        self.state_arena
            .snapshot_segments(slot, n_tok, SnapshotMask::Full)
    }

    fn state_transfer_mut(
        &mut self,
    ) -> (
        &mut L0Runtime,
        Option<&mut StateArena>,
        ExternalKvTransfer<'_>,
    ) {
        let ext = match &mut self.kv_store {
            CompiledKvStore::Arena { .. } => ExternalKvTransfer::None,
            CompiledKvStore::Paged(kv) => ExternalKvTransfer::Paged(kv.as_mut()),
            CompiledKvStore::Tiered(tkv) => ExternalKvTransfer::Tiered(&mut tkv.kv_layers),
        };
        (&mut self.runtime, Some(&mut self.state_arena), ext)
    }

    fn on_l1_hit(&mut self, cached_tokens: usize) {
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.reset_prefill_window(cached_tokens as u32);
        }
    }

    fn can_rewind_l1_in_place(&self, resident_tokens: usize, keep_tokens: usize) -> bool {
        if keep_tokens == 0
            || keep_tokens >= resident_tokens
            || !self
                .state_arena
                .can_rewind_in_place(keep_tokens, resident_tokens)
        {
            return false;
        }
        if let CompiledKvStore::Tiered(tkv) = &self.kv_store {
            let unmigrated = tkv.host_sparse_kv[0].as_ref().is_none_or(|h| !h.migrated);
            return unmigrated && keep_tokens <= tkv.qsa_vram_cap_tokens;
        }
        true
    }

    fn rewind_l1_in_place(&mut self, keep_tokens: usize) -> Result<(), EngineError> {
        match &mut self.kv_store {
            CompiledKvStore::Tiered(tkv) => {
                let vram_toks = keep_tokens.min(tkv.qsa_vram_cap_tokens);
                if let Some(ref mut pool) = tkv.kv_pool {
                    pool.pool.truncate_to_tokens(0, vram_toks);
                    tkv.kv_alloc.truncate_to_tokens(vram_toks);
                    let list = self.runtime.compute()?;
                    tkv.sync_page_table_slot(0, list)?;
                } else {
                    tkv.kv_alloc.truncate_to_tokens(vram_toks);
                }
            }
            CompiledKvStore::Paged(kv) => kv.truncate_to_tokens(keep_tokens),
            CompiledKvStore::Arena { .. } => {}
        }
        if let Some(st) = self.cache.slots.first_mut() {
            st.cached_tokens.truncate(keep_tokens);
            st.kv_high_water = keep_tokens;
        }
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.reset_prefill_window(keep_tokens as u32);
        }
        Ok(())
    }

    fn reset_for_miss(&mut self, slot: usize, allow_l1: bool) -> Result<(), EngineError> {
        if allow_l1 && slot == 0 && self.max_slots <= 1 {
            self.reset_internal_states()
        } else {
            self.reset_internal_slot(slot)
        }
    }

    fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
        CompiledEngine::sync_gdn_rec_to_primary(self)
    }

    fn read_host_kv_overflow(
        &mut self,
        slot: usize,
        qi: usize,
        (host_start_page, host_pages): (usize, usize),
        (page_k_b, page_s_b): (usize, usize),
        (vram_k_b, k_len, vram_s_b, s_len): (usize, usize, usize, usize),
        on_slices: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
    ) -> Result<(), EngineError> {
        let hsk = self.hsk_mut(slot)?;
        if hsk.is_nvme_streaming() {
            let (kb, sb) = (host_pages * page_k_b, host_pages * page_s_b);
            let (mut dk, mut dv, mut dks, mut dvs) =
                (vec![0u8; kb], vec![0u8; kb], vec![0u8; sb], vec![0u8; sb]);
            hsk.read_logical_kv_pages(
                qi,
                host_start_page,
                host_pages,
                &mut [&mut dk, &mut dv, &mut dks, &mut dvs],
            )?;
            let (kt, st) = (
                k_len.saturating_sub(vram_k_b),
                s_len.saturating_sub(vram_s_b),
            );
            on_slices(&dk[..kt], &dv[..kt], &dks[..st], &dvs[..st]);
        } else {
            let (kr, sr) = (vram_k_b..k_len.max(vram_k_b), vram_s_b..s_len.max(vram_s_b));
            on_slices(
                &hsk.host_k_pages[qi].as_bytes()[kr.clone()],
                &hsk.host_v_pages[qi].as_bytes()[kr],
                &hsk.host_k_scales[qi].as_bytes()[sr.clone()],
                &hsk.host_v_scales[qi].as_bytes()[sr],
            );
        }
        Ok(())
    }

    fn extract_hot_sketch(&self, top_k: usize) -> Vec<u16> {
        self.moe
            .exec
            .as_ref()
            .map_or_else(Vec::new, |m| m.extract_hot_sketch(top_k))
    }

    fn prepare_restore_kv_backing(
        &mut self,
        slot: usize,
        snap_tokens: usize,
        restore_to_host: bool,
    ) -> Result<(bool, Vec<i32>), EngineError> {
        if slot == 0 {
            self.gdn_rec_swapped = false;
        }
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Ok((false, Vec::new()));
        };
        if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
            if restore_to_host {
                self.runtime.synchronize_active()?;
                hsk.ensure_host_backing_capacity(&self.runtime.context().clone(), snap_tokens)?;
            }
            hsk.reset(self.max_ctx, restore_to_host);
        }
        let Some(ref mut pool) = tkv.kv_pool else {
            return Ok((false, Vec::new()));
        };
        let vram_toks = snap_tokens.min(tkv.qsa_vram_cap_tokens);
        let alloc = !restore_to_host && vram_toks > 0;
        pool.pool.reset_slot(slot);
        if slot == 0 {
            tkv.kv_alloc.reset();
        }
        if alloc {
            pool.pool.ensure_tokens(slot, vram_toks)?;
            if slot == 0 {
                tkv.kv_alloc.ensure_tokens(vram_toks)?;
            }
            tkv.sync_page_table_slot(slot, self.runtime.compute()?)?;
        }
        Ok((true, tkv.page_table_slot(slot).to_vec()))
    }

    fn write_host_kv_overflow(
        &mut self,
        slot: usize,
        qi: usize,
        (start_page, num_pages): (usize, usize),
        (vram_k_b, vram_s_b): (usize, usize),
        [k_tail, v_tail, ks_tail, vs_tail]: [&[u8]; 4],
    ) -> Result<(), EngineError> {
        let hsk = self.hsk_mut(slot)?;
        if let Some(ref mut pool) = hsk.cold_pool {
            if !ks_tail.is_empty() {
                pool.spill_layer_contiguous_pages(
                    qi,
                    start_page,
                    num_pages,
                    [k_tail, v_tail, ks_tail, vs_tail],
                )?;
            }
        } else {
            for (dst, off, src) in [
                (&mut hsk.host_k_pages[qi], vram_k_b, k_tail),
                (&mut hsk.host_v_pages[qi], vram_k_b, v_tail),
                (&mut hsk.host_k_scales[qi], vram_s_b, ks_tail),
                (&mut hsk.host_v_scales[qi], vram_s_b, vs_tail),
            ] {
                if !src.is_empty() {
                    dst.as_bytes_mut()[off..off + src.len()].copy_from_slice(src);
                }
            }
        }
        Ok(())
    }

    fn finish_restore_metadata(
        &mut self,
        slot: usize,
        tok_hist: [i32; 2],
        (num_tokens, state_bytes_len): (usize, usize),
        hot_sketch: &[u16],
        use_paged_vram: bool,
    ) -> Result<(), EngineError> {
        if let Some(dst) = self.slot_tok_hist.get_mut(slot) {
            *dst = tok_hist;
        }
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if !use_paged_vram {
                tkv.kv_alloc.reset();
                tkv.kv_alloc
                    .ensure_tokens(num_tokens.min(tkv.qsa_vram_cap_tokens))?;
            }
        }
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.reset_prefill_window(num_tokens as u32);
            if moe.enable_eplb()
                && !hot_sketch.is_empty()
                && moe.seed_hot_sketch(hot_sketch, SKETCH_TOP_K) > 0
            {
                self.apply_prompt_hot_fill(true, num_tokens)?;
            }
        }
        self.step_tracker
            .record(StepEvent::KvRestore(state_bytes_len as u64));
        Ok(())
    }

    fn capture_cold_extents(
        &mut self,
        slot: usize,
        num_tokens: usize,
    ) -> Result<Option<ColdExtentCapture>, EngineError> {
        let Ok(hsk) = self.hsk_mut(slot) else {
            return Ok(None);
        };
        let (sink_p, tail_p) = (
            DEFAULT_L4_SINK_TOKENS.div_ceil(KV_PAGE_TOKENS),
            DEFAULT_L4_LOCAL_WINDOW_TOKENS.div_ceil(KV_PAGE_TOKENS),
        );
        Ok(hsk.capture_cold_extents(num_tokens, sink_p, tail_p)?.map(|(a, b, c, payload)| {
            super::args!(ColdExtentCapture; hot_sink_pages: a, hot_tail_start_page: b, hot_tail_pages: c, payload: payload)
        }))
    }

    fn mount_cold_extents(
        &mut self,
        slot: usize,
        _num_tokens: usize,
        box_dir: &ColdBoxDirectory,
        guard: MountedCheckpointGuard,
    ) -> Result<bool, EngineError> {
        let Ok(hsk) = self.hsk_mut(slot) else {
            return Ok(false);
        };
        hsk.mount_cold_session(box_dir.clone(), guard)?;
        hsk.migrated = true;
        Ok(true)
    }
}

impl CompiledEngine {
    fn slot0_is_multimodal(&self) -> bool {
        self.slot_multimodal.first().is_some_and(Option::is_some)
    }

    pub(crate) fn prefix_begin_spec_slot0(
        &mut self,
        prompt_ids: &[i32],
        plan: &PromptCachePlan,
        pure_greedy: bool,
    ) -> Result<(CacheLookupOutcome, bool, usize), EngineError> {
        if self.slot0_is_multimodal() {
            return Ok((CacheLookupOutcome::default(), false, 0));
        }
        self.with_prefix_cache(|e, pc| {
            let allow_nvme = pc.effective_allow_nvme(plan);
            let prior_lcp = pc.best_recent_lcp(prompt_ids, &[]);
            Ok((
                pc.lookup_and_restore(e, prompt_ids, &[], !pure_greedy)?,
                allow_nvme,
                prior_lcp,
            ))
        })
        .ok_or_else(|| EngineError::Runtime("prefix_cache missing for Qwen4 MTP".into()))?
    }

    pub(crate) fn prefill_checkpoints_slot0(
        &mut self,
        prompt_ids: &[i32],
        mut off: usize,
        prior_lcp: usize,
        plan: &PromptCachePlan,
        allow_nvme: bool,
    ) -> Result<usize, EngineError> {
        if self.slot0_is_multimodal() {
            return Ok(off);
        }
        for cp in self
            .prefill_plan
            .checkpoints(prompt_ids.len(), off, prior_lcp, plan, allow_nvme)
        {
            if self.is_dhc() {
                self.prefill_dhc_with_hc(
                    &prompt_ids[off..cp],
                    off,
                    false,
                    false,
                    |_, _, _| Ok(()),
                )?;
            } else {
                crate::models::causal::run_prefill_chunks(
                    "CompiledEngine",
                    &prompt_ids[off..cp],
                    off,
                    (self.max_ctx, self.prefill_chunk_m),
                    false,
                    false,
                    |c, p, cl, wl| {
                        self.forward_chunk_slot(
                            0,
                            c,
                            p,
                            (cl, wl, false),
                            crate::moe::MoePass::Prefill,
                        )
                    },
                )?;
            }
            self.with_prefix_cache(|e, pc| {
                if plan.sys_prefix_len > 0 && cp == plan.sys_prefix_len {
                    pc.pin_root_prefix(&prompt_ids[..cp], &[]);
                }
                pc.save_checkpoint(e, &prompt_ids[..cp], &[], None, allow_nvme)
            })
            .transpose()?;
            off = cp;
        }
        Ok(off)
    }

    pub(crate) fn save_prefix_slot0(&mut self, ids: &[i32], next: Option<i32>, allow_nvme: bool) {
        if !self.slot0_is_multimodal() {
            let _ =
                self.with_prefix_cache(|e, pc| pc.save_checkpoint(e, ids, &[], next, allow_nvme));
        }
    }

    pub(crate) fn stage_prefix_slot0(
        &mut self,
        ids: &[i32],
        next: i32,
        allow_nvme: bool,
    ) -> Option<StagedSnapshot> {
        (!self.slot0_is_multimodal())
            .then(|| {
                self.with_prefix_cache(|e, pc| {
                    pc.stage_prompt_checkpoint(e, ids, &[], Some(next), allow_nvme)
                        .ok()
                        .flatten()
                })
                .flatten()
            })
            .flatten()
    }

    pub(crate) fn finalize_staged_prefix(&mut self, staged: StagedSnapshot) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.finalize_staged_checkpoint(staged);
        }
    }

    pub(crate) fn finish_prefix_slot0(&mut self, ids: &[i32], gen: &[i32], next: Option<i32>) {
        if !self.slot0_is_multimodal() {
            if let Some(pc) = self.prefix_cache.as_mut() {
                pc.record_l1_resident(ids, &[], gen, next);
                pc.record_recent_prompt(ids, &[]);
            }
        }
    }

    pub(crate) fn step_counters(&self) -> ([u64; 10], xedeek_gpu::L0Counters, PleCacheStats) {
        (
            self.moe
                .exec
                .as_ref()
                .map_or([0; 10], crate::moe::MoeExecutor::residency_counters),
            self.runtime.counters(),
            self.ple
                .as_deref()
                .map_or(PleCacheStats::default(), |rp| rp.cache.stats()),
        )
    }

    pub(crate) fn finish_tracker_into_metrics(
        &self,
        tracker: &mut EngineStepTracker,
        metrics: &mut GenMetrics,
        prompt_new: usize,
    ) {
        if let Some(sb) = self.step_bytes.as_ref() {
            let (res, l0, ple) = self.step_counters();
            tracker.finish_into_metrics(metrics, sb, res, l0, ple, 0, prompt_new, 0.0);
        }
    }

    pub(crate) fn flush_batch_proc_across_active(&mut self) -> RequestResourceSnapshot {
        let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
        if let Some((_, prev)) = self.batch_proc_cursor.replace((Instant::now(), now)) {
            let n = self.slot_trackers.iter().filter(|t| t.is_some()).count();
            for (bi, tr) in self.slot_trackers.iter_mut().flatten().enumerate() {
                tr.record(StepEvent::ProcDelta(&prev, &now, bi, n));
            }
        }
        now
    }

    pub(crate) fn clear_proc_cursor_if_idle(&mut self) {
        if self.slot_trackers.iter().all(Option::is_none) {
            self.batch_proc_cursor = None;
        }
    }

    pub(crate) fn run_with_step_delta<R>(
        &mut self,
        slots: &[usize],
        is_prefill: bool,
        prefill_tokens: usize,
        op: impl FnOnce(&mut Self) -> R,
    ) -> R {
        if self.step_bytes.is_none() {
            return op(self);
        }
        let snap = |e: &Self| {
            let (r, l, p) = e.step_counters();
            StepResourceSnapshot::capture_with_proc(r, l, p, RequestResourceSnapshot::default())
        };
        let before = snap(self);
        let _ = self.step_tracker.take_step_counters();
        let res = op(self);
        let counters = self.step_tracker.take_step_counters();
        let (p0, p1) = match self.batch_proc_cursor {
            Some((ts, prev)) if ts.elapsed() >= SLOT_PROC_CACHE_TTL => {
                let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
                self.batch_proc_cursor = Some((Instant::now(), now));
                (prev, now)
            }
            Some((_, prev)) => (prev, prev),
            None => Default::default(),
        };
        let delta = StepDelta::between(&before, &snap(self), Some((&p0, &p1)), counters);
        if let Some(sb) = self.step_bytes.as_ref() {
            for (bi, &slot) in slots.iter().enumerate() {
                if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
                    tr.record_step_delta(
                        &delta,
                        sb,
                        0,
                        bi,
                        slots.len(),
                        is_prefill,
                        prefill_tokens,
                    );
                }
            }
        }
        res
    }
}
