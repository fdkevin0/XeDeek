//! Unified [`PrefixCacheHost`] adapter for [`CompiledEngine`] backed by [`crate::state::StateArena`]
//! snapshots, optional `Paged`/`Tiered` KV stores, `HostSparse` overflow, and `ColdExtentCapture`.

use std::path::Path;
use std::time::{Duration, Instant};

use xedeek_l0::{DeviceArena, L0Runtime};
use xedeek_runtime::api::{GenMetrics, PromptCachePlan};
use xedeek_runtime::telemetry::{global_host_prober, RequestResourceSnapshot};

use crate::causal_actor::causal_engine::run_greedy_decode_steps;
use crate::causal_target::{CachedParityOutput, CausalTarget, ParityOutput};
use crate::drafters::qwen4_mtp::spec_decode::SpeculativeDecoder;
use crate::kv::dc_box::{DEFAULT_L4_LOCAL_WINDOW_TOKENS, DEFAULT_L4_SINK_TOKENS};
use crate::kv::nvme::{ColdBoxDirectory, MountedCheckpointGuard};
use crate::kv::KV_PAGE_TOKENS;
use crate::prefix_cache::store::{
    compute_precision_digest, format_moe_pruning_fingerprint, prefill_arith_tag,
    tiered_external_kv_kind, ColdExtentCapture, ExternalKvKind, ExternalKvTransfer, HostCacheMeta,
    PrefixCacheHost, SlotTransferMeta, SKETCH_TOP_K,
};
use crate::state::{SnapshotMask, SnapshotSegment};
use crate::telemetry::step_metrics::{
    EngineStepTracker, PleCacheStats, StepDelta, StepEvent, StepResourceSnapshot,
    SLOT_PROC_CACHE_TTL,
};
use crate::EngineError;

use super::ops::dhc_exec::SingleTokenDecodeOpts;
use super::{CompiledEngine, CompiledKvStore};

/// Zero-cost adapter implementing [`PrefixCacheHost`] over a mutable [`CompiledEngine`] borrow.
pub(crate) struct CompiledPrefixHost<'a>(pub(crate) &'a mut CompiledEngine);

impl PrefixCacheHost for CompiledPrefixHost<'_> {
    fn cache_meta(&self) -> HostCacheMeta {
        let e = &*self.0;
        let (vram_kv_cap_tokens, external_kv) = match &e.kv_store {
            CompiledKvStore::Arena { .. } => (e.vram_kv_tokens, ExternalKvKind::None),
            CompiledKvStore::Paged(kv) => (
                e.max_ctx,
                ExternalKvKind::Paged {
                    bytes_per_page: kv.bytes_per_page(),
                },
            ),
            CompiledKvStore::Tiered(tkv) => (
                tkv.qsa_vram_cap_tokens,
                tiered_external_kv_kind(&e.cfg, tkv.kv_quant, tkv.kv_layers.len()),
            ),
        };
        let can_rewind_default = e.state_arena.can_rewind_in_place(1, 2) && e.ple.is_none();
        HostCacheMeta {
            max_ctx: e.max_ctx,
            vram_kv_cap_tokens,
            prefill_plan: e.prefill_plan,
            can_rewind_default,
            external_kv,
        }
    }

    fn model_fingerprint(&self, hf_dir: &Path) -> String {
        let e = &*self.0;
        let dir_fp = if e.hf_fingerprint.is_empty() {
            xedeek_hf::compute_hf_dir_fingerprint(hf_dir)
                .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
        } else {
            e.hf_fingerprint.clone()
        };
        let (ple_tag, ple_quants) = match e.ple.as_deref() {
            Some(state) => (
                state.backing.mode_name(),
                Some((state.key_proj.quant, state.val_proj.quant)),
            ),
            None => ("none", None),
        };
        let lm_q = if e.program.is_dhc() {
            e.dhc_final.lm_head.quant
        } else if let Some(lm) = e.lm_head.as_ref() {
            crate::linear_dispatch::WeightQuant::from_tensor_dtype(lm.dtype())
                .unwrap_or(crate::linear_dispatch::WeightQuant::F16)
        } else {
            e.attn_res
                .as_ref()
                .map_or(crate::linear_dispatch::WeightQuant::F16, |a| {
                    a.globals.lm_head.quant
                })
        };
        let prec_hash = compute_precision_digest(
            lm_q,
            (e.dhc_final.final_dhc.active, e.dhc_final.final_dhc.quant),
            ple_quants,
            e.dhc_hc.iter().map(|[a, m]| {
                ((a.dhc.active, a.dhc.quant), (m.dhc.active, m.dhc.quant))
            }),
        );
        let moe_pruning = format_moe_pruning_fingerprint(e.moe.top_p, e.moe.min_k);
        let (kv_quant, vcap, mflashkv_tag) = match &e.kv_store {
            CompiledKvStore::Arena { kv_quant, .. } => (*kv_quant, e.vram_kv_tokens, String::new()),
            CompiledKvStore::Paged(kv) => (kv.view().kv_quant(), e.max_ctx, String::new()),
            CompiledKvStore::Tiered(tkv) => (
                tkv.kv_quant,
                tkv.qsa_vram_cap_tokens,
                tkv.mflashkv_overlay
                    .as_deref()
                    .map_or_default(|o| format!("|mflashkv={}x{}", o.lookahead_layers, o.total_bytes())),
            ),
        };
        let (has_indirect, gu_dn) = e.moe.exec.as_ref().map_or((false, None), |m| {
            (m.has_indirect_experts(), Some(m.quants()))
        });
        let arith = prefill_arith_tag(e.prefill_plan, has_indirect);
        let desc_count = e.state_arena.layout().descriptors().len();
        format!(
            "xedeek-compiled-sa2|dir={dir_fp}|moe={gu_dn:?}|kv={kv_quant:?}|ple={ple_tag}|prec={prec_hash:016x}{moe_pruning}{mflashkv_tag}|ctx={}|vcap={vcap}|l={}|h={}|sd={desc_count}|arith={arith}",
            e.max_ctx, e.cfg.num_hidden_layers, e.cfg.hidden_size
        )
    }

    fn slot_meta(&self, slot: usize) -> SlotTransferMeta<'_> {
        let e = &*self.0;
        let tok_hist = e.slot_tok_hist.get(slot).copied().unwrap_or([0, 0]);
        match &e.kv_store {
            CompiledKvStore::Tiered(tkv) => {
                let hsk = tkv.host_sparse_kv.get(slot).and_then(Option::as_ref);
                SlotTransferMeta {
                    tok_hist,
                    has_host_sparse_kv: hsk.is_some(),
                    migrated: hsk.is_some_and(|h| h.migrated),
                    use_paged_vram: tkv.kv_pool.is_some(),
                    page_table: tkv.page_table_slot(slot),
                }
            }
            _ => SlotTransferMeta {
                tok_hist,
                has_host_sparse_kv: false,
                migrated: false,
                use_paged_vram: false,
                page_table: e.kv_store.page_table_slot(slot),
            },
        }
    }

    fn arena_snapshot_segments(&self, slot: usize, n_tok: usize) -> Vec<SnapshotSegment> {
        self.0
            .state_arena
            .snapshot_segments(slot, n_tok, SnapshotMask::Full)
    }

    fn state_transfer_mut(
        &mut self,
    ) -> (&mut L0Runtime, &mut DeviceArena, ExternalKvTransfer<'_>) {
        let e = &mut *self.0;
        let ext = match &mut e.kv_store {
            CompiledKvStore::Arena { .. } => ExternalKvTransfer::None,
            CompiledKvStore::Paged(kv) => ExternalKvTransfer::Paged(kv.as_mut()),
            CompiledKvStore::Tiered(tkv) => ExternalKvTransfer::Tiered(&mut tkv.kv_layers),
        };
        (&mut e.runtime, e.state_arena.arena_mut(), ext)
    }

    fn on_l1_hit(&mut self, cached_tokens: usize) {
        if let Some(moe) = self.0.moe.exec.as_mut() {
            moe.reset_prefill_window(cached_tokens as u32);
        }
    }

    fn can_rewind_l1_in_place(&self, resident_tokens: usize, keep_tokens: usize) -> bool {
        let e = &*self.0;
        if keep_tokens == 0 || keep_tokens >= resident_tokens {
            return false;
        }
        if !e.state_arena.can_rewind_in_place(keep_tokens, resident_tokens) {
            return false;
        }
        if let CompiledKvStore::Tiered(tkv) = &e.kv_store {
            let unmigrated = tkv.host_sparse_kv[0].as_ref().is_none_or(|h| !h.migrated);
            return unmigrated && keep_tokens <= tkv.qsa_vram_cap_tokens;
        }
        true
    }

    fn rewind_l1_in_place(&mut self, keep_tokens: usize) -> Result<(), EngineError> {
        let e = &mut *self.0;
        match &mut e.kv_store {
            CompiledKvStore::Tiered(tkv) => {
                let vram_toks = keep_tokens.min(tkv.qsa_vram_cap_tokens);
                if let Some(ref mut pool) = tkv.kv_pool {
                    pool.pool.truncate_to_tokens(0, vram_toks);
                    tkv.kv_alloc.truncate_to_tokens(vram_toks);
                    let list = e.runtime.compute()?;
                    tkv.sync_page_table_slot(0, list)?;
                } else {
                    tkv.kv_alloc.truncate_to_tokens(vram_toks);
                }
            }
            CompiledKvStore::Paged(kv) => {
                kv.truncate_to_tokens(keep_tokens);
            }
            CompiledKvStore::Arena { .. } => {}
        }
        if let Some(st) = e.cache.slots.first_mut() {
            st.cached_tokens.truncate(keep_tokens);
            st.kv_high_water = keep_tokens;
        }
        if let Some(moe) = e.moe.exec.as_mut() {
            moe.reset_prefill_window(keep_tokens as u32);
        }
        Ok(())
    }

    fn reset_for_miss(&mut self, slot: usize, allow_l1: bool) -> Result<(), EngineError> {
        if allow_l1 && slot == 0 && self.0.max_slots <= 1 {
            self.0.reset_internal_states()
        } else {
            self.0.reset_internal_slot(slot)
        }
    }

    fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
        self.0.sync_gdn_rec_to_primary()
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
        let CompiledKvStore::Tiered(tkv) = &mut self.0.kv_store else {
            return Err(EngineError::Runtime("missing TieredKvDevice".into()));
        };
        let hsk = tkv.host_sparse_kv[slot]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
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
        self.0
            .moe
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
        let e = &mut *self.0;
        if slot == 0 {
            e.gdn_rec_swapped = false;
        }
        let CompiledKvStore::Tiered(tkv) = &mut e.kv_store else {
            return Ok((false, Vec::new()));
        };
        if tkv.host_sparse_kv[slot].is_some() {
            if restore_to_host {
                e.runtime.synchronize_active()?;
                let ctx = e.runtime.context().clone();
                if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                    hsk.ensure_host_backing_capacity(&ctx, snap_tokens)?;
                }
            }
            if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                hsk.reset(e.max_ctx, restore_to_host);
            }
        }
        let Some(ref mut pool) = tkv.kv_pool else {
            return Ok((false, Vec::new()));
        };
        let vram_toks = snap_tokens.min(tkv.qsa_vram_cap_tokens);
        let alloc = !restore_to_host && vram_toks > 0;
        pool.pool.reset_slot(slot);
        if alloc {
            pool.pool.ensure_tokens(slot, vram_toks)?;
        }
        if slot == 0 {
            tkv.kv_alloc.reset();
            if alloc {
                tkv.kv_alloc.ensure_tokens(vram_toks)?;
            }
        }
        if alloc {
            let list = e.runtime.compute()?;
            tkv.sync_page_table_slot(slot, list)?;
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
        let CompiledKvStore::Tiered(tkv) = &mut self.0.kv_store else {
            return Err(EngineError::Runtime("missing TieredKvDevice".into()));
        };
        let hsk = tkv.host_sparse_kv[slot]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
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
        let e = &mut *self.0;
        if let Some(dst) = e.slot_tok_hist.get_mut(slot) {
            *dst = tok_hist;
        }
        if let CompiledKvStore::Tiered(tkv) = &mut e.kv_store {
            if !use_paged_vram {
                tkv.kv_alloc.reset();
                tkv.kv_alloc
                    .ensure_tokens(num_tokens.min(tkv.qsa_vram_cap_tokens))?;
            }
        }
        if let Some(moe) = e.moe.exec.as_mut() {
            moe.reset_prefill_window(num_tokens as u32);
            if moe.enable_eplb()
                && !hot_sketch.is_empty()
                && moe.seed_hot_sketch(hot_sketch, SKETCH_TOP_K) > 0
            {
                e.apply_prompt_hot_fill(true, num_tokens)?;
            }
        }
        e.step_tracker
            .record(StepEvent::KvRestore(state_bytes_len as u64));
        Ok(())
    }

    fn capture_cold_extents(
        &mut self,
        slot: usize,
        num_tokens: usize,
    ) -> Result<Option<ColdExtentCapture>, EngineError> {
        let CompiledKvStore::Tiered(tkv) = &mut self.0.kv_store else {
            return Ok(None);
        };
        let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() else {
            return Ok(None);
        };
        let sink_pages = DEFAULT_L4_SINK_TOKENS.div_ceil(KV_PAGE_TOKENS);
        let tail_pages = DEFAULT_L4_LOCAL_WINDOW_TOKENS.div_ceil(KV_PAGE_TOKENS);
        let Some((hot_sink_pages, hot_tail_start_page, hot_tail_pages, payload)) =
            hsk.capture_cold_extents(num_tokens, sink_pages, tail_pages)?
        else {
            return Ok(None);
        };
        Ok(Some(ColdExtentCapture {
            hot_sink_pages,
            hot_tail_start_page,
            hot_tail_pages,
            payload,
        }))
    }

    fn mount_cold_extents(
        &mut self,
        slot: usize,
        _num_tokens: usize,
        box_dir: &ColdBoxDirectory,
        guard: MountedCheckpointGuard,
    ) -> Result<bool, EngineError> {
        let CompiledKvStore::Tiered(tkv) = &mut self.0.kv_store else {
            return Ok(false);
        };
        let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() else {
            return Ok(false);
        };
        hsk.mount_cold_session(box_dir.clone(), guard)?;
        hsk.migrated = true;
        Ok(true)
    }
}

impl CompiledEngine {
    fn ple_stats(&self) -> PleCacheStats {
        self.ple
            .as_deref()
            .map_or(PleCacheStats::default(), |rp| rp.cache.stats())
    }

    fn qwen4_mtp_vram(&self) -> u64 {
        self.spec
            .qwen4_mtp
            .as_deref()
            .map_or(0, SpeculativeDecoder::vram_bytes)
    }

    fn moe_residency_counters(&self) -> [u64; 10] {
        self.moe
            .exec
            .as_ref()
            .map_or([0; 10], crate::moe::MoeExecutor::residency_counters)
    }

    pub(crate) fn begin_request_step_metrics(&mut self) {
        if self.step_bytes.is_none() {
            return;
        }
        let (res, l0, ple) = (
            self.moe_residency_counters(),
            self.runtime.counters(),
            self.ple_stats(),
        );
        self.step_tracker.start_live_window(res, l0, ple, None);
    }

    fn finish_tracker_into_metrics(
        &self,
        tracker: &mut EngineStepTracker,
        metrics: &mut GenMetrics,
        prompt_new: usize,
    ) {
        let Some(sb) = self.step_bytes.as_ref() else {
            return;
        };
        tracker.finish_into_metrics(
            metrics,
            sb,
            self.moe_residency_counters(),
            self.runtime.counters(),
            self.ple_stats(),
            self.qwen4_mtp_vram(),
            prompt_new,
            0.0,
        );
    }

    pub(crate) fn finish_request_step_metrics(&mut self, metrics: &mut GenMetrics, prompt_len: usize) {
        if self.step_bytes.is_some() {
            let prompt_new = prompt_len.saturating_sub(metrics.cached_tokens.max(0) as usize);
            let mut tracker = std::mem::take(&mut self.step_tracker);
            self.finish_tracker_into_metrics(&mut tracker, metrics, prompt_new);
            self.step_tracker = tracker;
        }
        self.maybe_checkpoint_hot_order();
    }

    fn capture_in_process_step_snapshot(&self) -> StepResourceSnapshot {
        StepResourceSnapshot::capture_with_proc(
            self.moe_residency_counters(),
            self.runtime.counters(),
            self.ple_stats(),
            RequestResourceSnapshot::default(),
        )
    }

    fn step_proc_pair(&mut self) -> (RequestResourceSnapshot, RequestResourceSnapshot) {
        let Some((last_ts, prev)) = self.batch_proc_cursor else {
            return (
                RequestResourceSnapshot::default(),
                RequestResourceSnapshot::default(),
            );
        };
        if last_ts.elapsed() >= SLOT_PROC_CACHE_TTL {
            let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
            self.batch_proc_cursor = Some((Instant::now(), now));
            (prev, now)
        } else {
            (prev, prev)
        }
    }

    fn flush_batch_proc_across_active(&mut self) -> RequestResourceSnapshot {
        let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
        if let Some((_, prev)) = self.batch_proc_cursor.replace((Instant::now(), now)) {
            let active: Vec<usize> = self
                .slot_trackers
                .iter()
                .enumerate()
                .filter_map(|(idx, tr)| tr.is_some().then_some(idx))
                .collect();
            let n = active.len();
            for (bi, s) in active.into_iter().enumerate() {
                if let Some(tr) = self.slot_trackers[s].as_mut() {
                    tr.record(StepEvent::ProcDelta(&prev, &now, bi, n));
                }
            }
        }
        now
    }

    fn clear_proc_cursor_if_idle(&mut self) {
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
        let before = self.capture_in_process_step_snapshot();
        let _ = self.step_tracker.take_step_counters();
        let res = op(self);
        let counters = self.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let delta = StepDelta::between(
            &before,
            &self.capture_in_process_step_snapshot(),
            Some((&p0, &p1)),
            counters,
        );
        let draft_vram = self.qwen4_mtp_vram();
        let Some(sb) = self.step_bytes.as_ref() else {
            return res;
        };
        let b = slots.len();
        for (bi, &slot) in slots.iter().enumerate() {
            if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
                tr.record_step_delta(&delta, sb, draft_vram, bi, b, is_prefill, prefill_tokens);
            }
        }
        res
    }

    pub(crate) fn begin_slot_step_metrics(&mut self, slot: usize) {
        if self.step_bytes.is_none() {
            return;
        }
        if self.batch_proc_cursor.is_none() {
            let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
            self.batch_proc_cursor = Some((Instant::now(), now));
        }
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = Some(EngineStepTracker::default());
        }
    }

    pub(crate) fn adopt_slot_step_metrics(&mut self, slot: usize, prompt_new_tokens: usize) {
        let Some(sb) = self.step_bytes.as_ref() else {
            return;
        };
        let (res, ple_now, draft_vram, l0) = (
            self.moe_residency_counters(),
            self.ple_stats(),
            self.qwen4_mtp_vram(),
            self.runtime.counters(),
        );
        let end_proc = self.step_tracker.flush_live_window(
            sb,
            res,
            l0,
            ple_now,
            draft_vram,
            prompt_new_tokens,
        );
        if self.batch_proc_cursor.is_none() {
            let seed = end_proc
                .unwrap_or_else(|| global_host_prober().snapshot_request_cached(Duration::ZERO));
            self.batch_proc_cursor = Some((Instant::now(), seed));
        }
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = Some(std::mem::take(&mut self.step_tracker));
        }
    }

    pub(crate) fn restore_slot0_step_metrics(&mut self) {
        if self.slot_trackers.first().is_some_and(Option::is_some) {
            let proc_now = self.flush_batch_proc_across_active();
            if let Some(mut tracker) = self.slot_trackers[0].take() {
                let (res, l0, ple) = (
                    self.moe_residency_counters(),
                    self.runtime.counters(),
                    self.ple_stats(),
                );
                tracker.start_live_window(res, l0, ple, Some(proc_now));
                self.step_tracker = tracker;
            }
            self.clear_proc_cursor_if_idle();
        }
    }

    pub(crate) fn mark_slot_first_token_metrics(
        &mut self,
        slot: usize,
        cached_tokens: usize,
        new_tokens: usize,
    ) {
        let Some(sb) = self.step_bytes.as_ref() else {
            return;
        };
        if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tr.record(StepEvent::PrefillUntracked(sb, cached_tokens, new_tokens));
            tr.record(StepEvent::FirstToken);
        }
    }

    pub(crate) fn mark_slot_step_emitted_metrics(&mut self, slot: usize) {
        if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tr.record(StepEvent::StepEmitted);
        }
    }

    pub(crate) fn finish_slot_step_metrics(
        &mut self,
        slot: usize,
        metrics: &mut GenMetrics,
        prompt_new_tokens: usize,
    ) {
        if self.step_bytes.is_none() {
            return;
        }
        let active_cnt = self.slot_trackers.iter().filter(|t| t.is_some()).count();
        let needs_flush = self
            .slot_trackers
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|tr| !tr.has_proc_sample() || active_cnt == 1);
        if needs_flush {
            let _ = self.flush_batch_proc_across_active();
        }
        if let Some(mut tracker) = self.slot_trackers.get_mut(slot).and_then(Option::take) {
            self.finish_tracker_into_metrics(&mut tracker, metrics, prompt_new_tokens);
        }
        self.clear_proc_cursor_if_idle();
    }

    pub(crate) fn discard_slot_step_metrics(&mut self, slot: usize) {
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = None;
        }
        self.clear_proc_cursor_if_idle();
    }

    /// Runs 2-tier (L1/L2 NVMe) prefix-cached prefill + greedy decode, returning full FP32 logits.
    pub fn forward_greedy_parity_cached(
        &mut self,
        prompt_ids: &[i32],
        cache_plan: &PromptCachePlan,
        gen_steps: usize,
    ) -> Result<CachedParityOutput, EngineError> {
        let Some(mut pc) = self.prefix_cache.take() else {
            self.reset_state()?;
            let t_pre = Instant::now();
            let (first_tok, logits_opt) = self.prefill(prompt_ids, 0, true, true)?;
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            let (generated_ids, decode_ms) =
                run_greedy_decode_steps(prompt_ids.len(), first_tok, gen_steps, |tok, pos| {
                    Ok(self.decode_one(tok, pos, false)?.0)
                })?;
            return Ok(CachedParityOutput {
                parity: ParityOutput {
                    prefill_last_logits: logits_opt.unwrap_or_default(),
                    generated_ids,
                    prefill_ms,
                    decode_ms,
                },
                cache_tier: 0,
                cached_tokens: 0,
                restore_ms: 0.0,
            });
        };
        let res = (|| -> Result<CachedParityOutput, EngineError> {
            let allow_nvme = pc.effective_allow_nvme(cache_plan);
            let prior_lcp = pc.best_recent_lcp(prompt_ids, &[]);
            let t_pre = Instant::now();
            let outcome = pc.lookup_and_restore(CompiledPrefixHost(self), prompt_ids, &[], true)?;
            let mut off = outcome.cached_tokens;
            for cp in self.prefill_plan.checkpoints(
                prompt_ids.len(),
                off,
                prior_lcp,
                cache_plan,
                allow_nvme,
            ) {
                self.prefill(&prompt_ids[off..cp], off, false, false)?;
                pc.save_checkpoint(
                    CompiledPrefixHost(self),
                    &prompt_ids[..cp],
                    &[],
                    None,
                    allow_nvme,
                )?;
                off = cp;
            }
            let (first_tok, logits_opt) = self.prefill(&prompt_ids[off..], off, true, true)?;
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            pc.save_checkpoint(
                CompiledPrefixHost(self),
                prompt_ids,
                &[],
                Some(first_tok),
                allow_nvme,
            )?;
            let is_dhc = self.program.is_dhc();
            let (generated_ids, decode_ms) =
                run_greedy_decode_steps(prompt_ids.len(), first_tok, gen_steps, |tok, pos| {
                    if is_dhc {
                        Ok(self
                            .forward_dhc_single_token_slot(
                                0,
                                tok,
                                pos,
                                SingleTokenDecodeOpts::decode_greedy(),
                            )?
                            .0)
                    } else {
                        Ok(self.decode_one(tok, pos, false)?.0)
                    }
                })?;
            pc.record_l1_resident(
                prompt_ids,
                &[],
                &generated_ids,
                generated_ids.last().copied(),
            );
            pc.record_recent_prompt(prompt_ids, &[]);
            Ok(CachedParityOutput {
                parity: ParityOutput {
                    prefill_last_logits: logits_opt.unwrap_or_default(),
                    generated_ids,
                    prefill_ms,
                    decode_ms,
                },
                cache_tier: outcome.cache_tier,
                cached_tokens: outcome.cached_tokens,
                restore_ms: outcome.restore_ms,
            })
        })();
        self.prefix_cache = Some(pc);
        res
    }
}
