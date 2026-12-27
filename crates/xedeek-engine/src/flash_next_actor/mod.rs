//! High-level [`FlashNextRunner`] GPU actor built directly on the unified
//! [`ServingActor`] / [`SlotPool`] serving loop with cross-request 2-tier (L1 VRAM + L2 NVMe) prefix
//! caching, per-slot `EngineStepTracker` accounting, and synchronous parity/op-profiling helpers.

mod spec_runner;

use std::path::Path;
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalSpanKey, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::telemetry::{global_host_prober, ModelRuntimeInfo, RequestResourceSnapshot};

use crate::causal_actor::causal_engine::{
    run_greedy_decode_steps, run_greedy_parity, run_standard_decode, B1SpecOutcome, InFlightGuard,
    ServingActor, ServingActorBackend, StandardDecodeOps,
};
use crate::causal_actor::slot_pool::{
    BatchSlotBackend, DecodeBatchItem, LoneSlot0SpecResume, PendingRequest,
};
pub use crate::causal_target::ParityOutput;
use crate::causal_target::{
    fill_custom_spec as fill_spec_metrics, requires_full_logits, send_stream_event, PrefixRestore,
    StructuredOutputCache,
};
use crate::drafters::qwen4_mtp::spec_decode::{SpecDecodeConfig, SpeculativeDecoder};
use crate::flash_next::decode::{
    forward_batch_decode_slots, forward_single_token, forward_single_token_slot, DecodeSlotInput,
    SingleTokenDecodeOpts,
};
use crate::flash_next::loader::load_flash_next_model;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{FlashNextLoadOptions, LoadedModel};
use crate::flash_next::op_profiler::profile_decode_ops as run_profile_decode_ops;
use crate::flash_next::prefill::{prefill_chunk_slot, prefill_tokens};
use crate::flash_next::prefix_cache_host::FlashPrefixHost as Host;
use crate::flash_next::runtime_ops::{reset_slot_state, reset_states};
use crate::moe::PREFILL_CHUNK_M;
use crate::multimodal::required_cached_prefix_len;
use crate::prefix_cache::{PrefixCacheManager, PrefixCacheProbe, PrefixCacheStats};
use crate::spec_driver::SpecContinuation;
use crate::telemetry::op_profiler::OpProfileReport;
use crate::telemetry::step_metrics::{
    EngineStepTracker, PleCacheStats, StepDelta, StepEvent, StepResourceSnapshot,
    SLOT_PROC_CACHE_TTL,
};
use crate::EngineError;
use spec_runner::{
    run_speculative_with_cache, run_speculative_with_cache_interruptible, SpecCacheRunReq,
    SpecRunOutcome, SpecRunOutput,
};

/// Prefix-cached greedy parity output returned by [`FlashNextRunner::forward_greedy_parity_cached`].
#[derive(Debug, Clone)]
pub struct CachedParityOutput {
    /// Logits, generated token IDs, and prefill/decode timings.
    pub parity: ParityOutput,
    /// Prefix cache hit tier (`0`=miss, `1`=L1 VRAM, `2`=L2 NVMe).
    pub cache_tier: i32,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: usize,
    /// Snapshot restoration latency in milliseconds.
    pub restore_ms: f64,
}

enum FlashCustomCmd {
    Reset {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    FlushNvmeCache {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    PrefixCacheStats {
        reply: std_mpsc::SyncSender<Result<PrefixCacheStats, EngineError>>,
    },
    ForwardGreedyParityCached {
        prompt_ids: Vec<i32>,
        cache_plan: PromptCachePlan,
        gen_steps: usize,
        reply: std_mpsc::SyncSender<Result<CachedParityOutput, EngineError>>,
        _guard: InFlightGuard,
    },
    ProfileDecodeOps {
        prompt_ids: Vec<i32>,
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
        reply: std_mpsc::SyncSender<Result<OpProfileReport, EngineError>>,
        _guard: InFlightGuard,
    },
}

struct RunnerState {
    model: LoadedModel,
    spec: Option<SpeculativeDecoder>,
    cache: PrefixCacheManager,
    slot_trackers: [Option<EngineStepTracker>; MAX_FLASH_NEXT_BATCH_SIZE],
    batch_proc_cursor: Option<(Instant, RequestResourceSnapshot)>,
    structured_cache: StructuredOutputCache,
}

/// Pure Safe Rust Qwen3.8-Flash-Next runner backed by Level Zero + Zen 4 AVX-512.
///
/// Owns all Level Zero state on a single dedicated immortal OS thread (`xedeek-gpu`)
/// so `libze_intel_gpu` TLS and `ImmediateList` handles never cross thread lifetimes.
pub struct FlashNextRunner {
    actor: ServingActor<FlashCustomCmd>,
    probe: Arc<PrefixCacheProbe>,
}

impl RunnerState {
    fn ple_stats(&self) -> PleCacheStats {
        self.model
            .ple
            .as_deref()
            .map_or(PleCacheStats::default(), |rp| rp.cache.stats())
    }

    fn draft_vram(&self) -> u64 {
        self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes)
    }

    fn begin_request_metrics(&mut self) {
        let (res, l0, ple) = (
            self.model.moe.residency_counters(),
            self.model.runtime.counters(),
            self.ple_stats(),
        );
        self.model
            .step_tracker
            .start_live_window(res, l0, ple, None);
    }

    fn finish_tracker_into_metrics(
        &self,
        tracker: &mut EngineStepTracker,
        metrics: &mut GenMetrics,
        prompt_new: usize,
    ) {
        tracker.finish_into_metrics(
            metrics,
            &self.model.step_bytes,
            self.model.moe.residency_counters(),
            self.model.runtime.counters(),
            self.ple_stats(),
            self.draft_vram(),
            prompt_new,
            0.0,
        );
    }

    fn finish_request_metrics(&mut self, metrics: &mut GenMetrics, prompt_len: usize) {
        let prompt_new = prompt_len.saturating_sub(metrics.cached_tokens.max(0) as usize);
        let mut tracker = std::mem::take(&mut self.model.step_tracker);
        self.finish_tracker_into_metrics(&mut tracker, metrics, prompt_new);
        self.model.step_tracker = tracker;
        self.model.maybe_checkpoint_hot_order();
    }

    fn capture_in_process_step_snapshot(&self) -> StepResourceSnapshot {
        StepResourceSnapshot::capture_with_proc(
            self.model.moe.residency_counters(),
            self.model.runtime.counters(),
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

    fn run_with_step_delta<R>(
        &mut self,
        slots: &[usize],
        is_prefill: bool,
        prefill_tokens: usize,
        op: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let before = self.capture_in_process_step_snapshot();
        let _ = self.model.step_tracker.take_step_counters();
        let res = op(self);
        let counters = self.model.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let delta = StepDelta::between(
            &before,
            &self.capture_in_process_step_snapshot(),
            Some((&p0, &p1)),
            counters,
        );
        let draft_vram = self.draft_vram();
        let b = slots.len();
        for (bi, &slot) in slots.iter().enumerate() {
            if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
                tr.record_step_delta(
                    &delta,
                    &self.model.step_bytes,
                    draft_vram,
                    bi,
                    b,
                    is_prefill,
                    prefill_tokens,
                );
            }
        }
        res
    }
}

impl BatchSlotBackend for RunnerState {
    fn max_ctx(&self) -> usize {
        self.model.max_ctx
    }
    fn max_prefill_chunk_m(&self) -> usize {
        self.model.prefill_plan.chunk_size()
    }
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.model.can_fit_kv_slot(slot, total_tokens)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot == 0 {
            self.cache.invalidate_l1();
        }
        reset_slot_state(&mut self.model, slot)
    }
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.run_with_step_delta(&[slot], true, 0, |st| {
            st.cache.lookup_and_restore_slot(
                Host(&mut st.model),
                slot,
                prompt_ids,
                multimodal_spans,
                need_logits,
                allow_l1,
            )
        })
    }
    fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        self.model
            .set_multimodal_inputs_slot(slot, prompt_len, max_gen, inputs)
    }
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        let allow_nvme = self.cache.effective_allow_nvme(cache_plan);
        self.cache.save_checkpoint_slot(
            Host(&mut self.model),
            slot,
            prompt_ids,
            multimodal_spans,
            next_tok,
            allow_nvme,
        )
    }
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_with_step_delta(&[slot], true, toks.len(), |st| {
            prefill_chunk_slot(
                &mut st.model,
                slot,
                toks,
                pos_start,
                compute_logits,
                want_logits,
            )
        })
    }
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let mut slot_ids = [0usize; MAX_FLASH_NEXT_BATCH_SIZE];
        let mut flash_inputs = [DecodeSlotInput {
            slot_id: 0,
            tok_id: 0,
            pos: 0,
        }; MAX_FLASH_NEXT_BATCH_SIZE];
        let b = inputs.len().min(MAX_FLASH_NEXT_BATCH_SIZE);
        for (i, inp) in inputs.iter().take(b).enumerate() {
            slot_ids[i] = inp.slot_id;
            flash_inputs[i] = DecodeSlotInput {
                slot_id: inp.slot_id,
                tok_id: inp.tok_id,
                pos: inp.pos,
            };
        }
        self.run_with_step_delta(&slot_ids[..b], false, 0, |st| {
            forward_batch_decode_slots(
                &mut st.model,
                &flash_inputs[..b],
                out_topk_vals,
                out_topk_ids,
            )
        })
    }
    fn decode_single_slot_greedy(&mut self, inp: DecodeBatchItem) -> Result<i32, EngineError> {
        self.run_with_step_delta(&[inp.slot_id], false, 0, |st| {
            forward_single_token_slot(
                &mut st.model,
                inp.slot_id,
                inp.tok_id,
                inp.pos,
                SingleTokenDecodeOpts::decode_greedy(),
            )
        })
        .map(|(tok, _)| tok)
    }
    fn record_recent_prompt(&mut self, prompt_ids: &[i32], multimodal_spans: &[MultimodalSpanKey]) {
        self.cache
            .record_recent_prompt(prompt_ids, multimodal_spans);
    }
    fn invalidate_l1(&mut self) {
        self.cache.invalidate_l1();
    }
    fn begin_slot_metrics(&mut self, slot: usize) {
        if self.batch_proc_cursor.is_none() {
            let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
            self.batch_proc_cursor = Some((Instant::now(), now));
        }
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = Some(EngineStepTracker::default());
        }
    }
    fn adopt_slot_metrics(&mut self, slot: usize, prompt_new_tokens: usize) {
        let (res, ple_now, draft_vram, l0) = (
            self.model.moe.residency_counters(),
            self.ple_stats(),
            self.draft_vram(),
            self.model.runtime.counters(),
        );
        let end_proc = self.model.step_tracker.flush_live_window(
            &self.model.step_bytes,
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
            *entry = Some(std::mem::take(&mut self.model.step_tracker));
        }
    }
    fn restore_slot0_metrics(&mut self) {
        if self.slot_trackers[0].is_some() {
            let proc_now = self.flush_batch_proc_across_active();
            if let Some(mut tracker) = self.slot_trackers[0].take() {
                let (res, l0, ple) = (
                    self.model.moe.residency_counters(),
                    self.model.runtime.counters(),
                    self.ple_stats(),
                );
                tracker.start_live_window(res, l0, ple, Some(proc_now));
                self.model.step_tracker = tracker;
            }
            self.clear_proc_cursor_if_idle();
        }
    }
    fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
        if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tr.record(StepEvent::PrefillUntracked(
                &self.model.step_bytes,
                cached_tokens,
                new_tokens,
            ));
            tr.record(StepEvent::FirstToken);
        }
    }
    fn mark_slot_step_emitted(&mut self, slot: usize) {
        if let Some(tr) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tr.record(StepEvent::StepEmitted);
        }
    }
    fn finish_slot_metrics(
        &mut self,
        slot: usize,
        metrics: &mut GenMetrics,
        prompt_new_tokens: usize,
    ) {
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
    fn discard_slot_metrics(&mut self, slot: usize) {
        if let Some(entry) = self.slot_trackers.get_mut(slot) {
            *entry = None;
        }
        self.clear_proc_cursor_if_idle();
    }
}

impl ServingActorBackend for RunnerState {
    type Ctrl = FlashCustomCmd;

    fn max_batch_size(&self) -> usize {
        self.model.max_batch_size
    }
    fn idle_prefill_chunk_m(&self) -> usize {
        PREFILL_CHUNK_M
    }
    fn supports_b1_spec(&self) -> bool {
        self.spec.is_some()
    }
    fn supports_slot0_spec_resume(&self) -> bool {
        self.spec.is_some()
    }
    fn handle_enter_idle(&mut self) -> Result<(), EngineError> {
        self.model.save_hot_order();
        self.model.runtime.enter_idle().map_err(EngineError::from)
    }
    fn handle_clear_prefix_cache(&mut self) {
        self.cache.clear_cache_state();
    }
    fn handle_set_vocab_pieces(&mut self, vocab: Arc<Vec<Vec<u8>>>) {
        self.structured_cache.set_vocab_pieces(vocab);
    }
    fn handle_parity(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        self.cache.invalidate_l1();
        reset_states(&mut self.model)?;
        let out = run_greedy_parity(
            &mut self.model,
            prompt_ids.len(),
            gen_steps,
            |m| prefill_tokens(m, prompt_ids, 0, true, true),
            |m, tok, pos| {
                Ok(forward_single_token(m, tok, pos, SingleTokenDecodeOpts::decode_greedy())?.0)
            },
        )?;
        let _ = self.model.runtime.enter_idle();
        Ok(out)
    }
    fn handle_custom(&mut self, ctrl: FlashCustomCmd) {
        match ctrl {
            FlashCustomCmd::Reset { reply } => {
                self.cache.invalidate_l1();
                let _ = reply.send(reset_states(&mut self.model));
            }
            FlashCustomCmd::FlushNvmeCache { reply } => {
                self.cache.flush_nvme();
                let _ = reply.send(Ok(()));
            }
            FlashCustomCmd::PrefixCacheStats { reply } => {
                let _ = reply.send(Ok(self.cache.stats()));
            }
            FlashCustomCmd::ForwardGreedyParityCached {
                prompt_ids,
                cache_plan,
                gen_steps,
                reply,
                _guard: guard,
            } => {
                let res =
                    execute_forward_greedy_parity_cached(self, &prompt_ids, &cache_plan, gen_steps);
                drop(guard);
                let _ = reply.send(res);
            }
            FlashCustomCmd::ProfileDecodeOps {
                prompt_ids,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
                reply,
                _guard: guard,
            } => {
                self.cache.invalidate_l1();
                let res = run_profile_decode_ops(
                    &mut self.model,
                    &prompt_ids,
                    warmup_steps,
                    measure_steps,
                    measured_d2d_bw_gb_s,
                );
                drop(guard);
                let _ = reply.send(res);
            }
        }
    }
    fn execute_single_generate(
        &mut self,
        req: &GenerateRequest,
        tx: &mpsc::Sender<TokenBatch>,
        cancel: &CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let max_gen = req
            .max_tokens
            .min(self.model.max_ctx.saturating_sub(req.prompt_ids.len()));
        let mut metrics = GenMetrics::default();
        self.begin_request_metrics();

        let is_multimodal = !req.multimodal_inputs.is_empty();
        let full_logits = requires_full_logits(&req.sampling);
        let run_res = {
            let Self {
                ref mut model,
                ref mut spec,
                ref mut cache,
                ref mut structured_cache,
                ..
            } = *self;
            if let Some(spec_state) = spec.as_mut().filter(|_| !full_logits && !is_multimodal) {
                if max_gen == 0 || cancel.is_cancelled() {
                    metrics.cancelled = cancel.is_cancelled();
                    Ok(())
                } else {
                    let spec_req = SpecCacheRunReq {
                        prompt_ids: &req.prompt_ids,
                        cache_plan: &req.cache_plan,
                        max_new_tokens: max_gen,
                        stops: req.stop_tokens(),
                        sampling: &req.sampling,
                    };
                    run_speculative_with_cache(model, spec_state, cache, &spec_req, |batch| {
                        send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel)
                    })
                    .map(|out| fill_spec_metrics(&mut metrics, out))
                    .map_err(EngineError::into_server_error)
                }
            } else {
                let mut multimodal_inputs = req.multimodal_inputs.clone();
                multimodal_inputs.sort_by_key(|m| m.token_offset);
                let multimodal_spans: Vec<MultimodalSpanKey> = multimodal_inputs
                    .iter()
                    .map(MultimodalEmbedding::span_key)
                    .collect();
                let allow_nvme = cache.effective_allow_nvme(&req.cache_plan);
                let prior_lcp = cache.best_recent_lcp(&req.prompt_ids, &multimodal_spans);
                let mut ops = FlashStandardOps {
                    model,
                    cache,
                    multimodal_inputs,
                    multimodal_spans,
                    sys_prefix_len: req.cache_plan.sys_prefix_len,
                    max_gen,
                    allow_nvme,
                    prior_lcp,
                };
                run_standard_decode(
                    &mut ops,
                    structured_cache,
                    req,
                    max_gen,
                    tx,
                    cancel,
                    &mut metrics,
                )
                .map_err(EngineError::into_server_error)
            }
        };
        if is_multimodal {
            self.model.slots[0].active_multimodal = None;
        }
        run_res?;
        self.finish_request_metrics(&mut metrics, req.prompt_ids.len());
        Ok(metrics)
    }
    fn run_b1_spec_interruptible(
        &mut self,
        item: &PendingRequest<InFlightGuard>,
        max_gen: usize,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<B1SpecOutcome, EngineError> {
        if !item.req.multimodal_inputs.is_empty() {
            return Ok(B1SpecOutcome::FallbackToPool);
        }
        self.begin_request_metrics();
        let Self {
            ref mut model,
            ref mut spec,
            ref mut cache,
            ..
        } = *self;
        let Some(spec_state) = spec.as_mut() else {
            return Ok(B1SpecOutcome::FallbackToPool);
        };
        let spec_req = SpecCacheRunReq {
            prompt_ids: &item.req.prompt_ids,
            cache_plan: &item.req.cache_plan,
            max_new_tokens: max_gen,
            stops: item.req.stop_tokens(),
            sampling: &item.req.sampling,
        };
        let out = run_speculative_with_cache_interruptible(
            model,
            spec_state,
            cache,
            &spec_req,
            |batch| {
                send_stream_event(
                    &item.tx,
                    TokenBatch::from_tokens(batch.to_vec()),
                    &item.cancel,
                )
            },
            should_yield,
        )?;
        match out {
            SpecRunOutcome::Finished(spec_out) => {
                let mut metrics = GenMetrics::default();
                fill_spec_metrics(&mut metrics, spec_out);
                self.finish_request_metrics(&mut metrics, item.req.prompt_ids.len());
                Ok(B1SpecOutcome::Finished(Box::new(metrics)))
            }
            SpecRunOutcome::Yielded(cont) => Ok(B1SpecOutcome::Yielded(cont)),
        }
    }
    fn resume_lone_slot0_spec(
        &mut self,
        mut r: LoneSlot0SpecResume<InFlightGuard>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<(PendingRequest<InFlightGuard>, usize, SpecContinuation)>, EngineError> {
        let res = {
            let Self {
                ref mut model,
                ref mut spec,
                ..
            } = *self;
            let Some(spec_state) = spec.as_mut() else {
                drop(r.guard);
                let _ = r.reply.send(Err(InferenceError::Execution(
                    "speculative decoder missing on slot0 resume".into(),
                )));
                return Ok(None);
            };
            spec_state.reset_draft_context(r.cur_pos);
            spec_state.reset_round_state();
            let mut on_batch = |batch: &[i32]| {
                send_stream_event(&r.tx, TokenBatch::from_tokens(batch.to_vec()), &r.cancel)
            };
            let mut yield_cb = || should_yield();
            spec_state.run_decode_loop_interruptible(
                model,
                r.cur_tok,
                r.cur_pos,
                r.max_gen,
                r.req.stop_tokens(),
                &r.req.sampling,
                r.sampler.as_mut(),
                &mut r.generated,
                &mut r.recent,
                true,
                &mut on_batch,
                &mut r.stats,
                &mut yield_cb,
            )
        };
        match res {
            Ok(Some((y_tok, y_pos))) => Ok(Some((
                PendingRequest {
                    req: r.req,
                    tx: r.tx,
                    cancel: r.cancel,
                    reply: r.reply,
                    guard: r.guard,
                },
                r.max_gen,
                SpecContinuation {
                    cur_tok: y_tok,
                    cur_pos: y_pos,
                    generated: r.generated,
                    recent: r.recent,
                    sampler: r.sampler,
                    t_dec: Instant::now(),
                    stats: r.stats,
                    cache_tier: r.cache_tier,
                    cached_tokens: r.cached_tokens,
                    restore_ms: r.restore_ms,
                },
            ))),
            Ok(None) => {
                self.cache.record_recent_prompt(&r.req.prompt_ids, &[]);
                let mut metrics = GenMetrics::default();
                fill_spec_metrics(
                    &mut metrics,
                    SpecRunOutput {
                        generated: r.generated,
                        stats: r.stats,
                        cache_tier: r.cache_tier,
                        cached_tokens: r.cached_tokens,
                        restore_ms: r.restore_ms,
                    },
                );
                self.finish_request_metrics(&mut metrics, r.req.prompt_ids.len());
                let _ = self.reset_slot(0);
                drop(r.guard);
                let _ = r.reply.send(Ok(metrics));
                Ok(None)
            }
            Err(err) => {
                let _ = self.reset_slot(0);
                drop(r.guard);
                let _ = r.reply.send(Err(err.into_server_error()));
                Ok(None)
            }
        }
    }
    fn on_batch_step_done(&mut self) {
        self.model.maybe_checkpoint_hot_order();
    }
}

struct FlashStandardOps<'a> {
    model: &'a mut LoadedModel,
    cache: &'a mut PrefixCacheManager,
    multimodal_inputs: Vec<MultimodalEmbedding>,
    multimodal_spans: Vec<MultimodalSpanKey>,
    sys_prefix_len: usize,
    max_gen: usize,
    allow_nvme: bool,
    prior_lcp: usize,
}

impl StandardDecodeOps for FlashStandardOps<'_> {
    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let restore = self.cache.lookup_and_restore(
            Host(self.model),
            prompt_ids,
            &self.multimodal_spans,
            need_logits,
        )?;
        let required = required_cached_prefix_len(&self.multimodal_inputs);
        if required > restore.cached_tokens {
            return Err(EngineError::MultimodalPrefixEvicted {
                required,
                actual: restore.cached_tokens,
            });
        }
        if !self.multimodal_inputs.is_empty() {
            let inputs = std::mem::take(&mut self.multimodal_inputs);
            self.model
                .set_multimodal_inputs(prompt_ids.len(), self.max_gen, inputs)?;
        }
        Ok(restore)
    }
    fn checkpoints(
        &self,
        prompt_ids: &[i32],
        cached_tokens: usize,
        plan: &PromptCachePlan,
    ) -> Vec<usize> {
        self.model.prefill_plan.checkpoints(
            prompt_ids.len(),
            cached_tokens,
            self.prior_lcp,
            plan,
            self.allow_nvme,
        )
    }
    fn prefill(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        prefill_tokens(self.model, tokens, pos_start, compute_last, want_logits)
    }
    fn save_checkpoint(&mut self, prefix: &[i32], next_tok: Option<i32>) {
        if self.sys_prefix_len > 0 && prefix.len() == self.sys_prefix_len {
            self.cache.pin_root_prefix(prefix, &self.multimodal_spans);
        }
        let _ = self.cache.save_checkpoint(
            Host(self.model),
            prefix,
            &self.multimodal_spans,
            next_tok,
            self.allow_nvme,
        );
    }
    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        forward_single_token(
            self.model,
            token_id,
            pos,
            SingleTokenDecodeOpts::decode(want_logits),
        )
    }
    fn on_prefill_done(&mut self, cached_tokens: usize, new_tokens: usize) {
        self.model.step_tracker.record(StepEvent::PrefillUntracked(
            &self.model.step_bytes,
            cached_tokens,
            new_tokens,
        ));
    }
    fn on_first_token(&mut self) {
        self.model.step_tracker.record(StepEvent::FirstToken);
    }
    fn on_step_emitted(&mut self) {
        self.model.step_tracker.record(StepEvent::StepEmitted);
    }
    fn on_finish(&mut self, prompt_ids: &[i32], generated: &[i32], next_argmax: Option<i32>) {
        self.cache
            .record_l1_resident(prompt_ids, &self.multimodal_spans, generated, next_argmax);
        self.cache
            .record_recent_prompt(prompt_ids, &self.multimodal_spans);
    }
}

fn execute_forward_greedy_parity_cached(
    st: &mut RunnerState,
    prompt_ids: &[i32],
    cache_plan: &PromptCachePlan,
    gen_steps: usize,
) -> Result<CachedParityOutput, EngineError> {
    let RunnerState {
        ref mut model,
        ref mut cache,
        ..
    } = *st;
    let (allow_nvme, prior_lcp) = (
        cache.effective_allow_nvme(cache_plan),
        cache.best_recent_lcp(prompt_ids, &[]),
    );
    let t_pre = Instant::now();
    let outcome = cache.lookup_and_restore(Host(model), prompt_ids, &[], true)?;
    let mut off = outcome.cached_tokens;
    for cp in
        model
            .prefill_plan
            .checkpoints(prompt_ids.len(), off, prior_lcp, cache_plan, allow_nvme)
    {
        prefill_tokens(model, &prompt_ids[off..cp], off, false, false)?;
        cache.save_checkpoint(Host(model), &prompt_ids[..cp], &[], None, allow_nvme)?;
        off = cp;
    }
    let (first_tok, logits_opt) = prefill_tokens(model, &prompt_ids[off..], off, true, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    cache.save_checkpoint(Host(model), prompt_ids, &[], Some(first_tok), allow_nvme)?;

    let (generated_ids, decode_ms) =
        run_greedy_decode_steps(prompt_ids.len(), first_tok, gen_steps, |tok, pos| {
            Ok(forward_single_token(model, tok, pos, SingleTokenDecodeOpts::decode_greedy())?.0)
        })?;
    cache.record_l1_resident(
        prompt_ids,
        &[],
        &generated_ids,
        generated_ids.last().copied(),
    );
    cache.record_recent_prompt(prompt_ids, &[]);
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
}

impl FlashNextRunner {
    /// Loads a HuggingFace Safetensors directory onto Arc A770 + CPU.
    pub fn load(
        hf_dir: impl AsRef<Path>,
        opts: &FlashNextLoadOptions,
    ) -> Result<Self, EngineError> {
        Self::load_with_spec(hf_dir, opts, None, SpecDecodeConfig::default())
    }

    /// Loads a Target HuggingFace directory and optional embedded MTP drafter directory onto
    /// Arc A770 + CPU inside the dedicated immortal `xedeek-gpu` thread.
    pub fn load_with_spec(
        hf_dir: impl AsRef<Path>,
        opts: &FlashNextLoadOptions,
        draft_dir: Option<&Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if draft_dir.is_some() {
            xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        }
        let hf_buf = hf_dir.as_ref().to_path_buf();
        let opts_owned = opts.clone();
        let draft_buf = draft_dir.map(Path::to_path_buf);
        let (probe_tx, probe_rx) = std_mpsc::sync_channel::<Arc<PrefixCacheProbe>>(1);
        let actor = ServingActor::spawn_with_init(move || {
            let mut m = load_flash_next_model(&hf_buf, &opts_owned)?;
            m.moe.pin_caller_thread();
            let spec = draft_buf
                .as_deref()
                .map(|dp| SpeculativeDecoder::new(&mut m, dp, spec_cfg))
                .transpose()?;
            let cache = PrefixCacheManager::new(
                &hf_buf,
                Host(&mut m),
                opts_owned.kv_cache_dir.as_deref(),
                opts_owned.kv_cache_disk_gb,
                opts_owned.kv_cache_ttl_hours,
            )?;
            let _ = probe_tx.send(cache.probe());
            let (_, _, moe_quant) = m.moe.runtime_meta();
            let draft_vram = spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
            let info = ModelRuntimeInfo {
                model_name: m.model_name.clone(),
                max_ctx: m.max_ctx as i32,
                hot_cap: m.hot_cap as i32,
                num_experts: m.config.moe.num_experts as i32,
                moe_quant,
                vram_used_bytes: m.weight_vram_bytes
                    + m.state_kv_vram_bytes
                    + m.workspace_vram_bytes
                    + draft_vram,
                vram_cap_bytes: m.vram_cap_bytes,
                dflash2_enabled: spec.is_some(),
            };
            let load_ms = m.load_ms;
            Ok((
                RunnerState {
                    model: m,
                    spec,
                    cache,
                    slot_trackers: std::array::from_fn(|_| None),
                    batch_proc_cursor: None,
                    structured_cache: StructuredOutputCache::new(),
                },
                info,
                load_ms,
            ))
        })?;
        let probe = probe_rx
            .recv()
            .map_err(|_| EngineError::Runtime("prefix cache probe channel closed".into()))?;
        Ok(Self { actor, probe })
    }

    /// Returns cold-load elapsed duration in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.actor.load_ms()
    }

    /// Synchronizes and tears down active Level Zero immediate command lists
    /// so the GPU can enter RC6/gt-c0 idle power residency.
    pub fn enter_idle(&self) -> Result<(), EngineError> {
        self.actor.enter_idle()
    }

    /// Resets GPU/host sequence state and invalidates L1 tracking.
    pub fn reset(&self) -> Result<(), EngineError> {
        self.actor
            .custom_rpc(|reply| FlashCustomCmd::Reset { reply })
    }

    /// Invalidates L1 resident tracking and flushes pending L2 NVMe writes.
    pub fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.actor.clear_prefix_cache()
    }

    /// Blocks until all queued async L2 NVMe writes finish hitting disk.
    pub fn flush_nvme_cache(&self) -> Result<(), EngineError> {
        self.actor
            .custom_rpc(|reply| FlashCustomCmd::FlushNvmeCache { reply })
    }

    /// Returns current 2-tier (L1 VRAM / L2 NVMe) prefix cache counters.
    pub fn prefix_cache_stats(&self) -> Result<PrefixCacheStats, EngineError> {
        self.actor
            .custom_rpc(|reply| FlashCustomCmd::PrefixCacheStats { reply })
    }

    /// Attaches per-token decoded UTF-8/byte vocabulary pieces used by `response_format: json_object`.
    pub fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.actor.set_vocab_pieces(vocab)
    }

    /// Runs a clean reset -> chunked prefill -> greedy decode loop for parity checks.
    pub fn forward_greedy_parity(
        &self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        self.actor.forward_greedy_parity(prompt_ids, gen_steps)
    }

    /// Runs 2-tier (L1/L2 NVMe) prefix-cached prefill + greedy decode, returning full FP32 logits for parity gates.
    pub fn forward_greedy_parity_cached(
        &self,
        prompt_ids: &[i32],
        cache_plan: &PromptCachePlan,
        gen_steps: usize,
    ) -> Result<CachedParityOutput, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let guard = self.actor.acquire_in_flight();
        let (ids, plan) = (prompt_ids.to_vec(), cache_plan.clone());
        self.actor
            .custom_rpc(|reply| FlashCustomCmd::ForwardGreedyParityCached {
                prompt_ids: ids,
                cache_plan: plan,
                gen_steps,
                reply,
                _guard: guard,
            })
    }

    /// Runs a calibrated per-op GPU hardware timestamp waterfall across warm `M=1` decode steps.
    pub fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<OpProfileReport, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let guard = self.actor.acquire_in_flight();
        let ids = prompt_ids.to_vec();
        self.actor
            .custom_rpc(|reply| FlashCustomCmd::ProfileDecodeOps {
                prompt_ids: ids,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
                reply,
                _guard: guard,
            })
    }
}

#[async_trait]
impl InferenceEngine for FlashNextRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.actor.runtime_info()
    }

    fn is_prewarm_complete(&self) -> bool {
        xedeek_cpu_moe::is_prewarm_complete()
    }

    async fn prefix_cache_match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        self.probe
            .match_len(prompt_ids, multimodal_spans, need_logits)
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.actor.generate(req, tx, cancel).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::causal_actor::slot_pool::test_support::{make_pending_req, FakeBatchBackend};
    use crate::causal_actor::slot_pool::SlotPool;
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
    use crate::telemetry::step_metrics::PrecomputedStepBytes;
    use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
    use xedeek_l0::L0Counters;

    fn test_step_fixture(hot_cap: u32) -> (PrecomputedStepBytes, ExpertResidencyTracker) {
        let mut bytes = PrecomputedStepBytes::compute(
            &ModelConfig::qwen38_flash_next(),
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[hot_cap; 48],
            2_000_000,
            34,
        );
        bytes.n_layers = 1;
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        residency.init_hot_order(0, &[0, 1]).unwrap();
        (bytes, residency)
    }

    fn swap_dec(
        promote_expert: u32,
        evict_expert: u32,
        vram_slot: i16,
        promote_freq: u16,
        evict_freq: u16,
    ) -> SwapDecision {
        SwapDecision {
            layer_idx: 0,
            promote_expert,
            evict_expert,
            vram_slot,
            promote_freq,
            evict_freq,
        }
    }

    enum StepTestMode {
        B2WithProc,
        B8InProcess,
    }

    struct MetricsTestBackend {
        mode: StepTestMode,
        inner: FakeBatchBackend,
        bytes: PrecomputedStepBytes,
        residency: ExpertResidencyTracker,
        l0: L0Counters,
        proc_now: RequestResourceSnapshot,
        batch_proc_cursor: Option<RequestResourceSnapshot>,
        proc_snapshot_calls: usize,
        decode_proc_snapshot_calls: usize,
        step_tracker: EngineStepTracker,
        slot_trackers: [Option<EngineStepTracker>; MAX_FLASH_NEXT_BATCH_SIZE],
        total_ddr5_bytes: u64,
        total_decode_promos: u64,
        total_pcie_h2d: u64,
        total_majflt: u64,
    }

    impl MetricsTestBackend {
        fn new(mode: StepTestMode, max_pages: usize, max_slots: usize) -> Self {
            let (bytes, residency) = test_step_fixture(2);
            let proc_now = match mode {
                StepTestMode::B2WithProc => RequestResourceSnapshot::default(),
                StepTestMode::B8InProcess => RequestResourceSnapshot {
                    io_read_bytes: 500,
                    ccs_cycles: Some(1_000),
                    ccs_total_cycles: Some(2_000),
                    gpu_energy_joules: Some(10.0),
                    ..Default::default()
                },
            };
            Self {
                mode,
                inner: FakeBatchBackend::new(max_pages, 8, max_slots),
                bytes,
                residency,
                l0: L0Counters::default(),
                proc_now,
                batch_proc_cursor: None,
                proc_snapshot_calls: 0,
                decode_proc_snapshot_calls: 0,
                step_tracker: EngineStepTracker::default(),
                slot_trackers: std::array::from_fn(|_| None),
                total_ddr5_bytes: 0,
                total_decode_promos: 0,
                total_pcie_h2d: 0,
                total_majflt: 0,
            }
        }

        fn snap(&self) -> StepResourceSnapshot {
            let res = crate::telemetry::step_metrics::capture_residency(&self.residency, 1);
            match self.mode {
                StepTestMode::B2WithProc => StepResourceSnapshot::capture_with_proc(
                    res,
                    self.l0,
                    PleCacheStats::default(),
                    self.proc_now,
                ),
                StepTestMode::B8InProcess => StepResourceSnapshot::capture_with_proc(
                    res,
                    self.l0,
                    PleCacheStats::default(),
                    RequestResourceSnapshot::default(),
                ),
            }
        }

        fn flush_batch_proc_across_active(&mut self) {
            self.proc_snapshot_calls += 1;
            let now = self.proc_now;
            if let Some(prev) = self.batch_proc_cursor.replace(now) {
                let active: Vec<usize> = self
                    .slot_trackers
                    .iter()
                    .enumerate()
                    .filter_map(|(i, tr)| tr.is_some().then_some(i))
                    .collect();
                let n = active.len();
                for (bi, s) in active.into_iter().enumerate() {
                    if let Some(tr) = self.slot_trackers[s].as_mut() {
                        tr.record(StepEvent::ProcDelta(&prev, &now, bi, n));
                    }
                }
            }
        }
    }

    impl BatchSlotBackend for MetricsTestBackend {
        fn max_ctx(&self) -> usize {
            self.inner.max_ctx()
        }
        fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
            self.inner.can_fit_slot(slot, total_tokens)
        }
        fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.inner.reset_slot(slot)
        }
        fn try_restore_prefix_slot(
            &mut self,
            slot: usize,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            need_logits: bool,
            allow_l1: bool,
        ) -> Result<PrefixRestore, EngineError> {
            self.inner.try_restore_prefix_slot(
                slot,
                prompt_ids,
                multimodal_spans,
                need_logits,
                allow_l1,
            )
        }
        fn save_prefix_checkpoint_slot(
            &mut self,
            slot: usize,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            next_tok: Option<i32>,
            cache_plan: &PromptCachePlan,
        ) -> Result<(), EngineError> {
            self.inner.save_prefix_checkpoint_slot(
                slot,
                prompt_ids,
                multimodal_spans,
                next_tok,
                cache_plan,
            )
        }
        fn prefill_chunk_slot(
            &mut self,
            slot: usize,
            toks: &[i32],
            pos_start: usize,
            compute_logits: bool,
            want_logits: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            let before = self.snap();
            let _ = self.step_tracker.take_step_counters();
            let res =
                self.inner
                    .prefill_chunk_slot(slot, toks, pos_start, compute_logits, want_logits);
            if matches!(self.mode, StepTestMode::B2WithProc) {
                if slot == 0 {
                    self.residency.record_prefill_token(0, &[0, 1], 2)?;
                    self.step_tracker.record(StepEvent::Moe(
                        false,
                        false,
                        [2, 0, 0],
                        self.bytes.expert_bytes,
                    ));
                } else {
                    self.residency.record_prefill_token(0, &[2, 3], 2)?;
                    self.residency
                        .commit_swap(&swap_dec(2, 1, 1, 10, 1), true)?;
                    self.step_tracker.record(StepEvent::Moe(
                        false,
                        false,
                        [0, 2, 2],
                        self.bytes.expert_bytes,
                    ));
                    self.total_ddr5_bytes += 2 * self.bytes.expert_bytes;
                }
                let embed_b = (toks.len() as u64) * self.bytes.embed_bytes_per_tok;
                self.step_tracker.record(StepEvent::EmbedRead(embed_b));
                self.total_ddr5_bytes += embed_b;
            }
            self.step_tracker
                .record(StepEvent::GpuPass(&self.bytes, pos_start + toks.len() - 1));
            let delta = StepDelta::between(
                &before,
                &self.snap(),
                None,
                self.step_tracker.take_step_counters(),
            );
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record_step_delta(&delta, &self.bytes, 0, 0, 1, true, toks.len());
            }
            res
        }
        fn decode_batch_slots(
            &mut self,
            inputs: &[DecodeBatchItem],
            out_topk_vals: &mut [f32],
            out_topk_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            let before = self.snap();
            let _ = self.step_tracker.take_step_counters();
            self.inner
                .decode_batch_slots(inputs, out_topk_vals, out_topk_ids)?;
            let b = inputs.len();
            match self.mode {
                StepTestMode::B2WithProc => {
                    let ids: Vec<i32> = (0..b).map(|i| if i % 2 == 0 { 0 } else { 4 }).collect();
                    self.residency.record_decode_round(0, &ids, b, 1)?;
                    for (p, e, pf, ef) in [(5, 0, 12, 2), (0, 5, 14, 3)] {
                        self.residency
                            .commit_swap(&swap_dec(p, e, 0, pf, ef), false)?;
                    }
                    self.total_decode_promos += 2;
                    self.l0.h2d_bytes += 1001;
                    self.total_pcie_h2d += 1001;
                    self.proc_now.majflt += 3;
                    self.total_majflt += 3;
                    for ev in [
                        StepEvent::GpuPass(&self.bytes, 16),
                        StepEvent::RouteWait(Duration::from_millis(2)),
                        StepEvent::CpuCold(Duration::from_millis(4)),
                        StepEvent::LmHead(Duration::from_millis(1)),
                        StepEvent::Moe(true, true, [1, 1, b as u64], self.bytes.expert_bytes),
                    ] {
                        self.step_tracker.record(ev);
                    }
                    self.total_ddr5_bytes += self.bytes.expert_bytes;
                }
                StepTestMode::B8InProcess => {
                    let ids: Vec<i32> = std::iter::repeat_n([0, 0, 0, 4], b).flatten().collect();
                    self.residency.record_decode_round(0, &ids, b, 4)?;
                    for ev in [
                        StepEvent::GpuPass(&self.bytes, 32),
                        StepEvent::RouteWait(Duration::from_millis(3)),
                        StepEvent::CpuCold(Duration::from_millis(5)),
                        StepEvent::LmHead(Duration::from_millis(1)),
                        StepEvent::Moe(
                            true,
                            true,
                            [1, 2, (b / 4).max(1) as u64],
                            self.bytes.expert_bytes,
                        ),
                    ] {
                        self.step_tracker.record(ev);
                    }
                    self.proc_now.io_read_bytes += 1003;
                    self.proc_now.ccs_cycles = Some(self.proc_now.ccs_cycles.unwrap_or(0) + 750);
                    self.proc_now.ccs_total_cycles =
                        Some(self.proc_now.ccs_total_cycles.unwrap_or(0) + 1000);
                    self.proc_now.gpu_energy_joules =
                        Some(self.proc_now.gpu_energy_joules.unwrap_or(0.0) + 0.5);
                }
            }
            let delta = StepDelta::between(
                &before,
                &self.snap(),
                None,
                self.step_tracker.take_step_counters(),
            );
            for (bi, inp) in inputs.iter().enumerate() {
                if let Some(tr) = self.slot_trackers[inp.slot_id].as_mut() {
                    tr.record_step_delta(&delta, &self.bytes, 0, bi, b, false, 0);
                }
            }
            Ok(())
        }
        fn begin_slot_metrics(&mut self, slot: usize) {
            if matches!(self.mode, StepTestMode::B8InProcess) && self.batch_proc_cursor.is_none() {
                self.proc_snapshot_calls += 1;
                self.batch_proc_cursor = Some(self.proc_now);
            }
            self.slot_trackers[slot] = Some(EngineStepTracker::default());
        }
        fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record(StepEvent::PrefillUntracked(
                    &self.bytes,
                    cached_tokens,
                    new_tokens,
                ));
                tr.record(StepEvent::FirstToken);
            }
        }
        fn mark_slot_step_emitted(&mut self, slot: usize) {
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record(StepEvent::StepEmitted);
            }
        }
        fn finish_slot_metrics(
            &mut self,
            slot: usize,
            metrics: &mut GenMetrics,
            prompt_new_tokens: usize,
        ) {
            if matches!(self.mode, StepTestMode::B8InProcess) {
                let active_cnt = self.slot_trackers.iter().filter(|t| t.is_some()).count();
                if self.slot_trackers[slot]
                    .as_ref()
                    .is_some_and(|tr| !tr.has_proc_sample() || active_cnt == 1)
                {
                    self.flush_batch_proc_across_active();
                }
            }
            if let Some(mut tr) = self.slot_trackers[slot].take() {
                tr.finish_into_metrics(
                    metrics,
                    &self.bytes,
                    crate::telemetry::step_metrics::capture_residency(&self.residency, 1),
                    self.l0,
                    PleCacheStats::default(),
                    0,
                    prompt_new_tokens,
                    0.0,
                );
            }
            if matches!(self.mode, StepTestMode::B8InProcess)
                && self.slot_trackers.iter().all(Option::is_none)
            {
                self.batch_proc_cursor = None;
            }
        }
        fn discard_slot_metrics(&mut self, slot: usize) {
            self.slot_trackers[slot] = None;
            if self.slot_trackers.iter().all(Option::is_none) {
                self.batch_proc_cursor = None;
            }
        }
    }

    #[test]
    fn flash_slot_pool_populates_step_metrics_on_completed_b2_slots() {
        let mut backend = MetricsTestBackend::new(StepTestMode::B2WithProc, 16, 4);
        let mut pool = SlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();
        let (req0, _rx0, _c0, mut rep0) = make_pending_req(vec![1, 2, 3], 3);
        let (req1, _rx1, _c1, mut rep1) = make_pending_req(vec![4, 5, 6], 3);
        pending.extend([req0, req1]);
        pool.admit_from_pending(&mut backend, &mut pending);
        pool.step_once(&mut backend);
        pool.step_once(&mut backend);
        pool.step_once(&mut backend);
        assert_eq!(pool.active_count(), 0);
        let (m0, m1) = (
            rep0.try_recv().unwrap().unwrap(),
            rep1.try_recv().unwrap().unwrap(),
        );
        let check_common = |m: &GenMetrics| {
            assert_eq!((m.verify_rounds, m.k_hist[0]), (2, 2));
            assert!(m.ms_per_step > 0.0);
            assert!((m.tokens_per_step - 1.0).abs() < 1e-6);
            assert!((m.route_wait_ms - 4.0).abs() < 1e-6);
            assert!((m.cpu_cold_ms - 8.0).abs() < 1e-6);
            assert!((m.lm_head_ms - 2.0).abs() < 1e-6);
            assert!((m.host_ram_gb_s - 0.5).abs() < 1e-6);
            assert!((m.mean_active_experts - 1.0).abs() < 1e-6);
        };
        check_common(&m0);
        check_common(&m1);
        assert!((m0.prefill_vram_hit_rate - 1.0).abs() < 1e-6 && m0.prefill_promotions == 0);
        assert!((m1.prefill_vram_hit_rate - 0.0).abs() < 1e-6 && m1.prefill_promotions == 1);
        assert_eq!(
            m0.hw.ddr5_read_bytes + m1.hw.ddr5_read_bytes,
            backend.total_ddr5_bytes
        );
        assert_eq!(
            m0.decode_promotions + m1.decode_promotions,
            backend.total_decode_promos
        );
        assert_eq!(
            m0.hw.pcie_h2d_bytes + m1.hw.pcie_h2d_bytes,
            backend.total_pcie_h2d
        );
        assert_eq!(m0.hw.majflt + m1.hw.majflt, backend.total_majflt);
    }

    #[test]
    fn flash_slot_pool_supports_b8_and_zero_proc_storm_decode_metrics() {
        let mut backend = MetricsTestBackend::new(StepTestMode::B8InProcess, 64, 8);
        let mut pool = SlotPool::new(8).with_prefill_chunk_m(8);
        let (mut pending, mut rxs, mut replies) = (VecDeque::new(), Vec::new(), Vec::new());
        (1..=8).for_each(|i| {
            let (req, rx, _c, rep) = make_pending_req(vec![i, i + 1], 10);
            pending.push_back(req);
            rxs.push(rx);
            replies.push(rep);
        });
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(
            (
                pool.active_count(),
                pending.is_empty(),
                backend.proc_snapshot_calls
            ),
            (8, true, 1)
        );
        std::iter::repeat_with(|| pool.step_once(&mut backend))
            .take(16)
            .for_each(drop);
        assert_eq!(backend.inner.decode_batches[7].len(), 8);
        assert_eq!(
            (
                pool.active_count(),
                backend.batch_proc_cursor.is_none(),
                backend.decode_proc_snapshot_calls,
                backend.proc_snapshot_calls
            ),
            (0, true, 0, 3)
        );

        let all_metrics: Vec<GenMetrics> = replies
            .into_iter()
            .map(|mut r| r.try_recv().unwrap().unwrap())
            .collect();
        let m7 = &all_metrics[7];
        assert_eq!(m7.verify_rounds, 9);
        assert!((m7.route_wait_ms - 27.0).abs() < 1e-6 && (m7.cpu_cold_ms - 45.0).abs() < 1e-6);
        assert!((m7.lm_head_ms - 9.0).abs() < 1e-6 && (m7.host_ram_gb_s - 0.8).abs() < 1e-6);
        assert!((m7.decode_vram_hit_rate - 0.75).abs() < 1e-6);
        assert!((all_metrics.iter().map(|m| m.hw.gpu_joules).sum::<f64>() - 8.0).abs() < 1e-9);
        assert_eq!(
            all_metrics
                .iter()
                .map(|m| m.hw.nvme_read_bytes)
                .sum::<u64>(),
            16 * 1003
        );
        assert!(all_metrics
            .iter()
            .all(|m| (m.hw.gpu_ccs_busy_ratio - 0.75).abs() < 1e-6));
        drop(rxs);
    }

    #[test]
    fn step_tracker_deltas_residency_eplb_and_computes_hw_cost() {
        let (b, mut tracker) = test_step_fixture(96);
        assert_eq!(b.trunk_pass_bytes, 10_000_000_000 - 48 * 96 * 2_000_000);
        let mut st = EngineStepTracker::default();
        st.start_live_window(
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            L0Counters::default(),
            PleCacheStats::default(),
            None,
        );
        tracker
            .commit_swap(&swap_dec(2, 1, 1, 10, 1), false)
            .unwrap();
        tracker.record_decode_round(0, &[2], 1, 1).unwrap();
        let mut m1 = GenMetrics {
            decode_ms: 10.0,
            draft_ms: 2.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        st.record(StepEvent::GpuPass(&b, 16));
        st.record(StepEvent::RouteWait(Duration::from_millis(1)));
        st.record(StepEvent::CpuCold(Duration::from_millis(2)));
        st.record(StepEvent::LmHead(Duration::from_millis(1)));
        st.record(StepEvent::Moe(true, true, [1, 2, 4], b.expert_bytes));
        st.record(StepEvent::CpuDominance(true));
        st.record(StepEvent::CpuDominance(false));
        st.record(StepEvent::AcceptLen(3));
        let c1 = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            event_waits: 10,
            event_futex_fallbacks: 1,
            ..Default::default()
        };
        let ple1 = PleCacheStats {
            lookups: 10,
            hits: 7,
        };
        st.finish_into_metrics(
            &mut m1,
            &b,
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c1,
            ple1,
            0,
            4,
            0.25,
        );
        assert_eq!(
            (
                m1.decode_promotions,
                m1.hw.pcie_h2d_bytes,
                m1.hw.ddr5_read_bytes
            ),
            (1, 1024, 2 * b.expert_bytes + 3 * 34)
        );
        assert!((m1.host_ram_gb_s - 2.0).abs() < 1e-6 && (m1.submit_gap_ms - 4.0).abs() < 1e-6);
        assert!((m1.hw.cpu_dominated_layers_pct - 50.0).abs() < 1e-6);
        assert!(
            (m1.hw.batch_cold_dedup_ratio - 2.0).abs() < 1e-6
                && (m1.hw.spin_wait_fallback_rate - 0.1).abs() < 1e-6
        );

        let c2 = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            ..Default::default()
        };
        st.start_live_window(
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c2,
            ple1,
            None,
        );
        tracker.record_decode_round(0, &[0], 1, 1).unwrap();
        let mut m2 = GenMetrics {
            decode_ms: 5.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        st.finish_into_metrics(
            &mut m2,
            &b,
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c2,
            ple1,
            0,
            0,
            0.0,
        );
        assert_eq!((m2.decode_promotions, m2.hw.pcie_h2d_bytes), (0, 0));
    }
}
