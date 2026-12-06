//! High-level `FlashNextRunner` implementing `xedeek_runtime::api::InferenceEngine`
//! with cross-request L1/L2/L3 prefix caching plus synchronous parity helpers.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::telemetry::{global_host_prober, ModelRuntimeInfo, RequestResourceSnapshot};

use super::fill_spec_metrics;
use super::scheduler::{
    FlashBatchBackend, FlashPendingRequest, FlashSlotPool, LoneSlot0SpecResume,
};
pub use crate::causal_target::ParityOutput;
use crate::causal_target::{
    requires_full_logits, send_stream_event, ConstrainedSampler, StructuredOutputCache,
};
use crate::flash_next::decode::{
    forward_batch_decode_slots, forward_single_token, forward_single_token_slot, DecodeSlotInput,
};
use crate::flash_next::loader::load_flash_next_model;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{FlashNextLoadOptions, LoadedModel};
use crate::flash_next::op_profiler::{
    profile_decode_ops as run_profile_decode_ops, OpProfileReport,
};
use crate::flash_next::prefill::{prefill_chunk_slot, prefill_tokens};
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::flash_next::prep::ple_real::RealPleCacheStats;
use crate::flash_next::runtime_ops::{reset_slot_state, reset_states};
use crate::flash_next::spec_decode::{SpecDecodeConfig, SpeculativeDecoder};
use crate::flash_next::step_metrics::{
    EngineStepTracker, StepDelta, StepResourceSnapshot, SLOT_PROC_CACHE_TTL,
};
use crate::prefix_cache::spec_runner::{
    run_speculative_with_cache, run_speculative_with_cache_interruptible, SpecRunOutcome,
    SpecRunOutput, YieldedSpecState,
};
use crate::prefix_cache::{
    build_checkpoints, CacheLookupOutcome, PrefixCacheManager, PrefixCacheStats,
};
use crate::EngineError;

/// Prefix-cached greedy parity output returned by [`FlashNextRunner::forward_greedy_parity_cached`].
#[derive(Debug, Clone)]
pub struct CachedParityOutput {
    /// Logits, generated token IDs, and prefill/decode timings.
    pub parity: ParityOutput,
    /// Prefix cache hit tier (`0`=miss, `1`=L1, `2`=L2, `3`=L3).
    pub cache_tier: i32,
    /// Prompt tokens restored from prefix cache.
    pub cached_tokens: usize,
    /// Snapshot restoration latency in milliseconds.
    pub restore_ms: f64,
}

struct RunnerState {
    model: LoadedModel,
    spec: Option<SpeculativeDecoder>,
    cache: PrefixCacheManager,
    slot_trackers: [Option<EngineStepTracker>; MAX_FLASH_NEXT_BATCH_SIZE],
    /// Rolling periodic OS `/proc` + `fdinfo` + `hwmon` cursor shared across active `B >= 2` slots.
    /// Reused with zero syscalls between `SLOT_PROC_CACHE_TTL` ticks and apportioned `1/B` on refresh.
    batch_proc_cursor: Option<(Instant, RequestResourceSnapshot)>,
    /// Cached vocabulary pieces and `llguidance` `StructuredOutputFactory` for `json_object`/`json_schema`.
    structured_cache: StructuredOutputCache,
}

struct InFlightGuard(Arc<AtomicUsize>);

impl InFlightGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

enum GpuCmd {
    Generate {
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
        reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
        guard: InFlightGuard,
    },
    EnterIdle {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    Reset {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ClearL2Cache {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ClearPrefixCache {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    FlushL3Cache {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    PrefixCacheStats {
        reply: std_mpsc::SyncSender<Result<PrefixCacheStats, EngineError>>,
    },
    SetVocabPieces {
        vocab: Arc<Vec<Vec<u8>>>,
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ForwardGreedyParity {
        prompt_ids: Vec<i32>,
        gen_steps: usize,
        reply: std_mpsc::SyncSender<Result<ParityOutput, EngineError>>,
        _guard: InFlightGuard,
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
    Shutdown,
}

/// Pure Safe Rust Qwen3.8-Flash-Next runner backed by Level Zero + Zen 4 AVX-512.
///
/// Owns all Level Zero state on a single dedicated immortal OS thread (`xedeek-gpu`)
/// so `libze_intel_gpu` TLS and `ImmediateList` handles never cross thread lifetimes.
pub struct FlashNextRunner {
    tx: Mutex<Option<std_mpsc::Sender<GpuCmd>>>,
    worker: Option<JoinHandle<()>>,
    in_flight: Arc<AtomicUsize>,
    info: ModelRuntimeInfo,
    load_ms: f64,
}

impl Drop for FlashNextRunner {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(GpuCmd::Shutdown);
            }
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl RunnerState {
    /// Captures zero-syscall in-process counters (`residency`, `l0`, `ple`) for per-step deltas.
    fn capture_in_process_step_snapshot(&self) -> StepResourceSnapshot {
        let ple = self
            .model
            .ple
            .real_state()
            .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
        StepResourceSnapshot::capture_in_process(
            &self.model.residency,
            self.model.layers.len(),
            self.model.runtime.counters(),
            ple,
        )
    }

    /// Returns `(prev_proc, now_proc)` for a batched step: zero syscalls while within
    /// `SLOT_PROC_CACHE_TTL` (`prev == now`), or refreshes and advances `batch_proc_cursor`
    /// once the TTL elapses so `StepDelta` apportions `[prev..now]` `1/B` across participating slots.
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

    /// Forces a fresh `/proc` snapshot, advances `batch_proc_cursor`, and apportions `[prev..now]`
    /// across all currently active `slot_trackers` (`1/active` conservation).
    fn flush_batch_proc_across_active(&mut self) -> RequestResourceSnapshot {
        let now = global_host_prober().snapshot_request_cached(Duration::ZERO);
        if let Some((_, prev)) = self.batch_proc_cursor.replace((Instant::now(), now)) {
            let active_slots: Vec<usize> = self
                .slot_trackers
                .iter()
                .enumerate()
                .filter_map(|(idx, tr)| tr.is_some().then_some(idx))
                .collect();
            let n = active_slots.len();
            for (bi, s) in active_slots.into_iter().enumerate() {
                if let Some(tr) = self.slot_trackers[s].as_mut() {
                    tr.record_proc_delta(&prev, &now, bi, n);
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
}

impl FlashBatchBackend for RunnerState {
    fn max_ctx(&self) -> usize {
        self.model.max_ctx
    }

    fn max_prefill_chunk_m(&self) -> usize {
        self.model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M)
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.model.can_fit_kv_slot(slot, total_tokens)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        reset_slot_state(&mut self.model, slot)
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<CacheLookupOutcome, EngineError> {
        let before = self.capture_in_process_step_snapshot();
        self.model.step_tracker.clear_step_counters();
        let res = self.cache.lookup_and_restore_slot(
            &mut self.model,
            slot,
            prompt_ids,
            need_logits,
            None,
            allow_l1,
        );
        let counters = self.model.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let before = before.with_proc(p0);
        let after = self.capture_in_process_step_snapshot().with_proc(p1);
        let delta = StepDelta::between(&before, &after, counters);
        let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
        if let Some(tracker) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tracker.record_step_delta(&delta, &self.model.step_bytes, dflash2_vram, 0, 1, true, 0);
        }
        res
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        let allow_l3 = self.cache.effective_allow_l3(cache_plan);
        self.cache
            .save_checkpoint_slot(&mut self.model, slot, prompt_ids, next_tok, None, allow_l3)
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let before = self.capture_in_process_step_snapshot();
        self.model.step_tracker.clear_step_counters();
        let res = prefill_chunk_slot(
            &mut self.model,
            slot,
            toks,
            pos_start,
            compute_logits,
            want_logits,
        );
        let counters = self.model.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let before = before.with_proc(p0);
        let after = self.capture_in_process_step_snapshot().with_proc(p1);
        let delta = StepDelta::between(&before, &after, counters);
        let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
        if let Some(tracker) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tracker.record_step_delta(
                &delta,
                &self.model.step_bytes,
                dflash2_vram,
                0,
                1,
                true,
                toks.len(),
            );
        }
        res
    }

    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeSlotInput],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let before = self.capture_in_process_step_snapshot();
        self.model.step_tracker.clear_step_counters();
        let res = forward_batch_decode_slots(&mut self.model, inputs, out_topk_vals, out_topk_ids);
        let counters = self.model.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let before = before.with_proc(p0);
        let after = self.capture_in_process_step_snapshot().with_proc(p1);
        let delta = StepDelta::between(&before, &after, counters);
        let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
        let b = inputs.len();
        for (bi, inp) in inputs.iter().enumerate() {
            if let Some(tracker) = self
                .slot_trackers
                .get_mut(inp.slot_id)
                .and_then(Option::as_mut)
            {
                tracker.record_step_delta(
                    &delta,
                    &self.model.step_bytes,
                    dflash2_vram,
                    bi,
                    b,
                    false,
                    0,
                );
            }
        }
        res
    }

    fn decode_single_slot_greedy(&mut self, inp: DecodeSlotInput) -> Result<i32, EngineError> {
        let before = self.capture_in_process_step_snapshot();
        self.model.step_tracker.clear_step_counters();
        let res = forward_single_token_slot(
            &mut self.model,
            inp.slot_id,
            inp.tok_id,
            inp.pos,
            true,
            false,
            true,
            false,
        );
        let counters = self.model.step_tracker.take_step_counters();
        let (p0, p1) = self.step_proc_pair();
        let before = before.with_proc(p0);
        let after = self.capture_in_process_step_snapshot().with_proc(p1);
        let delta = StepDelta::between(&before, &after, counters);
        let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
        if let Some(tracker) = self
            .slot_trackers
            .get_mut(inp.slot_id)
            .and_then(Option::as_mut)
        {
            tracker.record_step_delta(&delta, &self.model.step_bytes, dflash2_vram, 0, 1, false, 0);
        }
        res.map(|(tok, _)| tok)
    }

    fn record_recent_prompt(&mut self, prompt_ids: &[i32]) {
        self.cache.record_recent_prompt(prompt_ids);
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
            *entry = Some(EngineStepTracker::begin_slot());
        }
    }

    fn adopt_slot_metrics(&mut self, slot: usize, prompt_new_tokens: usize) {
        let ple_now = self
            .model
            .ple
            .real_state()
            .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
        let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
        let end_proc = self.model.step_tracker.flush_live_window(
            &self.model.step_bytes,
            &self.model.residency,
            self.model.runtime.counters(),
            ple_now,
            dflash2_vram,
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
                let ple_now = self
                    .model
                    .ple
                    .real_state()
                    .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
                tracker.resume_live_window_with_proc(
                    &self.model.residency,
                    self.model.layers.len(),
                    self.model.runtime.counters(),
                    ple_now,
                    proc_now,
                );
                self.model.step_tracker = tracker;
            }
            self.clear_proc_cursor_if_idle();
        }
    }

    fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
        if let Some(tracker) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tracker.account_prefill_untracked(&self.model.step_bytes, cached_tokens, new_tokens);
            tracker.mark_first_token();
        }
    }

    fn mark_slot_step_emitted(&mut self, slot: usize) {
        if let Some(tracker) = self.slot_trackers.get_mut(slot).and_then(Option::as_mut) {
            tracker.mark_step_emitted();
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
            let rls_slope_ms = self
                .spec
                .as_ref()
                .map_or(0.0, |s| s.adaptive_ctrl.rls_slope_ms());
            let dflash2_vram = self.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
            let ple_end = self
                .model
                .ple
                .real_state()
                .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
            tracker.finish_into_metrics(
                metrics,
                &self.model.step_bytes,
                &self.model.residency,
                self.model.runtime.counters(),
                ple_end,
                dflash2_vram,
                prompt_new_tokens,
                rls_slope_ms,
            );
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

fn handle_control_cmd(st: &mut RunnerState, cmd: GpuCmd) -> bool {
    match cmd {
        GpuCmd::EnterIdle { reply } => {
            st.model.save_hot_order();
            let res = st.model.runtime.enter_idle().map_err(EngineError::from);
            let _ = reply.send(res);
            true
        }
        GpuCmd::Reset { reply } => {
            st.cache.invalidate_l1();
            let res = reset_states(&mut st.model);
            let _ = reply.send(res);
            true
        }
        GpuCmd::ClearL2Cache { reply } => {
            st.cache.invalidate_l1();
            st.cache.clear_l2();
            let _ = reply.send(Ok(()));
            true
        }
        GpuCmd::ClearPrefixCache { reply } => {
            st.cache.invalidate_l1();
            st.cache.clear_l2();
            st.cache.flush_l3();
            let _ = reply.send(Ok(()));
            true
        }
        GpuCmd::FlushL3Cache { reply } => {
            st.cache.flush_l3();
            let _ = reply.send(Ok(()));
            true
        }
        GpuCmd::PrefixCacheStats { reply } => {
            let _ = reply.send(Ok(st.cache.stats()));
            true
        }
        GpuCmd::SetVocabPieces { vocab, reply } => {
            st.structured_cache.set_vocab_pieces(vocab);
            let _ = reply.send(Ok(()));
            true
        }
        GpuCmd::ForwardGreedyParity {
            prompt_ids,
            gen_steps,
            reply,
            _guard,
        } => {
            let res = execute_forward_greedy_parity(st, &prompt_ids, gen_steps);
            let _ = reply.send(res);
            true
        }
        GpuCmd::ForwardGreedyParityCached {
            prompt_ids,
            cache_plan,
            gen_steps,
            reply,
            _guard,
        } => {
            let res = execute_forward_greedy_parity_cached(st, &prompt_ids, &cache_plan, gen_steps);
            let _ = reply.send(res);
            true
        }
        GpuCmd::ProfileDecodeOps {
            prompt_ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard,
        } => {
            st.cache.invalidate_l1();
            let res = run_profile_decode_ops(
                &mut st.model,
                &prompt_ids,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
            );
            let _ = reply.send(res);
            true
        }
        GpuCmd::Shutdown => false,
        GpuCmd::Generate { .. } => unreachable!("Generate routed separately"),
    }
}

fn gpu_worker_loop(mut st: RunnerState, rx: &std_mpsc::Receiver<GpuCmd>) {
    if st.model.max_batch_size > 1 {
        gpu_worker_loop_batched(st, rx);
        return;
    }
    while let Ok(cmd) = rx.recv() {
        match cmd {
            GpuCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard: _guard,
            } => {
                let res = execute_generate(&mut st, &req, &tx, &cancel);
                let _ = reply.send(res);
            }
            other => {
                if !handle_control_cmd(&mut st, other) {
                    break;
                }
            }
        }
    }
}

fn drain_cmds_nonblocking(
    rx: &std_mpsc::Receiver<GpuCmd>,
    pending: &mut VecDeque<FlashPendingRequest<InFlightGuard>>,
    deferred: &mut VecDeque<GpuCmd>,
) -> bool {
    let mut shutdown = false;
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            GpuCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard,
            } => {
                pending.push_back(FlashPendingRequest {
                    req,
                    tx,
                    cancel,
                    reply,
                    guard,
                });
            }
            GpuCmd::Shutdown => {
                shutdown = true;
                break;
            }
            other => deferred.push_back(other),
        }
    }
    shutdown
}

fn gpu_worker_loop_batched(mut st: RunnerState, rx: &std_mpsc::Receiver<GpuCmd>) {
    let mut pool: FlashSlotPool<InFlightGuard> = FlashSlotPool::new(st.model.max_batch_size);
    let mut pending: VecDeque<FlashPendingRequest<InFlightGuard>> = VecDeque::new();
    let mut deferred: VecDeque<GpuCmd> = VecDeque::new();

    loop {
        if pool.active_count() == 0 && pending.is_empty() {
            while let Some(ctrl) = deferred.pop_front() {
                if !handle_control_cmd(&mut st, ctrl) {
                    return;
                }
            }
            let Ok(cmd) = rx.recv() else {
                break;
            };
            match cmd {
                GpuCmd::Generate {
                    req,
                    tx,
                    cancel,
                    reply,
                    guard,
                } => {
                    pending.push_back(FlashPendingRequest {
                        req,
                        tx,
                        cancel,
                        reply,
                        guard,
                    });
                }
                other => {
                    if !handle_control_cmd(&mut st, other) {
                        break;
                    }
                    continue;
                }
            }
        }

        if drain_cmds_nonblocking(rx, &mut pending, &mut deferred) {
            pool.cancel_all(&mut st);
            for item in pending.drain(..) {
                let _ = item.reply.send(Ok(GenMetrics {
                    cancelled: true,
                    ..Default::default()
                }));
            }
            break;
        }

        // Multimodal and full-logit requests (logprobs / JSON grammar) run exclusively on Slot 0
        // with full CPU logits rather than Top-64 batched or speculative fast paths.
        if pool.active_count() == 0
            && pending.front().is_some_and(|p| {
                !p.req.multimodal_inputs.is_empty() || requires_full_logits(&p.req.sampling)
            })
        {
            if let Some(item) = pending.pop_front() {
                let res = execute_generate(&mut st, &item.req, &item.tx, &item.cancel);
                let _ = item.reply.send(res);
                continue;
            }
        }

        // B == 1 with DFlash2 drafter: run full k=5 spec-decode on Slot 0, yielding smoothly
        // to B >= 2 batched decode as soon as a 2nd request arrives.
        if pool.active_count() == 0 && pending.len() == 1 && st.spec.is_some() {
            let Some(item) = pending.pop_front() else {
                continue;
            };
            let max_gen = item
                .req
                .max_tokens
                .min(st.model.max_ctx.saturating_sub(item.req.prompt_ids.len()));
            if max_gen == 0 || item.cancel.is_cancelled() || item.tx.is_closed() {
                let _ = item.reply.send(Ok(GenMetrics {
                    cancelled: item.cancel.is_cancelled() || item.tx.is_closed(),
                    ..Default::default()
                }));
                continue;
            }
            let ple_start = st
                .model
                .ple
                .real_state()
                .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
            st.model.step_tracker.begin_request(
                &st.model.residency,
                st.model.layers.len(),
                st.model.runtime.counters(),
                ple_start,
            );
            let mut shutdown_seen = false;
            let spec_res = {
                let RunnerState {
                    ref mut model,
                    ref mut spec,
                    ref mut cache,
                    ..
                } = st;
                let Some(spec_state) = spec.as_mut() else {
                    let _ = item
                        .reply
                        .send(Err(xedeek_runtime::api::InferenceError::Execution(
                            "speculative decoder missing on spec fast path".into(),
                        )));
                    continue;
                };
                run_speculative_with_cache_interruptible(
                    model,
                    spec_state,
                    cache,
                    &item.req.prompt_ids,
                    &item.req.cache_plan,
                    max_gen,
                    item.req.eos_id,
                    &item.req.sampling,
                    |batch| {
                        send_stream_event(
                            &item.tx,
                            TokenBatch::from_tokens(batch.to_vec()),
                            &item.cancel,
                        )
                    },
                    || {
                        if drain_cmds_nonblocking(rx, &mut pending, &mut deferred) {
                            shutdown_seen = true;
                            return true;
                        }
                        !pending.is_empty()
                    },
                )
            };
            match spec_res {
                Ok(SpecRunOutcome::Finished(out)) => {
                    let mut metrics = GenMetrics {
                        cache_tier: 0,
                        ..Default::default()
                    };
                    fill_spec_metrics(&mut metrics, out);
                    let rls_slope_ms = st
                        .spec
                        .as_ref()
                        .map_or(0.0, |s| s.adaptive_ctrl.rls_slope_ms());
                    let dflash2_vram = st.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
                    let ple_end = st
                        .model
                        .ple
                        .real_state()
                        .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
                    let prompt_new = item
                        .req
                        .prompt_ids
                        .len()
                        .saturating_sub(metrics.cached_tokens.max(0) as usize);
                    st.model.step_tracker.finish_into_metrics(
                        &mut metrics,
                        &st.model.step_bytes,
                        &st.model.residency,
                        st.model.runtime.counters(),
                        ple_end,
                        dflash2_vram,
                        prompt_new,
                        rls_slope_ms,
                    );
                    st.model.maybe_checkpoint_hot_order();
                    let _ = item.reply.send(Ok(metrics));
                }
                Ok(SpecRunOutcome::Yielded(cont)) => {
                    if shutdown_seen {
                        let _ = reset_slot_state(&mut st.model, 0);
                        let _ = item.reply.send(Ok(GenMetrics {
                            generated: cont.generated,
                            cancelled: true,
                            ..Default::default()
                        }));
                        break;
                    }
                    pool.adopt_spec_continuation(&mut st, 0, item, max_gen, cont);
                }
                Err(err) => {
                    let _ = reset_slot_state(&mut st.model, 0);
                    let _ = item.reply.send(Err(err.into_server_error()));
                }
            }
            if shutdown_seen {
                pool.cancel_all(&mut st);
                break;
            }
            continue;
        }

        pool.reap_cancelled(&mut st);
        pool.admit_from_pending(&mut st, &mut pending);

        // When active_slots returns to 1 on Slot 0 (decoding) with no pending arrivals,
        // resume DFlash2 speculative decoding cleanly (draft ring resets and re-warms).
        if pool.active_count() == 1 && pending.is_empty() && st.spec.is_some() {
            if let Some(resume) = pool.take_lone_slot0_for_spec(&mut st) {
                if resume_slot0_spec_decode(
                    &mut st,
                    rx,
                    &mut pool,
                    &mut pending,
                    &mut deferred,
                    resume,
                ) {
                    pool.cancel_all(&mut st);
                    break;
                }
                continue;
            }
        }

        if pool.active_count() > 0 {
            pool.step_once(&mut st);
            st.model.maybe_checkpoint_hot_order();
        }
    }
}

/// Resumes `B == 1` DFlash2 spec-decode on Slot `0` after `active_slots` dropped back to `1`.
/// Returns `true` if a `Shutdown` command was received while running.
fn resume_slot0_spec_decode(
    st: &mut RunnerState,
    rx: &std_mpsc::Receiver<GpuCmd>,
    pool: &mut FlashSlotPool<InFlightGuard>,
    pending: &mut VecDeque<FlashPendingRequest<InFlightGuard>>,
    deferred: &mut VecDeque<GpuCmd>,
    mut r: LoneSlot0SpecResume<InFlightGuard>,
) -> bool {
    let mut shutdown_seen = false;
    let res = {
        let RunnerState {
            ref mut model,
            ref mut spec,
            ..
        } = *st;
        let Some(spec_state) = spec.as_mut() else {
            let _ = r
                .reply
                .send(Err(xedeek_runtime::api::InferenceError::Execution(
                    "speculative decoder missing on slot0 resume".into(),
                )));
            return false;
        };
        spec_state.reset_draft_context(r.cur_pos);
        spec_state.adaptive_ctrl.reset_for_request();
        spec_state.lookup.reset();
        spec_state.chain_lookup.reset();
        let use_chain = spec_state.cfg.use_prompt_lookup && spec_state.cfg.lookup_chain > 0;
        for &t in r.req.prompt_ids.iter().chain(r.generated.iter()) {
            if spec_state.cfg.use_prompt_lookup {
                spec_state.lookup.push(t);
            }
            if use_chain {
                spec_state.chain_lookup.push(t);
            }
        }
        let mut on_batch = |batch: &[i32]| {
            send_stream_event(&r.tx, TokenBatch::from_tokens(batch.to_vec()), &r.cancel)
        };
        let mut should_yield = || {
            if drain_cmds_nonblocking(rx, pending, deferred) {
                shutdown_seen = true;
                return true;
            }
            !pending.is_empty()
        };
        spec_state.run_decode_loop_interruptible(
            model,
            r.cur_tok,
            r.cur_pos,
            r.max_gen,
            r.req.eos_id,
            &r.req.sampling,
            r.sampler.as_mut(),
            &mut r.generated,
            &mut r.recent,
            true,
            &mut on_batch,
            &mut r.stats,
            &mut should_yield,
        )
    };
    match res {
        Ok(Some((y_tok, y_pos))) => {
            if shutdown_seen {
                let _ = reset_slot_state(&mut st.model, 0);
                let _ = r.reply.send(Ok(GenMetrics {
                    generated: r.generated,
                    cancelled: true,
                    ..Default::default()
                }));
                return true;
            }
            let pending_req = FlashPendingRequest {
                req: r.req,
                tx: r.tx,
                cancel: r.cancel,
                reply: r.reply,
                guard: r.guard,
            };
            pool.adopt_spec_continuation(
                st,
                0,
                pending_req,
                r.max_gen,
                YieldedSpecState {
                    cur_tok: y_tok,
                    cur_pos: y_pos,
                    generated: r.generated,
                    recent_tokens: r.recent,
                    stats: r.stats,
                    cache_tier: r.cache_tier,
                    cached_tokens: r.cached_tokens,
                    restore_ms: r.restore_ms,
                },
            );
        }
        Ok(None) => {
            st.cache.record_recent_prompt(&r.req.prompt_ids);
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
            let rls_slope_ms = st
                .spec
                .as_ref()
                .map_or(0.0, |s| s.adaptive_ctrl.rls_slope_ms());
            let dflash2_vram = st.spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
            let ple_end = st
                .model
                .ple
                .real_state()
                .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
            let prompt_new = r
                .req
                .prompt_ids
                .len()
                .saturating_sub(metrics.cached_tokens.max(0) as usize);
            st.model.step_tracker.finish_into_metrics(
                &mut metrics,
                &st.model.step_bytes,
                &st.model.residency,
                st.model.runtime.counters(),
                ple_end,
                dflash2_vram,
                prompt_new,
                rls_slope_ms,
            );
            let _ = reset_slot_state(&mut st.model, 0);
            st.model.maybe_checkpoint_hot_order();
            let _ = r.reply.send(Ok(metrics));
        }
        Err(err) => {
            let _ = reset_slot_state(&mut st.model, 0);
            let _ = r.reply.send(Err(err.into_server_error()));
        }
    }
    shutdown_seen
}

fn execute_generate(
    st: &mut RunnerState,
    req: &GenerateRequest,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
) -> Result<GenMetrics, InferenceError> {
    let RunnerState {
        ref mut model,
        ref mut spec,
        ref mut cache,
        ref mut structured_cache,
        ..
    } = *st;
    let max_gen = req
        .max_tokens
        .min(model.max_ctx.saturating_sub(req.prompt_ids.len()));
    let mut metrics = GenMetrics {
        cache_tier: 0,
        ..Default::default()
    };
    let ple_start = model
        .ple
        .real_state()
        .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
    model.step_tracker.begin_request(
        &model.residency,
        model.layers.len(),
        model.runtime.counters(),
        ple_start,
    );

    let is_multimodal = !req.multimodal_inputs.is_empty();
    if is_multimodal {
        cache.invalidate_l1();
        reset_states(model).map_err(EngineError::into_server_error)?;
        model
            .set_multimodal_inputs(req.prompt_ids.len(), max_gen, req.multimodal_inputs.clone())
            .map_err(EngineError::into_server_error)?;
    }

    let full_logits = requires_full_logits(&req.sampling);
    let run_res = if let Some(spec_state) = spec.as_mut().filter(|_| !full_logits && !is_multimodal)
    {
        if max_gen == 0 || cancel.is_cancelled() {
            metrics.cancelled = cancel.is_cancelled();
            Ok(())
        } else {
            run_speculative_with_cache(
                model,
                spec_state,
                cache,
                &req.prompt_ids,
                &req.cache_plan,
                max_gen,
                req.eos_id,
                &req.sampling,
                |batch| send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel),
            )
            .map(|out| fill_spec_metrics(&mut metrics, out))
            .map_err(EngineError::into_server_error)
        }
    } else {
        generate_standard(
            model,
            cache,
            structured_cache,
            req,
            max_gen,
            tx,
            cancel,
            &mut metrics,
        )
        .map_err(EngineError::into_server_error)
    };
    if is_multimodal {
        model.clear_multimodal_inputs();
    }
    run_res?;
    let rls_slope_ms = spec
        .as_ref()
        .map_or(0.0, |s| s.adaptive_ctrl.rls_slope_ms());
    let dflash2_vram = spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
    let ple_end = model
        .ple
        .real_state()
        .map_or(RealPleCacheStats::default(), |rp| rp.cache.stats());
    let prompt_new = req
        .prompt_ids
        .len()
        .saturating_sub(metrics.cached_tokens.max(0) as usize);
    model.step_tracker.finish_into_metrics(
        &mut metrics,
        &model.step_bytes,
        &model.residency,
        model.runtime.counters(),
        ple_end,
        dflash2_vram,
        prompt_new,
        rls_slope_ms,
    );
    model.maybe_checkpoint_hot_order();
    Ok(metrics)
}

fn execute_forward_greedy_parity(
    st: &mut RunnerState,
    prompt_ids: &[i32],
    gen_steps: usize,
) -> Result<ParityOutput, EngineError> {
    let RunnerState {
        ref mut model,
        ref mut cache,
        ..
    } = *st;
    cache.invalidate_l1();
    reset_states(model)?;

    let t_pre = Instant::now();
    let (first_tok, logits_opt) = prefill_tokens(model, prompt_ids, 0, true, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_last_logits = logits_opt.unwrap_or_default();
    let (generated_ids, decode_ms) =
        run_greedy_decode(model, prompt_ids.len(), first_tok, gen_steps)?;
    let _ = model.runtime.enter_idle();
    Ok(ParityOutput {
        prefill_last_logits,
        generated_ids,
        prefill_ms,
        decode_ms,
    })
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
    let (allow_l3, prior_lcp) = (
        cache.effective_allow_l3(cache_plan),
        cache.best_recent_lcp(prompt_ids),
    );
    let t_pre = Instant::now();
    let outcome = cache.lookup_and_restore(model, prompt_ids, true, None)?;
    let mut off = outcome.cached_tokens;
    for cp in build_checkpoints(prompt_ids.len(), off, prior_lcp, cache_plan) {
        prefill_tokens(model, &prompt_ids[off..cp], off, false, false)?;
        cache.save_checkpoint(model, &prompt_ids[..cp], None, None, allow_l3)?;
        off = cp;
    }
    let (first_tok, logits_opt) = prefill_tokens(model, &prompt_ids[off..], off, true, true)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let prefill_last_logits = logits_opt.unwrap_or_default();
    cache.save_checkpoint(model, prompt_ids, Some(first_tok), None, allow_l3)?;

    let (generated_ids, decode_ms) =
        run_greedy_decode(model, prompt_ids.len(), first_tok, gen_steps)?;
    cache.record_l1_resident(prompt_ids, &generated_ids, false);
    cache.record_recent_prompt(prompt_ids);
    Ok(CachedParityOutput {
        parity: ParityOutput {
            prefill_last_logits,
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

    /// Loads a Target HuggingFace directory and optional DFlash2/MTP drafter directory onto
    /// Arc A770 + CPU inside the dedicated immortal `xedeek-gpu` thread.
    pub fn load_with_spec(
        hf_dir: impl AsRef<Path>,
        opts: &FlashNextLoadOptions,
        draft_dir: Option<&Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let hf_buf = hf_dir.as_ref().to_path_buf();
        let opts_owned = opts.clone();
        let draft_buf = draft_dir.map(Path::to_path_buf);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<GpuCmd>();
        let (init_tx, init_rx) =
            std_mpsc::sync_channel::<Result<(ModelRuntimeInfo, f64), EngineError>>(1);

        let worker = std::thread::Builder::new()
            .name("xedeek-gpu".into())
            .spawn(move || {
                let load_res = (|| -> Result<(RunnerState, ModelRuntimeInfo, f64), EngineError> {
                    let mut m = load_flash_next_model(&hf_buf, &opts_owned)?;
                    m.cpu_engine.pin_caller_thread();
                    let spec = draft_buf
                        .as_deref()
                        .map(|dp| SpeculativeDecoder::new(&mut m, dp, spec_cfg))
                        .transpose()?;
                    let cache = PrefixCacheManager::new(&hf_buf, &mut m, &opts_owned)?;
                    let moe_quant = if m.gu_quant == m.dn_quant {
                        m.gu_quant.label().to_string()
                    } else {
                        format!("{}+{}", m.gu_quant.label(), m.dn_quant.label())
                    };
                    let draft_vram = spec.as_ref().map_or(0, SpeculativeDecoder::vram_bytes);
                    let info = ModelRuntimeInfo {
                        model_name: m.model_name.clone(),
                        max_ctx: m.max_ctx as i32,
                        hot_cap: m.hot_cap as i32,
                        num_experts: m.config.num_experts as i32,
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
                })();

                match load_res {
                    Ok((st, info, load_ms)) => {
                        if init_tx.send(Ok((info, load_ms))).is_err() {
                            return;
                        }
                        gpu_worker_loop(st, &cmd_rx);
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                    }
                }
            })
            .map_err(|e| EngineError::Runtime(format!("failed to spawn xedeek-gpu thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok((info, load_ms))) => Ok(Self {
                tx: Mutex::new(Some(cmd_tx)),
                worker: Some(worker),
                in_flight: Arc::new(AtomicUsize::new(0)),
                info,
                load_ms,
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(EngineError::Runtime(
                    "xedeek-gpu worker panicked during load".into(),
                ))
            }
        }
    }

    fn send_cmd(&self, cmd: GpuCmd) -> Result<(), EngineError> {
        let guard = self
            .tx
            .lock()
            .map_err(|_| EngineError::Runtime("xedeek-gpu tx mutex poisoned".into()))?;
        let tx = guard
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("xedeek-gpu worker shut down".into()))?;
        tx.send(cmd)
            .map_err(|_| EngineError::Runtime("xedeek-gpu worker exited".into()))
    }

    fn rpc<R>(
        &self,
        make_cmd: impl FnOnce(std_mpsc::SyncSender<Result<R, EngineError>>) -> GpuCmd,
    ) -> Result<R, EngineError> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.send_cmd(make_cmd(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::Runtime("xedeek-gpu worker exited".into()))?
    }

    /// Returns cold-load elapsed duration in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Synchronizes and tears down active Level Zero immediate command lists
    /// so the GPU can enter RC6/gt-c0 idle power residency.
    pub fn enter_idle(&self) -> Result<(), EngineError> {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return Ok(());
        }
        self.rpc(|reply| GpuCmd::EnterIdle { reply })
    }

    /// Resets GPU/host sequence state and invalidates L1 tracking.
    pub fn reset(&self) -> Result<(), EngineError> {
        self.rpc(|reply| GpuCmd::Reset { reply })
    }

    /// Clears L1 resident tracking and L2 host RAM checkpoints (preserving L3 NVMe).
    pub fn clear_l2_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| GpuCmd::ClearL2Cache { reply })
    }

    /// Invalidates L1/L2 in-memory caches and flushes pending L3 writes.
    pub fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| GpuCmd::ClearPrefixCache { reply })
    }

    /// Blocks until all queued async L3 NVMe writes finish hitting disk.
    pub fn flush_l3_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| GpuCmd::FlushL3Cache { reply })
    }

    /// Returns current L1/L2/L3 prefix cache counters.
    pub fn prefix_cache_stats(&self) -> Result<PrefixCacheStats, EngineError> {
        self.rpc(|reply| GpuCmd::PrefixCacheStats { reply })
    }

    /// Attaches per-token decoded UTF-8/byte vocabulary pieces used by `response_format: json_object`.
    pub fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.rpc(|reply| GpuCmd::SetVocabPieces { vocab, reply })
    }

    /// Runs a clean reset -> chunked prefill -> greedy decode loop for parity checks.
    pub fn forward_greedy_parity(
        &self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let guard = InFlightGuard::acquire(&self.in_flight);
        let ids = prompt_ids.to_vec();
        self.rpc(|reply| GpuCmd::ForwardGreedyParity {
            prompt_ids: ids,
            gen_steps,
            reply,
            _guard: guard,
        })
    }

    /// Runs L1/L2/L3 prefix-cached prefill + greedy decode, returning full FP32 logits for parity gates.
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
        let guard = InFlightGuard::acquire(&self.in_flight);
        let ids = prompt_ids.to_vec();
        let plan = cache_plan.clone();
        self.rpc(|reply| GpuCmd::ForwardGreedyParityCached {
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
        let guard = InFlightGuard::acquire(&self.in_flight);
        let ids = prompt_ids.to_vec();
        self.rpc(|reply| GpuCmd::ProfileDecodeOps {
            prompt_ids: ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard: guard,
        })
    }
}

fn run_greedy_decode(
    model: &mut LoadedModel,
    prompt_len: usize,
    first_tok: i32,
    gen_steps: usize,
) -> Result<(Vec<i32>, f64), EngineError> {
    let mut generated_ids = Vec::with_capacity(gen_steps);
    let t_dec = Instant::now();
    if gen_steps > 0 {
        let mut cur_tok = first_tok;
        generated_ids.push(cur_tok);
        let mut pos = prompt_len;
        while generated_ids.len() < gen_steps {
            let (next_tok, _) =
                forward_single_token(model, cur_tok, pos, true, false, true, false)?;
            generated_ids.push(next_tok);
            cur_tok = next_tok;
            pos += 1;
        }
    }
    Ok((generated_ids, t_dec.elapsed().as_secs_f64() * 1000.0))
}

fn generate_standard(
    model: &mut LoadedModel,
    cache: &mut PrefixCacheManager,
    structured_cache: &mut StructuredOutputCache,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let is_multimodal = model.active_multimodal.is_some();
    let (greedy, allow_l3, prior_lcp) = (
        req.sampling.is_pure_greedy(),
        !is_multimodal && cache.effective_allow_l3(&req.cache_plan),
        if is_multimodal {
            0
        } else {
            cache.best_recent_lcp(&req.prompt_ids)
        },
    );
    let t_pre = Instant::now();
    let outcome = if is_multimodal {
        CacheLookupOutcome {
            cached_tokens: 0,
            cache_tier: 0,
            restore_ms: 0.0,
            exact_next_token: None,
        }
    } else {
        cache.lookup_and_restore(model, &req.prompt_ids, !greedy, None)?
    };
    metrics.cache_tier = outcome.cache_tier;
    metrics.cached_tokens = outcome.cached_tokens as i32;
    metrics.prefix_restore_ms = outcome.restore_ms;

    let mut sampler =
        ConstrainedSampler::from_cache(req.sampling.clone(), structured_cache, req.eos_id)?;
    let mut recent_tokens = req.prompt_ids.clone();
    let (argmax_tok, logits_opt, ran_prefill) = if outcome.cached_tokens == req.prompt_ids.len() {
        (outcome.exact_next_token.unwrap_or(0), None, false)
    } else {
        let mut off = outcome.cached_tokens;
        if !is_multimodal {
            for cp in build_checkpoints(req.prompt_ids.len(), off, prior_lcp, &req.cache_plan) {
                prefill_tokens(model, &req.prompt_ids[off..cp], off, false, false)?;
                cache.save_checkpoint(model, &req.prompt_ids[..cp], None, None, allow_l3)?;
                off = cp;
            }
        }
        let (tok, logits) = prefill_tokens(
            model,
            &req.prompt_ids[off..],
            off,
            req.max_tokens > 0,
            !greedy,
        )?;
        (tok, logits, true)
    };
    metrics.prefill_ms = if ran_prefill {
        t_pre.elapsed().as_secs_f64() * 1000.0
    } else {
        outcome.restore_ms
    };
    model.step_tracker.account_prefill_untracked(
        &model.step_bytes,
        outcome.cached_tokens,
        req.prompt_ids.len().saturating_sub(outcome.cached_tokens),
    );

    let t_dec = Instant::now();
    if max_gen > 0 && !cancel.is_cancelled() {
        let (mut cur_tok, first_lp) = if let Some(mut logits) = logits_opt {
            sampler.sample_with_logprob(&mut logits, &recent_tokens)
        } else {
            (argmax_tok, None)
        };
        metrics.generated.push(cur_tok);
        recent_tokens.push(cur_tok);
        if !send_stream_event(
            tx,
            ConstrainedSampler::single_batch(cur_tok, first_lp),
            cancel,
        ) {
            metrics.cancelled = true;
        }
        model.step_tracker.mark_first_token();
        if ran_prefill && !is_multimodal {
            let _ = cache.save_checkpoint(model, &req.prompt_ids, Some(argmax_tok), None, allow_l3);
        }
        let (mut pos, mut hit_eos) = (
            req.prompt_ids.len(),
            (req.eos_id >= 0 && cur_tok == req.eos_id)
                || (req.eos_id < 0 && sampler.is_grammar_complete()),
        );
        while !hit_eos && !metrics.cancelled && metrics.generated.len() < max_gen {
            if cancel.is_cancelled() {
                metrics.cancelled = true;
                break;
            }
            let (next_argmax, next_logits) =
                forward_single_token(model, cur_tok, pos, true, !greedy, true, false)?;
            let (next_tok, next_lp) = if let Some(mut logits) = next_logits {
                sampler.sample_with_logprob(&mut logits, &recent_tokens)
            } else {
                (next_argmax, None)
            };
            metrics.generated.push(next_tok);
            recent_tokens.push(next_tok);
            if !send_stream_event(
                tx,
                ConstrainedSampler::single_batch(next_tok, next_lp),
                cancel,
            ) {
                metrics.cancelled = true;
                break;
            }
            model.step_tracker.mark_step_emitted();
            cur_tok = next_tok;
            pos += 1;
            hit_eos = (req.eos_id >= 0 && cur_tok == req.eos_id)
                || (req.eos_id < 0 && sampler.is_grammar_complete());
        }
    } else if cancel.is_cancelled() {
        metrics.cancelled = true;
    }
    metrics.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    metrics.tok_s = crate::compute_decode_tok_s(metrics.generated.len(), metrics.decode_ms);
    if !is_multimodal {
        cache.record_l1_resident(&req.prompt_ids, &metrics.generated, false);
        cache.record_recent_prompt(&req.prompt_ids);
    }
    Ok(())
}

#[async_trait]
impl InferenceEngine for FlashNextRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }

    fn is_prewarm_complete(&self) -> bool {
        xedeek_cpu_moe::is_prewarm_complete()
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        if req.prompt_ids.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let max_ctx = self.info.max_ctx.max(0) as usize;
        if req.prompt_ids.len() >= max_ctx {
            return Err(InferenceError::InvalidRequest(format!(
                "prompt length {} exceeds max_ctx {}",
                req.prompt_ids.len(),
                max_ctx
            )));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        let guard = InFlightGuard::acquire(&self.in_flight);
        self.send_cmd(GpuCmd::Generate {
            req,
            tx,
            cancel,
            reply: reply_tx,
            guard,
        })
        .map_err(|e| InferenceError::Execution(e.to_string()))?;
        reply_rx
            .await
            .map_err(|_| InferenceError::Execution("xedeek-gpu worker exited".into()))?
    }
}

#[cfg(test)]
mod tests {
    use crate::flash_next::prep::ple_real::RealPleCacheStats;
    use crate::flash_next::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
    use std::time::Duration;
    use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
    use xedeek_l0::L0Counters;
    use xedeek_runtime::api::GenMetrics;

    #[test]
    fn step_tracker_deltas_residency_eplb_and_computes_hw_cost() {
        let cfg = ModelConfig::qwen38_flash_next();
        let bytes = PrecomputedStepBytes::compute(
            &cfg,
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[96; 48],
            2_000_000,
            34,
        );
        assert_eq!(bytes.trunk_pass_bytes, 10_000_000_000 - 48 * 96 * 2_000_000);
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        tracker.init_hot_order(0, &[0, 1]).unwrap();
        let mut b = bytes;
        b.n_layers = 1;
        let mut st = EngineStepTracker::default();
        // Request 1: 1 promotion + 1 hit.
        st.begin_request(
            &tracker,
            1,
            L0Counters::default(),
            RealPleCacheStats::default(),
        );
        tracker
            .commit_swap(
                &SwapDecision {
                    layer_idx: 0,
                    promote_expert: 2,
                    evict_expert: 1,
                    vram_slot: 1,
                    promote_freq: 10,
                    evict_freq: 1,
                },
                false,
            )
            .unwrap();
        tracker.record_decode_round(0, &[2], 1, 1).unwrap();
        let mut m1 = GenMetrics {
            decode_ms: 10.0,
            draft_ms: 2.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        st.record_gpu_pass(&b, 16);
        st.record_route_wait(Duration::from_millis(1));
        st.record_cpu_cold(Duration::from_millis(2));
        st.record_lm_head(Duration::from_millis(1));
        st.record_moe_step(true, true, 1, 2, 4, b.expert_bytes);
        st.record_cpu_dominance(true);
        st.record_cpu_dominance(false);
        st.record_accept_len(3);
        st.finish_into_metrics(
            &mut m1,
            &b,
            &tracker,
            L0Counters {
                h2d_bytes: 1024,
                d2h_bytes: 512,
                event_waits: 10,
                event_futex_fallbacks: 1,
                ..Default::default()
            },
            RealPleCacheStats {
                lookups: 10,
                hits: 7,
            },
            0,
            4,
            0.25,
        );
        assert_eq!(m1.decode_promotions, 1);
        assert!((m1.ddr5_gb_s - 2.0).abs() < 1e-6);
        assert!((m1.submit_gap_ms - 4.0).abs() < 1e-6);
        assert!((m1.hw.cpu_dominated_layers_pct - 50.0).abs() < 1e-6);
        assert!((m1.hw.batch_cold_dedup_ratio - 2.0).abs() < 1e-6);
        assert!((m1.hw.spin_wait_fallback_rate - 0.1).abs() < 1e-6);
        assert_eq!(m1.hw.pcie_h2d_bytes, 1024);
        assert_eq!(m1.hw.ddr5_read_bytes, 2 * b.expert_bytes + 3 * 34);
        // Request 2: 0 promotions; must report 0 (no quadratic cumulative overcount!), and 1 evicted promoted hit.
        st.begin_request(
            &tracker,
            1,
            L0Counters {
                h2d_bytes: 1024,
                d2h_bytes: 512,
                ..Default::default()
            },
            RealPleCacheStats {
                lookups: 10,
                hits: 7,
            },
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
            &tracker,
            L0Counters {
                h2d_bytes: 1024,
                d2h_bytes: 512,
                ..Default::default()
            },
            RealPleCacheStats {
                lookups: 10,
                hits: 7,
            },
            0,
            0,
            0.0,
        );
        assert_eq!(m2.decode_promotions, 0);
        assert_eq!(m2.hw.pcie_h2d_bytes, 0);
    }

    #[test]
    fn in_flight_guard_tracks_concurrent_acquire_and_drop() {
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 0);
        let g1 = super::InFlightGuard::acquire(&counter);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 1);
        let g2 = super::InFlightGuard::acquire(&counter);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 2);
        drop(g1);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 1);
        drop(g2);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 0);
    }
}
