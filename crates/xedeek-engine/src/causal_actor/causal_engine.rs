//! Unified serving actor loop (`run_serving_loop`) and generic [`ManagedCausalEngine`]
//! shared by all [`CausalTarget`] models including [`crate::CompiledRunner`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalEmbedding,
    MultimodalSpanKey, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use super::slot_pool::{
    finish_pending, BatchSlotBackend, DecodeBatchItem, PendingRequest, SlotPool,
};
use crate::causal_target::{
    fill_custom_spec, requires_full_logits, run_greedy_decode_steps, send_stream_event,
    CausalTarget, ConstrainedSampler, CustomSpecOutput, CustomSpecRunOutcome, CustomSpecRunner,
    ParityOutput, PrefixMatchProbe, PrefixRestore, SpecDecodeConfig, StructuredOutputCache,
    MAX_VERIFY_M,
};
use crate::drafters::dflash2::{DFlash2Runner, DFlash2SpecRunner};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::multimodal::required_cached_prefix_len;
use crate::telemetry::op_profiler::OpProfileReport;
use crate::EngineError;

/// RAII counter guard tracking in-flight GPU requests so `enter_idle()` skips active work.
pub(crate) struct InFlightGuard(Arc<AtomicUsize>);

impl InFlightGuard {
    pub(crate) fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

type TargetMutFn<T> = Box<dyn FnOnce(&mut T) -> Result<(), EngineError> + Send + 'static>;

enum ActorCmd<T: CausalTarget> {
    Generate {
        req: Box<GenerateRequest>,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
        reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
        guard: InFlightGuard,
    },
    EnterIdle {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ClearPrefixCache {
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    SetVocabPieces {
        vocab: Arc<Vec<Vec<u8>>>,
        encoder: Option<xedeek_runtime::sampler::CanonicalByteEncoder>,
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ForwardGreedyParity {
        prompt_ids: Vec<i32>,
        gen_steps: usize,
        reply: std_mpsc::SyncSender<Result<ParityOutput, EngineError>>,
        _guard: InFlightGuard,
    },
    ProfileDecodeOps {
        prompt_ids: Vec<i32>,
        batch_m: usize,
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
        reply: std_mpsc::SyncSender<Result<Option<OpProfileReport>, EngineError>>,
        _guard: InFlightGuard,
    },
    WithTarget {
        func: TargetMutFn<T>,
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    Shutdown,
}

/// Speculative runner attached to [`EngineState`] with its serving capabilities.
pub(crate) struct AttachedSpec<T> {
    pub(crate) runner: Box<dyn CustomSpecRunner<T>>,
    pub(crate) external_only_multi_tok: bool,
    pub(crate) sets_dflash2_flag: bool,
}

impl<T> AttachedSpec<T> {
    pub(crate) fn resumable(runner: Box<dyn CustomSpecRunner<T>>) -> Self {
        Self {
            runner,
            external_only_multi_tok: false,
            sets_dflash2_flag: true,
        }
    }

    pub(crate) fn external(runner: Box<dyn CustomSpecRunner<T>>) -> Self {
        Self {
            runner,
            external_only_multi_tok: true,
            sets_dflash2_flag: true,
        }
    }

    pub(crate) fn eagle3(runner: Box<dyn CustomSpecRunner<T>>) -> Self {
        Self {
            runner,
            external_only_multi_tok: false,
            sets_dflash2_flag: false,
        }
    }
}

struct EngineState<T: CausalTarget> {
    target: T,
    max_ctx: usize,
    spec: Option<AttachedSpec<T>>,
    structured_cache: StructuredOutputCache,
}

fn handle_actor_control<T: CausalTarget>(
    st: &mut EngineState<T>,
    cmd: ActorCmd<T>,
    is_busy: bool,
) -> bool {
    match cmd {
        ActorCmd::EnterIdle { reply } => {
            let _ = reply.send(if is_busy {
                Ok(())
            } else {
                st.target.enter_idle()
            });
            false
        }
        ActorCmd::ClearPrefixCache { reply } => {
            st.target.clear_prefix_cache();
            let _ = reply.send(Ok(()));
            false
        }
        ActorCmd::SetVocabPieces {
            vocab,
            encoder,
            reply,
        } => {
            st.structured_cache.set_vocab_with_encoder(vocab, encoder);
            let _ = reply.send(Ok(()));
            false
        }
        ActorCmd::ForwardGreedyParity {
            prompt_ids,
            gen_steps,
            reply,
            _guard: guard,
        } => {
            let res = st.handle_parity(&prompt_ids, gen_steps);
            drop(guard);
            let _ = reply.send(res);
            false
        }
        ActorCmd::ProfileDecodeOps {
            prompt_ids,
            batch_m,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard: guard,
        } => {
            let res = st
                .target
                .profile_decode_ops(
                    &prompt_ids,
                    batch_m,
                    warmup_steps,
                    measure_steps,
                    measured_d2d_bw_gb_s,
                )
                .inspect(|_| {
                    let _ = st.target.enter_idle();
                });
            drop(guard);
            let _ = reply.send(res);
            false
        }
        ActorCmd::WithTarget { func, reply } => {
            let _ = reply.send(func(&mut st.target));
            false
        }
        ActorCmd::Shutdown => true,
        ActorCmd::Generate { .. } => unreachable!("Generate routed separately"),
    }
}

fn drain_actor_cmds<T: CausalTarget>(
    rx: &std_mpsc::Receiver<ActorCmd<T>>,
    pending: &mut VecDeque<PendingRequest<InFlightGuard>>,
    deferred: &mut VecDeque<ActorCmd<T>>,
) -> bool {
    let mut shutdown = false;
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            ActorCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard,
            } => pending.push_back(PendingRequest {
                req: *req,
                tx,
                cancel,
                reply,
                guard,
            }),
            ActorCmd::Shutdown => {
                shutdown = true;
                break;
            }
            other => deferred.push_back(other),
        }
    }
    shutdown
}

fn run_single_slot_serving_loop<T: CausalTarget>(
    st: &mut EngineState<T>,
    rx: &std_mpsc::Receiver<ActorCmd<T>>,
) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            ActorCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard,
            } => {
                let res = st.execute_single_generate(&req, &tx, &cancel);
                drop(guard);
                let _ = reply.send(res);
            }
            other => {
                if handle_actor_control(st, other, false) {
                    break;
                }
            }
        }
    }
}

struct MultiSlotLoop<'a, T: CausalTarget> {
    st: EngineState<T>,
    rx: &'a std_mpsc::Receiver<ActorCmd<T>>,
    pool: SlotPool<InFlightGuard>,
    pending: VecDeque<PendingRequest<InFlightGuard>>,
    deferred: VecDeque<ActorCmd<T>>,
    shutdown: bool,
}

enum IdleWait {
    Ready,
    Continue,
    Stop,
}

impl<T: CausalTarget> MultiSlotLoop<'_, T> {
    fn wait_when_idle(&mut self) -> IdleWait {
        while let Some(ctrl) = self.deferred.pop_front() {
            if handle_actor_control(&mut self.st, ctrl, false) {
                return IdleWait::Stop;
            }
        }
        let Ok(cmd) = self.rx.recv() else {
            return IdleWait::Stop;
        };
        match cmd {
            ActorCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard,
            } => {
                self.pending.push_back(PendingRequest {
                    req: *req,
                    tx,
                    cancel,
                    reply,
                    guard,
                });
                IdleWait::Ready
            }
            other => {
                if handle_actor_control(&mut self.st, other, false) {
                    IdleWait::Stop
                } else {
                    IdleWait::Continue
                }
            }
        }
    }
}

fn run_serving_loop<T: CausalTarget>(mut st: EngineState<T>, rx: &std_mpsc::Receiver<ActorCmd<T>>) {
    if st.target.max_batch_size() <= 1 {
        run_single_slot_serving_loop(&mut st, rx);
        return;
    }

    let pool = SlotPool::new(st.target.max_batch_size())
        .with_idle_prefill_chunk_m(st.target.idle_prefill_chunk_m());
    let mut lp = MultiSlotLoop {
        st,
        rx,
        pool,
        pending: VecDeque::new(),
        deferred: VecDeque::new(),
        shutdown: false,
    };

    while !lp.shutdown {
        if lp.pool.active_count() == 0 && lp.pending.is_empty() {
            match lp.wait_when_idle() {
                IdleWait::Ready => {}
                IdleWait::Continue => continue,
                IdleWait::Stop => break,
            }
        }

        if drain_actor_cmds(lp.rx, &mut lp.pending, &mut lp.deferred) {
            break;
        }

        lp.pool.reap_cancelled(&mut lp.st);
        lp.pool.admit_from_pending(&mut lp.st, &mut lp.pending);

        if lp.pool.active_count() > 0 {
            let _batch = lp.pool.step_once(&mut lp.st);
            lp.st.target.on_batch_step_done();
        } else if let Some(item) = lp.pending.pop_front() {
            let res = if item.requires_exclusive_slot()
                || lp.st.prefers_exclusive_single_request(&item.req, 1)
            {
                lp.st
                    .execute_single_generate(&item.req, &item.tx, &item.cancel)
            } else {
                Err(
                    EngineError::InvalidKvPlan("prompt exceeds shared KV page pool")
                        .into_server_error(),
                )
            };
            finish_pending(item, res);
        }
    }
    lp.pool.cancel_all(&mut lp.st);
    for item in lp.pending {
        finish_pending(
            item,
            Ok(GenMetrics {
                cancelled: true,
                ..Default::default()
            }),
        );
    }
}

fn restore_prefix_or_reset<T: CausalTarget>(
    target: &mut T,
    slot: Option<usize>,
    prompt_ids: &[i32],
    multimodal_spans: &[MultimodalSpanKey],
    need_logits: bool,
    allow_l1: bool,
) -> Result<PrefixRestore, EngineError> {
    let max_restore = if need_logits {
        prompt_ids.len().saturating_sub(1)
    } else {
        prompt_ids.len()
    };
    let restore = target.try_restore_prefix_slot_with_spans(
        slot.unwrap_or(0),
        prompt_ids,
        multimodal_spans,
        max_restore,
        need_logits,
        allow_l1,
    )?;
    if restore.cached_tokens == 0 && target.prefix_cache_probe().is_none() {
        match slot {
            Some(s) => target.reset_slot(s)?,
            None => target.reset_state()?,
        }
    }
    Ok(restore)
}

fn prefill_standard_sequence<T: CausalTarget>(
    target: &mut T,
    mut mm_inputs: Vec<MultimodalEmbedding>,
    mm_spans: &[MultimodalSpanKey],
    req: &GenerateRequest,
    max_gen: usize,
    greedy: bool,
    metrics: &mut GenMetrics,
) -> Result<(i32, Option<Vec<f32>>, bool), EngineError> {
    let t_pre = Instant::now();
    let restore = restore_prefix_or_reset(target, None, &req.prompt_ids, mm_spans, !greedy, true)?;
    let required = required_cached_prefix_len(&mm_inputs);
    if required > restore.cached_tokens {
        return Err(EngineError::MultimodalPrefixEvicted {
            required,
            actual: restore.cached_tokens,
        });
    }
    if !mm_inputs.is_empty() {
        target.set_multimodal_inputs_slot(
            0,
            req.prompt_ids.len(),
            max_gen,
            std::mem::take(&mut mm_inputs),
        )?;
    }
    (
        metrics.cache_tier,
        metrics.cached_tokens,
        metrics.prefix_restore_ms,
    ) = (
        restore.cache_tier,
        restore.cached_tokens as i32,
        restore.restore_ms,
    );
    let (argmax_tok, logits_opt, ran_prefill) = if restore.cached_tokens == req.prompt_ids.len() {
        (restore.exact_next_token.unwrap_or(0), None, false)
    } else {
        let mut off = restore.cached_tokens;
        let cps = target
            .prefill_checkpoints(&req.prompt_ids, off, mm_spans, &req.cache_plan)
            .unwrap_or_else(|| {
                crate::kv::build_checkpoints(req.prompt_ids.len(), off, 0, &req.cache_plan)
            });
        for cp in cps {
            target.prefill(&req.prompt_ids[off..cp], off, false, false)?;
            let _ = target.save_prefix_checkpoint_slot_with_spans(
                0,
                &req.prompt_ids[..cp],
                mm_spans,
                None,
                &req.cache_plan,
            );
            off = cp;
        }
        let (tok, logits) =
            target.prefill(&req.prompt_ids[off..], off, req.max_tokens > 0, !greedy)?;
        (tok, logits, true)
    };
    metrics.prefill_ms = if ran_prefill {
        t_pre.elapsed().as_secs_f64() * 1000.0
    } else {
        restore.restore_ms
    };
    target.on_prefill_done(
        restore.cached_tokens,
        req.prompt_ids.len().saturating_sub(restore.cached_tokens),
    );
    Ok((argmax_tok, logits_opt, ran_prefill))
}

fn ingest_standard_forced_span<T: CausalTarget>(
    target: &mut T,
    sampler: &mut ConstrainedSampler,
    ingest: &[i32],
    pos_start: usize,
    recent: &[i32],
    next_argmax: &mut Option<i32>,
) -> Result<i32, EngineError> {
    let chunk_cap = target.max_prefill_chunk_m().max(1);
    let mut off = 0usize;
    while off < ingest.len() {
        let end = (off + chunk_cap).min(ingest.len());
        let chunk = &ingest[off..end];
        let is_last = end == ingest.len();
        let pos = pos_start + off;
        if !is_last {
            target.prefill_chunk_slot(0, chunk, pos, false, false)?;
            off = end;
            continue;
        }
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        if target.prefill_chunk_slot_masked_topk64(
            0,
            chunk,
            pos,
            &mut |dst| sampler.prepare_bitmask_row(dst),
            &mut vals,
            &mut ids,
        )? {
            *next_argmax = None;
            return Ok(sampler.sample_from_masked_topk(&vals, &ids, recent));
        }
        let (raw_argmax, next_logits) = target.prefill_chunk_slot(0, chunk, pos, true, true)?;
        *next_argmax = Some(raw_argmax);
        return Ok(match next_logits {
            Some(mut logits) => sampler.sample_with_logprob(&mut logits, recent).0,
            None => raw_argmax,
        });
    }
    unreachable!("ingest_standard_forced_span requires non-empty ingest")
}

enum StandardJumpOutcome {
    None,
    Stepped,
    Done,
}

#[expect(
    clippy::too_many_arguments,
    reason = "standalone jump-forward helper sharing standard decode loop state"
)]
fn try_run_standard_jump_forward<T: CausalTarget>(
    target: &mut T,
    sampler: &mut ConstrainedSampler,
    req: &GenerateRequest,
    max_gen: usize,
    max_ctx: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
    recent: &mut Vec<i32>,
    cur_tok: &mut i32,
    pos: &mut usize,
    hit_eos: &mut bool,
    next_argmax: &mut Option<i32>,
) -> Result<StandardJumpOutcome, EngineError> {
    let rem_gen = max_gen - metrics.generated.len();
    let rem_ctx = max_ctx - *pos;
    let (Some(mask), _) = sampler.flush_mask_mut() else {
        return Ok(StandardJumpOutcome::None);
    };
    let (forced, terminated) = crate::spec_driver::harvest_forced_tokens(
        mask,
        rem_gen,
        rem_ctx,
        req.stop_tokens(),
        req.has_eos(),
    );
    if forced.is_empty() {
        return Ok(StandardJumpOutcome::None);
    }
    metrics.generated.extend_from_slice(&forced);
    recent.extend_from_slice(&forced);
    if !send_stream_event(tx, TokenBatch::from_tokens(forced.clone()), cancel) {
        metrics.cancelled = true;
        return Ok(StandardJumpOutcome::Done);
    }
    if terminated || cancel.is_cancelled() {
        metrics.cancelled = cancel.is_cancelled();
        return Ok(StandardJumpOutcome::Done);
    }
    let mut ingest = Vec::with_capacity(1 + forced.len());
    ingest.push(*cur_tok);
    ingest.extend_from_slice(&forced);
    let next_tok =
        ingest_standard_forced_span(target, sampler, &ingest, *pos, recent, next_argmax)?;
    metrics.generated.push(next_tok);
    recent.push(next_tok);
    if !send_stream_event(tx, ConstrainedSampler::single_batch(next_tok, None), cancel) {
        metrics.cancelled = true;
        return Ok(StandardJumpOutcome::Done);
    }
    target.on_step_emitted();
    *cur_tok = next_tok;
    *pos += ingest.len();
    *hit_eos = req.is_eos_token(*cur_tok) || (!req.has_eos() && sampler.is_grammar_complete());
    Ok(StandardJumpOutcome::Stepped)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-token decode helper sharing standard decode loop state"
)]
fn decode_one_standard_step<T: CausalTarget>(
    target: &mut T,
    sampler: &mut ConstrainedSampler,
    cur_tok: i32,
    pos: usize,
    use_masked_topk: bool,
    greedy: bool,
    recent: &[i32],
    next_argmax: &mut Option<i32>,
) -> Result<(i32, Option<xedeek_runtime::api::TokenLogprob>), EngineError> {
    if use_masked_topk {
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        if target.decode_one_masked_topk64(
            cur_tok,
            pos,
            &mut |dst| sampler.prepare_bitmask_row(dst),
            &mut vals,
            &mut ids,
        )? {
            *next_argmax = None;
            return Ok((sampler.sample_from_masked_topk(&vals, &ids, recent), None));
        }
        let (raw_argmax, next_logits) = target.decode_one(cur_tok, pos, true)?;
        *next_argmax = Some(raw_argmax);
        return Ok(match next_logits {
            Some(mut logits) => sampler.sample_with_logprob(&mut logits, recent),
            None => (raw_argmax, None),
        });
    }
    let (raw_argmax, next_logits) = target.decode_one(cur_tok, pos, !greedy)?;
    *next_argmax = Some(raw_argmax);
    Ok(match (!greedy, next_logits) {
        (true, Some(mut logits)) => sampler.sample_with_logprob(&mut logits, recent),
        _ => (raw_argmax, None),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-sequence standard decode pipeline"
)]
fn run_standard_decode<T: CausalTarget>(
    target: &mut T,
    structured_cache: &mut StructuredOutputCache,
    mm_inputs: Vec<MultimodalEmbedding>,
    mm_spans: &[MultimodalSpanKey],
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let greedy = req.sampling.is_pure_greedy();
    let (argmax_tok, logits_opt, ran_prefill) =
        prefill_standard_sequence(target, mm_inputs, mm_spans, req, max_gen, greedy, metrics)?;
    let (mut sampler, mut recent) = (
        ConstrainedSampler::from_cache(req.sampling.clone(), structured_cache, req.eos_id)?,
        req.prompt_ids.clone(),
    );
    let use_masked_topk = !greedy && !requires_full_logits(&req.sampling) && sampler.has_mask();
    let max_ctx = target.max_ctx();

    let t_dec = Instant::now();
    let mut next_argmax = None;
    if max_gen > 0 && !cancel.is_cancelled() {
        next_argmax = (!use_masked_topk).then_some(argmax_tok);
        let (mut cur_tok, first_lp) = match (!greedy, logits_opt) {
            (true, Some(mut logits)) => sampler.sample_with_logprob(&mut logits, &recent),
            _ => (argmax_tok, None),
        };
        metrics.generated.push(cur_tok);
        recent.push(cur_tok);
        if !send_stream_event(
            tx,
            ConstrainedSampler::single_batch(cur_tok, first_lp),
            cancel,
        ) {
            metrics.cancelled = true;
        }
        target.on_first_token();
        if ran_prefill {
            let _ = target.save_prefix_checkpoint_slot_with_spans(
                0,
                &req.prompt_ids,
                mm_spans,
                Some(argmax_tok),
                &req.cache_plan,
            );
        }
        let (mut pos, mut hit_eos) = (
            req.prompt_ids.len(),
            req.is_eos_token(cur_tok) || (!req.has_eos() && sampler.is_grammar_complete()),
        );
        while !hit_eos && !metrics.cancelled && metrics.generated.len() < max_gen && pos < max_ctx {
            if cancel.is_cancelled() {
                metrics.cancelled = true;
                break;
            }
            if use_masked_topk {
                match try_run_standard_jump_forward(
                    target,
                    &mut sampler,
                    req,
                    max_gen,
                    max_ctx,
                    tx,
                    cancel,
                    metrics,
                    &mut recent,
                    &mut cur_tok,
                    &mut pos,
                    &mut hit_eos,
                    &mut next_argmax,
                )? {
                    StandardJumpOutcome::None => {}
                    StandardJumpOutcome::Stepped => continue,
                    StandardJumpOutcome::Done => break,
                }
            }
            let (next_tok, next_lp) = decode_one_standard_step(
                target,
                &mut sampler,
                cur_tok,
                pos,
                use_masked_topk,
                greedy,
                &recent,
                &mut next_argmax,
            )?;
            metrics.generated.push(next_tok);
            recent.push(next_tok);
            if !send_stream_event(
                tx,
                ConstrainedSampler::single_batch(next_tok, next_lp),
                cancel,
            ) {
                metrics.cancelled = true;
                break;
            }
            target.on_step_emitted();
            cur_tok = next_tok;
            pos += 1;
            hit_eos =
                req.is_eos_token(cur_tok) || (!req.has_eos() && sampler.is_grammar_complete());
        }
    } else if cancel.is_cancelled() {
        metrics.cancelled = true;
    }
    metrics.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    metrics.tok_s = crate::compute_decode_tok_s(metrics.generated.len(), metrics.decode_ms);
    target.record_l1_resident(&req.prompt_ids, mm_spans, &metrics.generated, next_argmax);
    target.record_recent_prompt(&req.prompt_ids, mm_spans);
    Ok(())
}

impl<T: CausalTarget> BatchSlotBackend for EngineState<T> {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn max_prefill_chunk_m(&self) -> usize {
        self.target.max_prefill_chunk_m()
    }
    fn save_mid_prefill_checkpoints(&self) -> bool {
        self.target.save_mid_prefill_checkpoints()
    }
    fn prefers_exclusive_single_request(&self, req: &GenerateRequest, queue_len: usize) -> bool {
        let constrained = req.sampling.response_format.is_constrained();
        let full_logits = requires_full_logits(&req.sampling);
        queue_len == 1
            && req.multimodal_inputs.is_empty()
            && (self.spec.as_ref().is_some_and(|s| {
                !constrained || (!full_logits && s.runner.supports_structured_output())
            }) || (self.target.has_custom_speculative()
                && (!constrained
                    || (!full_logits && self.target.supports_constrained_custom_speculative()))))
    }
    fn create_structured_mask(
        &mut self,
        mode: &xedeek_runtime::sampler::ResponseFormatMode,
        eos_id: i32,
    ) -> Result<Option<xedeek_runtime::sampler::StructuredOutputMask>, EngineError> {
        self.structured_cache.create_mask(mode, eos_id)
    }
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.target.can_fit_slot(slot, total_tokens)
    }
    fn can_fit_request_slot(
        &self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
    ) -> bool {
        self.target
            .can_fit_request_slot(slot, prompt_ids, multimodal_spans)
    }
    fn align_radix_checkpoint(&self, cp: usize, prompt_len: usize) -> usize {
        self.target.align_radix_checkpoint(cp, prompt_len)
    }
    fn try_share_radix_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.target
            .try_share_radix_prefix_slot(slot, prompt_ids, multimodal_spans, need_logits)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.target.reset_slot(slot)
    }
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        restore_prefix_or_reset(
            &mut self.target,
            Some(slot),
            prompt_ids,
            multimodal_spans,
            need_logits,
            allow_l1,
        )
    }
    fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        self.target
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
        self.target.save_prefix_checkpoint_slot_with_spans(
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
        self.target
            .prefill_chunk_slot(slot, toks, pos_start, compute_logits, want_logits)
    }
    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        self.target.prefill_chunk_slot_masked_topk64(
            slot,
            toks,
            pos_start,
            prepare_mask,
            out_topk_vals,
            out_topk_ids,
        )
    }
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.decode_batch_slots_masked(inputs, &mut |_| None, out_topk_vals, out_topk_ids)
    }
    fn decode_batch_slots_masked(
        &mut self,
        inputs: &[DecodeBatchItem],
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let mut slots = [0usize; MAX_VERIFY_M];
        let mut toks = [0i32; MAX_VERIFY_M];
        let mut positions = [0usize; MAX_VERIFY_M];
        let b = inputs.len().min(MAX_VERIFY_M);
        for (i, inp) in inputs.iter().take(b).enumerate() {
            slots[i] = inp.slot_id;
            toks[i] = inp.tok_id;
            positions[i] = inp.pos;
        }
        self.target.decode_batch_topk64_masked(
            &slots[..b],
            &toks[..b],
            &positions[..b],
            prepare_mask,
            &mut out_topk_vals[..b * LM_VERIFY_TOPK],
            &mut out_topk_ids[..b * LM_VERIFY_TOPK],
        )
    }
    fn decode_single_slot_greedy(&mut self, inp: DecodeBatchItem) -> Result<i32, EngineError> {
        if let Some(tok) =
            self.target
                .decode_single_slot_greedy(inp.slot_id, inp.tok_id, inp.pos)?
        {
            return Ok(tok);
        }
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        self.decode_batch_slots(&[inp], &mut vals, &mut ids)?;
        Ok(ids[0])
    }
    fn record_recent_prompt(&mut self, prompt_ids: &[i32], multimodal_spans: &[MultimodalSpanKey]) {
        self.target
            .record_recent_prompt(prompt_ids, multimodal_spans);
    }
    fn invalidate_l1(&mut self) {
        self.target.invalidate_l1();
    }
    fn begin_slot_metrics(&mut self, slot: usize) {
        self.target.begin_slot_metrics(slot);
    }
    fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
        self.target
            .mark_slot_first_token(slot, cached_tokens, new_tokens);
    }
    fn mark_slot_step_emitted(&mut self, slot: usize) {
        self.target.mark_slot_step_emitted(slot);
    }
    fn finish_slot_metrics(
        &mut self,
        slot: usize,
        metrics: &mut GenMetrics,
        prompt_new_tokens: usize,
    ) {
        self.target
            .finish_slot_metrics(slot, metrics, prompt_new_tokens);
    }
    fn discard_slot_metrics(&mut self, slot: usize) {
        self.target.discard_slot_metrics(slot);
    }
}

impl<T: CausalTarget> EngineState<T> {
    fn handle_parity(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        self.target.reset_state()?;
        let t_pre = Instant::now();
        let (first_tok, logits_opt) = self.target.prefill(prompt_ids, 0, true, true)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let (generated_ids, decode_ms) =
            run_greedy_decode_steps(prompt_ids.len(), first_tok, gen_steps, |tok, pos| {
                Ok(self.target.decode_one(tok, pos, false)?.0)
            })?;
        let _ = self.target.enter_idle();
        Ok(ParityOutput {
            prefill_last_logits: logits_opt.unwrap_or_default(),
            generated_ids,
            prefill_ms,
            decode_ms,
        })
    }

    fn finish_spec_metrics(&mut self, out: CustomSpecOutput, prompt_len: usize) -> GenMetrics {
        let mut metrics = GenMetrics::default();
        fill_custom_spec(&mut metrics, out);
        self.target.finish_request_metrics(&mut metrics, prompt_len);
        metrics
    }

    fn execute_single_generate(
        &mut self,
        req: &GenerateRequest,
        tx: &mpsc::Sender<TokenBatch>,
        cancel: &CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let max_gen = req
            .max_tokens
            .min(self.max_ctx.saturating_sub(req.prompt_ids.len()));
        let mut metrics = GenMetrics::default();
        if max_gen == 0 || cancel.is_cancelled() || tx.is_closed() {
            metrics.cancelled = cancel.is_cancelled() || tx.is_closed();
            return Ok(metrics);
        }
        self.target.begin_request_metrics();
        let is_multimodal = !req.multimodal_inputs.is_empty();
        let full_logits = requires_full_logits(&req.sampling);
        let constrained = req.sampling.response_format.is_constrained();
        if !is_multimodal {
            let mut cb = |batch: &[i32]| {
                send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel)
            };
            if let Some(spec) = self.spec.as_mut().filter(|s| {
                (!constrained || (!full_logits && s.runner.supports_structured_output()))
                    && (!s.external_only_multi_tok || (!full_logits && max_gen > 1))
            }) {
                let mask = if constrained {
                    self.structured_cache
                        .create_mask(&req.sampling.response_format, req.eos_id)
                        .map_err(EngineError::into_server_error)?
                } else {
                    None
                };
                if let CustomSpecRunOutcome::Finished(out) = spec
                    .runner
                    .run_interruptible_constrained(
                        &mut self.target,
                        req,
                        max_gen,
                        mask,
                        &mut cb,
                        &mut || false,
                    )
                    .map_err(EngineError::into_server_error)?
                {
                    return Ok(self.finish_spec_metrics(out, req.prompt_ids.len()));
                }
            }
            if !full_logits
                && self.target.has_custom_speculative()
                && (!constrained || self.target.supports_constrained_custom_speculative())
            {
                let mask = if constrained {
                    self.structured_cache
                        .create_mask(&req.sampling.response_format, req.eos_id)
                        .map_err(EngineError::into_server_error)?
                } else {
                    None
                };
                if let Some(out) = self
                    .target
                    .generate_custom_speculative_constrained(req, max_gen, mask, &mut cb)
                    .map_err(EngineError::into_server_error)?
                {
                    return Ok(self.finish_spec_metrics(out, req.prompt_ids.len()));
                }
            }
        }
        let mut mm_inputs = req.multimodal_inputs.clone();
        mm_inputs.sort_by_key(|m| m.token_offset);
        let mm_spans: Vec<MultimodalSpanKey> = mm_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        let run_res = run_standard_decode(
            &mut self.target,
            &mut self.structured_cache,
            mm_inputs,
            &mm_spans,
            req,
            max_gen,
            tx,
            cancel,
            &mut metrics,
        )
        .map_err(EngineError::into_server_error);
        if is_multimodal {
            let _ = self.target.set_multimodal_inputs_slot(0, 0, 0, Vec::new());
        }
        run_res?;
        self.target
            .finish_request_metrics(&mut metrics, req.prompt_ids.len());
        Ok(metrics)
    }
}

/// Generic thread-safe wrapper implementing [`InferenceEngine`] and idle control for any [`CausalTarget`].
///
/// Owns `T` and any attached speculative runner on a dedicated immortal `xedeek-gpu` OS thread.
pub struct ManagedCausalEngine<T: CausalTarget> {
    tx: Mutex<Option<std_mpsc::Sender<ActorCmd<T>>>>,
    worker: Option<JoinHandle<()>>,
    in_flight: Arc<AtomicUsize>,
    info: ModelRuntimeInfo,
    load_ms: f64,
    probe: Option<Arc<dyn PrefixMatchProbe>>,
}

impl<T: CausalTarget> Drop for ManagedCausalEngine<T> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(ActorCmd::Shutdown);
            }
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl<T: CausalTarget> ManagedCausalEngine<T> {
    /// Spawns the immortal `xedeek-gpu` thread and initializes `T` (plus optional attached spec runner)
    /// directly ON that thread so Level Zero TLS handles never cross thread lifetimes.
    pub(crate) fn spawn_with_init(
        init_fn: impl FnOnce() -> Result<(T, Option<AttachedSpec<T>>), EngineError> + Send + 'static,
    ) -> Result<Self, EngineError> {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<ActorCmd<T>>();
        let (init_tx, init_rx) = std_mpsc::sync_channel::<
            Result<(ModelRuntimeInfo, f64, Option<Arc<dyn PrefixMatchProbe>>), EngineError>,
        >(1);
        let worker = std::thread::Builder::new()
            .name("xedeek-gpu".into())
            .spawn(move || match init_fn() {
                Ok((target, spec)) => {
                    let probe = target.prefix_cache_probe();
                    let (mut info, load_ms) = (target.runtime_info(), target.load_ms());
                    if let Some(sp) = spec.as_ref() {
                        if sp.sets_dflash2_flag {
                            info.dflash2_enabled = true;
                        }
                        info.vram_used_bytes =
                            info.vram_used_bytes.saturating_add(sp.runner.vram_bytes());
                    }
                    let max_ctx = info.max_ctx.max(0) as usize;
                    if init_tx.send(Ok((info, load_ms, probe))).is_ok() {
                        run_serving_loop(
                            EngineState {
                                target,
                                max_ctx,
                                spec,
                                structured_cache: StructuredOutputCache::new(),
                            },
                            &cmd_rx,
                        );
                    }
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                }
            })
            .map_err(|e| EngineError::Runtime(format!("failed to spawn xedeek-gpu thread: {e}")))?;
        match init_rx.recv() {
            Ok(Ok((info, load_ms, probe))) => Ok(Self {
                tx: Mutex::new(Some(cmd_tx)),
                worker: Some(worker),
                in_flight: Arc::new(AtomicUsize::new(0)),
                info,
                load_ms,
                probe,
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

    fn send_cmd(&self, cmd: ActorCmd<T>) -> Result<(), EngineError> {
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
        make_cmd: impl FnOnce(std_mpsc::SyncSender<Result<R, EngineError>>) -> ActorCmd<T>,
    ) -> Result<R, EngineError> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.send_cmd(make_cmd(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::Runtime("xedeek-gpu worker exited".into()))?
    }

    /// Wraps `target` without a shared `DFlash2Runner`, returning an error if the
    /// dedicated `xedeek-gpu` OS worker thread cannot be spawned.
    pub fn try_new(target: T) -> Result<Self, EngineError> {
        Self::spawn_with_init(move || Ok((target, None)))
    }

    /// Wraps `target` without a shared `DFlash2Runner`.
    ///
    /// # Panics
    ///
    /// Panics if the operating system fails to spawn the dedicated `xedeek-gpu` worker thread.
    /// Use [`ManagedCausalEngine::try_new`] to handle thread spawn errors fallibly.
    pub fn new(target: T) -> Self {
        Self::try_new(target).expect("failed to spawn xedeek-gpu thread")
    }

    /// Wraps `target` paired with a shared `DFlash2Runner`.
    pub fn with_dflash2(
        mut target: T,
        dflash2: DFlash2Runner,
        cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        let runner = DFlash2SpecRunner::new_for_target(&mut target, dflash2, cfg)?;
        Self::spawn_with_init(move || Ok((target, Some(AttachedSpec::external(Box::new(runner))))))
    }

    /// Returns cold model load duration in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Synchronizes and tears down Level Zero immediate lists so the GPU can enter RC6/gt-c0 idle.
    pub fn enter_idle(&self) -> Result<(), EngineError> {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return Ok(());
        }
        self.rpc(|reply| ActorCmd::EnterIdle { reply })
    }

    /// Clears target-owned prefix caches.
    pub fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| ActorCmd::ClearPrefixCache { reply })
    }

    /// Attaches per-token decoded UTF-8/byte vocabulary pieces used by `response_format: json_object`.
    pub fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.set_structured_vocab(vocab, None)
    }

    /// Attaches per-token vocabulary pieces and an optional canonical UTF-8 BPE encoder enabling
    /// multi-token `llguidance` fast-forward jump-forward decoding.
    pub fn set_structured_vocab(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
        encoder: Option<xedeek_runtime::sampler::CanonicalByteEncoder>,
    ) -> Result<(), EngineError> {
        self.rpc(|reply| ActorCmd::SetVocabPieces {
            vocab,
            encoder,
            reply,
        })
    }

    /// Runs `f` with exclusive mutable access to the underlying `CausalTarget`.
    pub fn with_target_mut<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> Result<R, EngineError> + Send + 'static,
    ) -> Result<R, EngineError> {
        let (val_tx, val_rx) = std_mpsc::sync_channel(1);
        self.rpc(|reply| ActorCmd::WithTarget {
            func: Box::new(move |t| {
                let res = f(t)?;
                let _ = val_tx.send(res);
                Ok(())
            }),
            reply,
        })?;
        val_rx
            .recv()
            .map_err(|_| EngineError::Runtime("with_target_mut reply dropped".into()))
    }

    /// Runs a clean reset -> prefill -> greedy decode loop for parity verification.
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
        let (guard, ids) = (InFlightGuard::acquire(&self.in_flight), prompt_ids.to_vec());
        self.rpc(|reply| ActorCmd::ForwardGreedyParity {
            prompt_ids: ids,
            gen_steps,
            reply,
            _guard: guard,
        })
    }

    /// Runs a calibrated per-op GPU hardware timestamp waterfall across warm `M=1` decode
    /// (`batch_m == 1`) or `M=2..=8` speculative verify (`batch_m > 1`) steps.
    pub fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        batch_m: usize,
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        if !(1..=MAX_VERIFY_M).contains(&batch_m) {
            return Err(EngineError::InvalidInput(format!(
                "batch_m must be in 1..={MAX_VERIFY_M}, got {batch_m}"
            )));
        }
        let (guard, ids) = (InFlightGuard::acquire(&self.in_flight), prompt_ids.to_vec());
        self.rpc(|reply| ActorCmd::ProfileDecodeOps {
            prompt_ids: ids,
            batch_m,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard: guard,
        })
    }
    fn generate_async(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: &CancellationToken,
    ) -> Result<
        (
            oneshot::Receiver<Result<GenMetrics, InferenceError>>,
            CancellationToken,
        ),
        InferenceError,
    > {
        if req.prompt_ids.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let max_ctx = self.info.max_ctx.max(0) as usize;
        if req.prompt_ids.len() >= max_ctx {
            return Err(InferenceError::InvalidRequest(format!(
                "prompt length {} exceeds max_ctx {max_ctx}",
                req.prompt_ids.len()
            )));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        let guard = InFlightGuard::acquire(&self.in_flight);
        let stream = cancel.child_token();
        self.send_cmd(ActorCmd::Generate {
            req: Box::new(req),
            tx,
            cancel: stream.clone(),
            reply: reply_tx,
            guard,
        })
        .map_err(|e| InferenceError::Execution(e.to_string()))?;
        Ok((reply_rx, stream))
    }

    fn runtime_info_cloned(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }

    fn match_prefix_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        self.probe.as_deref().map_or(0, |p| {
            p.match_len(prompt_ids, multimodal_spans, need_logits)
        })
    }
}

#[async_trait]
impl<T: CausalTarget> InferenceEngine for ManagedCausalEngine<T> {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.runtime_info_cloned()
    }

    fn is_prewarm_complete(&self) -> bool {
        xedeek_sys::is_prewarm_complete()
    }

    async fn prefix_cache_match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        self.match_prefix_len(prompt_ids, multimodal_spans, need_logits)
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let (reply_rx, stream) = self.generate_async(req, tx, &cancel)?;
        let metrics = reply_rx
            .await
            .map_err(|_| InferenceError::Execution("xedeek-gpu worker exited".into()))??;
        if stream.is_cancelled() && !cancel.is_cancelled() {
            return Err(InferenceError::Execution(
                "token stream capacity exceeded".into(),
            ));
        }
        Ok(metrics)
    }
}
