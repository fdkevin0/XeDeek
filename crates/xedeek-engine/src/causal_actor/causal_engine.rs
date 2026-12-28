//! Unified serving actor (`ServingActor`, `run_serving_loop`) plus generic [`ManagedCausalEngine`]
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
    finish_pending, BatchSlotBackend, DecodeBatchItem, LoneSlot0SpecResume, PendingRequest,
    SlotPool, CB_PREFILL_CHUNK_M,
};
use super::{run_dflash2_spec, run_dflash2_spec_interruptible, DFlashSpecState, SpecReqCtx};
use crate::causal_target::{
    fill_custom_spec, requires_full_logits, run_greedy_decode_steps, send_stream_event,
    CausalTarget, ConstrainedSampler, CustomSpecOutput, CustomSpecRunOutcome, CustomSpecRunner,
    ParityOutput, PrefixMatchProbe, PrefixRestore, SpecDecodeConfig, StructuredOutputCache,
    MAX_VERIFY_M,
};
use crate::drafters::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::multimodal::required_cached_prefix_len;
use crate::spec_driver::SpecContinuation;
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

/// Unified command envelope processed by [`run_serving_loop`] on the immortal `xedeek-gpu` thread.
pub(crate) enum ActorCmd<Ctrl> {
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
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
        reply: std_mpsc::SyncSender<Result<Option<OpProfileReport>, EngineError>>,
        _guard: InFlightGuard,
    },
    Custom(Ctrl),
    Shutdown,
}

/// Outcome of an interruptible `B == 1` speculative decode attempt inside [`run_serving_loop`].
pub(crate) enum B1SpecOutcome {
    Finished(Box<GenMetrics>),
    Yielded(Box<SpecContinuation>),
    FallbackToPool,
}

/// Backend contract implemented by `EngineState<T>` and `FlashNextRunner`'s `RunnerState`
/// to run on the single unified `xedeek-gpu` actor loop.
pub(crate) trait ServingActorBackend: BatchSlotBackend {
    type Ctrl: Send + 'static;

    fn max_batch_size(&self) -> usize;
    fn idle_prefill_chunk_m(&self) -> usize {
        CB_PREFILL_CHUNK_M
    }
    fn supports_b1_spec(&self) -> bool {
        false
    }
    fn supports_slot0_spec_resume(&self) -> bool {
        false
    }
    fn handle_enter_idle(&mut self) -> Result<(), EngineError>;
    fn handle_clear_prefix_cache(&mut self);
    fn handle_set_vocab_pieces(&mut self, vocab: Arc<Vec<Vec<u8>>>);
    fn handle_parity(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError>;
    fn handle_profile_decode_ops(
        &mut self,
        _prompt_ids: &[i32],
        _warmup_steps: usize,
        _measure_steps: usize,
        _measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        Ok(None)
    }
    fn handle_custom(&mut self, ctrl: Self::Ctrl);
    fn execute_single_generate(
        &mut self,
        req: &GenerateRequest,
        tx: &mpsc::Sender<TokenBatch>,
        cancel: &CancellationToken,
    ) -> Result<GenMetrics, InferenceError>;
    fn run_b1_spec_interruptible(
        &mut self,
        _item: &PendingRequest<InFlightGuard>,
        _max_gen: usize,
        _should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<B1SpecOutcome, EngineError> {
        Ok(B1SpecOutcome::FallbackToPool)
    }
    fn resume_lone_slot0_spec(
        &mut self,
        _resume: LoneSlot0SpecResume<InFlightGuard>,
        _should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<(PendingRequest<InFlightGuard>, usize, SpecContinuation)>, EngineError> {
        Ok(None)
    }
    fn on_batch_step_done(&mut self) {}
}

/// Shared handle owning an immortal `xedeek-gpu` OS worker thread and its typed [`ActorCmd`] queue.
pub(crate) struct ServingActor<Ctrl: Send + 'static> {
    tx: Mutex<Option<std_mpsc::Sender<ActorCmd<Ctrl>>>>,
    worker: Option<JoinHandle<()>>,
    in_flight: Arc<AtomicUsize>,
    info: ModelRuntimeInfo,
    load_ms: f64,
}

impl<Ctrl: Send + 'static> Drop for ServingActor<Ctrl> {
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

impl<Ctrl: Send + 'static> ServingActor<Ctrl> {
    pub(crate) fn spawn<B: ServingActorBackend<Ctrl = Ctrl> + Send + 'static>(
        state: B,
        info: ModelRuntimeInfo,
        load_ms: f64,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_init(move || Ok((state, info, load_ms)))
    }

    /// Spawns `xedeek-gpu`, initializes backend state ON that thread (binding Level Zero TLS/handles
    /// to the immortal worker), and enters [`run_serving_loop`].
    pub(crate) fn spawn_with_init<B: ServingActorBackend<Ctrl = Ctrl>>(
        init_fn: impl FnOnce() -> Result<(B, ModelRuntimeInfo, f64), EngineError> + Send + 'static,
    ) -> Result<Self, EngineError> {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<ActorCmd<Ctrl>>();
        let (init_tx, init_rx) =
            std_mpsc::sync_channel::<Result<(ModelRuntimeInfo, f64), EngineError>>(1);
        let worker = std::thread::Builder::new()
            .name("xedeek-gpu".into())
            .spawn(move || match init_fn() {
                Ok((st, info, load_ms)) => {
                    if init_tx.send(Ok((info, load_ms))).is_ok() {
                        run_serving_loop(st, &cmd_rx);
                    }
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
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

    fn send_cmd(&self, cmd: ActorCmd<Ctrl>) -> Result<(), EngineError> {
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
        make_cmd: impl FnOnce(std_mpsc::SyncSender<Result<R, EngineError>>) -> ActorCmd<Ctrl>,
    ) -> Result<R, EngineError> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.send_cmd(make_cmd(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::Runtime("xedeek-gpu worker exited".into()))?
    }

    pub(crate) fn custom_rpc<R>(
        &self,
        make_ctrl: impl FnOnce(std_mpsc::SyncSender<Result<R, EngineError>>) -> Ctrl,
    ) -> Result<R, EngineError> {
        self.rpc(|reply| ActorCmd::Custom(make_ctrl(reply)))
    }

    pub(crate) fn acquire_in_flight(&self) -> InFlightGuard {
        InFlightGuard::acquire(&self.in_flight)
    }

    pub(crate) const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }

    pub(crate) fn enter_idle(&self) -> Result<(), EngineError> {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return Ok(());
        }
        self.rpc(|reply| ActorCmd::EnterIdle { reply })
    }

    pub(crate) fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| ActorCmd::ClearPrefixCache { reply })
    }

    pub(crate) fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.rpc(|reply| ActorCmd::SetVocabPieces { vocab, reply })
    }

    pub(crate) fn forward_greedy_parity(
        &self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let guard = self.acquire_in_flight();
        let ids = prompt_ids.to_vec();
        self.rpc(|reply| ActorCmd::ForwardGreedyParity {
            prompt_ids: ids,
            gen_steps,
            reply,
            _guard: guard,
        })
    }

    pub(crate) fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        let guard = self.acquire_in_flight();
        let ids = prompt_ids.to_vec();
        self.rpc(|reply| ActorCmd::ProfileDecodeOps {
            prompt_ids: ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard: guard,
        })
    }

    pub(crate) async fn generate(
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
                "prompt length {} exceeds max_ctx {max_ctx}",
                req.prompt_ids.len()
            )));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        let guard = self.acquire_in_flight();
        // Only the producer can cancel this child independently of the caller.
        let stream = cancel.child_token();
        self.send_cmd(ActorCmd::Generate {
            req: Box::new(req),
            tx,
            cancel: stream.clone(),
            reply: reply_tx,
            guard,
        })
        .map_err(|e| InferenceError::Execution(e.to_string()))?;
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

fn handle_actor_control<B: ServingActorBackend>(
    st: &mut B,
    cmd: ActorCmd<B::Ctrl>,
    is_busy: bool,
) -> bool {
    match cmd {
        ActorCmd::EnterIdle { reply } => {
            let res = if is_busy {
                Ok(())
            } else {
                st.handle_enter_idle()
            };
            let _ = reply.send(res);
            false
        }
        ActorCmd::ClearPrefixCache { reply } => {
            st.handle_clear_prefix_cache();
            let _ = reply.send(Ok(()));
            false
        }
        ActorCmd::SetVocabPieces { vocab, reply } => {
            st.handle_set_vocab_pieces(vocab);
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
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
            reply,
            _guard: guard,
        } => {
            let res = st.handle_profile_decode_ops(
                &prompt_ids,
                warmup_steps,
                measure_steps,
                measured_d2d_bw_gb_s,
            );
            drop(guard);
            let _ = reply.send(res);
            false
        }
        ActorCmd::Custom(ctrl) => {
            st.handle_custom(ctrl);
            false
        }
        ActorCmd::Shutdown => true,
        ActorCmd::Generate { .. } => unreachable!("Generate routed separately"),
    }
}

fn drain_actor_cmds<Ctrl>(
    rx: &std_mpsc::Receiver<ActorCmd<Ctrl>>,
    pending: &mut VecDeque<PendingRequest<InFlightGuard>>,
    deferred: &mut VecDeque<ActorCmd<Ctrl>>,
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

fn run_single_slot_serving_loop<B: ServingActorBackend>(
    st: &mut B,
    rx: &std_mpsc::Receiver<ActorCmd<B::Ctrl>>,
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

struct MultiSlotLoop<'a, B: ServingActorBackend> {
    st: B,
    rx: &'a std_mpsc::Receiver<ActorCmd<B::Ctrl>>,
    pool: SlotPool<InFlightGuard>,
    pending: VecDeque<PendingRequest<InFlightGuard>>,
    deferred: VecDeque<ActorCmd<B::Ctrl>>,
    shutdown: bool,
}

enum IdleWait {
    Ready,
    Continue,
    Stop,
}

impl<B: ServingActorBackend> MultiSlotLoop<'_, B> {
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

    fn try_b1_spec(&mut self) -> bool {
        let Some(item) = self.pending.pop_front() else {
            return true;
        };
        let max_gen = item
            .req
            .max_tokens
            .min(self.st.max_ctx().saturating_sub(item.req.prompt_ids.len()));
        if max_gen == 0 || item.cancel.is_cancelled() || item.tx.is_closed() {
            let cancelled = item.cancel.is_cancelled() || item.tx.is_closed();
            finish_pending(
                item,
                Ok(GenMetrics {
                    cancelled,
                    ..Default::default()
                }),
            );
            return true;
        }
        let (rx, pending, deferred, shutdown) = (
            self.rx,
            &mut self.pending,
            &mut self.deferred,
            &mut self.shutdown,
        );
        let res = self.st.run_b1_spec_interruptible(&item, max_gen, &mut || {
            *shutdown |= drain_actor_cmds(rx, pending, deferred);
            *shutdown || !pending.is_empty()
        });
        match res {
            Ok(B1SpecOutcome::Finished(metrics)) => {
                finish_pending(item, Ok(*metrics));
                true
            }
            Ok(B1SpecOutcome::Yielded(cont)) => {
                self.pool
                    .adopt_spec_continuation(&mut self.st, 0, item, max_gen, *cont);
                true
            }
            // A declined request must reach admission in this iteration.
            Ok(B1SpecOutcome::FallbackToPool) => {
                self.pending.push_front(item);
                false
            }
            Err(err) => {
                let _ = self.st.reset_slot(0);
                finish_pending(item, Err(err.into_server_error()));
                true
            }
        }
    }

    fn try_resume_slot0_spec(&mut self) -> bool {
        let Some(resume) = self.pool.take_lone_slot0_for_spec(&mut self.st) else {
            return false;
        };
        let (rx, pending, deferred, shutdown) = (
            self.rx,
            &mut self.pending,
            &mut self.deferred,
            &mut self.shutdown,
        );
        let res = self.st.resume_lone_slot0_spec(resume, &mut || {
            *shutdown |= drain_actor_cmds(rx, pending, deferred);
            *shutdown || !pending.is_empty()
        });
        if let Ok(Some((item, max_gen, cont))) = res {
            self.pool
                .adopt_spec_continuation(&mut self.st, 0, item, max_gen, cont);
        }
        true
    }
}

/// Single unified serving event loop for both `ManagedCausalEngine` and `FlashNextRunner`.
fn run_serving_loop<B: ServingActorBackend>(mut st: B, rx: &std_mpsc::Receiver<ActorCmd<B::Ctrl>>) {
    if st.max_batch_size() <= 1 {
        run_single_slot_serving_loop(&mut st, rx);
        return;
    }

    let pool =
        SlotPool::new(st.max_batch_size()).with_idle_prefill_chunk_m(st.idle_prefill_chunk_m());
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
        if lp.pool.active_count() == 0
            && lp.pending.len() == 1
            && !lp.pending[0].requires_exclusive_slot()
            && lp.st.supports_b1_spec()
        {
            if lp.try_b1_spec() {
                continue;
            }
            if lp.shutdown {
                break;
            }
        }

        lp.pool.admit_from_pending(&mut lp.st, &mut lp.pending);

        // Resume B == 1 speculative decoding when active_slots returns to lone decoding Slot 0.
        if lp.pool.active_count() == 1
            && lp.pending.is_empty()
            && lp.st.supports_slot0_spec_resume()
            && lp.try_resume_slot0_spec()
        {
            continue;
        }

        if lp.pool.active_count() > 0 {
            lp.pool.step_once(&mut lp.st);
            lp.st.on_batch_step_done();
        } else if let Some(item) = lp.pending.pop_front() {
            // Admission may itself drain the pool (cancelled or exact-hit requests).
            let res = if item.requires_exclusive_slot() {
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

/// Runs timed prefill + greedy autoregressive decode steps and packages [`ParityOutput`].
pub(crate) fn run_greedy_parity<C>(
    ctx: &mut C,
    prompt_len: usize,
    gen_steps: usize,
    prefill: impl FnOnce(&mut C) -> Result<(i32, Option<Vec<f32>>), EngineError>,
    mut decode_step: impl FnMut(&mut C, i32, usize) -> Result<i32, EngineError>,
) -> Result<ParityOutput, EngineError> {
    let t_pre = Instant::now();
    let (first_tok, logits_opt) = prefill(ctx)?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
    let (generated_ids, decode_ms) =
        run_greedy_decode_steps(prompt_len, first_tok, gen_steps, |tok, pos| {
            decode_step(ctx, tok, pos)
        })?;
    Ok(ParityOutput {
        prefill_last_logits: logits_opt.unwrap_or_default(),
        generated_ids,
        prefill_ms,
        decode_ms,
    })
}

/// Backend hooks for [`run_standard_decode`] shared by `ManagedCausalEngine` and `FlashNextRunner`.
pub(crate) trait StandardDecodeOps {
    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError>;
    fn checkpoints(
        &self,
        prompt_ids: &[i32],
        cached_tokens: usize,
        plan: &PromptCachePlan,
    ) -> Vec<usize>;
    fn prefill(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    fn save_checkpoint(&mut self, prefix: &[i32], next_tok: Option<i32>);
    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    fn on_prefill_done(&mut self, _cached_tokens: usize, _new_tokens: usize) {}
    fn on_first_token(&mut self) {}
    fn on_step_emitted(&mut self) {}
    fn on_finish(&mut self, _prompt_ids: &[i32], _generated: &[i32], _next_argmax: Option<i32>) {}
}

/// Shared single-sequence prefix-cached prefill + constrained/greedy autoregressive decode loop.
pub(crate) fn run_standard_decode(
    ops: &mut impl StandardDecodeOps,
    structured_cache: &mut StructuredOutputCache,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let greedy = req.sampling.is_pure_greedy();
    let t_pre = Instant::now();
    let restore = ops.try_restore_prefix(&req.prompt_ids, !greedy)?;
    (
        metrics.cache_tier,
        metrics.cached_tokens,
        metrics.prefix_restore_ms,
    ) = (
        restore.cache_tier,
        restore.cached_tokens as i32,
        restore.restore_ms,
    );

    let (mut sampler, mut recent) = (
        ConstrainedSampler::from_cache(req.sampling.clone(), structured_cache, req.eos_id)?,
        req.prompt_ids.clone(),
    );
    let (argmax_tok, logits_opt, ran_prefill) = if restore.cached_tokens == req.prompt_ids.len() {
        (restore.exact_next_token.unwrap_or(0), None, false)
    } else {
        let mut off = restore.cached_tokens;
        for cp in ops.checkpoints(&req.prompt_ids, off, &req.cache_plan) {
            ops.prefill(&req.prompt_ids[off..cp], off, false, false)?;
            ops.save_checkpoint(&req.prompt_ids[..cp], None);
            off = cp;
        }
        let (tok, logits) =
            ops.prefill(&req.prompt_ids[off..], off, req.max_tokens > 0, !greedy)?;
        (tok, logits, true)
    };
    metrics.prefill_ms = if ran_prefill {
        t_pre.elapsed().as_secs_f64() * 1000.0
    } else {
        restore.restore_ms
    };
    ops.on_prefill_done(
        restore.cached_tokens,
        req.prompt_ids.len().saturating_sub(restore.cached_tokens),
    );

    let t_dec = Instant::now();
    let mut next_argmax = None;
    if max_gen > 0 && !cancel.is_cancelled() {
        next_argmax = Some(argmax_tok);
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
        ops.on_first_token();
        if ran_prefill {
            ops.save_checkpoint(&req.prompt_ids, Some(argmax_tok));
        }
        let (mut pos, mut hit_eos) = (
            req.prompt_ids.len(),
            req.is_eos_token(cur_tok) || (!req.has_eos() && sampler.is_grammar_complete()),
        );
        while !hit_eos && !metrics.cancelled && metrics.generated.len() < max_gen {
            if cancel.is_cancelled() {
                metrics.cancelled = true;
                break;
            }
            let (raw_argmax, next_logits) = ops.decode_one(cur_tok, pos, !greedy)?;
            next_argmax = Some(raw_argmax);
            let (next_tok, next_lp) = match (!greedy, next_logits) {
                (true, Some(mut logits)) => sampler.sample_with_logprob(&mut logits, &recent),
                _ => (raw_argmax, None),
            };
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
            ops.on_step_emitted();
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
    ops.on_finish(&req.prompt_ids, &metrics.generated, next_argmax);
    Ok(())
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
    let restore = match slot {
        Some(s) => target.try_restore_prefix_slot_with_spans(
            s,
            prompt_ids,
            multimodal_spans,
            max_restore,
            need_logits,
            allow_l1,
        )?,
        None => target.try_restore_prefix_slot_with_spans(
            0,
            prompt_ids,
            multimodal_spans,
            max_restore,
            need_logits,
            allow_l1,
        )?,
    };
    if restore.cached_tokens == 0 && target.prefix_cache_probe().is_none() {
        match slot {
            Some(s) => target.reset_slot(s)?,
            None => target.reset_state()?,
        }
    }
    Ok(restore)
}

struct CausalStandardOps<'a, T: CausalTarget> {
    target: &'a mut T,
    multimodal_inputs: Vec<MultimodalEmbedding>,
    multimodal_spans: Vec<MultimodalSpanKey>,
    cache_plan: PromptCachePlan,
    max_gen: usize,
}

impl<T: CausalTarget> StandardDecodeOps for CausalStandardOps<'_, T> {
    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let restore = restore_prefix_or_reset(
            self.target,
            None,
            prompt_ids,
            &self.multimodal_spans,
            need_logits,
            true,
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
            self.target
                .set_multimodal_inputs_slot(0, prompt_ids.len(), self.max_gen, inputs)?;
        }
        Ok(restore)
    }
    fn checkpoints(
        &self,
        prompt_ids: &[i32],
        cached_tokens: usize,
        plan: &PromptCachePlan,
    ) -> Vec<usize> {
        self.target
            .prefill_checkpoints(prompt_ids, cached_tokens, &self.multimodal_spans, plan)
            .unwrap_or_else(|| {
                crate::kv::build_checkpoints(prompt_ids.len(), cached_tokens, 0, plan)
            })
    }
    fn prefill(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target
            .prefill(tokens, pos_start, compute_last, want_logits)
    }
    fn save_checkpoint(&mut self, prefix: &[i32], next_tok: Option<i32>) {
        let _ = self.target.save_prefix_checkpoint_slot_with_spans(
            0,
            prefix,
            &self.multimodal_spans,
            next_tok,
            &self.cache_plan,
        );
    }
    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target.decode_one(token_id, pos, want_logits)
    }
    fn on_prefill_done(&mut self, cached_tokens: usize, new_tokens: usize) {
        self.target.on_prefill_done(cached_tokens, new_tokens);
    }
    fn on_first_token(&mut self) {
        self.target.on_first_token();
    }
    fn on_step_emitted(&mut self) {
        self.target.on_step_emitted();
    }
    fn on_finish(&mut self, prompt_ids: &[i32], generated: &[i32], next_argmax: Option<i32>) {
        self.target
            .record_l1_resident(prompt_ids, &self.multimodal_spans, generated, next_argmax);
        self.target
            .record_recent_prompt(prompt_ids, &self.multimodal_spans);
    }
}

type TargetMutFn<T> = Box<dyn FnOnce(&mut T) -> Result<(), EngineError> + Send + 'static>;

struct CausalCustomCmd<T: CausalTarget> {
    func: TargetMutFn<T>,
    reply: std_mpsc::SyncSender<Result<(), EngineError>>,
}

struct EngineState<T: CausalTarget> {
    target: T,
    max_ctx: usize,
    dflash2: Option<DFlashSpecState>,
    custom_spec: Option<Box<dyn CustomSpecRunner<T>>>,
    structured_cache: StructuredOutputCache,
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
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.target.can_fit_slot(slot, total_tokens)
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
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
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
        self.target.decode_batch_topk64(
            &slots[..b],
            &toks[..b],
            &positions[..b],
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
    fn adopt_slot_metrics(&mut self, slot: usize, prompt_new_tokens: usize) {
        self.target.adopt_slot_metrics(slot, prompt_new_tokens);
    }
    fn restore_slot0_metrics(&mut self) {
        self.target.restore_slot0_metrics();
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

impl<T: CausalTarget> ServingActorBackend for EngineState<T> {
    type Ctrl = CausalCustomCmd<T>;

    fn max_batch_size(&self) -> usize {
        self.target.max_batch_size()
    }
    fn idle_prefill_chunk_m(&self) -> usize {
        self.target.idle_prefill_chunk_m()
    }
    fn supports_b1_spec(&self) -> bool {
        self.custom_spec.is_some() || self.target.has_custom_speculative() || self.dflash2.is_some()
    }
    fn supports_slot0_spec_resume(&self) -> bool {
        self.custom_spec.is_some()
    }
    fn handle_enter_idle(&mut self) -> Result<(), EngineError> {
        self.target.enter_idle()
    }
    fn handle_clear_prefix_cache(&mut self) {
        self.target.clear_prefix_cache();
    }
    fn handle_set_vocab_pieces(&mut self, vocab: Arc<Vec<Vec<u8>>>) {
        self.structured_cache.set_vocab_pieces(vocab);
    }
    fn handle_parity(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<ParityOutput, EngineError> {
        self.target.reset_state()?;
        let out = run_greedy_parity(
            &mut self.target,
            prompt_ids.len(),
            gen_steps,
            |t| t.prefill(prompt_ids, 0, true, true),
            |t, tok, pos| Ok(t.decode_one(tok, pos, false)?.0),
        )?;
        let _ = self.target.enter_idle();
        Ok(out)
    }
    fn handle_profile_decode_ops(
        &mut self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        let out = self.target.profile_decode_ops(
            prompt_ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
        )?;
        let _ = self.target.enter_idle();
        Ok(out)
    }
    fn handle_custom(&mut self, ctrl: CausalCustomCmd<T>) {
        let _ = ctrl.reply.send((ctrl.func)(&mut self.target));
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
        if !is_multimodal {
            if let Some(runner) = self.custom_spec.as_mut() {
                let mut cb = |batch: &[i32]| {
                    send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel)
                };
                if let CustomSpecRunOutcome::Finished(out) = runner
                    .run_interruptible(&mut self.target, req, max_gen, &mut cb, &mut || false)
                    .map_err(EngineError::into_server_error)?
                {
                    fill_custom_spec(&mut metrics, out);
                    self.target
                        .finish_request_metrics(&mut metrics, req.prompt_ids.len());
                    return Ok(metrics);
                }
            }
        }
        if !full_logits && !is_multimodal && self.target.has_custom_speculative() {
            let mut cb = |batch: &[i32]| {
                send_stream_event(tx, TokenBatch::from_tokens(batch.to_vec()), cancel)
            };
            if let Some(out) = self
                .target
                .generate_custom_speculative(req, max_gen, &mut cb)
                .map_err(EngineError::into_server_error)?
            {
                fill_custom_spec(&mut metrics, out);
                self.target
                    .finish_request_metrics(&mut metrics, req.prompt_ids.len());
                return Ok(metrics);
            }
        }
        if let Some(spec) = self
            .dflash2
            .as_mut()
            .filter(|_| !full_logits && !is_multimodal && max_gen > 1)
        {
            run_dflash2_spec(
                &mut self.target,
                spec,
                req,
                max_gen,
                tx,
                cancel,
                &mut metrics,
            )
            .map_err(EngineError::into_server_error)?;
        } else {
            let mut mm_inputs = req.multimodal_inputs.clone();
            mm_inputs.sort_by_key(|m| m.token_offset);
            let mm_spans: Vec<MultimodalSpanKey> = mm_inputs
                .iter()
                .map(MultimodalEmbedding::span_key)
                .collect();
            let run_res = run_standard_decode(
                &mut CausalStandardOps {
                    target: &mut self.target,
                    multimodal_inputs: mm_inputs,
                    multimodal_spans: mm_spans,
                    cache_plan: req.cache_plan.clone(),
                    max_gen,
                },
                &mut self.structured_cache,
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
        }
        self.target
            .finish_request_metrics(&mut metrics, req.prompt_ids.len());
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
        if let Some(runner) = self.custom_spec.as_mut() {
            self.target.begin_request_metrics();
            let mut cb = |batch: &[i32]| {
                send_stream_event(
                    &item.tx,
                    TokenBatch::from_tokens(batch.to_vec()),
                    &item.cancel,
                )
            };
            return match runner.run_interruptible(
                &mut self.target,
                &item.req,
                max_gen,
                &mut cb,
                should_yield,
            )? {
                CustomSpecRunOutcome::Finished(out) => {
                    let mut metrics = GenMetrics::default();
                    fill_custom_spec(&mut metrics, out);
                    self.target
                        .finish_request_metrics(&mut metrics, item.req.prompt_ids.len());
                    Ok(B1SpecOutcome::Finished(Box::new(metrics)))
                }
                CustomSpecRunOutcome::Yielded(cont) => Ok(B1SpecOutcome::Yielded(cont)),
            };
        }
        if self.target.has_custom_speculative() {
            self.target.begin_request_metrics();
            let mut cb = |batch: &[i32]| {
                send_stream_event(
                    &item.tx,
                    TokenBatch::from_tokens(batch.to_vec()),
                    &item.cancel,
                )
            };
            return match self
                .target
                .generate_custom_speculative(&item.req, max_gen, &mut cb)?
            {
                Some(out) => {
                    let mut metrics = GenMetrics::default();
                    fill_custom_spec(&mut metrics, out);
                    self.target
                        .finish_request_metrics(&mut metrics, item.req.prompt_ids.len());
                    Ok(B1SpecOutcome::Finished(Box::new(metrics)))
                }
                None => Ok(B1SpecOutcome::FallbackToPool),
            };
        }
        let Some(spec) = self.dflash2.as_mut().filter(|_| max_gen > 1) else {
            return Ok(B1SpecOutcome::FallbackToPool);
        };
        let mut metrics = GenMetrics::default();
        let req_ctx = SpecReqCtx {
            req: &item.req,
            max_gen,
            tx: &item.tx,
            cancel: &item.cancel,
        };
        match run_dflash2_spec_interruptible(
            &mut self.target,
            spec,
            &req_ctx,
            &mut metrics,
            should_yield,
        )? {
            Some(cont) => Ok(B1SpecOutcome::Yielded(Box::new(cont))),
            None => Ok(B1SpecOutcome::Finished(Box::new(metrics))),
        }
    }
    fn resume_lone_slot0_spec(
        &mut self,
        r: LoneSlot0SpecResume<InFlightGuard>,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<(PendingRequest<InFlightGuard>, usize, SpecContinuation)>, EngineError> {
        let mut cont = SpecContinuation {
            cur_tok: r.cur_tok,
            cur_pos: r.cur_pos,
            generated: r.generated,
            recent: r.recent,
            sampler: r.sampler,
            t_dec: Instant::now(),
            stats: r.stats,
            cache_tier: r.cache_tier,
            cached_tokens: r.cached_tokens,
            restore_ms: r.restore_ms,
        };
        let mut cb = |batch: &[i32]| {
            send_stream_event(&r.tx, TokenBatch::from_tokens(batch.to_vec()), &r.cancel)
        };
        let Some(runner) = self.custom_spec.as_mut() else {
            return Ok(None);
        };
        match runner.resume_slot0(
            &mut self.target,
            &mut cont,
            &r.req,
            r.max_gen,
            &mut cb,
            should_yield,
        ) {
            Ok(true) => Ok(Some((
                PendingRequest {
                    req: r.req,
                    tx: r.tx,
                    cancel: r.cancel,
                    reply: r.reply,
                    guard: r.guard,
                },
                r.max_gen,
                cont,
            ))),
            Ok(false) => {
                let mut metrics = GenMetrics::default();
                fill_custom_spec(
                    &mut metrics,
                    CustomSpecOutput {
                        generated: cont.generated,
                        stats: cont.stats,
                        cache_tier: cont.cache_tier,
                        cached_tokens: cont.cached_tokens,
                        restore_ms: cont.restore_ms,
                    },
                );
                self.target
                    .finish_request_metrics(&mut metrics, r.req.prompt_ids.len());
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
        self.target.on_batch_step_done();
    }
}

/// Generic thread-safe wrapper implementing [`InferenceEngine`] and idle control for any [`CausalTarget`].
///
/// Owns `T` and any paired `DFlashSpecState` on a dedicated immortal `xedeek-gpu` OS thread.
pub struct ManagedCausalEngine<T: CausalTarget> {
    actor: ServingActor<CausalCustomCmd<T>>,
    probe: Option<Arc<dyn PrefixMatchProbe>>,
}

impl<T: CausalTarget> ManagedCausalEngine<T> {
    fn spawn_worker(
        target: T,
        dflash2: Option<DFlashSpecState>,
        info: ModelRuntimeInfo,
        load_ms: f64,
    ) -> Result<Self, EngineError> {
        let probe = target.prefix_cache_probe();
        let max_ctx = info.max_ctx.max(0) as usize;
        let actor = ServingActor::spawn(
            EngineState {
                target,
                max_ctx,
                dflash2,
                custom_spec: None,
                structured_cache: StructuredOutputCache::new(),
            },
            info,
            load_ms,
        )?;
        Ok(Self { actor, probe })
    }

    /// Spawns the immortal `xedeek-gpu` thread and initializes `T` (plus optional `DFlash2` or custom spec runner)
    /// directly ON that thread so Level Zero TLS handles never cross thread lifetimes.
    pub(crate) fn spawn_with_init(
        init_fn: impl FnOnce() -> Result<
                (
                    T,
                    Option<(DFlash2Runner, SpecDecodeConfig)>,
                    Option<Box<dyn CustomSpecRunner<T>>>,
                ),
                EngineError,
            > + Send
            + 'static,
    ) -> Result<Self, EngineError> {
        let (probe_tx, probe_rx) = std_mpsc::sync_channel::<Option<Arc<dyn PrefixMatchProbe>>>(1);
        let actor = ServingActor::spawn_with_init(move || {
            let (mut target, dflash_opt, custom_spec) = init_fn()?;
            let probe = target.prefix_cache_probe();
            let (mut info, load_ms) = (target.runtime_info(), target.load_ms());
            if let Some(cs) = custom_spec.as_ref() {
                info.dflash2_enabled = true;
                info.vram_used_bytes = info.vram_used_bytes.saturating_add(cs.vram_bytes());
            }
            let dflash2 = match dflash_opt {
                Some((d2, cfg)) => {
                    if !(1..=7).contains(&cfg.draft_k) {
                        return Err(EngineError::InvalidInput(format!(
                            "draft_k must be in 1..=7 (got {})",
                            cfg.draft_k
                        )));
                    }
                    if target.dflash_target_ref().is_none() {
                        return Err(EngineError::Runtime(
                            "target does not implement dflash_target_ref".into(),
                        ));
                    }
                    info.dflash2_enabled = true;
                    info.vram_used_bytes = info.vram_used_bytes.saturating_add(d2.vram_bytes());
                    Some(DFlashSpecState::new(d2, cfg))
                }
                None => None,
            };
            let _ = probe_tx.send(probe);
            let max_ctx = info.max_ctx.max(0) as usize;
            Ok((
                EngineState {
                    target,
                    max_ctx,
                    dflash2,
                    custom_spec,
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

    /// Wraps `target` without a shared `DFlash2Runner`, returning an error if the
    /// dedicated `xedeek-gpu` OS worker thread cannot be spawned.
    pub fn try_new(target: T) -> Result<Self, EngineError> {
        let (info, load_ms) = (target.runtime_info(), target.load_ms());
        Self::spawn_worker(target, None, info, load_ms)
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
        if !(1..=7).contains(&cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "draft_k must be in 1..=7 (got {})",
                cfg.draft_k
            )));
        }
        if target.dflash_target_ref().is_none() {
            return Err(EngineError::Runtime(
                "target does not implement dflash_target_ref".into(),
            ));
        }
        let (mut info, load_ms) = (target.runtime_info(), target.load_ms());
        info.dflash2_enabled = true;
        info.vram_used_bytes = info.vram_used_bytes.saturating_add(dflash2.vram_bytes());
        Self::spawn_worker(
            target,
            Some(DFlashSpecState::new(dflash2, cfg)),
            info,
            load_ms,
        )
    }

    /// Returns cold model load duration in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.actor.load_ms()
    }

    /// Synchronizes and tears down Level Zero immediate lists so the GPU can enter RC6/gt-c0 idle.
    pub fn enter_idle(&self) -> Result<(), EngineError> {
        self.actor.enter_idle()
    }

    /// Clears target-owned prefix caches.
    pub fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.actor.clear_prefix_cache()
    }

    /// Attaches per-token decoded UTF-8/byte vocabulary pieces used by `response_format: json_object`.
    pub fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.actor.set_vocab_pieces(vocab)
    }

    /// Runs `f` with exclusive mutable access to the underlying `CausalTarget`.
    pub fn with_target_mut<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> Result<R, EngineError> + Send + 'static,
    ) -> Result<R, EngineError> {
        let (val_tx, val_rx) = std_mpsc::sync_channel(1);
        self.actor.custom_rpc(|reply| CausalCustomCmd {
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
        self.actor.forward_greedy_parity(prompt_ids, gen_steps)
    }

    /// Runs a calibrated per-op GPU hardware timestamp waterfall across warm `M=1` decode steps.
    pub fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        self.actor.profile_decode_ops(
            prompt_ids,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
        )
    }
}

#[async_trait]
impl<T: CausalTarget> InferenceEngine for ManagedCausalEngine<T> {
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
        self.probe.as_deref().map_or(0, |p| {
            p.match_len(prompt_ids, multimodal_spans, need_logits)
        })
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
