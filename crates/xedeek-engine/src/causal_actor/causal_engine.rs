//! Unified serving actor (`ServingActor`, `run_serving_loop`) plus generic [`ManagedCausalEngine`]
//! shared by all [`CausalTarget`] models and [`crate::flash_next_actor::FlashNextRunner`].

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
    fill_custom_spec, requires_full_logits, send_stream_event, CausalTarget, ConstrainedSampler,
    ParityOutput, PrefixRestore, SpecDecodeConfig, StructuredOutputCache, MAX_VERIFY_M,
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

/// Shared greedy parity decode loop returning `(generated_ids, decode_ms)`.
pub(crate) fn run_greedy_decode_steps(
    prompt_len: usize,
    first_tok: i32,
    gen_steps: usize,
    mut decode_step: impl FnMut(i32, usize) -> Result<i32, EngineError>,
) -> Result<(Vec<i32>, f64), EngineError> {
    let mut generated_ids = Vec::with_capacity(gen_steps);
    let t_dec = Instant::now();
    if gen_steps > 0 {
        let mut cur_tok = first_tok;
        generated_ids.push(cur_tok);
        let mut pos = prompt_len;
        while generated_ids.len() < gen_steps {
            let next_tok = decode_step(cur_tok, pos)?;
            generated_ids.push(next_tok);
            cur_tok = next_tok;
            pos += 1;
        }
    }
    Ok((generated_ids, t_dec.elapsed().as_secs_f64() * 1000.0))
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
    need_logits: bool,
) -> Result<PrefixRestore, EngineError> {
    let max_restore = if need_logits {
        prompt_ids.len().saturating_sub(1)
    } else {
        prompt_ids.len()
    };
    let restore = match slot {
        Some(s) => target.try_restore_prefix_slot(s, prompt_ids, max_restore, need_logits)?,
        None => target.try_restore_prefix(prompt_ids, max_restore, need_logits)?,
    };
    if restore.cached_tokens == 0 {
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
    max_gen: usize,
}

impl<T: CausalTarget> StandardDecodeOps for CausalStandardOps<'_, T> {
    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let restore = restore_prefix_or_reset(self.target, None, prompt_ids, need_logits)?;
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
        crate::kv::build_checkpoints(prompt_ids.len(), cached_tokens, 0, plan)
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
    fn save_checkpoint(&mut self, prefix: &[i32], _next_tok: Option<i32>) {
        let _ = self.target.save_prefix_checkpoint(prefix);
    }
    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.target.decode_one(token_id, pos, want_logits)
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
    structured_cache: StructuredOutputCache,
}

impl<T: CausalTarget> BatchSlotBackend for EngineState<T> {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn save_mid_prefill_checkpoints(&self) -> bool {
        true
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
        _multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        _allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        restore_prefix_or_reset(&mut self.target, Some(slot), prompt_ids, need_logits)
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
        _multimodal_spans: &[MultimodalSpanKey],
        _next_tok: Option<i32>,
        _cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        self.target.save_prefix_checkpoint_slot(slot, prompt_ids)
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
}

impl<T: CausalTarget> ServingActorBackend for EngineState<T> {
    type Ctrl = CausalCustomCmd<T>;

    fn max_batch_size(&self) -> usize {
        self.target.max_batch_size()
    }
    fn supports_b1_spec(&self) -> bool {
        self.target.has_custom_speculative() || self.dflash2.is_some()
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
        let is_multimodal = !req.multimodal_inputs.is_empty();
        let full_logits = requires_full_logits(&req.sampling);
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
            let run_res = run_standard_decode(
                &mut CausalStandardOps {
                    target: &mut self.target,
                    multimodal_inputs: mm_inputs,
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
        if self.target.has_custom_speculative() {
            let mut metrics = GenMetrics::default();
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
                    fill_custom_spec(&mut metrics, out);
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
}

/// Generic thread-safe wrapper implementing [`InferenceEngine`] and idle control for any [`CausalTarget`].
///
/// Owns `T` and any paired `DFlashSpecState` on a dedicated immortal `xedeek-gpu` OS thread.
pub struct ManagedCausalEngine<T: CausalTarget> {
    actor: ServingActor<CausalCustomCmd<T>>,
}

impl<T: CausalTarget> ManagedCausalEngine<T> {
    fn spawn_worker(
        target: T,
        dflash2: Option<DFlashSpecState>,
        info: ModelRuntimeInfo,
        load_ms: f64,
    ) -> Result<Self, EngineError> {
        let max_ctx = info.max_ctx.max(0) as usize;
        let actor = ServingActor::spawn(
            EngineState {
                target,
                max_ctx,
                dflash2,
                structured_cache: StructuredOutputCache::new(),
            },
            info,
            load_ms,
        )?;
        Ok(Self { actor })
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
    use super::*;
    use xedeek_runtime::api::ResponseFormatMode;
    use xedeek_runtime::sampler::SamplingParams;

    type LifecycleLog = Arc<Mutex<Vec<(&'static str, std::thread::ThreadId, Option<String>)>>>;
    type Gate = (std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>);

    fn test_req(prompt_ids: Vec<i32>, max_tokens: usize, eos_id: i32) -> GenerateRequest {
        GenerateRequest {
            prompt_ids,
            cache_plan: PromptCachePlan::default(),
            max_tokens,
            eos_id,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        }
    }

    fn test_rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    fn argmax_id(logits: &[f32]) -> i32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as i32)
    }

    struct MockTarget {
        load_ms: f64,
        max_batch: usize,
        idle_calls: usize,
        reset_calls: usize,
        step: usize,
        events: Option<LifecycleLog>,
        gate: Option<Gate>,
        max_batch_observed: Option<Arc<AtomicUsize>>,
        decline_spec_once: Option<bool>,
        prefill_logits: Option<Vec<f32>>,
        decode_script: Vec<Vec<f32>>,
    }

    impl MockTarget {
        fn simple() -> Self {
            Self {
                load_ms: 12.5,
                max_batch: 1,
                idle_calls: 0,
                reset_calls: 0,
                step: 0,
                events: None,
                gate: None,
                max_batch_observed: None,
                decline_spec_once: None,
                prefill_logits: Some(vec![0.0; 16]),
                decode_script: Vec::new(),
            }
        }
        fn record(&self, op: &'static str) {
            if let Some(ev) = &self.events {
                let cur = std::thread::current();
                ev.lock()
                    .unwrap()
                    .push((op, cur.id(), cur.name().map(str::to_owned)));
            }
        }
    }

    impl Drop for MockTarget {
        fn drop(&mut self) {
            self.record("drop");
        }
    }

    impl CausalTarget for MockTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "mock".into(),
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            self.load_ms
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            self.idle_calls += 1;
            self.record("enter_idle");
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.reset_calls += 1;
            self.step = 0;
            self.record("reset_state");
            Ok(())
        }
        fn prefill(
            &mut self,
            prompt: &[i32],
            _: usize,
            _: bool,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.step = 0;
            self.record("prefill");
            if let Some((entered, release)) = self.gate.take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            if let Some(ref logits) = self.prefill_logits {
                let id = if self.decode_script.is_empty() {
                    prompt.last().copied().unwrap_or(0) + 1
                } else {
                    argmax_id(logits)
                };
                return Ok((id, want.then(|| logits.clone())));
            }
            Ok((prompt.last().copied().unwrap_or(0) + 1, None))
        }
        fn decode_one(
            &mut self,
            tok: i32,
            _: usize,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.record("decode_one");
            if !self.decode_script.is_empty() {
                let idx = self.step.min(self.decode_script.len() - 1);
                self.step += 1;
                let logits = self.decode_script[idx].clone();
                return Ok((argmax_id(&logits), want.then_some(logits)));
            }
            Ok((tok + 1, None))
        }
        fn has_custom_speculative(&self) -> bool {
            self.decline_spec_once.is_some()
        }
        fn generate_custom_speculative(
            &mut self,
            _: &GenerateRequest,
            _: usize,
            _: &mut dyn FnMut(&[i32]) -> bool,
        ) -> Result<Option<crate::causal_target::CustomSpecOutput>, EngineError> {
            assert_eq!(
                self.decline_spec_once.replace(false),
                Some(true),
                "retried declined speculation"
            );
            Ok(None)
        }
        fn max_batch_size(&self) -> usize {
            self.max_batch
        }
        fn reset_slot(&mut self, _: usize) -> Result<(), EngineError> {
            Ok(())
        }
        fn prefill_chunk_slot(
            &mut self,
            _: usize,
            chunk: &[i32],
            pos: usize,
            c: bool,
            w: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.prefill(chunk, pos, c, w)
        }
        fn decode_batch_topk64(
            &mut self,
            slots: &[usize],
            tokens: &[i32],
            _: &[usize],
            out_vals: &mut [f32],
            out_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            if let Some(ref obs) = self.max_batch_observed {
                obs.fetch_max(slots.len(), Ordering::AcqRel);
            }
            for i in 0..slots.len() {
                out_vals[i * LM_VERIFY_TOPK] = 1.0;
                out_ids[i * LM_VERIFY_TOPK] = tokens[i] + 1;
            }
            Ok(())
        }
        fn profile_decode_ops(
            &mut self,
            prompt_ids: &[i32],
            warmup_steps: usize,
            measure_steps: usize,
            measured_d2d_bw_gb_s: f64,
        ) -> Result<Option<OpProfileReport>, EngineError> {
            self.record("profile_decode_ops");
            let mut bytes = [0u64; crate::telemetry::op_profiler::NUM_OP_CLASSES];
            bytes[crate::telemetry::op_profiler::OpClass::AttnGqa as usize] = 64_000_000;
            let ts = xedeek_l0::StepGpuTimestamps {
                records: vec![xedeek_l0::KernelTimestampRecord {
                    tag: crate::telemetry::op_profiler::OP_TAG_ATTN_GQA,
                    kernel_name: "gqa_flash_decoding".into(),
                    start_tick: 10,
                    end_tick: 110,
                    duration_ns: 1_000_000.0,
                }],
                gpu_span_ns: 1_000_000.0,
                kernel_sum_ns: 1_000_000.0,
                gpu_bubbles_ns: 0.0,
                dropped_launches: 0,
                timer_resolution: 19_200_000,
                valid_bits: 32,
            };
            Ok(Some(crate::telemetry::op_profiler::aggregate_op_profile(
                &[(1_200_000.0, ts)],
                &bytes,
                warmup_steps,
                prompt_ids.len() + measure_steps.saturating_sub(measure_steps),
                measured_d2d_bw_gb_s,
            )))
        }
    }

    #[test]
    fn managed_causal_engine_drives_parity_streaming_and_idle() {
        let eng = ManagedCausalEngine::new(MockTarget::simple());
        assert_eq!(eng.load_ms(), 12.5);
        let p = eng.forward_greedy_parity(&[10, 20], 3).unwrap();
        assert_eq!(
            (p.generated_ids, p.prefill_last_logits.len()),
            (vec![21, 22, 23], 16)
        );

        let (tx, mut rx) = mpsc::channel(8);
        let m = test_rt()
            .block_on(eng.generate(test_req(vec![5, 6], 4, 9), tx, CancellationToken::new()))
            .unwrap();
        assert_eq!(m.generated, vec![7, 8, 9]);
        let streamed: Vec<i32> = std::iter::from_fn(|| rx.try_recv().ok())
            .flat_map(|b| b.tokens)
            .collect();
        assert_eq!(streamed, vec![7, 8, 9]);
        eng.enter_idle().unwrap();
        eng.with_target_mut(|t| {
            assert_eq!((t.idle_calls, t.reset_calls, t.max_ctx()), (2, 2, 64));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn xedeek_gpu_thread_lifecycle_generate_idle_and_drop() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let ((entered_tx, entered_rx), (release_tx, release_rx)) =
            (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
        let mut target = MockTarget::simple();
        target.events = Some(Arc::clone(&events));
        target.gate = Some((entered_tx, release_rx));
        let eng = Arc::new(ManagedCausalEngine::new(target));

        let (tx, _rx) = mpsc::channel(8);
        let eng_bg = Arc::clone(&eng);
        let gen_handle = std::thread::spawn(move || {
            test_rt()
                .block_on(eng_bg.generate(
                    test_req(vec![1, 2], 2, -1),
                    tx,
                    CancellationToken::new(),
                ))
                .unwrap()
        });
        entered_rx.recv().unwrap();
        eng.enter_idle().unwrap();
        assert_eq!(
            events
                .lock()
                .unwrap()
                .iter()
                .filter(|e| e.0 == "enter_idle")
                .count(),
            0
        );
        release_tx.send(()).unwrap();
        assert_eq!(gen_handle.join().unwrap().generated, vec![3, 4]);
        eng.enter_idle().unwrap();
        drop(eng);

        let log = events.lock().unwrap();
        let gpu_tid = log[0].1;
        assert_ne!(gpu_tid, std::thread::current().id());
        assert!(log
            .iter()
            .all(|(_, tid, name)| *tid == gpu_tid && name.as_deref() == Some("xedeek-gpu")));
        let ops: Vec<&str> = log.iter().map(|(op, ..)| *op).collect();
        assert_eq!(
            ops,
            vec!["reset_state", "prefill", "decode_one", "enter_idle", "drop"]
        );
    }

    #[test]
    fn saturated_stream_does_not_block_or_cancel_a_sibling_request() {
        let max_batch = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
        let (release_tx, release_rx) = std_mpsc::sync_channel(1);
        let mut target = MockTarget::simple();
        target.max_batch = 2;
        target.gate = Some((entered_tx, release_rx));
        target.max_batch_observed = Some(Arc::clone(&max_batch));
        let engine = ManagedCausalEngine::new(target);
        let parent = CancellationToken::new();
        let (slow_tx, mut slow_rx) = mpsc::channel(2);
        let (fast_tx, _fast_rx) = mpsc::channel(3);
        let (slow, fast, ()) = test_rt().block_on(async {
            let first = engine.generate(test_req(vec![2], 4, -1), slow_tx, parent.clone());
            let second = async {
                entered_rx.recv().unwrap();
                engine
                    .generate(test_req(vec![6], 3, -1), fast_tx, parent.clone())
                    .await
            };
            tokio::join!(biased; first, second, async { release_tx.send(()).unwrap() })
        });
        assert_eq!(max_batch.load(Ordering::Acquire), 2);
        assert!(slow
            .unwrap_err()
            .to_string()
            .contains("token stream capacity exceeded"));
        assert_eq!(slow_rx.try_recv().unwrap().tokens, [3]);
        assert_eq!(slow_rx.try_recv().unwrap().tokens, [4]);
        assert_eq!(fast.unwrap().generated, [7, 8, 9]);
        assert!(!parent.is_cancelled());
    }

    #[test]
    fn managed_causal_engine_batches_concurrent_requests_on_xedeek_gpu_thread() {
        let max_batch = Arc::new(AtomicUsize::new(0));
        let ((entered_tx, entered_rx), (release_tx, release_rx)) =
            (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
        let mut target = MockTarget::simple();
        target.max_batch = 2;
        target.max_batch_observed = Some(Arc::clone(&max_batch));
        target.gate = Some((entered_tx, release_rx));
        let eng = Arc::new(ManagedCausalEngine::new(target));

        let (m1, m2, ()) = test_rt().block_on(async {
            let ((tx1, _rx1), (tx2, _rx2)) = (mpsc::channel(8), mpsc::channel(8));
            let f1 = eng.generate(test_req(vec![10, 11], 4, -1), tx1, CancellationToken::new());
            let f2 = eng.generate(
                test_req(vec![100, 101], 4, -1),
                tx2,
                CancellationToken::new(),
            );
            let releaser = async {
                entered_rx.recv().unwrap();
                release_tx.send(()).unwrap();
            };
            tokio::join!(f1, f2, releaser)
        });
        assert_eq!(m1.unwrap().generated, vec![12, 13, 14, 15]);
        assert_eq!(m2.unwrap().generated, vec![102, 103, 104, 105]);
        assert_eq!(max_batch.load(Ordering::Acquire), 2);
    }

    #[test]
    fn declined_speculation_runs_one_token_without_a_second_arrival() {
        let mut target = MockTarget::simple();
        target.max_batch = 2;
        target.decline_spec_once = Some(true);
        let engine = ManagedCausalEngine::new(target);
        let (tx, mut rx) = mpsc::channel(1);
        let metrics = test_rt()
            .block_on(engine.generate(test_req(vec![7], 1, -1), tx, CancellationToken::new()))
            .unwrap();
        assert_eq!(metrics.generated, [8]);
        assert_eq!(rx.try_recv().unwrap().tokens, [8]);
    }

    #[test]
    fn logprobs_queued_during_prefill_run_with_full_logits() {
        let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
        let (release_tx, release_rx) = std_mpsc::sync_channel(1);
        let mut target = MockTarget::simple();
        target.max_batch = 2;
        target.gate = Some((entered_tx, release_rx));
        target.prefill_logits = Some(vec![0.0, 8.0, 1.0]);
        let engine = ManagedCausalEngine::new(target);
        let mut req = test_req(vec![1], 1, -1);
        req.sampling.logprobs = Some(1);
        let (tx, _rx) = mpsc::channel(4);
        let (lp_tx, mut lp_rx) = mpsc::channel(1);
        let (ordinary, exclusive) = test_rt().block_on(async {
            let first = engine.generate(test_req(vec![4], 4, -1), tx, CancellationToken::new());
            let second = async {
                entered_rx.recv().unwrap();
                engine.generate(req, lp_tx, CancellationToken::new()).await
            };
            let (a, b, ()) =
                tokio::join!(biased; first, second, async {release_tx.send(()).unwrap()});
            (a, b)
        });
        assert_eq!(ordinary.unwrap().generated, [5, 6, 7, 8]);
        assert_eq!(exclusive.unwrap().generated, [1]);
        assert_eq!(lp_rx.try_recv().unwrap().logprobs[0].token_id, 1);
    }

    #[test]
    fn send_stream_event_and_invalid_input_error_mapping() {
        let (tx, mut rx) = mpsc::channel(1);
        let cancel = CancellationToken::new();
        assert!(send_stream_event(
            &tx,
            TokenBatch::from_tokens(vec![1]),
            &cancel
        ));
        assert_eq!(rx.try_recv().unwrap().tokens, vec![1]);
        assert!(send_stream_event(
            &tx,
            TokenBatch::from_tokens(vec![2]),
            &cancel
        ));
        cancel.cancel();
        assert!(!send_stream_event(
            &tx,
            TokenBatch::from_tokens(vec![3]),
            &cancel
        ));

        let (tx2, rx2) = mpsc::channel(1);
        drop(rx2);
        assert!(!send_stream_event(
            &tx2,
            TokenBatch::from_tokens(vec![4]),
            &CancellationToken::new()
        ));
        let srv_err = EngineError::InvalidInput("bad draft_k".into()).into_server_error();
        let InferenceError::InvalidRequest(msg) = srv_err else {
            panic!("expected InvalidRequest, got {srv_err:?}");
        };
        assert_eq!(msg, "bad draft_k");
    }

    #[test]
    fn managed_causal_engine_emits_logprobs_and_enforces_json_object_mask() {
        let mut target = MockTarget::simple();
        target.prefill_logits = Some(vec![4.0, 1.0, 2.0, 0.5, 0.2, 9.0, -1.0]);
        target.decode_script = vec![
            vec![0.0, 0.1, 5.0, 0.2, 0.0, 9.0, -1.0],
            vec![0.0, 0.1, 0.2, 5.0, 0.0, 9.0, -1.0],
            vec![0.0, 0.1, 0.2, 0.0, 5.0, 9.0, -1.0],
            vec![0.0, 5.0, 0.1, 0.0, 0.0, 9.0, 2.0],
        ];
        let eng = ManagedCausalEngine::new(target);
        let vocab = Arc::new(vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"\"a\"".to_vec(),
            b":".to_vec(),
            b"1".to_vec(),
            b"JUNK".to_vec(),
            Vec::new(),
        ]);
        eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

        let (tx, mut rx) = mpsc::channel(16);
        let mut req = test_req(vec![1, 2], 8, 6);
        req.sampling.logprobs = Some(2);
        req.sampling.response_format = ResponseFormatMode::JsonObject;
        let metrics = test_rt()
            .block_on(eng.generate(req, tx, CancellationToken::new()))
            .unwrap();
        assert_eq!(metrics.generated, vec![0, 2, 3, 4, 1, 6]);

        let batches: Vec<TokenBatch> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(
            (batches.len(), &batches[0].tokens, batches[0].logprobs.len()),
            (6, &vec![0], 1)
        );
        assert_eq!(
            (
                batches[0].logprobs[0].token_id,
                batches[0].logprobs[0].top_logprobs.len()
            ),
            (0, 1)
        );
        assert!(batches[0].logprobs[0].logprob <= 0.0);

        let json_bytes: Vec<u8> = metrics
            .generated
            .iter()
            .copied()
            .filter(|&id| id != 6)
            .flat_map(|id| vocab[id as usize].iter().copied())
            .collect();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&json_bytes).unwrap(),
            serde_json::json!({ "a": 1 })
        );
    }

    #[test]
    fn managed_causal_engine_enforces_json_schema_required_fields_and_enum() {
        let mut target = MockTarget::simple();
        target.prefill_logits = Some(vec![
            3.0, 1.0, 2.0, 2.0, 8.0, 0.5, 0.5, 1.0, 8.0, 0.5, 9.0, -1.0,
        ]);
        target.decode_script = vec![vec![
            0.5, 4.0, 3.0, 2.5, 8.0, 3.0, 3.0, 2.0, 8.0, 2.0, 9.0, 1.0,
        ]];
        let eng = ManagedCausalEngine::new(target);
        let vocab = Arc::new(vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"\"status\"".to_vec(),
            b"\"code\"".to_vec(),
            b"\"extra\"".to_vec(),
            b":".to_vec(),
            b",".to_vec(),
            b"\"ok\"".to_vec(),
            b"\"bad\"".to_vec(),
            b"1".to_vec(),
            b"JUNK".to_vec(),
            Vec::new(),
        ]);
        eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

        let schema = serde_json::json!({
            "type": "object",
            "properties": { "status": { "type": "string", "enum": ["ok"] }, "code": { "type": "integer" } },
            "required": ["status", "code"],
            "additionalProperties": false
        });
        let make_req = || {
            let mut req = test_req(vec![1, 2], 16, 11);
            req.sampling.response_format = ResponseFormatMode::JsonSchema(schema.clone());
            req
        };
        let decode_json = |generated: &[i32]| -> serde_json::Value {
            let bytes: Vec<u8> = generated
                .iter()
                .copied()
                .filter(|&id| id != 11)
                .flat_map(|id| vocab[id as usize].iter().copied())
                .collect();
            serde_json::from_slice(&bytes).unwrap()
        };
        let rt = test_rt();
        let run_once = || {
            let (tx, _rx) = mpsc::channel(32);
            let m = rt
                .block_on(eng.generate(make_req(), tx, CancellationToken::new()))
                .unwrap();
            assert_eq!(
                decode_json(&m.generated),
                serde_json::json!({ "status": "ok", "code": 1 })
            );
        };
        run_once();
        run_once();
    }

    #[test]
    fn in_flight_guard_tracks_concurrent_acquire_and_drop() {
        let counter = Arc::new(AtomicUsize::new(0));
        assert_eq!(counter.load(Ordering::Acquire), 0);
        let g1 = InFlightGuard::acquire(&counter);
        assert_eq!(counter.load(Ordering::Acquire), 1);
        let g2 = InFlightGuard::acquire(&counter);
        assert_eq!(counter.load(Ordering::Acquire), 2);
        drop(g1);
        assert_eq!(counter.load(Ordering::Acquire), 1);
        drop(g2);
        assert_eq!(counter.load(Ordering::Acquire), 0);
    }

    #[test]
    fn managed_causal_engine_routes_profile_decode_ops_on_gpu_thread() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut target = MockTarget::simple();
        target.events = Some(Arc::clone(&events));
        let eng = ManagedCausalEngine::new(target);

        assert!(eng.profile_decode_ops(&[], 2, 4, 400.0).is_err());
        let report = eng
            .profile_decode_ops(&[10, 20, 30], 2, 8, 400.0)
            .expect("profile rpc")
            .expect("some report");
        assert_eq!((report.warmup_steps, report.prompt_tokens), (2, 3));
        assert_eq!(report.ops.len(), 1);
        assert_eq!(report.ops[0].op_class, "attn_gqa");
        assert!((report.ops[0].achieved_gb_s - 64.0).abs() < 1e-6);
        let log = events.lock().unwrap();
        assert_eq!(
            log.iter().map(|(op, ..)| *op).collect::<Vec<_>>(),
            vec!["profile_decode_ops", "enter_idle"]
        );
        assert_eq!(log[0].2.as_deref(), Some("xedeek-gpu"));
    }
}
