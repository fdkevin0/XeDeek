//! Generic [`CausalTarget`] trait and [`ManagedCausalEngine`] implementing
//! [`xedeek_runtime::api::InferenceEngine`], `enter_idle()`, standard/stochastic decoding,
//! prefix caching, and shared DFlash2 speculative decoding.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, TokenBatch,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use super::slot_pool::{PendingRequest, SlotPool};
use super::{run_dflash2_spec, run_dflash2_spec_interruptible, DFlashSpecState};
use crate::causal_target::{
    fill_custom_spec, requires_full_logits, send_stream_event, CausalTarget, ConstrainedSampler,
    ParityOutput, SpecDecodeConfig, StructuredOutputCache, MAX_VERIFY_M,
};
use crate::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::EngineError;

struct EngineState<T: CausalTarget> {
    target: T,
    dflash2: Option<DFlashSpecState>,
    structured_cache: StructuredOutputCache,
}

struct CausalInFlightGuard(Arc<AtomicUsize>);

impl CausalInFlightGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for CausalInFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Decrements `in_flight` strictly before signaling the caller so an immediate
/// post-`generate` [`ManagedCausalEngine::enter_idle`] never observes a stale count.
fn finish_pending(
    item: PendingRequest<CausalInFlightGuard>,
    res: Result<GenMetrics, InferenceError>,
) {
    let PendingRequest { reply, guard, .. } = item;
    drop(guard);
    let _ = reply.send(res);
}

type TargetMutFn<T> = Box<dyn FnOnce(&mut T) -> Result<(), EngineError> + Send + 'static>;

enum CausalGpuCmd<T: CausalTarget> {
    Generate {
        req: Box<GenerateRequest>,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
        reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
        guard: CausalInFlightGuard,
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
    WithTargetMut {
        func: TargetMutFn<T>,
        reply: std_mpsc::SyncSender<Result<(), EngineError>>,
    },
    ForwardGreedyParity {
        prompt_ids: Vec<i32>,
        gen_steps: usize,
        reply: std_mpsc::SyncSender<Result<ParityOutput, EngineError>>,
        _guard: CausalInFlightGuard,
    },
    Shutdown,
}

/// Generic thread-safe wrapper implementing [`InferenceEngine`] and idle control for any [`CausalTarget`].
///
/// Owns `T` and any paired `DFlashSpecState` on a dedicated immortal `xedeek-gpu` OS thread.
pub struct ManagedCausalEngine<T: CausalTarget> {
    tx: Mutex<Option<std_mpsc::Sender<CausalGpuCmd<T>>>>,
    worker: Option<JoinHandle<()>>,
    in_flight: Arc<AtomicUsize>,
    info: ModelRuntimeInfo,
    load_ms: f64,
}

impl<T: CausalTarget> Drop for ManagedCausalEngine<T> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(CausalGpuCmd::Shutdown);
            }
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn causal_worker_loop<T: CausalTarget>(
    mut st: EngineState<T>,
    max_ctx: usize,
    rx: &std_mpsc::Receiver<CausalGpuCmd<T>>,
) {
    if st.target.max_batch_size() > 1 {
        causal_worker_loop_batched(st, max_ctx, rx);
        return;
    }
    while let Ok(cmd) = rx.recv() {
        match cmd {
            CausalGpuCmd::Generate {
                req,
                tx,
                cancel,
                reply,
                guard,
            } => {
                let res = (|| -> Result<GenMetrics, InferenceError> {
                    let max_gen = req
                        .max_tokens
                        .min(max_ctx.saturating_sub(req.prompt_ids.len()));
                    let mut metrics = GenMetrics {
                        cache_tier: 0,
                        ..Default::default()
                    };
                    if max_gen == 0 || cancel.is_cancelled() {
                        metrics.cancelled = cancel.is_cancelled();
                        return Ok(metrics);
                    }
                    let EngineState {
                        ref mut target,
                        ref mut dflash2,
                        ref mut structured_cache,
                    } = st;
                    let full_logits = requires_full_logits(&req.sampling);
                    if !full_logits && target.has_custom_speculative() {
                        let mut cb = |batch: &[i32]| {
                            send_stream_event(&tx, TokenBatch::from_tokens(batch.to_vec()), &cancel)
                        };
                        if let Some(out) = target
                            .generate_custom_speculative(&req, max_gen, &mut cb)
                            .map_err(EngineError::into_server_error)?
                        {
                            fill_custom_spec(&mut metrics, out);
                            return Ok(metrics);
                        }
                    }
                    if let Some(spec) = dflash2.as_mut().filter(|_| !full_logits && max_gen > 1) {
                        run_dflash2_spec(target, spec, &req, max_gen, &tx, &cancel, &mut metrics)
                            .map_err(EngineError::into_server_error)?;
                    } else {
                        run_standard(
                            target,
                            structured_cache,
                            &req,
                            max_gen,
                            &tx,
                            &cancel,
                            &mut metrics,
                        )
                        .map_err(EngineError::into_server_error)?;
                    }
                    Ok(metrics)
                })();
                drop(guard);
                let _ = reply.send(res);
            }
            CausalGpuCmd::EnterIdle { reply } => {
                let _ = reply.send(st.target.enter_idle());
            }
            CausalGpuCmd::ClearPrefixCache { reply } => {
                st.target.clear_prefix_cache();
                let _ = reply.send(Ok(()));
            }
            CausalGpuCmd::SetVocabPieces { vocab, reply } => {
                st.structured_cache.set_vocab_pieces(vocab);
                let _ = reply.send(Ok(()));
            }
            CausalGpuCmd::WithTargetMut { func, reply } => {
                let _ = reply.send(func(&mut st.target));
            }
            CausalGpuCmd::ForwardGreedyParity {
                prompt_ids,
                gen_steps,
                reply,
                _guard: guard,
            } => {
                let res = (|| {
                    st.target.reset_state()?;
                    let t_pre = Instant::now();
                    let (first_tok, logits_opt) = st.target.prefill(&prompt_ids, 0, true, true)?;
                    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                    let (mut generated_ids, t_dec) =
                        (Vec::with_capacity(gen_steps), Instant::now());
                    if gen_steps > 0 {
                        let mut cur_tok = first_tok;
                        generated_ids.push(cur_tok);
                        let mut pos = prompt_ids.len();
                        while generated_ids.len() < gen_steps {
                            let (next_tok, _) = st.target.decode_one(cur_tok, pos, false)?;
                            generated_ids.push(next_tok);
                            cur_tok = next_tok;
                            pos += 1;
                        }
                    }
                    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    let _ = st.target.enter_idle();
                    Ok(ParityOutput {
                        prefill_last_logits: logits_opt.unwrap_or_default(),
                        generated_ids,
                        prefill_ms,
                        decode_ms,
                    })
                })();
                drop(guard);
                let _ = reply.send(res);
            }
            CausalGpuCmd::Shutdown => break,
        }
    }
}

fn handle_non_generate_cmd<T: CausalTarget>(
    st: &mut EngineState<T>,
    cmd: CausalGpuCmd<T>,
    pending: &mut VecDeque<PendingRequest<CausalInFlightGuard>>,
    is_busy: bool,
) -> bool {
    match cmd {
        CausalGpuCmd::Generate {
            req,
            tx,
            cancel,
            reply,
            guard,
        } => {
            pending.push_back(PendingRequest {
                req: *req,
                tx,
                cancel,
                reply,
                guard,
            });
            false
        }
        CausalGpuCmd::EnterIdle { reply } => {
            let res = if is_busy {
                Ok(())
            } else {
                st.target.enter_idle()
            };
            let _ = reply.send(res);
            false
        }
        CausalGpuCmd::ClearPrefixCache { reply } => {
            st.target.clear_prefix_cache();
            let _ = reply.send(Ok(()));
            false
        }
        CausalGpuCmd::SetVocabPieces { vocab, reply } => {
            st.structured_cache.set_vocab_pieces(vocab);
            let _ = reply.send(Ok(()));
            false
        }
        CausalGpuCmd::WithTargetMut { func, reply } => {
            let _ = reply.send(func(&mut st.target));
            false
        }
        CausalGpuCmd::ForwardGreedyParity {
            prompt_ids,
            gen_steps,
            reply,
            _guard: guard,
        } => {
            let res = (|| {
                st.target.reset_state()?;
                let t_pre = Instant::now();
                let (first_tok, logits_opt) = st.target.prefill(&prompt_ids, 0, true, true)?;
                let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                let (mut generated_ids, t_dec) = (Vec::with_capacity(gen_steps), Instant::now());
                if gen_steps > 0 {
                    let mut cur_tok = first_tok;
                    generated_ids.push(cur_tok);
                    let mut pos = prompt_ids.len();
                    while generated_ids.len() < gen_steps {
                        let (next_tok, _) = st.target.decode_one(cur_tok, pos, false)?;
                        generated_ids.push(next_tok);
                        cur_tok = next_tok;
                        pos += 1;
                    }
                }
                let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let _ = st.target.enter_idle();
                Ok(ParityOutput {
                    prefill_last_logits: logits_opt.unwrap_or_default(),
                    generated_ids,
                    prefill_ms,
                    decode_ms,
                })
            })();
            drop(guard);
            let _ = reply.send(res);
            false
        }
        CausalGpuCmd::Shutdown => true,
    }
}

fn causal_worker_loop_batched<T: CausalTarget>(
    mut st: EngineState<T>,
    max_ctx: usize,
    rx: &std_mpsc::Receiver<CausalGpuCmd<T>>,
) {
    let mut slots = SlotPool::new(st.target.max_batch_size());
    let mut pending: VecDeque<PendingRequest<CausalInFlightGuard>> = VecDeque::new();
    let mut vvals = [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK];
    let mut vids = [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK];
    let mut shutdown = false;

    loop {
        if slots.active_count() == 0 && pending.is_empty() {
            if shutdown {
                break;
            }
            let Ok(cmd) = rx.recv() else {
                break;
            };
            if handle_non_generate_cmd(&mut st, cmd, &mut pending, false) {
                shutdown = true;
                continue;
            }
        }

        // Drain any newly arrived commands without blocking.
        while let Ok(cmd) = rx.try_recv() {
            let is_busy = slots.active_count() > 0 || !pending.is_empty();
            if handle_non_generate_cmd(&mut st, cmd, &mut pending, is_busy) {
                shutdown = true;
            }
        }
        if shutdown {
            slots.cancel_all(&mut st.target);
            while let Some(item) = pending.pop_front() {
                finish_pending(
                    item,
                    Ok(GenMetrics {
                        cancelled: true,
                        ..Default::default()
                    }),
                );
            }
            break;
        }

        // Full-logit requests (logprobs / JSON grammar) run exclusively on Slot 0 with full CPU logits.
        if slots.active_count() == 0
            && pending
                .front()
                .is_some_and(|p| requires_full_logits(&p.req.sampling))
        {
            if let Some(item) = pending.pop_front() {
                let max_gen = item
                    .req
                    .max_tokens
                    .min(max_ctx.saturating_sub(item.req.prompt_ids.len()));
                let mut metrics = GenMetrics {
                    cache_tier: 0,
                    ..Default::default()
                };
                let res = if max_gen == 0 || item.cancel.is_cancelled() || item.tx.is_closed() {
                    metrics.cancelled = item.cancel.is_cancelled() || item.tx.is_closed();
                    Ok(metrics)
                } else {
                    run_standard(
                        &mut st.target,
                        &mut st.structured_cache,
                        &item.req,
                        max_gen,
                        &item.tx,
                        &item.cancel,
                        &mut metrics,
                    )
                    .map(|()| metrics)
                    .map_err(EngineError::into_server_error)
                };
                finish_pending(item, res);
                continue;
            }
        }

        // Dynamic B == 1 speculative fast-path: when exactly 1 request is waiting and no slots are
        // active, run full DFlash2 (yielding cleanly to SlotPool if a 2nd request arrives) or EAGLE-3.
        if slots.active_count() == 0
            && pending.len() == 1
            && (st.target.has_custom_speculative() || st.dflash2.is_some())
        {
            let Some(item) = pending.pop_front() else {
                continue;
            };
            let max_gen = item
                .req
                .max_tokens
                .min(max_ctx.saturating_sub(item.req.prompt_ids.len()));
            if max_gen == 0 || item.cancel.is_cancelled() || item.tx.is_closed() {
                let cancelled = item.cancel.is_cancelled() || item.tx.is_closed();
                finish_pending(
                    item,
                    Ok(GenMetrics {
                        cancelled,
                        ..Default::default()
                    }),
                );
                continue;
            }
            if st.target.has_custom_speculative() {
                let mut metrics = GenMetrics {
                    cache_tier: 0,
                    ..Default::default()
                };
                let mut cb = |batch: &[i32]| {
                    send_stream_event(
                        &item.tx,
                        TokenBatch::from_tokens(batch.to_vec()),
                        &item.cancel,
                    )
                };
                match st
                    .target
                    .generate_custom_speculative(&item.req, max_gen, &mut cb)
                {
                    Ok(Some(out)) => {
                        fill_custom_spec(&mut metrics, out);
                        finish_pending(item, Ok(metrics));
                        continue;
                    }
                    Ok(None) => {
                        pending.push_front(item);
                    }
                    Err(err) => {
                        finish_pending(item, Err(err.into_server_error()));
                        continue;
                    }
                }
            } else if let Some(spec) = st.dflash2.as_mut().filter(|_| max_gen > 1) {
                let mut metrics = GenMetrics {
                    cache_tier: 0,
                    ..Default::default()
                };
                let mut saw_shutdown = false;
                let res = run_dflash2_spec_interruptible(
                    &mut st.target,
                    spec,
                    &item.req,
                    max_gen,
                    &item.tx,
                    &item.cancel,
                    &mut metrics,
                    &mut || {
                        while let Ok(cmd) = rx.try_recv() {
                            match cmd {
                                CausalGpuCmd::Generate {
                                    req,
                                    tx,
                                    cancel,
                                    reply,
                                    guard,
                                } => {
                                    pending.push_back(PendingRequest {
                                        req: *req,
                                        tx,
                                        cancel,
                                        reply,
                                        guard,
                                    });
                                }
                                CausalGpuCmd::EnterIdle { reply }
                                | CausalGpuCmd::ClearPrefixCache { reply } => {
                                    let _ = reply.send(Ok(()));
                                }
                                CausalGpuCmd::Shutdown => {
                                    saw_shutdown = true;
                                }
                                CausalGpuCmd::WithTargetMut { reply, .. }
                                | CausalGpuCmd::SetVocabPieces { reply, .. } => {
                                    let _ =
                                        reply.send(Err(EngineError::Runtime("engine busy".into())));
                                }
                                CausalGpuCmd::ForwardGreedyParity { reply, .. } => {
                                    let _ =
                                        reply.send(Err(EngineError::Runtime("engine busy".into())));
                                }
                            }
                        }
                        !pending.is_empty() || saw_shutdown
                    },
                );
                if saw_shutdown {
                    shutdown = true;
                }
                match res {
                    Ok(Some(cont)) => {
                        slots.adopt_spec_continuation(0, item, max_gen, cont);
                    }
                    Ok(None) => {
                        finish_pending(item, Ok(metrics));
                        continue;
                    }
                    Err(err) => {
                        finish_pending(item, Err(err.into_server_error()));
                        continue;
                    }
                }
            } else {
                pending.push_front(item);
            }
        }

        slots.reap_cancelled(&mut st.target);
        slots.admit_from_pending(&mut st.target, max_ctx, &mut pending);
        if slots.active_count() > 0 {
            slots.step_once(&mut st.target, max_ctx, &mut vvals, &mut vids);
        } else if let Some(item) = pending.pop_front() {
            finish_pending(
                item,
                Err(
                    EngineError::InvalidKvPlan("prompt exceeds shared KV page pool")
                        .into_server_error(),
                ),
            );
        }
    }
}

impl<T: CausalTarget> ManagedCausalEngine<T> {
    fn spawn_worker(
        st: EngineState<T>,
        info: ModelRuntimeInfo,
        load_ms: f64,
    ) -> Result<Self, EngineError> {
        let max_ctx = info.max_ctx.max(0) as usize;
        let (tx, rx) = std_mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("xedeek-gpu".into())
            .spawn(move || causal_worker_loop(st, max_ctx, &rx))
            .map_err(|e| EngineError::Runtime(format!("failed to spawn xedeek-gpu thread: {e}")))?;
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            worker: Some(worker),
            in_flight: Arc::new(AtomicUsize::new(0)),
            info,
            load_ms,
        })
    }

    /// Wraps `target` without a shared `DFlash2Runner`, returning an error if the
    /// dedicated `xedeek-gpu` OS worker thread cannot be spawned.
    pub fn try_new(target: T) -> Result<Self, EngineError> {
        let (info, load_ms) = (target.runtime_info(), target.load_ms());
        Self::spawn_worker(
            EngineState {
                target,
                dflash2: None,
                structured_cache: StructuredOutputCache::new(),
            },
            info,
            load_ms,
        )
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
        let spec = DFlashSpecState::new(dflash2, cfg);
        Self::spawn_worker(
            EngineState {
                target,
                dflash2: Some(spec),
                structured_cache: StructuredOutputCache::new(),
            },
            info,
            load_ms,
        )
    }

    fn send_cmd(&self, cmd: CausalGpuCmd<T>) -> Result<(), EngineError> {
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
        make_cmd: impl FnOnce(std_mpsc::SyncSender<Result<R, EngineError>>) -> CausalGpuCmd<T>,
    ) -> Result<R, EngineError> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.send_cmd(make_cmd(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| EngineError::Runtime("xedeek-gpu worker exited".into()))?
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
        self.rpc(|reply| CausalGpuCmd::EnterIdle { reply })
    }

    /// Clears target-owned prefix caches.
    pub fn clear_prefix_cache(&self) -> Result<(), EngineError> {
        self.rpc(|reply| CausalGpuCmd::ClearPrefixCache { reply })
    }

    /// Attaches per-token decoded UTF-8/byte vocabulary pieces used by `response_format: json_object`.
    pub fn set_vocab_pieces(&self, vocab: Arc<Vec<Vec<u8>>>) -> Result<(), EngineError> {
        self.rpc(|reply| CausalGpuCmd::SetVocabPieces { vocab, reply })
    }

    /// Runs `f` with exclusive mutable access to the underlying `CausalTarget`.
    pub fn with_target_mut<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> Result<R, EngineError> + Send + 'static,
    ) -> Result<R, EngineError> {
        let (val_tx, val_rx) = std_mpsc::sync_channel(1);
        self.rpc(|reply| CausalGpuCmd::WithTargetMut {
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
        let guard = CausalInFlightGuard::acquire(&self.in_flight);
        let ids = prompt_ids.to_vec();
        self.rpc(|reply| CausalGpuCmd::ForwardGreedyParity {
            prompt_ids: ids,
            gen_steps,
            reply,
            _guard: guard,
        })
    }
}

#[async_trait]
impl<T: CausalTarget> InferenceEngine for ManagedCausalEngine<T> {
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
                "prompt length {} exceeds max_ctx {max_ctx}",
                req.prompt_ids.len()
            )));
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        let guard = CausalInFlightGuard::acquire(&self.in_flight);
        self.send_cmd(CausalGpuCmd::Generate {
            req: Box::new(req),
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

fn run_standard<T: CausalTarget>(
    target: &mut T,
    structured_cache: &mut StructuredOutputCache,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let greedy = req.sampling.is_pure_greedy();
    let max_restore = if greedy {
        req.prompt_ids.len()
    } else {
        req.prompt_ids.len().saturating_sub(1)
    };
    let t_pre = Instant::now();
    let restore = target.try_restore_prefix(&req.prompt_ids, max_restore, !greedy)?;
    if restore.cached_tokens == 0 {
        target.reset_state()?;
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

    let (mut sampler, mut recent) = (
        ConstrainedSampler::from_cache(req.sampling.clone(), structured_cache, req.eos_id)?,
        req.prompt_ids.clone(),
    );
    let (argmax_tok, logits_opt) = if restore.cached_tokens == req.prompt_ids.len() {
        (restore.exact_next_token.unwrap_or(0), None)
    } else {
        let cps = crate::kv::build_checkpoints(
            req.prompt_ids.len(),
            restore.cached_tokens,
            0,
            &req.cache_plan,
        );
        let mut off = restore.cached_tokens;
        for cp in cps {
            target.prefill(&req.prompt_ids[off..cp], off, false, false)?;
            let _ = target.save_prefix_checkpoint(&req.prompt_ids[..cp]);
            off = cp;
        }
        let res = target.prefill(&req.prompt_ids[off..], off, true, !greedy)?;
        let _ = target.save_prefix_checkpoint(&req.prompt_ids);
        res
    };
    metrics.prefill_ms = if restore.cached_tokens == req.prompt_ids.len() {
        restore.restore_ms
    } else {
        t_pre.elapsed().as_secs_f64() * 1000.0
    };

    let t_dec = Instant::now();
    let (mut cur_tok, first_lp) = if greedy {
        (argmax_tok, None)
    } else if let Some(mut l) = logits_opt {
        sampler.sample_with_logprob(&mut l, &recent)
    } else {
        (argmax_tok, None)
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
    let (mut pos, mut hit_eos) = (
        req.prompt_ids.len(),
        req.is_eos_token(cur_tok) || (!req.has_eos() && sampler.is_grammar_complete()),
    );
    while !hit_eos && !metrics.cancelled && metrics.generated.len() < max_gen {
        if cancel.is_cancelled() {
            metrics.cancelled = true;
            break;
        }
        let (next_argmax, next_logits) = target.decode_one(cur_tok, pos, !greedy)?;
        let (next_tok, next_lp) = if greedy {
            (next_argmax, None)
        } else if let Some(mut l) = next_logits {
            sampler.sample_with_logprob(&mut l, &recent)
        } else {
            (next_argmax, None)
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
        cur_tok = next_tok;
        pos += 1;
        hit_eos = req.is_eos_token(cur_tok) || (!req.has_eos() && sampler.is_grammar_complete());
    }
    metrics.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    metrics.tok_s = crate::compute_decode_tok_s(metrics.generated.len(), metrics.decode_ms);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_runtime::api::PromptCachePlan;
    use xedeek_runtime::sampler::SamplingParams;

    struct FakeTarget {
        idle_calls: usize,
        reset_calls: usize,
    }

    impl CausalTarget for FakeTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "fake".into(),
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            12.5
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            self.idle_calls += 1;
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.reset_calls += 1;
            Ok(())
        }
        fn prefill(
            &mut self,
            prompt: &[i32],
            _: usize,
            _: bool,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            let tok = prompt.last().copied().unwrap_or(0) + 1;
            Ok((tok, want.then(|| vec![0.0; 16])))
        }
        fn decode_one(
            &mut self,
            tok: i32,
            _: usize,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            Ok((tok + 1, None))
        }
    }

    #[test]
    fn managed_causal_engine_drives_parity_streaming_and_idle() {
        let eng = ManagedCausalEngine::new(FakeTarget {
            idle_calls: 0,
            reset_calls: 0,
        });
        assert_eq!(eng.load_ms(), 12.5);
        let p = eng.forward_greedy_parity(&[10, 20], 3).unwrap();
        assert_eq!(p.generated_ids, vec![21, 22, 23]);
        assert_eq!(p.prefill_last_logits.len(), 16);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::channel(8);
        let cancel = CancellationToken::new();
        let req = GenerateRequest {
            prompt_ids: vec![5, 6],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 4,
            eos_id: 9,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };
        let m = rt.block_on(eng.generate(req, tx, cancel)).unwrap();
        assert_eq!(m.generated, vec![7, 8, 9]);
        let mut streamed = Vec::new();
        while let Ok(b) = rx.try_recv() {
            streamed.extend(b.tokens);
        }
        assert_eq!(streamed, vec![7, 8, 9]);
        eng.enter_idle().unwrap();
        eng.with_target_mut(|t| {
            assert_eq!(t.idle_calls, 2);
            assert_eq!(t.reset_calls, 2);
            assert_eq!(t.max_ctx(), 64);
            Ok(())
        })
        .unwrap();
    }

    type LifecycleLog = Arc<Mutex<Vec<(&'static str, std::thread::ThreadId, Option<String>)>>>;

    struct LifecycleTarget {
        events: LifecycleLog,
        gate: Option<(std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>)>,
    }

    impl LifecycleTarget {
        fn record(&self, op: &'static str) {
            let cur = std::thread::current();
            self.events
                .lock()
                .unwrap()
                .push((op, cur.id(), cur.name().map(str::to_owned)));
        }
    }

    impl Drop for LifecycleTarget {
        fn drop(&mut self) {
            self.record("drop");
        }
    }

    impl CausalTarget for LifecycleTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "lifecycle".into(),
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            1.0
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            self.record("enter_idle");
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.record("reset_state");
            Ok(())
        }
        fn prefill(
            &mut self,
            prompt: &[i32],
            _: usize,
            _: bool,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.record("prefill");
            if let Some((entered, release)) = self.gate.take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok((prompt.last().copied().unwrap_or(0) + 1, None))
        }
        fn decode_one(
            &mut self,
            tok: i32,
            _: usize,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.record("decode_one");
            Ok((tok + 1, None))
        }
    }

    #[test]
    fn xedeek_gpu_thread_lifecycle_generate_idle_and_drop() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
        let (release_tx, release_rx) = std_mpsc::sync_channel(1);
        let eng = Arc::new(ManagedCausalEngine::new(LifecycleTarget {
            events: Arc::clone(&events),
            gate: Some((entered_tx, release_rx)),
        }));

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (tx, _rx) = mpsc::channel(8);
        let cancel = CancellationToken::new();
        let req = GenerateRequest {
            prompt_ids: vec![1, 2],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 2,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };

        let eng_bg = Arc::clone(&eng);
        let gen_handle =
            std::thread::spawn(move || rt.block_on(eng_bg.generate(req, tx, cancel)).unwrap());
        entered_rx.recv().unwrap();

        // While generate is in-flight, enter_idle() must be a non-blocking no-op.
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
        let metrics = gen_handle.join().unwrap();
        assert_eq!(metrics.generated, vec![3, 4]);

        // Once idle, enter_idle() runs on the dedicated xedeek-gpu thread.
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

    struct ConcurrentBatchedTarget {
        max_batch_observed: Arc<AtomicUsize>,
        prefill_gate: Option<(std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>)>,
    }

    impl CausalTarget for ConcurrentBatchedTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "fake-cb".into(),
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            1.0
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn prefill(
            &mut self,
            prompt: &[i32],
            _: usize,
            _: bool,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            Ok((prompt.last().copied().unwrap_or(0) + 1, None))
        }
        fn decode_one(
            &mut self,
            tok: i32,
            _: usize,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            Ok((tok + 1, None))
        }
        fn max_batch_size(&self) -> usize {
            2
        }
        fn reset_slot(&mut self, _slot: usize) -> Result<(), EngineError> {
            Ok(())
        }
        fn prefill_chunk_slot(
            &mut self,
            _slot: usize,
            chunk: &[i32],
            _: usize,
            _: bool,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            if let Some((entered, release)) = self.prefill_gate.take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok((chunk.last().copied().unwrap_or(0) + 1, None))
        }
        fn decode_batch_topk64(
            &mut self,
            slots: &[usize],
            tokens: &[i32],
            _positions: &[usize],
            out_vals: &mut [f32],
            out_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            self.max_batch_observed
                .fetch_max(slots.len(), Ordering::AcqRel);
            for i in 0..slots.len() {
                out_vals[i * LM_VERIFY_TOPK] = 1.0;
                out_ids[i * LM_VERIFY_TOPK] = tokens[i] + 1;
            }
            Ok(())
        }
    }

    #[test]
    fn managed_causal_engine_batches_concurrent_requests_on_xedeek_gpu_thread() {
        let max_batch = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
        let (release_tx, release_rx) = std_mpsc::sync_channel(1);
        let eng = Arc::new(ManagedCausalEngine::new(ConcurrentBatchedTarget {
            max_batch_observed: Arc::clone(&max_batch),
            prefill_gate: Some((entered_tx, release_rx)),
        }));

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let req1 = GenerateRequest {
            prompt_ids: vec![10, 11],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 4,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };
        let req2 = GenerateRequest {
            prompt_ids: vec![100, 101],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 4,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };

        let (m1, m2, ()) = rt.block_on(async {
            let (tx1, _rx1) = mpsc::channel(8);
            let (tx2, _rx2) = mpsc::channel(8);
            let f1 = eng.generate(req1, tx1, CancellationToken::new());
            let f2 = eng.generate(req2, tx2, CancellationToken::new());
            let releaser = async {
                entered_rx.recv().unwrap();
                release_tx.send(()).unwrap();
            };
            tokio::join!(f1, f2, releaser)
        });
        let (m1, m2) = (m1.unwrap(), m2.unwrap());

        assert_eq!(m1.generated, vec![12, 13, 14, 15]);
        assert_eq!(m2.generated, vec![102, 103, 104, 105]);
        assert_eq!(max_batch.load(Ordering::Acquire), 2);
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

        // Fill channel, then cancel: must return false immediately without blocking.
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

        // Closed receiver returns false even when not cancelled.
        let (tx2, rx2) = mpsc::channel(1);
        drop(rx2);
        assert!(!send_stream_event(
            &tx2,
            TokenBatch::from_tokens(vec![4]),
            &CancellationToken::new()
        ));

        let srv_err = EngineError::InvalidInput("bad draft_k".into()).into_server_error();
        assert!(matches!(srv_err, InferenceError::InvalidRequest(msg) if msg == "bad draft_k"));
    }

    struct LogitJsonTarget {
        step: usize,
    }

    impl CausalTarget for LogitJsonTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "logit-json-fake".into(),
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            1.0
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.step = 0;
            Ok(())
        }
        fn prefill(
            &mut self,
            _: &[i32],
            _: usize,
            _: bool,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.step = 0;
            // Vocab: 0="{", 1="}", 2="\"a\"", 3=":", 4="1", 5="JUNK", 6=EOS
            // Deliberately put highest logit on JUNK (5) to prove StructuredOutputMask suppresses it!
            let logits = vec![4.0, 1.0, 2.0, 0.5, 0.2, 9.0, -1.0];
            Ok((5, want.then_some(logits)))
        }
        fn decode_one(
            &mut self,
            _: i32,
            _: usize,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.step += 1;
            let logits = match self.step {
                1 => vec![0.0, 0.1, 5.0, 0.2, 0.0, 9.0, -1.0], // prefers "\"a\"" over "}"
                2 => vec![0.0, 0.1, 0.2, 5.0, 0.0, 9.0, -1.0], // prefers ":"
                3 => vec![0.0, 0.1, 0.2, 0.0, 5.0, 9.0, -1.0], // prefers "1"
                _ => vec![0.0, 5.0, 0.1, 0.0, 0.0, 9.0, 2.0],  // prefers "}" then EOS
            };
            Ok((5, want.then_some(logits)))
        }
    }

    #[test]
    fn managed_causal_engine_emits_logprobs_and_enforces_json_object_mask() {
        let eng = ManagedCausalEngine::new(LogitJsonTarget { step: 0 });
        let vocab = Arc::new(vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"\"a\"".to_vec(),
            b":".to_vec(),
            b"1".to_vec(),
            b"JUNK".to_vec(),
            Vec::new(), // 6 = EOS
        ]);
        eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (tx, mut rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let mut sampling = SamplingParams::greedy();
        sampling.logprobs = Some(2);
        sampling.response_format = xedeek_runtime::api::ResponseFormatMode::JsonObject;

        let req = GenerateRequest {
            prompt_ids: vec![1, 2],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 8,
            eos_id: 6,
            stop_token_ids: Vec::new(),
            sampling,
            multimodal_inputs: Vec::new(),
        };
        let metrics = rt.block_on(eng.generate(req, tx, cancel)).unwrap();
        // Expect exact sequence: "{", "\"a\"", ":", "1", "}", EOS(6)
        assert_eq!(metrics.generated, vec![0, 2, 3, 4, 1, 6]);

        let mut batches = Vec::new();
        while let Ok(b) = rx.try_recv() {
            batches.push(b);
        }
        assert_eq!(batches.len(), 6);
        assert_eq!(batches[0].tokens, vec![0]);
        assert_eq!(batches[0].logprobs.len(), 1);
        assert_eq!(batches[0].logprobs[0].token_id, 0);
        assert!(batches[0].logprobs[0].logprob <= 0.0);
        assert_eq!(batches[0].logprobs[0].top_logprobs.len(), 1); // only "{" was valid!

        // Reconstruct generated JSON (excluding EOS) and assert valid RFC 8259 JSON object.
        let json_bytes: Vec<u8> = metrics
            .generated
            .iter()
            .copied()
            .filter(|&id| id != 6)
            .flat_map(|id| vocab[id as usize].iter().copied())
            .collect();
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed, serde_json::json!({ "a": 1 }));
    }

    struct LogitSchemaTarget {
        step: usize,
    }

    impl CausalTarget for LogitSchemaTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                max_ctx: 64,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            1.0
        }
        fn max_ctx(&self) -> usize {
            64
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.step = 0;
            Ok(())
        }
        fn prefill(
            &mut self,
            _: &[i32],
            _: usize,
            _: bool,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.step = 0;
            // Vocab:
            // 0="{", 1="}", 2="\"status\"", 3="\"code\"", 4="\"extra\"", 5=":", 6=",",
            // 7="\"ok\"", 8="\"bad\"", 9="1", 10="JUNK", 11=EOS
            // Deliberately score JUNK(10), "extra"(4), "bad"(8) highest to prove schema masking!
            let logits = vec![3.0, 1.0, 2.0, 2.0, 8.0, 0.5, 0.5, 1.0, 8.0, 0.5, 9.0, -1.0];
            Ok((10, want.then_some(logits)))
        }
        fn decode_one(
            &mut self,
            _: i32,
            _: usize,
            want: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.step += 1;
            let logits = vec![0.5, 4.0, 3.0, 2.5, 8.0, 3.0, 3.0, 2.0, 8.0, 2.0, 9.0, 1.0];
            Ok((10, want.then_some(logits)))
        }
    }

    #[test]
    fn managed_causal_engine_enforces_json_schema_required_fields_and_enum() {
        let eng = ManagedCausalEngine::new(LogitSchemaTarget { step: 0 });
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
            Vec::new(), // 11 = EOS
        ]);
        eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok"] },
                "code": { "type": "integer" }
            },
            "required": ["status", "code"],
            "additionalProperties": false
        });
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let make_req = || {
            let mut sampling = SamplingParams::greedy();
            sampling.response_format =
                xedeek_runtime::api::ResponseFormatMode::JsonSchema(schema.clone());
            GenerateRequest {
                prompt_ids: vec![1, 2],
                cache_plan: PromptCachePlan::default(),
                max_tokens: 16,
                eos_id: 11,
                stop_token_ids: Vec::new(),
                sampling,
                multimodal_inputs: Vec::new(),
            }
        };
        let decode_json = |generated: &[i32]| -> serde_json::Value {
            let json_bytes: Vec<u8> = generated
                .iter()
                .copied()
                .filter(|&id| id != 11)
                .flat_map(|id| vocab[id as usize].iter().copied())
                .collect();
            serde_json::from_slice(&json_bytes).unwrap()
        };

        // First request builds and caches StructuredOutputFactory; second reuses the cached trie.
        let (tx1, _rx1) = mpsc::channel(32);
        let m1 = rt
            .block_on(eng.generate(make_req(), tx1, CancellationToken::new()))
            .unwrap();
        assert_eq!(
            decode_json(&m1.generated),
            serde_json::json!({ "status": "ok", "code": 1 })
        );

        let (tx2, _rx2) = mpsc::channel(32);
        let m2 = rt
            .block_on(eng.generate(make_req(), tx2, CancellationToken::new()))
            .unwrap();
        assert_eq!(
            decode_json(&m2.generated),
            serde_json::json!({ "status": "ok", "code": 1 })
        );
    }
}
