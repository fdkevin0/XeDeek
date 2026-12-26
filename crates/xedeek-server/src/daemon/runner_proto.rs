//! Internal Unix Domain Socket (UDS) NDJSON protocol between the `xedeek serve` daemon
//! and isolated per-model runner child processes.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::control_routes::bind_control_uds;
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, MultimodalSpanKey, TokenBatch,
};
use crate::lifecycle::RunnerControl;
use crate::openai::sanitize_logprob;
use crate::session::SessionConfig;
use crate::{read_unpoison, write_unpoison};

pub use crate::control_routes::{UdsHttpClient, UdsNdjsonStream};

/// Maximum size of a single NDJSON command line read by the runner (`128 MiB`).
const MAX_RUNNER_LINE_BYTES: u64 = 128 * 1024 * 1024;

/// Readiness and metadata payload returned by the runner `ready` RPC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerReadyInfo {
    /// Logical model identifier loaded by this runner.
    pub model_id: String,
    /// Static model and VRAM capacity metadata.
    pub runtime_info: ModelRuntimeInfo,
    /// Effective per-session inference limits.
    pub session_cfg: SessionConfig,
    /// Whether background mmap page-cache prewarming has completed.
    pub prewarm_complete: bool,
}

/// Single NDJSON frame streamed during a runner `generate` RPC.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum GenerateStreamFrame {
    /// Incremental batch of newly generated token IDs.
    Tokens(TokenBatch),
    /// Terminal generation metrics on completion.
    Done(Box<GenMetrics>),
    /// Cached prefix covering skipped multimodal images was evicted before execution.
    PrefixEvicted {
        /// Required cached prefix length in tokens.
        required: usize,
        /// Actual restored prefix length in tokens.
        actual: usize,
    },
    /// Engine execution error.
    Error(String),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum RunnerCommand {
    Ready,
    PrefixCacheMatchLen {
        prompt_ids: Vec<i32>,
        #[serde(default)]
        multimodal_spans: Vec<MultimodalSpanKey>,
        need_logits: bool,
    },
    Generate {
        req: Box<GenerateRequest>,
    },
    EnterIdle,
    Shutdown {
        force: bool,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
enum RunnerReply<T> {
    Ok(T),
    Error(String),
}

async fn write_ndjson_line<W: AsyncWriteExt + Unpin, T: Serialize>(
    writer: &mut W,
    value: &T,
) -> std::io::Result<()> {
    let mut bytes = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    bytes.push(b'\n');
    writer.write_all(&bytes).await?;
    writer.flush().await
}

fn sanitize_batch_logprobs(mut batch: TokenBatch) -> TokenBatch {
    for entry in &mut batch.logprobs {
        entry.logprob = sanitize_logprob(entry.logprob);
        for (_, alt_lp) in &mut entry.top_logprobs {
            *alt_lp = sanitize_logprob(*alt_lp);
        }
    }
    batch
}

// --- Runner Server Side ---

/// Shared state for the runner's internal UDS NDJSON server.
pub struct InternalRunnerState {
    model_id: String,
    engine: Arc<dyn InferenceEngine>,
    session_cfg: SessionConfig,
    on_enter_idle: Arc<dyn Fn() -> Result<(), InferenceError> + Send + Sync>,
    draining: AtomicBool,
    active_generations: AtomicUsize,
    drain_notify: Notify,
    shutdown: CancellationToken,
}

impl std::fmt::Debug for InternalRunnerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InternalRunnerState")
            .field("model_id", &self.model_id)
            .field("session_cfg", &self.session_cfg)
            .field("draining", &self.draining.load(Ordering::Relaxed))
            .field(
                "active_generations",
                &self.active_generations.load(Ordering::Relaxed),
            )
            .field("shutdown", &self.shutdown.is_cancelled())
            .finish_non_exhaustive()
    }
}

struct ActiveGenerationGuard(Arc<InternalRunnerState>);

impl Drop for ActiveGenerationGuard {
    fn drop(&mut self) {
        if self.0.active_generations.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.drain_notify.notify_waiters();
        }
    }
}

impl InternalRunnerState {
    /// Creates a new [`InternalRunnerState`] with a default no-op `enter_idle` hook.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        engine: Arc<dyn InferenceEngine>,
        session_cfg: SessionConfig,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            engine,
            session_cfg,
            on_enter_idle: Arc::new(|| Ok(())),
            draining: AtomicBool::new(false),
            active_generations: AtomicUsize::new(0),
            drain_notify: Notify::new(),
            shutdown: CancellationToken::new(),
        }
    }

    fn begin_generation(self: &Arc<Self>) -> Option<ActiveGenerationGuard> {
        if self.draining.load(Ordering::Acquire) || self.shutdown.is_cancelled() {
            return None;
        }
        self.active_generations.fetch_add(1, Ordering::AcqRel);
        let guard = ActiveGenerationGuard(Arc::clone(self));
        if self.draining.load(Ordering::Acquire) || self.shutdown.is_cancelled() {
            return None;
        }
        Some(guard)
    }

    fn begin_drain(&self) {
        self.draining.store(true, Ordering::Release);
    }

    fn finish_graceful_shutdown(self: &Arc<Self>) {
        if self.active_generations.load(Ordering::Acquire) == 0 {
            self.trigger_shutdown();
            return;
        }
        let state = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let notified = state.drain_notify.notified();
                if state.active_generations.load(Ordering::Acquire) == 0 {
                    state.trigger_shutdown();
                    break;
                }
                tokio::select! {
                    biased;
                    () = state.shutdown.cancelled() => break,
                    () = notified => {}
                }
            }
        });
    }

    /// Installs a custom synchronous hook invoked on `enter_idle`.
    #[must_use]
    pub fn with_enter_idle(
        mut self,
        hook: impl Fn() -> Result<(), InferenceError> + Send + Sync + 'static,
    ) -> Self {
        self.on_enter_idle = Arc::new(hook);
        self
    }

    /// Triggers graceful shutdown of the internal runner server.
    pub fn trigger_shutdown(&self) {
        self.shutdown.cancel();
    }

    /// Resolves once runner shutdown has been triggered.
    pub async fn wait_for_shutdown(&self) {
        self.shutdown.cancelled().await;
    }

    fn ready_info(&self) -> RunnerReadyInfo {
        RunnerReadyInfo {
            model_id: self.model_id.clone(),
            runtime_info: self.engine.runtime_info(),
            session_cfg: self.session_cfg.clone(),
            prewarm_complete: self.engine.is_prewarm_complete(),
        }
    }

    async fn handle_conn(self: Arc<Self>, stream: UnixStream) {
        let (read_half, mut writer) = stream.into_split();
        let mut reader = BufReader::new(read_half);
        let mut line = String::new();
        let Ok(n) = (&mut reader)
            .take(MAX_RUNNER_LINE_BYTES)
            .read_line(&mut line)
            .await
        else {
            return;
        };
        if n == 0 {
            return;
        }
        let cmd: RunnerCommand = match serde_json::from_str(line.trim()) {
            Ok(c) => c,
            Err(err) => {
                let _ = write_ndjson_line(
                    &mut writer,
                    &RunnerReply::<()>::Error(format!("invalid runner command: {err}")),
                )
                .await;
                return;
            }
        };

        match cmd {
            RunnerCommand::Ready => {
                let _ = write_ndjson_line(&mut writer, &RunnerReply::Ok(self.ready_info())).await;
            }
            RunnerCommand::PrefixCacheMatchLen {
                prompt_ids,
                multimodal_spans,
                need_logits,
            } => {
                let matched = self
                    .engine
                    .prefix_cache_match_len(&prompt_ids, &multimodal_spans, need_logits)
                    .await;
                let _ = write_ndjson_line(&mut writer, &RunnerReply::Ok(matched)).await;
            }
            RunnerCommand::EnterIdle => {
                let hook = Arc::clone(&self.on_enter_idle);
                let reply = match tokio::task::spawn_blocking(move || hook()).await {
                    Ok(Ok(())) => RunnerReply::Ok(()),
                    Ok(Err(err)) => RunnerReply::Error(err.to_string()),
                    Err(e) => RunnerReply::Error(format!("enter_idle task failed: {e}")),
                };
                let _ = write_ndjson_line(&mut writer, &reply).await;
            }
            RunnerCommand::Shutdown { force } => {
                self.begin_drain();
                let _ = write_ndjson_line(&mut writer, &RunnerReply::Ok(())).await;
                if force {
                    self.trigger_shutdown();
                } else {
                    self.finish_graceful_shutdown();
                }
            }
            RunnerCommand::Generate { req } => {
                self.handle_generate_conn(reader.into_inner(), writer, req)
                    .await;
            }
        }
    }

    async fn handle_generate_conn(
        self: Arc<Self>,
        mut read_half: tokio::net::unix::OwnedReadHalf,
        mut writer: tokio::net::unix::OwnedWriteHalf,
        req: Box<GenerateRequest>,
    ) {
        let Some(_active_guard) = self.begin_generation() else {
            let _ = write_ndjson_line(
                &mut writer,
                &GenerateStreamFrame::Error("503 runner is draining or shutting down".into()),
            )
            .await;
            return;
        };
        let (token_tx, mut token_rx) = mpsc::channel::<TokenBatch>(64);
        let child_cancel = self.shutdown.child_token();
        let (engine, engine_cancel) = (Arc::clone(&self.engine), child_cancel.clone());
        let engine_task =
            tokio::spawn(async move { engine.generate(*req, token_tx, engine_cancel).await });

        let mut eof_buf = [0u8; 16];
        let disconnected = tokio::select! {
            biased;
            () = self.shutdown.cancelled() => true,
            () = async {
                while let Ok(1..) = read_half.read(&mut eof_buf).await {}
            } => true,
            result = async {
                while let Some(batch) = token_rx.recv().await {
                    let frame = GenerateStreamFrame::Tokens(sanitize_batch_logprobs(batch));
                    write_ndjson_line(&mut writer, &frame).await?;
                }
                Ok::<_, std::io::Error>(())
            } => result.is_err(),
        };
        if disconnected {
            child_cancel.cancel();
            drop(token_rx);
            let _ = engine_task.await;
            return;
        }
        let terminal = match engine_task.await {
            Ok(Ok(metrics)) => GenerateStreamFrame::Done(Box::new(metrics)),
            Ok(Err(InferenceError::MultimodalPrefixEvicted { required, actual })) => {
                GenerateStreamFrame::PrefixEvicted { required, actual }
            }
            Ok(Err(err)) => GenerateStreamFrame::Error(err.to_string()),
            Err(e) => GenerateStreamFrame::Error(format!("runner engine task panicked: {e}")),
        };
        let _ = write_ndjson_line(&mut writer, &terminal).await;
    }
}

/// Binds a Unix domain socket at `socket_path` and serves the internal NDJSON runner protocol
/// until `state.trigger_shutdown()` (or a `shutdown` RPC) is invoked.
pub async fn serve_internal_runner_uds(
    socket_path: &Path,
    state: Arc<InternalRunnerState>,
) -> std::io::Result<()> {
    let listener = bind_control_uds(socket_path)?;
    serve_internal_runner_listener(listener, socket_path, state).await
}

pub(crate) async fn serve_internal_runner_listener(
    listener: tokio::net::UnixListener,
    socket_path: &Path,
    state: Arc<InternalRunnerState>,
) -> std::io::Result<()> {
    loop {
        tokio::select! {
            biased;
            () = state.wait_for_shutdown() => break,
            accepted = listener.accept() => {
                let (stream, _) = accepted?;
                let st = Arc::clone(&state);
                tokio::spawn(async move {
                    st.handle_conn(stream).await;
                });
            }
        }
    }
    let _ = std::fs::remove_file(socket_path);
    Ok(())
}

// --- Daemon Client Side ---

/// Raw NDJSON-over-UDS client talking to an isolated model runner process.
///
/// Implements [`InferenceEngine`] for streaming token generation and [`RunnerControl`]
/// for idle residency and shutdown.
pub struct UdsRunnerClient {
    socket_path: PathBuf,
    runtime_info: RwLock<ModelRuntimeInfo>,
    prewarm_complete: AtomicBool,
}

impl std::fmt::Debug for UdsRunnerClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UdsRunnerClient")
            .field("socket_path", &self.socket_path)
            .field(
                "prewarm_complete",
                &self.prewarm_complete.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl UdsRunnerClient {
    /// Creates a new [`UdsRunnerClient`] targeting `socket_path`.
    #[must_use]
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            runtime_info: RwLock::new(ModelRuntimeInfo::default()),
            prewarm_complete: AtomicBool::new(true),
        }
    }

    /// Returns the Unix domain socket path targeted by this client.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    async fn connect_and_send(&self, cmd: &RunnerCommand) -> Result<UnixStream, InferenceError> {
        let mut stream = UnixStream::connect(&self.socket_path)
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS connect failed: {e}")))?;
        write_ndjson_line(&mut stream, cmd)
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS write failed: {e}")))?;
        Ok(stream)
    }

    async fn call_unary<Resp: DeserializeOwned>(
        &self,
        cmd: &RunnerCommand,
    ) -> Result<Resp, InferenceError> {
        let stream = self.connect_and_send(cmd).await?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS read failed: {e}")))?;
        if n == 0 {
            return Err(InferenceError::Execution(
                "runner closed UDS connection before replying".into(),
            ));
        }
        match serde_json::from_str::<RunnerReply<Resp>>(line.trim())
            .map_err(|e| InferenceError::Execution(format!("decode runner reply failed: {e}")))?
        {
            RunnerReply::Ok(val) => Ok(val),
            RunnerReply::Error(msg) => Err(InferenceError::Execution(msg)),
        }
    }

    /// Queries runner readiness and caches its runtime metadata locally.
    pub async fn ready(&self) -> Result<RunnerReadyInfo, InferenceError> {
        let info: RunnerReadyInfo = self.call_unary(&RunnerCommand::Ready).await?;
        *write_unpoison(&self.runtime_info) = info.runtime_info.clone();
        self.prewarm_complete
            .store(info.prewarm_complete, Ordering::Release);
        Ok(info)
    }

    /// Instructs the runner to enter low-power GPU idle residency.
    pub async fn enter_idle(&self) -> Result<(), InferenceError> {
        self.call_unary(&RunnerCommand::EnterIdle).await
    }

    /// Instructs the runner to shut down (`force = false` drains in-flight requests first).
    pub async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        self.call_unary(&RunnerCommand::Shutdown { force }).await
    }
}

#[async_trait]
impl RunnerControl for UdsRunnerClient {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        Self::enter_idle(self).await
    }

    async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        Self::shutdown(self, force).await
    }
}

#[async_trait]
impl InferenceEngine for UdsRunnerClient {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        read_unpoison(&self.runtime_info).clone()
    }

    fn is_prewarm_complete(&self) -> bool {
        self.prewarm_complete.load(Ordering::Acquire)
    }

    async fn prefix_cache_match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        self.call_unary::<usize>(&RunnerCommand::PrefixCacheMatchLen {
            prompt_ids: prompt_ids.to_vec(),
            multimodal_spans: multimodal_spans.to_vec(),
            need_logits,
        })
        .await
        .unwrap_or(0)
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let Some(stream) = cancel
            .run_until_cancelled(
                self.connect_and_send(&RunnerCommand::Generate { req: Box::new(req) }),
            )
            .await
        else {
            return Ok(GenMetrics {
                cancelled: true,
                ..Default::default()
            });
        };
        receive_generation(BufReader::new(stream?), tx, cancel).await
    }
}

async fn receive_generation(
    mut reader: impl AsyncBufRead + Unpin,
    tx: mpsc::Sender<TokenBatch>,
    cancel: CancellationToken,
) -> Result<GenMetrics, InferenceError> {
    let mut line = String::new();
    let mut generated = Vec::new();
    loop {
        line.clear();
        let read_res = tokio::select! {
            biased;
            () = cancel.cancelled() => break,
            () = tx.closed() => break,
            res = reader.read_line(&mut line) => res,
        };
        let n = read_res
            .map_err(|e| InferenceError::Execution(format!("UDS stream read error: {e}")))?;
        if n == 0 {
            return Err(InferenceError::Execution(
                "runner UDS stream ended before Done frame".into(),
            ));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<GenerateStreamFrame>(trimmed)
            .map_err(|e| InferenceError::Execution(format!("decode NDJSON frame failed: {e}")))?
        {
            GenerateStreamFrame::Tokens(batch) => {
                let Some(Ok(permit)) = cancel.run_until_cancelled(tx.reserve()).await else {
                    break;
                };
                generated.extend_from_slice(&batch.tokens);
                permit.send(batch);
            }
            GenerateStreamFrame::Done(metrics) => return Ok(*metrics),
            GenerateStreamFrame::PrefixEvicted { required, actual } => {
                return Err(InferenceError::MultimodalPrefixEvicted { required, actual });
            }
            GenerateStreamFrame::Error(msg) => return Err(InferenceError::Execution(msg)),
        }
    }
    Ok(GenMetrics {
        generated,
        cancelled: true,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use super::*;

    #[tokio::test]
    async fn cancelled_backpressured_stream_reports_only_forwarded_tokens() {
        let mut frames = Vec::new();
        write_ndjson_line(
            &mut frames,
            &GenerateStreamFrame::Tokens(TokenBatch::from_tokens(vec![12])),
        )
        .await
        .unwrap();
        write_ndjson_line(
            &mut frames,
            &GenerateStreamFrame::Tokens(TokenBatch::from_tokens(vec![34])),
        )
        .await
        .unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        let cancel = CancellationToken::new();
        let mut pump = pin!(receive_generation(frames.as_slice(), tx, cancel.clone()));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(pump.as_mut().poll(&mut cx).is_pending());
        cancel.cancel();
        let result = pump.as_mut().poll(&mut cx).map(|res| {
            let metrics = res.unwrap();
            (metrics.cancelled, metrics.generated)
        });
        assert_eq!(result, Poll::Ready((true, vec![12])));
        assert_eq!(rx.try_recv().unwrap().tokens, [12]);
        assert!(rx.is_closed());
    }

    struct NonFiniteLogprobEngine;

    #[async_trait]
    impl InferenceEngine for NonFiniteLogprobEngine {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo::default()
        }

        async fn generate(
            &self,
            _req: GenerateRequest,
            tx: mpsc::Sender<TokenBatch>,
            _cancel: CancellationToken,
        ) -> Result<GenMetrics, InferenceError> {
            use crate::engine_trait::TokenLogprob;

            tx.send(TokenBatch {
                tokens: vec![7, 8],
                logprobs: vec![
                    TokenLogprob {
                        token_id: 7,
                        logprob: f32::NAN,
                        top_logprobs: vec![(7, f32::NEG_INFINITY), (9, -0.5)],
                    },
                    TokenLogprob {
                        token_id: 8,
                        logprob: f32::INFINITY,
                        top_logprobs: vec![(8, -1.25)],
                    },
                ],
            })
            .await
            .expect("send batch");
            Ok(GenMetrics {
                generated: vec![7, 8],
                ..Default::default()
            })
        }
    }

    #[tokio::test]
    async fn non_finite_logprobs_round_trip_over_uds_ndjson_without_null_error() {
        use crate::engine_trait::{PromptCachePlan, TokenLogprob};
        use xedeek_runtime::sampler::SamplingParams;

        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("runner-nan-lp.sock");
        let state = Arc::new(InternalRunnerState::new(
            "nan-lp-test",
            Arc::new(NonFiniteLogprobEngine),
            SessionConfig::default(),
        ));
        let srv_sock = sock_path.clone();
        let srv_state = Arc::clone(&state);
        let listener = bind_control_uds(&sock_path).expect("bind runner UDS");
        let server_task = tokio::spawn(async move {
            serve_internal_runner_listener(listener, &srv_sock, srv_state).await
        });

        let client = UdsRunnerClient::new(&sock_path);
        let ready = client.ready().await.expect("runner ready");
        assert_eq!(ready.model_id, "nan-lp-test");
        let req = GenerateRequest {
            prompt_ids: vec![1, 2],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 2,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams {
                logprobs: Some(2),
                ..SamplingParams::greedy()
            },
            multimodal_inputs: Vec::new(),
        };
        let (tx, mut rx) = mpsc::channel(4);
        let metrics = client
            .generate(req, tx, CancellationToken::new())
            .await
            .expect("UDS generate must not fail on non-finite logprobs");
        let batch = rx.recv().await.expect("token batch");
        assert_eq!(metrics.generated, vec![7, 8]);
        assert_eq!(batch.tokens, vec![7, 8]);
        assert_eq!(
            batch.logprobs,
            vec![
                TokenLogprob {
                    token_id: 7,
                    logprob: -9999.0,
                    top_logprobs: vec![(7, -9999.0), (9, -0.5)],
                },
                TokenLogprob {
                    token_id: 8,
                    logprob: -9999.0,
                    top_logprobs: vec![(8, -1.25)],
                },
            ]
        );

        client.shutdown(true).await.expect("shutdown");
        server_task.await.expect("join").expect("serve");
    }

    struct EvictingProbeEngine {
        matched_len: usize,
        evict_first: AtomicBool,
    }

    #[async_trait]
    impl InferenceEngine for EvictingProbeEngine {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo::default()
        }

        async fn prefix_cache_match_len(
            &self,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            _need_logits: bool,
        ) -> usize {
            if multimodal_spans.len() == 1 && prompt_ids.len() >= self.matched_len {
                self.matched_len
            } else {
                0
            }
        }

        async fn generate(
            &self,
            req: GenerateRequest,
            tx: mpsc::Sender<TokenBatch>,
            _cancel: CancellationToken,
        ) -> Result<GenMetrics, InferenceError> {
            use crate::engine_trait::MultimodalPayload;

            let has_skip = req
                .multimodal_inputs
                .iter()
                .any(|m| matches!(m.payload, MultimodalPayload::CachedPrefixSkip));
            if has_skip && self.evict_first.swap(false, Ordering::AcqRel) {
                return Err(InferenceError::MultimodalPrefixEvicted {
                    required: 8,
                    actual: 0,
                });
            }
            tx.send(TokenBatch::from_tokens(vec![42]))
                .await
                .expect("send tok");
            Ok(GenMetrics {
                generated: vec![42],
                ..Default::default()
            })
        }
    }

    #[tokio::test]
    async fn uds_roundtrips_prefix_cache_match_len_and_prefix_evicted_frame() {
        use crate::engine_trait::{MultimodalEmbedding, MultimodalPayload, PromptCachePlan};
        use xedeek_runtime::sampler::SamplingParams;

        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("runner-mm-probe.sock");
        let state = Arc::new(InternalRunnerState::new(
            "mm-probe-test",
            Arc::new(EvictingProbeEngine {
                matched_len: 10,
                evict_first: AtomicBool::new(true),
            }),
            SessionConfig::default(),
        ));
        let srv_sock = sock_path.clone();
        let srv_state = Arc::clone(&state);
        let listener = bind_control_uds(&sock_path).expect("bind runner UDS");
        let server_task = tokio::spawn(async move {
            serve_internal_runner_listener(listener, &srv_sock, srv_state).await
        });

        let client = UdsRunnerClient::new(&sock_path);
        let span = MultimodalSpanKey {
            token_offset: 2,
            num_tokens: 4,
            grid_thw: [1, 4, 4],
            content_hash: [0xCC; 16],
        };
        let prompt: Vec<i32> = (0..12).collect();
        assert_eq!(
            client.prefix_cache_match_len(&prompt, &[span], false).await,
            10
        );
        assert_eq!(client.prefix_cache_match_len(&prompt, &[], false).await, 0);

        let skip_req = GenerateRequest {
            prompt_ids: prompt.clone(),
            cache_plan: PromptCachePlan::default(),
            max_tokens: 2,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: vec![MultimodalEmbedding {
                token_offset: 2,
                grid_thw: [1, 4, 4],
                content_hash: [0xCC; 16],
                payload: MultimodalPayload::CachedPrefixSkip,
            }],
        };
        let (tx1, _rx1) = mpsc::channel(4);
        let err = client
            .generate(skip_req, tx1, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            InferenceError::MultimodalPrefixEvicted {
                required: 8,
                actual: 0
            }
        ));

        let retry_req = GenerateRequest {
            prompt_ids: prompt,
            cache_plan: PromptCachePlan::default(),
            max_tokens: 2,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: vec![MultimodalEmbedding {
                token_offset: 2,
                grid_thw: [1, 4, 4],
                content_hash: [0xCC; 16],
                payload: MultimodalPayload::Encoded(Arc::from([1u16; 8])),
            }],
        };
        let (tx2, mut rx2) = mpsc::channel(4);
        let metrics = client
            .generate(retry_req, tx2, CancellationToken::new())
            .await
            .expect("retry succeeds");
        assert_eq!(metrics.generated, vec![42]);
        assert_eq!(rx2.recv().await.unwrap().tokens, vec![42]);

        client.shutdown(true).await.expect("shutdown");
        server_task.await.expect("join").expect("serve");
    }
}
