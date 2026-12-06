//! Internal Unix Domain Socket (UDS) protocol between the `xedeek serve` daemon
//! and isolated per-model runner child processes.
//!
//! Provides:
//! - Shared wire types ([`RunnerReadyInfo`], [`GenerateRequest`],
//!   [`GenerateStreamFrame`], [`InternalShutdownRequest`]).
//! - Runner-side Axum server ([`build_internal_runner_router`], [`serve_internal_runner_uds`])
//!   that streams NDJSON token frames and cancels the engine's [`CancellationToken`]
//!   immediately upon client disconnect.
//! - Daemon-side UDS HTTP/1.1 client ([`UdsRunnerClient`]) implementing both
//!   [`InferenceEngine`] and [`RunnerControl`].

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};

use async_trait::async_trait;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::Stream;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::control_routes::bind_control_uds;
use crate::engine_trait::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, TokenBatch,
};
use crate::lifecycle::RunnerControl;
use crate::session::SessionConfig;
use crate::{read_unpoison, write_unpoison};

/// Readiness and metadata payload returned by `GET /internal/ready`.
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

/// Single NDJSON frame streamed from `POST /internal/generate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum GenerateStreamFrame {
    /// Incremental batch of newly generated token IDs.
    Tokens(TokenBatch),
    /// Terminal generation metrics on completion.
    Done(Box<GenMetrics>),
    /// Engine execution error.
    Error(String),
}

/// Optional request body for `POST /internal/shutdown`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InternalShutdownRequest {
    /// When `true`, abort any in-flight generation immediately.
    #[serde(default)]
    pub force: bool,
}

/// Simple acknowledgment payload returned by `/internal/enter-idle` and `/internal/shutdown`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InternalAckResponse {
    /// Status string (e.g., `"idle"` or `"shutting_down"`).
    pub status: String,
}

// --- Runner Server Side ---

/// Shared state for the runner's internal UDS HTTP server.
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
        let guard = ActiveGenerationGuard {
            state: Arc::clone(self),
        };
        if self.draining.load(Ordering::Acquire) || self.shutdown.is_cancelled() {
            drop(guard);
            return None;
        }
        Some(guard)
    }

    fn request_graceful_shutdown(self: &Arc<Self>) {
        self.draining.store(true, Ordering::Release);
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

    /// Installs a custom synchronous hook invoked on `POST /internal/enter-idle`.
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

    fn spawn_engine_generation(
        &self,
        gen_req: GenerateRequest,
        token_tx: mpsc::Sender<TokenBatch>,
    ) -> (
        CancellationToken,
        tokio::task::JoinHandle<Result<GenMetrics, InferenceError>>,
    ) {
        let child_cancel = self.shutdown.child_token();
        let engine = Arc::clone(&self.engine);
        let engine_cancel = child_cancel.clone();
        let handle =
            tokio::spawn(async move { engine.generate(gen_req, token_tx, engine_cancel).await });
        (child_cancel, handle)
    }

    async fn run_enter_idle(&self) -> Result<Result<(), InferenceError>, tokio::task::JoinError> {
        let hook = Arc::clone(&self.on_enter_idle);
        tokio::task::spawn_blocking(move || hook()).await
    }
}

/// Builds the runner-side internal Axum [`Router`] exposing `/internal/ready`,
/// `/internal/generate`, `/internal/enter-idle`, and `/internal/shutdown`.
pub fn build_internal_runner_router(state: Arc<InternalRunnerState>) -> Router {
    Router::new()
        .route("/internal/ready", get(handle_internal_ready))
        .route(
            "/internal/generate",
            post(handle_internal_generate).layer(DefaultBodyLimit::max(128 * 1024 * 1024)),
        )
        .route("/internal/enter-idle", post(handle_internal_enter_idle))
        .route("/internal/shutdown", post(handle_internal_shutdown))
        .with_state(state)
}

/// Binds a Unix domain socket at `socket_path` and serves the internal runner router
/// until `state.trigger_shutdown()` (or `POST /internal/shutdown`) is invoked.
pub async fn serve_internal_runner_uds(
    socket_path: &Path,
    state: Arc<InternalRunnerState>,
) -> std::io::Result<()> {
    let listener = bind_control_uds(socket_path)?;
    let app = build_internal_runner_router(Arc::clone(&state));
    let serve_res = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            state.wait_for_shutdown().await;
        })
        .await;
    let _ = std::fs::remove_file(socket_path);
    serve_res
}

struct ActiveGenerationGuard {
    state: Arc<InternalRunnerState>,
}

impl Drop for ActiveGenerationGuard {
    fn drop(&mut self) {
        if self.state.active_generations.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.drain_notify.notify_waiters();
        }
    }
}

async fn handle_internal_ready(
    State(state): State<Arc<InternalRunnerState>>,
) -> Json<RunnerReadyInfo> {
    Json(state.ready_info())
}

/// Stream wrapper that cancels `cancel` immediately if the HTTP response body is
/// dropped (e.g., on client disconnect) before reaching stream completion.
struct CancelOnDropStream {
    inner: ReceiverStream<Result<Bytes, Infallible>>,
    cancel: CancellationToken,
    finished: bool,
}

impl Stream for CancelOnDropStream {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            self.finished = true;
        }
        poll
    }
}

impl Drop for CancelOnDropStream {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

fn encode_ndjson_frame(frame: &GenerateStreamFrame) -> Bytes {
    let mut line = serde_json::to_string(frame).unwrap_or_else(|_| {
        r#"{"type":"error","data":"failed to serialize stream frame"}"#.to_owned()
    });
    line.push('\n');
    Bytes::from(line)
}

async fn handle_internal_generate(
    State(state): State<Arc<InternalRunnerState>>,
    raw_body: Bytes,
) -> Response {
    let Some(active_guard) = state.begin_generation() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "runner is draining or shutting down" })),
        )
            .into_response();
    };

    let gen_req: GenerateRequest = match serde_json::from_slice(&raw_body) {
        Ok(req) => req,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid generate request: {err}") })),
            )
                .into_response();
        }
    };

    let (frame_tx, frame_rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
    let (token_tx, mut token_rx) = mpsc::channel::<TokenBatch>(64);
    let (child_cancel, engine_task) = state.spawn_engine_generation(gen_req, token_tx);

    let pump_cancel = child_cancel.clone();
    tokio::spawn(async move {
        let _active_guard = active_guard;
        loop {
            tokio::select! {
                biased;

                () = frame_tx.closed() => {
                    pump_cancel.cancel();
                    break;
                }

                maybe_batch = token_rx.recv() => {
                    let Some(batch) = maybe_batch else {
                        break;
                    };
                    let bytes = encode_ndjson_frame(&GenerateStreamFrame::Tokens(batch));
                    if frame_tx.send(Ok(bytes)).await.is_err() {
                        pump_cancel.cancel();
                        break;
                    }
                }
            }
        }

        if frame_tx.is_closed() {
            pump_cancel.cancel();
            let _ = engine_task.await;
            return;
        }

        let terminal = match engine_task.await {
            Ok(Ok(metrics)) => GenerateStreamFrame::Done(Box::new(metrics)),
            Ok(Err(err)) => GenerateStreamFrame::Error(err.to_string()),
            Err(join_err) => {
                GenerateStreamFrame::Error(format!("runner engine task panicked: {join_err}"))
            }
        };
        let _ = frame_tx.send(Ok(encode_ndjson_frame(&terminal))).await;
    });

    let stream = CancelOnDropStream {
        inner: ReceiverStream::new(frame_rx),
        cancel: child_cancel,
        finished: false,
    };

    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/x-ndjson"),
        )],
        Body::from_stream(stream),
    )
        .into_response()
}

async fn handle_internal_enter_idle(State(state): State<Arc<InternalRunnerState>>) -> Response {
    match state.run_enter_idle().await {
        Ok(Ok(())) => Json(InternalAckResponse {
            status: "idle".into(),
        })
        .into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("enter_idle task failed: {join_err}") })),
        )
            .into_response(),
    }
}

async fn handle_internal_shutdown(
    State(state): State<Arc<InternalRunnerState>>,
    raw_body: Bytes,
) -> Response {
    let req = if raw_body.is_empty() {
        InternalShutdownRequest::default()
    } else {
        match serde_json::from_slice::<InternalShutdownRequest>(&raw_body) {
            Ok(req) => req,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid shutdown request: {err}") })),
                )
                    .into_response();
            }
        }
    };
    let status = if req.force {
        state.trigger_shutdown();
        "shutting_down"
    } else {
        state.request_graceful_shutdown();
        "draining"
    };
    Json(InternalAckResponse {
        status: status.into(),
    })
    .into_response()
}

// --- Daemon Client Side ---

/// HTTP/1.1-over-UDS client talking to an isolated model runner process.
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

    async fn send_request(
        &self,
        req: Request<Full<Bytes>>,
    ) -> Result<
        (
            hyper::Response<hyper::body::Incoming>,
            tokio::task::JoinHandle<()>,
        ),
        InferenceError,
    > {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .map_err(|e| InferenceError::Execution(format!("runner UDS connect failed: {e}")))?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io)
            .await
            .map_err(|e| InferenceError::Execution(format!("runner UDS handshake failed: {e}")))?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender
            .send_request(req)
            .await
            .map_err(|e| InferenceError::Execution(format!("runner UDS request failed: {e}")))?;
        Ok((resp, conn_task))
    }

    /// Queries `GET /internal/ready` and caches the runner's runtime metadata locally.
    pub async fn ready(&self) -> Result<RunnerReadyInfo, InferenceError> {
        let req = Request::builder()
            .method("GET")
            .uri("http://localhost/internal/ready")
            .header(header::HOST, "localhost")
            .body(Full::new(Bytes::new()))
            .map_err(|e| InferenceError::Execution(format!("build ready request failed: {e}")))?;
        let (resp, _conn_task) = self.send_request(req).await?;
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| InferenceError::Execution(format!("read ready response failed: {e}")))?
            .to_bytes();
        if !status.is_success() {
            return Err(InferenceError::Execution(format!(
                "runner /internal/ready returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&body)
            )));
        }
        let info: RunnerReadyInfo = serde_json::from_slice(&body).map_err(|e| {
            InferenceError::Execution(format!("decode RunnerReadyInfo failed: {e}"))
        })?;
        *write_unpoison(&self.runtime_info) = info.runtime_info.clone();
        self.prewarm_complete
            .store(info.prewarm_complete, Ordering::Release);
        Ok(info)
    }

    /// Invokes `POST /internal/enter-idle` on the runner.
    pub async fn enter_idle(&self) -> Result<(), InferenceError> {
        let req = Request::builder()
            .method("POST")
            .uri("http://localhost/internal/enter-idle")
            .header(header::HOST, "localhost")
            .body(Full::new(Bytes::new()))
            .map_err(|e| {
                InferenceError::Execution(format!("build enter-idle request failed: {e}"))
            })?;
        let (resp, _conn_task) = self.send_request(req).await?;
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| {
                InferenceError::Execution(format!("read enter-idle response failed: {e}"))
            })?
            .to_bytes();
        if !status.is_success() {
            return Err(InferenceError::Execution(format!(
                "runner /internal/enter-idle returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&body)
            )));
        }
        Ok(())
    }

    /// Invokes `POST /internal/shutdown` on the runner.
    pub async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        let payload = serde_json::to_vec(&InternalShutdownRequest { force }).map_err(|e| {
            InferenceError::Execution(format!("encode shutdown request failed: {e}"))
        })?;
        let req = Request::builder()
            .method("POST")
            .uri("http://localhost/internal/shutdown")
            .header(header::HOST, "localhost")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(payload)))
            .map_err(|e| {
                InferenceError::Execution(format!("build shutdown request failed: {e}"))
            })?;
        let (resp, _conn_task) = self.send_request(req).await?;
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| InferenceError::Execution(format!("read shutdown response failed: {e}")))?
            .to_bytes();
        if !status.is_success() {
            return Err(InferenceError::Execution(format!(
                "runner /internal/shutdown returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&body)
            )));
        }
        Ok(())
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

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        if cancel.is_cancelled() {
            return Ok(GenMetrics {
                cancelled: true,
                ..Default::default()
            });
        }

        let payload = serde_json::to_vec(&req).map_err(|e| {
            InferenceError::Execution(format!("encode generate request failed: {e}"))
        })?;
        let http_req = Request::builder()
            .method("POST")
            .uri("http://localhost/internal/generate")
            .header(header::HOST, "localhost")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(payload)))
            .map_err(|e| {
                InferenceError::Execution(format!("build generate request failed: {e}"))
            })?;

        let (resp, conn_task) = self.send_request(http_req).await?;
        let status = resp.status();
        let mut body = resp.into_body();
        if !status.is_success() {
            let err_bytes = body
                .collect()
                .await
                .map_err(|e| InferenceError::Execution(format!("read error body failed: {e}")))?
                .to_bytes();
            return Err(InferenceError::Execution(format!(
                "runner /internal/generate returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&err_bytes)
            )));
        }

        let mut line_buf: Vec<u8> = Vec::with_capacity(1024);
        let mut generated_so_far: Vec<i32> = Vec::new();

        loop {
            let maybe_frame = tokio::select! {
                biased;

                () = cancel.cancelled() => {
                    // Drop the HTTP body and abort the connection driver so the UDS socket
                    // closes immediately and the runner cancels its engine token.
                    drop(body);
                    conn_task.abort();
                    return Ok(GenMetrics {
                        generated: generated_so_far,
                        cancelled: true,
                        ..Default::default()
                    });
                }

                next = body.frame() => next,
            };

            let Some(frame_res) = maybe_frame else {
                break;
            };
            let frame = frame_res.map_err(|e| {
                InferenceError::Execution(format!("runner UDS stream read error: {e}"))
            })?;
            let Ok(chunk) = frame.into_data() else {
                continue;
            };
            line_buf.extend_from_slice(&chunk);

            while let Some(nl_pos) = line_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = line_buf.drain(..=nl_pos).collect();
                let trimmed = line.strip_suffix(b"\n").unwrap_or(&line);
                if trimmed.is_empty() {
                    continue;
                }
                let decoded: GenerateStreamFrame =
                    serde_json::from_slice(trimmed).map_err(|e| {
                        InferenceError::Execution(format!("decode GenerateStreamFrame failed: {e}"))
                    })?;
                match decoded {
                    GenerateStreamFrame::Tokens(batch) => {
                        generated_so_far.extend_from_slice(&batch.tokens);
                        if tx.send(batch).await.is_err() {
                            drop(body);
                            conn_task.abort();
                            return Ok(GenMetrics {
                                generated: generated_so_far,
                                cancelled: true,
                                ..Default::default()
                            });
                        }
                    }
                    GenerateStreamFrame::Done(metrics) => {
                        return Ok(*metrics);
                    }
                    GenerateStreamFrame::Error(msg) => {
                        return Err(InferenceError::Execution(msg));
                    }
                }
            }
        }

        Err(InferenceError::Execution(
            "runner UDS stream ended before Done frame".into(),
        ))
    }
}
