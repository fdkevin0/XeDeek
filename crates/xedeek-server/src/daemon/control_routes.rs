//! Unix Domain Socket (UDS) control-plane Axum router for daemon model lifecycle
//! management (`status`, `models`, `load`, `unload`, `reload-config`).

use std::convert::Infallible;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

use crate::DaemonConfig;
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
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;
use xedeek_core::ModelSpec;
use xedeek_runtime::telemetry::DaemonLifecycleSnapshot;

use crate::engine_trait::InferenceError;
use crate::lifecycle::{DaemonState, LifecycleError, LoadRequest, UnloadRequest};

/// Response payload for `GET /v1/daemon/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonStatusResponse {
    /// Authoritative current lifecycle snapshot.
    pub lifecycle: DaemonLifecycleSnapshot,
    /// Currently active in-flight inference requests.
    pub active_requests: i64,
    /// Currently queued inference requests waiting for a batch slot.
    pub queued_requests: i64,
    /// Effective maximum concurrent batch size.
    pub max_batch_size: usize,
    /// Currently available batch slots (`0` when no model is loaded).
    pub available_slots: usize,
    /// Active session generation counter (`0` when no model is loaded).
    pub generation: u64,
    /// Whether speculative decoding is active for the currently loaded model (`false` when unloaded).
    #[serde(default)]
    pub spec_enabled: bool,
    /// Effective maximum context length in tokens (`0` when unloaded).
    #[serde(default)]
    pub max_ctx: usize,
    /// Active GPU VRAM allocated by the loaded model in bytes (`0` when unloaded or mock).
    #[serde(default)]
    pub vram_used_bytes: u64,
    /// Effective GPU VRAM cap in bytes (`0` when unloaded or mock).
    #[serde(default)]
    pub vram_cap_bytes: u64,
    /// Effective weight precision summary (`""` when unloaded).
    #[serde(default)]
    pub weight_precision: String,
    /// Effective KV cache precision (`""` when unloaded).
    #[serde(default)]
    pub kv_precision: String,
    /// Configured HTTP data-plane bind host.
    pub host: String,
    /// Configured HTTP data-plane bind port.
    pub port: u16,
}

/// Entry describing a single registered model in `GET /v1/daemon/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonModelEntry {
    /// Registered model identifier.
    pub id: String,
    /// Whether this model is currently loaded and active.
    pub active: bool,
    /// Model specification from `models.json`.
    pub spec: ModelSpec,
}

/// Response payload for `GET /v1/daemon/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonModelsResponse {
    /// Currently active model identifier, if any.
    pub active_model: Option<String>,
    /// All registered models in deterministic key order.
    pub models: Vec<DaemonModelEntry>,
}

/// Response payload for `POST /v1/daemon/unload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadResponse {
    /// Result status label (`"unloaded"`).
    pub status: String,
    /// Lifecycle snapshot after unload.
    pub lifecycle: DaemonLifecycleSnapshot,
}

/// Response payload for `POST /v1/daemon/reload-config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReloadConfigResponse {
    /// Result status label (`"reloaded"`).
    pub status: String,
    /// Number of registered models after reload.
    pub models_count: usize,
    /// Reloaded daemon configuration.
    pub daemon: DaemonConfig,
}

/// Explicit request body cap for UDS daemon control-plane payloads (`64 KiB`).
pub const CONTROL_BODY_LIMIT_BYTES: usize = 64 * 1024;

/// Builds the daemon UDS control-plane Axum [`Router`].
pub fn build_control_router(state: Arc<DaemonState>) -> Router {
    Router::new()
        .route("/v1/daemon/status", get(handle_status))
        .route("/v1/daemon/models", get(handle_models))
        .route("/v1/daemon/load", post(handle_load))
        .route("/v1/daemon/unload", post(handle_unload))
        .route("/v1/daemon/reload-config", post(handle_reload_config))
        .layer(DefaultBodyLimit::max(CONTROL_BODY_LIMIT_BYTES))
        .with_state(state)
}

static UDS_STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Binds a Unix domain socket at `socket_path` with owner-only `0600` permissions.
///
/// Refuses to unlink an actively listening socket (`AddrInUse`), and stages the bind
/// inside a private `0700` directory before `chmod 0600` + atomic `rename` to eliminate
/// any permission TOCTOU window.
pub fn bind_control_uds(socket_path: &Path) -> std::io::Result<UnixListener> {
    let parent = match socket_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p)?;
            p
        }
        _ => Path::new("."),
    };

    if socket_path.symlink_metadata().is_ok() {
        // Probe whether another live daemon/runner owns this socket before unlinking.
        if std::os::unix::net::UnixStream::connect(socket_path).is_ok() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AddrInUse,
                format!("Unix socket {} is already active", socket_path.display()),
            ));
        }
        std::fs::remove_file(socket_path)?;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

        let seq = UDS_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage_dir = parent.join(format!(".u{}_{seq}", std::process::id()));
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(&stage_dir)?;
        let stage_sock = stage_dir.join("s");

        let bind_and_publish = || -> std::io::Result<UnixListener> {
            let listener = UnixListener::bind(&stage_sock)?;
            std::fs::set_permissions(&stage_sock, std::fs::Permissions::from_mode(0o600))?;
            std::fs::rename(&stage_sock, socket_path)?;
            Ok(listener)
        };

        let res = bind_and_publish();
        if res.is_err() {
            let _ = std::fs::remove_file(&stage_sock);
        }
        let _ = std::fs::remove_dir(&stage_dir);
        res
    }

    #[cfg(not(unix))]
    {
        UnixListener::bind(socket_path)
    }
}

/// Serves the control-plane router on an already-bound `listener` until
/// `state.trigger_shutdown()` is called, then removes `socket_path`.
pub async fn serve_control_uds_listener(
    listener: UnixListener,
    socket_path: &Path,
    state: Arc<DaemonState>,
) -> std::io::Result<()> {
    let app = build_control_router(Arc::clone(&state));
    let serve_res = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            state.wait_for_shutdown().await;
        })
        .await;
    let _ = std::fs::remove_file(socket_path);
    serve_res
}

async fn handle_status(State(state): State<Arc<DaemonState>>) -> Response {
    // The actor may be waiting for a runner. Read its published progress directly.
    let lifecycle = state.lifecycle_snapshot();
    let cfg = state.daemon_cfg();
    let (
        max_batch_size,
        available_slots,
        generation,
        spec_enabled,
        max_ctx,
        vram_used_bytes,
        vram_cap_bytes,
        weight_precision,
        kv_precision,
    ) = match state.active_session() {
        Some(session) => (
            session.max_batch_size(),
            session.available_slots(),
            session.generation,
            session.runtime_info.dflash2_enabled,
            session.max_ctx(),
            session.runtime_info.vram_used_bytes,
            session.runtime_info.vram_cap_bytes,
            session.runtime_info.weight_precision.clone(),
            session.runtime_info.kv_precision.clone(),
        ),
        None => (
            cfg.effective_max_batch_size(),
            0,
            0,
            false,
            0,
            0,
            0,
            String::new(),
            String::new(),
        ),
    };
    let (host, port) = cfg.into_listen_host_port();
    Json(DaemonStatusResponse {
        lifecycle,
        active_requests: state.active_requests(),
        queued_requests: state.queued_requests(),
        max_batch_size,
        available_slots,
        generation,
        spec_enabled,
        max_ctx,
        vram_used_bytes,
        vram_cap_bytes,
        weight_precision,
        kv_precision,
        host,
        port,
    })
    .into_response()
}

async fn handle_models(State(state): State<Arc<DaemonState>>) -> Json<DaemonModelsResponse> {
    let active_model = state.lifecycle_snapshot().active_model;
    let reg = state.models_registry();
    let models = reg
        .iter()
        .map(|(id, spec)| DaemonModelEntry {
            id: id.to_owned(),
            active: active_model.as_deref() == Some(id),
            spec: spec.clone(),
        })
        .collect();
    Json(DaemonModelsResponse {
        active_model,
        models,
    })
}

pub(crate) fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

struct NdjsonReceiverStream<T>(mpsc::Receiver<T>);

impl<T: Serialize + Unpin> futures_core::Stream for NdjsonReceiverStream<T> {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx).map(|opt| {
            opt.map(|ev| {
                let mut line = serde_json::to_string(&ev).unwrap_or_else(|_| {
                    r#"{"stage":"error","message":"failed to serialize progress event"}"#.to_owned()
                });
                line.push('\n');
                Ok(Bytes::from(line))
            })
        })
    }
}

async fn handle_load(State(state): State<Arc<DaemonState>>, raw_body: Bytes) -> Response {
    let req: LoadRequest = match serde_json::from_slice(&raw_body) {
        Ok(req) => req,
        Err(err) => {
            return json_err(
                StatusCode::BAD_REQUEST,
                format!("invalid load request: {err}"),
            )
        }
    };
    let stream = NdjsonReceiverStream(state.spawn_load_model(req));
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

async fn handle_unload(State(state): State<Arc<DaemonState>>, raw_body: Bytes) -> Response {
    let req: UnloadRequest = if raw_body.is_empty() {
        UnloadRequest::default()
    } else {
        match serde_json::from_slice(&raw_body) {
            Ok(req) => req,
            Err(err) => {
                return json_err(
                    StatusCode::BAD_REQUEST,
                    format!("invalid unload request: {err}"),
                )
            }
        }
    };
    match state.unload_model(req).await {
        Ok(lifecycle) => Json(UnloadResponse {
            status: "unloaded".into(),
            lifecycle,
        })
        .into_response(),
        Err(err) => json_err(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn handle_reload_config(State(state): State<Arc<DaemonState>>) -> Response {
    match state.reload_config().await {
        Ok(res) => Json(ReloadConfigResponse {
            status: "reloaded".into(),
            models_count: res.models_count,
            daemon: res.daemon,
        })
        .into_response(),
        Err(LifecycleError::ConfigReload(err)) => {
            json_err(StatusCode::BAD_REQUEST, err.to_string())
        }
        Err(err) => json_err(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

// --- Reusable HTTP/1.1-over-UDS Control-Plane Client ---

/// Active NDJSON response stream returned by [`UdsHttpClient::stream_ndjson`].
///
/// Dropping this stream aborts the underlying HTTP/1.1 connection driver so the UDS
/// closes immediately and the peer detects client disconnect.
pub struct UdsNdjsonStream<T> {
    body: hyper::body::Incoming,
    conn_task: tokio::task::JoinHandle<()>,
    line_buf: Vec<u8>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> UdsNdjsonStream<T> {
    /// Reads and decodes the next non-empty NDJSON frame, or returns `None` on EOF.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Execution`] on transport read failure or invalid JSON.
    pub async fn next(&mut self) -> Option<Result<T, InferenceError>> {
        loop {
            if let Some(nl_pos) = self.line_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.line_buf.drain(..=nl_pos).collect();
                let trimmed = line.strip_suffix(b"\n").unwrap_or(&line);
                if trimmed.is_empty() {
                    continue;
                }
                return Some(serde_json::from_slice(trimmed).map_err(|e| {
                    InferenceError::Execution(format!("decode NDJSON frame failed: {e}"))
                }));
            }
            match self.body.frame().await? {
                Ok(frame) => {
                    if let Ok(chunk) = frame.into_data() {
                        self.line_buf.extend_from_slice(&chunk);
                    }
                }
                Err(e) => {
                    return Some(Err(InferenceError::Execution(format!(
                        "UDS stream read error: {e}"
                    ))));
                }
            }
        }
    }
}

impl<T> Drop for UdsNdjsonStream<T> {
    fn drop(&mut self) {
        self.conn_task.abort();
    }
}

/// Reusable HTTP/1.1-over-Unix-Domain-Socket client supporting JSON and NDJSON endpoints.
#[derive(Debug, Clone)]
pub struct UdsHttpClient {
    socket_path: PathBuf,
}

impl UdsHttpClient {
    /// Creates a new [`UdsHttpClient`] targeting `socket_path`.
    #[must_use]
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
        }
    }

    /// Returns the Unix domain socket path targeted by this client.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    async fn send_checked(
        &self,
        method: &str,
        path: &str,
        json_body: Option<Vec<u8>>,
    ) -> Result<(hyper::body::Incoming, tokio::task::JoinHandle<()>), InferenceError> {
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("http://localhost{path}"))
            .header(header::HOST, "localhost");
        let payload = match json_body {
            Some(bytes) => {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
                Bytes::from(bytes)
            }
            None => Bytes::new(),
        };
        let req = builder
            .body(Full::new(payload))
            .map_err(|e| InferenceError::Execution(format!("build {path} request failed: {e}")))?;
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS connect failed: {e}")))?;
        let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS handshake failed: {e}")))?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender
            .send_request(req)
            .await
            .map_err(|e| InferenceError::Execution(format!("UDS request failed: {e}")))?;
        let status = resp.status();
        let incoming = resp.into_body();
        if !status.is_success() {
            let err_bytes = incoming
                .collect()
                .await
                .map_err(|e| InferenceError::Execution(format!("read {path} error failed: {e}")))?
                .to_bytes();
            return Err(InferenceError::Execution(format!(
                "UDS {path} returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&err_bytes)
            )));
        }
        Ok((incoming, conn_task))
    }

    /// Sends an HTTP/1.1 JSON request over UDS and deserializes the JSON response.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Execution`] on serialization, transport, HTTP, or decode failure.
    pub async fn request_json<Req: Serialize + Sync, Resp: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<&Req>,
    ) -> Result<Resp, InferenceError> {
        let payload = body
            .map(|b| {
                serde_json::to_vec(b).map_err(|e| {
                    InferenceError::Execution(format!("encode {path} body failed: {e}"))
                })
            })
            .transpose()?;
        let (incoming, _conn_task) = self.send_checked(method, path, payload).await?;
        let bytes = incoming
            .collect()
            .await
            .map_err(|e| InferenceError::Execution(format!("read {path} response failed: {e}")))?
            .to_bytes();
        serde_json::from_slice(&bytes)
            .map_err(|e| InferenceError::Execution(format!("decode {path} response failed: {e}")))
    }

    /// Sends a `POST` JSON request over UDS and returns an incremental [`UdsNdjsonStream`].
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::Execution`] on serialization, transport, or non-2xx status failure.
    pub async fn stream_ndjson<Req: Serialize + Sync, Frame: DeserializeOwned>(
        &self,
        path: &str,
        body: &Req,
    ) -> Result<UdsNdjsonStream<Frame>, InferenceError> {
        let payload = serde_json::to_vec(body)
            .map_err(|e| InferenceError::Execution(format!("encode {path} body failed: {e}")))?;
        let (body, conn_task) = self.send_checked("POST", path, Some(payload)).await?;
        Ok(UdsNdjsonStream {
            body,
            conn_task,
            line_buf: Vec::with_capacity(1024),
            _marker: PhantomData,
        })
    }
}
