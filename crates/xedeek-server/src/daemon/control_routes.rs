//! Unix Domain Socket (UDS) control-plane Axum router for daemon model lifecycle
//! management (`status`, `models`, `load`, `unload`, `reload-config`).

use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::net::UnixListener;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use xedeek_core::{DaemonConfig, ModelSpec};
use xedeek_runtime::telemetry::DaemonLifecycleSnapshot;

use crate::daemon_state::DaemonState;
use crate::lifecycle::{LifecycleError, LoadRequest, UnloadRequest};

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
    let lifecycle = state.live_lifecycle_snapshot().await;
    let cfg = state.daemon_cfg();
    let (
        max_batch_size,
        available_slots,
        generation,
        spec_enabled,
        max_ctx,
        vram_used_bytes,
        vram_cap_bytes,
    ) = match state.active_session() {
        Some(session) => (
            session.max_batch_size(),
            session.available_slots(),
            session.generation,
            session.runtime_info.dflash2_enabled,
            session.max_ctx(),
            session.runtime_info.vram_used_bytes,
            session.runtime_info.vram_cap_bytes,
        ),
        None => (cfg.max_batch_size.max(1), 0, 0, false, 0, 0, 0),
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

async fn handle_load(State(state): State<Arc<DaemonState>>, raw_body: Bytes) -> Response {
    let req: LoadRequest = match serde_json::from_slice(&raw_body) {
        Ok(req) => req,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid load request: {err}") })),
            )
                .into_response();
        }
    };

    let progress_rx = state.spawn_load_model(req);

    let stream = ReceiverStream::new(progress_rx).map(|ev| {
        let mut line = serde_json::to_string(&ev).unwrap_or_else(|_| {
            r#"{"stage":"error","message":"failed to serialize progress event"}"#.to_owned()
        });
        line.push('\n');
        Ok::<Bytes, Infallible>(Bytes::from(line))
    });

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
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("invalid unload request: {err}") })),
                )
                    .into_response();
            }
        }
    };

    match state.unload_model(req).await {
        Ok(lifecycle) => Json(UnloadResponse {
            status: "unloaded".into(),
            lifecycle,
        })
        .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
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
        Err(LifecycleError::ConfigReload(err)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}
