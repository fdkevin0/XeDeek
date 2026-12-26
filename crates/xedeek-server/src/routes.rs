//! Axum HTTP router for the daemon data plane, observability endpoints, and graceful shutdown.

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Extension, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use xedeek_runtime::telemetry::{DaemonStateKind, DASHBOARD_HTML, REDACTED_DAEMON_ERROR};

use crate::control_routes::json_err;
use crate::lifecycle::DaemonState;
use crate::openai::{
    openai_error_response, unix_epoch_ms, ValidatedChatRequest, ValidatedCompletionRequest,
};
use crate::session::{reject_bad_request, reject_unavailable, ModelSession, PrepareInput};
use crate::sse::{finish_non_streaming, spawn_sse_response};

static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);
static TEXT_COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cross-Origin Resource Sharing policy for the HTTP data plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorsPolicy {
    /// Allow any origin (`*`). Default for loopback bindings (`127.0.0.1`, `::1`, `localhost`).
    AllowAll,
    /// Allow only the explicitly listed origins.
    RestrictOrigins(Vec<HeaderValue>),
    /// Emit no permissive CORS allow-origin headers (same-origin default for non-loopback bindings).
    SameOrigin,
}

impl CorsPolicy {
    /// Resolves the CORS policy from the configured bind `host` and `XEDEEK_CORS_ORIGINS`.
    #[must_use]
    pub fn for_host_and_env(host: &str) -> Self {
        let env_val = std::env::var("XEDEEK_CORS_ORIGINS").ok();
        Self::from_host_and_origins(host, env_val.as_deref())
    }

    /// Pure CORS policy resolver for a bind `host` and optional `XEDEEK_CORS_ORIGINS` value.
    #[must_use]
    pub fn from_host_and_origins(host: &str, env_origins: Option<&str>) -> Self {
        if let Some(raw) = env_origins {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Self::SameOrigin;
            }
            if trimmed == "*" {
                return Self::AllowAll;
            }
            let origins: Vec<HeaderValue> = trimmed
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .filter_map(|origin| {
                    HeaderValue::from_str(origin)
                        .inspect_err(|_| {
                            tracing::warn!(
                                origin,
                                "ignoring invalid header value in XEDEEK_CORS_ORIGINS"
                            );
                        })
                        .ok()
                })
                .collect();
            return if origins.is_empty() {
                Self::SameOrigin
            } else {
                Self::RestrictOrigins(origins)
            };
        }
        if is_loopback_host(host) {
            Self::AllowAll
        } else {
            Self::SameOrigin
        }
    }

    fn into_layer(self) -> Option<CorsLayer> {
        match self {
            Self::AllowAll => Some(
                CorsLayer::new()
                    .allow_origin(Any)
                    .allow_headers(Any)
                    .allow_methods(Any),
            ),
            Self::RestrictOrigins(origins) => Some(
                CorsLayer::new()
                    .allow_origin(AllowOrigin::list(origins))
                    .allow_headers(Any)
                    .allow_methods(Any),
            ),
            Self::SameOrigin => None,
        }
    }
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unbracketed.eq_ignore_ascii_case("localhost")
        || unbracketed
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Builds the daemon data-plane Axum [`Router`] with host/env-derived CORS policy and
/// lifecycle-aware OpenAI/observability routes.
pub fn build_daemon_router(state: Arc<DaemonState>) -> Router {
    let cors = CorsPolicy::for_host_and_env(state.daemon_cfg().host());
    build_daemon_router_with_cors(state, cors)
}

/// Builds the daemon data-plane Axum [`Router`] with an explicit [`CorsPolicy`].
pub fn build_daemon_router_with_cors(state: Arc<DaemonState>, cors: CorsPolicy) -> Router {
    let router = Router::new()
        .route("/health", get(handle_daemon_health))
        .route("/ready", get(handle_daemon_ready))
        .route("/metrics", get(handle_daemon_metrics))
        .route("/api/metrics", get(handle_daemon_api_metrics))
        .route("/", get(handle_dashboard))
        .route("/dashboard", get(handle_dashboard))
        .route("/v1/models", get(handle_daemon_models))
        .route(
            "/v1/chat/completions",
            post(handle_daemon_chat_completions).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/v1/completions",
            post(handle_daemon_completions).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .with_state(state);
    if let Some(layer) = cors.into_layer() {
        router.layer(layer)
    } else {
        router
    }
}

/// Serves the daemon data-plane HTTP router on `listener` until
/// `state.trigger_shutdown()` is called.
pub async fn serve_daemon_tcp(
    listener: TcpListener,
    state: Arc<DaemonState>,
) -> std::io::Result<()> {
    let app =
        build_daemon_router(Arc::clone(&state)).into_make_service_with_connect_info::<SocketAddr>();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            state.wait_for_shutdown().await;
        })
        .await
}

async fn handle_daemon_health(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    Json(json!({ "status": "ok", "state": state.lifecycle_snapshot().state.as_str() }))
}

async fn handle_daemon_ready(State(state): State<Arc<DaemonState>>) -> Response {
    let snap = state.lifecycle_snapshot();
    if !state.is_shutting_down() && snap.state == DaemonStateKind::Ready {
        if let Some(session) = state.active_session() {
            return (
                StatusCode::OK,
                Json(json!({
                    "status": "ready",
                    "model": session.model_id,
                    "max_batch_size": session.max_batch_size(),
                    "available_slots": session.available_slots(),
                })),
            )
                .into_response();
        }
    }
    let reason = if state.is_shutting_down() {
        "daemon shutting down".into()
    } else {
        match snap.state {
            DaemonStateKind::Unloaded => "no model loaded".into(),
            DaemonStateKind::Loading => snap.target_model.as_deref().map_or_else(
                || "loading model".into(),
                |m| format!("loading model '{m}'"),
            ),
            DaemonStateKind::Draining => "draining active requests".into(),
            DaemonStateKind::Unloading => "unloading active model".into(),
            DaemonStateKind::Failed => REDACTED_DAEMON_ERROR.into(),
            DaemonStateKind::Ready => "active session unavailable".into(),
        }
    };
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "status": "not_ready", "state": snap.state.as_str(), "reason": reason })),
    )
        .into_response()
}

async fn handle_daemon_models(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let data = if state.lifecycle_snapshot().state == DaemonStateKind::Ready {
        state
            .active_session()
            .map(|s| vec![json!({ "id": s.model_id, "object": "model" })])
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    Json(json!({ "object": "list", "data": data }))
}

fn active_session_or_unavailable(state: &DaemonState) -> Result<Arc<ModelSession>, Box<Response>> {
    let snap = state.lifecycle_snapshot();
    if !state.is_shutting_down() && snap.state == DaemonStateKind::Ready {
        if let Some(session) = state.active_session() {
            return Ok(session);
        }
    }
    let (msg, code, retry_after) = match snap.state {
        DaemonStateKind::Unloaded => (
            "No model is currently loaded. Load a model via the daemon control plane.".into(),
            "no_model_loaded",
            None,
        ),
        DaemonStateKind::Loading | DaemonStateKind::Draining | DaemonStateKind::Unloading => (
            format!("Model is currently {}", snap.state.as_str()),
            "model_transitioning",
            Some("2"),
        ),
        DaemonStateKind::Failed => (REDACTED_DAEMON_ERROR.into(), "model_load_failed", None),
        DaemonStateKind::Ready => (
            "Daemon is shutting down or transitioning".into(),
            "model_transitioning",
            Some("2"),
        ),
    };
    let mut resp = openai_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        msg,
        "server_error",
        Some(code),
    );
    if let Some(secs) = retry_after {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static(secs));
    }
    Err(Box::new(resp))
}

async fn dispatch_inference(
    state: &DaemonState,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
    is_chat: bool,
) -> Response {
    let session = match active_session_or_unavailable(state) {
        Ok(s) => s,
        Err(resp) => return *resp,
    };
    let services = state.services();
    let t_arrival = Instant::now();
    let input = if is_chat {
        ValidatedChatRequest::parse(&raw_body).map(PrepareInput::Chat)
    } else {
        ValidatedCompletionRequest::parse(&raw_body).map(PrepareInput::Completion)
    };
    let input = match input {
        Ok(v) => v,
        Err(e) => return reject_bad_request(&services.metrics, e.message, Some(e.code)),
    };
    let stream = input.stream();
    if let Err(resp) = session.check_admission_capacity(&services) {
        return *resp;
    }
    let (seq, prefix) = if is_chat {
        (&COMPLETION_SEQ, "chatcmpl")
    } else {
        (&TEXT_COMPLETION_SEQ, "cmpl")
    };
    let cmpl_id = format!(
        "{prefix}-{}-{}",
        unix_epoch_ms(),
        seq.fetch_add(1, Ordering::Relaxed) + 1
    );
    let client_ip = connect_info.map_or_else(String::new, |Extension(ConnectInfo(addr))| {
        addr.ip().to_string()
    });
    let prepared = tokio::select! {
        biased;
        () = session.cancelled() => return reject_unavailable(
            &services.metrics, "Server shutting down", "server_shutting_down",
        ),
        result = session.prepare_request(&services, input, cmpl_id, client_ip, t_arrival) => result,
    };
    let prepared = match prepared {
        Ok(p) => p,
        Err(resp) => return *resp,
    };
    let admitted = match session.admit_request(&services) {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };
    let (token_rx, engine_task, child_cancel) = session.spawn_generation(
        &services,
        prepared.req.cmpl_id.clone(),
        prepared.req.prompt_len,
        prepared.gen_req,
        prepared.skipped_images,
        admitted,
    );
    if stream {
        spawn_sse_response(
            services,
            session,
            prepared.req,
            token_rx,
            engine_task,
            child_cancel,
        )
    } else {
        finish_non_streaming(
            services,
            session,
            prepared.req,
            token_rx,
            engine_task,
            child_cancel,
        )
        .await
    }
}

async fn handle_daemon_chat_completions(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(&state, connect_info, raw_body, true).await
}

async fn handle_daemon_completions(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(&state, connect_info, raw_body, false).await
}

async fn handle_daemon_metrics(State(state): State<Arc<DaemonState>>) -> Response {
    match state.render_prometheus().await {
        Ok(body) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static(
                    "application/openmetrics-text; version=1.0.0; charset=utf-8",
                ),
            )],
            body,
        )
            .into_response(),
        Err(e) => {
            tracing::error!(error = %e, "prometheus metrics render task failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal metrics rendering error",
            )
                .into_response()
        }
    }
}

async fn handle_daemon_api_metrics(State(state): State<Arc<DaemonState>>) -> Response {
    match state.render_metrics_json().await {
        Ok(val) => Json(val).into_response(),
        Err(e) => {
            tracing::error!(error = %e, "dashboard JSON metrics render task failed");
            json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal metrics rendering error",
            )
        }
    }
}

async fn handle_dashboard() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}
