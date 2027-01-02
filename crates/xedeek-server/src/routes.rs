//! Axum HTTP router for the daemon data plane, observability endpoints, and graceful shutdown.

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Extension, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use xedeek_runtime::telemetry::{DaemonStateKind, DASHBOARD_HTML, REDACTED_DAEMON_ERROR};

use crate::anthropic::{
    anthropic_error_response, anthropic_unavailable_response, finish_anthropic_non_streaming,
    parse_anthropic_request, spawn_anthropic_sse_response,
};
use crate::control_routes::json_err;
use crate::embeddings::handle_daemon_embeddings;
use crate::lifecycle::DaemonState;
use crate::openai::{
    openai_error_response, unix_epoch_ms, ValidatedChatRequest, ValidatedCompletionRequest,
};
use crate::responses::{
    finish_responses_non_streaming, parse_responses_request, spawn_responses_sse_response,
    ResponsesMeta,
};
use crate::session::{reject_bad_request, reject_unavailable, ModelSession, PrepareInput};
use crate::sse::{finish_non_streaming, spawn_sse_response};

static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);
static TEXT_COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);
static ANTHROPIC_MSG_SEQ: AtomicU64 = AtomicU64::new(0);
static RESPONSES_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// Constant-time byte slice comparison without `unsafe` to prevent timing side channels.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

fn resolve_api_key(raw: Option<&str>) -> Option<Arc<str>> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Arc::<str>::from)
}

fn unauthorized_api_key_response(is_anthropic: bool) -> Response {
    if is_anthropic {
        return anthropic_error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing API key. Provide `x-api-key: <XEDEEK_API_KEY>` or `Authorization: Bearer <XEDEEK_API_KEY>`.",
        );
    }
    let body = json!({
        "error": {
            "message": "Invalid or missing API key. Provide `Authorization: Bearer <XEDEEK_API_KEY>` or `x-api-key: <XEDEEK_API_KEY>`.",
            "type": "authentication_error",
            "param": Value::Null,
            "code": "invalid_api_key",
        }
    });
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
        Json(body),
    )
        .into_response()
}

async fn require_api_key_auth(
    State(expected_key): State<Arc<str>>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    if path == "/health" {
        return next.run(request).await;
    }
    let bearer = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let x_api_key = request
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok());
    let authorized = bearer
        .or(x_api_key)
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected_key.as_bytes()));
    if authorized {
        next.run(request).await
    } else {
        unauthorized_api_key_response(path == "/v1/messages")
    }
}

/// Builds the daemon data-plane Axum [`Router`] with host/env-derived CORS policy,
/// optional `XEDEEK_API_KEY` Bearer authentication, and lifecycle-aware OpenAI/observability routes.
pub fn build_daemon_router(state: Arc<DaemonState>) -> Router {
    let cors = CorsPolicy::for_host_and_env(state.daemon_cfg().host());
    let api_key = std::env::var("XEDEEK_API_KEY").ok();
    build_daemon_router_with_auth(state, cors, api_key.as_deref())
}

/// Builds the daemon data-plane Axum [`Router`] with an explicit [`CorsPolicy`] and no API key auth.
pub fn build_daemon_router_with_cors(state: Arc<DaemonState>, cors: CorsPolicy) -> Router {
    build_daemon_router_with_auth(state, cors, None)
}

/// Builds the daemon data-plane Axum [`Router`] with explicit [`CorsPolicy`] and optional Bearer
/// `api_key` authentication (`None` or blank disables auth with zero middleware overhead).
pub fn build_daemon_router_with_auth(
    state: Arc<DaemonState>,
    cors: CorsPolicy,
    api_key: Option<&str>,
) -> Router {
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
        .route(
            "/v1/messages",
            post(handle_daemon_anthropic_messages).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/v1/responses",
            post(handle_daemon_responses).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/v1/embeddings",
            post(handle_daemon_embeddings).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .with_state(state);
    let router = if let Some(expected_key) = resolve_api_key(api_key) {
        router.layer(middleware::from_fn_with_state(
            expected_key,
            require_api_key_auth,
        ))
    } else {
        router
    };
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
    let embed_ids: Vec<String> = state
        .list_embedding_models()
        .into_iter()
        .map(|s| s.model_id.clone())
        .collect();
    if !state.is_shutting_down() && snap.state == DaemonStateKind::Ready {
        if let Some(session) = state.active_session() {
            let mut body = json!({
                "status": "ready",
                "model": session.model_id,
                "max_batch_size": session.max_batch_size(),
                "available_slots": session.available_slots(),
            });
            if !embed_ids.is_empty() {
                body["embedding_models"] = json!(embed_ids);
            }
            return (StatusCode::OK, Json(body)).into_response();
        }
    }
    if !state.is_shutting_down() && !embed_ids.is_empty() {
        return (
            StatusCode::OK,
            Json(json!({
                "status": "ready",
                "embedding_models": embed_ids,
            })),
        )
            .into_response();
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
    let mut data = if state.lifecycle_snapshot().state == DaemonStateKind::Ready {
        state.active_session().map_or_default(|s| {
            vec![json!({
                "id": s.model_id,
                "object": "model",
                "owned_by": "xedeek",
                "capabilities": ["chat", "completions", "responses"],
            })]
        })
    } else {
        Vec::new()
    };
    for emb in state.list_embedding_models() {
        data.push(json!({
            "id": emb.model_id,
            "object": "model",
            "owned_by": "xedeek",
            "capabilities": ["embeddings"],
            "device": "cpu",
            "vram_bytes": emb.info.vram_used_bytes,
            "dimensions": emb.info.hidden_size,
            "max_context_length": emb.info.max_ctx,
        }));
    }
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

#[derive(Clone, Copy)]
enum InferenceEndpoint {
    OpenAiChat,
    OpenAiCompletion,
    OpenAiResponses,
    AnthropicMessages,
}

impl InferenceEndpoint {
    fn parse_input(
        self,
        raw_body: &[u8],
        metrics: &xedeek_runtime::telemetry::ServerMetrics,
    ) -> Result<(PrepareInput, Option<ResponsesMeta>), Box<Response>> {
        let parsed = match self {
            Self::OpenAiChat => {
                ValidatedChatRequest::parse(raw_body).map(|r| (PrepareInput::Chat(r), None))
            }
            Self::OpenAiCompletion => ValidatedCompletionRequest::parse(raw_body)
                .map(|r| (PrepareInput::Completion(r), None)),
            Self::OpenAiResponses => {
                parse_responses_request(raw_body).map(|(r, m)| (PrepareInput::Chat(r), Some(m)))
            }
            Self::AnthropicMessages => {
                parse_anthropic_request(raw_body).map(|r| (PrepareInput::Chat(r), None))
            }
        };
        parsed.map_err(|e| {
            Box::new(match self {
                Self::AnthropicMessages => {
                    metrics.record_http_rejection(400);
                    anthropic_error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        e.message,
                    )
                }
                Self::OpenAiChat | Self::OpenAiCompletion | Self::OpenAiResponses => {
                    reject_bad_request(metrics, e.message, Some(e.code))
                }
            })
        })
    }

    fn next_id(self) -> String {
        let (seq, prefix, sep) = match self {
            Self::OpenAiChat => (&COMPLETION_SEQ, "chatcmpl", '-'),
            Self::OpenAiCompletion => (&TEXT_COMPLETION_SEQ, "cmpl", '-'),
            Self::OpenAiResponses => (&RESPONSES_SEQ, "resp", '_'),
            Self::AnthropicMessages => (&ANTHROPIC_MSG_SEQ, "msg", '-'),
        };
        format!(
            "{prefix}{sep}{}{sep}{}",
            unix_epoch_ms(),
            seq.fetch_add(1, Ordering::Relaxed) + 1
        )
    }

    fn shutdown_response(self, metrics: &xedeek_runtime::telemetry::ServerMetrics) -> Response {
        match self {
            Self::AnthropicMessages => {
                metrics.record_http_rejection(503);
                anthropic_unavailable_response("Server shutting down")
            }
            Self::OpenAiChat | Self::OpenAiCompletion | Self::OpenAiResponses => {
                reject_unavailable(metrics, "Server shutting down", "server_shutting_down")
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct ModelPeek {
    #[serde(default)]
    model: Option<String>,
}

fn reject_embedding_model_on_chat(
    state: &DaemonState,
    metrics: &xedeek_runtime::telemetry::ServerMetrics,
    raw_body: &[u8],
    endpoint: InferenceEndpoint,
) -> Option<Response> {
    if !state.has_embedding_models() {
        return None;
    }
    let peek: ModelPeek = serde_json::from_slice(raw_body).ok()?;
    let req_model = peek
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let matches_chat = state
        .active_session()
        .is_some_and(|chat| chat.model_id == req_model);
    if matches_chat || state.embedding_session(req_model).is_none() {
        return None;
    }
    let msg = format!(
        "Model '{req_model}' is an embedding model and does not support text generation; use POST /v1/embeddings"
    );
    Some(match endpoint {
        InferenceEndpoint::AnthropicMessages => {
            metrics.record_http_rejection(400);
            anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        InferenceEndpoint::OpenAiChat
        | InferenceEndpoint::OpenAiCompletion
        | InferenceEndpoint::OpenAiResponses => {
            reject_bad_request(metrics, msg, Some("model_not_chat"))
        }
    })
}

async fn dispatch_inference(
    state: &DaemonState,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
    endpoint: InferenceEndpoint,
) -> Response {
    let services = state.services();
    let t_arrival = Instant::now();
    if let Some(resp) =
        reject_embedding_model_on_chat(state, &services.metrics, &raw_body, endpoint)
    {
        return resp;
    }
    let session = match active_session_or_unavailable(state) {
        Ok(s) => s,
        Err(resp) => return *resp,
    };
    let (input, responses_meta) = match endpoint.parse_input(&raw_body, &services.metrics) {
        Ok(v) => v,
        Err(resp) => return *resp,
    };
    let stream = input.stream();
    if let Err(resp) = session.check_admission_capacity(&services) {
        return *resp;
    }
    let cmpl_id = endpoint.next_id();
    let client_ip = connect_info.map_or_else(String::new, |Extension(ConnectInfo(addr))| {
        addr.ip().to_string()
    });
    let prepared = tokio::select! {
        biased;
        () = session.cancelled() => return endpoint.shutdown_response(&services.metrics),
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
    let admitted = match session.wait_for_slot(&services, admitted).await {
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
    finish_dispatched_inference(
        endpoint,
        stream,
        responses_meta,
        services,
        session,
        prepared.req,
        token_rx,
        engine_task,
        child_cancel,
    )
    .await
}

#[allow(
    clippy::too_many_arguments,
    reason = "routes prepared inference stream handles to the selected HTTP protocol handler"
)]
async fn finish_dispatched_inference(
    endpoint: InferenceEndpoint,
    stream: bool,
    responses_meta: Option<ResponsesMeta>,
    services: crate::session::DaemonServices,
    session: Arc<ModelSession>,
    req: crate::forensics::PreparedRequest,
    token_rx: tokio::sync::mpsc::Receiver<crate::engine_trait::TokenBatch>,
    engine_task: crate::session::EngineTaskHandle,
    child_cancel: tokio_util::sync::CancellationToken,
) -> Response {
    match (endpoint, stream) {
        (InferenceEndpoint::AnthropicMessages, true) => spawn_anthropic_sse_response(
            services,
            session,
            req,
            token_rx,
            engine_task,
            child_cancel,
        ),
        (InferenceEndpoint::AnthropicMessages, false) => {
            finish_anthropic_non_streaming(
                services,
                session,
                req,
                token_rx,
                engine_task,
                child_cancel,
            )
            .await
        }
        (InferenceEndpoint::OpenAiResponses, true) => spawn_responses_sse_response(
            services,
            session,
            req,
            responses_meta.expect("responses metadata present for /v1/responses"),
            token_rx,
            engine_task,
            child_cancel,
        ),
        (InferenceEndpoint::OpenAiResponses, false) => {
            finish_responses_non_streaming(
                services,
                session,
                req,
                responses_meta.expect("responses metadata present for /v1/responses"),
                token_rx,
                engine_task,
                child_cancel,
            )
            .await
        }
        (_, true) => {
            spawn_sse_response(services, session, req, token_rx, engine_task, child_cancel)
        }
        (_, false) => {
            finish_non_streaming(services, session, req, token_rx, engine_task, child_cancel).await
        }
    }
}

async fn handle_daemon_chat_completions(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(
        &state,
        connect_info,
        raw_body,
        InferenceEndpoint::OpenAiChat,
    )
    .await
}

async fn handle_daemon_completions(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(
        &state,
        connect_info,
        raw_body,
        InferenceEndpoint::OpenAiCompletion,
    )
    .await
}

async fn handle_daemon_anthropic_messages(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(
        &state,
        connect_info,
        raw_body,
        InferenceEndpoint::AnthropicMessages,
    )
    .await
}

async fn handle_daemon_responses(
    State(state): State<Arc<DaemonState>>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    dispatch_inference(
        &state,
        connect_info,
        raw_body,
        InferenceEndpoint::OpenAiResponses,
    )
    .await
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

#[cfg(test)]
mod tests {
    use super::{constant_time_eq, resolve_api_key};

    #[test]
    fn constant_time_eq_compares_bytes_and_lengths() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"tok-alpha-123", b"tok-alpha-123"));
        assert!(!constant_time_eq(b"tok-alpha-123", b"tok-alpha-124"));
        assert!(!constant_time_eq(b"tok-alpha-123", b"tok-alpha-12"));
        assert!(!constant_time_eq(b"tok-alpha-123", b"tok-alpha-123\0"));
        assert!(!constant_time_eq(b"short", b"longer-value"));
    }

    #[test]
    fn resolve_api_key_ignores_unset_or_blank_and_trims_valid_keys() {
        assert!(resolve_api_key(None).is_none());
        assert!(resolve_api_key(Some("")).is_none());
        assert!(resolve_api_key(Some("   \t\n ")).is_none());
        assert_eq!(
            resolve_api_key(Some("  my-secret-key\n")).as_deref(),
            Some("my-secret-key")
        );
    }
}
