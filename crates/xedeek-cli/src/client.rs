//! Pure-Rust HTTP/1.1 clients over Unix Domain Sockets (daemon control plane)
//! and TCP (OpenAI data plane + `/api/metrics`) built on `hyper` + `tokio`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper::{header, Request, Response, Uri};
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpStream, UnixStream};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use xedeek_server::{
    DaemonModelsResponse, DaemonStatusResponse, LifecycleProgressEvent, LoadRequest,
    ReloadConfigResponse, UnloadRequest, UnloadResponse,
};

/// Maximum HTTP response body size buffered in memory by CLI clients (`32 MiB`).
pub(crate) const MAX_HTTP_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Normalizes an OpenAI-compatible server base URL so it ends with `/v1` and no trailing slash.
#[must_use]
pub fn normalize_base_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/v1")
    }
}

/// Formats a `(host, port)` pair into a valid TCP socket address and HTTP `Host` header,
/// mapping wildcard bind hosts to loopback and bracketing bare IPv6 literals.
#[must_use]
pub fn format_connect_addr(host: &str, port: u16) -> String {
    let connect_host = match host.trim() {
        "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        other => other,
    };
    if connect_host.contains(':') && !connect_host.starts_with('[') {
        format!("[{connect_host}]:{port}")
    } else {
        format!("{connect_host}:{port}")
    }
}

/// Buffers an HTTP body up to `limit` bytes, returning an error instead of allocating unboundedly.
pub(crate) async fn collect_limited_body<B>(body: B, limit: usize, label: &str) -> Result<Bytes>
where
    B: hyper::body::Body,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let collected = Limited::new(body, limit)
        .collect()
        .await
        .map_err(|e| anyhow::anyhow!("failed to read {label} (limit {limit} bytes): {e}"))?;
    Ok(collected.to_bytes())
}

async fn http1_send<S>(
    stream: S,
    req: Request<Full<Bytes>>,
    label: &str,
) -> Result<(Response<hyper::body::Incoming>, tokio::task::JoinHandle<()>)>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
        .await
        .with_context(|| format!("{label} HTTP/1.1 handshake failed"))?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender
        .send_request(req)
        .await
        .with_context(|| format!("{label} HTTP/1.1 request failed"))?;
    Ok((resp, conn_task))
}

/// UDS HTTP/1.1 client talking to the `xedeek daemon run` control plane (`daemon.sock`).
#[derive(Debug, Clone)]
pub struct DaemonControlClient {
    socket_path: PathBuf,
}

impl DaemonControlClient {
    /// Creates a new control client targeting `socket_path`.
    #[must_use]
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
        }
    }

    /// Returns the target Unix domain socket path.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    async fn send_raw(
        &self,
        req: Request<Full<Bytes>>,
    ) -> Result<(Response<hyper::body::Incoming>, tokio::task::JoinHandle<()>)> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .with_context(|| {
                format!(
                    "cannot connect to XeDeek daemon socket at {} (is `xedeek daemon` running?)",
                    self.socket_path.display()
                )
            })?;
        http1_send(stream, req, "daemon UDS").await
    }

    fn build_uds_request(
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<Request<Full<Bytes>>> {
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("http://localhost{path}"))
            .header(header::HOST, "localhost");
        let payload = match body {
            Some(bytes) => {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
                Full::new(Bytes::from(bytes))
            }
            None => Full::new(Bytes::new()),
        };
        builder.body(payload).context("failed to build UDS request")
    }

    async fn request_json<T: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<T> {
        let req = Self::build_uds_request(method, path, body)?;
        let (resp, _conn_task) = self.send_raw(req).await?;
        let status = resp.status();
        let raw = collect_limited_body(
            resp.into_body(),
            MAX_HTTP_RESPONSE_BYTES,
            "UDS response body",
        )
        .await?;
        if !status.is_success() {
            bail!(
                "daemon `{method} {path}` returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&raw)
            );
        }
        serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse JSON response from `{method} {path}`"))
    }

    /// Queries `GET /v1/daemon/status`.
    pub async fn status(&self) -> Result<DaemonStatusResponse> {
        self.request_json("GET", "/v1/daemon/status", None).await
    }

    /// Queries `GET /v1/daemon/models`.
    pub async fn models(&self) -> Result<DaemonModelsResponse> {
        self.request_json("GET", "/v1/daemon/models", None).await
    }

    /// Invokes `POST /v1/daemon/unload`.
    pub async fn unload(&self, req: &UnloadRequest) -> Result<UnloadResponse> {
        let body = serde_json::to_vec(req).context("failed to serialize UnloadRequest")?;
        self.request_json("POST", "/v1/daemon/unload", Some(body))
            .await
    }

    /// Invokes `POST /v1/daemon/reload-config`.
    pub async fn reload_config(&self) -> Result<ReloadConfigResponse> {
        self.request_json("POST", "/v1/daemon/reload-config", None)
            .await
    }

    /// Invokes `POST /v1/daemon/load`, streaming NDJSON [`LifecycleProgressEvent`]s to `on_event`.
    pub async fn load_stream<F>(
        &self,
        req: &LoadRequest,
        mut on_event: F,
    ) -> Result<Vec<LifecycleProgressEvent>>
    where
        F: FnMut(&LifecycleProgressEvent),
    {
        let payload = serde_json::to_vec(req).context("failed to serialize LoadRequest")?;
        let http_req = Self::build_uds_request("POST", "/v1/daemon/load", Some(payload))?;
        let (resp, _conn_task) = self.send_raw(http_req).await?;
        let status = resp.status();
        let mut body = resp.into_body();
        if !status.is_success() {
            let err_bytes =
                collect_limited_body(body, MAX_HTTP_RESPONSE_BYTES, "load error response").await?;
            bail!(
                "daemon load returned HTTP {}: {}",
                status.as_u16(),
                String::from_utf8_lossy(&err_bytes)
            );
        }

        let mut line_buf: Vec<u8> = Vec::with_capacity(512);
        let mut events = Vec::new();
        let mut stream_error: Option<String> = None;

        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.context("failed to read NDJSON progress frame")?;
            let Ok(chunk) = frame.into_data() else {
                continue;
            };
            line_buf.extend_from_slice(&chunk);
            while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = line_buf.drain(..=nl).collect();
                let trimmed = line.strip_suffix(b"\n").unwrap_or(&line);
                if trimmed.is_empty() {
                    continue;
                }
                let ev: LifecycleProgressEvent = serde_json::from_slice(trimmed)
                    .context("failed to parse LifecycleProgressEvent")?;
                on_event(&ev);
                if ev.stage == "error" {
                    stream_error = Some(
                        ev.message
                            .clone()
                            .unwrap_or_else(|| "model load failed".into()),
                    );
                }
                events.push(ev);
            }
        }

        if let Some(msg) = stream_error {
            bail!("{msg}");
        }
        Ok(events)
    }
}

/// Unified pure-Rust HTTP/1.1 + SSE client shared across `xedeek chat`, `xedeek tui`,
/// `xedeek qualify`, and `xedeek bench serve`.
#[derive(Debug, Clone)]
pub struct HttpDaemonClient {
    base_url: String,
    connect_addr: String,
    host_header: String,
    base_path: String,
    timeout: Duration,
    api_key: Option<String>,
}

impl HttpDaemonClient {
    /// Parses `base_url` (plain `http://` only) and creates a configured HTTP client.
    pub fn new(base_url: &str, timeout: Duration, api_key: Option<String>) -> Result<Self> {
        let normalized = normalize_base_url(base_url);
        let uri: Uri = normalized
            .parse()
            .with_context(|| format!("invalid OpenAI base URL '{base_url}'"))?;
        let scheme = uri.scheme_str().unwrap_or("http");
        if scheme != "http" {
            bail!(
                "unsupported URL scheme '{scheme}' in '{base_url}': XeDeek supports plain `http://` endpoints"
            );
        }
        let host = uri
            .host()
            .ok_or_else(|| anyhow::anyhow!("base URL '{base_url}' is missing a host"))?;
        let port = uri.port_u16().unwrap_or(80);
        let connect_addr = format_connect_addr(host, port);
        let host_header = if port == 80 {
            host.to_owned()
        } else {
            connect_addr.clone()
        };
        let base_path = uri.path().trim_end_matches('/').to_owned();
        Ok(Self {
            base_url: normalized,
            connect_addr,
            host_header,
            base_path,
            timeout,
            api_key,
        })
    }

    /// Returns the normalized `/v1` base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the resolved TCP connect address (`host:port`).
    #[must_use]
    pub fn connect_addr(&self) -> &str {
        &self.connect_addr
    }

    /// Returns the configured per-request timeout.
    #[must_use]
    pub const fn request_timeout(&self) -> Duration {
        self.timeout
    }

    /// Resolves a `/v1`-relative path (e.g. `"/chat/completions"` -> `"/v1/chat/completions"`).
    #[must_use]
    pub fn v1_path(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.base_path)
    }

    /// Resolves a server-root path by stripping any trailing `/v1` segment.
    #[must_use]
    pub fn root_path(&self, suffix: &str) -> String {
        let root = self
            .base_path
            .strip_suffix("/v1")
            .unwrap_or(&self.base_path)
            .trim_end_matches('/');
        format!("{root}{suffix}")
    }

    pub(crate) fn build_request(
        &self,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<Request<Full<Bytes>>> {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, &self.host_header)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(ref key) = self.api_key {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let payload = body.map_or_else(|| Full::new(Bytes::new()), |b| Full::new(Bytes::from(b)));
        builder
            .body(payload)
            .with_context(|| format!("failed to build HTTP {method} {path} request"))
    }

    pub(crate) async fn send_raw(
        &self,
        req: Request<Full<Bytes>>,
    ) -> Result<(Response<hyper::body::Incoming>, tokio::task::JoinHandle<()>)> {
        let stream = TcpStream::connect(&self.connect_addr)
            .await
            .with_context(|| format!("cannot connect to HTTP server at {}", self.connect_addr))?;
        http1_send(stream, req, "TCP").await
    }

    /// Executes `GET <path>` under `self.timeout` and parses the JSON response body.
    pub async fn get_json(&self, path: &str) -> Result<Value> {
        let req = self.build_request("GET", path, None)?;
        let raw = timeout(self.timeout, async {
            let (resp, _conn_task) = self.send_raw(req).await?;
            let status = resp.status();
            let bytes = collect_limited_body(
                resp.into_body(),
                MAX_HTTP_RESPONSE_BYTES,
                &format!("{path} response body"),
            )
            .await?;
            if !status.is_success() {
                bail!(
                    "GET {path} returned HTTP {}: {}",
                    status.as_u16(),
                    String::from_utf8_lossy(&bytes)
                );
            }
            Ok::<Bytes, anyhow::Error>(bytes)
        })
        .await
        .with_context(|| {
            format!(
                "GET {path} timed out after {:.1}s",
                self.timeout.as_secs_f64()
            )
        })??;
        serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse {path} JSON response"))
    }

    /// Queries `GET /v1/models` and returns listed model identifiers.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let parsed = self.get_json(&self.v1_path("/models")).await?;
        Ok(parsed
            .get("data")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default())
    }

    /// Queries `GET /api/metrics` at the server root and returns the JSON snapshot.
    pub async fn fetch_api_metrics(&self) -> Result<Value> {
        self.get_json(&self.root_path("/api/metrics")).await
    }
}

/// Outcome of a chat completion request against the daemon TCP HTTP API.
#[derive(Debug, Clone)]
pub enum ChatOutcome {
    /// Assistant response text collected from SSE/JSON.
    Completed(String),
    /// Server rejected because no model is loaded (`no_model_loaded`) or transitioning.
    NotReady {
        /// OpenAI error code if provided.
        code: Option<String>,
        /// Human-readable error message from the daemon.
        message: String,
    },
}

/// Incremental delta emitted by a streaming OpenAI `/v1/chat/completions` SSE frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseDelta<'a> {
    /// Incremental assistant reasoning text (`delta.reasoning_content`).
    Reasoning(&'a str),
    /// Incremental assistant content text (`delta.content`).
    Content(&'a str),
}

/// Extracts cached prompt tokens from OpenAI `usage` and llama/XeDeek `timings` objects.
#[must_use]
pub fn extract_cached_tokens(usage: &Value, timings: &Value) -> u64 {
    usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .or_else(|| usage.get("cached_tokens").and_then(Value::as_u64))
        .or_else(|| timings.get("cached_tokens").and_then(Value::as_u64))
        .unwrap_or(0)
}

/// Accumulated result of a streaming OpenAI `/v1/chat/completions` SSE response.
#[derive(Debug, Clone, Default)]
pub(crate) struct SseStreamSummary {
    pub(crate) content: String,
    pub(crate) reasoning_content: String,
    pub(crate) tool_calls: Vec<Value>,
    pub(crate) finish_reason: Option<String>,
    pub(crate) prompt_tokens: Option<u64>,
    pub(crate) completion_tokens: Option<u64>,
    pub(crate) cached_tokens: u64,
    pub(crate) ttft_ms: Option<f64>,
    pub(crate) itl_ms: Vec<f64>,
    pub(crate) sse_token_chunks: usize,
    pub(crate) timings: Option<Value>,
    pub(crate) cancelled: bool,
}

#[derive(Default)]
struct SseToolCallAccum {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Incremental OpenAI `/v1/chat/completions` SSE frame parser and accumulator shared by
/// `xedeek chat`, `xedeek tui`, `xedeek qualify`, and `xedeek bench serve`.
#[derive(Default)]
pub(crate) struct SseAccumulator {
    content: String,
    reasoning_content: String,
    finish_reason: Option<String>,
    usage: Value,
    timings: Value,
    tool_calls: BTreeMap<usize, SseToolCallAccum>,
    started: Option<Instant>,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    itl_ms: Vec<f64>,
    sse_token_chunks: usize,
}

impl SseAccumulator {
    pub(crate) fn with_start(started: Instant) -> Self {
        Self {
            started: Some(started),
            ..Self::default()
        }
    }

    pub(crate) fn feed_line(&mut self, raw_line: &str) -> Result<()> {
        self.feed_line_with_delta(raw_line, None, |_| {})
    }

    pub(crate) fn feed_line_at(&mut self, raw_line: &str, now: Option<Instant>) -> Result<()> {
        self.feed_line_with_delta(raw_line, now, |_| {})
    }

    pub(crate) fn feed_line_with_delta(
        &mut self,
        raw_line: &str,
        now: Option<Instant>,
        mut on_delta: impl FnMut(SseDelta<'_>),
    ) -> Result<()> {
        let Some(data) = raw_line.trim().strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if data.is_empty() || data == "[DONE]" {
            return Ok(());
        }
        let val: Value = serde_json::from_str(data)
            .with_context(|| format!("malformed SSE JSON frame: {data}"))?;

        if let Some(err_obj) = val.get("error") {
            let msg = err_obj
                .get("message")
                .and_then(Value::as_str)
                .map_or_else(|| err_obj.to_string(), str::to_owned);
            bail!("server SSE stream error: {msg}");
        }
        if let Some(usage) = val.get("usage").filter(|v| !v.is_null()) {
            self.usage = usage.clone();
        }
        if let Some(timings) = val.get("timings").filter(|v| !v.is_null()) {
            self.timings = timings.clone();
        }

        let mut emitted = false;
        if let Some(choice) = val["choices"].as_array().and_then(|arr| arr.first()) {
            if let Some(fr) = choice["finish_reason"].as_str() {
                self.finish_reason = Some(fr.to_owned());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta["reasoning_content"].as_str() {
                    if !r.is_empty() {
                        emitted = true;
                        on_delta(SseDelta::Reasoning(r));
                    }
                    self.reasoning_content.push_str(r);
                }
                if let Some(c) = delta["content"].as_str() {
                    if !c.is_empty() {
                        emitted = true;
                        on_delta(SseDelta::Content(c));
                    }
                    self.content.push_str(c);
                }
                if let Some(tcs) = delta["tool_calls"].as_array() {
                    emitted |= !tcs.is_empty();
                    for tc in tcs {
                        let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id) = tc["id"].as_str() {
                            id.clone_into(&mut entry.id);
                        }
                        if let Some(kind) = tc["type"].as_str() {
                            kind.clone_into(&mut entry.kind);
                        }
                        if let Some(fn_obj) = tc.get("function") {
                            if let Some(name) = fn_obj["name"].as_str() {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = fn_obj["arguments"].as_str() {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
        }

        if emitted {
            self.sse_token_chunks += 1;
            if let Some(arrival) = now {
                if let Some(prev) = self.last_token_at {
                    self.itl_ms
                        .push(arrival.saturating_duration_since(prev).as_secs_f64() * 1000.0);
                } else {
                    self.first_token_at = Some(arrival);
                }
                self.last_token_at = Some(arrival);
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> SseStreamSummary {
        let tool_calls = self
            .tool_calls
            .into_values()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": if tc.kind.is_empty() { "function" } else { tc.kind.as_str() },
                    "function": { "name": tc.name, "arguments": tc.arguments }
                })
            })
            .collect();
        let ttft_ms = match (self.started, self.first_token_at) {
            (Some(s), Some(first)) => {
                Some(first.saturating_duration_since(s).as_secs_f64() * 1000.0)
            }
            _ => None,
        };
        SseStreamSummary {
            content: self.content,
            reasoning_content: self.reasoning_content,
            tool_calls,
            finish_reason: self.finish_reason,
            prompt_tokens: self.usage["prompt_tokens"].as_u64(),
            completion_tokens: self.usage["completion_tokens"].as_u64(),
            cached_tokens: extract_cached_tokens(&self.usage, &self.timings),
            ttft_ms,
            itl_ms: self.itl_ms,
            sse_token_chunks: self.sse_token_chunks,
            timings: (!self.timings.is_null()).then_some(self.timings),
            cancelled: false,
        }
    }
}

/// Reads an HTTP/1.1 SSE response body to completion (or until `cancel` triggers), invoking
/// `on_delta` for each incremental reasoning/content delta as frames arrive.
pub(crate) async fn read_sse_stream(
    body: &mut hyper::body::Incoming,
    started: Option<Instant>,
    cancel: Option<&CancellationToken>,
    mut on_delta: impl FnMut(SseDelta<'_>),
) -> Result<SseStreamSummary> {
    let mut line_buf: Vec<u8> = Vec::with_capacity(1024);
    let mut acc = started.map_or_else(SseAccumulator::default, SseAccumulator::with_start);
    let mut cancelled = false;

    loop {
        let frame_opt = match cancel {
            Some(tok) => tokio::select! {
                () = tok.cancelled() => { cancelled = true; break; }
                next = body.frame() => next,
            },
            None => body.frame().await,
        };
        let Some(frame_res) = frame_opt else { break };
        let frame = frame_res.context("failed to read SSE stream frame")?;
        let Ok(chunk) = frame.into_data() else {
            continue;
        };
        let frame_arrived = started.map(|_| Instant::now());
        line_buf.extend_from_slice(&chunk);
        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = line_buf.drain(..=nl).collect();
            acc.feed_line_with_delta(
                &String::from_utf8_lossy(&line),
                frame_arrived,
                &mut on_delta,
            )?;
        }
    }

    if !cancelled && !line_buf.is_empty() {
        let frame_arrived = started.map(|_| Instant::now());
        acc.feed_line_with_delta(
            &String::from_utf8_lossy(&line_buf),
            frame_arrived,
            &mut on_delta,
        )?;
    }

    let mut summary = acc.finish();
    summary.cancelled = cancelled;
    Ok(summary)
}

/// Sends a streaming `/v1/chat/completions` request over TCP to `host:port`, invoking
/// `on_chunk` for each reasoning/content delta as SSE frames arrive.
pub async fn send_chat_completion<F>(
    host: &str,
    port: u16,
    model: &str,
    prompt: &str,
    mut on_chunk: F,
) -> Result<ChatOutcome>
where
    F: FnMut(&str),
{
    let addr = format_connect_addr(host, port);
    let http = HttpDaemonClient::new(&format!("http://{addr}"), Duration::from_secs(3600), None)?;
    let body = serde_json::to_vec(&json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": true
    }))
    .context("failed to serialize chat completion request")?;

    let req = http.build_request("POST", &http.v1_path("/chat/completions"), Some(body))?;
    let (resp, _conn_task) = http.send_raw(req).await?;
    let status = resp.status();
    let mut resp_body = resp.into_body();

    if status.as_u16() == 503 {
        let raw =
            collect_limited_body(resp_body, MAX_HTTP_RESPONSE_BYTES, "503 response body").await?;
        let parsed: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
        let code = parsed["error"]["code"].as_str().map(str::to_owned);
        let message = parsed["error"]["message"]
            .as_str()
            .map_or_else(|| String::from_utf8_lossy(&raw).into_owned(), str::to_owned);
        return Ok(ChatOutcome::NotReady { code, message });
    }
    if !status.is_success() {
        let raw =
            collect_limited_body(resp_body, MAX_HTTP_RESPONSE_BYTES, "error response body").await?;
        bail!(
            "HTTP {}: {}",
            status.as_u16(),
            String::from_utf8_lossy(&raw)
        );
    }

    let mut in_think = false;
    let summary = read_sse_stream(&mut resp_body, None, None, |delta| match delta {
        SseDelta::Reasoning(r) => {
            if !in_think {
                on_chunk("<think>\n");
                in_think = true;
            }
            on_chunk(r);
        }
        SseDelta::Content(c) => {
            if in_think {
                on_chunk("\n</think>\n");
                in_think = false;
            }
            on_chunk(c);
        }
    })
    .await?;
    if in_think {
        on_chunk("\n</think>");
    }

    let completed = if summary.content.is_empty() && !summary.reasoning_content.is_empty() {
        summary.reasoning_content
    } else {
        summary.content
    };
    Ok(ChatOutcome::Completed(completed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_ipv4_ipv6_and_wildcard_connect_addrs() {
        assert_eq!(format_connect_addr("0.0.0.0", 8080), "127.0.0.1:8080");
        assert_eq!(format_connect_addr("127.0.0.1", 8080), "127.0.0.1:8080");
        assert_eq!(format_connect_addr("::", 8080), "[::1]:8080");
        assert_eq!(format_connect_addr("[::]", 8080), "[::1]:8080");
        assert_eq!(format_connect_addr("::1", 8080), "[::1]:8080");
        assert_eq!(format_connect_addr("[::1]", 8080), "[::1]:8080");
        assert_eq!(
            format_connect_addr("2001:db8::1", 9000),
            "[2001:db8::1]:9000"
        );
        assert_eq!(format_connect_addr("localhost", 8080), "localhost:8080");
    }

    #[test]
    fn http_daemon_client_parses_ipv4_ipv6_and_rejects_https() {
        let v4 = HttpDaemonClient::new("http://127.0.0.1:8080/", Duration::from_secs(5), None)
            .expect("valid ipv4");
        assert_eq!(v4.base_url(), "http://127.0.0.1:8080/v1");
        assert_eq!(v4.connect_addr(), "127.0.0.1:8080");
        assert_eq!(v4.v1_path("/models"), "/v1/models");
        assert_eq!(v4.root_path("/api/metrics"), "/api/metrics");

        let v6 = HttpDaemonClient::new("http://[::1]:9090/v1", Duration::from_secs(5), None)
            .expect("valid ipv6");
        assert_eq!(v6.connect_addr(), "[::1]:9090");
        assert_eq!(v6.v1_path("/chat/completions"), "/v1/chat/completions");
        assert_eq!(v6.root_path("/api/metrics"), "/api/metrics");

        let prefixed = HttpDaemonClient::new(
            "http://127.0.0.1:8080/proxy/v1",
            Duration::from_secs(5),
            None,
        )
        .expect("prefixed");
        assert_eq!(prefixed.root_path("/api/metrics"), "/proxy/api/metrics");

        assert!(
            HttpDaemonClient::new("https://example.com", Duration::from_secs(5), None).is_err()
        );
    }

    #[test]
    fn sse_accumulator_rejects_malformed_json_and_emits_reasoning_and_content_deltas() {
        let mut acc = SseAccumulator::default();
        let mut seen: Vec<(bool, String)> = Vec::new();
        let mut cb = |delta: SseDelta<'_>| match delta {
            SseDelta::Reasoning(r) => seen.push((true, r.to_owned())),
            SseDelta::Content(c) => seen.push((false, c.to_owned())),
        };
        acc.feed_line_with_delta(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}",
            None,
            &mut cb,
        )
        .expect("reasoning frame");
        acc.feed_line_with_delta(
            "data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}",
            None,
            &mut cb,
        )
        .expect("content frame");
        let err = acc
            .feed_line_with_delta("data: {not-json", None, &mut cb)
            .expect_err("malformed SSE JSON must error loudly");
        assert!(err.to_string().contains("malformed SSE JSON frame"));
        assert_eq!(
            seen,
            vec![(true, "think ".to_owned()), (false, "answer".to_owned())]
        );
    }

    #[tokio::test]
    async fn collect_limited_body_enforces_size_cap() {
        let ok = collect_limited_body(Full::new(Bytes::from_static(b"hello")), 8, "test")
            .await
            .expect("within limit");
        assert_eq!(&ok[..], b"hello");

        let err = collect_limited_body(Full::new(Bytes::from_static(b"0123456789")), 4, "test")
            .await
            .expect_err("over limit must fail");
        assert!(err.to_string().contains("limit 4 bytes"));
    }
}
