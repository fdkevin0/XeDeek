//! Pure-Rust HTTP/1.1 clients over Unix Domain Sockets (daemon control plane)
//! and TCP (OpenAI data plane) built on `hyper` + `tokio`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper::header;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use tokio::net::{TcpStream, UnixStream};
use xedeek_server::{
    DaemonModelsResponse, DaemonStatusResponse, LifecycleProgressEvent, LoadRequest,
    ReloadConfigResponse, UnloadRequest, UnloadResponse,
};

/// Maximum HTTP response body size buffered in memory by CLI clients (`32 MiB`).
pub(crate) const MAX_HTTP_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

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
    ) -> Result<(
        hyper::Response<hyper::body::Incoming>,
        tokio::task::JoinHandle<()>,
    )> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .with_context(|| {
                format!(
                    "cannot connect to XeDeek daemon socket at {} (is `xedeek daemon` running?)",
                    self.socket_path.display()
                )
            })?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io)
            .await
            .context("daemon UDS HTTP/1.1 handshake failed")?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender
            .send_request(req)
            .await
            .context("daemon UDS HTTP/1.1 request failed")?;
        Ok((resp, conn_task))
    }

    async fn request_json<T: DeserializeOwned>(
        &self,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<T> {
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("http://localhost{path}"))
            .header(header::HOST, "localhost");
        let payload = if let Some(bytes) = body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Full::new(Bytes::from(bytes))
        } else {
            Full::new(Bytes::new())
        };
        let req = builder
            .body(payload)
            .context("failed to build UDS request")?;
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
    ///
    /// Returns the collected events once the stream completes, or an error if the daemon
    /// emits an `"error"` event or non-2xx HTTP status.
    pub async fn load_stream<F>(
        &self,
        req: &LoadRequest,
        mut on_event: F,
    ) -> Result<Vec<LifecycleProgressEvent>>
    where
        F: FnMut(&LifecycleProgressEvent),
    {
        let payload = serde_json::to_vec(req).context("failed to serialize LoadRequest")?;
        let http_req = Request::builder()
            .method("POST")
            .uri("http://localhost/v1/daemon/load")
            .header(header::HOST, "localhost")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(payload)))
            .context("failed to build load request")?;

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

/// Formats a `(host, port)` pair into a valid TCP socket address and HTTP `Host` header,
/// mapping wildcard bind hosts to loopback and bracketing bare IPv6 literals.
#[must_use]
pub fn format_connect_addr(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    let connect_host = match trimmed {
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
    if let Some(n) = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
    {
        return n;
    }
    if let Some(n) = usage.get("cached_tokens").and_then(Value::as_u64) {
        return n;
    }
    if let Some(n) = timings.get("cached_tokens").and_then(Value::as_u64) {
        return n;
    }
    0
}

/// Sends a single HTTP/1.1 request over a fresh TCP connection to `addr`.
pub(crate) async fn send_tcp_http1(
    addr: &str,
    req: Request<Full<Bytes>>,
) -> Result<(
    hyper::Response<hyper::body::Incoming>,
    tokio::task::JoinHandle<()>,
)> {
    let stream = TcpStream::connect(addr)
        .await
        .with_context(|| format!("cannot connect to HTTP server at {addr}"))?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io)
        .await
        .context("HTTP/1.1 handshake failed")?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender
        .send_request(req)
        .await
        .context("HTTP/1.1 request failed")?;
    Ok((resp, conn_task))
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
}

#[derive(Default)]
struct SseToolCallAccum {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Incremental OpenAI `/v1/chat/completions` SSE frame parser and accumulator shared by
/// `xedeek chat`, `xedeek qualify`, and `xedeek bench serve`.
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
        let trimmed = raw_line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            return Ok(());
        };
        let data = data.trim();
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

        if let Some(usage) = val.get("usage") {
            if !usage.is_null() {
                self.usage = usage.clone();
            }
        }
        if let Some(timings) = val.get("timings") {
            if !timings.is_null() {
                self.timings = timings.clone();
            }
        }

        let mut emitted_token_delta = false;
        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(fr.to_owned());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                    if !r.is_empty() {
                        emitted_token_delta = true;
                        on_delta(SseDelta::Reasoning(r));
                    }
                    self.reasoning_content.push_str(r);
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    if !c.is_empty() {
                        emitted_token_delta = true;
                        on_delta(SseDelta::Content(c));
                    }
                    self.content.push_str(c);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    if !tcs.is_empty() {
                        emitted_token_delta = true;
                    }
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            id.clone_into(&mut entry.id);
                        }
                        if let Some(kind) = tc.get("type").and_then(Value::as_str) {
                            kind.clone_into(&mut entry.kind);
                        }
                        if let Some(fn_obj) = tc.get("function") {
                            if let Some(name) = fn_obj.get("name").and_then(Value::as_str) {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = fn_obj.get("arguments").and_then(Value::as_str) {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
        }

        if emitted_token_delta {
            self.sse_token_chunks += 1;
            if let Some(arrival) = now {
                if self.first_token_at.is_none() {
                    self.first_token_at = Some(arrival);
                    self.last_token_at = Some(arrival);
                } else if let Some(prev) = self.last_token_at {
                    let delta_ms = arrival.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                    self.itl_ms.push(delta_ms);
                    self.last_token_at = Some(arrival);
                }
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
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                })
            })
            .collect();
        let prompt_tokens = self.usage.get("prompt_tokens").and_then(Value::as_u64);
        let completion_tokens = self.usage.get("completion_tokens").and_then(Value::as_u64);
        let cached_tokens = extract_cached_tokens(&self.usage, &self.timings);
        let ttft_ms = match (self.started, self.first_token_at) {
            (Some(s), Some(first)) => {
                Some(first.saturating_duration_since(s).as_secs_f64() * 1000.0)
            }
            _ => None,
        };
        let timings = (!self.timings.is_null()).then_some(self.timings);
        SseStreamSummary {
            content: self.content,
            reasoning_content: self.reasoning_content,
            tool_calls,
            finish_reason: self.finish_reason,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            ttft_ms,
            itl_ms: self.itl_ms,
            sse_token_chunks: self.sse_token_chunks,
            timings,
        }
    }
}

/// Reads an HTTP/1.1 SSE response body to completion, invoking `on_delta` for each
/// incremental reasoning/content delta as frames arrive.
pub(crate) async fn read_sse_stream(
    body: &mut hyper::body::Incoming,
    started: Option<Instant>,
    mut on_delta: impl FnMut(SseDelta<'_>),
) -> Result<SseStreamSummary> {
    let mut line_buf: Vec<u8> = Vec::with_capacity(1024);
    let mut acc = started.map_or_else(SseAccumulator::default, SseAccumulator::with_start);

    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.context("failed to read SSE stream frame")?;
        let Ok(chunk) = frame.into_data() else {
            continue;
        };
        let frame_arrived = started.map(|_| Instant::now());
        line_buf.extend_from_slice(&chunk);
        while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = line_buf.drain(..=nl).collect();
            let text = String::from_utf8_lossy(&line);
            acc.feed_line_with_delta(&text, frame_arrived, &mut on_delta)?;
        }
    }

    if !line_buf.is_empty() {
        let frame_arrived = started.map(|_| Instant::now());
        let text = String::from_utf8_lossy(&line_buf);
        acc.feed_line_with_delta(&text, frame_arrived, &mut on_delta)?;
    }

    Ok(acc.finish())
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
    let body = serde_json::to_vec(&json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": true
    }))
    .context("failed to serialize chat completion request")?;

    let req = Request::builder()
        .method("POST")
        .uri("http://localhost/v1/chat/completions")
        .header(header::HOST, &addr)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(body)))
        .context("failed to build chat completion request")?;

    let (resp, _conn_task) = send_tcp_http1(&addr, req).await?;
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
    let emit = |delta: SseDelta<'_>| match delta {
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
    };
    let summary = read_sse_stream(&mut resp_body, None, emit).await?;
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
