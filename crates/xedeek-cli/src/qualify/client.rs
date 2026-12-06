//! OpenAI-compatible HTTP/1.1 client for `xedeek qualify` supporting both
//! non-streaming JSON responses and Server-Sent Events (SSE) streaming.

use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use http_body_util::Full;
use hyper::{header, Request, Uri};
use serde_json::{json, Map, Value};
use tokio::time::timeout;

pub use crate::client::extract_cached_tokens;
use crate::client::{
    collect_limited_body, format_connect_addr, read_sse_stream, send_tcp_http1, SseAccumulator,
    SseStreamSummary, MAX_HTTP_RESPONSE_BYTES,
};
use crate::qualify::prompts::normalize_base_url;

/// Wire transport mode for `/v1/chat/completions` qualification requests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ResponseMode {
    /// Non-streaming JSON response (`"stream": false`, default).
    #[default]
    Json,
    /// Server-Sent Events streaming response (`"stream": true`).
    Stream,
}

/// Request payload for `POST /v1/chat/completions`.
#[derive(Debug, Clone)]
pub struct ChatCompletionRequest {
    /// OpenAI chat messages JSON array.
    pub messages: Vec<Value>,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature.
    pub temperature: f64,
    /// Optional OpenAI function/tool declarations.
    pub tools: Option<Vec<Value>>,
    /// Optional additional top-level fields merged into the JSON body (e.g. `chat_template_kwargs`).
    pub extra_body: Option<Map<String, Value>>,
}

/// Normalized completion response from either JSON or SSE streaming mode.
#[derive(Debug, Clone, Default)]
pub struct ChatCompletionResponse {
    /// Assistant message content text.
    pub content: String,
    /// Optional reasoning trace (`message.reasoning_content`).
    pub reasoning_content: String,
    /// OpenAI `tool_calls` array from the assistant message.
    pub tool_calls: Vec<Value>,
    /// OpenAI `finish_reason` (`"stop"`, `"length"`, `"tool_calls"`, ...).
    pub finish_reason: Option<String>,
    /// Prompt tokens reported in `usage.prompt_tokens`.
    pub prompt_tokens: Option<u64>,
    /// Completion tokens reported in `usage.completion_tokens`.
    pub completion_tokens: Option<u64>,
    /// Prompt prefix cache hit tokens extracted from `usage` or `timings`.
    pub cached_tokens: u64,
    /// End-to-end request wall time in seconds.
    pub wall_s: f64,
    /// Client-measured time to first non-empty SSE token chunk in milliseconds (`None` in non-streaming mode).
    pub ttft_ms: Option<f64>,
    /// Client-measured inter-token/chunk arrival latencies in milliseconds across SSE chunks.
    pub itl_ms: Vec<f64>,
    /// Number of non-empty SSE delta token chunks observed on the stream.
    pub sse_token_chunks: usize,
    /// Raw server `timings` object from the response or final SSE frame, when present.
    pub timings: Option<Value>,
}

impl ChatCompletionResponse {
    fn from_sse(summary: SseStreamSummary) -> Self {
        Self {
            content: summary.content,
            reasoning_content: summary.reasoning_content,
            tool_calls: summary.tool_calls,
            finish_reason: summary.finish_reason,
            prompt_tokens: summary.prompt_tokens,
            completion_tokens: summary.completion_tokens,
            cached_tokens: summary.cached_tokens,
            wall_s: 0.0,
            ttft_ms: summary.ttft_ms,
            itl_ms: summary.itl_ms,
            sse_token_chunks: summary.sse_token_chunks,
            timings: summary.timings,
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedEndpoint {
    normalized_base_url: String,
    connect_addr: String,
    host_header: String,
    base_path: String,
}

impl ParsedEndpoint {
    fn parse(base_url: &str) -> Result<Self> {
        let normalized_base_url = normalize_base_url(base_url);
        let uri: Uri = normalized_base_url
            .parse()
            .with_context(|| format!("invalid OpenAI base URL '{base_url}'"))?;
        let scheme = uri.scheme_str().unwrap_or("http");
        if scheme != "http" {
            bail!(
                "unsupported URL scheme '{scheme}' in '{base_url}': `xedeek qualify` supports plain `http://` endpoints"
            );
        }
        let host = uri
            .host()
            .ok_or_else(|| anyhow::anyhow!("base URL '{base_url}' is missing a host"))?;
        let port = uri.port_u16().unwrap_or(80);
        let connect_addr = format_connect_addr(host, port);
        let base_path = uri.path().trim_end_matches('/').to_owned();
        Ok(Self {
            normalized_base_url,
            connect_addr: connect_addr.clone(),
            host_header: connect_addr,
            base_path,
        })
    }

    fn path_for(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.base_path)
    }

    fn root_path_for(&self, suffix: &str) -> String {
        let root = self
            .base_path
            .strip_suffix("/v1")
            .unwrap_or(&self.base_path);
        format!("{root}{suffix}")
    }
}

/// Pure-Rust OpenAI-compatible HTTP/1.1 client for live server qualification.
#[derive(Debug, Clone)]
pub struct OpenAiQualifyClient {
    endpoint: ParsedEndpoint,
    model: String,
    timeout: Duration,
    api_key: Option<String>,
    mode: ResponseMode,
}

impl OpenAiQualifyClient {
    /// Constructs a new qualification client targeting `base_url` and `model`.
    pub fn new(
        base_url: &str,
        model: impl Into<String>,
        timeout: Duration,
        api_key: Option<String>,
        mode: ResponseMode,
    ) -> Result<Self> {
        let endpoint = ParsedEndpoint::parse(base_url)?;
        Ok(Self {
            endpoint,
            model: model.into(),
            timeout,
            api_key,
            mode,
        })
    }

    /// Returns the normalized `/v1` base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.endpoint.normalized_base_url
    }

    /// Returns the target model identifier.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Returns the configured wire response mode (`Json` or `Stream`).
    #[must_use]
    pub const fn mode(&self) -> ResponseMode {
        self.mode
    }

    fn build_request(
        &self,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<Request<Full<Bytes>>> {
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, &self.endpoint.host_header)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(ref key) = self.api_key {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
        }
        let payload = body.map_or_else(|| Full::new(Bytes::new()), |b| Full::new(Bytes::from(b)));
        builder
            .body(payload)
            .with_context(|| format!("failed to build HTTP {method} {path} request"))
    }

    async fn send_http(
        &self,
        req: Request<Full<Bytes>>,
    ) -> Result<(
        hyper::Response<hyper::body::Incoming>,
        tokio::task::JoinHandle<()>,
    )> {
        send_tcp_http1(&self.endpoint.connect_addr, req).await
    }

    /// Executes `GET /v1/models` and returns the listed model IDs.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let path = self.endpoint.path_for("/models");
        let req = self.build_request("GET", &path, None)?;
        let raw = timeout(self.timeout, async {
            let (resp, _conn_task) = self.send_http(req).await?;
            let status = resp.status();
            let bytes = collect_limited_body(
                resp.into_body(),
                MAX_HTTP_RESPONSE_BYTES,
                "/models response body",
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

        let parsed: Value =
            serde_json::from_slice(&raw).context("failed to parse /models JSON response")?;
        let ids = parsed
            .get("data")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        Ok(ids)
    }

    /// Executes `GET /api/metrics` against the server root and returns the parsed JSON snapshot.
    ///
    /// Strips any trailing `/v1` segment from the configured base URL so both
    /// `http://127.0.0.1:8080` and `http://127.0.0.1:8080/v1` resolve to `/api/metrics`.
    pub async fn fetch_api_metrics(&self) -> Result<Value> {
        let path = self.endpoint.root_path_for("/api/metrics");
        let req = self.build_request("GET", &path, None)?;
        let raw = timeout(self.timeout, async {
            let (resp, _conn_task) = self.send_http(req).await?;
            let status = resp.status();
            let bytes = collect_limited_body(
                resp.into_body(),
                MAX_HTTP_RESPONSE_BYTES,
                "/api/metrics response body",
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

        serde_json::from_slice(&raw).context("failed to parse /api/metrics JSON response")
    }

    /// Executes `POST /v1/chat/completions` according to [`Self::mode`].
    pub async fn chat(&self, request: &ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        let mut payload = Map::new();
        payload.insert("model".to_owned(), Value::String(self.model.clone()));
        payload.insert(
            "messages".to_owned(),
            Value::Array(request.messages.clone()),
        );
        payload.insert("max_tokens".to_owned(), json!(request.max_tokens));
        payload.insert("temperature".to_owned(), json!(request.temperature));
        let streaming = self.mode == ResponseMode::Stream;
        payload.insert("stream".to_owned(), Value::Bool(streaming));
        if streaming {
            payload.insert(
                "stream_options".to_owned(),
                json!({ "include_usage": true }),
            );
        }
        if let Some(ref tools) = request.tools {
            if !tools.is_empty() {
                payload.insert("tools".to_owned(), Value::Array(tools.clone()));
            }
        }
        if let Some(ref extra) = request.extra_body {
            for (k, v) in extra {
                payload.insert(k.clone(), v.clone());
            }
        }

        let body_bytes = serde_json::to_vec(&Value::Object(payload))
            .context("failed to serialize chat request")?;
        let path = self.endpoint.path_for("/chat/completions");
        let http_req = self.build_request("POST", &path, Some(body_bytes))?;
        let started = Instant::now();

        let outcome = timeout(self.timeout, async {
            let (resp, _conn_task) = self.send_http(http_req).await?;
            let status = resp.status();
            let is_sse = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
            let mut body = resp.into_body();

            if !status.is_success() {
                let err_bytes =
                    collect_limited_body(body, MAX_HTTP_RESPONSE_BYTES, "error response body")
                        .await?;
                bail!(
                    "POST {path} returned HTTP {}: {}",
                    status.as_u16(),
                    String::from_utf8_lossy(&err_bytes)
                );
            }

            if streaming || is_sse {
                read_sse_stream(&mut body, Some(started), |_| {})
                    .await
                    .map(ChatCompletionResponse::from_sse)
            } else {
                let raw = collect_limited_body(
                    body,
                    MAX_HTTP_RESPONSE_BYTES,
                    "chat completion response body",
                )
                .await?;
                parse_json_chat_response(&raw)
            }
        })
        .await
        .with_context(|| {
            format!(
                "POST {path} timed out after {:.1}s",
                self.timeout.as_secs_f64()
            )
        })??;

        Ok(ChatCompletionResponse {
            wall_s: started.elapsed().as_secs_f64(),
            ..outcome
        })
    }
}

/// Parses a non-streaming OpenAI `/v1/chat/completions` JSON response body.
pub fn parse_json_chat_response(raw: &[u8]) -> Result<ChatCompletionResponse> {
    let body: Value =
        serde_json::from_slice(raw).context("failed to parse chat completion JSON response")?;
    if let Some(err_obj) = body.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err_obj.to_string(), str::to_owned);
        bail!("server returned error payload: {msg}");
    }

    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .cloned()
        .unwrap_or(Value::Null);
    let msg = choice.get("message").cloned().unwrap_or(Value::Null);
    let usage = body.get("usage").cloned().unwrap_or(Value::Null);
    let timings = body.get("timings").cloned().unwrap_or(Value::Null);

    let content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let reasoning_content = msg
        .get("reasoning_content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let tool_calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
    let completion_tokens = usage.get("completion_tokens").and_then(Value::as_u64);
    let cached_tokens = extract_cached_tokens(&usage, &timings);

    let timings_opt = (!timings.is_null()).then_some(timings);

    Ok(ChatCompletionResponse {
        content,
        reasoning_content,
        tool_calls,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        wall_s: 0.0,
        ttft_ms: None,
        itl_ms: Vec::new(),
        sse_token_chunks: 0,
        timings: timings_opt,
    })
}

/// Parses a complete raw SSE stream payload (useful for offline unit testing).
pub fn parse_sse_chat_payload(raw: &str) -> Result<ChatCompletionResponse> {
    let mut acc = SseAccumulator::default();
    for line in raw.lines() {
        acc.feed_line(line)?;
    }
    Ok(ChatCompletionResponse::from_sse(acc.finish()))
}

/// Parses timestamped SSE lines against a synthetic `started` origin for deterministic
/// unit testing of client-side TTFT and ITL recording (zero sleeps).
pub fn parse_sse_chat_lines_at(
    started: Instant,
    lines: &[(&str, Instant)],
) -> Result<ChatCompletionResponse> {
    let mut acc = SseAccumulator::with_start(started);
    for &(line, ts) in lines {
        acc.feed_line_at(line, Some(ts))?;
    }
    Ok(ChatCompletionResponse::from_sse(acc.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_cached_tokens_respects_precedence() {
        let details = json!({
            "prompt_tokens_details": { "cached_tokens": 128 },
            "cached_tokens": 64
        });
        let timings = json!({ "cached_tokens": 32 });
        assert_eq!(extract_cached_tokens(&details, &timings), 128);

        let usage_direct = json!({ "cached_tokens": 64 });
        assert_eq!(extract_cached_tokens(&usage_direct, &timings), 64);

        assert_eq!(extract_cached_tokens(&Value::Null, &timings), 32);
        assert_eq!(extract_cached_tokens(&Value::Null, &Value::Null), 0);
    }

    #[test]
    fn parse_sse_accumulates_content_reasoning_tools_and_errors() {
        let stream = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step1 \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n",
            "data: [DONE]\n\n"
        );
        let parsed = parse_sse_chat_payload(stream).expect("valid SSE stream");
        assert_eq!(parsed.reasoning_content, "step1 ");
        assert_eq!(parsed.content, "hello world");
        assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
        assert_eq!(parsed.prompt_tokens, Some(10));
        assert_eq!(parsed.completion_tokens, Some(2));
        assert_eq!(parsed.cached_tokens, 8);

        let err_stream = "data: {\"error\":{\"message\":\"kv cache exhausted\"}}\n\n";
        let err = parse_sse_chat_payload(err_stream).expect_err("SSE error must fail");
        assert!(err.to_string().contains("kv cache exhausted"));
    }

    #[test]
    fn endpoint_parser_supports_ipv4_ipv6_and_rejects_https() {
        let v4 = ParsedEndpoint::parse("http://127.0.0.1:8080/").expect("valid ipv4");
        assert_eq!(v4.normalized_base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(v4.connect_addr, "127.0.0.1:8080");
        assert_eq!(v4.path_for("/models"), "/v1/models");
        assert_eq!(v4.root_path_for("/api/metrics"), "/api/metrics");

        let v6 = ParsedEndpoint::parse("http://[::1]:9090/v1").expect("valid ipv6");
        assert_eq!(v6.connect_addr, "[::1]:9090");
        assert_eq!(v6.path_for("/chat/completions"), "/v1/chat/completions");
        assert_eq!(v6.root_path_for("/api/metrics"), "/api/metrics");

        let prefixed = ParsedEndpoint::parse("http://127.0.0.1:8080/proxy/v1").expect("prefixed");
        assert_eq!(prefixed.root_path_for("/api/metrics"), "/proxy/api/metrics");

        assert!(ParsedEndpoint::parse("https://example.com").is_err());
    }

    #[test]
    fn sse_accumulator_records_deterministic_ttft_itl_and_timings() {
        let t0 = Instant::now();
        let t_first = t0 + Duration::from_millis(45);
        let t_second = t_first + Duration::from_millis(12);
        let t_third = t_second + Duration::from_millis(18);
        let t_usage = t_third + Duration::from_millis(5);

        let lines = [
            // Role-only frame without content must NOT trigger TTFT.
            (
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}",
                t0 + Duration::from_millis(10),
            ),
            (
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}",
                t_first,
            ),
            (
                "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}",
                t_second,
            ),
            (
                "data: {\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}",
                t_third,
            ),
            (
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":16}},\"timings\":{\"accept_rate\":0.75,\"tokens_per_step\":3.25}}",
                t_usage,
            ),
            ("data: [DONE]", t_usage),
        ];

        let parsed = parse_sse_chat_lines_at(t0, &lines).expect("valid timestamped SSE");
        assert_eq!(parsed.content, "Hello world!");
        assert_eq!(parsed.sse_token_chunks, 3);
        let ttft = parsed.ttft_ms.expect("ttft recorded");
        assert!((ttft - 45.0).abs() < 1e-3, "got ttft={ttft}");
        assert_eq!(parsed.itl_ms.len(), 2);
        assert!((parsed.itl_ms[0] - 12.0).abs() < 1e-3);
        assert!((parsed.itl_ms[1] - 18.0).abs() < 1e-3);
        assert_eq!(parsed.cached_tokens, 16);
        let timings = parsed.timings.expect("timings preserved");
        assert_eq!(timings["accept_rate"], json!(0.75));
        assert_eq!(timings["tokens_per_step"], json!(3.25));
    }
}
