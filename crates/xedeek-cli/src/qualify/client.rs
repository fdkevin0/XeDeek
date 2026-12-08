//! OpenAI-compatible HTTP/1.1 client for `xedeek qualify` and `xedeek bench serve`,
//! built on top of [`HttpDaemonClient`].

use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use hyper::header;
use serde_json::{json, Map, Value};
use tokio::time::timeout;

pub use crate::client::extract_cached_tokens;
use crate::client::{
    collect_limited_body, read_sse_stream, HttpDaemonClient, SseAccumulator, SseStreamSummary,
    MAX_HTTP_RESPONSE_BYTES,
};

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
    fn from_sse(s: SseStreamSummary) -> Self {
        Self {
            content: s.content,
            reasoning_content: s.reasoning_content,
            tool_calls: s.tool_calls,
            finish_reason: s.finish_reason,
            prompt_tokens: s.prompt_tokens,
            completion_tokens: s.completion_tokens,
            cached_tokens: s.cached_tokens,
            wall_s: 0.0,
            ttft_ms: s.ttft_ms,
            itl_ms: s.itl_ms,
            sse_token_chunks: s.sse_token_chunks,
            timings: s.timings,
        }
    }
}

/// Pure-Rust OpenAI-compatible HTTP/1.1 client for live server qualification and serving benchmarks.
#[derive(Debug, Clone)]
pub struct OpenAiQualifyClient {
    http: HttpDaemonClient,
    model: String,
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
        Ok(Self {
            http: HttpDaemonClient::new(base_url, timeout, api_key)?,
            model: model.into(),
            mode,
        })
    }

    /// Returns the normalized `/v1` base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        self.http.base_url()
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

    /// Executes `GET /v1/models` and returns the listed model IDs.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        self.http.list_models().await
    }

    /// Executes `GET /api/metrics` against the server root and returns the parsed JSON snapshot.
    pub async fn fetch_api_metrics(&self) -> Result<Value> {
        self.http.fetch_api_metrics().await
    }

    /// Executes `POST /v1/chat/completions` according to [`Self::mode`].
    pub async fn chat(&self, request: &ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        let streaming = self.mode == ResponseMode::Stream;
        let mut payload = Map::from_iter([
            ("model".to_owned(), Value::String(self.model.clone())),
            (
                "messages".to_owned(),
                Value::Array(request.messages.clone()),
            ),
            ("max_tokens".to_owned(), json!(request.max_tokens)),
            ("temperature".to_owned(), json!(request.temperature)),
            ("stream".to_owned(), Value::Bool(streaming)),
        ]);
        if streaming {
            payload.insert(
                "stream_options".to_owned(),
                json!({ "include_usage": true }),
            );
        }
        if let Some(tools) = request.tools.as_ref().filter(|t| !t.is_empty()) {
            payload.insert("tools".to_owned(), Value::Array(tools.clone()));
        }
        if let Some(ref extra) = request.extra_body {
            payload.extend(extra.iter().map(|(k, v)| (k.clone(), v.clone())));
        }

        let body_bytes = serde_json::to_vec(&Value::Object(payload))
            .context("failed to serialize chat request")?;
        let path = self.http.v1_path("/chat/completions");
        let http_req = self.http.build_request("POST", &path, Some(body_bytes))?;
        let req_timeout = self.http.request_timeout();
        let started = Instant::now();

        let outcome = timeout(req_timeout, async {
            let (resp, _conn_task) = self.http.send_raw(http_req).await?;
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
                read_sse_stream(&mut body, Some(started), None, |_| {})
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
                req_timeout.as_secs_f64()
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
    let choice = &body["choices"][0];
    let msg = &choice["message"];
    let usage = &body["usage"];
    let timings = &body["timings"];
    Ok(ChatCompletionResponse {
        content: msg["content"].as_str().unwrap_or_default().to_owned(),
        reasoning_content: msg["reasoning_content"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        tool_calls: msg["tool_calls"].as_array().cloned().unwrap_or_default(),
        finish_reason: choice["finish_reason"].as_str().map(str::to_owned),
        prompt_tokens: usage["prompt_tokens"].as_u64(),
        completion_tokens: usage["completion_tokens"].as_u64(),
        cached_tokens: extract_cached_tokens(usage, timings),
        wall_s: 0.0,
        ttft_ms: None,
        itl_ms: Vec::new(),
        sse_token_chunks: 0,
        timings: (!timings.is_null()).then(|| timings.clone()),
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
        assert_eq!(
            extract_cached_tokens(&json!({ "cached_tokens": 64 }), &timings),
            64
        );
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

        let err =
            parse_sse_chat_payload("data: {\"error\":{\"message\":\"kv cache exhausted\"}}\n\n")
                .expect_err("SSE error must fail");
        assert!(err.to_string().contains("kv cache exhausted"));
    }

    #[test]
    fn sse_accumulator_records_deterministic_ttft_itl_and_timings() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_millis(45);
        let t2 = t1 + Duration::from_millis(12);
        let t3 = t2 + Duration::from_millis(18);
        let t4 = t3 + Duration::from_millis(5);
        let lines = [
            (
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}",
                t0 + Duration::from_millis(10),
            ),
            ("data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}", t1),
            ("data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}", t2),
            (
                "data: {\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}",
                t3,
            ),
            (
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":32,\"completion_tokens\":3,\"prompt_tokens_details\":{\"cached_tokens\":16}},\"timings\":{\"accept_rate\":0.75,\"tokens_per_step\":3.25}}",
                t4,
            ),
            ("data: [DONE]", t4),
        ];
        let parsed = parse_sse_chat_lines_at(t0, &lines).expect("valid timestamped SSE");
        assert_eq!(parsed.content, "Hello world!");
        assert_eq!(parsed.sse_token_chunks, 3);
        assert!((parsed.ttft_ms.expect("ttft") - 45.0).abs() < 1e-3);
        assert_eq!(parsed.itl_ms.len(), 2);
        assert!((parsed.itl_ms[0] - 12.0).abs() < 1e-3);
        assert!((parsed.itl_ms[1] - 18.0).abs() < 1e-3);
        assert_eq!(parsed.cached_tokens, 16);
        let timings = parsed.timings.expect("timings preserved");
        assert_eq!(timings["accept_rate"], json!(0.75));
        assert_eq!(timings["tokens_per_step"], json!(3.25));
    }
}
