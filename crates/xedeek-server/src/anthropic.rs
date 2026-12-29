//! Native Anthropic Messages API (`POST /v1/messages`) translation and SSE/JSON response layer.

use std::sync::Arc;
use std::time::Instant;

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_frontend::tokenizer::{
    trim_ws, ChatStreamOutput, ChatStreamParser, IncrementalDetokenizer, TokenizerError,
};
use xedeek_runtime::sampler::{ResponseFormatMode, TokenLogprob};

use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch};
use crate::forensics::{CompletionOutcome, PreparedRequest, ResponseFormat};
use crate::openai::{
    extract_tool_defs, parse_request_dto, tool_calls_to_json, validate_tool_choice_against_defs,
    CommonGenParamsDto, RequestValidationError, StopSequencesDto, ToolChoice, ValidatedChatRequest,
    ValidatedCommonParams,
};
use crate::session::{await_engine_task, DaemonServices, EngineTaskHandle, ModelSession};
use crate::sse::{
    decode_non_streaming_text, drain_stream_buffered, drain_stream_to_sse, DrainEnd,
    SseBatchEmitter, SseQueue,
};
use crate::timings::{compute_finish_reason_with_stops, compute_tpot_ms, compute_ttft_ms};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystemDto {
    Text(String),
    Blocks(Vec<AnthropicTextBlockDto>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlockDto {
    #[serde(rename = "type")]
    block_type: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageDto {
    role: String,
    content: AnthropicContentDto,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContentDto {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct AnthropicToolDto {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolChoiceDto {
    #[serde(rename = "type")]
    choice_type: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingDto {
    #[serde(rename = "type")]
    thinking_type: String,
    #[serde(default)]
    budget_tokens: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageRequest {
    #[serde(default)]
    model: Option<String>,
    max_tokens: i64,
    messages: Vec<AnthropicMessageDto>,
    #[serde(default)]
    system: Option<AnthropicSystemDto>,
    #[serde(default)]
    tools: Option<Vec<AnthropicToolDto>>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoiceDto>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingDto>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<Value>,
}

/// Builds an Anthropic-formatted JSON error response (`{"type":"error","error":{...}}`).
pub fn anthropic_error_response(
    status: StatusCode,
    err_type: &str,
    message: impl Into<String>,
) -> Response {
    let body = json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message.into(),
        }
    });
    (status, Json(body)).into_response()
}

pub(crate) fn anthropic_unavailable_response(message: &str) -> Response {
    let mut resp =
        anthropic_error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", message);
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

fn flatten_tool_result_content(val: Option<&Value>) -> Result<String, RequestValidationError> {
    let Some(v) = val else {
        return Ok(String::new());
    };
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut out = String::new();
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(t);
                    }
                }
            }
            Ok(out)
        }
        _ => Err(RequestValidationError::new(
            "invalid_request",
            "`tool_result.content` must be a string or array of content blocks",
        )),
    }
}

fn convert_system(
    system: Option<AnthropicSystemDto>,
) -> Result<Option<String>, RequestValidationError> {
    let Some(sys) = system else {
        return Ok(None);
    };
    let text = match sys {
        AnthropicSystemDto::Text(s) => s,
        AnthropicSystemDto::Blocks(blocks) => {
            let mut parts = Vec::with_capacity(blocks.len());
            for b in blocks {
                if b.block_type != "text" {
                    return Err(RequestValidationError::new(
                        "invalid_request",
                        format!(
                            "Unsupported `system` block type `{}`: expected \"text\"",
                            b.block_type
                        ),
                    ));
                }
                if !b.text.is_empty() {
                    parts.push(b.text);
                }
            }
            parts.join("\n")
        }
    };
    Ok((!text.is_empty()).then_some(text))
}

fn convert_user_blocks(
    blocks: &[Value],
    out_messages: &mut Vec<Value>,
) -> Result<(), RequestValidationError> {
    let mut user_parts: Vec<Value> = Vec::new();
    let mut has_image = false;
    for block in blocks {
        let btype = block.get("type").and_then(Value::as_str).ok_or_else(|| {
            RequestValidationError::new("invalid_request", "Content block missing `type`")
        })?;
        match btype {
            "text" => {
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                user_parts.push(json!({ "type": "text", "text": text }));
            }
            "image" => {
                let src = block.get("source").ok_or_else(|| {
                    RequestValidationError::new("invalid_request", "Image block missing `source`")
                })?;
                if src.get("type").and_then(Value::as_str) != Some("base64") {
                    return Err(RequestValidationError::new(
                        "invalid_request",
                        "Only `base64` image sources are supported",
                    ));
                }
                let media = src
                    .get("media_type")
                    .and_then(Value::as_str)
                    .filter(|s| s.starts_with("image/"))
                    .ok_or_else(|| {
                        RequestValidationError::new("invalid_request", "Invalid image `media_type`")
                    })?;
                let data = src.get("data").and_then(Value::as_str).ok_or_else(|| {
                    RequestValidationError::new("invalid_request", "Image `source.data` missing")
                })?;
                has_image = true;
                user_parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:{media};base64,{data}") },
                }));
            }
            "tool_result" => {
                let call_id = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .map(trim_ws)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RequestValidationError::new(
                            "invalid_request",
                            "`tool_result` block requires non-empty `tool_use_id`",
                        )
                    })?;
                let content = flatten_tool_result_content(block.get("content"))?;
                out_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }));
            }
            other => {
                return Err(RequestValidationError::new(
                    "invalid_request",
                    format!("Unsupported user content block type `{other}`"),
                ));
            }
        }
    }
    if !user_parts.is_empty() {
        let content = if has_image {
            Value::Array(user_parts)
        } else {
            let joined = user_parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            Value::String(joined)
        };
        out_messages.push(json!({ "role": "user", "content": content }));
    }
    Ok(())
}

fn convert_assistant_blocks(
    blocks: &[Value],
    out_messages: &mut Vec<Value>,
) -> Result<(), RequestValidationError> {
    let mut text_parts = Vec::new();
    let mut think_parts = Vec::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        let btype = block.get("type").and_then(Value::as_str).ok_or_else(|| {
            RequestValidationError::new("invalid_request", "Content block missing `type`")
        })?;
        match btype {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_parts.push(t);
                }
            }
            "thinking" => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    think_parts.push(t);
                }
            }
            "redacted_thinking" => {}
            "tool_use" => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .map(trim_ws)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RequestValidationError::new(
                            "invalid_request",
                            "`tool_use` block requires non-empty `id`",
                        )
                    })?;
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .map(trim_ws)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RequestValidationError::new(
                            "invalid_request",
                            "`tool_use` block requires non-empty `name`",
                        )
                    })?;
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": input.to_string(),
                    }
                }));
            }
            other => {
                return Err(RequestValidationError::new(
                    "invalid_request",
                    format!("Unsupported assistant content block type `{other}`"),
                ));
            }
        }
    }
    let mut msg = Map::from_iter([
        ("role".into(), json!("assistant")),
        ("content".into(), json!(text_parts.join(""))),
    ]);
    if !think_parts.is_empty() {
        msg.insert("reasoning_content".into(), json!(think_parts.join("")));
    }
    if !tool_calls.is_empty() {
        msg.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    out_messages.push(Value::Object(msg));
    Ok(())
}

fn convert_anthropic_thinking(
    thinking: Option<AnthropicThinkingDto>,
) -> Result<(bool, Option<usize>), RequestValidationError> {
    let Some(t) = thinking else {
        return Ok((false, None));
    };
    match t.thinking_type.as_str() {
        "disabled" => Ok((false, None)),
        "enabled" => {
            let raw = t.budget_tokens.ok_or_else(|| {
                RequestValidationError::new(
                    "invalid_thinking_budget",
                    "`thinking.budget_tokens` is required when `thinking.type = \"enabled\"`",
                )
            })?;
            if raw <= 0 {
                return Err(RequestValidationError::new(
                    "invalid_thinking_budget",
                    "`thinking.budget_tokens` must be a positive integer",
                ));
            }
            let budget = usize::try_from(raw).map_err(|_| {
                RequestValidationError::new(
                    "invalid_thinking_budget",
                    "`thinking.budget_tokens` is out of range",
                )
            })?;
            Ok((true, Some(budget)))
        }
        other => Err(RequestValidationError::new(
            "invalid_thinking",
            format!("Invalid `thinking.type` `{other}`: expected \"enabled\" or \"disabled\""),
        )),
    }
}

fn convert_anthropic_tools_and_choice(
    tools: Option<Vec<AnthropicToolDto>>,
    tool_choice: Option<AnthropicToolChoiceDto>,
) -> Result<(Vec<Value>, Vec<crate::openai::ToolDef>, ToolChoice), RequestValidationError> {
    let openai_tools: Vec<Value> = tools
        .unwrap_or_default()
        .into_iter()
        .map(|tool| {
            let mut f = Map::from_iter([("name".into(), json!(tool.name))]);
            if let Some(desc) = tool.description {
                f.insert("description".into(), json!(desc));
            }
            if let Some(schema) = tool.input_schema {
                f.insert("parameters".into(), schema);
            }
            json!({ "type": "function", "function": Value::Object(f) })
        })
        .collect();
    let tool_defs = extract_tool_defs(&openai_tools);
    let parsed_choice = match tool_choice {
        None => ToolChoice::Auto,
        Some(tc) => match tc.choice_type.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "any" => ToolChoice::Required,
            "tool" => {
                let name = tc
                    .name
                    .as_deref()
                    .map(trim_ws)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        RequestValidationError::new(
                            "invalid_tool_choice",
                            "`tool_choice.name` is required when `type = \"tool\"`",
                        )
                    })?;
                ToolChoice::Function(name.to_owned())
            }
            other => {
                return Err(RequestValidationError::new(
                    "invalid_tool_choice",
                    format!(
                        "Invalid `tool_choice.type` `{other}`: expected \"auto\", \"none\", \"any\", or \"tool\""
                    ),
                ));
            }
        },
    };
    let tool_choice = validate_tool_choice_against_defs(parsed_choice, &tool_defs)?;
    Ok((openai_tools, tool_defs, tool_choice))
}

/// Parses and validates an Anthropic `POST /v1/messages` JSON body into a [`ValidatedChatRequest`]
/// ready for [`ModelSession`].
///
/// # Errors
///
/// Returns [`RequestValidationError`] if JSON is malformed or any Anthropic field is invalid.
pub fn parse_anthropic_request(
    raw_body: &[u8],
) -> Result<ValidatedChatRequest, RequestValidationError> {
    let (_raw_val, dto): (Value, AnthropicMessageRequest) =
        parse_request_dto(raw_body, "Anthropic messages request")?;
    if dto.messages.is_empty() {
        return Err(RequestValidationError::new(
            "empty_messages",
            "`messages` must be a non-empty array",
        ));
    }
    let mut openai_messages = Vec::with_capacity(dto.messages.len() + 1);
    if let Some(sys) = convert_system(dto.system)? {
        openai_messages.push(json!({ "role": "system", "content": sys }));
    }
    for msg in &dto.messages {
        match (msg.role.as_str(), &msg.content) {
            ("user", AnthropicContentDto::Text(s)) => {
                openai_messages.push(json!({ "role": "user", "content": s }));
            }
            ("assistant", AnthropicContentDto::Text(s)) => {
                openai_messages.push(json!({ "role": "assistant", "content": s }));
            }
            ("user", AnthropicContentDto::Blocks(blocks)) => {
                convert_user_blocks(blocks, &mut openai_messages)?;
            }
            ("assistant", AnthropicContentDto::Blocks(blocks)) => {
                convert_assistant_blocks(blocks, &mut openai_messages)?;
            }
            (other, _) => {
                return Err(RequestValidationError::new(
                    "invalid_role",
                    format!("Invalid message role `{other}`: expected \"user\" or \"assistant\""),
                ));
            }
        }
    }

    let (openai_tools, tool_defs, tool_choice) =
        convert_anthropic_tools_and_choice(dto.tools, dto.tool_choice)?;
    let tool_count = openai_tools.len();
    let (enable_thinking, thinking_budget) = convert_anthropic_thinking(dto.thinking)?;

    let mut translated_body = Map::from_iter([("messages".into(), Value::Array(openai_messages))]);
    if let Some(model) = dto.model {
        translated_body.insert("model".into(), json!(model));
    }
    if !openai_tools.is_empty() {
        translated_body.insert("tools".into(), Value::Array(openai_tools));
    }
    let common_dto = CommonGenParamsDto {
        max_tokens: Some(dto.max_tokens),
        temperature: dto.temperature,
        top_p: dto.top_p,
        top_k: dto.top_k,
        min_p: dto.min_p,
        stop: dto.stop_sequences.map(StopSequencesDto::Many),
        stream: dto.stream,
        seed: dto.seed,
        ..CommonGenParamsDto::default()
    };
    let common = ValidatedCommonParams::parse(
        Value::Object(translated_body),
        common_dto,
        None,
        None,
        ResponseFormatMode::Text,
    )?;

    Ok(ValidatedChatRequest {
        common,
        has_tools: tool_count > 0 && tool_choice != ToolChoice::None,
        tool_count,
        tool_defs,
        tool_choice,
        enable_thinking,
        thinking_budget,
    })
}

fn parse_tool_input(raw_args: &str) -> Value {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val @ Value::Object(_)) => val,
        Ok(other) => json!({ "value": other }),
        Err(_) => json!({ "raw": trimmed }),
    }
}

fn anthropic_stop_reason(has_tool_calls: bool, hit_stop: bool, base_finish: &str) -> &'static str {
    if has_tool_calls {
        "tool_use"
    } else if hit_stop {
        "stop_sequence"
    } else if base_finish == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn sse_event(name: &str, payload: &Value) -> Event {
    Event::default().event(name).data(payload.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    Thinking,
    Text,
}

struct AnthropicSseEmitter<'a> {
    req: &'a PreparedRequest,
    parser: ChatStreamParser,
    next_index: usize,
    active: Option<(usize, ActiveBlock)>,
    emitted_tool_calls: bool,
    cached_reasoning: String,
    cached_content: String,
    logged_content: String,
    logged_tool_calls: Vec<Value>,
}

impl<'a> AnthropicSseEmitter<'a> {
    fn new(req: &'a PreparedRequest) -> Self {
        let style = match req.format {
            ResponseFormat::Chat(style) => style,
            ResponseFormat::TextCompletion => {
                unreachable!("Anthropic /v1/messages always prepares Chat format")
            }
        };
        Self {
            req,
            parser: ChatStreamParser::new(style, req.initially_in_think, req.has_tools),
            next_index: 0,
            active: None,
            emitted_tool_calls: false,
            cached_reasoning: String::new(),
            cached_content: String::new(),
            logged_content: String::new(),
            logged_tool_calls: Vec::new(),
        }
    }

    fn message_start_event(&self) -> Event {
        sse_event(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.req.cmpl_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.req.model_name,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": self.req.prompt_len,
                        "output_tokens": 0,
                    }
                }
            }),
        )
    }

    fn close_active(&mut self, out: &mut Vec<Event>) {
        if let Some((idx, _)) = self.active.take() {
            out.push(sse_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
    }

    fn ensure_block(&mut self, kind: ActiveBlock, out: &mut Vec<Event>) -> usize {
        if let Some((idx, cur)) = self.active {
            if cur == kind {
                return idx;
            }
            self.close_active(out);
        }
        let idx = self.next_index;
        self.next_index += 1;
        let block = match kind {
            ActiveBlock::Thinking => json!({ "type": "thinking", "thinking": "" }),
            ActiveBlock::Text => json!({ "type": "text", "text": "" }),
        };
        out.push(sse_event(
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": block,
            }),
        ));
        self.active = Some((idx, kind));
        idx
    }

    fn emit_parsed(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>) {
        self.cached_reasoning.push_str(&parsed.reasoning);
        self.cached_content.push_str(&parsed.raw_content);
        if !parsed.reasoning.is_empty() {
            let idx = self.ensure_block(ActiveBlock::Thinking, out);
            out.push(sse_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "thinking_delta", "thinking": parsed.reasoning },
                }),
            ));
        }
        if !parsed.content.is_empty() {
            if self.req.session_log_enabled {
                self.logged_content.push_str(&parsed.content);
            }
            let idx = self.ensure_block(ActiveBlock::Text, out);
            out.push(sse_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": parsed.content },
                }),
            ));
        }
        for tc in &parsed.tool_calls {
            self.close_active(out);
            self.emitted_tool_calls = true;
            if self.req.session_log_enabled {
                self.logged_tool_calls.push(json!({
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }));
            }
            let idx = self.next_index;
            self.next_index += 1;
            out.push(sse_event(
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": {},
                    }
                }),
            ));
            if !tc.arguments.is_empty() {
                out.push(sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc.arguments,
                        }
                    }),
                ));
            }
            out.push(sse_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
    }

    fn finish_stream(
        &mut self,
        tail: &str,
        hit_stop: bool,
        base_finish: &str,
        output_tokens: usize,
        out: &mut Vec<Event>,
    ) -> &'static str {
        if !tail.is_empty() {
            let parsed = self.parser.push(tail);
            self.emit_parsed(&parsed, out);
        }
        let rem = self.parser.flush();
        self.emit_parsed(&rem, out);
        self.close_active(out);
        let stop_reason = anthropic_stop_reason(self.emitted_tool_calls, hit_stop, base_finish);
        out.push(sse_event(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null,
                },
                "usage": { "output_tokens": output_tokens },
            }),
        ));
        out.push(sse_event(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
        stop_reason
    }
}

impl SseBatchEmitter for AnthropicSseEmitter<'_> {
    fn decode_batch(
        &mut self,
        detok: &mut IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, TokenizerError> {
        self.parser.decode(detok, ids)
    }

    fn emit_batch(
        &mut self,
        text: &str,
        _batch_logprobs: &[TokenLogprob],
        _decode_token: &mut dyn FnMut(u32) -> String,
        out: &mut Vec<Event>,
    ) {
        if text.is_empty() {
            return;
        }
        let parsed = self.parser.push(text);
        self.emit_parsed(&parsed, out);
    }
}

fn finish_anthropic_sse_error(sse_tx: SseQueue, err_type: &str, message: &str) {
    sse_tx.finish(vec![sse_event(
        "error",
        &json!({
            "type": "error",
            "error": { "type": err_type, "message": message },
        }),
    )]);
}

fn finalize_anthropic_sse_ok(
    session: &ModelSession,
    req: &PreparedRequest,
    drain: &crate::sse::DrainOutcome,
    m: &GenMetrics,
    emitter: &mut AnthropicSseEmitter<'_>,
    sse_tx: SseQueue,
) -> (&'static str, f64) {
    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if session.is_cancelled() {
        finish_anthropic_sse_error(
            sse_tx,
            "overloaded_error",
            "Server shutting down or model unloading",
        );
        return ("shutdown", 0.0);
    }
    if drain.end == DrainEnd::Closed || (m.cancelled && !hit_stop) {
        return ("disconnect", 0.0);
    }
    let base_finish = compute_finish_reason_with_stops(
        &m.generated,
        req.effective_eos_id,
        &req.effective_stop_token_ids,
    );
    let tail = if hit_stop { "" } else { drain.tail.as_str() };
    let mut events = Vec::new();
    let final_stop =
        emitter.finish_stream(tail, hit_stop, base_finish, m.generated.len(), &mut events);
    if !hit_stop {
        session.cache_assistant_turn(
            req.prev_turn_fnv1a,
            &emitter.cached_content,
            &emitter.cached_reasoning,
            &m.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        );
    }
    sse_tx.finish(events);
    let t_end = Instant::now();
    let dec_ms = if m.decode_ms > 0.0 {
        m.decode_ms
    } else {
        drain.t_first.map_or(0.0, |tf| {
            t_end.saturating_duration_since(tf).as_secs_f64() * 1000.0
        })
    };
    (final_stop, dec_ms)
}

pub(crate) fn spawn_anthropic_sse_response(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let (sse_tx, sse_rx) = SseQueue::channel(token_rx.max_capacity() + 1);

    tokio::spawn(async move {
        let drop_guard = cancel.clone().drop_guard();
        let mut emitter = AnthropicSseEmitter::new(&req);
        if sse_tx
            .try_batch(vec![emitter.message_start_event()], &cancel)
            .is_err()
        {
            let (queue_wait_ms, gen_res, mut active_guard) =
                await_engine_task(engine_task, req.t_enqueue).await;
            let gen = gen_res.unwrap_or_default();
            let empty_tc = json!([]);
            session.finalize_completion(
                &services,
                &req,
                &CompletionOutcome::aborted(
                    "disconnect",
                    queue_wait_ms,
                    0.0,
                    0.0,
                    req.t_arrival.elapsed().as_secs_f64(),
                    &gen,
                    &empty_tc,
                ),
                &mut active_guard,
                drop_guard,
            );
            return;
        }

        let drain = drain_stream_to_sse(
            &services,
            &session,
            &req,
            token_rx,
            &cancel,
            &sse_tx,
            &mut emitter,
        )
        .await;
        let (queue_wait_ms, gen_res, mut active_guard) =
            await_engine_task(engine_task, req.t_enqueue).await;
        let ttft_ms = gen_res.as_ref().map_or(0.0, |m| {
            compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms)
        });

        let (finish_reason, final_metrics, mut effective_decode_ms) = match (drain.end, gen_res) {
            (DrainEnd::Overflow, Ok(m)) => {
                finish_anthropic_sse_error(
                    sse_tx,
                    "overloaded_error",
                    "Client did not consume the event stream fast enough",
                );
                ("error", m, 0.0)
            }
            (_, Ok(m)) => {
                let (stop, dec_ms) =
                    finalize_anthropic_sse_ok(&session, &req, &drain, &m, &mut emitter, sse_tx);
                (stop, m, dec_ms)
            }
            (_, Err(err)) => {
                let (err_type, msg) = match &err {
                    InferenceError::InvalidRequest(m) => ("invalid_request_error", m.as_str()),
                    InferenceError::Execution(_)
                    | InferenceError::MultimodalPrefixEvicted { .. } => {
                        ("api_error", "Internal inference error")
                    }
                };
                finish_anthropic_sse_error(sse_tx, err_type, msg);
                ("error", GenMetrics::default(), 0.0)
            }
        };

        let wall_s = req.t_arrival.elapsed().as_secs_f64();
        if effective_decode_ms <= 0.0 {
            effective_decode_ms = final_metrics.decode_ms;
        }
        let tpot_ms = compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
        let tc_val = Value::Array(emitter.logged_tool_calls);
        session.finalize_completion(
            &services,
            &req,
            &CompletionOutcome {
                stream: true,
                finish_reason,
                queue_wait_ms,
                ttft_ms,
                decode_ms: effective_decode_ms,
                tpot_ms,
                wall_s,
                content: &emitter.logged_content,
                reasoning: &emitter.cached_reasoning,
                tool_calls: &tc_val,
                gen: &final_metrics,
            },
            &mut active_guard,
            drop_guard,
        );
    });

    Sse::new(sse_rx)
        .keep_alive(KeepAlive::default())
        .into_response()
}

struct AnthropicBuiltMessage {
    payload: Value,
    stop_reason: &'static str,
    text: String,
    reasoning: String,
    logged_tc: Value,
}

fn build_anthropic_message(
    session: &ModelSession,
    req: &PreparedRequest,
    m: &GenMetrics,
    hit_stop: bool,
    logprobs: &mut Vec<TokenLogprob>,
) -> AnthropicBuiltMessage {
    let (parser, raw_content, truncated_by_stop) =
        decode_non_streaming_text(session, req, &m.generated, logprobs);
    let mut parser = parser.expect("chat decoder created for Anthropic message");
    let (a, b) = (parser.push(&raw_content), parser.flush());
    let reasoning = format!("{}{}", a.reasoning, b.reasoning);
    let raw_cached = format!("{}{}", a.raw_content, b.raw_content);
    let mut text = format!("{}{}", a.content, b.content);
    let mut tool_calls = a.tool_calls;
    tool_calls.extend(b.tool_calls);
    if !tool_calls.is_empty() {
        text = trim_ws(&text).to_string();
    }
    if !hit_stop && !truncated_by_stop {
        session.cache_assistant_turn(
            req.prev_turn_fnv1a,
            &raw_cached,
            &reasoning,
            &m.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        );
    }

    let base_finish = compute_finish_reason_with_stops(
        &m.generated,
        req.effective_eos_id,
        &req.effective_stop_token_ids,
    );
    let stop_reason = anthropic_stop_reason(
        !tool_calls.is_empty(),
        hit_stop || truncated_by_stop,
        base_finish,
    );

    let mut content_blocks = Vec::new();
    if !reasoning.is_empty() {
        content_blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    if !text.is_empty() || (reasoning.is_empty() && tool_calls.is_empty()) {
        content_blocks.push(json!({ "type": "text", "text": text }));
    }
    for tc in &tool_calls {
        content_blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": parse_tool_input(&tc.arguments),
        }));
    }
    let payload = json!({
        "id": req.cmpl_id,
        "type": "message",
        "role": "assistant",
        "model": req.model_name,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": req.prompt_len,
            "output_tokens": m.generated.len(),
            "cache_read_input_tokens": m.cached_tokens,
        },
    });
    let logged_tc = if tool_calls.is_empty() {
        json!([])
    } else {
        tool_calls_to_json(&tool_calls)
    };
    AnthropicBuiltMessage {
        payload,
        stop_reason,
        text,
        reasoning,
        logged_tc,
    }
}

pub(crate) async fn finish_anthropic_non_streaming(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let drop_guard = cancel.clone().drop_guard();
    let mut drain = drain_stream_buffered(&services, &session, &req, token_rx, &cancel).await;
    let (queue_wait_ms, gen_res, mut active_guard) =
        await_engine_task(engine_task, req.t_enqueue).await;
    let wall_s = req.t_arrival.elapsed().as_secs_f64();

    let m = match gen_res {
        Ok(m) => m,
        Err(err) => {
            let (empty, empty_tc) = (GenMetrics::default(), json!([]));
            session.finalize_completion(
                &services,
                &req,
                &CompletionOutcome::aborted(
                    "error",
                    queue_wait_ms,
                    0.0,
                    0.0,
                    wall_s,
                    &empty,
                    &empty_tc,
                ),
                &mut active_guard,
                drop_guard,
            );
            return match err {
                InferenceError::InvalidRequest(msg) => {
                    anthropic_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
                }
                InferenceError::Execution(_) | InferenceError::MultimodalPrefixEvicted { .. } => {
                    anthropic_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "api_error",
                        "Internal inference error",
                    )
                }
            };
        }
    };

    let ttft_ms = compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms);
    let tpot_ms = compute_tpot_ms(m.generated.len(), m.decode_ms);
    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if m.cancelled && !hit_stop {
        let shutting_down = session.is_cancelled();
        let empty_tc = json!([]);
        session.finalize_completion(
            &services,
            &req,
            &CompletionOutcome::aborted(
                if shutting_down {
                    "shutdown"
                } else {
                    "disconnect"
                },
                queue_wait_ms,
                ttft_ms,
                tpot_ms,
                wall_s,
                &m,
                &empty_tc,
            ),
            &mut active_guard,
            drop_guard,
        );
        return if shutting_down {
            anthropic_unavailable_response("Server shutting down or model unloading")
        } else {
            StatusCode::from_u16(499)
                .unwrap_or(StatusCode::BAD_REQUEST)
                .into_response()
        };
    }

    let built = build_anthropic_message(&session, &req, &m, hit_stop, &mut drain.logprobs);
    session.finalize_completion(
        &services,
        &req,
        &CompletionOutcome {
            stream: false,
            finish_reason: built.stop_reason,
            queue_wait_ms,
            ttft_ms,
            decode_ms: m.decode_ms,
            tpot_ms,
            wall_s,
            content: &built.text,
            reasoning: &built.reasoning,
            tool_calls: &built.logged_tc,
            gen: &m,
        },
        &mut active_guard,
        drop_guard,
    );
    Json(built.payload).into_response()
}
