//! Native Anthropic Messages API (`POST /v1/messages`) translation and SSE/JSON response layer.

use std::sync::Arc;

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_frontend::tokenizer::{trim_ws, ChatStreamOutput};
use xedeek_runtime::sampler::ResponseFormatMode;

use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch};
use crate::forensics::PreparedRequest;
use crate::openai::{
    extract_tool_defs, parse_request_dto, validate_tool_choice_against_defs, CommonGenParamsDto,
    RequestValidationError, StopSequencesDto, ToolChoice, ValidatedChatRequest,
    ValidatedCommonParams,
};
use crate::session::{DaemonServices, EngineTaskHandle, ModelSession};
use crate::sse::{
    finish_protocol_chat_non_streaming, spawn_protocol_sse_response, sse_named_event,
    DecodedChatCompletion, NonStreamingChatProtocol, SseProtocolEmitter, SseProtocolError,
};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    Thinking,
    Text,
}

#[derive(Default)]
struct AnthropicSseEmitter {
    next_index: usize,
    active: Option<(usize, ActiveBlock)>,
    emitted_tool_calls: bool,
}

impl AnthropicSseEmitter {
    fn close_active(&mut self, out: &mut Vec<Event>) {
        if let Some((idx, _)) = self.active.take() {
            out.push(sse_named_event(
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
        out.push(sse_named_event(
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
}

impl SseProtocolEmitter for AnthropicSseEmitter {
    fn initial_events(&mut self, req: &PreparedRequest) -> Vec<Event> {
        vec![sse_named_event(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": req.cmpl_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": req.model_name,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": req.prompt_len,
                        "output_tokens": 0,
                    }
                }
            }),
        )]
    }

    fn emit_parsed(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>) {
        if !parsed.reasoning.is_empty() {
            let idx = self.ensure_block(ActiveBlock::Thinking, out);
            out.push(sse_named_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "thinking_delta", "thinking": parsed.reasoning },
                }),
            ));
        }
        if !parsed.content.is_empty() {
            let idx = self.ensure_block(ActiveBlock::Text, out);
            out.push(sse_named_event(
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
            let idx = self.next_index;
            self.next_index += 1;
            out.push(sse_named_event(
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
                out.push(sse_named_event(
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
            out.push(sse_named_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
    }

    fn finish_ok(
        &mut self,
        _req: &PreparedRequest,
        hit_stop: bool,
        base_finish: &'static str,
        metrics: &GenMetrics,
        out: &mut Vec<Event>,
    ) -> &'static str {
        self.close_active(out);
        let stop_reason = anthropic_stop_reason(self.emitted_tool_calls, hit_stop, base_finish);
        out.push(sse_named_event(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null,
                },
                "usage": { "output_tokens": metrics.generated.len() },
            }),
        ));
        out.push(sse_named_event(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
        stop_reason
    }

    fn emit_error(
        &mut self,
        _req: &PreparedRequest,
        err: SseProtocolError<'_>,
        out: &mut Vec<Event>,
    ) {
        let (err_type, message) = match err {
            SseProtocolError::Overflow => (
                "overloaded_error",
                "Client did not consume the event stream fast enough",
            ),
            SseProtocolError::Shutdown => (
                "overloaded_error",
                "Server shutting down or model unloading",
            ),
            SseProtocolError::Engine(InferenceError::InvalidRequest(m)) => {
                ("invalid_request_error", m.as_str())
            }
            SseProtocolError::Engine(
                InferenceError::Execution(_) | InferenceError::MultimodalPrefixEvicted { .. },
            ) => ("api_error", "Internal inference error"),
        };
        out.push(sse_named_event(
            "error",
            &json!({
                "type": "error",
                "error": { "type": err_type, "message": message },
            }),
        ));
    }
}

pub(crate) fn spawn_anthropic_sse_response(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    spawn_protocol_sse_response(
        services,
        session,
        req,
        token_rx,
        engine_task,
        cancel,
        AnthropicSseEmitter::default(),
    )
}

struct AnthropicNonStreaming;

impl NonStreamingChatProtocol for AnthropicNonStreaming {
    fn map_engine_error(&self, err: InferenceError) -> Response {
        match err {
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
        }
    }

    fn map_shutdown_error(&self) -> Response {
        anthropic_unavailable_response("Server shutting down or model unloading")
    }

    fn build_payload(
        self,
        req: &PreparedRequest,
        metrics: &GenMetrics,
        decoded: &DecodedChatCompletion,
    ) -> (Value, &'static str) {
        let stop_reason = anthropic_stop_reason(
            !decoded.tool_calls.is_empty(),
            decoded.hit_stop,
            decoded.base_finish,
        );
        let mut content_blocks = Vec::new();
        if !decoded.reasoning.is_empty() {
            content_blocks.push(json!({ "type": "thinking", "thinking": decoded.reasoning }));
        }
        if !decoded.text.is_empty()
            || (decoded.reasoning.is_empty() && decoded.tool_calls.is_empty())
        {
            content_blocks.push(json!({ "type": "text", "text": decoded.text }));
        }
        for tc in &decoded.tool_calls {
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
                "output_tokens": metrics.generated.len(),
                "cache_read_input_tokens": metrics.cached_tokens,
            },
        });
        (payload, stop_reason)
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
    finish_protocol_chat_non_streaming(
        services,
        session,
        req,
        token_rx,
        engine_task,
        cancel,
        AnthropicNonStreaming,
    )
    .await
}
