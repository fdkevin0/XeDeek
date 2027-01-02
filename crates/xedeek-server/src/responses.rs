//! Native OpenAI Responses API (`POST /v1/responses`) translation and SSE/JSON response layer.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::sse::Event;
use axum::response::Response;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_frontend::tokenizer::{trim_ws, ChatStreamOutput};
use xedeek_runtime::sampler::ResponseFormatMode;

use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch};
use crate::forensics::PreparedRequest;
use crate::openai::{
    extract_tool_defs, openai_error_response, parse_request_dto, unix_epoch_sec,
    validate_json_schema_spec, validate_openai_tool_choice, CommonGenParamsDto,
    JsonSchemaFormatDto, ReasoningEffort, RequestValidationError, StopSequencesDto, ToolChoice,
    ToolDef, ValidatedChatRequest, ValidatedCommonParams,
};
use crate::session::{DaemonServices, EngineTaskHandle, ModelSession};
use crate::sse::{
    finish_protocol_chat_non_streaming, spawn_protocol_sse_response, sse_named_event,
    DecodedChatCompletion, NonStreamingChatProtocol, SseProtocolEmitter, SseProtocolError,
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInputDto {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct ResponsesTextDto {
    #[serde(default)]
    format: Option<ResponsesTextFormatDto>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextFormatDto {
    #[serde(rename = "type")]
    format_type: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    schema: Option<Value>,
    #[serde(default)]
    json_schema: Option<JsonSchemaFormatDto>,
}

#[derive(Debug, Deserialize)]
struct ResponsesReasoningDto {
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    summary: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponsesRequestDto {
    #[serde(default)]
    model: Option<String>,
    input: ResponsesInputDto,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    text: Option<ResponsesTextDto>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoningDto>,
    #[serde(default)]
    max_output_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    stop: Option<StopSequencesDto>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    prompt_cache_retention: Option<String>,
    #[serde(default)]
    ignore_eos: bool,
}

/// Request metadata echoed in OpenAI Responses API JSON and SSE response envelopes.
#[derive(Debug, Clone)]
pub struct ResponsesMeta {
    /// Unix timestamp in seconds when the response was created.
    pub created_at: i64,
    /// Optional instructions echoed in the response object.
    pub instructions: Option<String>,
    /// Optional validated `max_output_tokens`.
    pub max_output_tokens: Option<usize>,
    /// Whether parallel tool calls are allowed (default `true`).
    pub parallel_tool_calls: bool,
    /// Effective `top_p` sampling parameter.
    pub top_p: f32,
    /// Request metadata object (defaults to `{}`).
    pub metadata: Value,
}

fn bad_req(msg: impl Into<String>) -> RequestValidationError {
    RequestValidationError::new("invalid_request", msg)
}

fn require_non_empty_str<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    ctx: &str,
) -> Result<&'a str, RequestValidationError> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(trim_ws)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad_req(format!("{ctx} requires non-empty `{key}`")))
}

fn flatten_output_value(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .or_else(|| item.get("text").and_then(Value::as_str))
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
    }
}

fn convert_message_parts(parts: &[Value]) -> Result<Value, RequestValidationError> {
    let mut normalized = Vec::with_capacity(parts.len());
    let mut has_image = false;
    for part in parts {
        let ptype = part
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| bad_req("Message content part missing `type`"))?;
        match ptype {
            "input_text" | "output_text" | "text" => {
                let text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad_req(format!("`{ptype}` part requires string `text`")))?;
                normalized.push(json!({ "type": "text", "text": text }));
            }
            "refusal" => {
                if let Some(r) = part.get("refusal").and_then(Value::as_str) {
                    normalized.push(json!({ "type": "text", "text": r }));
                }
            }
            "input_image" | "image_url" => {
                let url = part
                    .get("image_url")
                    .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                    .ok_or_else(|| bad_req(format!("`{ptype}` part requires `image_url`")))?;
                has_image = true;
                normalized.push(json!({
                    "type": "image_url",
                    "image_url": { "url": url },
                }));
            }
            other => {
                return Err(bad_req(format!(
                    "Unsupported message content part type `{other}`"
                )));
            }
        }
    }
    if has_image {
        Ok(Value::Array(normalized))
    } else {
        let joined = normalized
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        Ok(Value::String(joined))
    }
}

fn convert_message_item(
    obj: &Map<String, Value>,
    out_messages: &mut Vec<Value>,
) -> Result<(), RequestValidationError> {
    let raw_role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| bad_req("Message item requires string `role`"))?;
    let role = match raw_role {
        "system" | "developer" => "system",
        "user" => "user",
        "assistant" => "assistant",
        other => {
            return Err(RequestValidationError::new(
                "invalid_role",
                format!(
                    "Invalid message role `{other}`: expected \"system\", \"developer\", \"user\", or \"assistant\""
                ),
            ));
        }
    };
    let content = match obj.get("content") {
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Array(parts)) => convert_message_parts(parts)?,
        _ => {
            return Err(bad_req(
                "Message `content` must be a string or array of content parts",
            ));
        }
    };
    out_messages.push(json!({ "role": role, "content": content }));
    Ok(())
}

fn push_function_call_item(
    obj: &Map<String, Value>,
    out_messages: &mut Vec<Value>,
) -> Result<(), RequestValidationError> {
    let call_id = obj
        .get("call_id")
        .or_else(|| obj.get("id"))
        .and_then(Value::as_str)
        .map(trim_ws)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad_req("`function_call` item requires non-empty `call_id`"))?;
    let name = require_non_empty_str(obj, "name", "`function_call` item")?;
    let arguments = match obj.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "{}".to_owned(),
        Some(other) => other.to_string(),
    };
    let tc = json!({
        "id": call_id,
        "type": "function",
        "function": { "name": name, "arguments": arguments },
    });
    if let Some(last) = out_messages
        .last_mut()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
    {
        if let Some(map) = last.as_object_mut() {
            match map.get_mut("tool_calls").and_then(Value::as_array_mut) {
                Some(arr) => arr.push(tc),
                None => {
                    map.insert("tool_calls".into(), Value::Array(vec![tc]));
                }
            }
            return Ok(());
        }
    }
    out_messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [tc],
    }));
    Ok(())
}

fn convert_input_items(
    input: ResponsesInputDto,
    instructions: Option<&str>,
) -> Result<Vec<Value>, RequestValidationError> {
    let mut messages = Vec::new();
    if let Some(inst) = instructions.map(trim_ws).filter(|s| !s.is_empty()) {
        messages.push(json!({ "role": "system", "content": inst }));
    }
    match input {
        ResponsesInputDto::Text(text) => {
            if text.is_empty() {
                return Err(RequestValidationError::new(
                    "empty_input",
                    "`input` must be a non-empty string or non-empty item array",
                ));
            }
            messages.push(json!({ "role": "user", "content": text }));
        }
        ResponsesInputDto::Items(items) => {
            if items.is_empty() {
                return Err(RequestValidationError::new(
                    "empty_input",
                    "`input` must be a non-empty string or non-empty item array",
                ));
            }
            for item in &items {
                let obj = item
                    .as_object()
                    .ok_or_else(|| bad_req("Each `input` item must be a JSON object"))?;
                match obj.get("type").and_then(Value::as_str) {
                    None | Some("message") => convert_message_item(obj, &mut messages)?,
                    Some("function_call") => push_function_call_item(obj, &mut messages)?,
                    Some("function_call_output") => {
                        let call_id =
                            require_non_empty_str(obj, "call_id", "`function_call_output` item")?;
                        let content = flatten_output_value(obj.get("output"));
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content,
                        }));
                    }
                    Some("reasoning") => {}
                    Some(other) => {
                        return Err(bad_req(format!("Unsupported `input` item type `{other}`")));
                    }
                }
            }
        }
    }
    if messages.is_empty() {
        return Err(RequestValidationError::new(
            "empty_input",
            "`input` did not contain any message or tool items",
        ));
    }
    Ok(messages)
}

fn normalize_responses_tools(
    tools: Option<Vec<Value>>,
) -> Result<(Vec<Value>, Vec<ToolDef>), RequestValidationError> {
    let mut normalized = Vec::new();
    for tool in tools.unwrap_or_default() {
        let obj = tool.as_object().ok_or_else(|| {
            RequestValidationError::new("invalid_tool", "Each tool must be an object")
        })?;
        let ttype = obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        if ttype != "function" {
            return Err(RequestValidationError::new(
                "invalid_tool",
                format!("Unsupported tool type `{ttype}`: only \"function\" tools are supported"),
            ));
        }
        let fn_obj = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(trim_ws)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                RequestValidationError::new(
                    "invalid_tool",
                    "Function tool requires a non-empty `name`",
                )
            })?;
        let mut func = Map::from_iter([("name".into(), json!(name))]);
        if let Some(desc) = fn_obj.get("description").and_then(Value::as_str) {
            func.insert("description".into(), json!(desc));
        }
        if let Some(params) = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .filter(|v| v.is_object())
        {
            func.insert("parameters".into(), params.clone());
        }
        normalized.push(json!({ "type": "function", "function": Value::Object(func) }));
    }
    let defs = extract_tool_defs(&normalized);
    Ok((normalized, defs))
}

fn parse_responses_text_format(
    text: Option<ResponsesTextDto>,
) -> Result<ResponseFormatMode, RequestValidationError> {
    let Some(fmt) = text.and_then(|t| t.format) else {
        return Ok(ResponseFormatMode::Text);
    };
    match fmt.format_type.as_str() {
        "text" => Ok(ResponseFormatMode::Text),
        "json_object" => Ok(ResponseFormatMode::JsonObject),
        "json_schema" => {
            let (name, schema) = match fmt.json_schema {
                Some(nested) => (nested.name, nested.schema),
                None => (fmt.name.unwrap_or_default(), fmt.schema),
            };
            validate_json_schema_spec(&name, schema, "text.format")
        }
        other => Err(RequestValidationError::new(
            "invalid_response_format",
            format!(
                "Invalid `text.format.type` `{other}`: expected \"text\", \"json_object\", or \"json_schema\""
            ),
        )),
    }
}

fn parse_responses_reasoning(
    reasoning: Option<ResponsesReasoningDto>,
) -> Result<(bool, Option<usize>), RequestValidationError> {
    let Some(r) = reasoning else {
        return Ok((false, None));
    };
    if let Some(summary) = r.summary.as_deref() {
        match trim_ws(summary).to_ascii_lowercase().as_str() {
            "auto" | "concise" | "detailed" => {}
            other => {
                return Err(RequestValidationError::new(
                    "invalid_reasoning_summary",
                    format!(
                        "Invalid `reasoning.summary` `{other}`: expected \"auto\", \"concise\", or \"detailed\""
                    ),
                ));
            }
        }
    }
    let Some(effort) = r.effort.as_deref() else {
        return Ok((false, None));
    };
    match trim_ws(effort).to_ascii_lowercase().as_str() {
        "none" => Ok((false, None)),
        "minimal" => Ok((true, Some(128))),
        "xhigh" => Ok((true, Some(8192))),
        other => {
            let tier = ReasoningEffort::parse(other)?;
            Ok((true, Some(tier.default_thinking_budget())))
        }
    }
}

/// Parses and validates an OpenAI `POST /v1/responses` JSON body into a [`ValidatedChatRequest`]
/// and [`ResponsesMeta`] ready for [`ModelSession`].
///
/// # Errors
///
/// Returns [`RequestValidationError`] if JSON is malformed or any Responses API parameter is invalid.
pub fn parse_responses_request(
    raw_body: &[u8],
) -> Result<(ValidatedChatRequest, ResponsesMeta), RequestValidationError> {
    let (_raw_val, dto): (Value, ResponsesRequestDto) =
        parse_request_dto(raw_body, "responses request")?;
    if dto
        .previous_response_id
        .as_deref()
        .map(trim_ws)
        .is_some_and(|s| !s.is_empty())
    {
        return Err(RequestValidationError::new(
            "unsupported_parameter",
            "`previous_response_id` is not supported in stateless mode; pass full conversation history in `input`",
        ));
    }
    if let Some(max_out) = dto.max_output_tokens {
        if max_out <= 0 {
            return Err(RequestValidationError::new(
                "invalid_max_tokens",
                "`max_output_tokens` must be a positive integer",
            ));
        }
    }
    let metadata = match dto.metadata {
        None | Some(Value::Null) => json!({}),
        Some(obj @ Value::Object(_)) => obj,
        Some(_) => return Err(bad_req("`metadata` must be a JSON object")),
    };

    let openai_messages = convert_input_items(dto.input, dto.instructions.as_deref())?;
    let (openai_tools, tool_defs) = normalize_responses_tools(dto.tools)?;
    let tool_count = openai_tools.len();
    let tool_choice = validate_openai_tool_choice(dto.tool_choice.as_ref(), &tool_defs, true)?;
    let response_format = parse_responses_text_format(dto.text)?;
    let (enable_thinking, thinking_budget) = parse_responses_reasoning(dto.reasoning)?;

    let mut translated_body = Map::from_iter([("messages".into(), Value::Array(openai_messages))]);
    if let Some(model) = dto.model {
        translated_body.insert("model".into(), json!(model));
    }
    if !openai_tools.is_empty() {
        translated_body.insert("tools".into(), Value::Array(openai_tools));
    }
    let common_dto = CommonGenParamsDto {
        max_tokens: dto.max_output_tokens,
        temperature: dto.temperature,
        top_p: dto.top_p,
        top_k: dto.top_k,
        min_p: dto.min_p,
        stop: dto.stop,
        stream: dto.stream,
        seed: dto.seed,
        prompt_cache_key: dto.prompt_cache_key,
        prompt_cache_retention: dto.prompt_cache_retention,
        ignore_eos: dto.ignore_eos,
        ..CommonGenParamsDto::default()
    };
    let common = ValidatedCommonParams::parse(
        Value::Object(translated_body),
        common_dto,
        None,
        None,
        response_format,
    )?;

    let meta = ResponsesMeta {
        created_at: unix_epoch_sec(),
        instructions: dto.instructions,
        max_output_tokens: common.requested_max_tokens,
        parallel_tool_calls: dto.parallel_tool_calls.unwrap_or(true),
        top_p: common.sampling.top_p,
        metadata,
    };
    let validated = ValidatedChatRequest {
        common,
        has_tools: tool_count > 0 && tool_choice != ToolChoice::None,
        tool_count,
        tool_defs,
        tool_choice,
        enable_thinking,
        thinking_budget,
    };
    Ok((validated, meta))
}

fn responses_status_and_finish(
    has_tool_calls: bool,
    hit_stop: bool,
    base_finish: &'static str,
) -> (&'static str, Value, &'static str) {
    if has_tool_calls {
        ("completed", Value::Null, "tool_calls")
    } else if hit_stop {
        ("completed", Value::Null, "stop")
    } else if base_finish == "length" {
        (
            "incomplete",
            json!({ "reason": "max_output_tokens" }),
            "length",
        )
    } else {
        ("completed", Value::Null, base_finish)
    }
}

fn build_responses_usage(input_tokens: usize, output_tokens: usize, cached_tokens: i32) -> Value {
    json!({
        "input_tokens": input_tokens,
        "input_tokens_details": { "cached_tokens": cached_tokens.max(0) },
        "output_tokens": output_tokens,
        "output_tokens_details": { "reasoning_tokens": 0 },
        "total_tokens": input_tokens.saturating_add(output_tokens),
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "assembles the standard OpenAI Responses object envelope from typed parts"
)]
fn build_response_envelope(
    req: &PreparedRequest,
    meta: &ResponsesMeta,
    status: &str,
    output: &[Value],
    output_text: &str,
    usage: &Value,
    error: &Value,
    incomplete_details: &Value,
) -> Value {
    json!({
        "id": req.cmpl_id,
        "object": "response",
        "created_at": meta.created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": meta.instructions,
        "max_output_tokens": meta.max_output_tokens,
        "model": req.model_name,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": meta.parallel_tool_calls,
        "temperature": req.temperature,
        "top_p": meta.top_p,
        "metadata": meta.metadata,
        "usage": usage,
    })
}

enum ActiveResponseItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        text: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        text: String,
    },
}

struct ResponsesSseEmitter {
    resp_id: String,
    meta: ResponsesMeta,
    seq: u64,
    next_output_index: usize,
    active: Option<ActiveResponseItem>,
    completed_items: Vec<Value>,
    emitted_tool_calls: bool,
    output_text: String,
}

impl ResponsesSseEmitter {
    fn new(req: &PreparedRequest, meta: ResponsesMeta) -> Self {
        Self {
            resp_id: req.cmpl_id.clone(),
            meta,
            seq: 0,
            next_output_index: 0,
            active: None,
            completed_items: Vec::new(),
            emitted_tool_calls: false,
            output_text: String::new(),
        }
    }

    fn push_event(
        &mut self,
        event_type: &str,
        mut fields: Map<String, Value>,
        out: &mut Vec<Event>,
    ) {
        let seq = self.seq;
        self.seq += 1;
        fields.insert("type".into(), json!(event_type));
        fields.insert("sequence_number".into(), json!(seq));
        out.push(sse_named_event(event_type, &Value::Object(fields)));
    }

    fn close_active(&mut self, status: &str, out: &mut Vec<Event>) {
        let Some(item) = self.active.take() else {
            return;
        };
        match item {
            ActiveResponseItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                let part = json!({ "type": "summary_text", "text": text });
                self.push_event(
                    "response.reasoning_summary_text.done",
                    Map::from_iter([
                        ("item_id".into(), json!(item_id)),
                        ("output_index".into(), json!(output_index)),
                        ("summary_index".into(), json!(0)),
                        ("text".into(), json!(text)),
                    ]),
                    out,
                );
                self.push_event(
                    "response.reasoning_summary_part.done",
                    Map::from_iter([
                        ("item_id".into(), json!(item_id)),
                        ("output_index".into(), json!(output_index)),
                        ("summary_index".into(), json!(0)),
                        ("part".into(), part.clone()),
                    ]),
                    out,
                );
                let done_item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": status,
                    "summary": [part],
                });
                self.completed_items.push(done_item.clone());
                self.push_event(
                    "response.output_item.done",
                    Map::from_iter([
                        ("output_index".into(), json!(output_index)),
                        ("item".into(), done_item),
                    ]),
                    out,
                );
            }
            ActiveResponseItem::Message {
                output_index,
                item_id,
                text,
            } => {
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                });
                self.push_event(
                    "response.output_text.done",
                    Map::from_iter([
                        ("item_id".into(), json!(item_id)),
                        ("output_index".into(), json!(output_index)),
                        ("content_index".into(), json!(0)),
                        ("text".into(), json!(text)),
                    ]),
                    out,
                );
                self.push_event(
                    "response.content_part.done",
                    Map::from_iter([
                        ("item_id".into(), json!(item_id)),
                        ("output_index".into(), json!(output_index)),
                        ("content_index".into(), json!(0)),
                        ("part".into(), part.clone()),
                    ]),
                    out,
                );
                let done_item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [part],
                });
                self.completed_items.push(done_item.clone());
                self.push_event(
                    "response.output_item.done",
                    Map::from_iter([
                        ("output_index".into(), json!(output_index)),
                        ("item".into(), done_item),
                    ]),
                    out,
                );
            }
        }
    }

    fn ensure_reasoning(&mut self, out: &mut Vec<Event>) -> (usize, String) {
        if let Some(ActiveResponseItem::Reasoning {
            output_index,
            item_id,
            ..
        }) = &self.active
        {
            return (*output_index, item_id.clone());
        }
        self.close_active("completed", out);
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let item_id = format!("rs_{}_{}", self.resp_id, output_index);
        self.push_event(
            "response.output_item.added",
            Map::from_iter([
                ("output_index".into(), json!(output_index)),
                (
                    "item".into(),
                    json!({
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                    }),
                ),
            ]),
            out,
        );
        self.push_event(
            "response.reasoning_summary_part.added",
            Map::from_iter([
                ("item_id".into(), json!(item_id)),
                ("output_index".into(), json!(output_index)),
                ("summary_index".into(), json!(0)),
                ("part".into(), json!({ "type": "summary_text", "text": "" })),
            ]),
            out,
        );
        self.active = Some(ActiveResponseItem::Reasoning {
            output_index,
            item_id: item_id.clone(),
            text: String::new(),
        });
        (output_index, item_id)
    }

    fn ensure_message(&mut self, out: &mut Vec<Event>) -> (usize, String) {
        if let Some(ActiveResponseItem::Message {
            output_index,
            item_id,
            ..
        }) = &self.active
        {
            return (*output_index, item_id.clone());
        }
        self.close_active("completed", out);
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let item_id = format!("msg_{}_{}", self.resp_id, output_index);
        self.push_event(
            "response.output_item.added",
            Map::from_iter([
                ("output_index".into(), json!(output_index)),
                (
                    "item".into(),
                    json!({
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }),
                ),
            ]),
            out,
        );
        self.push_event(
            "response.content_part.added",
            Map::from_iter([
                ("item_id".into(), json!(item_id)),
                ("output_index".into(), json!(output_index)),
                ("content_index".into(), json!(0)),
                (
                    "part".into(),
                    json!({ "type": "output_text", "text": "", "annotations": [] }),
                ),
            ]),
            out,
        );
        self.active = Some(ActiveResponseItem::Message {
            output_index,
            item_id: item_id.clone(),
            text: String::new(),
        });
        (output_index, item_id)
    }

    fn emit_parsed_output(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>) {
        if !parsed.reasoning.is_empty() {
            let (output_index, item_id) = self.ensure_reasoning(out);
            if let Some(ActiveResponseItem::Reasoning { text, .. }) = &mut self.active {
                text.push_str(&parsed.reasoning);
            }
            self.push_event(
                "response.reasoning_summary_text.delta",
                Map::from_iter([
                    ("item_id".into(), json!(item_id)),
                    ("output_index".into(), json!(output_index)),
                    ("summary_index".into(), json!(0)),
                    ("delta".into(), json!(parsed.reasoning)),
                ]),
                out,
            );
        }
        if !parsed.content.is_empty() {
            self.output_text.push_str(&parsed.content);
            let (output_index, item_id) = self.ensure_message(out);
            if let Some(ActiveResponseItem::Message { text, .. }) = &mut self.active {
                text.push_str(&parsed.content);
            }
            self.push_event(
                "response.output_text.delta",
                Map::from_iter([
                    ("item_id".into(), json!(item_id)),
                    ("output_index".into(), json!(output_index)),
                    ("content_index".into(), json!(0)),
                    ("delta".into(), json!(parsed.content)),
                ]),
                out,
            );
        }
        for tc in &parsed.tool_calls {
            self.close_active("completed", out);
            self.emitted_tool_calls = true;
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("fc_{}_{}", self.resp_id, output_index);
            self.push_event(
                "response.output_item.added",
                Map::from_iter([
                    ("output_index".into(), json!(output_index)),
                    (
                        "item".into(),
                        json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": "",
                        }),
                    ),
                ]),
                out,
            );
            if !tc.arguments.is_empty() {
                self.push_event(
                    "response.function_call_arguments.delta",
                    Map::from_iter([
                        ("item_id".into(), json!(item_id)),
                        ("output_index".into(), json!(output_index)),
                        ("delta".into(), json!(tc.arguments)),
                    ]),
                    out,
                );
            }
            self.push_event(
                "response.function_call_arguments.done",
                Map::from_iter([
                    ("item_id".into(), json!(item_id)),
                    ("output_index".into(), json!(output_index)),
                    ("name".into(), json!(tc.name)),
                    ("arguments".into(), json!(tc.arguments)),
                ]),
                out,
            );
            let done_item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
            });
            self.completed_items.push(done_item.clone());
            self.push_event(
                "response.output_item.done",
                Map::from_iter([
                    ("output_index".into(), json!(output_index)),
                    ("item".into(), done_item),
                ]),
                out,
            );
        }
    }
}

impl SseProtocolEmitter for ResponsesSseEmitter {
    fn initial_events(&mut self, req: &PreparedRequest) -> Vec<Event> {
        let in_progress = build_response_envelope(
            req,
            &self.meta,
            "in_progress",
            &[],
            "",
            &Value::Null,
            &Value::Null,
            &Value::Null,
        );
        let mut events = Vec::with_capacity(2);
        self.push_event(
            "response.created",
            Map::from_iter([("response".into(), in_progress.clone())]),
            &mut events,
        );
        self.push_event(
            "response.in_progress",
            Map::from_iter([("response".into(), in_progress)]),
            &mut events,
        );
        events
    }

    fn emit_parsed(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>) {
        self.emit_parsed_output(parsed, out);
    }

    fn finish_ok(
        &mut self,
        req: &PreparedRequest,
        hit_stop: bool,
        base_finish: &'static str,
        metrics: &GenMetrics,
        out: &mut Vec<Event>,
    ) -> &'static str {
        let (status, incomplete_details, telemetry_finish) =
            responses_status_and_finish(self.emitted_tool_calls, hit_stop, base_finish);
        self.close_active(status, out);
        let usage = build_responses_usage(
            req.prompt_len,
            metrics.generated.len(),
            metrics.cached_tokens,
        );
        let final_response = build_response_envelope(
            req,
            &self.meta,
            status,
            &self.completed_items,
            &self.output_text,
            &usage,
            &Value::Null,
            &incomplete_details,
        );
        let terminal_event = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.push_event(
            terminal_event,
            Map::from_iter([("response".into(), final_response)]),
            out,
        );
        telemetry_finish
    }

    fn emit_error(
        &mut self,
        req: &PreparedRequest,
        err: SseProtocolError<'_>,
        out: &mut Vec<Event>,
    ) {
        let (code, message) = match err {
            SseProtocolError::Overflow => (
                "stream_capacity_exceeded",
                "Client did not consume the event stream fast enough",
            ),
            SseProtocolError::Shutdown => (
                "server_shutting_down",
                "Server shutting down or model unloading",
            ),
            SseProtocolError::Engine(InferenceError::InvalidRequest(m)) => {
                ("invalid_request", m.as_str())
            }
            SseProtocolError::Engine(
                InferenceError::Execution(_) | InferenceError::MultimodalPrefixEvicted { .. },
            ) => ("server_error", "Internal inference error"),
        };
        let error_obj = json!({ "code": code, "message": message });
        let failed = build_response_envelope(
            req,
            &self.meta,
            "failed",
            &self.completed_items,
            &self.output_text,
            &Value::Null,
            &error_obj,
            &Value::Null,
        );
        self.push_event(
            "response.failed",
            Map::from_iter([("response".into(), failed)]),
            out,
        );
        self.push_event(
            "error",
            Map::from_iter([
                ("code".into(), json!(code)),
                ("message".into(), json!(message)),
            ]),
            out,
        );
    }
}

pub(crate) fn spawn_responses_sse_response(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    meta: ResponsesMeta,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let emitter = ResponsesSseEmitter::new(&req, meta);
    spawn_protocol_sse_response(
        services,
        session,
        req,
        token_rx,
        engine_task,
        cancel,
        emitter,
    )
}

struct ResponsesNonStreaming {
    meta: ResponsesMeta,
}

impl NonStreamingChatProtocol for ResponsesNonStreaming {
    fn map_engine_error(&self, err: InferenceError) -> Response {
        match err {
            InferenceError::InvalidRequest(msg) => openai_error_response(
                StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
                Some("invalid_request"),
            ),
            InferenceError::Execution(_) | InferenceError::MultimodalPrefixEvicted { .. } => {
                openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal inference error",
                    "server_error",
                    None,
                )
            }
        }
    }

    fn map_shutdown_error(&self) -> Response {
        openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Server shutting down or model unloading",
            "server_error",
            Some("server_shutting_down"),
        )
    }

    fn build_payload(
        self,
        req: &PreparedRequest,
        metrics: &GenMetrics,
        decoded: &DecodedChatCompletion,
    ) -> (Value, &'static str) {
        let (status, incomplete_details, telemetry_finish) = responses_status_and_finish(
            !decoded.tool_calls.is_empty(),
            decoded.hit_stop,
            decoded.base_finish,
        );
        let mut output = Vec::new();
        let mut idx = 0usize;
        if !decoded.reasoning.is_empty() {
            output.push(json!({
                "id": format!("rs_{}_{}", req.cmpl_id, idx),
                "type": "reasoning",
                "status": status,
                "summary": [{ "type": "summary_text", "text": decoded.reasoning }],
            }));
            idx += 1;
        }
        if !decoded.text.is_empty()
            || (decoded.reasoning.is_empty() && decoded.tool_calls.is_empty())
        {
            output.push(json!({
                "id": format!("msg_{}_{}", req.cmpl_id, idx),
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": decoded.text,
                    "annotations": [],
                }],
            }));
            idx += 1;
        }
        for tc in &decoded.tool_calls {
            output.push(json!({
                "id": format!("fc_{}_{}", req.cmpl_id, idx),
                "type": "function_call",
                "status": "completed",
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
            }));
            idx += 1;
        }
        let usage = build_responses_usage(
            req.prompt_len,
            metrics.generated.len(),
            metrics.cached_tokens,
        );
        let payload = build_response_envelope(
            req,
            &self.meta,
            status,
            &output,
            &decoded.text,
            &usage,
            &Value::Null,
            &incomplete_details,
        );
        (payload, telemetry_finish)
    }
}

pub(crate) async fn finish_responses_non_streaming(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    meta: ResponsesMeta,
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
        ResponsesNonStreaming { meta },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_err_code(raw: &str) -> &'static str {
        parse_responses_request(raw.as_bytes()).unwrap_err().code
    }

    #[test]
    fn parses_string_and_structured_inputs_tools_reasoning_and_json_schema() {
        let req = json!({
            "model": "qwen4-35b",
            "instructions": "Be brief.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "18C cloudy"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "prior"}]}
            ],
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": {"type": "function", "name": "get_weather"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "weather_reply",
                    "schema": {"type": "object", "properties": {"summary": {"type": "string"}}}
                }
            },
            "reasoning": {"effort": "medium", "summary": "concise"},
            "max_output_tokens": 128,
            "temperature": 0.3,
            "top_p": 0.9,
            "parallel_tool_calls": false,
            "metadata": {"trace": "abc"}
        })
        .to_string();

        let (chat, meta) = parse_responses_request(req.as_bytes()).expect("valid responses req");
        assert_eq!(chat.common.requested_max_tokens, Some(128));
        assert!(chat.has_tools && chat.tool_count == 1);
        assert_eq!(chat.tool_choice, ToolChoice::Function("get_weather".into()));
        assert!(chat.enable_thinking && chat.thinking_budget == Some(1024));
        assert!(matches!(
            chat.common.sampling.response_format,
            ResponseFormatMode::JsonSchema(_)
        ));
        assert!(!meta.parallel_tool_calls);
        assert_eq!(meta.instructions.as_deref(), Some("Be brief."));
        assert_eq!(meta.metadata["trace"], "abc");

        let msgs = chat.common.body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_1");
    }

    #[test]
    fn rejects_invalid_responses_parameters_with_expected_error_codes() {
        assert_eq!(parse_err_code(r#"{"input":""}"#), "empty_input");
        assert_eq!(parse_err_code(r#"{"input":[]}"#), "empty_input");
        assert_eq!(
            parse_err_code(r#"{"input":"hi","previous_response_id":"resp_1"}"#),
            "unsupported_parameter"
        );
        assert_eq!(
            parse_err_code(r#"{"input":"hi","max_output_tokens":0}"#),
            "invalid_max_tokens"
        );
        assert_eq!(
            parse_err_code(r#"{"input":"hi","reasoning":{"effort":"turbo"}}"#),
            "invalid_reasoning_effort"
        );
        assert_eq!(
            parse_err_code(r#"{"input":"hi","text":{"format":{"type":"json_schema","name":""}}}"#),
            "invalid_response_format"
        );
        assert_eq!(
            parse_err_code(r#"{"input":"hi","tool_choice":{"type":"function","name":"missing"}}"#),
            "invalid_tool_choice"
        );
        assert_eq!(
            parse_err_code(r#"{"input":"hi","metadata":"not-an-object"}"#),
            "invalid_request"
        );
    }
}
