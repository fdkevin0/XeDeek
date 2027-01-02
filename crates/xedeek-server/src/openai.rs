//! OpenAI `/v1/chat/completions` and `/v1/completions` typed request DTOs, strict validation,
//! multimodal image extraction, and request cache-forensics helpers.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use xedeek_frontend::tokenizer::{trim_ws, ChatMessage, ModelTokenizer, ParsedToolCall};
use xedeek_frontend::vision::ImageHeaderMeta;
use xedeek_runtime::sampler::{
    validate_json_schema, ResponseFormatMode, SamplingParams, TokenLogprob, MAX_TOP_LOGPROBS,
};
use xedeek_runtime::telemetry::LcpResult;

use crate::engine_trait::{MultimodalSpanKey, PromptCachePlan, MIN_PREFIX_CHECKPOINT_TOKENS};

/// Maximum number of `image_url` parts accepted per chat completion request.
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Maximum decoded byte size per `image_url` payload (`16 MiB`).
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of stop sequences accepted per OpenAI request.
pub const MAX_STOP_SEQUENCES: usize = 4;
/// Maximum UTF-8 byte length of a single stop sequence.
pub const MAX_STOP_SEQUENCE_BYTES: usize = 256;
/// Maximum non-whitespace base64 characters that can represent [`MAX_IMAGE_BYTES`].
const MAX_BASE64_CHARS: usize = MAX_IMAGE_BYTES.div_ceil(3) * 4;

const VISION_START_TOKEN: &str = "<|vision_start|>";
const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
const VISION_END_TOKEN: &str = "<|vision_end|>";
const IMAGE_PLACEHOLDER_TEXT: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Resolved special token IDs delimiting vision placeholder spans in the active tokenizer.
///
/// Always obtained dynamically via [`resolve_vision_token_ids`] rather than hardcoded model-specific
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTokenIds {
    /// `<|vision_start|>` token ID.
    pub start: i32,
    /// `<|image_pad|>` token ID.
    pub image_pad: i32,
    /// `<|vision_end|>` token ID.
    pub end: i32,
}

/// Resolves `<|vision_start|>`, `<|image_pad|>`, and `<|vision_end|>` token IDs from `tokenizer`.
///
/// Returns an error if the active tokenizer does not define all three special tokens as distinct
/// single-token entries.
pub fn resolve_vision_token_ids(tokenizer: &ModelTokenizer) -> Result<VisionTokenIds, String> {
    let single_id = |literal: &str| -> Result<i32, String> {
        let Some(declared_id) = tokenizer.token_to_id(literal) else {
            return Err(format!(
                "Active tokenizer does not define single special token `{literal}`"
            ));
        };
        let ids = tokenizer
            .encode_text(literal)
            .map_err(|e| format!("Failed to resolve vision token `{literal}`: {e}"))?;
        if ids.as_slice() == [declared_id] {
            Ok(declared_id)
        } else {
            Err(format!(
                "Active tokenizer does not define single special token `{literal}`"
            ))
        }
    };
    let start = single_id(VISION_START_TOKEN)?;
    let image_pad = single_id(IMAGE_PAD_TOKEN)?;
    let end = single_id(VISION_END_TOKEN)?;
    if start == image_pad || start == end || image_pad == end {
        return Err(
            "Active tokenizer must define distinct vision start, image pad, and vision end tokens"
                .to_owned(),
        );
    }
    Ok(VisionTokenIds {
        start,
        image_pad,
        end,
    })
}

/// Typed `stream_options` object for `/v1/chat/completions`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptionsDto {
    /// Whether to emit a final usage chunk before `[DONE]`.
    #[serde(default)]
    pub include_usage: bool,
}

/// Typed `chat_template_kwargs` object for `/v1/chat/completions`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatTemplateKwargsDto {
    /// Whether to enable model thinking/reasoning mode (`None` lets `thinking_budget`/`reasoning_effort` decide).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

/// Reasoning effort tier mapping to a default thinking token budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// Short reasoning budget (`256` tokens).
    Low,
    /// Moderate reasoning budget (`1024` tokens).
    Medium,
    /// Deep reasoning budget (`4096` tokens).
    High,
}

impl ReasoningEffort {
    /// Parses `"low"`, `"medium"`, or `"high"` (case-insensitive, trimmed).
    pub fn parse(raw: &str) -> Result<Self, RequestValidationError> {
        match trim_ws(raw).to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(RequestValidationError::new(
                "invalid_reasoning_effort",
                format!("Invalid `reasoning_effort` `{other}`: expected \"low\", \"medium\", or \"high\""),
            )),
        }
    }

    /// Default thinking token budget for this effort tier.
    #[must_use]
    pub const fn default_thinking_budget(self) -> usize {
        match self {
            Self::Low => 256,
            Self::Medium => 1024,
            Self::High => 4096,
        }
    }
}

/// Parsed function tool declaration extracted from request `tools`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDef {
    /// Function tool name.
    pub name: String,
    /// Optional JSON Schema object describing function arguments.
    pub parameters: Option<Value>,
}

/// Validated `tool_choice` policy controlling tool-call generation constraints.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// Model decides freely whether to call a tool or reply with text (default).
    #[default]
    Auto,
    /// Suppress tool calling.
    None,
    /// Require the model to invoke at least one declared tool (grammar-constrained).
    Required,
    /// Require the model to invoke the named tool (grammar-constrained).
    Function(String),
}

/// Typed OpenAI `stop` field (either a single string or an array of strings).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequencesDto {
    /// Single stop sequence.
    Single(String),
    /// Up to 4 stop sequences.
    Many(Vec<String>),
}

/// Typed OpenAI `/v1/completions` `prompt` field (string or single-element string array).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PromptInputDto {
    /// Single raw text prompt.
    Single(String),
    /// Prompt array (only single-element batches are supported).
    Many(Vec<String>),
}

/// Typed OpenAI `response_format.json_schema` payload for `/v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaFormatDto {
    /// Non-empty schema identifier required by OpenAI Structured Outputs.
    #[serde(default)]
    pub name: String,
    /// Optional human-readable description of the expected output format.
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema Draft 2020-12 object constraining the generated output.
    #[serde(default)]
    pub schema: Option<Value>,
    /// Optional OpenAI strict-mode flag (`true` | `false`).
    #[serde(default)]
    pub strict: Option<bool>,
}

/// Typed OpenAI `response_format` field for `/v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormatDto {
    /// Requested format type (`"text"`, `"json_object"`, or `"json_schema"`).
    #[serde(rename = "type")]
    pub format_type: String,
    /// Structured-output JSON Schema definition (required when `type == "json_schema"`).
    #[serde(default)]
    pub json_schema: Option<JsonSchemaFormatDto>,
}

/// Generation, sampling, streaming, and prefix-cache parameters shared by
/// [`CompletionRequest`] and [`ChatCompletionRequest`].
#[derive(Debug, Clone, Default, Deserialize)]
pub struct CommonGenParamsDto {
    /// Optional maximum generated tokens.
    #[serde(default)]
    pub max_tokens: Option<i64>,
    /// Sampling temperature (`>= 0.0`; `<= 1e-6` selects greedy decoding).
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Nucleus sampling threshold in `(0.0, 1.0]`.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Top-K candidate truncation (`>= 0`; `0` disables).
    #[serde(default)]
    pub top_k: Option<i64>,
    /// Minimum probability threshold in `[0.0, 1.0]` (`0.0` disables).
    #[serde(default)]
    pub min_p: Option<f64>,
    /// HuggingFace repetition penalty (`> 0.0`).
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    /// OpenAI presence penalty.
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    /// OpenAI frequency penalty.
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    /// Per-token-ID finite additive logit biases (`{"<token_id>": <bias>}`).
    #[serde(default)]
    pub logit_bias: Option<BTreeMap<String, f64>>,
    /// Stop sequences (`string` or `string[]`).
    #[serde(default)]
    pub stop: Option<StopSequencesDto>,
    /// Whether to stream Server-Sent Events.
    #[serde(default)]
    pub stream: bool,
    /// Optional streaming configuration.
    #[serde(default)]
    pub stream_options: Option<StreamOptionsDto>,
    /// Deterministic PRNG seed (`u64` or signed `i64` bit-preserved for OpenAI client parity).
    #[serde(default)]
    pub seed: Option<Value>,
    /// Optional client prefix-cache affinity key.
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    /// Optional retention hint (`"in_memory"` disables L2 NVMe spill).
    #[serde(default)]
    pub prompt_cache_retention: Option<String>,
    /// When `true`, suppresses EOS stopping so generation runs to `max_tokens` (benchmark parity).
    #[serde(default)]
    pub ignore_eos: bool,
}

/// Typed, boundary-validated `/v1/completions` JSON request.
///
/// Unknown OpenAI extension fields (e.g. `user`, `n`, `suffix`, `best_of`) are
/// accepted gracefully while every parameter consumed by XeDeek is strictly type- and range-checked.
#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    /// Optional requested model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Raw text prompt (required; string or single-element string array).
    pub prompt: PromptInputDto,
    /// Shared generation, sampling, streaming, and cache parameters.
    #[serde(flatten)]
    pub common: CommonGenParamsDto,
    /// When `true`, requests echoing the prompt back (rejected with HTTP 400).
    #[serde(default)]
    pub echo: bool,
    /// Include log probabilities on the `logprobs` most likely output tokens (`0..=20`),
    /// as well as the chosen token.
    #[serde(default)]
    pub logprobs: Option<i64>,
}

/// Typed, boundary-validated `/v1/chat/completions` JSON request.
///
/// Unknown OpenAI extension fields (e.g. `model`, `user`, `n`) are accepted
/// gracefully while every parameter consumed by XeDeek is strictly type- and range-checked.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    /// Conversation messages array (required).
    pub messages: Vec<Value>,
    /// Optional OpenAI function tool definitions.
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// Optional OpenAI `tool_choice` (`"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Shared generation, sampling, streaming, and cache parameters.
    #[serde(flatten)]
    pub common: CommonGenParamsDto,
    /// Optional chat template flags.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargsDto>,
    /// Optional explicit maximum thinking tokens before forcing the closing think tag.
    #[serde(default)]
    pub thinking_budget: Option<i64>,
    /// Optional reasoning effort (`"low"`, `"medium"`, `"high"`) mapped to a default thinking budget.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional OpenAI v2 alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    /// Whether to return log probabilities of the output tokens.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// Number of most likely tokens to return at each token position (`0..=20`);
    /// requires `logprobs: true`.
    #[serde(default)]
    pub top_logprobs: Option<i64>,
    /// Optional output format constraint (`"text"`, `"json_object"`, or `"json_schema"`).
    #[serde(default)]
    pub response_format: Option<ResponseFormatDto>,
}

/// Validation failure returned by [`ValidatedChatRequest::parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestValidationError {
    /// Human-readable message suitable for HTTP 400 responses.
    pub message: String,
    /// OpenAI-style machine-readable error code.
    pub code: &'static str,
}

/// Validated generation, sampling, streaming, and cache parameters shared by
/// [`ValidatedChatRequest`] and [`ValidatedCompletionRequest`].
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public OpenAI request parameters mirroring independent JSON boolean options"
)]
pub struct ValidatedCommonParams {
    /// Raw JSON body retained for tokenizer normalization and optional session logging.
    pub body: Value,
    /// Validated sampling hyperparameters.
    pub sampling: SamplingParams,
    /// Validated non-empty stop sequences (at most 4).
    pub stop_sequences: Vec<String>,
    /// Whether SSE streaming was requested.
    pub stream: bool,
    /// Whether `stream_options.include_usage` is enabled.
    pub include_usage: bool,
    /// Optional validated positive `max_tokens` / `max_completion_tokens`.
    pub requested_max_tokens: Option<usize>,
    /// Optional trimmed `prompt_cache_key`.
    pub prompt_cache_key: Option<String>,
    /// Whether L2 NVMe spill is allowed.
    pub allow_nvme_spill: bool,
    /// Whether EOS stopping is disabled (`ignore_eos: true`).
    pub ignore_eos: bool,
}

/// Validated `/v1/chat/completions` (or translated `/v1/messages`) payload produced once at the HTTP boundary.
#[derive(Debug, Clone)]
pub struct ValidatedChatRequest {
    /// Validated shared generation, sampling, streaming, and cache parameters.
    pub common: ValidatedCommonParams,
    /// Whether `tools` is present and non-empty (and `tool_choice != ToolChoice::None`).
    pub has_tools: bool,
    /// Number of tool definitions attached.
    pub tool_count: usize,
    /// Extracted tool declarations for grammar-constrained `tool_choice`.
    pub tool_defs: Vec<ToolDef>,
    /// Validated `tool_choice` policy.
    pub tool_choice: ToolChoice,
    /// Whether thinking/reasoning mode is enabled.
    pub enable_thinking: bool,
    /// Optional effective thinking token budget (`thinking_budget` or mapped `reasoning_effort`).
    pub thinking_budget: Option<usize>,
}

/// Validated `/v1/completions` payload produced once at the HTTP boundary.
#[derive(Debug, Clone)]
pub struct ValidatedCompletionRequest {
    /// Validated shared generation, sampling, streaming, and cache parameters.
    pub common: ValidatedCommonParams,
    /// Validated non-empty raw prompt text (encoded directly without chat templates).
    pub prompt: String,
}

impl RequestValidationError {
    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code,
        }
    }
}

impl ValidatedCommonParams {
    pub(crate) fn parse(
        body: Value,
        dto: CommonGenParamsDto,
        max_completion_tokens: Option<i64>,
        logprobs: Option<u8>,
        response_format: ResponseFormatMode,
    ) -> Result<Self, RequestValidationError> {
        let err = |msg: &str| RequestValidationError::new("invalid_sampling_params", msg);
        let mut sampling = match dto.temperature {
            Some(t) if (0.0..=1e-6).contains(&t) => SamplingParams::greedy(),
            Some(t) => SamplingParams {
                temperature: t as f32,
                ..SamplingParams::default()
            },
            None => SamplingParams::default(),
        };
        if let Some(v) = dto.top_p {
            sampling.top_p = v as f32;
        }
        if let Some(top_k) = dto.top_k {
            sampling.top_k = usize::try_from(top_k)
                .map_err(|_| err("`top_k` must be a non-negative integer"))?;
        }
        if let Some(min_p) = dto.min_p {
            if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
                return Err(err("`min_p` must be finite and in [0.0, 1.0]"));
            }
            sampling.min_p = min_p as f32;
        }
        if let Some(rp) = dto.repetition_penalty {
            sampling.repetition_penalty = rp as f32;
        }
        if let Some(pp) = dto.presence_penalty {
            sampling.presence_penalty = pp as f32;
        }
        if let Some(fp) = dto.frequency_penalty {
            sampling.frequency_penalty = fp as f32;
        }
        if let Some(bias_map) = dto.logit_bias {
            for (raw_id, raw_bias) in bias_map {
                let token_id = raw_id.parse::<u32>().map_err(|_| {
                    RequestValidationError::new(
                        "invalid_sampling_params",
                        format!(
                            "`logit_bias` key `{raw_id}` must be a non-negative integer token ID"
                        ),
                    )
                })?;
                let bias_f32 = raw_bias as f32;
                if !raw_bias.is_finite() || !bias_f32.is_finite() {
                    return Err(RequestValidationError::new(
                        "invalid_sampling_params",
                        format!("`logit_bias` value for token `{token_id}` must be finite"),
                    ));
                }
                sampling.logit_bias.insert(token_id, bias_f32);
            }
        }
        if let Some(seed_val) = dto.seed.as_ref().filter(|v| !v.is_null()) {
            sampling.seed = seed_val
                .as_u64()
                .or_else(|| seed_val.as_i64().map(|i| i as u64))
                .ok_or_else(|| err("`seed` must be an integer"))?;
        }
        sampling.logprobs = logprobs;
        sampling.response_format = response_format;
        sampling
            .validate()
            .map_err(|e| RequestValidationError::new("invalid_sampling_params", e.to_string()))?;
        sampling.top_p = sampling.top_p.clamp(1e-6, 1.0);

        let requested_max_tokens = validate_max_tokens(dto.max_tokens, max_completion_tokens)?;
        let stop_sequences = validate_stop_sequences(dto.stop)?;
        let prompt_cache_key = dto
            .prompt_cache_key
            .as_deref()
            .map(trim_ws)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let allow_nvme_spill =
            dto.prompt_cache_retention.as_deref().map(trim_ws) != Some("in_memory");
        Ok(Self {
            body,
            sampling,
            stop_sequences,
            stream: dto.stream,
            include_usage: dto.stream_options.is_some_and(|o| o.include_usage),
            requested_max_tokens,
            prompt_cache_key,
            allow_nvme_spill,
            ignore_eos: dto.ignore_eos,
        })
    }
}

impl ValidatedCompletionRequest {
    /// Parses raw HTTP JSON bytes into a strictly validated [`ValidatedCompletionRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`RequestValidationError`] if JSON is malformed, `prompt` is empty or batched
    /// (`len > 1`), `echo: true` is requested, or any sampling/token limit parameter is invalid.
    pub fn parse(raw_body: &[u8]) -> Result<Self, RequestValidationError> {
        let (body, dto): (Value, CompletionRequest) =
            parse_request_dto(raw_body, "completion request")?;
        let prompt = match dto.prompt {
            PromptInputDto::Single(s) if !s.is_empty() => s,
            PromptInputDto::Single(_) => {
                return Err(RequestValidationError::new(
                    "empty_prompt",
                    "`prompt` must be a non-empty string",
                ));
            }
            PromptInputDto::Many(arr) if arr.is_empty() => {
                return Err(RequestValidationError::new(
                    "empty_prompt",
                    "`prompt` must be a non-empty string or single-element array",
                ));
            }
            PromptInputDto::Many(arr) if arr.len() > 1 => {
                return Err(RequestValidationError::new(
                    "unsupported_batch_prompt",
                    "Batched `prompt` arrays with more than 1 element are not supported",
                ));
            }
            PromptInputDto::Many(mut arr) => {
                let single = arr.remove(0);
                if single.is_empty() {
                    return Err(RequestValidationError::new(
                        "empty_prompt",
                        "`prompt` must be a non-empty string",
                    ));
                }
                single
            }
        };
        if dto.echo {
            return Err(RequestValidationError::new(
                "unsupported_parameter",
                "`echo: true` is not supported",
            ));
        }
        let logprobs = dto
            .logprobs
            .map(|n| validate_logprob_limit(n, "logprobs"))
            .transpose()?;
        let common = ValidatedCommonParams::parse(
            body,
            dto.common,
            None,
            logprobs,
            ResponseFormatMode::Text,
        )?;
        Ok(Self { common, prompt })
    }
}

impl ValidatedChatRequest {
    /// Parses raw HTTP JSON bytes into a strictly validated [`ValidatedChatRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`RequestValidationError`] if JSON is malformed, `messages` is empty,
    /// or any sampling/token limit parameter is invalid.
    pub fn parse(raw_body: &[u8]) -> Result<Self, RequestValidationError> {
        let (body, dto): (Value, ChatCompletionRequest) =
            parse_request_dto(raw_body, "chat completion request")?;
        if dto.messages.is_empty() {
            return Err(RequestValidationError::new(
                "empty_messages",
                "`messages` must be a non-empty array",
            ));
        }
        let logprobs = validate_chat_logprobs(dto.logprobs, dto.top_logprobs)?;
        let response_format = validate_response_format(dto.response_format)?;
        let tool_defs = extract_tool_defs(dto.tools.as_deref().unwrap_or(&[]));
        let tool_count = dto.tools.as_ref().map_or(0, Vec::len);
        let tool_choice = validate_openai_tool_choice(dto.tool_choice.as_ref(), &tool_defs, false)?;
        let thinking_budget =
            validate_thinking_budget(dto.thinking_budget, dto.reasoning_effort.as_deref())?;
        let enable_thinking = dto
            .chat_template_kwargs
            .and_then(|k| k.enable_thinking)
            .unwrap_or(thinking_budget.is_some());
        let common = ValidatedCommonParams::parse(
            body,
            dto.common,
            dto.max_completion_tokens,
            logprobs,
            response_format,
        )?;
        Ok(Self {
            common,
            has_tools: tool_count > 0 && tool_choice != ToolChoice::None,
            tool_count,
            tool_defs,
            tool_choice,
            enable_thinking,
            thinking_budget,
        })
    }
}

pub(crate) fn extract_tool_defs(tools: &[Value]) -> Vec<ToolDef> {
    tools
        .iter()
        .filter_map(|tool| {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let name = fn_obj.get("name")?.as_str()?.trim();
            if name.is_empty() {
                return None;
            }
            let parameters = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
                .filter(|v| v.is_object())
                .cloned();
            Some(ToolDef {
                name: name.to_owned(),
                parameters,
            })
        })
        .collect()
}

pub(crate) fn validate_tool_choice_against_defs(
    choice: ToolChoice,
    tool_defs: &[ToolDef],
) -> Result<ToolChoice, RequestValidationError> {
    match &choice {
        ToolChoice::Auto | ToolChoice::None => Ok(choice),
        ToolChoice::Required => {
            if tool_defs.is_empty() {
                return Err(RequestValidationError::new(
                    "invalid_tool_choice",
                    "`tool_choice: \"required\"` requires a non-empty `tools` array",
                ));
            }
            Ok(choice)
        }
        ToolChoice::Function(name) => {
            if !tool_defs.iter().any(|t| t.name == *name) {
                return Err(RequestValidationError::new(
                    "invalid_tool_choice",
                    format!("`tool_choice` function `{name}` is not declared in `tools`"),
                ));
            }
            Ok(choice)
        }
    }
}

pub(crate) fn validate_openai_tool_choice(
    raw: Option<&Value>,
    tool_defs: &[ToolDef],
    allow_flat_name: bool,
) -> Result<ToolChoice, RequestValidationError> {
    let err = |msg: String| RequestValidationError::new("invalid_tool_choice", msg);
    let Some(val) = raw.filter(|v| !v.is_null()) else {
        return Ok(ToolChoice::Auto);
    };
    let parsed = match val {
        Value::String(s) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            other => {
                return Err(err(format!(
                    "Invalid `tool_choice` `{other}`: expected \"auto\", \"none\", \"required\", or a function object"
                )));
            }
        },
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) != Some("function") {
                return Err(err(
                    "`tool_choice.type` must be \"function\" when an object is provided".into(),
                ));
            }
            let raw_name = if allow_flat_name {
                map.get("name")
                    .or_else(|| map.get("function").and_then(|f| f.get("name")))
            } else {
                map.get("function").and_then(|f| f.get("name"))
            };
            let name = raw_name
                .and_then(Value::as_str)
                .map(trim_ws)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    err(if allow_flat_name {
                        "`tool_choice.name` must be a non-empty string".into()
                    } else {
                        "`tool_choice.function.name` must be a non-empty string".into()
                    })
                })?;
            ToolChoice::Function(name.to_owned())
        }
        _ => {
            return Err(err(
                "`tool_choice` must be a string or {\"type\":\"function\",\"function\":{\"name\":...}}".into(),
            ));
        }
    };
    validate_tool_choice_against_defs(parsed, tool_defs)
}

fn validate_thinking_budget(
    thinking_budget: Option<i64>,
    reasoning_effort: Option<&str>,
) -> Result<Option<usize>, RequestValidationError> {
    let effort_budget = reasoning_effort
        .map(ReasoningEffort::parse)
        .transpose()?
        .map(ReasoningEffort::default_thinking_budget);
    let Some(raw) = thinking_budget else {
        return Ok(effort_budget);
    };
    if raw <= 0 {
        return Err(RequestValidationError::new(
            "invalid_thinking_budget",
            "`thinking_budget` must be a positive integer",
        ));
    }
    let budget = usize::try_from(raw).map_err(|_| {
        RequestValidationError::new(
            "invalid_thinking_budget",
            "`thinking_budget` is out of range",
        )
    })?;
    Ok(Some(budget))
}

pub(crate) fn parse_request_dto<T: serde::de::DeserializeOwned>(
    raw_body: &[u8],
    kind: &str,
) -> Result<(Value, T), RequestValidationError> {
    let body: Value = serde_json::from_slice(raw_body)
        .map_err(|e| RequestValidationError::new("invalid_json", format!("Invalid JSON: {e}")))?;
    if !body.is_object() {
        return Err(RequestValidationError::new(
            "invalid_request",
            "Request body must be a JSON object",
        ));
    }
    let dto = serde_json::from_value(body.clone()).map_err(|e| {
        RequestValidationError::new("invalid_request", format!("Invalid {kind}: {e}"))
    })?;
    Ok((body, dto))
}

fn validate_stop_sequences(
    stop: Option<StopSequencesDto>,
) -> Result<Vec<String>, RequestValidationError> {
    let raw = match stop {
        Some(StopSequencesDto::Single(s)) => vec![s],
        Some(StopSequencesDto::Many(arr)) if arr.len() > MAX_STOP_SEQUENCES => {
            return Err(RequestValidationError::new(
                "invalid_stop_sequences",
                format!("`stop` must contain at most {MAX_STOP_SEQUENCES} sequences"),
            ));
        }
        Some(StopSequencesDto::Many(arr)) => arr,
        None => return Ok(Vec::new()),
    };
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        if s.len() > MAX_STOP_SEQUENCE_BYTES {
            return Err(RequestValidationError::new(
                "invalid_stop_sequences",
                format!("Each `stop` sequence must be at most {MAX_STOP_SEQUENCE_BYTES} bytes"),
            ));
        }
        if !s.is_empty() {
            out.push(s);
        }
    }
    Ok(out)
}

fn validate_logprob_limit(n: i64, field: &str) -> Result<u8, RequestValidationError> {
    if !(0..=i64::from(MAX_TOP_LOGPROBS)).contains(&n) {
        return Err(RequestValidationError::new(
            "invalid_logprobs",
            format!("`{field}` must be an integer between 0 and {MAX_TOP_LOGPROBS}"),
        ));
    }
    Ok(n as u8)
}

fn validate_chat_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
) -> Result<Option<u8>, RequestValidationError> {
    if top_logprobs.is_some() && logprobs != Some(true) {
        return Err(RequestValidationError::new(
            "invalid_logprobs",
            "`top_logprobs` requires `logprobs: true`",
        ));
    }
    if logprobs != Some(true) {
        return Ok(None);
    }
    Ok(Some(match top_logprobs {
        Some(n) => validate_logprob_limit(n, "top_logprobs")?,
        None => 0,
    }))
}

pub(crate) fn validate_json_schema_spec(
    name: &str,
    schema: Option<Value>,
    field_prefix: &str,
) -> Result<ResponseFormatMode, RequestValidationError> {
    let err = |msg: String| RequestValidationError::new("invalid_response_format", msg);
    if name.trim().is_empty() {
        return Err(err(format!(
            "`{field_prefix}.name` must be a non-empty string"
        )));
    }
    let schema = schema
        .filter(Value::is_object)
        .ok_or_else(|| err(format!("`{field_prefix}.schema` must be a JSON object")))?;
    validate_json_schema(&schema)
        .map_err(|e| err(format!("Invalid `{field_prefix}.schema`: {e}")))?;
    Ok(ResponseFormatMode::JsonSchema(schema))
}

fn validate_response_format(
    dto: Option<ResponseFormatDto>,
) -> Result<ResponseFormatMode, RequestValidationError> {
    let err = |msg: String| RequestValidationError::new("invalid_response_format", msg);
    let Some(rf) = dto else {
        return Ok(ResponseFormatMode::Text);
    };
    match rf.format_type.as_str() {
        "text" => Ok(ResponseFormatMode::Text),
        "json_object" => Ok(ResponseFormatMode::JsonObject),
        "json_schema" => {
            let js = rf.json_schema.ok_or_else(|| {
                err("`response_format.json_schema` object is required when `type = \"json_schema\"`".into())
            })?;
            validate_json_schema_spec(&js.name, js.schema, "response_format.json_schema")
        }
        other => Err(err(format!(
            "Invalid `response_format.type` `{other}`: expected \"text\", \"json_object\", or \"json_schema\""
        ))),
    }
}

fn validate_max_tokens(
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
) -> Result<Option<usize>, RequestValidationError> {
    let Some((val, field)) = max_tokens
        .map(|v| (v, "max_tokens"))
        .or_else(|| max_completion_tokens.map(|v| (v, "max_completion_tokens")))
    else {
        return Ok(None);
    };
    if val <= 0 {
        return Err(RequestValidationError::new(
            "invalid_max_tokens",
            format!("`{field}` must be a positive integer"),
        ));
    }
    usize::try_from(val).map(Some).map_err(|_| {
        RequestValidationError::new("invalid_max_tokens", format!("`{field}` is out of range"))
    })
}

fn decode_data_image_url(url: &str) -> Result<Vec<u8>, String> {
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        "Only base64 `data:image/...;base64,...` URLs are supported for `image_url`".to_owned()
    })?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "Malformed data URL in `image_url`: missing `,` separator".to_owned())?;
    if !meta.starts_with("image/") || !meta.contains(";base64") {
        return Err(
            "Unsupported `image_url` data URI: expected `data:image/<fmt>;base64,<data>`"
                .to_owned(),
        );
    }
    let mut clean = Vec::with_capacity(payload.len().min(MAX_BASE64_CHARS));
    for b in payload.bytes().filter(|b| !b.is_ascii_whitespace()) {
        if clean.len() == MAX_BASE64_CHARS {
            return Err(format!(
                "Image payload exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes"
            ));
        }
        clean.push(b);
    }
    if clean.is_empty() {
        return Err("Image payload in `image_url` must not be empty".to_owned());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .map_err(|e| format!("Invalid base64 image payload: {e}"))?;
    if decoded.is_empty() {
        return Err("Image payload in `image_url` must not be empty".to_owned());
    }
    if decoded.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "Image payload ({} bytes) exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes",
            decoded.len()
        ));
    }
    Ok(decoded)
}

/// Extracts base64 `image_url` parts from `body["messages"]` **in place**, replacing each
/// image part with a typed vision placeholder without cloning the full request body.
pub fn extract_multimodal_images_in_place(body: &mut Value) -> Result<Vec<Vec<u8>>, String> {
    let mut images = Vec::new();
    let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(images);
    };
    for msg in msgs {
        let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            if images.len() >= MAX_IMAGES_PER_REQUEST {
                return Err(format!(
                    "Too many images in request: maximum is {MAX_IMAGES_PER_REQUEST}"
                ));
            }
            let url = part
                .get("image_url")
                .and_then(|v| v.get("url").and_then(Value::as_str).or_else(|| v.as_str()))
                .ok_or_else(|| {
                    "Missing `image_url.url` string in multimodal content part".to_owned()
                })?;
            let bytes = decode_data_image_url(url)?;
            images.push(bytes);
            *part = json!({
                "type": "image",
                "text": IMAGE_PLACEHOLDER_TEXT,
            });
        }
    }
    Ok(images)
}

/// Result of expanding `<|vision_start|><|image_pad|><|vision_end|>` placeholders from image headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedVisionPrompt {
    /// Prompt token IDs with each `<|image_pad|>` expanded to `meta.num_tokens` copies.
    pub prompt_ids: Vec<i32>,
    /// Content-addressed multimodal span keys for prefix-cache pre-query and matching.
    pub span_keys: Vec<MultimodalSpanKey>,
    /// Coordinate map `raw_to_expanded[raw_idx]` -> expanded offset for `0..=raw_ids.len()`.
    pub raw_to_expanded: Vec<usize>,
}

impl ExpandedVisionPrompt {
    /// Remaps a raw token boundary offset (`0..=raw_len`) into the expanded prompt coordinate space.
    #[must_use]
    pub fn remap_offset(&self, raw_offset: usize) -> usize {
        self.raw_to_expanded
            .get(raw_offset)
            .copied()
            .unwrap_or(self.prompt_ids.len())
    }
}

/// Expands each `[start, image_pad, end]` placeholder triplet in `prompt_ids` into `meta.num_tokens`
/// copies of `image_pad` using header-only [`ImageHeaderMeta`] and tokenizer-resolved [`VisionTokenIds`].
pub fn expand_vision_placeholders_from_headers(
    prompt_ids: &[i32],
    headers: &[ImageHeaderMeta],
    ids: VisionTokenIds,
) -> Result<ExpandedVisionPrompt, String> {
    let extra_tokens: usize = headers.iter().map(|h| h.num_tokens.saturating_sub(1)).sum();
    let mut expanded = Vec::with_capacity(prompt_ids.len() + extra_tokens);
    let mut span_keys = Vec::with_capacity(headers.len());
    let mut raw_to_expanded = vec![0usize; prompt_ids.len() + 1];
    let mut hdr_iter = headers.iter();
    let mut i = 0usize;
    while i < prompt_ids.len() {
        if i + 2 < prompt_ids.len()
            && prompt_ids[i] == ids.start
            && prompt_ids[i + 1] == ids.image_pad
            && prompt_ids[i + 2] == ids.end
        {
            let Some(hdr) = hdr_iter.next() else {
                return Err(
                    "Unexpected extra `<|vision_start|><|image_pad|><|vision_end|>` placeholder in prompt"
                        .to_owned(),
                );
            };
            raw_to_expanded[i] = expanded.len();
            expanded.push(ids.start);
            let token_offset = expanded.len();
            raw_to_expanded[i + 1] = token_offset;
            expanded.resize(token_offset + hdr.num_tokens, ids.image_pad);
            raw_to_expanded[i + 2] = expanded.len();
            expanded.push(ids.end);
            span_keys.push(MultimodalSpanKey {
                token_offset,
                num_tokens: hdr.num_tokens,
                grid_thw: hdr.grid_thw,
                content_hash: hdr.content_hash,
            });
            i += 3;
            continue;
        }
        raw_to_expanded[i] = expanded.len();
        expanded.push(prompt_ids[i]);
        i += 1;
    }
    raw_to_expanded[prompt_ids.len()] = expanded.len();
    if hdr_iter.next().is_some() {
        return Err(
            "Tokenizer did not preserve `<|vision_start|><|image_pad|><|vision_end|>` special tokens"
                .to_owned(),
        );
    }
    Ok(ExpandedVisionPrompt {
        prompt_ids: expanded,
        span_keys,
        raw_to_expanded,
    })
}

/// Request-scoped prefix-cache and tool forensics attached to logs and session records.
#[derive(Debug, Clone, Default)]
pub struct RequestForensics {
    /// Number of OpenAI tool definitions attached.
    pub tool_count: usize,
    /// FNV-1a 32-bit hash of the serialized `tools` array.
    pub tools_hash: u32,
    /// System prompt token length.
    pub sys_tokens: usize,
    /// FNV-1a 32-bit hash of the system prompt content.
    pub sys_hash: u32,
    /// Compact role summary (e.g., `"S+U+A+U"`).
    pub turns: String,
    /// Number of assistant turns spliced from [`crate::AssistantTokenCache`].
    pub splice_hits: usize,
    /// Total assistant turns in the conversation.
    pub assistant_turns: usize,
    /// Whether thinking mode was enabled.
    pub enable_thinking: bool,
    /// Planned prefill checkpoint token lengths.
    pub checkpoints: Vec<usize>,
    /// Optional 32-bit FNV-1a hash of `prompt_cache_key`.
    pub cache_key_hash: Option<u32>,
    /// Whether L2 NVMe spill is allowed.
    pub allow_nvme_spill: bool,
    /// Prompt LCP comparison result.
    pub lcp: LcpResult,
    /// Optional raw request JSON when session logging is active.
    pub raw_request: Value,
}

/// Returns current Unix epoch seconds.
#[must_use]
pub fn unix_epoch_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Returns current Unix epoch milliseconds.
#[must_use]
pub fn unix_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

/// Builds an OpenAI-formatted JSON error response.
pub fn openai_error_response(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

pub(crate) fn sanitize_logprob(lp: f32) -> f32 {
    if lp.is_finite() {
        lp
    } else {
        -9999.0
    }
}

/// Formats a slice of [`TokenLogprob`] into OpenAI `/v1/chat/completions`
/// `choices[0].logprobs.content` entries.
#[must_use]
pub fn format_chat_logprob_entries(
    logprobs: &[TokenLogprob],
    mut decode_token: impl FnMut(u32) -> String,
) -> Vec<Value> {
    logprobs
        .iter()
        .map(|entry| {
            let token = decode_token(entry.token_id);
            let bytes: Vec<u8> = token.as_bytes().to_vec();
            let top_logprobs: Vec<Value> = entry
                .top_logprobs
                .iter()
                .map(|&(alt_id, alt_lp)| {
                    let alt_tok = decode_token(alt_id);
                    let alt_bytes: Vec<u8> = alt_tok.as_bytes().to_vec();
                    json!({
                        "token": alt_tok,
                        "logprob": sanitize_logprob(alt_lp),
                        "bytes": alt_bytes,
                    })
                })
                .collect();
            json!({
                "token": token,
                "logprob": sanitize_logprob(entry.logprob),
                "bytes": bytes,
                "top_logprobs": top_logprobs,
            })
        })
        .collect()
}

/// Formats a slice of [`TokenLogprob`] into OpenAI `/v1/completions` `choices[0].logprobs`
/// (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`), advancing `*text_offset`.
#[must_use]
pub fn format_text_logprobs(
    logprobs: &[TokenLogprob],
    text_offset: &mut usize,
    mut decode_token: impl FnMut(u32) -> String,
) -> Value {
    let mut tokens = Vec::with_capacity(logprobs.len());
    let mut token_logprobs = Vec::with_capacity(logprobs.len());
    let mut top_logprobs = Vec::with_capacity(logprobs.len());
    let mut text_offsets = Vec::with_capacity(logprobs.len());

    for entry in logprobs {
        let token = decode_token(entry.token_id);
        let char_len = token.chars().count();
        text_offsets.push(*text_offset);
        *text_offset += char_len;

        let mut top_map = serde_json::Map::with_capacity(entry.top_logprobs.len());
        for &(alt_id, alt_lp) in &entry.top_logprobs {
            let alt_tok = decode_token(alt_id);
            top_map.insert(alt_tok, json!(sanitize_logprob(alt_lp)));
        }

        tokens.push(Value::String(token));
        token_logprobs.push(json!(sanitize_logprob(entry.logprob)));
        top_logprobs.push(Value::Object(top_map));
    }

    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offsets,
    })
}

/// Payload variant for [`make_sse_chunk`].
#[derive(Debug, Clone)]
pub enum SseChunkBody<'a> {
    /// `/v1/chat/completions` (`chat.completion.chunk`) delta object.
    ChatDelta(Value),
    /// `/v1/completions` (`text_completion`) text fragment.
    Text(&'a str),
}

/// Formats an OpenAI `chat.completion.chunk` or `text_completion` SSE payload.
#[must_use]
#[expect(
    clippy::needless_pass_by_value,
    reason = "public helper accepts owned serde_json::Value logprobs"
)]
pub fn make_sse_chunk(
    cmpl_id: &str,
    created: i64,
    model_name: &str,
    body: SseChunkBody<'_>,
    logprobs: Value,
    finish_reason: Option<&str>,
) -> Value {
    let (object, choice) = match body {
        SseChunkBody::ChatDelta(delta) => (
            "chat.completion.chunk",
            json!({ "index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish_reason }),
        ),
        SseChunkBody::Text(text) => (
            "text_completion",
            json!({ "text": text, "index": 0, "logprobs": logprobs, "finish_reason": finish_reason }),
        ),
    };
    json!({
        "id": cmpl_id,
        "object": object,
        "created": created,
        "model": model_name,
        "choices": [choice],
    })
}

/// Converts [`ParsedToolCall`] values into OpenAI `tool_calls` JSON array.
#[must_use]
pub fn tool_calls_to_json(calls: &[ParsedToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    },
                })
            })
            .collect(),
    )
}

/// Formats a compact role summary string (`"S+U+A+U"`).
#[must_use]
pub fn format_turns_summary(messages: &[ChatMessage]) -> String {
    if messages.is_empty() {
        return "-".into();
    }
    messages
        .iter()
        .map(|m| match m.role.as_str() {
            "system" => "S",
            "user" => "U",
            "assistant" => "A",
            "tool" => "T",
            _ => "?",
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Derives deduplicated prefix-cache checkpoint offsets for prefill.
#[must_use]
pub fn build_prefill_checkpoints(
    prompt_len: usize,
    cached_len: usize,
    lcp_len: usize,
    plan: &PromptCachePlan,
) -> Vec<usize> {
    let mut out: Vec<usize> = [plan.sys_prefix_len, plan.turn_prefix_len, lcp_len]
        .into_iter()
        .chain(plan.explicit_breakpoints.iter().copied())
        .filter(|&cp| cp >= MIN_PREFIX_CHECKPOINT_TOKENS && cp > cached_len && cp < prompt_len)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat_with(extra: &str) -> String {
        format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#)
    }

    fn cmpl_with(extra: &str) -> String {
        format!(r#"{{"prompt":"hi",{extra}}}"#)
    }

    fn chat_err(body: &str) {
        assert!(
            ValidatedChatRequest::parse(body.as_bytes()).is_err(),
            "{body}"
        );
    }

    fn chat_code(body: &str, code: &str) {
        let got = ValidatedChatRequest::parse(body.as_bytes())
            .unwrap_err()
            .code;
        assert_eq!(got, code, "{body}");
    }

    fn cmpl_err(body: &str) {
        assert!(
            ValidatedCompletionRequest::parse(body.as_bytes()).is_err(),
            "{body}"
        );
    }

    fn cmpl_code(body: &str, code: &str) {
        let got = ValidatedCompletionRequest::parse(body.as_bytes())
            .unwrap_err()
            .code;
        assert_eq!(got, code, "{body}");
    }

    fn img_url_err(url: &str) {
        let mut req = json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}]});
        assert!(
            extract_multimodal_images_in_place(&mut req).is_err(),
            "{url}"
        );
    }

    #[test]
    fn validated_chat_request_accepts_valid_and_rejects_malformed_params() {
        let ok = chat_with(r#""temperature":0.7,"top_p":0.9,"max_tokens":64,"stop":["END"]"#);
        let p = ValidatedChatRequest::parse(ok.as_bytes()).expect("valid request");
        assert!((p.common.sampling.temperature - 0.7).abs() < 1e-6 && !p.common.ignore_eos);
        assert_eq!(p.common.requested_max_tokens, Some(64));
        assert_eq!(p.common.stop_sequences, vec!["END"]);

        let eos = chat_with(r#""ignore_eos":true,"max_tokens":16"#);
        assert!(
            ValidatedChatRequest::parse(eos.as_bytes())
                .unwrap()
                .common
                .ignore_eos
        );

        chat_err(&chat_with(r#""temperature":"hot""#));
        chat_err(&chat_with(r#""temperature":-0.5"#));
        chat_err(&chat_with(r#""top_p":1.5"#));
        chat_err(&chat_with(r#""top_k":-1"#));
        chat_err(&chat_with(r#""repetition_penalty":0.0"#));
        chat_err(&chat_with(r#""max_tokens":-5"#));
        chat_err(&chat_with(r#""max_tokens":0"#));
        chat_err(r#"{"messages":[]}"#);

        chat_code(
            &chat_with(r#""stop":["a","b","c","d","e"]"#),
            "invalid_stop_sequences",
        );
        let big = format!(r#""stop":"{}""#, "x".repeat(MAX_STOP_SEQUENCE_BYTES + 1));
        chat_code(&chat_with(&big), "invalid_stop_sequences");
        cmpl_code(
            &cmpl_with(r#""stop":["a","b","c","d","e"]"#),
            "invalid_stop_sequences",
        );

        let full = chat_with(
            r#""min_p":0.08,"logit_bias":{"42":1.5,"7":-10.0},"reasoning_effort":"medium","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"tool_choice":{"type":"function","function":{"name":"lookup"}}"#,
        );
        let parsed = ValidatedChatRequest::parse(full.as_bytes()).expect("valid agent params");
        assert!((parsed.common.sampling.min_p - 0.08).abs() < 1e-6);
        assert_eq!(parsed.common.sampling.logit_bias.get(&42), Some(&1.5));
        assert_eq!(parsed.common.sampling.logit_bias.get(&7), Some(&-10.0));
        assert_eq!(parsed.thinking_budget, Some(1024));
        assert!(parsed.enable_thinking);
        assert_eq!(parsed.tool_choice, ToolChoice::Function("lookup".into()));

        let override_budget = chat_with(r#""reasoning_effort":"high","thinking_budget":64"#);
        let parsed_override =
            ValidatedChatRequest::parse(override_budget.as_bytes()).expect("override budget");
        assert_eq!(parsed_override.thinking_budget, Some(64));

        chat_code(&chat_with(r#""min_p":-0.1"#), "invalid_sampling_params");
        chat_code(&chat_with(r#""min_p":1.2"#), "invalid_sampling_params");
        chat_code(
            &chat_with(r#""logit_bias":{"not_an_id":1.0}"#),
            "invalid_sampling_params",
        );
        chat_code(
            &chat_with(r#""logit_bias":{"1":1e300}"#),
            "invalid_sampling_params",
        );
        chat_code(
            &chat_with(r#""thinking_budget":0"#),
            "invalid_thinking_budget",
        );
        chat_code(
            &chat_with(r#""reasoning_effort":"turbo""#),
            "invalid_reasoning_effort",
        );
        chat_code(
            &chat_with(r#""tool_choice":"required""#),
            "invalid_tool_choice",
        );
        chat_code(
            &chat_with(
                r#""tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}"#,
            ),
            "invalid_tool_choice",
        );
    }

    #[test]
    fn validated_completion_request_accepts_valid_and_rejects_malformed_params() {
        let valid = br#"{"model":"qwen","prompt":"2 + 2 =","max_tokens":32,"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"repetition_penalty":1.1,"stop":"END","stream":true,"stream_options":{"include_usage":true},"seed":42,"ignore_eos":true,"echo":false}"#;
        let p = ValidatedCompletionRequest::parse(valid).expect("valid completion request");
        assert_eq!(p.prompt, "2 + 2 =");
        assert_eq!(p.common.requested_max_tokens, Some(32));
        assert!(
            (p.common.sampling.temperature - 0.7).abs() < 1e-6
                && (p.common.sampling.top_p - 0.9).abs() < 1e-6
        );
        assert_eq!((p.common.sampling.top_k, p.common.sampling.seed), (40, 42));
        assert!((p.common.sampling.repetition_penalty - 1.1).abs() < 1e-6);
        assert_eq!(p.common.stop_sequences, vec!["END"]);
        assert!(p.common.stream && p.common.include_usage && p.common.ignore_eos);

        let arr = ValidatedCompletionRequest::parse(br#"{"prompt":["Hello raw prompt"]}"#).unwrap();
        assert_eq!(arr.prompt, "Hello raw prompt");
        assert!(!arr.common.stream && !arr.common.ignore_eos);

        cmpl_code(r#"{"prompt":""}"#, "empty_prompt");
        cmpl_code(r#"{"prompt":[]}"#, "empty_prompt");
        cmpl_code(r#"{"prompt":[""]}"#, "empty_prompt");
        cmpl_code(r#"{"prompt":["a","b"]}"#, "unsupported_batch_prompt");
        cmpl_code(&cmpl_with(r#""echo":true"#), "unsupported_parameter");
        cmpl_code(&cmpl_with(r#""min_p":-0.1"#), "invalid_sampling_params");
        cmpl_code(&cmpl_with(r#""min_p":1.1"#), "invalid_sampling_params");
        cmpl_err(&cmpl_with(r#""temperature":-0.5"#));
        cmpl_err(&cmpl_with(r#""top_p":0.0"#));
        cmpl_err(&cmpl_with(r#""top_k":-1"#));
        cmpl_err(&cmpl_with(r#""repetition_penalty":0.0"#));
        cmpl_err(&cmpl_with(r#""max_tokens":0"#));
        cmpl_err(&cmpl_with(r#""ignore_eos":"yes""#));
        cmpl_err("{}");
    }

    #[test]
    fn make_text_sse_chunk_matches_openai_text_completion_schema() {
        let c = make_sse_chunk(
            "cmpl-123-1",
            1_700_000_000,
            "mock-model",
            SseChunkBody::Text(" world"),
            Value::Null,
            None,
        );
        assert_eq!(c["id"], "cmpl-123-1");
        assert_eq!(c["object"], "text_completion");
        assert_eq!(c["created"], 1_700_000_000);
        assert_eq!(c["model"], "mock-model");
        assert_eq!(c["choices"][0]["text"], " world");
        assert_eq!(c["choices"][0]["index"], 0);
        assert!(
            c["choices"][0]["logprobs"].is_null() && c["choices"][0]["finish_reason"].is_null()
        );

        let done = make_sse_chunk(
            "cmpl-123-1",
            1_700_000_000,
            "mock-model",
            SseChunkBody::Text(""),
            Value::Null,
            Some("stop"),
        );
        assert_eq!(done["choices"][0]["finish_reason"], "stop");
    }

    const TEST_VISION_IDS: VisionTokenIds = VisionTokenIds {
        start: 1_001,
        image_pad: 1_002,
        end: 1_003,
    };

    fn make_vision_test_tokenizer(added_tokens: &[(&str, u32)]) -> ModelTokenizer {
        let added: Vec<Value> = added_tokens
            .iter()
            .map(|&(content, id)| json!({ "id": id, "content": content, "special": true }))
            .collect();
        ModelTokenizer::from_json_value(json!({
            "version": "2.0",
            "model": {
                "type": "BPE",
                "byte_level": true,
                "vocab": xedeek_frontend::tokenizer::build_byte_level_vocab(),
                "merges": []
            },
            "added_tokens": added
        }))
        .expect("build unit test tokenizer")
    }

    fn assert_missing_vision_tokens_rejected(cases: &[(&str, &[(&str, u32)])]) {
        for &(missing, specs) in cases {
            let err = resolve_vision_token_ids(&make_vision_test_tokenizer(specs)).unwrap_err();
            assert!(
                err.contains(missing),
                "expected error mentioning `{missing}`, got: {err}"
            );
        }
    }

    #[test]
    fn resolve_vision_token_ids_uses_tokenizer_metadata_and_rejects_missing_tokens() {
        let tok = make_vision_test_tokenizer(&[
            (VISION_START_TOKEN, 307),
            (IMAGE_PAD_TOKEN, 308),
            (VISION_END_TOKEN, 309),
        ]);
        let resolved = resolve_vision_token_ids(&tok).expect("resolve custom vision token IDs");
        assert_eq!(
            resolved,
            VisionTokenIds {
                start: 307,
                image_pad: 308,
                end: 309,
            }
        );

        let encoded = tok
            .encode_text(&format!("a{IMAGE_PLACEHOLDER_TEXT}b"))
            .expect("encode placeholder text");
        let hdr = ImageHeaderMeta {
            orig_width: 64,
            orig_height: 32,
            resized_width: 64,
            resized_height: 32,
            grid_thw: [1, 2, 4],
            num_tokens: 2,
            content_hash: [0x42; 16],
        };
        let exp = expand_vision_placeholders_from_headers(&encoded, &[hdr], resolved).unwrap();
        assert_eq!(exp.prompt_ids.len(), encoded.len() + 1);
        assert_eq!(exp.span_keys.len(), 1);
        let off = exp.span_keys[0].token_offset;
        assert_eq!(&exp.prompt_ids[off - 1..=off + 2], &[307, 308, 308, 309]);
        assert_eq!(exp.remap_offset(encoded.len()), exp.prompt_ids.len());

        assert_missing_vision_tokens_rejected(&[
            (
                VISION_START_TOKEN,
                &[(IMAGE_PAD_TOKEN, 308), (VISION_END_TOKEN, 309)],
            ),
            (
                IMAGE_PAD_TOKEN,
                &[(VISION_START_TOKEN, 307), (VISION_END_TOKEN, 309)],
            ),
            (
                VISION_END_TOKEN,
                &[(VISION_START_TOKEN, 307), (IMAGE_PAD_TOKEN, 308)],
            ),
            (VISION_START_TOKEN, &[]),
        ]);
    }

    #[test]
    fn multimodal_image_extraction_and_placeholder_expansion() {
        let mut text_only =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]});
        assert_eq!(
            extract_multimodal_images_in_place(&mut text_only).unwrap(),
            Vec::<Vec<u8>>::new()
        );

        let payload = base64::engine::general_purpose::STANDARD.encode(b"fake-png-bytes");
        let mut mm_body = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{payload}")}},
            {"type":"text","text":"Describe this."}
        ]}]});
        assert_eq!(
            extract_multimodal_images_in_place(&mut mm_body).unwrap(),
            vec![b"fake-png-bytes".to_vec()]
        );
        assert_eq!(
            mm_body["messages"][0]["content"][0]["text"],
            IMAGE_PLACEHOLDER_TEXT
        );
        img_url_err("https://example.com/a.png");

        let v = TEST_VISION_IDS;
        let ids = [10, v.start, v.image_pad, v.end, 20];
        let hdr = ImageHeaderMeta {
            orig_width: 64,
            orig_height: 64,
            resized_width: 64,
            resized_height: 64,
            grid_thw: [1, 4, 4],
            num_tokens: 4,
            content_hash: [0x99; 16],
        };
        let exp = expand_vision_placeholders_from_headers(&ids, &[hdr], v).unwrap();
        assert_eq!(
            exp.prompt_ids,
            vec![
                10,
                v.start,
                v.image_pad,
                v.image_pad,
                v.image_pad,
                v.image_pad,
                v.end,
                20
            ]
        );
        assert_eq!(
            (
                exp.span_keys.len(),
                exp.span_keys[0].token_offset,
                exp.span_keys[0].grid_thw,
                exp.span_keys[0].content_hash,
                exp.remap_offset(1),
                exp.remap_offset(4),
                exp.remap_offset(5),
            ),
            (1, 2, [1, 4, 4], [0x99; 16], 1, 7, 8)
        );
    }

    #[test]
    fn multimodal_image_bounds_and_spoofed_placeholders_rejected() {
        let payload = base64::engine::general_purpose::STANDARD.encode(b"ok");
        let part = json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{payload}")}});
        let mut at_lim = json!({"messages":[{"role":"user","content":vec![part.clone(); MAX_IMAGES_PER_REQUEST]}]});
        assert_eq!(
            extract_multimodal_images_in_place(&mut at_lim)
                .unwrap()
                .len(),
            MAX_IMAGES_PER_REQUEST
        );

        let mut over =
            json!({"messages":[{"role":"user","content":vec![part; MAX_IMAGES_PER_REQUEST + 1]}]});
        assert!(extract_multimodal_images_in_place(&mut over).is_err());

        img_url_err("data:image/png;base64,");
        img_url_err("data:image/png;base64, \n\t ");
        img_url_err(&format!(
            "data:image/png;base64,{}",
            "A".repeat(MAX_BASE64_CHARS + 4)
        ));
        let big = base64::engine::general_purpose::STANDARD.encode(vec![0u8; MAX_IMAGE_BYTES + 1]);
        img_url_err(&format!("data:image/png;base64,{big}"));

        let v = TEST_VISION_IDS;
        let spoofed = [
            10,
            v.start,
            v.image_pad,
            v.end,
            11,
            v.start,
            v.image_pad,
            v.end,
            20,
        ];
        let hdr = ImageHeaderMeta {
            orig_width: 64,
            orig_height: 64,
            resized_width: 64,
            resized_height: 64,
            grid_thw: [1, 4, 4],
            num_tokens: 4,
            content_hash: [0x12; 16],
        };
        assert!(expand_vision_placeholders_from_headers(&spoofed, &[hdr], v).is_err());
    }
}
