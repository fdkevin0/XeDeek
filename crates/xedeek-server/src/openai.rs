//! OpenAI `/v1/chat/completions` and `/v1/completions` typed request DTOs, strict validation,
//! multimodal image extraction, and request cache-forensics helpers.

use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use xedeek_hf::tokenizer::{trim_ws, BpeTokenizer, ChatMessage, ParsedToolCall};
use xedeek_hf::vision::VisionEmbedding;
use xedeek_runtime::sampler::{
    validate_json_schema, ResponseFormatMode, SamplingParams, TokenLogprob, MAX_TOP_LOGPROBS,
};
use xedeek_runtime::telemetry::LcpResult;

use crate::engine_trait::{MultimodalEmbedding, PromptCachePlan, MIN_PREFIX_CHECKPOINT_TOKENS};

/// Fallback Qwen4-VL `<|vision_start|>` special token ID.
pub const VISION_START_TOKEN_ID: i32 = 248_053;
/// Fallback Qwen4-VL `<|vision_end|>` special token ID.
pub const VISION_END_TOKEN_ID: i32 = 248_054;
/// Fallback Qwen4-VL `<|image_pad|>` special token ID (re-exported from `xedeek-core`).
pub use xedeek_core::IMAGE_PAD_TOKEN_ID;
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTokenIds {
    /// `<|vision_start|>` token ID.
    pub start: i32,
    /// `<|image_pad|>` token ID.
    pub image_pad: i32,
    /// `<|vision_end|>` token ID.
    pub end: i32,
}

impl Default for VisionTokenIds {
    fn default() -> Self {
        Self {
            start: VISION_START_TOKEN_ID,
            image_pad: IMAGE_PAD_TOKEN_ID,
            end: VISION_END_TOKEN_ID,
        }
    }
}

/// Resolves `<|vision_start|>`, `<|image_pad|>`, and `<|vision_end|>` token IDs from `tokenizer`.
pub fn resolve_vision_token_ids(tokenizer: &BpeTokenizer) -> Result<VisionTokenIds, String> {
    let single_id = |literal: &str| -> Result<i32, String> {
        let ids = tokenizer
            .encode(literal)
            .map_err(|e| format!("Failed to resolve vision token `{literal}`: {e}"))?;
        if ids.len() == 1 {
            Ok(ids[0])
        } else {
            Err(format!(
                "Active tokenizer does not define single special token `{literal}`"
            ))
        }
    };
    Ok(VisionTokenIds {
        start: single_id(VISION_START_TOKEN)?,
        image_pad: single_id(IMAGE_PAD_TOKEN)?,
        end: single_id(VISION_END_TOKEN)?,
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
    /// Whether to enable model thinking/reasoning mode.
    #[serde(default)]
    pub enable_thinking: bool,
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
    /// Whether to stream Server-Sent Events.
    #[serde(default)]
    pub stream: bool,
    /// Optional streaming configuration.
    #[serde(default)]
    pub stream_options: Option<StreamOptionsDto>,
    /// Optional chat template flags.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargsDto>,
    /// Optional maximum generated tokens.
    #[serde(default)]
    pub max_tokens: Option<i64>,
    /// Optional OpenAI v2 alias for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    /// Sampling temperature (`>= 0.0`; `<= 1e-6` selects greedy decoding).
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Nucleus sampling threshold in `(0.0, 1.0]`.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Top-K candidate truncation (`>= 0`; `0` disables).
    #[serde(default)]
    pub top_k: Option<i64>,
    /// HuggingFace repetition penalty (`> 0.0`).
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    /// OpenAI presence penalty.
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    /// OpenAI frequency penalty.
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    /// Deterministic PRNG seed (`u64` or signed `i64` bit-preserved for OpenAI client parity).
    #[serde(default)]
    pub seed: Option<Value>,
    /// Stop sequences (`string` or `string[]`).
    #[serde(default)]
    pub stop: Option<StopSequencesDto>,
    /// Optional client prefix-cache affinity key.
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    /// Optional retention hint (`"in_memory"` disables L2 NVMe spill).
    #[serde(default)]
    pub prompt_cache_retention: Option<String>,
    /// When `true`, suppresses EOS stopping so generation runs to `max_tokens` (benchmark parity).
    #[serde(default)]
    pub ignore_eos: bool,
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

/// Validated `/v1/chat/completions` payload produced once at the HTTP boundary.
#[derive(Debug, Clone)]
pub struct ValidatedChatRequest {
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
    /// Whether `tools` is present and non-empty.
    pub has_tools: bool,
    /// Number of tool definitions attached.
    pub tool_count: usize,
    /// Whether `chat_template_kwargs.enable_thinking` is enabled.
    pub enable_thinking: bool,
    /// Optional validated positive `max_tokens` / `max_completion_tokens`.
    pub requested_max_tokens: Option<usize>,
    /// Optional trimmed `prompt_cache_key`.
    pub prompt_cache_key: Option<String>,
    /// Whether L2 NVMe spill is allowed.
    pub allow_nvme_spill: bool,
    /// Whether EOS stopping is disabled (`ignore_eos: true`).
    pub ignore_eos: bool,
}

/// Validated `/v1/completions` payload produced once at the HTTP boundary.
#[derive(Debug, Clone)]
pub struct ValidatedCompletionRequest {
    /// Raw JSON body retained for optional session logging.
    pub body: Value,
    /// Validated non-empty raw prompt text (encoded directly without chat templates).
    pub prompt: String,
    /// Validated sampling hyperparameters.
    pub sampling: SamplingParams,
    /// Validated non-empty stop sequences (at most 4).
    pub stop_sequences: Vec<String>,
    /// Whether SSE streaming was requested.
    pub stream: bool,
    /// Whether `stream_options.include_usage` is enabled.
    pub include_usage: bool,
    /// Optional validated positive `max_tokens`.
    pub requested_max_tokens: Option<usize>,
    /// Optional trimmed `prompt_cache_key`.
    pub prompt_cache_key: Option<String>,
    /// Whether L2 NVMe spill is allowed.
    pub allow_nvme_spill: bool,
    /// Whether EOS stopping is disabled (`ignore_eos: true`).
    pub ignore_eos: bool,
}

impl RequestValidationError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code,
        }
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

        let mut sampling = validate_sampling_input(SamplingInput {
            temperature: dto.temperature,
            top_p: dto.top_p,
            top_k: dto.top_k,
            min_p: dto.min_p,
            repetition_penalty: dto.repetition_penalty,
            presence_penalty: dto.presence_penalty,
            frequency_penalty: dto.frequency_penalty,
            seed: dto.seed.as_ref(),
        })?;
        sampling.logprobs = dto
            .logprobs
            .map(|n| validate_logprob_limit(n, "logprobs"))
            .transpose()?;
        let requested_max_tokens = validate_max_tokens(dto.max_tokens, None)?;
        let stop_sequences = validate_stop_sequences(dto.stop)?;
        let (prompt_cache_key, allow_nvme_spill) = parse_cache_options(
            dto.prompt_cache_key.as_deref(),
            dto.prompt_cache_retention.as_deref(),
        );
        Ok(Self {
            body,
            prompt,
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

        let mut sampling = validate_sampling_input(SamplingInput {
            temperature: dto.temperature,
            top_p: dto.top_p,
            top_k: dto.top_k,
            min_p: None,
            repetition_penalty: dto.repetition_penalty,
            presence_penalty: dto.presence_penalty,
            frequency_penalty: dto.frequency_penalty,
            seed: dto.seed.as_ref(),
        })?;
        sampling.logprobs = validate_chat_logprobs(dto.logprobs, dto.top_logprobs)?;
        sampling.response_format = validate_response_format(dto.response_format)?;
        let requested_max_tokens = validate_max_tokens(dto.max_tokens, dto.max_completion_tokens)?;
        let stop_sequences = validate_stop_sequences(dto.stop)?;
        let tool_count = dto.tools.as_ref().map_or(0, Vec::len);
        let (prompt_cache_key, allow_nvme_spill) = parse_cache_options(
            dto.prompt_cache_key.as_deref(),
            dto.prompt_cache_retention.as_deref(),
        );
        Ok(Self {
            body,
            sampling,
            stop_sequences,
            stream: dto.stream,
            include_usage: dto.stream_options.is_some_and(|o| o.include_usage),
            has_tools: tool_count > 0,
            tool_count,
            enable_thinking: dto.chat_template_kwargs.is_some_and(|k| k.enable_thinking),
            requested_max_tokens,
            prompt_cache_key,
            allow_nvme_spill,
            ignore_eos: dto.ignore_eos,
        })
    }
}

fn parse_request_dto<T: serde::de::DeserializeOwned>(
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

fn parse_cache_options(key: Option<&str>, retention: Option<&str>) -> (Option<String>, bool) {
    let prompt_cache_key = key
        .map(trim_ws)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    (
        prompt_cache_key,
        retention.map(trim_ws) != Some("in_memory"),
    )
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
            if js.name.trim().is_empty() {
                return Err(err(
                    "`response_format.json_schema.name` must be a non-empty string".into(),
                ));
            }
            let schema = js.schema.filter(Value::is_object).ok_or_else(|| {
                err("`response_format.json_schema.schema` must be a JSON object".into())
            })?;
            validate_json_schema(&schema)
                .map_err(|e| err(format!("Invalid `response_format.json_schema.schema`: {e}")))?;
            Ok(ResponseFormatMode::JsonSchema(schema))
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

#[derive(Clone, Copy)]
struct SamplingInput<'a> {
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    min_p: Option<f64>,
    repetition_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    seed: Option<&'a Value>,
}

fn check_f32(
    val: Option<f64>,
    pred: impl FnOnce(f64) -> bool,
    msg: &str,
) -> Result<Option<f32>, RequestValidationError> {
    match val {
        Some(v) if !v.is_finite() || !pred(v) => {
            Err(RequestValidationError::new("invalid_sampling_params", msg))
        }
        Some(v) => Ok(Some(v as f32)),
        None => Ok(None),
    }
}

fn validate_sampling_input(
    input: SamplingInput<'_>,
) -> Result<SamplingParams, RequestValidationError> {
    let err = |msg: &str| RequestValidationError::new("invalid_sampling_params", msg);
    let mut p = match check_f32(
        input.temperature,
        |t| t >= 0.0,
        "`temperature` must be finite and >= 0.0",
    )? {
        Some(t) if t <= 1e-6 => SamplingParams::greedy(),
        Some(t) => SamplingParams {
            temperature: t,
            ..SamplingParams::default()
        },
        None => SamplingParams::default(),
    };
    if let Some(top_p) = check_f32(
        input.top_p,
        |v| v > 0.0 && v <= 1.0,
        "`top_p` must be finite and in (0.0, 1.0]",
    )? {
        p.top_p = top_p.clamp(1e-6, 1.0);
    }
    if let Some(top_k) = input.top_k {
        if top_k < 0 {
            return Err(err("`top_k` must be >= 0"));
        }
        p.top_k = usize::try_from(top_k).map_err(|_| err("`top_k` is out of range"))?;
    }
    if let Some(min_p) = check_f32(
        input.min_p,
        |v| (0.0..=1.0).contains(&v),
        "`min_p` must be finite and in [0.0, 1.0]",
    )? {
        if min_p > 0.0 {
            // `SamplingParams` does not yet implement min_p truncation; range-validated for OpenAI/vLLM parity.
            tracing::debug!(min_p, "min_p validated; sampler currently ignores min_p");
        }
    }
    if let Some(rp) = check_f32(
        input.repetition_penalty,
        |v| v > 0.0,
        "`repetition_penalty` must be finite and > 0.0",
    )? {
        p.repetition_penalty = rp;
    }
    if let Some(pp) = check_f32(
        input.presence_penalty,
        |_| true,
        "`presence_penalty` must be finite",
    )? {
        p.presence_penalty = pp;
    }
    if let Some(fp) = check_f32(
        input.frequency_penalty,
        |_| true,
        "`frequency_penalty` must be finite",
    )? {
        p.frequency_penalty = fp;
    }
    if let Some(seed_val) = input.seed.filter(|v| !v.is_null()) {
        p.seed = seed_val
            .as_u64()
            .or_else(|| seed_val.as_i64().map(|i| i as u64))
            .ok_or_else(|| err("`seed` must be an integer"))?;
    }
    p.validate()
        .map_err(|e| RequestValidationError::new("invalid_sampling_params", e.to_string()))?;
    Ok(p)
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
/// image part with the text vision placeholder without cloning the full request body.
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
                "type": "text",
                "text": IMAGE_PLACEHOLDER_TEXT,
            });
        }
    }
    Ok(images)
}

/// Expands each `[start, image_pad, end]` placeholder triplet in `prompt_ids` into `num_tokens`
/// copies of `image_pad` using explicit tokenizer-resolved [`VisionTokenIds`].
pub fn expand_vision_placeholders_with_ids(
    prompt_ids: &[i32],
    embeddings: Vec<VisionEmbedding>,
    ids: VisionTokenIds,
) -> Result<(Vec<i32>, Vec<MultimodalEmbedding>), String> {
    let extra_tokens: usize = embeddings
        .iter()
        .map(|e| e.num_tokens.saturating_sub(1))
        .sum();
    let mut expanded = Vec::with_capacity(prompt_ids.len() + extra_tokens);
    let mut mm_inputs = Vec::with_capacity(embeddings.len());
    let mut emb_iter = embeddings.into_iter();
    let mut i = 0usize;
    while i < prompt_ids.len() {
        if i + 2 < prompt_ids.len()
            && prompt_ids[i] == ids.start
            && prompt_ids[i + 1] == ids.image_pad
            && prompt_ids[i + 2] == ids.end
        {
            let Some(emb) = emb_iter.next() else {
                return Err(
                    "Unexpected extra `<|vision_start|><|image_pad|><|vision_end|>` placeholder in prompt"
                        .to_owned(),
                );
            };
            expanded.push(ids.start);
            let token_offset = expanded.len();
            expanded.resize(token_offset + emb.num_tokens, ids.image_pad);
            expanded.push(ids.end);
            mm_inputs.push(MultimodalEmbedding {
                token_offset,
                grid_thw: emb.grid_thw,
                embeddings_f16: emb.embeddings_f16,
            });
            i += 3;
            continue;
        }
        expanded.push(prompt_ids[i]);
        i += 1;
    }
    if emb_iter.next().is_some() {
        return Err(
            "Tokenizer did not preserve `<|vision_start|><|image_pad|><|vision_end|>` special tokens"
                .to_owned(),
        );
    }
    Ok((expanded, mm_inputs))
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

fn sanitize_logprob(lp: f32) -> f32 {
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

/// Formats an OpenAI `chat.completion.chunk` SSE payload with optional `logprobs`.
#[must_use]
#[expect(
    clippy::needless_pass_by_value,
    reason = "public helper accepts owned serde_json::Value delta and logprobs"
)]
pub fn make_sse_chunk_with_logprobs(
    cmpl_id: &str,
    created: i64,
    model_name: &str,
    delta: Value,
    logprobs: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        }],
    })
}

/// Formats an OpenAI `chat.completion.chunk` SSE payload.
#[must_use]
pub fn make_sse_chunk(
    cmpl_id: &str,
    created: i64,
    model_name: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    make_sse_chunk_with_logprobs(
        cmpl_id,
        created,
        model_name,
        delta,
        Value::Null,
        finish_reason,
    )
}

/// Formats an OpenAI `text_completion` SSE payload for `/v1/completions` with optional `logprobs`.
#[must_use]
#[expect(
    clippy::needless_pass_by_value,
    reason = "public helper accepts owned serde_json::Value logprobs"
)]
pub fn make_text_sse_chunk_with_logprobs(
    cmpl_id: &str,
    created: i64,
    model_name: &str,
    text: &str,
    logprobs: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "text": text,
            "index": 0,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        }],
    })
}

/// Formats an OpenAI `text_completion` SSE payload for `/v1/completions`.
#[must_use]
pub fn make_text_sse_chunk(
    cmpl_id: &str,
    created: i64,
    model_name: &str,
    text: &str,
    finish_reason: Option<&str>,
) -> Value {
    make_text_sse_chunk_with_logprobs(
        cmpl_id,
        created,
        model_name,
        text,
        Value::Null,
        finish_reason,
    )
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
        assert!((p.sampling.temperature - 0.7).abs() < 1e-6 && !p.ignore_eos);
        assert_eq!(p.requested_max_tokens, Some(64));
        assert_eq!(p.stop_sequences, vec!["END"]);

        let eos = chat_with(r#""ignore_eos":true,"max_tokens":16"#);
        assert!(
            ValidatedChatRequest::parse(eos.as_bytes())
                .unwrap()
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
    }

    #[test]
    fn validated_completion_request_accepts_valid_and_rejects_malformed_params() {
        let valid = br#"{"model":"qwen","prompt":"2 + 2 =","max_tokens":32,"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"repetition_penalty":1.1,"stop":"END","stream":true,"stream_options":{"include_usage":true},"seed":42,"ignore_eos":true,"echo":false}"#;
        let p = ValidatedCompletionRequest::parse(valid).expect("valid completion request");
        assert_eq!(p.prompt, "2 + 2 =");
        assert_eq!(p.requested_max_tokens, Some(32));
        assert!(
            (p.sampling.temperature - 0.7).abs() < 1e-6 && (p.sampling.top_p - 0.9).abs() < 1e-6
        );
        assert_eq!((p.sampling.top_k, p.sampling.seed), (40, 42));
        assert!((p.sampling.repetition_penalty - 1.1).abs() < 1e-6);
        assert_eq!(p.stop_sequences, vec!["END"]);
        assert!(p.stream && p.include_usage && p.ignore_eos);

        let arr = ValidatedCompletionRequest::parse(br#"{"prompt":["Hello raw prompt"]}"#).unwrap();
        assert_eq!(arr.prompt, "Hello raw prompt");
        assert!(!arr.stream && !arr.ignore_eos);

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
        let c = make_text_sse_chunk("cmpl-123-1", 1_700_000_000, "mock-model", " world", None);
        assert_eq!(c["id"], "cmpl-123-1");
        assert_eq!(c["object"], "text_completion");
        assert_eq!(c["created"], 1_700_000_000);
        assert_eq!(c["model"], "mock-model");
        assert_eq!(c["choices"][0]["text"], " world");
        assert_eq!(c["choices"][0]["index"], 0);
        assert!(
            c["choices"][0]["logprobs"].is_null() && c["choices"][0]["finish_reason"].is_null()
        );

        let done = make_text_sse_chunk("cmpl-123-1", 1_700_000_000, "mock-model", "", Some("stop"));
        assert_eq!(done["choices"][0]["finish_reason"], "stop");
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

        let ids = [
            10,
            VISION_START_TOKEN_ID,
            IMAGE_PAD_TOKEN_ID,
            VISION_END_TOKEN_ID,
            20,
        ];
        let emb = VisionEmbedding {
            embeddings_f16: vec![1, 2, 3, 4],
            num_tokens: 4,
            grid_thw: [1, 4, 4],
            encode_ms: 1.5,
        };
        let (expanded, mm) =
            expand_vision_placeholders_with_ids(&ids, vec![emb], VisionTokenIds::default())
                .unwrap();
        let pad = IMAGE_PAD_TOKEN_ID;
        assert_eq!(
            expanded,
            vec![
                10,
                VISION_START_TOKEN_ID,
                pad,
                pad,
                pad,
                pad,
                VISION_END_TOKEN_ID,
                20
            ]
        );
        assert_eq!(
            (mm.len(), mm[0].token_offset, mm[0].grid_thw),
            (1, 2, [1, 4, 4])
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

        let (s, p, e) = (
            VISION_START_TOKEN_ID,
            IMAGE_PAD_TOKEN_ID,
            VISION_END_TOKEN_ID,
        );
        let spoofed = [10, s, p, e, 11, s, p, e, 20];
        let emb = VisionEmbedding {
            embeddings_f16: vec![1, 2, 3, 4],
            num_tokens: 4,
            grid_thw: [1, 4, 4],
            encode_ms: 1.0,
        };
        assert!(expand_vision_placeholders_with_ids(
            &spoofed,
            vec![emb],
            VisionTokenIds::default()
        )
        .is_err());
    }
}
