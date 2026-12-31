//! OpenAI-compatible `POST /v1/embeddings` request validation, IEEE-754 base64 encoding,
//! and CPU multi-model routing handler (`0 B` GPU VRAM).

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::engine_trait::{EmbeddingRequest, InferenceError};
use crate::lifecycle::{DaemonState, EmbeddingSession};
use crate::openai::{openai_error_response, parse_request_dto, RequestValidationError};
use crate::session::{reject_bad_request, reject_unavailable};

/// Maximum number of input items accepted in a single `/v1/embeddings` batch (OpenAI parity).
pub const MAX_EMBEDDING_BATCH_SIZE: usize = 2048;

/// Output encoding format for `/v1/embeddings` (`"float"` or `"base64"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingEncodingFormat {
    /// JSON array of IEEE-754 floating-point numbers (default).
    #[default]
    Float,
    /// Standard base64 string of IEEE-754 little-endian `f32` bytes.
    Base64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum EmbeddingInputDto {
    SingleString(String),
    StringBatch(Vec<String>),
    TokenIds(Vec<u32>),
    TokenIdBatch(Vec<Vec<u32>>),
}

#[derive(Debug, Clone, Deserialize)]
struct EmbeddingRequestDto {
    model: String,
    input: EmbeddingInputDto,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<i64>,
}

/// Validated input batch extracted from an OpenAI `/v1/embeddings` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedEmbeddingInput {
    /// One or more non-empty UTF-8 text strings to tokenize via the target model's tokenizer.
    Texts(Vec<String>),
    /// One or more non-empty pre-tokenized token-ID sequences.
    TokenBatches(Vec<Vec<i32>>),
}

/// Boundary-validated OpenAI `POST /v1/embeddings` request payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEmbeddingRequest {
    /// Trimmed non-empty target embedding model identifier or alias.
    pub model: String,
    /// Validated input batch (text strings or pre-tokenized token IDs).
    pub input: ValidatedEmbeddingInput,
    /// Requested output encoding format (`"float"` or `"base64"`).
    pub encoding_format: EmbeddingEncodingFormat,
    /// Optional positive MRL truncation dimension (upper-bounded against the routed model).
    pub dimensions: Option<usize>,
}

impl ValidatedEmbeddingRequest {
    /// Parses and validates raw HTTP JSON bytes for `POST /v1/embeddings`.
    pub fn parse(raw_body: &[u8]) -> Result<Self, RequestValidationError> {
        let (_raw, dto): (Value, EmbeddingRequestDto) =
            parse_request_dto(raw_body, "embeddings request")?;

        let model = dto.model.trim();
        if model.is_empty() {
            return Err(RequestValidationError::new(
                "missing_model",
                "`model` must be a non-empty string",
            ));
        }

        let encoding_format = match dto.encoding_format.as_deref().map(str::trim) {
            None | Some("float") => EmbeddingEncodingFormat::Float,
            Some("base64") => EmbeddingEncodingFormat::Base64,
            Some(other) => {
                return Err(RequestValidationError::new(
                    "invalid_encoding_format",
                    format!(
                        "Invalid `encoding_format` `{other}`: expected \"float\" or \"base64\""
                    ),
                ));
            }
        };

        let dimensions = match dto.dimensions {
            None => None,
            Some(d) if d <= 0 => {
                return Err(RequestValidationError::new(
                    "invalid_dimensions",
                    "`dimensions` must be a positive integer",
                ));
            }
            Some(d) => {
                let dim = usize::try_from(d).map_err(|_| {
                    RequestValidationError::new(
                        "invalid_dimensions",
                        "`dimensions` is out of range",
                    )
                })?;
                Some(dim)
            }
        };

        let input = validate_embedding_input(dto.input)?;
        Ok(Self {
            model: model.to_owned(),
            input,
            encoding_format,
            dimensions,
        })
    }
}

fn validate_embedding_input(
    raw: EmbeddingInputDto,
) -> Result<ValidatedEmbeddingInput, RequestValidationError> {
    let convert_ids = |idx: usize, ids: Vec<u32>| -> Result<Vec<i32>, RequestValidationError> {
        if ids.is_empty() {
            return Err(RequestValidationError::new(
                "empty_input",
                format!("`input` token array at index {idx} must not be empty"),
            ));
        }
        ids.into_iter()
            .map(|id| {
                i32::try_from(id).map_err(|_| {
                    RequestValidationError::new(
                        "invalid_token_id",
                        format!("token ID {id} at input index {idx} exceeds i32::MAX"),
                    )
                })
            })
            .collect()
    };

    match raw {
        EmbeddingInputDto::SingleString(s) => {
            if s.is_empty() {
                return Err(RequestValidationError::new(
                    "empty_input",
                    "`input` must not be an empty string",
                ));
            }
            Ok(ValidatedEmbeddingInput::Texts(vec![s]))
        }
        EmbeddingInputDto::StringBatch(arr) => {
            if arr.is_empty() {
                return Err(RequestValidationError::new(
                    "empty_input",
                    "`input` must be a non-empty string, string array, or token-ID array",
                ));
            }
            if arr.len() > MAX_EMBEDDING_BATCH_SIZE {
                return Err(RequestValidationError::new(
                    "batch_too_large",
                    format!(
                        "`input` batch length {} exceeds maximum {MAX_EMBEDDING_BATCH_SIZE}",
                        arr.len()
                    ),
                ));
            }
            for (idx, s) in arr.iter().enumerate() {
                if s.is_empty() {
                    return Err(RequestValidationError::new(
                        "empty_input",
                        format!("`input` string at index {idx} must not be empty"),
                    ));
                }
            }
            Ok(ValidatedEmbeddingInput::Texts(arr))
        }
        EmbeddingInputDto::TokenIds(ids) => {
            Ok(ValidatedEmbeddingInput::TokenBatches(vec![convert_ids(
                0, ids,
            )?]))
        }
        EmbeddingInputDto::TokenIdBatch(batches) => {
            if batches.is_empty() {
                return Err(RequestValidationError::new(
                    "empty_input",
                    "`input` must not be an empty array",
                ));
            }
            if batches.len() > MAX_EMBEDDING_BATCH_SIZE {
                return Err(RequestValidationError::new(
                    "batch_too_large",
                    format!(
                        "`input` batch length {} exceeds maximum {MAX_EMBEDDING_BATCH_SIZE}",
                        batches.len()
                    ),
                ));
            }
            let out = batches
                .into_iter()
                .enumerate()
                .map(|(idx, ids)| convert_ids(idx, ids))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ValidatedEmbeddingInput::TokenBatches(out))
        }
    }
}

/// Encodes an `f32` embedding slice as OpenAI `"base64"` format (IEEE-754 little-endian `f32` bytes).
#[must_use]
pub fn encode_embedding_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

async fn tokenize_embedding_input(
    session: &EmbeddingSession,
    input: ValidatedEmbeddingInput,
) -> Result<Vec<Vec<i32>>, (StatusCode, &'static str, String)> {
    match input {
        ValidatedEmbeddingInput::TokenBatches(batches) => {
            let vocab = session.vocab_size();
            for (idx, seq) in batches.iter().enumerate() {
                if let Some(&bad) = seq.iter().find(|&&id| id < 0 || (id as usize) >= vocab) {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        "invalid_token_id",
                        format!(
                            "token ID {bad} at input index {idx} out of vocabulary range 0..{vocab}"
                        ),
                    ));
                }
            }
            Ok(batches)
        }
        ValidatedEmbeddingInput::Texts(texts) => session.encode_texts(texts).await,
    }
}

fn resolve_embedding_session(
    state: &DaemonState,
    metrics: &xedeek_runtime::telemetry::ServerMetrics,
    req: &ValidatedEmbeddingRequest,
) -> Result<Arc<EmbeddingSession>, Box<Response>> {
    let Some(session) = state.embedding_session(&req.model) else {
        if state
            .active_session()
            .is_some_and(|chat| chat.model_id == req.model)
        {
            return Err(Box::new(reject_bad_request(
                metrics,
                format!(
                    "Model '{}' is loaded for text generation and does not support /v1/embeddings",
                    req.model
                ),
                Some("model_not_embedding"),
            )));
        }
        metrics.record_http_rejection(404);
        return Err(Box::new(openai_error_response(
            StatusCode::NOT_FOUND,
            format!("Embedding model '{}' is not loaded", req.model),
            "invalid_request_error",
            Some("model_not_found"),
        )));
    };
    if let Some(dim) = req.dimensions {
        if dim > session.info.hidden_size {
            return Err(Box::new(reject_bad_request(
                metrics,
                format!(
                    "`dimensions` ({dim}) exceeds model '{}' hidden size ({})",
                    session.model_id, session.info.hidden_size
                ),
                Some("invalid_dimensions"),
            )));
        }
    }
    Ok(session)
}

/// Axum handler for OpenAI-compatible `POST /v1/embeddings` routed strictly to CPU embedding models.
pub(crate) async fn handle_daemon_embeddings(
    State(state): State<Arc<DaemonState>>,
    raw_body: Bytes,
) -> Response {
    let services = state.services();
    if state.is_shutting_down() {
        return reject_unavailable(
            &services.metrics,
            "Server shutting down",
            "server_shutting_down",
        );
    }

    let req = match ValidatedEmbeddingRequest::parse(&raw_body) {
        Ok(r) => r,
        Err(e) => return reject_bad_request(&services.metrics, e.message, Some(e.code)),
    };
    let session = match resolve_embedding_session(&state, &services.metrics, &req) {
        Ok(s) => s,
        Err(resp) => return *resp,
    };

    let token_ids = match tokenize_embedding_input(&session, req.input).await {
        Ok(ids) => ids,
        Err((status, code, msg)) => {
            let (code_num, err_type) = if status == StatusCode::BAD_REQUEST {
                (400, "invalid_request_error")
            } else {
                (500, "server_error")
            };
            services.metrics.record_http_rejection(code_num);
            return openai_error_response(status, msg, err_type, Some(code));
        }
    };

    let embed_resp = match session
        .embed(EmbeddingRequest {
            token_ids,
            dimensions: req.dimensions,
        })
        .await
    {
        Ok(resp) => resp,
        Err(InferenceError::InvalidRequest(msg)) => {
            return reject_bad_request(&services.metrics, msg, Some("invalid_request_error"));
        }
        Err(err) => {
            tracing::error!(model = %session.model_id, error = %err, "embedding inference failed");
            services.metrics.record_http_rejection(500);
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Embedding execution failed",
                "server_error",
                Some("embedding_execution_error"),
            );
        }
    };

    let data: Vec<Value> = embed_resp
        .embeddings
        .iter()
        .enumerate()
        .map(|(index, vec)| {
            let embedding = match req.encoding_format {
                EmbeddingEncodingFormat::Float => json!(vec),
                EmbeddingEncodingFormat::Base64 => Value::String(encode_embedding_base64(vec)),
            };
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();

    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": data,
            "model": session.model_id,
            "usage": {
                "prompt_tokens": embed_resp.prompt_tokens,
                "total_tokens": embed_resp.prompt_tokens,
            },
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_embedding_base64(encoded: &str) -> Vec<f32> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    #[test]
    fn base64_embedding_round_trips_exact_ieee754_f32_bits() {
        let src = vec![0.0f32, -1.5, 0.25, std::f32::consts::PI, -0.000_122_070_31];
        let encoded = encode_embedding_base64(&src);
        let decoded = decode_embedding_base64(&encoded);
        assert_eq!(decoded, src);
    }

    #[test]
    fn validated_embedding_request_parses_all_openai_input_variants_and_rejects_invalid() {
        let r1 = ValidatedEmbeddingRequest::parse(br#"{"model":"qwen3-embed","input":"hello"}"#)
            .unwrap();
        assert_eq!(r1.model, "qwen3-embed");
        assert_eq!(r1.encoding_format, EmbeddingEncodingFormat::Float);
        assert_eq!(r1.dimensions, None);
        assert_eq!(
            r1.input,
            ValidatedEmbeddingInput::Texts(vec!["hello".into()])
        );

        let r2 = ValidatedEmbeddingRequest::parse(
            br#"{"model":"qwen3-embed","input":["a","b"],"encoding_format":"base64","dimensions":256}"#,
        )
        .unwrap();
        assert_eq!(r2.encoding_format, EmbeddingEncodingFormat::Base64);
        assert_eq!(r2.dimensions, Some(256));
        assert_eq!(
            r2.input,
            ValidatedEmbeddingInput::Texts(vec!["a".into(), "b".into()])
        );

        let r3 = ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[1,2,3]}"#).unwrap();
        assert_eq!(
            r3.input,
            ValidatedEmbeddingInput::TokenBatches(vec![vec![1, 2, 3]])
        );

        let r4 = ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[[1,2],[3]]}"#).unwrap();
        assert_eq!(
            r4.input,
            ValidatedEmbeddingInput::TokenBatches(vec![vec![1, 2], vec![3]])
        );

        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"","input":"a"}"#).is_err());
        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":""}"#).is_err());
        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[]}"#).is_err());
        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[""]}"#).is_err());
        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[[]]}"#).is_err());
        assert!(ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":[-1]}"#).is_err());
        assert!(
            ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":"a","dimensions":0}"#)
                .is_err()
        );
        assert!(
            ValidatedEmbeddingRequest::parse(br#"{"model":"m","input":"a","dimensions":-4}"#)
                .is_err()
        );
        assert!(ValidatedEmbeddingRequest::parse(
            br#"{"model":"m","input":"a","encoding_format":"hex"}"#
        )
        .is_err());
    }
}
