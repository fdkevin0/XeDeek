//! Error types for `xedeek-hf`.

use thiserror::Error;
use xedeek_core::CoreError;

/// Unified error returned by HuggingFace safetensors inspection, streaming tile repacking,
/// on-the-fly quantization, and optional Hub download routines.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum HfError {
    /// Core config or quantization error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// HTTP request, TLS, or remote download error.
    #[error("HTTP error: {0}")]
    Http(String),

    /// Invalid tensor shape or alignment constraint.
    #[error("invalid shape: {0}")]
    InvalidShape(String),

    /// Unsupported tensor dtype or source weight encoding.
    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),

    /// Non-finite floating-point value or FP16 overflow encountered during streaming pack.
    #[error("non-finite value: {0}")]
    NonFinite(String),

    /// Invalid CLI/API parameter, URL, or checkpoint structure.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Missing expected tensor or file in source checkpoint.
    #[error("missing asset: {0}")]
    MissingAsset(String),
}
