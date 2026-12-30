//! Error types for `xedeek-model-io`.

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

    /// Unsupported exotic GGML block quantization format (e.g. `IQ1_S`, `TQ1_0`, `TQ2_0`, `Q8_1`, `Q8_K`).
    #[error(
        "unsupported GGML tensor type {ggml_type} for tensor `{tensor}` \
         (supported: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, Q3_K, IQ3_XXS, IQ3_S, Q2_K, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M)"
    )]
    UnsupportedGgmlType {
        /// Tensor name in the GGUF container.
        tensor: String,
        /// GGML type name.
        ggml_type: String,
    },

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
