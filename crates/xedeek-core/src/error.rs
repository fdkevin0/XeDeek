//! Error types for `xedeek-core`.

use thiserror::Error;

/// Errors returned by configuration validation, quantization layouts, and preset loading.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CoreError {
    /// Model configuration failed an invariant check.
    #[error("invalid ModelConfig: {0}")]
    InvalidConfig(&'static str),

    /// Quantization matrix shape violated alignment or positivity requirements.
    #[error("invalid quantization shape: {0}")]
    InvalidShape(&'static str),

    /// Slice length did not match the expected shape capacity.
    #[error("buffer length mismatch for {what}: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Human-readable buffer name.
        what: &'static str,
        /// Required element count.
        expected: usize,
        /// Actual element count supplied.
        actual: usize,
    },

    /// Unknown KV cache quantization mode string.
    #[error("unknown --kv-quant mode '{0}' (expected q8, q4, or k8v4)")]
    InvalidKvQuantMode(String),

    /// Unknown numeric discriminant for a binary enum.
    #[error("unknown {kind} discriminant: {value}")]
    UnknownDiscriminant {
        /// Enum type name.
        kind: &'static str,
        /// Raw `u32` value.
        value: u32,
    },

    /// Preset JSON validation or lookup error.
    #[error("{0}")]
    Preset(String),

    /// Daemon configuration, model registry, or calibration validation error.
    #[error("invalid configuration: {0}")]
    Validation(String),

    /// Filesystem I/O error while reading or writing preset/calibration files.
    #[error("I/O error for '{path}': {source}")]
    Io {
        /// Target filesystem path.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// JSON parse or serialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
