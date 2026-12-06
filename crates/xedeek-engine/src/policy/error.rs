//! Error types for [`crate::policy`].

use thiserror::Error;

/// Errors returned by policy validation, DFlash2 selection, makespan planning,
/// TinyLFU residency tracking, and PLE N-gram table loading.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum PolicyError {
    /// Invalid `--adaptive-k` mode string.
    #[error("invalid adaptive-k mode (expected off|streak|calibrated): {0:?}")]
    InvalidAdaptiveKMode(String),

    /// Invalid configuration or input dimensions.
    #[error("invalid configuration or argument: {0}")]
    InvalidArgument(&'static str),

    /// Index out of bounds for layer, head, or row.
    #[error("index out of range: {0}")]
    OutOfRange(&'static str),

    /// Swap state machine conflict (`begin_swap`/`finish_swap`/`commit_swap`).
    #[error("invalid residency state transition: {0}")]
    InvalidState(&'static str),

    /// PLE N-gram table is not attached or smaller than expected.
    #[error("PLE N-gram table error: {0}")]
    PleTable(&'static str),

    /// Underlying filesystem I/O failure when loading a PLE N-gram table.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
