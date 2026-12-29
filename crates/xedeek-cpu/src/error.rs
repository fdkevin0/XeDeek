//! Error types for `xedeek-cpu`.

use thiserror::Error;
use xedeek_core::CoreError;
use xedeek_sys::SysError;

/// Errors returned by `xedeek-cpu` shape validation and SIMD execution paths.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CpuMoeError {
    /// Underlying OS I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// OS primitive error from `xedeek-sys` (`SpinPool`, `mmap`, `O_DIRECT`).
    #[error(transparent)]
    Sys(#[from] SysError),

    /// Core layout/shape validation error from `xedeek-core`.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Invalid tensor or MoE geometry.
    #[error("invalid MoE shape: {0}")]
    InvalidShape(&'static str),

    /// Invalid runtime argument (e.g. `num_tokens > 8` in speculative batch).
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),

    /// Slice or buffer length mismatch.
    #[error("buffer length mismatch for {what}: expected at least {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Human-readable buffer identifier.
        what: &'static str,
        /// Minimum required element count.
        expected: usize,
        /// Actual provided element count.
        actual: usize,
    },
}
