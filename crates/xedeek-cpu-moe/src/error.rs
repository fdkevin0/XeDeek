//! Error types for `xedeek-cpu-moe`.

use thiserror::Error;
use xedeek_core::CoreError;

/// Errors returned by `xedeek-cpu-moe` mmap, shape validation, and execution paths.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum CpuMoeError {
    /// Underlying OS I/O or mmap error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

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

    /// Byte range `[offset, offset + len)` exceeds mapped file size.
    #[error("mmap slice out of bounds: offset={offset}, len={len}, file_len={file_len}")]
    MmapOutOfBounds {
        /// Requested byte offset.
        offset: usize,
        /// Requested byte length.
        len: usize,
        /// Total mapped file length in bytes.
        file_len: usize,
    },

    /// Byte offset or base address does not satisfy target element alignment.
    #[error("mmap slice misaligned: offset={offset}, required_align={align}")]
    MmapMisaligned {
        /// Requested byte offset.
        offset: usize,
        /// Required alignment in bytes.
        align: usize,
    },
}
