//! Error types for [`crate::kv`].

use thiserror::Error;

/// Errors returned by KV window validation, L2 radix indexing, and L3 NVMe persistence.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum KvError {
    /// `DraftKvWindow` configuration violates alignment or positivity invariants.
    #[error(
        "invalid DraftKvWindow (sink_tokens={sink_tokens}, window_tokens={window_tokens}): \
         window_tokens must be > 0 and both must be multiples of 64"
    )]
    DraftWindowInvalid {
        /// Configured sink token count.
        sink_tokens: usize,
        /// Configured sliding window token count.
        window_tokens: usize,
    },

    /// `RadixPrefixIndex` requires at least one L2 page.
    #[error("RadixPrefixIndex requires max_l2_pages > 0 (got {0})")]
    RadixInvalidCapacity(usize),

    /// Every L2 page in `RadixPrefixIndex` is pinned so no victim can be evicted.
    #[error("RadixPrefixIndex exhausted: all L2 pages are pinned")]
    RadixAllPagesPinned,

    /// `NvmePrefixStore` requires a non-empty cache directory path.
    #[error("NvmePrefixStore requires non-empty cache_dir")]
    NvmeEmptyCacheDir,

    /// Checkpoint hash is not 32 lowercase hexadecimal characters.
    #[error("invalid 128-bit prefix hex hash: {0:?}")]
    NvmeInvalidHash(String),

    /// Corrupt or unsupported `index.bin` file payload.
    #[error("corrupt NVMe prefix index: {0}")]
    NvmeCorruptIndex(&'static str),

    /// Corrupt or mismatched `.blk` checkpoint block.
    #[error("corrupt NVMe checkpoint blob: {0}")]
    NvmeCorruptBlob(&'static str),

    /// Destination buffer is smaller than the blob payload or aux slice mismatches.
    #[error("NVMe blob buffer size mismatch: {0}")]
    NvmeSizeMismatch(&'static str),

    /// Invalid paged KV layout, slot index, or capacity plan.
    #[error("invalid paged KV plan: {0}")]
    InvalidPlan(&'static str),

    /// Core model configuration error during paged KV setup.
    #[error(transparent)]
    Core(#[from] xedeek_core::CoreError),

    /// Level Zero device allocation or copy failure in paged KV.
    #[error(transparent)]
    L0(#[from] xedeek_l0::L0Error),

    /// Underlying filesystem I/O failure.
    #[error("NVMe I/O error: {0}")]
    Io(#[from] std::io::Error),
}
