//! Error types for [`crate::kv`].

use thiserror::Error;

/// Errors returned by paged KV planning and L2 NVMe persistence.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum KvError {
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
    /// OS primitive error (`O_DIRECT`, `mmap`, `SpinPool`).
    #[error(transparent)]
    Sys(#[from] xedeek_sys::SysError),
    /// GPU device allocation or copy failure in paged KV.
    #[error(transparent)]
    L0(#[from] xedeek_gpu::L0Error),
    /// CPU MoE or DC-Box kernel validation error.
    #[error(transparent)]
    CpuMoe(#[from] xedeek_cpu::CpuMoeError),
    /// Underlying filesystem I/O failure.
    #[error("NVMe I/O error: {0}")]
    Io(#[from] std::io::Error),
}
