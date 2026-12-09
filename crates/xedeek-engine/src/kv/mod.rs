//! Safe Rust KV cache management for XeDeek:
//! - [`DraftKvWindow`]: deterministic sink + sliding-window physical slot mapper.
//! - [`NvmePrefixStore`]: crash-safe L2 NVMe SSD prefix store with content-addressed `1 MiB`
//!   `O_DIRECT` + `io_uring` blocks, H-GDSF eviction, linearizable async writes, and lock-free
//!   `fsync`/unlink.
//!
//! Enforces `#![forbid(unsafe_code)]`.
//!
//! # Example
//!
//! ```
//! use xedeek_engine::kv::{DraftKvWindow, KV_PAGE_TOKENS};
//!
//! let win = DraftKvWindow::default();
//! win.validate().unwrap();
//! assert_eq!(win.physical_slot(4352), 256);
//! assert_eq!(KV_PAGE_TOKENS, 64);
//! ```

pub mod draft_window;
pub mod error;
pub mod nvme;
pub(crate) mod paged;

pub use draft_window::{DraftKvWindow, DRAFT_KV_ALIGN_TOKENS};
pub use error::KvError;
pub use nvme::{
    DiskCheckpointMeta, NvmePrefixStore, NvmePrefixStoreConfig, PrefixHash, DIRECT_IO_ALIGN,
};

/// Tokens per paged KV cache page (`64` tokens, aligned with ESIMD attention tiles).
pub const KV_PAGE_TOKENS: usize = 64;

/// Minimum prefix length eligible for checkpointing (`16` tokens for exact/short prefixes).
pub const MIN_EXACT_PREFIX_LEN: usize = 16;

/// Computes checkpoint boundaries inside `(restored_len..prompt_len)` to split prefill cleanly.
#[must_use]
pub fn build_checkpoints(
    prompt_len: usize,
    restored_len: usize,
    prior_lcp: usize,
    plan: &xedeek_runtime::api::PromptCachePlan,
) -> Vec<usize> {
    let mut cps: Vec<usize> = [plan.sys_prefix_len, plan.turn_prefix_len, prior_lcp]
        .into_iter()
        .chain(plan.explicit_breakpoints.iter().copied())
        .filter(|&cp| cp >= MIN_EXACT_PREFIX_LEN && cp > restored_len && cp < prompt_len)
        .collect();
    cps.sort_unstable();
    cps.dedup();
    cps
}
