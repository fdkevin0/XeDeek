//! Safe Rust KV cache management for XeDeek:
//! - [`NvmePrefixStore`]: L2 NVMe prefix cache with content-addressed `1 MiB`
//!   `O_DIRECT` + `io_uring` blocks and H-GDSF eviction. The index is synced before
//!   reclamation. Blocks are rebuildable and checked on restore.
//!
//! Enforces `#![forbid(unsafe_code)]`.
//!
//! # Example
//!
//! ```
//! use xedeek_engine::kv::{build_checkpoints, KV_PAGE_TOKENS};
//! use xedeek_runtime::api::PromptCachePlan;
//!
//! let plan = PromptCachePlan { sys_prefix_len: 64, ..Default::default() };
//! assert_eq!(build_checkpoints(256, 0, 128, &plan), vec![64, 128]);
//! assert_eq!(KV_PAGE_TOKENS, 64);
//! ```

pub mod error;
pub mod nvme;
pub(crate) mod nvme_cache;
pub(crate) mod paged;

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
