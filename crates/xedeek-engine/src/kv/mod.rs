//! Safe Rust KV cache management for XeDeek:
//! - [`DraftKvWindow`]: deterministic sink + sliding-window physical slot mapper.
//! - [`RadixPrefixIndex`]: index-based L2 radix prefix tree with zero key duplication.
//! - [`NvmePrefixStore`]: crash-safe L3 NVMe SSD prefix store with H-GDSF eviction and
//!   lock-free `fsync`/unlink.
//!
//! Enforces `#![forbid(unsafe_code)]`.
//!
//! # Example
//!
//! ```
//! use xedeek_engine::kv::{DraftKvWindow, RadixPrefixIndex, KV_PAGE_TOKENS};
//!
//! let win = DraftKvWindow::default();
//! win.validate().unwrap();
//! assert_eq!(win.physical_slot(4352), 256);
//!
//! let mut l2 = RadixPrefixIndex::new(4).unwrap();
//! let block: [i32; KV_PAGE_TOKENS] = [42; KV_PAGE_TOKENS];
//! let inserted = l2.insert_block(0, &block).unwrap();
//! assert!(inserted.inserted_new);
//! assert_eq!(l2.match_prefix(&block).matched_blocks, 1);
//! ```

pub mod draft_window;
pub mod error;
pub mod nvme;
pub(crate) mod paged;
pub mod radix_l2;

pub use draft_window::{DraftKvWindow, DRAFT_KV_ALIGN_TOKENS};
pub use error::KvError;
pub use nvme::{
    DiskCheckpointMeta, NvmePrefixStore, NvmePrefixStoreConfig, PrefixHash, DIRECT_IO_ALIGN,
};
pub use radix_l2::{
    InsertResult, PrefixBlockKey, RadixMatchResult, RadixPrefixIndex, KV_PAGE_TOKENS,
};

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
    let mut cps = Vec::new();
    for &cp in &[plan.sys_prefix_len, plan.turn_prefix_len, prior_lcp] {
        if cp >= MIN_EXACT_PREFIX_LEN && cp > restored_len && cp < prompt_len {
            cps.push(cp);
        }
    }
    for &cp in &plan.explicit_breakpoints {
        if cp >= MIN_EXACT_PREFIX_LEN && cp > restored_len && cp < prompt_len {
            cps.push(cp);
        }
    }
    cps.sort_unstable();
    cps.dedup();
    cps
}
