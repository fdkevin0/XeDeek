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

use std::path::Path;

pub(crate) mod cold_pool;
pub mod cold_store;
pub mod cpu_flash;
pub mod dc_box;
pub mod error;
pub mod mflashkv;
pub mod nvme;
pub(crate) mod nvme_cache;
pub(crate) mod paged;
pub(crate) mod tiered;
pub mod working_set;

pub use cold_store::{
    ColdBlockKey, ColdBlockRequest, ColdBlockStore, ColdPageGeometry, ColdStoreStats, DcBoxLayout,
    PlannedIoBlock, PreIoReadPlan, ResolvedBlockSource, COLD_BLOCK_HEADER_BYTES,
};
pub use cpu_flash::{
    eval_cold_block_store_attention, merge_hot_and_cold_attention, ColdKvFlashResult,
    HostPagedKvLayer, KvPageSelection, PagedKvPagesView,
};
pub use dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, CompactedSparsePageTable,
    DcBoxColdArchive, DcBoxConfig, DcBoxIndex, DcBoxPageGeometry, DcBoxSelectionStats,
};
pub use error::KvError;
pub use mflashkv::{MFlashKvOverlay, MFlashKvOverlayLayer, MFLASHKV_LOOKAHEAD_LAYERS};
pub use nvme::{
    ColdBoxDirectory, ColdExtentPayload, DiskCheckpointMeta, MountedCheckpointGuard,
    NvmePrefixStore, NvmePrefixStoreConfig, PoolBlockKind, PrefixHash, DIRECT_IO_ALIGN,
};
pub use paged::{CowPageCopy, KvPagePool, MultiSlotPagePool, PagePoolStats};
pub use working_set::{
    expand_and_coalesce_spans, gather_host_kv_tokens, BankId, CoalescedPageRun, CoalescedSpanPlan,
    HostSparseKvSlotCache, L4WorkingSetConfig, SparseSlotCacheStats, SparseWorkingSet,
    StaggeredL4WorkingSet, TokenSpan, WorkingSetLayerStats,
};

/// Tokens per paged KV cache page (`64` tokens, aligned with ESIMD attention tiles).
pub const KV_PAGE_TOKENS: usize = 64;

/// Maximum tokens per fused speculative verification / `PageTail` decode tile (`4`).
pub(crate) const MAX_FUSED_VERIFY_M: usize = 4;

/// Minimum prefix length eligible for checkpointing (`16` tokens for exact/short prefixes).
pub const MIN_EXACT_PREFIX_LEN: usize = 16;

/// Validates that a writable NVMe spill directory is configured for `--zero-host-kv` mode.
pub(crate) fn validate_zero_host_spill_dir(spill_dir: Option<&Path>) -> Result<&Path, KvError> {
    let dir = spill_dir.ok_or(KvError::InvalidPlan(
        "zero_host_kv requires a writable NVMe spill directory",
    ))?;
    if dir.as_os_str().is_empty() {
        return Err(KvError::InvalidPlan(
            "zero_host_kv requires a non-empty NVMe spill directory",
        ));
    }
    if dir.exists() && !dir.is_dir() {
        return Err(KvError::InvalidPlan(
            "zero_host_kv spill path is not a directory",
        ));
    }
    Ok(dir)
}

/// Prefill chunking and tail-parity plan shared by prefix caching and GPU prefill runners.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillPlan {
    Chunked(usize),
    /// Use decode reductions in the unfinished KV page, including after a cache hit.
    PageTail,
}

impl PrefillPlan {
    /// Chunk size in tokens (`512 = 8 * KV_PAGE_TOKENS`, matching `PREFILL_CHUNK_M`, for `PageTail`).
    pub(crate) const fn chunk_size(self) -> usize {
        match self {
            Self::Chunked(n) => n,
            Self::PageTail => 8 * KV_PAGE_TOKENS,
        }
    }

    pub(crate) fn is_target_tile(self, m: usize) -> bool {
        self == Self::PageTail && m <= MAX_FUSED_VERIFY_M
    }

    pub(crate) const fn wide_end(self, len: usize) -> Option<usize> {
        match self {
            Self::PageTail => Some(len / KV_PAGE_TOKENS * KV_PAGE_TOKENS),
            Self::Chunked(_) => None,
        }
    }

    const fn last_chunk_boundary(self, len: usize) -> usize {
        len - len % self.chunk_size()
    }

    // Earlier pages are rounded by wide kernels. Only a whole chunk can be
    // restored before the final page without changing its reduction widths.
    pub(crate) const fn checkpoint(self, len: usize, total: usize) -> usize {
        match self.wide_end(total) {
            Some(end) if len < end => self.last_chunk_boundary(len),
            _ => len,
        }
    }

    pub(crate) fn accepts_resident(self, prompt: usize, stored: usize, total: usize) -> bool {
        self.wide_end(prompt) == self.wide_end(total)
            || (stored == prompt && self.checkpoint(stored, total) == stored)
    }

    pub(crate) fn checkpoints(
        self,
        total: usize,
        restored: usize,
        prior_lcp: usize,
        plan: &xedeek_runtime::api::PromptCachePlan,
        allow_nvme: bool,
    ) -> Vec<usize> {
        let mut cuts = build_checkpoints(total, restored, prior_lcp, plan);
        if self == Self::PageTail {
            for len in &mut cuts {
                *len = self.checkpoint(*len, total);
            }
            // A first turn has no LCP hint. Its exact snapshot stops being
            // reusable once the next turn crosses the open page.
            let boundary = self.last_chunk_boundary(total);
            if allow_nvme && boundary > restored && boundary < total {
                let at = cuts.partition_point(|&len| len < boundary);
                cuts.insert(at, boundary);
            }
            cuts.retain(|&len| len > restored);
            cuts.dedup();
        }
        cuts
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_runtime::api::PromptCachePlan;

    #[test]
    fn prefill_hints_keep_complete_chunks_and_cuts_in_the_open_page() {
        let hints = PromptCachePlan {
            sys_prefix_len: 96,
            turn_prefix_len: 512,
            explicit_breakpoints: vec![600, 640, 672],
            ..Default::default()
        };
        let plan = PrefillPlan::PageTail;
        assert_eq!(plan.checkpoints(674, 0, 592, &hints, true), [512, 640, 672]);
        assert_eq!(plan.checkpoints(674, 512, 592, &hints, true), [640, 672]);
        assert_eq!(plan.checkpoints(27, 0, 26, &hints, true), [26]);
        assert_eq!(
            PrefillPlan::Chunked(512).checkpoints(674, 0, 592, &hints, true),
            [96, 512, 592, 600, 640, 672]
        );
    }

    #[test]
    fn first_turn_without_hints_keeps_a_reusable_chunk() {
        let hints = PromptCachePlan {
            allow_nvme_spill: true,
            ..Default::default()
        };
        let plan = PrefillPlan::PageTail;
        let none: [usize; 0] = [];
        assert_eq!(plan.checkpoints(6863, 0, 0, &hints, true), [6656]);
        assert_eq!(plan.checkpoints(6863, 0, 0, &hints, false), none);
        assert_eq!(plan.checkpoints(6656, 0, 0, &hints, true), none);
        assert_eq!(plan.checkpoints(6863, 6656, 0, &hints, true), none);
        // Fast mode (`Chunked`) never injects an extra unaligned-prompt boundary snapshot.
        assert_eq!(
            PrefillPlan::Chunked(512).checkpoints(6863, 0, 0, &hints, true),
            none
        );
    }

    #[test]
    fn decoded_suffix_must_not_cross_a_wide_prefill_boundary() {
        let strict = PrefillPlan::PageTail;
        assert!(strict.accepts_resident(23, 24, 50));
        assert!(!strict.accepts_resident(63, 64, 64));
        assert!(!strict.accepts_resident(448, 512, 674));
        assert!(strict.accepts_resident(512, 512, 674));
        assert!(strict.accepts_resident(640, 652, 674));
        assert!(!strict.accepts_resident(600, 600, 674));

        let fast = PrefillPlan::Chunked(512);
        assert!(fast.accepts_resident(63, 64, 64));
        assert!(fast.accepts_resident(448, 512, 674));
        assert!(fast.accepts_resident(600, 600, 674));
    }
}
