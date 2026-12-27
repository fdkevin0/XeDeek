//! Unified HorizonKV `DC-Box` dual-channel sparse KV index, pre-I/O deduplication,
//! compacted in-VRAM sparse page-table builder, and 4 KiB-aligned `DirectBlockIo` NVMe cold archive.
//!
//! Supports both GQA (`head_dim = 128 | 256` across `Q8_0`, `Q4_0`, and `K8V4`) and absorbed
//! MLA (`c_KV[512], k_pe[64]`) under `#![forbid(unsafe_code)]`.

pub mod index;
pub mod nvme_cold;
pub mod pre_io;
pub mod working_set;

#[cfg(test)]
mod tests;

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_cpu_moe::dc_box::{
    DC_BOX_BLOCK_TOKENS, DC_BOX_MLA_KV_LORA_DIM, DC_BOX_MLA_K_PE_DIM, DC_BOX_SUB_BOXES_PER_PAGE,
};
use xedeek_cpu_moe::DIRECT_BLOCK_ALIGN;

use crate::kv::paged::kv_page_plane_byte_strides;
use crate::kv::{KvError, KV_PAGE_TOKENS};

pub use index::{select_pages_dual_channel, DcBoxIndex, DcBoxSelectionStats};
pub use nvme_cold::DcBoxColdArchive;
pub use pre_io::{
    ColdBlockKey, ColdBlockRequest, PlannedIoBlock, PreIoReadPlan, ResolvedBlockSource,
};
pub use working_set::{
    expand_and_coalesce_spans, BankId, CoalescedPageRun, CoalescedSpanPlan, L4WorkingSetConfig,
    StaggeredL4WorkingSet, TokenSpan, WorkingSetLayerStats, DEFAULT_L4_EXPAND_AFTER,
    DEFAULT_L4_EXPAND_BEFORE, DEFAULT_L4_LOCAL_WINDOW_TOKENS, DEFAULT_L4_REFRESH_INTERVAL,
    DEFAULT_L4_SINK_TOKENS, MAX_L4_REFRESH_INTERVAL, MIN_L4_REFRESH_INTERVAL,
};

/// Header bytes prepended to each `4096 B`-aligned cold KV page file.
pub const DC_BOX_COLD_HEADER_BYTES: usize = 32;

/// Absorbed MLA `Q8_0_G32` scale groups per token (`512 / 32 = 16`).
pub const DC_BOX_MLA_KV_GROUPS: usize = DC_BOX_MLA_KV_LORA_DIM / 32;

/// Compile-time invariant: each 64-token KV page partitions into 4×16-token `DC-Box` sub-boxes.
const _: () = assert!(DC_BOX_SUB_BOXES_PER_PAGE * DC_BOX_BLOCK_TOKENS == KV_PAGE_TOKENS);

/// Opt-in, threshold-gated configuration for `DC-Box` dual-channel sparse KV page selection.
///
/// Disabled (`Option<DcBoxConfig> = None`) by default so standard/short-context greedy decode
/// executes exact full attention unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcBoxConfig {
    /// Minimum context length in tokens required before sparse page pruning activates.
    pub min_context_tokens: usize,
    /// Number of initial `L0` sink pages (`64` tokens each) always retained.
    pub sink_pages: usize,
    /// Number of most-recent `L1_hot` local window pages (`64` tokens each) always retained.
    pub local_window_pages: usize,
    /// Top-`k` candidate pages retained by exact Upper Bound (`ub`) score.
    pub top_k_ub: usize,
    /// Top-`k` candidate pages retained by Midpoint (`midpoint`) score.
    pub top_k_mid: usize,
}

impl Default for DcBoxConfig {
    fn default() -> Self {
        Self {
            min_context_tokens: 4096,
            sink_pages: 1,
            local_window_pages: 4,
            top_k_ub: 16,
            top_k_mid: 16,
        }
    }
}

impl DcBoxConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<(), KvError> {
        if self.min_context_tokens == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxConfig min_context_tokens must be > 0",
            ));
        }
        if self.local_window_pages == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxConfig local_window_pages must be >= 1 to retain the active tail page",
            ));
        }
        if self.top_k_ub == 0 && self.top_k_mid == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxConfig requires top_k_ub > 0 or top_k_mid > 0",
            ));
        }
        Ok(())
    }

    /// Returns `true` when `total_tokens` crosses `min_context_tokens` and has cold candidate pages.
    #[must_use]
    pub const fn is_active(&self, total_tokens: usize) -> bool {
        if total_tokens < self.min_context_tokens {
            return false;
        }
        let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
        total_pages > self.sink_pages.saturating_add(self.local_window_pages)
    }

    /// Upper bound on pages retained per decode step (`L0 + L1_hot + top_k_ub + top_k_mid`).
    #[must_use]
    pub const fn max_selected_pages(&self) -> usize {
        self.sink_pages
            .saturating_add(self.local_window_pages)
            .saturating_add(self.top_k_ub)
            .saturating_add(self.top_k_mid)
    }
}

/// Cold-block payload geometry for a single 64-token KV page (GQA or absorbed MLA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcBoxPageGeometry {
    /// Paged GQA (`head_dim = 128 | 256`, `kv_quant = Q8_0 | Q4_0 | K8V4`).
    Gqa {
        /// KV quantization mode (`Q8_0`, `Q4_0`, or `K8V4`).
        kv_quant: KvQuantMode,
        /// Number of KV heads per layer.
        num_kv_heads: usize,
        /// Head dimension (`128` or `256`).
        head_dim: usize,
    },
    /// Absorbed MLA (`c_KV[512]` `Q8_0_G32` + `k_pe[64]` FP16, 1 shared KV head per layer).
    MlaAbsorbed,
}

impl DcBoxPageGeometry {
    /// Validates the geometry and returns `(payload_bytes, aligned_disk_bytes)`.
    pub fn validate(&self) -> Result<(usize, usize), KvError> {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => {
                if num_kv_heads == 0 {
                    return Err(KvError::InvalidPlan("GQA num_kv_heads must be > 0"));
                }
                if !matches!(
                    head_dim,
                    64 | KvQ4G32Spec::HEAD_DIM | KvQ4G32Spec::HEAD_DIM_256
                ) {
                    return Err(KvError::InvalidPlan(
                        "GQA DC-Box requires head_dim 64, 128, or 256",
                    ));
                }
                let _ = kv_quant;
            }
            Self::MlaAbsorbed => {}
        }
        let payload = self.payload_bytes();
        let disk = DC_BOX_COLD_HEADER_BYTES
            .checked_add(payload)
            .and_then(|v| v.checked_next_multiple_of(DIRECT_BLOCK_ALIGN))
            .ok_or(KvError::InvalidPlan("DC-Box cold block disk size overflow"))?;
        Ok((payload, disk))
    }

    /// Exact per-plane byte sizes `[k_data, k_scale, v_data, v_scale]` for GQA pages.
    #[must_use]
    pub const fn gqa_plane_bytes(&self) -> Option<[usize; 4]> {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => Some(kv_page_plane_byte_strides(kv_quant, num_kv_heads, head_dim)),
            Self::MlaAbsorbed => None,
        }
    }

    /// Exact per-plane byte sizes `[c_kv_i8, c_kv_sc, k_pe_f16]` for absorbed MLA pages.
    #[must_use]
    pub const fn mla_plane_bytes() -> [usize; 3] {
        [
            KV_PAGE_TOKENS * DC_BOX_MLA_KV_LORA_DIM,
            KV_PAGE_TOKENS * DC_BOX_MLA_KV_GROUPS * 2,
            KV_PAGE_TOKENS * DC_BOX_MLA_K_PE_DIM * 2,
        ]
    }

    /// Total raw payload bytes per 64-token page before header and 4 KiB sector alignment.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => {
                let [kd, ks, vd, vs] = kv_page_plane_byte_strides(kv_quant, num_kv_heads, head_dim);
                kd + ks + vd + vs
            }
            Self::MlaAbsorbed => {
                let [c_i8, c_sc, k_pe] = Self::mla_plane_bytes();
                c_i8 + c_sc + k_pe
            }
        }
    }

    /// Sector-aligned on-disk byte size (`4096 B` multiple) for `DirectBlockIo`.
    #[must_use]
    pub const fn disk_block_bytes(&self) -> usize {
        (DC_BOX_COLD_HEADER_BYTES + self.payload_bytes()).next_multiple_of(DIRECT_BLOCK_ALIGN)
    }

    /// Stable 32-bit geometry tag persisted in cold-page headers for integrity checks.
    #[must_use]
    pub const fn geom_tag(&self) -> u32 {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => {
                let q = kv_quant.index() as u32;
                let h = (num_kv_heads as u32) & 0x0FFF;
                let d = (head_dim as u32) & 0x0FFF;
                (1u32 << 28) | (q << 24) | (h << 12) | d
            }
            Self::MlaAbsorbed => {
                (2u32 << 28)
                    | ((DC_BOX_MLA_KV_LORA_DIM as u32) << 12)
                    | (DC_BOX_MLA_K_PE_DIM as u32)
            }
        }
    }
}

/// Compacted sparse page-table mapping and effective `pos_start` for in-VRAM paged FlashDecoding.
///
/// The full page table and true `pos_start` remain used for RoPE + KV write, while attention reads
/// over `physical_page_table` with `sparse_pos_start` so existing ESIMD paged kernels execute
/// sparse decoding with zero kernel changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactedSparsePageTable {
    /// Selected logical page indices in ascending order, ending with the contiguous active tail.
    pub logical_pages: Vec<usize>,
    /// Physical page IDs matching `logical_pages`.
    pub physical_page_table: Vec<i32>,
    /// Effective `pos_start` for the compacted page table (`prefix_pages * 64 + (pos_start % 64)`).
    pub sparse_pos_start: usize,
}

/// Builds a compacted sparse page table for `[pos_start .. pos_start + m)` from `selected_pages`.
///
/// Guarantees that every page containing `[pos_start .. pos_start + m)` appears contiguously at
/// the end of the compacted table so causal masking over `m` tokens (`1..=8`) remains exact.
pub fn compact_sparse_page_table(
    full_page_table: &[i32],
    selected_pages: &[usize],
    pos_start: usize,
    m: usize,
) -> Result<CompactedSparsePageTable, KvError> {
    if m == 0 {
        return Err(KvError::InvalidPlan(
            "compact_sparse_page_table requires m > 0",
        ));
    }
    let first_active = pos_start / KV_PAGE_TOKENS;
    let last_active = (pos_start + m - 1) / KV_PAGE_TOKENS;
    if last_active >= full_page_table.len() {
        return Err(KvError::InvalidPlan(
            "compact_sparse_page_table active page exceeds full_page_table length",
        ));
    }
    let mut prefix: Vec<usize> = selected_pages
        .iter()
        .copied()
        .filter(|&p| p < first_active)
        .collect();
    prefix.sort_unstable();
    prefix.dedup();

    let tail_count = last_active - first_active + 1;
    let mut logical_pages = Vec::with_capacity(prefix.len() + tail_count);
    logical_pages.extend_from_slice(&prefix);
    logical_pages.extend(first_active..=last_active);

    let physical_page_table = logical_pages
        .iter()
        .map(|&lp| full_page_table[lp])
        .collect();
    let sparse_pos_start = prefix.len() * KV_PAGE_TOKENS + (pos_start % KV_PAGE_TOKENS);

    Ok(CompactedSparsePageTable {
        logical_pages,
        physical_page_table,
        sparse_pos_start,
    })
}
