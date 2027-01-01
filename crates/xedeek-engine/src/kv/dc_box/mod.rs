//! HorizonKV `DC-Box` dual-channel sparse KV indexing, selection, and compacted in-VRAM
//! sparse page-table construction layered on top of [`crate::kv::cold_store::ColdBlockStore`]
//! and [`crate::kv::working_set::SparseWorkingSet`].

#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use xedeek_cpu::dc_box::{
    build_dc_box_f32, score_dc_boxes_batch, score_dc_boxes_mla_batch, DcBoxScores,
    DC_BOX_BLOCK_TOKENS, DC_BOX_SUB_BOXES_PER_PAGE,
};

use crate::kv::{KvError, KV_PAGE_TOKENS};

pub use xedeek_core::DcBoxConfig;

pub use crate::kv::cold_store::{
    ColdBlockKey, ColdBlockRequest, ColdBlockStore as DcBoxColdArchive,
    ColdPageGeometry as DcBoxPageGeometry, ColdStoreStats as DcBoxArchiveStats, DcBoxLayout,
    PlannedIoBlock, PreIoReadPlan, ResolvedBlockSource,
    COLD_BLOCK_HEADER_BYTES as DC_BOX_COLD_HEADER_BYTES,
};
pub use crate::kv::working_set::{
    expand_and_coalesce_spans, BankId, CoalescedPageRun, CoalescedSpanPlan, L4WorkingSetConfig,
    SparseWorkingSet, StaggeredL4WorkingSet, TokenSpan, WorkingSetLayerStats,
    DEFAULT_L4_EXPAND_AFTER, DEFAULT_L4_EXPAND_BEFORE, DEFAULT_L4_LOCAL_WINDOW_TOKENS,
    DEFAULT_L4_REFRESH_INTERVAL, DEFAULT_L4_SINK_TOKENS, MAX_L4_REFRESH_INTERVAL,
    MIN_L4_REFRESH_INTERVAL,
};

/// Compile-time invariant: each 64-token KV page partitions into 4×16-token `DC-Box` sub-boxes.
const _: () = assert!(DC_BOX_SUB_BOXES_PER_PAGE * DC_BOX_BLOCK_TOKENS == KV_PAGE_TOKENS);
const _: () = assert!(xedeek_core::dc_box_config::DC_BOX_PAGE_TOKENS == KV_PAGE_TOKENS);

/// Summary metrics for one `DC-Box` dual-channel page selection step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DcBoxSelectionStats {
    /// Total logical pages present in the sequence.
    pub total_pages: usize,
    /// Number of active pages retained (`L0 ∪ top_k_ub ∪ top_k_mid ∪ L1_hot`).
    pub selected_pages: usize,
    /// Number of cold pages pruned (`total_pages - selected_pages`).
    pub pruned_pages: usize,
}

impl DcBoxSelectionStats {
    /// Computes selection statistics from `total_pages` and `selected_pages`.
    #[must_use]
    pub const fn new(total_pages: usize, selected_pages: usize) -> Self {
        let kept = if selected_pages > total_pages {
            total_pages
        } else {
            selected_pages
        };
        Self {
            total_pages,
            selected_pages: kept,
            pruned_pages: total_pages.saturating_sub(kept),
        }
    }

    /// Fraction of pages pruned in `[0.0, 1.0]` (`0.0` when `total_pages == 0`).
    #[must_use]
    pub fn pruning_ratio(&self) -> f64 {
        if self.total_pages == 0 {
            0.0
        } else {
            (self.pruned_pages as f64) / (self.total_pages as f64)
        }
    }
}

#[derive(Debug, Clone)]
struct BoxPlane {
    dim: usize,
    b_min: Vec<i8>,
    b_max: Vec<i8>,
    b_scales: Vec<u16>,
}

impl BoxPlane {
    fn new(max_pages: usize, dim: usize) -> Self {
        let sub_cap = max_pages * DC_BOX_SUB_BOXES_PER_PAGE;
        Self {
            dim,
            b_min: vec![0; sub_cap * dim],
            b_max: vec![0; sub_cap * dim],
            b_scales: vec![0; sub_cap],
        }
    }

    fn reset(&mut self) {
        self.b_min.fill(0);
        self.b_max.fill(0);
        self.b_scales.fill(0);
    }

    fn slices(&self, num_subs: usize) -> (&[i8], &[i8], &[u16]) {
        let len = num_subs * self.dim;
        (
            &self.b_min[..len],
            &self.b_max[..len],
            &self.b_scales[..num_subs],
        )
    }

    fn write_page_keys(&mut self, page_idx: usize, keys: &[f32], n_tokens: usize) {
        let (dim, sub_base) = (self.dim, page_idx * DC_BOX_SUB_BOXES_PER_PAGE);
        for s in 0..DC_BOX_SUB_BOXES_PER_PAGE {
            let (t0, t1) = (
                s * DC_BOX_BLOCK_TOKENS,
                ((s + 1) * DC_BOX_BLOCK_TOKENS).min(n_tokens),
            );
            let (sub_idx, off) = (sub_base + s, (sub_base + s) * dim);
            let (b_min, b_max) = (
                &mut self.b_min[off..off + dim],
                &mut self.b_max[off..off + dim],
            );
            if t0 >= t1 {
                b_min.fill(0);
                b_max.fill(0);
                self.b_scales[sub_idx] = 0;
            } else {
                self.b_scales[sub_idx] =
                    build_dc_box_f32(&keys[t0 * dim..t1 * dim], dim, b_min, b_max);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum DcBoxStorage {
    Gqa {
        num_kv_heads: usize,
        head_dim: usize,
        planes: Vec<BoxPlane>,
    },
    MlaAbsorbed {
        layout: DcBoxLayout,
        c_planes: Vec<BoxPlane>,
        pe_planes: Vec<BoxPlane>,
    },
}

/// Unified `DC-Box` index packing each `KV_PAGE_TOKENS = 64` page into `4 × 16`-token sub-boxes.
#[derive(Debug, Clone)]
pub struct DcBoxIndex {
    num_layers: usize,
    max_pages: usize,
    storage: DcBoxStorage,
}

impl DcBoxIndex {
    /// Creates a GQA `DC-Box` index for `num_layers × num_kv_heads × max_pages` (`head_dim = 64 | 128 | 256`).
    pub fn new_gqa(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_pages: usize,
    ) -> Result<Self, KvError> {
        if num_layers == 0
            || num_kv_heads == 0
            || max_pages == 0
            || !matches!(head_dim, 64 | 128 | 256)
        {
            return Err(KvError::InvalidPlan(
                "DcBoxIndex::new_gqa requires positive dimensions and head_dim 64, 128, or 256",
            ));
        }
        Ok(Self {
            num_layers,
            max_pages,
            storage: DcBoxStorage::Gqa {
                num_kv_heads,
                head_dim,
                planes: (0..num_layers * num_kv_heads)
                    .map(|_| BoxPlane::new(max_pages, head_dim))
                    .collect(),
            },
        })
    }

    /// Creates an absorbed MLA `DC-Box` index for `num_layers × max_pages` using `layout`.
    pub fn new_mla(
        num_layers: usize,
        max_pages: usize,
        layout: DcBoxLayout,
    ) -> Result<Self, KvError> {
        if num_layers == 0 || max_pages == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxIndex::new_mla requires positive layers and max_pages",
            ));
        }
        layout.validate()?;
        Ok(Self {
            num_layers,
            max_pages,
            storage: DcBoxStorage::MlaAbsorbed {
                layout,
                c_planes: (0..num_layers)
                    .map(|_| BoxPlane::new(max_pages, layout.kv_lora_dim))
                    .collect(),
                pe_planes: (0..num_layers)
                    .map(|_| BoxPlane::new(max_pages, layout.k_pe_dim))
                    .collect(),
            },
        })
    }

    /// Resets all indexed bounding boxes to empty.
    pub fn reset(&mut self) {
        match &mut self.storage {
            DcBoxStorage::Gqa { planes, .. } => planes.iter_mut().for_each(BoxPlane::reset),
            DcBoxStorage::MlaAbsorbed {
                c_planes,
                pe_planes,
                ..
            } => {
                c_planes.iter_mut().for_each(BoxPlane::reset);
                pe_planes.iter_mut().for_each(BoxPlane::reset);
            }
        }
    }

    /// Indexes one 64-token (or partial trailing) GQA page of post-RoPE keys for `(layer, kv_head)`.
    pub fn update_gqa_page(
        &mut self,
        layer: usize,
        kv_head: usize,
        page_idx: usize,
        keys: &[f32],
    ) -> Result<(), KvError> {
        let DcBoxStorage::Gqa {
            num_kv_heads,
            head_dim,
            planes,
        } = &mut self.storage
        else {
            return Err(KvError::InvalidPlan(
                "update_gqa_page called on MLA DC-Box index",
            ));
        };
        if layer >= self.num_layers
            || kv_head >= *num_kv_heads
            || page_idx >= self.max_pages
            || keys.is_empty()
            || !keys.len().is_multiple_of(*head_dim)
            || keys.len() / *head_dim > KV_PAGE_TOKENS
        {
            return Err(KvError::InvalidPlan("invalid DC-Box GQA page update"));
        }
        planes[layer * *num_kv_heads + kv_head].write_page_keys(
            page_idx,
            keys,
            keys.len() / *head_dim,
        );
        Ok(())
    }

    /// Indexes one 64-token (or partial trailing) absorbed MLA page `(c_kv[n, kv_lora_dim], k_pe[n, k_pe_dim])`.
    pub fn update_mla_page(
        &mut self,
        layer: usize,
        page_idx: usize,
        c_kv: &[f32],
        k_pe: &[f32],
    ) -> Result<(), KvError> {
        let DcBoxStorage::MlaAbsorbed {
            layout,
            c_planes,
            pe_planes,
        } = &mut self.storage
        else {
            return Err(KvError::InvalidPlan(
                "update_mla_page called on GQA DC-Box index",
            ));
        };
        let n_tokens = c_kv.len() / layout.kv_lora_dim;
        if layer >= self.num_layers
            || page_idx >= self.max_pages
            || c_kv.is_empty()
            || !c_kv.len().is_multiple_of(layout.kv_lora_dim)
            || !k_pe.len().is_multiple_of(layout.k_pe_dim)
            || n_tokens != k_pe.len() / layout.k_pe_dim
            || n_tokens > KV_PAGE_TOKENS
        {
            return Err(KvError::InvalidPlan("invalid DC-Box MLA page update"));
        }
        c_planes[layer].write_page_keys(page_idx, c_kv, n_tokens);
        pe_planes[layer].write_page_keys(page_idx, k_pe, n_tokens);
        Ok(())
    }

    /// Scores `num_pages` pages for GQA `layer` given query tensor `q_heads` (`[n_q_heads, head_dim]`).
    pub fn score_gqa_pages(
        &self,
        layer: usize,
        q_heads: &[f32],
        num_pages: usize,
    ) -> Result<Vec<DcBoxScores>, KvError> {
        let DcBoxStorage::Gqa {
            num_kv_heads,
            head_dim,
            planes,
        } = &self.storage
        else {
            return Err(KvError::InvalidPlan(
                "score_gqa_pages called on MLA DC-Box index",
            ));
        };
        if layer >= self.num_layers || num_pages > self.max_pages {
            return Err(KvError::InvalidPlan("DC-Box GQA score bounds exceeded"));
        }
        if q_heads.is_empty() || !q_heads.len().is_multiple_of(*head_dim) {
            return Err(KvError::InvalidPlan(
                "DC-Box GQA query length must be a positive multiple of head_dim",
            ));
        }
        let n_q_heads = q_heads.len() / *head_dim;
        if n_q_heads < *num_kv_heads || !n_q_heads.is_multiple_of(*num_kv_heads) {
            return Err(KvError::InvalidPlan(
                "DC-Box GQA n_q_heads must be a positive multiple of num_kv_heads",
            ));
        }
        let gqa_ratio = n_q_heads / *num_kv_heads;
        score_heads_to_pages(num_pages, n_q_heads, |qh, num_subs, sub_scores| {
            let (b_min, b_max, b_scales) =
                planes[layer * *num_kv_heads + qh / gqa_ratio].slices(num_subs);
            score_dc_boxes_batch(
                &q_heads[qh * *head_dim..(qh + 1) * *head_dim],
                b_min,
                b_max,
                b_scales,
                sub_scores,
            )?;
            Ok(())
        })
    }

    /// Scores `num_pages` pages for absorbed MLA `layer` given `q_nope_abs` and `q_pe`.
    pub fn score_mla_pages(
        &self,
        layer: usize,
        q_nope_abs: &[f32],
        q_pe: &[f32],
        num_pages: usize,
    ) -> Result<Vec<DcBoxScores>, KvError> {
        let DcBoxStorage::MlaAbsorbed {
            layout,
            c_planes,
            pe_planes,
        } = &self.storage
        else {
            return Err(KvError::InvalidPlan(
                "score_mla_pages called on GQA DC-Box index",
            ));
        };
        if layer >= self.num_layers || num_pages > self.max_pages {
            return Err(KvError::InvalidPlan("DC-Box MLA score bounds exceeded"));
        }
        if q_nope_abs.is_empty()
            || !q_nope_abs.len().is_multiple_of(layout.kv_lora_dim)
            || !q_pe.len().is_multiple_of(layout.k_pe_dim)
        {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA query dimensions must align with DcBoxLayout",
            ));
        }
        let n_heads = q_nope_abs.len() / layout.kv_lora_dim;
        if n_heads != q_pe.len() / layout.k_pe_dim {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA q_nope_abs and q_pe head counts must match",
            ));
        }
        let (cd, pd) = (layout.kv_lora_dim, layout.k_pe_dim);
        score_heads_to_pages(num_pages, n_heads, |h, num_subs, sub_scores| {
            let (c_min, c_max, c_sc) = c_planes[layer].slices(num_subs);
            let (pe_min, pe_max, pe_sc) = pe_planes[layer].slices(num_subs);
            score_dc_boxes_mla_batch(
                &q_nope_abs[h * cd..(h + 1) * cd],
                &q_pe[h * pd..(h + 1) * pd],
                c_min,
                c_max,
                c_sc,
                pe_min,
                pe_max,
                pe_sc,
                sub_scores,
            )?;
            Ok(())
        })
    }
}

fn score_heads_to_pages(
    num_pages: usize,
    n_heads: usize,
    mut score_head: impl FnMut(usize, usize, &mut [DcBoxScores]) -> Result<(), KvError>,
) -> Result<Vec<DcBoxScores>, KvError> {
    if num_pages == 0 {
        return Ok(Vec::new());
    }
    let neg_inf = DcBoxScores {
        ub: f32::NEG_INFINITY,
        midpoint: f32::NEG_INFINITY,
    };
    let num_subs = num_pages * DC_BOX_SUB_BOXES_PER_PAGE;
    let mut sub_scores = vec![neg_inf; num_subs];
    let mut page_scores = vec![neg_inf; num_pages];
    for h in 0..n_heads {
        score_head(h, num_subs, &mut sub_scores)?;
        for (p, dst) in page_scores.iter_mut().enumerate() {
            for &sc in
                &sub_scores[p * DC_BOX_SUB_BOXES_PER_PAGE..(p + 1) * DC_BOX_SUB_BOXES_PER_PAGE]
            {
                dst.ub = dst.ub.max(sc.ub);
                dst.midpoint = dst.midpoint.max(sc.midpoint);
            }
        }
    }
    Ok(page_scores)
}

fn select_topk_candidates(candidates: &mut [(usize, f32)], k: usize, selected_mask: &mut [bool]) {
    let take = k.min(candidates.len());
    if take == 0 {
        return;
    }
    if take < candidates.len() {
        candidates.select_nth_unstable_by(take - 1, |&a, &b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.cmp(&b.0))
                .then(Ordering::Equal)
        });
    }
    for &(page_idx, _) in &candidates[..take] {
        selected_mask[page_idx] = true;
    }
}

/// Dual-channel `DC-Box` top-k page selection: `L0_sink ∪ top_k_ub ∪ top_k_mid ∪ L1_hot`.
#[must_use]
pub fn select_pages_dual_channel(
    page_scores: &[DcBoxScores],
    total_pages: usize,
    cfg: &DcBoxConfig,
) -> Vec<usize> {
    let n = total_pages.min(page_scores.len());
    if n == 0 {
        return Vec::new();
    }
    let sink_end = cfg.sink_pages.min(n);
    let hot_start = n.saturating_sub(cfg.local_window_pages).max(sink_end);
    if sink_end >= hot_start {
        return (0..n).collect();
    }
    let mut mask = vec![false; n];
    mask[..sink_end].fill(true);
    mask[hot_start..].fill(true);
    let mut by_ub: Vec<_> = (sink_end..hot_start)
        .map(|p| (p, page_scores[p].ub))
        .collect();
    select_topk_candidates(&mut by_ub, cfg.top_k_ub, &mut mask);
    let mut by_mid: Vec<_> = (sink_end..hot_start)
        .map(|p| (p, page_scores[p].midpoint))
        .collect();
    select_topk_candidates(&mut by_mid, cfg.top_k_mid, &mut mask);
    mask.into_iter()
        .enumerate()
        .filter_map(|(idx, keep)| keep.then_some(idx))
        .collect()
}

/// Compacted sparse page-table mapping and effective `pos_start` for in-VRAM paged FlashDecoding.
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
    let (first_active, last_active) = (
        pos_start / KV_PAGE_TOKENS,
        (pos_start + m - 1) / KV_PAGE_TOKENS,
    );
    if last_active >= full_page_table.len() {
        return Err(KvError::InvalidPlan(
            "compact_sparse_page_table active page exceeds full_page_table length",
        ));
    }
    let mut logical_pages: Vec<_> = selected_pages
        .iter()
        .copied()
        .filter(|&p| p < first_active)
        .collect();
    logical_pages.sort_unstable();
    logical_pages.dedup();
    let prefix_len = logical_pages.len();
    logical_pages.extend(first_active..=last_active);
    let physical_page_table = logical_pages
        .iter()
        .map(|&lp| full_page_table[lp])
        .collect();
    Ok(CompactedSparsePageTable {
        logical_pages,
        physical_page_table,
        sparse_pos_start: prefix_len * KV_PAGE_TOKENS + (pos_start % KV_PAGE_TOKENS),
    })
}
