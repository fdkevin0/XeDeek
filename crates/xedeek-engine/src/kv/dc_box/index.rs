//! Unified `DC-Box` 4×16-token sub-box index and dual-channel (`UB ∪ Midpoint`) page selector
//! for GQA (`head_dim = 128 | 256`) and absorbed MLA (`c_KV[512], k_pe[64]`).

use std::cmp::Ordering;

use xedeek_cpu_moe::dc_box::{
    build_dc_box_f32, score_dc_boxes_batch, score_dc_boxes_mla_batch, DcBoxScores,
    DC_BOX_BLOCK_TOKENS, DC_BOX_MLA_KV_LORA_DIM, DC_BOX_MLA_K_PE_DIM, DC_BOX_SUB_BOXES_PER_PAGE,
};

use crate::kv::{KvError, KV_PAGE_TOKENS};

use super::DcBoxConfig;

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

/// Flat SoA storage for one bounding-box plane (`num_pages * 4` sub-boxes × `dim`).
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
            b_min: vec![0i8; sub_cap * dim],
            b_max: vec![0i8; sub_cap * dim],
            b_scales: vec![0u16; sub_cap],
        }
    }

    fn reset(&mut self) {
        self.b_min.fill(0);
        self.b_max.fill(0);
        self.b_scales.fill(0);
    }

    fn slices(&self, num_subs: usize) -> (&[i8], &[i8], &[u16]) {
        let vec_len = num_subs * self.dim;
        (
            &self.b_min[..vec_len],
            &self.b_max[..vec_len],
            &self.b_scales[..num_subs],
        )
    }

    fn write_page_keys(&mut self, page_idx: usize, keys: &[f32], n_tokens: usize) {
        let dim = self.dim;
        let sub_base = page_idx * DC_BOX_SUB_BOXES_PER_PAGE;
        for s in 0..DC_BOX_SUB_BOXES_PER_PAGE {
            let tok_begin = s * DC_BOX_BLOCK_TOKENS;
            let tok_end = (tok_begin + DC_BOX_BLOCK_TOKENS).min(n_tokens);
            let sub_idx = sub_base + s;
            let off = sub_idx * dim;
            let b_min = &mut self.b_min[off..off + dim];
            let b_max = &mut self.b_max[off..off + dim];
            if tok_begin >= tok_end {
                b_min.fill(0);
                b_max.fill(0);
                self.b_scales[sub_idx] = 0;
            } else {
                let slice = &keys[tok_begin * dim..tok_end * dim];
                self.b_scales[sub_idx] = build_dc_box_f32(slice, dim, b_min, b_max);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum DcBoxStorage {
    /// `[layer * num_kv_heads + kv_head]` bounding-box planes of width `head_dim`.
    Gqa {
        num_kv_heads: usize,
        head_dim: usize,
        planes: Vec<BoxPlane>,
    },
    /// `[layer]` pairs of `(c_KV[512], k_pe[64])` bounding-box planes.
    MlaAbsorbed {
        c_planes: Vec<BoxPlane>,
        pe_planes: Vec<BoxPlane>,
    },
}

/// Unified `DC-Box` index packing each `KV_PAGE_TOKENS = 64` page into `4 × 16`-token sub-boxes.
///
/// Uses `xedeek_cpu_moe::dc_box` SIMD kernels for conservative box construction (0% UB
/// underestimation) and dual-channel (`ub`, `midpoint`) scoring.
#[derive(Debug, Clone)]
pub struct DcBoxIndex {
    num_layers: usize,
    max_pages: usize,
    indexed_pages: Vec<usize>,
    storage: DcBoxStorage,
}

impl DcBoxIndex {
    /// Creates a GQA `DC-Box` index for `num_layers × num_kv_heads × max_pages` (`head_dim = 128 | 256`).
    pub fn new_gqa(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_pages: usize,
    ) -> Result<Self, KvError> {
        if num_layers == 0 || num_kv_heads == 0 || max_pages == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxIndex::new_gqa requires positive layers, kv_heads, and max_pages",
            ));
        }
        if !matches!(head_dim, 64 | 128 | 256) {
            return Err(KvError::InvalidPlan(
                "DcBoxIndex::new_gqa requires head_dim == 64, 128, or 256",
            ));
        }
        let planes = (0..num_layers * num_kv_heads)
            .map(|_| BoxPlane::new(max_pages, head_dim))
            .collect();
        Ok(Self {
            num_layers,
            max_pages,
            indexed_pages: vec![0; num_layers],
            storage: DcBoxStorage::Gqa {
                num_kv_heads,
                head_dim,
                planes,
            },
        })
    }

    /// Creates an absorbed MLA `DC-Box` index for `num_layers × max_pages` (`c_KV[512]`, `k_pe[64]`).
    pub fn new_mla(num_layers: usize, max_pages: usize) -> Result<Self, KvError> {
        if num_layers == 0 || max_pages == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxIndex::new_mla requires positive layers and max_pages",
            ));
        }
        let c_planes = (0..num_layers)
            .map(|_| BoxPlane::new(max_pages, DC_BOX_MLA_KV_LORA_DIM))
            .collect();
        let pe_planes = (0..num_layers)
            .map(|_| BoxPlane::new(max_pages, DC_BOX_MLA_K_PE_DIM))
            .collect();
        Ok(Self {
            num_layers,
            max_pages,
            indexed_pages: vec![0; num_layers],
            storage: DcBoxStorage::MlaAbsorbed {
                c_planes,
                pe_planes,
            },
        })
    }

    /// Number of indexed KV layers.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Maximum logical pages supported per layer.
    #[must_use]
    pub const fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Number of logical pages currently populated for `layer`.
    #[must_use]
    pub fn indexed_pages(&self, layer: usize) -> usize {
        self.indexed_pages.get(layer).copied().unwrap_or(0)
    }

    /// Resets all indexed bounding boxes to empty.
    pub fn reset(&mut self) {
        self.indexed_pages.fill(0);
        match &mut self.storage {
            DcBoxStorage::Gqa { planes, .. } => {
                for p in planes {
                    p.reset();
                }
            }
            DcBoxStorage::MlaAbsorbed {
                c_planes,
                pe_planes,
            } => {
                for (c, pe) in c_planes.iter_mut().zip(pe_planes.iter_mut()) {
                    c.reset();
                    pe.reset();
                }
            }
        }
    }

    /// Truncates indexed page count to `valid_tokens` (e.g., on speculative rollback).
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        let keep = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        for cnt in &mut self.indexed_pages {
            *cnt = (*cnt).min(keep);
        }
    }

    /// Indexes one 64-token (or partial trailing) GQA page of post-RoPE keys for `(layer, kv_head)`.
    ///
    /// `keys` has row-major shape `[n_tokens, head_dim]` with `1 <= n_tokens <= 64`.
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
        if layer >= self.num_layers || kv_head >= *num_kv_heads || page_idx >= self.max_pages {
            return Err(KvError::InvalidPlan("DC-Box GQA page index out of bounds"));
        }
        if keys.is_empty() || !keys.len().is_multiple_of(*head_dim) {
            return Err(KvError::InvalidPlan(
                "DC-Box GQA keys length must be a positive multiple of head_dim",
            ));
        }
        let n_tokens = keys.len() / *head_dim;
        if n_tokens > KV_PAGE_TOKENS {
            return Err(KvError::InvalidPlan(
                "DC-Box page update exceeds KV_PAGE_TOKENS (64)",
            ));
        }
        planes[layer * *num_kv_heads + kv_head].write_page_keys(page_idx, keys, n_tokens);
        self.indexed_pages[layer] = self.indexed_pages[layer].max(page_idx + 1);
        Ok(())
    }

    /// Indexes one 64-token (or partial trailing) absorbed MLA page `(c_kv[n, 512], k_pe[n, 64])`.
    pub fn update_mla_page(
        &mut self,
        layer: usize,
        page_idx: usize,
        c_kv: &[f32],
        k_pe: &[f32],
    ) -> Result<(), KvError> {
        let DcBoxStorage::MlaAbsorbed {
            c_planes,
            pe_planes,
        } = &mut self.storage
        else {
            return Err(KvError::InvalidPlan(
                "update_mla_page called on GQA DC-Box index",
            ));
        };
        if layer >= self.num_layers || page_idx >= self.max_pages {
            return Err(KvError::InvalidPlan("DC-Box MLA page index out of bounds"));
        }
        if c_kv.is_empty()
            || !c_kv.len().is_multiple_of(DC_BOX_MLA_KV_LORA_DIM)
            || !k_pe.len().is_multiple_of(DC_BOX_MLA_K_PE_DIM)
        {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA keys length must align with (512, 64)",
            ));
        }
        let n_tokens = c_kv.len() / DC_BOX_MLA_KV_LORA_DIM;
        if n_tokens != k_pe.len() / DC_BOX_MLA_K_PE_DIM || n_tokens > KV_PAGE_TOKENS {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA c_kv/k_pe token count mismatch or exceeds 64",
            ));
        }
        c_planes[layer].write_page_keys(page_idx, c_kv, n_tokens);
        pe_planes[layer].write_page_keys(page_idx, k_pe, n_tokens);
        self.indexed_pages[layer] = self.indexed_pages[layer].max(page_idx + 1);
        Ok(())
    }

    /// Scores `num_pages` pages for GQA `layer` given query tensor `q_heads` (`[n_q_heads, head_dim]`).
    ///
    /// Aggregates sub-box scores to page scores by taking the element-wise maximum across the 4
    /// sub-boxes and across all GQA query heads so the page-level `ub` never underestimates any
    /// key token in the page for any head.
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
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        let gqa_ratio = n_q_heads / *num_kv_heads;
        let num_subs = num_pages * DC_BOX_SUB_BOXES_PER_PAGE;
        let mut sub_scores = vec![
            DcBoxScores {
                ub: f32::NEG_INFINITY,
                midpoint: f32::NEG_INFINITY,
            };
            num_subs
        ];
        let mut page_scores = vec![
            DcBoxScores {
                ub: f32::NEG_INFINITY,
                midpoint: f32::NEG_INFINITY,
            };
            num_pages
        ];
        for qh in 0..n_q_heads {
            let kvh = qh / gqa_ratio;
            let (b_min, b_max, b_scales) = planes[layer * *num_kv_heads + kvh].slices(num_subs);
            let q = &q_heads[qh * *head_dim..(qh + 1) * *head_dim];
            score_dc_boxes_batch(q, b_min, b_max, b_scales, &mut sub_scores)?;
            reduce_sub_scores_max(&sub_scores, &mut page_scores);
        }
        Ok(page_scores)
    }

    /// Scores `num_pages` pages for absorbed MLA `layer` given `q_nope_abs` (`[n_heads, 512]`)
    /// and `q_pe` (`[n_heads, 64]`).
    pub fn score_mla_pages(
        &self,
        layer: usize,
        q_nope_abs: &[f32],
        q_pe: &[f32],
        num_pages: usize,
    ) -> Result<Vec<DcBoxScores>, KvError> {
        let DcBoxStorage::MlaAbsorbed {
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
            || !q_nope_abs.len().is_multiple_of(DC_BOX_MLA_KV_LORA_DIM)
            || !q_pe.len().is_multiple_of(DC_BOX_MLA_K_PE_DIM)
        {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA query dimensions must align with (512, 64)",
            ));
        }
        let n_heads = q_nope_abs.len() / DC_BOX_MLA_KV_LORA_DIM;
        if n_heads != q_pe.len() / DC_BOX_MLA_K_PE_DIM {
            return Err(KvError::InvalidPlan(
                "DC-Box MLA q_nope_abs and q_pe head counts must match",
            ));
        }
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        let num_subs = num_pages * DC_BOX_SUB_BOXES_PER_PAGE;
        let mut sub_scores = vec![
            DcBoxScores {
                ub: f32::NEG_INFINITY,
                midpoint: f32::NEG_INFINITY,
            };
            num_subs
        ];
        let mut page_scores = vec![
            DcBoxScores {
                ub: f32::NEG_INFINITY,
                midpoint: f32::NEG_INFINITY,
            };
            num_pages
        ];
        let (c_min, c_max, c_sc) = c_planes[layer].slices(num_subs);
        let (pe_min, pe_max, pe_sc) = pe_planes[layer].slices(num_subs);
        for h in 0..n_heads {
            let qn = &q_nope_abs[h * DC_BOX_MLA_KV_LORA_DIM..(h + 1) * DC_BOX_MLA_KV_LORA_DIM];
            let qp = &q_pe[h * DC_BOX_MLA_K_PE_DIM..(h + 1) * DC_BOX_MLA_K_PE_DIM];
            score_dc_boxes_mla_batch(
                qn,
                qp,
                c_min,
                c_max,
                c_sc,
                pe_min,
                pe_max,
                pe_sc,
                &mut sub_scores,
            )?;
            reduce_sub_scores_max(&sub_scores, &mut page_scores);
        }
        Ok(page_scores)
    }
}

fn reduce_sub_scores_max(sub_scores: &[DcBoxScores], page_scores: &mut [DcBoxScores]) {
    for (p, dst) in page_scores.iter_mut().enumerate() {
        let base = p * DC_BOX_SUB_BOXES_PER_PAGE;
        for s in 0..DC_BOX_SUB_BOXES_PER_PAGE {
            let sc = sub_scores[base + s];
            if sc.ub > dst.ub {
                dst.ub = sc.ub;
            }
            if sc.midpoint > dst.midpoint {
                dst.midpoint = sc.midpoint;
            }
        }
    }
}

fn cmp_score_desc(a: (usize, f32), b: (usize, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn select_topk_candidates(candidates: &mut [(usize, f32)], k: usize, selected_mask: &mut [bool]) {
    if k == 0 || candidates.is_empty() {
        return;
    }
    let take = k.min(candidates.len());
    if take < candidates.len() {
        candidates.select_nth_unstable_by(take - 1, |&a, &b| cmp_score_desc(a, b));
    }
    for &(page_idx, _) in &candidates[..take] {
        selected_mask[page_idx] = true;
    }
}

/// Dual-channel `DC-Box` top-k page selection: `L0_sink ∪ top_k_ub ∪ top_k_mid ∪ L1_hot`.
///
/// Returns sorted, deduplicated logical page indices in `0..total_pages`.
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
    for flag in &mut mask[..sink_end] {
        *flag = true;
    }
    for flag in &mut mask[hot_start..] {
        *flag = true;
    }

    let cand_range = sink_end..hot_start;
    let mut by_ub: Vec<(usize, f32)> = cand_range.clone().map(|p| (p, page_scores[p].ub)).collect();
    select_topk_candidates(&mut by_ub, cfg.top_k_ub, &mut mask);

    let mut by_mid: Vec<(usize, f32)> = cand_range.map(|p| (p, page_scores[p].midpoint)).collect();
    select_topk_candidates(&mut by_mid, cfg.top_k_mid, &mut mask);

    mask.into_iter()
        .enumerate()
        .filter_map(|(idx, keep)| keep.then_some(idx))
        .collect()
}
