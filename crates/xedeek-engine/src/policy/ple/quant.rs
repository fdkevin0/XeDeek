//! Configuration, W4A16 row pack/dequant, and grouped RMSNorm for PLE N-gram tables.

use crate::policy::error::PolicyError;
use half::f16;

/// Number of LRU ways per cache set in [`PleNgramReader`](super::PleNgramReader).
pub const PLE_CACHE_WAYS: usize = 8;

/// Configuration for [`PleNgramReader`](super::PleNgramReader).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleNgramConfig {
    /// Maximum N-gram order (`3` -> bigrams + trigrams).
    pub ngram_size: u32,
    /// Number of hash heads per N-gram order (`8` -> `16` total heads).
    pub heads_per_ngram: u32,
    /// Embedding dimension per head (even, positive).
    pub row_dim: u32,
    /// W4A16 scale group size (must divide `row_dim`).
    pub group_size: u32,
    /// Rows per head table.
    pub num_rows_per_head: u64,
    /// Number of 8-way cache sets (power of two).
    pub cache_sets: u32,
    /// SplitMix64 seed for N-gram hashing.
    pub hash_seed: u64,
}

impl Default for PleNgramConfig {
    fn default() -> Self {
        Self {
            ngram_size: 3,
            heads_per_ngram: 8,
            row_dim: 160,
            group_size: 160,
            num_rows_per_head: 20_000_096,
            cache_sets: 256,
            hash_seed: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

impl PleNgramConfig {
    /// Number of N-gram orders (`ngram_size - 1` when `>= 2`).
    #[must_use]
    pub const fn num_ngram_orders(&self) -> u32 {
        self.ngram_size.saturating_sub(1)
    }

    /// Total N-gram heads per token (`num_ngram_orders * heads_per_ngram`).
    #[must_use]
    pub const fn total_heads(&self) -> u32 {
        self.num_ngram_orders() * self.heads_per_ngram
    }

    /// Scale groups per row (`row_dim / group_size`).
    #[must_use]
    pub const fn num_groups(&self) -> u32 {
        match self.row_dim.checked_div(self.group_size) {
            Some(g) => g,
            None => 0,
        }
    }

    /// Packed byte size of one W4A16 PLE row (`row_dim / 2 + num_groups * 2`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.row_dim as usize / 2) + (self.num_groups() as usize) * 2
    }

    /// Total expected table byte size across all heads and rows.
    #[must_use]
    pub const fn total_table_bytes(&self) -> Option<usize> {
        let heads = self.total_heads() as usize;
        let rows = self.num_rows_per_head as usize;
        match heads.checked_mul(rows) {
            Some(total_rows) => total_rows.checked_mul(self.row_bytes()),
            None => None,
        }
    }

    /// Validates invariants required by [`PleNgramReader`](super::PleNgramReader).
    pub fn validate(&self) -> Result<usize, PolicyError> {
        if self.ngram_size < 2
            || self.ngram_size > 3
            || self.heads_per_ngram == 0
            || self.row_dim == 0
            || !self.row_dim.is_multiple_of(2)
            || self.group_size == 0
            || !self.group_size.is_multiple_of(2)
            || !self.row_dim.is_multiple_of(self.group_size)
            || self.num_rows_per_head == 0
            || self.cache_sets == 0
            || !self.cache_sets.is_power_of_two()
        {
            return Err(PolicyError::InvalidArgument("invalid PleNgramConfig"));
        }
        self.total_table_bytes().ok_or(PolicyError::InvalidArgument(
            "PleNgramConfig table byte overflow",
        ))
    }
}

/// Hit/miss counters for [`PleNgramReader`](super::PleNgramReader).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleCacheStats {
    /// Total row fetches.
    pub lookups: u64,
    /// Cache hits.
    pub cache_hits: u64,
    /// Cache misses requiring W4A16 dequantization.
    pub cache_misses: u64,
}

impl PleCacheStats {
    /// Cache hit rate in `[0.0, 1.0]`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.lookups > 0 {
            (self.cache_hits as f64) / (self.lookups as f64)
        } else {
            0.0
        }
    }
}

/// Packs one FP32 row into symmetric W4A16 nibbles + FP16 group scales.
pub fn pack_ple_w4a16_row(
    src: &[f32],
    dst: &mut [u8],
    row_dim: u32,
    group_size: u32,
) -> Result<(), PolicyError> {
    if row_dim == 0
        || !row_dim.is_multiple_of(2)
        || group_size == 0
        || !group_size.is_multiple_of(2)
        || !row_dim.is_multiple_of(group_size)
    {
        return Err(PolicyError::InvalidArgument(
            "pack_ple_w4a16_row: invalid row_dim or group_size",
        ));
    }
    let dim = row_dim as usize;
    let gs = group_size as usize;
    let num_groups = dim / gs;
    let needed_dst = dim / 2 + num_groups * 2;
    if src.len() < dim || dst.len() < needed_dst {
        return Err(PolicyError::InvalidArgument(
            "pack_ple_w4a16_row: slice shorter than expected",
        ));
    }
    let (nibble_dst, scale_dst) = dst.split_at_mut(dim / 2);

    for g in 0..num_groups {
        let grp = &src[g * gs..(g + 1) * gs];
        let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale_f32 = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
        let scale_h = f16::from_f32(scale_f32);
        let quant_scale = scale_h.to_f32();
        let inv_scale = if quant_scale > 0.0 {
            1.0 / quant_scale
        } else {
            0.0
        };
        scale_dst[g * 2..(g + 1) * 2].copy_from_slice(&scale_h.to_bits().to_le_bytes());

        for i in (0..gs).step_by(2) {
            let q0 = ((grp[i] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
            let q1 = ((grp[i + 1] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
            let u0 = (q0 + 8) as u8;
            let u1 = (q1 + 8) as u8;
            let byte_idx = usize::midpoint(g * gs, i);
            nibble_dst[byte_idx] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
        }
    }
    Ok(())
}

/// Dequantizes one symmetric W4A16 PLE row into `dst`.
pub fn dequantize_ple_w4a16_row(
    src: &[u8],
    dst: &mut [f32],
    row_dim: u32,
    group_size: u32,
) -> Result<(), PolicyError> {
    if row_dim == 0
        || !row_dim.is_multiple_of(2)
        || group_size == 0
        || !group_size.is_multiple_of(2)
        || !row_dim.is_multiple_of(group_size)
    {
        return Err(PolicyError::InvalidArgument(
            "dequantize_ple_w4a16_row: invalid row_dim or group_size",
        ));
    }
    let dim = row_dim as usize;
    let gs = group_size as usize;
    let num_groups = dim / gs;
    let needed_src = dim / 2 + num_groups * 2;
    if src.len() < needed_src || dst.len() < dim {
        return Err(PolicyError::InvalidArgument(
            "dequantize_ple_w4a16_row: slice shorter than expected",
        ));
    }
    let (nibble_src, scale_src) = src.split_at(dim / 2);
    for g in 0..num_groups {
        let scale_bits = u16::from_le_bytes([scale_src[g * 2], scale_src[g * 2 + 1]]);
        let s = f16::from_bits(scale_bits).to_f32();
        let out = &mut dst[g * gs..(g + 1) * gs];
        let byte_base = (g * gs) >> 1;
        for i in (0..gs).step_by(2) {
            let packed = nibble_src[byte_base + (i >> 1)];
            let q0 = i32::from(packed & 0x0f) - 8;
            let q1 = i32::from((packed >> 4) & 0x0f) - 8;
            out[i] = (q0 as f32) * s;
            out[i + 1] = (q1 as f32) * s;
        }
    }
    Ok(())
}

/// Grouped RMSNorm preprocessing for PLE `conv1d` inputs.
pub fn ple_grouped_rms_norm(
    gated: &[f32],
    norm_weight: Option<&[f32]>,
    out: &mut [f32],
    num_groups: u32,
    group_dim: u32,
    eps: f32,
) -> Result<(), PolicyError> {
    if group_dim == 0 {
        return Err(PolicyError::InvalidArgument("group_dim must be > 0"));
    }
    let ng = num_groups as usize;
    let gd = group_dim as usize;
    let total = ng * gd;
    if gated.len() < total || out.len() < total || norm_weight.is_some_and(|w| w.len() < total) {
        return Err(PolicyError::InvalidArgument(
            "ple_grouped_rms_norm: slice shorter than num_groups * group_dim",
        ));
    }
    let inv_dim = 1.0 / (gd as f32);
    for g in 0..ng {
        let x = &gated[g * gd..(g + 1) * gd];
        let y = &mut out[g * gd..(g + 1) * gd];
        let sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sq * inv_dim + eps).sqrt();
        if let Some(w_all) = norm_weight {
            let w = &w_all[g * gd..(g + 1) * gd];
            for i in 0..gd {
                y[i] = x[i] * inv_rms * w[i];
            }
        } else {
            for i in 0..gd {
                y[i] = x[i] * inv_rms;
            }
        }
    }
    Ok(())
}
