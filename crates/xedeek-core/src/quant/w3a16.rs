//! Canonical `W3A16_G64` (2+1 split-plane, `3.250 bpw`) quantization layout.

use crate::quant::{
    check_len_eq, check_len_min, f16_bits_to_f32, f32_to_f16_bits, inv_pos, tiled_index,
    validate_tiled_shape,
};
use crate::CoreError;

/// Layout constants and index math for `W3A16_G64`.
pub struct W3A16G64Spec;

impl W3A16G64Spec {
    /// Group size along `K` (`64`).
    pub const GROUP_SIZE: usize = 64;
    /// Output-channel tile width (`16`).
    pub const TILE_N: usize = 16;
    /// Number of `lo2` sub-blocks per group (`4`).
    pub const LO2_SUBS_PER_GROUP: usize = 4;
    /// Number of `hi1` sub-blocks per group (`2`).
    pub const HI1_SUBS_PER_GROUP: usize = 2;
    /// `u32` words for `lo2` per `(n_tile, k_group)` (`64`).
    pub const LO2_U32_PER_GROUP: usize = 64;
    /// `u32` words for `hi1` per `(n_tile, k_group)` (`32`).
    pub const HI1_U32_PER_GROUP: usize = 32;
    /// Total `u32` words per `(n_tile, k_group)` (`96` = `384 B`).
    pub const U32_PER_TILE_GROUP: usize = 96;
    /// Unsigned bias (`u = q + 4`).
    pub const ZERO_OFFSET: i32 = 4;
    /// Minimum signed 3-bit code (`-4`).
    pub const Q_MIN: i32 = -4;
    /// Maximum signed 3-bit code (`3`).
    pub const Q_MAX: i32 = 3;
    /// Floating-point zero point (`4.0`).
    pub const ZERO_POINT: f32 = 4.0;

    /// Total `u32` elements in `qweights` for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweights_u32_count(n: usize, k: usize) -> usize {
        (n / Self::TILE_N) * (k / Self::GROUP_SIZE) * Self::U32_PER_TILE_GROUP
    }

    /// Total `u16` FP16 scale elements for an `[n, k]` matrix.
    #[must_use]
    pub const fn scales_f16_count(n: usize, k: usize) -> usize {
        n * (k / Self::GROUP_SIZE)
    }

    /// Byte size of `qweights`.
    #[must_use]
    pub const fn qweights_bytes(n: usize, k: usize) -> usize {
        Self::qweights_u32_count(n, k) * core::mem::size_of::<u32>()
    }

    /// Byte size of `scales`.
    #[must_use]
    pub const fn scales_bytes(n: usize, k: usize) -> usize {
        Self::scales_f16_count(n, k) * core::mem::size_of::<u16>()
    }

    /// Combined byte size of `qweights` and `scales`.
    #[must_use]
    pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
        Self::qweights_bytes(n, k) + Self::scales_bytes(n, k)
    }

    /// Base `u32` offset of tile-group `(n_tile, k_group)`.
    #[must_use]
    pub const fn tile_group_u32_offset(
        n_tile: usize,
        k_group: usize,
        num_k_groups: usize,
    ) -> usize {
        (n_tile * num_k_groups + k_group) * Self::U32_PER_TILE_GROUP
    }

    /// `u32` index for `lo2` sub-block `p` of row `n` and group `k_group`.
    #[must_use]
    pub const fn lo2_index(n: usize, k_group: usize, p: usize, num_k_groups: usize) -> usize {
        Self::tile_group_u32_offset(n / Self::TILE_N, k_group, num_k_groups)
            + p * Self::TILE_N
            + (n % Self::TILE_N)
    }

    /// `u32` index for `hi1` sub-block `q` of row `n` and group `k_group`.
    #[must_use]
    pub const fn hi1_index(n: usize, k_group: usize, q: usize, num_k_groups: usize) -> usize {
        Self::lo2_index(n, k_group, q, num_k_groups) + Self::LO2_U32_PER_GROUP
    }

    /// `u16` scale index for row `n` and group `k_group`.
    #[must_use]
    pub const fn scale_index(n: usize, k_group: usize, num_k_groups: usize) -> usize {
        tiled_index(n, k_group, 0, num_k_groups, 1, Self::TILE_N)
    }
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 64 == 0`.
pub fn validate_w3a16_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        W3A16G64Spec::TILE_N,
        W3A16G64Spec::GROUP_SIZE,
        "W3A16_G64 requires N % 16 == 0, K % 64 == 0, and N,K > 0",
    )
}

fn quantize_w3_code(v: f32, inv_scale: f32) -> i32 {
    ((v * inv_scale).round_ties_even() as i32).clamp(W3A16G64Spec::Q_MIN, W3A16G64Spec::Q_MAX)
}

fn select_w3_scale(grp: &[f32], clip_ratios: &[f32]) -> u16 {
    let (max_pos, max_neg) = grp
        .iter()
        .fold((0.0f32, 0.0f32), |(mp, mn), &v| (mp.max(v), mn.max(-v)));
    let base = (max_pos / 3.0).max(max_neg / 4.0);
    if base <= 0.0 {
        return f32_to_f16_bits(base);
    }
    if let &[only] = clip_ratios {
        return f32_to_f16_bits(base * only);
    }
    let mut best_h = 0u16;
    let mut best_mse = f32::INFINITY;
    for &ratio in clip_ratios {
        let cand_h = f32_to_f16_bits(base * ratio);
        let cand_s = f16_bits_to_f32(cand_h);
        let inv = inv_pos(cand_s);
        let mse: f32 = grp
            .iter()
            .map(|&v| (v - (quantize_w3_code(v, inv) as f32) * cand_s).powi(2))
            .sum();
        if mse < best_mse {
            best_mse = mse;
            best_h = cand_h;
            if mse == 0.0 {
                break;
            }
        }
    }
    best_h
}

/// Packs 64 unsigned 3-bit codes (`0..=7`) into a `TILE_N = 16` `W3A16_G64` split-plane tile.
#[inline]
pub fn pack_w3_split_plane_into_tile(
    u_vals: &[u32; W3A16G64Spec::GROUP_SIZE],
    qw_tile: &mut [u32],
    kg: usize,
    lane: usize,
) {
    let blk_base = kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    for p in 0..W3A16G64Spec::LO2_SUBS_PER_GROUP {
        qw_tile[blk_base + p * W3A16G64Spec::TILE_N + lane] =
            (0..16).fold(0u32, |w, j| w | ((u_vals[p * 16 + j] & 3) << (2 * j)));
    }
    for q in 0..W3A16G64Spec::HI1_SUBS_PER_GROUP {
        qw_tile[blk_base + W3A16G64Spec::LO2_U32_PER_GROUP + q * W3A16G64Spec::TILE_N + lane] =
            (0..32).fold(0u32, |w, j| w | (((u_vals[q * 32 + j] >> 2) & 1) << j));
    }
}

/// Quantizes one 64-element `W3A16_G64` group directly into a `TILE_N = 16` tile slice using `clip_ratios`.
#[inline]
pub fn quantize_w3a16_group_into_tile(
    grp: &[f32],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    kg: usize,
    lane: usize,
    clip_ratios: &[f32],
) {
    let best_scale_h = select_w3_scale(grp, clip_ratios);
    let inv_scale = inv_pos(f16_bits_to_f32(best_scale_h));
    sc_tile[kg * W3A16G64Spec::TILE_N + lane] = best_scale_h;
    let u_vals: [u32; W3A16G64Spec::GROUP_SIZE] = core::array::from_fn(|i| {
        (quantize_w3_code(grp[i], inv_scale) + W3A16G64Spec::ZERO_OFFSET) as u32
    });
    pack_w3_split_plane_into_tile(&u_vals, qw_tile, kg, lane);
}
fn load_w3_group(qw: &[u32], row: usize, kg: usize, num_kg: usize) -> ([u32; 4], [u32; 2]) {
    let lo2 = core::array::from_fn(|p| qw[W3A16G64Spec::lo2_index(row, kg, p, num_kg)]);
    let hi1 = core::array::from_fn(|q| qw[W3A16G64Spec::hi1_index(row, kg, q, num_kg)]);
    (lo2, hi1)
}

#[inline]
fn extract_w3_code(lo2: &[u32; 4], hi1: [u32; 2], i: usize) -> u32 {
    let lo = (lo2[i >> 4] >> (2 * (i & 15))) & 3;
    let hi = (hi1[i >> 5] >> (i & 31)) & 1;
    lo | (hi << 2)
}

/// Quantizes and packs row-major FP32 `W[n, k]` into `W3A16_G64` split-plane buffers.
pub fn quantize_pack_w3a16_g64(
    w_nk: &[f32],
    n: usize,
    k: usize,
    out_qw: &mut [u32],
    out_scales: &mut [u16],
) -> Result<(), CoreError> {
    validate_w3a16_shape(n, k)?;
    check_len_eq("w_nk", w_nk.len(), n * k)?;
    check_len_min(
        "out_qw",
        out_qw.len(),
        W3A16G64Spec::qweights_u32_count(n, k),
    )?;
    check_len_min(
        "out_scales",
        out_scales.len(),
        W3A16G64Spec::scales_f16_count(n, k),
    )?;

    const CLIP_RATIOS: [f32; 7] = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70];
    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    let sc_per_tile = num_kg * W3A16G64Spec::TILE_N;

    for (nt, (qw_tile, sc_tile)) in out_qw[..W3A16G64Spec::qweights_u32_count(n, k)]
        .chunks_mut(qw_per_tile)
        .zip(out_scales[..W3A16G64Spec::scales_f16_count(n, k)].chunks_mut(sc_per_tile))
        .enumerate()
    {
        for lane in 0..W3A16G64Spec::TILE_N {
            let row = nt * W3A16G64Spec::TILE_N + lane;
            let row_slice = &w_nk[row * k..(row + 1) * k];
            for kg in 0..num_kg {
                let grp =
                    &row_slice[kg * W3A16G64Spec::GROUP_SIZE..(kg + 1) * W3A16G64Spec::GROUP_SIZE];
                quantize_w3a16_group_into_tile(grp, qw_tile, sc_tile, kg, lane, &CLIP_RATIOS);
            }
        }
    }

    Ok(())
}

/// Unpacks `W3A16_G64` split-plane buffers back to dense row-major FP32 `W[n, k]`.
pub fn unpack_w3a16_g64(
    qw: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
    out_w_nk: &mut [f32],
) -> Result<(), CoreError> {
    validate_w3a16_shape(n, k)?;
    check_len_min("qw", qw.len(), W3A16G64Spec::qweights_u32_count(n, k))?;
    check_len_min("scales", scales.len(), W3A16G64Spec::scales_f16_count(n, k))?;
    check_len_min("out_w_nk", out_w_nk.len(), n * k)?;

    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    for row in 0..n {
        let row_slice = &mut out_w_nk[row * k..(row + 1) * k];
        for kg in 0..num_kg {
            let s = f16_bits_to_f32(scales[W3A16G64Spec::scale_index(row, kg, num_kg)]);
            let (lo2, hi1) = load_w3_group(qw, row, kg, num_kg);
            let grp =
                &mut row_slice[kg * W3A16G64Spec::GROUP_SIZE..(kg + 1) * W3A16G64Spec::GROUP_SIZE];
            for (i, dst) in grp.iter_mut().enumerate() {
                *dst = ((extract_w3_code(&lo2, hi1, i) as f32) - W3A16G64Spec::ZERO_POINT) * s;
            }
        }
    }

    Ok(())
}

/// Reference FP32 GEMV with FP16 activations: `out_y_n[n] = W_dequant[n, k] * f16(x_f16[k])`.
pub fn ref_gemv_w3a16_g64_f16(
    x_f16: &[u16],
    qw: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
    out_y_n: &mut [f32],
) -> Result<(), CoreError> {
    check_len_min("x_f16", x_f16.len(), k)?;
    validate_w3a16_shape(n, k)?;
    check_len_min("qw", qw.len(), W3A16G64Spec::qweights_u32_count(n, k))?;
    check_len_min("scales", scales.len(), W3A16G64Spec::scales_f16_count(n, k))?;
    check_len_min("out_y_n", out_y_n.len(), n)?;

    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    for (row, out_slot) in out_y_n.iter_mut().enumerate().take(n) {
        let mut total = 0.0f64;
        for kg in 0..num_kg {
            let s = f64::from(f16_bits_to_f32(
                scales[W3A16G64Spec::scale_index(row, kg, num_kg)],
            ));
            let (lo2, hi1) = load_w3_group(qw, row, kg, num_kg);
            let k_base = kg * W3A16G64Spec::GROUP_SIZE;
            let grp_sum: f64 = (0..W3A16G64Spec::GROUP_SIZE)
                .map(|i| {
                    let q = (extract_w3_code(&lo2, hi1, i) as i32) - W3A16G64Spec::ZERO_OFFSET;
                    f64::from(q) * f64::from(f16_bits_to_f32(x_f16[k_base + i]))
                })
                .sum();
            total += grp_sum * s;
        }
        *out_slot = total as f32;
    }

    Ok(())
}
