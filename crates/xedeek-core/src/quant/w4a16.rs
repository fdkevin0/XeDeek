//! Unified `W4A16_G128` symmetric INT4 per-group-128 tiled layout for A770 ESIMD and XMX DPAS.
//!
//! - Symmetric INT4 per group of 128 along `K`, stored unsigned as `u = q + 8` in `[0, 15]`.
//! - 8 consecutive `K` values are packed into one `u32` (nibble `j` at bits `4*j..=4*j+3`).
//! - Physical qweight layout: `[n_tile][k_group][k_sub (0..15)][n_in (0..15)]` (`1024 B` / block).
//! - Physical scale layout: `[n_tile][k_group][n_in (0..15)]` of IEEE-754 `f16` (`32 B` / block).

use crate::quant::{
    check_len_eq, f16_bits_to_f32, impl_g128_spec, quantize_pack_tiled_g128, ref_gemm_tiled_g128,
    validate_tiled_shape, G128_SHAPE_ERR,
};
use crate::CoreError;

/// Layout constants and index math for `W4A16_G128`.
pub struct W4A16G128Spec;

impl W4A16G128Spec {
    /// Number of `K` elements sharing a single block scale (`128`).
    pub const GROUP_SIZE: usize = 128;
    /// Number of 4-bit weights packed into each `u32` (`8`).
    pub const PACK_PER_U32: usize = 8;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Unsigned nibble bias (`u = q + 8`).
    pub const ZERO_OFFSET: i32 = 8;
}

impl_g128_spec!(W4A16G128Spec);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 128 == 0`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if any condition fails.
pub fn validate_w4a16_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        W4A16G128Spec::TILE_N,
        W4A16G128Spec::GROUP_SIZE,
        G128_SHAPE_ERR,
    )
}

/// Quantizes and packs row-major `W[n, k]` into tiled `(qweight, scales)` buffers.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
///
/// # Example
///
/// ```
/// use xedeek_core::quant::w4a16::{dequantize_unpack_w4a16_g128, quantize_pack_w4a16_g128};
///
/// let src = vec![0.5f32; 16 * 128];
/// let (qw, sc) = quantize_pack_w4a16_g128(&src, 16, 128).unwrap();
/// let dst = dequantize_unpack_w4a16_g128(&qw, &sc, 16, 128).unwrap();
/// assert_eq!(dst.len(), 16 * 128);
/// ```
pub fn quantize_pack_w4a16_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    quantize_pack_tiled_g128(
        src_row_major,
        (n, k),
        W4A16G128Spec::PACK_PER_U32,
        7.0,
        |chunk, inv_scale| {
            chunk.iter().enumerate().fold(0u32, |packed, (j, &v)| {
                let q = ((v * inv_scale).round_ties_even() as i32).clamp(-8, 7);
                let u = (q + W4A16G128Spec::ZERO_OFFSET) as u32;
                packed | ((u & 0xF) << (4 * j))
            })
        },
    )
}

/// Unpacks tiled `W4A16_G128` buffers back into dense row-major FP32 `W[n, k]`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn dequantize_unpack_w4a16_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_w4a16_shape(n, k)?;
    check_len_eq(
        "qweight",
        qweight.len(),
        W4A16G128Spec::qweight_u32_count(n, k),
    )?;
    check_len_eq("scales", scales.len(), W4A16G128Spec::scale_f16_count(n, k))?;

    let num_k_groups = k / W4A16G128Spec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];

    for row in 0..n {
        let row_slice = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_k_groups {
            let s = f16_bits_to_f32(scales[W4A16G128Spec::scale_index(row, kg, num_k_groups)]);
            let grp = &mut row_slice
                [kg * W4A16G128Spec::GROUP_SIZE..(kg + 1) * W4A16G128Spec::GROUP_SIZE];
            for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                let packed = qweight[W4A16G128Spec::qweight_index(row, kg, sub, num_k_groups)];
                let base = sub * W4A16G128Spec::PACK_PER_U32;
                for j in 0..W4A16G128Spec::PACK_PER_U32 {
                    let u = ((packed >> (4 * j)) & 0xF) as i32;
                    grp[base + j] = (u - W4A16G128Spec::ZERO_OFFSET) as f32 * s;
                }
            }
        }
    }

    Ok(dst)
}

/// Reference FP64-accumulated GEMM: `Y[m, n] = X_f16[m, k] * W_dequant[n, k]^T`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn ref_gemm_w4a16_g128(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    ref_gemm_tiled_g128(
        x_f16,
        qweight,
        scales,
        (m, n, k),
        W4A16G128Spec::PACK_PER_U32,
        |packed, j| f64::from((((packed >> (4 * j)) & 0xF) as i32) - W4A16G128Spec::ZERO_OFFSET),
    )
}
