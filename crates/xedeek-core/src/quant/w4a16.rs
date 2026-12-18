//! Unified `W4A16_G128` symmetric INT4 per-group-128 tiled layout for A770 ESIMD and XMX DPAS.

use crate::quant::{
    dequantize_unpack_tiled_g128, impl_g128_spec, quantize_g128_group_into_tile,
    quantize_pack_tiled_g128, ref_gemm_tiled_g128, validate_tiled_shape, G128_SHAPE_ERR,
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
pub fn validate_w4a16_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        W4A16G128Spec::TILE_N,
        W4A16G128Spec::GROUP_SIZE,
        G128_SHAPE_ERR,
    )
}

/// Quantizes one 128-element `W4A16_G128` group directly into a `TILE_N = 16` tile slice.
#[inline]
pub fn quantize_w4a16_group_into_tile(
    grp: &[f32],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    quantize_g128_group_into_tile(
        grp,
        qw_tile,
        sc_tile,
        (kg, lane),
        7.0,
        W4A16G128Spec::PACK_PER_U32,
        |chunk, inv_scale| {
            chunk.iter().enumerate().fold(0u32, |packed, (j, &v)| {
                let q = ((v * inv_scale).round_ties_even() as i32).clamp(-8, 7);
                let u = (q + W4A16G128Spec::ZERO_OFFSET) as u32;
                packed | ((u & 0xF) << (4 * j))
            })
        },
    );
}

/// Quantizes and packs row-major `W[n, k]` into tiled `(qweight, scales)` buffers.
pub fn quantize_pack_w4a16_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    quantize_pack_tiled_g128(
        src_row_major,
        (n, k),
        W4A16G128Spec::PACK_PER_U32,
        quantize_w4a16_group_into_tile,
    )
}

/// Unpacks tiled `W4A16_G128` buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_w4a16_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    dequantize_unpack_tiled_g128(
        qweight,
        scales,
        (n, k),
        W4A16G128Spec::PACK_PER_U32,
        |packed, j| ((((packed >> (4 * j)) & 0xF) as i32) - W4A16G128Spec::ZERO_OFFSET) as f32,
    )
}

/// Reference FP64-accumulated GEMM: `Y[m, n] = X_f16[m, k] * W_dequant[n, k]^T`.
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
