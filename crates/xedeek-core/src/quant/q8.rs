//! Symmetric `Q8_0` group-128 linear weights (`lm_head`).

use crate::quant::{
    dequantize_unpack_tiled_g128, impl_g128_spec, quantize_g128_group_into_tile,
    quantize_pack_tiled_g128, ref_gemm_tiled_g128, validate_tiled_shape,
};
use crate::CoreError;

/// Layout constants and index math for `Q8_0` group-128 tiled linear weights.
pub struct Q8G128Spec;

impl Q8G128Spec {
    /// Number of `K` elements sharing a single block scale (`128`).
    pub const GROUP_SIZE: usize = 128;
    /// Number of 8-bit weights packed into each `u32` (`4`).
    pub const PACK_PER_U32: usize = 4;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
}

impl_g128_spec!(Q8G128Spec);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 128 == 0`.
pub fn validate_q8_g128_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        Q8G128Spec::TILE_N,
        Q8G128Spec::GROUP_SIZE,
        "Q8_0_G128 requires N % 16 == 0, K % 128 == 0, and N,K > 0",
    )
}

/// Quantizes one 128-element `Q8_0` group directly into a `TILE_N = 16` tile slice.
#[inline]
pub fn quantize_q8_group_into_tile(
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
        127.0,
        Q8G128Spec::PACK_PER_U32,
        |chunk, inv_scale| {
            chunk.iter().enumerate().fold(0u32, |packed, (j, &v)| {
                let q = ((v * inv_scale).round_ties_even() as i32).clamp(-127, 127);
                packed | (u32::from((q as i8) as u8) << (8 * j))
            })
        },
    );
}

/// Quantizes and packs row-major FP32 `W[n, k]` into `Q8_0` group-128 tiled buffers.
pub fn quantize_pack_q8_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    quantize_pack_tiled_g128(
        src_row_major,
        (n, k),
        Q8G128Spec::PACK_PER_U32,
        quantize_q8_group_into_tile,
    )
}

/// Unpacks tiled `Q8_0` group-128 buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_q8_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    dequantize_unpack_tiled_g128(
        qweight,
        scales,
        (n, k),
        Q8G128Spec::PACK_PER_U32,
        |packed, j| f32::from(((packed >> (8 * j)) & 0xFF) as u8 as i8),
    )
}

/// Reference FP64-accumulated GEMM for `Q8_0` group-128 weights.
pub fn ref_gemm_q8_g128(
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
        Q8G128Spec::PACK_PER_U32,
        |packed, j| f64::from(((packed >> (8 * j)) & 0xFF) as u8 as i8),
    )
}
