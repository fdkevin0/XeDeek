//! Symmetric `Q8_0` group-128 linear weights (`lm_head`) and per-row GDN recurrent snapshots.

use crate::quant::{
    check_len_min, f16_bits_to_f32, f32_to_f16_bits, impl_g128_spec, quantize_pack_tiled_g128,
    ref_gemm_tiled_g128, slice_amax,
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

/// Quantizes and packs row-major FP32 `W[n, k]` into `Q8_0` group-128 tiled buffers.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
///
/// # Example
///
/// ```
/// use xedeek_core::quant::q8::{quantize_pack_q8_g128, Q8G128Spec};
///
/// let src = vec![0.25f32; 16 * 128];
/// let (qw, sc) = quantize_pack_q8_g128(&src, 16, 128).unwrap();
/// assert_eq!(qw.len(), Q8G128Spec::qweight_u32_count(16, 128));
/// assert_eq!(sc.len(), Q8G128Spec::scale_f16_count(16, 128));
/// ```
pub fn quantize_pack_q8_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    quantize_pack_tiled_g128(
        src_row_major,
        (n, k),
        Q8G128Spec::PACK_PER_U32,
        127.0,
        |chunk, inv_scale| {
            chunk.iter().enumerate().fold(0u32, |packed, (j, &v)| {
                let q = ((v * inv_scale).round_ties_even() as i32).clamp(-127, 127);
                packed | (u32::from((q as i8) as u8) << (8 * j))
            })
        },
    )
}

/// Reference FP64-accumulated GEMM for `Q8_0` group-128 weights.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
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

/// Byte size per row for symmetric per-row `Q8_row` GDN recurrent state snapshots (`130 B` at `D = 128`).
#[must_use]
pub const fn gdn_rec_q8_row_bytes(head_dim: usize) -> usize {
    head_dim + core::mem::size_of::<u16>()
}

fn validate_gdn_head_dim(head_dim: usize) -> Result<(), CoreError> {
    if head_dim == 0 || (head_dim & 1) != 0 {
        return Err(CoreError::InvalidShape(
            "GDN Q8_row requires an even non-zero head_dim",
        ));
    }
    Ok(())
}

/// Quantizes `num_rows` GDN recurrent state rows of width `head_dim` into per-row `i8` + FP16 scale.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if `head_dim` is odd or zero, or
/// [`CoreError::BufferLengthMismatch`] if any slice is undersized.
pub fn quantize_gdn_rec_q8_row(
    src: &[f32],
    dst_q: &mut [i8],
    dst_scales: &mut [u16],
    num_rows: usize,
    head_dim: usize,
) -> Result<(), CoreError> {
    validate_gdn_head_dim(head_dim)?;
    let total = num_rows * head_dim;
    check_len_min("src", src.len(), total)?;
    check_len_min("dst_q", dst_q.len(), total)?;
    check_len_min("dst_scales", dst_scales.len(), num_rows)?;

    for r in 0..num_rows {
        let row = &src[r * head_dim..(r + 1) * head_dim];
        let q_row = &mut dst_q[r * head_dim..(r + 1) * head_dim];
        let amax = slice_amax(row);
        if amax <= 0.0 || !amax.is_finite() {
            dst_scales[r] = 0;
            q_row.fill(0);
            continue;
        }
        let s_h = f32_to_f16_bits((amax / 127.0).min(65504.0));
        let s_f32 = f16_bits_to_f32(s_h);
        if s_f32 <= 0.0 || !s_f32.is_finite() {
            dst_scales[r] = 0;
            q_row.fill(0);
            continue;
        }
        dst_scales[r] = s_h;
        let inv_s = 1.0 / s_f32;
        for (dst, &v) in q_row.iter_mut().zip(row.iter()) {
            *dst = (v * inv_s).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }

    Ok(())
}

/// Dequantizes per-row `Q8_row` GDN recurrent state snapshots back to `f32`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn dequantize_gdn_rec_q8_row(
    src_q: &[i8],
    src_scales: &[u16],
    dst: &mut [f32],
    num_rows: usize,
    head_dim: usize,
) -> Result<(), CoreError> {
    validate_gdn_head_dim(head_dim)?;
    let total = num_rows * head_dim;
    check_len_min("src_q", src_q.len(), total)?;
    check_len_min("src_scales", src_scales.len(), num_rows)?;
    check_len_min("dst", dst.len(), total)?;

    for r in 0..num_rows {
        let q_row = &src_q[r * head_dim..(r + 1) * head_dim];
        let out_row = &mut dst[r * head_dim..(r + 1) * head_dim];
        let s = f16_bits_to_f32(src_scales[r]);
        if s == 0.0 {
            out_row.fill(0.0);
            continue;
        }
        for (out, &q) in out_row.iter_mut().zip(q_row.iter()) {
            *out = f32::from(q) * s;
        }
    }

    Ok(())
}
