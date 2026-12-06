//! Symmetric `Q8_0` group-128 linear weights (`lm_head`) and per-row GDN recurrent snapshots.

use crate::quant::w4a16::validate_w4a16_shape;
use crate::quant::{f16_bits_to_f32, f32_to_f16_bits};
use crate::CoreError;

/// Layout constants and index math for `Q8_0` group-128 tiled linear weights.
pub struct Q8G128Spec;

impl Q8G128Spec {
    /// Group size along `K` (`128`).
    pub const GROUP_SIZE: usize = 128;
    /// Signed `i8` weights packed per `u32` (`4`).
    pub const PACK_PER_U32: usize = 4;
    /// Sub-blocks per `K` group (`32`).
    pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
    /// Output-channel tile width (`16`).
    pub const TILE_N: usize = 16;

    /// Total `u32` words in `qweight` for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
        n * k / Self::PACK_PER_U32
    }

    /// Total `u16` FP16 scale entries for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_f16_count(n: usize, k: usize) -> usize {
        n * (k / Self::GROUP_SIZE)
    }

    /// Combined byte size of `qweight` and `scales`.
    #[must_use]
    pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>()
            + Self::scale_f16_count(n, k) * core::mem::size_of::<u16>()
    }

    /// Linear `u32` index into `qweight` for `(n, k_group, k_sub)`.
    #[must_use]
    pub const fn qweight_index(
        n: usize,
        k_group: usize,
        k_sub: usize,
        num_k_groups: usize,
    ) -> usize {
        let n_tile = n / Self::TILE_N;
        let n_in = n % Self::TILE_N;
        ((n_tile * num_k_groups + k_group) * Self::SUBS_PER_GROUP + k_sub) * Self::TILE_N + n_in
    }

    /// Linear `u16` index into `scales` for `(n, k_group)`.
    #[must_use]
    pub const fn scale_index(n: usize, k_group: usize, num_k_groups: usize) -> usize {
        let n_tile = n / Self::TILE_N;
        let n_in = n % Self::TILE_N;
        (n_tile * num_k_groups + k_group) * Self::TILE_N + n_in
    }
}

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
    validate_w4a16_shape(n, k)?;
    if src_row_major.len() != n * k {
        return Err(CoreError::BufferLengthMismatch {
            what: "src_row_major",
            expected: n * k,
            actual: src_row_major.len(),
        });
    }

    let num_k_groups = k / Q8G128Spec::GROUP_SIZE;
    let mut qweight = vec![0u32; Q8G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; Q8G128Spec::scale_f16_count(n, k)];

    for row in 0..n {
        let row_slice = &src_row_major[row * k..(row + 1) * k];
        for kg in 0..num_k_groups {
            let grp = &row_slice[kg * Q8G128Spec::GROUP_SIZE..(kg + 1) * Q8G128Spec::GROUP_SIZE];
            let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale_f32 = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let scale_h = f32_to_f16_bits(scale_f32);
            let q_scale = f16_bits_to_f32(scale_h);
            let inv_scale = if q_scale > 0.0 { 1.0 / q_scale } else { 0.0 };
            scales[Q8G128Spec::scale_index(row, kg, num_k_groups)] = scale_h;

            for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
                let mut packed = 0u32;
                let base = sub * Q8G128Spec::PACK_PER_U32;
                for j in 0..Q8G128Spec::PACK_PER_U32 {
                    let q = ((grp[base + j] * inv_scale).round_ties_even() as i32).clamp(-127, 127);
                    let b = u32::from((q as i8) as u8);
                    packed |= b << (8 * j);
                }
                qweight[Q8G128Spec::qweight_index(row, kg, sub, num_k_groups)] = packed;
            }
        }
    }

    Ok((qweight, scales))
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
    validate_w4a16_shape(n, k)?;
    if x_f16.len() != m * k {
        return Err(CoreError::BufferLengthMismatch {
            what: "x_f16",
            expected: m * k,
            actual: x_f16.len(),
        });
    }
    let qw_need = Q8G128Spec::qweight_u32_count(n, k);
    let sc_need = Q8G128Spec::scale_f16_count(n, k);
    if qweight.len() != qw_need {
        return Err(CoreError::BufferLengthMismatch {
            what: "qweight",
            expected: qw_need,
            actual: qweight.len(),
        });
    }
    if scales.len() != sc_need {
        return Err(CoreError::BufferLengthMismatch {
            what: "scales",
            expected: sc_need,
            actual: scales.len(),
        });
    }

    let num_k_groups = k / Q8G128Spec::GROUP_SIZE;
    let mut y_out = vec![0.0f32; m * n];

    for row_m in 0..m {
        let x_row = &x_f16[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let mut total = 0.0f64;
            for kg in 0..num_k_groups {
                let s = f64::from(f16_bits_to_f32(
                    scales[Q8G128Spec::scale_index(col_n, kg, num_k_groups)],
                ));
                let mut grp_sum = 0.0f64;
                for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
                    let packed = qweight[Q8G128Spec::qweight_index(col_n, kg, sub, num_k_groups)];
                    let k_base = kg * Q8G128Spec::GROUP_SIZE + sub * Q8G128Spec::PACK_PER_U32;
                    for j in 0..Q8G128Spec::PACK_PER_U32 {
                        let q = ((packed >> (8 * j)) & 0xFF) as u8 as i8;
                        let xv = f64::from(f16_bits_to_f32(x_row[k_base + j]));
                        grp_sum += f64::from(q) * xv;
                    }
                }
                total += grp_sum * s;
            }
            y_out[row_m * n + col_n] = total as f32;
        }
    }

    Ok(y_out)
}

/// Byte size per row for symmetric per-row `Q8_row` GDN recurrent state snapshots (`130 B` at `D = 128`).
#[must_use]
pub const fn gdn_rec_q8_row_bytes(head_dim: usize) -> usize {
    head_dim + core::mem::size_of::<u16>()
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
    if head_dim == 0 || (head_dim & 1) != 0 {
        return Err(CoreError::InvalidShape(
            "GDN Q8_row requires an even non-zero head_dim",
        ));
    }
    let total = num_rows * head_dim;
    if src.len() < total {
        return Err(CoreError::BufferLengthMismatch {
            what: "src",
            expected: total,
            actual: src.len(),
        });
    }
    if dst_q.len() < total {
        return Err(CoreError::BufferLengthMismatch {
            what: "dst_q",
            expected: total,
            actual: dst_q.len(),
        });
    }
    if dst_scales.len() < num_rows {
        return Err(CoreError::BufferLengthMismatch {
            what: "dst_scales",
            expected: num_rows,
            actual: dst_scales.len(),
        });
    }

    for r in 0..num_rows {
        let row = &src[r * head_dim..(r + 1) * head_dim];
        let q_row = &mut dst_q[r * head_dim..(r + 1) * head_dim];
        let amax = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if amax <= 0.0 || !amax.is_finite() {
            dst_scales[r] = 0;
            q_row.fill(0);
            continue;
        }
        let raw_s = (amax / 127.0).min(65504.0);
        let s_h = f32_to_f16_bits(raw_s);
        let s_f32 = f16_bits_to_f32(s_h);
        if s_f32 <= 0.0 || !s_f32.is_finite() {
            dst_scales[r] = 0;
            q_row.fill(0);
            continue;
        }
        dst_scales[r] = s_h;
        let inv_s = 1.0 / s_f32;
        for (dst, &v) in q_row.iter_mut().zip(row.iter()) {
            let scaled = (v * inv_s).clamp(-127.0, 127.0);
            *dst = scaled.round_ties_even() as i8;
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
    if head_dim == 0 || (head_dim & 1) != 0 {
        return Err(CoreError::InvalidShape(
            "GDN Q8_row requires an even non-zero head_dim",
        ));
    }
    let total = num_rows * head_dim;
    if src_q.len() < total {
        return Err(CoreError::BufferLengthMismatch {
            what: "src_q",
            expected: total,
            actual: src_q.len(),
        });
    }
    if src_scales.len() < num_rows {
        return Err(CoreError::BufferLengthMismatch {
            what: "src_scales",
            expected: num_rows,
            actual: src_scales.len(),
        });
    }
    if dst.len() < total {
        return Err(CoreError::BufferLengthMismatch {
            what: "dst",
            expected: total,
            actual: dst.len(),
        });
    }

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
