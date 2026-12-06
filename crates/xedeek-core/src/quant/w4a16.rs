//! Unified `W4A16_G128` symmetric INT4 per-group-128 tiled layout for A770 ESIMD and XMX DPAS.
//!
//! - Symmetric INT4 per group of 128 along `K`, stored unsigned as `u = q + 8` in `[0, 15]`.
//! - 8 consecutive `K` values are packed into one `u32` (nibble `j` at bits `4*j..=4*j+3`).
//! - Physical qweight layout: `[n_tile][k_group][k_sub (0..15)][n_in (0..15)]` (`1024 B` / block).
//! - Physical scale layout: `[n_tile][k_group][n_in (0..15)]` of IEEE-754 `f16` (`32 B` / block).

use crate::quant::{f16_bits_to_f32, f32_to_f16_bits};
use crate::CoreError;

/// Layout constants and index math for `W4A16_G128`.
pub struct W4A16G128Spec;

impl W4A16G128Spec {
    /// Number of `K` elements sharing a single FP16 scale.
    pub const GROUP_SIZE: usize = 128;
    /// Number of 4-bit weights packed into each `u32`.
    pub const PACK_PER_U32: usize = 8;
    /// Number of `u32` sub-blocks per `K` group (`16`).
    pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Unsigned nibble bias (`u = q + 8`).
    pub const ZERO_OFFSET: i32 = 8;

    /// Total `u32` elements in the packed `qweight` buffer for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
        n * k / Self::PACK_PER_U32
    }

    /// Total `u16` FP16 scale elements for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_f16_count(n: usize, k: usize) -> usize {
        n * (k / Self::GROUP_SIZE)
    }

    /// Combined byte size of `qweight` and `scales` for an `[n, k]` matrix.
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

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 128 == 0`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if any condition fails.
pub fn validate_w4a16_shape(n: usize, k: usize) -> Result<(), CoreError> {
    if n == 0
        || k == 0
        || !n.is_multiple_of(W4A16G128Spec::TILE_N)
        || !k.is_multiple_of(W4A16G128Spec::GROUP_SIZE)
    {
        return Err(CoreError::InvalidShape(
            "W4A16_G128 requires N % 16 == 0, K % 128 == 0, and N,K > 0",
        ));
    }
    Ok(())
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
    validate_w4a16_shape(n, k)?;
    let expected = n * k;
    if src_row_major.len() != expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "src_row_major",
            expected,
            actual: src_row_major.len(),
        });
    }

    let num_k_groups = k / W4A16G128Spec::GROUP_SIZE;
    let mut qweight = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    for row in 0..n {
        let row_slice = &src_row_major[row * k..(row + 1) * k];
        for kg in 0..num_k_groups {
            let grp =
                &row_slice[kg * W4A16G128Spec::GROUP_SIZE..(kg + 1) * W4A16G128Spec::GROUP_SIZE];
            let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale_f32 = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
            let scale_h = f32_to_f16_bits(scale_f32);
            let quant_scale = f16_bits_to_f32(scale_h);
            let inv_scale = if quant_scale > 0.0 {
                1.0 / quant_scale
            } else {
                0.0
            };

            scales[W4A16G128Spec::scale_index(row, kg, num_k_groups)] = scale_h;

            for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                let mut packed = 0u32;
                let base = sub * W4A16G128Spec::PACK_PER_U32;
                for j in 0..W4A16G128Spec::PACK_PER_U32 {
                    let q = ((grp[base + j] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
                    let u = (q + W4A16G128Spec::ZERO_OFFSET) as u32;
                    packed |= (u & 0xF) << (4 * j);
                }
                qweight[W4A16G128Spec::qweight_index(row, kg, sub, num_k_groups)] = packed;
            }
        }
    }

    Ok((qweight, scales))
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
    let qw_expected = W4A16G128Spec::qweight_u32_count(n, k);
    let sc_expected = W4A16G128Spec::scale_f16_count(n, k);
    if qweight.len() != qw_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "qweight",
            expected: qw_expected,
            actual: qweight.len(),
        });
    }
    if scales.len() != sc_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "scales",
            expected: sc_expected,
            actual: scales.len(),
        });
    }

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
    validate_w4a16_shape(n, k)?;
    if x_f16.len() != m * k {
        return Err(CoreError::BufferLengthMismatch {
            what: "x_f16",
            expected: m * k,
            actual: x_f16.len(),
        });
    }
    let qw_expected = W4A16G128Spec::qweight_u32_count(n, k);
    let sc_expected = W4A16G128Spec::scale_f16_count(n, k);
    if qweight.len() != qw_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "qweight",
            expected: qw_expected,
            actual: qweight.len(),
        });
    }
    if scales.len() != sc_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "scales",
            expected: sc_expected,
            actual: scales.len(),
        });
    }

    let num_k_groups = k / W4A16G128Spec::GROUP_SIZE;
    let mut y_out = vec![0.0f32; m * n];

    for row_m in 0..m {
        let x_row = &x_f16[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let mut total = 0.0f64;
            for kg in 0..num_k_groups {
                let s = f64::from(f16_bits_to_f32(
                    scales[W4A16G128Spec::scale_index(col_n, kg, num_k_groups)],
                ));
                let mut grp_sum = 0.0f64;
                for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                    let packed =
                        qweight[W4A16G128Spec::qweight_index(col_n, kg, sub, num_k_groups)];
                    let k_base = kg * W4A16G128Spec::GROUP_SIZE + sub * W4A16G128Spec::PACK_PER_U32;
                    for j in 0..W4A16G128Spec::PACK_PER_U32 {
                        let q = (((packed >> (4 * j)) & 0xF) as i32) - W4A16G128Spec::ZERO_OFFSET;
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
