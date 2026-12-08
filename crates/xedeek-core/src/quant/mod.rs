//! Quantization packing, unpacking, and reference GEMM/GEMV layouts for Intel Arc A770.
//!
//! Covers:
//! - [`w4a16`]: `W4A16_G128` symmetric 4-bit weights (ESIMD GEMV / XMX DPAS GEMM).
//! - [`w3a16`]: `W3A16_G64` 2+1 split-plane 3-bit weights (`3.250 bpw`).
//! - [`nvfp4`]: `NVFP4_G16` lossless OCP E2M1 + FP8 E4M3 group-16 layout (`4.50 bpp`).
//! - [`mxfp4`]: `MXFP4_G32` lossless OCP E2M1 + UE8M0 group-32 layout (`4.25 bpp`).
//! - [`q8`]: `Q8_0` group-128 linear weights (`lm_head`) and per-row GDN recurrent snapshots.
//! - [`kv_q4`]: `KV_Q4_G32` asymmetric planar 4-bit KV cache (`80 B/head-tok`).

pub mod kv_q4;
pub mod mxfp4;
pub mod nvfp4;
pub mod q8;
pub mod w3a16;
pub mod w4a16;

use half::f16;

use crate::CoreError;

pub(crate) const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an `f32` to IEEE-754 binary16 bits using round-to-nearest-even.
///
/// Matches `sycl::half` and the legacy C++ `f32_to_f16_bits` helper bit-for-bit.
///
/// # Example
///
/// ```
/// use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
///
/// let h = f32_to_f16_bits(-7.5);
/// assert_eq!(f16_bits_to_f32(h), -7.5);
/// ```
#[must_use]
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

/// Converts IEEE-754 binary16 bits back to `f32`.
#[must_use]
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    f16::from_bits(h).to_f32()
}

#[inline]
pub(crate) const fn tiled_index(
    n: usize,
    block: usize,
    sub: usize,
    num_blocks: usize,
    subs_per_block: usize,
    tile_n: usize,
) -> usize {
    ((n / tile_n * num_blocks + block) * subs_per_block + sub) * tile_n + (n % tile_n)
}

pub(crate) fn validate_tiled_shape(
    n: usize,
    k: usize,
    tile_n: usize,
    k_align: usize,
    msg: &'static str,
) -> Result<(), CoreError> {
    if n == 0 || k == 0 || !n.is_multiple_of(tile_n) || !k.is_multiple_of(k_align) {
        return Err(CoreError::InvalidShape(msg));
    }
    Ok(())
}

fn ensure_len(
    ok: bool,
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), CoreError> {
    if ok {
        Ok(())
    } else {
        Err(CoreError::BufferLengthMismatch {
            what,
            expected,
            actual,
        })
    }
}

pub(crate) fn check_len_eq(
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), CoreError> {
    ensure_len(actual == expected, what, actual, expected)
}

pub(crate) fn check_len_min(
    what: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), CoreError> {
    ensure_len(actual >= expected, what, actual, expected)
}

#[inline]
pub(crate) fn slice_amax(vals: &[f32]) -> f32 {
    vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()))
}

#[inline]
pub(crate) fn inv_pos(v: f32) -> f32 {
    if v > 0.0 {
        1.0 / v
    } else {
        0.0
    }
}

pub(crate) fn ref_gemm_f16_x_f32_w(
    x_f16: &[u16],
    w_f32: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for row_m in 0..m {
        let xr = &x_f16[row_m * k..(row_m + 1) * k];
        for row_n in 0..n {
            let wr = &w_f32[row_n * k..(row_n + 1) * k];
            let acc: f64 = xr
                .iter()
                .zip(wr.iter())
                .map(|(&x, &w)| f64::from(f16_bits_to_f32(x)) * f64::from(w))
                .sum();
            y[row_m * n + row_n] = acc as f32;
        }
    }
    y
}

pub(crate) const G128_SHAPE_ERR: &str =
    "W4A16_G128 requires N % 16 == 0, K % 128 == 0, and N,K > 0";

pub(crate) fn tile_fp4_row(
    w_row: &[u8],
    s_row: &[u8],
    dst_row: usize,
    num_k_blocks: usize,
    groups_per_kblock: usize,
    out: (&mut [u32], &mut [u8]),
) {
    let (qw, sc) = out;
    for kb in 0..num_k_blocks {
        for sub in 0..8 {
            let off = (kb * 8 + sub) * 4;
            let word =
                u32::from_le_bytes([w_row[off], w_row[off + 1], w_row[off + 2], w_row[off + 3]]);
            qw[tiled_index(dst_row, kb, sub, num_k_blocks, 8, 16)] = word;
        }
        for g in 0..groups_per_kblock {
            sc[tiled_index(dst_row, kb, g, num_k_blocks, groups_per_kblock, 16)] =
                s_row[kb * groups_per_kblock + g];
        }
    }
}

pub(crate) fn dequantize_unpack_fp4(
    qweight: &[u32],
    scales: &[u8],
    (n, k, group_size): (usize, usize, usize),
    (qw_what, sc_what): (&'static str, &'static str),
    decode_scale: impl Fn(u8) -> f32,
    apply_scale: impl Fn(f32, f32) -> f32,
) -> Result<Vec<f32>, CoreError> {
    check_len_eq(qw_what, qweight.len(), n * k / 8)?;
    check_len_eq(sc_what, scales.len(), n * (k / group_size))?;

    let num_k_blocks = k / 64;
    let groups_per_kblock = 64 / group_size;
    let subs_per_group = group_size / 8;
    let mut dst = vec![0.0f32; n * k];

    for row in 0..n {
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kb in 0..num_k_blocks {
            for g in 0..groups_per_kblock {
                let s = decode_scale(
                    scales[tiled_index(row, kb, g, num_k_blocks, groups_per_kblock, 16)],
                );
                let grp_base = kb * 64 + g * group_size;
                for sub_in_g in 0..subs_per_group {
                    let k_sub = g * subs_per_group + sub_in_g;
                    let word = qweight[tiled_index(row, kb, k_sub, num_k_blocks, 8, 16)];
                    let base = grp_base + sub_in_g * 8;
                    for j in 0..8 {
                        let nib = ((word >> (4 * j)) & 0x0F) as usize;
                        out_row[base + j] = apply_scale(E2M1_LUT[nib], s);
                    }
                }
            }
        }
    }
    Ok(dst)
}

pub(crate) fn quantize_pack_tiled_g128(
    src_row_major: &[f32],
    (n, k): (usize, usize),
    pack_per_u32: usize,
    max_q: f32,
    pack_word: impl Fn(&[f32], f32) -> u32,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    validate_tiled_shape(n, k, 16, 128, G128_SHAPE_ERR)?;
    check_len_eq("src_row_major", src_row_major.len(), n * k)?;

    let num_k_groups = k / 128;
    let subs_per_group = 128 / pack_per_u32;
    let mut qweight = vec![0u32; n * k / pack_per_u32];
    let mut scales = vec![0u16; n * num_k_groups];

    for row in 0..n {
        let row_slice = &src_row_major[row * k..(row + 1) * k];
        for kg in 0..num_k_groups {
            let grp = &row_slice[kg * 128..(kg + 1) * 128];
            let max_abs = slice_amax(grp);
            let scale_h = f32_to_f16_bits(if max_abs > 0.0 { max_abs / max_q } else { 0.0 });
            let inv_scale = inv_pos(f16_bits_to_f32(scale_h));
            scales[tiled_index(row, kg, 0, num_k_groups, 1, 16)] = scale_h;

            for sub in 0..subs_per_group {
                let base = sub * pack_per_u32;
                let word = pack_word(&grp[base..base + pack_per_u32], inv_scale);
                qweight[tiled_index(row, kg, sub, num_k_groups, subs_per_group, 16)] = word;
            }
        }
    }
    Ok((qweight, scales))
}

pub(crate) fn ref_gemm_tiled_g128(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u16],
    (m, n, k): (usize, usize, usize),
    pack_per_u32: usize,
    decode_lane: impl Fn(u32, usize) -> f64,
) -> Result<Vec<f32>, CoreError> {
    validate_tiled_shape(n, k, 16, 128, G128_SHAPE_ERR)?;
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    check_len_eq("qweight", qweight.len(), n * k / pack_per_u32)?;
    check_len_eq("scales", scales.len(), n * (k / 128))?;

    let num_k_groups = k / 128;
    let subs_per_group = 128 / pack_per_u32;
    let mut y_out = vec![0.0f32; m * n];

    for row_m in 0..m {
        let x_row = &x_f16[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let mut total = 0.0f64;
            for kg in 0..num_k_groups {
                let s = f64::from(f16_bits_to_f32(
                    scales[tiled_index(col_n, kg, 0, num_k_groups, 1, 16)],
                ));
                let mut grp_sum = 0.0f64;
                for sub in 0..subs_per_group {
                    let packed =
                        qweight[tiled_index(col_n, kg, sub, num_k_groups, subs_per_group, 16)];
                    let k_base = kg * 128 + sub * pack_per_u32;
                    for j in 0..pack_per_u32 {
                        grp_sum +=
                            decode_lane(packed, j) * f64::from(f16_bits_to_f32(x_row[k_base + j]));
                    }
                }
                total += grp_sum * s;
            }
            y_out[row_m * n + col_n] = total as f32;
        }
    }
    Ok(y_out)
}

macro_rules! impl_tiled_spec_base {
    ($spec:ident, $group_size:expr, $pack_per_u32:expr, $scale_count_fn:ident, $scale_elem:ty, $qw_subs:ident) => {
        impl $spec {
            /// Number of `K` elements sharing a single block scale.
            pub const GROUP_SIZE: usize = $group_size;
            /// Number of quantized weights packed into each `u32`.
            pub const PACK_PER_U32: usize = $pack_per_u32;
            /// Number of `u32` sub-blocks per group.
            pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
            /// Output-channel tile width (`16` rows).
            pub const TILE_N: usize = 16;

            /// Total `u32` elements in the packed `qweight` buffer for an `[n, k]` matrix.
            #[must_use]
            pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
                n * k / Self::PACK_PER_U32
            }

            /// Total scale elements for an `[n, k]` matrix.
            #[must_use]
            pub const fn $scale_count_fn(n: usize, k: usize) -> usize {
                n * (k / Self::GROUP_SIZE)
            }

            /// Combined byte size of `qweight` and `scales` for an `[n, k]` matrix.
            #[must_use]
            pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
                Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>()
                    + Self::$scale_count_fn(n, k) * core::mem::size_of::<$scale_elem>()
            }

            /// Linear `u32` index into `qweight` for `(n, k_block, k_sub)`.
            #[must_use]
            pub const fn qweight_index(
                n: usize,
                k_blk: usize,
                k_sub: usize,
                num_k: usize,
            ) -> usize {
                crate::quant::tiled_index(n, k_blk, k_sub, num_k, Self::$qw_subs, Self::TILE_N)
            }
        }
    };
}

macro_rules! impl_g128_spec {
    ($spec:ident, $pack_per_u32:expr) => {
        crate::quant::impl_tiled_spec_base!(
            $spec,
            128,
            $pack_per_u32,
            scale_f16_count,
            u16,
            SUBS_PER_GROUP
        );
        impl $spec {
            /// Linear `u16` index into `scales` for `(n, k_group)`.
            #[must_use]
            pub const fn scale_index(n: usize, k_group: usize, num_k_groups: usize) -> usize {
                crate::quant::tiled_index(n, k_group, 0, num_k_groups, 1, Self::TILE_N)
            }
        }
    };
}

macro_rules! impl_fp4_spec {
    ($spec:ident, $group_size:expr) => {
        crate::quant::impl_tiled_spec_base!(
            $spec,
            $group_size,
            8,
            scale_u8_count,
            u8,
            SUBS_PER_KBLOCK
        );
        impl $spec {
            /// Tiled `K` block width (`64`).
            pub const K_BLOCK: usize = 64;
            /// Number of groups per `K_BLOCK`.
            pub const GROUPS_PER_KBLOCK: usize = Self::K_BLOCK / Self::GROUP_SIZE;
            /// Number of `u32` sub-blocks per `K_BLOCK` (`8`).
            pub const SUBS_PER_KBLOCK: usize = Self::K_BLOCK / Self::PACK_PER_U32;

            /// Linear `u8` index into `scales` for `(n, k_blk64, g)`.
            #[must_use]
            pub const fn scale_index(n: usize, k_blk64: usize, g: usize, num_k: usize) -> usize {
                crate::quant::tiled_index(
                    n,
                    k_blk64,
                    g,
                    num_k,
                    Self::GROUPS_PER_KBLOCK,
                    Self::TILE_N,
                )
            }
        }
    };
}

pub(crate) use {impl_fp4_spec, impl_g128_spec, impl_tiled_spec_base};
