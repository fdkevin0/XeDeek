//! Quantization packing, unpacking, and reference GEMM/GEMV layouts (`w4a16`, `w4a16_g32_asym`, `w3a16`, `nvfp4`, `mxfp4`, `mxfp8`, `q5_k`, `q6_k`, `lowbit`, `q8`, `kv_q4`).

pub mod kv_q4;
pub mod lowbit;
pub mod lowbit_luts;
pub mod mxfp4;
pub mod mxfp8;
pub mod nvfp4;
pub mod q5_k;
pub mod q6_k;
pub mod q8;
pub mod w3a16;
pub mod w4a16;
pub mod w4a16_g32_asym;

use half::f16;

use crate::CoreError;

/// Standard 16-entry OCP MX FP4 E2M1 lookup table (`0..=15`).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an `f32` to IEEE-754 binary16 bits using round-to-nearest-even.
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

/// Computes a symmetric FP16 group scale and its reciprocal `inv_scale` (`0.0` if scale is zero).
#[must_use]
#[inline]
pub fn sym_f16_scale(vals: &[f32], qmax: f32) -> (u16, f32) {
    let max_abs = slice_amax(vals);
    let scale_h = f32_to_f16_bits(if max_abs > 0.0 { max_abs / qmax } else { 0.0 });
    (scale_h, inv_pos(f16_bits_to_f32(scale_h)))
}

#[inline]
pub(crate) fn quantize_g128_group_into_tile(
    grp: &[f32],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    (kg, lane): (usize, usize),
    qmax: f32,
    pack_per_u32: usize,
    pack_word: impl Fn(&[f32], f32) -> u32,
) {
    let (scale_h, inv_scale) = sym_f16_scale(grp, qmax);
    sc_tile[kg * 16 + lane] = scale_h;
    let subs_per_group = 128 / pack_per_u32;
    for sub in 0..subs_per_group {
        let base = sub * pack_per_u32;
        qw_tile[(kg * subs_per_group + sub) * 16 + lane] =
            pack_word(&grp[base..base + pack_per_u32], inv_scale);
    }
}

pub(crate) fn quantize_pack_tiled_g128(
    src_row_major: &[f32],
    (n, k): (usize, usize),
    pack_per_u32: usize,
    quantize_group: impl Fn(&[f32], &mut [u32], &mut [u16], usize, usize),
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    validate_tiled_shape(n, k, 16, 128, G128_SHAPE_ERR)?;
    check_len_eq("src_row_major", src_row_major.len(), n * k)?;

    let num_k_groups = k / 128;
    let qw_per_tile = num_k_groups * (128 / pack_per_u32) * 16;
    let sc_per_tile = num_k_groups * 16;
    let mut qweight = vec![0u32; n * k / pack_per_u32];
    let mut scales = vec![0u16; n * num_k_groups];

    for (nt, (qw_tile, sc_tile)) in qweight
        .chunks_mut(qw_per_tile)
        .zip(scales.chunks_mut(sc_per_tile))
        .enumerate()
    {
        for lane in 0..16 {
            let row = nt * 16 + lane;
            let row_slice = &src_row_major[row * k..(row + 1) * k];
            for kg in 0..num_k_groups {
                quantize_group(
                    &row_slice[kg * 128..(kg + 1) * 128],
                    qw_tile,
                    sc_tile,
                    kg,
                    lane,
                );
            }
        }
    }
    Ok((qweight, scales))
}

pub(crate) fn dequantize_unpack_tiled_g128(
    qweight: &[u32],
    scales: &[u16],
    (n, k): (usize, usize),
    pack_per_u32: usize,
    decode_lane: impl Fn(u32, usize) -> f32,
) -> Result<Vec<f32>, CoreError> {
    validate_tiled_shape(n, k, 16, 128, G128_SHAPE_ERR)?;
    check_len_eq("qweight", qweight.len(), n * k / pack_per_u32)?;
    check_len_eq("scales", scales.len(), n * (k / 128))?;

    let num_k_groups = k / 128;
    let subs_per_group = 128 / pack_per_u32;
    let mut dst = vec![0.0f32; n * k];

    for row in 0..n {
        let row_slice = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_k_groups {
            let s = f16_bits_to_f32(scales[tiled_index(row, kg, 0, num_k_groups, 1, 16)]);
            let grp = &mut row_slice[kg * 128..(kg + 1) * 128];
            for sub in 0..subs_per_group {
                let packed = qweight[tiled_index(row, kg, sub, num_k_groups, subs_per_group, 16)];
                let base = sub * pack_per_u32;
                for j in 0..pack_per_u32 {
                    grp[base + j] = decode_lane(packed, j) * s;
                }
            }
        }
    }
    Ok(dst)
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
    ($spec:ident, $scale_count_fn:ident, $scale_elem:ty, $qw_subs:ident) => {
        impl $spec {
            /// Number of `u32` sub-blocks per group.
            pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;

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

macro_rules! impl_kquant_byte_spec {
    ($spec:ident, $sub_fn:ident, $sub_stride:ident) => {
        impl $spec {
            /// Total `u32` elements in `qweight` for an `[n, k]` matrix.
            #[must_use]
            pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
                (n / Self::TILE_N) * (k / Self::GROUP_SIZE) * Self::U32_PER_TILE_GROUP
            }

            /// Total `u8` scale bytes for an `[n, k]` matrix.
            #[must_use]
            pub const fn scale_u8_count(n: usize, k: usize) -> usize {
                (n / Self::TILE_N) * (k / Self::GROUP_SIZE) * Self::SCALE_U8_PER_TILE_GROUP
            }

            /// Combined byte size of `qweight` and `scales`.
            #[must_use]
            pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
                Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>()
                    + Self::scale_u8_count(n, k)
            }

            /// Base `u32` offset in `qweight` for `(n_tile, k_group, sub)`.
            #[must_use]
            pub const fn $sub_fn(
                n_tile: usize,
                k_group: usize,
                sub: usize,
                num_k_groups: usize,
            ) -> usize {
                (n_tile * num_k_groups + k_group) * Self::U32_PER_TILE_GROUP
                    + sub * Self::$sub_stride
            }

            /// Base `u8` offset in `scales` for `(n_tile, k_group)`.
            #[must_use]
            pub const fn block_scale_base(
                n_tile: usize,
                k_group: usize,
                num_k_groups: usize,
            ) -> usize {
                (n_tile * num_k_groups + k_group) * Self::SCALE_U8_PER_TILE_GROUP
            }
        }
    };
}

macro_rules! impl_g128_spec {
    ($spec:ident) => {
        crate::quant::impl_tiled_spec_base!($spec, scale_f16_count, u16, SUBS_PER_GROUP);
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
    ($spec:ident) => {
        crate::quant::impl_tiled_spec_base!($spec, scale_u8_count, u8, SUBS_PER_KBLOCK);
        impl $spec {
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

pub(crate) use {impl_fp4_spec, impl_g128_spec, impl_kquant_byte_spec, impl_tiled_spec_base};
