//! Unified `W4A16_G32_ASYM` (`5.00 bpw`, unsigned INT4 `0..=15` + FP16 `(scale, min)` group-32)
//! tiled layout for Intel Arc ESIMD/XMX and x86 AVX-512/AVX2 kernels.

use crate::quant::{
    check_len_eq, f16_bits_to_f32, f32_to_f16_bits, inv_pos, tiled_index, validate_tiled_shape,
};
use crate::CoreError;

const G32_ASYM_SHAPE_ERR: &str = "W4A16_G32_ASYM requires N % 16 == 0, K % 32 == 0, and N,K > 0";

/// Layout constants and index math for `W4A16_G32_ASYM` (`w = u * d + m`, `u in 0..=15`).
///
/// - `qweight`: `[N / 16, ceil(K / 64), 8, 16]` `u32` (8 unsigned 4-bit nibbles LSB-first per `u32`;
///   trailing 32 `K` columns are zero-padded when `K % 64 == 32`).
/// - `scale_min`: `[N / 16, padded_k / 32, 32]` `u16` (`f16` bits laid out `[d[0..16], m[0..16]]`,
///   `64 B` per `(n_tile, k_group)`).
pub struct W4A16G32AsymSpec;

impl W4A16G32AsymSpec {
    /// Number of `K` elements sharing an FP16 `(scale, min)` pair (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Tiled `K` block width (`64`, pairing 2 groups of 32).
    pub const K_BLOCK: usize = 64;
    /// Number of `G=32` groups per `K_BLOCK = 64` (`2`).
    pub const GROUPS_PER_KBLOCK: usize = Self::K_BLOCK / Self::GROUP_SIZE;
    /// Number of unsigned 4-bit weights packed LSB-first into each `u32` (`8`).
    pub const PACK_PER_U32: usize = 8;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Number of `u32` sub-blocks per `G=32` group (`4`).
    pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
    /// Number of `u32` sub-blocks per `K_BLOCK = 64` (`8`).
    pub const SUBS_PER_KBLOCK: usize = Self::K_BLOCK / Self::PACK_PER_U32;
    /// `u32` words in `qweight` per `(n_tile, k_group)` (`64` = `256 B`).
    pub const U32_PER_TILE_GROUP: usize = 64;
    /// `u32` words in `qweight` per `(n_tile, k_block)` (`128` = `512 B`).
    pub const U32_PER_TILE_KBLOCK: usize = 128;
    /// `f16` (`u16`) elements in `scale_min` per `(n_tile, k_group)` (`32` = `[d[16], m[16]]` = `64 B`).
    pub const SCALE_MIN_F16_PER_TILE_GROUP: usize = 32;
    /// `f16` (`u16`) elements in `scale_min` per `(n_tile, k_block)` (`64` = `128 B`).
    pub const SCALE_MIN_F16_PER_TILE_KBLOCK: usize = 64;

    /// Number of `K_BLOCK = 64` blocks along `K` (`ceil(k / 64)`).
    #[must_use]
    pub const fn num_k_blocks(k: usize) -> usize {
        k.div_ceil(Self::K_BLOCK)
    }

    /// `K` padded up to a multiple of `K_BLOCK = 64`.
    #[must_use]
    pub const fn padded_k(k: usize) -> usize {
        Self::num_k_blocks(k) * Self::K_BLOCK
    }

    /// Unpadded `G=32` group count along `K` (`k / 32`).
    #[must_use]
    pub const fn active_k_groups(k: usize) -> usize {
        k / Self::GROUP_SIZE
    }

    /// Padded `G=32` group count along `K` (`2 * ceil(k / 64)`).
    #[must_use]
    pub const fn padded_k_groups(k: usize) -> usize {
        Self::num_k_blocks(k) * Self::GROUPS_PER_KBLOCK
    }

    /// Per-`N`-tile `u32` stride in `qweight` for reduction width `k`.
    #[must_use]
    pub const fn qweight_tile_u32_stride(k: usize) -> usize {
        Self::num_k_blocks(k) * Self::U32_PER_TILE_KBLOCK
    }

    /// Per-`N`-tile `u16` (`f16`) stride in `scale_min` for reduction width `k`.
    #[must_use]
    pub const fn scale_min_tile_f16_stride(k: usize) -> usize {
        Self::padded_k_groups(k) * Self::SCALE_MIN_F16_PER_TILE_GROUP
    }

    /// Total `u32` elements in `qweight` for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
        (n / Self::TILE_N) * Self::qweight_tile_u32_stride(k)
    }

    /// Total `f16` (`u16`) elements in `scale_min` (`d` + `m`) for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_min_f16_count(n: usize, k: usize) -> usize {
        (n / Self::TILE_N) * Self::scale_min_tile_f16_stride(k)
    }

    /// Alias of [`Self::scale_min_f16_count`] matching `scale_f16_count` conventions.
    #[must_use]
    pub const fn scale_f16_count(n: usize, k: usize) -> usize {
        Self::scale_min_f16_count(n, k)
    }

    /// Byte size of `qweight` for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_bytes(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>()
    }

    /// Byte size of `scale_min` for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_min_bytes(n: usize, k: usize) -> usize {
        Self::scale_min_f16_count(n, k) * core::mem::size_of::<u16>()
    }

    /// Combined byte size of `qweight` and `scale_min` for an `[n, k]` matrix (`5.00 bpw` when `k % 64 == 0`).
    #[must_use]
    pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
        Self::qweight_bytes(n, k) + Self::scale_min_bytes(n, k)
    }

    /// Linear `u32` index into `qweight` for `(n, k_group, sub_in_group)` (`sub_in_group in 0..4`).
    #[must_use]
    pub const fn qweight_index(
        n: usize,
        k_group: usize,
        sub_in_group: usize,
        padded_k_groups: usize,
    ) -> usize {
        tiled_index(
            n,
            k_group,
            sub_in_group,
            padded_k_groups,
            Self::SUBS_PER_GROUP,
            Self::TILE_N,
        )
    }

    /// Linear `u32` index into `qweight` for `(n, k_block64, sub_in_kblock)` (`sub_in_kblock in 0..8`).
    #[must_use]
    pub const fn qweight_kblock_index(
        n: usize,
        k_block: usize,
        sub_in_kblock: usize,
        num_k_blocks: usize,
    ) -> usize {
        tiled_index(
            n,
            k_block,
            sub_in_kblock,
            num_k_blocks,
            Self::SUBS_PER_KBLOCK,
            Self::TILE_N,
        )
    }

    /// Linear `u16` index of `d` (scale) in `scale_min` for `(n, k_group)`.
    #[must_use]
    pub const fn scale_index(n: usize, k_group: usize, padded_k_groups: usize) -> usize {
        tiled_index(n, k_group, 0, padded_k_groups, 2, Self::TILE_N)
    }

    /// Linear `u16` index of `m` (min) in `scale_min` for `(n, k_group)`.
    #[must_use]
    pub const fn min_index(n: usize, k_group: usize, padded_k_groups: usize) -> usize {
        tiled_index(n, k_group, 1, padded_k_groups, 2, Self::TILE_N)
    }
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 32 == 0`.
pub fn validate_w4a16_g32_asym_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        W4A16G32AsymSpec::TILE_N,
        W4A16G32AsymSpec::GROUP_SIZE,
        G32_ASYM_SHAPE_ERR,
    )
}

/// Packs 4 pre-encoded `u32` nibble words (`32` LSB-first unsigned nibbles) and `(d_f16, m_f16)`
/// directly into a `TILE_N = 16` tile slice at `(kg, lane)`.
#[inline]
pub fn pack_w4a16_g32_asym_words_into_tile(
    words: [u32; W4A16G32AsymSpec::SUBS_PER_GROUP],
    d_f16: u16,
    m_f16: u16,
    qw_tile: &mut [u32],
    sm_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    let sm_base = kg * W4A16G32AsymSpec::SCALE_MIN_F16_PER_TILE_GROUP;
    sm_tile[sm_base + lane] = d_f16;
    sm_tile[sm_base + W4A16G32AsymSpec::TILE_N + lane] = m_f16;
    let qw_base = kg * W4A16G32AsymSpec::U32_PER_TILE_GROUP;
    for (sub, word) in words.into_iter().enumerate() {
        qw_tile[qw_base + sub * W4A16G32AsymSpec::TILE_N + lane] = word;
    }
}

/// Packs 32 unsigned 4-bit values (`0..=15`) and `(d_f16, m_f16)` into a `TILE_N = 16` tile slice.
#[inline]
pub fn pack_w4a16_g32_asym_nibbles_into_tile(
    u_nibbles: &[u8; W4A16G32AsymSpec::GROUP_SIZE],
    d_f16: u16,
    m_f16: u16,
    qw_tile: &mut [u32],
    sm_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    let words: [u32; W4A16G32AsymSpec::SUBS_PER_GROUP] = core::array::from_fn(|sub| {
        let base = sub * W4A16G32AsymSpec::PACK_PER_U32;
        (0..W4A16G32AsymSpec::PACK_PER_U32).fold(0u32, |acc, j| {
            acc | (u32::from(u_nibbles[base + j] & 0x0F) << (4 * j))
        })
    });
    pack_w4a16_g32_asym_words_into_tile(words, d_f16, m_f16, qw_tile, sm_tile, kg, lane);
}

/// Quantizes one 32-element FP32 group (`w = u * d + m`, `u in 0..=15`) directly into a `TILE_N = 16` tile slice.
#[inline]
pub fn quantize_w4a16_g32_asym_group_into_tile(
    grp: &[f32],
    qw_tile: &mut [u32],
    sm_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(grp.len(), W4A16G32AsymSpec::GROUP_SIZE);
    let (w_min, w_max) = grp
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
            (mn.min(v), mx.max(v))
        });
    let m_h = f32_to_f16_bits(if w_min.is_finite() { w_min } else { 0.0 });
    let span = w_max - w_min;
    let d_h = f32_to_f16_bits(if span > 0.0 && span.is_finite() {
        span / 15.0
    } else {
        0.0
    });
    let m = f16_bits_to_f32(m_h);
    let inv_d = inv_pos(f16_bits_to_f32(d_h));
    let words: [u32; W4A16G32AsymSpec::SUBS_PER_GROUP] = core::array::from_fn(|sub| {
        let base = sub * W4A16G32AsymSpec::PACK_PER_U32;
        (0..W4A16G32AsymSpec::PACK_PER_U32).fold(0u32, |acc, j| {
            let u = (((grp[base + j] - m) * inv_d).round_ties_even() as i32).clamp(0, 15) as u32;
            acc | ((u & 0x0F) << (4 * j))
        })
    });
    pack_w4a16_g32_asym_words_into_tile(words, d_h, m_h, qw_tile, sm_tile, kg, lane);
}

/// Quantizes and packs row-major FP32 `W[n, k]` into tiled `(qweight, scale_min)` buffers.
///
/// Supports any `k % 32 == 0`, zero-padding trailing 32 columns when `k % 64 == 32`.
pub fn quantize_pack_w4a16_g32_asym(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    validate_w4a16_g32_asym_shape(n, k)?;
    check_len_eq("src_row_major", src_row_major.len(), n * k)?;

    let active_kg = W4A16G32AsymSpec::active_k_groups(k);
    let qw_per_tile = W4A16G32AsymSpec::qweight_tile_u32_stride(k);
    let sm_per_tile = W4A16G32AsymSpec::scale_min_tile_f16_stride(k);
    let mut qweight = vec![0u32; W4A16G32AsymSpec::qweight_u32_count(n, k)];
    let mut scale_min = vec![0u16; W4A16G32AsymSpec::scale_min_f16_count(n, k)];

    for (nt, (qw_tile, sm_tile)) in qweight
        .chunks_exact_mut(qw_per_tile)
        .zip(scale_min.chunks_exact_mut(sm_per_tile))
        .enumerate()
    {
        for lane in 0..W4A16G32AsymSpec::TILE_N {
            let row = nt * W4A16G32AsymSpec::TILE_N + lane;
            let row_slice = &src_row_major[row * k..(row + 1) * k];
            for kg in 0..active_kg {
                let grp = &row_slice
                    [kg * W4A16G32AsymSpec::GROUP_SIZE..(kg + 1) * W4A16G32AsymSpec::GROUP_SIZE];
                quantize_w4a16_g32_asym_group_into_tile(grp, qw_tile, sm_tile, kg, lane);
            }
        }
    }
    Ok((qweight, scale_min))
}

/// Unpacks tiled `W4A16_G32_ASYM` `(qweight, scale_min)` buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_w4a16_g32_asym(
    qweight: &[u32],
    scale_min: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_w4a16_g32_asym_shape(n, k)?;
    check_len_eq(
        "w4a16_g32_asym_qweight",
        qweight.len(),
        W4A16G32AsymSpec::qweight_u32_count(n, k),
    )?;
    check_len_eq(
        "w4a16_g32_asym_scale_min",
        scale_min.len(),
        W4A16G32AsymSpec::scale_min_f16_count(n, k),
    )?;

    let active_kg = W4A16G32AsymSpec::active_k_groups(k);
    let padded_kg = W4A16G32AsymSpec::padded_k_groups(k);
    let mut dst = vec![0.0f32; n * k];

    for row in 0..n {
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..active_kg {
            let d = f16_bits_to_f32(scale_min[W4A16G32AsymSpec::scale_index(row, kg, padded_kg)]);
            let m = f16_bits_to_f32(scale_min[W4A16G32AsymSpec::min_index(row, kg, padded_kg)]);
            let grp_out = &mut out_row
                [kg * W4A16G32AsymSpec::GROUP_SIZE..(kg + 1) * W4A16G32AsymSpec::GROUP_SIZE];
            for sub in 0..W4A16G32AsymSpec::SUBS_PER_GROUP {
                let packed = qweight[W4A16G32AsymSpec::qweight_index(row, kg, sub, padded_kg)];
                let base = sub * W4A16G32AsymSpec::PACK_PER_U32;
                for j in 0..W4A16G32AsymSpec::PACK_PER_U32 {
                    let u = ((packed >> (4 * j)) & 0x0F) as f32;
                    grp_out[base + j] = u.mul_add(d, m);
                }
            }
        }
    }
    Ok(dst)
}

/// Interleaves pre-packed `W4A16_G32_ASYM` `gate` and `up` buffers tile-by-tile (`TILE_N = 16`):
/// `[gate_tile_0, up_tile_0, gate_tile_1, up_tile_1, ...]`.
pub fn interleave_w4a16_g32_asym_gate_up(
    gate_qw: &[u32],
    gate_sm: &[u16],
    up_qw: &[u32],
    up_sm: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), CoreError> {
    validate_w4a16_g32_asym_shape(inter, k)?;
    let expected_qw = W4A16G32AsymSpec::qweight_u32_count(inter, k);
    let expected_sm = W4A16G32AsymSpec::scale_min_f16_count(inter, k);
    check_len_eq("gate_qw", gate_qw.len(), expected_qw)?;
    check_len_eq("up_qw", up_qw.len(), expected_qw)?;
    check_len_eq("gate_sm", gate_sm.len(), expected_sm)?;
    check_len_eq("up_sm", up_sm.len(), expected_sm)?;

    let qw_stride = W4A16G32AsymSpec::qweight_tile_u32_stride(k);
    let sm_stride = W4A16G32AsymSpec::scale_min_tile_f16_stride(k);
    let num_tiles = inter / W4A16G32AsymSpec::TILE_N;
    let mut out_qw = Vec::with_capacity(2 * expected_qw);
    let mut out_sm = Vec::with_capacity(2 * expected_sm);

    for nt in 0..num_tiles {
        out_qw.extend_from_slice(&gate_qw[nt * qw_stride..(nt + 1) * qw_stride]);
        out_qw.extend_from_slice(&up_qw[nt * qw_stride..(nt + 1) * qw_stride]);
        out_sm.extend_from_slice(&gate_sm[nt * sm_stride..(nt + 1) * sm_stride]);
        out_sm.extend_from_slice(&up_sm[nt * sm_stride..(nt + 1) * sm_stride]);
    }
    Ok((out_qw, out_sm))
}

/// Reference FP64-accumulated GEMM: `Y[m, n] = X_f16[m, k] * W_dequant[n, k]^T`.
pub fn ref_gemm_w4a16_g32_asym(
    x_f16: &[u16],
    qweight: &[u32],
    scale_min: &[u16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_w4a16_g32_asym_shape(n, k)?;
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    check_len_eq(
        "w4a16_g32_asym_qweight",
        qweight.len(),
        W4A16G32AsymSpec::qweight_u32_count(n, k),
    )?;
    check_len_eq(
        "w4a16_g32_asym_scale_min",
        scale_min.len(),
        W4A16G32AsymSpec::scale_min_f16_count(n, k),
    )?;

    let active_kg = W4A16G32AsymSpec::active_k_groups(k);
    let padded_kg = W4A16G32AsymSpec::padded_k_groups(k);
    let mut y_out = vec![0.0f32; m * n];

    for row_m in 0..m {
        let x_row = &x_f16[row_m * k..(row_m + 1) * k];
        for col_n in 0..n {
            let mut total = 0.0f64;
            for kg in 0..active_kg {
                let d = f64::from(f16_bits_to_f32(
                    scale_min[W4A16G32AsymSpec::scale_index(col_n, kg, padded_kg)],
                ));
                let min_v = f64::from(f16_bits_to_f32(
                    scale_min[W4A16G32AsymSpec::min_index(col_n, kg, padded_kg)],
                ));
                let mut dot_ux = 0.0f64;
                let mut sum_x = 0.0f64;
                for sub in 0..W4A16G32AsymSpec::SUBS_PER_GROUP {
                    let packed =
                        qweight[W4A16G32AsymSpec::qweight_index(col_n, kg, sub, padded_kg)];
                    let k_base =
                        kg * W4A16G32AsymSpec::GROUP_SIZE + sub * W4A16G32AsymSpec::PACK_PER_U32;
                    for j in 0..W4A16G32AsymSpec::PACK_PER_U32 {
                        let u = f64::from((packed >> (4 * j)) & 0x0F);
                        let xv = f64::from(f16_bits_to_f32(x_row[k_base + j]));
                        dot_ux += u * xv;
                        sum_x += xv;
                    }
                }
                total += dot_ux * d + sum_x * min_v;
            }
            y_out[row_m * n + col_n] = total as f32;
        }
    }
    Ok(y_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::ref_gemm_f16_x_f32_w;

    #[test]
    fn spec_constants_and_k32_padding_math() {
        assert_eq!(W4A16G32AsymSpec::TILE_N, 16);
        assert_eq!(W4A16G32AsymSpec::K_BLOCK, 64);
        assert_eq!(W4A16G32AsymSpec::GROUP_SIZE, 32);
        assert_eq!(W4A16G32AsymSpec::PACK_PER_U32, 8);
        assert_eq!(W4A16G32AsymSpec::U32_PER_TILE_GROUP, 64);
        assert_eq!(W4A16G32AsymSpec::U32_PER_TILE_KBLOCK, 128);
        assert_eq!(W4A16G32AsymSpec::SCALE_MIN_F16_PER_TILE_GROUP, 32);

        // Aligned K % 64 == 0 -> exact 5.00 bpw (4096 * 2880 * 5 / 8 = 7,372,800 B).
        assert_eq!(W4A16G32AsymSpec::padded_k(2880), 2880);
        assert_eq!(W4A16G32AsymSpec::qweight_u32_count(4096, 2880), 1_474_560);
        assert_eq!(W4A16G32AsymSpec::scale_min_f16_count(4096, 2880), 737_280);
        assert_eq!(W4A16G32AsymSpec::total_weight_bytes(4096, 2880), 7_372_800);

        // Odd multiple of 32 (K = 96 -> padded_k = 128, active_k_groups = 3, padded_k_groups = 4).
        assert_eq!(W4A16G32AsymSpec::padded_k(96), 128);
        assert_eq!(W4A16G32AsymSpec::num_k_blocks(96), 2);
        assert_eq!(W4A16G32AsymSpec::active_k_groups(96), 3);
        assert_eq!(W4A16G32AsymSpec::padded_k_groups(96), 4);
        assert_eq!(W4A16G32AsymSpec::qweight_u32_count(32, 96), 2 * 2 * 128);
        assert_eq!(W4A16G32AsymSpec::scale_min_f16_count(32, 96), 2 * 4 * 32);

        // K-block index equivalence with K-group index.
        assert_eq!(
            W4A16G32AsymSpec::qweight_kblock_index(19, 1, 5, 2),
            W4A16G32AsymSpec::qweight_index(19, 3, 1, 4)
        );

        assert!(validate_w4a16_g32_asym_shape(16, 32).is_ok());
        assert!(validate_w4a16_g32_asym_shape(32, 96).is_ok());
        assert!(validate_w4a16_g32_asym_shape(15, 64).is_err());
        assert!(validate_w4a16_g32_asym_shape(16, 48).is_err());
        assert!(validate_w4a16_g32_asym_shape(0, 64).is_err());
    }

    #[test]
    fn lossless_nibble_pack_unpack_and_k96_padded_roundtrip() {
        let mut qw = vec![0u32; W4A16G32AsymSpec::qweight_u32_count(16, 32)];
        let mut sm = vec![0u16; W4A16G32AsymSpec::scale_min_f16_count(16, 32)];
        let nibbles: [u8; 32] = core::array::from_fn(|i| (i % 16) as u8);
        let d_h = f32_to_f16_bits(0.25);
        let m_h = f32_to_f16_bits(-1.5);
        pack_w4a16_g32_asym_nibbles_into_tile(&nibbles, d_h, m_h, &mut qw, &mut sm, 0, 0);
        pack_w4a16_g32_asym_nibbles_into_tile(&nibbles, d_h, m_h, &mut qw, &mut sm, 0, 15);

        // Trailing padded group (kg = 1) remains strictly zeroed.
        assert_eq!(qw[W4A16G32AsymSpec::qweight_index(0, 1, 0, 2)], 0);
        assert_eq!(sm[W4A16G32AsymSpec::scale_index(0, 1, 2)], 0);
        assert_eq!(sm[W4A16G32AsymSpec::min_index(0, 1, 2)], 0);

        let unpacked = dequantize_unpack_w4a16_g32_asym(&qw, &sm, 16, 32).unwrap();
        assert_eq!(unpacked.len(), 16 * 32);
        assert_eq!(unpacked[0], -1.5);
        assert_eq!(unpacked[1], -1.25);
        assert_eq!(unpacked[15], 15.0 * 0.25 - 1.5);
        assert_eq!(unpacked[15 * 32 + 15], 15.0 * 0.25 - 1.5);
    }

    #[test]
    fn quantize_unpack_ref_gemm_and_gate_up_interleave_parity() {
        let (m, n, k) = (3usize, 32usize, 96usize);
        let src: Vec<f32> = (0..(n * k))
            .map(|idx| (((idx * 17 + 5) % 31) as f32 - 19.0) * 0.0625)
            .collect();
        let (qw, sm) = quantize_pack_w4a16_g32_asym(&src, n, k).unwrap();
        let w_deq = dequantize_unpack_w4a16_g32_asym(&qw, &sm, n, k).unwrap();

        let max_quant_err = src
            .iter()
            .zip(w_deq.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(max_quant_err < 0.08, "max_quant_err={max_quant_err}");

        let x_f16: Vec<u16> = (0..(m * k))
            .map(|idx| f32_to_f16_bits((((idx * 13 + 3) % 23) as f32 - 11.0) * 0.125))
            .collect();
        let y_tiled = ref_gemm_w4a16_g32_asym(&x_f16, &qw, &sm, m, n, k).unwrap();
        let y_dense = ref_gemm_f16_x_f32_w(&x_f16, &w_deq, m, n, k);
        let max_gemm_diff = y_tiled
            .iter()
            .zip(y_dense.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(max_gemm_diff < 1e-4, "max_gemm_diff={max_gemm_diff}");

        let (up_qw, up_sm) = quantize_pack_w4a16_g32_asym(&w_deq, n, k).unwrap();
        let (gu_qw, gu_sm) =
            interleave_w4a16_g32_asym_gate_up(&qw, &sm, &up_qw, &up_sm, n, k).unwrap();
        let gu_deq = dequantize_unpack_w4a16_g32_asym(&gu_qw, &gu_sm, 2 * n, k).unwrap();
        assert_eq!(&gu_deq[0..16 * k], &w_deq[0..16 * k]);
        assert_eq!(&gu_deq[2 * 16 * k..3 * 16 * k], &w_deq[16 * k..32 * k]);
    }
}
