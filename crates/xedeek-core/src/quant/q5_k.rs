//! Unified `Q5_K` (`5.625 bpw`, GGUF 5-bit asymmetric super-block-256) tiled layout for ESIMD and XMX DPAS.

use crate::quant::{check_len_eq, f16_bits_to_f32, ref_gemm_f16_x_f32_w, validate_tiled_shape};
use crate::CoreError;

const Q5_K_SHAPE_ERR: &str = "Q5_K requires N % 16 == 0, K % 256 == 0, and N,K > 0";

/// Layout constants and index math for `Q5_K` (`w = d * sc6 * q5 - dmin * m6`, `q5 in 0..=31`).
///
/// - `qweight`: `[N / 16, K / 256, 8, 5, 16]` `u32` (`640 u32` = `2560 B` per `(n_tile, k_group)`).
///   Each of the `8` sub-blocks (`32` weights) stores 5 lane-coalesced planes:
///   - planes `0..4`: `lo4_0..lo4_3[16]` (low 4 bits of weights `0..32`, 8 nibbles LSB-first per `u32`)
///   - plane `4`: `hi1[16]` (bit `j` = bit 4 of weight `j in 0..32`)
/// - `scales`: `[N / 16, K / 256, 320]` `u8`:
///   - bytes `0..32`: `d_f16[0..16]` (16 raw little-endian `f16` super-block scales)
///   - bytes `32..64`: `dmin_f16[0..16]` (16 raw little-endian `f16` super-block min scales)
///   - bytes `64..320`: `8` sub-blocks × `[sc6[0..16], m6[0..16]]` (unpacked 6-bit unsigned bytes)
pub struct Q5KSpec;

impl Q5KSpec {
    /// Super-block width along `K` (`256`).
    pub const GROUP_SIZE: usize = 256;
    /// Tiled `K` block width (`256`).
    pub const K_BLOCK: usize = 256;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Number of 32-element sub-blocks per `Q5_K` super-block (`8`).
    pub const SUBBLOCKS_PER_BLOCK: usize = 8;
    /// `u32` words per `(n_tile, subblock)` (`5 * 16 = 80`).
    pub const U32_PER_SUBBLOCK: usize = 80;
    /// `u32` words per `(n_tile, k_group)` (`8 * 80 = 640` = `2560 B`).
    pub const U32_PER_TILE_GROUP: usize = Self::SUBBLOCKS_PER_BLOCK * Self::U32_PER_SUBBLOCK;
    /// Byte size of packed scales (`d_f16[16]`, `dmin_f16[16]`, `8 × [sc6[16], m6[16]]`) (`320 B`).
    pub const SCALE_U8_PER_TILE_GROUP: usize = 320;
    /// Raw GGUF `block_q5_K` byte size (`176 B`).
    pub const GGUF_BLOCK_BYTES: usize = 176;
}

crate::quant::impl_kquant_byte_spec!(Q5KSpec, subblock_qweight_base, U32_PER_SUBBLOCK);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 256 == 0`.
pub fn validate_q5_k_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(n, k, Q5KSpec::TILE_N, Q5KSpec::GROUP_SIZE, Q5_K_SHAPE_ERR)
}

/// Unpacks 6-bit `(sc6, m6)` for sub-block `j in 0..8` from GGUF `block_q5_K` `scales[12]`.
#[must_use]
#[inline]
pub const fn unpack_k4_scale_min(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Zero-float bit-level repack of one 176-byte GGUF `block_q5_K` into a `TILE_N = 16` tile slice
/// at `(kg, lane)`.
#[inline]
pub fn pack_q5_k_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Q5KSpec::GGUF_BLOCK_BYTES);
    let sc12: &[u8; 12] = blk[4..16].try_into().expect("12-byte Q5_K scales");
    let qh = &blk[16..48];
    let ql = &blk[48..176];

    let sc_base = kg * Q5KSpec::SCALE_U8_PER_TILE_GROUP;
    sc_tile[sc_base + 2 * lane] = blk[0];
    sc_tile[sc_base + 2 * lane + 1] = blk[1];
    sc_tile[sc_base + 32 + 2 * lane] = blk[2];
    sc_tile[sc_base + 32 + 2 * lane + 1] = blk[3];

    let qw_blk_base = kg * Q5KSpec::U32_PER_TILE_GROUP;
    for sub in 0..Q5KSpec::SUBBLOCKS_PER_BLOCK {
        let (sc6, m6) = unpack_k4_scale_min(sub, sc12);
        let sub_sc_base = sc_base + 64 + sub * 32;
        sc_tile[sub_sc_base + lane] = sc6;
        sc_tile[sub_sc_base + Q5KSpec::TILE_N + lane] = m6;

        let chunk64 = sub / 2;
        let shift = (sub & 1) * 4;
        let q_bytes = &ql[chunk64 * 32..(chunk64 + 1) * 32];
        let mut lo4 = [0u32; 4];
        let mut hi1 = 0u32;
        for l in 0..32 {
            let nib = u32::from((q_bytes[l] >> shift) & 0x0F);
            lo4[l / 8] |= nib << (4 * (l % 8));
            let hb = u32::from((qh[l] >> sub) & 1);
            hi1 |= hb << l;
        }

        let sb_base = qw_blk_base + sub * Q5KSpec::U32_PER_SUBBLOCK;
        for (p, word) in lo4.into_iter().enumerate() {
            qw_tile[sb_base + p * Q5KSpec::TILE_N + lane] = word;
        }
        qw_tile[sb_base + 4 * Q5KSpec::TILE_N + lane] = hi1;
    }
}

/// Zero-float pure bit-level repack of contiguous GGUF `Q5_K` rows `[n, k]` into canonical
/// `TILE_N = 16` `(qweight, scales)` buffers.
pub fn pack_q5_k_from_gguf_rows(
    raw_blocks: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_q5_k_shape(n, k)?;
    let num_groups = k / Q5KSpec::GROUP_SIZE;
    let row_bytes = num_groups * Q5KSpec::GGUF_BLOCK_BYTES;
    check_len_eq("raw_q5_k_blocks", raw_blocks.len(), n * row_bytes)?;

    let qw_tile_stride = num_groups * Q5KSpec::U32_PER_TILE_GROUP;
    let sc_tile_stride = num_groups * Q5KSpec::SCALE_U8_PER_TILE_GROUP;
    let mut qw = vec![0u32; Q5KSpec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Q5KSpec::scale_u8_count(n, k)];

    for (nt, (qw_tile, sc_tile)) in qw
        .chunks_exact_mut(qw_tile_stride)
        .zip(sc.chunks_exact_mut(sc_tile_stride))
        .enumerate()
    {
        for lane in 0..Q5KSpec::TILE_N {
            let row = nt * Q5KSpec::TILE_N + lane;
            let row_slice = &raw_blocks[row * row_bytes..(row + 1) * row_bytes];
            for (kg, blk) in row_slice
                .as_chunks::<{ Q5KSpec::GGUF_BLOCK_BYTES }>()
                .0
                .iter()
                .enumerate()
            {
                pack_q5_k_block_into_tile(blk, qw_tile, sc_tile, kg, lane);
            }
        }
    }
    Ok((qw, sc))
}

/// Unpacks tiled `Q5_K` `(qweight, scales)` buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_q5_k(
    qweight: &[u32],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_q5_k_shape(n, k)?;
    check_len_eq(
        "q5_k_qweight",
        qweight.len(),
        Q5KSpec::qweight_u32_count(n, k),
    )?;
    check_len_eq("q5_k_scales", scales.len(), Q5KSpec::scale_u8_count(n, k))?;

    let num_groups = k / Q5KSpec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];
    for row in 0..n {
        let nt = row / Q5KSpec::TILE_N;
        let lane = row % Q5KSpec::TILE_N;
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_groups {
            let sc_base = Q5KSpec::block_scale_base(nt, kg, num_groups);
            let d = f16_bits_to_f32(u16::from_le_bytes([
                scales[sc_base + 2 * lane],
                scales[sc_base + 2 * lane + 1],
            ]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([
                scales[sc_base + 32 + 2 * lane],
                scales[sc_base + 32 + 2 * lane + 1],
            ]));
            for sub in 0..Q5KSpec::SUBBLOCKS_PER_BLOCK {
                let sub_sc_base = sc_base + 64 + sub * 32;
                let ds = d * f32::from(scales[sub_sc_base + lane]);
                let dm = dmin * f32::from(scales[sub_sc_base + Q5KSpec::TILE_N + lane]);
                let sb_base = Q5KSpec::subblock_qweight_base(nt, kg, sub, num_groups);
                let hi1 = qweight[sb_base + 4 * Q5KSpec::TILE_N + lane];
                let k_base = kg * Q5KSpec::GROUP_SIZE + sub * 32;
                for p in 0..4 {
                    let lo4 = qweight[sb_base + p * Q5KSpec::TILE_N + lane];
                    for j in 0..8 {
                        let idx = p * 8 + j;
                        let q = ((lo4 >> (4 * j)) & 0x0F) | (((hi1 >> idx) & 1) << 4);
                        out_row[k_base + idx] = ds * (q as f32) - dm;
                    }
                }
            }
        }
    }
    Ok(dst)
}

/// Exact CPU FP64-accumulated reference GEMM `Y[m, n] = X_f16[m, k] * W_q5_k^T`.
pub fn ref_gemm_q5_k(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_q5_k requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_q5_k(qweight, scales, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16_bits;

    fn make_gguf_q5_k_blocks(n: usize, k: usize) -> Vec<u8> {
        let nb = n * (k / 256);
        let mut raw = vec![0u8; nb * 176];
        for b in 0..nb {
            let blk = &mut raw[b * 176..(b + 1) * 176];
            let d = f32_to_f16_bits(0.03125 * (1.0 + (b % 4) as f32));
            let dmin = f32_to_f16_bits(0.015625 * (1.0 + (b % 3) as f32));
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for (i, byte) in blk[4..176].iter_mut().enumerate() {
                *byte = ((b * 23 + i * 19 + 11) & 0xFF) as u8;
            }
        }
        raw
    }

    fn ref_dequant_gguf_q5_k(raw: &[u8], n: usize, k: usize) -> Vec<f32> {
        let ng = k / 256;
        let mut out = vec![0.0f32; n * k];
        for row in 0..n {
            for kg in 0..ng {
                let blk = &raw[(row * ng + kg) * 176..(row * ng + kg + 1) * 176];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc12: &[u8; 12] = blk[4..16].try_into().expect("scales");
                let qh = &blk[16..48];
                let ql = &blk[48..176];
                for chunk64 in 0..4 {
                    let (sc0, m0) = unpack_k4_scale_min(2 * chunk64, sc12);
                    let (sc1, m1) = unpack_k4_scale_min(2 * chunk64 + 1, sc12);
                    let (d1, min1) = (d * f32::from(sc0), dmin * f32::from(m0));
                    let (d2, min2) = (d * f32::from(sc1), dmin * f32::from(m1));
                    let u1 = 1u8 << (2 * chunk64);
                    let u2 = 2u8 << (2 * chunk64);
                    let q = &ql[chunk64 * 32..(chunk64 + 1) * 32];
                    let y = &mut out[row * k + kg * 256 + chunk64 * 64..][..64];
                    for l in 0..32 {
                        let h0 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let h1 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        y[l] = d1 * f32::from((q[l] & 0x0F) + h0) - min1;
                        y[l + 32] = d2 * f32::from((q[l] >> 4) + h1) - min2;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn q5_k_spec_and_gguf_zero_float_bit_exact_roundtrip() {
        assert_eq!(Q5KSpec::GROUP_SIZE, 256);
        assert_eq!(Q5KSpec::TILE_N, 16);
        assert_eq!(Q5KSpec::U32_PER_TILE_GROUP, 640);
        assert_eq!(Q5KSpec::SCALE_U8_PER_TILE_GROUP, 320);
        assert_eq!(
            Q5KSpec::total_weight_bytes(32, 512),
            2 * 2 * (640 * 4 + 320)
        );

        let (n, k) = (32usize, 512usize);
        let raw = make_gguf_q5_k_blocks(n, k);
        let (qw, sc) = pack_q5_k_from_gguf_rows(&raw, n, k).expect("pack q5_k");
        let unpacked = dequantize_unpack_q5_k(&qw, &sc, n, k).expect("unpack q5_k");
        let expected = ref_dequant_gguf_q5_k(&raw, n, k);
        assert_eq!(unpacked, expected);

        let x_f16: Vec<u16> = (0..(2 * k))
            .map(|i| f32_to_f16_bits(((i % 21) as f32 - 10.0) * 0.0625))
            .collect();
        let y = ref_gemm_q5_k(&x_f16, &qw, &sc, 2, n, k).expect("ref_gemm");
        assert_eq!(y, ref_gemm_f16_x_f32_w(&x_f16, &expected, 2, n, k));
        assert!(validate_q5_k_shape(16, 256).is_ok());
        assert!(validate_q5_k_shape(16, 128).is_err());
    }
}
