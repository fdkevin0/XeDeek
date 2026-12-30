//! Unified `Q6_K` (`6.5625 bpw`, GGUF 6-bit super-block-256) tiled layout for ESIMD and XMX DPAS.

use crate::quant::{check_len_eq, f16_bits_to_f32, ref_gemm_f16_x_f32_w, validate_tiled_shape};
use crate::CoreError;

const Q6_K_SHAPE_ERR: &str = "Q6_K requires N % 16 == 0, K % 256 == 0, and N,K > 0";

/// Layout constants and index math for `Q6_K` (`w = d * sc[sg] * (q6 - 32)`).
///
/// - `qweight`: `[N / 16, K / 256, 16, 3, 16]` `u32` (`768 u32` = `3072 B` per `(n_tile, k_group)`).
///   Each of the `16` sub-groups (`16` weights) stores 3 lane-coalesced planes:
///   - plane `0`: `lo4_0[16]` (low 4 bits of weights `0..8`, LSB-first)
///   - plane `1`: `lo4_1[16]` (low 4 bits of weights `8..16`, LSB-first)
///   - plane `2`: `hi2[16]` (high 2 bits of weights `0..16`, 2 bits each LSB-first)
/// - `scales`: `[N / 16, K / 256, 288]` `u8`:
///   - bytes `0..32`: `d_f16[0..16]` (16 raw little-endian `f16` super-block scales)
///   - bytes `32..288`: `sc[0..16][0..16]` (`16` sub-groups × `16` signed `i8` bytes per lane)
pub struct Q6KSpec;

impl Q6KSpec {
    /// Super-block width along `K` (`256`).
    pub const GROUP_SIZE: usize = 256;
    /// Tiled `K` block width (`256`).
    pub const K_BLOCK: usize = 256;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Number of 16-element sub-groups per `Q6_K` super-block (`16`).
    pub const SUBGROUPS_PER_BLOCK: usize = 16;
    /// `u32` words per `(n_tile, subgroup)` (`3 * 16 = 48`).
    pub const U32_PER_SUBGROUP: usize = 48;
    /// `u32` words per `(n_tile, k_group)` (`16 * 48 = 768` = `3072 B`).
    pub const U32_PER_TILE_GROUP: usize = Self::SUBGROUPS_PER_BLOCK * Self::U32_PER_SUBGROUP;
    /// Byte size of packed scales (`d_f16[16]` + `sc[16][16]`) per `(n_tile, k_group)` (`288 B`).
    pub const SCALE_U8_PER_TILE_GROUP: usize = 288;
    /// Raw GGUF `block_q6_K` byte size (`210 B`).
    pub const GGUF_BLOCK_BYTES: usize = 210;
}

crate::quant::impl_kquant_byte_spec!(Q6KSpec, subgroup_qweight_base, U32_PER_SUBGROUP);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 256 == 0`.
pub fn validate_q6_k_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(n, k, Q6KSpec::TILE_N, Q6KSpec::GROUP_SIZE, Q6_K_SHAPE_ERR)
}

/// Zero-float bit-level repack of one 210-byte GGUF `block_q6_K` into a `TILE_N = 16` tile slice
/// at `(kg, lane)`.
#[inline]
pub fn pack_q6_k_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Q6KSpec::GGUF_BLOCK_BYTES);
    let ql_all = &blk[0..128];
    let qh_all = &blk[128..192];
    let sc_all = &blk[192..208];

    let sc_base = kg * Q6KSpec::SCALE_U8_PER_TILE_GROUP;
    sc_tile[sc_base + 2 * lane] = blk[208];
    sc_tile[sc_base + 2 * lane + 1] = blk[209];

    let qw_blk_base = kg * Q6KSpec::U32_PER_TILE_GROUP;
    for sg in 0..Q6KSpec::SUBGROUPS_PER_BLOCK {
        sc_tile[sc_base + 32 + sg * Q6KSpec::TILE_N + lane] = sc_all[sg];

        let half = sg / 8;
        let local_sg = sg % 8;
        let quad = local_sg / 2;
        let is = local_sg % 2;
        let ql_off = half * 64 + (quad & 1) * 32 + is * 16;
        let ql_shift = (quad >> 1) * 4;
        let qh_off = half * 32 + is * 16;
        let qh_shift = quad * 2;

        let mut lo4_0 = 0u32;
        let mut lo4_1 = 0u32;
        let mut hi2 = 0u32;
        for j in 0..8 {
            let l0 = u32::from((ql_all[ql_off + j] >> ql_shift) & 0x0F);
            let l1 = u32::from((ql_all[ql_off + 8 + j] >> ql_shift) & 0x0F);
            let h0 = u32::from((qh_all[qh_off + j] >> qh_shift) & 0x03);
            let h1 = u32::from((qh_all[qh_off + 8 + j] >> qh_shift) & 0x03);
            lo4_0 |= l0 << (4 * j);
            lo4_1 |= l1 << (4 * j);
            hi2 |= (h0 << (2 * j)) | (h1 << (16 + 2 * j));
        }

        let sg_base = qw_blk_base + sg * Q6KSpec::U32_PER_SUBGROUP;
        qw_tile[sg_base + lane] = lo4_0;
        qw_tile[sg_base + Q6KSpec::TILE_N + lane] = lo4_1;
        qw_tile[sg_base + 2 * Q6KSpec::TILE_N + lane] = hi2;
    }
}

/// Zero-float pure bit-level repack of contiguous GGUF `Q6_K` rows `[n, k]` into canonical
/// `TILE_N = 16` `(qweight, scales)` buffers.
pub fn pack_q6_k_from_gguf_rows(
    raw_blocks: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_q6_k_shape(n, k)?;
    let num_groups = k / Q6KSpec::GROUP_SIZE;
    let row_bytes = num_groups * Q6KSpec::GGUF_BLOCK_BYTES;
    check_len_eq("raw_q6_k_blocks", raw_blocks.len(), n * row_bytes)?;

    let qw_tile_stride = num_groups * Q6KSpec::U32_PER_TILE_GROUP;
    let sc_tile_stride = num_groups * Q6KSpec::SCALE_U8_PER_TILE_GROUP;
    let mut qw = vec![0u32; Q6KSpec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Q6KSpec::scale_u8_count(n, k)];

    for (nt, (qw_tile, sc_tile)) in qw
        .chunks_exact_mut(qw_tile_stride)
        .zip(sc.chunks_exact_mut(sc_tile_stride))
        .enumerate()
    {
        for lane in 0..Q6KSpec::TILE_N {
            let row = nt * Q6KSpec::TILE_N + lane;
            let row_slice = &raw_blocks[row * row_bytes..(row + 1) * row_bytes];
            for (kg, blk) in row_slice
                .as_chunks::<{ Q6KSpec::GGUF_BLOCK_BYTES }>()
                .0
                .iter()
                .enumerate()
            {
                pack_q6_k_block_into_tile(blk, qw_tile, sc_tile, kg, lane);
            }
        }
    }
    Ok((qw, sc))
}

/// Unpacks tiled `Q6_K` `(qweight, scales)` buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_q6_k(
    qweight: &[u32],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_q6_k_shape(n, k)?;
    check_len_eq(
        "q6_k_qweight",
        qweight.len(),
        Q6KSpec::qweight_u32_count(n, k),
    )?;
    check_len_eq("q6_k_scales", scales.len(), Q6KSpec::scale_u8_count(n, k))?;

    let num_groups = k / Q6KSpec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];
    for row in 0..n {
        let nt = row / Q6KSpec::TILE_N;
        let lane = row % Q6KSpec::TILE_N;
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_groups {
            let sc_base = Q6KSpec::block_scale_base(nt, kg, num_groups);
            let d = f16_bits_to_f32(u16::from_le_bytes([
                scales[sc_base + 2 * lane],
                scales[sc_base + 2 * lane + 1],
            ]));
            for sg in 0..Q6KSpec::SUBGROUPS_PER_BLOCK {
                let sc_i8 = scales[sc_base + 32 + sg * Q6KSpec::TILE_N + lane] as i8;
                let ds = d * f32::from(sc_i8);
                let sg_base = Q6KSpec::subgroup_qweight_base(nt, kg, sg, num_groups);
                let lo4_0 = qweight[sg_base + lane];
                let lo4_1 = qweight[sg_base + Q6KSpec::TILE_N + lane];
                let hi2 = qweight[sg_base + 2 * Q6KSpec::TILE_N + lane];
                let k_base = kg * Q6KSpec::GROUP_SIZE + sg * 16;
                for j in 0..8 {
                    let q0 = ((lo4_0 >> (4 * j)) & 0x0F) | (((hi2 >> (2 * j)) & 0x03) << 4);
                    let q1 = ((lo4_1 >> (4 * j)) & 0x0F) | (((hi2 >> (16 + 2 * j)) & 0x03) << 4);
                    out_row[k_base + j] = ds * (q0 as i32 - 32) as f32;
                    out_row[k_base + 8 + j] = ds * (q1 as i32 - 32) as f32;
                }
            }
        }
    }
    Ok(dst)
}

/// Exact CPU FP64-accumulated reference GEMM `Y[m, n] = X_f16[m, k] * W_q6_k^T`.
pub fn ref_gemm_q6_k(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_q6_k requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_q6_k(qweight, scales, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16_bits;

    fn make_gguf_q6_k_blocks(n: usize, k: usize) -> Vec<u8> {
        let nb = n * (k / 256);
        let mut raw = vec![0u8; nb * 210];
        for b in 0..nb {
            let blk = &mut raw[b * 210..(b + 1) * 210];
            for (i, byte) in blk[0..192].iter_mut().enumerate() {
                *byte = ((b * 31 + i * 17 + 5) & 0xFF) as u8;
            }
            for (i, byte) in blk[192..208].iter_mut().enumerate() {
                *byte = (((b * 7 + i * 13) % 63) as i8 - 31) as u8;
            }
            let d = f32_to_f16_bits(0.015625 * (1.0 + (b % 5) as f32));
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }
        raw
    }

    fn ref_dequant_gguf_q6_k(raw: &[u8], n: usize, k: usize) -> Vec<f32> {
        let ng = k / 256;
        let mut out = vec![0.0f32; n * k];
        for row in 0..n {
            for kg in 0..ng {
                let blk = &raw[(row * ng + kg) * 210..(row * ng + kg + 1) * 210];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql = &blk[half * 64..(half + 1) * 64];
                    let qh = &blk[128 + half * 32..128 + (half + 1) * 32];
                    let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                    let y = &mut out[row * k + kg * 256 + half * 128..][..128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * f32::from(sc[is] as i8) * (q1 as f32);
                        y[l + 32] = d * f32::from(sc[is + 2] as i8) * (q2 as f32);
                        y[l + 64] = d * f32::from(sc[is + 4] as i8) * (q3 as f32);
                        y[l + 96] = d * f32::from(sc[is + 6] as i8) * (q4 as f32);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn q6_k_spec_and_gguf_zero_float_bit_exact_roundtrip() {
        assert_eq!(Q6KSpec::GROUP_SIZE, 256);
        assert_eq!(Q6KSpec::TILE_N, 16);
        assert_eq!(Q6KSpec::U32_PER_TILE_GROUP, 768);
        assert_eq!(Q6KSpec::SCALE_U8_PER_TILE_GROUP, 288);
        assert_eq!(Q6KSpec::total_weight_bytes(32, 512), 32 * 2 * 210);

        let (n, k) = (32usize, 512usize);
        let raw = make_gguf_q6_k_blocks(n, k);
        let (qw, sc) = pack_q6_k_from_gguf_rows(&raw, n, k).expect("pack q6_k");
        let unpacked = dequantize_unpack_q6_k(&qw, &sc, n, k).expect("unpack q6_k");
        let expected = ref_dequant_gguf_q6_k(&raw, n, k);
        assert_eq!(unpacked, expected);

        let x_f16: Vec<u16> = (0..(2 * k))
            .map(|i| f32_to_f16_bits(((i % 23) as f32 - 11.0) * 0.0625))
            .collect();
        let y = ref_gemm_q6_k(&x_f16, &qw, &sc, 2, n, k).expect("ref_gemm");
        assert_eq!(y, ref_gemm_f16_x_f32_w(&x_f16, &expected, 2, n, k));
        assert!(validate_q6_k_shape(16, 256).is_ok());
        assert!(validate_q6_k_shape(16, 128).is_err());
    }
}
