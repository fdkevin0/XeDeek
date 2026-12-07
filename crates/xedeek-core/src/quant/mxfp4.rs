//! Unified `MXFP4_G32` (`4.25 bpp`) tiled layout for Intel Arc ESIMD and XMX DPAS.
//!
//! Matches OCP Microscaling FP4 / OpenAI `gpt-oss` checkpoints (`E2M1` 4-bit weights +
//! raw `UE8M0` per-group-32 power-of-two exponent scales):
//!
//! $$W_{n,k} = \text{E2M1}(\text{nibble}_{n,k}) \times 2^{\text{scale}_{n,\lfloor k/32 \rfloor} - 127}$$
//!
//! - 8 consecutive `K` nibbles (`4` bytes) are packed little-endian into one `u32`
//!   (nibble `j` at bits `4*j..=4*j+3`; low nibble = even `k`, high nibble = odd `k`).
//! - Physical `qweight` layout: `[n_tile][k_blk64][k_sub (0..7)][n_in (0..15)]` of `u32`
//!   (`512 B` per `(n_tile, k_blk64)` = two 256-byte LSC block loads).
//! - Physical `scales` layout: `[n_tile][k_blk64][g (0..1)][n_in (0..15)]` of raw `UE8M0` `u8`
//!   (`32 B` per `(n_tile, k_blk64)` = one 32-byte LSC block load).

use crate::quant::f16_bits_to_f32;
use crate::quant::nvfp4::decode_e2m1_nibble;
use crate::CoreError;

/// Layout constants and index math for `MXFP4_G32`.
pub struct Mxfp4G32Spec;

impl Mxfp4G32Spec {
    /// Number of `K` elements sharing a single `UE8M0` exponent scale (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Tiled `K` block width (`64` = 2 groups of 32 -> `512 B` weights + `32 B` scales per tile).
    pub const K_BLOCK: usize = 64;
    /// Number of `UE8M0` groups per `K_BLOCK` (`2`).
    pub const GROUPS_PER_KBLOCK: usize = Self::K_BLOCK / Self::GROUP_SIZE;
    /// Number of 4-bit E2M1 weights packed into each `u32` (`8`).
    pub const PACK_PER_U32: usize = 8;
    /// Number of `u32` sub-blocks per MXFP4 group of 32 (`4`).
    pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
    /// Number of `u32` sub-blocks per `K_BLOCK` (`8`).
    pub const SUBS_PER_KBLOCK: usize = Self::K_BLOCK / Self::PACK_PER_U32;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;

    /// Total `u32` elements in the packed `qweight` buffer for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
        n * k / Self::PACK_PER_U32
    }

    /// Total `u8` (`UE8M0`) scale bytes for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_u8_count(n: usize, k: usize) -> usize {
        n * (k / Self::GROUP_SIZE)
    }

    /// Combined byte size of `qweight` (`4.0 bpp`) and `scales` (`0.25 bpp`) = `4.25 bpp`.
    #[must_use]
    pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>() + Self::scale_u8_count(n, k)
    }

    /// Linear `u32` index into `qweight` for `(n, k_blk64, k_sub)` (`k_sub in 0..8`).
    #[must_use]
    pub const fn qweight_index(
        n: usize,
        k_blk64: usize,
        k_sub: usize,
        num_k_blocks: usize,
    ) -> usize {
        let n_tile = n / Self::TILE_N;
        let n_in = n % Self::TILE_N;
        ((n_tile * num_k_blocks + k_blk64) * Self::SUBS_PER_KBLOCK + k_sub) * Self::TILE_N + n_in
    }

    /// Linear `u8` index into `scales` for `(n, k_blk64, g)` (`g in 0..2`).
    #[must_use]
    pub const fn scale_index(n: usize, k_blk64: usize, g: usize, num_k_blocks: usize) -> usize {
        let n_tile = n / Self::TILE_N;
        let n_in = n % Self::TILE_N;
        ((n_tile * num_k_blocks + k_blk64) * Self::GROUPS_PER_KBLOCK + g) * Self::TILE_N + n_in
    }
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 64 == 0`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if any condition fails.
pub fn validate_mxfp4_shape(n: usize, k: usize) -> Result<(), CoreError> {
    if n == 0
        || k == 0
        || !n.is_multiple_of(Mxfp4G32Spec::TILE_N)
        || !k.is_multiple_of(Mxfp4G32Spec::K_BLOCK)
    {
        return Err(CoreError::InvalidShape(
            "MXFP4_G32 requires N % 16 == 0, K % 64 == 0, and N,K > 0",
        ));
    }
    Ok(())
}

/// Decodes a single OCP `UE8M0` scale byte to exact `f32` (`2^(e - 127)`).
///
/// Maps `0xFF` (NaN in OCP MX) to `0.0` and `0x00` to `2^-127` (`0x0040_0000`).
#[must_use]
#[inline]
pub const fn decode_ue8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        0xFF => 0.0,
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// Losslessly tiles a single HuggingFace `MXFP4_G32` matrix (`blocks [n, k/32, 16]` +
/// `scales [n, k/32]`) into canonical [`Mxfp4G32Spec`] `(qweight, scales)` buffers.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn pack_mxfp4_from_hf_blocks(
    hf_blocks: &[u8],
    hf_scales: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_mxfp4_shape(n, k)?;
    let num_groups = k / Mxfp4G32Spec::GROUP_SIZE;
    let exp_blocks = n * num_groups * 16;
    let exp_scales = n * num_groups;
    if hf_blocks.len() != exp_blocks {
        return Err(CoreError::BufferLengthMismatch {
            what: "hf_mxfp4_blocks",
            expected: exp_blocks,
            actual: hf_blocks.len(),
        });
    }
    if hf_scales.len() != exp_scales {
        return Err(CoreError::BufferLengthMismatch {
            what: "hf_mxfp4_scales",
            expected: exp_scales,
            actual: hf_scales.len(),
        });
    }

    let num_k_blocks = k / Mxfp4G32Spec::K_BLOCK;
    let row_bytes = num_groups * 16;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(n, k)];

    for row in 0..n {
        let b_row = &hf_blocks[row * row_bytes..(row + 1) * row_bytes];
        let s_row = &hf_scales[row * num_groups..(row + 1) * num_groups];
        for kb in 0..num_k_blocks {
            for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
                let grp = kb * Mxfp4G32Spec::GROUPS_PER_KBLOCK + g;
                sc[Mxfp4G32Spec::scale_index(row, kb, g, num_k_blocks)] = s_row[grp];
                let grp_bytes = &b_row[grp * 16..(grp + 1) * 16];
                for s in 0..Mxfp4G32Spec::SUBS_PER_GROUP {
                    let word = u32::from_le_bytes([
                        grp_bytes[s * 4],
                        grp_bytes[s * 4 + 1],
                        grp_bytes[s * 4 + 2],
                        grp_bytes[s * 4 + 3],
                    ]);
                    let k_sub = g * Mxfp4G32Spec::SUBS_PER_GROUP + s;
                    qw[Mxfp4G32Spec::qweight_index(row, kb, k_sub, num_k_blocks)] = word;
                }
            }
        }
    }

    Ok((qw, sc))
}

/// Losslessly tiles a row-interleaved HuggingFace `GptOss` `gate_up_proj` matrix
/// (`[2 * inter, k/32, 16]` where even rows are `gate` and odd rows are `up`) into
/// tile-interleaved [`Mxfp4G32Spec`] `(qweight, scales)` where tile `2 * nt` holds
/// 16 `gate` rows and tile `2 * nt + 1` holds the corresponding 16 `up` rows.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn pack_mxfp4_gate_up_from_hf_blocks(
    hf_blocks: &[u8],
    hf_scales: &[u8],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_mxfp4_shape(inter, k)?;
    let n = 2 * inter;
    let num_groups = k / Mxfp4G32Spec::GROUP_SIZE;
    let exp_blocks = n * num_groups * 16;
    let exp_scales = n * num_groups;
    if hf_blocks.len() != exp_blocks {
        return Err(CoreError::BufferLengthMismatch {
            what: "hf_mxfp4_gate_up_blocks",
            expected: exp_blocks,
            actual: hf_blocks.len(),
        });
    }
    if hf_scales.len() != exp_scales {
        return Err(CoreError::BufferLengthMismatch {
            what: "hf_mxfp4_gate_up_scales",
            expected: exp_scales,
            actual: hf_scales.len(),
        });
    }

    let num_k_blocks = k / Mxfp4G32Spec::K_BLOCK;
    let row_bytes = num_groups * 16;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(n, k)];

    for i in 0..inter {
        let nt = i / Mxfp4G32Spec::TILE_N;
        let n_in = i % Mxfp4G32Spec::TILE_N;
        let gate_dst_row = (2 * nt) * Mxfp4G32Spec::TILE_N + n_in;
        let up_dst_row = (2 * nt + 1) * Mxfp4G32Spec::TILE_N + n_in;

        for (src_row, dst_row) in [(2 * i, gate_dst_row), (2 * i + 1, up_dst_row)] {
            let b_row = &hf_blocks[src_row * row_bytes..(src_row + 1) * row_bytes];
            let s_row = &hf_scales[src_row * num_groups..(src_row + 1) * num_groups];
            for kb in 0..num_k_blocks {
                for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
                    let grp = kb * Mxfp4G32Spec::GROUPS_PER_KBLOCK + g;
                    sc[Mxfp4G32Spec::scale_index(dst_row, kb, g, num_k_blocks)] = s_row[grp];
                    let grp_bytes = &b_row[grp * 16..(grp + 1) * 16];
                    for s in 0..Mxfp4G32Spec::SUBS_PER_GROUP {
                        let word = u32::from_le_bytes([
                            grp_bytes[s * 4],
                            grp_bytes[s * 4 + 1],
                            grp_bytes[s * 4 + 2],
                            grp_bytes[s * 4 + 3],
                        ]);
                        let k_sub = g * Mxfp4G32Spec::SUBS_PER_GROUP + s;
                        qw[Mxfp4G32Spec::qweight_index(dst_row, kb, k_sub, num_k_blocks)] = word;
                    }
                }
            }
        }
    }

    Ok((qw, sc))
}

/// Unpacks tiled `MXFP4_G32` buffers back into dense row-major FP32 `W[n, k]`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn dequantize_unpack_mxfp4_g32(
    qweight: &[u32],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_mxfp4_shape(n, k)?;
    let qw_expected = Mxfp4G32Spec::qweight_u32_count(n, k);
    let sc_expected = Mxfp4G32Spec::scale_u8_count(n, k);
    if qweight.len() != qw_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "mxfp4_qweight",
            expected: qw_expected,
            actual: qweight.len(),
        });
    }
    if scales.len() != sc_expected {
        return Err(CoreError::BufferLengthMismatch {
            what: "mxfp4_scales",
            expected: sc_expected,
            actual: scales.len(),
        });
    }

    let num_k_blocks = k / Mxfp4G32Spec::K_BLOCK;
    let mut dst = vec![0.0f32; n * k];

    for row in 0..n {
        let row_slice = &mut dst[row * k..(row + 1) * k];
        for kb in 0..num_k_blocks {
            for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
                let s = decode_ue8m0_to_f32(
                    scales[Mxfp4G32Spec::scale_index(row, kb, g, num_k_blocks)],
                );
                let grp_base = kb * Mxfp4G32Spec::K_BLOCK + g * Mxfp4G32Spec::GROUP_SIZE;
                for sub in 0..Mxfp4G32Spec::SUBS_PER_GROUP {
                    let k_sub = g * Mxfp4G32Spec::SUBS_PER_GROUP + sub;
                    let word = qweight[Mxfp4G32Spec::qweight_index(row, kb, k_sub, num_k_blocks)];
                    let sub_base = grp_base + sub * Mxfp4G32Spec::PACK_PER_U32;
                    for j in 0..Mxfp4G32Spec::PACK_PER_U32 {
                        let nib = ((word >> (4 * j)) & 0x0F) as u8;
                        row_slice[sub_base + j] = decode_e2m1_nibble(nib) * s;
                    }
                }
            }
        }
    }

    Ok(dst)
}

/// Reference FP64-accumulated GEMM: `Y[m, n] = X_f16[m, k] * W_mxfp4[n, k]^T`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn ref_gemm_mxfp4_g32(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_mxfp4_shape(n, k)?;
    if x_f16.len() != m * k {
        return Err(CoreError::BufferLengthMismatch {
            what: "x_f16",
            expected: m * k,
            actual: x_f16.len(),
        });
    }
    let w = dequantize_unpack_mxfp4_g32(qweight, scales, n, k)?;
    let mut y = vec![0.0f32; m * n];
    for row_m in 0..m {
        let xr = &x_f16[row_m * k..(row_m + 1) * k];
        for row_n in 0..n {
            let wr = &w[row_n * k..(row_n + 1) * k];
            let mut acc = 0.0f64;
            for col in 0..k {
                acc += f64::from(f16_bits_to_f32(xr[col])) * f64::from(wr[col]);
            }
            y[row_m * n + row_n] = acc as f32;
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_and_mxfp4_spec_constants() {
        assert_eq!(Mxfp4G32Spec::GROUP_SIZE, 32);
        assert_eq!(Mxfp4G32Spec::K_BLOCK, 64);
        assert_eq!(Mxfp4G32Spec::GROUPS_PER_KBLOCK, 2);
        assert_eq!(Mxfp4G32Spec::TILE_N, 16);
        assert_eq!(Mxfp4G32Spec::qweight_u32_count(2880, 2880), 1_036_800);
        assert_eq!(Mxfp4G32Spec::scale_u8_count(2880, 2880), 259_200);
        assert_eq!(Mxfp4G32Spec::total_weight_bytes(2880, 2880), 4_406_400);

        assert_eq!(decode_ue8m0_to_f32(127), 1.0);
        assert_eq!(decode_ue8m0_to_f32(128), 2.0);
        assert_eq!(decode_ue8m0_to_f32(126), 0.5);
        assert_eq!(decode_ue8m0_to_f32(120), 1.0 / 128.0);
        assert_eq!(decode_ue8m0_to_f32(0xFF), 0.0);
        assert!(validate_mxfp4_shape(2880, 2880).is_ok());
        assert!(validate_mxfp4_shape(2880, 32).is_err());
    }

    #[test]
    fn pack_and_unpack_mxfp4_hf_blocks_bit_exact() {
        // 16 x 64 matrix: 2 groups per row, 16 bytes per group.
        // Row 0, grp 0: byte 0 = 0xB3 -> lo nibble 3 (+1.5), hi nibble 11 (-1.5), scale e=128 (2.0) -> +3.0, -3.0.
        // Row 15, grp 1: byte 15 = 0x76 -> lo nibble 6 (+4.0), hi nibble 7 (+6.0), scale e=126 (0.5) -> +2.0, +3.0.
        let mut blocks = vec![0u8; 16 * 2 * 16];
        let mut scales = vec![127u8; 16 * 2];
        blocks[0] = 0xB3;
        scales[0] = 128;
        blocks[15 * 32 + 31] = 0x76;
        scales[15 * 2 + 1] = 126;

        let (qw, sc) = pack_mxfp4_from_hf_blocks(&blocks, &scales, 16, 64).expect("pack mxfp4");
        let w = dequantize_unpack_mxfp4_g32(&qw, &sc, 16, 64).expect("unpack mxfp4");

        assert_eq!(w[0], 3.0);
        assert_eq!(w[1], -3.0);
        assert_eq!(w[2], 0.0);
        assert_eq!(w[15 * 64 + 62], 2.0);
        assert_eq!(w[15 * 64 + 63], 3.0);
    }

    #[test]
    fn pack_gate_up_deinterleaves_even_gate_and_odd_up_tiles() {
        // inter = 16, k = 64 -> HF [32, 2, 16], even rows = gate, odd rows = up.
        let mut blocks = vec![0u8; 32 * 2 * 16];
        let scales = vec![127u8; 32 * 2];
        // HF row 0 (gate[0]): k=0 -> nibble 4 (+2.0).
        blocks[0] = 0x04;
        // HF row 1 (up[0]): k=0 -> nibble 13 (-3.0).
        blocks[32] = 0x0D;
        // HF row 30 (gate[15]): k=63 -> hi nibble 6 (+4.0).
        blocks[30 * 32 + 31] = 0x60;
        // HF row 31 (up[15]): k=63 -> hi nibble 15 (-6.0).
        blocks[31 * 32 + 31] = 0xF0;

        let (qw, sc) =
            pack_mxfp4_gate_up_from_hf_blocks(&blocks, &scales, 16, 64).expect("pack gate_up");
        let w = dequantize_unpack_mxfp4_g32(&qw, &sc, 32, 64).expect("unpack gate_up");

        // Tile 0 (rows 0..16) holds gate[0..16]; tile 1 (rows 16..32) holds up[0..16].
        assert_eq!(w[0], 2.0);
        assert_eq!(w[16 * 64], -3.0);
        assert_eq!(w[15 * 64 + 63], 4.0);
        assert_eq!(w[31 * 64 + 63], -6.0);
    }
}
