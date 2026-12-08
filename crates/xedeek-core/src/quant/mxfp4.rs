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

use crate::quant::{
    check_len_eq, dequantize_unpack_fp4, impl_fp4_spec, ref_gemm_f16_x_f32_w, tile_fp4_row,
    validate_tiled_shape,
};
use crate::CoreError;

/// Layout constants and index math for `MXFP4_G32`.
pub struct Mxfp4G32Spec;

impl Mxfp4G32Spec {
    /// Number of `K` elements sharing a single UE8M0 scale (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Tiled `K` block width (`64`).
    pub const K_BLOCK: usize = 64;
    /// Number of 4-bit nibbles packed into each `u32` (`8`).
    pub const PACK_PER_U32: usize = 8;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
}

impl_fp4_spec!(Mxfp4G32Spec);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 64 == 0`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if any condition fails.
pub fn validate_mxfp4_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        Mxfp4G32Spec::TILE_N,
        Mxfp4G32Spec::K_BLOCK,
        "MXFP4_G32 requires N % 16 == 0, K % 64 == 0, and N,K > 0",
    )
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

fn pack_mxfp4_rows(
    hf_blocks: &[u8],
    hf_scales: &[u8],
    (n, k): (usize, usize),
    (blocks_what, scales_what): (&'static str, &'static str),
    dst_row_for: impl Fn(usize) -> usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    let num_groups = k / Mxfp4G32Spec::GROUP_SIZE;
    let row_bytes = num_groups * 16;
    check_len_eq(blocks_what, hf_blocks.len(), n * row_bytes)?;
    check_len_eq(scales_what, hf_scales.len(), n * num_groups)?;

    let num_k_blocks = k / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(n, k)];

    for src_row in 0..n {
        tile_fp4_row(
            &hf_blocks[src_row * row_bytes..(src_row + 1) * row_bytes],
            &hf_scales[src_row * num_groups..(src_row + 1) * num_groups],
            dst_row_for(src_row),
            num_k_blocks,
            Mxfp4G32Spec::GROUPS_PER_KBLOCK,
            (&mut qw, &mut sc),
        );
    }
    Ok((qw, sc))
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
    pack_mxfp4_rows(
        hf_blocks,
        hf_scales,
        (n, k),
        ("hf_mxfp4_blocks", "hf_mxfp4_scales"),
        |row| row,
    )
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
    pack_mxfp4_rows(
        hf_blocks,
        hf_scales,
        (2 * inter, k),
        ("hf_mxfp4_gate_up_blocks", "hf_mxfp4_gate_up_scales"),
        |src_row| {
            let i = src_row / 2;
            let is_up = src_row & 1;
            let nt = i / Mxfp4G32Spec::TILE_N;
            let n_in = i % Mxfp4G32Spec::TILE_N;
            (2 * nt + is_up) * Mxfp4G32Spec::TILE_N + n_in
        },
    )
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
    dequantize_unpack_fp4(
        qweight,
        scales,
        (n, k, Mxfp4G32Spec::GROUP_SIZE),
        ("mxfp4_qweight", "mxfp4_scales"),
        decode_ue8m0_to_f32,
        |e2m1, s| e2m1 * s,
    )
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
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w = dequantize_unpack_mxfp4_g32(qweight, scales, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w, m, n, k))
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
        let mut blocks = vec![0u8; 32 * 2 * 16];
        let scales = vec![127u8; 32 * 2];
        blocks[0] = 0x04;
        blocks[32] = 0x0D;
        blocks[30 * 32 + 31] = 0x60;
        blocks[31 * 32 + 31] = 0xF0;

        let (qw, sc) =
            pack_mxfp4_gate_up_from_hf_blocks(&blocks, &scales, 16, 64).expect("pack gate_up");
        let w = dequantize_unpack_mxfp4_g32(&qw, &sc, 32, 64).expect("unpack gate_up");

        assert_eq!(w[0], 2.0);
        assert_eq!(w[16 * 64], -3.0);
        assert_eq!(w[15 * 64 + 63], 4.0);
        assert_eq!(w[31 * 64 + 63], -6.0);
    }
}
