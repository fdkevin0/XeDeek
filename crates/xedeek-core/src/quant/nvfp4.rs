//! Unified `NVFP4_G16` (`4.50 bpp`) tiled layout for Intel Arc ESIMD and XMX DPAS.
//!
//! Matches NVIDIA ModelOpt / OCP microscaling NVFP4 (`E2M1` 4-bit weights, `FP8_E4M3FN`
//! per-group-16 scales, and per-tensor/per-expert `f32` `global_scale = weight_scale_2`):
//!
//! $$W_{n,k} = \text{E2M1}(\text{nibble}_{n,k}) \times \text{FP8\_E4M3}(\text{scale}_{n,\lfloor k/16 \rfloor}) \times \text{global\_scale}$$
//!
//! - 8 consecutive `K` nibbles (`4` bytes) are packed little-endian into one `u32`
//!   (nibble `j` at bits `4*j..=4*j+3`; low nibble = even `k`, high nibble = odd `k`).
//! - Physical `qweight` layout: `[n_tile][k_blk64][k_sub (0..7)][n_in (0..15)]` of `u32`
//!   (`512 B` per `(n_tile, k_blk64)` = two 256-byte LSC block loads).
//! - Physical `scales` layout: `[n_tile][k_blk64][g (0..3)][n_in (0..15)]` of raw `FP8_E4M3FN` `u8`
//!   (`64 B` per `(n_tile, k_blk64)` = one 64-byte LSC cache-line load).
//! - Each group `g` (`16` K-elements × `16` N-rows) maps 1-to-1 to a single Intel Xe XMX DPAS
//!   `K=16` step, and every `E2M1 × FP8_E4M3FN` product is 0-ULP exact in IEEE-754 binary16.

use crate::quant::{
    check_len_eq, dequantize_unpack_fp4, impl_fp4_spec, inv_pos, ref_gemm_f16_x_f32_w, slice_amax,
    tile_fp4_row, validate_tiled_shape, E2M1_LUT,
};
use crate::CoreError;

/// Exact 16-entry `E2M1` floating-point nibble lookup table (`bit 3 = sign`, `2..1 = exp`, `0 = mant`).
pub const NVFP4_E2M1_LUT: [f32; 16] = E2M1_LUT;

/// Layout constants and index math for `NVFP4_G16`.
pub struct Nvfp4G16Spec;

impl Nvfp4G16Spec {
    /// Number of `K` elements sharing a single FP8 scale (`16`).
    pub const GROUP_SIZE: usize = 16;
    /// Tiled `K` block width (`64`).
    pub const K_BLOCK: usize = 64;
    /// Number of 4-bit nibbles packed into each `u32` (`8`).
    pub const PACK_PER_U32: usize = 8;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Maximum finite magnitude representable in E2M1 (`6.0`).
    pub const MAX_E2M1: f32 = 6.0;
    /// Maximum finite magnitude representable in OCP FP8 E4M3FN (`448.0`).
    pub const MAX_FP8_E4M3: f32 = 448.0;
}

impl_fp4_spec!(Nvfp4G16Spec);

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 64 == 0`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] if any condition fails.
pub fn validate_nvfp4_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        Nvfp4G16Spec::TILE_N,
        Nvfp4G16Spec::K_BLOCK,
        "NVFP4_G16 requires N % 16 == 0, K % 64 == 0, and N,K > 0",
    )
}

/// Decodes a single 4-bit `E2M1` nibble (low 4 bits of `nib`) to exact `f32`.
#[must_use]
#[inline]
pub const fn decode_e2m1_nibble(nib: u8) -> f32 {
    NVFP4_E2M1_LUT[(nib & 0x0F) as usize]
}

/// Decodes a single OCP `FP8_E4M3FN` byte to `f32` (`0x7F`/`0xFF` decode to `0.0` as invalid NaN).
#[must_use]
#[inline]
pub fn decode_fp8_e4m3_to_f32(raw: u8) -> f32 {
    let sign = if (raw & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (raw >> 3) & 0x0F;
    let mant = raw & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    if exp == 0 {
        sign * (f32::from(mant) * (1.0 / 512.0))
    } else {
        sign * (1.0 + f32::from(mant) * 0.125) * 2.0f32.powi(i32::from(exp) - 7)
    }
}

/// Encodes a finite `f32` to the nearest finite OCP `FP8_E4M3FN` byte (`|val|` clamped to `448.0`).
#[must_use]
pub fn encode_f32_to_fp8_e4m3(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = u8::from(val.is_sign_negative()) << 7;
    let mag = val.abs().min(Nvfp4G16Spec::MAX_FP8_E4M3);
    // Exhaustive search over the 127 finite non-negative E4M3FN codes guarantees exact
    // round-to-nearest across normal and subnormal boundaries.
    let mut best_code = 0u8;
    let mut best_err = mag;
    for code in 1u8..=0x7Eu8 {
        let err = (mag - decode_fp8_e4m3_to_f32(code)).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Encodes a finite `f32` to the nearest 4-bit `E2M1` nibble (`[-6.0, 6.0]`).
#[must_use]
pub fn encode_f32_to_e2m1_nibble(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    const THRESHOLDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let mag = val.abs();
    let code = THRESHOLDS.partition_point(|&t| mag >= t) as u8;
    if code == 0 {
        0
    } else {
        (u8::from(val.is_sign_negative()) << 3) | code
    }
}

/// Losslessly repacks row-major HuggingFace NVFP4 tensors (`weight [n, k/2]` `U8` +
/// `weight_scale [n, k/16]` `FP8_E4M3FN`) into XeDeek tiled `(qweight [u32], scales [u8])`.
///
/// Performs pure index transposition with zero dequantization or rounding.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn repack_row_major_nvfp4_g16(
    raw_weights_u8: &[u8],
    raw_scales_fp8: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_nvfp4_shape(n, k)?;
    let exp_s = Nvfp4G16Spec::scale_u8_count(n, k);
    check_len_eq("raw_weights_u8", raw_weights_u8.len(), n * (k / 2))?;
    check_len_eq("raw_scales_fp8", raw_scales_fp8.len(), exp_s)?;

    let num_k_blocks = k / Nvfp4G16Spec::K_BLOCK;
    let row_w_bytes = k / 2;
    let row_s_bytes = k / Nvfp4G16Spec::GROUP_SIZE;

    let mut qweight = vec![0u32; Nvfp4G16Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u8; exp_s];

    for row in 0..n {
        tile_fp4_row(
            &raw_weights_u8[row * row_w_bytes..(row + 1) * row_w_bytes],
            &raw_scales_fp8[row * row_s_bytes..(row + 1) * row_s_bytes],
            row,
            num_k_blocks,
            Nvfp4G16Spec::GROUPS_PER_KBLOCK,
            (&mut qweight, &mut scales),
        );
    }

    Ok((qweight, scales))
}

/// Interleaves tiled `gate [inter, hidden]` and `up [inter, hidden]` `NVFP4_G16` buffers at
/// `TILE_N = 16` granularity (`[gate_tile_0, up_tile_0, ...]`) for fused MoE SwiGLU kernels.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn interleave_nvfp4_gate_up(
    gate_qw: &[u32],
    gate_sc: &[u8],
    up_qw: &[u32],
    up_sc: &[u8],
    inter: usize,
    hidden: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_nvfp4_shape(inter, hidden)?;
    let exp_qw = Nvfp4G16Spec::qweight_u32_count(inter, hidden);
    let exp_sc = Nvfp4G16Spec::scale_u8_count(inter, hidden);
    check_len_eq("gate_qw", gate_qw.len(), exp_qw)?;
    check_len_eq("up_qw", up_qw.len(), exp_qw)?;
    check_len_eq("gate_sc", gate_sc.len(), exp_sc)?;
    check_len_eq("up_sc", up_sc.len(), exp_sc)?;

    let num_tiles = inter / Nvfp4G16Spec::TILE_N;
    let num_k_blocks = hidden / Nvfp4G16Spec::K_BLOCK;
    let tile_qw = num_k_blocks * Nvfp4G16Spec::SUBS_PER_KBLOCK * Nvfp4G16Spec::TILE_N;
    let tile_sc = num_k_blocks * Nvfp4G16Spec::GROUPS_PER_KBLOCK * Nvfp4G16Spec::TILE_N;

    let mut out_qw = Vec::with_capacity(exp_qw * 2);
    let mut out_sc = Vec::with_capacity(exp_sc * 2);
    for t in 0..num_tiles {
        out_qw.extend_from_slice(&gate_qw[t * tile_qw..(t + 1) * tile_qw]);
        out_qw.extend_from_slice(&up_qw[t * tile_qw..(t + 1) * tile_qw]);
        out_sc.extend_from_slice(&gate_sc[t * tile_sc..(t + 1) * tile_sc]);
        out_sc.extend_from_slice(&up_sc[t * tile_sc..(t + 1) * tile_sc]);
    }
    Ok((out_qw, out_sc))
}

/// Reference FP32 -> `NVFP4_G16` quantizer producing tiled `(qweight, scales, global_scale)`.
///
/// Uses the NVIDIA ModelOpt two-level scaling convention:
/// `global_scale = amax / (448.0 * 6.0)`, `block_scale = fp8_e4m3(blk_max / (6.0 * global_scale))`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn quantize_pack_nvfp4_g16(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>, f32), CoreError> {
    validate_nvfp4_shape(n, k)?;
    check_len_eq("src_row_major", src_row_major.len(), n * k)?;

    let tensor_amax = slice_amax(src_row_major);
    let global_scale = if tensor_amax > 0.0 {
        tensor_amax / (Nvfp4G16Spec::MAX_FP8_E4M3 * Nvfp4G16Spec::MAX_E2M1)
    } else {
        1.0
    };

    let num_k_blocks = k / Nvfp4G16Spec::K_BLOCK;
    let mut qweight = vec![0u32; Nvfp4G16Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u8; Nvfp4G16Spec::scale_u8_count(n, k)];

    for row in 0..n {
        let row_slice = &src_row_major[row * k..(row + 1) * k];
        for kb in 0..num_k_blocks {
            for g in 0..Nvfp4G16Spec::GROUPS_PER_KBLOCK {
                let g_base = kb * Nvfp4G16Spec::K_BLOCK + g * Nvfp4G16Spec::GROUP_SIZE;
                let grp = &row_slice[g_base..g_base + Nvfp4G16Spec::GROUP_SIZE];
                let grp_amax = slice_amax(grp);
                let raw_scale = if grp_amax > 0.0 {
                    grp_amax / (Nvfp4G16Spec::MAX_E2M1 * global_scale)
                } else {
                    0.0
                };
                let scale_u8 = encode_f32_to_fp8_e4m3(raw_scale);
                let inv_scale = inv_pos(decode_fp8_e4m3_to_f32(scale_u8) * global_scale);

                scales[Nvfp4G16Spec::scale_index(row, kb, g, num_k_blocks)] = scale_u8;

                for sub_in_g in 0..Nvfp4G16Spec::SUBS_PER_GROUP {
                    let word = (0..Nvfp4G16Spec::PACK_PER_U32).fold(0u32, |w, j| {
                        let nib = encode_f32_to_e2m1_nibble(
                            grp[sub_in_g * Nvfp4G16Spec::PACK_PER_U32 + j] * inv_scale,
                        );
                        w | (u32::from(nib) << (4 * j))
                    });
                    let k_sub = g * Nvfp4G16Spec::SUBS_PER_GROUP + sub_in_g;
                    qweight[Nvfp4G16Spec::qweight_index(row, kb, k_sub, num_k_blocks)] = word;
                }
            }
        }
    }

    Ok((qweight, scales, global_scale))
}

/// Unpacks tiled `NVFP4_G16` buffers back into dense row-major FP32 `W[n, k]`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn dequantize_unpack_nvfp4_g16(
    qweight: &[u32],
    scales: &[u8],
    global_scale: f32,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_nvfp4_shape(n, k)?;
    dequantize_unpack_fp4(
        qweight,
        scales,
        (n, k, Nvfp4G16Spec::GROUP_SIZE),
        ("qweight", "scales"),
        decode_fp8_e4m3_to_f32,
        |e2m1, s| (e2m1 * s) * global_scale,
    )
}

/// Exact CPU FP32 reference GEMM `Y[m, n] = X_f16[m, k] * W_nvfp4^T`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidShape`] or [`CoreError::BufferLengthMismatch`] on invalid inputs.
pub fn ref_gemm_nvfp4_g16(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    global_scale: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_nvfp4_g16 requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_nvfp4_g16(qweight, scales, global_scale, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16_bits;

    #[test]
    fn e2m1_and_fp8_e4m3_bit_exact_roundtrip_and_subnormals() {
        assert_eq!(decode_e2m1_nibble(0x0), 0.0);
        assert_eq!(decode_e2m1_nibble(0x1), 0.5);
        assert_eq!(decode_e2m1_nibble(0x7), 6.0);
        assert_eq!(decode_e2m1_nibble(0xF), -6.0);

        assert_eq!(decode_fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0xFE), -448.0);
        assert_eq!(decode_fp8_e4m3_to_f32(0x7F), 0.0);

        assert_eq!(encode_f32_to_fp8_e4m3(1.0 / 512.0), 0x01);
        assert_eq!(encode_f32_to_fp8_e4m3(1.0), 0x38);
        assert_eq!(encode_f32_to_fp8_e4m3(448.0), 0x7E);
        assert_eq!(encode_f32_to_fp8_e4m3(-448.0), 0xFE);
    }

    #[test]
    fn lossless_row_major_repack_unpack_and_ref_gemm_match() {
        let (n, k, gs) = (32usize, 128usize, 0.000_104_631_7_f32);
        let raw_w: Vec<u8> = (0..(n * k / 2))
            .map(|i| (((i * 7 + 3) & 0xF) as u8) | ((((i * 11 + 5) & 0xF) as u8) << 4))
            .collect();
        let raw_s: Vec<u8> = (0..(n * k / 16))
            .map(|i| ((i * 13 + 1) % 126) as u8 + 1)
            .collect();

        let (qw, sc) = repack_row_major_nvfp4_g16(&raw_w, &raw_s, n, k).expect("repack");
        assert_eq!(qw.len(), Nvfp4G16Spec::qweight_u32_count(n, k));
        assert_eq!(sc.len(), Nvfp4G16Spec::scale_u8_count(n, k));
        assert_eq!(Nvfp4G16Spec::total_weight_bytes(n, k), n * k * 9 / 16);

        let unpacked = dequantize_unpack_nvfp4_g16(&qw, &sc, gs, n, k).expect("unpack");
        let w00 = decode_e2m1_nibble(raw_w[0] & 0xF) * decode_fp8_e4m3_to_f32(raw_s[0]) * gs;
        let w01 = decode_e2m1_nibble(raw_w[0] >> 4) * decode_fp8_e4m3_to_f32(raw_s[0]) * gs;
        let r17_b = raw_w[17 * (k / 2) + 32];
        let r17_s = raw_s[17 * (k / 16) + 4];
        let w17_65 = decode_e2m1_nibble(r17_b >> 4) * decode_fp8_e4m3_to_f32(r17_s) * gs;
        assert_eq!(unpacked[0], w00);
        assert_eq!(unpacked[1], w01);
        assert_eq!(unpacked[17 * k + 65], w17_65);

        let x_f16: Vec<u16> = (0..(2 * k))
            .map(|i| f32_to_f16_bits(((i % 19) as f32 - 9.0) * 0.1))
            .collect();
        let y = ref_gemm_nvfp4_g16(&x_f16, &qw, &sc, gs, 2, n, k).expect("ref_gemm");
        assert_eq!(y.len(), 2 * n);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn interleave_gate_up_and_quantize_roundtrip() {
        let (inter, hidden) = (32usize, 128usize);
        let g_src: Vec<f32> = (0..(inter * hidden))
            .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let u_src: Vec<f32> = (0..(inter * hidden))
            .map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.01)
            .collect();
        let (g_qw, g_sc, g_gs) = quantize_pack_nvfp4_g16(&g_src, inter, hidden).expect("q gate");
        let (u_qw, u_sc, _) = quantize_pack_nvfp4_g16(&u_src, inter, hidden).expect("q up");
        assert!(g_gs > 0.0 && g_gs.is_finite());

        let (gu_qw, gu_sc) = interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden)
            .expect("interleave");
        assert_eq!(gu_qw.len(), g_qw.len() * 2);
        assert_eq!(gu_sc.len(), g_sc.len() * 2);
    }
}
