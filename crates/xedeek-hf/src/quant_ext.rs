//! Conversion-side quantization, dequantization, bit-repacking, and typed weight packers.
//!
//! Reuses canonical layout specifications and `W4A16_G128` / `Q8_0` packers from
//! [`xedeek_core::quant`] and adds conversion-only codecs (`FP8_E4M3FN`, `UE8M0`, `NVFP4`,
//! `MXFP8`, AutoRound symmetric-zero W4 repack, 15-point MSE `W3A16_G64`, gate/up interleave,
//! W4 row gather, and typed Dynamic HC / Layer-1 PLE packers).

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w3a16::{validate_w3a16_shape, W3A16G64Spec};
use xedeek_core::quant::w4a16::{validate_w4a16_shape, W4A16G128Spec};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::TensorDType;

/// Typed packed Dynamic Hyper-Connections (`hc = 4`) weights (zero magic-byte blobs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicHcPacked {
    /// Weight quantization format (`TensorDType::W4A16G128` or `TensorDType::Q8_0`).
    pub dtype: TensorDType,
    /// Low-rank projection width (e.g. `320` or `256`).
    pub lowrank: usize,
    /// Padded up-projection input width (multiple of `128`, `>= lowrank`).
    pub up_k_pad: usize,
    /// `down_proj` packed qweight LE bytes `[lowrank, 4*H]`.
    pub down_qw: Vec<u8>,
    /// `down_proj` FP16 group scale LE bytes `[lowrank, 4*H / 128]`.
    pub down_sc: Vec<u8>,
    /// `up_proj` packed qweight LE bytes `[4*H, up_k_pad]`.
    pub up_qw: Vec<u8>,
    /// `up_proj` FP16 group scale LE bytes `[4*H, up_k_pad / 128]`.
    pub up_sc: Vec<u8>,
    /// Optional `[4, 4*H]` block-inject weights converted directly to IEEE-754 FP16 LE bytes.
    pub inject_f16: Option<Vec<u8>>,
}

/// Typed packed Layer-1 PLE key/value projections (zero magic-byte blobs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleProjPacked {
    /// Weight quantization format (`TensorDType::W4A16G128` or `TensorDType::Q8_0`).
    pub dtype: TensorDType,
    /// `key_proj` output rows (`4 * hidden_size`).
    pub key_rows: usize,
    /// `val_proj` output rows (`hidden_size`).
    pub val_rows: usize,
    /// Shared input width (`hidden_size`).
    pub in_cols: usize,
    /// `key_proj` packed qweight LE bytes.
    pub key_qw: Vec<u8>,
    /// `key_proj` FP16 group scale LE bytes.
    pub key_sc: Vec<u8>,
    /// `val_proj` packed qweight LE bytes.
    pub val_qw: Vec<u8>,
    /// `val_proj` FP16 group scale LE bytes.
    pub val_sc: Vec<u8>,
}

/// Typed Layer-1 PLE N-gram hash parameters, RMSNorm `(1+w)` vectors, and causal conv1d weights.
#[derive(Debug, Clone, PartialEq)]
pub struct PleMetaPacked {
    /// N-gram order (e.g. `3`).
    pub ngram_size: usize,
    /// Total N-gram hash heads (e.g. `16`).
    pub n_heads: usize,
    /// Flattened Hyper-Connections width (`4 * hidden_size`).
    pub hc_hidden: usize,
    /// Causal dilated conv1d kernel tap count (e.g. `4`).
    pub conv_k: usize,
    /// EOS/padding token ID substituted at sequence boundaries.
    pub eos_token_id: i64,
    /// Prime multipliers (`len == ngram_size`, at least 3).
    pub multipliers: Vec<i64>,
    /// Per-head prime table modulus (`len == n_heads`, each `> 0`).
    pub vocab_sizes: Vec<i64>,
    /// Per-head starting row offset inside the flat PLE N-gram table (`len == n_heads`).
    pub offsets: Vec<i64>,
    /// `norm_key` `(1 + w)` weights `[hc_hidden]`.
    pub norm_key_w: Vec<f32>,
    /// `norm_query` `(1 + w)` weights `[hc_hidden]`.
    pub norm_query_w: Vec<f32>,
    /// `norm_conv` `(1 + w)` weights `[hc_hidden]`.
    pub norm_conv_w: Vec<f32>,
    /// Tap-major causal conv1d weights `[conv_k * hc_hidden]`.
    pub conv_w: Vec<f32>,
}

/// Rounds `val` up to the next multiple of `align` (must be non-zero).
#[must_use]
pub(crate) const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align == 0 {
        return val;
    }
    val.div_ceil(align) * align
}

use crate::HfError;

/// Canonical AutoGPTQ / AutoRound packed `qzeros` word for symmetric 4-bit quantization (`zp = 8`, stored as `zp - 1 = 7`).
pub const AUTOGPTQ_SYM_QZEROS_WORD: u32 = 0x7777_7777;

/// Canonical AutoGPTQ / AutoRound packed `qzeros` 3-word triple (32 values across 96 bits) for
/// symmetric 3-bit quantization (`zp = 4`, stored as `zp - 1 = 3`, `0b011` repeated 32 times).
pub const AUTOGPTQ_SYM_QZEROS_3BIT_WORDS: [u32; 3] = [0xDB6D_B6DB, 0xB6DB_6DB6, 0x6DB6_DB6D];

/// 16-entry NVFP4 E2M1 nibble lookup table.
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact 256-entry OCP FP8 E4M3FN -> FP32 lookup table (`S=1, E=4, M=3, bias=7`; NaN mapped to `0.0`).
#[must_use]
pub fn fp8_e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for (bits, slot) in lut.iter_mut().enumerate() {
            let sign = if (bits & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
            let exp = (bits >> 3) & 0x0F;
            let mant = bits & 0x07;
            *slot = if exp == 0x0F && mant == 0x07 {
                0.0
            } else if exp == 0 {
                (sign * (mant as f64 / 8.0) * 2.0f64.powi(-6)) as f32
            } else {
                (sign * (1.0 + mant as f64 / 8.0) * 2.0f64.powi(exp as i32 - 7)) as f32
            };
        }
        lut
    })
}

/// Exact 256-entry OCP MX UE8M0 exponent-only scale LUT (`bits 0..=254 -> 2^(bits-127)`, `255 -> 0.0`).
#[must_use]
pub fn ue8m0_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for (bits, slot) in lut.iter_mut().enumerate().take(255) {
            *slot = 2.0f64.powi(bits as i32 - 127) as f32;
        }
        lut[255] = 0.0;
        lut
    })
}

/// Decodes raw little-endian BF16 bytes into an `f32` vector (parallelized for large tensors).
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `raw.len()` is odd.
pub fn bf16_bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>, HfError> {
    if !raw.len().is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "BF16 byte length {} must be even",
            raw.len()
        )));
    }
    let pairs = raw.as_chunks::<2>().0;
    let out = if pairs.len() >= 16_384 {
        pairs
            .par_iter()
            .map(|&b| half::bf16::from_le_bytes(b).to_f32())
            .collect()
    } else {
        pairs
            .iter()
            .map(|&b| half::bf16::from_le_bytes(b).to_f32())
            .collect()
    };
    Ok(out)
}

/// Converts raw little-endian BF16 bytes directly into packed IEEE-754 FP16 little-endian bytes
/// in parallel via `rayon`, with zero intermediate `Vec<f32>` allocation.
///
/// Bit-exact with `bf16_bytes_to_f32` followed by IEEE round-to-nearest-even `f32 -> f16`.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `raw.len()` is odd.
pub fn bf16_bytes_to_f16_bytes(raw: &[u8]) -> Result<Vec<u8>, HfError> {
    if !raw.len().is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "BF16 byte length {} must be even",
            raw.len()
        )));
    }
    let mut out = vec![0u8; raw.len()];
    const CHUNK_BYTES: usize = 65_536;
    if raw.len() >= CHUNK_BYTES {
        out.par_chunks_mut(CHUNK_BYTES)
            .zip(raw.par_chunks(CHUNK_BYTES))
            .for_each(|(dst, src)| convert_bf16_slice_to_f16(src, dst));
    } else {
        convert_bf16_slice_to_f16(raw, &mut out);
    }
    Ok(out)
}

#[inline]
fn convert_bf16_slice_to_f16(src: &[u8], dst: &mut [u8]) {
    for (&b, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0.iter_mut())
    {
        let f = half::bf16::from_le_bytes(b).to_f32();
        *d = f32_to_f16_bits(f).to_le_bytes();
    }
}

/// Dequantizes block-wise `[128, 128]` FP8 E4M3FN weights `[rows, cols]` using `scale_inv [rows/128, cols/128]`.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if dimensions are not divisible by `128` or slice lengths mismatch.
pub fn dequant_fp8_block128(
    w_f8_u8: &[u8],
    scale_inv_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, HfError> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(128) || !cols.is_multiple_of(128) {
        return Err(HfError::InvalidShape(format!(
            "FP8 block-128 requires rows,cols > 0 and divisible by 128, got ({rows}, {cols})"
        )));
    }
    if w_f8_u8.len() != rows * cols {
        return Err(HfError::InvalidShape(format!(
            "FP8 weight length mismatch: expected {}, got {}",
            rows * cols,
            w_f8_u8.len()
        )));
    }
    let rb = rows / 128;
    let cb = cols / 128;
    if scale_inv_f32.len() != rb * cb {
        return Err(HfError::InvalidShape(format!(
            "FP8 scale_inv length mismatch: expected {} ({rb}x{cb}), got {}",
            rb * cb,
            scale_inv_f32.len()
        )));
    }
    let lut = fp8_e4m3fn_lut();
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(r, out_row)| {
            let w_row = &w_f8_u8[r * cols..(r + 1) * cols];
            let s_row = &scale_inv_f32[(r / 128) * cb..(r / 128 + 1) * cb];
            for (c_blk, &scale) in s_row.iter().enumerate() {
                let c0 = c_blk * 128;
                for j in 0..128 {
                    out_row[c0 + j] = lut[usize::from(w_row[c0 + j])] * scale;
                }
            }
        });
    Ok(out)
}

/// Dequantizes NVFP4 (`packed_u8` E2M1 nibbles × `block_scales_fp8_u8` block-16 scales × `global_scale`).
///
/// `outer` is the product of all leading dimensions and `k` is the inner dimension (`k % 16 == 0`).
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `k % 16 != 0` or buffer lengths mismatch.
pub fn dequantize_nvfp4_e2m1(
    packed_u8: &[u8],
    block_scales_fp8_u8: &[u8],
    outer: usize,
    k: usize,
    global_scale: f32,
) -> Result<Vec<f32>, HfError> {
    if k == 0 || !k.is_multiple_of(16) {
        return Err(HfError::InvalidShape(format!(
            "NVFP4 requires K > 0 and K % 16 == 0, got K={k}"
        )));
    }
    let packed_k = k / 2;
    let scale_k = k / 16;
    if packed_u8.len() != outer * packed_k {
        return Err(HfError::InvalidShape(format!(
            "NVFP4 packed length mismatch: expected {}, got {}",
            outer * packed_k,
            packed_u8.len()
        )));
    }
    if block_scales_fp8_u8.len() != outer * scale_k {
        return Err(HfError::InvalidShape(format!(
            "NVFP4 scale length mismatch: expected {}, got {}",
            outer * scale_k,
            block_scales_fp8_u8.len()
        )));
    }

    let fp8_lut = fp8_e4m3fn_lut();
    let mut out = vec![0.0f32; outer * k];
    out.par_chunks_mut(k).enumerate().for_each(|(row, dst)| {
        let p_row = &packed_u8[row * packed_k..(row + 1) * packed_k];
        let s_row = &block_scales_fp8_u8[row * scale_k..(row + 1) * scale_k];
        for (blk, &s_bits) in s_row.iter().enumerate() {
            let scale = fp8_lut[usize::from(s_bits)] * global_scale;
            let p_base = blk * 8;
            let d_base = blk * 16;
            for j in 0..8 {
                let byte = p_row[p_base + j];
                dst[d_base + 2 * j] = NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * scale;
                dst[d_base + 2 * j + 1] = NVFP4_E2M1_LUT[usize::from((byte >> 4) & 0x0F)] * scale;
            }
        }
    });
    Ok(out)
}

/// Dequantizes MXFP8 (`FP8_E4M3FN` weights × `UE8M0` block-32 scales) into FP32.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `k % 32 != 0` or buffer lengths mismatch.
pub fn dequantize_mxfp8_e4m3_ue8m0(
    weights_fp8_u8: &[u8],
    scales_ue8m0_u8: &[u8],
    outer: usize,
    k: usize,
) -> Result<Vec<f32>, HfError> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(HfError::InvalidShape(format!(
            "MXFP8 requires K > 0 and K % 32 == 0, got K={k}"
        )));
    }
    let scale_k = k / 32;
    if weights_fp8_u8.len() != outer * k {
        return Err(HfError::InvalidShape(format!(
            "MXFP8 weight length mismatch: expected {}, got {}",
            outer * k,
            weights_fp8_u8.len()
        )));
    }
    if scales_ue8m0_u8.len() != outer * scale_k {
        return Err(HfError::InvalidShape(format!(
            "MXFP8 scale length mismatch: expected {}, got {}",
            outer * scale_k,
            scales_ue8m0_u8.len()
        )));
    }

    let fp8_lut = fp8_e4m3fn_lut();
    let ue8_lut = ue8m0_lut();
    let mut out = vec![0.0f32; outer * k];
    out.par_chunks_mut(k).enumerate().for_each(|(row, dst)| {
        let w_row = &weights_fp8_u8[row * k..(row + 1) * k];
        let s_row = &scales_ue8m0_u8[row * scale_k..(row + 1) * scale_k];
        for (blk, &s_bits) in s_row.iter().enumerate() {
            let scale = ue8_lut[usize::from(s_bits)];
            let base = blk * 32;
            for j in 0..32 {
                dst[base + j] = fp8_lut[usize::from(w_row[base + j])] * scale;
            }
        }
    });
    Ok(out)
}

#[inline]
fn quantize_w4_group128_into(
    grp: &[f32; W4A16G128Spec::GROUP_SIZE],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale_h = f32_to_f16_bits(max_abs / 7.0);
    let quant_scale = f16_bits_to_f32(scale_h);
    let inv_scale = if quant_scale > 0.0 {
        1.0 / quant_scale
    } else {
        0.0
    };
    sc_tile[kg * W4A16G128Spec::TILE_N + lane] = scale_h;

    for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
        let mut packed = 0u32;
        let base = sub * W4A16G128Spec::PACK_PER_U32;
        for j in 0..W4A16G128Spec::PACK_PER_U32 {
            let q = ((grp[base + j] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
            let u = (q + W4A16G128Spec::ZERO_OFFSET) as u32;
            packed |= (u & 0xF) << (4 * j);
        }
        qw_tile[(kg * W4A16G128Spec::SUBS_PER_GROUP + sub) * W4A16G128Spec::TILE_N + lane] = packed;
    }
}

/// Quantizes and packs row-major FP32 `[n, k]` into tiled `W4A16_G128` `(qweight, scales)`
/// in parallel across `TILE_N = 16` output tiles.
///
/// Bit-exact with [`xedeek_core::quant::w4a16::quantize_pack_w4a16_g128`].
///
/// # Errors
///
/// Returns [`HfError::Core`] on invalid shape or buffer length mismatch.
pub fn quantize_pack_w4a16_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    if src_row_major.len() != n * k {
        return Err(HfError::InvalidShape(format!(
            "W4A16_G128 src length mismatch: expected {}, got {}",
            n * k,
            src_row_major.len()
        )));
    }
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut qweight = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            for lane in 0..W4A16G128Spec::TILE_N {
                let row = nt * W4A16G128Spec::TILE_N + lane;
                let row_slice = &src_row_major[row * k..(row + 1) * k];
                for kg in 0..num_kg {
                    let grp: &[f32; W4A16G128Spec::GROUP_SIZE] = row_slice
                        [kg * W4A16G128Spec::GROUP_SIZE..(kg + 1) * W4A16G128Spec::GROUP_SIZE]
                        .try_into()
                        .expect("group size 128");
                    quantize_w4_group128_into(grp, qw_tile, sc_tile, kg, lane);
                }
            }
        });

    Ok((qweight, scales))
}

/// Quantizes and packs row-major raw BF16 LE bytes `[n, k]` directly into tiled `W4A16_G128`
/// `(qweight, scales)` in parallel across `TILE_N = 16` tiles without allocating an intermediate
/// `Vec<f32>`.
///
/// Bit-exact with `bf16_bytes_to_f32` followed by [`quantize_pack_w4a16_g128`].
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_w4a16_g128_bf16(
    src_bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    if src_bf16_bytes.len() != n * k * 2 {
        return Err(HfError::InvalidShape(format!(
            "W4A16_G128 BF16 byte length mismatch: expected {}, got {}",
            n * k * 2,
            src_bf16_bytes.len()
        )));
    }
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;
    let pairs = src_bf16_bytes.as_chunks::<2>().0;

    let mut qweight = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            let mut grp = [0.0f32; W4A16G128Spec::GROUP_SIZE];
            for lane in 0..W4A16G128Spec::TILE_N {
                let row = nt * W4A16G128Spec::TILE_N + lane;
                let row_bf16 = &pairs[row * k..(row + 1) * k];
                for kg in 0..num_kg {
                    let src_grp = &row_bf16
                        [kg * W4A16G128Spec::GROUP_SIZE..(kg + 1) * W4A16G128Spec::GROUP_SIZE];
                    for (dst, &b) in grp.iter_mut().zip(src_grp.iter()) {
                        *dst = half::bf16::from_le_bytes(b).to_f32();
                    }
                    quantize_w4_group128_into(&grp, qw_tile, sc_tile, kg, lane);
                }
            }
        });

    Ok((qweight, scales))
}

/// Quantizes row-major MXFP8 (`F8_E4M3` weights + `UE8M0` block-32 scales) `[n, k]` directly
/// into tiled `W4A16_G128` `(qweight, scales)` in parallel without allocating an intermediate
/// `Vec<f32>`.
///
/// Bit-exact with [`dequantize_mxfp8_e4m3_ue8m0`] followed by [`quantize_pack_w4a16_g128`].
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_w4a16_g128_mxfp8(
    weights_fp8_u8: &[u8],
    scales_ue8m0_u8: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    let scale_k = k / 32;
    if weights_fp8_u8.len() != n * k || scales_ue8m0_u8.len() != n * scale_k {
        return Err(HfError::InvalidShape(format!(
            "MXFP8->W4A16 length mismatch for ({n}, {k}): w={} s={}",
            weights_fp8_u8.len(),
            scales_ue8m0_u8.len()
        )));
    }
    let fp8_lut = fp8_e4m3fn_lut();
    let ue8_lut = ue8m0_lut();
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut qweight = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            let mut grp = [0.0f32; W4A16G128Spec::GROUP_SIZE];
            for lane in 0..W4A16G128Spec::TILE_N {
                let row = nt * W4A16G128Spec::TILE_N + lane;
                let w_row = &weights_fp8_u8[row * k..(row + 1) * k];
                let s_row = &scales_ue8m0_u8[row * scale_k..(row + 1) * scale_k];
                for kg in 0..num_kg {
                    for sub_blk in 0..4 {
                        let s_val = ue8_lut[usize::from(s_row[kg * 4 + sub_blk])];
                        let w_base = kg * W4A16G128Spec::GROUP_SIZE + sub_blk * 32;
                        let g_base = sub_blk * 32;
                        for j in 0..32 {
                            grp[g_base + j] = fp8_lut[usize::from(w_row[w_base + j])] * s_val;
                        }
                    }
                    quantize_w4_group128_into(&grp, qw_tile, sc_tile, kg, lane);
                }
            }
        });

    Ok((qweight, scales))
}

/// Directly converts one Inkling-2-Mini MXFP8 `w13` expert `[2 * inter, k]` (even rows = gate,
/// odd rows = up) into `TILE_N = 16` gate/up-interleaved `W4A16_G128` `(qweight, scales)` with
/// zero intermediate `Vec<f32>` allocation.
///
/// Bit-exact with `dequantize_mxfp8_e4m3_ue8m0` -> `deinterleave_w13_gate_up` ->
/// `interleave_gate_up` -> `quantize_pack_w4a16_g128`.
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_w4a16_g128_mxfp8_w13(
    w13_fp8_u8: &[u8],
    s13_ue8m0_u8: &[u8],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(inter, k)?;
    let two_inter = 2 * inter;
    let scale_k = k / 32;
    if w13_fp8_u8.len() != two_inter * k || s13_ue8m0_u8.len() != two_inter * scale_k {
        return Err(HfError::InvalidShape(format!(
            "MXFP8 w13->W4A16 length mismatch for ({inter}, {k}): w={} s={}",
            w13_fp8_u8.len(),
            s13_ue8m0_u8.len()
        )));
    }
    let fp8_lut = fp8_e4m3fn_lut();
    let ue8_lut = ue8m0_lut();
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut qweight = vec![0u32; W4A16G128Spec::qweight_u32_count(two_inter, k)];
    let mut scales = vec![0u16; W4A16G128Spec::scale_f16_count(two_inter, k)];

    // Tile `2*t` holds gate rows `[t*16 .. (t+1)*16]` (even rows `2*r` in `w13`),
    // tile `2*t + 1` holds up rows `[t*16 .. (t+1)*16]` (odd rows `2*r + 1` in `w13`).
    let mut grp = [0.0f32; W4A16G128Spec::GROUP_SIZE];
    for nt in 0..(two_inter / W4A16G128Spec::TILE_N) {
        let is_up = nt & 1;
        let base_r = (nt / 2) * W4A16G128Spec::TILE_N;
        let qw_tile = &mut qweight[nt * qw_per_tile..(nt + 1) * qw_per_tile];
        let sc_tile = &mut scales[nt * sc_per_tile..(nt + 1) * sc_per_tile];
        for lane in 0..W4A16G128Spec::TILE_N {
            let src_row = 2 * (base_r + lane) + is_up;
            let w_row = &w13_fp8_u8[src_row * k..(src_row + 1) * k];
            let s_row = &s13_ue8m0_u8[src_row * scale_k..(src_row + 1) * scale_k];
            for kg in 0..num_kg {
                for sub_blk in 0..4 {
                    let s_val = ue8_lut[usize::from(s_row[kg * 4 + sub_blk])];
                    let w_base = kg * W4A16G128Spec::GROUP_SIZE + sub_blk * 32;
                    let g_base = sub_blk * 32;
                    for j in 0..32 {
                        grp[g_base + j] = fp8_lut[usize::from(w_row[w_base + j])] * s_val;
                    }
                }
                quantize_w4_group128_into(&grp, qw_tile, sc_tile, kg, lane);
            }
        }
    }

    Ok((qweight, scales))
}

/// Unpacks tiled `W4A16_G128` `(qweight, scales)` back to row-major FP32 `[n, k]`.
///
/// # Errors
///
/// Returns [`HfError::Core`] on invalid shape or slice length mismatch.
pub fn unpack_w4a16_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, HfError> {
    Ok(xedeek_core::quant::w4a16::dequantize_unpack_w4a16_g128(
        qweight, scales, n, k,
    )?)
}

/// Quantizes and packs row-major FP32 `[n, k]` into canonical `W3A16_G64` (2+1 split-plane)
/// using the exact 15-point ascending MSE clipping grid (`np.linspace(0.65, 1.00, 15, f32)`).
///
/// Runs the canonical 15-point ascending MSE search in parallel across `TILE_N = 16` tiles.
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_w3a16_g64_mse15(
    w_nk: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w3a16_shape(n, k)?;
    if w_nk.len() != n * k {
        return Err(HfError::InvalidShape(format!(
            "W3A16_G64 src length mismatch: expected {}, got {}",
            n * k,
            w_nk.len()
        )));
    }

    // Exact IEEE-754 f32 values of `np.linspace(0.65, 1.00, 15, dtype=np.float32)`.
    const MULT_GRID: [f32; 15] = [
        0.650_f32, 0.675_f32, 0.700_f32, 0.725_f32, 0.750_f32, 0.775_f32, 0.800_f32, 0.825_f32,
        0.850_f32, 0.875_f32, 0.900_f32, 0.925_f32, 0.950_f32, 0.975_f32, 1.000_f32,
    ];

    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    let sc_per_tile = num_kg * W3A16G64Spec::TILE_N;

    let mut qweight = vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)];
    let mut scales = vec![0u16; W3A16G64Spec::scales_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            for lane in 0..W3A16G64Spec::TILE_N {
                let row = nt * W3A16G64Spec::TILE_N + lane;
                let row_slice = &w_nk[row * k..(row + 1) * k];
                for kg in 0..num_kg {
                    let grp = &row_slice
                        [kg * W3A16G64Spec::GROUP_SIZE..(kg + 1) * W3A16G64Spec::GROUP_SIZE];
                    let mut max_pos = 0.0f32;
                    let mut max_neg = 0.0f32;
                    for &v in grp {
                        if v > max_pos {
                            max_pos = v;
                        }
                        if -v > max_neg {
                            max_neg = -v;
                        }
                    }
                    let s0 = (max_pos / 3.0f32).max(max_neg / 4.0f32);

                    let mut best_err = f32::INFINITY;
                    let mut best_scale_h = 0u16;
                    for &mult in &MULT_GRID {
                        let cand_h = f32_to_f16_bits(s0 * mult);
                        let cand_f32 = f16_bits_to_f32(cand_h);
                        let inv_s = if cand_f32 > 0.0 { 1.0 / cand_f32 } else { 0.0 };
                        let mut err = 0.0f32;
                        for &v in grp {
                            let q_cand = (v * inv_s).round_ties_even().clamp(-4.0, 3.0);
                            let diff = v - q_cand * cand_f32;
                            err += diff * diff;
                        }
                        if err < best_err {
                            best_err = err;
                            best_scale_h = cand_h;
                        }
                    }

                    let scale_f32 = f16_bits_to_f32(best_scale_h);
                    let inv_scale = if scale_f32 > 0.0 {
                        1.0 / scale_f32
                    } else {
                        0.0
                    };
                    sc_tile[kg * W3A16G64Spec::TILE_N + lane] = best_scale_h;

                    let mut u_vals = [0u32; W3A16G64Spec::GROUP_SIZE];
                    for (slot, &v) in u_vals.iter_mut().zip(grp.iter()) {
                        let q = ((v * inv_scale).round_ties_even() as i32)
                            .clamp(W3A16G64Spec::Q_MIN, W3A16G64Spec::Q_MAX);
                        *slot = (q + W3A16G64Spec::ZERO_OFFSET) as u32;
                    }

                    let blk_base = kg * W3A16G64Spec::U32_PER_TILE_GROUP;
                    for p in 0..W3A16G64Spec::LO2_SUBS_PER_GROUP {
                        let mut lo2_word = 0u32;
                        let base = p * 16;
                        for j in 0..16 {
                            lo2_word |= (u_vals[base + j] & 3) << (2 * j);
                        }
                        qw_tile[blk_base + p * W3A16G64Spec::TILE_N + lane] = lo2_word;
                    }

                    for q in 0..W3A16G64Spec::HI1_SUBS_PER_GROUP {
                        let mut hi1_word = 0u32;
                        let base = q * 32;
                        for j in 0..32 {
                            hi1_word |= ((u_vals[base + j] >> 2) & 1) << j;
                        }
                        qw_tile[blk_base
                            + W3A16G64Spec::LO2_U32_PER_GROUP
                            + q * W3A16G64Spec::TILE_N
                            + lane] = hi1_word;
                    }
                }
            }
        });

    Ok((qweight, scales))
}

/// Unpacks canonical `W3A16_G64` `(qw, scales)` back to row-major FP32 `[n, k]`.
///
/// # Errors
///
/// Returns [`HfError::Core`] on invalid shape or buffer length mismatch.
pub fn unpack_w3a16_g64(
    qw: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, HfError> {
    let mut out = vec![0.0f32; n * k];
    xedeek_core::quant::w3a16::unpack_w3a16_g64(qw, scales, n, k, &mut out)?;
    Ok(out)
}

#[inline]
fn quantize_q8_group128_into(
    grp: &[f32; Q8G128Spec::GROUP_SIZE],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    kg: usize,
    lane: usize,
) {
    let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale_h = f32_to_f16_bits(max_abs / 127.0);
    let q_scale = f16_bits_to_f32(scale_h);
    let inv_scale = if q_scale > 0.0 { 1.0 / q_scale } else { 0.0 };
    sc_tile[kg * Q8G128Spec::TILE_N + lane] = scale_h;

    for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
        let mut packed = 0u32;
        let base = sub * Q8G128Spec::PACK_PER_U32;
        for j in 0..Q8G128Spec::PACK_PER_U32 {
            let q = ((grp[base + j] * inv_scale).round_ties_even() as i32).clamp(-127, 127);
            let b = u32::from((q as i8) as u8);
            packed |= b << (8 * j);
        }
        qw_tile[(kg * Q8G128Spec::SUBS_PER_GROUP + sub) * Q8G128Spec::TILE_N + lane] = packed;
    }
}

/// Quantizes and packs row-major FP32 `[n, k]` into tiled `Q8_0` group-128 `(qweight, scales)`.
///
/// Bit-exact with [`xedeek_core::quant::q8::quantize_pack_q8_g128`] and parallelized per tile.
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_q8_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    if src_row_major.len() != n * k {
        return Err(HfError::InvalidShape(format!(
            "Q8_0 src length mismatch: expected {}, got {}",
            n * k,
            src_row_major.len()
        )));
    }
    let num_kg = k / Q8G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N;
    let sc_per_tile = num_kg * Q8G128Spec::TILE_N;

    let mut qweight = vec![0u32; Q8G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; Q8G128Spec::scale_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            for lane in 0..Q8G128Spec::TILE_N {
                let row = nt * Q8G128Spec::TILE_N + lane;
                let row_slice = &src_row_major[row * k..(row + 1) * k];
                for kg in 0..num_kg {
                    let grp: &[f32; Q8G128Spec::GROUP_SIZE] = row_slice
                        [kg * Q8G128Spec::GROUP_SIZE..(kg + 1) * Q8G128Spec::GROUP_SIZE]
                        .try_into()
                        .expect("group size 128");
                    quantize_q8_group128_into(grp, qw_tile, sc_tile, kg, lane);
                }
            }
        });

    Ok((qweight, scales))
}

/// Quantizes and packs row-major raw BF16 LE bytes `[n, k]` directly into tiled `Q8_0` group-128
/// `(qweight, scales)` in parallel without allocating an intermediate `Vec<f32>`.
///
/// Bit-exact with `bf16_bytes_to_f32` followed by [`quantize_pack_q8_g128`].
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn quantize_pack_q8_g128_bf16(
    src_bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    if src_bf16_bytes.len() != n * k * 2 {
        return Err(HfError::InvalidShape(format!(
            "Q8_0 BF16 byte length mismatch: expected {}, got {}",
            n * k * 2,
            src_bf16_bytes.len()
        )));
    }
    let num_kg = k / Q8G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N;
    let sc_per_tile = num_kg * Q8G128Spec::TILE_N;
    let pairs = src_bf16_bytes.as_chunks::<2>().0;

    let mut qweight = vec![0u32; Q8G128Spec::qweight_u32_count(n, k)];
    let mut scales = vec![0u16; Q8G128Spec::scale_f16_count(n, k)];

    qweight
        .par_chunks_mut(qw_per_tile)
        .zip(scales.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            let mut grp = [0.0f32; Q8G128Spec::GROUP_SIZE];
            for lane in 0..Q8G128Spec::TILE_N {
                let row = nt * Q8G128Spec::TILE_N + lane;
                let row_bf16 = &pairs[row * k..(row + 1) * k];
                for kg in 0..num_kg {
                    let src_grp =
                        &row_bf16[kg * Q8G128Spec::GROUP_SIZE..(kg + 1) * Q8G128Spec::GROUP_SIZE];
                    for (dst, &b) in grp.iter_mut().zip(src_grp.iter()) {
                        *dst = half::bf16::from_le_bytes(b).to_f32();
                    }
                    quantize_q8_group128_into(&grp, qw_tile, sc_tile, kg, lane);
                }
            }
        });

    Ok((qweight, scales))
}

/// Unpacks tiled `Q8_0` group-128 `(qweight, scales)` back to row-major FP32 `[n, k]`.
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on invalid inputs.
pub fn unpack_q8_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, HfError> {
    validate_w4a16_shape(n, k)?;
    let qw_need = Q8G128Spec::qweight_u32_count(n, k);
    let sc_need = Q8G128Spec::scale_f16_count(n, k);
    if qweight.len() != qw_need {
        return Err(HfError::InvalidShape(format!(
            "Q8_0 qweight length mismatch: expected {qw_need}, got {}",
            qweight.len()
        )));
    }
    if scales.len() != sc_need {
        return Err(HfError::InvalidShape(format!(
            "Q8_0 scales length mismatch: expected {sc_need}, got {}",
            scales.len()
        )));
    }

    let num_kg = k / Q8G128Spec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];
    dst.par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, row_out)| {
            for kg in 0..num_kg {
                let s = f16_bits_to_f32(scales[Q8G128Spec::scale_index(row, kg, num_kg)]);
                let grp =
                    &mut row_out[kg * Q8G128Spec::GROUP_SIZE..(kg + 1) * Q8G128Spec::GROUP_SIZE];
                for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
                    let packed = qweight[Q8G128Spec::qweight_index(row, kg, sub, num_kg)];
                    let base = sub * Q8G128Spec::PACK_PER_U32;
                    for j in 0..Q8G128Spec::PACK_PER_U32 {
                        let q = ((packed >> (8 * j)) & 0xFF) as u8 as i8;
                        grp[base + j] = f32::from(q) * s;
                    }
                }
            }
        });
    Ok(dst)
}

/// Losslessly bit-repacks AutoRound (`auto_gptq`, 4-bit, `group_size=128`, `sym=True`)
/// into tiled `W4A16_G128` `(qweight, scales)` with zero dequant/requant loss.
///
/// - `qweight`: `[k / 8, n]` packed `u32` words.
/// - `scales`: `[k / 128, n]` IEEE-754 `f16` bits.
/// - `qzeros`: optional `[k / 128, n / 8]` `u32` words; every word MUST equal [`AUTOGPTQ_SYM_QZEROS_WORD`].
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] or [`HfError::InvalidInput`] if dimensions mismatch
/// or any `qzeros` word is not `0x7777_7777`.
pub fn repack_autoround_w4a16_g128(
    qweight: &[u32],
    scales: &[u16],
    qzeros: Option<&[u32]>,
    k: usize,
    n: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    let k_div_8 = k / W4A16G128Spec::PACK_PER_U32;
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let num_nt = n / W4A16G128Spec::TILE_N;

    if qweight.len() != k_div_8 * n {
        return Err(HfError::InvalidShape(format!(
            "AutoRound qweight length mismatch: expected {}, got {}",
            k_div_8 * n,
            qweight.len()
        )));
    }
    if scales.len() != num_kg * n {
        return Err(HfError::InvalidShape(format!(
            "AutoRound scales length mismatch: expected {}, got {}",
            num_kg * n,
            scales.len()
        )));
    }
    if let Some(qz) = qzeros {
        let expected_qz = num_kg * (n / 8);
        if qz.len() != expected_qz {
            return Err(HfError::InvalidShape(format!(
                "AutoRound qzeros length mismatch: expected {expected_qz}, got {}",
                qz.len()
            )));
        }
        if let Some(&bad) = qz.iter().find(|&&v| v != AUTOGPTQ_SYM_QZEROS_WORD) {
            return Err(HfError::InvalidInput(format!(
                "AutoRound symmetric repack requires all qzeros == 0x{AUTOGPTQ_SYM_QZEROS_WORD:08x} (zp=8), got 0x{bad:08x}"
            )));
        }
    }

    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut out_qw = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut out_sc = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    if num_nt >= 8 {
        out_qw
            .par_chunks_mut(qw_per_tile)
            .zip(out_sc.par_chunks_mut(sc_per_tile))
            .enumerate()
            .for_each(|(nt, (qw_tile, sc_tile))| {
                repack_autoround_w4_tile(qweight, scales, qw_tile, sc_tile, nt, num_kg, n);
            });
    } else {
        for nt in 0..num_nt {
            let qw_tile = &mut out_qw[nt * qw_per_tile..(nt + 1) * qw_per_tile];
            let sc_tile = &mut out_sc[nt * sc_per_tile..(nt + 1) * sc_per_tile];
            repack_autoround_w4_tile(qweight, scales, qw_tile, sc_tile, nt, num_kg, n);
        }
    }

    Ok((out_qw, out_sc))
}

#[inline]
fn repack_autoround_w4_tile(
    qweight: &[u32],
    scales: &[u16],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    nt: usize,
    num_kg: usize,
    n: usize,
) {
    let n0 = nt * W4A16G128Spec::TILE_N;
    for kg in 0..num_kg {
        let sc_dst_base = kg * W4A16G128Spec::TILE_N;
        let sc_src_base = kg * n + n0;
        sc_tile[sc_dst_base..sc_dst_base + W4A16G128Spec::TILE_N]
            .copy_from_slice(&scales[sc_src_base..sc_src_base + W4A16G128Spec::TILE_N]);

        for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
            let qw_dst_base = (kg * W4A16G128Spec::SUBS_PER_GROUP + sub) * W4A16G128Spec::TILE_N;
            let qw_src_base = (kg * W4A16G128Spec::SUBS_PER_GROUP + sub) * n + n0;
            qw_tile[qw_dst_base..qw_dst_base + W4A16G128Spec::TILE_N]
                .copy_from_slice(&qweight[qw_src_base..qw_src_base + W4A16G128Spec::TILE_N]);
        }
    }
}

/// Losslessly bit-repacks AutoRound / AutoGPTQ 3-bit (`bits = 3`, `group_size = 64`, `sym = true`)
/// into canonical XeDeek 2+1 split-plane `W3A16_G64` `(qweight, scales)` with zero dequant/requant loss.
///
/// - `qweight`: `[k / 32 * 3, n]` packed `u32` words (every 3 rows along axis 0 pack 32 consecutive
///   3-bit unsigned codes `u = q + 4` in `0..=7` as a contiguous 96-bit little-endian bitstream).
/// - `scales`: `[k / 64, n]` IEEE-754 `f16` bits.
/// - `qzeros`: optional `[k / 64, n / 32 * 3]` `u32` words; every 3-word triple MUST equal
///   [`AUTOGPTQ_SYM_QZEROS_3BIT_WORDS`] (`zp = 4`, stored as `zp - 1 = 3`).
///
/// # Errors
///
/// Returns [`HfError::Core`], [`HfError::InvalidShape`], or [`HfError::InvalidInput`]
/// if dimensions mismatch or any `qzeros` triple is non-symmetric.
pub fn repack_autoround_w3a16_g64(
    qweight: &[u32],
    scales: &[u16],
    qzeros: Option<&[u32]>,
    k: usize,
    n: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w3a16_shape(n, k)?;
    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    let num_nt = n / W3A16G64Spec::TILE_N;
    let k_packed_rows = (k / 32) * 3;

    if qweight.len() != k_packed_rows * n {
        return Err(HfError::InvalidShape(format!(
            "AutoRound 3-bit qweight length mismatch: expected {}, got {}",
            k_packed_rows * n,
            qweight.len()
        )));
    }
    if scales.len() != num_kg * n {
        return Err(HfError::InvalidShape(format!(
            "AutoRound 3-bit scales length mismatch: expected {}, got {}",
            num_kg * n,
            scales.len()
        )));
    }
    if let Some(qz) = qzeros {
        if !n.is_multiple_of(32) {
            return Err(HfError::InvalidShape(format!(
                "AutoRound 3-bit qzeros requires n ({n}) divisible by 32"
            )));
        }
        let expected_qz = num_kg * (n / 32) * 3;
        if qz.len() != expected_qz {
            return Err(HfError::InvalidShape(format!(
                "AutoRound 3-bit qzeros length mismatch: expected {expected_qz}, got {}",
                qz.len()
            )));
        }
        for (triple_idx, chunk) in qz.as_chunks::<3>().0.iter().enumerate() {
            if *chunk != AUTOGPTQ_SYM_QZEROS_3BIT_WORDS {
                return Err(HfError::InvalidInput(format!(
                    "AutoRound 3-bit symmetric repack requires all qzeros triples == [{:#010x}, {:#010x}, {:#010x}] (zp=4), got [{:#010x}, {:#010x}, {:#010x}] at triple {triple_idx}",
                    AUTOGPTQ_SYM_QZEROS_3BIT_WORDS[0],
                    AUTOGPTQ_SYM_QZEROS_3BIT_WORDS[1],
                    AUTOGPTQ_SYM_QZEROS_3BIT_WORDS[2],
                    chunk[0],
                    chunk[1],
                    chunk[2],
                )));
            }
        }
    }

    let qw_per_tile = num_kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    let sc_per_tile = num_kg * W3A16G64Spec::TILE_N;

    let mut out_qw = vec![0u32; W3A16G64Spec::qweights_u32_count(n, k)];
    let mut out_sc = vec![0u16; W3A16G64Spec::scales_f16_count(n, k)];

    out_qw
        .par_chunks_mut(qw_per_tile)
        .zip(out_sc.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            debug_assert!(nt < num_nt);
            for lane in 0..W3A16G64Spec::TILE_N {
                let row = nt * W3A16G64Spec::TILE_N + lane;
                for kg in 0..num_kg {
                    sc_tile[kg * W3A16G64Spec::TILE_N + lane] = scales[kg * n + row];

                    let mut u_vals = [0u32; W3A16G64Spec::GROUP_SIZE];
                    for half in 0..2 {
                        let base_r = kg * 6 + half * 3;
                        let w0 = qweight[base_r * n + row];
                        let w1 = qweight[(base_r + 1) * n + row];
                        let w2 = qweight[(base_r + 2) * n + row];
                        let bits96 =
                            u128::from(w0) | (u128::from(w1) << 32) | (u128::from(w2) << 64);
                        for m in 0..32 {
                            u_vals[half * 32 + m] = ((bits96 >> (3 * m)) & 0x7) as u32;
                        }
                    }

                    let blk_base = kg * W3A16G64Spec::U32_PER_TILE_GROUP;
                    for p in 0..W3A16G64Spec::LO2_SUBS_PER_GROUP {
                        let mut lo2_word = 0u32;
                        let base = p * 16;
                        for j in 0..16 {
                            lo2_word |= (u_vals[base + j] & 3) << (2 * j);
                        }
                        qw_tile[blk_base + p * W3A16G64Spec::TILE_N + lane] = lo2_word;
                    }
                    for q in 0..W3A16G64Spec::HI1_SUBS_PER_GROUP {
                        let mut hi1_word = 0u32;
                        let base = q * 32;
                        for j in 0..32 {
                            hi1_word |= ((u_vals[base + j] >> 2) & 1) << j;
                        }
                        qw_tile[blk_base
                            + W3A16G64Spec::LO2_U32_PER_GROUP
                            + q * W3A16G64Spec::TILE_N
                            + lane] = hi1_word;
                    }
                }
            }
        });

    Ok((out_qw, out_sc))
}

/// Losslessly bit-repacks Neural Magic / vLLM `compressed-tensors` (`pack-quantized`,
/// `num_bits = 4`, `group_size = 128`, `symmetric = true`) into tiled `W4A16_G128` `(qweight, scales)`.
///
/// - `weight_packed`: row-major `[n, k / 8]` `u32` words where each word packs 8 contiguous
///   K-nibbles shifted by `+8` (`u = q + 8` in `0..=15`, identical bit-for-bit to `W4A16_G128`).
/// - `weight_scale`: row-major `[n, k / 128]` IEEE-754 `f16` bits.
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] if dimensions mismatch.
pub fn repack_compressed_tensors_w4a16_g128(
    weight_packed: &[u32],
    weight_scale: &[u16],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    let k_div_8 = k / W4A16G128Spec::PACK_PER_U32;
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;

    if weight_packed.len() != n * k_div_8 {
        return Err(HfError::InvalidShape(format!(
            "compressed-tensors weight_packed length mismatch: expected {}, got {}",
            n * k_div_8,
            weight_packed.len()
        )));
    }
    if weight_scale.len() != n * num_kg {
        return Err(HfError::InvalidShape(format!(
            "compressed-tensors weight_scale length mismatch: expected {}, got {}",
            n * num_kg,
            weight_scale.len()
        )));
    }

    let qw_per_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_per_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut out_qw = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
    let mut out_sc = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];

    out_qw
        .par_chunks_mut(qw_per_tile)
        .zip(out_sc.par_chunks_mut(sc_per_tile))
        .enumerate()
        .for_each(|(nt, (qw_tile, sc_tile))| {
            for lane in 0..W4A16G128Spec::TILE_N {
                let row = nt * W4A16G128Spec::TILE_N + lane;
                let wp_row = &weight_packed[row * k_div_8..(row + 1) * k_div_8];
                let ws_row = &weight_scale[row * num_kg..(row + 1) * num_kg];
                for kg in 0..num_kg {
                    sc_tile[kg * W4A16G128Spec::TILE_N + lane] = ws_row[kg];
                    for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                        qw_tile[(kg * W4A16G128Spec::SUBS_PER_GROUP + sub)
                            * W4A16G128Spec::TILE_N
                            + lane] = wp_row[kg * W4A16G128Spec::SUBS_PER_GROUP + sub];
                    }
                }
            }
        });

    Ok((out_qw, out_sc))
}
/// into `[2 * inter, hidden]` ordered as `[gate_t0, up_t0, gate_t1, up_t1, ...]`.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if shapes mismatch or `inter % 16 != 0`.
pub fn interleave_gate_up(
    w_gate: &[f32],
    w_up: &[f32],
    inter: usize,
    hidden: usize,
) -> Result<Vec<f32>, HfError> {
    if !inter.is_multiple_of(W4A16G128Spec::TILE_N) {
        return Err(HfError::InvalidShape(format!(
            "gate/up intermediate size {inter} must be divisible by {}",
            W4A16G128Spec::TILE_N
        )));
    }
    if w_gate.len() != inter * hidden || w_up.len() != inter * hidden {
        return Err(HfError::InvalidShape(format!(
            "gate/up buffer length mismatch: expected {}, got gate={} up={}",
            inter * hidden,
            w_gate.len(),
            w_up.len()
        )));
    }
    let tile_elems = W4A16G128Spec::TILE_N * hidden;
    let nt = inter / W4A16G128Spec::TILE_N;
    let mut out = vec![0.0f32; 2 * inter * hidden];
    for t in 0..nt {
        let g_src = &w_gate[t * tile_elems..(t + 1) * tile_elems];
        let u_src = &w_up[t * tile_elems..(t + 1) * tile_elems];
        out[(2 * t) * tile_elems..(2 * t + 1) * tile_elems].copy_from_slice(g_src);
        out[(2 * t + 1) * tile_elems..(2 * t + 2) * tile_elems].copy_from_slice(u_src);
    }
    Ok(out)
}

/// De-interleaves Inkling-2-Mini fused `w13` rows `[outer, 2 * inter, hidden]` into
/// `(gate = even rows, up = odd rows)`, each `[outer, inter, hidden]`.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `two_inter` is odd or `w13.len()` mismatches.
pub fn deinterleave_w13_gate_up(
    w13: &[f32],
    outer: usize,
    two_inter: usize,
    hidden: usize,
) -> Result<(Vec<f32>, Vec<f32>), HfError> {
    if !two_inter.is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "w13 row dimension {two_inter} must be even"
        )));
    }
    let expected = outer * two_inter * hidden;
    if w13.len() != expected {
        return Err(HfError::InvalidShape(format!(
            "w13 length mismatch: expected {expected}, got {}",
            w13.len()
        )));
    }
    let inter = two_inter / 2;
    let mut gate = vec![0.0f32; outer * inter * hidden];
    let mut up = vec![0.0f32; outer * inter * hidden];
    for o in 0..outer {
        for r in 0..inter {
            let src_g = (o * two_inter + 2 * r) * hidden;
            let src_u = (o * two_inter + 2 * r + 1) * hidden;
            let dst = (o * inter + r) * hidden;
            gate[dst..dst + hidden].copy_from_slice(&w13[src_g..src_g + hidden]);
            up[dst..dst + hidden].copy_from_slice(&w13[src_u..src_u + hidden]);
        }
    }
    Ok((gate, up))
}

/// Interleaves pre-packed `W4A16_G128` gate and up buffers tile-by-tile (`TILE_N = 16`).
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on mismatch.
pub fn interleave_w4a16_gate_up(
    gate_qw: &[u32],
    gate_sc: &[u16],
    up_qw: &[u32],
    up_sc: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(inter, k)?;
    let qw_len = W4A16G128Spec::qweight_u32_count(inter, k);
    let sc_len = W4A16G128Spec::scale_f16_count(inter, k);
    if gate_qw.len() != qw_len
        || up_qw.len() != qw_len
        || gate_sc.len() != sc_len
        || up_sc.len() != sc_len
    {
        return Err(HfError::InvalidShape(format!(
            "interleave_w4a16_gate_up shape mismatch for ({inter}, {k})"
        )));
    }

    let num_nt = inter / W4A16G128Spec::TILE_N;
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    let qw_tile = num_kg * W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;
    let sc_tile = num_kg * W4A16G128Spec::TILE_N;

    let mut out_qw = vec![0u32; 2 * qw_len];
    let mut out_sc = vec![0u16; 2 * sc_len];
    for t in 0..num_nt {
        out_qw[(2 * t) * qw_tile..(2 * t + 1) * qw_tile]
            .copy_from_slice(&gate_qw[t * qw_tile..(t + 1) * qw_tile]);
        out_qw[(2 * t + 1) * qw_tile..(2 * t + 2) * qw_tile]
            .copy_from_slice(&up_qw[t * qw_tile..(t + 1) * qw_tile]);

        out_sc[(2 * t) * sc_tile..(2 * t + 1) * sc_tile]
            .copy_from_slice(&gate_sc[t * sc_tile..(t + 1) * sc_tile]);
        out_sc[(2 * t + 1) * sc_tile..(2 * t + 2) * sc_tile]
            .copy_from_slice(&up_sc[t * sc_tile..(t + 1) * sc_tile]);
    }
    Ok((out_qw, out_sc))
}

/// Interleaves pre-packed `W3A16_G64` gate and up buffers tile-by-tile (`TILE_N = 16`).
///
/// # Errors
///
/// Returns [`HfError::Core`] or [`HfError::InvalidShape`] on mismatch.
pub fn interleave_w3a16_gate_up(
    gate_qw: &[u32],
    gate_sc: &[u16],
    up_qw: &[u32],
    up_sc: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w3a16_shape(inter, k)?;
    let qw_len = W3A16G64Spec::qweights_u32_count(inter, k);
    let sc_len = W3A16G64Spec::scales_f16_count(inter, k);
    if gate_qw.len() != qw_len
        || up_qw.len() != qw_len
        || gate_sc.len() != sc_len
        || up_sc.len() != sc_len
    {
        return Err(HfError::InvalidShape(format!(
            "interleave_w3a16_gate_up shape mismatch for ({inter}, {k})"
        )));
    }

    let num_nt = inter / W3A16G64Spec::TILE_N;
    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    let qw_tile = num_kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    let sc_tile = num_kg * W3A16G64Spec::TILE_N;

    let mut out_qw = vec![0u32; 2 * qw_len];
    let mut out_sc = vec![0u16; 2 * sc_len];
    for t in 0..num_nt {
        out_qw[(2 * t) * qw_tile..(2 * t + 1) * qw_tile]
            .copy_from_slice(&gate_qw[t * qw_tile..(t + 1) * qw_tile]);
        out_qw[(2 * t + 1) * qw_tile..(2 * t + 2) * qw_tile]
            .copy_from_slice(&up_qw[t * qw_tile..(t + 1) * qw_tile]);

        out_sc[(2 * t) * sc_tile..(2 * t + 1) * sc_tile]
            .copy_from_slice(&gate_sc[t * sc_tile..(t + 1) * sc_tile]);
        out_sc[(2 * t + 1) * sc_tile..(2 * t + 2) * sc_tile]
            .copy_from_slice(&up_sc[t * sc_tile..(t + 1) * sc_tile]);
    }
    Ok((out_qw, out_sc))
}
///
/// # Errors
///
/// Returns [`HfError::Core`], [`HfError::InvalidShape`], or [`HfError::InvalidInput`]
/// if `row_ids.len() % 16 != 0` or any row ID is out of bounds.
pub fn gather_w4a16_rows(
    qw: &[u32],
    sc: &[u16],
    row_ids: &[u32],
    total_rows: usize,
    cols: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(total_rows, cols)?;
    let n_out = row_ids.len();
    if !n_out.is_multiple_of(W4A16G128Spec::TILE_N) {
        return Err(HfError::InvalidShape(format!(
            "selected row count {n_out} must be divisible by {}",
            W4A16G128Spec::TILE_N
        )));
    }
    if qw.len() != W4A16G128Spec::qweight_u32_count(total_rows, cols)
        || sc.len() != W4A16G128Spec::scale_f16_count(total_rows, cols)
    {
        return Err(HfError::InvalidShape(format!(
            "gather_w4a16_rows input buffer length mismatch for ({total_rows}, {cols})"
        )));
    }
    for &rid in row_ids {
        if (rid as usize) >= total_rows {
            return Err(HfError::InvalidInput(format!(
                "row_id {rid} out of bounds for total_rows={total_rows}"
            )));
        }
    }

    let num_kg = cols / W4A16G128Spec::GROUP_SIZE;
    let mut out_qw = vec![0u32; W4A16G128Spec::qweight_u32_count(n_out, cols)];
    let mut out_sc = vec![0u16; W4A16G128Spec::scale_f16_count(n_out, cols)];

    for (out_row, &src_row_u32) in row_ids.iter().enumerate() {
        let src_row = src_row_u32 as usize;
        for kg in 0..num_kg {
            out_sc[W4A16G128Spec::scale_index(out_row, kg, num_kg)] =
                sc[W4A16G128Spec::scale_index(src_row, kg, num_kg)];
            for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                out_qw[W4A16G128Spec::qweight_index(out_row, kg, sub, num_kg)] =
                    qw[W4A16G128Spec::qweight_index(src_row, kg, sub, num_kg)];
            }
        }
    }

    Ok((out_qw, out_sc))
}

/// Packs dynamic Hyper-Connections (`hc = 4`, `W4A16_G128` or `Q8_0`) into a typed [`DynamicHcPacked`].
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] or [`HfError::Core`] if dimensions are invalid.
pub fn pack_dynamic_hc(
    down_f32: &[f32],
    up_f32: &[f32],
    inject_f32: Option<&[f32]>,
    hc_lowrank: usize,
    hc_hidden: usize,
    use_q8: bool,
) -> Result<DynamicHcPacked, HfError> {
    if down_f32.len() != hc_lowrank * hc_hidden {
        return Err(HfError::InvalidShape(format!(
            "DHC down length mismatch: expected {}, got {}",
            hc_lowrank * hc_hidden,
            down_f32.len()
        )));
    }
    if up_f32.len() != hc_hidden * hc_lowrank {
        return Err(HfError::InvalidShape(format!(
            "DHC up length mismatch: expected {}, got {}",
            hc_hidden * hc_lowrank,
            up_f32.len()
        )));
    }
    let up_k_pad = align_up_u64(hc_lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
    let mut up_padded = vec![0.0f32; hc_hidden * up_k_pad];
    for r in 0..hc_hidden {
        up_padded[r * up_k_pad..r * up_k_pad + hc_lowrank]
            .copy_from_slice(&up_f32[r * hc_lowrank..(r + 1) * hc_lowrank]);
    }

    let (dtype, down_qw, down_sc, up_qw, up_sc) = if use_q8 {
        let (dq, ds) = quantize_pack_q8_g128(down_f32, hc_lowrank, hc_hidden)?;
        let (uq, us) = quantize_pack_q8_g128(&up_padded, hc_hidden, up_k_pad)?;
        (TensorDType::Q8_0, dq, ds, uq, us)
    } else {
        let (dq, ds) = quantize_pack_w4a16_g128(down_f32, hc_lowrank, hc_hidden)?;
        let (uq, us) = quantize_pack_w4a16_g128(&up_padded, hc_hidden, up_k_pad)?;
        (TensorDType::W4A16G128, dq, ds, uq, us)
    };

    let inject_f16 = inject_f32.map(|inj| {
        let mut out = Vec::with_capacity(inj.len() * 2);
        for &v in inj {
            out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        out
    });

    Ok(DynamicHcPacked {
        dtype,
        lowrank: hc_lowrank,
        up_k_pad,
        down_qw: cast_slice::<u32, u8>(&down_qw).to_vec(),
        down_sc: cast_slice::<u16, u8>(&down_sc).to_vec(),
        up_qw: cast_slice::<u32, u8>(&up_qw).to_vec(),
        up_sc: cast_slice::<u16, u8>(&up_sc).to_vec(),
        inject_f16,
    })
}

/// Packs Layer-1 PLE key/value projections as a typed [`PleProjPacked`] (`W4A16_G128` or `Q8_0`).
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] or [`HfError::Core`] on invalid inputs.
pub fn pack_real_ple_proj(
    key_proj_f32: &[f32],
    val_proj_f32: &[f32],
    key_rows: usize,
    val_rows: usize,
    cols: usize,
    use_q8: bool,
) -> Result<PleProjPacked, HfError> {
    if key_proj_f32.len() != key_rows * cols || val_proj_f32.len() != val_rows * cols {
        return Err(HfError::InvalidShape(format!(
            "PLE proj length mismatch for key=({key_rows},{cols}) val=({val_rows},{cols})"
        )));
    }
    let (dtype, k_qw, k_sc, v_qw, v_sc) = if use_q8 {
        let (kq, ks) = quantize_pack_q8_g128(key_proj_f32, key_rows, cols)?;
        let (vq, vs) = quantize_pack_q8_g128(val_proj_f32, val_rows, cols)?;
        (TensorDType::Q8_0, kq, ks, vq, vs)
    } else {
        let (kq, ks) = quantize_pack_w4a16_g128(key_proj_f32, key_rows, cols)?;
        let (vq, vs) = quantize_pack_w4a16_g128(val_proj_f32, val_rows, cols)?;
        (TensorDType::W4A16G128, kq, ks, vq, vs)
    };

    Ok(PleProjPacked {
        dtype,
        key_rows,
        val_rows,
        in_cols: cols,
        key_qw: cast_slice::<u32, u8>(&k_qw).to_vec(),
        key_sc: cast_slice::<u16, u8>(&k_sc).to_vec(),
        val_qw: cast_slice::<u32, u8>(&v_qw).to_vec(),
        val_sc: cast_slice::<u16, u8>(&v_sc).to_vec(),
    })
}

/// Packs Layer-1 PLE hash metadata + 3 `RMSNorm(1+w)` vectors + dilated conv1d weights into [`PleMetaPacked`].
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if vector lengths are inconsistent.
pub fn pack_real_ple_meta(
    eos_token_id: i64,
    layer_multipliers: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
    norm_key_p1: &[f32],
    norm_query_p1: &[f32],
    norm_conv_p1: &[f32],
    conv1d_tap_major: &[f32],
    conv_k: usize,
) -> Result<PleMetaPacked, HfError> {
    let hc_hidden = norm_key_p1.len();
    if norm_query_p1.len() != hc_hidden || norm_conv_p1.len() != hc_hidden {
        return Err(HfError::InvalidShape(
            "PLE norm vectors must share identical hc_hidden length".into(),
        ));
    }
    if conv1d_tap_major.len() != conv_k * hc_hidden {
        return Err(HfError::InvalidShape(format!(
            "PLE conv1d_tap_major length {} != conv_k({conv_k}) * hc_hidden({hc_hidden})",
            conv1d_tap_major.len()
        )));
    }
    let ngram_size = layer_multipliers.len();
    let n_heads = vocab_sizes.len();
    if ngram_size < 3 || n_heads == 0 || !n_heads.is_multiple_of(2) || hc_hidden == 0 || conv_k == 0
    {
        return Err(HfError::InvalidShape(
            "invalid PLE metadata dimensions (requires ngram_size >= 3 and even n_heads > 0)"
                .into(),
        ));
    }
    if vocab_sizes.len() != offsets.len()
        || vocab_sizes
            .iter()
            .zip(offsets)
            .any(|(&vs, &ro)| vs <= 0 || ro < 0)
    {
        return Err(HfError::InvalidShape(
            "PLE metadata requires positive vocab_sizes and non-negative offsets".into(),
        ));
    }
    Ok(PleMetaPacked {
        ngram_size,
        n_heads,
        hc_hidden,
        conv_k,
        eos_token_id,
        multipliers: layer_multipliers.to_vec(),
        vocab_sizes: vocab_sizes.to_vec(),
        offsets: offsets.to_vec(),
        norm_key_w: norm_key_p1.to_vec(),
        norm_query_w: norm_query_p1.to_vec(),
        norm_conv_w: norm_conv_p1.to_vec(),
        conv_w: conv1d_tap_major.to_vec(),
    })
}

/// Packs `[total_rows, row_dim]` FP32 into symmetric per-row `W4A16` payload rows
/// (`row_dim / 2` nibble bytes + 2-byte LE FP16 scale per row) for optional in-RAM PLE compression.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `row_dim` is odd or slice length mismatches.
pub fn pack_ple_w4a16_table(
    rows_f32: &[f32],
    total_rows: usize,
    row_dim: usize,
) -> Result<Vec<u8>, HfError> {
    if row_dim == 0 || !row_dim.is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "PLE W4A16 table requires even non-zero row_dim, got {row_dim}"
        )));
    }
    if rows_f32.len() != total_rows * row_dim {
        return Err(HfError::InvalidShape(format!(
            "PLE table length mismatch: expected {}, got {}",
            total_rows * row_dim,
            rows_f32.len()
        )));
    }
    let row_bytes = (row_dim / 2) + 2;
    let mut out = vec![0u8; total_rows * row_bytes];
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &rows_f32[r * row_dim..(r + 1) * row_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale_h = f32_to_f16_bits(max_abs / 7.0);
            let scale_f32 = f16_bits_to_f32(scale_h);
            let inv_scale = if scale_f32 > 0.0 {
                1.0 / scale_f32
            } else {
                0.0
            };
            for j in 0..(row_dim / 2) {
                let q0 = ((row[2 * j] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
                let q1 = ((row[2 * j + 1] * inv_scale).round_ties_even() as i32).clamp(-8, 7);
                let u0 = (q0 + 8) as u8;
                let u1 = (q1 + 8) as u8;
                dst[j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
            dst[row_dim / 2..row_bytes].copy_from_slice(&scale_h.to_le_bytes());
        });
    Ok(out)
}

/// Packs `[total_rows, row_dim]` FP32 into symmetric per-row `Q8_0` payload rows
/// (`row_dim` signed `i8` bytes in `[-127, 127]` + 2-byte LE FP16 scale per row).
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `row_dim == 0` or slice length mismatches.
pub fn pack_ple_q8_table(
    rows_f32: &[f32],
    total_rows: usize,
    row_dim: usize,
) -> Result<Vec<u8>, HfError> {
    if row_dim == 0 {
        return Err(HfError::InvalidShape(
            "PLE Q8_0 table requires non-zero row_dim".into(),
        ));
    }
    if rows_f32.len() != total_rows * row_dim {
        return Err(HfError::InvalidShape(format!(
            "PLE Q8_0 table length mismatch: expected {}, got {}",
            total_rows * row_dim,
            rows_f32.len()
        )));
    }
    let row_bytes = row_dim + 2;
    let mut out = vec![0u8; total_rows * row_bytes];
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &rows_f32[r * row_dim..(r + 1) * row_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale_h = f32_to_f16_bits(max_abs / 127.0);
            let scale_f32 = f16_bits_to_f32(scale_h);
            let inv_scale = if scale_f32 > 0.0 {
                1.0 / scale_f32
            } else {
                0.0
            };
            for (slot, &v) in dst[..row_dim].iter_mut().zip(row.iter()) {
                let q = ((v * inv_scale).round_ties_even() as i32).clamp(-127, 127);
                *slot = (q as i8) as u8;
            }
            dst[row_dim..row_bytes].copy_from_slice(&scale_h.to_le_bytes());
        });
    Ok(out)
}

/// Dequantizes a single symmetric per-row `Q8_0` PLE row (`row_dim` `i8` bytes + 2-byte LE FP16 scale).
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if `row_dim == 0` or buffer lengths are too short.
pub fn dequantize_ple_q8_row(src: &[u8], out: &mut [f32], row_dim: usize) -> Result<(), HfError> {
    if row_dim == 0 || src.len() < row_dim + 2 || out.len() < row_dim {
        return Err(HfError::InvalidShape(format!(
            "PLE Q8_0 row length mismatch for row_dim={row_dim} (src={}, out={})",
            src.len(),
            out.len()
        )));
    }
    let scale_h = u16::from_le_bytes([src[row_dim], src[row_dim + 1]]);
    let scale = f16_bits_to_f32(scale_h);
    for (dst, &byte) in out[..row_dim].iter_mut().zip(&src[..row_dim]) {
        *dst = f32::from(byte as i8) * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_repack_autoround_w4a16_g128_ref(
        qweight: &[u32],
        scales: &[u16],
        k: usize,
        n: usize,
    ) -> (Vec<u32>, Vec<u16>) {
        let num_kg = k / W4A16G128Spec::GROUP_SIZE;
        let num_nt = n / W4A16G128Spec::TILE_N;
        let mut out_qw = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
        let mut out_sc = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];
        for nt in 0..num_nt {
            let n0 = nt * W4A16G128Spec::TILE_N;
            for kg in 0..num_kg {
                let sc_dst_base = (nt * num_kg + kg) * W4A16G128Spec::TILE_N;
                let sc_src_base = kg * n + n0;
                out_sc[sc_dst_base..sc_dst_base + W4A16G128Spec::TILE_N]
                    .copy_from_slice(&scales[sc_src_base..sc_src_base + W4A16G128Spec::TILE_N]);
                for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                    let qw_dst_base = ((nt * num_kg + kg) * W4A16G128Spec::SUBS_PER_GROUP + sub)
                        * W4A16G128Spec::TILE_N;
                    let qw_src_base = (kg * W4A16G128Spec::SUBS_PER_GROUP + sub) * n + n0;
                    out_qw[qw_dst_base..qw_dst_base + W4A16G128Spec::TILE_N].copy_from_slice(
                        &qweight[qw_src_base..qw_src_base + W4A16G128Spec::TILE_N],
                    );
                }
            }
        }
        (out_qw, out_sc)
    }

    #[test]
    fn bf16_bytes_to_f16_bytes_matches_scalar_reference_all_65536_patterns() {
        let raw_bf16: Vec<u8> = (0u16..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let expected_f32 = bf16_bytes_to_f32(&raw_bf16).expect("bf16->f32");
        let expected_f16: Vec<u8> = expected_f32
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let actual_f16 = bf16_bytes_to_f16_bytes(&raw_bf16).expect("bf16->f16");
        assert_eq!(actual_f16, expected_f16);
    }

    #[test]
    fn parallel_repack_autoround_w4a16_g128_matches_scalar_reference() {
        let (k, n) = (512usize, 256usize); // 16 tiles >= parallel threshold (8)
        let qweight: Vec<u32> = (0..(k / 8) * n)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
            .collect();
        let scales: Vec<u16> = (0..(k / 128) * n)
            .map(|i| f32_to_f16_bits(((i % 97) as f32 + 1.0) * 0.01))
            .collect();
        let qzeros = vec![AUTOGPTQ_SYM_QZEROS_WORD; (k / 128) * (n / 8)];

        let (got_qw, got_sc) = repack_autoround_w4a16_g128(&qweight, &scales, Some(&qzeros), k, n)
            .expect("parallel repack");
        let (ref_qw, ref_sc) = scalar_repack_autoround_w4a16_g128_ref(&qweight, &scales, k, n);
        assert_eq!(got_qw, ref_qw);
        assert_eq!(got_sc, ref_sc);
    }

    #[test]
    fn direct_bf16_w4_and_q8_quantizers_match_f32_reference_bit_for_bit() {
        let (n, k) = (48usize, 256usize);
        let raw_bf16: Vec<u8> = (0..n * k)
            .flat_map(|i| {
                let v = ((i as i32 % 401) - 200) as f32 * 0.013_75;
                half::bf16::from_f32(v).to_le_bytes()
            })
            .collect();
        let f32_ref = bf16_bytes_to_f32(&raw_bf16).expect("bf16->f32");

        let w4_direct = quantize_pack_w4a16_g128_bf16(&raw_bf16, n, k).expect("bf16 w4");
        let w4_ref = quantize_pack_w4a16_g128(&f32_ref, n, k).expect("f32 w4");
        assert_eq!(w4_direct, w4_ref);

        let q8_direct = quantize_pack_q8_g128_bf16(&raw_bf16, n, k).expect("bf16 q8");
        let q8_ref = quantize_pack_q8_g128(&f32_ref, n, k).expect("f32 q8");
        assert_eq!(q8_direct, q8_ref);
    }

    #[test]
    fn direct_mxfp8_w4_and_w13_quantizers_match_f32_reference_bit_for_bit() {
        let (inter, k) = (32usize, 256usize);
        let two_inter = 2 * inter;
        let w_fp8: Vec<u8> = (0..two_inter * k)
            .map(|i| ((i * 37 + 11) % 251) as u8)
            .collect();
        let s_ue8: Vec<u8> = (0..two_inter * (k / 32))
            .map(|i| (120 + (i % 15)) as u8)
            .collect();

        let f32_all = dequantize_mxfp8_e4m3_ue8m0(&w_fp8, &s_ue8, two_inter, k).expect("dequant");
        let w4_direct =
            quantize_pack_w4a16_g128_mxfp8(&w_fp8, &s_ue8, two_inter, k).expect("mxfp8 w4");
        let w4_ref = quantize_pack_w4a16_g128(&f32_all, two_inter, k).expect("f32 w4");
        assert_eq!(w4_direct, w4_ref);

        let (g_ref, u_ref) = deinterleave_w13_gate_up(&f32_all, 1, two_inter, k).expect("deint");
        let gu_ref = interleave_gate_up(&g_ref, &u_ref, inter, k).expect("interleave");
        let w13_ref = quantize_pack_w4a16_g128(&gu_ref, two_inter, k).expect("f32 w13");
        let w13_direct =
            quantize_pack_w4a16_g128_mxfp8_w13(&w_fp8, &s_ue8, inter, k).expect("mxfp8 w13");
        assert_eq!(w13_direct, w13_ref);
    }
}
