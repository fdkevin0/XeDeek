//! Conversion-side quantization, dequantization, bit-repacking, and typed weight packers.
//!
//! Reuses canonical layout specifications from [`xedeek_core::quant`] and adds conversion-only
//! codecs (`FP8_E4M3FN`, `UE8M0`, `NVFP4`, `MXFP8`, AutoRound symmetric repack, 15-point MSE
//! `W3A16_G64`, gate/up interleave, W4 row gather, and typed Dynamic HC / Layer-1 PLE packers).

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w3a16::{validate_w3a16_shape, W3A16G64Spec};
use xedeek_core::quant::w4a16::{validate_w4a16_shape, W4A16G128Spec};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::TensorDType;

use crate::HfError;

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

#[must_use]
pub(crate) const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align == 0 {
        val
    } else {
        val.div_ceil(align) * align
    }
}

/// Canonical AutoGPTQ / AutoRound packed `qzeros` word for symmetric 4-bit quantization (`zp = 8`, stored as `zp - 1 = 7`).
pub const AUTOGPTQ_SYM_QZEROS_WORD: u32 = 0x7777_7777;

/// Canonical AutoGPTQ / AutoRound packed `qzeros` 3-word triple (32 values across 96 bits) for
/// symmetric 3-bit quantization (`zp = 4`, stored as `zp - 1 = 3`, `0b011` repeated 32 times).
pub const AUTOGPTQ_SYM_QZEROS_3BIT_WORDS: [u32; 3] = [0xDB6D_B6DB, 0xB6DB_6DB6, 0x6DB6_DB6D];

/// 16-entry NVFP4 E2M1 nibble lookup table.
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn check_len(label: &str, expected: usize, actual: usize) -> Result<(), HfError> {
    if actual != expected {
        return Err(HfError::InvalidShape(format!(
            "{label} length mismatch: expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

#[inline]
fn sym_f16_scale(vals: &[f32], qmax: f32) -> (u16, f32) {
    let max_abs = vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale_h = f32_to_f16_bits(max_abs / qmax);
    let q_scale = f16_bits_to_f32(scale_h);
    (scale_h, if q_scale > 0.0 { 1.0 / q_scale } else { 0.0 })
}

#[inline]
fn pack_w3_split_plane(
    u_vals: &[u32; W3A16G64Spec::GROUP_SIZE],
    qw_tile: &mut [u32],
    kg: usize,
    lane: usize,
) {
    let blk_base = kg * W3A16G64Spec::U32_PER_TILE_GROUP;
    for p in 0..W3A16G64Spec::LO2_SUBS_PER_GROUP {
        let lo2_word = (0..16).fold(0u32, |w, j| w | ((u_vals[p * 16 + j] & 3) << (2 * j)));
        qw_tile[blk_base + p * W3A16G64Spec::TILE_N + lane] = lo2_word;
    }
    for q in 0..W3A16G64Spec::HI1_SUBS_PER_GROUP {
        let hi1_word = (0..32).fold(0u32, |w, j| w | (((u_vals[q * 32 + j] >> 2) & 1) << j));
        qw_tile[blk_base + W3A16G64Spec::LO2_U32_PER_GROUP + q * W3A16G64Spec::TILE_N + lane] =
            hi1_word;
    }
}

trait QuantSpec: Sync {
    const GROUP_SIZE: usize;
    const TILE_N: usize;
    const QW_U32_PER_TILE_GROUP: usize;
    fn validate_shape(n: usize, k: usize) -> Result<(), HfError>;
    fn qw_count(n: usize, k: usize) -> usize;
    fn sc_count(n: usize, k: usize) -> usize;
    fn quantize_group(
        grp: &[f32],
        qw_tile: &mut [u32],
        sc_tile: &mut [u16],
        kg: usize,
        lane: usize,
    );
}

#[inline]
fn quantize_sym_subgroups<S: QuantSpec>(
    grp: &[f32],
    qw_tile: &mut [u32],
    sc_tile: &mut [u16],
    (kg, lane): (usize, usize),
    qmax: f32,
    pack_per_u32: usize,
    encode: impl Fn(f32, f32) -> u32,
) {
    let (scale_h, inv) = sym_f16_scale(grp, qmax);
    sc_tile[kg * S::TILE_N + lane] = scale_h;
    let (subs, bits) = (S::GROUP_SIZE / pack_per_u32, 32 / pack_per_u32);
    for sub in 0..subs {
        let base = sub * pack_per_u32;
        let packed =
            (0..pack_per_u32).fold(0u32, |w, j| w | (encode(grp[base + j], inv) << (bits * j)));
        qw_tile[(kg * subs + sub) * S::TILE_N + lane] = packed;
    }
}

impl QuantSpec for W4A16G128Spec {
    const GROUP_SIZE: usize = Self::GROUP_SIZE;
    const TILE_N: usize = Self::TILE_N;
    const QW_U32_PER_TILE_GROUP: usize = Self::SUBS_PER_GROUP * Self::TILE_N;
    fn validate_shape(n: usize, k: usize) -> Result<(), HfError> {
        Ok(validate_w4a16_shape(n, k)?)
    }
    fn qw_count(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k)
    }
    fn sc_count(n: usize, k: usize) -> usize {
        Self::scale_f16_count(n, k)
    }
    #[inline]
    fn quantize_group(
        grp: &[f32],
        qw_tile: &mut [u32],
        sc_tile: &mut [u16],
        kg: usize,
        lane: usize,
    ) {
        quantize_sym_subgroups::<Self>(
            grp,
            qw_tile,
            sc_tile,
            (kg, lane),
            7.0,
            Self::PACK_PER_U32,
            |v, inv| {
                ((((v * inv).round_ties_even() as i32).clamp(-8, 7) + Self::ZERO_OFFSET) as u32)
                    & 0xF
            },
        );
    }
}

impl QuantSpec for Q8G128Spec {
    const GROUP_SIZE: usize = Self::GROUP_SIZE;
    const TILE_N: usize = Self::TILE_N;
    const QW_U32_PER_TILE_GROUP: usize = Self::SUBS_PER_GROUP * Self::TILE_N;
    fn validate_shape(n: usize, k: usize) -> Result<(), HfError> {
        Ok(validate_w4a16_shape(n, k)?)
    }
    fn qw_count(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k)
    }
    fn sc_count(n: usize, k: usize) -> usize {
        Self::scale_f16_count(n, k)
    }
    #[inline]
    fn quantize_group(
        grp: &[f32],
        qw_tile: &mut [u32],
        sc_tile: &mut [u16],
        kg: usize,
        lane: usize,
    ) {
        quantize_sym_subgroups::<Self>(
            grp,
            qw_tile,
            sc_tile,
            (kg, lane),
            127.0,
            Self::PACK_PER_U32,
            |v, inv| u32::from((((v * inv).round_ties_even() as i32).clamp(-127, 127) as i8) as u8),
        );
    }
}

impl QuantSpec for W3A16G64Spec {
    const GROUP_SIZE: usize = Self::GROUP_SIZE;
    const TILE_N: usize = Self::TILE_N;
    const QW_U32_PER_TILE_GROUP: usize = Self::U32_PER_TILE_GROUP;
    fn validate_shape(n: usize, k: usize) -> Result<(), HfError> {
        Ok(validate_w3a16_shape(n, k)?)
    }
    fn qw_count(n: usize, k: usize) -> usize {
        Self::qweights_u32_count(n, k)
    }
    fn sc_count(n: usize, k: usize) -> usize {
        Self::scales_f16_count(n, k)
    }
    #[inline]
    fn quantize_group(
        grp: &[f32],
        qw_tile: &mut [u32],
        sc_tile: &mut [u16],
        kg: usize,
        lane: usize,
    ) {
        // Exact IEEE-754 f32 values of `np.linspace(0.65, 1.00, 15, dtype=np.float32)`.
        const MULT_GRID: [f32; 15] = [
            0.650, 0.675, 0.700, 0.725, 0.750, 0.775, 0.800, 0.825, 0.850, 0.875, 0.900, 0.925,
            0.950, 0.975, 1.000,
        ];
        let (max_pos, max_neg) = grp
            .iter()
            .fold((0.0f32, 0.0f32), |(p, n), &v| (p.max(v), n.max(-v)));
        let s0 = (max_pos / 3.0).max(max_neg / 4.0);
        let (mut best_err, mut best_scale_h) = (f32::INFINITY, 0u16);
        for &mult in &MULT_GRID {
            let cand_h = f32_to_f16_bits(s0 * mult);
            let cand_f32 = f16_bits_to_f32(cand_h);
            let inv_s = if cand_f32 > 0.0 { 1.0 / cand_f32 } else { 0.0 };
            let err: f32 = grp
                .iter()
                .map(|&v| {
                    let d = v - (v * inv_s).round_ties_even().clamp(-4.0, 3.0) * cand_f32;
                    d * d
                })
                .sum();
            if err < best_err {
                (best_err, best_scale_h) = (err, cand_h);
            }
        }
        let scale_f32 = f16_bits_to_f32(best_scale_h);
        let inv_scale = if scale_f32 > 0.0 {
            1.0 / scale_f32
        } else {
            0.0
        };
        sc_tile[kg * Self::TILE_N + lane] = best_scale_h;
        let u_vals = std::array::from_fn(|i| {
            let q = ((grp[i] * inv_scale).round_ties_even() as i32).clamp(Self::Q_MIN, Self::Q_MAX);
            (q + Self::ZERO_OFFSET) as u32
        });
        pack_w3_split_plane(&u_vals, qw_tile, kg, lane);
    }
}

fn alloc_and_fill_tiles<S: QuantSpec>(
    n: usize,
    k: usize,
    parallel: bool,
    fill_tile: impl Fn(usize, &mut [u32], &mut [u16]) + Sync,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    S::validate_shape(n, k)?;
    let num_kg = k / S::GROUP_SIZE;
    let (qw_per_tile, sc_per_tile) = (num_kg * S::QW_U32_PER_TILE_GROUP, num_kg * S::TILE_N);
    let (mut qweight, mut scales) = (vec![0u32; S::qw_count(n, k)], vec![0u16; S::sc_count(n, k)]);
    if parallel {
        qweight
            .par_chunks_mut(qw_per_tile)
            .zip(scales.par_chunks_mut(sc_per_tile))
            .enumerate()
            .for_each(|(nt, (qw, sc))| fill_tile(nt, qw, sc));
    } else {
        qweight
            .chunks_mut(qw_per_tile)
            .zip(scales.chunks_mut(sc_per_tile))
            .enumerate()
            .for_each(|(nt, (qw, sc))| fill_tile(nt, qw, sc));
    }
    Ok((qweight, scales))
}

fn pack_tiled<S: QuantSpec>(
    n: usize,
    k: usize,
    parallel: bool,
    fill_group: impl Fn(usize, usize, usize, &mut [f32]) + Sync,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    let num_kg = k / S::GROUP_SIZE;
    alloc_and_fill_tiles::<S>(n, k, parallel, |nt, qw_tile, sc_tile| {
        let mut grp = [0.0f32; 128];
        let buf = &mut grp[..S::GROUP_SIZE];
        for lane in 0..S::TILE_N {
            for kg in 0..num_kg {
                fill_group(nt, lane, kg, buf);
                S::quantize_group(buf, qw_tile, sc_tile, kg, lane);
            }
        }
    })
}

fn pack_tiled_f32<S: QuantSpec>(
    label: &str,
    src: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    S::validate_shape(n, k)?;
    check_len(label, n * k, src.len())?;
    pack_tiled::<S>(n, k, true, |nt, lane, kg, grp| {
        let base = (nt * S::TILE_N + lane) * k + kg * S::GROUP_SIZE;
        grp.copy_from_slice(&src[base..base + S::GROUP_SIZE]);
    })
}

fn pack_tiled_bf16<S: QuantSpec>(
    label: &str,
    src_bf16: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    S::validate_shape(n, k)?;
    check_len(label, n * k * 2, src_bf16.len())?;
    let pairs = src_bf16.as_chunks::<2>().0;
    pack_tiled::<S>(n, k, true, |nt, lane, kg, grp| {
        let base = (nt * S::TILE_N + lane) * k + kg * S::GROUP_SIZE;
        for (dst, &b) in grp.iter_mut().zip(&pairs[base..base + S::GROUP_SIZE]) {
            *dst = half::bf16::from_le_bytes(b).to_f32();
        }
    })
}

fn pack_mxfp8_w4(
    label: &str,
    w_u8: &[u8],
    s_u8: &[u8],
    n: usize,
    k: usize,
    parallel: bool,
    row_map: impl Fn(usize, usize) -> usize + Sync,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    let scale_k = k / 32;
    check_len(&format!("{label} weight"), n * k, w_u8.len())?;
    check_len(&format!("{label} scale"), n * scale_k, s_u8.len())?;
    let (fp8_lut, ue8_lut) = (fp8_e4m3fn_lut(), ue8m0_lut());
    pack_tiled::<W4A16G128Spec>(n, k, parallel, |nt, lane, kg, grp| {
        let row = row_map(nt, lane);
        let (w_row, s_row) = (
            &w_u8[row * k..(row + 1) * k],
            &s_u8[row * scale_k..(row + 1) * scale_k],
        );
        for sub_blk in 0..4 {
            let s_val = ue8_lut[usize::from(s_row[kg * 4 + sub_blk])];
            let w_base = kg * W4A16G128Spec::GROUP_SIZE + sub_blk * 32;
            for j in 0..32 {
                grp[sub_blk * 32 + j] = fp8_lut[usize::from(w_row[w_base + j])] * s_val;
            }
        }
    })
}

fn interleave_tiled_gate_up<S: QuantSpec>(
    label: &str,
    gate_qw: &[u32],
    gate_sc: &[u16],
    up_qw: &[u32],
    up_sc: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    S::validate_shape(inter, k)?;
    let (qw_len, sc_len) = (S::qw_count(inter, k), S::sc_count(inter, k));
    if gate_qw.len() != qw_len
        || up_qw.len() != qw_len
        || gate_sc.len() != sc_len
        || up_sc.len() != sc_len
    {
        return Err(HfError::InvalidShape(format!(
            "{label} shape mismatch for ({inter}, {k})"
        )));
    }
    let (num_nt, num_kg) = (inter / S::TILE_N, k / S::GROUP_SIZE);
    let (qw_tile, sc_tile) = (num_kg * S::QW_U32_PER_TILE_GROUP, num_kg * S::TILE_N);
    let (mut out_qw, mut out_sc) = (vec![0u32; 2 * qw_len], vec![0u16; 2 * sc_len]);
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

/// Exact 256-entry OCP FP8 E4M3FN -> FP32 lookup table (`S=1, E=4, M=3, bias=7`; NaN mapped to `0.0`).
#[must_use]
pub fn fp8_e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|bits| {
            let sign = if (bits & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
            let (exp, mant) = ((bits >> 3) & 0x0F, bits & 0x07);
            if exp == 0x0F && mant == 0x07 {
                0.0
            } else if exp == 0 {
                (sign * (mant as f64 / 8.0) * 2.0f64.powi(-6)) as f32
            } else {
                (sign * (1.0 + mant as f64 / 8.0) * 2.0f64.powi(exp as i32 - 7)) as f32
            }
        })
    })
}

/// Exact 256-entry OCP MX UE8M0 exponent-only scale LUT (`bits 0..=254 -> 2^(bits-127)`, `255 -> 0.0`).
#[must_use]
pub fn ue8m0_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|bits| {
            if bits == 255 {
                0.0
            } else {
                2.0f64.powi(bits as i32 - 127) as f32
            }
        })
    })
}

/// Decodes raw little-endian BF16 bytes into an `f32` vector (parallelized for large tensors).
pub fn bf16_bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>, HfError> {
    if !raw.len().is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "BF16 byte length {} must be even",
            raw.len()
        )));
    }
    let pairs = raw.as_chunks::<2>().0;
    Ok(if pairs.len() >= 16_384 {
        pairs
            .par_iter()
            .map(|&b| half::bf16::from_le_bytes(b).to_f32())
            .collect()
    } else {
        pairs
            .iter()
            .map(|&b| half::bf16::from_le_bytes(b).to_f32())
            .collect()
    })
}

/// Converts raw little-endian BF16 bytes directly into packed IEEE-754 FP16 little-endian bytes.
pub fn bf16_bytes_to_f16_bytes(raw: &[u8]) -> Result<Vec<u8>, HfError> {
    if !raw.len().is_multiple_of(2) {
        return Err(HfError::InvalidShape(format!(
            "BF16 byte length {} must be even",
            raw.len()
        )));
    }
    let mut out = vec![0u8; raw.len()];
    let convert = |(dst, src): (&mut [u8], &[u8])| {
        for (&b, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<2>().0.iter_mut())
        {
            *d = f32_to_f16_bits(half::bf16::from_le_bytes(b).to_f32()).to_le_bytes();
        }
    };
    const CHUNK_BYTES: usize = 65_536;
    if raw.len() >= CHUNK_BYTES {
        out.par_chunks_mut(CHUNK_BYTES)
            .zip(raw.par_chunks(CHUNK_BYTES))
            .for_each(convert);
    } else {
        convert((&mut out, raw));
    }
    Ok(out)
}

pub(crate) fn dequant_fp8_block_generic(
    w_u8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    (br, bc): (usize, usize),
) -> Result<Vec<f32>, HfError> {
    let (sb_r, sb_c) = (rows.div_ceil(br), cols.div_ceil(bc));
    if w_u8.len() != rows * cols || scales.len() != sb_r * sb_c {
        return Err(HfError::InvalidShape(format!(
            "FP8 block shape mismatch: w=({rows},{cols}) scales={} block=({br},{bc})",
            scales.len()
        )));
    }
    let lut = fp8_e4m3fn_lut();
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let srow = &scales[(r / br) * sb_c..(r / br + 1) * sb_c];
        let src = &w_u8[r * cols..(r + 1) * cols];
        for (c, d) in dst.iter_mut().enumerate() {
            *d = lut[usize::from(src[c])] * srow[c / bc];
        }
    });
    Ok(out)
}

/// Dequantizes block-wise `[128, 128]` FP8 E4M3FN weights `[rows, cols]` using `scale_inv [rows/128, cols/128]`.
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
    dequant_fp8_block_generic(w_f8_u8, scale_inv_f32, rows, cols, (128, 128))
}

/// Dequantizes NVFP4 (`packed_u8` E2M1 nibbles × `block_scales_fp8_u8` block-16 scales × `global_scale`).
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
    let (packed_k, scale_k) = (k / 2, k / 16);
    check_len("NVFP4 packed", outer * packed_k, packed_u8.len())?;
    check_len("NVFP4 scale", outer * scale_k, block_scales_fp8_u8.len())?;
    let fp8_lut = fp8_e4m3fn_lut();
    let mut out = vec![0.0f32; outer * k];
    out.par_chunks_mut(k).enumerate().for_each(|(row, dst)| {
        let p_row = &packed_u8[row * packed_k..(row + 1) * packed_k];
        let s_row = &block_scales_fp8_u8[row * scale_k..(row + 1) * scale_k];
        for (blk, &s_bits) in s_row.iter().enumerate() {
            let scale = fp8_lut[usize::from(s_bits)] * global_scale;
            for j in 0..8 {
                let byte = p_row[blk * 8 + j];
                dst[blk * 16 + 2 * j] = NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * scale;
                dst[blk * 16 + 2 * j + 1] = NVFP4_E2M1_LUT[usize::from((byte >> 4) & 0x0F)] * scale;
            }
        }
    });
    Ok(out)
}

/// Dequantizes MXFP8 (`FP8_E4M3FN` weights × `UE8M0` block-32 scales) into FP32.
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
    check_len("MXFP8 weight", outer * k, weights_fp8_u8.len())?;
    check_len("MXFP8 scale", outer * scale_k, scales_ue8m0_u8.len())?;
    let (fp8_lut, ue8_lut) = (fp8_e4m3fn_lut(), ue8m0_lut());
    let mut out = vec![0.0f32; outer * k];
    out.par_chunks_mut(k).enumerate().for_each(|(row, dst)| {
        let w_row = &weights_fp8_u8[row * k..(row + 1) * k];
        let s_row = &scales_ue8m0_u8[row * scale_k..(row + 1) * scale_k];
        for (blk, &s_bits) in s_row.iter().enumerate() {
            let (scale, base) = (ue8_lut[usize::from(s_bits)], blk * 32);
            for j in 0..32 {
                dst[base + j] = fp8_lut[usize::from(w_row[base + j])] * scale;
            }
        }
    });
    Ok(out)
}

/// Quantizes and packs row-major FP32 `[n, k]` into tiled `W4A16_G128` `(qweight, scales)`.
pub fn quantize_pack_w4a16_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    pack_tiled_f32::<W4A16G128Spec>("W4A16_G128 src", src_row_major, n, k)
}

/// Quantizes and packs row-major raw BF16 LE bytes `[n, k]` directly into tiled `W4A16_G128`.
pub fn quantize_pack_w4a16_g128_bf16(
    src_bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    pack_tiled_bf16::<W4A16G128Spec>("W4A16_G128 BF16 byte", src_bf16_bytes, n, k)
}

/// Quantizes row-major MXFP8 (`F8_E4M3` weights + `UE8M0` block-32 scales) `[n, k]` into `W4A16_G128`.
pub fn quantize_pack_w4a16_g128_mxfp8(
    weights_fp8_u8: &[u8],
    scales_ue8m0_u8: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    pack_mxfp8_w4(
        "MXFP8->W4A16",
        weights_fp8_u8,
        scales_ue8m0_u8,
        n,
        k,
        true,
        |nt, lane| nt * W4A16G128Spec::TILE_N + lane,
    )
}

/// Converts one Inkling-2-Mini MXFP8 `w13` expert `[2 * inter, k]` (even=gate, odd=up) into
/// `TILE_N = 16` gate/up-interleaved `W4A16_G128` `(qweight, scales)`.
pub fn quantize_pack_w4a16_g128_mxfp8_w13(
    w13_fp8_u8: &[u8],
    s13_ue8m0_u8: &[u8],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(inter, k)?;
    pack_mxfp8_w4(
        "MXFP8 w13->W4A16",
        w13_fp8_u8,
        s13_ue8m0_u8,
        2 * inter,
        k,
        false,
        |nt, lane| 2 * ((nt / 2) * W4A16G128Spec::TILE_N + lane) + (nt & 1),
    )
}

/// Unpacks tiled `W4A16_G128` `(qweight, scales)` back to row-major FP32 `[n, k]`.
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

/// Quantizes and packs row-major FP32 `[n, k]` into canonical `W3A16_G64` (2+1 split-plane, 15-pt MSE).
pub fn quantize_pack_w3a16_g64_mse15(
    w_nk: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    pack_tiled_f32::<W3A16G64Spec>("W3A16_G64 src", w_nk, n, k)
}

/// Unpacks canonical `W3A16_G64` `(qw, scales)` back to row-major FP32 `[n, k]`.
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

/// Quantizes and packs row-major FP32 `[n, k]` into tiled `Q8_0` group-128 `(qweight, scales)`.
pub fn quantize_pack_q8_g128(
    src_row_major: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    pack_tiled_f32::<Q8G128Spec>("Q8_0 src", src_row_major, n, k)
}

/// Quantizes and packs row-major raw BF16 LE bytes `[n, k]` directly into tiled `Q8_0` group-128.
pub fn quantize_pack_q8_g128_bf16(
    src_bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    pack_tiled_bf16::<Q8G128Spec>("Q8_0 BF16 byte", src_bf16_bytes, n, k)
}

/// Unpacks tiled `Q8_0` group-128 `(qweight, scales)` back to row-major FP32 `[n, k]`.
pub fn unpack_q8_g128(
    qweight: &[u32],
    scales: &[u16],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, HfError> {
    validate_w4a16_shape(n, k)?;
    check_len(
        "Q8_0 qweight",
        Q8G128Spec::qweight_u32_count(n, k),
        qweight.len(),
    )?;
    check_len(
        "Q8_0 scales",
        Q8G128Spec::scale_f16_count(n, k),
        scales.len(),
    )?;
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
                    for j in 0..Q8G128Spec::PACK_PER_U32 {
                        grp[sub * Q8G128Spec::PACK_PER_U32 + j] =
                            f32::from(((packed >> (8 * j)) & 0xFF) as u8 as i8) * s;
                    }
                }
            }
        });
    Ok(dst)
}

/// Losslessly bit-repacks AutoRound (`auto_gptq`, 4-bit, `group_size=128`, `sym=True`)
/// into tiled `W4A16_G128` `(qweight, scales)` with zero dequant/requant loss.
pub fn repack_autoround_w4a16_g128(
    qweight: &[u32],
    scales: &[u16],
    qzeros: Option<&[u32]>,
    k: usize,
    n: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    let num_kg = k / W4A16G128Spec::GROUP_SIZE;
    check_len(
        "AutoRound qweight",
        (k / W4A16G128Spec::PACK_PER_U32) * n,
        qweight.len(),
    )?;
    check_len("AutoRound scales", num_kg * n, scales.len())?;
    if let Some(qz) = qzeros {
        check_len("AutoRound qzeros", num_kg * (n / 8), qz.len())?;
        if let Some(&bad) = qz.iter().find(|&&v| v != AUTOGPTQ_SYM_QZEROS_WORD) {
            return Err(HfError::InvalidInput(format!(
                "AutoRound symmetric repack requires all qzeros == 0x{AUTOGPTQ_SYM_QZEROS_WORD:08x} (zp=8), got 0x{bad:08x}"
            )));
        }
    }
    alloc_and_fill_tiles::<W4A16G128Spec>(
        n,
        k,
        n / W4A16G128Spec::TILE_N >= 8,
        |nt, qw_tile, sc_tile| {
            let n0 = nt * W4A16G128Spec::TILE_N;
            for kg in 0..num_kg {
                sc_tile[kg * W4A16G128Spec::TILE_N..(kg + 1) * W4A16G128Spec::TILE_N]
                    .copy_from_slice(&scales[kg * n + n0..kg * n + n0 + W4A16G128Spec::TILE_N]);
                for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                    let row = kg * W4A16G128Spec::SUBS_PER_GROUP + sub;
                    qw_tile[row * W4A16G128Spec::TILE_N..(row + 1) * W4A16G128Spec::TILE_N]
                        .copy_from_slice(
                            &qweight[row * n + n0..row * n + n0 + W4A16G128Spec::TILE_N],
                        );
                }
            }
        },
    )
}

/// Losslessly bit-repacks AutoRound / AutoGPTQ 3-bit (`bits = 3`, `group_size = 64`, `sym = true`)
/// into canonical XeDeek 2+1 split-plane `W3A16_G64` `(qweight, scales)`.
pub fn repack_autoround_w3a16_g64(
    qweight: &[u32],
    scales: &[u16],
    qzeros: Option<&[u32]>,
    k: usize,
    n: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w3a16_shape(n, k)?;
    let num_kg = k / W3A16G64Spec::GROUP_SIZE;
    check_len("AutoRound 3-bit qweight", (k / 32) * 3 * n, qweight.len())?;
    check_len("AutoRound 3-bit scales", num_kg * n, scales.len())?;
    if let Some(qz) = qzeros {
        if !n.is_multiple_of(32) {
            return Err(HfError::InvalidShape(format!(
                "AutoRound 3-bit qzeros requires n ({n}) divisible by 32"
            )));
        }
        check_len("AutoRound 3-bit qzeros", num_kg * (n / 32) * 3, qz.len())?;
        if let Some((idx, chunk)) = qz
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .find(|(_, c)| **c != AUTOGPTQ_SYM_QZEROS_3BIT_WORDS)
        {
            return Err(HfError::InvalidInput(format!(
                "AutoRound 3-bit symmetric repack requires all qzeros triples == {AUTOGPTQ_SYM_QZEROS_3BIT_WORDS:#010x?} (zp=4), got {chunk:#010x?} at triple {idx}"
            )));
        }
    }
    alloc_and_fill_tiles::<W3A16G64Spec>(n, k, true, |nt, qw_tile, sc_tile| {
        for lane in 0..W3A16G64Spec::TILE_N {
            let row = nt * W3A16G64Spec::TILE_N + lane;
            for kg in 0..num_kg {
                sc_tile[kg * W3A16G64Spec::TILE_N + lane] = scales[kg * n + row];
                let mut u_vals = [0u32; W3A16G64Spec::GROUP_SIZE];
                for half in 0..2 {
                    let br = kg * 6 + half * 3;
                    let bits96 = u128::from(qweight[br * n + row])
                        | (u128::from(qweight[(br + 1) * n + row]) << 32)
                        | (u128::from(qweight[(br + 2) * n + row]) << 64);
                    for m in 0..32 {
                        u_vals[half * 32 + m] = ((bits96 >> (3 * m)) & 0x7) as u32;
                    }
                }
                pack_w3_split_plane(&u_vals, qw_tile, kg, lane);
            }
        }
    })
}

/// Losslessly bit-repacks Neural Magic / vLLM `compressed-tensors` (`pack-quantized`,
/// `num_bits = 4`, `group_size = 128`, `symmetric = true`) into tiled `W4A16_G128`.
pub fn repack_compressed_tensors_w4a16_g128(
    weight_packed: &[u32],
    weight_scale: &[u16],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    validate_w4a16_shape(n, k)?;
    let (k_div_8, num_kg) = (
        k / W4A16G128Spec::PACK_PER_U32,
        k / W4A16G128Spec::GROUP_SIZE,
    );
    check_len(
        "compressed-tensors weight_packed",
        n * k_div_8,
        weight_packed.len(),
    )?;
    check_len(
        "compressed-tensors weight_scale",
        n * num_kg,
        weight_scale.len(),
    )?;
    alloc_and_fill_tiles::<W4A16G128Spec>(n, k, true, |nt, qw_tile, sc_tile| {
        for lane in 0..W4A16G128Spec::TILE_N {
            let row = nt * W4A16G128Spec::TILE_N + lane;
            let wp_row = &weight_packed[row * k_div_8..(row + 1) * k_div_8];
            let ws_row = &weight_scale[row * num_kg..(row + 1) * num_kg];
            for kg in 0..num_kg {
                sc_tile[kg * W4A16G128Spec::TILE_N + lane] = ws_row[kg];
                for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                    let s = kg * W4A16G128Spec::SUBS_PER_GROUP + sub;
                    qw_tile[s * W4A16G128Spec::TILE_N + lane] = wp_row[s];
                }
            }
        }
    })
}

/// Interleaves row-major FP32 gate and up matrices `[inter, hidden]` into
/// `[2 * inter, hidden]` ordered as `[gate_t0, up_t0, gate_t1, up_t1, ...]` (`TILE_N = 16`).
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
    check_len("gate_up gate", inter * hidden, w_gate.len())?;
    check_len("gate_up up", inter * hidden, w_up.len())?;
    let tile_elems = W4A16G128Spec::TILE_N * hidden;
    let mut out = vec![0.0f32; 2 * inter * hidden];
    for t in 0..(inter / W4A16G128Spec::TILE_N) {
        out[(2 * t) * tile_elems..(2 * t + 1) * tile_elems]
            .copy_from_slice(&w_gate[t * tile_elems..(t + 1) * tile_elems]);
        out[(2 * t + 1) * tile_elems..(2 * t + 2) * tile_elems]
            .copy_from_slice(&w_up[t * tile_elems..(t + 1) * tile_elems]);
    }
    Ok(out)
}

/// De-interleaves Inkling-2-Mini fused `w13` rows `[outer, 2 * inter, hidden]` into
/// `(gate = even rows, up = odd rows)`, each `[outer, inter, hidden]`.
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
    check_len("w13", outer * two_inter * hidden, w13.len())?;
    let inter = two_inter / 2;
    let (mut gate, mut up) = (
        vec![0.0f32; outer * inter * hidden],
        vec![0.0f32; outer * inter * hidden],
    );
    for o in 0..outer {
        for r in 0..inter {
            let (src_g, dst) = ((o * two_inter + 2 * r) * hidden, (o * inter + r) * hidden);
            gate[dst..dst + hidden].copy_from_slice(&w13[src_g..src_g + hidden]);
            up[dst..dst + hidden].copy_from_slice(&w13[src_g + hidden..src_g + 2 * hidden]);
        }
    }
    Ok((gate, up))
}

/// Interleaves pre-packed `W4A16_G128` gate and up buffers tile-by-tile (`TILE_N = 16`).
pub fn interleave_w4a16_gate_up(
    gate_qw: &[u32],
    gate_sc: &[u16],
    up_qw: &[u32],
    up_sc: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    interleave_tiled_gate_up::<W4A16G128Spec>(
        "interleave_w4a16_gate_up",
        gate_qw,
        gate_sc,
        up_qw,
        up_sc,
        inter,
        k,
    )
}

/// Interleaves pre-packed `W3A16_G64` gate and up buffers tile-by-tile (`TILE_N = 16`).
pub fn interleave_w3a16_gate_up(
    gate_qw: &[u32],
    gate_sc: &[u16],
    up_qw: &[u32],
    up_sc: &[u16],
    inter: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    interleave_tiled_gate_up::<W3A16G64Spec>(
        "interleave_w3a16_gate_up",
        gate_qw,
        gate_sc,
        up_qw,
        up_sc,
        inter,
        k,
    )
}

/// Gathers `row_ids` from a pre-packed `W4A16_G128` matrix `[total_rows, cols]` without dequantizing.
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
    check_len(
        "gather_w4a16_rows qw",
        W4A16G128Spec::qweight_u32_count(total_rows, cols),
        qw.len(),
    )?;
    check_len(
        "gather_w4a16_rows sc",
        W4A16G128Spec::scale_f16_count(total_rows, cols),
        sc.len(),
    )?;
    if let Some(&rid) = row_ids.iter().find(|&&rid| (rid as usize) >= total_rows) {
        return Err(HfError::InvalidInput(format!(
            "row_id {rid} out of bounds for total_rows={total_rows}"
        )));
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

type PackedBytePair = (TensorDType, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

fn quantize_pair_w4_or_q8(
    a: &[f32],
    a_dims: (usize, usize),
    b: &[f32],
    b_dims: (usize, usize),
    use_q8: bool,
) -> Result<PackedBytePair, HfError> {
    let (dt, (aq, asc), (bq, bsc)) = if use_q8 {
        (
            TensorDType::Q8_0,
            quantize_pack_q8_g128(a, a_dims.0, a_dims.1)?,
            quantize_pack_q8_g128(b, b_dims.0, b_dims.1)?,
        )
    } else {
        (
            TensorDType::W4A16G128,
            quantize_pack_w4a16_g128(a, a_dims.0, a_dims.1)?,
            quantize_pack_w4a16_g128(b, b_dims.0, b_dims.1)?,
        )
    };
    Ok((
        dt,
        cast_slice::<u32, u8>(&aq).to_vec(),
        cast_slice::<u16, u8>(&asc).to_vec(),
        cast_slice::<u32, u8>(&bq).to_vec(),
        cast_slice::<u16, u8>(&bsc).to_vec(),
    ))
}

/// Packs dynamic Hyper-Connections (`hc = 4`, `W4A16_G128` or `Q8_0`) into a typed [`DynamicHcPacked`].
pub fn pack_dynamic_hc(
    down_f32: &[f32],
    up_f32: &[f32],
    inject_f32: Option<&[f32]>,
    hc_lowrank: usize,
    hc_hidden: usize,
    use_q8: bool,
) -> Result<DynamicHcPacked, HfError> {
    check_len("DHC down", hc_lowrank * hc_hidden, down_f32.len())?;
    check_len("DHC up", hc_hidden * hc_lowrank, up_f32.len())?;
    let up_k_pad = align_up_u64(hc_lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
    let mut up_padded = vec![0.0f32; hc_hidden * up_k_pad];
    for r in 0..hc_hidden {
        up_padded[r * up_k_pad..r * up_k_pad + hc_lowrank]
            .copy_from_slice(&up_f32[r * hc_lowrank..(r + 1) * hc_lowrank]);
    }
    let (dtype, down_qw, down_sc, up_qw, up_sc) = quantize_pair_w4_or_q8(
        down_f32,
        (hc_lowrank, hc_hidden),
        &up_padded,
        (hc_hidden, up_k_pad),
        use_q8,
    )?;
    let inject_f16 = inject_f32.map(|inj| {
        inj.iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect()
    });
    Ok(DynamicHcPacked {
        dtype,
        lowrank: hc_lowrank,
        up_k_pad,
        down_qw,
        down_sc,
        up_qw,
        up_sc,
        inject_f16,
    })
}

/// Packs Layer-1 PLE key/value projections as a typed [`PleProjPacked`] (`W4A16_G128` or `Q8_0`).
pub fn pack_real_ple_proj(
    key_proj_f32: &[f32],
    val_proj_f32: &[f32],
    key_rows: usize,
    val_rows: usize,
    cols: usize,
    use_q8: bool,
) -> Result<PleProjPacked, HfError> {
    check_len("PLE key_proj", key_rows * cols, key_proj_f32.len())?;
    check_len("PLE val_proj", val_rows * cols, val_proj_f32.len())?;
    let (dtype, key_qw, key_sc, val_qw, val_sc) = quantize_pair_w4_or_q8(
        key_proj_f32,
        (key_rows, cols),
        val_proj_f32,
        (val_rows, cols),
        use_q8,
    )?;
    Ok(PleProjPacked {
        dtype,
        key_rows,
        val_rows,
        in_cols: cols,
        key_qw,
        key_sc,
        val_qw,
        val_sc,
    })
}

/// Packs Layer-1 PLE hash metadata + 3 `RMSNorm(1+w)` vectors + dilated conv1d weights into [`PleMetaPacked`].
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
    let (hc_hidden, ngram_size, n_heads) = (
        norm_key_p1.len(),
        layer_multipliers.len(),
        vocab_sizes.len(),
    );
    if norm_query_p1.len() != hc_hidden || norm_conv_p1.len() != hc_hidden {
        return Err(HfError::InvalidShape(
            "PLE norm vectors must share identical hc_hidden length".into(),
        ));
    }
    check_len(
        "PLE conv1d_tap_major",
        conv_k * hc_hidden,
        conv1d_tap_major.len(),
    )?;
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

fn pack_ple_rows(
    label: &str,
    rows_f32: &[f32],
    total_rows: usize,
    row_dim: usize,
    payload_bytes: usize,
    qmax: f32,
    pack_row: impl Fn(&[f32], f32, &mut [u8]) + Sync,
) -> Result<Vec<u8>, HfError> {
    check_len(label, total_rows * row_dim, rows_f32.len())?;
    let row_bytes = payload_bytes + 2;
    let mut out = vec![0u8; total_rows * row_bytes];
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &rows_f32[r * row_dim..(r + 1) * row_dim];
            let (scale_h, inv_scale) = sym_f16_scale(row, qmax);
            pack_row(row, inv_scale, &mut dst[..payload_bytes]);
            dst[payload_bytes..row_bytes].copy_from_slice(&scale_h.to_le_bytes());
        });
    Ok(out)
}

/// Packs `[total_rows, row_dim]` FP32 into symmetric per-row `W4A16` payload rows.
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
    pack_ple_rows(
        "PLE W4A16 table",
        rows_f32,
        total_rows,
        row_dim,
        row_dim / 2,
        7.0,
        |row, inv, dst| {
            for (j, slot) in dst.iter_mut().enumerate() {
                let u0 = (((row[2 * j] * inv).round_ties_even() as i32).clamp(-8, 7) + 8) as u8;
                let u1 = (((row[2 * j + 1] * inv).round_ties_even() as i32).clamp(-8, 7) + 8) as u8;
                *slot = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
        },
    )
}

/// Packs `[total_rows, row_dim]` FP32 into symmetric per-row `Q8_0` payload rows.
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
    pack_ple_rows(
        "PLE Q8_0 table",
        rows_f32,
        total_rows,
        row_dim,
        row_dim,
        127.0,
        |row, inv, dst| {
            for (slot, &v) in dst.iter_mut().zip(row) {
                *slot = (((v * inv).round_ties_even() as i32).clamp(-127, 127) as i8) as u8;
            }
        },
    )
}

/// Dequantizes a single symmetric per-row `Q8_0` PLE row (`row_dim` `i8` bytes + 2-byte LE FP16 scale).
pub fn dequantize_ple_q8_row(src: &[u8], out: &mut [f32], row_dim: usize) -> Result<(), HfError> {
    if row_dim == 0 || src.len() < row_dim + 2 || out.len() < row_dim {
        return Err(HfError::InvalidShape(format!(
            "PLE Q8_0 row length mismatch for row_dim={row_dim} (src={}, out={})",
            src.len(),
            out.len()
        )));
    }
    let scale = f16_bits_to_f32(u16::from_le_bytes([src[row_dim], src[row_dim + 1]]));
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
        let (num_kg, num_nt) = (k / W4A16G128Spec::GROUP_SIZE, n / W4A16G128Spec::TILE_N);
        let mut out_qw = vec![0u32; W4A16G128Spec::qweight_u32_count(n, k)];
        let mut out_sc = vec![0u16; W4A16G128Spec::scale_f16_count(n, k)];
        for nt in 0..num_nt {
            let n0 = nt * W4A16G128Spec::TILE_N;
            for kg in 0..num_kg {
                let sc_dst = (nt * num_kg + kg) * W4A16G128Spec::TILE_N;
                out_sc[sc_dst..sc_dst + W4A16G128Spec::TILE_N]
                    .copy_from_slice(&scales[kg * n + n0..kg * n + n0 + W4A16G128Spec::TILE_N]);
                for sub in 0..W4A16G128Spec::SUBS_PER_GROUP {
                    let qw_dst = ((nt * num_kg + kg) * W4A16G128Spec::SUBS_PER_GROUP + sub)
                        * W4A16G128Spec::TILE_N;
                    let qw_src = (kg * W4A16G128Spec::SUBS_PER_GROUP + sub) * n + n0;
                    out_qw[qw_dst..qw_dst + W4A16G128Spec::TILE_N]
                        .copy_from_slice(&qweight[qw_src..qw_src + W4A16G128Spec::TILE_N]);
                }
            }
        }
        (out_qw, out_sc)
    }

    #[test]
    fn bf16_bytes_to_f16_bytes_matches_scalar_reference_all_65536_patterns() {
        let raw_bf16: Vec<u8> = (0u16..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let expected_f16: Vec<u8> = bf16_bytes_to_f32(&raw_bf16)
            .expect("bf16->f32")
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        assert_eq!(
            bf16_bytes_to_f16_bytes(&raw_bf16).expect("bf16->f16"),
            expected_f16
        );
    }

    #[test]
    fn parallel_repack_autoround_w4a16_g128_matches_scalar_reference() {
        let (k, n) = (512usize, 256usize);
        let qweight: Vec<u32> = (0..(k / 8) * n)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
            .collect();
        let scales: Vec<u16> = (0..(k / 128) * n)
            .map(|i| f32_to_f16_bits(((i % 97) as f32 + 1.0) * 0.01))
            .collect();
        let qzeros = vec![AUTOGPTQ_SYM_QZEROS_WORD; (k / 128) * (n / 8)];
        assert_eq!(
            repack_autoround_w4a16_g128(&qweight, &scales, Some(&qzeros), k, n).expect("repack"),
            scalar_repack_autoround_w4a16_g128_ref(&qweight, &scales, k, n)
        );
    }

    #[test]
    fn direct_bf16_w4_and_q8_quantizers_match_f32_reference_bit_for_bit() {
        let (n, k) = (48usize, 256usize);
        let raw_bf16: Vec<u8> = (0..n * k)
            .flat_map(|i| {
                half::bf16::from_f32(((i as i32 % 401) - 200) as f32 * 0.013_75).to_le_bytes()
            })
            .collect();
        let f32_ref = bf16_bytes_to_f32(&raw_bf16).expect("bf16->f32");
        assert_eq!(
            quantize_pack_w4a16_g128_bf16(&raw_bf16, n, k).expect("bf16 w4"),
            quantize_pack_w4a16_g128(&f32_ref, n, k).expect("f32 w4")
        );
        assert_eq!(
            quantize_pack_q8_g128_bf16(&raw_bf16, n, k).expect("bf16 q8"),
            quantize_pack_q8_g128(&f32_ref, n, k).expect("f32 q8")
        );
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
        assert_eq!(
            quantize_pack_w4a16_g128_mxfp8(&w_fp8, &s_ue8, two_inter, k).expect("mxfp8 w4"),
            quantize_pack_w4a16_g128(&f32_all, two_inter, k).expect("f32 w4")
        );
        let (g_ref, u_ref) = deinterleave_w13_gate_up(&f32_all, 1, two_inter, k).expect("deint");
        let gu_ref = interleave_gate_up(&g_ref, &u_ref, inter, k).expect("interleave");
        assert_eq!(
            quantize_pack_w4a16_g128_mxfp8_w13(&w_fp8, &s_ue8, inter, k).expect("mxfp8 w13"),
            quantize_pack_w4a16_g128(&gu_ref, two_inter, k).expect("f32 w13")
        );
    }
}
