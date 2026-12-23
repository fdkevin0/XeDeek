//! Tile-streaming (`TILE_N = 16`, `< 4 MiB` scratch) GGML block dequantizers, lossless
//! `Q4_K`/`Q4_0`/`Q4_1` and `MXFP4` direct bit-repackers, and pre-pack RoPE row un-permutation.

use bytemuck::cast_slice;
use half::{bf16, f16};
use rayon::prelude::*;
use xedeek_core::quant::mxfp4::{decode_ue8m0_to_f32, validate_mxfp4_shape, Mxfp4G32Spec};
use xedeek_core::quant::q8::{quantize_q8_group_into_tile, Q8G128Spec};
use xedeek_core::quant::w4a16_g32_asym::{
    interleave_w4a16_g32_asym_gate_up, pack_w4a16_g32_asym_words_into_tile,
    quantize_w4a16_g32_asym_group_into_tile, validate_w4a16_g32_asym_shape, W4A16G32AsymSpec,
};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::TensorDType;

use super::{GgmlType, GgufLoader};
use crate::load::{concat_u32_and, par_collect_experts, PackedExpertBank, PackedLinear};
use crate::mxfp4::PackedMxfp4Experts;
use crate::HfError;

/// Exact 16-entry non-linear normal-quantile lookup table (`kvalues_iq4nl` in `ggml-common.h`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Standard OCP MX E2M1 16-entry lookup table (`0..=15`).
const OCP_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Unpacks 6-bit `(scale, min)` for sub-block `j in 0..8` from `block_q4_K` / `block_q5_K` `scales[12]`.
#[must_use]
#[inline]
pub const fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Optional RoPE interleaved -> NeoX half-split row un-permutation applied before nibble packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeRowUnpermute {
    /// Full per-head channel width (`head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Rotary prefix width per head (`rot_dim <= head_dim`, even; usually `head_dim`).
    pub rot_dim: usize,
}

impl RopeRowUnpermute {
    /// Maps a destination NeoX/HF output row index `dst_row` back to its GGUF interleaved source row.
    #[must_use]
    #[inline]
    pub const fn src_row_for_dst(self, dst_row: usize) -> usize {
        let h = dst_row / self.head_dim;
        let d = dst_row % self.head_dim;
        let half = self.rot_dim / 2;
        let src_d = if d < half {
            2 * d
        } else if d < self.rot_dim {
            2 * (d - half) + 1
        } else {
            d
        };
        h * self.head_dim + src_d
    }
}

/// Permutes a 1D per-row vector (e.g. `attn_q.bias` or `attn_k.bias`) from GGUF interleaved RoPE
/// channel order into NeoX half-split channel order.
pub(crate) fn unpermute_rope_1d<T: Copy>(
    src: &[T],
    unperm: RopeRowUnpermute,
) -> Result<Vec<T>, HfError> {
    if unperm.head_dim == 0
        || unperm.rot_dim == 0
        || unperm.rot_dim > unperm.head_dim
        || !unperm.rot_dim.is_multiple_of(2)
        || !src.len().is_multiple_of(unperm.head_dim)
    {
        return Err(HfError::InvalidShape(format!(
            "invalid RopeRowUnpermute (head_dim={}, rot_dim={}) for 1D slice len={}",
            unperm.head_dim,
            unperm.rot_dim,
            src.len()
        )));
    }
    Ok((0..src.len())
        .map(|dst_idx| src[unperm.src_row_for_dst(dst_idx)])
        .collect())
}

#[inline]
fn read_f16_f32(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

/// Dequantizes a single raw GGML row (`cols` elements) into `dst` (`len == cols`).
///
/// Supports the 12 Milestone-1 core GGML types (`F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K,
/// Q6_K, IQ4_NL, IQ4_XS, MXFP4`) plus `Q5_0` and `Q5_1`, returning
/// [`HfError::UnsupportedGgmlType`] on 1–3 bit and exotic formats.
pub fn dequantize_ggml_row_to_f32(
    ggml_type: GgmlType,
    raw_row: &[u8],
    cols: usize,
    dst: &mut [f32],
    tensor_name: &str,
) -> Result<(), HfError> {
    let expected_bytes = usize::try_from(ggml_type.row_bytes(cols as u64, tensor_name)?)
        .map_err(|_| HfError::InvalidShape(format!("row_bytes > usize for `{tensor_name}`")))?;
    if raw_row.len() != expected_bytes || dst.len() != cols {
        return Err(HfError::InvalidShape(format!(
            "dequantize_ggml_row_to_f32 mismatch for `{tensor_name}` ({}): raw={} (exp {expected_bytes}), dst={} (exp {cols})",
            ggml_type.name(),
            raw_row.len(),
            dst.len()
        )));
    }

    match ggml_type {
        GgmlType::F32 => {
            for (d, &chunk) in dst.iter_mut().zip(raw_row.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            for (d, &chunk) in dst.iter_mut().zip(raw_row.as_chunks::<2>().0) {
                *d = f16::from_le_bytes(chunk).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (d, &chunk) in dst.iter_mut().zip(raw_row.as_chunks::<2>().0) {
                *d = bf16::from_le_bytes(chunk).to_f32();
            }
        }
        GgmlType::Q8_0 => {
            for (blk, out) in raw_row
                .as_chunks::<34>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                for (j, &q) in blk[2..34].iter().enumerate() {
                    out[j] = f32::from(q as i8) * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            for (blk, out) in raw_row
                .as_chunks::<18>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                for (j, &byte) in blk[2..18].iter().enumerate() {
                    out[j] = (i32::from(byte & 0x0F) - 8) as f32 * d;
                    out[j + 16] = (i32::from(byte >> 4) - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk, out) in raw_row
                .as_chunks::<20>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let m = read_f16_f32(&blk[2..4]);
                for (j, &byte) in blk[4..20].iter().enumerate() {
                    out[j] = f32::from(byte & 0x0F) * d + m;
                    out[j + 16] = f32::from(byte >> 4) * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, out) in raw_row
                .as_chunks::<22>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for (j, &byte) in blk[6..22].iter().enumerate() {
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    out[j] = ((i32::from(byte & 0x0F) | xh0) - 16) as f32 * d;
                    out[j + 16] = ((i32::from(byte >> 4) | xh1) - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (blk, out) in raw_row
                .as_chunks::<24>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let m = read_f16_f32(&blk[2..4]);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                for (j, &byte) in blk[8..24].iter().enumerate() {
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    out[j] = f32::from((byte & 0x0F) | xh0) * d + m;
                    out[j + 16] = f32::from((byte >> 4) | xh1) * d + m;
                }
            }
        }
        GgmlType::Q4_K => {
            for (blk, out) in raw_row
                .as_chunks::<144>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let dmin = read_f16_f32(&blk[2..4]);
                let scales: &[u8; 12] = blk[4..16].try_into().expect("12-byte Q4_K scales");
                let qs = &blk[16..144];
                for chunk64 in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * chunk64, scales);
                    let (sc1, m1) = get_scale_min_k4(2 * chunk64 + 1, scales);
                    let (d1, min1) = (d * f32::from(sc0), dmin * f32::from(m0));
                    let (d2, min2) = (d * f32::from(sc1), dmin * f32::from(m1));
                    let q = &qs[chunk64 * 32..(chunk64 + 1) * 32];
                    let y = &mut out[chunk64 * 64..(chunk64 + 1) * 64];
                    for l in 0..32 {
                        y[l] = d1 * f32::from(q[l] & 0x0F) - min1;
                        y[l + 32] = d2 * f32::from(q[l] >> 4) - min2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            for (blk, out) in raw_row
                .as_chunks::<176>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let dmin = read_f16_f32(&blk[2..4]);
                let scales: &[u8; 12] = blk[4..16].try_into().expect("12-byte Q5_K scales");
                let qh = &blk[16..48];
                let ql = &blk[48..176];
                for chunk64 in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * chunk64, scales);
                    let (sc1, m1) = get_scale_min_k4(2 * chunk64 + 1, scales);
                    let (d1, min1) = (d * f32::from(sc0), dmin * f32::from(m0));
                    let (d2, min2) = (d * f32::from(sc1), dmin * f32::from(m1));
                    let u1 = 1u8 << (2 * chunk64);
                    let u2 = 2u8 << (2 * chunk64);
                    let q = &ql[chunk64 * 32..(chunk64 + 1) * 32];
                    let y = &mut out[chunk64 * 64..(chunk64 + 1) * 64];
                    for l in 0..32 {
                        let h0 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let h1 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        y[l] = d1 * f32::from((q[l] & 0x0F) + h0) - min1;
                        y[l + 32] = d2 * f32::from((q[l] >> 4) + h1) - min2;
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            for (blk, out) in raw_row
                .as_chunks::<210>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16_f32(&blk[208..210]);
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let y = &mut out[half * 128..(half + 1) * 128];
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
        GgmlType::IQ4_NL => {
            for (blk, out) in raw_row
                .as_chunks::<18>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                for (j, &byte) in blk[2..18].iter().enumerate() {
                    out[j] = d * f32::from(KVALUES_IQ4NL[usize::from(byte & 0x0F)]);
                    out[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]);
                }
            }
        }
        GgmlType::IQ4_XS => {
            for (blk, out) in raw_row
                .as_chunks::<136>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<256>().0)
            {
                let d = read_f16_f32(&blk[0..2]);
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                    let hi = (((scales_h >> (2 * ib)) & 3) as u8) << 4;
                    let dl = d * (i32::from(lo | hi) - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let y = &mut out[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        y[j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] & 0x0F)]);
                        y[j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
                    }
                }
            }
        }
        GgmlType::MXFP4 => {
            for (blk, out) in raw_row
                .as_chunks::<17>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let e = blk[0];
                if e == 0xFF {
                    return Err(HfError::UnsupportedDtype(format!(
                        "GGML MXFP4 block in `{tensor_name}` uses exponent e=0xFF (2^127), incompatible with OCP MX UE8M0"
                    )));
                }
                let scale = decode_ue8m0_to_f32(e);
                for (j, &byte) in blk[1..17].iter().enumerate() {
                    out[j] = OCP_E2M1_LUT[usize::from(byte & 0x0F)] * scale;
                    out[j + 16] = OCP_E2M1_LUT[usize::from(byte >> 4)] * scale;
                }
            }
        }
        other => {
            return Err(HfError::UnsupportedGgmlType {
                tensor: tensor_name.to_owned(),
                ggml_type: other.name().to_owned(),
            });
        }
    }
    Ok(())
}

/// Dequantizes `rows` contiguous GGML rows (`[rows, cols]`) into row-major `Vec<f32>`.
pub fn dequantize_ggml_rows_to_f32(
    ggml_type: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    tensor_name: &str,
) -> Result<Vec<f32>, HfError> {
    let row_bytes = usize::try_from(ggml_type.row_bytes(cols as u64, tensor_name)?)
        .map_err(|_| HfError::InvalidShape(format!("row_bytes > usize for `{tensor_name}`")))?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| HfError::InvalidShape(format!("byte_len overflow for `{tensor_name}`")))?;
    if raw.len() != expected {
        return Err(HfError::InvalidShape(format!(
            "`{tensor_name}` raw len {} != expected {expected}",
            raw.len()
        )));
    }
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| HfError::InvalidShape(format!("numel overflow for `{tensor_name}`")))?;
    let mut out = vec![0.0f32; total_elems];
    if rows >= 16 && total_elems >= 16_384 {
        out.par_chunks_mut(cols)
            .zip(raw.par_chunks(row_bytes))
            .try_for_each(|(dst_row, src_row)| {
                dequantize_ggml_row_to_f32(ggml_type, src_row, cols, dst_row, tensor_name)
            })?;
    } else {
        for (dst_row, src_row) in out.chunks_exact_mut(cols).zip(raw.chunks_exact(row_bytes)) {
            dequantize_ggml_row_to_f32(ggml_type, src_row, cols, dst_row, tensor_name)?;
        }
    }
    Ok(out)
}

/// Streams any supported GGUF tensor into packed IEEE-754 FP16 little-endian bytes using
/// `< 4 MiB` bounded tile chunks (ideal for host `token_embd.weight` without peak RAM spikes).
pub fn stream_gguf_tensor_to_f16_bytes(
    gguf: &GgufLoader,
    name: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let (rows, cols, row_bytes, ggml_type) =
        (info.total_rows, info.cols, info.row_bytes, info.ggml_type);
    let shape: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
    let dst_row_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| HfError::InvalidShape(format!("FP16 byte overflow for `{name}`")))?;
    let total_f16_bytes = rows
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| HfError::InvalidShape(format!("FP16 byte overflow for `{name}`")))?;

    if ggml_type == GgmlType::F16 {
        return Ok((shape, gguf.read_tensor_bytes(name)?));
    }

    let mut out = vec![0u8; total_f16_bytes];
    // Bound per-worker scratch to <= 256 KiB raw + <= 256 KiB f32.
    let batch_rows = (65_536 / row_bytes.max(1)).clamp(1, 64);
    out.par_chunks_mut(batch_rows * dst_row_bytes)
        .enumerate()
        .try_for_each(|(chunk_idx, dst_chunk)| -> Result<(), HfError> {
            let r0 = chunk_idx * batch_rows;
            let r_cnt = dst_chunk.len() / dst_row_bytes;
            let raw = gguf.read_tensor_rows_bytes(name, r0, r_cnt)?;
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..r_cnt {
                dequantize_ggml_row_to_f32(
                    ggml_type,
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    cols,
                    &mut row_f32,
                    name,
                )?;
                let dst_r = &mut dst_chunk[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                for (&v, slot) in row_f32.iter().zip(dst_r.as_chunks_mut::<2>().0) {
                    *slot = f32_to_f16_bits(v).to_le_bytes();
                }
            }
            Ok(())
        })?;
    Ok((shape, out))
}

/// Extracts one lossless 32-element asymmetric 4-bit group `(d_f16, m_f16, [u32; 4])` directly
/// from a raw `Q4_0`, `Q4_1`, or `Q4_K` row at 32-element group index `g32` (zero `f32` intermediate).
#[must_use]
pub fn extract_lossless_q4_group32(
    ggml_type: GgmlType,
    raw_row: &[u8],
    g32: usize,
) -> Option<(u16, u16, [u32; 4])> {
    match ggml_type {
        GgmlType::Q4_0 => {
            let blk = &raw_row[g32 * 18..(g32 + 1) * 18];
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let m_bits = f32_to_f16_bits(-8.0 * f16_bits_to_f32(d_bits));
            Some((d_bits, m_bits, pack_planar16_nibbles_to_u32x4(&blk[2..18])))
        }
        GgmlType::Q4_1 => {
            let blk = &raw_row[g32 * 20..(g32 + 1) * 20];
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let m_bits = u16::from_le_bytes([blk[2], blk[3]]);
            Some((d_bits, m_bits, pack_planar16_nibbles_to_u32x4(&blk[4..20])))
        }
        GgmlType::Q4_K => {
            let sb = g32 / 8;
            let sub = g32 % 8;
            let blk = &raw_row[sb * 144..(sb + 1) * 144];
            let d = read_f16_f32(&blk[0..2]);
            let dmin = read_f16_f32(&blk[2..4]);
            let scales: &[u8; 12] = blk[4..16].try_into().expect("12-byte Q4_K scales");
            let (sc6, m6) = get_scale_min_k4(sub, scales);
            let d_bits = f32_to_f16_bits(d * f32::from(sc6));
            let m_bits = f32_to_f16_bits(-dmin * f32::from(m6));
            let chunk64 = sub / 2;
            let shift = (sub & 1) * 4;
            let q32 = &blk[16 + chunk64 * 32..16 + (chunk64 + 1) * 32];
            let words = core::array::from_fn(|w| {
                (0..8).fold(0u32, |acc, j| {
                    let nib = (q32[w * 8 + j] >> shift) & 0x0F;
                    acc | (u32::from(nib) << (4 * j))
                })
            });
            Some((d_bits, m_bits, words))
        }
        _ => None,
    }
}

#[inline]
fn pack_planar16_nibbles_to_u32x4(qs16: &[u8]) -> [u32; 4] {
    [
        (0..8).fold(0u32, |acc, j| acc | (u32::from(qs16[j] & 0x0F) << (4 * j))),
        (0..8).fold(0u32, |acc, j| {
            acc | (u32::from(qs16[8 + j] & 0x0F) << (4 * j))
        }),
        (0..8).fold(0u32, |acc, j| acc | (u32::from(qs16[j] >> 4) << (4 * j))),
        (0..8).fold(0u32, |acc, j| {
            acc | (u32::from(qs16[8 + j] >> 4) << (4 * j))
        }),
    ]
}

fn repack_mxfp4_row_into_tile(
    raw_row: &[u8],
    dst_row: usize,
    num_k_blocks: usize,
    qw: &mut [u32],
    sc: &mut [u8],
    tensor_name: &str,
) -> Result<(), HfError> {
    for kb in 0..num_k_blocks {
        for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
            let blk_idx = kb * Mxfp4G32Spec::GROUPS_PER_KBLOCK + g;
            let blk = &raw_row[blk_idx * 17..(blk_idx + 1) * 17];
            let e = blk[0];
            if e == 0xFF {
                return Err(HfError::UnsupportedDtype(format!(
                    "GGML MXFP4 block in `{tensor_name}` uses exponent e=0xFF (2^127), incompatible with OCP MX UE8M0"
                )));
            }
            sc[Mxfp4G32Spec::scale_index(dst_row, kb, g, num_k_blocks)] = e;
            let words = pack_planar16_nibbles_to_u32x4(&blk[1..17]);
            for (sub_in_g, &word) in words.iter().enumerate() {
                let k_sub = g * 4 + sub_in_g;
                qw[Mxfp4G32Spec::qweight_index(dst_row, kb, k_sub, num_k_blocks)] = word;
            }
        }
    }
    Ok(())
}

/// Losslessly repacks a GGML `MXFP4` 2D matrix `[rows, cols]` (`block_mxfp4` planar nibbles)
/// into XeDeek's canonical tiled `Mxfp4G32Spec` `(qweight, scales)`, rejecting `e == 0xFF`.
pub fn repack_ggml_mxfp4_to_mxfp4_g32(
    raw: &[u8],
    rows: usize,
    cols: usize,
    tensor_name: &str,
) -> Result<(Vec<u32>, Vec<u8>), HfError> {
    validate_mxfp4_shape(rows, cols)?;
    let row_bytes = (cols / 32) * 17;
    if raw.len() != rows * row_bytes {
        return Err(HfError::InvalidShape(format!(
            "GGML MXFP4 `{tensor_name}` byte len {} != expected {}",
            raw.len(),
            rows * row_bytes
        )));
    }
    let num_k_blocks = cols / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(rows, cols)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(rows, cols)];
    for r in 0..rows {
        repack_mxfp4_row_into_tile(
            &raw[r * row_bytes..(r + 1) * row_bytes],
            r,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
    }
    Ok((qw, sc))
}

/// Losslessly repacks already de-interleaved GGML `MXFP4` `gate` (`[inter, cols]`) and `up`
/// (`[inter, cols]`) matrices into XeDeek's tile-interleaved `[gate_t0, up_t0, ...]` `Mxfp4G32Spec`.
pub fn repack_ggml_mxfp4_gate_up_to_mxfp4_g32(
    raw_gate: &[u8],
    raw_up: &[u8],
    inter: usize,
    cols: usize,
    tensor_name: &str,
) -> Result<(Vec<u32>, Vec<u8>), HfError> {
    validate_mxfp4_shape(inter, cols)?;
    let row_bytes = (cols / 32) * 17;
    let expected = inter * row_bytes;
    if raw_gate.len() != expected || raw_up.len() != expected {
        return Err(HfError::InvalidShape(format!(
            "GGML MXFP4 gate/up `{tensor_name}` byte len ({}, {}) != expected {expected}",
            raw_gate.len(),
            raw_up.len()
        )));
    }
    let num_k_blocks = cols / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(2 * inter, cols)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(2 * inter, cols)];
    for r in 0..inter {
        let nt = r / Mxfp4G32Spec::TILE_N;
        let lane = r % Mxfp4G32Spec::TILE_N;
        let g_dst = (2 * nt) * Mxfp4G32Spec::TILE_N + lane;
        let u_dst = (2 * nt + 1) * Mxfp4G32Spec::TILE_N + lane;
        repack_mxfp4_row_into_tile(
            &raw_gate[r * row_bytes..(r + 1) * row_bytes],
            g_dst,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
        repack_mxfp4_row_into_tile(
            &raw_up[r * row_bytes..(r + 1) * row_bytes],
            u_dst,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
    }
    Ok((qw, sc))
}

/// Streams a 2D tensor slice (`[row_offset .. row_offset + rows]`, width `cols`, optionally
/// zero-padded along `N` to `pad_n` and along `K` to `pad_k`) from `gguf` into `PackedLinear::Q8`
/// (`Q8_0` group-128) using `< 4 MiB` per-worker scratch.
pub fn stream_gguf_linear_to_q8_g128(
    gguf: &GgufLoader,
    name: &str,
    row_offset: usize,
    rows: usize,
    pad_n: usize,
    pad_k: usize,
    rope_unperm: Option<RopeRowUnpermute>,
) -> Result<PackedLinear, HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let cols = info.cols;
    if row_offset.saturating_add(rows) > info.total_rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF tensor `{name}` slice [{row_offset}..{}) exceeds total_rows={}",
            row_offset + rows,
            info.total_rows
        )));
    }
    if pad_n < rows
        || !pad_n.is_multiple_of(Q8G128Spec::TILE_N)
        || pad_k < cols
        || !pad_k.is_multiple_of(Q8G128Spec::GROUP_SIZE)
    {
        return Err(HfError::InvalidShape(format!(
            "invalid Q8_0_G128 padded dims ({pad_n}, {pad_k}) for `{name}` ({rows}, {cols})"
        )));
    }

    let num_kg = pad_k / Q8G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N;
    let sc_per_tile = num_kg * Q8G128Spec::TILE_N;
    let mut qw = vec![0u32; Q8G128Spec::qweight_u32_count(pad_n, pad_k)];
    let mut sc = vec![0u16; Q8G128Spec::scale_f16_count(pad_n, pad_k)];
    let row_bytes = info.row_bytes;
    let ggml_type = info.ggml_type;

    qw.par_chunks_mut(qw_per_tile)
        .zip(sc.par_chunks_mut(sc_per_tile))
        .enumerate()
        .try_for_each(|(nt, (qw_tile, sc_tile))| -> Result<(), HfError> {
            let tile_row0 = nt * Q8G128Spec::TILE_N;
            let mut raw_buf = vec![0u8; row_bytes];
            let mut contiguous_tile = Vec::new();
            if rope_unperm.is_none() && tile_row0 < rows {
                let valid = (rows - tile_row0).min(Q8G128Spec::TILE_N);
                contiguous_tile =
                    gguf.read_tensor_rows_bytes(name, row_offset + tile_row0, valid)?;
            }
            let mut f32_row = vec![0.0f32; pad_k];
            for lane in 0..Q8G128Spec::TILE_N {
                let dst_r = tile_row0 + lane;
                if dst_r < rows {
                    f32_row[cols..].fill(0.0);
                    if let Some(unperm) = rope_unperm {
                        let src_r = row_offset + unperm.src_row_for_dst(dst_r);
                        gguf.read_tensor_rows_into(name, src_r, 1, &mut raw_buf)?;
                        dequantize_ggml_row_to_f32(
                            ggml_type,
                            &raw_buf,
                            cols,
                            &mut f32_row[..cols],
                            name,
                        )?;
                    } else {
                        let src = &contiguous_tile[lane * row_bytes..(lane + 1) * row_bytes];
                        dequantize_ggml_row_to_f32(
                            ggml_type,
                            src,
                            cols,
                            &mut f32_row[..cols],
                            name,
                        )?;
                    }
                    for kg in 0..num_kg {
                        quantize_q8_group_into_tile(
                            &f32_row
                                [kg * Q8G128Spec::GROUP_SIZE..(kg + 1) * Q8G128Spec::GROUP_SIZE],
                            qw_tile,
                            sc_tile,
                            kg,
                            lane,
                        );
                    }
                }
                // Rows `>= rows` (tail N-padding for unaligned `lm_head`) leave `qw = 0, sc = 0` (`0.0`).
            }
            Ok(())
        })?;

    Ok(PackedLinear::Q8 {
        rows: pad_n,
        cols: pad_k,
        qw,
        sc,
    })
}

fn pack_gguf_slice_w4a16_g32_asym(
    gguf: &GgufLoader,
    name: &str,
    row_offset: usize,
    rows: usize,
    pad_n: usize,
    rope_unperm: Option<RopeRowUnpermute>,
    parallel: bool,
) -> Result<(Vec<u32>, Vec<u16>, usize), HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let cols = info.cols;
    if row_offset.saturating_add(rows) > info.total_rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF tensor `{name}` slice [{row_offset}..{}) exceeds total_rows={}",
            row_offset + rows,
            info.total_rows
        )));
    }
    validate_w4a16_g32_asym_shape(pad_n, cols)?;
    if pad_n < rows {
        return Err(HfError::InvalidShape(format!(
            "pad_n={pad_n} < rows={rows} for `{name}`"
        )));
    }

    let active_kg = W4A16G32AsymSpec::active_k_groups(cols);
    let qw_per_tile = W4A16G32AsymSpec::qweight_tile_u32_stride(cols);
    let sm_per_tile = W4A16G32AsymSpec::scale_min_tile_f16_stride(cols);
    let mut qw = vec![0u32; W4A16G32AsymSpec::qweight_u32_count(pad_n, cols)];
    let mut sm = vec![0u16; W4A16G32AsymSpec::scale_min_f16_count(pad_n, cols)];
    let row_bytes = info.row_bytes;
    let ggml_type = info.ggml_type;
    let is_direct_q4 = matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_K);

    let fill_tile =
        |(nt, (qw_tile, sm_tile)): (usize, (&mut [u32], &mut [u16]))| -> Result<(), HfError> {
            let tile_row0 = nt * W4A16G32AsymSpec::TILE_N;
            if tile_row0 >= rows {
                return Ok(());
            }
            let mut single_raw = Vec::new();
            let mut contiguous_tile = Vec::new();
            if rope_unperm.is_some() {
                single_raw.resize(row_bytes, 0u8);
            } else {
                let valid = (rows - tile_row0).min(W4A16G32AsymSpec::TILE_N);
                contiguous_tile =
                    gguf.read_tensor_rows_bytes(name, row_offset + tile_row0, valid)?;
            }
            let mut f32_row = if is_direct_q4 {
                Vec::new()
            } else {
                vec![0.0f32; cols]
            };

            for lane in 0..W4A16G32AsymSpec::TILE_N {
                let dst_r = tile_row0 + lane;
                if dst_r >= rows {
                    break;
                }
                let raw_row = if let Some(unperm) = rope_unperm {
                    let src_r = row_offset + unperm.src_row_for_dst(dst_r);
                    gguf.read_tensor_rows_into(name, src_r, 1, &mut single_raw)?;
                    single_raw.as_slice()
                } else {
                    &contiguous_tile[lane * row_bytes..(lane + 1) * row_bytes]
                };

                if is_direct_q4 {
                    for kg in 0..active_kg {
                        let (d_h, m_h, words) = extract_lossless_q4_group32(ggml_type, raw_row, kg)
                            .expect("direct Q4_0/Q4_1/Q4_K group32 extraction");
                        pack_w4a16_g32_asym_words_into_tile(
                            words, d_h, m_h, qw_tile, sm_tile, kg, lane,
                        );
                    }
                } else {
                    dequantize_ggml_row_to_f32(ggml_type, raw_row, cols, &mut f32_row, name)?;
                    for kg in 0..active_kg {
                        let grp = &f32_row[kg * 32..(kg + 1) * 32];
                        quantize_w4a16_g32_asym_group_into_tile(grp, qw_tile, sm_tile, kg, lane);
                    }
                }
            }
            Ok(())
        };

    if parallel {
        qw.par_chunks_mut(qw_per_tile)
            .zip(sm.par_chunks_mut(sm_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    } else {
        qw.chunks_exact_mut(qw_per_tile)
            .zip(sm.chunks_exact_mut(sm_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    }
    Ok((qw, sm, cols))
}

/// Streams a 2D tensor slice (`[row_offset .. row_offset + rows]`, optionally zero-padded along
/// `N` to `pad_n`) from `gguf` into `PackedLinear::W4a16G32Asym` (`5.00 bpw`), using zero-float
/// direct bit-repacking for `Q4_K`/`Q4_0`/`Q4_1` and `< 4 MiB` scratch.
pub fn stream_gguf_linear_to_w4a16_g32_asym(
    gguf: &GgufLoader,
    name: &str,
    row_offset: usize,
    rows: usize,
    pad_n: usize,
    rope_unperm: Option<RopeRowUnpermute>,
) -> Result<PackedLinear, HfError> {
    let (qw, sc, cols) =
        pack_gguf_slice_w4a16_g32_asym(gguf, name, row_offset, rows, pad_n, rope_unperm, true)?;
    Ok(PackedLinear::W4a16G32Asym {
        rows: pad_n,
        cols,
        qw,
        sc,
    })
}

/// Streams and packs all `num_experts` routed MoE experts for layer `layer` into unified
/// `PackedExpertBank::W4a16G32Asym` `(gate_up_bank, down_bank)` across CPU cores via `rayon`.
///
/// Supports stacked 3D `blk.{l}.ffn_{gate,up,down}_exps.weight`, stacked 3D fused-contiguous
/// `blk.{l}.ffn_gate_up_exps.weight`, and split 2D `blk.{l}.ffn_{gate,up,down}.{e}.weight`.
pub fn stream_gguf_moe_experts_w4a16_g32_asym(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let dn_exps = format!("{pfx}.ffn_down_exps.weight");

    let gu_parts = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
        par_collect_experts(num_experts, |e| {
            let (g_qw, g_sm, g_k) = pack_gguf_slice_w4a16_g32_asym(
                gguf,
                &gate_exps,
                e * moe_inter,
                moe_inter,
                moe_inter,
                None,
                false,
            )?;
            let (u_qw, u_sm, u_k) = pack_gguf_slice_w4a16_g32_asym(
                gguf,
                &up_exps,
                e * moe_inter,
                moe_inter,
                moe_inter,
                None,
                false,
            )?;
            if g_k != hidden || u_k != hidden {
                return Err(HfError::InvalidShape(format!(
                    "MoE layer {layer} gate/up cols ({g_k}, {u_k}) != hidden={hidden}"
                )));
            }
            Ok(interleave_w4a16_g32_asym_gate_up(
                &g_qw, &g_sm, &u_qw, &u_sm, moe_inter, hidden,
            )?)
        })?
    } else if gguf.has_tensor(&gu_exps) {
        par_collect_experts(num_experts, |e| {
            let base = e * 2 * moe_inter;
            let (g_qw, g_sm, g_k) = pack_gguf_slice_w4a16_g32_asym(
                gguf, &gu_exps, base, moe_inter, moe_inter, None, false,
            )?;
            let (u_qw, u_sm, _) = pack_gguf_slice_w4a16_g32_asym(
                gguf,
                &gu_exps,
                base + moe_inter,
                moe_inter,
                moe_inter,
                None,
                false,
            )?;
            if g_k != hidden {
                return Err(HfError::InvalidShape(format!(
                    "MoE layer {layer} gate_up cols {g_k} != hidden={hidden}"
                )));
            }
            Ok(interleave_w4a16_g32_asym_gate_up(
                &g_qw, &g_sm, &u_qw, &u_sm, moe_inter, hidden,
            )?)
        })?
    } else {
        par_collect_experts(num_experts, |e| {
            let gk = format!("{pfx}.ffn_gate.{e}.weight");
            let uk = format!("{pfx}.ffn_up.{e}.weight");
            let (g_qw, g_sm, g_k) =
                pack_gguf_slice_w4a16_g32_asym(gguf, &gk, 0, moe_inter, moe_inter, None, false)?;
            let (u_qw, u_sm, u_k) =
                pack_gguf_slice_w4a16_g32_asym(gguf, &uk, 0, moe_inter, moe_inter, None, false)?;
            if g_k != hidden || u_k != hidden {
                return Err(HfError::InvalidShape(format!(
                    "MoE layer {layer} expert {e} gate/up cols ({g_k}, {u_k}) != hidden={hidden}"
                )));
            }
            Ok(interleave_w4a16_g32_asym_gate_up(
                &g_qw, &g_sm, &u_qw, &u_sm, moe_inter, hidden,
            )?)
        })?
    };

    let dn_parts = if gguf.has_tensor(&dn_exps) {
        par_collect_experts(num_experts, |e| {
            let (qw, sm, k) = pack_gguf_slice_w4a16_g32_asym(
                gguf,
                &dn_exps,
                e * hidden,
                hidden,
                hidden,
                None,
                false,
            )?;
            if k != moe_inter {
                return Err(HfError::InvalidShape(format!(
                    "MoE layer {layer} down cols {k} != moe_inter={moe_inter}"
                )));
            }
            Ok((qw, sm))
        })?
    } else {
        par_collect_experts(num_experts, |e| {
            let dk = format!("{pfx}.ffn_down.{e}.weight");
            let (qw, sm, k) =
                pack_gguf_slice_w4a16_g32_asym(gguf, &dk, 0, hidden, hidden, None, false)?;
            if k != moe_inter {
                return Err(HfError::InvalidShape(format!(
                    "MoE layer {layer} expert {e} down cols {k} != moe_inter={moe_inter}"
                )));
            }
            Ok((qw, sm))
        })?
    };

    let (gu_qw, gu_sc) = concat_u32_and(gu_parts);
    let (dn_qw, dn_sc) = concat_u32_and(dn_parts);
    Ok((
        PackedExpertBank::W4a16G32Asym {
            num_experts,
            rows_per_expert: 2 * moe_inter,
            cols: hidden,
            qw: gu_qw,
            sc: gu_sc,
        },
        PackedExpertBank::W4a16G32Asym {
            num_experts,
            rows_per_expert: hidden,
            cols: moe_inter,
            qw: dn_qw,
            sc: dn_sc,
        },
    ))
}

fn load_gguf_1d_or_2d_f32(gguf: &GgufLoader, name: &str) -> Result<Vec<f32>, HfError> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.read_tensor_bytes(name)?;
    dequantize_ggml_rows_to_f32(info.ggml_type, &raw, info.total_rows, info.cols, name)
}

fn tile_deinterleaved_gu_bias_f16(
    gate_bias: &[f32],
    up_bias: &[f32],
    num_experts: usize,
    inter: usize,
) -> Result<Vec<u8>, HfError> {
    if gate_bias.len() != num_experts * inter || up_bias.len() != num_experts * inter {
        return Err(HfError::InvalidShape(format!(
            "gpt-oss GGUF expert gate/up bias len ({}, {}) != {}",
            gate_bias.len(),
            up_bias.len(),
            num_experts * inter
        )));
    }
    let num_tiles = inter / Mxfp4G32Spec::TILE_N;
    let mut out_u16 = vec![0u16; num_experts * 2 * inter];
    for e in 0..num_experts {
        let g_src = &gate_bias[e * inter..(e + 1) * inter];
        let u_src = &up_bias[e * inter..(e + 1) * inter];
        let dst = &mut out_u16[e * 2 * inter..(e + 1) * 2 * inter];
        for nt in 0..num_tiles {
            let g_base = (2 * nt) * Mxfp4G32Spec::TILE_N;
            let u_base = (2 * nt + 1) * Mxfp4G32Spec::TILE_N;
            for lane in 0..Mxfp4G32Spec::TILE_N {
                let idx = nt * Mxfp4G32Spec::TILE_N + lane;
                dst[g_base + lane] = f32_to_f16_bits(g_src[idx]);
                dst[u_base + lane] = f32_to_f16_bits(u_src[idx]);
            }
        }
    }
    Ok(cast_slice::<u16, u8>(&out_u16).to_vec())
}

/// Streams and losslessly repacks all `num_experts` `MXFP4` (`type 39`) experts and optional
/// already-deinterleaved biases for one `gpt-oss` GGUF layer into [`PackedMxfp4Experts`].
pub fn stream_gguf_mxfp4_experts_layer(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
) -> Result<PackedMxfp4Experts, HfError> {
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let dn_exps = format!("{pfx}.ffn_down_exps.weight");

    for key in [&gate_exps, &up_exps, &gu_exps, &dn_exps] {
        if gguf.has_tensor(key) {
            let dt = gguf.tensor_info(key)?.ggml_type;
            if dt != GgmlType::MXFP4 {
                return Err(HfError::UnsupportedDtype(format!(
                    "expected MXFP4 for gpt-oss `{key}`, got {}",
                    dt.name()
                )));
            }
        }
    }

    let gu_parts = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
        par_collect_experts(num_experts, |e| {
            let raw_g = gguf.read_tensor_rows_bytes(&gate_exps, e * inter, inter)?;
            let raw_u = gguf.read_tensor_rows_bytes(&up_exps, e * inter, inter)?;
            repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&raw_g, &raw_u, inter, hidden, &gate_exps)
        })?
    } else if gguf.has_tensor(&gu_exps) {
        par_collect_experts(num_experts, |e| {
            let base = e * 2 * inter;
            let raw_g = gguf.read_tensor_rows_bytes(&gu_exps, base, inter)?;
            let raw_u = gguf.read_tensor_rows_bytes(&gu_exps, base + inter, inter)?;
            repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&raw_g, &raw_u, inter, hidden, &gu_exps)
        })?
    } else {
        return Err(HfError::MissingAsset(format!(
            "missing `{gate_exps}`/`{up_exps}` or `{gu_exps}` in gpt-oss GGUF"
        )));
    };

    let dn_parts = par_collect_experts(num_experts, |e| {
        let raw_d = gguf.read_tensor_rows_bytes(&dn_exps, e * hidden, hidden)?;
        repack_ggml_mxfp4_to_mxfp4_g32(&raw_d, hidden, inter, &dn_exps)
    })?;

    let (gu_qw, gu_sc) = concat_u32_and(gu_parts);
    let (dn_qw, dn_sc) = concat_u32_and(dn_parts);

    let gate_b_key = format!("{pfx}.ffn_gate_exps.bias");
    let up_b_key = format!("{pfx}.ffn_up_exps.bias");
    let gu_b_key = format!("{pfx}.ffn_gate_up_exps.bias");
    let gu_bias_f16 = if gguf.has_tensor(&gate_b_key) && gguf.has_tensor(&up_b_key) {
        let gb = load_gguf_1d_or_2d_f32(gguf, &gate_b_key)?;
        let ub = load_gguf_1d_or_2d_f32(gguf, &up_b_key)?;
        Some(tile_deinterleaved_gu_bias_f16(
            &gb,
            &ub,
            num_experts,
            inter,
        )?)
    } else if gguf.has_tensor(&gu_b_key) {
        let gub = load_gguf_1d_or_2d_f32(gguf, &gu_b_key)?;
        if gub.len() != num_experts * 2 * inter {
            return Err(HfError::InvalidShape(format!(
                "`{gu_b_key}` len {} != {}",
                gub.len(),
                num_experts * 2 * inter
            )));
        }
        let mut gb = Vec::with_capacity(num_experts * inter);
        let mut ub = Vec::with_capacity(num_experts * inter);
        for chunk in gub.chunks_exact(2 * inter) {
            gb.extend_from_slice(&chunk[..inter]);
            ub.extend_from_slice(&chunk[inter..]);
        }
        Some(tile_deinterleaved_gu_bias_f16(
            &gb,
            &ub,
            num_experts,
            inter,
        )?)
    } else {
        None
    };

    let dn_b_key = format!("{pfx}.ffn_down_exps.bias");
    let dn_bias_f16 = if gguf.has_tensor(&dn_b_key) {
        let db = load_gguf_1d_or_2d_f32(gguf, &dn_b_key)?;
        if db.len() != num_experts * hidden {
            return Err(HfError::InvalidShape(format!(
                "`{dn_b_key}` len {} != {}",
                db.len(),
                num_experts * hidden
            )));
        }
        let out_u16: Vec<u16> = db.into_iter().map(f32_to_f16_bits).collect();
        Some(cast_slice::<u16, u8>(&out_u16).to_vec())
    } else {
        None
    };

    Ok(PackedMxfp4Experts {
        gu_qw,
        gu_sc,
        gu_bias_f16,
        dn_qw,
        dn_sc,
        dn_bias_f16,
    })
}

/// Inverse V-head untiling descriptor for `qwen35`/`qwen3next` GGUF checkpoints where
/// `gdn_num_v_heads > gdn_num_k_heads`.
///
/// `llama.cpp` (`conversion/qwen.py:_reorder_v_heads`) tiles all 8 GDN V-head tensors as
/// `[kv_ratio, num_k_heads, D]` (`gguf_vh = r * num_k_heads + kh`), whereas HuggingFace and
/// XeDeek's ESIMD GDN kernels index `kh = vh / kv_ratio` (grouped `[num_k_heads, kv_ratio, D]`,
/// `hf_vh = kh * kv_ratio + r`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnVHeadUntile {
    /// Number of GDN key/query heads (`ssm.group_count`, e.g. `16`).
    pub num_k_heads: usize,
    /// Number of GDN value heads (`ssm.time_step_rank`, e.g. `32`).
    pub num_v_heads: usize,
    /// Per-head GDN channel width (`ssm.state_size`, `128`).
    pub head_dim: usize,
}

impl GdnVHeadUntile {
    /// Combined Q+K row/channel count (`2 * num_k_heads * head_dim`) preceding V in `attn_qkv`/`ssm_conv1d`.
    #[must_use]
    #[inline]
    pub const fn qk_rows(self) -> usize {
        2 * self.num_k_heads * self.head_dim
    }

    /// Total V row/channel/column count (`num_v_heads * head_dim`).
    #[must_use]
    #[inline]
    pub const fn v_rows(self) -> usize {
        self.num_v_heads * self.head_dim
    }

    /// Maps destination HF grouped V-head index `hf_vh` (`kh * kv_ratio + r`) to its GGUF tiled
    /// source V-head index `gguf_vh` (`r * num_k_heads + kh`).
    #[must_use]
    #[inline]
    pub const fn gguf_vh_for_hf(self, hf_vh: usize) -> usize {
        let kv_ratio = self.num_v_heads / self.num_k_heads;
        let kh = hf_vh / kv_ratio;
        let r = hf_vh % kv_ratio;
        r * self.num_k_heads + kh
    }

    /// Preserves `src[..prefix_elems]` and untiles `num_v_heads` contiguous blocks of `block_elems`
    /// elements from `[kv_ratio, num_k_heads, block_elems]` into `[num_k_heads, kv_ratio, block_elems]`.
    pub fn untile_v_blocks<T: Copy>(
        self,
        src: &[T],
        prefix_elems: usize,
        block_elems: usize,
    ) -> Result<Vec<T>, HfError> {
        let expected = prefix_elems
            .checked_add(
                self.num_v_heads
                    .checked_mul(block_elems)
                    .ok_or_else(|| HfError::InvalidShape("GDN untile block overflow".into()))?,
            )
            .ok_or_else(|| HfError::InvalidShape("GDN untile total overflow".into()))?;
        if src.len() != expected {
            return Err(HfError::InvalidShape(format!(
                "GDN V-head untile slice len {} != expected {expected}",
                src.len()
            )));
        }
        let mut out = src.to_vec();
        for hf_vh in 0..self.num_v_heads {
            let gguf_vh = self.gguf_vh_for_hf(hf_vh);
            let s0 = prefix_elems + gguf_vh * block_elems;
            let d0 = prefix_elems + hf_vh * block_elems;
            out[d0..d0 + block_elems].copy_from_slice(&src[s0..s0 + block_elems]);
        }
        Ok(out)
    }

    /// Untiles `num_v_heads` `head_dim * elem_width`-wide column blocks inside each of `rows` rows.
    pub fn untile_row_cols<T: Copy>(
        self,
        src: &[T],
        rows: usize,
        elem_width: usize,
    ) -> Result<Vec<T>, HfError> {
        let head_span = self.head_dim * elem_width;
        let row_span = self.num_v_heads * head_span;
        if src.len() != rows.saturating_mul(row_span) {
            return Err(HfError::InvalidShape(format!(
                "GDN V-head column untile len {} != expected {}",
                src.len(),
                rows * row_span
            )));
        }
        let mut out = src.to_vec();
        for r in 0..rows {
            let s_row = &src[r * row_span..(r + 1) * row_span];
            let d_row = &mut out[r * row_span..(r + 1) * row_span];
            for hf_vh in 0..self.num_v_heads {
                let gguf_vh = self.gguf_vh_for_hf(hf_vh);
                d_row[hf_vh * head_span..(hf_vh + 1) * head_span]
                    .copy_from_slice(&s_row[gguf_vh * head_span..(gguf_vh + 1) * head_span]);
            }
        }
        Ok(out)
    }
}

/// Streams GGUF GDN `blk.{l}.ssm_out.weight` (`[hidden, num_v_heads * head_dim]`), untiling input
/// columns `K` from `[kv_ratio, num_k_heads, head_dim]` to `[num_k_heads, kv_ratio, head_dim]`
/// before packing into `W4A16G32Asym` (losslessly on `Q4_K`/`Q4_0`/`Q4_1` across 256-col super-block
/// halves) or `Q8_0_G128`.
pub fn stream_gguf_ssm_out_untiled_cols(
    gguf: &GgufLoader,
    name: &str,
    rows: usize,
    pad_n: usize,
    pad_k_opt: Option<usize>,
    target_dtype: TensorDType,
    untile: GdnVHeadUntile,
) -> Result<PackedLinear, HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let cols = info.cols;
    let hd = untile.head_dim;
    if rows != info.total_rows || cols != untile.v_rows() || !hd.is_multiple_of(32) {
        return Err(HfError::InvalidShape(format!(
            "GDN `{name}` shape [{}, {cols}] incompatible with rows={rows}, v_dim={}, head_dim={hd}",
            info.total_rows,
            untile.v_rows()
        )));
    }
    let row_bytes = info.row_bytes;
    let ggml_type = info.ggml_type;

    match target_dtype {
        TensorDType::W4A16G32Asym => {
            validate_w4a16_g32_asym_shape(pad_n, cols)?;
            if pad_n < rows {
                return Err(HfError::InvalidShape(format!(
                    "pad_n={pad_n} < rows={rows} for `{name}`"
                )));
            }
            let active_kg = W4A16G32AsymSpec::active_k_groups(cols);
            let groups_per_vh = hd / 32;
            let qw_per_tile = W4A16G32AsymSpec::qweight_tile_u32_stride(cols);
            let sm_per_tile = W4A16G32AsymSpec::scale_min_tile_f16_stride(cols);
            let mut qw = vec![0u32; W4A16G32AsymSpec::qweight_u32_count(pad_n, cols)];
            let mut sm = vec![0u16; W4A16G32AsymSpec::scale_min_f16_count(pad_n, cols)];
            let is_direct_q4 =
                matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_K);

            qw.par_chunks_mut(qw_per_tile)
                .zip(sm.par_chunks_mut(sm_per_tile))
                .enumerate()
                .try_for_each(|(nt, (qw_tile, sm_tile))| -> Result<(), HfError> {
                    let tile_row0 = nt * W4A16G32AsymSpec::TILE_N;
                    if tile_row0 >= rows {
                        return Ok(());
                    }
                    let valid = (rows - tile_row0).min(W4A16G32AsymSpec::TILE_N);
                    let contiguous_tile = gguf.read_tensor_rows_bytes(name, tile_row0, valid)?;
                    let mut f32_src = if is_direct_q4 {
                        Vec::new()
                    } else {
                        vec![0.0f32; cols]
                    };
                    let mut f32_dst = if is_direct_q4 {
                        Vec::new()
                    } else {
                        vec![0.0f32; cols]
                    };

                    for lane in 0..valid {
                        let raw_row = &contiguous_tile[lane * row_bytes..(lane + 1) * row_bytes];
                        if is_direct_q4 {
                            for dst_kg in 0..active_kg {
                                let hf_vh = dst_kg / groups_per_vh;
                                let sub_g = dst_kg % groups_per_vh;
                                let src_kg = untile.gguf_vh_for_hf(hf_vh) * groups_per_vh + sub_g;
                                let (d_h, m_h, words) =
                                    extract_lossless_q4_group32(ggml_type, raw_row, src_kg)
                                        .expect("direct Q4_0/Q4_1/Q4_K group32 extraction");
                                pack_w4a16_g32_asym_words_into_tile(
                                    words, d_h, m_h, qw_tile, sm_tile, dst_kg, lane,
                                );
                            }
                        } else {
                            dequantize_ggml_row_to_f32(
                                ggml_type,
                                raw_row,
                                cols,
                                &mut f32_src,
                                name,
                            )?;
                            for hf_vh in 0..untile.num_v_heads {
                                let src_vh = untile.gguf_vh_for_hf(hf_vh);
                                f32_dst[hf_vh * hd..(hf_vh + 1) * hd]
                                    .copy_from_slice(&f32_src[src_vh * hd..(src_vh + 1) * hd]);
                            }
                            for dst_kg in 0..active_kg {
                                quantize_w4a16_g32_asym_group_into_tile(
                                    &f32_dst[dst_kg * 32..(dst_kg + 1) * 32],
                                    qw_tile,
                                    sm_tile,
                                    dst_kg,
                                    lane,
                                );
                            }
                        }
                    }
                    Ok(())
                })?;

            Ok(PackedLinear::W4a16G32Asym {
                rows: pad_n,
                cols,
                qw,
                sc: sm,
            })
        }
        TensorDType::Q8_0 => {
            let pad_k = pad_k_opt.unwrap_or(cols);
            if pad_n < rows
                || !pad_n.is_multiple_of(Q8G128Spec::TILE_N)
                || pad_k < cols
                || !pad_k.is_multiple_of(Q8G128Spec::GROUP_SIZE)
            {
                return Err(HfError::InvalidShape(format!(
                    "invalid Q8_0_G128 padded dims ({pad_n}, {pad_k}) for `{name}` ({rows}, {cols})"
                )));
            }
            let num_kg = pad_k / Q8G128Spec::GROUP_SIZE;
            let qw_per_tile = num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N;
            let sc_per_tile = num_kg * Q8G128Spec::TILE_N;
            let mut qw = vec![0u32; Q8G128Spec::qweight_u32_count(pad_n, pad_k)];
            let mut sc = vec![0u16; Q8G128Spec::scale_f16_count(pad_n, pad_k)];

            qw.par_chunks_mut(qw_per_tile)
                .zip(sc.par_chunks_mut(sc_per_tile))
                .enumerate()
                .try_for_each(|(nt, (qw_tile, sc_tile))| -> Result<(), HfError> {
                    let tile_row0 = nt * Q8G128Spec::TILE_N;
                    if tile_row0 >= rows {
                        return Ok(());
                    }
                    let valid = (rows - tile_row0).min(Q8G128Spec::TILE_N);
                    let contiguous_tile = gguf.read_tensor_rows_bytes(name, tile_row0, valid)?;
                    let mut f32_src = vec![0.0f32; cols];
                    let mut f32_dst = vec![0.0f32; pad_k];

                    for lane in 0..valid {
                        f32_dst[cols..].fill(0.0);
                        let raw_row = &contiguous_tile[lane * row_bytes..(lane + 1) * row_bytes];
                        dequantize_ggml_row_to_f32(ggml_type, raw_row, cols, &mut f32_src, name)?;
                        for hf_vh in 0..untile.num_v_heads {
                            let src_vh = untile.gguf_vh_for_hf(hf_vh);
                            f32_dst[hf_vh * hd..(hf_vh + 1) * hd]
                                .copy_from_slice(&f32_src[src_vh * hd..(src_vh + 1) * hd]);
                        }
                        for kg in 0..num_kg {
                            quantize_q8_group_into_tile(
                                &f32_dst[kg * Q8G128Spec::GROUP_SIZE
                                    ..(kg + 1) * Q8G128Spec::GROUP_SIZE],
                                qw_tile,
                                sc_tile,
                                kg,
                                lane,
                            );
                        }
                    }
                    Ok(())
                })?;

            Ok(PackedLinear::Q8 {
                rows: pad_n,
                cols: pad_k,
                qw,
                sc,
            })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported GGUF dense target dtype {other:?} for `{name}`"
        ))),
    }
}
