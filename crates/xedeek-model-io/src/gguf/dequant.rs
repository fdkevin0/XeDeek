//! 4-axis orthogonal GGUF streaming dequantizer & tile packer (`< 4 MiB` per-worker scratch):
//! 1. Source format decode ([`dequantize_ggml_row_to_f32`] + `dequant_3bit`),
//! 2. [`RowMap`] (`Identity` | `Rope(RopeRowUnpermute)`),
//! 3. [`ColMap`] (`Identity` | `GdnVUntile(GdnVHeadUntile)`),
//! 4. [`TilePacker`] (`Q8G128Packer`, `W4G32AsymPacker`, `W3G64Packer`), sharing unified
//!    [`stream_gguf_tiles`] and [`stream_gguf_moe_experts`].

use half::{bf16, f16};
use rayon::prelude::*;
use xedeek_core::quant::mxfp4::decode_ue8m0_to_f32;
use xedeek_core::quant::q5_k::{pack_q5_k_block_into_tile, validate_q5_k_shape, Q5KSpec};
use xedeek_core::quant::q6_k::{pack_q6_k_block_into_tile, validate_q6_k_shape, Q6KSpec};
use xedeek_core::quant::q8::{quantize_q8_group_into_tile, Q8G128Spec};
use xedeek_core::quant::w3a16::{
    quantize_w3a16_group_into_tile, validate_w3a16_shape, W3A16G64Spec,
};
use xedeek_core::quant::w4a16_g32_asym::{
    interleave_w4a16_g32_asym_gate_up, pack_w4a16_g32_asym_words_into_tile,
    quantize_w4a16_g32_asym_group_into_tile, validate_w4a16_g32_asym_shape, W4A16G32AsymSpec,
};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits, E2M1_LUT};

use super::dequant_3bit::{
    dequant_iq3_s_row, dequant_iq3_xxs_row, dequant_q2_0_row, dequant_q2_k_row, dequant_q3_k_row,
};
pub use super::mxfp4::{
    repack_ggml_mxfp4_gate_up_to_mxfp4_g32, repack_ggml_mxfp4_to_mxfp4_g32,
    stream_gguf_mxfp4_experts_layer,
};
use super::{GgmlType, GgufLoader};
use crate::load::{concat_u32_and, par_collect_experts, PackedExpertBank, PackedLinear};
use crate::quant_ext::interleave_w3a16_gate_up;
use crate::HfError;

/// Exact 16-entry non-linear normal-quantile lookup table (`kvalues_iq4nl` in `ggml-common.h`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact IEEE-754 f32 15-point MSE clip-ratio grid for `W3A16_G64` repacking.
const W3_MSE15_CLIP_GRID: [f32; 15] = [
    0.650, 0.675, 0.700, 0.725, 0.750, 0.775, 0.800, 0.825, 0.850, 0.875, 0.900, 0.925, 0.950,
    0.975, 1.000,
];

/// Unpacks 6-bit `(scale, min)` for sub-block `j in 0..8` from `block_q4_K` / `block_q5_K` `scales[12]`.
pub use xedeek_core::quant::q5_k::unpack_k4_scale_min as get_scale_min_k4;

/// Optional RoPE interleaved -> NeoX half-split row un-permutation applied before tile packing.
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

/// Inverse V-head untiling descriptor for `qwen35`/`qwen3next`/`qwen4exp` GGUF checkpoints where
/// `gdn_num_v_heads > gdn_num_k_heads`.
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

/// Axis 2: output-row permutation applied while streaming GGUF source rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowMap {
    /// Contiguous identity row order (`dst_row -> dst_row`).
    #[default]
    Identity,
    /// Interleaved -> NeoX half-split RoPE un-permutation.
    Rope(RopeRowUnpermute),
}

impl RowMap {
    /// Constructs a [`RowMap`] from an optional [`RopeRowUnpermute`].
    #[must_use]
    #[inline]
    pub const fn from_rope(opt: Option<RopeRowUnpermute>) -> Self {
        match opt {
            Some(u) => Self::Rope(u),
            None => Self::Identity,
        }
    }

    /// Returns `true` when rows are read contiguously without permutation.
    #[must_use]
    #[inline]
    pub const fn is_identity(self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Maps a destination row index `dst_row` to its source row index inside the slice.
    #[must_use]
    #[inline]
    pub const fn src_row(self, dst_row: usize) -> usize {
        match self {
            Self::Identity => dst_row,
            Self::Rope(u) => u.src_row_for_dst(dst_row),
        }
    }
}

/// Axis 3: input-column permutation applied to each decoded GGUF row before packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColMap {
    /// Contiguous identity column order.
    #[default]
    Identity,
    /// Untiles `ssm_out` input columns from `[kv_ratio, num_k_heads, head_dim]` to grouped HF order.
    GdnVUntile(GdnVHeadUntile),
}

impl ColMap {
    /// Validates `cols` against this column map.
    pub fn validate(self, cols: usize, name: &str) -> Result<(), HfError> {
        if let Self::GdnVUntile(u) = self {
            if cols != u.v_rows() || !u.head_dim.is_multiple_of(32) {
                return Err(HfError::InvalidShape(format!(
                    "GDN `{name}` cols={cols} incompatible with v_dim={}, head_dim={}",
                    u.v_rows(),
                    u.head_dim
                )));
            }
        }
        Ok(())
    }

    /// Maps a destination 32-element group index `dst_g32` to its source 32-element group index.
    #[must_use]
    #[inline]
    pub const fn src_g32(self, dst_g32: usize) -> usize {
        match self {
            Self::Identity => dst_g32,
            Self::GdnVUntile(u) => {
                let gpv = u.head_dim / 32;
                let hf_vh = dst_g32 / gpv;
                let sub_g = dst_g32 % gpv;
                u.gguf_vh_for_hf(hf_vh) * gpv + sub_g
            }
        }
    }

    /// Copies/permutes `src[..cols]` into `dst[..cols]`.
    #[inline]
    pub fn map_f32_row(self, src: &[f32], dst: &mut [f32]) {
        match self {
            Self::Identity => dst.copy_from_slice(src),
            Self::GdnVUntile(u) => {
                let hd = u.head_dim;
                for hf_vh in 0..u.num_v_heads {
                    let src_vh = u.gguf_vh_for_hf(hf_vh);
                    dst[hf_vh * hd..(hf_vh + 1) * hd]
                        .copy_from_slice(&src[src_vh * hd..(src_vh + 1) * hd]);
                }
            }
        }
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

#[inline]
fn dequant_q5_0_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_q5_1_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_q4_k_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_q5_k_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_q6_k_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_iq4_nl_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_iq4_xs_row(raw_row: &[u8], dst: &mut [f32]) {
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

#[inline]
fn dequant_mxfp4_row(raw_row: &[u8], dst: &mut [f32], tensor_name: &str) -> Result<(), HfError> {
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
            out[j] = E2M1_LUT[usize::from(byte & 0x0F)] * scale;
            out[j + 16] = E2M1_LUT[usize::from(byte >> 4)] * scale;
        }
    }
    Ok(())
}

/// Axis 1: dequantizes a single raw GGML row (`cols` elements) into `dst` (`len == cols`).
///
/// Supports `F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
/// MXFP4, Q3_K, IQ3_XXS, IQ3_S, Q2_K, Q2_0`, returning [`HfError::UnsupportedGgmlType`] on
/// unsupported exotic/1-bit/IQ2 formats.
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
        GgmlType::Q5_0 => dequant_q5_0_row(raw_row, dst),
        GgmlType::Q5_1 => dequant_q5_1_row(raw_row, dst),
        GgmlType::Q4_K => dequant_q4_k_row(raw_row, dst),
        GgmlType::Q5_K => dequant_q5_k_row(raw_row, dst),
        GgmlType::Q6_K => dequant_q6_k_row(raw_row, dst),
        GgmlType::Q3_K => dequant_q3_k_row(raw_row, dst),
        GgmlType::IQ3_XXS => dequant_iq3_xxs_row(raw_row, dst),
        GgmlType::IQ3_S => dequant_iq3_s_row(raw_row, dst),
        GgmlType::Q2_K => dequant_q2_k_row(raw_row, dst),
        GgmlType::Q2_0 => dequant_q2_0_row(raw_row, dst),
        GgmlType::IQ4_NL => dequant_iq4_nl_row(raw_row, dst),
        GgmlType::IQ4_XS => dequant_iq4_xs_row(raw_row, dst),
        GgmlType::MXFP4 => dequant_mxfp4_row(raw_row, dst, tensor_name)?,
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

/// Streams a GGUF tensor row slice into packed IEEE-754 FP16 little-endian bytes (`< 4 MiB` scratch),
/// applying optional [`RowMap`] and [`ColMap`].
pub fn stream_gguf_slice_to_f16_bytes(
    gguf: &GgufLoader,
    name: &str,
    (row_offset, rows): (usize, usize),
    pad_n: usize,
    (row_map, col_map): (RowMap, ColMap),
) -> Result<(usize, Vec<u8>), HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let (cols, row_bytes, ggml_type) = (info.cols, info.row_bytes, info.ggml_type);
    if row_offset.saturating_add(rows) > info.total_rows || pad_n < rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF F16 slice `{name}` [{row_offset}..{}) pad_n={pad_n} exceeds total_rows={}",
            row_offset + rows,
            info.total_rows
        )));
    }
    col_map.validate(cols, name)?;
    let dst_row_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| HfError::InvalidShape(format!("FP16 byte overflow for `{name}`")))?;
    let total_f16_bytes = pad_n
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| HfError::InvalidShape(format!("FP16 byte overflow for `{name}`")))?;

    if ggml_type == GgmlType::F16
        && row_map.is_identity()
        && col_map == ColMap::Identity
        && pad_n == rows
    {
        return Ok((cols, gguf.read_tensor_rows_bytes(name, row_offset, rows)?));
    }

    let mut out = vec![0u8; total_f16_bytes];
    let batch_rows = (65_536 / row_bytes.max(1)).clamp(1, 64);
    out.par_chunks_mut(batch_rows * dst_row_bytes)
        .enumerate()
        .try_for_each(|(chunk_idx, dst_chunk)| -> Result<(), HfError> {
            let r0 = chunk_idx * batch_rows;
            if r0 >= rows {
                return Ok(());
            }
            let r_cnt = (dst_chunk.len() / dst_row_bytes).min(rows - r0);
            let mut single_raw = if row_map.is_identity() {
                Vec::new()
            } else {
                vec![0u8; row_bytes]
            };
            let contig = if row_map.is_identity() {
                gguf.read_tensor_rows_bytes(name, row_offset + r0, r_cnt)?
            } else {
                Vec::new()
            };
            let mut row_src = vec![0.0f32; cols];
            let mut row_mapped = if col_map == ColMap::Identity {
                Vec::new()
            } else {
                vec![0.0f32; cols]
            };
            for r in 0..r_cnt {
                let raw_row = if row_map.is_identity() {
                    &contig[r * row_bytes..(r + 1) * row_bytes]
                } else {
                    let src_r = row_offset + row_map.src_row(r0 + r);
                    gguf.read_tensor_rows_into(name, src_r, 1, &mut single_raw)?;
                    single_raw.as_slice()
                };
                dequantize_ggml_row_to_f32(ggml_type, raw_row, cols, &mut row_src, name)?;
                let vals = if col_map == ColMap::Identity {
                    row_src.as_slice()
                } else {
                    col_map.map_f32_row(&row_src, &mut row_mapped);
                    row_mapped.as_slice()
                };
                let dst_r = &mut dst_chunk[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                for (&v, slot) in vals.iter().zip(dst_r.as_chunks_mut::<2>().0) {
                    *slot = f32_to_f16_bits(v).to_le_bytes();
                }
            }
            Ok(())
        })?;
    Ok((cols, out))
}

/// Streams any supported whole GGUF tensor into packed IEEE-754 FP16 little-endian bytes using
/// `< 4 MiB` bounded tile chunks (ideal for host `token_embd.weight` without peak RAM spikes).
pub fn stream_gguf_tensor_to_f16_bytes(
    gguf: &GgufLoader,
    name: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    let info = gguf.tensor_info(name)?;
    let shape: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
    let (_, bytes) = stream_gguf_slice_to_f16_bytes(
        gguf,
        name,
        (0, info.total_rows),
        info.total_rows,
        (RowMap::Identity, ColMap::Identity),
    )?;
    Ok((shape, bytes))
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
pub(super) fn pack_planar16_nibbles_to_u32x4(qs16: &[u8]) -> [u32; 4] {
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

/// Axis 4: target quantized tile layout packer composed orthogonally with [`RowMap`] and [`ColMap`].
pub trait TilePacker: Copy + Sync {
    /// Output rows grouped into one packed N-tile (`16`).
    const TILE_N: usize;

    /// Validates `(rows, cols, pad_n, pad_k)` and allocates `(qw, sc, qw_per_tile, sc_per_tile)`.
    fn prepare(
        self,
        rows: usize,
        cols: usize,
        pad_n: usize,
        pad_k: usize,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u16>, usize, usize), HfError>;

    /// Returns `true` when `ggml_type` can bypass `f32` dequantization via [`Self::try_pack_raw_row`].
    fn supports_raw_row(self, _ggml_type: GgmlType, _cols: usize, _pad_k: usize) -> bool {
        false
    }

    /// Optional zero-float passthrough packing directly from raw GGML row bytes.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path raw row tile-packing hook avoiding extra wrapper allocation"
    )]
    fn try_pack_raw_row(
        self,
        _ggml_type: GgmlType,
        _raw_row: &[u8],
        _col_map: ColMap,
        _cols: usize,
        _qw_tile: &mut [u32],
        _sc_tile: &mut [u16],
        _lane: usize,
    ) -> bool {
        false
    }

    /// Quantizes and packs one mapped `f32` row (`len == pad_k`) into `(qw_tile, sc_tile)` at `lane`.
    fn pack_f32_row(
        self,
        f32_row: &[f32],
        pad_k: usize,
        qw: &mut [u32],
        sc: &mut [u16],
        lane: usize,
    );

    /// Interleaves separate gate and up tiles (`[inter, cols]`) into one MoE gate/up expert matrix.
    fn interleave_gate_up(
        self,
        g: (&[u32], &[u16]),
        u: (&[u32], &[u16]),
        inter: usize,
        cols: usize,
    ) -> Result<(Vec<u32>, Vec<u16>), HfError>;

    /// Wraps packed `(qw, sc)` into a [`PackedLinear`].
    fn into_packed_linear(
        self,
        pad_n: usize,
        pad_k: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedLinear;

    /// Wraps concatenated multi-expert `(qw, sc)` into a [`PackedExpertBank`].
    fn into_expert_bank(
        self,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedExpertBank;
}

/// Target packer for tiled symmetric `Q8_0` group-128 (`8.125 bpw`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Q8G128Packer;

impl TilePacker for Q8G128Packer {
    const TILE_N: usize = Q8G128Spec::TILE_N;

    fn prepare(
        self,
        rows: usize,
        cols: usize,
        pad_n: usize,
        pad_k: usize,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u16>, usize, usize), HfError> {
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
        Ok((
            vec![0u32; Q8G128Spec::qweight_u32_count(pad_n, pad_k)],
            vec![0u16; Q8G128Spec::scale_f16_count(pad_n, pad_k)],
            num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N,
            num_kg * Q8G128Spec::TILE_N,
        ))
    }

    fn pack_f32_row(
        self,
        f32_row: &[f32],
        pad_k: usize,
        qw: &mut [u32],
        sc: &mut [u16],
        lane: usize,
    ) {
        for kg in 0..(pad_k / Q8G128Spec::GROUP_SIZE) {
            let g0 = kg * Q8G128Spec::GROUP_SIZE;
            quantize_q8_group_into_tile(
                &f32_row[g0..g0 + Q8G128Spec::GROUP_SIZE],
                qw,
                sc,
                kg,
                lane,
            );
        }
    }

    fn interleave_gate_up(
        self,
        _: (&[u32], &[u16]),
        _: (&[u32], &[u16]),
        _: usize,
        _: usize,
    ) -> Result<(Vec<u32>, Vec<u16>), HfError> {
        Err(HfError::UnsupportedDtype(
            "Q8_0 does not support interleaved MoE expert packing".into(),
        ))
    }

    fn into_packed_linear(
        self,
        pad_n: usize,
        pad_k: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedLinear {
        PackedLinear::Q8 {
            rows: pad_n,
            cols: pad_k,
            qw,
            sc,
        }
    }

    fn into_expert_bank(
        self,
        _: usize,
        _: usize,
        _: usize,
        _: Vec<u32>,
        _: Vec<u16>,
    ) -> PackedExpertBank {
        unreachable!("Q8G128Packer is never used for MoE experts")
    }
}

/// Target packer for tiled asymmetric `W4A16_G32_ASYM` (`5.00 bpw`, lossless for `Q4_0`/`Q4_1`/`Q4_K`).
#[derive(Debug, Clone, Copy, Default)]
pub struct W4G32AsymPacker;

impl TilePacker for W4G32AsymPacker {
    const TILE_N: usize = W4A16G32AsymSpec::TILE_N;

    fn prepare(
        self,
        rows: usize,
        cols: usize,
        pad_n: usize,
        pad_k: usize,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u16>, usize, usize), HfError> {
        validate_w4a16_g32_asym_shape(pad_n, cols)?;
        if pad_n < rows || pad_k != cols {
            return Err(HfError::InvalidShape(format!(
                "invalid W4A16_G32_ASYM dims ({pad_n}, {pad_k}) for `{name}` ({rows}, {cols})"
            )));
        }
        Ok((
            vec![0u32; W4A16G32AsymSpec::qweight_u32_count(pad_n, pad_k)],
            vec![0u16; W4A16G32AsymSpec::scale_min_f16_count(pad_n, pad_k)],
            W4A16G32AsymSpec::qweight_tile_u32_stride(pad_k),
            W4A16G32AsymSpec::scale_min_tile_f16_stride(pad_k),
        ))
    }

    fn supports_raw_row(self, ggml_type: GgmlType, cols: usize, pad_k: usize) -> bool {
        pad_k == cols && matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_K)
    }

    fn try_pack_raw_row(
        self,
        ggml_type: GgmlType,
        raw_row: &[u8],
        col_map: ColMap,
        cols: usize,
        qw: &mut [u32],
        sc: &mut [u16],
        lane: usize,
    ) -> bool {
        if !matches!(ggml_type, GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_K) {
            return false;
        }
        for dst_kg in 0..W4A16G32AsymSpec::active_k_groups(cols) {
            let Some((d_h, m_h, words)) =
                extract_lossless_q4_group32(ggml_type, raw_row, col_map.src_g32(dst_kg))
            else {
                return false;
            };
            pack_w4a16_g32_asym_words_into_tile(words, d_h, m_h, qw, sc, dst_kg, lane);
        }
        true
    }

    fn pack_f32_row(
        self,
        f32_row: &[f32],
        pad_k: usize,
        qw: &mut [u32],
        sc: &mut [u16],
        lane: usize,
    ) {
        for kg in 0..W4A16G32AsymSpec::active_k_groups(pad_k) {
            quantize_w4a16_g32_asym_group_into_tile(
                &f32_row[kg * 32..(kg + 1) * 32],
                qw,
                sc,
                kg,
                lane,
            );
        }
    }

    fn interleave_gate_up(
        self,
        (g_qw, g_sc): (&[u32], &[u16]),
        (u_qw, u_sc): (&[u32], &[u16]),
        inter: usize,
        cols: usize,
    ) -> Result<(Vec<u32>, Vec<u16>), HfError> {
        Ok(interleave_w4a16_g32_asym_gate_up(
            g_qw, g_sc, u_qw, u_sc, inter, cols,
        )?)
    }

    fn into_packed_linear(
        self,
        pad_n: usize,
        pad_k: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedLinear {
        PackedLinear::W4a16G32Asym {
            rows: pad_n,
            cols: pad_k,
            qw,
            sc,
        }
    }

    fn into_expert_bank(
        self,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedExpertBank {
        PackedExpertBank::W4a16G32Asym {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        }
    }
}

/// Target packer for canonical 2+1 split-plane `W3A16_G64` (`3.250 bpw`, 15-pt MSE clip grid).
#[derive(Debug, Clone, Copy, Default)]
pub struct W3G64Packer;

impl TilePacker for W3G64Packer {
    const TILE_N: usize = W3A16G64Spec::TILE_N;

    fn prepare(
        self,
        rows: usize,
        cols: usize,
        pad_n: usize,
        pad_k: usize,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u16>, usize, usize), HfError> {
        validate_w3a16_shape(pad_n, cols)?;
        if pad_n < rows || pad_k != cols {
            return Err(HfError::InvalidShape(format!(
                "invalid W3A16_G64 dims ({pad_n}, {pad_k}) for `{name}` ({rows}, {cols})"
            )));
        }
        let num_kg = pad_k / W3A16G64Spec::GROUP_SIZE;
        Ok((
            vec![0u32; W3A16G64Spec::qweights_u32_count(pad_n, pad_k)],
            vec![0u16; W3A16G64Spec::scales_f16_count(pad_n, pad_k)],
            num_kg * W3A16G64Spec::U32_PER_TILE_GROUP,
            num_kg * W3A16G64Spec::TILE_N,
        ))
    }

    fn pack_f32_row(
        self,
        f32_row: &[f32],
        pad_k: usize,
        qw: &mut [u32],
        sc: &mut [u16],
        lane: usize,
    ) {
        for kg in 0..(pad_k / W3A16G64Spec::GROUP_SIZE) {
            let g0 = kg * W3A16G64Spec::GROUP_SIZE;
            quantize_w3a16_group_into_tile(
                &f32_row[g0..g0 + W3A16G64Spec::GROUP_SIZE],
                qw,
                sc,
                kg,
                lane,
                &W3_MSE15_CLIP_GRID,
            );
        }
    }

    fn interleave_gate_up(
        self,
        (g_qw, g_sc): (&[u32], &[u16]),
        (u_qw, u_sc): (&[u32], &[u16]),
        inter: usize,
        cols: usize,
    ) -> Result<(Vec<u32>, Vec<u16>), HfError> {
        interleave_w3a16_gate_up(g_qw, g_sc, u_qw, u_sc, inter, cols)
    }

    fn into_packed_linear(self, _: usize, _: usize, _: Vec<u32>, _: Vec<u16>) -> PackedLinear {
        unreachable!("W3G64Packer is used for MoE experts, not dense PackedLinear")
    }

    fn into_expert_bank(
        self,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
        qw: Vec<u32>,
        sc: Vec<u16>,
    ) -> PackedExpertBank {
        PackedExpertBank::W3a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        }
    }
}

/// Zero-float pure bit-level `TILE_N = 16` streaming repack of GGUF `Q6_K` or `Q5_K` slices
/// (supporting both [`RowMap::Identity`] and [`RowMap::Rope`], zero FP32 intermediates).
pub fn stream_gguf_raw_kquant_linear(
    gguf: &GgufLoader,
    name: &str,
    (row_offset, rows): (usize, usize),
    pad_n: usize,
    row_map: RowMap,
    is_q6_k: bool,
) -> Result<PackedLinear, HfError> {
    let info = gguf.tensor_info(name)?;
    let expected_type = if is_q6_k {
        GgmlType::Q6_K
    } else {
        GgmlType::Q5_K
    };
    if info.ggml_type != expected_type {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let cols = info.cols;
    if row_offset.saturating_add(rows) > info.total_rows || pad_n < rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF `{name}` slice [{row_offset}..{}) / pad_n={pad_n} invalid for total_rows={}",
            row_offset + rows,
            info.total_rows
        )));
    }
    if is_q6_k {
        validate_q6_k_shape(pad_n, cols)?;
    } else {
        validate_q5_k_shape(pad_n, cols)?;
    }
    let num_groups = cols / 256;
    let blk_bytes = if is_q6_k {
        Q6KSpec::GGUF_BLOCK_BYTES
    } else {
        Q5KSpec::GGUF_BLOCK_BYTES
    };
    let qw_per_tile = num_groups
        * if is_q6_k {
            Q6KSpec::U32_PER_TILE_GROUP
        } else {
            Q5KSpec::U32_PER_TILE_GROUP
        };
    let sc_per_tile = num_groups
        * if is_q6_k {
            Q6KSpec::SCALE_U8_PER_TILE_GROUP
        } else {
            Q5KSpec::SCALE_U8_PER_TILE_GROUP
        };
    let mut qw = vec![0u32; (pad_n / 16) * qw_per_tile];
    let mut sc = vec![0u8; (pad_n / 16) * sc_per_tile];
    let row_bytes = info.row_bytes;

    qw.par_chunks_exact_mut(qw_per_tile)
        .zip(sc.par_chunks_exact_mut(sc_per_tile))
        .enumerate()
        .try_for_each(|(nt, (qw_tile, sc_tile))| -> Result<(), HfError> {
            let tile_row0 = nt * 16;
            if tile_row0 >= rows {
                return Ok(());
            }
            let valid = (rows - tile_row0).min(16);
            let mut single_raw = if row_map.is_identity() {
                Vec::new()
            } else {
                vec![0u8; row_bytes]
            };
            let contig = if row_map.is_identity() {
                gguf.read_tensor_rows_bytes(name, row_offset + tile_row0, valid)?
            } else {
                Vec::new()
            };
            for lane in 0..valid {
                let raw_row: &[u8] = if row_map.is_identity() {
                    &contig[lane * row_bytes..(lane + 1) * row_bytes]
                } else {
                    let src_row = row_offset + row_map.src_row(tile_row0 + lane);
                    gguf.read_tensor_rows_into(name, src_row, 1, &mut single_raw)?;
                    &single_raw
                };
                for (kg, blk) in raw_row.chunks_exact(blk_bytes).enumerate() {
                    if is_q6_k {
                        pack_q6_k_block_into_tile(blk, qw_tile, sc_tile, kg, lane);
                    } else {
                        pack_q5_k_block_into_tile(blk, qw_tile, sc_tile, kg, lane);
                    }
                }
            }
            Ok(())
        })?;

    Ok(if is_q6_k {
        PackedLinear::Q6k {
            rows: pad_n,
            cols,
            qw,
            sc,
        }
    } else {
        PackedLinear::Q5k {
            rows: pad_n,
            cols,
            qw,
            sc,
        }
    })
}

/// Unified 4-axis streaming tile engine (`< 4 MiB` per-worker scratch) composing any
/// `GgmlType` x [`RowMap`] x [`ColMap`] x [`TilePacker`].
pub fn stream_gguf_tiles<P: TilePacker>(
    gguf: &GgufLoader,
    name: &str,
    (row_offset, rows): (usize, usize),
    (pad_n, pad_k_opt): (usize, Option<usize>),
    (row_map, col_map): (RowMap, ColMap),
    packer: P,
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
    let pad_k = pad_k_opt.unwrap_or(cols);
    if row_offset.saturating_add(rows) > info.total_rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF tensor `{name}` slice [{row_offset}..{}) exceeds total_rows={}",
            row_offset + rows,
            info.total_rows
        )));
    }
    col_map.validate(cols, name)?;
    let (mut qw, mut sc, qw_per_tile, sc_per_tile) =
        packer.prepare(rows, cols, pad_n, pad_k, name)?;
    let (row_bytes, ggml_type) = (info.row_bytes, info.ggml_type);
    let use_raw = packer.supports_raw_row(ggml_type, cols, pad_k);

    let fill_tile =
        |(nt, (qw_tile, sc_tile)): (usize, (&mut [u32], &mut [u16]))| -> Result<(), HfError> {
            let tile_row0 = nt * P::TILE_N;
            if tile_row0 >= rows {
                return Ok(());
            }
            let valid = (rows - tile_row0).min(P::TILE_N);
            let mut single_raw = if row_map.is_identity() {
                Vec::new()
            } else {
                vec![0u8; row_bytes]
            };
            let contig = if row_map.is_identity() {
                gguf.read_tensor_rows_bytes(name, row_offset + tile_row0, valid)?
            } else {
                Vec::new()
            };
            let mut f32_src = if use_raw {
                Vec::new()
            } else {
                vec![0.0f32; cols]
            };
            let mut f32_dst = if use_raw || (col_map == ColMap::Identity && pad_k == cols) {
                Vec::new()
            } else {
                vec![0.0f32; pad_k]
            };

            for lane in 0..valid {
                let dst_r = tile_row0 + lane;
                let raw_row = if row_map.is_identity() {
                    &contig[lane * row_bytes..(lane + 1) * row_bytes]
                } else {
                    let src_r = row_offset + row_map.src_row(dst_r);
                    gguf.read_tensor_rows_into(name, src_r, 1, &mut single_raw)?;
                    single_raw.as_slice()
                };
                if use_raw
                    && packer
                        .try_pack_raw_row(ggml_type, raw_row, col_map, cols, qw_tile, sc_tile, lane)
                {
                    continue;
                }
                dequantize_ggml_row_to_f32(ggml_type, raw_row, cols, &mut f32_src, name)?;
                let pack_slice = if col_map == ColMap::Identity && pad_k == cols {
                    f32_src.as_slice()
                } else {
                    f32_dst[cols..].fill(0.0);
                    col_map.map_f32_row(&f32_src, &mut f32_dst[..cols]);
                    f32_dst.as_slice()
                };
                packer.pack_f32_row(pack_slice, pad_k, qw_tile, sc_tile, lane);
            }
            Ok(())
        };

    if parallel {
        qw.par_chunks_mut(qw_per_tile)
            .zip(sc.par_chunks_mut(sc_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    } else {
        qw.chunks_exact_mut(qw_per_tile)
            .zip(sc.chunks_exact_mut(sc_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    }
    Ok((qw, sc, pad_k))
}

/// Streams a 2D tensor slice into a [`PackedLinear`] using any [`TilePacker`].
pub fn stream_gguf_linear<P: TilePacker>(
    gguf: &GgufLoader,
    name: &str,
    slice: (usize, usize),
    padded: (usize, Option<usize>),
    maps: (RowMap, ColMap),
    packer: P,
) -> Result<PackedLinear, HfError> {
    let (qw, sc, pad_k) = stream_gguf_tiles(gguf, name, slice, padded, maps, packer, true)?;
    Ok(packer.into_packed_linear(padded.0, pad_k, qw, sc))
}

type PackedTilePair = (Vec<u32>, Vec<u16>);

fn pack_gguf_expert_gate_up<P: TilePacker>(
    gguf: &GgufLoader,
    gate_slice: (&str, usize),
    up_slice: (&str, usize),
    moe_inter: usize,
    hidden: usize,
    packer: P,
    err_ctx: &str,
) -> Result<PackedTilePair, HfError> {
    let maps = (RowMap::Identity, ColMap::Identity);
    let (g_qw, g_sc, g_k) = stream_gguf_tiles(
        gguf,
        gate_slice.0,
        (gate_slice.1, moe_inter),
        (moe_inter, None),
        maps,
        packer,
        false,
    )?;
    let (u_qw, u_sc, u_k) = stream_gguf_tiles(
        gguf,
        up_slice.0,
        (up_slice.1, moe_inter),
        (moe_inter, None),
        maps,
        packer,
        false,
    )?;
    if g_k != hidden || u_k != hidden {
        return Err(HfError::InvalidShape(format!(
            "{err_ctx} gate/up cols ({g_k}, {u_k}) != hidden={hidden}"
        )));
    }
    packer.interleave_gate_up((&g_qw, &g_sc), (&u_qw, &u_sc), moe_inter, hidden)
}

/// Unified MoE routed-expert streamer for stacked 3D `ffn_{gate,up,down}_exps`, stacked fused
/// `ffn_gate_up_exps`, and split 2D `ffn_{gate,up,down}.{e}` layouts using any [`TilePacker`].
pub fn stream_gguf_moe_experts<P: TilePacker>(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    packer: P,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let dn_exps = format!("{pfx}.ffn_down_exps.weight");

    let gu_parts = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
        par_collect_experts(num_experts, |e| {
            pack_gguf_expert_gate_up(
                gguf,
                (&gate_exps, e * moe_inter),
                (&up_exps, e * moe_inter),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer}"),
            )
        })?
    } else if gguf.has_tensor(&gu_exps) {
        par_collect_experts(num_experts, |e| {
            let base = e * 2 * moe_inter;
            pack_gguf_expert_gate_up(
                gguf,
                (&gu_exps, base),
                (&gu_exps, base + moe_inter),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer}"),
            )
        })?
    } else {
        par_collect_experts(num_experts, |e| {
            let gk = format!("{pfx}.ffn_gate.{e}.weight");
            let uk = format!("{pfx}.ffn_up.{e}.weight");
            pack_gguf_expert_gate_up(
                gguf,
                (&gk, 0),
                (&uk, 0),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer} expert {e}"),
            )
        })?
    };

    let maps = (RowMap::Identity, ColMap::Identity);
    let dn_stacked = gguf.has_tensor(&dn_exps);
    let dn_parts = par_collect_experts(num_experts, |e| {
        let (key, row_off) = if dn_stacked {
            (dn_exps.clone(), e * hidden)
        } else {
            (format!("{pfx}.ffn_down.{e}.weight"), 0)
        };
        let (qw, sc, k) = stream_gguf_tiles(
            gguf,
            &key,
            (row_off, hidden),
            (hidden, None),
            maps,
            packer,
            false,
        )?;
        if k != moe_inter {
            return Err(HfError::InvalidShape(format!(
                "MoE layer {layer} expert {e} down cols {k} != moe_inter={moe_inter}"
            )));
        }
        Ok((qw, sc))
    })?;

    let (gu_qw, gu_sc) = concat_u32_and(gu_parts);
    let (dn_qw, dn_sc) = concat_u32_and(dn_parts);
    Ok((
        packer.into_expert_bank(num_experts, 2 * moe_inter, hidden, gu_qw, gu_sc),
        packer.into_expert_bank(num_experts, hidden, moe_inter, dn_qw, dn_sc),
    ))
}
