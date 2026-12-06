//! Asymmetric per-group-32 4-bit KV cache quantization (`KV_Q4_G32`) and mode sizing.
//!
//! Layout for `head_dim = 128`:
//! - 4 groups of 32 elements: `g0 = [0..32]`, `g1 = [32..64]`, `g2 = [64..96]`, `g3 = [96..128]`.
//! - Planar low/high nibble packing in 64 bytes:
//!   `byte[i] = (u[i] & 0x0F) | ((u[i + 64] & 0x0F) << 4)`.
//! - 8 IEEE-754 `f16` scale/zero values (16 bytes): `scales[0..4]`, `zeros[4..8]`.
//! - Dequantization: `x_hat[g*32 + j] = u[g*32 + j] * s_g + z_g`, `u in [0..15]`.

use std::str::FromStr;

use crate::quant::{f16_bits_to_f32, f32_to_f16_bits};
use crate::CoreError;

/// KV cache quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KvQuantMode {
    /// Per-head symmetric `i8[128]` + 1 `f16` scale (`130 B/head-tok`).
    Q8_0 = 0,
    /// Per-group-32 asymmetric `u4[128]` (64B planar lo/hi) + 4 `f16` scales + 4 `f16` zeros (`80 B/head-tok`).
    Q4_0 = 1,
}

impl KvQuantMode {
    /// Canonical CLI name (`"q8"` or `"q4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8",
            Self::Q4_0 => "q4",
        }
    }
}

impl std::fmt::Display for KvQuantMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvQuantMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4" | "q4_0" | "q4_1" => Ok(Self::Q4_0),
            _ => Err(CoreError::InvalidKvQuantMode(s.to_owned())),
        }
    }
}

/// Layout constants and byte-size calculations for `KV_Q4_G32` and `KV_Q8_0`.
pub struct KvQ4G32Spec;

impl KvQ4G32Spec {
    /// Head dimension (`128`).
    pub const HEAD_DIM: usize = 128;
    /// Elements per asymmetric group (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Groups per head (`4`).
    pub const NUM_GROUPS: usize = Self::HEAD_DIM / Self::GROUP_SIZE;
    /// Packed nibble bytes per head-token (`64`).
    pub const DATA_BYTES_PER_HEAD_TOKEN: usize = Self::HEAD_DIM / 2;
    /// FP16 scale+zero half-words per head-token (`8`).
    pub const SCALE_HALVES_PER_HEAD_TOKEN: usize = Self::NUM_GROUPS * 2;

    /// Quantized payload bytes per head-token for `mode` and `head_dim`.
    #[must_use]
    pub const fn data_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        match mode {
            KvQuantMode::Q4_0 => head_dim / 2,
            KvQuantMode::Q8_0 => head_dim,
        }
    }

    /// Number of FP16 scale/zero half-words per head-token.
    #[must_use]
    pub const fn scale_halves_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        match mode {
            KvQuantMode::Q4_0 => (head_dim / Self::GROUP_SIZE) * 2,
            KvQuantMode::Q8_0 => 1,
        }
    }

    /// Total bytes per head-token including quantized data and FP16 scales/zeros.
    #[must_use]
    pub const fn bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::data_bytes_per_head_token(mode, head_dim)
            + Self::scale_halves_per_head_token(mode, head_dim) * core::mem::size_of::<u16>()
    }
}

/// Quantizes and packs a 128-element head vector into `KV_Q4_G32` planar nibbles and FP16 scales/zeros.
///
/// Matches the ESIMD Q4 KV write kernel bit-for-bit.
///
/// # Example
///
/// ```
/// use xedeek_core::quant::kv_q4::{dequantize_unpack_kv_q4_g32, quantize_pack_kv_q4_g32};
///
/// let src = [-3.25f32; 128];
/// let mut packed = [0u8; 64];
/// let mut sz = [0u16; 8];
/// let mut dst = [0.0f32; 128];
/// quantize_pack_kv_q4_g32(&src, &mut packed, &mut sz);
/// dequantize_unpack_kv_q4_g32(&packed, &sz, &mut dst);
/// assert_eq!(dst, src);
/// ```
pub fn quantize_pack_kv_q4_g32(
    src: &[f32; 128],
    dst_bytes: &mut [u8; 64],
    dst_scales_zeros_f16: &mut [u16; 8],
) {
    let mut u = [0u8; 128];
    for g in 0..KvQ4G32Spec::NUM_GROUPS {
        let base = g * KvQ4G32Spec::GROUP_SIZE;
        let grp = &src[base..base + KvQ4G32Spec::GROUP_SIZE];
        let mut mn = grp[0];
        let mut mx = grp[0];
        for &v in &grp[1..] {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let z_h = f32_to_f16_bits(mn);
        let z_f = f16_bits_to_f32(z_h);
        let range = mx - z_f;
        let s_h = f32_to_f16_bits(if range > 0.0 { range / 15.0 } else { 0.0 });
        let s_f = f16_bits_to_f32(s_h);
        let inv_s = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };

        dst_scales_zeros_f16[g] = s_h;
        dst_scales_zeros_f16[4 + g] = z_h;

        for (j, &v) in grp.iter().enumerate() {
            let qf = ((v - z_f) * inv_s).round_ties_even();
            let qi = (qf as i32).clamp(0, 15);
            u[base + j] = qi as u8;
        }
    }
    for i in 0..64 {
        dst_bytes[i] = (u[i] & 0x0F) | ((u[i + 64] & 0x0F) << 4);
    }
}

/// Unpacks and dequantizes `KV_Q4_G32` planar nibbles and FP16 scales/zeros back to 128 floats.
pub fn dequantize_unpack_kv_q4_g32(
    src_bytes: &[u8; 64],
    src_scales_zeros_f16: &[u16; 8],
    dst: &mut [f32; 128],
) {
    let mut s = [0.0f32; 4];
    let mut z = [0.0f32; 4];
    for g in 0..4 {
        s[g] = f16_bits_to_f32(src_scales_zeros_f16[g]);
        z[g] = f16_bits_to_f32(src_scales_zeros_f16[4 + g]);
    }
    for (i, &b) in src_bytes.iter().enumerate() {
        let lo = b & 0x0F;
        let hi = b >> 4;
        let g_lo = i >> 5;
        let g_hi = 2 + (i >> 5);
        dst[i] = f32::from(lo) * s[g_lo] + z[g_lo];
        dst[i + 64] = f32::from(hi) * s[g_hi] + z[g_hi];
    }
}
