//! Rotary Positional Embedding (`RoPE`), `YaRN`, and Llama-3.1 smooth wavelength frequency/cos/sin table generation.

use core::ops::Deref;

use serde::{Deserialize, Serialize};

use crate::quant::f32_to_f16_bits;
use crate::CoreError;

/// Maximum supported per-dimension RoPE frequency factor length (`rot_dim / 2 <= 128`, covering `rot_dim <= 256`).
pub const MAX_ROPE_FREQ_LEN: usize = 128;

/// Validated pre-baked per-dimension RoPE wavelength divisors (`rope_freqs.weight` in GGUF
/// checkpoints, where `inv_freq[i] = base_inv_freq[i] / factors[i]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeFreqs {
    factors: [f32; MAX_ROPE_FREQ_LEN],
    len: usize,
}

impl RopeFreqs {
    /// Validates and constructs [`RopeFreqs`] from `factors` for `rot_dim` (`len == rot_dim / 2`,
    /// `rot_dim` positive even `<= 256`, all values finite and `> 0.0`).
    pub fn new(factors: &[f32], rot_dim: usize) -> Result<Self, CoreError> {
        let half = rot_dim / 2;
        if rot_dim == 0
            || !rot_dim.is_multiple_of(2)
            || half > MAX_ROPE_FREQ_LEN
            || factors.len() != half
            || !factors.iter().all(|&v| v.is_finite() && v > 0.0)
        {
            return Err(CoreError::InvalidConfig(
                "Invalid RopeFreqs (requires even rot_dim in 2..=256, len == rot_dim / 2, and finite factors > 0)",
            ));
        }
        let mut buf = [1.0f32; MAX_ROPE_FREQ_LEN];
        buf[..half].copy_from_slice(factors);
        Ok(Self {
            factors: buf,
            len: half,
        })
    }

    /// Borrows the active `rot_dim / 2` divisor slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.factors[..self.len]
    }

    /// Returns `true` when this [`RopeFreqs`] matches `rot_dim` with finite positive divisors.
    #[must_use]
    pub fn is_valid_for_rot_dim(&self, rot_dim: usize) -> bool {
        rot_dim > 0
            && rot_dim.is_multiple_of(2)
            && self.len <= MAX_ROPE_FREQ_LEN
            && self.len == rot_dim / 2
            && self.as_slice().iter().all(|&v| v.is_finite() && v > 0.0)
    }
}

impl Deref for RopeFreqs {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Computes YaRN attention concentration scale `0.1 * mscale * ln(scale) + 1.0` when `scale > 1.0`.
#[must_use]
pub fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// Optional `YaRN` long-context RoPE scaling parameters (e.g. `openai/gpt-oss-20b`, `DeepSeek-V3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeYarnParams {
    /// Context extension scale factor (`factor > 1.0`, e.g. `32.0` or `40.0`).
    pub factor: f32,
    /// Pre-extension context window (`original_max_position_embeddings`, e.g. `4096`).
    pub original_max_pos: u32,
    /// High-frequency correction boundary (`beta_fast`, default `32.0`).
    pub beta_fast: f32,
    /// Low-frequency correction boundary (`beta_slow`, default `1.0`).
    pub beta_slow: f32,
    /// Whether to floor/ceil correction dim bounds (`truncate`, `false` for `gpt-oss-20b`).
    pub truncate: bool,
    /// Numerator attention scale exponent (`mscale`, default `1.0`).
    pub mscale: f32,
    /// Full-dimension softmax scale exponent (`mscale_all_dim`, `1.0` for `DeepSeek-V3`, `0.0` for `gpt-oss`).
    pub mscale_all_dim: f32,
}

impl Default for RopeYarnParams {
    fn default() -> Self {
        Self {
            factor: 1.0,
            original_max_pos: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        }
    }
}

impl RopeYarnParams {
    /// Returns `true` when YaRN scaling is active (`factor > 1.0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.factor > 1.0
    }

    /// Computes YaRN cos/sin table concentration factor (`mscale / mscale_all_dim` when `mscale_all_dim > 0`).
    #[must_use]
    pub fn attention_factor(&self) -> f64 {
        let f = f64::from(self.factor);
        if f <= 1.0 {
            return 1.0;
        }
        let num = yarn_get_mscale(f, f64::from(self.mscale));
        if self.mscale_all_dim > 0.0 {
            num / yarn_get_mscale(f, f64::from(self.mscale_all_dim))
        } else {
            num
        }
    }

    /// Computes DeepSeek-V3 MLA softmax-scale multiplier (`yarn_get_mscale(factor, mscale_all_dim)^2`).
    #[must_use]
    pub fn softmax_scale_multiplier(&self) -> f64 {
        if !self.is_active() || self.mscale_all_dim <= 0.0 {
            return 1.0;
        }
        let m = yarn_get_mscale(f64::from(self.factor), f64::from(self.mscale_all_dim));
        m * m
    }
}

/// Optional Llama-3.1 / Llama-3.2 / Llama-3.3 smooth wavelength RoPE scaling parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RopeLlama3Params {
    /// Context extension scale factor (`factor > 1.0`, e.g. `8.0` or `32.0`).
    pub factor: f32,
    /// Low-frequency wavelength divisor (`low_freq_factor`, e.g. `1.0`).
    pub low_freq_factor: f32,
    /// High-frequency wavelength divisor (`high_freq_factor`, e.g. `4.0`).
    pub high_freq_factor: f32,
    /// Pre-extension context window (`original_max_position_embeddings`, e.g. `8192`).
    pub original_max_position_embeddings: usize,
}

impl Default for RopeLlama3Params {
    fn default() -> Self {
        Self {
            factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        }
    }
}

impl RopeLlama3Params {
    /// Returns `true` when Llama-3.1 wavelength scaling is active (`factor > 1.0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.factor > 1.0
    }
}

fn yarn_correction_range(rot_dim: usize, base: f64, y: RopeYarnParams) -> (f64, f64) {
    let dim_f = rot_dim as f64;
    let orig_max = f64::from(y.original_max_pos.max(1));
    let two_pi = 2.0 * core::f64::consts::PI;
    let find_dim = |num_rot: f64| -> f64 {
        (dim_f * (orig_max / (num_rot * two_pi)).ln()) / (2.0 * base.ln())
    };
    let mut low = find_dim(f64::from(y.beta_fast));
    let mut high = find_dim(f64::from(y.beta_slow));
    if y.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min((rot_dim.saturating_sub(1)) as f64);
    if (low - high).abs() < f64::EPSILON {
        high += 0.001;
    }
    (low, high)
}

fn base_rope_inv_freq(rot_dim: usize, base: f64) -> Vec<f64> {
    let half = rot_dim / 2;
    let dim_f = rot_dim as f64;
    (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / dim_f))
        .collect()
}

fn yarn_blend_inv_freq(base_inv: Vec<f64>, factor: f64, low: f64, high: f64) -> Vec<f64> {
    base_inv
        .into_iter()
        .enumerate()
        .map(|(i, extrap)| {
            let interp = extrap / factor;
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            interp * (1.0 - extrap_factor) + extrap * extrap_factor
        })
        .collect()
}

fn llama3_scale_inv_freq(base_inv: Vec<f64>, p: RopeLlama3Params) -> Vec<f64> {
    let factor = f64::from(p.factor);
    let low_factor = f64::from(p.low_freq_factor).max(f64::EPSILON);
    let high_factor = f64::from(p.high_freq_factor).max(low_factor);
    let old_ctx = (p.original_max_position_embeddings.max(1)) as f64;
    let low_wavelen = old_ctx / low_factor;
    let high_wavelen = old_ctx / high_factor;
    let two_pi = 2.0 * core::f64::consts::PI;
    let span = high_factor - low_factor;

    base_inv
        .into_iter()
        .map(|inv_freq| {
            let wavelen = two_pi / inv_freq;
            if wavelen < high_wavelen {
                inv_freq
            } else if wavelen > low_wavelen || span <= f64::EPSILON {
                inv_freq / factor
            } else {
                let smooth = ((old_ctx / wavelen - low_factor) / span).clamp(0.0, 1.0);
                (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
            }
        })
        .collect()
}

/// Computes `(inv_freq, attention_factor)` for standard, `YaRN`, Llama-3.1, or pre-baked
/// `rope_freqs` (`inv_freq[i] = base_inv_freq[i] / rope_freqs[i]`) RoPE.
pub fn compute_rope_inv_freq_with_freqs(
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
    rope_freqs: Option<&[f32]>,
) -> Result<(Vec<f64>, f64), CoreError> {
    let half = rot_dim / 2;
    if let Some(freqs) = rope_freqs {
        if rot_dim == 0
            || !rot_dim.is_multiple_of(2)
            || freqs.len() != half
            || !freqs.iter().all(|&v| v.is_finite() && v > 0.0)
        {
            return Err(CoreError::InvalidConfig(
                "Invalid rope_freqs (requires even rot_dim > 0, len == rot_dim / 2, and finite factors > 0)",
            ));
        }
    }
    if rope_theta == 0.0 {
        // NoPE (No Positional Embedding, e.g. Nemotron-H attention): cos=1.0, sin=0.0 identity.
        return Ok((vec![0.0; half], 1.0));
    }
    let base = f64::from(rope_theta);
    let mut base_inv = base_rope_inv_freq(rot_dim, base);
    if let Some(freqs) = rope_freqs {
        for (inv, &f) in base_inv.iter_mut().zip(freqs) {
            *inv /= f64::from(f);
        }
        if let Some(y) = yarn.filter(RopeYarnParams::is_active) {
            let (low, high) = yarn_correction_range(rot_dim, base, y);
            let inv_freq = yarn_blend_inv_freq(base_inv, f64::from(y.factor), low, high);
            return Ok((inv_freq, y.attention_factor()));
        }
        return Ok((base_inv, 1.0));
    }
    if let Some(y) = yarn.filter(RopeYarnParams::is_active) {
        let (low, high) = yarn_correction_range(rot_dim, base, y);
        let inv_freq = yarn_blend_inv_freq(base_inv, f64::from(y.factor), low, high);
        return Ok((inv_freq, y.attention_factor()));
    }
    if let Some(l3) = llama3.filter(RopeLlama3Params::is_active) {
        return Ok((llama3_scale_inv_freq(base_inv, l3), 1.0));
    }
    Ok((base_inv, 1.0))
}

/// Computes `(inv_freq, attention_factor)` for standard, `YaRN`, or Llama-3.1-scaled RoPE.
#[must_use]
pub fn compute_rope_inv_freq_scaled(
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
) -> (Vec<f64>, f64) {
    compute_rope_inv_freq_with_freqs(rot_dim, rope_theta, yarn, llama3, None)
        .expect("None rope_freqs cannot fail validation")
}

/// Computes `(inv_freq, attention_factor)` for standard or `YaRN`-scaled RoPE.
#[must_use]
pub fn compute_rope_inv_freq(
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<f64>, f64) {
    compute_rope_inv_freq_scaled(rot_dim, rope_theta, yarn, None)
}

fn build_rope_cos_sin_bytes(
    inv_freq: &[f64],
    mscale: f64,
    max_ctx: usize,
    elem_bytes: usize,
    mut push_elem: impl FnMut(&mut Vec<u8>, f32),
) -> (Vec<u8>, Vec<u8>) {
    let mut cos_b = Vec::with_capacity(max_ctx * inv_freq.len() * elem_bytes);
    let mut sin_b = Vec::with_capacity(max_ctx * inv_freq.len() * elem_bytes);
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &freq in inv_freq {
            let ang = p * freq;
            push_elem(&mut cos_b, (ang.cos() * mscale) as f32);
            push_elem(&mut sin_b, (ang.sin() * mscale) as f32);
        }
    }
    (cos_b, sin_b)
}

/// Builds precomputed FP32 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]` with optional
/// `YaRN`, Llama-3.1, or pre-baked `rope_freqs` divisors.
pub fn build_rope_cos_sin_f32_with_freqs(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
    rope_freqs: Option<&[f32]>,
) -> Result<(Vec<u8>, Vec<u8>), CoreError> {
    let (inv_freq, mscale) =
        compute_rope_inv_freq_with_freqs(rot_dim, rope_theta, yarn, llama3, rope_freqs)?;
    Ok(build_rope_cos_sin_bytes(
        &inv_freq,
        mscale,
        max_ctx,
        4,
        |buf, v| {
            buf.extend_from_slice(&v.to_le_bytes());
        },
    ))
}

/// Builds precomputed FP32 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]` with `YaRN` or Llama-3.1 scaling.
#[must_use]
pub fn build_rope_cos_sin_f32_scaled(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_f32_with_freqs(max_ctx, rot_dim, rope_theta, yarn, llama3, None)
        .expect("None rope_freqs cannot fail validation")
}

/// Builds precomputed FP32 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]`.
#[must_use]
pub fn build_rope_cos_sin_f32(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_f32_scaled(max_ctx, rot_dim, rope_theta, yarn, None)
}

/// Builds precomputed FP16 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]` with optional
/// `YaRN`, Llama-3.1, or pre-baked `rope_freqs` divisors.
pub fn build_rope_cos_sin_f16_with_freqs(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
    rope_freqs: Option<&[f32]>,
) -> Result<(Vec<u8>, Vec<u8>), CoreError> {
    let (inv_freq, mscale) =
        compute_rope_inv_freq_with_freqs(rot_dim, rope_theta, yarn, llama3, rope_freqs)?;
    Ok(build_rope_cos_sin_bytes(
        &inv_freq,
        mscale,
        max_ctx,
        2,
        |buf, v| {
            buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        },
    ))
}

/// Builds precomputed FP16 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]` with `YaRN` or Llama-3.1 scaling.
#[must_use]
pub fn build_rope_cos_sin_f16_scaled(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    llama3: Option<RopeLlama3Params>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_f16_with_freqs(max_ctx, rot_dim, rope_theta, yarn, llama3, None)
        .expect("None rope_freqs cannot fail validation")
}

/// Builds precomputed FP16 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]`.
#[must_use]
pub fn build_rope_cos_sin_f16(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_f16_scaled(max_ctx, rot_dim, rope_theta, yarn, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f16_bits_to_f32;

    #[test]
    fn gpt_oss_yarn_rope_matches_hf_parameters() {
        let yarn = RopeYarnParams {
            factor: 32.0,
            original_max_pos: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: false,
            ..RopeYarnParams::default()
        };
        let (inv_freq, mscale) = compute_rope_inv_freq(64, 150_000.0, Some(yarn));
        assert_eq!(inv_freq.len(), 32);
        // 0.1 * ln(32) + 1.0 = 1.34657359...
        assert!((mscale - 1.346_573_590_279_972_7).abs() < 1e-12);
        // High-frequency dim 0 stays purely extrapolated (inv_freq[0] == 1.0).
        assert!((inv_freq[0] - 1.0).abs() < 1e-12);
        // Low-frequency dim 31 is interpolated by factor 32.0.
        let expected_last = 1.0 / (32.0 * 150_000.0_f64.powf(62.0 / 64.0));
        assert!((inv_freq[31] - expected_last).abs() < 1e-12);

        // At pos=0, cos(0) * mscale == mscale and sin(0) * mscale == 0.0.
        let (cos_b, sin_b) = build_rope_cos_sin_f16(4, 64, 150_000.0, Some(yarn));
        assert_eq!(cos_b.len(), 4 * 32 * 2);
        assert_eq!(sin_b.len(), 4 * 32 * 2);
        let c0 = f16_bits_to_f32(u16::from_le_bytes([cos_b[0], cos_b[1]]));
        let s0 = f16_bits_to_f32(u16::from_le_bytes([sin_b[0], sin_b[1]]));
        assert!((c0 - mscale as f32).abs() < 2e-3);
        assert_eq!(s0, 0.0);
    }

    #[test]
    fn build_rope_cos_sin_f32_matches_standard_and_yarn_tables() {
        let read_f32 = |bytes: &[u8], idx: usize| -> f32 {
            let off = idx * 4;
            f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        // Standard RoPE (yarn = None).
        let theta = 10_000.0_f32;
        let (cos_b, sin_b) = build_rope_cos_sin_f32(4, 8, theta, None);
        assert_eq!(cos_b.len(), 4 * 4 * 4);
        assert_eq!(sin_b.len(), 4 * 4 * 4);
        assert_eq!(read_f32(&cos_b, 0), 1.0);
        assert_eq!(read_f32(&sin_b, 0), 0.0);
        // pos = 3, dim_idx = 2 => inv_freq = 1 / 10000^(4/8) = 0.01
        let ang = 3.0_f64 * (1.0 / 10_000.0_f64.powf(4.0 / 8.0));
        assert!((read_f32(&cos_b, 3 * 4 + 2) - (ang.cos() as f32)).abs() < 1e-6);
        assert!((read_f32(&sin_b, 3 * 4 + 2) - (ang.sin() as f32)).abs() < 1e-6);

        // YaRN-scaled RoPE (yarn = Some(...)).
        let yarn = RopeYarnParams {
            factor: 32.0,
            original_max_pos: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: false,
            ..RopeYarnParams::default()
        };
        let (inv_freq, mscale) = compute_rope_inv_freq(64, 150_000.0, Some(yarn));
        let (y_cos, y_sin) = build_rope_cos_sin_f32(3, 64, 150_000.0, Some(yarn));
        assert_eq!(y_cos.len(), 3 * 32 * 4);
        assert_eq!(y_sin.len(), 3 * 32 * 4);
        assert!((read_f32(&y_cos, 0) - (mscale as f32)).abs() < 1e-6);
        assert_eq!(read_f32(&y_sin, 0), 0.0);
        let pos2_d5 = 2.0_f64 * inv_freq[5];
        assert!((read_f32(&y_cos, 2 * 32 + 5) - ((pos2_d5.cos() * mscale) as f32)).abs() < 1e-6);
        assert!((read_f32(&y_sin, 2 * 32 + 5) - ((pos2_d5.sin() * mscale) as f32)).abs() < 1e-6);
    }

    #[test]
    fn llama3_smooth_wavelength_scaling_matches_hf_reference() {
        let p = RopeLlama3Params {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        assert!(p.is_active());
        assert!(!RopeLlama3Params::default().is_active());

        let (inv_freq, mscale) = compute_rope_inv_freq_scaled(128, 500_000.0, None, Some(p));
        assert_eq!(inv_freq.len(), 64);
        assert_eq!(mscale, 1.0);

        // Channel 0: wavelen = 2*pi < 8192 / 4 = 2048 => purely unchanged (1.0).
        assert!((inv_freq[0] - 1.0).abs() < 1e-12);

        // Channel 63: wavelen >> 8192 => purely scaled by 1 / 8.0.
        let base_63 = 1.0 / 500_000.0_f64.powf(126.0 / 128.0);
        assert!((inv_freq[63] - base_63 / 8.0).abs() < 1e-15);

        // Channel 30: base_30 = 500000^(-60/128), wavelen = 2*pi / base_30 ~= 2925.88 in [2048, 8192].
        let base_30 = 1.0 / 500_000.0_f64.powf(60.0 / 128.0);
        let wavelen_30 = 2.0 * core::f64::consts::PI / base_30;
        let smooth_30 = (8192.0 / wavelen_30 - 1.0) / 3.0;
        let want_30 = (1.0 - smooth_30) * (base_30 / 8.0) + smooth_30 * base_30;
        assert!((inv_freq[30] - want_30).abs() < 1e-15);

        let (cos_f32, _sin_f32) = build_rope_cos_sin_f32_scaled(3, 128, 500_000.0, None, Some(p));
        let (cos_f16, sin_f16) = build_rope_cos_sin_f16_scaled(3, 128, 500_000.0, None, Some(p));
        assert_eq!(cos_f32.len(), 3 * 64 * 4);
        assert_eq!(sin_f16.len(), 3 * 64 * 2);
        let off = (2 * 64 + 30) * 4;
        let got_cos = f32::from_le_bytes([
            cos_f32[off],
            cos_f32[off + 1],
            cos_f32[off + 2],
            cos_f32[off + 3],
        ]);
        assert!((got_cos - ((2.0 * want_30).cos() as f32)).abs() < 1e-6);
        let c16 = f16_bits_to_f32(u16::from_le_bytes([cos_f16[0], cos_f16[1]]));
        assert_eq!(c16, 1.0);
    }

    #[test]
    fn prebaked_rope_freqs_divisors_match_llama_cpp_and_reject_invalid_inputs() {
        let p = RopeLlama3Params {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192,
        };
        let (l3_inv, _) = compute_rope_inv_freq_scaled(128, 500_000.0, None, Some(p));
        let base_inv = base_rope_inv_freq(128, 500_000.0);
        let factors_f32: Vec<f32> = base_inv
            .iter()
            .zip(&l3_inv)
            .map(|(&b, &scaled)| (b / scaled) as f32)
            .collect();

        let rf = RopeFreqs::new(&factors_f32, 128).unwrap();
        assert_eq!(rf.len(), 64);
        assert!(rf.is_valid_for_rot_dim(128));
        assert!(!rf.is_valid_for_rot_dim(64));

        let (got_inv, mscale) =
            compute_rope_inv_freq_with_freqs(128, 500_000.0, None, None, Some(&rf)).unwrap();
        assert_eq!(mscale, 1.0);
        assert_eq!(got_inv[0], 1.0);
        assert!((got_inv[63] - base_inv[63] / 32.0).abs() < 1e-15);
        assert!((got_inv[30] - l3_inv[30]).abs() < 1e-7);

        let (cos_rf, sin_rf) =
            build_rope_cos_sin_f32_with_freqs(4, 128, 500_000.0, None, None, Some(&rf)).unwrap();
        let (cos_l3, sin_l3) = build_rope_cos_sin_f32_scaled(4, 128, 500_000.0, None, Some(p));
        assert_eq!(cos_rf.len(), cos_l3.len());
        assert_eq!(sin_rf.len(), sin_l3.len());
        let off = (3 * 64 + 30) * 4;
        let c_rf = f32::from_le_bytes(cos_rf[off..off + 4].try_into().unwrap());
        let c_l3 = f32::from_le_bytes(cos_l3[off..off + 4].try_into().unwrap());
        assert!((c_rf - c_l3).abs() < 1e-6);

        assert!(RopeFreqs::new(&factors_f32[..63], 128).is_err());
        assert!(RopeFreqs::new(&[1.0, 0.0], 4).is_err());
        assert!(RopeFreqs::new(&[1.0, -2.0], 4).is_err());
        assert!(RopeFreqs::new(&[1.0, f32::NAN], 4).is_err());
        assert!(RopeFreqs::new(&[1.0, f32::INFINITY], 4).is_err());
        assert!(
            compute_rope_inv_freq_with_freqs(128, 500_000.0, None, None, Some(&[1.0; 32])).is_err()
        );
    }
}
