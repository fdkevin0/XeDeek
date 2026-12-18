//! Rotary Positional Embedding (`RoPE`) and `YaRN` frequency/cos/sin table generation.

use crate::quant::f32_to_f16_bits;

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

/// Computes `(inv_freq, attention_factor)` for standard or `YaRN`-scaled RoPE.
#[must_use]
pub fn compute_rope_inv_freq(
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<f64>, f64) {
    let base = f64::from(rope_theta);
    let base_inv = base_rope_inv_freq(rot_dim, base);
    let Some(y) = yarn.filter(RopeYarnParams::is_active) else {
        return (base_inv, 1.0);
    };
    let (low, high) = yarn_correction_range(rot_dim, base, y);
    let inv_freq = yarn_blend_inv_freq(base_inv, f64::from(y.factor), low, high);
    (inv_freq, y.attention_factor())
}

fn build_rope_cos_sin_bytes(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
    elem_bytes: usize,
    mut push_elem: impl FnMut(&mut Vec<u8>, f32),
) -> (Vec<u8>, Vec<u8>) {
    let half = rot_dim / 2;
    let (inv_freq, mscale) = compute_rope_inv_freq(rot_dim, rope_theta, yarn);
    let mut cos_b = Vec::with_capacity(max_ctx * half * elem_bytes);
    let mut sin_b = Vec::with_capacity(max_ctx * half * elem_bytes);
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &freq in &inv_freq {
            let ang = p * freq;
            push_elem(&mut cos_b, (ang.cos() * mscale) as f32);
            push_elem(&mut sin_b, (ang.sin() * mscale) as f32);
        }
    }
    (cos_b, sin_b)
}

/// Builds precomputed FP32 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]`.
#[must_use]
pub fn build_rope_cos_sin_f32(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_bytes(max_ctx, rot_dim, rope_theta, yarn, 4, |buf, v| {
        buf.extend_from_slice(&v.to_le_bytes());
    })
}

/// Builds precomputed FP16 `(cos_bytes, sin_bytes)` tables `[max_ctx, rot_dim / 2]`.
#[must_use]
pub fn build_rope_cos_sin_f16(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<u8>, Vec<u8>) {
    build_rope_cos_sin_bytes(max_ctx, rot_dim, rope_theta, yarn, 2, |buf, v| {
        buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    })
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
}
