//! Rotary Positional Embedding (`RoPE`) and `YaRN` frequency/cos/sin table generation.
//!
//! Matches HuggingFace `transformers` standard and `YaRN` (`_compute_yarn_parameters`)
//! inverse-frequency blending and attention concentration (`mscale`) scaling folded directly
//! into the precomputed FP16 `(cos, sin)` tables.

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

/// Computes `(inv_freq, attention_factor)` for standard or `YaRN`-scaled RoPE.
#[must_use]
pub fn compute_rope_inv_freq(
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<f64>, f64) {
    let half = rot_dim / 2;
    let base = f64::from(rope_theta);
    let dim_f = rot_dim as f64;
    let base_inv: Vec<f64> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f64 / dim_f))
        .collect();

    let Some(y) = yarn.filter(RopeYarnParams::is_active) else {
        return (base_inv, 1.0);
    };

    let factor = f64::from(y.factor);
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

    let inv_freq = base_inv
        .into_iter()
        .enumerate()
        .map(|(i, extrap)| {
            let interp = extrap / factor;
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            interp * (1.0 - extrap_factor) + extrap * extrap_factor
        })
        .collect();

    (inv_freq, y.attention_factor())
}

/// Builds precomputed FP16 little-endian `(cos_bytes, sin_bytes)` tables of shape
/// `[max_ctx, rot_dim / 2]` with YaRN `attention_factor` folded into `cos` and `sin`.
#[must_use]
pub fn build_rope_cos_sin_f16(
    max_ctx: usize,
    rot_dim: usize,
    rope_theta: f32,
    yarn: Option<RopeYarnParams>,
) -> (Vec<u8>, Vec<u8>) {
    let half = rot_dim / 2;
    let (inv_freq, mscale) = compute_rope_inv_freq(rot_dim, rope_theta, yarn);
    let mut cos_b = Vec::with_capacity(max_ctx * half * 2);
    let mut sin_b = Vec::with_capacity(max_ctx * half * 2);
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &freq in &inv_freq {
            let ang = p * freq;
            let c = f32_to_f16_bits((ang.cos() * mscale) as f32);
            let s = f32_to_f16_bits((ang.sin() * mscale) as f32);
            cos_b.extend_from_slice(&c.to_le_bytes());
            sin_b.extend_from_slice(&s.to_le_bytes());
        }
    }
    (cos_b, sin_b)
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
}
