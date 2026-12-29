//! Vision encoder configuration and Qwen-VL `smart_resize` geometry.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::vision::error::VisionError;

/// Maximum aspect ratio allowed by Qwen-VL `smart_resize`.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Maximum resized pixel count allowed for the CPU ViT encoder (`1024 x 1024 = 1_048_576`).
///
/// Caps bidirectional self-attention memory (`O(seq_len^2 * num_heads)`) to ~1 GiB peak RAM
/// instead of blowing up to 256 GiB under the raw 16M-pixel `preprocessor_config.json` ceiling.
pub const MAX_CPU_VISION_PIXELS: usize = 1_048_576;

/// Configuration for the `qwen4_moe_vision` (Qwen3-VL ViT) encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionConfig {
    /// Number of ViT transformer blocks (27 for Qwen4-35B-A3B).
    pub depth: usize,
    /// Hidden dimension inside the ViT blocks (1152).
    pub hidden_size: usize,
    /// Number of attention heads in each ViT block (16).
    pub num_heads: usize,
    /// MLP intermediate dimension in each ViT block (4304).
    pub intermediate_size: usize,
    /// Output projection dimension after the spatial patch merger (2048).
    pub out_hidden_size: usize,
    /// Input color channels (3 for RGB).
    pub in_channels: usize,
    /// Spatial patch size in pixels (16).
    pub patch_size: usize,
    /// Spatial merge factor per axis (2 -> 2x2 = 4 patches per merged token).
    pub spatial_merge_size: usize,
    /// Temporal patch size (2; single images are duplicated across both temporal slices).
    pub temporal_patch_size: usize,
    /// Number of learned 2D position embeddings (2304 = 48x48).
    pub num_position_embeddings: usize,
    /// Base frequency for 2D axial vision RoPE (10000.0).
    pub rope_theta: f32,
    /// LayerNorm epsilon (1e-6).
    pub layer_norm_eps: f32,
    /// Per-channel RGB normalization mean (`[0.5, 0.5, 0.5]` from `preprocessor_config.json`).
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization std (`[0.5, 0.5, 0.5]` from `preprocessor_config.json`).
    pub image_std: [f32; 3],
    /// Minimum resized pixel count (`shortest_edge = 65536` from `preprocessor_config.json`).
    pub min_pixels: usize,
    /// Maximum resized pixel count (`<= MAX_CPU_VISION_PIXELS`, defaulting to `1_048_576`).
    pub max_pixels: usize,
}

impl VisionConfig {
    /// Returns the default 27-layer ViT-1152 vision encoder configuration.
    #[must_use]
    pub fn default_standard_vit() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            out_hidden_size: 2048,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 2304,
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-6,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 65_536,
            max_pixels: MAX_CPU_VISION_PIXELS,
        }
    }

    /// Parses `vision_config` from `<hf_dir>/config.json` (falling back to [`Self::default_standard_vit`] defaults).
    pub fn from_hf_dir(hf_dir: &Path) -> Result<Self, VisionError> {
        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct RawVisionConfig {
            depth: Option<usize>,
            hidden_size: Option<usize>,
            num_heads: Option<usize>,
            intermediate_size: Option<usize>,
            out_hidden_size: Option<usize>,
            in_channels: Option<usize>,
            patch_size: Option<usize>,
            spatial_merge_size: Option<usize>,
            temporal_patch_size: Option<usize>,
            num_position_embeddings: Option<usize>,
        }
        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct RawHfVisionRoot {
            vision_config: Option<RawVisionConfig>,
        }

        let mut cfg = Self::default_standard_vit();
        let cfg_path = hf_dir.join("config.json");
        if cfg_path.is_file() {
            let root: RawHfVisionRoot = serde_json::from_str(&fs::read_to_string(&cfg_path)?)
                .map_err(|e| VisionError::InvalidConfig(format!("invalid config.json: {e}")))?;
            if let Some(vc) = root.vision_config {
                cfg.depth = vc.depth.unwrap_or(cfg.depth);
                cfg.hidden_size = vc.hidden_size.unwrap_or(cfg.hidden_size);
                cfg.num_heads = vc.num_heads.unwrap_or(cfg.num_heads);
                cfg.intermediate_size = vc.intermediate_size.unwrap_or(cfg.intermediate_size);
                cfg.out_hidden_size = vc.out_hidden_size.unwrap_or(cfg.out_hidden_size);
                cfg.in_channels = vc.in_channels.unwrap_or(cfg.in_channels);
                cfg.patch_size = vc.patch_size.unwrap_or(cfg.patch_size);
                cfg.spatial_merge_size = vc.spatial_merge_size.unwrap_or(cfg.spatial_merge_size);
                cfg.temporal_patch_size = vc.temporal_patch_size.unwrap_or(cfg.temporal_patch_size);
                cfg.num_position_embeddings = vc
                    .num_position_embeddings
                    .unwrap_or(cfg.num_position_embeddings);
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all [`VisionConfig`] geometry and preprocessing invariants.
    pub fn validate(&self) -> Result<(), VisionError> {
        let check = |ok: bool, msg: String| ok.then_some(()).ok_or(VisionError::InvalidConfig(msg));
        let dims = [
            self.depth,
            self.hidden_size,
            self.num_heads,
            self.intermediate_size,
            self.out_hidden_size,
            self.patch_size,
            self.spatial_merge_size,
            self.temporal_patch_size,
        ];
        check(
            !dims.contains(&0),
            "all vision architecture dimensions must be > 0".into(),
        )?;
        check(
            self.in_channels == 3,
            format!(
                "unsupported in_channels={} (expected 3 for RGB)",
                self.in_channels
            ),
        )?;
        check(
            self.hidden_size.is_multiple_of(self.num_heads),
            format!(
                "hidden_size ({}) must be divisible by num_heads ({})",
                self.hidden_size, self.num_heads
            ),
        )?;
        let head_dim = self.head_dim();
        check(
            head_dim > 0 && head_dim.is_multiple_of(4),
            format!("head_dim ({head_dim}) must be a positive multiple of 4 for 2D axial RoPE"),
        )?;
        let side = self.num_grid_per_side();
        check(
            self.num_position_embeddings > 0
                && side.checked_mul(side) == Some(self.num_position_embeddings),
            format!(
                "num_position_embeddings ({}) must be a positive perfect square",
                self.num_position_embeddings
            ),
        )?;
        check(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "rope_theta must be finite and > 0".into(),
        )?;
        check(
            self.layer_norm_eps.is_finite() && self.layer_norm_eps >= 0.0,
            "layer_norm_eps must be finite and >= 0".into(),
        )?;
        check(
            self.image_mean.iter().all(|v| v.is_finite())
                && self.image_std.iter().all(|v| v.is_finite() && *v > 0.0),
            "image_mean must be finite and image_std must be finite and > 0".into(),
        )?;
        check(
            self.min_pixels <= self.max_pixels,
            format!(
                "min_pixels ({}) must be <= max_pixels ({})",
                self.min_pixels, self.max_pixels
            ),
        )?;
        check(
            self.max_pixels > 0 && self.max_pixels <= MAX_CPU_VISION_PIXELS,
            format!(
                "max_pixels ({}) must be in 1..={MAX_CPU_VISION_PIXELS} for CPU vision attention",
                self.max_pixels
            ),
        )
    }

    /// Spatial resize divisibility factor (`patch_size * spatial_merge_size = 32`).
    #[must_use]
    pub const fn resize_factor(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    /// Per-head dimension (`hidden_size / num_heads = 72`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Learned 2D position-embedding grid side length (`sqrt(2304) = 48`).
    #[must_use]
    pub fn num_grid_per_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }

    /// Flattened patch input dimension (`in_channels * temporal_patch_size * patch_size^2 = 1536`).
    #[must_use]
    pub const fn patch_input_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Merged feature dimension before `merger.linear_fc1` (`hidden_size * spatial_merge_size^2 = 4608`).
    #[must_use]
    pub const fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Deterministic 64-bit fingerprint over all [`VisionConfig`] fields.
    ///
    /// Canonicalizes `-0.0_f32` to `0.0_f32` prior to hashing so equivalent IEEE-754 zeros
    /// produce identical cache keys across platforms.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut h = Sha256::new();
        h.update(b"xedeek-vision-config-v1");
        for dim in [
            self.depth,
            self.hidden_size,
            self.num_heads,
            self.intermediate_size,
            self.out_hidden_size,
            self.in_channels,
            self.patch_size,
            self.spatial_merge_size,
            self.temporal_patch_size,
            self.num_position_embeddings,
            self.min_pixels,
            self.max_pixels,
        ] {
            h.update((dim as u64).to_le_bytes());
        }
        for val in [
            self.rope_theta,
            self.layer_norm_eps,
            self.image_mean[0],
            self.image_mean[1],
            self.image_mean[2],
            self.image_std[0],
            self.image_std[1],
            self.image_std[2],
        ] {
            let canonical = if val == 0.0 { 0.0_f32 } else { val };
            h.update(canonical.to_bits().to_le_bytes());
        }
        let digest = h.finalize();
        let mut out = [0u8; 8];
        out.copy_from_slice(&digest[..8]);
        u64::from_le_bytes(out)
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self::default_standard_vit()
    }
}

/// Rescales `(height, width)` to satisfy Qwen-VL grid divisibility and pixel budget.
///
/// Mirrors `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`:
/// 1. Both output dimensions are positive multiples of `factor` (32 for Qwen4-35B-A3B).
/// 2. Total pixels `h_bar * w_bar` lie within `[min_pixels, max_pixels]` when feasible.
/// 3. Aspect ratio is preserved as closely as possible.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), VisionError> {
    if height == 0 || width == 0 {
        return Err(VisionError::InvalidImageDimensions { height, width });
    }
    if factor == 0 || min_pixels > max_pixels {
        return Err(VisionError::InvalidConfig(format!(
            "invalid smart_resize parameters: factor={factor}, min_pixels={min_pixels}, max_pixels={max_pixels}"
        )));
    }
    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    let ratio = max_dim / min_dim;
    if ratio > MAX_ASPECT_RATIO {
        return Err(VisionError::AspectRatioTooLarge {
            height,
            width,
            ratio,
        });
    }

    let h_f = height as f64;
    let w_f = width as f64;
    let fac_f = factor as f64;

    // Match Python's `round(x / factor) * factor` (round-half-to-even).
    let mut h_bar = (h_f / fac_f).round_ties_even() as usize * factor;
    let mut w_bar = (w_f / fac_f).round_ties_even() as usize * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = (((h_f / beta / fac_f).floor() as usize) * factor).max(factor);
        w_bar = (((w_f / beta / fac_f).floor() as usize) * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = ((h_f * beta / fac_f).ceil() as usize) * factor;
        w_bar = ((w_f * beta / fac_f).ceil() as usize) * factor;
    }

    Ok((h_bar.max(factor), w_bar.max(factor)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_preserves_aligned_dimensions_within_budget() {
        assert_eq!(
            smart_resize(224, 224, 32, 65_536, 16_777_216).expect("224x224 valid"),
            (256, 256)
        );
        assert_eq!(
            smart_resize(256, 256, 32, 65_536, 16_777_216).expect("256x256 valid"),
            (256, 256)
        );
        assert_eq!(
            smart_resize(672, 672, 32, 65_536, 16_777_216).expect("672x672 valid"),
            (672, 672)
        );
    }

    #[test]
    fn smart_resize_clamps_above_max_pixels() {
        let (h, w) = smart_resize(6000, 4000, 32, 65_536, 16_777_216).expect("clamped");
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= 16_777_216);
    }

    #[test]
    fn smart_resize_rejects_extreme_aspect_ratio() {
        let err = smart_resize(10, 2001, 32, 65_536, 16_777_216).unwrap_err();
        assert!(matches!(err, VisionError::AspectRatioTooLarge { .. }));
    }

    #[test]
    fn vision_config_validate_checks_invariants() {
        assert!(VisionConfig::default_standard_vit().validate().is_ok());

        let mut bad_heads = VisionConfig::default_standard_vit();
        bad_heads.num_heads = 0;
        assert!(bad_heads.validate().is_err());

        let mut bad_pos = VisionConfig::default_standard_vit();
        bad_pos.num_position_embeddings = 0;
        assert!(bad_pos.validate().is_err());

        let mut bad_ch = VisionConfig::default_standard_vit();
        bad_ch.in_channels = 4;
        assert!(bad_ch.validate().is_err());

        let mut bad_std = VisionConfig::default_standard_vit();
        bad_std.image_std = [0.5, 0.0, 0.5];
        assert!(bad_std.validate().is_err());

        let mut bad_max = VisionConfig::default_standard_vit();
        bad_max.max_pixels = MAX_CPU_VISION_PIXELS + 1;
        assert!(bad_max.validate().is_err());
    }

    #[test]
    fn vision_config_fingerprint_canonicalizes_neg_zero_and_detects_field_changes() {
        let base = VisionConfig::default_standard_vit();
        let fp_base = base.fingerprint();
        assert_eq!(fp_base, VisionConfig::default_standard_vit().fingerprint());

        let mut pos_zero = base.clone();
        pos_zero.layer_norm_eps = 0.0_f32;
        pos_zero.image_mean[0] = 0.0_f32;
        let mut neg_zero = base.clone();
        neg_zero.layer_norm_eps = -0.0_f32;
        neg_zero.image_mean[0] = -0.0_f32;
        assert_eq!(pos_zero.fingerprint(), neg_zero.fingerprint());

        let mut diff_pixels = base.clone();
        diff_pixels.max_pixels = 512 * 512;
        assert_ne!(fp_base, diff_pixels.fingerprint());

        let mut diff_depth = base.clone();
        diff_depth.depth = 24;
        assert_ne!(fp_base, diff_depth.fingerprint());

        let mut diff_mean = base;
        diff_mean.image_mean = [0.48, 0.5, 0.5];
        assert_ne!(fp_base, diff_mean.fingerprint());
    }
}
