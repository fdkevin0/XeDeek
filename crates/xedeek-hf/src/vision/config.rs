//! Vision encoder configuration and Qwen-VL `smart_resize` geometry.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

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
    /// Returns the verified `Qwen/Qwen4-35B-A3B` vision encoder configuration.
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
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

    /// Parses `vision_config` from `<hf_dir>/config.json` (falling back to [`Self::qwen4_35b_a3b`] defaults).
    ///
    /// # Errors
    ///
    /// Returns [`VisionError`] if `config.json` cannot be read/parsed or fails validation.
    pub fn from_hf_dir(hf_dir: &Path) -> Result<Self, VisionError> {
        let mut cfg = Self::qwen4_35b_a3b();
        let cfg_path = hf_dir.join("config.json");
        if cfg_path.is_file() {
            let text = fs::read_to_string(&cfg_path)?;
            let root: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| VisionError::InvalidConfig(format!("invalid config.json: {e}")))?;
            if let Some(vc) = root.get("vision_config") {
                if let Some(v) = vc.get("depth").and_then(serde_json::Value::as_u64) {
                    cfg.depth = v as usize;
                }
                if let Some(v) = vc.get("hidden_size").and_then(serde_json::Value::as_u64) {
                    cfg.hidden_size = v as usize;
                }
                if let Some(v) = vc.get("num_heads").and_then(serde_json::Value::as_u64) {
                    cfg.num_heads = v as usize;
                }
                if let Some(v) = vc
                    .get("intermediate_size")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.intermediate_size = v as usize;
                }
                if let Some(v) = vc
                    .get("out_hidden_size")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.out_hidden_size = v as usize;
                }
                if let Some(v) = vc.get("in_channels").and_then(serde_json::Value::as_u64) {
                    cfg.in_channels = v as usize;
                }
                if let Some(v) = vc.get("patch_size").and_then(serde_json::Value::as_u64) {
                    cfg.patch_size = v as usize;
                }
                if let Some(v) = vc
                    .get("spatial_merge_size")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.spatial_merge_size = v as usize;
                }
                if let Some(v) = vc
                    .get("temporal_patch_size")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.temporal_patch_size = v as usize;
                }
                if let Some(v) = vc
                    .get("num_position_embeddings")
                    .and_then(serde_json::Value::as_u64)
                {
                    cfg.num_position_embeddings = v as usize;
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all [`VisionConfig`] geometry and preprocessing invariants.
    ///
    /// # Errors
    ///
    /// Returns [`VisionError::InvalidConfig`] if any dimension, divisibility, or
    /// normalization parameter is invalid.
    pub fn validate(&self) -> Result<(), VisionError> {
        if self.depth == 0
            || self.hidden_size == 0
            || self.num_heads == 0
            || self.intermediate_size == 0
            || self.out_hidden_size == 0
            || self.patch_size == 0
            || self.spatial_merge_size == 0
            || self.temporal_patch_size == 0
        {
            return Err(VisionError::InvalidConfig(
                "all vision architecture dimensions must be > 0".into(),
            ));
        }
        if self.in_channels != 3 {
            return Err(VisionError::InvalidConfig(format!(
                "unsupported in_channels={} (expected 3 for RGB)",
                self.in_channels
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(VisionError::InvalidConfig(format!(
                "hidden_size ({}) must be divisible by num_heads ({})",
                self.hidden_size, self.num_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(VisionError::InvalidConfig(format!(
                "head_dim ({head_dim}) must be a positive multiple of 4 for 2D axial RoPE"
            )));
        }
        let side = self.num_grid_per_side();
        if self.num_position_embeddings == 0
            || side.checked_mul(side) != Some(self.num_position_embeddings)
        {
            return Err(VisionError::InvalidConfig(format!(
                "num_position_embeddings ({}) must be a positive perfect square",
                self.num_position_embeddings
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(VisionError::InvalidConfig(
                "rope_theta must be finite and > 0".into(),
            ));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps < 0.0 {
            return Err(VisionError::InvalidConfig(
                "layer_norm_eps must be finite and >= 0".into(),
            ));
        }
        if self.image_mean.iter().any(|v| !v.is_finite())
            || self.image_std.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(VisionError::InvalidConfig(
                "image_mean must be finite and image_std must be finite and > 0".into(),
            ));
        }
        if self.min_pixels > self.max_pixels {
            return Err(VisionError::InvalidConfig(format!(
                "min_pixels ({}) must be <= max_pixels ({})",
                self.min_pixels, self.max_pixels
            )));
        }
        if self.max_pixels == 0 || self.max_pixels > MAX_CPU_VISION_PIXELS {
            return Err(VisionError::InvalidConfig(format!(
                "max_pixels ({}) must be in 1..={MAX_CPU_VISION_PIXELS} for CPU vision attention",
                self.max_pixels
            )));
        }
        Ok(())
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
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self::qwen4_35b_a3b()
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
        assert!(VisionConfig::qwen4_35b_a3b().validate().is_ok());

        let mut bad_heads = VisionConfig::qwen4_35b_a3b();
        bad_heads.num_heads = 0;
        assert!(bad_heads.validate().is_err());

        let mut bad_pos = VisionConfig::qwen4_35b_a3b();
        bad_pos.num_position_embeddings = 0;
        assert!(bad_pos.validate().is_err());

        let mut bad_ch = VisionConfig::qwen4_35b_a3b();
        bad_ch.in_channels = 4;
        assert!(bad_ch.validate().is_err());

        let mut bad_std = VisionConfig::qwen4_35b_a3b();
        bad_std.image_std = [0.5, 0.0, 0.5];
        assert!(bad_std.validate().is_err());

        let mut bad_max = VisionConfig::qwen4_35b_a3b();
        bad_max.max_pixels = MAX_CPU_VISION_PIXELS + 1;
        assert!(bad_max.validate().is_err());
    }
}
