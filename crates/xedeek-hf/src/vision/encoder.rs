//! Pure safe-Rust CPU implementation of `qwen4_moe_vision` (Qwen3-VL ViT).

use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use crate::SafetensorsLoader;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use half::f16;
use image::imageops::{self, FilterType};
use image::{ImageReader, Limits};
use rayon::prelude::*;

const MAX_DECODE_IMAGE_DIM: u32 = 8192;
const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

fn decode_image_bounded(bytes: &[u8]) -> Result<image::DynamicImage, VisionError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_IMAGE_DIM);
    limits.max_image_height = Some(MAX_DECODE_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    Ok(reader.decode()?)
}

use crate::vision::config::{smart_resize, VisionConfig};
use crate::vision::error::VisionError;

/// Output of [`CpuVisionEncoder::encode_image_bytes`] / [`CpuVisionEncoder::encode_rgb_pixels`].
#[derive(Debug, Clone, PartialEq)]
pub struct VisionEmbedding {
    /// Merged visual token embeddings in IEEE-754 FP16 (`[num_tokens, out_hidden_size]`).
    pub embeddings_f16: Vec<u16>,
    /// Number of visual tokens emitted to the LLM (`grid_t * (grid_h / 2) * (grid_w / 2)`).
    pub num_tokens: usize,
    /// Raw pre-merge ViT patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// End-to-end CPU encode latency in milliseconds.
    pub encode_ms: f64,
}

#[derive(Debug)]
struct LinearLayer {
    weight: Vec<f32>, // [out_features, in_features], row-major
    bias: Vec<f32>,   // [out_features]
    in_features: usize,
    out_features: usize,
}

impl LinearLayer {
    fn load(
        st: &SafetensorsLoader,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, VisionError> {
        Ok(Self {
            weight: load_tensor_f32(
                st,
                &format!("{prefix}.weight"),
                &[out_features, in_features],
            )?,
            bias: load_tensor_f32(st, &format!("{prefix}.bias"), &[out_features])?,
            in_features,
            out_features,
        })
    }

    /// Computes `out = [out +] x @ weight^T + bias` where `x` is `[m, in_features]`.
    fn forward(&self, x: &[f32], m: usize, out: &mut [f32], accum: Accum) {
        debug_assert_eq!(x.len(), m * self.in_features);
        debug_assert_eq!(out.len(), m * self.out_features);
        let a = MatRef::from_row_major_slice(x, m, self.in_features);
        let b = MatRef::from_row_major_slice(&self.weight, self.out_features, self.in_features)
            .transpose();
        let c = MatMut::from_row_major_slice_mut(out, m, self.out_features);
        matmul(c, accum, a, b, 1.0_f32, Par::rayon(0));
        out.par_chunks_exact_mut(self.out_features).for_each(|row| {
            for (dst, &b_val) in row.iter_mut().zip(&self.bias) {
                *dst += b_val;
            }
        });
    }
}

#[derive(Debug)]
struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormWeights {
    fn load(st: &SafetensorsLoader, prefix: &str, dim: usize) -> Result<Self, VisionError> {
        Ok(Self {
            weight: load_tensor_f32(st, &format!("{prefix}.weight"), &[dim])?,
            bias: load_tensor_f32(st, &format!("{prefix}.bias"), &[dim])?,
        })
    }

    fn apply(&self, x: &[f32], eps: f32, out: &mut [f32]) {
        layer_norm_rows(x, &self.weight, &self.bias, self.weight.len(), eps, out);
    }
}

#[derive(Debug)]
struct VisionBlockWeights {
    norm1: LayerNormWeights,
    qkv: LinearLayer,
    proj: LinearLayer,
    norm2: LayerNormWeights,
    mlp_fc1: LinearLayer,
    mlp_fc2: LinearLayer,
}

#[derive(Debug)]
struct PatchMergerWeights {
    norm: LayerNormWeights,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

/// CPU-only `qwen4_moe_vision` encoder (0 B GPU VRAM).
#[derive(Debug)]
pub struct CpuVisionEncoder {
    config: VisionConfig,
    patch_embed: LinearLayer,
    pos_embed: Vec<f32>, // [num_position_embeddings, hidden_size]
    blocks: Vec<VisionBlockWeights>,
    merger: PatchMergerWeights,
}

impl CpuVisionEncoder {
    /// Returns `true` if `hf_dir` contains `model.visual.*` safetensors weights (metadata-only).
    #[must_use]
    pub fn dir_has_vision_weights(hf_dir: &Path) -> bool {
        crate::dir_has_vision_weights(hf_dir)
    }

    /// Loads `model.visual.*` weights directly from a HuggingFace Safetensors directory (zero LLM weight reads).
    ///
    /// Parses `vision_config` from `<hf_dir>/config.json` (with [`VisionConfig::qwen4_35b_a3b`] defaults).
    pub fn load_from_hf_dir(hf_dir: &Path) -> Result<Self, VisionError> {
        let config = VisionConfig::from_hf_dir(hf_dir)?;
        Self::load_with_config(hf_dir, config)
    }

    /// Loads vision weights from either a HuggingFace Safetensors directory or a single `.safetensors` file.
    pub fn load(path: &Path) -> Result<Self, VisionError> {
        if path.is_dir() {
            Self::load_from_hf_dir(path)
        } else {
            Self::load_with_config(path, VisionConfig::qwen4_35b_a3b())
        }
    }

    /// Loads vision weights from a HuggingFace directory or single `.safetensors` file with an explicit [`VisionConfig`].
    pub fn load_with_config(path: &Path, config: VisionConfig) -> Result<Self, VisionError> {
        config.validate()?;
        let st = SafetensorsLoader::open_path(path)?;

        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let out_h = config.out_hidden_size;
        let merged_h = config.merged_hidden_size();
        let patch_in = config.patch_input_dim();

        let patch_embed = LinearLayer {
            weight: load_tensor_f32(
                &st,
                "model.visual.patch_embed.proj.weight",
                &[
                    h,
                    config.in_channels,
                    config.temporal_patch_size,
                    config.patch_size,
                    config.patch_size,
                ],
            )?,
            bias: load_tensor_f32(&st, "model.visual.patch_embed.proj.bias", &[h])?,
            in_features: patch_in,
            out_features: h,
        };
        let pos_embed = load_tensor_f32(
            &st,
            "model.visual.pos_embed.weight",
            &[config.num_position_embeddings, h],
        )?;

        let blocks = (0..config.depth)
            .map(|i| {
                let p = format!("model.visual.blocks.{i}");
                Ok(VisionBlockWeights {
                    norm1: LayerNormWeights::load(&st, &format!("{p}.norm1"), h)?,
                    qkv: LinearLayer::load(&st, &format!("{p}.attn.qkv"), 3 * h, h)?,
                    proj: LinearLayer::load(&st, &format!("{p}.attn.proj"), h, h)?,
                    norm2: LayerNormWeights::load(&st, &format!("{p}.norm2"), h)?,
                    mlp_fc1: LinearLayer::load(&st, &format!("{p}.mlp.linear_fc1"), inter, h)?,
                    mlp_fc2: LinearLayer::load(&st, &format!("{p}.mlp.linear_fc2"), h, inter)?,
                })
            })
            .collect::<Result<Vec<_>, VisionError>>()?;

        let merger = PatchMergerWeights {
            norm: LayerNormWeights::load(&st, "model.visual.merger.norm", h)?,
            fc1: LinearLayer::load(&st, "model.visual.merger.linear_fc1", merged_h, merged_h)?,
            fc2: LinearLayer::load(&st, "model.visual.merger.linear_fc2", out_h, merged_h)?,
        };

        Ok(Self {
            config,
            patch_embed,
            pos_embed,
            blocks,
            merger,
        })
    }

    /// Returns the active [`VisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Decodes encoded image bytes (PNG, JPEG, WebP), applies `smart_resize`, and encodes to FP16 visual tokens.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<VisionEmbedding, VisionError> {
        let t0 = Instant::now();
        let dyn_img = decode_image_bounded(bytes)?;
        let rgb = dyn_img.to_rgb8();
        let orig_w = rgb.width() as usize;
        let orig_h = rgb.height() as usize;
        let (target_h, target_w) = smart_resize(
            orig_h,
            orig_w,
            self.config.resize_factor(),
            self.config.min_pixels,
            self.config.max_pixels,
        )?;

        let resized = if target_h == orig_h && target_w == orig_w {
            rgb
        } else {
            imageops::resize(
                &rgb,
                target_w as u32,
                target_h as u32,
                FilterType::CatmullRom,
            )
        };

        let mut emb = self.encode_rgb_pixels(resized.as_raw(), target_h, target_w)?;
        emb.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(emb)
    }

    /// Encodes a pre-resized contiguous RGB `u8` buffer (`[height, width, 3]`) directly without re-resizing.
    ///
    /// Both `height` and `width` must be positive multiples of `config.resize_factor()` (32).
    pub fn encode_rgb_pixels(
        &self,
        rgb_u8: &[u8],
        height: usize,
        width: usize,
    ) -> Result<VisionEmbedding, VisionError> {
        let t0 = Instant::now();
        let factor = self.config.resize_factor();
        let expected_len = height
            .checked_mul(width)
            .and_then(|px| (px <= self.config.max_pixels).then_some(px))
            .and_then(|px| px.checked_mul(self.config.in_channels));
        if height == 0
            || width == 0
            || !height.is_multiple_of(factor)
            || !width.is_multiple_of(factor)
            || expected_len != Some(rgb_u8.len())
        {
            return Err(VisionError::InvalidImageDimensions { height, width });
        }

        let cfg = &self.config;
        let grid_h = height / cfg.patch_size;
        let grid_w = width / cfg.patch_size;
        let seq_len = grid_h * grid_w;
        let h = cfg.hidden_size;
        let num_heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let merge = cfg.spatial_merge_size;
        let merge_sq = merge * merge;

        // 1. Patchify normalized RGB pixels in spatial-merge-block order -> [seq_len, 1536]
        let patches = self.patchify_rgb(rgb_u8, height, width, grid_h, grid_w);

        // 2. Patch embedding: [seq_len, 1536] -> [seq_len, 1152]
        let mut hidden = vec![0.0_f32; seq_len * h];
        self.patch_embed
            .forward(&patches, seq_len, &mut hidden, Accum::Replace);

        // 3. Add bilinearly-interpolated 2D learned position embeddings
        self.add_bilinear_pos_embed(&mut hidden, grid_h, grid_w);

        // 4. Precompute 2D axial vision RoPE cos/sin tables ([seq_len, head_dim])
        let (rope_cos, rope_sin) = self.build_vision_rope(grid_h, grid_w);

        // Reusable scratch buffers across the 27 ViT layers
        let mut norm_buf = vec![0.0_f32; seq_len * h];
        let mut qkv_buf = vec![0.0_f32; seq_len * 3 * h];
        let mut attn_out = vec![0.0_f32; seq_len * h];
        let mut mlp_buf = vec![0.0_f32; seq_len * cfg.intermediate_size];
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

        // 5. 27 ViT transformer blocks
        for blk in &self.blocks {
            blk.norm1.apply(&hidden, cfg.layer_norm_eps, &mut norm_buf);
            blk.qkv
                .forward(&norm_buf, seq_len, &mut qkv_buf, Accum::Replace);

            // Multi-head bidirectional self-attention across 16 heads in parallel.
            // Each head computes Q_h @ K_h^T * scale -> softmax -> probs @ V_h with Par::Seq
            // so rayon parallelizes cleanly across heads without nested pool contention.
            let head_outputs: Vec<Vec<f32>> = (0..num_heads)
                .into_par_iter()
                .map(|head| {
                    let mut q_h = vec![0.0_f32; seq_len * head_dim];
                    let mut k_h = vec![0.0_f32; seq_len * head_dim];
                    let mut v_h = vec![0.0_f32; seq_len * head_dim];
                    let q_off = head * head_dim;
                    for tok in 0..seq_len {
                        let base = tok * 3 * h + q_off;
                        let r = tok * head_dim..(tok + 1) * head_dim;
                        apply_rope_half(
                            &qkv_buf[base..base + head_dim],
                            &rope_cos[r.clone()],
                            &rope_sin[r.clone()],
                            &mut q_h[r.clone()],
                        );
                        apply_rope_half(
                            &qkv_buf[base + h..base + h + head_dim],
                            &rope_cos[r.clone()],
                            &rope_sin[r.clone()],
                            &mut k_h[r.clone()],
                        );
                        v_h[r].copy_from_slice(&qkv_buf[base + 2 * h..base + 2 * h + head_dim]);
                    }

                    // scores = Q_h @ K_h^T * scale -> [seq_len, seq_len]
                    let mut scores = vec![0.0_f32; seq_len * seq_len];
                    matmul(
                        MatMut::from_row_major_slice_mut(&mut scores, seq_len, seq_len),
                        Accum::Replace,
                        MatRef::from_row_major_slice(&q_h, seq_len, head_dim),
                        MatRef::from_row_major_slice(&k_h, seq_len, head_dim).transpose(),
                        attn_scale,
                        Par::Seq,
                    );

                    for row in scores.chunks_exact_mut(seq_len) {
                        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0_f32;
                        for v in row.iter_mut() {
                            *v = (*v - max_v).exp();
                            sum += *v;
                        }
                        let inv_sum = 1.0_f32 / sum;
                        for v in row.iter_mut() {
                            *v *= inv_sum;
                        }
                    }

                    // out_h = probs @ V_h -> [seq_len, head_dim]
                    let mut out_h = vec![0.0_f32; seq_len * head_dim];
                    matmul(
                        MatMut::from_row_major_slice_mut(&mut out_h, seq_len, head_dim),
                        Accum::Replace,
                        MatRef::from_row_major_slice(&scores, seq_len, seq_len),
                        MatRef::from_row_major_slice(&v_h, seq_len, head_dim),
                        1.0_f32,
                        Par::Seq,
                    );
                    out_h
                })
                .collect();

            // Interleave [num_heads][seq_len, head_dim] -> [seq_len, hidden_size]
            attn_out
                .par_chunks_exact_mut(h)
                .enumerate()
                .for_each(|(tok, row)| {
                    for (head, head_buf) in head_outputs.iter().enumerate() {
                        row[head * head_dim..(head + 1) * head_dim]
                            .copy_from_slice(&head_buf[tok * head_dim..(tok + 1) * head_dim]);
                    }
                });

            blk.proj
                .forward(&attn_out, seq_len, &mut hidden, Accum::Add);
            blk.norm2.apply(&hidden, cfg.layer_norm_eps, &mut norm_buf);
            blk.mlp_fc1
                .forward(&norm_buf, seq_len, &mut mlp_buf, Accum::Replace);
            mlp_buf
                .par_iter_mut()
                .for_each(|v| *v = gelu_pytorch_tanh(*v));
            blk.mlp_fc2
                .forward(&mlp_buf, seq_len, &mut hidden, Accum::Add);
        }

        // 6. Patch Merger (use_postshuffle_norm=False: LayerNorm(1152) BEFORE 2x2 concat)
        self.merger
            .norm
            .apply(&hidden, cfg.layer_norm_eps, &mut norm_buf);
        let num_tokens = seq_len / merge_sq;
        let merged_h = cfg.merged_hidden_size();
        let mut merger_mid = vec![0.0_f32; num_tokens * merged_h];
        self.merger
            .fc1
            .forward(&norm_buf, num_tokens, &mut merger_mid, Accum::Replace);
        merger_mid.par_iter_mut().for_each(|v| *v = gelu_exact(*v));

        let mut out_f32 = vec![0.0_f32; num_tokens * cfg.out_hidden_size];
        self.merger
            .fc2
            .forward(&merger_mid, num_tokens, &mut out_f32, Accum::Replace);

        let embeddings_f16: Vec<u16> = out_f32
            .par_iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();

        Ok(VisionEmbedding {
            embeddings_f16,
            num_tokens,
            grid_thw: [1, grid_h as u32, grid_w as u32],
            encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn patchify_rgb(
        &self,
        rgb_u8: &[u8],
        _height: usize,
        width: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let p = cfg.patch_size;
        let m = cfg.spatial_merge_size;
        let t_patch = cfg.temporal_patch_size;
        let patch_dim = cfg.patch_input_dim();
        let seq_len = grid_h * grid_w;
        let blocks_w = grid_w / m;
        let inv_255 = 1.0_f32 / 255.0_f32;

        let mut patches = vec![0.0_f32; seq_len * patch_dim];
        patches
            .par_chunks_exact_mut(patch_dim)
            .enumerate()
            .for_each(|(tok, dst)| {
                let (row, col) = token_grid_coords(tok, m, blocks_w);
                let (y0, x0) = (row * p, col * p);

                // Layout per token: [C=in_channels, T=temporal_patch_size, P_h, P_w]
                let channels = cfg.in_channels;
                for c in 0..channels {
                    let mean = cfg.image_mean[c];
                    let inv_std = 1.0_f32 / cfg.image_std[c];
                    let c_base = c * t_patch * p * p;
                    for dy in 0..p {
                        let row_off = ((y0 + dy) * width + x0) * channels + c;
                        for dx in 0..p {
                            let val = (f32::from(rgb_u8[row_off + dx * channels]) * inv_255 - mean)
                                * inv_std;
                            for dt in 0..t_patch {
                                dst[c_base + dt * p * p + dy * p + dx] = val;
                            }
                        }
                    }
                }
            });
        patches
    }

    fn add_bilinear_pos_embed(&self, hidden: &mut [f32], grid_h: usize, grid_w: usize) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let side = cfg.num_grid_per_side();
        let merge = cfg.spatial_merge_size;
        let blocks_w = grid_w / merge;
        let denom_h = (grid_h.saturating_sub(1)).max(1) as f32;
        let denom_w = (grid_w.saturating_sub(1)).max(1) as f32;
        let side_m1 = (side - 1) as f32;
        let pos_table = &self.pos_embed;

        hidden
            .par_chunks_exact_mut(h)
            .enumerate()
            .for_each(|(tok, dst)| {
                let (r, c) = token_grid_coords(tok, merge, blocks_w);
                let (src_h, src_w) = (r as f32 * side_m1 / denom_h, c as f32 * side_m1 / denom_w);
                let (fh, fw) = (src_h.floor(), src_w.floor());
                let (h0, w0) = ((fh as usize).min(side - 1), (fw as usize).min(side - 1));
                let (h1, w1) = ((h0 + 1).min(side - 1), (w0 + 1).min(side - 1));
                let (dh, dw) = (src_h - fh, src_w - fw);
                let (w00, w01, w10, w11) = (
                    (1.0 - dh) * (1.0 - dw),
                    (1.0 - dh) * dw,
                    dh * (1.0 - dw),
                    dh * dw,
                );
                let row_at = |ri: usize, ci: usize| {
                    &pos_table[(ri * side + ci) * h..(ri * side + ci + 1) * h]
                };
                let (p00, p01, p10, p11) = (
                    row_at(h0, w0),
                    row_at(h0, w1),
                    row_at(h1, w0),
                    row_at(h1, w1),
                );
                for i in 0..h {
                    dst[i] += w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
                }
            });
    }

    fn build_vision_rope(&self, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.config;
        let head_dim = cfg.head_dim();
        let spatial_dim = head_dim / 2;
        let half_spatial = spatial_dim / 2;
        let merge = cfg.spatial_merge_size;
        let blocks_w = grid_w / merge;
        let seq_len = grid_h * grid_w;

        let inv_freq: Vec<f32> = (0..half_spatial)
            .map(|k| 1.0_f32 / cfg.rope_theta.powf((2 * k) as f32 / spatial_dim as f32))
            .collect();

        let mut cos = vec![0.0_f32; seq_len * head_dim];
        let mut sin = vec![0.0_f32; seq_len * head_dim];
        for tok in 0..seq_len {
            let (row, col) = token_grid_coords(tok, merge, blocks_w);
            let c_row = &mut cos[tok * head_dim..(tok + 1) * head_dim];
            let s_row = &mut sin[tok * head_dim..(tok + 1) * head_dim];
            for (k, &freq) in inv_freq.iter().enumerate() {
                let (sh, ch) = (row as f32 * freq).sin_cos();
                let (sw, cw) = (col as f32 * freq).sin_cos();
                for off in [0, spatial_dim] {
                    c_row[off + k] = ch;
                    s_row[off + k] = sh;
                    c_row[off + half_spatial + k] = cw;
                    s_row[off + half_spatial + k] = sw;
                }
            }
        }
        (cos, sin)
    }
}

#[inline]
fn token_grid_coords(tok: usize, merge: usize, blocks_w: usize) -> (usize, usize) {
    let m2 = merge * merge;
    let row = (tok / (m2 * blocks_w)) * merge + (tok / merge) % merge;
    let col = ((tok / m2) % blocks_w) * merge + tok % merge;
    (row, col)
}

#[inline]
fn apply_rope_half(src: &[f32], cos: &[f32], sin: &[f32], dst: &mut [f32]) {
    let half = src.len() / 2;
    for d in 0..half {
        let (x1, x2) = (src[d], src[d + half]);
        dst[d] = x1 * cos[d] - x2 * sin[d];
        dst[d + half] = x2 * cos[d + half] + x1 * sin[d + half];
    }
}

fn load_tensor_f32(
    st: &SafetensorsLoader,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, VisionError> {
    if !st.has(name) {
        return Err(VisionError::MissingTensor(name.to_string()));
    }
    let (shape, data) = st.load_f32(name)?;
    if shape != expected_shape {
        return Err(VisionError::ShapeMismatch {
            name: name.to_string(),
            expected: expected_shape.to_vec(),
            actual: shape,
        });
    }
    Ok(data)
}

fn layer_norm_rows(x: &[f32], weight: &[f32], bias: &[f32], dim: usize, eps: f32, out: &mut [f32]) {
    let inv_dim = 1.0_f32 / dim as f32;
    x.par_chunks_exact(dim)
        .zip(out.par_chunks_exact_mut(dim))
        .for_each(|(src, dst)| {
            let mean = src.iter().copied().sum::<f32>() * inv_dim;
            let var = src
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_dim;
            let inv_std = 1.0_f32 / (var + eps).sqrt();
            for i in 0..dim {
                dst[i] = (src[i] - mean) * inv_std * weight[i] + bias[i];
            }
        });
}

#[inline]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    let xd = f64::from(x);
    let erf_val = erf_f64(xd * std::f64::consts::FRAC_1_SQRT_2);
    (0.5 * xd * (1.0 + erf_val)) as f32
}

/// Pure safe-Rust `erf(x)` using Abramowitz & Stegun 7.1.26 (max abs error < 1.5e-7).
#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_exact_and_tanh_match_known_values() {
        assert!((gelu_exact(0.0)).abs() < 1e-6);
        assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_exact(-1.0) - (-0.158_655_26)).abs() < 1e-6);
        assert!((gelu_pytorch_tanh(0.0)).abs() < 1e-6);
        assert!((gelu_pytorch_tanh(1.0) - 0.841_192).abs() < 1e-5);
    }

    #[test]
    fn layer_norm_normalizes_zero_mean_unit_variance() {
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let w = [1.0_f32; 4];
        let b = [0.0_f32; 4];
        let mut out = [0.0_f32; 4];
        layer_norm_rows(&x, &w, &b, 4, 1e-6, &mut out);
        let mean: f32 = out.iter().sum::<f32>() / 4.0;
        let var: f32 = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6);
        assert!((var - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cpu_vision_encoder_is_send_and_sync() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CpuVisionEncoder>();
        assert_send_sync::<VisionEmbedding>();
        assert_send_sync::<VisionError>();
    }

    #[test]
    fn decode_image_bounded_rejects_oversized_png_dimensions() {
        // Minimal valid PNG signature + 9000x9000 RGB IHDR (exceeds MAX_DECODE_IMAGE_DIM=8192) + IEND.
        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&9000u32.to_be_bytes());
        png.extend_from_slice(&9000u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&0xE2B7_E5EDu32.to_be_bytes());
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IEND");
        png.extend_from_slice(&0xAE42_6082u32.to_be_bytes());

        let err = decode_image_bounded(&png).expect_err("must reject 9000x9000 PNG bomb");
        assert!(matches!(err, VisionError::ImageDecode(_)));
    }
}
