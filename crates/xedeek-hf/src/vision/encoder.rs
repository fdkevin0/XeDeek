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
    /// Computes `out = x @ weight^T + bias` where `x` is `[m, in_features]` and `out` is `[m, out_features]`.
    fn forward(&self, x: &[f32], m: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), m * self.in_features);
        debug_assert_eq!(out.len(), m * self.out_features);
        let a = MatRef::from_row_major_slice(x, m, self.in_features);
        let b = MatRef::from_row_major_slice(&self.weight, self.out_features, self.in_features)
            .transpose();
        let c = MatMut::from_row_major_slice_mut(out, m, self.out_features);
        matmul(c, Accum::Replace, a, b, 1.0_f32, Par::rayon(0));

        let n = self.out_features;
        let bias = &self.bias;
        out.par_chunks_exact_mut(n).for_each(|row| {
            for (dst, &b_val) in row.iter_mut().zip(bias.iter()) {
                *dst += b_val;
            }
        });
    }

    /// Computes `acc += x @ weight^T + bias` (fused residual accumulation).
    fn forward_add_residual(&self, x: &[f32], m: usize, acc: &mut [f32]) {
        debug_assert_eq!(x.len(), m * self.in_features);
        debug_assert_eq!(acc.len(), m * self.out_features);
        let a = MatRef::from_row_major_slice(x, m, self.in_features);
        let b = MatRef::from_row_major_slice(&self.weight, self.out_features, self.in_features)
            .transpose();
        let c = MatMut::from_row_major_slice_mut(acc, m, self.out_features);
        matmul(c, Accum::Add, a, b, 1.0_f32, Par::rayon(0));

        let n = self.out_features;
        let bias = &self.bias;
        acc.par_chunks_exact_mut(n).for_each(|row| {
            for (dst, &b_val) in row.iter_mut().zip(bias.iter()) {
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

        let pe_w = load_tensor_f32(
            &st,
            "model.visual.patch_embed.proj.weight",
            &[
                h,
                config.in_channels,
                config.temporal_patch_size,
                config.patch_size,
                config.patch_size,
            ],
        )?;
        let pe_b = load_tensor_f32(&st, "model.visual.patch_embed.proj.bias", &[h])?;
        let patch_embed = LinearLayer {
            weight: pe_w,
            bias: pe_b,
            in_features: patch_in,
            out_features: h,
        };

        let pos_embed = load_tensor_f32(
            &st,
            "model.visual.pos_embed.weight",
            &[config.num_position_embeddings, h],
        )?;

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1: LayerNormWeights {
                    weight: load_tensor_f32(&st, &format!("{p}.norm1.weight"), &[h])?,
                    bias: load_tensor_f32(&st, &format!("{p}.norm1.bias"), &[h])?,
                },
                qkv: LinearLayer {
                    weight: load_tensor_f32(&st, &format!("{p}.attn.qkv.weight"), &[3 * h, h])?,
                    bias: load_tensor_f32(&st, &format!("{p}.attn.qkv.bias"), &[3 * h])?,
                    in_features: h,
                    out_features: 3 * h,
                },
                proj: LinearLayer {
                    weight: load_tensor_f32(&st, &format!("{p}.attn.proj.weight"), &[h, h])?,
                    bias: load_tensor_f32(&st, &format!("{p}.attn.proj.bias"), &[h])?,
                    in_features: h,
                    out_features: h,
                },
                norm2: LayerNormWeights {
                    weight: load_tensor_f32(&st, &format!("{p}.norm2.weight"), &[h])?,
                    bias: load_tensor_f32(&st, &format!("{p}.norm2.bias"), &[h])?,
                },
                mlp_fc1: LinearLayer {
                    weight: load_tensor_f32(
                        &st,
                        &format!("{p}.mlp.linear_fc1.weight"),
                        &[inter, h],
                    )?,
                    bias: load_tensor_f32(&st, &format!("{p}.mlp.linear_fc1.bias"), &[inter])?,
                    in_features: h,
                    out_features: inter,
                },
                mlp_fc2: LinearLayer {
                    weight: load_tensor_f32(
                        &st,
                        &format!("{p}.mlp.linear_fc2.weight"),
                        &[h, inter],
                    )?,
                    bias: load_tensor_f32(&st, &format!("{p}.mlp.linear_fc2.bias"), &[h])?,
                    in_features: inter,
                    out_features: h,
                },
            });
        }

        let merger = PatchMergerWeights {
            norm: LayerNormWeights {
                weight: load_tensor_f32(&st, "model.visual.merger.norm.weight", &[h])?,
                bias: load_tensor_f32(&st, "model.visual.merger.norm.bias", &[h])?,
            },
            fc1: LinearLayer {
                weight: load_tensor_f32(
                    &st,
                    "model.visual.merger.linear_fc1.weight",
                    &[merged_h, merged_h],
                )?,
                bias: load_tensor_f32(&st, "model.visual.merger.linear_fc1.bias", &[merged_h])?,
                in_features: merged_h,
                out_features: merged_h,
            },
            fc2: LinearLayer {
                weight: load_tensor_f32(
                    &st,
                    "model.visual.merger.linear_fc2.weight",
                    &[out_h, merged_h],
                )?,
                bias: load_tensor_f32(&st, "model.visual.merger.linear_fc2.bias", &[out_h])?,
                in_features: merged_h,
                out_features: out_h,
            },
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
        self.patch_embed.forward(&patches, seq_len, &mut hidden);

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
            layer_norm_rows(
                &hidden,
                &blk.norm1.weight,
                &blk.norm1.bias,
                h,
                cfg.layer_norm_eps,
                &mut norm_buf,
            );
            blk.qkv.forward(&norm_buf, seq_len, &mut qkv_buf);

            // Multi-head bidirectional self-attention across 16 heads in parallel.
            // Each head computes Q_h @ K_h^T * scale -> softmax -> probs @ V_h with Par::Seq
            // so rayon parallelizes cleanly across heads without nested pool contention.
            let head_outputs: Vec<Vec<f32>> = (0..num_heads)
                .into_par_iter()
                .map(|head| {
                    let mut q_h = vec![0.0_f32; seq_len * head_dim];
                    let mut k_h = vec![0.0_f32; seq_len * head_dim];
                    let mut v_h = vec![0.0_f32; seq_len * head_dim];
                    let half = head_dim / 2;
                    let q_off = head * head_dim;
                    let k_off = h + head * head_dim;
                    let v_off = 2 * h + head * head_dim;

                    for tok in 0..seq_len {
                        let base = tok * 3 * h;
                        let cos = &rope_cos[tok * head_dim..(tok + 1) * head_dim];
                        let sin = &rope_sin[tok * head_dim..(tok + 1) * head_dim];
                        let q_src = &qkv_buf[base + q_off..base + q_off + head_dim];
                        let k_src = &qkv_buf[base + k_off..base + k_off + head_dim];
                        let v_src = &qkv_buf[base + v_off..base + v_off + head_dim];
                        let q_dst = &mut q_h[tok * head_dim..(tok + 1) * head_dim];
                        let k_dst = &mut k_h[tok * head_dim..(tok + 1) * head_dim];
                        let v_dst = &mut v_h[tok * head_dim..(tok + 1) * head_dim];

                        for d in 0..half {
                            let q1 = q_src[d];
                            let q2 = q_src[d + half];
                            q_dst[d] = q1 * cos[d] - q2 * sin[d];
                            q_dst[d + half] = q2 * cos[d + half] + q1 * sin[d + half];

                            let k1 = k_src[d];
                            let k2 = k_src[d + half];
                            k_dst[d] = k1 * cos[d] - k2 * sin[d];
                            k_dst[d + half] = k2 * cos[d + half] + k1 * sin[d + half];
                        }
                        v_dst.copy_from_slice(v_src);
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

                    // Row-wise softmax
                    for row in scores.chunks_exact_mut(seq_len) {
                        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0_f32;
                        for v in row.iter_mut() {
                            let e = (*v - max_v).exp();
                            *v = e;
                            sum += e;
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
                        let src = &head_buf[tok * head_dim..(tok + 1) * head_dim];
                        row[head * head_dim..(head + 1) * head_dim].copy_from_slice(src);
                    }
                });

            blk.proj
                .forward_add_residual(&attn_out, seq_len, &mut hidden);

            layer_norm_rows(
                &hidden,
                &blk.norm2.weight,
                &blk.norm2.bias,
                h,
                cfg.layer_norm_eps,
                &mut norm_buf,
            );
            blk.mlp_fc1.forward(&norm_buf, seq_len, &mut mlp_buf);
            mlp_buf.par_iter_mut().for_each(|v| {
                *v = gelu_pytorch_tanh(*v);
            });
            blk.mlp_fc2
                .forward_add_residual(&mlp_buf, seq_len, &mut hidden);
        }

        // 6. Patch Merger (use_postshuffle_norm=False: LayerNorm(1152) BEFORE 2x2 concat)
        layer_norm_rows(
            &hidden,
            &self.merger.norm.weight,
            &self.merger.norm.bias,
            h,
            cfg.layer_norm_eps,
            &mut norm_buf,
        );
        let num_tokens = seq_len / merge_sq;
        let merged_h = cfg.merged_hidden_size();
        let mut merger_mid = vec![0.0_f32; num_tokens * merged_h];
        self.merger
            .fc1
            .forward(&norm_buf, num_tokens, &mut merger_mid);
        merger_mid.par_iter_mut().for_each(|v| {
            *v = gelu_exact(*v);
        });

        let mut out_f32 = vec![0.0_f32; num_tokens * cfg.out_hidden_size];
        self.merger
            .fc2
            .forward(&merger_mid, num_tokens, &mut out_f32);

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
                let in_col = tok % m;
                let in_row = (tok / m) % m;
                let block_col = (tok / (m * m)) % blocks_w;
                let block_row = tok / (m * m * blocks_w);
                let row = block_row * m + in_row;
                let col = block_col * m + in_col;
                let y0 = row * p;
                let x0 = col * p;

                // Layout per token: [C=in_channels, T=temporal_patch_size, P_h, P_w]
                let channels = cfg.in_channels;
                for c in 0..channels {
                    let mean = cfg.image_mean[c];
                    let inv_std = 1.0_f32 / cfg.image_std[c];
                    let c_base = c * t_patch * p * p;
                    for dy in 0..p {
                        let y = y0 + dy;
                        let row_off = (y * width + x0) * channels + c;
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
                let in_col = tok % merge;
                let in_row = (tok / merge) % merge;
                let block_col = (tok / (merge * merge)) % blocks_w;
                let block_row = tok / (merge * merge * blocks_w);
                let row = (block_row * merge + in_row) as f32;
                let col = (block_col * merge + in_col) as f32;

                let src_h = row * side_m1 / denom_h;
                let src_w = col * side_m1 / denom_w;
                let fh = src_h.floor();
                let fw = src_w.floor();
                let h0 = (fh as usize).min(side - 1);
                let w0 = (fw as usize).min(side - 1);
                let h1 = (h0 + 1).min(side - 1);
                let w1 = (w0 + 1).min(side - 1);
                let dh = src_h - fh;
                let dw = src_w - fw;
                let w00 = (1.0 - dh) * (1.0 - dw);
                let w01 = (1.0 - dh) * dw;
                let w10 = dh * (1.0 - dw);
                let w11 = dh * dw;

                let p00 = &pos_table[(h0 * side + w0) * h..(h0 * side + w0 + 1) * h];
                let p01 = &pos_table[(h0 * side + w1) * h..(h0 * side + w1 + 1) * h];
                let p10 = &pos_table[(h1 * side + w0) * h..(h1 * side + w0 + 1) * h];
                let p11 = &pos_table[(h1 * side + w1) * h..(h1 * side + w1 + 1) * h];

                for i in 0..h {
                    dst[i] += w00 * p00[i] + w01 * p01[i] + w10 * p10[i] + w11 * p11[i];
                }
            });
    }

    fn build_vision_rope(&self, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.config;
        let head_dim = cfg.head_dim();
        let spatial_dim = head_dim / 2; // 36
        let half_spatial = spatial_dim / 2; // 18
        let merge = cfg.spatial_merge_size;
        let blocks_w = grid_w / merge;
        let seq_len = grid_h * grid_w;

        let inv_freq: Vec<f32> = (0..half_spatial)
            .map(|k| 1.0_f32 / cfg.rope_theta.powf((2 * k) as f32 / spatial_dim as f32))
            .collect();

        let mut cos = vec![0.0_f32; seq_len * head_dim];
        let mut sin = vec![0.0_f32; seq_len * head_dim];
        for tok in 0..seq_len {
            let in_col = tok % merge;
            let in_row = (tok / merge) % merge;
            let block_col = (tok / (merge * merge)) % blocks_w;
            let block_row = tok / (merge * merge * blocks_w);
            let row = (block_row * merge + in_row) as f32;
            let col = (block_col * merge + in_col) as f32;
            let c_row = &mut cos[tok * head_dim..(tok + 1) * head_dim];
            let s_row = &mut sin[tok * head_dim..(tok + 1) * head_dim];

            for k in 0..half_spatial {
                let fh = row * inv_freq[k];
                let (sh, ch) = fh.sin_cos();
                c_row[k] = ch;
                s_row[k] = sh;
                c_row[k + spatial_dim] = ch;
                s_row[k + spatial_dim] = sh;

                let fw = col * inv_freq[k];
                let (sw, cw) = fw.sin_cos();
                c_row[half_spatial + k] = cw;
                s_row[half_spatial + k] = sw;
                c_row[spatial_dim + half_spatial + k] = cw;
                s_row[spatial_dim + half_spatial + k] = sw;
            }
        }
        (cos, sin)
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
