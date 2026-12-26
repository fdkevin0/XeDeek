//! Pure safe-Rust CPU implementation of `qwen4_moe_vision` (Qwen3-VL ViT).

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::{f32_slice_to_f16_bits, SafetensorsLoader};
use image::error::{LimitError, LimitErrorKind};
use image::imageops::{self, FilterType};
use image::{ImageError, ImageReader, Limits};
use rayon::prelude::*;

#[derive(Clone, Copy)]
enum MatmulAccum {
    Replace,
    Add,
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        for i in 0..8 {
            acc[i] = ac[i].mul_add(bc[i], acc[i]);
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum = x.mul_add(y, sum);
    }
    sum
}

#[inline]
fn sgemm_nt_4x4(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let k = a[0].len();
    let (a0, a1, a2, a3) = (&a[0][..k], &a[1][..k], &a[2][..k], &a[3][..k]);
    let (b0, b1, b2, b3) = (&b[0][..k], &b[1][..k], &b[2][..k], &b[3][..k]);
    let mut c = [[0.0_f32; 4]; 4];
    for p in 0..k {
        let va = [a0[p], a1[p], a2[p], a3[p]];
        let vb = [b0[p], b1[p], b2[p], b3[p]];
        for r in 0..4 {
            for col in 0..4 {
                c[r][col] = va[r].mul_add(vb[col], c[r][col]);
            }
        }
    }
    c
}

#[derive(Clone, Copy)]
struct SgemmNtParams<'a> {
    k: usize,
    n: usize,
    scale: f32,
    bias: Option<&'a [f32]>,
    accum: MatmulAccum,
}

/// Computes a row-block of `out = [out +] scale * (a @ b_t^T) [+ bias]`.
/// `a` is `[rows, k]` row-major, `b_t` is `[n, k]` row-major, `out` is `[rows, n]` row-major.
fn sgemm_nt_block(a: &[f32], b_t: &[f32], params: SgemmNtParams<'_>, out: &mut [f32]) {
    let SgemmNtParams {
        k,
        n,
        scale,
        bias,
        accum,
    } = params;
    let rows = out.len() / n;
    let mut r = 0;
    while r + 4 <= rows {
        let a_rows = [
            &a[r * k..(r + 1) * k],
            &a[(r + 1) * k..(r + 2) * k],
            &a[(r + 2) * k..(r + 3) * k],
            &a[(r + 3) * k..(r + 4) * k],
        ];
        let mut j = 0;
        while j + 4 <= n {
            let tile = sgemm_nt_4x4(
                a_rows,
                [
                    &b_t[j * k..(j + 1) * k],
                    &b_t[(j + 1) * k..(j + 2) * k],
                    &b_t[(j + 2) * k..(j + 3) * k],
                    &b_t[(j + 3) * k..(j + 4) * k],
                ],
            );
            for (dr, tile_row) in tile.iter().enumerate() {
                let dst = &mut out[(r + dr) * n + j..(r + dr) * n + j + 4];
                for col in 0..4 {
                    let val = tile_row[col] * scale + bias.map_or(0.0, |b| b[j + col]);
                    match accum {
                        MatmulAccum::Replace => dst[col] = val,
                        MatmulAccum::Add => dst[col] += val,
                    }
                }
            }
            j += 4;
        }
        while j < n {
            let b_row = &b_t[j * k..(j + 1) * k];
            let bias_j = bias.map_or(0.0, |b| b[j]);
            for dr in 0..4 {
                let val = dot_f32(&a[(r + dr) * k..(r + dr + 1) * k], b_row) * scale + bias_j;
                let dst = &mut out[(r + dr) * n + j];
                match accum {
                    MatmulAccum::Replace => *dst = val,
                    MatmulAccum::Add => *dst += val,
                }
            }
            j += 1;
        }
        r += 4;
    }
    while r < rows {
        let a_row = &a[r * k..(r + 1) * k];
        let dst_row = &mut out[r * n..(r + 1) * n];
        for (j, (dst, b_row)) in dst_row.iter_mut().zip(b_t.chunks_exact(k)).enumerate() {
            let val = dot_f32(a_row, b_row) * scale + bias.map_or(0.0, |b| b[j]);
            match accum {
                MatmulAccum::Replace => *dst = val,
                MatmulAccum::Add => *dst += val,
            }
        }
        r += 1;
    }
}

/// Computes `out = a @ b` sequentially (`a`: `[m, k]`, `b`: `[k, n]`, `out`: `[m, n]`, row-major).
fn sgemm_nn_seq(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    out.fill(0.0);
    for (a_row, c_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)).take(m) {
        for (&a_ik, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (c_ij, &b_kj) in c_row.iter_mut().zip(b_row) {
                *c_ij = a_ik.mul_add(b_kj, *c_ij);
            }
        }
    }
}

const MAX_DECODE_IMAGE_DIM: u32 = 8192;
const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

fn image_reader_bounded(bytes: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>, VisionError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(ImageError::IoError)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_IMAGE_DIM);
    limits.max_image_height = Some(MAX_DECODE_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    Ok(reader)
}

fn decode_image_bounded(bytes: &[u8]) -> Result<image::DynamicImage, VisionError> {
    Ok(image_reader_bounded(bytes)?.decode()?)
}

/// Computes the deterministic 128-bit XXH3 content hash over raw encoded image bytes.
#[must_use]
pub fn vision_content_hash(bytes: &[u8]) -> [u8; 16] {
    xxhash_rust::xxh3::xxh3_128(bytes).to_le_bytes()
}

/// Header-only image dimensions, `smart_resize` geometry, and content hash (zero pixel decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageHeaderMeta {
    /// Original unresized width parsed from the image header.
    pub orig_width: u32,
    /// Original unresized height parsed from the image header.
    pub orig_height: u32,
    /// Resized width after `smart_resize` (multiple of `cfg.resize_factor()`).
    pub resized_width: usize,
    /// Resized height after `smart_resize` (multiple of `cfg.resize_factor()`).
    pub resized_height: usize,
    /// Pre-merge ViT patch grid `[1, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// Merged visual token count emitted to the LLM.
    pub num_tokens: usize,
    /// 128-bit XXH3 content hash of the raw encoded image bytes.
    pub content_hash: [u8; 16],
}

/// Parses image dimensions from headers only (PNG/JPEG/WebP), validates decode limits and
/// `smart_resize` invariants, and computes the exact visual token count and XXH3-128 content hash.
pub fn inspect_image_header(
    bytes: &[u8],
    cfg: &VisionConfig,
) -> Result<ImageHeaderMeta, VisionError> {
    cfg.validate()?;
    let (orig_width, orig_height) = image_reader_bounded(bytes)?.into_dimensions()?;
    if orig_width == 0 || orig_height == 0 {
        return Err(VisionError::InvalidImageDimensions {
            height: orig_height as usize,
            width: orig_width as usize,
        });
    }
    if orig_width > MAX_DECODE_IMAGE_DIM || orig_height > MAX_DECODE_IMAGE_DIM {
        return Err(VisionError::ImageDecode(ImageError::Limits(
            LimitError::from_kind(LimitErrorKind::DimensionError),
        )));
    }
    let (resized_height, resized_width) = smart_resize(
        orig_height as usize,
        orig_width as usize,
        cfg.resize_factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;
    let grid_h = resized_height / cfg.patch_size;
    let grid_w = resized_width / cfg.patch_size;
    let num_tokens = (grid_h / cfg.spatial_merge_size) * (grid_w / cfg.spatial_merge_size);
    Ok(ImageHeaderMeta {
        orig_width,
        orig_height,
        resized_width,
        resized_height,
        grid_thw: [1, grid_h as u32, grid_w as u32],
        num_tokens,
        content_hash: vision_content_hash(bytes),
    })
}

use crate::vision::config::{smart_resize, VisionConfig};
use crate::vision::error::VisionError;

/// Output of [`CpuVisionEncoder::encode_image_bytes`] / [`CpuVisionEncoder::encode_rgb_pixels`].
#[derive(Debug, Clone, PartialEq)]
pub struct VisionEmbedding {
    /// Merged visual token embeddings in IEEE-754 FP16 (`[num_tokens, out_hidden_size]`).
    pub embeddings_f16: Arc<[u16]>,
    /// Number of visual tokens emitted to the LLM (`grid_t * (grid_h / 2) * (grid_w / 2)`).
    pub num_tokens: usize,
    /// Raw pre-merge ViT patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [u32; 3],
    /// End-to-end CPU encode latency in milliseconds.
    pub encode_ms: f64,
}

impl VisionEmbedding {
    /// Approximate heap byte size of the FP16 embedding payload (`embeddings_f16.len() * 2`).
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        self.embeddings_f16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
    }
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
    fn forward(&self, x: &[f32], m: usize, out: &mut [f32], accum: MatmulAccum) {
        debug_assert_eq!(x.len(), m * self.in_features);
        debug_assert_eq!(out.len(), m * self.out_features);
        let k = self.in_features;
        let n = self.out_features;
        let row_block = 4;
        out.par_chunks_mut(row_block * n)
            .enumerate()
            .for_each(|(blk_idx, out_chunk)| {
                let row_start = blk_idx * row_block;
                let rows = out_chunk.len() / n;
                let a_chunk = &x[row_start * k..(row_start + rows) * k];
                sgemm_nt_block(
                    a_chunk,
                    &self.weight,
                    SgemmNtParams {
                        k,
                        n,
                        scale: 1.0_f32,
                        bias: Some(&self.bias),
                        accum,
                    },
                    out_chunk,
                );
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

struct VitScratch {
    norm_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_buf: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    seq_len: usize,
    attn_scale: f32,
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
        self.encode_image_bytes_cancellable(bytes, || false)
    }

    /// Decodes and encodes image bytes while cooperatively polling `is_cancelled` before decode,
    /// before patchify, and at the top of every ViT block.
    pub fn encode_image_bytes_cancellable(
        &self,
        bytes: &[u8],
        is_cancelled: impl Fn() -> bool + Sync,
    ) -> Result<VisionEmbedding, VisionError> {
        if is_cancelled() {
            return Err(VisionError::Cancelled);
        }
        let t0 = Instant::now();
        let dyn_img = decode_image_bounded(bytes)?;
        if is_cancelled() {
            return Err(VisionError::Cancelled);
        }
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

        let mut emb = self.encode_rgb_pixels_cancellable(
            resized.as_raw(),
            target_h,
            target_w,
            &is_cancelled,
        )?;
        emb.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(emb)
    }

    fn compute_vit_attention_head(
        &self,
        qkv_buf: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        head: usize,
        seq_len: usize,
        attn_scale: f32,
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let head_dim = self.config.head_dim();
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
        sgemm_nt_block(
            &q_h,
            &k_h,
            SgemmNtParams {
                k: head_dim,
                n: seq_len,
                scale: attn_scale,
                bias: None,
                accum: MatmulAccum::Replace,
            },
            &mut scores,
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
        sgemm_nn_seq(&scores, &v_h, seq_len, seq_len, head_dim, &mut out_h);
        out_h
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
        self.encode_rgb_pixels_cancellable(rgb_u8, height, width, || false)
    }

    fn run_vit_block(
        &self,
        blk: &VisionBlockWeights,
        hidden: &mut [f32],
        scratch: &mut VitScratch,
    ) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        blk.norm1
            .apply(hidden, cfg.layer_norm_eps, &mut scratch.norm_buf);
        blk.qkv.forward(
            &scratch.norm_buf,
            scratch.seq_len,
            &mut scratch.qkv_buf,
            MatmulAccum::Replace,
        );

        // Multi-head bidirectional self-attention across heads in parallel.
        // Each head computes Q_h @ K_h^T * scale -> softmax -> probs @ V_h sequentially
        // so rayon parallelizes cleanly across heads without nested pool contention.
        let head_outputs: Vec<Vec<f32>> = (0..cfg.num_heads)
            .into_par_iter()
            .map(|head| {
                self.compute_vit_attention_head(
                    &scratch.qkv_buf,
                    &scratch.rope_cos,
                    &scratch.rope_sin,
                    head,
                    scratch.seq_len,
                    scratch.attn_scale,
                )
            })
            .collect();

        // Interleave [num_heads][seq_len, head_dim] -> [seq_len, hidden_size]
        scratch
            .attn_out
            .par_chunks_exact_mut(h)
            .enumerate()
            .for_each(|(tok, row)| {
                for (head, head_buf) in head_outputs.iter().enumerate() {
                    row[head * head_dim..(head + 1) * head_dim]
                        .copy_from_slice(&head_buf[tok * head_dim..(tok + 1) * head_dim]);
                }
            });

        blk.proj
            .forward(&scratch.attn_out, scratch.seq_len, hidden, MatmulAccum::Add);
        blk.norm2
            .apply(hidden, cfg.layer_norm_eps, &mut scratch.norm_buf);
        blk.mlp_fc1.forward(
            &scratch.norm_buf,
            scratch.seq_len,
            &mut scratch.mlp_buf,
            MatmulAccum::Replace,
        );
        scratch
            .mlp_buf
            .par_iter_mut()
            .for_each(|v| *v = gelu_pytorch_tanh(*v));
        blk.mlp_fc2
            .forward(&scratch.mlp_buf, scratch.seq_len, hidden, MatmulAccum::Add);
    }

    /// Encodes a pre-resized contiguous RGB `u8` buffer while cooperatively checking `is_cancelled`
    /// before patchify and at the top of every ViT block.
    pub fn encode_rgb_pixels_cancellable(
        &self,
        rgb_u8: &[u8],
        height: usize,
        width: usize,
        is_cancelled: impl Fn() -> bool + Sync,
    ) -> Result<VisionEmbedding, VisionError> {
        if is_cancelled() {
            return Err(VisionError::Cancelled);
        }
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
        let head_dim = cfg.head_dim();
        let merge = cfg.spatial_merge_size;
        let merge_sq = merge * merge;

        // 1. Patchify normalized RGB pixels in spatial-merge-block order -> [seq_len, 1536]
        let patches = self.patchify_rgb(rgb_u8, height, width, grid_h, grid_w);

        // 2. Patch embedding: [seq_len, 1536] -> [seq_len, 1152]
        let mut hidden = vec![0.0_f32; seq_len * h];
        self.patch_embed
            .forward(&patches, seq_len, &mut hidden, MatmulAccum::Replace);

        // 3. Add bilinearly-interpolated 2D learned position embeddings
        self.add_bilinear_pos_embed(&mut hidden, grid_h, grid_w);

        // 4. Precompute 2D axial vision RoPE cos/sin tables ([seq_len, head_dim])
        let (rope_cos, rope_sin) = self.build_vision_rope(grid_h, grid_w);

        let mut scratch = VitScratch {
            norm_buf: vec![0.0_f32; seq_len * h],
            qkv_buf: vec![0.0_f32; seq_len * 3 * h],
            attn_out: vec![0.0_f32; seq_len * h],
            mlp_buf: vec![0.0_f32; seq_len * cfg.intermediate_size],
            rope_cos,
            rope_sin,
            seq_len,
            attn_scale: 1.0_f32 / (head_dim as f32).sqrt(),
        };

        // 5. ViT transformer blocks (cooperatively cancellable at every block boundary)
        for blk in &self.blocks {
            if is_cancelled() {
                return Err(VisionError::Cancelled);
            }
            self.run_vit_block(blk, &mut hidden, &mut scratch);
        }
        if is_cancelled() {
            return Err(VisionError::Cancelled);
        }

        // 6. Patch Merger (use_postshuffle_norm=False: LayerNorm(1152) BEFORE 2x2 concat)
        self.merger
            .norm
            .apply(&hidden, cfg.layer_norm_eps, &mut scratch.norm_buf);
        let num_tokens = seq_len / merge_sq;
        let merged_h = cfg.merged_hidden_size();
        let mut merger_mid = vec![0.0_f32; num_tokens * merged_h];
        self.merger.fc1.forward(
            &scratch.norm_buf,
            num_tokens,
            &mut merger_mid,
            MatmulAccum::Replace,
        );
        merger_mid.par_iter_mut().for_each(|v| *v = gelu_exact(*v));

        let mut out_f32 = vec![0.0_f32; num_tokens * cfg.out_hidden_size];
        self.merger
            .fc2
            .forward(&merger_mid, num_tokens, &mut out_f32, MatmulAccum::Replace);

        let embeddings_f16: Arc<[u16]> = Arc::from(f32_slice_to_f16_bits(&out_f32));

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

    fn make_synthetic_png_ihdr(width: u32, height: u32) -> Vec<u8> {
        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&width.to_be_bytes());
        png.extend_from_slice(&height.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&0xE2B7_E5EDu32.to_be_bytes());
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IEND");
        png.extend_from_slice(&0xAE42_6082u32.to_be_bytes());
        png
    }

    fn encode_test_image(width: u32, height: u32, seed: u8, fmt: image::ImageFormat) -> Vec<u8> {
        let mut img = image::RgbImage::new(width, height);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgb([
                seed.wrapping_add((x & 0xff) as u8),
                seed.wrapping_mul(3).wrapping_add((y & 0xff) as u8),
                seed ^ 0x5A,
            ]);
        }
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, fmt)
            .expect("encode synthetic image");
        out.into_inner()
    }

    fn verify_header_parity_with_decode(bytes: &[u8], cfg: &VisionConfig) {
        let meta = inspect_image_header(bytes, cfg).expect("header inspection succeeds");
        let rgb = decode_image_bounded(bytes)
            .expect("full decode succeeds")
            .to_rgb8();
        assert_eq!(
            (meta.orig_width, meta.orig_height),
            (rgb.width(), rgb.height())
        );
        let (exp_h, exp_w) = smart_resize(
            rgb.height() as usize,
            rgb.width() as usize,
            cfg.resize_factor(),
            cfg.min_pixels,
            cfg.max_pixels,
        )
        .expect("smart_resize");
        let grid_h = exp_h / cfg.patch_size;
        let grid_w = exp_w / cfg.patch_size;
        let exp_tokens = (grid_h / cfg.spatial_merge_size) * (grid_w / cfg.spatial_merge_size);
        assert_eq!((meta.resized_height, meta.resized_width), (exp_h, exp_w));
        assert_eq!(meta.grid_thw, [1, grid_h as u32, grid_w as u32]);
        assert_eq!(meta.num_tokens, exp_tokens);
        assert_eq!(meta.content_hash, vision_content_hash(bytes));
    }

    #[test]
    fn decode_image_bounded_rejects_oversized_png_dimensions() {
        let png = make_synthetic_png_ihdr(9000, 9000);
        let err = decode_image_bounded(&png).expect_err("must reject 9000x9000 PNG bomb");
        assert!(matches!(err, VisionError::ImageDecode(_)));
    }

    #[test]
    fn inspect_image_header_matches_full_decode_across_png_jpeg_webp() {
        let cfg = VisionConfig::qwen4_35b_a3b();
        let png = encode_test_image(333, 221, 7, image::ImageFormat::Png);
        let jpg = encode_test_image(640, 480, 19, image::ImageFormat::Jpeg);
        let webp = encode_test_image(128, 96, 41, image::ImageFormat::WebP);

        verify_header_parity_with_decode(&png, &cfg);
        verify_header_parity_with_decode(&jpg, &cfg);
        verify_header_parity_with_decode(&webp, &cfg);
    }

    #[test]
    fn inspect_image_header_content_hash_distinguishes_same_resolution_images() {
        let cfg = VisionConfig::qwen4_35b_a3b();
        let img_a = encode_test_image(256, 256, 1, image::ImageFormat::Png);
        let img_b = encode_test_image(256, 256, 2, image::ImageFormat::Png);
        let meta_a = inspect_image_header(&img_a, &cfg).expect("meta A");
        let meta_b = inspect_image_header(&img_b, &cfg).expect("meta B");

        assert_eq!(meta_a.grid_thw, meta_b.grid_thw);
        assert_eq!(meta_a.num_tokens, meta_b.num_tokens);
        assert_ne!(meta_a.content_hash, meta_b.content_hash);
        assert_eq!(meta_a.content_hash, vision_content_hash(&img_a));
    }

    #[test]
    fn inspect_image_header_rejects_corrupt_oversized_zero_dim_and_extreme_aspect() {
        let cfg = VisionConfig::qwen4_35b_a3b();

        assert!(matches!(
            inspect_image_header(b"not-an-image", &cfg),
            Err(VisionError::ImageDecode(_))
        ));
        assert!(matches!(
            inspect_image_header(&make_synthetic_png_ihdr(9000, 9000), &cfg),
            Err(VisionError::ImageDecode(_))
        ));
        assert!(matches!(
            inspect_image_header(&make_synthetic_png_ihdr(0, 64), &cfg),
            Err(VisionError::InvalidImageDimensions { .. } | VisionError::ImageDecode(_))
        ));
        let extreme = encode_test_image(2010, 10, 5, image::ImageFormat::Png);
        assert!(matches!(
            inspect_image_header(&extreme, &cfg),
            Err(VisionError::AspectRatioTooLarge { .. })
        ));
    }

    #[test]
    fn sgemm_nt_block_and_nn_seq_match_exact_results() {
        // 5x2 * 5x2^T -> 5x5 exercises both 4x4 tile and remainder row/col paths.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let b_t = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0, -1.0, 2.0];
        let bias = [0.5, -0.5, 1.0, 0.0, 2.0];
        let mut out = [99.0_f32; 25];
        sgemm_nt_block(
            &a,
            &b_t,
            SgemmNtParams {
                k: 2,
                n: 5,
                scale: 0.5,
                bias: Some(&bias),
                accum: MatmulAccum::Replace,
            },
            &mut out,
        );
        // Row 0 ([1, 2]): dot = [1, 2, 3, 0, 3] -> *0.5 + bias = [1.0, 0.5, 2.5, 0.0, 3.5]
        assert_eq!(&out[0..5], &[1.0, 0.5, 2.5, 0.0, 3.5]);
        // Row 4 ([9, 10]): dot = [9, 10, 19, 8, 11] -> *0.5 + bias = [5.0, 4.5, 10.5, 4.0, 7.5]
        assert_eq!(&out[20..25], &[5.0, 4.5, 10.5, 4.0, 7.5]);

        sgemm_nt_block(
            &a,
            &b_t,
            SgemmNtParams {
                k: 2,
                n: 5,
                scale: 1.0,
                bias: None,
                accum: MatmulAccum::Add,
            },
            &mut out,
        );
        assert_eq!(&out[0..5], &[2.0, 2.5, 5.5, 0.0, 6.5]);
        assert_eq!(&out[20..25], &[14.0, 14.5, 29.5, 12.0, 18.5]);

        // NN: [2, 3] @ [3, 2] -> [2, 2]
        let p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let v = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut nn_out = [0.0_f32; 4];
        sgemm_nn_seq(&p, &v, 2, 3, 2, &mut nn_out);
        assert_eq!(nn_out, [58.0, 64.0, 139.0, 154.0]);
    }

    fn tiny_linear(out_features: usize, in_features: usize) -> LinearLayer {
        LinearLayer {
            weight: vec![0.01_f32; out_features * in_features],
            bias: vec![0.0_f32; out_features],
            in_features,
            out_features,
        }
    }

    fn tiny_layer_norm(dim: usize) -> LayerNormWeights {
        LayerNormWeights {
            weight: vec![1.0_f32; dim],
            bias: vec![0.0_f32; dim],
        }
    }

    fn tiny_test_encoder(depth: usize) -> CpuVisionEncoder {
        let config = VisionConfig {
            hidden_size: 4,
            intermediate_size: 4,
            out_hidden_size: 4,
            depth,
            num_heads: 1,
            patch_size: 2,
            spatial_merge_size: 2,
            temporal_patch_size: 1,
            in_channels: 3,
            num_position_embeddings: 4,
            min_pixels: 16,
            max_pixels: 64,
            ..VisionConfig::qwen4_35b_a3b()
        };
        let h = config.hidden_size;
        let merged_h = config.merged_hidden_size();
        let blocks = (0..depth)
            .map(|_| VisionBlockWeights {
                norm1: tiny_layer_norm(h),
                qkv: tiny_linear(3 * h, h),
                proj: tiny_linear(h, h),
                norm2: tiny_layer_norm(h),
                mlp_fc1: tiny_linear(config.intermediate_size, h),
                mlp_fc2: tiny_linear(h, config.intermediate_size),
            })
            .collect();
        CpuVisionEncoder {
            patch_embed: tiny_linear(h, config.patch_input_dim()),
            pos_embed: vec![0.0_f32; config.num_position_embeddings * h],
            blocks,
            merger: PatchMergerWeights {
                norm: tiny_layer_norm(h),
                fc1: tiny_linear(merged_h, merged_h),
                fc2: tiny_linear(config.out_hidden_size, merged_h),
            },
            config,
        }
    }

    #[test]
    fn encode_image_bytes_cancellable_aborts_immediately_and_between_vit_blocks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let enc = tiny_test_encoder(3);

        // Pre-cancelled aborts immediately before image decode (even on invalid bytes).
        assert!(matches!(
            enc.encode_image_bytes_cancellable(b"corrupt-not-decoded", || true),
            Err(VisionError::Cancelled)
        ));

        // Uncancelled encodes a tiny valid PNG to 1 merged visual token.
        let png = encode_test_image(4, 4, 11, image::ImageFormat::Png);
        let ok_emb = enc
            .encode_image_bytes_cancellable(&png, || false)
            .expect("uncancelled tiny encode");
        assert_eq!(ok_emb.num_tokens, 1);
        assert_eq!(ok_emb.grid_thw, [1, 2, 2]);

        // Cancel after entering block 0 (checks: 1=pre-decode, 2=post-decode, 3=pre-patchify, 4=block 0, 5=block 1).
        let polls = AtomicUsize::new(0);
        let mid_err =
            enc.encode_image_bytes_cancellable(&png, || polls.fetch_add(1, Ordering::AcqRel) >= 4);
        assert!(matches!(mid_err, Err(VisionError::Cancelled)));
        assert_eq!(polls.load(Ordering::Acquire), 5);
    }
}
