//! Typed, zero-disk HuggingFace Safetensors weight loaders and packers.
//!
//! Each engine family's `loader.rs` calls these functions directly in a 2-pass flow:
//! - **Pass 1 (metadata only, `< 5 ms`)**: `probe_*_dtype` inspects safetensors headers without
//!   reading weight bytes so `DeviceArena::reserve()` computes exact VRAM sizes upfront.
//! - **Pass 2 (layer-by-layer streaming, `O(1 layer)` transient RAM)**: `load_*` reads one layer's
//!   tensors via parallel `pread`, losslessly bit-repacks or quantizes them with `rayon`, and
//!   returns typed Rust structs ready for immediate H2D upload.

use std::fs::File;
use std::path::Path;

use bytemuck::cast_slice;
use half::f16;
use rayon::prelude::*;
use xedeek_core::quant::nvfp4::{
    dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up, Nvfp4G16Spec,
};
use xedeek_core::quant::w4a16::{dequantize_unpack_w4a16_g128, W4A16G128Spec};
use xedeek_core::TensorDType;

use crate::config_parse::{HfPleDtype, HfPleMeta, PleRamQuant};
use crate::prequant::{
    deinterleave_nvfp4_q_gate, deinterleave_w4a16_q_gate, load_linear_as_w4a16, load_nvfp4_matrix,
    load_prequant_matrix, loader_has_nvfp4, loader_has_prequant, MoeQuantMode,
};
use crate::quant_ext::{
    align_up_u64, bf16_bytes_to_f16_bytes, bf16_bytes_to_f32, dequant_fp8_block128, fp8_e4m3fn_lut,
    gather_w4a16_rows, interleave_gate_up, interleave_w3a16_gate_up, interleave_w4a16_gate_up,
    pack_dynamic_hc, pack_ple_q8_table, pack_ple_w4a16_table, pack_real_ple_meta,
    pack_real_ple_proj, quantize_pack_q8_g128, quantize_pack_q8_g128_bf16,
    quantize_pack_w3a16_g64_mse15, quantize_pack_w4a16_g128, quantize_pack_w4a16_g128_bf16,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

/// Typed packed linear projection ready for direct GPU upload.
#[derive(Debug, Clone)]
pub enum PackedLinear {
    /// Symmetric `W4A16_G128` tiled weights + FP16 group-128 scales.
    W4a16 {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` weights.
        qw: Vec<u32>,
        /// FP16 group scales.
        sc: Vec<u16>,
    },
    /// Symmetric `Q8_0` group-128 tiled weights + FP16 group-128 scales.
    Q8 {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` weights.
        qw: Vec<u32>,
        /// FP16 group scales.
        sc: Vec<u16>,
    },
    /// Lossless `NVFP4_G16` tiled nibbles + FP8 E4M3FN group-16 scales + FP32 global scale(s).
    Nvfp4 {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` E2M1 nibble words.
        qw: Vec<u32>,
        /// FP8 E4M3FN group-16 scales.
        sc: Vec<u8>,
        /// Per-part FP32 global scales (1 for single linear, 2 for gate+up, 3 for QKV).
        global_scales: Vec<f32>,
    },
}

impl PackedLinear {
    /// Packed [`TensorDType`] discriminant.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        match self {
            Self::W4a16 { .. } => TensorDType::W4A16G128,
            Self::Q8 { .. } => TensorDType::Q8_0,
            Self::Nvfp4 { .. } => TensorDType::Nvfp4G16,
        }
    }

    /// Output row count (`N`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::W4a16 { rows, .. } | Self::Q8 { rows, .. } | Self::Nvfp4 { rows, .. } => *rows,
        }
    }

    /// Input column count (`K`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::W4a16 { cols, .. } | Self::Q8 { cols, .. } | Self::Nvfp4 { cols, .. } => *cols,
        }
    }

    /// Raw little-endian quantized weight bytes.
    #[must_use]
    pub fn qweight_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { qw, .. } | Self::Q8 { qw, .. } | Self::Nvfp4 { qw, .. } => cast_slice(qw),
        }
    }

    /// Raw little-endian group scale bytes.
    #[must_use]
    pub fn scale_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { sc, .. } | Self::Q8 { sc, .. } => cast_slice(sc),
            Self::Nvfp4 { sc, .. } => sc,
        }
    }

    /// Scalar FP32 global scale (`1.0` for non-NVFP4 projections).
    #[must_use]
    pub fn global_scale(&self) -> f32 {
        match self {
            Self::Nvfp4 { global_scales, .. } => global_scales.first().copied().unwrap_or(1.0),
            _ => 1.0,
        }
    }

    /// Three-part `[q, k, v]` FP32 global scales (`[1.0; 3]` for non-NVFP4).
    #[must_use]
    pub fn qkv_global_scales(&self) -> [f32; 3] {
        match self {
            Self::Nvfp4 { global_scales, .. } if global_scales.len() >= 3 => {
                [global_scales[0], global_scales[1], global_scales[2]]
            }
            Self::Nvfp4 { global_scales, .. } => {
                let g = global_scales.first().copied().unwrap_or(1.0);
                [g, g, g]
            }
            _ => [1.0; 3],
        }
    }

    /// Two-part `[gate, up]` FP32 global scales (`[1.0; 2]` for non-NVFP4).
    #[must_use]
    pub fn gate_up_global_scales(&self) -> [f32; 2] {
        match self {
            Self::Nvfp4 { global_scales, .. } if global_scales.len() >= 2 => {
                [global_scales[0], global_scales[1]]
            }
            Self::Nvfp4 { global_scales, .. } => {
                let g = global_scales.first().copied().unwrap_or(1.0);
                [g, g]
            }
            _ => [1.0; 2],
        }
    }
}

/// Typed packed MoE expert bank for one layer (`num_experts` experts contiguous by expert ID).
#[derive(Debug, Clone)]
pub enum PackedExpertBank {
    /// Symmetric `W4A16_G128` expert weights (`[E, rows_per_expert, cols]`).
    W4a16 {
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert (`2*I` for gate_up, `H` for down).
        rows_per_expert: usize,
        /// Input width (`H` for gate_up, `I` for down).
        cols: usize,
        /// Packed tiled `u32` weights (`E * qw_u32_per_expert`).
        qw: Vec<u32>,
        /// FP16 group-128 scales (`E * sc_f16_per_expert`).
        sc: Vec<u16>,
    },
    /// Symmetric `W3A16_G64` split-plane expert weights (`[E, rows_per_expert, cols]`).
    W3a16 {
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert.
        rows_per_expert: usize,
        /// Input width.
        cols: usize,
        /// Packed tiled `u32` weights.
        qw: Vec<u32>,
        /// FP16 group-64 scales.
        sc: Vec<u16>,
    },
    /// Lossless `NVFP4_G16` expert weights (`[E, rows_per_expert, cols]`).
    Nvfp4 {
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert.
        rows_per_expert: usize,
        /// Input width.
        cols: usize,
        /// Packed tiled `u32` E2M1 nibble words.
        qw: Vec<u32>,
        /// FP8 E4M3FN group-16 scales.
        sc: Vec<u8>,
        /// Per-expert FP32 global scales (`[E, 2]` for gate_up `[g, u]`, `[E]` for down).
        global_scales: Vec<f32>,
    },
}

impl PackedExpertBank {
    /// Packed [`TensorDType`] discriminant.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        match self {
            Self::W4a16 { .. } => TensorDType::W4A16G128,
            Self::W3a16 { .. } => TensorDType::W3A16G64,
            Self::Nvfp4 { .. } => TensorDType::Nvfp4G16,
        }
    }

    /// Raw little-endian quantized weight bytes across all experts.
    #[must_use]
    pub fn qweight_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { qw, .. } | Self::W3a16 { qw, .. } | Self::Nvfp4 { qw, .. } => {
                cast_slice(qw)
            }
        }
    }

    /// Raw little-endian group scale bytes across all experts.
    #[must_use]
    pub fn scale_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { sc, .. } | Self::W3a16 { sc, .. } => cast_slice(sc),
            Self::Nvfp4 { sc, .. } => sc,
        }
    }

    /// Per-expert FP32 global scales (`empty` for non-NVFP4).
    #[must_use]
    pub fn global_scales(&self) -> &[f32] {
        match self {
            Self::Nvfp4 { global_scales, .. } => global_scales,
            _ => &[],
        }
    }
}

pub use crate::quant_ext::{DynamicHcPacked, PleMetaPacked, PleProjPacked};

/// Metadata-only Pass-1 probe returning the effective packed [`TensorDType`] of `prefix` without
/// reading any weight bytes.
#[must_use]
pub fn probe_linear_dtype(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    if loader_has_nvfp4(loader, prefix) {
        TensorDType::Nvfp4G16
    } else if loader_has_prequant(loader, prefix) {
        TensorDType::W4A16G128
    } else {
        fallback_dtype
    }
}

/// Metadata-only Pass-1 probe for a fused `(Q, K, V)` projection.
#[must_use]
pub fn probe_qkv_dtype(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    if loader_has_nvfp4(loader, q_prefix)
        && loader_has_nvfp4(loader, k_prefix)
        && loader_has_nvfp4(loader, v_prefix)
    {
        TensorDType::Nvfp4G16
    } else if loader_has_prequant(loader, q_prefix)
        || loader_has_prequant(loader, k_prefix)
        || loader_has_prequant(loader, v_prefix)
    {
        TensorDType::W4A16G128
    } else {
        fallback_dtype
    }
}

/// Metadata-only Pass-1 probe for a fused `(gate, up)` projection.
#[must_use]
pub fn probe_gate_up_dtype(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    if loader_has_nvfp4(loader, gate_prefix) && loader_has_nvfp4(loader, up_prefix) {
        TensorDType::Nvfp4G16
    } else if loader_has_prequant(loader, gate_prefix) || loader_has_prequant(loader, up_prefix) {
        TensorDType::W4A16G128
    } else {
        fallback_dtype
    }
}

/// Metadata-only Pass-1 probe for layer `layer`'s MoE routed expert `(gate_up, down)` dtypes.
#[must_use]
pub fn probe_expert_dtypes(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    moe_quant: MoeQuantMode,
) -> (TensorDType, TensorDType) {
    let e0_gate = format!("{layer_prefix}{layer}.mlp.experts.0.gate_proj");
    let e0_down = format!("{layer_prefix}{layer}.mlp.experts.0.down_proj");
    let gu = if loader_has_nvfp4(loader, &e0_gate) {
        TensorDType::Nvfp4G16
    } else {
        moe_quant.gate_up_dtype()
    };
    let dn = if loader_has_nvfp4(loader, &e0_down) {
        TensorDType::Nvfp4G16
    } else {
        moe_quant.down_dtype()
    };
    (gu, dn)
}

/// Converts a slice of `f32` values into IEEE-754 FP16 bits in parallel via `rayon`.
#[must_use]
pub fn f32_slice_to_f16_bits(vals: &[f32]) -> Vec<u16> {
    vals.par_iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect()
}

fn dequant_fp8_tensor_with_scale(
    raw: &[u8],
    w_shape: &[usize],
    scale_shape: &[usize],
    scales: &[f32],
    key: &str,
) -> Result<Vec<f32>, HfError> {
    let numel: usize = w_shape.iter().product();
    if raw.len() != numel {
        return Err(HfError::InvalidShape(format!(
            "F8_E4M3 byte length {} mismatch for {key} ({w_shape:?})",
            raw.len()
        )));
    }
    if scales.len() == 1 {
        let lut = fp8_e4m3fn_lut();
        let s = scales[0];
        let mut out = vec![0.0f32; numel];
        out.par_chunks_mut(65_536)
            .zip(raw.par_chunks(65_536))
            .for_each(|(dst, src)| {
                for (&b, d) in src.iter().zip(dst.iter_mut()) {
                    *d = lut[usize::from(b)] * s;
                }
            });
        return Ok(out);
    }
    if w_shape.len() == 2 {
        let (rows, cols) = (w_shape[0], w_shape[1]);
        if scale_shape.len() == 2 && scale_shape[0] > 0 && scale_shape[1] > 0 {
            let (sb_r, sb_c) = (scale_shape[0], scale_shape[1]);
            let (br, bc) = (rows.div_ceil(sb_r), cols.div_ceil(sb_c));
            if rows.div_ceil(br) == sb_r && cols.div_ceil(bc) == sb_c {
                if (br, bc) == (128, 128) {
                    return dequant_fp8_block128(raw, scales, rows, cols);
                }
                return dequant_fp8_block_generic(raw, scales, rows, cols, (br, bc));
            }
        }
        if scale_shape.len() == 1 && scale_shape[0] == rows && cols > 0 {
            return dequant_fp8_block_generic(raw, scales, rows, cols, (1, cols));
        }
    }
    Err(HfError::InvalidShape(format!(
        "unsupported FP8 scale shape {scale_shape:?} for {key} ({w_shape:?})"
    )))
}

fn find_fp8_scale_key(loader: &SafetensorsLoader, prefix: &str) -> Option<String> {
    let inv = format!("{prefix}.weight_scale_inv");
    if loader.has(&inv) {
        return Some(inv);
    }
    let sc = format!("{prefix}.weight_scale");
    if loader.has(&sc) {
        return Some(sc);
    }
    None
}

fn load_f32_or_fp8_inferred(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    let w_key = format!("{prefix}.weight");
    if let Some(s_key) = find_fp8_scale_key(loader, prefix) {
        let (w_info, w_raw) = loader.load_raw_bytes(&w_key)?;
        if w_info.dtype == "F8_E4M3" {
            let (s_shape, scales) = loader.load_f32(&s_key)?;
            let vals =
                dequant_fp8_tensor_with_scale(&w_raw, &w_info.shape, &s_shape, &scales, &w_key)?;
            return Ok((w_info.shape, vals));
        }
    }
    loader.load_f32(&w_key)
}

fn load_linear_or_fp8_f32(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    if loader_has_prequant(loader, prefix) {
        let m = load_linear_as_w4a16(loader, prefix)?;
        let vals = dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?;
        return Ok((vec![m.rows, m.cols], vals));
    }
    load_f32_or_fp8_inferred(loader, prefix)
}

/// Loads a float weight tensor (`<prefix>.weight`), transparently dequantizing blockwise FP8
/// (`<prefix>.weight` `F8_E4M3` + `<prefix>.weight_scale_inv`) if present.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, invalid shapes, or I/O failures.
fn load_f32_or_fp8(
    loader: &SafetensorsLoader,
    prefix: &str,
    fp8_block: (usize, usize),
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.weight_scale_inv");
    if loader.has(&s_key) {
        let (w_info, w_raw) = loader.load_raw_bytes(&w_key)?;
        if w_info.dtype == "F8_E4M3" && w_info.shape.len() == 2 {
            let (_, scales) = loader.load_f32(&s_key)?;
            let f32_mat = if fp8_block == (128, 128) {
                dequant_fp8_block128(&w_raw, &scales, w_info.shape[0], w_info.shape[1])?
            } else {
                dequant_fp8_block_generic(
                    &w_raw,
                    &scales,
                    w_info.shape[0],
                    w_info.shape[1],
                    fp8_block,
                )?
            };
            return Ok((w_info.shape, f32_mat));
        }
    }
    loader.load_f32(&w_key)
}

fn dequant_fp8_block_generic(
    w_u8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    (br, bc): (usize, usize),
) -> Result<Vec<f32>, HfError> {
    let sb_c = cols.div_ceil(bc);
    let sb_r = rows.div_ceil(br);
    if w_u8.len() != rows * cols || scales.len() != sb_r * sb_c {
        return Err(HfError::InvalidShape(format!(
            "FP8 generic block shape mismatch: w=({rows},{cols}) scales={} block=({br},{bc})",
            scales.len()
        )));
    }
    let lut = fp8_e4m3fn_lut();
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let srow = &scales[(r / br) * sb_c..((r / br) + 1) * sb_c];
        let src = &w_u8[r * cols..(r + 1) * cols];
        for (c, d) in dst.iter_mut().enumerate() {
            *d = lut[usize::from(src[c])] * srow[c / bc];
        }
    });
    Ok(out)
}

/// Loads one linear projection from `loader` at `prefix`, returning a typed [`PackedLinear`].
///
/// Dispatch order:
/// 1. Lossless NVIDIA ModelOpt `NVFP4_G16` if `<prefix>.weight_scale_2` triplet is present.
/// 2. Lossless pre-quantized `W4A16_G128` (AutoRound / GPTQ-sym / `compressed-tensors`).
/// 3. Float / blockwise FP8 weight quantized on-the-fly into `fallback_dtype` (`W4A16G128` or `Q8_0`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, unsupported dtypes, or invalid shapes.
pub fn load_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    if loader_has_nvfp4(loader, prefix) {
        let m = load_nvfp4_matrix(loader, prefix)?;
        return Ok(PackedLinear::Nvfp4 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
            global_scales: vec![m.global_scale],
        });
    }
    if loader_has_prequant(loader, prefix) {
        let m = load_linear_as_w4a16(loader, prefix)?;
        return Ok(PackedLinear::W4a16 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
        });
    }
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.weight_scale_inv");
    if !loader.has(&s_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        if info.dtype == "BF16"
            && info.shape.len() == 2
            && matches!(fallback_dtype, TensorDType::W4A16G128 | TensorDType::Q8_0)
        {
            let (raw_info, raw_bf16) = loader.load_raw_bytes(&w_key)?;
            return pack_bf16_linear(
                &raw_bf16,
                raw_info.shape[0],
                raw_info.shape[1],
                fallback_dtype,
            );
        }
    }
    let (shape, w_f32) = load_f32_or_fp8(loader, prefix, fp8_block)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D linear weight for {prefix}.weight, got {shape:?}"
        )));
    }
    pack_f32_linear(&w_f32, shape[0], shape[1], fallback_dtype)
}

pub(crate) fn pack_bf16_linear(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    match dtype {
        TensorDType::W4A16G128 => {
            let (qw, sc) = quantize_pack_w4a16_g128_bf16(raw_bf16, rows, cols)?;
            Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
        }
        TensorDType::Q8_0 => {
            let (qw, sc) = quantize_pack_q8_g128_bf16(raw_bf16, rows, cols)?;
            Ok(PackedLinear::Q8 { rows, cols, qw, sc })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported dense linear target dtype {other:?}"
        ))),
    }
}

/// Quantizes a row-major FP32 matrix `[rows, cols]` into [`PackedLinear`] (`W4A16G128` or `Q8_0`).
///
/// # Errors
///
/// Returns [`HfError`] on unsupported target dtype or invalid shape.
pub fn pack_f32_linear(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    match dtype {
        TensorDType::W4A16G128 => {
            let (qw, sc) = quantize_pack_w4a16_g128(w_f32, rows, cols)?;
            Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
        }
        TensorDType::Q8_0 => {
            let (qw, sc) = quantize_pack_q8_g128(w_f32, rows, cols)?;
            Ok(PackedLinear::Q8 { rows, cols, qw, sc })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported dense linear target dtype {other:?}"
        ))),
    }
}

/// Loads and fuses three projections (`q_prefix`, `k_prefix`, `v_prefix`) along output rows
/// (`Q || K || V`) with zero dequantization when pre-quantized (`W4A16` or `NVFP4_G16`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, mixed formats across Q/K/V, or shape mismatch.
pub fn load_fused_qkv(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let (q, (k, v)) = rayon::join(
        || load_linear(loader, q_prefix, fallback_dtype, fp8_block),
        || {
            rayon::join(
                || load_linear(loader, k_prefix, fallback_dtype, fp8_block),
                || load_linear(loader, v_prefix, fallback_dtype, fp8_block),
            )
        },
    );
    concat_packed_linears(&[q?, k?, v?])
}

/// Concatenates packed linear matrices along output rows (preserving `W4A16` or `NVFP4_G16` losslessly).
///
/// # Errors
///
/// Returns [`HfError`] on empty input, mixed dtypes, or column mismatch.
pub fn concat_packed_linears(parts: &[PackedLinear]) -> Result<PackedLinear, HfError> {
    let Some(first) = parts.first() else {
        return Err(HfError::InvalidShape(
            "concat_packed_linears requires at least one matrix".into(),
        ));
    };
    match first {
        PackedLinear::W4a16 {
            cols: expected_cols,
            ..
        } => {
            let cols = *expected_cols;
            let (mut rows, mut qw_len, mut sc_len) = (0usize, 0usize, 0usize);
            for p in parts {
                let PackedLinear::W4a16 {
                    rows: r,
                    cols: c,
                    qw,
                    sc,
                } = p
                else {
                    return Err(HfError::InvalidInput(format!(
                        "mixed dtypes in concat_packed_linears: W4a16 vs {:?}",
                        p.dtype()
                    )));
                };
                if *c != cols {
                    return Err(HfError::InvalidShape(format!(
                        "concat_packed_linears column mismatch: expected {cols}, got {c}"
                    )));
                }
                rows += *r;
                qw_len += qw.len();
                sc_len += sc.len();
            }
            let mut qw = Vec::with_capacity(qw_len);
            let mut sc = Vec::with_capacity(sc_len);
            for p in parts {
                if let PackedLinear::W4a16 { qw: q, sc: s, .. } = p {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
        }
        PackedLinear::Nvfp4 {
            cols: expected_cols,
            ..
        } => {
            let cols = *expected_cols;
            let (mut rows, mut qw_len, mut sc_len) = (0usize, 0usize, 0usize);
            for p in parts {
                let PackedLinear::Nvfp4 {
                    rows: r,
                    cols: c,
                    qw,
                    sc,
                    ..
                } = p
                else {
                    return Err(HfError::InvalidInput(format!(
                        "mixed dtypes in concat_packed_linears: Nvfp4 vs {:?}",
                        p.dtype()
                    )));
                };
                if *c != cols {
                    return Err(HfError::InvalidShape(format!(
                        "concat_packed_linears column mismatch: expected {cols}, got {c}"
                    )));
                }
                rows += *r;
                qw_len += qw.len();
                sc_len += sc.len();
            }
            let mut qw = Vec::with_capacity(qw_len);
            let mut sc = Vec::with_capacity(sc_len);
            let mut global_scales = Vec::with_capacity(parts.len());
            for p in parts {
                if let PackedLinear::Nvfp4 {
                    qw: q,
                    sc: s,
                    global_scales: gs,
                    ..
                } = p
                {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                    global_scales.push(gs.first().copied().unwrap_or(1.0));
                }
            }
            Ok(PackedLinear::Nvfp4 {
                rows,
                cols,
                qw,
                sc,
                global_scales,
            })
        }
        PackedLinear::Q8 { .. } => Err(HfError::UnsupportedDtype(
            "concat_packed_linears does not support Q8_0 row concatenation".into(),
        )),
    }
}

/// Loads `self_attn.q_proj` (`[n_heads, 2, head_dim, hidden]`) and de-interleaves it into
/// `(Q [n_heads * head_dim, hidden], AttnOutGate [n_heads * head_dim, hidden])` losslessly for
/// `NVFP4_G16` and `W4A16_G128`, or in FP32 before quantization for float/FP8 checkpoints.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or shape mismatches.
pub fn load_deinterleaved_q_gate(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    n_heads: usize,
    head_dim: usize,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<(PackedLinear, PackedLinear), HfError> {
    if loader_has_nvfp4(loader, q_prefix) {
        let m = load_nvfp4_matrix(loader, q_prefix)?;
        let (q, g) = deinterleave_nvfp4_q_gate(&m, n_heads, head_dim)?;
        return Ok((
            PackedLinear::Nvfp4 {
                rows: q.rows,
                cols: q.cols,
                qw: q.qw,
                sc: q.sc,
                global_scales: vec![q.global_scale],
            },
            PackedLinear::Nvfp4 {
                rows: g.rows,
                cols: g.cols,
                qw: g.qw,
                sc: g.sc,
                global_scales: vec![g.global_scale],
            },
        ));
    }
    if loader_has_prequant(loader, q_prefix) {
        let m = load_linear_as_w4a16(loader, q_prefix)?;
        let (q, g) = deinterleave_w4a16_q_gate(&m, n_heads, head_dim)?;
        return Ok((
            PackedLinear::W4a16 {
                rows: q.rows,
                cols: q.cols,
                qw: q.qw,
                sc: q.sc,
            },
            PackedLinear::W4a16 {
                rows: g.rows,
                cols: g.cols,
                qw: g.qw,
                sc: g.sc,
            },
        ));
    }

    let (shape, q_f32) = load_f32_or_fp8(loader, q_prefix, fp8_block)?;
    let q_dim = n_heads * head_dim;
    if shape.len() != 2 || shape[0] != 2 * q_dim {
        return Err(HfError::InvalidShape(format!(
            "q_proj {q_prefix} shape {shape:?} expected [{}, hidden]",
            2 * q_dim
        )));
    }
    let hidden = shape[1];
    let head_elems = head_dim * hidden;
    let mut w_q = Vec::with_capacity(q_dim * hidden);
    let mut w_g = Vec::with_capacity(q_dim * hidden);
    for h in 0..n_heads {
        let base = h * 2 * head_elems;
        w_q.extend_from_slice(&q_f32[base..base + head_elems]);
        w_g.extend_from_slice(&q_f32[base + head_elems..base + 2 * head_elems]);
    }
    Ok((
        pack_f32_linear(&w_q, q_dim, hidden, fallback_dtype)?,
        pack_f32_linear(&w_g, q_dim, hidden, fallback_dtype)?,
    ))
}

/// Loads `(gate_proj, up_proj)` and interleaves rows `[g0, u0, g1, u1, ...]` losslessly for
/// `NVFP4_G16` and `W4A16_G128`, or in FP32 before quantization for float/FP8 checkpoints.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, mixed formats, or shape mismatches.
pub fn load_fused_gate_up(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    if loader_has_nvfp4(loader, gate_prefix) && loader_has_nvfp4(loader, up_prefix) {
        let g = load_nvfp4_matrix(loader, gate_prefix)?;
        let u = load_nvfp4_matrix(loader, up_prefix)?;
        if g.rows != u.rows || g.cols != u.cols {
            return Err(HfError::InvalidShape(format!(
                "gate ({},{}) != up ({},{})",
                g.rows, g.cols, u.rows, u.cols
            )));
        }
        let (qw, sc) = interleave_nvfp4_gate_up(&g.qw, &g.sc, &u.qw, &u.sc, g.rows, g.cols)?;
        return Ok(PackedLinear::Nvfp4 {
            rows: 2 * g.rows,
            cols: g.cols,
            qw,
            sc,
            global_scales: vec![g.global_scale, u.global_scale],
        });
    }
    if loader_has_prequant(loader, gate_prefix) && loader_has_prequant(loader, up_prefix) {
        let (g, u) = rayon::join(
            || load_linear_as_w4a16(loader, gate_prefix),
            || load_linear_as_w4a16(loader, up_prefix),
        );
        let (g, u) = (g?, u?);
        if g.rows != u.rows || g.cols != u.cols {
            return Err(HfError::InvalidShape(format!(
                "gate ({},{}) != up ({},{})",
                g.rows, g.cols, u.rows, u.cols
            )));
        }
        let (qw, sc) = interleave_w4a16_gate_up(&g.qw, &g.sc, &u.qw, &u.sc, g.rows, g.cols)?;
        return Ok(PackedLinear::W4a16 {
            rows: 2 * g.rows,
            cols: g.cols,
            qw,
            sc,
        });
    }

    let (g_sh, g_f32) = load_f32_or_fp8(loader, gate_prefix, fp8_block)?;
    let (u_sh, u_f32) = load_f32_or_fp8(loader, up_prefix, fp8_block)?;
    if g_sh.len() != 2 || g_sh != u_sh {
        return Err(HfError::InvalidShape(format!(
            "gate {g_sh:?} != up {u_sh:?} for {gate_prefix}"
        )));
    }
    let gu = interleave_gate_up(&g_f32, &u_f32, g_sh[0], g_sh[1])?;
    pack_f32_linear(&gu, 2 * g_sh[0], g_sh[1], fallback_dtype)
}

/// Loads a 1D RMSNorm weight tensor as `Vec<f32>`, optionally applying the Qwen3.5/3.8/4 `+1.0` shift.
///
/// # Errors
///
/// Returns [`HfError`] if the tensor is missing or cannot be decoded as float.
pub fn load_norm_f32(
    loader: &SafetensorsLoader,
    key: &str,
    shift_plus_one: bool,
) -> Result<Vec<f32>, HfError> {
    let (_, mut vals) = loader.load_f32(key)?;
    if shift_plus_one {
        for v in &mut vals {
            *v += 1.0f32;
        }
    }
    Ok(vals)
}

/// Loads a float tensor (`BF16`/`F16`/`F32`/`F8_E4M3`) — or transparently dequantizes a
/// pre-quantized AutoRound/GPTQ/compressed-tensors `W4A16_G128` or `NVFP4_G16` linear projection
/// when `<prefix>.weight` is absent (e.g. `Qwen3.5-35B-A3B` AutoRound `linear_attn.in_proj_{a,b}`)
/// — converted to packed IEEE-754 FP16 LE bytes.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensor or decode failure.
pub fn load_tensor_f16_bytes(
    loader: &SafetensorsLoader,
    key: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    if !loader.has(key) {
        if let Some(prefix) = key.strip_suffix(".weight") {
            if loader_has_nvfp4(loader, prefix) {
                let m = load_nvfp4_matrix(loader, prefix)?;
                let vals =
                    dequantize_unpack_nvfp4_g16(&m.qw, &m.sc, m.global_scale, m.rows, m.cols)?;
                let f16_bits = f32_slice_to_f16_bits(&vals);
                return Ok((
                    vec![m.rows, m.cols],
                    cast_slice::<u16, u8>(&f16_bits).to_vec(),
                ));
            }
            if loader_has_prequant(loader, prefix) {
                let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
                let vals = dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?;
                let f16_bits = f32_slice_to_f16_bits(&vals);
                return Ok((
                    vec![m.rows, m.cols],
                    cast_slice::<u16, u8>(&f16_bits).to_vec(),
                ));
            }
        }
    }
    let (info, raw) = loader.load_raw_bytes(key)?;
    match info.dtype.as_str() {
        "F16" => {
            if !raw.len().is_multiple_of(2) || raw.len() / 2 != info.numel() {
                return Err(HfError::InvalidShape(format!(
                    "F16 byte length {} mismatch for {key} ({:?})",
                    raw.len(),
                    info.shape
                )));
            }
            Ok((info.shape, raw))
        }
        "BF16" => {
            let f16_bytes = bf16_bytes_to_f16_bytes(&raw)?;
            if f16_bytes.len() / 2 != info.numel() {
                return Err(HfError::InvalidShape(format!(
                    "BF16 elem count {} mismatch for {key} ({:?})",
                    f16_bytes.len() / 2,
                    info.shape
                )));
            }
            Ok((info.shape, f16_bytes))
        }
        "F32" => {
            if !raw.len().is_multiple_of(4) || raw.len() / 4 != info.numel() {
                return Err(HfError::InvalidShape(format!(
                    "F32 byte length {} mismatch for {key} ({:?})",
                    raw.len(),
                    info.shape
                )));
            }
            let quads = raw.as_chunks::<4>().0;
            let mut out = vec![0u8; quads.len() * 2];
            out.par_chunks_mut(65_536)
                .zip(quads.par_chunks(32_768))
                .for_each(|(dst, src)| {
                    for (&b, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                        *d = f16::from_f32(f32::from_le_bytes(b)).to_bits().to_le_bytes();
                    }
                });
            Ok((info.shape, out))
        }
        "F8_E4M3" => {
            if raw.len() != info.numel() {
                return Err(HfError::InvalidShape(format!(
                    "F8_E4M3 byte length {} mismatch for {key} ({:?})",
                    raw.len(),
                    info.shape
                )));
            }
            if let Some(s_key) = key
                .strip_suffix(".weight")
                .and_then(|pfx| find_fp8_scale_key(loader, pfx))
            {
                let (s_shape, scales) = loader.load_f32(&s_key)?;
                let f32_vals =
                    dequant_fp8_tensor_with_scale(&raw, &info.shape, &s_shape, &scales, key)?;
                let f16_bits = f32_slice_to_f16_bits(&f32_vals);
                return Ok((info.shape, cast_slice::<u16, u8>(&f16_bits).to_vec()));
            }
            let lut = fp8_e4m3fn_lut();
            let mut out = vec![0u8; raw.len() * 2];
            out.par_chunks_mut(65_536)
                .zip(raw.par_chunks(32_768))
                .for_each(|(dst, src)| {
                    for (&b, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                        *d = f16::from_f32(lut[usize::from(b)]).to_bits().to_le_bytes();
                    }
                });
            Ok((info.shape, out))
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported safetensors float dtype {other:?} for {key}"
        ))),
    }
}

/// Loads a causal conv1d weight tensor `[C, 1, K]` (or `[C, K]`) transposed to tap-major `[K, C]` FP32.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensor or unsupported rank.
pub fn load_conv1d_tap_major_f32(
    loader: &SafetensorsLoader,
    key: &str,
) -> Result<(usize, usize, Vec<f32>), HfError> {
    let (shape, vals) = loader.load_f32(key)?;
    let (channels, conv_k) = match shape.as_slice() {
        [c, 1, k] | [c, k] => (*c, *k),
        _ => {
            return Err(HfError::InvalidShape(format!(
                "expected conv1d [C, 1, K] or [C, K] for {key}, got {shape:?}"
            )));
        }
    };
    let mut out = vec![0.0f32; conv_k * channels];
    for c in 0..channels {
        for k in 0..conv_k {
            out[k * channels + c] = vals[c * conv_k + k];
        }
    }
    Ok((conv_k, channels, out))
}

/// Loads and packs all `num_experts` routed MoE experts for one layer in parallel via `rayon`.
///
/// Supports all HF MoE checkpoint layouts:
/// - Fused BF16/F16/F32 (`<layer_prefix><l>.mlp.experts.gate_up_proj` + `down_proj`)
/// - Per-expert NVIDIA ModelOpt `NVFP4_G16` (lossless)
/// - Per-expert AutoRound `W4A16_G128` / `W3A16_G64` / `W3GuW4Dn` / GPTQ-sym / `compressed-tensors` (lossless)
/// - Per-expert blockwise FP8 (`F8_E4M3` + `weight_scale_inv`) or BF16/F16/F32
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, invalid shapes, or I/O failures.
pub fn load_moe_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    fp8_block: (usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let fused_gu_key = format!("{base}.gate_up_proj");
    let fused_dn_key = format!("{base}.down_proj");

    if loader.has(&fused_gu_key) && loader.has(&fused_dn_key) {
        let (_, gu_all) = loader.load_f32(&fused_gu_key)?;
        let (_, dn_all) = loader.load_f32(&fused_dn_key)?;
        let gu_dt = moe_quant.gate_up_dtype();
        let dn_dt = moe_quant.down_dtype();
        let gu_elems = 2 * moe_inter * hidden;
        let dn_elems = hidden * moe_inter;

        let gu_parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let slice = &gu_all[e * gu_elems..(e + 1) * gu_elems];
                let half = moe_inter * hidden;
                let wgu = interleave_gate_up(&slice[..half], &slice[half..], moe_inter, hidden)?;
                quantize_moe_f32(&wgu, 2 * moe_inter, hidden, gu_dt)
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        let dn_parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let slice = &dn_all[e * dn_elems..(e + 1) * dn_elems];
                quantize_moe_f32(slice, hidden, moe_inter, dn_dt)
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        return Ok((
            assemble_expert_bank_w4_or_w3(gu_parts, num_experts, 2 * moe_inter, hidden, gu_dt),
            assemble_expert_bank_w4_or_w3(dn_parts, num_experts, hidden, moe_inter, dn_dt),
        ));
    }

    let e0_gate = format!("{base}.0.gate_proj");
    let e0_down = format!("{base}.0.down_proj");

    let gu_bank = if loader_has_nvfp4(loader, &e0_gate) {
        let parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let g = load_nvfp4_matrix(loader, &format!("{base}.{e}.gate_proj"))?;
                let u = load_nvfp4_matrix(loader, &format!("{base}.{e}.up_proj"))?;
                let (qw, sc) =
                    interleave_nvfp4_gate_up(&g.qw, &g.sc, &u.qw, &u.sc, moe_inter, hidden)?;
                Ok((qw, sc, [g.global_scale, u.global_scale]))
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        let qw_each = Nvfp4G16Spec::qweight_u32_count(2 * moe_inter, hidden);
        let sc_each = Nvfp4G16Spec::scale_u8_count(2 * moe_inter, hidden);
        let mut qw = Vec::with_capacity(num_experts * qw_each);
        let mut sc = Vec::with_capacity(num_experts * sc_each);
        let mut gs = Vec::with_capacity(num_experts * 2);
        for (q, s, g) in parts {
            qw.extend_from_slice(&q);
            sc.extend_from_slice(&s);
            gs.extend_from_slice(&g);
        }
        PackedExpertBank::Nvfp4 {
            num_experts,
            rows_per_expert: 2 * moe_inter,
            cols: hidden,
            qw,
            sc,
            global_scales: gs,
        }
    } else {
        let gu_dt = moe_quant.gate_up_dtype();
        let parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let gp = format!("{base}.{e}.gate_proj");
                let up = format!("{base}.{e}.up_proj");
                if loader_has_prequant(loader, &gp) && loader_has_prequant(loader, &up) {
                    let gm = load_prequant_matrix(loader, &gp, gu_dt)?;
                    let um = load_prequant_matrix(loader, &up, gu_dt)?;
                    match gu_dt {
                        TensorDType::W4A16G128 => interleave_w4a16_gate_up(
                            &gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden,
                        ),
                        TensorDType::W3A16G64 => interleave_w3a16_gate_up(
                            &gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden,
                        ),
                        other => Err(HfError::UnsupportedDtype(format!(
                            "unsupported MoE gate_up dtype {other:?}"
                        ))),
                    }
                } else {
                    let (_, gw) = load_f32_or_fp8(loader, &gp, fp8_block)?;
                    let (_, uw) = load_f32_or_fp8(loader, &up, fp8_block)?;
                    let wgu = interleave_gate_up(&gw, &uw, moe_inter, hidden)?;
                    quantize_moe_f32(&wgu, 2 * moe_inter, hidden, gu_dt)
                }
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        assemble_expert_bank_w4_or_w3(parts, num_experts, 2 * moe_inter, hidden, gu_dt)
    };

    let dn_bank = if loader_has_nvfp4(loader, &e0_down) {
        let parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let d = load_nvfp4_matrix(loader, &format!("{base}.{e}.down_proj"))?;
                Ok((d.qw, d.sc, d.global_scale))
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        let qw_each = Nvfp4G16Spec::qweight_u32_count(hidden, moe_inter);
        let sc_each = Nvfp4G16Spec::scale_u8_count(hidden, moe_inter);
        let mut qw = Vec::with_capacity(num_experts * qw_each);
        let mut sc = Vec::with_capacity(num_experts * sc_each);
        let mut gs = Vec::with_capacity(num_experts);
        for (q, s, g) in parts {
            qw.extend_from_slice(&q);
            sc.extend_from_slice(&s);
            gs.push(g);
        }
        PackedExpertBank::Nvfp4 {
            num_experts,
            rows_per_expert: hidden,
            cols: moe_inter,
            qw,
            sc,
            global_scales: gs,
        }
    } else {
        let dn_dt = moe_quant.down_dtype();
        let parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let dp = format!("{base}.{e}.down_proj");
                if loader_has_prequant(loader, &dp) {
                    let dm = load_prequant_matrix(loader, &dp, dn_dt)?;
                    Ok((dm.qw, dm.sc))
                } else {
                    let (_, dw) = load_f32_or_fp8(loader, &dp, fp8_block)?;
                    quantize_moe_f32(&dw, hidden, moe_inter, dn_dt)
                }
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        assemble_expert_bank_w4_or_w3(parts, num_experts, hidden, moe_inter, dn_dt)
    };

    Ok((gu_bank, dn_bank))
}

fn quantize_moe_f32(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    match dtype {
        TensorDType::W4A16G128 => quantize_pack_w4a16_g128(w_f32, rows, cols),
        TensorDType::W3A16G64 => quantize_pack_w3a16_g64_mse15(w_f32, rows, cols),
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported MoE quantization dtype {other:?}"
        ))),
    }
}

pub(crate) fn assemble_expert_bank_w4_or_w3(
    parts: Vec<(Vec<u32>, Vec<u16>)>,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    dtype: TensorDType,
) -> PackedExpertBank {
    let total_qw: usize = parts.iter().map(|(q, _)| q.len()).sum();
    let total_sc: usize = parts.iter().map(|(_, s)| s.len()).sum();
    let mut qw = Vec::with_capacity(total_qw);
    let mut sc = Vec::with_capacity(total_sc);
    for (q, s) in parts {
        qw.extend_from_slice(&q);
        sc.extend_from_slice(&s);
    }
    match dtype {
        TensorDType::W3A16G64 => PackedExpertBank::W3a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        },
        _ => PackedExpertBank::W4a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        },
    }
}

/// Loads one Dynamic Hyper-Connections (`hc = 4`) block from `loader` at `prefix`.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or shape mismatches.
pub fn load_dynamic_hc(
    loader: &SafetensorsLoader,
    prefix: &str,
    use_q8: bool,
    has_inject: bool,
) -> Result<DynamicHcPacked, HfError> {
    let down_prefix = format!("{prefix}.input_mix_weight_down");
    let up_prefix = format!("{prefix}.input_mix_weight_up");
    let down_key = format!("{down_prefix}.weight");
    let up_key = format!("{up_prefix}.weight");
    let inject_prefix = format!("{prefix}.block_inject_weight");
    let inject_key = format!("{inject_prefix}.weight");

    if !use_q8
        && loader_has_prequant(loader, &down_prefix)
        && loader_has_prequant(loader, &up_prefix)
    {
        let (down_res, up_res) = rayon::join(
            || load_linear_as_w4a16(loader, &down_prefix),
            || load_linear_as_w4a16(loader, &up_prefix),
        );
        let (dm, um) = (down_res?, up_res?);
        if dm.cols != um.rows || dm.rows != um.cols {
            return Err(HfError::InvalidShape(format!(
                "DHC {prefix} incompatible pre-quantized down ({},{}) vs up ({},{})",
                dm.rows, dm.cols, um.rows, um.cols
            )));
        }
        let up_k_pad = align_up_u64(dm.rows as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
        if up_k_pad == um.cols {
            let inject_f16 = if has_inject {
                Some(load_tensor_f16_bytes(loader, &inject_key)?.1)
            } else {
                None
            };
            return Ok(DynamicHcPacked {
                dtype: TensorDType::W4A16G128,
                lowrank: dm.rows,
                up_k_pad,
                down_qw: cast_slice::<u32, u8>(&dm.qw).to_vec(),
                down_sc: cast_slice::<u16, u8>(&dm.sc).to_vec(),
                up_qw: cast_slice::<u32, u8>(&um.qw).to_vec(),
                up_sc: cast_slice::<u16, u8>(&um.sc).to_vec(),
                inject_f16,
            });
        }
        let down = dequantize_unpack_w4a16_g128(&dm.qw, &dm.sc, dm.rows, dm.cols)?;
        let up = dequantize_unpack_w4a16_g128(&um.qw, &um.sc, um.rows, um.cols)?;
        let inj = if has_inject {
            Some(load_f32_or_fp8_inferred(loader, &inject_prefix)?.1)
        } else {
            None
        };
        return pack_dynamic_hc(&down, &up, inj.as_deref(), dm.rows, dm.cols, use_q8);
    }

    if loader.has(&down_key)
        && loader.has(&up_key)
        && find_fp8_scale_key(loader, &down_prefix).is_none()
        && find_fp8_scale_key(loader, &up_prefix).is_none()
    {
        let (_, _, d_info) = loader.tensor_info(&down_key)?;
        let (_, _, u_info) = loader.tensor_info(&up_key)?;
        if d_info.dtype == "BF16"
            && u_info.dtype == "BF16"
            && d_info.shape.len() == 2
            && u_info.shape.len() == 2
        {
            let (hc_lowrank, hc_hidden) = (d_info.shape[0], d_info.shape[1]);
            if u_info.shape[0] == hc_hidden && u_info.shape[1] == hc_lowrank {
                let up_k_pad =
                    align_up_u64(hc_lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
                if up_k_pad == hc_lowrank {
                    let (down_res, up_res) = rayon::join(
                        || loader.load_raw_bytes(&down_key),
                        || loader.load_raw_bytes(&up_key),
                    );
                    let ((_, down_raw), (_, up_raw)) = (down_res?, up_res?);
                    let (dtype, down_qw, down_sc, up_qw, up_sc) = if use_q8 {
                        let (dq, ds) =
                            quantize_pack_q8_g128_bf16(&down_raw, hc_lowrank, hc_hidden)?;
                        let (uq, us) = quantize_pack_q8_g128_bf16(&up_raw, hc_hidden, up_k_pad)?;
                        (TensorDType::Q8_0, dq, ds, uq, us)
                    } else {
                        let (dq, ds) =
                            quantize_pack_w4a16_g128_bf16(&down_raw, hc_lowrank, hc_hidden)?;
                        let (uq, us) = quantize_pack_w4a16_g128_bf16(&up_raw, hc_hidden, up_k_pad)?;
                        (TensorDType::W4A16G128, dq, ds, uq, us)
                    };
                    let inject_f16 = if has_inject {
                        Some(load_tensor_f16_bytes(loader, &inject_key)?.1)
                    } else {
                        None
                    };
                    return Ok(DynamicHcPacked {
                        dtype,
                        lowrank: hc_lowrank,
                        up_k_pad,
                        down_qw: cast_slice::<u32, u8>(&down_qw).to_vec(),
                        down_sc: cast_slice::<u16, u8>(&down_sc).to_vec(),
                        up_qw: cast_slice::<u32, u8>(&up_qw).to_vec(),
                        up_sc: cast_slice::<u16, u8>(&up_sc).to_vec(),
                        inject_f16,
                    });
                }
            }
        }
    }

    let (dsh, down) = load_linear_or_fp8_f32(loader, &down_prefix)?;
    let (ush, up) = load_linear_or_fp8_f32(loader, &up_prefix)?;
    if dsh.len() != 2 || ush.len() != 2 || dsh[0] != ush[1] || dsh[1] != ush[0] {
        return Err(HfError::InvalidShape(format!(
            "DHC {prefix} incompatible down {dsh:?} vs up {ush:?}"
        )));
    }
    let inj = if has_inject {
        Some(load_f32_or_fp8_inferred(loader, &inject_prefix)?.1)
    } else {
        None
    };
    pack_dynamic_hc(&down, &up, inj.as_deref(), dsh[0], dsh[1], use_q8)
}

/// Loads Layer-1 PLE key/value projections directly into a typed [`PleProjPacked`].
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or shape mismatches.
pub fn load_ple_proj(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    ple_layer: u32,
    use_q8: bool,
) -> Result<PleProjPacked, HfError> {
    let kp_prefix = format!("{layer_prefix}{ple_layer}.ple.key_proj");
    let vp_prefix = format!("{layer_prefix}{ple_layer}.ple.value_proj");

    if !use_q8 && loader_has_prequant(loader, &kp_prefix) && loader_has_prequant(loader, &vp_prefix)
    {
        let (k_res, v_res) = rayon::join(
            || load_linear_as_w4a16(loader, &kp_prefix),
            || load_linear_as_w4a16(loader, &vp_prefix),
        );
        let (km, vm) = (k_res?, v_res?);
        if km.cols != vm.cols {
            return Err(HfError::InvalidShape(format!(
                "PLE pre-quantized proj cols mismatch: key=({},{}) val=({},{})",
                km.rows, km.cols, vm.rows, vm.cols
            )));
        }
        return Ok(PleProjPacked {
            dtype: TensorDType::W4A16G128,
            key_rows: km.rows,
            val_rows: vm.rows,
            in_cols: km.cols,
            key_qw: cast_slice::<u32, u8>(&km.qw).to_vec(),
            key_sc: cast_slice::<u16, u8>(&km.sc).to_vec(),
            val_qw: cast_slice::<u32, u8>(&vm.qw).to_vec(),
            val_sc: cast_slice::<u16, u8>(&vm.sc).to_vec(),
        });
    }

    let (ksh, kp) = load_linear_or_fp8_f32(loader, &kp_prefix)?;
    let (vsh, vp) = load_linear_or_fp8_f32(loader, &vp_prefix)?;
    if ksh.len() != 2 || vsh.len() != 2 || ksh[1] != vsh[1] {
        return Err(HfError::InvalidShape(format!(
            "PLE proj shapes mismatch: key={ksh:?} val={vsh:?}"
        )));
    }
    pack_real_ple_proj(&kp, &vp, ksh[0], vsh[0], ksh[1], use_q8)
}

/// Loads Layer-1 PLE hash metadata, RMSNorm `(1+w)` vectors, and tap-major causal conv1d weights
/// directly into a typed [`PleMetaPacked`].
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or inconsistent lengths.
pub fn load_ple_meta(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    ple_layer: u32,
    eos_token_id: i64,
) -> Result<PleMetaPacked, HfError> {
    let base = format!("{layer_prefix}{ple_layer}.ple");
    let (_, mult) = loader.load_i64(&format!("{base}.ple_embedding.layer_multipliers"))?;
    let (_, vsizes) = loader.load_i64(&format!("{base}.ple_embedding.ngram_heads_vocab_sizes"))?;
    let (_, offsets) = loader.load_i64(&format!("{base}.ple_embedding.ngram_heads_offsets"))?;
    let norm_key = load_norm_f32(loader, &format!("{base}.norm_key.weight"), true)?;
    let norm_query = load_norm_f32(loader, &format!("{base}.norm_query.weight"), true)?;
    let norm_conv = load_norm_f32(loader, &format!("{base}.norm_conv.weight"), true)?;
    let (conv_k, _, conv_tap) =
        load_conv1d_tap_major_f32(loader, &format!("{base}.conv1d.weight"))?;
    pack_real_ple_meta(
        eos_token_id,
        &mult,
        &vsizes,
        &offsets,
        &norm_key,
        &norm_query,
        &norm_conv,
        &conv_tap,
        conv_k,
    )
}

/// Packs HuggingFace PLE N-gram shards into a single contiguous in-RAM `W4A16` or `Q8_0` byte
/// buffer (`0 B` extra disk) for optional low-RAM host execution (`ple_quant = "w4" | "q8"`).
///
/// # Errors
///
/// Returns [`HfError`] if `target == PleRamQuant::Bf16Direct` or shard I/O fails.
pub fn pack_ple_ram_table(ple: &HfPleMeta, target: PleRamQuant) -> Result<Vec<u8>, HfError> {
    let row_bytes = match target {
        PleRamQuant::W4a16 => (ple.ple_dim / 2) + 2,
        PleRamQuant::Q8_0 => ple.ple_dim + 2,
        PleRamQuant::Bf16Direct => {
            return Err(HfError::InvalidInput(
                "pack_ple_ram_table expects W4a16 or Q8_0 (use DirectHfMmap for Bf16Direct)".into(),
            ));
        }
    };
    let mut out = vec![0u8; (ple.total_rows as usize) * row_bytes];
    let scale = ple.weight_scale.unwrap_or(1.0);
    let lut = fp8_e4m3fn_lut();

    for shard in &ple.shards {
        let len = usize::try_from(shard.byte_len)
            .map_err(|_| HfError::InvalidShape("PLE shard byte_len exceeds usize".into()))?;
        let mut raw = vec![0u8; len];
        read_exact_at_file(&shard.path, shard.byte_offset, &mut raw)?;
        let rows = shard.row_count as usize;
        let f32_rows: Vec<f32> = match shard.dtype {
            HfPleDtype::Bf16 => bf16_bytes_to_f32(&raw)?,
            HfPleDtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
                .collect(),
            HfPleDtype::Fp8E4M3 => raw.iter().map(|&b| lut[usize::from(b)] * scale).collect(),
        };
        let packed = match target {
            PleRamQuant::W4a16 => pack_ple_w4a16_table(&f32_rows, rows, ple.ple_dim)?,
            PleRamQuant::Q8_0 => pack_ple_q8_table(&f32_rows, rows, ple.ple_dim)?,
            PleRamQuant::Bf16Direct => unreachable!(),
        };
        let dst_off = (shard.row_start as usize) * row_bytes;
        out[dst_off..dst_off + packed.len()].copy_from_slice(&packed);
    }
    Ok(out)
}

fn read_exact_at_file(path: &Path, offset: u64, dst: &mut [u8]) -> Result<(), HfError> {
    let file = File::open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)?;
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = file;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(dst)?;
    }
    Ok(())
}

/// Extracts pruned `W4A16_G128` `lm_head` `(qweight, scales)` rows directly from a local target
/// HuggingFace checkpoint directory (zero disk output).
///
/// # Errors
///
/// Returns [`HfError`] on missing `lm_head` / `embed_tokens` or out-of-bounds `row_ids`.
pub fn extract_pruned_lm_head_from_hf(
    target_hf_dir: impl AsRef<Path>,
    row_ids: &[u32],
    fp8_block: (usize, usize),
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    let loader = SafetensorsLoader::open(target_hf_dir.as_ref())?;
    if loader_has_nvfp4(&loader, "lm_head") {
        let nv = load_nvfp4_matrix(&loader, "lm_head")?;
        let w_f32 = dequantize_unpack_nvfp4_g16(&nv.qw, &nv.sc, nv.global_scale, nv.rows, nv.cols)?;
        let mut gathered = Vec::with_capacity(row_ids.len() * nv.cols);
        for &rid in row_ids {
            let r = rid as usize;
            if r >= nv.rows {
                return Err(HfError::InvalidInput(format!(
                    "row_id {rid} out of bounds for target lm_head rows={}",
                    nv.rows
                )));
            }
            gathered.extend_from_slice(&w_f32[r * nv.cols..(r + 1) * nv.cols]);
        }
        return quantize_pack_w4a16_g128(&gathered, row_ids.len(), nv.cols);
    }
    if loader_has_prequant(&loader, "lm_head") {
        let m = load_linear_as_w4a16(&loader, "lm_head")?;
        return gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols);
    }
    let prefix = if loader.has("lm_head.weight") {
        "lm_head"
    } else if loader.has("model.language_model.embed_tokens.weight") {
        "model.language_model.embed_tokens"
    } else if loader.has("model.embed_tokens.weight") {
        "model.embed_tokens"
    } else {
        return Err(HfError::MissingAsset(format!(
            "target HF dir {} missing lm_head.weight / embed_tokens.weight",
            loader.model_dir().display()
        )));
    };
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.weight_scale_inv");
    if !loader.has(&s_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        if info.dtype == "BF16" && info.shape.len() == 2 {
            let (total_rows, cols) = (info.shape[0], info.shape[1]);
            let row_bytes = cols * 2;
            let mut gathered_bf16 = vec![0u8; row_ids.len() * row_bytes];
            gathered_bf16
                .par_chunks_mut(row_bytes)
                .zip(row_ids.par_iter())
                .try_for_each(|(dst, &rid)| {
                    let r = rid as usize;
                    if r >= total_rows {
                        return Err(HfError::InvalidInput(format!(
                            "row_id {rid} out of bounds for target lm_head total_rows={total_rows}"
                        )));
                    }
                    loader.read_tensor_range(&w_key, (r * row_bytes) as u64, dst)
                })?;
            return quantize_pack_w4a16_g128_bf16(&gathered_bf16, row_ids.len(), cols);
        }
    }
    let (shape, w_f32) = load_f32_or_fp8(&loader, prefix, fp8_block)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D lm_head for {prefix}, got {shape:?}"
        )));
    }
    let (total_rows, cols) = (shape[0], shape[1]);
    let mut gathered = Vec::with_capacity(row_ids.len() * cols);
    for &rid in row_ids {
        let r = rid as usize;
        if r >= total_rows {
            return Err(HfError::InvalidInput(format!(
                "row_id {rid} out of bounds for target lm_head total_rows={total_rows}"
            )));
        }
        gathered.extend_from_slice(&w_f32[r * cols..(r + 1) * cols]);
    }
    quantize_pack_w4a16_g128(&gathered, row_ids.len(), cols)
}

/// Builds a deterministic pruned `draft_id -> target_id` vocabulary map of up to `pruned_vocab`
/// entries using `tokenizer.json` from `draft_dir` or `target_dir` (Bilingual 25% CJK strategy).
///
/// Returns `Ok(None)` when `full_vocab` is already `<= pruned_vocab` or cannot be aligned to a
/// valid 64-aligned pruned size.
///
/// # Errors
///
/// Returns [`HfError`] on malformed `tokenizer.json` or invalid pruning parameters.
pub fn load_pruned_draft_vocab_map(
    draft_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    pruned_vocab: usize,
) -> Result<Option<Vec<u32>>, HfError> {
    let eff_pruned = pruned_vocab.min(full_vocab) & !63;
    if eff_pruned < 64 || eff_pruned >= full_vocab {
        return Ok(None);
    }
    let tok_path = [
        draft_dir.join("tokenizer.json"),
        target_dir.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    let vmap = if let Some(tp) = tok_path {
        let tok_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tp)?)?;
        let strategy =
            (eff_pruned >= 32_768).then_some(crate::vocab::VocabPruneStrategy::Bilingual);
        crate::vocab::build_pruned_vocab_map(
            &tok_json,
            eff_pruned,
            full_vocab,
            strategy,
            0.25,
            true,
            &[],
        )?
        .0
    } else {
        (0..eff_pruned as u32).collect()
    };
    Ok(Some(vmap))
}

/// Pruned `W4A16_G128` draft LM head weights and `draft_id -> target_id` mapping table.
#[derive(Debug, Clone)]
pub struct PrunedDraftLmHead {
    /// Packed `W4A16_G128` qweight words (`[draft_vocab, hidden]`).
    pub qw: Vec<u32>,
    /// Packed `FP16` group scale words (`[draft_vocab, hidden / 128]`).
    pub sc: Vec<u16>,
    /// Strictly increasing target vocabulary IDs (`len == draft_vocab`).
    pub draft_to_target: Vec<u32>,
}

/// Extracts a pruned `W4A16_G128` draft LM head directly from `target_dir`'s `lm_head` /
/// `embed_tokens` Safetensors when a drafter checkpoint omits its own `lm_head`.
///
/// Returns `Ok(None)` when `full_vocab <= pruned_vocab` (pruning unnecessary).
///
/// # Errors
///
/// Returns [`HfError`] on I/O, JSON, or Safetensors extraction failures.
pub fn load_pruned_draft_lm_head_for_dirs(
    draft_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    pruned_vocab: usize,
) -> Result<Option<PrunedDraftLmHead>, HfError> {
    let Some(draft_to_target) =
        load_pruned_draft_vocab_map(draft_dir, target_dir, full_vocab, pruned_vocab)?
    else {
        return Ok(None);
    };
    let fp8_block = std::fs::read_to_string(target_dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map_or((128, 128), |v| {
            crate::config_parse::parse_fp8_block_size(&v)
        });
    let (qw, sc) = extract_pruned_lm_head_from_hf(target_dir, &draft_to_target, fp8_block)?;
    Ok(Some(PrunedDraftLmHead {
        qw,
        sc,
        draft_to_target,
    }))
}

/// Packed MLA `kv_b_proj` (`W_uv` sliced in-place) + pre-transposed `W_uk_T` (`Q8_0_G64`).
#[derive(Debug, Clone)]
pub struct MlaKvBProjPacked {
    /// Tiled `kv_b_proj` (`W4A16_G128` or `Q8_0`) of shape `[H * (d_nope + d_v), kv_lora_rank]`.
    pub kv_b: PackedLinear,
    /// Transposed `W_uk_T` `Q8_0_G64` weights of shape `[H, kv_lora_rank, d_nope]`.
    pub w_uk_t_q8: Vec<i8>,
    /// Transposed `W_uk_T` `FP16` group-64 scales of shape `[H, kv_lora_rank, d_nope / 64]`.
    pub w_uk_t_sc: Vec<u16>,
}

/// Extracts `W_uk[h]` (`[d_nope, kv_lora_rank]`) per head from row-major FP32 `kv_b_proj`
/// (`[H * (d_nope + d_v), kv_lora_rank]`), transposes each head to `W_uk_T[h, kv_lora_rank, d_nope]`,
/// and quantizes along `d_nope` in `Q8_0_G64` blocks.
///
/// # Errors
///
/// Returns [`HfError::InvalidShape`] if dimensions violate `d_nope % 64 == 0` or buffer length mismatches.
pub fn pack_w_uk_t_q8_g64(
    w_kv_b_f32: &[f32],
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora_rank: usize,
) -> Result<(Vec<i8>, Vec<u16>), HfError> {
    let expected = n_heads * (d_nope + d_v) * kv_lora_rank;
    if d_nope == 0
        || !d_nope.is_multiple_of(64)
        || kv_lora_rank == 0
        || w_kv_b_f32.len() != expected
    {
        return Err(HfError::InvalidShape(format!(
            "pack_w_uk_t_q8_g64 shape mismatch: len={}, expected={expected}, d_nope={d_nope}",
            w_kv_b_f32.len()
        )));
    }
    let num_g = d_nope / 64;
    let head_rows = d_nope + d_v;
    let per_head_q8 = kv_lora_rank * d_nope;
    let per_head_sc = kv_lora_rank * num_g;
    let mut out_q8 = vec![0i8; n_heads * per_head_q8];
    let mut out_sc = vec![0u16; n_heads * per_head_sc];

    out_q8
        .par_chunks_mut(per_head_q8)
        .zip(out_sc.par_chunks_mut(per_head_sc))
        .enumerate()
        .for_each(|(h, (h_q8, h_sc))| {
            let row_base = h * head_rows;
            for r in 0..kv_lora_rank {
                for g in 0..num_g {
                    let mut vals = [0.0f32; 64];
                    let mut amax = 0.0f32;
                    for j in 0..64 {
                        let v = w_kv_b_f32[(row_base + g * 64 + j) * kv_lora_rank + r];
                        vals[j] = v;
                        amax = amax.max(v.abs());
                    }
                    let sc_f32 = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
                    let sc_h = xedeek_core::quant::f32_to_f16_bits(sc_f32);
                    let q_sc = xedeek_core::quant::f16_bits_to_f32(sc_h);
                    let inv_sc = if q_sc > 0.0 { 1.0 / q_sc } else { 0.0 };
                    h_sc[r * num_g + g] = sc_h;
                    let dst = &mut h_q8[r * d_nope + g * 64..r * d_nope + (g + 1) * 64];
                    for j in 0..64 {
                        dst[j] =
                            ((vals[j] * inv_sc).round_ties_even() as i32).clamp(-127, 127) as i8;
                    }
                }
            }
        });

    Ok((out_q8, out_sc))
}

fn dequantize_q8_g128_row_major(qw: &[u32], sc: &[u16], rows: usize, cols: usize) -> Vec<f32> {
    use xedeek_core::quant::q8::Q8G128Spec;
    let num_kg = cols / Q8G128Spec::GROUP_SIZE;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for kg in 0..num_kg {
            let s = xedeek_core::quant::f16_bits_to_f32(sc[Q8G128Spec::scale_index(r, kg, num_kg)]);
            for sub in 0..Q8G128Spec::SUBS_PER_GROUP {
                let word = qw[Q8G128Spec::qweight_index(r, kg, sub, num_kg)];
                let base = r * cols + kg * Q8G128Spec::GROUP_SIZE + sub * 4;
                for j in 0..4 {
                    let q = ((word >> (8 * j)) & 0xFF) as u8 as i8;
                    out[base + j] = f32::from(q) * s;
                }
            }
        }
    }
    out
}

/// Loads `kv_b_proj` (`W4A16_G128` losslessly if pre-quantized, else `fallback_dtype`) and builds
/// the pre-transposed `Q8_0_G64` `W_uk_T` matrix for `MlaAbsorbQ`.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, unsupported dtypes, or shape mismatches.
pub fn load_mla_kv_b_proj(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora_rank: usize,
) -> Result<MlaKvBProjPacked, HfError> {
    let kv_b = load_linear(loader, prefix, fallback_dtype, fp8_block)?;
    let expected_rows = n_heads * (d_nope + d_v);
    if kv_b.rows() != expected_rows || kv_b.cols() != kv_lora_rank {
        return Err(HfError::InvalidShape(format!(
            "MLA kv_b_proj {prefix} shape [{}, {}] != [{expected_rows}, {kv_lora_rank}]",
            kv_b.rows(),
            kv_b.cols()
        )));
    }
    let w_f32 = match &kv_b {
        PackedLinear::W4a16 { qw, sc, rows, cols } => {
            dequantize_unpack_w4a16_g128(qw, sc, *rows, *cols)?
        }
        PackedLinear::Q8 { qw, sc, rows, cols } => {
            dequantize_q8_g128_row_major(qw, sc, *rows, *cols)
        }
        PackedLinear::Nvfp4 {
            qw,
            sc,
            global_scales,
            rows,
            cols,
        } => dequantize_unpack_nvfp4_g16(
            qw,
            sc,
            global_scales.first().copied().unwrap_or(1.0),
            *rows,
            *cols,
        )?,
    };
    let (w_uk_t_q8, w_uk_t_sc) = pack_w_uk_t_q8_g64(&w_f32, n_heads, d_nope, d_v, kv_lora_rank)?;
    Ok(MlaKvBProjPacked {
        kv_b,
        w_uk_t_q8,
        w_uk_t_sc,
    })
}
