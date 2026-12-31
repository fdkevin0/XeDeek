//! Typed, zero-disk HuggingFace Safetensors weight loaders and packers.
//!
//! Supports metadata-only Pass-1 probes (`probe_*_dtype`) and layer-by-layer streaming Pass-2
//! loaders (`load_*`) parallelized across CPU cores via `rayon`.

use std::path::Path;

use bytemuck::cast_slice;
use half::f16;
use rayon::prelude::*;
use xedeek_core::quant::lowbit::{
    decode_iq3_s_tile_blk, decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk, decode_q3_k_tile_blk,
    dequantize_unpack_lowbit,
};
use xedeek_core::quant::mxfp8::{
    dequantize_unpack_fp8_e4m3, dequantize_unpack_mxfp8_g32, pack_fp8_e4m3_deinterleaved_q_gate,
    pack_fp8_e4m3_from_raw, pack_mxfp8_g32_deinterleaved_q_gate, pack_mxfp8_g32_from_raw,
};
use xedeek_core::quant::nvfp4::{
    dequantize_unpack_nvfp4_g16, interleave_nvfp4_gate_up, Nvfp4G16Spec,
};
use xedeek_core::quant::q5_k::dequantize_unpack_q5_k;
use xedeek_core::quant::q6_k::dequantize_unpack_q6_k;
use xedeek_core::quant::w4a16::{dequantize_unpack_w4a16_g128, W4A16G128Spec};
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_core::TensorDType;

pub use crate::mone::{
    require_packed_experts, require_packed_experts_from, require_packed_experts_with_mone,
};
use crate::mone::{resolve_mone_safetensors_expert_indices, MoneLayerMap};
use crate::prequant::{
    deinterleave_nvfp4_q_gate, deinterleave_w4a16_q_gate, load_fp8_per_channel_matrix,
    load_nvfp4_matrix, load_prequant_matrix, loader_has_fp8_per_channel, loader_has_mxfp8,
    loader_has_nvfp4, loader_has_prequant, MoeQuantMode, PackedFp8Matrix, PackedMatrix,
    PackedNvfp4Matrix,
};
use crate::quant_ext::{
    align_up_u64, bf16_bytes_to_f16_bytes, dequant_fp8_block_generic, dequantize_mxfp8_e4m3_ue8m0,
    fp8_e4m3fn_lut, gather_w4a16_rows, interleave_w3a16_gate_up, interleave_w4a16_gate_up,
    pack_real_ple_meta, quantize_pack_q8_g128, quantize_pack_q8_g128_bf16, unpack_q8_g128,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

pub use crate::quant_ext::{DynamicHcPacked, PleMetaPacked};

/// Typed packed linear projection ready for direct GPU upload.
#[derive(Debug, Clone)]
pub enum PackedLinear {
    /// Row-major FP16 reference weights.
    F16 {
        /// Output rows.
        rows: usize,
        /// Input width.
        cols: usize,
        /// IEEE-754 binary16 in little-endian order.
        weights: Vec<u8>,
    },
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
    /// Asymmetric `W4A16_G32_ASYM` (`5.00 bpw`, `w = u * d + m`) tiled weights + FP16 `[d, m]` pairs.
    W4a16G32Asym {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` unsigned nibbles.
        qw: Vec<u32>,
        /// FP16 `[d[0..16], m[0..16]]` group-32 scale+min words.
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
    /// Lossless `MXFP8_G32` tiled FP8 E4M3FN weights + UE8M0 group-32 byte scales (`8.25 bpw`).
    Mxfp8 {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` FP8 E4M3FN words.
        qw: Vec<u32>,
        /// Packed tiled `u8` UE8M0 scales.
        sc: Vec<u8>,
    },
    /// Lossless `FP8_E4M3` tiled FP8 E4M3FN weights + per-channel / per-tensor FP32 scales `[N]`.
    Fp8E4M3 {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` FP8 E4M3FN words (`[N/16, K/32, 8, 16]`).
        qw: Vec<u32>,
        /// Per-output-channel FP32 scales (`[N]`).
        sc: Vec<f32>,
    },
    /// Lossless GGUF `Q6_K` tiled 6-bit super-block-256 weights + byte scales (`6.5625 bpw`).
    Q6k {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` `lo4`/`hi2` planes.
        qw: Vec<u32>,
        /// Packed tiled `u8` `d_f16` + `sc[16]` bytes.
        sc: Vec<u8>,
    },
    /// Lossless GGUF `Q5_K` tiled 5-bit asymmetric super-block-256 weights + byte scales (`5.625 bpw`).
    Q5k {
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` `lo4`/`hi1` planes.
        qw: Vec<u32>,
        /// Packed tiled `u8` `d_f16` + `dmin_f16` + `[sc6, m6]` bytes.
        sc: Vec<u8>,
    },
    /// Lossless native low-bit GGUF dense weights (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`) + byte scales.
    LowBit {
        /// Native low-bit [`TensorDType`] (`Iq4Xs`, `Q3K`, `Iq3Xxs`, `Iq3S`).
        dtype: TensorDType,
        /// Output rows (`N`).
        rows: usize,
        /// Input width (`K`).
        cols: usize,
        /// Packed tiled `u32` weight/grid words.
        qw: Vec<u32>,
        /// Packed tiled `u8` super-block scale bytes.
        sc: Vec<u8>,
    },
}

impl PackedLinear {
    pub(crate) fn from_nvfp4(m: PackedNvfp4Matrix) -> Self {
        Self::Nvfp4 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
            global_scales: vec![m.global_scale],
        }
    }

    pub(crate) fn from_w4(m: PackedMatrix) -> Self {
        Self::W4a16 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
        }
    }

    pub(crate) fn from_fp8(m: PackedFp8Matrix) -> Self {
        Self::Fp8E4M3 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
        }
    }

    /// Packed [`TensorDType`] discriminant.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        match self {
            Self::F16 { .. } => TensorDType::F16,
            Self::W4a16 { .. } => TensorDType::W4A16G128,
            Self::W4a16G32Asym { .. } => TensorDType::W4A16G32Asym,
            Self::Q8 { .. } => TensorDType::Q8_0,
            Self::Nvfp4 { .. } => TensorDType::Nvfp4G16,
            Self::Mxfp8 { .. } => TensorDType::Mxfp8G32,
            Self::Fp8E4M3 { .. } => TensorDType::Fp8E4M3,
            Self::Q6k { .. } => TensorDType::Q6K,
            Self::Q5k { .. } => TensorDType::Q5K,
            Self::LowBit { dtype, .. } => *dtype,
        }
    }

    /// Output row count (`N`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::F16 { rows, .. }
            | Self::W4a16 { rows, .. }
            | Self::W4a16G32Asym { rows, .. }
            | Self::Q8 { rows, .. }
            | Self::Nvfp4 { rows, .. }
            | Self::Mxfp8 { rows, .. }
            | Self::Fp8E4M3 { rows, .. }
            | Self::Q6k { rows, .. }
            | Self::Q5k { rows, .. }
            | Self::LowBit { rows, .. } => *rows,
        }
    }

    /// Input column count (`K`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::F16 { cols, .. }
            | Self::W4a16 { cols, .. }
            | Self::W4a16G32Asym { cols, .. }
            | Self::Q8 { cols, .. }
            | Self::Nvfp4 { cols, .. }
            | Self::Mxfp8 { cols, .. }
            | Self::Fp8E4M3 { cols, .. }
            | Self::Q6k { cols, .. }
            | Self::Q5k { cols, .. }
            | Self::LowBit { cols, .. } => *cols,
        }
    }

    /// Raw little-endian weight bytes.
    #[must_use]
    pub fn qweight_bytes(&self) -> &[u8] {
        match self {
            Self::F16 { weights, .. } => weights,
            Self::W4a16 { qw, .. }
            | Self::W4a16G32Asym { qw, .. }
            | Self::Q8 { qw, .. }
            | Self::Nvfp4 { qw, .. }
            | Self::Mxfp8 { qw, .. }
            | Self::Fp8E4M3 { qw, .. }
            | Self::Q6k { qw, .. }
            | Self::Q5k { qw, .. }
            | Self::LowBit { qw, .. } => cast_slice(qw),
        }
    }

    /// Raw little-endian group or per-channel scale bytes.
    #[must_use]
    pub fn scale_bytes(&self) -> &[u8] {
        match self {
            Self::F16 { .. } => &[],
            Self::W4a16 { sc, .. } | Self::W4a16G32Asym { sc, .. } | Self::Q8 { sc, .. } => {
                cast_slice(sc)
            }
            Self::Fp8E4M3 { sc, .. } => cast_slice(sc),
            Self::Nvfp4 { sc, .. }
            | Self::Mxfp8 { sc, .. }
            | Self::Q6k { sc, .. }
            | Self::Q5k { sc, .. }
            | Self::LowBit { sc, .. } => sc,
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
            _ => [self.global_scale(); 3],
        }
    }

    /// Two-part `[gate, up]` FP32 global scales (`[1.0; 2]` for non-NVFP4).
    #[must_use]
    pub fn gate_up_global_scales(&self) -> [f32; 2] {
        match self {
            Self::Nvfp4 { global_scales, .. } if global_scales.len() >= 2 => {
                [global_scales[0], global_scales[1]]
            }
            _ => [self.global_scale(); 2],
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
    /// Asymmetric `W4A16_G32_ASYM` (`5.00 bpw`, `w = u * d + m`) expert weights (`[E, rows_per_expert, cols]`).
    W4a16G32Asym {
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert (`2*I` for gate_up, `H` for down).
        rows_per_expert: usize,
        /// Input width (`H` for gate_up, `I` for down).
        cols: usize,
        /// Packed tiled `u32` unsigned nibbles (`E * qw_u32_per_expert`).
        qw: Vec<u32>,
        /// FP16 `[d[16], m[16]]` group-32 scale+min words (`E * sm_f16_per_expert`).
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
    /// Lossless native low-bit GGUF expert weights (`IQ4_XS`..`IQ2_S`, `[E, rows_per_expert, cols]`).
    LowBit {
        /// Native low-bit [`TensorDType`].
        dtype: TensorDType,
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert.
        rows_per_expert: usize,
        /// Input width.
        cols: usize,
        /// Packed tiled `u32` weight/grid words.
        qw: Vec<u32>,
        /// Packed tiled `u8` super-block scale bytes.
        sc: Vec<u8>,
    },
}

impl PackedExpertBank {
    /// Packed [`TensorDType`] discriminant.
    #[must_use]
    pub const fn dtype(&self) -> TensorDType {
        match self {
            Self::W4a16 { .. } => TensorDType::W4A16G128,
            Self::W4a16G32Asym { .. } => TensorDType::W4A16G32Asym,
            Self::W3a16 { .. } => TensorDType::W3A16G64,
            Self::Nvfp4 { .. } => TensorDType::Nvfp4G16,
            Self::LowBit { dtype, .. } => *dtype,
        }
    }

    /// Number of routed experts (`E`) stored in this bank.
    #[must_use]
    pub const fn num_experts(&self) -> usize {
        match self {
            Self::W4a16 { num_experts, .. }
            | Self::W4a16G32Asym { num_experts, .. }
            | Self::W3a16 { num_experts, .. }
            | Self::Nvfp4 { num_experts, .. }
            | Self::LowBit { num_experts, .. } => *num_experts,
        }
    }

    /// Raw little-endian quantized weight bytes across all experts.
    #[must_use]
    pub fn qweight_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { qw, .. }
            | Self::W4a16G32Asym { qw, .. }
            | Self::W3a16 { qw, .. }
            | Self::Nvfp4 { qw, .. }
            | Self::LowBit { qw, .. } => cast_slice(qw),
        }
    }

    /// Raw little-endian group scale (or `scale_min`) bytes across all experts.
    #[must_use]
    pub fn scale_bytes(&self) -> &[u8] {
        match self {
            Self::W4a16 { sc, .. } | Self::W4a16G32Asym { sc, .. } | Self::W3a16 { sc, .. } => {
                cast_slice(sc)
            }
            Self::Nvfp4 { sc, .. } | Self::LowBit { sc, .. } => sc,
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

fn probe_prefixes_dtype(
    loader: &SafetensorsLoader,
    prefixes: &[&str],
    fallback_dtype: TensorDType,
) -> TensorDType {
    if prefixes.iter().all(|p| loader_has_nvfp4(loader, p)) {
        TensorDType::Nvfp4G16
    } else if prefixes.iter().any(|p| loader_has_prequant(loader, p)) {
        TensorDType::W4A16G128
    } else if prefixes.iter().all(|p| loader_has_mxfp8(loader, p)) {
        TensorDType::Mxfp8G32
    } else if prefixes
        .iter()
        .all(|p| loader_has_fp8_per_channel(loader, p))
    {
        TensorDType::Fp8E4M3
    } else {
        fallback_dtype
    }
}

/// Metadata-only Pass-1 probe returning the effective packed [`TensorDType`] of `prefix`.
#[must_use]
pub fn probe_linear_dtype(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    probe_prefixes_dtype(loader, &[prefix], fallback_dtype)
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
    probe_prefixes_dtype(loader, &[q_prefix, k_prefix, v_prefix], fallback_dtype)
}

/// Metadata-only Pass-1 probe for a fused `(gate, up)` projection.
#[must_use]
pub fn probe_gate_up_dtype(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    probe_prefixes_dtype(loader, &[gate_prefix, up_prefix], fallback_dtype)
}

/// Metadata-only Pass-1 probe for single-projection `ReLU^2` MoE routed expert `(up, down)` dtypes.
#[must_use]
pub fn probe_relu2_expert_dtypes(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    moe_quant: MoeQuantMode,
) -> (TensorDType, TensorDType) {
    let base = if loader_has_nvfp4(
        loader,
        &format!("{layer_prefix}{layer}.mixer.experts.0.up_proj"),
    ) || loader_has_prequant(
        loader,
        &format!("{layer_prefix}{layer}.mixer.experts.0.up_proj"),
    ) {
        format!("{layer_prefix}{layer}.mixer.experts")
    } else {
        format!("{layer_prefix}{layer}.mlp.experts")
    };
    let pick = |suffix, fb| {
        if loader_has_nvfp4(loader, &format!("{base}.0.{suffix}")) {
            TensorDType::Nvfp4G16
        } else {
            fb
        }
    };
    (
        pick("up_proj", moe_quant.gate_up_dtype()),
        pick("down_proj", moe_quant.down_dtype()),
    )
}

/// Metadata-only Pass-1 probe for layer `layer`'s MoE routed expert `(gate_up, down)` dtypes.
#[must_use]
pub fn probe_expert_dtypes(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    moe_quant: MoeQuantMode,
) -> (TensorDType, TensorDType) {
    let pick = |suffix, fb| {
        if loader_has_nvfp4(
            loader,
            &format!("{layer_prefix}{layer}.mlp.experts.0.{suffix}"),
        ) {
            TensorDType::Nvfp4G16
        } else {
            fb
        }
    };
    (
        pick("gate_proj", moe_quant.gate_up_dtype()),
        pick("down_proj", moe_quant.down_dtype()),
    )
}

/// Converts a slice of `f32` values into IEEE-754 FP16 bits in parallel via `rayon`.
#[must_use]
pub fn f32_slice_to_f16_bits(vals: &[f32]) -> Vec<u16> {
    vals.par_iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect()
}

fn par_map_to_f16_bytes<T: Sync>(src: &[T], to_f32: impl Fn(&T) -> f32 + Sync) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 2];
    out.par_chunks_mut(65_536)
        .zip(src.par_chunks(32_768))
        .for_each(|(dst, chunk)| {
            for (item, slot) in chunk.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *slot = f16::from_f32(to_f32(item)).to_bits().to_le_bytes();
            }
        });
    out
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
        let (lut, s) = (fp8_e4m3fn_lut(), scales[0]);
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
    if let &[rows, cols] = w_shape {
        if let &[sb_r, sb_c] = scale_shape {
            if sb_r > 0 && sb_c > 0 {
                let (br, bc) = (rows.div_ceil(sb_r), cols.div_ceil(sb_c));
                if rows.div_ceil(br) == sb_r && cols.div_ceil(bc) == sb_c {
                    return dequant_fp8_block_generic(raw, scales, rows, cols, (br, bc));
                }
            }
        }
        if scale_shape == [rows] && cols > 0 {
            return dequant_fp8_block_generic(raw, scales, rows, cols, (1, cols));
        }
    }
    Err(HfError::InvalidShape(format!(
        "unsupported FP8 scale shape {scale_shape:?} for {key} ({w_shape:?})"
    )))
}

fn find_fp8_scale_key(loader: &SafetensorsLoader, prefix: &str) -> Option<String> {
    [".weight_scale_inv", ".weight_scale"]
        .into_iter()
        .map(|s| format!("{prefix}{s}"))
        .find(|k| loader.has(k))
}

fn load_f32_or_fp8(
    loader: &SafetensorsLoader,
    prefix: &str,
    explicit_block: Option<(usize, usize)>,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    if loader_has_mxfp8(loader, prefix) {
        let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let vals = dequantize_mxfp8_e4m3_ue8m0(&w_raw, &s_raw, w_sh[0], w_sh[1])?;
        return Ok((w_sh, vals));
    }
    let w_key = format!("{prefix}.weight");
    let s_key = match explicit_block {
        Some(_) => {
            let inv = format!("{prefix}.weight_scale_inv");
            loader.has(&inv).then_some(inv)
        }
        None => find_fp8_scale_key(loader, prefix),
    };
    if let Some(s_key) = s_key {
        let (w_info, w_raw) = loader.load_raw_bytes(&w_key)?;
        if w_info.dtype == "F8_E4M3" {
            let (s_shape, scales) = loader.load_f32(&s_key)?;
            let vals = match explicit_block {
                Some(blk) if w_info.shape.len() == 2 => dequant_fp8_block_generic(
                    &w_raw,
                    &scales,
                    w_info.shape[0],
                    w_info.shape[1],
                    blk,
                )?,
                _ => {
                    dequant_fp8_tensor_with_scale(&w_raw, &w_info.shape, &s_shape, &scales, &w_key)?
                }
            };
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
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        let vals = dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?;
        return Ok((vec![m.rows, m.cols], vals));
    }
    load_f32_or_fp8(loader, prefix, None)
}

fn load_linear_inner<F>(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    allow_nvfp4: bool,
    allow_prequant: bool,
    has_fp8_scale: bool,
    load_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    if allow_nvfp4 && loader_has_nvfp4(loader, prefix) {
        return Ok(PackedLinear::from_nvfp4(load_nvfp4_matrix(loader, prefix)?));
    }
    if allow_prequant && loader_has_prequant(loader, prefix) {
        return Ok(PackedLinear::from_w4(load_prequant_matrix(
            loader,
            prefix,
            TensorDType::W4A16G128,
        )?));
    }
    if loader_has_mxfp8(loader, prefix) {
        let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let (qw, sc) = pack_mxfp8_g32_from_raw(&w_raw, &s_raw, w_sh[0], w_sh[1])?;
        return Ok(PackedLinear::Mxfp8 {
            rows: w_sh[0],
            cols: w_sh[1],
            qw,
            sc,
        });
    }
    if allow_nvfp4 && loader_has_fp8_per_channel(loader, prefix) {
        return Ok(PackedLinear::from_fp8(load_fp8_per_channel_matrix(
            loader, prefix,
        )?));
    }
    let w_key = format!("{prefix}.weight");
    if fallback_dtype == TensorDType::F16 && !has_fp8_scale {
        let (shape, weights) = load_tensor_f16_bytes(loader, &w_key)?;
        let &[rows, cols] = shape.as_slice() else {
            return Err(HfError::InvalidShape(format!(
                "expected 2D linear weight for {w_key}, got {shape:?}"
            )));
        };
        return Ok(PackedLinear::F16 {
            rows,
            cols,
            weights,
        });
    }
    if !has_fp8_scale && loader.has(&w_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        if info.dtype == "BF16" && info.shape.len() == 2 && fallback_dtype == TensorDType::Q8_0 {
            let (raw_info, raw_bf16) = loader.load_raw_bytes(&w_key)?;
            let (rows, cols) = (raw_info.shape[0], raw_info.shape[1]);
            let (qw, sc) = quantize_pack_q8_g128_bf16(&raw_bf16, rows, cols)?;
            return Ok(PackedLinear::Q8 { rows, cols, qw, sc });
        }
    }
    let (shape, w_f32) = load_fallback(loader, prefix)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D linear weight for {prefix}.weight, got {shape:?}"
        )));
    }
    pack_f32_linear(&w_f32, shape[0], shape[1], fallback_dtype)
}

pub(crate) fn load_linear_with_fallback<F>(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    check_fp8_scale_inv: bool,
    load_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    let has_scale_inv = check_fp8_scale_inv && loader.has(&format!("{prefix}.weight_scale_inv"));
    load_linear_inner(
        loader,
        prefix,
        fallback_dtype,
        true,
        true,
        has_scale_inv,
        load_fallback,
    )
}

/// Loads one linear projection from `loader` at `prefix`, returning a typed [`PackedLinear`].
pub fn load_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    load_linear_with_fallback(loader, prefix, fallback_dtype, true, |l, p| {
        load_f32_or_fp8(l, p, Some(fp8_block))
    })
}

/// Packs a row-major FP32 matrix into `F16` or `Q8_0`.
pub fn pack_f32_linear(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    match dtype {
        TensorDType::F16 => {
            if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(w_f32.len()) {
                return Err(HfError::InvalidShape(format!(
                    "invalid FP16 matrix [{rows}, {cols}] for {} elements",
                    w_f32.len()
                )));
            }
            Ok(PackedLinear::F16 {
                rows,
                cols,
                weights: par_map_to_f16_bytes(w_f32, |&v| v),
            })
        }
        TensorDType::Q8_0 => {
            let (qw, sc) = quantize_pack_q8_g128(w_f32, rows, cols)?;
            Ok(PackedLinear::Q8 { rows, cols, qw, sc })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported dense linear target dtype {other:?} (online lossy W4/W3 quantization is not supported)"
        ))),
    }
}

/// Loads and fuses three projections (`q_prefix`, `k_prefix`, `v_prefix`) along output rows.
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

/// Concatenates matrices along output rows without repacking individual tiles.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches row concatenation uniformly across all PackedLinear variants"
)]
pub fn concat_packed_linears(parts: &[PackedLinear]) -> Result<PackedLinear, HfError> {
    let first = parts.first().ok_or_else(|| {
        HfError::InvalidShape("concat_packed_linears requires at least one matrix".into())
    })?;
    let (dtype, cols) = (first.dtype(), first.cols());
    for p in parts {
        if p.dtype() != dtype {
            return Err(HfError::InvalidInput(format!(
                "mixed dtypes in concat_packed_linears: {dtype:?} vs {:?}",
                p.dtype()
            )));
        }
        if p.cols() != cols {
            return Err(HfError::InvalidShape(format!(
                "concat_packed_linears column mismatch: expected {cols}, got {}",
                p.cols()
            )));
        }
        if dtype != TensorDType::F16 && !p.rows().is_multiple_of(W4A16G128Spec::TILE_N) {
            return Err(HfError::InvalidShape(format!(
                "concat_packed_linears row count {} must be a multiple of {}",
                p.rows(),
                W4A16G128Spec::TILE_N
            )));
        }
    }
    let rows: usize = parts.iter().map(PackedLinear::rows).sum();
    match first {
        PackedLinear::F16 { .. } => {
            let mut weights = Vec::with_capacity(rows * cols * 2);
            for p in parts {
                weights.extend_from_slice(p.qweight_bytes());
            }
            Ok(PackedLinear::F16 {
                rows,
                cols,
                weights,
            })
        }
        PackedLinear::W4a16 { .. }
        | PackedLinear::W4a16G32Asym { .. }
        | PackedLinear::Q8 { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::W4a16 { qw: q, sc: s, .. }
                | PackedLinear::W4a16G32Asym { qw: q, sc: s, .. }
                | PackedLinear::Q8 { qw: q, sc: s, .. } = p
                {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(match dtype {
                TensorDType::Q8_0 => PackedLinear::Q8 { rows, cols, qw, sc },
                TensorDType::W4A16G32Asym => PackedLinear::W4a16G32Asym { rows, cols, qw, sc },
                _ => PackedLinear::W4a16 { rows, cols, qw, sc },
            })
        }
        PackedLinear::Mxfp8 { .. }
        | PackedLinear::Q6k { .. }
        | PackedLinear::Q5k { .. }
        | PackedLinear::LowBit { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::Mxfp8 { qw: q, sc: s, .. }
                | PackedLinear::Q6k { qw: q, sc: s, .. }
                | PackedLinear::Q5k { qw: q, sc: s, .. }
                | PackedLinear::LowBit { qw: q, sc: s, .. } = p
                {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(match dtype {
                TensorDType::Mxfp8G32 => PackedLinear::Mxfp8 { rows, cols, qw, sc },
                TensorDType::Q6K => PackedLinear::Q6k { rows, cols, qw, sc },
                TensorDType::Q5K => PackedLinear::Q5k { rows, cols, qw, sc },
                other => PackedLinear::LowBit {
                    dtype: other,
                    rows,
                    cols,
                    qw,
                    sc,
                },
            })
        }
        PackedLinear::Fp8E4M3 { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::Fp8E4M3 { qw: q, sc: s, .. } = p {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(PackedLinear::Fp8E4M3 { rows, cols, qw, sc })
        }
        PackedLinear::Nvfp4 { .. } => {
            let (mut qw, mut sc, mut global_scales) =
                (Vec::new(), Vec::new(), Vec::with_capacity(parts.len()));
            for p in parts {
                if let PackedLinear::Nvfp4 { qw: q, sc: s, .. } = p {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                    global_scales.push(p.global_scale());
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
    }
}

/// Loads `self_attn.q_proj` (`[n_heads, 2, head_dim, hidden]`) and de-interleaves it into
/// `(Q [n_heads * head_dim, hidden], AttnOutGate [n_heads * head_dim, hidden])`.
pub fn load_deinterleaved_q_gate(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    n_heads: usize,
    head_dim: usize,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<(PackedLinear, PackedLinear), HfError> {
    load_deinterleaved_q_gate_inner(
        loader,
        q_prefix,
        n_heads,
        head_dim,
        None,
        fallback_dtype,
        fallback_dtype,
        Some(fp8_block),
    )
}

fn load_deinterleaved_fp8_q_gate(
    loader: &SafetensorsLoader,
    prefix: &str,
    n_heads: usize,
    head_dim: usize,
    expected_hidden: Option<usize>,
    is_mxfp8: bool,
) -> Result<(PackedLinear, PackedLinear), HfError> {
    let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
    let q_dim = n_heads * head_dim;
    if w_sh.len() != 2 || w_sh[0] != 2 * q_dim || expected_hidden.is_some_and(|h| w_sh[1] != h) {
        return Err(HfError::InvalidShape(format!(
            "q_proj {prefix} shape {w_sh:?} expected [{}, {:?}]",
            2 * q_dim,
            expected_hidden
        )));
    }
    let hidden = w_sh[1];
    if is_mxfp8 {
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_mxfp8_g32_deinterleaved_q_gate(&w_raw, &s_raw, n_heads, head_dim, hidden)?;
        Ok((
            PackedLinear::Mxfp8 {
                rows: q_dim,
                cols: hidden,
                qw: q_qw,
                sc: q_sc,
            },
            PackedLinear::Mxfp8 {
                rows: q_dim,
                cols: hidden,
                qw: g_qw,
                sc: g_sc,
            },
        ))
    } else {
        let s_key = find_fp8_scale_key(loader, prefix).ok_or_else(|| {
            HfError::MissingAsset(format!("FP8_E4M3 {prefix} missing weight_scale"))
        })?;
        let (_, scales) = loader.load_f32(&s_key)?;
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_fp8_e4m3_deinterleaved_q_gate(&w_raw, &scales, n_heads, head_dim, hidden)?;
        Ok((
            PackedLinear::Fp8E4M3 {
                rows: q_dim,
                cols: hidden,
                qw: q_qw,
                sc: q_sc,
            },
            PackedLinear::Fp8E4M3 {
                rows: q_dim,
                cols: hidden,
                qw: g_qw,
                sc: g_sc,
            },
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Safetensors Q/Gate de-interleaver supporting distinct Q and Gate target dtypes"
)]
pub(crate) fn load_deinterleaved_q_gate_inner(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    n_heads: usize,
    head_dim: usize,
    expected_hidden: Option<usize>,
    target_q: TensorDType,
    target_gate: TensorDType,
    explicit_fp8_block: Option<(usize, usize)>,
) -> Result<(PackedLinear, PackedLinear), HfError> {
    let prefix = q_prefix.strip_suffix(".weight").unwrap_or(q_prefix);
    if loader_has_nvfp4(loader, prefix) {
        let nv = load_nvfp4_matrix(loader, prefix)?;
        if let Some(exp_h) = expected_hidden.filter(|&h| h != nv.cols) {
            return Err(HfError::InvalidShape(format!(
                "q_proj {prefix} cols {} != expected hidden {exp_h}",
                nv.cols
            )));
        }
        let (q, g) = deinterleave_nvfp4_q_gate(&nv, n_heads, head_dim)?;
        return Ok((PackedLinear::from_nvfp4(q), PackedLinear::from_nvfp4(g)));
    }
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        if let Some(exp_h) = expected_hidden.filter(|&h| h != m.cols) {
            return Err(HfError::InvalidShape(format!(
                "q_proj {prefix} cols {} != expected hidden {exp_h}",
                m.cols
            )));
        }
        let (q, g) = deinterleave_w4a16_q_gate(&m, n_heads, head_dim)?;
        return Ok((PackedLinear::from_w4(q), PackedLinear::from_w4(g)));
    }
    if loader_has_mxfp8(loader, prefix) {
        return load_deinterleaved_fp8_q_gate(
            loader,
            prefix,
            n_heads,
            head_dim,
            expected_hidden,
            true,
        );
    }
    if loader_has_fp8_per_channel(loader, prefix) {
        return load_deinterleaved_fp8_q_gate(
            loader,
            prefix,
            n_heads,
            head_dim,
            expected_hidden,
            false,
        );
    }
    let (eff_q, eff_gate) = (target_q, target_gate);
    let (shape, q_f32) = load_f32_or_fp8(loader, prefix, explicit_fp8_block)?;
    let q_dim = n_heads * head_dim;
    if shape.len() != 2 || shape[0] != 2 * q_dim || expected_hidden.is_some_and(|h| shape[1] != h) {
        return Err(HfError::InvalidShape(format!(
            "q_proj {prefix} shape {shape:?} expected [{}, {:?}]",
            2 * q_dim,
            expected_hidden
        )));
    }
    let (hidden, head_elems) = (shape[1], head_dim * shape[1]);
    let (mut w_q, mut w_g) = (
        Vec::with_capacity(q_dim * hidden),
        Vec::with_capacity(q_dim * hidden),
    );
    for h in 0..n_heads {
        let base = h * 2 * head_elems;
        w_q.extend_from_slice(&q_f32[base..base + head_elems]);
        w_g.extend_from_slice(&q_f32[base + head_elems..base + 2 * head_elems]);
    }
    let (qp, gp) = rayon::join(
        || pack_f32_linear(&w_q, q_dim, hidden, eff_q),
        || pack_f32_linear(&w_g, q_dim, hidden, eff_gate),
    );
    Ok((qp?, gp?))
}

/// W4 and NVFP4 kernels read interleaved gate/up tiles. Q8 and FP16 kernels
/// take separate pointers into consecutive gate and up planes.
pub fn load_fused_gate_up(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let load = |prefix| load_linear(loader, prefix, fallback_dtype, fp8_block);
    let (gate, up) = rayon::join(|| load(gate_prefix), || load(up_prefix));
    let (gate, up) = (gate?, up?);
    let (inter, cols) = (gate.rows(), gate.cols());
    if (inter, cols) != (up.rows(), up.cols()) {
        return Err(HfError::InvalidShape(format!(
            "gate ({inter},{cols}) != up ({},{})",
            up.rows(),
            up.cols()
        )));
    }
    let rows = 2 * inter;
    match (&gate, &up) {
        (PackedLinear::W4a16 { qw: g, sc: gs, .. }, PackedLinear::W4a16 { qw: u, sc: us, .. }) => {
            let (qw, sc) = interleave_w4a16_gate_up(g, gs, u, us, inter, cols)?;
            Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
        }
        (PackedLinear::Nvfp4 { qw: g, sc: gs, .. }, PackedLinear::Nvfp4 { qw: u, sc: us, .. }) => {
            let (qw, sc) = interleave_nvfp4_gate_up(g, gs, u, us, inter, cols)?;
            Ok(PackedLinear::Nvfp4 {
                rows,
                cols,
                qw,
                sc,
                global_scales: vec![gate.global_scale(), up.global_scale()],
            })
        }
        _ => concat_packed_linears(&[gate, up]),
    }
}

/// Loads a 1D RMSNorm weight tensor as `Vec<f32>`, optionally applying the `+1.0` shift.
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
/// pre-quantized linear projection when `<prefix>.weight` is absent — as packed FP16 LE bytes.
pub fn load_tensor_f16_bytes(
    loader: &SafetensorsLoader,
    key: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    if !loader.has(key) {
        if let Some(prefix) = key.strip_suffix(".weight") {
            let prequant_f32 = if loader_has_nvfp4(loader, prefix) {
                let m = load_nvfp4_matrix(loader, prefix)?;
                Some((
                    vec![m.rows, m.cols],
                    dequantize_unpack_nvfp4_g16(&m.qw, &m.sc, m.global_scale, m.rows, m.cols)?,
                ))
            } else if loader_has_prequant(loader, prefix) {
                let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
                Some((
                    vec![m.rows, m.cols],
                    dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?,
                ))
            } else {
                None
            };
            if let Some((sh, vals)) = prequant_f32 {
                return Ok((
                    sh,
                    cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec(),
                ));
            }
        }
    }
    let (info, raw) = loader.load_raw_bytes(key)?;
    let numel = info.numel();
    let check_bytes = |elem_bytes: usize| -> Result<(), HfError> {
        if raw.len() != numel * elem_bytes {
            return Err(HfError::InvalidShape(format!(
                "{} byte length {} mismatch for {key} ({:?})",
                info.dtype,
                raw.len(),
                info.shape
            )));
        }
        Ok(())
    };
    let out = match info.dtype.as_str() {
        "F16" => {
            check_bytes(2)?;
            raw
        }
        "BF16" => {
            check_bytes(2)?;
            bf16_bytes_to_f16_bytes(&raw)?
        }
        "F32" => {
            check_bytes(4)?;
            par_map_to_f16_bytes(raw.as_chunks::<4>().0, |&b| f32::from_le_bytes(b))
        }
        "F8_E4M3" => {
            check_bytes(1)?;
            if let Some(pfx) = key
                .strip_suffix(".weight")
                .filter(|p| loader_has_mxfp8(loader, p))
            {
                let (_, raw_s) = loader.load_u8(&format!("{pfx}.weight_scale"))?;
                let vals = dequantize_mxfp8_e4m3_ue8m0(&raw, &raw_s, info.shape[0], info.shape[1])?;
                cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec()
            } else if let Some(s_key) = key
                .strip_suffix(".weight")
                .and_then(|pfx| find_fp8_scale_key(loader, pfx))
            {
                let (s_shape, scales) = loader.load_f32(&s_key)?;
                let vals =
                    dequant_fp8_tensor_with_scale(&raw, &info.shape, &s_shape, &scales, key)?;
                cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec()
            } else {
                let lut = fp8_e4m3fn_lut();
                par_map_to_f16_bytes(&raw, |&b| lut[usize::from(b)])
            }
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported safetensors float dtype {other:?} for {key}"
            )));
        }
    };
    Ok((info.shape, out))
}

/// Loads a causal conv1d weight tensor `[C, 1, K]` (or `[C, K]`) transposed to tap-major `[K, C]` FP32.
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

pub(crate) fn par_collect_experts<T: Send>(
    num_experts: usize,
    f: impl Fn(usize) -> Result<T, HfError> + Sync + Send,
) -> Result<Vec<T>, HfError> {
    (0..num_experts).into_par_iter().map(f).collect()
}

/// Loads and repacks all `num_experts` pre-quantized routed MoE experts for one layer in parallel via `rayon`.
#[expect(
    clippy::too_many_arguments,
    reason = "public MoE expert loader signature used by downstream engine loaders"
)]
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
    load_moe_experts_layer_with_mone(
        loader,
        layer_prefix,
        layer,
        num_experts,
        moe_inter,
        hidden,
        moe_quant,
        fp8_block,
        None,
    )
}

/// Loads and repacks all retained routed MoE experts for one layer (honoring optional `MoNE`
/// sparse retained-expert mapping for both compact left-shifted `0..R` and original-indexed layouts).
#[expect(
    clippy::too_many_arguments,
    reason = "public MoNE-aware MoE expert loader signature matching load_moe_experts_layer"
)]
pub fn load_moe_experts_layer_with_mone(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    _fp8_block: (usize, usize),
    mone: Option<&MoneLayerMap>,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let unsupported = |prefix: &str| {
        HfError::UnsupportedDtype(format!(
            "Safetensors MoE expert {prefix} requires pre-quantized NVFP4, AutoRound, or compressed-tensors weights; online lossy W4/W3 quantization is not supported"
        ))
    };
    let st_indices = resolve_mone_safetensors_expert_indices(loader, &base, num_experts, mone);
    let bank_e = st_indices.len();
    let first_e = st_indices.first().copied().unwrap_or(0);

    let gu_bank = if loader_has_nvfp4(loader, &format!("{base}.{first_e}.gate_proj")) {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let g = load_nvfp4_matrix(loader, &format!("{base}.{e}.gate_proj"))?;
            let u = load_nvfp4_matrix(loader, &format!("{base}.{e}.up_proj"))?;
            let (qw, sc) = interleave_nvfp4_gate_up(&g.qw, &g.sc, &u.qw, &u.sc, moe_inter, hidden)?;
            Ok((qw, sc, vec![g.global_scale, u.global_scale]))
        })?;
        assemble_expert_bank_nvfp4(parts, bank_e, 2 * moe_inter, hidden)
    } else {
        let gu_dt = moe_quant.gate_up_dtype();
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let (gp, up) = (
                format!("{base}.{e}.gate_proj"),
                format!("{base}.{e}.up_proj"),
            );
            if !loader_has_prequant(loader, &gp) || !loader_has_prequant(loader, &up) {
                return Err(unsupported(&gp));
            }
            let (gm, um) = (
                load_prequant_matrix(loader, &gp, gu_dt)?,
                load_prequant_matrix(loader, &up, gu_dt)?,
            );
            match gu_dt {
                TensorDType::W4A16G128 => {
                    interleave_w4a16_gate_up(&gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden)
                }
                TensorDType::W3A16G64 => {
                    interleave_w3a16_gate_up(&gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden)
                }
                other => Err(HfError::UnsupportedDtype(format!(
                    "unsupported MoE gate_up dtype {other:?}"
                ))),
            }
        })?;
        assemble_expert_bank_w4_or_w3(parts, bank_e, 2 * moe_inter, hidden, gu_dt)
    };

    let dn_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "down_proj",
        &st_indices,
        hidden,
        moe_inter,
        moe_quant.down_dtype(),
    )?;

    Ok((gu_bank, dn_bank))
}

fn load_single_moe_proj_bank(
    loader: &SafetensorsLoader,
    base: &str,
    proj_name: &str,
    st_indices: &[usize],
    rows_per_expert: usize,
    cols: usize,
    prequant_dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    let bank_e = st_indices.len();
    let first_e = st_indices.first().copied().unwrap_or(0);
    if loader_has_nvfp4(loader, &format!("{base}.{first_e}.{proj_name}")) {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let m = load_nvfp4_matrix(loader, &format!("{base}.{e}.{proj_name}"))?;
            Ok((m.qw, m.sc, vec![m.global_scale]))
        })?;
        Ok(assemble_expert_bank_nvfp4(
            parts,
            bank_e,
            rows_per_expert,
            cols,
        ))
    } else {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let p = format!("{base}.{e}.{proj_name}");
            if !loader_has_prequant(loader, &p) {
                return Err(HfError::UnsupportedDtype(format!(
                    "Safetensors MoE expert {p} requires pre-quantized NVFP4, AutoRound, or compressed-tensors weights; online lossy W4/W3 quantization is not supported"
                )));
            }
            let m = load_prequant_matrix(loader, &p, prequant_dtype)?;
            Ok((m.qw, m.sc))
        })?;
        Ok(assemble_expert_bank_w4_or_w3(
            parts,
            bank_e,
            rows_per_expert,
            cols,
            prequant_dtype,
        ))
    }
}

/// Loads single-projection `ReLU^2` MoE routed experts (`up_proj` + `down_proj`, NO `gate_proj`)
/// for one `nemotron_h` Safetensors layer into `(up_bank, down_bank)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public single-projection ReLU^2 MoE loader matching load_moe_experts_layer"
)]
pub fn load_relu2_moe_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    _fp8_block: (usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let mixer_base = format!("{layer_prefix}{layer}.mixer.experts");
    let base = if loader_has_nvfp4(loader, &format!("{mixer_base}.0.up_proj"))
        || loader_has_prequant(loader, &format!("{mixer_base}.0.up_proj"))
    {
        mixer_base
    } else {
        format!("{layer_prefix}{layer}.mlp.experts")
    };
    let st_indices: Vec<usize> = (0..num_experts).collect();
    let up_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "up_proj",
        &st_indices,
        moe_inter,
        hidden,
        moe_quant.gate_up_dtype(),
    )?;
    let dn_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "down_proj",
        &st_indices,
        hidden,
        moe_inter,
        moe_quant.down_dtype(),
    )?;
    Ok((up_bank, dn_bank))
}

pub(crate) fn assemble_expert_bank_nvfp4(
    parts: Vec<(Vec<u32>, Vec<u8>, Vec<f32>)>,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> PackedExpertBank {
    let mut qw =
        Vec::with_capacity(num_experts * Nvfp4G16Spec::qweight_u32_count(rows_per_expert, cols));
    let mut sc =
        Vec::with_capacity(num_experts * Nvfp4G16Spec::scale_u8_count(rows_per_expert, cols));
    let mut global_scales = Vec::with_capacity(parts.iter().map(|(_, _, g)| g.len()).sum());
    for (q, s, g) in parts {
        qw.extend_from_slice(&q);
        sc.extend_from_slice(&s);
        global_scales.extend_from_slice(&g);
    }
    PackedExpertBank::Nvfp4 {
        num_experts,
        rows_per_expert,
        cols,
        qw,
        sc,
        global_scales,
    }
}

pub(crate) fn concat_u32_and<S: Copy>(parts: Vec<(Vec<u32>, Vec<S>)>) -> (Vec<u32>, Vec<S>) {
    let mut qw = Vec::with_capacity(parts.iter().map(|(q, _)| q.len()).sum());
    let mut sc = Vec::with_capacity(parts.iter().map(|(_, s)| s.len()).sum());
    for (q, s) in parts {
        qw.extend_from_slice(&q);
        sc.extend_from_slice(&s);
    }
    (qw, sc)
}

pub(crate) fn assemble_expert_bank_w4_or_w3(
    parts: Vec<(Vec<u32>, Vec<u16>)>,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    dtype: TensorDType,
) -> PackedExpertBank {
    let (qw, sc) = concat_u32_and(parts);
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

const fn w4_or_q8_dtype(use_q8: bool) -> TensorDType {
    if use_q8 {
        TensorDType::Q8_0
    } else {
        TensorDType::W4A16G128
    }
}

fn load_w4_or_q8_direct(
    loader: &SafetensorsLoader,
    prefix: &str,
    use_q8: bool,
) -> Result<(usize, usize, Vec<u8>, Vec<u8>), HfError> {
    let packed = load_linear_inner(
        loader,
        prefix,
        w4_or_q8_dtype(use_q8),
        false,
        !use_q8,
        find_fp8_scale_key(loader, prefix).is_some(),
        load_linear_or_fp8_f32,
    )?;
    Ok((
        packed.rows(),
        packed.cols(),
        packed.qweight_bytes().to_vec(),
        packed.scale_bytes().to_vec(),
    ))
}

pub(crate) fn probe_linear_dims(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<Option<(usize, usize)>, HfError> {
    let w_key = format!("{prefix}.weight");
    if loader.has(&w_key) {
        let sh = &loader.tensor_info(&w_key)?.2.shape;
        return Ok((sh.len() == 2).then(|| (sh[0], sh[1])));
    }
    let qw_key = format!("{prefix}.qweight");
    if loader.has(&qw_key) {
        let sh = &loader.tensor_info(&qw_key)?.2.shape;
        return Ok((sh.len() == 2).then(|| (sh[1], sh[0] * W4A16G128Spec::PACK_PER_U32)));
    }
    let wp_key = format!("{prefix}.weight_packed");
    if loader.has(&wp_key) {
        let sh = &loader.tensor_info(&wp_key)?.2.shape;
        let mult = if loader.has(&format!("{prefix}.weight_global_scale")) {
            2
        } else {
            W4A16G128Spec::PACK_PER_U32
        };
        return Ok((sh.len() == 2).then(|| (sh[0], sh[1] * mult)));
    }
    Ok(None)
}

fn load_dhc_up_padded(
    loader: &SafetensorsLoader,
    up_prefix: &str,
    hc_hidden: usize,
    lowrank: usize,
    use_q8: bool,
) -> Result<(usize, Vec<u8>, Vec<u8>), HfError> {
    if lowrank.is_multiple_of(W4A16G128Spec::GROUP_SIZE) {
        let (_, _, qw, sc) = load_w4_or_q8_direct(loader, up_prefix, use_q8)?;
        return Ok((lowrank, qw, sc));
    }
    let (ush, up) = load_linear_or_fp8_f32(loader, up_prefix)?;
    if ush != [hc_hidden, lowrank] {
        return Err(HfError::InvalidShape(format!(
            "DHC {up_prefix} expected [{hc_hidden}, {lowrank}], got {ush:?}"
        )));
    }
    let up_k_pad = align_up_u64(lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
    let mut up_padded = vec![0.0f32; hc_hidden * up_k_pad];
    for r in 0..hc_hidden {
        up_padded[r * up_k_pad..r * up_k_pad + lowrank]
            .copy_from_slice(&up[r * lowrank..(r + 1) * lowrank]);
    }
    let dt = if use_q8 {
        TensorDType::Q8_0
    } else {
        TensorDType::W4A16G128
    };
    let packed = pack_f32_linear(&up_padded, hc_hidden, up_k_pad, dt)?;
    Ok((
        up_k_pad,
        packed.qweight_bytes().to_vec(),
        packed.scale_bytes().to_vec(),
    ))
}

/// Loads one Dynamic Hyper-Connections (`hc = 4`) block from `loader` at `prefix`.
pub fn load_dynamic_hc(
    loader: &SafetensorsLoader,
    prefix: &str,
    use_q8: bool,
    has_inject: bool,
) -> Result<DynamicHcPacked, HfError> {
    let (down_prefix, up_prefix) = (
        format!("{prefix}.input_mix_weight_down"),
        format!("{prefix}.input_mix_weight_up"),
    );
    let inject_prefix = format!("{prefix}.block_inject_weight");
    let Some((lr, h)) = probe_linear_dims(loader, &down_prefix)? else {
        return Err(HfError::MissingAsset(format!(
            "missing 2D DHC down weight for {down_prefix}"
        )));
    };
    let Some((uh, ulr)) = probe_linear_dims(loader, &up_prefix)? else {
        return Err(HfError::MissingAsset(format!(
            "missing 2D DHC up weight for {up_prefix}"
        )));
    };
    if lr != ulr || h != uh {
        return Err(HfError::InvalidShape(format!(
            "DHC {prefix} incompatible down [{lr}, {h}] vs up [{uh}, {ulr}]"
        )));
    }
    let (d_res, u_res) = rayon::join(
        || load_w4_or_q8_direct(loader, &down_prefix, use_q8),
        || load_dhc_up_padded(loader, &up_prefix, h, lr, use_q8),
    );
    let ((_, _, down_qw, down_sc), (up_k_pad, up_qw, up_sc)) = (d_res?, u_res?);
    let inject_f16 = has_inject
        .then(|| load_tensor_f16_bytes(loader, &format!("{inject_prefix}.weight")).map(|(_, b)| b))
        .transpose()?;
    Ok(DynamicHcPacked {
        dtype: w4_or_q8_dtype(use_q8),
        lowrank: lr,
        up_k_pad,
        down_qw,
        down_sc,
        up_qw,
        up_sc,
        inject_f16,
    })
}

/// Loads Layer-1 PLE hash metadata, RMSNorm `(1+w)` vectors, and tap-major causal conv1d weights.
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

fn gather_f32_rows_and_pack_q8(
    w_f32: &[f32],
    total_rows: usize,
    cols: usize,
    row_ids: &[u32],
    label: &str,
) -> Result<PackedLinear, HfError> {
    let mut gathered = Vec::with_capacity(row_ids.len() * cols);
    for &rid in row_ids {
        let r = rid as usize;
        if r >= total_rows {
            return Err(HfError::InvalidInput(format!(
                "row_id {rid} out of bounds for {label} total_rows={total_rows}"
            )));
        }
        gathered.extend_from_slice(&w_f32[r * cols..(r + 1) * cols]);
    }
    let (qw, sc) = quantize_pack_q8_g128(&gathered, row_ids.len(), cols)?;
    Ok(PackedLinear::Q8 {
        rows: row_ids.len(),
        cols,
        qw,
        sc,
    })
}

fn extract_pruned_fp8_lm_head(
    loader: &SafetensorsLoader,
    w_key: &str,
    prefix: &str,
    row_ids: &[u32],
    is_mxfp8: bool,
) -> Result<PackedLinear, HfError> {
    let (_, _, info) = loader.tensor_info(w_key)?;
    let (total_rows, cols) = (info.shape[0], info.shape[1]);
    let mut gathered_w = vec![0u8; row_ids.len() * cols];
    if is_mxfp8 {
        let scale_cols = cols / 32;
        let s_key = format!("{prefix}.weight_scale");
        let mut gathered_s = vec![0u8; row_ids.len() * scale_cols];
        gathered_w
            .par_chunks_mut(cols)
            .zip(gathered_s.par_chunks_mut(scale_cols))
            .zip(row_ids.par_iter())
            .try_for_each(|((dw, ds), &rid)| {
                let r = rid as usize;
                if r >= total_rows {
                    return Err(HfError::InvalidInput(format!(
                        "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                    )));
                }
                loader.read_tensor_range(w_key, (r * cols) as u64, dw)?;
                loader.read_tensor_range(&s_key, (r * scale_cols) as u64, ds)
            })?;
        let (qw, sc) = pack_mxfp8_g32_from_raw(&gathered_w, &gathered_s, row_ids.len(), cols)?;
        Ok(PackedLinear::Mxfp8 {
            rows: row_ids.len(),
            cols,
            qw,
            sc,
        })
    } else {
        let s_key = find_fp8_scale_key(loader, prefix).ok_or_else(|| {
            HfError::MissingAsset(format!("FP8_E4M3 {prefix} missing weight_scale"))
        })?;
        let (_, all_scales) = loader.load_f32(&s_key)?;
        let mut gathered_s = vec![0.0f32; row_ids.len()];
        gathered_w
            .par_chunks_mut(cols)
            .zip(gathered_s.par_iter_mut())
            .zip(row_ids.par_iter())
            .try_for_each(|((dw, ds), &rid)| {
                let r = rid as usize;
                if r >= total_rows {
                    return Err(HfError::InvalidInput(format!(
                        "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                    )));
                }
                *ds = if all_scales.len() == 1 {
                    all_scales[0]
                } else {
                    all_scales[r]
                };
                loader.read_tensor_range(w_key, (r * cols) as u64, dw)
            })?;
        let (qw, sc) = pack_fp8_e4m3_from_raw(&gathered_w, &gathered_s, row_ids.len(), cols)?;
        Ok(PackedLinear::Fp8E4M3 {
            rows: row_ids.len(),
            cols,
            qw,
            sc,
        })
    }
}

pub(crate) fn extract_pruned_lm_head_for_key<F>(
    loader: &SafetensorsLoader,
    w_key: &str,
    row_ids: &[u32],
    check_fp8_scale_inv: bool,
    load_f32_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    let prefix = w_key.strip_suffix(".weight").unwrap_or(w_key);
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        let (qw, sc) = gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols)?;
        return Ok(PackedLinear::W4a16 {
            rows: row_ids.len(),
            cols: m.cols,
            qw,
            sc,
        });
    }
    if loader_has_mxfp8(loader, prefix) {
        return extract_pruned_fp8_lm_head(loader, w_key, prefix, row_ids, true);
    }
    if loader_has_fp8_per_channel(loader, prefix) {
        return extract_pruned_fp8_lm_head(loader, w_key, prefix, row_ids, false);
    }
    let has_scale_inv = check_fp8_scale_inv && loader.has(&format!("{prefix}.weight_scale_inv"));
    if !has_scale_inv {
        let (_, _, info) = loader.tensor_info(w_key)?;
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
                            "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                        )));
                    }
                    loader.read_tensor_range(w_key, (r * row_bytes) as u64, dst)
                })?;
            let (qw, sc) = quantize_pack_q8_g128_bf16(&gathered_bf16, row_ids.len(), cols)?;
            return Ok(PackedLinear::Q8 {
                rows: row_ids.len(),
                cols,
                qw,
                sc,
            });
        }
    }
    let (shape, w_f32) = load_f32_fallback(loader, prefix)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D lm_head for {w_key}, got {shape:?}"
        )));
    }
    gather_f32_rows_and_pack_q8(&w_f32, shape[0], shape[1], row_ids, w_key)
}

/// Extracts pruned `lm_head` rows directly from a local Safetensors target directory
/// (lossless `W4A16_G128` for pre-quantized checkpoints, `Q8_0` for MXFP8/BF16/F16/NVFP4).
pub(crate) fn extract_pruned_lm_head_from_safetensors(
    target_path: &Path,
    row_ids: &[u32],
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let loader = SafetensorsLoader::open(target_path)?;
    if loader_has_nvfp4(&loader, "lm_head") {
        let nv = load_nvfp4_matrix(&loader, "lm_head")?;
        let w_f32 = dequantize_unpack_nvfp4_g16(&nv.qw, &nv.sc, nv.global_scale, nv.rows, nv.cols)?;
        return gather_f32_rows_and_pack_q8(&w_f32, nv.rows, nv.cols, row_ids, "target lm_head");
    }
    if loader_has_prequant(&loader, "lm_head") {
        let m = load_prequant_matrix(&loader, "lm_head", TensorDType::W4A16G128)?;
        let (qw, sc) = gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols)?;
        return Ok(PackedLinear::W4a16 {
            rows: row_ids.len(),
            cols: m.cols,
            qw,
            sc,
        });
    }
    let w_key = loader
        .find_first(&[
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            HfError::MissingAsset(format!(
                "target HF dir {} missing lm_head.weight / embed_tokens.weight",
                loader.model_dir().display()
            ))
        })?
        .to_owned();
    extract_pruned_lm_head_for_key(&loader, &w_key, row_ids, true, |l, p| {
        load_f32_or_fp8(l, p, Some(fp8_block))
    })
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

/// Quantizes one 64-element FP32 group into `Q8_0_G64` (`i8` weights + FP16 group scale bits).
#[inline]
pub(crate) fn quantize_q8_g64_block(vals: &[f32; 64], dst: &mut [i8; 64]) -> u16 {
    let amax = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let sc_h = xedeek_core::quant::f32_to_f16_bits(if amax > 1e-12 { amax / 127.0 } else { 0.0 });
    let q_sc = xedeek_core::quant::f16_bits_to_f32(sc_h);
    let inv_sc = if q_sc > 0.0 { 1.0 / q_sc } else { 0.0 };
    for (d, &v) in dst.iter_mut().zip(vals) {
        *d = ((v * inv_sc).round_ties_even() as i32).clamp(-127, 127) as i8;
    }
    sc_h
}

/// Extracts `W_uk[h]` (`[d_nope, kv_lora_rank]`) per head from row-major FP32 `kv_b_proj`,
/// transposes each head to `W_uk_T[h, kv_lora_rank, d_nope]`, and quantizes in `Q8_0_G64` blocks.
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
    let (num_g, head_rows) = (d_nope / 64, d_nope + d_v);
    let (per_head_q8, per_head_sc) = (kv_lora_rank * d_nope, kv_lora_rank * num_g);
    let (mut out_q8, mut out_sc) = (
        vec![0i8; n_heads * per_head_q8],
        vec![0u16; n_heads * per_head_sc],
    );
    out_q8
        .par_chunks_mut(per_head_q8)
        .zip(out_sc.par_chunks_mut(per_head_sc))
        .enumerate()
        .for_each(|(h, (h_q8, h_sc))| {
            let row_base = h * head_rows;
            for r in 0..kv_lora_rank {
                for g in 0..num_g {
                    let vals = std::array::from_fn::<f32, 64, _>(|j| {
                        w_kv_b_f32[(row_base + g * 64 + j) * kv_lora_rank + r]
                    });
                    let dst: &mut [i8; 64] = (&mut h_q8
                        [r * d_nope + g * 64..r * d_nope + (g + 1) * 64])
                        .try_into()
                        .expect("64-element slice");
                    h_sc[r * num_g + g] = quantize_q8_g64_block(&vals, dst);
                }
            }
        });
    Ok((out_q8, out_sc))
}

/// Loads `kv_b_proj` and builds the pre-transposed `Q8_0_G64` `W_uk_T` matrix for `MlaAbsorbQ`.
#[expect(
    clippy::too_many_arguments,
    reason = "public MLA projection loader signature used by downstream engine loaders"
)]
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
        PackedLinear::F16 { weights, .. } => crate::safetensors::decode_safetensors_f32(
            weights,
            "F16",
            expected_rows * kv_lora_rank,
            prefix,
        )?,
        PackedLinear::W4a16 { qw, sc, rows, cols } => {
            dequantize_unpack_w4a16_g128(qw, sc, *rows, *cols)?
        }
        PackedLinear::W4a16G32Asym { qw, sc, rows, cols } => {
            dequantize_unpack_w4a16_g32_asym(qw, sc, *rows, *cols)?
        }
        PackedLinear::Q8 { qw, sc, rows, cols } => unpack_q8_g128(qw, sc, *rows, *cols)?,
        PackedLinear::Nvfp4 {
            qw, sc, rows, cols, ..
        } => dequantize_unpack_nvfp4_g16(qw, sc, kv_b.global_scale(), *rows, *cols)?,
        PackedLinear::Mxfp8 { qw, sc, rows, cols } => {
            dequantize_unpack_mxfp8_g32(qw, sc, *rows, *cols)?
        }
        PackedLinear::Fp8E4M3 { qw, sc, rows, cols } => {
            dequantize_unpack_fp8_e4m3(qw, sc, *rows, *cols)?
        }
        PackedLinear::Q6k { qw, sc, rows, cols } => dequantize_unpack_q6_k(qw, sc, *rows, *cols)?,
        PackedLinear::Q5k { qw, sc, rows, cols } => dequantize_unpack_q5_k(qw, sc, *rows, *cols)?,
        PackedLinear::LowBit {
            dtype,
            qw,
            sc,
            rows,
            cols,
        } => {
            let dec = match dtype {
                TensorDType::Iq4Xs => decode_iq4_xs_tile_blk,
                TensorDType::Q3K => decode_q3_k_tile_blk,
                TensorDType::Iq3Xxs => decode_iq3_xxs_tile_blk,
                TensorDType::Iq3S => decode_iq3_s_tile_blk,
                other => {
                    return Err(HfError::UnsupportedDtype(format!(
                        "unsupported LowBit MLA kv_b dtype {other:?}"
                    )))
                }
            };
            let spec = dtype.quant_spec().ok_or_else(|| {
                HfError::UnsupportedDtype(format!("missing QuantSpec for {dtype:?}"))
            })?;
            dequantize_unpack_lowbit(
                qw,
                sc,
                (*rows, *cols),
                (spec.u32_per_tile_group, spec.scale_elems_per_tile_group),
                dec,
            )?
        }
    };
    let (w_uk_t_q8, w_uk_t_sc) = pack_w_uk_t_q8_g64(&w_f32, n_heads, d_nope, d_v, kv_lora_rank)?;
    Ok(MlaKvBProjPacked {
        kv_b,
        w_uk_t_q8,
        w_uk_t_sc,
    })
}
