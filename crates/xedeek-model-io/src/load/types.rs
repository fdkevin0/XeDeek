//! Typed packed linear and MoE expert bank containers ready for direct GPU upload.

use bytemuck::cast_slice;
use xedeek_core::TensorDType;

use crate::prequant::{PackedFp8Kind, PackedFp8Matrix, PackedMatrix, PackedNvfp4Matrix};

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

    pub(crate) fn from_fp8_kind(k: PackedFp8Kind) -> Self {
        match k {
            PackedFp8Kind::Mxfp8 { rows, cols, qw, sc } => Self::Mxfp8 { rows, cols, qw, sc },
            PackedFp8Kind::Fp8E4M3 { rows, cols, qw, sc } => Self::Fp8E4M3 { rows, cols, qw, sc },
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
    /// Lossless `MXFP8_G32` expert weights (`[E, rows_per_expert, cols]`, `8.25 bpw`).
    Mxfp8 {
        /// Number of experts (`E`).
        num_experts: usize,
        /// Output rows per expert (`2*I` for fused `w13`, `H` for `down`).
        rows_per_expert: usize,
        /// Input width (`H` for `w13`, `I` for `down`).
        cols: usize,
        /// Packed tiled `u32` FP8 E4M3FN words (`E * Mxfp8G32Spec::qweight_u32_count`).
        qw: Vec<u32>,
        /// Packed tiled `u8` UE8M0 group-32 scales (`E * Mxfp8G32Spec::scale_u8_count`).
        sc: Vec<u8>,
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
            Self::Mxfp8 { .. } => TensorDType::Mxfp8G32,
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
            | Self::Mxfp8 { num_experts, .. }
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
            | Self::Mxfp8 { qw, .. }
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
            Self::Nvfp4 { sc, .. } | Self::Mxfp8 { sc, .. } | Self::LowBit { sc, .. } => sc,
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
