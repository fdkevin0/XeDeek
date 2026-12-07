//! Typed enum definitions for packed tensor data types and attention output gates.
//!
//! `AttnGateType` discriminants match the C++ ESIMD kernel ABI (`src/kernels/esimd_abi_types.hpp`).

use crate::quant::nvfp4::Nvfp4G16Spec;
use crate::quant::q8::Q8G128Spec;
use crate::quant::w3a16::W3A16G64Spec;
use crate::quant::w4a16::W4A16G128Spec;
use crate::CoreError;

/// Packed tensor storage data type used by `xedeek-hf` and GPU/CPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TensorDType {
    /// IEEE-754 binary16 floating point.
    F16 = 0,
    /// IEEE-754 binary32 floating point.
    F32 = 1,
    /// Symmetric INT4 per-group-128 tiled layout for A770 ESIMD/XMX.
    W4A16G128 = 2,
    /// Symmetric INT8 per-group-128 tiled layout.
    Q8_0 = 3,
    /// Unsigned 32-bit integer array (e.g. vocab maps).
    U32 = 4,
    /// Symmetric 3-bit per-group-64 split-plane (`lo2` + `hi1`) layout.
    W3A16G64 = 5,
    /// Lossless NVFP4 (`E2M1` 4-bit nibbles, `FP8_E4M3FN` group-16 scales, `4.50 bpp`).
    Nvfp4G16 = 6,
    /// Raw OCP `FP8_E4M3FN` byte tensor (e.g. `NVFP4_G16` group-16 block scales).
    Fp8E4M3 = 7,
    /// Lossless MXFP4 (`E2M1` 4-bit nibbles, `UE8M0` group-32 scales, `4.25 bpp`).
    Mxfp4G32 = 8,
}

impl TryFrom<u32> for TensorDType {
    type Error = CoreError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::F16),
            1 => Ok(Self::F32),
            2 => Ok(Self::W4A16G128),
            3 => Ok(Self::Q8_0),
            4 => Ok(Self::U32),
            5 => Ok(Self::W3A16G64),
            6 => Ok(Self::Nvfp4G16),
            7 => Ok(Self::Fp8E4M3),
            8 => Ok(Self::Mxfp4G32),
            _ => Err(CoreError::UnknownDiscriminant {
                kind: "TensorDType",
                value,
            }),
        }
    }
}

/// Attention output gating activation used by Qwen3.8 models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum AttnGateType {
    /// No attention output gate.
    #[default]
    None = 0,
    /// Swish/SiLU attention output gate (Qwen3.8-27B).
    Swish = 1,
    /// Sigmoid attention output gate (Qwen3.8-Flash-Next).
    Sigmoid = 2,
}

impl TryFrom<u32> for AttnGateType {
    type Error = CoreError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Swish),
            2 => Ok(Self::Sigmoid),
            _ => Err(CoreError::UnknownDiscriminant {
                kind: "AttnGateType",
                value,
            }),
        }
    }
}

/// Weight quantization format for dense/linear projections (`W4A16_G128`, `Q8_0_G128`, or `NVFP4_G16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WeightQuant {
    /// 4-bit symmetric group-128 weights with FP16 group scales (`W4A16_G128`).
    #[default]
    W4A16G128,
    /// 8-bit symmetric group-128 weights with FP16 group scales (`Q8_0_G128`).
    Q8G128,
    /// 4-bit E2M1 group-16 weights with FP8 E4M3FN group scales and FP32 global scale (`NVFP4_G16`).
    Nvfp4G16,
}

impl WeightQuant {
    /// Packed quantized weight payload size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn qweight_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::qweight_u32_count(out_features, in_features) * 4,
            Self::Q8G128 => Q8G128Spec::qweight_u32_count(out_features, in_features) * 4,
            Self::Nvfp4G16 => Nvfp4G16Spec::qweight_u32_count(out_features, in_features) * 4,
        }
    }

    /// Group scale payload size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn scale_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::scale_f16_count(out_features, in_features) * 2,
            Self::Q8G128 => Q8G128Spec::scale_f16_count(out_features, in_features) * 2,
            Self::Nvfp4G16 => Nvfp4G16Spec::scale_u8_count(out_features, in_features),
        }
    }

    /// Combined packed weight + group scale size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn total_weight_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W4A16G128 => W4A16G128Spec::total_weight_bytes(out_features, in_features),
            Self::Q8G128 => Q8G128Spec::total_weight_bytes(out_features, in_features),
            Self::Nvfp4G16 => Nvfp4G16Spec::total_weight_bytes(out_features, in_features),
        }
    }

    /// Converts a [`TensorDType`] into [`WeightQuant`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if `dtype` is not a supported dense linear weight format.
    pub fn from_tensor_dtype(dtype: TensorDType) -> Result<Self, CoreError> {
        match dtype {
            TensorDType::W4A16G128 => Ok(Self::W4A16G128),
            TensorDType::Q8_0 => Ok(Self::Q8G128),
            TensorDType::Nvfp4G16 => Ok(Self::Nvfp4G16),
            other => Err(CoreError::Validation(format!(
                "unsupported linear weight dtype {other:?} (expected W4A16G128, Q8_0, or Nvfp4G16)"
            ))),
        }
    }

    /// Converts this [`WeightQuant`] back to its [`TensorDType`] discriminant.
    #[inline]
    #[must_use]
    pub const fn to_tensor_dtype(self) -> TensorDType {
        match self {
            Self::W4A16G128 => TensorDType::W4A16G128,
            Self::Q8G128 => TensorDType::Q8_0,
            Self::Nvfp4G16 => TensorDType::Nvfp4G16,
        }
    }

    /// Short telemetry label for this linear weight format.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::W4A16G128 => "w4a16_g128",
            Self::Q8G128 => "q8_g128",
            Self::Nvfp4G16 => "nvfp4_g16",
        }
    }
}

impl TryFrom<TensorDType> for WeightQuant {
    type Error = CoreError;

    fn try_from(dtype: TensorDType) -> Result<Self, Self::Error> {
        Self::from_tensor_dtype(dtype)
    }
}

impl From<WeightQuant> for TensorDType {
    fn from(quant: WeightQuant) -> Self {
        quant.to_tensor_dtype()
    }
}

/// Routed MoE expert quantization format across all engines (`W3A16G64`, `W4A16G128`, `Nvfp4G16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExpertQuant {
    /// 3-bit asymmetric group-64 (`W3A16_G64`).
    W3A16G64,
    /// 4-bit symmetric group-128 (`W4A16_G128`).
    #[default]
    W4A16G128,
    /// 4-bit E2M1 group-16 + FP8 E4M3FN scales + FP32 global scale (`NVFP4_G16`).
    Nvfp4G16,
}

impl ExpertQuant {
    /// Converts a [`TensorDType`] into [`ExpertQuant`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if `dtype` is not a supported MoE expert format.
    pub fn from_tensor_dtype(dtype: TensorDType) -> Result<Self, CoreError> {
        match dtype {
            TensorDType::W3A16G64 => Ok(Self::W3A16G64),
            TensorDType::W4A16G128 => Ok(Self::W4A16G128),
            TensorDType::Nvfp4G16 => Ok(Self::Nvfp4G16),
            other => Err(CoreError::Validation(format!(
                "unsupported MoE expert dtype {other:?} (expected W3A16G64, W4A16G128, or Nvfp4G16)"
            ))),
        }
    }

    /// Converts this [`ExpertQuant`] back to its [`TensorDType`] discriminant.
    #[inline]
    #[must_use]
    pub const fn to_tensor_dtype(self) -> TensorDType {
        match self {
            Self::W3A16G64 => TensorDType::W3A16G64,
            Self::W4A16G128 => TensorDType::W4A16G128,
            Self::Nvfp4G16 => TensorDType::Nvfp4G16,
        }
    }

    /// Packed qweight size in `u32` words for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn qweight_u32_count(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W3A16G64 => W3A16G64Spec::qweights_bytes(out_features, in_features) / 4,
            Self::W4A16G128 => W4A16G128Spec::qweight_u32_count(out_features, in_features),
            Self::Nvfp4G16 => Nvfp4G16Spec::qweight_u32_count(out_features, in_features),
        }
    }

    /// Packed qweight payload size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn qweight_bytes(self, out_features: usize, in_features: usize) -> usize {
        self.qweight_u32_count(out_features, in_features) * 4
    }

    /// Group scale payload size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn scale_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W3A16G64 => W3A16G64Spec::scales_bytes(out_features, in_features),
            Self::W4A16G128 => W4A16G128Spec::scale_f16_count(out_features, in_features) * 2,
            Self::Nvfp4G16 => Nvfp4G16Spec::scale_u8_count(out_features, in_features),
        }
    }

    /// Combined packed weight + group scale size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn total_weight_bytes(self, out_features: usize, in_features: usize) -> usize {
        self.qweight_bytes(out_features, in_features) + self.scale_bytes(out_features, in_features)
    }

    /// Short telemetry label for this expert format.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::W3A16G64 => "w3a16_g64",
            Self::W4A16G128 => "w4a16_g128",
            Self::Nvfp4G16 => "nvfp4_g16",
        }
    }
}

impl TryFrom<TensorDType> for ExpertQuant {
    type Error = CoreError;

    fn try_from(dtype: TensorDType) -> Result<Self, Self::Error> {
        Self::from_tensor_dtype(dtype)
    }
}

impl From<ExpertQuant> for TensorDType {
    fn from(quant: ExpertQuant) -> Self {
        quant.to_tensor_dtype()
    }
}
