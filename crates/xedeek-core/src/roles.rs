//! Typed enum definitions for packed tensor data types and attention output gates (C++ ESIMD ABI).

use crate::quant::mxfp4::Mxfp4G32Spec;
use crate::quant::nvfp4::Nvfp4G16Spec;
use crate::quant::q8::Q8G128Spec;
use crate::quant::w3a16::W3A16G64Spec;
use crate::quant::w4a16::W4A16G128Spec;
use crate::quant::w4a16_g32_asym::W4A16G32AsymSpec;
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
    /// Asymmetric unsigned INT4 (`0..=15`) per-group-32 tiled layout with FP16 `(scale, min)` (`5.00 bpw`).
    W4A16G32Asym = 9,
}

macro_rules! impl_try_from_u32 {
    ($ty:ty, $kind:literal, { $($val:literal => $var:ident),+ $(,)? }) => {
        impl TryFrom<u32> for $ty {
            type Error = CoreError;
            fn try_from(value: u32) -> Result<Self, Self::Error> {
                match value {
                    $($val => Ok(Self::$var),)+
                    _ => Err(CoreError::UnknownDiscriminant { kind: $kind, value }),
                }
            }
        }
    };
}

macro_rules! impl_quant_conversions {
    ($ty:ty, $role:literal, $expected:literal, { $($var:ident => ($dtype:ident, $label:literal)),+ $(,)? }) => {
        impl $ty {
            /// Converts a [`TensorDType`] into this quantization format.
            pub fn from_tensor_dtype(dtype: TensorDType) -> Result<Self, CoreError> {
                match dtype {
                    $(TensorDType::$dtype => Ok(Self::$var),)+
                    other => Err(CoreError::Validation(format!(
                        "unsupported {} dtype {other:?} (expected {})",
                        $role, $expected
                    ))),
                }
            }

            /// Converts this quantization format back to its [`TensorDType`] discriminant.
            #[inline]
            #[must_use]
            pub const fn to_tensor_dtype(self) -> TensorDType {
                match self {
                    $(Self::$var => TensorDType::$dtype,)+
                }
            }

            /// Combined packed weight + group scale size in bytes for `[out_features, in_features]`.
            #[inline]
            #[must_use]
            pub const fn total_weight_bytes(self, out_features: usize, in_features: usize) -> usize {
                self.qweight_bytes(out_features, in_features)
                    + self.scale_bytes(out_features, in_features)
            }

            /// Short telemetry label for this quantization format.
            #[inline]
            #[must_use]
            pub const fn label(self) -> &'static str {
                match self {
                    $(Self::$var => $label,)+
                }
            }
        }

        impl TryFrom<TensorDType> for $ty {
            type Error = CoreError;
            fn try_from(dtype: TensorDType) -> Result<Self, Self::Error> {
                Self::from_tensor_dtype(dtype)
            }
        }

        impl From<$ty> for TensorDType {
            fn from(quant: $ty) -> Self {
                quant.to_tensor_dtype()
            }
        }
    };
}

impl_try_from_u32!(TensorDType, "TensorDType", {
    0 => F16, 1 => F32, 2 => W4A16G128, 3 => Q8_0, 4 => U32,
    5 => W3A16G64, 6 => Nvfp4G16, 7 => Fp8E4M3, 8 => Mxfp4G32, 9 => W4A16G32Asym,
});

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

impl_try_from_u32!(AttnGateType, "AttnGateType", { 0 => None, 1 => Swish, 2 => Sigmoid });

/// Device weight format for dense projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WeightQuant {
    /// Row-major FP16 weights without group scales.
    F16,
    /// 4-bit symmetric group-128 weights with FP16 group scales (`W4A16_G128`).
    #[default]
    W4A16G128,
    /// 4-bit asymmetric unsigned group-32 weights with FP16 `(scale, min)` pairs (`W4A16_G32_ASYM`).
    W4A16G32Asym,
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
            Self::F16 => out_features * in_features * 2,
            Self::W4A16G128 => W4A16G128Spec::qweight_u32_count(out_features, in_features) * 4,
            Self::W4A16G32Asym => W4A16G32AsymSpec::qweight_bytes(out_features, in_features),
            Self::Q8G128 => Q8G128Spec::qweight_u32_count(out_features, in_features) * 4,
            Self::Nvfp4G16 => Nvfp4G16Spec::qweight_u32_count(out_features, in_features) * 4,
        }
    }

    /// Group scale payload size in bytes for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn scale_bytes(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::F16 => 0,
            Self::W4A16G128 => W4A16G128Spec::scale_f16_count(out_features, in_features) * 2,
            Self::W4A16G32Asym => W4A16G32AsymSpec::scale_min_bytes(out_features, in_features),
            Self::Q8G128 => Q8G128Spec::scale_f16_count(out_features, in_features) * 2,
            Self::Nvfp4G16 => Nvfp4G16Spec::scale_u8_count(out_features, in_features),
        }
    }
}

impl_quant_conversions!(WeightQuant, "linear weight", "F16, W4A16G128, W4A16G32Asym, Q8_0, or Nvfp4G16", {
    F16 => (F16, "f16"),
    W4A16G128 => (W4A16G128, "w4a16_g128"),
    W4A16G32Asym => (W4A16G32Asym, "w4a16_g32_asym"),
    Q8G128 => (Q8_0, "q8_g128"),
    Nvfp4G16 => (Nvfp4G16, "nvfp4_g16"),
});

/// Routed MoE expert quantization format across all engines (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, `Nvfp4G16`, `Mxfp4G32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExpertQuant {
    /// 3-bit asymmetric group-64 (`W3A16_G64`).
    W3A16G64,
    /// 4-bit symmetric group-128 (`W4A16_G128`).
    #[default]
    W4A16G128,
    /// 4-bit asymmetric unsigned group-32 with FP16 `(scale, min)` (`W4A16_G32_ASYM`).
    W4A16G32Asym,
    /// 4-bit E2M1 group-16 + FP8 E4M3FN scales + FP32 global scale (`NVFP4_G16`).
    Nvfp4G16,
    /// 4-bit E2M1 group-32 + UE8M0 scales (`MXFP4_G32`).
    Mxfp4G32,
}

impl ExpertQuant {
    /// Packed qweight size in `u32` words for `[out_features, in_features]`.
    #[inline]
    #[must_use]
    pub const fn qweight_u32_count(self, out_features: usize, in_features: usize) -> usize {
        match self {
            Self::W3A16G64 => W3A16G64Spec::qweights_bytes(out_features, in_features) / 4,
            Self::W4A16G128 => W4A16G128Spec::qweight_u32_count(out_features, in_features),
            Self::W4A16G32Asym => W4A16G32AsymSpec::qweight_u32_count(out_features, in_features),
            Self::Nvfp4G16 => Nvfp4G16Spec::qweight_u32_count(out_features, in_features),
            Self::Mxfp4G32 => Mxfp4G32Spec::qweight_u32_count(out_features, in_features),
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
            Self::W4A16G32Asym => W4A16G32AsymSpec::scale_min_bytes(out_features, in_features),
            Self::Nvfp4G16 => Nvfp4G16Spec::scale_u8_count(out_features, in_features),
            Self::Mxfp4G32 => Mxfp4G32Spec::scale_u8_count(out_features, in_features),
        }
    }
}

impl_quant_conversions!(ExpertQuant, "MoE expert", "W3A16G64, W4A16G128, W4A16G32Asym, Nvfp4G16, or Mxfp4G32", {
    W3A16G64 => (W3A16G64, "w3a16_g64"),
    W4A16G128 => (W4A16G128, "w4a16_g128"),
    W4A16G32Asym => (W4A16G32Asym, "w4a16_g32_asym"),
    Nvfp4G16 => (Nvfp4G16, "nvfp4_g16"),
    Mxfp4G32 => (Mxfp4G32, "mxfp4_g32"),
});

/// Vendor-agnostic semantic memory access class for GPU buffer allocation and cache residency.
///
/// Backends translate each variant into platform-specific page attributes, cache policies,
/// and virtual-address alignment (such as Intel DG2 `PAT_INDEX`/MOCS and 2 MiB huge pages)
/// without exposing vendor constants in `xedeek-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MemoryClass {
    /// Large read-mostly weight tensors streamed once per token (eligible for L3 bypass
    /// and huge-page alignment so cold weights do not evict hot state from on-chip cache).
    StreamingWeight,
    /// Persistent hot device state (KV cache, residual stream, recurrent state) kept L3-resident.
    #[default]
    L3ResidentState,
    /// Ephemeral per-step activation scratch reused across adjacent layers in L3.
    L3ResidentScratch,
    /// Coherent host-visible system RAM shared between CPU and GPU (rings, fences, staging,
    /// or zero-copy `USERPTR` buffers).
    HostShared,
}

impl MemoryClass {
    /// Returns `true` when buffers of this class reside in discrete device memory rather than host RAM.
    #[inline]
    #[must_use]
    pub const fn is_device_local(self) -> bool {
        !matches!(self, Self::HostShared)
    }

    /// Returns `true` when buffers of this class are expected to stay resident in on-chip GPU L3 cache.
    #[inline]
    #[must_use]
    pub const fn prefers_l3_residency(self) -> bool {
        matches!(self, Self::L3ResidentState | Self::L3ResidentScratch)
    }

    /// Short telemetry label for this semantic memory class.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StreamingWeight => "streaming_weight",
            Self::L3ResidentState => "l3_resident_state",
            Self::L3ResidentScratch => "l3_resident_scratch",
            Self::HostShared => "host_shared",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MemoryClass;

    #[test]
    fn memory_class_semantics_are_vendor_agnostic_and_consistent() {
        assert_eq!(MemoryClass::default(), MemoryClass::L3ResidentState);
        assert!(MemoryClass::StreamingWeight.is_device_local());
        assert!(!MemoryClass::StreamingWeight.prefers_l3_residency());
        assert_eq!(MemoryClass::StreamingWeight.label(), "streaming_weight");

        assert!(MemoryClass::L3ResidentState.is_device_local());
        assert!(MemoryClass::L3ResidentState.prefers_l3_residency());
        assert_eq!(MemoryClass::L3ResidentState.label(), "l3_resident_state");

        assert!(MemoryClass::L3ResidentScratch.is_device_local());
        assert!(MemoryClass::L3ResidentScratch.prefers_l3_residency());
        assert_eq!(
            MemoryClass::L3ResidentScratch.label(),
            "l3_resident_scratch"
        );

        assert!(!MemoryClass::HostShared.is_device_local());
        assert!(!MemoryClass::HostShared.prefers_l3_residency());
        assert_eq!(MemoryClass::HostShared.label(), "host_shared");
    }
}
