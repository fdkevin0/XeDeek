//! Typed enum definitions for packed tensor data types, quantization specs, and attention output gates (C++ ESIMD ABI).

use crate::quant::{
    lowbit::{
        Iq2SSpec as Iq2S, Iq2XsSpec as Iq2Xs, Iq2XxsSpec as Iq2Xxs, Iq3SSpec as Iq3S,
        Iq3XxsSpec as Iq3Xxs, Iq4XsSpec as Iq4Xs, Q2KSpec as Q2K, Q2_0Spec as Q2_0, Q3KSpec as Q3K,
    },
    mxfp4::Mxfp4G32Spec as Mxfp4,
    mxfp8::Mxfp8G32Spec as Mxfp8,
    nvfp4::Nvfp4G16Spec as Nvfp4,
    q5_k::Q5KSpec as Q5K,
    q6_k::Q6KSpec as Q6K,
    q8::Q8G128Spec as Q8,
    w3a16::W3A16G64Spec as W3,
    w4a16::W4A16G128Spec as W4,
    w4a16_g32_asym::W4A16G32AsymSpec as W4A,
};
use crate::CoreError;

/// Packed tensor storage data type used by `xedeek-model-io` and GPU/CPU kernels.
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
    /// Lossless `FP8_E4M3` (`FP8_E4M3FN` tiled weights + per-channel / per-tensor FP32 scales).
    Fp8E4M3 = 7,
    /// Lossless MXFP4 (`E2M1` 4-bit nibbles, `UE8M0` group-32 scales, `4.25 bpp`).
    Mxfp4G32 = 8,
    /// Asymmetric unsigned INT4 (`0..=15`) per-group-32 tiled layout with FP16 `(scale, min)`.
    W4A16G32Asym = 9,
    /// Lossless MXFP8 (`FP8_E4M3FN` weights + `UE8M0` group-32 scales, `8.25 bpw`).
    Mxfp8G32 = 10,
    /// Lossless GGUF `Q6_K` 6-bit super-block-256 tiled layout (`6.5625 bpw`).
    Q6K = 11,
    /// Lossless GGUF `Q5_K` 5-bit asymmetric super-block-256 tiled layout (`5.625 bpw`).
    Q5K = 12,
    /// Lossless GGUF `IQ4_XS` 4-bit non-linear super-block-256 tiled layout (`4.250 bpw`).
    Iq4Xs = 13,
    /// Lossless GGUF `Q3_K` 3-bit super-block-256 tiled layout (`3.4375 bpw`).
    Q3K = 14,
    /// Lossless GGUF `IQ3_XXS` 3-bit codebook super-block-256 tiled layout (`3.0625 bpw`).
    Iq3Xxs = 15,
    /// Lossless GGUF `IQ3_S` 3-bit codebook super-block-256 tiled layout (`3.4375 bpw`).
    Iq3S = 16,
    /// Lossless GGUF `Q2_K` 2-bit asymmetric super-block-256 tiled layout (`2.625 bpw`).
    Q2K = 17,
    /// Lossless GGUF `Q2_0` 2-bit symmetric super-block-256 tiled layout (`2.250 bpw`).
    Q2_0 = 18,
    /// Lossless GGUF `IQ2_XXS` 2-bit codebook super-block-256 tiled layout (`2.0625 bpw`).
    Iq2Xxs = 19,
    /// Lossless GGUF `IQ2_XS` 2-bit codebook super-block-256 tiled layout (`2.3125 bpw`).
    Iq2Xs = 20,
    /// Lossless GGUF `IQ2_S` 2-bit codebook super-block-256 tiled layout (`2.5625 bpw`).
    Iq2S = 21,
}

impl TensorDType {
    /// Returns the authoritative [`QuantSpec`] for a weight storage dtype, if applicable.
    #[inline]
    #[must_use]
    pub const fn quant_spec(self) -> Option<QuantSpec> {
        match self {
            Self::F16 => Some(QuantSpec::F16),
            Self::W4A16G128 => Some(QuantSpec::W4A16_G128),
            Self::W4A16G32Asym => Some(QuantSpec::W4A16_G32_ASYM),
            Self::W3A16G64 => Some(QuantSpec::W3A16_G64),
            Self::Q8_0 => Some(QuantSpec::Q8_G128),
            Self::Mxfp4G32 => Some(QuantSpec::MXFP4_G32),
            Self::Nvfp4G16 => Some(QuantSpec::NVFP4_G16),
            Self::Fp8E4M3 => Some(QuantSpec::FP8_E4M3),
            Self::Mxfp8G32 => Some(QuantSpec::MXFP8_G32),
            Self::Q6K => Some(QuantSpec::Q6_K),
            Self::Q5K => Some(QuantSpec::Q5_K),
            Self::Iq4Xs => Some(QuantSpec::IQ4_XS),
            Self::Q3K => Some(QuantSpec::Q3_K),
            Self::Iq3Xxs => Some(QuantSpec::IQ3_XXS),
            Self::Iq3S => Some(QuantSpec::IQ3_S),
            Self::Q2K => Some(QuantSpec::Q2_K),
            Self::Q2_0 => Some(QuantSpec::Q2_0),
            Self::Iq2Xxs => Some(QuantSpec::IQ2_XXS),
            Self::Iq2Xs => Some(QuantSpec::IQ2_XS),
            Self::Iq2S => Some(QuantSpec::IQ2_S),
            Self::F32 | Self::U32 => None,
        }
    }
}

/// Scale storage element kind for a [`QuantSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleKind {
    /// No group scales (unquantized row-major `F16`).
    None,
    /// FP16 (`u16`) group scales (or `(scale, min)` pairs for `W4A16_G32_ASYM`).
    F16,
    /// 8-bit (`u8`) group scales (`UE8M0` for `MXFP4_G32`, `FP8_E4M3FN` for `NVFP4_G16`).
    U8,
    /// Per-output-channel FP32 (`f32`) scales (`[N]`, used by `FP8_E4M3` channel/tensor quantization).
    F32PerChannel,
}

/// Authoritative layout, byte-sizing, and kernel metadata for a weight quantization format.
///
/// Single source of truth delegated to by [`WeightQuant`], [`ExpertQuant`], and [`MoeWeightFormat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantSpec {
    /// Canonical [`TensorDType`] discriminant.
    pub dtype: TensorDType,
    /// Short lowercase telemetry label (e.g. `"w4a16_g128"`).
    pub label: &'static str,
    /// Uppercase human-readable format name (e.g. `"W4A16_G128"`).
    pub format_name: &'static str,
    /// `K` elements per scale group (`1` for `F16`).
    pub group_size: usize,
    /// Tiled `K` block width for stride padding (`64` for `W4A16_G32_ASYM`/`MXFP4_G32`/`NVFP4_G16`).
    pub k_block: usize,
    /// Required `K` divisibility for shape validation (`32` for `W4A16_G32_ASYM`, `k_block` otherwise).
    pub k_align: usize,
    /// Output-channel tile width (`16` for all tiled quantized formats, `1` for `F16`).
    pub tile_n: usize,
    /// Packed `u32` words per `(n_tile, k_group)` (`0` for unquantized `F16`).
    pub u32_per_tile_group: usize,
    /// Scale element storage kind (`None`, `F16`, or `U8`).
    pub scale_kind: ScaleKind,
    /// Scale elements per `(n_tile, k_group)` (`16` symmetric/FP4, `32` `W4A16_G32_ASYM`, `0` `F16`).
    pub scale_elems_per_tile_group: usize,
    /// Precomputed per-group activation sum multiplier (`-8.0`, `+1.0`, `-4.0`, or `0.0`).
    pub bias_scale: f32,
    /// True when the format carries a per-tensor FP32 global scale (`NVFP4_G16`).
    pub has_global_scale: bool,
}

macro_rules! define_quant_specs {
    ($(#[doc = $d:literal] $name:ident => ($dt:ident, $lbl:literal, $fmt:literal, $gs:expr, $kb:expr, $ka:expr, $tn:expr, $u32g:expr, $sk:ident, $seg:expr, $bs:expr, $hgs:expr);)+) => {
        impl QuantSpec {$(
            #[doc = $d]
            pub const $name: Self = Self {
                dtype: TensorDType::$dt, label: $lbl, format_name: $fmt, group_size: $gs,
                k_block: $kb, k_align: $ka, tile_n: $tn, u32_per_tile_group: $u32g,
                scale_kind: ScaleKind::$sk, scale_elems_per_tile_group: $seg,
                bias_scale: $bs, has_global_scale: $hgs,
            };
        )+}
    };
}

define_quant_specs! {
    #[doc = "Row-major unquantized FP16 weights."]
    F16 => (F16, "f16", "F16", 1, 1, 1, 1, 0, None, 0, 0.0, false);
    #[doc = "4-bit symmetric group-128 tiled layout (`W4A16_G128`)."]
    W4A16_G128 => (W4A16G128, "w4a16_g128", "W4A16_G128", W4::GROUP_SIZE, W4::GROUP_SIZE, W4::GROUP_SIZE, 16, W4::SUBS_PER_GROUP * 16, F16, 16, -8.0, false);
    #[doc = "4-bit asymmetric unsigned group-32 tiled layout with FP16 `(scale, min)` (`W4A16_G32_ASYM`)."]
    W4A16_G32_ASYM => (W4A16G32Asym, "w4a16_g32_asym", "W4A16_G32_ASYM", W4A::GROUP_SIZE, W4A::K_BLOCK, W4A::GROUP_SIZE, 16, W4A::U32_PER_TILE_GROUP, F16, W4A::SCALE_MIN_F16_PER_TILE_GROUP, 1.0, false);
    #[doc = "3-bit 2+1 split-plane group-64 tiled layout (`W3A16_G64`)."]
    W3A16_G64 => (W3A16G64, "w3a16_g64", "W3A16_G64", W3::GROUP_SIZE, W3::GROUP_SIZE, W3::GROUP_SIZE, 16, W3::U32_PER_TILE_GROUP, F16, 16, -4.0, false);
    #[doc = "8-bit symmetric group-128 tiled layout (`Q8_0_G128`)."]
    Q8_G128 => (Q8_0, "q8_g128", "Q8_0_G128", Q8::GROUP_SIZE, Q8::GROUP_SIZE, Q8::GROUP_SIZE, 16, Q8::SUBS_PER_GROUP * 16, F16, 16, 0.0, false);
    #[doc = "4-bit E2M1 group-32 with `UE8M0` scales (`MXFP4_G32`)."]
    MXFP4_G32 => (Mxfp4G32, "mxfp4_g32", "MXFP4_G32", Mxfp4::GROUP_SIZE, Mxfp4::K_BLOCK, Mxfp4::K_BLOCK, 16, Mxfp4::SUBS_PER_GROUP * 16, U8, 16, 0.0, false);
    #[doc = "4-bit E2M1 group-16 with `FP8_E4M3FN` scales and FP32 global scale (`NVFP4_G16`)."]
    NVFP4_G16 => (Nvfp4G16, "nvfp4_g16", "NVFP4_G16", Nvfp4::GROUP_SIZE, Nvfp4::K_BLOCK, Nvfp4::K_BLOCK, 16, Nvfp4::SUBS_PER_GROUP * 16, U8, 16, 0.0, true);
    #[doc = "8-bit FP8 E4M3FN group-32 with `UE8M0` scales (`MXFP8_G32`)."]
    MXFP8_G32 => (Mxfp8G32, "mxfp8_g32", "MXFP8_G32", Mxfp8::GROUP_SIZE, Mxfp8::K_BLOCK, Mxfp8::K_BLOCK, 16, Mxfp8::U32_PER_TILE_GROUP, U8, Mxfp8::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "8-bit FP8 E4M3FN tiled weights with per-channel / per-tensor FP32 scales (`FP8_E4M3`)."]
    FP8_E4M3 => (Fp8E4M3, "fp8_e4m3", "FP8_E4M3", Mxfp8::GROUP_SIZE, Mxfp8::K_BLOCK, Mxfp8::K_BLOCK, 16, Mxfp8::U32_PER_TILE_GROUP, F32PerChannel, 0, 0.0, false);
    #[doc = "6-bit GGUF `Q6_K` super-block-256 tiled layout (`Q6_K`)."]
    Q6_K => (Q6K, "q6_k", "Q6_K", Q6K::GROUP_SIZE, Q6K::K_BLOCK, Q6K::K_BLOCK, 16, Q6K::U32_PER_TILE_GROUP, U8, Q6K::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "5-bit GGUF `Q5_K` asymmetric super-block-256 tiled layout (`Q5_K`)."]
    Q5_K => (Q5K, "q5_k", "Q5_K", Q5K::GROUP_SIZE, Q5K::K_BLOCK, Q5K::K_BLOCK, 16, Q5K::U32_PER_TILE_GROUP, U8, Q5K::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "4-bit non-linear GGUF `IQ4_XS` super-block-256 tiled layout (`IQ4_XS`)."]
    IQ4_XS => (Iq4Xs, "iq4_xs", "IQ4_XS", Iq4Xs::GROUP_SIZE, Iq4Xs::K_BLOCK, Iq4Xs::K_BLOCK, 16, Iq4Xs::U32_PER_TILE_GROUP, U8, Iq4Xs::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "3-bit GGUF `Q3_K` super-block-256 tiled layout (`Q3_K`)."]
    Q3_K => (Q3K, "q3_k", "Q3_K", Q3K::GROUP_SIZE, Q3K::K_BLOCK, Q3K::K_BLOCK, 16, Q3K::U32_PER_TILE_GROUP, U8, Q3K::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "3-bit codebook GGUF `IQ3_XXS` super-block-256 tiled layout (`IQ3_XXS`)."]
    IQ3_XXS => (Iq3Xxs, "iq3_xxs", "IQ3_XXS", Iq3Xxs::GROUP_SIZE, Iq3Xxs::K_BLOCK, Iq3Xxs::K_BLOCK, 16, Iq3Xxs::U32_PER_TILE_GROUP, U8, Iq3Xxs::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "3-bit codebook GGUF `IQ3_S` super-block-256 tiled layout (`IQ3_S`)."]
    IQ3_S => (Iq3S, "iq3_s", "IQ3_S", Iq3S::GROUP_SIZE, Iq3S::K_BLOCK, Iq3S::K_BLOCK, 16, Iq3S::U32_PER_TILE_GROUP, U8, Iq3S::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "2-bit asymmetric GGUF `Q2_K` super-block-256 tiled layout (`Q2_K`)."]
    Q2_K => (Q2K, "q2_k", "Q2_K", Q2K::GROUP_SIZE, Q2K::K_BLOCK, Q2K::K_BLOCK, 16, Q2K::U32_PER_TILE_GROUP, U8, Q2K::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "2-bit symmetric GGUF `Q2_0` super-block-256 tiled layout (`Q2_0`)."]
    Q2_0 => (Q2_0, "q2_0", "Q2_0", Q2_0::GROUP_SIZE, Q2_0::K_BLOCK, Q2_0::K_BLOCK, 16, Q2_0::U32_PER_TILE_GROUP, U8, Q2_0::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "2-bit codebook GGUF `IQ2_XXS` super-block-256 tiled layout (`IQ2_XXS`)."]
    IQ2_XXS => (Iq2Xxs, "iq2_xxs", "IQ2_XXS", Iq2Xxs::GROUP_SIZE, Iq2Xxs::K_BLOCK, Iq2Xxs::K_BLOCK, 16, Iq2Xxs::U32_PER_TILE_GROUP, U8, Iq2Xxs::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "2-bit codebook GGUF `IQ2_XS` super-block-256 tiled layout (`IQ2_XS`)."]
    IQ2_XS => (Iq2Xs, "iq2_xs", "IQ2_XS", Iq2Xs::GROUP_SIZE, Iq2Xs::K_BLOCK, Iq2Xs::K_BLOCK, 16, Iq2Xs::U32_PER_TILE_GROUP, U8, Iq2Xs::SCALE_U8_PER_TILE_GROUP, 0.0, false);
    #[doc = "2-bit codebook GGUF `IQ2_S` super-block-256 tiled layout (`IQ2_S`)."]
    IQ2_S => (Iq2S, "iq2_s", "IQ2_S", Iq2S::GROUP_SIZE, Iq2S::K_BLOCK, Iq2S::K_BLOCK, 16, Iq2S::U32_PER_TILE_GROUP, U8, Iq2S::SCALE_U8_PER_TILE_GROUP, 0.0, false);
}

impl QuantSpec {
    /// Padded group count along `K` (accounts for `K_BLOCK = 64` padding in `W4A16_G32_ASYM`).
    #[inline]
    #[must_use]
    pub const fn padded_k_groups(&self, k: usize) -> usize {
        if self.u32_per_tile_group == 0 {
            return 0;
        }
        k.div_ceil(self.k_block) * (self.k_block / self.group_size)
    }
    /// Per-`N`-tile `u32` stride in `qweight` for reduction width `k`.
    #[inline]
    #[must_use]
    pub const fn qweight_tile_u32_stride(&self, k: usize) -> usize {
        self.padded_k_groups(k) * self.u32_per_tile_group
    }
    /// Per-`N`-tile `u16` (`f16`) stride in `scales`/`scale_min` for reduction width `k`.
    #[inline]
    #[must_use]
    pub const fn scale_tile_f16_stride(&self, k: usize) -> usize {
        match self.scale_kind {
            ScaleKind::F16 => self.padded_k_groups(k) * self.scale_elems_per_tile_group,
            ScaleKind::None | ScaleKind::U8 | ScaleKind::F32PerChannel => 0,
        }
    }
    /// Packed quantized weight `u32` word count for `[n, k]` (`0` for `F16`).
    #[inline]
    #[must_use]
    pub const fn qweight_u32_count(&self, n: usize, k: usize) -> usize {
        (n / self.tile_n) * self.qweight_tile_u32_stride(k)
    }
    /// Packed weight payload size in bytes for `[n, k]`.
    #[inline]
    #[must_use]
    pub const fn qweight_bytes(&self, n: usize, k: usize) -> usize {
        if self.u32_per_tile_group == 0 {
            return n * k * 2;
        }
        self.qweight_u32_count(n, k) * 4
    }
    /// Scale element count (native `u16`, `u8`, or `f32` elements) for `[n, k]`.
    #[inline]
    #[must_use]
    pub const fn scale_elem_count(&self, n: usize, k: usize) -> usize {
        match self.scale_kind {
            ScaleKind::F32PerChannel => n,
            _ => (n / self.tile_n) * self.padded_k_groups(k) * self.scale_elems_per_tile_group,
        }
    }
    /// Required `u16` FP16 scale count (`0` for non-FP16-scale formats).
    #[inline]
    #[must_use]
    pub const fn scale_f16_count(&self, n: usize, k: usize) -> usize {
        match self.scale_kind {
            ScaleKind::F16 => self.scale_elem_count(n, k),
            ScaleKind::None | ScaleKind::U8 | ScaleKind::F32PerChannel => 0,
        }
    }
    /// Required `u8` scale count (`0` for non-`u8`-scale formats).
    #[inline]
    #[must_use]
    pub const fn scale_u8_count(&self, n: usize, k: usize) -> usize {
        match self.scale_kind {
            ScaleKind::U8 => self.scale_elem_count(n, k),
            ScaleKind::None | ScaleKind::F16 | ScaleKind::F32PerChannel => 0,
        }
    }
    /// Required `f32` per-channel scale count (`0` for non-per-channel-FP32 formats).
    #[inline]
    #[must_use]
    pub const fn scale_f32_count(&self, n: usize, k: usize) -> usize {
        match self.scale_kind {
            ScaleKind::F32PerChannel => self.scale_elem_count(n, k),
            ScaleKind::None | ScaleKind::F16 | ScaleKind::U8 => 0,
        }
    }
    /// Group or per-channel scale payload size in bytes for `[n, k]`.
    #[inline]
    #[must_use]
    pub const fn scale_bytes(&self, n: usize, k: usize) -> usize {
        let eb = match self.scale_kind {
            ScaleKind::None => 0,
            ScaleKind::F16 => 2,
            ScaleKind::U8 => 1,
            ScaleKind::F32PerChannel => 4,
        };
        self.scale_elem_count(n, k) * eb
    }
    /// Combined packed weight + group scale size in bytes for `[n, k]`.
    #[inline]
    #[must_use]
    pub const fn total_weight_bytes(&self, n: usize, k: usize) -> usize {
        self.qweight_bytes(n, k) + self.scale_bytes(n, k)
    }
    /// Validates `(n, k)` against this format's tiling and alignment requirements.
    pub fn validate_shape(&self, n: usize, k: usize) -> Result<(), CoreError> {
        if n == 0 || k == 0 || !n.is_multiple_of(self.tile_n) || !k.is_multiple_of(self.k_align) {
            return Err(CoreError::Validation(format!(
                "{} requires N % {} == 0, K % {} == 0, and N,K > 0 (got N={n}, K={k})",
                self.format_name, self.tile_n, self.k_align
            )));
        }
        Ok(())
    }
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

macro_rules! impl_quant_spec_delegates {
    ($ty:ty, $role:literal, $expected:literal, { $($var:ident => ($dtype:ident, $spec:ident)),+ $(,)? }) => {
        impl $ty {
            /// Every variant of this quantization format in canonical declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$var,)+];
            /// Authoritative [`QuantSpec`] describing this format's layout and byte sizing.
            #[inline] #[must_use]
            pub const fn spec(self) -> QuantSpec { match self { $(Self::$var => QuantSpec::$spec,)+ } }
            /// Converts a [`TensorDType`] into this quantization format.
            pub fn from_tensor_dtype(dtype: TensorDType) -> Result<Self, CoreError> {
                match dtype {
                    $(TensorDType::$dtype => Ok(Self::$var),)+
                    other => Err(CoreError::Validation(format!("unsupported {} dtype {other:?} (expected {})", $role, $expected))),
                }
            }
            /// Converts this quantization format back to its [`TensorDType`] discriminant.
            #[inline] #[must_use]
            pub const fn to_tensor_dtype(self) -> TensorDType { self.spec().dtype }
            /// Packed weight payload size in bytes for `[n, k]`.
            #[inline] #[must_use]
            pub const fn qweight_bytes(self, n: usize, k: usize) -> usize { self.spec().qweight_bytes(n, k) }
            /// Group scale payload size in bytes for `[n, k]`.
            #[inline] #[must_use]
            pub const fn scale_bytes(self, n: usize, k: usize) -> usize { self.spec().scale_bytes(n, k) }
            /// Combined packed weight + group scale size in bytes for `[n, k]`.
            #[inline] #[must_use]
            pub const fn total_weight_bytes(self, n: usize, k: usize) -> usize { self.spec().total_weight_bytes(n, k) }
            /// Short telemetry label for this quantization format.
            #[inline] #[must_use]
            pub const fn label(self) -> &'static str { self.spec().label }
        }
        impl TryFrom<TensorDType> for $ty {
            type Error = CoreError;
            fn try_from(dtype: TensorDType) -> Result<Self, Self::Error> { Self::from_tensor_dtype(dtype) }
        }
        impl From<$ty> for TensorDType {
            fn from(quant: $ty) -> Self { quant.to_tensor_dtype() }
        }
    };
}

impl_try_from_u32!(TensorDType, "TensorDType", {
    0 => F16, 1 => F32, 2 => W4A16G128, 3 => Q8_0, 4 => U32,
    5 => W3A16G64, 6 => Nvfp4G16, 7 => Fp8E4M3, 8 => Mxfp4G32, 9 => W4A16G32Asym,
    10 => Mxfp8G32, 11 => Q6K, 12 => Q5K,
    13 => Iq4Xs, 14 => Q3K, 15 => Iq3Xxs, 16 => Iq3S,
    17 => Q2K, 18 => Q2_0, 19 => Iq2Xxs, 20 => Iq2Xs, 21 => Iq2S,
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
    /// 8-bit FP8 E4M3FN group-32 weights with UE8M0 group scales (`MXFP8_G32`).
    Mxfp8G32,
    /// 8-bit FP8 E4M3FN weights with per-channel / per-tensor FP32 scales (`FP8_E4M3`).
    Fp8E4M3,
    /// 6-bit GGUF `Q6_K` super-block-256 tiled weights (`Q6_K`).
    Q6K,
    /// 5-bit GGUF `Q5_K` asymmetric super-block-256 tiled weights (`Q5_K`).
    Q5K,
    /// 4-bit non-linear GGUF `IQ4_XS` super-block-256 tiled weights (`IQ4_XS`).
    Iq4Xs,
    /// 3-bit GGUF `Q3_K` super-block-256 tiled weights (`Q3_K`).
    Q3K,
    /// 3-bit codebook GGUF `IQ3_XXS` super-block-256 tiled weights (`IQ3_XXS`).
    Iq3Xxs,
    /// 3-bit codebook GGUF `IQ3_S` super-block-256 tiled weights (`IQ3_S`).
    Iq3S,
}

impl_quant_spec_delegates!(WeightQuant, "linear weight", "F16, W4A16G128, W4A16G32Asym, Q8_0, Nvfp4G16, Mxfp8G32, Fp8E4M3, Q6K, Q5K, Iq4Xs, Q3K, Iq3Xxs, or Iq3S", {
    F16 => (F16, F16), W4A16G128 => (W4A16G128, W4A16_G128), W4A16G32Asym => (W4A16G32Asym, W4A16_G32_ASYM),
    Q8G128 => (Q8_0, Q8_G128), Nvfp4G16 => (Nvfp4G16, NVFP4_G16),
    Mxfp8G32 => (Mxfp8G32, MXFP8_G32), Fp8E4M3 => (Fp8E4M3, FP8_E4M3),
    Q6K => (Q6K, Q6_K), Q5K => (Q5K, Q5_K),
    Iq4Xs => (Iq4Xs, IQ4_XS), Q3K => (Q3K, Q3_K), Iq3Xxs => (Iq3Xxs, IQ3_XXS), Iq3S => (Iq3S, IQ3_S),
});

/// Routed MoE expert quantization format across all engines.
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
    /// 8-bit FP8 E4M3FN group-32 + UE8M0 scales (`MXFP8_G32`).
    Mxfp8G32,
    /// 4-bit non-linear GGUF `IQ4_XS` (`4.250 bpw`).
    Iq4Xs,
    /// 3-bit GGUF `Q3_K` (`3.4375 bpw`).
    Q3K,
    /// 3-bit codebook GGUF `IQ3_XXS` (`3.0625 bpw`).
    Iq3Xxs,
    /// 3-bit codebook GGUF `IQ3_S` (`3.4375 bpw`).
    Iq3S,
    /// 2-bit asymmetric GGUF `Q2_K` (`2.625 bpw`).
    Q2K,
    /// 2-bit symmetric GGUF `Q2_0` (`2.250 bpw`).
    Q2_0,
    /// 2-bit codebook GGUF `IQ2_XXS` (`2.0625 bpw`).
    Iq2Xxs,
    /// 2-bit codebook GGUF `IQ2_XS` (`2.3125 bpw`).
    Iq2Xs,
    /// 2-bit codebook GGUF `IQ2_S` (`2.5625 bpw`).
    Iq2S,
}

impl ExpertQuant {
    /// Packed qweight size in `u32` words for `[n, k]`.
    #[inline]
    #[must_use]
    pub const fn qweight_u32_count(self, n: usize, k: usize) -> usize {
        self.spec().qweight_u32_count(n, k)
    }
}

impl_quant_spec_delegates!(ExpertQuant, "MoE expert", "W3A16G64, W4A16G128, W4A16G32Asym, Nvfp4G16, Mxfp4G32, Mxfp8G32, Iq4Xs, Q3K, Iq3Xxs, Iq3S, Q2K, Q2_0, Iq2Xxs, Iq2Xs, or Iq2S", {
    W3A16G64 => (W3A16G64, W3A16_G64), W4A16G128 => (W4A16G128, W4A16_G128),
    W4A16G32Asym => (W4A16G32Asym, W4A16_G32_ASYM), Nvfp4G16 => (Nvfp4G16, NVFP4_G16),
    Mxfp4G32 => (Mxfp4G32, MXFP4_G32), Mxfp8G32 => (Mxfp8G32, MXFP8_G32),
    Iq4Xs => (Iq4Xs, IQ4_XS), Q3K => (Q3K, Q3_K), Iq3Xxs => (Iq3Xxs, IQ3_XXS), Iq3S => (Iq3S, IQ3_S),
    Q2K => (Q2K, Q2_K), Q2_0 => (Q2_0, Q2_0),
    Iq2Xxs => (Iq2Xxs, IQ2_XXS), Iq2Xs => (Iq2Xs, IQ2_XS), Iq2S => (Iq2S, IQ2_S),
});

/// Quantized tiled weight format supported by CPU dense and cold-MoE kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeWeightFormat {
    /// 4-bit symmetric per-group-128 tiled layout (`W4A16_G128`).
    W4A16G128,
    /// 4-bit asymmetric unsigned per-group-32 tiled layout (`W4A16_G32_ASYM`).
    W4A16G32Asym,
    /// 3-bit 2+1 split-plane per-group-64 tiled layout (`W3A16_G64`).
    W3A16G64,
    /// 8-bit symmetric per-group-128 tiled layout (`Q8_0_G128`).
    Q8G128,
    /// 4-bit E2M1 + per-32 `UE8M0` scales tiled layout (`MXFP4_G32`).
    Mxfp4G32,
    /// 4-bit E2M1 + per-16 `FP8_E4M3FN` scales + FP32 global scale tiled layout (`NVFP4_G16`).
    Nvfp4G16,
    /// 8-bit FP8 E4M3FN + per-32 `UE8M0` scales tiled layout (`MXFP8_G32`).
    Mxfp8G32,
    /// 8-bit FP8 E4M3FN + per-channel / per-tensor FP32 scales tiled layout (`FP8_E4M3`).
    Fp8E4M3,
    /// 4-bit non-linear GGUF `IQ4_XS` (`4.250 bpw`).
    Iq4Xs,
    /// 3-bit GGUF `Q3_K` (`3.4375 bpw`).
    Q3K,
    /// 3-bit codebook GGUF `IQ3_XXS` (`3.0625 bpw`).
    Iq3Xxs,
    /// 3-bit codebook GGUF `IQ3_S` (`3.4375 bpw`).
    Iq3S,
    /// 2-bit asymmetric GGUF `Q2_K` (`2.625 bpw`).
    Q2K,
    /// 2-bit symmetric GGUF `Q2_0` (`2.250 bpw`).
    Q2_0,
    /// 2-bit codebook GGUF `IQ2_XXS` (`2.0625 bpw`).
    Iq2Xxs,
    /// 2-bit codebook GGUF `IQ2_XS` (`2.3125 bpw`).
    Iq2Xs,
    /// 2-bit codebook GGUF `IQ2_S` (`2.5625 bpw`).
    Iq2S,
}

macro_rules! delegate_moe_spec {
    ($(#[doc = $d:literal] $m:ident($($a:ident : $t:ty),*) -> $r:ty => .$f:ident $(($($ca:ident),*))?;)+) => {
        impl MoeWeightFormat {
            $(#[doc = $d] #[inline] #[must_use] pub const fn $m(self, $($a: $t),*) -> $r { self.spec().$f $(($($ca),*))? })+
        }
    };
}

delegate_moe_spec! {
    #[doc = "Group size along `K`."] group_size() -> usize => .group_size;
    #[doc = "Precomputed per-group activation sum multiplier."] bias_scale() -> f32 => .bias_scale;
    #[doc = "`u32` words per `(n_tile, k_group)`."] u32_per_tile_group() -> usize => .u32_per_tile_group;
    #[doc = "Per-`N`-tile `u32` stride in `qweight`."] qweight_tile_u32_stride(k: usize) -> usize => .qweight_tile_u32_stride(k);
    #[doc = "Per-`N`-tile `u16` (`f16`) stride in `scales`."] scale_tile_f16_stride(k: usize) -> usize => .scale_tile_f16_stride(k);
    #[doc = "Required `u32` word count for `[n, k]` weights."] qweight_u32_count(n: usize, k: usize) -> usize => .qweight_u32_count(n, k);
    #[doc = "Required `u16` FP16 scale count (`0` for `u8`-scale formats)."] scale_f16_count(n: usize, k: usize) -> usize => .scale_f16_count(n, k);
    #[doc = "Required scale payload size in bytes for `[n, k]` weights."] scale_byte_count(n: usize, k: usize) -> usize => .scale_bytes(n, k);
}

impl MoeWeightFormat {
    /// Validates `(n, k)` against the format's tiling and group-size constraints.
    pub fn validate_shape(self, n: usize, k: usize) -> Result<(), CoreError> {
        self.spec().validate_shape(n, k)
    }
}

impl_quant_spec_delegates!(MoeWeightFormat, "quantized weight", "W4A16G128, W4A16G32Asym, W3A16G64, Q8_0, Mxfp4G32, Nvfp4G16, Mxfp8G32, Fp8E4M3, Iq4Xs, Q3K, Iq3Xxs, Iq3S, Q2K, Q2_0, Iq2Xxs, Iq2Xs, or Iq2S", {
    W4A16G128 => (W4A16G128, W4A16_G128), W4A16G32Asym => (W4A16G32Asym, W4A16_G32_ASYM),
    W3A16G64 => (W3A16G64, W3A16_G64), Q8G128 => (Q8_0, Q8_G128),
    Mxfp4G32 => (Mxfp4G32, MXFP4_G32), Nvfp4G16 => (Nvfp4G16, NVFP4_G16),
    Mxfp8G32 => (Mxfp8G32, MXFP8_G32), Fp8E4M3 => (Fp8E4M3, FP8_E4M3),
    Iq4Xs => (Iq4Xs, IQ4_XS), Q3K => (Q3K, Q3_K), Iq3Xxs => (Iq3Xxs, IQ3_XXS), Iq3S => (Iq3S, IQ3_S),
    Q2K => (Q2K, Q2_K), Q2_0 => (Q2_0, Q2_0),
    Iq2Xxs => (Iq2Xxs, IQ2_XXS), Iq2Xs => (Iq2Xs, IQ2_XS), Iq2S => (Iq2S, IQ2_S),
});

/// Vendor-agnostic semantic memory access class for GPU buffer allocation and cache residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MemoryClass {
    /// Large read-mostly weight tensors streamed once per token (L3 bypass / huge-page eligible).
    StreamingWeight,
    /// Persistent hot device state (KV cache, residual stream, recurrent state) kept L3-resident.
    #[default]
    L3ResidentState,
    /// Ephemeral per-step activation scratch reused across adjacent layers in L3.
    L3ResidentScratch,
    /// Coherent host-visible system RAM shared between CPU and GPU.
    HostShared,
}

impl MemoryClass {
    /// True when buffers reside in discrete device memory rather than host RAM.
    #[inline]
    #[must_use]
    pub const fn is_device_local(self) -> bool {
        !matches!(self, Self::HostShared)
    }
    /// True when buffers should stay resident in on-chip GPU L3 cache.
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
    use super::*;

    fn check_mc(c: MemoryClass, dev: bool, l3: bool, lbl: &str) {
        assert_eq!(
            (c.is_device_local(), c.prefers_l3_residency(), c.label()),
            (dev, l3, lbl)
        );
    }

    #[test]
    fn memory_class_semantics_are_vendor_agnostic_and_consistent() {
        use MemoryClass::*;
        assert_eq!(MemoryClass::default(), L3ResidentState);
        check_mc(StreamingWeight, true, false, "streaming_weight");
        check_mc(L3ResidentState, true, true, "l3_resident_state");
        check_mc(L3ResidentScratch, true, true, "l3_resident_scratch");
        check_mc(HostShared, false, false, "host_shared");
    }

    #[test]
    fn quant_spec_matches_all_canonical_layout_specs() {
        use MoeWeightFormat as M;
        let (n, k) = (64usize, 256usize);
        assert_eq!(WeightQuant::F16.qweight_bytes(n, k), n * k * 2);
        assert_eq!(WeightQuant::F16.scale_bytes(n, k), 0);
        assert_eq!(WeightQuant::W4A16G128.spec(), ExpertQuant::W4A16G128.spec());
        assert_eq!(
            M::W4A16G128.qweight_u32_count(n, k),
            W4::qweight_u32_count(n, k)
        );
        assert_eq!(
            M::W4A16G128.scale_f16_count(n, k),
            W4::scale_f16_count(n, k)
        );
        assert_eq!(
            M::W4A16G32Asym.qweight_u32_count(32, 96),
            W4A::qweight_u32_count(32, 96)
        );
        assert_eq!(
            M::W4A16G32Asym.scale_bytes(32, 96),
            W4A::scale_min_bytes(32, 96)
        );
        assert!(M::W4A16G32Asym.validate_shape(32, 96).is_ok());
        assert_eq!(
            M::W3A16G64.qweight_u32_count(n, k),
            W3::qweights_u32_count(n, k)
        );
        assert_eq!(M::W3A16G64.scale_bytes(n, k), W3::scales_bytes(n, k));
        assert_eq!(
            M::Q8G128.qweight_u32_count(n, k),
            Q8::qweight_u32_count(n, k)
        );
        assert_eq!(
            M::Mxfp4G32.qweight_u32_count(n, k),
            Mxfp4::qweight_u32_count(n, k)
        );
        assert_eq!(
            M::Mxfp4G32.scale_byte_count(n, k),
            Mxfp4::scale_u8_count(n, k)
        );
        assert_eq!(
            M::Nvfp4G16.qweight_u32_count(n, k),
            Nvfp4::qweight_u32_count(n, k)
        );
        assert_eq!(
            M::Nvfp4G16.scale_byte_count(n, k),
            Nvfp4::scale_u8_count(n, k)
        );
        const {
            assert!(
                QuantSpec::NVFP4_G16.has_global_scale && !QuantSpec::MXFP4_G32.has_global_scale
            );
        }
        assert_eq!(
            TensorDType::Mxfp4G32.quant_spec(),
            Some(QuantSpec::MXFP4_G32)
        );
        assert_eq!(
            WeightQuant::Mxfp8G32.qweight_bytes(n, k),
            Mxfp8::qweight_u32_count(n, k) * 4
        );
        assert_eq!(
            WeightQuant::Mxfp8G32.scale_bytes(n, k),
            Mxfp8::scale_u8_count(n, k)
        );
        assert_eq!(
            WeightQuant::Fp8E4M3.qweight_bytes(n, k),
            Mxfp8::qweight_u32_count(n, k) * 4
        );
        assert_eq!(WeightQuant::Fp8E4M3.scale_bytes(n, k), n * 4);
        assert_eq!(QuantSpec::FP8_E4M3.scale_f32_count(n, k), n);
        assert_eq!(TensorDType::Fp8E4M3.quant_spec(), Some(QuantSpec::FP8_E4M3));
        assert_eq!(
            WeightQuant::Q6K.total_weight_bytes(n, k),
            Q6K::total_weight_bytes(n, k)
        );
        assert_eq!(
            WeightQuant::Q5K.total_weight_bytes(n, k),
            Q5K::total_weight_bytes(n, k)
        );
        assert_eq!(TensorDType::F32.quant_spec(), None);
    }
}
