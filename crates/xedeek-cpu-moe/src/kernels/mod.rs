//! AVX-512/AVX2/Scalar MoE GEMV kernels and SIMD helpers.

pub(crate) mod kernel_skeleton;
pub(crate) mod mxfp4_relu2;
pub mod simd_util;
pub(crate) mod w3a16_avx512;
pub(crate) mod w4a16_avx512;
pub(crate) mod w4a16_g32_asym;
