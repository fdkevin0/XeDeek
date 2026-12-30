//! AVX-512/AVX2/Scalar MoE GEMV kernels and SIMD helpers.

pub mod dc_box;
pub(crate) mod kernel_skeleton;
pub mod kv_flash;
pub(crate) mod lowbit_gguf;
pub(crate) mod mxfp4_relu2;
pub(crate) mod nvfp4_avx512;
pub(crate) mod q8_avx512;
pub mod sgemm_avx512;
pub mod simd_util;
pub(crate) mod w3a16_avx512;
pub(crate) mod w4a16_avx512;
