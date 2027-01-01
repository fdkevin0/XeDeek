//! Quarantined pure-Rust AVX-512/AVX2/Scalar cold-expert execution engine (`xedeek-cpu`).
//!
//! Provides `W3A16_G64`, `W4A16_G128`, `W4A16_G32_ASYM`, `Q8_0_G128`, `NVFP4_G16`,
//! `MXFP4_G32`, and mixed `W3_GU`+`W4_DN` CPU MoE kernels matching Intel Arc ESIMD layouts,
//! built on `xedeek-sys` OS primitives (`SpinPool`, `ReadOnlyMmap`).

// Quarantined Zen 4 AVX-512 / AVX2 SIMD boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined AVX2/AVX-512 SIMD intrinsic boundary"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod dense;
pub mod doctor_probe;
pub mod engine;
pub mod error;
mod grouped;
pub mod kernels;
mod scratch;
pub mod types;

pub use kernels::{dc_box, kv_flash, sgemm_avx512, simd_util};
pub(crate) use kernels::{
    kernel_skeleton, lowbit_gguf, mxfp4_relu2, nvfp4_avx512, q8_avx512, w3a16_avx512, w4a16_avx512,
};

pub use dense::{
    rms_norm_f32, rms_norm_rows_f16, Borrowed, Owned, QuantGateUp, QuantMatrix, QuantScales,
    QuantStorage,
};
pub use kv_flash::{
    merge_flash_lse, quantize_kv_head_token, ColdKvFlashResult, KvPageSelection, PagedKvPagesView,
    KV_FLASH_MAX_HEAD_DIM, KV_FLASH_PAGE_TOKENS,
};

pub use sgemm_avx512::{
    sgemm_nn_rowmajor, sgemm_nn_rowmajor_isa, sgemm_nn_scalar, sgemm_nt_packed,
    sgemm_nt_packed_isa, sgemm_nt_rowmajor, sgemm_nt_rowmajor_isa, sgemm_nt_rowmajor_scalar,
    sgemm_nt_scalar, PackedSgemmWeights, SgemmAccum, SgemmEpilogue, SGEMM_MC, SGEMM_PANEL_NR,
};

pub use doctor_probe::{
    compute_cold_l3_target_bytes, detect_total_llc_bytes, detect_total_llc_bytes_in,
    parse_sysfs_cache_size_bytes, read_cpu_model, resolve_cold_l3_target_bytes,
    run_cpu_doctor_probe, CpuDoctorReport, CpuHostInfo, CpuIsaFlags, CpuOpBenchSample,
    OpCorrectnessResult, PleMmapBenchSample, ThreadScaleSample, MIN_COLD_L3_TARGET_BYTES,
};
pub use engine::CpuMoeEngine;
pub use error::CpuMoeError;
pub use simd_util::{convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32, sum_u64_stream};
pub use types::{
    cpu_moe_isa_policy, resolve_cpu_moe_isa_for, set_cpu_moe_isa_policy, CpuExpertBatchGroup,
    CpuExpertPrefillGroup, CpuExpertView, CpuIsa, CpuIsaChoice, CpuMoeIsaPolicy, LowBitExpertGroup,
    LowBitExpertView, MoeWeightFormat, Mxfp4Relu2ExpertView, Mxfp4Relu2Group, Nvfp4ExpertGroup,
    Nvfp4ExpertView, QuantSpec, Relu2ExpertGroup, Relu2ExpertView, ScaleKind,
};
