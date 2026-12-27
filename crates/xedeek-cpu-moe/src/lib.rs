//! Quarantined pure-Rust AVX-512/AVX2/Scalar cold-expert execution engine (`xedeek-cpu-moe`).
//!
//! Provides zero-copy `ReadOnlyMmap` over Safetensors and GGUF weight files,
//! physical-first `SpinPool` core pinning (`200_000` `spin_loop()` cycles before park), and
//! `W3A16_G64`, `W4A16_G128`, `W4A16_G32_ASYM`, `MXFP4_G32`, and mixed `W3_GU`+`W4_DN` kernels matching Intel Arc ESIMD.

// Quarantined Zen 4 AVX-512 / AVX2 SIMD & read-only mmap boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined AVX2/AVX-512 SIMD intrinsic and mmap boundary"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

pub mod doctor_probe;
pub mod engine;
pub mod error;
mod grouped;
mod kernels;
pub mod mmap;
mod scratch;
pub mod spin_pool;
pub mod types;

pub use kernels::{dc_box, simd_util};
pub(crate) use kernels::{kernel_skeleton, mxfp4_relu2, w3a16_avx512, w4a16_avx512};

pub use doctor_probe::{
    read_cpu_model, run_cpu_doctor_probe, CpuDoctorReport, CpuHostInfo, CpuIsaFlags,
    CpuOpBenchSample, OpCorrectnessResult, PleMmapBenchSample, ThreadScaleSample,
};
pub use engine::CpuMoeEngine;
pub use error::CpuMoeError;
pub use mmap::{
    align_direct_range, direct_ple_slot_bytes, fs_available_bytes, host_mem_available_bytes,
    inference_active_count, is_prewarm_complete, new_io_activity_tracker, ApstKeepaliveConfig,
    DirectBlockIo, DirectBlockRead, DirectBlockWrite, DirectPleReader, DirectReadReq,
    InferenceActiveGuard, NvmeApstKeepalive, ReadOnlyMmap, TempFileMmap, TempFileMmapWriter,
    APST_DEFAULT_INTERVAL_MS, DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD, DIRECT_PLE_BLOCK_BYTES,
    DIRECT_PLE_MAX_BATCH,
};
pub use simd_util::{convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32, sum_u64_stream};
pub use spin_pool::{
    build_physical_first_cpu_order, detect_cpu_topology, pin_current_thread,
    plan_vit_core_isolation, spin_pool_cpus, CpuTopology, SpinPool, VitCoreIsolationTier,
    VitCorePlan,
};
pub use types::{
    cpu_moe_isa_policy, cpu_supports_avx2_moe, cpu_supports_avx512_bf16_moe,
    cpu_supports_avx512_moe, resolve_cpu_moe_isa, resolve_cpu_moe_isa_for, resolve_isa_choice,
    resolve_isa_choice_with_bf16, set_cpu_moe_isa_policy, CpuExpertBatchGroup,
    CpuExpertPrefillGroup, CpuExpertView, CpuIsaChoice, CpuMoeIsa, CpuMoeIsaPolicy,
    MoeWeightFormat, Mxfp4Relu2ExpertView, Mxfp4Relu2Group,
};
