//! Quarantined pure-Rust AVX-512/AVX2/Scalar cold-expert execution engine (`xedeek-cpu-moe`).
//!
//! Provides zero-copy `ReadOnlyMmap` over large HuggingFace `.safetensors` weight files,
//! physical-first `SpinPool` core pinning (`200_000` `spin_loop()` cycles before park), and
//! `W3A16_G64` / `W4A16_G128` / mixed `W3_GU`+`W4_DN` kernels matching Intel Arc ESIMD.

// Quarantined Zen 4 AVX-512 / AVX2 SIMD & read-only mmap boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined AVX2/AVX-512 SIMD intrinsic and mmap boundary"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

mod dispatch;
pub mod doctor_probe;
pub mod engine;
pub mod error;
mod grouped;
pub mod mmap;
mod scratch;
pub mod simd_util;
pub mod spin_pool;
pub mod types;
mod w3a16_avx2;
pub mod w3a16_avx512;
mod w4a16_avx2;
pub mod w4a16_avx512;

pub use doctor_probe::{
    bench_moe_spec, bench_moe_spec_with_verify, bench_ple_mmap_random_lookup,
    build_moe_gemv_thread_candidates, build_thread_sweep, candidate_benchmark_isas,
    detect_cpu_host_info, detect_l3_info, measure_spin_pool_empty_launch_us, percentile_stats,
    read_cpu_model, run_cpu_doctor_probe, run_host_ram_sweep, run_moe_gemv_thread_sweep,
    select_faster_isa, select_optimal_moe_gemv_threads, select_optimal_moe_threads,
    CpuDoctorReport, CpuHostInfo, CpuIsaFlags, CpuOpBenchSample, CpuOpCorrectnessResult, MoeOpKind,
    MoeOpSpec, PleMmapBenchSample, ThreadScaleSample, COLD_L3_TARGET_BYTES, CPU_DIFF_MAX_ABS_TOL,
    CPU_DIFF_MIN_COS_SIM, CPU_OP_BENCH_SPECS, DOCTOR_MOE_SPECS, MOE_GEMV_THREAD_KNEE_FRACTION,
    MOE_THREAD_SWEEP_SPEC, OPTIMAL_THREAD_BW_KNEE_FRACTION,
};
pub use engine::CpuMoeEngine;
pub use error::CpuMoeError;
pub use mmap::{
    align_direct_range, direct_ple_slot_bytes, fs_available_bytes, host_mem_available_bytes,
    inference_active_count, is_prewarm_complete, DirectBlockIo, DirectBlockRead, DirectBlockWrite,
    DirectPleReader, DirectReadReq, InferenceActiveGuard, ReadOnlyMmap, TempFileMmap,
    TempFileMmapWriter, DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD, DIRECT_PLE_BLOCK_BYTES,
    DIRECT_PLE_MAX_BATCH,
};
pub use simd_util::{convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32, sum_u64_stream};
pub use spin_pool::{build_physical_first_cpu_order, detect_cpu_topology, CpuTopology, SpinPool};
pub use types::{
    cpu_moe_isa_policy, cpu_supports_avx2_moe, cpu_supports_avx512_moe, resolve_cpu_moe_isa,
    resolve_cpu_moe_isa_for, resolve_isa_choice, set_cpu_moe_isa_policy, CpuExpertBatchGroup,
    CpuExpertPrefillGroup, CpuExpertView, CpuIsaChoice, CpuMoeIsa, CpuMoeIsaPolicy,
    MoeWeightFormat,
};
