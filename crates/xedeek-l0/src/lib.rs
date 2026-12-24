//! `xedeek-l0`: Thin, safe Level Zero FFI and offline `.zebin` loader for Intel Arc GPUs.
//!
//! All `unsafe` FFI calls to `libze_loader.so.1` are quarantined inside this crate.
//! Downstream control-plane crates remain `#![forbid(unsafe_code)]`, and runtime
//! execution has **zero** dependency on `libsycl` or `libur_loader`.
//!
//! # Key Capabilities
//! - Dynamic loading of `libze_loader.so.1` via `libloading`
//! - Compute vs. dedicated Blitter/Copy-Engine (BCS) queue group ordinal separation
//! - Safe RAII handles: [`L0Context`], [`DeviceBuffer`], [`DeviceArena`],
//!   [`PinnedHostBuffer`], [`PinnedHostPool`], [`ImmediateList`],
//!   [`L0Runtime`], [`EventPool`], [`Event`], [`Module`], [`Kernel`], [`KernelCatalog`]
//! - `20 µs` bounded-spin polling (`std::hint::spin_loop()`) before OS futex wait
//! - Explicit [`L0Runtime::enter_idle`] queue drain for Linux `xe` `gt-c0` power residency
//! - Native `EM_INTELGT` (`0xcd`) `.zebin` extractor + `.ze_info` YAML parser & schema guard

// Quarantined Level Zero C ABI FFI boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined Level Zero C FFI boundary wrapping ze_* driver calls"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

#[path = "ops/attn.rs"]
pub mod attn_ops;
pub mod catalog;
pub mod cmdlist;
pub mod context;
#[path = "ops/dflash2.rs"]
pub mod dflash2_ops;
pub mod doctor_probe;
#[path = "ops/dspark.rs"]
mod dspark_ops;
pub mod error;
pub mod event;
mod ffi;
#[path = "ops/gdn.rs"]
pub mod gdn_ops;
#[path = "ops/gqa64_sink.rs"]
pub mod gqa64_sink_ops;
#[path = "ops/loop_ops.rs"]
pub mod loop_ops;
pub mod memory;
#[path = "ops/misc.rs"]
pub mod misc_ops;
#[path = "ops/mla.rs"]
pub mod mla_ops;
pub mod module;
#[path = "ops/moe.rs"]
pub mod moe_ops;
#[path = "ops/quant/mxfp4.rs"]
pub mod mxfp4_ops;
#[path = "ops/nemochonk.rs"]
pub mod nemochonk_ops;
#[path = "ops/quant/nvfp4.rs"]
pub mod nvfp4_ops;
#[path = "ops/common.rs"]
mod ops_common;
mod pack;
#[path = "ops/quant/w4a16_g32_asym.rs"]
pub mod w4a16_g32_asym_ops;
#[path = "ops/quant/w4a16.rs"]
pub mod w4a16_ops;

pub(crate) use module::launch_args;
pub(crate) use ops_common::dispatch_kernel;

pub use catalog::hot_kernels;
pub use pack::{unit, zebin, zebin_pack};

pub use attn_ops::{
    AttnGateType, AttnKernels, GqaDecode256Args, GqaFlashDecodeArgs, GqaSparseDecode256Args,
    GqaUsmSparseDecode256Args, GqaXmxPrefill128Args, PagedKvBufs, QknormPropeKvwriteArgs,
    QsaIdxPrepArgs, QsaIndexerLaunchParams,
};
pub use catalog::{mock, AsL0Context, ComputeSink, KernelCatalog};
pub use cmdlist::{
    measure_d2d_copy_bandwidth_gb_s, D2dBandwidthReport, ImmediateList, KernelTimestampRecord,
    L0Counters, L0Runtime, QueueKind, StepGpuTimestamps,
};
pub use context::{DeviceInfo, L0Context, QueueOrdinals};
pub use dflash2_ops::{
    Dflash2FusedConvFinishRmsnormArgs, Dflash2FusedConvProjPrepArgs, Dflash2FusedQkvBidirAttnArgs,
    Dflash2FusedRmsnormConvPrepArgs, Dflash2Kernels, Dflash2KvAppendArgs,
    Dflash2RmsnormF32ToF16Args, Dflash2SelectorGatesArgs, Dflash2TopkCandidatesArgs,
};
pub use doctor_probe::{
    evaluate_f16_differential, evaluate_f32_differential, f16_bits_to_f32, f32_to_f16_bits,
    run_gpu_doctor_probe, run_gpu_doctor_probe_with_catalog, splitmix64,
    verify_gdn_recurrent_m2_pingpong, verify_gpu_argmax_f16_2stage,
    verify_qsa_gqa_decode_256_split, verify_w4a16_linear_m2, GpuDoctorReport, GpuOpProbeSample,
    GpuOpRegime, OpCorrectnessResult, COLD_L2_TARGET_BYTES, D2D_PROBE_BYTES, F16_CANARY_NAN,
    GPU_DIFF_MAX_ABS_TOL, GPU_DIFF_MIN_COS_SIM, PCIE_PROBE_BYTES,
};
pub use dspark_ops::{
    DsparkAttnArgs, DsparkBlockQkRopeArgs, DsparkInitBlockArgs, DsparkMarkovPreArgs,
    DsparkMarkovRerankArgmaxArgs, DsparkMarkovStepArgs, DsparkMixArgs, DsparkStoreCtxKvArgs,
    DsparkTopk256F16Args, DSPARK_BLOCK_SIZE, DSPARK_CANDS, DSPARK_MARKOV_RANK, DSPARK_MAX_DRAFTS,
    DSPARK_RING_SLOTS,
};
pub use error::{L0Error, L0Result};
pub use event::{
    ticks_delta, ticks_to_ns, valid_bits_mask, Event, EventPool, TimestampEventPool,
    DEFAULT_SPIN_BUDGET,
};
pub use gdn_ops::{
    GdnAbProjArgs, GdnConv1dArgs, GdnKernels, GdnRecurrentArgs, GdnRestoreReplay36lArgs,
};
pub use gqa64_sink_ops::{Gqa64SinkArgs, Gqa64SinkKernels, QkvBiasRopeKvwrite64Args};
pub use hot_kernels::HotKernel;
pub use loop_ops::{
    AttnPrepStoreQ8Args, ControllerV2Args, DepthNormArgs, InklingF16SoftcapArgmaxArgs,
    InklingMoeDownSconvResArgs, InklingMoeGateUpSwigluArgs, InklingMoeRouterTopkArgs,
    InklingOProjSconvResArgs, InklingQrgsKvW4a16Args, InklingSconvResBatchedArgs, LoopKernels,
    SwaAttnBufs, SwaAttnParams, SwaAttnVerifyArgs, INKLING_ATTNRES_MAX_BLOCKS,
    INKLING_CROSS_PASS_RANK, INKLING_HIDDEN, INKLING_SCONV_RING_SLOTS,
};
pub use memory::typed_buf;
pub use memory::{
    ArenaAlloc, DeviceArena, DeviceBuffer, PinnedHostBuffer, PinnedHostPool,
    DEFAULT_ARENA_ALIGNMENT, DEFAULT_MAX_SLAB_BYTES, DEFAULT_USM_ALIGNMENT,
};
pub use misc_ops::{
    DhcFused2kArgs, DhcNormDownSiluArgs, DhcUpGatedMixArgs, DhcWeightFormat, DualRmsnormConcatArgs,
    MiscKernels,
};
pub use mla_ops::{
    MlaAbsorbedDecodeArgs, MlaFlashPrefillArgs, MlaKernels, MlaRopeKvWriteArgs, MlaRouterArgs,
    MlaUnabsorbedPrefillSlabArgs,
};
pub use mock::{
    MockMemoryRange, RecordedLaunch, RecordingComputeSink, DEFAULT_MOCK_ALLOC_ALIGN,
    DEFAULT_MOCK_BASE_ADDR,
};
pub use module::{GroupCount, GroupSize, Kernel, KernelArg, LaunchArgs, Module};
pub use moe_ops::{
    MoeBuildPrefillHotMetaArgs, MoeDownAccumHcInjectArgs, MoeDownMbHcInjectArgs, MoeDownReduceArgs,
    MoeDownReduceHcInjectArgs, MoeDownReduceHcInjectSharedDnArgs, MoeGroupBufs, MoeKernels,
    MoeW3a16GateUpArgs, MoeW4a16DownAccumArgs, MoeW4a16G32AsymDownAccumArgs,
    MoeW4a16G32AsymDownGroupedStage1Args, MoeW4a16G32AsymGateUpArgs,
    MoeW4a16G32AsymGateUpGroupedArgs, SharedGuFusedArgs,
};
pub use mxfp4_ops::{
    GptOssRouterArgs, MoeMxfp4DownAccumArgs, MoeMxfp4DownGroupedStage1Args, MoeMxfp4GateUpArgs,
    MoeMxfp4GateUpGroupedArgs, MoeMxfp4UpRelu2Args, MoeMxfp4UpRelu2GroupedArgs, Mxfp4Kernels,
};
pub use nemochonk_ops::{
    DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdArgs, LayerNormF16Args,
    NemoChonkGdpStepArgs, NemoChonkKernels, NemoChonkRouterArgs, WideResReadRmsNormArgs,
    WideResWriteArgs,
};
pub use nvfp4_ops::{
    MoeNvfp4DownAccumArgs, MoeNvfp4DownGroupedStage1Args, MoeNvfp4DownSconvResArgs,
    MoeNvfp4GateUpArgs, MoeNvfp4GateUpGroupedArgs, Nvfp4Kernels,
};
pub use ops_common::clamp_split_k_pow2;
pub use pack::pod_abi::{
    Dflash2FusedQkvBidirAttnParams, Dflash2FusedRmsnormConvPrepParams,
    Dflash2RmsnormF32ToF16Params, Dhc4NormDownSiluParams, DsparkAttnParams, DsparkInitBlockParams,
    DsparkTopk256F16Params, Eagle3DualRmsnormConcatParams, FusedQknormRopeKvwriteParams,
    GdnAbConv1dSiluParams, GdnChunkedPrefillParams, GdnRecurrentBatchedParams, GdnReplayLayerPtrs,
    GdnRestoreReplay36lParams, Gqa64SinkParams, GqaFlashDecodeParams, GqaSparseDecode256Params,
    GqaUsmSparseDecode256Params, InklingAttnPrepStoreQ8Params, InklingControllerV2Params,
    InklingDepthNormParams, InklingMoeRouterTopkParams, InklingQrgsKvW4a16Params,
    MlaAbsorbedDecodeParams, MlaFlashPrefillParams, MlaRopeKvWriteParams,
    MoeBuildPrefillHotMetaParams, MoeDownReduceHcInjectParams, MoeDownSconvResParams,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
    MoeRouter512PrefillParams, MoeRouter512Stage2MetaParams, MoeRouter512Stage2Params,
    MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams, QknormPropeKvwriteParams,
    QknormPropeKvwriteWithIdxParams, QkvBiasRopeKvwrite64Params, QsaIndexerScoreTopkParams,
    QsaStepBuffer, RealPleGateConvAddParams, SwaAttnDecodeParams, SwaAttnVerifyParams,
    DEVICE_HOT_BATCH_META_BYTES,
};
pub use typed_buf::{
    ArenaAccess, ArenaId, DevBufMut, DevBufRef, SyntheticDeviceRegion, TypedArenaSlice,
};
pub use unit::{
    pack_filename_for_arch, resolve_kernels_path, resolve_kernels_path_for_arch, KernelUnit,
    BMG_G21_PACK_FILENAME, DEFAULT_PACK_FILENAME,
};
pub use w4a16_g32_asym_ops::W4a16G32AsymKernels;
pub use w4a16_ops::{
    F16Epilogue, F16LinearArgs, PlanarSplit3, Q8GateUpSiluArgs, Q8LinearArgs, TypedQ8LinearArgs,
    TypedResidual, TypedW4a16LinearArgs, W4a16HcInjectArgs, W4a16Kernels, W4a16LinearSplitArgs,
};
pub use zebin::{
    parse_ze_info, parse_ze_info_from_zebin, parse_zebin_blob, ZeArgKind, ZeArgSchema,
    ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle, EM_INTELGT,
    SYCL_GEN_OFFLOAD_SECTION, ZE_INFO_SECTION,
};
pub use zebin_pack::{
    resolve_pack_path, resolve_pack_path_for_arch, ZebinPack, ZebinPackEntry, BMG_G21_DEVICE_ARCH,
    DEFAULT_DEVICE_ARCH, ZEBIN_PACK_MAGIC, ZEBIN_PACK_VERSION,
};
