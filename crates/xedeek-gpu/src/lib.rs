//! `xedeek-gpu`: Thin, safe Intel Arc GPU runtime (`Direct-xe` + Level Zero fallback) and offline `.zebin` loader.
//!
//! All `unsafe` FFI and DRM `xe.ko` ioctl calls are quarantined inside this crate.
//! Downstream control-plane crates remain `#![forbid(unsafe_code)]`, and runtime
//! execution has **zero** dependency on `libsycl` or `libur_loader`.
//!
//! # Key Capabilities
//! - Direct Linux `xe.ko` persistent CCS ring (`XeDirect`) + dynamic `libze_loader.so.1` fallback (`LevelZero`)
//! - Compute vs. dedicated Blitter/Copy-Engine (BCS) queue group ordinal separation
//! - Safe RAII handles: [`L0Context`], [`DeviceBuffer`], [`DeviceArena`],
//!   [`PinnedHostBuffer`], [`PinnedHostPool`], [`ImmediateList`],
//!   [`L0Runtime`], [`EventPool`], [`Event`], [`Module`], [`Kernel`], [`KernelCatalog`]
//! - `20 µs` bounded-spin polling (`std::hint::spin_loop()`) before OS futex wait
//! - Explicit [`L0Runtime::enter_idle`] queue drain for Linux `xe` `gt-c0` power residency
//! - Native `EM_INTELGT` (`0xcd`) `.zebin` extractor + `.ze_info` YAML parser & schema guard

// Quarantined Level Zero C ABI FFI & xe.ko DRM ioctl boundary.
#![allow(
    unsafe_code,
    reason = "Quarantined Level Zero C FFI and xe.ko DRM ioctl boundary"
)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

#[path = "ops/attn.rs"]
mod attn_ops;
mod catalog;
mod cmdlist;
mod context;
#[path = "ops/quant/dense_quant.rs"]
mod dense_quant_ops;
#[path = "ops/dflash2.rs"]
mod dflash2_ops;
mod doctor_probe;
mod error;
mod event;
mod ffi;
#[path = "ops/gdn.rs"]
mod gdn_ops;
#[path = "ops/gqa64_sink.rs"]
mod gqa64_sink_ops;
mod graph;
#[path = "ops/loop_ops.rs"]
mod loop_ops;
#[path = "ops/quant/lowbit.rs"]
mod lowbit_ops;
#[path = "ops/mamba2.rs"]
mod mamba2_ops;
mod memory;
#[path = "ops/misc.rs"]
mod misc_ops;
#[path = "ops/mla.rs"]
mod mla_ops;
mod module;
#[path = "ops/moe.rs"]
mod moe_ops;
#[path = "ops/quant/mxfp4.rs"]
mod mxfp4_ops;
#[path = "ops/quant/nvfp4.rs"]
mod nvfp4_ops;
#[path = "ops/common.rs"]
mod ops_common;
mod pack;
#[path = "ops/quant/mod.rs"]
mod quant_common;
#[path = "ops/quant/w4a16_g32_asym.rs"]
mod w4a16_g32_asym_ops;
#[path = "ops/quant/w4a16.rs"]
mod w4a16_ops;
#[path = "ops/wide_hybrid.rs"]
mod wide_hybrid_ops;
mod xe_direct;

pub(crate) use catalog::hot_kernels;
pub(crate) use catalog::spirv_cache;
pub(crate) use module::launch_args;
pub(crate) use ops_common::{dispatch_kernel, dispatch_pod};
pub(crate) use pack::{
    arch_spec, device_select, discovery, fat_binary, hazard, unit, zebin, zebin_pack,
};

pub use arch_spec::{
    intel_gpu_arch, GpuArchSpec, XeGen, BMG_G21_DEVICE_ARCH, DEFAULT_DEVICE_ARCH, DEFAULT_XE_CORES,
    GPU_ARCH_SPECS, INTEL_PCI_VENDOR_ID, SPIRV_DEVICE_ARCH, UNCALIBRATED_BW_EFFICIENCY,
};
pub use attn_ops::{AttnGateType, AttnKernels, KvQuantMode, PagedKvBufs};
pub use catalog::mock::{MockMemoryRange, RecordedLaunch, RecordingComputeSink};
pub use catalog::{AsL0Context, ComputeSink, KernelCatalog, KernelLoadOrigin};
pub use cmdlist::{
    measure_d2d_copy_bandwidth_gb_s, D2dBandwidthReport, ImmediateList, KernelTimestampRecord,
    L0Counters, L0Runtime, QueueKind, StepGpuTimestamps,
};
pub use context::{
    aot_kernel_source_available, xe_direct_supports_arch, xe_direct_supports_arch_auto,
    ActiveGpuBackend, DeviceInfo, DriverExtension, DriverGraphCaps, GpuBackendSelection, L0Context,
    QueueOrdinals,
};
pub use dense_quant_ops::{
    DenseQuantFormat, DenseQuantGateUpArgs, DenseQuantKernels, DenseQuantLinearArgs,
};
pub use device_select::{
    enumerate_intel_drm_devices, enumerate_intel_drm_devices_in, select_intel_drm_device,
    set_default_gpu_device_selection, DrmGpuCandidate, GpuDeviceSelection, GPU_DEVICE_ENV_VAR,
};
pub use dflash2_ops::{
    Dflash2FusedConvProjPrepArgs, Dflash2Kernels, Dflash2SelectorGatesArgs,
    Dflash2TopkCandidatesArgs,
};
pub use discovery::{
    resolve_kernel_source, resolve_kernel_source_for_arch, resolve_kernels_path, KernelSource,
};
pub use doctor_probe::{
    f16_bits_to_f32, f32_to_f16_bits, run_gpu_doctor_probe_with_catalog, splitmix64,
    GpuDoctorReport, GpuOpProbeSample, GpuOpRegime, OpCorrectnessResult,
};
pub use error::{L0Error, L0Result};
pub use event::{Event, EventPool, TimestampEventPool, ROUTE_SPIN_BUDGET_US};
pub use fat_binary::{
    embed_packs, has_embedded_trailer, inspect_trailer, read_embedded_kernel_pack,
    read_embedded_pack, verify_trailer, FatBinaryEmbedReport, FatBinaryEntry, FatBinaryTrailer,
    FAT_BINARY_FOOTER_LEN, FAT_BINARY_MAGIC, FAT_BINARY_VERSION,
};
pub use gdn_ops::{GdnConv1dArgs, GdnKernels};
pub use gqa64_sink_ops::Gqa64SinkKernels;
pub use graph::{
    CommandListGraph, CommandQueue, GraphArenaBindings, GraphState, MutableKernelArgUpdate,
};
pub use hazard::{AccessMode, HazardKind, MemoryAccess};
pub use hot_kernels::HotKernel;
pub use loop_ops::{
    InklingF16SoftcapArgmaxArgs, InklingSconvResBatchedArgs, LoopKernels,
    INKLING_ATTNRES_MAX_BLOCKS, INKLING_CROSS_PASS_RANK, INKLING_HIDDEN, INKLING_SCONV_RING_SLOTS,
};
pub use lowbit_ops::{LowBitDenseFormat, LowBitKernels};
pub use mamba2_ops::Mamba2Kernels;
pub use memory::typed_buf::{
    ArenaAccess, ArenaId, DevBufMut, DevBufRef, SyntheticDeviceRegion, TypedArenaSlice,
};
pub use memory::{
    ArenaAlloc, DeviceArena, DeviceBuffer, PinnedHostBuffer, PinnedHostPool,
    DEFAULT_ARENA_ALIGNMENT, DEFAULT_MAX_SLAB_BYTES,
};
pub use misc_ops::{DhcFused2kArgs, DhcUpGatedMixArgs, DhcWeightFormat, MiscKernels};
pub use mla_ops::MlaKernels;
pub use module::{GroupCount, GroupSize, Kernel, KernelArg, LaunchArgs, Module};
pub use moe_ops::{MoeDownReduceArgs, MoeKernels};
pub use mxfp4_ops::{GptOssRouterArgs, Mxfp4Kernels};
pub use nvfp4_ops::Nvfp4Kernels;
pub use pack::pod_abi::{
    ArgmaxTop1ProbResult, DenseQuantLinearParams, Dflash2FusedConvFinishRmsnormParams,
    Dflash2FusedQkvBidirAttnParams, Dflash2FusedRmsnormConvPrepParams, Dflash2KvAppendParams,
    Dflash2RmsnormF32ToF16Params, Dhc4NormDownSiluParams, DsaMqa256FwdParams,
    Eagle3DualRmsnormConcatParams, FusedQknormRopeKvwriteParams, GdnAbConv1dSiluParams,
    GdnRecurrentBatchedParams, GdnReplayLayerPtrs, GdnRestoreReplay36lParams,
    GpuArgmaxTop1ProbParams, Gqa256Params, Gqa64SinkParams, GqaFlashDecodeParams,
    GqaSparseDecode256Params, GqaUsmSparseDecode256Params, GqaXmxPrefill128Params,
    InklingAttnPrepStoreQ8Params, InklingControllerV2Params, InklingDepthNormParams,
    InklingMoeRouterTopkParams, InklingOProjSconvResParams, InklingQrgsKvW4a16Params,
    LowBitLinearParams, Mamba2Conv1dParams, Mamba2GatedGroupRmsNormParams, Mamba2SsdScanParams,
    MlaAbsorbedDecodeParams, MlaFlashPrefillParams, MlaRopeKvWriteParams, MlaRouterNoAuxTcParams,
    MoeBuildPrefillHotMetaParams, MoeDownReduceHcInjectParams, MoeDownSconvResParams,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeLowBitGroupedParams, MoeLowBitM1Params,
    MoeM1DownAccumParams, MoeM1GateUpParams, MoeRouter512Stage2Params,
    MoeRouterStage1SharedGuParams, MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams,
    NemoChonkGdpStepParams, NemoChonkRouterParams, Q8G128LinearParams, Q8GateUpSiluParams,
    QknormPropeKvwriteWithIdxParams, QkvBiasRopeKvwrite64Params, QsaIndexerPrepQkParams,
    QsaIndexerScoreTopkParams, QsaStepBuffer, RealPleGateConvAddParams, SwaAttnDecodeParams,
    SwaAttnVerifyParams,
};
pub use quant_common::{
    classify_moe_regime, resolve_moe_kernel, MoeExecutionRegime, MoeProjection, ResolvedMoeKernel,
};
pub use unit::{
    KernelUnit, BMG_G21_PACK_FILENAME, DEFAULT_PACK_FILENAME, EXPECTED_KERNEL_ABI_SHA256,
    EXPECTED_KERNEL_ABI_SHA256_HEX, SPIRV_PACK_FILENAME,
};
pub use w4a16_g32_asym_ops::W4a16G32AsymKernels;
pub use w4a16_ops::{
    F16Epilogue, F16LinearArgs, PlanarSplit3, TypedQ8LinearArgs, TypedResidual,
    TypedW4a16LinearArgs, W4a16HcInjectArgs, W4a16Kernels, W4a16LinearSplitArgs,
};
pub use wide_hybrid_ops::{
    DsaIndexerScoresArgs, DsaKvScatterArgs, LayerNormF16Args, NemoChonkKernels,
    WideResReadRmsNormArgs, WideResWriteArgs,
};
pub use zebin::{
    parse_ze_info, parse_ze_info_from_zebin, SpirvBlob, SpirvBundle, ZeArgKind, ZeArgSchema,
    ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle,
    SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL, SPIRV_MAGIC, SPIRV_OP_CAPABILITY,
};
pub use zebin_pack::{
    resolve_pack_path, resolve_pack_path_for_arch, KernelPack, PackCompression, PackPayloadKind,
    SpirvPack, SpirvPackEntry, ZebinPack, ZebinPackEntry, ZebinPackHeader,
    MAX_UNCOMPRESSED_PAYLOAD_LEN, ZEBIN_PACK_HEADER_LEN, ZEBIN_PACK_MAGIC, ZEBIN_PACK_VERSION,
};

#[doc(hidden)]
pub use spirv_cache::derived_cache_path_in_dir;

/// Minimal re-exports used strictly by live `xe_direct_*` GPU integration tests.
#[doc(hidden)]
pub mod xe_direct_test {
    pub use crate::xe_direct::device::{
        XeDevice, XeDeviceInfo, XeGen, DEFAULT_VRAM_BUDGET_BYTES, VRAM_ALIGN_2MIB,
    };
    pub use crate::xe_direct::direct_io::{
        open_o_direct_read, write_o_direct_file, IoUringDirectReader,
    };
    pub use crate::xe_direct::dispatch::{
        encode_bcs_copy_packets, encode_compute_walker_with_sync, pack_kernel_payload,
        PackedDispatchPayload, XeDispatcher, XeKernelArg,
    };
    pub use crate::xe_direct::heap::{InstructionHeap, LoadedKernel};
    pub use crate::xe_direct::interlock::{
        encode_vram_semaphore_wait, encode_vram_signal_bcs, encode_vram_signal_ccs, XeAsyncBatch,
        XeVramTimeline,
    };
    pub use crate::xe_direct::mem::{
        PageAlignedBuffer, XeBuffer, XeBufferPlacement, XeMemoryPolicy, XeUserptrBuffer,
    };
    pub use crate::xe_direct::prebaked::{
        encode_post_patch_barrier, RelativePatchField, XePatchSlot, XePrebakedBatch,
        XePrebakedBuilder,
    };
    pub use crate::xe_direct::ring::{
        encode_ring_ccs_preamble, ring_slot_ioh_offset, XePersistentRing, RING_IOH_RESERVED,
        RING_SLOTS,
    };
    pub use crate::xe_direct::uapi::{
        DG2_PAT_INDEX_UC, DG2_PAT_INDEX_WB, DG2_PAT_INDEX_WC, DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT,
        DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY,
    };
}
