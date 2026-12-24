//! Comprehensive offline integration tests for [`RecordingComputeSink`] and all `xedeek-l0`
//! kernel dispatch facades without `libze_loader.so.1` or an Intel Arc GPU.

use xedeek_l0::{
    AttnGateType, AttnKernels, ComputeSink, ControllerV2Args, DepthNormArgs,
    Dflash2FusedRmsnormConvPrepArgs, Dflash2Kernels, Dflash2KvAppendArgs, DhcFused2kArgs,
    DhcWeightFormat, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdArgs,
    DsparkMarkovRerankArgmaxArgs, DsparkMarkovStepArgs, GdnAbProjArgs, GdnConv1dArgs, GdnKernels,
    GdnRecurrentArgs, GptOssRouterArgs, Gqa64SinkArgs, Gqa64SinkKernels, GqaDecode256Args,
    GqaFlashDecodeArgs, GqaXmxPrefill128Args, GroupCount, GroupSize, HotKernel,
    InklingF16SoftcapArgmaxArgs, InklingMoeGateUpSwigluArgs, InklingMoeRouterTopkArgs, Kernel,
    KernelArg, KernelCatalog, KernelUnit, L0Error, LaunchArgs, LayerNormF16Args, LoopKernels,
    MiscKernels, MlaAbsorbedDecodeArgs, MlaKernels, MlaRopeKvWriteArgs, MlaRouterArgs,
    MlaUnabsorbedPrefillSlabArgs, MoeBuildPrefillHotMetaArgs, MoeDownAccumHcInjectArgs,
    MoeDownReduceArgs, MoeGroupBufs, MoeKernels, MoeMxfp4DownAccumArgs, MoeMxfp4GateUpArgs,
    MoeNvfp4DownAccumArgs, MoeNvfp4GateUpArgs, MoeW3a16GateUpArgs, MoeW4a16DownAccumArgs,
    Mxfp4Kernels, NemoChonkGdpStepArgs, NemoChonkKernels, NemoChonkRouterArgs, Nvfp4Kernels,
    PagedKvBufs, PlanarSplit3, Q8GateUpSiluArgs, Q8LinearArgs, QknormPropeKvwriteArgs,
    QkvBiasRopeKvwrite64Args, RecordingComputeSink, SwaAttnBufs, SwaAttnParams, W4a16HcInjectArgs,
    W4a16Kernels, W4a16LinearSplitArgs, WideResReadRmsNormArgs, WideResWriteArgs, ZeArgKind,
    ZeArgSchema, ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle,
    ZebinPack, ZebinPackEntry, DEFAULT_DEVICE_ARCH, DSPARK_CANDS, DSPARK_MARKOV_RANK,
    INKLING_HIDDEN,
};

mod core_ops;
mod engine_kernels;
mod extended_moe_ops;
mod extended_ops;
mod model_ops;

pub(crate) fn alloc_paged_kv(sink: &mut RecordingComputeSink, tag: &str) -> PagedKvBufs {
    PagedKvBufs {
        k_pages: sink.alloc(format!("{tag}_k_pages"), 65_536).unwrap(),
        k_scales: sink.alloc(format!("{tag}_k_scales"), 4_096).unwrap(),
        v_pages: sink.alloc(format!("{tag}_v_pages"), 65_536).unwrap(),
        v_scales: sink.alloc(format!("{tag}_v_scales"), 4_096).unwrap(),
        page_table: sink.alloc(format!("{tag}_page_table"), 4_096).unwrap(),
    }
}

pub(crate) fn payload_arg(
    arg_type: &str,
    arg_index: Option<u32>,
    size: u32,
    addrspace: Option<&str>,
) -> ZePayloadArg {
    ZePayloadArg {
        arg_type: arg_type.into(),
        offset: 0,
        size,
        arg_index,
        source_offset: 0,
        is_ptr: false,
        addrspace: addrspace.map(str::to_owned),
        access_type: None,
    }
}
