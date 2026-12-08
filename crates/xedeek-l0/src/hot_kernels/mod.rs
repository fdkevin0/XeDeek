//! Pre-resolved hot [`Kernel`](crate::module::Kernel) table populated once at
//! [`KernelCatalog`](crate::catalog::KernelCatalog) load time.
//!
//! Eliminates per-dispatch `format!()` heap allocations and linear substring
//! scans across `ordered_names` on the hot inference path.

mod resolve;

#[cfg(test)]
use crate::unit::KernelUnit;
pub(crate) use resolve::build_hot_kernel_table;
#[cfg(test)]
use resolve::{
    resolve_hot_table_from_meta, KernelMeta, DF2_RMS_FAST, GQA_FLASH, RMS_FAST, SK_FLASH,
    SK_INKLING, SK_MOE_DN, SK_MOE_DN_GRP, SK_MOE_GU, SK_Q8_LINEAR, SK_SILU_M1, SK_W4A16,
};

/// Typed key for hot pre-resolved kernels inside [`KernelCatalog`](crate::catalog::KernelCatalog).
#[expect(
    missing_docs,
    reason = "self-explanatory enum of pre-resolved ESIMD kernel symbol keys"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotKernel {
    W4a16GemvSlm {
        sk_idx: usize,
        split: bool,
    },
    W4a16GemvHcInject {
        sk_idx: usize,
    },
    W4a16M2HcInject {
        sk_idx: usize,
    },
    W4a16MbHcInject {
        m_idx: usize,
        sk_idx: usize,
    },
    W4a16DpasVerify {
        m_idx: usize,
        sk_idx: usize,
        split: bool,
    },
    W4a16DpasPrefill {
        split: bool,
    },
    W4a16DpasPrefillSlm {
        split: bool,
    },
    FusedGateUpSiluM1 {
        sk_idx: usize,
    },
    FusedGateUpSiluVerify {
        m_idx: usize,
        sk8: bool,
    },
    FusedGateUpSiluVerifyM2Sk16,
    FusedGateUpSiluPrefillSlm,
    FusedGateUpSiluDpas,

    MoeW3a16GateUpSwiglu {
        sk_idx: usize,
        softcap: bool,
    },
    MoeW3a16DownAccum {
        sk_idx: usize,
    },
    MoeW3a16GateUpSwigluXmx {
        softcap: bool,
    },
    MoeW3a16GateUpSwigluGrouped {
        sk_idx: usize,
        softcap: bool,
    },
    MoeW3a16DownGroupedXmxStage1,
    MoeW3a16DownGroupedStage1 {
        sk_idx: usize,
    },
    MoeW3a16DownReduceStage2 {
        vec64: bool,
    },

    MoeW4a16DownAccum {
        sk_idx: usize,
    },
    MoeW4a16DownAccumHcInject {
        sk_idx: usize,
    },
    MoeBuildHotPackDev,
    MoeBuildBatchHotMetaDev,
    MoeBuildPrefillHotMetaDev,
    MoeW4a16GateUpSwiglu {
        sk_idx: usize,
        softcap: bool,
    },
    MoeW4a16GateUpSwigluXmx {
        softcap: bool,
    },
    MoeW4a16GateUpSwigluGrouped {
        sk_idx: usize,
        softcap: bool,
    },
    MoeW4a16DownGroupedXmxStage1,
    MoeW4a16DownGroupedStage1 {
        sk_idx: usize,
    },
    MoeW4a16DownReduceStage2 {
        vec64: bool,
    },
    MoeW4a16DownReduceStage2HcInject {
        vec64: bool,
    },
    MoeW4a16DownReduceStage2HcInjectSharedDn {
        sk_idx: usize,
    },
    MoeW4a16DownM2HcInject {
        sk_idx: usize,
    },
    MoeW4a16DownMbHcInject {
        m_idx: usize,
        sk_idx: usize,
    },

    Dhc4FusedNormDownSilu {
        m_idx: usize,
        st10: bool,
    },
    Dhc4FusedUpGatedMix {
        m_idx: usize,
        sk_idx: usize,
    },
    Dhc4Q8FusedNormDownSilu {
        m_idx: usize,
        st10: bool,
    },
    Dhc4Q8FusedUpGatedMix {
        m_idx: usize,
        sk_idx: usize,
    },
    HcInputMix,
    HcBlockInject,
    HcDualBlockInject {
        chunk64: bool,
        has_res: bool,
        has_b: bool,
    },
    Dhc4StreamRmsnormInjectPost,
    DhcSiluPad,
    DhcGatedMix,
    GdnAbProjF16 {
        cm_idx: usize,
        k40: bool,
    },
    MoeRouter512TopkStage1 {
        m_idx: usize,
    },
    MoeRouter512TopkStage2 {
        m_idx: usize,
    },
    MoeRouter512TopkM2Stage2Meta,
    MoeRouter512TopkMbStage2Meta {
        m_idx: usize,
    },
    MoeRouter512TopkPrefillStage1,
    MoeRouter512TopkPrefillStage2,
    MoeRouterStage1WithSharedGu {
        m_idx: usize,
    },
    MoeRouterStage1SharedGuGateM1,
    MoeRouterStage2Fast256M1,
    MoeRouterStage2Fast512M1,
    RealPleGateConvAdd,
    QsaIndexerPrepQk,
    QsaIndexerPrepQkBatched,
    QsaIndexerScoreTopkStage1,
    QsaIndexerScoreTopkStage2,
    QsaIndexerScoreTopkBatchedStage1,
    QsaIndexerScoreTopkBatchedStage2,

    GdnConv1dSilu {
        has_bias: bool,
    },
    GdnAbConv1dSiluFused {
        m_idx: usize,
        has_bias: bool,
    },
    GdnRecurrentM1 {
        gate_idx: usize,
    },
    GdnRecurrentM2PingPong {
        gate_idx: usize,
    },
    GdnRecurrentBatched {
        gate_idx: usize,
    },
    GdnRecurrentBatchedPingPong {
        gate_idx: usize,
    },
    GdnStateCopy,
    GdnChunkedPrefillStageA {
        gate_idx: usize,
    },
    GdnChunkedPrefillStageB {
        gate_idx: usize,
    },
    GdnRestoreAndReplay36l,

    PropeKvwrite {
        has_qk_norm: bool,
    },
    PropeKvwriteWithIdx {
        has_qk_norm: bool,
    },
    Gqa256Decode {
        gate_idx: usize,
    },
    Gqa256DecodeSplitS1,
    Gqa256DecodeSplitS1Sub4,
    Gqa256DecodeSplitS2 {
        gate_idx: usize,
    },
    Gqa256SparseDecode {
        gate_idx: usize,
    },
    Gqa256SparseDecodeSplitS1,
    Gqa256SparseDecodeSplitS1Sub4,
    Gqa256UsmSparseDecode {
        gate_idx: usize,
    },
    Gqa256UsmSparseDecodeSplitS1,
    Gqa256UsmSparseDecodeSplitS1Sub4,
    Gqa256Prefill {
        gate_idx: usize,
    },

    RmsnormFast {
        idx: usize,
    },
    RmsnormGeneric,
    ResidualAddF16,
    FusedQknormRopeKvwrite {
        has_qk_norm: bool,
        is_q4: bool,
    },
    CaptureAuxSlice,
    Eagle3DualRmsnormConcatFast {
        idx: usize,
    },
    Eagle3DualRmsnormConcatGeneric,

    EmbedLookup,
    GpuArgmaxF16Single,
    GpuArgmaxF16Stage1,
    GpuArgmaxF16Stage2,
    F16ToF32Vec8,
    F16ToF32Scalar,
    Q8LmHeadVerify {
        m_idx: usize,
        sk4: bool,
    },
    Q8LmHeadSlm {
        sk4: bool,
    },
    Q8G128LinearF16 {
        split_k_idx: usize,
    },
    Q8G128LinearF16Verify {
        m_idx: usize,
        split_k_idx: usize,
    },
    Q8G128DpasPrefillSlm,
    Q8G128GateUpSiluF16 {
        split_k_idx: usize,
    },

    GpuTopk64LogitsF16,
    GpuTopk64LogitsF32,
    Dflash2KvAppend,
    Dflash2RmsnormF32ToF16 {
        idx: usize,
    },
    Dflash2FusedConvProjPrep {
        b_idx: usize,
    },
    Dflash2FusedRmsnormConvPrep {
        b_idx: usize,
    },
    Dflash2FusedQkvBidirAttnDev,
    Dflash2FusedConvFinishRmsnorm {
        idx: usize,
        has_conv: bool,
    },
    Dflash2TopkCandidatesStage1 {
        is_f16: bool,
    },
    Dflash2TopkCandidatesStage2 {
        is_f16: bool,
    },
    Dflash2SelectorGates,

    GqaFlashDecodingSlm {
        sk_idx: usize,
        is_q4: bool,
    },
    GqaGroupFlashDecoding {
        gqa_idx: usize,
        is_q4: bool,
    },
    GqaXmxPrefill128 {
        is_q4: bool,
    },

    SwaAttnDecode {
        sk_idx: usize,
        use_proj: bool,
    },
    SwaAttnVerify {
        sk_idx: usize,
        use_proj: bool,
    },
    SwaAttnDecodeQ8 {
        sk_idx: usize,
        use_proj: bool,
    },
    SwaAttnVerifyQ8 {
        sk_idx: usize,
        use_proj: bool,
    },

    Nvfp4GemvSlm {
        sk_idx: usize,
    },
    Nvfp4DpasVerify {
        m_idx: usize,
        sk_idx: usize,
    },
    Nvfp4DpasPrefill,
    MoeNvfp4GateUpSwiglu {
        sk_idx: usize,
        softcap: bool,
    },
    MoeNvfp4DownAccum {
        sk_idx: usize,
    },
    MoeNvfp4DownSconvRes {
        sk_idx: usize,
    },
    MoeNvfp4GateUpSwigluGrouped {
        softcap: bool,
    },
    MoeNvfp4DownGroupedStage1,

    MoeMxfp4GateUpSwiglu {
        sk_idx: usize,
    },
    MoeMxfp4DownAccum {
        sk_idx: usize,
    },
    MoeMxfp4GateUpSwigluGrouped,
    MoeMxfp4DownGroupedStage1,
    GptOssRouterTopk,

    QkvBiasRopeKvwrite64,
    Gqa64SinkDecode {
        sk_idx: usize,
    },
    Gqa64SinkPrefill,
    AddBiasResidualF16,
    ZeroPadRowsF16,

    MlaRopeKvWrite,
    MlaAbsorbQ,
    MlaAbsorbedDecode {
        single_split: bool,
    },
    MlaSplitReduce,
    MlaExpandV {
        is_q8: bool,
    },
    MlaFlashPrefill,
    MlaRouterNoAuxTc,
    MlaRouterLogitsM1,
    MlaRouterSelectM1,
    MlaSiluMulF16,
    MlaDequantCKv,
    MlaUnabsorbedFlashPrefillSlab {
        is_d128: bool,
    },
}

// Flat offset layout for `HotKernel::index` (total = 426 slots).
const OFF_W4A16_GEMV_SLM: usize = 0; // 10
const OFF_W4A16_GEMV_HC_INJECT: usize = OFF_W4A16_GEMV_SLM + 10; // 5
const OFF_W4A16_M2_HC_INJECT: usize = OFF_W4A16_GEMV_HC_INJECT + 5; // 5
const OFF_W4A16_MB_HC_INJECT: usize = OFF_W4A16_M2_HC_INJECT + 5; // 10
const OFF_W4A16_DPAS_VERIFY: usize = OFF_W4A16_MB_HC_INJECT + 10; // 80
const OFF_W4A16_DPAS_PREFILL: usize = OFF_W4A16_DPAS_VERIFY + 80; // 2
const OFF_W4A16_DPAS_PREFILL_SLM: usize = OFF_W4A16_DPAS_PREFILL + 2; // 2
const OFF_FUSED_SILU_M1: usize = OFF_W4A16_DPAS_PREFILL_SLM + 2; // 5
const OFF_FUSED_SILU_VERIFY: usize = OFF_FUSED_SILU_M1 + 5; // 14
const OFF_FUSED_SILU_VERIFY_M2_SK16: usize = OFF_FUSED_SILU_VERIFY + 14; // 1
const OFF_FUSED_SILU_PREFILL_SLM: usize = OFF_FUSED_SILU_VERIFY_M2_SK16 + 1; // 1
const OFF_FUSED_SILU_DPAS: usize = OFF_FUSED_SILU_PREFILL_SLM + 1; // 1

const OFF_MOE_W3_GU: usize = OFF_FUSED_SILU_DPAS + 1; // 6
const OFF_MOE_W3_DN: usize = OFF_MOE_W3_GU + 6; // 3
const OFF_MOE_W3_GU_XMX: usize = OFF_MOE_W3_DN + 3; // 2
const OFF_MOE_W3_GU_GRP: usize = OFF_MOE_W3_GU_XMX + 2; // 6
const OFF_MOE_W3_DN_XMX: usize = OFF_MOE_W3_GU_GRP + 6; // 1
const OFF_MOE_W3_DN_GRP: usize = OFF_MOE_W3_DN_XMX + 1; // 3
const OFF_MOE_W3_DN_RED: usize = OFF_MOE_W3_DN_GRP + 3; // 2

const OFF_MOE_W4_DN: usize = OFF_MOE_W3_DN_RED + 2; // 3
const OFF_MOE_W4_DN_HC_INJ: usize = OFF_MOE_W4_DN + 3; // 3
const OFF_MOE_BUILD_PACK: usize = OFF_MOE_W4_DN_HC_INJ + 3; // 1
const OFF_MOE_BUILD_META: usize = OFF_MOE_BUILD_PACK + 1; // 1
const OFF_MOE_BUILD_PREFILL_META: usize = OFF_MOE_BUILD_META + 1; // 1
const OFF_MOE_W4_GU: usize = OFF_MOE_BUILD_PREFILL_META + 1; // 6
const OFF_MOE_W4_GU_XMX: usize = OFF_MOE_W4_GU + 6; // 2
const OFF_MOE_W4_GU_GRP: usize = OFF_MOE_W4_GU_XMX + 2; // 6
const OFF_MOE_W4_DN_XMX: usize = OFF_MOE_W4_GU_GRP + 6; // 1
const OFF_MOE_W4_DN_GRP: usize = OFF_MOE_W4_DN_XMX + 1; // 4
const OFF_MOE_W4_DN_RED: usize = OFF_MOE_W4_DN_GRP + 4; // 2
const OFF_MOE_W4_DN_RED_HC_INJ: usize = OFF_MOE_W4_DN_RED + 2; // 2
const OFF_MOE_W4_DN_RED_HC_INJ_SH: usize = OFF_MOE_W4_DN_RED_HC_INJ + 2; // 3
const OFF_MOE_W4_DN_M2_HC_INJ: usize = OFF_MOE_W4_DN_RED_HC_INJ_SH + 3; // 3
const OFF_MOE_W4_DN_MB_HC_INJ: usize = OFF_MOE_W4_DN_M2_HC_INJ + 3; // 6

const OFF_DHC4_DOWN: usize = OFF_MOE_W4_DN_MB_HC_INJ + 6; // 16
const OFF_DHC4_UP: usize = OFF_DHC4_DOWN + 16; // 24
const OFF_DHC4_Q8_DOWN: usize = OFF_DHC4_UP + 24; // 16
const OFF_DHC4_Q8_UP: usize = OFF_DHC4_Q8_DOWN + 16; // 24
const OFF_HC_INPUT_MIX: usize = OFF_DHC4_Q8_UP + 24; // 1
const OFF_HC_BLOCK_INJ: usize = OFF_HC_INPUT_MIX + 1; // 1
const OFF_HC_DUAL_INJ: usize = OFF_HC_BLOCK_INJ + 1; // 8
const OFF_DHC_RMS: usize = OFF_HC_DUAL_INJ + 8; // 1
const OFF_DHC_SILU_PAD: usize = OFF_DHC_RMS + 1; // 1
const OFF_DHC_GATED_MIX: usize = OFF_DHC_SILU_PAD + 1; // 1
const OFF_GDN_AB: usize = OFF_DHC_GATED_MIX + 1; // 16
const OFF_ROUTER_S1: usize = OFF_GDN_AB + 16; // 8
const OFF_ROUTER_S2: usize = OFF_ROUTER_S1 + 8; // 8
const OFF_ROUTER_M2_S2_META: usize = OFF_ROUTER_S2 + 8; // 1
const OFF_ROUTER_MB_S2_META: usize = OFF_ROUTER_M2_S2_META + 1; // 2
const OFF_ROUTER_PREFILL_S1: usize = OFF_ROUTER_MB_S2_META + 2; // 1
const OFF_ROUTER_PREFILL_S2: usize = OFF_ROUTER_PREFILL_S1 + 1; // 1
const OFF_ROUTER_S1_SHARED_GU: usize = OFF_ROUTER_PREFILL_S2 + 1; // 4
const OFF_ROUTER_S1_SHARED_GU_GATE_M1: usize = OFF_ROUTER_S1_SHARED_GU + 4; // 1
const OFF_ROUTER_S2_FAST_256_M1: usize = OFF_ROUTER_S1_SHARED_GU_GATE_M1 + 1; // 1
const OFF_ROUTER_S2_FAST_512_M1: usize = OFF_ROUTER_S2_FAST_256_M1 + 1; // 1
const OFF_REAL_PLE: usize = OFF_ROUTER_S2_FAST_512_M1 + 1; // 1
const OFF_QSA_PREP: usize = OFF_REAL_PLE + 1; // 1
const OFF_QSA_PREP_BAT: usize = OFF_QSA_PREP + 1; // 1
const OFF_QSA_SCORE_S1: usize = OFF_QSA_PREP_BAT + 1; // 1
const OFF_QSA_SCORE_S2: usize = OFF_QSA_SCORE_S1 + 1; // 1
const OFF_QSA_SCORE_BAT_S1: usize = OFF_QSA_SCORE_S2 + 1; // 1
const OFF_QSA_SCORE_BAT_S2: usize = OFF_QSA_SCORE_BAT_S1 + 1; // 1

const OFF_GDN_CONV: usize = OFF_QSA_SCORE_BAT_S2 + 1; // 2
const OFF_GDN_AB_CONV_FUSED: usize = OFF_GDN_CONV + 2; // 8
const OFF_GDN_REC_M1: usize = OFF_GDN_AB_CONV_FUSED + 8; // 3
const OFF_GDN_REC_M2_PP: usize = OFF_GDN_REC_M1 + 3; // 3
const OFF_GDN_REC_BAT: usize = OFF_GDN_REC_M2_PP + 3; // 3
const OFF_GDN_REC_BAT_PP: usize = OFF_GDN_REC_BAT + 3; // 3
const OFF_GDN_STATE_CPY: usize = OFF_GDN_REC_BAT_PP + 3; // 1
const OFF_GDN_CHUNK_A: usize = OFF_GDN_STATE_CPY + 1; // 3
const OFF_GDN_CHUNK_B: usize = OFF_GDN_CHUNK_A + 3; // 3
const OFF_GDN_RESTORE_36L: usize = OFF_GDN_CHUNK_B + 3; // 1

// Anchor midpoint to bound const-eval recursion depth well below rustc's default limit (128).
const OFF_Q38_QKNORM: usize = 377; // 2
const _: () = assert!(OFF_Q38_QKNORM == OFF_GDN_RESTORE_36L + 1);
const OFF_Q38_QKNORM_IDX: usize = OFF_Q38_QKNORM + 2; // 2
const OFF_Q38_GQA_DEC: usize = OFF_Q38_QKNORM_IDX + 2; // 3
const OFF_Q38_GQA_DEC_S1: usize = OFF_Q38_GQA_DEC + 3; // 1
const OFF_Q38_GQA_DEC_S1_SUB4: usize = OFF_Q38_GQA_DEC_S1 + 1; // 1
const OFF_Q38_GQA_DEC_S2: usize = OFF_Q38_GQA_DEC_S1_SUB4 + 1; // 3
const OFF_Q38_GQA_SDEC: usize = OFF_Q38_GQA_DEC_S2 + 3; // 3
const OFF_Q38_GQA_SDEC_S1: usize = OFF_Q38_GQA_SDEC + 3; // 1
const OFF_Q38_GQA_SDEC_S1_SUB4: usize = OFF_Q38_GQA_SDEC_S1 + 1; // 1
const OFF_Q38_GQA_USM_SDEC: usize = OFF_Q38_GQA_SDEC_S1_SUB4 + 1; // 3
const OFF_Q38_GQA_USM_SDEC_S1: usize = OFF_Q38_GQA_USM_SDEC + 3; // 1
const OFF_Q38_GQA_USM_SDEC_S1_SUB4: usize = OFF_Q38_GQA_USM_SDEC_S1 + 1; // 1
const OFF_Q38_GQA_PRE: usize = OFF_Q38_GQA_USM_SDEC_S1_SUB4 + 1; // 3

const OFF_RMS_FAST: usize = OFF_Q38_GQA_PRE + 3; // 4
const OFF_RMS_GEN: usize = OFF_RMS_FAST + 4; // 1
const OFF_RESIDUAL_ADD: usize = OFF_RMS_GEN + 1; // 1
const OFF_FUSED_QKNORM: usize = OFF_RESIDUAL_ADD + 1; // 4
const OFF_CAPTURE_AUX: usize = OFF_FUSED_QKNORM + 4; // 1
const OFF_EAGLE3_DUAL_FAST: usize = OFF_CAPTURE_AUX + 1; // 4
const OFF_EAGLE3_DUAL_GEN: usize = OFF_EAGLE3_DUAL_FAST + 4; // 1

const OFF_EMBED_LOOKUP: usize = OFF_EAGLE3_DUAL_GEN + 1; // 1
const OFF_ARGMAX_F16: usize = OFF_EMBED_LOOKUP + 1; // 1
const OFF_ARGMAX_F16_S1: usize = OFF_ARGMAX_F16 + 1; // 1
const OFF_ARGMAX_F16_S2: usize = OFF_ARGMAX_F16_S1 + 1; // 1
const OFF_F16_TO_F32_V8: usize = OFF_ARGMAX_F16_S2 + 1; // 1
const OFF_F16_TO_F32_SC: usize = OFF_F16_TO_F32_V8 + 1; // 1
const OFF_Q8_LM_VERIFY: usize = OFF_F16_TO_F32_SC + 1; // 14
const OFF_Q8_LM_SLM: usize = OFF_Q8_LM_VERIFY + 14; // 2
const OFF_Q8_G128_LINEAR: usize = OFF_Q8_LM_SLM + 2; // 4
const OFF_Q8_G128_LINEAR_VERIFY: usize = OFF_Q8_G128_LINEAR + 4; // 28
const OFF_Q8_G128_DPAS_PREFILL_SLM: usize = OFF_Q8_G128_LINEAR_VERIFY + 28; // 1
const OFF_Q8_G128_GATE_UP_SILU: usize = OFF_Q8_G128_DPAS_PREFILL_SLM + 1; // 4

const OFF_TOPK64_F16: usize = OFF_Q8_G128_GATE_UP_SILU + 4; // 1
const OFF_TOPK64_F32: usize = OFF_TOPK64_F16 + 1; // 1
const OFF_DF2_KV_APP: usize = OFF_TOPK64_F32 + 1; // 1
const OFF_DF2_RMS: usize = OFF_DF2_KV_APP + 1; // 3
const OFF_DF2_CONV_PROJ: usize = OFF_DF2_RMS + 3; // 8
const OFF_DF2_RMS_CONV: usize = OFF_DF2_CONV_PROJ + 8; // 8
const OFF_DF2_QKV_ATTN: usize = OFF_DF2_RMS_CONV + 8; // 1
const OFF_DF2_CONV_FIN: usize = OFF_DF2_QKV_ATTN + 1; // 6
const OFF_DF2_TOPK_S1: usize = OFF_DF2_CONV_FIN + 6; // 2
const OFF_DF2_TOPK_S2: usize = OFF_DF2_TOPK_S1 + 2; // 2
const OFF_DF2_SEL_GATES: usize = OFF_DF2_TOPK_S2 + 2; // 1

const OFF_FLASH_SLM: usize = OFF_DF2_SEL_GATES + 1; // 6
const OFF_FLASH_GRP: usize = OFF_FLASH_SLM + 6; // 6
const OFF_FLASH_XMX: usize = OFF_FLASH_GRP + 6; // 2

const OFF_INK_DEC: usize = OFF_FLASH_XMX + 2; // 8
const OFF_INK_VER: usize = OFF_INK_DEC + 8; // 8
const OFF_INK_DEC_Q8: usize = OFF_INK_VER + 8; // 8
const OFF_INK_VER_Q8: usize = OFF_INK_DEC_Q8 + 8; // 8
const OFF_NVFP4_GEMV: usize = OFF_INK_VER_Q8 + 8; // 5
const OFF_NVFP4_VER: usize = OFF_NVFP4_GEMV + 5; // 28 (M=2..8 x SK=1,2,4,8)
const OFF_NVFP4_PRE: usize = OFF_NVFP4_VER + 28; // 1
const OFF_MOE_NVFP4_GU: usize = OFF_NVFP4_PRE + 1; // 6
const OFF_MOE_NVFP4_DN: usize = OFF_MOE_NVFP4_GU + 6; // 3
const OFF_MOE_NVFP4_DN_SCONV: usize = OFF_MOE_NVFP4_DN + 3; // 3
const OFF_MOE_NVFP4_GU_GRP: usize = OFF_MOE_NVFP4_DN_SCONV + 3; // 2
const OFF_MOE_NVFP4_DN_GRP: usize = OFF_MOE_NVFP4_GU_GRP + 2; // 1
const OFF_MOE_MXFP4_GU: usize = OFF_MOE_NVFP4_DN_GRP + 1; // 3
const OFF_MOE_MXFP4_DN: usize = OFF_MOE_MXFP4_GU + 3; // 3
const OFF_MOE_MXFP4_GU_GRP: usize = OFF_MOE_MXFP4_DN + 3; // 1
const OFF_MOE_MXFP4_DN_GRP: usize = OFF_MOE_MXFP4_GU_GRP + 1; // 1
const OFF_GPT_OSS_ROUTER: usize = OFF_MOE_MXFP4_DN_GRP + 1; // 1
const OFF_QKV_BIAS_ROPE_64: usize = OFF_GPT_OSS_ROUTER + 1; // 1
const OFF_GQA64_SINK_DEC: usize = OFF_QKV_BIAS_ROPE_64 + 1; // 4
const OFF_GQA64_SINK_PRE: usize = OFF_GQA64_SINK_DEC + 4; // 1
const OFF_ADD_BIAS_RES_F16: usize = OFF_GQA64_SINK_PRE + 1; // 1
const OFF_ZERO_PAD_ROWS_F16: usize = OFF_ADD_BIAS_RES_F16 + 1; // 1
const OFF_MLA_ROPE_KV_WRITE: usize = OFF_ZERO_PAD_ROWS_F16 + 1; // 1
const OFF_MLA_ABSORB_Q: usize = OFF_MLA_ROPE_KV_WRITE + 1; // 1
const OFF_MLA_ABSORBED_DEC: usize = OFF_MLA_ABSORB_Q + 1; // 2
const OFF_MLA_SPLIT_REDUCE: usize = OFF_MLA_ABSORBED_DEC + 2; // 1
const OFF_MLA_EXPAND_V: usize = OFF_MLA_SPLIT_REDUCE + 1; // 2
const OFF_MLA_FLASH_PREFILL: usize = OFF_MLA_EXPAND_V + 2; // 1
const OFF_MLA_ROUTER_NOAUX: usize = OFF_MLA_FLASH_PREFILL + 1; // 1
const OFF_MLA_ROUTER_LOGITS_M1: usize = OFF_MLA_ROUTER_NOAUX + 1; // 1
const OFF_MLA_ROUTER_SELECT_M1: usize = OFF_MLA_ROUTER_LOGITS_M1 + 1; // 1
const OFF_MLA_SILU_MUL: usize = OFF_MLA_ROUTER_SELECT_M1 + 1; // 1
const OFF_MLA_DEQUANT_C_KV: usize = OFF_MLA_SILU_MUL + 1; // 1
const OFF_MLA_UNABSORBED_PREFILL_SLAB: usize = OFF_MLA_DEQUANT_C_KV + 1; // 2

pub(crate) const HOT_KERNEL_COUNT: usize = OFF_MLA_UNABSORBED_PREFILL_SLAB + 2;

impl HotKernel {
    #[inline]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::W4a16GemvSlm { sk_idx, split } => {
                OFF_W4A16_GEMV_SLM + sk_idx * 2 + split as usize
            }
            Self::W4a16GemvHcInject { sk_idx } => OFF_W4A16_GEMV_HC_INJECT + sk_idx,
            Self::W4a16M2HcInject { sk_idx } => OFF_W4A16_M2_HC_INJECT + sk_idx,
            Self::W4a16MbHcInject { m_idx, sk_idx } => OFF_W4A16_MB_HC_INJECT + m_idx * 5 + sk_idx,
            Self::W4a16DpasVerify {
                m_idx,
                sk_idx,
                split,
            } => OFF_W4A16_DPAS_VERIFY + (m_idx * 5 + sk_idx) * 2 + split as usize,
            Self::W4a16DpasPrefill { split } => OFF_W4A16_DPAS_PREFILL + split as usize,
            Self::W4a16DpasPrefillSlm { split } => OFF_W4A16_DPAS_PREFILL_SLM + split as usize,
            Self::FusedGateUpSiluM1 { sk_idx } => OFF_FUSED_SILU_M1 + sk_idx,
            Self::FusedGateUpSiluVerify { m_idx, sk8 } => {
                OFF_FUSED_SILU_VERIFY + m_idx * 2 + sk8 as usize
            }
            Self::FusedGateUpSiluVerifyM2Sk16 => OFF_FUSED_SILU_VERIFY_M2_SK16,
            Self::FusedGateUpSiluPrefillSlm => OFF_FUSED_SILU_PREFILL_SLM,
            Self::FusedGateUpSiluDpas => OFF_FUSED_SILU_DPAS,

            Self::MoeW3a16GateUpSwiglu { sk_idx, softcap } => {
                OFF_MOE_W3_GU + sk_idx * 2 + softcap as usize
            }
            Self::MoeW3a16DownAccum { sk_idx } => OFF_MOE_W3_DN + sk_idx,
            Self::MoeW3a16GateUpSwigluXmx { softcap } => OFF_MOE_W3_GU_XMX + softcap as usize,
            Self::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap } => {
                OFF_MOE_W3_GU_GRP + sk_idx * 2 + softcap as usize
            }
            Self::MoeW3a16DownGroupedXmxStage1 => OFF_MOE_W3_DN_XMX,
            Self::MoeW3a16DownGroupedStage1 { sk_idx } => OFF_MOE_W3_DN_GRP + sk_idx,
            Self::MoeW3a16DownReduceStage2 { vec64 } => OFF_MOE_W3_DN_RED + vec64 as usize,

            Self::MoeW4a16DownAccum { sk_idx } => OFF_MOE_W4_DN + sk_idx,
            Self::MoeW4a16DownAccumHcInject { sk_idx } => OFF_MOE_W4_DN_HC_INJ + sk_idx,
            Self::MoeBuildHotPackDev => OFF_MOE_BUILD_PACK,
            Self::MoeBuildBatchHotMetaDev => OFF_MOE_BUILD_META,
            Self::MoeBuildPrefillHotMetaDev => OFF_MOE_BUILD_PREFILL_META,
            Self::MoeW4a16GateUpSwiglu { sk_idx, softcap } => {
                OFF_MOE_W4_GU + sk_idx * 2 + softcap as usize
            }
            Self::MoeW4a16GateUpSwigluXmx { softcap } => OFF_MOE_W4_GU_XMX + softcap as usize,
            Self::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap } => {
                OFF_MOE_W4_GU_GRP + sk_idx * 2 + softcap as usize
            }
            Self::MoeW4a16DownGroupedXmxStage1 => OFF_MOE_W4_DN_XMX,
            Self::MoeW4a16DownGroupedStage1 { sk_idx } => OFF_MOE_W4_DN_GRP + sk_idx,
            Self::MoeW4a16DownReduceStage2 { vec64 } => OFF_MOE_W4_DN_RED + vec64 as usize,
            Self::MoeW4a16DownReduceStage2HcInject { vec64 } => {
                OFF_MOE_W4_DN_RED_HC_INJ + vec64 as usize
            }
            Self::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx } => {
                OFF_MOE_W4_DN_RED_HC_INJ_SH + sk_idx
            }
            Self::MoeW4a16DownM2HcInject { sk_idx } => OFF_MOE_W4_DN_M2_HC_INJ + sk_idx,
            Self::MoeW4a16DownMbHcInject { m_idx, sk_idx } => {
                OFF_MOE_W4_DN_MB_HC_INJ + m_idx * 3 + sk_idx
            }

            Self::Dhc4FusedNormDownSilu { m_idx, st10 } => {
                OFF_DHC4_DOWN + m_idx * 2 + st10 as usize
            }
            Self::Dhc4FusedUpGatedMix { m_idx, sk_idx } => OFF_DHC4_UP + m_idx * 3 + sk_idx,
            Self::Dhc4Q8FusedNormDownSilu { m_idx, st10 } => {
                OFF_DHC4_Q8_DOWN + m_idx * 2 + st10 as usize
            }
            Self::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx } => OFF_DHC4_Q8_UP + m_idx * 3 + sk_idx,
            Self::HcInputMix => OFF_HC_INPUT_MIX,
            Self::HcBlockInject => OFF_HC_BLOCK_INJ,
            Self::HcDualBlockInject {
                chunk64,
                has_res,
                has_b,
            } => OFF_HC_DUAL_INJ + (chunk64 as usize) * 4 + (has_res as usize) * 2 + has_b as usize,
            Self::Dhc4StreamRmsnormInjectPost => OFF_DHC_RMS,
            Self::DhcSiluPad => OFF_DHC_SILU_PAD,
            Self::DhcGatedMix => OFF_DHC_GATED_MIX,
            Self::GdnAbProjF16 { cm_idx, k40 } => OFF_GDN_AB + cm_idx * 2 + k40 as usize,
            Self::MoeRouter512TopkStage1 { m_idx } => OFF_ROUTER_S1 + m_idx,
            Self::MoeRouter512TopkStage2 { m_idx } => OFF_ROUTER_S2 + m_idx,
            Self::MoeRouter512TopkM2Stage2Meta => OFF_ROUTER_M2_S2_META,
            Self::MoeRouter512TopkMbStage2Meta { m_idx } => OFF_ROUTER_MB_S2_META + m_idx,
            Self::MoeRouter512TopkPrefillStage1 => OFF_ROUTER_PREFILL_S1,
            Self::MoeRouter512TopkPrefillStage2 => OFF_ROUTER_PREFILL_S2,
            Self::MoeRouterStage1WithSharedGu { m_idx } => OFF_ROUTER_S1_SHARED_GU + m_idx,
            Self::MoeRouterStage1SharedGuGateM1 => OFF_ROUTER_S1_SHARED_GU_GATE_M1,
            Self::MoeRouterStage2Fast256M1 => OFF_ROUTER_S2_FAST_256_M1,
            Self::MoeRouterStage2Fast512M1 => OFF_ROUTER_S2_FAST_512_M1,
            Self::RealPleGateConvAdd => OFF_REAL_PLE,
            Self::QsaIndexerPrepQk => OFF_QSA_PREP,
            Self::QsaIndexerPrepQkBatched => OFF_QSA_PREP_BAT,
            Self::QsaIndexerScoreTopkStage1 => OFF_QSA_SCORE_S1,
            Self::QsaIndexerScoreTopkStage2 => OFF_QSA_SCORE_S2,
            Self::QsaIndexerScoreTopkBatchedStage1 => OFF_QSA_SCORE_BAT_S1,
            Self::QsaIndexerScoreTopkBatchedStage2 => OFF_QSA_SCORE_BAT_S2,

            Self::GdnConv1dSilu { has_bias } => OFF_GDN_CONV + has_bias as usize,
            Self::GdnAbConv1dSiluFused { m_idx, has_bias } => {
                OFF_GDN_AB_CONV_FUSED + m_idx * 2 + has_bias as usize
            }
            Self::GdnRecurrentM1 { gate_idx } => OFF_GDN_REC_M1 + gate_idx,
            Self::GdnRecurrentM2PingPong { gate_idx } => OFF_GDN_REC_M2_PP + gate_idx,
            Self::GdnRecurrentBatched { gate_idx } => OFF_GDN_REC_BAT + gate_idx,
            Self::GdnRecurrentBatchedPingPong { gate_idx } => OFF_GDN_REC_BAT_PP + gate_idx,
            Self::GdnStateCopy => OFF_GDN_STATE_CPY,
            Self::GdnChunkedPrefillStageA { gate_idx } => OFF_GDN_CHUNK_A + gate_idx,
            Self::GdnChunkedPrefillStageB { gate_idx } => OFF_GDN_CHUNK_B + gate_idx,
            Self::GdnRestoreAndReplay36l => OFF_GDN_RESTORE_36L,

            Self::PropeKvwrite { has_qk_norm } => OFF_Q38_QKNORM + has_qk_norm as usize,
            Self::PropeKvwriteWithIdx { has_qk_norm } => OFF_Q38_QKNORM_IDX + has_qk_norm as usize,
            Self::Gqa256Decode { gate_idx } => OFF_Q38_GQA_DEC + gate_idx,
            Self::Gqa256DecodeSplitS1 => OFF_Q38_GQA_DEC_S1,
            Self::Gqa256DecodeSplitS1Sub4 => OFF_Q38_GQA_DEC_S1_SUB4,
            Self::Gqa256DecodeSplitS2 { gate_idx } => OFF_Q38_GQA_DEC_S2 + gate_idx,
            Self::Gqa256SparseDecode { gate_idx } => OFF_Q38_GQA_SDEC + gate_idx,
            Self::Gqa256SparseDecodeSplitS1 => OFF_Q38_GQA_SDEC_S1,
            Self::Gqa256SparseDecodeSplitS1Sub4 => OFF_Q38_GQA_SDEC_S1_SUB4,
            Self::Gqa256UsmSparseDecode { gate_idx } => OFF_Q38_GQA_USM_SDEC + gate_idx,
            Self::Gqa256UsmSparseDecodeSplitS1 => OFF_Q38_GQA_USM_SDEC_S1,
            Self::Gqa256UsmSparseDecodeSplitS1Sub4 => OFF_Q38_GQA_USM_SDEC_S1_SUB4,
            Self::Gqa256Prefill { gate_idx } => OFF_Q38_GQA_PRE + gate_idx,

            Self::RmsnormFast { idx } => OFF_RMS_FAST + idx,
            Self::RmsnormGeneric => OFF_RMS_GEN,
            Self::ResidualAddF16 => OFF_RESIDUAL_ADD,
            Self::FusedQknormRopeKvwrite { has_qk_norm, is_q4 } => {
                OFF_FUSED_QKNORM + (has_qk_norm as usize) * 2 + is_q4 as usize
            }
            Self::CaptureAuxSlice => OFF_CAPTURE_AUX,
            Self::Eagle3DualRmsnormConcatFast { idx } => OFF_EAGLE3_DUAL_FAST + idx,
            Self::Eagle3DualRmsnormConcatGeneric => OFF_EAGLE3_DUAL_GEN,

            Self::EmbedLookup => OFF_EMBED_LOOKUP,
            Self::GpuArgmaxF16Single => OFF_ARGMAX_F16,
            Self::GpuArgmaxF16Stage1 => OFF_ARGMAX_F16_S1,
            Self::GpuArgmaxF16Stage2 => OFF_ARGMAX_F16_S2,
            Self::F16ToF32Vec8 => OFF_F16_TO_F32_V8,
            Self::F16ToF32Scalar => OFF_F16_TO_F32_SC,
            Self::Q8LmHeadVerify { m_idx, sk4 } => OFF_Q8_LM_VERIFY + m_idx * 2 + sk4 as usize,
            Self::Q8LmHeadSlm { sk4 } => OFF_Q8_LM_SLM + sk4 as usize,
            Self::Q8G128LinearF16 { split_k_idx } => OFF_Q8_G128_LINEAR + split_k_idx,
            Self::Q8G128LinearF16Verify { m_idx, split_k_idx } => {
                OFF_Q8_G128_LINEAR_VERIFY + m_idx * 4 + split_k_idx
            }
            Self::Q8G128DpasPrefillSlm => OFF_Q8_G128_DPAS_PREFILL_SLM,
            Self::Q8G128GateUpSiluF16 { split_k_idx } => OFF_Q8_G128_GATE_UP_SILU + split_k_idx,

            Self::GpuTopk64LogitsF16 => OFF_TOPK64_F16,
            Self::GpuTopk64LogitsF32 => OFF_TOPK64_F32,
            Self::Dflash2KvAppend => OFF_DF2_KV_APP,
            Self::Dflash2RmsnormF32ToF16 { idx } => OFF_DF2_RMS + idx,
            Self::Dflash2FusedConvProjPrep { b_idx } => OFF_DF2_CONV_PROJ + b_idx,
            Self::Dflash2FusedRmsnormConvPrep { b_idx } => OFF_DF2_RMS_CONV + b_idx,
            Self::Dflash2FusedQkvBidirAttnDev => OFF_DF2_QKV_ATTN,
            Self::Dflash2FusedConvFinishRmsnorm { idx, has_conv } => {
                OFF_DF2_CONV_FIN + idx * 2 + has_conv as usize
            }
            Self::Dflash2TopkCandidatesStage1 { is_f16 } => OFF_DF2_TOPK_S1 + is_f16 as usize,
            Self::Dflash2TopkCandidatesStage2 { is_f16 } => OFF_DF2_TOPK_S2 + is_f16 as usize,
            Self::Dflash2SelectorGates => OFF_DF2_SEL_GATES,

            Self::GqaFlashDecodingSlm { sk_idx, is_q4 } => {
                OFF_FLASH_SLM + sk_idx * 2 + is_q4 as usize
            }
            Self::GqaGroupFlashDecoding { gqa_idx, is_q4 } => {
                OFF_FLASH_GRP + gqa_idx * 2 + is_q4 as usize
            }
            Self::GqaXmxPrefill128 { is_q4 } => OFF_FLASH_XMX + is_q4 as usize,

            Self::SwaAttnDecode { sk_idx, use_proj } => {
                OFF_INK_DEC + sk_idx * 2 + use_proj as usize
            }
            Self::SwaAttnVerify { sk_idx, use_proj } => {
                OFF_INK_VER + sk_idx * 2 + use_proj as usize
            }
            Self::SwaAttnDecodeQ8 { sk_idx, use_proj } => {
                OFF_INK_DEC_Q8 + sk_idx * 2 + use_proj as usize
            }
            Self::SwaAttnVerifyQ8 { sk_idx, use_proj } => {
                OFF_INK_VER_Q8 + sk_idx * 2 + use_proj as usize
            }
            Self::Nvfp4GemvSlm { sk_idx } => OFF_NVFP4_GEMV + sk_idx,
            Self::Nvfp4DpasVerify { m_idx, sk_idx } => OFF_NVFP4_VER + m_idx * 4 + sk_idx,
            Self::Nvfp4DpasPrefill => OFF_NVFP4_PRE,
            Self::MoeNvfp4GateUpSwiglu { sk_idx, softcap } => {
                OFF_MOE_NVFP4_GU + sk_idx * 2 + softcap as usize
            }
            Self::MoeNvfp4DownAccum { sk_idx } => OFF_MOE_NVFP4_DN + sk_idx,
            Self::MoeNvfp4DownSconvRes { sk_idx } => OFF_MOE_NVFP4_DN_SCONV + sk_idx,
            Self::MoeNvfp4GateUpSwigluGrouped { softcap } => {
                OFF_MOE_NVFP4_GU_GRP + softcap as usize
            }
            Self::MoeNvfp4DownGroupedStage1 => OFF_MOE_NVFP4_DN_GRP,
            Self::MoeMxfp4GateUpSwiglu { sk_idx } => OFF_MOE_MXFP4_GU + sk_idx,
            Self::MoeMxfp4DownAccum { sk_idx } => OFF_MOE_MXFP4_DN + sk_idx,
            Self::MoeMxfp4GateUpSwigluGrouped => OFF_MOE_MXFP4_GU_GRP,
            Self::MoeMxfp4DownGroupedStage1 => OFF_MOE_MXFP4_DN_GRP,
            Self::GptOssRouterTopk => OFF_GPT_OSS_ROUTER,
            Self::QkvBiasRopeKvwrite64 => OFF_QKV_BIAS_ROPE_64,
            Self::Gqa64SinkDecode { sk_idx } => OFF_GQA64_SINK_DEC + sk_idx,
            Self::Gqa64SinkPrefill => OFF_GQA64_SINK_PRE,
            Self::AddBiasResidualF16 => OFF_ADD_BIAS_RES_F16,
            Self::ZeroPadRowsF16 => OFF_ZERO_PAD_ROWS_F16,
            Self::MlaRopeKvWrite => OFF_MLA_ROPE_KV_WRITE,
            Self::MlaAbsorbQ => OFF_MLA_ABSORB_Q,
            Self::MlaAbsorbedDecode { single_split } => {
                OFF_MLA_ABSORBED_DEC + single_split as usize
            }
            Self::MlaSplitReduce => OFF_MLA_SPLIT_REDUCE,
            Self::MlaExpandV { is_q8 } => OFF_MLA_EXPAND_V + is_q8 as usize,
            Self::MlaFlashPrefill => OFF_MLA_FLASH_PREFILL,
            Self::MlaRouterNoAuxTc => OFF_MLA_ROUTER_NOAUX,
            Self::MlaRouterLogitsM1 => OFF_MLA_ROUTER_LOGITS_M1,
            Self::MlaRouterSelectM1 => OFF_MLA_ROUTER_SELECT_M1,
            Self::MlaSiluMulF16 => OFF_MLA_SILU_MUL,
            Self::MlaDequantCKv => OFF_MLA_DEQUANT_C_KV,
            Self::MlaUnabsorbedFlashPrefillSlab { is_d128 } => {
                OFF_MLA_UNABSORBED_PREFILL_SLAB + is_d128 as usize
            }
        }
    }

    /// Map a W4A16 split-K factor (`1 | 2 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn w4a16_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            8 => Some(3),
            16 => Some(4),
            _ => None,
        }
    }

    /// Map a MoE gate-up split-K factor (`1 | 4 | 8`) to its compact table index.
    #[inline]
    pub const fn moe_gu_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            4 => Some(1),
            8 => Some(2),
            _ => None,
        }
    }

    /// Map a MoE down-projection split-K factor (`1 | 2 | 4`) to its compact table index.
    #[inline]
    pub const fn moe_dn_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            _ => None,
        }
    }

    /// Map a grouped MoE down-projection split-K factor (`1 | 2 | 4 | 5`) to its compact table index.
    #[inline]
    pub const fn moe_dn_grp_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            5 => Some(3),
            _ => None,
        }
    }

    /// Map a fused M=1 gate-up SiLU split-K factor (`1 | 2 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn silu_m1_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            8 => Some(3),
            16 => Some(4),
            _ => None,
        }
    }

    /// Map an Inkling attention split-K factor (`1 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn inkling_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            4 => Some(1),
            8 => Some(2),
            16 => Some(3),
            _ => None,
        }
    }

    /// Map a `Q8_0_G128` linear split-K factor (`1 | 2 | 4 | 8`) to its compact table index.
    #[inline]
    pub const fn q8_linear_sk_idx(sk: i32) -> Option<usize> {
        match sk {
            1 => Some(0),
            2 => Some(1),
            4 => Some(2),
            8 => Some(3),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
