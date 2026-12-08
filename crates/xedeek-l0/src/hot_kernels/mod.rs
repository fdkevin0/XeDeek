//! Pre-resolved hot [`Kernel`] table populated once at
//! [`KernelCatalog`](crate::catalog::KernelCatalog) load time.
//!
//! Eliminates per-dispatch `format!()` heap allocations and linear substring
//! scans across `ordered_names` on the hot inference path.

use crate::module::Kernel;
use crate::unit::KernelUnit;

const SK_W4A16: [i32; 5] = [1, 2, 4, 8, 16];
const SK_MOE_GU: [i32; 3] = [1, 4, 8];
const SK_MOE_DN: [i32; 3] = [1, 2, 4];
const SK_MOE_DN_GRP: [i32; 4] = [1, 2, 4, 5];
const SK_SILU_M1: [i32; 5] = [1, 2, 4, 8, 16];
const SK_FLASH: [i32; 3] = [1, 8, 16];
const GQA_FLASH: [i32; 3] = [2, 4, 5];
const SK_INKLING: [i32; 4] = [1, 4, 8, 16];
const SK_Q8_LINEAR: [i32; 4] = [1, 2, 4, 8];
const RMS_FAST: [(i32, i32); 4] = [(16, 1), (32, 1), (64, 1), (64, 2)];
const DF2_RMS_FAST: [(i32, i32); 3] = [(32, 1), (64, 1), (64, 2)];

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
    Gqa256DecodeSplitS2 {
        gate_idx: usize,
    },
    Gqa256SparseDecode {
        gate_idx: usize,
    },
    Gqa256UsmSparseDecode {
        gate_idx: usize,
    },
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
const OFF_REAL_PLE: usize = OFF_ROUTER_S2_FAST_256_M1 + 1; // 1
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
const OFF_Q38_QKNORM: usize = 376; // 2
const _: () = assert!(OFF_Q38_QKNORM == OFF_GDN_RESTORE_36L + 1);
const OFF_Q38_QKNORM_IDX: usize = OFF_Q38_QKNORM + 2; // 2
const OFF_Q38_GQA_DEC: usize = OFF_Q38_QKNORM_IDX + 2; // 3
const OFF_Q38_GQA_DEC_S1: usize = OFF_Q38_GQA_DEC + 3; // 1
const OFF_Q38_GQA_DEC_S2: usize = OFF_Q38_GQA_DEC_S1 + 1; // 3
const OFF_Q38_GQA_SDEC: usize = OFF_Q38_GQA_DEC_S2 + 3; // 3
const OFF_Q38_GQA_USM_SDEC: usize = OFF_Q38_GQA_SDEC + 3; // 3
const OFF_Q38_GQA_PRE: usize = OFF_Q38_GQA_USM_SDEC + 3; // 3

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
            Self::Gqa256DecodeSplitS2 { gate_idx } => OFF_Q38_GQA_DEC_S2 + gate_idx,
            Self::Gqa256SparseDecode { gate_idx } => OFF_Q38_GQA_SDEC + gate_idx,
            Self::Gqa256UsmSparseDecode { gate_idx } => OFF_Q38_GQA_USM_SDEC + gate_idx,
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

#[derive(Clone, Copy)]
struct KernelMeta<'a> {
    idx: usize,
    name: &'a str,
    simd_size: u32,
    slm_size: u32,
}

fn find_in_meta<F>(
    units: &[Vec<KernelMeta<'_>>; KernelUnit::ALL.len()],
    unit: KernelUnit,
    mut pred: F,
) -> Option<(u8, u16)>
where
    F: FnMut(KernelMeta<'_>) -> bool,
{
    let uid = unit.id() as usize;
    for &m in &units[uid] {
        if pred(m) {
            return Some((uid as u8, m.idx as u16));
        }
    }
    None
}

#[inline]
fn is_esimd_sub(m: KernelMeta<'_>, sub: &str) -> bool {
    m.simd_size == 1 && m.name.contains(sub)
}

pub(crate) fn build_hot_kernel_table(
    units: &[&[Kernel]; KernelUnit::ALL.len()],
) -> Vec<Option<(u8, u16)>> {
    let meta: [Vec<KernelMeta<'_>>; KernelUnit::ALL.len()] = std::array::from_fn(|uid| {
        units[uid]
            .iter()
            .enumerate()
            .map(|(idx, k)| KernelMeta {
                idx,
                name: k.name(),
                simd_size: k.execution_env().simd_size,
                slm_size: k.execution_env().slm_size,
            })
            .collect()
    });
    resolve_hot_table_from_meta(&meta)
}

fn resolve_hot_table_from_meta(
    units: &[Vec<KernelMeta<'_>>; KernelUnit::ALL.len()],
) -> Vec<Option<(u8, u16)>> {
    let mut table = vec![None; HOT_KERNEL_COUNT];
    let mut set =
        |key: HotKernel, unit: KernelUnit, pred: &mut dyn FnMut(KernelMeta<'_>) -> bool| {
            table[key.index()] = find_in_meta(units, unit, pred);
        };

    // 1. W4a16Gemv
    for (sk_idx, sk) in SK_W4A16.into_iter().enumerate() {
        let hc1 = format!("launch_w4a16_gemv_hc_inject_slmILi{sk}EE");
        set(
            HotKernel::W4a16GemvHcInject { sk_idx },
            KernelUnit::W4a16Gemv,
            &mut |k| is_esimd_sub(k, &hc1),
        );
        let hc2 = format!("launch_w4a16_m2_hc_inject_slmILi{sk}EE");
        set(
            HotKernel::W4a16M2HcInject { sk_idx },
            KernelUnit::W4a16Gemv,
            &mut |k| is_esimd_sub(k, &hc2),
        );
        for (m_idx, m_val) in [3, 4].into_iter().enumerate() {
            let hcb = format!("launch_w4a16_mb_hc_inject_slmILi{m_val}ELi{sk}EE");
            set(
                HotKernel::W4a16MbHcInject { m_idx, sk_idx },
                KernelUnit::W4a16Gemv,
                &mut |k| is_esimd_sub(k, &hcb),
            );
        }
        for split in [false, true] {
            let pat = format!(
                "launch_w4a16_gemv_slmILi{sk}E{}",
                if split { "Lb1E" } else { "Lb0E" }
            );
            set(
                HotKernel::W4a16GemvSlm { sk_idx, split },
                KernelUnit::W4a16Gemv,
                &mut |k| is_esimd_sub(k, &pat),
            );
            for m_idx in 0..8 {
                let m = m_idx + 1;
                let vpat = format!(
                    "launch_w4a16_dpas_verify_slmILi{m}ELi{sk}E{}",
                    if split { "Lb1E" } else { "Lb0E" }
                );
                set(
                    HotKernel::W4a16DpasVerify {
                        m_idx,
                        sk_idx,
                        split,
                    },
                    KernelUnit::W4a16Gemv,
                    &mut |k| is_esimd_sub(k, &vpat),
                );
            }
        }
    }
    for split in [false, true] {
        let p = format!("launch_w4a16_dpas_prefillILb{}E", usize::from(split));
        set(
            HotKernel::W4a16DpasPrefill { split },
            KernelUnit::W4a16Gemv,
            &mut |k| is_esimd_sub(k, &p),
        );
        let ps = format!("launch_w4a16_dpas_prefill_slmILb{}E", usize::from(split));
        set(
            HotKernel::W4a16DpasPrefillSlm { split },
            KernelUnit::W4a16Gemv,
            &mut |k| is_esimd_sub(k, &ps),
        );
    }
    for (sk_idx, sk) in SK_SILU_M1.into_iter().enumerate() {
        let pat = format!("launch_fused_gate_up_silu_m1ILi{sk}EE");
        set(
            HotKernel::FusedGateUpSiluM1 { sk_idx },
            KernelUnit::W4a16Gemv,
            &mut |k| is_esimd_sub(k, &pat),
        );
    }
    for m_idx in 0..7 {
        let m = m_idx + 2;
        for (sk8, sk) in [(false, 4), (true, 8)] {
            let pat = format!("launch_fused_gate_up_silu_verify_slmILi{m}ELi{sk}EE");
            set(
                HotKernel::FusedGateUpSiluVerify { m_idx, sk8 },
                KernelUnit::W4a16Gemv,
                &mut |k| is_esimd_sub(k, &pat),
            );
        }
    }
    set(
        HotKernel::FusedGateUpSiluVerifyM2Sk16,
        KernelUnit::W4a16Gemv,
        &mut |k| is_esimd_sub(k, "launch_fused_gate_up_silu_verify_slmILi2ELi16EE"),
    );
    set(
        HotKernel::FusedGateUpSiluPrefillSlm,
        KernelUnit::W4a16Gemv,
        &mut |k| is_esimd_sub(k, "launch_fused_gate_up_silu_prefill_slmERN"),
    );
    set(
        HotKernel::FusedGateUpSiluDpas,
        KernelUnit::W4a16Gemv,
        &mut |k| is_esimd_sub(k, "launch_fused_gate_up_silu_dpasERN"),
    );

    // 2. MoeW3a16 & MoeW4a16
    for (sk_idx, sk) in SK_MOE_GU.into_iter().enumerate() {
        for softcap in [false, true] {
            let tag = if softcap { "Lb1" } else { "Lb0" };
            let p3 = format!("launch_moe_w3a16_gate_up_swiglu_implILi{sk}E{tag}E");
            set(
                HotKernel::MoeW3a16GateUpSwiglu { sk_idx, softcap },
                KernelUnit::MoeW3a16,
                &mut |k| is_esimd_sub(k, &p3),
            );
            let g3 = format!("launch_moe_w3a16_gate_up_swiglu_grouped_implILi{sk}E{tag}EE");
            set(
                HotKernel::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap },
                KernelUnit::MoeW3a16,
                &mut |k| is_esimd_sub(k, &g3),
            );
            let p4 = format!(
                "launch_moe_gate_up_swiglu_implILi{sk}ELb{}EE",
                usize::from(softcap)
            );
            set(
                HotKernel::MoeW4a16GateUpSwiglu { sk_idx, softcap },
                KernelUnit::MoeW4a16,
                &mut |k| is_esimd_sub(k, &p4),
            );
            let g4 = format!("launch_moe_gate_up_swiglu_grouped_implILi{sk}E{tag}EE");
            set(
                HotKernel::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap },
                KernelUnit::MoeW4a16,
                &mut |k| is_esimd_sub(k, &g4),
            );
        }
    }
    for softcap in [false, true] {
        let tag = if softcap { "Lb1" } else { "Lb0" };
        let x3 = format!("launch_moe_w3a16_gate_up_swiglu_xmx_implI{tag}EE");
        set(
            HotKernel::MoeW3a16GateUpSwigluXmx { softcap },
            KernelUnit::MoeW3a16,
            &mut |k| is_esimd_sub(k, &x3),
        );
        let x4 = format!("launch_moe_w4a16_gate_up_swiglu_xmx_implI{tag}EE");
        set(
            HotKernel::MoeW4a16GateUpSwigluXmx { softcap },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &x4),
        );
    }
    for (sk_idx, sk) in SK_MOE_DN.into_iter().enumerate() {
        let d3 = format!("launch_moe_w3a16_down_accum_implILi{sk}EE");
        set(
            HotKernel::MoeW3a16DownAccum { sk_idx },
            KernelUnit::MoeW3a16,
            &mut |k| is_esimd_sub(k, &d3),
        );
        let dg3 = format!("launch_moe_w3a16_down_grouped_stage1ILi{sk}EE");
        set(
            HotKernel::MoeW3a16DownGroupedStage1 { sk_idx },
            KernelUnit::MoeW3a16,
            &mut |k| is_esimd_sub(k, &dg3),
        );
        let d4 = format!("launch_moe_down_accum_implILi{sk}EE");
        set(
            HotKernel::MoeW4a16DownAccum { sk_idx },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &d4),
        );
        let d4_hc = format!("launch_moe_down_accum_hc_inject_implILi{sk}EE");
        set(
            HotKernel::MoeW4a16DownAccumHcInject { sk_idx },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &d4_hc),
        );
        let d4_red_sh =
            format!("launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi{sk}EE");
        set(
            HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &d4_red_sh),
        );
        let d4_m2_hc = format!("launch_moe_w4a16_down_m2_hc_inject_implILi{sk}EE");
        set(
            HotKernel::MoeW4a16DownM2HcInject { sk_idx },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &d4_m2_hc),
        );
        for (m_idx, m_val) in [3, 4].into_iter().enumerate() {
            let d4_mb_hc = format!("launch_moe_w4a16_down_mb_hc_inject_implILi{m_val}ELi{sk}EE");
            set(
                HotKernel::MoeW4a16DownMbHcInject { m_idx, sk_idx },
                KernelUnit::MoeW4a16,
                &mut |k| is_esimd_sub(k, &d4_mb_hc),
            );
        }
    }
    for (sk_idx, sk) in SK_MOE_DN_GRP.into_iter().enumerate() {
        let dg4 = format!("launch_moe_w4a16_down_grouped_stage1ILi{sk}EE");
        set(
            HotKernel::MoeW4a16DownGroupedStage1 { sk_idx },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, &dg4),
        );
    }
    set(
        HotKernel::MoeW3a16DownGroupedXmxStage1,
        KernelUnit::MoeW3a16,
        &mut |k| is_esimd_sub(k, "launch_moe_w3a16_down_grouped_xmx_stage1ERN"),
    );
    set(
        HotKernel::MoeW4a16DownGroupedXmxStage1,
        KernelUnit::MoeW4a16,
        &mut |k| is_esimd_sub(k, "launch_moe_w4a16_down_grouped_xmx_stage1ERN"),
    );
    for vec64 in [false, true] {
        set(
            HotKernel::MoeW3a16DownReduceStage2 { vec64 },
            KernelUnit::MoeW3a16,
            &mut |k| {
                is_esimd_sub(k, "launch_moe_w3a16_down_reduce_stage2ERN")
                    && (if vec64 {
                        !k.name.ends_with("0_")
                    } else {
                        k.name.ends_with("0_")
                    })
            },
        );
        set(
            HotKernel::MoeW4a16DownReduceStage2 { vec64 },
            KernelUnit::MoeW4a16,
            &mut |k| {
                is_esimd_sub(k, "launch_moe_w4a16_down_reduce_stage2ERN")
                    && (if vec64 {
                        !k.name.ends_with("0_")
                    } else {
                        k.name.ends_with("0_")
                    })
            },
        );
        let red_hc_pat = if vec64 {
            "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE"
        } else {
            "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi16ELi16EE"
        };
        set(
            HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 },
            KernelUnit::MoeW4a16,
            &mut |k| is_esimd_sub(k, red_hc_pat),
        );
    }
    set(
        HotKernel::MoeBuildHotPackDev,
        KernelUnit::MoeW4a16,
        &mut |k| is_esimd_sub(k, "launch_moe_build_hot_pack_dev"),
    );
    set(
        HotKernel::MoeBuildBatchHotMetaDev,
        KernelUnit::MoeW4a16,
        &mut |k| is_esimd_sub(k, "launch_moe_build_batch_hot_meta_devERN"),
    );
    set(
        HotKernel::MoeBuildPrefillHotMetaDev,
        KernelUnit::MoeW4a16,
        &mut |k| is_esimd_sub(k, "launch_moe_build_prefill_hot_meta_dev"),
    );

    // 3. HcQsaPle
    for m_idx in 0..8 {
        let m = m_idx + 1;
        for (st10, st) in [(false, 8), (true, 10)] {
            let pat = format!("launch_dhc4_fused_norm_down_silu_implILi{m}ELi{st}EE");
            set(
                HotKernel::Dhc4FusedNormDownSilu { m_idx, st10 },
                KernelUnit::HcQsaPle,
                &mut |k| is_esimd_sub(k, &pat),
            );
            let q8_pat = format!("launch_dhc4_q8_fused_norm_down_silu_implILi{m}ELi{st}EE");
            set(
                HotKernel::Dhc4Q8FusedNormDownSilu { m_idx, st10 },
                KernelUnit::HcQsaPle,
                &mut |k| is_esimd_sub(k, &q8_pat),
            );
        }
        for (sk_idx, sk) in [(0, 1), (1, 2), (2, 3)] {
            let pat = format!("launch_dhc4_fused_up_gated_mix_implILi{m}ELi{sk}EE");
            set(
                HotKernel::Dhc4FusedUpGatedMix { m_idx, sk_idx },
                KernelUnit::HcQsaPle,
                &mut |k| is_esimd_sub(k, &pat),
            );
            let q8_pat = format!("launch_dhc4_q8_fused_up_gated_mix_implILi{m}ELi{sk}EE");
            set(
                HotKernel::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx },
                KernelUnit::HcQsaPle,
                &mut |k| is_esimd_sub(k, &q8_pat),
            );
        }
        for (k40, kl) in [(false, 16), (true, 40)] {
            let pat = format!("launch_gdn_ab_proj_f16_implILi{m}ELi{kl}EE");
            set(
                HotKernel::GdnAbProjF16 { cm_idx: m_idx, k40 },
                KernelUnit::HcQsaPle,
                &mut |k| is_esimd_sub(k, &pat),
            );
        }
        let rpat = format!("launch_moe_router_512_topk_implILi{m}EE");
        set(
            HotKernel::MoeRouter512TopkStage1 { m_idx },
            KernelUnit::HcQsaPle,
            &mut |k| is_esimd_sub(k, &rpat) && k.name.ends_with("nd_itemILi1EEEE_"),
        );
        set(
            HotKernel::MoeRouter512TopkStage2 { m_idx },
            KernelUnit::HcQsaPle,
            &mut |k| is_esimd_sub(k, &rpat) && k.name.ends_with("nd_itemILi1EEEE0_"),
        );
    }
    for chunk64 in [false, true] {
        let (c, l) = if chunk64 { (64, 8) } else { (32, 16) };
        for has_res in [false, true] {
            for has_b in [false, true] {
                let pat = format!(
                    "launch_hc_dual_block_inject_implILi{c}ELi{l}ELb{}ELb{}EE",
                    usize::from(has_res),
                    usize::from(has_b)
                );
                set(
                    HotKernel::HcDualBlockInject {
                        chunk64,
                        has_res,
                        has_b,
                    },
                    KernelUnit::HcQsaPle,
                    &mut |k| is_esimd_sub(k, &pat),
                );
            }
        }
    }
    set(HotKernel::HcInputMix, KernelUnit::HcQsaPle, &mut |k| {
        is_esimd_sub(k, "launch_hc_input_mix_implILi32ELi16EE")
    });
    set(HotKernel::HcBlockInject, KernelUnit::HcQsaPle, &mut |k| {
        is_esimd_sub(k, "launch_hc_block_inject_implILi32ELi16EE")
    });
    set(
        HotKernel::Dhc4StreamRmsnormInjectPost,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_dhc_4stream_rmsnorm_inject_postERN"),
    );
    set(HotKernel::DhcSiluPad, KernelUnit::HcQsaPle, &mut |k| {
        is_esimd_sub(k, "launch_dhc_silu_padERN")
    });
    set(HotKernel::DhcGatedMix, KernelUnit::HcQsaPle, &mut |k| {
        is_esimd_sub(k, "launch_dhc_gated_mixERN")
    });
    set(
        HotKernel::MoeRouter512TopkM2Stage2Meta,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_moe_router_512_topk_m2_stage2_metaERN"),
    );
    for (m_idx, m_val) in [3, 4].into_iter().enumerate() {
        let mbpat = format!("launch_moe_router_512_topk_mb_stage2_meta_implILi{m_val}EE");
        set(
            HotKernel::MoeRouter512TopkMbStage2Meta { m_idx },
            KernelUnit::HcQsaPle,
            &mut |k| is_esimd_sub(k, &mbpat),
        );
    }
    set(
        HotKernel::MoeRouter512TopkPrefillStage1,
        KernelUnit::HcQsaPle,
        &mut |k| {
            is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi2E")
        },
    );
    set(
        HotKernel::MoeRouter512TopkPrefillStage2,
        KernelUnit::HcQsaPle,
        &mut |k| {
            is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi1E")
        },
    );
    for m_idx in 0..4 {
        let m_val = m_idx + 1;
        let fpat = format!("launch_moe_router_stage1_with_shared_gu_implILi{m_val}EE");
        set(
            HotKernel::MoeRouterStage1WithSharedGu { m_idx },
            KernelUnit::HcQsaPle,
            &mut |k| is_esimd_sub(k, &fpat),
        );
    }
    set(
        HotKernel::MoeRouterStage1SharedGuGateM1,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_moe_router_stage1_shared_gu_gate_m1ERN"),
    );
    set(
        HotKernel::MoeRouterStage2Fast256M1,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_moe_router_stage2_fast_256_m1ERN"),
    );
    set(
        HotKernel::RealPleGateConvAdd,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_real_ple_gate_conv_addERN"),
    );
    set(
        HotKernel::QsaIndexerPrepQk,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_qsa_indexer_prep_qkERN"),
    );
    set(
        HotKernel::QsaIndexerPrepQkBatched,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_qsa_indexer_prep_qk_batchedERN"),
    );
    set(
        HotKernel::QsaIndexerScoreTopkStage1,
        KernelUnit::HcQsaPle,
        &mut |k| {
            k.simd_size == 1
                && k.slm_size == 0
                && k.name.contains("launch_qsa_indexer_score_topkER")
        },
    );
    set(
        HotKernel::QsaIndexerScoreTopkStage2,
        KernelUnit::HcQsaPle,
        &mut |k| {
            k.simd_size == 1 && k.slm_size > 0 && k.name.contains("launch_qsa_indexer_score_topkER")
        },
    );
    set(
        HotKernel::QsaIndexerScoreTopkBatchedStage1,
        KernelUnit::HcQsaPle,
        &mut |k| {
            k.simd_size == 1
                && k.slm_size == 0
                && k.name.contains("launch_qsa_indexer_score_topk_batchedER")
        },
    );
    set(
        HotKernel::QsaIndexerScoreTopkBatchedStage2,
        KernelUnit::HcQsaPle,
        &mut |k| {
            k.simd_size == 1
                && k.slm_size > 0
                && k.name.contains("launch_qsa_indexer_score_topk_batchedER")
        },
    );

    // 4. GatedDeltanet & GqaRope
    for has_bias in [false, true] {
        let p = format!("launch_gdn_conv1d_silu_implILb{}EE", usize::from(has_bias));
        set(
            HotKernel::GdnConv1dSilu { has_bias },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &p),
        );
        for m_idx in 0..4 {
            let m_val = m_idx + 1;
            let fp = format!(
                "launch_gdn_ab_conv1d_silu_fused_implILi{m_val}ELb{}EE",
                usize::from(has_bias)
            );
            set(
                HotKernel::GdnAbConv1dSiluFused { m_idx, has_bias },
                KernelUnit::GatedDeltanet,
                &mut |k| is_esimd_sub(k, &fp),
            );
        }
    }
    for (gate_idx, (gc, gf)) in [(0, 0), (1, 1), (2, 1)].into_iter().enumerate() {
        let pm1 = format!("launch_gdn_recurrent_m1ILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::GdnRecurrentM1 { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pm1),
        );
        let pm2 = format!("launch_gdn_recurrent_m2_pingpongILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::GdnRecurrentM2PingPong { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pm2),
        );
        let pbat = format!("launch_gdn_recurrent_batchedILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::GdnRecurrentBatched { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pbat),
        );
        let pbat_pp =
            format!("launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::GdnRecurrentBatchedPingPong { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pbat_pp),
        );
        let pchk = format!("launch_gdn_chunked_prefill_implILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::GdnChunkedPrefillStageA { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pchk) && k.name.contains("nd_itemILi2E"),
        );
        set(
            HotKernel::GdnChunkedPrefillStageB { gate_idx },
            KernelUnit::GatedDeltanet,
            &mut |k| is_esimd_sub(k, &pchk) && k.name.contains("nd_itemILi1E"),
        );
        let pqdec = format!("launch_qwen38_gqa_decode_256_implILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::Gqa256Decode { gate_idx },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pqdec),
        );
        let pqdecs2 = format!(
            "launch_qwen38_gqa_decode_256_split_s2_implILNS_12AttnGateTypeE{gc}ELb{gf}ELi16EE"
        );
        set(
            HotKernel::Gqa256DecodeSplitS2 { gate_idx },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pqdecs2),
        );
        let pqsdec =
            format!("launch_qwen38_gqa_sparse_decode_256_implILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::Gqa256SparseDecode { gate_idx },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pqsdec),
        );
        let pqusm = format!(
            "launch_qwen38_gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE{gc}ELb{gf}EE"
        );
        set(
            HotKernel::Gqa256UsmSparseDecode { gate_idx },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pqusm),
        );
        let pqpre = format!("launch_qwen38_gqa_prefill_256_implILNS_12AttnGateTypeE{gc}ELb{gf}EE");
        set(
            HotKernel::Gqa256Prefill { gate_idx },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pqpre),
        );
    }
    set(
        HotKernel::GdnStateCopy,
        KernelUnit::GatedDeltanet,
        &mut |k| is_esimd_sub(k, "launch_gdn_state_copy"),
    );
    set(
        HotKernel::GdnRestoreAndReplay36l,
        KernelUnit::GatedDeltanet,
        &mut |k| is_esimd_sub(k, "launch_gdn_restore_and_replay_36l_implILb1EE"),
    );
    for has_qk_norm in [false, true] {
        let p = format!(
            "launch_qwen38_qknorm_prope_kvwrite_implILb{}EE",
            usize::from(has_qk_norm)
        );
        set(
            HotKernel::PropeKvwrite { has_qk_norm },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &p),
        );
        let pi = format!(
            "launch_qwen38_qknorm_prope_kvwrite_with_idx_implILb{}EE",
            usize::from(has_qk_norm)
        );
        set(
            HotKernel::PropeKvwriteWithIdx { has_qk_norm },
            KernelUnit::GqaRope,
            &mut |k| is_esimd_sub(k, &pi),
        );
    }
    set(
        HotKernel::Gqa256DecodeSplitS1,
        KernelUnit::GqaRope,
        &mut |k| is_esimd_sub(k, "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi8EE"),
    );

    // 5. NormsRope
    for (idx, (t, mc)) in RMS_FAST.into_iter().enumerate() {
        let rp = format!("launch_rmsnorm_fastILi{t}ELi{mc}EE");
        set(
            HotKernel::RmsnormFast { idx },
            KernelUnit::NormsRope,
            &mut |k| is_esimd_sub(k, &rp),
        );
        let ep = format!("launch_eagle3_dual_rmsnorm_concat_fastILi{t}ELi{mc}EE");
        set(
            HotKernel::Eagle3DualRmsnormConcatFast { idx },
            KernelUnit::NormsRope,
            &mut |k| is_esimd_sub(k, &ep),
        );
    }
    set(HotKernel::RmsnormGeneric, KernelUnit::NormsRope, &mut |k| {
        is_esimd_sub(k, "launch_rmsnormERN")
    });
    set(HotKernel::ResidualAddF16, KernelUnit::NormsRope, &mut |k| {
        is_esimd_sub(k, "launch_residual_add_f16") && k.name.contains("nd_itemILi1EEEE_")
    });
    for has_qk_norm in [false, true] {
        for is_q4 in [false, true] {
            let p = format!(
                "launch_fused_qknorm_rope_kvwrite_implILb0ELb{}ELb{}EE",
                usize::from(has_qk_norm),
                usize::from(is_q4)
            );
            set(
                HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 },
                KernelUnit::NormsRope,
                &mut |k| is_esimd_sub(k, &p),
            );
        }
    }
    set(
        HotKernel::CaptureAuxSlice,
        KernelUnit::NormsRope,
        &mut |k| is_esimd_sub(k, "launch_capture_aux_slice") && k.name.contains("nd_itemILi2EEEE_"),
    );
    set(
        HotKernel::Eagle3DualRmsnormConcatGeneric,
        KernelUnit::NormsRope,
        &mut |k| is_esimd_sub(k, "launch_eagle3_dual_rmsnorm_concatERN"),
    );

    // 6. EmbedSample
    set(HotKernel::EmbedLookup, KernelUnit::EmbedSample, &mut |k| {
        k.name == "_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_"
    });
    set(
        HotKernel::GpuArgmaxF16Single,
        KernelUnit::EmbedSample,
        &mut |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.contains("nd_itemILi2EEEE0_"),
    );
    set(
        HotKernel::GpuArgmaxF16Stage1,
        KernelUnit::EmbedSample,
        &mut |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi2EEEE_"),
    );
    set(
        HotKernel::GpuArgmaxF16Stage2,
        KernelUnit::EmbedSample,
        &mut |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi1EEEE_"),
    );
    set(HotKernel::F16ToF32Vec8, KernelUnit::EmbedSample, &mut |k| {
        k.name.contains("launch_f16_to_f32") && k.name.contains("nd_item")
    });
    set(
        HotKernel::F16ToF32Scalar,
        KernelUnit::EmbedSample,
        &mut |k| {
            k.name.contains("launch_f16_to_f32")
                && !k.name.contains("nd_item")
                && !k.name.contains("Rounded")
        },
    );
    for (sk4, sk) in [(false, 2), (true, 4)] {
        let p = format!("launch_q8_lm_head_slmILi{sk}EE");
        set(
            HotKernel::Q8LmHeadSlm { sk4 },
            KernelUnit::EmbedSample,
            &mut |k| is_esimd_sub(k, &p),
        );
        for m_idx in 0..7 {
            let m = m_idx + 2;
            let pv = format!("launch_q8_lm_head_verify_slmILi{m}ELi{sk}EE");
            set(
                HotKernel::Q8LmHeadVerify { m_idx, sk4 },
                KernelUnit::EmbedSample,
                &mut |k| is_esimd_sub(k, &pv),
            );
        }
    }
    for (split_k_idx, sk) in SK_Q8_LINEAR.into_iter().enumerate() {
        let p = format!("launch_q8_g128_linear_f16_slmILi{sk}EE");
        set(
            HotKernel::Q8G128LinearF16 { split_k_idx },
            KernelUnit::EmbedSample,
            &mut |k| is_esimd_sub(k, &p),
        );
        for m_idx in 0..7 {
            let m = m_idx + 2;
            let pv = format!("launch_q8_g128_linear_f16_verify_slmILi{m}ELi{sk}EE");
            set(
                HotKernel::Q8G128LinearF16Verify { m_idx, split_k_idx },
                KernelUnit::EmbedSample,
                &mut |k| is_esimd_sub(k, &pv),
            );
        }
    }
    set(
        HotKernel::Q8G128DpasPrefillSlm,
        KernelUnit::EmbedSample,
        &mut |k| is_esimd_sub(k, "launch_q8_g128_dpas_prefill_slmE"),
    );
    for (split_k_idx, sk) in SK_Q8_LINEAR.into_iter().enumerate() {
        let pg = format!("launch_q8_g128_gate_up_silu_f16_slmILi{sk}EE");
        set(
            HotKernel::Q8G128GateUpSiluF16 { split_k_idx },
            KernelUnit::EmbedSample,
            &mut |k| is_esimd_sub(k, &pg),
        );
    }

    // 7. Dflash2
    set(
        HotKernel::GpuTopk64LogitsF16,
        KernelUnit::Dflash2,
        &mut |k| is_esimd_sub(k, "launch_gpu_topk64_logits_impl") && k.name.contains("half"),
    );
    set(
        HotKernel::GpuTopk64LogitsF32,
        KernelUnit::Dflash2,
        &mut |k| is_esimd_sub(k, "launch_gpu_topk64_logits_implIfE"),
    );
    set(HotKernel::Dflash2KvAppend, KernelUnit::Dflash2, &mut |k| {
        is_esimd_sub(k, "launch_dflash2_kv_appendERN")
    });
    for (idx, (t, mc)) in DF2_RMS_FAST.into_iter().enumerate() {
        let rp = format!("launch_dflash2_rmsnorm_f32_to_f16_fastILi{t}ELi{mc}EE");
        set(
            HotKernel::Dflash2RmsnormF32ToF16 { idx },
            KernelUnit::Dflash2,
            &mut |k| is_esimd_sub(k, &rp),
        );
        for has_conv in [false, true] {
            let cp = format!(
                "launch_dflash2_fused_conv_finish_rmsnorm_fastILi{t}ELi{mc}ELb{}EE",
                usize::from(has_conv)
            );
            set(
                HotKernel::Dflash2FusedConvFinishRmsnorm { idx, has_conv },
                KernelUnit::Dflash2,
                &mut |k| is_esimd_sub(k, &cp),
            );
        }
    }
    for b_idx in 0..8 {
        let b = b_idx + 1;
        let cp = format!("launch_dflash2_fused_conv_proj_prep_implILi{b}EE");
        set(
            HotKernel::Dflash2FusedConvProjPrep { b_idx },
            KernelUnit::Dflash2,
            &mut |k| is_esimd_sub(k, &cp),
        );
        let rcp = format!("launch_dflash2_fused_rmsnorm_conv_prep_implILi{b}EE");
        set(
            HotKernel::Dflash2FusedRmsnormConvPrep { b_idx },
            KernelUnit::Dflash2,
            &mut |k| is_esimd_sub(k, &rcp),
        );
    }
    set(
        HotKernel::Dflash2FusedQkvBidirAttnDev,
        KernelUnit::Dflash2,
        &mut |k| is_esimd_sub(k, "launch_dflash2_fused_qkv_bidir_attn_devERN"),
    );
    for is_f16 in [false, true] {
        let fn_pat = if is_f16 {
            "launch_dflash2_topk_candidates_f16ERN"
        } else {
            "launch_dflash2_topk_candidatesERN"
        };
        set(
            HotKernel::Dflash2TopkCandidatesStage1 { is_f16 },
            KernelUnit::Dflash2,
            &mut |k| is_esimd_sub(k, fn_pat) && !k.name.ends_with("0_"),
        );
        set(
            HotKernel::Dflash2TopkCandidatesStage2 { is_f16 },
            KernelUnit::Dflash2,
            &mut |k| is_esimd_sub(k, fn_pat) && k.name.ends_with("0_"),
        );
    }
    set(
        HotKernel::Dflash2SelectorGates,
        KernelUnit::Dflash2,
        &mut |k| is_esimd_sub(k, "launch_dflash2_selector_gatesERN"),
    );

    // 8. FlashAttn
    for is_q4 in [false, true] {
        let q4 = usize::from(is_q4);
        for (sk_idx, sk) in SK_FLASH.into_iter().enumerate() {
            let p = format!("launch_gqa_flash_decoding_slmILi{sk}ELb{q4}EE");
            set(
                HotKernel::GqaFlashDecodingSlm { sk_idx, is_q4 },
                KernelUnit::FlashAttn,
                &mut |k| is_esimd_sub(k, &p),
            );
        }
        for (gqa_idx, gqa) in GQA_FLASH.into_iter().enumerate() {
            let p = format!("launch_gqa_group_flash_decodingILi{gqa}ELi8ELb{q4}EE");
            set(
                HotKernel::GqaGroupFlashDecoding { gqa_idx, is_q4 },
                KernelUnit::FlashAttn,
                &mut |k| is_esimd_sub(k, &p),
            );
        }
        let xp = format!("xmx_prefill_forward_implILb{q4}EE");
        set(
            HotKernel::GqaXmxPrefill128 { is_q4 },
            KernelUnit::FlashAttn,
            &mut |k| is_esimd_sub(k, &xp),
        );
    }

    // 9. SwaAttn
    for (sk_idx, sk) in SK_INKLING.into_iter().enumerate() {
        for use_proj in [false, true] {
            let dp = format!(
                "launch_inkling_attn_decode_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            );
            set(
                HotKernel::SwaAttnDecode { sk_idx, use_proj },
                KernelUnit::SwaAttn,
                &mut |k| is_esimd_sub(k, &dp),
            );
            let vp = format!(
                "launch_inkling_attn_verify_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            );
            set(
                HotKernel::SwaAttnVerify { sk_idx, use_proj },
                KernelUnit::SwaAttn,
                &mut |k| is_esimd_sub(k, &vp),
            );
            let dpq8 = format!(
                "launch_inkling_attn_decode_q8_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            );
            set(
                HotKernel::SwaAttnDecodeQ8 { sk_idx, use_proj },
                KernelUnit::SwaAttn,
                &mut |k| is_esimd_sub(k, &dpq8),
            );
            let vpq8 = format!(
                "launch_inkling_attn_verify_q8_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            );
            set(
                HotKernel::SwaAttnVerifyQ8 { sk_idx, use_proj },
                KernelUnit::SwaAttn,
                &mut |k| is_esimd_sub(k, &vpq8),
            );
        }
    }

    // 13. Nvfp4
    for (sk_idx, sk) in SK_W4A16.into_iter().enumerate() {
        let p = format!("launch_nvfp4_gemv_slmILi{sk}EE");
        set(
            HotKernel::Nvfp4GemvSlm { sk_idx },
            KernelUnit::Nvfp4,
            &mut |k| is_esimd_sub(k, &p),
        );
    }
    for (m_idx, mb) in (2..=8).enumerate() {
        for (sk_idx, sk) in SK_Q8_LINEAR.into_iter().enumerate() {
            let p = format!("launch_nvfp4_dpas_verify_slmILi{mb}ELi{sk}EE");
            set(
                HotKernel::Nvfp4DpasVerify { m_idx, sk_idx },
                KernelUnit::Nvfp4,
                &mut |k| is_esimd_sub(k, &p),
            );
        }
    }
    set(HotKernel::Nvfp4DpasPrefill, KernelUnit::Nvfp4, &mut |k| {
        is_esimd_sub(k, "launch_nvfp4_dpas_prefillE")
    });
    for (sk_idx, sk) in SK_MOE_GU.into_iter().enumerate() {
        for softcap in [false, true] {
            let p = format!(
                "launch_moe_nvfp4_gate_up_swiglu_implILi{sk}ELb{}EE",
                usize::from(softcap)
            );
            set(
                HotKernel::MoeNvfp4GateUpSwiglu { sk_idx, softcap },
                KernelUnit::Nvfp4,
                &mut |k| is_esimd_sub(k, &p),
            );
        }
    }
    for (sk_idx, sk) in SK_MOE_DN.into_iter().enumerate() {
        let p = format!("launch_moe_nvfp4_down_accum_implILi{sk}EE");
        set(
            HotKernel::MoeNvfp4DownAccum { sk_idx },
            KernelUnit::Nvfp4,
            &mut |k| is_esimd_sub(k, &p),
        );
        let ps = format!("launch_moe_nvfp4_down_sconv_res_implILi{sk}EE");
        set(
            HotKernel::MoeNvfp4DownSconvRes { sk_idx },
            KernelUnit::Nvfp4,
            &mut |k| is_esimd_sub(k, &ps),
        );
    }
    for softcap in [false, true] {
        let p = format!(
            "launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb{}EE",
            usize::from(softcap)
        );
        set(
            HotKernel::MoeNvfp4GateUpSwigluGrouped { softcap },
            KernelUnit::Nvfp4,
            &mut |k| is_esimd_sub(k, &p),
        );
    }
    set(
        HotKernel::MoeNvfp4DownGroupedStage1,
        KernelUnit::Nvfp4,
        &mut |k| is_esimd_sub(k, "launch_moe_nvfp4_down_grouped_xmx_stage1E"),
    );

    // 14. Mxfp4
    for (sk_idx, sk) in SK_MOE_DN.into_iter().enumerate() {
        let p = format!("launch_moe_mxfp4_gate_up_swiglu_implILi{sk}EE");
        set(
            HotKernel::MoeMxfp4GateUpSwiglu { sk_idx },
            KernelUnit::Mxfp4,
            &mut |k| is_esimd_sub(k, &p),
        );
        let pd = format!("launch_moe_mxfp4_down_accum_implILi{sk}EE");
        set(
            HotKernel::MoeMxfp4DownAccum { sk_idx },
            KernelUnit::Mxfp4,
            &mut |k| is_esimd_sub(k, &pd),
        );
    }
    set(
        HotKernel::MoeMxfp4GateUpSwigluGrouped,
        KernelUnit::Mxfp4,
        &mut |k| is_esimd_sub(k, "launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE"),
    );
    set(
        HotKernel::MoeMxfp4DownGroupedStage1,
        KernelUnit::Mxfp4,
        &mut |k| is_esimd_sub(k, "launch_moe_mxfp4_down_grouped_xmx_stage1E"),
    );
    set(HotKernel::GptOssRouterTopk, KernelUnit::Mxfp4, &mut |k| {
        is_esimd_sub(k, "launch_gpt_oss_router_topkE")
    });

    // 15. Gqa64Sink
    set(
        HotKernel::QkvBiasRopeKvwrite64,
        KernelUnit::Gqa64Sink,
        &mut |k| is_esimd_sub(k, "launch_qkv_bias_rope_kvwrite_64E"),
    );
    for (sk_idx, sk) in SK_INKLING.into_iter().enumerate() {
        let p = format!("launch_gqa64_sink_decode_implILi{sk}EE");
        set(
            HotKernel::Gqa64SinkDecode { sk_idx },
            KernelUnit::Gqa64Sink,
            &mut |k| is_esimd_sub(k, &p),
        );
    }
    set(
        HotKernel::Gqa64SinkPrefill,
        KernelUnit::Gqa64Sink,
        &mut |k| is_esimd_sub(k, "launch_gqa64_sink_prefillE"),
    );
    set(
        HotKernel::AddBiasResidualF16,
        KernelUnit::Gqa64Sink,
        &mut |k| is_esimd_sub(k, "launch_add_bias_residual_f16E"),
    );
    set(HotKernel::ZeroPadRowsF16, KernelUnit::Gqa64Sink, &mut |k| {
        is_esimd_sub(k, "launch_zero_pad_rows_f16E")
    });

    // 16. Mla
    set(HotKernel::MlaRopeKvWrite, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_rope_kv_writeE")
    });
    set(HotKernel::MlaAbsorbQ, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_absorb_qE")
    });
    for single_split in [false, true] {
        let p = format!(
            "launch_mla_absorbed_decode_implILb{}EE",
            usize::from(single_split)
        );
        set(
            HotKernel::MlaAbsorbedDecode { single_split },
            KernelUnit::Mla,
            &mut |k| is_esimd_sub(k, &p),
        );
    }
    set(HotKernel::MlaSplitReduce, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_split_reduceE")
    });
    for is_q8 in [false, true] {
        let p = format!("launch_mla_expand_v_implILb{}EE", usize::from(is_q8));
        set(HotKernel::MlaExpandV { is_q8 }, KernelUnit::Mla, &mut |k| {
            is_esimd_sub(k, &p)
        });
    }
    set(HotKernel::MlaFlashPrefill, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_flash_prefillE")
    });
    set(HotKernel::MlaRouterNoAuxTc, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_router_noaux_tcE")
    });
    set(HotKernel::MlaRouterLogitsM1, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_router_logits_m1E")
    });
    set(HotKernel::MlaRouterSelectM1, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_router_select_m1E")
    });
    set(HotKernel::MlaSiluMulF16, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_silu_mul_f16E")
    });
    set(HotKernel::MlaDequantCKv, KernelUnit::Mla, &mut |k| {
        is_esimd_sub(k, "launch_mla_dequant_c_kvE")
    });
    set(
        HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128: false },
        KernelUnit::Mla,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_mla_unabsorbed_flash_prefill_slab_implILi192ELi256EE",
            )
        },
    );
    set(
        HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128: true },
        KernelUnit::Mla,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_mla_unabsorbed_flash_prefill_slab_implILi128ELi128EE",
            )
        },
    );

    table
}

#[cfg(test)]
mod tests;
