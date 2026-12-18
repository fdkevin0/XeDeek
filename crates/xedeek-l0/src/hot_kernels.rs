//! Pre-resolved hot [`Kernel`] table populated once at
//! [`KernelCatalog`](crate::catalog::KernelCatalog) load time.
//!
//! Eliminates per-dispatch `format!()` heap allocations and linear substring
//! scans across `ordered_names` on the hot inference path.

use crate::module::Kernel;
use crate::unit::KernelUnit as U;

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

const fn prefix_offsets<const N: usize>(sizes: [usize; N]) -> ([usize; N], usize) {
    let (mut offs, mut acc, mut i) = ([0usize; N], 0usize, 0usize);
    while i < N {
        offs[i] = acc;
        acc += sizes[i];
        i += 1;
    }
    (offs, acc)
}

const fn lookup_sk<const N: usize>(sk: i32, vals: [i32; N]) -> Option<usize> {
    let mut i = 0;
    while i < N {
        if vals[i] == sk {
            return Some(i);
        }
        i += 1;
    }
    None
}

macro_rules! define_hot_kernels {
    ($( $name:ident $( { $( $field:ident : $ty:ty ),* $(,)? } )? [$cnt:expr] => $local:expr ),* $(,)?) => {
        /// Typed key for hot pre-resolved kernels inside [`KernelCatalog`](crate::catalog::KernelCatalog).
        #[expect(missing_docs, reason = "self-explanatory enum of pre-resolved ESIMD kernel symbol keys")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum HotKernel {
            $( $name $( { $( $field: $ty ),* } )?, )*
        }

        #[repr(usize)]
        enum HotGroup { $( $name, )* }

        const HOT_LAYOUT: ([usize; [ $( $cnt ),* ].len()], usize) = prefix_offsets([ $( $cnt ),* ]);
        const HOT_OFFSETS: &[usize] = &HOT_LAYOUT.0;
        pub(crate) const HOT_KERNEL_COUNT: usize = HOT_LAYOUT.1;

        impl HotKernel {
            #[inline]
            pub(crate) const fn index(self) -> usize {
                match self {
                    $( Self::$name $( { $( $field ),* } )? => HOT_OFFSETS[HotGroup::$name as usize] + ($local), )*
                }
            }
        }
    };
}

define_hot_kernels! {
    W4a16GemvSlm { sk_idx: usize, split: bool } [10] => sk_idx * 2 + split as usize,
    W4a16GemvHcInject { sk_idx: usize } [5] => sk_idx,
    W4a16M2HcInject { sk_idx: usize } [5] => sk_idx,
    W4a16MbHcInject { m_idx: usize, sk_idx: usize } [10] => m_idx * 5 + sk_idx,
    W4a16DpasVerify { m_idx: usize, sk_idx: usize, split: bool } [80] => (m_idx * 5 + sk_idx) * 2 + split as usize,
    W4a16DpasPrefill { split: bool } [2] => split as usize,
    W4a16DpasPrefillSlm { split: bool } [2] => split as usize,
    FusedGateUpSiluM1 { sk_idx: usize } [5] => sk_idx,
    FusedGateUpSiluVerify { m_idx: usize, sk8: bool } [14] => m_idx * 2 + sk8 as usize,
    FusedGateUpSiluVerifyM2Sk16 [1] => 0,
    FusedGateUpSiluPrefillSlm [1] => 0,
    FusedGateUpSiluDpas [1] => 0,
    MoeW3a16GateUpSwiglu { sk_idx: usize, softcap: bool } [6] => sk_idx * 2 + softcap as usize,
    MoeW3a16DownAccum { sk_idx: usize } [3] => sk_idx,
    MoeW3a16GateUpSwigluXmx { softcap: bool } [2] => softcap as usize,
    MoeW3a16GateUpSwigluGrouped { sk_idx: usize, softcap: bool } [6] => sk_idx * 2 + softcap as usize,
    MoeW3a16DownGroupedXmxStage1 [1] => 0,
    MoeW3a16DownGroupedStage1 { sk_idx: usize } [3] => sk_idx,
    MoeW3a16DownReduceStage2 { vec64: bool } [2] => vec64 as usize,
    MoeW4a16DownAccum { sk_idx: usize } [3] => sk_idx,
    MoeW4a16DownAccumHcInject { sk_idx: usize } [3] => sk_idx,
    MoeBuildHotPackDev [1] => 0,
    MoeBuildBatchHotMetaDev [1] => 0,
    MoeBuildPrefillHotMetaDev [1] => 0,
    MoeW4a16GateUpSwiglu { sk_idx: usize, softcap: bool } [6] => sk_idx * 2 + softcap as usize,
    MoeW4a16GateUpSwigluXmx { softcap: bool } [2] => softcap as usize,
    MoeW4a16GateUpSwigluGrouped { sk_idx: usize, softcap: bool } [6] => sk_idx * 2 + softcap as usize,
    MoeW4a16DownGroupedXmxStage1 [1] => 0,
    MoeW4a16DownGroupedStage1 { sk_idx: usize } [4] => sk_idx,
    MoeW4a16DownReduceStage2 { vec64: bool } [2] => vec64 as usize,
    MoeW4a16DownReduceStage2HcInject { vec64: bool } [2] => vec64 as usize,
    MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx: usize } [3] => sk_idx,
    MoeW4a16DownM2HcInject { sk_idx: usize } [3] => sk_idx,
    MoeW4a16DownMbHcInject { m_idx: usize, sk_idx: usize } [6] => m_idx * 3 + sk_idx,
    Dhc4FusedNormDownSilu { m_idx: usize, st10: bool } [16] => m_idx * 2 + st10 as usize,
    Dhc4FusedUpGatedMix { m_idx: usize, sk_idx: usize } [24] => m_idx * 3 + sk_idx,
    Dhc4Q8FusedNormDownSilu { m_idx: usize, st10: bool } [16] => m_idx * 2 + st10 as usize,
    Dhc4Q8FusedUpGatedMix { m_idx: usize, sk_idx: usize } [24] => m_idx * 3 + sk_idx,
    HcInputMix [1] => 0,
    HcBlockInject [1] => 0,
    HcDualBlockInject { chunk64: bool, has_res: bool, has_b: bool } [8] => (chunk64 as usize) * 4 + (has_res as usize) * 2 + has_b as usize,
    Dhc4StreamRmsnormInjectPost [1] => 0,
    DhcSiluPad [1] => 0,
    DhcGatedMix [1] => 0,
    GdnAbProjF16 { cm_idx: usize, k40: bool } [16] => cm_idx * 2 + k40 as usize,
    MoeRouter512TopkStage1 { m_idx: usize } [8] => m_idx,
    MoeRouter512TopkStage2 { m_idx: usize } [8] => m_idx,
    MoeRouter512TopkM2Stage2Meta [1] => 0,
    MoeRouter512TopkMbStage2Meta { m_idx: usize } [2] => m_idx,
    MoeRouter512TopkPrefillStage1 [1] => 0,
    MoeRouter512TopkPrefillStage2 [1] => 0,
    MoeRouterStage1WithSharedGu { m_idx: usize } [4] => m_idx,
    MoeRouterStage1SharedGuGateM1 [1] => 0,
    MoeRouterStage2Fast256M1 [1] => 0,
    MoeRouterStage2Fast512M1 [1] => 0,
    RealPleGateConvAdd [1] => 0,
    QsaIndexerPrepQk [1] => 0,
    QsaIndexerPrepQkBatched [1] => 0,
    QsaIndexerScoreTopkStage1 [1] => 0,
    QsaIndexerScoreTopkStage2 [1] => 0,
    QsaIndexerScoreTopkBatchedStage1 [1] => 0,
    QsaIndexerScoreTopkBatchedStage2 [1] => 0,
    GdnConv1dSilu { has_bias: bool } [2] => has_bias as usize,
    GdnAbConv1dSiluFused { m_idx: usize, has_bias: bool } [8] => m_idx * 2 + has_bias as usize,
    GdnRecurrentM1 { gate_idx: usize } [3] => gate_idx,
    GdnRecurrentM2PingPong { gate_idx: usize } [3] => gate_idx,
    GdnRecurrentBatched { gate_idx: usize } [3] => gate_idx,
    GdnRecurrentBatchedPingPong { gate_idx: usize } [3] => gate_idx,
    GdnStateCopy [1] => 0,
    GdnChunkedPrefillStageA { gate_idx: usize } [3] => gate_idx,
    GdnChunkedPrefillStageB { gate_idx: usize } [3] => gate_idx,
    GdnRestoreAndReplay36l [1] => 0,
    PropeKvwrite { has_qk_norm: bool } [2] => has_qk_norm as usize,
    PropeKvwriteWithIdx { has_qk_norm: bool } [2] => has_qk_norm as usize,
    Gqa256Decode { gate_idx: usize } [3] => gate_idx,
    Gqa256DecodeSplitS1 [1] => 0,
    Gqa256DecodeSplitS1Sub4 [1] => 0,
    Gqa256DecodeSplitS2 { gate_idx: usize } [3] => gate_idx,
    Gqa256SparseDecode { gate_idx: usize } [3] => gate_idx,
    Gqa256SparseDecodeSplitS1 [1] => 0,
    Gqa256SparseDecodeSplitS1Sub4 [1] => 0,
    Gqa256UsmSparseDecode { gate_idx: usize } [3] => gate_idx,
    Gqa256UsmSparseDecodeSplitS1 [1] => 0,
    Gqa256UsmSparseDecodeSplitS1Sub4 [1] => 0,
    Gqa256Prefill { gate_idx: usize } [3] => gate_idx,
    RmsnormFast { idx: usize } [4] => idx,
    RmsnormGeneric [1] => 0,
    ResidualAddF16 [1] => 0,
    FusedQknormRopeKvwrite { has_qk_norm: bool, is_q4: bool } [4] => (has_qk_norm as usize) * 2 + is_q4 as usize,
    CaptureAuxSlice [1] => 0,
    Eagle3DualRmsnormConcatFast { idx: usize } [4] => idx,
    Eagle3DualRmsnormConcatGeneric [1] => 0,
    EmbedLookup [1] => 0,
    GpuArgmaxF16Single [1] => 0,
    GpuArgmaxF16Stage1 [1] => 0,
    GpuArgmaxF16Stage2 [1] => 0,
    GpuArgmaxF32Single [1] => 0,
    GpuArgmaxF32Stage1 [1] => 0,
    GpuArgmaxF32Stage2 [1] => 0,
    F16ToF32Vec8 [1] => 0,
    F16ToF32Scalar [1] => 0,
    Q8LmHeadVerify { m_idx: usize, sk4: bool } [14] => m_idx * 2 + sk4 as usize,
    Q8LmHeadSlm { sk4: bool } [2] => sk4 as usize,
    Q8G128LinearF16 { split_k_idx: usize } [4] => split_k_idx,
    Q8G128LinearF16Verify { m_idx: usize, split_k_idx: usize } [28] => m_idx * 4 + split_k_idx,
    Q8G128DpasPrefillSlm [1] => 0,
    Q8G128GateUpSiluF16 { split_k_idx: usize } [4] => split_k_idx,
    GpuTopk64LogitsF16 [1] => 0,
    GpuTopk64LogitsF32 [1] => 0,
    Dflash2KvAppend [1] => 0,
    Dflash2RmsnormF32ToF16 { idx: usize } [3] => idx,
    Dflash2FusedConvProjPrep { b_idx: usize } [8] => b_idx,
    Dflash2FusedRmsnormConvPrep { b_idx: usize } [8] => b_idx,
    Dflash2FusedQkvBidirAttnDev [1] => 0,
    Dflash2FusedConvFinishRmsnorm { idx: usize, has_conv: bool } [6] => idx * 2 + has_conv as usize,
    Dflash2TopkCandidatesStage1 { is_f16: bool } [2] => is_f16 as usize,
    Dflash2TopkCandidatesStage2 { is_f16: bool } [2] => is_f16 as usize,
    Dflash2SelectorGates [1] => 0,
    GqaFlashDecodingSlm { sk_idx: usize, is_q4: bool } [6] => sk_idx * 2 + is_q4 as usize,
    GqaGroupFlashDecoding { gqa_idx: usize, is_q4: bool } [6] => gqa_idx * 2 + is_q4 as usize,
    GqaXmxPrefill128 { is_q4: bool } [2] => is_q4 as usize,
    SwaAttnDecode { sk_idx: usize, use_proj: bool } [8] => sk_idx * 2 + use_proj as usize,
    SwaAttnVerify { sk_idx: usize, use_proj: bool } [8] => sk_idx * 2 + use_proj as usize,
    SwaAttnDecodeQ8 { sk_idx: usize, use_proj: bool } [8] => sk_idx * 2 + use_proj as usize,
    SwaAttnVerifyQ8 { sk_idx: usize, use_proj: bool } [8] => sk_idx * 2 + use_proj as usize,
    Nvfp4GemvSlm { sk_idx: usize } [5] => sk_idx,
    Nvfp4DpasVerify { m_idx: usize, sk_idx: usize } [28] => m_idx * 4 + sk_idx,
    Nvfp4DpasPrefill [1] => 0,
    MoeNvfp4GateUpSwiglu { sk_idx: usize, softcap: bool } [6] => sk_idx * 2 + softcap as usize,
    MoeNvfp4DownAccum { sk_idx: usize } [3] => sk_idx,
    MoeNvfp4DownSconvRes { sk_idx: usize } [3] => sk_idx,
    MoeNvfp4GateUpSwigluGrouped { softcap: bool } [2] => softcap as usize,
    MoeNvfp4DownGroupedStage1 [1] => 0,
    MoeMxfp4GateUpSwiglu { sk_idx: usize } [3] => sk_idx,
    MoeMxfp4DownAccum { sk_idx: usize } [3] => sk_idx,
    MoeMxfp4GateUpSwigluGrouped [1] => 0,
    MoeMxfp4DownGroupedStage1 [1] => 0,
    GptOssRouterTopk [1] => 0,
    QkvBiasRopeKvwrite64 [1] => 0,
    Gqa64SinkDecode { sk_idx: usize } [4] => sk_idx,
    Gqa64SinkPrefill [1] => 0,
    AddBiasResidualF16 [1] => 0,
    ZeroPadRowsF16 [1] => 0,
    MlaRopeKvWrite [1] => 0,
    MlaAbsorbQ [1] => 0,
    MlaAbsorbedDecode { single_split: bool } [2] => single_split as usize,
    MlaSplitReduce [1] => 0,
    MlaExpandV { is_q8: bool } [2] => is_q8 as usize,
    MlaFlashPrefill [1] => 0,
    MlaRouterNoAuxTc [1] => 0,
    MlaRouterLogitsM1 [1] => 0,
    MlaRouterSelectM1 [1] => 0,
    MlaSiluMulF16 [1] => 0,
    MlaDequantCKv [1] => 0,
    MlaUnabsorbedFlashPrefillSlab { is_d128: bool } [2] => is_d128 as usize,
}

use HotKernel as H;

impl HotKernel {
    /// Map a W4A16 split-K factor (`1 | 2 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn w4a16_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_W4A16)
    }
    /// Map a MoE gate-up split-K factor (`1 | 4 | 8`) to its compact table index.
    #[inline]
    pub const fn moe_gu_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_MOE_GU)
    }
    /// Map a MoE down-projection split-K factor (`1 | 2 | 4`) to its compact table index.
    #[inline]
    pub const fn moe_dn_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_MOE_DN)
    }
    /// Map a grouped MoE down-projection split-K factor (`1 | 2 | 4 | 5`) to its compact table index.
    #[inline]
    pub const fn moe_dn_grp_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_MOE_DN_GRP)
    }
    /// Map a fused M=1 gate-up SiLU split-K factor (`1 | 2 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn silu_m1_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_SILU_M1)
    }
    /// Map an Inkling attention split-K factor (`1 | 4 | 8 | 16`) to its compact table index.
    #[inline]
    pub const fn inkling_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_INKLING)
    }
    /// Map a `Q8_0_G128` linear split-K factor (`1 | 2 | 4 | 8`) to its compact table index.
    #[inline]
    pub const fn q8_linear_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_Q8_LINEAR)
    }
}

#[derive(Clone, Copy)]
struct KernelMeta<'a> {
    idx: usize,
    name: &'a str,
    simd_size: u32,
    slm_size: u32,
}

#[inline]
fn is_esimd_sub(m: KernelMeta<'_>, sub: &str) -> bool {
    m.simd_size == 1 && m.name.contains(sub)
}

struct HotTable<'a> {
    units: &'a [Vec<KernelMeta<'a>>; U::ALL.len()],
    slots: Vec<Option<(u8, u16)>>,
    #[cfg(test)]
    touched: Vec<u32>,
}

impl<'a> HotTable<'a> {
    fn new(units: &'a [Vec<KernelMeta<'a>>; U::ALL.len()]) -> Self {
        Self {
            units,
            slots: vec![None; HOT_KERNEL_COUNT],
            #[cfg(test)]
            touched: vec![0; HOT_KERNEL_COUNT],
        }
    }

    fn pred(&mut self, key: HotKernel, unit: U, mut f: impl FnMut(KernelMeta<'_>) -> bool) {
        let idx = key.index();
        #[cfg(test)]
        {
            self.touched[idx] += 1;
        }
        let uid = unit.id() as usize;
        self.slots[idx] = self.units[uid]
            .iter()
            .copied()
            .find(|&m| f(m))
            .map(|m| (uid as u8, m.idx as u16));
    }

    fn sub(&mut self, key: HotKernel, unit: U, pat: &str) {
        self.pred(key, unit, |k| is_esimd_sub(k, pat));
    }

    fn finish(self) -> Vec<Option<(u8, u16)>> {
        #[cfg(test)]
        assert!(
            self.touched.iter().all(|&c| c == 1),
            "HotKernel table must resolve every slot exactly once"
        );
        self.slots
    }
}

macro_rules! bind_esimd {
    ($t:ident, $unit:expr => { $( $key:expr => $fmt:literal $(, $arg:expr )* );* $(;)? }) => {
        $( $t.sub($key, $unit, &format!($fmt $(, $arg)*)); )*
    };
}

macro_rules! bind_static {
    ($t:ident => { $( $unit:ident : $key:expr => $pat:literal );* $(;)? }) => {
        $( $t.sub($key, U::$unit, $pat); )*
    };
}

pub(crate) fn build_hot_kernel_table(units: &[&[Kernel]; U::ALL.len()]) -> Vec<Option<(u8, u16)>> {
    let meta: [Vec<KernelMeta<'_>>; U::ALL.len()] = std::array::from_fn(|uid| {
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
    units: &[Vec<KernelMeta<'_>>; U::ALL.len()],
) -> Vec<Option<(u8, u16)>> {
    let mut t = HotTable::new(units);
    resolve_static_esimd(&mut t);
    resolve_w4a16_gemv(&mut t);
    resolve_moe(&mut t);
    resolve_hc_qsa_ple(&mut t);
    resolve_gdn_gqa_rope(&mut t);
    resolve_norms_and_embed(&mut t);
    resolve_dflash2_and_flash(&mut t);
    resolve_swa_fp4_and_mla(&mut t);
    t.finish()
}

fn resolve_static_esimd(t: &mut HotTable<'_>) {
    bind_static!(t => {
        W4a16Gemv: H::FusedGateUpSiluVerifyM2Sk16 => "launch_fused_gate_up_silu_verify_slmILi2ELi16EE";
        W4a16Gemv: H::FusedGateUpSiluPrefillSlm => "launch_fused_gate_up_silu_prefill_slmERN";
        W4a16Gemv: H::FusedGateUpSiluDpas => "launch_fused_gate_up_silu_dpasERN";
        MoeW3a16: H::MoeW3a16DownGroupedXmxStage1 => "launch_moe_w3a16_down_grouped_xmx_stage1ERN";
        MoeW4a16: H::MoeW4a16DownGroupedXmxStage1 => "launch_moe_w4a16_down_grouped_xmx_stage1ERN";
        MoeW4a16: H::MoeBuildHotPackDev => "launch_moe_build_hot_pack_dev";
        MoeW4a16: H::MoeBuildBatchHotMetaDev => "launch_moe_build_batch_hot_meta_devERN";
        MoeW4a16: H::MoeBuildPrefillHotMetaDev => "launch_moe_build_prefill_hot_meta_dev";
        HcQsaPle: H::HcInputMix => "launch_hc_input_mix_implILi32ELi16EE";
        HcQsaPle: H::HcBlockInject => "launch_hc_block_inject_implILi32ELi16EE";
        HcQsaPle: H::Dhc4StreamRmsnormInjectPost => "launch_dhc_4stream_rmsnorm_inject_postERN";
        HcQsaPle: H::DhcSiluPad => "launch_dhc_silu_padERN";
        HcQsaPle: H::DhcGatedMix => "launch_dhc_gated_mixERN";
        HcQsaPle: H::MoeRouter512TopkM2Stage2Meta => "launch_moe_router_512_topk_m2_stage2_metaERN";
        HcQsaPle: H::MoeRouterStage1SharedGuGateM1 => "launch_moe_router_stage1_shared_gu_gate_m1ERN";
        HcQsaPle: H::MoeRouterStage2Fast256M1 => "launch_moe_router_stage2_fast_256_m1ERN";
        HcQsaPle: H::MoeRouterStage2Fast512M1 => "launch_moe_router_stage2_fast_512_m1ERN";
        HcQsaPle: H::RealPleGateConvAdd => "launch_real_ple_gate_conv_addERN";
        HcQsaPle: H::QsaIndexerPrepQk => "launch_qsa_indexer_prep_qkERN";
        HcQsaPle: H::QsaIndexerPrepQkBatched => "launch_qsa_indexer_prep_qk_batchedERN";
        GatedDeltanet: H::GdnStateCopy => "launch_gdn_state_copy";
        GatedDeltanet: H::GdnRestoreAndReplay36l => "launch_gdn_restore_and_replay_36l_implILb1EE";
        GqaRope: H::Gqa256DecodeSplitS1 => "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi8EE";
        GqaRope: H::Gqa256DecodeSplitS1Sub4 => "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi4EE";
        GqaRope: H::Gqa256SparseDecodeSplitS1 => "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi8EE";
        GqaRope: H::Gqa256SparseDecodeSplitS1Sub4 => "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi4EE";
        GqaRope: H::Gqa256UsmSparseDecodeSplitS1 => "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi8EE";
        GqaRope: H::Gqa256UsmSparseDecodeSplitS1Sub4 => "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE";
        NormsRope: H::RmsnormGeneric => "launch_rmsnormERN";
        NormsRope: H::Eagle3DualRmsnormConcatGeneric => "launch_eagle3_dual_rmsnorm_concatERN";
        EmbedSample: H::Q8G128DpasPrefillSlm => "launch_q8_g128_dpas_prefill_slmE";
        Dflash2: H::GpuTopk64LogitsF32 => "launch_gpu_topk64_logits_implIfE";
        Dflash2: H::Dflash2KvAppend => "launch_dflash2_kv_appendERN";
        Dflash2: H::Dflash2FusedQkvBidirAttnDev => "launch_dflash2_fused_qkv_bidir_attn_devERN";
        Dflash2: H::Dflash2SelectorGates => "launch_dflash2_selector_gatesERN";
        Nvfp4: H::Nvfp4DpasPrefill => "launch_nvfp4_dpas_prefillE";
        Nvfp4: H::MoeNvfp4DownGroupedStage1 => "launch_moe_nvfp4_down_grouped_xmx_stage1E";
        Mxfp4: H::MoeMxfp4GateUpSwigluGrouped => "launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE";
        Mxfp4: H::MoeMxfp4DownGroupedStage1 => "launch_moe_mxfp4_down_grouped_xmx_stage1E";
        Mxfp4: H::GptOssRouterTopk => "launch_gpt_oss_router_topkE";
        Gqa64Sink: H::QkvBiasRopeKvwrite64 => "launch_qkv_bias_rope_kvwrite_64E";
        Gqa64Sink: H::Gqa64SinkPrefill => "launch_gqa64_sink_prefillE";
        Gqa64Sink: H::AddBiasResidualF16 => "launch_add_bias_residual_f16E";
        Gqa64Sink: H::ZeroPadRowsF16 => "launch_zero_pad_rows_f16E";
        Mla: H::MlaRopeKvWrite => "launch_mla_rope_kv_writeE";
        Mla: H::MlaAbsorbQ => "launch_mla_absorb_qE";
        Mla: H::MlaSplitReduce => "launch_mla_split_reduceE";
        Mla: H::MlaFlashPrefill => "launch_mla_flash_prefillE";
        Mla: H::MlaRouterNoAuxTc => "launch_mla_router_noaux_tcE";
        Mla: H::MlaRouterLogitsM1 => "launch_mla_router_logits_m1E";
        Mla: H::MlaRouterSelectM1 => "launch_mla_router_select_m1E";
        Mla: H::MlaSiluMulF16 => "launch_mla_silu_mul_f16E";
        Mla: H::MlaDequantCKv => "launch_mla_dequant_c_kvE";
        Mla: H::MlaUnabsorbedFlashPrefillSlab { is_d128: false } => "launch_mla_unabsorbed_flash_prefill_slab_implILi192ELi256EE";
        Mla: H::MlaUnabsorbedFlashPrefillSlab { is_d128: true } => "launch_mla_unabsorbed_flash_prefill_slab_implILi128ELi128EE";
    });
}

fn resolve_w4a16_gemv(t: &mut HotTable<'_>) {
    for (sk_idx, sk) in SK_W4A16.into_iter().enumerate() {
        bind_esimd!(t, U::W4a16Gemv => {
            H::W4a16GemvHcInject { sk_idx } => "launch_w4a16_gemv_hc_inject_slmILi{sk}EE";
            H::W4a16M2HcInject { sk_idx } => "launch_w4a16_m2_hc_inject_slmILi{sk}EE";
            H::W4a16MbHcInject { m_idx: 0, sk_idx } => "launch_w4a16_mb_hc_inject_slmILi3ELi{sk}EE";
            H::W4a16MbHcInject { m_idx: 1, sk_idx } => "launch_w4a16_mb_hc_inject_slmILi4ELi{sk}EE";
        });
        for split in [false, true] {
            let tag = if split { "Lb1E" } else { "Lb0E" };
            bind_esimd!(t, U::W4a16Gemv => { H::W4a16GemvSlm { sk_idx, split } => "launch_w4a16_gemv_slmILi{sk}E{tag}"; });
            for m_idx in 0..8 {
                let m = m_idx + 1;
                bind_esimd!(t, U::W4a16Gemv => { H::W4a16DpasVerify { m_idx, sk_idx, split } => "launch_w4a16_dpas_verify_slmILi{m}ELi{sk}E{tag}"; });
            }
        }
    }
    for split in [false, true] {
        let s = usize::from(split);
        bind_esimd!(t, U::W4a16Gemv => {
            H::W4a16DpasPrefill { split } => "launch_w4a16_dpas_prefillILb{s}E";
            H::W4a16DpasPrefillSlm { split } => "launch_w4a16_dpas_prefill_slmILb{s}E";
        });
    }
    for (sk_idx, sk) in SK_SILU_M1.into_iter().enumerate() {
        bind_esimd!(t, U::W4a16Gemv => { H::FusedGateUpSiluM1 { sk_idx } => "launch_fused_gate_up_silu_m1ILi{sk}EE"; });
    }
    for m_idx in 0..7 {
        let m = m_idx + 2;
        bind_esimd!(t, U::W4a16Gemv => {
            H::FusedGateUpSiluVerify { m_idx, sk8: false } => "launch_fused_gate_up_silu_verify_slmILi{m}ELi4EE";
            H::FusedGateUpSiluVerify { m_idx, sk8: true } => "launch_fused_gate_up_silu_verify_slmILi{m}ELi8EE";
        });
    }
}

fn resolve_moe(t: &mut HotTable<'_>) {
    for (sk_idx, sk) in SK_MOE_GU.into_iter().enumerate() {
        for softcap in [false, true] {
            let tag = if softcap { "Lb1" } else { "Lb0" };
            bind_esimd!(t, U::MoeW3a16 => {
                H::MoeW3a16GateUpSwiglu { sk_idx, softcap } => "launch_moe_w3a16_gate_up_swiglu_implILi{sk}E{tag}E";
                H::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap } => "launch_moe_w3a16_gate_up_swiglu_grouped_implILi{sk}E{tag}EE";
            });
            bind_esimd!(t, U::MoeW4a16 => {
                H::MoeW4a16GateUpSwiglu { sk_idx, softcap } => "launch_moe_gate_up_swiglu_implILi{sk}E{tag}EE";
                H::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap } => "launch_moe_gate_up_swiglu_grouped_implILi{sk}E{tag}EE";
            });
        }
    }
    for softcap in [false, true] {
        let tag = if softcap { "Lb1" } else { "Lb0" };
        bind_esimd!(t, U::MoeW3a16 => { H::MoeW3a16GateUpSwigluXmx { softcap } => "launch_moe_w3a16_gate_up_swiglu_xmx_implI{tag}EE"; });
        bind_esimd!(t, U::MoeW4a16 => { H::MoeW4a16GateUpSwigluXmx { softcap } => "launch_moe_w4a16_gate_up_swiglu_xmx_implI{tag}EE"; });
    }
    for (sk_idx, sk) in SK_MOE_DN.into_iter().enumerate() {
        bind_esimd!(t, U::MoeW3a16 => {
            H::MoeW3a16DownAccum { sk_idx } => "launch_moe_w3a16_down_accum_implILi{sk}EE";
            H::MoeW3a16DownGroupedStage1 { sk_idx } => "launch_moe_w3a16_down_grouped_stage1ILi{sk}EE";
        });
        bind_esimd!(t, U::MoeW4a16 => {
            H::MoeW4a16DownAccum { sk_idx } => "launch_moe_down_accum_implILi{sk}EE";
            H::MoeW4a16DownAccumHcInject { sk_idx } => "launch_moe_down_accum_hc_inject_implILi{sk}EE";
            H::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx } => "launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi{sk}EE";
            H::MoeW4a16DownM2HcInject { sk_idx } => "launch_moe_w4a16_down_m2_hc_inject_implILi{sk}EE";
            H::MoeW4a16DownMbHcInject { m_idx: 0, sk_idx } => "launch_moe_w4a16_down_mb_hc_inject_implILi3ELi{sk}EE";
            H::MoeW4a16DownMbHcInject { m_idx: 1, sk_idx } => "launch_moe_w4a16_down_mb_hc_inject_implILi4ELi{sk}EE";
        });
    }
    for (sk_idx, sk) in SK_MOE_DN_GRP.into_iter().enumerate() {
        bind_esimd!(t, U::MoeW4a16 => { H::MoeW4a16DownGroupedStage1 { sk_idx } => "launch_moe_w4a16_down_grouped_stage1ILi{sk}EE"; });
    }
    for vec64 in [false, true] {
        t.pred(H::MoeW3a16DownReduceStage2 { vec64 }, U::MoeW3a16, |k| {
            is_esimd_sub(k, "launch_moe_w3a16_down_reduce_stage2ERN")
                && (k.name.ends_with("0_") != vec64)
        });
        t.pred(H::MoeW4a16DownReduceStage2 { vec64 }, U::MoeW4a16, |k| {
            is_esimd_sub(k, "launch_moe_w4a16_down_reduce_stage2ERN")
                && (k.name.ends_with("0_") != vec64)
        });
        let pat = if vec64 {
            "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE"
        } else {
            "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi16ELi16EE"
        };
        t.sub(
            H::MoeW4a16DownReduceStage2HcInject { vec64 },
            U::MoeW4a16,
            pat,
        );
    }
}

fn resolve_hc_qsa_ple(t: &mut HotTable<'_>) {
    for m_idx in 0..8 {
        let m = m_idx + 1;
        for (st10, st) in [(false, 8), (true, 10)] {
            bind_esimd!(t, U::HcQsaPle => {
                H::Dhc4FusedNormDownSilu { m_idx, st10 } => "launch_dhc4_fused_norm_down_silu_implILi{m}ELi{st}EE";
                H::Dhc4Q8FusedNormDownSilu { m_idx, st10 } => "launch_dhc4_q8_fused_norm_down_silu_implILi{m}ELi{st}EE";
            });
        }
        for (sk_idx, sk) in [(0, 1), (1, 2), (2, 3)] {
            bind_esimd!(t, U::HcQsaPle => {
                H::Dhc4FusedUpGatedMix { m_idx, sk_idx } => "launch_dhc4_fused_up_gated_mix_implILi{m}ELi{sk}EE";
                H::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx } => "launch_dhc4_q8_fused_up_gated_mix_implILi{m}ELi{sk}EE";
            });
        }
        bind_esimd!(t, U::HcQsaPle => {
            H::GdnAbProjF16 { cm_idx: m_idx, k40: false } => "launch_gdn_ab_proj_f16_implILi{m}ELi16EE";
            H::GdnAbProjF16 { cm_idx: m_idx, k40: true } => "launch_gdn_ab_proj_f16_implILi{m}ELi40EE";
        });
        let rpat = format!("launch_moe_router_512_topk_implILi{m}EE");
        t.pred(H::MoeRouter512TopkStage1 { m_idx }, U::HcQsaPle, |k| {
            is_esimd_sub(k, &rpat) && k.name.ends_with("nd_itemILi1EEEE_")
        });
        t.pred(H::MoeRouter512TopkStage2 { m_idx }, U::HcQsaPle, |k| {
            is_esimd_sub(k, &rpat) && k.name.ends_with("nd_itemILi1EEEE0_")
        });
    }
    for chunk64 in [false, true] {
        let (c, l) = if chunk64 { (64, 8) } else { (32, 16) };
        for has_res in [false, true] {
            for has_b in [false, true] {
                let (r, b) = (usize::from(has_res), usize::from(has_b));
                bind_esimd!(t, U::HcQsaPle => {
                    H::HcDualBlockInject { chunk64, has_res, has_b } => "launch_hc_dual_block_inject_implILi{c}ELi{l}ELb{r}ELb{b}EE";
                });
            }
        }
    }
    bind_esimd!(t, U::HcQsaPle => {
        H::MoeRouter512TopkMbStage2Meta { m_idx: 0 } => "launch_moe_router_512_topk_mb_stage2_meta_implILi3EE";
        H::MoeRouter512TopkMbStage2Meta { m_idx: 1 } => "launch_moe_router_512_topk_mb_stage2_meta_implILi4EE";
    });
    for m_idx in 0..4 {
        let m_val = m_idx + 1;
        bind_esimd!(t, U::HcQsaPle => { H::MoeRouterStage1WithSharedGu { m_idx } => "launch_moe_router_stage1_with_shared_gu_implILi{m_val}EE"; });
    }
    t.pred(H::MoeRouter512TopkPrefillStage1, U::HcQsaPle, |k| {
        is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi2E")
    });
    t.pred(H::MoeRouter512TopkPrefillStage2, U::HcQsaPle, |k| {
        is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi1E")
    });
    t.pred(H::QsaIndexerScoreTopkStage1, U::HcQsaPle, |k| {
        k.simd_size == 1 && k.slm_size == 0 && k.name.contains("launch_qsa_indexer_score_topkER")
    });
    t.pred(H::QsaIndexerScoreTopkStage2, U::HcQsaPle, |k| {
        k.simd_size == 1 && k.slm_size > 0 && k.name.contains("launch_qsa_indexer_score_topkER")
    });
    t.pred(H::QsaIndexerScoreTopkBatchedStage1, U::HcQsaPle, |k| {
        k.simd_size == 1
            && k.slm_size == 0
            && k.name.contains("launch_qsa_indexer_score_topk_batchedER")
    });
    t.pred(H::QsaIndexerScoreTopkBatchedStage2, U::HcQsaPle, |k| {
        k.simd_size == 1
            && k.slm_size > 0
            && k.name.contains("launch_qsa_indexer_score_topk_batchedER")
    });
}

fn resolve_gdn_gqa_rope(t: &mut HotTable<'_>) {
    for has_bias in [false, true] {
        let b = usize::from(has_bias);
        bind_esimd!(t, U::GatedDeltanet => { H::GdnConv1dSilu { has_bias } => "launch_gdn_conv1d_silu_implILb{b}EE"; });
        for m_idx in 0..4 {
            let mv = m_idx + 1;
            bind_esimd!(t, U::GatedDeltanet => { H::GdnAbConv1dSiluFused { m_idx, has_bias } => "launch_gdn_ab_conv1d_silu_fused_implILi{mv}ELb{b}EE"; });
        }
    }
    for (gate_idx, (gc, gf)) in [(0, 0), (1, 1), (2, 1)].into_iter().enumerate() {
        let g = format!("ILNS_12AttnGateTypeE{gc}ELb{gf}E");
        bind_esimd!(t, U::GatedDeltanet => {
            H::GdnRecurrentM1 { gate_idx } => "launch_gdn_recurrent_m1{g}E";
            H::GdnRecurrentM2PingPong { gate_idx } => "launch_gdn_recurrent_m2_pingpong{g}E";
            H::GdnRecurrentBatched { gate_idx } => "launch_gdn_recurrent_batched{g}E";
            H::GdnRecurrentBatchedPingPong { gate_idx } => "launch_gdn_recurrent_batched_pingpong{g}E";
        });
        let pchk = format!("launch_gdn_chunked_prefill_impl{g}E");
        t.pred(
            H::GdnChunkedPrefillStageA { gate_idx },
            U::GatedDeltanet,
            |k| is_esimd_sub(k, &pchk) && k.name.contains("nd_itemILi2E"),
        );
        t.pred(
            H::GdnChunkedPrefillStageB { gate_idx },
            U::GatedDeltanet,
            |k| is_esimd_sub(k, &pchk) && k.name.contains("nd_itemILi1E"),
        );
        bind_esimd!(t, U::GqaRope => {
            H::Gqa256Decode { gate_idx } => "launch_qwen38_gqa_decode_256_impl{g}E";
            H::Gqa256DecodeSplitS2 { gate_idx } => "launch_qwen38_gqa_decode_256_split_s2_impl{g}Li16EE";
            H::Gqa256SparseDecode { gate_idx } => "launch_qwen38_gqa_sparse_decode_256_impl{g}E";
            H::Gqa256UsmSparseDecode { gate_idx } => "launch_qwen38_gqa_usm_sparse_decode_256_impl{g}E";
            H::Gqa256Prefill { gate_idx } => "launch_qwen38_gqa_prefill_256_impl{g}E";
        });
    }
    for has_qk_norm in [false, true] {
        let qk = usize::from(has_qk_norm);
        bind_esimd!(t, U::GqaRope => {
            H::PropeKvwrite { has_qk_norm } => "launch_qwen38_qknorm_prope_kvwrite_implILb{qk}EE";
            H::PropeKvwriteWithIdx { has_qk_norm } => "launch_qwen38_qknorm_prope_kvwrite_with_idx_implILb{qk}EE";
        });
    }
}

fn resolve_norms_and_embed(t: &mut HotTable<'_>) {
    for (idx, (th, mc)) in RMS_FAST.into_iter().enumerate() {
        bind_esimd!(t, U::NormsRope => {
            H::RmsnormFast { idx } => "launch_rmsnorm_fastILi{th}ELi{mc}EE";
            H::Eagle3DualRmsnormConcatFast { idx } => "launch_eagle3_dual_rmsnorm_concat_fastILi{th}ELi{mc}EE";
        });
    }
    t.pred(H::ResidualAddF16, U::NormsRope, |k| {
        is_esimd_sub(k, "launch_residual_add_f16") && k.name.contains("nd_itemILi1EEEE_")
    });
    t.pred(H::CaptureAuxSlice, U::NormsRope, |k| {
        is_esimd_sub(k, "launch_capture_aux_slice") && k.name.contains("nd_itemILi2EEEE_")
    });
    for has_qk_norm in [false, true] {
        for is_q4 in [false, true] {
            let (qk, q4) = (usize::from(has_qk_norm), usize::from(is_q4));
            bind_esimd!(t, U::NormsRope => { H::FusedQknormRopeKvwrite { has_qk_norm, is_q4 } => "launch_fused_qknorm_rope_kvwrite_implILb0ELb{qk}ELb{q4}EE"; });
        }
    }
    t.pred(H::EmbedLookup, U::EmbedSample, |k| k.name == "_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_");
    t.pred(H::GpuArgmaxF16Single, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.contains("nd_itemILi2EEEE0_")
    });
    t.pred(H::GpuArgmaxF16Stage1, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi2EEEE_")
    });
    t.pred(H::GpuArgmaxF16Stage2, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi1EEEE_")
    });
    t.pred(H::GpuArgmaxF32Single, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.contains("nd_itemILi2EEEE0_")
    });
    t.pred(H::GpuArgmaxF32Stage1, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.ends_with("nd_itemILi2EEEE_")
    });
    t.pred(H::GpuArgmaxF32Stage2, U::EmbedSample, |k| {
        is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.ends_with("nd_itemILi1EEEE_")
    });
    t.pred(H::F16ToF32Vec8, U::EmbedSample, |k| {
        k.name.contains("launch_f16_to_f32") && k.name.contains("nd_item")
    });
    t.pred(H::F16ToF32Scalar, U::EmbedSample, |k| {
        k.name.contains("launch_f16_to_f32")
            && !k.name.contains("nd_item")
            && !k.name.contains("Rounded")
    });
    for (sk4, sk) in [(false, 2), (true, 4)] {
        bind_esimd!(t, U::EmbedSample => { H::Q8LmHeadSlm { sk4 } => "launch_q8_lm_head_slmILi{sk}EE"; });
        for m_idx in 0..7 {
            let m = m_idx + 2;
            bind_esimd!(t, U::EmbedSample => { H::Q8LmHeadVerify { m_idx, sk4 } => "launch_q8_lm_head_verify_slmILi{m}ELi{sk}EE"; });
        }
    }
    for (split_k_idx, sk) in SK_Q8_LINEAR.into_iter().enumerate() {
        bind_esimd!(t, U::EmbedSample => {
            H::Q8G128LinearF16 { split_k_idx } => "launch_q8_g128_linear_f16_slmILi{sk}EE";
            H::Q8G128GateUpSiluF16 { split_k_idx } => "launch_q8_g128_gate_up_silu_f16_slmILi{sk}EE";
        });
        for m_idx in 0..7 {
            let m = m_idx + 2;
            bind_esimd!(t, U::EmbedSample => { H::Q8G128LinearF16Verify { m_idx, split_k_idx } => "launch_q8_g128_linear_f16_verify_slmILi{m}ELi{sk}EE"; });
        }
    }
}

fn resolve_dflash2_and_flash(t: &mut HotTable<'_>) {
    t.pred(H::GpuTopk64LogitsF16, U::Dflash2, |k| {
        is_esimd_sub(k, "launch_gpu_topk64_logits_impl") && k.name.contains("half")
    });
    for (idx, (th, mc)) in DF2_RMS_FAST.into_iter().enumerate() {
        bind_esimd!(t, U::Dflash2 => {
            H::Dflash2RmsnormF32ToF16 { idx } => "launch_dflash2_rmsnorm_f32_to_f16_fastILi{th}ELi{mc}EE";
            H::Dflash2FusedConvFinishRmsnorm { idx, has_conv: false } => "launch_dflash2_fused_conv_finish_rmsnorm_fastILi{th}ELi{mc}ELb0EE";
            H::Dflash2FusedConvFinishRmsnorm { idx, has_conv: true } => "launch_dflash2_fused_conv_finish_rmsnorm_fastILi{th}ELi{mc}ELb1EE";
        });
    }
    for b_idx in 0..8 {
        let b = b_idx + 1;
        bind_esimd!(t, U::Dflash2 => {
            H::Dflash2FusedConvProjPrep { b_idx } => "launch_dflash2_fused_conv_proj_prep_implILi{b}EE";
            H::Dflash2FusedRmsnormConvPrep { b_idx } => "launch_dflash2_fused_rmsnorm_conv_prep_implILi{b}EE";
        });
    }
    for is_f16 in [false, true] {
        let fn_pat = if is_f16 {
            "launch_dflash2_topk_candidates_f16ERN"
        } else {
            "launch_dflash2_topk_candidatesERN"
        };
        t.pred(H::Dflash2TopkCandidatesStage1 { is_f16 }, U::Dflash2, |k| {
            is_esimd_sub(k, fn_pat) && !k.name.ends_with("0_")
        });
        t.pred(H::Dflash2TopkCandidatesStage2 { is_f16 }, U::Dflash2, |k| {
            is_esimd_sub(k, fn_pat) && k.name.ends_with("0_")
        });
    }
    for is_q4 in [false, true] {
        let q4 = usize::from(is_q4);
        for (sk_idx, sk) in SK_FLASH.into_iter().enumerate() {
            bind_esimd!(t, U::FlashAttn => { H::GqaFlashDecodingSlm { sk_idx, is_q4 } => "launch_gqa_flash_decoding_slmILi{sk}ELb{q4}EE"; });
        }
        for (gqa_idx, gqa) in GQA_FLASH.into_iter().enumerate() {
            bind_esimd!(t, U::FlashAttn => { H::GqaGroupFlashDecoding { gqa_idx, is_q4 } => "launch_gqa_group_flash_decodingILi{gqa}ELi8ELb{q4}EE"; });
        }
        bind_esimd!(t, U::FlashAttn => { H::GqaXmxPrefill128 { is_q4 } => "xmx_prefill_forward_implILb{q4}EE"; });
    }
}

fn resolve_swa_fp4_and_mla(t: &mut HotTable<'_>) {
    for (sk_idx, sk) in SK_INKLING.into_iter().enumerate() {
        for use_proj in [false, true] {
            let p = usize::from(use_proj);
            bind_esimd!(t, U::SwaAttn => {
                H::SwaAttnDecode { sk_idx, use_proj } => "launch_inkling_attn_decode_implILi{sk}ELb{p}EE";
                H::SwaAttnVerify { sk_idx, use_proj } => "launch_inkling_attn_verify_implILi{sk}ELb{p}EE";
                H::SwaAttnDecodeQ8 { sk_idx, use_proj } => "launch_inkling_attn_decode_q8_implILi{sk}ELb{p}EE";
                H::SwaAttnVerifyQ8 { sk_idx, use_proj } => "launch_inkling_attn_verify_q8_implILi{sk}ELb{p}EE";
            });
        }
        bind_esimd!(t, U::Gqa64Sink => { H::Gqa64SinkDecode { sk_idx } => "launch_gqa64_sink_decode_implILi{sk}EE"; });
    }
    for (sk_idx, sk) in SK_W4A16.into_iter().enumerate() {
        bind_esimd!(t, U::Nvfp4 => { H::Nvfp4GemvSlm { sk_idx } => "launch_nvfp4_gemv_slmILi{sk}EE"; });
    }
    for (m_idx, mb) in (2..=8).enumerate() {
        for (sk_idx, sk) in SK_Q8_LINEAR.into_iter().enumerate() {
            bind_esimd!(t, U::Nvfp4 => { H::Nvfp4DpasVerify { m_idx, sk_idx } => "launch_nvfp4_dpas_verify_slmILi{mb}ELi{sk}EE"; });
        }
    }
    for (sk_idx, sk) in SK_MOE_GU.into_iter().enumerate() {
        bind_esimd!(t, U::Nvfp4 => {
            H::MoeNvfp4GateUpSwiglu { sk_idx, softcap: false } => "launch_moe_nvfp4_gate_up_swiglu_implILi{sk}ELb0EE";
            H::MoeNvfp4GateUpSwiglu { sk_idx, softcap: true } => "launch_moe_nvfp4_gate_up_swiglu_implILi{sk}ELb1EE";
        });
    }
    for (sk_idx, sk) in SK_MOE_DN.into_iter().enumerate() {
        bind_esimd!(t, U::Nvfp4 => {
            H::MoeNvfp4DownAccum { sk_idx } => "launch_moe_nvfp4_down_accum_implILi{sk}EE";
            H::MoeNvfp4DownSconvRes { sk_idx } => "launch_moe_nvfp4_down_sconv_res_implILi{sk}EE";
        });
        bind_esimd!(t, U::Mxfp4 => {
            H::MoeMxfp4GateUpSwiglu { sk_idx } => "launch_moe_mxfp4_gate_up_swiglu_implILi{sk}EE";
            H::MoeMxfp4DownAccum { sk_idx } => "launch_moe_mxfp4_down_accum_implILi{sk}EE";
        });
    }
    bind_esimd!(t, U::Nvfp4 => {
        H::MoeNvfp4GateUpSwigluGrouped { softcap: false } => "launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb0EE";
        H::MoeNvfp4GateUpSwigluGrouped { softcap: true } => "launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb1EE";
    });
    bind_esimd!(t, U::Mla => {
        H::MlaAbsorbedDecode { single_split: false } => "launch_mla_absorbed_decode_implILb0EE";
        H::MlaAbsorbedDecode { single_split: true } => "launch_mla_absorbed_decode_implILb1EE";
        H::MlaExpandV { is_q8: false } => "launch_mla_expand_v_implILb0EE";
        H::MlaExpandV { is_q8: true } => "launch_mla_expand_v_implILb1EE";
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit::KernelUnit;

    fn meta(idx: usize, name: &'static str, simd_size: u32, slm_size: u32) -> KernelMeta<'static> {
        KernelMeta {
            idx,
            name,
            simd_size,
            slm_size,
        }
    }

    #[test]
    fn hot_kernel_indices_are_bijective_and_resolve_parity() {
        assert_eq!(HOT_KERNEL_COUNT, 641);
        let mut units: [Vec<KernelMeta<'_>>; KernelUnit::ALL.len()] =
            std::array::from_fn(|_| Vec::new());
        units[KernelUnit::W4a16Gemv.id() as usize] = vec![
            meta(0, "_ZTSZZ_launch_w4a16_gemv_slmILi8ELb0EE_sycl", 16, 0),
            meta(1, "_ZTSZZ_launch_w4a16_gemv_slmILi8ELb0EE_esimd", 1, 0),
            meta(
                2,
                "_ZTSZZ_launch_w4a16_dpas_verify_slmILi4ELi8ELb1EE_esimd",
                1,
                0,
            ),
        ];
        units[KernelUnit::HcQsaPle.id() as usize] = vec![
            meta(0, "_ZTSZZ_launch_qsa_indexer_score_topkERNS_EUl_E_", 1, 0),
            meta(
                1,
                "_ZTSZZ_launch_qsa_indexer_score_topkERN_EUl_E0_",
                1,
                1024,
            ),
        ];
        units[KernelUnit::MoeW4a16.id() as usize] = vec![
            meta(0, "_ZTSZZ_launch_moe_w4a16_down_reduce_stage2ERN_E_", 1, 0),
            meta(1, "_ZTSZZ_launch_moe_w4a16_down_reduce_stage2ERN_E0_", 1, 0),
        ];
        units[KernelUnit::EmbedSample.id() as usize] = vec![meta(
            0,
            "_ZTSZZ_launch_q8_g128_linear_f16_slmILi8EE_esimd",
            1,
            0,
        )];
        let table = resolve_hot_table_from_meta(&units);
        assert_eq!(
            table[HotKernel::W4a16GemvSlm {
                sk_idx: HotKernel::w4a16_sk_idx(8).unwrap(),
                split: false
            }
            .index()],
            Some((KernelUnit::W4a16Gemv.id() as u8, 1))
        );
        assert_eq!(
            table[HotKernel::W4a16DpasVerify {
                m_idx: 3,
                sk_idx: HotKernel::w4a16_sk_idx(8).unwrap(),
                split: true
            }
            .index()],
            Some((KernelUnit::W4a16Gemv.id() as u8, 2))
        );
        assert_eq!(
            table[HotKernel::QsaIndexerScoreTopkStage1.index()],
            Some((KernelUnit::HcQsaPle.id() as u8, 0))
        );
        assert_eq!(
            table[HotKernel::QsaIndexerScoreTopkStage2.index()],
            Some((KernelUnit::HcQsaPle.id() as u8, 1))
        );
        assert_eq!(
            table[HotKernel::MoeW4a16DownReduceStage2 { vec64: true }.index()],
            Some((KernelUnit::MoeW4a16.id() as u8, 0))
        );
        assert_eq!(
            table[HotKernel::MoeW4a16DownReduceStage2 { vec64: false }.index()],
            Some((KernelUnit::MoeW4a16.id() as u8, 1))
        );
        assert_eq!(
            table[HotKernel::Q8G128LinearF16 {
                split_k_idx: HotKernel::q8_linear_sk_idx(8).unwrap()
            }
            .index()],
            Some((KernelUnit::EmbedSample.id() as u8, 0))
        );
    }
}
