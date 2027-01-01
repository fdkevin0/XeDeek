//! Pre-resolved hot [`Kernel`] table populated once at
//! [`KernelCatalog`](crate::catalog::KernelCatalog) load time.

use crate::module::Kernel;
use crate::unit::KernelUnit as U;
use crate::zebin::ZeExecutionEnv;

const SK_W4A16: [i32; 3] = [1, 8, 16];
const SK_1_8: [i32; 2] = [1, 8];
const SK_1_2: [i32; 2] = [1, 2];
const SK_1_4: [i32; 2] = [1, 4];
const SK_MOE_DN_GRP: [i32; 3] = [1, 4, 5];
const SK_1_16: [i32; 2] = [1, 16];
pub(crate) const GQA256_SPLITS: u32 = 32;
const GQA_FLASH: [i32; 3] = [2, 4, 5];
const M_148: [usize; 3] = [1, 4, 8];
const M_48: [usize; 2] = [4, 8];
const M_14: [usize; 2] = [1, 4];
const MOE_LOWBIT_POLICIES: [&str; 6] = [
    "11Iq4XsPolicy",
    "9Q3KPolicy",
    "12Iq3XxsPolicy",
    "10Iq3SPolicy",
    "9Q2KPolicy",
    "9Iq2Policy",
];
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

macro_rules! hot_kernels {
    (
        $(
            $name:ident $( { $( $field:ident : $ty:ty ),* $(,)? } )?
            @ $unit:ident
            $( [$cnt:expr] => $local:expr )?
            ; $resolver:expr
        ),* $(,)?
    ) => {
        /// Typed key for hot pre-resolved kernels inside [`KernelCatalog`](crate::catalog::KernelCatalog).
        #[expect(missing_docs, reason = "self-explanatory enum of pre-resolved ESIMD kernel symbol keys")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum HotKernel {
            $( $name $( { $( $field: $ty ),* } )?, )*
        }

        #[repr(usize)]
        enum HotGroup { $( $name, )* }

        const HOT_LAYOUT: ([usize; [ $( hot_kernels!(@cnt $( $cnt )?) ),* ].len()], usize) =
            prefix_offsets([ $( hot_kernels!(@cnt $( $cnt )?) ),* ]);
        const HOT_OFFSETS: &[usize] = &HOT_LAYOUT.0;
        pub(crate) const HOT_KERNEL_COUNT: usize = HOT_LAYOUT.1;

        impl HotKernel {
            /// Compilation unit that owns this kernel.
            #[inline]
            pub const fn unit(self) -> U {
                match self {
                    $( Self::$name { .. } => U::$unit, )*
                }
            }

            #[inline]
            pub(crate) const fn index(self) -> usize {
                match self {
                    $(
                        Self::$name $( { $( $field ),* } )? =>
                            HOT_OFFSETS[HotGroup::$name as usize] + hot_kernels!(@local $( $local )?),
                    )*
                }
            }
        }

        fn resolve_all(t: &mut HotTable<'_>) {
            $(
                {
                    let f: fn(&mut HotTable<'_>, U) = $resolver;
                    f(t, U::$unit);
                }
            )*
        }
    };
    (@cnt $cnt:expr) => { $cnt };
    (@cnt) => { 1 };
    (@local $local:expr) => { $local };
    (@local) => { 0 };
}

macro_rules! sub1 {
    ($key:expr, $pat:literal) => {
        |t, u| t.sub($key, u, $pat)
    };
}

macro_rules! pred1 {
    ($key:expr, env($mock:expr, $simd:expr, $slm:expr), $f:expr) => {
        |t, u| t.pred_env($key, u, $mock, $simd, $slm, $f)
    };
    ($key:expr, $mock:expr, $f:expr) => {
        |t, u| t.pred_esimd($key, u, $mock, $f)
    };
}

use HotKernel as H;

hot_kernels! {
    // W4a16Gemv (24)
    W4a16GemvSlm { sk_idx: usize } @ W4a16Gemv [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::W4a16GemvSlm { sk_idx }, |sk| format!("launch_w4a16_gemv_slmILi{sk}EE")),
    W4a16GemvHcInject { sk_idx: usize } @ W4a16Gemv [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::W4a16GemvHcInject { sk_idx }, |sk| format!("launch_w4a16_gemv_hc_inject_slmILi{sk}EE")),
    W4a16MbHcInject { sk_idx: usize } @ W4a16Gemv [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::W4a16MbHcInject { sk_idx }, |sk| format!("launch_w4a16_mb_hc_inject_slmILi{sk}EE")),
    W4a16DpasVerify { m8: bool, sk8: bool } @ W4a16Gemv [4] => (m8 as usize) * 2 + sk8 as usize ;
        |t, u| t.for_vals_sk(u, &M_48, &SK_1_8, |mi, si| H::W4a16DpasVerify { m8: mi == 1, sk8: si == 1 }, |m, sk| format!("launch_w4a16_dpas_verify_slmILi{m}ELi{sk}EE")),
    W4a16DpasVerifyM4Sk16 @ W4a16Gemv ; sub1!(H::W4a16DpasVerifyM4Sk16, "launch_w4a16_dpas_verify_slmILi4ELi16EE"),
    W4a16DpasPrefill @ W4a16Gemv ; sub1!(H::W4a16DpasPrefill, "launch_w4a16_dpas_prefillERN"),
    W4a16DpasPrefillSlm @ W4a16Gemv ; sub1!(H::W4a16DpasPrefillSlm, "launch_w4a16_dpas_prefill_slmERN"),
    FusedGateUpSiluM1 { sk_idx: usize } @ W4a16Gemv [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::FusedGateUpSiluM1 { sk_idx }, |sk| format!("launch_fused_gate_up_silu_m1ILi{sk}EE")),
    FusedGateUpSiluVerify { m8: bool } @ W4a16Gemv [2] => m8 as usize ;
        |t, u| t.for_vals(u, &M_48, |mi| H::FusedGateUpSiluVerify { m8: mi == 1 }, |m| format!("launch_fused_gate_up_silu_verify_slmILi{m}ELi8EE")),
    FusedGateUpSiluVerifyM4Sk16 @ W4a16Gemv ; sub1!(H::FusedGateUpSiluVerifyM4Sk16, "launch_fused_gate_up_silu_verify_slmILi4ELi16EE"),
    FusedGateUpSiluPrefillSlm @ W4a16Gemv ; sub1!(H::FusedGateUpSiluPrefillSlm, "launch_fused_gate_up_silu_prefill_slmERN"),
    FusedGateUpSiluDpas @ W4a16Gemv ; sub1!(H::FusedGateUpSiluDpas, "launch_fused_gate_up_silu_dpasERN"),

    // MoeW3a16 (10)
    MoeW3a16GateUpSwiglu { sk8: bool } @ MoeW3a16 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW3a16GateUpSwiglu { sk8: i == 1 }, |sk| format!("launch_moe_w3a16_gate_up_swiglu_implILi{sk}EE")),
    MoeW3a16DownAccum { sk2: bool } @ MoeW3a16 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeW3a16DownAccum { sk2: i == 1 }, |sk| format!("launch_moe_w3a16_down_accum_implILi{sk}EE")),
    MoeW3a16GateUpSwigluXmx @ MoeW3a16 ; sub1!(H::MoeW3a16GateUpSwigluXmx, "launch_moe_w3a16_gate_up_swiglu_xmx_implERN"),
    MoeW3a16GateUpSwigluGrouped { sk8: bool } @ MoeW3a16 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW3a16GateUpSwigluGrouped { sk8: i == 1 }, |sk| format!("launch_moe_w3a16_gate_up_swiglu_grouped_implILi{sk}EE")),
    MoeW3a16DownGroupedXmxStage1 @ MoeW3a16 ; sub1!(H::MoeW3a16DownGroupedXmxStage1, "launch_moe_w3a16_down_grouped_xmx_stage1ERN"),
    MoeW3a16DownGroupedStage1 { sk4: bool } @ MoeW3a16 [2] => sk4 as usize ;
        |t, u| t.for_sk(u, &SK_1_4, |i| H::MoeW3a16DownGroupedStage1 { sk4: i == 1 }, |sk| format!("launch_moe_w3a16_down_grouped_stage1ILi{sk}EE")),

    // MoeW4a16 (24)
    MoeW4a16DownAccum { sk2: bool } @ MoeW4a16 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeW4a16DownAccum { sk2: i == 1 }, |sk| format!("launch_moe_down_accum_implILi{sk}EE")),
    MoeW4a16DownAccumHcInject { sk2: bool } @ MoeW4a16 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeW4a16DownAccumHcInject { sk2: i == 1 }, |sk| format!("launch_moe_down_accum_hc_inject_implILi{sk}EE")),
    MoeBuildHotPackDev @ MoeW4a16 ; sub1!(H::MoeBuildHotPackDev, "launch_moe_build_hot_pack_dev"),
    MoeBuildBatchHotMetaDev @ MoeW4a16 ; sub1!(H::MoeBuildBatchHotMetaDev, "launch_moe_build_batch_hot_meta_devERN"),
    MoeBuildPrefillHotMetaDev @ MoeW4a16 ; sub1!(H::MoeBuildPrefillHotMetaDev, "launch_moe_build_prefill_hot_meta_dev"),
    MoeW4a16GateUpSwiglu { sk8: bool } @ MoeW4a16 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW4a16GateUpSwiglu { sk8: i == 1 }, |sk| format!("launch_moe_gate_up_swiglu_implILi{sk}EE")),
    MoeW4a16GateUpSwigluXmx @ MoeW4a16 ; sub1!(H::MoeW4a16GateUpSwigluXmx, "launch_moe_w4a16_gate_up_swiglu_xmx_implERN"),
    MoeW4a16GateUpSwigluGrouped { sk8: bool } @ MoeW4a16 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW4a16GateUpSwigluGrouped { sk8: i == 1 }, |sk| format!("launch_moe_gate_up_swiglu_grouped_implILi{sk}EE")),
    MoeW4a16DownGroupedXmxStage1 @ MoeW4a16 ; sub1!(H::MoeW4a16DownGroupedXmxStage1, "launch_moe_w4a16_down_grouped_xmx_stage1ERN"),
    MoeW4a16DownGroupedStage1 { sk_idx: usize } @ MoeW4a16 [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_MOE_DN_GRP, |sk_idx| H::MoeW4a16DownGroupedStage1 { sk_idx }, |sk| format!("launch_moe_w4a16_down_grouped_stage1ILi{sk}EE")),
    MoeW4a16DownReduceStage2 { vec64: bool } @ MoeW4a16 [2] => vec64 as usize ; |t, u| {
        for vec64 in [false, true] {
            let mock = if vec64 {
                "_ZTS_mock_moe_slots_v1_abi_launch_moe_w4a16_down_reduce_stage2ERN_E_"
            } else {
                "_ZTS_mock_moe_slots_v1_abi_launch_moe_w4a16_down_reduce_stage2ERN_E0_"
            };
            t.pred_esimd(H::MoeW4a16DownReduceStage2 { vec64 }, u, mock, |k| is_esimd_sub(k, "launch_moe_w4a16_down_reduce_stage2ERN") && (k.name.ends_with("0_") != vec64));
        }
    },
    MoeW4a16DownReduceStage2HcInject { vec64: bool } @ MoeW4a16 [2] => vec64 as usize ; |t, u| {
        t.sub(H::MoeW4a16DownReduceStage2HcInject { vec64: false }, u, "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi16ELi16EE");
        t.sub(H::MoeW4a16DownReduceStage2HcInject { vec64: true }, u, "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE");
    },
    MoeW4a16DownReduceStage2HcInjectSharedDn { sk4: bool } @ MoeW4a16 [2] => sk4 as usize ;
        |t, u| t.for_sk(u, &SK_1_4, |i| H::MoeW4a16DownReduceStage2HcInjectSharedDn { sk4: i == 1 }, |sk| format!("launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi{sk}EE")),
    MoeW4a16DownMbHcInject { sk2: bool } @ MoeW4a16 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeW4a16DownMbHcInject { sk2: i == 1 }, |sk| format!("launch_moe_w4a16_down_mb_hc_inject_orderedILi4ELi{sk}EE")),

    // HcQsaPle (54)
    Dhc4FusedNormDownSilu { m_tier: usize, st10: bool } @ HcQsaPle [6] => m_tier * 2 + st10 as usize ;
        |t, u| t.for_vals_bool(u, &M_148, |m_tier, st10| H::Dhc4FusedNormDownSilu { m_tier, st10 }, |m, st10| format!("launch_dhc4_fused_norm_down_silu_rowsILi{m}ELi{}EE", if st10 { 10 } else { 8 })),
    Dhc4FusedUpGatedMix { m_tier: usize, sk3: bool } @ HcQsaPle [6] => m_tier * 2 + sk3 as usize ;
        |t, u| t.for_vals_bool(u, &M_148, |m_tier, sk3| H::Dhc4FusedUpGatedMix { m_tier, sk3 }, |m, sk3| format!("launch_dhc4_fused_up_gated_mix_implILi{m}ELi{}EE", if sk3 { 3 } else { 1 })),
    Dhc4Q8FusedNormDownSilu { m_tier: usize, st10: bool } @ HcQsaPle [6] => m_tier * 2 + st10 as usize ;
        |t, u| t.for_vals_bool(u, &M_148, |m_tier, st10| H::Dhc4Q8FusedNormDownSilu { m_tier, st10 }, |m, st10| format!("launch_dhc4_q8_fused_norm_down_silu_rowsILi{m}ELi{}EE", if st10 { 10 } else { 8 })),
    Dhc4Q8FusedUpGatedMix { m_tier: usize, sk3: bool } @ HcQsaPle [6] => m_tier * 2 + sk3 as usize ;
        |t, u| t.for_vals_bool(u, &M_148, |m_tier, sk3| H::Dhc4Q8FusedUpGatedMix { m_tier, sk3 }, |m, sk3| format!("launch_dhc4_q8_fused_up_gated_mix_implILi{m}ELi{}EE", if sk3 { 3 } else { 1 })),
    HcInputMix @ HcQsaPle ; sub1!(H::HcInputMix, "launch_hc_input_mix_implILi32ELi16EE"),
    HcBlockInject @ HcQsaPle ; sub1!(H::HcBlockInject, "launch_hc_block_inject_implILi32ELi16EE"),
    HcDualBlockInject { chunk64: bool } @ HcQsaPle [2] => chunk64 as usize ; |t, u| {
        t.sub(H::HcDualBlockInject { chunk64: false }, u, "launch_hc_dual_block_inject_implILi32ELi16EE");
        t.sub(H::HcDualBlockInject { chunk64: true }, u, "launch_hc_dual_block_inject_implILi64ELi8EE");
    },
    Dhc4StreamRmsnormInjectPost @ HcQsaPle ; sub1!(H::Dhc4StreamRmsnormInjectPost, "launch_dhc_4stream_rmsnorm_inject_postERN"),
    DhcSiluPad @ HcQsaPle ; sub1!(H::DhcSiluPad, "launch_dhc_silu_padERN"),
    DhcGatedMix @ HcQsaPle ; sub1!(H::DhcGatedMix, "launch_dhc_gated_mixERN"),
    GdnAbProjF16 { m4: bool, k40: bool } @ HcQsaPle [4] => (m4 as usize) * 2 + k40 as usize ;
        |t, u| t.for_vals_bool(u, &M_14, |mi, k40| H::GdnAbProjF16 { m4: mi == 1, k40 }, |m, k40| format!("launch_gdn_ab_proj_f16_implILi{m}ELi{}EE", if k40 { 40 } else { 16 })),
    MoeRouter512TopkStage1 { m_tier: usize } @ HcQsaPle [3] => m_tier ;
        |t, u| t.for_vals(u, &M_148, |m_tier| H::MoeRouter512TopkStage1 { m_tier }, |m| format!("launch_moe_router_512_topk_stage1_implILi{m}EE")),
    MoeRouter512TopkStage2 @ HcQsaPle ; sub1!(H::MoeRouter512TopkStage2, "launch_moe_router_512_topk_stage2ERN"),
    MoeRouter512TopkMbStage2Meta @ HcQsaPle ; sub1!(H::MoeRouter512TopkMbStage2Meta, "launch_moe_router_512_topk_mb_stage2_metaERN"),
    MoeRouter512TopkPrefillStage1 @ HcQsaPle ; pred1!(H::MoeRouter512TopkPrefillStage1, "_ZTS_mock_launch_moe_router_512_topk_prefill_nd_itemILi2EEEE_", |k| is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi2E")),
    MoeRouter512TopkPrefillStage2 @ HcQsaPle ; pred1!(H::MoeRouter512TopkPrefillStage2, "_ZTS_mock_launch_moe_router_512_topk_prefill_nd_itemILi1EEEE_", |k| is_esimd_sub(k, "launch_moe_router_512_topk_prefill") && k.name.contains("nd_itemILi1E")),
    MoeRouterStage1WithSharedGu { m4: bool } @ HcQsaPle [2] => m4 as usize ;
        |t, u| t.for_vals(u, &M_14, |mi| H::MoeRouterStage1WithSharedGu { m4: mi == 1 }, |m| format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE")),
    MoeRouterStage1SharedGuGateM1 @ HcQsaPle ; sub1!(H::MoeRouterStage1SharedGuGateM1, "launch_moe_router_stage1_shared_gu_gate_m1ERN"),
    MoeRouterStage2Fast256M1 @ HcQsaPle ; sub1!(H::MoeRouterStage2Fast256M1, "launch_moe_router_stage2_fast_256_m1ERN"),
    MoeRouterStage2Fast512M1 @ HcQsaPle ; sub1!(H::MoeRouterStage2Fast512M1, "launch_moe_router_stage2_fast_512_m1ERN"),
    RealPleGateConvAdd @ HcQsaPle ; sub1!(H::RealPleGateConvAdd, "launch_real_ple_gate_conv_addERN"),
    QsaIndexerPrepQk @ HcQsaPle ; sub1!(H::QsaIndexerPrepQk, "launch_qsa_indexer_prep_qkERN"),
    QsaIndexerPrepQkBatched @ HcQsaPle ; sub1!(H::QsaIndexerPrepQkBatched, "launch_qsa_indexer_prep_qk_batchedERN"),
    QsaIndexerScoreTopkStage1 @ HcQsaPle ; pred1!(H::QsaIndexerScoreTopkStage1, env("_ZTS_mock_launch_qsa_indexer_score_topkERN_s1_", 1, 0), |k| k.simd_size == 1 && k.slm_size == 0 && k.name.contains("launch_qsa_indexer_score_topkER")),
    QsaIndexerScoreTopkStage2 @ HcQsaPle ; pred1!(H::QsaIndexerScoreTopkStage2, env("_ZTS_mock_launch_qsa_indexer_score_topkERN_s2_", 1, 1024), |k| k.simd_size == 1 && k.slm_size > 0 && k.name.contains("launch_qsa_indexer_score_topkER")),
    QsaIndexerScoreTopkBatchedStage1 @ HcQsaPle ; pred1!(H::QsaIndexerScoreTopkBatchedStage1, env("_ZTS_mock_launch_qsa_indexer_score_topk_batchedERN_s1_", 1, 0), |k| k.simd_size == 1 && k.slm_size == 0 && k.name.contains("launch_qsa_indexer_score_topk_batchedER")),
    QsaIndexerScoreTopkBatchedStage2 @ HcQsaPle ; pred1!(H::QsaIndexerScoreTopkBatchedStage2, env("_ZTS_mock_launch_qsa_indexer_score_topk_batchedERN_s2_", 1, 1024), |k| k.simd_size == 1 && k.slm_size > 0 && k.name.contains("launch_qsa_indexer_score_topk_batchedER")),

    // GatedDeltanet (11)
    GdnConv1dSilu @ GatedDeltanet ; sub1!(H::GdnConv1dSilu, "launch_gdn_conv1d_silu_implERN"),
    GdnAbConv1dSiluFused { m4: bool } @ GatedDeltanet [2] => m4 as usize ;
        |t, u| t.for_vals(u, &M_14, |mi| H::GdnAbConv1dSiluFused { m4: mi == 1 }, |m| format!("launch_gdn_ab_conv1d_silu_fused_implILi{m}EE")),
    GdnRecurrentM1 @ GatedDeltanet ; sub1!(H::GdnRecurrentM1, "launch_gdn_recurrent_m1ERN"),
    GdnRecurrentM2PingPong @ GatedDeltanet ; sub1!(H::GdnRecurrentM2PingPong, "launch_gdn_recurrent_m2_pingpongERN"),
    GdnRecurrentBatched @ GatedDeltanet ; sub1!(H::GdnRecurrentBatched, "launch_gdn_recurrent_batchedERN"),
    GdnRecurrentBatchedPingPong @ GatedDeltanet ; sub1!(H::GdnRecurrentBatchedPingPong, "launch_gdn_recurrent_batched_pingpongERN"),
    GdnStateCopy @ GatedDeltanet ; sub1!(H::GdnStateCopy, "launch_gdn_state_copy"),
    GdnChunkedPrefillStageA @ GatedDeltanet ; pred1!(H::GdnChunkedPrefillStageA, "_ZTS_mock_launch_gdn_chunked_prefill_implERN_nd_itemILi2EEEE_", |k| is_esimd_sub(k, "launch_gdn_chunked_prefill_implERN") && k.name.contains("nd_itemILi2E")),
    GdnChunkedPrefillStageB @ GatedDeltanet ; pred1!(H::GdnChunkedPrefillStageB, "_ZTS_mock_launch_gdn_chunked_prefill_implERN_nd_itemILi1EEEE_", |k| is_esimd_sub(k, "launch_gdn_chunked_prefill_implERN") && k.name.contains("nd_itemILi1E")),
    GdnRestoreAndReplay36l @ GatedDeltanet ; sub1!(H::GdnRestoreAndReplay36l, "launch_gdn_restore_and_replay_36l_implILb1EE"),

    // GqaRope (24)
    PropeKvwrite @ GqaRope ; sub1!(H::PropeKvwrite, "launch_qwen38_qknorm_prope_kvwrite_implERN"),
    PropeKvwriteWithIdx @ GqaRope ; sub1!(H::PropeKvwriteWithIdx, "launch_qwen38_qknorm_prope_kvwrite_with_idx_implERN"),
    Gqa256Decode { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256Decode { kv_idx }, |kv| format!("launch_qwen38_gqa_decode_256_implILNS_11KvQuantModeE{kv}EE")),
    Gqa256DecodeSplitS1 { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256DecodeSplitS1 { kv_idx }, |kv| format!("launch_qwen38_gqa_decode_256_split_s1_implILi16ELNS_11KvQuantModeE{kv}EE")),
    Gqa256DecodeSplitS2 @ GqaRope ; sub1!(H::Gqa256DecodeSplitS2, "launch_qwen38_gqa_decode_256_split_s2_implILi16EE"),
    Gqa256SparseDecode { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256SparseDecode { kv_idx }, |kv| format!("launch_qwen38_gqa_sparse_decode_256_implILi{GQA256_SPLITS}ELNS_11KvQuantModeE{kv}EE")),
    Gqa256SparseDecodeSplitS1 { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256SparseDecodeSplitS1 { kv_idx }, |kv| format!("launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELNS_11KvQuantModeE{kv}EE")),
    Gqa256UsmSparseDecode { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256UsmSparseDecode { kv_idx }, |kv| format!("launch_qwen38_gqa_usm_sparse_decode_256_implILi{GQA256_SPLITS}ELNS_11KvQuantModeE{kv}EE")),
    Gqa256UsmSparseDecodeSplitS1 { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256UsmSparseDecodeSplitS1 { kv_idx }, |kv| format!("launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELNS_11KvQuantModeE{kv}EE")),
    Gqa256Prefill { kv_idx: usize } @ GqaRope [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa256Prefill { kv_idx }, |kv| format!("launch_qwen38_gqa_prefill_256_implILNS_11KvQuantModeE{kv}EE")),

    // NormsRope (13)
    RmsnormFast { idx: usize } @ NormsRope [4] => idx ;
        |t, u| t.for_pairs(u, &RMS_FAST, |idx| H::RmsnormFast { idx }, |th, mc| format!("launch_rmsnorm_fastILi{th}ELi{mc}EE")),
    RmsnormGeneric @ NormsRope ; sub1!(H::RmsnormGeneric, "launch_rmsnormERN"),
    ResidualAddF16 @ NormsRope ; pred1!(H::ResidualAddF16, "_ZTS_mock_launch_residual_add_f16_nd_itemILi1EEEE_", |k| is_esimd_sub(k, "launch_residual_add_f16") && k.name.contains("nd_itemILi1EEEE_")),
    FusedQknormRopeKvwrite @ NormsRope ; sub1!(H::FusedQknormRopeKvwrite, "launch_fused_qknorm_rope_kvwrite_implERN"),
    CaptureAuxSlice @ NormsRope ; pred1!(H::CaptureAuxSlice, "_ZTS_mock_launch_capture_aux_slice_nd_itemILi2EEEE_", |k| is_esimd_sub(k, "launch_capture_aux_slice") && k.name.contains("nd_itemILi2EEEE_")),
    Eagle3DualRmsnormConcatFast { idx: usize } @ NormsRope [4] => idx ;
        |t, u| t.for_pairs(u, &RMS_FAST, |idx| H::Eagle3DualRmsnormConcatFast { idx }, |th, mc| format!("launch_eagle3_dual_rmsnorm_concat_fastILi{th}ELi{mc}EE")),
    Eagle3DualRmsnormConcatGeneric @ NormsRope ; sub1!(H::Eagle3DualRmsnormConcatGeneric, "launch_eagle3_dual_rmsnorm_concatERN"),

    // EmbedSample (27)
    DenseF16 @ EmbedSample ; sub1!(H::DenseF16, "launch_dense_f16ERN"),
    DenseF16SplitK @ EmbedSample ; sub1!(H::DenseF16SplitK, "launch_dense_f16_splitkERN"),
    DenseF16DpasPrefill @ EmbedSample ; sub1!(H::DenseF16DpasPrefill, "launch_dense_f16_dpas_prefillERN"),
    EmbedLookup @ EmbedSample ; pred1!(H::EmbedLookup, env("_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_", 16, 0), |k| k.name == "_ZTSZN6xedeek7kernels19launch_embed_lookupERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfEPKiPS7_iiEUlNS2_7nd_itemILi1EEEE_"),
    GpuArgmaxF16Single @ EmbedSample ; pred1!(H::GpuArgmaxF16Single, "_ZTS_mock_launch_gpu_argmax_f16_nd_itemILi2EEEE0_", |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.contains("nd_itemILi2EEEE0_")),
    GpuArgmaxF16Stage1 @ EmbedSample ; pred1!(H::GpuArgmaxF16Stage1, "_ZTS_mock_launch_gpu_argmax_f16_nd_itemILi2EEEE_", |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi2EEEE_")),
    GpuArgmaxF16Stage2 @ EmbedSample ; pred1!(H::GpuArgmaxF16Stage2, "_ZTS_mock_launch_gpu_argmax_f16_nd_itemILi1EEEE_", |k| is_esimd_sub(k, "launch_gpu_argmax_f16") && k.name.ends_with("nd_itemILi1EEEE_")),
    GpuArgmaxF32Single @ EmbedSample ; pred1!(H::GpuArgmaxF32Single, "_ZTS_mock_launch_gpu_argmax_f32_nd_itemILi2EEEE0_", |k| is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.contains("nd_itemILi2EEEE0_")),
    GpuArgmaxF32Stage1 @ EmbedSample ; pred1!(H::GpuArgmaxF32Stage1, "_ZTS_mock_launch_gpu_argmax_f32_nd_itemILi2EEEE_", |k| is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.ends_with("nd_itemILi2EEEE_")),
    GpuArgmaxF32Stage2 @ EmbedSample ; pred1!(H::GpuArgmaxF32Stage2, "_ZTS_mock_launch_gpu_argmax_f32_nd_itemILi1EEEE_", |k| is_esimd_sub(k, "launch_gpu_argmax_f32") && k.name.ends_with("nd_itemILi1EEEE_")),
    GpuArgmaxTop1ProbF32Stage1 @ EmbedSample ; sub1!(H::GpuArgmaxTop1ProbF32Stage1, "launch_gpu_argmax_top1_prob_f32_stage1"),
    GpuArgmaxTop1ProbF32Stage2 @ EmbedSample ; sub1!(H::GpuArgmaxTop1ProbF32Stage2, "launch_gpu_argmax_top1_prob_f32_stage2"),
    F16ToF32Vec8 @ EmbedSample ; pred1!(H::F16ToF32Vec8, env("_ZTS_mock_launch_f16_to_f32_nd_itemILi1EEEE_", 16, 0), |k| k.name.contains("launch_f16_to_f32") && k.name.contains("nd_item")),
    F16ToF32Scalar @ EmbedSample ; pred1!(H::F16ToF32Scalar, env("_ZTS_mock_launch_f16_to_f32_scalar_", 16, 0), |k| k.name.contains("launch_f16_to_f32") && !k.name.contains("nd_item") && !k.name.contains("Rounded")),
    Q8LmHeadVerify { m8: bool } @ EmbedSample [2] => m8 as usize ;
        |t, u| t.for_vals(u, &M_48, |mi| H::Q8LmHeadVerify { m8: mi == 1 }, |m| format!("launch_q8_lm_head_verify_slmILi{m}ELi4EE")),
    Q8LmHeadSlm { sk4: bool } @ EmbedSample [2] => sk4 as usize ;
        |t, u| t.for_bool(u, |sk4| H::Q8LmHeadSlm { sk4 }, |b| format!("launch_q8_lm_head_slmILi{}EE", if b == 1 { 4 } else { 2 })),
    Q8G128LinearF16 { sk8: bool } @ EmbedSample [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::Q8G128LinearF16 { sk8: i == 1 }, |sk| format!("launch_q8_g128_linear_f16_slmILi{sk}EE")),
    Q8G128LinearF16Verify { m8: bool, sk8: bool } @ EmbedSample [4] => (m8 as usize) * 2 + sk8 as usize ;
        |t, u| t.for_vals_sk(u, &M_48, &SK_1_8, |mi, si| H::Q8G128LinearF16Verify { m8: mi == 1, sk8: si == 1 }, |m, sk| format!("launch_q8_g128_linear_f16_verify_slmILi{m}ELi{sk}EE")),
    Q8G128DpasPrefillSlm @ EmbedSample ; sub1!(H::Q8G128DpasPrefillSlm, "launch_q8_g128_dpas_prefill_slmE"),
    Q8G128GateUpSiluF16 { sk8: bool } @ EmbedSample [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::Q8G128GateUpSiluF16 { sk8: i == 1 }, |sk| format!("launch_q8_g128_gate_up_silu_f16_slmILi{sk}EE")),

    // Dflash2 (21)
    GpuTopk64LogitsF16 @ Dflash2 ; pred1!(H::GpuTopk64LogitsF16, "_ZTS_mock_launch_gpu_topk64_logits_implIhalfE", |k| is_esimd_sub(k, "launch_gpu_topk64_logits_impl") && k.name.contains("half")),
    GpuTopk64LogitsF32 @ Dflash2 ; sub1!(H::GpuTopk64LogitsF32, "launch_gpu_topk64_logits_implIfE"),
    Dflash2KvAppend @ Dflash2 ; sub1!(H::Dflash2KvAppend, "launch_dflash2_kv_appendERN"),
    Dflash2RmsnormF32ToF16 { idx: usize } @ Dflash2 [3] => idx ;
        |t, u| t.for_pairs(u, &DF2_RMS_FAST, |idx| H::Dflash2RmsnormF32ToF16 { idx }, |th, mc| format!("launch_dflash2_rmsnorm_f32_to_f16_fastILi{th}ELi{mc}EE")),
    Dflash2FusedConvProjPrep { m_tier: usize } @ Dflash2 [3] => m_tier ;
        |t, u| t.for_vals(u, &M_148, |m_tier| H::Dflash2FusedConvProjPrep { m_tier }, |b| format!("launch_dflash2_fused_conv_proj_prep_implILi{b}EE")),
    Dflash2FusedRmsnormConvPrep { m_tier: usize } @ Dflash2 [3] => m_tier ;
        |t, u| t.for_vals(u, &M_148, |m_tier| H::Dflash2FusedRmsnormConvPrep { m_tier }, |b| format!("launch_dflash2_fused_rmsnorm_conv_prep_implILi{b}EE")),
    Dflash2FusedQkvBidirAttnDev @ Dflash2 ; sub1!(H::Dflash2FusedQkvBidirAttnDev, "launch_dflash2_fused_qkv_bidir_attn_devERN"),
    Dflash2FusedConvFinishRmsnorm { idx: usize } @ Dflash2 [3] => idx ;
        |t, u| t.for_pairs(u, &DF2_RMS_FAST, |idx| H::Dflash2FusedConvFinishRmsnorm { idx }, |th, mc| format!("launch_dflash2_fused_conv_finish_rmsnorm_fastILi{th}ELi{mc}EE")),
    Dflash2TopkCandidatesStage1 { is_f16: bool } @ Dflash2 [2] => is_f16 as usize ; |t, u| {
        for (is_f16, pat) in [(false, "launch_dflash2_topk_candidatesERN"), (true, "launch_dflash2_topk_candidates_f16ERN")] {
            let mock = format!("_ZTS_mock_{pat}_E_");
            t.pred_esimd(H::Dflash2TopkCandidatesStage1 { is_f16 }, u, &mock, |k| is_esimd_sub(k, pat) && !k.name.ends_with("0_"));
        }
    },
    Dflash2TopkCandidatesStage2 { is_f16: bool } @ Dflash2 [2] => is_f16 as usize ; |t, u| {
        for (is_f16, pat) in [(false, "launch_dflash2_topk_candidatesERN"), (true, "launch_dflash2_topk_candidates_f16ERN")] {
            let mock = format!("_ZTS_mock_{pat}_E0_");
            t.pred_esimd(H::Dflash2TopkCandidatesStage2 { is_f16 }, u, &mock, |k| is_esimd_sub(k, pat) && k.name.ends_with("0_"));
        }
    },
    Dflash2SelectorGates @ Dflash2 ; sub1!(H::Dflash2SelectorGates, "launch_dflash2_selector_gatesERN"),

    // FlashAttn (22)
    GqaFlashDecodingSlm { sk16: bool, kv_idx: usize } @ FlashAttn [6] => (sk16 as usize) * 3 + kv_idx ;
        |t, u| t.for_sk_kv(u, &SK_1_16, |i, kv_idx| H::GqaFlashDecodingSlm { sk16: i == 1, kv_idx }, |sk, kv| format!("launch_gqa_flash_decoding_slmILi{sk}ELNS_11KvQuantModeE{kv}EE")),
    GqaGroupFlashDecoding { gqa_idx: usize, kv_idx: usize } @ FlashAttn [9] => gqa_idx * 3 + kv_idx ;
        |t, u| t.for_sk_kv(u, &GQA_FLASH, |gqa_idx, kv_idx| H::GqaGroupFlashDecoding { gqa_idx, kv_idx }, |gqa, kv| format!("launch_gqa_group_flash_decodingILi{gqa}ELi8ELNS_11KvQuantModeE{kv}EE")),
    Gqa128DecodeSplitS1 { kv_idx: usize } @ FlashAttn [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::Gqa128DecodeSplitS1 { kv_idx }, |kv| format!("launch_gqa_decode_128_split_s1ILNS_11KvQuantModeE{kv}EE")),
    Gqa128DecodeSplitS2 @ FlashAttn ; sub1!(H::Gqa128DecodeSplitS2, "launch_gqa_decode_128_split_s2ERN"),
    GqaXmxPrefill128 { kv_idx: usize } @ FlashAttn [3] => kv_idx ;
        |t, u| t.for_kv(u, |kv_idx| H::GqaXmxPrefill128 { kv_idx }, |kv| format!("xmx_prefill_forward_implILNS_11KvQuantModeE{kv}EE")),

    // SwaAttn (8)
    SwaAttnDecode { sk16: bool } @ SwaAttn [2] => sk16 as usize ;
        |t, u| t.for_sk(u, &SK_1_16, |i| H::SwaAttnDecode { sk16: i == 1 }, |sk| format!("launch_inkling_attn_decode_implILi{sk}EE")),
    SwaAttnVerify { sk16: bool } @ SwaAttn [2] => sk16 as usize ;
        |t, u| t.for_sk(u, &SK_1_16, |i| H::SwaAttnVerify { sk16: i == 1 }, |sk| format!("launch_inkling_attn_verify_implILi{sk}EE")),
    SwaAttnDecodeQ8 { sk16: bool } @ SwaAttn [2] => sk16 as usize ;
        |t, u| t.for_sk(u, &SK_1_16, |i| H::SwaAttnDecodeQ8 { sk16: i == 1 }, |sk| format!("launch_inkling_attn_decode_q8_implILi{sk}EE")),
    SwaAttnVerifyQ8 { sk16: bool } @ SwaAttn [2] => sk16 as usize ;
        |t, u| t.for_sk(u, &SK_1_16, |i| H::SwaAttnVerifyQ8 { sk16: i == 1 }, |sk| format!("launch_inkling_attn_verify_q8_implILi{sk}EE")),

    // Nvfp4 (19)
    Nvfp4GemvSlm { sk_idx: usize } @ Nvfp4 [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::Nvfp4GemvSlm { sk_idx }, |sk| format!("launch_nvfp4_gemv_slmILi{sk}EE")),
    Nvfp4DpasVerify { m8: bool, sk8: bool } @ Nvfp4 [4] => (m8 as usize) * 2 + sk8 as usize ;
        |t, u| t.for_vals_sk(u, &M_48, &SK_1_8, |mi, si| H::Nvfp4DpasVerify { m8: mi == 1, sk8: si == 1 }, |m, sk| format!("launch_nvfp4_dpas_verify_slmILi{m}ELi{sk}EE")),
    Nvfp4DpasPrefill @ Nvfp4 ; sub1!(H::Nvfp4DpasPrefill, "launch_nvfp4_dpas_prefillE"),
    MoeNvfp4GateUpSwiglu { sk8: bool } @ Nvfp4 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeNvfp4GateUpSwiglu { sk8: i == 1 }, |sk| format!("launch_moe_nvfp4_gate_up_swiglu_implILi{sk}EE")),
    MoeNvfp4UpRelu2 { sk8: bool } @ Nvfp4 [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeNvfp4UpRelu2 { sk8: i == 1 }, |sk| format!("launch_moe_nvfp4_up_relu2_implILi{sk}EE")),
    MoeNvfp4DownAccum { sk2: bool } @ Nvfp4 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeNvfp4DownAccum { sk2: i == 1 }, |sk| format!("launch_moe_nvfp4_down_accum_implILi{sk}EE")),
    MoeNvfp4DownSconvRes { sk2: bool } @ Nvfp4 [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeNvfp4DownSconvRes { sk2: i == 1 }, |sk| format!("launch_moe_nvfp4_down_sconv_res_implILi{sk}EE")),
    MoeNvfp4GateUpSwigluGrouped @ Nvfp4 ; sub1!(H::MoeNvfp4GateUpSwigluGrouped, "launch_moe_nvfp4_gate_up_swiglu_grouped_xmxE"),
    MoeNvfp4GateUpSwigluGroupedVerify @ Nvfp4 ; sub1!(H::MoeNvfp4GateUpSwigluGroupedVerify, "launch_moe_nvfp4_gate_up_swiglu_grouped_verifyILi8EE"),
    MoeNvfp4UpRelu2Grouped @ Nvfp4 ; sub1!(H::MoeNvfp4UpRelu2Grouped, "launch_moe_nvfp4_up_relu2_grouped_xmxE"),
    MoeNvfp4UpRelu2GroupedVerify @ Nvfp4 ; sub1!(H::MoeNvfp4UpRelu2GroupedVerify, "launch_moe_nvfp4_up_relu2_grouped_verifyILi8EE"),
    MoeNvfp4DownGroupedStage1 @ Nvfp4 ; sub1!(H::MoeNvfp4DownGroupedStage1, "launch_moe_nvfp4_down_grouped_xmx_stage1E"),
    MoeNvfp4DownGroupedVerifyStage1 @ Nvfp4 ; sub1!(H::MoeNvfp4DownGroupedVerifyStage1, "launch_moe_nvfp4_down_grouped_verify_stage1ILi4EE"),

    // Mxfp4 (13)
    MoeMxfp4GateUpSwiglu { sk4: bool } @ Mxfp4 [2] => sk4 as usize ;
        |t, u| t.for_sk(u, &SK_1_4, |i| H::MoeMxfp4GateUpSwiglu { sk4: i == 1 }, |sk| format!("launch_moe_mxfp4_gate_up_swiglu_implILi{sk}EE")),
    MoeMxfp4DownAccum { sk4: bool } @ Mxfp4 [2] => sk4 as usize ;
        |t, u| t.for_sk(u, &SK_1_4, |i| H::MoeMxfp4DownAccum { sk4: i == 1 }, |sk| format!("launch_moe_mxfp4_down_accum_implILi{sk}EE")),
    MoeMxfp4GateUpSwigluGrouped @ Mxfp4 ; sub1!(H::MoeMxfp4GateUpSwigluGrouped, "launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE"),
    MoeMxfp4GateUpSwigluGroupedVerify @ Mxfp4 ; sub1!(H::MoeMxfp4GateUpSwigluGroupedVerify, "launch_moe_mxfp4_gate_up_swiglu_grouped_verifyILi8EE"),
    MoeMxfp4DownGroupedStage1 @ Mxfp4 ; sub1!(H::MoeMxfp4DownGroupedStage1, "launch_moe_mxfp4_down_grouped_xmx_stage1E"),
    MoeMxfp4DownGroupedVerifyStage1 @ Mxfp4 ; sub1!(H::MoeMxfp4DownGroupedVerifyStage1, "launch_moe_mxfp4_down_grouped_verify_stage1ILi4EE"),
    MoeMxfp4UpRelu2 { sk4: bool } @ Mxfp4 [2] => sk4 as usize ;
        |t, u| t.for_sk(u, &SK_1_4, |i| H::MoeMxfp4UpRelu2 { sk4: i == 1 }, |sk| format!("launch_moe_mxfp4_up_relu2_implILi{sk}EE")),
    MoeMxfp4UpRelu2Grouped @ Mxfp4 ; sub1!(H::MoeMxfp4UpRelu2Grouped, "launch_moe_mxfp4_up_relu2_grouped_xmxE"),
    MoeMxfp4UpRelu2GroupedVerify @ Mxfp4 ; sub1!(H::MoeMxfp4UpRelu2GroupedVerify, "launch_moe_mxfp4_up_relu2_grouped_verifyILi8EE"),
    GptOssRouterTopk @ Mxfp4 ; sub1!(H::GptOssRouterTopk, "launch_gpt_oss_router_topkE"),

    // Gqa64Sink (5)
    QkvBiasRopeKvwrite64 @ Gqa64Sink ; sub1!(H::QkvBiasRopeKvwrite64, "launch_qkv_bias_rope_kvwrite_64E"),
    Gqa64SinkDecode { sk16: bool } @ Gqa64Sink [2] => sk16 as usize ;
        |t, u| t.for_sk(u, &SK_1_16, |i| H::Gqa64SinkDecode { sk16: i == 1 }, |sk| format!("launch_gqa64_sink_decode_implILi{sk}EE")),
    Gqa64SinkPrefill @ Gqa64Sink ; sub1!(H::Gqa64SinkPrefill, "launch_gqa64_sink_prefillE"),
    ZeroPadRowsF16 @ Gqa64Sink ; sub1!(H::ZeroPadRowsF16, "launch_zero_pad_rows_f16E"),

    // Mla (15)
    MlaRopeKvWrite @ Mla ; sub1!(H::MlaRopeKvWrite, "launch_mla_rope_kv_writeE"),
    MlaAbsorbQ @ Mla ; sub1!(H::MlaAbsorbQ, "launch_mla_absorb_qE"),
    MlaAbsorbedDecode { single_split: bool } @ Mla [2] => single_split as usize ;
        |t, u| t.for_bool(u, |single_split| H::MlaAbsorbedDecode { single_split }, |b| format!("launch_mla_absorbed_decode_implILb{b}EE")),
    MlaSplitReduce @ Mla ; sub1!(H::MlaSplitReduce, "launch_mla_split_reduceE"),
    MlaExpandV { is_q8: bool } @ Mla [2] => is_q8 as usize ;
        |t, u| t.for_bool(u, |is_q8| H::MlaExpandV { is_q8 }, |b| format!("launch_mla_expand_v_implILb{b}EE")),
    MlaFlashPrefill @ Mla ; sub1!(H::MlaFlashPrefill, "launch_mla_flash_prefillE"),
    MlaRouterNoAuxTc @ Mla ; sub1!(H::MlaRouterNoAuxTc, "launch_mla_router_noaux_tcE"),
    MlaRouterLogitsM1 @ Mla ; sub1!(H::MlaRouterLogitsM1, "launch_mla_router_logits_m1E"),
    MlaRouterSelectM1 @ Mla ; sub1!(H::MlaRouterSelectM1, "launch_mla_router_select_m1E"),
    MlaSiluMulF16 @ Mla ; sub1!(H::MlaSiluMulF16, "launch_mla_silu_mul_f16E"),
    MlaDequantCKv @ Mla ; sub1!(H::MlaDequantCKv, "launch_mla_dequant_c_kvE"),
    MlaUnabsorbedFlashPrefillSlab { is_d128: bool } @ Mla [2] => is_d128 as usize ; |t, u| {
        t.sub(H::MlaUnabsorbedFlashPrefillSlab { is_d128: false }, u, "launch_mla_unabsorbed_flash_prefill_slab_implILi192ELi256EE");
        t.sub(H::MlaUnabsorbedFlashPrefillSlab { is_d128: true }, u, "launch_mla_unabsorbed_flash_prefill_slab_implILi128ELi128EE");
    },

    // NemoChonk (12)
    NemoChonkClampedRelu2Inplace @ NemoChonk ; sub1!(H::NemoChonkClampedRelu2Inplace, "launch_clamped_relu2_inplaceE"),
    NemoChonkWideResInit @ NemoChonk ; sub1!(H::NemoChonkWideResInit, "launch_wide_res_initE"),
    NemoChonkWideResReadRmsnorm @ NemoChonk ; sub1!(H::NemoChonkWideResReadRmsnorm, "launch_wide_res_read_rmsnormE"),
    NemoChonkWideResWrite @ NemoChonk ; sub1!(H::NemoChonkWideResWrite, "launch_wide_res_writeE"),
    NemoChonkRouterTopk @ NemoChonk ; sub1!(H::NemoChonkRouterTopk, "launch_nemochonk_router_topkE"),
    NemoChonkGdpStep @ NemoChonk ; sub1!(H::NemoChonkGdpStep, "launch_gdp_stepE"),
    NemoChonkLayerNormF16 @ NemoChonk ; sub1!(H::NemoChonkLayerNormF16, "launch_layernorm_f16E"),
    NemoChonkDsaKvScatter @ NemoChonk ; sub1!(H::NemoChonkDsaKvScatter, "launch_dsa_kv_scatterE"),
    NemoChonkDsaIndexerScores @ NemoChonk ; sub1!(H::NemoChonkDsaIndexerScores, "launch_dsa_indexer_scoresE"),
    NemoChonkDsaRadixTopk @ NemoChonk ; sub1!(H::NemoChonkDsaRadixTopk, "launch_dsa_radix_topkE"),
    NemoChonkDsaMqa256Fwd @ NemoChonk ; sub1!(H::NemoChonkDsaMqa256Fwd, "launch_dsa_mqa256_fwdE"),
    NemoChonkDsaMqa256SplitReduce @ NemoChonk ; sub1!(H::NemoChonkDsaMqa256SplitReduce, "launch_dsa_mqa256_split_reduceE"),

    // W4a16G32Asym (18)
    W4a16G32AsymGemvSlm { sk_idx: usize } @ W4a16G32Asym [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::W4a16G32AsymGemvSlm { sk_idx }, |sk| format!("launch_w4a16_g32_asym_gemv_slmILi{sk}EE")),
    W4a16G32AsymDpasVerify { m8: bool, sk8: bool } @ W4a16G32Asym [4] => (m8 as usize) * 2 + sk8 as usize ;
        |t, u| t.for_vals_sk(u, &M_48, &SK_1_8, |mi, si| H::W4a16G32AsymDpasVerify { m8: mi == 1, sk8: si == 1 }, |m, sk| format!("launch_w4a16_g32_asym_dpas_verify_slmILi{m}ELi{sk}EE")),
    W4a16G32AsymDpasPrefillSmall @ W4a16G32Asym ; sub1!(H::W4a16G32AsymDpasPrefillSmall, "launch_w4a16_g32_asym_dpas_prefill_smallE"),
    W4a16G32AsymDpasPrefillSlm @ W4a16G32Asym ; sub1!(H::W4a16G32AsymDpasPrefillSlm, "launch_w4a16_g32_asym_dpas_prefill_slmE"),
    W4a16G32AsymGateUpSiluM1 { sk_idx: usize } @ W4a16G32Asym [3] => sk_idx ;
        |t, u| t.for_sk(u, &SK_W4A16, |sk_idx| H::W4a16G32AsymGateUpSiluM1 { sk_idx }, |sk| format!("launch_w4a16_g32_asym_gate_up_silu_m1ILi{sk}EE")),
    W4a16G32AsymGateUpSiluVerify { m8: bool, sk8: bool } @ W4a16G32Asym [4] => (m8 as usize) * 2 + sk8 as usize ;
        |t, u| t.for_vals_sk(u, &M_48, &SK_1_8, |mi, si| H::W4a16G32AsymGateUpSiluVerify { m8: mi == 1, sk8: si == 1 }, |m, sk| format!("launch_w4a16_g32_asym_gate_up_silu_verify_slmILi{m}ELi{sk}EE")),
    W4a16G32AsymGateUpSiluPrefillSmall @ W4a16G32Asym ; sub1!(H::W4a16G32AsymGateUpSiluPrefillSmall, "launch_w4a16_g32_asym_gate_up_silu_prefill_smallE"),
    W4a16G32AsymGateUpSiluPrefillSlm @ W4a16G32Asym ; sub1!(H::W4a16G32AsymGateUpSiluPrefillSlm, "launch_w4a16_g32_asym_gate_up_silu_prefill_slmE"),

    // MoeW4a16G32Asym (12)
    MoeW4a16G32AsymGateUpSwiglu { sk8: bool } @ MoeW4a16G32Asym [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW4a16G32AsymGateUpSwiglu { sk8: i == 1 }, |sk| format!("launch_moe_w4a16_g32_asym_gate_up_swiglu_implILi{sk}EE")),
    MoeW4a16G32AsymUpRelu2 { sk8: bool } @ MoeW4a16G32Asym [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeW4a16G32AsymUpRelu2 { sk8: i == 1 }, |sk| format!("launch_moe_w4a16_g32_asym_up_relu2_implILi{sk}EE")),
    MoeW4a16G32AsymDownAccum { sk2: bool } @ MoeW4a16G32Asym [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeW4a16G32AsymDownAccum { sk2: i == 1 }, |sk| format!("launch_moe_w4a16_g32_asym_down_accum_implILi{sk}EE")),
    MoeW4a16G32AsymGateUpSwigluGrouped @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymGateUpSwigluGrouped, "launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_xmxE"),
    MoeW4a16G32AsymGateUpSwigluGroupedVerify @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymGateUpSwigluGroupedVerify, "launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_verifyILi8EE"),
    MoeW4a16G32AsymUpRelu2Grouped @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymUpRelu2Grouped, "launch_moe_w4a16_g32_asym_up_relu2_grouped_xmxE"),
    MoeW4a16G32AsymUpRelu2GroupedVerify @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymUpRelu2GroupedVerify, "launch_moe_w4a16_g32_asym_up_relu2_grouped_verifyILi8EE"),
    MoeW4a16G32AsymDownGroupedStage1 @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymDownGroupedStage1, "launch_moe_w4a16_g32_asym_down_grouped_xmx_stage1E"),
    MoeW4a16G32AsymDownGroupedVerifyStage1 @ MoeW4a16G32Asym ; sub1!(H::MoeW4a16G32AsymDownGroupedVerifyStage1, "launch_moe_w4a16_g32_asym_down_grouped_verify_stage1ILi4EE"),

    // Mamba2 (3)
    Mamba2Conv1dSilu @ Mamba2 ; sub1!(H::Mamba2Conv1dSilu, "launch_mamba2_conv1d_siluERN"),
    Mamba2SsdScan @ Mamba2 ; sub1!(H::Mamba2SsdScan, "launch_mamba2_ssd_scanERN"),
    Mamba2GatedGroupRmsNorm @ Mamba2 ; sub1!(H::Mamba2GatedGroupRmsNorm, "launch_mamba2_gated_group_rmsnormERN"),

    // DenseQuant (30: 10 per format across MxFp8G32, Q6K, Q5K)
    DenseQuantGemv { fmt: usize, sk_hi: bool } @ DenseQuant [6] => fmt * 2 + sk_hi as usize ; |t, u| {
        for (fmt, (pol, hi)) in [("14MxFp8G32Policy", 8), ("9Q6KPolicy", 4), ("9Q5KPolicy", 4)].into_iter().enumerate() {
            for (i, sk) in [1, hi].into_iter().enumerate() {
                t.sub(H::DenseQuantGemv { fmt, sk_hi: i == 1 }, u, &format!("launch_dense_quant_gemv_slmINS0_11dense_quant{pol}ELi{sk}EE"));
            }
        }
    },
    DenseQuantDpasVerify { fmt: usize, m8: bool, sk_hi: bool } @ DenseQuant [12] => fmt * 4 + (m8 as usize) * 2 + sk_hi as usize ; |t, u| {
        for (fmt, (pol, hi)) in [("14MxFp8G32Policy", 8), ("9Q6KPolicy", 4), ("9Q5KPolicy", 4)].into_iter().enumerate() {
            for (mi, mb) in [4, 8].into_iter().enumerate() {
                for (si, sk) in [1, hi].into_iter().enumerate() {
                    t.sub(H::DenseQuantDpasVerify { fmt, m8: mi == 1, sk_hi: si == 1 }, u, &format!("launch_dense_quant_dpas_verify_slmINS0_11dense_quant{pol}ELi{mb}ELi{sk}EE"));
                }
            }
        }
    },
    DenseQuantDpasPrefill { fmt: usize } @ DenseQuant [3] => fmt ; |t, u| {
        for (fmt, pol) in ["14MxFp8G32Policy", "9Q6KPolicy", "9Q5KPolicy"].into_iter().enumerate() {
            t.sub(H::DenseQuantDpasPrefill { fmt }, u, &format!("launch_dense_quant_dpas_prefillINS0_11dense_quant{pol}EE"));
        }
    },
    DenseQuantGateUpSilu { fmt: usize, sk_hi: bool } @ DenseQuant [6] => fmt * 2 + sk_hi as usize ; |t, u| {
        for (fmt, (pol, hi)) in [("14MxFp8G32Policy", 8), ("9Q6KPolicy", 4), ("9Q5KPolicy", 4)].into_iter().enumerate() {
            for (i, sk) in [1, hi].into_iter().enumerate() {
                t.sub(H::DenseQuantGateUpSilu { fmt, sk_hi: i == 1 }, u, &format!("launch_dense_quant_gate_up_silu_slmINS0_11dense_quant{pol}ELi{sk}EE"));
            }
        }
    },
    DenseQuantGateUpDpas { fmt: usize } @ DenseQuant [3] => fmt ; |t, u| {
        for (fmt, pol) in ["14MxFp8G32Policy", "9Q6KPolicy", "9Q5KPolicy"].into_iter().enumerate() {
            t.sub(H::DenseQuantGateUpDpas { fmt }, u, &format!("launch_dense_quant_gate_up_dpasINS0_11dense_quant{pol}EE"));
        }
    },
    MoeMxfp8GateUpSwiglu { sk8: bool } @ DenseQuant [2] => sk8 as usize ;
        |t, u| t.for_sk(u, &SK_1_8, |i| H::MoeMxfp8GateUpSwiglu { sk8: i == 1 }, |sk| format!("launch_moe_mxfp8_gate_up_swiglu_implILi{sk}EE")),
    MoeMxfp8DownAccum { sk2: bool } @ DenseQuant [2] => sk2 as usize ;
        |t, u| t.for_sk(u, &SK_1_2, |i| H::MoeMxfp8DownAccum { sk2: i == 1 }, |sk| format!("launch_moe_mxfp8_down_accum_implILi{sk}EE")),
    MoeMxfp8GateUpSwigluGrouped @ DenseQuant ; sub1!(H::MoeMxfp8GateUpSwigluGrouped, "launch_moe_mxfp8_gate_up_swiglu_grouped_xmxE"),
    MoeMxfp8GateUpSwigluGroupedVerify @ DenseQuant ; sub1!(H::MoeMxfp8GateUpSwigluGroupedVerify, "launch_moe_mxfp8_gate_up_swiglu_grouped_verifyILi8EE"),
    MoeMxfp8DownGroupedStage1 @ DenseQuant ; sub1!(H::MoeMxfp8DownGroupedStage1, "launch_moe_mxfp8_down_grouped_xmx_stage1E"),
    MoeMxfp8DownGroupedVerifyStage1 @ DenseQuant ; sub1!(H::MoeMxfp8DownGroupedVerifyStage1, "launch_moe_mxfp8_down_grouped_verify_stage1ILi4EE"),

    // LowBitDense (28: 7 per format across Iq4Xs, Q3K, Iq3Xxs, Iq3S)
    LowBitDenseGemv { fmt: usize, sk8: bool } @ LowBitDense [8] => fmt * 2 + sk8 as usize ; |t, u| {
        for (fmt, pol) in ["11Iq4XsPolicy", "9Q3KPolicy", "12Iq3XxsPolicy", "10Iq3SPolicy"].into_iter().enumerate() {
            for (i, sk) in SK_1_8.into_iter().enumerate() {
                t.sub(H::LowBitDenseGemv { fmt, sk8: i == 1 }, u, &format!("launch_lowbit_dense_gemv_slmINS0_6lowbit{pol}ELi{sk}EE"));
            }
        }
    },
    LowBitDenseDpasVerify { fmt: usize, m8: bool, sk8: bool } @ LowBitDense [16] => fmt * 4 + (m8 as usize) * 2 + sk8 as usize ; |t, u| {
        for (fmt, pol) in ["11Iq4XsPolicy", "9Q3KPolicy", "12Iq3XxsPolicy", "10Iq3SPolicy"].into_iter().enumerate() {
            for (mi, mb) in M_48.into_iter().enumerate() {
                for (si, sk) in SK_1_8.into_iter().enumerate() {
                    t.sub(H::LowBitDenseDpasVerify { fmt, m8: mi == 1, sk8: si == 1 }, u, &format!("launch_lowbit_dense_dpas_verify_slmINS0_6lowbit{pol}ELi{mb}ELi{sk}EE"));
                }
            }
        }
    },
    LowBitDenseDpasPrefill { fmt: usize } @ LowBitDense [4] => fmt ; |t, u| {
        for (fmt, pol) in ["11Iq4XsPolicy", "9Q3KPolicy", "12Iq3XxsPolicy", "10Iq3SPolicy"].into_iter().enumerate() {
            t.sub(H::LowBitDenseDpasPrefill { fmt }, u, &format!("launch_lowbit_dense_dpas_prefillINS0_6lowbit{pol}EE"));
        }
    },
    LowBitDenseGateUpSilu { fmt: usize, sk8: bool } @ LowBitDense [8] => fmt * 2 + sk8 as usize ; |t, u| {
        for (fmt, pol) in ["11Iq4XsPolicy", "9Q3KPolicy", "12Iq3XxsPolicy", "10Iq3SPolicy"].into_iter().enumerate() {
            for (i, sk) in SK_1_8.into_iter().enumerate() {
                t.sub(H::LowBitDenseGateUpSilu { fmt, sk8: i == 1 }, u, &format!("launch_lowbit_dense_gate_up_silu_slmINS0_6lowbit{pol}ELi{sk}EE"));
            }
        }
    },
    LowBitDenseGateUpDpas { fmt: usize } @ LowBitDense [4] => fmt ; |t, u| {
        for (fmt, pol) in ["11Iq4XsPolicy", "9Q3KPolicy", "12Iq3XxsPolicy", "10Iq3SPolicy"].into_iter().enumerate() {
            t.sub(H::LowBitDenseGateUpDpas { fmt }, u, &format!("launch_lowbit_dense_gate_up_dpasINS0_6lowbit{pol}EE"));
        }
    },

    // MoeLowBit (48: 8 per family across Iq4Xs, Q3K, Iq3Xxs, Iq3S, Q2K[+Q2_0], Iq2[XXS/XS/S])
    MoeLowBitGateUpSwiglu { fam: usize, sk8: bool } @ MoeLowBit [12] => fam * 2 + sk8 as usize ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            for (i, sk) in SK_1_8.into_iter().enumerate() {
                t.sub(H::MoeLowBitGateUpSwiglu { fam, sk8: i == 1 }, u, &format!("launch_moe_lowbit_gate_up_swigluINS0_6lowbit{pol}ELi{sk}EE"));
            }
        }
    },
    MoeLowBitDownAccum { fam: usize, sk2: bool } @ MoeLowBit [12] => fam * 2 + sk2 as usize ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            for (i, sk) in SK_1_2.into_iter().enumerate() {
                t.sub(H::MoeLowBitDownAccum { fam, sk2: i == 1 }, u, &format!("launch_moe_lowbit_down_accumINS0_6lowbit{pol}ELi{sk}EE"));
            }
        }
    },
    MoeLowBitGateUpGrouped { fam: usize } @ MoeLowBit [6] => fam ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            t.sub(H::MoeLowBitGateUpGrouped { fam }, u, &format!("launch_moe_lowbit_gate_up_grouped_xmxINS0_6lowbit{pol}EE"));
        }
    },
    MoeLowBitGateUpGroupedVerify { fam: usize } @ MoeLowBit [6] => fam ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            t.sub(H::MoeLowBitGateUpGroupedVerify { fam }, u, &format!("launch_moe_lowbit_gate_up_grouped_verifyINS0_6lowbit{pol}ELi8EE"));
        }
    },
    MoeLowBitDownGroupedStage1 { fam: usize } @ MoeLowBit [6] => fam ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            t.sub(H::MoeLowBitDownGroupedStage1 { fam }, u, &format!("launch_moe_lowbit_down_grouped_xmx_stage1INS0_6lowbit{pol}EE"));
        }
    },
    MoeLowBitDownGroupedVerifyStage1 { fam: usize } @ MoeLowBit [6] => fam ; |t, u| {
        for (fam, pol) in MOE_LOWBIT_POLICIES.into_iter().enumerate() {
            t.sub(H::MoeLowBitDownGroupedVerifyStage1 { fam }, u, &format!("launch_moe_lowbit_down_grouped_verify_stage1INS0_6lowbit{pol}ELi2EE"));
        }
    },
}

impl HotKernel {
    /// Map a W4A16/FP4/SiLU M=1 split-K factor (`1 | 8 | 16`) to its compact table index.
    #[inline]
    #[must_use]
    pub const fn w4a16_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_W4A16)
    }
    /// Map a grouped MoE down-projection split-K factor (`1 | 4 | 5`) to its compact table index.
    #[inline]
    pub(crate) const fn moe_dn_grp_sk_idx(sk: i32) -> Option<usize> {
        lookup_sk(sk, SK_MOE_DN_GRP)
    }
    /// Map a batch size `m in 1..=8` to its `{1, 4, 8}` tile tier index (`0 => 1, 1 => 4, 2 => 8`).
    #[inline]
    pub(crate) const fn m_tier_148(m: i32) -> usize {
        if m <= 1 {
            0
        } else if m <= 4 {
            1
        } else {
            2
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

#[inline]
fn is_esimd_sub(m: KernelMeta<'_>, sub: &str) -> bool {
    m.simd_size == 1 && m.name.contains(sub)
}

enum HotTableTarget<'a> {
    Resolve {
        units: &'a [Vec<KernelMeta<'a>>; U::ALL.len()],
        slots: Vec<Option<(u8, u16)>>,
        #[cfg(test)]
        touched: Vec<u32>,
    },
    Synthesize {
        units: Box<[Vec<Kernel>; U::ALL.len()]>,
    },
}

struct HotTable<'a>(HotTableTarget<'a>);

impl<'a> HotTable<'a> {
    fn new(units: &'a [Vec<KernelMeta<'a>>; U::ALL.len()]) -> Self {
        Self(HotTableTarget::Resolve {
            units,
            slots: vec![None; HOT_KERNEL_COUNT],
            #[cfg(test)]
            touched: vec![0; HOT_KERNEL_COUNT],
        })
    }

    fn synthesizer() -> Self {
        Self(HotTableTarget::Synthesize {
            units: Box::new(std::array::from_fn(|_| Vec::new())),
        })
    }

    fn pred_env(
        &mut self,
        key: HotKernel,
        unit: U,
        mock_name: &str,
        mock_simd: u32,
        mock_slm: u32,
        mut f: impl FnMut(KernelMeta<'_>) -> bool,
    ) {
        let uid = unit.id() as usize;
        match &mut self.0 {
            HotTableTarget::Resolve {
                units,
                slots,
                #[cfg(test)]
                touched,
            } => {
                let idx = key.index();
                #[cfg(test)]
                {
                    touched[idx] += 1;
                }
                slots[idx] = units[uid]
                    .iter()
                    .copied()
                    .find(|&m| f(m))
                    .map(|m| (uid as u8, m.idx as u16));
            }
            HotTableTarget::Synthesize { units } => {
                let idx = units[uid].len();
                debug_assert!(
                    f(KernelMeta {
                        idx,
                        name: mock_name,
                        simd_size: mock_simd,
                        slm_size: mock_slm,
                    }),
                    "synthetic mock kernel `{mock_name}` for {key:?} did not match its own predicate"
                );
                units[uid].push(Kernel::synthetic_untyped(
                    mock_name,
                    ZeExecutionEnv {
                        simd_size: mock_simd,
                        slm_size: mock_slm,
                        ..ZeExecutionEnv::default()
                    },
                ));
            }
        }
    }

    fn pred_esimd(
        &mut self,
        key: HotKernel,
        unit: U,
        mock_name: &str,
        f: impl FnMut(KernelMeta<'_>) -> bool,
    ) {
        self.pred_env(key, unit, mock_name, 1, 0, f);
    }

    fn sub(&mut self, key: HotKernel, unit: U, pat: &str) {
        match &mut self.0 {
            HotTableTarget::Resolve { .. } => {
                self.pred_env(key, unit, "", 1, 0, |k| is_esimd_sub(k, pat));
            }
            HotTableTarget::Synthesize { .. } => {
                let prefix = if matches!(unit, U::MoeW3a16 | U::MoeW4a16 | U::MoeLowBit) {
                    "moe_slots_v1_abi_"
                } else {
                    ""
                };
                let mock_name = format!("_ZTS_mock_{prefix}{pat}");
                self.pred_env(key, unit, &mock_name, 1, 0, |k| is_esimd_sub(k, pat));
            }
        }
    }

    fn for_sk(&mut self, u: U, sks: &[i32], key: impl Fn(usize) -> H, pat: impl Fn(i32) -> String) {
        for (i, &sk) in sks.iter().enumerate() {
            self.sub(key(i), u, &pat(sk));
        }
    }

    fn for_bool(&mut self, u: U, key: impl Fn(bool) -> H, pat: impl Fn(usize) -> String) {
        for b in [false, true] {
            self.sub(key(b), u, &pat(usize::from(b)));
        }
    }

    fn for_vals(
        &mut self,
        u: U,
        vals: &[usize],
        key: impl Fn(usize) -> H,
        pat: impl Fn(usize) -> String,
    ) {
        for (i, &v) in vals.iter().enumerate() {
            self.sub(key(i), u, &pat(v));
        }
    }

    fn for_vals_bool(
        &mut self,
        u: U,
        vals: &[usize],
        key: impl Fn(usize, bool) -> H,
        pat: impl Fn(usize, bool) -> String,
    ) {
        for (i, &v) in vals.iter().enumerate() {
            for b in [false, true] {
                self.sub(key(i, b), u, &pat(v, b));
            }
        }
    }

    fn for_vals_sk(
        &mut self,
        u: U,
        vals: &[usize],
        sks: &[i32],
        key: impl Fn(usize, usize) -> H,
        pat: impl Fn(usize, i32) -> String,
    ) {
        for (i, &v) in vals.iter().enumerate() {
            for (si, &sk) in sks.iter().enumerate() {
                self.sub(key(i, si), u, &pat(v, sk));
            }
        }
    }

    fn for_kv(&mut self, u: U, key: impl Fn(usize) -> H, pat: impl Fn(usize) -> String) {
        for kv_idx in 0..3 {
            self.sub(key(kv_idx), u, &pat(kv_idx));
        }
    }

    fn for_sk_kv(
        &mut self,
        u: U,
        sks: &[i32],
        key: impl Fn(usize, usize) -> H,
        pat: impl Fn(i32, usize) -> String,
    ) {
        for (sk_idx, &sk) in sks.iter().enumerate() {
            for kv_idx in 0..3 {
                self.sub(key(sk_idx, kv_idx), u, &pat(sk, kv_idx));
            }
        }
    }

    fn for_pairs(
        &mut self,
        u: U,
        pairs: &[(i32, i32)],
        key: impl Fn(usize) -> H,
        pat: impl Fn(i32, i32) -> String,
    ) {
        for (idx, &(a, b)) in pairs.iter().enumerate() {
            self.sub(key(idx), u, &pat(a, b));
        }
    }

    fn finish(self) -> Vec<Option<(u8, u16)>> {
        match self.0 {
            HotTableTarget::Resolve {
                slots,
                #[cfg(test)]
                touched,
                ..
            } => {
                #[cfg(test)]
                assert!(
                    touched.iter().all(|&c| c == 1),
                    "HotKernel table must resolve every slot exactly once"
                );
                slots
            }
            HotTableTarget::Synthesize { .. } => Vec::new(),
        }
    }

    fn finish_synthesized(self) -> [Vec<Kernel>; U::ALL.len()] {
        match self.0 {
            HotTableTarget::Synthesize { units } => *units,
            HotTableTarget::Resolve { .. } => std::array::from_fn(|_| Vec::new()),
        }
    }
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

/// Synthesize one untyped offline [`Kernel`] per [`HotKernel`] slot across all compilation units.
pub(crate) fn synthesize_hot_mock_units() -> [Vec<Kernel>; U::ALL.len()] {
    let mut t = HotTable::synthesizer();
    resolve_all(&mut t);
    t.finish_synthesized()
}

fn resolve_hot_table_from_meta(
    units: &[Vec<KernelMeta<'_>>; U::ALL.len()],
) -> Vec<Option<(u8, u16)>> {
    let mut t = HotTable::new(units);
    resolve_all(&mut t);
    t.finish()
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
        let mut units: [Vec<KernelMeta<'_>>; KernelUnit::ALL.len()] =
            std::array::from_fn(|_| Vec::new());
        units[KernelUnit::W4a16Gemv.id() as usize] = vec![
            meta(0, "_ZTSZZ_launch_w4a16_gemv_slmILi8EE_sycl", 16, 0),
            meta(1, "_ZTSZZ_launch_w4a16_gemv_slmILi8EE_esimd", 1, 0),
            meta(
                2,
                "_ZTSZZ_launch_w4a16_dpas_verify_slmILi4ELi8EE_esimd",
                1,
                0,
            ),
            meta(
                3,
                "_ZTSZN6xedeek7kernels36launch_fused_gate_up_silu_verify_slmILi4ELi16EE",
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
            table[HotKernel::FusedGateUpSiluVerifyM4Sk16.index()],
            Some((KernelUnit::W4a16Gemv.id() as u8, 3))
        );
        assert_eq!(
            table[HotKernel::W4a16GemvSlm {
                sk_idx: HotKernel::w4a16_sk_idx(8).unwrap(),
            }
            .index()],
            Some((KernelUnit::W4a16Gemv.id() as u8, 1))
        );
        assert_eq!(
            table[HotKernel::W4a16DpasVerify {
                m8: false,
                sk8: true,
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
            table[HotKernel::Q8G128LinearF16 { sk8: true }.index()],
            Some((KernelUnit::EmbedSample.id() as u8, 0))
        );
        assert_eq!(
            HotKernel::W4a16GemvSlm { sk_idx: 0 }.unit(),
            KernelUnit::W4a16Gemv
        );
        assert_eq!(HotKernel::MlaRopeKvWrite.unit(), KernelUnit::Mla);
    }

    #[test]
    fn synthesize_hot_mock_units_resolves_every_slot_uniquely() {
        use std::collections::HashSet;

        let synth = synthesize_hot_mock_units();
        let unit_slices: [&[Kernel]; KernelUnit::ALL.len()] =
            std::array::from_fn(|uid| synth[uid].as_slice());
        let table = build_hot_kernel_table(&unit_slices);
        assert_eq!(table.len(), HOT_KERNEL_COUNT);
        const {
            assert!(
                HOT_KERNEL_COUNT <= 480,
                "HOT_KERNEL_COUNT exceeded Stage 8 PR 2 hard ceiling (<= 480)"
            );
        }

        let mut seen = HashSet::with_capacity(HOT_KERNEL_COUNT);
        table.iter().enumerate().for_each(|(slot_idx, entry)| {
            let pair = entry.unwrap_or_else(|| {
                panic!("HotKernel slot {slot_idx} failed to resolve against synthesized mock units")
            });
            assert!(
                seen.insert(pair),
                "HotKernel slot {slot_idx} collided on mock kernel {pair:?} (`{}`)",
                synth[usize::from(pair.0)][usize::from(pair.1)].name()
            );
        });
        assert_eq!(seen.len(), HOT_KERNEL_COUNT);
    }
}
