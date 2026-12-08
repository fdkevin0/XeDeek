use super::*;

#[test]
fn hot_kernel_indices_are_bijective_and_resolve_parity() {
    let mut seen = vec![false; HOT_KERNEL_COUNT];
    let mut mark = |k: HotKernel| {
        let idx = k.index();
        assert!(idx < HOT_KERNEL_COUNT, "index {idx} >= {HOT_KERNEL_COUNT}");
        assert!(!seen[idx], "duplicate HotKernel index {idx} for {k:?}");
        seen[idx] = true;
    };

    for sk_idx in 0..SK_W4A16.len() {
        mark(HotKernel::W4a16GemvHcInject { sk_idx });
        mark(HotKernel::W4a16M2HcInject { sk_idx });
        for m_idx in 0..2 {
            mark(HotKernel::W4a16MbHcInject { m_idx, sk_idx });
        }
        for split in [false, true] {
            mark(HotKernel::W4a16GemvSlm { sk_idx, split });
            for m_idx in 0..8 {
                mark(HotKernel::W4a16DpasVerify {
                    m_idx,
                    sk_idx,
                    split,
                });
            }
        }
    }
    for split in [false, true] {
        mark(HotKernel::W4a16DpasPrefill { split });
        mark(HotKernel::W4a16DpasPrefillSlm { split });
    }
    for sk_idx in 0..SK_SILU_M1.len() {
        mark(HotKernel::FusedGateUpSiluM1 { sk_idx });
    }
    for m_idx in 0..7 {
        for sk8 in [false, true] {
            mark(HotKernel::FusedGateUpSiluVerify { m_idx, sk8 });
        }
    }
    mark(HotKernel::FusedGateUpSiluVerifyM2Sk16);
    mark(HotKernel::FusedGateUpSiluPrefillSlm);
    mark(HotKernel::FusedGateUpSiluDpas);
    for sk_idx in 0..SK_MOE_GU.len() {
        for softcap in [false, true] {
            mark(HotKernel::MoeW3a16GateUpSwiglu { sk_idx, softcap });
            mark(HotKernel::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap });
            mark(HotKernel::MoeW4a16GateUpSwiglu { sk_idx, softcap });
            mark(HotKernel::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap });
        }
    }
    for softcap in [false, true] {
        mark(HotKernel::MoeW3a16GateUpSwigluXmx { softcap });
        mark(HotKernel::MoeW4a16GateUpSwigluXmx { softcap });
    }
    for sk_idx in 0..SK_MOE_DN.len() {
        mark(HotKernel::MoeW3a16DownAccum { sk_idx });
        mark(HotKernel::MoeW3a16DownGroupedStage1 { sk_idx });
        mark(HotKernel::MoeW4a16DownAccum { sk_idx });
        mark(HotKernel::MoeW4a16DownAccumHcInject { sk_idx });
        mark(HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx });
        mark(HotKernel::MoeW4a16DownM2HcInject { sk_idx });
        for m_idx in 0..2 {
            mark(HotKernel::MoeW4a16DownMbHcInject { m_idx, sk_idx });
        }
    }
    for sk_idx in 0..SK_MOE_DN_GRP.len() {
        mark(HotKernel::MoeW4a16DownGroupedStage1 { sk_idx });
    }
    mark(HotKernel::MoeW3a16DownGroupedXmxStage1);
    mark(HotKernel::MoeW4a16DownGroupedXmxStage1);
    for vec64 in [false, true] {
        mark(HotKernel::MoeW3a16DownReduceStage2 { vec64 });
        mark(HotKernel::MoeW4a16DownReduceStage2 { vec64 });
        mark(HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 });
    }
    mark(HotKernel::MoeBuildHotPackDev);
    mark(HotKernel::MoeBuildBatchHotMetaDev);
    mark(HotKernel::MoeBuildPrefillHotMetaDev);
    for m_idx in 0..8 {
        for st10 in [false, true] {
            mark(HotKernel::Dhc4FusedNormDownSilu { m_idx, st10 });
            mark(HotKernel::Dhc4Q8FusedNormDownSilu { m_idx, st10 });
        }
        for sk_idx in 0..3 {
            mark(HotKernel::Dhc4FusedUpGatedMix { m_idx, sk_idx });
            mark(HotKernel::Dhc4Q8FusedUpGatedMix { m_idx, sk_idx });
        }
        for k40 in [false, true] {
            mark(HotKernel::GdnAbProjF16 { cm_idx: m_idx, k40 });
        }
        mark(HotKernel::MoeRouter512TopkStage1 { m_idx });
        mark(HotKernel::MoeRouter512TopkStage2 { m_idx });
    }
    for chunk64 in [false, true] {
        for has_res in [false, true] {
            for has_b in [false, true] {
                mark(HotKernel::HcDualBlockInject {
                    chunk64,
                    has_res,
                    has_b,
                });
            }
        }
    }
    mark(HotKernel::HcInputMix);
    mark(HotKernel::HcBlockInject);
    mark(HotKernel::Dhc4StreamRmsnormInjectPost);
    mark(HotKernel::DhcSiluPad);
    mark(HotKernel::DhcGatedMix);
    mark(HotKernel::MoeRouter512TopkM2Stage2Meta);
    for m_idx in 0..2 {
        mark(HotKernel::MoeRouter512TopkMbStage2Meta { m_idx });
    }
    mark(HotKernel::MoeRouter512TopkPrefillStage1);
    mark(HotKernel::MoeRouter512TopkPrefillStage2);
    for m_idx in 0..4 {
        mark(HotKernel::MoeRouterStage1WithSharedGu { m_idx });
    }
    mark(HotKernel::MoeRouterStage1SharedGuGateM1);
    mark(HotKernel::MoeRouterStage2Fast256M1);
    mark(HotKernel::MoeRouterStage2Fast512M1);
    mark(HotKernel::RealPleGateConvAdd);
    mark(HotKernel::QsaIndexerPrepQk);
    mark(HotKernel::QsaIndexerPrepQkBatched);
    mark(HotKernel::QsaIndexerScoreTopkStage1);
    mark(HotKernel::QsaIndexerScoreTopkStage2);
    mark(HotKernel::QsaIndexerScoreTopkBatchedStage1);
    mark(HotKernel::QsaIndexerScoreTopkBatchedStage2);
    for has_bias in [false, true] {
        mark(HotKernel::GdnConv1dSilu { has_bias });
        for m_idx in 0..4 {
            mark(HotKernel::GdnAbConv1dSiluFused { m_idx, has_bias });
        }
    }
    for gate_idx in 0..3 {
        mark(HotKernel::GdnRecurrentM1 { gate_idx });
        mark(HotKernel::GdnRecurrentM2PingPong { gate_idx });
        mark(HotKernel::GdnRecurrentBatched { gate_idx });
        mark(HotKernel::GdnRecurrentBatchedPingPong { gate_idx });
        mark(HotKernel::GdnChunkedPrefillStageA { gate_idx });
        mark(HotKernel::GdnChunkedPrefillStageB { gate_idx });
        mark(HotKernel::Gqa256Decode { gate_idx });
        mark(HotKernel::Gqa256DecodeSplitS2 { gate_idx });
        mark(HotKernel::Gqa256SparseDecode { gate_idx });
        mark(HotKernel::Gqa256UsmSparseDecode { gate_idx });
        mark(HotKernel::Gqa256Prefill { gate_idx });
    }
    mark(HotKernel::Gqa256DecodeSplitS1);
    mark(HotKernel::Gqa256DecodeSplitS1Sub4);
    mark(HotKernel::Gqa256SparseDecodeSplitS1);
    mark(HotKernel::Gqa256SparseDecodeSplitS1Sub4);
    mark(HotKernel::Gqa256UsmSparseDecodeSplitS1);
    mark(HotKernel::Gqa256UsmSparseDecodeSplitS1Sub4);
    mark(HotKernel::GdnStateCopy);
    mark(HotKernel::GdnRestoreAndReplay36l);
    for has_qk_norm in [false, true] {
        mark(HotKernel::PropeKvwrite { has_qk_norm });
        mark(HotKernel::PropeKvwriteWithIdx { has_qk_norm });
    }
    for idx in 0..RMS_FAST.len() {
        mark(HotKernel::RmsnormFast { idx });
        mark(HotKernel::Eagle3DualRmsnormConcatFast { idx });
    }
    mark(HotKernel::RmsnormGeneric);
    mark(HotKernel::ResidualAddF16);
    for has_qk_norm in [false, true] {
        for is_q4 in [false, true] {
            mark(HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 });
        }
    }
    mark(HotKernel::CaptureAuxSlice);
    mark(HotKernel::Eagle3DualRmsnormConcatGeneric);
    mark(HotKernel::EmbedLookup);
    mark(HotKernel::GpuArgmaxF16Single);
    mark(HotKernel::GpuArgmaxF16Stage1);
    mark(HotKernel::GpuArgmaxF16Stage2);
    mark(HotKernel::F16ToF32Vec8);
    mark(HotKernel::F16ToF32Scalar);
    for sk4 in [false, true] {
        mark(HotKernel::Q8LmHeadSlm { sk4 });
        for m_idx in 0..7 {
            mark(HotKernel::Q8LmHeadVerify { m_idx, sk4 });
        }
    }
    for split_k_idx in 0..SK_Q8_LINEAR.len() {
        mark(HotKernel::Q8G128LinearF16 { split_k_idx });
        mark(HotKernel::Q8G128GateUpSiluF16 { split_k_idx });
        for m_idx in 0..7 {
            mark(HotKernel::Q8G128LinearF16Verify { m_idx, split_k_idx });
        }
    }
    mark(HotKernel::Q8G128DpasPrefillSlm);
    mark(HotKernel::GpuTopk64LogitsF16);
    mark(HotKernel::GpuTopk64LogitsF32);
    mark(HotKernel::Dflash2KvAppend);
    for idx in 0..DF2_RMS_FAST.len() {
        mark(HotKernel::Dflash2RmsnormF32ToF16 { idx });
        for has_conv in [false, true] {
            mark(HotKernel::Dflash2FusedConvFinishRmsnorm { idx, has_conv });
        }
    }
    for b_idx in 0..8 {
        mark(HotKernel::Dflash2FusedConvProjPrep { b_idx });
        mark(HotKernel::Dflash2FusedRmsnormConvPrep { b_idx });
    }
    mark(HotKernel::Dflash2FusedQkvBidirAttnDev);
    for is_f16 in [false, true] {
        mark(HotKernel::Dflash2TopkCandidatesStage1 { is_f16 });
        mark(HotKernel::Dflash2TopkCandidatesStage2 { is_f16 });
    }
    mark(HotKernel::Dflash2SelectorGates);
    for is_q4 in [false, true] {
        for sk_idx in 0..SK_FLASH.len() {
            mark(HotKernel::GqaFlashDecodingSlm { sk_idx, is_q4 });
        }
        for gqa_idx in 0..GQA_FLASH.len() {
            mark(HotKernel::GqaGroupFlashDecoding { gqa_idx, is_q4 });
        }
        mark(HotKernel::GqaXmxPrefill128 { is_q4 });
    }
    for sk_idx in 0..SK_INKLING.len() {
        for use_proj in [false, true] {
            mark(HotKernel::SwaAttnDecode { sk_idx, use_proj });
            mark(HotKernel::SwaAttnVerify { sk_idx, use_proj });
            mark(HotKernel::SwaAttnDecodeQ8 { sk_idx, use_proj });
            mark(HotKernel::SwaAttnVerifyQ8 { sk_idx, use_proj });
        }
    }
    for sk_idx in 0..SK_W4A16.len() {
        mark(HotKernel::Nvfp4GemvSlm { sk_idx });
    }
    for m_idx in 0..7 {
        for sk_idx in 0..SK_Q8_LINEAR.len() {
            mark(HotKernel::Nvfp4DpasVerify { m_idx, sk_idx });
        }
    }
    mark(HotKernel::Nvfp4DpasPrefill);
    for sk_idx in 0..SK_MOE_GU.len() {
        for softcap in [false, true] {
            mark(HotKernel::MoeNvfp4GateUpSwiglu { sk_idx, softcap });
        }
    }
    for sk_idx in 0..SK_MOE_DN.len() {
        mark(HotKernel::MoeNvfp4DownAccum { sk_idx });
        mark(HotKernel::MoeNvfp4DownSconvRes { sk_idx });
    }
    for softcap in [false, true] {
        mark(HotKernel::MoeNvfp4GateUpSwigluGrouped { softcap });
    }
    mark(HotKernel::MoeNvfp4DownGroupedStage1);
    for sk_idx in 0..SK_MOE_DN.len() {
        mark(HotKernel::MoeMxfp4GateUpSwiglu { sk_idx });
        mark(HotKernel::MoeMxfp4DownAccum { sk_idx });
    }
    mark(HotKernel::MoeMxfp4GateUpSwigluGrouped);
    mark(HotKernel::MoeMxfp4DownGroupedStage1);
    mark(HotKernel::GptOssRouterTopk);
    mark(HotKernel::QkvBiasRopeKvwrite64);
    for sk_idx in 0..SK_INKLING.len() {
        mark(HotKernel::Gqa64SinkDecode { sk_idx });
    }
    mark(HotKernel::Gqa64SinkPrefill);
    mark(HotKernel::AddBiasResidualF16);
    mark(HotKernel::ZeroPadRowsF16);
    mark(HotKernel::MlaRopeKvWrite);
    mark(HotKernel::MlaAbsorbQ);
    mark(HotKernel::MlaAbsorbedDecode {
        single_split: false,
    });
    mark(HotKernel::MlaAbsorbedDecode { single_split: true });
    mark(HotKernel::MlaSplitReduce);
    mark(HotKernel::MlaExpandV { is_q8: false });
    mark(HotKernel::MlaExpandV { is_q8: true });
    mark(HotKernel::MlaFlashPrefill);
    mark(HotKernel::MlaRouterNoAuxTc);
    mark(HotKernel::MlaRouterLogitsM1);
    mark(HotKernel::MlaRouterSelectM1);
    mark(HotKernel::MlaSiluMulF16);
    mark(HotKernel::MlaDequantCKv);
    mark(HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128: false });
    mark(HotKernel::MlaUnabsorbedFlashPrefillSlab { is_d128: true });
    assert!(seen.into_iter().all(|v| v), "unmapped HotKernel slot");

    // Verify metadata resolution parity (preferring ESIMD simd_size==1, slm_size, and suffix flags).
    let mut units: [Vec<KernelMeta<'_>>; KernelUnit::ALL.len()] =
        std::array::from_fn(|_| Vec::new());
    units[KernelUnit::W4a16Gemv.id() as usize] = vec![
        KernelMeta {
            idx: 0,
            name: "_ZTSZZ_launch_w4a16_gemv_slmILi8ELb0EE_sycl",
            simd_size: 16,
            slm_size: 0,
        },
        KernelMeta {
            idx: 1,
            name: "_ZTSZZ_launch_w4a16_gemv_slmILi8ELb0EE_esimd",
            simd_size: 1,
            slm_size: 0,
        },
        KernelMeta {
            idx: 2,
            name: "_ZTSZZ_launch_w4a16_dpas_verify_slmILi4ELi8ELb1EE_esimd",
            simd_size: 1,
            slm_size: 0,
        },
    ];
    units[KernelUnit::HcQsaPle.id() as usize] = vec![
        KernelMeta {
            idx: 0,
            name: "_ZTSZZ_launch_qsa_indexer_score_topkERNS_EUl_E_",
            simd_size: 1,
            slm_size: 0,
        },
        KernelMeta {
            idx: 1,
            name: "_ZTSZZ_launch_qsa_indexer_score_topkERN_EUl_E0_",
            simd_size: 1,
            slm_size: 1024,
        },
    ];
    units[KernelUnit::MoeW4a16.id() as usize] = vec![
        KernelMeta {
            idx: 0,
            name: "_ZTSZZ_launch_moe_w4a16_down_reduce_stage2ERN_E_",
            simd_size: 1,
            slm_size: 0,
        },
        KernelMeta {
            idx: 1,
            name: "_ZTSZZ_launch_moe_w4a16_down_reduce_stage2ERN_E0_",
            simd_size: 1,
            slm_size: 0,
        },
    ];
    units[KernelUnit::EmbedSample.id() as usize] = vec![KernelMeta {
        idx: 0,
        name: "_ZTSZZ_launch_q8_g128_linear_f16_slmILi8EE_esimd",
        simd_size: 1,
        slm_size: 0,
    }];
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
