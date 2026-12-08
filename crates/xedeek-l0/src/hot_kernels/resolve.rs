//! Name-to-slot resolution for the pre-resolved [`HotKernel`] table.

use crate::module::Kernel;
use crate::unit::KernelUnit;

use super::{HotKernel, HOT_KERNEL_COUNT};

pub(super) const SK_W4A16: [i32; 5] = [1, 2, 4, 8, 16];
pub(super) const SK_MOE_GU: [i32; 3] = [1, 4, 8];
pub(super) const SK_MOE_DN: [i32; 3] = [1, 2, 4];
pub(super) const SK_MOE_DN_GRP: [i32; 4] = [1, 2, 4, 5];
pub(super) const SK_SILU_M1: [i32; 5] = [1, 2, 4, 8, 16];
pub(super) const SK_FLASH: [i32; 3] = [1, 8, 16];
pub(super) const GQA_FLASH: [i32; 3] = [2, 4, 5];
pub(super) const SK_INKLING: [i32; 4] = [1, 4, 8, 16];
pub(super) const SK_Q8_LINEAR: [i32; 4] = [1, 2, 4, 8];
pub(super) const RMS_FAST: [(i32, i32); 4] = [(16, 1), (32, 1), (64, 1), (64, 2)];
pub(super) const DF2_RMS_FAST: [(i32, i32); 3] = [(32, 1), (64, 1), (64, 2)];

#[derive(Clone, Copy)]
pub(super) struct KernelMeta<'a> {
    pub(super) idx: usize,
    pub(super) name: &'a str,
    pub(super) simd_size: u32,
    pub(super) slm_size: u32,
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

pub(super) fn resolve_hot_table_from_meta(
    units: &[Vec<KernelMeta<'_>>; KernelUnit::ALL.len()],
) -> Vec<Option<(u8, u16)>> {
    let mut table = vec![None; HOT_KERNEL_COUNT];
    let mut set =
        |key: HotKernel, unit: KernelUnit, pred: &mut dyn FnMut(KernelMeta<'_>) -> bool| {
            table[key.index()] = find_in_meta(units, unit, pred);
        };

    resolve_w4a16_gemv(&mut set);
    resolve_moe(&mut set);
    resolve_hc_qsa_ple(&mut set);
    resolve_gdn_gqa_rope(&mut set);
    resolve_norms_rope(&mut set);
    resolve_embed_sample(&mut set);
    resolve_dflash2(&mut set);
    resolve_flash_attn(&mut set);
    resolve_swa_and_mla(&mut set);

    table
}

type SetFn<'a> = &'a mut dyn FnMut(HotKernel, KernelUnit, &mut dyn FnMut(KernelMeta<'_>) -> bool);

fn resolve_w4a16_gemv(set: SetFn<'_>) {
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
}

fn resolve_moe(set: SetFn<'_>) {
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
}

fn resolve_hc_qsa_ple(set: SetFn<'_>) {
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
        HotKernel::MoeRouterStage2Fast512M1,
        KernelUnit::HcQsaPle,
        &mut |k| is_esimd_sub(k, "launch_moe_router_stage2_fast_512_m1ERN"),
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
}

fn resolve_gdn_gqa_rope(set: SetFn<'_>) {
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
    set(
        HotKernel::Gqa256DecodeSplitS1Sub4,
        KernelUnit::GqaRope,
        &mut |k| is_esimd_sub(k, "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi4EE"),
    );
    set(
        HotKernel::Gqa256SparseDecodeSplitS1,
        KernelUnit::GqaRope,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi8EE",
            )
        },
    );
    set(
        HotKernel::Gqa256SparseDecodeSplitS1Sub4,
        KernelUnit::GqaRope,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi4EE",
            )
        },
    );
    set(
        HotKernel::Gqa256UsmSparseDecodeSplitS1,
        KernelUnit::GqaRope,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi8EE",
            )
        },
    );
    set(
        HotKernel::Gqa256UsmSparseDecodeSplitS1Sub4,
        KernelUnit::GqaRope,
        &mut |k| {
            is_esimd_sub(
                k,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE",
            )
        },
    );
}

fn resolve_norms_rope(set: SetFn<'_>) {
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
}

fn resolve_embed_sample(set: SetFn<'_>) {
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
}

fn resolve_dflash2(set: SetFn<'_>) {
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
}

fn resolve_flash_attn(set: SetFn<'_>) {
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
}

fn resolve_swa_and_mla(set: SetFn<'_>) {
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
}
