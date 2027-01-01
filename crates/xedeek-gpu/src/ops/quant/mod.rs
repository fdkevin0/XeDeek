//! Table-driven kernel selection, dimension/stride validation, and shared MoE dispatch helpers
//! for quantized GPU linear and expert ops (`W4A16_G128`, `W3A16_G64`, `W4A16_G32_ASYM`,
//! `NVFP4_G16`, `MXFP4_G32`).

use xedeek_core::ExpertQuant;

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, bytes_i32};
use crate::hot_kernels::HotKernel;
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, finalize_moe_grp_dn, finalize_moe_grp_gu,
    finalize_moe_m1_dn, finalize_moe_m1_gu, wg_tiles_slm, SplitKPolicy,
};
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::{define_args, dispatch_kernel, dispatch_pod, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`crate::MoeKernels::moe_w4a16_down_reduce_stage2`].
    pub struct MoeDownReduceArgs {
        "Stage-1 per-pair FP16 partial outputs." pair_out_half: u64,
        "Active hot pair count per token." tok_hot_cnt: u64,
        "Hot pair IDs per token `[m, top_k]`." tok_hot_pair_ids: u64,
        "Output hidden states `[m, hidden]` FP16." y: u64,
        "Batch size (`m > 0`)." m: i32,
        "Active experts per token (`top_k > 0`)." top_k: i32,
        "Hidden dimension (`% 16 == 0`)." hidden: i32,
        "Optional residual add `[m, hidden]` FP16." residual_add: Option<u64>,
    }
}

/// Execution regime for MoE expert projection kernels across all quantized formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeExecutionRegime {
    /// Single-token decode (`M = 1`): active-expert Split-K GEMV.
    SingleToken,
    /// Small-batch speculative verify (`M in 2..=8`): `0..cnt` Split-K Grouped GEMV.
    SmallBatchVerify,
    /// Large-batch prefill (`M > 8` or below Split-K floor): XMX DPAS.
    PrefillXmx,
}

/// MoE expert projection kind for [`classify_moe_regime`] and [`resolve_moe_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeProjection {
    /// Fused Gate + Up + SwiGLU projection.
    GateUpSwiGlu,
    /// Non-gated Up + clamped squared-ReLU projection.
    UpRelu2,
    /// Down projection (`M = 1` weighted accumulation or grouped Stage 1).
    DownStage1,
}

/// Resolved MoE kernel slot and 1D workgroup geometry returned by [`resolve_moe_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedMoeKernel {
    /// Pre-resolved hot kernel table key.
    pub hot: HotKernel,
    /// Workgroup size (`local_x`).
    pub local_x: u32,
    /// Workgroups dispatched per expert group (`1` for `SingleToken`).
    pub wgs_per_group: i32,
    /// XMX K-merge hint (`0` outside W3/W4 XMX prefill).
    pub k_merge: i32,
}

/// Minimum K-groups required to enter the Split-K `SmallBatchVerify` kernel for `(quant, proj)`.
#[inline]
const fn min_verify_k_groups(quant: ExpertQuant, proj: MoeProjection) -> i32 {
    match quant {
        ExpertQuant::W4A16G128 | ExpertQuant::W3A16G64 => 1,
        ExpertQuant::W4A16G32Asym
        | ExpertQuant::Nvfp4G16
        | ExpertQuant::Mxfp4G32
        | ExpertQuant::Mxfp8G32 => match proj {
            MoeProjection::GateUpSwiGlu | MoeProjection::UpRelu2 => 8,
            MoeProjection::DownStage1 => 4,
        },
        ExpertQuant::Iq4Xs
        | ExpertQuant::Q3K
        | ExpertQuant::Iq3Xxs
        | ExpertQuant::Iq3S
        | ExpertQuant::Q2K
        | ExpertQuant::Q2_0
        | ExpertQuant::Iq2Xxs
        | ExpertQuant::Iq2Xs
        | ExpertQuant::Iq2S => match proj {
            MoeProjection::GateUpSwiGlu | MoeProjection::UpRelu2 => 8,
            MoeProjection::DownStage1 => 2,
        },
    }
}

/// Authoritative MoE execution-regime classifier shared across all 14 [`ExpertQuant`] formats.
///
/// Expresses the Split-K occupancy threshold via `4 * arch.xe_cores` so smaller GPUs switch to
/// XMX DPAS once active expert groups saturate their Xe-core array.
#[must_use]
pub const fn classify_moe_regime(
    quant: ExpertQuant,
    proj: MoeProjection,
    m_hint: Option<i32>,
    num_groups: i32,
    group_stride: i32,
    num_k_groups: i32,
    xe_cores: u32,
) -> MoeExecutionRegime {
    if num_groups <= 0 && matches!(m_hint, Some(1)) {
        return MoeExecutionRegime::SingleToken;
    }
    let small_m = match m_hint {
        Some(m) => m <= 8,
        None => true,
    };
    let max_verify_groups = (4 * if xe_cores > 0 { xe_cores } else { 1 }) as i32;
    if small_m
        && group_stride <= 8
        && num_groups <= max_verify_groups
        && num_k_groups >= min_verify_k_groups(quant, proj)
    {
        MoeExecutionRegime::SmallBatchVerify
    } else {
        MoeExecutionRegime::PrefillXmx
    }
}

#[inline]
const fn lowbit_fam(quant: ExpertQuant) -> Option<usize> {
    match quant {
        ExpertQuant::Iq4Xs => Some(0),
        ExpertQuant::Q3K => Some(1),
        ExpertQuant::Iq3Xxs => Some(2),
        ExpertQuant::Iq3S => Some(3),
        ExpertQuant::Q2K | ExpertQuant::Q2_0 => Some(4),
        ExpertQuant::Iq2Xxs | ExpertQuant::Iq2Xs | ExpertQuant::Iq2S => Some(5),
        ExpertQuant::W4A16G128
        | ExpertQuant::W3A16G64
        | ExpertQuant::W4A16G32Asym
        | ExpertQuant::Nvfp4G16
        | ExpertQuant::Mxfp4G32
        | ExpertQuant::Mxfp8G32 => None,
    }
}

#[inline]
const fn mk_moe(
    hot: HotKernel,
    local_x: u32,
    wgs_per_group: i32,
    k_merge: i32,
) -> ResolvedMoeKernel {
    ResolvedMoeKernel {
        hot,
        local_x,
        wgs_per_group,
        k_merge,
    }
}

fn resolve_moe_single_token(
    quant: ExpertQuant,
    proj: MoeProjection,
    num_k_groups: i32,
) -> Option<ResolvedMoeKernel> {
    use {ExpertQuant as Q, HotKernel as H, MoeProjection as P};
    let (sk8, sk4, sk2) = (num_k_groups >= 8, num_k_groups >= 4, num_k_groups >= 2);
    let hot = match (quant, proj) {
        (Q::W4A16G128, P::GateUpSwiGlu) => H::MoeW4a16GateUpSwiglu { sk8 },
        (Q::W4A16G128, P::DownStage1) => H::MoeW4a16DownAccum { sk2 },
        (Q::W3A16G64, P::GateUpSwiGlu) => H::MoeW3a16GateUpSwiglu { sk8 },
        (Q::W3A16G64, P::DownStage1) => H::MoeW3a16DownAccum { sk2 },
        (Q::W4A16G32Asym, P::GateUpSwiGlu) => H::MoeW4a16G32AsymGateUpSwiglu { sk8 },
        (Q::W4A16G32Asym, P::UpRelu2) => H::MoeW4a16G32AsymUpRelu2 { sk8 },
        (Q::W4A16G32Asym, P::DownStage1) => H::MoeW4a16G32AsymDownAccum { sk2 },
        (Q::Nvfp4G16, P::GateUpSwiGlu) => H::MoeNvfp4GateUpSwiglu { sk8 },
        (Q::Nvfp4G16, P::UpRelu2) => H::MoeNvfp4UpRelu2 { sk8 },
        (Q::Nvfp4G16, P::DownStage1) => H::MoeNvfp4DownAccum { sk2 },
        (Q::Mxfp4G32, P::GateUpSwiGlu) => H::MoeMxfp4GateUpSwiglu { sk4 },
        (Q::Mxfp4G32, P::UpRelu2) => H::MoeMxfp4UpRelu2 { sk4 },
        (Q::Mxfp4G32, P::DownStage1) => H::MoeMxfp4DownAccum { sk4 },
        (Q::Mxfp8G32, P::GateUpSwiGlu) => H::MoeMxfp8GateUpSwiglu { sk8 },
        (Q::Mxfp8G32, P::DownStage1) => H::MoeMxfp8DownAccum { sk2 },
        (
            Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::GateUpSwiGlu,
        ) => H::MoeLowBitGateUpSwiglu {
            fam: lowbit_fam(quant)?,
            sk8,
        },
        (
            Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::DownStage1,
        ) => H::MoeLowBitDownAccum {
            fam: lowbit_fam(quant)?,
            sk2,
        },
        (
            Q::W4A16G128
            | Q::W3A16G64
            | Q::Mxfp8G32
            | Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::UpRelu2,
        ) => return None,
    };
    Some(mk_moe(hot, 16, 1, 0))
}

fn resolve_moe_small_batch_verify(
    quant: ExpertQuant,
    proj: MoeProjection,
    num_k_groups: i32,
    num_tiles: i32,
) -> Option<ResolvedMoeKernel> {
    use {ExpertQuant as Q, HotKernel as H, MoeProjection as P};
    let (w2, w4, w8, w16) = (
        ceil_div(num_tiles, 2),
        ceil_div(num_tiles, 4),
        ceil_div(num_tiles, 8),
        ceil_div(num_tiles, 16),
    );
    let (sk8, sk4) = (
        num_k_groups % 8 == 0,
        num_k_groups % 4 == 0 && num_k_groups >= 8,
    );
    Some(match quant {
        Q::W4A16G128 => match proj {
            P::GateUpSwiGlu => mk_moe(
                H::MoeW4a16GateUpSwigluGrouped { sk8 },
                16,
                if sk8 { w2 } else { w16 },
                0,
            ),
            P::DownStage1 => {
                let sk = if sk4 {
                    4
                } else if num_k_groups % 5 == 0 {
                    5
                } else {
                    1
                };
                let wg = if sk == 5 { 4 } else { 16 / sk };
                mk_moe(
                    H::MoeW4a16DownGroupedStage1 {
                        sk_idx: H::moe_dn_grp_sk_idx(sk).unwrap_or(0),
                    },
                    (wg * sk) as u32,
                    ceil_div(num_tiles, wg),
                    0,
                )
            }
            P::UpRelu2 => return None,
        },
        Q::W3A16G64 => match proj {
            P::GateUpSwiGlu => mk_moe(
                H::MoeW3a16GateUpSwigluGrouped { sk8 },
                16,
                if sk8 { w2 } else { w16 },
                0,
            ),
            P::DownStage1 => mk_moe(
                H::MoeW3a16DownGroupedStage1 { sk4 },
                16,
                if sk4 { w4 } else { w16 },
                0,
            ),
            P::UpRelu2 => return None,
        },
        Q::W4A16G32Asym => match proj {
            P::GateUpSwiGlu => mk_moe(H::MoeW4a16G32AsymGateUpSwigluGroupedVerify, 16, w2, 0),
            P::UpRelu2 => mk_moe(H::MoeW4a16G32AsymUpRelu2GroupedVerify, 16, w2, 0),
            P::DownStage1 => mk_moe(H::MoeW4a16G32AsymDownGroupedVerifyStage1, 16, w4, 0),
        },
        Q::Nvfp4G16 => match proj {
            P::GateUpSwiGlu => mk_moe(H::MoeNvfp4GateUpSwigluGroupedVerify, 16, w2, 0),
            P::UpRelu2 => mk_moe(H::MoeNvfp4UpRelu2GroupedVerify, 16, w2, 0),
            P::DownStage1 => mk_moe(H::MoeNvfp4DownGroupedVerifyStage1, 16, w4, 0),
        },
        Q::Mxfp4G32 => match proj {
            P::GateUpSwiGlu => mk_moe(H::MoeMxfp4GateUpSwigluGroupedVerify, 16, w2, 0),
            P::UpRelu2 => mk_moe(H::MoeMxfp4UpRelu2GroupedVerify, 16, w2, 0),
            P::DownStage1 => mk_moe(H::MoeMxfp4DownGroupedVerifyStage1, 16, w4, 0),
        },
        Q::Mxfp8G32 => match proj {
            P::GateUpSwiGlu => mk_moe(H::MoeMxfp8GateUpSwigluGroupedVerify, 16, w2, 0),
            P::DownStage1 => mk_moe(H::MoeMxfp8DownGroupedVerifyStage1, 16, w4, 0),
            P::UpRelu2 => return None,
        },
        Q::Iq4Xs
        | Q::Q3K
        | Q::Iq3Xxs
        | Q::Iq3S
        | Q::Q2K
        | Q::Q2_0
        | Q::Iq2Xxs
        | Q::Iq2Xs
        | Q::Iq2S => {
            let fam = lowbit_fam(quant)?;
            match proj {
                P::GateUpSwiGlu => mk_moe(H::MoeLowBitGateUpGroupedVerify { fam }, 16, w2, 0),
                P::DownStage1 => mk_moe(H::MoeLowBitDownGroupedVerifyStage1 { fam }, 16, w8, 0),
                P::UpRelu2 => return None,
            }
        }
    })
}

fn resolve_moe_prefill_xmx(
    quant: ExpertQuant,
    proj: MoeProjection,
    num_tiles: i32,
) -> Option<ResolvedMoeKernel> {
    use {ExpertQuant as Q, HotKernel as H, MoeProjection as P};
    let w16 = ceil_div(num_tiles, 16);
    let w4 = ceil_div(num_tiles, 4);
    Some(match (quant, proj) {
        (Q::W4A16G128, P::GateUpSwiGlu) => mk_moe(H::MoeW4a16GateUpSwigluXmx, 16, w4, 8),
        (Q::W4A16G128, P::DownStage1) => mk_moe(H::MoeW4a16DownGroupedXmxStage1, 16, w16, 4),
        (Q::W3A16G64, P::GateUpSwiGlu) => mk_moe(H::MoeW3a16GateUpSwigluXmx, 16, w4, 8),
        (Q::W3A16G64, P::DownStage1) => mk_moe(H::MoeW3a16DownGroupedXmxStage1, 16, w16, 4),
        (Q::W4A16G32Asym, P::GateUpSwiGlu) => {
            mk_moe(H::MoeW4a16G32AsymGateUpSwigluGrouped, 16, w16, 0)
        }
        (Q::W4A16G32Asym, P::UpRelu2) => mk_moe(H::MoeW4a16G32AsymUpRelu2Grouped, 16, w16, 0),
        (Q::W4A16G32Asym, P::DownStage1) => mk_moe(H::MoeW4a16G32AsymDownGroupedStage1, 16, w16, 0),
        (Q::Nvfp4G16, P::GateUpSwiGlu) => mk_moe(H::MoeNvfp4GateUpSwigluGrouped, 16, w16, 0),
        (Q::Nvfp4G16, P::UpRelu2) => mk_moe(H::MoeNvfp4UpRelu2Grouped, 16, w16, 0),
        (Q::Nvfp4G16, P::DownStage1) => mk_moe(H::MoeNvfp4DownGroupedStage1, 16, w16, 0),
        (Q::Mxfp4G32, P::GateUpSwiGlu) => mk_moe(H::MoeMxfp4GateUpSwigluGrouped, 16, w16, 0),
        (Q::Mxfp4G32, P::UpRelu2) => mk_moe(H::MoeMxfp4UpRelu2Grouped, 16, w16, 0),
        (Q::Mxfp4G32, P::DownStage1) => mk_moe(H::MoeMxfp4DownGroupedStage1, 16, w16, 0),
        (Q::Mxfp8G32, P::GateUpSwiGlu) => mk_moe(H::MoeMxfp8GateUpSwigluGrouped, 16, w16, 0),
        (Q::Mxfp8G32, P::DownStage1) => mk_moe(H::MoeMxfp8DownGroupedStage1, 16, w16, 0),
        (
            Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::GateUpSwiGlu,
        ) => mk_moe(
            H::MoeLowBitGateUpGrouped {
                fam: lowbit_fam(quant)?,
            },
            16,
            w16,
            0,
        ),
        (
            Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::DownStage1,
        ) => mk_moe(
            H::MoeLowBitDownGroupedStage1 {
                fam: lowbit_fam(quant)?,
            },
            16,
            w16,
            0,
        ),
        (
            Q::W4A16G128
            | Q::W3A16G64
            | Q::Mxfp8G32
            | Q::Iq4Xs
            | Q::Q3K
            | Q::Iq3Xxs
            | Q::Iq3S
            | Q::Q2K
            | Q::Q2_0
            | Q::Iq2Xxs
            | Q::Iq2Xs
            | Q::Iq2S,
            P::UpRelu2,
        ) => return None,
    })
}

/// Exhaustive, zero-wildcard MoE kernel resolver mapping `(ExpertQuant, MoeProjection, MoeExecutionRegime)`
/// to its [`HotKernel`] slot and workgroup geometry.
pub fn resolve_moe_kernel(
    quant: ExpertQuant,
    proj: MoeProjection,
    regime: MoeExecutionRegime,
    num_k_groups: i32,
    num_tiles: i32,
) -> L0Result<ResolvedMoeKernel> {
    let resolved = match regime {
        MoeExecutionRegime::SingleToken => resolve_moe_single_token(quant, proj, num_k_groups),
        MoeExecutionRegime::SmallBatchVerify => {
            resolve_moe_small_batch_verify(quant, proj, num_k_groups, num_tiles)
        }
        MoeExecutionRegime::PrefillXmx => resolve_moe_prefill_xmx(quant, proj, num_tiles),
    };
    resolved.ok_or_else(|| {
        L0Error::InvalidArgument(format!(
            "unsupported MoE kernel combination ({quant:?}, {proj:?}, {regime:?})"
        ))
    })
}

/// Internal quantized MoE weight format tag driving table-based kernel selection and stride math.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantKind {
    W4a16G128,
    W3a16G64,
    W4a16G32Asym,
    Nvfp4G16,
    Mxfp4G32,
    Mxfp8G32,
}

/// Operation selector for [`kernel_for`] (M=1 active-expert and Stage-2 reduce kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantOp {
    MoeM1Gu(bool),
    MoeM1Up(bool),
    MoeM1Dn(bool),
    MoeRedS2(bool),
}

/// Table-driven mapping from `(QuantKind, QuantOp)` to its pre-resolved [`HotKernel`] key.
#[inline]
pub(crate) const fn kernel_for(quant: QuantKind, op: QuantOp) -> Option<HotKernel> {
    use {HotKernel as H, QuantKind as Q, QuantOp as O};
    Some(match op {
        O::MoeM1Gu(sk_hi) => match quant {
            Q::W4a16G128 => H::MoeW4a16GateUpSwiglu { sk8: sk_hi },
            Q::W3a16G64 => H::MoeW3a16GateUpSwiglu { sk8: sk_hi },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymGateUpSwiglu { sk8: sk_hi },
            Q::Nvfp4G16 => H::MoeNvfp4GateUpSwiglu { sk8: sk_hi },
            Q::Mxfp4G32 => H::MoeMxfp4GateUpSwiglu { sk4: sk_hi },
            Q::Mxfp8G32 => H::MoeMxfp8GateUpSwiglu { sk8: sk_hi },
        },
        O::MoeM1Up(sk_hi) => match quant {
            Q::Mxfp4G32 => H::MoeMxfp4UpRelu2 { sk4: sk_hi },
            Q::Nvfp4G16 => H::MoeNvfp4UpRelu2 { sk8: sk_hi },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymUpRelu2 { sk8: sk_hi },
            _ => return None,
        },
        O::MoeM1Dn(sk_hi) => match quant {
            Q::W4a16G128 => H::MoeW4a16DownAccum { sk2: sk_hi },
            Q::W3a16G64 => H::MoeW3a16DownAccum { sk2: sk_hi },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymDownAccum { sk2: sk_hi },
            Q::Nvfp4G16 => H::MoeNvfp4DownAccum { sk2: sk_hi },
            Q::Mxfp4G32 => H::MoeMxfp4DownAccum { sk4: sk_hi },
            Q::Mxfp8G32 => H::MoeMxfp8DownAccum { sk2: sk_hi },
        },
        O::MoeRedS2(vec64) => match quant {
            Q::W4a16G128 | Q::W3a16G64 => H::MoeW4a16DownReduceStage2 { vec64 },
            _ => return None,
        },
    })
}

/// Derived strides, tile counts, split-K flag, and 1D grid for M=1 MoE down-projection.
pub(crate) struct MoeDownLaunch {
    pub(crate) qw_stride: u64,
    pub(crate) sc_stride: u64,
    pub(crate) num_kg: i32,
    pub(crate) num_n_tiles: i32,
    pub(crate) sk_high: bool,
    pub(crate) local_x: u32,
    pub(crate) groups_x: u32,
}

impl QuantKind {
    #[inline]
    pub(crate) const fn as_expert_quant(self) -> ExpertQuant {
        match self {
            Self::W4a16G128 => ExpertQuant::W4A16G128,
            Self::W3a16G64 => ExpertQuant::W3A16G64,
            Self::W4a16G32Asym => ExpertQuant::W4A16G32Asym,
            Self::Nvfp4G16 => ExpertQuant::Nvfp4G16,
            Self::Mxfp4G32 => ExpertQuant::Mxfp4G32,
            Self::Mxfp8G32 => ExpertQuant::Mxfp8G32,
        }
    }

    #[inline]
    pub(crate) const fn k_align(self) -> i32 {
        match self {
            Self::W4a16G128 => 128,
            Self::W3a16G64 | Self::Nvfp4G16 | Self::Mxfp4G32 => 64,
            Self::W4a16G32Asym | Self::Mxfp8G32 => 32,
        }
    }

    #[inline]
    pub(crate) const fn moe_k_groups(self, in_dim: i32) -> (i32, i32) {
        match self {
            Self::W4a16G32Asym => (in_dim / 32, ceil_div(in_dim, 64) * 2),
            _ => (in_dim / self.k_align(), 0),
        }
    }

    #[inline]
    pub(crate) const fn moe_strides(self, out_dim: i32, in_dim: i32) -> (u64, u64) {
        let (o, i) = (out_dim as u64, in_dim as u64);
        match self {
            Self::W4a16G128 => (o * i / 8, o * (i / 128)),
            Self::W3a16G64 => ((o / 16) * (i / 64) * 96, o * (i / 64)),
            Self::W4a16G32Asym => {
                let b = (o / 16) * (ceil_div(in_dim, 64) * 2) as u64;
                (b * 64, b * 32)
            }
            Self::Nvfp4G16 => (o * i / 8, o * (i / 16)),
            Self::Mxfp4G32 => (o * i / 8, o * (i / 32)),
            Self::Mxfp8G32 => (o * i / 4, o * (i / 32)),
        }
    }

    #[inline]
    const fn flags(self) -> (bool, bool) {
        (
            !matches!(self, Self::Nvfp4G16),
            !matches!(self, Self::Mxfp4G32),
        )
    }

    #[inline]
    fn gu_meta(
        self,
        inter: i32,
        hidden: i32,
        act: (f32, f32),
        up: bool,
    ) -> ((u64, u64), (bool, bool, Option<bool>)) {
        let softcap = (!matches!(self, Self::Mxfp4G32)).then_some(act.0 > 0.0 || act.1 > 0.0);
        let (z_gs, z_bias) = self.flags();
        (
            self.moe_strides(if up { inter } else { 2 * inter }, hidden),
            (z_gs, up || z_bias, softcap),
        )
    }

    #[inline]
    pub(crate) fn moe_down_launch(
        self,
        hidden: i32,
        inter: i32,
        sk: i32,
        strict: bool,
    ) -> L0Result<MoeDownLaunch> {
        let (num_kg, eff_sk, sk_high, wg, num_n_tiles) =
            moe_down_geom(self, hidden, inter, sk, 2, strict)?;
        let (qw_stride, sc_stride) = self.moe_strides(hidden, inter);
        let thr = if matches!(self, Self::Mxfp4G32) { 4 } else { 8 };
        Ok(MoeDownLaunch {
            qw_stride,
            sc_stride,
            num_kg,
            num_n_tiles,
            sk_high,
            local_x: (wg * thr * eff_sk) as u32,
            groups_x: ceil_div(num_n_tiles, wg) as u32,
        })
    }
}

#[inline]
pub(crate) fn check_linear_dims(name: &str, m: i32, n: i32, k: i32, k_align: i32) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n > 0 && (n % 16) == 0 && k > 0 && (k % k_align) == 0,
        "{name} requires m>0, n>0 (n%16==0), k>0 (k%{k_align}==0); got m={m}, n={n}, k={k}"
    );
    Ok(())
}

#[inline]
pub(crate) const fn reduce_stage2_geom(hidden: i32) -> (bool, i32, i32) {
    let vec64 = (hidden % 64) == 0;
    let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
    (vec64, hidden / vec_w, local_w)
}

#[inline]
fn resolve_kernel(quant: QuantKind, op: QuantOp) -> L0Result<HotKernel> {
    kernel_for(quant, op)
        .ok_or_else(|| L0Error::InvalidArgument(format!("no kernel for {quant:?}/{op:?}")))
}

#[inline]
pub(crate) fn linear_slm_grid(sk: i32, is_m1: bool, num_n_tiles: i32) -> (usize, u32, u32) {
    if is_m1 {
        let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
        let wg = wg_tiles_slm(sk);
        (sk_idx, (wg * sk) as u32, ceil_div(num_n_tiles, wg) as u32)
    } else {
        let sk8 = sk >= 8;
        let eff = if sk8 { 8 } else { 1 };
        (usize::from(sk8), 16, ceil_div(num_n_tiles, 16 / eff) as u32)
    }
}

#[inline]
pub(crate) fn fused_gu_m1_geom(m: i32, inter: i32, num_kg: i32) -> (i32, usize, i32) {
    let target = if m <= 4 && inter <= 512 && num_kg >= 16 {
        16
    } else {
        8
    };
    let sk = if target >= 16 && num_kg >= 16 {
        16
    } else if num_kg >= 8 {
        8
    } else {
        1
    };
    (
        sk,
        HotKernel::w4a16_sk_idx(sk).unwrap_or(0),
        if sk <= 4 { 32 / sk } else { 16 / sk },
    )
}

#[inline]
pub(crate) fn moe_down_geom(
    q: QuantKind,
    hidden: i32,
    inter: i32,
    split_k: i32,
    max_auto: i32,
    strict: bool,
) -> L0Result<(i32, i32, bool, i32, i32)> {
    let (num_kg, is_mx) = (q.moe_k_groups(inter).0, matches!(q, QuantKind::Mxfp4G32));
    if is_mx {
        let sk4 = num_kg >= 4;
        let sk = if sk4 { 4 } else { 1 };
        return Ok((num_kg, sk, sk4, i32::from(!sk4) + 1, hidden / 16));
    }
    ensure_l0_arg!(
        !strict || split_k <= 0 || (split_k as u32).is_power_of_two(),
        "{q:?} MoE down has no kernel for split_k={split_k}"
    );
    let sk = SplitKPolicy::moe(num_kg, split_k, max_auto, max_auto);
    ensure_l0_arg!(
        !strict || sk == 1 || sk == max_auto,
        "{q:?} MoE down has no kernel for split_k={sk}"
    );
    let sk_high = sk == max_auto;
    let eff_sk = if sk_high { max_auto } else { 1 };
    Ok((
        num_kg,
        eff_sk,
        sk_high,
        i32::from(!sk_high) + 1,
        hidden / 16,
    ))
}

#[inline]
fn moe_m1_gu_sk(q: QuantKind, kg: i32, active: i32, split_k: i32, up: bool) -> (i32, bool, i32) {
    if matches!(q, QuantKind::Mxfp4G32) {
        let sk4 = kg >= 4 && (up || active <= 8);
        let sk = if sk4 { 4 } else { 1 };
        return (sk, sk4, 16 / sk);
    }
    let sk = SplitKPolicy::moe_gu(kg, split_k);
    let wg = match q {
        QuantKind::Nvfp4G16 | QuantKind::W4a16G32Asym => {
            if sk == 1 {
                32
            } else {
                16 / sk
            }
        }
        QuantKind::Mxfp8G32 => 16 / sk,
        _ => wg_tiles_slm(sk),
    };
    (sk, sk == 8, wg)
}

/// Event synchronization pair `(signal, wait)` forwarded to kernel dispatch helpers.
pub(crate) type SyncDeps<'a> = (Option<&'a Event>, &'a [&'a Event]);

/// Compact borrowed dispatcher pairing [`KernelCatalog`] with a [`QuantKind`].
#[derive(Clone, Copy)]
pub(crate) struct QuantDispatch<'a>(pub(crate) &'a KernelCatalog, pub(crate) QuantKind);

impl QuantDispatch<'_> {
    pub(crate) fn moe_m1_gu<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeM1GateUpParams,
        (num_active, hidden): (i32, i32),
        (split_k, up_relu2): (i32, bool),
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        check_moe_dims(op_name, num_active, p.inter, hidden, q.k_align())?;
        let kg = q.moe_k_groups(hidden);
        let (sk, sk_high, wg) = moe_m1_gu_sk(q, kg.0, num_active, split_k, up_relu2);
        let (strides, flags) = q.gu_meta(p.inter, hidden, (p.act_p0, p.act_p1), up_relu2);
        let mut params = finalize_moe_m1_gu(p, num_active, strides, kg, flags);
        if matches!(q, QuantKind::Mxfp4G32) {
            if up_relu2 {
                params.act_p1 = 0.0;
            } else {
                params.expert_bias_stride = (2 * p.inter) as u64;
            }
        }
        let op = if up_relu2 {
            QuantOp::MoeM1Up(sk_high)
        } else {
            QuantOp::MoeM1Gu(sk_high)
        };
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, op)?, 1d((wg * sk) as u32, ceil_div(params.total_tiles, wg) as u32), &params, sig, wait)
    }

    pub(crate) fn moe_m1_dn<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeM1DownAccumParams,
        split_k: i32,
        strict_sk: bool,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        check_moe_dims(op_name, p.num_active, p.hidden, p.inter, q.k_align())?;
        let g = q.moe_down_launch(p.hidden, p.inter, split_k, strict_sk)?;
        let params = finalize_moe_m1_dn(
            p,
            (g.qw_stride, g.sc_stride),
            q.moe_k_groups(p.inter),
            q.flags(),
        );
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, QuantOp::MoeM1Dn(g.sk_high))?, 1d(g.local_x, g.groups_x), &params, sig, wait)
    }

    /// Unified grouped MoE Gate+Up+SwiGLU / Up+ReLU2 dispatcher via `classify_moe_regime` + `resolve_moe_kernel`.
    pub(crate) fn moe_grp_gu<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeGroupedGateUpParams,
        up_relu2: bool,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        let is_w34 = matches!(q, QuantKind::W4a16G128 | QuantKind::W3a16G64);
        if is_w34 {
            if p.num_groups <= 0 {
                return Ok(());
            }
            check_linear_dims(op_name, 1, p.inter, p.hidden, q.k_align())?;
        } else {
            check_moe_grouped_dims(
                op_name,
                p.num_groups,
                p.group_stride,
                p.inter,
                p.hidden,
                q.k_align(),
            )?;
        }
        let kg = q.moe_k_groups(p.hidden);
        let (strides, flags) = q.gu_meta(p.inter, p.hidden, (p.act_p0, p.act_p1), up_relu2);
        let nt = p.inter / 16;
        let proj = if up_relu2 {
            MoeProjection::UpRelu2
        } else {
            MoeProjection::GateUpSwiGlu
        };
        let eff_stride = if is_w34 && p.group_stride <= 0 {
            8
        } else {
            p.group_stride
        };
        let regime = classify_moe_regime(
            q.as_expert_quant(),
            proj,
            None,
            p.num_groups,
            eff_stride,
            kg.0,
            self.0.xe_cores(),
        );
        let resolved = resolve_moe_kernel(q.as_expert_quant(), proj, regime, kg.0, nt)?;
        let mut params = finalize_moe_grp_gu(
            p,
            strides,
            (resolved.wgs_per_group, resolved.k_merge),
            kg,
            flags,
        );
        if is_w34 {
            params.group_stride = 8;
        } else if matches!(q, QuantKind::Mxfp4G32) {
            if up_relu2 {
                params.act_p1 = 0.0;
            } else {
                params.expert_bias_stride = (2 * p.inter) as u64;
            }
        }
        dispatch_pod!(
            self.0, sink, hot: resolved.hot,
            1d(resolved.local_x, (p.num_groups * resolved.wgs_per_group) as u32),
            &params, sig, wait
        )
    }

    /// Unified grouped MoE Down Stage-1 dispatcher via `classify_moe_regime` + `resolve_moe_kernel`.
    pub(crate) fn moe_grp_dn<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeGroupedDownStage1Params,
        m_hint: Option<i32>,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        let is_w34 = matches!(q, QuantKind::W4a16G128 | QuantKind::W3a16G64);
        if is_w34 {
            if p.num_groups <= 0 {
                return Ok(());
            }
        } else {
            check_moe_grouped_dims(
                op_name,
                p.num_groups,
                p.group_stride,
                p.hidden,
                p.inter,
                q.k_align(),
            )?;
        }
        let (kg, nt) = (q.moe_k_groups(p.inter), p.hidden / 16);
        let eff_stride = if is_w34 && p.group_stride <= 0 {
            8
        } else {
            p.group_stride
        };
        let regime = classify_moe_regime(
            q.as_expert_quant(),
            MoeProjection::DownStage1,
            m_hint,
            p.num_groups,
            eff_stride,
            kg.0,
            self.0.xe_cores(),
        );
        let resolved = resolve_moe_kernel(
            q.as_expert_quant(),
            MoeProjection::DownStage1,
            regime,
            kg.0,
            nt,
        )?;
        let mut params = finalize_moe_grp_dn(
            p,
            q.moe_strides(p.hidden, p.inter),
            (resolved.wgs_per_group, resolved.k_merge),
            kg,
            q.flags(),
        );
        if is_w34 {
            params.group_stride = 8;
        }
        dispatch_pod!(
            self.0, sink, hot: resolved.hot,
            1d(resolved.local_x, (p.num_groups * resolved.wgs_per_group) as u32),
            &params, sig, wait
        )
    }

    pub(crate) fn moe_red_s2<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        p: &MoeDownReduceArgs,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let (vec64, nt, lw) = reduce_stage2_geom(p.hidden);
        let yb = bytes_2d_i32(p.m, p.hidden, 2);
        dispatch_kernel!(
            self.0, sink, hot: resolve_kernel(self.1, QuantOp::MoeRedS2(vec64))?,
            2d((lw as u32, 1), (ceil_div(nt, lw) as u32, p.m as u32)),
            [i32: nt, r_ptr: (p.tok_hot_cnt, bytes_i32(p.m, 4)),
             r_ptr: (p.tok_hot_pair_ids, bytes_2d_i32(p.m, p.top_k, 4)), i32: p.top_k,
             r_ptr: p.pair_out_half, i32: p.hidden, r_opt: (p.residual_add, yb), w_ptr: (p.y, yb)],
            sig, wait
        )
    }

    pub(crate) fn moe_grp_dn_accum<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceArgs,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0 && s2.top_k > 0,
            "{op_name} invalid dims: m={}, top_k={}",
            s2.m,
            s2.top_k
        );
        self.moe_grp_dn(sink, op_name, s1, Some(s2.m), (None, wait))?;
        sink.append_barrier()?;
        QuantDispatch(self.0, QuantKind::W4a16G128).moe_red_s2(sink, s2, (sig, &[]))
    }
}

/// Declaratively generates thin public quantized MoE facade methods delegating to [`QuantDispatch`].
macro_rules! delegate_quant_moe {
    () => {};
    ($(#[$d:meta])* m1_gu_nosk $n:ident ($q:ident, $u:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, na: i32, h: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_gu(k, stringify!($n), p, (na, h), (0, $u), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_gu $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, dims: (i32, i32), sk: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_gu(k, stringify!($n), p, dims, (sk, false), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_up $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, dims: (i32, i32), sk: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_gu(k, stringify!($n), p, dims, (sk, true), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_gu_nosync $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, na: i32, h: i32, sk: i32) => |d, k| d.moe_m1_gu(k, stringify!($n), p, (na, h), (sk, false), (None, &[])));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn_nosk $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_dn(k, stringify!($n), p, 0, false, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn $n:ident ($q:ident, $st:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, sk: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_dn(k, stringify!($n), p, sk, $st, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn_nosync $n:ident ($q:ident, $st:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, sk: i32) => |d, k| d.moe_m1_dn(k, stringify!($n), p, sk, $st, (None, &[])));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_gu $n:ident ($q:ident, $u:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeGroupedGateUpParams, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_gu(k, stringify!($n), p, $u, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_dn_s1 $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeGroupedDownStage1Params, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_dn(k, stringify!($n), p, None, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_dn_accum $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (s1: &MoeGroupedDownStage1Params, s2: &MoeDownReduceArgs, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_dn_accum(k, stringify!($n), s1, s2, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* red_s2 $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeDownReduceArgs, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_red_s2(k, p, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    (@f $(#[$d:meta])* $n:ident ($q:ident) ($($a:ident: $t:ty),*) => |$d2:ident, $k:ident| $b:expr) => {
        $(#[$d])*
        pub fn $n<S: ComputeSink + ?Sized>(&self, $k: &mut S, $($a: $t),*) -> L0Result<()> {
            let $d2 = $crate::quant_common::QuantDispatch(self.0, $crate::quant_common::QuantKind::$q);
            $b
        }
    };
}
pub(crate) use delegate_quant_moe;
