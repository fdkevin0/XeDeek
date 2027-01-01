//! Native zero-float low-bit dense (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`) and MoE
//! (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`/`Q2_0`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`) launchers.

use xedeek_core::quant::lowbit_luts::{
    LUT_OFF_IQ2S, LUT_OFF_IQ2XS, LUT_OFF_IQ2XXS, LUT_OFF_IQ3S, LUT_OFF_IQ3XXS, LUT_OFF_IQ4NL,
};
use xedeek_core::{ExpertQuant, QuantSpec, WeightQuant};

use crate::catalog::ComputeSink;
use crate::dense_quant_ops::{DenseQuantGateUpArgs, DenseQuantLinearArgs};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::moe_ops::MoeKernels;
use crate::ops_common::{ceil_div, check_moe_dims, check_moe_grouped_dims};
use crate::pack::pod_abi::{
    LowBitLinearParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeLowBitGroupedParams,
    MoeLowBitM1Params, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::quant_common::{
    check_linear_dims, classify_moe_regime, resolve_moe_kernel, MoeDownReduceArgs, MoeProjection,
};
use crate::{define_kernel_facade, dispatch_pod};

const FLAG_FP32_OUT: u32 = 1;

/// Native low-bit dense format handled by [`LowBitKernels::linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LowBitDenseFormat {
    /// GGUF `IQ4_XS` (`4.250 bpw`).
    Iq4Xs,
    /// GGUF `Q3_K` (`3.4375 bpw`).
    Q3K,
    /// GGUF `IQ3_XXS` (`3.0625 bpw`).
    Iq3Xxs,
    /// GGUF `IQ3_S` (`3.4375 bpw`).
    Iq3S,
}

impl LowBitDenseFormat {
    /// Maps a [`WeightQuant`] to a [`LowBitDenseFormat`] if handled by `KernelUnit::LowBitDense`.
    #[inline]
    #[must_use]
    pub const fn from_weight_quant(q: WeightQuant) -> Option<Self> {
        match q {
            WeightQuant::Iq4Xs => Some(Self::Iq4Xs),
            WeightQuant::Q3K => Some(Self::Q3K),
            WeightQuant::Iq3Xxs => Some(Self::Iq3Xxs),
            WeightQuant::Iq3S => Some(Self::Iq3S),
            _ => None,
        }
    }

    #[inline]
    const fn fmt_idx(self) -> usize {
        match self {
            Self::Iq4Xs => 0,
            Self::Q3K => 1,
            Self::Iq3Xxs => 2,
            Self::Iq3S => 3,
        }
    }

    #[inline]
    const fn lut_offset(self) -> Option<usize> {
        match self {
            Self::Iq4Xs => Some(LUT_OFF_IQ4NL),
            Self::Q3K => None,
            Self::Iq3Xxs => Some(LUT_OFF_IQ3XXS),
            Self::Iq3S => Some(LUT_OFF_IQ3S),
        }
    }

    #[inline]
    const fn name(self) -> &'static str {
        match self {
            Self::Iq4Xs => "IQ4_XS",
            Self::Q3K => "Q3_K",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
        }
    }
}

#[inline]
fn moe_lowbit_meta(q: ExpertQuant) -> L0Result<(QuantSpec, usize, u32, Option<usize>)> {
    match q {
        ExpertQuant::Iq4Xs => Ok((QuantSpec::IQ4_XS, 0, 0, Some(LUT_OFF_IQ4NL))),
        ExpertQuant::Q3K => Ok((QuantSpec::Q3_K, 1, 0, None)),
        ExpertQuant::Iq3Xxs => Ok((QuantSpec::IQ3_XXS, 2, 0, Some(LUT_OFF_IQ3XXS))),
        ExpertQuant::Iq3S => Ok((QuantSpec::IQ3_S, 3, 0, Some(LUT_OFF_IQ3S))),
        ExpertQuant::Q2K => Ok((QuantSpec::Q2_K, 4, 0, None)),
        ExpertQuant::Q2_0 => Ok((QuantSpec::Q2_0, 4, 1, None)),
        ExpertQuant::Iq2Xxs => Ok((QuantSpec::IQ2_XXS, 5, 0, Some(LUT_OFF_IQ2XXS))),
        ExpertQuant::Iq2Xs => Ok((QuantSpec::IQ2_XS, 5, 1, Some(LUT_OFF_IQ2XS))),
        ExpertQuant::Iq2S => Ok((QuantSpec::IQ2_S, 5, 2, Some(LUT_OFF_IQ2S))),
        other => Err(L0Error::InvalidArgument(format!(
            "unsupported low-bit MoE format {other:?}"
        ))),
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for native low-bit dense and MoE GPU kernels.
    LowBitKernels
);

impl LowBitKernels<'_> {
    fn resolve_lut(self, off: Option<usize>) -> L0Result<u64> {
        match off {
            Some(b) => self.0.lowbit_lut_addr(b),
            None => Ok(0),
        }
    }

    /// Launch native low-bit dense linear / `lm_head` projection (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`).
    pub fn linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: LowBitDenseFormat,
        p: &DenseQuantLinearArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_linear_dims(fmt.name(), p.m, p.n, p.k, 256)?;
        let (num_n_tiles, num_k_groups) = (p.n / 16, p.k / 256);
        let lut = self.resolve_lut(fmt.lut_offset())?;
        let params = LowBitLinearParams {
            x: p.x,
            qweight: p.qweight,
            scales: p.scales,
            up_qweight: 0,
            up_scales: 0,
            lut,
            bias: p.bias.unwrap_or(0),
            residual_add: if p.fp32_out {
                0
            } else {
                p.residual_add.unwrap_or(0)
            },
            y: p.y,
            m: p.m,
            n: p.n,
            k: p.k,
            num_n_tiles,
            num_k_groups,
            flags: u32::from(p.fp32_out) * FLAG_FP32_OUT,
        };
        let fi = fmt.fmt_idx();
        let sk8 = num_k_groups >= 8 && p.n <= 16_384;
        let wg = if sk8 { 2 } else { 16 };
        if p.m == 1 {
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::LowBitDenseGemv { fmt: fi, sk8 },
                1d(16, ceil_div(num_n_tiles, wg) as u32), &params, signal, wait
            );
        }
        if p.m <= 8 {
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::LowBitDenseDpasVerify { fmt: fi, m8: p.m > 4, sk8 },
                1d(16, ceil_div(num_n_tiles, wg) as u32), &params, signal, wait
            );
        }
        dispatch_pod!(
            self.0, sink, hot: HotKernel::LowBitDenseDpasPrefill { fmt: fi },
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(p.m, 8) as u32)),
            &params, signal, wait
        )
    }

    /// Launch fused `SiLU(x @ gate^T) * (x @ up^T)` for native low-bit dense weights.
    pub fn gate_up_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: LowBitDenseFormat,
        p: &DenseQuantGateUpArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_linear_dims(fmt.name(), p.m, p.inter, p.hidden, 256)?;
        let (num_n_tiles, num_k_groups) = (p.inter / 16, p.hidden / 256);
        let lut = self.resolve_lut(fmt.lut_offset())?;
        let params = LowBitLinearParams {
            x: p.x,
            qweight: p.gate_qw,
            scales: p.gate_sc,
            up_qweight: p.up_qw,
            up_scales: p.up_sc,
            lut,
            bias: 0,
            residual_add: 0,
            y: p.y,
            m: p.m,
            n: p.inter,
            k: p.hidden,
            num_n_tiles,
            num_k_groups,
            flags: 0,
        };
        let fi = fmt.fmt_idx();
        if p.m > 8 {
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::LowBitDenseGateUpDpas { fmt: fi },
                2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(p.m, 8) as u32)),
                &params, signal, wait
            );
        }
        let sk8 = num_k_groups >= 8;
        let wg = if sk8 { 2 } else { 16 };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::LowBitDenseGateUpSilu { fmt: fi, sk8 },
            2d((16, 1), (ceil_div(num_n_tiles, wg) as u32, p.m as u32)),
            &params, signal, wait
        )
    }

    /// Launch `M=1` low-bit MoE fused Gate+Up+SwiGLU.
    pub fn moe_m1_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: ExpertQuant,
        p: &MoeM1GateUpParams,
        (num_active, hidden): (i32, i32),
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (spec, fam, flags, lut_off) = moe_lowbit_meta(fmt)?;
        check_moe_dims(spec.format_name, num_active, p.inter, hidden, 256)?;
        let num_n_tiles = p.inter / 16;
        let total_tiles = num_active * num_n_tiles;
        let num_k_groups = hidden / 256;
        let sk8 = num_k_groups >= 8;
        let wg = if sk8 { 2 } else { 16 };
        let lut = self.resolve_lut(lut_off)?;
        let params = MoeLowBitM1Params {
            x: p.x,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            lut,
            active_expert_ids: p.active_expert_ids,
            active_expert_weights: 0,
            residual_add: 0,
            y: p.out_mid,
            expert_qw_stride: spec.qweight_u32_count(2 * p.inter as usize, hidden as usize) as u64,
            expert_sc_stride: spec.scale_bytes(2 * p.inter as usize, hidden as usize) as u64,
            num_n_tiles,
            total_tiles,
            num_k_groups,
            num_active,
            n_dim: p.inter,
            k_dim: hidden,
            gate_cap: p.act_p0,
            up_cap: p.act_p1,
            flags,
            pad: 0,
        };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeLowBitGateUpSwiglu { fam, sk8 },
            1d(16, ceil_div(total_tiles, wg) as u32), &params, signal, wait
        )
    }

    /// Launch `M=1` low-bit MoE Down-projection + weighted accumulation.
    pub fn moe_m1_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: ExpertQuant,
        p: &MoeM1DownAccumParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (spec, fam, flags, lut_off) = moe_lowbit_meta(fmt)?;
        check_moe_dims(spec.format_name, p.num_active, p.hidden, p.inter, 256)?;
        let num_n_tiles = p.hidden / 16;
        let num_k_groups = p.inter / 256;
        let sk2 = num_k_groups >= 2;
        let wg = if sk2 { 1 } else { 2 };
        let lut = self.resolve_lut(lut_off)?;
        let params = MoeLowBitM1Params {
            x: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            lut,
            active_expert_ids: p.active_expert_ids,
            active_expert_weights: p.active_expert_weights,
            residual_add: p.residual_add,
            y: p.y,
            expert_qw_stride: spec.qweight_u32_count(p.hidden as usize, p.inter as usize) as u64,
            expert_sc_stride: spec.scale_bytes(p.hidden as usize, p.inter as usize) as u64,
            num_n_tiles,
            total_tiles: 0,
            num_k_groups,
            num_active: p.num_active,
            n_dim: p.hidden,
            k_dim: p.inter,
            gate_cap: 0.0,
            up_cap: 0.0,
            flags,
            pad: 0,
        };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeLowBitDownAccum { fam, sk2 },
            1d(16, ceil_div(num_n_tiles, wg) as u32), &params, signal, wait
        )
    }

    /// Launch grouped multi-token low-bit MoE Gate+Up+SwiGLU via `classify_moe_regime` + `resolve_moe_kernel`.
    pub fn moe_grouped_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: ExpertQuant,
        p: &MoeGroupedGateUpParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (spec, _fam, flags, lut_off) = moe_lowbit_meta(fmt)?;
        check_moe_grouped_dims(
            spec.format_name,
            p.num_groups,
            p.group_stride,
            p.inter,
            p.hidden,
            256,
        )?;
        let num_tiles = p.inter / 16;
        let num_k_groups = p.hidden / 256;
        let regime = classify_moe_regime(
            fmt,
            MoeProjection::GateUpSwiGlu,
            None,
            p.num_groups,
            p.group_stride,
            num_k_groups,
            self.0.xe_cores(),
        );
        let resolved = resolve_moe_kernel(
            fmt,
            MoeProjection::GateUpSwiGlu,
            regime,
            num_k_groups,
            num_tiles,
        )?;
        let lut = self.resolve_lut(lut_off)?;
        let params = MoeLowBitGroupedParams {
            x: p.x,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            lut,
            group_slots: p.group_slots,
            group_tok_cnt: p.group_tok_cnt,
            group_in_ids: p.group_tok_ids,
            group_pair_ids: p.group_pair_ids,
            group_tok_wts: 0,
            y: p.out_mid,
            expert_qw_stride: spec.qweight_u32_count(2 * p.inter as usize, p.hidden as usize)
                as u64,
            expert_sc_stride: spec.scale_bytes(2 * p.inter as usize, p.hidden as usize) as u64,
            wgs_per_group: resolved.wgs_per_group,
            num_groups: p.num_groups,
            group_stride: p.group_stride,
            num_tiles,
            num_k_groups,
            out_dim: p.inter,
            k_dim: p.hidden,
            gate_cap: p.act_p0,
            up_cap: p.act_p1,
            flags,
        };
        dispatch_pod!(
            self.0, sink, hot: resolved.hot,
            1d(resolved.local_x, (p.num_groups * resolved.wgs_per_group) as u32), &params, signal, wait
        )
    }

    fn moe_grouped_down_stage1_inner<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        fmt: ExpertQuant,
        p: &MoeGroupedDownStage1Params,
        m_hint: Option<i32>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (spec, _fam, flags, lut_off) = moe_lowbit_meta(fmt)?;
        check_moe_grouped_dims(
            spec.format_name,
            p.num_groups,
            p.group_stride,
            p.hidden,
            p.inter,
            256,
        )?;
        let num_tiles = p.hidden / 16;
        let num_k_groups = p.inter / 256;
        let regime = classify_moe_regime(
            fmt,
            MoeProjection::DownStage1,
            m_hint,
            p.num_groups,
            p.group_stride,
            num_k_groups,
            self.0.xe_cores(),
        );
        let resolved = resolve_moe_kernel(
            fmt,
            MoeProjection::DownStage1,
            regime,
            num_k_groups,
            num_tiles,
        )?;
        let lut = self.resolve_lut(lut_off)?;
        let params = MoeLowBitGroupedParams {
            x: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            lut,
            group_slots: p.group_slots,
            group_tok_cnt: p.group_tok_cnt,
            group_in_ids: p.group_pair_ids,
            group_pair_ids: p.group_pair_ids,
            group_tok_wts: p.group_tok_wts,
            y: p.pair_out_half,
            expert_qw_stride: spec.qweight_u32_count(p.hidden as usize, p.inter as usize) as u64,
            expert_sc_stride: spec.scale_bytes(p.hidden as usize, p.inter as usize) as u64,
            wgs_per_group: resolved.wgs_per_group,
            num_groups: p.num_groups,
            group_stride: p.group_stride,
            num_tiles,
            num_k_groups,
            out_dim: p.hidden,
            k_dim: p.inter,
            gate_cap: 0.0,
            up_cap: 0.0,
            flags,
        };
        dispatch_pod!(
            self.0, sink, hot: resolved.hot,
            1d(resolved.local_x, (p.num_groups * resolved.wgs_per_group) as u32), &params, signal, wait
        )
    }

    /// Launch grouped multi-token XMX DPAS low-bit MoE Down Stage-1 (pair with `MoeW4a16DownReduceStage2`).
    pub fn moe_grouped_down_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: ExpertQuant,
        p: &MoeGroupedDownStage1Params,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.moe_grouped_down_stage1_inner(sink, fmt, p, None, signal, wait)
    }

    /// Launch complete 2-stage grouped multi-token low-bit MoE Down + FP32 Stage-2 reduction.
    pub fn moe_grouped_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: ExpertQuant,
        s1: &MoeGroupedDownStage1Params,
        r: &MoeDownReduceArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.moe_grouped_down_stage1_inner(sink, fmt, s1, Some(r.m), None, wait)?;
        sink.append_barrier()?;
        MoeKernels::new(self.0).moe_w4a16_down_reduce_stage2(sink, r, signal, &[])
    }
}
