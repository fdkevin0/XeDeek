//! Native lossless `MXFP8_G32`, `Q6_K`, and `Q5_K` dense linear, `lm_head`, and Gate+Up+SwiGLU
//! kernel launchers (`KernelUnit::DenseQuant`).

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::ceil_div;
use crate::pack::pod_abi::{
    DenseQuantLinearParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::quant_common::{check_linear_dims, delegate_quant_moe, MoeDownReduceArgs};
use crate::{define_args, define_kernel_facade, dispatch_pod};

/// Runtime epilogue flag selecting FP32 logit output (`lm_head`) in [`DenseQuantLinearParams::flags`].
const FLAG_FP32_OUT: u32 = 1;
/// Runtime scale-mode flag selecting per-channel FP32 scales `[n]` on `MxFp8G32Policy` kernels.
const FLAG_FP8_PER_CHANNEL: u32 = 2;

/// Native dense quantized weight format handled by [`DenseQuantKernels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DenseQuantFormat {
    /// OCP `MXFP8_G32` (`FP8_E4M3FN` + `UE8M0` group-32, `8.25 bpw`).
    Mxfp8G32,
    /// Native `FP8_E4M3` (`FP8_E4M3FN` tiled weights + per-channel / per-tensor FP32 scales).
    Fp8E4M3,
    /// GGUF `Q6_K` 6-bit super-block-256 (`6.5625 bpw`).
    Q6K,
    /// GGUF `Q5_K` 5-bit asymmetric super-block-256 (`5.625 bpw`).
    Q5K,
}

impl DenseQuantFormat {
    #[inline]
    pub(crate) const fn fmt_idx(self) -> usize {
        match self {
            Self::Mxfp8G32 | Self::Fp8E4M3 => 0,
            Self::Q6K => 1,
            Self::Q5K => 2,
        }
    }

    #[inline]
    pub(crate) const fn group_size(self) -> i32 {
        match self {
            Self::Mxfp8G32 | Self::Fp8E4M3 => 32,
            Self::Q6K | Self::Q5K => 256,
        }
    }

    #[inline]
    pub(crate) const fn sk_hi(self) -> i32 {
        match self {
            Self::Mxfp8G32 | Self::Fp8E4M3 => 8,
            Self::Q6K | Self::Q5K => 4,
        }
    }

    #[inline]
    pub(crate) const fn extra_flags(self) -> u32 {
        match self {
            Self::Fp8E4M3 => FLAG_FP8_PER_CHANNEL,
            Self::Mxfp8G32 | Self::Q6K | Self::Q5K => 0,
        }
    }

    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Mxfp8G32 => "MXFP8_G32",
            Self::Fp8E4M3 => "FP8_E4M3",
            Self::Q6K => "Q6_K",
            Self::Q5K => "Q5_K",
        }
    }
}

define_args! {
    /// Typed arguments for [`DenseQuantKernels::linear`].
    pub struct DenseQuantLinearArgs {
        "Input activations `[m, k]` FP16." x: u64,
        "Packed `TILE_N = 16` quantized weights." qweight: u64,
        "Packed `TILE_N = 16` byte scales." scales: u64,
        "Optional FP16 per-channel bias `[n]`." bias: Option<u64>,
        "Optional FP16 residual `[m, n]` (ignored when `fp32_out` is true)." residual_add: Option<u64>,
        "Output buffer (`half[m, n]` or `float[m, n]` when `fp32_out`)." y: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Output columns (`n > 0`, `% 16 == 0`)." n: i32,
        "Input reduction width (`k > 0`, `% group_size == 0`)." k: i32,
        "Emit FP32 logits instead of FP16 (`lm_head`)." fp32_out: bool,
    }

    /// Typed arguments for [`DenseQuantKernels::gate_up_silu`].
    pub struct DenseQuantGateUpArgs {
        "Input activations `[m, hidden]` FP16." x: u64,
        "Packed `TILE_N = 16` gate weights." gate_qw: u64,
        "Packed `TILE_N = 16` gate byte scales." gate_sc: u64,
        "Packed `TILE_N = 16` up weights." up_qw: u64,
        "Packed `TILE_N = 16` up byte scales." up_sc: u64,
        "Output FP16 SwiGLU activations `[m, inter]`." y: u64,
        "Batch token count (`m > 0`)." m: i32,
        "Intermediate width (`inter > 0`, `% 16 == 0`)." inter: i32,
        "Input hidden width (`hidden > 0`, `% group_size == 0`)." hidden: i32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for native `MXFP8_G32`, `Q6_K`, and `Q5_K` dense kernels.
    DenseQuantKernels
);

impl DenseQuantKernels<'_> {
    delegate_quant_moe! {
        /// Launch active-expert `MXFP8_G32` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
        m1_gu moe_mxfp8_gate_up_swiglu (Mxfp8G32);
        /// Launch active-expert `MXFP8_G32` down-projection with weighted SLM reduction (`M = 1`).
        m1_dn moe_mxfp8_down_accum (Mxfp8G32, false);
        /// Launch grouped multi-token `MXFP8_G32` fused Gate + Up + (Softcapped) SwiGLU.
        grp_gu moe_mxfp8_gate_up_swiglu_grouped (Mxfp8G32, false);
        /// Launch grouped multi-token `MXFP8_G32` down-projection Stage 1.
        grp_dn_s1 moe_mxfp8_down_grouped_stage1 (Mxfp8G32);
        /// Launch complete 2-stage grouped multi-token `MXFP8_G32` down-projection + FP32 reduction.
        grp_dn_accum moe_mxfp8_down_grouped_accum (Mxfp8G32);
    }

    #[inline]
    const fn select_sk(fmt: DenseQuantFormat, num_k_groups: i32, n: i32) -> (i32, bool) {
        let hi = fmt.sk_hi();
        if num_k_groups >= hi && n <= 16_384 {
            (hi, true)
        } else {
            (1, false)
        }
    }

    /// Launch native `MXFP8_G32`, `Q6_K`, or `Q5_K` dense linear / `lm_head` projection.
    pub fn linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: DenseQuantFormat,
        p: &DenseQuantLinearArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let gs = fmt.group_size();
        check_linear_dims(fmt.name(), p.m, p.n, p.k, gs)?;
        let (num_n_tiles, num_k_groups) = (p.n / 16, p.k / gs);
        let params = DenseQuantLinearParams {
            x: p.x,
            qweight: p.qweight,
            scales: p.scales,
            up_qweight: 0,
            up_scales: 0,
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
            flags: (u32::from(p.fp32_out) * FLAG_FP32_OUT) | fmt.extra_flags(),
        };
        let fi = fmt.fmt_idx();
        if p.m == 1 {
            let (sk, sk_hi) = Self::select_sk(fmt, num_k_groups, p.n);
            let wg = 16 / sk;
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::DenseQuantGemv { fmt: fi, sk_hi },
                1d(16, ceil_div(num_n_tiles, wg) as u32), &params, signal, wait
            );
        }
        if p.m <= 8 {
            let (sk, sk_hi) = Self::select_sk(fmt, num_k_groups, p.n);
            let wg = 16 / sk;
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::DenseQuantDpasVerify { fmt: fi, m8: p.m > 4, sk_hi },
                1d(16, ceil_div(num_n_tiles, wg) as u32), &params, signal, wait
            );
        }
        if matches!(fmt, DenseQuantFormat::Mxfp8G32 | DenseQuantFormat::Fp8E4M3) {
            let total_wgs = (ceil_div(p.m, 128) * ceil_div(num_n_tiles, 8)) as u32;
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::DenseQuantDpasPrefill { fmt: fi },
                1d(32, total_wgs), &params, signal, wait
            );
        }
        dispatch_pod!(
            self.0, sink, hot: HotKernel::DenseQuantDpasPrefill { fmt: fi },
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(p.m, 8) as u32)), &params, signal, wait
        )
    }

    /// Launch fused `SiLU(x @ gate^T) * (x @ up^T)` for `MXFP8_G32`, `Q6_K`, or `Q5_K`.
    pub fn gate_up_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        fmt: DenseQuantFormat,
        p: &DenseQuantGateUpArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let gs = fmt.group_size();
        check_linear_dims(fmt.name(), p.m, p.inter, p.hidden, gs)?;
        let (num_n_tiles, num_k_groups) = (p.inter / 16, p.hidden / gs);
        let params = DenseQuantLinearParams {
            x: p.x,
            qweight: p.gate_qw,
            scales: p.gate_sc,
            up_qweight: p.up_qw,
            up_scales: p.up_sc,
            bias: 0,
            residual_add: 0,
            y: p.y,
            m: p.m,
            n: p.inter,
            k: p.hidden,
            num_n_tiles,
            num_k_groups,
            flags: fmt.extra_flags(),
        };
        let fi = fmt.fmt_idx();
        if p.m > 8 {
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::DenseQuantGateUpDpas { fmt: fi },
                2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(p.m, 8) as u32)),
                &params, signal, wait
            );
        }
        let (sk, sk_hi) = Self::select_sk(fmt, num_k_groups, p.inter);
        let wg = 16 / sk;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::DenseQuantGateUpSilu { fmt: fi, sk_hi },
            2d((16, 1), (ceil_div(num_n_tiles, wg) as u32, p.m as u32)), &params, signal, wait
        )
    }
}
