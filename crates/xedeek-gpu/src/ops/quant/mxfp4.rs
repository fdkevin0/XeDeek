//! Native lossless `MXFP4_G32` (`4.25 bpp`) MoE expert and GptOss router kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::moe_ops::{MoeDownReduceArgs, MoeKernels};
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, finalize_moe_grp_dn, finalize_moe_grp_gu,
    finalize_moe_m1_dn, finalize_moe_m1_gu,
};
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`Mxfp4Kernels::gpt_oss_router_topk`].
    pub struct GptOssRouterArgs {
        "Input hidden states `[m, hidden]` FP16." x: u64,
        "Router weights `[num_experts, hidden]` FP16." router_w: u64,
        "Optional router bias `[num_experts]` FP32." router_bias: Option<u64>,
        "Output selected expert IDs `[m, top_k]` i32." out_ids: u64,
        "Output routing weights `[m, top_k]` f32." out_wts: u64,
        "Total experts (`1..=64`)." num_experts: i32,
        "Hidden width (`> 0`, `% 32 == 0`)." hidden: i32,
        "Active experts per token (`1..=16`)." top_k: i32,
        "Batch token count (`m > 0`)." m: i32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for native `MXFP4_G32` MoE expert and GptOss router kernels.
    Mxfp4Kernels
);

impl Mxfp4Kernels<'_> {
    /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert fused Gate + Up + Bias + Clamped SwiGLU.
    pub fn moe_mxfp4_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1GateUpParams,
        num_active: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_mxfp4_gate_up_swiglu", num_active, p.inter, hidden, 64)?;
        let num_k_blocks = hidden / 64;
        let sk = if num_k_blocks >= 4 && num_active <= 8 {
            4
        } else if num_k_blocks >= 2 {
            2
        } else {
            1
        };
        let sk_idx = HotKernel::moe_dn_sk_idx(sk).unwrap_or(0);
        let wg_tiles = 16 / sk;
        let strides = (
            ((2 * p.inter) as u64) * (hidden as u64) / 8,
            ((2 * p.inter) as u64) * ((hidden / 32) as u64),
        );
        let mut params = finalize_moe_m1_gu(
            p,
            num_active,
            strides,
            (num_k_blocks, 0),
            (true, false, None),
        );
        params.expert_bias_stride = (2 * p.inter) as u64;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4GateUpSwiglu { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(params.total_tiles, wg_tiles) as u32), &params, signal, wait
        )
    }

    /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert Down-Projection + Bias + Residual.
    pub fn moe_mxfp4_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1DownAccumParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_mxfp4_down_accum", p.num_active, p.hidden, p.inter, 64)?;
        let num_k_blocks = p.inter / 64;
        let sk = if num_k_blocks >= 4 {
            4
        } else if num_k_blocks >= 2 {
            2
        } else {
            1
        };
        let sk_idx = HotKernel::moe_dn_sk_idx(sk).unwrap_or(0);
        let (wg_tiles, num_n_tiles) = (if sk <= 2 { 2 } else { 1 }, p.hidden / 16);
        let strides = (
            (p.hidden as u64) * (p.inter as u64) / 8,
            (p.hidden as u64) * ((p.inter / 32) as u64),
        );
        let params = finalize_moe_m1_dn(p, strides, (num_k_blocks, 0), (true, false));
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4DownAccum { sk_idx },
            1d((wg_tiles * 4 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32), &params, signal, wait
        )
    }

    /// Launch grouped multi-token `MXFP4_G32` fused Gate + Up + Bias + Clamped SwiGLU via XMX DPAS.
    pub fn moe_mxfp4_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeGroupedGateUpParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_mxfp4_gate_up_swiglu_grouped",
            p.num_groups,
            p.group_stride,
            p.inter,
            p.hidden,
            64,
        )?;
        let wgs_per_group = ceil_div(p.inter / 16, 16);
        let strides = (
            ((2 * p.inter) as u64) * (p.hidden as u64) / 8,
            ((2 * p.inter) as u64) * ((p.hidden / 32) as u64),
        );
        let mut params = finalize_moe_grp_gu(
            p,
            strides,
            (wgs_per_group, 0),
            (p.hidden / 64, 0),
            (true, false, None),
        );
        params.expert_bias_stride = (2 * p.inter) as u64;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4GateUpSwigluGrouped,
            1d(16, (p.num_groups * wgs_per_group) as u32), &params, signal, wait
        )
    }

    /// Launch grouped multi-token `MXFP4_G32` down-projection Stage 1 via XMX DPAS.
    pub fn moe_mxfp4_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeGroupedDownStage1Params,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_mxfp4_down_grouped_stage1",
            p.num_groups,
            p.group_stride,
            p.hidden,
            p.inter,
            64,
        )?;
        let wgs_per_group = ceil_div(p.hidden / 16, 16);
        let strides = (
            (p.hidden as u64) * (p.inter as u64) / 8,
            (p.hidden as u64) * ((p.inter / 32) as u64),
        );
        let params = finalize_moe_grp_dn(
            p,
            strides,
            (wgs_per_group, 0),
            (p.inter / 64, 0),
            (true, false),
        );
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4DownGroupedStage1,
            1d(16, (p.num_groups * wgs_per_group) as u32), &params, signal, wait
        )
    }

    /// Launch complete 2-stage grouped multi-token `MXFP4_G32` down-projection + FP32 reduction.
    pub fn moe_mxfp4_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0 && s2.top_k > 0,
            "moe_mxfp4_down_grouped_accum invalid dims: m={}, top_k={}",
            s2.m,
            s2.top_k
        );
        self.moe_mxfp4_down_grouped_stage1(sink, s1, None, wait)?;
        sink.append_barrier()?;
        MoeKernels::new(self.0).moe_w4a16_down_reduce_stage2(sink, s2, signal, &[])
    }

    /// Launch GptOss router GEMV + bias + top-K + softmax-over-top-K (`num_experts <= 64`, `top_k <= 16`).
    pub fn gpt_oss_router_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GptOssRouterArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && (1..=64).contains(&p.num_experts)
                && (1..=16).contains(&p.top_k)
                && p.top_k <= p.num_experts
                && p.hidden > 0
                && (p.hidden % 32) == 0,
            "gpt_oss_router_topk invalid dims: m={}, num_experts={}, top_k={}, hidden={}",
            p.m,
            p.num_experts,
            p.top_k,
            p.hidden
        );
        let tk_b = bytes_2d_i32(p.m, p.top_k, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GptOssRouterTopk, 1d(32, p.m as u32),
            [
                r_ptr: (p.x, bytes_2d_i32(p.m, p.hidden, 2)), i32: p.hidden, i32: p.num_experts,
                r_ptr: p.router_w, i32: p.hidden / 32, r_opt: p.router_bias, i32: p.top_k,
                w_ptr: (p.out_ids, tk_b), w_ptr: (p.out_wts, tk_b),
            ],
            signal, wait
        )
    }

    /// Launch single-token (`M = 1`) non-gated `MXFP4_G32` active-expert Up-Projection + clamped squared-ReLU.
    pub fn moe_mxfp4_up_relu2<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1GateUpParams,
        num_active: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_mxfp4_up_relu2", num_active, p.inter, hidden, 64)?;
        let num_k_blocks = hidden / 64;
        let sk = if num_k_blocks >= 4 {
            4
        } else if num_k_blocks >= 2 {
            2
        } else {
            1
        };
        let (sk_idx, wg_tiles) = (HotKernel::moe_dn_sk_idx(sk).unwrap_or(0), 16 / sk);
        let strides = (
            (p.inter as u64) * (hidden as u64) / 8,
            (p.inter as u64) * ((hidden / 32) as u64),
        );
        let mut params = finalize_moe_m1_gu(
            p,
            num_active,
            strides,
            (num_k_blocks, 0),
            (true, true, None),
        );
        params.act_p1 = 0.0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4UpRelu2 { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(params.total_tiles, wg_tiles) as u32), &params, signal, wait
        )
    }

    /// Launch grouped multi-token non-gated `MXFP4_G32` Up-Projection + clamped squared-ReLU via XMX DPAS.
    pub fn moe_mxfp4_up_relu2_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeGroupedGateUpParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_mxfp4_up_relu2_grouped",
            p.num_groups,
            p.group_stride,
            p.inter,
            p.hidden,
            64,
        )?;
        let wgs_per_group = ceil_div(p.inter / 16, 16);
        let strides = (
            (p.inter as u64) * (p.hidden as u64) / 8,
            (p.inter as u64) * ((p.hidden / 32) as u64),
        );
        let mut params = finalize_moe_grp_gu(
            p,
            strides,
            (wgs_per_group, 0),
            (p.hidden / 64, 0),
            (true, true, None),
        );
        params.act_p1 = 0.0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeMxfp4UpRelu2Grouped,
            1d(16, (p.num_groups * wgs_per_group) as u32), &params, signal, wait
        )
    }
}
