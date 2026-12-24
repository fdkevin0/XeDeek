//! Native lossless `MXFP4_G32` (`4.25 bpp`) MoE expert and GptOss router kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::moe_ops::{MoeDownReduceArgs, MoeKernels};
use crate::ops_common::{ceil_div, check_moe_dims, check_moe_grouped_dims};
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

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
        let (wg_tiles, num_tiles) = (16 / sk, p.inter / 16);
        let total_tiles = num_active * num_tiles;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64) * (hidden as u64) / 8;
        params.expert_sc_stride = ((2 * p.inter) as u64) * ((hidden / 32) as u64);
        params.expert_bias_stride = (2 * p.inter) as u64;
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = num_k_blocks;
        params.padded_k_groups = 0;
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4GateUpSwiglu { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let mut params = *p;
        params.experts_global_scales = 0;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * ((p.inter / 32) as u64);
        params.num_k_groups = num_k_blocks;
        params.padded_k_groups = 0;
        params.num_n_tiles = num_n_tiles;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4DownAccum { sk_idx },
            1d((wg_tiles * 4 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let mut params = *p;
        params.experts_global_scales = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64) * (p.hidden as u64) / 8;
        params.expert_sc_stride = ((2 * p.inter) as u64) * ((p.hidden / 32) as u64);
        params.expert_bias_stride = (2 * p.inter) as u64;
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_tiles = num_tiles;
        params.num_k_groups = p.hidden / 64;
        params.padded_k_groups = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4GateUpSwigluGrouped,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let num_n_tiles = p.hidden / 16;
        let wgs_per_group = ceil_div(num_n_tiles, 16);
        let mut params = *p;
        params.experts_global_scales = 0;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * ((p.inter / 32) as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_n_tiles = num_n_tiles;
        params.num_k_groups = p.inter / 64;
        params.padded_k_groups = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4DownGroupedStage1,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GptOssRouterTopk, 1d(32, p.m as u32),
            [
                ptr: p.x, i32: p.hidden, i32: p.num_experts, ptr: p.router_w, i32: p.hidden / 32,
                opt: p.router_bias, i32: p.top_k, ptr: p.out_ids, ptr: p.out_wts,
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
        let sk_idx = HotKernel::moe_dn_sk_idx(sk).unwrap_or(0);
        let (wg_tiles, num_tiles) = (16 / sk, p.inter / 16);
        let total_tiles = num_active * num_tiles;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = (p.inter as u64) * (hidden as u64) / 8;
        params.expert_sc_stride = (p.inter as u64) * ((hidden / 32) as u64);
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = num_k_blocks;
        params.padded_k_groups = 0;
        params.act_p1 = 0.0;
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4UpRelu2 { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = (p.inter as u64) * (p.hidden as u64) / 8;
        params.expert_sc_stride = (p.inter as u64) * ((p.hidden / 32) as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_tiles = num_tiles;
        params.num_k_groups = p.hidden / 64;
        params.padded_k_groups = 0;
        params.act_p1 = 0.0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeMxfp4UpRelu2Grouped,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }
}
