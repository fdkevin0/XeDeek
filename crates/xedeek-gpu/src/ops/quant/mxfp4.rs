//! Native lossless `MXFP4_G32` (`4.25 bpp`) MoE expert and GptOss router kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::quant_common::{delegate_quant_moe, MoeDownReduceArgs};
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
    delegate_quant_moe! {
        /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert fused Gate + Up + Bias + Clamped SwiGLU.
        m1_gu_nosk moe_mxfp4_gate_up_swiglu (Mxfp4G32, false);
        /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert Down-Projection + Bias + Residual.
        m1_dn_nosk moe_mxfp4_down_accum (Mxfp4G32);
        /// Launch grouped multi-token `MXFP4_G32` fused Gate + Up + Bias + Clamped SwiGLU via XMX DPAS.
        grp_gu moe_mxfp4_gate_up_swiglu_grouped (Mxfp4G32, false);
        /// Launch grouped multi-token `MXFP4_G32` down-projection Stage 1 via XMX DPAS.
        grp_dn_s1 moe_mxfp4_down_grouped_stage1 (Mxfp4G32);
        /// Launch complete 2-stage grouped multi-token `MXFP4_G32` down-projection + FP32 reduction.
        grp_dn_accum moe_mxfp4_down_grouped_accum (Mxfp4G32);
        /// Launch single-token (`M = 1`) non-gated `MXFP4_G32` active-expert Up-Projection + clamped squared-ReLU.
        m1_gu_nosk moe_mxfp4_up_relu2 (Mxfp4G32, true);
        /// Launch grouped multi-token non-gated `MXFP4_G32` Up-Projection + clamped squared-ReLU via XMX DPAS.
        grp_gu moe_mxfp4_up_relu2_grouped (Mxfp4G32, true);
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
}
