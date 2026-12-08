//! Native lossless `MXFP4_G32` (`4.25 bpp`) MoE expert and GptOss router kernel launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::moe_ops::MoeKernels;
use crate::unit::KernelUnit;

/// Zero-cost borrowed facade for native `MXFP4_G32` MoE expert and GptOss router kernels.
#[derive(Clone, Copy)]
pub struct Mxfp4Kernels<'a>(&'a KernelCatalog);

impl<'a> Mxfp4Kernels<'a> {
    /// Borrow the `MXFP4_G32` kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert fused Gate + Up + Bias + Clamped SwiGLU.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_mxfp4_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_bias: Option<u64>,
        active_expert_ids: u64,
        out_mid: u64,
        num_active: i32,
        inter: i32,
        hidden: i32,
        alpha: f32,
        limit: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_active > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 64) == 0,
            "moe_mxfp4_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
        );
        let num_k_blocks = hidden / 64;
        let sk = if num_k_blocks >= 4 && num_active <= 8 {
            4
        } else if num_k_blocks >= 2 {
            2
        } else {
            1
        };
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeMxfp4GateUpSwiglu { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Mxfp4, || {
            format!("launch_moe_mxfp4_gate_up_swiglu_implILi{sk}EE")
        })?;
        let (wg_tiles, num_tiles) = (16 / sk, inter / 16);
        let total_tiles = num_active * num_tiles;
        let args = launch_args![
            i32: total_tiles, i32: num_tiles, ptr: active_expert_ids, i32: num_k_blocks,
            ptr: experts_qw, u64: ((2 * inter) as u64) * (hidden as u64) / 8,
            ptr: experts_sc, u64: ((2 * inter) as u64) * ((hidden / 32) as u64),
            ptr: x, opt: experts_bias, u64: (2 * inter) as u64, f32: alpha, f32: limit,
            ptr: out_mid, i32: inter,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ((total_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert Down-Projection + Bias + Residual.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_mxfp4_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_bias: Option<u64>,
        active_expert_ids: u64,
        active_expert_weights: u64,
        y: u64,
        num_active: i32,
        hidden: i32,
        inter: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
            "moe_mxfp4_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        );
        let num_k_blocks = inter / 64;
        let sk = if num_k_blocks >= 4 {
            4
        } else if num_k_blocks >= 2 {
            2
        } else {
            1
        };
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeMxfp4DownAccum { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Mxfp4, || {
            format!("launch_moe_mxfp4_down_accum_implILi{sk}EE")
        })?;
        let (wg_tiles, num_n_tiles) = (if sk <= 2 { 2 } else { 1 }, hidden / 16);
        let args = launch_args![
            i32: num_k_blocks, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
            ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
            u64: (hidden as u64) * (inter as u64) / 8, ptr: experts_sc,
            u64: (hidden as u64) * ((inter / 32) as u64), opt: experts_bias, i32: hidden,
            opt: residual_add, ptr: y,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * 4 * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch grouped multi-token `MXFP4_G32` fused Gate + Up + Bias + Clamped SwiGLU via XMX DPAS.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_mxfp4_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_bias: Option<u64>,
        group_slots: u64,
        group_tok_cnt: u64,
        group_tok_ids: u64,
        group_pair_ids: u64,
        out_mid: u64,
        num_groups: i32,
        group_stride: i32,
        inter: i32,
        hidden: i32,
        alpha: f32,
        limit: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_groups > 0 && group_stride > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 64) == 0,
            "moe_mxfp4_gate_up_swiglu_grouped invalid dims: num_groups={num_groups}, group_stride={group_stride}, inter={inter}, hidden={hidden}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeMxfp4GateUpSwigluGrouped),
            KernelUnit::Mxfp4,
            || "launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE".to_owned(),
        )?;
        let num_tiles = inter / 16;
        let wgs_per_group = (num_tiles + 15) / 16;
        let args = launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_tiles,
            ptr: experts_qw, u64: ((2 * inter) as u64) * (hidden as u64) / 8,
            ptr: experts_sc, u64: ((2 * inter) as u64) * ((hidden / 32) as u64),
            i32: hidden / 64, ptr: group_tok_ids, i32: group_stride, ptr: group_pair_ids,
            opt: experts_bias, u64: (2 * inter) as u64, i32: hidden, ptr: x,
            f32: alpha, f32: limit, ptr: out_mid, i32: inter,
        ];
        sink.launch_1d(
            kernel,
            16,
            (num_groups * wgs_per_group) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch grouped multi-token `MXFP4_G32` down-projection Stage 1 via XMX DPAS.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_mxfp4_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_bias: Option<u64>,
        group_slots: u64,
        group_tok_cnt: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        pair_out_half: u64,
        num_groups: i32,
        group_stride: i32,
        hidden: i32,
        inter: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_groups > 0 && group_stride > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
            "moe_mxfp4_down_grouped_stage1 invalid dims: num_groups={num_groups}, group_stride={group_stride}, hidden={hidden}, inter={inter}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeMxfp4DownGroupedStage1),
            KernelUnit::Mxfp4,
            || "launch_moe_mxfp4_down_grouped_xmx_stage1E".to_owned(),
        )?;
        let num_n_tiles = hidden / 16;
        let wgs_per_group = (num_n_tiles + 15) / 16;
        let args = launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_n_tiles,
            ptr: experts_qw, u64: (hidden as u64) * (inter as u64) / 8,
            ptr: experts_sc, u64: (hidden as u64) * ((inter / 32) as u64),
            i32: inter / 64, ptr: group_pair_ids, i32: group_stride, ptr: group_tok_wts,
            opt: experts_bias, i32: hidden, i32: inter, ptr: x_mid, ptr: pair_out_half,
        ];
        sink.launch_1d(
            kernel,
            16,
            (num_groups * wgs_per_group) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch complete 2-stage grouped multi-token `MXFP4_G32` down-projection + deterministic
    /// FP32 reduction into `y[m, hidden]` (reusing `MoeW4a16DownReduceStage2`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_mxfp4_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_bias: Option<u64>,
        group_slots: u64,
        group_tok_cnt: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        pair_out_half: u64,
        y: u64,
        m: i32,
        top_k: i32,
        num_groups: i32,
        group_stride: i32,
        hidden: i32,
        inter: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && top_k > 0,
            "moe_mxfp4_down_grouped_accum invalid dims: m={m}, top_k={top_k}"
        );
        self.moe_mxfp4_down_grouped_stage1(
            sink,
            x_mid,
            experts_qw,
            experts_sc,
            experts_bias,
            group_slots,
            group_tok_cnt,
            group_pair_ids,
            group_tok_wts,
            pair_out_half,
            num_groups,
            group_stride,
            hidden,
            inter,
            None,
            wait,
        )?;
        MoeKernels::new(self.0).moe_w4a16_down_reduce_stage2(
            sink,
            pair_out_half,
            tok_hot_cnt,
            tok_hot_pair_ids,
            y,
            m,
            top_k,
            hidden,
            residual_add,
            signal,
            &[],
        )
    }

    /// Launch GptOss router GEMV + bias + top-K + softmax-over-top-K (`num_experts <= 64`, `top_k <= 16`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn gpt_oss_router_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        router_w: u64,
        router_bias: Option<u64>,
        out_ids: u64,
        out_wts: u64,
        num_experts: i32,
        hidden: i32,
        top_k: i32,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && (1..=64).contains(&num_experts) && (1..=16).contains(&top_k) && top_k <= num_experts && hidden > 0 && (hidden % 32) == 0,
            "gpt_oss_router_topk invalid dims: m={m}, num_experts={num_experts}, top_k={top_k}, hidden={hidden}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GptOssRouterTopk),
            KernelUnit::Mxfp4,
            || "launch_gpt_oss_router_topkE".to_owned(),
        )?;
        let args = launch_args![
            ptr: x, i32: hidden, i32: num_experts, ptr: router_w, i32: hidden / 32,
            opt: router_bias, i32: top_k, ptr: out_ids, ptr: out_wts,
        ];
        sink.launch_1d(kernel, 32, m as u32, &args, signal, wait)
    }
}
