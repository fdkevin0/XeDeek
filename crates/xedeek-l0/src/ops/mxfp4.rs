//! Native lossless `MXFP4_G32` (`4.25 bpp`) MoE expert and GptOss router kernel launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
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
    ///
    /// Requires `num_active > 0`, `inter > 0` (`inter % 16 == 0`), `hidden > 0` (`hidden % 64 == 0`).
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
        if num_active <= 0 || inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_mxfp4_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
            )));
        }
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

        let wg_tiles = match sk {
            1 => 16,
            2 => 8,
            _ => 4,
        };
        let local = (wg_tiles * sk) as u32;
        let num_tiles = inter / 16;
        let total_tiles = num_active * num_tiles;
        let num_wgs = ((total_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = ((2 * inter) as u64) * (hidden as u64) / 8;
        let expert_sc_stride = ((2 * inter) as u64) * ((hidden / 32) as u64);
        let expert_bias_stride = (2 * inter) as u64;

        // Capture order from launch_moe_mxfp4_gate_up_swiglu_impl:
        // [0] total_tiles, [1] num_tiles, [2] active_expert_ids, [3] num_k_blocks,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc, [7] expert_sc_stride (u64),
        // [8] x, [9] experts_bias, [10] expert_bias_stride (u64), [11] alpha, [12] limit,
        // [13] out_mid, [14] inter
        let args = LaunchArgs::new()
            .scalar_i32(total_tiles)
            .scalar_i32(num_tiles)
            .device_addr(active_expert_ids)
            .scalar_i32(num_k_blocks)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(x)
            .device_addr(experts_bias.unwrap_or(0))
            .scalar_u64(expert_bias_stride)
            .scalar_f32(alpha)
            .scalar_f32(limit)
            .device_addr(out_mid)
            .scalar_i32(inter);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M = 1`) `MXFP4_G32` active-expert Down-Projection + Per-Expert Bias
    /// + Weighted Reduction + Optional Residual Add.
    ///
    /// Requires `num_active > 0`, `hidden > 0` (`hidden % 16 == 0`), `inter > 0` (`inter % 64 == 0`).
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
        if num_active <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_mxfp4_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
            )));
        }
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

        let threads_per_tile = 4 * sk;
        let wg_tiles = if sk <= 2 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * ((inter / 32) as u64);

        // Capture order from launch_moe_mxfp4_down_accum_impl:
        // [0] num_k_blocks, [1] num_n_tiles, [2] num_active, [3] active_expert_ids,
        // [4] active_expert_weights, [5] x_mid, [6] inter, [7] experts_qw,
        // [8] expert_qw_stride (u64), [9] experts_sc, [10] expert_sc_stride (u64),
        // [11] experts_bias, [12] hidden, [13] residual_add, [14] y
        let args = LaunchArgs::new()
            .scalar_i32(num_k_blocks)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_active)
            .device_addr(active_expert_ids)
            .device_addr(active_expert_weights)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(experts_bias.unwrap_or(0))
            .scalar_i32(hidden)
            .device_addr(residual_add.unwrap_or(0))
            .device_addr(y);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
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
        if num_groups <= 0
            || group_stride <= 0
            || inter <= 0
            || (inter % 16) != 0
            || hidden <= 0
            || (hidden % 64) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_mxfp4_gate_up_swiglu_grouped invalid dims: num_groups={num_groups}, group_stride={group_stride}, inter={inter}, hidden={hidden}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeMxfp4GateUpSwigluGrouped),
            KernelUnit::Mxfp4,
            || "launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE".to_owned(),
        )?;

        const LOCAL: i32 = 16;
        let num_tiles = inter / 16;
        let wgs_per_group = (num_tiles + LOCAL - 1) / LOCAL;
        let num_wgs = (num_groups * wgs_per_group) as u32;
        let num_k_blocks = hidden / 64;
        let expert_qw_stride = ((2 * inter) as u64) * (hidden as u64) / 8;
        let expert_sc_stride = ((2 * inter) as u64) * ((hidden / 32) as u64);
        let expert_bias_stride = (2 * inter) as u64;

        // Capture order from launch_moe_mxfp4_gate_up_swiglu_grouped_xmx:
        // [0] wgs_per_group, [1] group_slots, [2] group_tok_cnt, [3] num_tiles,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc, [7] expert_sc_stride (u64),
        // [8] num_k_blocks, [9] group_tok_ids, [10] group_stride, [11] group_pair_ids,
        // [12] experts_bias, [13] expert_bias_stride (u64), [14] hidden, [15] x,
        // [16] alpha, [17] limit, [18] out_mid, [19] inter
        let args = LaunchArgs::new()
            .scalar_i32(wgs_per_group)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(num_tiles)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .scalar_i32(num_k_blocks)
            .device_addr(group_tok_ids)
            .scalar_i32(group_stride)
            .device_addr(group_pair_ids)
            .device_addr(experts_bias.unwrap_or(0))
            .scalar_u64(expert_bias_stride)
            .scalar_i32(hidden)
            .device_addr(x)
            .scalar_f32(alpha)
            .scalar_f32(limit)
            .device_addr(out_mid)
            .scalar_i32(inter);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1(num_wgs),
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
        if num_groups <= 0
            || group_stride <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 64) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_mxfp4_down_grouped_stage1 invalid dims: num_groups={num_groups}, group_stride={group_stride}, hidden={hidden}, inter={inter}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeMxfp4DownGroupedStage1),
            KernelUnit::Mxfp4,
            || "launch_moe_mxfp4_down_grouped_xmx_stage1E".to_owned(),
        )?;

        const LOCAL: i32 = 16;
        let num_n_tiles = hidden / 16;
        let wgs_per_group = (num_n_tiles + LOCAL - 1) / LOCAL;
        let num_wgs = (num_groups * wgs_per_group) as u32;
        let num_k_blocks = inter / 64;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * ((inter / 32) as u64);

        // Capture order from launch_moe_mxfp4_down_grouped_xmx_stage1:
        // [0] wgs_per_group, [1] group_slots, [2] group_tok_cnt, [3] num_n_tiles,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc, [7] expert_sc_stride (u64),
        // [8] num_k_blocks, [9] group_pair_ids, [10] group_stride, [11] group_tok_wts,
        // [12] experts_bias, [13] hidden, [14] inter, [15] x_mid, [16] pair_out_half
        let args = LaunchArgs::new()
            .scalar_i32(wgs_per_group)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(num_n_tiles)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .scalar_i32(num_k_blocks)
            .device_addr(group_pair_ids)
            .scalar_i32(group_stride)
            .device_addr(group_tok_wts)
            .device_addr(experts_bias.unwrap_or(0))
            .scalar_i32(hidden)
            .scalar_i32(inter)
            .device_addr(x_mid)
            .device_addr(pair_out_half);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1(num_wgs),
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
        if m <= 0 || top_k <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_mxfp4_down_grouped_accum invalid dims: m={m}, top_k={top_k}"
            )));
        }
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

        let use_vec64 = (hidden % 64) == 0;
        let red_k = self.0.hot_or_find(
            Some(HotKernel::MoeW4a16DownReduceStage2 { vec64: use_vec64 }),
            KernelUnit::MoeW4a16,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_w4a16_down_reduce_stage2ERN")
                    && if use_vec64 {
                        !k.name().ends_with("0_")
                    } else {
                        k.name().ends_with("0_")
                    }
            },
        )?;
        let (vec_w, local_w) = if use_vec64 { (64, 8) } else { (16, 16) };
        let num_vec_tiles = hidden / vec_w;
        let red_wgs = ((num_vec_tiles + local_w - 1) / local_w) as u32;
        let args2 = LaunchArgs::new()
            .scalar_i32(num_vec_tiles)
            .device_addr(tok_hot_cnt)
            .device_addr(tok_hot_pair_ids)
            .scalar_i32(top_k)
            .device_addr(pair_out_half)
            .scalar_i32(hidden)
            .device_addr(residual_add.unwrap_or(0))
            .device_addr(y);
        sink.launch_kernel(
            red_k,
            GroupSize::new(local_w as u32, 1, 1),
            GroupCount::new(red_wgs, m as u32, 1),
            &args2,
            signal,
            &[],
        )
    }

    /// Launch GptOss router GEMV + bias + top-K + softmax-over-top-K (`num_experts <= 64`,
    /// `top_k <= 16`, `hidden % 32 == 0`).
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
        if m <= 0
            || num_experts <= 0
            || num_experts > 64
            || top_k <= 0
            || top_k > 16
            || top_k > num_experts
            || hidden <= 0
            || (hidden % 32) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gpt_oss_router_topk invalid dims: m={m}, num_experts={num_experts}, top_k={top_k}, hidden={hidden}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GptOssRouterTopk),
            KernelUnit::Mxfp4,
            || "launch_gpt_oss_router_topkE".to_owned(),
        )?;
        let num_c32 = hidden / 32;

        // Capture order from launch_gpt_oss_router_topk:
        // [0] x, [1] hidden, [2] num_experts, [3] router_w, [4] num_c32,
        // [5] router_bias, [6] top_k, [7] out_ids, [8] out_wts
        let args = LaunchArgs::new()
            .device_addr(x)
            .scalar_i32(hidden)
            .scalar_i32(num_experts)
            .device_addr(router_w)
            .scalar_i32(num_c32)
            .device_addr(router_bias.unwrap_or(0))
            .scalar_i32(top_k)
            .device_addr(out_ids)
            .device_addr(out_wts);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(32),
            GroupCount::d1(m as u32),
            &args,
            signal,
            wait,
        )
    }
}
