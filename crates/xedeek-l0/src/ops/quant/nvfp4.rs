//! Native lossless `NVFP4_G16` (`4.50 bpp`) dense linear and MoE expert kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::moe_ops::{MoeDownReduceArgs, MoeGroupBufs, MoeKernels};
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, wg_tiles_slm, SplitKPolicy,
};
use crate::pack::pod_abi::{
    MoeDownSconvResParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`Nvfp4Kernels::moe_nvfp4_gate_up_swiglu`].
    pub struct MoeNvfp4GateUpArgs {
        "Input activations `[hidden]` FP16." x: u64,
        "Packed expert gate+up NVFP4 weights." experts_qw: u64,
        "Expert FP8 block scales." experts_sc: u64,
        "Per-expert global FP32 scales." experts_global_scales: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Output intermediate activations `[num_active, inter]` FP16." out_mid: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter: i32,
        "Hidden width (`> 0`, `% 64 == 0`)." hidden: i32,
        "Optional gate softcap (`0.0` = disabled)." gate_cap: f32,
        "Optional up softcap (`0.0` = disabled)." up_cap: f32,
        "Split-K override (`<= 0` = auto)." split_k: i32,
    }

    /// Typed arguments for [`Nvfp4Kernels::moe_nvfp4_down_accum`].
    pub struct MoeNvfp4DownAccumArgs {
        "Input intermediate activations `[num_active, inter]` FP16." x_mid: u64,
        "Packed expert down NVFP4 weights." experts_qw: u64,
        "Expert FP8 block scales." experts_sc: u64,
        "Per-expert global FP32 scales." experts_global_scales: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Active expert routing weights `[num_active]` FP32." active_expert_weights: u64,
        "Output hidden states `[hidden]` FP16." y: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 64 == 0`)." inter: i32,
        "Optional residual add `[hidden]` FP16." residual_add: Option<u64>,
        "Split-K override (`<= 0` = auto)." split_k: i32,
    }

    /// Typed arguments for [`Nvfp4Kernels::moe_nvfp4_down_sconv_res`].
    pub struct MoeNvfp4DownSconvResArgs {
        "Base down-projection arguments (`y` is `out`, `residual_add` is `res_in`)." down: MoeNvfp4DownAccumArgs,
        "Static 4-tap convolution weights `[4, hidden]` FP16." w_static: u64,
        "4-slot static-conv ring buffer `[4, hidden]` FP16." ring: u64,
        "Immediate ring position." pos_imm: i32,
        "Optional device-side position override." pos_dev: Option<u64>,
    }

    /// Typed arguments for [`Nvfp4Kernels::moe_nvfp4_gate_up_swiglu_grouped`].
    pub struct MoeNvfp4GateUpGroupedArgs {
        "Input activations `[m, hidden]` FP16." x: u64,
        "Packed expert gate+up NVFP4 weights." experts_qw: u64,
        "Expert FP8 block scales." experts_sc: u64,
        "Per-expert global FP32 scales." experts_global_scales: u64,
        "Grouped-batch metadata pointers." groups: MoeGroupBufs,
        "Output intermediate activations FP16." out_mid: u64,
        "Active expert group count (`> 0`)." num_groups: i32,
        "Group token list stride (`> 0`)." group_stride: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter: i32,
        "Hidden width (`> 0`, `% 64 == 0`)." hidden: i32,
        "Optional gate softcap (`0.0` = disabled)." gate_cap: f32,
        "Optional up softcap (`0.0` = disabled)." up_cap: f32,
    }

    /// Typed arguments for [`Nvfp4Kernels::moe_nvfp4_down_grouped_stage1`].
    pub struct MoeNvfp4DownGroupedStage1Args {
        "Input intermediate activations FP16." x_mid: u64,
        "Packed expert down NVFP4 weights." experts_qw: u64,
        "Expert FP8 block scales." experts_sc: u64,
        "Per-expert global FP32 scales." experts_global_scales: u64,
        "Grouped-batch metadata pointers." groups: MoeGroupBufs,
        "Output per-pair partial buffer FP16." pair_out_half: u64,
        "Active expert group count (`> 0`)." num_groups: i32,
        "Group token list stride (`> 0`)." group_stride: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 64 == 0`)." inter: i32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for native `NVFP4_G16` dense linear and MoE expert kernels.
    Nvfp4Kernels
);

impl Nvfp4Kernels<'_> {
    /// Launch unified `NVFP4_G16` linear projection:
    /// `Y[m, n] = (X[m, k] * W_nvfp4^T) * global_scale + residual_add`.
    #[expect(clippy::too_many_arguments, reason = "hot 9-arg linear kernel")]
    pub fn nvfp4_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        global_scale: f32,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n > 0 && (n % 16) == 0 && k > 0 && (k % 64) == 0,
            "NVFP4_G16 requires m>0, n>0 (n%16==0), k>0 (k%64==0); got m={m}, n={n}, k={k}"
        );
        let (num_n_tiles, num_k_blocks) = (n / 16, k / 64);
        if m == 1 {
            let sk = SplitKPolicy::linear_nvfp4(n, k, 16);
            let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
            let wg_tiles = wg_tiles_slm(sk);
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Nvfp4GemvSlm { sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    i32: num_k_blocks, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales,
                    f32: global_scale, opt: residual_add, ptr: y,
                ],
                signal, wait
            );
        }
        if m <= 8 {
            let sk = SplitKPolicy::linear_nvfp4(n, k, 8);
            let sk_idx = HotKernel::q8_linear_sk_idx(sk).unwrap_or(0);
            let wg_tiles = 16 / sk;
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Nvfp4DpasVerify { m_idx: (m - 2) as usize, sk_idx },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    i32: num_k_blocks, i32: num_n_tiles, ptr: scales, ptr: qweight, ptr: x,
                    i32: k, f32: global_scale, opt: residual_add, i32: n, ptr: y,
                ],
                signal, wait
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Nvfp4DpasPrefill,
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(m, 8) as u32)),
            [
                i32: num_n_tiles, i32: m, i32: num_k_blocks, i32: k, ptr: x, ptr: scales,
                ptr: qweight, f32: global_scale, i32: n, opt: residual_add, ptr: y,
            ],
            signal, wait
        )
    }

    /// Launch active-expert `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
    pub fn moe_nvfp4_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeNvfp4GateUpArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_nvfp4_gate_up_swiglu",
            p.num_active,
            p.inter,
            p.hidden,
            64,
        )?;
        let num_kb = p.hidden / 64;
        let sk = SplitKPolicy::moe_gu_nvfp4(num_kb, p.split_k);
        let softcap = p.gate_cap > 0.0 || p.up_cap > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = if sk == 1 { 32 } else { 16 / sk };
        let (num_tiles, total_tiles) = (p.inter / 16, p.num_active * (p.inter / 16));
        let params = MoeM1GateUpParams {
            x: p.x,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: p.experts_global_scales,
            active_expert_ids: p.active_expert_ids,
            out_mid: p.out_mid,
            expert_qw_stride: ((2 * p.inter) as u64) * (p.hidden as u64) / 8,
            expert_sc_stride: ((2 * p.inter) as u64) * ((p.hidden / 16) as u64),
            num_tiles,
            total_tiles,
            num_k_groups: num_kb,
            inter: p.inter,
            act_p0: if softcap { p.gate_cap } else { 0.0 },
            act_p1: if softcap { p.up_cap } else { 0.0 },
            ..Default::default()
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeNvfp4GateUpSwiglu { sk_idx, softcap },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch active-expert `NVFP4_G16` down-projection with routing-weight weighted SLM reduction (`M = 1`).
    pub fn moe_nvfp4_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeNvfp4DownAccumArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_nvfp4_down_accum", p.num_active, p.hidden, p.inter, 64)?;
        let (num_kb, sk, sk_idx, wg_tiles, num_n_tiles) =
            nvfp4_down_geometry(p.hidden, p.inter, p.split_k);
        let params = MoeM1DownAccumParams {
            x_mid: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: p.experts_global_scales,
            active_expert_ids: p.active_expert_ids,
            active_expert_weights: p.active_expert_weights,
            residual_add: p.residual_add.unwrap_or(0),
            y: p.y,
            expert_qw_stride: (p.hidden as u64) * (p.inter as u64) / 8,
            expert_sc_stride: (p.hidden as u64) * ((p.inter / 16) as u64),
            num_k_groups: num_kb,
            num_n_tiles,
            num_active: p.num_active,
            hidden: p.hidden,
            inter: p.inter,
            ..Default::default()
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeNvfp4DownAccum { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch active-expert `NVFP4_G16` down-projection fused with Inkling static 4-tap `sconv` (`M = 1`).
    pub fn moe_nvfp4_down_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: &MoeNvfp4DownSconvResArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let p = &a.down;
        check_moe_dims(
            "moe_nvfp4_down_sconv_res",
            p.num_active,
            p.hidden,
            p.inter,
            64,
        )?;
        let (num_kb, sk, sk_idx, wg_tiles, num_n_tiles) =
            nvfp4_down_geometry(p.hidden, p.inter, p.split_k);
        let params = MoeDownSconvResParams {
            x_mid: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: p.experts_global_scales,
            active_expert_ids: p.active_expert_ids,
            active_expert_weights: p.active_expert_weights,
            w_static: a.w_static,
            ring: a.ring,
            res_in: p.residual_add.unwrap_or(0),
            out: p.y,
            pos_dev: a.pos_dev.unwrap_or(0),
            expert_qw_stride: (p.hidden as u64) * (p.inter as u64) / 8,
            expert_sc_stride: (p.hidden as u64) * ((p.inter / 16) as u64),
            num_k_groups: num_kb,
            num_n_tiles,
            num_active: p.num_active,
            hidden: p.hidden,
            inter: p.inter,
            pos_imm: a.pos_imm,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeNvfp4DownSconvRes { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch grouped multi-token `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
    pub fn moe_nvfp4_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeNvfp4GateUpGroupedArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_nvfp4_gate_up_swiglu_grouped",
            p.num_groups,
            p.group_stride,
            p.inter,
            p.hidden,
            64,
        )?;
        let softcap = p.gate_cap > 0.0 || p.up_cap > 0.0;
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let params = MoeGroupedGateUpParams {
            x: p.x,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: p.experts_global_scales,
            group_slots: p.groups.slots,
            group_tok_cnt: p.groups.tok_cnt,
            group_tok_ids: p.groups.tok_ids,
            group_pair_ids: p.groups.pair_ids,
            out_mid: p.out_mid,
            expert_qw_stride: ((2 * p.inter) as u64) * (p.hidden as u64) / 8,
            expert_sc_stride: ((2 * p.inter) as u64) * ((p.hidden / 16) as u64),
            wgs_per_group,
            m_chunks: 1,
            num_groups: p.num_groups,
            group_stride: p.group_stride,
            num_tiles,
            num_k_groups: p.hidden / 64,
            inter: p.inter,
            hidden: p.hidden,
            act_p0: if softcap { p.gate_cap } else { 0.0 },
            act_p1: if softcap { p.up_cap } else { 0.0 },
            ..Default::default()
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeNvfp4GateUpSwigluGrouped { softcap },
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch grouped multi-token `NVFP4_G16` down-projection Stage 1 via XMX DPAS.
    pub fn moe_nvfp4_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeNvfp4DownGroupedStage1Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_nvfp4_down_grouped_stage1",
            p.num_groups,
            p.group_stride,
            p.hidden,
            p.inter,
            64,
        )?;
        let num_n_tiles = p.hidden / 16;
        let wgs_per_group = ceil_div(num_n_tiles, 16);
        let params = MoeGroupedDownStage1Params {
            x_mid: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: p.experts_global_scales,
            group_slots: p.groups.slots,
            group_tok_cnt: p.groups.tok_cnt,
            group_pair_ids: p.groups.pair_ids,
            group_tok_wts: p.groups.tok_wts,
            pair_out_half: p.pair_out_half,
            expert_qw_stride: (p.hidden as u64) * (p.inter as u64) / 8,
            expert_sc_stride: (p.hidden as u64) * ((p.inter / 16) as u64),
            wgs_per_group,
            m_chunks: 1,
            num_groups: p.num_groups,
            group_stride: p.group_stride,
            num_n_tiles,
            num_k_groups: p.inter / 64,
            hidden: p.hidden,
            inter: p.inter,
            ..Default::default()
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeNvfp4DownGroupedStage1,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch complete 2-stage grouped multi-token `NVFP4_G16` down-projection + FP32 reduction.
    pub fn moe_nvfp4_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeNvfp4DownGroupedStage1Args,
        s2: &MoeDownReduceArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0 && s2.top_k > 0,
            "moe_nvfp4_down_grouped_accum invalid dims: m={}, top_k={}",
            s2.m,
            s2.top_k
        );
        self.moe_nvfp4_down_grouped_stage1(sink, s1, None, wait)?;
        MoeKernels::new(self.0).moe_w4a16_down_reduce_stage2(sink, s2, signal, &[])
    }
}

#[inline]
const fn nvfp4_down_geometry(hidden: i32, inter: i32, split_k: i32) -> (i32, i32, usize, i32, i32) {
    let num_kb = inter / 64;
    let sk = SplitKPolicy::moe(num_kb, split_k, 2, 4);
    let sk_idx = match HotKernel::moe_dn_sk_idx(sk) {
        Some(i) => i,
        None => 0,
    };
    (num_kb, sk, sk_idx, if sk == 1 { 2 } else { 1 }, hidden / 16)
}
