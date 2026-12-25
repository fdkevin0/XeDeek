//! Native lossless `NVFP4_G16` (`4.50 bpp`) dense linear and MoE expert kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::moe_ops::{MoeDownReduceArgs, MoeKernels};
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, wg_tiles_slm, SplitKPolicy,
};
use crate::pack::pod_abi::{
    MoeDownSconvResParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams, Nvfp4DpasPrefillParams,
};
use crate::{define_kernel_facade, dispatch_kernel, ensure_l0_arg};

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
        let params = Nvfp4DpasPrefillParams {
            x,
            qweight,
            scales,
            residual_add: residual_add.unwrap_or(0),
            y,
            m,
            n,
            k,
            num_n_tiles,
            num_k_blocks,
            global_scale,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Nvfp4DpasPrefill,
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(m, 8) as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch active-expert `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
    pub fn moe_nvfp4_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1GateUpParams,
        dims: (i32, i32),
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (num_active, hidden) = dims;
        check_moe_dims("moe_nvfp4_gate_up_swiglu", num_active, p.inter, hidden, 64)?;
        let num_kb = hidden / 64;
        let sk = SplitKPolicy::moe_gu_nvfp4(num_kb, split_k);
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = if sk == 1 { 32 } else { 16 / sk };
        let (num_tiles, total_tiles) = (p.inter / 16, num_active * (p.inter / 16));
        let mut params = *p;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64) * (hidden as u64) / 8;
        params.expert_sc_stride = ((2 * p.inter) as u64) * ((hidden / 16) as u64);
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = num_kb;
        params.padded_k_groups = 0;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        params.pad = 0;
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
        p: &MoeM1DownAccumParams,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_nvfp4_down_accum", p.num_active, p.hidden, p.inter, 64)?;
        let (num_kb, sk, sk_idx, wg_tiles, num_n_tiles) =
            nvfp4_down_geometry(p.hidden, p.inter, split_k);
        let mut params = *p;
        params.experts_bias = 0;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * ((p.inter / 16) as u64);
        params.num_k_groups = num_kb;
        params.padded_k_groups = 0;
        params.num_n_tiles = num_n_tiles;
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
        p: &MoeDownSconvResParams,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_nvfp4_down_sconv_res",
            p.num_active,
            p.hidden,
            p.inter,
            64,
        )?;
        let (num_kb, sk, sk_idx, wg_tiles, num_n_tiles) =
            nvfp4_down_geometry(p.hidden, p.inter, split_k);
        let mut params = *p;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * ((p.inter / 16) as u64);
        params.num_k_groups = num_kb;
        params.num_n_tiles = num_n_tiles;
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
        p: &MoeGroupedGateUpParams,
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
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let mut params = *p;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64) * (p.hidden as u64) / 8;
        params.expert_sc_stride = ((2 * p.inter) as u64) * ((p.hidden / 16) as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_tiles = num_tiles;
        params.num_k_groups = p.hidden / 64;
        params.padded_k_groups = 0;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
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
        p: &MoeGroupedDownStage1Params,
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
        let mut params = *p;
        params.experts_bias = 0;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * ((p.inter / 16) as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_n_tiles = num_n_tiles;
        params.num_k_groups = p.inter / 64;
        params.padded_k_groups = 0;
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
        s1: &MoeGroupedDownStage1Params,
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
