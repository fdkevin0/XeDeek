//! Native lossless `NVFP4_G16` (`4.50 bpp`) dense linear and MoE expert kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_moe_dims, SplitKPolicy};
use crate::pack::pod_abi::{
    MoeDownSconvResParams, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams, Nvfp4DpasPrefillParams,
};
use crate::quant_common::{
    check_linear_dims, delegate_quant_moe, linear_slm_grid, MoeDownReduceArgs, QuantKind,
};
use crate::{define_kernel_facade, dispatch_kernel, dispatch_pod};

define_kernel_facade!(
    /// Zero-cost borrowed facade for native `NVFP4_G16` dense linear and MoE expert kernels.
    Nvfp4Kernels
);

impl Nvfp4Kernels<'_> {
    delegate_quant_moe! {
        /// Launch active-expert `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
        m1_gu moe_nvfp4_gate_up_swiglu (Nvfp4G16);
        /// Launch active-expert `NVFP4_G16` non-gated Up + (clamped) squared-ReLU (`M = 1`).
        m1_up moe_nvfp4_up_relu2 (Nvfp4G16);
        /// Launch active-expert `NVFP4_G16` down-projection with routing-weight weighted SLM reduction (`M = 1`).
        m1_dn moe_nvfp4_down_accum (Nvfp4G16, false);
        /// Launch grouped multi-token `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
        grp_gu moe_nvfp4_gate_up_swiglu_grouped (Nvfp4G16, false);
        /// Launch grouped multi-token `NVFP4_G16` non-gated Up + (clamped) squared-ReLU via XMX DPAS.
        grp_gu moe_nvfp4_up_relu2_grouped (Nvfp4G16, true);
        /// Launch grouped multi-token `NVFP4_G16` down-projection Stage 1 via XMX DPAS.
        grp_dn_s1 moe_nvfp4_down_grouped_stage1 (Nvfp4G16);
        /// Launch complete 2-stage grouped multi-token `NVFP4_G16` down-projection + FP32 reduction.
        grp_dn_accum moe_nvfp4_down_grouped_accum (Nvfp4G16);
    }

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
        check_linear_dims("NVFP4_G16", m, n, k, QuantKind::Nvfp4G16.k_align())?;
        let (num_n_tiles, num_k_blocks) = (n / 16, k / 64);
        let (xb, yb) = (bytes_2d_i32(m, k, 2), bytes_2d_i32(m, n, 2));
        if m == 1 {
            let (sk_idx, lx, gx) =
                linear_slm_grid(SplitKPolicy::linear_nvfp4(n, k, 16), true, num_n_tiles);
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Nvfp4GemvSlm { sk_idx }, 1d(lx, gx),
                [i32: num_k_blocks, i32: num_n_tiles, r_ptr: (x, xb), r_ptr: qweight, r_ptr: scales,
                 f32: global_scale, r_opt: (residual_add, yb), w_ptr: (y, yb)],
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
        if m <= 8 {
            let (sk8, lx, gx) =
                linear_slm_grid(SplitKPolicy::linear_nvfp4(n, k, 8), false, num_n_tiles);
            return dispatch_pod!(
                self.0, sink, hot: HotKernel::Nvfp4DpasVerify { m8: m > 4, sk8: sk8 != 0 },
                1d(lx, gx), &params, signal, wait
            );
        }
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Nvfp4DpasPrefill,
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(m, 8) as u32)), &params, signal, wait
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
        let q = QuantKind::Nvfp4G16;
        check_moe_dims(
            "moe_nvfp4_down_sconv_res",
            p.num_active,
            p.hidden,
            p.inter,
            q.k_align(),
        )?;
        let g = q.moe_down_launch(p.hidden, p.inter, split_k, false)?;
        let params = MoeDownSconvResParams {
            expert_qw_stride: g.qw_stride,
            expert_sc_stride: g.sc_stride,
            num_k_groups: g.num_kg,
            num_n_tiles: g.num_n_tiles,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: HotKernel::MoeNvfp4DownSconvRes { sk2: g.sk_high }, 1d(g.local_x, g.groups_x), &params, signal, wait)
    }
}
