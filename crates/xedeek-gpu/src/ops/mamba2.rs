//! Mamba-2 selective state-space (SSD) strided conv1d+SiLU, recurrent/prefill scan,
//! and gated group-wise RMSNorm kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_grid_u32};
use crate::pack::pod_abi::{
    Mamba2Conv1dParams, Mamba2GatedGroupRmsNormParams, Mamba2SsdScanParams,
};
use crate::{define_kernel_facade, dispatch_pod, ensure_l0_arg};

define_kernel_facade!(
    /// Zero-cost borrowed facade for Mamba-2 SSD kernels (`esimd_mamba2.cpp`).
    Mamba2Kernels
);

impl Mamba2Kernels<'_> {
    /// Launch strided Mamba-2 causal depthwise conv1d (`k=4`) + optional bias + SiLU + 4-slot ring update.
    pub fn mamba2_conv1d_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Mamba2Conv1dParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.conv_dim >= 64
                && (p.conv_dim % 64) == 0
                && p.in_offset >= 0
                && p.in_stride >= p.in_offset + p.conv_dim,
            "mamba2_conv1d_silu invalid dims: m={}, conv_dim={}, in_stride={}, in_offset={}",
            p.m,
            p.conv_dim,
            p.in_stride,
            p.in_offset
        );
        let num_chunks = p.conv_dim / 64;
        let params = Mamba2Conv1dParams { num_chunks, ..*p };
        let wgs = check_grid_u32("mamba2_conv1d_silu", ceil_div(num_chunks, 16) as u64)?;
        dispatch_pod!(self.0, sink, hot: HotKernel::Mamba2Conv1dSilu, 1d(16, wgs), &params, signal, wait)
    }

    /// Launch register-resident Mamba-2 SSD scan (`ssm_state_size == 128`, `M == 1` and `M > 1`).
    pub fn mamba2_ssd_scan<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Mamba2SsdScanParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.n_heads > 0
                && p.head_dim > 0
                && (p.head_dim % 16) == 0
                && p.ssm_state_size == 128
                && p.n_groups > 0
                && (p.n_heads % p.n_groups) == 0
                && p.dt_offset >= 0
                && p.in_stride >= p.dt_offset + p.n_heads,
            "mamba2_ssd_scan invalid dims: m={}, n_heads={}, head_dim={}, d_state={}, n_groups={}",
            p.m,
            p.n_heads,
            p.head_dim,
            p.ssm_state_size,
            p.n_groups
        );
        let d_inner = (p.n_heads as u64) * (p.head_dim as u64);
        let wgs = check_grid_u32("mamba2_ssd_scan", d_inner.div_ceil(16))?;
        dispatch_pod!(self.0, sink, hot: HotKernel::Mamba2SsdScan, 1d(16, wgs), p, signal, wait)
    }

    /// Launch Mamba-2 `norm_before_gate = false` gated group-wise RMSNorm.
    pub fn mamba2_gated_group_rmsnorm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Mamba2GatedGroupRmsNormParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.d_inner >= 64
                && (p.d_inner % 64) == 0
                && p.n_groups > 0
                && (p.d_inner % p.n_groups) == 0
                && ((p.d_inner / p.n_groups) % 16) == 0
                && p.z_stride >= p.d_inner
                && p.eps.is_finite()
                && p.eps >= 0.0,
            "mamba2_gated_group_rmsnorm invalid dims: m={}, d_inner={}, n_groups={}, z_stride={}",
            p.m,
            p.d_inner,
            p.n_groups,
            p.z_stride
        );
        let wgs = check_grid_u32(
            "mamba2_gated_group_rmsnorm",
            (p.m as u64) * (p.n_groups as u64),
        )?;
        dispatch_pod!(self.0, sink, hot: HotKernel::Mamba2GatedGroupRmsNorm, 1d(16, wgs), p, signal, wait)
    }
}
