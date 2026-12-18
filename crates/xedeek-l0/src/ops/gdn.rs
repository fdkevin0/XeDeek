//! Gated DeltaNet (GDN) Conv1d+SiLU, recurrent step, and state-copy launchers.

use crate::attn_ops::AttnGateType;
use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_gqa_dims, check_grid_u32, resolve_gate};
use crate::{define_args, define_kernel_facade, ensure_l0_arg, launch_hot};

define_args! {
    /// Typed arguments for [`GdnKernels::gdn_conv1d_silu`].
    pub struct GdnConv1dArgs {
        "Input QKV buffer `[m, channels]` FP16." qkv_in: u64,
        "Depthwise conv1d weights `[channels, 4]` FP16." conv_w: u64,
        "Optional conv1d bias `[channels]` FP16." conv_bias: Option<u64>,
        "4-slot conv1d ring state `[4, channels]` FP16." conv_state: u64,
        "Output QKV buffer `[m, channels]` FP16." qkv_out: u64,
        "Token count (`m > 0`)." m: i32,
        "Channel count (`>= 64`, `% 64 == 0`)." channels: i32,
        "Immediate ring write slot index." ring_pos_imm: i32,
        "Optional device-side ring position override." ring_pos_dev: Option<u64>,
    }

    /// Fused `a/b` FP16 projection inputs for [`GdnKernels::gdn_ab_conv1d_silu_fused`].
    pub struct GdnAbProjArgs {
        "Input hidden states `[m, hidden]` FP16." x: u64,
        "`a` projection weights `[num_v_heads, hidden]` FP16." wa: u64,
        "`b` projection weights `[num_v_heads, hidden]` FP16." wb: u64,
        "Output `a` buffer `[m, num_v_heads]` FP16." out_a: u64,
        "Output `b` buffer `[m, num_v_heads]` FP16." out_b: u64,
        "Number of value heads (`> 0`)." num_v_heads: i32,
        "Hidden dimension (`> 0`, `% 32 == 0`)." hidden: i32,
    }

    /// Typed arguments for [`GdnKernels::gdn_recurrent_step`] and ping-pong variants.
    pub struct GdnRecurrentArgs {
        "Post-conv1d QKV buffer." qkv_conv: u64,
        "Optional output gate tensor `z`." z: Option<u64>,
        "`a` projection output." a: u64,
        "`b` projection output." b: u64,
        "`A_log` parameter vector." a_log: u64,
        "`dt_bias` parameter vector." dt_bias: u64,
        "Per-head RMSNorm weight." norm_w: u64,
        "Recurrent state buffer (current state for ping-pong)." rec_state: u64,
        "Output hidden states `[m, num_v_heads * 128]` FP16." out: u64,
        "Token count (`1..=8`)." m: i32,
        "Key head count." num_k_heads: i32,
        "Value head count." num_v_heads: i32,
        "RMSNorm epsilon." eps: f32,
        "Query scale (`1 / sqrt(128)`)." q_scale: f32,
        "Output gate activation type." gate_type: AttnGateType,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for Gated DeltaNet (GDN) kernels.
    GdnKernels
);

#[inline]
const fn gdn_dims(p: &GdnRecurrentArgs) -> (i32, u64, u64) {
    (
        p.num_v_heads / p.num_k_heads,
        (p.num_k_heads as u64) * 128,
        (p.num_v_heads as u64) * 128,
    )
}

impl GdnKernels<'_> {
    /// Launch causal depthwise conv1d (`k=4`) + SiLU + 4-slot ring state update.
    pub fn gdn_conv1d_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnConv1dArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.channels >= 64 && (p.channels % 64) == 0,
            "gdn_conv1d_silu requires m>0, channels>=64 && %64==0 (got m={}, channels={})",
            p.m,
            p.channels
        );
        let (has_bias, num_chunks) = (p.conv_bias.is_some(), p.channels / 64);
        launch_hot!(
            self.0, sink, HotKernel::GdnConv1dSilu { has_bias },
            1d(16, ceil_div(num_chunks, 16) as u32),
            [
                i32: num_chunks, i32: p.channels, opt: p.ring_pos_dev, i32: p.ring_pos_imm,
                ptr: p.conv_w, if has_bias => { opt: p.conv_bias },
                ptr: p.conv_state, i32: p.m, ptr: p.qkv_in, ptr: p.qkv_out,
            ],
            signal, wait
        )
    }

    /// Launch heterogeneous WG-fused GDN `a/b` FP16 projection + causal depthwise `conv1d` (`m in {1..4}`).
    pub fn gdn_ab_conv1d_silu_fused<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        ab: &GdnAbProjArgs,
        c: &GdnConv1dArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&c.m)
                && ab.num_v_heads > 0
                && ab.hidden > 0
                && (ab.hidden % 32) == 0
                && c.channels >= 64
                && (c.channels % 64) == 0,
            "gdn_ab_conv1d_silu_fused invalid dims: m={}, nv={}, hidden={}, channels={}",
            c.m,
            ab.num_v_heads,
            ab.hidden,
            c.channels
        );
        let (has_bias, num_chunks) = (c.conv_bias.is_some(), c.channels / 64);
        let conv_wgs = ceil_div(num_chunks, 16);
        launch_hot!(
            self.0, sink, HotKernel::GdnAbConv1dSiluFused { m_idx: (c.m - 1) as usize, has_bias },
            1d(16, (ab.num_v_heads + conv_wgs) as u32),
            [
                i32: ab.num_v_heads, i32: ab.hidden, ptr: ab.wa, ptr: ab.wb, ptr: ab.x,
                ptr: ab.out_a, ptr: ab.out_b, i32: num_chunks, i32: c.channels,
                opt: c.ring_pos_dev, i32: c.ring_pos_imm, ptr: c.conv_w,
                if has_bias => { opt: c.conv_bias }, ptr: c.conv_state, ptr: c.qkv_in, ptr: c.qkv_out,
            ],
            signal, wait
        )
    }

    /// Launch Gated DeltaNet recurrent step + per-V-head gated RMSNorm (`1 <= m <= 8`, `head_dim == 128`).
    pub fn gdn_recurrent_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=8).contains(&p.m),
            "gdn_recurrent_step invalid m={}",
            p.m
        );
        check_gqa_dims("gdn_recurrent_step", p.m, p.num_v_heads, p.num_k_heads)?;
        let (has_gate, gate_idx) = resolve_gate(p.z, p.gate_type);
        let (kv_ratio, q_dim, v_dim) = gdn_dims(p);
        if p.m == 1 {
            launch_hot!(
                self.0, sink, HotKernel::GdnRecurrentM1 { gate_idx },
                2d((16, 1), (1, p.num_v_heads as u32)),
                [
                    i32: kv_ratio, ptr: p.qkv_conv, u64: q_dim, f32: p.eps, f32: p.q_scale,
                    ptr: p.a, ptr: p.b, ptr: p.a_log, ptr: p.dt_bias, u64: 2 * q_dim,
                    ptr: p.rec_state, ptr: p.norm_w, if has_gate => { opt: p.z }, ptr: p.out,
                ],
                signal, wait
            )
        } else {
            launch_hot!(
                self.0, sink, HotKernel::GdnRecurrentBatched { gate_idx },
                2d((32, 1), (1, p.num_v_heads as u32)),
                [
                    i32: p.m, i32: kv_ratio, ptr: p.qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim,
                    f32: p.eps, f32: p.q_scale, ptr: p.a, i32: p.num_v_heads, ptr: p.b, ptr: p.a_log,
                    ptr: p.dt_bias, ptr: p.rec_state, ptr: p.norm_w,
                    if has_gate => { opt: p.z, u64: v_dim }, ptr: p.out,
                ],
                signal, wait
            )
        }
    }

    /// Launch fused `M=2` zero-copy ping-pong GDN recurrent step (`p.rec_state` -> `S_1`, `rec_spec` -> `S_2`).
    pub fn gdn_recurrent_m2_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentArgs,
        rec_spec: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gdn_recurrent_m2_pingpong", 1, p.num_v_heads, p.num_k_heads)?;
        let (has_gate, gate_idx) = resolve_gate(p.z, p.gate_type);
        let (kv_ratio, q_dim, v_dim) = gdn_dims(p);
        launch_hot!(
            self.0, sink, HotKernel::GdnRecurrentM2PingPong { gate_idx },
            2d((32, 1), (1, p.num_v_heads as u32)),
            [
                i32: kv_ratio, ptr: p.qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim, f32: p.eps,
                f32: p.q_scale, ptr: p.a_log, ptr: p.dt_bias, ptr: p.a, ptr: p.b, i32: p.num_v_heads,
                u64: 2 * q_dim, ptr: p.rec_state, ptr: rec_spec, ptr: p.norm_w, u64: v_dim,
                if has_gate => { opt: p.z }, ptr: p.out,
            ],
            signal, wait
        )
    }

    /// Launch out-of-place batched `M=2..8` ping-pong GDN recurrent step (`p.rec_state` -> `rec_spec`).
    pub fn gdn_recurrent_batched_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentArgs,
        rec_spec: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (2..=8).contains(&p.m),
            "gdn_recurrent_batched_pingpong invalid m={}",
            p.m
        );
        check_gqa_dims(
            "gdn_recurrent_batched_pingpong",
            p.m,
            p.num_v_heads,
            p.num_k_heads,
        )?;
        let (has_gate, gate_idx) = resolve_gate(p.z, p.gate_type);
        let (kv_ratio, q_dim, v_dim) = gdn_dims(p);
        launch_hot!(
            self.0, sink, HotKernel::GdnRecurrentBatchedPingPong { gate_idx },
            2d((32, 1), (1, p.num_v_heads as u32)),
            [
                i32: kv_ratio, i32: p.m, ptr: p.qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim,
                f32: p.eps, f32: p.q_scale, ptr: p.a, i32: p.num_v_heads, ptr: p.b, ptr: p.a_log,
                ptr: p.dt_bias, ptr: p.rec_state, ptr: rec_spec, ptr: p.norm_w,
                if has_gate => { opt: p.z, u64: v_dim, ptr: p.out },
                if !has_gate => { ptr: p.out, u64: v_dim },
            ],
            signal, wait
        )
    }

    /// Launch 256B vectorized GDN state snapshot/restore (`launch_gdn_state_copy`).
    #[expect(
        clippy::too_many_arguments,
        reason = "compact 7-param state copy kernel"
    )]
    pub fn gdn_state_copy<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        src_conv: Option<u64>,
        src_rec: Option<u64>,
        dst_conv: Option<u64>,
        dst_rec: Option<u64>,
        channels: i32,
        num_v_heads: i32,
        head_dim: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let conv_chunks = if src_conv.is_some() && dst_conv.is_some() {
            (4u64 * (channels as u64) * 2) / 256
        } else {
            0
        };
        let rec_chunks = if src_rec.is_some() && dst_rec.is_some() {
            ((num_v_heads as u64) * (head_dim as u64) * (head_dim as u64) * 4) / 256
        } else {
            0
        };
        let total_chunks = conv_chunks + rec_chunks;
        if total_chunks == 0 {
            return Ok(());
        }
        let num_wgs = check_grid_u32("gdn_state_copy", total_chunks.div_ceil(32))?;
        launch_hot!(
            self.0, sink, HotKernel::GdnStateCopy, 1d(32, num_wgs),
            [u64: total_chunks, u64: conv_chunks, opt: src_conv, opt: dst_conv, opt: src_rec, opt: dst_rec],
            signal, wait
        )
    }
}
