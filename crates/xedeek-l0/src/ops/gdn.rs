//! Gated DeltaNet (GDN) Conv1d+SiLU, recurrent step, and state-copy launchers.

use crate::attn_ops::AttnGateType;
use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

#[inline]
fn resolve_gdn_gate(z: Option<u64>, gate_type: AttnGateType) -> (bool, u32, usize) {
    let has_gate = z.is_some() && gate_type != AttnGateType::None;
    let eff = if has_gate {
        gate_type
    } else {
        AttnGateType::None
    } as u32;
    (has_gate, eff, eff as usize)
}

/// Zero-cost borrowed facade for Gated DeltaNet (GDN) kernels.
#[derive(Clone, Copy)]
pub struct GdnKernels<'a>(&'a KernelCatalog);

impl<'a> GdnKernels<'a> {
    /// Borrow the GDN kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch causal depthwise conv1d (`k=4`) + SiLU + 4-slot ring state update.
    pub fn gdn_conv1d_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv_in: u64,
        conv_w: u64,
        conv_bias: Option<u64>,
        conv_state: u64,
        qkv_out: u64,
        m: i32,
        channels: i32,
        ring_pos_imm: i32,
        ring_pos_dev: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && channels >= 64 && (channels % 64) == 0,
            "gdn_conv1d_silu requires m>0, channels>=64 && %64==0 (got m={m}, channels={channels})"
        );
        let has_bias = conv_bias.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnConv1dSilu { has_bias }),
            KernelUnit::GatedDeltanet,
            || format!("launch_gdn_conv1d_silu_implILb{}EE", usize::from(has_bias)),
        )?;
        let num_chunks = channels / 64;
        let args = launch_args![
            i32: num_chunks, i32: channels, opt: ring_pos_dev, i32: ring_pos_imm, ptr: conv_w,
            if has_bias => { opt: conv_bias },
            ptr: conv_state, i32: m, ptr: qkv_in, ptr: qkv_out,
        ];
        sink.launch_1d(
            kernel,
            16,
            ((num_chunks + 15) / 16) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch heterogeneous WG-fused GDN `a/b` FP16 projection + causal depthwise
    /// `conv1d` (`k=4`) + SiLU + 4-slot ring state update (`m in {1..4}`).
    pub fn gdn_ab_conv1d_silu_fused<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        wa: u64,
        wb: u64,
        out_a: u64,
        out_b: u64,
        num_v_heads: i32,
        hidden: i32,
        qkv_in: u64,
        conv_w: u64,
        conv_bias: Option<u64>,
        conv_state: u64,
        qkv_out: u64,
        m: i32,
        channels: i32,
        ring_pos_imm: i32,
        ring_pos_dev: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&m)
                && num_v_heads > 0
                && hidden > 0
                && (hidden % 32) == 0
                && channels >= 64
                && (channels % 64) == 0,
            "gdn_ab_conv1d_silu_fused invalid dims: m={m}, nv={num_v_heads}, hidden={hidden}, channels={channels}"
        );
        let has_bias = conv_bias.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnAbConv1dSiluFused {
                m_idx: (m - 1) as usize,
                has_bias,
            }),
            KernelUnit::GatedDeltanet,
            || {
                format!(
                    "launch_gdn_ab_conv1d_silu_fused_implILi{m}ELb{}EE",
                    usize::from(has_bias)
                )
            },
        )?;
        let num_chunks = channels / 64;
        let conv_wgs = (num_chunks + 15) / 16;
        let args = launch_args![
            i32: num_v_heads, i32: hidden, ptr: wa, ptr: wb, ptr: x, ptr: out_a, ptr: out_b,
            i32: num_chunks, i32: channels, opt: ring_pos_dev, i32: ring_pos_imm, ptr: conv_w,
            if has_bias => { opt: conv_bias },
            ptr: conv_state, ptr: qkv_in, ptr: qkv_out,
        ];
        sink.launch_1d(
            kernel,
            16,
            (num_v_heads + conv_wgs) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch Gated DeltaNet recurrent step + per-V-head gated RMSNorm (`1 <= m <= 8`, `head_dim == 128`).
    pub fn gdn_recurrent_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv_conv: u64,
        z: Option<u64>,
        a: u64,
        b: u64,
        a_log: u64,
        dt_bias: u64,
        norm_w: u64,
        rec_state: u64,
        out: u64,
        m: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        eps: f32,
        q_scale: f32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=8).contains(&m)
                && num_k_heads > 0
                && num_v_heads > 0
                && (num_v_heads % num_k_heads) == 0,
            "gdn_recurrent_step invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gdn_gate(z, gate_type);
        let hot = (gate_idx < 3).then_some(if m == 1 {
            HotKernel::GdnRecurrentM1 { gate_idx }
        } else {
            HotKernel::GdnRecurrentBatched { gate_idx }
        });
        let kernel = self
            .0
            .hot_or_find_esimd(hot, KernelUnit::GatedDeltanet, || {
                let fn_name = if m == 1 {
                    "launch_gdn_recurrent_m1"
                } else {
                    "launch_gdn_recurrent_batched"
                };
                format!(
                    "{fn_name}ILNS_12AttnGateTypeE{eff_gate}ELb{}EE",
                    usize::from(has_gate)
                )
            })?;
        let (kv_ratio, q_dim, v_dim) = (
            num_v_heads / num_k_heads,
            (num_k_heads as u64) * 128,
            (num_v_heads as u64) * 128,
        );
        let args = if m == 1 {
            launch_args![
                i32: kv_ratio, ptr: qkv_conv, u64: q_dim, f32: eps, f32: q_scale,
                ptr: a, ptr: b, ptr: a_log, ptr: dt_bias, u64: 2 * q_dim,
                ptr: rec_state, ptr: norm_w, if has_gate => { opt: z }, ptr: out,
            ]
        } else {
            launch_args![
                i32: m, i32: kv_ratio, ptr: qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim,
                f32: eps, f32: q_scale, ptr: a, i32: num_v_heads, ptr: b, ptr: a_log,
                ptr: dt_bias, ptr: rec_state, ptr: norm_w,
                if has_gate => { opt: z, u64: v_dim }, ptr: out,
            ]
        };
        sink.launch_2d(
            kernel,
            (16, 1),
            (1, num_v_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch fused `M=2` zero-copy ping-pong GDN recurrent step (`rec_cur` -> `S_1`, `rec_spec` -> `S_2`).
    pub fn gdn_recurrent_m2_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv_conv: u64,
        z: Option<u64>,
        a: u64,
        b: u64,
        a_log: u64,
        dt_bias: u64,
        norm_w: u64,
        rec_cur: u64,
        rec_spec: u64,
        out: u64,
        num_k_heads: i32,
        num_v_heads: i32,
        eps: f32,
        q_scale: f32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads) == 0,
            "gdn_recurrent_m2_pingpong invalid dims: nk={num_k_heads}, nv={num_v_heads}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gdn_gate(z, gate_type);
        let kernel = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::GdnRecurrentM2PingPong { gate_idx }),
            KernelUnit::GatedDeltanet,
            || {
                format!(
                    "launch_gdn_recurrent_m2_pingpongILNS_12AttnGateTypeE{eff_gate}ELb{}EE",
                    usize::from(has_gate)
                )
            },
        )?;
        let (kv_ratio, q_dim, v_dim) = (
            num_v_heads / num_k_heads,
            (num_k_heads as u64) * 128,
            (num_v_heads as u64) * 128,
        );
        let args = launch_args![
            i32: kv_ratio, ptr: qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim, f32: eps, f32: q_scale,
            ptr: a_log, ptr: dt_bias, ptr: a, ptr: b, i32: num_v_heads, u64: 2 * q_dim,
            ptr: rec_cur, ptr: rec_spec, ptr: norm_w, u64: v_dim,
            if has_gate => { opt: z }, ptr: out,
        ];
        sink.launch_2d(
            kernel,
            (32, 1),
            (1, num_v_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch out-of-place batched `M=2..8` ping-pong GDN recurrent step: reads `S_0` from
    /// `rec_cur` (leaving `rec_cur` untouched for rollback) and writes `S_m` to `rec_spec`.
    pub fn gdn_recurrent_batched_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv_conv: u64,
        z: Option<u64>,
        a: u64,
        b: u64,
        a_log: u64,
        dt_bias: u64,
        norm_w: u64,
        rec_cur: u64,
        rec_spec: u64,
        out: u64,
        m: i32,
        num_k_heads: i32,
        num_v_heads: i32,
        eps: f32,
        q_scale: f32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (2..=8).contains(&m) && num_k_heads > 0 && num_v_heads > 0 && (num_v_heads % num_k_heads) == 0,
            "gdn_recurrent_batched_pingpong invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gdn_gate(z, gate_type);
        let kernel = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::GdnRecurrentBatchedPingPong { gate_idx }),
            KernelUnit::GatedDeltanet,
            || {
                format!(
                    "launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE{eff_gate}ELb{}EE",
                    usize::from(has_gate)
                )
            },
        )?;
        let (kv_ratio, q_dim, v_dim) = (
            num_v_heads / num_k_heads,
            (num_k_heads as u64) * 128,
            (num_v_heads as u64) * 128,
        );
        let args = launch_args![
            i32: kv_ratio, i32: m, ptr: qkv_conv, u64: 2 * q_dim + v_dim, u64: q_dim,
            f32: eps, f32: q_scale, ptr: a, i32: num_v_heads, ptr: b, ptr: a_log,
            ptr: dt_bias, ptr: rec_cur, ptr: rec_spec, ptr: norm_w,
            if has_gate => { opt: z, u64: v_dim, ptr: out },
            if !has_gate => { ptr: out, u64: v_dim },
        ];
        sink.launch_2d(
            kernel,
            (16, 1),
            (1, num_v_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch 256B vectorized GDN state snapshot/restore (`launch_gdn_state_copy`).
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
        let conv_chunks = match (src_conv, dst_conv) {
            (Some(_), Some(_)) => (4u64 * (channels as u64) * 2) / 256,
            _ => 0,
        };
        let rec_chunks = match (src_rec, dst_rec) {
            (Some(_), Some(_)) => {
                ((num_v_heads as u64) * (head_dim as u64) * (head_dim as u64) * 4) / 256
            }
            _ => 0,
        };
        let total_chunks = conv_chunks + rec_chunks;
        if total_chunks == 0 {
            return Ok(());
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnStateCopy),
            KernelUnit::GatedDeltanet,
            || "launch_gdn_state_copy".to_owned(),
        )?;
        let num_wgs = u32::try_from(total_chunks.div_ceil(32))
            .map_err(|_| L0Error::InvalidArgument("gdn_state_copy grid overflow".into()))?;
        let args = launch_args![
            u64: total_chunks, u64: conv_chunks, opt: src_conv, opt: dst_conv, opt: src_rec, opt: dst_rec,
        ];
        sink.launch_1d(kernel, 32, num_wgs, &args, signal, wait)
    }
}
