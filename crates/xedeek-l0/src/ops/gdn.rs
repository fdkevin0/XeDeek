//! Gated DeltaNet (GDN) Conv1d+SiLU, recurrent step, and state-copy launchers.

use crate::attn_ops::AttnGateType;
use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_gqa_dims, check_grid_u32, resolve_gate};
use crate::pack::pod_abi::{
    GdnAbConv1dSiluParams, GdnChunkedPrefillParams, GdnRecurrentBatchedParams,
    GdnRestoreReplay36lParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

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
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for Gated DeltaNet (GDN) kernels.
    GdnKernels
);

#[inline]
fn gdn_dims(name: &str, m: i32, v_heads: i32, k_heads: i32) -> L0Result<(i32, u64, u64)> {
    check_gqa_dims(name, m, v_heads, k_heads)?;
    Ok((
        v_heads / k_heads,
        (k_heads as u64) * 128,
        (v_heads as u64) * 128,
    ))
}

#[inline]
fn finalize_recurrent_params(
    p: &GdnRecurrentBatchedParams,
    rec_dst: u64,
    m: i32,
    has_gate: bool,
    kv_ratio: i32,
    q_dim: u64,
    v_dim: u64,
) -> GdnRecurrentBatchedParams {
    let mut params = *p;
    if !has_gate {
        params.z = 0;
    }
    params.rec_dst = rec_dst;
    params.q_dim = q_dim;
    params.v_dim = v_dim;
    params.qkv_stride = 2 * q_dim + v_dim;
    params.kv_ratio = kv_ratio;
    params.m = m;
    params.pad = 0;
    params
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnConv1dSilu { has_bias },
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
        p: &GdnAbConv1dSiluParams,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&m)
                && p.num_v_heads > 0
                && p.hidden > 0
                && (p.hidden % 32) == 0
                && p.channels >= 64
                && (p.channels % 64) == 0,
            "gdn_ab_conv1d_silu_fused invalid dims: m={m}, nv={}, hidden={}, channels={}",
            p.num_v_heads,
            p.hidden,
            p.channels
        );
        let (has_bias, num_chunks) = (p.conv_bias != 0, p.channels / 64);
        let conv_wgs = ceil_div(num_chunks, 16);
        let mut params = *p;
        params.num_chunks = num_chunks;
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnAbConv1dSiluFused { m_idx: (m - 1) as usize, has_bias },
            1d(16, (p.num_v_heads + conv_wgs) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch Gated DeltaNet recurrent step + per-V-head gated RMSNorm (`1 <= m <= 8`, `head_dim == 128`).
    pub fn gdn_recurrent_step<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentBatchedParams,
        num_k_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=8).contains(&p.m),
            "gdn_recurrent_step invalid m={}",
            p.m
        );
        let (kv_ratio, q_dim, v_dim) =
            gdn_dims("gdn_recurrent_step", p.m, p.num_v_heads, num_k_heads)?;
        let (has_gate, gate_idx) = resolve_gate((p.z != 0).then_some(p.z), gate_type);
        let params = finalize_recurrent_params(p, p.rec_src, p.m, has_gate, kv_ratio, q_dim, v_dim);
        let (key, local_x) = if p.m == 1 {
            (HotKernel::GdnRecurrentM1 { gate_idx }, 16u32)
        } else {
            (HotKernel::GdnRecurrentBatched { gate_idx }, 32u32)
        };
        dispatch_kernel!(
            self.0, sink, hot: key,
            2d((local_x, 1), (1, p.num_v_heads as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch fused `M=2` zero-copy ping-pong GDN recurrent step (`p.rec_src` -> `S_1`, `p.rec_dst` -> `S_2`).
    pub fn gdn_recurrent_m2_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentBatchedParams,
        num_k_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (kv_ratio, q_dim, v_dim) =
            gdn_dims("gdn_recurrent_m2_pingpong", 1, p.num_v_heads, num_k_heads)?;
        let (has_gate, gate_idx) = resolve_gate((p.z != 0).then_some(p.z), gate_type);
        let params = finalize_recurrent_params(p, p.rec_dst, 2, has_gate, kv_ratio, q_dim, v_dim);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnRecurrentM2PingPong { gate_idx },
            2d((32, 1), (1, p.num_v_heads as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch out-of-place batched `M=2..8` ping-pong GDN recurrent step (`p.rec_src` -> `p.rec_dst`).
    pub fn gdn_recurrent_batched_pingpong<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRecurrentBatchedParams,
        num_k_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (2..=8).contains(&p.m),
            "gdn_recurrent_batched_pingpong invalid m={}",
            p.m
        );
        let (kv_ratio, q_dim, v_dim) = gdn_dims(
            "gdn_recurrent_batched_pingpong",
            p.m,
            p.num_v_heads,
            num_k_heads,
        )?;
        let (has_gate, gate_idx) = resolve_gate((p.z != 0).then_some(p.z), gate_type);
        let params = finalize_recurrent_params(p, p.rec_dst, p.m, has_gate, kv_ratio, q_dim, v_dim);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnRecurrentBatchedPingPong { gate_idx },
            2d((32, 1), (1, p.num_v_heads as u32)),
            [pod: &params.to_le_bytes()],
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnStateCopy, 1d(32, num_wgs),
            [u64: total_chunks, u64: conv_chunks, opt: src_conv, opt: dst_conv, opt: src_rec, opt: dst_rec],
            signal, wait
        )
    }

    /// Single-launch 36-layer GDN snapshot restore + `n_valid` replay (`n_valid in 0..=8`).
    pub fn gdn_restore_and_replay_36l<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnRestoreReplay36lParams,
        num_layers: i32,
        num_k_heads: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (kv_ratio, q_dim, v_dim) = gdn_dims(
            "gdn_restore_and_replay_36l",
            num_layers,
            p.num_v_heads,
            num_k_heads,
        )?;
        let channels = 2 * q_dim + v_dim;
        ensure_l0_arg!(
            (0..=8).contains(&p.n_valid)
                && (p.n_valid == 0 || (p.replay_max_m >= p.n_valid && p.pos_start >= 0
                    && p.pos_start.checked_add(p.n_valid - 1).is_some()))
                && channels <= i32::MAX as u64 / num_layers as u64,
            "gdn_restore_and_replay_36l invalid: n_valid={}, replay_max_m={}, pos={}, layers={num_layers}, channels={channels}",
            p.n_valid,
            p.replay_max_m,
            p.pos_start
        );
        if p.n_valid == 0 {
            return self.gdn_state_copy(
                sink,
                Some(p.conv_snap),
                Some(p.rec_snap),
                Some(p.conv_base),
                Some(p.rec_base),
                num_layers * (channels as i32),
                num_layers * p.num_v_heads,
                128,
                signal,
                wait,
            );
        }
        let mut slot_src = [-1i32; 4];
        for tok in (p.n_valid - 4).max(0)..p.n_valid {
            slot_src[((p.pos_start + tok) & 3) as usize] = tok;
        }
        let mut params = *p;
        params.channels = channels;
        params.q_dim = q_dim;
        params.kv_ratio = kv_ratio;
        params.num_conv_chunks = (channels / 64) as i32;
        params.slot_src0 = slot_src[0];
        params.slot_src1 = slot_src[1];
        params.slot_src2 = slot_src[2];
        params.slot_src3 = slot_src[3];
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnRestoreAndReplay36l,
            2d((16, 1), (1, (num_layers * p.num_v_heads) as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Chunked WY-form Gated DeltaNet prefill (`m > 8`, `head_dim == 128`).
    pub fn gdn_chunked_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GdnChunkedPrefillParams,
        num_k_heads: i32,
        gate_type: AttnGateType,
    ) -> L0Result<()> {
        let (kv_ratio, q_dim, v_dim) =
            gdn_dims("gdn_chunked_prefill", p.m, p.num_v_heads, num_k_heads)?;
        let (has_gate, gate_idx) = resolve_gate((p.z != 0).then_some(p.z), gate_type);
        let total_heads = (p.m as u64) * (p.num_v_heads as u64);
        let mut params = *p;
        if !has_gate {
            params.z = 0;
        }
        params.q_dim = q_dim;
        params.v_dim = v_dim;
        params.qkv_stride = 2 * q_dim + v_dim;
        params.total_heads = total_heads;
        params.kv_ratio = kv_ratio;
        params.pad = 0;
        let pod = params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnChunkedPrefillStageA { gate_idx },
            2d((32, 1), (1, (p.num_v_heads * 2) as u32)),
            [pod: &pod]
        )?;
        let num_wgs = check_grid_u32("gdn_chunked_prefill", total_heads.div_ceil(16))?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GdnChunkedPrefillStageB { gate_idx },
            1d(16, num_wgs),
            [pod: &pod]
        )
    }

    /// Dispatch fused GDN `a` and `b` FP16 projections across `[m, hidden] -> [m, num_v_heads]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring device ABI operands"
    )]
    pub fn gdn_ab_proj_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        wa: u64,
        wb: u64,
        out_a: u64,
        out_b: u64,
        num_v_heads: i32,
        hidden: i32,
        m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_v_heads > 0 && hidden > 0 && (hidden % 32) == 0 && m > 0,
            "gdn_ab_proj_f16 invalid dims: nv={num_v_heads}, hidden={hidden}, m={m}"
        );
        let k_local = if (hidden % 1280) == 0 { 40 } else { 16 };
        let mut off = 0i32;
        while off < m {
            let cm = (m - off).min(8);
            dispatch_kernel!(
                self.0, sink,
                hot: HotKernel::GdnAbProjF16 { cm_idx: (cm - 1) as usize, k40: k_local == 40 },
                2d((k_local as u32, 1), (1, num_v_heads as u32)),
                [i32: hidden, ptr: wa, ptr: wb,
                 if k_local == 40 => { i32: hidden / 32 },
                 ptr: x + (off as u64) * (hidden as u64) * 2,
                 if cm > 1 => { i32: num_v_heads },
                 ptr: out_a + (off as u64) * (num_v_heads as u64) * 2,
                 ptr: out_b + (off as u64) * (num_v_heads as u64) * 2]
            )?;
            off += cm;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdn_requires_a_whole_number_of_value_heads_per_key() {
        assert_eq!(gdn_dims("replay", 36, 8, 2).unwrap(), (4, 256, 1024));
        assert!(gdn_dims("replay", 36, 8, 0).is_err());
        assert!(gdn_dims("replay", 36, 8, 3).is_err());
    }
}
