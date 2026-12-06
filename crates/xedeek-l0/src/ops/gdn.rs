//! Gated DeltaNet (GDN) Conv1d+SiLU, recurrent step, and state-copy launchers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::attn_ops::AttnGateType;
use crate::catalog::{ComputeSink, KernelCatalog};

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
        if m <= 0 || channels < 64 || (channels % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gdn_conv1d_silu requires m>0, channels>=64 && %64==0 (got m={m}, channels={channels})"
            )));
        }
        let has_bias = conv_bias.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnConv1dSilu { has_bias }),
            KernelUnit::GatedDeltanet,
            || format!("launch_gdn_conv1d_silu_implILb{}EE", usize::from(has_bias)),
        )?;

        let num_chunks = channels / 64;
        const LOCAL: u32 = 16;
        let num_wgs = ((num_chunks + LOCAL as i32 - 1) / LOCAL as i32) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(num_chunks)
            .scalar_i32(channels)
            .device_addr(ring_pos_dev.unwrap_or(0))
            .scalar_i32(ring_pos_imm)
            .device_addr(conv_w);
        if let Some(bias) = conv_bias {
            args = args.device_addr(bias);
        }
        args = args
            .device_addr(conv_state)
            .scalar_i32(m)
            .device_addr(qkv_in)
            .device_addr(qkv_out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL),
            GroupCount::d1(num_wgs),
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
        if !(1..=4).contains(&m)
            || num_v_heads <= 0
            || hidden <= 0
            || (hidden % 32) != 0
            || channels < 64
            || (channels % 64) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gdn_ab_conv1d_silu_fused invalid dims: m={m}, nv={num_v_heads}, hidden={hidden}, channels={channels}"
            )));
        }
        let m_idx = (m - 1) as usize;
        let has_bias = conv_bias.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnAbConv1dSiluFused { m_idx, has_bias }),
            KernelUnit::GatedDeltanet,
            || {
                format!(
                    "launch_gdn_ab_conv1d_silu_fused_implILi{m}ELb{}EE",
                    usize::from(has_bias)
                )
            },
        )?;

        const LOCAL: u32 = 16;
        let num_chunks = channels / 64;
        let conv_wgs = (num_chunks + LOCAL as i32 - 1) / LOCAL as i32;
        let total_wgs = (num_v_heads + conv_wgs) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(num_v_heads)
            .scalar_i32(hidden)
            .device_addr(wa)
            .device_addr(wb)
            .device_addr(x)
            .device_addr(out_a)
            .device_addr(out_b)
            .scalar_i32(num_chunks)
            .scalar_i32(channels)
            .device_addr(ring_pos_dev.unwrap_or(0))
            .scalar_i32(ring_pos_imm)
            .device_addr(conv_w);
        if let Some(bias) = conv_bias {
            args = args.device_addr(bias);
        }
        args = args
            .device_addr(conv_state)
            .device_addr(qkv_in)
            .device_addr(qkv_out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL),
            GroupCount::d1(total_wgs),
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
        if m <= 0
            || m > 8
            || num_k_heads <= 0
            || num_v_heads <= 0
            || (num_v_heads % num_k_heads) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gdn_recurrent_step invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
            )));
        }
        let has_gate = z.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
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
                format!("{fn_name}ILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE")
            })?;

        const HEAD_DIM: usize = 128;
        const THREADS: u32 = 16;
        let kv_ratio = num_v_heads / num_k_heads;
        let q_dim = (num_k_heads as u64) * (HEAD_DIM as u64);

        // SYCL nd_range<2>((num_v_heads, 16), (1, 16)) -> L0 (X=16, Y=num_v_heads)
        let mut args = LaunchArgs::new();
        if m == 1 {
            let k_off_base = q_dim;
            let v_off_base = 2 * q_dim;
            args = args
                .scalar_i32(kv_ratio)
                .device_addr(qkv_conv)
                .scalar_u64(k_off_base)
                .scalar_f32(eps)
                .scalar_f32(q_scale)
                .device_addr(a)
                .device_addr(b)
                .device_addr(a_log)
                .device_addr(dt_bias)
                .scalar_u64(v_off_base)
                .device_addr(rec_state)
                .device_addr(norm_w);
            if has_gate {
                args = args.device_addr(z.unwrap_or(0));
            }
            args = args.device_addr(out);
        } else {
            let v_dim = (num_v_heads as u64) * (HEAD_DIM as u64);
            let qkv_stride = 2 * q_dim + v_dim;
            args = args
                .scalar_i32(m)
                .scalar_i32(kv_ratio)
                .device_addr(qkv_conv)
                .scalar_u64(qkv_stride)
                .scalar_u64(q_dim)
                .scalar_f32(eps)
                .scalar_f32(q_scale)
                .device_addr(a)
                .scalar_i32(num_v_heads)
                .device_addr(b)
                .device_addr(a_log)
                .device_addr(dt_bias)
                .device_addr(rec_state)
                .device_addr(norm_w);
            if has_gate {
                args = args.device_addr(z.unwrap_or(0)).scalar_u64(v_dim);
            }
            args = args.device_addr(out);
        }

        sink.launch_kernel(
            kernel,
            GroupSize::new(THREADS, 1, 1),
            GroupCount::new(1, num_v_heads as u32, 1),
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
        if num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gdn_recurrent_m2_pingpong invalid dims: nk={num_k_heads}, nv={num_v_heads}"
            )));
        }
        let has_gate = z.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot = (gate_idx < 3).then_some(HotKernel::GdnRecurrentM2PingPong { gate_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::GatedDeltanet, || {
            format!("launch_gdn_recurrent_m2_pingpongILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE")
        })?;

        const HEAD_DIM: usize = 128;
        const THREADS: u32 = 32;
        let kv_ratio = num_v_heads / num_k_heads;
        let q_dim = (num_k_heads as u64) * (HEAD_DIM as u64);
        let v_dim = (num_v_heads as u64) * (HEAD_DIM as u64);
        let qkv_stride = 2 * q_dim + v_dim;
        let k_off_base = q_dim;
        let v_off_base = 2 * q_dim;

        let mut args = LaunchArgs::new()
            .scalar_i32(kv_ratio)
            .device_addr(qkv_conv)
            .scalar_u64(qkv_stride)
            .scalar_u64(k_off_base)
            .scalar_f32(eps)
            .scalar_f32(q_scale)
            .device_addr(a_log)
            .device_addr(dt_bias)
            .device_addr(a)
            .device_addr(b)
            .scalar_i32(num_v_heads)
            .scalar_u64(v_off_base)
            .device_addr(rec_cur)
            .device_addr(rec_spec)
            .device_addr(norm_w)
            .scalar_u64(v_dim);
        if has_gate {
            args = args.device_addr(z.unwrap_or(0));
        }
        args = args.device_addr(out);

        sink.launch_kernel(
            kernel,
            GroupSize::new(THREADS, 1, 1),
            GroupCount::new(1, num_v_heads as u32, 1),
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
        if !(2..=8).contains(&m)
            || num_k_heads <= 0
            || num_v_heads <= 0
            || (num_v_heads % num_k_heads) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gdn_recurrent_batched_pingpong invalid dims: m={m}, nk={num_k_heads}, nv={num_v_heads}"
            )));
        }
        let has_gate = z.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot = (gate_idx < 3).then_some(HotKernel::GdnRecurrentBatchedPingPong { gate_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::GatedDeltanet, || {
            format!(
                "launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE"
            )
        })?;

        const HEAD_DIM: usize = 128;
        const THREADS: u32 = 16;
        let kv_ratio = num_v_heads / num_k_heads;
        let q_dim = (num_k_heads as u64) * (HEAD_DIM as u64);
        let v_dim = (num_v_heads as u64) * (HEAD_DIM as u64);
        let qkv_stride = 2 * q_dim + v_dim;

        let mut args = LaunchArgs::new()
            .scalar_i32(kv_ratio)
            .scalar_i32(m)
            .device_addr(qkv_conv)
            .scalar_u64(qkv_stride)
            .scalar_u64(q_dim)
            .scalar_f32(eps)
            .scalar_f32(q_scale)
            .device_addr(a)
            .scalar_i32(num_v_heads)
            .device_addr(b)
            .device_addr(a_log)
            .device_addr(dt_bias)
            .device_addr(rec_cur)
            .device_addr(rec_spec)
            .device_addr(norm_w);
        if has_gate {
            args = args
                .device_addr(z.unwrap_or(0))
                .scalar_u64(v_dim)
                .device_addr(out);
        } else {
            args = args.device_addr(out).scalar_u64(v_dim);
        }

        sink.launch_kernel(
            kernel,
            GroupSize::new(THREADS, 1, 1),
            GroupCount::new(1, num_v_heads as u32, 1),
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
        let conv_bytes = match (src_conv, dst_conv) {
            (Some(_), Some(_)) => 4u64 * (channels as u64) * 2,
            _ => 0,
        };
        let rec_bytes = match (src_rec, dst_rec) {
            (Some(_), Some(_)) => (num_v_heads as u64) * (head_dim as u64) * (head_dim as u64) * 4,
            _ => 0,
        };
        let conv_chunks = conv_bytes / 256;
        let rec_chunks = rec_bytes / 256;
        let total_chunks = conv_chunks + rec_chunks;
        if total_chunks == 0 {
            return Ok(());
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GdnStateCopy),
            KernelUnit::GatedDeltanet,
            || "launch_gdn_state_copy".to_owned(),
        )?;
        const LOCAL: u32 = 32;
        let num_wgs = u32::try_from(total_chunks.div_ceil(u64::from(LOCAL)))
            .map_err(|_| L0Error::InvalidArgument("gdn_state_copy grid overflow".into()))?;
        let args = LaunchArgs::new()
            .scalar_u64(total_chunks)
            .scalar_u64(conv_chunks)
            .device_addr(src_conv.unwrap_or(0))
            .device_addr(dst_conv.unwrap_or(0))
            .device_addr(src_rec.unwrap_or(0))
            .device_addr(dst_rec.unwrap_or(0));
        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }
}
