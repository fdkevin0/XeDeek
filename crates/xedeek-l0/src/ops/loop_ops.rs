//! Sliding-window and relative-bias attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) launchers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::catalog::{ComputeSink, KernelCatalog};

/// Sliding-window / relative-bias attention configuration parameters matching C++ `xedeek::InklingAttnParams`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwaAttnParams {
    /// Number of query attention heads.
    pub num_heads: i32,
    /// Number of key/value heads.
    pub num_kv_heads: i32,
    /// Per-head dimension.
    pub head_dim: i32,
    /// Relative position dimension.
    pub d_rel: i32,
    /// Sliding-window attention span in tokens.
    pub swa_window: i32,
    /// Maximum KV cache slots allocated.
    pub max_kv_slots: i32,
    /// Active KV sequence length.
    pub kv_len: i32,
    /// Current token position.
    pub pos: i32,
    /// Query/key soft-clip threshold.
    pub qk_clip: f32,
    /// Relative bias soft-clip threshold.
    pub rel_clip: f32,
    /// Minimum log-scale floor.
    pub log_scale_floor: f32,
    /// Log-scale alpha multiplier.
    pub log_scale_alpha: f32,
    /// Whether this layer uses global attention instead of sliding window.
    pub is_global: bool,
    /// Relative position table extent.
    pub rel_extent: i32,
}

/// Zero-cost borrowed facade for sliding-window attention and looped-depth kernels.
#[derive(Clone, Copy)]
pub struct LoopKernels<'a>(&'a KernelCatalog);

impl<'a> LoopKernels<'a> {
    /// Borrow the sliding-window attention / loop-ops kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }
    /// Launch single-token (`M=1`) sliding-window / relative-bias attention with QK-clip, sinks, and gate.
    pub fn swa_attn_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        v_cache: u64,
        q_clip_scale: Option<u64>,
        rel_logits_proj: Option<u64>,
        rel_clip_scale: Option<u64>,
        sinks: Option<u64>,
        out: u64,
        p: &SwaAttnParams,
        pos_dev: Option<u64>,
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.head_dim != 128
            || p.num_heads <= 0
            || p.num_kv_heads <= 0
            || (p.num_heads % p.num_kv_heads) != 0
            || p.max_kv_slots <= 0
            || (pos_dev.is_none() && p.kv_len < 0)
        {
            return Err(L0Error::InvalidArgument(
                "swa_attn_decode: invalid SwaAttnParams".into(),
            ));
        }
        let is_local = !p.is_global && p.swa_window > 0;
        let win_len = if is_local {
            p.kv_len.min(p.swa_window)
        } else {
            p.kv_len
        };
        let start_t = p.kv_len - win_len;
        let inv_sqrt_d = 1.0f32 / (p.head_dim as f32).sqrt();
        let inv_log_floor = if p.log_scale_floor > 1.0 {
            1.0 / p.log_scale_floor.ln()
        } else {
            0.0
        };
        let mut log_mult = 1.0f32;
        if p.is_global && win_len > 1 && inv_log_floor > 0.0 {
            let ratio = (win_len as f32).ln() * inv_log_floor;
            if ratio > 1.0 {
                log_mult = ratio;
            }
        }
        let attn_scale = inv_sqrt_d * log_mult;
        let rel_ext = if p.rel_extent > 0 {
            p.rel_extent
        } else {
            p.swa_window
        };
        let use_proj = r_in.is_some() && rel_logits_proj.is_some() && p.d_rel > 0 && rel_ext > 0;
        let sk_raw = if force_split_kv > 0 {
            force_split_kv
        } else if win_len <= 24 {
            1
        } else {
            16
        };
        let sk = if sk_raw <= 1 {
            1
        } else if sk_raw <= 4 {
            4
        } else if sk_raw <= 8 {
            8
        } else {
            16
        };

        let hot = HotKernel::inkling_sk_idx(sk)
            .map(|sk_idx| HotKernel::SwaAttnDecode { sk_idx, use_proj });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_decode_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let gqa_ratio = p.num_heads / p.num_kv_heads;
        let num_buckets = if p.d_rel > 0 { p.d_rel } else { rel_ext };
        let slot_stride = (p.num_kv_heads as u64) * 128;

        let mut args = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .scalar_i32(p.pos)
            .scalar_i32(win_len)
            .scalar_i32(start_t)
            .scalar_f32(attn_scale)
            .device_addr(pos_dev.unwrap_or(0))
            .scalar_bool(is_local)
            .scalar_i32(p.swa_window)
            .scalar_bool(p.is_global)
            .scalar_f32(inv_log_floor)
            .scalar_f32(inv_sqrt_d)
            .device_addr(q_in)
            .device_addr(q_clip_scale.unwrap_or(0))
            .scalar_f32(p.qk_clip)
            .device_addr(rel_clip_scale.unwrap_or(0))
            .device_addr(rel_logits_proj.unwrap_or(0))
            .scalar_i32(p.d_rel);
        if use_proj {
            args = args
                .device_addr(r_in.unwrap_or(0))
                .scalar_i32(p.max_kv_slots)
                .scalar_i32(rel_ext)
                .scalar_f32(p.rel_clip)
                .scalar_i32(num_buckets);
        } else {
            args = args
                .scalar_i32(p.max_kv_slots)
                .scalar_i32(rel_ext)
                .scalar_i32(num_buckets)
                .scalar_f32(p.rel_clip)
                .device_addr(r_in.unwrap_or(0));
        }
        args = args
            .scalar_u64(slot_stride)
            .device_addr(k_cache)
            .device_addr(v_cache)
            .device_addr(out)
            .device_addr(sinks.unwrap_or(0))
            .device_addr(gate_in.unwrap_or(0));

        sink.launch_kernel(
            kernel,
            GroupSize::new(sk as u32, 1, 1),
            GroupCount::new(1, p.num_heads as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched causal (`M=1..8`) sliding-window / relative-bias attention for speculative verify.
    pub fn swa_attn_verify<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        v_cache: u64,
        q_clip_scale: Option<u64>,
        rel_logits_proj: Option<u64>,
        rel_clip_scale: Option<u64>,
        sinks: Option<u64>,
        out: u64,
        p: &SwaAttnParams,
        m: i32,
        q_stride: i32,
        r_stride: i32,
        gate_stride: i32,
        sinks_stride: i32,
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0
            || p.head_dim != 128
            || p.num_heads <= 0
            || p.num_kv_heads <= 0
            || (p.num_heads % p.num_kv_heads) != 0
            || p.max_kv_slots <= 0
        {
            return Err(L0Error::InvalidArgument(
                "swa_attn_verify: invalid SwaAttnParams or m".into(),
            ));
        }
        let is_local = !p.is_global && p.swa_window > 0;
        let max_kv_len = p.pos + m;
        let win_len = if is_local {
            max_kv_len.min(p.swa_window)
        } else {
            max_kv_len
        };
        let inv_sqrt_d = 1.0f32 / (p.head_dim as f32).sqrt();
        let inv_log_floor = if p.log_scale_floor > 1.0 {
            1.0 / p.log_scale_floor.ln()
        } else {
            0.0
        };
        let rel_ext = if p.rel_extent > 0 {
            p.rel_extent
        } else {
            p.swa_window
        };
        let use_proj = r_in.is_some() && rel_logits_proj.is_some() && p.d_rel > 0 && rel_ext > 0;
        let sk_raw = if force_split_kv > 0 {
            force_split_kv
        } else if win_len <= 24 {
            1
        } else {
            16
        };
        let sk = if sk_raw <= 1 {
            1
        } else if sk_raw <= 4 {
            4
        } else if sk_raw <= 8 {
            8
        } else {
            16
        };

        let hot = HotKernel::inkling_sk_idx(sk)
            .map(|sk_idx| HotKernel::SwaAttnVerify { sk_idx, use_proj });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_verify_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let gqa_ratio = p.num_heads / p.num_kv_heads;
        let num_buckets = if p.d_rel > 0 { p.d_rel } else { rel_ext };
        let slot_stride = (p.num_kv_heads as u64) * 128;
        let out_tok_stride = (p.num_heads as u64) * 128;
        let num_wgs = (m as u32) * (p.num_heads as u32);

        let mut args = LaunchArgs::new()
            .scalar_i32(p.num_heads)
            .scalar_i32(gqa_ratio)
            .scalar_i32(p.pos)
            .scalar_bool(is_local)
            .scalar_i32(p.swa_window)
            .scalar_bool(p.is_global)
            .scalar_f32(inv_log_floor)
            .scalar_f32(inv_sqrt_d)
            .device_addr(q_in)
            .scalar_i32(q_stride)
            .device_addr(r_in.unwrap_or(0))
            .scalar_i32(r_stride)
            .device_addr(gate_in.unwrap_or(0))
            .scalar_i32(gate_stride)
            .device_addr(sinks.unwrap_or(0))
            .scalar_i32(sinks_stride)
            .device_addr(q_clip_scale.unwrap_or(0))
            .scalar_f32(p.qk_clip)
            .device_addr(rel_clip_scale.unwrap_or(0))
            .device_addr(rel_logits_proj.unwrap_or(0))
            .scalar_i32(p.d_rel)
            .scalar_i32(p.max_kv_slots)
            .scalar_i32(rel_ext);
        if use_proj {
            args = args.scalar_f32(p.rel_clip).scalar_i32(num_buckets);
        } else {
            args = args.scalar_i32(num_buckets).scalar_f32(p.rel_clip);
        }
        args = args
            .scalar_u64(slot_stride)
            .device_addr(k_cache)
            .device_addr(v_cache)
            .device_addr(out)
            .scalar_u64(out_tok_stride);

        sink.launch_kernel(
            kernel,
            GroupSize::new(sk as u32, 1, 1),
            GroupCount::new(1, num_wgs, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M=1`) `Q8_0` KV sliding-window / relative-bias attention.
    pub fn swa_attn_decode_q8<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        k_scales: u64,
        v_cache: u64,
        v_scales: u64,
        q_clip_scale: Option<u64>,
        rel_logits_proj: Option<u64>,
        rel_clip_scale: Option<u64>,
        sinks: Option<u64>,
        out: u64,
        p: &SwaAttnParams,
        pos_dev: Option<u64>,
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if p.head_dim != 128
            || p.num_heads <= 0
            || p.num_kv_heads <= 0
            || (p.num_heads % p.num_kv_heads) != 0
            || p.max_kv_slots <= 0
            || (pos_dev.is_none() && p.kv_len < 0)
        {
            return Err(L0Error::InvalidArgument(
                "swa_attn_decode_q8: invalid SwaAttnParams".into(),
            ));
        }
        let is_local = !p.is_global && p.swa_window > 0;
        let win_len = if is_local {
            p.kv_len.min(p.swa_window)
        } else {
            p.kv_len
        };
        let start_t = p.kv_len - win_len;
        let inv_sqrt_d = 1.0f32 / (p.head_dim as f32).sqrt();
        let inv_log_floor = if p.log_scale_floor > 1.0 {
            1.0 / p.log_scale_floor.ln()
        } else {
            0.0
        };
        let mut log_mult = 1.0f32;
        if p.is_global && win_len > 1 && inv_log_floor > 0.0 {
            let ratio = (win_len as f32).ln() * inv_log_floor;
            if ratio > 1.0 {
                log_mult = ratio;
            }
        }
        let attn_scale = inv_sqrt_d * log_mult;
        let rel_ext = if p.rel_extent > 0 {
            p.rel_extent
        } else {
            p.swa_window
        };
        let use_proj = r_in.is_some() && rel_logits_proj.is_some() && p.d_rel > 0 && rel_ext > 0;
        let sk_raw = if force_split_kv > 0 {
            force_split_kv
        } else if win_len <= 24 {
            1
        } else {
            16
        };
        let sk = if sk_raw <= 1 {
            1
        } else if sk_raw <= 4 {
            4
        } else if sk_raw <= 8 {
            8
        } else {
            16
        };

        let hot = HotKernel::inkling_sk_idx(sk)
            .map(|sk_idx| HotKernel::SwaAttnDecodeQ8 { sk_idx, use_proj });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_decode_q8_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let gqa_ratio = p.num_heads / p.num_kv_heads;
        let num_buckets = if p.d_rel > 0 { p.d_rel } else { rel_ext };
        let slot_stride = (p.num_kv_heads as u64) * 128;
        let scale_slot_stride = p.num_kv_heads as u64;

        let mut args = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .scalar_i32(p.pos)
            .scalar_i32(win_len)
            .scalar_i32(start_t)
            .scalar_f32(attn_scale)
            .device_addr(pos_dev.unwrap_or(0))
            .scalar_bool(is_local)
            .scalar_i32(p.swa_window)
            .scalar_bool(p.is_global)
            .scalar_f32(inv_log_floor)
            .scalar_f32(inv_sqrt_d)
            .device_addr(q_in)
            .device_addr(q_clip_scale.unwrap_or(0))
            .scalar_f32(p.qk_clip)
            .device_addr(rel_clip_scale.unwrap_or(0))
            .device_addr(rel_logits_proj.unwrap_or(0))
            .scalar_i32(p.d_rel);
        if use_proj {
            args = args
                .device_addr(r_in.unwrap_or(0))
                .scalar_i32(p.max_kv_slots)
                .scalar_i32(rel_ext)
                .scalar_f32(p.rel_clip)
                .scalar_i32(num_buckets);
        } else {
            args = args
                .scalar_i32(p.max_kv_slots)
                .scalar_i32(rel_ext)
                .scalar_i32(num_buckets)
                .scalar_f32(p.rel_clip)
                .device_addr(r_in.unwrap_or(0));
        }
        args = args
            .scalar_u64(slot_stride)
            .scalar_u64(scale_slot_stride)
            .device_addr(k_cache)
            .device_addr(v_cache)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(out)
            .device_addr(sinks.unwrap_or(0))
            .device_addr(gate_in.unwrap_or(0));

        sink.launch_kernel(
            kernel,
            GroupSize::new(sk as u32, 1, 1),
            GroupCount::new(1, p.num_heads as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched causal (`M=1..256`) `Q8_0` KV sliding-window / relative-bias attention.
    pub fn swa_attn_verify_q8<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        k_scales: u64,
        v_cache: u64,
        v_scales: u64,
        q_clip_scale: Option<u64>,
        rel_logits_proj: Option<u64>,
        rel_clip_scale: Option<u64>,
        sinks: Option<u64>,
        out: u64,
        p: &SwaAttnParams,
        m: i32,
        q_stride: i32,
        r_stride: i32,
        gate_stride: i32,
        sinks_stride: i32,
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        if m <= 0
            || p.head_dim != 128
            || p.num_heads <= 0
            || p.num_kv_heads <= 0
            || (p.num_heads % p.num_kv_heads) != 0
            || p.max_kv_slots <= 0
        {
            return Err(L0Error::InvalidArgument(
                "swa_attn_verify_q8: invalid SwaAttnParams or m".into(),
            ));
        }
        let is_local = !p.is_global && p.swa_window > 0;
        let max_kv_len = p.pos + m;
        let win_len = if is_local {
            max_kv_len.min(p.swa_window)
        } else {
            max_kv_len
        };
        let inv_sqrt_d = 1.0f32 / (p.head_dim as f32).sqrt();
        let inv_log_floor = if p.log_scale_floor > 1.0 {
            1.0 / p.log_scale_floor.ln()
        } else {
            0.0
        };
        let rel_ext = if p.rel_extent > 0 {
            p.rel_extent
        } else {
            p.swa_window
        };
        let use_proj = r_in.is_some() && rel_logits_proj.is_some() && p.d_rel > 0 && rel_ext > 0;
        let sk_raw = if force_split_kv > 0 {
            force_split_kv
        } else if win_len <= 24 {
            1
        } else {
            16
        };
        let sk = if sk_raw <= 1 {
            1
        } else if sk_raw <= 4 {
            4
        } else if sk_raw <= 8 {
            8
        } else {
            16
        };

        let hot = HotKernel::inkling_sk_idx(sk)
            .map(|sk_idx| HotKernel::SwaAttnVerifyQ8 { sk_idx, use_proj });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_verify_q8_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let gqa_ratio = p.num_heads / p.num_kv_heads;
        let num_buckets = if p.d_rel > 0 { p.d_rel } else { rel_ext };
        let slot_stride = (p.num_kv_heads as u64) * 128;
        let scale_slot_stride = p.num_kv_heads as u64;
        let out_tok_stride = (p.num_heads as u64) * 128;
        let num_wgs = (m as u32) * (p.num_heads as u32);

        let mut args = LaunchArgs::new()
            .scalar_i32(p.num_heads)
            .scalar_i32(gqa_ratio)
            .scalar_i32(p.pos)
            .scalar_bool(is_local)
            .scalar_i32(p.swa_window)
            .scalar_bool(p.is_global)
            .scalar_f32(inv_log_floor)
            .scalar_f32(inv_sqrt_d)
            .device_addr(q_in)
            .scalar_i32(q_stride)
            .device_addr(r_in.unwrap_or(0))
            .scalar_i32(r_stride)
            .device_addr(gate_in.unwrap_or(0))
            .scalar_i32(gate_stride)
            .device_addr(sinks.unwrap_or(0))
            .scalar_i32(sinks_stride)
            .device_addr(q_clip_scale.unwrap_or(0))
            .scalar_f32(p.qk_clip)
            .device_addr(rel_clip_scale.unwrap_or(0))
            .device_addr(rel_logits_proj.unwrap_or(0))
            .scalar_i32(p.d_rel)
            .scalar_i32(p.max_kv_slots)
            .scalar_i32(rel_ext);
        if use_proj {
            args = args.scalar_f32(p.rel_clip).scalar_i32(num_buckets);
        } else {
            args = args.scalar_i32(num_buckets).scalar_f32(p.rel_clip);
        }
        args = args
            .scalar_u64(slot_stride)
            .scalar_u64(scale_slot_stride)
            .device_addr(k_cache)
            .device_addr(v_cache)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(out)
            .scalar_u64(out_tok_stride);

        sink.launch_kernel(
            kernel,
            GroupSize::new(sk as u32, 1, 1),
            GroupCount::new(1, num_wgs, 1),
            &args,
            signal,
            wait,
        )
    }
}
