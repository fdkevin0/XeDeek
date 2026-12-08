//! Sliding-window and relative-bias attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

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

struct SwaPlan {
    is_local: bool,
    win_len: i32,
    inv_sqrt_d: f32,
    inv_log_floor: f32,
    attn_scale: f32,
    rel_ext: i32,
    use_proj: bool,
    sk: i32,
    gqa_ratio: i32,
    num_buckets: i32,
    slot_stride: u64,
}

impl SwaPlan {
    fn new(
        p: &SwaAttnParams,
        eff_kv_len: i32,
        r_in: Option<u64>,
        rel_logits_proj: Option<u64>,
        force_split_kv: i32,
    ) -> Self {
        let is_local = !p.is_global && p.swa_window > 0;
        let win_len = if is_local {
            eff_kv_len.min(p.swa_window)
        } else {
            eff_kv_len
        };
        let inv_sqrt_d = 1.0f32 / (p.head_dim as f32).sqrt();
        let inv_log_floor = if p.log_scale_floor > 1.0 {
            1.0 / p.log_scale_floor.ln()
        } else {
            0.0
        };
        let log_mult = if p.is_global && win_len > 1 && inv_log_floor > 0.0 {
            ((win_len as f32).ln() * inv_log_floor).max(1.0)
        } else {
            1.0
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
        Self {
            is_local,
            win_len,
            inv_sqrt_d,
            inv_log_floor,
            attn_scale: inv_sqrt_d * log_mult,
            rel_ext,
            use_proj,
            sk,
            gqa_ratio: p.num_heads / p.num_kv_heads,
            num_buckets: if p.d_rel > 0 { p.d_rel } else { rel_ext },
            slot_stride: (p.num_kv_heads as u64) * 128,
        }
    }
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

    #[allow(
        clippy::too_many_arguments,
        reason = "internal unified decode launcher"
    )]
    fn launch_decode<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        v_cache: u64,
        q8_scales: Option<(u64, u64)>,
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
        ensure_l0_arg!(
            p.head_dim == 128
                && p.num_heads > 0
                && p.num_kv_heads > 0
                && (p.num_heads % p.num_kv_heads) == 0
                && p.max_kv_slots > 0
                && (pos_dev.is_some() || p.kv_len >= 0),
            "swa_attn_decode: invalid SwaAttnParams"
        );
        let plan = SwaPlan::new(p, p.kv_len, r_in, rel_logits_proj, force_split_kv);
        let (sk, use_proj, is_q8) = (plan.sk, plan.use_proj, q8_scales.is_some());
        let hot = HotKernel::inkling_sk_idx(sk).map(|sk_idx| {
            if is_q8 {
                HotKernel::SwaAttnDecodeQ8 { sk_idx, use_proj }
            } else {
                HotKernel::SwaAttnDecode { sk_idx, use_proj }
            }
        });
        let q8_tag = if is_q8 { "_q8" } else { "" };
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_decode{q8_tag}_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let args = launch_args![
            i32: plan.gqa_ratio, i32: p.pos, i32: plan.win_len, i32: p.kv_len - plan.win_len,
            f32: plan.attn_scale, opt: pos_dev, bool: plan.is_local, i32: p.swa_window,
            bool: p.is_global, f32: plan.inv_log_floor, f32: plan.inv_sqrt_d,
            ptr: q_in, opt: q_clip_scale, f32: p.qk_clip, opt: rel_clip_scale,
            opt: rel_logits_proj, i32: p.d_rel,
            if use_proj => { opt: r_in, i32: p.max_kv_slots, i32: plan.rel_ext, f32: p.rel_clip, i32: plan.num_buckets },
            if !use_proj => { i32: p.max_kv_slots, i32: plan.rel_ext, i32: plan.num_buckets, f32: p.rel_clip, opt: r_in },
            u64: plan.slot_stride,
            if is_q8 => { u64: p.num_kv_heads as u64 },
            ptr: k_cache, ptr: v_cache,
            if is_q8 => { ptr: q8_scales.map_or(0, |s| s.0), ptr: q8_scales.map_or(0, |s| s.1) },
            ptr: out, opt: sinks, opt: gate_in,
        ];
        sink.launch_2d(
            kernel,
            (sk as u32, 1),
            (1, p.num_heads as u32),
            &args,
            signal,
            wait,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal unified verify launcher"
    )]
    fn launch_verify<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        q_in: u64,
        r_in: Option<u64>,
        gate_in: Option<u64>,
        k_cache: u64,
        v_cache: u64,
        q8_scales: Option<(u64, u64)>,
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
        ensure_l0_arg!(
            m > 0
                && p.head_dim == 128
                && p.num_heads > 0
                && p.num_kv_heads > 0
                && (p.num_heads % p.num_kv_heads) == 0
                && p.max_kv_slots > 0,
            "swa_attn_verify: invalid SwaAttnParams or m"
        );
        let plan = SwaPlan::new(p, p.pos + m, r_in, rel_logits_proj, force_split_kv);
        let (sk, use_proj, is_q8) = (plan.sk, plan.use_proj, q8_scales.is_some());
        let hot = HotKernel::inkling_sk_idx(sk).map(|sk_idx| {
            if is_q8 {
                HotKernel::SwaAttnVerifyQ8 { sk_idx, use_proj }
            } else {
                HotKernel::SwaAttnVerify { sk_idx, use_proj }
            }
        });
        let q8_tag = if is_q8 { "_q8" } else { "" };
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::SwaAttn, || {
            format!(
                "launch_inkling_attn_verify{q8_tag}_implILi{sk}ELb{}EE",
                usize::from(use_proj)
            )
        })?;
        let args = launch_args![
            i32: p.num_heads, i32: plan.gqa_ratio, i32: p.pos, bool: plan.is_local,
            i32: p.swa_window, bool: p.is_global, f32: plan.inv_log_floor, f32: plan.inv_sqrt_d,
            ptr: q_in, i32: q_stride, opt: r_in, i32: r_stride, opt: gate_in, i32: gate_stride,
            opt: sinks, i32: sinks_stride, opt: q_clip_scale, f32: p.qk_clip,
            opt: rel_clip_scale, opt: rel_logits_proj, i32: p.d_rel, i32: p.max_kv_slots,
            i32: plan.rel_ext,
            if use_proj => { f32: p.rel_clip, i32: plan.num_buckets },
            if !use_proj => { i32: plan.num_buckets, f32: p.rel_clip },
            u64: plan.slot_stride,
            if is_q8 => { u64: p.num_kv_heads as u64 },
            ptr: k_cache, ptr: v_cache,
            if is_q8 => { ptr: q8_scales.map_or(0, |s| s.0), ptr: q8_scales.map_or(0, |s| s.1) },
            ptr: out, u64: (p.num_heads as u64) * 128,
        ];
        sink.launch_2d(
            kernel,
            (sk as u32, 1),
            (1, (m as u32) * (p.num_heads as u32)),
            &args,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M=1`) sliding-window / relative-bias attention with QK-clip, sinks, and gate.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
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
        self.launch_decode(
            sink,
            q_in,
            r_in,
            gate_in,
            k_cache,
            v_cache,
            None,
            q_clip_scale,
            rel_logits_proj,
            rel_clip_scale,
            sinks,
            out,
            p,
            pos_dev,
            force_split_kv,
            signal,
            wait,
        )
    }

    /// Launch batched causal (`M=1..8`) sliding-window / relative-bias attention for speculative verify.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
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
        self.launch_verify(
            sink,
            q_in,
            r_in,
            gate_in,
            k_cache,
            v_cache,
            None,
            q_clip_scale,
            rel_logits_proj,
            rel_clip_scale,
            sinks,
            out,
            p,
            m,
            q_stride,
            r_stride,
            gate_stride,
            sinks_stride,
            force_split_kv,
            signal,
            wait,
        )
    }

    /// Launch single-token (`M=1`) `Q8_0` KV sliding-window / relative-bias attention.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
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
        self.launch_decode(
            sink,
            q_in,
            r_in,
            gate_in,
            k_cache,
            v_cache,
            Some((k_scales, v_scales)),
            q_clip_scale,
            rel_logits_proj,
            rel_clip_scale,
            sinks,
            out,
            p,
            pos_dev,
            force_split_kv,
            signal,
            wait,
        )
    }

    /// Launch batched causal (`M=1..256`) `Q8_0` KV sliding-window / relative-bias attention.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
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
        self.launch_verify(
            sink,
            q_in,
            r_in,
            gate_in,
            k_cache,
            v_cache,
            Some((k_scales, v_scales)),
            q_clip_scale,
            rel_logits_proj,
            rel_clip_scale,
            sinks,
            out,
            p,
            m,
            q_stride,
            r_stride,
            gate_stride,
            sinks_stride,
            force_split_kv,
            signal,
            wait,
        )
    }
}
