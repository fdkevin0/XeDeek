//! Sliding-window and relative-bias attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::{define_args, define_kernel_facade, ensure_l0_arg, launch_hot};

define_args! {
    /// Sliding-window / relative-bias attention configuration parameters matching C++ `xedeek::InklingAttnParams`.
    #[derive(PartialEq)]
    pub struct SwaAttnParams {
        "Number of query attention heads." num_heads: i32,
        "Number of key/value heads." num_kv_heads: i32,
        "Per-head dimension." head_dim: i32,
        "Relative position dimension." d_rel: i32,
        "Sliding-window attention span in tokens." swa_window: i32,
        "Maximum KV cache slots allocated." max_kv_slots: i32,
        "Active KV sequence length." kv_len: i32,
        "Current token position." pos: i32,
        "Query/key soft-clip threshold." qk_clip: f32,
        "Relative bias soft-clip threshold." rel_clip: f32,
        "Minimum log-scale floor." log_scale_floor: f32,
        "Log-scale alpha multiplier." log_scale_alpha: f32,
        "Whether this layer uses global attention instead of sliding window." is_global: bool,
        "Relative position table extent." rel_extent: i32,
    }

    /// Shared tensor buffers for [`LoopKernels::swa_attn_decode`] and [`LoopKernels::swa_attn_verify`].
    pub struct SwaAttnBufs {
        "Query input buffer." q_in: u64,
        "Optional relative position query buffer." r_in: Option<u64>,
        "Optional output gate buffer." gate_in: Option<u64>,
        "K cache buffer (FP16 or Q8_0 when `q8_scales` is `Some`)." k_cache: u64,
        "V cache buffer (FP16 or Q8_0 when `q8_scales` is `Some`)." v_cache: u64,
        "Optional `(k_scales, v_scales)` for `Q8_0` KV cache." q8_scales: Option<(u64, u64)>,
        "Optional QK-clip scale buffer." q_clip_scale: Option<u64>,
        "Optional relative logits projection buffer." rel_logits_proj: Option<u64>,
        "Optional relative clip scale buffer." rel_clip_scale: Option<u64>,
        "Optional softmax sinks buffer." sinks: Option<u64>,
        "Attention output buffer." out: u64,
    }

    /// Typed arguments for [`LoopKernels::swa_attn_verify`].
    pub struct SwaAttnVerifyArgs {
        "Tensor buffers." bufs: SwaAttnBufs,
        "Attention configuration parameters." params: SwaAttnParams,
        "Batch token count (`m > 0`)." m: i32,
        "Query token stride." q_stride: i32,
        "Relative query token stride." r_stride: i32,
        "Gate token stride." gate_stride: i32,
        "Sinks token stride." sinks_stride: i32,
        "Optional split-KV override (`<= 0` for auto)." force_split_kv: i32,
    }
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
    sk_idx: usize,
    gqa_ratio: i32,
    num_buckets: i32,
    slot_stride: u64,
}

impl SwaPlan {
    fn new(p: &SwaAttnParams, eff_kv_len: i32, b: &SwaAttnBufs, force_split_kv: i32) -> Self {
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
        let use_proj =
            b.r_in.is_some() && b.rel_logits_proj.is_some() && p.d_rel > 0 && rel_ext > 0;
        let sk_raw = if force_split_kv > 0 {
            force_split_kv
        } else if win_len <= 24 {
            1
        } else {
            16
        };
        let sk = match sk_raw {
            ..=1 => 1,
            2..=4 => 4,
            5..=8 => 8,
            _ => 16,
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
            sk_idx: HotKernel::inkling_sk_idx(sk).unwrap_or(0),
            gqa_ratio: p.num_heads / p.num_kv_heads,
            num_buckets: if p.d_rel > 0 { p.d_rel } else { rel_ext },
            slot_stride: (p.num_kv_heads as u64) * 128,
        }
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for sliding-window attention and looped-depth kernels.
    LoopKernels
);

impl LoopKernels<'_> {
    /// Launch single-token (`M=1`) sliding-window / relative-bias attention (FP16 or `Q8_0` KV).
    #[expect(
        clippy::too_many_arguments,
        reason = "typed bufs + params + optional pos_dev/split"
    )]
    pub fn swa_attn_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        b: &SwaAttnBufs,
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
        let plan = SwaPlan::new(p, p.kv_len, b, force_split_kv);
        let (use_proj, is_q8) = (plan.use_proj, b.q8_scales.is_some());
        let key = if is_q8 {
            HotKernel::SwaAttnDecodeQ8 {
                sk_idx: plan.sk_idx,
                use_proj,
            }
        } else {
            HotKernel::SwaAttnDecode {
                sk_idx: plan.sk_idx,
                use_proj,
            }
        };
        launch_hot!(
            self.0, sink, key, 2d((plan.sk as u32, 1), (1, p.num_heads as u32)),
            [
                i32: plan.gqa_ratio, i32: p.pos, i32: plan.win_len, i32: p.kv_len - plan.win_len,
                f32: plan.attn_scale, opt: pos_dev, bool: plan.is_local, i32: p.swa_window,
                bool: p.is_global, f32: plan.inv_log_floor, f32: plan.inv_sqrt_d,
                ptr: b.q_in, opt: b.q_clip_scale, f32: p.qk_clip, opt: b.rel_clip_scale,
                opt: b.rel_logits_proj, i32: p.d_rel,
                if use_proj => { opt: b.r_in, i32: p.max_kv_slots, i32: plan.rel_ext, f32: p.rel_clip, i32: plan.num_buckets },
                if !use_proj => { i32: p.max_kv_slots, i32: plan.rel_ext, i32: plan.num_buckets, f32: p.rel_clip, opt: b.r_in },
                u64: plan.slot_stride,
                if is_q8 => { u64: p.num_kv_heads as u64 },
                ptr: b.k_cache, ptr: b.v_cache,
                if is_q8 => { ptr: b.q8_scales.map_or(0, |s| s.0), ptr: b.q8_scales.map_or(0, |s| s.1) },
                ptr: b.out, opt: b.sinks, opt: b.gate_in,
            ],
            signal, wait
        )
    }

    /// Launch batched causal sliding-window / relative-bias attention (FP16 or `Q8_0` KV).
    pub fn swa_attn_verify<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: &SwaAttnVerifyArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (b, p) = (&a.bufs, &a.params);
        ensure_l0_arg!(
            a.m > 0
                && p.head_dim == 128
                && p.num_heads > 0
                && p.num_kv_heads > 0
                && (p.num_heads % p.num_kv_heads) == 0
                && p.max_kv_slots > 0,
            "swa_attn_verify: invalid SwaAttnParams or m"
        );
        let plan = SwaPlan::new(p, p.pos + a.m, b, a.force_split_kv);
        let (use_proj, is_q8) = (plan.use_proj, b.q8_scales.is_some());
        let key = if is_q8 {
            HotKernel::SwaAttnVerifyQ8 {
                sk_idx: plan.sk_idx,
                use_proj,
            }
        } else {
            HotKernel::SwaAttnVerify {
                sk_idx: plan.sk_idx,
                use_proj,
            }
        };
        launch_hot!(
            self.0, sink, key, 2d((plan.sk as u32, 1), (1, (a.m as u32) * (p.num_heads as u32))),
            [
                i32: p.num_heads, i32: plan.gqa_ratio, i32: p.pos, bool: plan.is_local,
                i32: p.swa_window, bool: p.is_global, f32: plan.inv_log_floor, f32: plan.inv_sqrt_d,
                ptr: b.q_in, i32: a.q_stride, opt: b.r_in, i32: a.r_stride, opt: b.gate_in,
                i32: a.gate_stride, opt: b.sinks, i32: a.sinks_stride, opt: b.q_clip_scale,
                f32: p.qk_clip, opt: b.rel_clip_scale, opt: b.rel_logits_proj, i32: p.d_rel,
                i32: p.max_kv_slots, i32: plan.rel_ext,
                if use_proj => { f32: p.rel_clip, i32: plan.num_buckets },
                if !use_proj => { i32: plan.num_buckets, f32: p.rel_clip },
                u64: plan.slot_stride,
                if is_q8 => { u64: p.num_kv_heads as u64 },
                ptr: b.k_cache, ptr: b.v_cache,
                if is_q8 => { ptr: b.q8_scales.map_or(0, |s| s.0), ptr: b.q8_scales.map_or(0, |s| s.1) },
                ptr: b.out, u64: (p.num_heads as u64) * 128,
            ],
            signal, wait
        )
    }
}
