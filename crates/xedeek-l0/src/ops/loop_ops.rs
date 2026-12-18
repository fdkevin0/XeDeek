//! Sliding-window attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) and Inkling-2-Mini /
//! DSpark looped-depth ESIMD (`esimd_loop_ops.cpp.o`) launchers.

use xedeek_core::quant::w4a16::W4A16G128Spec;

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::unit::KernelUnit;
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

/// Fixed hidden dimension for Inkling-2-Mini target depth-norm and controller kernels.
pub const INKLING_HIDDEN: i32 = 2304;
/// Cross-pass controller bottleneck rank for Inkling-2-Mini.
pub const INKLING_CROSS_PASS_RANK: i32 = 64;
/// Static 4-tap `sconv` ring buffer slot count for Inkling-2-Mini.
pub const INKLING_SCONV_RING_SLOTS: usize = 16;
/// Maximum AttnRes depth-attention block count for Inkling-2-Mini.
pub const INKLING_ATTNRES_MAX_BLOCKS: usize = 5;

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

    /// Typed arguments for [`LoopKernels::inkling_depth_norm`].
    #[derive(Default)]
    pub struct DepthNormArgs {
        "Input hidden states `[batch_m, hidden]` FP16." x: u64,
        "Block history, required for depth attention with active blocks." blocks: Option<u64>,
        "Number of active AttnRes blocks (`0..=4`)." n_blocks: i32,
        "Optional AttnRes depth-attention query weights." queries: Option<u64>,
        "Optional stream-0 output RMSNorm weight." norm0: Option<u64>,
        "Optional stream-1 output RMSNorm weight." norm1: Option<u64>,
        "Optional stream-2 output RMSNorm weight." norm2: Option<u64>,
        "Required stream-0 output buffer." out0: Option<u64>,
        "Stream-1 output buffer, required for two or more streams." out1: Option<u64>,
        "Stream-2 output buffer, required for three streams." out2: Option<u64>,
        "Optional partial-block snapshot output buffer." partial_out: Option<u64>,
        "Number of output streams (`1..=3`)." n_out: i32,
        "Hidden dimension (`INKLING_HIDDEN == 2304`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "Batch token count (`batch_m > 0`)." batch_m: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_controller_v2`].
    #[derive(Default)]
    pub struct ControllerV2Args {
        "Stream-0 current hidden state." x0: u64,
        "Current hidden state for the second active stream." x1: Option<u64>,
        "Current hidden state for the third active stream." x2: Option<u64>,
        "Saved prior-pass hidden states." saved: u64,
        "Prior-pass final hidden state." prior_last: u64,
        "Stream-0 cross-pass attention query." cp_q0: u64,
        "Cross-pass query for the second active stream." cp_q1: Option<u64>,
        "Cross-pass query for the third active stream." cp_q2: Option<u64>,
        "Controller down-projection weight." w_down: u64,
        "Controller forget-gate up-projection weight." w_up_forget: u64,
        "Controller gain-gate up-projection weight." w_up_gain: u64,
        "Stream-0 post-controller RMSNorm weight." norm0: u64,
        "Optional stream-1 post-controller RMSNorm weight." norm1: Option<u64>,
        "Optional stream-2 post-controller RMSNorm weight." norm2: Option<u64>,
        "Stream-0 output buffer." out0: u64,
        "Stream-1 output buffer, required for two or more streams." out1: Option<u64>,
        "Stream-2 output buffer, required for three streams." out2: Option<u64>,
        "Intermediate message scratch buffer." msg_scratch: u64,
        "Concatenated `[x; msg]` scratch buffer." cat_scratch: u64,
        "Bottleneck activation scratch buffer." d_scratch: u64,
        "Number of streams (`1..=3`)." n_streams: i32,
        "Hidden dimension (`INKLING_HIDDEN == 2304`)." hidden: i32,
        "RMSNorm epsilon." eps: f32,
        "Batch token count (`batch_m > 0`)." batch_m: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_attn_prep_store_q8`].
    pub struct AttnPrepStoreQ8Args {
        "Combined Q/R/G/S projection output buffer." qrgs: u64,
        "Projected K tensor." k_proj: u64,
        "Projected V tensor." v_proj: u64,
        "Optional pre-projection K input for global dynamic sconv." in_k: Option<u64>,
        "Optional pre-projection V input for global dynamic sconv." in_v: Option<u64>,
        "K static 4-tap sconv weights." k_sconv_w: u64,
        "V static 4-tap sconv weights." v_sconv_w: u64,
        "Optional K dynamic sconv projection weights." k_sconv_proj: Option<u64>,
        "Optional V dynamic sconv projection weights." v_sconv_proj: Option<u64>,
        "K sconv 16-slot ring buffer." k_ring: u64,
        "V sconv 16-slot ring buffer." v_ring: u64,
        "QK-clip scale vector." q_clip_scale: u64,
        "Relative-bias clip scale vector." rel_clip_scale: u64,
        "Target `Q8_0` K cache buffer." k_cache: u64,
        "Target `Q8_0` K scale buffer." k_scales: u64,
        "Target `Q8_0` V cache buffer." v_cache: u64,
        "Target `Q8_0` V scale buffer." v_scales: u64,
        "Number of query heads." num_heads: i32,
        "Number of KV heads." num_kv_heads: i32,
        "Per-head dimension." head_dim: i32,
        "Relative position dimension." d_rel: i32,
        "Model hidden dimension." hidden: i32,
        "Maximum KV cache slots allocated." max_kv_slots: i32,
        "Whether this layer is a global-attention layer." is_global: bool,
        "QK L2-clip threshold." qk_clip: f32,
        "Relative-bias L2-clip threshold." rel_clip: f32,
        "RMSNorm epsilon." eps: f32,
        "Immediate token position (used when `pos_dev` is `None`)." pos_imm: i32,
        "Optional device-side token position override." pos_dev: Option<u64>,
    }
}

fn stream_groups(
    hidden: i32,
    batch_m: i32,
    count: i32,
    buffers: &[[Option<u64>; 3]],
) -> L0Result<u32> {
    ensure_l0_arg!(
        hidden == INKLING_HIDDEN
            && (1..=3).contains(&count)
            && batch_m > 0
            && batch_m.checked_mul(count).is_some(),
        "Inkling invalid streams: hidden={hidden}, streams={count}, m={batch_m}"
    );
    // Each kernel indexes the first `count` pointers even when a stream has no norm weight.
    ensure_l0_arg!(
        buffers.iter().all(|addresses| addresses[..count as usize]
            .iter()
            .all(|p| p.unwrap_or(0) != 0)),
        "Inkling missing a required buffer for {count} active streams"
    );
    Ok((batch_m * count) as u32)
}

impl DepthNormArgs {
    fn groups(&self) -> L0Result<u32> {
        ensure_l0_arg!(
            self.x != 0
                && (0..=4).contains(&self.n_blocks)
                && (self.n_blocks == 0
                    || self.queries.unwrap_or(0) == 0
                    || self.blocks.unwrap_or(0) != 0),
            "inkling_depth_norm invalid input or block history: n_blocks={}",
            self.n_blocks
        );
        stream_groups(
            self.hidden,
            self.batch_m,
            self.n_out,
            &[[self.out0, self.out1, self.out2]],
        )
    }
}

impl ControllerV2Args {
    fn groups(&self) -> L0Result<u32> {
        ensure_l0_arg!(
            ![
                self.saved,
                self.prior_last,
                self.w_down,
                self.w_up_forget,
                self.w_up_gain,
                self.msg_scratch,
                self.cat_scratch,
                self.d_scratch
            ]
            .contains(&0),
            "inkling_controller_v2 missing state, weights or scratch buffers"
        );
        stream_groups(
            self.hidden,
            self.batch_m,
            self.n_streams,
            &[
                [Some(self.x0), self.x1, self.x2],
                [Some(self.cp_q0), self.cp_q1, self.cp_q2],
                [Some(self.out0), self.out1, self.out2],
            ],
        )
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
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, p.num_heads as u32)),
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
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, (a.m as u32) * (p.num_heads as u32))),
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

    /// Fused RMSNorm -> optional `partial_out` + multi-stream AttnRes depth attention + output RMSNorm.
    pub fn inkling_depth_norm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: &DepthNormArgs,
    ) -> L0Result<()> {
        let groups = a.groups()?;
        let tag = if a.batch_m == 1 {
            "integral_constantIbLb0EEE"
        } else {
            "integral_constantIbLb1EEE"
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_depth_norm", tag]),
            2d((36, 1), (1, groups)),
            [i32: a.n_out, i32: a.hidden, opt: a.norm0, opt: a.norm1, opt: a.norm2,
             opt: a.out0, opt: a.out1, opt: a.out2, ptr: a.x, opt: a.blocks, opt: a.partial_out,
             opt: a.queries, i32: a.n_blocks, u64: (a.batch_m as u64) * (a.hidden as u64),
             f32: 1.0f32 / (a.hidden as f32), f32: a.eps, f32: 1.0f32 / (a.hidden as f32).sqrt()]
        )
    }

    /// 4-stage cross-pass controller for loop passes `1..2` (`hidden == 2304`).
    pub fn inkling_controller_v2<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: &ControllerV2Args,
    ) -> L0Result<()> {
        let total_groups = a.groups()?;
        let cat_dim = 2 * a.hidden;
        let inv_hidden = 1.0f32 / (a.hidden as f32);
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_controller_v2", "nd_itemILi2EEEE_"]),
            2d((36, 1), (1, total_groups)),
            [i32: a.n_streams, i32: a.hidden, ptr: a.x0, opt: a.x1, opt: a.x2, ptr: a.cp_q0, opt: a.cp_q1,
             opt: a.cp_q2, ptr: a.saved, ptr: a.prior_last, f32: 1.0f32 / (a.hidden as f32).sqrt(),
             f32: inv_hidden, f32: a.eps, ptr: a.msg_scratch, ptr: a.cat_scratch, i32: cat_dim]
        )?;
        let batched = a.batch_m > 1;
        let tail = if batched {
            "launch_controller_v2_tail_2304ILb1EE"
        } else {
            "launch_controller_v2_tail_2304ILb0EE"
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE_"]),
            2d((16, 1), (32, total_groups)),
            [if batched => { i32: a.n_streams }, ptr: a.cat_scratch, i32: cat_dim, ptr: a.w_down,
             i32: cat_dim / 8, ptr: a.d_scratch]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE0_"]),
            2d((4, 1), ((a.hidden / 32) as u32, total_groups)),
            [i32: a.n_streams, i32: a.hidden, ptr: a.w_up_forget, ptr: a.w_up_gain, ptr: a.d_scratch,
             ptr: a.x0, opt: a.x1, opt: a.x2, ptr: a.out0, opt: a.out1, opt: a.out2, ptr: a.msg_scratch]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE1_"]),
            2d((36, 1), (1, total_groups)),
            [if batched => { i32: a.n_streams, i32: a.hidden }, ptr: a.norm0, opt: a.norm1, opt: a.norm2,
             ptr: a.out0, opt: a.out1, opt: a.out2, f32: inv_hidden, f32: a.eps]
        )
    }

    /// Fused 3-stream `W4A16_G128` GEMV for QRGS + K + V.
    pub fn inkling_qrgs_kv_w4a16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        in_q: u64,
        in_k: u64,
        in_v: u64,
        qrgs_w: u64,
        qrgs_s: u64,
        wk_w: u64,
        wk_s: u64,
        wv_w: u64,
        wv_s: u64,
        qrgs_out: u64,
        k_out: u64,
        v_out: u64,
        qrgs_rows: i32,
        kv_dim: i32,
        hidden: i32,
    ) -> L0Result<()> {
        let (qrgs_tiles, kv_tiles) = (qrgs_rows / 16, kv_dim / 16);
        let total_tiles = qrgs_tiles + 2 * kv_tiles;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_qrgs_kv_w4a16"]),
            1d(12, (total_tiles + 3) / 4),
            [i32: total_tiles, ptr: in_q, ptr: qrgs_w, ptr: qrgs_s, ptr: qrgs_out, i32: qrgs_tiles,
             i32: kv_tiles, ptr: in_k, ptr: wk_w, ptr: wk_s, ptr: k_out, ptr: in_v, ptr: wv_w,
             ptr: wv_s, ptr: v_out, i32: hidden / 128]
        )
    }

    /// Fused Q/R L2-clip*tau + K/V sconv4 + K L2-clip + V RMSNorm + `Q8_0` KV store.
    pub fn inkling_attn_prep_store_q8<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        a: &AttnPrepStoreQ8Args,
    ) -> L0Result<()> {
        let tag = if a.is_global {
            "launch_inkling_attn_prep_store_q8_implILb1EE"
        } else {
            "launch_inkling_attn_prep_store_q8_implILb0EE"
        };
        let r_wgs = (a.num_heads + 3) / 4;
        let total_wgs = (a.num_heads + r_wgs + 2 * a.num_kv_heads) as u32;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tag]), 2d((4, 1), (1, total_wgs)),
            [opt: a.pos_dev, i32: a.pos_imm, i32: a.num_heads, i32: a.head_dim, ptr: a.qrgs,
             ptr: a.q_clip_scale, f32: a.qk_clip, i32: r_wgs, i32: a.d_rel, i32: a.num_heads * a.head_dim,
             ptr: a.rel_clip_scale, f32: a.rel_clip, i32: a.num_kv_heads, ptr: a.k_proj, ptr: a.v_proj,
             ptr: a.k_sconv_w, ptr: a.v_sconv_w, opt: a.k_sconv_proj, opt: a.v_sconv_proj, opt: a.in_k,
             opt: a.in_v, ptr: a.k_ring, ptr: a.v_ring, ptr: a.k_cache, ptr: a.v_cache, ptr: a.k_scales,
             ptr: a.v_scales, if a.is_global => { i32: a.hidden },
             i32: a.num_kv_heads * a.head_dim, f32: a.eps, i32: a.max_kv_slots]
        )
    }

    /// Fused O-projection `W4A16_G128` GEMV + post-attention static 4-tap sconv + optional residual add.
    pub fn inkling_o_proj_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        o_w: u64,
        o_s: u64,
        w_static: u64,
        ring: u64,
        res_in: Option<u64>,
        out: u64,
        hidden: i32,
        q_dim: i32,
        pos_imm: i32,
        pos_dev: Option<u64>,
    ) -> L0Result<()> {
        let num_n_tiles = hidden / 16;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_o_proj_sconv_res"]),
            1d(12, (num_n_tiles + 1) / 2),
            [i32: q_dim / 128, i32: num_n_tiles, ptr: o_w, ptr: o_s, ptr: x, opt: pos_dev,
             i32: pos_imm, ptr: ring, i32: hidden, ptr: w_static, opt: res_in, ptr: out]
        )
    }

    /// Inkling-2-Mini MoE sigmoid router + top-k (+ optional dynamic top-p truncation).
    pub fn inkling_moe_router_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        router_weight: u64,
        router_bias: Option<u64>,
        out_expert_ids: u64,
        out_expert_weights: u64,
        num_experts: i32,
        hidden: i32,
        top_k: i32,
        route_scale: f32,
        logits_scratch: u64,
        batch_m: i32,
        top_p: f32,
        min_k: i32,
        k_eff_accum: Option<u64>,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (hidden % 256) == 0 && num_experts == 128 && top_k == 8 && batch_m > 0,
            "inkling_moe_router_topk invalid dims: E={num_experts}, H={hidden}, top_k={top_k}, m={batch_m}"
        );
        let (num_wgs, batched) = ((num_experts + 3) / 4, batch_m > 1);
        let k1_tag = if batched {
            "integral_constantIbLb1EEE"
        } else {
            "integral_constantIbLb0EEE"
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", k1_tag]),
            1d(16, batch_m * num_wgs),
            [if batched => { i32: num_wgs }, ptr: x, i32: hidden, i32: num_experts,
             ptr: router_weight, i32: hidden / 4, ptr: logits_scratch]
        )?;
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", "nd_itemILi1EEEE0_"]),
            1d(1, batch_m),
            [ptr: logits_scratch, opt: router_bias, f32: top_p, i32: min_k, f32: route_scale,
             ptr: out_expert_ids, ptr: out_expert_weights, opt: k_eff_accum]
        )
    }

    /// MoE active-expert Gate+Up+softcapped SwiGLU (`M=1`).
    pub fn inkling_moe_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        experts_qw: u64,
        experts_sc: u64,
        active_expert_ids: u64,
        out_mid: u64,
        num_active: i32,
        inter: i32,
        hidden: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> L0Result<()> {
        let (num_tiles, num_k_groups) = (inter / 16, hidden / 128);
        let total_tiles = num_active * num_tiles;
        let split_k = if total_tiles <= 1024 && num_k_groups >= 8 {
            2
        } else {
            1
        };
        let sym = format!("launch_inkling_moe_gate_up_swiglu_implILi{split_k}EE");
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[&sym]), schemas(schemas),
            1d(8 * split_k, (total_tiles + 7) / 8),
            [i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_k_groups, ptr: experts_qw,
             u64s(schemas): W4A16G128Spec::qweight_u32_count((2 * inter) as usize, hidden as usize) as u64,
             ptr: experts_sc,
             u64s(schemas): W4A16G128Spec::scale_f16_count((2 * inter) as usize, hidden as usize) as u64,
             ptr: x, f32: gate_cap, f32: up_cap, ptr: out_mid, i32: inter]
        )
    }

    /// Fused MoE active-expert down-proj + post-MLP static 4-tap sconv + residual add.
    pub fn inkling_moe_down_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        active_expert_ids: u64,
        active_expert_weights: u64,
        w_static: u64,
        ring: u64,
        res_in: Option<u64>,
        out: u64,
        num_active: i32,
        hidden: i32,
        inter: i32,
        pos_imm: i32,
        pos_dev: Option<u64>,
    ) -> L0Result<()> {
        let num_n_tiles = hidden / 16;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_moe_down_sconv_res"]),
            schemas(schemas), 1d(16, (num_n_tiles + 1) / 2),
            [i32: num_n_tiles, i32: inter / 128, i32: num_active, ptr: active_expert_ids,
             ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
             u64s(schemas): W4A16G128Spec::qweight_u32_count(hidden as usize, inter as usize) as u64,
             ptr: experts_sc,
             u64s(schemas): W4A16G128Spec::scale_f16_count(hidden as usize, inter as usize) as u64,
             opt: pos_dev, i32: pos_imm, ptr: ring, i32: hidden, ptr: w_static, opt: res_in, ptr: out]
        )
    }

    /// Fused FP16 logits -> optional softcapped FP32 write + exact 2-stage GPU argmax.
    pub fn inkling_f16_softcap_argmax<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        logits_f16: u64,
        logits_f32_out: Option<u64>,
        out_token: u64,
        draft_vocab_map: Option<u64>,
        argmax_vals: u64,
        argmax_idxs: u64,
        active_vocab: i32,
        argmax_vocab: i32,
        softcap: f32,
    ) -> L0Result<()> {
        let (do_softcap, write_f32) = (softcap > 0.0, logits_f32_out.is_some());
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE_"]),
            1d(16, 64),
            [i32: if write_f32 { active_vocab } else { argmax_vocab }, ptr: logits_f16, bool: do_softcap,
             f32: if do_softcap { 1.0f32 / softcap } else { 0.0f32 }, f32: softcap, bool: write_f32,
             opt: logits_f32_out, i32: argmax_vocab, ptr: argmax_vals, ptr: argmax_idxs]
        )?;
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE0_"]),
            1d(1, 1),
            [ptr: argmax_vals, ptr: argmax_idxs, ptr: out_token, opt: draft_vocab_map]
        )
    }

    /// Standalone GPU static 4-tap `sconv` + optional residual add for batched `[batch_m, hidden]` FP16.
    pub fn inkling_sconv_res_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        cur_in: u64,
        w_static: u64,
        ring: u64,
        res_in: Option<u64>,
        out: u64,
        hidden: i32,
        batch_m: i32,
        pos_imm: i32,
        pos_dev: Option<u64>,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            hidden > 0 && (hidden % 16) == 0 && batch_m > 0,
            "inkling_sconv_res_batched invalid dims: H={hidden}, m={batch_m}"
        );
        let num_tiles = hidden / 16;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_sconv_res_batched"]),
            1d(16, (num_tiles + 15) / 16),
            [i32: num_tiles, opt: pos_dev, i32: pos_imm, ptr: w_static, i32: hidden, ptr: ring,
             i32: batch_m, ptr: cur_in, opt: res_in, ptr: out]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_norm_requires_only_active_outputs_and_queried_history() {
        let mut args = DepthNormArgs {
            x: 1,
            hidden: INKLING_HIDDEN,
            n_out: 1,
            batch_m: 1,
            ..Default::default()
        };
        assert!(args.groups().is_err());
        args.out0 = Some(2);
        args.n_blocks = 1;
        assert_eq!(args.groups().unwrap(), 1);
        args.queries = Some(3);
        assert!(args.groups().is_err());
        args.blocks = Some(4);
        args.n_out = 3;
        args.out1 = Some(0);
        args.out2 = Some(5);
        assert!(args.groups().is_err());
        args.out1 = Some(6);
        assert_eq!(args.groups().unwrap(), 3);
        args.n_out = 4;
        assert!(args.groups().is_err());
    }

    #[test]
    fn controller_requires_each_active_input_query_and_output_but_not_norms() {
        let mut args = ControllerV2Args {
            hidden: INKLING_HIDDEN,
            n_streams: 1,
            batch_m: 2,
            x0: 1,
            cp_q0: 2,
            out0: 3,
            saved: 4,
            prior_last: 5,
            w_down: 6,
            w_up_forget: 7,
            w_up_gain: 8,
            msg_scratch: 9,
            cat_scratch: 10,
            d_scratch: 11,
            ..Default::default()
        };
        assert_eq!(args.groups().unwrap(), 2);
        args.n_streams = 3;
        args.x1 = Some(12);
        args.x2 = Some(13);
        args.cp_q1 = Some(14);
        args.out1 = Some(15);
        args.out2 = Some(16);
        assert!(args.groups().is_err());
        args.cp_q2 = Some(17);
        assert_eq!(args.groups().unwrap(), 6);
        args.x1 = None;
        assert!(args.groups().is_err());
        args.x1 = Some(12);
        args.out2 = Some(0);
        assert!(args.groups().is_err());
    }
}
