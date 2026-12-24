//! Sliding-window attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) and Inkling-2-Mini /
//! DSpark looped-depth ESIMD (`esimd_loop_ops.cpp.o`) launchers.

use xedeek_core::quant::w4a16::W4A16G128Spec;

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::pack::pod_abi::{
    InklingAttnPrepStoreQ8Params, InklingControllerV2Params, InklingDepthNormParams,
    InklingMoeRouterTopkParams, InklingQrgsKvW4a16Params, MoeDownSconvResParams,
    SwaAttnDecodeParams, SwaAttnVerifyParams,
};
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

    /// Typed arguments for [`LoopKernels::inkling_qrgs_kv_w4a16`].
    pub struct InklingQrgsKvW4a16Args {
        "Query stream input `[hidden]` FP16." in_q: u64,
        "Key stream input `[hidden]` FP16." in_k: u64,
        "Value stream input `[hidden]` FP16." in_v: u64,
        "Combined QRGS `W4A16_G128` weights." qrgs_w: u64,
        "Combined QRGS FP16 group scales." qrgs_s: u64,
        "Key projection `W4A16_G128` weights." wk_w: u64,
        "Key projection FP16 group scales." wk_s: u64,
        "Value projection `W4A16_G128` weights." wv_w: u64,
        "Value projection FP16 group scales." wv_s: u64,
        "Combined QRGS output buffer." qrgs_out: u64,
        "Projected K output buffer." k_out: u64,
        "Projected V output buffer." v_out: u64,
        "QRGS output row count (`% 16 == 0`)." qrgs_rows: i32,
        "KV projection width (`% 16 == 0`)." kv_dim: i32,
        "Model hidden dimension (`% 128 == 0`)." hidden: i32,
    }

    /// Typed arguments for [`LoopKernels::inkling_o_proj_sconv_res`].
    pub struct InklingOProjSconvResArgs {
        "Attention output activations `[q_dim]` FP16." x: u64,
        "O-projection `W4A16_G128` weights." o_w: u64,
        "O-projection FP16 group scales." o_s: u64,
        "Static 4-tap sconv weights." w_static: u64,
        "Static 4-tap sconv 16-slot ring buffer." ring: u64,
        "Optional residual input `[hidden]` FP16." res_in: Option<u64>,
        "Output buffer `[hidden]` FP16." out: u64,
        "Model hidden dimension (`% 16 == 0`)." hidden: i32,
        "Query projection width (`% 128 == 0`)." q_dim: i32,
        "Immediate token position (used when `pos_dev` is `None`)." pos_imm: i32,
        "Optional device-side token position override." pos_dev: Option<u64>,
    }

    /// Typed arguments for [`LoopKernels::inkling_moe_router_topk`].
    pub struct InklingMoeRouterTopkArgs {
        "Input hidden states `[batch_m, hidden]` FP16." x: u64,
        "Router weight matrix `[num_experts, hidden]`." router_weight: u64,
        "Optional router bias vector `[num_experts]`." router_bias: Option<u64>,
        "Output selected expert IDs `[batch_m, top_k]`." out_expert_ids: u64,
        "Output selected expert weights `[batch_m, top_k]`." out_expert_weights: u64,
        "Total experts (`128`)." num_experts: i32,
        "Model hidden dimension (`% 256 == 0`)." hidden: i32,
        "Top-k experts per token (`8`)." top_k: i32,
        "Routing weight scale multiplier." route_scale: f32,
        "Scratch router logits buffer." logits_scratch: u64,
        "Batch token count (`batch_m > 0`)." batch_m: i32,
        "Dynamic top-p threshold (`0.0` = disabled)." top_p: f32,
        "Minimum active experts under top-p truncation." min_k: i32,
        "Optional effective-k telemetry accumulator." k_eff_accum: Option<u64>,
    }

    /// Typed arguments for [`LoopKernels::inkling_moe_gate_up_swiglu`].
    pub struct InklingMoeGateUpSwigluArgs {
        "Input hidden states `[hidden]` FP16." x: u64,
        "Packed `W4A16_G128` expert gate+up weights." experts_qw: u64,
        "Expert FP16 group scales." experts_sc: u64,
        "Active expert IDs `[num_active]`." active_expert_ids: u64,
        "Output intermediate activations `[num_active, inter]` FP16." out_mid: u64,
        "Active expert count." num_active: i32,
        "Intermediate width (`% 16 == 0`)." inter: i32,
        "Hidden width (`% 128 == 0`)." hidden: i32,
        "Gate softcap value." gate_cap: f32,
        "Up softcap value." up_cap: f32,
    }

    /// Typed arguments for [`LoopKernels::inkling_moe_down_sconv_res`].
    pub struct InklingMoeDownSconvResArgs {
        "Input intermediate activations `[num_active, inter]` FP16." x_mid: u64,
        "Packed `W4A16_G128` expert down weights." experts_qw: u64,
        "Expert FP16 group scales." experts_sc: u64,
        "Active expert IDs `[num_active]`." active_expert_ids: u64,
        "Active expert routing weights `[num_active]` FP32." active_expert_weights: u64,
        "Static 4-tap sconv weights." w_static: u64,
        "Static 4-tap sconv 16-slot ring buffer." ring: u64,
        "Optional residual input `[hidden]` FP16." res_in: Option<u64>,
        "Output hidden states `[hidden]` FP16." out: u64,
        "Active expert count." num_active: i32,
        "Model hidden dimension (`% 16 == 0`)." hidden: i32,
        "Intermediate width (`% 128 == 0`)." inter: i32,
        "Immediate token position (used when `pos_dev` is `None`)." pos_imm: i32,
        "Optional device-side token position override." pos_dev: Option<u64>,
    }

    /// Typed arguments for [`LoopKernels::inkling_f16_softcap_argmax`].
    pub struct InklingF16SoftcapArgmaxArgs {
        "Input FP16 logits `[active_vocab]`." logits_f16: u64,
        "Optional FP32 softcapped logits output buffer." logits_f32_out: Option<u64>,
        "Output argmax token ID pointer." out_token: u64,
        "Optional draft-to-target vocabulary map." draft_vocab_map: Option<u64>,
        "Stage-1 argmax scratch values." argmax_vals: u64,
        "Stage-1 argmax scratch indices." argmax_idxs: u64,
        "Total active vocabulary size written when `logits_f32_out` is `Some`." active_vocab: i32,
        "Unpadded vocabulary range considered for argmax." argmax_vocab: i32,
        "Logit softcap threshold (`<= 0.0` = disabled)." softcap: f32,
    }

    /// Typed arguments for [`LoopKernels::inkling_sconv_res_batched`].
    pub struct InklingSconvResBatchedArgs {
        "Input activations `[batch_m, hidden]` FP16." cur_in: u64,
        "Static 4-tap sconv weights." w_static: u64,
        "Static 4-tap sconv 16-slot ring buffer." ring: u64,
        "Optional residual input `[batch_m, hidden]` FP16." res_in: Option<u64>,
        "Output activations `[batch_m, hidden]` FP16." out: u64,
        "Model hidden dimension (`> 0`, `% 16 == 0`)." hidden: i32,
        "Batch token count (`batch_m > 0`)." batch_m: i32,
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
        let params = SwaAttnDecodeParams {
            q_in: b.q_in,
            r_in: b.r_in.unwrap_or(0),
            gate_in: b.gate_in.unwrap_or(0),
            k_cache: b.k_cache,
            v_cache: b.v_cache,
            k_scales: b.q8_scales.map_or(0, |s| s.0),
            v_scales: b.q8_scales.map_or(0, |s| s.1),
            q_clip_scale: b.q_clip_scale.unwrap_or(0),
            rel_logits_proj: b.rel_logits_proj.unwrap_or(0),
            rel_clip_scale: b.rel_clip_scale.unwrap_or(0),
            sinks: b.sinks.unwrap_or(0),
            out: b.out,
            pos_dev: pos_dev.unwrap_or(0),
            slot_stride: plan.slot_stride,
            scale_slot_stride: if is_q8 { p.num_kv_heads as u64 } else { 0 },
            gqa_ratio: plan.gqa_ratio,
            pos_imm: p.pos,
            win_len_imm: plan.win_len,
            start_t_imm: p.kv_len - plan.win_len,
            swa_window: p.swa_window,
            d_rel: p.d_rel,
            max_kv_slots: p.max_kv_slots,
            rel_ext: plan.rel_ext,
            num_buckets: plan.num_buckets,
            is_local: u32::from(plan.is_local),
            is_global: u32::from(p.is_global),
            attn_scale_imm: plan.attn_scale,
            inv_log_floor: plan.inv_log_floor,
            inv_sqrt_d: plan.inv_sqrt_d,
            qk_clip: p.qk_clip,
            rel_clip: p.rel_clip,
        };
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, p.num_heads as u32)),
            [pod: &params.to_le_bytes()],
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
        let params = SwaAttnVerifyParams {
            q_in: b.q_in,
            r_in: b.r_in.unwrap_or(0),
            gate_in: b.gate_in.unwrap_or(0),
            k_cache: b.k_cache,
            v_cache: b.v_cache,
            k_scales: b.q8_scales.map_or(0, |s| s.0),
            v_scales: b.q8_scales.map_or(0, |s| s.1),
            q_clip_scale: b.q_clip_scale.unwrap_or(0),
            rel_logits_proj: b.rel_logits_proj.unwrap_or(0),
            rel_clip_scale: b.rel_clip_scale.unwrap_or(0),
            sinks: b.sinks.unwrap_or(0),
            out: b.out,
            slot_stride: plan.slot_stride,
            scale_slot_stride: if is_q8 { p.num_kv_heads as u64 } else { 0 },
            out_tok_stride: (p.num_heads as u64) * 128,
            num_heads: p.num_heads,
            gqa_ratio: plan.gqa_ratio,
            pos_start: p.pos,
            swa_window: p.swa_window,
            q_stride: a.q_stride,
            r_stride: a.r_stride,
            gate_stride: a.gate_stride,
            sinks_stride: a.sinks_stride,
            d_rel: p.d_rel,
            max_kv_slots: p.max_kv_slots,
            rel_ext: plan.rel_ext,
            num_buckets: plan.num_buckets,
            is_local: u32::from(plan.is_local),
            is_global: u32::from(p.is_global),
            inv_log_floor: plan.inv_log_floor,
            inv_sqrt_d: plan.inv_sqrt_d,
            qk_clip: p.qk_clip,
            rel_clip: p.rel_clip,
        };
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, (a.m as u32) * (p.num_heads as u32))),
            [pod: &params.to_le_bytes()],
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
        let params = InklingDepthNormParams {
            x: a.x,
            blocks: a.blocks.unwrap_or(0),
            queries: a.queries.unwrap_or(0),
            norm0: a.norm0.unwrap_or(0),
            norm1: a.norm1.unwrap_or(0),
            norm2: a.norm2.unwrap_or(0),
            out0: a.out0.unwrap_or(0),
            out1: a.out1.unwrap_or(0),
            out2: a.out2.unwrap_or(0),
            partial_out: a.partial_out.unwrap_or(0),
            blk_stride: (a.batch_m as u64) * (a.hidden as u64),
            n_blocks: a.n_blocks,
            n_out: a.n_out,
            hidden: a.hidden,
            chunks: a.hidden / 32,
            inv_hidden: 1.0f32 / (a.hidden as f32),
            inv_sqrt_hidden: 1.0f32 / (a.hidden as f32).sqrt(),
            eps: a.eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_depth_norm", tag]),
            2d((36, 1), (1, groups)),
            [pod: &params.to_le_bytes()]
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
        let params = InklingControllerV2Params {
            x0: a.x0,
            x1: a.x1.unwrap_or(0),
            x2: a.x2.unwrap_or(0),
            saved: a.saved,
            prior_last: a.prior_last,
            cp_q0: a.cp_q0,
            cp_q1: a.cp_q1.unwrap_or(0),
            cp_q2: a.cp_q2.unwrap_or(0),
            w_down: a.w_down,
            w_up_forget: a.w_up_forget,
            w_up_gain: a.w_up_gain,
            norm0: a.norm0,
            norm1: a.norm1.unwrap_or(0),
            norm2: a.norm2.unwrap_or(0),
            out0: a.out0,
            out1: a.out1.unwrap_or(0),
            out2: a.out2.unwrap_or(0),
            msg_scratch: a.msg_scratch,
            cat_scratch: a.cat_scratch,
            d_scratch: a.d_scratch,
            n_streams: a.n_streams,
            hidden: a.hidden,
            cat_dim,
            k_slice: cat_dim / 8,
            chunks: a.hidden / 32,
            inv_hidden: 1.0f32 / (a.hidden as f32),
            inv_sqrt_hidden: 1.0f32 / (a.hidden as f32).sqrt(),
            eps: a.eps,
        };
        let bytes = params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_controller_v2", "nd_itemILi2EEEE_"]),
            2d((36, 1), (1, total_groups)),
            [pod: &bytes]
        )?;
        let tail = if a.batch_m > 1 {
            "launch_controller_v2_tail_2304ILb1EE"
        } else {
            "launch_controller_v2_tail_2304ILb0EE"
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE_"]),
            2d((16, 1), (32, total_groups)),
            [pod: &bytes]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE0_"]),
            2d((4, 1), ((a.hidden / 32) as u32, total_groups)),
            [pod: &bytes]
        )?;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tail, "nd_itemILi2EEEE1_"]),
            2d((36, 1), (1, total_groups)),
            [pod: &bytes]
        )
    }

    /// Fused 3-stream `W4A16_G128` GEMV for QRGS + K + V.
    pub fn inkling_qrgs_kv_w4a16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingQrgsKvW4a16Args,
    ) -> L0Result<()> {
        let (qrgs_tiles, kv_tiles) = (p.qrgs_rows / 16, p.kv_dim / 16);
        let total_tiles = qrgs_tiles + 2 * kv_tiles;
        let params = InklingQrgsKvW4a16Params {
            in_q: p.in_q,
            in_k: p.in_k,
            in_v: p.in_v,
            qrgs_w: p.qrgs_w,
            qrgs_s: p.qrgs_s,
            wk_w: p.wk_w,
            wk_s: p.wk_s,
            wv_w: p.wv_w,
            wv_s: p.wv_s,
            qrgs_out: p.qrgs_out,
            k_out: p.k_out,
            v_out: p.v_out,
            qrgs_tiles,
            kv_tiles,
            total_tiles,
            num_k_groups: p.hidden / 128,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_qrgs_kv_w4a16"]),
            1d(12, (total_tiles + 3) / 4),
            [pod: &params.to_le_bytes()]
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
        let params = InklingAttnPrepStoreQ8Params {
            qrgs: a.qrgs,
            k_proj: a.k_proj,
            v_proj: a.v_proj,
            in_k: a.in_k.unwrap_or(0),
            in_v: a.in_v.unwrap_or(0),
            k_sconv_w: a.k_sconv_w,
            v_sconv_w: a.v_sconv_w,
            k_sconv_proj: a.k_sconv_proj.unwrap_or(0),
            v_sconv_proj: a.v_sconv_proj.unwrap_or(0),
            k_ring: a.k_ring,
            v_ring: a.v_ring,
            q_clip_scale: a.q_clip_scale,
            rel_clip_scale: a.rel_clip_scale,
            k_cache: a.k_cache,
            k_scales: a.k_scales,
            v_cache: a.v_cache,
            v_scales: a.v_scales,
            pos_dev: a.pos_dev.unwrap_or(0),
            num_heads: a.num_heads,
            num_kv_heads: a.num_kv_heads,
            head_dim: a.head_dim,
            d_rel: a.d_rel,
            r_wgs,
            q_dim: a.num_heads * a.head_dim,
            kv_dim: a.num_kv_heads * a.head_dim,
            hidden: a.hidden,
            max_kv_slots: a.max_kv_slots,
            pos_imm: a.pos_imm,
            qk_clip: a.qk_clip,
            rel_clip: a.rel_clip,
            eps: a.eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[tag]), 2d((4, 1), (1, total_wgs)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Fused O-projection `W4A16_G128` GEMV + post-attention static 4-tap sconv + optional residual add.
    pub fn inkling_o_proj_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingOProjSconvResArgs,
    ) -> L0Result<()> {
        let num_n_tiles = p.hidden / 16;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_o_proj_sconv_res"]),
            1d(12, (num_n_tiles + 1) / 2),
            [i32: p.q_dim / 128, i32: num_n_tiles, ptr: p.o_w, ptr: p.o_s, ptr: p.x, opt: p.pos_dev,
             i32: p.pos_imm, ptr: p.ring, i32: p.hidden, ptr: p.w_static, opt: p.res_in, ptr: p.out]
        )
    }

    /// Inkling-2-Mini MoE sigmoid router + top-k (+ optional dynamic top-p truncation).
    pub fn inkling_moe_router_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingMoeRouterTopkArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (p.hidden % 256) == 0 && p.num_experts == 128 && p.top_k == 8 && p.batch_m > 0,
            "inkling_moe_router_topk invalid dims: E={}, H={}, top_k={}, m={}",
            p.num_experts,
            p.hidden,
            p.top_k,
            p.batch_m
        );
        let (num_wgs, batched) = ((p.num_experts + 3) / 4, p.batch_m > 1);
        let k1_tag = if batched {
            "integral_constantIbLb1EEE"
        } else {
            "integral_constantIbLb0EEE"
        };
        let params = InklingMoeRouterTopkParams {
            x: p.x,
            router_weight: p.router_weight,
            router_bias: p.router_bias.unwrap_or(0),
            logits_scratch: p.logits_scratch,
            out_expert_ids: p.out_expert_ids,
            out_expert_weights: p.out_expert_weights,
            k_eff_accum: p.k_eff_accum.unwrap_or(0),
            num_wgs,
            num_experts: p.num_experts,
            hidden: p.hidden,
            k_slice: p.hidden / 4,
            top_k: p.top_k,
            min_k: p.min_k,
            top_p: p.top_p,
            route_scale: p.route_scale,
        };
        let pod = params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", k1_tag]),
            1d(16, p.batch_m * num_wgs),
            [pod: &pod]
        )?;
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", "nd_itemILi1EEEE0_"]),
            1d(1, p.batch_m),
            [pod: &pod]
        )
    }

    /// MoE active-expert Gate+Up+softcapped SwiGLU (`M=1`).
    pub fn inkling_moe_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingMoeGateUpSwigluArgs,
    ) -> L0Result<()> {
        let (num_tiles, num_k_groups) = (p.inter / 16, p.hidden / 128);
        let total_tiles = p.num_active * num_tiles;
        let split_k = if total_tiles <= 1024 && num_k_groups >= 8 {
            2
        } else {
            1
        };
        let sym = format!("launch_inkling_moe_gate_up_swiglu_implILi{split_k}EE");
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &[&sym]),
            1d(8 * split_k, (total_tiles + 7) / 8),
            [i32: num_tiles, i32: total_tiles, ptr: p.active_expert_ids, i32: num_k_groups, ptr: p.experts_qw,
             u64: W4A16G128Spec::qweight_u32_count((2 * p.inter) as usize, p.hidden as usize) as u64,
             ptr: p.experts_sc,
             u64: W4A16G128Spec::scale_f16_count((2 * p.inter) as usize, p.hidden as usize) as u64,
             ptr: p.x, f32: p.gate_cap, f32: p.up_cap, ptr: p.out_mid, i32: p.inter]
        )
    }

    /// Fused MoE active-expert down-proj + post-MLP static 4-tap sconv + residual add.
    pub fn inkling_moe_down_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingMoeDownSconvResArgs,
    ) -> L0Result<()> {
        let num_n_tiles = p.hidden / 16;
        let params = MoeDownSconvResParams {
            x_mid: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            experts_global_scales: 0,
            active_expert_ids: p.active_expert_ids,
            active_expert_weights: p.active_expert_weights,
            w_static: p.w_static,
            ring: p.ring,
            res_in: p.res_in.unwrap_or(0),
            out: p.out,
            pos_dev: p.pos_dev.unwrap_or(0),
            expert_qw_stride: W4A16G128Spec::qweight_u32_count(p.hidden as usize, p.inter as usize)
                as u64,
            expert_sc_stride: W4A16G128Spec::scale_f16_count(p.hidden as usize, p.inter as usize)
                as u64,
            num_k_groups: p.inter / 128,
            num_n_tiles,
            num_active: p.num_active,
            hidden: p.hidden,
            inter: p.inter,
            pos_imm: p.pos_imm,
        };
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_moe_down_sconv_res"]),
            1d(16, (num_n_tiles + 1) / 2),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Fused FP16 logits -> optional softcapped FP32 write + exact 2-stage GPU argmax.
    pub fn inkling_f16_softcap_argmax<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingF16SoftcapArgmaxArgs,
    ) -> L0Result<()> {
        let (do_softcap, write_f32) = (p.softcap > 0.0, p.logits_f32_out.is_some());
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE_"]),
            1d(16, 64),
            [i32: if write_f32 { p.active_vocab } else { p.argmax_vocab }, ptr: p.logits_f16, bool: do_softcap,
             f32: if do_softcap { 1.0f32 / p.softcap } else { 0.0f32 }, f32: p.softcap, bool: write_f32,
             opt: p.logits_f32_out, i32: p.argmax_vocab, ptr: p.argmax_vals, ptr: p.argmax_idxs]
        )?;
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_f16_softcap_argmax", "nd_itemILi1EEEE0_"]),
            1d(1, 1),
            [ptr: p.argmax_vals, ptr: p.argmax_idxs, ptr: p.out_token, opt: p.draft_vocab_map]
        )
    }

    /// Standalone GPU static 4-tap `sconv` + optional residual add for batched `[batch_m, hidden]` FP16.
    pub fn inkling_sconv_res_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingSconvResBatchedArgs,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.hidden > 0 && (p.hidden % 16) == 0 && p.batch_m > 0,
            "inkling_sconv_res_batched invalid dims: H={}, m={}",
            p.hidden,
            p.batch_m
        );
        let num_tiles = p.hidden / 16;
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_sconv_res_batched"]),
            1d(16, (num_tiles + 15) / 16),
            [i32: num_tiles, opt: p.pos_dev, i32: p.pos_imm, ptr: p.w_static, i32: p.hidden, ptr: p.ring,
             i32: p.batch_m, ptr: p.cur_in, opt: p.res_in, ptr: p.out]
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
