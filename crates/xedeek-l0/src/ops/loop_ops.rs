//! Sliding-window attention (`esimd_swa_attn.cpp.o`, `head_dim=128`) and Inkling-2-Mini /
//! DSpark looped-depth ESIMD (`esimd_loop_ops.cpp.o`) launchers.

use xedeek_core::quant::w4a16::W4A16G128Spec;

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::pack::pod_abi::{
    InklingAttnPrepStoreQ8Params, InklingControllerV2Params, InklingDepthNormParams,
    InklingMoeRouterTopkParams, InklingQrgsKvW4a16Params, MoeDownSconvResParams, MoeM1GateUpParams,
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

fn stream_groups(hidden: i32, batch_m: i32, count: i32, buffers: &[[u64; 3]]) -> L0Result<u32> {
    ensure_l0_arg!(
        hidden == INKLING_HIDDEN
            && (1..=3).contains(&count)
            && batch_m > 0
            && batch_m.checked_mul(count).is_some(),
        "Inkling invalid streams: hidden={hidden}, streams={count}, m={batch_m}"
    );
    // Each kernel indexes the first `count` pointers even when a stream has no norm weight.
    ensure_l0_arg!(
        buffers
            .iter()
            .all(|addresses| addresses[..count as usize].iter().all(|&p| p != 0)),
        "Inkling missing a required buffer for {count} active streams"
    );
    Ok((batch_m * count) as u32)
}

fn depth_norm_groups(p: &InklingDepthNormParams, batch_m: i32) -> L0Result<u32> {
    ensure_l0_arg!(
        p.x != 0
            && (0..=4).contains(&p.n_blocks)
            && (p.n_blocks == 0 || p.queries == 0 || p.blocks != 0),
        "inkling_depth_norm invalid input or block history: n_blocks={}",
        p.n_blocks
    );
    stream_groups(p.hidden, batch_m, p.n_out, &[[p.out0, p.out1, p.out2]])
}

fn controller_v2_groups(p: &InklingControllerV2Params, batch_m: i32) -> L0Result<u32> {
    ensure_l0_arg!(
        ![
            p.saved,
            p.prior_last,
            p.w_down,
            p.w_up_forget,
            p.w_up_gain,
            p.msg_scratch,
            p.cat_scratch,
            p.d_scratch
        ]
        .contains(&0),
        "inkling_controller_v2 missing state, weights or scratch buffers"
    );
    stream_groups(
        p.hidden,
        batch_m,
        p.n_streams,
        &[
            [p.x0, p.x1, p.x2],
            [p.cp_q0, p.cp_q1, p.cp_q2],
            [p.out0, p.out1, p.out2],
        ],
    )
}

struct SwaPlan {
    is_local: bool,
    win_len: i32,
    inv_sqrt_d: f32,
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
    #[expect(
        clippy::too_many_arguments,
        reason = "internal SWA decode/verify geometry planner"
    )]
    fn new(
        num_heads: i32,
        num_kv_heads: i32,
        is_global: bool,
        swa_window: i32,
        eff_kv_len: i32,
        d_rel: i32,
        rel_extent: i32,
        inv_log_floor: f32,
        has_proj_ptrs: bool,
        force_split_kv: i32,
    ) -> Self {
        let is_local = !is_global && swa_window > 0;
        let win_len = if is_local {
            eff_kv_len.min(swa_window)
        } else {
            eff_kv_len
        };
        let inv_sqrt_d = 1.0f32 / (128.0f32).sqrt();
        let log_mult = if is_global && win_len > 1 && inv_log_floor > 0.0 {
            ((win_len as f32).ln() * inv_log_floor).max(1.0)
        } else {
            1.0
        };
        let rel_ext = if rel_extent > 0 {
            rel_extent
        } else {
            swa_window
        };
        let use_proj = has_proj_ptrs && d_rel > 0 && rel_ext > 0;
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
            attn_scale: inv_sqrt_d * log_mult,
            rel_ext,
            use_proj,
            sk,
            sk_idx: HotKernel::inkling_sk_idx(sk).unwrap_or(0),
            gqa_ratio: num_heads / num_kv_heads,
            num_buckets: if d_rel > 0 { d_rel } else { rel_ext },
            slot_stride: (num_kv_heads as u64) * 128,
        }
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for sliding-window attention and looped-depth kernels.
    LoopKernels
);

impl LoopKernels<'_> {
    /// Launch single-token (`M=1`) sliding-window / relative-bias attention (FP16 or `Q8_0` KV).
    pub fn swa_attn_decode<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &SwaAttnDecodeParams,
        heads: (i32, i32),
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (num_heads, num_kv_heads) = heads;
        let kv_len = if p.win_len_imm > 0 {
            p.win_len_imm
        } else {
            p.pos_imm + 1
        };
        let is_q8 = p.k_scales != 0 || p.v_scales != 0;
        ensure_l0_arg!(
            num_heads > 0
                && num_kv_heads > 0
                && (num_heads % num_kv_heads) == 0
                && p.max_kv_slots > 0
                && (p.pos_dev != 0 || kv_len >= 0)
                && ((p.k_scales != 0) == (p.v_scales != 0)),
            "swa_attn_decode: invalid SwaAttnDecodeParams"
        );
        let is_global = p.is_global != 0;
        let plan = SwaPlan::new(
            num_heads,
            num_kv_heads,
            is_global,
            p.swa_window,
            kv_len,
            p.d_rel,
            p.rel_ext,
            p.inv_log_floor,
            p.r_in != 0 && p.rel_logits_proj != 0,
            force_split_kv,
        );
        let key = if is_q8 {
            HotKernel::SwaAttnDecodeQ8 {
                sk_idx: plan.sk_idx,
                use_proj: plan.use_proj,
            }
        } else {
            HotKernel::SwaAttnDecode {
                sk_idx: plan.sk_idx,
                use_proj: plan.use_proj,
            }
        };
        let mut params = *p;
        params.slot_stride = plan.slot_stride;
        params.scale_slot_stride = if is_q8 { num_kv_heads as u64 } else { 0 };
        params.gqa_ratio = plan.gqa_ratio;
        params.win_len_imm = plan.win_len;
        params.start_t_imm = kv_len - plan.win_len;
        params.rel_ext = plan.rel_ext;
        params.num_buckets = plan.num_buckets;
        params.is_local = u32::from(plan.is_local);
        params.is_global = u32::from(is_global);
        params.attn_scale_imm = plan.attn_scale;
        params.inv_sqrt_d = plan.inv_sqrt_d;
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, num_heads as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch batched causal sliding-window / relative-bias attention (FP16 or `Q8_0` KV).
    pub fn swa_attn_verify<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &SwaAttnVerifyParams,
        m_and_kv_heads: (i32, i32),
        force_split_kv: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, num_kv_heads) = m_and_kv_heads;
        let is_q8 = p.k_scales != 0 || p.v_scales != 0;
        ensure_l0_arg!(
            m > 0
                && p.num_heads > 0
                && num_kv_heads > 0
                && (p.num_heads % num_kv_heads) == 0
                && p.max_kv_slots > 0
                && ((p.k_scales != 0) == (p.v_scales != 0)),
            "swa_attn_verify: invalid SwaAttnVerifyParams or m"
        );
        let is_global = p.is_global != 0;
        let plan = SwaPlan::new(
            p.num_heads,
            num_kv_heads,
            is_global,
            p.swa_window,
            p.pos_start + m,
            p.d_rel,
            p.rel_ext,
            p.inv_log_floor,
            p.r_in != 0 && p.rel_logits_proj != 0,
            force_split_kv,
        );
        let key = if is_q8 {
            HotKernel::SwaAttnVerifyQ8 {
                sk_idx: plan.sk_idx,
                use_proj: plan.use_proj,
            }
        } else {
            HotKernel::SwaAttnVerify {
                sk_idx: plan.sk_idx,
                use_proj: plan.use_proj,
            }
        };
        let mut params = *p;
        params.slot_stride = plan.slot_stride;
        params.scale_slot_stride = if is_q8 { num_kv_heads as u64 } else { 0 };
        params.out_tok_stride = (p.num_heads as u64) * 128;
        params.gqa_ratio = plan.gqa_ratio;
        params.rel_ext = plan.rel_ext;
        params.num_buckets = plan.num_buckets;
        params.is_local = u32::from(plan.is_local);
        params.is_global = u32::from(is_global);
        params.inv_sqrt_d = plan.inv_sqrt_d;
        dispatch_kernel!(
            self.0, sink, hot: key, 2d((plan.sk as u32, 1), (1, (m as u32) * (p.num_heads as u32))),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Fused RMSNorm -> optional `partial_out` + multi-stream AttnRes depth attention + output RMSNorm.
    pub fn inkling_depth_norm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &InklingDepthNormParams,
        batch_m: i32,
    ) -> L0Result<()> {
        let groups = depth_norm_groups(p, batch_m)?;
        let tag = if batch_m == 1 {
            "integral_constantIbLb0EEE"
        } else {
            "integral_constantIbLb1EEE"
        };
        let mut params = *p;
        params.blk_stride = (batch_m as u64) * (p.hidden as u64);
        params.chunks = p.hidden / 32;
        params.inv_hidden = 1.0f32 / (p.hidden as f32);
        params.inv_sqrt_hidden = 1.0f32 / (p.hidden as f32).sqrt();
        params.pad = 0;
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
        p: &InklingControllerV2Params,
        batch_m: i32,
    ) -> L0Result<()> {
        let total_groups = controller_v2_groups(p, batch_m)?;
        let cat_dim = 2 * p.hidden;
        let mut params = *p;
        params.cat_dim = cat_dim;
        params.k_slice = cat_dim / 8;
        params.chunks = p.hidden / 32;
        params.inv_hidden = 1.0f32 / (p.hidden as f32);
        params.inv_sqrt_hidden = 1.0f32 / (p.hidden as f32).sqrt();
        let bytes = params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_controller_v2", "nd_itemILi2EEEE_"]),
            2d((36, 1), (1, total_groups)),
            [pod: &bytes]
        )?;
        let tail = if batch_m > 1 {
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
            2d((4, 1), ((p.hidden / 32) as u32, total_groups)),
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
        p: &InklingQrgsKvW4a16Params,
        qrgs_rows: i32,
        kv_dim: i32,
        hidden: i32,
    ) -> L0Result<()> {
        let (qrgs_tiles, kv_tiles) = (qrgs_rows / 16, kv_dim / 16);
        let total_tiles = qrgs_tiles + 2 * kv_tiles;
        let mut params = *p;
        params.qrgs_tiles = qrgs_tiles;
        params.kv_tiles = kv_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = hidden / 128;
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
        p: &InklingAttnPrepStoreQ8Params,
        is_global: bool,
    ) -> L0Result<()> {
        let tag = if is_global {
            "launch_inkling_attn_prep_store_q8_implILb1EE"
        } else {
            "launch_inkling_attn_prep_store_q8_implILb0EE"
        };
        let r_wgs = (p.num_heads + 3) / 4;
        let total_wgs = (p.num_heads + r_wgs + 2 * p.num_kv_heads) as u32;
        let mut params = *p;
        params.r_wgs = r_wgs;
        params.q_dim = p.num_heads * p.head_dim;
        params.kv_dim = p.num_kv_heads * p.head_dim;
        params.pad = 0;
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
        p: &InklingMoeRouterTopkParams,
        batch_m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (p.hidden % 256) == 0 && p.num_experts == 128 && p.top_k == 8 && batch_m > 0,
            "inkling_moe_router_topk invalid dims: E={}, H={}, top_k={}, m={batch_m}",
            p.num_experts,
            p.hidden,
            p.top_k
        );
        let (num_wgs, batched) = ((p.num_experts + 3) / 4, batch_m > 1);
        let k1_tag = if batched {
            "integral_constantIbLb1EEE"
        } else {
            "integral_constantIbLb0EEE"
        };
        let mut params = *p;
        params.num_wgs = num_wgs;
        params.k_slice = p.hidden / 4;
        let pod = params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink, esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", k1_tag]),
            1d(16, batch_m * num_wgs),
            [pod: &pod]
        )?;
        dispatch_kernel!(
            self.0, sink,
            esimd(KernelUnit::LoopOps, &["launch_inkling_moe_router_topk", "nd_itemILi1EEEE0_"]),
            1d(1, batch_m),
            [pod: &pod]
        )
    }

    /// MoE active-expert Gate+Up+softcapped SwiGLU (`M=1`).
    pub fn inkling_moe_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1GateUpParams,
        num_active: i32,
        hidden: i32,
    ) -> L0Result<()> {
        let (num_tiles, num_k_groups) = (p.inter / 16, hidden / 128);
        let total_tiles = num_active * num_tiles;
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
             u64: W4A16G128Spec::qweight_u32_count((2 * p.inter) as usize, hidden as usize) as u64,
             ptr: p.experts_sc,
             u64: W4A16G128Spec::scale_f16_count((2 * p.inter) as usize, hidden as usize) as u64,
             ptr: p.x, f32: p.act_p0, f32: p.act_p1, ptr: p.out_mid, i32: p.inter]
        )
    }

    /// Fused MoE active-expert down-proj + post-MLP static 4-tap sconv + residual add.
    pub fn inkling_moe_down_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownSconvResParams,
    ) -> L0Result<()> {
        let num_n_tiles = p.hidden / 16;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.expert_qw_stride =
            W4A16G128Spec::qweight_u32_count(p.hidden as usize, p.inter as usize) as u64;
        params.expert_sc_stride =
            W4A16G128Spec::scale_f16_count(p.hidden as usize, p.inter as usize) as u64;
        params.num_k_groups = p.inter / 128;
        params.num_n_tiles = num_n_tiles;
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
        let mut p = InklingDepthNormParams {
            x: 1,
            hidden: INKLING_HIDDEN,
            n_out: 1,
            ..Default::default()
        };
        assert!(depth_norm_groups(&p, 1).is_err());
        p.out0 = 2;
        p.n_blocks = 1;
        assert_eq!(depth_norm_groups(&p, 1).unwrap(), 1);
        p.queries = 3;
        assert!(depth_norm_groups(&p, 1).is_err());
        p.blocks = 4;
        p.n_out = 3;
        p.out1 = 0;
        p.out2 = 5;
        assert!(depth_norm_groups(&p, 1).is_err());
        p.out1 = 6;
        assert_eq!(depth_norm_groups(&p, 1).unwrap(), 3);
        p.n_out = 4;
        assert!(depth_norm_groups(&p, 1).is_err());
    }

    #[test]
    fn controller_requires_each_active_input_query_and_output_but_not_norms() {
        let mut p = InklingControllerV2Params {
            hidden: INKLING_HIDDEN,
            n_streams: 1,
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
        assert_eq!(controller_v2_groups(&p, 2).unwrap(), 2);
        p.n_streams = 3;
        p.x1 = 12;
        p.x2 = 13;
        p.cp_q1 = 14;
        p.out1 = 15;
        p.out2 = 16;
        assert!(controller_v2_groups(&p, 2).is_err());
        p.cp_q2 = 17;
        assert_eq!(controller_v2_groups(&p, 2).unwrap(), 6);
        p.x1 = 0;
        assert!(controller_v2_groups(&p, 2).is_err());
        p.x1 = 12;
        p.out2 = 0;
        assert!(controller_v2_groups(&p, 2).is_err());
    }
}
