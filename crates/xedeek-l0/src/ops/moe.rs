//! MoE W3A16/W4A16 expert GEMV and hot-pack device launcher wrappers.

use crate::catalog::ComputeSink;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, wg_tiles_slm, SplitKPolicy,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

define_args! {
    /// Shared grouped-batch MoE metadata device pointers.
    pub struct MoeGroupBufs {
        "Active expert slot IDs per group." slots: u64,
        "Token count per group." tok_cnt: u64,
        "Token IDs per group (`0` when unused by down-stage1)." tok_ids: u64,
        "`(token, slot)` pair IDs per group." pair_ids: u64,
        "Routing weights per group (`0` when unused by gate-up)." tok_wts: u64,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_reduce_stage2`].
    pub struct MoeDownReduceArgs {
        "Stage-1 per-pair FP16 partial outputs." pair_out_half: u64,
        "Active hot pair count per token." tok_hot_cnt: u64,
        "Hot pair IDs per token `[m, top_k]`." tok_hot_pair_ids: u64,
        "Output hidden states `[m, hidden]` FP16." y: u64,
        "Batch size (`m > 0`)." m: i32,
        "Active experts per token (`top_k > 0`)." top_k: i32,
        "Hidden dimension (`% 16 == 0`)." hidden: i32,
        "Optional residual add `[m, hidden]` FP16." residual_add: Option<u64>,
    }

    /// Typed arguments for [`MoeKernels::moe_w3a16_gate_up_swiglu`].
    pub struct MoeW3a16GateUpArgs {
        "Input activations `[hidden]` FP16." x: u64,
        "Packed expert gate+up weights." experts_qw: u64,
        "Expert FP16 scales." experts_sc: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Output activations `[num_active, inter]` FP16." out_mid: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter: i32,
        "Hidden width (`> 0`, `% 64 == 0`)." hidden: i32,
        "Optional gate softcap (`0.0` = disabled)." gate_cap: f32,
        "Optional up softcap (`0.0` = disabled)." up_cap: f32,
        "Split-K override (`<= 0` = auto)." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_accum`].
    pub struct MoeW4a16DownAccumArgs {
        "Input intermediate activations `[num_active, inter]` FP16." x_mid: u64,
        "Packed expert down weights." experts_qw: u64,
        "Expert FP16 scales." experts_sc: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Active expert routing weights `[num_active]` FP32." active_expert_weights: u64,
        "Output hidden states `[hidden]` FP16." y: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 128 == 0`)." inter: i32,
        "Optional residual add `[hidden]` FP16." residual_add: Option<u64>,
        "Split-K override (`<= 0` = auto). The effective split must be 1, 2, or 4." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_accum_hc_inject`].
    pub struct MoeDownAccumHcInjectArgs {
        "Input intermediate activations `[num_active, inter]` FP16." x_mid: u64,
        "Packed expert down weights." experts_qw: u64,
        "Expert FP16 scales." experts_sc: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Active expert routing weights `[num_active]` FP32." active_expert_weights: u64,
        "4-stream HC residual state `[4, hidden]` FP16." x_hc: u64,
        "Routed MLP post-injection weights `[4]` FP32." mlp_post: u64,
        "Optional precomputed shared-expert output `[hidden]` FP16." shared_out: Option<u64>,
        "Optional shared-expert post-injection weights `[4]` FP32." sh_post: Option<u64>,
        "Optional folded `(sh_mid, sh_qw, sh_sc)` shared-expert down projection." shared_dn: Option<(u64, u64, u64)>,
        "Active expert count (`> 0`)." num_active: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 128 == 0`)." inter: i32,
        "Split-K override (`<= 0` = auto). The effective split must be 1, 2, or 4." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_reduce_stage2_hc_inject`].
    pub struct MoeDownReduceHcInjectArgs {
        "Stage-1 per-pair FP16 partial outputs." pair_out_scratch: u64,
        "Active hot pair count per token." tok_hot_cnt: u64,
        "Hot pair IDs per token `[m, top_k]`." tok_hot_pair_ids: u64,
        "4-stream HC residual state `[m, 4, hidden]` FP16." x_hc: u64,
        "Routed MLP post-injection weights `[m, 4]` FP32." mlp_post: u64,
        "Row stride in `mlp_post`." mlp_post_stride: i32,
        "Optional shared-expert output `[m, hidden]` FP16." shared_out: Option<u64>,
        "Optional shared-expert post-injection weights `[m, 4]` FP32." sh_post: Option<u64>,
        "Row stride in `sh_post`." sh_post_stride: i32,
        "Batch size (`m > 0`)." m: i32,
        "Active experts per token (`top_k > 0`)." top_k: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_reduce_stage2_hc_inject_shared_dn`].
    pub struct MoeDownReduceHcInjectSharedDnArgs {
        "Stage-1 per-pair FP16 partial outputs." pair_out_scratch: u64,
        "Active hot pair count per token." tok_hot_cnt: u64,
        "Hot pair IDs per token `[m, top_k]`." tok_hot_pair_ids: u64,
        "Shared-expert intermediate activations `[m, inter]` FP16." shared_mid: u64,
        "Shared-expert down packed weights." shared_dn_qw: u64,
        "Shared-expert down FP16 scales." shared_dn_sc: u64,
        "4-stream HC residual state `[m, 4, hidden]` FP16." x_hc: u64,
        "Routed MLP post-injection weights `[m, 4]` FP32." mlp_post: u64,
        "Row stride in `mlp_post`." mlp_post_stride: i32,
        "Shared-expert post-injection weights `[m, 4]` FP32." sh_post: u64,
        "Row stride in `sh_post`." sh_post_stride: i32,
        "Batch size (`1..=4`)." m: i32,
        "Active experts per token (`top_k > 0`)." top_k: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Shared intermediate width (`> 0`, `% 128 == 0`)." inter: i32,
        "Split-K override (`<= 0` = auto). The effective split must be 1, 2, or 4." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_down_mb_hc_inject`].
    pub struct MoeDownMbHcInjectArgs {
        "Input intermediate activations." x_mid: u64,
        "Packed expert down weights." experts_qw: u64,
        "Expert FP16 scales." experts_sc: u64,
        "Dense pair IDs in token and hot-rank order, up to 16 per row." groups: MoeGroupBufs,
        "Number of active hot pairs for each token." tok_hot_cnt: u64,
        "4-stream HC residual state `[m, 4, hidden]` FP16." x_hc: u64,
        "Routed MLP post-injection weights `[m, 4]` FP32." mlp_post: u64,
        "Row stride in `mlp_post`." mlp_post_stride: i32,
        "Optional precomputed shared-expert output `[m, hidden]` FP16." shared_out: Option<u64>,
        "Optional shared-expert post-injection weights `[m, 4]` FP32." sh_post: Option<u64>,
        "Row stride in `sh_post`." sh_post_stride: i32,
        "Optional folded `(sh_mid, sh_qw, sh_sc)` shared-expert down projection." shared_dn: Option<(u64, u64, u64)>,
        "Batch size (`2..=4`)." m: i32,
        "Number of active expert groups (`> 0`)." num_groups: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 128 == 0`)." inter: i32,
        "Split-K override (`<= 0` = auto). The effective split must be 1, 2, or 4." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_build_prefill_hot_meta_dev`].
    pub struct MoeBuildPrefillHotMetaArgs {
        "Routed expert IDs `[m, top_k]`." d_routed_ids: u64,
        "Routed expert weights `[m, top_k]`." d_routed_wts: u64,
        "Optional effective active expert count per token." d_k_eff: Option<u64>,
        "Layer expert-to-slot table." d_slot_table_layer: u64,
        "Grouped-batch output metadata pointers." groups: MoeGroupBufs,
        "Output hot pair count per token." tok_hot_cnt: u64,
        "Output hot pair IDs per token." tok_hot_pair_ids: u64,
        "Batch token count (`1..=512`)." m: i32,
        "Total experts (`1..=512`)." num_experts: i32,
        "Active experts per token (`1..=16`)." top_k: i32,
        "Upper bound on active groups (`> 0`)." max_groups_bound: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_g32_asym_gate_up_swiglu`].
    pub struct MoeW4a16G32AsymGateUpArgs {
        "Input activations `[hidden]` FP16." x: u64,
        "Packed expert gate+up `W4A16_G32_ASYM` weights." experts_qw: u64,
        "Expert FP16 `(scale, min)` pairs." experts_sm: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Output intermediate activations `[num_active, inter]` FP16." out_mid: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter: i32,
        "Hidden width (`> 0`, `% 32 == 0`)." hidden: i32,
        "Optional gate softcap (`0.0` = disabled)." gate_cap: f32,
        "Optional up softcap (`0.0` = disabled)." up_cap: f32,
        "Split-K override (`<= 0` = auto)." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_g32_asym_down_accum`].
    pub struct MoeW4a16G32AsymDownAccumArgs {
        "Input intermediate activations `[num_active, inter]` FP16." x_mid: u64,
        "Packed expert down `W4A16_G32_ASYM` weights." experts_qw: u64,
        "Expert FP16 `(scale, min)` pairs." experts_sm: u64,
        "Active expert slot IDs `[num_active]`." active_expert_ids: u64,
        "Active expert routing weights `[num_active]` FP32." active_expert_weights: u64,
        "Output hidden states `[hidden]` FP16." y: u64,
        "Active expert count (`> 0`)." num_active: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 32 == 0`)." inter: i32,
        "Optional residual add `[hidden]` FP16." residual_add: Option<u64>,
        "Split-K override (`<= 0` = auto)." split_k: i32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_g32_asym_gate_up_swiglu_grouped`].
    pub struct MoeW4a16G32AsymGateUpGroupedArgs {
        "Input activations `[m, hidden]` FP16." x: u64,
        "Packed expert gate+up `W4A16_G32_ASYM` weights." experts_qw: u64,
        "Expert FP16 `(scale, min)` pairs." experts_sm: u64,
        "Grouped-batch metadata pointers." groups: MoeGroupBufs,
        "Output intermediate activations FP16." out_mid: u64,
        "Active expert group count (`> 0`)." num_groups: i32,
        "Group token list stride (`> 0`)." group_stride: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter: i32,
        "Hidden width (`> 0`, `% 32 == 0`)." hidden: i32,
        "Optional gate softcap (`0.0` = disabled)." gate_cap: f32,
        "Optional up softcap (`0.0` = disabled)." up_cap: f32,
    }

    /// Typed arguments for [`MoeKernels::moe_w4a16_g32_asym_down_grouped_stage1`].
    pub struct MoeW4a16G32AsymDownGroupedStage1Args {
        "Input intermediate activations FP16." x_mid: u64,
        "Packed expert down `W4A16_G32_ASYM` weights." experts_qw: u64,
        "Expert FP16 `(scale, min)` pairs." experts_sm: u64,
        "Grouped-batch metadata pointers." groups: MoeGroupBufs,
        "Output per-pair partial buffer FP16." pair_out_half: u64,
        "Active expert group count (`> 0`)." num_groups: i32,
        "Group token list stride (`> 0`)." group_stride: i32,
        "Hidden width (`> 0`, `% 16 == 0`)." hidden: i32,
        "Intermediate width (`> 0`, `% 32 == 0`)." inter: i32,
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for MoE W3A16/W4A16 expert GEMV and hot-pack device kernels.
    MoeKernels
);

#[inline]
const fn reduce_stage2_geom(hidden: i32) -> (bool, i32, i32) {
    let vec64 = (hidden % 64) == 0;
    let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
    (vec64, hidden / vec_w, local_w)
}

#[inline]
fn w4_down_geom(
    hidden: i32,
    inter: i32,
    split_k: i32,
    max_auto: i32,
) -> L0Result<(i32, i32, usize, i32, i32)> {
    let num_kg = inter / 128;
    let sk = SplitKPolicy::moe(num_kg, split_k, max_auto, 4);
    let sk_idx = HotKernel::moe_dn_sk_idx(sk).ok_or_else(|| {
        L0Error::InvalidArgument(format!("W4A16 MoE down has no kernel for split_k={sk}"))
    })?;
    Ok((num_kg, sk, sk_idx, if sk == 1 { 2 } else { 1 }, hidden / 16))
}

impl MoeKernels<'_> {
    /// Launch Stage 2 deterministic FP32 reduction (`pair_out_half` -> `y[m, hidden]`).
    pub fn moe_w4a16_down_reduce_stage2<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownReduceArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (vec64, num_vec_tiles, local_w) = reduce_stage2_geom(p.hidden);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2 { vec64 },
            2d((local_w as u32, 1), (ceil_div(num_vec_tiles, local_w) as u32, p.m as u32)),
            [
                i32: num_vec_tiles, ptr: p.tok_hot_cnt, ptr: p.tok_hot_pair_ids, i32: p.top_k,
                ptr: p.pair_out_half, i32: p.hidden, opt: p.residual_add, ptr: p.y,
            ],
            signal, wait
        )
    }

    /// Launch batched active-expert `W3A16_G64` fused gate + up + SwiGLU (`M = 1`).
    pub fn moe_w3a16_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW3a16GateUpArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_w3a16_gate_up_swiglu",
            p.num_active,
            p.inter,
            p.hidden,
            64,
        )?;
        let num_kg = p.hidden / 64;
        let sk = SplitKPolicy::moe(num_kg, p.split_k, 8, 8);
        let softcap = p.gate_cap > 0.0 || p.up_cap > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = wg_tiles_slm(sk);
        let (num_tiles, total_tiles) = (p.inter / 16, p.num_active * (p.inter / 16));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW3a16GateUpSwiglu { sk_idx, softcap },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [
                i32: num_tiles, i32: total_tiles, ptr: p.active_expert_ids, i32: num_kg,
                ptr: p.experts_qw, u64: ((2 * p.inter) as u64 / 16) * (num_kg as u64) * 96,
                ptr: p.experts_sc, u64: ((2 * p.inter) as u64) * (num_kg as u64), ptr: p.x,
                if softcap => { f32: p.gate_cap, f32: p.up_cap },
                ptr: p.out_mid, i32: p.inter,
            ],
            signal, wait
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with weighted SLM reduction.
    pub fn moe_w4a16_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16DownAccumArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_w4a16_down_accum", p.num_active, p.hidden, p.inter, 128)?;
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, p.split_k, 2)?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownAccum { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [
                i32: num_kg, i32: num_n_tiles, i32: p.num_active, ptr: p.active_expert_ids,
                ptr: p.active_expert_weights, ptr: p.x_mid, i32: p.inter, ptr: p.experts_qw,
                u64: (p.hidden as u64) * (p.inter as u64) / 8, ptr: p.experts_sc,
                u64: (p.hidden as u64) * (num_kg as u64), opt: p.residual_add, ptr: p.y,
            ],
            signal, wait
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with fused 4-stream HC post-injection (`M = 1`).
    pub fn moe_w4a16_down_accum_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownAccumHcInjectArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_w4a16_down_accum_hc_inject",
            p.num_active,
            p.hidden,
            p.inter,
            128,
        )?;
        ensure_l0_arg!(
            (p.shared_out.is_some() || p.shared_dn.is_some()) == p.sh_post.is_some(),
            "moe_w4a16_down_accum_hc_inject mismatched shared_out/shared_dn and sh_post"
        );
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, p.split_k, 2)?;
        let (sh_mid, sh_qw, sh_sc) = p.shared_dn.unwrap_or((0, 0, 0));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownAccumHcInject { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [
                i32: num_kg, i32: num_n_tiles, i32: p.num_active, ptr: p.active_expert_ids,
                ptr: p.active_expert_weights, ptr: p.x_mid, i32: p.inter, ptr: p.experts_qw,
                u64: (p.hidden as u64) * (p.inter as u64) / 8, ptr: p.experts_sc,
                u64: (p.hidden as u64) * (num_kg as u64), ptr: sh_mid, ptr: sh_qw, ptr: sh_sc,
                opt: p.sh_post, ptr: p.mlp_post, opt: p.shared_out, i32: p.hidden, ptr: p.x_hc,
            ],
            signal, wait
        )
    }

    /// Launch multi-token grouped `W4A16_G128` Stage 2 reduction with fused 4-stream HC post-injection.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownReduceHcInjectArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.top_k > 0
                && p.hidden > 0
                && (p.hidden % 16) == 0
                && (p.shared_out.is_some() == p.sh_post.is_some()),
            "moe_w4a16_down_reduce_stage2_hc_inject invalid dims: m={}, top_k={}, hidden={}",
            p.m,
            p.top_k,
            p.hidden
        );
        let (vec64, num_vec_tiles, local_w) = reduce_stage2_geom(p.hidden);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 },
            2d((local_w as u32, 1), (ceil_div(num_vec_tiles, local_w) as u32, p.m as u32)),
            [
                i32: num_vec_tiles, ptr: p.tok_hot_cnt, ptr: p.tok_hot_pair_ids, i32: p.top_k,
                ptr: p.pair_out_scratch, i32: p.hidden, ptr: p.mlp_post, i32: p.mlp_post_stride,
                opt: p.shared_out, opt: p.sh_post, i32: p.sh_post_stride, ptr: p.x_hc,
            ],
            signal, wait
        )
    }

    /// Launch `M = 1..4` grouped `W4A16_G128` Stage 2 reduction with folded `shared_dn` and HC post-injection.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject_shared_dn<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownReduceHcInjectSharedDnArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&p.m) && p.top_k > 0 && p.hidden > 0 && (p.hidden % 16) == 0 && p.inter > 0 && (p.inter % 128) == 0,
            "moe_w4a16_down_reduce_stage2_hc_inject_shared_dn invalid dims: m={}, top_k={}, hidden={}, inter={}",
            p.m, p.top_k, p.hidden, p.inter
        );
        let (num_kg, sk, sk_idx, _, num_n_tiles) = w4_down_geom(p.hidden, p.inter, p.split_k, 4)?;
        let wg_tiles = 16 / sk;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [
                i32: num_n_tiles, i32: num_kg, i32: p.m, ptr: p.shared_mid, i32: p.inter,
                ptr: p.shared_dn_qw, ptr: p.shared_dn_sc, ptr: p.tok_hot_cnt, ptr: p.tok_hot_pair_ids,
                i32: p.top_k, ptr: p.pair_out_scratch, i32: p.hidden, ptr: p.mlp_post,
                i32: p.mlp_post_stride, ptr: p.sh_post, i32: p.sh_post_stride, ptr: p.x_hc,
            ],
            signal, wait
        )
    }

    /// Launch device-side hot-expert `DispatchPack` builder (`launch_moe_build_hot_pack_dev`).
    #[expect(clippy::too_many_arguments, reason = "compact 8-arg hot-pack builder")]
    pub fn moe_build_hot_pack_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_routed_ids: u64,
        d_routed_wts: u64,
        d_k_eff: Option<u64>,
        d_slot_table_layer: u64,
        d_hot_slots: u64,
        d_hot_wts: u64,
        d_hot_cnt: Option<u64>,
        top_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildHotPackDev, 1d(1, 1),
            [
                i32: top_k, opt: d_hot_cnt, opt: d_k_eff, ptr: d_routed_ids,
                ptr: d_slot_table_layer, ptr: d_hot_slots, ptr: d_hot_wts, ptr: d_routed_wts,
            ],
            signal, wait
        )
    }

    /// 1-stage `M=2..4` grouped `W4A16_G128` MoE down projection + folded `shared_dn` + 4-stream HC post-inject.
    pub fn moe_w4a16_down_mb_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownMbHcInjectArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (2..=4).contains(&p.m)
                && p.num_groups > 0
                && p.hidden > 0
                && (p.hidden % 16) == 0
                && p.inter > 0
                && (p.inter % 128) == 0
                && ((p.shared_out.is_some() || p.shared_dn.is_some()) == p.sh_post.is_some()),
            "moe_w4a16_down_mb_hc_inject invalid dims: m={}, num_groups={}, hidden={}, inter={}",
            p.m,
            p.num_groups,
            p.hidden,
            p.inter
        );
        // Splitting a dot product into more partial sums than decode changes FP16 residuals.
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, p.split_k, 2)?;
        let key = HotKernel::MoeW4a16DownMbHcInject {
            m_idx: (p.m - 2) as usize,
            sk_idx,
        };
        let (sh_mid, sh_qw, sh_sc) = p.shared_dn.unwrap_or((0, 0, 0));
        let params = crate::pack::pod_abi::MoeW4a16DownMbHcInjectParams {
            x_mid: p.x_mid,
            experts_qw: p.experts_qw,
            experts_sc: p.experts_sc,
            group_slots: p.groups.slots,
            group_tok_cnt: p.groups.tok_cnt,
            tok_hot_cnt: p.tok_hot_cnt,
            group_pair_ids: p.groups.pair_ids,
            group_tok_wts: p.groups.tok_wts,
            x_hc: p.x_hc,
            mlp_post: p.mlp_post,
            shared_out: p.shared_out.unwrap_or(0),
            sh_post: p.sh_post.unwrap_or(0),
            shared_mid: sh_mid,
            shared_dn_qw: sh_qw,
            shared_dn_sc: sh_sc,
            expert_qw_stride: (p.hidden as u64) * (p.inter as u64) / 8,
            expert_sc_stride: (p.hidden as u64) * (num_kg as u64),
            num_k_groups: num_kg,
            num_n_tiles,
            num_groups: p.num_groups,
            inter: p.inter,
            hidden: p.hidden,
            mlp_post_stride: p.mlp_post_stride,
            sh_post_stride: p.sh_post_stride,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: key,
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch zero-sync 32-thread parallel device-side `PrefillMoeMeta` builder.
    pub fn moe_build_prefill_hot_meta_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeBuildPrefillHotMetaArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=512).contains(&p.m)
                && (1..=512).contains(&p.num_experts)
                && (1..=16).contains(&p.top_k)
                && p.max_groups_bound > 0,
            "moe_build_prefill_hot_meta_dev invalid dims: m={}, E={}, top_k={}, max_groups={}",
            p.m,
            p.num_experts,
            p.top_k,
            p.max_groups_bound
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildPrefillHotMetaDev, 1d(32, 1),
            [
                i32: p.m, i32: p.num_experts, i32: p.top_k, i32: p.max_groups_bound,
                ptr: p.groups.slots, ptr: p.groups.tok_cnt, opt: p.d_k_eff, ptr: p.d_routed_ids,
                ptr: p.d_slot_table_layer, ptr: p.tok_hot_cnt, ptr: p.d_routed_wts,
                ptr: p.groups.tok_ids, ptr: p.groups.pair_ids, ptr: p.groups.tok_wts,
                ptr: p.tok_hot_pair_ids,
            ],
            signal, wait
        )
    }

    /// Device-side `M=1..8` hot-expert batch grouping into `DeviceHotBatchMeta`.
    #[expect(
        clippy::too_many_arguments,
        reason = "compact 7-param batch metadata builder matching moe_build_hot_pack_dev"
    )]
    pub fn moe_build_batch_hot_meta_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_routed_ids: u64,
        d_routed_wts: u64,
        d_k_eff: Option<u64>,
        d_slot_table_layer: u64,
        d_out_meta: u64,
        m: i32,
        top_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=8).contains(&m) && (1..=16).contains(&top_k),
            "moe_build_batch_hot_meta_dev invalid: m={m}, top_k={top_k}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildBatchHotMetaDev, 1d(32, 1),
            [i32: m, i32: top_k, opt: d_k_eff, ptr: d_routed_ids, ptr: d_routed_wts,
             ptr: d_slot_table_layer, ptr: d_out_meta],
            signal, wait
        )
    }

    /// Launch active-expert `W4A16_G32_ASYM` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
    pub fn moe_w4a16_g32_asym_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16G32AsymGateUpArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_w4a16_g32_asym_gate_up_swiglu",
            p.num_active,
            p.inter,
            p.hidden,
            32,
        )?;
        let active_kg = p.hidden / 32;
        let padded_kg = ceil_div(p.hidden, 64) * 2;
        let sk = SplitKPolicy::moe_gu_nvfp4(active_kg, p.split_k);
        let softcap = p.gate_cap > 0.0 || p.up_cap > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = if sk == 1 { 32 } else { 16 / sk };
        let (num_tiles, total_tiles) = (p.inter / 16, p.num_active * (p.inter / 16));
        let qw_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 64;
        let sm_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 32;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymGateUpSwiglu { sk_idx, softcap },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [
                i32: num_tiles, i32: total_tiles, ptr: p.active_expert_ids, i32: active_kg,
                i32: padded_kg, ptr: p.experts_qw, u64: qw_stride, ptr: p.experts_sm,
                u64: sm_stride, ptr: p.x,
                if softcap => { f32: p.gate_cap, f32: p.up_cap },
                ptr: p.out_mid, i32: p.inter,
            ],
            signal, wait
        )
    }

    /// Launch active-expert `W4A16_G32_ASYM` down-projection with weighted SLM reduction (`M = 1`).
    pub fn moe_w4a16_g32_asym_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16G32AsymDownAccumArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims(
            "moe_w4a16_g32_asym_down_accum",
            p.num_active,
            p.hidden,
            p.inter,
            32,
        )?;
        let active_kg = p.inter / 32;
        let padded_kg = ceil_div(p.inter, 64) * 2;
        let sk = SplitKPolicy::moe(active_kg, p.split_k, 2, 4);
        let sk_idx = HotKernel::moe_dn_sk_idx(sk).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "W4A16_G32_ASYM MoE down has no kernel for split_k={sk}"
            ))
        })?;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let num_n_tiles = p.hidden / 16;
        let qw_stride = (num_n_tiles as u64) * (padded_kg as u64) * 64;
        let sm_stride = (num_n_tiles as u64) * (padded_kg as u64) * 32;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymDownAccum { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [
                i32: active_kg, i32: padded_kg, i32: num_n_tiles, i32: p.num_active,
                ptr: p.active_expert_ids, ptr: p.active_expert_weights, ptr: p.x_mid, i32: p.inter,
                ptr: p.experts_qw, u64: qw_stride, ptr: p.experts_sm, u64: sm_stride,
                opt: p.residual_add, ptr: p.y,
            ],
            signal, wait
        )
    }

    /// Launch grouped multi-token `W4A16_G32_ASYM` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
    pub fn moe_w4a16_g32_asym_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16G32AsymGateUpGroupedArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_w4a16_g32_asym_gate_up_swiglu_grouped",
            p.num_groups,
            p.group_stride,
            p.inter,
            p.hidden,
            32,
        )?;
        let softcap = p.gate_cap > 0.0 || p.up_cap > 0.0;
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let active_kg = p.hidden / 32;
        let padded_kg = ceil_div(p.hidden, 64) * 2;
        let qw_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 64;
        let sm_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 32;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymGateUpSwigluGrouped { softcap },
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [
                i32: wgs_per_group, ptr: p.groups.slots, ptr: p.groups.tok_cnt, i32: num_tiles,
                ptr: p.experts_qw, u64: qw_stride, ptr: p.experts_sm, u64: sm_stride,
                i32: active_kg, i32: padded_kg, ptr: p.groups.tok_ids, i32: p.group_stride,
                ptr: p.groups.pair_ids, i32: p.hidden, ptr: p.x,
                if softcap => { f32: p.gate_cap, f32: p.up_cap },
                ptr: p.out_mid, i32: p.inter,
            ],
            signal, wait
        )
    }

    /// Launch grouped multi-token `W4A16_G32_ASYM` down-projection Stage 1 via XMX DPAS.
    pub fn moe_w4a16_g32_asym_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16G32AsymDownGroupedStage1Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_grouped_dims(
            "moe_w4a16_g32_asym_down_grouped_stage1",
            p.num_groups,
            p.group_stride,
            p.hidden,
            p.inter,
            32,
        )?;
        let num_n_tiles = p.hidden / 16;
        let wgs_per_group = ceil_div(num_n_tiles, 16);
        let active_kg = p.inter / 32;
        let padded_kg = ceil_div(p.inter, 64) * 2;
        let qw_stride = (num_n_tiles as u64) * (padded_kg as u64) * 64;
        let sm_stride = (num_n_tiles as u64) * (padded_kg as u64) * 32;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymDownGroupedStage1,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [
                i32: wgs_per_group, ptr: p.groups.slots, ptr: p.groups.tok_cnt, i32: num_n_tiles,
                ptr: p.experts_qw, u64: qw_stride, ptr: p.experts_sm, u64: sm_stride,
                i32: active_kg, i32: padded_kg, ptr: p.groups.pair_ids, i32: p.group_stride,
                ptr: p.groups.tok_wts, i32: p.inter, ptr: p.x_mid, ptr: p.pair_out_half,
                i32: p.hidden,
            ],
            signal, wait
        )
    }

    /// Launch complete 2-stage grouped multi-token `W4A16_G32_ASYM` down-projection + FP32 reduction.
    pub fn moe_w4a16_g32_asym_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeW4a16G32AsymDownGroupedStage1Args,
        s2: &MoeDownReduceArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0 && s2.top_k > 0,
            "moe_w4a16_g32_asym_down_grouped_accum invalid dims: m={}, top_k={}",
            s2.m,
            s2.top_k
        );
        self.moe_w4a16_g32_asym_down_grouped_stage1(sink, s1, None, wait)?;
        self.moe_w4a16_down_reduce_stage2(sink, s2, signal, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::{w4_down_geom, L0Error};

    #[test]
    fn w4_down_geometry_requires_a_matching_kernel() {
        assert!(matches!(
            w4_down_geom(2048, 512, 3, 2),
            Err(L0Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn w4_down_geometry_tracks_the_effective_split_k() {
        assert_eq!(w4_down_geom(2064, 640, 0, 2).unwrap(), (5, 1, 0, 2, 129));
        assert_eq!(w4_down_geom(2048, 512, 0, 2).unwrap(), (4, 2, 1, 1, 128));
        assert_eq!(w4_down_geom(2048, 512, 0, 4).unwrap(), (4, 4, 2, 1, 128));
        assert_eq!(w4_down_geom(2048, 512, 1, 2).unwrap(), (4, 1, 0, 2, 128));
        assert_eq!(w4_down_geom(2048, 512, 2, 4).unwrap(), (4, 2, 1, 1, 128));
        assert_eq!(w4_down_geom(2048, 512, 4, 2).unwrap(), (4, 4, 2, 1, 128));
        assert_eq!(w4_down_geom(2048, 256, 4, 2).unwrap(), (2, 2, 1, 1, 128));
    }
}
