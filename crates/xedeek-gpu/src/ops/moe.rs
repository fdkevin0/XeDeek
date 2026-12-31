//! MoE W3A16/W4A16 expert GEMV and hot-pack device launcher wrappers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, bytes_i32};
use crate::hot_kernels::HotKernel;
use crate::ops_common::{ceil_div, check_moe_dims, check_non_null_ptrs};
use crate::pack::pod_abi::{
    MoeBuildPrefillHotMetaParams, MoeDownReduceHcInjectParams, MoeGroupedDownStage1Params,
    MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams, MoeRouter512Stage2Params,
    MoeRouterStage1SharedGuParams, MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams,
    DEVICE_HOT_BATCH_META_BYTES,
};
use crate::quant_common::{
    check_linear_dims, delegate_quant_moe, moe_down_geom, reduce_stage2_geom, QuantDispatch,
    QuantKind,
};
use crate::{define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

pub use crate::quant_common::MoeDownReduceArgs;

#[inline]
fn check_shared_hc_ptrs(
    op: &str,
    [sh_out, sh_post, sh_mid, dn_qw, dn_sc]: [u64; 5],
) -> L0Result<()> {
    let has_dn = sh_mid != 0;
    ensure_l0_arg!(
        has_dn == (dn_qw != 0)
            && has_dn == (dn_sc != 0)
            && ((sh_out != 0 || has_dn) == (sh_post != 0)),
        "{op} mismatched shared_out/shared_dn and sh_post"
    );
    Ok(())
}

#[inline]
const fn w3_or_w4(is_w3a16: bool) -> QuantKind {
    if is_w3a16 {
        QuantKind::W3a16G64
    } else {
        QuantKind::W4a16G128
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for MoE W3A16/W4A16 expert GEMV and hot-pack device kernels.
    MoeKernels
);

macro_rules! check_router_512 {
    ($op:expr, $m:expr, ($lo:expr, $hi:expr), $rw:expr, $p:expr $(, $e:expr)*) => {{
        ensure_l0_arg!(
            ($lo..=$hi).contains(&$m) && (1..=512).contains(&$p.num_experts)
                && (1..=16).contains(&$p.top_k) && $p.top_k <= $p.num_experts
                && $p.hidden > 0 && ($p.hidden % 32) == 0,
            "{} invalid params: m={}, E={}, top_k={}, hidden={}",
            $op, $m, $p.num_experts, $p.top_k, $p.hidden
        );
        check_non_null_ptrs($op, &[$rw, $p.x, $p.logits_scratch, $p.out_ids, $p.out_wts $(, $e)*])?;
        ensure_l0_arg!(($p.out_shared_hc_post != 0) == ($p.mlp_hc_post != 0), "{}: unpaired hc_post", $op);
    }};
}

macro_rules! router_s2_params {
    ($ty:ident, $p:expr, $allow_bcast:expr $(, $($extra:tt)+)?) => {{
        let do_shared = i32::from($p.out_shared_hc_post != 0 && $p.mlp_hc_post != 0);
        let params = $ty {
            use_sigmoid: u32::from($p.use_sigmoid != 0),
            norm_topk_prob: u32::from($p.norm_topk_prob != 0),
            broadcast_mlp_post: u32::from($allow_bcast && $p.broadcast_mlp_post != 0),
            $($($extra)+,)?
            ..*$p
        };
        (params, do_shared)
    }};
}

macro_rules! dispatch_w4_down_hc {
    ($self:expr, $sink:expr, $op:expr, $ty:ident, $p:expr, $sk:expr, |$sk2:ident| $key:expr, ($($extra:tt)*), $sig:expr, $wait:expr) => {{
        check_shared_hc_ptrs($op, [$p.shared_out, $p.sh_post, $p.shared_mid, $p.shared_dn_qw, $p.shared_dn_sc])?;
        let g = QuantKind::W4a16G128.moe_down_launch($p.hidden, $p.inter, $sk, true)?;
        let $sk2 = g.sk_high;
        let params = $ty {
            expert_qw_stride: g.qw_stride, expert_sc_stride: g.sc_stride,
            num_k_groups: g.num_kg, num_n_tiles: g.num_n_tiles, $($extra)* ..*$p
        };
        dispatch_pod!($self.0, $sink, hot: $key, 1d(g.local_x, g.groups_x), &params, $sig, $wait)
    }};
}

impl MoeKernels<'_> {
    delegate_quant_moe! {
        /// Launch batched active-expert `W3A16_G64` fused gate + up + SwiGLU (`M = 1`).
        m1_gu moe_w3a16_gate_up_swiglu (W3a16G64);
        /// Launch batched active-expert `W4A16_G128` down-projection with weighted SLM reduction.
        m1_dn moe_w4a16_down_accum (W4a16G128, true);
        /// Launch active-expert `W4A16_G32_ASYM` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
        m1_gu moe_w4a16_g32_asym_gate_up_swiglu (W4a16G32Asym);
        /// Launch active-expert `W4A16_G32_ASYM` non-gated Up + (clamped) squared-ReLU (`M = 1`).
        m1_up moe_w4a16_g32_asym_up_relu2 (W4a16G32Asym);
        /// Launch active-expert `W4A16_G32_ASYM` down-projection with weighted SLM reduction (`M = 1`).
        m1_dn moe_w4a16_g32_asym_down_accum (W4a16G32Asym, true);
        /// Launch grouped multi-token `W4A16_G32_ASYM` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
        grp_gu moe_w4a16_g32_asym_gate_up_swiglu_grouped (W4a16G32Asym, false);
        /// Launch grouped multi-token `W4A16_G32_ASYM` non-gated Up + (clamped) squared-ReLU via XMX DPAS.
        grp_gu moe_w4a16_g32_asym_up_relu2_grouped (W4a16G32Asym, true);
        /// Launch grouped multi-token `W4A16_G32_ASYM` down-projection Stage 1 via XMX DPAS.
        grp_dn_s1 moe_w4a16_g32_asym_down_grouped_stage1 (W4a16G32Asym);
        /// Launch complete 2-stage grouped multi-token `W4A16_G32_ASYM` down-projection + FP32 reduction.
        grp_dn_accum moe_w4a16_g32_asym_down_grouped_accum (W4a16G32Asym);
        /// Launch Stage 2 deterministic FP32 reduction (`pair_out_half` -> `y[m, hidden]`).
        red_s2 moe_w4a16_down_reduce_stage2 (W4a16G128);
        /// Batched active-expert `W4A16_G128` Gate+Up+SwiGLU for decode (`M=1`, pairs with [`Self::moe_w4a16_down_accum`]).
        m1_gu_nosync moe_w4a16_gate_up_swiglu (W4a16G128);
        /// Batched active-expert `W3A16_G64` Down+Weighted-Accum for decode (`M=1`).
        m1_dn_nosync moe_w3a16_down_accum (W3a16G64, false);
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with fused 4-stream HC post-injection (`M = 1`).
    pub fn moe_w4a16_down_accum_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16DownAccumHcInjectParams,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let op = "moe_w4a16_down_accum_hc_inject";
        check_moe_dims(op, p.num_active, p.hidden, p.inter, 128)?;
        dispatch_w4_down_hc!(
            self,
            sink,
            op,
            MoeW4a16DownAccumHcInjectParams,
            p,
            split_k,
            |sk2| HotKernel::MoeW4a16DownAccumHcInject { sk2 },
            (pad: 0,),
            signal,
            wait
        )
    }

    /// Launch multi-token grouped `W4A16_G128` Stage 2 reduction with fused 4-stream HC post-injection.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownReduceHcInjectParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.top_k > 0
                && p.hidden > 0
                && (p.hidden % 16) == 0
                && ((p.shared_out != 0) == (p.sh_post != 0)),
            "moe_w4a16_down_reduce_stage2_hc_inject invalid dims: m={}, top_k={}, hidden={}",
            p.m,
            p.top_k,
            p.hidden
        );
        let (vec64, num_tiles, local_w) = reduce_stage2_geom(p.hidden);
        let params = MoeDownReduceHcInjectParams {
            shared_mid: 0,
            shared_dn_qw: 0,
            shared_dn_sc: 0,
            num_tiles,
            num_k_groups: 0,
            inter: 0,
            ..*p
        };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 },
            2d((local_w as u32, 1), (ceil_div(num_tiles, local_w) as u32, p.m as u32)), &params, signal, wait
        )
    }

    /// Launch `M = 1..4` grouped `W4A16_G128` Stage 2 reduction with folded `shared_dn` and HC post-injection.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject_shared_dn<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeDownReduceHcInjectParams,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let op = "moe_w4a16_down_reduce_stage2_hc_inject_shared_dn";
        ensure_l0_arg!(
            (1..=4).contains(&p.m) && p.top_k > 0,
            "{op} invalid dims: m={}, top_k={}",
            p.m,
            p.top_k
        );
        check_linear_dims(op, p.m, p.hidden, p.inter, 128)?;
        let (num_k_groups, sk, sk4, _, num_tiles) =
            moe_down_geom(QuantKind::W4a16G128, p.hidden, p.inter, split_k, 4, true)?;
        let (wg, params) = (
            16 / sk,
            MoeDownReduceHcInjectParams {
                shared_out: 0,
                num_tiles,
                num_k_groups,
                ..*p
            },
        );
        dispatch_pod!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk4 },
            1d((wg * sk) as u32, ceil_div(num_tiles, wg) as u32), &params, signal, wait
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
        let tk_b = bytes_i32(top_k, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildHotPackDev, 1d(1, 1),
            [i32: top_k, w_opt: (d_hot_cnt, 4), r_opt: (d_k_eff, 4), r_ptr: (d_routed_ids, tk_b),
             r_ptr: d_slot_table_layer, w_ptr: (d_hot_slots, tk_b), w_ptr: (d_hot_wts, tk_b), r_ptr: (d_routed_wts, tk_b)],
            signal, wait
        )
    }

    /// 1-stage `M=2..4` grouped `W4A16_G128` MoE down projection + folded `shared_dn` + 4-stream HC post-inject.
    pub fn moe_w4a16_down_mb_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeW4a16DownMbHcInjectParams,
        m: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let op = "moe_w4a16_down_mb_hc_inject";
        ensure_l0_arg!(
            (2..=4).contains(&m) && p.num_groups > 0,
            "{op} invalid dims: m={m}, num_groups={}",
            p.num_groups
        );
        check_linear_dims(op, m, p.hidden, p.inter, 128)?;
        // Splitting a dot product into more partial sums than decode changes FP16 residuals.
        dispatch_w4_down_hc!(
            self,
            sink,
            op,
            MoeW4a16DownMbHcInjectParams,
            p,
            split_k,
            |sk2| HotKernel::MoeW4a16DownMbHcInject { sk2 },
            (m,),
            signal,
            wait
        )
    }

    /// Launch zero-sync 32-thread parallel device-side `PrefillMoeMeta` builder.
    pub fn moe_build_prefill_hot_meta_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeBuildPrefillHotMetaParams,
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
        dispatch_pod!(self.0, sink, hot: HotKernel::MoeBuildPrefillHotMetaDev, 1d(32, 1), p, signal, wait)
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
        let mt = bytes_2d_i32(m, top_k, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildBatchHotMetaDev, 1d(32, 1),
            [i32: m, i32: top_k, r_opt: (d_k_eff, bytes_i32(m, 4)), r_ptr: (d_routed_ids, mt),
             r_ptr: (d_routed_wts, mt), r_ptr: d_slot_table_layer, w_ptr: (d_out_meta, DEVICE_HOT_BATCH_META_BYTES as u64)],
            signal, wait
        )
    }

    /// Grouped multi-token MoE Gate+Up+SwiGLU for verify/prefill (`W3A16_G64` or `W4A16_G128`).
    pub fn moe_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        is_w3a16: bool,
        p: &MoeGroupedGateUpParams,
    ) -> L0Result<()> {
        QuantDispatch(self.0, w3_or_w4(is_w3a16)).moe_grp_gu(
            sink,
            "moe_gate_up_swiglu_grouped",
            p,
            (false, true),
            (None, &[]),
        )
    }

    /// Grouped multi-token MoE Down-projection + deterministic token reduction (`W3A16_G64` or `W4A16_G128`).
    pub fn moe_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        is_w3a16: bool,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceArgs,
    ) -> L0Result<()> {
        let q = w3_or_w4(is_w3a16);
        check_linear_dims(
            "moe_down_grouped_accum",
            s2.m,
            s1.hidden,
            s1.inter,
            q.k_align(),
        )?;
        let d = QuantDispatch(self.0, q);
        d.moe_grp_dn(sink, "moe_down_grouped_accum", s1, Some(s2.m), (None, &[]))?;
        sink.append_barrier()?;
        d.moe_red_s2(sink, s2, (None, &[]))
    }

    /// Grouped multi-token `W4A16_G128` MoE Down-projection + fused 4-stream HC post-injection,
    /// with optional folded `W4A16_G128` `shared_dn` GEMV for `M = 1..4`.
    pub fn moe_w4a16_down_grouped_accum_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceHcInjectParams,
    ) -> L0Result<()> {
        check_linear_dims(
            "moe_w4a16_down_grouped_accum_hc_inject",
            s2.m,
            s1.hidden,
            s1.inter,
            128,
        )?;
        if (2..=4).contains(&s2.m) {
            let p = MoeW4a16DownMbHcInjectParams {
                x_mid: s1.x_mid,
                experts_qw: s1.experts_qw,
                experts_sc: s1.experts_sc,
                group_slots: s1.group_slots,
                group_tok_cnt: s1.group_tok_cnt,
                tok_hot_cnt: s2.tok_hot_cnt,
                group_pair_ids: s1.group_pair_ids,
                group_tok_wts: s1.group_tok_wts,
                x_hc: s2.x_hc,
                mlp_post: s2.mlp_post,
                shared_out: s2.shared_out,
                sh_post: s2.sh_post,
                shared_mid: s2.shared_mid,
                shared_dn_qw: s2.shared_dn_qw,
                shared_dn_sc: s2.shared_dn_sc,
                num_groups: s1.num_groups,
                inter: s1.inter,
                hidden: s1.hidden,
                mlp_post_stride: s2.mlp_post_stride,
                sh_post_stride: s2.sh_post_stride,
                ..Default::default()
            };
            return self.moe_w4a16_down_mb_hc_inject(sink, &p, s2.m, 0, None, &[]);
        }
        QuantDispatch(self.0, QuantKind::W4a16G128).moe_grp_dn(
            sink,
            "moe_w4a16_down_grouped_accum_hc_inject",
            s1,
            Some(s2.m),
            (None, &[]),
        )?;
        sink.append_barrier()?;
        if s2.shared_mid != 0 && s2.sh_post != 0 {
            self.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(sink, s2, 0, None, &[])
        } else {
            self.moe_w4a16_down_reduce_stage2_hc_inject(sink, s2, None, &[])
        }
    }

    fn dispatch_router_stage1_shared_gu<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        p: &MoeRouterStage1SharedGuParams,
        key: HotKernel,
        router_wg_div: i32,
        m: i32,
    ) -> L0Result<()> {
        let (router_wgs, num_sh_tiles) = (ceil_div(p.num_experts, router_wg_div), p.sh_inter / 16);
        let params = MoeRouterStage1SharedGuParams {
            router_wgs,
            num_c32: p.hidden / 32,
            num_k_groups: p.hidden / 128,
            num_sh_tiles,
            m,
            ..*p
        };
        dispatch_pod!(self.0, sink, hot: key, 1d(16, router_wgs + num_sh_tiles), &params)
    }

    /// Heterogeneous-WG fused MoE Router Stage-1 GEMV + Shared-Expert `W4A16_G128` Gate+Up+SiLU (`m in {1..4}`).
    pub fn moe_router_stage1_with_shared_gu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeRouterStage1SharedGuParams,
        m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=512).contains(&p.num_experts) && (1..=4).contains(&m),
            "moe_router_stage1_with_shared_gu invalid params: E={}, m={m}",
            p.num_experts
        );
        check_linear_dims(
            "moe_router_stage1_with_shared_gu",
            m,
            p.sh_inter,
            p.hidden,
            128,
        )?;
        self.dispatch_router_stage1_shared_gu(
            sink,
            p,
            HotKernel::MoeRouterStage1WithSharedGu { m4: m > 1 },
            4,
            m,
        )
    }

    fn launch_router_512_stage1<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        [x, router_w, logits_scratch]: [u64; 3],
        router_bias: Option<u64>,
        (num_experts, hidden, m): (i32, i32, i32),
        shared_gu: Option<&MoeRouterStage1SharedGuParams>,
    ) -> L0Result<()> {
        if let Some(sh) = shared_gu {
            check_non_null_ptrs(
                "moe_router_stage1_shared_gu",
                &[sh.shared_gu_qw, sh.shared_gu_sc, sh.shared_mid],
            )?;
            let params = MoeRouterStage1SharedGuParams {
                x,
                router_w,
                router_bias: router_bias.unwrap_or(0),
                logits_scratch,
                num_experts,
                hidden,
                ..*sh
            };
            if m == 1 && (hidden % 128) == 0 && sh.sh_inter > 0 && (sh.sh_inter % 16) == 0 {
                return self.dispatch_router_stage1_shared_gu(
                    sink,
                    &params,
                    HotKernel::MoeRouterStage1SharedGuGateM1,
                    8,
                    1,
                );
            }
            return self.moe_router_stage1_with_shared_gu(sink, &params, m);
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkStage1 { m_tier: HotKernel::m_tier_148(m) },
            1d(32, ceil_div(num_experts, 8)),
            [if m > 1 => { i32: m }, i32: hidden / 32, i32: num_experts, i32: hidden, r_ptr: router_w,
             r_ptr: (x, bytes_2d_i32(m, hidden, 2)), w_ptr: (logits_scratch, bytes_2d_i32(m, num_experts, 4)), r_opt: router_bias]
        )
    }

    /// 2-stage MoE router GEMV + Top-K + optional fused `hot_pack` slot mapping.
    pub fn moe_router_512_topk_with_hot_pack<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        router_w: u64,
        router_bias: Option<u64>,
        p: &MoeRouter512Stage2Params,
        m: i32,
        shared_gu: Option<&MoeRouterStage1SharedGuParams>,
    ) -> L0Result<()> {
        check_router_512!("moe_router_512_topk", m, (1, 8), router_w, p);
        let hp = p.slot_table_layer != 0;
        ensure_l0_arg!(
            hp == (p.out_hot_slots != 0) && hp == (p.out_hot_wts != 0),
            "moe_router_512_topk: unpaired hot_pack"
        );
        self.launch_router_512_stage1(
            sink,
            [p.x, router_w, p.logits_scratch],
            router_bias,
            (p.num_experts, p.hidden, m),
            shared_gu,
        )?;
        sink.append_barrier()?;
        let (params, do_shared) = router_s2_params!(
            MoeRouter512Stage2Params,
            p,
            m > 1,
            out_batch_meta: 0,
            m,
            num_c32: p.hidden / 32,
            pad: 0
        );
        let key = if m > 1 {
            HotKernel::MoeRouter512TopkStage2
        } else if p.num_experts <= 256 {
            HotKernel::MoeRouterStage2Fast256M1
        } else {
            HotKernel::MoeRouterStage2Fast512M1
        };
        dispatch_pod!(self.0, sink, hot: key, 1d(16, m + do_shared), &params)
    }

    /// 2-stage `M=2..4` MoE router GEMV + fused Top-K + `DeviceHotBatchMeta` builder.
    pub fn moe_router_512_topk_mb_with_batch_meta<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        router_w: u64,
        router_bias: Option<u64>,
        p: &MoeRouter512Stage2Params,
        m: i32,
        shared_gu: Option<&MoeRouterStage1SharedGuParams>,
    ) -> L0Result<()> {
        check_router_512!(
            "moe_router_512_topk_mb_with_batch_meta",
            m,
            (2, 4),
            router_w,
            p,
            p.slot_table_layer,
            p.out_batch_meta
        );
        self.launch_router_512_stage1(
            sink,
            [p.x, router_w, p.logits_scratch],
            router_bias,
            (p.num_experts, p.hidden, m),
            shared_gu,
        )?;
        sink.append_barrier()?;
        let (params, do_shared) = router_s2_params!(
            MoeRouter512Stage2Params,
            p,
            true,
            out_hot_slots: 0,
            out_hot_wts: 0,
            m,
            num_c32: p.hidden / 32,
            pad: 0
        );
        dispatch_pod!(self.0, sink, hot: HotKernel::MoeRouter512TopkMbStage2Meta, 1d(64, 1 + do_shared), &params)
    }

    /// 2-launch chunk-batched MoE router GEMM + exact Top-K + optional shared gate for prefill (`1 <= m <= 512`).
    pub fn moe_router_512_topk_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        router_w: u64,
        router_bias: Option<u64>,
        p: &MoeRouter512Stage2Params,
    ) -> L0Result<()> {
        check_router_512!("moe_router_512_topk_prefill", p.m, (1, 512), router_w, p);
        let (n_m_tiles, n_e_wgs) = (ceil_div(p.m, 8), ceil_div(p.num_experts, 8));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkPrefillStage1,
            2d((32, 1), (n_e_wgs as u32, n_m_tiles as u32)),
            [i32: p.m, i32: p.hidden / 32, i32: p.num_experts, i32: p.hidden, r_ptr: router_w,
             r_ptr: (p.x, bytes_2d_i32(p.m, p.hidden, 2)), w_ptr: (p.logits_scratch, bytes_2d_i32(p.m, p.num_experts, 4)), r_opt: router_bias]
        )?;
        sink.append_barrier()?;
        let (params, do_shared) = router_s2_params!(
            MoeRouter512Stage2Params,
            p,
            true,
            slot_table_layer: 0,
            out_hot_slots: 0,
            out_hot_wts: 0,
            out_batch_meta: 0,
            num_c32: p.hidden / 32,
            pad: 0
        );
        dispatch_pod!(self.0, sink, hot: HotKernel::MoeRouter512TopkPrefillStage2, 1d(16, p.m + do_shared * n_m_tiles), &params)
    }
}

#[cfg(test)]
mod tests {
    use crate::error::L0Error;
    use crate::quant_common::{moe_down_geom, QuantKind};

    #[test]
    fn w4_down_geometry_requires_a_matching_kernel() {
        assert!(matches!(
            moe_down_geom(QuantKind::W4a16G128, 2048, 512, 3, 2, true),
            Err(L0Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn w4_down_geometry_tracks_the_effective_split_k() {
        let g = |h, i, sk, ma| moe_down_geom(QuantKind::W4a16G128, h, i, sk, ma, true).unwrap();
        assert_eq!(g(2064, 640, 0, 2), (5, 1, false, 2, 129));
        assert_eq!(g(2048, 512, 0, 2), (4, 2, true, 1, 128));
        assert_eq!(g(2048, 512, 0, 4), (4, 4, true, 1, 128));
        assert_eq!(g(2048, 512, 1, 2), (4, 1, false, 2, 128));
        assert_eq!(g(2048, 512, 2, 2), (4, 2, true, 1, 128));
        assert_eq!(g(2048, 256, 4, 2), (2, 2, true, 1, 128));
    }
}
