//! MoE W3A16/W4A16 expert GEMV and hot-pack device launcher wrappers.

use crate::catalog::ComputeSink;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, clamp_split_k_pow2, wg_tiles_slm,
    SplitKPolicy,
};
use crate::pack::pod_abi::{
    MoeBuildPrefillHotMetaParams, MoeDownReduceHcInjectParams, MoeGroupedDownStage1Params,
    MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams, MoeRouter512PrefillParams,
    MoeRouter512Stage2MetaParams, MoeRouter512Stage2Params, MoeW4a16DownAccumHcInjectParams,
    MoeW4a16DownMbHcInjectParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

define_args! {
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

    /// Optional shared-expert `W4A16_G128` Gate+Up+SiLU arguments for heterogeneous-WG
    /// fusion with MoE Router Stage 1 (`m in {1..4}`, `hidden % 128 == 0`, `sh_inter % 16 == 0`).
    pub struct SharedGuFusedArgs {
        "Device address of interleaved `W4A16_G128` gate+up packed weights." qw: u64,
        "Device address of interleaved `W4A16_G128` gate+up scales." sc: u64,
        "Device address of output `[m, sh_inter]` FP16 activation buffer." out_mid: u64,
        "Shared-expert intermediate dimension (`sh_inter % 16 == 0`)." sh_inter: i32,
    }
}

#[inline]
fn check_router_512_dims(
    name: &str,
    m: i32,
    max_m: i32,
    num_experts: i32,
    top_k: i32,
    hidden: i32,
) -> L0Result<()> {
    ensure_l0_arg!(
        (1..=max_m).contains(&m)
            && (1..=512).contains(&num_experts)
            && (1..=16).contains(&top_k)
            && top_k <= num_experts
            && hidden > 0
            && (hidden % 32) == 0,
        "{name} invalid params: m={m}, E={num_experts}, top_k={top_k}, hidden={hidden}"
    );
    Ok(())
}

#[inline]
fn check_shared_hc_ptrs(
    name: &str,
    shared_out: u64,
    sh_post: u64,
    shared_mid: u64,
    shared_dn_qw: u64,
    shared_dn_sc: u64,
) -> L0Result<()> {
    let has_dn = shared_mid != 0;
    ensure_l0_arg!(
        has_dn == (shared_dn_qw != 0)
            && has_dn == (shared_dn_sc != 0)
            && ((shared_out != 0 || has_dn) == (sh_post != 0)),
        "{name} mismatched shared_out/shared_dn and sh_post"
    );
    Ok(())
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
        p: &MoeM1GateUpParams,
        dims: (i32, i32),
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (num_active, hidden) = dims;
        check_moe_dims("moe_w3a16_gate_up_swiglu", num_active, p.inter, hidden, 64)?;
        let num_kg = hidden / 64;
        let sk = SplitKPolicy::moe(num_kg, split_k, 8, 8);
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = wg_tiles_slm(sk);
        let (num_tiles, total_tiles) = (p.inter / 16, num_active * (p.inter / 16));
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64 / 16) * (num_kg as u64) * 96;
        params.expert_sc_stride = ((2 * p.inter) as u64) * (num_kg as u64);
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW3a16GateUpSwiglu { sk_idx, softcap },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with weighted SLM reduction.
    pub fn moe_w4a16_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1DownAccumParams,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_moe_dims("moe_w4a16_down_accum", p.num_active, p.hidden, p.inter, 128)?;
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, split_k, 2)?;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * (num_kg as u64);
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        params.num_n_tiles = num_n_tiles;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownAccum { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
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
        check_moe_dims(
            "moe_w4a16_down_accum_hc_inject",
            p.num_active,
            p.hidden,
            p.inter,
            128,
        )?;
        check_shared_hc_ptrs(
            "moe_w4a16_down_accum_hc_inject",
            p.shared_out,
            p.sh_post,
            p.shared_mid,
            p.shared_dn_qw,
            p.shared_dn_sc,
        )?;
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, split_k, 2)?;
        let mut params = *p;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * (num_kg as u64);
        params.num_k_groups = num_kg;
        params.num_n_tiles = num_n_tiles;
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownAccumHcInject { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        let (vec64, num_vec_tiles, local_w) = reduce_stage2_geom(p.hidden);
        let mut params = *p;
        params.shared_mid = 0;
        params.shared_dn_qw = 0;
        params.shared_dn_sc = 0;
        params.num_tiles = num_vec_tiles;
        params.num_k_groups = 0;
        params.inter = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 },
            2d((local_w as u32, 1), (ceil_div(num_vec_tiles, local_w) as u32, p.m as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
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
        ensure_l0_arg!(
            (1..=4).contains(&p.m) && p.top_k > 0 && p.hidden > 0 && (p.hidden % 16) == 0 && p.inter > 0 && (p.inter % 128) == 0,
            "moe_w4a16_down_reduce_stage2_hc_inject_shared_dn invalid dims: m={}, top_k={}, hidden={}, inter={}",
            p.m, p.top_k, p.hidden, p.inter
        );
        let (num_kg, sk, sk_idx, _, num_n_tiles) = w4_down_geom(p.hidden, p.inter, split_k, 4)?;
        let wg_tiles = 16 / sk;
        let mut params = *p;
        params.shared_out = 0;
        params.num_tiles = num_n_tiles;
        params.num_k_groups = num_kg;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx },
            1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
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
        p: &MoeW4a16DownMbHcInjectParams,
        m: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (2..=4).contains(&m)
                && p.num_groups > 0
                && p.hidden > 0
                && (p.hidden % 16) == 0
                && p.inter > 0
                && (p.inter % 128) == 0,
            "moe_w4a16_down_mb_hc_inject invalid dims: m={m}, num_groups={}, hidden={}, inter={}",
            p.num_groups,
            p.hidden,
            p.inter
        );
        check_shared_hc_ptrs(
            "moe_w4a16_down_mb_hc_inject",
            p.shared_out,
            p.sh_post,
            p.shared_mid,
            p.shared_dn_qw,
            p.shared_dn_sc,
        )?;
        // Splitting a dot product into more partial sums than decode changes FP16 residuals.
        let (num_kg, sk, sk_idx, wg_tiles, num_n_tiles) =
            w4_down_geom(p.hidden, p.inter, split_k, 2)?;
        let key = HotKernel::MoeW4a16DownMbHcInject {
            m_idx: (m - 2) as usize,
            sk_idx,
        };
        let mut params = *p;
        params.expert_qw_stride = (p.hidden as u64) * (p.inter as u64) / 8;
        params.expert_sc_stride = (p.hidden as u64) * (num_kg as u64);
        params.num_k_groups = num_kg;
        params.num_n_tiles = num_n_tiles;
        params.pad = 0;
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
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeBuildPrefillHotMetaDev, 1d(32, 1),
            [pod: &p.to_le_bytes()],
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
        p: &MoeM1GateUpParams,
        dims: (i32, i32),
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (num_active, hidden) = dims;
        check_moe_dims(
            "moe_w4a16_g32_asym_gate_up_swiglu",
            num_active,
            p.inter,
            hidden,
            32,
        )?;
        let active_kg = hidden / 32;
        let padded_kg = ceil_div(hidden, 64) * 2;
        let sk = SplitKPolicy::moe_gu_nvfp4(active_kg, split_k);
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
        let wg_tiles = if sk == 1 { 32 } else { 16 / sk };
        let (num_tiles, total_tiles) = (p.inter / 16, num_active * (p.inter / 16));
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 64;
        params.expert_sc_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 32;
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = active_kg;
        params.padded_k_groups = padded_kg;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymGateUpSwiglu { sk_idx, softcap },
            1d((wg_tiles * sk) as u32, ceil_div(total_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch active-expert `W4A16_G32_ASYM` down-projection with weighted SLM reduction (`M = 1`).
    pub fn moe_w4a16_g32_asym_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1DownAccumParams,
        split_k: i32,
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
        let sk = SplitKPolicy::moe(active_kg, split_k, 2, 4);
        let sk_idx = HotKernel::moe_dn_sk_idx(sk).ok_or_else(|| {
            L0Error::InvalidArgument(format!(
                "W4A16_G32_ASYM MoE down has no kernel for split_k={sk}"
            ))
        })?;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let num_n_tiles = p.hidden / 16;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_qw_stride = (num_n_tiles as u64) * (padded_kg as u64) * 64;
        params.expert_sc_stride = (num_n_tiles as u64) * (padded_kg as u64) * 32;
        params.num_k_groups = active_kg;
        params.padded_k_groups = padded_kg;
        params.num_n_tiles = num_n_tiles;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymDownAccum { sk_idx },
            1d((wg_tiles * 8 * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch grouped multi-token `W4A16_G32_ASYM` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
    pub fn moe_w4a16_g32_asym_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeGroupedGateUpParams,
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
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let num_tiles = p.inter / 16;
        let wgs_per_group = ceil_div(num_tiles, 16);
        let active_kg = p.hidden / 32;
        let padded_kg = ceil_div(p.hidden, 64) * 2;
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 64;
        params.expert_sc_stride = (2 * num_tiles as u64) * (padded_kg as u64) * 32;
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_tiles = num_tiles;
        params.num_k_groups = active_kg;
        params.padded_k_groups = padded_kg;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymGateUpSwigluGrouped { softcap },
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch grouped multi-token `W4A16_G32_ASYM` down-projection Stage 1 via XMX DPAS.
    pub fn moe_w4a16_g32_asym_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeGroupedDownStage1Params,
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
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_qw_stride = (num_n_tiles as u64) * (padded_kg as u64) * 64;
        params.expert_sc_stride = (num_n_tiles as u64) * (padded_kg as u64) * 32;
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = 0;
        params.num_n_tiles = num_n_tiles;
        params.num_k_groups = active_kg;
        params.padded_k_groups = padded_kg;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW4a16G32AsymDownGroupedStage1,
            1d(16, (p.num_groups * wgs_per_group) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch complete 2-stage grouped multi-token `W4A16_G32_ASYM` down-projection + FP32 reduction.
    pub fn moe_w4a16_g32_asym_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeGroupedDownStage1Params,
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

    /// Batched active-expert `W4A16_G128` Gate+Up+SwiGLU for decode (`M=1`, pairs with [`Self::moe_w4a16_down_accum`]).
    pub fn moe_w4a16_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1GateUpParams,
        num_active: i32,
        hidden: i32,
        split_k: i32,
    ) -> L0Result<()> {
        check_moe_dims("moe_w4a16_gate_up_swiglu", num_active, p.inter, hidden, 128)?;
        let num_kg = hidden / 128;
        let base_sk = if split_k <= 0 {
            if (num_kg % 8) == 0 {
                8
            } else if (num_kg % 4) == 0 {
                4
            } else {
                1
            }
        } else {
            split_k.min(8)
        };
        let sk = clamp_split_k_pow2(base_sk, num_kg);
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let wg_tiles = wg_tiles_slm(sk);
        let (num_tiles, total_tiles) = (p.inter / 16, num_active * (p.inter / 16));
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride = ((2 * p.inter) as u64 / 16) * (num_kg as u64) * 256;
        params.expert_sc_stride = ((2 * p.inter) as u64) * (num_kg as u64);
        params.num_tiles = num_tiles;
        params.total_tiles = total_tiles;
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::MoeW4a16GateUpSwiglu { sk_idx: HotKernel::moe_gu_sk_idx(sk).unwrap_or(0), softcap },
            1d(wg_tiles * sk, ceil_div(total_tiles, wg_tiles)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Grouped multi-token MoE Gate+Up+SwiGLU for verify/prefill (`W3A16_G64` or `W4A16_G128`).
    pub fn moe_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        is_w3a16: bool,
        p: &MoeGroupedGateUpParams,
    ) -> L0Result<()> {
        if p.num_groups <= 0 {
            return Ok(());
        }
        let group_size = if is_w3a16 { 64 } else { 128 };
        ensure_l0_arg!(
            p.inter > 0 && (p.inter % 16) == 0 && p.hidden > 0 && (p.hidden % group_size) == 0,
            "moe_gate_up_swiglu_grouped invalid dims: inter={}, hidden={}",
            p.inter,
            p.hidden
        );
        let softcap = p.act_p0 > 0.0 || p.act_p1 > 0.0;
        let (num_kg, num_tiles) = (p.hidden / group_size, p.inter / 16);
        let (key, wgs_per_group, k_merge) = if p.num_groups > 128 {
            let key = if is_w3a16 {
                HotKernel::MoeW3a16GateUpSwigluXmx { softcap }
            } else {
                HotKernel::MoeW4a16GateUpSwigluXmx { softcap }
            };
            (key, ceil_div(num_tiles, 4), 8)
        } else {
            let sk = if (num_kg % 8) == 0 {
                8
            } else if (num_kg % 4) == 0 {
                4
            } else {
                1
            };
            let sk_idx = HotKernel::moe_gu_sk_idx(sk).unwrap_or(0);
            let key = if is_w3a16 {
                HotKernel::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap }
            } else {
                HotKernel::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap }
            };
            let wg_tiles = if sk == 1 { 16 } else { 16 / sk };
            (key, ceil_div(num_tiles, wg_tiles), 0)
        };
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_bias_stride = 0;
        params.expert_qw_stride =
            ((2 * p.inter) as u64 / 16) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
        params.expert_sc_stride = ((2 * p.inter) as u64) * (num_kg as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = k_merge;
        params.group_stride = 8;
        params.num_tiles = num_tiles;
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        if !softcap {
            params.act_p0 = 0.0;
            params.act_p1 = 0.0;
        }
        dispatch_kernel!(
            self.0, sink, hot: key,
            1d(16, p.num_groups * wgs_per_group),
            [pod: &params.to_le_bytes()]
        )
    }

    fn moe_down_grouped_stage1<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        is_w3a16: bool,
        p: &MoeGroupedDownStage1Params,
        m: i32,
    ) -> L0Result<()> {
        if p.num_groups <= 0 {
            return Ok(());
        }
        let (num_n_tiles, num_kg) = (p.hidden / 16, p.inter / if is_w3a16 { 64 } else { 128 });
        let (key, local_x, wgs_per_group, k_merge) = if m > 8 {
            let key = if is_w3a16 {
                HotKernel::MoeW3a16DownGroupedXmxStage1
            } else {
                HotKernel::MoeW4a16DownGroupedXmxStage1
            };
            (key, 16, ceil_div(num_n_tiles, 16), 4)
        } else {
            let sk = if (num_kg % 4) == 0 && num_kg >= 8 {
                4
            } else if !is_w3a16 && (num_kg % 5) == 0 {
                5
            } else if num_kg >= 4 {
                2
            } else {
                1
            };
            let key = if is_w3a16 {
                HotKernel::MoeW3a16DownGroupedStage1 {
                    sk_idx: HotKernel::moe_dn_sk_idx(sk).unwrap_or(0),
                }
            } else {
                HotKernel::MoeW4a16DownGroupedStage1 {
                    sk_idx: HotKernel::moe_dn_grp_sk_idx(sk).unwrap_or(0),
                }
            };
            let wg_tiles = if sk == 5 { 4 } else { 16 / sk };
            (key, wg_tiles * sk, ceil_div(num_n_tiles, wg_tiles), 0)
        };
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_qw_stride =
            (num_n_tiles as u64) * (num_kg as u64) * if is_w3a16 { 96 } else { 256 };
        params.expert_sc_stride = (p.hidden as u64) * (num_kg as u64);
        params.wgs_per_group = wgs_per_group;
        params.m_chunks = 1;
        params.k_merge = k_merge;
        params.group_stride = 8;
        params.num_n_tiles = num_n_tiles;
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        dispatch_kernel!(
            self.0, sink, hot: key,
            1d(local_x, p.num_groups * wgs_per_group),
            [pod: &params.to_le_bytes()]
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
        let group_size = if is_w3a16 { 64 } else { 128 };
        ensure_l0_arg!(
            s2.m > 0
                && s1.hidden > 0
                && (s1.hidden % 16) == 0
                && s1.inter > 0
                && (s1.inter % group_size) == 0,
            "moe_down_grouped_accum invalid dims: m={}, hidden={}, inter={}",
            s2.m,
            s1.hidden,
            s1.inter
        );
        self.moe_down_grouped_stage1(sink, is_w3a16, s1, s2.m)?;
        if !is_w3a16 {
            return self.moe_w4a16_down_reduce_stage2(sink, s2, None, &[]);
        }
        let (vec64, num_vec_tiles, local_w) = reduce_stage2_geom(s2.hidden);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeW3a16DownReduceStage2 { vec64 },
            2d((local_w as u32, 1), (ceil_div(num_vec_tiles, local_w) as u32, s2.m as u32)),
            [i32: num_vec_tiles, ptr: s2.tok_hot_cnt, ptr: s2.tok_hot_pair_ids, i32: s2.top_k,
             ptr: s2.pair_out_half, i32: s2.hidden, opt: s2.residual_add, ptr: s2.y]
        )
    }

    /// Grouped multi-token `W4A16_G128` MoE Down-projection + fused 4-stream HC post-injection,
    /// with optional folded `W4A16_G128` `shared_dn` GEMV for `M = 1..4`.
    pub fn moe_w4a16_down_grouped_accum_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceHcInjectParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0
                && s1.hidden > 0
                && (s1.hidden % 16) == 0
                && s1.inter > 0
                && (s1.inter % 128) == 0,
            "moe_w4a16_down_grouped_accum_hc_inject invalid dims: m={}, hidden={}, inter={}",
            s2.m,
            s1.hidden,
            s1.inter
        );
        if (2..=4).contains(&s2.m) {
            return self.moe_w4a16_down_mb_hc_inject(
                sink,
                &MoeW4a16DownMbHcInjectParams {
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
                },
                s2.m,
                0,
                None,
                &[],
            );
        }
        self.moe_down_grouped_stage1(sink, false, s1, s2.m)?;
        if s2.shared_mid != 0 && s2.sh_post != 0 {
            return self.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(sink, s2, 0, None, &[]);
        }
        self.moe_w4a16_down_reduce_stage2_hc_inject(sink, s2, None, &[])
    }

    /// Heterogeneous-WG fused MoE Router Stage-1 GEMV + Shared-Expert `W4A16_G128` Gate+Up+SiLU (`m in {1..4}`).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring device ABI operands"
    )]
    pub fn moe_router_stage1_with_shared_gu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        router_w: u64,
        router_bias: Option<u64>,
        logits_scratch: u64,
        num_experts: i32,
        hidden: i32,
        shared_gu: SharedGuFusedArgs,
        m: i32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=512).contains(&num_experts)
                && hidden > 0
                && (hidden % 128) == 0
                && shared_gu.sh_inter > 0
                && (shared_gu.sh_inter % 16) == 0
                && (1..=4).contains(&m),
            "moe_router_stage1_with_shared_gu invalid params: E={num_experts}, hidden={hidden}, sh_inter={}, m={m}",
            shared_gu.sh_inter
        );
        let (router_wgs, num_sh_tiles) = (ceil_div(num_experts, 4), shared_gu.sh_inter / 16);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouterStage1WithSharedGu { m_idx: (m - 1) as usize },
            1d(16, router_wgs + num_sh_tiles),
            [i32: router_wgs, i32: hidden / 32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
             ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
             ptr: shared_gu.qw, ptr: shared_gu.sc, ptr: shared_gu.out_mid,
             if m >= 2 => { i32: shared_gu.sh_inter }]
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared MoE router stage-1 helper"
    )]
    fn launch_router_512_stage1<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        router_w: u64,
        router_bias: Option<u64>,
        logits_scratch: u64,
        num_experts: i32,
        hidden: i32,
        shared_gu: Option<SharedGuFusedArgs>,
        m: i32,
    ) -> L0Result<()> {
        let num_c32 = hidden / 32;
        if m == 1 {
            if let Some(sh) = shared_gu
                .filter(|sh| (hidden % 128) == 0 && sh.sh_inter > 0 && (sh.sh_inter % 16) == 0)
            {
                let (router_wgs, num_sh_tiles) = (ceil_div(num_experts, 8), sh.sh_inter / 16);
                return dispatch_kernel!(
                    self.0, sink, hot: HotKernel::MoeRouterStage1SharedGuGateM1,
                    1d(16, router_wgs + num_sh_tiles),
                    [i32: router_wgs, i32: num_c32, i32: num_experts, ptr: router_w, i32: hidden,
                     ptr: x, ptr: logits_scratch, opt: router_bias, i32: hidden / 128, i32: num_sh_tiles,
                     ptr: sh.qw, ptr: sh.sc, ptr: sh.out_mid]
                );
            }
        }
        if let Some(sh) = shared_gu {
            return self.moe_router_stage1_with_shared_gu(
                sink,
                x,
                router_w,
                router_bias,
                logits_scratch,
                num_experts,
                hidden,
                sh,
                m,
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkStage1 { m_idx: (m - 1) as usize },
            1d(32, ceil_div(num_experts, 8)),
            [i32: num_c32, i32: num_experts, i32: hidden, ptr: router_w, ptr: x,
             ptr: logits_scratch, opt: router_bias]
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
        shared_gu: Option<SharedGuFusedArgs>,
    ) -> L0Result<()> {
        check_router_512_dims(
            "moe_router_512_topk",
            m,
            8,
            p.num_experts,
            p.top_k,
            p.hidden,
        )?;
        let do_shared = p.out_shared_hc_post != 0 && p.mlp_hc_post != 0;
        self.launch_router_512_stage1(
            sink,
            p.x,
            router_w,
            router_bias,
            p.logits_scratch,
            p.num_experts,
            p.hidden,
            shared_gu,
            m,
        )?;
        let mut params = *p;
        params.num_c32 = p.hidden / 32;
        params.use_sigmoid = u32::from(p.use_sigmoid != 0);
        params.norm_topk_prob = u32::from(p.norm_topk_prob != 0);
        params.broadcast_mlp_post = u32::from(m > 1 && p.broadcast_mlp_post != 0);
        if m == 1 {
            let key = if p.num_experts <= 256 {
                HotKernel::MoeRouterStage2Fast256M1
            } else {
                HotKernel::MoeRouterStage2Fast512M1
            };
            return dispatch_kernel!(
                self.0, sink, hot: key,
                1d(16, 1 + i32::from(do_shared)),
                [pod: &params.to_le_bytes()]
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkStage2 { m_idx: (m - 1) as usize },
            1d(16, m + i32::from(do_shared)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// 2-stage `M=2..4` MoE router GEMV + fused Top-K + `DeviceHotBatchMeta` builder.
    pub fn moe_router_512_topk_mb_with_batch_meta<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        router_w: u64,
        router_bias: Option<u64>,
        p: &MoeRouter512Stage2MetaParams,
        m: i32,
        shared_gu: Option<SharedGuFusedArgs>,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m >= 2,
            "moe_router_512_topk_mb_with_batch_meta requires m >= 2 (got {m})"
        );
        check_router_512_dims(
            "moe_router_512_topk_mb_with_batch_meta",
            m,
            4,
            p.num_experts,
            p.top_k,
            p.hidden,
        )?;
        self.launch_router_512_stage1(
            sink,
            p.x,
            router_w,
            router_bias,
            p.logits_scratch,
            p.num_experts,
            p.hidden,
            shared_gu,
            m,
        )?;
        let key = if m == 2 {
            HotKernel::MoeRouter512TopkM2Stage2Meta
        } else {
            HotKernel::MoeRouter512TopkMbStage2Meta {
                m_idx: (m - 3) as usize,
            }
        };
        let do_shared = p.out_shared_hc_post != 0 && p.mlp_hc_post != 0;
        let mut params = *p;
        params.use_sigmoid = u32::from(p.use_sigmoid != 0);
        params.norm_topk_prob = u32::from(p.norm_topk_prob != 0);
        params.broadcast_mlp_post = u32::from(p.broadcast_mlp_post != 0);
        params.pad = 0;
        dispatch_kernel!(
            self.0, sink, hot: key,
            1d(if m == 2 { 32 } else { 64 }, 1 + i32::from(do_shared)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// 2-launch chunk-batched MoE router GEMM + exact Top-K + optional shared gate for prefill (`1 <= m <= 512`).
    pub fn moe_router_512_topk_prefill<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        router_w: u64,
        router_bias: Option<u64>,
        p: &MoeRouter512PrefillParams,
    ) -> L0Result<()> {
        check_router_512_dims(
            "moe_router_512_topk_prefill",
            p.m,
            512,
            p.num_experts,
            p.top_k,
            p.hidden,
        )?;
        let (n_m_tiles, n_e_wgs) = (ceil_div(p.m, 8), ceil_div(p.num_experts, 8));
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkPrefillStage1,
            2d((32, 1), (n_e_wgs as u32, n_m_tiles as u32)),
            [i32: p.m, i32: p.hidden / 32, i32: p.num_experts, i32: p.hidden, ptr: router_w, ptr: p.x,
             ptr: p.logits_scratch, opt: router_bias]
        )?;
        let do_shared = p.out_shared_hc_post != 0 && p.mlp_hc_post != 0;
        let mut params = *p;
        params.use_sigmoid = u32::from(p.use_sigmoid != 0);
        params.norm_topk_prob = u32::from(p.norm_topk_prob != 0);
        params.broadcast_mlp_post = u32::from(p.broadcast_mlp_post != 0);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::MoeRouter512TopkPrefillStage2,
            1d(16, p.m + if do_shared { n_m_tiles } else { 0 }),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Batched active-expert `W3A16_G64` Down+Weighted-Accum for decode (`M=1`).
    pub fn moe_w3a16_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &MoeM1DownAccumParams,
        split_k: i32,
    ) -> L0Result<()> {
        check_moe_dims("moe_w3a16_down_accum", p.num_active, p.hidden, p.inter, 64)?;
        let num_kg = p.inter / 64;
        let base_sk = if split_k <= 0 {
            if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        let sk = clamp_split_k_pow2(base_sk, num_kg);
        let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, p.hidden / 16);
        let mut params = *p;
        params.experts_global_scales = 0;
        params.experts_bias = 0;
        params.expert_qw_stride = ((p.hidden as u64) / 16) * (num_kg as u64) * 96;
        params.expert_sc_stride = (p.hidden as u64) * (num_kg as u64);
        params.num_k_groups = num_kg;
        params.padded_k_groups = 0;
        params.num_n_tiles = num_n_tiles;
        dispatch_kernel!(
            self.0, sink,
            hot: HotKernel::MoeW3a16DownAccum { sk_idx: HotKernel::moe_dn_sk_idx(sk).unwrap_or(0) },
            1d(wg_tiles * 8 * sk, ceil_div(num_n_tiles, wg_tiles)),
            [pod: &params.to_le_bytes()]
        )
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
