//! MoE W3A16/W4A16 expert GEMV and hot-pack device launcher wrappers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

#[inline]
fn select_split_k(num_kg: i32, requested: i32, max_auto: i32, max_clamp: i32) -> i32 {
    let mut sk = if requested <= 0 {
        if max_auto >= 8 && (num_kg % 8) == 0 {
            8
        } else if max_auto >= 4 && (num_kg % 4) == 0 {
            4
        } else if max_auto >= 2 && (num_kg % 2) == 0 {
            2
        } else {
            1
        }
    } else {
        requested.min(max_clamp)
    };
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    sk
}

/// Zero-cost borrowed facade for MoE W3A16/W4A16 expert GEMV and hot-pack device kernels.
#[derive(Clone, Copy)]
pub struct MoeKernels<'a>(&'a KernelCatalog);

impl<'a> MoeKernels<'a> {
    /// Borrow the MoE kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch Stage 2 deterministic FP32 reduction (`pair_out_half` -> `y[m, hidden]`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_w4a16_down_reduce_stage2<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        pair_out_half: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        y: u64,
        m: i32,
        top_k: i32,
        hidden: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let vec64 = (hidden % 64) == 0;
        let kernel = self.0.hot_or_find(
            Some(HotKernel::MoeW4a16DownReduceStage2 { vec64 }),
            KernelUnit::MoeW4a16,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_w4a16_down_reduce_stage2ERN")
                    && (k.name().ends_with("0_") != vec64)
            },
        )?;
        let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
        let num_vec_tiles = hidden / vec_w;
        let args = launch_args![
            i32: num_vec_tiles, ptr: tok_hot_cnt, ptr: tok_hot_pair_ids, i32: top_k,
            ptr: pair_out_half, i32: hidden, opt: residual_add, ptr: y,
        ];
        sink.launch_2d(
            kernel,
            (local_w as u32, 1),
            (((num_vec_tiles + local_w - 1) / local_w) as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched active-expert `W3A16_G64` fused gate + up + SwiGLU (`M = 1`).
    pub fn moe_w3a16_gate_up_swiglu<S: ComputeSink + ?Sized>(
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
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_active > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 64) == 0,
            "moe_w3a16_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
        );
        let num_kg = hidden / 64;
        let sk = select_split_k(num_kg, split_k, 8, 8);
        let softcap = gate_cap > 0.0 || up_cap > 0.0;
        let hot = HotKernel::moe_gu_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW3a16GateUpSwiglu { sk_idx, softcap });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW3a16, || {
            format!(
                "launch_moe_w3a16_gate_up_swiglu_implILi{sk}E{}E",
                if softcap { "Lb1" } else { "Lb0" }
            )
        })?;
        let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
        let (num_tiles, total_tiles) = (inter / 16, num_active * (inter / 16));
        let args = launch_args![
            i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_kg,
            ptr: experts_qw, u64: ((2 * inter) as u64 / 16) * (num_kg as u64) * 96,
            ptr: experts_sc, u64: ((2 * inter) as u64) * (num_kg as u64), ptr: x,
            if softcap => { f32: gate_cap, f32: up_cap },
            ptr: out_mid, i32: inter,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ((total_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with weighted SLM reduction.
    pub fn moe_w4a16_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        active_expert_ids: u64,
        active_expert_weights: u64,
        y: u64,
        num_active: i32,
        hidden: i32,
        inter: i32,
        residual_add: Option<u64>,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 128) == 0,
            "moe_w4a16_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        );
        let num_kg = inter / 128;
        let sk = select_split_k(num_kg, split_k, 2, 4);
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeW4a16DownAccum { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_down_accum_implILi{sk}EE")
        })?;
        let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, hidden / 16);
        let args = launch_args![
            i32: num_kg, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
            ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
            u64: (hidden as u64) * (inter as u64) / 8, ptr: experts_sc,
            u64: (hidden as u64) * (num_kg as u64), opt: residual_add, ptr: y,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * 8 * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with fused 4-stream HC
    /// post-injection epilogue and optional folded `W4A16_G128` `shared_dn` (`M = 1`).
    pub fn moe_w4a16_down_accum_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        active_expert_ids: u64,
        active_expert_weights: u64,
        x_hc: u64,
        mlp_post: u64,
        shared_out: Option<u64>,
        sh_post: Option<u64>,
        shared_dn: Option<(u64, u64, u64)>,
        num_active: i32,
        hidden: i32,
        inter: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let has_sh_src = shared_out.is_some() || shared_dn.is_some();
        ensure_l0_arg!(
            num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 128) == 0 && (has_sh_src == sh_post.is_some()),
            "moe_w4a16_down_accum_hc_inject invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        );
        let num_kg = inter / 128;
        let sk = select_split_k(num_kg, split_k, 2, 4);
        let hot = HotKernel::moe_dn_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownAccumHcInject { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_down_accum_hc_inject_implILi{sk}EE")
        })?;
        let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, hidden / 16);
        let (sh_mid, sh_qw, sh_sc) = shared_dn.unwrap_or((0, 0, 0));
        let args = launch_args![
            i32: num_kg, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
            ptr: active_expert_weights, ptr: x_mid, i32: inter, ptr: experts_qw,
            u64: (hidden as u64) * (inter as u64) / 8, ptr: experts_sc,
            u64: (hidden as u64) * (num_kg as u64), ptr: sh_mid, ptr: sh_qw, ptr: sh_sc,
            opt: sh_post, ptr: mlp_post, opt: shared_out, i32: hidden, ptr: x_hc,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * 8 * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch multi-token grouped `W4A16_G128` Stage 2 reduction with fused 4-stream HC post-injection.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        pair_out_scratch: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        x_hc: u64,
        mlp_post: u64,
        mlp_post_stride: i32,
        shared_out: Option<u64>,
        sh_post: Option<u64>,
        sh_post_stride: i32,
        m: i32,
        top_k: i32,
        hidden: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && top_k > 0 && hidden > 0 && (hidden % 16) == 0 && (shared_out.is_some() == sh_post.is_some()),
            "moe_w4a16_down_reduce_stage2_hc_inject invalid dims: m={m}, top_k={top_k}, hidden={hidden}"
        );
        let vec64 = (hidden % 64) == 0;
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeW4a16DownReduceStage2HcInject { vec64 }),
            KernelUnit::MoeW4a16,
            || {
                if vec64 {
                    "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE".to_owned()
                } else {
                    "launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi16ELi16EE".to_owned()
                }
            },
        )?;
        let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
        let num_vec_tiles = hidden / vec_w;
        let args = launch_args![
            i32: num_vec_tiles, ptr: tok_hot_cnt, ptr: tok_hot_pair_ids, i32: top_k,
            ptr: pair_out_scratch, i32: hidden, ptr: mlp_post, i32: mlp_post_stride,
            opt: shared_out, opt: sh_post, i32: sh_post_stride, ptr: x_hc,
        ];
        sink.launch_2d(
            kernel,
            (local_w as u32, 1),
            (((num_vec_tiles + local_w - 1) / local_w) as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch `M = 1..4` grouped `W4A16_G128` Stage 2 reduction with folded `W4A16_G128`
    /// `shared_dn` GEMV and fused 4-stream HC post-injection epilogue.
    pub fn moe_w4a16_down_reduce_stage2_hc_inject_shared_dn<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        pair_out_scratch: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        shared_mid: u64,
        shared_dn_qw: u64,
        shared_dn_sc: u64,
        x_hc: u64,
        mlp_post: u64,
        mlp_post_stride: i32,
        sh_post: u64,
        sh_post_stride: i32,
        m: i32,
        top_k: i32,
        hidden: i32,
        inter: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&m) && top_k > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 128) == 0,
            "moe_w4a16_down_reduce_stage2_hc_inject_shared_dn invalid dims: m={m}, top_k={top_k}, hidden={hidden}, inter={inter}"
        );
        let num_kg = inter / 128;
        let sk = select_split_k(num_kg, split_k, 4, 4);
        let hot = HotKernel::moe_dn_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi{sk}EE")
        })?;
        let (wg_tiles, num_n_tiles) = (16 / sk, hidden / 16);
        let args = launch_args![
            i32: num_n_tiles, i32: num_kg, i32: m, ptr: shared_mid, i32: inter,
            ptr: shared_dn_qw, ptr: shared_dn_sc, ptr: tok_hot_cnt, ptr: tok_hot_pair_ids,
            i32: top_k, ptr: pair_out_scratch, i32: hidden, ptr: mlp_post, i32: mlp_post_stride,
            ptr: sh_post, i32: sh_post_stride, ptr: x_hc,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch device-side hot-expert `DispatchPack` builder (`launch_moe_build_hot_pack_dev`).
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
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeBuildHotPackDev),
            KernelUnit::MoeW4a16,
            || "launch_moe_build_hot_pack_dev".to_owned(),
        )?;
        let args = launch_args![
            i32: top_k, opt: d_hot_cnt, opt: d_k_eff, ptr: d_routed_ids,
            ptr: d_slot_table_layer, ptr: d_hot_slots, ptr: d_hot_wts, ptr: d_routed_wts,
        ];
        sink.launch_1d(kernel, 1, 1, &args, signal, wait)
    }

    /// 1-stage `M=2` grouped `W4A16_G128` MoE down projection + folded `shared_dn` + 4-stream HC post-inject.
    pub fn moe_w4a16_down_m2_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_tok_ids: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        x_hc: u64,
        mlp_post: u64,
        mlp_post_stride: i32,
        shared_out: Option<u64>,
        sh_post: Option<u64>,
        sh_post_stride: i32,
        shared_dn: Option<(u64, u64, u64)>,
        num_groups: i32,
        hidden: i32,
        inter: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.moe_w4a16_down_mb_hc_inject(
            sink,
            x_mid,
            experts_qw,
            experts_sc,
            group_slots,
            group_tok_cnt,
            group_tok_ids,
            group_pair_ids,
            group_tok_wts,
            x_hc,
            mlp_post,
            mlp_post_stride,
            shared_out,
            sh_post,
            sh_post_stride,
            shared_dn,
            2,
            num_groups,
            hidden,
            inter,
            split_k,
            signal,
            wait,
        )
    }

    /// 1-stage `M=2..4` grouped `W4A16_G128` MoE down projection + folded `shared_dn` + 4-stream HC post-inject.
    pub fn moe_w4a16_down_mb_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_tok_ids: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        x_hc: u64,
        mlp_post: u64,
        mlp_post_stride: i32,
        shared_out: Option<u64>,
        sh_post: Option<u64>,
        sh_post_stride: i32,
        shared_dn: Option<(u64, u64, u64)>,
        m: i32,
        num_groups: i32,
        hidden: i32,
        inter: i32,
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let has_sh_src = shared_out.is_some() || shared_dn.is_some();
        ensure_l0_arg!(
            (2..=4).contains(&m)
                && num_groups > 0
                && hidden > 0
                && (hidden % 16) == 0
                && inter > 0
                && (inter % 128) == 0
                && (has_sh_src == sh_post.is_some()),
            "moe_w4a16_down_mb_hc_inject invalid dims: m={m}, num_groups={num_groups}, hidden={hidden}, inter={inter}"
        );
        let num_kg = inter / 128;
        let sk = select_split_k(num_kg, split_k, 4, 4);
        let hot = HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| {
            if m == 2 {
                HotKernel::MoeW4a16DownM2HcInject { sk_idx }
            } else {
                HotKernel::MoeW4a16DownMbHcInject {
                    m_idx: (m - 3) as usize,
                    sk_idx,
                }
            }
        });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            if m == 2 {
                format!("launch_moe_w4a16_down_m2_hc_inject_implILi{sk}EE")
            } else {
                format!("launch_moe_w4a16_down_mb_hc_inject_implILi{m}ELi{sk}EE")
            }
        })?;
        let (wg_tiles, num_n_tiles) = (if sk == 1 { 2 } else { 1 }, hidden / 16);
        let (sh_mid, sh_qw, sh_sc) = shared_dn.unwrap_or((0, 0, 0));
        let args = launch_args![
            i32: num_kg, i32: num_n_tiles, i32: num_groups, ptr: group_slots, ptr: group_tok_cnt,
            ptr: experts_qw, u64: (hidden as u64) * (inter as u64) / 8, ptr: experts_sc,
            u64: (hidden as u64) * (num_kg as u64), ptr: group_pair_ids, ptr: group_tok_ids,
            ptr: group_tok_wts, ptr: x_mid, i32: inter, ptr: sh_mid, ptr: sh_qw, ptr: sh_sc,
            opt: sh_post, ptr: mlp_post, i32: mlp_post_stride, opt: shared_out, i32: sh_post_stride,
            i32: hidden, ptr: x_hc,
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * 8 * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch zero-sync 32-thread parallel device-side `PrefillMoeMeta` builder for
    /// full-resident prefill chunks (`m <= 512`, `num_experts <= 512`, `top_k <= 16`).
    pub fn moe_build_prefill_hot_meta_dev<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        d_routed_ids: u64,
        d_routed_wts: u64,
        d_k_eff: Option<u64>,
        d_slot_table_layer: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_tok_ids: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        m: i32,
        num_experts: i32,
        top_k: i32,
        max_groups_bound: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=512).contains(&m) && (1..=512).contains(&num_experts) && (1..=16).contains(&top_k) && max_groups_bound > 0,
            "moe_build_prefill_hot_meta_dev invalid dims: m={m}, E={num_experts}, top_k={top_k}, max_groups={max_groups_bound}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeBuildPrefillHotMetaDev),
            KernelUnit::MoeW4a16,
            || "launch_moe_build_prefill_hot_meta_dev".to_owned(),
        )?;
        let args = launch_args![
            i32: m, i32: num_experts, i32: top_k, i32: max_groups_bound, ptr: group_slots,
            ptr: group_tok_cnt, opt: d_k_eff, ptr: d_routed_ids, ptr: d_slot_table_layer,
            ptr: tok_hot_cnt, ptr: d_routed_wts, ptr: group_tok_ids, ptr: group_pair_ids,
            ptr: group_tok_wts, ptr: tok_hot_pair_ids,
        ];
        sink.launch_1d(kernel, 32, 1, &args, signal, wait)
    }
}
