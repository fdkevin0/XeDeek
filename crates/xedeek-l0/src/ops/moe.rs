//! MoE W3A16/W4A16 expert GEMV and hot-pack device launcher wrappers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::catalog::{ComputeSink, KernelCatalog};

/// Zero-cost borrowed facade for MoE W3A16/W4A16 expert GEMV and hot-pack device kernels.
#[derive(Clone, Copy)]
pub struct MoeKernels<'a>(&'a KernelCatalog);

impl<'a> MoeKernels<'a> {
    /// Borrow the MoE kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }
    // -----------------------------------------------------------------------
    // 2. MoE W3A16_G64 Gate+Up SwiGLU & W4A16_G128 Down Accum
    // -----------------------------------------------------------------------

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
        if num_active <= 0 || inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w3a16_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
            )));
        }
        let num_kg = hidden / 64;
        let mut sk = if split_k <= 0 {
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
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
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
        let local = (wg_tiles * sk) as u32;
        let num_tiles = inter / 16;
        let total_tiles = num_active * num_tiles;
        let num_wgs = ((total_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = ((2 * inter) as u64 / 16) * (num_kg as u64) * 96;
        let expert_sc_stride = ((2 * inter) as u64) * (num_kg as u64);

        // Capture order from launch_moe_w3a16_gate_up_swiglu_impl:
        // [0] num_tiles, [1] total_tiles, [2] active_expert_ids, [3] num_k_groups,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc,
        // [7] expert_sc_stride (u64), [8] x, (if softcap: gate_cap, up_cap),
        // [next] out_mid, [last] inter
        let mut args = LaunchArgs::new()
            .scalar_i32(num_tiles)
            .scalar_i32(total_tiles)
            .device_addr(active_expert_ids)
            .scalar_i32(num_kg)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(x);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
        args = args.device_addr(out_mid).scalar_i32(inter);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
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
        if num_active <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 128) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
            )));
        }
        let num_kg = inter / 128;
        let mut sk = if split_k <= 0 {
            if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeW4a16DownAccum { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_down_accum_implILi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * (num_kg as u64);

        // Capture order from launch_moe_down_accum_impl:
        // [0] num_k_groups, [1] num_n_tiles, [2] num_active, [3] active_expert_ids,
        // [4] active_expert_weights, [5] x_mid, [6] inter, [7] experts_qw,
        // [8] expert_qw_stride (u64), [9] experts_sc, [10] expert_sc_stride (u64),
        // [11] residual_add, [12] y
        let args = LaunchArgs::new()
            .scalar_i32(num_kg)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_active)
            .device_addr(active_expert_ids)
            .device_addr(active_expert_weights)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(residual_add.unwrap_or(0))
            .device_addr(y);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch batched active-expert `W4A16_G128` down-projection with fused 4-stream HC
    /// post-injection epilogue and optional folded `W4A16_G128` `shared_dn` (`M = 1`):
    /// `x_hc[s, :] += mlp_post[s] * moe_out + sh_post[s] * sh_out`.
    /// When `shared_dn` is `Some((shared_mid, shared_dn_qw, shared_dn_sc))`, `sh_out` is
    /// computed directly in-kernel without reading `shared_out`.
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
        if num_active <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 128) != 0
            || (has_sh_src != sh_post.is_some())
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_accum_hc_inject invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
            )));
        }
        let num_kg = inter / 128;
        let mut sk = if split_k <= 0 {
            if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let hot = HotKernel::moe_dn_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownAccumHcInject { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_down_accum_hc_inject_implILi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * (num_kg as u64);
        let (sh_mid, sh_qw, sh_sc) = shared_dn.unwrap_or((0, 0, 0));

        let args = LaunchArgs::new()
            .scalar_i32(num_kg)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_active)
            .device_addr(active_expert_ids)
            .device_addr(active_expert_weights)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(sh_mid)
            .device_addr(sh_qw)
            .device_addr(sh_sc)
            .device_addr(sh_post.unwrap_or(0))
            .device_addr(mlp_post)
            .device_addr(shared_out.unwrap_or(0))
            .scalar_i32(hidden)
            .device_addr(x_hc);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch multi-token grouped `W4A16_G128` Stage 2 reduction with fused 4-stream HC
    /// post-injection epilogue:
    /// `x_hc[tok, s, :] += mlp_post[tok * mlp_post_stride + s] * moe_out + sh_post[tok * sh_post_stride + s] * shared_out`.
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
        if m <= 0
            || top_k <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || (shared_out.is_some() != sh_post.is_some())
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_reduce_stage2_hc_inject invalid dims: m={m}, top_k={top_k}, hidden={hidden}"
            )));
        }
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
        let red_wgs = ((num_vec_tiles + local_w - 1) / local_w) as u32;

        let args = LaunchArgs::new()
            .scalar_i32(num_vec_tiles)
            .device_addr(tok_hot_cnt)
            .device_addr(tok_hot_pair_ids)
            .scalar_i32(top_k)
            .device_addr(pair_out_scratch)
            .scalar_i32(hidden)
            .device_addr(mlp_post)
            .scalar_i32(mlp_post_stride)
            .device_addr(shared_out.unwrap_or(0))
            .device_addr(sh_post.unwrap_or(0))
            .scalar_i32(sh_post_stride)
            .device_addr(x_hc);

        sink.launch_kernel(
            kernel,
            GroupSize::new(local_w as u32, 1, 1),
            GroupCount::new(red_wgs, m as u32, 1),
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
        if !(1..=4).contains(&m)
            || top_k <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 128) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_reduce_stage2_hc_inject_shared_dn invalid dims: m={m}, top_k={top_k}, hidden={hidden}, inter={inter}"
            )));
        }
        let num_kg = inter / 128;
        let mut sk = if split_k <= 0 {
            if (num_kg % 4) == 0 {
                4
            } else if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let hot = HotKernel::moe_dn_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownReduceStage2HcInjectSharedDn { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi{sk}EE")
        })?;

        let wg_tiles = 16 / sk;
        let local = (wg_tiles * sk) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;

        let args = LaunchArgs::new()
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_kg)
            .scalar_i32(m)
            .device_addr(shared_mid)
            .scalar_i32(inter)
            .device_addr(shared_dn_qw)
            .device_addr(shared_dn_sc)
            .device_addr(tok_hot_cnt)
            .device_addr(tok_hot_pair_ids)
            .scalar_i32(top_k)
            .device_addr(pair_out_scratch)
            .scalar_i32(hidden)
            .device_addr(mlp_post)
            .scalar_i32(mlp_post_stride)
            .device_addr(sh_post)
            .scalar_i32(sh_post_stride)
            .device_addr(x_hc);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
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
        let args = LaunchArgs::new()
            .scalar_i32(top_k)
            .device_addr(d_hot_cnt.unwrap_or(0))
            .device_addr(d_k_eff.unwrap_or(0))
            .device_addr(d_routed_ids)
            .device_addr(d_slot_table_layer)
            .device_addr(d_hot_slots)
            .device_addr(d_hot_wts)
            .device_addr(d_routed_wts);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(1),
            GroupCount::d1(1),
            &args,
            signal,
            wait,
        )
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
        let has_sh_src = shared_out.is_some() || shared_dn.is_some();
        if num_groups <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 128) != 0
            || (has_sh_src != sh_post.is_some())
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_m2_hc_inject invalid dims: num_groups={num_groups}, hidden={hidden}, inter={inter}"
            )));
        }
        let num_kg = inter / 128;
        let mut sk = if split_k <= 0 {
            if (num_kg % 4) == 0 {
                4
            } else if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeW4a16DownM2HcInject { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_w4a16_down_m2_hc_inject_implILi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * (num_kg as u64);
        let (sh_mid, sh_qw, sh_sc) = shared_dn.unwrap_or((0, 0, 0));

        let args = LaunchArgs::new()
            .scalar_i32(num_kg)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_groups)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(group_pair_ids)
            .device_addr(group_tok_ids)
            .device_addr(group_tok_wts)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(sh_mid)
            .device_addr(sh_qw)
            .device_addr(sh_sc)
            .device_addr(sh_post.unwrap_or(0))
            .device_addr(mlp_post)
            .scalar_i32(mlp_post_stride)
            .device_addr(shared_out.unwrap_or(0))
            .scalar_i32(sh_post_stride)
            .scalar_i32(hidden)
            .device_addr(x_hc);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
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
        if m == 2 {
            return self.moe_w4a16_down_m2_hc_inject(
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
                num_groups,
                hidden,
                inter,
                split_k,
                signal,
                wait,
            );
        }
        let has_sh_src = shared_out.is_some() || shared_dn.is_some();
        if !(3..=4).contains(&m)
            || num_groups <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 128) != 0
            || (has_sh_src != sh_post.is_some())
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_w4a16_down_mb_hc_inject invalid dims: m={m}, num_groups={num_groups}, hidden={hidden}, inter={inter}"
            )));
        }
        let num_kg = inter / 128;
        let mut sk = if split_k <= 0 {
            if (num_kg % 4) == 0 {
                4
            } else if (num_kg % 2) == 0 {
                2
            } else {
                1
            }
        } else {
            split_k.min(4)
        };
        while sk > 1 && num_kg < sk {
            sk /= 2;
        }
        let m_idx = (m - 3) as usize;
        let hot = HotKernel::moe_dn_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeW4a16DownMbHcInject { m_idx, sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
            format!("launch_moe_w4a16_down_mb_hc_inject_implILi{m}ELi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * (num_kg as u64);
        let (sh_mid, sh_qw, sh_sc) = shared_dn.unwrap_or((0, 0, 0));

        let args = LaunchArgs::new()
            .scalar_i32(num_kg)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_groups)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(group_pair_ids)
            .device_addr(group_tok_ids)
            .device_addr(group_tok_wts)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(sh_mid)
            .device_addr(sh_qw)
            .device_addr(sh_sc)
            .device_addr(sh_post.unwrap_or(0))
            .device_addr(mlp_post)
            .scalar_i32(mlp_post_stride)
            .device_addr(shared_out.unwrap_or(0))
            .scalar_i32(sh_post_stride)
            .scalar_i32(hidden)
            .device_addr(x_hc);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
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
        if !(1..=512).contains(&m)
            || !(1..=512).contains(&num_experts)
            || !(1..=16).contains(&top_k)
            || max_groups_bound <= 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_build_prefill_hot_meta_dev invalid dims: m={m}, E={num_experts}, top_k={top_k}, max_groups={max_groups_bound}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeBuildPrefillHotMetaDev),
            KernelUnit::MoeW4a16,
            || "launch_moe_build_prefill_hot_meta_dev".to_owned(),
        )?;
        let args = LaunchArgs::new()
            .scalar_i32(m)
            .scalar_i32(num_experts)
            .scalar_i32(top_k)
            .scalar_i32(max_groups_bound)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .device_addr(d_k_eff.unwrap_or(0))
            .device_addr(d_routed_ids)
            .device_addr(d_slot_table_layer)
            .device_addr(tok_hot_cnt)
            .device_addr(d_routed_wts)
            .device_addr(group_tok_ids)
            .device_addr(group_pair_ids)
            .device_addr(group_tok_wts)
            .device_addr(tok_hot_pair_ids);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(32),
            GroupCount::d1(1),
            &args,
            signal,
            wait,
        )
    }
}
