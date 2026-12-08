//! Native lossless `NVFP4_G16` (`4.50 bpp`) dense linear and MoE expert kernel launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::moe_ops::MoeKernels;
use crate::unit::KernelUnit;

/// Zero-cost borrowed facade for native `NVFP4_G16` dense linear and MoE expert kernels.
#[derive(Clone, Copy)]
pub struct Nvfp4Kernels<'a>(&'a KernelCatalog);

impl<'a> Nvfp4Kernels<'a> {
    /// Borrow the `NVFP4_G16` kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch unified `NVFP4_G16` linear projection:
    /// `Y[m, n] = (X[m, k] * W_nvfp4^T) * global_scale + residual_add`.
    pub fn nvfp4_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        global_scale: f32,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n > 0 && (n % 16) == 0 && k > 0 && (k % 64) == 0,
            "NVFP4_G16 requires m>0, n>0 (n%16==0), k>0 (k%64==0); got m={m}, n={n}, k={k}"
        );
        let (num_n_tiles, num_k_blocks) = (n / 16, k / 64);
        if m == 1 {
            let sk = select_nvfp4_split_k(n, k, 16);
            let hot = HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::Nvfp4GemvSlm { sk_idx });
            let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
                format!("launch_nvfp4_gemv_slmILi{sk}EE")
            })?;
            let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
            let args = launch_args![
                i32: num_k_blocks, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales,
                f32: global_scale, opt: residual_add, ptr: y,
            ];
            return sink.launch_1d(
                kernel,
                (wg_tiles * sk) as u32,
                ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
                &args,
                signal,
                wait,
            );
        }
        if m <= 8 {
            let sk = select_nvfp4_split_k(n, k, 8);
            let hot = HotKernel::q8_linear_sk_idx(sk).map(|sk_idx| HotKernel::Nvfp4DpasVerify {
                m_idx: (m - 2) as usize,
                sk_idx,
            });
            let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
                format!("launch_nvfp4_dpas_verify_slmILi{m}ELi{sk}EE")
            })?;
            let wg_tiles = 16 / sk;
            let args = launch_args![
                i32: num_k_blocks, i32: num_n_tiles, ptr: scales, ptr: qweight, ptr: x,
                i32: k, f32: global_scale, opt: residual_add, i32: n, ptr: y,
            ];
            return sink.launch_1d(
                kernel,
                (wg_tiles * sk) as u32,
                ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
                &args,
                signal,
                wait,
            );
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::Nvfp4DpasPrefill),
            KernelUnit::Nvfp4,
            || "launch_nvfp4_dpas_prefillE".to_owned(),
        )?;
        let args = launch_args![
            i32: num_n_tiles, i32: m, i32: num_k_blocks, i32: k, ptr: x, ptr: scales,
            ptr: qweight, f32: global_scale, i32: n, opt: residual_add, ptr: y,
        ];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((num_n_tiles + 15) / 16) as u32, ((m + 7) / 8) as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch active-expert `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_gate_up_swiglu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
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
            "moe_nvfp4_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
        );
        let num_kb = hidden / 64;
        let mut sk = if split_k <= 0 {
            if (num_kb % 8) == 0 {
                8
            } else if (num_kb % 4) == 0 {
                4
            } else {
                1
            }
        } else if split_k >= 8 {
            8
        } else if split_k >= 4 {
            4
        } else {
            1
        };
        while sk > 1 && num_kb < sk {
            sk = if sk == 8 { 4 } else { 1 };
        }
        let softcap = gate_cap > 0.0 || up_cap > 0.0;
        let hot = HotKernel::moe_gu_sk_idx(sk)
            .map(|sk_idx| HotKernel::MoeNvfp4GateUpSwiglu { sk_idx, softcap });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!(
                "launch_moe_nvfp4_gate_up_swiglu_implILi{sk}ELb{}EE",
                usize::from(softcap)
            )
        })?;
        let wg_tiles = if sk == 1 { 32 } else { 16 / sk };
        let (num_tiles, total_tiles) = (inter / 16, num_active * (inter / 16));
        let args = launch_args![
            i32: num_tiles, i32: total_tiles, ptr: active_expert_ids, i32: num_kb,
            ptr: experts_qw, u64: ((2 * inter) as u64) * (hidden as u64) / 8,
            ptr: experts_sc, u64: ((2 * inter) as u64) * ((hidden / 16) as u64),
            ptr: x, ptr: experts_global_scales,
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

    /// Launch active-expert `NVFP4_G16` down-projection with routing-weight weighted SLM
    /// reduction (`M = 1`) and optional residual add.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_down_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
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
            num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
            "moe_nvfp4_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        );
        let (num_kb, sk, wg_tiles, num_n_tiles) = nvfp4_down_geometry(hidden, inter, split_k);
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeNvfp4DownAccum { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_moe_nvfp4_down_accum_implILi{sk}EE")
        })?;
        let args = launch_args![
            i32: num_kb, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
            ptr: active_expert_weights, ptr: experts_global_scales, ptr: x_mid, i32: inter,
            ptr: experts_qw, u64: (hidden as u64) * (inter as u64) / 8,
            ptr: experts_sc, u64: (hidden as u64) * ((inter / 16) as u64),
            opt: residual_add, ptr: y,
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

    /// Launch active-expert `NVFP4_G16` down-projection fused with Inkling static 4-tap `sconv`
    /// and optional residual add (`M = 1`, zero host round-trips).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_down_sconv_res<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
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
        split_k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_active > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
            "moe_nvfp4_down_sconv_res invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
        );
        let (num_kb, sk, wg_tiles, num_n_tiles) = nvfp4_down_geometry(hidden, inter, split_k);
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeNvfp4DownSconvRes { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_moe_nvfp4_down_sconv_res_implILi{sk}EE")
        })?;
        let args = launch_args![
            i32: num_kb, i32: num_n_tiles, i32: num_active, ptr: active_expert_ids,
            ptr: active_expert_weights, ptr: experts_global_scales, ptr: x_mid, i32: inter,
            ptr: experts_qw, u64: (hidden as u64) * (inter as u64) / 8,
            ptr: experts_sc, u64: (hidden as u64) * ((inter / 16) as u64),
            opt: pos_dev, i32: pos_imm, ptr: ring, i32: hidden, ptr: w_static, opt: res_in, ptr: out,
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

    /// Launch grouped multi-token `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU via XMX DPAS.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_gate_up_swiglu_grouped<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_tok_ids: u64,
        group_pair_ids: u64,
        out_mid: u64,
        num_groups: i32,
        group_stride: i32,
        inter: i32,
        hidden: i32,
        gate_cap: f32,
        up_cap: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_groups > 0 && group_stride > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 64) == 0,
            "moe_nvfp4_gate_up_swiglu_grouped invalid dims: num_groups={num_groups}, group_stride={group_stride}, inter={inter}, hidden={hidden}"
        );
        let softcap = gate_cap > 0.0 || up_cap > 0.0;
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeNvfp4GateUpSwigluGrouped { softcap }),
            KernelUnit::Nvfp4,
            || {
                format!(
                    "launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb{}EE",
                    usize::from(softcap)
                )
            },
        )?;
        let num_tiles = inter / 16;
        let wgs_per_group = (num_tiles + 15) / 16;
        let args = launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_tiles,
            ptr: experts_qw, u64: ((2 * inter) as u64) * (hidden as u64) / 8,
            ptr: experts_sc, u64: ((2 * inter) as u64) * ((hidden / 16) as u64),
            ptr: experts_global_scales, i32: hidden / 64, ptr: group_tok_ids, i32: group_stride,
            ptr: group_pair_ids, i32: hidden, ptr: x,
            if softcap => { f32: gate_cap, f32: up_cap },
            ptr: out_mid, i32: inter,
        ];
        sink.launch_1d(
            kernel,
            16,
            (num_groups * wgs_per_group) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch grouped multi-token `NVFP4_G16` down-projection Stage 1 via XMX DPAS.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_down_grouped_stage1<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        pair_out_half: u64,
        num_groups: i32,
        group_stride: i32,
        hidden: i32,
        inter: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            num_groups > 0 && group_stride > 0 && hidden > 0 && (hidden % 16) == 0 && inter > 0 && (inter % 64) == 0,
            "moe_nvfp4_down_grouped_stage1 invalid dims: num_groups={num_groups}, group_stride={group_stride}, hidden={hidden}, inter={inter}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeNvfp4DownGroupedStage1),
            KernelUnit::Nvfp4,
            || "launch_moe_nvfp4_down_grouped_xmx_stage1E".to_owned(),
        )?;
        let num_n_tiles = hidden / 16;
        let wgs_per_group = (num_n_tiles + 15) / 16;
        let args = launch_args![
            i32: wgs_per_group, ptr: group_slots, ptr: group_tok_cnt, i32: num_n_tiles,
            ptr: experts_qw, u64: (hidden as u64) * (inter as u64) / 8,
            ptr: experts_sc, u64: (hidden as u64) * ((inter / 16) as u64),
            ptr: experts_global_scales, i32: inter / 64, ptr: group_pair_ids, i32: group_stride,
            ptr: group_tok_wts, i32: inter, ptr: x_mid, ptr: pair_out_half, i32: hidden,
        ];
        sink.launch_1d(
            kernel,
            16,
            (num_groups * wgs_per_group) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch complete 2-stage grouped multi-token `NVFP4_G16` down-projection + deterministic
    /// FP32 reduction into `y[m, hidden]` (reusing `MoeW4a16DownReduceStage2`).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn moe_nvfp4_down_grouped_accum<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x_mid: u64,
        experts_qw: u64,
        experts_sc: u64,
        experts_global_scales: u64,
        group_slots: u64,
        group_tok_cnt: u64,
        group_pair_ids: u64,
        group_tok_wts: u64,
        tok_hot_cnt: u64,
        tok_hot_pair_ids: u64,
        pair_out_half: u64,
        y: u64,
        m: i32,
        top_k: i32,
        num_groups: i32,
        group_stride: i32,
        hidden: i32,
        inter: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && top_k > 0,
            "moe_nvfp4_down_grouped_accum invalid dims: m={m}, top_k={top_k}"
        );
        self.moe_nvfp4_down_grouped_stage1(
            sink,
            x_mid,
            experts_qw,
            experts_sc,
            experts_global_scales,
            group_slots,
            group_tok_cnt,
            group_pair_ids,
            group_tok_wts,
            pair_out_half,
            num_groups,
            group_stride,
            hidden,
            inter,
            None,
            wait,
        )?;
        MoeKernels::new(self.0).moe_w4a16_down_reduce_stage2(
            sink,
            pair_out_half,
            tok_hot_cnt,
            tok_hot_pair_ids,
            y,
            m,
            top_k,
            hidden,
            residual_add,
            signal,
            &[],
        )
    }
}

fn nvfp4_down_geometry(hidden: i32, inter: i32, split_k: i32) -> (i32, i32, i32, i32) {
    let num_kb = inter / 64;
    let mut sk = if split_k <= 0 {
        if (num_kb % 2) == 0 {
            2
        } else {
            1
        }
    } else {
        split_k.min(4)
    };
    while sk > 1 && num_kb < sk {
        sk /= 2;
    }
    (num_kb, sk, if sk == 1 { 2 } else { 1 }, hidden / 16)
}

fn select_nvfp4_split_k(n: i32, k: i32, max_sk: i32) -> i32 {
    let (num_n_tiles, num_k_blocks) = (n / 16, k / 64);
    let desired = if num_n_tiles >= 4096 {
        1
    } else if num_n_tiles <= 128 && num_k_blocks >= 16 {
        16
    } else if num_n_tiles >= 256 && num_k_blocks >= 192 {
        4
    } else if n >= 12288 && k <= 8192 {
        16
    } else {
        8
    };
    let mut sk = desired.min(max_sk);
    while sk > 1 && num_k_blocks < sk {
        sk /= 2;
    }
    sk
}
