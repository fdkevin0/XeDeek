//! Native lossless `NVFP4_G16` (`4.50 bpp`) dense linear and MoE expert kernel launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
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

    // -----------------------------------------------------------------------
    // 1. Dense NVFP4_G16 Linear (`M = 1` GEMV, `M = 2..8` Verify, `M >= 9` Prefill)
    // -----------------------------------------------------------------------

    /// Launch unified `NVFP4_G16` linear projection:
    /// `Y[m, n] = (X[m, k] * W_nvfp4^T) * global_scale + residual_add`.
    ///
    /// Requires `m > 0`, `n > 0`, `n % 16 == 0`, `k > 0`, `k % 64 == 0`.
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
        validate_nvfp4_dims(m, n, k)?;
        let res = residual_add.unwrap_or(0);

        if m == 1 {
            let sk = select_nvfp4_split_k(n, k, 16);
            return self.launch_gemv_slm(
                sink,
                x,
                qweight,
                scales,
                global_scale,
                y,
                n,
                k,
                sk,
                res,
                signal,
                wait,
            );
        }
        if m <= 8 {
            let sk = select_nvfp4_split_k(n, k, 8);
            return self.launch_dpas_verify_slm(
                sink,
                x,
                qweight,
                scales,
                global_scale,
                y,
                m,
                n,
                k,
                sk,
                res,
                signal,
                wait,
            );
        }
        self.launch_dpas_prefill(
            sink,
            x,
            qweight,
            scales,
            global_scale,
            y,
            m,
            n,
            k,
            res,
            signal,
            wait,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    fn launch_gemv_slm<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        global_scale: f32,
        y: u64,
        n: i32,
        k: i32,
        sk: i32,
        residual_add: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let hot = HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::Nvfp4GemvSlm { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_nvfp4_gemv_slmILi{sk}EE")
        })?;
        let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
        let local = (wg_tiles * sk) as u32;
        let num_n_tiles = n / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let num_k_blocks = k / 64;

        // Capture order from launch_nvfp4_gemv_slm:
        // [0] num_k_blocks, [1] num_n_tiles, [2] x, [3] qweight, [4] scales,
        // [5] global_scale, [6] residual_add, [7] y
        let args = LaunchArgs::new()
            .scalar_i32(num_k_blocks)
            .scalar_i32(num_n_tiles)
            .device_addr(x)
            .device_addr(qweight)
            .device_addr(scales)
            .scalar_f32(global_scale)
            .device_addr(residual_add)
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

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    fn launch_dpas_verify_slm<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        global_scale: f32,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        sk: i32,
        residual_add: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let hot = HotKernel::q8_linear_sk_idx(sk).map(|sk_idx| HotKernel::Nvfp4DpasVerify {
            m_idx: (m - 2) as usize,
            sk_idx,
        });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_nvfp4_dpas_verify_slmILi{m}ELi{sk}EE")
        })?;
        let wg_tiles = 16 / sk;
        let local = (wg_tiles * sk) as u32;
        let num_n_tiles = n / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let num_k_blocks = k / 64;

        // Capture order from launch_nvfp4_dpas_verify_slm:
        // [0] num_k_blocks, [1] num_n_tiles, [2] scales, [3] qweight, [4] x,
        // [5] k, [6] global_scale, [7] residual_add, [8] n, [9] y
        let args = LaunchArgs::new()
            .scalar_i32(num_k_blocks)
            .scalar_i32(num_n_tiles)
            .device_addr(scales)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(k)
            .scalar_f32(global_scale)
            .device_addr(residual_add)
            .scalar_i32(n)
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

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    fn launch_dpas_prefill<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        global_scale: f32,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        residual_add: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::Nvfp4DpasPrefill),
            KernelUnit::Nvfp4,
            || "launch_nvfp4_dpas_prefillE".to_owned(),
        )?;
        let num_n_tiles = n / 16;
        let num_k_blocks = k / 64;
        let m_blocks = (m + 7) / 8;
        const LOCAL_N: i32 = 16;
        let n_wgs = (num_n_tiles + LOCAL_N - 1) / LOCAL_N;

        // SYCL nd_range<2>((m_blocks, n_wgs * 16), (1, 16)) -> L0 (X=n_wgs*16, Y=m_blocks)
        // Capture order from launch_nvfp4_dpas_prefill:
        // [0] num_n_tiles, [1] m, [2] num_k_blocks, [3] k, [4] x, [5] scales,
        // [6] qweight, [7] global_scale, [8] n, [9] residual_add, [10] y
        let args = LaunchArgs::new()
            .scalar_i32(num_n_tiles)
            .scalar_i32(m)
            .scalar_i32(num_k_blocks)
            .scalar_i32(k)
            .device_addr(x)
            .device_addr(scales)
            .device_addr(qweight)
            .scalar_f32(global_scale)
            .scalar_i32(n)
            .device_addr(residual_add)
            .device_addr(y);

        sink.launch_kernel(
            kernel,
            GroupSize::new(LOCAL_N as u32, 1, 1),
            GroupCount::new(n_wgs as u32, m_blocks as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    // -----------------------------------------------------------------------
    // 2. MoE NVFP4_G16 Active-Expert Decode (`M = 1`)
    // -----------------------------------------------------------------------

    /// Launch active-expert `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU (`M = 1`).
    ///
    /// `experts_global_scales` holds `[num_slots, 2]` FP32 (`[slot * 2 + 0]` = gate `scale_2`,
    /// `[slot * 2 + 1]` = up `scale_2`).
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
        if num_active <= 0 || inter <= 0 || (inter % 16) != 0 || hidden <= 0 || (hidden % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_gate_up_swiglu invalid dims: num_active={num_active}, inter={inter}, hidden={hidden}"
            )));
        }
        let num_kb = hidden / 64;
        let mut sk = if split_k <= 0 {
            if (num_kb % 8) == 0 {
                8
            } else if (num_kb % 4) == 0 {
                4
            } else {
                1
            }
        } else {
            let clamped = split_k.min(8);
            if clamped >= 8 {
                8
            } else if clamped >= 4 {
                4
            } else {
                1
            }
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
        let local = (wg_tiles * sk) as u32;
        let num_tiles = inter / 16;
        let total_tiles = num_active * num_tiles;
        let num_wgs = ((total_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = ((2 * inter) as u64) * (hidden as u64) / 8;
        let expert_sc_stride = ((2 * inter) as u64) * ((hidden / 16) as u64);

        // Capture order from launch_moe_nvfp4_gate_up_swiglu_impl:
        // [0] num_tiles, [1] total_tiles, [2] active_expert_ids, [3] num_k_blocks,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc,
        // [7] expert_sc_stride (u64), [8] x, [9] experts_global_scales,
        // (if softcap: gate_cap, up_cap), out_mid, inter
        let mut args = LaunchArgs::new()
            .scalar_i32(num_tiles)
            .scalar_i32(total_tiles)
            .device_addr(active_expert_ids)
            .scalar_i32(num_kb)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(x)
            .device_addr(experts_global_scales);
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

    /// Launch active-expert `NVFP4_G16` down-projection with routing-weight weighted SLM
    /// reduction (`M = 1`) and optional residual add.
    ///
    /// `experts_global_scales` holds `[num_slots]` FP32 per-expert down `scale_2`.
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
        if num_active <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_down_accum invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
            )));
        }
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
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeNvfp4DownAccum { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_moe_nvfp4_down_accum_implILi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * ((inter / 16) as u64);

        // Capture order from launch_moe_nvfp4_down_accum_impl:
        // [0] num_k_blocks, [1] num_n_tiles, [2] num_active, [3] active_expert_ids,
        // [4] active_expert_weights, [5] experts_global_scales, [6] x_mid, [7] inter,
        // [8] experts_qw, [9] expert_qw_stride (u64), [10] experts_sc,
        // [11] expert_sc_stride (u64), [12] residual_add, [13] y
        let args = LaunchArgs::new()
            .scalar_i32(num_kb)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_active)
            .device_addr(active_expert_ids)
            .device_addr(active_expert_weights)
            .device_addr(experts_global_scales)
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
        if num_active <= 0 || hidden <= 0 || (hidden % 16) != 0 || inter <= 0 || (inter % 64) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_down_sconv_res invalid dims: num_active={num_active}, hidden={hidden}, inter={inter}"
            )));
        }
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
        let hot =
            HotKernel::moe_dn_sk_idx(sk).map(|sk_idx| HotKernel::MoeNvfp4DownSconvRes { sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::Nvfp4, || {
            format!("launch_moe_nvfp4_down_sconv_res_implILi{sk}EE")
        })?;

        const EXPERT_THREADS: i32 = 8;
        let threads_per_tile = EXPERT_THREADS * sk;
        let wg_tiles = if sk == 1 { 2 } else { 1 };
        let local = (wg_tiles * threads_per_tile) as u32;
        let num_n_tiles = hidden / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * ((inter / 16) as u64);

        // Capture order from launch_moe_nvfp4_down_sconv_res_impl:
        // [0] num_k_blocks, [1] num_n_tiles, [2] num_active, [3] active_expert_ids,
        // [4] active_expert_weights, [5] experts_global_scales, [6] x_mid, [7] inter,
        // [8] experts_qw, [9] expert_qw_stride (u64), [10] experts_sc,
        // [11] expert_sc_stride (u64), [12] pos_dev, [13] pos_imm, [14] ring, [15] hidden,
        // [16] w_static, [17] res_in, [18] out
        let args = LaunchArgs::new()
            .scalar_i32(num_kb)
            .scalar_i32(num_n_tiles)
            .scalar_i32(num_active)
            .device_addr(active_expert_ids)
            .device_addr(active_expert_weights)
            .device_addr(experts_global_scales)
            .device_addr(x_mid)
            .scalar_i32(inter)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(pos_dev.unwrap_or(0))
            .scalar_i32(pos_imm)
            .device_addr(ring)
            .scalar_i32(hidden)
            .device_addr(w_static)
            .device_addr(res_in.unwrap_or(0))
            .device_addr(out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    // -----------------------------------------------------------------------
    // 3. MoE NVFP4_G16 Grouped Multi-Token (`M = 2..512` Verify & Prefill)
    // -----------------------------------------------------------------------

    /// Launch grouped multi-token `NVFP4_G16` fused Gate + Up + (Softcapped) SwiGLU via
    /// SLM-cooperative XMX DPAS (`M = 2..8` verify with `group_stride = 8` or prefill with
    /// arbitrary `group_stride`).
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
        if num_groups <= 0
            || group_stride <= 0
            || inter <= 0
            || (inter % 16) != 0
            || hidden <= 0
            || (hidden % 64) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_gate_up_swiglu_grouped invalid dims: num_groups={num_groups}, group_stride={group_stride}, inter={inter}, hidden={hidden}"
            )));
        }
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

        const LOCAL: i32 = 16;
        let num_tiles = inter / 16;
        let wgs_per_group = (num_tiles + LOCAL - 1) / LOCAL;
        let num_wgs = (num_groups * wgs_per_group) as u32;
        let num_k_blocks = hidden / 64;
        let expert_qw_stride = ((2 * inter) as u64) * (hidden as u64) / 8;
        let expert_sc_stride = ((2 * inter) as u64) * ((hidden / 16) as u64);

        // Capture order from launch_moe_nvfp4_gate_up_swiglu_grouped_xmx:
        // [0] wgs_per_group, [1] group_slots, [2] group_tok_cnt, [3] num_tiles,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc,
        // [7] expert_sc_stride (u64), [8] experts_global_scales, [9] num_k_blocks,
        // [10] group_tok_ids, [11] group_stride, [12] group_pair_ids, [13] hidden,
        // [14] x, (if softcap: gate_cap, up_cap), out_mid, inter
        let mut args = LaunchArgs::new()
            .scalar_i32(wgs_per_group)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(num_tiles)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(experts_global_scales)
            .scalar_i32(num_k_blocks)
            .device_addr(group_tok_ids)
            .scalar_i32(group_stride)
            .device_addr(group_pair_ids)
            .scalar_i32(hidden)
            .device_addr(x);
        if softcap {
            args = args.scalar_f32(gate_cap).scalar_f32(up_cap);
        }
        args = args.device_addr(out_mid).scalar_i32(inter);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch grouped multi-token `NVFP4_G16` down-projection Stage 1 via SLM-cooperative
    /// XMX DPAS, writing weighted FP16 partials (`weight * down_scale_2`) into `pair_out_half`.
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
        if num_groups <= 0
            || group_stride <= 0
            || hidden <= 0
            || (hidden % 16) != 0
            || inter <= 0
            || (inter % 64) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_down_grouped_stage1 invalid dims: num_groups={num_groups}, group_stride={group_stride}, hidden={hidden}, inter={inter}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::MoeNvfp4DownGroupedStage1),
            KernelUnit::Nvfp4,
            || "launch_moe_nvfp4_down_grouped_xmx_stage1E".to_owned(),
        )?;

        const LOCAL: i32 = 16;
        let num_n_tiles = hidden / 16;
        let wgs_per_group = (num_n_tiles + LOCAL - 1) / LOCAL;
        let num_wgs = (num_groups * wgs_per_group) as u32;
        let num_k_blocks = inter / 64;
        let expert_qw_stride = (hidden as u64) * (inter as u64) / 8;
        let expert_sc_stride = (hidden as u64) * ((inter / 16) as u64);

        // Capture order from launch_moe_nvfp4_down_grouped_xmx_stage1:
        // [0] wgs_per_group, [1] group_slots, [2] group_tok_cnt, [3] num_n_tiles,
        // [4] experts_qw, [5] expert_qw_stride (u64), [6] experts_sc,
        // [7] expert_sc_stride (u64), [8] experts_global_scales, [9] num_k_blocks,
        // [10] group_pair_ids, [11] group_stride, [12] group_tok_wts, [13] inter,
        // [14] x_mid, [15] pair_out_half, [16] hidden
        let args = LaunchArgs::new()
            .scalar_i32(wgs_per_group)
            .device_addr(group_slots)
            .device_addr(group_tok_cnt)
            .scalar_i32(num_n_tiles)
            .device_addr(experts_qw)
            .scalar_u64(expert_qw_stride)
            .device_addr(experts_sc)
            .scalar_u64(expert_sc_stride)
            .device_addr(experts_global_scales)
            .scalar_i32(num_k_blocks)
            .device_addr(group_pair_ids)
            .scalar_i32(group_stride)
            .device_addr(group_tok_wts)
            .scalar_i32(inter)
            .device_addr(x_mid)
            .device_addr(pair_out_half)
            .scalar_i32(hidden);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1(num_wgs),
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
        if m <= 0 || top_k <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "moe_nvfp4_down_grouped_accum invalid dims: m={m}, top_k={top_k}"
            )));
        }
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

        let use_vec64 = (hidden % 64) == 0;
        let red_k = self.0.hot_or_find(
            Some(HotKernel::MoeW4a16DownReduceStage2 { vec64: use_vec64 }),
            KernelUnit::MoeW4a16,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_w4a16_down_reduce_stage2ERN")
                    && if use_vec64 {
                        !k.name().ends_with("0_")
                    } else {
                        k.name().ends_with("0_")
                    }
            },
        )?;
        let (vec_w, local_w) = if use_vec64 { (64, 8) } else { (16, 16) };
        let num_vec_tiles = hidden / vec_w;
        let red_wgs = ((num_vec_tiles + local_w - 1) / local_w) as u32;
        let args2 = LaunchArgs::new()
            .scalar_i32(num_vec_tiles)
            .device_addr(tok_hot_cnt)
            .device_addr(tok_hot_pair_ids)
            .scalar_i32(top_k)
            .device_addr(pair_out_half)
            .scalar_i32(hidden)
            .device_addr(residual_add.unwrap_or(0))
            .device_addr(y);
        sink.launch_kernel(
            red_k,
            GroupSize::new(local_w as u32, 1, 1),
            GroupCount::new(red_wgs, m as u32, 1),
            &args2,
            signal,
            &[],
        )
    }
}

fn validate_nvfp4_dims(m: i32, n: i32, k: i32) -> L0Result<()> {
    if m <= 0 || n <= 0 || (n % 16) != 0 || k <= 0 || (k % 64) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "NVFP4_G16 requires m>0, n>0 (n%16==0), k>0 (k%64==0); got m={m}, n={n}, k={k}"
        )));
    }
    Ok(())
}

fn select_nvfp4_split_k(n: i32, k: i32, max_sk: i32) -> i32 {
    let num_n_tiles = n / 16;
    let num_k_blocks = k / 64;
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
