//! Table-driven kernel selection, dimension/stride validation, and shared MoE dispatch helpers
//! for quantized GPU linear and expert ops (`W4A16_G128`, `W3A16_G64`, `W4A16_G32_ASYM`,
//! `NVFP4_G16`, `MXFP4_G32`).

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, bytes_i32};
use crate::hot_kernels::HotKernel;
use crate::ops_common::{
    ceil_div, check_moe_dims, check_moe_grouped_dims, clamp_split_k_pow2, finalize_moe_grp_dn,
    finalize_moe_grp_gu, finalize_moe_m1_dn, finalize_moe_m1_gu, wg_tiles_slm, SplitKPolicy,
};
use crate::pack::pod_abi::{
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeM1DownAccumParams, MoeM1GateUpParams,
};
use crate::{define_args, dispatch_kernel, dispatch_pod, ensure_l0_arg};

define_args! {
    /// Typed arguments for [`crate::MoeKernels::moe_w4a16_down_reduce_stage2`].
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
}

/// Internal quantized MoE weight format tag driving table-based kernel selection and stride math.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantKind {
    W4a16G128,
    W3a16G64,
    W4a16G32Asym,
    Nvfp4G16,
    Mxfp4G32,
}

/// Operation selector for [`kernel_for`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantOp {
    MoeM1Gu(usize, bool),
    MoeM1Up(usize),
    MoeM1Dn(usize),
    MoeGrpGu(usize, bool),
    MoeGrpGuXmx(bool),
    MoeGrpUp,
    MoeGrpDn(usize),
    MoeGrpDnXmx,
    MoeRedS2(bool),
}

/// Table-driven mapping from `(QuantKind, QuantOp)` to its pre-resolved [`HotKernel`] key.
#[inline]
pub(crate) const fn kernel_for(quant: QuantKind, op: QuantOp) -> Option<HotKernel> {
    use {HotKernel as H, QuantKind as Q, QuantOp as O};
    Some(match op {
        O::MoeM1Gu(sk_idx, softcap) => match quant {
            Q::W4a16G128 => H::MoeW4a16GateUpSwiglu { sk_idx, softcap },
            Q::W3a16G64 => H::MoeW3a16GateUpSwiglu { sk_idx, softcap },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymGateUpSwiglu { sk_idx, softcap },
            Q::Nvfp4G16 => H::MoeNvfp4GateUpSwiglu { sk_idx, softcap },
            Q::Mxfp4G32 => H::MoeMxfp4GateUpSwiglu { sk_idx },
        },
        O::MoeM1Up(sk_idx) if matches!(quant, Q::Mxfp4G32) => H::MoeMxfp4UpRelu2 { sk_idx },
        O::MoeM1Dn(sk_idx) => match quant {
            Q::W4a16G128 => H::MoeW4a16DownAccum { sk_idx },
            Q::W3a16G64 => H::MoeW3a16DownAccum { sk_idx },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymDownAccum { sk_idx },
            Q::Nvfp4G16 => H::MoeNvfp4DownAccum { sk_idx },
            Q::Mxfp4G32 => H::MoeMxfp4DownAccum { sk_idx },
        },
        O::MoeGrpGu(sk_idx, softcap) => match quant {
            Q::W4a16G128 => H::MoeW4a16GateUpSwigluGrouped { sk_idx, softcap },
            Q::W3a16G64 => H::MoeW3a16GateUpSwigluGrouped { sk_idx, softcap },
            _ => return None,
        },
        O::MoeGrpGuXmx(softcap) => match quant {
            Q::W4a16G128 => H::MoeW4a16GateUpSwigluXmx { softcap },
            Q::W3a16G64 => H::MoeW3a16GateUpSwigluXmx { softcap },
            Q::W4a16G32Asym => H::MoeW4a16G32AsymGateUpSwigluGrouped { softcap },
            Q::Nvfp4G16 => H::MoeNvfp4GateUpSwigluGrouped { softcap },
            Q::Mxfp4G32 => H::MoeMxfp4GateUpSwigluGrouped,
        },
        O::MoeGrpUp if matches!(quant, Q::Mxfp4G32) => H::MoeMxfp4UpRelu2Grouped,
        O::MoeGrpDn(sk_idx) => match quant {
            Q::W4a16G128 => H::MoeW4a16DownGroupedStage1 { sk_idx },
            Q::W3a16G64 => H::MoeW3a16DownGroupedStage1 { sk_idx },
            _ => return None,
        },
        O::MoeGrpDnXmx => match quant {
            Q::W4a16G128 => H::MoeW4a16DownGroupedXmxStage1,
            Q::W3a16G64 => H::MoeW3a16DownGroupedXmxStage1,
            Q::W4a16G32Asym => H::MoeW4a16G32AsymDownGroupedStage1,
            Q::Nvfp4G16 => H::MoeNvfp4DownGroupedStage1,
            Q::Mxfp4G32 => H::MoeMxfp4DownGroupedStage1,
        },
        O::MoeRedS2(vec64) => match quant {
            Q::W4a16G128 => H::MoeW4a16DownReduceStage2 { vec64 },
            Q::W3a16G64 => H::MoeW3a16DownReduceStage2 { vec64 },
            _ => return None,
        },
        _ => return None,
    })
}

/// Derived strides, tile counts, split-K index, and 1D grid for M=1 MoE down-projection.
pub(crate) struct MoeDownLaunch {
    pub(crate) qw_stride: u64,
    pub(crate) sc_stride: u64,
    pub(crate) num_kg: i32,
    pub(crate) num_n_tiles: i32,
    pub(crate) sk_idx: usize,
    pub(crate) local_x: u32,
    pub(crate) groups_x: u32,
}

impl QuantKind {
    #[inline]
    pub(crate) const fn k_align(self) -> i32 {
        match self {
            Self::W4a16G128 => 128,
            Self::W3a16G64 | Self::Nvfp4G16 | Self::Mxfp4G32 => 64,
            Self::W4a16G32Asym => 32,
        }
    }

    #[inline]
    pub(crate) const fn moe_k_groups(self, in_dim: i32) -> (i32, i32) {
        match self {
            Self::W4a16G32Asym => (in_dim / 32, ceil_div(in_dim, 64) * 2),
            _ => (in_dim / self.k_align(), 0),
        }
    }

    #[inline]
    pub(crate) const fn moe_strides(self, out_dim: i32, in_dim: i32) -> (u64, u64) {
        let (o, i) = (out_dim as u64, in_dim as u64);
        match self {
            Self::W4a16G128 => (o * i / 8, o * (i / 128)),
            Self::W3a16G64 => ((o / 16) * (i / 64) * 96, o * (i / 64)),
            Self::W4a16G32Asym => {
                let b = (o / 16) * (ceil_div(in_dim, 64) * 2) as u64;
                (b * 64, b * 32)
            }
            Self::Nvfp4G16 => (o * i / 8, o * (i / 16)),
            Self::Mxfp4G32 => (o * i / 8, o * (i / 32)),
        }
    }

    #[inline]
    const fn flags(self) -> (bool, bool) {
        (
            !matches!(self, Self::Nvfp4G16),
            !matches!(self, Self::Mxfp4G32),
        )
    }

    #[inline]
    fn gu_meta(
        self,
        inter: i32,
        hidden: i32,
        act: (f32, f32),
        up: bool,
    ) -> ((u64, u64), (bool, bool, Option<bool>)) {
        let softcap = (!matches!(self, Self::Mxfp4G32)).then_some(act.0 > 0.0 || act.1 > 0.0);
        let (z_gs, z_bias) = self.flags();
        (
            self.moe_strides(if up { inter } else { 2 * inter }, hidden),
            (z_gs, up || z_bias, softcap),
        )
    }

    #[inline]
    pub(crate) fn moe_down_launch(
        self,
        hidden: i32,
        inter: i32,
        sk: i32,
        strict: bool,
    ) -> L0Result<MoeDownLaunch> {
        let (num_kg, eff_sk, sk_idx, wg, num_n_tiles) =
            moe_down_geom(self, hidden, inter, sk, 2, strict)?;
        let (qw_stride, sc_stride) = self.moe_strides(hidden, inter);
        let thr = if matches!(self, Self::Mxfp4G32) { 4 } else { 8 };
        Ok(MoeDownLaunch {
            qw_stride,
            sc_stride,
            num_kg,
            num_n_tiles,
            sk_idx,
            local_x: (wg * thr * eff_sk) as u32,
            groups_x: ceil_div(num_n_tiles, wg) as u32,
        })
    }
}

#[inline]
pub(crate) fn check_linear_dims(name: &str, m: i32, n: i32, k: i32, k_align: i32) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n > 0 && (n % 16) == 0 && k > 0 && (k % k_align) == 0,
        "{name} requires m>0, n>0 (n%16==0), k>0 (k%{k_align}==0); got m={m}, n={n}, k={k}"
    );
    Ok(())
}

#[inline]
pub(crate) const fn reduce_stage2_geom(hidden: i32) -> (bool, i32, i32) {
    let vec64 = (hidden % 64) == 0;
    let (vec_w, local_w) = if vec64 { (64, 8) } else { (16, 16) };
    (vec64, hidden / vec_w, local_w)
}

#[inline]
fn resolve_kernel(quant: QuantKind, op: QuantOp) -> L0Result<HotKernel> {
    kernel_for(quant, op)
        .ok_or_else(|| L0Error::InvalidArgument(format!("no kernel for {quant:?}/{op:?}")))
}

#[inline]
pub(crate) fn linear_slm_grid(sk: i32, is_m1: bool, num_n_tiles: i32) -> (usize, u32, u32) {
    let (sk_idx, wg) = if is_m1 {
        (HotKernel::w4a16_sk_idx(sk).unwrap_or(0), wg_tiles_slm(sk))
    } else {
        (HotKernel::q8_linear_sk_idx(sk).unwrap_or(0), 16 / sk)
    };
    (sk_idx, (wg * sk) as u32, ceil_div(num_n_tiles, wg) as u32)
}

#[inline]
pub(crate) fn fused_gu_m1_geom(m: i32, inter: i32, num_kg: i32) -> (i32, usize, i32) {
    let target = if m <= 4 && inter <= 512 && num_kg >= 16 {
        16
    } else {
        8
    };
    let sk = clamp_split_k_pow2(target, num_kg);
    (
        sk,
        HotKernel::silu_m1_sk_idx(sk).unwrap_or(0),
        if sk <= 4 { 32 / sk } else { 16 / sk },
    )
}

#[inline]
pub(crate) fn moe_down_geom(
    q: QuantKind,
    hidden: i32,
    inter: i32,
    split_k: i32,
    max_auto: i32,
    strict: bool,
) -> L0Result<(i32, i32, usize, i32, i32)> {
    let (num_kg, is_mx) = (q.moe_k_groups(inter).0, matches!(q, QuantKind::Mxfp4G32));
    let sk = if is_mx {
        [4, 2, 1].into_iter().find(|&s| num_kg >= s).unwrap_or(1)
    } else {
        SplitKPolicy::moe(num_kg, split_k, max_auto, 4)
    };
    let sk_idx = match HotKernel::moe_dn_sk_idx(sk) {
        Some(idx) => idx,
        None if strict => {
            return Err(L0Error::InvalidArgument(format!(
                "{q:?} MoE down has no kernel for split_k={sk}"
            )))
        }
        None => 0,
    };
    Ok((
        num_kg,
        sk,
        sk_idx,
        i32::from(if is_mx { sk <= 2 } else { sk == 1 }) + 1,
        hidden / 16,
    ))
}

#[inline]
fn moe_m1_gu_sk(q: QuantKind, kg: i32, active: i32, split_k: i32, up: bool) -> (i32, usize, i32) {
    let sk = match q {
        QuantKind::Mxfp4G32 => [4, 2, 1]
            .into_iter()
            .find(|&s| kg >= s && (s != 4 || up || active <= 8))
            .unwrap_or(1),
        QuantKind::Nvfp4G16 | QuantKind::W4a16G32Asym => SplitKPolicy::moe_gu_nvfp4(kg, split_k),
        QuantKind::W3a16G64 => SplitKPolicy::moe(kg, split_k, 8, 8),
        QuantKind::W4a16G128 => {
            let base = if split_k > 0 {
                split_k.min(8)
            } else {
                [8, 4, 1].into_iter().find(|&s| kg % s == 0).unwrap_or(1)
            };
            clamp_split_k_pow2(base, kg)
        }
    };
    let sk_idx = if matches!(q, QuantKind::Mxfp4G32) {
        HotKernel::moe_dn_sk_idx(sk)
    } else {
        HotKernel::moe_gu_sk_idx(sk)
    }
    .unwrap_or(0);
    let wg = match q {
        QuantKind::Mxfp4G32 => 16 / sk,
        QuantKind::Nvfp4G16 | QuantKind::W4a16G32Asym => {
            if sk == 1 {
                32
            } else {
                16 / sk
            }
        }
        _ => wg_tiles_slm(sk),
    };
    (sk, sk_idx, wg)
}

/// Event synchronization pair `(signal, wait)` forwarded to kernel dispatch helpers.
pub(crate) type SyncDeps<'a> = (Option<&'a Event>, &'a [&'a Event]);

/// Compact borrowed dispatcher pairing [`KernelCatalog`] with a [`QuantKind`].
#[derive(Clone, Copy)]
pub(crate) struct QuantDispatch<'a>(pub(crate) &'a KernelCatalog, pub(crate) QuantKind);

impl QuantDispatch<'_> {
    pub(crate) fn moe_m1_gu<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeM1GateUpParams,
        (num_active, hidden): (i32, i32),
        (split_k, up_relu2): (i32, bool),
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        check_moe_dims(op_name, num_active, p.inter, hidden, q.k_align())?;
        let kg = q.moe_k_groups(hidden);
        let (sk, sk_idx, wg) = moe_m1_gu_sk(q, kg.0, num_active, split_k, up_relu2);
        let (strides, flags) = q.gu_meta(p.inter, hidden, (p.act_p0, p.act_p1), up_relu2);
        let mut params = finalize_moe_m1_gu(p, num_active, strides, kg, flags);
        if matches!(q, QuantKind::Mxfp4G32) {
            if up_relu2 {
                params.act_p1 = 0.0;
            } else {
                params.expert_bias_stride = (2 * p.inter) as u64;
            }
        }
        let op = if up_relu2 {
            QuantOp::MoeM1Up(sk_idx)
        } else {
            QuantOp::MoeM1Gu(sk_idx, flags.2.unwrap_or(false))
        };
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, op)?, 1d((wg * sk) as u32, ceil_div(params.total_tiles, wg) as u32), &params, sig, wait)
    }

    pub(crate) fn moe_m1_dn<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeM1DownAccumParams,
        split_k: i32,
        strict_sk: bool,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        check_moe_dims(op_name, p.num_active, p.hidden, p.inter, q.k_align())?;
        let g = q.moe_down_launch(p.hidden, p.inter, split_k, strict_sk)?;
        let params = finalize_moe_m1_dn(
            p,
            (g.qw_stride, g.sc_stride),
            q.moe_k_groups(p.inter),
            q.flags(),
        );
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, QuantOp::MoeM1Dn(g.sk_idx))?, 1d(g.local_x, g.groups_x), &params, sig, wait)
    }

    /// Unified grouped MoE Gate+Up+SwiGLU dispatcher (XMX-only formats + adaptive W3/W4 grouped).
    pub(crate) fn moe_grp_gu<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeGroupedGateUpParams,
        (up_relu2, adaptive_w34): (bool, bool),
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        if adaptive_w34 {
            if p.num_groups <= 0 {
                return Ok(());
            }
            check_linear_dims(op_name, 1, p.inter, p.hidden, q.k_align())?;
        } else {
            check_moe_grouped_dims(
                op_name,
                p.num_groups,
                p.group_stride,
                p.inter,
                p.hidden,
                q.k_align(),
            )?;
        }
        let kg = q.moe_k_groups(p.hidden);
        let (strides, flags) = q.gu_meta(p.inter, p.hidden, (p.act_p0, p.act_p1), up_relu2);
        let (sc, nt) = (flags.2.unwrap_or(false), p.inter / 16);
        let (op, wgs, km) = if !adaptive_w34 {
            (
                if up_relu2 {
                    QuantOp::MoeGrpUp
                } else {
                    QuantOp::MoeGrpGuXmx(sc)
                },
                ceil_div(nt, 16),
                0,
            )
        } else if p.num_groups > 128 {
            (QuantOp::MoeGrpGuXmx(sc), ceil_div(nt, 4), 8)
        } else {
            let sk = [8, 4, 1].into_iter().find(|&s| kg.0 % s == 0).unwrap_or(1);
            (
                QuantOp::MoeGrpGu(HotKernel::moe_gu_sk_idx(sk).unwrap_or(0), sc),
                ceil_div(nt, 16 / sk),
                0,
            )
        };
        let mut params = finalize_moe_grp_gu(p, strides, (wgs, km), kg, flags);
        if adaptive_w34 {
            params.group_stride = 8;
        } else if matches!(q, QuantKind::Mxfp4G32) {
            if up_relu2 {
                params.act_p1 = 0.0;
            } else {
                params.expert_bias_stride = (2 * p.inter) as u64;
            }
        }
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, op)?, 1d(16, (p.num_groups * wgs) as u32), &params, sig, wait)
    }

    /// Unified grouped MoE Down Stage-1 dispatcher (`adaptive_m = Some(m)` for W3/W4, `None` for XMX-only).
    pub(crate) fn moe_grp_dn<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        p: &MoeGroupedDownStage1Params,
        adaptive_m: Option<i32>,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let q = self.1;
        if adaptive_m.is_some() {
            if p.num_groups <= 0 {
                return Ok(());
            }
        } else {
            check_moe_grouped_dims(
                op_name,
                p.num_groups,
                p.group_stride,
                p.hidden,
                p.inter,
                q.k_align(),
            )?;
        }
        let (kg, nt) = (q.moe_k_groups(p.inter), p.hidden / 16);
        let (op, lx, wgs, km) = match adaptive_m {
            None => (QuantOp::MoeGrpDnXmx, 16, ceil_div(nt, 16), 0),
            Some(m) if m > 8 => (QuantOp::MoeGrpDnXmx, 16, ceil_div(nt, 16), 4),
            Some(_) => {
                let w3 = matches!(q, QuantKind::W3a16G64);
                let sk = if kg.0 % 4 == 0 && kg.0 >= 8 {
                    4
                } else if !w3 && kg.0 % 5 == 0 {
                    5
                } else if kg.0 >= 4 {
                    2
                } else {
                    1
                };
                let idx = if w3 {
                    HotKernel::moe_dn_sk_idx(sk)
                } else {
                    HotKernel::moe_dn_grp_sk_idx(sk)
                }
                .unwrap_or(0);
                let wg = if sk == 5 { 4 } else { 16 / sk };
                (QuantOp::MoeGrpDn(idx), wg * sk, ceil_div(nt, wg), 0)
            }
        };
        let mut params = finalize_moe_grp_dn(
            p,
            q.moe_strides(p.hidden, p.inter),
            (wgs, km),
            kg,
            q.flags(),
        );
        if adaptive_m.is_some() {
            params.group_stride = 8;
        }
        dispatch_pod!(self.0, sink, hot: resolve_kernel(q, op)?, 1d(lx as u32, (p.num_groups * wgs) as u32), &params, sig, wait)
    }

    pub(crate) fn moe_red_s2<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        p: &MoeDownReduceArgs,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        let (vec64, nt, lw) = reduce_stage2_geom(p.hidden);
        let yb = bytes_2d_i32(p.m, p.hidden, 2);
        dispatch_kernel!(
            self.0, sink, hot: resolve_kernel(self.1, QuantOp::MoeRedS2(vec64))?,
            2d((lw as u32, 1), (ceil_div(nt, lw) as u32, p.m as u32)),
            [i32: nt, r_ptr: (p.tok_hot_cnt, bytes_i32(p.m, 4)),
             r_ptr: (p.tok_hot_pair_ids, bytes_2d_i32(p.m, p.top_k, 4)), i32: p.top_k,
             r_ptr: p.pair_out_half, i32: p.hidden, r_opt: (p.residual_add, yb), w_ptr: (p.y, yb)],
            sig, wait
        )
    }

    pub(crate) fn moe_grp_dn_accum<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        op_name: &str,
        s1: &MoeGroupedDownStage1Params,
        s2: &MoeDownReduceArgs,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            s2.m > 0 && s2.top_k > 0,
            "{op_name} invalid dims: m={}, top_k={}",
            s2.m,
            s2.top_k
        );
        self.moe_grp_dn(sink, op_name, s1, None, (None, wait))?;
        sink.append_barrier()?;
        QuantDispatch(self.0, QuantKind::W4a16G128).moe_red_s2(sink, s2, (sig, &[]))
    }
}

/// Declaratively generates thin public quantized MoE facade methods delegating to [`QuantDispatch`].
macro_rules! delegate_quant_moe {
    () => {};
    ($(#[$d:meta])* m1_gu_nosk $n:ident ($q:ident, $u:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, na: i32, h: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_gu(k, stringify!($n), p, (na, h), (0, $u), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_gu $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, dims: (i32, i32), sk: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_gu(k, stringify!($n), p, dims, (sk, false), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_gu_nosync $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1GateUpParams, na: i32, h: i32, sk: i32) => |d, k| d.moe_m1_gu(k, stringify!($n), p, (na, h), (sk, false), (None, &[])));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn_nosk $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_dn(k, stringify!($n), p, 0, false, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn $n:ident ($q:ident, $st:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, sk: i32, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_m1_dn(k, stringify!($n), p, sk, $st, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* m1_dn_nosync $n:ident ($q:ident, $st:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeM1DownAccumParams, sk: i32) => |d, k| d.moe_m1_dn(k, stringify!($n), p, sk, $st, (None, &[])));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_gu $n:ident ($q:ident, $u:expr); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeGroupedGateUpParams, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_gu(k, stringify!($n), p, ($u, false), (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_dn_s1 $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeGroupedDownStage1Params, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_dn(k, stringify!($n), p, None, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* grp_dn_accum $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (s1: &MoeGroupedDownStage1Params, s2: &MoeDownReduceArgs, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_grp_dn_accum(k, stringify!($n), s1, s2, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    ($(#[$d:meta])* red_s2 $n:ident ($q:ident); $($r:tt)*) => {
        delegate_quant_moe!(@f $(#[$d])* $n ($q) (p: &MoeDownReduceArgs, s: Option<&Event>, w: &[&Event]) => |d, k| d.moe_red_s2(k, p, (s, w)));
        delegate_quant_moe!($($r)*);
    };
    (@f $(#[$d:meta])* $n:ident ($q:ident) ($($a:ident: $t:ty),*) => |$d2:ident, $k:ident| $b:expr) => {
        $(#[$d])*
        pub fn $n<S: ComputeSink + ?Sized>(&self, $k: &mut S, $($a: $t),*) -> L0Result<()> {
            let $d2 = $crate::quant_common::QuantDispatch(self.0, $crate::quant_common::QuantKind::$q);
            $b
        }
    };
}
pub(crate) use delegate_quant_moe;
