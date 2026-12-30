//! W4A16_G128 linear and planar-split GEMV/DPAS kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::{bytes_2d_i32, AccessMode};
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::memory::typed_buf::{DevBufMut, DevBufRef};
use crate::module::LaunchArgs;
use crate::ops_common::{ceil_div, check_sink_synthetic, wg_tiles_slm, SplitKPolicy};
use crate::pack::pod_abi::{
    FusedGateUpSiluPrefillSlmParams, Q8G128LinearParams, Q8GateUpSiluParams,
    W4a16DpasPrefillSlmParams,
};
use crate::quant_common::{check_linear_dims, fused_gu_m1_geom, SyncDeps};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

/// FP16 dense projection output mode.
#[derive(Debug, Clone, Copy)]
pub enum F16Epilogue {
    /// FP16 output with optional residual addition.
    Linear {
        /// FP16 `[m, n]` residual, which can alias the output.
        residual: Option<u64>,
    },
    /// Two consecutive projection matrices (gate then up), fused into FP16 SwiGLU.
    GateUpSilu,
    /// FP32 output for the language model head.
    Logits,
}

define_args! {
    /// Typed arguments for [`W4a16Kernels::f16_linear`].
    pub struct F16LinearArgs {
        "Input activations `[m, k]` FP16." x: u64,
        "Row-major FP16 weights `[n, k]` or `[2*n, k]` for SwiGLU." weight: u64,
        "Output `[m, n]` in the epilogue's precision." out: u64,
        "Token count." m: i32,
        "Output width, multiple of 16." n: i32,
        "Input width, multiple of 64." k: i32,
        "Projection output mode." epilogue: F16Epilogue,
    }

    /// Typed arguments for [`W4a16Kernels::w4a16_linear_split`].
    pub struct W4a16LinearSplitArgs {
        "Input activations `[m, k]` FP16." x: u64,
        "Packed W4A16_G128 weights." qweight: u64,
        "FP16 group scales." scales: u64,
        "First planar output buffer and width (`n0 > 0`, `% 16 == 0`)." y0: u64,
        "Width of `y0`." n0: i32,
        "Second planar output buffer (`0` if `n1 == 0`)." y1: u64,
        "Width of `y1` (`>= 0`, `% 16 == 0`)." n1: i32,
        "Third planar output buffer (`0` if `n2 == 0`)." y2: u64,
        "Width of `y2` (`>= 0`, `% 16 == 0`)." n2: i32,
        "Batch size (`m > 0`)." m: i32,
        "Input dimension (`k > 0`, `% 128 == 0`)." k: i32,
    }

    /// Typed arguments for [`W4a16Kernels::w4a16_linear_hc_inject`].
    pub struct W4a16HcInjectArgs {
        "Input activations `[m, k]` FP16." x: u64,
        "Packed W4A16_G128 weights." qweight: u64,
        "FP16 group scales." scales: u64,
        "4-stream HC residual state `[m, 4, n]` FP16." x_hc: u64,
        "Per-token HC post-injection weights `[m, 4]` FP32." hc_post: u64,
        "Stride between token rows in `hc_post`." hc_post_stride: i32,
        "Batch size (`1..=4`)." m: i32,
        "Output width (`n > 0`, `% 16 == 0`)." n: i32,
        "Input width (`k > 0`, `% 128 == 0`)." k: i32,
    }
}

/// Residual add mode for typed linear projection launchers ([`W4a16Kernels::w4a16_linear`],
/// [`W4a16Kernels::q8_g128_linear_f16`]).
///
/// Using [`TypedResidual::InPlace`] makes `y += x @ W^T` explicit in the type system without
/// needing to alias `y` as both a [`DevBufMut`] and a [`DevBufRef`].
#[derive(Debug, Clone, Copy, Default)]
pub enum TypedResidual<'a> {
    /// Write `y = x @ W^T` with no residual add.
    #[default]
    None,
    /// Write `y = x @ W^T + residual` from a disjoint read-only buffer.
    Separate(DevBufRef<'a, u16>),
    /// Accumulate `y += x @ W^T` in place on the exclusive output buffer.
    InPlace,
}

impl TypedResidual<'_> {
    #[inline]
    const fn is_synthetic(&self) -> bool {
        matches!(self, Self::Separate(r) if r.is_synthetic())
    }

    fn resolve_addr(&self, out_addr: u64, need_y: usize, op: &str) -> L0Result<u64> {
        match self {
            Self::None => Ok(0),
            Self::InPlace => Ok(out_addr),
            Self::Separate(res) => {
                ensure_l0_arg!(
                    res.len() >= need_y,
                    "{op} residual_add len {} < {need_y}",
                    res.len()
                );
                Ok(res.device_addr())
            }
        }
    }
}

/// Bounds-checked, anti-aliased launch arguments for [`W4a16Kernels::w4a16_linear`].
pub struct TypedW4a16LinearArgs<'a> {
    /// Input activations `[m, k]` (FP16).
    pub x: DevBufRef<'a, u16>,
    /// Packed `W4A16_G128` weights (`n * (k / 8)` `u32` words).
    pub qweight: DevBufRef<'a, u32>,
    /// FP16 group scales (`n * (k / 128)` `u16` values).
    pub scales: DevBufRef<'a, u16>,
    /// Output activations `[m, n]` (FP16, non-aliasing).
    pub y: DevBufMut<'a, u16>,
    /// Batch size (`m > 0`).
    pub m: i32,
    /// Output width (`n > 0`, `% 16 == 0`).
    pub n: i32,
    /// Input width (`k > 0`, `% 128 == 0`).
    pub k: i32,
    /// Optional residual add mode (`None`, disjoint [`TypedResidual::Separate`], or [`TypedResidual::InPlace`]).
    pub residual: TypedResidual<'a>,
}

/// Bounds-checked, anti-aliased launch arguments for [`W4a16Kernels::q8_g128_linear_f16`].
pub struct TypedQ8LinearArgs<'a> {
    /// Input activations `[m, in_features]` (FP16).
    pub x: DevBufRef<'a, u16>,
    /// Packed `Q8_0_G128` weights (`out_features * (in_features / 4)` `u32` words).
    pub qweight: DevBufRef<'a, u32>,
    /// FP16 group scales (`out_features * (in_features / 128)` `u16` values).
    pub scales: DevBufRef<'a, u16>,
    /// Output activations `[m, out_features]` (FP16, non-aliasing).
    pub out: DevBufMut<'a, u16>,
    /// Batch size (`m > 0`).
    pub m: i32,
    /// Output width (`> 0`, `% 16 == 0`).
    pub out_features: i32,
    /// Input width (`> 0`, `% 128 == 0`).
    pub in_features: i32,
    /// Optional bias `[out_features]` (FP16).
    pub bias: Option<DevBufRef<'a, u16>>,
    /// Optional residual add mode (`None`, disjoint [`TypedResidual::Separate`], or [`TypedResidual::InPlace`]).
    pub residual: TypedResidual<'a>,
}

pub use crate::pack::pod_abi::PlanarSplit3;

impl PlanarSplit3 {
    /// Construct a 3-way planar split output descriptor.
    #[inline]
    pub const fn new(y0_addr: u64, n0: i32, y1_addr: u64, n1: i32, y2_addr: u64, n2: i32) -> Self {
        Self {
            y0_addr,
            y1_addr,
            y2_addr,
            n0,
            n1,
            n2,
            pad: 0,
        }
    }

    /// Deserialize from the 40-byte little-endian C ABI representation produced by [`Self::to_le_bytes`].
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        let a: &[u8; 40] = bytes.try_into().ok()?;
        let u64_at = |o| a[o..o + 8].try_into().ok().map(u64::from_le_bytes);
        let i32_at = |o| a[o..o + 4].try_into().ok().map(i32::from_le_bytes);
        Some(Self {
            y0_addr: u64_at(0)?,
            y1_addr: u64_at(8)?,
            y2_addr: u64_at(16)?,
            n0: i32_at(24)?,
            n1: i32_at(28)?,
            n2: i32_at(32)?,
            pad: u32::from_le_bytes(a[36..40].try_into().ok()?),
        })
    }
}

type TypedLinearBufs<'a> = (
    DevBufRef<'a, u16>,
    DevBufRef<'a, u32>,
    DevBufRef<'a, u16>,
    &'a DevBufMut<'a, u16>,
    Option<DevBufRef<'a, u16>>,
    TypedResidual<'a>,
);

fn append_split3(args: LaunchArgs, sp: &PlanarSplit3, m: i32) -> LaunchArgs {
    args.pod_struct_raw(sp)
        .with_write(sp.y0_addr, bytes_2d_i32(m, sp.n0, 2), "y0_addr")
        .with_write(sp.y1_addr, bytes_2d_i32(m, sp.n1, 2), "y1_addr")
        .with_write(sp.y2_addr, bytes_2d_i32(m, sp.n2, 2), "y2_addr")
}

fn prepare_typed_linear(
    (dim_label, op): (&str, &str),
    (x, qw, sc, y, bias, residual): TypedLinearBufs<'_>,
    (m, n, k): (i32, i32, i32),
    qw_div: usize,
) -> L0Result<(u64, u64, bool)> {
    check_linear_dims(dim_label, m, n, k, 128)?;
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let lens = [x.len(), qw.len(), sc.len(), y.len()];
    let need = [mu * ku, nu * (ku / qw_div), nu * (ku / 128), mu * nu];
    ensure_l0_arg!(
        lens.iter().zip(need).all(|(&g, r)| g >= r),
        "{op} buffer too small: {lens:?} < {need:?}"
    );
    if let Some(b) = bias {
        ensure_l0_arg!(b.len() >= nu, "{op} bias len {} < {nu}", b.len());
    }
    let synthetic = x.is_synthetic()
        || qw.is_synthetic()
        || sc.is_synthetic()
        || y.is_synthetic()
        || bias.is_some_and(|b| b.is_synthetic())
        || residual.is_synthetic();
    let y_addr = y.device_addr();
    Ok((
        y_addr,
        residual.resolve_addr(y_addr, need[3], op)?,
        synthetic,
    ))
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for W4A16_G128 linear and planar-split GEMV/DPAS kernels.
    W4a16Kernels
);

impl W4a16Kernels<'_> {
    #[inline]
    fn run_1d<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        key: HotKernel,
        (lx, gx): (i32, i32),
        args: &LaunchArgs,
        (sig, wait): SyncDeps<'_>,
    ) -> L0Result<()> {
        check_sink_synthetic(sink, args.has_synthetic())?;
        sink.launch_1d(
            self.0.hot_kernel(key)?,
            lx as u32,
            gx as u32,
            args,
            sig,
            wait,
        )
    }

    /// Launch a row-major FP16 reference projection with FP32 accumulation.
    pub fn f16_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &F16LinearArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, n, k) = (p.m, p.n, p.k);
        check_linear_dims("FP16 linear", m, n, k, 64)?;
        let (up, res, out, logits) = match p.epilogue {
            F16Epilogue::Linear { residual } => (None, residual, Some(p.out), None),
            F16Epilogue::GateUpSilu => (
                Some(p.weight + n as u64 * k as u64 * 2),
                None,
                Some(p.out),
                None,
            ),
            F16Epilogue::Logits => (None, None, None, Some(p.out)),
        };
        let (xb, yb, lb) = (
            bytes_2d_i32(m, k, 2),
            bytes_2d_i32(m, n, 2),
            bytes_2d_i32(m, n, 4),
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::DenseF16,
            2d((16, 1), ((n / 16) as u32, ceil_div(m, 8) as u32)),
            [r_ptr: (p.x, xb), r_ptr: p.weight, r_opt: up, r_opt: (res, yb), w_opt: (out, yb), w_opt: (logits, lb), i32: m, i32: n, i32: k],
            signal, wait
        )
    }

    /// Launch fused planar-split W4A16_G128 projection into up to 3 separate outputs.
    pub fn w4a16_linear_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &W4a16LinearSplitArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n0 > 0 && p.n1 >= 0 && p.n2 >= 0 && (p.n0 | p.n1 | p.n2) % 16 == 0,
            "w4a16_linear_split invalid shapes: m={}, n0={}, n1={}, n2={}, k={}",
            p.m,
            p.n0,
            p.n1,
            p.n2,
            p.k
        );
        let (y, n, split) = if p.n1 == 0 && p.n2 == 0 {
            (p.y0, p.n0, None)
        } else {
            let (y1, n1, y2, n2) = if p.n1 == 0 {
                (p.y2, p.n2, 0, 0)
            } else {
                (p.y1, p.n1, p.y2, p.n2)
            };
            (
                0,
                p.n0 + n1 + n2,
                Some(PlanarSplit3::new(p.y0, p.n0, y1, n1, y2, n2)),
            )
        };
        check_linear_dims("W4A16_G128", p.m, n, p.k, 128)?;
        self.dispatch_w4a16(
            sink,
            [p.x, p.qweight, p.scales, 0, y],
            (p.m, n, p.k),
            split,
            false,
            (signal, wait),
        )
    }

    fn dispatch_w4a16<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        [x, qw, sc, res, y]: [u64; 5],
        (m, n, k): (i32, i32, i32),
        split: Option<PlanarSplit3>,
        syn: bool,
        deps: SyncDeps<'_>,
    ) -> L0Result<()> {
        let (is_sp, nt, kg) = (split.is_some(), n / 16, k / 128);
        let (xb, yb) = (bytes_2d_i32(m, k, 2), bytes_2d_i32(m, n, 2));
        let finish = |args: LaunchArgs, push_n: bool| {
            let a = args.with_synthetic(syn);
            match split.as_ref() {
                Some(sp) => append_split3(a, sp, m),
                None => (if push_n { a.scalar_i32(n) } else { a })
                    .ptr_access(res, yb, AccessMode::Read, "residual_add")
                    .ptr_access(y, yb, AccessMode::Write, "y"),
            }
        };
        if m <= 8 {
            let sk = SplitKPolicy::linear_w4a16(n, k);
            let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
            let (key, wg, args) = if m == 1 {
                let a = launch_args![i32: kg, i32: nt, r_ptr: (x, xb), r_ptr: qw, r_ptr: sc];
                (
                    HotKernel::W4a16GemvSlm {
                        sk_idx,
                        split: is_sp,
                    },
                    wg_tiles_slm(sk),
                    finish(a, false),
                )
            } else {
                let a =
                    launch_args![i32: kg, i32: nt, r_ptr: qw, r_ptr: (x, xb), i32: k, r_ptr: sc];
                (
                    HotKernel::W4a16DpasVerify {
                        m_idx: (m - 1) as usize,
                        sk_idx,
                        split: is_sp,
                    },
                    (16 / sk).max(1),
                    finish(a, true),
                )
            };
            return self.run_1d(sink, key, (wg * sk, ceil_div(nt, wg)), &args, deps);
        }
        if m >= 32 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 128), ceil_div(nt, 8));
            let params = W4a16DpasPrefillSlmParams {
                x,
                qweight: qw,
                scales: sc,
                m,
                n,
                k,
                num_n_tiles: nt,
                num_k_groups: kg,
                num_m_wgs,
                num_n_wgs,
                residual_add: if is_sp { 0 } else { res },
                y: if is_sp { 0 } else { y },
                total_chunks: kg * 4,
            };
            let mut args = LaunchArgs::new().with_synthetic(syn).pod_struct(&params);
            if let Some(sp) = split.as_ref() {
                args = append_split3(args, sp, m);
            }
            return self.run_1d(
                sink,
                HotKernel::W4a16DpasPrefillSlm { split: is_sp },
                (32, num_m_wgs * num_n_wgs),
                &args,
                deps,
            );
        }
        check_sink_synthetic(sink, syn)?;
        let args = finish(
            launch_args![i32: nt, i32: m, i32: kg, r_ptr: qw, r_ptr: (x, xb), i32: k, r_ptr: sc],
            true,
        );
        sink.launch_2d(
            self.0
                .hot_kernel(HotKernel::W4a16DpasPrefill { split: is_sp })?,
            (16, 1),
            (ceil_div(nt, 16) as u32, ceil_div(m, 8) as u32),
            &args,
            deps.0,
            deps.1,
        )
    }

    /// Launch W4A16_G128 linear projection with fused 4-stream HC post-injection epilogue (`m in 1..=4`).
    pub fn w4a16_linear_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &W4a16HcInjectArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&p.m),
            "w4a16_linear_hc_inject requires m in {{1..4}} (got m={})",
            p.m
        );
        check_linear_dims("W4A16_G128", p.m, p.n, p.k, 128)?;
        let (sk, nt, kg) = (SplitKPolicy::linear_w4a16(p.n, p.k), p.n / 16, p.k / 128);
        let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
        let (xb, hcb) = (bytes_2d_i32(p.m, p.k, 2), bytes_2d_i32(p.m, 4 * p.n, 2));
        let (key, wg, args) = match p.m {
            1 => (
                HotKernel::W4a16GemvHcInject { sk_idx },
                wg_tiles_slm(sk),
                launch_args![i32: kg, i32: nt, r_ptr: (p.x, xb), r_ptr: p.qweight, r_ptr: p.scales, rw_ptr: (p.x_hc, hcb), r_ptr: p.hc_post, i32: p.n],
            ),
            2 => (
                HotKernel::W4a16M2HcInject { sk_idx },
                (16 / sk).max(1),
                launch_args![i32: kg, i32: nt, r_ptr: p.qweight, r_ptr: (p.x, xb), i32: p.k, r_ptr: p.scales, rw_ptr: (p.x_hc, hcb), r_ptr: p.hc_post, i32: p.hc_post_stride, i32: p.n],
            ),
            m => (
                HotKernel::W4a16MbHcInject {
                    m_idx: (m - 3) as usize,
                    sk_idx,
                },
                (16 / sk).max(1),
                launch_args![i32: kg, i32: nt, i32: p.k, r_ptr: p.qweight, r_ptr: (p.x, xb), r_ptr: p.scales, rw_ptr: (p.x_hc, hcb), r_ptr: p.hc_post, i32: p.hc_post_stride, i32: p.n],
            ),
        };
        self.run_1d(
            sink,
            key,
            (wg * sk, ceil_div(nt, wg)),
            &args,
            (signal, wait),
        )
    }

    /// Launch fused `W4A16_G128` shared-expert `SiLU(gate) * up` GEMM/GEMV for arbitrary `m >= 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring device ABI operands"
    )]
    pub fn fused_w4a16_gate_up_silu<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qw_interleaved: u64,
        sc_interleaved: u64,
        out_mid: u64,
        m: i32,
        inter: i32,
        hidden: i32,
    ) -> L0Result<()> {
        check_linear_dims("fused_w4a16_gate_up_silu", m, inter, hidden, 128)?;
        let (kg, nt) = (hidden / 128, inter / 16);
        let (xb, ob) = (bytes_2d_i32(m, hidden, 2), bytes_2d_i32(m, inter, 2));
        let (sk, sk_idx, wg) = fused_gu_m1_geom(m, inter, kg);
        if m == 1 {
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::FusedGateUpSiluM1 { sk_idx }, 1d(wg * sk, ceil_div(nt, wg)),
                [i32: kg, i32: nt, r_ptr: (x, xb), r_ptr: qw_interleaved, r_ptr: sc_interleaved, w_ptr: (out_mid, ob)]
            );
        }
        if m <= 8 && sk >= 4 {
            let m_idx = (m - 2) as usize;
            let key = if sk == 16 {
                HotKernel::FusedGateUpSiluVerifySk16 { m_idx }
            } else {
                HotKernel::FusedGateUpSiluVerify {
                    m_idx,
                    sk8: sk == 8,
                }
            };
            return dispatch_kernel!(
                self.0, sink, hot: key, 1d((16 / sk) * sk, ceil_div(nt, 16 / sk)),
                [i32: kg, i32: nt, r_ptr: qw_interleaved, r_ptr: (x, xb), i32: hidden, r_ptr: sc_interleaved, w_ptr: (out_mid, ob), i32: inter]
            );
        }
        if m >= 24 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 64), ceil_div(nt, 4));
            let params = FusedGateUpSiluPrefillSlmParams {
                x,
                qw_interleaved,
                sc_interleaved,
                out_mid,
                m,
                inter,
                hidden,
                num_tiles: nt,
                num_k_groups: kg,
                num_m_wgs,
                num_n_wgs,
                ..Default::default()
            };
            return dispatch_pod!(self.0, sink, hot: HotKernel::FusedGateUpSiluPrefillSlm, 1d(16, num_m_wgs * num_n_wgs), &params);
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::FusedGateUpSiluDpas,
            2d((16, 1), (ceil_div(nt, 16) as u32, ceil_div(m, 8) as u32)),
            [i32: nt, i32: m, i32: kg, r_ptr: qw_interleaved, r_ptr: (x, xb), i32: hidden, r_ptr: sc_interleaved, w_ptr: (out_mid, ob), i32: inter]
        )
    }

    /// Launch `Q8_0` (`g128`) SLM Split-K LM head outputting FP32 logits `[m, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring Q8_0 LM head ABI"
    )]
    pub fn q8_lm_head<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        logits_out: u64,
        m: i32,
        vocab: i32,
        hidden: i32,
    ) -> L0Result<()> {
        check_linear_dims("q8_lm_head", m, vocab, hidden, 128)?;
        let (sk, nt, kg) = (if hidden >= 4096 { 4 } else { 2 }, vocab / 16, hidden / 128);
        let (kps, xb, lb) = (
            ceil_div(kg, sk),
            bytes_2d_i32(m, hidden, 2),
            bytes_2d_i32(m, vocab, 4),
        );
        if (2..=8).contains(&m) {
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Q8LmHeadVerify { m_idx: (m - 2) as usize, sk4: sk == 4 }, 1d(16, ceil_div(nt, 16 / sk)),
                [i32: kps, i32: kg, i32: nt, r_ptr: qweight, r_ptr: (x, xb), i32: hidden, r_ptr: scales, w_ptr: (logits_out, lb), i32: vocab]
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Q8LmHeadSlm { sk4: sk == 4 }, 2d((32, 1), (ceil_div(nt, 32 / sk) as u32, m as u32)),
            [i32: kps, i32: kg, i32: nt, r_ptr: (x, xb), i32: hidden, r_ptr: qweight, r_ptr: scales, w_ptr: (logits_out, lb), i32: vocab]
        )
    }

    /// Launch fused `Q8_0_G128` SwiGLU gate+up projection.
    pub fn q8_g128_gate_up_silu_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Q8GateUpSiluParams,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_linear_dims("Q8_0_G128", p.m, p.inter_features, p.in_features, 128)?;
        let (nt, kg) = (p.inter_features / 16, p.in_features / 128);
        let sk = SplitKPolicy::q8(kg);
        let params = Q8GateUpSiluParams {
            num_n_tiles: nt,
            num_k_groups: kg,
            kg_per_split: ceil_div(kg, sk),
            ..*p
        };
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Q8G128GateUpSiluF16 { split_k_idx: HotKernel::q8_linear_sk_idx(sk).unwrap_or(0) },
            2d((16, 1), (ceil_div(nt, 16 / sk) as u32, p.m as u32)), &params, signal, wait
        )
    }

    /// Bounds-checked, anti-aliased `W4A16_G128` linear projection (`y = x @ W^T [+ residual]`).
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes non-Copy TypedW4a16LinearArgs (owning DevBufMut) by value to statically enforce exclusive write access"
    )]
    pub fn w4a16_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: TypedW4a16LinearArgs<'_>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (y, res, syn) = prepare_typed_linear(
            ("W4A16_G128", "w4a16_linear"),
            (p.x, p.qweight, p.scales, &p.y, None, p.residual),
            (p.m, p.n, p.k),
            8,
        )?;
        self.dispatch_w4a16(
            sink,
            [
                p.x.device_addr(),
                p.qweight.device_addr(),
                p.scales.device_addr(),
                res,
                y,
            ],
            (p.m, p.n, p.k),
            None,
            syn,
            (signal, wait),
        )
    }

    /// Bounds-checked, anti-aliased `Q8_0_G128` linear projection with optional bias & residual add.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes non-Copy TypedQ8LinearArgs (owning DevBufMut) by value to statically enforce exclusive write access"
    )]
    pub fn q8_g128_linear_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: TypedQ8LinearArgs<'_>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (out, residual_add, syn) = prepare_typed_linear(
            ("Q8_0_G128", "q8_g128_linear_f16"),
            (p.x, p.qweight, p.scales, &p.out, p.bias, p.residual),
            (p.m, p.out_features, p.in_features),
            4,
        )?;
        let (nt, kg) = (p.out_features / 16, p.in_features / 128);
        let mut params = Q8G128LinearParams {
            x: p.x.device_addr(),
            qweight: p.qweight.device_addr(),
            scales: p.scales.device_addr(),
            bias: p.bias.map_or(0, |b| b.device_addr()),
            residual_add,
            out,
            m: p.m,
            out_features: p.out_features,
            in_features: p.in_features,
            num_n_tiles: nt,
            num_k_groups: kg,
            ..Default::default()
        };
        if p.m > 8 {
            (params.num_m_wgs, params.num_n_wgs) = (ceil_div(p.m, 128), ceil_div(nt, 8));
            let args = LaunchArgs::new().with_synthetic(syn).pod_struct(&params);
            return self.run_1d(
                sink,
                HotKernel::Q8G128DpasPrefillSlm,
                (32, params.num_m_wgs * params.num_n_wgs),
                &args,
                (signal, wait),
            );
        }
        let sk = SplitKPolicy::q8(kg);
        let split_k_idx = HotKernel::q8_linear_sk_idx(sk).unwrap_or(0);
        params.kg_per_split = ceil_div(kg, sk);
        let (wgs, args) = (
            ceil_div(nt, 16 / sk),
            LaunchArgs::new().with_synthetic(syn).pod_struct(&params),
        );
        if p.m >= 2 {
            return self.run_1d(
                sink,
                HotKernel::Q8G128LinearF16Verify {
                    m_idx: (p.m - 2) as usize,
                    split_k_idx,
                },
                (16, wgs),
                &args,
                (signal, wait),
            );
        }
        check_sink_synthetic(sink, syn)?;
        sink.launch_2d(
            self.0
                .hot_kernel(HotKernel::Q8G128LinearF16 { split_k_idx })?,
            (16, 1),
            (wgs as u32, p.m as u32),
            &args,
            signal,
            wait,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4a16_split_k_selection_matches_cpp_heuristic() {
        assert_eq!(SplitKPolicy::linear_w4a16(248_320, 2560), 1);
        assert_eq!(SplitKPolicy::linear_w4a16(1024, 2560), 16);
        assert_eq!(SplitKPolicy::linear_w4a16(2560, 2560), 8);
        assert_eq!(SplitKPolicy::linear_w4a16(512, 256), 2);
    }

    #[test]
    fn planar_split3_serializes_to_40_bytes_matching_c_abi() {
        let sp = PlanarSplit3::new(0x1122_3344_5566_7788, 64, 0x2200, 128, 0, 0);
        let bytes = sp.to_le_bytes();
        assert_eq!(bytes.len(), 40);
        assert_eq!(
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(PlanarSplit3::from_le_bytes(&bytes), Some(sp));
        assert_eq!(PlanarSplit3::from_le_bytes(&bytes[..39]), None);
    }
}
