//! W4A16_G128 linear and planar-split GEMV/DPAS kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::memory::typed_buf::{DevBufMut, DevBufRef};
use crate::ops_common::{ceil_div, clamp_split_k_pow2, wg_tiles_slm, SplitKPolicy};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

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

    /// Typed arguments for [`W4a16Kernels::q8_g128_linear_f16_bias_residual`].
    pub struct Q8LinearArgs {
        "Input activations `[m, in_features]` FP16." x: u64,
        "Packed Q8_0_G128 weights." qweight: u64,
        "FP16 group scales." scales: u64,
        "Output activations `[m, out_features]` FP16." out: u64,
        "Batch size (`m > 0`)." m: i32,
        "Output width (`> 0`, `% 16 == 0`)." out_features: i32,
        "Input width (`> 0`, `% 128 == 0`)." in_features: i32,
        "Optional bias `[out_features]` FP16." bias: Option<u64>,
        "Optional residual add `[m, out_features]` FP16." residual_add: Option<u64>,
    }

    /// Typed arguments for [`W4a16Kernels::q8_g128_gate_up_silu_f16`].
    pub struct Q8GateUpSiluArgs {
        "Input activations `[m, in_features]` FP16." x: u64,
        "Gate packed Q8_0_G128 weights." gate_qw: u64,
        "Gate FP16 group scales." gate_sc: u64,
        "Up packed Q8_0_G128 weights." up_qw: u64,
        "Up FP16 group scales." up_sc: u64,
        "Output `[m, inter_features]` FP16." out: u64,
        "Batch size (`m > 0`)." m: i32,
        "Intermediate width (`> 0`, `% 16 == 0`)." inter_features: i32,
        "Input width (`> 0`, `% 128 == 0`)." in_features: i32,
    }
}

/// Residual add mode for typed linear projection launchers (`w4a16_linear_typed`,
/// `q8_g128_linear_f16_typed`).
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
        match self {
            Self::Separate(r) => r.is_synthetic(),
            Self::None | Self::InPlace => false,
        }
    }

    fn resolve_addr(&self, out_addr: u64, need_y: usize, op: &str) -> L0Result<Option<u64>> {
        match self {
            Self::None => Ok(None),
            Self::InPlace => Ok(Some(out_addr)),
            Self::Separate(res) => {
                ensure_l0_arg!(
                    res.len() >= need_y,
                    "{op} residual_add len {} < {need_y}",
                    res.len()
                );
                Ok(Some(res.device_addr()))
            }
        }
    }
}

/// Bounds-checked, anti-aliased launch arguments for [`W4a16Kernels::w4a16_linear_typed`].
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

/// Bounds-checked, anti-aliased launch arguments for [`W4a16Kernels::q8_g128_linear_f16_typed`].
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
        let arr: &[u8; 40] = bytes.try_into().ok()?;
        let u64_at = |off: usize| -> u64 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&arr[off..off + 8]);
            u64::from_le_bytes(b)
        };
        let i32_at = |off: usize| -> i32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&arr[off..off + 4]);
            i32::from_le_bytes(b)
        };
        let u32_at = |off: usize| -> u32 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&arr[off..off + 4]);
            u32::from_le_bytes(b)
        };
        Some(Self {
            y0_addr: u64_at(0),
            y1_addr: u64_at(8),
            y2_addr: u64_at(16),
            n0: i32_at(24),
            n1: i32_at(28),
            n2: i32_at(32),
            pad: u32_at(36),
        })
    }
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for W4A16_G128 linear and planar-split GEMV/DPAS kernels.
    W4a16Kernels
);

impl W4a16Kernels<'_> {
    /// Launch a row-major FP16 reference projection with FP32 accumulation.
    pub fn f16_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &F16LinearArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (m, n, k) = (p.m, p.n, p.k);
        ensure_l0_arg!(
            m > 0 && n > 0 && k > 0 && n % 16 == 0 && k % 64 == 0,
            "FP16 linear requires positive dims, n%16==0 and k%64==0 (got m={m}, n={n}, k={k})"
        );
        let (up, residual, out, logits) = match p.epilogue {
            F16Epilogue::Linear { residual } => (None, residual, Some(p.out), None),
            F16Epilogue::GateUpSilu => (
                Some(p.weight + n as u64 * k as u64 * 2),
                None,
                Some(p.out),
                None,
            ),
            F16Epilogue::Logits => (None, None, None, Some(p.out)),
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::DenseF16,
            2d((16, 1), ((n / 16) as u32, ceil_div(m, 8) as u32)),
            [ptr: p.x, ptr: p.weight, opt: up, opt: residual, opt: out, opt: logits,
             i32: m, i32: n, i32: k],
            signal, wait
        )
    }

    /// Launch unified W4A16_G128 linear projection `Y[M, N] = X[M, K] * W^T + residual_add`.
    #[expect(clippy::too_many_arguments, reason = "hot 8-arg linear kernel")]
    pub fn w4a16_linear<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_dims(m, n, k)?;
        let (sk, res) = (SplitKPolicy::linear_w4a16(n, k), residual_add.unwrap_or(0));
        self.dispatch_w4a16(
            sink, x, qweight, scales, y, m, n, k, sk, res, None, false, signal, wait,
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
            p.m > 0
                && p.n0 > 0
                && p.n1 >= 0
                && p.n2 >= 0
                && (p.n0 % 16) == 0
                && (p.n1 % 16) == 0
                && (p.n2 % 16) == 0,
            "w4a16_linear_split invalid shapes: m={}, n0={}, n1={}, n2={}, k={}",
            p.m,
            p.n0,
            p.n1,
            p.n2,
            p.k
        );
        if p.n1 == 0 && p.n2 == 0 {
            return self.w4a16_linear(
                sink, p.x, p.qweight, p.scales, p.y0, p.m, p.n0, p.k, None, signal, wait,
            );
        }
        let (y1, n1, y2, n2) = if p.n1 == 0 {
            (p.y2, p.n2, 0, 0)
        } else {
            (p.y1, p.n1, p.y2, p.n2)
        };
        let n = p.n0 + n1 + n2;
        validate_w4a16_dims(p.m, n, p.k)?;
        let sk = SplitKPolicy::linear_w4a16(n, p.k);
        let split = PlanarSplit3::new(p.y0, p.n0, y1, n1, y2, n2);
        self.dispatch_w4a16(
            sink,
            p.x,
            p.qweight,
            p.scales,
            0,
            p.m,
            n,
            p.k,
            sk,
            0,
            Some(split),
            false,
            signal,
            wait,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal unified W4A16 dispatcher"
    )]
    fn dispatch_w4a16<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        sk: i32,
        residual_add: u64,
        split: Option<PlanarSplit3>,
        synthetic: bool,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let (is_split, num_n_tiles, num_k_groups, sp_bytes) = (
            split.is_some(),
            n / 16,
            k / 128,
            split.map(|s| s.to_le_bytes()),
        );
        if m == 1 {
            let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
            let wg_tiles = wg_tiles_slm(sk);
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16GemvSlm { sk_idx, split: is_split },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    synthetic: synthetic, i32: num_k_groups, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales,
                    if let Some(sp) = sp_bytes => { pod: &sp } else { ptr: residual_add, ptr: y },
                ],
                signal, wait
            );
        }
        if m <= 8 {
            let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
            let wg_tiles = if sk <= 16 { 16 / sk } else { 1 };
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16DpasVerify { m_idx: (m - 1) as usize, sk_idx, split: is_split },
                1d((wg_tiles * sk) as u32, ceil_div(num_n_tiles, wg_tiles) as u32),
                [
                    synthetic: synthetic, i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x, i32: k, ptr: scales,
                    if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
                ],
                signal, wait
            );
        }
        if m >= 32 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 128), ceil_div(num_n_tiles, 8));
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::W4a16DpasPrefillSlm { split: is_split },
                1d(32, (num_m_wgs * num_n_wgs) as u32),
                [
                    synthetic: synthetic, i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: m, i32: k, i32: num_k_groups,
                    ptr: scales, ptr: qweight, ptr: x, i32: num_k_groups * 4,
                    if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
                ],
                signal, wait
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::W4a16DpasPrefill { split: is_split },
            2d((16, 1), (ceil_div(num_n_tiles, 16) as u32, ceil_div(m, 8) as u32)),
            [
                synthetic: synthetic, i32: num_n_tiles, i32: m, i32: num_k_groups, ptr: qweight, ptr: x, i32: k, ptr: scales,
                if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
            ],
            signal, wait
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
        validate_w4a16_dims(p.m, p.n, p.k)?;
        let (sk, num_n_tiles, num_k_groups) =
            (SplitKPolicy::linear_w4a16(p.n, p.k), p.n / 16, p.k / 128);
        let sk_idx = HotKernel::w4a16_sk_idx(sk).unwrap_or(0);
        let (key, wg_tiles, args) = if p.m == 1 {
            (
                HotKernel::W4a16GemvHcInject { sk_idx },
                wg_tiles_slm(sk),
                launch_args![i32: num_k_groups, i32: num_n_tiles, ptr: p.x, ptr: p.qweight, ptr: p.scales, ptr: p.x_hc, ptr: p.hc_post, i32: p.n],
            )
        } else if p.m == 2 {
            (
                HotKernel::W4a16M2HcInject { sk_idx },
                if sk <= 16 { 16 / sk } else { 1 },
                launch_args![i32: num_k_groups, i32: num_n_tiles, ptr: p.qweight, ptr: p.x, i32: p.k, ptr: p.scales, ptr: p.x_hc, ptr: p.hc_post, i32: p.hc_post_stride, i32: p.n],
            )
        } else {
            (
                HotKernel::W4a16MbHcInject {
                    m_idx: (p.m - 3) as usize,
                    sk_idx,
                },
                if sk <= 16 { 16 / sk } else { 1 },
                launch_args![i32: num_k_groups, i32: num_n_tiles, i32: p.k, ptr: p.qweight, ptr: p.x, ptr: p.scales, ptr: p.x_hc, ptr: p.hc_post, i32: p.hc_post_stride, i32: p.n],
            )
        };
        let kernel = self.0.hot_kernel(key)?;
        sink.launch_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ceil_div(num_n_tiles, wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch `Q8_0_G128` linear projection with optional fused `bias` and `residual_add`.
    pub fn q8_g128_linear_f16_bias_residual<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Q8LinearArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.dispatch_q8_linear(sink, p, false, signal, wait)
    }

    fn dispatch_q8_linear<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        p: &Q8LinearArgs,
        synthetic: bool,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_dims(p.m, p.out_features, p.in_features)?;
        let (num_n_tiles, num_k_groups) = (p.out_features / 16, p.in_features / 128);
        if p.m > 8 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(p.m, 128), ceil_div(num_n_tiles, 8));
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Q8G128DpasPrefillSlm,
                1d(32, (num_m_wgs * num_n_wgs) as u32),
                [
                    synthetic: synthetic, i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: p.m, i32: p.in_features,
                    i32: num_k_groups, ptr: p.scales, ptr: p.qweight, ptr: p.x, i32: num_k_groups * 4,
                    opt: p.bias, i32: p.out_features, opt: p.residual_add, ptr: p.out,
                ],
                signal, wait
            );
        }
        let split_k = SplitKPolicy::q8(num_k_groups);
        let split_k_idx = HotKernel::q8_linear_sk_idx(split_k).unwrap_or(0);
        let (kg_per_split, wg_tiles) = (ceil_div(num_k_groups, split_k), 16 / split_k);
        let num_wgs = ceil_div(num_n_tiles, wg_tiles) as u32;
        if (2..=8).contains(&p.m) {
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::Q8G128LinearF16Verify { m_idx: (p.m - 2) as usize, split_k_idx },
                1d(16, num_wgs),
                [
                    synthetic: synthetic, i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: p.qweight, ptr: p.x,
                    i32: p.in_features, ptr: p.scales, opt: p.bias, i32: p.out_features,
                    opt: p.residual_add, ptr: p.out,
                ],
                signal, wait
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Q8G128LinearF16 { split_k_idx },
            2d((16, 1), (num_wgs, p.m as u32)),
            [
                synthetic: synthetic, i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: p.x, i32: p.in_features,
                ptr: p.qweight, ptr: p.scales, i32: p.out_features, opt: p.bias, opt: p.residual_add,
                ptr: p.out,
            ],
            signal, wait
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
        ensure_l0_arg!(
            m > 0 && inter > 0 && (inter % 16) == 0 && hidden > 0 && (hidden % 128) == 0,
            "fused_w4a16_gate_up_silu invalid dims: m={m}, inter={inter}, hidden={hidden}"
        );
        let (num_kg, num_tiles) = (hidden / 128, inter / 16);
        let sk = clamp_split_k_pow2(
            if m <= 4 && inter <= 512 && num_kg >= 16 {
                16
            } else {
                8
            },
            num_kg,
        );
        if m == 1 {
            let wg_tiles = if sk <= 4 { 32 / sk } else { 16 / sk };
            return dispatch_kernel!(
                self.0, sink,
                hot: HotKernel::FusedGateUpSiluM1 { sk_idx: HotKernel::silu_m1_sk_idx(sk).unwrap_or(0) },
                1d(wg_tiles * sk, ceil_div(num_tiles, wg_tiles)),
                [i32: num_kg, i32: num_tiles, ptr: x, ptr: qw_interleaved, ptr: sc_interleaved, ptr: out_mid]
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
            let wg_tiles = 16 / sk;
            return dispatch_kernel!(
                self.0, sink, hot: key,
                1d(wg_tiles * sk, ceil_div(num_tiles, wg_tiles)),
                [i32: num_kg, i32: num_tiles, ptr: qw_interleaved, ptr: x, i32: hidden,
                 ptr: sc_interleaved, ptr: out_mid, i32: inter]
            );
        }
        if m >= 24 {
            let (num_m_wgs, num_n_wgs) = (ceil_div(m, 64), ceil_div(num_tiles, 4));
            return dispatch_kernel!(
                self.0, sink, hot: HotKernel::FusedGateUpSiluPrefillSlm,
                1d(16, num_m_wgs * num_n_wgs),
                [i32: num_n_wgs, i32: num_m_wgs, i32: num_tiles, i32: m, i32: num_kg,
                 ptr: sc_interleaved, ptr: qw_interleaved, ptr: x, i32: hidden, ptr: out_mid, i32: inter]
            );
        }
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::FusedGateUpSiluDpas,
            2d((16, 1), (ceil_div(num_tiles, 16) as u32, ceil_div(m, 8) as u32)),
            [i32: num_tiles, i32: m, i32: num_kg, ptr: qw_interleaved, ptr: x, i32: hidden,
             ptr: sc_interleaved, ptr: out_mid, i32: inter]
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
        ensure_l0_arg!(
            m > 0 && vocab > 0 && (vocab % 16) == 0 && hidden > 0 && (hidden % 128) == 0,
            "q8_lm_head invalid dims: m={m}, vocab={vocab}, hidden={hidden}"
        );
        let (split_k, num_n_tiles, num_k_groups) =
            (if hidden >= 4096 { 4 } else { 2 }, vocab / 16, hidden / 128);
        let kg_per_split = ceil_div(num_k_groups, split_k);
        if (2..=8).contains(&m) {
            let wg_tiles = 16 / split_k;
            return dispatch_kernel!(
                self.0, sink,
                hot: HotKernel::Q8LmHeadVerify { m_idx: (m - 2) as usize, sk4: split_k == 4 },
                1d(16, ceil_div(num_n_tiles, wg_tiles)),
                [i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x,
                 i32: hidden, ptr: scales, ptr: logits_out, i32: vocab]
            );
        }
        let wg_tiles = 32 / split_k;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Q8LmHeadSlm { sk4: split_k == 4 },
            2d((32, 1), (ceil_div(num_n_tiles, wg_tiles) as u32, m as u32)),
            [i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: x, i32: hidden,
             ptr: qweight, ptr: scales, ptr: logits_out, i32: vocab]
        )
    }

    /// Launch fused `Q8_0_G128` SwiGLU gate+up projection.
    pub fn q8_g128_gate_up_silu_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Q8GateUpSiluArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_dims(p.m, p.inter_features, p.in_features)?;
        let (num_n_tiles, num_k_groups) = (p.inter_features / 16, p.in_features / 128);
        let split_k = SplitKPolicy::q8(num_k_groups);
        let split_k_idx = HotKernel::q8_linear_sk_idx(split_k).unwrap_or(0);
        let wg_tiles = 16 / split_k;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Q8G128GateUpSiluF16 { split_k_idx },
            2d((16, 1), (ceil_div(num_n_tiles, wg_tiles) as u32, p.m as u32)),
            [
                i32: ceil_div(num_k_groups, split_k), i32: num_k_groups, i32: num_n_tiles,
                ptr: p.x, i32: p.in_features, ptr: p.gate_qw, ptr: p.up_qw, ptr: p.gate_sc,
                ptr: p.up_sc, i32: p.inter_features, ptr: p.out,
            ],
            signal, wait
        )
    }

    /// Bounds-checked, anti-aliased `W4A16_G128` linear projection (`y = x @ W^T [+ residual]`).
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes non-Copy TypedW4a16LinearArgs (owning DevBufMut) by value to statically enforce exclusive write access"
    )]
    pub fn w4a16_linear_typed<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: TypedW4a16LinearArgs<'_>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        validate_w4a16_dims(p.m, p.n, p.k)?;
        let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
        let (need_x, need_qw, need_sc, need_y) = (m * k, n * (k / 8), n * (k / 128), m * n);
        ensure_l0_arg!(
            p.x.len() >= need_x
                && p.qweight.len() >= need_qw
                && p.scales.len() >= need_sc
                && p.y.len() >= need_y,
            "w4a16_linear_typed buffer too small: x={}, qw={}, sc={}, y={} (need x>={need_x}, qw>={need_qw}, sc>={need_sc}, y>={need_y})",
            p.x.len(),
            p.qweight.len(),
            p.scales.len(),
            p.y.len()
        );
        let synthetic = p.x.is_synthetic()
            || p.qweight.is_synthetic()
            || p.scales.is_synthetic()
            || p.y.is_synthetic()
            || p.residual.is_synthetic();
        let y_addr = p.y.device_addr();
        let residual_add = p
            .residual
            .resolve_addr(y_addr, need_y, "w4a16_linear_typed")?;
        let sk = SplitKPolicy::linear_w4a16(p.n, p.k);
        self.dispatch_w4a16(
            sink,
            p.x.device_addr(),
            p.qweight.device_addr(),
            p.scales.device_addr(),
            y_addr,
            p.m,
            p.n,
            p.k,
            sk,
            residual_add.unwrap_or(0),
            None,
            synthetic,
            signal,
            wait,
        )
    }

    /// Bounds-checked, anti-aliased `Q8_0_G128` linear projection with optional bias & residual add.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes non-Copy TypedQ8LinearArgs (owning DevBufMut) by value to statically enforce exclusive write access"
    )]
    pub fn q8_g128_linear_f16_typed<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: TypedQ8LinearArgs<'_>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0
                && p.out_features > 0
                && (p.out_features % 16) == 0
                && p.in_features > 0
                && (p.in_features % 128) == 0,
            "q8_g128_linear_f16_typed invalid dims: m={}, out={}, in={}",
            p.m,
            p.out_features,
            p.in_features
        );
        let (m, n, k) = (
            p.m as usize,
            p.out_features as usize,
            p.in_features as usize,
        );
        let (need_x, need_qw, need_sc, need_y) = (m * k, n * (k / 4), n * (k / 128), m * n);
        ensure_l0_arg!(
            p.x.len() >= need_x
                && p.qweight.len() >= need_qw
                && p.scales.len() >= need_sc
                && p.out.len() >= need_y,
            "q8_g128_linear_f16_typed buffer too small: x={}, qw={}, sc={}, out={} (need x>={need_x}, qw>={need_qw}, sc>={need_sc}, out>={need_y})",
            p.x.len(),
            p.qweight.len(),
            p.scales.len(),
            p.out.len()
        );
        if let Some(bias) = p.bias {
            ensure_l0_arg!(
                bias.len() >= n,
                "q8_g128_linear_f16_typed bias len {} < {n}",
                bias.len()
            );
        }
        let synthetic = p.x.is_synthetic()
            || p.qweight.is_synthetic()
            || p.scales.is_synthetic()
            || p.out.is_synthetic()
            || p.bias.is_some_and(|b| b.is_synthetic())
            || p.residual.is_synthetic();
        let out_addr = p.out.device_addr();
        let residual_add = p
            .residual
            .resolve_addr(out_addr, need_y, "q8_g128_linear_f16_typed")?;
        self.dispatch_q8_linear(
            sink,
            &Q8LinearArgs {
                x: p.x.device_addr(),
                qweight: p.qweight.device_addr(),
                scales: p.scales.device_addr(),
                out: out_addr,
                m: p.m,
                out_features: p.out_features,
                in_features: p.in_features,
                bias: p.bias.map(|b| b.device_addr()),
                residual_add,
            },
            synthetic,
            signal,
            wait,
        )
    }
}

fn validate_w4a16_dims(m: i32, n: i32, k: i32) -> L0Result<()> {
    ensure_l0_arg!(
        m > 0 && n > 0 && k > 0 && (n % 16) == 0 && (k % 128) == 0,
        "W4A16_G128 requires m>0, n>0 && n%16==0, k>0 && k%128==0 (got m={m}, n={n}, k={k})"
    );
    Ok(())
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
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0x2200);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(bytes[24..28].try_into().unwrap()), 64);
        assert_eq!(i32::from_le_bytes(bytes[28..32].try_into().unwrap()), 128);
        assert_eq!(i32::from_le_bytes(bytes[32..36].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 0);
    }
}
