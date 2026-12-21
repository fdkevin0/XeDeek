//! W4A16_G128 linear and planar-split GEMV/DPAS kernel launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::ops_common::{ceil_div, wg_tiles_slm, SplitKPolicy};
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

    /// 40-byte by-value split output descriptor matching C++ `PlanarSplit3` (`esimd_w4a16_gemv.cpp`).
    #[repr(C)]
    #[derive(PartialEq, Eq)]
    pub struct PlanarSplit3 {
        "Device address of the first planar output buffer." y0_addr: u64,
        "Device address of the second planar output buffer." y1_addr: u64,
        "Device address of the third planar output buffer." y2_addr: u64,
        "Output width for `y0`." n0: i32,
        "Output width for `y1`." n1: i32,
        "Output width for `y2`." n2: i32,
        "Trailing 4-byte C ABI alignment padding (always zero)." pad: u32,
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

    /// Serialize to the exact 40-byte C ABI representation expected by Level Zero.
    pub fn to_le_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..8].copy_from_slice(&self.y0_addr.to_le_bytes());
        out[8..16].copy_from_slice(&self.y1_addr.to_le_bytes());
        out[16..24].copy_from_slice(&self.y2_addr.to_le_bytes());
        out[24..28].copy_from_slice(&self.n0.to_le_bytes());
        out[28..32].copy_from_slice(&self.n1.to_le_bytes());
        out[32..36].copy_from_slice(&self.n2.to_le_bytes());
        out[36..40].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

// Compile-time ABI layout assertions matching `src/kernels/esimd_abi_types.hpp::PlanarSplit3`.
const _: () = {
    assert!(core::mem::size_of::<PlanarSplit3>() == 40);
    assert!(core::mem::align_of::<PlanarSplit3>() == 8);
    assert!(core::mem::offset_of!(PlanarSplit3, y0_addr) == 0);
    assert!(core::mem::offset_of!(PlanarSplit3, y1_addr) == 8);
    assert!(core::mem::offset_of!(PlanarSplit3, y2_addr) == 16);
    assert!(core::mem::offset_of!(PlanarSplit3, n0) == 24);
    assert!(core::mem::offset_of!(PlanarSplit3, n1) == 28);
    assert!(core::mem::offset_of!(PlanarSplit3, n2) == 32);
    assert!(core::mem::offset_of!(PlanarSplit3, pad) == 36);
};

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
            sink, x, qweight, scales, y, m, n, k, sk, res, None, signal, wait,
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
                    i32: num_k_groups, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales,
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
                    i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x, i32: k, ptr: scales,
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
                    i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: m, i32: k, i32: num_k_groups,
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
                i32: num_n_tiles, i32: m, i32: num_k_groups, ptr: qweight, ptr: x, i32: k, ptr: scales,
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

    /// Launch `Q8_0_G128` linear projection `out_f16[m, out_features] = x_f16[m, in_features] * W_q8^T`.
    #[expect(clippy::too_many_arguments, reason = "compact 7-arg Q8 linear kernel")]
    pub fn q8_g128_linear_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        out: u64,
        m: i32,
        out_features: i32,
        in_features: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let p = Q8LinearArgs {
            x,
            qweight,
            scales,
            out,
            m,
            out_features,
            in_features,
            bias: None,
            residual_add: None,
        };
        self.q8_g128_linear_f16_bias_residual(sink, &p, signal, wait)
    }

    /// Launch `Q8_0_G128` linear projection with optional fused `bias` and `residual_add`.
    pub fn q8_g128_linear_f16_bias_residual<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Q8LinearArgs,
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
                    i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: p.m, i32: p.in_features,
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
                    i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: p.qweight, ptr: p.x,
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
                i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: p.x, i32: p.in_features,
                ptr: p.qweight, ptr: p.scales, i32: p.out_features, opt: p.bias, opt: p.residual_add,
                ptr: p.out,
            ],
            signal, wait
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
