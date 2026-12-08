//! W4A16_G128 linear and planar-split GEMV/DPAS kernel launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::unit::KernelUnit;

/// 40-byte by-value split output descriptor matching C++ `PlanarSplit3` (`esimd_w4a16_gemv.cpp`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarSplit3 {
    /// Device address of the first planar output buffer.
    pub y0_addr: u64,
    /// Device address of the second planar output buffer.
    pub y1_addr: u64,
    /// Device address of the third planar output buffer.
    pub y2_addr: u64,
    /// Output width for `y0`.
    pub n0: i32,
    /// Output width for `y1`.
    pub n1: i32,
    /// Output width for `y2`.
    pub n2: i32,
    /// Trailing 4-byte C ABI alignment padding (always zero).
    pub pad: u32,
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

#[inline]
fn select_q8_split_k(num_k_groups: i32) -> i32 {
    if num_k_groups >= 16 {
        8
    } else if num_k_groups >= 8 {
        4
    } else if num_k_groups >= 2 {
        2
    } else {
        1
    }
}

/// Zero-cost borrowed facade for W4A16_G128 linear and planar-split GEMV/DPAS kernels.
#[derive(Clone, Copy)]
pub struct W4a16Kernels<'a>(&'a KernelCatalog);

impl<'a> W4a16Kernels<'a> {
    /// Borrow the W4A16_G128 linear kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch unified W4A16_G128 linear projection `Y[M, N] = X[M, K] * W^T + residual_add`.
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
        let (sk, res) = (select_w4a16_split_k(n, k), residual_add.unwrap_or(0));
        if m == 1 {
            return self.launch_w4a16_gemv_slm(
                sink, x, qweight, scales, y, n, k, sk, res, None, signal, wait,
            );
        }
        if m <= 8 {
            return self.launch_w4a16_dpas_verify(
                sink, x, qweight, scales, y, m, n, k, sk, res, None, signal, wait,
            );
        }
        self.launch_w4a16_dpas_prefill(
            sink, x, qweight, scales, y, m, n, k, res, None, signal, wait,
        )
    }

    /// Launch fused planar-split W4A16_G128 projection into up to 3 separate outputs
    /// (`y0[M, n0]`, `y1[M, n1]`, `y2[M, n2]`).
    pub fn w4a16_linear_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y0: u64,
        n0: i32,
        mut y1: u64,
        mut n1: i32,
        mut y2: u64,
        mut n2: i32,
        m: i32,
        k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0
                && n0 > 0
                && n1 >= 0
                && n2 >= 0
                && (n0 % 16) == 0
                && (n1 % 16) == 0
                && (n2 % 16) == 0,
            "w4a16_linear_split invalid shapes: m={m}, n0={n0}, n1={n1}, n2={n2}, k={k}"
        );
        if n1 == 0 && n2 == 0 {
            return self.w4a16_linear(sink, x, qweight, scales, y0, m, n0, k, None, signal, wait);
        }
        if n1 == 0 {
            (y1, n1, y2, n2) = (y2, n2, 0, 0);
        }
        let n = n0 + n1 + n2;
        validate_w4a16_dims(m, n, k)?;
        let (sk, split) = (
            select_w4a16_split_k(n, k),
            PlanarSplit3::new(y0, n0, y1, n1, y2, n2),
        );
        if m == 1 {
            return self.launch_w4a16_gemv_slm(
                sink,
                x,
                qweight,
                scales,
                0,
                n,
                k,
                sk,
                0,
                Some(split),
                signal,
                wait,
            );
        }
        if m <= 8 {
            return self.launch_w4a16_dpas_verify(
                sink,
                x,
                qweight,
                scales,
                0,
                m,
                n,
                k,
                sk,
                0,
                Some(split),
                signal,
                wait,
            );
        }
        self.launch_w4a16_dpas_prefill(
            sink,
            x,
            qweight,
            scales,
            0,
            m,
            n,
            k,
            0,
            Some(split),
            signal,
            wait,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal DPAS prefill dispatcher"
    )]
    fn launch_w4a16_dpas_prefill<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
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
        let split_flag = usize::from(is_split);
        if m >= 32 {
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::W4a16DpasPrefillSlm { split: is_split }),
                KernelUnit::W4a16Gemv,
                || format!("launch_w4a16_dpas_prefill_slmILb{split_flag}E"),
            )?;
            let (num_m_wgs, num_n_wgs) = ((m + 127) / 128, (num_n_tiles + 7) / 8);
            let args = launch_args![
                i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: m, i32: k, i32: num_k_groups,
                ptr: scales, ptr: qweight, ptr: x, i32: num_k_groups * 4,
                if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
            ];
            return sink.launch_1d(
                kernel,
                32,
                (num_m_wgs * num_n_wgs) as u32,
                &args,
                signal,
                wait,
            );
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::W4a16DpasPrefill { split: is_split }),
            KernelUnit::W4a16Gemv,
            || format!("launch_w4a16_dpas_prefillILb{split_flag}E"),
        )?;
        let args = launch_args![
            i32: num_n_tiles, i32: m, i32: num_k_groups, ptr: qweight, ptr: x, i32: k, ptr: scales,
            if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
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

    /// Launch W4A16_G128 linear projection with fused 4-stream HC post-injection epilogue (`m in 1..=4`).
    pub fn w4a16_linear_hc_inject<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        x_hc: u64,
        hc_post: u64,
        hc_post_stride: i32,
        m: i32,
        n: i32,
        k: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            (1..=4).contains(&m),
            "w4a16_linear_hc_inject requires m in {{1..4}} (got m={m})"
        );
        validate_w4a16_dims(m, n, k)?;
        let (sk, num_n_tiles, num_k_groups) = (select_w4a16_split_k(n, k), n / 16, k / 128);
        let (hot, name, wg_tiles, args) = if m == 1 {
            (
                HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16GemvHcInject { sk_idx }),
                format!("launch_w4a16_gemv_hc_inject_slmILi{sk}EE"),
                if sk <= 2 { 32 / sk } else { 16 / sk },
                launch_args![i32: num_k_groups, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales, ptr: x_hc, ptr: hc_post, i32: n],
            )
        } else if m == 2 {
            (
                HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16M2HcInject { sk_idx }),
                format!("launch_w4a16_m2_hc_inject_slmILi{sk}EE"),
                if sk <= 16 { 16 / sk } else { 1 },
                launch_args![i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x, i32: k, ptr: scales, ptr: x_hc, ptr: hc_post, i32: hc_post_stride, i32: n],
            )
        } else {
            (
                HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16MbHcInject {
                    m_idx: (m - 3) as usize,
                    sk_idx,
                }),
                format!("launch_w4a16_mb_hc_inject_slmILi{m}ELi{sk}EE"),
                if sk <= 16 { 16 / sk } else { 1 },
                launch_args![i32: num_k_groups, i32: num_n_tiles, i32: k, ptr: qweight, ptr: x, ptr: scales, ptr: x_hc, ptr: hc_post, i32: hc_post_stride, i32: n],
            )
        };
        let kernel = self
            .0
            .hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || name)?;
        sink.launch_1d(
            kernel,
            (wg_tiles * sk) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    #[allow(clippy::too_many_arguments, reason = "internal GEMV SLM dispatcher")]
    fn launch_w4a16_gemv_slm<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y: u64,
        n: i32,
        k: i32,
        split_k: i32,
        residual_add: u64,
        split: Option<PlanarSplit3>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let hot = HotKernel::w4a16_sk_idx(split_k).map(|sk_idx| HotKernel::W4a16GemvSlm {
            sk_idx,
            split: split.is_some(),
        });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
            format!(
                "launch_w4a16_gemv_slmILi{split_k}E{}",
                if split.is_some() { "Lb1E" } else { "Lb0E" }
            )
        })?;
        let (wg_tiles, num_n_tiles) = (
            if split_k <= 2 {
                32 / split_k
            } else {
                16 / split_k
            },
            n / 16,
        );
        let sp_bytes = split.map(|s| s.to_le_bytes());
        let args = launch_args![
            i32: k / 128, i32: num_n_tiles, ptr: x, ptr: qweight, ptr: scales,
            if let Some(sp) = sp_bytes => { pod: &sp } else { ptr: residual_add, ptr: y },
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * split_k) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    #[allow(clippy::too_many_arguments, reason = "internal DPAS verify dispatcher")]
    fn launch_w4a16_dpas_verify<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
        split_k: i32,
        residual_add: u64,
        split: Option<PlanarSplit3>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let hot = (1..=8)
            .contains(&m)
            .then(|| {
                HotKernel::w4a16_sk_idx(split_k).map(|sk_idx| HotKernel::W4a16DpasVerify {
                    m_idx: (m - 1) as usize,
                    sk_idx,
                    split: split.is_some(),
                })
            })
            .flatten();
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
            format!(
                "launch_w4a16_dpas_verify_slmILi{m}ELi{split_k}E{}",
                if split.is_some() { "Lb1E" } else { "Lb0E" }
            )
        })?;
        let (wg_tiles, num_n_tiles) = (if split_k <= 16 { 16 / split_k } else { 1 }, n / 16);
        let sp_bytes = split.map(|s| s.to_le_bytes());
        let args = launch_args![
            i32: k / 128, i32: num_n_tiles, ptr: qweight, ptr: x, i32: k, ptr: scales,
            if let Some(sp) = sp_bytes => { pod: &sp } else { i32: n, ptr: residual_add, ptr: y },
        ];
        sink.launch_1d(
            kernel,
            (wg_tiles * split_k) as u32,
            ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }

    /// Launch `Q8_0_G128` linear projection `out_f16[m, out_features] = x_f16[m, in_features] * W_q8^T`.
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
        self.q8_g128_linear_f16_bias_residual(
            sink,
            x,
            qweight,
            scales,
            out,
            m,
            out_features,
            in_features,
            None,
            None,
            signal,
            wait,
        )
    }

    /// Launch `Q8_0_G128` linear projection with optional fused `bias[out_features]` and `residual_add`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn q8_g128_linear_f16_bias_residual<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        out: u64,
        m: i32,
        out_features: i32,
        in_features: i32,
        bias: Option<u64>,
        residual_add: Option<u64>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0
                && out_features > 0
                && (out_features % 16) == 0
                && in_features > 0
                && (in_features % 128) == 0,
            "q8_g128_linear_f16 invalid dims: m={m}, out={out_features}, in={in_features}"
        );
        let (num_n_tiles, num_k_groups) = (out_features / 16, in_features / 128);
        if m > 8 {
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::Q8G128DpasPrefillSlm),
                KernelUnit::EmbedSample,
                || "launch_q8_g128_dpas_prefill_slmE".to_owned(),
            )?;
            let (num_m_wgs, num_n_wgs) = ((m + 127) / 128, (num_n_tiles + 7) / 8);
            let args = launch_args![
                i32: num_n_wgs, i32: num_m_wgs, i32: num_n_tiles, i32: m, i32: in_features,
                i32: num_k_groups, ptr: scales, ptr: qweight, ptr: x, i32: num_k_groups * 4,
                opt: bias, i32: out_features, opt: residual_add, ptr: out,
            ];
            return sink.launch_1d(
                kernel,
                32,
                (num_m_wgs * num_n_wgs) as u32,
                &args,
                signal,
                wait,
            );
        }
        let split_k = select_q8_split_k(num_k_groups);
        let split_k_idx = HotKernel::q8_linear_sk_idx(split_k);
        let (kg_per_split, wg_tiles) = ((num_k_groups + split_k - 1) / split_k, 16 / split_k);
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        if (2..=8).contains(&m) {
            let kernel = self.0.hot_or_find_esimd(
                split_k_idx.map(|split_k_idx| HotKernel::Q8G128LinearF16Verify {
                    m_idx: (m - 2) as usize,
                    split_k_idx,
                }),
                KernelUnit::EmbedSample,
                || format!("launch_q8_g128_linear_f16_verify_slmILi{m}ELi{split_k}EE"),
            )?;
            let args = launch_args![
                i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: qweight, ptr: x,
                i32: in_features, ptr: scales, opt: bias, i32: out_features, opt: residual_add, ptr: out,
            ];
            return sink.launch_1d(kernel, 16, num_wgs, &args, signal, wait);
        }
        let kernel = self.0.hot_or_find_esimd(
            split_k_idx.map(|split_k_idx| HotKernel::Q8G128LinearF16 { split_k_idx }),
            KernelUnit::EmbedSample,
            || format!("launch_q8_g128_linear_f16_slmILi{split_k}EE"),
        )?;
        let args = launch_args![
            i32: kg_per_split, i32: num_k_groups, i32: num_n_tiles, ptr: x, i32: in_features,
            ptr: qweight, ptr: scales, i32: out_features, opt: bias, opt: residual_add, ptr: out,
        ];
        sink.launch_2d(kernel, (16, 1), (num_wgs, m as u32), &args, signal, wait)
    }

    /// Launch fused `Q8_0_G128` SwiGLU gate+up projection:
    /// `out[m, inter] = silu(x[m, K] * W_gate^T) * (x[m, K] * W_up^T)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors flat Level-Zero ESIMD kernel ABI arguments"
    )]
    pub fn q8_g128_gate_up_silu_f16<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        gate_qw: u64,
        gate_sc: u64,
        up_qw: u64,
        up_sc: u64,
        out: u64,
        m: i32,
        inter_features: i32,
        in_features: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && inter_features > 0 && (inter_features % 16) == 0 && in_features > 0 && (in_features % 128) == 0,
            "q8_g128_gate_up_silu_f16 invalid dims: m={m}, inter={inter_features}, in={in_features}"
        );
        let (num_n_tiles, num_k_groups) = (inter_features / 16, in_features / 128);
        let split_k = select_q8_split_k(num_k_groups);
        let kernel = self.0.hot_or_find_esimd(
            HotKernel::q8_linear_sk_idx(split_k)
                .map(|split_k_idx| HotKernel::Q8G128GateUpSiluF16 { split_k_idx }),
            KernelUnit::EmbedSample,
            || format!("launch_q8_g128_gate_up_silu_f16_slmILi{split_k}EE"),
        )?;
        let wg_tiles = 16 / split_k;
        let args = launch_args![
            i32: (num_k_groups + split_k - 1) / split_k, i32: num_k_groups, i32: num_n_tiles,
            ptr: x, i32: in_features, ptr: gate_qw, ptr: up_qw, ptr: gate_sc, ptr: up_sc,
            i32: inter_features, ptr: out,
        ];
        sink.launch_2d(
            kernel,
            (16, 1),
            (((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32, m as u32),
            &args,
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

fn select_w4a16_split_k(n: i32, k: i32) -> i32 {
    let (num_kg, num_n_tiles) = (k / 128, n / 16);
    let desired = if num_n_tiles >= 4096 {
        1
    } else if num_n_tiles <= 128 && num_kg >= 16 {
        16
    } else if num_n_tiles >= 256 && num_kg >= 96 {
        4
    } else if n >= 12288 && k <= 8192 {
        16
    } else {
        8
    };
    let mut sk = desired.min(16);
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    sk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4a16_split_k_selection_matches_cpp_heuristic() {
        assert_eq!(select_w4a16_split_k(248_320, 2560), 1);
        assert_eq!(select_w4a16_split_k(1024, 2560), 16);
        assert_eq!(select_w4a16_split_k(2560, 2560), 8);
        assert_eq!(select_w4a16_split_k(512, 256), 2);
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
