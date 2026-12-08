//! W4A16_G128 linear and planar-split GEMV/DPAS kernel launchers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::catalog::{ComputeSink, KernelCatalog};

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

/// Zero-cost borrowed facade for W4A16_G128 linear and planar-split GEMV/DPAS kernels.
#[derive(Clone, Copy)]
pub struct W4a16Kernels<'a>(&'a KernelCatalog);

impl<'a> W4a16Kernels<'a> {
    /// Borrow the W4A16_G128 linear kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }
    // -----------------------------------------------------------------------
    // 1. W4A16_G128 Linear & Split Linear (`esimd_w4a16_gemv.cpp.o`)
    // -----------------------------------------------------------------------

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
        let sk = select_w4a16_split_k(n, k);
        let res = residual_add.unwrap_or(0);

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
        if m >= 32 {
            return self.launch_w4a16_dpas_prefill_slm(
                sink, x, qweight, scales, y, m, n, k, res, signal, wait,
            );
        }
        self.launch_w4a16_dpas_prefill(sink, x, qweight, scales, y, m, n, k, res, signal, wait)
    }

    /// Launch fused planar-split W4A16_G128 projection into up to 3 separate outputs
    /// (`y0[M, n0]`, `y1[M, n1]`, `y2[M, n2]`).
    pub fn w4a16_linear_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        x: u64,
        qweight: u64,
        scales: u64,
        mut y0: u64,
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
        if m <= 0
            || n0 <= 0
            || n1 < 0
            || n2 < 0
            || (n0 % 16) != 0
            || (n1 % 16) != 0
            || (n2 % 16) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "w4a16_linear_split invalid shapes: m={m}, n0={n0}, n1={n1}, n2={n2}, k={k}"
            )));
        }
        if n1 == 0 && n2 == 0 {
            return self.w4a16_linear(sink, x, qweight, scales, y0, m, n0, k, None, signal, wait);
        }
        if n1 == 0 {
            y1 = y2;
            n1 = n2;
            y2 = 0;
            n2 = 0;
        }
        let n = n0 + n1 + n2;
        validate_w4a16_dims(m, n, k)?;
        let sk = select_w4a16_split_k(n, k);
        let split = PlanarSplit3::new(y0, n0, y1, n1, y2, n2);
        let _ = &mut y0;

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
        Err(L0Error::InvalidArgument(format!(
            "w4a16_linear_split prefill M={m} > 8 not yet wrapped; use m <= 8 or w4a16_linear"
        )))
    }

    /// Launch W4A16_G128 linear projection with fused 4-stream HC post-injection epilogue
    /// for `m in {1..4}`: `x_hc[r, s, :] += hc_post[r * hc_post_stride + s] * (x * W^T)[r, :]`.
    /// Pass `hc_post_stride = 4` for dynamic per-token `hc_post[m, 4]` or `0` for static `hc_post[4]`.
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
        if !(1..=4).contains(&m) {
            return Err(L0Error::InvalidArgument(format!(
                "w4a16_linear_hc_inject requires m in {{1..4}} (got m={m})"
            )));
        }
        validate_w4a16_dims(m, n, k)?;
        let sk = select_w4a16_split_k(n, k);
        let num_n_tiles = n / 16;
        let num_k_groups = k / 128;

        if m == 1 {
            let hot =
                HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16GemvHcInject { sk_idx });
            let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
                format!("launch_w4a16_gemv_hc_inject_slmILi{sk}EE")
            })?;
            let wg_tiles = if sk <= 2 { 32 / sk } else { 16 / sk };
            let local = (wg_tiles * sk) as u32;
            let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
            let args = LaunchArgs::new()
                .scalar_i32(num_k_groups)
                .scalar_i32(num_n_tiles)
                .device_addr(x)
                .device_addr(qweight)
                .device_addr(scales)
                .device_addr(x_hc)
                .device_addr(hc_post)
                .scalar_i32(n);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(local),
                GroupCount::d1(num_wgs),
                &args,
                signal,
                wait,
            );
        }

        let wg_tiles = if sk <= 16 { 16 / sk } else { 1 };
        let local = (wg_tiles * sk) as u32;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        if m == 2 {
            let hot =
                HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16M2HcInject { sk_idx });
            let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
                format!("launch_w4a16_m2_hc_inject_slmILi{sk}EE")
            })?;
            let args = LaunchArgs::new()
                .scalar_i32(num_k_groups)
                .scalar_i32(num_n_tiles)
                .device_addr(qweight)
                .device_addr(x)
                .scalar_i32(k)
                .device_addr(scales)
                .device_addr(x_hc)
                .device_addr(hc_post)
                .scalar_i32(hc_post_stride)
                .scalar_i32(n);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(local),
                GroupCount::d1(num_wgs),
                &args,
                signal,
                wait,
            );
        }

        let m_idx = (m - 3) as usize;
        let hot =
            HotKernel::w4a16_sk_idx(sk).map(|sk_idx| HotKernel::W4a16MbHcInject { m_idx, sk_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
            format!("launch_w4a16_mb_hc_inject_slmILi{m}ELi{sk}EE")
        })?;
        let args = LaunchArgs::new()
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .scalar_i32(k)
            .device_addr(qweight)
            .device_addr(x)
            .device_addr(scales)
            .device_addr(x_hc)
            .device_addr(hc_post)
            .scalar_i32(hc_post_stride)
            .scalar_i32(n);
        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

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
            let split_tag = if split.is_some() { "Lb1E" } else { "Lb0E" };
            format!("launch_w4a16_gemv_slmILi{split_k}E{split_tag}")
        })?;

        let wg_tiles = if split_k <= 2 {
            32 / split_k
        } else {
            16 / split_k
        };
        let local = (wg_tiles * split_k) as u32;
        let num_n_tiles = n / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let num_k_groups = k / 128;

        // Capture order from launch_w4a16_gemv_slm:
        // [0] num_k_groups (i32), [1] num_n_tiles (i32), [2] x (ptr), [3] qweight (ptr),
        // [4] scales (ptr), and if split_out: [5] PlanarSplit3 (40B),
        // else: [5] res_arg (ptr), [6] out_arg (ptr).
        let mut args = LaunchArgs::new()
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(x)
            .device_addr(qweight)
            .device_addr(scales);
        args = match split {
            Some(sp) => args.pod_bytes(&sp.to_le_bytes()),
            None => args.device_addr(residual_add).device_addr(y),
        };

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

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
        let hot = if (1..=8).contains(&m) {
            HotKernel::w4a16_sk_idx(split_k).map(|sk_idx| HotKernel::W4a16DpasVerify {
                m_idx: (m - 1) as usize,
                sk_idx,
                split: split.is_some(),
            })
        } else {
            None
        };
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
            let split_tag = if split.is_some() { "Lb1E" } else { "Lb0E" };
            format!("launch_w4a16_dpas_verify_slmILi{m}ELi{split_k}E{split_tag}")
        })?;

        let wg_tiles = if split_k <= 16 { 16 / split_k } else { 1 };
        let local = (wg_tiles * split_k) as u32;
        let num_n_tiles = n / 16;
        let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        let num_k_groups = k / 128;

        // Capture order:
        // [0] num_k_groups (i32), [1] num_n_tiles (i32), [2] qweight (ptr), [3] x (ptr),
        // [4] k (i32), [5] scales (ptr), and if split: [6] PlanarSplit3 (40B),
        // else: [6] n (i32), [7] res_arg (ptr), [8] out_arg (ptr).
        let mut args = LaunchArgs::new()
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(k)
            .device_addr(scales);
        args = match split {
            Some(sp) => args.pod_bytes(&sp.to_le_bytes()),
            None => args.scalar_i32(n).device_addr(residual_add).device_addr(y),
        };

        sink.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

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
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::W4a16DpasPrefill { split: false }),
            KernelUnit::W4a16Gemv,
            || "launch_w4a16_dpas_prefillILb0E".to_owned(),
        )?;
        let num_n_tiles = n / 16;
        let num_k_groups = k / 128;
        let m_blocks = (m + 7) / 8;
        const LOCAL_N: i32 = 16;
        let n_wgs = (num_n_tiles + LOCAL_N - 1) / LOCAL_N;

        // SYCL nd_range<2>((m_blocks, n_wgs * 16), (1, 16)) -> L0 (X=n_wgs*16, Y=m_blocks)
        // Capture order:
        // [0] num_n_tiles (i32), [1] m (i32), [2] num_k_groups (i32), [3] qweight (ptr),
        // [4] x (ptr), [5] k (i32), [6] scales (ptr), [7] n (i32),
        // [8] res_arg (ptr), [9] out_arg (ptr)
        let args = LaunchArgs::new()
            .scalar_i32(num_n_tiles)
            .scalar_i32(m)
            .scalar_i32(num_k_groups)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(k)
            .device_addr(scales)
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

    fn launch_w4a16_dpas_prefill_slm<S: ComputeSink + ?Sized>(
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
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::W4a16DpasPrefillSlm { split: false }),
            KernelUnit::W4a16Gemv,
            || "launch_w4a16_dpas_prefill_slmILb0E".to_owned(),
        )?;
        let num_n_tiles = n / 16;
        let num_k_groups = k / 128;
        let total_chunks = num_k_groups * 4;
        let num_m_wgs = (m + 127) / 128;
        let num_n_wgs = (num_n_tiles + 7) / 8;
        let total_wgs = (num_m_wgs * num_n_wgs) as u32;

        // Capture order from launch_w4a16_dpas_prefill_slm<false>:
        // [0] num_n_wgs, [1] num_m_wgs, [2] num_n_tiles, [3] m, [4] k, [5] num_k_groups,
        // [6] scales, [7] qweight, [8] x, [9] total_chunks, [10] n, [11] res_arg, [12] out_arg
        let args = LaunchArgs::new()
            .scalar_i32(num_n_wgs)
            .scalar_i32(num_m_wgs)
            .scalar_i32(num_n_tiles)
            .scalar_i32(m)
            .scalar_i32(k)
            .scalar_i32(num_k_groups)
            .device_addr(scales)
            .device_addr(qweight)
            .device_addr(x)
            .scalar_i32(total_chunks)
            .scalar_i32(n)
            .device_addr(residual_add)
            .device_addr(y);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(32),
            GroupCount::d1(total_wgs),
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

    /// Launch `Q8_0_G128` linear projection with optional fused `bias[out_features]` and in-place
    /// `residual_add[m, out_features]`. Dispatches XMX DPAS SLM GEMM (`BM=128, BN=128`) for `m > 8`,
    /// cooperative SLM verify for `2..=8`, and split-K SLM GEMV for `m == 1`.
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
        if m <= 0
            || out_features <= 0
            || (out_features % 16) != 0
            || in_features <= 0
            || (in_features % 128) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "q8_g128_linear_f16 invalid dims: m={m}, out={out_features}, in={in_features}"
            )));
        }
        let num_n_tiles = out_features / 16;
        let num_k_groups = in_features / 128;
        let bias_addr = bias.unwrap_or(0);
        let res_addr = residual_add.unwrap_or(0);

        if m > 8 {
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::Q8G128DpasPrefillSlm),
                KernelUnit::EmbedSample,
                || "launch_q8_g128_dpas_prefill_slmE".to_owned(),
            )?;
            let total_chunks = num_k_groups * 4;
            let num_m_wgs = (m + 127) / 128;
            let num_n_wgs = (num_n_tiles + 7) / 8;
            let total_wgs = (num_m_wgs * num_n_wgs) as u32;
            // Capture order from launch_q8_g128_dpas_prefill_slm:
            // [0] num_n_wgs, [1] num_m_wgs, [2] num_n_tiles, [3] m, [4] in_features,
            // [5] num_k_groups, [6] scales, [7] qweight, [8] x, [9] total_chunks,
            // [10] bias, [11] out_features, [12] residual_add, [13] out
            let args = LaunchArgs::new()
                .scalar_i32(num_n_wgs)
                .scalar_i32(num_m_wgs)
                .scalar_i32(num_n_tiles)
                .scalar_i32(m)
                .scalar_i32(in_features)
                .scalar_i32(num_k_groups)
                .device_addr(scales)
                .device_addr(qweight)
                .device_addr(x)
                .scalar_i32(total_chunks)
                .device_addr(bias_addr)
                .scalar_i32(out_features)
                .device_addr(res_addr)
                .device_addr(out);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(32),
                GroupCount::d1(total_wgs),
                &args,
                signal,
                wait,
            );
        }

        let split_k = if num_k_groups >= 16 {
            8
        } else if num_k_groups >= 8 {
            4
        } else if num_k_groups >= 2 {
            2
        } else {
            1
        };
        let split_k_idx = HotKernel::q8_linear_sk_idx(split_k);
        let kg_per_split = (num_k_groups + split_k - 1) / split_k;
        if (2..=8).contains(&m) {
            let kernel = self.0.hot_or_find_esimd(
                split_k_idx.map(|split_k_idx| HotKernel::Q8G128LinearF16Verify {
                    m_idx: (m - 2) as usize,
                    split_k_idx,
                }),
                KernelUnit::EmbedSample,
                || format!("launch_q8_g128_linear_f16_verify_slmILi{m}ELi{split_k}EE"),
            )?;
            let wg_tiles = 16 / split_k;
            let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
            // Capture order: [0] kg_per_split, [1] num_k_groups, [2] num_n_tiles,
            // [3] qweight, [4] x, [5] in_features, [6] scales, [7] bias,
            // [8] out_features, [9] residual_add, [10] out
            let args = LaunchArgs::new()
                .scalar_i32(kg_per_split)
                .scalar_i32(num_k_groups)
                .scalar_i32(num_n_tiles)
                .device_addr(qweight)
                .device_addr(x)
                .scalar_i32(in_features)
                .device_addr(scales)
                .device_addr(bias_addr)
                .scalar_i32(out_features)
                .device_addr(res_addr)
                .device_addr(out);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(16),
                GroupCount::d1(num_wgs),
                &args,
                signal,
                wait,
            );
        }
        let kernel = self.0.hot_or_find_esimd(
            split_k_idx.map(|split_k_idx| HotKernel::Q8G128LinearF16 { split_k_idx }),
            KernelUnit::EmbedSample,
            || format!("launch_q8_g128_linear_f16_slmILi{split_k}EE"),
        )?;
        let wg_tiles = 16 / split_k;
        let num_wgs_n = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        // Capture order: [0] kg_per_split, [1] num_k_groups, [2] num_n_tiles,
        // [3] x, [4] in_features, [5] qweight, [6] scales, [7] out_features,
        // [8] bias, [9] residual_add, [10] out
        let args = LaunchArgs::new()
            .scalar_i32(kg_per_split)
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(x)
            .scalar_i32(in_features)
            .device_addr(qweight)
            .device_addr(scales)
            .scalar_i32(out_features)
            .device_addr(bias_addr)
            .device_addr(res_addr)
            .device_addr(out);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(num_wgs_n, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch fused `Q8_0_G128` SwiGLU gate+up projection:
    /// `out[m, inter] = silu(x[m, K] * W_gate^T) * (x[m, K] * W_up^T)`.
    /// Reads `x` once and eliminates separate `up` and `silu_mul` launches.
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
        if m <= 0
            || inter_features <= 0
            || (inter_features % 16) != 0
            || in_features <= 0
            || (in_features % 128) != 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "q8_g128_gate_up_silu_f16 invalid dims: m={m}, inter={inter_features}, in={in_features}"
            )));
        }
        let num_n_tiles = inter_features / 16;
        let num_k_groups = in_features / 128;
        let split_k = if num_k_groups >= 16 {
            8
        } else if num_k_groups >= 8 {
            4
        } else if num_k_groups >= 2 {
            2
        } else {
            1
        };
        let split_k_idx = HotKernel::q8_linear_sk_idx(split_k);
        let kg_per_split = (num_k_groups + split_k - 1) / split_k;
        let kernel = self.0.hot_or_find_esimd(
            split_k_idx.map(|split_k_idx| HotKernel::Q8G128GateUpSiluF16 { split_k_idx }),
            KernelUnit::EmbedSample,
            || format!("launch_q8_g128_gate_up_silu_f16_slmILi{split_k}EE"),
        )?;
        let wg_tiles = 16 / split_k;
        let num_wgs_n = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
        // Capture order: [0] kg_per_split, [1] num_k_groups, [2] num_n_tiles,
        // [3] x, [4] in_features, [5] gate_qw, [6] up_qw, [7] gate_sc,
        // [8] up_sc, [9] inter_features, [10] out
        let args = LaunchArgs::new()
            .scalar_i32(kg_per_split)
            .scalar_i32(num_k_groups)
            .scalar_i32(num_n_tiles)
            .device_addr(x)
            .scalar_i32(in_features)
            .device_addr(gate_qw)
            .device_addr(up_qw)
            .device_addr(gate_sc)
            .device_addr(up_sc)
            .scalar_i32(inter_features)
            .device_addr(out);
        sink.launch_kernel(
            kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(num_wgs_n, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }
}

fn validate_w4a16_dims(m: i32, n: i32, k: i32) -> L0Result<()> {
    if m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 128) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "W4A16_G128 requires m>0, n>0 && n%16==0, k>0 && k%128==0 (got m={m}, n={n}, k={k})"
        )));
    }
    Ok(())
}

fn select_w4a16_split_k(n: i32, k: i32) -> i32 {
    let num_kg = k / 128;
    let num_n_tiles = n / 16;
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
