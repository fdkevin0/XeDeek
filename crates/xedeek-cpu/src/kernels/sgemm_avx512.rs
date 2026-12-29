//! High-throughput tiled FP32 SGEMM kernels for Zen 4 AVX-512F, AVX2+FMA, and scalar fallback.
//!
//! Provides pre-packed `NR = 32` weight panels ([`PackedSgemmWeights`]) for zero per-call weight
//! repacking in CPU ViT linear layers (`sgemm_nt_packed`), plus row-major NT (`sgemm_nt_rowmajor`)
//! and NN (`sgemm_nn_rowmajor`) tiled GEMMs for multi-head self-attention.
//!
//! Cache blocking parameters (`SGEMM_MC = 48`, `KC = 256`, `NC = 256`) are sized for Zen 4's
//! 32 KiB L1d and 1 MiB L2 per core:
//! - AVX-512F micro-kernel: `12x32` (24 ZMM accumulators + 2 B loads + 1 A broadcast = 27 ZMM,
//!   zero register spills) with `6x32` and `1x32` row tails and masked `< 32` column tails.
//! - AVX2+FMA micro-kernel: `6x16` (12 YMM accumulators + 2 B loads + 1 A broadcast = 15 YMM)
//!   with `1x16` row tail and masked `< 16` column tail.

use std::cell::RefCell;
use std::fmt;

/// Packed weight panel width (`32` columns = 2 AVX-512 ZMM vectors = 4 AVX2 YMM vectors).
pub const SGEMM_PANEL_NR: usize = 32;
/// Cache-blocking row tile (`MC = 48` = 4 x 12 AVX-512 micro-rows = 8 x 6 AVX2 micro-rows).
pub const SGEMM_MC: usize = 48;
/// Cache-blocking reduction tile (`KC = 256`).
const SGEMM_KC: usize = 256;
/// Cache-blocking column tile (`NC = 256` = 8 panels of 32 columns; `256 KiB` B tile in L2).
const SGEMM_NC: usize = 256;

const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;

/// Output accumulation mode for [`sgemm_nt_packed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SgemmAccum {
    /// Overwrites output elements with the computed result.
    Replace,
    /// Adds the computed result into existing output elements.
    Add,
}

/// Optional fused elementwise epilogue applied after accumulation + bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SgemmEpilogue {
    /// Identity epilogue (no activation).
    None,
    /// Fused PyTorch tanh-approximation GELU:
    /// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    GeluTanh,
}

/// Runtime-dispatched SIMD ISA for FP32 SGEMM kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SgemmIsa {
    /// Portable scalar reference implementation.
    Scalar,
    /// x86-64 AVX2 + FMA (`6x16` micro-kernel).
    Avx2,
    /// x86-64 AVX-512F + FMA (`12x32` micro-kernel).
    Avx512,
}

impl SgemmIsa {
    /// Detects the highest FP32 SGEMM ISA supported by the current host CPU.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
                return Self::Avx512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    /// Clamps `self` to what the host CPU actually supports so unsafe dispatch stays sound.
    #[must_use]
    pub fn clamp_to_supported(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            match self {
                Self::Avx512
                    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") =>
                {
                    return Self::Avx512;
                }
                Self::Avx512 | Self::Avx2
                    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") =>
                {
                    return Self::Avx2;
                }
                _ => {}
            }
        }
        Self::Scalar
    }
}

/// Pre-packed FP32 weight matrix in `[num_panels, K, 32]` layout for [`sgemm_nt_packed`].
///
/// Packs row-major `[N, K]` weights once at load time into contiguous `NR = 32` panels (zero-padded
/// on the trailing panel when `N % 32 != 0`), eliminating per-image weight repacking and achieving
/// 100% sequential cache-line streaming in AVX-512 and AVX2 micro-kernels.
#[derive(Clone)]
pub struct PackedSgemmWeights {
    n: usize,
    k: usize,
    data: Vec<f32>,
}

impl fmt::Debug for PackedSgemmWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedSgemmWeights")
            .field("n", &self.n)
            .field("k", &self.k)
            .field("panels", &self.num_panels())
            .finish_non_exhaustive()
    }
}

impl PackedSgemmWeights {
    /// Packs row-major `weights_nk` (`[n, k]`) into `[ceil(n / 32), k, 32]` panel order.
    #[must_use]
    pub fn pack(weights_nk: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(
            weights_nk.len(),
            n.checked_mul(k).expect("n * k overflow"),
            "weights_nk length mismatch"
        );
        let panels = n.div_ceil(SGEMM_PANEL_NR);
        let mut data = vec![0.0_f32; panels * k * SGEMM_PANEL_NR];
        for panel in 0..panels {
            let j0 = panel * SGEMM_PANEL_NR;
            let lanes = (n - j0).min(SGEMM_PANEL_NR);
            let dst_panel = &mut data[panel * k * SGEMM_PANEL_NR..(panel + 1) * k * SGEMM_PANEL_NR];
            for lane in 0..lanes {
                let src_row = &weights_nk[(j0 + lane) * k..(j0 + lane + 1) * k];
                for (p, &val) in src_row.iter().enumerate() {
                    dst_panel[p * SGEMM_PANEL_NR + lane] = val;
                }
            }
        }
        Self { n, k, data }
    }

    /// Logical output columns (`N`).
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Logical reduction dimension (`K`).
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Number of `NR = 32` column panels.
    #[must_use]
    pub const fn num_panels(&self) -> usize {
        self.n.div_ceil(SGEMM_PANEL_NR)
    }

    /// Returns the `[kc, 32]` slice for `panel` over reduction range `k0..k0 + kc`.
    #[inline]
    fn panel_k_slice(&self, panel: usize, k0: usize, kc: usize) -> &[f32] {
        let base = (panel * self.k + k0) * SGEMM_PANEL_NR;
        &self.data[base..base + kc * SGEMM_PANEL_NR]
    }
}

struct SgemmScratch {
    a_pack: Vec<f32>,
    b_pack: Vec<f32>,
    c_tmp: Vec<f32>,
}

thread_local! {
    static SGEMM_SCRATCH: RefCell<SgemmScratch> = const {
        RefCell::new(SgemmScratch {
            a_pack: Vec::new(),
            b_pack: Vec::new(),
            c_tmp: Vec::new(),
        })
    };
}

fn with_scratch<R>(f: impl FnOnce(&mut SgemmScratch) -> R) -> R {
    SGEMM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = SgemmScratch {
                a_pack: Vec::new(),
                b_pack: Vec::new(),
                c_tmp: Vec::new(),
            };
            f(&mut local)
        }
    })
}

#[derive(Clone, Copy)]
struct EpilogueCfg<'a> {
    scale: f32,
    bias: Option<&'a [f32]>,
    accum: SgemmAccum,
    epilogue: SgemmEpilogue,
}

#[inline]
fn gelu_pytorch_tanh_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)).tanh())
}

/// Computes `out[M, N] = [out +] epilogue(A[M, K] * B_packed^T + bias)` using the fastest
/// runtime-detected ISA (`AVX-512F+FMA` -> `AVX2+FMA` -> scalar).
pub fn sgemm_nt_packed(
    a: &[f32],
    b_packed: &PackedSgemmWeights,
    m: usize,
    bias: Option<&[f32]>,
    accum: SgemmAccum,
    epilogue: SgemmEpilogue,
    out: &mut [f32],
) {
    sgemm_nt_packed_isa(
        SgemmIsa::detect(),
        a,
        b_packed,
        m,
        bias,
        accum,
        epilogue,
        out,
    );
}

/// Computes `out[M, N] = [out +] epilogue(A[M, K] * B_packed^T + bias)` using an explicit ISA
/// (clamped to host capabilities; useful for cross-ISA parity tests).
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit ISA dispatch hook for parity tests"
)]
pub fn sgemm_nt_packed_isa(
    isa: SgemmIsa,
    a: &[f32],
    b_packed: &PackedSgemmWeights,
    m: usize,
    bias: Option<&[f32]>,
    accum: SgemmAccum,
    epilogue: SgemmEpilogue,
    out: &mut [f32],
) {
    let n = b_packed.n;
    let k = b_packed.k;
    assert_eq!(a.len(), m * k, "A length mismatch");
    assert_eq!(out.len(), m * n, "out length mismatch");
    if let Some(b) = bias {
        assert_eq!(b.len(), n, "bias length mismatch");
    }
    if m == 0 || n == 0 {
        return;
    }
    let cfg = EpilogueCfg {
        scale: 1.0,
        bias,
        accum,
        epilogue,
    };
    if k == 0 {
        sgemm_nt_packed_scalar_impl(a, b_packed, m, cfg, out);
        return;
    }
    match isa.clamp_to_supported() {
        SgemmIsa::Scalar => sgemm_nt_packed_scalar_impl(a, b_packed, m, cfg, out),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx512 => sgemm_nt_packed_simd(a, b_packed, m, cfg, out, true),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx2 => sgemm_nt_packed_simd(a, b_packed, m, cfg, out, false),
        #[cfg(not(target_arch = "x86_64"))]
        SgemmIsa::Avx512 | SgemmIsa::Avx2 => sgemm_nt_packed_scalar_impl(a, b_packed, m, cfg, out),
    }
}

/// Scalar reference implementation of [`sgemm_nt_packed`] for direct SIMD-vs-scalar parity tests.
pub fn sgemm_nt_scalar(
    a: &[f32],
    b_packed: &PackedSgemmWeights,
    m: usize,
    bias: Option<&[f32]>,
    accum: SgemmAccum,
    epilogue: SgemmEpilogue,
    out: &mut [f32],
) {
    sgemm_nt_packed_isa(SgemmIsa::Scalar, a, b_packed, m, bias, accum, epilogue, out);
}

/// Computes `out[M, N] = scale * A[M, K] * B_t[N, K]^T` from row-major inputs (used by ViT
/// attention `Q_h @ K_h^T * scale`).
pub fn sgemm_nt_rowmajor(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    out: &mut [f32],
) {
    sgemm_nt_rowmajor_isa(SgemmIsa::detect(), a, b_t, m, n, k, scale, out);
}

/// Explicit-ISA variant of [`sgemm_nt_rowmajor`] for cross-ISA parity verification.
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit ISA dispatch hook for parity tests"
)]
pub fn sgemm_nt_rowmajor_isa(
    isa: SgemmIsa,
    a: &[f32],
    b_t: &[f32],
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    out: &mut [f32],
) {
    assert_eq!(a.len(), m * k, "A length mismatch");
    assert_eq!(b_t.len(), n * k, "B_t length mismatch");
    assert_eq!(out.len(), m * n, "out length mismatch");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    match isa.clamp_to_supported() {
        SgemmIsa::Scalar => sgemm_nt_rowmajor_scalar_impl(a, b_t, m, n, k, scale, out),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx512 => sgemm_rowmajor_simd(a, b_t, (m, n, k), scale, true, true, out),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx2 => sgemm_rowmajor_simd(a, b_t, (m, n, k), scale, true, false, out),
        #[cfg(not(target_arch = "x86_64"))]
        SgemmIsa::Avx512 | SgemmIsa::Avx2 => {
            sgemm_nt_rowmajor_scalar_impl(a, b_t, m, n, k, scale, out);
        }
    }
}

/// Scalar reference implementation of [`sgemm_nt_rowmajor`] for parity tests.
pub fn sgemm_nt_rowmajor_scalar(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    out: &mut [f32],
) {
    sgemm_nt_rowmajor_isa(SgemmIsa::Scalar, a, b_t, m, n, k, scale, out);
}

/// Computes `out[M, N] = A[M, K] * B[K, N]` from row-major inputs (used by ViT attention
/// `probs @ V_h`).
pub fn sgemm_nn_rowmajor(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, out: &mut [f32]) {
    sgemm_nn_rowmajor_isa(SgemmIsa::detect(), a, b, m, n, k, out);
}

/// Explicit-ISA variant of [`sgemm_nn_rowmajor`] for cross-ISA parity verification.
pub fn sgemm_nn_rowmajor_isa(
    isa: SgemmIsa,
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(a.len(), m * k, "A length mismatch");
    assert_eq!(b.len(), k * n, "B length mismatch");
    assert_eq!(out.len(), m * n, "out length mismatch");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    match isa.clamp_to_supported() {
        SgemmIsa::Scalar => sgemm_nn_scalar_impl(a, b, m, n, k, out),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx512 => sgemm_rowmajor_simd(a, b, (m, n, k), 1.0, false, true, out),
        #[cfg(target_arch = "x86_64")]
        SgemmIsa::Avx2 => sgemm_rowmajor_simd(a, b, (m, n, k), 1.0, false, false, out),
        #[cfg(not(target_arch = "x86_64"))]
        SgemmIsa::Avx512 | SgemmIsa::Avx2 => sgemm_nn_scalar_impl(a, b, m, n, k, out),
    }
}

/// Scalar reference implementation of [`sgemm_nn_rowmajor`] for direct SIMD-vs-scalar parity tests.
pub fn sgemm_nn_scalar(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, out: &mut [f32]) {
    sgemm_nn_rowmajor_isa(SgemmIsa::Scalar, a, b, m, n, k, out);
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
// ---------------------------------------------------------------------------

fn apply_epilogue_scalar(val: f32, bias: f32, cfg: EpilogueCfg<'_>, dst: &mut f32) {
    let mut v = val * cfg.scale + bias;
    if matches!(cfg.epilogue, SgemmEpilogue::GeluTanh) {
        v = gelu_pytorch_tanh_scalar(v);
    }
    match cfg.accum {
        SgemmAccum::Replace => *dst = v,
        SgemmAccum::Add => *dst += v,
    }
}

fn sgemm_nt_packed_scalar_impl(
    a: &[f32],
    b_packed: &PackedSgemmWeights,
    m: usize,
    cfg: EpilogueCfg<'_>,
    out: &mut [f32],
) {
    let n = b_packed.n;
    let k = b_packed.k;
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let c_row = &mut out[r * n..(r + 1) * n];
        for panel in 0..b_packed.num_panels() {
            let j0 = panel * SGEMM_PANEL_NR;
            let lanes = (n - j0).min(SGEMM_PANEL_NR);
            let b_slice = b_packed.panel_k_slice(panel, 0, k);
            let mut acc = [0.0_f32; SGEMM_PANEL_NR];
            for (p, &av) in a_row.iter().enumerate() {
                let bp = &b_slice[p * SGEMM_PANEL_NR..p * SGEMM_PANEL_NR + lanes];
                for lane in 0..lanes {
                    acc[lane] = av.mul_add(bp[lane], acc[lane]);
                }
            }
            for lane in 0..lanes {
                let bias = cfg.bias.map_or(0.0, |b| b[j0 + lane]);
                apply_epilogue_scalar(acc[lane], bias, cfg, &mut c_row[j0 + lane]);
            }
        }
    }
}

fn sgemm_nt_rowmajor_scalar_impl(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    n: usize,
    k: usize,
    scale: f32,
    out: &mut [f32],
) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let c_row = &mut out[r * n..(r + 1) * n];
        for (j, dst) in c_row.iter_mut().enumerate() {
            let b_row = &b_t[j * k..(j + 1) * k];
            let mut acc = 0.0_f32;
            for p in 0..k {
                acc = a_row[p].mul_add(b_row[p], acc);
            }
            *dst = acc * scale;
        }
    }
}

fn sgemm_nn_scalar_impl(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, out: &mut [f32]) {
    out.fill(0.0);
    for (a_row, c_row) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)).take(m) {
        for (&a_ik, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (c_ij, &b_kj) in c_row.iter_mut().zip(b_row) {
                *c_ij = a_ik.mul_add(b_kj, *c_ij);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared packing helpers for x86_64 AVX-512 / AVX2 tiled drivers
// ---------------------------------------------------------------------------

/// Packs `A[i0..i0+mc, k0..k0+kc]` into contiguous micro-panels of `MR` rows (`[mr_blk][kc][MR]`).
/// Remaining rows (`< MR`) are packed in sub-blocks matching the micro-kernel schedule:
/// - `MR = 12`: `12`, then `6`, then `1`s.
/// - `MR = 6`: `6`, then `1`s.
#[cfg(target_arch = "x86_64")]
fn pack_a_tile(
    a: &[f32],
    lda: usize,
    (i0, mc): (usize, usize),
    (k0, kc): (usize, usize),
    mr: usize,
    dst: &mut [f32],
) {
    let mut r = 0;
    let mut off = 0;
    while r < mc {
        let rem = mc - r;
        let step = if rem >= mr {
            mr
        } else if mr == 12 && rem >= 6 {
            6
        } else {
            1
        };
        for p in 0..kc {
            let col = k0 + p;
            for dr in 0..step {
                dst[off + p * step + dr] = a[(i0 + r + dr) * lda + col];
            }
        }
        off += step * kc;
        r += step;
    }
}

/// Packs `B` slice (`[nc, kc]` if `b_transposed` else `[kc, nc]`) into `[panels][kc][32]` layout.
#[cfg(target_arch = "x86_64")]
fn pack_b_tile(
    b: &[f32],
    (n_total, k_total): (usize, usize),
    (j0, nc): (usize, usize),
    (k0, kc): (usize, usize),
    b_transposed: bool,
    dst: &mut [f32],
) {
    let panels = nc.div_ceil(SGEMM_PANEL_NR);
    dst[..panels * kc * SGEMM_PANEL_NR].fill(0.0);
    for panel in 0..panels {
        let pj0 = j0 + panel * SGEMM_PANEL_NR;
        let lanes = (j0 + nc - pj0).min(SGEMM_PANEL_NR);
        let p_dst = &mut dst[panel * kc * SGEMM_PANEL_NR..(panel + 1) * kc * SGEMM_PANEL_NR];
        if b_transposed {
            for lane in 0..lanes {
                let src = &b[(pj0 + lane) * k_total + k0..(pj0 + lane) * k_total + k0 + kc];
                for (p, &val) in src.iter().enumerate() {
                    p_dst[p * SGEMM_PANEL_NR + lane] = val;
                }
            }
        } else {
            for p in 0..kc {
                let src = &b[(k0 + p) * n_total + pj0..(k0 + p) * n_total + pj0 + lanes];
                p_dst[p * SGEMM_PANEL_NR..p * SGEMM_PANEL_NR + lanes].copy_from_slice(src);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 Tiled Drivers (shared by AVX-512F and AVX2+FMA)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
struct PanelKernelArgs<'a> {
    a_pack: &'a [f32],
    b_panel: &'a [f32],
    c_base: *mut f32,
    ldc: usize,
    mc: usize,
    kc: usize,
    lanes: usize,
    first_k: bool,
    last_k: bool,
    cfg: EpilogueCfg<'a>,
    bias_slice: Option<&'a [f32]>,
    use_avx512: bool,
}

#[cfg(target_arch = "x86_64")]
fn run_panel_micro_kernels(args: &PanelKernelArgs<'_>) {
    if args.use_avx512 {
        // SAFETY: Caller verified `avx512f` + `fma` via `SgemmIsa::clamp_to_supported`, and
        // `a_pack`/`b_panel`/`c_base` bounds cover `[mc, kc]`, `[kc, 32]`, and `[mc, lanes]`.
        unsafe { run_panel_avx512(args) };
    } else {
        // SAFETY: Caller verified `avx2` + `fma` via `SgemmIsa::clamp_to_supported`, and
        // `a_pack`/`b_panel`/`c_base` bounds cover `[mc, kc]`, `[kc, 32]`, and `[mc, lanes]`.
        unsafe { run_panel_avx2(args) };
    }
}

#[cfg(target_arch = "x86_64")]
fn sgemm_nt_packed_simd(
    a: &[f32],
    b_packed: &PackedSgemmWeights,
    m: usize,
    cfg: EpilogueCfg<'_>,
    out: &mut [f32],
    use_avx512: bool,
) {
    let n = b_packed.n;
    let k = b_packed.k;
    let mr = if use_avx512 { 12 } else { 6 };
    let need_tmp =
        matches!(cfg.accum, SgemmAccum::Add) && matches!(cfg.epilogue, SgemmEpilogue::GeluTanh);

    with_scratch(|sc| {
        if sc.a_pack.len() < SGEMM_MC * SGEMM_KC {
            sc.a_pack.resize(SGEMM_MC * SGEMM_KC, 0.0);
        }
        if need_tmp && sc.c_tmp.len() < SGEMM_MC * SGEMM_NC {
            sc.c_tmp.resize(SGEMM_MC * SGEMM_NC, 0.0);
        }
        let inner_cfg = if need_tmp {
            EpilogueCfg {
                accum: SgemmAccum::Replace,
                ..cfg
            }
        } else {
            cfg
        };

        for j0 in (0..n).step_by(SGEMM_NC) {
            let nc = (n - j0).min(SGEMM_NC);
            let panel0 = j0 / SGEMM_PANEL_NR;
            let panels = nc.div_ceil(SGEMM_PANEL_NR);

            for i0 in (0..m).step_by(SGEMM_MC) {
                let mc = (m - i0).min(SGEMM_MC);
                for k0 in (0..k).step_by(SGEMM_KC) {
                    let kc = (k - k0).min(SGEMM_KC);
                    let first_k = k0 == 0;
                    let last_k = k0 + kc == k;
                    pack_a_tile(a, k, (i0, mc), (k0, kc), mr, &mut sc.a_pack);

                    for p_idx in 0..panels {
                        let col_off = p_idx * SGEMM_PANEL_NR;
                        let lanes = (nc - col_off).min(SGEMM_PANEL_NR);
                        let (c_base, ldc) = if need_tmp {
                            // SAFETY: `sc.c_tmp` has at least `mc * nc` elements and `col_off < nc`.
                            (unsafe { sc.c_tmp.as_mut_ptr().add(col_off) }, nc)
                        } else {
                            // SAFETY: `i0 * n + j0 + col_off < m * n == out.len()`.
                            (unsafe { out.as_mut_ptr().add(i0 * n + j0 + col_off) }, n)
                        };
                        let bias_slice = cfg.bias.map(|b| &b[j0 + col_off..j0 + col_off + lanes]);
                        run_panel_micro_kernels(&PanelKernelArgs {
                            a_pack: &sc.a_pack,
                            b_panel: b_packed.panel_k_slice(panel0 + p_idx, k0, kc),
                            c_base,
                            ldc,
                            mc,
                            kc,
                            lanes,
                            first_k,
                            last_k,
                            cfg: inner_cfg,
                            bias_slice,
                            use_avx512,
                        });
                    }
                }
                if need_tmp {
                    for r in 0..mc {
                        let dst = &mut out[(i0 + r) * n + j0..(i0 + r) * n + j0 + nc];
                        let src = &sc.c_tmp[r * nc..(r + 1) * nc];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
fn sgemm_rowmajor_simd(
    a: &[f32],
    b: &[f32],
    (m, n, k): (usize, usize, usize),
    scale: f32,
    b_transposed: bool,
    use_avx512: bool,
    out: &mut [f32],
) {
    let mr = if use_avx512 { 12 } else { 6 };
    let cfg = EpilogueCfg {
        scale,
        bias: None,
        accum: SgemmAccum::Replace,
        epilogue: SgemmEpilogue::None,
    };
    with_scratch(|sc| {
        if sc.a_pack.len() < SGEMM_MC * SGEMM_KC {
            sc.a_pack.resize(SGEMM_MC * SGEMM_KC, 0.0);
        }
        let b_need = SGEMM_NC.div_ceil(SGEMM_PANEL_NR) * SGEMM_KC * SGEMM_PANEL_NR;
        if sc.b_pack.len() < b_need {
            sc.b_pack.resize(b_need, 0.0);
        }
        for j0 in (0..n).step_by(SGEMM_NC) {
            let nc = (n - j0).min(SGEMM_NC);
            let panels = nc.div_ceil(SGEMM_PANEL_NR);
            for k0 in (0..k).step_by(SGEMM_KC) {
                let kc = (k - k0).min(SGEMM_KC);
                let first_k = k0 == 0;
                let last_k = k0 + kc == k;
                pack_b_tile(b, (n, k), (j0, nc), (k0, kc), b_transposed, &mut sc.b_pack);

                for i0 in (0..m).step_by(SGEMM_MC) {
                    let mc = (m - i0).min(SGEMM_MC);
                    pack_a_tile(a, k, (i0, mc), (k0, kc), mr, &mut sc.a_pack);
                    for p_idx in 0..panels {
                        let col_off = p_idx * SGEMM_PANEL_NR;
                        let lanes = (nc - col_off).min(SGEMM_PANEL_NR);
                        let b_panel = &sc.b_pack
                            [p_idx * kc * SGEMM_PANEL_NR..(p_idx + 1) * kc * SGEMM_PANEL_NR];
                        // SAFETY: `i0 * n + j0 + col_off < m * n == out.len()`.
                        let c_base = unsafe { out.as_mut_ptr().add(i0 * n + j0 + col_off) };
                        run_panel_micro_kernels(&PanelKernelArgs {
                            a_pack: &sc.a_pack,
                            b_panel,
                            c_base,
                            ldc: n,
                            mc,
                            kc,
                            lanes,
                            first_k,
                            last_k,
                            cfg,
                            bias_slice: None,
                            use_avx512,
                        });
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// AVX-512F + FMA Micro-Kernels (12x32, 6x32, 1x32 + vectorized GELU epilogue)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn gelu_tanh_avx512(x: core::arch::x86_64::__m512) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        _mm512_add_epi32, _mm512_add_ps, _mm512_castsi512_ps, _mm512_cvtps_epi32, _mm512_div_ps,
        _mm512_fmadd_ps, _mm512_fnmadd_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps,
        _mm512_roundscale_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_slli_epi32,
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    let one = _mm512_set1_ps(1.0);
    let x2 = _mm512_mul_ps(x, x);
    let inner = _mm512_fmadd_ps(_mm512_set1_ps(GELU_COEFF), x2, one);
    let neg_2_s2p = _mm512_set1_ps(-2.0 * GELU_SQRT_2_OVER_PI);
    let u = _mm512_mul_ps(_mm512_mul_ps(neg_2_s2p, x), inner);
    let u = _mm512_min_ps(
        _mm512_max_ps(u, _mm512_set1_ps(-87.0)),
        _mm512_set1_ps(87.0),
    );

    let inv_ln2 = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let n_f = _mm512_roundscale_ps(
        _mm512_mul_ps(u, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm512_fnmadd_ps(n_f, _mm512_set1_ps(LN2_HI), u);
    let r = _mm512_fnmadd_ps(n_f, _mm512_set1_ps(LN2_LO), r);

    let mut p = _mm512_set1_ps(1.0 / 720.0);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 120.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 24.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0 / 6.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);

    let n_i = _mm512_cvtps_epi32(n_f);
    let exp_bits = _mm512_slli_epi32(_mm512_add_epi32(n_i, _mm512_set1_epi32(127)), 23);
    let exp_u = _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits));
    _mm512_div_ps(x, _mm512_add_ps(one, exp_u))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn finalize_zmm_vec(
    mut v: core::arch::x86_64::__m512,
    bias_v: core::arch::x86_64::__m512,
    has_bias: bool,
    scale: f32,
    epilogue: SgemmEpilogue,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{_mm512_add_ps, _mm512_mul_ps, _mm512_set1_ps};
    if scale.to_bits() != 1.0_f32.to_bits() {
        v = _mm512_mul_ps(v, _mm512_set1_ps(scale));
    }
    if has_bias {
        v = _mm512_add_ps(v, bias_v);
    }
    if matches!(epilogue, SgemmEpilogue::GeluTanh) {
        v = gelu_tanh_avx512(v);
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn micro_mx32_avx512<const MR: usize>(
    a_ptr: *const f32,
    b_ptr: *const f32,
    c_ptr: *mut f32,
    args: &PanelKernelArgs<'_>,
) {
    use core::arch::x86_64::{
        __m512, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mask_storeu_ps,
        _mm512_maskz_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let kc = args.kc;
    let ldc = args.ldc;
    let lanes = args.lanes;
    let mask0: u16 = if lanes >= 16 {
        0xFFFF
    } else {
        (1u32 << lanes) as u16 - 1
    };
    let mask1: u16 = if lanes >= 32 {
        0xFFFF
    } else if lanes > 16 {
        (1u32 << (lanes - 16)) as u16 - 1
    } else {
        0
    };

    let mut c0: [__m512; MR] = [_mm512_setzero_ps(); MR];
    let mut c1: [__m512; MR] = [_mm512_setzero_ps(); MR];

    let mut ap = a_ptr;
    let mut bp = b_ptr;
    let mut p = 0;
    while p + 4 <= kc {
        for _ in 0..4 {
            let b0 = _mm512_loadu_ps(bp);
            let b1 = _mm512_loadu_ps(bp.add(16));
            for r in 0..MR {
                let av = _mm512_set1_ps(*ap.add(r));
                c0[r] = _mm512_fmadd_ps(av, b0, c0[r]);
                c1[r] = _mm512_fmadd_ps(av, b1, c1[r]);
            }
            ap = ap.add(MR);
            bp = bp.add(SGEMM_PANEL_NR);
        }
        p += 4;
    }
    while p < kc {
        let b0 = _mm512_loadu_ps(bp);
        let b1 = _mm512_loadu_ps(bp.add(16));
        for r in 0..MR {
            let av = _mm512_set1_ps(*ap.add(r));
            c0[r] = _mm512_fmadd_ps(av, b0, c0[r]);
            c1[r] = _mm512_fmadd_ps(av, b1, c1[r]);
        }
        ap = ap.add(MR);
        bp = bp.add(SGEMM_PANEL_NR);
        p += 1;
    }

    let load_prev = !args.first_k || matches!(args.cfg.accum, SgemmAccum::Add);
    let (has_bias, bias0, bias1) = if args.last_k {
        if let Some(bs) = args.bias_slice {
            let b0 = _mm512_maskz_loadu_ps(mask0, bs.as_ptr());
            let b1 = if mask1 != 0 {
                _mm512_maskz_loadu_ps(mask1, bs.as_ptr().add(16))
            } else {
                _mm512_setzero_ps()
            };
            (true, b0, b1)
        } else {
            (false, _mm512_setzero_ps(), _mm512_setzero_ps())
        }
    } else {
        (false, _mm512_setzero_ps(), _mm512_setzero_ps())
    };

    for r in 0..MR {
        let row_ptr = c_ptr.add(r * ldc);
        let mut v0 = c0[r];
        let mut v1 = c1[r];
        if load_prev {
            if lanes == 32 {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(row_ptr));
                v1 = _mm512_add_ps(v1, _mm512_loadu_ps(row_ptr.add(16)));
            } else {
                v0 = _mm512_add_ps(v0, _mm512_maskz_loadu_ps(mask0, row_ptr));
                if mask1 != 0 {
                    v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(mask1, row_ptr.add(16)));
                }
            }
        }
        if args.last_k {
            v0 = finalize_zmm_vec(v0, bias0, has_bias, args.cfg.scale, args.cfg.epilogue);
            if mask1 != 0 {
                v1 = finalize_zmm_vec(v1, bias1, has_bias, args.cfg.scale, args.cfg.epilogue);
            }
        }
        if lanes == 32 {
            _mm512_storeu_ps(row_ptr, v0);
            _mm512_storeu_ps(row_ptr.add(16), v1);
        } else {
            _mm512_mask_storeu_ps(row_ptr, mask0, v0);
            if mask1 != 0 {
                _mm512_mask_storeu_ps(row_ptr.add(16), mask1, v1);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn run_panel_avx512(args: &PanelKernelArgs<'_>) {
    let mut r = 0;
    let mut a_off = 0;
    let b_ptr = args.b_panel.as_ptr();
    while r + 12 <= args.mc {
        micro_mx32_avx512::<12>(
            args.a_pack.as_ptr().add(a_off),
            b_ptr,
            args.c_base.add(r * args.ldc),
            args,
        );
        a_off += 12 * args.kc;
        r += 12;
    }
    if r + 6 <= args.mc {
        micro_mx32_avx512::<6>(
            args.a_pack.as_ptr().add(a_off),
            b_ptr,
            args.c_base.add(r * args.ldc),
            args,
        );
        a_off += 6 * args.kc;
        r += 6;
    }
    while r < args.mc {
        micro_mx32_avx512::<1>(
            args.a_pack.as_ptr().add(a_off),
            b_ptr,
            args.c_base.add(r * args.ldc),
            args,
        );
        a_off += args.kc;
        r += 1;
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA Micro-Kernels (6x16, 1x16 + vectorized GELU epilogue)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn gelu_tanh_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_add_ps, _mm256_castsi256_ps, _mm256_cvtps_epi32, _mm256_div_ps,
        _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
        _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT,
    };
    let one = _mm256_set1_ps(1.0);
    let x2 = _mm256_mul_ps(x, x);
    let inner = _mm256_fmadd_ps(_mm256_set1_ps(GELU_COEFF), x2, one);
    let u = _mm256_mul_ps(
        _mm256_mul_ps(_mm256_set1_ps(-2.0 * GELU_SQRT_2_OVER_PI), x),
        inner,
    );
    let u = _mm256_min_ps(
        _mm256_max_ps(u, _mm256_set1_ps(-87.0)),
        _mm256_set1_ps(87.0),
    );

    let n_f = _mm256_round_ps(
        _mm256_mul_ps(u, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n_f, _mm256_set1_ps(LN2_HI), u);
    let r = _mm256_fnmadd_ps(n_f, _mm256_set1_ps(LN2_LO), r);

    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let n_i = _mm256_cvtps_epi32(n_f);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(n_i, _mm256_set1_epi32(127)), 23);
    let exp_u = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    _mm256_div_ps(x, _mm256_add_ps(one, exp_u))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn finalize_ymm_vec(
    mut v: core::arch::x86_64::__m256,
    bias_v: core::arch::x86_64::__m256,
    has_bias: bool,
    scale: f32,
    epilogue: SgemmEpilogue,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{_mm256_add_ps, _mm256_mul_ps, _mm256_set1_ps};
    if scale.to_bits() != 1.0_f32.to_bits() {
        v = _mm256_mul_ps(v, _mm256_set1_ps(scale));
    }
    if has_bias {
        v = _mm256_add_ps(v, bias_v);
    }
    if matches!(epilogue, SgemmEpilogue::GeluTanh) {
        v = gelu_tanh_avx2(v);
    }
    v
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn micro_mx16_avx2<const MR: usize>(
    a_ptr: *const f32,
    b_ptr: *const f32,
    c_ptr: *mut f32,
    sub_lanes: usize,
    bias_sub: Option<&[f32]>,
    args: &PanelKernelArgs<'_>,
) {
    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let kc = args.kc;
    let ldc = args.ldc;
    let mut c0: [__m256; MR] = [_mm256_setzero_ps(); MR];
    let mut c1: [__m256; MR] = [_mm256_setzero_ps(); MR];

    let mut ap = a_ptr;
    let mut bp = b_ptr;
    for _ in 0..kc {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));
        for r in 0..MR {
            let av = _mm256_set1_ps(*ap.add(r));
            c0[r] = _mm256_fmadd_ps(av, b0, c0[r]);
            c1[r] = _mm256_fmadd_ps(av, b1, c1[r]);
        }
        ap = ap.add(MR);
        bp = bp.add(SGEMM_PANEL_NR);
    }

    let load_prev = !args.first_k || matches!(args.cfg.accum, SgemmAccum::Add);
    let mut tmp = [0.0_f32; 16];
    let mut bias_arr = [0.0_f32; 16];
    let has_bias = args.last_k && bias_sub.is_some();
    if let Some(bs) = bias_sub {
        bias_arr[..sub_lanes].copy_from_slice(&bs[..sub_lanes]);
    }
    let bias0 = _mm256_loadu_ps(bias_arr.as_ptr());
    let bias1 = _mm256_loadu_ps(bias_arr.as_ptr().add(8));

    for r in 0..MR {
        let row_ptr = c_ptr.add(r * ldc);
        if sub_lanes == 16 {
            let mut v0 = c0[r];
            let mut v1 = c1[r];
            if load_prev {
                v0 = _mm256_add_ps(v0, _mm256_loadu_ps(row_ptr));
                v1 = _mm256_add_ps(v1, _mm256_loadu_ps(row_ptr.add(8)));
            }
            if args.last_k {
                v0 = finalize_ymm_vec(v0, bias0, has_bias, args.cfg.scale, args.cfg.epilogue);
                v1 = finalize_ymm_vec(v1, bias1, has_bias, args.cfg.scale, args.cfg.epilogue);
            }
            _mm256_storeu_ps(row_ptr, v0);
            _mm256_storeu_ps(row_ptr.add(8), v1);
        } else {
            _mm256_storeu_ps(tmp.as_mut_ptr(), c0[r]);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), c1[r]);
            for lane in 0..sub_lanes {
                let mut v = tmp[lane];
                if load_prev {
                    v += *row_ptr.add(lane);
                }
                if args.last_k {
                    v *= args.cfg.scale;
                    if has_bias {
                        v += bias_arr[lane];
                    }
                    if matches!(args.cfg.epilogue, SgemmEpilogue::GeluTanh) {
                        v = gelu_pytorch_tanh_scalar(v);
                    }
                }
                *row_ptr.add(lane) = v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn run_panel_avx2(args: &PanelKernelArgs<'_>) {
    let halves = [
        (0usize, args.lanes.min(16)),
        (16usize, args.lanes.saturating_sub(16)),
    ];
    for (col_off, sub_lanes) in halves {
        if sub_lanes == 0 {
            continue;
        }
        let b_ptr = args.b_panel.as_ptr().add(col_off);
        let bias_sub = args.bias_slice.map(|bs| &bs[col_off..col_off + sub_lanes]);
        let mut r = 0;
        let mut a_off = 0;
        while r + 6 <= args.mc {
            micro_mx16_avx2::<6>(
                args.a_pack.as_ptr().add(a_off),
                b_ptr,
                args.c_base.add(r * args.ldc + col_off),
                sub_lanes,
                bias_sub,
                args,
            );
            a_off += 6 * args.kc;
            r += 6;
        }
        while r < args.mc {
            micro_mx16_avx2::<1>(
                args.a_pack.as_ptr().add(a_off),
                b_ptr,
                args.c_base.add(r * args.ldc + col_off),
                sub_lanes,
                bias_sub,
                args,
            );
            a_off += args.kc;
            r += 1;
        }
    }
}
