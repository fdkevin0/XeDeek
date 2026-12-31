//! Shared generic tile, batch, SwiGLU, and ISA-dispatch skeletons for quantized CPU MoE kernels.
//!
//! Parameterized over format-specific [`QuantKernel`] (`W3A16_G64`, `W4A16_G128`, `W4A16_G32_ASYM`,
//! `Q8_0_G128`) and [`TileDotKernel`] (`MXFP4_G32`, `NVFP4_G16`) micro-kernels while preserving
//! isolated `#[target_feature]` boundaries so hot AVX-512 and AVX2 loops remain spill-free.

use xedeek_core::quant::{f16_bits_to_f32, E2M1_LUT};
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::q8_avx512::Q8G128Kernel;
use crate::scratch::{ensure_zeroed, run_and_reduce_fp4_tls, ScratchBuffers};
#[cfg(target_arch = "x86_64")]
use crate::simd_util::{
    accum_4bit_sub_avx512bf16, accum_e2m1_sub_avx2, accum_e2m1_sub_avx512,
    pack_bf16_pairs_from_f16_avx512bf16, prefetch_fp4_next_kblk,
    store_16_f32_as_bf16_stride4_pairs, BF16_PERM_STRIDE4, E2M1_BF16_LUT32,
};
use crate::simd_util::{
    accum_e2m1_sub_scalar, clamped_relu2_scalar, convert_f32_to_f16, swiglu_f16_round_scalar,
    swiglu_softcap_f16_scalar,
};
use crate::types::{CpuIsa, MoeWeightFormat};
use crate::w3a16_avx512::W3A16Kernel;
use crate::w4a16_avx512::{W4A16G128Kernel, W4A16G32AsymKernel};

/// Quantized tile-major weights and FP16 scales for one projection matrix.
#[derive(Clone, Copy)]
pub(crate) struct TileWeights<'a> {
    pub(crate) qw: &'a [u32],
    pub(crate) sc: &'a [u16],
}

#[cfg(target_arch = "x86_64")]
impl TileWeights<'_> {
    #[inline]
    unsafe fn n_ptrs<const N: usize>(
        self,
        base_tile: usize,
        qw_s: usize,
        sc_s: usize,
    ) -> ([*const u32; N], [*const u16; N]) {
        (
            std::array::from_fn(|i| self.qw.as_ptr().add((base_tile + i) * qw_s)),
            std::array::from_fn(|i| self.sc.as_ptr().add((base_tile + i) * sc_s)),
        )
    }
}

/// Output tile range `[begin, end)` and reduction dimension `k` for one projection call.
#[derive(Clone, Copy)]
pub(crate) struct TileRange {
    pub(crate) begin: usize,
    pub(crate) end: usize,
    pub(crate) k: usize,
}

/// Batched FP32 input activations and group biases for one projection call.
#[derive(Clone, Copy)]
pub(crate) struct BatchX<'a> {
    pub(crate) rows: &'a [&'a [f32]],
    pub(crate) bias: &'a [&'a [f32]],
}

/// Output accumulation target for `down_proj` micro-kernels.
pub(crate) struct DownAccum<'a> {
    pub(crate) token_indices: &'a [usize],
    pub(crate) route_weights: &'a [f32],
    pub(crate) y: &'a mut [f32],
    pub(crate) hidden: usize,
    pub(crate) acc: bool,
}

/// Decode and verification share a reduction tree; prompt evaluation keeps historical grouping.
#[derive(Clone, Copy)]
pub(crate) enum Projection {
    Decode(MoeWeightFormat),
    Prefill(MoeWeightFormat),
}

/// Format-specific dequantization micro-kernels plugged into the shared CPU MoE skeletons.
pub(crate) trait QuantKernel: Sized {
    const PREFILL: bool;
    const GRP: usize;
    const U32_PER_GRP: usize;
    const SC_U16_PER_GRP: usize = 16;
    const ASYM_SCALE_MIN: bool = false;
    const AVX512_M1_UNROLL: usize;
    const AVX512_BATCH_DN_UNROLL: usize;
    #[cfg(target_arch = "x86_64")]
    const BF16_PERM: &'static [i16; 32];

    #[inline]
    fn qw_tile_stride(k: usize) -> usize {
        (k / Self::GRP) * Self::U32_PER_GRP
    }
    #[inline]
    fn sc_tile_stride(k: usize) -> usize {
        (k / Self::GRP) * Self::SC_U16_PER_GRP
    }

    fn accum_kg_scalar(x_grp: &[f32], qw_grp: &[u32], acc: &mut [f32; 16]);

    fn gemv_tile_scalar(x: &[f32], xb: &[f32], qw: &[u32], sc: &[u16], num_kg: usize) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for kg in 0..num_kg {
            let (qwg, scg) = (
                &qw[kg * Self::U32_PER_GRP..],
                &sc[kg * Self::SC_U16_PER_GRP..],
            );
            let mut acc = if Self::ASYM_SCALE_MIN {
                [0.0f32; 16]
            } else {
                [xb[kg]; 16]
            };
            Self::accum_kg_scalar(&x[kg * Self::GRP..], qwg, &mut acc);
            for n in 0..16 {
                let d = f16_bits_to_f32(scg[n]);
                out[n] += if Self::ASYM_SCALE_MIN {
                    acc[n].mul_add(d, xb[kg] * f16_bits_to_f32(scg[16 + n]))
                } else {
                    acc[n] * d
                };
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        xb_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N];

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_avx512bf16<const N: usize, const CNT: usize>(
        x_pair_ptrs: &[*const u32; CNT],
        xb_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N];

    #[cfg(target_arch = "x86_64")]
    unsafe fn prefetch_next_kg_avx2(qw_grp: *const u32);

    #[cfg(target_arch = "x86_64")]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK];

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_chunk_kg_avx2<const CHUNK: usize>(
        x_ptrs: &[*const f32],
        xb_ptrs: &[*const f32],
        kg: usize,
        qw_grp: *const u32,
        sc_grp: *const u16,
        totals: &mut [[core::arch::x86_64::__m256; 2]],
    ) {
        accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, xb_ptrs, kg, qw_grp, sc_grp, totals);
    }
}

macro_rules! by_fmt {
    ($fmt:expr, $f:ident, $($arg:expr),+) => {
        match $fmt {
            Projection::Decode(MoeWeightFormat::W3A16G64) => $f::<W3A16Kernel<false>>($($arg),+),
            Projection::Prefill(MoeWeightFormat::W3A16G64) => $f::<W3A16Kernel<true>>($($arg),+),
            Projection::Decode(MoeWeightFormat::W4A16G128) => $f::<W4A16G128Kernel<false>>($($arg),+),
            Projection::Prefill(MoeWeightFormat::W4A16G128) => $f::<W4A16G128Kernel<true>>($($arg),+),
            Projection::Decode(MoeWeightFormat::W4A16G32Asym) => $f::<W4A16G32AsymKernel<false>>($($arg),+),
            Projection::Prefill(MoeWeightFormat::W4A16G32Asym) => $f::<W4A16G32AsymKernel<true>>($($arg),+),
            Projection::Decode(MoeWeightFormat::Q8G128) => $f::<Q8G128Kernel<false>>($($arg),+),
            Projection::Prefill(MoeWeightFormat::Q8G128) => $f::<Q8G128Kernel<true>>($($arg),+),
            Projection::Decode(_) | Projection::Prefill(_) => {
                unreachable!("FP4 and low-bit GGUF formats use TileDotKernel backend")
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch {
    (@4 $len:expr, $fn:ident, $k:ty, $($arg:expr),+) => {
        match $len {
            1 => $fn::<$k, 1>($($arg),+),
            2 => $fn::<$k, 2>($($arg),+),
            3 => $fn::<$k, 3>($($arg),+),
            4 => $fn::<$k, 4>($($arg),+),
            _ => {}
        }
    };
    (@8 $len:expr, $fn:ident, $k:ty, $($arg:expr),+) => {
        match $len {
            1..=4 => dispatch_batch!(@4 $len, $fn, $k, $($arg),+),
            5 => $fn::<$k, 5>($($arg),+),
            6 => $fn::<$k, 6>($($arg),+),
            7 => $fn::<$k, 7>($($arg),+),
            8 => $fn::<$k, 8>($($arg),+),
            _ => {}
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_isa_chunks {
    ($isa:expr, $len:expr, $bf16:ident, $a512:ident, $a2:ident, $k:ty, |$off:ident, $end:ident| ($($arg:expr),+ $(,)?)) => {
        if $isa != CpuIsa::Scalar {
            // Cap decode AVX-512 and AVX512-BF16 chunks at 4 tokens to avoid register spills.
            let width = if $isa == CpuIsa::Avx512Bf16 || ($isa == CpuIsa::Avx512 && !<$k>::PREFILL) { 4 } else { 8 };
            let mut $off = 0usize;
            while $off < $len {
                let take = ($len - $off).min(width);
                let $end = $off + take;
                // SAFETY: `clamp_to_supported()` verified the target SIMD ISA; bounds asserted above.
                unsafe {
                    match $isa {
                        CpuIsa::Avx512Bf16 => dispatch_batch!(@4 take, $bf16, $k, $($arg),+),
                        CpuIsa::Avx512 => dispatch_batch!(@8 take, $a512, $k, $($arg),+),
                        CpuIsa::Avx2 => dispatch_batch!(@8 take, $a2, $k, $($arg),+),
                        CpuIsa::Scalar => unreachable!("Scalar handled below"),
                    }
                }
                $off = $end;
            }
            return;
        }
    };
}

pub(crate) fn run_gu(
    isa: CpuIsa,
    fmt: MoeWeightFormat,
    x: &[f32],
    xb: &[f32],
    w: TileWeights<'_>,
    mid: &mut [f32],
    r: TileRange,
) {
    run_gu_batch_slices(
        isa,
        Projection::Decode(fmt),
        BatchX {
            rows: &[x],
            bias: &[xb],
        },
        w,
        &mut [mid],
        r,
    );
}

pub(crate) fn run_gu_batch_slices(
    isa: CpuIsa,
    fmt: Projection,
    x: BatchX<'_>,
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    r: TileRange,
) {
    by_fmt!(fmt, eval_gu_batch_slices, isa, x.rows, x.bias, w, mid, r);
}

pub(crate) fn run_up_relu2_batch_slices(
    isa: CpuIsa,
    fmt: Projection,
    x: BatchX<'_>,
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    clamp_scale: f32,
    r: TileRange,
) {
    by_fmt!(
        fmt,
        eval_single_proj_batch_slices,
        isa,
        x.rows,
        x.bias,
        w,
        mid,
        Some(clamp_scale),
        r
    );
}

/// Evaluates 1..=4 rows against a single quantized output tile (`16` rows) using full SIMD ISA.
pub(crate) fn eval_quant_tile_rows(
    fmt: MoeWeightFormat,
    isa: CpuIsa,
    x_f32: &[f32],
    offs: &[usize],
    w: TileWeights<'_>,
    k: usize,
    out: &mut [[f32; 16]],
) {
    use crate::simd_util::prepare_x_bias_from_f32;
    let cnt = offs.len();
    if cnt == 0 {
        return;
    }
    let nkg = k / fmt.group_size();
    let mut x_rows = [&x_f32[0..0]; 4];
    for (j, &off) in offs.iter().enumerate() {
        x_rows[j] = &x_f32[off..off + k];
    }
    let mut xb_buf = vec![0.0f32; cnt * nkg];
    for j in 0..cnt {
        prepare_x_bias_from_f32(isa, fmt, x_rows[j], &mut xb_buf[j * nkg..(j + 1) * nkg], k);
    }
    let xb_rows: [&[f32]; 4] = std::array::from_fn(|j| {
        if j < cnt {
            &xb_buf[j * nkg..(j + 1) * nkg]
        } else {
            &xb_buf[0..0]
        }
    });
    let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; 16], [0.0f32; 16], [0.0f32; 16], [0.0f32; 16]);
    let mut out_slices: [&mut [f32]; 4] = [&mut s0, &mut s1, &mut s2, &mut s3];
    by_fmt!(
        Projection::Decode(fmt),
        eval_single_proj_batch_slices,
        isa,
        &x_rows[..cnt],
        &xb_rows[..cnt],
        w,
        &mut out_slices[..cnt],
        None,
        TileRange {
            begin: 0,
            end: 1,
            k,
        }
    );
    let results = [s0, s1, s2, s3];
    out[..cnt].copy_from_slice(&results[..cnt]);
}

pub(crate) fn run_dn(
    isa: CpuIsa,
    fmt: MoeWeightFormat,
    m: &[f32],
    mb: &[f32],
    w: TileWeights<'_>,
    out: DownAccum<'_>,
    r: TileRange,
) {
    run_dn_batch(
        isa,
        Projection::Decode(fmt),
        BatchX {
            rows: &[m],
            bias: &[mb],
        },
        w,
        out,
        r,
    );
}

pub(crate) fn run_dn_batch(
    isa: CpuIsa,
    fmt: Projection,
    m: BatchX<'_>,
    w: TileWeights<'_>,
    mut out: DownAccum<'_>,
    r: TileRange,
) {
    by_fmt!(fmt, eval_dn_batch, isa, m, w, &mut out, r);
}

#[inline]
fn tile_strides<K: QuantKernel>(k: usize) -> (usize, usize, usize) {
    (k / K::GRP, K::qw_tile_stride(k), K::sc_tile_stride(k))
}

pub(crate) fn eval_gu_batch_slices<K: QuantKernel>(
    isa: CpuIsa,
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    r: TileRange,
) {
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end || x.is_empty() {
        return;
    }
    assert!(xb.len() >= x.len() && mid.len() >= x.len());
    assert!(w.qw.len() >= 2 * r.end * qs && w.sc.len() >= 2 * r.end * ss);
    for j in 0..x.len() {
        assert!(x[j].len() >= r.k && xb[j].len() >= nkg && mid[j].len() >= r.end * 16);
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_isa_chunks!(
        isa,
        x.len(),
        gu_avx512bf16,
        gu_avx512,
        gu_avx2,
        K,
        |o, e| (&x[o..e], &xb[o..e], w, &mut mid[o..e], r)
    );
    let _ = isa;
    for j in 0..x.len() {
        for nt in r.begin..r.end {
            let g = K::gemv_tile_scalar(
                x[j],
                xb[j],
                &w.qw[(2 * nt) * qs..],
                &w.sc[(2 * nt) * ss..],
                nkg,
            );
            let u = K::gemv_tile_scalar(
                x[j],
                xb[j],
                &w.qw[(2 * nt + 1) * qs..],
                &w.sc[(2 * nt + 1) * ss..],
                nkg,
            );
            for i in 0..16 {
                mid[j][nt * 16 + i] = swiglu_f16_round_scalar(g[i], u[i]);
            }
        }
    }
}

pub(crate) fn eval_single_proj_batch_slices<K: QuantKernel>(
    isa: CpuIsa,
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    relu2_clamp: Option<f32>,
    r: TileRange,
) {
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end || x.is_empty() {
        return;
    }
    assert!(xb.len() >= x.len() && mid.len() >= x.len());
    assert!(w.qw.len() >= r.end * qs && w.sc.len() >= r.end * ss);
    for j in 0..x.len() {
        assert!(x[j].len() >= r.k && xb[j].len() >= nkg && mid[j].len() >= r.end * 16);
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_isa_chunks!(
        isa,
        x.len(),
        single_avx512bf16,
        single_avx512,
        single_avx2,
        K,
        |o, e| (&x[o..e], &xb[o..e], w, &mut mid[o..e], relu2_clamp, r)
    );
    let _ = isa;
    for j in 0..x.len() {
        for nt in r.begin..r.end {
            let u = K::gemv_tile_scalar(x[j], xb[j], &w.qw[nt * qs..], &w.sc[nt * ss..], nkg);
            for i in 0..16 {
                mid[j][nt * 16 + i] = match relu2_clamp {
                    Some(c) => crate::simd_util::clamped_relu2_scalar(u[i], c),
                    None => u[i],
                };
            }
        }
    }
}

pub(crate) fn eval_dn_batch<K: QuantKernel>(
    isa: CpuIsa,
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: &mut DownAccum<'_>,
    r: TileRange,
) {
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end || m.rows.is_empty() {
        return;
    }
    let n = m.rows.len();
    assert!(m.bias.len() >= n && out.token_indices.len() >= n && out.route_weights.len() >= n);
    assert!(w.qw.len() >= r.end * qs && w.sc.len() >= r.end * ss && r.end * 16 <= out.hidden);
    for j in 0..n {
        assert!(m.rows[j].len() >= r.k && m.bias[j].len() >= nkg);
        assert!(out.token_indices[j]
            .checked_add(1)
            .and_then(|t| t.checked_mul(out.hidden))
            .is_some_and(|e| e <= out.y.len()));
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_isa_chunks!(isa, n, dn_avx512bf16, dn_avx512, dn_avx2, K, |o, e| (
        BatchX {
            rows: &m.rows[o..e],
            bias: &m.bias[o..e]
        },
        w,
        &mut DownAccum {
            token_indices: &out.token_indices[o..e],
            route_weights: &out.route_weights[o..e],
            y: out.y,
            hidden: out.hidden,
            acc: out.acc
        },
        r,
    ));
    let _ = isa;
    for j in 0..n {
        let (tok, rw) = (out.token_indices[j], out.route_weights[j]);
        let y_row = &mut out.y[tok * out.hidden..(tok + 1) * out.hidden];
        for nt in r.begin..r.end {
            let v = K::gemv_tile_scalar(
                m.rows[j],
                m.bias[j],
                &w.qw[nt * qs..],
                &w.sc[nt * ss..],
                nkg,
            );
            let dst = &mut y_row[nt * 16..nt * 16 + 16];
            for i in 0..16 {
                dst[i] = if out.acc {
                    dst[i] + rw * v[i]
                } else {
                    rw * v[i]
                };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
std::thread_local! {
    static BF16_PAIR_SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn with_packed_rows_bf16<K: QuantKernel, const CNT: usize>(
    rows: &[&[f32]],
    k: usize,
    f: impl FnOnce(&[*const u32; CNT]),
) {
    use crate::simd_util::pack_bf16_pairs_from_f32_avx512bf16;
    let plen = k / 2;
    BF16_PAIR_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < CNT * plen {
            buf.resize(CNT * plen, 0);
        }
        for j in 0..CNT {
            pack_bf16_pairs_from_f32_avx512bf16(
                &rows[j][..k],
                &mut buf[j * plen..(j + 1) * plen],
                K::BF16_PERM,
            );
        }
        let base = buf.as_ptr();
        let ptrs: [*const u32; CNT] = std::array::from_fn(|j| base.add(j * plen));
        f(&ptrs);
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn gu_avx512bf16<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    with_packed_rows_bf16::<K, CNT>(x, r.k, |xp| {
        for nt in r.begin..r.end {
            let (qwp, scp) = w.n_ptrs::<2>(2 * nt, qs, ss);
            let outs = K::gemv_ntiles_avx512bf16::<2, CNT>(xp, &xbp, qwp, scp, nkg);
            for j in 0..CNT {
                _mm512_storeu_ps(
                    mp[j].add(nt * 16),
                    swiglu_f16round_avx512(outs[0][j], outs[1][j]),
                );
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_single_avx512(
    dst: *mut f32,
    v: core::arch::x86_64::__m512,
    relu2_clamp: Option<f32>,
) {
    use core::arch::x86_64::{_mm512_max_ps, _mm512_mul_ps, _mm512_setzero_ps, _mm512_storeu_ps};
    match relu2_clamp {
        None => _mm512_storeu_ps(dst, v),
        Some(c) if c <= 0.0 => {
            let r = _mm512_max_ps(v, _mm512_setzero_ps());
            _mm512_storeu_ps(dst, _mm512_mul_ps(r, r));
        }
        Some(c) => {
            let mut tmp = [0.0f32; 16];
            _mm512_storeu_ps(tmp.as_mut_ptr(), v);
            for x in &mut tmp {
                *x = crate::simd_util::clamped_relu2_scalar(*x, c);
            }
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, 16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn single_avx512bf16<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    relu2_clamp: Option<f32>,
    r: TileRange,
) {
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    with_packed_rows_bf16::<K, CNT>(x, r.k, |xp| {
        for nt in r.begin..r.end {
            let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
            let outs = K::gemv_ntiles_avx512bf16::<1, CNT>(xp, &xbp, qwp, scp, nkg);
            for j in 0..CNT {
                store_single_avx512(mp[j].add(nt * 16), outs[0][j], relu2_clamp);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn single_avx512<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    relu2_clamp: Option<f32>,
    r: TileRange,
) {
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    for nt in r.begin..r.end {
        let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
        let outs = K::gemv_ntiles_avx512::<1, CNT>(&xp, &xbp, qwp, scp, nkg);
        for j in 0..CNT {
            store_single_avx512(mp[j].add(nt * 16), outs[0][j], relu2_clamp);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn single_avx2<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    relu2_clamp: Option<f32>,
    r: TileRange,
) {
    use core::arch::x86_64::{_mm256_max_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps};
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    for nt in r.begin..r.end {
        let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
        let uv = gemv_tile_avx2::<K, CNT>(&xp, &xbp, qwp[0], scp[0], nkg);
        for j in 0..CNT {
            for (half, &vec) in uv[j].iter().enumerate() {
                let dst = mp[j].add(nt * 16 + half * 8);
                match relu2_clamp {
                    None => _mm256_storeu_ps(dst, vec),
                    Some(c) if c <= 0.0 => {
                        let r = _mm256_max_ps(vec, _mm256_setzero_ps());
                        _mm256_storeu_ps(dst, _mm256_mul_ps(r, r));
                    }
                    Some(c) => {
                        let mut tmp = [0.0f32; 8];
                        _mm256_storeu_ps(tmp.as_mut_ptr(), vec);
                        for v in &mut tmp {
                            *v = crate::simd_util::clamped_relu2_scalar(*v, c);
                        }
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, 8);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn dn_avx512bf16<K: QuantKernel, const CNT: usize>(
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: &mut DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::_mm512_set1_ps;
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| m.bias[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(out.route_weights[j]));
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    with_packed_rows_bf16::<K, CNT>(m.rows, r.k, |mp| {
        for nt in r.begin..r.end {
            let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
            let yv = K::gemv_ntiles_avx512bf16::<1, CNT>(mp, &mbp, qwp, scp, nkg);
            for j in 0..CNT {
                let dst = out
                    .y
                    .as_mut_ptr()
                    .add(out.token_indices[j] * out.hidden + nt * 16);
                store_dn_avx512(dst, yv[0][j], rws[j], CNT > 1 || out.acc);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn gu_avx512<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if CNT == 1 && K::AVX512_M1_UNROLL == 4 {
        while nt + 1 < r.end {
            let (qwp, scp) = w.n_ptrs::<4>(2 * nt, qs, ss);
            let o = K::gemv_ntiles_avx512::<4, CNT>(&xp, &xbp, qwp, scp, nkg);
            _mm512_storeu_ps(mp[0].add(nt * 16), swiglu_f16round_avx512(o[0][0], o[1][0]));
            _mm512_storeu_ps(
                mp[0].add((nt + 1) * 16),
                swiglu_f16round_avx512(o[2][0], o[3][0]),
            );
            nt += 2;
        }
    }
    while nt < r.end {
        let (qwp, scp) = w.n_ptrs::<2>(2 * nt, qs, ss);
        let o = K::gemv_ntiles_avx512::<2, CNT>(&xp, &xbp, qwp, scp, nkg);
        for j in 0..CNT {
            _mm512_storeu_ps(mp[j].add(nt * 16), swiglu_f16round_avx512(o[0][j], o[1][j]));
        }
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn store_dn_avx512(
    dst: *mut f32,
    out_v: core::arch::x86_64::__m512,
    rw_v: core::arch::x86_64::__m512,
    acc: bool,
) {
    use core::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_storeu_ps};
    let v = if acc {
        _mm512_fmadd_ps(out_v, rw_v, _mm512_loadu_ps(dst))
    } else {
        _mm512_mul_ps(out_v, rw_v)
    };
    _mm512_storeu_ps(dst, v);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dn_avx512<K: QuantKernel, const CNT: usize>(
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: &mut DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::_mm512_set1_ps;
    let mp: [*const f32; CNT] = std::array::from_fn(|j| m.rows[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| m.bias[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(out.route_weights[j]));
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if CNT == 1 && K::AVX512_M1_UNROLL == 4 {
        let base_p = out.y.as_mut_ptr().add(out.token_indices[0] * out.hidden);
        while nt + 3 < r.end {
            let (qwp, scp) = w.n_ptrs::<4>(nt, qs, ss);
            let yv = K::gemv_ntiles_avx512::<4, CNT>(&mp, &mbp, qwp, scp, nkg);
            for (t, out_t) in yv.iter().enumerate() {
                store_dn_avx512(base_p.add((nt + t) * 16), out_t[0], rws[0], out.acc);
            }
            nt += 4;
        }
    } else if CNT > 1 && K::AVX512_BATCH_DN_UNROLL == 2 {
        while nt + 1 < r.end {
            let (qwp, scp) = w.n_ptrs::<2>(nt, qs, ss);
            let yv = K::gemv_ntiles_avx512::<2, CNT>(&mp, &mbp, qwp, scp, nkg);
            for j in 0..CNT {
                let dst0 = out
                    .y
                    .as_mut_ptr()
                    .add(out.token_indices[j] * out.hidden + nt * 16);
                store_dn_avx512(dst0, yv[0][j], rws[j], true);
                store_dn_avx512(dst0.add(16), yv[1][j], rws[j], true);
            }
            nt += 2;
        }
    }
    while nt < r.end {
        let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
        let yv = K::gemv_ntiles_avx512::<1, CNT>(&mp, &mbp, qwp, scp, nkg);
        for j in 0..CNT {
            let dst = out
                .y
                .as_mut_ptr()
                .add(out.token_indices[j] * out.hidden + nt * 16);
            store_dn_avx512(dst, yv[0][j], rws[j], CNT > 1 || out.acc);
        }
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
pub(crate) unsafe fn accum_half_pair_kg_avx2<K: QuantKernel, const CHUNK: usize>(
    x_ptrs: &[*const f32],
    xb_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_set1_ps, _mm_loadu_si128,
    };
    let x_grp: [*const f32; CHUNK] = std::array::from_fn(|j| x_ptrs[j].add(kg * K::GRP));
    let xb_vals: [f32; CHUNK] = std::array::from_fn(|j| *xb_ptrs[j].add(kg));
    for half in 0..2 {
        let s = K::accum_half_kg_avx2::<CHUNK>(&x_grp, &xb_vals, qw_grp.add(half * 8));
        let d = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(half * 8).cast::<__m128i>()));
        if K::ASYM_SCALE_MIN {
            let m = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(16 + half * 8).cast::<__m128i>()));
            for j in 0..CHUNK {
                let x_sum = _mm256_set1_ps(xb_vals[j]);
                totals[j][half] =
                    _mm256_fmadd_ps(x_sum, m, _mm256_fmadd_ps(s[j], d, totals[j][half]));
            }
        } else {
            for j in 0..CHUNK {
                totals[j][half] = _mm256_fmadd_ps(s[j], d, totals[j][half]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn gemv_tile_avx2<K: QuantKernel, const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    xb_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [[core::arch::x86_64::__m256; 2]; CNT] {
    use core::arch::x86_64::_mm256_setzero_ps;
    let mut totals = [[_mm256_setzero_ps(); 2]; CNT];
    for kg in 0..num_kg {
        let (qg, sg) = (
            qw_tile.add(kg * K::U32_PER_GRP),
            sc_tile.add(kg * K::SC_U16_PER_GRP),
        );
        if kg + 1 < num_kg {
            K::prefetch_next_kg_avx2(qg);
        }
        macro_rules! run_sub {
            ($c:literal, $r:expr) => {
                K::accum_chunk_kg_avx2::<$c>(&x_ptrs[$r], &xb_ptrs[$r], kg, qg, sg, &mut totals[$r])
            };
        }
        match CNT {
            1 => run_sub!(1, ..),
            2 => run_sub!(2, ..),
            3 => run_sub!(3, ..),
            4 => run_sub!(4, ..),
            5 => {
                run_sub!(3, 0..3);
                run_sub!(2, 3..5);
            }
            6 => {
                run_sub!(4, 0..4);
                run_sub!(2, 4..6);
            }
            7 => {
                run_sub!(4, 0..4);
                run_sub!(3, 4..7);
            }
            8 => {
                run_sub!(4, 0..4);
                run_sub!(4, 4..8);
            }
            _ => {}
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gu_avx2<K: QuantKernel, const CNT: usize>(
    x: &[&[f32]],
    xb: &[&[f32]],
    w: TileWeights<'_>,
    mid: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx2;
    use core::arch::x86_64::_mm256_storeu_ps;
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid[j].as_mut_ptr());
    for nt in r.begin..r.end {
        let (qwp, scp) = w.n_ptrs::<2>(2 * nt, qs, ss);
        let gv = gemv_tile_avx2::<K, CNT>(&xp, &xbp, qwp[0], scp[0], nkg);
        let uv = gemv_tile_avx2::<K, CNT>(&xp, &xbp, qwp[1], scp[1], nkg);
        for j in 0..CNT {
            _mm256_storeu_ps(mp[j].add(nt * 16), swiglu_f16round_avx2(gv[j][0], uv[j][0]));
            _mm256_storeu_ps(
                mp[j].add(nt * 16 + 8),
                swiglu_f16round_avx2(gv[j][1], uv[j][1]),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dn_avx2<K: QuantKernel, const CNT: usize>(
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: &mut DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let (nkg, qs, ss) = tile_strides::<K>(r.k);
    let mp: [*const f32; CNT] = std::array::from_fn(|j| m.rows[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| m.bias[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm256_set1_ps(out.route_weights[j]));
    let accum = CNT > 1 || out.acc;
    for nt in r.begin..r.end {
        let (qwp, scp) = w.n_ptrs::<1>(nt, qs, ss);
        let yv = gemv_tile_avx2::<K, CNT>(&mp, &mbp, qwp[0], scp[0], nkg);
        for j in 0..CNT {
            let base = out
                .y
                .as_mut_ptr()
                .add(out.token_indices[j] * out.hidden + nt * 16);
            for (half, &out_v) in yv[j].iter().enumerate() {
                let dst = base.add(half * 8);
                let v = if accum {
                    _mm256_fmadd_ps(out_v, rws[j], _mm256_loadu_ps(dst))
                } else {
                    _mm256_mul_ps(out_v, rws[j])
                };
                _mm256_storeu_ps(dst, v);
            }
        }
    }
}

// ================================================================================================
// Unified Zero-Cost FP4 `TileDotKernel` Framework (`MXFP4_G32` + `NVFP4_G16`)
// ================================================================================================

pub(crate) const FP4_K_BLK: usize = 64;
pub(crate) const FP4_TILE_N: usize = 16;
pub(crate) const FP4_U32_PER_KBLK: usize = 128;

/// Zero-cost per-format tiled micro-kernel plugged into shared outer tiling, `SpinPool` scheduling,
/// and SwiGLU / Clamped ReLU² activations (`MXFP4_G32`, `NVFP4_G16`, and `K_BLK=256` low-bit GGUF).
#[expect(
    clippy::inline_always,
    reason = "zero-cost TileDotKernel hot-loop monomorphization"
)]
pub(crate) trait TileDotKernel: Sized {
    const K_BLK: usize = FP4_K_BLK;
    const U32_PER_KBLK: usize = FP4_U32_PER_KBLK;
    const GROUPS_PER_KBLK: usize;
    const SUBS_PER_GRP: usize;
    const SC_PER_KBLK: usize = Self::GROUPS_PER_KBLK * FP4_TILE_N;
    const SC_BYTES_PER_KBLK: usize = Self::SC_PER_KBLK;
    const HAS_GLOBAL_SCALE: bool;
    const SUPPORTS_VBMI_BF16: bool = false;
    const CUSTOM_KBLK: bool = false;

    fn decode_scale_scalar(raw: u8) -> f32;

    #[inline(always)]
    fn dot_group_scalar(x: &[f32], qw: &[u32], sc: &[u8], out: &mut [f32; 16]) {
        let mut acc = [0.0f32; 16];
        for sub in 0..Self::SUBS_PER_GRP {
            accum_e2m1_sub_scalar(&x[sub * 8..], &qw[sub * 16..sub * 16 + 16], &mut acc);
        }
        for n in 0..16 {
            out[n] += acc[n] * Self::decode_scale_scalar(sc[n]);
        }
    }

    #[inline(always)]
    fn dot_kblk_scalar(x: &[f32], qw: &[u32], sc: &[u8], out: &mut [f32; 16]) {
        let (kg, ug) = (Self::SUBS_PER_GRP * 8, Self::SUBS_PER_GRP * 16);
        for g in 0..Self::GROUPS_PER_KBLK {
            Self::dot_group_scalar(&x[g * kg..], &qw[g * ug..], &sc[g * 16..], out);
        }
    }

    #[cfg(target_arch = "x86_64")]
    type Avx512ScaleState: Copy;
    #[cfg(target_arch = "x86_64")]
    unsafe fn init_avx512_scale_state() -> Self::Avx512ScaleState;
    #[cfg(target_arch = "x86_64")]
    unsafe fn decode_scale_16_avx512(
        sc_ptr: *const u8,
        state: &Self::Avx512ScaleState,
    ) -> core::arch::x86_64::__m512;

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_kblk_avx512<const CNT: usize>(
        _xp: &[*const f32; CNT],
        _k_off: usize,
        _qw_blk: *const u32,
        _sc_blk: *const u8,
        _totals: &mut [core::arch::x86_64::__m512; CNT],
    ) {
        unreachable!("TileDotKernel::CUSTOM_KBLK is false")
    }

    #[cfg(target_arch = "x86_64")]
    type VbmiScaleState: Copy;
    #[cfg(target_arch = "x86_64")]
    unsafe fn init_vbmi_scale_state() -> Self::VbmiScaleState;
    #[cfg(target_arch = "x86_64")]
    unsafe fn dot_kblk_avx512bf16_vbmi<const CNT: usize>(
        state: &Self::VbmiScaleState,
        lut_bf16: core::arch::x86_64::__m512i,
        xp: &[*const u32; CNT],
        pair_off: usize,
        qw_blk: *const u32,
        sc_blk: *const u8,
        totals: &mut [core::arch::x86_64::__m512; CNT],
    );

    #[cfg(target_arch = "x86_64")]
    type Avx2ScaleState: Copy;
    #[cfg(target_arch = "x86_64")]
    unsafe fn init_avx2_scale_state() -> Self::Avx2ScaleState;
    #[cfg(target_arch = "x86_64")]
    unsafe fn decode_scale_8_avx2(
        sc_ptr: *const u8,
        state: &Self::Avx2ScaleState,
    ) -> core::arch::x86_64::__m256;

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_kblk_avx2<const CNT: usize>(
        _xp: &[*const f32; CNT],
        _k_off: usize,
        _qw_blk: *const u32,
        _sc_blk: *const u8,
        _tot_lo: &mut [core::arch::x86_64::__m256; CNT],
        _tot_hi: &mut [core::arch::x86_64::__m256; CNT],
    ) {
        unreachable!("TileDotKernel::CUSTOM_KBLK is false")
    }
}

/// Borrowed FP4 tile input activations (`F32` or pre-packed stride-4 `Bf16Pairs`).
#[derive(Clone, Copy)]
pub(crate) enum Fp4TileInput<'a> {
    F32(&'a [f32]),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(&'a [u32]),
}

#[derive(Clone, Copy)]
enum Fp4PhaseOut {
    F32(SyncMutPtr<f32>),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(SyncMutPtr<u32>),
}

/// Borrowed FP4 tile weights + global scale + k-block count for [`dispatch_fp4_tile`].
#[derive(Clone, Copy)]
pub(crate) struct Fp4TileW<'a> {
    pub(crate) qw: &'a [u32],
    pub(crate) sc: &'a [u8],
    pub(crate) gs: f32,
    pub(crate) nk: usize,
}

/// Inter-phase activation applied by [`eval_fp4_moe`].
#[derive(Clone, Copy)]
pub(crate) enum Fp4Activation {
    ClampedRelu2 { clamp_scale: f32 },
    SwiGlu { gate_cap: f32, up_cap: f32 },
}

/// Borrowed expert weights and routing metadata for one active FP4 expert group.
#[derive(Clone, Copy)]
pub(crate) struct Fp4ExpertSlice<'a> {
    pub(crate) p1_qw: &'a [u32],
    pub(crate) p1_sc: &'a [u8],
    pub(crate) p1_s2: f32,
    pub(crate) p1_up_s2: f32,
    pub(crate) p2_qw: &'a [u32],
    pub(crate) p2_sc: &'a [u8],
    pub(crate) p2_s2: f32,
    pub(crate) token_indices: &'a [usize],
    pub(crate) route_weights: &'a [f32],
}

/// Packs FP16 activations into BF16 stride-4 pairs (on `Avx512Bf16`) or F32 scratch.
pub(crate) fn pack_fp4_input(sc: &mut ScratchBuffers, isa: CpuIsa, x_f16: &[u16], len: usize) {
    #[cfg(target_arch = "x86_64")]
    if isa == CpuIsa::Avx512Bf16 {
        let pairs = len / 2;
        ensure_zeroed(&mut sc.x_bf16_pairs, pairs);
        // SAFETY: `isa == Avx512Bf16` after `clamp_to_supported()`, `len % 64 == 0`.
        unsafe {
            pack_bf16_pairs_from_f16_avx512bf16(
                &x_f16[..len],
                &mut sc.x_bf16_pairs[..pairs],
                &BF16_PERM_STRIDE4,
            );
        }
        return;
    }
    let _ = isa;
    ensure_zeroed(&mut sc.x_f32, len);
    for (dst, &bits) in sc.x_f32[..len].iter_mut().zip(&x_f16[..len]) {
        *dst = f16_bits_to_f32(bits);
    }
}

/// Returns an immutable [`Fp4TileInput`] view of scratch populated by [`pack_fp4_input`].
pub(crate) fn fp4_input_view(sc: &ScratchBuffers, isa: CpuIsa, len: usize) -> Fp4TileInput<'_> {
    #[cfg(target_arch = "x86_64")]
    if isa == CpuIsa::Avx512Bf16 {
        return Fp4TileInput::Bf16Pairs(&sc.x_bf16_pairs[..len / 2]);
    }
    let _ = isa;
    Fp4TileInput::F32(&sc.x_f32[..len])
}

#[inline]
fn fp4_gemv_tile_scalar<K: TileDotKernel>(x: &[f32], w: Fp4TileW<'_>) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for kb in 0..w.nk {
        K::dot_kblk_scalar(
            &x[kb * K::K_BLK..],
            &w.qw[kb * K::U32_PER_KBLK..],
            &w.sc[kb * K::SC_BYTES_PER_KBLK..],
            &mut out,
        );
    }
    if K::HAS_GLOBAL_SCALE {
        for v in &mut out {
            *v *= w.gs;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_fp4_avx512<K: TileDotKernel, const CNT: usize>(
    totals: &[core::arch::x86_64::__m512; CNT],
    gs: f32,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{_mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps};
    let (mut out, gs_v) = ([[0.0f32; 16]; CNT], _mm512_set1_ps(gs));
    for j in 0..CNT {
        let v = if K::HAS_GLOBAL_SCALE {
            _mm512_mul_ps(totals[j], gs_v)
        } else {
            totals[j]
        };
        _mm512_storeu_ps(out[j].as_mut_ptr(), v);
    }
    out
}

#[cfg(target_arch = "x86_64")]
macro_rules! fp4_avx512_kblk_body {
    ($w:expr, $totals:ident, |$kb:ident, $qb:ident, $sb:ident| $body:block) => {{
        let mut $totals = [core::arch::x86_64::_mm512_setzero_ps(); CNT];
        for $kb in 0..$w.nk {
            let ($qb, $sb) = (
                $w.qw.as_ptr().add($kb * K::U32_PER_KBLK),
                $w.sc.as_ptr().add($kb * K::SC_BYTES_PER_KBLK),
            );
            prefetch_fp4_next_kblk($qb, $sb, $kb, $w.nk, K::U32_PER_KBLK, K::SC_BYTES_PER_KBLK);
            $body
        }
        store_fp4_avx512::<K, CNT>(&$totals, $w.gs)
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
unsafe fn fp4_gemv_tile_avx512<K: TileDotKernel, const CNT: usize>(
    xp: &[*const f32; CNT],
    w: Fp4TileW<'_>,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_set1_epi32, _mm512_setzero_ps,
    };
    if K::CUSTOM_KBLK {
        return fp4_avx512_kblk_body!(w, totals, |kb, qb, sb| {
            K::dot_kblk_avx512(xp, kb * K::K_BLK, qb, sb, &mut totals);
        });
    }
    let (lut, m0f, st) = (
        _mm512_loadu_ps(E2M1_LUT.as_ptr()),
        _mm512_set1_epi32(0x0F),
        K::init_avx512_scale_state(),
    );
    fp4_avx512_kblk_body!(w, totals, |kb, qb, sb| {
        for g in 0..K::GROUPS_PER_KBLK {
            let (mut acc, mut acc1) = ([_mm512_setzero_ps(); CNT], _mm512_setzero_ps());
            for s in 0..K::SUBS_PER_GRP {
                let sub = g * K::SUBS_PER_GRP + s;
                let p = _mm512_loadu_si512(qb.add(sub * 16).cast::<__m512i>());
                accum_e2m1_sub_avx512(p, lut, m0f, xp, kb * 64 + sub * 8, &mut acc, &mut acc1);
            }
            if CNT == 1 {
                acc[0] = _mm512_add_ps(acc[0], acc1);
            }
            let sc_v = K::decode_scale_16_avx512(sb.add(g * 16), &st);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(acc[j], sc_v, totals[j]);
            }
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
unsafe fn fp4_gemv_tile_avx512bf16<K: TileDotKernel, const CNT: usize>(
    xp: &[*const u32; CNT],
    w: Fp4TileW<'_>,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_setzero_ps,
    };
    let (lut, st) = (
        _mm512_loadu_si512(E2M1_BF16_LUT32.as_ptr().cast::<__m512i>()),
        K::init_avx512_scale_state(),
    );
    fp4_avx512_kblk_body!(w, totals, |kb, qb, sb| {
        for g in 0..K::GROUPS_PER_KBLK {
            let (mut a0, mut a1) = ([_mm512_setzero_ps(); CNT], [_mm512_setzero_ps(); CNT]);
            for s in 0..K::SUBS_PER_GRP {
                let sub = g * K::SUBS_PER_GRP + s;
                let p = _mm512_loadu_si512(qb.add(sub * 16).cast::<__m512i>());
                accum_4bit_sub_avx512bf16(p, lut, xp, kb * 32 + sub * 4, &mut a0, &mut a1);
            }
            let sc_v = K::decode_scale_16_avx512(sb.add(g * 16), &st);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(_mm512_add_ps(a0[j], a1[j]), sc_v, totals[j]);
            }
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma")]
#[inline]
unsafe fn fp4_gemv_tile_avx512bf16_vbmi<K: TileDotKernel, const CNT: usize>(
    xp: &[*const u32; CNT],
    w: Fp4TileW<'_>,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{__m512i, _mm512_loadu_si512};
    let (lut, st) = (
        _mm512_loadu_si512(E2M1_BF16_LUT32.as_ptr().cast::<__m512i>()),
        K::init_vbmi_scale_state(),
    );
    fp4_avx512_kblk_body!(w, totals, |kb, qb, sb| {
        K::dot_kblk_avx512bf16_vbmi(&st, lut, xp, kb * 32, qb, sb, &mut totals);
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fp4_gemv_tile_avx2<K: TileDotKernel, const CNT: usize>(
    xp: &[*const f32; CNT],
    w: Fp4TileW<'_>,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm_prefetch,
        _MM_HINT_T0,
    };
    let (lut, m07, m08) = (
        _mm256_loadu_ps(E2M1_LUT.as_ptr()),
        _mm256_set1_epi32(0x07),
        _mm256_set1_epi32(0x08),
    );
    let (st, mut tot_lo, mut tot_hi) = (
        K::init_avx2_scale_state(),
        [_mm256_setzero_ps(); CNT],
        [_mm256_setzero_ps(); CNT],
    );
    for kb in 0..w.nk {
        let (qb, sb) = (
            w.qw.as_ptr().add(kb * K::U32_PER_KBLK),
            w.sc.as_ptr().add(kb * K::SC_BYTES_PER_KBLK),
        );
        if kb + 1 < w.nk {
            _mm_prefetch::<_MM_HINT_T0>(qb.add(K::U32_PER_KBLK).cast::<i8>());
        }
        if K::CUSTOM_KBLK {
            K::dot_kblk_avx2(xp, kb * K::K_BLK, qb, sb, &mut tot_lo, &mut tot_hi);
            continue;
        }
        for g in 0..K::GROUPS_PER_KBLK {
            let (mut acc_lo, mut acc_hi) = ([_mm256_setzero_ps(); CNT], [_mm256_setzero_ps(); CNT]);
            for s in 0..K::SUBS_PER_GRP {
                let sub = g * K::SUBS_PER_GRP + s;
                let plo = _mm256_loadu_si256(qb.add(sub * 16).cast::<__m256i>());
                let phi = _mm256_loadu_si256(qb.add(sub * 16 + 8).cast::<__m256i>());
                accum_e2m1_sub_avx2(
                    plo,
                    phi,
                    lut,
                    m07,
                    m08,
                    xp,
                    kb * 64 + sub * 8,
                    &mut acc_lo,
                    &mut acc_hi,
                );
            }
            let (slo, shi) = (
                K::decode_scale_8_avx2(sb.add(g * 16), &st),
                K::decode_scale_8_avx2(sb.add(g * 16 + 8), &st),
            );
            for j in 0..CNT {
                tot_lo[j] = _mm256_fmadd_ps(acc_lo[j], slo, tot_lo[j]);
                tot_hi[j] = _mm256_fmadd_ps(acc_hi[j], shi, tot_hi[j]);
            }
        }
    }
    let (mut out, gs_v) = ([[0.0f32; 16]; CNT], _mm256_set1_ps(w.gs));
    for j in 0..CNT {
        let (lo, hi) = if K::HAS_GLOBAL_SCALE {
            (
                _mm256_mul_ps(tot_lo[j], gs_v),
                _mm256_mul_ps(tot_hi[j], gs_v),
            )
        } else {
            (tot_lo[j], tot_hi[j])
        };
        _mm256_storeu_ps(out[j].as_mut_ptr(), lo);
        _mm256_storeu_ps(out[j].as_mut_ptr().add(8), hi);
    }
    out
}

/// Evaluates one FP4 16-row tile across `1..=4` tokens along the full ISA fallback chain.
#[inline]
pub(crate) fn dispatch_fp4_tile<K: TileDotKernel>(
    isa: CpuIsa,
    input: Fp4TileInput<'_>,
    offs: &[usize],
    w: Fp4TileW<'_>,
    out: &mut [[f32; 16]],
) {
    let cnt = offs.len();
    debug_assert!((1..=4).contains(&cnt) && out.len() == cnt);
    #[cfg(target_arch = "x86_64")]
    macro_rules! run_simd {
        ($slice:expr, $div:literal, $cond:expr, $f_true:ident, $f_false:ident) => {{
            macro_rules! go {
                ($c:literal) => {{
                    // SAFETY: Caller validated `offs[j] / $div + w.nk * (64 / $div) <= slice.len()` and host ISA.
                    let ptrs = std::array::from_fn(|j| unsafe { $slice.as_ptr().add(offs[j] / $div) });
                    // SAFETY: Host ISA verified via `clamp_to_supported()` (+ `avx512vbmi` when `$cond`).
                    let res = unsafe { if $cond { $f_true::<K, $c>(&ptrs, w) } else { $f_false::<K, $c>(&ptrs, w) } };
                    out[..$c].copy_from_slice(&res);
                    return;
                }};
            }
            match cnt { 1 => go!(1), 2 => go!(2), 3 => go!(3), 4 => go!(4), _ => return }
        }};
    }
    #[cfg(target_arch = "x86_64")]
    if let Fp4TileInput::Bf16Pairs(xp) = input {
        let vbmi = K::SUPPORTS_VBMI_BF16 && CpuIsa::supports_avx512_vbmi();
        run_simd!(
            xp,
            2,
            vbmi,
            fp4_gemv_tile_avx512bf16_vbmi,
            fp4_gemv_tile_avx512bf16
        );
    }
    let Fp4TileInput::F32(xf) = input else {
        unreachable!("Bf16Pairs handled on x86_64 above");
    };
    #[cfg(target_arch = "x86_64")]
    if isa != CpuIsa::Scalar {
        run_simd!(
            xf,
            1,
            isa == CpuIsa::Avx2,
            fp4_gemv_tile_avx2,
            fp4_gemv_tile_avx512
        );
    }
    let _ = isa;
    for j in 0..cnt {
        out[j] = fp4_gemv_tile_scalar::<K>(&xf[offs[j]..], w);
    }
}

#[inline]
fn store_fp4_mid_tile(out: Fp4PhaseOut, slot: usize, inter: usize, tile: usize, act: &[f32; 16]) {
    match out {
        Fp4PhaseOut::F32(dst) => {
            // SAFETY: `(slot, tile)` owns a strictly unique 16-float slice across Phase-1 tasks.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    act.as_ptr(),
                    dst.ptr().add(slot * inter + tile * 16),
                    16,
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        Fp4PhaseOut::Bf16Pairs(dst) => {
            // SAFETY: Host verified `Avx512Bf16` and `(slot, tile)` owns 8 unique `u32` pairs.
            unsafe {
                store_16_f32_as_bf16_stride4_pairs(
                    act,
                    dst.ptr().add(slot * (inter / 2) + tile * 8),
                );
            }
        }
    }
}

fn prepare_fp4_mid_out(sc: &mut ScratchBuffers, isa: CpuIsa, mid_elems: usize) -> Fp4PhaseOut {
    #[cfg(target_arch = "x86_64")]
    if isa == CpuIsa::Avx512Bf16 {
        ensure_zeroed(&mut sc.mid_bf16_pairs, mid_elems / 2);
        return Fp4PhaseOut::Bf16Pairs(SyncMutPtr::new(sc.mid_bf16_pairs.as_mut_ptr()));
    }
    let _ = isa;
    ensure_zeroed(&mut sc.mid_f32, mid_elems);
    Fp4PhaseOut::F32(SyncMutPtr::new(sc.mid_f32.as_mut_ptr()))
}

fn fp4_mid_view(sc: &ScratchBuffers, isa: CpuIsa, mid_elems: usize) -> Fp4TileInput<'_> {
    #[cfg(target_arch = "x86_64")]
    if isa == CpuIsa::Avx512Bf16 {
        return Fp4TileInput::Bf16Pairs(&sc.mid_bf16_pairs[..mid_elems / 2]);
    }
    let _ = isa;
    Fp4TileInput::F32(&sc.mid_f32[..mid_elems])
}

/// Shared `SpinPool` 4-token-chunked FP4 tile scheduler used by both Phase-1 and Phase-2.
fn run_fp4_pool_tasks<'a>(
    pool: &mut SpinPool,
    tiles: usize,
    active: &[usize],
    slots: &[usize],
    get_group: &(impl Fn(usize) -> Fp4ExpertSlice<'a> + Sync),
    body: impl Fn(usize, usize, Fp4ExpertSlice<'a>, usize, usize, usize) + Sync,
) {
    let tasks = active.len() * tiles;
    pool.run(|tid, nt| {
        for task_id in (tasks * tid) / nt..(tasks * (tid + 1)) / nt {
            let (ag, tile) = (task_id / tiles, task_id % tiles);
            let (g, sb, mut i) = (get_group(active[ag]), slots[ag], 0usize);
            while i < g.token_indices.len() {
                let cnt = (g.token_indices.len() - i).min(4);
                body(tid, tile, g, sb, i, cnt);
                i += cnt;
            }
        }
    });
}

#[inline]
fn fp4_tile_slice<'a, K: TileDotKernel>(
    qw: &'a [u32],
    sb: &'a [u8],
    tile: usize,
    nk: usize,
    gs: f32,
) -> Fp4TileW<'a> {
    let (qs, ss) = (nk * FP4_U32_PER_KBLK, nk * K::SC_PER_KBLK);
    Fp4TileW {
        qw: &qw[tile * qs..(tile + 1) * qs],
        sc: &sb[tile * ss..(tile + 1) * ss],
        gs,
        nk,
    }
}

fn eval_fp4_p1_chunk<K: TileDotKernel>(
    isa: CpuIsa,
    in_s: Fp4TileInput<'_>,
    mid_out: Fp4PhaseOut,
    act: Fp4Activation,
    (hidden, inter, p1_kb): (usize, usize, usize),
    (tile, g, sb, i, cnt): (usize, Fp4ExpertSlice<'_>, usize, usize, usize),
) {
    let offs: [usize; 4] = std::array::from_fn(|j| {
        if j < cnt {
            g.token_indices[i + j] * hidden
        } else {
            0
        }
    });
    let (mut r0, mut r1) = ([[0.0f32; 16]; 4], [[0.0f32; 16]; 4]);
    match act {
        Fp4Activation::ClampedRelu2 { clamp_scale } => {
            let tw = fp4_tile_slice::<K>(g.p1_qw, g.p1_sc, tile, p1_kb, g.p1_s2);
            dispatch_fp4_tile::<K>(isa, in_s, &offs[..cnt], tw, &mut r0[..cnt]);
            for (j, row) in r0.iter().enumerate().take(cnt) {
                let v = std::array::from_fn(|l| clamped_relu2_scalar(row[l], clamp_scale));
                store_fp4_mid_tile(mid_out, sb + i + j, inter, tile, &v);
            }
        }
        Fp4Activation::SwiGlu { gate_cap, up_cap } => {
            let gw = fp4_tile_slice::<K>(g.p1_qw, g.p1_sc, 2 * tile, p1_kb, g.p1_s2);
            let uw = fp4_tile_slice::<K>(g.p1_qw, g.p1_sc, 2 * tile + 1, p1_kb, g.p1_up_s2);
            dispatch_fp4_tile::<K>(isa, in_s, &offs[..cnt], gw, &mut r0[..cnt]);
            dispatch_fp4_tile::<K>(isa, in_s, &offs[..cnt], uw, &mut r1[..cnt]);
            for j in 0..cnt {
                let v = std::array::from_fn(|l| {
                    swiglu_softcap_f16_scalar(r0[j][l], r1[j][l], gate_cap, up_cap)
                });
                store_fp4_mid_tile(mid_out, sb + i + j, inter, tile, &v);
            }
        }
    }
}

/// Shared two-phase tiled MoE execution skeleton (`SpinPool` + BF16/F32 scratch + TLS reduction)
/// unified across `MXFP4_G32` (Clamped ReLU²) and `NVFP4_G16` (SwiGLU).
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation unified tiled MoE orchestrator"
)]
pub(crate) fn eval_tiled_moe<'a, K: TileDotKernel>(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    x_f16: &[u16],
    (num_tokens, hidden, inter): (usize, usize, usize),
    act: Fp4Activation,
    total_slots: usize,
    get_group: impl Fn(usize) -> Fp4ExpertSlice<'a> + Sync,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let (tot, _guard, isa, nt) = (
        num_tokens * hidden,
        InferenceActiveGuard::acquire(),
        isa.clamp_to_supported(),
        pool.num_threads(),
    );
    let (p1_kb, p1_tiles, p2_kb, p2_tiles) = (
        hidden / FP4_K_BLK,
        inter / FP4_TILE_N,
        inter / FP4_K_BLK,
        hidden / FP4_TILE_N,
    );
    run_and_reduce_fp4_tls(
        sc,
        nt,
        total_slots,
        inter,
        tot,
        |sc, mid_elems| {
            let tls_y = SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr());
            pack_fp4_input(sc, isa, x_f16, tot);
            let mid_out = prepare_fp4_mid_out(sc, isa, mid_elems);
            let (in_s, mid_s) = (
                fp4_input_view(sc, isa, tot),
                fp4_mid_view(sc, isa, mid_elems),
            );
            run_fp4_pool_tasks(
                pool,
                p1_tiles,
                &sc.active_groups,
                &sc.group_slot_off,
                &get_group,
                |_, tile, g, sb, i, cnt| {
                    eval_fp4_p1_chunk::<K>(
                        isa,
                        in_s,
                        mid_out,
                        act,
                        (hidden, inter, p1_kb),
                        (tile, g, sb, i, cnt),
                    );
                },
            );
            run_fp4_pool_tasks(
                pool,
                p2_tiles,
                &sc.active_groups,
                &sc.group_slot_off,
                &get_group,
                |tid, tile, g, sb, i, cnt| {
                    let offs: [usize; 4] = std::array::from_fn(|j| (sb + i + j) * inter);
                    let mut rows = [[0.0f32; 16]; 4];
                    let tw = fp4_tile_slice::<K>(g.p2_qw, g.p2_sc, tile, p2_kb, g.p2_s2);
                    dispatch_fp4_tile::<K>(isa, mid_s, &offs[..cnt], tw, &mut rows[..cnt]);
                    // SAFETY: `tid` exclusively owns `tls_y[tid * tot..+tot]`.
                    unsafe {
                        accum_tls_tile_rows(
                            tls_y,
                            (tid, tot, hidden, tile),
                            &g.token_indices[i..i + cnt],
                            &g.route_weights[i..i + cnt],
                            &rows[..cnt],
                        );
                    }
                },
            );
        },
        |acc| convert_f32_to_f16(acc, &mut y_out_f16[..tot]),
    )
}

/// Weighted accumulation of up to 4 decoded 16-lane output tile rows into worker `tid`'s TLS slab.
///
/// # Safety
/// Caller must ensure `tid` exclusively owns `tls_y[tid * tot..(tid + 1) * tot]` and every
/// `token_indices[j] * hidden + tile * 16 + 15 < tot`.
#[inline]
pub(super) unsafe fn accum_tls_tile_rows(
    tls_y: SyncMutPtr<f32>,
    (tid, tot, hidden, tile): (usize, usize, usize, usize),
    toks: &[usize],
    wts: &[f32],
    rows: &[[f32; 16]],
) {
    for (j, row) in rows.iter().enumerate() {
        let (tok, wt) = (toks[j], wts[j]);
        let dst = tid * tot + tok * hidden + tile * 16;
        for (lane, &val) in row.iter().enumerate() {
            // SAFETY: guaranteed by caller's exclusive TLS slab ownership contract.
            unsafe {
                *tls_y.ptr().add(dst + lane) += val * wt;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn assert_batch_len_1_and_9_parity<K: QuantKernel>(qw_fill: u32, bias_scale: f32) {
    let (dim, tiles) = (K::GRP, K::GRP / 16);
    let r = TileRange {
        begin: 0,
        end: tiles,
        k: dim,
    };
    let (qs, ss) = (K::qw_tile_stride(dim), K::sc_tile_stride(dim));
    let (gu_qw, gu_sc) = (
        vec![qw_fill; 2 * tiles * qs],
        vec![0x3C00u16; 2 * tiles * ss],
    );
    let (dn_qw, dn_sc) = (vec![qw_fill; tiles * qs], vec![0x3C00u16; tiles * ss]);
    let (gu_w, dn_w) = (
        TileWeights {
            qw: &gu_qw,
            sc: &gu_sc,
        },
        TileWeights {
            qw: &dn_qw,
            sc: &dn_sc,
        },
    );
    let (x_row, xb_row) = (vec![0.25f32; dim], [bias_scale * 0.25 * (dim as f32)]);
    let run_gu = |isa, n: usize| {
        let (xs, xbs) = (vec![&x_row[..]; n], vec![&xb_row[..]; n]);
        let mut out = vec![0.0f32; n * dim];
        let mut slices: Vec<&mut [f32]> = out.chunks_exact_mut(dim).collect();
        eval_gu_batch_slices::<K>(isa, &xs, &xbs, gu_w, &mut slices, r);
        out
    };
    let m1_ref = run_gu(CpuIsa::Scalar, 1);
    let mb1 = [bias_scale * m1_ref.iter().sum::<f32>()];
    let run_dn = |isa, n: usize| {
        let (ms, mbs, toks, wts) = (
            vec![&m1_ref[..]; n],
            vec![&mb1[..]; n],
            (0..n).collect::<Vec<_>>(),
            vec![0.5f32; n],
        );
        let mut out = vec![0.0f32; n * dim];
        let mut dn = DownAccum {
            token_indices: &toks,
            route_weights: &wts,
            y: &mut out,
            hidden: dim,
            acc: true,
        };
        eval_dn_batch::<K>(
            isa,
            BatchX {
                rows: &ms,
                bias: &mbs,
            },
            dn_w,
            &mut dn,
            r,
        );
        out
    };
    let check = |n: usize, isas: &[(CpuIsa, f32, f32)]| {
        let (s, e, mg, dy) = (
            (n - 1) * dim,
            n * dim - 1,
            run_gu(CpuIsa::Scalar, n),
            run_dn(CpuIsa::Scalar, n),
        );
        assert!(mg[0].abs() > 1e-3 && dy[0].abs() > 1e-3);
        for &(isa, tg, td) in isas {
            let (g, d) = (run_gu(isa, n), run_dn(isa, n));
            assert!((g[s] - mg[s]).abs() < tg && (g[e] - mg[e]).abs() < tg);
            assert!((d[s] - dy[s]).abs() < td && (d[e] - dy[e]).abs() < td);
        }
    };
    check(
        1,
        &[
            (CpuIsa::Avx512, 1e-3, 1e-2),
            (CpuIsa::Avx512Bf16, 5e-2, 1e-1),
        ],
    );
    check(
        9,
        &[
            (CpuIsa::Avx512, 1e-3, 1e-2),
            (CpuIsa::Avx512Bf16, 5e-2, 1e-1),
            (CpuIsa::Avx2, 1e-3, 1e-2),
        ],
    );
}
