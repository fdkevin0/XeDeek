//! Shared generic tile, batch, SwiGLU, and ISA-dispatch skeletons for quantized CPU MoE kernels.
//!
//! Parameterized over format-specific [`QuantKernel`] micro-kernels (`W3A16_G64`, `W4A16_G128`)
//! while preserving isolated `#[target_feature]` and `#[inline(never)]` boundaries so hot
//! AVX-512 and AVX2 inner loops maintain zero ZMM/YMM register spills.

use xedeek_core::quant::f16_bits_to_f32;

use crate::q8_avx512::Q8G128Kernel;
use crate::simd_util::swiglu_f16_round_scalar;
use crate::types::{CpuMoeIsa, MoeWeightFormat};
use crate::w3a16_avx512::W3A16Kernel;
use crate::w4a16_avx512::{W4A16G128Kernel, W4A16G32AsymKernel};

/// Quantized tile-major weights and FP16 scales for one projection matrix.
#[derive(Clone, Copy)]
pub(crate) struct TileWeights<'a> {
    pub(crate) qw: &'a [u32],
    pub(crate) sc: &'a [u16],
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

/// Decode and verification share a reduction tree. Prompt evaluation keeps
/// the historical grouping so cache contents and greedy baselines remain stable.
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
    /// `u16` (`f16`) scale elements per `(n_tile, k_group)` (`16` for symmetric, `32` for `W4A16G32Asym`).
    const SC_U16_PER_GRP: usize = 16;
    /// True when each group stores separate `(d[16], m[16])` FP16 scale/min pairs (`W4A16G32Asym`).
    const ASYM_SCALE_MIN: bool = false;
    /// M=1 AVX-512 tile unroll width (`4` for W3A16 4-tile LUT reuse, `1` for W4A16).
    const AVX512_M1_UNROLL: usize;
    /// Batched `down_proj` AVX-512 tile unroll width (`2` for W3A16, `1` for W4A16).
    const AVX512_BATCH_DN_UNROLL: usize;
    /// BF16 pair packing permutation matching this kernel's `vpermw` nibble pairing.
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

    /// Accumulates raw integer-weight dot products for one `(n_tile, k_group)` into `acc`.
    fn accum_kg_scalar(x_grp: &[f32], qw_grp: &[u32], acc: &mut [f32; 16]);

    fn gemv_tile_scalar(
        x_f32: &[f32],
        x_bias: &[f32],
        qw_tile: &[u32],
        sc_tile: &[u16],
        num_kg: usize,
    ) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for kg in 0..num_kg {
            let qw_grp = &qw_tile[kg * Self::U32_PER_GRP..];
            let sc_grp = &sc_tile[kg * Self::SC_U16_PER_GRP..];
            let x_grp = &x_f32[kg * Self::GRP..];
            let mut acc = if Self::ASYM_SCALE_MIN {
                [0.0f32; 16]
            } else {
                [x_bias[kg]; 16]
            };
            Self::accum_kg_scalar(x_grp, qw_grp, &mut acc);
            if Self::ASYM_SCALE_MIN {
                let x_sum = x_bias[kg];
                for n_in in 0..16 {
                    let d = f16_bits_to_f32(sc_grp[n_in]);
                    let m = f16_bits_to_f32(sc_grp[16 + n_in]);
                    out[n_in] += acc[n_in].mul_add(d, x_sum * m);
                }
            } else {
                for n_in in 0..16 {
                    out[n_in] += acc[n_in] * f16_bits_to_f32(sc_grp[n_in]);
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N];

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_avx512bf16<const N: usize, const CNT: usize>(
        x_pair_ptrs: &[*const u32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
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
        x_bias_ptrs: &[*const f32],
        kg: usize,
        qw_grp: *const u32,
        sc_grp: *const u16,
        totals: &mut [[core::arch::x86_64::__m256; 2]],
    ) {
        accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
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
            Projection::Decode(MoeWeightFormat::Nvfp4G16)
            | Projection::Prefill(MoeWeightFormat::Nvfp4G16) => {
                unreachable!("Nvfp4G16 uses dedicated u8-scale nvfp4_avx512 backend")
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch {
    ($len:expr, $fn:ident, $k:ty, $($arg:expr),+) => {
        match $len {
            1 => $fn::<$k, 1>($($arg),+),
            2 => $fn::<$k, 2>($($arg),+),
            3 => $fn::<$k, 3>($($arg),+),
            4 => $fn::<$k, 4>($($arg),+),
            5 => $fn::<$k, 5>($($arg),+),
            6 => $fn::<$k, 6>($($arg),+),
            7 => $fn::<$k, 7>($($arg),+),
            8 => $fn::<$k, 8>($($arg),+),
            _ => {}
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch_4 {
    ($len:expr, $fn:ident, $k:ty, $($arg:expr),+) => {
        match $len {
            1 => $fn::<$k, 1>($($arg),+),
            2 => $fn::<$k, 2>($($arg),+),
            3 => $fn::<$k, 3>($($arg),+),
            4 => $fn::<$k, 4>($($arg),+),
            _ => {}
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_isa_chunks {
    ($isa:expr, $len:expr, $avx512bf16:ident, $avx512:ident, $avx2:ident, $k:ty, |$off:ident, $end:ident| ($($arg:expr),+ $(,)?)) => {
        if $isa != CpuMoeIsa::Scalar {
            // Larger AVX-512 groups spill the dual sums for gate/up. AVX512-BF16 always
            // caps chunks at 4 tokens so dual `vdpbf16ps` accumulators stay spill-free and
            // stack BF16 buffers avoid heap allocations.
            let width = if $isa == CpuMoeIsa::Avx512Bf16
                || ($isa == CpuMoeIsa::Avx512 && !<$k>::PREFILL)
            {
                4
            } else {
                8
            };
            let mut $off = 0usize;
            while $off < $len {
                let take = ($len - $off).min(width);
                let $end = $off + take;
                // SAFETY: `isa.clamp_to_supported()` verified the target SIMD ISA, `take` is in `1..=width`,
                // and all slice lengths and token offsets were asserted above.
                unsafe {
                    match $isa {
                        CpuMoeIsa::Avx512Bf16 => dispatch_batch_4!(take, $avx512bf16, $k, $($arg),+),
                        CpuMoeIsa::Avx512 => dispatch_batch!(take, $avx512, $k, $($arg),+),
                        CpuMoeIsa::Avx2 => dispatch_batch!(take, $avx2, $k, $($arg),+),
                        CpuMoeIsa::Scalar => unreachable!("Scalar handled below"),
                    }
                }
                $off = $end;
            }
            return;
        }
    };
}

pub(crate) fn run_gu(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    x: &[f32],
    xb: &[f32],
    w: TileWeights<'_>,
    mid: &mut [f32],
    r: TileRange,
) {
    let x_rows = [x];
    let xb_rows = [xb];
    run_gu_batch_slices(
        isa,
        Projection::Decode(fmt),
        BatchX {
            rows: &x_rows,
            bias: &xb_rows,
        },
        w,
        &mut [mid],
        r,
    );
}

pub(crate) fn run_gu_batch_slices(
    isa: CpuMoeIsa,
    fmt: Projection,
    x: BatchX<'_>,
    w: TileWeights<'_>,
    mid_slices: &mut [&mut [f32]],
    r: TileRange,
) {
    by_fmt!(
        fmt,
        eval_gu_batch_slices,
        isa,
        x.rows,
        x.bias,
        w,
        mid_slices,
        r
    );
}

pub(crate) fn run_dn(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    m: &[f32],
    mb: &[f32],
    w: TileWeights<'_>,
    out: DownAccum<'_>,
    r: TileRange,
) {
    let m_rows = [m];
    let mb_rows = [mb];
    run_dn_batch(
        isa,
        Projection::Decode(fmt),
        BatchX {
            rows: &m_rows,
            bias: &mb_rows,
        },
        w,
        out,
        r,
    );
}

pub(crate) fn run_dn_batch(
    isa: CpuMoeIsa,
    fmt: Projection,
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: DownAccum<'_>,
    r: TileRange,
) {
    by_fmt!(fmt, eval_dn_batch, isa, m, w, out, r);
}

#[inline]
fn tile_strides<K: QuantKernel>(k: usize) -> (usize, usize, usize) {
    let num_kg = k / K::GRP;
    (num_kg, K::qw_tile_stride(k), K::sc_tile_stride(k))
}

pub(crate) fn eval_gu_batch_slices<K: QuantKernel>(
    isa: CpuMoeIsa,
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    w: TileWeights<'_>,
    mid_out_ptrs: &mut [&mut [f32]],
    r: TileRange,
) {
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end || x_ptrs.is_empty() {
        return;
    }
    assert!(xb_ptrs.len() >= x_ptrs.len() && mid_out_ptrs.len() >= x_ptrs.len());
    assert!(w.qw.len() >= 2 * r.end * qw_s && w.sc.len() >= 2 * r.end * sc_s);
    for j in 0..x_ptrs.len() {
        assert!(
            x_ptrs[j].len() >= r.k
                && xb_ptrs[j].len() >= num_kg
                && mid_out_ptrs[j].len() >= r.end * 16
        );
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_isa_chunks!(
        isa,
        x_ptrs.len(),
        gu_avx512bf16,
        gu_avx512,
        gu_avx2,
        K,
        |off, end| (
            &x_ptrs[off..end],
            &xb_ptrs[off..end],
            w,
            &mut mid_out_ptrs[off..end],
            r,
        )
    );
    let _ = isa;
    for j in 0..x_ptrs.len() {
        for nt in r.begin..r.end {
            let g = K::gemv_tile_scalar(
                x_ptrs[j],
                xb_ptrs[j],
                &w.qw[(2 * nt) * qw_s..],
                &w.sc[(2 * nt) * sc_s..],
                num_kg,
            );
            let u = K::gemv_tile_scalar(
                x_ptrs[j],
                xb_ptrs[j],
                &w.qw[(2 * nt + 1) * qw_s..],
                &w.sc[(2 * nt + 1) * sc_s..],
                num_kg,
            );
            for i in 0..16 {
                mid_out_ptrs[j][nt * 16 + i] = swiglu_f16_round_scalar(g[i], u[i]);
            }
        }
    }
}

pub(crate) fn eval_dn_batch<K: QuantKernel>(
    isa: CpuMoeIsa,
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: DownAccum<'_>,
    r: TileRange,
) {
    let (mid_ptrs, midb_ptrs) = (m.rows, m.bias);
    let (token_indices, route_weights, y_accum_batch, hidden, acc) = (
        out.token_indices,
        out.route_weights,
        out.y,
        out.hidden,
        out.acc,
    );
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end || mid_ptrs.is_empty() {
        return;
    }
    assert!(
        midb_ptrs.len() >= mid_ptrs.len()
            && token_indices.len() >= mid_ptrs.len()
            && route_weights.len() >= mid_ptrs.len()
    );
    assert!(w.qw.len() >= r.end * qw_s && w.sc.len() >= r.end * sc_s && r.end * 16 <= hidden);
    for j in 0..mid_ptrs.len() {
        assert!(mid_ptrs[j].len() >= r.k && midb_ptrs[j].len() >= num_kg);
        assert!(token_indices[j]
            .checked_add(1)
            .and_then(|t| t.checked_mul(hidden))
            .is_some_and(|end| end <= y_accum_batch.len()));
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_isa_chunks!(
        isa,
        mid_ptrs.len(),
        dn_avx512bf16,
        dn_avx512,
        dn_avx2,
        K,
        |off, end| (
            BatchX {
                rows: &mid_ptrs[off..end],
                bias: &midb_ptrs[off..end],
            },
            w,
            DownAccum {
                token_indices: &token_indices[off..end],
                route_weights: &route_weights[off..end],
                y: y_accum_batch,
                hidden,
                acc,
            },
            r,
        )
    );
    let _ = isa;
    for j in 0..mid_ptrs.len() {
        let tok = token_indices[j];
        let rw = route_weights[j];
        let y_row = &mut y_accum_batch[tok * hidden..(tok + 1) * hidden];
        for nt in r.begin..r.end {
            let out = K::gemv_tile_scalar(
                mid_ptrs[j],
                midb_ptrs[j],
                &w.qw[nt * qw_s..],
                &w.sc[nt * sc_s..],
                num_kg,
            );
            let dst = &mut y_row[nt * 16..nt * 16 + 16];
            for i in 0..16 {
                dst[i] = if acc {
                    dst[i] + rw * out[i]
                } else {
                    rw * out[i]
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
    let pair_len = k / 2;
    let total = CNT * pair_len;
    BF16_PAIR_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < total {
            buf.resize(total, 0);
        }
        for j in 0..CNT {
            pack_bf16_pairs_from_f32_avx512bf16(
                &rows[j][..k],
                &mut buf[j * pair_len..(j + 1) * pair_len],
                K::BF16_PERM,
            );
        }
        let base = buf.as_ptr();
        let ptrs: [*const u32; CNT] = std::array::from_fn(|j| base.add(j * pair_len));
        f(&ptrs);
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn gu_avx512bf16<K: QuantKernel, const CNT: usize>(
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    w: TileWeights<'_>,
    mid_out_ptrs: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    with_packed_rows_bf16::<K, CNT>(x_ptrs, r.k, |xp| {
        for nt in r.begin..r.end {
            let qwp = [
                w.qw.as_ptr().add((2 * nt) * qw_s),
                w.qw.as_ptr().add((2 * nt + 1) * qw_s),
            ];
            let scp = [
                w.sc.as_ptr().add((2 * nt) * sc_s),
                w.sc.as_ptr().add((2 * nt + 1) * sc_s),
            ];
            let outs = K::gemv_ntiles_avx512bf16::<2, CNT>(xp, &xbp, qwp, scp, num_kg);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
unsafe fn dn_avx512bf16<K: QuantKernel, const CNT: usize>(
    m: BatchX<'_>,
    w: TileWeights<'_>,
    out: DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::_mm512_set1_ps;
    let (mid_ptrs, midb_ptrs) = (m.rows, m.bias);
    let (token_indices, route_weights, y_accum, hidden, acc) = (
        out.token_indices,
        out.route_weights,
        out.y,
        out.hidden,
        out.acc,
    );
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(route_weights[j]));
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    with_packed_rows_bf16::<K, CNT>(mid_ptrs, r.k, |mp| {
        for nt in r.begin..r.end {
            let yv = K::gemv_ntiles_avx512bf16::<1, CNT>(
                mp,
                &mbp,
                [w.qw.as_ptr().add(nt * qw_s)],
                [w.sc.as_ptr().add(nt * sc_s)],
                num_kg,
            );
            for j in 0..CNT {
                let dst = y_accum
                    .as_mut_ptr()
                    .add(token_indices[j] * hidden + nt * 16);
                store_dn_avx512(dst, yv[0][j], rws[j], CNT > 1 || acc);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn gu_avx512<K: QuantKernel, const CNT: usize>(
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    w: TileWeights<'_>,
    mid_out_ptrs: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x_ptrs[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if CNT == 1 && K::AVX512_M1_UNROLL == 4 {
        while nt + 1 < r.end {
            let qwp = std::array::from_fn(|i| w.qw.as_ptr().add((2 * nt + i) * qw_s));
            let scp = std::array::from_fn(|i| w.sc.as_ptr().add((2 * nt + i) * sc_s));
            let outs = K::gemv_ntiles_avx512::<4, CNT>(&xp, &xbp, qwp, scp, num_kg);
            _mm512_storeu_ps(
                mp[0].add(nt * 16),
                swiglu_f16round_avx512(outs[0][0], outs[1][0]),
            );
            _mm512_storeu_ps(
                mp[0].add((nt + 1) * 16),
                swiglu_f16round_avx512(outs[2][0], outs[3][0]),
            );
            nt += 2;
        }
    }
    while nt < r.end {
        let qwp = [
            w.qw.as_ptr().add((2 * nt) * qw_s),
            w.qw.as_ptr().add((2 * nt + 1) * qw_s),
        ];
        let scp = [
            w.sc.as_ptr().add((2 * nt) * sc_s),
            w.sc.as_ptr().add((2 * nt + 1) * sc_s),
        ];
        let outs = K::gemv_ntiles_avx512::<2, CNT>(&xp, &xbp, qwp, scp, num_kg);
        for j in 0..CNT {
            _mm512_storeu_ps(
                mp[j].add(nt * 16),
                swiglu_f16round_avx512(outs[0][j], outs[1][j]),
            );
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
    out: DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::_mm512_set1_ps;
    let (mid_ptrs, midb_ptrs) = (m.rows, m.bias);
    let (token_indices, route_weights, y_accum, hidden, acc) = (
        out.token_indices,
        out.route_weights,
        out.y,
        out.hidden,
        out.acc,
    );
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(route_weights[j]));
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if CNT == 1 && K::AVX512_M1_UNROLL == 4 {
        let base_p = y_accum.as_mut_ptr().add(token_indices[0] * hidden);
        while nt + 3 < r.end {
            let qwp = std::array::from_fn(|i| w.qw.as_ptr().add((nt + i) * qw_s));
            let scp = std::array::from_fn(|i| w.sc.as_ptr().add((nt + i) * sc_s));
            let yv = K::gemv_ntiles_avx512::<4, CNT>(&mp, &mbp, qwp, scp, num_kg);
            for (t, out_t) in yv.iter().enumerate() {
                store_dn_avx512(base_p.add((nt + t) * 16), out_t[0], rws[0], acc);
            }
            nt += 4;
        }
    } else if CNT > 1 && K::AVX512_BATCH_DN_UNROLL == 2 {
        while nt + 1 < r.end {
            let qwp = [
                w.qw.as_ptr().add(nt * qw_s),
                w.qw.as_ptr().add((nt + 1) * qw_s),
            ];
            let scp = [
                w.sc.as_ptr().add(nt * sc_s),
                w.sc.as_ptr().add((nt + 1) * sc_s),
            ];
            let yv = K::gemv_ntiles_avx512::<2, CNT>(&mp, &mbp, qwp, scp, num_kg);
            for j in 0..CNT {
                let dst0 = y_accum
                    .as_mut_ptr()
                    .add(token_indices[j] * hidden + nt * 16);
                store_dn_avx512(dst0, yv[0][j], rws[j], true);
                store_dn_avx512(dst0.add(16), yv[1][j], rws[j], true);
            }
            nt += 2;
        }
    }
    while nt < r.end {
        let yv = K::gemv_ntiles_avx512::<1, CNT>(
            &mp,
            &mbp,
            [w.qw.as_ptr().add(nt * qw_s)],
            [w.sc.as_ptr().add(nt * sc_s)],
            num_kg,
        );
        for j in 0..CNT {
            let dst = y_accum
                .as_mut_ptr()
                .add(token_indices[j] * hidden + nt * 16);
            store_dn_avx512(dst, yv[0][j], rws[j], CNT > 1 || acc);
        }
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
pub(crate) unsafe fn accum_half_pair_kg_avx2<K: QuantKernel, const CHUNK: usize>(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_set1_ps, _mm_loadu_si128,
    };
    let k_off = kg * K::GRP;
    let x_grp: [*const f32; CHUNK] = std::array::from_fn(|j| x_ptrs[j].add(k_off));
    let xb_vals: [f32; CHUNK] = std::array::from_fn(|j| *x_bias_ptrs[j].add(kg));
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
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [[core::arch::x86_64::__m256; 2]; CNT] {
    use core::arch::x86_64::_mm256_setzero_ps;
    let mut totals = [[_mm256_setzero_ps(); 2]; CNT];
    for kg in 0..num_kg {
        let (qw_grp, sc_grp) = (
            qw_tile.add(kg * K::U32_PER_GRP),
            sc_tile.add(kg * K::SC_U16_PER_GRP),
        );
        if kg + 1 < num_kg {
            K::prefetch_next_kg_avx2(qw_grp);
        }
        macro_rules! run_sub {
            ($c:literal, $r:expr) => {
                K::accum_chunk_kg_avx2::<$c>(
                    &x_ptrs[$r],
                    &x_bias_ptrs[$r],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[$r],
                )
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
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    w: TileWeights<'_>,
    mid_out_ptrs: &mut [&mut [f32]],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx2;
    use core::arch::x86_64::_mm256_storeu_ps;
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x_ptrs[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    for nt in r.begin..r.end {
        let gv = gemv_tile_avx2::<K, CNT>(
            &xp,
            &xbp,
            w.qw.as_ptr().add((2 * nt) * qw_s),
            w.sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let uv = gemv_tile_avx2::<K, CNT>(
            &xp,
            &xbp,
            w.qw.as_ptr().add((2 * nt + 1) * qw_s),
            w.sc.as_ptr().add((2 * nt + 1) * sc_s),
            num_kg,
        );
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
    out: DownAccum<'_>,
    r: TileRange,
) {
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let (mid_ptrs, midb_ptrs) = (m.rows, m.bias);
    let (token_indices, route_weights, y_accum, hidden, acc) = (
        out.token_indices,
        out.route_weights,
        out.y,
        out.hidden,
        out.acc,
    );
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm256_set1_ps(route_weights[j]));
    let accum = CNT > 1 || acc;
    for nt in r.begin..r.end {
        let yv = gemv_tile_avx2::<K, CNT>(
            &mp,
            &mbp,
            w.qw.as_ptr().add(nt * qw_s),
            w.sc.as_ptr().add(nt * sc_s),
            num_kg,
        );
        for j in 0..CNT {
            let base = y_accum
                .as_mut_ptr()
                .add(token_indices[j] * hidden + nt * 16);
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

#[cfg(test)]
pub(crate) fn assert_batch_len_1_and_9_parity<K: QuantKernel>(qw_fill: u32, bias_scale: f32) {
    let (dim, tiles) = (K::GRP, K::GRP / 16);
    let r = TileRange {
        begin: 0,
        end: tiles,
        k: dim,
    };
    let (gu_qw, gu_sc) = (
        vec![qw_fill; 2 * tiles * K::qw_tile_stride(dim)],
        vec![0x3C00u16; 2 * tiles * K::sc_tile_stride(dim)],
    );
    let (dn_qw, dn_sc) = (
        vec![qw_fill; tiles * K::qw_tile_stride(dim)],
        vec![0x3C00u16; tiles * K::sc_tile_stride(dim)],
    );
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

    let run_gu = |isa, xs: &[&[f32]], xbs: &[&[f32]]| {
        let mut out = vec![0.0f32; xs.len() * dim];
        let mut slices: Vec<&mut [f32]> = out.chunks_exact_mut(dim).collect();
        eval_gu_batch_slices::<K>(isa, xs, xbs, gu_w, &mut slices, r);
        out
    };
    let run_dn = |isa, ms: &[&[f32]], mbs: &[&[f32]], toks: &[usize], wts: &[f32]| {
        let mut out = vec![0.0f32; ms.len() * dim];
        eval_dn_batch::<K>(
            isa,
            BatchX {
                rows: ms,
                bias: mbs,
            },
            dn_w,
            DownAccum {
                token_indices: toks,
                route_weights: wts,
                y: &mut out,
                hidden: dim,
                acc: true,
            },
            r,
        );
        out
    };

    let assert_ends = |got: &[f32], expected: &[f32], start: usize, end: usize, tol: f32| {
        assert!((got[start] - expected[start]).abs() < tol);
        assert!((got[end] - expected[end]).abs() < tol);
    };

    let (x1, xb1) = ([&x_row[..]], [&xb_row[..]]);
    let (mid1_ref, mid1_avx, mid1_bf16) = (
        run_gu(CpuMoeIsa::Scalar, &x1, &xb1),
        run_gu(CpuMoeIsa::Avx512, &x1, &xb1),
        run_gu(CpuMoeIsa::Avx512Bf16, &x1, &xb1),
    );
    assert!(mid1_ref[0].abs() > 1e-3);
    assert_ends(&mid1_avx, &mid1_ref, 0, dim - 1, 1e-3);
    assert_ends(&mid1_bf16, &mid1_ref, 0, dim - 1, 5e-2);

    let mb1 = [bias_scale * mid1_ref.iter().sum::<f32>()];
    let (m1, mb1_p) = ([&mid1_ref[..]], [&mb1[..]]);
    let (y1_ref, y1_avx, y1_bf16) = (
        run_dn(CpuMoeIsa::Scalar, &m1, &mb1_p, &[0], &[0.5]),
        run_dn(CpuMoeIsa::Avx512, &m1, &mb1_p, &[0], &[0.5]),
        run_dn(CpuMoeIsa::Avx512Bf16, &m1, &mb1_p, &[0], &[0.5]),
    );
    assert!(y1_ref[0].abs() > 1e-3);
    assert_ends(&y1_avx, &y1_ref, 0, dim - 1, 1e-2);
    assert_ends(&y1_bf16, &y1_ref, 0, dim - 1, 1e-1);

    let (x9, xb9) = ([&x_row[..]; 9], [&xb_row[..]; 9]);
    let (mid9_ref, mid9_512, mid9_bf16, mid9_2) = (
        run_gu(CpuMoeIsa::Scalar, &x9, &xb9),
        run_gu(CpuMoeIsa::Avx512, &x9, &xb9),
        run_gu(CpuMoeIsa::Avx512Bf16, &x9, &xb9),
        run_gu(CpuMoeIsa::Avx2, &x9, &xb9),
    );
    assert_ends(&mid9_512, &mid9_ref, 8 * dim, 9 * dim - 1, 1e-3);
    assert_ends(&mid9_bf16, &mid9_ref, 8 * dim, 9 * dim - 1, 5e-2);
    assert_ends(&mid9_2, &mid9_ref, 8 * dim, 9 * dim - 1, 1e-3);

    let (m9, mb9, tok9, wts9) = (
        [&mid1_ref[..]; 9],
        [&mb1[..]; 9],
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [0.5f32; 9],
    );
    let (y9_ref, y9_512, y9_bf16, y9_2) = (
        run_dn(CpuMoeIsa::Scalar, &m9, &mb9, &tok9, &wts9),
        run_dn(CpuMoeIsa::Avx512, &m9, &mb9, &tok9, &wts9),
        run_dn(CpuMoeIsa::Avx512Bf16, &m9, &mb9, &tok9, &wts9),
        run_dn(CpuMoeIsa::Avx2, &m9, &mb9, &tok9, &wts9),
    );
    assert_ends(&y9_512, &y9_ref, 8 * dim, 9 * dim - 1, 1e-2);
    assert_ends(&y9_bf16, &y9_ref, 8 * dim, 9 * dim - 1, 1e-1);
    assert_ends(&y9_2, &y9_ref, 8 * dim, 9 * dim - 1, 1e-2);
}
