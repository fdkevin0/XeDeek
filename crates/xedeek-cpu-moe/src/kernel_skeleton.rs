//! Shared generic tile, batch, SwiGLU, and ISA-dispatch skeletons for quantized CPU MoE kernels.
//!
//! Parameterized over format-specific [`QuantKernel`] micro-kernels (`W3A16_G64`, `W4A16_G128`)
//! while preserving isolated `#[target_feature]` and `#[inline(never)]` boundaries so hot
//! AVX-512 and AVX2 inner loops maintain zero ZMM/YMM register spills.

use crate::simd_util::swiglu_f16_round_scalar;
use crate::types::CpuMoeIsa;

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

/// Format-specific dequantization micro-kernels plugged into the shared CPU MoE skeletons.
pub(crate) trait QuantKernel: Sized {
    const GRP: usize;
    const U32_PER_GRP: usize;
    /// M=1 AVX-512 tile unroll width (`4` for W3A16 4-tile LUT reuse, `1` for W4A16).
    const AVX512_M1_UNROLL: usize;
    /// Batched `down_proj` AVX-512 tile unroll width (`2` for W3A16, `1` for W4A16).
    const AVX512_BATCH_DN_UNROLL: usize;

    fn gemv_tile_scalar(
        x_f32: &[f32],
        x_bias: &[f32],
        qw_tile: &[u32],
        sc_tile: &[u16],
        num_kg: usize,
    ) -> [f32; 16];

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_avx512<const N: usize>(
        x_f32: *const f32,
        x_bias: *const f32,
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [core::arch::x86_64::__m512; N];

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_ntiles_batch_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N];

    #[cfg(target_arch = "x86_64")]
    unsafe fn gemv_tile_m1_avx2(
        x_f32: *const f32,
        x_bias: *const f32,
        qw_tile: *const u32,
        sc_tile: *const u16,
        num_kg: usize,
    ) -> [core::arch::x86_64::__m256; 2];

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

/// Generates the four public MoE kernel entry points for a [`QuantKernel`] format module.
macro_rules! export_moe_format_fns {
    ($kernel:ty, $fmt_doc:literal, $gu:ident, $dn:ident, $gu_batch:ident, $dn_batch:ident) => {
        #[doc = concat!("Evaluates `", $fmt_doc, "` tile-interleaved `gate_up + SwiGLU` for tiles `[tile_begin, tile_end)`.")]
        pub fn $gu(
            isa: crate::types::CpuMoeIsa,
            x_f32: &[f32],
            x_bias: &[f32],
            gu_qw: &[u32],
            gu_sc: &[u16],
            mid_out: &mut [f32],
            tile_begin: usize,
            tile_end: usize,
            hidden: usize,
        ) {
            let w = crate::kernel_skeleton::TileWeights { qw: gu_qw, sc: gu_sc };
            let r = crate::kernel_skeleton::TileRange { begin: tile_begin, end: tile_end, k: hidden };
            crate::kernel_skeleton::eval_gu_m1::<$kernel>(isa, x_f32, x_bias, w, mid_out, r);
        }

        #[doc = concat!("Evaluates `", $fmt_doc, "` `down_proj` for tiles `[tile_begin, tile_end)` and accumulates into `y_accum`.")]
        pub fn $dn(
            isa: crate::types::CpuMoeIsa,
            mid_f32: &[f32],
            mid_bias: &[f32],
            dn_qw: &[u32],
            dn_sc: &[u16],
            y_accum: &mut [f32],
            route_weight: f32,
            accumulate: bool,
            tile_begin: usize,
            tile_end: usize,
            inter: usize,
        ) {
            let w = crate::kernel_skeleton::TileWeights { qw: dn_qw, sc: dn_sc };
            let r = crate::kernel_skeleton::TileRange { begin: tile_begin, end: tile_end, k: inter };
            crate::kernel_skeleton::eval_dn_m1::<$kernel>(isa, mid_f32, mid_bias, w, y_accum, route_weight, accumulate, r);
        }

        #[doc = concat!("Evaluates batched `", $fmt_doc, "` `gate_up + SwiGLU` into `mid_out_batch[cnt, inter]`.")]
        pub fn $gu_batch(
            isa: crate::types::CpuMoeIsa,
            x_ptrs: &[&[f32]],
            xb_ptrs: &[&[f32]],
            gu_qw: &[u32],
            gu_sc: &[u16],
            mid_out_batch: &mut [f32],
            inter: usize,
            tile_begin: usize,
            tile_end: usize,
            hidden: usize,
        ) {
            let w = crate::kernel_skeleton::TileWeights { qw: gu_qw, sc: gu_sc };
            let r = crate::kernel_skeleton::TileRange { begin: tile_begin, end: tile_end, k: hidden };
            crate::kernel_skeleton::eval_gu_batch::<$kernel>(isa, x_ptrs, xb_ptrs, w, mid_out_batch, inter, r);
        }

        #[doc = concat!("Evaluates batched (`cnt` in `2..=8`) `", $fmt_doc, "` `down_proj` and scatters `route_weights[j] * y` into `y_accum_batch`.")]
        pub fn $dn_batch(
            isa: crate::types::CpuMoeIsa,
            mid_ptrs: &[&[f32]],
            midb_ptrs: &[&[f32]],
            token_indices: &[usize],
            route_weights: &[f32],
            dn_qw: &[u32],
            dn_sc: &[u16],
            y_accum_batch: &mut [f32],
            hidden: usize,
            tile_begin: usize,
            tile_end: usize,
            inter: usize,
        ) {
            let w = crate::kernel_skeleton::TileWeights { qw: dn_qw, sc: dn_sc };
            let r = crate::kernel_skeleton::TileRange { begin: tile_begin, end: tile_end, k: inter };
            crate::kernel_skeleton::eval_dn_batch::<$kernel>(isa, mid_ptrs, midb_ptrs, token_indices, route_weights, w, y_accum_batch, hidden, r);
        }
    };
}
pub(crate) use export_moe_format_fns;

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch {
    ($len:expr, $fn:ident, $k:ty, $($arg:expr),+) => {
        match $len {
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

#[inline]
fn tile_strides<K: QuantKernel>(k: usize) -> (usize, usize, usize) {
    let num_kg = k / K::GRP;
    (num_kg, num_kg * K::U32_PER_GRP, num_kg * 16)
}

pub(crate) fn eval_gu_m1<K: QuantKernel>(
    isa: CpuMoeIsa,
    x_f32: &[f32],
    x_bias: &[f32],
    w: TileWeights<'_>,
    mid_out: &mut [f32],
    r: TileRange,
) {
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end {
        return;
    }
    assert!(x_f32.len() >= r.k && x_bias.len() >= num_kg);
    assert!(w.qw.len() >= 2 * r.end * qw_s && w.sc.len() >= 2 * r.end * sc_s);
    assert!(mid_out.len() >= r.end * 16);
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa != CpuMoeIsa::Scalar {
        // SAFETY: `isa.clamp_to_supported()` verified the target SIMD ISA and all bounds are asserted above.
        unsafe {
            match isa {
                CpuMoeIsa::Avx512 => gu_m1_avx512::<K>(x_f32, x_bias, w, mid_out, r),
                CpuMoeIsa::Avx2 => gu_m1_avx2::<K>(x_f32, x_bias, w, mid_out, r),
                CpuMoeIsa::Scalar => unreachable!("handled above"),
            }
        }
        return;
    }
    let _ = isa;
    for nt in r.begin..r.end {
        let g = K::gemv_tile_scalar(
            x_f32,
            x_bias,
            &w.qw[(2 * nt) * qw_s..],
            &w.sc[(2 * nt) * sc_s..],
            num_kg,
        );
        let u = K::gemv_tile_scalar(
            x_f32,
            x_bias,
            &w.qw[(2 * nt + 1) * qw_s..],
            &w.sc[(2 * nt + 1) * sc_s..],
            num_kg,
        );
        for i in 0..16 {
            mid_out[nt * 16 + i] = swiglu_f16_round_scalar(g[i], u[i]);
        }
    }
}

pub(crate) fn eval_dn_m1<K: QuantKernel>(
    isa: CpuMoeIsa,
    mid_f32: &[f32],
    mid_bias: &[f32],
    w: TileWeights<'_>,
    y_accum: &mut [f32],
    rw: f32,
    acc: bool,
    r: TileRange,
) {
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    assert!(r.k.is_multiple_of(K::GRP) && r.begin <= r.end);
    if r.begin == r.end {
        return;
    }
    assert!(mid_f32.len() >= r.k && mid_bias.len() >= num_kg);
    assert!(w.qw.len() >= r.end * qw_s && w.sc.len() >= r.end * sc_s);
    assert!(y_accum.len() >= r.end * 16);
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa != CpuMoeIsa::Scalar {
        // SAFETY: `isa.clamp_to_supported()` verified the target SIMD ISA and all bounds are asserted above.
        unsafe {
            match isa {
                CpuMoeIsa::Avx512 => dn_m1_avx512::<K>(mid_f32, mid_bias, w, y_accum, rw, acc, r),
                CpuMoeIsa::Avx2 => dn_m1_avx2::<K>(mid_f32, mid_bias, w, y_accum, rw, acc, r),
                CpuMoeIsa::Scalar => unreachable!("handled above"),
            }
        }
        return;
    }
    let _ = isa;
    for nt in r.begin..r.end {
        let out = K::gemv_tile_scalar(
            mid_f32,
            mid_bias,
            &w.qw[nt * qw_s..],
            &w.sc[nt * sc_s..],
            num_kg,
        );
        let dst = &mut y_accum[nt * 16..nt * 16 + 16];
        for i in 0..16 {
            dst[i] = if acc {
                dst[i] + rw * out[i]
            } else {
                rw * out[i]
            };
        }
    }
}

pub(crate) fn eval_gu_batch<K: QuantKernel>(
    isa: CpuMoeIsa,
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    w: TileWeights<'_>,
    mid_out_batch: &mut [f32],
    inter: usize,
    r: TileRange,
) {
    if r.begin == r.end || x_ptrs.is_empty() {
        return;
    }
    assert!(inter > 0, "inter must be > 0");
    assert!(
        mid_out_batch.len() >= x_ptrs.len() * inter,
        "mid_out_batch too short: {} < {}",
        mid_out_batch.len(),
        x_ptrs.len() * inter
    );
    let mut off = 0usize;
    while off < x_ptrs.len() {
        let take = (x_ptrs.len() - off).min(8);
        let mut chunks: [&mut [f32]; 8] = Default::default();
        for (slot, chunk) in chunks[..take]
            .iter_mut()
            .zip(mid_out_batch[off * inter..(off + take) * inter].chunks_exact_mut(inter))
        {
            *slot = chunk;
        }
        eval_gu_batch_slices::<K>(
            isa,
            &x_ptrs[off..off + take],
            &xb_ptrs[off..off + take],
            w,
            &mut chunks[..take],
            r,
        );
        off += take;
    }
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
    if isa != CpuMoeIsa::Scalar {
        let mut off = 0usize;
        while off < x_ptrs.len() {
            let take = (x_ptrs.len() - off).min(8);
            let (xs, xbs, mids) = (
                &x_ptrs[off..off + take],
                &xb_ptrs[off..off + take],
                &mut mid_out_ptrs[off..off + take],
            );
            // SAFETY: `isa.clamp_to_supported()` verified the target SIMD ISA, `take` is in `1..=8`,
            // and all slice lengths were asserted above.
            unsafe {
                match (isa, take) {
                    (CpuMoeIsa::Avx512, 1) => gu_m1_avx512::<K>(xs[0], xbs[0], w, mids[0], r),
                    (CpuMoeIsa::Avx512, _) => {
                        dispatch_batch!(take, gu_batch_avx512, K, xs, xbs, w, mids, r);
                    }
                    (CpuMoeIsa::Avx2, 1) => gu_m1_avx2::<K>(xs[0], xbs[0], w, mids[0], r),
                    (CpuMoeIsa::Avx2, _) => {
                        dispatch_batch!(take, gu_batch_avx2, K, xs, xbs, w, mids, r);
                    }
                    (CpuMoeIsa::Scalar, _) => unreachable!("Scalar handled below"),
                }
            }
            off += take;
        }
        return;
    }
    for j in 0..x_ptrs.len() {
        eval_gu_m1::<K>(isa, x_ptrs[j], xb_ptrs[j], w, mid_out_ptrs[j], r);
    }
}

pub(crate) fn eval_dn_batch<K: QuantKernel>(
    isa: CpuMoeIsa,
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    w: TileWeights<'_>,
    y_accum_batch: &mut [f32],
    hidden: usize,
    r: TileRange,
) {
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
    if isa != CpuMoeIsa::Scalar {
        let mut off = 0usize;
        while off < mid_ptrs.len() {
            let take = (mid_ptrs.len() - off).min(8);
            let (ms, mbs, toks, rws) = (
                &mid_ptrs[off..off + take],
                &midb_ptrs[off..off + take],
                &token_indices[off..off + take],
                &route_weights[off..off + take],
            );
            // SAFETY: `isa.clamp_to_supported()` verified the target SIMD ISA, `take` is in `1..=8`,
            // and all slice lengths and token offsets were asserted above.
            unsafe {
                match (isa, take) {
                    (CpuMoeIsa::Avx512, 1) => {
                        let y = &mut y_accum_batch[toks[0] * hidden..(toks[0] + 1) * hidden];
                        dn_m1_avx512::<K>(ms[0], mbs[0], w, y, rws[0], true, r);
                    }
                    (CpuMoeIsa::Avx512, _) => dispatch_batch!(
                        take,
                        dn_batch_avx512,
                        K,
                        ms,
                        mbs,
                        toks,
                        rws,
                        w,
                        y_accum_batch,
                        hidden,
                        r
                    ),
                    (CpuMoeIsa::Avx2, 1) => {
                        let y = &mut y_accum_batch[toks[0] * hidden..(toks[0] + 1) * hidden];
                        dn_m1_avx2::<K>(ms[0], mbs[0], w, y, rws[0], true, r);
                    }
                    (CpuMoeIsa::Avx2, _) => dispatch_batch!(
                        take,
                        dn_batch_avx2,
                        K,
                        ms,
                        mbs,
                        toks,
                        rws,
                        w,
                        y_accum_batch,
                        hidden,
                        r
                    ),
                    (CpuMoeIsa::Scalar, _) => unreachable!("Scalar handled below"),
                }
            }
            off += take;
        }
        return;
    }
    for j in 0..mid_ptrs.len() {
        let tok = token_indices[j];
        eval_dn_m1::<K>(
            isa,
            mid_ptrs[j],
            midb_ptrs[j],
            w,
            &mut y_accum_batch[tok * hidden..(tok + 1) * hidden],
            route_weights[j],
            true,
            r,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn gu_m1_avx512<K: QuantKernel>(
    x_f32: &[f32],
    x_bias: &[f32],
    w: TileWeights<'_>,
    mid_out: &mut [f32],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if K::AVX512_M1_UNROLL == 4 {
        while nt + 1 < r.end {
            let qwp = std::array::from_fn(|i| w.qw.as_ptr().add((2 * nt + i) * qw_s));
            let scp = std::array::from_fn(|i| w.sc.as_ptr().add((2 * nt + i) * sc_s));
            let outs =
                K::gemv_ntiles_avx512::<4>(x_f32.as_ptr(), x_bias.as_ptr(), qwp, scp, num_kg);
            _mm512_storeu_ps(
                mid_out.as_mut_ptr().add(nt * 16),
                swiglu_f16round_avx512(outs[0], outs[1]),
            );
            _mm512_storeu_ps(
                mid_out.as_mut_ptr().add((nt + 1) * 16),
                swiglu_f16round_avx512(outs[2], outs[3]),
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
        let outs = K::gemv_ntiles_avx512::<2>(x_f32.as_ptr(), x_bias.as_ptr(), qwp, scp, num_kg);
        _mm512_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx512(outs[0], outs[1]),
        );
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dn_m1_avx512<K: QuantKernel>(
    mid_f32: &[f32],
    mid_bias: &[f32],
    w: TileWeights<'_>,
    y_accum: &mut [f32],
    rw: f32,
    acc: bool,
    r: TileRange,
) {
    use core::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
    };
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let rw_v = _mm512_set1_ps(rw);
    let mut nt = r.begin;
    if K::AVX512_M1_UNROLL == 4 {
        while nt + 3 < r.end {
            let qwp = std::array::from_fn(|i| w.qw.as_ptr().add((nt + i) * qw_s));
            let scp = std::array::from_fn(|i| w.sc.as_ptr().add((nt + i) * sc_s));
            let outs =
                K::gemv_ntiles_avx512::<4>(mid_f32.as_ptr(), mid_bias.as_ptr(), qwp, scp, num_kg);
            for (t, &out_v) in outs.iter().enumerate() {
                let dst = y_accum.as_mut_ptr().add((nt + t) * 16);
                let v = if acc {
                    _mm512_fmadd_ps(out_v, rw_v, _mm512_loadu_ps(dst))
                } else {
                    _mm512_mul_ps(out_v, rw_v)
                };
                _mm512_storeu_ps(dst, v);
            }
            nt += 4;
        }
    }
    while nt < r.end {
        let outs = K::gemv_ntiles_avx512::<1>(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            [w.qw.as_ptr().add(nt * qw_s)],
            [w.sc.as_ptr().add(nt * sc_s)],
            num_kg,
        );
        let dst = y_accum.as_mut_ptr().add(nt * 16);
        let v = if acc {
            _mm512_fmadd_ps(outs[0], rw_v, _mm512_loadu_ps(dst))
        } else {
            _mm512_mul_ps(outs[0], rw_v)
        };
        _mm512_storeu_ps(dst, v);
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn gu_batch_avx512<K: QuantKernel, const CNT: usize>(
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
    for nt in r.begin..r.end {
        let qwp = [
            w.qw.as_ptr().add((2 * nt) * qw_s),
            w.qw.as_ptr().add((2 * nt + 1) * qw_s),
        ];
        let scp = [
            w.sc.as_ptr().add((2 * nt) * sc_s),
            w.sc.as_ptr().add((2 * nt + 1) * sc_s),
        ];
        let outs = K::gemv_ntiles_batch_avx512::<2, CNT>(&xp, &xbp, qwp, scp, num_kg);
        for j in 0..CNT {
            _mm512_storeu_ps(
                mp[j].add(nt * 16),
                swiglu_f16round_avx512(outs[0][j], outs[1][j]),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dn_batch_avx512<K: QuantKernel, const CNT: usize>(
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    w: TileWeights<'_>,
    y_accum: &mut [f32],
    hidden: usize,
    r: TileRange,
) {
    use core::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_storeu_ps};
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mut nt = r.begin;
    if K::AVX512_BATCH_DN_UNROLL == 2 {
        while nt + 1 < r.end {
            let qwp = [
                w.qw.as_ptr().add(nt * qw_s),
                w.qw.as_ptr().add((nt + 1) * qw_s),
            ];
            let scp = [
                w.sc.as_ptr().add(nt * sc_s),
                w.sc.as_ptr().add((nt + 1) * sc_s),
            ];
            let yv = K::gemv_ntiles_batch_avx512::<2, CNT>(&mp, &mbp, qwp, scp, num_kg);
            for j in 0..CNT {
                let rw = _mm512_set1_ps(route_weights[j]);
                let dst0 = y_accum
                    .as_mut_ptr()
                    .add(token_indices[j] * hidden + nt * 16);
                let dst1 = dst0.add(16);
                _mm512_storeu_ps(dst0, _mm512_fmadd_ps(yv[0][j], rw, _mm512_loadu_ps(dst0)));
                _mm512_storeu_ps(dst1, _mm512_fmadd_ps(yv[1][j], rw, _mm512_loadu_ps(dst1)));
            }
            nt += 2;
        }
    }
    while nt < r.end {
        let yv = K::gemv_ntiles_batch_avx512::<1, CNT>(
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
            _mm512_storeu_ps(
                dst,
                _mm512_fmadd_ps(
                    yv[0][j],
                    _mm512_set1_ps(route_weights[j]),
                    _mm512_loadu_ps(dst),
                ),
            );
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
    use core::arch::x86_64::{__m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm_loadu_si128};
    let k_off = kg * K::GRP;
    let x_grp: [*const f32; CHUNK] = std::array::from_fn(|j| x_ptrs[j].add(k_off));
    let xb_vals: [f32; CHUNK] = std::array::from_fn(|j| *x_bias_ptrs[j].add(kg));
    let s0 = K::accum_half_kg_avx2::<CHUNK>(&x_grp, &xb_vals, qw_grp);
    let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    for j in 0..CHUNK {
        totals[j][0] = _mm256_fmadd_ps(s0[j], sc0, totals[j][0]);
    }
    let s1 = K::accum_half_kg_avx2::<CHUNK>(&x_grp, &xb_vals, qw_grp.add(8));
    let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    for j in 0..CHUNK {
        totals[j][1] = _mm256_fmadd_ps(s1[j], sc1, totals[j][1]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn gemv_tile_batch_avx2<K: QuantKernel, const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [[core::arch::x86_64::__m256; 2]; CNT] {
    use core::arch::x86_64::_mm256_setzero_ps;
    let mut totals = [[_mm256_setzero_ps(); 2]; CNT];
    for kg in 0..num_kg {
        let (qw_grp, sc_grp) = (qw_tile.add(kg * K::U32_PER_GRP), sc_tile.add(kg * 16));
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
unsafe fn gu_m1_avx2<K: QuantKernel>(
    x_f32: &[f32],
    x_bias: &[f32],
    w: TileWeights<'_>,
    mid_out: &mut [f32],
    r: TileRange,
) {
    use crate::simd_util::swiglu_f16round_avx2;
    use core::arch::x86_64::_mm256_storeu_ps;
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    for nt in r.begin..r.end {
        let g = K::gemv_tile_m1_avx2(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            w.qw.as_ptr().add((2 * nt) * qw_s),
            w.sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let u = K::gemv_tile_m1_avx2(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            w.qw.as_ptr().add((2 * nt + 1) * qw_s),
            w.sc.as_ptr().add((2 * nt + 1) * sc_s),
            num_kg,
        );
        _mm256_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx2(g[0], u[0]),
        );
        _mm256_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16 + 8),
            swiglu_f16round_avx2(g[1], u[1]),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dn_m1_avx2<K: QuantKernel>(
    mid_f32: &[f32],
    mid_bias: &[f32],
    w: TileWeights<'_>,
    y_accum: &mut [f32],
    rw: f32,
    acc: bool,
    r: TileRange,
) {
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let rw_v = _mm256_set1_ps(rw);
    for nt in r.begin..r.end {
        let outs = K::gemv_tile_m1_avx2(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            w.qw.as_ptr().add(nt * qw_s),
            w.sc.as_ptr().add(nt * sc_s),
            num_kg,
        );
        for (half, &yv) in outs.iter().enumerate() {
            let dst = y_accum.as_mut_ptr().add(nt * 16 + half * 8);
            let v = if acc {
                _mm256_fmadd_ps(yv, rw_v, _mm256_loadu_ps(dst))
            } else {
                _mm256_mul_ps(yv, rw_v)
            };
            _mm256_storeu_ps(dst, v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gu_batch_avx2<K: QuantKernel, const CNT: usize>(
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
        let gv = gemv_tile_batch_avx2::<K, CNT>(
            &xp,
            &xbp,
            w.qw.as_ptr().add((2 * nt) * qw_s),
            w.sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let uv = gemv_tile_batch_avx2::<K, CNT>(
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
unsafe fn dn_batch_avx2<K: QuantKernel, const CNT: usize>(
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    w: TileWeights<'_>,
    y_accum: &mut [f32],
    hidden: usize,
    r: TileRange,
) {
    use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let (num_kg, qw_s, sc_s) = tile_strides::<K>(r.k);
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm256_set1_ps(route_weights[j]));
    for nt in r.begin..r.end {
        let yv = gemv_tile_batch_avx2::<K, CNT>(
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
            _mm256_storeu_ps(
                base,
                _mm256_fmadd_ps(yv[j][0], rws[j], _mm256_loadu_ps(base)),
            );
            let base1 = base.add(8);
            _mm256_storeu_ps(
                base1,
                _mm256_fmadd_ps(yv[j][1], rws[j], _mm256_loadu_ps(base1)),
            );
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
        vec![qw_fill; 2 * tiles * K::U32_PER_GRP],
        vec![0x3C00u16; 2 * tiles * 16],
    );
    let (dn_qw, dn_sc) = (
        vec![qw_fill; tiles * K::U32_PER_GRP],
        vec![0x3C00u16; tiles * 16],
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
        eval_gu_batch::<K>(isa, xs, xbs, gu_w, &mut out, dim, r);
        out
    };
    let run_dn = |isa, ms: &[&[f32]], mbs: &[&[f32]], toks: &[usize], wts: &[f32]| {
        let mut out = vec![0.0f32; ms.len() * dim];
        eval_dn_batch::<K>(isa, ms, mbs, toks, wts, dn_w, &mut out, dim, r);
        out
    };

    let (x1, xb1) = ([&x_row[..]], [&xb_row[..]]);
    let (mid1_ref, mid1_avx) = (
        run_gu(CpuMoeIsa::Scalar, &x1, &xb1),
        run_gu(CpuMoeIsa::Avx512, &x1, &xb1),
    );
    assert!(
        mid1_ref[0].abs() > 1e-3
            && (mid1_avx[0] - mid1_ref[0]).abs() < 1e-3
            && (mid1_avx[dim - 1] - mid1_ref[dim - 1]).abs() < 1e-3
    );

    let mb1 = [bias_scale * mid1_ref.iter().sum::<f32>()];
    let (m1, mb1_p) = ([&mid1_ref[..]], [&mb1[..]]);
    let (y1_ref, y1_avx) = (
        run_dn(CpuMoeIsa::Scalar, &m1, &mb1_p, &[0], &[0.5]),
        run_dn(CpuMoeIsa::Avx512, &m1, &mb1_p, &[0], &[0.5]),
    );
    assert!(
        y1_ref[0].abs() > 1e-3
            && (y1_avx[0] - y1_ref[0]).abs() < 1e-2
            && (y1_avx[dim - 1] - y1_ref[dim - 1]).abs() < 1e-2
    );

    let (x9, xb9) = ([&x_row[..]; 9], [&xb_row[..]; 9]);
    let (mid9_ref, mid9_512, mid9_2) = (
        run_gu(CpuMoeIsa::Scalar, &x9, &xb9),
        run_gu(CpuMoeIsa::Avx512, &x9, &xb9),
        run_gu(CpuMoeIsa::Avx2, &x9, &xb9),
    );
    assert!(
        (mid9_512[8 * dim] - mid9_ref[8 * dim]).abs() < 1e-3
            && (mid9_512[9 * dim - 1] - mid9_ref[9 * dim - 1]).abs() < 1e-3
    );
    assert!(
        (mid9_2[8 * dim] - mid9_ref[8 * dim]).abs() < 1e-3
            && (mid9_2[9 * dim - 1] - mid9_ref[9 * dim - 1]).abs() < 1e-3
    );

    let (m9, mb9, tok9, wts9) = (
        [&mid1_ref[..]; 9],
        [&mb1[..]; 9],
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [0.5f32; 9],
    );
    let (y9_ref, y9_512, y9_2) = (
        run_dn(CpuMoeIsa::Scalar, &m9, &mb9, &tok9, &wts9),
        run_dn(CpuMoeIsa::Avx512, &m9, &mb9, &tok9, &wts9),
        run_dn(CpuMoeIsa::Avx2, &m9, &mb9, &tok9, &wts9),
    );
    assert!(
        (y9_512[8 * dim] - y9_ref[8 * dim]).abs() < 1e-2
            && (y9_512[9 * dim - 1] - y9_ref[9 * dim - 1]).abs() < 1e-2
    );
    assert!(
        (y9_2[8 * dim] - y9_ref[8 * dim]).abs() < 1e-2
            && (y9_2[9 * dim - 1] - y9_ref[9 * dim - 1]).abs() < 1e-2
    );
}
