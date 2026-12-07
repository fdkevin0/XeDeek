//! `W4A16_G128` symmetric 4-bit AVX2 + FMA + F16C MoE kernels (Zen 2 / EPYC 7532).

use xedeek_core::quant::w4a16::W4A16G128Spec;

const GRP: usize = W4A16G128Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;

/// Evaluates `W4A16_G128` tile-interleaved `gate_up + SwiGLU` using AVX2+FMA+F16C.
pub fn moe_gate_up_swiglu_w4a16_avx2(
    x_f32: &[f32],
    x_bias: &[f32],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out: &mut [f32],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`).
    unsafe {
        gu_m1_impl(
            x_f32, x_bias, gu_qw, gu_sc, mid_out, tile_begin, tile_end, hidden,
        );
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        x_f32, x_bias, gu_qw, gu_sc, mid_out, tile_begin, tile_end, hidden,
    );
}

/// Evaluates `W4A16_G128` `down_proj` using AVX2+FMA+F16C and writes/accumulates into `y_accum`.
pub fn moe_down_w4a16_avx2(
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
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`).
    unsafe {
        dn_m1_impl(
            mid_f32,
            mid_bias,
            dn_qw,
            dn_sc,
            y_accum,
            route_weight,
            accumulate,
            tile_begin,
            tile_end,
            inter,
        );
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        mid_f32,
        mid_bias,
        dn_qw,
        dn_sc,
        y_accum,
        route_weight,
        accumulate,
        tile_begin,
        tile_end,
        inter,
    );
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch_2_to_8 {
    ($len:expr, $fn:ident, $($arg:expr),+) => {
        match $len {
            2 => $fn::<2>($($arg),+),
            3 => $fn::<3>($($arg),+),
            4 => $fn::<4>($($arg),+),
            5 => $fn::<5>($($arg),+),
            6 => $fn::<6>($($arg),+),
            7 => $fn::<7>($($arg),+),
            8 => $fn::<8>($($arg),+),
            _ => {}
        }
    };
}

/// Evaluates batched (`>= 1`) `W4A16_G128` `gate_up + SwiGLU` directly into disjoint row slices.
pub(crate) fn moe_gate_up_swiglu_batch_w4a16_avx2_slices(
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out_ptrs: &mut [&mut [f32]],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let len = x_ptrs.len();
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(8);
            if take == 1 {
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`).
                unsafe {
                    gu_m1_impl(
                        x_ptrs[off],
                        xb_ptrs[off],
                        gu_qw,
                        gu_sc,
                        mid_out_ptrs[off],
                        tile_begin,
                        tile_end,
                        hidden,
                    );
                }
            } else {
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`), `take` in `2..=8`.
                unsafe {
                    dispatch_batch_2_to_8!(
                        take,
                        gu_batch_impl,
                        &x_ptrs[off..off + take],
                        &xb_ptrs[off..off + take],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + take],
                        tile_begin,
                        tile_end,
                        hidden
                    );
                }
            }
            off += take;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        x_ptrs,
        xb_ptrs,
        gu_qw,
        gu_sc,
        mid_out_ptrs,
        tile_begin,
        tile_end,
        hidden,
    );
}

/// Evaluates batched (`>= 1`) `W4A16_G128` `down_proj` using AVX2+FMA+F16C.
pub fn moe_down_batch_w4a16_avx2(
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
    #[cfg(target_arch = "x86_64")]
    {
        let len = mid_ptrs.len();
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(8);
            if take == 1 {
                let tok = token_indices[off];
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`).
                unsafe {
                    dn_m1_impl(
                        mid_ptrs[off],
                        midb_ptrs[off],
                        dn_qw,
                        dn_sc,
                        &mut y_accum_batch[tok * hidden..(tok + 1) * hidden],
                        route_weights[off],
                        true,
                        tile_begin,
                        tile_end,
                        inter,
                    );
                }
            } else {
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`), `take` in `2..=8`.
                unsafe {
                    dispatch_batch_2_to_8!(
                        take,
                        dn_batch_impl,
                        &mid_ptrs[off..off + take],
                        &midb_ptrs[off..off + take],
                        &token_indices[off..off + take],
                        &route_weights[off..off + take],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter
                    );
                }
            }
            off += take;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        mid_ptrs,
        midb_ptrs,
        token_indices,
        route_weights,
        dn_qw,
        dn_sc,
        y_accum_batch,
        hidden,
        tile_begin,
        tile_end,
        inter,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_avx2(
    x_f32: *const f32,
    x_bias: *const f32,
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m256; 2] {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_srli_epi32, _mm_loadu_si128, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut totals = [_mm256_setzero_ps(); 2];
    for kg in 0..num_kg {
        let (qw_grp, x_grp) = (qw_tile.add(kg * U32_PER_GRP), x_f32.add(kg * GRP));
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        let xb = _mm256_set1_ps(*x_bias.add(kg));
        let (mut acc0_a, mut acc1_a) = (xb, _mm256_setzero_ps());
        let (mut acc0_b, mut acc1_b) = (xb, _mm256_setzero_ps());
        for sub in 0..16 {
            if sub < 12 {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p0 = _mm256_loadu_si256(qw_grp.add(sub * 16).cast::<__m256i>());
            let mut p1 = _mm256_loadu_si256(qw_grp.add(sub * 16 + 8).cast::<__m256i>());
            let xs = x_grp.add(sub * 8);
            for nib in 0..7 {
                let xv = _mm256_set1_ps(*xs.add(nib));
                let f0 = _mm256_cvtepi32_ps(_mm256_and_si256(p0, mask_0f));
                let f1 = _mm256_cvtepi32_ps(_mm256_and_si256(p1, mask_0f));
                if (nib & 1) == 0 {
                    acc0_a = _mm256_fmadd_ps(f0, xv, acc0_a);
                    acc0_b = _mm256_fmadd_ps(f1, xv, acc0_b);
                } else {
                    acc1_a = _mm256_fmadd_ps(f0, xv, acc1_a);
                    acc1_b = _mm256_fmadd_ps(f1, xv, acc1_b);
                }
                p0 = _mm256_srli_epi32(p0, 4);
                p1 = _mm256_srli_epi32(p1, 4);
            }
            let x7 = _mm256_set1_ps(*xs.add(7));
            acc1_a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), x7, acc1_a);
            acc1_b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), x7, acc1_b);
        }
        let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_tile.add(kg * 16).cast::<__m128i>()));
        let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_tile.add(kg * 16 + 8).cast::<__m128i>()));
        totals[0] = _mm256_fmadd_ps(_mm256_add_ps(acc0_a, acc1_a), sc0, totals[0]);
        totals[1] = _mm256_fmadd_ps(_mm256_add_ps(acc0_b, acc1_b), sc1, totals[1]);
    }
    totals
}

/// Evaluates both 8-row halves of one `kg` group (`128` K-elements) for `CNT == 2` tokens
/// simultaneously, amortizing `x0`/`x1` broadcasts across both halves with 0 inner-loop YMM spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_w4a16_g128_tile_kg_b2_avx2(
    x0: *const f32,
    x1: *const f32,
    xb0: f32,
    xb1: f32,
    qw_grp: *const u32,
    mask_0f: core::arch::x86_64::__m256i,
) -> [[core::arch::x86_64::__m256; 2]; 2] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_si256, _mm256_set1_ps, _mm256_setzero_ps, _mm256_srli_epi32, _mm_prefetch,
        _MM_HINT_T0,
    };
    let vb0 = _mm256_set1_ps(xb0);
    let vb1 = _mm256_set1_ps(xb1);
    let (mut acc0_t0_h0, mut acc1_t0_h0) = (vb0, _mm256_setzero_ps());
    let (mut acc0_t0_h1, mut acc1_t0_h1) = (vb0, _mm256_setzero_ps());
    let (mut acc0_t1_h0, mut acc1_t1_h0) = (vb1, _mm256_setzero_ps());
    let (mut acc0_t1_h1, mut acc1_t1_h1) = (vb1, _mm256_setzero_ps());
    for sub in 0..16 {
        if sub < 12 {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
        }
        let mut p0 = _mm256_loadu_si256(qw_grp.add(sub * 16).cast::<__m256i>());
        let mut p1 = _mm256_loadu_si256(qw_grp.add(sub * 16 + 8).cast::<__m256i>());
        let k_sub = sub * 8;
        for nib in 0..7 {
            let xv0 = _mm256_set1_ps(*x0.add(k_sub + nib));
            let xv1 = _mm256_set1_ps(*x1.add(k_sub + nib));
            let f0 = _mm256_cvtepi32_ps(_mm256_and_si256(p0, mask_0f));
            if (nib & 1) == 0 {
                acc0_t0_h0 = _mm256_fmadd_ps(f0, xv0, acc0_t0_h0);
                acc0_t1_h0 = _mm256_fmadd_ps(f0, xv1, acc0_t1_h0);
            } else {
                acc1_t0_h0 = _mm256_fmadd_ps(f0, xv0, acc1_t0_h0);
                acc1_t1_h0 = _mm256_fmadd_ps(f0, xv1, acc1_t1_h0);
            }
            let f1 = _mm256_cvtepi32_ps(_mm256_and_si256(p1, mask_0f));
            if (nib & 1) == 0 {
                acc0_t0_h1 = _mm256_fmadd_ps(f1, xv0, acc0_t0_h1);
                acc0_t1_h1 = _mm256_fmadd_ps(f1, xv1, acc0_t1_h1);
            } else {
                acc1_t0_h1 = _mm256_fmadd_ps(f1, xv0, acc1_t0_h1);
                acc1_t1_h1 = _mm256_fmadd_ps(f1, xv1, acc1_t1_h1);
            }
            p0 = _mm256_srli_epi32(p0, 4);
            p1 = _mm256_srli_epi32(p1, 4);
        }
        let x7_0 = _mm256_set1_ps(*x0.add(k_sub + 7));
        let x7_1 = _mm256_set1_ps(*x1.add(k_sub + 7));
        let f7_0 = _mm256_cvtepi32_ps(p0);
        acc1_t0_h0 = _mm256_fmadd_ps(f7_0, x7_0, acc1_t0_h0);
        acc1_t1_h0 = _mm256_fmadd_ps(f7_0, x7_1, acc1_t1_h0);
        let f7_1 = _mm256_cvtepi32_ps(p1);
        acc1_t0_h1 = _mm256_fmadd_ps(f7_1, x7_0, acc1_t0_h1);
        acc1_t1_h1 = _mm256_fmadd_ps(f7_1, x7_1, acc1_t1_h1);
    }
    [
        [
            _mm256_add_ps(acc0_t0_h0, acc1_t0_h0),
            _mm256_add_ps(acc0_t0_h1, acc1_t0_h1),
        ],
        [
            _mm256_add_ps(acc0_t1_h0, acc1_t1_h0),
            _mm256_add_ps(acc0_t1_h1, acc1_t1_h1),
        ],
    ]
}

/// Evaluates one `kg` group (`128` K-elements) for one 8-row half (`half * 8`) across `CNT` (`3..=4`)
/// tokens using dual FMA accumulators (`2 * CNT + 4 <= 12` live YMMs -> 0 stack spills on AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn accum_w4a16_g128_half_kg_avx2<const CNT: usize>(
    x_grp_ptrs: &[*const f32; CNT],
    x_bias_vals: &[f32; CNT],
    qw_half_grp: *const u32,
) -> [core::arch::x86_64::__m256; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0: [_; CNT] = std::array::from_fn(|j| _mm256_set1_ps(x_bias_vals[j]));
    let mut acc1 = [_mm256_setzero_ps(); CNT];
    for sub in 0..16 {
        if sub < 12 {
            _mm_prefetch::<_MM_HINT_T0>(qw_half_grp.add((sub + 4) * 16).cast::<i8>());
        }
        let mut p = _mm256_loadu_si256(qw_half_grp.add(sub * 16).cast::<__m256i>());
        let k_sub = sub * 8;
        for nib in 0..7 {
            let f = _mm256_cvtepi32_ps(_mm256_and_si256(p, mask_0f));
            if (nib & 1) == 0 {
                for j in 0..CNT {
                    acc0[j] = _mm256_fmadd_ps(
                        f,
                        _mm256_set1_ps(*x_grp_ptrs[j].add(k_sub + nib)),
                        acc0[j],
                    );
                }
            } else {
                for j in 0..CNT {
                    acc1[j] = _mm256_fmadd_ps(
                        f,
                        _mm256_set1_ps(*x_grp_ptrs[j].add(k_sub + nib)),
                        acc1[j],
                    );
                }
            }
            p = _mm256_srli_epi32(p, 4);
        }
        let f7 = _mm256_cvtepi32_ps(p);
        for j in 0..CNT {
            acc1[j] = _mm256_fmadd_ps(f7, _mm256_set1_ps(*x_grp_ptrs[j].add(k_sub + 7)), acc1[j]);
        }
    }
    std::array::from_fn(|j| _mm256_add_ps(acc0[j], acc1[j]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_w4a16_kg<const CHUNK: usize>(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{__m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm_loadu_si128};
    let k_off = kg * GRP;
    let x_grp: [*const f32; CHUNK] = std::array::from_fn(|j| x_ptrs[j].add(k_off));
    let xb_vals: [f32; CHUNK] = std::array::from_fn(|j| *x_bias_ptrs[j].add(kg));
    let s0 = accum_w4a16_g128_half_kg_avx2::<CHUNK>(&x_grp, &xb_vals, qw_grp);
    let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    for j in 0..CHUNK {
        totals[j][0] = _mm256_fmadd_ps(s0[j], sc0, totals[j][0]);
    }
    let s1 = accum_w4a16_g128_half_kg_avx2::<CHUNK>(&x_grp, &xb_vals, qw_grp.add(8));
    let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    for j in 0..CHUNK {
        totals[j][1] = _mm256_fmadd_ps(s1[j], sc1, totals[j][1]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_w4a16_kg_b2(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_set1_epi32, _mm_loadu_si128,
    };
    let k_off = kg * GRP;
    let mask_0f = _mm256_set1_epi32(0x0F);
    let s = accum_w4a16_g128_tile_kg_b2_avx2(
        x_ptrs[0].add(k_off),
        x_ptrs[1].add(k_off),
        *x_bias_ptrs[0].add(kg),
        *x_bias_ptrs[1].add(kg),
        qw_grp,
        mask_0f,
    );
    let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    totals[0][0] = _mm256_fmadd_ps(s[0][0], sc0, totals[0][0]);
    totals[0][1] = _mm256_fmadd_ps(s[0][1], sc1, totals[0][1]);
    totals[1][0] = _mm256_fmadd_ps(s[1][0], sc0, totals[1][0]);
    totals[1][1] = _mm256_fmadd_ps(s[1][1], sc1, totals[1][1]);
}

/// Single-pass `W4A16_G128` batched tile GEMV for `CNT` in `2..=8`.
///
/// Processes both 8-row halves and all token sub-chunks (`<= 4` tokens each) while each
/// `1 KiB` `kg` weight group stays L1D-resident, eliminating 2-pass strided DRAM reads and
/// inner-loop 16-YMM register spills across `CNT = 2..=8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn gemv_w4a16_g128_tile_batch_avx2<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [[core::arch::x86_64::__m256; 2]; CNT] {
    use core::arch::x86_64::{_mm256_setzero_ps, _mm_prefetch, _MM_HINT_T0};
    let mut totals = [[_mm256_setzero_ps(); 2]; CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let sc_grp = sc_tile.add(kg * 16);
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        match CNT {
            2 => accum_chunk_w4a16_kg_b2(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, &mut totals),
            3 => accum_chunk_w4a16_kg::<3>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, &mut totals),
            4 => accum_chunk_w4a16_kg::<4>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, &mut totals),
            5 => {
                accum_chunk_w4a16_kg::<3>(
                    &x_ptrs[0..3],
                    &x_bias_ptrs[0..3],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[0..3],
                );
                accum_chunk_w4a16_kg_b2(
                    &x_ptrs[3..5],
                    &x_bias_ptrs[3..5],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[3..5],
                );
            }
            6 => {
                accum_chunk_w4a16_kg::<4>(
                    &x_ptrs[0..4],
                    &x_bias_ptrs[0..4],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[0..4],
                );
                accum_chunk_w4a16_kg_b2(
                    &x_ptrs[4..6],
                    &x_bias_ptrs[4..6],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[4..6],
                );
            }
            7 => {
                accum_chunk_w4a16_kg::<4>(
                    &x_ptrs[0..4],
                    &x_bias_ptrs[0..4],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[0..4],
                );
                accum_chunk_w4a16_kg::<3>(
                    &x_ptrs[4..7],
                    &x_bias_ptrs[4..7],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[4..7],
                );
            }
            8 => {
                accum_chunk_w4a16_kg::<4>(
                    &x_ptrs[0..4],
                    &x_bias_ptrs[0..4],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[0..4],
                );
                accum_chunk_w4a16_kg::<4>(
                    &x_ptrs[4..8],
                    &x_bias_ptrs[4..8],
                    kg,
                    qw_grp,
                    sc_grp,
                    &mut totals[4..8],
                );
            }
            _ => {}
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gu_m1_impl(
    x_f32: &[f32],
    x_bias: &[f32],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out: &mut [f32],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    use crate::simd_util::swiglu_f16round_avx2;
    use core::arch::x86_64::_mm256_storeu_ps;
    let num_kg = hidden / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    for nt in tile_begin..tile_end {
        let g = gemv_w4a16_g128_tile_avx2(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let u = gemv_w4a16_g128_tile_avx2(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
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
unsafe fn dn_m1_impl(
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
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let num_kg = inter / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    let rw_v = _mm256_set1_ps(route_weight);
    for nt in tile_begin..tile_end {
        let y = gemv_w4a16_g128_tile_avx2(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            dn_qw.as_ptr().add(nt * qw_s),
            dn_sc.as_ptr().add(nt * sc_s),
            num_kg,
        );
        for (half, &yv) in y.iter().enumerate() {
            let dst = y_accum.as_mut_ptr().add(nt * 16 + half * 8);
            _mm256_storeu_ps(
                dst,
                if accumulate {
                    _mm256_fmadd_ps(yv, rw_v, _mm256_loadu_ps(dst))
                } else {
                    _mm256_mul_ps(yv, rw_v)
                },
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn gu_batch_impl<const CNT: usize>(
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out_ptrs: &mut [&mut [f32]],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    use crate::simd_util::swiglu_f16round_avx2;
    use core::arch::x86_64::_mm256_storeu_ps;
    let num_kg = hidden / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x_ptrs[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    for nt in tile_begin..tile_end {
        let gv = gemv_w4a16_g128_tile_batch_avx2::<CNT>(
            &xp,
            &xbp,
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let uv = gemv_w4a16_g128_tile_batch_avx2::<CNT>(
            &xp,
            &xbp,
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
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
unsafe fn dn_batch_impl<const CNT: usize>(
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    dn_qw: &[u32],
    dn_sc: &[u16],
    y_accum: &mut [f32],
    hidden: usize,
    tile_begin: usize,
    tile_end: usize,
    inter: usize,
) {
    use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let num_kg = inter / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let rws: [_; CNT] = std::array::from_fn(|j| _mm256_set1_ps(route_weights[j]));
    for nt in tile_begin..tile_end {
        let yv = gemv_w4a16_g128_tile_batch_avx2::<CNT>(
            &mp,
            &mbp,
            dn_qw.as_ptr().add(nt * qw_s),
            dn_sc.as_ptr().add(nt * sc_s),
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
