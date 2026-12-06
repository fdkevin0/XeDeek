//! `W3A16_G64` (2+1 split-plane, 3.250 bpw) AVX2 + FMA + F16C MoE kernels (Zen 2 / EPYC 7532).

use xedeek_core::quant::w3a16::W3A16G64Spec;

const GRP: usize = W3A16G64Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W3A16G64Spec::U32_PER_TILE_GROUP;

/// Evaluates `W3A16_G64` tile-interleaved `gate_up + SwiGLU` using AVX2+FMA+F16C.
pub fn moe_gate_up_swiglu_w3a16_avx2(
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

/// Evaluates `W3A16_G64` `down_proj` using AVX2+FMA+F16C and writes/accumulates into `y_accum`.
pub fn moe_down_w3a16_avx2(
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
macro_rules! dispatch_batch_le4 {
    ($len:expr, $fn:ident, $($arg:expr),+) => {
        match $len {
            2 => $fn::<2>($($arg),+),
            3 => $fn::<3>($($arg),+),
            4 => $fn::<4>($($arg),+),
            _ => {}
        }
    };
}

/// Evaluates batched (`2..=8`) `W3A16_G64` `gate_up + SwiGLU` directly into disjoint row slices.
pub(crate) fn moe_gate_up_swiglu_batch_w3a16_avx2_slices(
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
        let mut off = 0;
        while off < len {
            let rem = len - off;
            let take = if rem > 4 {
                if rem == 5 {
                    3
                } else {
                    4
                }
            } else {
                rem
            };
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
                };
            } else {
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`), `take` in `2..=4`.
                unsafe {
                    dispatch_batch_le4!(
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

/// Evaluates batched (`2..=8`) `W3A16_G64` `down_proj` using AVX2+FMA+F16C.
pub fn moe_down_batch_w3a16_avx2(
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
        let mut off = 0;
        while off < len {
            let rem = len - off;
            let take = if rem > 4 {
                if rem == 5 {
                    3
                } else {
                    4
                }
            } else {
                rem
            };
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
                // SAFETY: Caller verified `CpuMoeIsa::Avx2` (`avx2 + f16c + fma`), `take` in `2..=4`.
                unsafe {
                    dispatch_batch_le4!(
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
#[inline(never)]
unsafe fn gemv_w3a16_g64_nhalves_avx2<const N_HALVES: usize>(
    x_f32: *const f32,
    x_bias: *const f32,
    qw_halves: [*const u32; N_HALVES],
    sc_halves: [*const u16; N_HALVES],
    num_kg: usize,
) -> [core::arch::x86_64::__m256; N_HALVES] {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_srli_epi32,
        _mm_loadu_si128, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_3 = _mm256_set1_epi32(3);
    let mask_4 = _mm256_set1_epi32(4);

    let mut totals = [_mm256_setzero_ps(); N_HALVES];
    for kg in 0..num_kg {
        let (grp_off, x_grp) = (kg * U32_PER_GRP, x_f32.add(kg * GRP));
        if kg + 1 < num_kg {
            for &half_p in &qw_halves {
                let nxt = half_p.add(grp_off + U32_PER_GRP).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(nxt);
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(128));
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(256));
            }
        }
        let mut acc0 = [_mm256_set1_ps(*x_bias.add(kg)); N_HALVES];
        let mut acc1 = [_mm256_setzero_ps(); N_HALVES];
        let (mut lo, mut hi_sh) = (
            [_mm256_setzero_si256(); N_HALVES],
            [_mm256_setzero_si256(); N_HALVES],
        );
        for q in 0..2 {
            for sub in 0..2 {
                let p = q * 2 + sub;
                for tl in 0..N_HALVES {
                    lo[tl] =
                        _mm256_loadu_si256(qw_halves[tl].add(grp_off + p * 16).cast::<__m256i>());
                    let hi = _mm256_loadu_si256(
                        qw_halves[tl].add(grp_off + 64 + q * 16).cast::<__m256i>(),
                    );
                    hi_sh[tl] = if sub == 0 {
                        _mm256_slli_epi32(hi, 2)
                    } else {
                        _mm256_srli_epi32(hi, 14)
                    };
                }
                let xs = x_grp.add(p * 16);
                for n in 0..16 {
                    let xv = _mm256_set1_ps(*xs.add(n));
                    for tl in 0..N_HALVES {
                        let w_i = _mm256_or_si256(
                            _mm256_and_si256(lo[tl], mask_3),
                            _mm256_and_si256(hi_sh[tl], mask_4),
                        );
                        let w_f = _mm256_cvtepi32_ps(w_i);
                        if (n & 1) == 0 {
                            acc0[tl] = _mm256_fmadd_ps(w_f, xv, acc0[tl]);
                        } else {
                            acc1[tl] = _mm256_fmadd_ps(w_f, xv, acc1[tl]);
                        }
                        if n < 15 {
                            lo[tl] = _mm256_srli_epi32(lo[tl], 2);
                            hi_sh[tl] = _mm256_srli_epi32(hi_sh[tl], 1);
                        }
                    }
                }
            }
        }
        for tl in 0..N_HALVES {
            let sc_f = _mm256_cvtph_ps(_mm_loadu_si128(
                sc_halves[tl].add(kg * 16).cast::<__m128i>(),
            ));
            totals[tl] = _mm256_fmadd_ps(_mm256_add_ps(acc0[tl], acc1[tl]), sc_f, totals[tl]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn gemv_w3a16_g64_tile_batch2_avx2(
    x_ptrs: &[*const f32; 2],
    x_bias_ptrs: &[*const f32; 2],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [[core::arch::x86_64::__m256; 2]; 2] {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_slli_epi32, _mm256_srli_epi32, _mm_loadu_si128, _mm_prefetch,
        _MM_HINT_T0,
    };
    let mask_3 = _mm256_set1_epi32(3);
    let mask_4 = _mm256_set1_epi32(4);
    // `totals[token][half]`
    let mut totals = [[_mm256_setzero_ps(); 2]; 2];
    for kg in 0..num_kg {
        let (grp_off, k_grp_off) = (kg * U32_PER_GRP, kg * GRP);
        if kg + 1 < num_kg {
            let nxt = qw_tile.add(grp_off + U32_PER_GRP).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(nxt);
            _mm_prefetch::<_MM_HINT_T0>(nxt.add(128));
            _mm_prefetch::<_MM_HINT_T0>(nxt.add(256));
        }
        let xb0 = _mm256_set1_ps(*x_bias_ptrs[0].add(kg));
        let xb1 = _mm256_set1_ps(*x_bias_ptrs[1].add(kg));
        // Process both halves within the same `kg` group (384B weights + 512B activations stay
        // L1D-resident) with 4 live dual accumulators + 4 totals = <=15 YMMs live (0 spills).
        for half in 0..2 {
            let mut acc0_t0 = xb0;
            let mut acc1_t0 = _mm256_setzero_ps();
            let mut acc0_t1 = xb1;
            let mut acc1_t1 = _mm256_setzero_ps();
            for q in 0..2 {
                for sub in 0..2 {
                    let p = q * 2 + sub;
                    let mut lo = _mm256_loadu_si256(
                        qw_tile.add(grp_off + p * 16 + half * 8).cast::<__m256i>(),
                    );
                    let hi_raw = _mm256_loadu_si256(
                        qw_tile
                            .add(grp_off + 64 + q * 16 + half * 8)
                            .cast::<__m256i>(),
                    );
                    let mut hi = if sub == 0 {
                        _mm256_slli_epi32(hi_raw, 2)
                    } else {
                        _mm256_srli_epi32(hi_raw, 14)
                    };
                    let k_off = k_grp_off + p * 16;
                    for n in 0..16 {
                        let w_f = _mm256_cvtepi32_ps(_mm256_or_si256(
                            _mm256_and_si256(lo, mask_3),
                            _mm256_and_si256(hi, mask_4),
                        ));
                        let xv0 = _mm256_set1_ps(*x_ptrs[0].add(k_off + n));
                        let xv1 = _mm256_set1_ps(*x_ptrs[1].add(k_off + n));
                        if (n & 1) == 0 {
                            acc0_t0 = _mm256_fmadd_ps(w_f, xv0, acc0_t0);
                            acc0_t1 = _mm256_fmadd_ps(w_f, xv1, acc0_t1);
                        } else {
                            acc1_t0 = _mm256_fmadd_ps(w_f, xv0, acc1_t0);
                            acc1_t1 = _mm256_fmadd_ps(w_f, xv1, acc1_t1);
                        }
                        if n < 15 {
                            lo = _mm256_srli_epi32(lo, 2);
                            hi = _mm256_srli_epi32(hi, 1);
                        }
                    }
                }
            }
            let sc = _mm256_cvtph_ps(_mm_loadu_si128(
                sc_tile.add(kg * 16 + half * 8).cast::<__m128i>(),
            ));
            totals[0][half] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t0, acc1_t0), sc, totals[0][half]);
            totals[1][half] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t1, acc1_t1), sc, totals[1][half]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn gemv_w3a16_g64_half_batch_avx2<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    half: usize,
    num_kg: usize,
) -> [core::arch::x86_64::__m256; CNT] {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_slli_epi32, _mm256_srli_epi32, _mm_loadu_si128, _mm_prefetch,
        _MM_HINT_T0,
    };
    let mask_3 = _mm256_set1_epi32(3);
    let mask_4 = _mm256_set1_epi32(4);
    let mut totals = [_mm256_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let (grp_off, k_grp_off) = (kg * U32_PER_GRP, kg * GRP);
        if kg + 1 < num_kg {
            let nxt = qw_tile.add(grp_off + U32_PER_GRP + half * 8).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(nxt);
            _mm_prefetch::<_MM_HINT_T0>(nxt.add(128));
            _mm_prefetch::<_MM_HINT_T0>(nxt.add(256));
        }
        let mut acc0: [_; CNT] = std::array::from_fn(|t| _mm256_set1_ps(*x_bias_ptrs[t].add(kg)));
        let mut acc1 = [_mm256_setzero_ps(); CNT];
        for q in 0..2 {
            for sub in 0..2 {
                let p = q * 2 + sub;
                let mut lo =
                    _mm256_loadu_si256(qw_tile.add(grp_off + p * 16 + half * 8).cast::<__m256i>());
                let hi = _mm256_loadu_si256(
                    qw_tile
                        .add(grp_off + 64 + q * 16 + half * 8)
                        .cast::<__m256i>(),
                );
                let mut hi_sh = if sub == 0 {
                    _mm256_slli_epi32(hi, 2)
                } else {
                    _mm256_srli_epi32(hi, 14)
                };
                let k_off = k_grp_off + p * 16;
                for n in 0..16 {
                    // Dequantize 3-bit weight once across all `CNT` tokens (no repeated `vpermps` LUT).
                    let w_i = _mm256_or_si256(
                        _mm256_and_si256(lo, mask_3),
                        _mm256_and_si256(hi_sh, mask_4),
                    );
                    let w_f = _mm256_cvtepi32_ps(w_i);
                    if CNT <= 3 && (n & 1) == 1 {
                        for t in 0..CNT {
                            acc1[t] = _mm256_fmadd_ps(
                                w_f,
                                _mm256_set1_ps(*x_ptrs[t].add(k_off + n)),
                                acc1[t],
                            );
                        }
                    } else {
                        for t in 0..CNT {
                            acc0[t] = _mm256_fmadd_ps(
                                w_f,
                                _mm256_set1_ps(*x_ptrs[t].add(k_off + n)),
                                acc0[t],
                            );
                        }
                    }
                    if n < 15 {
                        lo = _mm256_srli_epi32(lo, 2);
                        hi_sh = _mm256_srli_epi32(hi_sh, 1);
                    }
                }
            }
        }
        let sc_f = _mm256_cvtph_ps(_mm_loadu_si128(
            sc_tile.add(kg * 16 + half * 8).cast::<__m128i>(),
        ));
        for t in 0..CNT {
            let sum = if CNT <= 3 {
                _mm256_add_ps(acc0[t], acc1[t])
            } else {
                acc0[t]
            };
            totals[t] = _mm256_fmadd_ps(sum, sc_f, totals[t]);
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
        let gq = gu_qw.as_ptr().add((2 * nt) * qw_s);
        let uq = gu_qw.as_ptr().add((2 * nt + 1) * qw_s);
        let gs = gu_sc.as_ptr().add((2 * nt) * sc_s);
        let us = gu_sc.as_ptr().add((2 * nt + 1) * sc_s);
        let g_outs = gemv_w3a16_g64_nhalves_avx2::<2>(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            [gq, gq.add(8)],
            [gs, gs.add(8)],
            num_kg,
        );
        let u_outs = gemv_w3a16_g64_nhalves_avx2::<2>(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            [uq, uq.add(8)],
            [us, us.add(8)],
            num_kg,
        );
        _mm256_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx2(g_outs[0], u_outs[0]),
        );
        _mm256_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16 + 8),
            swiglu_f16round_avx2(g_outs[1], u_outs[1]),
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
        let q0 = dn_qw.as_ptr().add(nt * qw_s);
        let s0 = dn_sc.as_ptr().add(nt * sc_s);
        let outs = gemv_w3a16_g64_nhalves_avx2::<2>(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            [q0, q0.add(8)],
            [s0, s0.add(8)],
            num_kg,
        );
        for (half, &yv) in outs.iter().enumerate() {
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
    if CNT == 2 {
        let xp = [x_ptrs[0].as_ptr(), x_ptrs[1].as_ptr()];
        let xbp = [xb_ptrs[0].as_ptr(), xb_ptrs[1].as_ptr()];
        let mp = [mid_out_ptrs[0].as_mut_ptr(), mid_out_ptrs[1].as_mut_ptr()];
        for nt in tile_begin..tile_end {
            let gv = gemv_w3a16_g64_tile_batch2_avx2(
                &xp,
                &xbp,
                gu_qw.as_ptr().add((2 * nt) * qw_s),
                gu_sc.as_ptr().add((2 * nt) * sc_s),
                num_kg,
            );
            let uv = gemv_w3a16_g64_tile_batch2_avx2(
                &xp,
                &xbp,
                gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
                gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
                num_kg,
            );
            for j in 0..2 {
                _mm256_storeu_ps(mp[j].add(nt * 16), swiglu_f16round_avx2(gv[j][0], uv[j][0]));
                _mm256_storeu_ps(
                    mp[j].add(nt * 16 + 8),
                    swiglu_f16round_avx2(gv[j][1], uv[j][1]),
                );
            }
        }
        return;
    }
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x_ptrs[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    for nt in tile_begin..tile_end {
        for half in 0..2 {
            let gv = gemv_w3a16_g64_half_batch_avx2::<CNT>(
                &xp,
                &xbp,
                gu_qw.as_ptr().add((2 * nt) * qw_s),
                gu_sc.as_ptr().add((2 * nt) * sc_s),
                half,
                num_kg,
            );
            let uv = gemv_w3a16_g64_half_batch_avx2::<CNT>(
                &xp,
                &xbp,
                gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
                gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
                half,
                num_kg,
            );
            for j in 0..CNT {
                _mm256_storeu_ps(
                    mp[j].add(nt * 16 + half * 8),
                    swiglu_f16round_avx2(gv[j], uv[j]),
                );
            }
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
    if CNT == 2 {
        let mp = [mid_ptrs[0].as_ptr(), mid_ptrs[1].as_ptr()];
        let mbp = [midb_ptrs[0].as_ptr(), midb_ptrs[1].as_ptr()];
        let rw0 = _mm256_set1_ps(route_weights[0]);
        let rw1 = _mm256_set1_ps(route_weights[1]);
        let rws = [rw0, rw1];
        for nt in tile_begin..tile_end {
            let yv = gemv_w3a16_g64_tile_batch2_avx2(
                &mp,
                &mbp,
                dn_qw.as_ptr().add(nt * qw_s),
                dn_sc.as_ptr().add(nt * sc_s),
                num_kg,
            );
            for j in 0..2 {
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
        return;
    }
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    for nt in tile_begin..tile_end {
        for half in 0..2 {
            let yv = gemv_w3a16_g64_half_batch_avx2::<CNT>(
                &mp,
                &mbp,
                dn_qw.as_ptr().add(nt * qw_s),
                dn_sc.as_ptr().add(nt * sc_s),
                half,
                num_kg,
            );
            for j in 0..CNT {
                let dst = y_accum
                    .as_mut_ptr()
                    .add(token_indices[j] * hidden + nt * 16 + half * 8);
                _mm256_storeu_ps(
                    dst,
                    _mm256_fmadd_ps(
                        yv[j],
                        _mm256_set1_ps(route_weights[j]),
                        _mm256_loadu_ps(dst),
                    ),
                );
            }
        }
    }
}
