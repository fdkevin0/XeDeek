//! `W3A16_G64` (2+1 split-plane, 3.250 bpw) AVX-512, AVX2, and scalar MoE micro-kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w3a16::W3A16G64Spec;

use crate::kernel_skeleton::QuantKernel;

const GRP: usize = W3A16G64Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W3A16G64Spec::U32_PER_TILE_GROUP;

pub(crate) struct W3A16Kernel<const PREFILL: bool = false>;

impl<const PREFILL: bool> QuantKernel for W3A16Kernel<PREFILL> {
    const PREFILL: bool = PREFILL;
    const GRP: usize = GRP;
    const U32_PER_GRP: usize = U32_PER_GRP;
    const AVX512_M1_UNROLL: usize = 4;
    const AVX512_BATCH_DN_UNROLL: usize = 2;

    fn gemv_tile_scalar(
        x_f32: &[f32],
        x_bias: &[f32],
        qw_tile: &[u32],
        sc_tile: &[u16],
        num_kg: usize,
    ) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for kg in 0..num_kg {
            let (qw_grp, x_grp) = (&qw_tile[kg * U32_PER_GRP..], &x_f32[kg * GRP..]);
            let mut acc = [x_bias[kg]; 16];
            for q in 0..2 {
                for p_in_q in 0..2 {
                    let p = q * 2 + p_in_q;
                    let (xs, hi_shift) = (&x_grp[p * 16..], p_in_q * 16);
                    for r in 0..16 {
                        let lo_w = qw_grp[p * 16 + r];
                        let hi_w = qw_grp[64 + q * 16 + r] >> hi_shift;
                        for (j, &xv) in xs.iter().enumerate().take(16) {
                            let u = ((lo_w >> (2 * j)) & 3) | (((hi_w >> j) & 1) << 2);
                            acc[r] += (u as f32) * xv;
                        }
                    }
                }
            }
            for r in 0..16 {
                out[r] += acc[r] * f16_bits_to_f32(sc_tile[kg * 16 + r]);
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn gemv_ntiles_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N] {
        gemv_w3a16_g64_ntiles_avx512::<N, CNT, PREFILL>(
            x_ptrs,
            x_bias_ptrs,
            qw_tiles,
            sc_tiles,
            num_kg,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn prefetch_next_kg_avx2(qw_grp: *const u32) {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let nxt = qw_grp.add(U32_PER_GRP).cast::<i8>();
        _mm_prefetch::<_MM_HINT_T0>(nxt);
        _mm_prefetch::<_MM_HINT_T0>(nxt.add(128));
        _mm_prefetch::<_MM_HINT_T0>(nxt.add(256));
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK] {
        accum_w3a16_g64_half_kg_avx2::<CHUNK, PREFILL>(x_grp_ptrs, x_bias_vals, qw_half_grp)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn w3_lut_consts_avx512() -> [core::arch::x86_64::__m512; 6] {
    use core::arch::x86_64::_mm512_setr_ps;
    [
        _mm512_setr_ps(
            0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3.,
        ),
        _mm512_setr_ps(
            0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.,
        ),
        _mm512_setr_ps(
            0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4.,
        ),
        _mm512_setr_ps(
            0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4.,
        ),
        _mm512_setr_ps(
            0., 0., 0., 0., 4., 4., 4., 4., 0., 0., 0., 0., 4., 4., 4., 4.,
        ),
        _mm512_setr_ps(
            0., 0., 0., 0., 0., 0., 0., 0., 4., 4., 4., 4., 4., 4., 4., 4.,
        ),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn w3_lo_lut_avx512(
    c: &[core::arch::x86_64::__m512; 6],
    x0: f32,
    x1: f32,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{_mm512_fmadd_ps, _mm512_mul_ps, _mm512_set1_ps};
    _mm512_fmadd_ps(
        c[0],
        _mm512_set1_ps(x0),
        _mm512_mul_ps(c[1], _mm512_set1_ps(x1)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn w3_hi_lut_avx512(
    c: &[core::arch::x86_64::__m512; 6],
    xs: *const f32,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{_mm512_add_ps, _mm512_fmadd_ps, _mm512_mul_ps, _mm512_set1_ps};
    _mm512_add_ps(
        _mm512_fmadd_ps(
            c[2],
            _mm512_set1_ps(*xs),
            _mm512_mul_ps(c[3], _mm512_set1_ps(*xs.add(1))),
        ),
        _mm512_fmadd_ps(
            c[4],
            _mm512_set1_ps(*xs.add(2)),
            _mm512_mul_ps(c[5], _mm512_set1_ps(*xs.add(3))),
        ),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn w3_prefetch_tiles(qw_tiles: &[*const u32], next_off: usize) {
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    for &tile in qw_tiles {
        let nxt = tile.add(next_off).cast::<i8>();
        _mm_prefetch::<_MM_HINT_T0>(nxt);
        _mm_prefetch::<_MM_HINT_T0>(nxt.add(128));
        _mm_prefetch::<_MM_HINT_T0>(nxt.add(256));
    }
}

/// Keep the same pairwise sums for single and shared experts during verification.
/// Changing this reduction tree can flip FP16 rounding after the projection.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[expect(
    clippy::too_many_lines,
    reason = "hot AVX-512 microkernel kept monolithic to preserve ZMM register allocation"
)]
#[inline]
unsafe fn gemv_w3a16_g64_ntiles_avx512<
    const N_TILES: usize,
    const CNT: usize,
    const PREFILL: bool,
>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tiles: [*const u32; N_TILES],
    sc_tiles: [*const u16; N_TILES],
    num_kg: usize,
) -> [[core::arch::x86_64::__m512; CNT]; N_TILES] {
    use core::arch::x86_64::{
        __m256i, __m512, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps,
        _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_permutexvar_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_setzero_si512, _mm512_srli_epi32,
    };
    let split = !PREFILL || CNT == 1;
    // Give the two independent sums separate registers. Selecting the
    // accumulator by loop parity spills them on wider verification groups.
    let stride = if split { 2 } else { 1 };
    let advance = |v| {
        if split {
            _mm512_srli_epi32(v, 8)
        } else {
            _mm512_srli_epi32(v, 4)
        }
    };
    let c = w3_lut_consts_avx512();
    let mut totals = [[_mm512_setzero_ps(); CNT]; N_TILES];
    for kg in 0..num_kg {
        let (grp_off, k_grp_off) = (kg * U32_PER_GRP, kg * GRP);
        if kg + 1 < num_kg {
            w3_prefetch_tiles(&qw_tiles, grp_off + U32_PER_GRP);
        }
        let mut acc: [[__m512; CNT]; N_TILES] = std::array::from_fn(|_| {
            std::array::from_fn(|t| _mm512_set1_ps(*x_bias_ptrs[t].add(kg)))
        });
        let mut acc1 = [[_mm512_setzero_ps(); CNT]; N_TILES];
        let (mut lo, mut hi) = (
            [_mm512_setzero_si512(); N_TILES],
            [_mm512_setzero_si512(); N_TILES],
        );
        for p in 0..4 {
            for tl in 0..N_TILES {
                lo[tl] = _mm512_loadu_si512(qw_tiles[tl].add(grp_off + p * 16).cast::<__m512i>());
            }
            let k_off = k_grp_off + p * 16;
            for n in (0..8).step_by(stride) {
                for t in 0..CNT {
                    let even = w3_lo_lut_avx512(
                        &c,
                        *x_ptrs[t].add(k_off + 2 * n),
                        *x_ptrs[t].add(k_off + 2 * n + 1),
                    );
                    for tl in 0..N_TILES {
                        acc[tl][t] = _mm512_add_ps(acc[tl][t], _mm512_permutexvar_ps(lo[tl], even));
                    }
                    if split {
                        let odd = w3_lo_lut_avx512(
                            &c,
                            *x_ptrs[t].add(k_off + 2 * n + 2),
                            *x_ptrs[t].add(k_off + 2 * n + 3),
                        );
                        for tl in 0..N_TILES {
                            acc1[tl][t] = _mm512_add_ps(
                                acc1[tl][t],
                                _mm512_permutexvar_ps(_mm512_srli_epi32(lo[tl], 4), odd),
                            );
                        }
                    }
                }
                for v in &mut lo {
                    *v = advance(*v);
                }
            }
        }
        for q in 0..2 {
            for tl in 0..N_TILES {
                hi[tl] =
                    _mm512_loadu_si512(qw_tiles[tl].add(grp_off + 64 + q * 16).cast::<__m512i>());
            }
            let k_off = k_grp_off + q * 32;
            for n in (0..8).step_by(stride) {
                for t in 0..CNT {
                    let even = w3_hi_lut_avx512(&c, x_ptrs[t].add(k_off + 4 * n));
                    for tl in 0..N_TILES {
                        acc[tl][t] = _mm512_add_ps(acc[tl][t], _mm512_permutexvar_ps(hi[tl], even));
                    }
                    if split {
                        let odd = w3_hi_lut_avx512(&c, x_ptrs[t].add(k_off + 4 * n + 4));
                        for tl in 0..N_TILES {
                            acc1[tl][t] = _mm512_add_ps(
                                acc1[tl][t],
                                _mm512_permutexvar_ps(_mm512_srli_epi32(hi[tl], 4), odd),
                            );
                        }
                    }
                }
                for v in &mut hi {
                    *v = advance(*v);
                }
            }
        }
        for tl in 0..N_TILES {
            let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(
                sc_tiles[tl].add(kg * 16).cast::<__m256i>(),
            ));
            for t in 0..CNT {
                let sums = if split {
                    _mm512_add_ps(acc[tl][t], acc1[tl][t])
                } else {
                    acc[tl][t]
                };
                totals[tl][t] = _mm512_fmadd_ps(sums, sc_f, totals[tl][t]);
            }
        }
    }
    totals
}

/// Only prefill retains the original single sum for full AVX2 chunks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn accum_w3a16_g64_half_kg_avx2<const CNT: usize, const PREFILL: bool>(
    x_grp_ptrs: &[*const f32; CNT],
    x_bias_vals: &[f32; CNT],
    qw_half_grp: *const u32,
) -> [core::arch::x86_64::__m256; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_slli_epi32, _mm256_srli_epi32,
    };
    let split = !PREFILL || CNT < 4;
    let mask_3 = _mm256_set1_epi32(3);
    let mask_4 = _mm256_set1_epi32(4);
    let mut acc0: [_; CNT] = std::array::from_fn(|t| _mm256_set1_ps(x_bias_vals[t]));
    let mut acc1 = [_mm256_setzero_ps(); CNT];
    for q in 0..2 {
        for sub in 0..2 {
            let p = q * 2 + sub;
            let mut lo = _mm256_loadu_si256(qw_half_grp.add(p * 16).cast::<__m256i>());
            let hi_raw = _mm256_loadu_si256(qw_half_grp.add(64 + q * 16).cast::<__m256i>());
            let mut hi = if sub == 0 {
                _mm256_slli_epi32(hi_raw, 2)
            } else {
                _mm256_srli_epi32(hi_raw, 14)
            };
            let k_sub = p * 16;
            for n in (0..16).step_by(2) {
                let even = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_and_si256(lo, mask_3),
                    _mm256_and_si256(hi, mask_4),
                ));
                for t in 0..CNT {
                    acc0[t] = _mm256_fmadd_ps(
                        even,
                        _mm256_set1_ps(*x_grp_ptrs[t].add(k_sub + n)),
                        acc0[t],
                    );
                }
                let odd = _mm256_cvtepi32_ps(_mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi32(lo, 2), mask_3),
                    _mm256_and_si256(_mm256_srli_epi32(hi, 1), mask_4),
                ));
                let sums = if split { &mut acc1 } else { &mut acc0 };
                for t in 0..CNT {
                    sums[t] = _mm256_fmadd_ps(
                        odd,
                        _mm256_set1_ps(*x_grp_ptrs[t].add(k_sub + n + 1)),
                        sums[t],
                    );
                }
                lo = _mm256_srli_epi32(lo, 4);
                hi = _mm256_srli_epi32(hi, 2);
            }
        }
    }
    if split {
        std::array::from_fn(|t| _mm256_add_ps(acc0[t], acc1[t]))
    } else {
        acc0
    }
}

#[cfg(test)]
mod tests {
    use super::W3A16Kernel;
    use crate::kernel_skeleton::assert_batch_len_1_and_9_parity;

    #[test]
    fn batch_w3a16_handles_len_1_and_len_9_consistently_across_isas() {
        assert_batch_len_1_and_9_parity::<W3A16Kernel>(0xFFFF_FFFF, -4.0);
    }
}
