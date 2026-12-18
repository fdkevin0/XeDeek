//! `W4A16_G128` symmetric 4-bit AVX-512, AVX2, and scalar MoE micro-kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w4a16::W4A16G128Spec;

#[cfg(target_arch = "x86_64")]
use crate::kernel_skeleton::accum_half_pair_kg_avx2;
use crate::kernel_skeleton::QuantKernel;

const GRP: usize = W4A16G128Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;

pub(crate) struct W4A16Kernel;

impl QuantKernel for W4A16Kernel {
    const GRP: usize = GRP;
    const U32_PER_GRP: usize = U32_PER_GRP;
    const AVX512_M1_UNROLL: usize = 1;
    const AVX512_BATCH_DN_UNROLL: usize = 1;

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
            for sub in 0..16 {
                let xs = &x_grp[sub * 8..];
                for n_in in 0..16 {
                    let p = qw_grp[sub * 16 + n_in];
                    for (j, &xv) in xs.iter().enumerate().take(8) {
                        acc[n_in] += (((p >> (4 * j)) & 0xF) as f32) * xv;
                    }
                }
            }
            for n_in in 0..16 {
                out[n_in] += acc[n_in] * f16_bits_to_f32(sc_tile[kg * 16 + n_in]);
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
        std::array::from_fn(|i| {
            gemv_w4a16_g128_tile_avx512::<CNT>(
                x_ptrs,
                x_bias_ptrs,
                qw_tiles[i],
                sc_tiles[i],
                num_kg,
            )
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn prefetch_next_kg_avx2(qw_grp: *const u32) {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK] {
        accum_w4a16_g128_half_kg_avx2::<CHUNK>(x_grp_ptrs, x_bias_vals, qw_half_grp)
    }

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
        if CHUNK <= 2 {
            accum_chunk_w4a16_kg_b1_b2::<CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        } else {
            accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        }
    }
}

/// Evaluates one 16-row tile across `CNT` tokens (`CNT == 1` uses dual accumulators `acc`/`acc1`;
/// `CNT > 1` dead-code-eliminates `acc1` at compile time).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let mut acc: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(*x_bias_ptrs[j].add(kg)));
        let mut acc1 = _mm512_setzero_ps();
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        for sub in 0..16 {
            if sub < 12 {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let k_off = kg * GRP + sub * 8;
            for nib in 0..7 {
                let f = _mm512_cvtepi32_ps(_mm512_and_si512(p, mask_0f));
                if CNT == 1 {
                    let xv = _mm512_set1_ps(*x_ptrs[0].add(k_off + nib));
                    if (nib & 1) == 0 {
                        acc[0] = _mm512_fmadd_ps(f, xv, acc[0]);
                    } else {
                        acc1 = _mm512_fmadd_ps(f, xv, acc1);
                    }
                } else {
                    for j in 0..CNT {
                        acc[j] =
                            _mm512_fmadd_ps(f, _mm512_set1_ps(*x_ptrs[j].add(k_off + nib)), acc[j]);
                    }
                }
                p = _mm512_srli_epi32(p, 4);
            }
            let f7 = _mm512_cvtepi32_ps(p);
            if CNT == 1 {
                acc1 = _mm512_fmadd_ps(f7, _mm512_set1_ps(*x_ptrs[0].add(k_off + 7)), acc1);
            } else {
                for j in 0..CNT {
                    acc[j] = _mm512_fmadd_ps(f7, _mm512_set1_ps(*x_ptrs[j].add(k_off + 7)), acc[j]);
                }
            }
        }
        let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_tile.add(kg * 16).cast::<__m256i>()));
        if CNT == 1 {
            totals[0] = _mm512_fmadd_ps(_mm512_add_ps(acc[0], acc1), sc_f, totals[0]);
        } else {
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(acc[j], sc_f, totals[j]);
            }
        }
    }
    totals
}

/// Evaluates both 8-row halves of one `kg` group (`128` K-elements) for `CNT` in `1..=2` tokens
/// simultaneously, amortizing `x` broadcasts across both halves with 0 inner-loop YMM spills
/// (`4 * CNT + 6 <= 14` live YMMs <= 16).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_w4a16_kg_b1_b2<const CNT: usize>(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_srli_epi32, _mm_loadu_si128, _mm_prefetch, _MM_HINT_T0,
    };
    let k_off = kg * GRP;
    let x_grp: [*const f32; CNT] = std::array::from_fn(|t| x_ptrs[t].add(k_off));
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0: [[_; 2]; CNT] = std::array::from_fn(|t| {
        let vb = _mm256_set1_ps(*x_bias_ptrs[t].add(kg));
        [vb, vb]
    });
    let mut acc1 = [[_mm256_setzero_ps(); 2]; CNT];
    for sub in 0..16 {
        if sub < 12 {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
        }
        let mut p0 = _mm256_loadu_si256(qw_grp.add(sub * 16).cast::<__m256i>());
        let mut p1 = _mm256_loadu_si256(qw_grp.add(sub * 16 + 8).cast::<__m256i>());
        let k_sub = sub * 8;
        for nib in 0..7 {
            let f0 = _mm256_cvtepi32_ps(_mm256_and_si256(p0, mask_0f));
            let f1 = _mm256_cvtepi32_ps(_mm256_and_si256(p1, mask_0f));
            if (nib & 1) == 0 {
                for t in 0..CNT {
                    let xv = _mm256_set1_ps(*x_grp[t].add(k_sub + nib));
                    acc0[t][0] = _mm256_fmadd_ps(f0, xv, acc0[t][0]);
                    acc0[t][1] = _mm256_fmadd_ps(f1, xv, acc0[t][1]);
                }
            } else {
                for t in 0..CNT {
                    let xv = _mm256_set1_ps(*x_grp[t].add(k_sub + nib));
                    acc1[t][0] = _mm256_fmadd_ps(f0, xv, acc1[t][0]);
                    acc1[t][1] = _mm256_fmadd_ps(f1, xv, acc1[t][1]);
                }
            }
            p0 = _mm256_srli_epi32(p0, 4);
            p1 = _mm256_srli_epi32(p1, 4);
        }
        let (f7_0, f7_1) = (_mm256_cvtepi32_ps(p0), _mm256_cvtepi32_ps(p1));
        for t in 0..CNT {
            let x7 = _mm256_set1_ps(*x_grp[t].add(k_sub + 7));
            acc1[t][0] = _mm256_fmadd_ps(f7_0, x7, acc1[t][0]);
            acc1[t][1] = _mm256_fmadd_ps(f7_1, x7, acc1[t][1]);
        }
    }
    let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    for t in 0..CNT {
        totals[t][0] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][0], acc1[t][0]), sc0, totals[t][0]);
        totals[t][1] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][1], acc1[t][1]), sc1, totals[t][1]);
    }
}

/// Evaluates one `kg` group (`128` K-elements) for one 8-row half across `CNT` (`3..=4`) tokens
/// using dual FMA accumulators (`2 * CNT + 4 <= 12` live YMMs -> 0 stack spills on AVX2).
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

#[cfg(test)]
mod tests {
    use super::W4A16Kernel;
    use crate::kernel_skeleton::assert_batch_len_1_and_9_parity;

    #[test]
    fn batch_w4a16_handles_len_1_and_len_9_consistently_across_isas() {
        assert_batch_len_1_and_9_parity::<W4A16Kernel>(0x9999_9999, -8.0);
    }
}
