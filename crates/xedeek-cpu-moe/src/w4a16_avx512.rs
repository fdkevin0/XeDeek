//! `W4A16_G128` symmetric 4-bit AVX-512, AVX2, and scalar MoE micro-kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w4a16::W4A16G128Spec;

#[cfg(target_arch = "x86_64")]
use crate::kernel_skeleton::accum_half_pair_kg_avx2;
use crate::kernel_skeleton::{export_moe_format_fns, QuantKernel};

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
    unsafe fn gemv_ntiles_avx512<const N: usize>(
        x_f32: *const f32,
        x_bias: *const f32,
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [core::arch::x86_64::__m512; N] {
        std::array::from_fn(|i| {
            gemv_w4a16_g128_tile_avx512(x_f32, x_bias, qw_tiles[i], sc_tiles[i], num_kg)
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn gemv_ntiles_batch_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N] {
        std::array::from_fn(|i| {
            gemv_w4a16_g128_tile_batch_avx512::<CNT>(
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
    unsafe fn gemv_tile_m1_avx2(
        x_f32: *const f32,
        x_bias: *const f32,
        qw_tile: *const u32,
        sc_tile: *const u16,
        num_kg: usize,
    ) -> [core::arch::x86_64::__m256; 2] {
        gemv_w4a16_g128_tile_avx2(x_f32, x_bias, qw_tile, sc_tile, num_kg)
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
        if CHUNK == 2 {
            accum_chunk_w4a16_kg_b2(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        } else {
            accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        }
    }
}

export_moe_format_fns!(
    W4A16Kernel,
    "W4A16_G128",
    moe_gate_up_swiglu_w4a16,
    moe_down_w4a16,
    moe_gate_up_swiglu_batch_w4a16,
    moe_down_batch_w4a16
);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_avx512(
    x_f32: *const f32,
    x_bias: *const f32,
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut total = _mm512_setzero_ps();
    for kg in 0..num_kg {
        let (qw_grp, x_grp) = (qw_tile.add(kg * U32_PER_GRP), x_f32.add(kg * GRP));
        let (mut acc0, mut acc1) = (_mm512_set1_ps(*x_bias.add(kg)), _mm512_setzero_ps());
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        for sub in 0..16 {
            if sub < 12 {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let xs = x_grp.add(sub * 8);
            for nib in 0..7 {
                let f = _mm512_cvtepi32_ps(_mm512_and_si512(p, mask_0f));
                if (nib & 1) == 0 {
                    acc0 = _mm512_fmadd_ps(f, _mm512_set1_ps(*xs.add(nib)), acc0);
                } else {
                    acc1 = _mm512_fmadd_ps(f, _mm512_set1_ps(*xs.add(nib)), acc1);
                }
                p = _mm512_srli_epi32(p, 4);
            }
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(*xs.add(7)), acc1);
        }
        let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_tile.add(kg * 16).cast::<__m256i>()));
        total = _mm512_fmadd_ps(_mm512_add_ps(acc0, acc1), sc_f, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_batch_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let mut acc: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(*x_bias_ptrs[j].add(kg)));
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
                for j in 0..CNT {
                    acc[j] =
                        _mm512_fmadd_ps(f, _mm512_set1_ps(*x_ptrs[j].add(k_off + nib)), acc[j]);
                }
                p = _mm512_srli_epi32(p, 4);
            }
            let f7 = _mm512_cvtepi32_ps(p);
            for j in 0..CNT {
                acc[j] = _mm512_fmadd_ps(f7, _mm512_set1_ps(*x_ptrs[j].add(k_off + 7)), acc[j]);
            }
        }
        let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_tile.add(kg * 16).cast::<__m256i>()));
        for j in 0..CNT {
            totals[j] = _mm512_fmadd_ps(acc[j], sc_f, totals[j]);
        }
    }
    totals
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
unsafe fn accum_chunk_w4a16_kg_b2(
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
    let (x0, x1) = (x_ptrs[0].add(k_off), x_ptrs[1].add(k_off));
    let mask_0f = _mm256_set1_epi32(0x0F);
    let (vb0, vb1) = (
        _mm256_set1_ps(*x_bias_ptrs[0].add(kg)),
        _mm256_set1_ps(*x_bias_ptrs[1].add(kg)),
    );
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
            let f1 = _mm256_cvtepi32_ps(_mm256_and_si256(p1, mask_0f));
            if (nib & 1) == 0 {
                acc0_t0_h0 = _mm256_fmadd_ps(f0, xv0, acc0_t0_h0);
                acc0_t1_h0 = _mm256_fmadd_ps(f0, xv1, acc0_t1_h0);
                acc0_t0_h1 = _mm256_fmadd_ps(f1, xv0, acc0_t0_h1);
                acc0_t1_h1 = _mm256_fmadd_ps(f1, xv1, acc0_t1_h1);
            } else {
                acc1_t0_h0 = _mm256_fmadd_ps(f0, xv0, acc1_t0_h0);
                acc1_t1_h0 = _mm256_fmadd_ps(f0, xv1, acc1_t1_h0);
                acc1_t0_h1 = _mm256_fmadd_ps(f1, xv0, acc1_t0_h1);
                acc1_t1_h1 = _mm256_fmadd_ps(f1, xv1, acc1_t1_h1);
            }
            p0 = _mm256_srli_epi32(p0, 4);
            p1 = _mm256_srli_epi32(p1, 4);
        }
        let (x7_0, x7_1) = (
            _mm256_set1_ps(*x0.add(k_sub + 7)),
            _mm256_set1_ps(*x1.add(k_sub + 7)),
        );
        let (f7_0, f7_1) = (_mm256_cvtepi32_ps(p0), _mm256_cvtepi32_ps(p1));
        acc1_t0_h0 = _mm256_fmadd_ps(f7_0, x7_0, acc1_t0_h0);
        acc1_t1_h0 = _mm256_fmadd_ps(f7_0, x7_1, acc1_t1_h0);
        acc1_t0_h1 = _mm256_fmadd_ps(f7_1, x7_0, acc1_t0_h1);
        acc1_t1_h1 = _mm256_fmadd_ps(f7_1, x7_1, acc1_t1_h1);
    }
    let sc0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    let sc1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    totals[0][0] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t0_h0, acc1_t0_h0), sc0, totals[0][0]);
    totals[0][1] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t0_h1, acc1_t0_h1), sc1, totals[0][1]);
    totals[1][0] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t1_h0, acc1_t1_h0), sc0, totals[1][0]);
    totals[1][1] = _mm256_fmadd_ps(_mm256_add_ps(acc0_t1_h1, acc1_t1_h1), sc1, totals[1][1]);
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
