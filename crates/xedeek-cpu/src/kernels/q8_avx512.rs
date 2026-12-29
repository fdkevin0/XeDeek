//! Native `Q8_0` group-128 tiled (`Q8G128Spec`) AVX-512 BF16, AVX-512F, AVX2, and scalar CPU
//! micro-kernels matching Intel Arc ESIMD layouts with zero weight transposing.

use xedeek_core::quant::q8::Q8G128Spec;

#[cfg(target_arch = "x86_64")]
use crate::kernel_skeleton::accum_half_pair_kg_avx2;
use crate::kernel_skeleton::QuantKernel;
#[cfg(target_arch = "x86_64")]
use crate::simd_util::BF16_PERM_IDENTITY;

const SUBS: usize = Q8G128Spec::SUBS_PER_GROUP; // 32
const U32_PER_GRP: usize = SUBS * Q8G128Spec::TILE_N; // 512

// Every signed 8-bit integer in `[-128..=127]` is bit-exact in BF16 (low 16 bits of IEEE-754 f32 are 0),
// so `(b0_f32_bits >> 16) | b1_f32_bits` packs `(bf16(b0), bf16(b1))` without rounding or LUTs.
const _: () = {
    let mut v = -128i32;
    while v <= 127 {
        assert!((v as f32).to_bits().trailing_zeros() >= 16);
        v += 1;
    }
};

/// `Q8_0_G128` (`TILE_N = 16`, `GROUP_SIZE = 128`, 4 signed `i8` per `u32`, FP16 group scales)
/// kernel plugging into the shared [`QuantKernel`] skeleton.
pub(crate) struct Q8G128Kernel<const PREFILL: bool = false>;

impl<const PREFILL: bool> QuantKernel for Q8G128Kernel<PREFILL> {
    const PREFILL: bool = PREFILL;
    const GRP: usize = Q8G128Spec::GROUP_SIZE;
    const U32_PER_GRP: usize = U32_PER_GRP;
    const SC_U16_PER_GRP: usize = Q8G128Spec::TILE_N;
    const ASYM_SCALE_MIN: bool = false;
    const AVX512_M1_UNROLL: usize = 1;
    const AVX512_BATCH_DN_UNROLL: usize = 1;
    #[cfg(target_arch = "x86_64")]
    const BF16_PERM: &'static [i16; 32] = &BF16_PERM_IDENTITY;

    fn accum_kg_scalar(x_grp: &[f32], qw_grp: &[u32], acc: &mut [f32; 16]) {
        for sub in 0..SUBS {
            let xs = &x_grp[sub * 4..];
            for n_in in 0..16 {
                let p = qw_grp[sub * 16 + n_in];
                for (j, &xv) in xs.iter().enumerate().take(4) {
                    let q = ((p >> (8 * j)) & 0xFF) as u8 as i8;
                    acc[n_in] += f32::from(q) * xv;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn gemv_ntiles_avx512<const N: usize, const CNT: usize>(
        x_ptrs: &[*const f32; CNT],
        _x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N] {
        std::array::from_fn(|i| {
            gemv_q8_tile_avx512::<CNT>(x_ptrs, qw_tiles[i], sc_tiles[i], num_kg)
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn gemv_ntiles_avx512bf16<const N: usize, const CNT: usize>(
        x_pair_ptrs: &[*const u32; CNT],
        _x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N] {
        let mut out = [[core::arch::x86_64::_mm512_setzero_ps(); CNT]; N];
        for i in 0..N {
            out[i] = gemv_q8_tile_avx512bf16::<CNT>(x_pair_ptrs, qw_tiles[i], sc_tiles[i], num_kg);
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn prefetch_next_kg_avx2(qw_grp: *const u32) {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(U32_PER_GRP).cast::<i8>());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        _x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK] {
        accum_q8_half_kg_avx2::<CHUNK>(x_grp_ptrs, qw_half_grp)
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
            accum_chunk_q8_kg_b1_b2::<CHUNK>(x_ptrs, kg, qw_grp, sc_grp, totals);
        } else {
            accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        }
    }
}

/// Extracts 4 sign-extended `i8` lanes `[b0, b1, b2, b3]` from 16 packed `u32` words as FP32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn unpack_q8_word_f32_avx512(
    p: core::arch::x86_64::__m512i,
) -> [core::arch::x86_64::__m512; 4] {
    use core::arch::x86_64::{_mm512_cvtepi32_ps, _mm512_slli_epi32, _mm512_srai_epi32};
    [
        _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(p, 24), 24)),
        _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(p, 16), 24)),
        _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(p, 8), 24)),
        _mm512_cvtepi32_ps(_mm512_srai_epi32(p, 24)),
    ]
}

/// AVX-512 BF16 (`vdpbf16ps`) `Q8_0_G128` GEMV for one 16-row tile across `CNT` tokens.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
#[inline]
unsafe fn gemv_q8_tile_avx512bf16<const CNT: usize>(
    x_pair_ptrs: &[*const u32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512bh, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_castps_si512,
        _mm512_cvtph_ps, _mm512_dpbf16_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_or_si512,
        _mm512_set1_epi32, _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    const PAIRS_PER_GRP: usize = SUBS * 2; // 64 u32 BF16 pairs per 128-elem group
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let sc_grp = sc_tile.add(kg * 16);
        let mut acc0 = [_mm512_setzero_ps(); CNT];
        let mut acc1 = [_mm512_setzero_ps(); CNT];
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(U32_PER_GRP).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(U32_PER_GRP + 16).cast::<i8>());
        }
        for sub in 0..SUBS {
            if sub + 4 < SUBS {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let [f0, f1, f2, f3] = unpack_q8_word_f32_avx512(p);
            let w01_bits = _mm512_or_si512(
                _mm512_srli_epi32(_mm512_castps_si512(f0), 16),
                _mm512_castps_si512(f1),
            );
            let w23_bits = _mm512_or_si512(
                _mm512_srli_epi32(_mm512_castps_si512(f2), 16),
                _mm512_castps_si512(f3),
            );
            // SAFETY: `__m512i` and `__m512bh` share identical 512-bit `[lo_bf16, hi_bf16]` layout.
            let w01: __m512bh = core::mem::transmute(w01_bits);
            // SAFETY: Same 512-bit `[lo_bf16, hi_bf16]` representation for `(b2, b3)`.
            let w23: __m512bh = core::mem::transmute(w23_bits);
            let pair_off = kg * PAIRS_PER_GRP + sub * 2;
            for j in 0..CNT {
                let xp01 = (*x_pair_ptrs[j].add(pair_off)).cast_signed();
                let xp23 = (*x_pair_ptrs[j].add(pair_off + 1)).cast_signed();
                // SAFETY: Reinterpreting broadcast 32-bit `[lo_bf16, hi_bf16]` pair as `__m512bh`.
                let x01: __m512bh = core::mem::transmute(_mm512_set1_epi32(xp01));
                // SAFETY: Same broadcast 32-bit BF16 pair layout.
                let x23: __m512bh = core::mem::transmute(_mm512_set1_epi32(xp23));
                acc0[j] = _mm512_dpbf16_ps(acc0[j], w01, x01);
                acc1[j] = _mm512_dpbf16_ps(acc1[j], w23, x23);
            }
        }
        let d_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.cast::<__m256i>()));
        for j in 0..CNT {
            totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), d_f, totals[j]);
        }
    }
    totals
}

/// AVX-512F `Q8_0_G128` GEMV for one 16-row tile across `CNT` tokens using dual FMA accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_q8_tile_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps, _mm512_fmadd_ps,
        _mm512_loadu_si512, _mm512_set1_ps, _mm512_setzero_ps, _mm_prefetch, _MM_HINT_T0,
    };
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let sc_grp = sc_tile.add(kg * 16);
        let mut acc0 = [_mm512_setzero_ps(); CNT];
        let mut acc1 = [_mm512_setzero_ps(); CNT];
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(U32_PER_GRP).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(U32_PER_GRP + 16).cast::<i8>());
        }
        for sub in 0..SUBS {
            if sub + 4 < SUBS {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let [f0, f1, f2, f3] = unpack_q8_word_f32_avx512(p);
            let k_off = kg * Q8G128Spec::GROUP_SIZE + sub * 4;
            for j in 0..CNT {
                let xp = x_ptrs[j].add(k_off);
                acc0[j] = _mm512_fmadd_ps(f0, _mm512_set1_ps(*xp), acc0[j]);
                acc1[j] = _mm512_fmadd_ps(f1, _mm512_set1_ps(*xp.add(1)), acc1[j]);
                acc0[j] = _mm512_fmadd_ps(f2, _mm512_set1_ps(*xp.add(2)), acc0[j]);
                acc1[j] = _mm512_fmadd_ps(f3, _mm512_set1_ps(*xp.add(3)), acc1[j]);
            }
        }
        let d_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.cast::<__m256i>()));
        for j in 0..CNT {
            totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), d_f, totals[j]);
        }
    }
    totals
}

/// Extracts 4 sign-extended `i8` lanes `[b0, b1, b2, b3]` from 8 packed `u32` words as AVX2 FP32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_q8_word_f32_avx2(
    p: core::arch::x86_64::__m256i,
) -> [core::arch::x86_64::__m256; 4] {
    use core::arch::x86_64::{_mm256_cvtepi32_ps, _mm256_slli_epi32, _mm256_srai_epi32};
    [
        _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(p, 24), 24)),
        _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(p, 16), 24)),
        _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(p, 8), 24)),
        _mm256_cvtepi32_ps(_mm256_srai_epi32(p, 24)),
    ]
}

/// Evaluates both 8-row halves of one `Q8_0_G128` group for `CNT` in `1..=2` tokens simultaneously.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_q8_kg_b1_b2<const CNT: usize>(
    x_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sc_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_si256,
        _mm256_set1_ps, _mm256_setzero_ps, _mm_loadu_si128, _mm_prefetch, _MM_HINT_T0,
    };
    let k_off = kg * Q8G128Spec::GROUP_SIZE;
    let x_grp: [*const f32; CNT] = std::array::from_fn(|t| x_ptrs[t].add(k_off));
    let mut acc0 = [[_mm256_setzero_ps(); 2]; CNT];
    let mut acc1 = [[_mm256_setzero_ps(); 2]; CNT];
    for sub in 0..SUBS {
        if sub + 4 < SUBS {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
        }
        let f_lo =
            unpack_q8_word_f32_avx2(_mm256_loadu_si256(qw_grp.add(sub * 16).cast::<__m256i>()));
        let f_hi = unpack_q8_word_f32_avx2(_mm256_loadu_si256(
            qw_grp.add(sub * 16 + 8).cast::<__m256i>(),
        ));
        let k_sub = sub * 4;
        for b in 0..4 {
            let acc = if (b & 1) == 0 { &mut acc0 } else { &mut acc1 };
            for t in 0..CNT {
                let xv = _mm256_set1_ps(*x_grp[t].add(k_sub + b));
                acc[t][0] = _mm256_fmadd_ps(f_lo[b], xv, acc[t][0]);
                acc[t][1] = _mm256_fmadd_ps(f_hi[b], xv, acc[t][1]);
            }
        }
    }
    let d0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    let d1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    for t in 0..CNT {
        totals[t][0] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][0], acc1[t][0]), d0, totals[t][0]);
        totals[t][1] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][1], acc1[t][1]), d1, totals[t][1]);
    }
}

/// Evaluates one `Q8_0_G128` group for one 8-row half across `CNT` (`3..=4`) tokens on AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn accum_q8_half_kg_avx2<const CNT: usize>(
    x_grp_ptrs: &[*const f32; CNT],
    qw_half_grp: *const u32,
) -> [core::arch::x86_64::__m256; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_set1_ps,
        _mm256_setzero_ps, _mm_prefetch, _MM_HINT_T0,
    };
    let mut acc0 = [_mm256_setzero_ps(); CNT];
    let mut acc1 = [_mm256_setzero_ps(); CNT];
    for sub in 0..SUBS {
        if sub + 4 < SUBS {
            _mm_prefetch::<_MM_HINT_T0>(qw_half_grp.add((sub + 4) * 16).cast::<i8>());
        }
        let fs = unpack_q8_word_f32_avx2(_mm256_loadu_si256(
            qw_half_grp.add(sub * 16).cast::<__m256i>(),
        ));
        let k_sub = sub * 4;
        for (b, &fb) in fs.iter().enumerate() {
            let acc = if (b & 1) == 0 { &mut acc0 } else { &mut acc1 };
            for j in 0..CNT {
                acc[j] = _mm256_fmadd_ps(fb, _mm256_set1_ps(*x_grp_ptrs[j].add(k_sub + b)), acc[j]);
            }
        }
    }
    std::array::from_fn(|j| _mm256_add_ps(acc0[j], acc1[j]))
}

#[cfg(test)]
mod tests {
    use super::Q8G128Kernel;
    use crate::kernel_skeleton::{
        assert_batch_len_1_and_9_parity, run_dn, DownAccum, TileRange, TileWeights,
    };
    use crate::simd_util::prepare_x_f32;
    use crate::types::{CpuMoeIsa, MoeWeightFormat};
    use xedeek_core::quant::f32_to_f16_bits;
    use xedeek_core::quant::q8::{quantize_pack_q8_g128, ref_gemm_q8_g128};

    #[test]
    fn batch_q8_g128_handles_len_1_and_len_9_consistently_across_isas() {
        assert_batch_len_1_and_9_parity::<Q8G128Kernel>(0x0705_0301, 0.0);
    }

    #[test]
    fn q8_g128_gemv_all_isas_match_fp64_reference() {
        let (n, k) = (48usize, 256usize);
        let fmt = MoeWeightFormat::Q8G128;
        let w_src: Vec<f32> = (0..(n * k))
            .map(|idx| (((idx * 31 + 13) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let (qw, sc) = quantize_pack_q8_g128(&w_src, n, k).unwrap();
        let x_f16: Vec<u16> = (0..k)
            .map(|idx| f32_to_f16_bits((((idx * 17 + 5) % 41) as f32 - 20.0) * 0.05))
            .collect();
        let y_ref = ref_gemm_q8_g128(&x_f16, &qw, &sc, 1, n, k).unwrap();

        let eval_isa = |isa: CpuMoeIsa| -> Vec<f32> {
            let mut x_f32 = vec![0.0f32; k];
            let mut x_bias = vec![0.0f32; k / 128];
            prepare_x_f32(isa, fmt, &x_f16, &mut x_f32, &mut x_bias, k);
            let mut y = vec![0.0f32; n];
            run_dn(
                isa,
                fmt,
                &x_f32,
                &x_bias,
                TileWeights { qw: &qw, sc: &sc },
                DownAccum {
                    token_indices: &[0],
                    route_weights: &[1.0],
                    y: &mut y,
                    hidden: n,
                    acc: false,
                },
                TileRange {
                    begin: 0,
                    end: n / 16,
                    k,
                },
            );
            y
        };
        let norm_ref: f32 = y_ref.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let rel_err = |got: &[f32]| -> f32 {
            got.iter()
                .zip(y_ref.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
                / norm_ref
        };
        assert!(rel_err(&eval_isa(CpuMoeIsa::Scalar)) < 1e-4);
        assert!(rel_err(&eval_isa(CpuMoeIsa::Avx2)) < 1e-4);
        assert!(rel_err(&eval_isa(CpuMoeIsa::Avx512)) < 1e-4);
        assert!(rel_err(&eval_isa(CpuMoeIsa::Avx512Bf16)) < 1e-2);
    }
}
