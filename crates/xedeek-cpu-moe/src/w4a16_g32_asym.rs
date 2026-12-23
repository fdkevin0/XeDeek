//! `W4A16_G32_ASYM` (`5.00 bpw`, unsigned INT4 `0..=15` + FP16 `(scale, min)` group-32)
//! AVX-512, AVX2, and scalar CPU MoE micro-kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;

use crate::kernel_skeleton::QuantKernel;

const GRP: usize = W4A16G32AsymSpec::GROUP_SIZE;
const U32_PER_GRP: usize = W4A16G32AsymSpec::U32_PER_TILE_GROUP;
const SC_U16_PER_GRP: usize = W4A16G32AsymSpec::SCALE_MIN_F16_PER_TILE_GROUP;

pub(crate) struct W4A16G32AsymKernel<const PREFILL: bool = false>;

impl<const PREFILL: bool> QuantKernel for W4A16G32AsymKernel<PREFILL> {
    const PREFILL: bool = PREFILL;
    const GRP: usize = GRP;
    const U32_PER_GRP: usize = U32_PER_GRP;
    const SC_U16_PER_GRP: usize = SC_U16_PER_GRP;
    const AVX512_M1_UNROLL: usize = 1;
    const AVX512_BATCH_DN_UNROLL: usize = 1;

    #[inline]
    fn qw_tile_stride(k: usize) -> usize {
        W4A16G32AsymSpec::qweight_tile_u32_stride(k)
    }

    #[inline]
    fn sc_tile_stride(k: usize) -> usize {
        W4A16G32AsymSpec::scale_min_tile_f16_stride(k)
    }

    fn gemv_tile_scalar(
        x_f32: &[f32],
        x_bias: &[f32],
        qw_tile: &[u32],
        sc_tile: &[u16],
        num_kg: usize,
    ) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for kg in 0..num_kg {
            let qw_grp = &qw_tile[kg * U32_PER_GRP..];
            let sm_grp = &sc_tile[kg * SC_U16_PER_GRP..];
            let x_grp = &x_f32[kg * GRP..];
            let mut dot_ux = [0.0f32; 16];
            for sub in 0..W4A16G32AsymSpec::SUBS_PER_GROUP {
                let xs = &x_grp[sub * 8..];
                for n_in in 0..16 {
                    let p = qw_grp[sub * 16 + n_in];
                    for (j, &xv) in xs.iter().enumerate().take(8) {
                        dot_ux[n_in] += (((p >> (4 * j)) & 0x0F) as f32) * xv;
                    }
                }
            }
            let x_sum = x_bias[kg];
            for n_in in 0..16 {
                let d = f16_bits_to_f32(sm_grp[n_in]);
                let m = f16_bits_to_f32(sm_grp[16 + n_in]);
                out[n_in] += dot_ux[n_in].mul_add(d, x_sum * m);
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
            gemv_w4a16_g32_asym_tile_avx512::<CNT, PREFILL>(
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
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(64).cast::<i8>());
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(80).cast::<i8>());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        _x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK] {
        accum_w4a16_g32_asym_half_kg_avx2::<CHUNK>(x_grp_ptrs, qw_half_grp)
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
            accum_chunk_w4a16_g32_asym_kg_b1_b2::<CHUNK>(
                x_ptrs,
                x_bias_ptrs,
                kg,
                qw_grp,
                sc_grp,
                totals,
            );
        } else {
            accum_half_pair_w4a16_g32_asym_kg_avx2::<CHUNK>(
                x_ptrs,
                x_bias_ptrs,
                kg,
                qw_grp,
                sc_grp,
                totals,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g32_asym_tile_avx512<const CNT: usize, const PREFILL: bool>(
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
    let split = !PREFILL || CNT == 1;
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let sm_grp = sc_tile.add(kg * SC_U16_PER_GRP);
        let mut acc = [_mm512_setzero_ps(); CNT];
        let mut acc1 = [_mm512_setzero_ps(); CNT];
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(64).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(80).cast::<i8>());
        }
        for sub in 0..4 {
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let k_off = kg * GRP + sub * 8;
            for nib in 0..7 {
                let f = _mm512_cvtepi32_ps(_mm512_and_si512(p, mask_0f));
                let sums = if !split || nib & 1 == 0 {
                    &mut acc
                } else {
                    &mut acc1
                };
                for j in 0..CNT {
                    sums[j] =
                        _mm512_fmadd_ps(f, _mm512_set1_ps(*x_ptrs[j].add(k_off + nib)), sums[j]);
                }
                p = _mm512_srli_epi32(p, 4);
            }
            let f7 = _mm512_cvtepi32_ps(p);
            let sums = if split { &mut acc1 } else { &mut acc };
            for j in 0..CNT {
                sums[j] = _mm512_fmadd_ps(f7, _mm512_set1_ps(*x_ptrs[j].add(k_off + 7)), sums[j]);
            }
        }
        let d_f = _mm512_cvtph_ps(_mm256_loadu_si256(sm_grp.cast::<__m256i>()));
        let m_f = _mm512_cvtph_ps(_mm256_loadu_si256(sm_grp.add(16).cast::<__m256i>()));
        for j in 0..CNT {
            let dot_ux = if split {
                _mm512_add_ps(acc[j], acc1[j])
            } else {
                acc[j]
            };
            let x_sum = _mm512_set1_ps(*x_bias_ptrs[j].add(kg));
            totals[j] = _mm512_fmadd_ps(dot_ux, d_f, totals[j]);
            totals[j] = _mm512_fmadd_ps(x_sum, m_f, totals[j]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_w4a16_g32_asym_kg_b1_b2<const CNT: usize>(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sm_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_cvtph_ps,
        _mm256_fmadd_ps, _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_srli_epi32, _mm_loadu_si128,
    };
    let k_off = kg * GRP;
    let x_grp: [*const f32; CNT] = std::array::from_fn(|t| x_ptrs[t].add(k_off));
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0 = [[_mm256_setzero_ps(); 2]; CNT];
    let mut acc1 = [[_mm256_setzero_ps(); 2]; CNT];

    for sub in 0..4 {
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

    let d0 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.cast::<__m128i>()));
    let d1 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(8).cast::<__m128i>()));
    let m0 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(16).cast::<__m128i>()));
    let m1 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(24).cast::<__m128i>()));
    for t in 0..CNT {
        let x_sum = _mm256_set1_ps(*x_bias_ptrs[t].add(kg));
        let dot0 = _mm256_add_ps(acc0[t][0], acc1[t][0]);
        let dot1 = _mm256_add_ps(acc0[t][1], acc1[t][1]);
        totals[t][0] = _mm256_fmadd_ps(x_sum, m0, _mm256_fmadd_ps(dot0, d0, totals[t][0]));
        totals[t][1] = _mm256_fmadd_ps(x_sum, m1, _mm256_fmadd_ps(dot1, d1, totals[t][1]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_half_pair_w4a16_g32_asym_kg_avx2<const CHUNK: usize>(
    x_ptrs: &[*const f32],
    x_bias_ptrs: &[*const f32],
    kg: usize,
    qw_grp: *const u32,
    sm_grp: *const u16,
    totals: &mut [[core::arch::x86_64::__m256; 2]],
) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_set1_ps, _mm_loadu_si128,
    };
    let k_off = kg * GRP;
    let x_grp: [*const f32; CHUNK] = std::array::from_fn(|j| x_ptrs[j].add(k_off));
    let xb_vals: [f32; CHUNK] = std::array::from_fn(|j| *x_bias_ptrs[j].add(kg));

    let dot0 = accum_w4a16_g32_asym_half_kg_avx2::<CHUNK>(&x_grp, qw_grp);
    let d0 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.cast::<__m128i>()));
    let m0 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(16).cast::<__m128i>()));
    for j in 0..CHUNK {
        let x_sum = _mm256_set1_ps(xb_vals[j]);
        totals[j][0] = _mm256_fmadd_ps(x_sum, m0, _mm256_fmadd_ps(dot0[j], d0, totals[j][0]));
    }

    let dot1 = accum_w4a16_g32_asym_half_kg_avx2::<CHUNK>(&x_grp, qw_grp.add(8));
    let d1 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(8).cast::<__m128i>()));
    let m1 = _mm256_cvtph_ps(_mm_loadu_si128(sm_grp.add(24).cast::<__m128i>()));
    for j in 0..CHUNK {
        let x_sum = _mm256_set1_ps(xb_vals[j]);
        totals[j][1] = _mm256_fmadd_ps(x_sum, m1, _mm256_fmadd_ps(dot1[j], d1, totals[j][1]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn accum_w4a16_g32_asym_half_kg_avx2<const CNT: usize>(
    x_grp_ptrs: &[*const f32; CNT],
    qw_half_grp: *const u32,
) -> [core::arch::x86_64::__m256; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_add_ps, _mm256_and_si256, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_srli_epi32,
    };
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0 = [_mm256_setzero_ps(); CNT];
    let mut acc1 = [_mm256_setzero_ps(); CNT];
    for sub in 0..4 {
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
    use super::W4A16G32AsymKernel;
    use crate::kernel_skeleton::{
        assert_batch_len_1_and_9_parity, run_dn, DownAccum, TileRange, TileWeights,
    };
    use crate::simd_util::prepare_x_f32;
    use crate::types::{CpuMoeIsa, MoeWeightFormat};
    use xedeek_core::quant::f32_to_f16_bits;
    use xedeek_core::quant::w4a16_g32_asym::{
        quantize_pack_w4a16_g32_asym, ref_gemm_w4a16_g32_asym,
    };

    #[test]
    fn batch_w4a16_g32_asym_handles_len_1_and_len_9_consistently_across_isas() {
        assert_batch_len_1_and_9_parity::<W4A16G32AsymKernel>(0x9753_8642, 1.0);
    }

    #[test]
    fn gemv_avx512_avx2_scalar_match_fp64_reference_under_1e_4_rel_err() {
        let (n, k) = (64usize, 96usize);
        let fmt = MoeWeightFormat::W4A16G32Asym;
        let w_src: Vec<f32> = (0..(n * k))
            .map(|idx| (((idx * 29 + 7) % 41) as f32 - 23.0) * 0.05 + 0.15)
            .collect();
        let (qw, sm) = quantize_pack_w4a16_g32_asym(&w_src, n, k).unwrap();
        let x_f16: Vec<u16> = (0..k)
            .map(|idx| f32_to_f16_bits((((idx * 19 + 11) % 37) as f32 - 17.0) * 0.0625 + 0.05))
            .collect();
        let y_ref = ref_gemm_w4a16_g32_asym(&x_f16, &qw, &sm, 1, n, k).unwrap();

        let eval_isa = |isa: CpuMoeIsa| -> Vec<f32> {
            let mut x_f32 = vec![0.0f32; k];
            let mut x_sum = vec![0.0f32; k / 32];
            prepare_x_f32(isa, fmt, &x_f16, &mut x_f32, &mut x_sum, k);
            let mut y = vec![0.0f32; n];
            run_dn(
                isa,
                fmt,
                &x_f32,
                &x_sum,
                TileWeights { qw: &qw, sc: &sm },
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
        let y_scalar = eval_isa(CpuMoeIsa::Scalar);
        let y_avx2 = eval_isa(CpuMoeIsa::Avx2);
        let y_avx512 = eval_isa(CpuMoeIsa::Avx512);

        let max_rel_err = |got: &[f32]| -> f32 {
            let norm_ref: f32 = y_ref.iter().map(|&v| v * v).sum::<f32>().sqrt();
            let norm_diff: f32 = got
                .iter()
                .zip(y_ref.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            norm_diff / norm_ref
        };
        assert!(max_rel_err(&y_scalar) < 1e-4);
        assert!(max_rel_err(&y_avx2) < 1e-4);
        assert!(max_rel_err(&y_avx512) < 1e-4);
    }
}
