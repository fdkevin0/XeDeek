//! Shared AVX-512, AVX2, and scalar activation prep, SwiGLU rounding, and FP16 conversion helpers.

use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

use crate::types::{resolve_cpu_moe_isa, CpuMoeIsa, MoeWeightFormat};

/// Converts FP16 `x_f16[k]` to FP32 and precomputes group bias sums for `fmt`.
pub fn prepare_x_f32(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    x_f16: &[u16],
    x_f32: &mut [f32],
    x_bias: &mut [f32],
    k: usize,
) {
    let (grp, mul) = (fmt.group_size(), fmt.bias_scale());
    assert!(
        k.is_multiple_of(grp),
        "k ({k}) must be a multiple of group_size ({grp})"
    );
    assert!(x_f16.len() >= k, "x_f16 too short: {} < {k}", x_f16.len());
    assert!(x_f32.len() >= k, "x_f32 too short: {} < {k}", x_f32.len());
    assert!(
        x_bias.len() >= k / grp,
        "x_bias too short: {} < {}",
        x_bias.len(),
        k / grp
    );
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    match isa {
        CpuMoeIsa::Avx512 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx512f + f16c`, and all slices are bounds-checked above.
            unsafe { prepare_x_f32_avx512(x_f16, x_f32, x_bias, k, grp, mul) };
            return;
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx2 + f16c`, and all slices are bounds-checked above.
            unsafe { prepare_x_f32_avx2(x_f16, x_f32, x_bias, k, grp, mul) };
            return;
        }
        CpuMoeIsa::Scalar => {}
    }
    let _ = isa;
    for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
        let base = kg * grp;
        let mut sum = 0.0f32;
        for i in 0..grp {
            let v = f16_bits_to_f32(x_f16[base + i]);
            x_f32[base + i] = v;
            sum += v;
        }
        *bias_slot = mul * sum;
    }
}

/// Precomputes group bias sums from FP32 `x_f32[k]` for `fmt`.
pub fn prepare_x_bias_from_f32(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    x_f32: &[f32],
    x_bias: &mut [f32],
    k: usize,
) {
    let (grp, mul) = (fmt.group_size(), fmt.bias_scale());
    assert!(
        k.is_multiple_of(grp),
        "k ({k}) must be a multiple of group_size ({grp})"
    );
    assert!(x_f32.len() >= k, "x_f32 too short: {} < {k}", x_f32.len());
    assert!(
        x_bias.len() >= k / grp,
        "x_bias too short: {} < {}",
        x_bias.len(),
        k / grp
    );
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    match isa {
        CpuMoeIsa::Avx512 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx512f`, and all slices are bounds-checked above.
            unsafe { prepare_x_bias_from_f32_avx512(x_f32, x_bias, k, grp, mul) };
            return;
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx2`, and all slices are bounds-checked above.
            unsafe { prepare_x_bias_from_f32_avx2(x_f32, x_bias, k, grp, mul) };
            return;
        }
        CpuMoeIsa::Scalar => {}
    }
    let _ = isa;
    for kg in 0..(k / grp) {
        let sum: f32 = x_f32[kg * grp..(kg + 1) * grp].iter().sum();
        x_bias[kg] = mul * sum;
    }
}

/// Converts an FP32 slice into IEEE-754 binary16 bits using AVX-512 or AVX2 when available.
pub fn convert_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    match resolve_cpu_moe_isa() {
        CpuMoeIsa::Avx512 => {
            // SAFETY: `resolve_cpu_moe_isa()` verified `avx512f + f16c`.
            unsafe { convert_f32_to_f16_avx512(&src[..n], &mut dst[..n]) };
            return;
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `resolve_cpu_moe_isa()` verified `avx2 + f16c`.
            unsafe { convert_f32_to_f16_avx2(&src[..n], &mut dst[..n]) };
            return;
        }
        CpuMoeIsa::Scalar => {}
    }
    for i in 0..n {
        dst[i] = f32_to_f16_bits(src[i]);
    }
}

/// Computes a wrapping `u64` sum across `data` using wide SIMD streaming loads for `isa`.
///
/// Designed for host memory read roofline measurement without unsafe code in callers.
#[must_use]
pub fn sum_u64_stream(isa: CpuMoeIsa, data: &[u64]) -> u64 {
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    match isa {
        CpuMoeIsa::Avx512 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx512f`.
            return unsafe { sum_u64_stream_avx512(data) };
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `isa.clamp_to_supported()` verified `avx2`.
            return unsafe { sum_u64_stream_avx2(data) };
        }
        CpuMoeIsa::Scalar => {}
    }
    let _ = isa;
    let (mut s0, mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64, 0u64);
    let (chunks, rem) = data.as_chunks::<4>();
    for c in chunks {
        s0 = s0.wrapping_add(c[0]);
        s1 = s1.wrapping_add(c[1]);
        s2 = s2.wrapping_add(c[2]);
        s3 = s3.wrapping_add(c[3]);
    }
    rem.iter().fold(
        s0.wrapping_add(s1).wrapping_add(s2).wrapping_add(s3),
        |acc, &v| acc.wrapping_add(v),
    )
}

#[inline]
pub(crate) fn swiglu_f16_round_scalar(g: f32, u: f32) -> f32 {
    let silu = g / (1.0f32 + (-g).exp());
    f16_bits_to_f32(f32_to_f16_bits(silu * u))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32,
        _mm_movehdup_ps, _mm_movehl_ps,
    };
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let sums = _mm_add_ps(sum128, _mm_movehdup_ps(sum128));
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn round_nearest_512(v: core::arch::x86_64::__m512) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{_mm512_roundscale_ps, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT};
    _mm512_roundscale_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round_nearest_256(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{_mm256_round_ps, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT};
    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v)
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_simd_util_width {
    (
        [$base:literal, $f16:literal, $fma:literal, $sw_feat:literal],
        [$lf32:literal, $lu64:literal, $vps:ident, $hvi:ident],
        [$sum_fn:ident, $prep_f32:ident, $prep_bias:ident, $cvt_f16:ident, $exp_fn:ident, $swiglu_fn:ident],
        [$reduce:ident, $round:ident, $ld_hvi:ident, $st_hvi:ident],
        [$z_vi:ident, $ld_vi:ident, $st_vi:ident, $add64:ident, $z_ps:ident, $set1_ps:ident, $ld_ps:ident, $st_ps:ident],
        [$add_ps:ident, $sub_ps:ident, $mul_ps:ident, $div_ps:ident, $min_ps:ident, $max_ps:ident, $fma_ps:ident, $fnma_ps:ident],
        [$ph_ps:ident, $ps_ph:ident, $ps_i32:ident, $add32:ident, $set1_i32:ident, $slli32:ident, $cast_ps:ident]
    ) => {
        #[target_feature(enable = $base)]
        unsafe fn $sum_fn(data: &[u64]) -> u64 {
            use core::arch::x86_64::{$add64, $ld_vi, $st_vi, $z_vi};
            let (mut a0, mut a1, mut a2, mut a3) = ($z_vi(), $z_vi(), $z_vi(), $z_vi());
            let (mut i, n, ptr) = (0usize, data.len(), data.as_ptr());
            while i + 4 * $lu64 <= n {
                a0 = $add64(a0, $ld_vi(ptr.add(i).cast()));
                a1 = $add64(a1, $ld_vi(ptr.add(i + $lu64).cast()));
                a2 = $add64(a2, $ld_vi(ptr.add(i + 2 * $lu64).cast()));
                a3 = $add64(a3, $ld_vi(ptr.add(i + 3 * $lu64).cast()));
                i += 4 * $lu64;
            }
            let combined = $add64($add64(a0, a1), $add64(a2, a3));
            let mut lanes = [0u64; $lu64];
            $st_vi(lanes.as_mut_ptr().cast(), combined);
            let mut total = lanes.into_iter().fold(0u64, u64::wrapping_add);
            while i < n {
                total = total.wrapping_add(*ptr.add(i));
                i += 1;
            }
            total
        }

        #[target_feature(enable = $f16)]
        unsafe fn $prep_f32(
            x_f16: &[u16],
            x_f32: &mut [f32],
            x_bias: &mut [f32],
            k: usize,
            grp: usize,
            mul: f32,
        ) {
            use core::arch::x86_64::{$add_ps, $hvi, $ld_hvi, $ph_ps, $st_ps, $z_ps};
            for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
                let (src, dst) = (
                    x_f16.as_ptr().add(kg * grp),
                    x_f32.as_mut_ptr().add(kg * grp),
                );
                let mut sum_v = $z_ps();
                for i in (0..grp).step_by($lf32) {
                    let f = $ph_ps($ld_hvi(src.add(i).cast::<$hvi>()));
                    $st_ps(dst.add(i), f);
                    sum_v = $add_ps(sum_v, f);
                }
                *bias_slot = mul * $reduce(sum_v);
            }
        }

        #[target_feature(enable = $base)]
        unsafe fn $prep_bias(x_f32: &[f32], x_bias: &mut [f32], k: usize, grp: usize, mul: f32) {
            use core::arch::x86_64::{$add_ps, $ld_ps, $z_ps};
            for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
                let src = x_f32.as_ptr().add(kg * grp);
                let mut sum_v = $z_ps();
                for i in (0..grp).step_by($lf32) {
                    sum_v = $add_ps(sum_v, $ld_ps(src.add(i)));
                }
                *bias_slot = mul * $reduce(sum_v);
            }
        }

        #[target_feature(enable = $f16)]
        pub(crate) unsafe fn $cvt_f16(src: &[f32], dst: &mut [u16]) {
            use core::arch::x86_64::{$hvi, $ld_ps, $ps_ph, $st_hvi, _MM_FROUND_TO_NEAREST_INT};
            let (n, mut i) = (src.len().min(dst.len()), 0usize);
            while i + $lf32 <= n {
                let h = $ps_ph($ld_ps(src.as_ptr().add(i)), _MM_FROUND_TO_NEAREST_INT);
                $st_hvi(dst.as_mut_ptr().add(i).cast::<$hvi>(), h);
                i += $lf32;
            }
            while i < n {
                dst[i] = f32_to_f16_bits(src[i]);
                i += 1;
            }
        }

        #[target_feature(enable = $fma)]
        #[inline]
        pub(crate) unsafe fn $exp_fn(x: core::arch::x86_64::$vps) -> core::arch::x86_64::$vps {
            use core::arch::x86_64::{
                $add32, $cast_ps, $fma_ps, $fnma_ps, $max_ps, $min_ps, $mul_ps, $ps_i32, $set1_i32,
                $set1_ps, $slli32,
            };
            let x = $min_ps($max_ps(x, $set1_ps(-87.0)), $set1_ps(88.0));
            let k_f = $round($mul_ps(x, $set1_ps(core::f32::consts::LOG2_E)));
            let mut r = $fnma_ps(k_f, $set1_ps(0.693_359_4_f32), x);
            r = $fnma_ps(k_f, $set1_ps(-2.121_944_4e-4_f32), r);
            let mut p = $set1_ps(1.388_888_9e-3_f32);
            p = $fma_ps(p, r, $set1_ps(8.333_334e-3_f32));
            p = $fma_ps(p, r, $set1_ps(4.166_666_8e-2_f32));
            p = $fma_ps(p, r, $set1_ps(1.666_666_7e-1_f32));
            p = $fma_ps(p, r, $set1_ps(0.5));
            p = $fma_ps(p, r, $set1_ps(1.0));
            p = $fma_ps(p, r, $set1_ps(1.0));
            let exp_bits = $slli32($add32($ps_i32(k_f), $set1_i32(127)), 23);
            $mul_ps(p, $cast_ps(exp_bits))
        }

        #[target_feature(enable = $sw_feat)]
        #[inline]
        pub(crate) unsafe fn $swiglu_fn(
            g: core::arch::x86_64::$vps,
            u: core::arch::x86_64::$vps,
        ) -> core::arch::x86_64::$vps {
            use core::arch::x86_64::{
                $add_ps, $div_ps, $mul_ps, $ph_ps, $ps_ph, $set1_ps, $sub_ps, $z_ps,
                _MM_FROUND_TO_NEAREST_INT,
            };
            let denom = $add_ps($set1_ps(1.0), $exp_fn($sub_ps($z_ps(), g)));
            $ph_ps($ps_ph(
                $div_ps($mul_ps(g, u), denom),
                _MM_FROUND_TO_NEAREST_INT,
            ))
        }
    };
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::_mm512_reduce_add_ps;

#[cfg(target_arch = "x86_64")]
define_simd_util_width!(
    [
        "avx512f",
        "avx512f,f16c",
        "avx512f,fma",
        "avx512f,avx512bw,avx512vl,f16c,fma"
    ],
    [16, 8, __m512, __m256i],
    [
        sum_u64_stream_avx512,
        prepare_x_f32_avx512,
        prepare_x_bias_from_f32_avx512,
        convert_f32_to_f16_avx512,
        fast_expf_avx512,
        swiglu_f16round_avx512
    ],
    [
        _mm512_reduce_add_ps,
        round_nearest_512,
        _mm256_loadu_si256,
        _mm256_storeu_si256
    ],
    [
        _mm512_setzero_si512,
        _mm512_loadu_si512,
        _mm512_storeu_si512,
        _mm512_add_epi64,
        _mm512_setzero_ps,
        _mm512_set1_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps
    ],
    [
        _mm512_add_ps,
        _mm512_sub_ps,
        _mm512_mul_ps,
        _mm512_div_ps,
        _mm512_min_ps,
        _mm512_max_ps,
        _mm512_fmadd_ps,
        _mm512_fnmadd_ps
    ],
    [
        _mm512_cvtph_ps,
        _mm512_cvtps_ph,
        _mm512_cvtps_epi32,
        _mm512_add_epi32,
        _mm512_set1_epi32,
        _mm512_slli_epi32,
        _mm512_castsi512_ps
    ]
);

#[cfg(target_arch = "x86_64")]
define_simd_util_width!(
    ["avx2", "avx2,f16c", "avx2,fma", "avx2,f16c,fma"],
    [8, 4, __m256, __m128i],
    [
        sum_u64_stream_avx2,
        prepare_x_f32_avx2,
        prepare_x_bias_from_f32_avx2,
        convert_f32_to_f16_avx2,
        fast_expf_avx2,
        swiglu_f16round_avx2
    ],
    [
        hsum_m256,
        round_nearest_256,
        _mm_loadu_si128,
        _mm_storeu_si128
    ],
    [
        _mm256_setzero_si256,
        _mm256_loadu_si256,
        _mm256_storeu_si256,
        _mm256_add_epi64,
        _mm256_setzero_ps,
        _mm256_set1_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps
    ],
    [
        _mm256_add_ps,
        _mm256_sub_ps,
        _mm256_mul_ps,
        _mm256_div_ps,
        _mm256_min_ps,
        _mm256_max_ps,
        _mm256_fmadd_ps,
        _mm256_fnmadd_ps
    ],
    [
        _mm256_cvtph_ps,
        _mm256_cvtps_ph,
        _mm256_cvtps_epi32,
        _mm256_add_epi32,
        _mm256_set1_epi32,
        _mm256_slli_epi32,
        _mm256_castsi256_ps
    ]
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_u64_stream_matches_scalar_across_isas() {
        let data: Vec<u64> = (0..137u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234_5678_9abc)
            .collect();
        let expected = sum_u64_stream(CpuMoeIsa::Scalar, &data);
        assert_eq!(sum_u64_stream(CpuMoeIsa::Avx2, &data), expected);
        assert_eq!(sum_u64_stream(CpuMoeIsa::Avx512, &data), expected);
    }
}
