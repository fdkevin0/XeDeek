//! Shared AVX-512 and scalar activation prep, SwiGLU rounding, and FP16 conversion helpers.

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
    let grp = fmt.group_size();
    let mul = fmt.bias_scale();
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
    let grp = fmt.group_size();
    let mul = fmt.bias_scale();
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

/// Converts an FP32 slice into IEEE-754 binary16 bits using AVX-512 when available.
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
    sum_u64_stream_scalar(data)
}

fn sum_u64_stream_scalar(data: &[u64]) -> u64 {
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    let mut s3 = 0u64;
    let (chunks, rem) = data.as_chunks::<4>();
    for c in chunks {
        s0 = s0.wrapping_add(c[0]);
        s1 = s1.wrapping_add(c[1]);
        s2 = s2.wrapping_add(c[2]);
        s3 = s3.wrapping_add(c[3]);
    }
    let mut total = s0.wrapping_add(s1).wrapping_add(s2).wrapping_add(s3);
    for &v in rem {
        total = total.wrapping_add(v);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum_u64_stream_avx512(data: &[u64]) -> u64 {
    use core::arch::x86_64::{
        _mm512_add_epi64, _mm512_loadu_si512, _mm512_setzero_si512, _mm512_storeu_si512,
    };
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut i = 0usize;
    let n = data.len();
    let ptr = data.as_ptr();
    while i + 32 <= n {
        a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(ptr.add(i).cast()));
        a1 = _mm512_add_epi64(a1, _mm512_loadu_si512(ptr.add(i + 8).cast()));
        a2 = _mm512_add_epi64(a2, _mm512_loadu_si512(ptr.add(i + 16).cast()));
        a3 = _mm512_add_epi64(a3, _mm512_loadu_si512(ptr.add(i + 24).cast()));
        i += 32;
    }
    let combined = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
    let mut lanes = [0u64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr().cast(), combined);
    let mut total = lanes.into_iter().fold(0u64, u64::wrapping_add);
    while i < n {
        total = total.wrapping_add(*ptr.add(i));
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_u64_stream_avx2(data: &[u64]) -> u64 {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut i = 0usize;
    let n = data.len();
    let ptr = data.as_ptr();
    while i + 16 <= n {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(ptr.add(i).cast()));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(ptr.add(i + 4).cast()));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(ptr.add(i + 8).cast()));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(ptr.add(i + 12).cast()));
        i += 16;
    }
    let combined = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), combined);
    let mut total = lanes.into_iter().fold(0u64, u64::wrapping_add);
    while i < n {
        total = total.wrapping_add(*ptr.add(i));
        i += 1;
    }
    total
}

#[inline]
pub(crate) fn swiglu_f16_round_scalar(g: f32, u: f32) -> f32 {
    let silu = g / (1.0f32 + (-g).exp());
    f16_bits_to_f32(f32_to_f16_bits(silu * u))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn prepare_x_f32_avx512(
    x_f16: &[u16],
    x_f32: &mut [f32],
    x_bias: &mut [f32],
    k: usize,
    grp: usize,
    mul: f32,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps, _mm512_reduce_add_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };
    for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
        let src = x_f16.as_ptr().add(kg * grp);
        let dst = x_f32.as_mut_ptr().add(kg * grp);
        let mut sum_v = _mm512_setzero_ps();
        for i in (0..grp).step_by(16) {
            let h = _mm256_loadu_si256(src.add(i).cast::<__m256i>());
            let f = _mm512_cvtph_ps(h);
            _mm512_storeu_ps(dst.add(i), f);
            sum_v = _mm512_add_ps(sum_v, f);
        }
        *bias_slot = mul * _mm512_reduce_add_ps(sum_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn prepare_x_bias_from_f32_avx512(
    x_f32: &[f32],
    x_bias: &mut [f32],
    k: usize,
    grp: usize,
    mul: f32,
) {
    use core::arch::x86_64::{
        _mm512_add_ps, _mm512_loadu_ps, _mm512_reduce_add_ps, _mm512_setzero_ps,
    };
    for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
        let src = x_f32.as_ptr().add(kg * grp);
        let mut sum_v = _mm512_setzero_ps();
        for i in (0..grp).step_by(16) {
            sum_v = _mm512_add_ps(sum_v, _mm512_loadu_ps(src.add(i)));
        }
        *bias_slot = mul * _mm512_reduce_add_ps(sum_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
pub(crate) unsafe fn convert_f32_to_f16_avx512(src: &[f32], dst: &mut [u16]) {
    use core::arch::x86_64::{
        __m256i, _mm256_storeu_si256, _mm512_cvtps_ph, _mm512_loadu_ps, _MM_FROUND_TO_NEAREST_INT,
    };
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 16 <= n {
        let f = _mm512_loadu_ps(src.as_ptr().add(i));
        let h = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast::<__m256i>(), h);
        i += 16;
    }
    while i < n {
        dst[i] = f32_to_f16_bits(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(crate) unsafe fn fast_expf_avx512(x: core::arch::x86_64::__m512) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        _mm512_add_epi32, _mm512_castsi512_ps, _mm512_cvtps_epi32, _mm512_fmadd_ps,
        _mm512_fnmadd_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_roundscale_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_slli_epi32, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT,
    };
    let x = _mm512_min_ps(
        _mm512_max_ps(x, _mm512_set1_ps(-87.0)),
        _mm512_set1_ps(88.0),
    );
    let k_f = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(core::f32::consts::LOG2_E)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let mut r = _mm512_fnmadd_ps(k_f, _mm512_set1_ps(0.693_359_4_f32), x);
    r = _mm512_fnmadd_ps(k_f, _mm512_set1_ps(-2.121_944_4e-4_f32), r);

    let mut p = _mm512_set1_ps(1.388_888_9e-3_f32);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_334e-3_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_666_8e-2_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_7e-1_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));

    let ki = _mm512_cvtps_epi32(k_f);
    let exp_bits = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
pub(crate) unsafe fn swiglu_f16round_avx512(
    g: core::arch::x86_64::__m512,
    u: core::arch::x86_64::__m512,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        _mm512_add_ps, _mm512_cvtph_ps, _mm512_cvtps_ph, _mm512_div_ps, _mm512_mul_ps,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_sub_ps, _MM_FROUND_TO_NEAREST_INT,
    };
    let neg_g = _mm512_sub_ps(_mm512_setzero_ps(), g);
    let denom = _mm512_add_ps(_mm512_set1_ps(1.0), fast_expf_avx512(neg_g));
    let res = _mm512_div_ps(_mm512_mul_ps(g, u), denom);
    let mh = _mm512_cvtps_ph(res, _MM_FROUND_TO_NEAREST_INT);
    _mm512_cvtph_ps(mh)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn prepare_x_f32_avx2(
    x_f16: &[u16],
    x_f32: &mut [f32],
    x_bias: &mut [f32],
    k: usize,
    grp: usize,
    mul: f32,
) {
    use core::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtph_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm_loadu_si128,
    };
    for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
        let (src, dst) = (
            x_f16.as_ptr().add(kg * grp),
            x_f32.as_mut_ptr().add(kg * grp),
        );
        let mut sum_v = _mm256_setzero_ps();
        for i in (0..grp).step_by(8) {
            let f = _mm256_cvtph_ps(_mm_loadu_si128(src.add(i).cast::<__m128i>()));
            _mm256_storeu_ps(dst.add(i), f);
            sum_v = _mm256_add_ps(sum_v, f);
        }
        *bias_slot = mul * hsum_m256(sum_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prepare_x_bias_from_f32_avx2(
    x_f32: &[f32],
    x_bias: &mut [f32],
    k: usize,
    grp: usize,
    mul: f32,
) {
    use core::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    for (kg, bias_slot) in x_bias.iter_mut().enumerate().take(k / grp) {
        let src = x_f32.as_ptr().add(kg * grp);
        let mut sum_v = _mm256_setzero_ps();
        for i in (0..grp).step_by(8) {
            sum_v = _mm256_add_ps(sum_v, _mm256_loadu_ps(src.add(i)));
        }
        *bias_slot = mul * hsum_m256(sum_v);
    }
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
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let hi = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn convert_f32_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtps_ph, _mm256_loadu_ps, _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm256_cvtps_ph(
            _mm256_loadu_ps(src.as_ptr().add(i)),
            _MM_FROUND_TO_NEAREST_INT,
        );
        _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), h);
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16_bits(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn fast_expf_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cvtps_epi32, _mm256_fmadd_ps,
        _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_round_ps,
        _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT,
    };
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-87.0)),
        _mm256_set1_ps(88.0),
    );
    let k_f = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(core::f32::consts::LOG2_E),
    ));
    let mut r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(0.693_359_4_f32), x);
    r = _mm256_fnmadd_ps(k_f, _mm256_set1_ps(-2.121_944_4e-4_f32), r);
    let mut p = _mm256_set1_ps(1.388_888_9e-3_f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_334e-3_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_666_8e-2_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_7e-1_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let exp_bits = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)),
        23,
    );
    _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
pub(crate) unsafe fn swiglu_f16round_avx2(
    g: core::arch::x86_64::__m256,
    u: core::arch::x86_64::__m256,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtph_ps, _mm256_cvtps_ph, _mm256_div_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_sub_ps, _MM_FROUND_TO_NEAREST_INT,
    };
    let denom = _mm256_add_ps(
        _mm256_set1_ps(1.0),
        fast_expf_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g)),
    );
    let res = _mm256_div_ps(_mm256_mul_ps(g, u), denom);
    _mm256_cvtph_ps(_mm256_cvtps_ph(res, _MM_FROUND_TO_NEAREST_INT))
}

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
