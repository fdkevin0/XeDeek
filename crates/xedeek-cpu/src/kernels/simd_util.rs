//! Shared AVX-512, AVX2, and scalar activation prep, SwiGLU rounding, and FP16 conversion helpers.

use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits, E2M1_LUT};

use crate::types::{CpuIsa, MoeWeightFormat};

fn assert_group_slices(k: usize, grp: usize, x_len: usize, bias_len: usize) {
    assert!(
        k.is_multiple_of(grp),
        "k ({k}) must be a multiple of group_size ({grp})"
    );
    assert!(x_len >= k, "x_f32 too short: {x_len} < {k}");
    assert!(
        bias_len >= k / grp,
        "x_bias too short: {bias_len} < {}",
        k / grp
    );
}

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_simd_isa {
    ($isa:expr, $avx512:ident, $avx2:ident, ($($arg:expr),+ $(,)?)) => {
        match $isa {
            CpuIsa::Avx512Bf16 | CpuIsa::Avx512 => {
                // SAFETY: Caller verified `avx512f` (+ `f16c` where required) and slice bounds.
                return unsafe { $avx512($($arg),+) };
            }
            CpuIsa::Avx2 => {
                // SAFETY: Caller verified `avx2` (+ `f16c` where required) and slice bounds.
                return unsafe { $avx2($($arg),+) };
            }
            CpuIsa::Scalar => {}
        }
    };
}

/// Converts FP16 `x_f16[k]` to FP32 and precomputes group bias sums for `fmt`.
pub fn prepare_x_f32(
    isa: CpuIsa,
    fmt: MoeWeightFormat,
    x_f16: &[u16],
    x_f32: &mut [f32],
    x_bias: &mut [f32],
    k: usize,
) {
    let (grp, mul) = (fmt.group_size(), fmt.bias_scale());
    assert!(x_f16.len() >= k, "x_f16 too short: {} < {k}", x_f16.len());
    assert_group_slices(k, grp, x_f32.len(), x_bias.len());
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_simd_isa!(
        isa,
        prepare_x_f32_avx512,
        prepare_x_f32_avx2,
        (x_f16, x_f32, x_bias, k, grp, mul)
    );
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
    isa: CpuIsa,
    fmt: MoeWeightFormat,
    x_f32: &[f32],
    x_bias: &mut [f32],
    k: usize,
) {
    let (grp, mul) = (fmt.group_size(), fmt.bias_scale());
    assert_group_slices(k, grp, x_f32.len(), x_bias.len());
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_simd_isa!(
        isa,
        prepare_x_bias_from_f32_avx512,
        prepare_x_bias_from_f32_avx2,
        (x_f32, x_bias, k, grp, mul)
    );
    let _ = isa;
    for kg in 0..(k / grp) {
        x_bias[kg] = mul * x_f32[kg * grp..(kg + 1) * grp].iter().sum::<f32>();
    }
}

/// Converts an FP32 slice into IEEE-754 binary16 bits using AVX-512 or AVX2 when available.
pub fn convert_f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    dispatch_simd_isa!(
        CpuIsa::resolve_from_env(),
        convert_f32_to_f16_avx512,
        convert_f32_to_f16_avx2,
        (&src[..n], &mut dst[..n])
    );
    for i in 0..n {
        dst[i] = f32_to_f16_bits(src[i]);
    }
}

/// Computes a wrapping `u64` sum across `data` using wide SIMD streaming loads for `isa`.
///
/// Designed for host memory read roofline measurement without unsafe code in callers.
#[must_use]
pub fn sum_u64_stream(isa: CpuIsa, data: &[u64]) -> u64 {
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    dispatch_simd_isa!(isa, sum_u64_stream_avx512, sum_u64_stream_avx2, (data));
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

#[inline]
pub(crate) fn swiglu_softcap_f16_scalar(mut g: f32, mut u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    if gate_cap > 0.0 {
        g = (g / gate_cap).tanh() * gate_cap;
    }
    if up_cap > 0.0 {
        u = (u / up_cap).tanh() * up_cap;
    }
    swiglu_f16_round_scalar(g, u)
}

#[inline]
pub(crate) fn clamped_relu2_scalar(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let y = if clamp_scale > 0.0 {
        clamp_scale * (x / clamp_scale).tanh()
    } else {
        x
    };
    y * y
}

/// Reinterprets a little-endian, 2-byte-aligned byte slice as `&[u16]` with zero copies.
#[inline]
pub(crate) fn as_u16_slice_if_aligned(bytes: &[u8]) -> Option<&[u16]> {
    if !cfg!(target_endian = "little")
        || !bytes.len().is_multiple_of(2)
        || !(bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>())
    {
        return None;
    }
    // SAFETY: Verified little-endian host, even byte length, and 2-byte alignment;
    // every `u16` bit pattern is valid and the returned lifetime is tied to `bytes`.
    Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u16>(), bytes.len() / 2) })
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

/// Exact BF16 encodings of all 16 E2M1 values, duplicated across `[0..16]` and `[16..32]` so
/// AVX-512BW `vpermw` ignores bit 4 and decodes `(nibble_lo16, nibble_hi16)` with zero masking.
#[cfg(target_arch = "x86_64")]
pub(crate) const E2M1_BF16_LUT32: [u16; 32] = {
    let mut lut = [0u16; 32];
    let mut i = 0;
    while i < 16 {
        let bits = E2M1_LUT[i].to_bits();
        assert!(
            bits.trailing_zeros() >= 16,
            "E2M1 value must be bit-exact in BF16"
        );
        let bf16 = (bits >> 16) as u16;
        lut[i] = bf16;
        lut[i + 16] = bf16;
        i += 1;
    }
    lut
};

/// Identity permutation preserving contiguous BF16 pairs `(0,1), (2,3), ..., (30,31)` for `Q8_0`.
#[cfg(target_arch = "x86_64")]
pub(crate) const BF16_PERM_IDENTITY: [i16; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// Permutation table grouping 32 BF16 lanes into 4x8 stride-4 pairs `(0,4), (1,5), (2,6), (3,7)`
/// so each `u32` matches the `(lo16, hi16)` nibbles `(n0, n4), ..., (n3, n7)` extracted by `vpermw`.
#[cfg(target_arch = "x86_64")]
pub(crate) const BF16_PERM_STRIDE4: [i16; 32] = [
    0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15, 16, 20, 17, 21, 18, 22, 19, 23, 24, 28,
    25, 29, 26, 30, 27, 31,
];

/// Permutation table grouping 32 BF16 lanes into 2x16 stride-8 pairs `(0,8), (1,9), ..., (7,15)`
/// for `W3A16_G64` 2+1 split-plane `vpermw` weight decoding.
#[cfg(target_arch = "x86_64")]
pub(crate) const BF16_PERM_STRIDE8: [i16; 32] = [
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 16, 24, 17, 25, 18, 26, 19, 27, 20, 28,
    21, 29, 22, 30, 23, 31,
];

/// Converts FP16 slice (`len` multiple of 32) directly into permuted packed BF16 `u32` pairs
/// using AVX-512 `vcvtph2ps` + `vcvtne2ps2bf16` + `vpermw` (zero FP32 temporary buffer).
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16,f16c`,
/// `src.len() % 32 == 0`, and `dst.len() >= src.len() / 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c")]
pub(crate) unsafe fn pack_bf16_pairs_from_f16_avx512bf16(
    src: &[u16],
    dst: &mut [u32],
    perm: &[i16; 32],
) {
    use core::arch::x86_64::{
        __m256i, __m512bh, __m512i, _mm256_loadu_si256, _mm512_cvtne2ps_pbh, _mm512_cvtph_ps,
        _mm512_loadu_si512, _mm512_permutexvar_epi16, _mm512_storeu_si512,
    };
    debug_assert!(src.len().is_multiple_of(32) && dst.len() >= src.len() / 2);
    let perm_v = _mm512_loadu_si512(perm.as_ptr().cast::<__m512i>());
    let mut i = 0usize;
    while i < src.len() {
        let f0 = _mm512_cvtph_ps(_mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>()));
        let f1 = _mm512_cvtph_ps(_mm256_loadu_si256(
            src.as_ptr().add(i + 16).cast::<__m256i>(),
        ));
        let bh: __m512bh = _mm512_cvtne2ps_pbh(f1, f0);
        // SAFETY: `__m512bh` and `__m512i` have identical 512-bit representation for `vpermw`.
        let bits: __m512i = core::mem::transmute(bh);
        let packed = _mm512_permutexvar_epi16(perm_v, bits);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i / 2).cast::<__m512i>(), packed);
        i += 32;
    }
}

/// Converts FP32 slice (`len` multiple of 32) into permuted packed BF16 `u32` pairs
/// using AVX-512 `vcvtne2ps2bf16` + `vpermw`.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16`,
/// `src.len() % 32 == 0`, and `dst.len() >= src.len() / 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
pub(crate) unsafe fn pack_bf16_pairs_from_f32_avx512bf16(
    src: &[f32],
    dst: &mut [u32],
    perm: &[i16; 32],
) {
    use core::arch::x86_64::{
        __m512bh, __m512i, _mm512_cvtne2ps_pbh, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_permutexvar_epi16, _mm512_storeu_si512,
    };
    debug_assert!(src.len().is_multiple_of(32) && dst.len() >= src.len() / 2);
    let perm_v = _mm512_loadu_si512(perm.as_ptr().cast::<__m512i>());
    let mut i = 0usize;
    while i < src.len() {
        let f0 = _mm512_loadu_ps(src.as_ptr().add(i));
        let f1 = _mm512_loadu_ps(src.as_ptr().add(i + 16));
        let bh: __m512bh = _mm512_cvtne2ps_pbh(f1, f0);
        // SAFETY: `__m512bh` and `__m512i` have identical 512-bit representation for `vpermw`.
        let bits: __m512i = core::mem::transmute(bh);
        let packed = _mm512_permutexvar_epi16(perm_v, bits);
        _mm512_storeu_si512(dst.as_mut_ptr().add(i / 2).cast::<__m512i>(), packed);
        i += 32;
    }
}

/// Accumulates one 8-element 4-bit nibble-packed sub-block (`16` N-rows x `8` K-cols) across
/// `CNT` tokens into dual FP32 accumulators `(acc0, acc1)` using duplicated-LUT `vpermw` + `vdpbf16ps`.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16` and every pointer in
/// `x_pair_ptrs` is valid for reads at `pair_off..pair_off + 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
pub(crate) unsafe fn accum_4bit_sub_avx512bf16<const CNT: usize>(
    p0: core::arch::x86_64::__m512i,
    lut_bf16: core::arch::x86_64::__m512i,
    x_pair_ptrs: &[*const u32; CNT],
    pair_off: usize,
    acc0: &mut [core::arch::x86_64::__m512; CNT],
    acc1: &mut [core::arch::x86_64::__m512; CNT],
) {
    use core::arch::x86_64::{
        __m512bh, _mm512_dpbf16_ps, _mm512_permutexvar_epi16, _mm512_set1_epi32, _mm512_srli_epi32,
    };
    let pairs = [
        p0,
        _mm512_srli_epi32(p0, 4),
        _mm512_srli_epi32(p0, 8),
        _mm512_srli_epi32(p0, 12),
    ];
    for (pair_idx, p_vec) in pairs.into_iter().enumerate() {
        // SAFETY: `vpermw` produces 32 bit-exact BF16 lanes in the same 512-bit register layout as `__m512bh`.
        let w_bh: __m512bh = core::mem::transmute(_mm512_permutexvar_epi16(p_vec, lut_bf16));
        let acc = if (pair_idx & 1) == 0 {
            &mut *acc0
        } else {
            &mut *acc1
        };
        for j in 0..CNT {
            let x_pair = (*x_pair_ptrs[j].add(pair_off + pair_idx)).cast_signed();
            // SAFETY: Reinterpreting broadcast 32-bit `[lo_bf16, hi_bf16]` lanes as `__m512bh`.
            let x_bh: __m512bh = core::mem::transmute(_mm512_set1_epi32(x_pair));
            acc[j] = _mm512_dpbf16_ps(acc[j], w_bh, x_bh);
        }
    }
}

/// Converts 16 `f32` outputs of one Phase-1 tile into 8 stride-4 packed BF16 `u32` pairs
/// (`[0,4,1,5,2,6,3,7 | 8,12,9,13,10,14,11,15]`) and stores directly to `dst`.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16` and `dst` covers 8 `u32`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline]
pub(crate) unsafe fn store_16_f32_as_bf16_stride4_pairs(vals: &[f32; 16], dst: *mut u32) {
    use core::arch::x86_64::{
        __m256bh, __m256i, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
        _mm512_cvtneps_pbh, _mm512_loadu_ps,
    };
    let f = _mm512_loadu_ps(vals.as_ptr());
    let bh: __m256bh = _mm512_cvtneps_pbh(f);
    // SAFETY: `__m256bh` and `__m256i` share identical 256-bit layout for `vpshufb`.
    let bits: __m256i = core::mem::transmute(bh);
    let shuf = _mm256_setr_epi8(
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14,
        15, // lane 0: (0,4),(1,5),(2,6),(3,7)
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14,
        15, // lane 1: (8,12),(9,13),(10,14),(11,15)
    );
    _mm256_storeu_si256(dst.cast::<__m256i>(), _mm256_shuffle_epi8(bits, shuf));
}

/// Scalar E2M1 sub-block accumulation (`16` N-rows x `8` K-cols) shared by `MXFP4_G32` and `NVFP4_G16`.
#[inline]
pub(crate) fn accum_e2m1_sub_scalar(x_sub: &[f32], qw_sub: &[u32], acc: &mut [f32; 16]) {
    for n_in in 0..16 {
        let word = qw_sub[n_in];
        for (j, &xv) in x_sub.iter().enumerate().take(8) {
            let nib = ((word >> (4 * j)) & 0x0F) as usize;
            acc[n_in] += E2M1_LUT[nib] * xv;
        }
    }
}

/// AVX-512F `vpermps` E2M1 sub-block accumulation (`16` N-rows x `8` K-cols) across `CNT` tokens.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,fma` and pointers in `x_ptrs` cover `k_off..k_off + 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(crate) unsafe fn accum_e2m1_sub_avx512<const CNT: usize>(
    mut p: core::arch::x86_64::__m512i,
    lut: core::arch::x86_64::__m512,
    mask_0f: core::arch::x86_64::__m512i,
    x_ptrs: &[*const f32; CNT],
    k_off: usize,
    acc: &mut [core::arch::x86_64::__m512; CNT],
    acc1: &mut core::arch::x86_64::__m512,
) {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_fmadd_ps, _mm512_permutexvar_ps, _mm512_set1_ps, _mm512_srli_epi32,
    };
    for nib in 0..8 {
        let idx = if nib < 7 {
            _mm512_and_si512(p, mask_0f)
        } else {
            p
        };
        let w = _mm512_permutexvar_ps(idx, lut);
        if CNT == 1 {
            let xv = _mm512_set1_ps(*x_ptrs[0].add(k_off + nib));
            if (nib & 1) == 0 {
                acc[0] = _mm512_fmadd_ps(w, xv, acc[0]);
            } else {
                *acc1 = _mm512_fmadd_ps(w, xv, *acc1);
            }
        } else {
            for j in 0..CNT {
                let xv = _mm512_set1_ps(*x_ptrs[j].add(k_off + nib));
                acc[j] = _mm512_fmadd_ps(w, xv, acc[j]);
            }
        }
        if nib < 7 {
            p = _mm512_srli_epi32(p, 4);
        }
    }
}

/// AVX2 sign-magnitude `vpermps` E2M1 sub-block accumulation (`16` N-rows x `8` K-cols) across `CNT` tokens.
///
/// # Safety
///
/// Caller must ensure host supports `avx2,fma` and pointers in `x_ptrs` cover `k_off..k_off + 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "register-resident AVX2 inner-loop masks and accumulators"
)]
pub(crate) unsafe fn accum_e2m1_sub_avx2<const CNT: usize>(
    mut p_lo: core::arch::x86_64::__m256i,
    mut p_hi: core::arch::x86_64::__m256i,
    lut_mag: core::arch::x86_64::__m256,
    mask_07: core::arch::x86_64::__m256i,
    mask_08: core::arch::x86_64::__m256i,
    x_ptrs: &[*const f32; CNT],
    k_off: usize,
    acc_lo: &mut [core::arch::x86_64::__m256; CNT],
    acc_hi: &mut [core::arch::x86_64::__m256; CNT],
) {
    use core::arch::x86_64::{
        _mm256_and_si256, _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_permutevar8x32_ps,
        _mm256_set1_ps, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_xor_ps,
    };
    for nib in 0..8 {
        let mag_lo = _mm256_permutevar8x32_ps(lut_mag, _mm256_and_si256(p_lo, mask_07));
        let sgn_lo = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(p_lo, mask_08), 28));
        let w_lo = _mm256_xor_ps(mag_lo, sgn_lo);

        let mag_hi = _mm256_permutevar8x32_ps(lut_mag, _mm256_and_si256(p_hi, mask_07));
        let sgn_hi = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(p_hi, mask_08), 28));
        let w_hi = _mm256_xor_ps(mag_hi, sgn_hi);

        for j in 0..CNT {
            let xv = _mm256_set1_ps(*x_ptrs[j].add(k_off + nib));
            acc_lo[j] = _mm256_fmadd_ps(w_lo, xv, acc_lo[j]);
            acc_hi[j] = _mm256_fmadd_ps(w_hi, xv, acc_hi[j]);
        }
        if nib < 7 {
            p_lo = _mm256_srli_epi32(p_lo, 4);
            p_hi = _mm256_srli_epi32(p_hi, 4);
        }
    }
}

/// Prefetches the next FP4 `K_BLOCK` weight + scale slices when `kb + 1 < num_kblk`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn prefetch_fp4_next_kblk(
    qw_blk: *const u32,
    sc_blk: *const u8,
    kb: usize,
    num_kblk: usize,
    qw_stride: usize,
    sc_stride: usize,
) {
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    if kb + 1 < num_kblk {
        _mm_prefetch::<_MM_HINT_T0>(qw_blk.add(qw_stride).cast::<i8>());
        _mm_prefetch::<_MM_HINT_T0>(sc_blk.add(sc_stride).cast::<i8>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_u64_stream_matches_scalar_across_isas() {
        let data: Vec<u64> = (0..137u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234_5678_9abc)
            .collect();
        let expected = sum_u64_stream(CpuIsa::Scalar, &data);
        assert_eq!(sum_u64_stream(CpuIsa::Avx2, &data), expected);
        assert_eq!(sum_u64_stream(CpuIsa::Avx512, &data), expected);
        assert_eq!(sum_u64_stream(CpuIsa::Avx512Bf16, &data), expected);
    }
}
