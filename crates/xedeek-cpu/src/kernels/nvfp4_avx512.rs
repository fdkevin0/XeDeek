//! Native `NVFP4_G16` (`E2M1` + per-16 OCP `FP8_E4M3FN` + FP32 `global_scale`) CPU kernels
//! (`AVX512-VBMI`+`AVX512-BF16`, `AVX512-BF16`, `AVX-512F`, `AVX2`, and `Scalar`).
//!
//! Operates directly on the canonical GPU [`Nvfp4G16Spec`] tiled layout with zero weight
//! transposing and zero intermediate `Q8_0` activation scratch.

use xedeek_core::quant::nvfp4::{fp8_e4m3fn_lut, validate_nvfp4_shape, Nvfp4G16Spec};
use xedeek_core::quant::{f16_bits_to_f32, E2M1_LUT};
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::scratch::{
    check_fp4_io_f16, check_route_weights_len, collect_fp4_active_groups, ensure_zeroed,
    run_and_reduce_fp4_tls, ScratchBuffers,
};
#[cfg(target_arch = "x86_64")]
use crate::simd_util::{
    accum_4bit_sub_avx512bf16, accum_e2m1_sub_avx2, accum_e2m1_sub_avx512,
    pack_bf16_pairs_from_f16_avx512bf16, prefetch_fp4_next_kblk,
    store_16_f32_as_bf16_stride4_pairs, BF16_PERM_STRIDE4, E2M1_BF16_LUT32,
};
use crate::simd_util::{accum_e2m1_sub_scalar, convert_f32_to_f16, swiglu_f16_round_scalar};
#[cfg(target_arch = "x86_64")]
use crate::types::cpu_supports_avx512_vbmi_moe;
use crate::types::{CpuMoeIsa, Nvfp4ExpertGroup, Nvfp4ExpertView};

const K_BLK: usize = Nvfp4G16Spec::K_BLOCK; // 64
const GRPS_PER_KBLK: usize = Nvfp4G16Spec::GROUPS_PER_KBLOCK; // 4
const SUBS_PER_GRP: usize = Nvfp4G16Spec::SUBS_PER_GROUP; // 2
const U32_PER_KBLK: usize = Nvfp4G16Spec::SUBS_PER_KBLOCK * Nvfp4G16Spec::TILE_N; // 128
const SC_PER_KBLK: usize = GRPS_PER_KBLK * Nvfp4G16Spec::TILE_N; // 64

/// Exact BF16 bit encoding of non-negative OCP `FP8_E4M3FN` code `0..=127` (`0x7F` NaN -> `0`).
#[cfg(target_arch = "x86_64")]
const fn e4m3fn_mag_to_bf16(code: usize) -> u16 {
    let exp = (code >> 3) & 0x0F;
    let mant = code & 0x07;
    if code == 0 || (exp == 0x0F && mant == 0x07) {
        return 0;
    }
    if exp == 0 {
        let msb = (mant as u32).ilog2();
        let bf16_exp = (118 + msb) as u16;
        let bf16_mant = (((mant as u32) << (7 - msb)) & 0x7F) as u16;
        (bf16_exp << 7) | bf16_mant
    } else {
        let bf16_exp = (120 + exp) as u16;
        let bf16_mant = (mant as u16) << 4;
        (bf16_exp << 7) | bf16_mant
    }
}

/// 128-entry low-byte BF16 LUT for `AVX512-VBMI` `vpermt2b` decoding of OCP `FP8_E4M3FN`.
#[cfg(target_arch = "x86_64")]
const E4M3_BF16_LO_LUT: [u8; 128] = {
    let mut lut = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        lut[i] = (e4m3fn_mag_to_bf16(i) & 0xFF) as u8;
        i += 1;
    }
    lut
};

/// 128-entry high-byte BF16 LUT for `AVX512-VBMI` `vpermt2b` decoding of OCP `FP8_E4M3FN`.
#[cfg(target_arch = "x86_64")]
const E4M3_BF16_HI_LUT: [u8; 128] = {
    let mut lut = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        lut[i] = (e4m3fn_mag_to_bf16(i) >> 8) as u8;
        i += 1;
    }
    lut
};

#[inline]
fn swiglu_softcap_f16_scalar(mut g: f32, mut u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    if gate_cap > 0.0 {
        g = (g / gate_cap).tanh() * gate_cap;
    }
    if up_cap > 0.0 {
        u = (u / up_cap).tanh() * up_cap;
    }
    swiglu_f16_round_scalar(g, u)
}

/// Scalar reference `NVFP4_G16` GEMV for one 16-row tile (`[16, num_kblk * 64]`).
#[inline]
fn gemv_nvfp4_tile_scalar(
    x_f32: &[f32],
    qw_tile: &[u32],
    sc_tile: &[u8],
    global_scale: f32,
    num_kblk: usize,
) -> [f32; 16] {
    let e4m3_lut = fp8_e4m3fn_lut();
    let mut out = [0.0f32; 16];
    for kb in 0..num_kblk {
        let qw_blk = &qw_tile[kb * U32_PER_KBLK..];
        let sc_blk = &sc_tile[kb * SC_PER_KBLK..];
        for g in 0..GRPS_PER_KBLK {
            let mut acc = [0.0f32; 16];
            for sub_in_g in 0..SUBS_PER_GRP {
                let sub = g * SUBS_PER_GRP + sub_in_g;
                accum_e2m1_sub_scalar(
                    &x_f32[kb * K_BLK + sub * 8..],
                    &qw_blk[sub * 16..sub * 16 + 16],
                    &mut acc,
                );
            }
            for n_in in 0..16 {
                out[n_in] += acc[n_in] * e4m3_lut[sc_blk[g * 16 + n_in] as usize];
            }
        }
    }
    for v in &mut out {
        *v *= global_scale;
    }
    out
}

/// Decodes 16 consecutive OCP `FP8_E4M3FN` bytes into 16 FP32 scales using AVX-512F L1-hot gather.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl` and `ptr` covers 16 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn decode_fp8_e4m3_16_gather_avx512(
    ptr: *const u8,
    lut_ptr: *const f32,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{__m128i, _mm512_cvtepu8_epi32, _mm512_i32gather_ps, _mm_loadu_si128};
    let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.cast::<__m128i>()));
    _mm512_i32gather_ps::<4>(idx, lut_ptr)
}

/// Decodes all 64 `FP8_E4M3FN` scale bytes of one `K_BLOCK` (4 groups x 16 rows) into
/// 4 bit-exact FP32 scale vectors using two 128-entry `AVX512-VBMI` `vpermt2b` instructions.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512vbmi` and `sc_blk` covers 64 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_fp8_e4m3_kblk_vbmi(
    sc_blk: *const u8,
    lo_a: core::arch::x86_64::__m512i,
    lo_b: core::arch::x86_64::__m512i,
    hi_a: core::arch::x86_64::__m512i,
    hi_b: core::arch::x86_64::__m512i,
) -> [core::arch::x86_64::__m512; 4] {
    use core::arch::x86_64::{
        __m512i, _mm256_set_m128i, _mm512_and_si512, _mm512_castsi512_ps, _mm512_castsi512_si128,
        _mm512_cmpeq_epi8_mask, _mm512_cvtepu16_epi32, _mm512_extracti32x4_epi32,
        _mm512_loadu_si512, _mm512_maskz_mov_epi8, _mm512_or_si512, _mm512_permutex2var_epi8,
        _mm512_set1_epi8, _mm512_slli_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };
    let raw64 = _mm512_loadu_si512(sc_blk.cast::<__m512i>());
    let mask_7f = _mm512_set1_epi8(0x7F);
    let mask_80 = _mm512_set1_epi8(-128i8);
    let idx64 = _mm512_and_si512(raw64, mask_7f);
    let not_nan = !_mm512_cmpeq_epi8_mask(idx64, mask_7f);
    let sign64 = _mm512_maskz_mov_epi8(not_nan, _mm512_and_si512(raw64, mask_80));
    let lo64 = _mm512_permutex2var_epi8(lo_a, idx64, lo_b);
    let hi64 = _mm512_or_si512(_mm512_permutex2var_epi8(hi_a, idx64, hi_b), sign64);

    let to_f32 = |lo16, hi16| {
        let bf16 = _mm256_set_m128i(_mm_unpackhi_epi8(lo16, hi16), _mm_unpacklo_epi8(lo16, hi16));
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16), 16))
    };
    [
        to_f32(_mm512_castsi512_si128(lo64), _mm512_castsi512_si128(hi64)),
        to_f32(
            _mm512_extracti32x4_epi32::<1>(lo64),
            _mm512_extracti32x4_epi32::<1>(hi64),
        ),
        to_f32(
            _mm512_extracti32x4_epi32::<2>(lo64),
            _mm512_extracti32x4_epi32::<2>(hi64),
        ),
        to_f32(
            _mm512_extracti32x4_epi32::<3>(lo64),
            _mm512_extracti32x4_epi32::<3>(hi64),
        ),
    ]
}

/// AVX-512 VBMI + BF16 (`vpermt2b` 128-entry E4M3 scale decode + `vpermw` E2M1 + `vdpbf16ps`)
/// `NVFP4_G16` GEMV for one 16-row tile across `CNT` tokens.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma` and
/// pointers cover `num_kblk` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma")]
#[inline]
unsafe fn gemv_nvfp4_tile_avx512_bf16_vbmi<const CNT: usize>(
    x_pair_ptrs: &[*const u32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    global_scale: f32,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let lut_bf16 = _mm512_loadu_si512(E2M1_BF16_LUT32.as_ptr().cast::<__m512i>());
    let lo_a = _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().cast::<__m512i>());
    let lo_b = _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().add(64).cast::<__m512i>());
    let hi_a = _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().cast::<__m512i>());
    let hi_b = _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().add(64).cast::<__m512i>());
    let gs_v = _mm512_set1_ps(global_scale);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        prefetch_fp4_next_kblk(qw_blk, sc_blk, kb, num_kblk, U32_PER_KBLK, SC_PER_KBLK);
        let sc_f32 = decode_fp8_e4m3_kblk_vbmi(sc_blk, lo_a, lo_b, hi_a, hi_b);
        for (g, &sc_g) in sc_f32.iter().enumerate() {
            let mut acc0 = [_mm512_setzero_ps(); CNT];
            let mut acc1 = [_mm512_setzero_ps(); CNT];
            for sub_in_g in 0..SUBS_PER_GRP {
                let sub = g * SUBS_PER_GRP + sub_in_g;
                let p0 = _mm512_loadu_si512(qw_blk.add(sub * 16).cast::<__m512i>());
                accum_4bit_sub_avx512bf16(
                    p0,
                    lut_bf16,
                    x_pair_ptrs,
                    kb * (K_BLK / 2) + sub * 4,
                    &mut acc0,
                    &mut acc1,
                );
            }
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), sc_g, totals[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm512_storeu_ps(out[j].as_mut_ptr(), _mm512_mul_ps(totals[j], gs_v));
    }
    out
}

/// AVX-512 BF16 fallback (when `avx512bf16` is available without `avx512vbmi`).
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16,fma` and valid bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
unsafe fn gemv_nvfp4_tile_avx512_bf16_gather<const CNT: usize>(
    x_pair_ptrs: &[*const u32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    global_scale: f32,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let lut_bf16 = _mm512_loadu_si512(E2M1_BF16_LUT32.as_ptr().cast::<__m512i>());
    let e4m3_ptr = fp8_e4m3fn_lut().as_ptr();
    let gs_v = _mm512_set1_ps(global_scale);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        prefetch_fp4_next_kblk(qw_blk, sc_blk, kb, num_kblk, U32_PER_KBLK, SC_PER_KBLK);
        for g in 0..GRPS_PER_KBLK {
            let mut acc0 = [_mm512_setzero_ps(); CNT];
            let mut acc1 = [_mm512_setzero_ps(); CNT];
            for sub_in_g in 0..SUBS_PER_GRP {
                let sub = g * SUBS_PER_GRP + sub_in_g;
                let p0 = _mm512_loadu_si512(qw_blk.add(sub * 16).cast::<__m512i>());
                accum_4bit_sub_avx512bf16(
                    p0,
                    lut_bf16,
                    x_pair_ptrs,
                    kb * (K_BLK / 2) + sub * 4,
                    &mut acc0,
                    &mut acc1,
                );
            }
            let sc_g = decode_fp8_e4m3_16_gather_avx512(sc_blk.add(g * 16), e4m3_ptr);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), sc_g, totals[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm512_storeu_ps(out[j].as_mut_ptr(), _mm512_mul_ps(totals[j], gs_v));
    }
    out
}

/// AVX-512F `vpermps` E2M1 + L1-hot E4M3 gather `NVFP4_G16` GEMV for one 16-row tile.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,fma` and valid pointer bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
unsafe fn gemv_nvfp4_tile_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    global_scale: f32,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_mul_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let lut = _mm512_loadu_ps(E2M1_LUT.as_ptr());
    let mask_0f = _mm512_set1_epi32(0x0F);
    let e4m3_ptr = fp8_e4m3fn_lut().as_ptr();
    let gs_v = _mm512_set1_ps(global_scale);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        prefetch_fp4_next_kblk(qw_blk, sc_blk, kb, num_kblk, U32_PER_KBLK, SC_PER_KBLK);
        for g in 0..GRPS_PER_KBLK {
            let mut acc = [_mm512_setzero_ps(); CNT];
            let mut acc1 = _mm512_setzero_ps();
            for sub_in_g in 0..SUBS_PER_GRP {
                let sub = g * SUBS_PER_GRP + sub_in_g;
                let p = _mm512_loadu_si512(qw_blk.add(sub * 16).cast::<__m512i>());
                accum_e2m1_sub_avx512(
                    p,
                    lut,
                    mask_0f,
                    x_ptrs,
                    kb * K_BLK + sub * 8,
                    &mut acc,
                    &mut acc1,
                );
            }
            if CNT == 1 {
                acc[0] = _mm512_add_ps(acc[0], acc1);
            }
            let sc_f32 = decode_fp8_e4m3_16_gather_avx512(sc_blk.add(g * 16), e4m3_ptr);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(acc[j], sc_f32, totals[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm512_storeu_ps(out[j].as_mut_ptr(), _mm512_mul_ps(totals[j], gs_v));
    }
    out
}

/// AVX2 sign-magnitude `vpermps` E2M1 + L1-hot E4M3 gather `NVFP4_G16` GEMV for one 16-row tile.
///
/// # Safety
///
/// Caller must ensure host supports `avx2,fma` and pointers cover tile bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn gemv_nvfp4_tile_avx2<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    global_scale: f32,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_cvtepu8_epi32, _mm256_fmadd_ps, _mm256_i32gather_ps,
        _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm_loadl_epi64, _mm_prefetch, _MM_HINT_T0,
    };

    let lut_mag = _mm256_loadu_ps(E2M1_LUT.as_ptr());
    let mask_07 = _mm256_set1_epi32(0x07);
    let mask_08 = _mm256_set1_epi32(0x08);
    let e4m3_ptr = fp8_e4m3fn_lut().as_ptr();
    let gs_v = _mm256_set1_ps(global_scale);
    let mut totals_lo = [_mm256_setzero_ps(); CNT];
    let mut totals_hi = [_mm256_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        if kb + 1 < num_kblk {
            _mm_prefetch::<_MM_HINT_T0>(qw_blk.add(U32_PER_KBLK).cast::<i8>());
        }
        for g in 0..GRPS_PER_KBLK {
            let mut acc_lo = [_mm256_setzero_ps(); CNT];
            let mut acc_hi = [_mm256_setzero_ps(); CNT];
            for sub_in_g in 0..SUBS_PER_GRP {
                let sub = g * SUBS_PER_GRP + sub_in_g;
                let p_lo = _mm256_loadu_si256(qw_blk.add(sub * 16).cast::<__m256i>());
                let p_hi = _mm256_loadu_si256(qw_blk.add(sub * 16 + 8).cast::<__m256i>());
                accum_e2m1_sub_avx2(
                    p_lo,
                    p_hi,
                    lut_mag,
                    mask_07,
                    mask_08,
                    x_ptrs,
                    kb * K_BLK + sub * 8,
                    &mut acc_lo,
                    &mut acc_hi,
                );
            }
            let sc_lo = _mm256_i32gather_ps::<4>(
                e4m3_ptr,
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(sc_blk.add(g * 16).cast::<__m128i>())),
            );
            let sc_hi = _mm256_i32gather_ps::<4>(
                e4m3_ptr,
                _mm256_cvtepu8_epi32(_mm_loadl_epi64(sc_blk.add(g * 16 + 8).cast::<__m128i>())),
            );
            for j in 0..CNT {
                totals_lo[j] = _mm256_fmadd_ps(acc_lo[j], sc_lo, totals_lo[j]);
                totals_hi[j] = _mm256_fmadd_ps(acc_hi[j], sc_hi, totals_hi[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm256_storeu_ps(out[j].as_mut_ptr(), _mm256_mul_ps(totals_lo[j], gs_v));
        _mm256_storeu_ps(
            out[j].as_mut_ptr().add(8),
            _mm256_mul_ps(totals_hi[j], gs_v),
        );
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) enum Nvfp4TileInput<'a> {
    F32(&'a [f32]),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(&'a [u32]),
}

#[derive(Clone, Copy)]
enum Nvfp4PhaseOut {
    F32(SyncMutPtr<f32>),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(SyncMutPtr<u32>),
}

/// Evaluates one `NVFP4_G16` 16-row tile across `1..=4` tokens on `isa`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-allocation tile GEMV dispatcher"
)]
pub(crate) fn dispatch_nvfp4_tile(
    isa: CpuMoeIsa,
    input: Nvfp4TileInput<'_>,
    x_offsets: &[usize],
    qw_tile: &[u32],
    sc_tile: &[u8],
    global_scale: f32,
    num_kblk: usize,
    out_rows: &mut [[f32; 16]],
) {
    let cnt = x_offsets.len();
    debug_assert!((1..=4).contains(&cnt) && out_rows.len() == cnt);
    #[cfg(target_arch = "x86_64")]
    if let Nvfp4TileInput::Bf16Pairs(x_pairs) = input {
        let use_vbmi = cpu_supports_avx512_vbmi_moe();
        macro_rules! run_bf16 {
            ($c:expr) => {{
                let ptrs: [*const u32; $c] = std::array::from_fn(|j| {
                    // SAFETY: `x_offsets[j] / 2 + num_kblk * 32 <= x_pairs.len()` validated up-front.
                    unsafe { x_pairs.as_ptr().add(x_offsets[j] / 2) }
                });
                let res = if use_vbmi {
                    // SAFETY: Verified `Avx512Bf16` + `avx512vbmi` and validated slice bounds.
                    unsafe {
                        gemv_nvfp4_tile_avx512_bf16_vbmi::<$c>(
                            &ptrs,
                            qw_tile.as_ptr(),
                            sc_tile.as_ptr(),
                            global_scale,
                            num_kblk,
                        )
                    }
                } else {
                    // SAFETY: Verified `Avx512Bf16` via `clamp_to_supported()` and validated bounds.
                    unsafe {
                        gemv_nvfp4_tile_avx512_bf16_gather::<$c>(
                            &ptrs,
                            qw_tile.as_ptr(),
                            sc_tile.as_ptr(),
                            global_scale,
                            num_kblk,
                        )
                    }
                };
                out_rows[..$c].copy_from_slice(&res);
                return;
            }};
        }
        match cnt {
            1 => run_bf16!(1),
            2 => run_bf16!(2),
            3 => run_bf16!(3),
            4 => run_bf16!(4),
            _ => return,
        }
    }
    let Nvfp4TileInput::F32(x_f32) = input else {
        unreachable!("Bf16Pairs handled on x86_64 above");
    };
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! run_f32_simd {
            ($fn_name:ident, $c:expr) => {{
                let ptrs: [*const f32; $c] = std::array::from_fn(|j| {
                    // SAFETY: `x_offsets[j] + num_kblk * 64 <= x_f32.len()` validated up-front.
                    unsafe { x_f32.as_ptr().add(x_offsets[j]) }
                });
                // SAFETY: ISA checked via `clamp_to_supported()` and slice lengths validated up-front.
                let res = unsafe {
                    $fn_name::<$c>(
                        &ptrs,
                        qw_tile.as_ptr(),
                        sc_tile.as_ptr(),
                        global_scale,
                        num_kblk,
                    )
                };
                out_rows[..$c].copy_from_slice(&res);
                return;
            }};
        }
        match (isa, cnt) {
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 1) => {
                run_f32_simd!(gemv_nvfp4_tile_avx512, 1)
            }
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 2) => {
                run_f32_simd!(gemv_nvfp4_tile_avx512, 2)
            }
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 3) => {
                run_f32_simd!(gemv_nvfp4_tile_avx512, 3)
            }
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 4) => {
                run_f32_simd!(gemv_nvfp4_tile_avx512, 4)
            }
            (CpuMoeIsa::Avx2, 1) => run_f32_simd!(gemv_nvfp4_tile_avx2, 1),
            (CpuMoeIsa::Avx2, 2) => run_f32_simd!(gemv_nvfp4_tile_avx2, 2),
            (CpuMoeIsa::Avx2, 3) => run_f32_simd!(gemv_nvfp4_tile_avx2, 3),
            (CpuMoeIsa::Avx2, 4) => run_f32_simd!(gemv_nvfp4_tile_avx2, 4),
            _ => {}
        }
    }
    let _ = isa;
    for j in 0..cnt {
        out_rows[j] = gemv_nvfp4_tile_scalar(
            &x_f32[x_offsets[j]..],
            qw_tile,
            sc_tile,
            global_scale,
            num_kblk,
        );
    }
}

/// Parameters for grouped cold `NVFP4_G16` SwiGLU expert evaluation.
#[derive(Clone, Copy)]
pub(crate) struct Nvfp4EvalReq<'a> {
    pub(crate) x_f16: &'a [u16],
    pub(crate) num_tokens: usize,
    pub(crate) groups: &'a [Nvfp4ExpertGroup<'a>],
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) gate_cap: f32,
    pub(crate) up_cap: f32,
}

fn validate_nvfp4_groups(
    sc: &mut ScratchBuffers,
    req: &Nvfp4EvalReq<'_>,
) -> Result<usize, CpuMoeError> {
    if !req.gate_cap.is_finite() || !req.up_cap.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "NVFP4 softcap bounds must be finite",
        ));
    }
    validate_nvfp4_shape(req.inter, req.hidden)?;
    validate_nvfp4_shape(req.hidden, req.inter)?;

    collect_fp4_active_groups(sc, req.groups, req.num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(req.hidden, req.inter),
        )
    })
}

fn run_nvfp4_gu_phase(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    req: &Nvfp4EvalReq<'_>,
    active_groups: &[usize],
    slot_offs: &[usize],
    in_slice: Nvfp4TileInput<'_>,
    mid_out: Nvfp4PhaseOut,
) {
    let kblks = req.hidden / K_BLK;
    let tiles = req.inter / Nvfp4G16Spec::TILE_N;
    let (tile_qw, tile_sc) = (kblks * U32_PER_KBLK, kblks * SC_PER_KBLK);
    let num_tasks = active_groups.len() * tiles;
    pool.run(|tid, num_threads| {
        let start = (num_tasks * tid) / num_threads;
        let end = (num_tasks * (tid + 1)) / num_threads;
        let mut in_offs = [0usize; 4];
        let mut g_rows = [[0.0f32; 16]; 4];
        let mut u_rows = [[0.0f32; 16]; 4];
        for task_id in start..end {
            let (ag, tile) = (task_id / tiles, task_id % tiles);
            let g = &req.groups[active_groups[ag]];
            let slot_base = slot_offs[ag];
            let e = g.expert;
            let (g_qw, u_qw) = (
                &e.gate_up_qw[(2 * tile) * tile_qw..(2 * tile + 1) * tile_qw],
                &e.gate_up_qw[(2 * tile + 1) * tile_qw..(2 * tile + 2) * tile_qw],
            );
            let (g_sc, u_sc) = (
                &e.gate_up_sc[(2 * tile) * tile_sc..(2 * tile + 1) * tile_sc],
                &e.gate_up_sc[(2 * tile + 1) * tile_sc..(2 * tile + 2) * tile_sc],
            );
            let mut i = 0;
            while i < g.token_indices.len() {
                let cnt = (g.token_indices.len() - i).min(4);
                for (j, off) in in_offs.iter_mut().enumerate().take(cnt) {
                    *off = g.token_indices[i + j] * req.hidden;
                }
                dispatch_nvfp4_tile(
                    isa,
                    in_slice,
                    &in_offs[..cnt],
                    g_qw,
                    g_sc,
                    e.gate_s2,
                    kblks,
                    &mut g_rows[..cnt],
                );
                dispatch_nvfp4_tile(
                    isa,
                    in_slice,
                    &in_offs[..cnt],
                    u_qw,
                    u_sc,
                    e.up_s2,
                    kblks,
                    &mut u_rows[..cnt],
                );
                for j in 0..cnt {
                    let act: [f32; 16] = std::array::from_fn(|lane| {
                        swiglu_softcap_f16_scalar(
                            g_rows[j][lane],
                            u_rows[j][lane],
                            req.gate_cap,
                            req.up_cap,
                        )
                    });
                    match mid_out {
                        Nvfp4PhaseOut::F32(dst_f32) => {
                            let dst_off = (slot_base + i + j) * req.inter + tile * 16;
                            for (lane, &val) in act.iter().enumerate() {
                                // SAFETY: `(slot_base + i + j, tile)` is unique across Phase-1 tasks.
                                unsafe {
                                    dst_f32.ptr().add(dst_off + lane).write(val);
                                }
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        Nvfp4PhaseOut::Bf16Pairs(dst_bf16) => {
                            let dst_off = (slot_base + i + j) * (req.inter / 2) + tile * 8;
                            // SAFETY: Host supports `Avx512Bf16` and `(slot_base + i + j, tile)` owns 8 unique `u32` pairs.
                            unsafe {
                                store_16_f32_as_bf16_stride4_pairs(
                                    &act,
                                    dst_bf16.ptr().add(dst_off),
                                );
                            }
                        }
                    }
                }
                i += cnt;
            }
        }
    });
}

fn run_nvfp4_dn_phase(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    req: &Nvfp4EvalReq<'_>,
    active_groups: &[usize],
    slot_offs: &[usize],
    mid_slice: Nvfp4TileInput<'_>,
    tls_y: SyncMutPtr<f32>,
) {
    let total_elems = req.num_tokens * req.hidden;
    let kblks = req.inter / K_BLK;
    let tiles = req.hidden / Nvfp4G16Spec::TILE_N;
    let (tile_qw, tile_sc) = (kblks * U32_PER_KBLK, kblks * SC_PER_KBLK);
    let num_tasks = active_groups.len() * tiles;
    pool.run(|tid, num_threads| {
        let start = (num_tasks * tid) / num_threads;
        let end = (num_tasks * (tid + 1)) / num_threads;
        let mut in_offs = [0usize; 4];
        let mut d_rows = [[0.0f32; 16]; 4];
        for task_id in start..end {
            let (ag, tile) = (task_id / tiles, task_id % tiles);
            let g = &req.groups[active_groups[ag]];
            let slot_base = slot_offs[ag];
            let e = g.expert;
            let qw = &e.down_qw[tile * tile_qw..(tile + 1) * tile_qw];
            let sc_b = &e.down_sc[tile * tile_sc..(tile + 1) * tile_sc];
            let mut i = 0;
            while i < g.token_indices.len() {
                let cnt = (g.token_indices.len() - i).min(4);
                for (j, off) in in_offs.iter_mut().enumerate().take(cnt) {
                    *off = (slot_base + i + j) * req.inter;
                }
                dispatch_nvfp4_tile(
                    isa,
                    mid_slice,
                    &in_offs[..cnt],
                    qw,
                    sc_b,
                    e.down_s2,
                    kblks,
                    &mut d_rows[..cnt],
                );
                for (j, row) in d_rows.iter().enumerate().take(cnt) {
                    let (tok, wt) = (g.token_indices[i + j], g.route_weights[i + j]);
                    let dst_off = tid * total_elems + tok * req.hidden + tile * 16;
                    for (lane, &val) in row.iter().enumerate() {
                        // SAFETY: `tid` exclusively owns `tls_y[tid * total_elems..(tid + 1) * total_elems]`.
                        unsafe {
                            *tls_y.ptr().add(dst_off + lane) += val * wt;
                        }
                    }
                }
                i += cnt;
            }
        }
    });
}

/// Evaluates grouped cold `NVFP4_G16` SwiGLU experts over `SpinPool` into FP16 `y_out_f16`.
pub(crate) fn eval_nvfp4_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    req: Nvfp4EvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = check_fp4_io_f16(req.x_f16, y_out_f16, req.num_tokens, req.hidden)?;
    if req.groups.is_empty() || req.num_tokens == 0 {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    let total_slots = validate_nvfp4_groups(sc, &req)?;
    if sc.active_groups.is_empty() {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    let _guard = InferenceActiveGuard::acquire();
    let isa = isa.clamp_to_supported();
    let nt = pool.num_threads();
    run_and_reduce_fp4_tls(
        sc,
        nt,
        total_slots,
        req.inter,
        total_elems,
        |sc, mid_elems| {
            let tls_ptr = SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr());
            #[cfg(target_arch = "x86_64")]
            if isa == CpuMoeIsa::Avx512Bf16 {
                let (x_pairs_len, mid_pairs_len) = (total_elems / 2, mid_elems / 2);
                ensure_zeroed(&mut sc.x_bf16_pairs, x_pairs_len);
                ensure_zeroed(&mut sc.mid_bf16_pairs, mid_pairs_len);
                // SAFETY: `isa == Avx512Bf16` after `clamp_to_supported()`, `total_elems % 64 == 0`.
                unsafe {
                    pack_bf16_pairs_from_f16_avx512bf16(
                        &req.x_f16[..total_elems],
                        &mut sc.x_bf16_pairs[..x_pairs_len],
                        &BF16_PERM_STRIDE4,
                    );
                }
                run_nvfp4_gu_phase(
                    pool,
                    isa,
                    &req,
                    &sc.active_groups,
                    &sc.group_slot_off,
                    Nvfp4TileInput::Bf16Pairs(&sc.x_bf16_pairs[..x_pairs_len]),
                    Nvfp4PhaseOut::Bf16Pairs(SyncMutPtr::new(sc.mid_bf16_pairs.as_mut_ptr())),
                );
                run_nvfp4_dn_phase(
                    pool,
                    isa,
                    &req,
                    &sc.active_groups,
                    &sc.group_slot_off,
                    Nvfp4TileInput::Bf16Pairs(&sc.mid_bf16_pairs[..mid_pairs_len]),
                    tls_ptr,
                );
                return;
            }
            eval_nvfp4_f32_phases(pool, sc, isa, &req, total_elems, mid_elems, tls_ptr);
        },
        |acc| convert_f32_to_f16(acc, &mut y_out_f16[..total_elems]),
    )
}

fn eval_nvfp4_f32_phases(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    req: &Nvfp4EvalReq<'_>,
    total_elems: usize,
    mid_elems: usize,
    tls_ptr: SyncMutPtr<f32>,
) {
    ensure_zeroed(&mut sc.x_f32, total_elems);
    ensure_zeroed(&mut sc.mid_f32, mid_elems);
    for (dst, &src) in sc.x_f32[..total_elems]
        .iter_mut()
        .zip(req.x_f16[..total_elems].iter())
    {
        *dst = f16_bits_to_f32(src);
    }
    run_nvfp4_gu_phase(
        pool,
        isa,
        req,
        &sc.active_groups,
        &sc.group_slot_off,
        Nvfp4TileInput::F32(&sc.x_f32[..total_elems]),
        Nvfp4PhaseOut::F32(SyncMutPtr::new(sc.mid_f32.as_mut_ptr())),
    );
    run_nvfp4_dn_phase(
        pool,
        isa,
        req,
        &sc.active_groups,
        &sc.group_slot_off,
        Nvfp4TileInput::F32(&sc.mid_f32[..mid_elems]),
        tls_ptr,
    );
}

/// Convenience wrapper validating single-token (`M = 1`) `NVFP4_G16` expert list.
pub(crate) fn eval_nvfp4_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    x_f16: &[u16],
    (experts, route_weights): (&[Nvfp4ExpertView<'_>], &[f32]),
    (hidden, inter, gate_cap, up_cap): (usize, usize, f32, f32),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    check_route_weights_len(route_weights.len(), experts.len())?;
    const TOK0: [usize; 1] = [0];
    let groups: Vec<Nvfp4ExpertGroup<'_>> = experts
        .iter()
        .enumerate()
        .map(|(i, &expert)| Nvfp4ExpertGroup {
            expert,
            token_indices: &TOK0,
            route_weights: &route_weights[i..=i],
        })
        .collect();
    eval_nvfp4_core(
        pool,
        sc,
        isa,
        Nvfp4EvalReq {
            x_f16,
            num_tokens: 1,
            groups: &groups,
            hidden,
            inter,
            gate_cap,
            up_cap,
        },
        y_out_f16,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::quant::nvfp4::decode_fp8_e4m3_to_f32;

    #[cfg(target_arch = "x86_64")]
    fn verify_vbmi_e4m3_all_256_codes() {
        if !cpu_supports_avx512_vbmi_moe() {
            return;
        }
        // SAFETY: Guarded by `cpu_supports_avx512_vbmi_moe()`.
        unsafe {
            use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_ps};
            let lo_a = _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().cast::<__m512i>());
            let lo_b = _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().add(64).cast::<__m512i>());
            let hi_a = _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().cast::<__m512i>());
            let hi_b = _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().add(64).cast::<__m512i>());
            for chunk in 0..4usize {
                let raw: [u8; 64] = std::array::from_fn(|i| (chunk * 64 + i) as u8);
                let vecs = decode_fp8_e4m3_kblk_vbmi(raw.as_ptr(), lo_a, lo_b, hi_a, hi_b);
                for (g, &v) in vecs.iter().enumerate() {
                    let mut out = [0.0f32; 16];
                    _mm512_storeu_ps(out.as_mut_ptr(), v);
                    for lane in 0..16 {
                        let byte = raw[g * 16 + lane];
                        let expected = decode_fp8_e4m3_to_f32(byte);
                        assert_eq!(
                            out[lane].to_bits(),
                            expected.to_bits(),
                            "mismatch for FP8 E4M3FN byte 0x{byte:02X}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vbmi_e4m3fn_lut_matches_reference_for_all_256_bytes() {
        verify_vbmi_e4m3_all_256_codes();
        assert_eq!(e4m3fn_mag_to_bf16(0x38), (1.0f32.to_bits() >> 16) as u16);
        assert_eq!(e4m3fn_mag_to_bf16(0x7E), (448.0f32.to_bits() >> 16) as u16);
        assert_eq!(e4m3fn_mag_to_bf16(0x7F), 0);
    }
}
