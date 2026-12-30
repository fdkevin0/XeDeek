//! Native `NVFP4_G16` (`E2M1` + per-16 OCP `FP8_E4M3FN` + FP32 `global_scale`) [`TileDotKernel`]
//! and SwiGLU MoE entrypoints (`AVX512-VBMI/BF16`, `AVX512-BF16`, `AVX-512F`, `AVX2`, `Scalar`).

use xedeek_core::quant::nvfp4::{fp8_e4m3fn_lut, validate_nvfp4_shape, Nvfp4G16Spec};
use xedeek_sys::SpinPool;

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{eval_tiled_moe, Fp4Activation, Fp4ExpertSlice, TileDotKernel};
use crate::scratch::{
    check_fp4_io_f16, check_route_weights_len, collect_fp4_active_groups, ScratchBuffers,
};
#[cfg(target_arch = "x86_64")]
use crate::simd_util::accum_4bit_sub_avx512bf16;
use crate::types::{CpuIsa, Nvfp4ExpertGroup, Nvfp4ExpertView};

/// Exact BF16 bit encoding of non-negative OCP `FP8_E4M3FN` code `0..=127` (`0x7F` NaN -> `0`).
#[cfg(target_arch = "x86_64")]
const fn e4m3fn_mag_to_bf16(code: usize) -> u16 {
    let (exp, mant) = ((code >> 3) & 0x0F, code & 0x07);
    if code == 0 || (exp == 0x0F && mant == 0x07) {
        return 0;
    }
    if exp == 0 {
        let msb = (mant as u32).ilog2();
        (((118 + msb) as u16) << 7) | ((((mant as u32) << (7 - msb)) & 0x7F) as u16)
    } else {
        (((120 + exp) as u16) << 7) | ((mant as u16) << 4)
    }
}

#[cfg(target_arch = "x86_64")]
const fn build_e4m3_bf16_byte_lut(shift: u32) -> [u8; 128] {
    let mut lut = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        lut[i] = ((e4m3fn_mag_to_bf16(i) >> shift) & 0xFF) as u8;
        i += 1;
    }
    lut
}

#[cfg(target_arch = "x86_64")]
const E4M3_BF16_LO_LUT: [u8; 128] = build_e4m3_bf16_byte_lut(0);
#[cfg(target_arch = "x86_64")]
const E4M3_BF16_HI_LUT: [u8; 128] = build_e4m3_bf16_byte_lut(8);

/// Zero-cost `NVFP4_G16` (`FP8_E4M3FN` per-16 scales + global scale) kernel plugging into [`TileDotKernel`].
pub(crate) struct Nvfp4TileKernel;

#[expect(
    clippy::inline_always,
    reason = "zero-cost TileDotKernel hot-loop monomorphization"
)]
impl TileDotKernel for Nvfp4TileKernel {
    const GROUPS_PER_KBLK: usize = Nvfp4G16Spec::GROUPS_PER_KBLOCK;
    const SUBS_PER_GRP: usize = Nvfp4G16Spec::SUBS_PER_GROUP;
    const HAS_GLOBAL_SCALE: bool = true;
    const SUPPORTS_VBMI_BF16: bool = true;

    #[inline(always)]
    fn decode_scale_scalar(raw: u8) -> f32 {
        fp8_e4m3fn_lut()[raw as usize]
    }

    #[cfg(target_arch = "x86_64")]
    type Avx512ScaleState = *const f32;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_avx512_scale_state() -> *const f32 {
        fp8_e4m3fn_lut().as_ptr()
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn decode_scale_16_avx512(
        sc_ptr: *const u8,
        lut: &*const f32,
    ) -> core::arch::x86_64::__m512 {
        // SAFETY: Caller verified `avx512f,avx512bw,avx512vl` and `sc_ptr` covers 16 bytes.
        unsafe { decode_fp8_e4m3_16_gather_avx512(sc_ptr, *lut) }
    }

    #[cfg(target_arch = "x86_64")]
    type VbmiScaleState = [core::arch::x86_64::__m512i; 4];
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_vbmi_scale_state() -> Self::VbmiScaleState {
        // SAFETY: Caller verified `avx512f,avx512bw,avx512vl,avx512vbmi`.
        unsafe { init_e4m3_vbmi_state() }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_kblk_avx512bf16_vbmi<const CNT: usize>(
        state: &Self::VbmiScaleState,
        lut_bf16: core::arch::x86_64::__m512i,
        x_pair_ptrs: &[*const u32; CNT],
        pair_kblk_off: usize,
        qw_blk: *const u32,
        sc_blk: *const u8,
        totals: &mut [core::arch::x86_64::__m512; CNT],
    ) {
        // SAFETY: Caller verified `avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma` and kblk bounds.
        unsafe {
            dot_nvfp4_kblk_vbmi(
                state,
                lut_bf16,
                x_pair_ptrs,
                pair_kblk_off,
                qw_blk,
                sc_blk,
                totals,
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    type Avx2ScaleState = *const f32;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_avx2_scale_state() -> *const f32 {
        fp8_e4m3fn_lut().as_ptr()
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn decode_scale_8_avx2(
        sc_ptr: *const u8,
        lut: &*const f32,
    ) -> core::arch::x86_64::__m256 {
        // SAFETY: Caller verified `avx2` and `sc_ptr` covers 8 bytes.
        unsafe { decode_fp8_e4m3_8_gather_avx2(sc_ptr, *lut) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn decode_fp8_e4m3_16_gather_avx512(
    ptr: *const u8,
    lut_ptr: *const f32,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{__m128i, _mm512_cvtepu8_epi32, _mm512_i32gather_ps, _mm_loadu_si128};
    _mm512_i32gather_ps::<4>(
        _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.cast::<__m128i>())),
        lut_ptr,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_fp8_e4m3_8_gather_avx2(
    ptr: *const u8,
    lut_ptr: *const f32,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{__m128i, _mm256_cvtepu8_epi32, _mm256_i32gather_ps, _mm_loadl_epi64};
    _mm256_i32gather_ps::<4>(
        lut_ptr,
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(ptr.cast::<__m128i>())),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn init_e4m3_vbmi_state() -> [core::arch::x86_64::__m512i; 4] {
    use core::arch::x86_64::{__m512i, _mm512_loadu_si512};
    [
        _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().cast::<__m512i>()),
        _mm512_loadu_si512(E4M3_BF16_LO_LUT.as_ptr().add(64).cast::<__m512i>()),
        _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().cast::<__m512i>()),
        _mm512_loadu_si512(E4M3_BF16_HI_LUT.as_ptr().add(64).cast::<__m512i>()),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
unsafe fn decode_fp8_e4m3_kblk_vbmi(
    sc_blk: *const u8,
    [lo_a, lo_b, hi_a, hi_b]: [core::arch::x86_64::__m512i; 4],
) -> [core::arch::x86_64::__m512; 4] {
    use core::arch::x86_64::{
        __m512i, _mm256_set_m128i, _mm512_and_si512, _mm512_castsi512_ps, _mm512_castsi512_si128,
        _mm512_cmpeq_epi8_mask, _mm512_cvtepu16_epi32, _mm512_extracti32x4_epi32,
        _mm512_loadu_si512, _mm512_maskz_mov_epi8, _mm512_or_si512, _mm512_permutex2var_epi8,
        _mm512_set1_epi8, _mm512_slli_epi32, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };
    let raw64 = _mm512_loadu_si512(sc_blk.cast::<__m512i>());
    let (mask_7f, mask_80) = (_mm512_set1_epi8(0x7F), _mm512_set1_epi8(-128i8));
    let idx64 = _mm512_and_si512(raw64, mask_7f);
    let sign64 = _mm512_maskz_mov_epi8(
        !_mm512_cmpeq_epi8_mask(idx64, mask_7f),
        _mm512_and_si512(raw64, mask_80),
    );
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma")]
#[inline]
unsafe fn dot_nvfp4_kblk_vbmi<const CNT: usize>(
    state: &[core::arch::x86_64::__m512i; 4],
    lut_bf16: core::arch::x86_64::__m512i,
    x_pair_ptrs: &[*const u32; CNT],
    pair_kblk_off: usize,
    qw_blk: *const u32,
    sc_blk: *const u8,
    totals: &mut [core::arch::x86_64::__m512; CNT],
) {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_setzero_ps,
    };
    for (g, sc_g) in decode_fp8_e4m3_kblk_vbmi(sc_blk, *state)
        .into_iter()
        .enumerate()
    {
        let (mut acc0, mut acc1) = ([_mm512_setzero_ps(); CNT], [_mm512_setzero_ps(); CNT]);
        for sub_in_g in 0..Nvfp4G16Spec::SUBS_PER_GROUP {
            let sub = g * Nvfp4G16Spec::SUBS_PER_GROUP + sub_in_g;
            let p0 = _mm512_loadu_si512(qw_blk.add(sub * 16).cast::<__m512i>());
            accum_4bit_sub_avx512bf16(
                p0,
                lut_bf16,
                x_pair_ptrs,
                pair_kblk_off + sub * 4,
                &mut acc0,
                &mut acc1,
            );
        }
        for j in 0..CNT {
            totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), sc_g, totals[j]);
        }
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

/// Evaluates grouped cold `NVFP4_G16` SwiGLU experts over `SpinPool` into FP16 `y_out_f16`.
pub(crate) fn eval_nvfp4_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    req: Nvfp4EvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = check_fp4_io_f16(req.x_f16, y_out_f16, req.num_tokens, req.hidden)?;
    if req.groups.is_empty() || req.num_tokens == 0 {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    if !req.gate_cap.is_finite() || !req.up_cap.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "NVFP4 softcap bounds must be finite",
        ));
    }
    validate_nvfp4_shape(req.inter, req.hidden)?;
    validate_nvfp4_shape(req.hidden, req.inter)?;
    let total_slots = collect_fp4_active_groups(sc, req.groups, req.num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(req.hidden, req.inter),
        )
    })?;
    if sc.active_groups.is_empty() {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    eval_tiled_moe::<Nvfp4TileKernel>(
        pool,
        sc,
        isa,
        req.x_f16,
        (req.num_tokens, req.hidden, req.inter),
        Fp4Activation::SwiGlu {
            gate_cap: req.gate_cap,
            up_cap: req.up_cap,
        },
        total_slots,
        |idx| {
            let g = &req.groups[idx];
            Fp4ExpertSlice {
                p1_qw: g.expert.gate_up_qw,
                p1_sc: g.expert.gate_up_sc,
                p1_s2: g.expert.gate_s2,
                p1_up_s2: g.expert.up_s2,
                p2_qw: g.expert.down_qw,
                p2_sc: g.expert.down_sc,
                p2_s2: g.expert.down_s2,
                token_indices: g.token_indices,
                route_weights: g.route_weights,
            }
        },
        y_out_f16,
    )
}

/// Single-token (`M = 1`) `NVFP4_G16` wrapper delegating to [`eval_nvfp4_core`].
pub(crate) fn eval_nvfp4_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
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
        if !CpuIsa::supports_avx512_vbmi() {
            return;
        }
        // SAFETY: Guarded by `CpuIsa::supports_avx512_vbmi()`.
        unsafe {
            let state = init_e4m3_vbmi_state();
            for chunk in 0..4usize {
                let raw: [u8; 64] = std::array::from_fn(|i| (chunk * 64 + i) as u8);
                for (g, v) in decode_fp8_e4m3_kblk_vbmi(raw.as_ptr(), state)
                    .into_iter()
                    .enumerate()
                {
                    let mut out = [0.0f32; 16];
                    core::arch::x86_64::_mm512_storeu_ps(out.as_mut_ptr(), v);
                    for lane in 0..16 {
                        let byte = raw[g * 16 + lane];
                        assert_eq!(out[lane].to_bits(), decode_fp8_e4m3_to_f32(byte).to_bits());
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
