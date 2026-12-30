//! Native `MXFP4_G32` (`E2M1` + `UE8M0` per-32) [`TileDotKernel`] and non-gated clamped
//! squared-ReLU MoE entrypoints for Mistral 5 (`NemoChonk`) cold experts.

use xedeek_core::quant::mxfp4::{decode_ue8m0_to_f32, Mxfp4G32Spec};
use xedeek_sys::SpinPool;

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{eval_tiled_moe, Fp4Activation, Fp4ExpertSlice, TileDotKernel};
use crate::scratch::{
    check_fp4_io_f16, check_route_weights_len, collect_fp4_active_groups, ScratchBuffers,
};
use crate::types::{CpuIsa, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};

/// Zero-cost `MXFP4_G32` (`UE8M0` per-32 scales) kernel plugging into [`TileDotKernel`].
pub(crate) struct Mxfp4TileKernel;

#[expect(
    clippy::inline_always,
    reason = "zero-cost TileDotKernel hot-loop monomorphization"
)]
impl TileDotKernel for Mxfp4TileKernel {
    const GROUPS_PER_KBLK: usize = Mxfp4G32Spec::GROUPS_PER_KBLOCK;
    const SUBS_PER_GRP: usize = Mxfp4G32Spec::SUBS_PER_GROUP;
    const HAS_GLOBAL_SCALE: bool = false;

    #[inline(always)]
    fn decode_scale_scalar(raw: u8) -> f32 {
        decode_ue8m0_to_f32(raw)
    }

    #[cfg(target_arch = "x86_64")]
    type Avx512ScaleState = [core::arch::x86_64::__m512i; 3];
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_avx512_scale_state() -> Self::Avx512ScaleState {
        // SAFETY: Caller verified `avx512f,avx512bw,avx512vl` before invoking this kernel.
        unsafe { init_ue8m0_avx512_state() }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn decode_scale_16_avx512(
        sc_ptr: *const u8,
        s: &Self::Avx512ScaleState,
    ) -> core::arch::x86_64::__m512 {
        // SAFETY: Caller verified `avx512f,avx512bw,avx512vl` and `sc_ptr` covers 16 bytes.
        unsafe { decode_ue8m0_16_avx512(sc_ptr, s[0], s[1], s[2]) }
    }

    #[cfg(target_arch = "x86_64")]
    type VbmiScaleState = ();
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_vbmi_scale_state() {}
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn dot_kblk_avx512bf16_vbmi<const CNT: usize>(
        (): &(),
        _: core::arch::x86_64::__m512i,
        _: &[*const u32; CNT],
        _: usize,
        _: *const u32,
        _: *const u8,
        _: &mut [core::arch::x86_64::__m512; CNT],
    ) {
        unreachable!("Mxfp4TileKernel::SUPPORTS_VBMI_BF16 is false")
    }

    #[cfg(target_arch = "x86_64")]
    type Avx2ScaleState = [core::arch::x86_64::__m256i; 3];
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn init_avx2_scale_state() -> Self::Avx2ScaleState {
        // SAFETY: Caller verified `avx2` before invoking this kernel.
        unsafe { init_ue8m0_avx2_state() }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn decode_scale_8_avx2(
        sc_ptr: *const u8,
        s: &Self::Avx2ScaleState,
    ) -> core::arch::x86_64::__m256 {
        // SAFETY: Caller verified `avx2` and `sc_ptr` covers 8 bytes.
        unsafe { decode_ue8m0_8_avx2(sc_ptr, s[0], s[1], s[2]) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn init_ue8m0_avx512_state() -> [core::arch::x86_64::__m512i; 3] {
    use core::arch::x86_64::_mm512_set1_epi32;
    [
        _mm512_set1_epi32(0),
        _mm512_set1_epi32(0xFF),
        _mm512_set1_epi32(0x0040_0000),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn decode_ue8m0_16_avx512(
    ptr: *const u8,
    zero_i: core::arch::x86_64::__m512i,
    ff_i: core::arch::x86_64::__m512i,
    subnorm_bits: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        __m128i, _mm512_castsi512_ps, _mm512_cmpeq_epi32_mask, _mm512_cvtepu8_epi32,
        _mm512_mask_blend_epi32, _mm512_slli_epi32, _mm_loadu_si128,
    };
    let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.cast::<__m128i>()));
    let s = _mm512_mask_blend_epi32(
        _mm512_cmpeq_epi32_mask(e, zero_i),
        _mm512_slli_epi32(e, 23),
        subnorm_bits,
    );
    _mm512_castsi512_ps(_mm512_mask_blend_epi32(
        _mm512_cmpeq_epi32_mask(e, ff_i),
        s,
        zero_i,
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn init_ue8m0_avx2_state() -> [core::arch::x86_64::__m256i; 3] {
    use core::arch::x86_64::_mm256_set1_epi32;
    [
        _mm256_set1_epi32(0),
        _mm256_set1_epi32(0xFF),
        _mm256_set1_epi32(0x0040_0000),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_ue8m0_8_avx2(
    ptr: *const u8,
    zero_i: core::arch::x86_64::__m256i,
    ff_i: core::arch::x86_64::__m256i,
    subnorm_bits: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        __m128i, _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cvtepu8_epi32,
        _mm256_slli_epi32, _mm_loadl_epi64,
    };
    let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ptr.cast::<__m128i>()));
    let sb = _mm256_blendv_epi8(
        _mm256_slli_epi32(e, 23),
        subnorm_bits,
        _mm256_cmpeq_epi32(e, zero_i),
    );
    _mm256_castsi256_ps(_mm256_blendv_epi8(sb, zero_i, _mm256_cmpeq_epi32(e, ff_i)))
}

/// Parameters for grouped cold `MXFP4_G32` non-gated clamped squared-ReLU evaluation.
#[derive(Clone, Copy)]
pub(crate) struct Mxfp4EvalReq<'a> {
    pub(crate) x_f16: &'a [u16],
    pub(crate) num_tokens: usize,
    pub(crate) groups: &'a [Mxfp4Relu2Group<'a>],
    pub(crate) latent: usize,
    pub(crate) inter: usize,
    pub(crate) clamp_scale: f32,
}

/// Evaluates grouped cold `MXFP4_G32` non-gated clamped squared-ReLU experts over `SpinPool`.
pub(crate) fn eval_mxfp4_relu2_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    req: Mxfp4EvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = check_fp4_io_f16(req.x_f16, y_out_f16, req.num_tokens, req.latent)?;
    if req.groups.is_empty() || req.num_tokens == 0 {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    if !req.clamp_scale.is_finite() || req.clamp_scale <= 0.0 {
        return Err(CpuMoeError::InvalidArgument(
            "clamp_scale must be finite and > 0",
        ));
    }
    if req.latent == 0
        || req.inter == 0
        || !req.latent.is_multiple_of(Mxfp4G32Spec::K_BLOCK)
        || !req.inter.is_multiple_of(Mxfp4G32Spec::K_BLOCK)
    {
        return Err(CpuMoeError::InvalidArgument(
            "MXFP4_G32 latent and inter must be non-zero multiples of 64",
        ));
    }
    let total_slots = collect_fp4_active_groups(sc, req.groups, req.num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(req.latent, req.inter),
        )
    })?;
    if sc.active_groups.is_empty() {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    eval_tiled_moe::<Mxfp4TileKernel>(
        pool,
        sc,
        isa,
        req.x_f16,
        (req.num_tokens, req.latent, req.inter),
        Fp4Activation::ClampedRelu2 {
            clamp_scale: req.clamp_scale,
        },
        total_slots,
        |idx| {
            let g = &req.groups[idx];
            Fp4ExpertSlice {
                p1_qw: g.expert.w1_qw,
                p1_sc: g.expert.w1_sc,
                p1_s2: 1.0,
                p1_up_s2: 1.0,
                p2_qw: g.expert.w2_qw,
                p2_sc: g.expert.w2_sc,
                p2_s2: 1.0,
                token_indices: g.token_indices,
                route_weights: g.route_weights,
            }
        },
        y_out_f16,
    )
}

/// Single-token (`M=1`) `MXFP4_G32` wrapper delegating to [`eval_mxfp4_relu2_core`].
pub(crate) fn eval_mxfp4_relu2_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    x_f16: &[u16],
    (experts, route_weights): (&[Mxfp4Relu2ExpertView<'_>], &[f32]),
    (latent, inter, clamp_scale): (usize, usize, f32),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    check_route_weights_len(route_weights.len(), experts.len())?;
    const TOK0: [usize; 1] = [0];
    let groups: Vec<Mxfp4Relu2Group<'_>> = experts
        .iter()
        .enumerate()
        .map(|(i, &expert)| Mxfp4Relu2Group {
            expert,
            token_indices: &TOK0,
            route_weights: &route_weights[i..=i],
        })
        .collect();
    eval_mxfp4_relu2_core(
        pool,
        sc,
        isa,
        Mxfp4EvalReq {
            x_f16,
            num_tokens: 1,
            groups: &groups,
            latent,
            inter,
            clamp_scale,
        },
        y_out_f16,
    )
}
