//! Unified `W4A16_G128` (symmetric) and `W4A16_G32_ASYM` (`5.00 bpw`, unsigned INT4 + FP16
//! `(scale, min)`) AVX-512, AVX2, and scalar CPU MoE micro-kernels.

use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;

#[cfg(target_arch = "x86_64")]
use crate::kernel_skeleton::accum_half_pair_kg_avx2;
use crate::kernel_skeleton::QuantKernel;
#[cfg(target_arch = "x86_64")]
use crate::simd_util::{accum_4bit_sub_avx512bf16, BF16_PERM_STRIDE4};

/// Exact BF16 encodings of centered signed 4-bit weights `[-8.0..=7.0]`, duplicated across
/// `[0..16]` and `[16..32]` so `vpermw` ignores bit 4 and avoids `8 * sum(x)` cancellation.
#[cfg(target_arch = "x86_64")]
const W4_SIGNED_BF16_LUT32: [u16; 32] = {
    let mut lut = [0u16; 32];
    let mut i = 0;
    while i < 16 {
        let bits = ((i as i32 - 8) as f32).to_bits();
        assert!(
            bits.trailing_zeros() >= 16,
            "INT4 weight must be bit-exact in BF16"
        );
        let bf16 = (bits >> 16) as u16;
        lut[i] = bf16;
        lut[i + 16] = bf16;
        i += 1;
    }
    lut
};

/// Compile-time specialized 4-bit nibble-packed MoE kernel shared by `W4A16_G128` (`SUBS = 16`,
/// `ASYM = false`) and `W4A16_G32_ASYM` (`SUBS = 4`, `ASYM = true`).
pub(crate) struct W4A16Kernel<const PREFILL: bool, const SUBS: usize, const ASYM: bool>;

pub(crate) type W4A16G128Kernel<const PREFILL: bool = false> =
    W4A16Kernel<PREFILL, { W4A16G128Spec::SUBS_PER_GROUP }, false>;

pub(crate) type W4A16G32AsymKernel<const PREFILL: bool = false> =
    W4A16Kernel<PREFILL, { W4A16G32AsymSpec::SUBS_PER_GROUP }, true>;

const _: () = {
    assert!(W4A16G128Kernel::<false>::GRP == W4A16G128Spec::GROUP_SIZE);
    assert!(
        W4A16G128Kernel::<false>::U32_PER_GRP
            == W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N
    );
    assert!(W4A16G32AsymKernel::<false>::GRP == W4A16G32AsymSpec::GROUP_SIZE);
    assert!(W4A16G32AsymKernel::<false>::U32_PER_GRP == W4A16G32AsymSpec::U32_PER_TILE_GROUP);
    assert!(
        W4A16G32AsymKernel::<false>::SC_U16_PER_GRP
            == W4A16G32AsymSpec::SCALE_MIN_F16_PER_TILE_GROUP
    );
};

impl<const PREFILL: bool, const SUBS: usize, const ASYM: bool> QuantKernel
    for W4A16Kernel<PREFILL, SUBS, ASYM>
{
    const PREFILL: bool = PREFILL;
    const GRP: usize = SUBS * 8;
    const U32_PER_GRP: usize = SUBS * 16;
    const SC_U16_PER_GRP: usize = if ASYM { 32 } else { 16 };
    const ASYM_SCALE_MIN: bool = ASYM;
    const AVX512_M1_UNROLL: usize = 1;
    const AVX512_BATCH_DN_UNROLL: usize = 1;
    #[cfg(target_arch = "x86_64")]
    const BF16_PERM: &'static [i16; 32] = &BF16_PERM_STRIDE4;

    #[inline]
    fn qw_tile_stride(k: usize) -> usize {
        if ASYM {
            W4A16G32AsymSpec::qweight_tile_u32_stride(k)
        } else {
            (k / Self::GRP) * Self::U32_PER_GRP
        }
    }

    #[inline]
    fn sc_tile_stride(k: usize) -> usize {
        if ASYM {
            W4A16G32AsymSpec::scale_min_tile_f16_stride(k)
        } else {
            (k / Self::GRP) * Self::SC_U16_PER_GRP
        }
    }

    fn accum_kg_scalar(x_grp: &[f32], qw_grp: &[u32], acc: &mut [f32; 16]) {
        for sub in 0..SUBS {
            let xs = &x_grp[sub * 8..];
            for n_in in 0..16 {
                let p = qw_grp[sub * 16 + n_in];
                for (j, &xv) in xs.iter().enumerate().take(8) {
                    acc[n_in] += (((p >> (4 * j)) & 0x0F) as f32) * xv;
                }
            }
        }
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
            gemv_w4a16_tile_avx512::<CNT, PREFILL, SUBS, ASYM>(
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
    unsafe fn gemv_ntiles_avx512bf16<const N: usize, const CNT: usize>(
        x_pair_ptrs: &[*const u32; CNT],
        x_bias_ptrs: &[*const f32; CNT],
        qw_tiles: [*const u32; N],
        sc_tiles: [*const u16; N],
        num_kg: usize,
    ) -> [[core::arch::x86_64::__m512; CNT]; N] {
        std::array::from_fn(|i| {
            gemv_w4a16_tile_avx512bf16::<CNT, SUBS, ASYM>(
                x_pair_ptrs,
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
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(Self::U32_PER_GRP).cast::<i8>());
        _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(Self::U32_PER_GRP + 16).cast::<i8>());
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    unsafe fn accum_half_kg_avx2<const CHUNK: usize>(
        x_grp_ptrs: &[*const f32; CHUNK],
        x_bias_vals: &[f32; CHUNK],
        qw_half_grp: *const u32,
    ) -> [core::arch::x86_64::__m256; CHUNK] {
        accum_w4a16_half_kg_avx2::<CHUNK, SUBS, ASYM>(x_grp_ptrs, x_bias_vals, qw_half_grp)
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
            accum_chunk_w4a16_kg_b1_b2::<CHUNK, SUBS, ASYM>(
                x_ptrs,
                x_bias_ptrs,
                kg,
                qw_grp,
                sc_grp,
                totals,
            );
        } else {
            accum_half_pair_kg_avx2::<Self, CHUNK>(x_ptrs, x_bias_ptrs, kg, qw_grp, sc_grp, totals);
        }
    }
}

/// AVX-512 BF16 (`vpermw` + `vdpbf16ps`) 4-bit nibble-packed GEMV for one 16-row tile
/// across `CNT` tokens simultaneously.
///
/// Decodes stride-4 nibble pairs `(n0, n4), (n1, n5), (n2, n6), (n3, n7)` directly into
/// centered bit-exact BF16 values `[-8..=7]`. For asymmetric `W4A16_G32_ASYM`, rewrites
/// `d * u + m = d * (u - 8) + (m + 8 * d)` to eliminate BF16/FP32 mean-term cancellation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_tile_avx512bf16<const CNT: usize, const SUBS: usize, const ASYM: bool>(
    x_pair_ptrs: &[*const u32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps, _mm512_fmadd_ps,
        _mm512_loadu_si512, _mm512_set1_ps, _mm512_setzero_ps, _mm_prefetch, _MM_HINT_T0,
    };
    let (pair_grp, u32_per_grp, sc_u16_per_grp) = (SUBS * 4, SUBS * 16, if ASYM { 32 } else { 16 });
    let lut_bf16 = _mm512_loadu_si512(W4_SIGNED_BF16_LUT32.as_ptr().cast::<__m512i>());
    let eight = _mm512_set1_ps(8.0);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * u32_per_grp);
        let sc_grp = sc_tile.add(kg * sc_u16_per_grp);
        let mut acc0 = [_mm512_setzero_ps(); CNT];
        let mut acc1 = [_mm512_setzero_ps(); CNT];
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(u32_per_grp).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(u32_per_grp + 16).cast::<i8>());
        }
        for sub in 0..SUBS {
            if sub + 4 < SUBS {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let p0 = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            accum_4bit_sub_avx512bf16(
                p0,
                lut_bf16,
                x_pair_ptrs,
                kg * pair_grp + sub * 4,
                &mut acc0,
                &mut acc1,
            );
        }
        let d_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.cast::<__m256i>()));
        if ASYM {
            let m_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.add(16).cast::<__m256i>()));
            let m_adj = _mm512_fmadd_ps(eight, d_f, m_f);
            for j in 0..CNT {
                let dot_centered = _mm512_add_ps(acc0[j], acc1[j]);
                let x_sum = _mm512_set1_ps(*x_bias_ptrs[j].add(kg));
                totals[j] = _mm512_fmadd_ps(dot_centered, d_f, totals[j]);
                totals[j] = _mm512_fmadd_ps(x_sum, m_adj, totals[j]);
            }
        } else {
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), d_f, totals[j]);
            }
        }
    }
    totals
}

/// Split even and odd nibbles for verification so sharing an expert with a
/// speculative suffix preserves the single-token FMA order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_tile_avx512<
    const CNT: usize,
    const PREFILL: bool,
    const SUBS: usize,
    const ASYM: bool,
>(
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
    let (grp, u32_per_grp, sc_u16_per_grp) = (SUBS * 8, SUBS * 16, if ASYM { 32 } else { 16 });
    let split = !PREFILL || CNT == 1;
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * u32_per_grp);
        let sc_grp = sc_tile.add(kg * sc_u16_per_grp);
        let mut acc: [_; CNT] = if ASYM {
            [_mm512_setzero_ps(); CNT]
        } else {
            std::array::from_fn(|j| _mm512_set1_ps(*x_bias_ptrs[j].add(kg)))
        };
        let mut acc1 = [_mm512_setzero_ps(); CNT];
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(u32_per_grp).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(u32_per_grp + 16).cast::<i8>());
        }
        for sub in 0..SUBS {
            if sub + 4 < SUBS {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let k_off = kg * grp + sub * 8;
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
        let d_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.cast::<__m256i>()));
        if ASYM {
            let m_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_grp.add(16).cast::<__m256i>()));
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
        } else {
            for j in 0..CNT {
                let sums = if split {
                    _mm512_add_ps(acc[j], acc1[j])
                } else {
                    acc[j]
                };
                totals[j] = _mm512_fmadd_ps(sums, d_f, totals[j]);
            }
        }
    }
    totals
}

/// Evaluates both 8-row halves of one `kg` group for `CNT` in `1..=2` tokens simultaneously,
/// amortizing `x` broadcasts across both halves with 0 inner-loop YMM spills
/// (`4 * CNT + 6 <= 14` live YMMs <= 16).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn accum_chunk_w4a16_kg_b1_b2<const CNT: usize, const SUBS: usize, const ASYM: bool>(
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
    let k_off = kg * (SUBS * 8);
    let x_grp: [*const f32; CNT] = std::array::from_fn(|t| x_ptrs[t].add(k_off));
    let mask_0f = _mm256_set1_epi32(0x0F);
    let mut acc0: [[_; 2]; CNT] = if ASYM {
        [[_mm256_setzero_ps(); 2]; CNT]
    } else {
        std::array::from_fn(|t| {
            let vb = _mm256_set1_ps(*x_bias_ptrs[t].add(kg));
            [vb, vb]
        })
    };
    let mut acc1 = [[_mm256_setzero_ps(); 2]; CNT];
    for sub in 0..SUBS {
        if sub + 4 < SUBS {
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
    let d0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.cast::<__m128i>()));
    let d1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(8).cast::<__m128i>()));
    if ASYM {
        let m0 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(16).cast::<__m128i>()));
        let m1 = _mm256_cvtph_ps(_mm_loadu_si128(sc_grp.add(24).cast::<__m128i>()));
        for t in 0..CNT {
            let x_sum = _mm256_set1_ps(*x_bias_ptrs[t].add(kg));
            let dot0 = _mm256_add_ps(acc0[t][0], acc1[t][0]);
            let dot1 = _mm256_add_ps(acc0[t][1], acc1[t][1]);
            totals[t][0] = _mm256_fmadd_ps(x_sum, m0, _mm256_fmadd_ps(dot0, d0, totals[t][0]));
            totals[t][1] = _mm256_fmadd_ps(x_sum, m1, _mm256_fmadd_ps(dot1, d1, totals[t][1]));
        }
    } else {
        for t in 0..CNT {
            totals[t][0] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][0], acc1[t][0]), d0, totals[t][0]);
            totals[t][1] = _mm256_fmadd_ps(_mm256_add_ps(acc0[t][1], acc1[t][1]), d1, totals[t][1]);
        }
    }
}

/// Evaluates one `kg` group for one 8-row half across `CNT` (`3..=4`) tokens using dual FMA
/// accumulators (`2 * CNT + 4 <= 12` live YMMs -> 0 stack spills on AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
#[inline(never)]
unsafe fn accum_w4a16_half_kg_avx2<const CNT: usize, const SUBS: usize, const ASYM: bool>(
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
    let mut acc0: [_; CNT] = if ASYM {
        [_mm256_setzero_ps(); CNT]
    } else {
        std::array::from_fn(|j| _mm256_set1_ps(x_bias_vals[j]))
    };
    let mut acc1 = [_mm256_setzero_ps(); CNT];
    for sub in 0..SUBS {
        if sub + 4 < SUBS {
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
    use super::{W4A16G128Kernel, W4A16G32AsymKernel};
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
    fn batch_w4a16_handles_len_1_and_len_9_consistently_across_isas() {
        assert_batch_len_1_and_9_parity::<W4A16G128Kernel>(0x9999_9999, -8.0);
    }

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
        let y_bf16 = eval_isa(CpuMoeIsa::Avx512Bf16);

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
        assert!(max_rel_err(&y_bf16) < 1e-2);
    }
}
