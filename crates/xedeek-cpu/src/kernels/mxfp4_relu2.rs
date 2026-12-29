//! Native `MXFP4_G32` (`E2M1` + `UE8M0` per-32) non-gated clamped squared-ReLU MoE kernels
//! (`Scalar`, `AVX2`, and `AVX-512`) for Mistral 5 (`NemoChonk`) cold experts.
//!
//! Operates directly on the canonical GPU [`Mxfp4G32Spec`] tiled layout so hot↔cold expert
//! transfers between DDR5/DDR4 host RAM and Intel Arc VRAM require zero transposing.

use xedeek_core::quant::mxfp4::{decode_ue8m0_to_f32, Mxfp4G32Spec};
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
use crate::simd_util::{accum_e2m1_sub_scalar, convert_f32_to_f16};
use crate::types::{CpuMoeIsa, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};

const K_BLK: usize = Mxfp4G32Spec::K_BLOCK;
const U32_PER_KBLK: usize = Mxfp4G32Spec::SUBS_PER_KBLOCK * Mxfp4G32Spec::TILE_N; // 128
const SC_PER_KBLK: usize = Mxfp4G32Spec::GROUPS_PER_KBLOCK * Mxfp4G32Spec::TILE_N; // 32

#[inline]
fn clamped_relu2_scalar(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let y = clamp_scale * (x / clamp_scale).tanh();
    y * y
}

/// Scalar reference `MXFP4_G32` GEMV for one 16-row tile (`[16, num_kblk * 64]`).
#[inline]
fn gemv_mxfp4_tile_scalar(
    x_f32: &[f32],
    qw_tile: &[u32],
    sc_tile: &[u8],
    num_kblk: usize,
) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for kb in 0..num_kblk {
        let qw_blk = &qw_tile[kb * U32_PER_KBLK..];
        let sc_blk = &sc_tile[kb * SC_PER_KBLK..];
        for g in 0..2 {
            let mut acc = [0.0f32; 16];
            for sub_in_g in 0..4 {
                let sub = g * 4 + sub_in_g;
                accum_e2m1_sub_scalar(
                    &x_f32[kb * K_BLK + sub * 8..],
                    &qw_blk[sub * 16..sub * 16 + 16],
                    &mut acc,
                );
            }
            for n_in in 0..16 {
                out[n_in] += acc[n_in] * decode_ue8m0_to_f32(sc_blk[g * 16 + n_in]);
            }
        }
    }
    out
}

/// Decodes 16 consecutive `UE8M0` scale bytes into 16 FP32 scale factors using AVX-512.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl` and `ptr` covers 16 bytes.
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
    let raw_u8 = _mm_loadu_si128(ptr.cast::<__m128i>());
    let e_i32 = _mm512_cvtepu8_epi32(raw_u8);
    let mut s_bits = _mm512_slli_epi32(e_i32, 23);
    let m_zero = _mm512_cmpeq_epi32_mask(e_i32, zero_i);
    let m_ff = _mm512_cmpeq_epi32_mask(e_i32, ff_i);
    s_bits = _mm512_mask_blend_epi32(m_zero, s_bits, subnorm_bits);
    s_bits = _mm512_mask_blend_epi32(m_ff, s_bits, zero_i);
    _mm512_castsi512_ps(s_bits)
}

/// AVX-512 single-instruction `vpermps` E2M1 + UE8M0 `MXFP4_G32` GEMV for one 16-row tile
/// across `CNT` tokens simultaneously.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,fma` and pointers cover
/// `num_kblk * 64` floats (`x_ptrs`), `num_kblk * 128` `u32` (`qw_tile`), and `num_kblk * 32` `u8` (`sc_tile`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
unsafe fn gemv_mxfp4_tile_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_set1_epi32, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let lut = _mm512_loadu_ps(E2M1_LUT.as_ptr());
    let mask_0f = _mm512_set1_epi32(0x0F);
    let zero_i = _mm512_set1_epi32(0);
    let ff_i = _mm512_set1_epi32(0xFF);
    let subnorm_bits = _mm512_set1_epi32(0x0040_0000);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        prefetch_fp4_next_kblk(qw_blk, sc_blk, kb, num_kblk, U32_PER_KBLK, SC_PER_KBLK);
        for g in 0..2 {
            let mut acc = [_mm512_setzero_ps(); CNT];
            let mut acc1 = _mm512_setzero_ps();
            for sub_in_g in 0..4 {
                let sub = g * 4 + sub_in_g;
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
            let sc_f32 = decode_ue8m0_16_avx512(sc_blk.add(g * 16), zero_i, ff_i, subnorm_bits);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(acc[j], sc_f32, totals[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm512_storeu_ps(out[j].as_mut_ptr(), totals[j]);
    }
    out
}

/// AVX-512 BF16 (`vpermw` + `vdpbf16ps`) `MXFP4_G32` GEMV for one 16-row tile across `CNT` tokens.
///
/// Decodes stride-4 E2M1 nibble pairs `(n0, n4), (n1, n5), (n2, n6), (n3, n7)` directly into
/// bit-exact BF16 pairs via duplicated-LUT `vpermw` with zero masking, accumulates with dual
/// `vdpbf16ps` streams per token, and applies 16-lane vectorized `UE8M0` scales.
///
/// # Safety
///
/// Caller must ensure host supports `avx512f,avx512bw,avx512vl,avx512bf16,fma` and pointers cover
/// `num_kblk * 32` packed BF16 `u32` pairs (`x_pair_ptrs`), `num_kblk * 128` `u32` (`qw_tile`),
/// and `num_kblk * 32` `u8` (`sc_tile`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16,fma")]
#[inline]
unsafe fn gemv_mxfp4_tile_avx512bf16<const CNT: usize>(
    x_pair_ptrs: &[*const u32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m512i, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let lut_bf16 = _mm512_loadu_si512(E2M1_BF16_LUT32.as_ptr().cast::<__m512i>());
    let zero_i = _mm512_set1_epi32(0);
    let ff_i = _mm512_set1_epi32(0xFF);
    let subnorm_bits = _mm512_set1_epi32(0x0040_0000);
    let mut totals = [_mm512_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        prefetch_fp4_next_kblk(qw_blk, sc_blk, kb, num_kblk, U32_PER_KBLK, SC_PER_KBLK);
        for g in 0..2 {
            let mut acc0 = [_mm512_setzero_ps(); CNT];
            let mut acc1 = [_mm512_setzero_ps(); CNT];
            for sub_in_g in 0..4 {
                let sub = g * 4 + sub_in_g;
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
            let sc_f32 = decode_ue8m0_16_avx512(sc_blk.add(g * 16), zero_i, ff_i, subnorm_bits);
            for j in 0..CNT {
                totals[j] = _mm512_fmadd_ps(_mm512_add_ps(acc0[j], acc1[j]), sc_f32, totals[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm512_storeu_ps(out[j].as_mut_ptr(), totals[j]);
    }
    out
}

/// Decodes 8 consecutive `UE8M0` scale bytes into 8 FP32 scale factors using AVX2.
///
/// # Safety
///
/// Caller must ensure host supports `avx2` and `ptr` is valid for an 8-byte read.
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
    let raw = _mm_loadl_epi64(ptr.cast::<__m128i>());
    let e = _mm256_cvtepu8_epi32(raw);
    let mut sb = _mm256_slli_epi32(e, 23);
    sb = _mm256_blendv_epi8(sb, subnorm_bits, _mm256_cmpeq_epi32(e, zero_i));
    sb = _mm256_blendv_epi8(sb, zero_i, _mm256_cmpeq_epi32(e, ff_i));
    _mm256_castsi256_ps(sb)
}

/// AVX2 sign-magnitude `vpermps` E2M1 + UE8M0 `MXFP4_G32` GEMV for one 16-row tile
/// across `CNT` tokens simultaneously.
///
/// # Safety
///
/// Caller must ensure host supports `avx2,fma` and pointers cover the tile bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn gemv_mxfp4_tile_avx2<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    num_kblk: usize,
) -> [[f32; 16]; CNT] {
    use core::arch::x86_64::{
        __m256i, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_set1_epi32,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm_prefetch, _MM_HINT_T0,
    };

    let lut_mag = _mm256_loadu_ps(E2M1_LUT.as_ptr()); // [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    let mask_07 = _mm256_set1_epi32(0x07);
    let mask_08 = _mm256_set1_epi32(0x08);
    let zero_i = _mm256_set1_epi32(0);
    let ff_i = _mm256_set1_epi32(0xFF);
    let subnorm_bits = _mm256_set1_epi32(0x0040_0000);
    let mut totals_lo = [_mm256_setzero_ps(); CNT];
    let mut totals_hi = [_mm256_setzero_ps(); CNT];

    for kb in 0..num_kblk {
        let qw_blk = qw_tile.add(kb * U32_PER_KBLK);
        let sc_blk = sc_tile.add(kb * SC_PER_KBLK);
        if kb + 1 < num_kblk {
            _mm_prefetch::<_MM_HINT_T0>(qw_blk.add(U32_PER_KBLK).cast::<i8>());
        }
        for g in 0..2 {
            let mut acc_lo = [_mm256_setzero_ps(); CNT];
            let mut acc_hi = [_mm256_setzero_ps(); CNT];
            for sub_in_g in 0..4 {
                let sub = g * 4 + sub_in_g;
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
            let sc_lo = decode_ue8m0_8_avx2(sc_blk.add(g * 16), zero_i, ff_i, subnorm_bits);
            let sc_hi = decode_ue8m0_8_avx2(sc_blk.add(g * 16 + 8), zero_i, ff_i, subnorm_bits);
            for j in 0..CNT {
                totals_lo[j] = _mm256_fmadd_ps(acc_lo[j], sc_lo, totals_lo[j]);
                totals_hi[j] = _mm256_fmadd_ps(acc_hi[j], sc_hi, totals_hi[j]);
            }
        }
    }

    let mut out = [[0.0f32; 16]; CNT];
    for j in 0..CNT {
        _mm256_storeu_ps(out[j].as_mut_ptr(), totals_lo[j]);
        _mm256_storeu_ps(out[j].as_mut_ptr().add(8), totals_hi[j]);
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) enum Mxfp4TileInput<'a> {
    F32(&'a [f32]),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(&'a [u32]),
}

#[derive(Clone, Copy)]
enum Mxfp4PhaseOut {
    F32(SyncMutPtr<f32>),
    #[cfg(target_arch = "x86_64")]
    Bf16Pairs(SyncMutPtr<u32>),
}

#[inline]
pub(crate) fn dispatch_mxfp4_tile(
    isa: CpuMoeIsa,
    input: Mxfp4TileInput<'_>,
    x_offsets: &[usize],
    qw_tile: &[u32],
    sc_tile: &[u8],
    num_kblk: usize,
    out_rows: &mut [[f32; 16]],
) {
    let cnt = x_offsets.len();
    debug_assert!((1..=4).contains(&cnt) && out_rows.len() == cnt);
    #[cfg(target_arch = "x86_64")]
    {
        if let Mxfp4TileInput::Bf16Pairs(x_pairs) = input {
            macro_rules! run_bf16 {
                ($c:expr) => {{
                    let ptrs: [*const u32; $c] = std::array::from_fn(|j| {
                        // SAFETY: `x_offsets[j] / 2 + num_kblk * 32 <= x_pairs.len()` validated up-front.
                        unsafe { x_pairs.as_ptr().add(x_offsets[j] / 2) }
                    });
                    let res = {
                        // SAFETY: Caller verified `Avx512Bf16` via `clamp_to_supported()` and slice lengths.
                        unsafe {
                            gemv_mxfp4_tile_avx512bf16::<$c>(
                                &ptrs,
                                qw_tile.as_ptr(),
                                sc_tile.as_ptr(),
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
    }
    let Mxfp4TileInput::F32(x_f32) = input else {
        unreachable!("Bf16Pairs handled on x86_64 above");
    };
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! run_simd {
            ($fn_name:ident, $c:expr) => {{
                let ptrs: [*const f32; $c] = std::array::from_fn(|j| {
                    // SAFETY: `x_offsets[j] + num_kblk * 64 <= x_f32.len()` validated up-front.
                    unsafe { x_f32.as_ptr().add(x_offsets[j]) }
                });
                let res = {
                    // SAFETY: ISA checked via `clamp_to_supported()`, slice lengths validated up-front.
                    unsafe { $fn_name::<$c>(&ptrs, qw_tile.as_ptr(), sc_tile.as_ptr(), num_kblk) }
                };
                out_rows[..$c].copy_from_slice(&res);
                return;
            }};
        }
        match (isa, cnt) {
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 1) => run_simd!(gemv_mxfp4_tile_avx512, 1),
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 2) => run_simd!(gemv_mxfp4_tile_avx512, 2),
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 3) => run_simd!(gemv_mxfp4_tile_avx512, 3),
            (CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512, 4) => run_simd!(gemv_mxfp4_tile_avx512, 4),
            (CpuMoeIsa::Avx2, 1) => run_simd!(gemv_mxfp4_tile_avx2, 1),
            (CpuMoeIsa::Avx2, 2) => run_simd!(gemv_mxfp4_tile_avx2, 2),
            (CpuMoeIsa::Avx2, 3) => run_simd!(gemv_mxfp4_tile_avx2, 3),
            (CpuMoeIsa::Avx2, 4) => run_simd!(gemv_mxfp4_tile_avx2, 4),
            _ => {}
        }
    }
    let _ = isa;
    for j in 0..cnt {
        let off = x_offsets[j];
        out_rows[j] = gemv_mxfp4_tile_scalar(&x_f32[off..], qw_tile, sc_tile, num_kblk);
    }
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

fn validate_and_collect_mxfp4_groups(
    sc: &mut ScratchBuffers,
    req: &Mxfp4EvalReq<'_>,
) -> Result<usize, CpuMoeError> {
    if !req.clamp_scale.is_finite() || req.clamp_scale <= 0.0 {
        return Err(CpuMoeError::InvalidArgument(
            "clamp_scale must be finite and > 0",
        ));
    }
    if req.latent == 0
        || req.inter == 0
        || !req.latent.is_multiple_of(K_BLK)
        || !req.inter.is_multiple_of(K_BLK)
    {
        return Err(CpuMoeError::InvalidArgument(
            "MXFP4_G32 latent and inter must be non-zero multiples of 64",
        ));
    }

    collect_fp4_active_groups(sc, req.groups, req.num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(req.latent, req.inter),
        )
    })
}

fn run_mxfp4_phase<const IS_W2: bool>(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    req: &Mxfp4EvalReq<'_>,
    active_groups: &[usize],
    slot_offs: &[usize],
    in_slice: Mxfp4TileInput<'_>,
    out_ptr: Mxfp4PhaseOut,
) {
    let total_elems = req.num_tokens * req.latent;
    let (k_dim, n_dim) = if IS_W2 {
        (req.inter, req.latent)
    } else {
        (req.latent, req.inter)
    };
    let kblks = k_dim / K_BLK;
    let tiles = n_dim / Mxfp4G32Spec::TILE_N;
    let (tile_qw, tile_sc) = (kblks * U32_PER_KBLK, kblks * SC_PER_KBLK);
    let num_tasks = active_groups.len() * tiles;
    pool.run(|tid, num_threads| {
        let start = (num_tasks * tid) / num_threads;
        let end = (num_tasks * (tid + 1)) / num_threads;
        let mut in_offs = [0usize; 4];
        let mut tile_out = [[0.0f32; 16]; 4];
        for task_id in start..end {
            let (ag, tile) = (task_id / tiles, task_id % tiles);
            let g = &req.groups[active_groups[ag]];
            let slot_base = slot_offs[ag];
            let (w_qw, w_sc) = if IS_W2 {
                (g.expert.w2_qw, g.expert.w2_sc)
            } else {
                (g.expert.w1_qw, g.expert.w1_sc)
            };
            let qw = &w_qw[tile * tile_qw..(tile + 1) * tile_qw];
            let sc_b = &w_sc[tile * tile_sc..(tile + 1) * tile_sc];

            let mut i = 0;
            let (toks, wts) = (g.token_indices, g.route_weights);
            while i < toks.len() {
                let cnt = (toks.len() - i).min(4);
                for (j, off) in in_offs.iter_mut().enumerate().take(cnt) {
                    *off = if IS_W2 {
                        (slot_base + i + j) * req.inter
                    } else {
                        toks[i + j] * req.latent
                    };
                }
                dispatch_mxfp4_tile(
                    isa,
                    in_slice,
                    &in_offs[..cnt],
                    qw,
                    sc_b,
                    kblks,
                    &mut tile_out[..cnt],
                );
                for (j, row) in tile_out.iter().enumerate().take(cnt) {
                    if IS_W2 {
                        let Mxfp4PhaseOut::F32(dst_f32) = out_ptr else {
                            unreachable!("Phase 2 always accumulates into f32 TLS");
                        };
                        let (tok, wt) = (toks[i + j], wts[i + j]);
                        let dst_off = tid * total_elems + tok * req.latent + tile * 16;
                        for (lane, &val) in row.iter().enumerate() {
                            // SAFETY: `tid` owns `tls_y_tile[tid * total_elems..(tid + 1) * total_elems]`.
                            unsafe {
                                *dst_f32.ptr().add(dst_off + lane) += val * wt;
                            }
                        }
                    } else {
                        match out_ptr {
                            Mxfp4PhaseOut::F32(dst_f32) => {
                                let dst_off = (slot_base + i + j) * req.inter + tile * 16;
                                for (lane, &val) in row.iter().enumerate() {
                                    // SAFETY: `(slot_base + i + j, tile)` is unique across Phase 1 tasks.
                                    unsafe {
                                        *dst_f32.ptr().add(dst_off + lane) =
                                            clamped_relu2_scalar(val, req.clamp_scale);
                                    }
                                }
                            }
                            #[cfg(target_arch = "x86_64")]
                            Mxfp4PhaseOut::Bf16Pairs(dst_bf16) => {
                                let activated: [f32; 16] = std::array::from_fn(|lane| {
                                    clamped_relu2_scalar(row[lane], req.clamp_scale)
                                });
                                let dst_off = (slot_base + i + j) * (req.inter / 2) + tile * 8;
                                // SAFETY: Host supports `Avx512Bf16` and `(slot_base + i + j, tile)` owns 8 unique `u32` pairs.
                                unsafe {
                                    store_16_f32_as_bf16_stride4_pairs(
                                        &activated,
                                        dst_bf16.ptr().add(dst_off),
                                    );
                                }
                            }
                        }
                    }
                }
                i += cnt;
            }
        }
    });
}

fn eval_mxfp4_two_phase(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    req: &Mxfp4EvalReq<'_>,
    total_elems: usize,
    mid_elems: usize,
    tls_ptr: Mxfp4PhaseOut,
) {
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
        let mid_ptr = Mxfp4PhaseOut::Bf16Pairs(SyncMutPtr::new(sc.mid_bf16_pairs.as_mut_ptr()));
        run_mxfp4_phase::<false>(
            pool,
            isa,
            req,
            &sc.active_groups,
            &sc.group_slot_off,
            Mxfp4TileInput::Bf16Pairs(&sc.x_bf16_pairs[..x_pairs_len]),
            mid_ptr,
        );
        run_mxfp4_phase::<true>(
            pool,
            isa,
            req,
            &sc.active_groups,
            &sc.group_slot_off,
            Mxfp4TileInput::Bf16Pairs(&sc.mid_bf16_pairs[..mid_pairs_len]),
            tls_ptr,
        );
        return;
    }
    ensure_zeroed(&mut sc.x_f32, total_elems);
    ensure_zeroed(&mut sc.mid_f32, mid_elems);
    for (dst, &src) in sc.x_f32[..total_elems]
        .iter_mut()
        .zip(req.x_f16[..total_elems].iter())
    {
        *dst = f16_bits_to_f32(src);
    }
    let mid_ptr = Mxfp4PhaseOut::F32(SyncMutPtr::new(sc.mid_f32.as_mut_ptr()));
    run_mxfp4_phase::<false>(
        pool,
        isa,
        req,
        &sc.active_groups,
        &sc.group_slot_off,
        Mxfp4TileInput::F32(&sc.x_f32[..total_elems]),
        mid_ptr,
    );
    run_mxfp4_phase::<true>(
        pool,
        isa,
        req,
        &sc.active_groups,
        &sc.group_slot_off,
        Mxfp4TileInput::F32(&sc.mid_f32[..mid_elems]),
        tls_ptr,
    );
}

/// Evaluates grouped cold `MXFP4_G32` non-gated clamped squared-ReLU experts over `SpinPool`.
pub(crate) fn eval_mxfp4_relu2_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    req: Mxfp4EvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = check_fp4_io_f16(req.x_f16, y_out_f16, req.num_tokens, req.latent)?;
    if req.groups.is_empty() || req.num_tokens == 0 {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    let total_slots = validate_and_collect_mxfp4_groups(sc, &req)?;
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
            let tls_ptr = Mxfp4PhaseOut::F32(SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr()));
            eval_mxfp4_two_phase(pool, sc, isa, &req, total_elems, mid_elems, tls_ptr);
        },
        |acc| convert_f32_to_f16(acc, &mut y_out_f16[..total_elems]),
    )
}

/// Convenience wrapper validating single-token (`M=1`) expert list and delegating to [`eval_mxfp4_relu2_core`].
pub(crate) fn eval_mxfp4_relu2_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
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
