//! Native `MXFP4_G32` (`E2M1` + `UE8M0` per-32) non-gated clamped squared-ReLU MoE kernels
//! (`Scalar`, `AVX2`, and `AVX-512`) for Mistral 5 (`NemoChonk`) cold experts.
//!
//! Operates directly on the canonical GPU [`Mxfp4G32Spec`] tiled layout so hot↔cold expert
//! transfers between DDR5/DDR4 host RAM and Intel Arc VRAM require zero transposing.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;

use crate::error::CpuMoeError;
use crate::mmap::InferenceActiveGuard;
use crate::scratch::{ensure_zeroed, ScratchBuffers, SyncMutPtr};
use crate::simd_util::convert_f32_to_f16;
use crate::spin_pool::SpinPool;
use crate::types::{CpuMoeIsa, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const K_BLK: usize = Mxfp4G32Spec::K_BLOCK;
const U32_PER_KBLK: usize = Mxfp4G32Spec::SUBS_PER_KBLOCK * Mxfp4G32Spec::TILE_N; // 128
const SC_PER_KBLK: usize = Mxfp4G32Spec::GROUPS_PER_KBLOCK * Mxfp4G32Spec::TILE_N; // 32

#[inline]
const fn decode_ue8m0(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        0xFF => 0.0,
        _ => f32::from_bits((e as u32) << 23),
    }
}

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
                let x_sub = &x_f32[kb * K_BLK + sub * 8..];
                for n_in in 0..16 {
                    let word = qw_blk[sub * 16 + n_in];
                    for (j, &xv) in x_sub.iter().enumerate().take(8) {
                        let nib = ((word >> (4 * j)) & 0x0F) as usize;
                        acc[n_in] += E2M1_LUT[nib] * xv;
                    }
                }
            }
            for n_in in 0..16 {
                out[n_in] += acc[n_in] * decode_ue8m0(sc_blk[g * 16 + n_in]);
            }
        }
    }
    out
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
        __m128i, __m512i, _mm512_add_ps, _mm512_and_si512, _mm512_castsi512_ps,
        _mm512_cmpeq_epi32_mask, _mm512_cvtepu8_epi32, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_mask_blend_epi32, _mm512_permutexvar_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_slli_epi32, _mm512_srli_epi32, _mm512_storeu_ps,
        _mm_loadu_si128, _mm_prefetch, _MM_HINT_T0,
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
        if kb + 1 < num_kblk {
            _mm_prefetch::<_MM_HINT_T0>(qw_blk.add(U32_PER_KBLK).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(sc_blk.add(SC_PER_KBLK).cast::<i8>());
        }
        for g in 0..2 {
            let mut acc = [_mm512_setzero_ps(); CNT];
            let mut acc1 = _mm512_setzero_ps();
            for sub_in_g in 0..4 {
                let sub = g * 4 + sub_in_g;
                let mut p = _mm512_loadu_si512(qw_blk.add(sub * 16).cast::<__m512i>());
                let k_off = kb * K_BLK + sub * 8;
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
                            acc1 = _mm512_fmadd_ps(w, xv, acc1);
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
            if CNT == 1 {
                acc[0] = _mm512_add_ps(acc[0], acc1);
            }
            let raw_u8 = _mm_loadu_si128(sc_blk.add(g * 16).cast::<__m128i>());
            let e_i32 = _mm512_cvtepu8_epi32(raw_u8);
            let mut s_bits = _mm512_slli_epi32(e_i32, 23);
            let m_zero = _mm512_cmpeq_epi32_mask(e_i32, zero_i);
            let m_ff = _mm512_cmpeq_epi32_mask(e_i32, ff_i);
            s_bits = _mm512_mask_blend_epi32(m_zero, s_bits, subnorm_bits);
            s_bits = _mm512_mask_blend_epi32(m_ff, s_bits, zero_i);
            let sc_f32 = _mm512_castsi512_ps(s_bits);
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
        __m256i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_ps, _mm256_xor_ps,
        _mm_prefetch, _MM_HINT_T0,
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
                let mut p_lo = _mm256_loadu_si256(qw_blk.add(sub * 16).cast::<__m256i>());
                let mut p_hi = _mm256_loadu_si256(qw_blk.add(sub * 16 + 8).cast::<__m256i>());
                let k_off = kb * K_BLK + sub * 8;
                for nib in 0..8 {
                    let mag_lo = _mm256_permutevar8x32_ps(lut_mag, _mm256_and_si256(p_lo, mask_07));
                    let sgn_lo =
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(p_lo, mask_08), 28));
                    let w_lo = _mm256_xor_ps(mag_lo, sgn_lo);

                    let mag_hi = _mm256_permutevar8x32_ps(lut_mag, _mm256_and_si256(p_hi, mask_07));
                    let sgn_hi =
                        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(p_hi, mask_08), 28));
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

#[inline]
fn dispatch_mxfp4_tile(
    isa: CpuMoeIsa,
    x_f32: &[f32],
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
            (CpuMoeIsa::Avx512, 1) => run_simd!(gemv_mxfp4_tile_avx512, 1),
            (CpuMoeIsa::Avx512, 2) => run_simd!(gemv_mxfp4_tile_avx512, 2),
            (CpuMoeIsa::Avx512, 3) => run_simd!(gemv_mxfp4_tile_avx512, 3),
            (CpuMoeIsa::Avx512, 4) => run_simd!(gemv_mxfp4_tile_avx512, 4),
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

    sc.active_groups.clear();
    sc.group_slot_off.clear();
    let mut total_slots = 0usize;
    for (idx, g) in req.groups.iter().enumerate() {
        if g.token_indices.is_empty() {
            continue;
        }
        if g.route_weights.len() < g.token_indices.len() {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "route_weights",
                expected: g.token_indices.len(),
                actual: g.route_weights.len(),
            });
        }
        if g.token_indices.iter().any(|&tok| tok >= req.num_tokens) {
            return Err(CpuMoeError::InvalidArgument("token index out of bounds"));
        }
        g.expert.validate(req.latent, req.inter)?;
        sc.active_groups.push(idx);
        sc.group_slot_off.push(total_slots);
        total_slots = total_slots
            .checked_add(g.token_indices.len())
            .ok_or(CpuMoeError::InvalidArgument("total_slots overflow"))?;
    }
    Ok(total_slots)
}

fn run_mxfp4_w1_phase(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    req: &Mxfp4EvalReq<'_>,
    active_groups: &[usize],
    slot_offs: &[usize],
    x_f32: &[f32],
    mid_ptr: SyncMutPtr<f32>,
) {
    let w1_kblks = req.latent / K_BLK;
    let w1_tiles = req.inter / Mxfp4G32Spec::TILE_N;
    let (w1_tile_qw, w1_tile_sc) = (w1_kblks * U32_PER_KBLK, w1_kblks * SC_PER_KBLK);
    let num_w1_tasks = active_groups.len() * w1_tiles;
    pool.run(|tid, num_threads| {
        let start = (num_w1_tasks * tid) / num_threads;
        let end = (num_w1_tasks * (tid + 1)) / num_threads;
        let mut x_offs = [0usize; 4];
        let mut tile_out = [[0.0f32; 16]; 4];
        for task_id in start..end {
            let (ag, tile) = (task_id / w1_tiles, task_id % w1_tiles);
            let g = &req.groups[active_groups[ag]];
            let slot_base = slot_offs[ag];
            let qw = &g.expert.w1_qw[tile * w1_tile_qw..(tile + 1) * w1_tile_qw];
            let sc_b = &g.expert.w1_sc[tile * w1_tile_sc..(tile + 1) * w1_tile_sc];

            let mut i = 0;
            let toks = g.token_indices;
            while i < toks.len() {
                let cnt = (toks.len() - i).min(4);
                for j in 0..cnt {
                    x_offs[j] = toks[i + j] * req.latent;
                }
                dispatch_mxfp4_tile(
                    isa,
                    x_f32,
                    &x_offs[..cnt],
                    qw,
                    sc_b,
                    w1_kblks,
                    &mut tile_out[..cnt],
                );
                for (j, row) in tile_out.iter().enumerate().take(cnt) {
                    let dst_off = (slot_base + i + j) * req.inter + tile * 16;
                    for (lane, &val) in row.iter().enumerate() {
                        // SAFETY: `(slot_base + i + j, tile)` is unique across Phase 1 tasks.
                        unsafe {
                            *mid_ptr.ptr().add(dst_off + lane) =
                                clamped_relu2_scalar(val, req.clamp_scale);
                        }
                    }
                }
                i += cnt;
            }
        }
    });
}

fn run_mxfp4_w2_phase(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    req: &Mxfp4EvalReq<'_>,
    active_groups: &[usize],
    slot_offs: &[usize],
    mid_slice: &[f32],
    tls_ptr: SyncMutPtr<f32>,
) {
    let total_elems = req.num_tokens * req.latent;
    let w2_kblks = req.inter / K_BLK;
    let w2_tiles = req.latent / Mxfp4G32Spec::TILE_N;
    let (w2_tile_qw, w2_tile_sc) = (w2_kblks * U32_PER_KBLK, w2_kblks * SC_PER_KBLK);
    let num_w2_tasks = active_groups.len() * w2_tiles;
    pool.run(|tid, num_threads| {
        let start = (num_w2_tasks * tid) / num_threads;
        let end = (num_w2_tasks * (tid + 1)) / num_threads;
        let mut m_offs = [0usize; 4];
        let mut tile_out = [[0.0f32; 16]; 4];
        for task_id in start..end {
            let (ag, tile) = (task_id / w2_tiles, task_id % w2_tiles);
            let g = &req.groups[active_groups[ag]];
            let slot_base = slot_offs[ag];
            let qw = &g.expert.w2_qw[tile * w2_tile_qw..(tile + 1) * w2_tile_qw];
            let sc_b = &g.expert.w2_sc[tile * w2_tile_sc..(tile + 1) * w2_tile_sc];

            let mut i = 0;
            let (toks, wts) = (g.token_indices, g.route_weights);
            while i < toks.len() {
                let cnt = (toks.len() - i).min(4);
                for (j, off) in m_offs.iter_mut().enumerate().take(cnt) {
                    *off = (slot_base + i + j) * req.inter;
                }
                dispatch_mxfp4_tile(
                    isa,
                    mid_slice,
                    &m_offs[..cnt],
                    qw,
                    sc_b,
                    w2_kblks,
                    &mut tile_out[..cnt],
                );
                for (j, row) in tile_out.iter().enumerate().take(cnt) {
                    let (tok, wt) = (toks[i + j], wts[i + j]);
                    let dst_off = tid * total_elems + tok * req.latent + tile * 16;
                    for (lane, &val) in row.iter().enumerate() {
                        // SAFETY: `tid` owns `tls_y_tile[tid * total_elems..(tid + 1) * total_elems]`.
                        unsafe {
                            *tls_ptr.ptr().add(dst_off + lane) += val * wt;
                        }
                    }
                }
                i += cnt;
            }
        }
    });
}

/// Evaluates grouped cold `MXFP4_G32` non-gated clamped squared-ReLU experts over `SpinPool`.
pub(crate) fn eval_mxfp4_relu2_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuMoeIsa,
    req: Mxfp4EvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = req
        .num_tokens
        .checked_mul(req.latent)
        .ok_or(CpuMoeError::InvalidArgument("num_tokens * latent overflow"))?;
    if y_out_f16.len() < total_elems {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "y_out_f16",
            expected: total_elems,
            actual: y_out_f16.len(),
        });
    }
    if req.x_f16.len() < total_elems {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "x_f16",
            expected: total_elems,
            actual: req.x_f16.len(),
        });
    }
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
    let nt = pool.num_threads();
    let mid_elems = total_slots
        .checked_mul(req.inter)
        .ok_or(CpuMoeError::InvalidArgument("mid_f32 size overflow"))?;
    let tls_elems = nt
        .checked_mul(total_elems)
        .ok_or(CpuMoeError::InvalidArgument("tls_y_tile size overflow"))?;
    ensure_zeroed(&mut sc.x_f32, total_elems);
    ensure_zeroed(&mut sc.mid_f32, mid_elems);
    ensure_zeroed(&mut sc.tls_y_tile, tls_elems);
    sc.tls_y_tile[..tls_elems].fill(0.0);

    for (dst, &src) in sc.x_f32[..total_elems]
        .iter_mut()
        .zip(req.x_f16[..total_elems].iter())
    {
        *dst = f16_bits_to_f32(src);
    }

    let mid_ptr = SyncMutPtr::new(sc.mid_f32.as_mut_ptr());
    let tls_ptr = SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr());
    run_mxfp4_w1_phase(
        pool,
        isa,
        &req,
        &sc.active_groups,
        &sc.group_slot_off,
        &sc.x_f32[..total_elems],
        mid_ptr,
    );
    run_mxfp4_w2_phase(
        pool,
        isa,
        &req,
        &sc.active_groups,
        &sc.group_slot_off,
        &sc.mid_f32[..total_slots * req.inter],
        tls_ptr,
    );

    // Deterministic reduction across threads -> FP16 output
    let tls = &mut sc.tls_y_tile[..nt * total_elems];
    let (acc, rest) = tls.split_at_mut(total_elems);
    for t in 1..nt {
        let src = &rest[(t - 1) * total_elems..t * total_elems];
        for (dst, &v) in acc.iter_mut().zip(src.iter()) {
            *dst += v;
        }
    }
    convert_f32_to_f16(acc, &mut y_out_f16[..total_elems]);
    Ok(())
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
    if route_weights.len() < experts.len() {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "route_weights",
            expected: experts.len(),
            actual: route_weights.len(),
        });
    }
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
