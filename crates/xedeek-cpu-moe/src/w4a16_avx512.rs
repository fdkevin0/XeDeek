//! `W4A16_G128` symmetric 4-bit AVX-512 and scalar MoE kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w4a16::W4A16G128Spec;

use crate::simd_util::swiglu_f16_round_scalar;
use crate::types::CpuMoeIsa;

const GRP: usize = W4A16G128Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W4A16G128Spec::SUBS_PER_GROUP * W4A16G128Spec::TILE_N;

/// Evaluates `W4A16_G128` tile-interleaved `gate_up + SwiGLU` for tiles `[tile_begin, tile_end)`.
pub fn moe_gate_up_swiglu_w4a16(
    isa: CpuMoeIsa,
    x_f32: &[f32],
    x_bias: &[f32],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out: &mut [f32],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    let num_kg = hidden / GRP;
    assert!(hidden.is_multiple_of(GRP) && tile_begin <= tile_end);
    if tile_begin == tile_end {
        return;
    }
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    assert!(x_f32.len() >= hidden && x_bias.len() >= num_kg);
    assert!(gu_qw.len() >= 2 * tile_end * qw_s && gu_sc.len() >= 2 * tile_end * sc_s);
    assert!(mid_out.len() >= tile_end * 16);
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa == CpuMoeIsa::Avx512 {
        // SAFETY: `isa.clamp_to_supported()` verified AVX-512F/BW/VL + F16C + FMA, and all slice bounds are asserted above.
        unsafe {
            moe_gate_up_swiglu_w4a16_avx512(
                x_f32, x_bias, gu_qw, gu_sc, mid_out, tile_begin, tile_end, hidden,
            );
        };
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w4a16_avx2::moe_gate_up_swiglu_w4a16_avx2(
            x_f32, x_bias, gu_qw, gu_sc, mid_out, tile_begin, tile_end, hidden,
        );
        return;
    }
    let _ = isa;
    for nt in tile_begin..tile_end {
        let g = gemv_tile_scalar(
            x_f32,
            x_bias,
            &gu_qw[(2 * nt) * qw_s..],
            &gu_sc[(2 * nt) * sc_s..],
            num_kg,
        );
        let u = gemv_tile_scalar(
            x_f32,
            x_bias,
            &gu_qw[(2 * nt + 1) * qw_s..],
            &gu_sc[(2 * nt + 1) * sc_s..],
            num_kg,
        );
        for i in 0..16 {
            mid_out[nt * 16 + i] = swiglu_f16_round_scalar(g[i], u[i]);
        }
    }
}

/// Evaluates `W4A16_G128` `down_proj` for tiles `[tile_begin, tile_end)` and accumulates into `y_accum`.
pub fn moe_down_w4a16(
    isa: CpuMoeIsa,
    mid_f32: &[f32],
    mid_bias: &[f32],
    dn_qw: &[u32],
    dn_sc: &[u16],
    y_accum: &mut [f32],
    route_weight: f32,
    accumulate: bool,
    tile_begin: usize,
    tile_end: usize,
    inter: usize,
) {
    let num_kg = inter / GRP;
    assert!(inter.is_multiple_of(GRP) && tile_begin <= tile_end);
    if tile_begin == tile_end {
        return;
    }
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    assert!(mid_f32.len() >= inter && mid_bias.len() >= num_kg);
    assert!(dn_qw.len() >= tile_end * qw_s && dn_sc.len() >= tile_end * sc_s);
    assert!(y_accum.len() >= tile_end * 16);
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa == CpuMoeIsa::Avx512 {
        // SAFETY: `isa.clamp_to_supported()` verified AVX-512F/BW/VL + F16C + FMA, and all slice bounds are asserted above.
        unsafe {
            moe_down_w4a16_avx512(
                mid_f32,
                mid_bias,
                dn_qw,
                dn_sc,
                y_accum,
                route_weight,
                accumulate,
                tile_begin,
                tile_end,
                inter,
            );
        };
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w4a16_avx2::moe_down_w4a16_avx2(
            mid_f32,
            mid_bias,
            dn_qw,
            dn_sc,
            y_accum,
            route_weight,
            accumulate,
            tile_begin,
            tile_end,
            inter,
        );
        return;
    }
    let _ = isa;
    for nt in tile_begin..tile_end {
        let out = gemv_tile_scalar(
            mid_f32,
            mid_bias,
            &dn_qw[nt * qw_s..],
            &dn_sc[nt * sc_s..],
            num_kg,
        );
        let dst = &mut y_accum[nt * 16..nt * 16 + 16];
        for i in 0..16 {
            dst[i] = if accumulate {
                dst[i] + route_weight * out[i]
            } else {
                route_weight * out[i]
            };
        }
    }
}

/// Evaluates batched `W4A16_G128` `gate_up + SwiGLU` into `mid_out_batch[cnt, inter]`.
pub fn moe_gate_up_swiglu_batch_w4a16(
    isa: CpuMoeIsa,
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out_batch: &mut [f32],
    inter: usize,
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    if tile_begin == tile_end || x_ptrs.is_empty() {
        return;
    }
    assert!(inter > 0, "inter must be > 0");
    assert!(
        mid_out_batch.len() >= x_ptrs.len() * inter,
        "mid_out_batch too short: {} < {}",
        mid_out_batch.len(),
        x_ptrs.len() * inter
    );
    let mut off = 0usize;
    while off < x_ptrs.len() {
        let take = (x_ptrs.len() - off).min(8);
        let mut chunks: [&mut [f32]; 8] = Default::default();
        for (slot, chunk) in chunks[..take]
            .iter_mut()
            .zip(mid_out_batch[off * inter..(off + take) * inter].chunks_exact_mut(inter))
        {
            *slot = chunk;
        }
        moe_gate_up_swiglu_batch_w4a16_slices(
            isa,
            &x_ptrs[off..off + take],
            &xb_ptrs[off..off + take],
            gu_qw,
            gu_sc,
            &mut chunks[..take],
            tile_begin,
            tile_end,
            hidden,
        );
        off += take;
    }
}

/// Evaluates batched `W4A16_G128` `gate_up + SwiGLU` directly into disjoint row slices.
pub(crate) fn moe_gate_up_swiglu_batch_w4a16_slices(
    isa: CpuMoeIsa,
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out_ptrs: &mut [&mut [f32]],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    let num_kg = hidden / GRP;
    assert!(hidden.is_multiple_of(GRP) && tile_begin <= tile_end);
    if tile_begin == tile_end || x_ptrs.is_empty() {
        return;
    }
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    assert!(xb_ptrs.len() >= x_ptrs.len() && mid_out_ptrs.len() >= x_ptrs.len());
    assert!(gu_qw.len() >= 2 * tile_end * qw_s && gu_sc.len() >= 2 * tile_end * sc_s);
    for j in 0..x_ptrs.len() {
        assert!(
            x_ptrs[j].len() >= hidden
                && xb_ptrs[j].len() >= num_kg
                && mid_out_ptrs[j].len() >= tile_end * 16
        );
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa == CpuMoeIsa::Avx512 {
        let mut off = 0usize;
        while off < x_ptrs.len() {
            let take = (x_ptrs.len() - off).min(8);
            // SAFETY: `isa.clamp_to_supported()` verified AVX-512F/BW/VL + F16C + FMA,
            // `take` is in `1..=8`, and all slice bounds are asserted above.
            unsafe {
                match take {
                    1 => moe_gate_up_swiglu_w4a16_avx512(
                        x_ptrs[off],
                        xb_ptrs[off],
                        gu_qw,
                        gu_sc,
                        mid_out_ptrs[off],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    2 => gu_batch_impl::<2>(
                        &x_ptrs[off..off + 2],
                        &xb_ptrs[off..off + 2],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 2],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    3 => gu_batch_impl::<3>(
                        &x_ptrs[off..off + 3],
                        &xb_ptrs[off..off + 3],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 3],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    4 => gu_batch_impl::<4>(
                        &x_ptrs[off..off + 4],
                        &xb_ptrs[off..off + 4],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 4],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    5 => gu_batch_impl::<5>(
                        &x_ptrs[off..off + 5],
                        &xb_ptrs[off..off + 5],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 5],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    6 => gu_batch_impl::<6>(
                        &x_ptrs[off..off + 6],
                        &xb_ptrs[off..off + 6],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 6],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    7 => gu_batch_impl::<7>(
                        &x_ptrs[off..off + 7],
                        &xb_ptrs[off..off + 7],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 7],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    8 => gu_batch_impl::<8>(
                        &x_ptrs[off..off + 8],
                        &xb_ptrs[off..off + 8],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + 8],
                        tile_begin,
                        tile_end,
                        hidden,
                    ),
                    _ => unreachable!("take is clamped to 1..=8"),
                }
            }
            off += take;
        }
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w4a16_avx2::moe_gate_up_swiglu_batch_w4a16_avx2_slices(
            x_ptrs,
            xb_ptrs,
            gu_qw,
            gu_sc,
            mid_out_ptrs,
            tile_begin,
            tile_end,
            hidden,
        );
        return;
    }
    for j in 0..x_ptrs.len() {
        moe_gate_up_swiglu_w4a16(
            isa,
            x_ptrs[j],
            xb_ptrs[j],
            gu_qw,
            gu_sc,
            mid_out_ptrs[j],
            tile_begin,
            tile_end,
            hidden,
        );
    }
}

/// Evaluates batched (`cnt` in `2..=8`) `W4A16_G128` `down_proj` and scatters `route_weights[j] * y` into `y_accum_batch`.
pub fn moe_down_batch_w4a16(
    isa: CpuMoeIsa,
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    dn_qw: &[u32],
    dn_sc: &[u16],
    y_accum_batch: &mut [f32],
    hidden: usize,
    tile_begin: usize,
    tile_end: usize,
    inter: usize,
) {
    let num_kg = inter / GRP;
    assert!(inter.is_multiple_of(GRP) && tile_begin <= tile_end);
    if tile_begin == tile_end || mid_ptrs.is_empty() {
        return;
    }
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    assert!(
        midb_ptrs.len() >= mid_ptrs.len()
            && token_indices.len() >= mid_ptrs.len()
            && route_weights.len() >= mid_ptrs.len()
    );
    assert!(
        dn_qw.len() >= tile_end * qw_s && dn_sc.len() >= tile_end * sc_s && tile_end * 16 <= hidden
    );
    for j in 0..mid_ptrs.len() {
        assert!(mid_ptrs[j].len() >= inter && midb_ptrs[j].len() >= num_kg);
        assert!(token_indices[j]
            .checked_add(1)
            .and_then(|t| t.checked_mul(hidden))
            .is_some_and(|end| end <= y_accum_batch.len()));
    }
    let isa = isa.clamp_to_supported();
    #[cfg(target_arch = "x86_64")]
    if isa == CpuMoeIsa::Avx512 {
        let mut off = 0usize;
        while off < mid_ptrs.len() {
            let take = (mid_ptrs.len() - off).min(8);
            // SAFETY: `isa.clamp_to_supported()` verified AVX-512F/BW/VL + F16C + FMA,
            // `take` is in `1..=8`, and all slice bounds are asserted above.
            unsafe {
                match take {
                    1 => {
                        let tok = token_indices[off];
                        moe_down_w4a16_avx512(
                            mid_ptrs[off],
                            midb_ptrs[off],
                            dn_qw,
                            dn_sc,
                            &mut y_accum_batch[tok * hidden..(tok + 1) * hidden],
                            route_weights[off],
                            true,
                            tile_begin,
                            tile_end,
                            inter,
                        );
                    }
                    2 => dn_batch_impl::<2>(
                        &mid_ptrs[off..off + 2],
                        &midb_ptrs[off..off + 2],
                        &token_indices[off..off + 2],
                        &route_weights[off..off + 2],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    3 => dn_batch_impl::<3>(
                        &mid_ptrs[off..off + 3],
                        &midb_ptrs[off..off + 3],
                        &token_indices[off..off + 3],
                        &route_weights[off..off + 3],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    4 => dn_batch_impl::<4>(
                        &mid_ptrs[off..off + 4],
                        &midb_ptrs[off..off + 4],
                        &token_indices[off..off + 4],
                        &route_weights[off..off + 4],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    5 => dn_batch_impl::<5>(
                        &mid_ptrs[off..off + 5],
                        &midb_ptrs[off..off + 5],
                        &token_indices[off..off + 5],
                        &route_weights[off..off + 5],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    6 => dn_batch_impl::<6>(
                        &mid_ptrs[off..off + 6],
                        &midb_ptrs[off..off + 6],
                        &token_indices[off..off + 6],
                        &route_weights[off..off + 6],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    7 => dn_batch_impl::<7>(
                        &mid_ptrs[off..off + 7],
                        &midb_ptrs[off..off + 7],
                        &token_indices[off..off + 7],
                        &route_weights[off..off + 7],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    8 => dn_batch_impl::<8>(
                        &mid_ptrs[off..off + 8],
                        &midb_ptrs[off..off + 8],
                        &token_indices[off..off + 8],
                        &route_weights[off..off + 8],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter,
                    ),
                    _ => unreachable!("take is clamped to 1..=8"),
                }
            }
            off += take;
        }
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w4a16_avx2::moe_down_batch_w4a16_avx2(
            mid_ptrs,
            midb_ptrs,
            token_indices,
            route_weights,
            dn_qw,
            dn_sc,
            y_accum_batch,
            hidden,
            tile_begin,
            tile_end,
            inter,
        );
        return;
    }
    for j in 0..mid_ptrs.len() {
        let tok = token_indices[j];
        moe_down_w4a16(
            isa,
            mid_ptrs[j],
            midb_ptrs[j],
            dn_qw,
            dn_sc,
            &mut y_accum_batch[tok * hidden..(tok + 1) * hidden],
            route_weights[j],
            true,
            tile_begin,
            tile_end,
            inter,
        );
    }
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
        let (qw_grp, x_grp) = (&qw_tile[kg * U32_PER_GRP..], &x_f32[kg * GRP..]);
        let mut acc = [x_bias[kg]; 16];
        for sub in 0..16 {
            let xs = &x_grp[sub * 8..];
            for n_in in 0..16 {
                let p = qw_grp[sub * 16 + n_in];
                for (j, &xv) in xs.iter().enumerate().take(8) {
                    acc[n_in] += (((p >> (4 * j)) & 0xF) as f32) * xv;
                }
            }
        }
        for n_in in 0..16 {
            out[n_in] += acc[n_in] * f16_bits_to_f32(sc_tile[kg * 16 + n_in]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_avx512(
    x_f32: *const f32,
    x_bias: *const f32,
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut total = _mm512_setzero_ps();
    for kg in 0..num_kg {
        let (qw_grp, x_grp) = (qw_tile.add(kg * U32_PER_GRP), x_f32.add(kg * GRP));
        let (mut acc0, mut acc1) = (_mm512_set1_ps(*x_bias.add(kg)), _mm512_setzero_ps());
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        for sub in 0..16 {
            if sub < 12 {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let xs = x_grp.add(sub * 8);
            for nib in 0..7 {
                let f = _mm512_cvtepi32_ps(_mm512_and_si512(p, mask_0f));
                if (nib & 1) == 0 {
                    acc0 = _mm512_fmadd_ps(f, _mm512_set1_ps(*xs.add(nib)), acc0);
                } else {
                    acc1 = _mm512_fmadd_ps(f, _mm512_set1_ps(*xs.add(nib)), acc1);
                }
                p = _mm512_srli_epi32(p, 4);
            }
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(*xs.add(7)), acc1);
        }
        let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_tile.add(kg * 16).cast::<__m256i>()));
        total = _mm512_fmadd_ps(_mm512_add_ps(acc0, acc1), sc_f, total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn moe_gate_up_swiglu_w4a16_avx512(
    x_f32: &[f32],
    x_bias: &[f32],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out: &mut [f32],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let num_kg = hidden / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    for nt in tile_begin..tile_end {
        let g = gemv_w4a16_g128_tile_avx512(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let u = gemv_w4a16_g128_tile_avx512(
            x_f32.as_ptr(),
            x_bias.as_ptr(),
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
            num_kg,
        );
        _mm512_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx512(g, u),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn moe_down_w4a16_avx512(
    mid_f32: &[f32],
    mid_bias: &[f32],
    dn_qw: &[u32],
    dn_sc: &[u16],
    y_accum: &mut [f32],
    route_weight: f32,
    accumulate: bool,
    tile_begin: usize,
    tile_end: usize,
    inter: usize,
) {
    use core::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
    };
    let num_kg = inter / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    let rw_v = _mm512_set1_ps(route_weight);
    for nt in tile_begin..tile_end {
        let y_vec = gemv_w4a16_g128_tile_avx512(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            dn_qw.as_ptr().add(nt * qw_s),
            dn_sc.as_ptr().add(nt * sc_s),
            num_kg,
        );
        let dst = y_accum.as_mut_ptr().add(nt * 16);
        let v = if accumulate {
            _mm512_fmadd_ps(y_vec, rw_v, _mm512_loadu_ps(dst))
        } else {
            _mm512_mul_ps(y_vec, rw_v)
        };
        _mm512_storeu_ps(dst, v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w4a16_g128_tile_batch_avx512<const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u16,
    num_kg: usize,
) -> [core::arch::x86_64::__m512; CNT] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let mask_0f = _mm512_set1_epi32(0x0F);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let qw_grp = qw_tile.add(kg * U32_PER_GRP);
        let mut acc: [_; CNT] = std::array::from_fn(|j| _mm512_set1_ps(*x_bias_ptrs[j].add(kg)));
        if kg + 1 < num_kg {
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(256).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(qw_grp.add(272).cast::<i8>());
        }
        for sub in 0..16 {
            if sub < 12 {
                _mm_prefetch::<_MM_HINT_T0>(qw_grp.add((sub + 4) * 16).cast::<i8>());
            }
            let mut p = _mm512_loadu_si512(qw_grp.add(sub * 16).cast::<__m512i>());
            let k_off = kg * GRP + sub * 8;
            for nib in 0..7 {
                let f = _mm512_cvtepi32_ps(_mm512_and_si512(p, mask_0f));
                for j in 0..CNT {
                    acc[j] =
                        _mm512_fmadd_ps(f, _mm512_set1_ps(*x_ptrs[j].add(k_off + nib)), acc[j]);
                }
                p = _mm512_srli_epi32(p, 4);
            }
            let f7 = _mm512_cvtepi32_ps(p);
            for j in 0..CNT {
                acc[j] = _mm512_fmadd_ps(f7, _mm512_set1_ps(*x_ptrs[j].add(k_off + 7)), acc[j]);
            }
        }
        let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(sc_tile.add(kg * 16).cast::<__m256i>()));
        for j in 0..CNT {
            totals[j] = _mm512_fmadd_ps(acc[j], sc_f, totals[j]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn gu_batch_impl<const CNT: usize>(
    x_ptrs: &[&[f32]],
    xb_ptrs: &[&[f32]],
    gu_qw: &[u32],
    gu_sc: &[u16],
    mid_out_ptrs: &mut [&mut [f32]],
    tile_begin: usize,
    tile_end: usize,
    hidden: usize,
) {
    use crate::simd_util::swiglu_f16round_avx512;
    use core::arch::x86_64::_mm512_storeu_ps;
    let xp: [*const f32; CNT] = std::array::from_fn(|j| x_ptrs[j].as_ptr());
    let xbp: [*const f32; CNT] = std::array::from_fn(|j| xb_ptrs[j].as_ptr());
    let mp: [*mut f32; CNT] = std::array::from_fn(|j| mid_out_ptrs[j].as_mut_ptr());
    let num_kg = hidden / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    for nt in tile_begin..tile_end {
        let gv = gemv_w4a16_g128_tile_batch_avx512::<CNT>(
            &xp,
            &xbp,
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            num_kg,
        );
        let uv = gemv_w4a16_g128_tile_batch_avx512::<CNT>(
            &xp,
            &xbp,
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
            num_kg,
        );
        for j in 0..CNT {
            _mm512_storeu_ps(mp[j].add(nt * 16), swiglu_f16round_avx512(gv[j], uv[j]));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dn_batch_impl<const CNT: usize>(
    mid_ptrs: &[&[f32]],
    midb_ptrs: &[&[f32]],
    token_indices: &[usize],
    route_weights: &[f32],
    dn_qw: &[u32],
    dn_sc: &[u16],
    y_accum: &mut [f32],
    hidden: usize,
    tile_begin: usize,
    tile_end: usize,
    inter: usize,
) {
    use core::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_storeu_ps};
    let mp: [*const f32; CNT] = std::array::from_fn(|j| mid_ptrs[j].as_ptr());
    let mbp: [*const f32; CNT] = std::array::from_fn(|j| midb_ptrs[j].as_ptr());
    let num_kg = inter / GRP;
    let (qw_s, sc_s) = (num_kg * U32_PER_GRP, num_kg * 16);
    for nt in tile_begin..tile_end {
        let yv = gemv_w4a16_g128_tile_batch_avx512::<CNT>(
            &mp,
            &mbp,
            dn_qw.as_ptr().add(nt * qw_s),
            dn_sc.as_ptr().add(nt * sc_s),
            num_kg,
        );
        for j in 0..CNT {
            let dst = y_accum
                .as_mut_ptr()
                .add(token_indices[j] * hidden + nt * 16);
            _mm512_storeu_ps(
                dst,
                _mm512_fmadd_ps(
                    yv[j],
                    _mm512_set1_ps(route_weights[j]),
                    _mm512_loadu_ps(dst),
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_w4a16_handles_len_1_and_len_9_consistently_across_isas() {
        let hidden = 128usize;
        let inter = 128usize;
        let gu_qw = vec![0x9999_9999u32; 2 * (inter / 16) * U32_PER_GRP];
        let gu_sc = vec![0x3C00u16; 2 * (inter / 16) * 16]; // 1.0f16
        let dn_qw = vec![0x9999_9999u32; (hidden / 16) * U32_PER_GRP];
        let dn_sc = vec![0x3C00u16; (hidden / 16) * 16];

        let x_row = vec![0.25f32; hidden];
        let xb_row = [-8.0f32 * 0.25 * (hidden as f32)];

        // batch == 1 (previously a silent no-op on AVX-512)
        let x1 = [&x_row[..]];
        let xb1 = [&xb_row[..]];
        let mut mid1_ref = vec![0.0f32; inter];
        let mut mid1_avx = vec![0.0f32; inter];
        moe_gate_up_swiglu_batch_w4a16(
            CpuMoeIsa::Scalar,
            &x1,
            &xb1,
            &gu_qw,
            &gu_sc,
            &mut mid1_ref,
            inter,
            0,
            inter / 16,
            hidden,
        );
        moe_gate_up_swiglu_batch_w4a16(
            CpuMoeIsa::Avx512,
            &x1,
            &xb1,
            &gu_qw,
            &gu_sc,
            &mut mid1_avx,
            inter,
            0,
            inter / 16,
            hidden,
        );
        assert!(mid1_ref[0].abs() > 1e-3);
        assert!((mid1_avx[0] - mid1_ref[0]).abs() < 1e-3);
        assert!((mid1_avx[inter - 1] - mid1_ref[inter - 1]).abs() < 1e-3);

        let mb1 = [[-8.0f32 * mid1_ref.iter().sum::<f32>()]];
        let m1_ptrs = [&mid1_ref[..]];
        let mb1_ptrs = [&mb1[0][..]];
        let mut y1_ref = vec![0.0f32; hidden];
        let mut y1_avx = vec![0.0f32; hidden];
        moe_down_batch_w4a16(
            CpuMoeIsa::Scalar,
            &m1_ptrs,
            &mb1_ptrs,
            &[0],
            &[0.5],
            &dn_qw,
            &dn_sc,
            &mut y1_ref,
            hidden,
            0,
            hidden / 16,
            inter,
        );
        moe_down_batch_w4a16(
            CpuMoeIsa::Avx512,
            &m1_ptrs,
            &mb1_ptrs,
            &[0],
            &[0.5],
            &dn_qw,
            &dn_sc,
            &mut y1_avx,
            hidden,
            0,
            hidden / 16,
            inter,
        );
        assert!(y1_ref[0].abs() > 1e-3);
        assert!((y1_avx[0] - y1_ref[0]).abs() < 1e-2);
        assert!((y1_avx[hidden - 1] - y1_ref[hidden - 1]).abs() < 1e-2);

        // batch == 9 (> 8 chunking path: 8 + 1)
        let x9 = [&x_row[..]; 9];
        let xb9 = [&xb_row[..]; 9];
        let mut mid9_ref = vec![0.0f32; 9 * inter];
        let mut mid9_avx = vec![0.0f32; 9 * inter];
        moe_gate_up_swiglu_batch_w4a16(
            CpuMoeIsa::Scalar,
            &x9,
            &xb9,
            &gu_qw,
            &gu_sc,
            &mut mid9_ref,
            inter,
            0,
            inter / 16,
            hidden,
        );
        moe_gate_up_swiglu_batch_w4a16(
            CpuMoeIsa::Avx512,
            &x9,
            &xb9,
            &gu_qw,
            &gu_sc,
            &mut mid9_avx,
            inter,
            0,
            inter / 16,
            hidden,
        );
        assert!((mid9_avx[8 * inter] - mid9_ref[8 * inter]).abs() < 1e-3);
        assert!((mid9_avx[9 * inter - 1] - mid9_ref[9 * inter - 1]).abs() < 1e-3);

        let m9_ptrs = [&mid1_ref[..]; 9];
        let mb9_ptrs = [&mb1[0][..]; 9];
        let tok9 = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let wts9 = [0.5f32; 9];
        let mut y9_ref = vec![0.0f32; 9 * hidden];
        let mut y9_avx = vec![0.0f32; 9 * hidden];
        moe_down_batch_w4a16(
            CpuMoeIsa::Scalar,
            &m9_ptrs,
            &mb9_ptrs,
            &tok9,
            &wts9,
            &dn_qw,
            &dn_sc,
            &mut y9_ref,
            hidden,
            0,
            hidden / 16,
            inter,
        );
        moe_down_batch_w4a16(
            CpuMoeIsa::Avx512,
            &m9_ptrs,
            &mb9_ptrs,
            &tok9,
            &wts9,
            &dn_qw,
            &dn_sc,
            &mut y9_avx,
            hidden,
            0,
            hidden / 16,
            inter,
        );
        assert!((y9_avx[8 * hidden] - y9_ref[8 * hidden]).abs() < 1e-2);
        assert!((y9_avx[9 * hidden - 1] - y9_ref[9 * hidden - 1]).abs() < 1e-2);

        let mut mid9_avx2 = vec![0.0f32; 9 * inter];
        moe_gate_up_swiglu_batch_w4a16(
            CpuMoeIsa::Avx2,
            &x9,
            &xb9,
            &gu_qw,
            &gu_sc,
            &mut mid9_avx2,
            inter,
            0,
            inter / 16,
            hidden,
        );
        assert!((mid9_avx2[8 * inter] - mid9_ref[8 * inter]).abs() < 1e-3);
        assert!((mid9_avx2[9 * inter - 1] - mid9_ref[9 * inter - 1]).abs() < 1e-3);

        let mut y9_avx2 = vec![0.0f32; 9 * hidden];
        moe_down_batch_w4a16(
            CpuMoeIsa::Avx2,
            &m9_ptrs,
            &mb9_ptrs,
            &tok9,
            &wts9,
            &dn_qw,
            &dn_sc,
            &mut y9_avx2,
            hidden,
            0,
            hidden / 16,
            inter,
        );
        assert!((y9_avx2[8 * hidden] - y9_ref[8 * hidden]).abs() < 1e-2);
        assert!((y9_avx2[9 * hidden - 1] - y9_ref[9 * hidden - 1]).abs() < 1e-2);
    }
}
