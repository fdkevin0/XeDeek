//! `W3A16_G64` (2+1 split-plane, 3.250 bpw) AVX-512 and scalar MoE kernels.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::w3a16::W3A16G64Spec;

use crate::simd_util::swiglu_f16_round_scalar;
use crate::types::CpuMoeIsa;

const GRP: usize = W3A16G64Spec::GROUP_SIZE;
const U32_PER_GRP: usize = W3A16G64Spec::U32_PER_TILE_GROUP;

/// Evaluates `W3A16_G64` tile-interleaved `gate_up + SwiGLU` for tiles `[tile_begin, tile_end)`.
pub fn moe_gate_up_swiglu_w3a16(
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
            moe_gate_up_swiglu_w3a16_avx512(
                x_f32, x_bias, gu_qw, gu_sc, mid_out, tile_begin, tile_end, hidden,
            );
        };
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w3a16_avx2::moe_gate_up_swiglu_w3a16_avx2(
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

/// Evaluates `W3A16_G64` `down_proj` for tiles `[tile_begin, tile_end)` and accumulates into `y_accum`.
pub fn moe_down_w3a16(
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
            moe_down_w3a16_avx512(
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
        crate::w3a16_avx2::moe_down_w3a16_avx2(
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

#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_batch {
    ($len:expr, $fn:ident, $($arg:expr),+) => {
        match $len {
            2 => $fn::<2>($($arg),+),
            3 => $fn::<3>($($arg),+),
            4 => $fn::<4>($($arg),+),
            5 => $fn::<5>($($arg),+),
            6 => $fn::<6>($($arg),+),
            7 => $fn::<7>($($arg),+),
            8 => $fn::<8>($($arg),+),
            _ => {}
        }
    };
}

/// Evaluates batched `W3A16_G64` `gate_up + SwiGLU` into `mid_out_batch[cnt, inter]`.
pub fn moe_gate_up_swiglu_batch_w3a16(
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
        moe_gate_up_swiglu_batch_w3a16_slices(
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

/// Evaluates batched `W3A16_G64` `gate_up + SwiGLU` directly into disjoint row slices.
pub(crate) fn moe_gate_up_swiglu_batch_w3a16_slices(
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
                if take == 1 {
                    moe_gate_up_swiglu_w3a16_avx512(
                        x_ptrs[off],
                        xb_ptrs[off],
                        gu_qw,
                        gu_sc,
                        mid_out_ptrs[off],
                        tile_begin,
                        tile_end,
                        hidden,
                    );
                } else {
                    dispatch_batch!(
                        take,
                        gu_batch_impl,
                        &x_ptrs[off..off + take],
                        &xb_ptrs[off..off + take],
                        gu_qw,
                        gu_sc,
                        &mut mid_out_ptrs[off..off + take],
                        tile_begin,
                        tile_end,
                        hidden
                    );
                }
            }
            off += take;
        }
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w3a16_avx2::moe_gate_up_swiglu_batch_w3a16_avx2_slices(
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
        moe_gate_up_swiglu_w3a16(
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

/// Evaluates batched (`cnt` in `2..=8`) `W3A16_G64` `down_proj` and scatters `route_weights[j] * y` into `y_accum_batch`.
pub fn moe_down_batch_w3a16(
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
                if take == 1 {
                    let tok = token_indices[off];
                    moe_down_w3a16_avx512(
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
                } else {
                    dispatch_batch!(
                        take,
                        dn_batch_impl,
                        &mid_ptrs[off..off + take],
                        &midb_ptrs[off..off + take],
                        &token_indices[off..off + take],
                        &route_weights[off..off + take],
                        dn_qw,
                        dn_sc,
                        y_accum_batch,
                        hidden,
                        tile_begin,
                        tile_end,
                        inter
                    );
                }
            }
            off += take;
        }
        return;
    } else if isa == CpuMoeIsa::Avx2 {
        crate::w3a16_avx2::moe_down_batch_w3a16_avx2(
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
        moe_down_w3a16(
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
        for q in 0..2 {
            for p_in_q in 0..2 {
                let p = q * 2 + p_in_q;
                let (xs, hi_shift) = (&x_grp[p * 16..], p_in_q * 16);
                for r in 0..16 {
                    let lo_w = qw_grp[p * 16 + r];
                    let hi_w = qw_grp[64 + q * 16 + r] >> hi_shift;
                    for (j, &xv) in xs.iter().enumerate().take(16) {
                        let u = ((lo_w >> (2 * j)) & 3) | (((hi_w >> j) & 1) << 2);
                        acc[r] += (u as f32) * xv;
                    }
                }
            }
        }
        for r in 0..16 {
            out[r] += acc[r] * f16_bits_to_f32(sc_tile[kg * 16 + r]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w3a16_g64_ntiles_avx512<const N_TILES: usize>(
    x_f32: *const f32,
    x_bias: *const f32,
    qw_tiles: [*const u32; N_TILES],
    sc_tiles: [*const u16; N_TILES],
    num_kg: usize,
) -> [core::arch::x86_64::__m512; N_TILES] {
    use core::arch::x86_64::{
        __m256i, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps, _mm512_fmadd_ps,
        _mm512_loadu_si512, _mm512_mul_ps, _mm512_permutexvar_ps, _mm512_set1_ps, _mm512_setr_ps,
        _mm512_setzero_ps, _mm512_setzero_si512, _mm512_srli_epi32, _mm_prefetch, _MM_HINT_T0,
    };
    let c_lo0 = _mm512_setr_ps(
        0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3.,
    );
    let c_lo1 = _mm512_setr_ps(
        0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.,
    );
    let c_hi0 = _mm512_setr_ps(
        0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4.,
    );
    let c_hi1 = _mm512_setr_ps(
        0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4.,
    );
    let c_hi2 = _mm512_setr_ps(
        0., 0., 0., 0., 4., 4., 4., 4., 0., 0., 0., 0., 4., 4., 4., 4.,
    );
    let c_hi3 = _mm512_setr_ps(
        0., 0., 0., 0., 0., 0., 0., 0., 4., 4., 4., 4., 4., 4., 4., 4.,
    );

    let mut totals = [_mm512_setzero_ps(); N_TILES];
    for kg in 0..num_kg {
        let (grp_off, x_grp) = (kg * U32_PER_GRP, x_f32.add(kg * GRP));
        if kg + 1 < num_kg {
            for &tile in &qw_tiles {
                let nxt = tile.add(grp_off + U32_PER_GRP).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(nxt);
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(32 * 4));
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(64 * 4));
            }
        }
        let mut acc0 = [_mm512_set1_ps(*x_bias.add(kg)); N_TILES];
        let mut acc1 = [_mm512_setzero_ps(); N_TILES];

        let (mut lo, mut hi) = (
            [_mm512_setzero_si512(); N_TILES],
            [_mm512_setzero_si512(); N_TILES],
        );
        for p in 0..4 {
            for t in 0..N_TILES {
                lo[t] = _mm512_loadu_si512(qw_tiles[t].add(grp_off + p * 16).cast::<__m512i>());
            }
            let xs = x_grp.add(p * 16);
            for n in 0..8 {
                let lut = _mm512_fmadd_ps(
                    c_lo0,
                    _mm512_set1_ps(*xs.add(2 * n)),
                    _mm512_mul_ps(c_lo1, _mm512_set1_ps(*xs.add(2 * n + 1))),
                );
                for t in 0..N_TILES {
                    let v = _mm512_permutexvar_ps(lo[t], lut);
                    if (n & 1) == 0 {
                        acc0[t] = _mm512_add_ps(acc0[t], v);
                    } else {
                        acc1[t] = _mm512_add_ps(acc1[t], v);
                    }
                    if n < 7 {
                        lo[t] = _mm512_srli_epi32(lo[t], 4);
                    }
                }
            }
        }
        for q in 0..2 {
            for t in 0..N_TILES {
                hi[t] =
                    _mm512_loadu_si512(qw_tiles[t].add(grp_off + 64 + q * 16).cast::<__m512i>());
            }
            let xs = x_grp.add(q * 32);
            for n in 0..8 {
                let lut_hi = _mm512_add_ps(
                    _mm512_fmadd_ps(
                        c_hi0,
                        _mm512_set1_ps(*xs.add(4 * n)),
                        _mm512_mul_ps(c_hi1, _mm512_set1_ps(*xs.add(4 * n + 1))),
                    ),
                    _mm512_fmadd_ps(
                        c_hi2,
                        _mm512_set1_ps(*xs.add(4 * n + 2)),
                        _mm512_mul_ps(c_hi3, _mm512_set1_ps(*xs.add(4 * n + 3))),
                    ),
                );
                for t in 0..N_TILES {
                    let v = _mm512_permutexvar_ps(hi[t], lut_hi);
                    if (n & 1) == 0 {
                        acc0[t] = _mm512_add_ps(acc0[t], v);
                    } else {
                        acc1[t] = _mm512_add_ps(acc1[t], v);
                    }
                    if n < 7 {
                        hi[t] = _mm512_srli_epi32(hi[t], 4);
                    }
                }
            }
        }
        for (t, &qw_tile) in qw_tiles.iter().enumerate() {
            let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(
                sc_tiles[t].add(kg * 16).cast::<__m256i>(),
            ));
            let _ = qw_tile;
            totals[t] = _mm512_fmadd_ps(_mm512_add_ps(acc0[t], acc1[t]), sc_f, totals[t]);
        }
    }
    totals
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn moe_gate_up_swiglu_w3a16_avx512(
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
    let mut nt = tile_begin;
    while nt + 1 < tile_end {
        let qwp = std::array::from_fn(|i| gu_qw.as_ptr().add((2 * nt + i) * qw_s));
        let scp = std::array::from_fn(|i| gu_sc.as_ptr().add((2 * nt + i) * sc_s));
        let outs =
            gemv_w3a16_g64_ntiles_avx512::<4>(x_f32.as_ptr(), x_bias.as_ptr(), qwp, scp, num_kg);
        _mm512_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx512(outs[0], outs[1]),
        );
        _mm512_storeu_ps(
            mid_out.as_mut_ptr().add((nt + 1) * 16),
            swiglu_f16round_avx512(outs[2], outs[3]),
        );
        nt += 2;
    }
    while nt < tile_end {
        let qwp = [
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
        ];
        let scp = [
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
        ];
        let outs =
            gemv_w3a16_g64_ntiles_avx512::<2>(x_f32.as_ptr(), x_bias.as_ptr(), qwp, scp, num_kg);
        _mm512_storeu_ps(
            mid_out.as_mut_ptr().add(nt * 16),
            swiglu_f16round_avx512(outs[0], outs[1]),
        );
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn moe_down_w3a16_avx512(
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
    let mut nt = tile_begin;
    while nt + 3 < tile_end {
        let qwp = std::array::from_fn(|i| dn_qw.as_ptr().add((nt + i) * qw_s));
        let scp = std::array::from_fn(|i| dn_sc.as_ptr().add((nt + i) * sc_s));
        let outs = gemv_w3a16_g64_ntiles_avx512::<4>(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            qwp,
            scp,
            num_kg,
        );
        for (t, &out_v) in outs.iter().enumerate() {
            let dst = y_accum.as_mut_ptr().add((nt + t) * 16);
            _mm512_storeu_ps(
                dst,
                if accumulate {
                    _mm512_fmadd_ps(out_v, rw_v, _mm512_loadu_ps(dst))
                } else {
                    _mm512_mul_ps(out_v, rw_v)
                },
            );
        }
        nt += 4;
    }
    while nt < tile_end {
        let outs = gemv_w3a16_g64_ntiles_avx512::<1>(
            mid_f32.as_ptr(),
            mid_bias.as_ptr(),
            [dn_qw.as_ptr().add(nt * qw_s)],
            [dn_sc.as_ptr().add(nt * sc_s)],
            num_kg,
        );
        let dst = y_accum.as_mut_ptr().add(nt * 16);
        _mm512_storeu_ps(
            dst,
            if accumulate {
                _mm512_fmadd_ps(outs[0], rw_v, _mm512_loadu_ps(dst))
            } else {
                _mm512_mul_ps(outs[0], rw_v)
            },
        );
        nt += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[inline]
unsafe fn gemv_w3a16_g64_ntiles_batch_avx512<const N_TILES: usize, const CNT: usize>(
    x_ptrs: &[*const f32; CNT],
    x_bias_ptrs: &[*const f32; CNT],
    qw_tiles: [*const u32; N_TILES],
    sc_tiles: [*const u16; N_TILES],
    num_kg: usize,
) -> [[core::arch::x86_64::__m512; CNT]; N_TILES] {
    use core::arch::x86_64::{
        __m256i, __m512, __m512i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtph_ps,
        _mm512_fmadd_ps, _mm512_loadu_si512, _mm512_mul_ps, _mm512_permutexvar_ps, _mm512_set1_ps,
        _mm512_setr_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_srli_epi32, _mm_prefetch,
        _MM_HINT_T0,
    };
    let c_lo0 = _mm512_setr_ps(
        0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3., 0., 1., 2., 3.,
    );
    let c_lo1 = _mm512_setr_ps(
        0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.,
    );
    let c_hi0 = _mm512_setr_ps(
        0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4., 0., 4.,
    );
    let c_hi1 = _mm512_setr_ps(
        0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4., 0., 0., 4., 4.,
    );
    let c_hi2 = _mm512_setr_ps(
        0., 0., 0., 0., 4., 4., 4., 4., 0., 0., 0., 0., 4., 4., 4., 4.,
    );
    let c_hi3 = _mm512_setr_ps(
        0., 0., 0., 0., 0., 0., 0., 0., 4., 4., 4., 4., 4., 4., 4., 4.,
    );

    let mut totals = [[_mm512_setzero_ps(); CNT]; N_TILES];
    for kg in 0..num_kg {
        let (grp_off, k_grp_off) = (kg * U32_PER_GRP, kg * GRP);
        if kg + 1 < num_kg {
            for &tile in &qw_tiles {
                let nxt = tile.add(grp_off + U32_PER_GRP).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(nxt);
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(32 * 4));
                _mm_prefetch::<_MM_HINT_T0>(nxt.add(64 * 4));
            }
        }
        let mut acc: [[__m512; CNT]; N_TILES] = std::array::from_fn(|_| {
            std::array::from_fn(|t| _mm512_set1_ps(*x_bias_ptrs[t].add(kg)))
        });
        let (mut lo, mut hi) = (
            [_mm512_setzero_si512(); N_TILES],
            [_mm512_setzero_si512(); N_TILES],
        );
        for p in 0..4 {
            for tl in 0..N_TILES {
                lo[tl] = _mm512_loadu_si512(qw_tiles[tl].add(grp_off + p * 16).cast::<__m512i>());
            }
            let k_off = k_grp_off + p * 16;
            for n in 0..8 {
                for t in 0..CNT {
                    let lut = _mm512_fmadd_ps(
                        c_lo0,
                        _mm512_set1_ps(*x_ptrs[t].add(k_off + 2 * n)),
                        _mm512_mul_ps(c_lo1, _mm512_set1_ps(*x_ptrs[t].add(k_off + 2 * n + 1))),
                    );
                    for tl in 0..N_TILES {
                        acc[tl][t] = _mm512_add_ps(acc[tl][t], _mm512_permutexvar_ps(lo[tl], lut));
                    }
                }
                if n < 7 {
                    for v in &mut lo {
                        *v = _mm512_srli_epi32(*v, 4);
                    }
                }
            }
        }
        for q in 0..2 {
            for tl in 0..N_TILES {
                hi[tl] =
                    _mm512_loadu_si512(qw_tiles[tl].add(grp_off + 64 + q * 16).cast::<__m512i>());
            }
            let k_off = k_grp_off + q * 32;
            for n in 0..8 {
                for t in 0..CNT {
                    let lut_hi = _mm512_add_ps(
                        _mm512_fmadd_ps(
                            c_hi0,
                            _mm512_set1_ps(*x_ptrs[t].add(k_off + 4 * n)),
                            _mm512_mul_ps(c_hi1, _mm512_set1_ps(*x_ptrs[t].add(k_off + 4 * n + 1))),
                        ),
                        _mm512_fmadd_ps(
                            c_hi2,
                            _mm512_set1_ps(*x_ptrs[t].add(k_off + 4 * n + 2)),
                            _mm512_mul_ps(c_hi3, _mm512_set1_ps(*x_ptrs[t].add(k_off + 4 * n + 3))),
                        ),
                    );
                    for tl in 0..N_TILES {
                        acc[tl][t] =
                            _mm512_add_ps(acc[tl][t], _mm512_permutexvar_ps(hi[tl], lut_hi));
                    }
                }
                if n < 7 {
                    for v in &mut hi {
                        *v = _mm512_srli_epi32(*v, 4);
                    }
                }
            }
        }
        for tl in 0..N_TILES {
            let sc_f = _mm512_cvtph_ps(_mm256_loadu_si256(
                sc_tiles[tl].add(kg * 16).cast::<__m256i>(),
            ));
            for t in 0..CNT {
                totals[tl][t] = _mm512_fmadd_ps(acc[tl][t], sc_f, totals[tl][t]);
            }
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
        let qwp = [
            gu_qw.as_ptr().add((2 * nt) * qw_s),
            gu_qw.as_ptr().add((2 * nt + 1) * qw_s),
        ];
        let scp = [
            gu_sc.as_ptr().add((2 * nt) * sc_s),
            gu_sc.as_ptr().add((2 * nt + 1) * sc_s),
        ];
        let outs = gemv_w3a16_g64_ntiles_batch_avx512::<2, CNT>(&xp, &xbp, qwp, scp, num_kg);
        for j in 0..CNT {
            _mm512_storeu_ps(
                mp[j].add(nt * 16),
                swiglu_f16round_avx512(outs[0][j], outs[1][j]),
            );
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
    let mut nt = tile_begin;
    while nt + 1 < tile_end {
        let qwp = [
            dn_qw.as_ptr().add(nt * qw_s),
            dn_qw.as_ptr().add((nt + 1) * qw_s),
        ];
        let scp = [
            dn_sc.as_ptr().add(nt * sc_s),
            dn_sc.as_ptr().add((nt + 1) * sc_s),
        ];
        let yv = gemv_w3a16_g64_ntiles_batch_avx512::<2, CNT>(&mp, &mbp, qwp, scp, num_kg);
        for j in 0..CNT {
            let rw = _mm512_set1_ps(route_weights[j]);
            let base = token_indices[j] * hidden + nt * 16;
            let dst0 = y_accum.as_mut_ptr().add(base);
            let dst1 = dst0.add(16);
            _mm512_storeu_ps(dst0, _mm512_fmadd_ps(yv[0][j], rw, _mm512_loadu_ps(dst0)));
            _mm512_storeu_ps(dst1, _mm512_fmadd_ps(yv[1][j], rw, _mm512_loadu_ps(dst1)));
        }
        nt += 2;
    }
    while nt < tile_end {
        let yv = gemv_w3a16_g64_ntiles_batch_avx512::<1, CNT>(
            &mp,
            &mbp,
            [dn_qw.as_ptr().add(nt * qw_s)],
            [dn_sc.as_ptr().add(nt * sc_s)],
            num_kg,
        );
        for j in 0..CNT {
            let dst = y_accum
                .as_mut_ptr()
                .add(token_indices[j] * hidden + nt * 16);
            _mm512_storeu_ps(
                dst,
                _mm512_fmadd_ps(
                    yv[0][j],
                    _mm512_set1_ps(route_weights[j]),
                    _mm512_loadu_ps(dst),
                ),
            );
        }
        nt += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_w3a16_handles_len_1_and_len_9_consistently_across_isas() {
        let hidden = 64usize;
        let inter = 64usize;
        let gu_qw = vec![0xFFFF_FFFFu32; 2 * (inter / 16) * U32_PER_GRP];
        let gu_sc = vec![0x3C00u16; 2 * (inter / 16) * 16]; // 1.0f16
        let dn_qw = vec![0xFFFF_FFFFu32; (hidden / 16) * U32_PER_GRP];
        let dn_sc = vec![0x3C00u16; (hidden / 16) * 16];

        let x_row = vec![0.25f32; hidden];
        let xb_row = [-4.0f32 * 0.25 * (hidden as f32)];

        // batch == 1 (previously a silent no-op on AVX-512)
        let x1 = [&x_row[..]];
        let xb1 = [&xb_row[..]];
        let mut mid1_ref = vec![0.0f32; inter];
        let mut mid1_avx = vec![0.0f32; inter];
        moe_gate_up_swiglu_batch_w3a16(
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
        moe_gate_up_swiglu_batch_w3a16(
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

        let mb1 = [[-4.0f32 * mid1_ref.iter().sum::<f32>()]];
        let m1_ptrs = [&mid1_ref[..]];
        let mb1_ptrs = [&mb1[0][..]];
        let mut y1_ref = vec![0.0f32; hidden];
        let mut y1_avx = vec![0.0f32; hidden];
        moe_down_batch_w3a16(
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
        moe_down_batch_w3a16(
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
        moe_gate_up_swiglu_batch_w3a16(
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
        moe_gate_up_swiglu_batch_w3a16(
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
        moe_down_batch_w3a16(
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
        moe_down_batch_w3a16(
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
        moe_gate_up_swiglu_batch_w3a16(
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
        moe_down_batch_w3a16(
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
