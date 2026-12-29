//! Dual-channel bounding-box (DC-Box) builder and AVX-512 / AVX2 / Scalar scoring kernels.
//!
//! Each KV block of [`DC_BOX_BLOCK_TOKENS`] tokens is summarized as a conservative symmetric-`i8`
//! axis-aligned bounding box `(b_min, b_max, b_scale_f16)` guaranteeing:
//! `b_min[d] * s_b <= k_t[d] <= b_max[d] * s_b` for every token `t` in the block and dimension `d`.
//!
//! Scoring returns [`DcBoxScores`]:
//! - `ub`: conservative upper bound `s_b * sum_d (max(q[d], 0) * b_max[d] + min(q[d], 0) * b_min[d])`
//!   satisfying `ub >= max_t dot(q, k_t)` (zero underestimation for branch-and-bound pruning).
//! - `midpoint`: box-center score `0.5 * s_b * sum_d (q[d] * (b_min[d] + b_max[d]))` for ranking.

use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

use crate::error::CpuMoeError;

/// Number of KV tokens summarized by a single DC-Box sub-box block.
pub const DC_BOX_BLOCK_TOKENS: usize = 16;

/// Number of DC-Box sub-boxes per 64-token KV cache page.
pub const DC_BOX_SUB_BOXES_PER_PAGE: usize = 4;

/// Absorbed DeepSeek MLA `c_KV` latent dimension.
pub const DC_BOX_MLA_KV_LORA_DIM: usize = 512;

/// Absorbed DeepSeek MLA RoPE `k_pe` dimension.
pub const DC_BOX_MLA_K_PE_DIM: usize = 64;

/// Combined absorbed DeepSeek MLA key dimension (`512 + 64 = 576`).
pub const DC_BOX_MLA_TOTAL_DIM: usize = 576;

/// Maximum finite positive IEEE-754 binary16 bit pattern (`65504.0`).
const F16_MAX_FINITE_BITS: u16 = 0x7BFF;

/// Dual-channel relevance scores for a single DC-Box candidate block.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DcBoxScores {
    /// Conservative upper bound on `max_{t in block} dot(q, k_t)` (zero-underestimation bound).
    pub ub: f32,
    /// Box-midpoint inner product `dot(q, 0.5 * (b_min + b_max) * s_b)` used for ordering.
    pub midpoint: f32,
}

#[inline]
fn f16_scale_round_up(max_abs: f32) -> (u16, f32) {
    let mut bits = f32_to_f16_bits(max_abs / 127.0).min(F16_MAX_FINITE_BITS);
    while bits < F16_MAX_FINITE_BITS && f16_bits_to_f32(bits) * 127.0 < max_abs {
        bits += 1;
    }
    (bits, f16_bits_to_f32(bits))
}

fn build_dc_box_with_scratch(
    keys: &[f32],
    dim: usize,
    mins: &mut [f32],
    maxs: &mut [f32],
    b_min: &mut [i8],
    b_max: &mut [i8],
) -> u16 {
    mins.copy_from_slice(&keys[..dim]);
    maxs.copy_from_slice(&keys[..dim]);
    for row in keys[dim..].chunks_exact(dim) {
        for ((mn, mx), &v) in mins.iter_mut().zip(maxs.iter_mut()).zip(row.iter()) {
            *mn = mn.min(v);
            *mx = mx.max(v);
        }
    }

    let max_abs = mins
        .iter()
        .zip(maxs.iter())
        .fold(0.0f32, |acc, (&mn, &mx)| acc.max(mn.abs()).max(mx.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        b_min[..dim].fill(0);
        b_max[..dim].fill(0);
        return 0;
    }

    let (scale_f16, scale_f32) = f16_scale_round_up(max_abs);
    for d in 0..dim {
        let mn = mins[d];
        let mx = maxs[d];
        let mut q_min = (mn / scale_f32).floor().clamp(-127.0, 127.0) as i8;
        let mut q_max = (mx / scale_f32).ceil().clamp(-127.0, 127.0) as i8;
        // `scale_f32` has <= 11 mantissa bits and `q_min`/`q_max` <= 7 bits, so the product is
        // exact in `f32`. Nudge by 1 step if `f32` division rounded across an exact integer.
        if f32::from(q_min) * scale_f32 > mn && q_min > -127 {
            q_min -= 1;
        }
        if f32::from(q_max) * scale_f32 < mx && q_max < 127 {
            q_max += 1;
        }
        b_min[d] = q_min;
        b_max[d] = q_max;
    }
    scale_f16
}

/// Builds a conservative symmetric-`i8` DC-Box `(b_min, b_max, b_scale_f16)` over row-major
/// `keys` of shape `[n_tokens, dim]`.
///
/// Rounds the FP16 scale **up** so `f16_bits_to_f32(scale) * 127.0 >= max_abs`, then floors
/// per-dimension minima and ceils per-dimension maxima to preserve the zero-underestimation
/// invariant. Returns `0` and zeroes `b_min[..dim]`/`b_max[..dim]` for empty or all-zero blocks.
#[must_use]
pub fn build_dc_box_f32(keys: &[f32], dim: usize, b_min: &mut [i8], b_max: &mut [i8]) -> u16 {
    if dim == 0 {
        return 0;
    }
    assert!(
        b_min.len() >= dim,
        "b_min too short: {} < {dim}",
        b_min.len()
    );
    assert!(
        b_max.len() >= dim,
        "b_max too short: {} < {dim}",
        b_max.len()
    );
    assert!(
        keys.len().is_multiple_of(dim),
        "keys length ({}) must be a multiple of dim ({dim})",
        keys.len()
    );
    if keys.is_empty() {
        b_min[..dim].fill(0);
        b_max[..dim].fill(0);
        return 0;
    }

    if dim <= DC_BOX_MLA_TOTAL_DIM {
        let mut mins = [0.0f32; DC_BOX_MLA_TOTAL_DIM];
        let mut maxs = [0.0f32; DC_BOX_MLA_TOTAL_DIM];
        build_dc_box_with_scratch(keys, dim, &mut mins[..dim], &mut maxs[..dim], b_min, b_max)
    } else {
        let mut mins = vec![0.0f32; dim];
        let mut maxs = vec![0.0f32; dim];
        build_dc_box_with_scratch(keys, dim, &mut mins, &mut maxs, b_min, b_max)
    }
}

#[inline]
fn score_dc_box_tail(
    q: &[f32],
    b_min: &[i8],
    b_max: &[i8],
    mut ub_acc: f32,
    mut mid_acc: f32,
) -> (f32, f32) {
    for ((&qv, &mn), &mx) in q.iter().zip(b_min.iter()).zip(b_max.iter()) {
        let bmin = f32::from(mn);
        let bmax = f32::from(mx);
        ub_acc += qv.max(0.0) * bmax + qv.min(0.0) * bmin;
        mid_acc += qv * (bmin + bmax);
    }
    (ub_acc, mid_acc)
}

/// Portable scalar DC-Box dual-channel scorer for a single box.
///
/// Computes exact `ub = s_b * sum_d (max(q[d], 0) * b_max[d] + min(q[d], 0) * b_min[d])` and
/// `midpoint = s_b * sum_d (q[d] * 0.5 * (b_min[d] + b_max[d]))`.
#[must_use]
pub fn score_dc_box_scalar(q: &[f32], b_min: &[i8], b_max: &[i8], b_scale_f16: u16) -> DcBoxScores {
    let dim = q.len();
    assert!(
        b_min.len() >= dim,
        "b_min too short: {} < {dim}",
        b_min.len()
    );
    assert!(
        b_max.len() >= dim,
        "b_max too short: {} < {dim}",
        b_max.len()
    );
    let s_b = f16_bits_to_f32(b_scale_f16);
    if s_b == 0.0 || dim == 0 {
        return DcBoxScores {
            ub: 0.0,
            midpoint: 0.0,
        };
    }
    let (ub_acc, mid_acc) = score_dc_box_tail(q, &b_min[..dim], &b_max[..dim], 0.0, 0.0);
    DcBoxScores {
        ub: s_b * ub_acc,
        midpoint: (0.5 * s_b) * mid_acc,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn host_supports_dc_box_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn host_supports_dc_box_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_m256_dc_box(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::{
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32,
        _mm_movehdup_ps, _mm_movehl_ps,
    };
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let sums = _mm_add_ps(sum128, _mm_movehdup_ps(sum128));
    _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)))
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_dc_box_simd_isa {
    (
        $feat:literal,
        $lanes:literal,
        $single_fn:ident,
        $batch_fn:ident,
        $mla_batch_fn:ident,
        $load_i8:ident,
        $reduce:ident,
        $setzero:ident,
        $loadu_ps:ident,
        $cvtepi8_epi32:ident,
        $cvtepi32_ps:ident,
        $max_ps:ident,
        $min_ps:ident,
        $add_ps:ident,
        $fmadd_ps:ident
    ) => {
        /// # Safety
        /// Caller must ensure host CPU supports `$feat` and `b_min.len() >= q.len()`, `b_max.len() >= q.len()`.
        #[target_feature(enable = $feat)]
        #[inline]
        unsafe fn $single_fn(
            q: &[f32],
            b_min: &[i8],
            b_max: &[i8],
            b_scale_f16: u16,
        ) -> DcBoxScores {
            use core::arch::x86_64::{
                __m128i, $add_ps, $cvtepi32_ps, $cvtepi8_epi32, $fmadd_ps, $load_i8, $loadu_ps,
                $max_ps, $min_ps, $setzero,
            };
            let dim = q.len();
            let s_b = f16_bits_to_f32(b_scale_f16);
            if s_b == 0.0 || dim == 0 {
                return DcBoxScores {
                    ub: 0.0,
                    midpoint: 0.0,
                };
            }
            let zero = $setzero();
            let mut ub_pos = zero;
            let mut ub_neg = zero;
            let mut mid_v = zero;
            let q_ptr = q.as_ptr();
            let min_ptr = b_min.as_ptr();
            let max_ptr = b_max.as_ptr();
            let mut d = 0usize;
            while d + $lanes <= dim {
                let qv = $loadu_ps(q_ptr.add(d));
                let bmin_raw = $load_i8(min_ptr.add(d).cast::<__m128i>());
                let bmax_raw = $load_i8(max_ptr.add(d).cast::<__m128i>());
                let bmin = $cvtepi32_ps($cvtepi8_epi32(bmin_raw));
                let bmax = $cvtepi32_ps($cvtepi8_epi32(bmax_raw));
                let q_pos = $max_ps(qv, zero);
                let q_neg = $min_ps(qv, zero);
                ub_pos = $fmadd_ps(q_pos, bmax, ub_pos);
                ub_neg = $fmadd_ps(q_neg, bmin, ub_neg);
                mid_v = $fmadd_ps(qv, $add_ps(bmin, bmax), mid_v);
                d += $lanes;
            }
            let ub_simd = $reduce($add_ps(ub_pos, ub_neg));
            let mid_simd = $reduce(mid_v);
            let (ub_acc, mid_acc) = if d < dim {
                score_dc_box_tail(&q[d..], &b_min[d..dim], &b_max[d..dim], ub_simd, mid_simd)
            } else {
                (ub_simd, mid_simd)
            };
            DcBoxScores {
                ub: s_b * ub_acc,
                midpoint: (0.5 * s_b) * mid_acc,
            }
        }

        /// # Safety
        /// Caller must ensure host CPU supports `$feat` and validated flat slice lengths.
        #[target_feature(enable = $feat)]
        unsafe fn $batch_fn(
            q: &[f32],
            b_min_flat: &[i8],
            b_max_flat: &[i8],
            b_scales_f16: &[u16],
            out_scores: &mut [DcBoxScores],
        ) {
            let dim = q.len();
            for (idx, (&scale_f16, slot)) in
                b_scales_f16.iter().zip(out_scores.iter_mut()).enumerate()
            {
                let off = idx * dim;
                *slot = $single_fn(
                    q,
                    &b_min_flat[off..off + dim],
                    &b_max_flat[off..off + dim],
                    scale_f16,
                );
            }
        }

        /// # Safety
        /// Caller must ensure host CPU supports `$feat` and validated flat MLA slice lengths.
        #[allow(
            clippy::too_many_arguments,
            reason = "Mirrors public MLA batch scoring contract with separate c_KV and k_pe slices"
        )]
        #[target_feature(enable = $feat)]
        unsafe fn $mla_batch_fn(
            q_nope_abs: &[f32],
            q_pe: &[f32],
            c_min_flat: &[i8],
            c_max_flat: &[i8],
            c_scales_f16: &[u16],
            pe_min_flat: &[i8],
            pe_max_flat: &[i8],
            pe_scales_f16: &[u16],
            out_scores: &mut [DcBoxScores],
        ) {
            let c_dim = q_nope_abs.len();
            let pe_dim = q_pe.len();
            for (idx, ((&c_sc, &pe_sc), slot)) in c_scales_f16
                .iter()
                .zip(pe_scales_f16.iter())
                .zip(out_scores.iter_mut())
                .enumerate()
            {
                let c_off = idx * c_dim;
                let pe_off = idx * pe_dim;
                let c_score = $single_fn(
                    q_nope_abs,
                    &c_min_flat[c_off..c_off + c_dim],
                    &c_max_flat[c_off..c_off + c_dim],
                    c_sc,
                );
                let pe_score = $single_fn(
                    q_pe,
                    &pe_min_flat[pe_off..pe_off + pe_dim],
                    &pe_max_flat[pe_off..pe_off + pe_dim],
                    pe_sc,
                );
                *slot = DcBoxScores {
                    ub: c_score.ub + pe_score.ub,
                    midpoint: c_score.midpoint + pe_score.midpoint,
                };
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::_mm512_reduce_add_ps;

#[cfg(target_arch = "x86_64")]
define_dc_box_simd_isa!(
    "avx512f",
    16,
    score_dc_box_avx512_unchecked,
    score_dc_boxes_batch_avx512,
    score_dc_boxes_mla_batch_avx512,
    _mm_loadu_si128,
    _mm512_reduce_add_ps,
    _mm512_setzero_ps,
    _mm512_loadu_ps,
    _mm512_cvtepi8_epi32,
    _mm512_cvtepi32_ps,
    _mm512_max_ps,
    _mm512_min_ps,
    _mm512_add_ps,
    _mm512_fmadd_ps
);

#[cfg(target_arch = "x86_64")]
define_dc_box_simd_isa!(
    "avx2,fma",
    8,
    score_dc_box_avx2_unchecked,
    score_dc_boxes_batch_avx2,
    score_dc_boxes_mla_batch_avx2,
    _mm_loadl_epi64,
    hsum_m256_dc_box,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_cvtepi8_epi32,
    _mm256_cvtepi32_ps,
    _mm256_max_ps,
    _mm256_min_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps
);

fn validate_flat_box_slices(
    min_what: &'static str,
    max_what: &'static str,
    n_boxes: usize,
    dim: usize,
    min_len: usize,
    max_len: usize,
) -> Result<(), CpuMoeError> {
    let required = n_boxes.checked_mul(dim).ok_or(CpuMoeError::InvalidShape(
        "DC-Box batch element count overflow",
    ))?;
    if min_len < required {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: min_what,
            expected: required,
            actual: min_len,
        });
    }
    if max_len < required {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: max_what,
            expected: required,
            actual: max_len,
        });
    }
    Ok(())
}

/// Scores a flat batch of `b_scales_f16.len()` DC-Boxes against query `q` using runtime-dispatched
/// AVX-512 (`avx512f`) -> AVX2 (`avx2 + fma`) -> Scalar kernels.
///
/// Supports `dim = 64, 128, 256, 512` and any general `dim > 0` (with scalar tail for widths not
/// divisible by the SIMD vector width).
pub fn score_dc_boxes_batch(
    q: &[f32],
    b_min_flat: &[i8],
    b_max_flat: &[i8],
    b_scales_f16: &[u16],
    out_scores: &mut [DcBoxScores],
) -> Result<(), CpuMoeError> {
    let n_boxes = b_scales_f16.len();
    if out_scores.len() < n_boxes {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "out_scores",
            expected: n_boxes,
            actual: out_scores.len(),
        });
    }
    if n_boxes == 0 {
        return Ok(());
    }
    let dim = q.len();
    validate_flat_box_slices(
        "b_min_flat",
        "b_max_flat",
        n_boxes,
        dim,
        b_min_flat.len(),
        b_max_flat.len(),
    )?;

    #[cfg(target_arch = "x86_64")]
    {
        if host_supports_dc_box_avx512() {
            // SAFETY: `host_supports_dc_box_avx512()` verified `avx512f`, and all flat/output slice
            // lengths were validated above.
            unsafe {
                score_dc_boxes_batch_avx512(q, b_min_flat, b_max_flat, b_scales_f16, out_scores);
            }
            return Ok(());
        }
        if host_supports_dc_box_avx2() {
            // SAFETY: `host_supports_dc_box_avx2()` verified `avx2` + `fma`, and all flat/output
            // slice lengths were validated above.
            unsafe {
                score_dc_boxes_batch_avx2(q, b_min_flat, b_max_flat, b_scales_f16, out_scores);
            }
            return Ok(());
        }
    }

    for (idx, (&scale_f16, slot)) in b_scales_f16.iter().zip(out_scores.iter_mut()).enumerate() {
        let off = idx * dim;
        *slot = score_dc_box_scalar(
            q,
            &b_min_flat[off..off + dim],
            &b_max_flat[off..off + dim],
            scale_f16,
        );
    }
    Ok(())
}

/// Scores a flat batch of absorbed MLA `(c_KV[512], k_pe[64])` DC-Boxes with independent FP16
/// scales `c_scales_f16` and `pe_scales_f16`, summing `(ub_c + ub_pe, midpoint_c + midpoint_pe)`.
///
/// Dispatches at runtime across AVX-512 (`avx512f`) -> AVX2 (`avx2 + fma`) -> Scalar.
#[allow(
    clippy::too_many_arguments,
    reason = "Public MLA batch scoring API takes separate c_KV and k_pe query, box, and scale slices"
)]
pub fn score_dc_boxes_mla_batch(
    q_nope_abs: &[f32],
    q_pe: &[f32],
    c_min_flat: &[i8],
    c_max_flat: &[i8],
    c_scales_f16: &[u16],
    pe_min_flat: &[i8],
    pe_max_flat: &[i8],
    pe_scales_f16: &[u16],
    out_scores: &mut [DcBoxScores],
) -> Result<(), CpuMoeError> {
    let n_boxes = c_scales_f16.len();
    if pe_scales_f16.len() != n_boxes {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "pe_scales_f16",
            expected: n_boxes,
            actual: pe_scales_f16.len(),
        });
    }
    if out_scores.len() < n_boxes {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "out_scores",
            expected: n_boxes,
            actual: out_scores.len(),
        });
    }
    if n_boxes == 0 {
        return Ok(());
    }
    let c_dim = q_nope_abs.len();
    let pe_dim = q_pe.len();
    validate_flat_box_slices(
        "c_min_flat",
        "c_max_flat",
        n_boxes,
        c_dim,
        c_min_flat.len(),
        c_max_flat.len(),
    )?;
    validate_flat_box_slices(
        "pe_min_flat",
        "pe_max_flat",
        n_boxes,
        pe_dim,
        pe_min_flat.len(),
        pe_max_flat.len(),
    )?;

    #[cfg(target_arch = "x86_64")]
    {
        if host_supports_dc_box_avx512() {
            // SAFETY: `host_supports_dc_box_avx512()` verified `avx512f`, and all c_KV/k_pe/output
            // slice lengths were validated above.
            unsafe {
                score_dc_boxes_mla_batch_avx512(
                    q_nope_abs,
                    q_pe,
                    c_min_flat,
                    c_max_flat,
                    c_scales_f16,
                    pe_min_flat,
                    pe_max_flat,
                    pe_scales_f16,
                    out_scores,
                );
            }
            return Ok(());
        }
        if host_supports_dc_box_avx2() {
            // SAFETY: `host_supports_dc_box_avx2()` verified `avx2` + `fma`, and all c_KV/k_pe/output
            // slice lengths were validated above.
            unsafe {
                score_dc_boxes_mla_batch_avx2(
                    q_nope_abs,
                    q_pe,
                    c_min_flat,
                    c_max_flat,
                    c_scales_f16,
                    pe_min_flat,
                    pe_max_flat,
                    pe_scales_f16,
                    out_scores,
                );
            }
            return Ok(());
        }
    }

    for (idx, ((&c_sc, &pe_sc), slot)) in c_scales_f16
        .iter()
        .zip(pe_scales_f16.iter())
        .zip(out_scores.iter_mut())
        .enumerate()
    {
        let c_off = idx * c_dim;
        let pe_off = idx * pe_dim;
        let c_score = score_dc_box_scalar(
            q_nope_abs,
            &c_min_flat[c_off..c_off + c_dim],
            &c_max_flat[c_off..c_off + c_dim],
            c_sc,
        );
        let pe_score = score_dc_box_scalar(
            q_pe,
            &pe_min_flat[pe_off..pe_off + pe_dim],
            &pe_max_flat[pe_off..pe_off + pe_dim],
            pe_sc,
        );
        *slot = DcBoxScores {
            ub: c_score.ub + pe_score.ub,
            midpoint: c_score.midpoint + pe_score.midpoint,
        };
    }
    Ok(())
}

/// Directly invokes the AVX2 + FMA single-box DC-Box kernel for ISA parity testing.
///
/// Returns `None` on non-`x86_64` hosts or CPUs lacking `avx2` + `fma`.
#[must_use]
pub fn score_dc_box_avx2_for_test(
    q: &[f32],
    b_min: &[i8],
    b_max: &[i8],
    b_scale_f16: u16,
) -> Option<DcBoxScores> {
    let dim = q.len();
    assert!(
        b_min.len() >= dim,
        "b_min too short: {} < {dim}",
        b_min.len()
    );
    assert!(
        b_max.len() >= dim,
        "b_max too short: {} < {dim}",
        b_max.len()
    );
    #[cfg(target_arch = "x86_64")]
    if host_supports_dc_box_avx2() {
        // SAFETY: `host_supports_dc_box_avx2()` verified `avx2` + `fma`, and slice bounds >= `dim`.
        return Some(unsafe {
            score_dc_box_avx2_unchecked(q, &b_min[..dim], &b_max[..dim], b_scale_f16)
        });
    }
    None
}

/// Directly invokes the AVX-512F single-box DC-Box kernel for ISA parity testing.
///
/// Returns `None` on non-`x86_64` hosts or CPUs lacking `avx512f`.
#[must_use]
pub fn score_dc_box_avx512_for_test(
    q: &[f32],
    b_min: &[i8],
    b_max: &[i8],
    b_scale_f16: u16,
) -> Option<DcBoxScores> {
    let dim = q.len();
    assert!(
        b_min.len() >= dim,
        "b_min too short: {} < {dim}",
        b_min.len()
    );
    assert!(
        b_max.len() >= dim,
        "b_max too short: {} < {dim}",
        b_max.len()
    );
    #[cfg(target_arch = "x86_64")]
    if host_supports_dc_box_avx512() {
        // SAFETY: `host_supports_dc_box_avx512()` verified `avx512f`, and slice bounds >= `dim`.
        return Some(unsafe {
            score_dc_box_avx512_unchecked(q, &b_min[..dim], &b_max[..dim], b_scale_f16)
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_signed(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
    }

    fn apply_rope_in_place(vec: &mut [f32], pos: usize, theta: f32) {
        let half = vec.len() / 2;
        for i in 0..half {
            let freq = (pos as f32) / theta.powf((2 * i) as f32 / (vec.len() as f32));
            let (s, c) = freq.sin_cos();
            let x0 = vec[2 * i];
            let x1 = vec[2 * i + 1];
            vec[2 * i] = x0 * c - x1 * s;
            vec[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn assert_scores_close(got: DcBoxScores, expected: DcBoxScores, label: &str) {
        let ub_tol = 1e-4 * expected.ub.abs().max(1.0);
        let mid_tol = 1e-4 * expected.midpoint.abs().max(1.0);
        assert!(
            (got.ub - expected.ub).abs() <= ub_tol,
            "{label} ub mismatch: got={}, expected={}, tol={ub_tol}",
            got.ub,
            expected.ub
        );
        assert!(
            (got.midpoint - expected.midpoint).abs() <= mid_tol,
            "{label} midpoint mismatch: got={}, expected={}, tol={mid_tol}",
            got.midpoint,
            expected.midpoint
        );
    }

    fn verify_isa_parity_for_dim(dim: usize, n_boxes: usize, seed: u64) {
        let mut rng = SplitMix64(seed);
        let q: Vec<f32> = (0..dim).map(|_| rng.next_signed(2.5)).collect();
        let mut b_min_flat = vec![0i8; n_boxes * dim];
        let mut b_max_flat = vec![0i8; n_boxes * dim];
        let mut scales = vec![0u16; n_boxes];

        for (b, scale_slot) in scales.iter_mut().enumerate() {
            let mag = 0.05 + (b as f32) * 0.25;
            let keys: Vec<f32> = (0..DC_BOX_BLOCK_TOKENS * dim)
                .map(|_| rng.next_signed(mag))
                .collect();
            let off = b * dim;
            *scale_slot = build_dc_box_f32(
                &keys,
                dim,
                &mut b_min_flat[off..off + dim],
                &mut b_max_flat[off..off + dim],
            );
        }

        let mut batch_out = vec![DcBoxScores::default(); n_boxes];
        score_dc_boxes_batch(&q, &b_min_flat, &b_max_flat, &scales, &mut batch_out)
            .expect("valid batch slices");

        for b in 0..n_boxes {
            let off = b * dim;
            let mn = &b_min_flat[off..off + dim];
            let mx = &b_max_flat[off..off + dim];
            let sc = scales[b];
            let expected = score_dc_box_scalar(&q, mn, mx, sc);
            assert_scores_close(batch_out[b], expected, "batch");
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                score_dc_box_avx2_for_test(&q, mn, mx, sc).is_some(),
                host_supports_dc_box_avx2()
            );
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                score_dc_box_avx512_for_test(&q, mn, mx, sc).is_some(),
                host_supports_dc_box_avx512()
            );
            if let Some(avx2) = score_dc_box_avx2_for_test(&q, mn, mx, sc) {
                assert_scores_close(avx2, expected, "avx2");
            }
            if let Some(avx512) = score_dc_box_avx512_for_test(&q, mn, mx, sc) {
                assert_scores_close(avx512, expected, "avx512");
            }
        }
    }

    fn verify_mla_isa_parity(n_boxes: usize, seed: u64) {
        let mut rng = SplitMix64(seed);
        let q_c: Vec<f32> = (0..DC_BOX_MLA_KV_LORA_DIM)
            .map(|_| rng.next_signed(1.5))
            .collect();
        let q_pe: Vec<f32> = (0..DC_BOX_MLA_K_PE_DIM)
            .map(|_| rng.next_signed(2.0))
            .collect();

        let mut c_min = vec![0i8; n_boxes * DC_BOX_MLA_KV_LORA_DIM];
        let mut c_max = vec![0i8; n_boxes * DC_BOX_MLA_KV_LORA_DIM];
        let mut c_sc = vec![0u16; n_boxes];
        let mut pe_min = vec![0i8; n_boxes * DC_BOX_MLA_K_PE_DIM];
        let mut pe_max = vec![0i8; n_boxes * DC_BOX_MLA_K_PE_DIM];
        let mut pe_sc = vec![0u16; n_boxes];

        for b in 0..n_boxes {
            let c_keys: Vec<f32> = (0..DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_KV_LORA_DIM)
                .map(|_| rng.next_signed(0.25))
                .collect();
            let pe_keys: Vec<f32> = (0..DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_K_PE_DIM)
                .map(|_| rng.next_signed(12.0))
                .collect();
            let c_off = b * DC_BOX_MLA_KV_LORA_DIM;
            let pe_off = b * DC_BOX_MLA_K_PE_DIM;
            c_sc[b] = build_dc_box_f32(
                &c_keys,
                DC_BOX_MLA_KV_LORA_DIM,
                &mut c_min[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM],
                &mut c_max[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM],
            );
            pe_sc[b] = build_dc_box_f32(
                &pe_keys,
                DC_BOX_MLA_K_PE_DIM,
                &mut pe_min[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM],
                &mut pe_max[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM],
            );
        }

        let mut out = vec![DcBoxScores::default(); n_boxes];
        score_dc_boxes_mla_batch(
            &q_c, &q_pe, &c_min, &c_max, &c_sc, &pe_min, &pe_max, &pe_sc, &mut out,
        )
        .expect("valid MLA batch slices");

        for b in 0..n_boxes {
            let c_off = b * DC_BOX_MLA_KV_LORA_DIM;
            let pe_off = b * DC_BOX_MLA_K_PE_DIM;
            let c_mn = &c_min[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM];
            let c_mx = &c_max[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM];
            let p_mn = &pe_min[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM];
            let p_mx = &pe_max[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM];

            let ref_c = score_dc_box_scalar(&q_c, c_mn, c_mx, c_sc[b]);
            let ref_pe = score_dc_box_scalar(&q_pe, p_mn, p_mx, pe_sc[b]);
            let expected = DcBoxScores {
                ub: ref_c.ub + ref_pe.ub,
                midpoint: ref_c.midpoint + ref_pe.midpoint,
            };
            assert_scores_close(out[b], expected, "mla_batch");
            if let (Some(ac), Some(ap)) = (
                score_dc_box_avx2_for_test(&q_c, c_mn, c_mx, c_sc[b]),
                score_dc_box_avx2_for_test(&q_pe, p_mn, p_mx, pe_sc[b]),
            ) {
                assert_scores_close(
                    DcBoxScores {
                        ub: ac.ub + ap.ub,
                        midpoint: ac.midpoint + ap.midpoint,
                    },
                    expected,
                    "mla_avx2",
                );
            }
            if let (Some(ac), Some(ap)) = (
                score_dc_box_avx512_for_test(&q_c, c_mn, c_mx, c_sc[b]),
                score_dc_box_avx512_for_test(&q_pe, p_mn, p_mx, pe_sc[b]),
            ) {
                assert_scores_close(
                    DcBoxScores {
                        ub: ac.ub + ap.ub,
                        midpoint: ac.midpoint + ap.midpoint,
                    },
                    expected,
                    "mla_avx512",
                );
            }
        }
    }

    fn verify_zero_underestimation_post_rope(dim: usize, n_blocks: usize, seed: u64) {
        let mut rng = SplitMix64(seed);
        let mut q: Vec<f32> = (0..dim).map(|_| rng.next_signed(3.0)).collect();
        apply_rope_in_place(&mut q, n_blocks * DC_BOX_BLOCK_TOKENS + 7, 10_000.0);

        let mut all_keys = Vec::with_capacity(n_blocks * DC_BOX_BLOCK_TOKENS * dim);
        let mut b_min_flat = vec![0i8; n_blocks * dim];
        let mut b_max_flat = vec![0i8; n_blocks * dim];
        let mut scales = vec![0u16; n_blocks];

        for (blk, scale_slot) in scales.iter_mut().enumerate() {
            let base_pos = blk * DC_BOX_BLOCK_TOKENS;
            let mut blk_keys = vec![0.0f32; DC_BOX_BLOCK_TOKENS * dim];
            let centroid: Vec<f32> = (0..dim).map(|_| rng.next_signed(2.0)).collect();
            for t in 0..DC_BOX_BLOCK_TOKENS {
                let row = &mut blk_keys[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    row[d] = centroid[d] + rng.next_signed(0.25);
                }
                apply_rope_in_place(row, base_pos + t, 10_000.0);
            }
            let off = blk * dim;
            *scale_slot = build_dc_box_f32(
                &blk_keys,
                dim,
                &mut b_min_flat[off..off + dim],
                &mut b_max_flat[off..off + dim],
            );
            all_keys.extend_from_slice(&blk_keys);
        }

        let mut scores = vec![DcBoxScores::default(); n_blocks];
        score_dc_boxes_batch(&q, &b_min_flat, &b_max_flat, &scales, &mut scores)
            .expect("valid post-RoPE slices");

        let mut violations = 0usize;
        for (blk, score) in scores.iter().enumerate() {
            for t in 0..DC_BOX_BLOCK_TOKENS {
                let off = (blk * DC_BOX_BLOCK_TOKENS + t) * dim;
                let exact = dot_f32(&q, &all_keys[off..off + dim]);
                if score.ub < exact {
                    violations += 1;
                }
            }
        }
        assert_eq!(
            violations, 0,
            "zero-underestimation violated for dim={dim}: {violations} tokens exceeded ub"
        );
    }

    fn verify_zero_underestimation_mla(n_blocks: usize, seed: u64) {
        let mut rng = SplitMix64(seed);
        let q_c: Vec<f32> = (0..DC_BOX_MLA_KV_LORA_DIM)
            .map(|_| rng.next_signed(1.5))
            .collect();
        let mut q_pe: Vec<f32> = (0..DC_BOX_MLA_K_PE_DIM)
            .map(|_| rng.next_signed(2.5))
            .collect();
        apply_rope_in_place(&mut q_pe, n_blocks * DC_BOX_BLOCK_TOKENS + 3, 10_000.0);

        let mut all_c = Vec::with_capacity(n_blocks * DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_KV_LORA_DIM);
        let mut all_pe = Vec::with_capacity(n_blocks * DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_K_PE_DIM);
        let mut c_min = vec![0i8; n_blocks * DC_BOX_MLA_KV_LORA_DIM];
        let mut c_max = vec![0i8; n_blocks * DC_BOX_MLA_KV_LORA_DIM];
        let mut c_sc = vec![0u16; n_blocks];
        let mut pe_min = vec![0i8; n_blocks * DC_BOX_MLA_K_PE_DIM];
        let mut pe_max = vec![0i8; n_blocks * DC_BOX_MLA_K_PE_DIM];
        let mut pe_sc = vec![0u16; n_blocks];

        for blk in 0..n_blocks {
            let base_pos = blk * DC_BOX_BLOCK_TOKENS;
            let mut blk_c = vec![0.0f32; DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_KV_LORA_DIM];
            let mut blk_pe = vec![0.0f32; DC_BOX_BLOCK_TOKENS * DC_BOX_MLA_K_PE_DIM];
            for t in 0..DC_BOX_BLOCK_TOKENS {
                for v in &mut blk_c[t * DC_BOX_MLA_KV_LORA_DIM..(t + 1) * DC_BOX_MLA_KV_LORA_DIM] {
                    *v = rng.next_signed(1.0);
                }
                let pe_row = &mut blk_pe[t * DC_BOX_MLA_K_PE_DIM..(t + 1) * DC_BOX_MLA_K_PE_DIM];
                for v in pe_row.iter_mut() {
                    *v = rng.next_signed(4.0);
                }
                apply_rope_in_place(pe_row, base_pos + t, 10_000.0);
            }
            let c_off = blk * DC_BOX_MLA_KV_LORA_DIM;
            let pe_off = blk * DC_BOX_MLA_K_PE_DIM;
            c_sc[blk] = build_dc_box_f32(
                &blk_c,
                DC_BOX_MLA_KV_LORA_DIM,
                &mut c_min[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM],
                &mut c_max[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM],
            );
            pe_sc[blk] = build_dc_box_f32(
                &blk_pe,
                DC_BOX_MLA_K_PE_DIM,
                &mut pe_min[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM],
                &mut pe_max[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM],
            );
            all_c.extend_from_slice(&blk_c);
            all_pe.extend_from_slice(&blk_pe);
        }

        let mut scores = vec![DcBoxScores::default(); n_blocks];
        score_dc_boxes_mla_batch(
            &q_c,
            &q_pe,
            &c_min,
            &c_max,
            &c_sc,
            &pe_min,
            &pe_max,
            &pe_sc,
            &mut scores,
        )
        .expect("valid MLA slices");

        let mut violations = 0usize;
        for (blk, score) in scores.iter().enumerate() {
            for t in 0..DC_BOX_BLOCK_TOKENS {
                let c_off = (blk * DC_BOX_BLOCK_TOKENS + t) * DC_BOX_MLA_KV_LORA_DIM;
                let pe_off = (blk * DC_BOX_BLOCK_TOKENS + t) * DC_BOX_MLA_K_PE_DIM;
                let exact = dot_f32(&q_c, &all_c[c_off..c_off + DC_BOX_MLA_KV_LORA_DIM])
                    + dot_f32(&q_pe, &all_pe[pe_off..pe_off + DC_BOX_MLA_K_PE_DIM]);
                if score.ub < exact {
                    violations += 1;
                }
            }
        }
        assert_eq!(
            violations, 0,
            "MLA zero-underestimation violated: {violations} tokens exceeded ub"
        );
    }

    fn verify_needle_pruning_rate(dim: usize, n_blocks: usize, needle_blk: usize, seed: u64) {
        let mut rng = SplitMix64(seed);
        let q: Vec<f32> = (0..dim).map(|_| rng.next_signed(1.0)).collect();
        let q_norm_sq = dot_f32(&q, &q);

        let mut b_min_flat = vec![0i8; n_blocks * dim];
        let mut b_max_flat = vec![0i8; n_blocks * dim];
        let mut scales = vec![0u16; n_blocks];
        let mut exact_needle = f32::NEG_INFINITY;

        for (blk, scale_slot) in scales.iter_mut().enumerate() {
            let mut blk_keys = vec![0.0f32; DC_BOX_BLOCK_TOKENS * dim];
            if blk == needle_blk {
                for t in 0..DC_BOX_BLOCK_TOKENS {
                    let row = &mut blk_keys[t * dim..(t + 1) * dim];
                    for d in 0..dim {
                        row[d] = 1.5 * q[d] + rng.next_signed(0.05);
                    }
                    exact_needle = exact_needle.max(dot_f32(&q, row));
                }
            } else {
                // Coherent haystack block orthogonalized against `q` with small intra-block spread.
                let mut centroid: Vec<f32> = (0..dim).map(|_| rng.next_signed(0.8)).collect();
                let proj = dot_f32(&centroid, &q) / q_norm_sq;
                for d in 0..dim {
                    centroid[d] -= proj * q[d];
                }
                for t in 0..DC_BOX_BLOCK_TOKENS {
                    let row = &mut blk_keys[t * dim..(t + 1) * dim];
                    for d in 0..dim {
                        row[d] = centroid[d] + rng.next_signed(0.08);
                    }
                }
            }
            let off = blk * dim;
            *scale_slot = build_dc_box_f32(
                &blk_keys,
                dim,
                &mut b_min_flat[off..off + dim],
                &mut b_max_flat[off..off + dim],
            );
        }

        let mut scores = vec![DcBoxScores::default(); n_blocks];
        score_dc_boxes_batch(&q, &b_min_flat, &b_max_flat, &scales, &mut scores)
            .expect("valid post-RoPE slices");

        assert!(
            scores[needle_blk].ub >= exact_needle,
            "needle block underestimated: ub={} < exact={exact_needle}",
            scores[needle_blk].ub
        );
        // Any block whose conservative UB falls strictly below the exact needle score is provably
        // dominated and safely pruned.
        let pruned = scores.iter().filter(|s| s.ub < exact_needle).count();
        let prune_rate = (pruned as f64) / (n_blocks as f64);
        assert!(
            prune_rate >= 0.90,
            "expected >= 90% pruning rate for dim={dim}, got {:.2}% ({pruned}/{n_blocks})",
            prune_rate * 100.0
        );
    }

    fn verify_scale_round_up_and_containment(keys: &[f32], dim: usize) {
        let mut b_min = vec![0i8; dim];
        let mut b_max = vec![0i8; dim];
        let scale_f16 = build_dc_box_f32(keys, dim, &mut b_min, &mut b_max);
        let scale_f32 = f16_bits_to_f32(scale_f16);
        let max_abs = keys.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        assert!(
            scale_f32 * 127.0 >= max_abs,
            "scale_f32 ({scale_f32}) * 127.0 < max_abs ({max_abs})"
        );
        for row in keys.chunks_exact(dim) {
            for d in 0..dim {
                let lo = f32::from(b_min[d]) * scale_f32;
                let hi = f32::from(b_max[d]) * scale_f32;
                assert!(
                    lo <= row[d] && row[d] <= hi,
                    "dim {d} value {} outside [{lo}, {hi}]",
                    row[d]
                );
            }
        }
    }

    #[test]
    fn constants_match_dc_box_contract() {
        assert_eq!(DC_BOX_BLOCK_TOKENS, 16);
        assert_eq!(DC_BOX_SUB_BOXES_PER_PAGE, 4);
        assert_eq!(DC_BOX_MLA_KV_LORA_DIM, 512);
        assert_eq!(DC_BOX_MLA_K_PE_DIM, 64);
        assert_eq!(DC_BOX_MLA_TOTAL_DIM, 576);
    }

    #[test]
    fn build_and_score_handle_empty_and_zero_blocks_cleanly() {
        let mut b_min = [42i8; 16];
        let mut b_max = [-42i8; 16];
        assert_eq!(build_dc_box_f32(&[], 16, &mut b_min, &mut b_max), 0);
        assert_eq!(b_min, [0i8; 16]);
        assert_eq!(b_max, [0i8; 16]);

        let zeros = [0.0f32; 32];
        b_min.fill(7);
        b_max.fill(-7);
        assert_eq!(build_dc_box_f32(&zeros, 16, &mut b_min, &mut b_max), 0);
        assert_eq!(b_min, [0i8; 16]);
        assert_eq!(b_max, [0i8; 16]);

        let q = [1.5f32; 16];
        let zero_score = DcBoxScores {
            ub: 0.0,
            midpoint: 0.0,
        };
        assert_eq!(score_dc_box_scalar(&q, &b_min, &b_max, 0), zero_score);
        let mut out = [DcBoxScores {
            ub: 9.0,
            midpoint: 9.0,
        }; 1];
        score_dc_boxes_batch(&q, &b_min, &b_max, &[0], &mut out).expect("valid zero-scale batch");
        assert_eq!(out[0], zero_score);
    }

    #[test]
    fn batch_scoring_rejects_short_slices_and_overflow_with_typed_errors() {
        let q = [1.0f32; 8];
        let b_min = [0i8; 16];
        let b_max = [0i8; 16];
        let scales = [0u16; 2];
        let mut short_out = [DcBoxScores::default(); 1];
        let mut ok_out = [DcBoxScores::default(); 2];

        assert!(matches!(
            score_dc_boxes_batch(&q, &b_min, &b_max, &scales, &mut short_out),
            Err(CpuMoeError::BufferLengthMismatch {
                what: "out_scores",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            score_dc_boxes_batch(&q, &b_min[..8], &b_max, &scales, &mut ok_out),
            Err(CpuMoeError::BufferLengthMismatch {
                what: "b_min_flat",
                expected: 16,
                actual: 8
            })
        ));
        assert!(matches!(
            score_dc_boxes_batch(&q, &b_min, &b_max[..12], &scales, &mut ok_out),
            Err(CpuMoeError::BufferLengthMismatch {
                what: "b_max_flat",
                expected: 16,
                actual: 12
            })
        ));
        assert!(matches!(
            validate_flat_box_slices("b_min_flat", "b_max_flat", usize::MAX, 2, 0, 0),
            Err(CpuMoeError::InvalidShape(_))
        ));

        let q_pe = [1.0f32; 4];
        let pe = [0i8; 8];
        assert!(matches!(
            score_dc_boxes_mla_batch(
                &q,
                &q_pe,
                &b_min,
                &b_max,
                &scales,
                &pe,
                &pe,
                &scales[..1],
                &mut ok_out,
            ),
            Err(CpuMoeError::BufferLengthMismatch {
                what: "pe_scales_f16",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            score_dc_boxes_mla_batch(
                &q,
                &q_pe,
                &b_min,
                &b_max,
                &scales,
                &pe,
                &pe[..4],
                &scales,
                &mut ok_out,
            ),
            Err(CpuMoeError::BufferLengthMismatch {
                what: "pe_max_flat",
                expected: 8,
                actual: 4
            })
        ));
    }

    #[test]
    fn build_dc_box_scale_rounds_up_and_contains_extremes() {
        verify_scale_round_up_and_containment(&[1.0, -1.0, 0.0, 0.5, -0.5, 0.125, -0.125, 1.0], 8);
        verify_scale_round_up_and_containment(&[1e-10, -1e-10, 0.0, 5e-11], 4);
        verify_scale_round_up_and_containment(&[127.0, -127.0, 63.5, -63.5], 4);
        verify_scale_round_up_and_containment(
            &[3.333_333_3, -2.666_666_7, 100.000_1, -100.000_1],
            4,
        );
    }

    #[test]
    fn simd_parity_gqa_and_tail_dimensions() {
        verify_isa_parity_for_dim(64, 32, 0x101);
        verify_isa_parity_for_dim(128, 64, 0x202);
        verify_isa_parity_for_dim(256, 64, 0x303);
        verify_isa_parity_for_dim(512, 32, 0x404);
        verify_isa_parity_for_dim(73, 24, 0x505);
        verify_isa_parity_for_dim(5, 16, 0x606);
    }

    #[test]
    fn simd_parity_mla_512_64() {
        verify_mla_isa_parity(64, 0x707);
    }

    #[test]
    fn zero_ub_underestimation_on_post_rope_gqa_and_mla() {
        verify_zero_underestimation_post_rope(128, 128, 0x808);
        verify_zero_underestimation_post_rope(256, 128, 0x909);
        verify_zero_underestimation_mla(128, 0xA0A);
    }

    #[test]
    fn needle_in_haystack_pruning_rate_exceeds_90_percent() {
        verify_needle_pruning_rate(128, 256, 173, 0xB0B);
        verify_needle_pruning_rate(256, 256, 41, 0xC0C);
    }
}
