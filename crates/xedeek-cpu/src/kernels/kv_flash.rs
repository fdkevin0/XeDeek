//! CPU-side paged cold-KV FlashDecoding (`Q8_0`, `Q4_0`, `K8V4`) with Online Softmax on
//! [`SpinPool`] and numerically stable LogSumExp (`LSE`) merge back to GPU hot-KV outputs.
//!
//! Directly consumes the canonical GPU paged KV layout (`KvQ4G32Spec`, `page_tokens = 64`,
//! `head_dim = 64 | 128 | 256`, GQA `num_q_heads / num_kv_heads`) so 256K-1M host-resident
//! cold KV pages can be attended directly on CPU without PCIe transfer back to VRAM.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::types::CpuMoeIsa;

/// Tokens per paged KV cache block (matches `xedeek_engine::kv::KV_PAGE_TOKENS`).
pub const KV_FLASH_PAGE_TOKENS: usize = 64;
/// Maximum supported attention head dimension (`256`).
pub const KV_FLASH_MAX_HEAD_DIM: usize = KvQ4G32Spec::HEAD_DIM_256;

/// One selected physical KV page and its valid token count (`1..=64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageSelection {
    /// Physical page index inside [`PagedKvPagesView`].
    pub page_id: usize,
    /// Valid token slots in `[0..=64]` (`0` skips the page cleanly).
    pub valid_tokens: usize,
}

impl KvPageSelection {
    /// Full 64-token page selection.
    #[must_use]
    pub const fn full(page_id: usize) -> Self {
        Self {
            page_id,
            valid_tokens: KV_FLASH_PAGE_TOKENS,
        }
    }

    /// Partial or variable-length page selection (`valid_tokens <= 64`).
    #[must_use]
    pub const fn partial(page_id: usize, valid_tokens: usize) -> Self {
        Self {
            page_id,
            valid_tokens,
        }
    }
}

/// Non-owning view of one layer's host-resident paged quantized KV cache matching GPU
/// `KvPageLayout` (`[page][kv_head][slot(0..64)][plane_elems]`).
#[derive(Debug, Clone, Copy)]
pub struct PagedKvPagesView<'a> {
    /// KV quantization mode (`Q8_0`, `Q4_0`, or `K8V4`).
    pub kv_quant: KvQuantMode,
    /// Number of KV heads per layer.
    pub num_kv_heads: usize,
    /// Attention head dimension (`64`, `128`, or `256`; `Q4_0`/`K8V4` require `128` or `256`).
    pub head_dim: usize,
    /// Total backing physical pages available in the buffers below.
    pub num_pages: usize,
    /// Quantized K-plane bytes (`[num_pages * num_kv_heads * 64 * k_data_bytes_per_ht]`).
    pub k_data: &'a [u8],
    /// FP16 K-plane scale/zero metadata (`[num_pages * num_kv_heads * 64 * k_scale_halves]`).
    pub k_scales: &'a [u16],
    /// Quantized V-plane bytes (`[num_pages * num_kv_heads * 64 * v_data_bytes_per_ht]`).
    pub v_data: &'a [u8],
    /// FP16 V-plane scale/zero metadata (`[num_pages * num_kv_heads * 64 * v_scale_halves]`).
    pub v_scales: &'a [u16],
}

impl PagedKvPagesView<'_> {
    /// Validates KV quantization geometry and backing buffer lengths.
    pub fn validate(&self) -> Result<(), CpuMoeError> {
        if self.num_kv_heads == 0 {
            return Err(CpuMoeError::InvalidShape("num_kv_heads must be > 0"));
        }
        if !matches!(self.head_dim, 64 | 128 | 256) {
            return Err(CpuMoeError::InvalidShape(
                "cold KV FlashDecoding supports head_dim 64, 128, or 256",
            ));
        }
        if self.kv_quant != KvQuantMode::Q8_0 && self.head_dim == 64 {
            return Err(CpuMoeError::InvalidShape(
                "KV Q4_0 and K8V4 require head_dim == 128 or 256",
            ));
        }
        let slots = self
            .num_pages
            .checked_mul(self.num_kv_heads)
            .and_then(|v| v.checked_mul(KV_FLASH_PAGE_TOKENS))
            .ok_or(CpuMoeError::InvalidArgument("KV page slot count overflow"))?;
        let checks = [
            (
                "k_data",
                slots * KvQ4G32Spec::k_data_bytes_per_head_token(self.kv_quant, self.head_dim),
                self.k_data.len(),
            ),
            (
                "k_scales",
                slots * KvQ4G32Spec::k_scale_halves_per_head_token(self.kv_quant, self.head_dim),
                self.k_scales.len(),
            ),
            (
                "v_data",
                slots * KvQ4G32Spec::v_data_bytes_per_head_token(self.kv_quant, self.head_dim),
                self.v_data.len(),
            ),
            (
                "v_scales",
                slots * KvQ4G32Spec::v_scale_halves_per_head_token(self.kv_quant, self.head_dim),
                self.v_scales.len(),
            ),
        ];
        for (what, expected, actual) in checks {
            if actual < expected {
                return Err(CpuMoeError::BufferLengthMismatch {
                    what,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }

    #[inline]
    const fn head_token_index(&self, page_id: usize, kv_head: usize, slot: usize) -> usize {
        (page_id * self.num_kv_heads + kv_head) * KV_FLASH_PAGE_TOKENS + slot
    }
}

/// Output of CPU cold-KV FlashDecoding: normalized partial attention output and natural `LSE`.
#[derive(Debug, Clone, PartialEq)]
pub struct ColdKvFlashResult {
    /// Partial attention output `[num_q_heads * head_dim]` (zeroed for heads with 0 tokens).
    pub o_partial: Vec<f32>,
    /// Natural log-sum-exp `m + ln(l)` per query head (`f32::NEG_INFINITY` when empty).
    pub lse: Vec<f32>,
}

/// Numerically stable LogSumExp (`LSE`) attention merge combining two partial FlashDecoding
/// branches `(o_a, lse_a)` (e.g. GPU hot KV) and `(o_b, lse_b)` (e.g. CPU cold KV).
///
/// Properly handles `-inf` / empty-page branches without NaN or catastrophic cancellation.
pub fn merge_flash_lse(
    o_a: &[f32],
    lse_a: &[f32],
    o_b: &[f32],
    lse_b: &[f32],
    head_dim: usize,
    o_out: &mut [f32],
    lse_out: &mut [f32],
) -> Result<(), CpuMoeError> {
    if head_dim == 0 {
        return Err(CpuMoeError::InvalidShape("head_dim must be > 0"));
    }
    let num_heads = lse_a.len();
    let expected_o = num_heads
        .checked_mul(head_dim)
        .ok_or(CpuMoeError::InvalidArgument(
            "num_heads * head_dim overflow",
        ))?;
    let checks = [
        ("o_a", expected_o, o_a.len()),
        ("lse_b", num_heads, lse_b.len()),
        ("o_b", expected_o, o_b.len()),
        ("o_out", expected_o, o_out.len()),
        ("lse_out", num_heads, lse_out.len()),
    ];
    for (what, expected, actual) in checks {
        if actual < expected {
            return Err(CpuMoeError::BufferLengthMismatch {
                what,
                expected,
                actual,
            });
        }
    }
    for h in 0..num_heads {
        let (a, b) = (lse_a[h], lse_b[h]);
        let off = h * head_dim;
        let dst = &mut o_out[off..off + head_dim];
        let a_ok = a.is_finite();
        let b_ok = b.is_finite();
        match (a_ok, b_ok) {
            (false, false) => {
                lse_out[h] = f32::NEG_INFINITY;
                dst.fill(0.0);
            }
            (false, true) => {
                lse_out[h] = b;
                dst.copy_from_slice(&o_b[off..off + head_dim]);
            }
            (true, false) => {
                lse_out[h] = a;
                dst.copy_from_slice(&o_a[off..off + head_dim]);
            }
            (true, true) => {
                let (af, bf) = (f64::from(a), f64::from(b));
                let m = af.max(bf);
                let wa = (af - m).exp();
                let wb = (bf - m).exp();
                let denom = wa + wb;
                let pa = (wa / denom) as f32;
                let pb = (wb / denom) as f32;
                lse_out[h] = (m + denom.ln()) as f32;
                let sa = &o_a[off..off + head_dim];
                let sb = &o_b[off..off + head_dim];
                for d in 0..head_dim {
                    dst[d] = sa[d].mul_add(pa, sb[d] * pb);
                }
            }
        }
    }
    Ok(())
}

fn merge_flash_lse_inplace(
    o_acc: &mut [f32],
    lse_acc: &mut [f32],
    o_other: &[f32],
    lse_other: &[f32],
    head_dim: usize,
) {
    let num_heads = lse_acc.len();
    for h in 0..num_heads {
        let (a, b) = (lse_acc[h], lse_other[h]);
        if !b.is_finite() {
            continue;
        }
        let off = h * head_dim;
        let dst = &mut o_acc[off..off + head_dim];
        let src = &o_other[off..off + head_dim];
        if !a.is_finite() {
            lse_acc[h] = b;
            dst.copy_from_slice(src);
            continue;
        }
        let (af, bf) = (f64::from(a), f64::from(b));
        let m = af.max(bf);
        let wa = (af - m).exp();
        let wb = (bf - m).exp();
        let denom = wa + wb;
        let pa = (wa / denom) as f32;
        let pb = (wb / denom) as f32;
        lse_acc[h] = (m + denom.ln()) as f32;
        for d in 0..head_dim {
            dst[d] = dst[d].mul_add(pa, src[d] * pb);
        }
    }
}

/// Decodes one K or V head-token vector (`Q8_0` or planar `Q4_G32`) into `dst[..head_dim]`.
#[inline]
fn decode_kv_head_token_scalar(
    is_q4: bool,
    head_dim: usize,
    data: &[u8],
    scales: &[u16],
    dst: &mut [f32],
) {
    if !is_q4 {
        let s = f16_bits_to_f32(scales[0]);
        for d in 0..head_dim {
            dst[d] = f32::from(data[d] as i8) * s;
        }
        return;
    }
    let blocks = head_dim / KvQ4G32Spec::HEAD_DIM;
    for blk in 0..blocks {
        let bytes = &data[blk * 64..(blk + 1) * 64];
        let sz = &scales[blk * 8..(blk + 1) * 8];
        let s: [f32; 4] = std::array::from_fn(|g| f16_bits_to_f32(sz[g]));
        let z: [f32; 4] = std::array::from_fn(|g| f16_bits_to_f32(sz[4 + g]));
        let out_b = &mut dst[blk * 128..(blk + 1) * 128];
        for i in 0..32 {
            let b0 = bytes[i];
            let b1 = bytes[32 + i];
            out_b[i] = f32::from(b0 & 0x0F).mul_add(s[0], z[0]);
            out_b[32 + i] = f32::from(b1 & 0x0F).mul_add(s[1], z[1]);
            out_b[64 + i] = f32::from(b0 >> 4).mul_add(s[2], z[2]);
            out_b[96 + i] = f32::from(b1 >> 4).mul_add(s[3], z[3]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[inline]
unsafe fn decode_kv_head_token_avx512(
    is_q4: bool,
    head_dim: usize,
    data: *const u8,
    scales: *const u16,
    dst: *mut f32,
) {
    use core::arch::x86_64::{
        __m128i, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32, _mm512_cvtepu8_epi32, _mm512_fmadd_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps, _mm_and_si128, _mm_loadu_si128,
        _mm_set1_epi8, _mm_srli_epi16,
    };
    if !is_q4 {
        let sv = _mm512_set1_ps(f16_bits_to_f32(*scales));
        let mut d = 0usize;
        while d < head_dim {
            let raw = _mm_loadu_si128(data.add(d).cast::<__m128i>());
            let f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw));
            _mm512_storeu_ps(dst.add(d), _mm512_mul_ps(f, sv));
            d += 16;
        }
        return;
    }
    let mask_0f = _mm_set1_epi8(0x0F);
    let blocks = head_dim / KvQ4G32Spec::HEAD_DIM;
    for blk in 0..blocks {
        let bp = data.add(blk * 64);
        let sp = scales.add(blk * 8);
        let dp = dst.add(blk * 128);
        let s = [
            _mm512_set1_ps(f16_bits_to_f32(*sp)),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(1))),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(2))),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(3))),
        ];
        let z = [
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(4))),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(5))),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(6))),
            _mm512_set1_ps(f16_bits_to_f32(*sp.add(7))),
        ];
        for half in 0..2usize {
            let b0 = _mm_loadu_si128(bp.add(half * 16).cast::<__m128i>());
            let b1 = _mm_loadu_si128(bp.add(32 + half * 16).cast::<__m128i>());
            let u0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, mask_0f)));
            let u2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(
                _mm_srli_epi16(b0, 4),
                mask_0f,
            )));
            let u1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, mask_0f)));
            let u3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(
                _mm_srli_epi16(b1, 4),
                mask_0f,
            )));
            let off = half * 16;
            _mm512_storeu_ps(dp.add(off), _mm512_fmadd_ps(u0, s[0], z[0]));
            _mm512_storeu_ps(dp.add(32 + off), _mm512_fmadd_ps(u1, s[1], z[1]));
            _mm512_storeu_ps(dp.add(64 + off), _mm512_fmadd_ps(u2, s[2], z[2]));
            _mm512_storeu_ps(dp.add(96 + off), _mm512_fmadd_ps(u3, s[3], z[3]));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn dot_f32_avx512(a: *const f32, b: *const f32, head_dim: usize) -> f32 {
    use core::arch::x86_64::{
        _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_reduce_add_ps, _mm512_setzero_ps,
    };
    let (mut acc0, mut acc1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let mut d = 0usize;
    while d + 32 <= head_dim {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(d)), _mm512_loadu_ps(b.add(d)), acc0);
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.add(d + 16)),
            _mm512_loadu_ps(b.add(d + 16)),
            acc1,
        );
        d += 32;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn axpy_f32_avx512(dst: *mut f32, v: *const f32, w: f32, head_dim: usize) {
    use core::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_storeu_ps};
    let wv = _mm512_set1_ps(w);
    let mut d = 0usize;
    while d < head_dim {
        let cur = _mm512_loadu_ps(dst.add(d));
        let vv = _mm512_loadu_ps(v.add(d));
        _mm512_storeu_ps(dst.add(d), _mm512_fmadd_ps(vv, wv, cur));
        d += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scale_f32_avx512(dst: *mut f32, alpha: f32, head_dim: usize) {
    use core::arch::x86_64::{_mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps};
    let av = _mm512_set1_ps(alpha);
    let mut d = 0usize;
    while d < head_dim {
        _mm512_storeu_ps(dst.add(d), _mm512_mul_ps(_mm512_loadu_ps(dst.add(d)), av));
        d += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn decode_kv_head_token_avx2(
    is_q4: bool,
    head_dim: usize,
    data: *const u8,
    scales: *const u16,
    dst: *mut f32,
) {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_cvtepu8_epi32, _mm256_fmadd_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm_and_si128, _mm_loadl_epi64,
        _mm_set1_epi8, _mm_srli_epi16,
    };
    if !is_q4 {
        let sv = _mm256_set1_ps(f16_bits_to_f32(*scales));
        let mut d = 0usize;
        while d < head_dim {
            let raw = _mm_loadl_epi64(data.add(d).cast::<__m128i>());
            let f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
            _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(f, sv));
            d += 8;
        }
        return;
    }
    let mask_0f = _mm_set1_epi8(0x0F);
    let blocks = head_dim / KvQ4G32Spec::HEAD_DIM;
    for blk in 0..blocks {
        let bp = data.add(blk * 64);
        let sp = scales.add(blk * 8);
        let dp = dst.add(blk * 128);
        let s = [
            _mm256_set1_ps(f16_bits_to_f32(*sp)),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(1))),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(2))),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(3))),
        ];
        let z = [
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(4))),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(5))),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(6))),
            _mm256_set1_ps(f16_bits_to_f32(*sp.add(7))),
        ];
        for qtr in 0..4usize {
            let b0 = _mm_loadl_epi64(bp.add(qtr * 8).cast::<__m128i>());
            let b1 = _mm_loadl_epi64(bp.add(32 + qtr * 8).cast::<__m128i>());
            let u0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(b0, mask_0f)));
            let u2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
                _mm_srli_epi16(b0, 4),
                mask_0f,
            )));
            let u1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(b1, mask_0f)));
            let u3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(
                _mm_srli_epi16(b1, 4),
                mask_0f,
            )));
            let off = qtr * 8;
            _mm256_storeu_ps(dp.add(off), _mm256_fmadd_ps(u0, s[0], z[0]));
            _mm256_storeu_ps(dp.add(32 + off), _mm256_fmadd_ps(u1, s[1], z[1]));
            _mm256_storeu_ps(dp.add(64 + off), _mm256_fmadd_ps(u2, s[2], z[2]));
            _mm256_storeu_ps(dp.add(96 + off), _mm256_fmadd_ps(u3, s[3], z[3]));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, head_dim: usize) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps,
        _mm_movehl_ps,
    };
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut d = 0usize;
    while d + 16 <= head_dim {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(d)), _mm256_loadu_ps(b.add(d)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.add(d + 8)),
            _mm256_loadu_ps(b.add(d + 8)),
            acc1,
        );
        d += 16;
    }
    let s = _mm256_add_ps(acc0, acc1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let s2 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_f32_avx2(dst: *mut f32, v: *const f32, w: f32, head_dim: usize) {
    use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let wv = _mm256_set1_ps(w);
    let mut d = 0usize;
    while d < head_dim {
        let cur = _mm256_loadu_ps(dst.add(d));
        let vv = _mm256_loadu_ps(v.add(d));
        _mm256_storeu_ps(dst.add(d), _mm256_fmadd_ps(vv, wv, cur));
        d += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scale_f32_avx2(dst: *mut f32, alpha: f32, head_dim: usize) {
    use core::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let av = _mm256_set1_ps(alpha);
    let mut d = 0usize;
    while d < head_dim {
        _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(_mm256_loadu_ps(dst.add(d)), av));
        d += 8;
    }
}

/// Pass 1: single sequential K sweep over `valid` tokens in a page, shared by all `gqa_ratio`
/// query heads.
#[expect(
    clippy::too_many_arguments,
    reason = "register-focused K-page FlashDecoding sweep"
)]
fn score_kv_page(
    isa: CpuMoeIsa,
    q_group: &[f32],
    gqa_ratio: usize,
    scale: f32,
    kv: &PagedKvPagesView<'_>,
    base_slot: usize,
    valid: usize,
    scores: &mut [[f32; KV_FLASH_PAGE_TOKENS]],
    kv_tmp: &mut [f32; KV_FLASH_MAX_HEAD_DIM],
) {
    let head_dim = kv.head_dim;
    let k_is_q4 = kv.kv_quant.k_is_q4();
    let k_d_ht = KvQ4G32Spec::k_data_bytes_per_head_token(kv.kv_quant, head_dim);
    let k_s_ht = KvQ4G32Spec::k_scale_halves_per_head_token(kv.kv_quant, head_dim);

    for slot in 0..valid {
        let ht = base_slot + slot;
        let k_d = &kv.k_data[ht * k_d_ht..(ht + 1) * k_d_ht];
        let k_s = &kv.k_scales[ht * k_s_ht..(ht + 1) * k_s_ht];
        #[cfg(target_arch = "x86_64")]
        match isa {
            CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512 => {
                // SAFETY: `isa` clamped to host support; `head_dim` in `{64,128,256}` and slices validated.
                unsafe {
                    decode_kv_head_token_avx512(
                        k_is_q4,
                        head_dim,
                        k_d.as_ptr(),
                        k_s.as_ptr(),
                        kv_tmp.as_mut_ptr(),
                    );
                    for (r, s_row) in scores.iter_mut().enumerate().take(gqa_ratio) {
                        let dot = dot_f32_avx512(
                            q_group.as_ptr().add(r * head_dim),
                            kv_tmp.as_ptr(),
                            head_dim,
                        );
                        s_row[slot] = dot * scale;
                    }
                }
                continue;
            }
            CpuMoeIsa::Avx2 => {
                // SAFETY: `isa` clamped to host support; `head_dim` in `{64,128,256}` and slices validated.
                unsafe {
                    decode_kv_head_token_avx2(
                        k_is_q4,
                        head_dim,
                        k_d.as_ptr(),
                        k_s.as_ptr(),
                        kv_tmp.as_mut_ptr(),
                    );
                    for (r, s_row) in scores.iter_mut().enumerate().take(gqa_ratio) {
                        let dot = dot_f32_avx2(
                            q_group.as_ptr().add(r * head_dim),
                            kv_tmp.as_ptr(),
                            head_dim,
                        );
                        s_row[slot] = dot * scale;
                    }
                }
                continue;
            }
            CpuMoeIsa::Scalar => {}
        }
        decode_kv_head_token_scalar(k_is_q4, head_dim, k_d, k_s, &mut kv_tmp[..head_dim]);
        for (r, s_row) in scores.iter_mut().enumerate().take(gqa_ratio) {
            let qr = &q_group[r * head_dim..(r + 1) * head_dim];
            let dot: f32 = qr
                .iter()
                .zip(kv_tmp[..head_dim].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            s_row[slot] = dot * scale;
        }
    }
}

/// Page-block Online Softmax update (at most one `o_acc` rescale per 64 tokens).
#[expect(
    clippy::too_many_arguments,
    reason = "page-block online softmax state update"
)]
fn update_page_online_softmax(
    isa: CpuMoeIsa,
    gqa_ratio: usize,
    head_dim: usize,
    valid: usize,
    scores: &[[f32; KV_FLASH_PAGE_TOKENS]],
    probs: &mut [[f32; KV_FLASH_PAGE_TOKENS]],
    m_acc: &mut [f32],
    l_acc: &mut [f32],
    o_group_out: &mut [f32],
) {
    for r in 0..gqa_ratio {
        let p_max = scores[r][..valid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let m_prev = m_acc[r];
        let m_new = m_prev.max(p_max);
        let alpha = if m_prev.is_finite() {
            (m_prev - m_new).exp()
        } else {
            0.0
        };
        if m_prev.is_finite() && m_new > m_prev {
            let o_row = &mut o_group_out[r * head_dim..(r + 1) * head_dim];
            scale_slice(isa, o_row, alpha, head_dim);
        }
        let mut sum_p = 0.0f32;
        for (p_dst, &s) in probs[r][..valid].iter_mut().zip(scores[r][..valid].iter()) {
            let p = (s - m_new).exp();
            *p_dst = p;
            sum_p += p;
        }
        l_acc[r] = l_acc[r] * alpha + sum_p;
        m_acc[r] = m_new;
    }
}

/// Pass 2: single sequential V sweep over `valid` tokens in a page, shared by all `gqa_ratio`
/// query heads.
#[expect(
    clippy::too_many_arguments,
    reason = "register-focused V-page FlashDecoding accumulation"
)]
fn accum_v_page(
    isa: CpuMoeIsa,
    gqa_ratio: usize,
    kv: &PagedKvPagesView<'_>,
    base_slot: usize,
    valid: usize,
    probs: &[[f32; KV_FLASH_PAGE_TOKENS]],
    o_group_out: &mut [f32],
    kv_tmp: &mut [f32; KV_FLASH_MAX_HEAD_DIM],
) {
    let head_dim = kv.head_dim;
    let v_is_q4 = kv.kv_quant.v_is_q4();
    let v_d_ht = KvQ4G32Spec::v_data_bytes_per_head_token(kv.kv_quant, head_dim);
    let v_s_ht = KvQ4G32Spec::v_scale_halves_per_head_token(kv.kv_quant, head_dim);

    for slot in 0..valid {
        let ht = base_slot + slot;
        let v_d = &kv.v_data[ht * v_d_ht..(ht + 1) * v_d_ht];
        let v_s = &kv.v_scales[ht * v_s_ht..(ht + 1) * v_s_ht];
        #[cfg(target_arch = "x86_64")]
        match isa {
            CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512 => {
                // SAFETY: `isa` clamped to host support; `head_dim` and slices validated.
                unsafe {
                    decode_kv_head_token_avx512(
                        v_is_q4,
                        head_dim,
                        v_d.as_ptr(),
                        v_s.as_ptr(),
                        kv_tmp.as_mut_ptr(),
                    );
                    for (r, p_row) in probs.iter().enumerate().take(gqa_ratio) {
                        axpy_f32_avx512(
                            o_group_out.as_mut_ptr().add(r * head_dim),
                            kv_tmp.as_ptr(),
                            p_row[slot],
                            head_dim,
                        );
                    }
                }
                continue;
            }
            CpuMoeIsa::Avx2 => {
                // SAFETY: `isa` clamped to host support; `head_dim` and slices validated.
                unsafe {
                    decode_kv_head_token_avx2(
                        v_is_q4,
                        head_dim,
                        v_d.as_ptr(),
                        v_s.as_ptr(),
                        kv_tmp.as_mut_ptr(),
                    );
                    for (r, p_row) in probs.iter().enumerate().take(gqa_ratio) {
                        axpy_f32_avx2(
                            o_group_out.as_mut_ptr().add(r * head_dim),
                            kv_tmp.as_ptr(),
                            p_row[slot],
                            head_dim,
                        );
                    }
                }
                continue;
            }
            CpuMoeIsa::Scalar => {}
        }
        decode_kv_head_token_scalar(v_is_q4, head_dim, v_d, v_s, &mut kv_tmp[..head_dim]);
        for (r, p_row) in probs.iter().enumerate().take(gqa_ratio) {
            let p = p_row[slot];
            let o_row = &mut o_group_out[r * head_dim..(r + 1) * head_dim];
            for (dst, &v) in o_row.iter_mut().zip(kv_tmp[..head_dim].iter()) {
                *dst = v.mul_add(p, *dst);
            }
        }
    }
}

/// Evaluates one contiguous slice of `selected_pages` for a single KV head group (`gqa_ratio`
/// query heads) using 64-token page-block Online Softmax, reading each cold K/V byte from DRAM
/// exactly once across all shared GQA query heads.
#[expect(
    clippy::too_many_arguments,
    reason = "register-focused FlashDecoding page-block loop"
)]
fn run_kv_head_pages(
    isa: CpuMoeIsa,
    q_group: &[f32],
    gqa_ratio: usize,
    scale: f32,
    kv: &PagedKvPagesView<'_>,
    kv_head: usize,
    pages: &[KvPageSelection],
    o_group_out: &mut [f32],
    lse_group_out: &mut [f32],
) {
    let head_dim = kv.head_dim;
    let mut m_acc = vec![f32::NEG_INFINITY; gqa_ratio];
    let mut l_acc = vec![0.0f32; gqa_ratio];
    o_group_out.fill(0.0);

    let mut scores = vec![[0.0f32; KV_FLASH_PAGE_TOKENS]; gqa_ratio];
    let mut probs = vec![[0.0f32; KV_FLASH_PAGE_TOKENS]; gqa_ratio];
    let mut kv_tmp = [0.0f32; KV_FLASH_MAX_HEAD_DIM];

    for sel in pages {
        let valid = sel.valid_tokens;
        if valid == 0 {
            continue;
        }
        let base_slot = kv.head_token_index(sel.page_id, kv_head, 0);
        score_kv_page(
            isa,
            q_group,
            gqa_ratio,
            scale,
            kv,
            base_slot,
            valid,
            &mut scores,
            &mut kv_tmp,
        );
        update_page_online_softmax(
            isa,
            gqa_ratio,
            head_dim,
            valid,
            &scores,
            &mut probs,
            &mut m_acc,
            &mut l_acc,
            o_group_out,
        );
        accum_v_page(
            isa,
            gqa_ratio,
            kv,
            base_slot,
            valid,
            &probs,
            o_group_out,
            &mut kv_tmp,
        );
    }

    for r in 0..gqa_ratio {
        let l = l_acc[r];
        let o_row = &mut o_group_out[r * head_dim..(r + 1) * head_dim];
        if l > 0.0 && l.is_finite() {
            scale_slice(isa, o_row, 1.0 / l, head_dim);
            lse_group_out[r] = m_acc[r] + l.ln();
        } else {
            o_row.fill(0.0);
            lse_group_out[r] = f32::NEG_INFINITY;
        }
    }
}

#[inline]
fn scale_slice(isa: CpuMoeIsa, dst: &mut [f32], alpha: f32, head_dim: usize) {
    #[cfg(target_arch = "x86_64")]
    match isa {
        CpuMoeIsa::Avx512Bf16 | CpuMoeIsa::Avx512 => {
            // SAFETY: `isa` clamped to host support and `dst.len() >= head_dim`.
            unsafe { scale_f32_avx512(dst.as_mut_ptr(), alpha, head_dim) };
            return;
        }
        CpuMoeIsa::Avx2 => {
            // SAFETY: `isa` clamped to host support and `dst.len() >= head_dim`.
            unsafe { scale_f32_avx2(dst.as_mut_ptr(), alpha, head_dim) };
            return;
        }
        CpuMoeIsa::Scalar => {}
    }
    let _ = isa;
    for v in &mut dst[..head_dim] {
        *v *= alpha;
    }
}

fn validate_flash_decode_args(
    q_f32: &[f32],
    num_q_heads: usize,
    scale: f32,
    kv: &PagedKvPagesView<'_>,
    selected_pages: &[KvPageSelection],
    o_out_len: usize,
    lse_out_len: usize,
) -> Result<usize, CpuMoeError> {
    kv.validate()?;
    if num_q_heads == 0 || !num_q_heads.is_multiple_of(kv.num_kv_heads) {
        return Err(CpuMoeError::InvalidShape(
            "num_q_heads must be a positive multiple of num_kv_heads",
        ));
    }
    if !scale.is_finite() {
        return Err(CpuMoeError::InvalidArgument(
            "attention scale must be finite",
        ));
    }
    let q_elems = num_q_heads
        .checked_mul(kv.head_dim)
        .ok_or(CpuMoeError::InvalidArgument(
            "num_q_heads * head_dim overflow",
        ))?;
    if q_f32.len() < q_elems {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "q_f32",
            expected: q_elems,
            actual: q_f32.len(),
        });
    }
    if o_out_len < q_elems {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "o_out",
            expected: q_elems,
            actual: o_out_len,
        });
    }
    if lse_out_len < num_q_heads {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "lse_out",
            expected: num_q_heads,
            actual: lse_out_len,
        });
    }
    for sel in selected_pages {
        if sel.valid_tokens > KV_FLASH_PAGE_TOKENS {
            return Err(CpuMoeError::InvalidArgument(
                "KvPageSelection::valid_tokens exceeds 64",
            ));
        }
        if sel.valid_tokens > 0 && sel.page_id >= kv.num_pages {
            return Err(CpuMoeError::InvalidArgument(
                "KvPageSelection::page_id out of bounds",
            ));
        }
    }
    Ok(q_elems)
}

/// Runs split-KV parallel Online Softmax FlashDecoding over `selected_pages` on `pool`,
/// writing normalized partial outputs into `o_out[num_q_heads * head_dim]` and natural
/// log-sum-exp into `lse_out[num_q_heads]`.
#[expect(
    clippy::too_many_arguments,
    reason = "zero-allocation split-KV FlashDecoding entrypoint"
)]
pub(crate) fn eval_cold_kv_flash_decode_core(
    pool: &mut SpinPool,
    isa: CpuMoeIsa,
    q_f32: &[f32],
    num_q_heads: usize,
    scale: f32,
    kv: &PagedKvPagesView<'_>,
    selected_pages: &[KvPageSelection],
    o_out: &mut [f32],
    lse_out: &mut [f32],
) -> Result<(), CpuMoeError> {
    let q_elems = validate_flash_decode_args(
        q_f32,
        num_q_heads,
        scale,
        kv,
        selected_pages,
        o_out.len(),
        lse_out.len(),
    )?;

    if selected_pages.is_empty() || selected_pages.iter().all(|s| s.valid_tokens == 0) {
        o_out[..q_elems].fill(0.0);
        lse_out[..num_q_heads].fill(f32::NEG_INFINITY);
        return Ok(());
    }

    let _guard = InferenceActiveGuard::acquire();
    let isa = isa.clamp_to_supported();
    let gqa_ratio = num_q_heads / kv.num_kv_heads;
    let nt = pool.num_threads();
    let active_nt = nt.min(selected_pages.len()).max(1);

    if active_nt == 1 {
        for kv_h in 0..kv.num_kv_heads {
            let q0 = kv_h * gqa_ratio;
            run_kv_head_pages(
                isa,
                &q_f32[q0 * kv.head_dim..(q0 + gqa_ratio) * kv.head_dim],
                gqa_ratio,
                scale,
                kv,
                kv_h,
                selected_pages,
                &mut o_out[q0 * kv.head_dim..(q0 + gqa_ratio) * kv.head_dim],
                &mut lse_out[q0..q0 + gqa_ratio],
            );
        }
        return Ok(());
    }

    let mut tls_o = vec![0.0f32; active_nt * q_elems];
    let mut tls_lse = vec![f32::NEG_INFINITY; active_nt * num_q_heads];
    let tls_o_ptr = SyncMutPtr::new(tls_o.as_mut_ptr());
    let tls_lse_ptr = SyncMutPtr::new(tls_lse.as_mut_ptr());

    pool.run(|tid, _| {
        if tid >= active_nt {
            return;
        }
        let p_start = (selected_pages.len() * tid) / active_nt;
        let p_end = (selected_pages.len() * (tid + 1)) / active_nt;
        // SAFETY: Each `tid < active_nt` owns disjoint `[tid * q_elems .. (tid + 1) * q_elems]`
        // and `[tid * num_q_heads .. (tid + 1) * num_q_heads]` output slices.
        let my_o =
            unsafe { std::slice::from_raw_parts_mut(tls_o_ptr.ptr().add(tid * q_elems), q_elems) };
        // SAFETY: Disjoint per-thread LSE slice for `tid`.
        let my_lse = unsafe {
            std::slice::from_raw_parts_mut(tls_lse_ptr.ptr().add(tid * num_q_heads), num_q_heads)
        };
        for kv_h in 0..kv.num_kv_heads {
            let q0 = kv_h * gqa_ratio;
            run_kv_head_pages(
                isa,
                &q_f32[q0 * kv.head_dim..(q0 + gqa_ratio) * kv.head_dim],
                gqa_ratio,
                scale,
                kv,
                kv_h,
                &selected_pages[p_start..p_end],
                &mut my_o[q0 * kv.head_dim..(q0 + gqa_ratio) * kv.head_dim],
                &mut my_lse[q0..q0 + gqa_ratio],
            );
        }
    });

    o_out[..q_elems].copy_from_slice(&tls_o[..q_elems]);
    lse_out[..num_q_heads].copy_from_slice(&tls_lse[..num_q_heads]);
    for t in 1..active_nt {
        merge_flash_lse_inplace(
            &mut o_out[..q_elems],
            &mut lse_out[..num_q_heads],
            &tls_o[t * q_elems..(t + 1) * q_elems],
            &tls_lse[t * num_q_heads..(t + 1) * num_q_heads],
            kv.head_dim,
        );
    }
    Ok(())
}

/// Quantizes a single `[head_dim]` FP32 K or V vector into canonical `KV_Q8_0` (`i8` + 1 FP16 scale)
/// or planar `KV_Q4_G32` (`64 B` + 8 FP16 `(scale, zero)` per 128-dim block), matching
/// `src/kernels/esimd_kv_quant_detail.hpp`.
pub fn quantize_kv_head_token(
    is_q4: bool,
    src: &[f32],
    data_dst: &mut [u8],
    scale_dst: &mut [u16],
) -> Result<(), CpuMoeError> {
    use xedeek_core::quant::f32_to_f16_bits;
    let d = src.len();
    if !matches!(d, 64 | 128 | 256) || (is_q4 && d == 64) {
        return Err(CpuMoeError::InvalidShape(
            "quantize_kv_head_token supports d=64/128/256 (Q8) or d=128/256 (Q4)",
        ));
    }
    if !is_q4 {
        if data_dst.len() < d || scale_dst.is_empty() {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "q8 kv slot",
                expected: d,
                actual: data_dst.len().min(scale_dst.len() * d),
            });
        }
        let amax = src.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let s_h = f32_to_f16_bits(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let s_f = f16_bits_to_f32(s_h);
        let inv = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
        scale_dst[0] = s_h;
        for i in 0..d {
            let q = ((src[i] * inv).round_ties_even() as i32).clamp(-127, 127);
            data_dst[i] = (q as i8) as u8;
        }
        return Ok(());
    }
    let blocks = d / 128;
    if data_dst.len() < blocks * 64 || scale_dst.len() < blocks * 8 {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "q4 kv slot",
            expected: blocks * 64,
            actual: data_dst.len(),
        });
    }
    for blk in 0..blocks {
        let mut u = [[0u8; 32]; 4];
        for (g, ug) in u.iter_mut().enumerate() {
            let grp = &src[blk * 128 + g * 32..blk * 128 + (g + 1) * 32];
            let mn = grp.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z_h = f32_to_f16_bits(mn);
            let z_f = f16_bits_to_f32(z_h);
            let range = mx - z_f;
            let s_h = f32_to_f16_bits(if range > 0.0 { range / 15.0 } else { 0.0 });
            let s_f = f16_bits_to_f32(s_h);
            let inv = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
            scale_dst[blk * 8 + g] = s_h;
            scale_dst[blk * 8 + 4 + g] = z_h;
            for i in 0..32 {
                ug[i] = (((grp[i] - z_f) * inv).round_ties_even() as i32).clamp(0, 15) as u8;
            }
        }
        let bd = &mut data_dst[blk * 64..(blk + 1) * 64];
        for i in 0..32 {
            bd[i] = u[0][i] | (u[2][i] << 4);
            bd[32 + i] = u[1][i] | (u[3][i] << 4);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_flash_lse_handles_empty_neg_inf_and_finite_exact_merge() {
        let mut o_out = [0.0f32; 4];
        let mut lse_out = [0.0f32; 2];

        // Head 0: both finite (equal weight -> exact average, lse + ln(2));
        // Head 1: branch A empty (-inf), branch B finite -> exact copy of B.
        merge_flash_lse(
            &[2.0, 4.0, 99.0, 99.0],
            &[3.0, f32::NEG_INFINITY],
            &[6.0, 8.0, 1.5, -2.5],
            &[3.0, 1.25],
            2,
            &mut o_out,
            &mut lse_out,
        )
        .unwrap();
        assert!((o_out[0] - 4.0).abs() < 1e-6);
        assert!((o_out[1] - 6.0).abs() < 1e-6);
        assert!((lse_out[0] - (3.0 + 2.0f32.ln())).abs() < 1e-6);
        assert_eq!(&o_out[2..4], &[1.5, -2.5]);
        assert_eq!(lse_out[1], 1.25);

        // Both empty -> zero output + -inf LSE.
        merge_flash_lse(
            &[1.0, 2.0],
            &[f32::NEG_INFINITY],
            &[3.0, 4.0],
            &[f32::NEG_INFINITY],
            2,
            &mut o_out[..2],
            &mut lse_out[..1],
        )
        .unwrap();
        assert_eq!(&o_out[..2], &[0.0, 0.0]);
        assert!(lse_out[0].is_infinite() && lse_out[0].is_sign_negative());
    }
}
