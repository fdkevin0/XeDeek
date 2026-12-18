#pragma once

#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::esimd_quant {

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Semantic LSC property aliases referencing `esimd_lsc_props.hpp`.
// ---------------------------------------------------------------------------

inline constexpr auto kWeightProps = esimd_lsc::kLoadStream64;
inline constexpr auto kWeightUncachedProps = esimd_lsc::kLoadUncached64;
inline constexpr auto kWeightCachedProps = esimd_lsc::kLoadCached64;
inline constexpr auto kScaleProps = esimd_lsc::kLoadStream32;
inline constexpr auto kActProps = esimd_lsc::kLoadCached32;
inline constexpr auto kStoreProps = esimd_lsc::kStoreWb32;
inline constexpr auto kStoreStreamingProps = esimd_lsc::kStoreStream32;
inline constexpr auto kMetaProps = esimd_lsc::kLoadCached4;
inline constexpr auto kLogitStoreProps = esimd_lsc::kStoreWb4;

// ---------------------------------------------------------------------------
// W4A16_G128 & Q8_0 VNNI-2 FP16 unpack helpers for Alchemist XMX DPAS.
// Uses 1-shift (>>8) + dual FP16 magic exponents (0x6400/-1032, 0x5400/-72)
// with full SIMD16 adds & interleaves (0-ULP exact).
// ---------------------------------------------------------------------------

// Unpack 1 k_sub (16 uint32_t = 8 K x 16 N) of W4A16_G128 (optionally scaled by FP16 scale_h)
// into 4 VNNI-2 depths for B0 (N 0..7, 32 u32) and B1 (N 8..15, 32 u32).
template <bool kScaled>
SYCL_ESIMD_FUNCTION inline void unpack_w4_ksub_vnni(esimd::simd<uint32_t, 16> p32,
                                                    const esimd::simd<sycl::half, 16>& kBias0,
                                                    const esimd::simd<sycl::half, 16>& scale_h,
                                                    esimd::simd<uint32_t, 32>& B0_half,
                                                    esimd::simd<uint32_t, 32>& B1_half) {
  esimd::simd<uint16_t, 32> p16 = p32.bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
  esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);

#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
    esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
    const int d0 = k2 * 2;
#pragma unroll
    for (int byte = 0; byte < 2; ++byte) {
      const esimd::simd<uint16_t, 16> s = (byte == 0) ? src : esimd::simd<uint16_t, 16>(src >> 8);
      esimd::simd<uint16_t, 16> b0 = (s & uint16_t(0x000Fu)) | uint16_t(0x6400u);
      esimd::simd<uint16_t, 16> b1 = (s & uint16_t(0x00F0u)) | uint16_t(0x5400u);
      esimd::simd<sycl::half, 16> h0 = b0.bit_cast_view<sycl::half>() + kBias0;
      esimd::simd<sycl::half, 16> h1 = b1.bit_cast_view<sycl::half>() + sycl::half(-72.0f);
      if constexpr (kScaled) {
        h0 *= scale_h;
        h1 *= scale_h;
      }
      esimd::simd<sycl::half, 32> pair;
      pair.select<16, 2>(0) = h0;
      pair.select<16, 2>(1) = h1;
      auto p_u32 = pair.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
      B1_half.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
    }
  }
}

// Unpack 16 K-elements x 16 N-columns (32 uint32_t = 2 k_subs) of W4A16_G128
// into VNNI-2 FP16 B0 (N 0..7) and B1 (N 8..15) for DPAS.
template <bool kScaled>
SYCL_ESIMD_FUNCTION inline void unpack_w4_k16_vnni_impl(esimd::simd<uint32_t, 32> w32,
                                                        const esimd::simd<sycl::half, 16>& kBias0,
                                                        const esimd::simd<sycl::half, 16>& scale_h,
                                                        esimd::simd<sycl::half, 128>& B0,
                                                        esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    esimd::simd<uint32_t, 32> b0_h, b1_h;
    unpack_w4_ksub_vnni<kScaled>(w32.select<16, 1>(half_sub * 16), kBias0, scale_h, b0_h, b1_h);
    B0_u32.select<32, 1>(half_sub * 32) = b0_h;
    B1_u32.select<32, 1>(half_sub * 32) = b1_h;
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

SYCL_ESIMD_FUNCTION inline void unpack_w4_k16_to_vnni(esimd::simd<uint32_t, 32> w32,
                                                      const esimd::simd<sycl::half, 16>& kBias0,
                                                      esimd::simd<sycl::half, 128>& B0,
                                                      esimd::simd<sycl::half, 128>& B1) {
  const esimd::simd<sycl::half, 16> unused_sc = sycl::half(1.0f);
  unpack_w4_k16_vnni_impl<false>(w32, kBias0, unused_sc, B0, B1);
}

SYCL_ESIMD_FUNCTION inline void unpack_w4_k16_scaled_to_vnni(
    esimd::simd<uint32_t, 32> w32, const esimd::simd<sycl::half, 16>& kBias0,
    const esimd::simd<sycl::half, 16>& scale_h, esimd::simd<sycl::half, 128>& B0,
    esimd::simd<sycl::half, 128>& B1) {
  unpack_w4_k16_vnni_impl<true>(w32, kBias0, scale_h, B0, B1);
}

SYCL_ESIMD_FUNCTION inline void unpack_w4_ksub_scaled_vnni(
    esimd::simd<uint32_t, 16> p32, const esimd::simd<sycl::half, 16>& kBias0,
    const esimd::simd<sycl::half, 16>& scale_h, esimd::simd<uint32_t, 32>& B0_half,
    esimd::simd<uint32_t, 32>& B1_half) {
  unpack_w4_ksub_vnni<true>(p32, kBias0, scale_h, B0_half, B1_half);
}

// Unpack 2 Q8_0_G128 k_subs (32 uint32_t = 8 K x 16 N) scaled by FP16 scale_h into
// 4 VNNI-2 depths for B0 (N 0..7, 32 u32 = 128B) and B1 (N 8..15, 32 u32 = 128B)
// for SLM XMX DPAS prefill. Uses unit-stride sign-extending shifts matching Q8 GEMV.
SYCL_ESIMD_FUNCTION inline void unpack_q8_ksub_scaled_vnni(
    esimd::simd<uint32_t, 32> p32, const esimd::simd<sycl::half, 16>& scale_h,
    esimd::simd<uint32_t, 32>& B0_half, esimd::simd<uint32_t, 32>& B1_half) {
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    esimd::simd<int32_t, 16> p = p32.select<16, 1>(sub * 16).bit_cast_view<int32_t>();
    const int d0 = sub * 2;
    const int d1 = d0 + 1;

    {
      esimd::simd<sycl::half, 16> h0 = esimd::simd<sycl::half, 16>((p << 24) >> 24) * scale_h;
      esimd::simd<sycl::half, 16> h1 = esimd::simd<sycl::half, 16>((p << 16) >> 24) * scale_h;
      esimd::simd<sycl::half, 32> pair0;
      pair0.select<16, 2>(0) = h0;
      pair0.select<16, 2>(1) = h1;
      auto p0_u32 = pair0.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
      B1_half.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
    }
    {
      esimd::simd<sycl::half, 16> h2 = esimd::simd<sycl::half, 16>((p << 8) >> 24) * scale_h;
      esimd::simd<sycl::half, 16> h3 = esimd::simd<sycl::half, 16>(p >> 24) * scale_h;
      esimd::simd<sycl::half, 32> pair1;
      pair1.select<16, 2>(0) = h2;
      pair1.select<16, 2>(1) = h3;
      auto p1_u32 = pair1.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
      B1_half.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
    }
  }
}

// Unpack 16 K-elements x 16 N-columns (64 uint32_t = 256 int8_t) of Q8_0
// into VNNI-2 FP16 B0 (N 0..7) and B1 (N 8..15) for DPAS.
SYCL_ESIMD_FUNCTION inline void unpack_q8_k16_to_vnni(esimd::simd<uint32_t, 64> w64,
                                                      esimd::simd<sycl::half, 128>& B0,
                                                      esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32;
  esimd::simd<uint32_t, 64> B1_u32;

#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    auto pb = w64.select<16, 1>(sub * 16).bit_cast_view<int8_t>();
    const int d0 = sub * 2;
    const int d1 = d0 + 1;
    {
      esimd::simd<sycl::half, 32> pair0;
      pair0.select<16, 2>(0) = esimd::simd<sycl::half, 16>(pb.select<16, 4>(0));
      pair0.select<16, 2>(1) = esimd::simd<sycl::half, 16>(pb.select<16, 4>(1));
      auto p0_u32 = pair0.bit_cast_view<uint32_t>();
      B0_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
      B1_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
    }
    {
      esimd::simd<sycl::half, 32> pair1;
      pair1.select<16, 2>(0) = esimd::simd<sycl::half, 16>(pb.select<16, 4>(2));
      pair1.select<16, 2>(1) = esimd::simd<sycl::half, 16>(pb.select<16, 4>(3));
      auto p1_u32 = pair1.bit_cast_view<uint32_t>();
      B0_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
      B1_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
    }
  }

  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

// Single-accumulator dual-row W4A16_G128 FP32 magic unpack shared across
// fused router+shared_gu M=2 and standalone fused gate+up+SiLU M=2 (0-ULP parity).
SYCL_ESIMD_FUNCTION inline void w4a16_accum_m2_fused(esimd::simd<uint32_t, 64>& w64,
                                                     const esimd::simd<float, 32>& x0_f,
                                                     const esimd::simd<float, 32>& x1_f,
                                                     esimd::simd<float, 16>& a0,
                                                     esimd::simd<float, 16>& a1) {
  auto step = [&](const esimd::simd<uint32_t, 16>& p, const esimd::simd<uint32_t, 16>& p_hi,
                  uint32_t mask, uint32_t exp_bits, float bias, int base, int i0,
                  int i1) SYCL_ESIMD_FUNCTION {
    esimd::simd<uint32_t, 16> b0 = (p & mask) | exp_bits;
    esimd::simd<uint32_t, 16> b1 = (p_hi & mask) | exp_bits;
    const esimd::simd<float, 16> f0 = b0.bit_cast_view<float>() - bias;
    const esimd::simd<float, 16> f1 = b1.bit_cast_view<float>() - bias;
    a0 += f0 * static_cast<float>(x0_f[base + i0]) + f1 * static_cast<float>(x0_f[base + i1]);
    a1 += f0 * static_cast<float>(x1_f[base + i0]) + f1 * static_cast<float>(x1_f[base + i1]);
  };
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const esimd::simd<uint32_t, 16> p = w64.select<16, 1>(sub * 16);
    const esimd::simd<uint32_t, 16> p_hi = p >> 16;
    const int base = sub * 8;
    step(p, p_hi, 0x0000000Fu, 0x4B000000u, 8388616.0f, base, 0, 4);
    step(p, p_hi, 0x000000F0u, 0x49000000u, 524296.0f, base, 1, 5);
    step(p, p_hi, 0x00000F00u, 0x47000000u, 32776.0f, base, 2, 6);
    step(p, p_hi, 0x0000F000u, 0x45000000u, 2056.0f, base, 3, 7);
  }
}

// ---------------------------------------------------------------------------
// Shared GM-Swizzled Double-Buffered 128x128 SLM XMX DPAS Prefill Skeleton
// (shared by W4A16_G128 in esimd_w4a16_gemv.cpp & Q8_G128 in sycl_embed_sample.cpp)
// ---------------------------------------------------------------------------

struct W4PrefillSlmTrait {
  static constexpr size_t kU32PerGroup = 256u;
  static constexpr size_t kSubU32 = 16u;
  static constexpr size_t kStepU32 = 64u;
  using PackVec = esimd::simd<uint32_t, 16>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 16>(ptr, kWeightProps);
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p, const esimd::simd<sycl::half, 16>& sc_h,
                                       esimd::simd<uint32_t, 32>& b0_h,
                                       esimd::simd<uint32_t, 32>& b1_h) {
    const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
    unpack_w4_ksub_scaled_vnni(p, kBias, sc_h, b0_h, b1_h);
  }
};

struct Q8PrefillSlmTrait {
  static constexpr size_t kU32PerGroup = 512u;
  static constexpr size_t kSubU32 = 32u;
  static constexpr size_t kStepU32 = 128u;
  using PackVec = esimd::simd<uint32_t, 32>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 32>(ptr, kWeightProps);
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p, const esimd::simd<sycl::half, 16>& sc_h,
                                       esimd::simd<uint32_t, 32>& b0_h,
                                       esimd::simd<uint32_t, 32>& b1_h) {
    unpack_q8_ksub_scaled_vnni(p, sc_h, b0_h, b1_h);
  }
};

template <typename Trait, typename EmitRowFn>
ESIMD_INLINE void dpas_prefill_slm_128x128_kernel(sycl::nd_item<1> item, int num_m_wgs,
                                                  int num_n_wgs, int num_n_tiles, int m, int k_dim,
                                                  int num_k_groups, int total_chunks,
                                                  const sycl::half* x, const uint32_t* qweight,
                                                  const sycl::half* scales, EmitRowFn&& emit_row) {
  namespace xmx = sycl::ext::intel::esimd::xmx;
  constexpr int kTileN = 16, kBM = 128, kBNTiles = 8, kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kStageBytes = kASlmBytes + kBNTiles * 16u * 32u * sizeof(sycl::half);
  esimd::slm_init<2u * kStageBytes>();

  const int group_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int strip_wgs = kGM * num_n_wgs;
  const int strip_idx = group_id / strip_wgs;
  const int m_strip_base = strip_idx * kGM;
  const int rem_m = num_m_wgs - m_strip_base;
  const int gm_eff = (rem_m < kGM) ? rem_m : kGM;
  const int in_strip = group_id - strip_idx * strip_wgs;
  const int wg_n = in_strip / gm_eff;
  const int wg_m = m_strip_base + (in_strip - wg_n * gm_eff);

  const int tm = lid >> 3, tn = lid & 7;
  const int u_nt = lid >> 2, u_sub = lid & 3;
  const int u_ks = u_sub >> 1, u_hd = u_sub & 1;

  const int m_wg_base = wg_m * kBM;
  const int nt_wg_base = wg_n * kBNTiles;
  const int my_nt = nt_wg_base + tn;
  const int unpack_nt = nt_wg_base + u_nt;
  const int safe_u_nt = (unpack_nt < num_n_tiles) ? unpack_nt : (num_n_tiles - 1);
  const int a_row0 = m_wg_base + lid * 4;
  size_t r_off[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r_off[i] =
        static_cast<size_t>((a_row0 + i < m) ? (a_row0 + i) : (m - 1)) * static_cast<size_t>(k_dim);
  }

  esimd::simd<float, 64> c[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    c[i][0] = 0.0f;
    c[i][1] = 0.0f;
  }

  const size_t u_w_base =
      static_cast<size_t>(safe_u_nt) * num_k_groups * Trait::kU32PerGroup + u_sub * Trait::kSubU32;
  const size_t u_s_base = static_cast<size_t>(safe_u_nt) * num_k_groups * kTileN;
  const uint32_t u_b0_rel =
      kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 0) * 256 + u_hd * 128);
  const uint32_t u_b1_rel = u_b0_rel + 256u;
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

  auto load_x4 = [&](uint32_t k_off, esimd::simd<sycl::half, 32>(&xr)[4]) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xr[i] = esimd::block_load<sycl::half, 32>(x + r_off[i] + k_off, kActProps);
    }
  };
  auto store_stage_slm = [&](uint32_t stage_off, esimd::simd<sycl::half, 32>(&xr)[4],
                             typename Trait::PackVec p,
                             const esimd::simd<sycl::half, 16>& sc_h) SYCL_ESIMD_FUNCTION {
    esimd::simd<uint32_t, 32> b0_h, b1_h;
    Trait::unpack_vnni(p, sc_h, b0_h, b1_h);
    esimd::slm_block_store<uint32_t, 32>(stage_off + u_b0_rel, b0_h);
    esimd::slm_block_store<uint32_t, 32>(stage_off + u_b1_rel, b1_h);
    esimd::simd<sycl::half, 64> a_ks0, a_ks1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      a_ks0.select<16, 1>(i * 16) = xr[i].select<16, 1>(0);
      a_ks1.select<16, 1>(i * 16) = xr[i].select<16, 1>(16);
    }
    esimd::slm_block_store<sycl::half, 64>(stage_off + a_slm_rel, a_ks0);
    esimd::slm_block_store<sycl::half, 64>(stage_off + 4096u + a_slm_rel, a_ks1);
  };
  auto compute_stage_dpas = [&](uint32_t stage_off) SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t b_base = stage_off + kASlmBytes + static_cast<uint32_t>((tn * 2 + ks) * 512);
      const auto B0 = esimd::slm_block_load<sycl::half, 128>(b_base);
      const auto B1 = esimd::slm_block_load<sycl::half, 128>(b_base + 256u);
      const uint32_t a_base = stage_off + static_cast<uint32_t>(ks * 128 + tm * 32) * 32u;
      auto A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 0u);
      auto A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 256u);
      c[0][0] = xmx::dpas<8, 8, float>(c[0][0], B0, A0);
      c[0][1] = xmx::dpas<8, 8, float>(c[0][1], B1, A0);
      A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 512u);
      c[1][0] = xmx::dpas<8, 8, float>(c[1][0], B0, A1);
      c[1][1] = xmx::dpas<8, 8, float>(c[1][1], B1, A1);
      A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 768u);
      c[2][0] = xmx::dpas<8, 8, float>(c[2][0], B0, A0);
      c[2][1] = xmx::dpas<8, 8, float>(c[2][1], B1, A0);
      c[3][0] = xmx::dpas<8, 8, float>(c[3][0], B0, A1);
      c[3][1] = xmx::dpas<8, 8, float>(c[3][1], B1, A1);
    }
  };

  {
    const auto s0 = esimd::block_load<sycl::half, 16>(scales + u_s_base, kActProps);
    const auto p0 = Trait::load_pack(qweight + u_w_base);
    esimd::simd<sycl::half, 32> xr[4];
    load_x4(0u, xr);
    store_stage_slm(0u, xr, p0, s0);
  }
  esimd::barrier();

#pragma nounroll
  for (int step = 0; step < total_chunks - 1; ++step) {
    const uint32_t nxt_step = static_cast<uint32_t>(step + 1);
    const auto nxt_p =
        Trait::load_pack(qweight + u_w_base + static_cast<size_t>(nxt_step) * Trait::kStepU32);
    const auto nxt_scale = esimd::block_load<sycl::half, 16>(
        scales + u_s_base + static_cast<size_t>(nxt_step >> 2) * kTileN, kActProps);
    esimd::simd<sycl::half, 32> xr[4];
    load_x4(nxt_step * 32u, xr);
    compute_stage_dpas(static_cast<uint32_t>(step & 1) * kStageBytes);
    store_stage_slm((nxt_step & 1u) * kStageBytes, xr, nxt_p, nxt_scale);
    esimd::barrier();
  }
  compute_stage_dpas(static_cast<uint32_t>((total_chunks - 1) & 1) * kStageBytes);

  if (my_nt < num_n_tiles) {
    const int row_base = m_wg_base + tm * 32;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      const int r0 = row_base + blk * 8;
      if (r0 >= m) continue;
      const int valid = ((m - r0) < 8) ? (m - r0) : 8;
      for (int r = 0; r < valid; ++r) {
        esimd::simd<float, 16> sum;
        sum.select<8, 1>(0) = c[blk][0].select<8, 1>(r * 8);
        sum.select<8, 1>(8) = c[blk][1].select<8, 1>(r * 8);
        emit_row(r0 + r, my_nt, sum);
      }
    }
  }
}

}  // namespace xedeek::esimd_quant
