#pragma once

#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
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

// ---------------------------------------------------------------------------
// W4A16_G32_ASYM (unsigned INT4 u in 0..15, w = u * d + m) FP32 & VNNI-2 helpers.
// ---------------------------------------------------------------------------

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> u32_unib_mask_to_f32(
    const esimd::simd<uint32_t, 16>& w, uint32_t mask, uint32_t exp_bits, float bias) {
  esimd::simd<uint32_t, 16> b = (w & mask) | exp_bits;
  return b.bit_cast_view<float>() - bias;
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> w4_g32_asym_unscaled_dot16(
    esimd::simd<uint32_t, 64> w64, const esimd::simd<float, 32>& x_f) {
  esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const esimd::simd<uint32_t, 16> p = w64.select<16, 1>(sub * 16);
    const esimd::simd<uint32_t, 16> p_hi = p >> 16;
    const int xb = sub * 8;
    acc0 += u32_unib_mask_to_f32(p, 0x0000000Fu, 0x4B000000u, 8388608.0f) *
            static_cast<float>(x_f[xb + 0]);
    acc1 += u32_unib_mask_to_f32(p_hi, 0x0000000Fu, 0x4B000000u, 8388608.0f) *
            static_cast<float>(x_f[xb + 4]);
    acc0 += u32_unib_mask_to_f32(p, 0x000000F0u, 0x49000000u, 524288.0f) *
            static_cast<float>(x_f[xb + 1]);
    acc1 += u32_unib_mask_to_f32(p_hi, 0x000000F0u, 0x49000000u, 524288.0f) *
            static_cast<float>(x_f[xb + 5]);
    acc0 += u32_unib_mask_to_f32(p, 0x00000F00u, 0x47000000u, 32768.0f) *
            static_cast<float>(x_f[xb + 2]);
    acc1 += u32_unib_mask_to_f32(p_hi, 0x00000F00u, 0x47000000u, 32768.0f) *
            static_cast<float>(x_f[xb + 6]);
    acc0 += u32_unib_mask_to_f32(p, 0x0000F000u, 0x45000000u, 2048.0f) *
            static_cast<float>(x_f[xb + 3]);
    acc1 += u32_unib_mask_to_f32(p_hi, 0x0000F000u, 0x45000000u, 2048.0f) *
            static_cast<float>(x_f[xb + 7]);
  }
  return acc0 + acc1;
}

template <typename Elem, int N>
SYCL_ESIMD_FUNCTION inline float simd_elem_f32(const esimd::simd<Elem, N>& v, int idx) {
  return static_cast<float>(static_cast<Elem>(v[idx]));
}

template <int BN>
struct X32SumBatch {
  using Elem = std::conditional_t<(BN <= 2), float, sycl::half>;
  esimd::simd<Elem, 32> xf[BN];
  float x_sum[BN];
  esimd::simd<float, 16> acc[BN];

  SYCL_ESIMD_FUNCTION inline void load(const sycl::half* const* x_ptrs, size_t k_off) {
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      const esimd::simd<float, 32> tmp =
          esimd::block_load<sycl::half, 32>(x_ptrs[r] + k_off, kActProps);
      x_sum[r] = esimd::reduce<float>(tmp, std::plus<>{});
      xf[r] = tmp;
      acc[r] = 0.0f;
    }
  }
};

template <int BN, typename WProps, typename SProps>
SYCL_ESIMD_FUNCTION inline void w4_g32_asym_kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                                               const uint32_t* w_ptr,
                                                               const sycl::half* sm_ptr,
                                                               WProps w_props, SProps s_props,
                                                               esimd::simd<float, 16>* acc) {
  esimd::simd<uint32_t, 64> w64 = esimd::block_load<uint32_t, 64>(w_ptr, w_props);
  esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(sm_ptr, s_props);
  const esimd::simd<float, 16> d_f = sm32.select<16, 1>(0);
  const esimd::simd<float, 16> m_f = sm32.select<16, 1>(16);
  X32SumBatch<BN> xb_batch;
  xb_batch.load(x_ptrs, 0u);
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const esimd::simd<uint32_t, 16> p = w64.select<16, 1>(sub * 16);
    const esimd::simd<uint32_t, 16> p_hi = p >> 16;
    const int xb = sub * 8;
    auto accum_pair = [&](uint32_t mask, uint32_t exp_bits, float bias, int off)
                          SYCL_ESIMD_FUNCTION {
                            const auto w_lo = u32_unib_mask_to_f32(p, mask, exp_bits, bias);
                            const auto w_hi = u32_unib_mask_to_f32(p_hi, mask, exp_bits, bias);
#pragma unroll
                            for (int r = 0; r < BN; ++r) {
                              xb_batch.acc[r] += w_lo * simd_elem_f32(xb_batch.xf[r], xb + off) +
                                                 w_hi * simd_elem_f32(xb_batch.xf[r], xb + off + 4);
                            }
                          };
    accum_pair(0x0000000Fu, 0x4B000000u, 8388608.0f, 0);
    accum_pair(0x000000F0u, 0x49000000u, 524288.0f, 1);
    accum_pair(0x00000F00u, 0x47000000u, 32768.0f, 2);
    accum_pair(0x0000F000u, 0x45000000u, 2048.0f, 3);
  }
#pragma unroll
  for (int r = 0; r < BN; ++r) acc[r] += xb_batch.acc[r] * d_f + m_f * xb_batch.x_sum[r];
}

template <typename WProps, typename SProps>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> w4_g32_asym_kgroup_dot16(const sycl::half* x_ptr,
                                                                           const uint32_t* w_ptr,
                                                                           const sycl::half* sm_ptr,
                                                                           WProps w_props,
                                                                           SProps s_props) {
  auto w64 = esimd::block_load<uint32_t, 64>(w_ptr, w_props);
  const esimd::simd<float, 32> x_f = esimd::block_load<sycl::half, 32>(x_ptr, kActProps);
  esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(sm_ptr, s_props);
  const float x_sum = esimd::reduce<float>(x_f, std::plus<>{});
  const esimd::simd<float, 16> d_f = sm32.select<16, 1>(0);
  const esimd::simd<float, 16> m_f = sm32.select<16, 1>(16);
  return w4_g32_asym_unscaled_dot16(w64, x_f) * d_f + m_f * x_sum;
}

SYCL_ESIMD_FUNCTION inline void unpack_w4_g32_asym_ksub_vnni(esimd::simd<uint32_t, 16> p32,
                                                             const esimd::simd<sycl::half, 16>& d_h,
                                                             const esimd::simd<sycl::half, 16>& m_h,
                                                             esimd::simd<uint32_t, 32>& B0_half,
                                                             esimd::simd<uint32_t, 32>& B1_half) {
  using sycl::ext::intel::experimental::esimd::fma;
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
      esimd::simd<sycl::half, 16> u0 = b0.bit_cast_view<sycl::half>() + sycl::half(-1024.0f);
      esimd::simd<sycl::half, 16> u1 = b1.bit_cast_view<sycl::half>() + sycl::half(-64.0f);
      esimd::simd<sycl::half, 16> h0 = fma(u0, d_h, m_h);
      esimd::simd<sycl::half, 16> h1 = fma(u1, d_h, m_h);
      esimd::simd<sycl::half, 32> pair;
      pair.select<16, 2>(0) = h0;
      pair.select<16, 2>(1) = h1;
      auto p_u32 = pair.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
      B1_half.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
    }
  }
}

SYCL_ESIMD_FUNCTION inline void unpack_w4_g32_asym_k16_to_vnni(
    esimd::simd<uint32_t, 32> w32, const esimd::simd<sycl::half, 16>& d_h,
    const esimd::simd<sycl::half, 16>& m_h, esimd::simd<sycl::half, 128>& B0,
    esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    esimd::simd<uint32_t, 32> b0_h, b1_h;
    unpack_w4_g32_asym_ksub_vnni(w32.select<16, 1>(half_sub * 16), d_h, m_h, b0_h, b1_h);
    B0_u32.select<32, 1>(half_sub * 32) = b0_h;
    B1_u32.select<32, 1>(half_sub * 32) = b1_h;
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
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

// ---------------------------------------------------------------------------
// Shared GM-Swizzled Double-Buffered 128x128 SLM XMX DPAS Prefill Skeleton
// (shared by W4A16_G128, Q8_G128, and W4A16_G32_ASYM)
// ---------------------------------------------------------------------------

struct W4PrefillSlmTrait {
  static constexpr size_t kU32PerGroup = 256u;
  static constexpr size_t kSubU32 = 16u;
  static constexpr size_t kStepU32 = 64u;
  static constexpr size_t kScaleHalvesPerGroup = 16u;
  using PackVec = esimd::simd<uint32_t, 16>;
  using ScaleVec = esimd::simd<sycl::half, 16>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 16>(ptr, kWeightProps);
  }
  ESIMD_INLINE static ScaleVec load_scale(const sycl::half* scales, size_t u_s_base,
                                          uint32_t step) {
    return esimd::block_load<sycl::half, 16>(
        scales + u_s_base + static_cast<size_t>(step >> 2) * kScaleHalvesPerGroup, kActProps);
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p, const ScaleVec& sc_h,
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
  static constexpr size_t kScaleHalvesPerGroup = 16u;
  using PackVec = esimd::simd<uint32_t, 32>;
  using ScaleVec = esimd::simd<sycl::half, 16>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 32>(ptr, kWeightProps);
  }
  ESIMD_INLINE static ScaleVec load_scale(const sycl::half* scales, size_t u_s_base,
                                          uint32_t step) {
    return esimd::block_load<sycl::half, 16>(
        scales + u_s_base + static_cast<size_t>(step >> 2) * kScaleHalvesPerGroup, kActProps);
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p, const ScaleVec& sc_h,
                                       esimd::simd<uint32_t, 32>& b0_h,
                                       esimd::simd<uint32_t, 32>& b1_h) {
    unpack_q8_ksub_scaled_vnni(p, sc_h, b0_h, b1_h);
  }
};

struct W4G32AsymPrefillSlmTrait {
  static constexpr size_t kU32PerGroup = 64u;
  static constexpr size_t kSubU32 = 16u;
  static constexpr size_t kStepU32 = 64u;
  static constexpr size_t kScaleHalvesPerGroup = 32u;
  using PackVec = esimd::simd<uint32_t, 16>;
  using ScaleVec = esimd::simd<sycl::half, 32>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 16>(ptr, kWeightProps);
  }
  ESIMD_INLINE static ScaleVec load_scale(const sycl::half* scales, size_t u_s_base,
                                          uint32_t step) {
    return esimd::block_load<sycl::half, 32>(
        scales + u_s_base + static_cast<size_t>(step) * kScaleHalvesPerGroup, kActProps);
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p, ScaleVec sm_h, esimd::simd<uint32_t, 32>& b0_h,
                                       esimd::simd<uint32_t, 32>& b1_h) {
    unpack_w4_g32_asym_ksub_vnni(p, sm_h.select<16, 1>(0), sm_h.select<16, 1>(16), b0_h, b1_h);
  }
};

template <typename Trait, typename EmitRowFn, typename ScaleElem = sycl::half>
ESIMD_INLINE void dpas_prefill_slm_128x128_kernel(sycl::nd_item<1> item, int num_m_wgs,
                                                  int num_n_wgs, int num_n_tiles, int m, int k_dim,
                                                  int num_k_groups, int total_chunks,
                                                  const sycl::half* x, const uint32_t* qweight,
                                                  const ScaleElem* scales, EmitRowFn&& emit_row) {
  namespace xmx = sycl::ext::intel::esimd::xmx;
  constexpr int kBM = 128, kBNTiles = 8, kGM = 8;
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
  const size_t u_s_base =
      static_cast<size_t>(safe_u_nt) * num_k_groups * Trait::kScaleHalvesPerGroup;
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
                             typename Trait::ScaleVec sc_h) SYCL_ESIMD_FUNCTION {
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
    const auto s0 = Trait::load_scale(scales, u_s_base, 0u);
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
    const auto nxt_scale = Trait::load_scale(scales, u_s_base, nxt_step);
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

// Deinterleave two 16x uint32_t vectors into contiguous lo16 / hi16 32-element pairs.
SYCL_ESIMD_FUNCTION inline void deinterleave_u16_pair(esimd::simd<uint32_t, 16> w_sub0,
                                                      esimd::simd<uint32_t, 16> w_sub1,
                                                      esimd::simd<uint16_t, 32>& lo_pair,
                                                      esimd::simd<uint16_t, 32>& hi_pair) {
  auto p0_16 = w_sub0.bit_cast_view<uint16_t>();
  auto p1_16 = w_sub1.bit_cast_view<uint16_t>();
  lo_pair.select<16, 1>(0) = p0_16.select<16, 2>(0);
  lo_pair.select<16, 1>(16) = p1_16.select<16, 2>(0);
  hi_pair.select<16, 1>(0) = p0_16.select<16, 2>(1);
  hi_pair.select<16, 1>(16) = p1_16.select<16, 2>(1);
}

// Scale-accumulate M_TILE x 16 DPAS partial tiles with FP16 per-channel scales.
template <int M_TILE>
SYCL_ESIMD_FUNCTION inline void dpas_scale_accum(esimd::simd<float, M_TILE * 8>& acc0,
                                                 esimd::simd<float, M_TILE * 8>& acc1,
                                                 esimd::simd<float, M_TILE * 8>& grp0,
                                                 esimd::simd<float, M_TILE * 8>& grp1,
                                                 esimd::simd<sycl::half, 16>& sh) {
  const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
  const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    acc0.template select<8, 1>(r * 8) += grp0.template select<8, 1>(r * 8) * s0;
    acc1.template select<8, 1>(r * 8) += grp1.template select<8, 1>(r * 8) * s1;
  }
}

// W4A16_G32_ASYM 8x16 DPAS with SLM-staged A[8, 32] (parameterized by weight LSC cache hint).
template <typename WProps>
SYCL_ESIMD_FUNCTION inline void dpas8_w4_g32_asym_slm_a_impl(const uint32_t* w64_ptr,
                                                             const sycl::half* sm32_ptr,
                                                             WProps w_props,
                                                             esimd::simd<float, 64>& C0,
                                                             esimd::simd<float, 64>& C1) {
  esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(sm32_ptr, kScaleProps);
  const esimd::simd<sycl::half, 16> d_h = sm32.select<16, 1>(0);
  const esimd::simd<sycl::half, 16> m_h = sm32.select<16, 1>(16);

#pragma nounroll
  for (int ks = 0; ks < 2; ++ks) {
    const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(ks) * 256u);
    const auto w32 = esimd::block_load<uint32_t, 32>(w64_ptr + ks * 32, w_props);
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_w4_g32_asym_k16_to_vnni(w32, d_h, m_h, B0, B1);
    C0 = sycl::ext::intel::esimd::xmx::dpas<8, 8, float>(C0, B0, A);
    C1 = sycl::ext::intel::esimd::xmx::dpas<8, 8, float>(C1, B1, A);
  }
}

// W4A16_G32_ASYM M=1 paired gate+up K-group dot accumulation across [kg_begin, kg_end).
template <typename WProps>
SYCL_ESIMD_FUNCTION inline void w4_g32_asym_gate_up_m1_accum(
    const sycl::half* x_ptr, const uint32_t* qw, const sycl::half* sm, int nt, size_t padded_kg,
    int kg_begin, int kg_end, WProps w_props, esimd::simd<float, 16>& gate_acc,
    esimd::simd<float, 16>& up_acc) {
#pragma nounroll
  for (int branch = 0; branch < 2; ++branch) {
    const size_t tile_idx = static_cast<size_t>(2 * nt + branch);
    const size_t w_base = tile_idx * padded_kg * 64u;
    const size_t s_base = tile_idx * padded_kg * 32u;
    esimd::simd<float, 16> acc = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      acc += w4_g32_asym_kgroup_dot16(
          x_ptr + static_cast<size_t>(kg) * 32u, qw + w_base + static_cast<size_t>(kg) * 64u,
          sm + s_base + static_cast<size_t>(kg) * 32u, w_props, kScaleProps);
    }
    if (branch == 0) {
      gate_acc = acc;
    } else {
      up_acc = acc;
    }
  }
}

template <typename Trait, typename Params, typename EmitRowFn>
SYCL_ESIMD_FUNCTION inline void dpas_prefill_slm_128x128_pod(sycl::nd_item<1> item, const Params& p,
                                                             int k_dim, int num_kg,
                                                             int total_chunks,
                                                             const sycl::half* scales_p,
                                                             EmitRowFn&& emit_row) {
  dpas_prefill_slm_128x128_kernel<Trait>(item, p.num_m_wgs, p.num_n_wgs, p.num_n_tiles, p.m, k_dim,
                                         num_kg, total_chunks, static_cast<const sycl::half*>(p.x),
                                         p.qweight, scales_p, static_cast<EmitRowFn&&>(emit_row));
}

}  // namespace xedeek::esimd_quant
