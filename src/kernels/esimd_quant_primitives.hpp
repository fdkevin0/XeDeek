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

// Unpack 16 K-elements x 16 N-columns (32 uint32_t = 2 k_subs) of W4A16_G128
// into VNNI-2 FP16 B0 (N 0..7) and B1 (N 8..15) for DPAS.
SYCL_ESIMD_FUNCTION inline void unpack_w4_k16_to_vnni(esimd::simd<uint32_t, 32> w32,
                                                      const esimd::simd<sycl::half, 16>& kBias0,
                                                      esimd::simd<sycl::half, 128>& B0,
                                                      esimd::simd<sycl::half, 128>& B1) {
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    esimd::simd<uint32_t, 16> p32 = w32.select<16, 1>(half_sub * 16);
    esimd::simd<uint16_t, 32> p16 = p32.bit_cast_view<uint16_t>();
    esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);

#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
      const int d1 = d0 + 1;

      {
        esimd::simd<uint16_t, 16> b0 = (src & uint16_t(0x000Fu)) | uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> b1 = (src & uint16_t(0x00F0u)) | uint16_t(0x5400u);
        esimd::simd<sycl::half, 16> h0 = b0.bit_cast_view<sycl::half>() + kBias0;
        esimd::simd<sycl::half, 16> h1 = b1.bit_cast_view<sycl::half>() + sycl::half(-72.0f);
        B0.select<8, 2>(d0 * 16 + 0) = h0.select<8, 1>(0);
        B0.select<8, 2>(d0 * 16 + 1) = h1.select<8, 1>(0);
        B1.select<8, 2>(d0 * 16 + 0) = h0.select<8, 1>(8);
        B1.select<8, 2>(d0 * 16 + 1) = h1.select<8, 1>(8);
      }
      {
        esimd::simd<uint16_t, 16> src_hi = src >> 8;
        esimd::simd<uint16_t, 16> b2 = (src_hi & uint16_t(0x000Fu)) | uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> b3 = (src_hi & uint16_t(0x00F0u)) | uint16_t(0x5400u);
        esimd::simd<sycl::half, 16> h2 = b2.bit_cast_view<sycl::half>() + kBias0;
        esimd::simd<sycl::half, 16> h3 = b3.bit_cast_view<sycl::half>() + sycl::half(-72.0f);
        B0.select<8, 2>(d1 * 16 + 0) = h2.select<8, 1>(0);
        B0.select<8, 2>(d1 * 16 + 1) = h3.select<8, 1>(0);
        B1.select<8, 2>(d1 * 16 + 0) = h2.select<8, 1>(8);
        B1.select<8, 2>(d1 * 16 + 1) = h3.select<8, 1>(8);
      }
    }
  }
}

// Unpack 16 K-elements x 16 N-columns (32 uint32_t = 2 k_subs) of W4A16_G128,
// multiplied by per-column FP16 scale_h, into VNNI-2 FP16 B0 and B1.
SYCL_ESIMD_FUNCTION inline void unpack_w4_k16_scaled_to_vnni(
    esimd::simd<uint32_t, 32> w32, const esimd::simd<sycl::half, 16>& kBias0,
    const esimd::simd<sycl::half, 16>& scale_h, esimd::simd<sycl::half, 128>& B0,
    esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32;
  esimd::simd<uint32_t, 64> B1_u32;

#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    esimd::simd<uint32_t, 16> p32 = w32.select<16, 1>(half_sub * 16);
    esimd::simd<uint16_t, 32> p16 = p32.bit_cast_view<uint16_t>();
    esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);

#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
      const int d1 = d0 + 1;

      {
        esimd::simd<uint16_t, 16> b0 = (src & uint16_t(0x000Fu)) | uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> b1 = (src & uint16_t(0x00F0u)) | uint16_t(0x5400u);
        esimd::simd<sycl::half, 32> pair0;
        pair0.select<16, 2>(0) = (b0.bit_cast_view<sycl::half>() + kBias0) * scale_h;
        pair0.select<16, 2>(1) = (b1.bit_cast_view<sycl::half>() + sycl::half(-72.0f)) * scale_h;
        auto p0_u32 = pair0.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
      }
      {
        esimd::simd<uint16_t, 16> src_hi = src >> 8;
        esimd::simd<uint16_t, 16> b2 = (src_hi & uint16_t(0x000Fu)) | uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> b3 = (src_hi & uint16_t(0x00F0u)) | uint16_t(0x5400u);
        esimd::simd<sycl::half, 32> pair1;
        pair1.select<16, 2>(0) = (b2.bit_cast_view<sycl::half>() + kBias0) * scale_h;
        pair1.select<16, 2>(1) = (b3.bit_cast_view<sycl::half>() + sycl::half(-72.0f)) * scale_h;
        auto p1_u32 = pair1.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
      }
    }
  }

  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

// Unpack 1 k_sub (16 uint32_t = 8 K x 16 N) scaled by FP16 scale_h into 4 VNNI
// depths for B0 (N 0..7, 32 u32 = 128B) and B1 (N 8..15, 32 u32 = 128B) for
// SLM prefill and MoE tiling.
SYCL_ESIMD_FUNCTION inline void unpack_w4_ksub_scaled_vnni(
    esimd::simd<uint32_t, 16> p32, const esimd::simd<sycl::half, 16>& kBias0,
    const esimd::simd<sycl::half, 16>& scale_h, esimd::simd<uint32_t, 32>& B0_half,
    esimd::simd<uint32_t, 32>& B1_half) {
  esimd::simd<uint16_t, 32> p16 = p32.bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
  esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);

#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
    esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
    const int d0 = k2 * 2;
    const int d1 = d0 + 1;

    {
      esimd::simd<uint16_t, 16> b0 = (src & uint16_t(0x000Fu)) | uint16_t(0x6400u);
      esimd::simd<uint16_t, 16> b1 = (src & uint16_t(0x00F0u)) | uint16_t(0x5400u);
      esimd::simd<sycl::half, 32> pair0;
      pair0.select<16, 2>(0) = (b0.bit_cast_view<sycl::half>() + kBias0) * scale_h;
      pair0.select<16, 2>(1) = (b1.bit_cast_view<sycl::half>() + sycl::half(-72.0f)) * scale_h;
      auto p0_u32 = pair0.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
      B1_half.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
    }
    {
      esimd::simd<uint16_t, 16> src_hi = src >> 8;
      esimd::simd<uint16_t, 16> b2 = (src_hi & uint16_t(0x000Fu)) | uint16_t(0x6400u);
      esimd::simd<uint16_t, 16> b3 = (src_hi & uint16_t(0x00F0u)) | uint16_t(0x5400u);
      esimd::simd<sycl::half, 32> pair1;
      pair1.select<16, 2>(0) = (b2.bit_cast_view<sycl::half>() + kBias0) * scale_h;
      pair1.select<16, 2>(1) = (b3.bit_cast_view<sycl::half>() + sycl::half(-72.0f)) * scale_h;
      auto p1_u32 = pair1.bit_cast_view<uint32_t>();
      B0_half.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
      B1_half.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
    }
  }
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
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    esimd::simd<uint32_t, 16> p = w64.select<16, 1>(sub * 16);
    esimd::simd<uint32_t, 16> p_hi = p >> 16;

    esimd::simd<uint32_t, 16> b0 = (p & 0x0000000Fu) | 0x4B000000u;
    esimd::simd<uint32_t, 16> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
    const esimd::simd<float, 16> f0 = b0.bit_cast_view<float>() - 8388616.0f;
    const esimd::simd<float, 16> f4 = b4.bit_cast_view<float>() - 8388616.0f;
    a0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]) + f4 * static_cast<float>(x0_f[sub * 8 + 4]);
    a1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]) + f4 * static_cast<float>(x1_f[sub * 8 + 4]);

    esimd::simd<uint32_t, 16> b1 = (p & 0x000000F0u) | 0x49000000u;
    esimd::simd<uint32_t, 16> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
    const esimd::simd<float, 16> f1 = b1.bit_cast_view<float>() - 524296.0f;
    const esimd::simd<float, 16> f5 = b5.bit_cast_view<float>() - 524296.0f;
    a0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]) + f5 * static_cast<float>(x0_f[sub * 8 + 5]);
    a1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]) + f5 * static_cast<float>(x1_f[sub * 8 + 5]);

    esimd::simd<uint32_t, 16> b2 = (p & 0x00000F00u) | 0x47000000u;
    esimd::simd<uint32_t, 16> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
    const esimd::simd<float, 16> f2 = b2.bit_cast_view<float>() - 32776.0f;
    const esimd::simd<float, 16> f6 = b6.bit_cast_view<float>() - 32776.0f;
    a0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]) + f6 * static_cast<float>(x0_f[sub * 8 + 6]);
    a1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]) + f6 * static_cast<float>(x1_f[sub * 8 + 6]);

    esimd::simd<uint32_t, 16> b3 = (p & 0x0000F000u) | 0x45000000u;
    esimd::simd<uint32_t, 16> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
    const esimd::simd<float, 16> f3 = b3.bit_cast_view<float>() - 2056.0f;
    const esimd::simd<float, 16> f7 = b7.bit_cast_view<float>() - 2056.0f;
    a0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]) + f7 * static_cast<float>(x0_f[sub * 8 + 7]);
    a1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]) + f7 * static_cast<float>(x1_f[sub * 8 + 7]);
  }
}

}  // namespace xedeek::esimd_quant
