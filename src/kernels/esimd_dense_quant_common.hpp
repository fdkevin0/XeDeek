#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_fp4_common.hpp"
#include "kernels/esimd_lsc_props.hpp"
#include "kernels/esimd_moe_dispatch.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels::dense_quant {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

inline constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;
inline constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kScale16Props = xedeek::esimd_lsc::kLoadCached16;
inline constexpr auto kScale32Props = xedeek::esimd_lsc::kLoadStream32;

inline constexpr uint32_t kFlagFp32Out = 1u;
inline constexpr uint32_t kFlagFp8PerChannel = 2u;

ESIMD_INLINE esimd::simd<float, 16> load_fp8_row_scale16(const void* scales, int nt) {
  return esimd::block_load<float, 16>(
      static_cast<const float*>(scales) + static_cast<size_t>(nt) * 16u, kActProps);
}

// Bit-exact FTZ-safe OCP FP8_E4M3FN -> FP16 (SIMD32, NaN 0x7F/0xFF -> 0.0).
// Normal (e >= 1): sign | ((mag << 7) + 0x2000).
// Subnormal/zero (e == 0): ((0x2400 | (mag << 7)) - 2^-6) | sign (normal FP16, FTZ-safe).
ESIMD_INLINE esimd::simd<sycl::half, 32> decode_fp8_e4m3_32(esimd::simd<uint8_t, 32> raw) {
  esimd::simd<uint16_t, 32> u = raw;
  esimd::simd<uint16_t, 32> sign = (u & uint16_t(0x0080u)) << 8;
  esimd::simd<uint16_t, 32> mag = u & uint16_t(0x007Fu);
  esimd::simd<uint16_t, 32> sh = mag << 7;
  esimd::simd<uint16_t, 32> norm_bits = sign | (sh + uint16_t(0x2000u));
  esimd::simd<sycl::half, 32> res = norm_bits.bit_cast_view<sycl::half>();
  esimd::simd<uint16_t, 32> sub_biased = sh | uint16_t(0x2400u);
  esimd::simd<sycl::half, 32> sub_mag =
      sub_biased.bit_cast_view<sycl::half>() - sycl::half(1.0f / 64.0f);
  esimd::simd<uint16_t, 32> sub_bits = sub_mag.bit_cast_view<uint16_t>() | sign;
  res.merge(sub_bits.bit_cast_view<sycl::half>(), mag < uint16_t(8u));
  res.merge(sycl::half(0.0f), mag == uint16_t(0x007Fu));
  return res;
}

// Extract two stride-4 FP8 lanes (b0, b1) from 16 u32 words into a packed SIMD32 byte vector.
ESIMD_INLINE esimd::simd<uint8_t, 32> extract_fp8_pair(esimd::simd<uint32_t, 16> w16, int b0,
                                                       int b1) {
  auto pb = w16.bit_cast_view<uint8_t>();
  esimd::simd<uint8_t, 32> pair;
  pair.select<16, 1>(0) = pb.select<16, 4>(b0);
  pair.select<16, 1>(16) = pb.select<16, 4>(b1);
  return pair;
}

// Pack 2 SIMD16 FP16 vectors into one VNNI-2 depth slice for B0 (N 0..7) and B1 (N 8..15).
ESIMD_INLINE void pack_vnni_depth(esimd::simd<sycl::half, 16> h0, esimd::simd<sycl::half, 16> h1,
                                  int depth, esimd::simd<uint32_t, 64>& B0_u32,
                                  esimd::simd<uint32_t, 64>& B1_u32) {
  auto u0 = h0.bit_cast_view<uint16_t>();
  auto u1 = h1.bit_cast_view<uint16_t>();
  B0_u32.select<8, 1>(depth * 8) = esimd::simd<uint32_t, 8>(u0.select<8, 1>(0)) |
                                   (esimd::simd<uint32_t, 8>(u1.select<8, 1>(0)) << 16);
  B1_u32.select<8, 1>(depth * 8) = esimd::simd<uint32_t, 8>(u0.select<8, 1>(8)) |
                                   (esimd::simd<uint32_t, 8>(u1.select<8, 1>(8)) << 16);
}

// Unified epilogue: optional bias, optional FP32 logit output (flags & 1) or FP16 + residual.
ESIMD_INLINE void store_dense_tile16(esimd::simd<float, 16> sum, const sycl::half* bias,
                                     const sycl::half* residual_add, void* y, size_t row_off,
                                     size_t col_off, uint32_t flags) {
  if (bias != nullptr) {
    sum += esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(bias + col_off, kActProps));
  }
  const size_t out_off = row_off + col_off;
  if ((flags & kFlagFp32Out) != 0u) {
    esimd::block_store<float, 16>(static_cast<float*>(y) + out_off, sum, kStoreProps);
    return;
  }
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
  }
  esimd::block_store<sycl::half, 16>(static_cast<sycl::half*>(y) + out_off,
                                     esimd::simd<sycl::half, 16>(sum), kStoreProps);
}

ESIMD_INLINE void emit_dense_dpas8_rows(esimd::simd<float, 64>& C0, esimd::simd<float, 64>& C1,
                                        int m, int m_base, int n, int nt, const void* bias,
                                        const void* residual_add, void* y, uint32_t flags) {
  const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
  const auto* bias_p = static_cast<const sycl::half*>(bias);
  const auto* res_p = static_cast<const sycl::half*>(residual_add);
  for (int r = 0; r < valid_m; ++r) {
    store_dense_tile16(moe_detail::join_dpas_row16(C0, C1, r), bias_p, res_p, y,
                       static_cast<size_t>(m_base + r) * n, static_cast<size_t>(nt) * 16u, flags);
  }
}

template <int BN, typename XElem>
ESIMD_INLINE void load_x32_rows_and_zero(const sycl::half* const* x_ptrs, size_t k_off,
                                         esimd::simd<XElem, 32> (&xf)[BN],
                                         esimd::simd<float, 16> (&acc)[BN]) {
#pragma unroll
  for (int r = 0; r < BN; ++r) {
    xf[r] = esimd::block_load<sycl::half, 32>(x_ptrs[r] + k_off, kActProps);
    acc[r] = 0.0f;
  }
}

template <int kGroupSize, typename DotFn>
ESIMD_INLINE void dense_verify_m4_run(int active_m, int kg_begin, int kg_end, const sycl::half* x_p,
                                      int k, esimd::simd<float, 32>& C0, esimd::simd<float, 32>& C1,
                                      DotFn&& dot_fn) {
  auto run_rows = [&](auto bn_c) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    esimd::simd<float, 16> acc[kBn];
#pragma unroll
    for (int r = 0; r < kBn; ++r) acc[r] = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t kg_k = static_cast<size_t>(kg) * static_cast<size_t>(kGroupSize);
      const sycl::half* xp[kBn];
#pragma unroll
      for (int r = 0; r < kBn; ++r) {
        const int rc = (r < active_m) ? r : 0;
        xp[r] = x_p + static_cast<size_t>(rc) * k + kg_k;
      }
      dot_fn(bn_c, kg, xp, acc);
    }
#pragma unroll
    for (int r = 0; r < kBn; ++r) {
      C0.template select<8, 1>(r * 8) = acc[r].template select<8, 1>(0);
      C1.template select<8, 1>(r * 8) = acc[r].template select<8, 1>(8);
    }
  };
  if (active_m <= 2) {
    run_rows(std::integral_constant<int, 2>{});
  } else {
    run_rows(std::integral_constant<int, 4>{});
  }
}

// ---------------------------------------------------------------------------
// Policy 1: MXFP8_G32 (FP8 E4M3FN + UE8M0 group-32, 8.25 bpw)
// ---------------------------------------------------------------------------

struct MxFp8G32Policy {
  using Spec = Mxfp8G32Spec;
  static constexpr int kGroupSize = Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = Spec::kU32PerTileGroup;
  static constexpr size_t kScalesPerBlk = Spec::kScaleU8PerTileGroup;
  static constexpr uint32_t kPrefillSlmBytes = 512u;

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              esimd::simd<float, 16>* acc) {
    auto w64_0 = esimd::block_load<uint32_t, 64>(w_ptr, kWeightProps);
    auto w64_1 = esimd::block_load<uint32_t, 64>(w_ptr + 64, kWeightProps);
    using XElem = std::conditional_t<(BN <= 2), float, sycl::half>;
    esimd::simd<XElem, 32> xf[BN];
    esimd::simd<float, 16> grp[BN];
    load_x32_rows_and_zero<BN>(x_ptrs, 0u, xf, grp);
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      auto& w64 = (hb == 0) ? w64_0 : w64_1;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const esimd::simd<uint32_t, 16> w16 = w64.select<16, 1>(sub * 16);
        const int xb = hb * 16 + sub * 4;
        auto h01 = decode_fp8_e4m3_32(extract_fp8_pair(w16, 0, 1));
        const esimd::simd<float, 16> wf0 = h01.select<16, 1>(0);
        const esimd::simd<float, 16> wf1 = h01.select<16, 1>(16);
        auto h23 = decode_fp8_e4m3_32(extract_fp8_pair(w16, 2, 3));
        const esimd::simd<float, 16> wf2 = h23.select<16, 1>(0);
        const esimd::simd<float, 16> wf3 = h23.select<16, 1>(16);
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          grp[r] += wf0 * esimd_quant::simd_elem_f32(xf[r], xb + 0) +
                    wf1 * esimd_quant::simd_elem_f32(xf[r], xb + 1) +
                    wf2 * esimd_quant::simd_elem_f32(xf[r], xb + 2) +
                    wf3 * esimd_quant::simd_elem_f32(xf[r], xb + 3);
        }
      }
    }
    if (s_ptr == nullptr) {
#pragma unroll
      for (int r = 0; r < BN; ++r) acc[r] += grp[r];
      return;
    }
    const auto sf = fp4::decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(s_ptr, kScale16Props));
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += grp[r] * sf;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, acc);
    return acc[0];
  }

  ESIMD_INLINE static void unpack_k16_to_vnni(esimd::simd<uint32_t, 64> w64,
                                              esimd::simd<sycl::half, 128>& B0,
                                              esimd::simd<sycl::half, 128>& B1) {
    esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const esimd::simd<uint32_t, 16> w16 = w64.select<16, 1>(sub * 16);
      auto h01 = decode_fp8_e4m3_32(extract_fp8_pair(w16, 0, 1));
      pack_vnni_depth(h01.select<16, 1>(0), h01.select<16, 1>(16), sub * 2, B0_u32, B1_u32);
      auto h23 = decode_fp8_e4m3_32(extract_fp8_pair(w16, 2, 3));
      pack_vnni_depth(h23.select<16, 1>(0), h23.select<16, 1>(16), sub * 2 + 1, B0_u32, B1_u32);
    }
    B0 = B0_u32.bit_cast_view<sycl::half>();
    B1 = B1_u32.bit_cast_view<sycl::half>();
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1) {
    esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const auto A = load_a(p);
      esimd::simd<sycl::half, 128> B0, B1;
      unpack_k16_to_vnni(esimd::block_load<uint32_t, 64>(w_ptr + p * 64, kWeightProps), B0, B1);
      tmp0 = xmx::dpas<8, MB, float>(tmp0, B0, A);
      tmp1 = xmx::dpas<8, MB, float>(tmp1, B1, A);
    }
    if (s_ptr != nullptr) {
      auto sf = fp4::decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(s_ptr, kScale16Props));
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        tmp0.template select<8, 1>(r * 8) *= sf.select<8, 1>(0);
        tmp1.template select<8, 1>(r * 8) *= sf.select<8, 1>(8);
      }
    }
    C0 += tmp0;
    C1 += tmp1;
  }
};

// Trait plugging MXFP8_G32 directly into the double-buffered 128x128 GM-swizzled SLM XMX prefill.
struct MxFp8PrefillSlmTrait {
  static constexpr size_t kU32PerGroup = 128u;
  static constexpr size_t kSubU32 = 32u;
  static constexpr size_t kStepU32 = 128u;
  static constexpr size_t kScaleHalvesPerGroup = 16u;
  using PackVec = esimd::simd<uint32_t, 32>;
  using ScaleVec = esimd::simd<float, 16>;

  ESIMD_INLINE static PackVec load_pack(const uint32_t* ptr) {
    return esimd::block_load<uint32_t, 32>(ptr, kWeightProps);
  }
  ESIMD_INLINE static ScaleVec load_scale(const uint8_t* scales, size_t u_s_base, uint32_t step) {
    if (scales == nullptr) return ScaleVec(1.0f);
    return fp4::decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(
        scales + u_s_base + static_cast<size_t>(step) * 16u, kScale16Props));
  }
  ESIMD_INLINE static void unpack_vnni(PackVec p32, const ScaleVec& sf,
                                       esimd::simd<uint32_t, 32>& b0_h,
                                       esimd::simd<uint32_t, 32>& b1_h) {
    auto pack_scaled_pair = [&](esimd::simd<sycl::half, 32> h_pair, int depth) XEDEEK_ESIMD_LAMBDA {
      esimd::simd<sycl::half, 16> s0 = esimd::simd<float, 16>(h_pair.select<16, 1>(0)) * sf;
      esimd::simd<sycl::half, 16> s1 = esimd::simd<float, 16>(h_pair.select<16, 1>(16)) * sf;
      auto u0 = s0.bit_cast_view<uint16_t>();
      auto u1 = s1.bit_cast_view<uint16_t>();
      b0_h.select<8, 1>(depth * 8) = esimd::simd<uint32_t, 8>(u0.select<8, 1>(0)) |
                                     (esimd::simd<uint32_t, 8>(u1.select<8, 1>(0)) << 16);
      b1_h.select<8, 1>(depth * 8) = esimd::simd<uint32_t, 8>(u0.select<8, 1>(8)) |
                                     (esimd::simd<uint32_t, 8>(u1.select<8, 1>(8)) << 16);
    };
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const esimd::simd<uint32_t, 16> w16 = p32.select<16, 1>(sub * 16);
      pack_scaled_pair(decode_fp8_e4m3_32(extract_fp8_pair(w16, 0, 1)), sub * 2);
      pack_scaled_pair(decode_fp8_e4m3_32(extract_fp8_pair(w16, 2, 3)), sub * 2 + 1);
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 2: Q6_K (GGUF 6-bit super-block-256, 6.5625 bpw)
// ---------------------------------------------------------------------------

struct Q6KPolicy {
  using Spec = Q6KSpec;
  static constexpr int kGroupSize = Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = Spec::kU32PerTileGroup;
  static constexpr size_t kScalesPerBlk = Spec::kScaleU8PerTileGroup;
  static constexpr uint32_t kPrefillSlmBytes = 4096u;

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              esimd::simd<float, 16>* acc) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto* sc_i8_base = reinterpret_cast<const int8_t*>(s_ptr) + 32;
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int sg = 0; sg < Spec::kSubgroupsPerBlock; ++sg) {
      const esimd::simd<float, 16> sc_f =
          esimd::block_load<int8_t, 16>(sc_i8_base + sg * 16, kScale16Props);
      esimd::simd<float, 16> xf[BN];
      esimd::simd<float, 16> sg_acc[BN];
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + sg * 16, kActProps);
        sg_acc[r] = 0.0f;
      }
      const uint32_t* sg_w = w_ptr + sg * Spec::kU32PerSubgroup;
      const auto lo0 = esimd::block_load<uint32_t, 16>(sg_w, kWeightProps);
      const auto lo1 = esimd::block_load<uint32_t, 16>(sg_w + 16, kWeightProps);
      const auto hi2 = esimd::block_load<uint32_t, 16>(sg_w + 32, kWeightProps);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const esimd::simd<uint32_t, 16> q0 =
            ((lo0 >> (4 * j)) & uint32_t(0xFu)) | (((hi2 >> (2 * j)) & uint32_t(0x3u)) << 4);
        const esimd::simd<uint32_t, 16> q1 =
            ((lo1 >> (4 * j)) & uint32_t(0xFu)) | (((hi2 >> (16 + 2 * j)) & uint32_t(0x3u)) << 4);
        const esimd::simd<float, 16> w0 = esimd::simd<int32_t, 16>(q0) - 32;
        const esimd::simd<float, 16> w1 = esimd::simd<int32_t, 16>(q1) - 32;
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          sg_acc[r] += w0 * static_cast<float>(xf[r][j]) + w1 * static_cast<float>(xf[r][j + 8]);
        }
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) blk_acc[r] += sg_acc[r] * sc_f;
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, acc);
    return acc[0];
  }

  ESIMD_INLINE static void unpack_sg_to_vnni(esimd::simd<uint32_t, 16> lo0,
                                             esimd::simd<uint32_t, 16> lo1,
                                             esimd::simd<uint32_t, 16> hi2,
                                             esimd::simd<sycl::half, 128>& B0,
                                             esimd::simd<sycl::half, 128>& B1) {
    esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
    for (int half_sub = 0; half_sub < 2; ++half_sub) {
      const esimd::simd<uint32_t, 16> lo_w = (half_sub == 0) ? lo0 : lo1;
      const esimd::simd<uint32_t, 16> hi_w =
          (half_sub == 0) ? hi2 : esimd::simd<uint32_t, 16>(hi2 >> 16);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        esimd::simd<uint16_t, 16> q0_u =
            esimd::simd<uint16_t, 16>(((lo_w >> (8 * p)) & uint32_t(0xFu)) |
                                      (((hi_w >> (4 * p)) & uint32_t(0x3u)) << 4)) |
            uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> q1_u =
            esimd::simd<uint16_t, 16>(((lo_w >> (8 * p + 4)) & uint32_t(0xFu)) |
                                      (((hi_w >> (4 * p + 2)) & uint32_t(0x3u)) << 4)) |
            uint16_t(0x6400u);
        const esimd::simd<sycl::half, 16> h0 =
            q0_u.bit_cast_view<sycl::half>() + sycl::half(-1056.0f);
        const esimd::simd<sycl::half, 16> h1 =
            q1_u.bit_cast_view<sycl::half>() + sycl::half(-1056.0f);
        pack_vnni_depth(h0, h1, half_sub * 4 + p, B0_u32, B1_u32);
      }
    }
    B0 = B0_u32.bit_cast_view<sycl::half>();
    B1 = B1_u32.bit_cast_view<sycl::half>();
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto* sc_i8_base = reinterpret_cast<const int8_t*>(s_ptr) + 32;
#pragma nounroll
    for (int sg = 0; sg < Spec::kSubgroupsPerBlock; ++sg) {
      esimd::simd<float, 16> sc_f = d_f * esimd::simd<float, 16>(esimd::block_load<int8_t, 16>(
                                              sc_i8_base + sg * 16, kScale16Props));
      const esimd::simd<float, 8> sf0 = sc_f.select<8, 1>(0), sf1 = sc_f.select<8, 1>(8);
      const auto A = load_a(sg);
      const uint32_t* sg_w = w_ptr + sg * Spec::kU32PerSubgroup;
      esimd::simd<sycl::half, 128> B0, B1;
      unpack_sg_to_vnni(esimd::block_load<uint32_t, 16>(sg_w, kWeightProps),
                        esimd::block_load<uint32_t, 16>(sg_w + 16, kWeightProps),
                        esimd::block_load<uint32_t, 16>(sg_w + 32, kWeightProps), B0, B1);
      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
      tmp0 = xmx::dpas<8, MB, float>(tmp0, B0, A);
      tmp1 = xmx::dpas<8, MB, float>(tmp1, B1, A);
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        C0.template select<8, 1>(r * 8) += tmp0.template select<8, 1>(r * 8) * sf0;
        C1.template select<8, 1>(r * 8) += tmp1.template select<8, 1>(r * 8) * sf1;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 3: Q5_K (GGUF 5-bit asymmetric super-block-256, 5.625 bpw)
// ---------------------------------------------------------------------------

struct Q5KPolicy {
  using Spec = Q5KSpec;
  static constexpr int kGroupSize = Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = Spec::kU32PerTileGroup;
  static constexpr size_t kScalesPerBlk = Spec::kScaleU8PerTileGroup;
  static constexpr uint32_t kPrefillSlmBytes = 4096u;

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              esimd::simd<float, 16>* acc) {
    const auto* d_h_ptr = reinterpret_cast<const sycl::half*>(s_ptr);
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(d_h_ptr, kScale32Props);
    const esimd::simd<float, 16> dmin_f =
        esimd::block_load<sycl::half, 16>(d_h_ptr + 16, kScale32Props);
    esimd::simd<float, 16> blk_pos[BN], blk_neg[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      blk_pos[r] = 0.0f;
      blk_neg[r] = 0.0f;
    }
#pragma nounroll
    for (int sub = 0; sub < Spec::kSubblocksPerBlock; ++sub) {
      auto sc_m = esimd::block_load<uint8_t, 32>(s_ptr + 64 + sub * 32, kScale32Props);
      const esimd::simd<float, 16> sc6 = sc_m.select<16, 1>(0);
      const esimd::simd<float, 16> m6 = sc_m.select<16, 1>(16);
      esimd_quant::X32SumBatch<BN> batch;
      batch.load(x_ptrs, static_cast<size_t>(sub) * 32u);
      const uint32_t* sb_w = w_ptr + sub * Spec::kU32PerSubblock;
      auto w64 = esimd::block_load<uint32_t, 64>(sb_w, kWeightProps);
      const auto hi1 = esimd::block_load<uint32_t, 16>(sb_w + 64, kWeightProps);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<uint32_t, 16> lo = w64.select<16, 1>(p * 16);
        const esimd::simd<uint32_t, 16> hb = hi1 >> (p * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const esimd::simd<float, 16> q5 =
              ((lo >> (4 * j)) & uint32_t(0xFu)) | (((hb >> j) & uint32_t(1u)) << 4);
#pragma unroll
          for (int r = 0; r < BN; ++r) {
            batch.acc[r] += q5 * esimd_quant::simd_elem_f32(batch.xf[r], p * 8 + j);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        blk_pos[r] += batch.acc[r] * sc6;
        blk_neg[r] += m6 * batch.x_sum[r];
      }
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_pos[r] * d_f - blk_neg[r] * dmin_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, acc);
    return acc[0];
  }

  ESIMD_INLINE static void unpack_k16_to_vnni(esimd::simd<uint32_t, 16> lo0,
                                              esimd::simd<uint32_t, 16> lo1,
                                              esimd::simd<uint32_t, 16> hi16,
                                              esimd::simd<sycl::half, 128>& B0,
                                              esimd::simd<sycl::half, 128>& B1) {
    esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
    for (int half_sub = 0; half_sub < 2; ++half_sub) {
      const esimd::simd<uint32_t, 16> lo_w = (half_sub == 0) ? lo0 : lo1;
      const esimd::simd<uint32_t, 16> hi_w =
          (half_sub == 0) ? hi16 : esimd::simd<uint32_t, 16>(hi16 >> 8);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        esimd::simd<uint16_t, 16> q0_u =
            esimd::simd<uint16_t, 16>(((lo_w >> (8 * p)) & uint32_t(0xFu)) |
                                      (((hi_w >> (2 * p)) & uint32_t(1u)) << 4)) |
            uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> q1_u =
            esimd::simd<uint16_t, 16>(((lo_w >> (8 * p + 4)) & uint32_t(0xFu)) |
                                      (((hi_w >> (2 * p + 1)) & uint32_t(1u)) << 4)) |
            uint16_t(0x6400u);
        const esimd::simd<sycl::half, 16> h0 =
            q0_u.bit_cast_view<sycl::half>() + sycl::half(-1024.0f);
        const esimd::simd<sycl::half, 16> h1 =
            q1_u.bit_cast_view<sycl::half>() + sycl::half(-1024.0f);
        pack_vnni_depth(h0, h1, half_sub * 4 + p, B0_u32, B1_u32);
      }
    }
    B0 = B0_u32.bit_cast_view<sycl::half>();
    B1 = B1_u32.bit_cast_view<sycl::half>();
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1) {
    const auto* d_h_ptr = reinterpret_cast<const sycl::half*>(s_ptr);
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(d_h_ptr, kScale32Props);
    const esimd::simd<float, 16> dmin_f =
        esimd::block_load<sycl::half, 16>(d_h_ptr + 16, kScale32Props);
#pragma nounroll
    for (int sub = 0; sub < Spec::kSubblocksPerBlock; ++sub) {
      auto sc_m = esimd::block_load<uint8_t, 32>(s_ptr + 64 + sub * 32, kScale32Props);
      esimd::simd<float, 16> ds = d_f * esimd::simd<float, 16>(sc_m.select<16, 1>(0));
      esimd::simd<float, 16> dm = dmin_f * esimd::simd<float, 16>(sc_m.select<16, 1>(16));
      const esimd::simd<float, 8> ds0 = ds.select<8, 1>(0), ds1 = ds.select<8, 1>(8);
      const esimd::simd<float, 8> dm0 = dm.select<8, 1>(0), dm1 = dm.select<8, 1>(8);
      const uint32_t* sb_w = w_ptr + sub * Spec::kU32PerSubblock;
      const auto hi1 = esimd::block_load<uint32_t, 16>(sb_w + 64, kWeightProps);

      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
      esimd::simd<float, MB> row_xsum = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        auto A = load_a(sub * 2 + h);
#pragma unroll
        for (int r = 0; r < MB; ++r) {
          row_xsum[r] = row_xsum[r] + esimd::reduce<float>(
                                          esimd::simd<float, 16>(A.template select<16, 1>(r * 16)),
                                          std::plus<>{});
        }
        auto w32 = esimd::block_load<uint32_t, 32>(sb_w + h * 32, kWeightProps);
        esimd::simd<sycl::half, 128> B0, B1;
        unpack_k16_to_vnni(w32.select<16, 1>(0), w32.select<16, 1>(16),
                           (h == 0) ? hi1 : esimd::simd<uint32_t, 16>(hi1 >> 16), B0, B1);
        tmp0 = xmx::dpas<8, MB, float>(tmp0, B0, A);
        tmp1 = xmx::dpas<8, MB, float>(tmp1, B1, A);
      }
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        const float xs = static_cast<float>(row_xsum[r]);
        C0.template select<8, 1>(r * 8) += tmp0.template select<8, 1>(r * 8) * ds0 - dm0 * xs;
        C1.template select<8, 1>(r * 8) += tmp1.template select<8, 1>(r * 8) * ds1 - dm1 * xs;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Unified Policy-Parameterized Dense Linear, Verify, Prefill, & Gate+Up Bodies
// ---------------------------------------------------------------------------

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void dense_gemv_slm_body(sycl::nd_item<1> item,
                                      const ::xedeek::DenseQuantLinearParams& p) {
  constexpr int kTileN = 16;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kWgTiles * SPLIT_K * kTileN * sizeof(float));
  int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
  moe_detail::splitk_init_bounds<SPLIT_K, kWgTiles, kSlmBytes>(item, p.num_k_groups, lid, local_nt,
                                                               s, nt, kg_begin, kg_end);

  const auto* x_p = static_cast<const sycl::half*>(p.x);
  const auto* s_p = static_cast<const uint8_t*>(p.scales);
  const bool per_ch =
      std::is_same_v<Policy, MxFp8G32Policy> && ((p.flags & kFlagFp8PerChannel) != 0u);
  esimd::simd<float, kTileN> total_acc = 0.0f;
  if (nt < p.num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * Policy::kU32PerBlk;
    const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * Policy::kScalesPerBlk;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      total_acc += Policy::kgroup_dot16(
          x_p + static_cast<size_t>(kg) * Policy::kGroupSize,
          p.qweight + tile_w_base + static_cast<size_t>(kg) * Policy::kU32PerBlk,
          per_ch ? nullptr : (s_p + tile_s_base + static_cast<size_t>(kg) * Policy::kScalesPerBlk));
    }
  }
  if constexpr (SPLIT_K > 1) {
    if (!fp4::slm_reduce_tile16<SPLIT_K>(lid, local_nt * SPLIT_K, s, total_acc)) return;
  }
  if (nt < p.num_n_tiles) {
    if constexpr (std::is_same_v<Policy, MxFp8G32Policy>) {
      if (per_ch) total_acc *= load_fp8_row_scale16(p.scales, nt);
    }
    store_dense_tile16(total_acc, static_cast<const sycl::half*>(p.bias),
                       static_cast<const sycl::half*>(p.residual_add), p.y, 0u,
                       static_cast<size_t>(nt) * kTileN, p.flags);
  }
}

struct SplitKTileRange {
  int lid;
  int local_nt;
  int split_id;
  int nt;
  int kg_begin;
  int kg_end;
};

template <int SPLIT_K, int kWgTiles, uint32_t kSlmBytes>
ESIMD_INLINE SplitKTileRange init_splitk_tile_range(sycl::nd_item<1> item, int num_k_groups) {
  SplitKTileRange r{};
  moe_detail::splitk_init_bounds<SPLIT_K, kWgTiles, kSlmBytes>(
      item, num_k_groups, r.lid, r.local_nt, r.split_id, r.nt, r.kg_begin, r.kg_end);
  return r;
}

template <typename Policy, int MB, int SPLIT_K>
ESIMD_INLINE void dense_dpas_verify_slm_body(sycl::nd_item<1> item,
                                             const ::xedeek::DenseQuantLinearParams& p) {
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kWgTiles * SPLIT_K * MB * 64u);
  const auto tr = init_splitk_tile_range<SPLIT_K, kWgTiles, kSlmBytes>(item, p.num_k_groups);
  const int active_m = (p.m < MB) ? p.m : MB;
  const bool per_ch =
      std::is_same_v<Policy, MxFp8G32Policy> && ((p.flags & kFlagFp8PerChannel) != 0u);
  esimd::simd<float, MB * 8> C0 = 0.0f, C1 = 0.0f;

  if (tr.nt < p.num_n_tiles && tr.kg_begin < tr.kg_end) {
    const auto* x_p = static_cast<const sycl::half*>(p.x);
    const uint32_t* w_tile =
        p.qweight + static_cast<size_t>(tr.nt) * p.num_k_groups * Policy::kU32PerBlk;
    const uint8_t* s_tile = static_cast<const uint8_t*>(p.scales) +
                            static_cast<size_t>(tr.nt) * p.num_k_groups * Policy::kScalesPerBlk;
    if constexpr (MB == 4) {
      dense_verify_m4_run<Policy::kGroupSize>(
          active_m, tr.kg_begin, tr.kg_end, x_p, p.k, C0, C1,
          [&](auto bn_c, int kg, const sycl::half* const* xp,
              esimd::simd<float, 16>* acc) XEDEEK_ESIMD_LAMBDA {
            Policy::template kgroup_dot16_multi<bn_c.value>(
                xp, w_tile + static_cast<size_t>(kg) * Policy::kU32PerBlk,
                per_ch ? nullptr : (s_tile + static_cast<size_t>(kg) * Policy::kScalesPerBlk), acc);
          });
    } else {
      for (int kg = tr.kg_begin; kg < tr.kg_end; ++kg) {
        const size_t kg_k = static_cast<size_t>(kg) * Policy::kGroupSize;
        auto load_a = [&](int step) XEDEEK_ESIMD_LAMBDA {
          return moe_detail::dpas_load_a_1ks<MB>(x_p, p.k, kg_k + static_cast<size_t>(step) * 16u,
                                                 active_m);
        };
        Policy::template dpas_kgroup_accum<MB>(
            w_tile + static_cast<size_t>(kg) * Policy::kU32PerBlk,
            per_ch ? nullptr : (s_tile + static_cast<size_t>(kg) * Policy::kScalesPerBlk), load_a,
            C0, C1);
      }
    }
  }

  const auto* bias_p = static_cast<const sycl::half*>(p.bias);
  const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
  moe_detail::slm_reduce_dpas_rows<MB, SPLIT_K>(
      tr.lid, tr.local_nt, tr.split_id, tr.nt < p.num_n_tiles, active_m, C0, C1,
      [&](int r, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
        if constexpr (std::is_same_v<Policy, MxFp8G32Policy>) {
          if (per_ch) sum *= load_fp8_row_scale16(p.scales, tr.nt);
        }
        store_dense_tile16(sum, bias_p, res_p, p.y, static_cast<size_t>(r) * p.n,
                           static_cast<size_t>(tr.nt) * 16u, p.flags);
      });
}

template <int kGroupSize>
ESIMD_INLINE void slm_stage_a_8xk(const sycl::half* x_p, int row_id, int k_dim, int kg, int lid) {
  const int a_row_rel = lid >> 1;
  const int half_idx = lid & 1;
  const sycl::half* row_ptr =
      x_p + static_cast<size_t>(row_id) * k_dim + static_cast<size_t>(kg) * kGroupSize;
  if constexpr (kGroupSize == 32) {
    auto a16 = esimd::block_load<sycl::half, 16>(row_ptr + half_idx * 16, kActProps);
    esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((half_idx * 8 + a_row_rel) * 32),
                                           a16);
  } else {
    static_assert(kGroupSize == 256);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int g0 = (half_idx * 4 + c) * 2;
      auto a32 = esimd::block_load<sycl::half, 32>(row_ptr + g0 * 16, kActProps);
      esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((g0 * 8 + a_row_rel) * 32),
                                             a32.select<16, 1>(0));
      esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>(((g0 + 1) * 8 + a_row_rel) * 32),
                                             a32.select<16, 1>(16));
    }
  }
}

template <typename Policy>
ESIMD_INLINE void dense_dpas_prefill_body(sycl::nd_item<2> item,
                                          const ::xedeek::DenseQuantLinearParams& p) {
  constexpr int kTileN = 16;
  esimd::slm_init<Policy::kPrefillSlmBytes>();
  const int m_base = static_cast<int>(item.get_group(0)) * 8;
  const int lid = static_cast<int>(item.get_local_id(1));
  const int nt = static_cast<int>(item.get_group(1)) * kTileN + lid;
  const bool valid_nt = (nt < p.num_n_tiles);
  const int row_in_blk = m_base + (lid >> 1);
  const int a_row_clamped = (row_in_blk < p.m) ? row_in_blk : (p.m - 1);
  const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
  const uint32_t* w_tile = p.qweight + safe_nt * p.num_k_groups * Policy::kU32PerBlk;
  const uint8_t* s_tile =
      static_cast<const uint8_t*>(p.scales) + safe_nt * p.num_k_groups * Policy::kScalesPerBlk;
  const auto* x_p = static_cast<const sycl::half*>(p.x);

  esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
#pragma nounroll
  for (int kg = 0; kg < p.num_k_groups; ++kg) {
    slm_stage_a_8xk<Policy::kGroupSize>(x_p, a_row_clamped, p.k, kg, lid);
    esimd::barrier();
    if (valid_nt) {
      auto load_a = [](int step) XEDEEK_ESIMD_LAMBDA {
        return esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(step) * 256u);
      };
      Policy::template dpas_kgroup_accum<8>(
          w_tile + static_cast<size_t>(kg) * Policy::kU32PerBlk,
          s_tile + static_cast<size_t>(kg) * Policy::kScalesPerBlk, load_a, C0, C1);
    }
    esimd::barrier();
  }

  if (valid_nt) {
    emit_dense_dpas8_rows(C0, C1, p.m, m_base, p.n, nt, p.bias, p.residual_add, p.y, p.flags);
  }
}

ESIMD_INLINE void dense_dpas_prefill_128x128_mxfp8(sycl::nd_item<1> item,
                                                   const ::xedeek::DenseQuantLinearParams& p) {
  const int num_m_wgs = (p.m + 127) / 128;
  const int num_n_wgs = (p.num_n_tiles + 7) / 8;
  const bool per_ch = (p.flags & kFlagFp8PerChannel) != 0u;
  const auto* bias_p = static_cast<const sycl::half*>(p.bias);
  const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
  esimd_quant::dpas_prefill_slm_128x128_kernel<MxFp8PrefillSlmTrait>(
      item, num_m_wgs, num_n_wgs, p.num_n_tiles, p.m, p.k, p.num_k_groups, p.num_k_groups,
      static_cast<const sycl::half*>(p.x), p.qweight,
      per_ch ? nullptr : static_cast<const uint8_t*>(p.scales),
      [&](int row, int my_nt, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
        if (per_ch) sum *= load_fp8_row_scale16(p.scales, my_nt);
        store_dense_tile16(sum, bias_p, res_p, p.y, static_cast<size_t>(row) * p.n,
                           static_cast<size_t>(my_nt) * 16u, p.flags);
      });
}

ESIMD_INLINE void slm_stage_a_8x32_batch4(const sycl::half* x_p, int row_id, int k_dim, int kg0,
                                          int stage_g, int lid) {
  const int a_row_rel = lid >> 1;
  const int half_idx = lid & 1;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < stage_g) {
      const sycl::half* rp =
          x_p + static_cast<size_t>(row_id) * k_dim + static_cast<size_t>(kg0 + g) * 32u;
      auto a16 = esimd::block_load<sycl::half, 16>(rp + half_idx * 16, kActProps);
      esimd::slm_block_store<sycl::half, 16>(
          static_cast<uint32_t>(g) * 512u + static_cast<uint32_t>((half_idx * 8 + a_row_rel) * 32),
          a16);
    }
  }
}

template <typename Policy>
ESIMD_INLINE void dense_gate_up_dpas_body(sycl::nd_item<2> item,
                                          const ::xedeek::DenseQuantLinearParams& p) {
  constexpr int kTileN = 16;
  constexpr int kGroupsPerStage = (Policy::kGroupSize == 32) ? 4 : 1;
  constexpr uint32_t kStageSlmBytes =
      static_cast<uint32_t>(kGroupsPerStage) * Policy::kPrefillSlmBytes;
  esimd::slm_init<kStageSlmBytes>();

  const int m_base = static_cast<int>(item.get_group(0)) * 8;
  const int lid = static_cast<int>(item.get_local_id(1));
  const int nt = static_cast<int>(item.get_group(1)) * kTileN + lid;
  const bool valid_nt = (nt < p.num_n_tiles);
  const int row_in_blk = m_base + (lid >> 1);
  const int a_row_clamped = (row_in_blk < p.m) ? row_in_blk : (p.m - 1);
  const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
  const size_t w_base = safe_nt * p.num_k_groups * Policy::kU32PerBlk;
  const size_t s_base = safe_nt * p.num_k_groups * Policy::kScalesPerBlk;
  const auto* x_p = static_cast<const sycl::half*>(p.x);
  const auto* gs_p = static_cast<const uint8_t*>(p.scales);
  const auto* us_p = static_cast<const uint8_t*>(p.up_scales);
  const bool per_ch =
      std::is_same_v<Policy, MxFp8G32Policy> && ((p.flags & kFlagFp8PerChannel) != 0u);

  esimd::simd<float, 64> G0 = 0.0f, G1 = 0.0f, U0 = 0.0f, U1 = 0.0f;
#pragma nounroll
  for (int kg0 = 0; kg0 < p.num_k_groups; kg0 += kGroupsPerStage) {
    const int rem = p.num_k_groups - kg0;
    const int stage_g = (rem < kGroupsPerStage) ? rem : kGroupsPerStage;
    if constexpr (kGroupsPerStage == 4) {
      slm_stage_a_8x32_batch4(x_p, a_row_clamped, p.k, kg0, stage_g, lid);
    } else {
      slm_stage_a_8xk<Policy::kGroupSize>(x_p, a_row_clamped, p.k, kg0, lid);
    }
    esimd::barrier();
    if (valid_nt) {
      for (int g = 0; g < stage_g; ++g) {
        const uint32_t slm_g_off = static_cast<uint32_t>(g) * Policy::kPrefillSlmBytes;
        auto load_a = [slm_g_off](int step) XEDEEK_ESIMD_LAMBDA {
          return esimd::slm_block_load<sycl::half, 128>(slm_g_off +
                                                        static_cast<uint32_t>(step) * 256u);
        };
        const size_t w_off = w_base + static_cast<size_t>(kg0 + g) * Policy::kU32PerBlk;
        const size_t s_off = s_base + static_cast<size_t>(kg0 + g) * Policy::kScalesPerBlk;
        Policy::template dpas_kgroup_accum<8>(p.qweight + w_off, per_ch ? nullptr : (gs_p + s_off),
                                              load_a, G0, G1);
        Policy::template dpas_kgroup_accum<8>(p.up_qweight + w_off,
                                              per_ch ? nullptr : (us_p + s_off), load_a, U0, U1);
      }
    }
    esimd::barrier();
  }

  if (valid_nt) {
    const int valid_m = ((p.m - m_base) < 8) ? (p.m - m_base) : 8;
    for (int r = 0; r < valid_m; ++r) {
      auto gv = moe_detail::join_dpas_row16(G0, G1, r);
      auto uv = moe_detail::join_dpas_row16(U0, U1, r);
      if constexpr (std::is_same_v<Policy, MxFp8G32Policy>) {
        if (per_ch) {
          gv *= load_fp8_row_scale16(p.scales, nt);
          uv *= load_fp8_row_scale16(p.up_scales, nt);
        }
      }
      const auto gc = esimd::min(esimd::max(gv, -60.0f), 60.0f);
      const auto y = (gv / (1.0f + esimd::exp(-gc))) * uv;
      esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.y) +
                                                 static_cast<size_t>(m_base + r) * p.n +
                                                 static_cast<size_t>(nt) * kTileN,
                                             esimd::simd<sycl::half, kTileN>(y), kStoreProps);
    }
  }
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void dense_gate_up_silu_body(sycl::nd_item<2> item,
                                          const ::xedeek::DenseQuantLinearParams& p) {
  constexpr int kTileN = 16;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kPairBytes = 128u;
  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kWgTiles * SPLIT_K) * kPairBytes>();
  }

  const int row_m = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(1));
  const int local_nt = lid / SPLIT_K;
  const int s = lid - local_nt * SPLIT_K;
  const int nt = static_cast<int>(item.get_group(1)) * kWgTiles + local_nt;
  const int kg_per = (p.num_k_groups + SPLIT_K - 1) / SPLIT_K;
  const int kg_begin = s * kg_per;
  const int kg_end = (kg_begin + kg_per < p.num_k_groups) ? (kg_begin + kg_per) : p.num_k_groups;

  const auto* x_row = static_cast<const sycl::half*>(p.x) + static_cast<size_t>(row_m) * p.k;
  const auto* gs_p = static_cast<const uint8_t*>(p.scales);
  const auto* us_p = static_cast<const uint8_t*>(p.up_scales);
  const bool per_ch =
      std::is_same_v<Policy, MxFp8G32Policy> && ((p.flags & kFlagFp8PerChannel) != 0u);
  esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;

  if (nt < p.num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * Policy::kU32PerBlk;
    const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * Policy::kScalesPerBlk;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_kg = x_row + static_cast<size_t>(kg) * Policy::kGroupSize;
      const size_t w_off = tile_w_base + static_cast<size_t>(kg) * Policy::kU32PerBlk;
      const size_t s_off = tile_s_base + static_cast<size_t>(kg) * Policy::kScalesPerBlk;
      gate_acc += Policy::kgroup_dot16(x_kg, p.qweight + w_off, per_ch ? nullptr : (gs_p + s_off));
      up_acc += Policy::kgroup_dot16(x_kg, p.up_qweight + w_off, per_ch ? nullptr : (us_p + s_off));
    }
  }

  if constexpr (SPLIT_K > 1) {
    esimd::simd<float, 32> pair_v;
    pair_v.select<16, 1>(0) = gate_acc;
    pair_v.select<16, 1>(16) = up_acc;
    esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid) * kPairBytes, pair_v);
    esimd::barrier();
    if (s != 0) return;
    const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * kPairBytes;
#pragma unroll
    for (int ks = 1; ks < SPLIT_K; ++ks) {
      auto other =
          esimd::slm_block_load<float, 32>(base_off + static_cast<uint32_t>(ks) * kPairBytes);
      gate_acc += other.select<16, 1>(0);
      up_acc += other.select<16, 1>(16);
    }
  }

  if (nt < p.num_n_tiles) {
    if constexpr (std::is_same_v<Policy, MxFp8G32Policy>) {
      if (per_ch) {
        gate_acc *= load_fp8_row_scale16(p.scales, nt);
        up_acc *= load_fp8_row_scale16(p.up_scales, nt);
      }
    }
    const auto gc = esimd::min(esimd::max(gate_acc, -60.0f), 60.0f);
    const auto y = (gate_acc / (1.0f + esimd::exp(-gc))) * up_acc;
    esimd::block_store<sycl::half, kTileN>(
        static_cast<sycl::half*>(p.y) + static_cast<size_t>(row_m) * p.n + nt * kTileN,
        esimd::simd<sycl::half, kTileN>(y), kStoreProps);
  }
}

// ---------------------------------------------------------------------------
// Native MXFP8_G32 MoE Trait & Grouped Verify / XMX Bodies (reuses MxFp8G32Policy)
// ---------------------------------------------------------------------------

struct MxFp8MoeTrait {
  using ScaleT = uint8_t;
  static constexpr int kTileN = Mxfp8G32Spec::kTileN;
  static constexpr int kGroup = Mxfp8G32Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = Mxfp8G32Spec::kU32PerTileGroup;
  static constexpr size_t kScalesPerBlk = Mxfp8G32Spec::kScaleU8PerTileGroup;
  static constexpr bool kHasBias = false;
  static constexpr bool kHasGlobalScales = false;
  static constexpr bool kUseStoreProps = true;

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x, const uint32_t* w,
                                                          const uint8_t* s) {
    return MxFp8G32Policy::kgroup_dot16(x, w, s);
  }

  ESIMD_INLINE static void kgroup_dot16_pair(const sycl::half* x, const uint32_t* gw,
                                             const uint32_t* uw, const uint8_t* gs,
                                             const uint8_t* us, esimd::simd<float, 16>& g_acc,
                                             esimd::simd<float, 16>& u_acc) {
    g_acc += MxFp8G32Policy::kgroup_dot16(x, gw, gs);
    u_acc += MxFp8G32Policy::kgroup_dot16(x, uw, us);
  }

  ESIMD_INLINE static esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                           esimd::simd<float, 16> u, float p0,
                                                           float p1) {
    return moe_detail::eval_swiglu16(g, u, p0, p1);
  }
};

struct Mxfp8GroupedPlanes {
  const uint32_t* qw;
  const uint8_t* sc;
  size_t w_ts;
  size_t s_ts;
};

ESIMD_INLINE Mxfp8GroupedPlanes load_mxfp8_slot_planes(const uint32_t* experts_qw,
                                                       size_t expert_qw_stride,
                                                       const uint8_t* experts_sc,
                                                       size_t expert_sc_stride, int32_t slot,
                                                       int num_k_groups) {
  return {
      moe_detail::expert_plane(experts_qw, slot, expert_qw_stride),
      moe_detail::expert_plane(experts_sc, slot, expert_sc_stride),
      static_cast<size_t>(num_k_groups) * MxFp8G32Policy::kU32PerBlk,
      static_cast<size_t>(num_k_groups) * MxFp8G32Policy::kScalesPerBlk,
  };
}

ESIMD_INLINE void store_mxfp8_pair_tile(sycl::half* out_mat, int32_t pair_id, int out_dim, int nt,
                                        esimd::simd<sycl::half, 16> vals) {
  esimd::block_store<sycl::half, 16>(
      out_mat + static_cast<size_t>(pair_id) * out_dim + static_cast<size_t>(nt) * 16u, vals,
      kStoreProps);
}

template <bool kIsGateUp>
ESIMD_INLINE void moe_mxfp8_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, const int32_t* group_in_ids, const int32_t* group_pair_ids,
    const float* group_tok_wts, int num_tiles, int num_k_groups, int group_stride, int out_dim,
    int k_dim, const sycl::half* x_p, const uint32_t* experts_qw, size_t expert_qw_stride,
    const uint8_t* experts_sc, size_t expert_sc_stride, sycl::half* out_mat, float gate_cap,
    float up_cap) {
  constexpr int kGroupsPerStage = 4;
  esimd::slm_init<static_cast<uint32_t>(kGroupsPerStage) * MxFp8G32Policy::kPrefillSlmBytes>();

  int g = 0, cnt = 0, lid = 0, nt = 0, safe_nt = 0;
  int32_t slot = -1;
  bool valid_nt = false;
  if (!moe_detail::grouped_xmx_header<16>(item, wgs_per_group, group_slots, group_tok_cnt,
                                          num_tiles, g, slot, cnt, lid, nt, valid_nt, safe_nt)) {
    return;
  }

  const auto pl = load_mxfp8_slot_planes(experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                                         slot, num_k_groups);
  const size_t base_tile = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt);
  const size_t g_off = static_cast<size_t>(g) * group_stride;
  const int32_t* g_in = group_in_ids + g_off;
  const int32_t* g_pairs = group_pair_ids + g_off;
  const float* g_wts = kIsGateUp ? nullptr : (group_tok_wts + g_off);

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[((lid >> 1) < valid_m) ? (tok_base + (lid >> 1)) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kg0 = 0; kg0 < num_k_groups; kg0 += kGroupsPerStage) {
      const int rem = num_k_groups - kg0;
      const int stage_g = (rem < kGroupsPerStage) ? rem : kGroupsPerStage;
      slm_stage_a_8x32_batch4(x_p, a_row, k_dim, kg0, stage_g, lid);
      esimd::barrier();
      if (valid_nt) {
        for (int sg = 0; sg < stage_g; ++sg) {
          const uint32_t slm_off = static_cast<uint32_t>(sg) * MxFp8G32Policy::kPrefillSlmBytes;
          auto load_a = [slm_off](int step) XEDEEK_ESIMD_LAMBDA {
            return esimd::slm_block_load<sycl::half, 128>(slm_off +
                                                          static_cast<uint32_t>(step) * 256u);
          };
          const size_t w_kg = static_cast<size_t>(kg0 + sg) * MxFp8G32Policy::kU32PerBlk;
          const size_t s_kg = static_cast<size_t>(kg0 + sg) * MxFp8G32Policy::kScalesPerBlk;
          MxFp8G32Policy::dpas_kgroup_accum<8>(pl.qw + base_tile * pl.w_ts + w_kg,
                                               pl.sc + base_tile * pl.s_ts + s_kg, load_a, c0_0,
                                               c0_1);
          if constexpr (kIsGateUp) {
            MxFp8G32Policy::dpas_kgroup_accum<8>(pl.qw + (base_tile + 1u) * pl.w_ts + w_kg,
                                                 pl.sc + (base_tile + 1u) * pl.s_ts + s_kg, load_a,
                                                 c1_0, c1_1);
          }
        }
      }
      esimd::barrier();
    }
    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        const auto row0 = moe_detail::join_dpas_row16(c0_0, c0_1, r);
        const esimd::simd<sycl::half, 16> out_v =
            kIsGateUp ? moe_detail::eval_swiglu16(row0, moe_detail::join_dpas_row16(c1_0, c1_1, r),
                                                  gate_cap, up_cap)
                      : esimd::simd<sycl::half, 16>(row0 * g_wts[tok_base + r]);
        store_mxfp8_pair_tile(out_mat, g_pairs[tok_base + r], out_dim, nt, out_v);
      }
    }
  }
}

template <bool kIsGateUp, int SPLIT_K>
ESIMD_INLINE void moe_mxfp8_grouped_verify_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, const int32_t* group_in_ids, const int32_t* group_pair_ids,
    const float* group_tok_wts, int num_tiles, int num_k_groups, int group_stride, int out_dim,
    int k_dim, const sycl::half* x_p, const uint32_t* experts_qw, size_t expert_qw_stride,
    const uint8_t* experts_sc, size_t expert_sc_stride, sycl::half* out_mat, float gate_cap,
    float up_cap) {
  auto init_lut = [](int) XEDEEK_ESIMD_LAMBDA {};

  auto accum_single_gu = [&](int32_t slot, int nt, const sycl::half* x0, int kg_begin, int kg_end,
                             esimd::simd<float, 16>& g_acc,
                             esimd::simd<float, 16>& u_acc) XEDEEK_ESIMD_LAMBDA {
    const auto pl = load_mxfp8_slot_planes(experts_qw, expert_qw_stride, experts_sc,
                                           expert_sc_stride, slot, num_k_groups);
    const size_t base_tile = static_cast<size_t>(2 * nt);
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_kg = x0 + static_cast<size_t>(kg) * 32u;
      const size_t w_kg = static_cast<size_t>(kg) * MxFp8G32Policy::kU32PerBlk;
      const size_t s_kg = static_cast<size_t>(kg) * MxFp8G32Policy::kScalesPerBlk;
      MxFp8MoeTrait::kgroup_dot16_pair(x_kg, pl.qw + base_tile * pl.w_ts + w_kg,
                                       pl.qw + (base_tile + 1u) * pl.w_ts + w_kg,
                                       pl.sc + base_tile * pl.s_ts + s_kg,
                                       pl.sc + (base_tile + 1u) * pl.s_ts + s_kg, g_acc, u_acc);
    }
  };

  auto accum_branch = [&](auto bn_c, int32_t slot, int nt, int branch,
                          const sycl::half* const* x_ptrs, int kg_begin, int kg_end,
                          esimd::simd<float, 16>* acc) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    const auto pl = load_mxfp8_slot_planes(experts_qw, expert_qw_stride, experts_sc,
                                           expert_sc_stride, slot, num_k_groups);
    const size_t tile_idx = kIsGateUp ? (static_cast<size_t>(2 * nt) + static_cast<size_t>(branch))
                                      : static_cast<size_t>(nt);
    const uint32_t* tw = pl.qw + tile_idx * pl.w_ts;
    const uint8_t* ts = pl.sc + tile_idx * pl.s_ts;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t k_off = static_cast<size_t>(kg) * 32u;
      const sycl::half* xp[kBn];
#pragma unroll
      for (int r = 0; r < kBn; ++r) xp[r] = x_ptrs[r] + k_off;
      MxFp8G32Policy::kgroup_dot16_multi<kBn>(xp, tw + kg * MxFp8G32Policy::kU32PerBlk,
                                              ts + kg * MxFp8G32Policy::kScalesPerBlk, acc);
    }
  };

  auto emit_gu = [&](int32_t, int nt, int32_t pair_id, esimd::simd<float, 16> g_sum,
                     esimd::simd<float, 16> u_sum) XEDEEK_ESIMD_LAMBDA {
    store_mxfp8_pair_tile(out_mat, pair_id, out_dim, nt,
                          moe_detail::eval_swiglu16(g_sum, u_sum, gate_cap, up_cap));
  };

  auto emit_dn = [&](int32_t, int nt, int g, int tok_idx, int32_t pair_id,
                     esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
    const float w = group_tok_wts[static_cast<size_t>(g) * group_stride + tok_idx];
    store_mxfp8_pair_tile(out_mat, pair_id, out_dim, nt, esimd::simd<sycl::half, 16>(sum * w));
  };

  moe_detail::moe_grouped_verify_skeleton<SPLIT_K, kIsGateUp, 0u>(
      item, wgs_per_group, group_slots, group_tok_cnt, group_in_ids, group_pair_ids, group_stride,
      num_tiles, num_k_groups, k_dim, x_p, init_lut, accum_single_gu, accum_branch, emit_gu,
      emit_dn);
}

}  // namespace xedeek::kernels::dense_quant
