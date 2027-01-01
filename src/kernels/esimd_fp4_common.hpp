#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"
#include "kernels/esimd_moe_dispatch.hpp"

namespace xedeek::kernels::fp4 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

inline constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;
inline constexpr auto kWeightStreamProps = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kWeightUncachedProps = xedeek::esimd_lsc::kLoadUncached64;
inline constexpr auto kMxScale32Props = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kMxScale16Props = xedeek::esimd_lsc::kLoadCached16;
inline constexpr auto kNvScale64Props = xedeek::esimd_lsc::kLoadStream64;

// Bit-exact branchless E2M1 nibble (low 4 bits of uint16_t) -> FP16 (SIMD32).
ESIMD_INLINE esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

// Bit-exact branchless UE8M0 scale -> FP32 (SIMD16).
ESIMD_INLINE esimd::simd<float, 16> decode_ue8m0_to_f32(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint32_t, 16> u = raw;
  esimd::simd<uint32_t, 16> bits = u << 23;
  bits.merge(uint32_t(0x00400000u), u == uint32_t(0u));
  bits.merge(uint32_t(0u), u == uint32_t(0xFFu));
  return bits.bit_cast_view<float>();
}

// Bit-exact branchless OCP FP8_E4M3FN -> IEEE-754 binary16 decoder (FTZ-safe).
ESIMD_INLINE esimd::simd<sycl::half, 16> decode_fp8_e4m3_to_f16(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint16_t, 16> u = raw;
  esimd::simd<uint16_t, 16> sign = (u & uint16_t(0x0080u)) << 8;
  esimd::simd<uint16_t, 16> mag = u & uint16_t(0x007Fu);
  esimd::simd<uint16_t, 16> norm_bits = sign | ((mag << 7) + uint16_t(0x2000u));
  esimd::simd<sycl::half, 16> res = norm_bits.bit_cast_view<sycl::half>();
  esimd::simd<sycl::half, 16> sub_f = esimd::simd<sycl::half, 16>(mag) * sycl::half(1.0f / 512.0f);
  esimd::simd<uint16_t, 16> sub_u = sub_f.bit_cast_view<uint16_t>() | sign;
  res.merge(sub_u.bit_cast_view<sycl::half>(), mag < uint16_t(8u));
  return res;
}

// Unscaled 16-element K-group E2M1 dot product across 16 output channels for BN rows.
template <int BN>
ESIMD_INLINE void fp4_g16_unscaled_dot16_multi(esimd::simd<uint32_t, 16> w_sub0,
                                               esimd::simd<uint32_t, 16> w_sub1,
                                               const esimd::simd<float, 16> (&xf)[BN],
                                               esimd::simd<float, 16> (&out)[BN]) {
  esimd::simd<uint16_t, 32> lo_pair, hi_pair;
  esimd_quant::deinterleave_u16_pair(w_sub0, w_sub1, lo_pair, hi_pair);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto w_lo = decode_e2m1_nib32_to_f16(lo_pair);
    const esimd::simd<float, 16> w0 = w_lo.select<16, 1>(0);
    const esimd::simd<float, 16> w1 = w_lo.select<16, 1>(16);
    const auto w_hi = decode_e2m1_nib32_to_f16(hi_pair);
    const esimd::simd<float, 16> w2 = w_hi.select<16, 1>(0);
    const esimd::simd<float, 16> w3 = w_hi.select<16, 1>(16);
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      out[r] += w0 * static_cast<float>(xf[r][j]) + w1 * static_cast<float>(xf[r][j + 8]) +
                w2 * static_cast<float>(xf[r][j + 4]) + w3 * static_cast<float>(xf[r][j + 12]);
    }
    if (j < 3) {
      lo_pair >>= 4;
      hi_pair >>= 4;
    }
  }
}

// Unscaled 16-element K-group E2M1 dot product across 16 output channels.
ESIMD_INLINE esimd::simd<float, 16> fp4_g16_unscaled_dot16(esimd::simd<uint32_t, 16> w_sub0,
                                                           esimd::simd<uint32_t, 16> w_sub1,
                                                           const esimd::simd<float, 16>& xf) {
  esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
  esimd::simd<uint16_t, 32> lo_pair, hi_pair;
  esimd_quant::deinterleave_u16_pair(w_sub0, w_sub1, lo_pair, hi_pair);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    auto w_lo = decode_e2m1_nib32_to_f16(lo_pair);
    acc0 += esimd::simd<float, 16>(w_lo.select<16, 1>(0)) * static_cast<float>(xf[j]);
    acc1 += esimd::simd<float, 16>(w_lo.select<16, 1>(16)) * static_cast<float>(xf[j + 8]);
    auto w_hi = decode_e2m1_nib32_to_f16(hi_pair);
    acc0 += esimd::simd<float, 16>(w_hi.select<16, 1>(0)) * static_cast<float>(xf[j + 4]);
    acc1 += esimd::simd<float, 16>(w_hi.select<16, 1>(16)) * static_cast<float>(xf[j + 12]);
    if (j < 3) {
      lo_pair >>= 4;
      hi_pair >>= 4;
    }
  }
  return acc0 + acc1;
}

template <bool kScaled>
ESIMD_INLINE void unpack_fp4_g16_to_vnni(esimd::simd<uint32_t, 32> w32,
                                         const esimd::simd<sycl::half, 16>& scale_h,
                                         esimd::simd<sycl::half, 128>& B0,
                                         esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<sycl::half, 32> scale_pair;
  if constexpr (kScaled) {
    scale_pair.select<16, 2>(0) = scale_h;
    scale_pair.select<16, 2>(1) = scale_h;
  }
  esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    auto p16 = w32.select<16, 1>(half_sub * 16).bit_cast_view<uint16_t>();
    const esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    const esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
#pragma unroll
      for (int byte = 0; byte < 2; ++byte) {
        const esimd::simd<uint16_t, 16> s_b =
            (byte == 0) ? src : esimd::simd<uint16_t, 16>(src >> 8);
        esimd::simd<uint16_t, 32> nib;
        nib.select<16, 2>(0) = s_b;
        nib.select<16, 2>(1) = s_b >> 4;
        auto pair = decode_e2m1_nib32_to_f16(nib);
        if constexpr (kScaled) pair *= scale_pair;
        auto p_u32 = pair.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
        B1_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
      }
    }
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

ESIMD_INLINE void slm_stage_a_8x64(const sycl::half* src_mat, int32_t row_id, int k_dim, int kb,
                                   int a_col_off, int g_base, int a_row_rel) {
  auto a32 = esimd::block_load<sycl::half, 32>(
      src_mat + static_cast<size_t>(row_id) * k_dim + static_cast<size_t>(kb) * 64u + a_col_off,
      kActProps);
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(0));
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(16));
}

// Shared clamped/unclamped squared-ReLU helper from esimd_moe_unpack.hpp.
using moe_detail::clamped_relu2_16;

template <int kStrides>
ESIMD_INLINE bool slm_reduce_tile16(int lid, int group_base_tid, int lane_in_group,
                                    esimd::simd<float, 16>& val) {
  esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid) * 64u, val);
  esimd::barrier();
  if (lane_in_group != 0) return false;
  val = moe_detail::slm_reduce_splitk_vec16<kStrides>(static_cast<uint32_t>(group_base_tid) * 64u,
                                                      64u);
  return true;
}

ESIMD_INLINE void store_nvfp4_tile16(esimd::simd<float, 16> sum, float global_scale,
                                     const sycl::half* residual_add, sycl::half* y,
                                     size_t out_off) {
  sum *= global_scale;
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
  }
  esimd::block_store<sycl::half, 16>(y + out_off, esimd::simd<sycl::half, 16>(sum), kStoreProps);
}

// ---------------------------------------------------------------------------
// C++20 Constexpr FP4 Policy Structs (`MxFp4Policy` & `NvFp4Policy`)
// ---------------------------------------------------------------------------

template <typename Derived, typename SpecT, size_t kScalesPerKbVal, bool kHasBiasVal,
          bool kHasGlobalScalesVal, int kDownExpertThreadsVal>
struct Fp4PolicyBase {
  using Spec = SpecT;
  using ScaleT = uint8_t;
  static constexpr int kGroup = 64;
  static constexpr size_t kU32PerBlk = 128u;
  static constexpr size_t kScalesPerBlk = kScalesPerKbVal;
  static constexpr size_t kScalesPerKb = kScalesPerKbVal;
  static constexpr bool kHasBias = kHasBiasVal;
  static constexpr bool kHasGlobalScales = kHasGlobalScalesVal;
  static constexpr bool kUseStoreProps = true;
  static constexpr int kDownExpertThreads = kDownExpertThreadsVal;

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr) {
    auto x_h = esimd::block_load<sycl::half, 64>(x_ptr, kActProps);
    return Derived::kblk64_dot16_uncached(w_ptr, s_ptr, x_h);
  }

  ESIMD_INLINE static void kgroup_dot16_pair(const sycl::half* x_ptr, const uint32_t* gw_ptr,
                                             const uint32_t* uw_ptr, const uint8_t* gs_ptr,
                                             const uint8_t* us_ptr,
                                             esimd::simd<float, 16>& gate_acc,
                                             esimd::simd<float, 16>& up_acc) {
    auto x_h = esimd::block_load<sycl::half, 64>(x_ptr, kActProps);
    gate_acc += Derived::kblk64_dot16_uncached(gw_ptr, gs_ptr, x_h);
    up_acc += Derived::kblk64_dot16_uncached(uw_ptr, us_ptr, x_h);
  }

  ESIMD_INLINE static esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                           esimd::simd<float, 16> u, float p0,
                                                           float p1) {
    return esimd::simd<sycl::half, 16>(Derived::swiglu(g, u, p0, p1));
  }
};

struct MxFp4Policy : Fp4PolicyBase<MxFp4Policy, Mxfp4G32Spec, 32u, true, false, 4> {
  static constexpr int gu_wg_tiles(int split_k) noexcept {
    return (split_k == 1) ? 16 : (split_k == 2 ? 8 : 4);
  }
  static constexpr int down_wg_tiles(int split_k) noexcept { return (split_k <= 2) ? 2 : 1; }

  ESIMD_INLINE static void dpas_g32_accum(const uint32_t* w64_ptr, const uint8_t* sc16_ptr,
                                          const esimd::simd<sycl::half, 128>& A0,
                                          const esimd::simd<sycl::half, 128>& A1,
                                          esimd::simd<float, 64>& C0, esimd::simd<float, 64>& C1) {
    auto sf = decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(sc16_ptr, kMxScale16Props));
    const esimd::simd<float, 8> sf0 = sf.select<8, 1>(0), sf1 = sf.select<8, 1>(8);
    const esimd::simd<sycl::half, 16> unused_sc = sycl::half(1.0f);
    esimd::simd<float, 64> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      esimd::simd<sycl::half, 128> B0, B1;
      unpack_fp4_g16_to_vnni<false>(
          esimd::block_load<uint32_t, 32>(w64_ptr + p * 32, kWeightUncachedProps), unused_sc, B0,
          B1);
      const auto& A = (p == 0) ? A0 : A1;
      tmp0 = xmx::dpas<8, 8, float>(tmp0, B0, A);
      tmp1 = xmx::dpas<8, 8, float>(tmp1, B1, A);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      C0.select<8, 1>(r * 8) += tmp0.select<8, 1>(r * 8) * sf0;
      C1.select<8, 1>(r * 8) += tmp1.select<8, 1>(r * 8) * sf1;
    }
  }

  template <int BN>
  ESIMD_INLINE static void kblk64_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              esimd::simd<float, 16>* acc) {
    auto sc32 = esimd::block_load<uint8_t, 32>(s_ptr, kMxScale32Props);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + g * 64, kWeightUncachedProps);
      const auto sf = decode_ue8m0_to_f32(sc32.select<16, 1>(g * 16));
      esimd::simd<float, 16> grp[BN];
      esimd::simd<float, 16> xf[BN];
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        grp[r] = 0.0f;
        xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + g * 32, kActProps);
      }
      fp4_g16_unscaled_dot16_multi<BN>(w64.select<16, 1>(0), w64.select<16, 1>(16), xf, grp);
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + g * 32 + 16, kActProps);
      }
      fp4_g16_unscaled_dot16_multi<BN>(w64.select<16, 1>(32), w64.select<16, 1>(48), xf, grp);
#pragma unroll
      for (int r = 0; r < BN; ++r) acc[r] += grp[r] * sf;
    }
  }

  ESIMD_INLINE static esimd::simd<float, 16> kblk64_dot16_uncached(
      const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
    auto sc32 = esimd::block_load<uint8_t, 32>(s_ptr, kMxScale32Props);
    esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + g * 64, kWeightUncachedProps);
      const auto sf = decode_ue8m0_to_f32(sc32.select<16, 1>(g * 16));
      const esimd::simd<float, 16> xf0 = x_h.select<16, 1>(g * 32);
      const esimd::simd<float, 16> xf1 = x_h.select<16, 1>(g * 32 + 16);
      sum += (fp4_g16_unscaled_dot16(w64.select<16, 1>(0), w64.select<16, 1>(16), xf0) +
              fp4_g16_unscaled_dot16(w64.select<16, 1>(32), w64.select<16, 1>(48), xf1)) *
             sf;
    }
    return sum;
  }

  template <bool kIsGateUp>
  ESIMD_INLINE static void dpas_kblk64(const uint32_t* w0, const uint8_t* s0, const uint32_t* w1,
                                       const uint8_t* s1, esimd::simd<float, 64>& c0_0,
                                       esimd::simd<float, 64>& c0_1, esimd::simd<float, 64>& c1_0,
                                       esimd::simd<float, 64>& c1_1) {
#pragma nounroll
    for (int grp = 0; grp < 2; ++grp) {
      const auto A0 = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2) * 256u);
      const auto A1 =
          esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2 + 1) * 256u);
      dpas_g32_accum(w0 + grp * 64, s0 + grp * 16, A0, A1, c0_0, c0_1);
      if constexpr (kIsGateUp) {
        dpas_g32_accum(w1 + grp * 64, s1 + grp * 16, A0, A1, c1_0, c1_1);
      }
    }
  }

  ESIMD_INLINE static esimd::simd<float, 16> swiglu(esimd::simd<float, 16> g_sum,
                                                    esimd::simd<float, 16> u_sum, float alpha,
                                                    float limit) {
    if (limit > 0.0f) {
      g_sum = esimd::min(g_sum, limit);
      u_sum = esimd::min(esimd::max(u_sum, -limit), limit);
      const auto ag = esimd::min(esimd::max(g_sum * alpha, -60.0f), 60.0f);
      return (u_sum + 1.0f) * (g_sum / (1.0f + esimd::exp(-ag)));
    }
    const auto gc = esimd::min(esimd::max(g_sum, -60.0f), 60.0f);
    return (g_sum / (1.0f + esimd::exp(-gc))) * u_sum;
  }
};

struct NvFp4Policy : Fp4PolicyBase<NvFp4Policy, Nvfp4G16Spec, 64u, false, true, 8> {
  static constexpr int gu_wg_tiles(int split_k) noexcept {
    return (split_k == 1) ? 32 : (16 / split_k);
  }
  static constexpr int down_wg_tiles(int split_k) noexcept { return (split_k == 1) ? 2 : 1; }

  template <bool UNCACHED_W = false>
  ESIMD_INLINE static esimd::simd<float, 16> kblk64_dot16(const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr,
                                                          esimd::simd<sycl::half, 64>& x_h) {
    auto sc64 = esimd::block_load<uint8_t, 64>(s_ptr, kNvScale64Props);
    esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      auto w64 = UNCACHED_W ? esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kWeightUncachedProps)
                            : esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kWeightStreamProps);
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const int g = hb * 2 + gi;
        const esimd::simd<float, 16> sf = decode_fp8_e4m3_to_f16(sc64.select<16, 1>(g * 16));
        const esimd::simd<float, 16> xf = x_h.select<16, 1>(g * 16);
        sum += fp4_g16_unscaled_dot16(w64.select<16, 1>(gi * 32), w64.select<16, 1>(gi * 32 + 16),
                                      xf) *
               sf;
      }
    }
    return sum;
  }

  template <int BN>
  ESIMD_INLINE static void kblk64_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              esimd::simd<float, 16>* acc) {
    auto sc64 = esimd::block_load<uint8_t, 64>(s_ptr, kNvScale64Props);
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kWeightUncachedProps);
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const int g = hb * 2 + gi;
        const esimd::simd<float, 16> sf = decode_fp8_e4m3_to_f16(sc64.select<16, 1>(g * 16));
        esimd::simd<float, 16> grp[BN];
        esimd::simd<float, 16> xf[BN];
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          grp[r] = 0.0f;
          xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + g * 16, kActProps);
        }
        fp4_g16_unscaled_dot16_multi<BN>(w64.select<16, 1>(gi * 32),
                                         w64.select<16, 1>(gi * 32 + 16), xf, grp);
#pragma unroll
        for (int r = 0; r < BN; ++r) acc[r] += grp[r] * sf;
      }
    }
  }

  ESIMD_INLINE static esimd::simd<float, 16> kblk64_dot16_uncached(
      const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
    return kblk64_dot16<true>(w_ptr, s_ptr, x_h);
  }

  template <int MB, bool UNCACHED_W>
  ESIMD_INLINE static void dpas_g16_accum(const uint32_t* w32_ptr, const uint8_t* sc16_ptr,
                                          const esimd::simd<sycl::half, MB * 16>& A,
                                          esimd::simd<float, MB * 8>& C0,
                                          esimd::simd<float, MB * 8>& C1) {
    const auto w32 = UNCACHED_W ? esimd::block_load<uint32_t, 32>(w32_ptr, kWeightUncachedProps)
                                : esimd::block_load<uint32_t, 32>(w32_ptr, kWeightStreamProps);
    const auto scale_h =
        decode_fp8_e4m3_to_f16(esimd::block_load<uint8_t, 16>(sc16_ptr, kActProps));
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_fp4_g16_to_vnni<true>(w32, scale_h, B0, B1);
    C0 = xmx::dpas<8, MB, float>(C0, B0, A);
    C1 = xmx::dpas<8, MB, float>(C1, B1, A);
  }

  template <bool kIsGateUp>
  ESIMD_INLINE static void dpas_kblk64(const uint32_t* w0, const uint8_t* s0, const uint32_t* w1,
                                       const uint8_t* s1, esimd::simd<float, 64>& c0_0,
                                       esimd::simd<float, 64>& c0_1, esimd::simd<float, 64>& c1_0,
                                       esimd::simd<float, 64>& c1_1) {
#pragma nounroll
    for (int grp = 0; grp < 4; ++grp) {
      const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp) * 256u);
      dpas_g16_accum<8, true>(w0 + grp * 32, s0 + grp * 16, A, c0_0, c0_1);
      if constexpr (kIsGateUp) {
        dpas_g16_accum<8, true>(w1 + grp * 32, s1 + grp * 16, A, c1_0, c1_1);
      }
    }
  }

  ESIMD_INLINE static esimd::simd<float, 16> swiglu(esimd::simd<float, 16> g_raw,
                                                    esimd::simd<float, 16> u_sum, float gate_cap,
                                                    float up_cap) {
    return moe_detail::inkling_swiglu16(g_raw, u_sum, gate_cap, up_cap);
  }
};

// ---------------------------------------------------------------------------
// Policy-Parameterized Host POD Builders (zero copy-paste between MX/NVFP4)
// ---------------------------------------------------------------------------

template <typename Policy>
inline ::xedeek::MoeM1GateUpParams make_moe_m1_gu_params(
    const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const sycl::half* experts_bias,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float p0, float p1, bool is_single_branch = false) {
  const int rows = is_single_branch ? inter : (2 * inter);
  const int num_tiles = inter / Policy::Spec::kTileN;
  return ::xedeek::MoeM1GateUpParams{
      x,
      experts_qw,
      experts_sc,
      Policy::kHasGlobalScales ? experts_global_scales : nullptr,
      Policy::kHasBias ? experts_bias : nullptr,
      active_expert_ids,
      out_mid,
      Policy::Spec::qweight_u32_count(rows, hidden),
      Policy::Spec::scale_u8_count(rows, hidden),
      Policy::kHasBias ? static_cast<uint64_t>(rows) : 0u,
      num_tiles,
      num_active * num_tiles,
      hidden / Policy::Spec::kKBlock,
      0,
      inter,
      p0,
      p1,
      0u,
  };
}

template <typename Policy>
inline ::xedeek::MoeM1DownAccumParams make_moe_m1_dn_params(
    const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const sycl::half* experts_bias,
    const int32_t* active_expert_ids, const float* active_expert_weights, sycl::half* y,
    int num_active, int hidden, int inter, const sycl::half* residual_add) {
  return ::xedeek::MoeM1DownAccumParams{
      x_mid,
      experts_qw,
      experts_sc,
      Policy::kHasGlobalScales ? experts_global_scales : nullptr,
      Policy::kHasBias ? experts_bias : nullptr,
      active_expert_ids,
      active_expert_weights,
      residual_add,
      y,
      Policy::Spec::qweight_u32_count(hidden, inter),
      Policy::Spec::scale_u8_count(hidden, inter),
      inter / Policy::Spec::kKBlock,
      0,
      hidden / Policy::Spec::kTileN,
      num_active,
      hidden,
      inter,
  };
}

template <typename Policy>
inline ::xedeek::MoeGroupedGateUpParams make_moe_grp_gu_params(
    const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const sycl::half* experts_bias, const int32_t* group_slots,
    const int32_t* group_tok_cnt, const int32_t* group_tok_ids, const int32_t* group_pair_ids,
    sycl::half* out_mid, int num_groups, int group_stride, int inter, int hidden, float p0,
    float p1, bool is_single_branch = false) {
  const int rows = is_single_branch ? inter : (2 * inter);
  const int num_tiles = inter / Policy::Spec::kTileN;
  const int wgs_per_group = (num_tiles + 15) / 16;
  return ::xedeek::MoeGroupedGateUpParams{
      x,
      experts_qw,
      experts_sc,
      Policy::kHasGlobalScales ? experts_global_scales : nullptr,
      Policy::kHasBias ? experts_bias : nullptr,
      group_slots,
      group_tok_cnt,
      group_tok_ids,
      group_pair_ids,
      out_mid,
      Policy::Spec::qweight_u32_count(rows, hidden),
      Policy::Spec::scale_u8_count(rows, hidden),
      Policy::kHasBias ? static_cast<uint64_t>(rows) : 0u,
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_tiles,
      hidden / Policy::Spec::kKBlock,
      0,
      inter,
      hidden,
      p0,
      p1,
  };
}

template <typename Policy>
inline ::xedeek::MoeGroupedDownStage1Params make_moe_grp_dn_params(
    const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const sycl::half* experts_bias, const int32_t* group_slots,
    const int32_t* group_tok_cnt, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* pair_out_half, int num_groups, int group_stride, int hidden, int inter) {
  const int num_n_tiles = hidden / Policy::Spec::kTileN;
  const int wgs_per_group = (num_n_tiles + 15) / 16;
  return ::xedeek::MoeGroupedDownStage1Params{
      x_mid,
      experts_qw,
      experts_sc,
      Policy::kHasGlobalScales ? experts_global_scales : nullptr,
      Policy::kHasBias ? experts_bias : nullptr,
      group_slots,
      group_tok_cnt,
      group_pair_ids,
      group_tok_wts,
      pair_out_half,
      Policy::Spec::qweight_u32_count(hidden, inter),
      Policy::Spec::scale_u8_count(hidden, inter),
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_n_tiles,
      inter / Policy::Spec::kKBlock,
      0,
      hidden,
      inter,
  };
}

// ---------------------------------------------------------------------------
// Policy-Parameterized ESIMD Device Bodies
// ---------------------------------------------------------------------------

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_fp4_gate_up_m1_body(sycl::nd_item<1> item,
                                          const ::xedeek::MoeM1GateUpParams& p) {
  constexpr int kWgTiles = Policy::gu_wg_tiles(SPLIT_K);
  moe_detail::moe_gate_up_swiglu_kernel<Policy, SPLIT_K, kWgTiles>(
      item, p.num_tiles, p.total_tiles, p.active_expert_ids, p.num_k_groups, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1, static_cast<sycl::half*>(p.out_mid),
      p.inter, Policy::kHasGlobalScales ? p.experts_global_scales : nullptr,
      Policy::kHasBias ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      Policy::kHasBias ? p.expert_bias_stride : 0u);
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_fp4_down_accum_body(sycl::nd_item<1> item,
                                          const ::xedeek::MoeM1DownAccumParams& p) {
  constexpr int kWgTiles = Policy::down_wg_tiles(SPLIT_K);
  moe_detail::moe_down_accum_kernel<Policy, SPLIT_K, Policy::kDownExpertThreads, kWgTiles>(
      item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,
      p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      static_cast<const sycl::half*>(p.residual_add), static_cast<sycl::half*>(p.y),
      Policy::kHasGlobalScales ? p.experts_global_scales : nullptr,
      Policy::kHasBias ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      Policy::kHasBias ? p.hidden : 0);
}

template <typename Policy, bool kIsGateUp, bool kIsRelu2 = false>
ESIMD_INLINE void moe_fp4_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const uint8_t* experts_sc, size_t expert_sc_stride,
    const float* experts_global_scales, int num_k_blocks, const int32_t* group_in_ids,
    int group_stride, const int32_t* group_pair_ids, const float* group_tok_wts,
    const sycl::half* experts_bias, size_t expert_bias_stride, int k_dim, const sycl::half* x_in,
    float p0, float p1, sycl::half* out_mat, int out_dim) {
  constexpr int kTileN = 16, kLocal = 16;
  esimd::slm_init<1024u>();

  int g = 0, cnt = 0, lid = 0, nt = 0, safe_nt = 0;
  int32_t slot = -1;
  bool valid_nt = false;
  if (!moe_detail::grouped_xmx_header<kLocal>(item, wgs_per_group, group_slots, group_tok_cnt,
                                              num_tiles, g, slot, cnt, lid, nt, valid_nt,
                                              safe_nt)) {
    return;
  }

  const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
  const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
  float s2_0 = 1.0f, s2_1 = 1.0f;
  if constexpr (Policy::kHasGlobalScales) {
    s2_0 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 0u]
                     : experts_global_scales[static_cast<size_t>(slot)];
    s2_1 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 1u] : 0.0f;
  }

  const size_t w_kb = static_cast<size_t>(num_k_blocks) * 128u;
  const size_t s_kb = static_cast<size_t>(num_k_blocks) * Policy::kScalesPerKb;
  const size_t w0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * w_kb;
  const size_t s0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * s_kb;
  const size_t w1_base = static_cast<size_t>(2 * safe_nt + 1) * w_kb;
  const size_t s1_base = static_cast<size_t>(2 * safe_nt + 1) * s_kb;

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * group_stride;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
  const float* g_wts =
      (kIsGateUp || kIsRelu2) ? nullptr : (group_tok_wts + static_cast<size_t>(g) * group_stride);
  const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;

  esimd::simd<float, kTileN> bias0 = 0.0f, bias1 = 0.0f;
  if constexpr (Policy::kHasBias && !kIsRelu2) {
    if (valid_nt && experts_bias != nullptr) {
      const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
      if constexpr (kIsGateUp) {
        bias0 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt) * kTileN,
                                                      kActProps);
        bias1 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt + 1) * kTileN,
                                                      kActProps);
      } else {
        bias0 = esimd::block_load<sycl::half, kTileN>(eb + nt * kTileN, kActProps);
      }
    }
  }

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[(a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kb = 0; kb < num_k_blocks; ++kb) {
      slm_stage_a_8x64(x_in, a_row, k_dim, kb, a_col_off, g_base, a_row_rel);
      esimd::barrier();
      if (valid_nt) {
        const size_t kb_w = static_cast<size_t>(kb) * 128u;
        const size_t kb_s = static_cast<size_t>(kb) * Policy::kScalesPerKb;
        Policy::template dpas_kblk64<kIsGateUp>(slot_qw + w0_base + kb_w, slot_sc + s0_base + kb_s,
                                                slot_qw + w1_base + kb_w, slot_sc + s1_base + kb_s,
                                                c0_0, c0_1, c1_0, c1_1);
      }
      esimd::barrier();
    }
    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        esimd::simd<float, kTileN> v0 = moe_detail::join_dpas_row16(c0_0, c0_1, r);
        if constexpr (Policy::kHasBias && !kIsRelu2) v0 += bias0;
        const int32_t pid = g_pairs[tok_base + r];
        esimd::simd<float, kTileN> out_v;
        if constexpr (kIsRelu2) {
          if constexpr (Policy::kHasGlobalScales) v0 *= s2_0;
          out_v = clamped_relu2_16(v0, p0);
        } else if constexpr (kIsGateUp) {
          esimd::simd<float, kTileN> v1 = moe_detail::join_dpas_row16(c1_0, c1_1, r);
          if constexpr (Policy::kHasBias) v1 += bias1;
          if constexpr (Policy::kHasGlobalScales) {
            v0 *= s2_0;
            v1 *= s2_1;
          }
          out_v = Policy::swiglu(v0, v1, p0, p1);
        } else {
          out_v = v0 * (g_wts[tok_base + r] * s2_0);
        }
        esimd::block_store<sycl::half, kTileN>(
            out_mat + static_cast<size_t>(pid) * out_dim + nt * kTileN,
            esimd::simd<sycl::half, kTileN>(out_v), kStoreProps);
      }
    }
  }
}

template <typename Policy, bool kIsRelu2 = false>
ESIMD_INLINE void moe_fp4_grouped_gu_dispatch(sycl::nd_item<1> item,
                                              const ::xedeek::MoeGroupedGateUpParams& p) {
  moe_fp4_grouped_xmx_body<Policy, !kIsRelu2, kIsRelu2>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      Policy::kHasGlobalScales ? p.experts_global_scales : nullptr, p.num_k_groups, p.group_tok_ids,
      p.group_stride, p.group_pair_ids, nullptr,
      (Policy::kHasBias && !kIsRelu2) ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      (Policy::kHasBias && !kIsRelu2) ? p.expert_bias_stride : 0u, p.hidden,
      static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1, static_cast<sycl::half*>(p.out_mid),
      p.inter);
}

template <typename Policy>
ESIMD_INLINE void moe_fp4_grouped_dn_dispatch(sycl::nd_item<1> item,
                                              const ::xedeek::MoeGroupedDownStage1Params& p) {
  moe_fp4_grouped_xmx_body<Policy, false, false>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      Policy::kHasGlobalScales ? p.experts_global_scales : nullptr, p.num_k_groups,
      p.group_pair_ids, p.group_stride, p.group_pair_ids, p.group_tok_wts,
      Policy::kHasBias ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      Policy::kHasBias ? static_cast<size_t>(p.hidden) : 0u, p.inter,
      static_cast<const sycl::half*>(p.x_mid), 0.0f, 0.0f,
      static_cast<sycl::half*>(p.pair_out_half), p.hidden);
}

template <typename Policy, bool kIsGateUp, bool kIsRelu2, int SPLIT_K>
ESIMD_INLINE void moe_fp4_grouped_verify_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const uint8_t* experts_sc, size_t expert_sc_stride,
    const float* experts_global_scales, int num_k_blocks, const int32_t* group_in_ids,
    int group_stride, const int32_t* group_pair_ids, const float* group_tok_wts,
    const sycl::half* experts_bias, size_t expert_bias_stride, int k_dim, const sycl::half* x_in,
    float p0, float p1, sycl::half* out_mat, int out_dim) {
  const size_t w_kb = static_cast<size_t>(num_k_blocks) * 128u;
  const size_t s_kb = static_cast<size_t>(num_k_blocks) * Policy::kScalesPerKb;

  auto noop_lut = [](int) XEDEEK_ESIMD_LAMBDA {};

  auto accum_single_gu = [&](int32_t slot, int nt, const sycl::half* x0, int kb_begin, int kb_end,
                             esimd::simd<float, 16>& g_acc,
                             esimd::simd<float, 16>& u_acc) XEDEEK_ESIMD_LAMBDA {
    const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
    const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
    const size_t w0_base = static_cast<size_t>(2 * nt) * w_kb;
    const size_t s0_base = static_cast<size_t>(2 * nt) * s_kb;
    const size_t w1_base = static_cast<size_t>(2 * nt + 1) * w_kb;
    const size_t s1_base = static_cast<size_t>(2 * nt + 1) * s_kb;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      Policy::kgroup_dot16_pair(
          x0 + static_cast<size_t>(kb) * 64u, slot_qw + w0_base + static_cast<size_t>(kb) * 128u,
          slot_qw + w1_base + static_cast<size_t>(kb) * 128u,
          slot_sc + s0_base + static_cast<size_t>(kb) * Policy::kScalesPerKb,
          slot_sc + s1_base + static_cast<size_t>(kb) * Policy::kScalesPerKb, g_acc, u_acc);
    }
  };

  auto accum_branch = [&](auto bn_c, int32_t slot, int nt, int branch,
                          const sycl::half* const* x_ptrs, int kb_begin, int kb_end,
                          esimd::simd<float, 16>* acc) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
    const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
    const size_t t_idx = kIsGateUp ? (static_cast<size_t>(2 * nt) + static_cast<size_t>(branch))
                                   : static_cast<size_t>(nt);
    const uint32_t* tw = slot_qw + t_idx * w_kb;
    const uint8_t* ts = slot_sc + t_idx * s_kb;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      const size_t k_off = static_cast<size_t>(kb) * 64u;
      if constexpr (kBn == 1) {
        acc[0] += Policy::kgroup_dot16(x_ptrs[0] + k_off, tw + static_cast<size_t>(kb) * 128u,
                                       ts + static_cast<size_t>(kb) * Policy::kScalesPerKb);
      } else {
        const sycl::half* xp[kBn];
#pragma unroll
        for (int r = 0; r < kBn; ++r) xp[r] = x_ptrs[r] + k_off;
        Policy::template kblk64_dot16_multi<kBn>(
            xp, tw + static_cast<size_t>(kb) * 128u,
            ts + static_cast<size_t>(kb) * Policy::kScalesPerKb, acc);
      }
    }
  };

  auto emit_gu = [&](int32_t slot, int nt, int32_t pair_id, esimd::simd<float, 16> g_sum,
                     esimd::simd<float, 16> u_sum) XEDEEK_ESIMD_LAMBDA {
    moe_detail::apply_moe_gu_bias_scales<Policy::kHasBias, Policy::kHasGlobalScales>(
        slot, nt, experts_bias, expert_bias_stride, experts_global_scales, g_sum, u_sum);
    esimd::block_store<sycl::half, 16>(
        out_mat + static_cast<size_t>(pair_id) * out_dim + static_cast<size_t>(nt) * 16u,
        esimd::simd<sycl::half, 16>(Policy::swiglu(g_sum, u_sum, p0, p1)), kStoreProps);
  };

  auto emit_single = [&](int32_t slot, int nt, int g, int tok_idx, int32_t pair_id,
                         esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
    if constexpr (Policy::kHasBias && !kIsRelu2) {
      if (experts_bias != nullptr) {
        const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
        sum += esimd::simd<float, 16>(
            esimd::block_load<sycl::half, 16>(eb + static_cast<size_t>(nt) * 16u, kActProps));
      }
    }
    const float s2 =
        Policy::kHasGlobalScales ? experts_global_scales[static_cast<size_t>(slot)] : 1.0f;
    esimd::simd<float, 16> out_v;
    if constexpr (kIsRelu2) {
      if constexpr (Policy::kHasGlobalScales) sum *= s2;
      out_v = clamped_relu2_16(sum, p0);
    } else {
      const float w =
          group_tok_wts[static_cast<size_t>(g) * group_stride + static_cast<size_t>(tok_idx)];
      out_v = sum * (w * s2);
    }
    esimd::block_store<sycl::half, 16>(
        out_mat + static_cast<size_t>(pair_id) * out_dim + static_cast<size_t>(nt) * 16u,
        esimd::simd<sycl::half, 16>(out_v), kStoreProps);
  };

  moe_detail::moe_grouped_verify_skeleton<SPLIT_K, kIsGateUp, 0u>(
      item, wgs_per_group, group_slots, group_tok_cnt, group_in_ids, group_pair_ids, group_stride,
      num_tiles, num_k_blocks, k_dim, x_in, noop_lut, accum_single_gu, accum_branch, emit_gu,
      emit_single);
}

template <typename Policy, bool kIsRelu2, int SPLIT_K>
ESIMD_INLINE void moe_fp4_grouped_gu_verify_dispatch(sycl::nd_item<1> item,
                                                     const ::xedeek::MoeGroupedGateUpParams& p) {
  moe_fp4_grouped_verify_body<Policy, !kIsRelu2, kIsRelu2, SPLIT_K>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      Policy::kHasGlobalScales ? p.experts_global_scales : nullptr, p.num_k_groups, p.group_tok_ids,
      p.group_stride, p.group_pair_ids, nullptr,
      (Policy::kHasBias && !kIsRelu2) ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      (Policy::kHasBias && !kIsRelu2) ? p.expert_bias_stride : 0u, p.hidden,
      static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1, static_cast<sycl::half*>(p.out_mid),
      p.inter);
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_fp4_grouped_dn_verify_dispatch(
    sycl::nd_item<1> item, const ::xedeek::MoeGroupedDownStage1Params& p) {
  moe_fp4_grouped_verify_body<Policy, false, false, SPLIT_K>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles, p.experts_qw,
      p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
      Policy::kHasGlobalScales ? p.experts_global_scales : nullptr, p.num_k_groups,
      p.group_pair_ids, p.group_stride, p.group_pair_ids, p.group_tok_wts,
      Policy::kHasBias ? static_cast<const sycl::half*>(p.experts_bias) : nullptr,
      Policy::kHasBias ? static_cast<size_t>(p.hidden) : 0u, p.inter,
      static_cast<const sycl::half*>(p.x_mid), 0.0f, 0.0f,
      static_cast<sycl::half*>(p.pair_out_half), p.hidden);
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_fp4_up_relu2_body(sycl::nd_item<1> item,
                                        const ::xedeek::MoeM1GateUpParams& p) {
  constexpr int kWgTiles = Policy::gu_wg_tiles(SPLIT_K);
  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kWgTiles * SPLIT_K) * 64u>();
  }
  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int tile_in_wg = lid / SPLIT_K;
  const int sk_lane = lid - tile_in_wg * SPLIT_K;
  const int g_tile = wg_id * kWgTiles + tile_in_wg;
  const bool valid = (g_tile < p.total_tiles);

  esimd::simd<float, 16> acc = 0.0f;
  if (valid) {
    const int a = g_tile / p.num_tiles;
    const int nt = g_tile - a * p.num_tiles;
    const int32_t slot = p.active_expert_ids[a];
    if (slot >= 0) {
      const int kb_per = (p.num_k_groups + SPLIT_K - 1) / SPLIT_K;
      const int kb_start = sk_lane * kb_per;
      const int kb_end =
          (kb_start + kb_per < p.num_k_groups) ? (kb_start + kb_per) : p.num_k_groups;
      const uint32_t* w_base = p.experts_qw + static_cast<size_t>(slot) * p.expert_qw_stride +
                               static_cast<size_t>(nt) * static_cast<size_t>(p.num_k_groups) * 128u;
      const uint8_t* s_base =
          static_cast<const uint8_t*>(p.experts_sc) +
          static_cast<size_t>(slot) * p.expert_sc_stride +
          static_cast<size_t>(nt) * static_cast<size_t>(p.num_k_groups) * Policy::kScalesPerKb;
      const sycl::half* x_ptr = static_cast<const sycl::half*>(p.x);
      for (int kb = kb_start; kb < kb_end; ++kb) {
        acc += Policy::kgroup_dot16(x_ptr + static_cast<size_t>(kb) * 64u,
                                    w_base + static_cast<size_t>(kb) * 128u,
                                    s_base + static_cast<size_t>(kb) * Policy::kScalesPerKb);
      }
    }
  }
  if constexpr (SPLIT_K > 1) {
    if (!slm_reduce_tile16<SPLIT_K>(lid, tile_in_wg * SPLIT_K, sk_lane, acc)) return;
  }
  if (!valid) return;
  const int a = g_tile / p.num_tiles;
  const int nt = g_tile - a * p.num_tiles;
  if constexpr (Policy::kHasGlobalScales) {
    const int32_t slot = p.active_expert_ids[a];
    if (slot >= 0) acc *= p.experts_global_scales[static_cast<size_t>(slot)];
  }
  esimd::block_store<sycl::half, 16>(
      static_cast<sycl::half*>(p.out_mid) + static_cast<size_t>(a) * p.inter + nt * 16,
      esimd::simd<sycl::half, 16>(clamped_relu2_16(acc, p.act_p0)), kStoreProps);
}

template <int SPLIT_K>
ESIMD_INLINE void nvfp4_gemv_slm_body(sycl::nd_item<1> item, int num_k_blocks, int num_n_tiles,
                                      const sycl::half* x, const uint32_t* qweight,
                                      const uint8_t* scales, float global_scale,
                                      const sycl::half* residual_add, sycl::half* y) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kWgTiles * SPLIT_K * kTileN * sizeof(float));
  int lid = 0, local_nt = 0, s = 0, nt = 0, kb_begin = 0, kb_end = 0;
  moe_detail::splitk_init_bounds<SPLIT_K, kWgTiles, kSlmBytes>(item, num_k_blocks, lid, local_nt, s,
                                                               nt, kb_begin, kb_end);

  esimd::simd<float, kTileN> total_acc = 0.0f;
  if (nt < num_n_tiles && kb_begin < kb_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock, kActProps);
      total_acc += NvFp4Policy::kblk64_dot16<false>(
          qweight + tile_w_base + static_cast<size_t>(kb) * 128u,
          scales + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
    }
  }
  if constexpr (SPLIT_K > 1) {
    if (!slm_reduce_tile16<SPLIT_K>(lid, local_nt * SPLIT_K, s, total_acc)) return;
  }
  if (nt < num_n_tiles) {
    store_nvfp4_tile16(total_acc, global_scale, residual_add, y, static_cast<size_t>(nt) * kTileN);
  }
}

template <int MB, int SPLIT_K>
ESIMD_INLINE void nvfp4_dpas_verify_slm_body(sycl::nd_item<1> item,
                                             const ::xedeek::Nvfp4DpasPrefillParams& p) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kSlmBytes =
      static_cast<uint32_t>(kWgTiles * SPLIT_K * MB * kTileN * sizeof(float));
  int lid = 0, local_nt = 0, s = 0, nt = 0, kb_begin = 0, kb_end = 0;
  moe_detail::splitk_init_bounds<SPLIT_K, kWgTiles, kSlmBytes>(item, p.num_k_blocks, lid, local_nt,
                                                               s, nt, kb_begin, kb_end);

  const int active_m = (p.m < MB) ? p.m : MB;
  const auto* x_p = static_cast<const sycl::half*>(p.x);
  const auto* s_p = static_cast<const uint8_t*>(p.scales);
  esimd::simd<float, MB * 8> C0 = 0.0f, C1 = 0.0f;
  if (nt < p.num_n_tiles && kb_begin < kb_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_blocks * 128u;
    const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_blocks * 64u;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      const uint8_t* s_kb = s_p + tile_s_base + static_cast<size_t>(kb) * 64u;
      const uint32_t* w_kb = p.qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
      for (int g = 0; g < 4; ++g) {
        const auto A = moe_detail::dpas_load_a_1ks<MB>(
            x_p, p.k, static_cast<size_t>(kb) * kBlock + static_cast<size_t>(g) * 16u, active_m);
        NvFp4Policy::dpas_g16_accum<MB, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
      }
    }
  }

  const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
  auto* y_p = static_cast<sycl::half*>(p.y);
  moe_detail::slm_reduce_dpas_rows<MB, SPLIT_K>(
      lid, local_nt, s, nt < p.num_n_tiles, active_m, C0, C1,
      [&](int r, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
        store_nvfp4_tile16(sum, p.global_scale, res_p, y_p,
                           static_cast<size_t>(r) * p.n + nt * kTileN);
      });
}

ESIMD_INLINE void nvfp4_dpas_prefill_body(sycl::nd_item<2> item,
                                          const ::xedeek::Nvfp4DpasPrefillParams& p) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kLocalN = 16;
  esimd::slm_init<1024u>();
  const int mb = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(1));
  const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
  const int m_base = mb * 8;
  const bool valid_nt = (nt < p.num_n_tiles);
  const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;
  const int a_row_clamped = ((m_base + a_row_rel) < p.m) ? (m_base + a_row_rel) : (p.m - 1);

  esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
  const size_t tile_w_base = static_cast<size_t>(valid_nt ? nt : 0) * p.num_k_blocks * 128u;
  const size_t tile_s_base = static_cast<size_t>(valid_nt ? nt : 0) * p.num_k_blocks * 64u;
  const auto* x_p = static_cast<const sycl::half*>(p.x);
  const auto* s_p = static_cast<const uint8_t*>(p.scales);
#pragma nounroll
  for (int kb = 0; kb < p.num_k_blocks; ++kb) {
    slm_stage_a_8x64(x_p, a_row_clamped, p.k, kb, a_col_off, g_base, a_row_rel);
    esimd::barrier();
    if (valid_nt) {
      const uint8_t* s_kb = s_p + tile_s_base + static_cast<size_t>(kb) * 64u;
      const uint32_t* w_kb = p.qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
      for (int g = 0; g < 4; ++g) {
        const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(g) * 256u);
        NvFp4Policy::dpas_g16_accum<8, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
      }
    }
    esimd::barrier();
  }
  if (valid_nt) {
    const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
    auto* y_p = static_cast<sycl::half*>(p.y);
    moe_detail::emit_dpas8_rows(C0, C1, p.m, m_base,
                                [&](int row, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
                                  store_nvfp4_tile16(sum, p.global_scale, res_p, y_p,
                                                     static_cast<size_t>(row) * p.n + nt * kTileN);
                                });
  }
}

template <int SPLIT_K>
ESIMD_INLINE void moe_nvfp4_down_sconv_res_body(sycl::nd_item<1> item,
                                                const ::xedeek::MoeDownSconvResParams& p) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kWgTiles = NvFp4Policy::down_wg_tiles(SPLIT_K);
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  int nt = 0;
  esimd::simd<float, kTileN> sum;
  if (!moe_detail::moe_down_compute_reduce<NvFp4Policy, SPLIT_K, 8, kWgTiles>(
          item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,
          p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter, p.experts_qw,
          p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride, nt,
          sum, p.experts_global_scales)) {
    return;
  }
  const int c = nt * kTileN;
  const int pos = (p.pos_dev != nullptr) ? p.pos_dev[0] : p.pos_imm;
  const esimd::simd<sycl::half, kTileN> cur_h = sum;
  const esimd::simd<float, kTileN> cur = cur_h;
  sycl::half* ring_p = static_cast<sycl::half*>(p.ring);
  esimd::simd<float, kTileN> h_taps[3];
#pragma unroll
  for (int lag = 1; lag <= 3; ++lag) {
    h_taps[lag - 1] =
        (pos >= lag)
            ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  ring_p + static_cast<size_t>((pos - lag) & 15) * p.hidden + c, kActProps))
            : esimd::simd<float, kTileN>(0.0f);
  }
  esimd::block_store<sycl::half, kTileN>(ring_p + static_cast<size_t>(pos & 15) * p.hidden + c,
                                         cur_h, kStoreProps);

  esimd::simd<float, kTileN> conv =
      esimd::block_load<float, kTileN>(p.w_static + c, kActProps) * cur + cur;
#pragma unroll
  for (int lag = 1; lag <= 3; ++lag) {
    conv += esimd::block_load<float, kTileN>(p.w_static + static_cast<size_t>(lag * p.hidden) + c,
                                             kActProps) *
            h_taps[lag - 1];
  }
  esimd::simd<float, kTileN> y = conv * kInvSqrt5;
  if (p.res_in != nullptr) {
    y += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
        static_cast<const sycl::half*>(p.res_in) + c, kActProps));
  }
  esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.out) + c,
                                         esimd::simd<sycl::half, kTileN>(y), kStoreProps);
}

ESIMD_INLINE void gpt_oss_router_topk_body(sycl::nd_item<1> item, const sycl::half* x,
                                           const sycl::half* router_w,
                                           const sycl::half* router_bias, int32_t* out_ids,
                                           float* out_wts, int num_experts, int hidden, int num_c32,
                                           int top_k) {
  constexpr int kLocal = 32;
  esimd::slm_init<64u * sizeof(float)>();
  const int tok = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

  for (int e = lid; e < num_experts; e += kLocal) {
    const sycl::half* w_row = router_w + static_cast<size_t>(e) * hidden;
    esimd::simd<float, 32> acc = 0.0f;
    for (int c = 0; c < num_c32; ++c) {
      acc += esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(x_row + c * 32, kActProps)) *
             esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(w_row + c * 32, kActProps));
    }
    float logit = esimd::reduce<float>(acc, std::plus<>{});
    if (router_bias != nullptr) logit += static_cast<float>(router_bias[e]);
    esimd::slm_scalar_store<float>(static_cast<uint32_t>(e) * sizeof(float), logit);
  }
  esimd::barrier();
  if (lid == 0) {
    float logits[64], best_vals[16];
    int32_t best_ids[16];
    for (int e = 0; e < num_experts; ++e) {
      logits[e] = esimd::slm_scalar_load<float>(static_cast<uint32_t>(e) * sizeof(float));
    }
    for (int k = 0; k < top_k; ++k) {
      float mx = -1e30f;
      int idx = 0;
      for (int e = 0; e < num_experts; ++e) {
        if (logits[e] > mx) {
          mx = logits[e];
          idx = e;
        }
      }
      best_ids[k] = idx;
      best_vals[k] = mx;
      logits[idx] = -1e38f;
    }
    const float max_v = best_vals[0];
    float sum_exp = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      best_vals[k] = esimd::exp(best_vals[k] - max_v);
      sum_exp += best_vals[k];
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    int32_t* id_dst = out_ids + static_cast<size_t>(tok) * top_k;
    float* wt_dst = out_wts + static_cast<size_t>(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
      id_dst[k] = best_ids[k];
      wt_dst[k] = best_vals[k] * inv_sum;
    }
  }
}

}  // namespace xedeek::kernels::fp4

// Generates the 4 core MoE launcher functions (M=1 gate+up, M=1 down, grouped XMX gate+up,
// grouped XMX down) parameterized by `POLICY` while preserving exact `_ZTS...` symbol names.
#define XEDEEK_DEFINE_FP4_MOE_CORE_LAUNCHERS(PREFIX, POLICY, GU_SK_COND, EXTRA_DECL, GS_ARG,       \
                                             BIAS_ARG)                                             \
  template <int SPLIT_K>                                                                           \
  inline sycl::event launch_moe_##PREFIX##_gate_up_swiglu_impl(                                    \
      sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,  \
      EXTRA_DECL, const int32_t* active_expert_ids, sycl::half* out_mid, int num_active,           \
      int inter, int hidden, float act_p0, float act_p1) {                                         \
    static_assert(GU_SK_COND);                                                                     \
    constexpr int kWgTiles = fp4::POLICY::gu_wg_tiles(SPLIT_K), kLocal = kWgTiles * SPLIT_K;       \
    const auto p = fp4::make_moe_m1_gu_params<fp4::POLICY>(                                        \
        x, experts_qw, experts_sc, GS_ARG, BIAS_ARG, active_expert_ids, out_mid, num_active,       \
        inter, hidden, act_p0, act_p1);                                                            \
    const int num_wgs = (p.total_tiles + kWgTiles - 1) / kWgTiles;                                 \
    return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),            \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            fp4::moe_fp4_gate_up_m1_body<fp4::POLICY, SPLIT_K>(item, p);           \
                          });                                                                      \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline sycl::event launch_moe_##PREFIX##_down_accum_impl(                                        \
      sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,                         \
      const uint8_t* experts_sc, EXTRA_DECL, const int32_t* active_expert_ids,                     \
      const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,    \
      const sycl::half* residual_add) {                                                            \
    static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);                                   \
    constexpr int kWgTiles = fp4::POLICY::down_wg_tiles(SPLIT_K),                                  \
                  kLocal = kWgTiles * fp4::POLICY::kDownExpertThreads * SPLIT_K;                   \
    const auto p = fp4::make_moe_m1_dn_params<fp4::POLICY>(                                        \
        x_mid, experts_qw, experts_sc, GS_ARG, BIAS_ARG, active_expert_ids, active_expert_weights, \
        y, num_active, hidden, inter, residual_add);                                               \
    const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;                                 \
    return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),            \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            fp4::moe_fp4_down_accum_body<fp4::POLICY, SPLIT_K>(item, p);           \
                          });                                                                      \
  }                                                                                                \
  inline sycl::event launch_moe_##PREFIX##_gate_up_swiglu_grouped_xmx(                             \
      sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,  \
      EXTRA_DECL, const int32_t* group_slots, const int32_t* group_tok_cnt,                        \
      const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,            \
      int num_groups, int group_stride, int inter, int hidden, float act_p0, float act_p1) {       \
    const auto p = fp4::make_moe_grp_gu_params<fp4::POLICY>(                                       \
        x, experts_qw, experts_sc, GS_ARG, BIAS_ARG, group_slots, group_tok_cnt, group_tok_ids,    \
        group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, act_p0, act_p1);         \
    const size_t n_wgs = static_cast<size_t>(num_groups) * p.wgs_per_group;                        \
    return q.parallel_for(esimd_lsc::nd_range_1d(n_wgs, 16u),                                      \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            fp4::moe_fp4_grouped_gu_dispatch<fp4::POLICY, false>(item, p);         \
                          });                                                                      \
  }                                                                                                \
  inline sycl::event launch_moe_##PREFIX##_down_grouped_xmx_stage1(                                \
      sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,                         \
      const uint8_t* experts_sc, EXTRA_DECL, const int32_t* group_slots,                           \
      const int32_t* group_tok_cnt, const int32_t* group_pair_ids, const float* group_tok_wts,     \
      sycl::half* pair_out_half, int num_groups, int group_stride, int hidden, int inter) {        \
    const auto p = fp4::make_moe_grp_dn_params<fp4::POLICY>(                                       \
        x_mid, experts_qw, experts_sc, GS_ARG, BIAS_ARG, group_slots, group_tok_cnt,               \
        group_pair_ids, group_tok_wts, pair_out_half, num_groups, group_stride, hidden, inter);    \
    const size_t n_wgs = static_cast<size_t>(num_groups) * p.wgs_per_group;                        \
    return q.parallel_for(esimd_lsc::nd_range_1d(n_wgs, 16u),                                      \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            fp4::moe_fp4_grouped_dn_dispatch<fp4::POLICY>(item, p);                \
                          });                                                                      \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline sycl::event launch_moe_##PREFIX##_gate_up_swiglu_grouped_verify(                          \
      sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {                                 \
    return q.parallel_for(                                                                         \
        esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),          \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          fp4::moe_fp4_grouped_gu_verify_dispatch<fp4::POLICY, false, SPLIT_K>(item, p);           \
        });                                                                                        \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline sycl::event launch_moe_##PREFIX##_up_relu2_grouped_verify(                                \
      sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {                                 \
    return q.parallel_for(                                                                         \
        esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),          \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          fp4::moe_fp4_grouped_gu_verify_dispatch<fp4::POLICY, true, SPLIT_K>(item, p);            \
        });                                                                                        \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline sycl::event launch_moe_##PREFIX##_down_grouped_verify_stage1(                             \
      sycl::queue& q, const ::xedeek::MoeGroupedDownStage1Params& p) {                             \
    return q.parallel_for(                                                                         \
        esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),          \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          fp4::moe_fp4_grouped_dn_verify_dispatch<fp4::POLICY, SPLIT_K>(item, p);                  \
        });                                                                                        \
  }
