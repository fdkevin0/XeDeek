#pragma once

// Zero-float TILE_N=16, K_BLK=256 native low-bit ESIMD C++20 policy kernels:
//   Dense + MoE: IQ4_XS, Q3_K, IQ3_XXS, IQ3_S
//   MoE-only:    Q2_K (+ Q2_0 via flags & 1), unified IQ2 (XXS/XS/S via flags & 3)
//
// Anti-spill guarantee: NEVER dynamically index constexpr arrays in ESIMD.
// Codebook LUTs are uploaded once in KernelCatalog and cooperatively block_loaded into SLM
// offset 0..kLutBytes at kernel prologue (+ esimd::barrier()).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_dense_quant_common.hpp"
#include "kernels/esimd_lsc_props.hpp"
#include "kernels/esimd_moe_unpack.hpp"

namespace xedeek::kernels::lowbit {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using dense_quant::kActProps;
using dense_quant::kScale16Props;
using dense_quant::kScale32Props;
using dense_quant::kStoreProps;
using dense_quant::kWeightProps;
using dense_quant::pack_vnni_depth;
using dense_quant::store_dense_tile16;

// ---------------------------------------------------------------------------
// Shared Low-Bit ESIMD Device Primitives
// ---------------------------------------------------------------------------

// Cooperatively loads `u32_count` words (`% 16 == 0`) from `lut` into SLM `0..u32_count*4`.
ESIMD_INLINE void slm_load_lut(const uint32_t* lut, int lid, int wg_threads, uint32_t u32_count) {
  for (uint32_t off = static_cast<uint32_t>(lid) * 16u; off < u32_count;
       off += static_cast<uint32_t>(wg_threads) * 16u) {
    auto v = esimd::block_load<uint32_t, 16>(lut + off, kScale32Props);
    esimd::slm_block_store<uint32_t, 16>(off * 4u, v);
  }
  esimd::barrier();
}

// Bit-exact even-parity 8-bit sign decode (`ksigns_iq2xs[idx7]`, 0 B LUT via hardware `cbit`).
ESIMD_INLINE esimd::simd<uint32_t, 16> decode_signs_iq2xs(esimd::simd<uint32_t, 16> idx7) {
  return idx7 | ((esimd::cbit(idx7) & uint32_t(1u)) << 7);
}

// Converts unsigned byte magnitudes (`0..=255`) + 1-bit sign (`0|1`) to signed FP32 branchlessly.
ESIMD_INLINE esimd::simd<float, 16> signed_u8_to_f32(esimd::simd<uint32_t, 16> mag,
                                                     esimd::simd<uint32_t, 16> sign_bit) {
  esimd::simd<float, 16> f = mag;
  auto bits = f.bit_cast_view<uint32_t>() ^ (sign_bit << 31);
  return bits.bit_cast_view<float>();
}

// Converts unsigned byte magnitudes (`0..=255`) + 1-bit sign (`0|1`) to signed FP16 branchlessly.
ESIMD_INLINE esimd::simd<sycl::half, 16> signed_u8_to_f16(esimd::simd<uint32_t, 16> mag,
                                                          esimd::simd<uint32_t, 16> sign_bit) {
  esimd::simd<uint16_t, 16> u = esimd::simd<uint16_t, 16>(mag) | uint16_t(0x6400u);
  esimd::simd<sycl::half, 16> h = u.bit_cast_view<sycl::half>() + sycl::half(-1024.0f);
  esimd::simd<uint16_t, 16> s16 = esimd::simd<uint16_t, 16>(sign_bit << 15);
  esimd::simd<uint16_t, 16> bits = h.bit_cast_view<uint16_t>() ^ s16;
  return bits.bit_cast_view<sycl::half>();
}

template <int MB>
ESIMD_INLINE void dpas_vnni_pair(esimd::simd<float, MB * 8>& tmp0, esimd::simd<float, MB * 8>& tmp1,
                                 esimd::simd<uint32_t, 64>& B0_u32,
                                 esimd::simd<uint32_t, 64>& B1_u32,
                                 const esimd::simd<sycl::half, MB * 16>& A) {
  const esimd::simd<sycl::half, 128> B0 = B0_u32.bit_cast_view<sycl::half>();
  const esimd::simd<sycl::half, 128> B1 = B1_u32.bit_cast_view<sycl::half>();
  tmp0 = xmx::dpas<8, MB, float>(tmp0, B0, A);
  tmp1 = xmx::dpas<8, MB, float>(tmp1, B1, A);
}

// Accumulates 8 signed u8 weights (`g0` bytes 0..3, `g1` bytes 0..3, `signs` bits 0..7) across BN rows.
template <int BN, typename XElem>
ESIMD_INLINE void accum_signed_oct_f32_multi(esimd::simd<uint32_t, 16> g0,
                                             esimd::simd<uint32_t, 16> g1,
                                             esimd::simd<uint32_t, 16> signs,
                                             const esimd::simd<XElem, 32> (&xf)[BN], int x_base,
                                             esimd::simd<float, 16> (&acc)[BN]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto w0 =
        signed_u8_to_f32((g0 >> (8 * j)) & uint32_t(0xFFu), (signs >> j) & uint32_t(1u));
    const auto w1 =
        signed_u8_to_f32((g1 >> (8 * j)) & uint32_t(0xFFu), (signs >> (j + 4)) & uint32_t(1u));
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      acc[r] += w0 * esimd_quant::simd_elem_f32(xf[r], x_base + j) +
                w1 * esimd_quant::simd_elem_f32(xf[r], x_base + j + 4);
    }
  }
}

// Packs 8 signed u8 weights into 4 VNNI-2 depth slices (`depth_base..depth_base+4`).
ESIMD_INLINE void pack_signed_oct_vnni(esimd::simd<uint32_t, 16> g0, esimd::simd<uint32_t, 16> g1,
                                       esimd::simd<uint32_t, 16> signs, int depth_base,
                                       esimd::simd<uint32_t, 64>& B0_u32,
                                       esimd::simd<uint32_t, 64>& B1_u32) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const auto h0 =
        signed_u8_to_f16((g0 >> (16 * p)) & uint32_t(0xFFu), (signs >> (2 * p)) & uint32_t(1u));
    const auto h1 = signed_u8_to_f16((g0 >> (16 * p + 8)) & uint32_t(0xFFu),
                                     (signs >> (2 * p + 1)) & uint32_t(1u));
    pack_vnni_depth(h0, h1, depth_base + p, B0_u32, B1_u32);
    const auto h2 =
        signed_u8_to_f16((g1 >> (16 * p)) & uint32_t(0xFFu), (signs >> (2 * p + 4)) & uint32_t(1u));
    const auto h3 = signed_u8_to_f16((g1 >> (16 * p + 8)) & uint32_t(0xFFu),
                                     (signs >> (2 * p + 5)) & uint32_t(1u));
    pack_vnni_depth(h2, h3, depth_base + 2 + p, B0_u32, B1_u32);
  }
}

// Stages 8 rows × 256 FP16 activations into SLM at byte offset `slm_base` (`4096 B`).
ESIMD_INLINE void slm_stage_a_8x256_at(const sycl::half* x_p, int row_id, int k_dim, int kg,
                                       int lid, uint32_t slm_base) {
  const int a_row_rel = lid >> 1;
  const int half_idx = lid & 1;
  const sycl::half* row_ptr =
      x_p + static_cast<size_t>(row_id) * k_dim + static_cast<size_t>(kg) * 256u;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int g0 = (half_idx * 4 + c) * 2;
    auto a32 = esimd::block_load<sycl::half, 32>(row_ptr + g0 * 16, kActProps);
    esimd::slm_block_store<sycl::half, 16>(
        slm_base + static_cast<uint32_t>((g0 * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
    esimd::slm_block_store<sycl::half, 16>(
        slm_base + static_cast<uint32_t>(((g0 + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
  }
}

// Scales DPAS accumulators `tmp0/tmp1` by `sc_f` and adds into `C0/C1`.
template <int MB>
ESIMD_INLINE void dpas_scale_add(esimd::simd<float, 16> sc_f, esimd::simd<float, MB * 8>& tmp0,
                                 esimd::simd<float, MB * 8>& tmp1, esimd::simd<float, MB * 8>& C0,
                                 esimd::simd<float, MB * 8>& C1) {
  const esimd::simd<float, 8> sf0 = sc_f.select<8, 1>(0), sf1 = sc_f.select<8, 1>(8);
#pragma unroll
  for (int r = 0; r < MB; ++r) {
    C0.template select<8, 1>(r * 8) += tmp0.template select<8, 1>(r * 8) * sf0;
    C1.template select<8, 1>(r * 8) += tmp1.template select<8, 1>(r * 8) * sf1;
  }
}

// ---------------------------------------------------------------------------
// Policy 1: IQ4_XS (4.250 bpw, 64 B SLM LUT)
// ---------------------------------------------------------------------------

struct Iq4XsPolicy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 64u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t) { return 512u; }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t) { return 128u; }
  ESIMD_INLINE static void load_lut(const uint32_t* lut, int lid, int wg_threads, uint32_t) {
    slm_load_lut(lut, lid, wg_threads, 16u);
  }

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr, uint32_t,
                                              esimd::simd<float, 16>* acc) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const esimd::simd<uint32_t, 16> sc_h = esimd::block_load<uint16_t, 16>(
        reinterpret_cast<const uint16_t*>(s_ptr + 32), kScale32Props);
    const esimd::simd<uint32_t, 16> sc_l = esimd::block_load<uint32_t, 16>(
        reinterpret_cast<const uint32_t*>(s_ptr + 64), kScale32Props);
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int ib = 0; ib < 8; ++ib) {
      const esimd::simd<float, 16> sc6 =
          esimd::simd<int32_t, 16>(((sc_l >> (4 * ib)) & uint32_t(0xFu)) |
                                   (((sc_h >> (2 * ib)) & uint32_t(3u)) << 4)) -
          32;
      using XElem = std::conditional_t<(BN <= 2), float, sycl::half>;
      esimd::simd<XElem, 32> xf[BN];
      esimd::simd<float, 16> ib_acc[BN];
      dense_quant::load_x32_rows_and_zero<BN>(x_ptrs, static_cast<size_t>(ib) * 32u, xf, ib_acc);
      auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + ib * 64, kWeightProps);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<uint32_t, 16> word = w64.select<16, 1>(p * 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const auto nib = (word >> (4 * j)) & uint32_t(0xFu);
          const auto wv = esimd::slm_gather<float, 16>(nib * 4u);
#pragma unroll
          for (int r = 0; r < BN; ++r) {
            ib_acc[r] += wv * esimd_quant::simd_elem_f32(xf[r], p * 8 + j);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) blk_acc[r] += ib_acc[r] * sc6;
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const esimd::simd<uint32_t, 16> sc_h = esimd::block_load<uint16_t, 16>(
        reinterpret_cast<const uint16_t*>(s_ptr + 32), kScale32Props);
    const esimd::simd<uint32_t, 16> sc_l = esimd::block_load<uint32_t, 16>(
        reinterpret_cast<const uint32_t*>(s_ptr + 64), kScale32Props);
#pragma nounroll
    for (int ib = 0; ib < 8; ++ib) {
      const esimd::simd<int32_t, 16> sc6 =
          esimd::simd<int32_t, 16>(((sc_l >> (4 * ib)) & uint32_t(0xFu)) |
                                   (((sc_h >> (2 * ib)) & uint32_t(3u)) << 4)) -
          32;
      const esimd::simd<float, 16> dl = d_f * esimd::simd<float, 16>(sc6);
      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const auto A = load_a(ib * 2 + h);
        auto w32 = esimd::block_load<uint32_t, 32>(w_ptr + ib * 64 + h * 32, kWeightProps);
        esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const esimd::simd<uint32_t, 16> word = w32.select<16, 1>(p * 16);
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const esimd::simd<sycl::half, 16> h0 =
                esimd::slm_gather<float, 16>(((word >> (8 * d)) & uint32_t(0xFu)) * 4u);
            const esimd::simd<sycl::half, 16> h1 =
                esimd::slm_gather<float, 16>(((word >> (8 * d + 4)) & uint32_t(0xFu)) * 4u);
            pack_vnni_depth(h0, h1, p * 4 + d, B0_u32, B1_u32);
          }
        }
        dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
      }
      dpas_scale_add<MB>(dl, tmp0, tmp1, C0, C1);
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 2: Q3_K (3.4375 bpw, 0 B SLM LUT, split-plane lo2 + hi1)
// ---------------------------------------------------------------------------

struct Q3KPolicy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 0u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t) { return 384u; }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t) { return 224u; }
  ESIMD_INLINE static void load_lut(const uint32_t*, int, int, uint32_t) {}

  ESIMD_INLINE static esimd::simd<uint32_t, 16> unpack_aux(esimd::simd<uint32_t, 16> a0,
                                                           esimd::simd<uint32_t, 16> a1,
                                                           esimd::simd<uint32_t, 16> tmp,
                                                           int chunk) {
    constexpr uint32_t kM1 = 0x03030303u;
    constexpr uint32_t kM2 = 0x0f0f0f0fu;
    const auto a = ((chunk & 1) == 0) ? a0 : a1;
    const auto lo = (chunk < 2) ? (a & kM2) : ((a >> 4) & kM2);
    return lo | (((tmp >> (2 * chunk)) & kM1) << 4);
  }

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr, uint32_t,
                                              esimd::simd<float, 16>* acc) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto a0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 32),
                                                    kScale32Props);
    const auto a1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 96),
                                                    kScale32Props);
    const auto tmp = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 160),
                                                     kScale32Props);
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      const auto aux_c = unpack_aux(a0, a1, tmp, chunk);
      const uint32_t* cw = w_ptr + chunk * 96;
      const auto hi0 = esimd::block_load<uint32_t, 16>(cw + 64, kWeightProps);
      const auto hi1 = esimd::block_load<uint32_t, 16>(cw + 80, kWeightProps);
#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<float, 16> sc =
            esimd::simd<int32_t, 16>((aux_c >> (8 * p)) & uint32_t(0xFFu)) - 32;
        esimd::simd<float, 16> xf[BN];
        esimd::simd<float, 16> sg_acc[BN];
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + chunk * 64 + p * 16, kActProps);
          sg_acc[r] = 0.0f;
        }
        const auto lo = esimd::block_load<uint32_t, 16>(cw + p * 16, kWeightProps);
        const esimd::simd<uint32_t, 16> hi = (p < 2) ? (hi0 >> (16 * p)) : (hi1 >> (16 * (p - 2)));
#pragma unroll
        for (int l = 0; l < 16; ++l) {
          const esimd::simd<float, 16> q3 =
              esimd::simd<int32_t, 16>(((lo >> (2 * l)) & uint32_t(3u)) |
                                       (((hi >> l) & uint32_t(1u)) << 2)) -
              4;
#pragma unroll
          for (int r = 0; r < BN; ++r) {
            sg_acc[r] += q3 * static_cast<float>(xf[r][l]);
          }
        }
#pragma unroll
        for (int r = 0; r < BN; ++r) blk_acc[r] += sg_acc[r] * sc;
      }
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto a0 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 32),
                                                    kScale32Props);
    const auto a1 = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 96),
                                                    kScale32Props);
    const auto tmp = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(s_ptr + 160),
                                                     kScale32Props);
#pragma nounroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      const auto aux_c = unpack_aux(a0, a1, tmp, chunk);
      const uint32_t* cw = w_ptr + chunk * 96;
      const auto hi0 = esimd::block_load<uint32_t, 16>(cw + 64, kWeightProps);
      const auto hi1 = esimd::block_load<uint32_t, 16>(cw + 80, kWeightProps);
#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        const esimd::simd<float, 16> dl =
            d_f * esimd::simd<float, 16>(
                      esimd::simd<int32_t, 16>((aux_c >> (8 * p)) & uint32_t(0xFFu)) - 32);
        const auto A = load_a(chunk * 4 + p);
        const auto lo = esimd::block_load<uint32_t, 16>(cw + p * 16, kWeightProps);
        const esimd::simd<uint32_t, 16> hi = (p < 2) ? (hi0 >> (16 * p)) : (hi1 >> (16 * (p - 2)));
        esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          esimd::simd<uint16_t, 16> q0_u =
              esimd::simd<uint16_t, 16>(((lo >> (4 * d)) & uint32_t(3u)) |
                                        (((hi >> (2 * d)) & uint32_t(1u)) << 2)) |
              uint16_t(0x6400u);
          esimd::simd<uint16_t, 16> q1_u =
              esimd::simd<uint16_t, 16>(((lo >> (4 * d + 2)) & uint32_t(3u)) |
                                        (((hi >> (2 * d + 1)) & uint32_t(1u)) << 2)) |
              uint16_t(0x6400u);
          pack_vnni_depth(q0_u.bit_cast_view<sycl::half>() + sycl::half(-1028.0f),
                          q1_u.bit_cast_view<sycl::half>() + sycl::half(-1028.0f), d, B0_u32,
                          B1_u32);
        }
        esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
        dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
        dpas_scale_add<MB>(dl, tmp0, tmp1, C0, C1);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 3: IQ3_XXS (3.0625 bpw, 1 KiB SLM LUT, 0 B sign LUT via cbit)
// ---------------------------------------------------------------------------

struct Iq3XxsPolicy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 1024u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t) { return 384u; }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t) { return 32u; }
  ESIMD_INLINE static void load_lut(const uint32_t* lut, int lid, int wg_threads, uint32_t) {
    slm_load_lut(lut, lid, wg_threads, 256u);
  }

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr, uint32_t,
                                              esimd::simd<float, 16>* acc) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint32_t* gw = w_ptr + ib32 * 48;
      const auto qlo = esimd::block_load<uint32_t, 16>(gw, kWeightProps);
      const auto qhi = esimd::block_load<uint32_t, 16>(gw + 16, kWeightProps);
      const auto aux32 = esimd::block_load<uint32_t, 16>(gw + 32, kWeightProps);
      const esimd::simd<float, 16> sc = (esimd::simd<float, 16>(aux32 >> 28) + 0.5f) * 0.5f;
      using XElem = std::conditional_t<(BN <= 2), float, sycl::half>;
      esimd::simd<XElem, 32> xf[BN];
      esimd::simd<float, 16> sub_acc[BN];
      dense_quant::load_x32_rows_and_zero<BN>(x_ptrs, static_cast<size_t>(ib32) * 32u, xf, sub_acc);
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const auto qword = (l < 2) ? qlo : qhi;
        const int sh = (l & 1) * 16;
        const auto g1 = esimd::slm_gather<uint32_t, 16>(((qword >> sh) & uint32_t(0xFFu)) * 4u);
        const auto g2 =
            esimd::slm_gather<uint32_t, 16>(((qword >> (sh + 8)) & uint32_t(0xFFu)) * 4u);
        const auto signs = decode_signs_iq2xs((aux32 >> (7 * l)) & uint32_t(0x7Fu));
        accum_signed_oct_f32_multi<BN>(g1, g2, signs, xf, l * 8, sub_acc);
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) blk_acc[r] += sub_acc[r] * sc;
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint32_t* gw = w_ptr + ib32 * 48;
      const auto qlo = esimd::block_load<uint32_t, 16>(gw, kWeightProps);
      const auto qhi = esimd::block_load<uint32_t, 16>(gw + 16, kWeightProps);
      const auto aux32 = esimd::block_load<uint32_t, 16>(gw + 32, kWeightProps);
      const esimd::simd<float, 16> db = d_f * (esimd::simd<float, 16>(aux32 >> 28) + 0.5f) * 0.5f;
      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const auto A = load_a(ib32 * 2 + h);
        const auto qword = (h == 0) ? qlo : qhi;
        esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int l = h * 2 + sub;
          const int sh = sub * 16;
          const auto g1 = esimd::slm_gather<uint32_t, 16>(((qword >> sh) & uint32_t(0xFFu)) * 4u);
          const auto g2 =
              esimd::slm_gather<uint32_t, 16>(((qword >> (sh + 8)) & uint32_t(0xFFu)) * 4u);
          const auto signs = decode_signs_iq2xs((aux32 >> (7 * l)) & uint32_t(0x7Fu));
          pack_signed_oct_vnni(g1, g2, signs, sub * 4, B0_u32, B1_u32);
        }
        dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
      }
      dpas_scale_add<MB>(db, tmp0, tmp1, C0, C1);
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 4: IQ3_S (3.4375 bpw, 2 KiB SLM LUT)
// ---------------------------------------------------------------------------

struct Iq3SPolicy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 2048u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t) { return 416u; }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t) { return 96u; }
  ESIMD_INLINE static void load_lut(const uint32_t* lut, int lid, int wg_threads, uint32_t) {
    slm_load_lut(lut, lid, wg_threads, 512u);
  }

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr, uint32_t,
                                              esimd::simd<float, 16>* acc) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto sc_u32 = esimd::block_load<uint32_t, 16>(
        reinterpret_cast<const uint32_t*>(s_ptr + 32), kScale32Props);
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const auto sc_nib = (sc_u32 >> (4 * ib32)) & uint32_t(0xFu);
      const esimd::simd<float, 16> sc_f = esimd::simd<float, 16>(sc_nib * 2u + 1u);
      const auto qh_w =
          esimd::block_load<uint32_t, 16>(w_ptr + 384 + (ib32 >= 4 ? 16 : 0), kWeightProps);
      const auto qh_b = (qh_w >> (8 * (ib32 & 3))) & uint32_t(0xFFu);
      const uint32_t* gw = w_ptr + ib32 * 48;
      const auto qlo = esimd::block_load<uint32_t, 16>(gw, kWeightProps);
      const auto qhi = esimd::block_load<uint32_t, 16>(gw + 16, kWeightProps);
      const auto signs_w = esimd::block_load<uint32_t, 16>(gw + 32, kWeightProps);
      using XElem = std::conditional_t<(BN <= 2), float, sycl::half>;
      esimd::simd<XElem, 32> xf[BN];
      esimd::simd<float, 16> sub_acc[BN];
      dense_quant::load_x32_rows_and_zero<BN>(x_ptrs, static_cast<size_t>(ib32) * 32u, xf, sub_acc);
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const auto qword = (l < 2) ? qlo : qhi;
        const int sh = (l & 1) * 16;
        const auto i1 =
            ((qword >> sh) & uint32_t(0xFFu)) | ((qh_b << (8 - 2 * l)) & uint32_t(256u));
        const auto i2 =
            ((qword >> (sh + 8)) & uint32_t(0xFFu)) | ((qh_b << (7 - 2 * l)) & uint32_t(256u));
        const auto g1 = esimd::slm_gather<uint32_t, 16>(i1 * 4u);
        const auto g2 = esimd::slm_gather<uint32_t, 16>(i2 * 4u);
        const auto signs = (signs_w >> (8 * l)) & uint32_t(0xFFu);
        accum_signed_oct_f32_multi<BN>(g1, g2, signs, xf, l * 8, sub_acc);
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) blk_acc[r] += sub_acc[r] * sc_f;
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t) {
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    const auto sc_u32 = esimd::block_load<uint32_t, 16>(
        reinterpret_cast<const uint32_t*>(s_ptr + 32), kScale32Props);
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const auto sc_nib = (sc_u32 >> (4 * ib32)) & uint32_t(0xFu);
      const esimd::simd<float, 16> db = d_f * esimd::simd<float, 16>(sc_nib * 2u + 1u);
      const auto qh_w =
          esimd::block_load<uint32_t, 16>(w_ptr + 384 + (ib32 >= 4 ? 16 : 0), kWeightProps);
      const auto qh_b = (qh_w >> (8 * (ib32 & 3))) & uint32_t(0xFFu);
      const uint32_t* gw = w_ptr + ib32 * 48;
      const auto qlo = esimd::block_load<uint32_t, 16>(gw, kWeightProps);
      const auto qhi = esimd::block_load<uint32_t, 16>(gw + 16, kWeightProps);
      const auto signs_w = esimd::block_load<uint32_t, 16>(gw + 32, kWeightProps);
      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const auto A = load_a(ib32 * 2 + h);
        const auto qword = (h == 0) ? qlo : qhi;
        esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int l = h * 2 + sub;
          const int sh = sub * 16;
          const auto i1 =
              ((qword >> sh) & uint32_t(0xFFu)) | ((qh_b << (8 - 2 * l)) & uint32_t(256u));
          const auto i2 =
              ((qword >> (sh + 8)) & uint32_t(0xFFu)) | ((qh_b << (7 - 2 * l)) & uint32_t(256u));
          const auto g1 = esimd::slm_gather<uint32_t, 16>(i1 * 4u);
          const auto g2 = esimd::slm_gather<uint32_t, 16>(i2 * 4u);
          const auto signs = (signs_w >> (8 * l)) & uint32_t(0xFFu);
          pack_signed_oct_vnni(g1, g2, signs, sub * 4, B0_u32, B1_u32);
        }
        dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
      }
      dpas_scale_add<MB>(db, tmp0, tmp1, C0, C1);
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 5: Q2_K + Q2_0 (flags & 1 selects Q2_0: 0 extra kernels, 0 B SLM LUT)
// ---------------------------------------------------------------------------

struct Q2KPolicy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 0u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t) { return 256u; }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t flags) {
    return ((flags & 1u) != 0u) ? 128u : 320u;
  }
  ESIMD_INLINE static void load_lut(const uint32_t*, int, int, uint32_t) {}

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              uint32_t flags, esimd::simd<float, 16>* acc) {
    const auto* d_h_ptr = reinterpret_cast<const sycl::half*>(s_ptr);
    const bool is_q2_0 = (flags & 1u) != 0u;
    const esimd::simd<float, 16> d_f =
        is_q2_0 ? esimd::simd<float, 16>(0.0f)
                : esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(d_h_ptr, kScale32Props));
    const esimd::simd<float, 16> dmin_f =
        is_q2_0 ? esimd::simd<float, 16>(0.0f)
                : esimd::simd<float, 16>(
                      esimd::block_load<sycl::half, 16>(d_h_ptr + 16, kScale32Props));
#pragma nounroll
    for (int is = 0; is < 16; ++is) {
      esimd::simd<float, 16> dl, ml;
      if (is_q2_0) {
        dl = esimd::block_load<sycl::half, 16>(d_h_ptr + (is >> 2) * 16, kScale32Props);
        ml = dl;
      } else {
        const auto sc = esimd::block_load<uint8_t, 16>(s_ptr + 64 + is * 16, kScale16Props);
        dl = d_f * esimd::simd<float, 16>(sc & uint8_t(0xFu));
        ml = dmin_f * esimd::simd<float, 16>(sc >> 4);
      }
      esimd::simd<float, 16> xf[BN];
      float x_sum[BN];
      esimd::simd<float, 16> sg_acc[BN];
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        xf[r] = esimd::block_load<sycl::half, 16>(x_ptrs[r] + is * 16, kActProps);
        x_sum[r] = esimd::reduce<float>(xf[r], std::plus<>{});
        sg_acc[r] = 0.0f;
      }
      const auto word = esimd::block_load<uint32_t, 16>(w_ptr + is * 16, kWeightProps);
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        const esimd::simd<float, 16> q2 = (word >> (2 * l)) & uint32_t(3u);
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          sg_acc[r] += q2 * static_cast<float>(xf[r][l]);
        }
      }
#pragma unroll
      for (int r = 0; r < BN; ++r) acc[r] += sg_acc[r] * dl - ml * x_sum[r];
    }
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t flags) {
    const auto* d_h_ptr = reinterpret_cast<const sycl::half*>(s_ptr);
    const bool is_q2_0 = (flags & 1u) != 0u;
    const esimd::simd<float, 16> d_f =
        is_q2_0 ? esimd::simd<float, 16>(0.0f)
                : esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(d_h_ptr, kScale32Props));
    const esimd::simd<float, 16> dmin_f =
        is_q2_0 ? esimd::simd<float, 16>(0.0f)
                : esimd::simd<float, 16>(
                      esimd::block_load<sycl::half, 16>(d_h_ptr + 16, kScale32Props));
#pragma nounroll
    for (int is = 0; is < 16; ++is) {
      esimd::simd<float, 16> dl, ml;
      if (is_q2_0) {
        dl = esimd::block_load<sycl::half, 16>(d_h_ptr + (is >> 2) * 16, kScale32Props);
        ml = dl;
      } else {
        const auto sc = esimd::block_load<uint8_t, 16>(s_ptr + 64 + is * 16, kScale16Props);
        dl = d_f * esimd::simd<float, 16>(sc & uint8_t(0xFu));
        ml = dmin_f * esimd::simd<float, 16>(sc >> 4);
      }
      auto A = load_a(is);
      const auto word = esimd::block_load<uint32_t, 16>(w_ptr + is * 16, kWeightProps);
      esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        esimd::simd<uint16_t, 16> q0_u =
            esimd::simd<uint16_t, 16>((word >> (4 * d)) & uint32_t(3u)) | uint16_t(0x6400u);
        esimd::simd<uint16_t, 16> q1_u =
            esimd::simd<uint16_t, 16>((word >> (4 * d + 2)) & uint32_t(3u)) | uint16_t(0x6400u);
        pack_vnni_depth(q0_u.bit_cast_view<sycl::half>() + sycl::half(-1024.0f),
                        q1_u.bit_cast_view<sycl::half>() + sycl::half(-1024.0f), d, B0_u32, B1_u32);
      }
      esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
      dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
      const esimd::simd<float, 8> dl0 = dl.select<8, 1>(0), dl1 = dl.select<8, 1>(8);
      const esimd::simd<float, 8> ml0 = ml.select<8, 1>(0), ml1 = ml.select<8, 1>(8);
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        const float xs = esimd::reduce<float>(
            esimd::simd<float, 16>(A.template select<16, 1>(r * 16)), std::plus<>{});
        C0.template select<8, 1>(r * 8) += tmp0.template select<8, 1>(r * 8) * dl0 - ml0 * xs;
        C1.template select<8, 1>(r * 8) += tmp1.template select<8, 1>(r * 8) * dl1 - ml1 * xs;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Policy 6: Unified IQ2 (flags & 3: 0=IQ2_XXS, 1=IQ2_XS, 2=IQ2_S; <= 8 KiB SLM)
// ---------------------------------------------------------------------------

struct Iq2Policy {
  static constexpr int kGroupSize = 256;
  static constexpr uint32_t kSlmLutBytes = 8192u;

  ESIMD_INLINE static size_t u32_per_blk(uint32_t flags) {
    return ((flags & 3u) == 2u) ? 288u : 256u;
  }
  ESIMD_INLINE static size_t sc_per_blk(uint32_t flags) {
    return ((flags & 3u) == 0u) ? 32u : 160u;
  }
  ESIMD_INLINE static void load_lut(const uint32_t* lut, int lid, int wg_threads, uint32_t flags) {
    const uint32_t m = flags & 3u;
    const uint32_t words = (m == 0u) ? 512u : ((m == 1u) ? 1024u : 2048u);
    slm_load_lut(lut, lid, wg_threads, words);
  }

  ESIMD_INLINE static void decode_iq2_idx_signs(uint32_t mode, int ib32, int l,
                                                const esimd::simd<uint32_t, 16>& w0,
                                                const esimd::simd<uint32_t, 16>& w1,
                                                const esimd::simd<uint32_t, 16>& qh_b,
                                                esimd::simd<uint32_t, 16>& idx,
                                                esimd::simd<uint32_t, 16>& signs) {
    (void)ib32;
    if (mode == 0u) {
      idx = (w0 >> (8 * l)) & uint32_t(0xFFu);
      signs = decode_signs_iq2xs((w1 >> (7 * l)) & uint32_t(0x7Fu));
    } else if (mode == 1u) {
      const auto pair = (((l < 2) ? w0 : w1) >> ((l & 1) * 16)) & uint32_t(0xFFFFu);
      idx = pair & uint32_t(511u);
      signs = decode_signs_iq2xs(pair >> 9);
    } else {
      idx = ((w0 >> (8 * l)) & uint32_t(0xFFu)) | ((qh_b << (8 - 2 * l)) & uint32_t(0x300u));
      signs = (w1 >> (8 * l)) & uint32_t(0xFFu);
    }
  }

  template <int BN>
  ESIMD_INLINE static void kgroup_dot16_multi(const sycl::half* const* x_ptrs,
                                              const uint32_t* w_ptr, const uint8_t* s_ptr,
                                              uint32_t flags, esimd::simd<float, 16>* acc) {
    const uint32_t mode = flags & 3u;
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
    esimd::simd<float, 16> blk_acc[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) blk_acc[r] = 0.0f;
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const auto w0 = esimd::block_load<uint32_t, 16>(w_ptr + ib32 * 32, kWeightProps);
      const auto w1 = esimd::block_load<uint32_t, 16>(w_ptr + ib32 * 32 + 16, kWeightProps);
      esimd::simd<uint32_t, 16> qh_b = 0u;
      if (mode == 2u) {
        const auto qh_w =
            esimd::block_load<uint32_t, 16>(w_ptr + 256 + (ib32 >= 4 ? 16 : 0), kWeightProps);
        qh_b = (qh_w >> (8 * (ib32 & 3))) & uint32_t(0xFFu);
      }
      esimd::simd<float, 16> sc0, sc1;
      if (mode == 0u) {
        sc0 = (esimd::simd<float, 16>(w1 >> 28) + 0.5f) * 0.25f;
        sc1 = sc0;
      } else {
        const auto sc_b = esimd::block_load<uint8_t, 16>(s_ptr + 32 + ib32 * 16, kScale16Props);
        sc0 = (esimd::simd<float, 16>(sc_b & uint8_t(0xFu)) + 0.5f) * 0.25f;
        sc1 = (esimd::simd<float, 16>(sc_b >> 4) + 0.5f) * 0.25f;
      }
      using XElem = std::conditional_t<(BN <= 2), float, sycl::half>;
      esimd::simd<XElem, 32> xf[BN];
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        xf[r] = esimd::block_load<sycl::half, 32>(x_ptrs[r] + ib32 * 32, kActProps);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        esimd::simd<float, 16> half_acc[BN];
#pragma unroll
        for (int r = 0; r < BN; ++r) half_acc[r] = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int l = half * 2 + sub;
          esimd::simd<uint32_t, 16> idx, signs;
          decode_iq2_idx_signs(mode, ib32, l, w0, w1, qh_b, idx, signs);
          const auto g_lo = esimd::slm_gather<uint32_t, 16>(idx * 8u);
          const auto g_hi = esimd::slm_gather<uint32_t, 16>(idx * 8u + 4u);
          accum_signed_oct_f32_multi<BN>(g_lo, g_hi, signs, xf, l * 8, half_acc);
        }
        const auto sc = (half == 0) ? sc0 : sc1;
#pragma unroll
        for (int r = 0; r < BN; ++r) blk_acc[r] += half_acc[r] * sc;
      }
    }
#pragma unroll
    for (int r = 0; r < BN; ++r) acc[r] += blk_acc[r] * d_f;
  }

  ESIMD_INLINE static esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                          const uint32_t* w_ptr,
                                                          const uint8_t* s_ptr, uint32_t flags) {
    esimd::simd<float, 16> acc[1] = {0.0f};
    const sycl::half* xp[1] = {x_ptr};
    kgroup_dot16_multi<1>(xp, w_ptr, s_ptr, flags, acc);
    return acc[0];
  }

  template <int MB, typename LoadAFn>
  ESIMD_INLINE static void dpas_kgroup_accum(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                             LoadAFn&& load_a, esimd::simd<float, MB * 8>& C0,
                                             esimd::simd<float, MB * 8>& C1, uint32_t flags) {
    const uint32_t mode = flags & 3u;
    const esimd::simd<float, 16> d_f = esimd::block_load<sycl::half, 16>(
        reinterpret_cast<const sycl::half*>(s_ptr), kScale32Props);
#pragma nounroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const auto w0 = esimd::block_load<uint32_t, 16>(w_ptr + ib32 * 32, kWeightProps);
      const auto w1 = esimd::block_load<uint32_t, 16>(w_ptr + ib32 * 32 + 16, kWeightProps);
      esimd::simd<uint32_t, 16> qh_b = 0u;
      if (mode == 2u) {
        const auto qh_w =
            esimd::block_load<uint32_t, 16>(w_ptr + 256 + (ib32 >= 4 ? 16 : 0), kWeightProps);
        qh_b = (qh_w >> (8 * (ib32 & 3))) & uint32_t(0xFFu);
      }
      esimd::simd<float, 16> db0, db1;
      if (mode == 0u) {
        db0 = d_f * (esimd::simd<float, 16>(w1 >> 28) + 0.5f) * 0.25f;
        db1 = db0;
      } else {
        const auto sc_b = esimd::block_load<uint8_t, 16>(s_ptr + 32 + ib32 * 16, kScale16Props);
        db0 = d_f * (esimd::simd<float, 16>(sc_b & uint8_t(0xFu)) + 0.5f) * 0.25f;
        db1 = d_f * (esimd::simd<float, 16>(sc_b >> 4) + 0.5f) * 0.25f;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const auto A = load_a(ib32 * 2 + h);
        esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int l = h * 2 + sub;
          esimd::simd<uint32_t, 16> idx, signs;
          decode_iq2_idx_signs(mode, ib32, l, w0, w1, qh_b, idx, signs);
          const auto g_lo = esimd::slm_gather<uint32_t, 16>(idx * 8u);
          const auto g_hi = esimd::slm_gather<uint32_t, 16>(idx * 8u + 4u);
          pack_signed_oct_vnni(g_lo, g_hi, signs, sub * 4, B0_u32, B1_u32);
        }
        esimd::simd<float, MB * 8> tmp0 = 0.0f, tmp1 = 0.0f;
        dpas_vnni_pair<MB>(tmp0, tmp1, B0_u32, B1_u32, A);
        dpas_scale_add<MB>((h == 0) ? db0 : db1, tmp0, tmp1, C0, C1);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Shared Low-Bit Dense Bodies (M=1 GEMV, M=4/8 Verify, Prefill 8x16 SLM-A)
// ---------------------------------------------------------------------------

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void lowbit_dense_gemv_slm_body(sycl::nd_item<1> item,
                                             const ::xedeek::LowBitLinearParams& p) {
  constexpr int kTileN = 16;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  constexpr uint32_t kRedB =
      (SPLIT_K > 1) ? static_cast<uint32_t>(16 * kTileN * sizeof(float)) : 0u;
  constexpr uint32_t kSlmB = kLutB + kRedB;
  if constexpr (kSlmB > 0u) esimd::slm_init<kSlmB>();
  int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
  moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, p.num_k_groups, lid, local_nt, s, nt,
                                                    kg_begin, kg_end);
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const auto* x_p = static_cast<const sycl::half*>(p.x);
  const auto* s_p = static_cast<const uint8_t*>(p.scales);
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  esimd::simd<float, kTileN> total_acc = 0.0f;
  if (nt < p.num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * w_blk;
    const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * s_blk;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      total_acc += Policy::kgroup_dot16(x_p + static_cast<size_t>(kg) * 256u,
                                        p.qweight + tile_w_base + kg * w_blk,
                                        s_p + tile_s_base + kg * s_blk, p.flags);
    }
  }
  if constexpr (SPLIT_K > 1) {
    esimd::slm_block_store<float, 16>(kLutB + static_cast<uint32_t>(lid) * 64u, total_acc);
    esimd::barrier();
    if (s != 0) return;
    total_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(
        kLutB + static_cast<uint32_t>(local_nt * SPLIT_K) * 64u, 64u);
  }
  if (nt < p.num_n_tiles) {
    store_dense_tile16(total_acc, static_cast<const sycl::half*>(p.bias),
                       static_cast<const sycl::half*>(p.residual_add), p.y, 0u,
                       static_cast<size_t>(nt) * kTileN, p.flags);
  }
}

template <typename Policy, int MB, int SPLIT_K>
ESIMD_INLINE void lowbit_dense_dpas_verify_slm_body(sycl::nd_item<1> item,
                                                    const ::xedeek::LowBitLinearParams& p) {
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  constexpr uint32_t kRedB = (SPLIT_K > 1) ? static_cast<uint32_t>(16 * MB * 64u) : 0u;
  constexpr uint32_t kSlmB = kLutB + kRedB;
  if constexpr (kSlmB > 0u) esimd::slm_init<kSlmB>();
  int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
  moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, p.num_k_groups, lid, local_nt, s, nt,
                                                    kg_begin, kg_end);
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const int active_m = (p.m < MB) ? p.m : MB;
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  esimd::simd<float, MB * 8> C0 = 0.0f, C1 = 0.0f;
  if (nt < p.num_n_tiles && kg_begin < kg_end) {
    const auto* x_p = static_cast<const sycl::half*>(p.x);
    const uint32_t* w_tile = p.qweight + static_cast<size_t>(nt) * p.num_k_groups * w_blk;
    const uint8_t* s_tile =
        static_cast<const uint8_t*>(p.scales) + static_cast<size_t>(nt) * p.num_k_groups * s_blk;
    if constexpr (MB == 4) {
      dense_quant::dense_verify_m4_run<256>(
          active_m, kg_begin, kg_end, x_p, p.k, C0, C1,
          [&](auto bn_c, int kg, const sycl::half* const* xp, esimd::simd<float, 16>* acc)
              XEDEEK_ESIMD_LAMBDA {
                Policy::template kgroup_dot16_multi<bn_c.value>(xp, w_tile + kg * w_blk,
                                                                s_tile + kg * s_blk, p.flags, acc);
              });
    } else {
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        const size_t kg_k = static_cast<size_t>(kg) * 256u;
        auto load_a = [&](int step) XEDEEK_ESIMD_LAMBDA {
          return moe_detail::dpas_load_a_1ks<MB>(x_p, p.k, kg_k + static_cast<size_t>(step) * 16u,
                                                 active_m);
        };
        Policy::template dpas_kgroup_accum<MB>(w_tile + kg * w_blk, s_tile + kg * s_blk, load_a, C0,
                                               C1, p.flags);
      }
    }
  }
  const auto* bias_p = static_cast<const sycl::half*>(p.bias);
  const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
  if constexpr (SPLIT_K > 1) {
    constexpr uint32_t kRowStride = static_cast<uint32_t>(MB) * 64u;
    const uint32_t my_base = kLutB + static_cast<uint32_t>(lid) * kRowStride;
#pragma unroll
    for (int r = 0; r < MB; ++r) {
      esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * 64u,
                                        moe_detail::join_dpas_row16(C0, C1, r));
    }
    esimd::barrier();
    if (s != 0 || nt >= p.num_n_tiles) return;
    const uint32_t grp_base = kLutB + static_cast<uint32_t>(local_nt * SPLIT_K) * kRowStride;
    for (int r = 0; r < active_m; ++r) {
      const auto sum = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(
          grp_base + static_cast<uint32_t>(r) * 64u, kRowStride);
      store_dense_tile16(sum, bias_p, res_p, p.y, static_cast<size_t>(r) * p.n,
                         static_cast<size_t>(nt) * 16u, p.flags);
    }
  } else if (nt < p.num_n_tiles) {
    for (int r = 0; r < active_m; ++r) {
      store_dense_tile16(moe_detail::join_dpas_row16(C0, C1, r), bias_p, res_p, p.y,
                         static_cast<size_t>(r) * p.n, static_cast<size_t>(nt) * 16u, p.flags);
    }
  }
}

template <typename Policy>
ESIMD_INLINE void lowbit_dense_dpas_prefill_body(sycl::nd_item<2> item,
                                                 const ::xedeek::LowBitLinearParams& p) {
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  esimd::slm_init<kLutB + 4096u>();
  const int m_base = static_cast<int>(item.get_group(0)) * 8;
  const int lid = static_cast<int>(item.get_local_id(1));
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const int nt = static_cast<int>(item.get_group(1)) * 16 + lid;
  const bool valid_nt = (nt < p.num_n_tiles);
  const int row_in_blk = m_base + (lid >> 1);
  const int a_row_clamped = (row_in_blk < p.m) ? row_in_blk : (p.m - 1);
  const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  const uint32_t* w_tile = p.qweight + safe_nt * p.num_k_groups * w_blk;
  const uint8_t* s_tile = static_cast<const uint8_t*>(p.scales) + safe_nt * p.num_k_groups * s_blk;
  const auto* x_p = static_cast<const sycl::half*>(p.x);

  esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
#pragma nounroll
  for (int kg = 0; kg < p.num_k_groups; ++kg) {
    slm_stage_a_8x256_at(x_p, a_row_clamped, p.k, kg, lid, kLutB);
    esimd::barrier();
    if (valid_nt) {
      auto load_a = [](int step) XEDEEK_ESIMD_LAMBDA {
        return esimd::slm_block_load<sycl::half, 128>(Policy::kSlmLutBytes +
                                                      static_cast<uint32_t>(step) * 256u);
      };
      Policy::template dpas_kgroup_accum<8>(w_tile + kg * w_blk, s_tile + kg * s_blk, load_a, C0,
                                            C1, p.flags);
    }
    esimd::barrier();
  }
  if (valid_nt) {
    dense_quant::emit_dense_dpas8_rows(C0, C1, p.m, m_base, p.n, nt, p.bias, p.residual_add, p.y,
                                       p.flags);
  }
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void lowbit_dense_gate_up_silu_body(sycl::nd_item<2> item,
                                                 const ::xedeek::LowBitLinearParams& p) {
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  constexpr uint32_t kRedB = (SPLIT_K > 1) ? (16u * 128u) : 0u;
  if constexpr (kLutB + kRedB > 0u) esimd::slm_init<kLutB + kRedB>();
  const int tok = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(1));
  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = static_cast<int>(item.get_group(1)) * kWgTiles + local_nt;
  const int kg_begin = (p.num_k_groups * s) / SPLIT_K;
  const int kg_end = (p.num_k_groups * (s + 1)) / SPLIT_K;
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const auto* x_row = static_cast<const sycl::half*>(p.x) + static_cast<size_t>(tok) * p.k;
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  esimd::simd<float, 16> g_acc = 0.0f, u_acc = 0.0f;
  if (tok < p.m && nt < p.num_n_tiles && kg_begin < kg_end) {
    const size_t w_off = static_cast<size_t>(nt) * p.num_k_groups * w_blk;
    const size_t s_off = static_cast<size_t>(nt) * p.num_k_groups * s_blk;
    const auto* gs_p = static_cast<const uint8_t*>(p.scales) + s_off;
    const auto* us_p = static_cast<const uint8_t*>(p.up_scales) + s_off;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* xp = x_row + static_cast<size_t>(kg) * 256u;
      g_acc += Policy::kgroup_dot16(xp, p.qweight + w_off + kg * w_blk, gs_p + kg * s_blk, p.flags);
      u_acc +=
          Policy::kgroup_dot16(xp, p.up_qweight + w_off + kg * w_blk, us_p + kg * s_blk, p.flags);
    }
  }
  if constexpr (SPLIT_K > 1) {
    esimd::slm_block_store<float, 16>(kLutB + static_cast<uint32_t>(lid) * 128u, g_acc);
    esimd::slm_block_store<float, 16>(kLutB + static_cast<uint32_t>(lid) * 128u + 64u, u_acc);
    esimd::barrier();
    if (s != 0) return;
    const uint32_t base = kLutB + static_cast<uint32_t>(local_nt * SPLIT_K) * 128u;
    g_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base, 128u);
    u_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base + 64u, 128u);
  }
  if (tok < p.m && nt < p.num_n_tiles) {
    esimd::block_store<sycl::half, 16>(static_cast<sycl::half*>(p.y) +
                                           static_cast<size_t>(tok) * p.n +
                                           static_cast<size_t>(nt) * 16u,
                                       moe_detail::eval_swiglu16(g_acc, u_acc, 0.0f, 0.0f));
  }
}

template <typename Policy>
ESIMD_INLINE void lowbit_dense_gate_up_dpas_body(sycl::nd_item<2> item,
                                                 const ::xedeek::LowBitLinearParams& p) {
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  esimd::slm_init<kLutB + 4096u>();
  const int m_base = static_cast<int>(item.get_group(0)) * 8;
  const int lid = static_cast<int>(item.get_local_id(1));
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);
  const int nt = static_cast<int>(item.get_group(1)) * 16 + lid;
  const bool valid_nt = (nt < p.num_n_tiles);
  const int a_row_clamped = (m_base + (lid >> 1) < p.m) ? (m_base + (lid >> 1)) : (p.m - 1);
  const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  const size_t w_off = safe_nt * p.num_k_groups * w_blk;
  const size_t s_off = safe_nt * p.num_k_groups * s_blk;
  const auto* x_p = static_cast<const sycl::half*>(p.x);
  esimd::simd<float, 64> G0 = 0.0f, G1 = 0.0f, U0 = 0.0f, U1 = 0.0f;
#pragma nounroll
  for (int kg = 0; kg < p.num_k_groups; ++kg) {
    slm_stage_a_8x256_at(x_p, a_row_clamped, p.k, kg, lid, kLutB);
    esimd::barrier();
    if (valid_nt) {
      auto load_a = [](int step) XEDEEK_ESIMD_LAMBDA {
        return esimd::slm_block_load<sycl::half, 128>(Policy::kSlmLutBytes +
                                                      static_cast<uint32_t>(step) * 256u);
      };
      Policy::template dpas_kgroup_accum<8>(
          p.qweight + w_off + kg * w_blk,
          static_cast<const uint8_t*>(p.scales) + s_off + kg * s_blk, load_a, G0, G1, p.flags);
      Policy::template dpas_kgroup_accum<8>(
          p.up_qweight + w_off + kg * w_blk,
          static_cast<const uint8_t*>(p.up_scales) + s_off + kg * s_blk, load_a, U0, U1, p.flags);
    }
    esimd::barrier();
  }
  if (valid_nt) {
    auto* y_h = static_cast<sycl::half*>(p.y);
    for (int r = 0; r < 8; ++r) {
      if (m_base + r >= p.m) break;
      esimd::simd<float, 16> g_row, u_row;
      g_row.template select<8, 1>(0) = G0.template select<8, 1>(r * 8);
      g_row.template select<8, 1>(8) = G1.template select<8, 1>(r * 8);
      u_row.template select<8, 1>(0) = U0.template select<8, 1>(r * 8);
      u_row.template select<8, 1>(8) = U1.template select<8, 1>(r * 8);
      esimd::block_store<sycl::half, 16>(
          y_h + static_cast<size_t>(m_base + r) * p.n + static_cast<size_t>(nt) * 16u,
          moe_detail::eval_swiglu16(g_row, u_row, 0.0f, 0.0f));
    }
  }
}

// ---------------------------------------------------------------------------
// Shared Low-Bit MoE Bodies (M=1 GU, M=1 Down, Grouped XMX GU & Down S1)
// ---------------------------------------------------------------------------

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_lowbit_m1_gate_up_body(sycl::nd_item<1> item,
                                             const ::xedeek::MoeLowBitM1Params& p) {
  constexpr int kTileN = 16;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  constexpr uint32_t kPairBytes = 128u;
  constexpr uint32_t kRedB = (SPLIT_K > 1) ? (16u * kPairBytes) : 0u;
  if constexpr (kLutB + kRedB > 0u) esimd::slm_init<kLutB + kRedB>();

  int lid = 0, local_t = 0, s = 0, linear_tile = 0, kg_begin = 0, kg_end = 0;
  moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, p.num_k_groups, lid, local_t, s,
                                                    linear_tile, kg_begin, kg_end);
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const bool valid_tile = (linear_tile < p.total_tiles);
  const int expert_idx = valid_tile ? (linear_tile / p.num_n_tiles) : 0;
  const int nt = valid_tile ? (linear_tile - expert_idx * p.num_n_tiles) : 0;
  const int32_t slot = valid_tile ? p.active_expert_ids[expert_idx] : -1;

  esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
  if (valid_tile && slot >= 0 && kg_begin < kg_end) {
    const size_t w_blk = Policy::u32_per_blk(p.flags);
    const size_t s_blk = Policy::sc_per_blk(p.flags);
    const size_t w_ts = static_cast<size_t>(p.num_k_groups) * w_blk;
    const size_t s_ts = static_cast<size_t>(p.num_k_groups) * s_blk;
    const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
    const uint8_t* slot_sc = moe_detail::expert_plane(static_cast<const uint8_t*>(p.experts_sc),
                                                      slot, p.expert_sc_stride);
    const auto* x_p = static_cast<const sycl::half*>(p.x);
    const size_t g_tile = static_cast<size_t>(2 * nt);
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_kg = x_p + static_cast<size_t>(kg) * 256u;
      gate_acc += Policy::kgroup_dot16(x_kg, slot_qw + g_tile * w_ts + kg * w_blk,
                                       slot_sc + g_tile * s_ts + kg * s_blk, p.flags);
      up_acc += Policy::kgroup_dot16(x_kg, slot_qw + (g_tile + 1u) * w_ts + kg * w_blk,
                                     slot_sc + (g_tile + 1u) * s_ts + kg * s_blk, p.flags);
    }
  }
  if constexpr (SPLIT_K > 1) {
    const uint32_t my_off = kLutB + static_cast<uint32_t>(lid) * kPairBytes;
    esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
    esimd::slm_block_store<float, kTileN>(my_off + 64u, up_acc);
    esimd::barrier();
    if (s != 0) return;
    const uint32_t base_off = kLutB + static_cast<uint32_t>(local_t * SPLIT_K) * kPairBytes;
    gate_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base_off, kPairBytes);
    up_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(base_off + 64u, kPairBytes);
  }
  if (valid_tile) {
    const auto h_out = moe_detail::eval_swiglu16(gate_acc, up_acc, p.gate_cap, p.up_cap);
    esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.y) +
                                               static_cast<size_t>(expert_idx) * p.n_dim +
                                               static_cast<size_t>(nt) * kTileN,
                                           h_out, kStoreProps);
  }
}

template <typename Policy, int SPLIT_K>
ESIMD_INLINE void moe_lowbit_m1_down_accum_body(sycl::nd_item<1> item,
                                                const ::xedeek::MoeLowBitM1Params& p) {
  constexpr int kTileN = 16;
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  esimd::slm_init<kLutB + 1024u>();

  const int lid = static_cast<int>(item.get_local_id(0));
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const int local_nt = (SPLIT_K == 1) ? (lid >> 3) : 0;
  const int rem = (SPLIT_K == 1) ? (lid & 7) : lid;
  const int e_tid = rem / SPLIT_K;
  const int split_id = rem % SPLIT_K;
  const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_nt;
  const int kg_begin = (split_id * p.num_k_groups) / SPLIT_K;
  const int kg_end = ((split_id + 1) * p.num_k_groups) / SPLIT_K;

  esimd::simd<float, kTileN> partial = 0.0f;
  if (nt < p.num_n_tiles && kg_begin < kg_end) {
    const size_t w_blk = Policy::u32_per_blk(p.flags);
    const size_t s_blk = Policy::sc_per_blk(p.flags);
    const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * w_blk;
    const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * s_blk;
    const auto* xm_base = static_cast<const sycl::half*>(p.x);
    for (int e_idx = e_tid; e_idx < p.num_active; e_idx += kExpertThreads) {
      const int32_t slot = p.active_expert_ids[e_idx];
      if (slot < 0) continue;
      const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
      const uint8_t* slot_sc = moe_detail::expert_plane(static_cast<const uint8_t*>(p.experts_sc),
                                                        slot, p.expert_sc_stride);
      const sycl::half* xm_row = xm_base + static_cast<size_t>(e_idx) * p.k_dim;
      esimd::simd<float, kTileN> e_acc = 0.0f;
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        e_acc += Policy::kgroup_dot16(xm_row + static_cast<size_t>(kg) * 256u,
                                      slot_qw + tile_w_base + kg * w_blk,
                                      slot_sc + tile_s_base + kg * s_blk, p.flags);
      }
      partial += e_acc * p.active_expert_weights[e_idx];
    }
  }
  esimd::slm_block_store<float, kTileN>(kLutB + static_cast<uint32_t>(lid) * 64u, partial);
  esimd::barrier();
  if (rem == 0 && nt < p.num_n_tiles) {
    const auto sum = moe_detail::slm_reduce_splitk_vec16<kThreadsPerTile>(
        kLutB + static_cast<uint32_t>(local_nt * kThreadsPerTile) * 64u, 64u);
    store_dense_tile16(sum, nullptr, static_cast<const sycl::half*>(p.residual_add), p.y, 0u,
                       static_cast<size_t>(nt) * kTileN, 0u);
  }
}

template <typename Policy, bool kIsGateUp, int MB, typename LoadAFn>
ESIMD_INLINE void dpas_grouped_kgroup(const uint32_t* slot_qw, const uint8_t* slot_sc,
                                      size_t base_tile, size_t w_ts, size_t s_ts, size_t w_blk,
                                      size_t s_blk, int kg, LoadAFn&& load_a,
                                      esimd::simd<float, MB * 8>& c0_0,
                                      esimd::simd<float, MB * 8>& c0_1,
                                      esimd::simd<float, MB * 8>& c1_0,
                                      esimd::simd<float, MB * 8>& c1_1, uint32_t flags) {
  Policy::template dpas_kgroup_accum<MB>(slot_qw + base_tile * w_ts + kg * w_blk,
                                         slot_sc + base_tile * s_ts + kg * s_blk, load_a, c0_0,
                                         c0_1, flags);
  if constexpr (kIsGateUp) {
    Policy::template dpas_kgroup_accum<MB>(slot_qw + (base_tile + 1u) * w_ts + kg * w_blk,
                                           slot_sc + (base_tile + 1u) * s_ts + kg * s_blk, load_a,
                                           c1_0, c1_1, flags);
  }
}

template <typename Policy, bool kIsGateUp>
ESIMD_INLINE void moe_lowbit_grouped_xmx_body(sycl::nd_item<1> item,
                                              const ::xedeek::MoeLowBitGroupedParams& p) {
  constexpr int kTileN = 16;
  constexpr uint32_t kLutB = Policy::kSlmLutBytes;
  esimd::slm_init<kLutB + 4096u>();

  int g = 0, cnt = 0, lid = 0, nt = 0, safe_nt = 0;
  int32_t slot = -1;
  bool valid_nt = false;
  if (!moe_detail::grouped_xmx_header<16>(item, p.wgs_per_group, p.group_slots, p.group_tok_cnt,
                                          p.num_tiles, g, slot, cnt, lid, nt, valid_nt, safe_nt)) {
    return;
  }
  if constexpr (kLutB > 0u) Policy::load_lut(p.lut, lid, 16, p.flags);

  const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
  const uint8_t* slot_sc =
      moe_detail::expert_plane(static_cast<const uint8_t*>(p.experts_sc), slot, p.expert_sc_stride);
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  const size_t w_ts = static_cast<size_t>(p.num_k_groups) * w_blk;
  const size_t s_ts = static_cast<size_t>(p.num_k_groups) * s_blk;
  const size_t base_tile = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt);

  const int32_t* g_in = p.group_in_ids + static_cast<size_t>(g) * p.group_stride;
  const int32_t* g_pairs = p.group_pair_ids + static_cast<size_t>(g) * p.group_stride;
  const float* g_wts =
      kIsGateUp ? nullptr : (p.group_tok_wts + static_cast<size_t>(g) * p.group_stride);
  const auto* x_p = static_cast<const sycl::half*>(p.x);
  auto* out_mat = static_cast<sycl::half*>(p.y);
  const int row_rel = lid >> 1;

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[(row_rel < valid_m) ? (tok_base + row_rel) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kg = 0; kg < p.num_k_groups; ++kg) {
      slm_stage_a_8x256_at(x_p, a_row, p.k_dim, kg, lid, kLutB);
      esimd::barrier();
      if (valid_nt) {
        auto load_a = [](int step) XEDEEK_ESIMD_LAMBDA {
          return esimd::slm_block_load<sycl::half, 128>(Policy::kSlmLutBytes +
                                                        static_cast<uint32_t>(step) * 256u);
        };
        dpas_grouped_kgroup<Policy, kIsGateUp, 8>(slot_qw, slot_sc, base_tile, w_ts, s_ts, w_blk,
                                                  s_blk, kg, load_a, c0_0, c0_1, c1_0, c1_1,
                                                  p.flags);
      }
      esimd::barrier();
    }
    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        const size_t dst_off =
            static_cast<size_t>(g_pairs[tok_base + r]) * p.out_dim + static_cast<size_t>(nt) * 16u;
        if constexpr (kIsGateUp) {
          const auto h_out = moe_detail::eval_swiglu16(moe_detail::join_dpas_row16(c0_0, c0_1, r),
                                                       moe_detail::join_dpas_row16(c1_0, c1_1, r),
                                                       p.gate_cap, p.up_cap);
          esimd::block_store<sycl::half, kTileN>(out_mat + dst_off, h_out, kStoreProps);
        } else {
          const auto y_row = moe_detail::join_dpas_row16(c0_0, c0_1, r) * g_wts[tok_base + r];
          esimd::block_store<sycl::half, kTileN>(
              out_mat + dst_off, esimd::simd<sycl::half, kTileN>(y_row), kStoreProps);
        }
      }
    }
  }
}

// Split-K Grouped GEMV verify kernel (0..cnt, cnt==1 fast path, shared-weight multi-row for cnt>1).
// GateUp uses SPLIT_K=8 (wgs_per_group = ceil(num_tiles/2)); Down uses SPLIT_K=2 (ceil(num_tiles/8)).
template <typename Policy, bool kIsGateUp, int SPLIT_K>
ESIMD_INLINE void moe_lowbit_grouped_verify_body(sycl::nd_item<1> item,
                                                 const ::xedeek::MoeLowBitGroupedParams& p) {
  const size_t w_blk = Policy::u32_per_blk(p.flags);
  const size_t s_blk = Policy::sc_per_blk(p.flags);
  const size_t w_ts = static_cast<size_t>(p.num_k_groups) * w_blk;
  const size_t s_ts = static_cast<size_t>(p.num_k_groups) * s_blk;
  auto* out_mat = static_cast<sycl::half*>(p.y);

  auto init_lut = [&](int lid) XEDEEK_ESIMD_LAMBDA { Policy::load_lut(p.lut, lid, 16, p.flags); };

  auto accum_single_gu = [&](int32_t slot, int nt, const sycl::half* x0, int kg_begin, int kg_end,
                             esimd::simd<float, 16>& g_acc,
                             esimd::simd<float, 16>& u_acc) XEDEEK_ESIMD_LAMBDA {
    const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
    const uint8_t* slot_sc = moe_detail::expert_plane(static_cast<const uint8_t*>(p.experts_sc),
                                                      slot, p.expert_sc_stride);
    const size_t base_tile = static_cast<size_t>(2 * nt);
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_kg = x0 + static_cast<size_t>(kg) * 256u;
      g_acc += Policy::kgroup_dot16(x_kg, slot_qw + base_tile * w_ts + kg * w_blk,
                                    slot_sc + base_tile * s_ts + kg * s_blk, p.flags);
      u_acc += Policy::kgroup_dot16(x_kg, slot_qw + (base_tile + 1u) * w_ts + kg * w_blk,
                                    slot_sc + (base_tile + 1u) * s_ts + kg * s_blk, p.flags);
    }
  };

  auto accum_branch = [&](auto bn_c, int32_t slot, int nt, int branch,
                          const sycl::half* const* x_ptrs, int kg_begin, int kg_end,
                          esimd::simd<float, 16>* acc) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    const uint32_t* slot_qw = moe_detail::expert_plane(p.experts_qw, slot, p.expert_qw_stride);
    const uint8_t* slot_sc = moe_detail::expert_plane(static_cast<const uint8_t*>(p.experts_sc),
                                                      slot, p.expert_sc_stride);
    const size_t tile_idx = kIsGateUp ? (static_cast<size_t>(2 * nt) + static_cast<size_t>(branch))
                                      : static_cast<size_t>(nt);
    const uint32_t* tw = slot_qw + tile_idx * w_ts;
    const uint8_t* ts = slot_sc + tile_idx * s_ts;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t k_off = static_cast<size_t>(kg) * 256u;
      const sycl::half* xp[kBn];
#pragma unroll
      for (int r = 0; r < kBn; ++r) xp[r] = x_ptrs[r] + k_off;
      Policy::template kgroup_dot16_multi<kBn>(xp, tw + kg * w_blk, ts + kg * s_blk, p.flags, acc);
    }
  };

  auto emit_gu = [&](int32_t, int nt, int32_t pair_id, esimd::simd<float, 16> g_sum,
                     esimd::simd<float, 16> u_sum) XEDEEK_ESIMD_LAMBDA {
    const size_t dst_off = static_cast<size_t>(pair_id) * p.out_dim + static_cast<size_t>(nt) * 16u;
    esimd::block_store<sycl::half, 16>(
        out_mat + dst_off, moe_detail::eval_swiglu16(g_sum, u_sum, p.gate_cap, p.up_cap),
        kStoreProps);
  };

  auto emit_dn = [&](int32_t, int nt, int g, int tok_idx, int32_t pair_id,
                     esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
    const float w =
        p.group_tok_wts[static_cast<size_t>(g) * p.group_stride + static_cast<size_t>(tok_idx)];
    const size_t dst_off = static_cast<size_t>(pair_id) * p.out_dim + static_cast<size_t>(nt) * 16u;
    esimd::block_store<sycl::half, 16>(out_mat + dst_off, esimd::simd<sycl::half, 16>(sum * w),
                                       kStoreProps);
  };

  moe_detail::moe_grouped_verify_skeleton<SPLIT_K, kIsGateUp, Policy::kSlmLutBytes>(
      item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.group_in_ids, p.group_pair_ids,
      p.group_stride, p.num_tiles, p.num_k_groups, p.k_dim, static_cast<const sycl::half*>(p.x),
      init_lut, accum_single_gu, accum_branch, emit_gu, emit_dn);
}

}  // namespace xedeek::kernels::lowbit
