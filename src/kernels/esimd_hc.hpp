#pragma once

// Hyper-Connections (HC / DHC-4) input mix, block inject, RMSNorm, and GDN a/b
// FP16 projection ESIMD kernels plus shared W4/Q8/sigmoid helpers.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

constexpr int kHcCount = 4;

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_sigmoid(esimd::simd<float, kN> x) {
  esimd::simd<float, kN> c = esimd::min(esimd::max(x, -60.0f), 60.0f);
  return 1.0f / (1.0f + esimd::exp(-c));
}

// Shared W4A16_G128 FP32 magic-exponent unpack & accumulate for M=1, M=2, and M=3..4.
template <int M, typename XScalar>
ESIMD_INLINE void w4_accum_m(esimd::simd<uint32_t, 64>& w64, const esimd::simd<XScalar, 32> (&x)[M],
                             esimd::simd<float, 16> (&a0)[M], esimd::simd<float, 16> (&a1)[M]) {
  static constexpr uint32_t kMask[4] = {0x0000000Fu, 0x000000F0u, 0x00000F00u, 0x0000F000u};
  static constexpr uint32_t kExp[4] = {0x4B000000u, 0x49000000u, 0x47000000u, 0x45000000u};
  static constexpr float kBias[4] = {8388616.0f, 524296.0f, 32776.0f, 2056.0f};
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    esimd::simd<uint32_t, 16> p = w64.select<16, 1>(sub * 16);
    esimd::simd<uint32_t, 16> p_hi = p >> 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      esimd::simd<uint32_t, 16> b0 = (p & kMask[j]) | kExp[j];
      esimd::simd<uint32_t, 16> b4 = (p_hi & kMask[j]) | kExp[j];
      const esimd::simd<float, 16> f0 = b0.bit_cast_view<float>() - kBias[j];
      const esimd::simd<float, 16> f4 = b4.bit_cast_view<float>() - kBias[j];
#pragma unroll
      for (int r = 0; r < M; ++r) {
        a0[r] += f0 * static_cast<float>(x[r][sub * 8 + j]);
        a1[r] += f4 * static_cast<float>(x[r][sub * 8 + j + 4]);
      }
    }
  }
}

ESIMD_INLINE void w4_accum_m1(esimd::simd<uint32_t, 64>& w64, const esimd::simd<float, 32>& x_f,
                              esimd::simd<float, 16>& a0, esimd::simd<float, 16>& a1) {
  const esimd::simd<float, 32> xs[1] = {x_f};
  esimd::simd<float, 16> r0[1] = {a0}, r1[1] = {a1};
  w4_accum_m<1>(w64, xs, r0, r1);
  a0 = r0[0];
  a1 = r1[0];
}

template <int M>
ESIMD_INLINE void q8_accum_m(esimd::simd<uint32_t, 64>& w64, const esimd::simd<float, 32> (&x)[M],
                             int x_base_idx, esimd::simd<float, 16> (&a0)[M],
                             esimd::simd<float, 16> (&a1)[M]) {
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    auto pb = w64.select<16, 1>(sub * 16).bit_cast_view<int8_t>();
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const esimd::simd<float, 16> f0(pb.select<16, 4>(j));
      const esimd::simd<float, 16> f1(pb.select<16, 4>(j + 1));
#pragma unroll
      for (int r = 0; r < M; ++r) {
        a0[r] += f0 * static_cast<float>(x[r][x_base_idx + sub * 4 + j]);
        a1[r] += f1 * static_cast<float>(x[r][x_base_idx + sub * 4 + j + 1]);
      }
    }
  }
}

template <bool IS_Q8>
ESIMD_INLINE void dpas_q8_or_w4_k32(const uint32_t* w_ptr, int chunk,
                                    const esimd::simd<sycl::half, 128>& A0,
                                    const esimd::simd<sycl::half, 128>& A1,
                                    esimd::simd<float, 64>& grp0, esimd::simd<float, 64>& grp1) {
  if constexpr (IS_Q8) {
    {
      esimd::simd<uint32_t, 64> w64_0 =
          esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
      esimd::simd<sycl::half, 128> B0_lo, B1_lo;
      unpack_q8_k16_to_vnni(w64_0, B0_lo, B1_lo);
      grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
      grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);
    }
    {
      esimd::simd<uint32_t, 64> w64_1 =
          esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
      esimd::simd<sycl::half, 128> B0_hi, B1_hi;
      unpack_q8_k16_to_vnni(w64_1, B0_hi, B1_hi);
      grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
      grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
    }
  } else {
    const esimd::simd<sycl::half, 16> bias0 = sycl::half(-1032.0f);
    esimd::simd<uint32_t, 64> w64 =
        esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
    esimd::simd<sycl::half, 128> B0_lo, B1_lo;
    unpack_w4_k16_to_vnni(w64.select<32, 1>(0), bias0, B0_lo, B1_lo);
    grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
    grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);

    esimd::simd<sycl::half, 128> B0_hi, B1_hi;
    unpack_w4_k16_to_vnni(w64.select<32, 1>(32), bias0, B0_hi, B1_hi);
    grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
    grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
  }
}

template <int CHUNK, int LOCAL>
sycl::event launch_hc_input_mix_impl(sycl::queue& q, const sycl::half* x_hc, const float* h_pre,
                                     sycl::half* x_in, int hidden, int m, const float* h_res,
                                     sycl::half* x_hc_out) {
  const int num_chunks = hidden / CHUNK;
  const int num_wgs_x = (num_chunks + LOCAL - 1) / LOCAL;
  const bool do_res = (h_res != nullptr && x_hc_out != nullptr);

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_x) * LOCAL),
          sycl::range<2>(1, LOCAL)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= num_chunks) return;

        const int h_off = cid * CHUNK;
        const size_t h_stride = static_cast<size_t>(hidden);
        const size_t hc_tok_base =
            static_cast<size_t>(tok) * static_cast<size_t>(kHcCount) * h_stride;

        constexpr auto kLoadProps = kActProps;

        const sycl::half* base_in = x_hc + hc_tok_base + h_off;
        const esimd::simd<float, CHUNK> x0 =
            esimd::block_load<sycl::half, CHUNK>(base_in, kLoadProps);
        const esimd::simd<float, CHUNK> x1 =
            esimd::block_load<sycl::half, CHUNK>(base_in + h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x2 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 2u * h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x3 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 3u * h_stride, kLoadProps);

        const esimd::simd<float, 4> hp =
            esimd::block_load<float, 4>(h_pre + static_cast<size_t>(tok) * kHcCount, kMetaProps);
        const esimd::simd<float, CHUNK> agg =
            static_cast<float>(hp[0]) * x0 + static_cast<float>(hp[1]) * x1 +
            static_cast<float>(hp[2]) * x2 + static_cast<float>(hp[3]) * x3;
        esimd::block_store<sycl::half, CHUNK>(x_in + static_cast<size_t>(tok) * h_stride + h_off,
                                              esimd::simd<sycl::half, CHUNK>(agg), kStoreProps);

        if (do_res) {
          const esimd::simd<float, 16> hr = esimd::block_load<float, 16>(
              h_res + static_cast<size_t>(tok) * (kHcCount * kHcCount), kMetaProps);
          sycl::half* base_out = x_hc_out + hc_tok_base + h_off;
#pragma unroll
          for (int s = 0; s < kHcCount; ++s) {
            const esimd::simd<float, CHUNK> ys =
                static_cast<float>(hr[s * 4 + 0]) * x0 + static_cast<float>(hr[s * 4 + 1]) * x1 +
                static_cast<float>(hr[s * 4 + 2]) * x2 + static_cast<float>(hr[s * 4 + 3]) * x3;
            esimd::block_store<sycl::half, CHUNK>(base_out + static_cast<size_t>(s) * h_stride,
                                                  esimd::simd<sycl::half, CHUNK>(ys), kStoreProps);
          }
        }
      });
}

template <int CHUNK, int LOCAL>
sycl::event launch_hc_block_inject_impl(sycl::queue& q, const sycl::half* x_hc,
                                        const sycl::half* block_out, const float* h_post,
                                        sycl::half* x_hc_out, int hidden, int m,
                                        const float* h_res) {
  const int num_chunks = hidden / CHUNK;
  const int num_wgs_x = (num_chunks + LOCAL - 1) / LOCAL;
  const bool has_res = (h_res != nullptr);

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_x) * LOCAL),
          sycl::range<2>(1, LOCAL)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= num_chunks) return;

        const int h_off = cid * CHUNK;
        const size_t h_stride = static_cast<size_t>(hidden);
        const size_t hc_tok_base =
            static_cast<size_t>(tok) * static_cast<size_t>(kHcCount) * h_stride;

        constexpr auto kLoadProps = kActProps;

        const esimd::simd<float, CHUNK> b_vec = esimd::block_load<sycl::half, CHUNK>(
            block_out + static_cast<size_t>(tok) * h_stride + h_off, kLoadProps);
        const esimd::simd<float, 4> hp =
            esimd::block_load<float, 4>(h_post + static_cast<size_t>(tok) * kHcCount, kMetaProps);

        const sycl::half* base_in = x_hc + hc_tok_base + h_off;
        sycl::half* base_out = x_hc_out + hc_tok_base + h_off;

        const esimd::simd<float, CHUNK> x0 =
            esimd::block_load<sycl::half, CHUNK>(base_in, kLoadProps);
        const esimd::simd<float, CHUNK> x1 =
            esimd::block_load<sycl::half, CHUNK>(base_in + h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x2 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 2u * h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x3 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 3u * h_stride, kLoadProps);

        if (!has_res) {
          esimd::block_store<sycl::half, CHUNK>(
              base_out, esimd::simd<sycl::half, CHUNK>(x0 + static_cast<float>(hp[0]) * b_vec),
              kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + h_stride,
              esimd::simd<sycl::half, CHUNK>(x1 + static_cast<float>(hp[1]) * b_vec), kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 2u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x2 + static_cast<float>(hp[2]) * b_vec), kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 3u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x3 + static_cast<float>(hp[3]) * b_vec), kStoreProps);
        } else {
          const esimd::simd<float, 16> hr = esimd::block_load<float, 16>(
              h_res + static_cast<size_t>(tok) * (kHcCount * kHcCount), kMetaProps);
#pragma unroll
          for (int s = 0; s < kHcCount; ++s) {
            const esimd::simd<float, CHUNK> ys =
                static_cast<float>(hr[s * 4 + 0]) * x0 + static_cast<float>(hr[s * 4 + 1]) * x1 +
                static_cast<float>(hr[s * 4 + 2]) * x2 + static_cast<float>(hr[s * 4 + 3]) * x3 +
                static_cast<float>(hp[s]) * b_vec;
            esimd::block_store<sycl::half, CHUNK>(base_out + static_cast<size_t>(s) * h_stride,
                                                  esimd::simd<sycl::half, CHUNK>(ys), kStoreProps);
          }
        }
      });
}

template <int CHUNK, int LOCAL, bool HAS_RES, bool HAS_B>
sycl::event launch_hc_dual_block_inject_impl(sycl::queue& q, const sycl::half* x_hc,
                                             const sycl::half* out_a, const float* h_post_a,
                                             const sycl::half* out_b, const float* h_post_b,
                                             sycl::half* x_hc_out, int hidden, int m,
                                             const sycl::half* d_y_cpu) {
  const int num_chunks = hidden / CHUNK;
  const int num_wgs_x = (num_chunks + LOCAL - 1) / LOCAL;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_x) * LOCAL),
          sycl::range<2>(1, LOCAL)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= num_chunks) return;

        const int h_off = cid * CHUNK;
        const size_t h_stride = static_cast<size_t>(hidden);
        const size_t tok_h = static_cast<size_t>(tok) * h_stride;
        const size_t hc_tok_base = tok_h * static_cast<size_t>(kHcCount);

        constexpr auto kLoadProps = kActProps;

        esimd::simd<float, CHUNK> va =
            esimd::block_load<sycl::half, CHUNK>(out_a + tok_h + h_off, kLoadProps);
        if constexpr (HAS_RES) {
          va += esimd::simd<float, CHUNK>(
              esimd::block_load<sycl::half, CHUNK>(d_y_cpu + tok_h + h_off, kLoadProps));
        }
        const esimd::simd<float, 4> pa =
            esimd::block_load<float, 4>(h_post_a + static_cast<size_t>(tok) * kHcCount, kMetaProps);

        const sycl::half* base_in = x_hc + hc_tok_base + h_off;
        sycl::half* base_out = x_hc_out + hc_tok_base + h_off;

        const esimd::simd<float, CHUNK> x0 =
            esimd::block_load<sycl::half, CHUNK>(base_in, kLoadProps);
        const esimd::simd<float, CHUNK> x1 =
            esimd::block_load<sycl::half, CHUNK>(base_in + h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x2 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 2u * h_stride, kLoadProps);
        const esimd::simd<float, CHUNK> x3 =
            esimd::block_load<sycl::half, CHUNK>(base_in + 3u * h_stride, kLoadProps);

        if constexpr (HAS_B) {
          const esimd::simd<float, CHUNK> vb =
              esimd::block_load<sycl::half, CHUNK>(out_b + tok_h + h_off, kLoadProps);
          const esimd::simd<float, 4> pb = esimd::block_load<float, 4>(
              h_post_b + static_cast<size_t>(tok) * kHcCount, kMetaProps);

          esimd::block_store<sycl::half, CHUNK>(
              base_out,
              esimd::simd<sycl::half, CHUNK>(x0 + static_cast<float>(pa[0]) * va +
                                             static_cast<float>(pb[0]) * vb),
              kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + h_stride,
              esimd::simd<sycl::half, CHUNK>(x1 + static_cast<float>(pa[1]) * va +
                                             static_cast<float>(pb[1]) * vb),
              kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 2u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x2 + static_cast<float>(pa[2]) * va +
                                             static_cast<float>(pb[2]) * vb),
              kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 3u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x3 + static_cast<float>(pa[3]) * va +
                                             static_cast<float>(pb[3]) * vb),
              kStoreProps);
        } else {
          esimd::block_store<sycl::half, CHUNK>(
              base_out, esimd::simd<sycl::half, CHUNK>(x0 + static_cast<float>(pa[0]) * va),
              kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + h_stride,
              esimd::simd<sycl::half, CHUNK>(x1 + static_cast<float>(pa[1]) * va), kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 2u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x2 + static_cast<float>(pa[2]) * va), kStoreProps);
          esimd::block_store<sycl::half, CHUNK>(
              base_out + 3u * h_stride,
              esimd::simd<sycl::half, CHUNK>(x3 + static_cast<float>(pa[3]) * va), kStoreProps);
        }
      });
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 6: Dynamic HC-4 SiLU(0.25 * x) + Zero-Pad to up_k_pad (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_dhc_silu_pad(sycl::queue& q, const sycl::half* hc_mid, sycl::half* hc_mid_pad,
                                int lowrank, int up_k_pad, int m) {
  constexpr int kVec = 16;
  const int n_chunks = up_k_pad / kVec;
  const int local = (n_chunks < 16) ? n_chunks : 16;
  const int n_wgs = (n_chunks + local - 1) / local;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n_wgs * local)),
                        sycl::range<2>(1, static_cast<size_t>(local))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= n_chunks) return;
        const int base = cid * kVec;
        const sycl::half* src = hc_mid + static_cast<size_t>(tok) * static_cast<size_t>(lowrank);
        sycl::half* dst = hc_mid_pad + static_cast<size_t>(tok) * static_cast<size_t>(up_k_pad);
        esimd::simd<float, kVec> out_f = 0.0f;
        if (base + kVec <= lowrank) {
          const esimd::simd<float, kVec> v =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(src + base)) * 0.25f;
          out_f = v * esimd_sigmoid(v);
        } else if (base < lowrank) {
          for (int i = 0; i < kVec; ++i) {
            if (base + i < lowrank) {
              const float v = static_cast<float>(src[base + i]) * 0.25f;
              const float c = (v < -60.0f) ? -60.0f : ((v > 60.0f) ? 60.0f : v);
              out_f[i] = v / (1.0f + esimd::exp(-c));
            }
          }
        }
        esimd::block_store<sycl::half, kVec>(dst + base, esimd::simd<sycl::half, kVec>(out_f));
      });
}

// ---------------------------------------------------------------------------
// Kernel 8: Dynamic HC-4 Gated Stream Mix (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_dhc_gated_mix(sycl::queue& q, const sycl::half* hc_gate,
                                 const sycl::half* hc_normed, sycl::half* out_mixed, int hidden,
                                 int m) {
  constexpr int kVec = 32;
  constexpr int kLocal = 16;
  const int n_chunks = hidden / kVec;
  const int n_wgs = (n_chunks + kLocal - 1) / kLocal;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n_wgs * kLocal)),
                        sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int cid = static_cast<int>(item.get_global_id(1));
        if (cid >= n_chunks) return;
        const int h_off = cid * kVec;
        const size_t stride = static_cast<size_t>(hidden);
        const size_t tok_h = static_cast<size_t>(tok) * stride;
        const size_t tok_hc = tok_h * 4u;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        esimd::simd<float, kVec> acc = 0.0f;
        for (int s = 0; s < 4; ++s) {
          const size_t off = tok_hc + static_cast<size_t>(s) * stride + static_cast<size_t>(h_off);
          const esimd::simd<float, kVec> g =
              esimd::block_load<sycl::half, kVec>(hc_gate + off, kLoadProps);
          const esimd::simd<float, kVec> n =
              esimd::block_load<sycl::half, kVec>(hc_normed + off, kLoadProps);
          acc += esimd_sigmoid(g) * n;
        }
        esimd::block_store<sycl::half, kVec>(
            out_mixed + tok_h + h_off, esimd::simd<sycl::half, kVec>(acc * 0.25f), kStoreProps);
      });
}

// Shared 4-row inject_w dot accumulation for DHC4 4-stream RMSNorm + inject.
template <typename WeightProps>
ESIMD_INLINE void dhc4_accum_inject_dots4(const esimd::simd<float, 32>& yf,
                                          const sycl::half* inject_w_f16, size_t hc_h_sz,
                                          size_t c_full, WeightProps w_props,
                                          esimd::simd<float, 32>& d0, esimd::simd<float, 32>& d1,
                                          esimd::simd<float, 32>& d2, esimd::simd<float, 32>& d3) {
  d0 += yf *
        esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(inject_w_f16 + c_full, w_props));
  d1 += yf * esimd::simd<float, 32>(
                 esimd::block_load<sycl::half, 32>(inject_w_f16 + hc_h_sz + c_full, w_props));
  d2 += yf * esimd::simd<float, 32>(
                 esimd::block_load<sycl::half, 32>(inject_w_f16 + 2u * hc_h_sz + c_full, w_props));
  d3 += yf * esimd::simd<float, 32>(
                 esimd::block_load<sycl::half, 32>(inject_w_f16 + 3u * hc_h_sz + c_full, w_props));
}

template <int kLoadWidth, int kActiveWidth>
ESIMD_INLINE float dhc4_inject_post_from_slm_w(uint32_t slm_off) {
  esimd::simd<float, kLoadWidth> v0 = esimd::slm_block_load<float, kLoadWidth>(slm_off);
  if constexpr (kActiveWidth < kLoadWidth) {
    const esimd::simd<int32_t, kLoadWidth> lane(0, 1);
    v0.merge(0.0f, lane >= kActiveWidth);
  }
  const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
  const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
  return 2.0f / (1.0f + esimd::exp(-c));
}

// ---------------------------------------------------------------------------
// Kernel 5b: Fused Dynamic HC-4 4-Stream RMSNorm + FP16 Inject Post-Scale
// ---------------------------------------------------------------------------
sycl::event launch_dhc_4stream_rmsnorm_inject_post(sycl::queue& q, const sycl::half* x_hc,
                                                   const float* hc_norm_w,
                                                   const sycl::half* inject_w_f16,
                                                   sycl::half* out_normed, float* out_post,
                                                   int hidden, float eps, int m) {
  constexpr int kStreamThreads = 8;
  constexpr int kTotalThreads = 4 * kStreamThreads;  // 32 (safe under 64-thread Xe-core cap)
  constexpr int kVec = 32;
  // SLM: 4 * 32 floats = 512 bytes (reused across Pass 1 ss and Pass 2 dots)
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(4 * kTotalThreads) * sizeof(float);
  const float inv_h = 1.0f / static_cast<float>(hidden);
  const int hc_h = 4 * hidden;
  const bool do_inject = (inject_w_f16 != nullptr && out_post != nullptr);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kTotalThreads),
                        sycl::range<2>(1, kTotalThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));
        const int s = tid / kStreamThreads;
        const int ltid = tid % kStreamThreads;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        const size_t w_base = static_cast<size_t>(s) * static_cast<size_t>(hidden);
        const size_t x_base =
            (static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)) * static_cast<size_t>(hidden);
        const sycl::half* x_row = x_hc + x_base;
        const float* w_row = hc_norm_w + w_base;
        sycl::half* y_row = out_normed + x_base;

        // Pass 1: per-stream RMS
        esimd::simd<float, kVec> ss_vec = 0.0f;
        for (int c = ltid * kVec; c < hidden; c += kStreamThreads * kVec) {
          const esimd::simd<float, kVec> xv =
              esimd::block_load<sycl::half, kVec>(x_row + c, kLoadProps);
          ss_vec += xv * xv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(ss_vec, std::plus<>{}));
        esimd::barrier();

        const esimd::simd<float, kStreamThreads> all_ss =
            esimd::slm_block_load<float, kStreamThreads>(static_cast<uint32_t>(s * kStreamThreads) *
                                                         4u);
        const float inv_rms =
            esimd::rsqrt(esimd::reduce<float>(all_ss, std::plus<>{}) * inv_h + eps);

        // Pass 2: write out_normed + accumulate FP16 inject_w dot products
        esimd::simd<float, kVec> d0 = 0.0f;
        esimd::simd<float, kVec> d1 = 0.0f;
        esimd::simd<float, kVec> d2 = 0.0f;
        esimd::simd<float, kVec> d3 = 0.0f;
        const size_t hc_h_sz = static_cast<size_t>(hc_h);

        for (int c = ltid * kVec; c < hidden; c += kStreamThreads * kVec) {
          const esimd::simd<float, kVec> xv =
              esimd::block_load<sycl::half, kVec>(x_row + c, kLoadProps);
          const esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(w_row + c, kLoadProps);
          const esimd::simd<sycl::half, kVec> yh(xv * inv_rms * wv);
          esimd::block_store<sycl::half, kVec>(y_row + c, yh, kStoreProps);
          if (do_inject) {
            dhc4_accum_inject_dots4(esimd::simd<float, kVec>(yh), inject_w_f16, hc_h_sz,
                                    w_base + static_cast<size_t>(c), kWeightProps, d0, d1, d2, d3);
          }
        }

        if (do_inject) {
          esimd::barrier();
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                         esimd::reduce<float>(d0, std::plus<>{}));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(kTotalThreads + tid) * 4u,
                                         esimd::reduce<float>(d1, std::plus<>{}));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(2 * kTotalThreads + tid) * 4u,
                                         esimd::reduce<float>(d2, std::plus<>{}));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(3 * kTotalThreads + tid) * 4u,
                                         esimd::reduce<float>(d3, std::plus<>{}));
          esimd::barrier();

          if (tid < 4) {
            out_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(tid)] =
                dhc4_inject_post_from_slm_w<kTotalThreads, kTotalThreads>(
                    static_cast<uint32_t>(tid * kTotalThreads) * 4u);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 9: GDN a/b FP16 Projections on GPU (0 GRF spill, M-batched weight reuse)
// ---------------------------------------------------------------------------
namespace {

template <int M_TILE, int K_LOCAL>
sycl::event launch_gdn_ab_proj_f16_impl(sycl::queue& q, const sycl::half* x, const sycl::half* wa,
                                        const sycl::half* wb, sycl::half* out_a, sycl::half* out_b,
                                        int num_v_heads, int hidden) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "M_TILE must be in 1..8");
  static_assert(K_LOCAL == 16 || K_LOCAL == 40, "K_LOCAL must be 16 or 40");
  constexpr int kSlmStride = (K_LOCAL <= 16) ? 16 : 64;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * M_TILE * kSlmStride) * sizeof(float);
  const int num_c32 = hidden / 32;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), K_LOCAL),
                        sycl::range<2>(1, K_LOCAL)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int v = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;

        const size_t h_sz = static_cast<size_t>(hidden);
        const size_t row_off = static_cast<size_t>(v) * h_sz;
        const sycl::half* wa_row = wa + row_off;
        const sycl::half* wb_row = wb + row_off;

        const int k_begin = ((tid * num_c32) / K_LOCAL) * 32;
        const int k_end = (((tid + 1) * num_c32) / K_LOCAL) * 32;

        if constexpr (K_LOCAL == 16) {
          esimd::simd<float, 16> acc_a[M_TILE];
          esimd::simd<float, 16> acc_b[M_TILE];
#pragma unroll
          for (int t = 0; t < M_TILE; ++t) {
            acc_a[t] = 0.0f;
            acc_b[t] = 0.0f;
          }
          for (int c = tid * 16; c < hidden; c += 16 * 16) {
            const esimd::simd<float, 16> av =
                esimd::block_load<sycl::half, 16>(wa_row + c, kWeightProps);
            const esimd::simd<float, 16> bv =
                esimd::block_load<sycl::half, 16>(wb_row + c, kWeightProps);
#pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
              const esimd::simd<float, 16> xv = esimd::block_load<sycl::half, 16>(
                  x + static_cast<size_t>(t) * h_sz + static_cast<size_t>(c), kLoadProps);
              acc_a[t] += xv * av;
              acc_b[t] += xv * bv;
            }
          }
#pragma unroll
          for (int t = 0; t < M_TILE; ++t) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(t * kSlmStride + tid) * 4u,
                                           esimd::reduce<float>(acc_a[t], std::plus<>{}));
            esimd::slm_scalar_store<float>(
                static_cast<uint32_t>((M_TILE + t) * kSlmStride + tid) * 4u,
                esimd::reduce<float>(acc_b[t], std::plus<>{}));
          }
        } else {
          esimd::simd<float, 32> acc_a[M_TILE];
          esimd::simd<float, 32> acc_b[M_TILE];
#pragma unroll
          for (int t = 0; t < M_TILE; ++t) {
            acc_a[t] = 0.0f;
            acc_b[t] = 0.0f;
          }

          int c = k_begin;
          for (; c + 64 <= k_end; c += 64) {
            esimd::simd<sycl::half, 64> wah =
                esimd::block_load<sycl::half, 64>(wa_row + c, kWeightProps);
            esimd::simd<sycl::half, 64> wbh =
                esimd::block_load<sycl::half, 64>(wb_row + c, kWeightProps);
            const esimd::simd<float, 32> a0 = wah.select<32, 1>(0);
            const esimd::simd<float, 32> a1 = wah.select<32, 1>(32);
            const esimd::simd<float, 32> b0 = wbh.select<32, 1>(0);
            const esimd::simd<float, 32> b1 = wbh.select<32, 1>(32);
#pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
              esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
                  x + static_cast<size_t>(t) * h_sz + static_cast<size_t>(c), kLoadProps);
              const esimd::simd<float, 32> x0 = xh.select<32, 1>(0);
              const esimd::simd<float, 32> x1 = xh.select<32, 1>(32);
              acc_a[t] += x0 * a0 + x1 * a1;
              acc_b[t] += x0 * b0 + x1 * b1;
            }
          }
          for (; c < k_end; c += 32) {
            const esimd::simd<float, 32> av =
                esimd::block_load<sycl::half, 32>(wa_row + c, kWeightProps);
            const esimd::simd<float, 32> bv =
                esimd::block_load<sycl::half, 32>(wb_row + c, kWeightProps);
#pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
              const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                  x + static_cast<size_t>(t) * h_sz + static_cast<size_t>(c), kLoadProps);
              acc_a[t] += xv * av;
              acc_b[t] += xv * bv;
            }
          }

#pragma unroll
          for (int t = 0; t < M_TILE; ++t) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>(t * kSlmStride + tid) * 4u,
                                           esimd::reduce<float>(acc_a[t], std::plus<>{}));
            esimd::slm_scalar_store<float>(
                static_cast<uint32_t>((M_TILE + t) * kSlmStride + tid) * 4u,
                esimd::reduce<float>(acc_b[t], std::plus<>{}));
          }
        }
        esimd::barrier();

        if (tid < M_TILE) {
          esimd::simd<float, kSlmStride> va = esimd::slm_block_load<float, kSlmStride>(
              static_cast<uint32_t>(tid * kSlmStride) * 4u);
          esimd::simd<float, kSlmStride> vb = esimd::slm_block_load<float, kSlmStride>(
              static_cast<uint32_t>((M_TILE + tid) * kSlmStride) * 4u);
          if constexpr (K_LOCAL < kSlmStride) {
            const esimd::simd<int32_t, kSlmStride> lane(0, 1);
            const auto tail = lane >= K_LOCAL;
            va.merge(0.0f, tail);
            vb.merge(0.0f, tail);
          }
          const float sum_a = esimd::reduce<float>(va, std::plus<>{});
          const float sum_b = esimd::reduce<float>(vb, std::plus<>{});
          const size_t out_idx =
              static_cast<size_t>(tid) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(v);
          out_a[out_idx] = static_cast<sycl::half>(sum_a);
          out_b[out_idx] = static_cast<sycl::half>(sum_b);
        }
      });
}

}  // namespace

}  // namespace xedeek
