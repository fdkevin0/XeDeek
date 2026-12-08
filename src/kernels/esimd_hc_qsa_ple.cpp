#include "kernels/esimd_hc_qsa_ple.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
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
constexpr int kHcChunk = 32;

constexpr int kQsaIdxHeadDim = 128;
constexpr int kQsaIdxQHeads = 4;
constexpr int kQsaIdxChunk = 32;

// Order-preserving IEEE-754 float32 -> uint32_t mapping for exact radix-select.
// Higher finite float32 maps strictly to higher uint32_t.
ESIMD_INLINE uint32_t float_to_ordered_u32(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_sigmoid(esimd::simd<float, kN> x) {
  esimd::simd<float, kN> c = esimd::min(esimd::max(x, -60.0f), 60.0f);
  return 1.0f / (1.0f + esimd::exp(-c));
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
// Kernel 1: 4-Stream Hyper-Connections Input Aggregation (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_hc_input_mix(sycl::queue& q, const sycl::half* x_hc, const float* h_pre,
                                sycl::half* x_in, int hidden, int hc_count, int m,
                                const float* h_res, sycl::half* x_hc_out) {
  if (hc_count != kHcCount || hidden <= 0 || (hidden % kHcChunk) != 0 || m <= 0) {
    throw std::invalid_argument("launch_hc_input_mix requires hc_count==4, hidden%32==0, m>0");
  }
  return launch_hc_input_mix_impl<32, 16>(q, x_hc, h_pre, x_in, hidden, m, h_res, x_hc_out);
}

// ---------------------------------------------------------------------------
// Kernel 2: 4-Stream Hyper-Connections Block Residual Injection (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_hc_block_inject(sycl::queue& q, const sycl::half* x_hc,
                                   const sycl::half* block_out, const float* h_post,
                                   sycl::half* x_hc_out, int hidden, int hc_count, int m,
                                   const float* h_res) {
  if (hc_count != kHcCount || hidden <= 0 || (hidden % kHcChunk) != 0 || m <= 0) {
    throw std::invalid_argument("launch_hc_block_inject requires hc_count==4, hidden%32==0, m>0");
  }
  return launch_hc_block_inject_impl<32, 16>(q, x_hc, block_out, h_post, x_hc_out, hidden, m,
                                             h_res);
}

sycl::event launch_hc_dual_block_inject_with_residual(
    sycl::queue& q, const sycl::half* x_hc, const sycl::half* out_a, const float* h_post_a,
    const sycl::half* out_b, const float* h_post_b, sycl::half* x_hc_out, int hidden, int m,
    const sycl::half* d_y_cpu) {
  if (x_hc == nullptr || out_a == nullptr || h_post_a == nullptr || x_hc_out == nullptr ||
      hidden <= 0 || (hidden % kHcChunk) != 0 || m <= 0 ||
      (out_b == nullptr) != (h_post_b == nullptr)) {
    throw std::invalid_argument(
        "launch_hc_dual_block_inject_with_residual: invalid pointers or shape");
  }
  const bool has_res = (d_y_cpu != nullptr);
  const bool has_b = (out_b != nullptr);
  if ((hidden % 64) == 0) {
    if (has_res) {
      return has_b ? launch_hc_dual_block_inject_impl<64, 8, true, true>(
                         q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, d_y_cpu)
                   : launch_hc_dual_block_inject_impl<64, 8, true, false>(
                         q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, d_y_cpu);
    }
    return has_b ? launch_hc_dual_block_inject_impl<64, 8, false, true>(
                       q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, nullptr)
                 : launch_hc_dual_block_inject_impl<64, 8, false, false>(
                       q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, nullptr);
  }
  if (has_res) {
    return has_b ? launch_hc_dual_block_inject_impl<32, 16, true, true>(
                       q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, d_y_cpu)
                 : launch_hc_dual_block_inject_impl<32, 16, true, false>(
                       q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, d_y_cpu);
  }
  return has_b ? launch_hc_dual_block_inject_impl<32, 16, false, true>(
                     q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, nullptr)
               : launch_hc_dual_block_inject_impl<32, 16, false, false>(
                     q, x_hc, out_a, h_post_a, out_b, h_post_b, x_hc_out, hidden, m, nullptr);
}

sycl::event launch_hc_dual_block_inject(sycl::queue& q, const sycl::half* x_hc,
                                        const sycl::half* out_a, const float* h_post_a,
                                        const sycl::half* out_b, const float* h_post_b,
                                        sycl::half* x_hc_out, int hidden, int m) {
  if (out_b == nullptr || h_post_b == nullptr) {
    throw std::invalid_argument("launch_hc_dual_block_inject requires non-null out_b and h_post_b");
  }
  return launch_hc_dual_block_inject_with_residual(q, x_hc, out_a, h_post_a, out_b, h_post_b,
                                                   x_hc_out, hidden, m, nullptr);
}

// ---------------------------------------------------------------------------
// Kernel 3: FP32 QSA Indexer Scoring + Exact GPU Radix Top-K (0 GRF spill)
// ---------------------------------------------------------------------------
namespace {

ESIMD_INLINE float qsa_score_block(const float* q_row, const float* k_row,
                                   const float* head_weights, float scale, bool use_relu) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kHwProps = xedeek::esimd_lsc::kLoadCached4;

  esimd::simd<float, kQsaIdxChunk> d0 = 0.0f;
  esimd::simd<float, kQsaIdxChunk> d1 = 0.0f;
  esimd::simd<float, kQsaIdxChunk> d2 = 0.0f;
  esimd::simd<float, kQsaIdxChunk> d3 = 0.0f;

  for (int c = 0; c < kQsaIdxHeadDim; c += kQsaIdxChunk) {
    const esimd::simd<float, kQsaIdxChunk> kv =
        esimd::block_load<float, kQsaIdxChunk>(k_row + c, kLoadProps);
    d0 += kv * esimd::block_load<float, kQsaIdxChunk>(q_row + c, kLoadProps);
    d1 += kv * esimd::block_load<float, kQsaIdxChunk>(q_row + kQsaIdxHeadDim + c, kLoadProps);
    d2 += kv * esimd::block_load<float, kQsaIdxChunk>(q_row + 2 * kQsaIdxHeadDim + c, kLoadProps);
    d3 += kv * esimd::block_load<float, kQsaIdxChunk>(q_row + 3 * kQsaIdxHeadDim + c, kLoadProps);
  }

  float s0 = esimd::reduce<float>(d0, std::plus<>{}) * scale;
  float s1 = esimd::reduce<float>(d1, std::plus<>{}) * scale;
  float s2 = esimd::reduce<float>(d2, std::plus<>{}) * scale;
  float s3 = esimd::reduce<float>(d3, std::plus<>{}) * scale;

  if (use_relu) {
    if (s0 < 0.0f) s0 = 0.0f;
    if (s1 < 0.0f) s1 = 0.0f;
    if (s2 < 0.0f) s2 = 0.0f;
    if (s3 < 0.0f) s3 = 0.0f;
  }
  if (head_weights != nullptr) {
    const esimd::simd<float, 4> hw = esimd::block_load<float, 4>(head_weights, kHwProps);
    s0 *= static_cast<float>(hw[0]);
    s1 *= static_cast<float>(hw[1]);
    s2 *= static_cast<float>(hw[2]);
    s3 *= static_cast<float>(hw[3]);
  }
  return s0 + s1 + s2 + s3;
}

template <bool kForceCurTok>
ESIMD_INLINE int qsa_radix_select_row(int tid, int n_kv, int n_bid, int compress, int budget,
                                      const float* scores_scratch, int32_t* out_indices) {
  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);  // 32,768 B
  constexpr uint32_t kBinTotOff = kHistBytes;                               // 1,024 B
  constexpr uint32_t kMetaOff = kBinTotOff + 256u * sizeof(uint32_t);       // 512 B

  if (n_kv <= budget) {
    for (int i = tid; i < n_kv; i += kRadixThreads) {
      out_indices[i] = i;
    }
    return n_kv;
  }

  int top_blocks = (budget + compress - 1) / compress;
  if (top_blocks > n_bid) top_blocks = n_bid;

  if (tid == 0) {
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, 0u);  // prefix_val
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, 0u);  // prefix_mask
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, static_cast<uint32_t>(top_blocks));
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 12u, 0u);  // last_block_sel
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 0u);  // early_done
  }
  esimd::barrier();

  constexpr auto kScoreUnalignedProps = xedeek::esimd_lsc::kLoadCached4;
  constexpr auto kIdxStoreProps = xedeek::esimd_lsc::kAlign4;
  const esimd::simd<uint32_t, 32> zero32 = 0u;

  for (int pass = 0; pass < 4; ++pass) {
    if (pass > 0 && esimd::slm_scalar_load<uint32_t>(kMetaOff + 16u) != 0u) {
      break;
    }
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix_val = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
    const uint32_t prefix_mask = esimd::slm_scalar_load<uint32_t>(kMetaOff + 4u);

    const int bin_start = tid * 8;
    for (int b = bin_start; b < bin_start + 8; ++b) {
      esimd::slm_block_store<uint32_t, 32>(static_cast<uint32_t>(b) * 128u, zero32);
    }
    esimd::barrier();

    const int n_vec = (n_bid / 16) * 16;
    for (int base = tid * 16; base < n_vec; base += kRadixThreads * 16) {
      esimd::simd<float, 16> sv =
          esimd::block_load<float, 16>(scores_scratch + base, kScoreUnalignedProps);
      const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
      const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
      esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
      keys.merge(~uv, neg);
      uint32_t m = esimd::pack_mask((keys & prefix_mask) == prefix_val);
      while (m != 0u) {
        const int lane = __builtin_ctz(m);
        m &= (m - 1u);
        const uint32_t key = keys[lane];
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        const uint32_t prev = esimd::slm_scalar_load<uint32_t>(addr);
        esimd::slm_scalar_store<uint32_t>(addr, prev + 1u);
      }
    }
    for (int i = n_vec + tid; i < n_bid; i += kRadixThreads) {
      const uint32_t key = float_to_ordered_u32(scores_scratch[i]);
      if ((key & prefix_mask) == prefix_val) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        const uint32_t prev = esimd::slm_scalar_load<uint32_t>(addr);
        esimd::slm_scalar_store<uint32_t>(addr, prev + 1u);
      }
    }
    esimd::barrier();

    // Parallel 32-thread bin reduction: each thread reduces 8 bins (32x less serial latency).
    esimd::simd<uint32_t, 8> my_bins;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t b = static_cast<uint32_t>(bin_start + j);
      my_bins[j] =
          esimd::reduce<uint32_t>(esimd::slm_block_load<uint32_t, 32>(b * 128u), std::plus<>{});
    }
    esimd::slm_block_store<uint32_t, 8>(kBinTotOff + static_cast<uint32_t>(tid) * 32u, my_bins);
    esimd::barrier();

    if (tid == 0) {
      uint32_t rem_k = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);
      uint32_t chosen_bin = 0u;
      uint32_t chosen_cnt = 0u;
      for (int g = 15; g >= 0; --g) {
        const esimd::simd<uint32_t, 16> chunk16 =
            esimd::slm_block_load<uint32_t, 16>(kBinTotOff + static_cast<uint32_t>(g) * 64u);
        const uint32_t grp_sum = esimd::reduce<uint32_t>(chunk16, std::plus<>{});
        if (grp_sum >= rem_k) {
          for (int lane = 15; lane >= 0; --lane) {
            const uint32_t c = static_cast<uint32_t>(chunk16[lane]);
            if (c >= rem_k) {
              chosen_bin = static_cast<uint32_t>(g * 16 + lane);
              chosen_cnt = c;
              break;
            }
            rem_k -= c;
          }
          break;
        }
        rem_k -= grp_sum;
      }
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, prefix_val | (chosen_bin << shift));
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, prefix_mask | (0xFFu << shift));
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, rem_k);
      if (chosen_cnt == rem_k) {
        esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 1u);
      }
    }
    esimd::barrier();
  }

  const uint32_t thresh_key = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
  const uint32_t rem_eq = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);

  const int chunk = (n_bid + kRadixThreads - 1) / kRadixThreads;
  const int b_start = tid * chunk;
  const int b_end = (b_start + chunk < n_bid) ? (b_start + chunk) : n_bid;

  uint32_t my_gt = 0u;
  uint32_t my_eq = 0u;
  int i = b_start;
  for (; i + 16 <= b_end; i += 16) {
    esimd::simd<float, 16> sv =
        esimd::block_load<float, 16>(scores_scratch + i, kScoreUnalignedProps);
    const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
    const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
    esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
    keys.merge(~uv, neg);
    my_gt += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys > thresh_key)));
    my_eq += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys == thresh_key)));
  }
  for (; i < b_end; ++i) {
    const uint32_t key = float_to_ordered_u32(scores_scratch[i]);
    if (key > thresh_key) {
      ++my_gt;
    } else if (key == thresh_key) {
      ++my_eq;
    }
  }
  esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u, my_gt);
  esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(48 + tid) * 4u, my_eq);
  esimd::barrier();

  if (tid == 0) {
    const esimd::simd<uint32_t, 32> g_vec =
        esimd::slm_block_load<uint32_t, 32>(kMetaOff + 16u * 4u);
    const esimd::simd<uint32_t, 32> e_vec =
        esimd::slm_block_load<uint32_t, 32>(kMetaOff + 48u * 4u);
    esimd::simd<uint32_t, 32> g_off;
    esimd::simd<uint32_t, 32> e_off;
    uint32_t gt_acc = 0u;
    uint32_t eq_acc = 0u;
#pragma unroll
    for (int t = 0; t < kRadixThreads; ++t) {
      g_off[t] = gt_acc;
      e_off[t] = eq_acc;
      gt_acc += static_cast<uint32_t>(g_vec[t]);
      eq_acc += static_cast<uint32_t>(e_vec[t]);
    }
    esimd::slm_block_store<uint32_t, 32>(kMetaOff + 80u * 4u, g_off);
    esimd::slm_block_store<uint32_t, 32>(kMetaOff + 16u * 4u, e_off);
  }
  esimd::barrier();

  const uint32_t my_gt_off =
      esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(80 + tid) * 4u);
  const uint32_t my_eq_off =
      esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u);
  const uint32_t eq_before = (my_eq_off < rem_eq) ? my_eq_off : rem_eq;
  uint32_t my_eq_budget =
      (my_eq_off < rem_eq) ? (((rem_eq - my_eq_off) < my_eq) ? (rem_eq - my_eq_off) : my_eq) : 0u;

  int tok_out = static_cast<int>(my_gt_off + eq_before) * compress;
  auto emit_block = [&](int blk) SYCL_ESIMD_FUNCTION {
    if (blk == n_bid - 1) {
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 12u, 1u);
    }
    const int tok_base = blk * compress;
    if (compress == 4 && tok_base + 4 <= n_kv && tok_out + 4 <= budget) {
      esimd::block_store<int32_t, 4>(out_indices + tok_out, esimd::simd<int32_t, 4>(tok_base, 1),
                                     kIdxStoreProps);
      tok_out += 4;
    } else {
      for (int c = 0; c < compress; ++c) {
        const int tok = tok_base + c;
        if (tok < n_kv && tok_out < budget) {
          out_indices[tok_out++] = tok;
        }
      }
    }
  };

  int j = b_start;
  for (; j + 16 <= b_end; j += 16) {
    esimd::simd<float, 16> sv =
        esimd::block_load<float, 16>(scores_scratch + j, kScoreUnalignedProps);
    const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
    const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
    esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
    keys.merge(~uv, neg);
    const uint32_t gt_bits = esimd::pack_mask(keys > thresh_key);
    const uint32_t eq_bits = (my_eq_budget > 0u) ? esimd::pack_mask(keys == thresh_key) : 0u;
    uint32_t take_bits = gt_bits | eq_bits;
    while (take_bits != 0u) {
      const int lane = __builtin_ctz(take_bits);
      take_bits &= (take_bits - 1u);
      const uint32_t bit = 1u << lane;
      if ((gt_bits & bit) != 0u) {
        emit_block(j + lane);
      } else if (my_eq_budget > 0u) {
        --my_eq_budget;
        emit_block(j + lane);
      }
    }
  }
  for (; j < b_end; ++j) {
    const uint32_t key = float_to_ordered_u32(scores_scratch[j]);
    if (key > thresh_key) {
      emit_block(j);
    } else if (key == thresh_key && my_eq_budget > 0u) {
      --my_eq_budget;
      emit_block(j);
    }
  }
  esimd::barrier();

  if (tid != 0) return 0;

  const uint32_t last_sel = esimd::slm_scalar_load<uint32_t>(kMetaOff + 12u);
  const int tail_pad = (last_sel != 0u) ? (n_bid * compress - n_kv) : 0;
  int total_toks = top_blocks * compress - tail_pad;
  if (total_toks > budget) total_toks = budget;
  if constexpr (kForceCurTok) {
    const int cur_tok = n_kv - 1;
    if (total_toks <= 0) {
      out_indices[0] = cur_tok;
      total_toks = 1;
    } else if (out_indices[total_toks - 1] != cur_tok) {
      if (total_toks < budget) {
        out_indices[total_toks++] = cur_tok;
      } else {
        out_indices[budget - 1] = cur_tok;
      }
    }
  }
  return total_toks;
}

}  // namespace

sycl::event launch_qsa_indexer_score_topk(sycl::queue& q, const float* q_idx, const float* k_idx,
                                          const float* head_weights, float* scores_scratch,
                                          int32_t* out_indices, int32_t* out_count,
                                          const QsaIndexerParams& p, QsaStepBuffer* step_buf) {
  if (p.num_q_heads != kQsaIdxQHeads || p.head_dim != kQsaIdxHeadDim || p.compress <= 0 ||
      p.budget <= 0) {
    throw std::invalid_argument(
        "launch_qsa_indexer_score_topk requires 4Q x 128, compress>0, budget>0");
  }
  const int n_kv_imm = p.kv_len;
  const int n_bid_imm = (n_kv_imm + p.compress - 1) / p.compress;
  const int launch_blocks = (p.max_blocks > 0) ? p.max_blocks : n_bid_imm;
  if (launch_blocks <= 0 && step_buf == nullptr) {
    throw std::invalid_argument("launch_qsa_indexer_score_topk: kv_len <= 0");
  }

  const float scale = p.scale;
  const bool use_relu = p.use_relu;
  const int compress = p.compress;
  const int budget = p.budget;

  // Stage 1: Score all compressed FP32 indexer keys [0 .. n_bid - 1].
  constexpr int kScoreLocal = 16;
  const int score_wgs = (launch_blocks + kScoreLocal - 1) / kScoreLocal;
  sycl::event score_ev = q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(score_wgs) * kScoreLocal),
                        sycl::range<1>(kScoreLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int n_bid = (step_buf != nullptr) ? step_buf->n_bid : n_bid_imm;
        const int b = static_cast<int>(item.get_global_linear_id());
        if (b >= n_bid) return;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kHwProps = xedeek::esimd_lsc::kLoadCached4;

        const float* k_row = k_idx + static_cast<size_t>(b) * kQsaIdxHeadDim;
        esimd::simd<float, kQsaIdxChunk> d0 = 0.0f;
        esimd::simd<float, kQsaIdxChunk> d1 = 0.0f;
        esimd::simd<float, kQsaIdxChunk> d2 = 0.0f;
        esimd::simd<float, kQsaIdxChunk> d3 = 0.0f;

        for (int c = 0; c < kQsaIdxHeadDim; c += kQsaIdxChunk) {
          const esimd::simd<float, kQsaIdxChunk> kv =
              esimd::block_load<float, kQsaIdxChunk>(k_row + c, kLoadProps);
          d0 += kv * esimd::block_load<float, kQsaIdxChunk>(q_idx + c, kLoadProps);
          d1 += kv * esimd::block_load<float, kQsaIdxChunk>(q_idx + kQsaIdxHeadDim + c, kLoadProps);
          d2 += kv *
                esimd::block_load<float, kQsaIdxChunk>(q_idx + 2 * kQsaIdxHeadDim + c, kLoadProps);
          d3 += kv *
                esimd::block_load<float, kQsaIdxChunk>(q_idx + 3 * kQsaIdxHeadDim + c, kLoadProps);
        }

        float s0 = esimd::reduce<float>(d0, std::plus<>{}) * scale;
        float s1 = esimd::reduce<float>(d1, std::plus<>{}) * scale;
        float s2 = esimd::reduce<float>(d2, std::plus<>{}) * scale;
        float s3 = esimd::reduce<float>(d3, std::plus<>{}) * scale;

        if (use_relu) {
          if (s0 < 0.0f) s0 = 0.0f;
          if (s1 < 0.0f) s1 = 0.0f;
          if (s2 < 0.0f) s2 = 0.0f;
          if (s3 < 0.0f) s3 = 0.0f;
        }
        if (head_weights != nullptr) {
          const esimd::simd<float, 4> hw = esimd::block_load<float, 4>(head_weights, kHwProps);
          s0 *= static_cast<float>(hw[0]);
          s1 *= static_cast<float>(hw[1]);
          s2 *= static_cast<float>(hw[2]);
          s3 *= static_cast<float>(hw[3]);
        }
        scores_scratch[b] = s0 + s1 + s2 + s3;
      });

  // Stage 2: Exact 4-pass 8-bit FP32 Radix-Select + Ascending Compact & Expand.
  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);  // 32768
  constexpr uint32_t kSlmBytes = kHistBytes + (256u + 128u) * sizeof(uint32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kRadixThreads), sycl::range<1>(kRadixThreads)), score_ev,
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tid = static_cast<int>(item.get_local_id(0));

        const int n_kv = (step_buf != nullptr) ? step_buf->n_kv : n_kv_imm;
        const int n_bid = (step_buf != nullptr) ? step_buf->n_bid : n_bid_imm;
        // Preserve exact Clang AST capture order for kernels.rs ABI:
        // [0] step_buf, [1] n_kv_imm, [2] n_bid_imm, [3] budget, [4] out_indices,
        // [5] out_count, [6] compress, [7] scores_scratch.
        const int cap_budget = budget;
        int32_t* const cap_out = out_indices;
        int32_t* const cap_cnt = out_count;
        const int cap_compress = compress;
        const float* const cap_scores = scores_scratch;
        const int total_toks = qsa_radix_select_row<false>(tid, n_kv, n_bid, cap_compress,
                                                           cap_budget, cap_scores, cap_out);
        if (tid == 0) {
          if (cap_cnt != nullptr) cap_cnt[0] = total_toks;
          if (step_buf != nullptr) step_buf->width = total_toks;
        }
      });
}

sycl::event launch_qsa_indexer_score_topk_batched(sycl::queue& q, const float* q_idx,
                                                  const float* k_idx, const float* k_idx_causal,
                                                  const float* head_weights, float* scores_scratch,
                                                  int32_t* out_indices, int32_t* out_count, int m,
                                                  int score_stride, int out_stride,
                                                  int pos_start_imm, const int32_t* pos_start_dev,
                                                  const QsaIndexerParams& p) {
  if (m <= 0 || p.num_q_heads != kQsaIdxQHeads || p.head_dim != kQsaIdxHeadDim || p.compress <= 0 ||
      p.budget <= 0 || out_stride < p.budget) {
    throw std::invalid_argument("launch_qsa_indexer_score_topk_batched: invalid params");
  }
  const int max_kv_imm = pos_start_imm + m;
  const int max_bid_imm = (max_kv_imm + p.compress - 1) / p.compress;
  const int launch_blocks = (p.max_blocks > 0) ? p.max_blocks : max_bid_imm;
  if (launch_blocks <= 0 || score_stride < launch_blocks) {
    throw std::invalid_argument(
        "launch_qsa_indexer_score_topk_batched: invalid launch_blocks/score_stride");
  }

  const float scale = p.scale;
  const bool use_relu = p.use_relu;
  const int compress = p.compress;
  const int budget = p.budget;

  constexpr int kScoreLocal = 16;
  const int score_wgs = (launch_blocks + kScoreLocal - 1) / kScoreLocal;
  sycl::event score_ev = q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(score_wgs) * kScoreLocal),
          sycl::range<2>(1u, kScoreLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(item.get_group(0));
        const int b = static_cast<int>(item.get_global_id(1));
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        const int n_kv = pos_base + row + 1;
        const int n_bid = (n_kv + compress - 1) / compress;
        if (b >= n_bid) return;
        const float* q_row = q_idx + static_cast<size_t>(row) * kQsaIdxQHeads * kQsaIdxHeadDim;
        const float* k_row = (k_idx_causal != nullptr && b == n_bid - 1)
                                 ? (k_idx_causal + static_cast<size_t>(row) * kQsaIdxHeadDim)
                                 : (k_idx + static_cast<size_t>(b) * kQsaIdxHeadDim);
        scores_scratch[static_cast<size_t>(row) * score_stride + b] =
            qsa_score_block(q_row, k_row, head_weights, scale, use_relu);
      });

  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);
  constexpr uint32_t kSlmBytes = kHistBytes + (256u + 128u) * sizeof(uint32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kRadixThreads),
                        sycl::range<1>(kRadixThreads)),
      score_ev, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        const int n_kv = pos_base + row + 1;
        const int n_bid = (n_kv + compress - 1) / compress;
        const float* row_scores = scores_scratch + static_cast<size_t>(row) * score_stride;
        int32_t* row_out = out_indices + static_cast<size_t>(row) * out_stride;
        const int total_toks =
            qsa_radix_select_row<true>(tid, n_kv, n_bid, compress, budget, row_scores, row_out);
        if (tid == 0 && out_count != nullptr) {
          out_count[row] = total_toks;
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 6: Dynamic HC-4 SiLU(0.25 * x) + Zero-Pad to up_k_pad (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_dhc_silu_pad(sycl::queue& q, const sycl::half* hc_mid, sycl::half* hc_mid_pad,
                                int lowrank, int up_k_pad, int m) {
  if (lowrank < 0 || up_k_pad <= 0 || lowrank > up_k_pad || (up_k_pad % 16) != 0 || m <= 0) {
    throw std::invalid_argument("launch_dhc_silu_pad: invalid lowrank/up_k_pad/m");
  }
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
  if (hidden <= 0 || (hidden % 32) != 0 || m <= 0) {
    throw std::invalid_argument("launch_dhc_gated_mix requires hidden%32==0, m>0");
  }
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

// ---------------------------------------------------------------------------
// Kernel 5b: Fused Dynamic HC-4 4-Stream RMSNorm + FP16 Inject Post-Scale
// ---------------------------------------------------------------------------
sycl::event launch_dhc_4stream_rmsnorm_inject_post(sycl::queue& q, const sycl::half* x_hc,
                                                   const float* hc_norm_w,
                                                   const sycl::half* inject_w_f16,
                                                   sycl::half* out_normed, float* out_post,
                                                   int hidden, float eps, int m) {
  if (hidden <= 0 || (hidden % 32) != 0 || m <= 0) {
    throw std::invalid_argument(
        "launch_dhc_4stream_rmsnorm_inject_post requires hidden%32==0, m>0");
  }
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
            const esimd::simd<float, kVec> yf(yh);
            const size_t c_full = w_base + static_cast<size_t>(c);
            d0 += yf * esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                           inject_w_f16 + c_full, kWeightProps));
            d1 += yf * esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                           inject_w_f16 + hc_h_sz + c_full, kWeightProps));
            d2 += yf * esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                           inject_w_f16 + 2u * hc_h_sz + c_full, kWeightProps));
            d3 += yf * esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                           inject_w_f16 + 3u * hc_h_sz + c_full, kWeightProps));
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
            const uint32_t row_off = static_cast<uint32_t>(tid * kTotalThreads) * 4u;
            const esimd::simd<float, kTotalThreads> v0 =
                esimd::slm_block_load<float, kTotalThreads>(row_off);
            const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
            const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
            out_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(tid)] =
                2.0f / (1.0f + esimd::exp(-c));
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

template <int M_TILE>
sycl::event launch_moe_router_512_topk_impl(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff, int num_experts,
    int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob, float route_scale,
    float moe_top_p, int moe_min_k, const sycl::half* shared_gate_w, const float* mlp_hc_post,
    float* out_shared_hc_post, bool broadcast_mlp_post, const int16_t* slot_table_layer = nullptr,
    int32_t* out_hot_slots = nullptr, float* out_hot_wts = nullptr) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "M_TILE must be in 1..8");

  // Stage 1: Multi-token register-tiled GEMV across all 32 Xe-cores.
  // 8 experts/WG x 4 Split-K = 32 threads/WG -> 64 WGs (2,048 EU threads =
  // 100% A770 occupancy, exact 2 waves on 32 Xe-cores for E=512).
  // Each router weight row is loaded ONCE across all M_TILE tokens via 256B
  // coalesced LSC loads with L1::streaming, L2::uncached so 126 MB/step of
  // router weights never evict hot activations from the 16 MB L2 cache.
  constexpr int kExpertsPerWg = 8;
  constexpr int kSplitK = 4;
  constexpr int kStage1Local = kExpertsPerWg * kSplitK;  // 32 threads/WG
  constexpr uint32_t kStage1Slm =
      static_cast<uint32_t>(M_TILE * kStage1Local) * sizeof(float);  // <= 1 KB

  const int n_stage1_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;

  sycl::event stage1_ev = q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage1_wgs) * kStage1Local),
                        sycl::range<1>(kStage1Local)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage1Slm>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_e = lid / kSplitK;
        const int s = lid % kSplitK;
        const int e = wg * kExpertsPerWg + local_e;

        constexpr auto kWeightProps = kScaleProps;

        const int k_begin = ((s * num_c32) / kSplitK) * 32;
        const int k_end = (((s + 1) * num_c32) / kSplitK) * 32;

        esimd::simd<float, 32> acc[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

        if (e < num_experts) {
          const size_t h_sz = static_cast<size_t>(hidden);
          const sycl::half* w_row = router_w + static_cast<size_t>(e) * h_sz;
          if ((hidden % 512) == 0) {
            int c = k_begin;
            for (; c + 128 <= k_end; c += 128) {
              esimd::simd<sycl::half, 128> wh =
                  esimd::block_load<sycl::half, 128>(w_row + c, kWeightProps);
              const esimd::simd<float, 32> w0 = wh.select<32, 1>(0);
              const esimd::simd<float, 32> w1 = wh.select<32, 1>(32);
              const esimd::simd<float, 32> w2 = wh.select<32, 1>(64);
              const esimd::simd<float, 32> w3 = wh.select<32, 1>(96);

#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
                    x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                          w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                          w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                          w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
              }
            }
          } else {
            for (int c = s * 32; c < hidden; c += kSplitK * 32) {
              const esimd::simd<float, 32> wv =
                  esimd::block_load<sycl::half, 32>(w_row + c, kWeightProps);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                acc[r] += xv * wv;
              }
            }
          }
        }

// Layout in SLM: [r][local_e * 4 + s] so thread r loads all 32 partials
// for its 8 experts in a single 128B slm_block_load!
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kStage1Local + lid) * 4),
                                         esimd::reduce<float>(acc[r], std::plus<>{}));
        }
        esimd::barrier();

        if (lid < M_TILE) {
          esimd::simd<float, 32> parts =
              esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * kStage1Local * 4));
          esimd::simd<float, 8> logits8 = parts.select<8, 4>(0) + parts.select<8, 4>(1) +
                                          parts.select<8, 4>(2) + parts.select<8, 4>(3);

          const int e_base = wg * kExpertsPerWg;
          float* dst = logits_scratch +
                       static_cast<size_t>(lid) * static_cast<size_t>(num_experts) +
                       static_cast<size_t>(e_base);
          if (e_base + 8 <= num_experts) {
            if (router_bias != nullptr) {
              constexpr auto kBiasProps = xedeek::esimd_lsc::kLoadCached4;
              logits8 += esimd::block_load<float, 8>(router_bias + e_base, kBiasProps);
            }
            esimd::block_store<float, 8>(dst, logits8, kLogitStoreProps);
          } else {
            const esimd::simd<int32_t, 8> lane(0, 1);
            const auto mask = (e_base + lane) < num_experts;
            const esimd::simd<uint32_t, 8> byte_off = esimd::simd<uint32_t, 8>(0u, 4u);
            if (router_bias != nullptr) {
              logits8 += esimd::gather<float, 8>(router_bias + e_base, byte_off, mask);
            }
            esimd::scatter<float, 8>(dst, byte_off, logits8, mask);
          }
        }
      });

  // Stage 2: 16-thread cooperative in-register SIMD32 Softmax/Sigmoid +
  // 1-barrier ping-pong Top-K (WGs 0..M_TILE-1) + concurrent shared_gate_w WG
  // (WG M_TILE on an idle Xe-core when do_shared is active).
  constexpr int kStage2Local = 16;
  constexpr uint32_t kStage2Slm = 512u;
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int n_stage2_wgs = M_TILE + (do_shared ? 1 : 0);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage2_wgs) * kStage2Local),
                        sycl::range<1>(kStage2Local)),
      stage1_ev, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage2Slm>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));

        if (wg == M_TILE) {
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kGateProps = xedeek::esimd_lsc::kLoadUncached32;
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign4;

          if (shared_gate_w == nullptr) {
            if (tid < M_TILE) {
              const float* post_in =
                  broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(tid) * 4u);
              esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(tid) * 4u,
                                           esimd::block_load<float, 4>(post_in, kPostProps),
                                           kPostProps);
            }
            return;
          }

          const int k_begin = ((tid * num_c32) / kStage2Local) * 32;
          const int k_end = (((tid + 1) * num_c32) / kStage2Local) * 32;
          const size_t h_sz = static_cast<size_t>(hidden);

          esimd::simd<float, 32> acc[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

          if (hidden >= 2048) {
            int c = k_begin;
            for (; c + 128 <= k_end; c += 128) {
              esimd::simd<sycl::half, 128> wh =
                  esimd::block_load<sycl::half, 128>(shared_gate_w + c, kGateProps);
              const esimd::simd<float, 32> w0 = wh.select<32, 1>(0);
              const esimd::simd<float, 32> w1 = wh.select<32, 1>(32);
              const esimd::simd<float, 32> w2 = wh.select<32, 1>(64);
              const esimd::simd<float, 32> w3 = wh.select<32, 1>(96);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
                    x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                          w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                          w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                          w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
              }
            }
            for (; c < k_end; c += 32) {
              const esimd::simd<float, 32> wv =
                  esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                acc[r] += xv * wv;
              }
            }
          } else {
            for (int c = tid * 32; c < hidden; c += kStage2Local * 32) {
              const esimd::simd<float, 32> wv =
                  esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                acc[r] += xv * wv;
              }
            }
          }

#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kStage2Local + tid) * 4),
                                           esimd::reduce<float>(acc[r], std::plus<>{}));
          }
          esimd::barrier();

          if (tid < M_TILE) {
            const float tot =
                esimd::reduce<float>(esimd::slm_block_load<float, kStage2Local>(
                                         static_cast<uint32_t>(tid * kStage2Local * 4)),
                                     std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const float* post_in =
                broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(tid) * 4u);
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(post_in, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(tid) * 4u, pv,
                                         kPostProps);
          }
          return;
        }

        // Top-K WG for token `wg`: thread `tid` holds experts [tid*32 .. tid*32+31]
        // entirely in 1 SIMD32 register (`4 GRFs`), avoiding all probability SLM traffic.
        const int tok = wg;
        const float* tok_logits =
            logits_scratch + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);
        int32_t* tok_ids = out_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        float* tok_wts = out_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k);

        const int base = tid * 32;
        const esimd::simd<int32_t, 32> lane_idx(base, 1);
        esimd::simd<float, 32> v = -1e30f;
        if (base + 32 <= num_experts) {
          constexpr auto kLogitLoadProps = xedeek::esimd_lsc::kLoadCached4;
          v = esimd::block_load<float, 32>(tok_logits + base, kLogitLoadProps);
        } else if (base < num_experts) {
          const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
          v.merge(esimd::gather<float, 32>(tok_logits + base, byte_off, lane_idx < num_experts),
                  lane_idx < num_experts);
        }

        esimd::simd<float, 32> p;
        if (use_sigmoid) {
          p = esimd_sigmoid<32>(v);
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
        } else {
          const float my_max = (base < num_experts) ? esimd::hmax<float>(v) : -1e30f;
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(tid) * 4u, my_max);
          esimd::barrier();
          const float max_v = esimd::hmax<float>(esimd::slm_block_load<float, 16>(256u));

          p = esimd::exp(v - max_v);
          if (base + 32 > num_experts) {
            p.merge(0.0f, lane_idx >= num_experts);
          }
          esimd::slm_scalar_store<float>(320u + static_cast<uint32_t>(tid) * 4u,
                                         esimd::reduce<float>(p, std::plus<>{}));
          esimd::barrier();

          const float sum_exp =
              esimd::reduce<float>(esimd::slm_block_load<float, 16>(320u), std::plus<>{});
          const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          p *= inv_sum;
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
        }

        const esimd::simd<int32_t, 16> k_idx(0, 1);
        esimd::simd<int32_t, 16> sel_ids = -1;
        esimd::simd<float, 16> sel_wts = 0.0f;
        float topk_sum = 0.0f;

        // Double-buffered 128B SLM ping-pong (1 barrier per k, 0 scalar scans).
        for (int k = 0; k < top_k; ++k) {
          float my_p = -2.0f;
          int32_t my_e = 1024;
          if (base < num_experts) {
            my_p = esimd::hmax<float>(p);
            esimd::simd<int32_t, 32> masked = 1024;
            masked.merge(lane_idx, p == my_p);
            my_e = esimd::hmin<int32_t>(masked);
          }
          const uint32_t bank = static_cast<uint32_t>(k & 1) * 128u;
          esimd::slm_scalar_store<float>(bank + static_cast<uint32_t>(tid) * 4u, my_p);
          esimd::slm_scalar_store<int32_t>(bank + 64u + static_cast<uint32_t>(tid) * 4u, my_e);
          esimd::barrier();

          const esimd::simd<float, 16> all_p = esimd::slm_block_load<float, 16>(bank);
          const esimd::simd<int32_t, 16> all_e = esimd::slm_block_load<int32_t, 16>(bank + 64u);
          const float g_p = esimd::hmax<float>(all_p);
          esimd::simd<int32_t, 16> g_masked = 1024;
          g_masked.merge(all_e, all_p == g_p);
          const int32_t g_e = esimd::hmin<int32_t>(g_masked);

          if ((g_e >> 5) == tid) {
            p.merge(-2.0f, lane_idx == g_e);
          }
          if (tid == 0) {
            const auto is_k = (k_idx == k);
            sel_ids.merge(g_e, is_k);
            sel_wts.merge(g_p, is_k);
            topk_sum += g_p;
          }
        }

        if (tid == 0) {
          int k_eff = top_k;
          const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
          if (!use_dyn) {
            const float mul =
                (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
            sel_wts *= mul;
          } else {
            const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
            const float target = moe_top_p * topk_sum;
            float kept_sum = 0.0f;
            k_eff = 0;
            for (int k = 0; k < top_k; ++k) {
              esimd::simd<float, 16> cur = 0.0f;
              cur.merge(sel_wts, k_idx == k);
              kept_sum += esimd::reduce<float>(cur, std::plus<>{});
              k_eff = k + 1;
              if (k_eff >= eff_min_k && kept_sum >= target) break;
            }
            const float mul =
                (kept_sum > 0.0f)
                    ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                    : route_scale;
            sel_wts *= mul;
            sel_ids.merge(-1, k_idx >= k_eff);
            sel_wts.merge(0.0f, k_idx >= k_eff);
          }

          const auto out_mask = k_idx < top_k;
          const esimd::simd<uint32_t, 16> out_off(0u, 4u);
          esimd::scatter<int32_t, 16>(tok_ids, out_off, sel_ids, out_mask);
          esimd::scatter<float, 16>(tok_wts, out_off, sel_wts, out_mask);
          if (out_k_eff != nullptr) out_k_eff[tok] = k_eff;
          if (slot_table_layer != nullptr && out_hot_slots != nullptr && out_hot_wts != nullptr) {
            int32_t* h_slots =
                out_hot_slots + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
            float* h_wts = out_hot_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
            int32_t hot_cnt = 0;
            for (int i = 0; i < k_eff; ++i) {
              const int32_t eid = static_cast<int32_t>(sel_ids[i]);
              if (eid >= 0) {
                const int32_t slot = static_cast<int32_t>(slot_table_layer[eid]);
                if (slot >= 0) {
                  h_slots[hot_cnt] = slot;
                  h_wts[hot_cnt] = static_cast<float>(sel_wts[i]);
                  ++hot_cnt;
                }
              }
            }
            for (int i = hot_cnt; i < top_k; ++i) {
              h_slots[i] = -1;
              h_wts[i] = 0.0f;
            }
          }
        }
      });
}

}  // namespace

sycl::event launch_moe_router_512_topk_m2_stage2_meta(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta) {
  constexpr int kLocal = 32;
  constexpr uint32_t kProbsBase = 1088u;                                  // 2 x 512 x 4 = 4,096 B
  constexpr uint32_t kSlmBytes = kProbsBase + 2u * 512u * sizeof(float);  // 5,184 B
  // Exact int32_t element offsets derived from DeviceHotBatchMeta (`esimd_abi_types.hpp`).
  constexpr size_t kOffGroupSlots = offsetof(DeviceHotBatchMeta, group_slots) / sizeof(int32_t);
  constexpr size_t kOffGroupCnt = offsetof(DeviceHotBatchMeta, group_tok_cnt) / sizeof(int32_t);
  constexpr size_t kOffGroupToks = offsetof(DeviceHotBatchMeta, group_tok_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupPairs = offsetof(DeviceHotBatchMeta, group_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupWts = offsetof(DeviceHotBatchMeta, group_tok_wts) / sizeof(int32_t);
  constexpr size_t kOffTokCnt = offsetof(DeviceHotBatchMeta, tok_hot_cnt) / sizeof(int32_t);
  constexpr size_t kOffTokPairs = offsetof(DeviceHotBatchMeta, tok_hot_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffNumGroups = offsetof(DeviceHotBatchMeta, num_groups) / sizeof(int32_t);

  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const size_t num_wgs = do_shared ? 2u : 1u;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        if (wg == 1) {
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign16;
          if (shared_gate_w == nullptr) {
            if (lid < 2) {
              const float* post_in =
                  broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(lid) * 4u);
              const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(post_in, kPostProps);
              esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(lid) * 4u, pv,
                                           kPostProps);
            }
            return;
          }
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached16;
          constexpr auto kGateProps = xedeek::esimd_lsc::kLoadStream16;
          const size_t h_sz = static_cast<size_t>(hidden);
          esimd::simd<float, 32> acc0 = 0.0f;
          esimd::simd<float, 32> acc1 = 0.0f;
          for (int c = lid * 32; c < hidden; c += kLocal * 32) {
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
            acc0 +=
                esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(x + c, kActProps)) * wv;
            acc1 += esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                        x + h_sz + static_cast<size_t>(c), kActProps)) *
                    wv;
          }
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid * 4),
                                         esimd::reduce<float>(acc0, std::plus<>{}));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((kLocal + lid) * 4),
                                         esimd::reduce<float>(acc1, std::plus<>{}));
          esimd::barrier();
          if (lid < 2) {
            const float tot = esimd::reduce<float>(
                esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>(lid * kLocal * 4)),
                std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const float* post_in =
                broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(lid) * 4u);
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(post_in, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(lid) * 4u, pv,
                                         kPostProps);
          }
          return;
        }

        // WG 0: Threads 0..15 process tok=0, threads 16..31 process tok=1.
        const int tok = lid >> 4;
        const int tid = lid & 15;
        const uint32_t tok_slm = static_cast<uint32_t>(tok) * 384u;

        const float* tok_logits =
            logits_scratch + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);
        int32_t* tok_ids = out_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        float* tok_wts = out_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k);

        const int base = tid * 32;
        const esimd::simd<int32_t, 32> lane_idx(base, 1);
        esimd::simd<float, 32> v = -1e30f;
        if (base + 32 <= num_experts) {
          constexpr auto kLogitLoadProps = xedeek::esimd_lsc::kLoadCached4;
          v = esimd::block_load<float, 32>(tok_logits + base, kLogitLoadProps);
        } else if (base < num_experts) {
          const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
          v.merge(esimd::gather<float, 32>(tok_logits + base, byte_off, lane_idx < num_experts),
                  lane_idx < num_experts);
        }

        esimd::simd<float, 32> p;
        if (use_sigmoid) {
          p = esimd_sigmoid<32>(v);
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
          const float my_cmax = (base < num_experts) ? esimd::hmax<float>(p) : -2.0f;
          esimd::slm_scalar_store<float>(tok_slm + static_cast<uint32_t>(tid) * 4u, my_cmax);
          esimd::slm_block_store<float, 32>(
              kProbsBase + static_cast<uint32_t>(tok) * 2048u + static_cast<uint32_t>(tid) * 128u,
              p);
          esimd::barrier();
        } else {
          const float my_max = (base < num_experts) ? esimd::hmax<float>(v) : -1e30f;
          esimd::slm_scalar_store<float>(tok_slm + 256u + static_cast<uint32_t>(tid) * 4u, my_max);
          esimd::barrier();
          const float max_v = esimd::hmax<float>(esimd::slm_block_load<float, 16>(tok_slm + 256u));

          p = esimd::exp(v - max_v);
          if (base + 32 > num_experts) {
            p.merge(0.0f, lane_idx >= num_experts);
          }
          esimd::slm_scalar_store<float>(tok_slm + 320u + static_cast<uint32_t>(tid) * 4u,
                                         esimd::reduce<float>(p, std::plus<>{}));
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
          const float my_cmax = (base < num_experts) ? esimd::hmax<float>(p) : -2.0f;
          esimd::slm_scalar_store<float>(tok_slm + static_cast<uint32_t>(tid) * 4u, my_cmax);
          esimd::slm_block_store<float, 32>(
              kProbsBase + static_cast<uint32_t>(tok) * 2048u + static_cast<uint32_t>(tid) * 128u,
              p);
          esimd::barrier();
        }

        if (tid == 0) {
          float inv_sum = 1.0f;
          if (!use_sigmoid) {
            const float sum_exp = esimd::reduce<float>(
                esimd::slm_block_load<float, 16>(tok_slm + 320u), std::plus<>{});
            inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          }

          const esimd::simd<int32_t, 16> k_idx(0, 1);
          const esimd::simd<int32_t, 32> lane32(0, 1);
          esimd::simd<float, 16> cmax = esimd::slm_block_load<float, 16>(tok_slm);
          esimd::simd<int32_t, 16> sel_ids = -1;
          esimd::simd<float, 16> sel_wts = 0.0f;
          float topk_sum = 0.0f;
          const uint32_t tok_probs = kProbsBase + static_cast<uint32_t>(tok) * 2048u;

          for (int k = 0; k < top_k; ++k) {
            const float g_p = esimd::hmax<float>(cmax);
            esimd::simd<int32_t, 16> cmask = 1024;
            cmask.merge(k_idx, cmax == g_p);
            const int32_t best_c = esimd::hmin<int32_t>(cmask);

            const uint32_t ch_off = tok_probs + static_cast<uint32_t>(best_c) * 128u;
            esimd::simd<float, 32> ch = esimd::slm_block_load<float, 32>(ch_off);
            esimd::simd<int32_t, 32> lmask = 1024;
            lmask.merge(lane32, ch == g_p);
            const int32_t best_l = esimd::hmin<int32_t>(lmask);

            ch.merge(-2.0f, lane32 == best_l);
            esimd::slm_block_store<float, 32>(ch_off, ch);
            cmax.merge(esimd::hmax<float>(ch), k_idx == best_c);

            const int32_t g_e = best_c * 32 + best_l;
            const float prob = g_p * inv_sum;
            const auto is_k = (k_idx == k);
            sel_ids.merge(g_e, is_k);
            sel_wts.merge(prob, is_k);
            topk_sum += prob;
          }

          int k_eff = top_k;
          const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
          if (!use_dyn) {
            const float mul =
                (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
            sel_wts *= mul;
          } else {
            const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
            const float target = moe_top_p * topk_sum;
            float kept_sum = 0.0f;
            k_eff = 0;
            for (int k = 0; k < top_k; ++k) {
              esimd::simd<float, 16> cur = 0.0f;
              cur.merge(sel_wts, k_idx == k);
              kept_sum += esimd::reduce<float>(cur, std::plus<>{});
              k_eff = k + 1;
              if (k_eff >= eff_min_k && kept_sum >= target) break;
            }
            const float mul =
                (kept_sum > 0.0f)
                    ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                    : route_scale;
            sel_wts *= mul;
            sel_ids.merge(-1, k_idx >= k_eff);
            sel_wts.merge(0.0f, k_idx >= k_eff);
          }

          const auto out_mask = k_idx < top_k;
          const esimd::simd<uint32_t, 16> out_off(0u, 4u);
          esimd::scatter<int32_t, 16>(tok_ids, out_off, sel_ids, out_mask);
          esimd::scatter<float, 16>(tok_wts, out_off, sel_wts, out_mask);
          if (out_k_eff != nullptr) out_k_eff[tok] = k_eff;

          esimd::slm_block_store<int32_t, 16>(768u + static_cast<uint32_t>(tok) * 64u, sel_ids);
          esimd::slm_block_store<float, 16>(896u + static_cast<uint32_t>(tok) * 64u, sel_wts);
          esimd::slm_scalar_store<int32_t>(1024u + static_cast<uint32_t>(tok) * 4u, k_eff);
        }
        esimd::barrier();

        if (lid == 0 && slot_table_layer != nullptr && out_batch_meta != nullptr) {
          esimd::simd<int32_t, 16> ids0 = esimd::slm_block_load<int32_t, 16>(768u);
          esimd::simd<int32_t, 16> ids1 = esimd::slm_block_load<int32_t, 16>(832u);
          const esimd::simd<float, 16> wts0 = esimd::slm_block_load<float, 16>(896u);
          const esimd::simd<float, 16> wts1 = esimd::slm_block_load<float, 16>(960u);
          const int32_t keff0 = esimd::slm_scalar_load<int32_t>(1024u);
          const int32_t keff1 = esimd::slm_scalar_load<int32_t>(1028u);

          // Vectorized 1-shot SIMD16 slot lookups for both tokens (2 gathers vs 16 serial loads).
          const esimd::simd<int32_t, 16> lane16(0, 1);
          const auto v0 = (lane16 < keff0) & (ids0 >= 0);
          const auto v1 = (lane16 < keff1) & (ids1 >= 0);
          esimd::simd<uint32_t, 16> safe0 = 0u;
          esimd::simd<uint32_t, 16> safe1 = 0u;
          safe0.merge(ids0.bit_cast_view<uint32_t>(), v0);
          safe1.merge(ids1.bit_cast_view<uint32_t>(), v1);
          esimd::simd<int32_t, 16> slots0(-1);
          esimd::simd<int32_t, 16> slots1(-1);
          slots0.merge(esimd::simd<int32_t, 16>(
                           esimd::gather<int16_t, 16>(slot_table_layer, safe0 * 2u, v0)),
                       v0);
          slots1.merge(esimd::simd<int32_t, 16>(
                           esimd::gather<int16_t, 16>(slot_table_layer, safe1 * 2u, v1)),
                       v1);

          int32_t* g_slots_out = out_batch_meta + kOffGroupSlots;
          int32_t* g_cnt_out = out_batch_meta + kOffGroupCnt;
          int32_t* g_toks_out = out_batch_meta + kOffGroupToks;
          int32_t* g_pairs_out = out_batch_meta + kOffGroupPairs;
          float* g_wts_out = reinterpret_cast<float*>(out_batch_meta + kOffGroupWts);
          int32_t* tok_cnt_out = out_batch_meta + kOffTokCnt;
          int32_t* tok_pairs_out = out_batch_meta + kOffTokPairs;

          esimd::simd<int32_t, 32> g_slots(-1);
          esimd::simd<int32_t, 32> g_cnts(0);
          esimd::simd<int32_t, 16> tp0(0);
          esimd::simd<int32_t, 16> tp1(0);
          int32_t num_g = 0;
          int32_t pid = 0;

          int32_t thc0 = 0;
          for (int k = 0; k < keff0; ++k) {
            const int32_t slot = static_cast<int32_t>(slots0[k]);
            if (slot < 0) continue;
            tp0[thc0] = pid;
            ++thc0;
            const int32_t g = num_g++;
            g_slots[g] = slot;
            g_cnts[g] = 1;
            const size_t gp = static_cast<size_t>(g) * 8u;
            g_toks_out[gp] = 0;
            g_pairs_out[gp] = pid;
            g_wts_out[gp] = static_cast<float>(wts0[k]);
            ++pid;
          }

          int32_t thc1 = 0;
          for (int k = 0; k < keff1; ++k) {
            const int32_t slot = static_cast<int32_t>(slots1[k]);
            if (slot < 0) continue;
            tp1[thc1] = pid;
            ++thc1;
            const uint32_t eq_mask = esimd::pack_mask(g_slots == slot);
            if (eq_mask != 0u) {
              const int32_t found = __builtin_ctz(eq_mask);
              const int32_t pos = static_cast<int32_t>(g_cnts[found]);
              g_cnts[found] = pos + 1;
              const size_t gp = static_cast<size_t>(found) * 8u + static_cast<size_t>(pos);
              g_toks_out[gp] = 1;
              g_pairs_out[gp] = pid;
              g_wts_out[gp] = static_cast<float>(wts1[k]);
            } else {
              const int32_t g = num_g++;
              g_slots[g] = slot;
              g_cnts[g] = 1;
              const size_t gp = static_cast<size_t>(g) * 8u;
              g_toks_out[gp] = 1;
              g_pairs_out[gp] = pid;
              g_wts_out[gp] = static_cast<float>(wts1[k]);
            }
            ++pid;
          }

          esimd::block_store<int32_t, 32>(g_slots_out, g_slots);
          esimd::block_store<int32_t, 32>(g_cnt_out, g_cnts);
          const esimd::simd<uint32_t, 16> tp_off(0u, 4u);
          esimd::scatter<int32_t, 16>(tok_pairs_out, tp_off, tp0, lane16 < thc0);
          esimd::scatter<int32_t, 16>(tok_pairs_out + top_k, tp_off, tp1, lane16 < thc1);
          tok_cnt_out[0] = thc0;
          tok_cnt_out[1] = thc1;
          out_batch_meta[kOffNumGroups] = num_g;
        }
      });
}

namespace {

template <int M_TILE>
sycl::event launch_moe_router_512_topk_mb_stage2_meta_impl(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta) {
  static_assert(M_TILE == 3 || M_TILE == 4, "M_TILE must be 3 or 4");
  constexpr int kLocal = 64;
  constexpr uint32_t kIdsSlmOff = 1536u;   // 4 * 384 B Top-K ping-pong
  constexpr uint32_t kWtsSlmOff = 1792u;   // + 4 * 64 B ids
  constexpr uint32_t kKeffSlmOff = 2048u;  // + 4 * 64 B wts
  constexpr uint32_t kSlmBytes = 2080u;
  constexpr size_t kOffGroupSlots = offsetof(DeviceHotBatchMeta, group_slots) / sizeof(int32_t);
  constexpr size_t kOffGroupCnt = offsetof(DeviceHotBatchMeta, group_tok_cnt) / sizeof(int32_t);
  constexpr size_t kOffGroupToks = offsetof(DeviceHotBatchMeta, group_tok_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupPairs = offsetof(DeviceHotBatchMeta, group_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupWts = offsetof(DeviceHotBatchMeta, group_tok_wts) / sizeof(int32_t);
  constexpr size_t kOffTokCnt = offsetof(DeviceHotBatchMeta, tok_hot_cnt) / sizeof(int32_t);
  constexpr size_t kOffTokPairs = offsetof(DeviceHotBatchMeta, tok_hot_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffNumGroups = offsetof(DeviceHotBatchMeta, num_groups) / sizeof(int32_t);

  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const size_t num_wgs = do_shared ? 2u : 1u;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        if (wg == 1) {
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign16;
          if (shared_gate_w == nullptr) {
            if (lid < M_TILE) {
              const float* post_in =
                  broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(lid) * 4u);
              const esimd::simd<float, 4> pv = esimd::block_load<float, 4>(post_in, kPostProps);
              esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(lid) * 4u, pv,
                                           kPostProps);
            }
            return;
          }
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached16;
          constexpr auto kGateProps = xedeek::esimd_lsc::kLoadStream16;
          const size_t h_sz = static_cast<size_t>(hidden);
          esimd::simd<float, 32> acc[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;
          for (int c = lid * 32; c < hidden; c += kLocal * 32) {
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              acc[r] +=
                  esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                      x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps)) *
                  wv;
            }
          }
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kLocal + lid) * 4),
                                           esimd::reduce<float>(acc[r], std::plus<>{}));
          }
          esimd::barrier();
          if (lid < M_TILE) {
            const esimd::simd<float, 32> p0 =
                esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * kLocal * 4));
            const esimd::simd<float, 32> p1 =
                esimd::slm_block_load<float, 32>(static_cast<uint32_t>((lid * kLocal + 32) * 4));
            const float tot = esimd::reduce<float>(p0 + p1, std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const float* post_in =
                broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(lid) * 4u);
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(post_in, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(lid) * 4u, pv,
                                         kPostProps);
          }
          return;
        }

        // WG 0: 16 threads per token (tok = lid >> 4, tid = lid & 15).
        const int tok = lid >> 4;
        const int tid = lid & 15;
        const bool active = (tok < M_TILE);
        const uint32_t tok_slm = static_cast<uint32_t>(tok) * 384u;

        const int base = tid * 32;
        const esimd::simd<int32_t, 32> lane_idx(base, 1);
        esimd::simd<float, 32> v = -1e30f;
        if (active) {
          const float* tok_logits =
              logits_scratch + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);
          if (base + 32 <= num_experts) {
            constexpr auto kLogitLoadProps = xedeek::esimd_lsc::kLoadCached4;
            v = esimd::block_load<float, 32>(tok_logits + base, kLogitLoadProps);
          } else if (base < num_experts) {
            const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
            v.merge(esimd::gather<float, 32>(tok_logits + base, byte_off, lane_idx < num_experts),
                    lane_idx < num_experts);
          }
        }

        esimd::simd<float, 32> p = -2.0f;
        if (use_sigmoid) {
          if (active) {
            p = esimd_sigmoid<32>(v);
            if (base + 32 > num_experts) {
              p.merge(-2.0f, lane_idx >= num_experts);
            }
          }
        } else {
          if (active) {
            const float my_max = (base < num_experts) ? esimd::hmax<float>(v) : -1e30f;
            esimd::slm_scalar_store<float>(tok_slm + 256u + static_cast<uint32_t>(tid) * 4u,
                                           my_max);
          }
          esimd::barrier();
          if (active) {
            const float max_v =
                esimd::hmax<float>(esimd::slm_block_load<float, 16>(tok_slm + 256u));
            p = esimd::exp(v - max_v);
            if (base + 32 > num_experts) {
              p.merge(0.0f, lane_idx >= num_experts);
            }
            esimd::slm_scalar_store<float>(tok_slm + 320u + static_cast<uint32_t>(tid) * 4u,
                                           esimd::reduce<float>(p, std::plus<>{}));
          }
          esimd::barrier();
          if (active) {
            const float sum_exp = esimd::reduce<float>(
                esimd::slm_block_load<float, 16>(tok_slm + 320u), std::plus<>{});
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            p *= inv_sum;
            if (base + 32 > num_experts) {
              p.merge(-2.0f, lane_idx >= num_experts);
            }
          }
        }

        const esimd::simd<int32_t, 16> k_idx(0, 1);
        esimd::simd<int32_t, 16> sel_ids = -1;
        esimd::simd<float, 16> sel_wts = 0.0f;
        float topk_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
          const uint32_t bank = tok_slm + static_cast<uint32_t>(k & 1) * 128u;
          if (active) {
            float my_p = -2.0f;
            int32_t my_e = 1024;
            if (base < num_experts) {
              my_p = esimd::hmax<float>(p);
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(lane_idx, p == my_p);
              my_e = esimd::hmin<int32_t>(masked);
            }
            esimd::slm_scalar_store<float>(bank + static_cast<uint32_t>(tid) * 4u, my_p);
            esimd::slm_scalar_store<int32_t>(bank + 64u + static_cast<uint32_t>(tid) * 4u, my_e);
          }
          esimd::barrier();

          if (active) {
            const esimd::simd<float, 16> all_p = esimd::slm_block_load<float, 16>(bank);
            const esimd::simd<int32_t, 16> all_e = esimd::slm_block_load<int32_t, 16>(bank + 64u);
            const float g_p = esimd::hmax<float>(all_p);
            esimd::simd<int32_t, 16> g_masked = 1024;
            g_masked.merge(all_e, all_p == g_p);
            const int32_t g_e = esimd::hmin<int32_t>(g_masked);

            if ((g_e >> 5) == tid) {
              p.merge(-2.0f, lane_idx == g_e);
            }
            if (tid == 0) {
              const auto is_k = (k_idx == k);
              sel_ids.merge(g_e, is_k);
              sel_wts.merge(g_p, is_k);
              topk_sum += g_p;
            }
          }
        }

        if (active && tid == 0) {
          int k_eff = top_k;
          const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
          if (!use_dyn) {
            const float mul =
                (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
            sel_wts *= mul;
          } else {
            const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
            const float target = moe_top_p * topk_sum;
            float kept_sum = 0.0f;
            k_eff = 0;
            for (int k = 0; k < top_k; ++k) {
              esimd::simd<float, 16> cur = 0.0f;
              cur.merge(sel_wts, k_idx == k);
              kept_sum += esimd::reduce<float>(cur, std::plus<>{});
              k_eff = k + 1;
              if (k_eff >= eff_min_k && kept_sum >= target) break;
            }
            const float mul =
                (kept_sum > 0.0f)
                    ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                    : route_scale;
            sel_wts *= mul;
            sel_ids.merge(-1, k_idx >= k_eff);
            sel_wts.merge(0.0f, k_idx >= k_eff);
          }

          int32_t* tok_ids = out_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
          float* tok_wts = out_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
          const auto out_mask = k_idx < top_k;
          const esimd::simd<uint32_t, 16> out_off(0u, 4u);
          esimd::scatter<int32_t, 16>(tok_ids, out_off, sel_ids, out_mask);
          esimd::scatter<float, 16>(tok_wts, out_off, sel_wts, out_mask);
          if (out_k_eff != nullptr) out_k_eff[tok] = k_eff;

          esimd::slm_block_store<int32_t, 16>(kIdsSlmOff + static_cast<uint32_t>(tok) * 64u,
                                              sel_ids);
          esimd::slm_block_store<float, 16>(kWtsSlmOff + static_cast<uint32_t>(tok) * 64u, sel_wts);
          esimd::slm_scalar_store<int32_t>(kKeffSlmOff + static_cast<uint32_t>(tok) * 4u, k_eff);
        }
        esimd::barrier();

        if (lid == 0 && slot_table_layer != nullptr && out_batch_meta != nullptr) {
          int32_t* g_slots_out = out_batch_meta + kOffGroupSlots;
          int32_t* g_cnt_out = out_batch_meta + kOffGroupCnt;
          int32_t* g_toks_out = out_batch_meta + kOffGroupToks;
          int32_t* g_pairs_out = out_batch_meta + kOffGroupPairs;
          float* g_wts_out = reinterpret_cast<float*>(out_batch_meta + kOffGroupWts);
          int32_t* tok_cnt_out = out_batch_meta + kOffTokCnt;
          int32_t* tok_pairs_out = out_batch_meta + kOffTokPairs;

          esimd::simd<int32_t, 32> g_slots0(-1);
          esimd::simd<int32_t, 32> g_slots1(-1);
          esimd::simd<int32_t, 32> g_cnts0(0);
          esimd::simd<int32_t, 32> g_cnts1(0);
          const esimd::simd<int32_t, 16> lane16(0, 1);
          const esimd::simd<uint32_t, 16> tp_off(0u, 4u);
          int32_t num_g = 0;
          int32_t pid = 0;

          for (int r = 0; r < M_TILE; ++r) {
            esimd::simd<int32_t, 16> ids =
                esimd::slm_block_load<int32_t, 16>(kIdsSlmOff + static_cast<uint32_t>(r) * 64u);
            const esimd::simd<float, 16> wts =
                esimd::slm_block_load<float, 16>(kWtsSlmOff + static_cast<uint32_t>(r) * 64u);
            const int32_t keff =
                esimd::slm_scalar_load<int32_t>(kKeffSlmOff + static_cast<uint32_t>(r) * 4u);

            const auto vr = (lane16 < keff) & (ids >= 0);
            esimd::simd<uint32_t, 16> safe = 0u;
            safe.merge(ids.bit_cast_view<uint32_t>(), vr);
            esimd::simd<int32_t, 16> slots(-1);
            slots.merge(esimd::simd<int32_t, 16>(
                            esimd::gather<int16_t, 16>(slot_table_layer, safe * 2u, vr)),
                        vr);

            esimd::simd<int32_t, 16> tpr(0);
            int32_t thc = 0;
            for (int k = 0; k < keff; ++k) {
              const int32_t slot = static_cast<int32_t>(slots[k]);
              if (slot < 0) continue;
              tpr[thc] = pid;
              ++thc;

              const uint32_t eq0 = esimd::pack_mask(g_slots0 == slot);
              const uint32_t eq1 = (num_g > 32) ? esimd::pack_mask(g_slots1 == slot) : 0u;
              int32_t found = -1;
              if (eq0 != 0u) {
                found = __builtin_ctz(eq0);
              } else if (eq1 != 0u) {
                found = 32 + __builtin_ctz(eq1);
              }
              if (found >= 0) {
                const int32_t pos = (found < 32) ? static_cast<int32_t>(g_cnts0[found])
                                                 : static_cast<int32_t>(g_cnts1[found - 32]);
                if (found < 32) {
                  g_cnts0[found] = pos + 1;
                } else {
                  g_cnts1[found - 32] = pos + 1;
                }
                const size_t gp = static_cast<size_t>(found) * 8u + static_cast<size_t>(pos);
                g_toks_out[gp] = r;
                g_pairs_out[gp] = pid;
                g_wts_out[gp] = static_cast<float>(wts[k]);
              } else {
                const int32_t g = num_g++;
                if (g < 32) {
                  g_slots0[g] = slot;
                  g_cnts0[g] = 1;
                } else {
                  g_slots1[g - 32] = slot;
                  g_cnts1[g - 32] = 1;
                }
                const size_t gp = static_cast<size_t>(g) * 8u;
                g_toks_out[gp] = r;
                g_pairs_out[gp] = pid;
                g_wts_out[gp] = static_cast<float>(wts[k]);
              }
              ++pid;
            }
            esimd::scatter<int32_t, 16>(tok_pairs_out + r * top_k, tp_off, tpr, lane16 < thc);
            tok_cnt_out[r] = thc;
          }

          esimd::block_store<int32_t, 32>(g_slots_out, g_slots0);
          esimd::block_store<int32_t, 32>(g_slots_out + 32, g_slots1);
          esimd::block_store<int32_t, 32>(g_cnt_out, g_cnts0);
          esimd::block_store<int32_t, 32>(g_cnt_out + 32, g_cnts1);
          out_batch_meta[kOffNumGroups] = num_g;
        }
      });
}

}  // namespace

sycl::event launch_moe_router_512_topk_mb_stage2_meta(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta, int m) {
  if (m == 2) {
    return launch_moe_router_512_topk_m2_stage2_meta(
        q, x, logits_scratch, out_ids, out_wts, out_k_eff, num_experts, hidden, top_k, use_sigmoid,
        norm_topk_prob, route_scale, moe_top_p, moe_min_k, shared_gate_w, mlp_hc_post,
        out_shared_hc_post, broadcast_mlp_post, slot_table_layer, out_batch_meta);
  }
  if (m == 3) {
    return launch_moe_router_512_topk_mb_stage2_meta_impl<3>(
        q, x, logits_scratch, out_ids, out_wts, out_k_eff, num_experts, hidden, top_k, use_sigmoid,
        norm_topk_prob, route_scale, moe_top_p, moe_min_k, shared_gate_w, mlp_hc_post,
        out_shared_hc_post, broadcast_mlp_post, slot_table_layer, out_batch_meta);
  }
  if (m == 4) {
    return launch_moe_router_512_topk_mb_stage2_meta_impl<4>(
        q, x, logits_scratch, out_ids, out_wts, out_k_eff, num_experts, hidden, top_k, use_sigmoid,
        norm_topk_prob, route_scale, moe_top_p, moe_min_k, shared_gate_w, mlp_hc_post,
        out_shared_hc_post, broadcast_mlp_post, slot_table_layer, out_batch_meta);
  }
  throw std::invalid_argument("launch_moe_router_512_topk_mb_stage2_meta requires m in {2, 3, 4}");
}

sycl::event launch_gdn_ab_proj_f16(sycl::queue& q, const sycl::half* x, const sycl::half* wa,
                                   const sycl::half* wb, sycl::half* out_a, sycl::half* out_b,
                                   int num_v_heads, int hidden, int m) {
  if (num_v_heads <= 0 || hidden <= 0 || (hidden % 32) != 0 || m <= 0) {
    throw std::invalid_argument("launch_gdn_ab_proj_f16 requires nv>0, hidden%32==0, m>=1");
  }
  const bool use_40t = ((hidden % 1280) == 0);
  auto dispatch_tile = [&](const sycl::half* xs, sycl::half* as, sycl::half* bs,
                           int cm) -> sycl::event {
    if (use_40t) {
      switch (cm) {
        case 1:
          return launch_gdn_ab_proj_f16_impl<1, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 2:
          return launch_gdn_ab_proj_f16_impl<2, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 3:
          return launch_gdn_ab_proj_f16_impl<3, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 4:
          return launch_gdn_ab_proj_f16_impl<4, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 5:
          return launch_gdn_ab_proj_f16_impl<5, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 6:
          return launch_gdn_ab_proj_f16_impl<6, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        case 7:
          return launch_gdn_ab_proj_f16_impl<7, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
        default:
          return launch_gdn_ab_proj_f16_impl<8, 40>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      }
    }
    switch (cm) {
      case 1:
        return launch_gdn_ab_proj_f16_impl<1, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 2:
        return launch_gdn_ab_proj_f16_impl<2, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 3:
        return launch_gdn_ab_proj_f16_impl<3, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 4:
        return launch_gdn_ab_proj_f16_impl<4, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 5:
        return launch_gdn_ab_proj_f16_impl<5, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 6:
        return launch_gdn_ab_proj_f16_impl<6, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      case 7:
        return launch_gdn_ab_proj_f16_impl<7, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
      default:
        return launch_gdn_ab_proj_f16_impl<8, 16>(q, xs, wa, wb, as, bs, num_v_heads, hidden);
    }
  };
  if (m <= 8) {
    return dispatch_tile(x, out_a, out_b, m);
  }
  sycl::event last_ev{};
  for (int off = 0; off < m; off += 8) {
    const int cm = std::min(8, m - off);
    last_ev =
        dispatch_tile(x + static_cast<size_t>(off) * static_cast<size_t>(hidden),
                      out_a + static_cast<size_t>(off) * static_cast<size_t>(num_v_heads),
                      out_b + static_cast<size_t>(off) * static_cast<size_t>(num_v_heads), cm);
  }
  return last_ev;
}

// ---------------------------------------------------------------------------
// Kernel 10: 512E MoE Router GEMV + Exact Top-K + Optional Shared Gate (0 spill)
// ---------------------------------------------------------------------------
sycl::event launch_moe_router_512_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const float* router_bias,
                                       float* logits_scratch, int32_t* out_ids, float* out_wts,
                                       int32_t* out_k_eff, int num_experts, int hidden, int top_k,
                                       bool use_sigmoid, bool norm_topk_prob, float route_scale,
                                       float moe_top_p, int moe_min_k,
                                       const sycl::half* shared_gate_w, const float* mlp_hc_post,
                                       float* out_shared_hc_post, int m, bool broadcast_mlp_post) {
  if (num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      hidden <= 0 || (hidden % 32) != 0 || m <= 0 || m > 8) {
    throw std::invalid_argument(
        "launch_moe_router_512_topk requires E in [1..512], top_k in [1..16], hidden%32==0, m in "
        "[1..8]");
  }

  switch (m) {
    case 1:
      return launch_moe_router_512_topk_impl<1>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 2:
      return launch_moe_router_512_topk_impl<2>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 3:
      return launch_moe_router_512_topk_impl<3>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 4:
      return launch_moe_router_512_topk_impl<4>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 5:
      return launch_moe_router_512_topk_impl<5>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 6:
      return launch_moe_router_512_topk_impl<6>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    case 7:
      return launch_moe_router_512_topk_impl<7>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
    default:
      return launch_moe_router_512_topk_impl<8>(
          q, x, router_w, router_bias, logits_scratch, out_ids, out_wts, out_k_eff, num_experts,
          hidden, top_k, use_sigmoid, norm_topk_prob, route_scale, moe_top_p, moe_min_k,
          shared_gate_w, mlp_hc_post, out_shared_hc_post, broadcast_mlp_post);
  }
}

sycl::event launch_moe_router_512_topk_prefill(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff, int num_experts,
    int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob, float route_scale,
    float moe_top_p, int moe_min_k, const sycl::half* shared_gate_w, const float* mlp_hc_post,
    float* out_shared_hc_post, int m, bool broadcast_mlp_post) {
  if (num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      hidden <= 0 || (hidden % 32) != 0 || m <= 0 || m > 512) {
    throw std::invalid_argument(
        "launch_moe_router_512_topk_prefill requires E in [1..512], top_k in [1..16], hidden%32==0,"
        " m in [1..512]");
  }

  constexpr int kTileM = 8;
  constexpr int kExpertsPerWg = 8;
  constexpr int kSplitK = 4;
  constexpr int kStage1Local = kExpertsPerWg * kSplitK;  // 32 threads/WG
  constexpr uint32_t kStage1Slm =
      static_cast<uint32_t>(kTileM * kStage1Local) * sizeof(float);  // 1024 B

  const int n_m_tiles = (m + kTileM - 1) / kTileM;
  const int n_e_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;

  sycl::event stage1_ev = q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_m_tiles),
                                       static_cast<size_t>(n_e_wgs) * kStage1Local),
                        sycl::range<2>(1u, kStage1Local)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage1Slm>();
        const int wg_m = static_cast<int>(item.get_group(0));
        const int wg_e = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_e = lid / kSplitK;
        const int s = lid % kSplitK;
        const int e = wg_e * kExpertsPerWg + local_e;
        const int tok_base = wg_m * kTileM;
        const int valid_m = ((m - tok_base) < kTileM) ? (m - tok_base) : kTileM;

        constexpr auto kWeightProps = kScaleProps;
        const int k_begin = ((s * num_c32) / kSplitK) * 32;
        const int k_end = (((s + 1) * num_c32) / kSplitK) * 32;

        esimd::simd<float, 32> acc[kTileM];
#pragma unroll
        for (int r = 0; r < kTileM; ++r) acc[r] = 0.0f;

        if (e < num_experts) {
          const size_t h_sz = static_cast<size_t>(hidden);
          const sycl::half* w_row = router_w + static_cast<size_t>(e) * h_sz;
          if ((hidden % 512) == 0) {
            for (int c = k_begin; c + 128 <= k_end; c += 128) {
              esimd::simd<sycl::half, 128> wh =
                  esimd::block_load<sycl::half, 128>(w_row + c, kWeightProps);
              const esimd::simd<float, 32> w0 = wh.select<32, 1>(0);
              const esimd::simd<float, 32> w1 = wh.select<32, 1>(32);
              const esimd::simd<float, 32> w2 = wh.select<32, 1>(64);
              const esimd::simd<float, 32> w3 = wh.select<32, 1>(96);

              for (int r = 0; r < valid_m; ++r) {
                esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
                    x + static_cast<size_t>(tok_base + r) * h_sz + static_cast<size_t>(c),
                    kActProps);
                acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                          w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                          w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                          w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
              }
            }
          } else {
            for (int c = s * 32; c < hidden; c += kSplitK * 32) {
              const esimd::simd<float, 32> wv =
                  esimd::block_load<sycl::half, 32>(w_row + c, kWeightProps);
              for (int r = 0; r < valid_m; ++r) {
                const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(tok_base + r) * h_sz + static_cast<size_t>(c),
                    kActProps);
                acc[r] += xv * wv;
              }
            }
          }
        }

        for (int r = 0; r < valid_m; ++r) {
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kStage1Local + lid) * 4),
                                         esimd::reduce<float>(acc[r], std::plus<>{}));
        }
        esimd::barrier();

        if (lid < valid_m) {
          esimd::simd<float, 32> parts =
              esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * kStage1Local * 4));
          esimd::simd<float, 8> logits8 = parts.select<8, 4>(0) + parts.select<8, 4>(1) +
                                          parts.select<8, 4>(2) + parts.select<8, 4>(3);

          const int e_base = wg_e * kExpertsPerWg;
          float* dst = logits_scratch +
                       static_cast<size_t>(tok_base + lid) * static_cast<size_t>(num_experts) +
                       static_cast<size_t>(e_base);
          if (e_base + 8 <= num_experts) {
            if (router_bias != nullptr) {
              constexpr auto kBiasProps = xedeek::esimd_lsc::kLoadCached4;
              logits8 += esimd::block_load<float, 8>(router_bias + e_base, kBiasProps);
            }
            esimd::block_store<float, 8>(dst, logits8, kLogitStoreProps);
          } else {
            const esimd::simd<int32_t, 8> lane(0, 1);
            const auto mask = (e_base + lane) < num_experts;
            const esimd::simd<uint32_t, 8> byte_off = esimd::simd<uint32_t, 8>(0u, 4u);
            if (router_bias != nullptr) {
              logits8 += esimd::gather<float, 8>(router_bias + e_base, byte_off, mask);
            }
            esimd::scatter<float, 8>(dst, byte_off, logits8, mask);
          }
        }
      });

  constexpr int kStage2Local = 16;
  constexpr uint32_t kStage2Slm = 512u;
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int n_stage2_wgs = m + (do_shared ? n_m_tiles : 0);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage2_wgs) * kStage2Local),
                        sycl::range<1>(kStage2Local)),
      stage1_ev, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage2Slm>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));

        if (wg >= m) {
          const int tok_base = (wg - m) * kTileM;
          const int valid_m = ((m - tok_base) < kTileM) ? (m - tok_base) : kTileM;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kGateProps = xedeek::esimd_lsc::kLoadUncached32;
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign4;

          if (shared_gate_w == nullptr) {
            if (tid < valid_m) {
              const int t = tok_base + tid;
              const float* post_in =
                  broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(t) * 4u);
              esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(t) * 4u,
                                           esimd::block_load<float, 4>(post_in, kPostProps),
                                           kPostProps);
            }
            return;
          }

          const size_t h_sz = static_cast<size_t>(hidden);
          esimd::simd<float, 32> acc[kTileM];
#pragma unroll
          for (int r = 0; r < kTileM; ++r) acc[r] = 0.0f;
          for (int c = tid * 32; c < hidden; c += kStage2Local * 32) {
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
            for (int r = 0; r < valid_m; ++r) {
              const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                  x + static_cast<size_t>(tok_base + r) * h_sz + static_cast<size_t>(c), kActProps);
              acc[r] += xv * wv;
            }
          }
          for (int r = 0; r < valid_m; ++r) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kStage2Local + tid) * 4),
                                           esimd::reduce<float>(acc[r], std::plus<>{}));
          }
          esimd::barrier();
          if (tid < valid_m) {
            const int t = tok_base + tid;
            const float tot =
                esimd::reduce<float>(esimd::slm_block_load<float, kStage2Local>(
                                         static_cast<uint32_t>(tid * kStage2Local * 4)),
                                     std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const float* post_in =
                broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(t) * 4u);
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(post_in, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(t) * 4u, pv,
                                         kPostProps);
          }
          return;
        }

        const int tok = wg;
        const float* tok_logits =
            logits_scratch + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);
        int32_t* tok_ids = out_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        float* tok_wts = out_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k);

        const int base = tid * 32;
        const esimd::simd<int32_t, 32> lane_idx(base, 1);
        esimd::simd<float, 32> v = -1e30f;
        if (base + 32 <= num_experts) {
          constexpr auto kLogitLoadProps = xedeek::esimd_lsc::kLoadCached4;
          v = esimd::block_load<float, 32>(tok_logits + base, kLogitLoadProps);
        } else if (base < num_experts) {
          const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
          v.merge(esimd::gather<float, 32>(tok_logits + base, byte_off, lane_idx < num_experts),
                  lane_idx < num_experts);
        }

        esimd::simd<float, 32> p;
        if (use_sigmoid) {
          p = esimd_sigmoid<32>(v);
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
        } else {
          const float my_max = (base < num_experts) ? esimd::hmax<float>(v) : -1e30f;
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(tid) * 4u, my_max);
          esimd::barrier();
          const float max_v = esimd::hmax<float>(esimd::slm_block_load<float, 16>(256u));

          p = esimd::exp(v - max_v);
          if (base + 32 > num_experts) {
            p.merge(0.0f, lane_idx >= num_experts);
          }
          esimd::slm_scalar_store<float>(320u + static_cast<uint32_t>(tid) * 4u,
                                         esimd::reduce<float>(p, std::plus<>{}));
          esimd::barrier();

          const float sum_exp =
              esimd::reduce<float>(esimd::slm_block_load<float, 16>(320u), std::plus<>{});
          const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          p *= inv_sum;
          if (base + 32 > num_experts) {
            p.merge(-2.0f, lane_idx >= num_experts);
          }
        }

        const esimd::simd<int32_t, 16> k_idx(0, 1);
        esimd::simd<int32_t, 16> sel_ids = -1;
        esimd::simd<float, 16> sel_wts = 0.0f;
        float topk_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
          float my_p = -2.0f;
          int32_t my_e = 1024;
          if (base < num_experts) {
            my_p = esimd::hmax<float>(p);
            esimd::simd<int32_t, 32> masked = 1024;
            masked.merge(lane_idx, p == my_p);
            my_e = esimd::hmin<int32_t>(masked);
          }
          const uint32_t bank = static_cast<uint32_t>(k & 1) * 128u;
          esimd::slm_scalar_store<float>(bank + static_cast<uint32_t>(tid) * 4u, my_p);
          esimd::slm_scalar_store<int32_t>(bank + 64u + static_cast<uint32_t>(tid) * 4u, my_e);
          esimd::barrier();

          const esimd::simd<float, 16> all_p = esimd::slm_block_load<float, 16>(bank);
          const esimd::simd<int32_t, 16> all_e = esimd::slm_block_load<int32_t, 16>(bank + 64u);
          const float g_p = esimd::hmax<float>(all_p);
          esimd::simd<int32_t, 16> g_masked = 1024;
          g_masked.merge(all_e, all_p == g_p);
          const int32_t g_e = esimd::hmin<int32_t>(g_masked);

          if ((g_e >> 5) == tid) {
            p.merge(-2.0f, lane_idx == g_e);
          }
          if (tid == 0) {
            const auto is_k = (k_idx == k);
            sel_ids.merge(g_e, is_k);
            sel_wts.merge(g_p, is_k);
            topk_sum += g_p;
          }
        }

        if (tid == 0) {
          int k_eff = top_k;
          const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
          if (!use_dyn) {
            const float mul =
                (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
            sel_wts *= mul;
          } else {
            const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
            const float target = moe_top_p * topk_sum;
            float kept_sum = 0.0f;
            k_eff = 0;
            for (int k = 0; k < top_k; ++k) {
              esimd::simd<float, 16> cur = 0.0f;
              cur.merge(sel_wts, k_idx == k);
              kept_sum += esimd::reduce<float>(cur, std::plus<>{});
              k_eff = k + 1;
              if (k_eff >= eff_min_k && kept_sum >= target) break;
            }
            const float mul =
                (kept_sum > 0.0f)
                    ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                    : route_scale;
            sel_wts *= mul;
            sel_ids.merge(-1, k_idx >= k_eff);
            sel_wts.merge(0.0f, k_idx >= k_eff);
          }

          const auto out_mask = k_idx < top_k;
          const esimd::simd<uint32_t, 16> out_off(0u, 4u);
          esimd::scatter<int32_t, 16>(tok_ids, out_off, sel_ids, out_mask);
          esimd::scatter<float, 16>(tok_wts, out_off, sel_wts, out_mask);
          if (out_k_eff != nullptr) out_k_eff[tok] = k_eff;
        }
      });
}

namespace {

template <int M_TILE>
sycl::event launch_moe_router_stage1_with_shared_gu_impl(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter) {
  static_assert(M_TILE >= 1 && M_TILE <= 4, "M_TILE must be in 1..4");
  constexpr int kLocal = 16;
  constexpr int kExpertsPerWg = 4;
  constexpr int kRouterSplitK = 4;
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kSharedSplitK = 16;
  // SLM: router needs M_TILE*16*4 <= 128B; shared_gu needs 16 * 2 * M_TILE * 16 * 4 (2KB / 4KB).
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kBranchBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kThreadSlmBytes = 2u * kBranchBytes;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;

  const int router_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;
  const int num_k_groups = hidden / kGroup;
  const int num_sh_tiles = sh_inter / kTileN;
  const int total_wgs = router_wgs + num_sh_tiles;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        if (wg < router_wgs) {
          const int local_e = lid / kRouterSplitK;
          const int s = lid % kRouterSplitK;
          const int e = wg * kExpertsPerWg + local_e;

          const int k_begin = ((s * num_c32) / kRouterSplitK) * 32;
          const int k_end = (((s + 1) * num_c32) / kRouterSplitK) * 32;

          esimd::simd<float, 32> acc[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

          if (e < num_experts) {
            const size_t h_sz = static_cast<size_t>(hidden);
            const sycl::half* w_row = router_w + static_cast<size_t>(e) * h_sz;
            if ((hidden % 512) == 0) {
              for (int c = k_begin; c + 128 <= k_end; c += 128) {
                esimd::simd<sycl::half, 128> wh =
                    esimd::block_load<sycl::half, 128>(w_row + c, kScaleProps);
                const esimd::simd<float, 32> w0 = wh.select<32, 1>(0);
                const esimd::simd<float, 32> w1 = wh.select<32, 1>(32);
                const esimd::simd<float, 32> w2 = wh.select<32, 1>(64);
                const esimd::simd<float, 32> w3 = wh.select<32, 1>(96);

#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
                      x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                  acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                            w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                            w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                            w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
                }
              }
            } else {
              for (int c = s * 32; c < hidden; c += kRouterSplitK * 32) {
                const esimd::simd<float, 32> wv =
                    esimd::block_load<sycl::half, 32>(w_row + c, kScaleProps);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
                      x + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
                  acc[r] += xv * wv;
                }
              }
            }
          }

#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_scalar_store<float>(static_cast<uint32_t>((r * kLocal + lid) * 4),
                                           esimd::reduce<float>(acc[r], std::plus<>{}));
          }
          esimd::barrier();

          if (lid < M_TILE) {
            esimd::simd<float, 16> parts =
                esimd::slm_block_load<float, 16>(static_cast<uint32_t>(lid * kLocal * 4));
            esimd::simd<float, 4> logits4 = parts.select<4, 4>(0) + parts.select<4, 4>(1) +
                                            parts.select<4, 4>(2) + parts.select<4, 4>(3);

            const int e_base = wg * kExpertsPerWg;
            float* dst = logits_scratch +
                         static_cast<size_t>(lid) * static_cast<size_t>(num_experts) +
                         static_cast<size_t>(e_base);
            if (e_base + 4 <= num_experts) {
              if (router_bias != nullptr) {
                logits4 += esimd::block_load<float, 4>(router_bias + e_base, kMetaProps);
              }
              esimd::block_store<float, 4>(dst, logits4, kLogitStoreProps);
            } else {
              const esimd::simd<int32_t, 4> lane(0, 1);
              const auto mask = (e_base + lane) < num_experts;
              const esimd::simd<uint32_t, 4> byte_off(0u, 4u);
              if (router_bias != nullptr) {
                logits4 += esimd::gather<float, 4>(router_bias + e_base, byte_off, mask);
              }
              esimd::scatter<float, 4>(dst, byte_off, logits4, mask);
            }
          }
          return;
        }

        // Shared-Expert W4A16_G128 Gate+Up+SiLU (1 tile/WG x 16 Split-K = 16 threads/WG)
        const int nt = wg - router_wgs;
        const int s = lid;
        const int kg_begin = (s * num_k_groups) / kSharedSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSharedSplitK;

        const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
        const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
        const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
        const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

        if constexpr (M_TILE == 1) {
          esimd::simd<float, kTileN> gate_acc = 0.0f;
          esimd::simd<float, kTileN> up_acc = 0.0f;

          if (nt < num_sh_tiles && kg_begin < kg_end) {
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
              const uint32_t* gw_ptr = shared_gu_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
              const uint32_t* uw_ptr = shared_gu_qw + up_w_base + static_cast<size_t>(kg) * 256u;

              esimd::simd<float, kTileN> g_f0 = 0.0f;
              esimd::simd<float, kTileN> g_f1 = 0.0f;
              esimd::simd<float, kTileN> u_f0 = 0.0f;
              esimd::simd<float, kTileN> u_f1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                esimd::simd<float, 32> x_f =
                    esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<uint32_t, kTileN> p = gw64.select<kTileN, 1>(sub * kTileN);
                  esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                  g_f0 += (b0.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(x_f[sub * 8 + 0]);
                  g_f1 += (b4.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(x_f[sub * 8 + 4]);
                  g_f0 += (b1.bit_cast_view<float>() - 524296.0f) *
                          static_cast<float>(x_f[sub * 8 + 1]);
                  g_f1 += (b5.bit_cast_view<float>() - 524296.0f) *
                          static_cast<float>(x_f[sub * 8 + 5]);
                  g_f0 +=
                      (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                  g_f1 +=
                      (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                  g_f0 +=
                      (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                  g_f1 +=
                      (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
                }

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<uint32_t, kTileN> p = uw64.select<kTileN, 1>(sub * kTileN);
                  esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                  u_f0 += (b0.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(x_f[sub * 8 + 0]);
                  u_f1 += (b4.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(x_f[sub * 8 + 4]);
                  u_f0 += (b1.bit_cast_view<float>() - 524296.0f) *
                          static_cast<float>(x_f[sub * 8 + 1]);
                  u_f1 += (b5.bit_cast_view<float>() - 524296.0f) *
                          static_cast<float>(x_f[sub * 8 + 5]);
                  u_f0 +=
                      (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                  u_f1 +=
                      (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                  u_f0 +=
                      (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                  u_f1 +=
                      (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
                }
              }

              esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              gate_acc += (g_f0 + g_f1) * gs;
              up_acc += (u_f0 + u_f1) * us;
            }
          }

          const uint32_t my_off = static_cast<uint32_t>(s) * kThreadSlmBytes;
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + kRowBytes, up_acc);
          esimd::barrier();

          if (s == 0 && nt < num_sh_tiles) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
#pragma unroll
            for (int ks = 1; ks < kSharedSplitK; ++ks) {
              const uint32_t off = static_cast<uint32_t>(ks) * kThreadSlmBytes;
              g_sum += esimd::slm_block_load<float, kTileN>(off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kRowBytes);
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(shared_mid + nt * kTileN,
                                                   esimd::simd<sycl::half, kTileN>(silu_g * u_sum),
                                                   kStoreProps);
          }
        } else if constexpr (M_TILE == 2) {
          // M_TILE == 2: Dual-Row FP32 magic unpack (0-ULP parity with M=1 & standalone M=2 SK=16).
          esimd::simd<float, kTileN> g_acc0 = 0.0f;
          esimd::simd<float, kTileN> g_acc1 = 0.0f;
          esimd::simd<float, kTileN> u_acc0 = 0.0f;
          esimd::simd<float, kTileN> u_acc1 = 0.0f;

          if (nt < num_sh_tiles && kg_begin < kg_end) {
            auto accum_dual = [](esimd::simd<uint32_t, 64>& w64, const esimd::simd<float, 32>& x0_f,
                                 const esimd::simd<float, 32>& x1_f, esimd::simd<float, kTileN>& a0,
                                 esimd::simd<float, kTileN>& a1) SYCL_ESIMD_FUNCTION {
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
                a0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]) +
                      f4 * static_cast<float>(x0_f[sub * 8 + 4]);
                a1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]) +
                      f4 * static_cast<float>(x1_f[sub * 8 + 4]);

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
                a0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]) +
                      f5 * static_cast<float>(x0_f[sub * 8 + 5]);
                a1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]) +
                      f5 * static_cast<float>(x1_f[sub * 8 + 5]);

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
                a0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]) +
                      f6 * static_cast<float>(x0_f[sub * 8 + 6]);
                a1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]) +
                      f6 * static_cast<float>(x1_f[sub * 8 + 6]);

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
                a0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]) +
                      f7 * static_cast<float>(x0_f[sub * 8 + 7]);
                a1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]) +
                      f7 * static_cast<float>(x1_f[sub * 8 + 7]);
              }
            };

            for (int kg = kg_begin; kg < kg_end; ++kg) {
              const uint32_t* gw_ptr = shared_gu_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
              const uint32_t* uw_ptr = shared_gu_qw + up_w_base + static_cast<size_t>(kg) * 256u;

              esimd::simd<float, kTileN> gg_t0 = 0.0f;
              esimd::simd<float, kTileN> gg_t1 = 0.0f;
              esimd::simd<float, kTileN> gu_t0 = 0.0f;
              esimd::simd<float, kTileN> gu_t1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<float, 32> x0_f =
                    esimd::block_load<sycl::half, 32>(x + k_off, kActProps);
                esimd::simd<float, 32> x1_f = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(hidden) + k_off, kActProps);
                accum_dual(gw64, x0_f, x1_f, gg_t0, gg_t1);
                accum_dual(uw64, x0_f, x1_f, gu_t0, gu_t1);
              }

              esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              g_acc0 += gg_t0 * gs;
              g_acc1 += gg_t1 * gs;
              u_acc0 += gu_t0 * us;
              u_acc1 += gu_t1 * us;
            }
          }

          const uint32_t my_base = static_cast<uint32_t>(s) * kThreadSlmBytes;
          esimd::slm_block_store<float, kTileN>(my_base, g_acc0);
          esimd::slm_block_store<float, kTileN>(my_base + kRowBytes, g_acc1);
          esimd::slm_block_store<float, kTileN>(my_base + kBranchBytes, u_acc0);
          esimd::slm_block_store<float, kTileN>(my_base + kBranchBytes + kRowBytes, u_acc1);
          esimd::barrier();

          if (s < M_TILE && nt < num_sh_tiles) {
            const uint32_t r_off = static_cast<uint32_t>(s) * kRowBytes;
            esimd::simd<float, kTileN> g_sum = esimd::slm_block_load<float, kTileN>(r_off);
            esimd::simd<float, kTileN> u_sum =
                esimd::slm_block_load<float, kTileN>(kBranchBytes + r_off);
#pragma unroll
            for (int ks = 1; ks < kSharedSplitK; ++ks) {
              const uint32_t off = static_cast<uint32_t>(ks) * kThreadSlmBytes;
              g_sum += esimd::slm_block_load<float, kTileN>(off + r_off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kBranchBytes + r_off);
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(
                shared_mid + static_cast<size_t>(s) * static_cast<size_t>(sh_inter) + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kStoreProps);
          }
        } else {
          // M_TILE in 3..4: Multi-Row FP32 magic unpack.
          esimd::simd<float, kTileN> g_acc[M_TILE];
          esimd::simd<float, kTileN> u_acc[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            g_acc[r] = 0.0f;
            u_acc[r] = 0.0f;
          }

          if (nt < num_sh_tiles && kg_begin < kg_end) {
            auto accum_mtile = [](esimd::simd<uint32_t, 64>& w64,
                                  const esimd::simd<float, 32>(&x_f)[M_TILE],
                                  esimd::simd<float, kTileN>(&a)[M_TILE]) SYCL_ESIMD_FUNCTION {
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  a[r] += f0 * static_cast<float>(x_f[r][sub * 8 + 0]) +
                          f4 * static_cast<float>(x_f[r][sub * 8 + 4]);
                }

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  a[r] += f1 * static_cast<float>(x_f[r][sub * 8 + 1]) +
                          f5 * static_cast<float>(x_f[r][sub * 8 + 5]);
                }

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  a[r] += f2 * static_cast<float>(x_f[r][sub * 8 + 2]) +
                          f6 * static_cast<float>(x_f[r][sub * 8 + 6]);
                }

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  a[r] += f3 * static_cast<float>(x_f[r][sub * 8 + 3]) +
                          f7 * static_cast<float>(x_f[r][sub * 8 + 7]);
                }
              }
            };

            const size_t h_sz = static_cast<size_t>(hidden);
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              const uint32_t* gw_ptr = shared_gu_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
              const uint32_t* uw_ptr = shared_gu_qw + up_w_base + static_cast<size_t>(kg) * 256u;

              esimd::simd<float, kTileN> gg[M_TILE];
              esimd::simd<float, kTileN> gu[M_TILE];
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                gg[r] = 0.0f;
                gu[r] = 0.0f;
              }

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<float, 32> x_f[M_TILE];
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  x_f[r] = esimd::block_load<sycl::half, 32>(
                      x + static_cast<size_t>(r) * h_sz + k_off, kActProps);
                }
                accum_mtile(gw64, x_f, gg);
                accum_mtile(uw64, x_f, gu);
              }

              esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                  shared_gu_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                g_acc[r] += gg[r] * gs;
                u_acc[r] += gu[r] * us;
              }
            }
          }

          const uint32_t my_base = static_cast<uint32_t>(s) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
            esimd::slm_block_store<float, kTileN>(my_base + r_off, g_acc[r]);
            esimd::slm_block_store<float, kTileN>(my_base + kBranchBytes + r_off, u_acc[r]);
          }
          esimd::barrier();

          if (s < M_TILE && nt < num_sh_tiles) {
            const uint32_t r_off = static_cast<uint32_t>(s) * kRowBytes;
            esimd::simd<float, kTileN> g_sum = esimd::slm_block_load<float, kTileN>(r_off);
            esimd::simd<float, kTileN> u_sum =
                esimd::slm_block_load<float, kTileN>(kBranchBytes + r_off);
#pragma unroll
            for (int ks = 1; ks < kSharedSplitK; ++ks) {
              const uint32_t off = static_cast<uint32_t>(ks) * kThreadSlmBytes;
              g_sum += esimd::slm_block_load<float, kTileN>(off + r_off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kBranchBytes + r_off);
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(
                shared_mid + static_cast<size_t>(s) * static_cast<size_t>(sh_inter) + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kStoreProps);
          }
        }
      });
}

}  // namespace

sycl::event launch_moe_router_stage1_with_shared_gu(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter, int m) {
  if (num_experts <= 0 || num_experts > 512 || hidden <= 0 || (hidden % 128) != 0 ||
      sh_inter <= 0 || (sh_inter % 16) != 0 || m < 1 || m > 4) {
    throw std::invalid_argument(
        "launch_moe_router_stage1_with_shared_gu requires E in [1..512], hidden%128==0, "
        "sh_inter%16==0, m in {1..4}");
  }
  switch (m) {
    case 1:
      return launch_moe_router_stage1_with_shared_gu_impl<1>(
          q, x, router_w, router_bias, logits_scratch, num_experts, hidden, shared_gu_qw,
          shared_gu_sc, shared_mid, sh_inter);
    case 2:
      return launch_moe_router_stage1_with_shared_gu_impl<2>(
          q, x, router_w, router_bias, logits_scratch, num_experts, hidden, shared_gu_qw,
          shared_gu_sc, shared_mid, sh_inter);
    case 3:
      return launch_moe_router_stage1_with_shared_gu_impl<3>(
          q, x, router_w, router_bias, logits_scratch, num_experts, hidden, shared_gu_qw,
          shared_gu_sc, shared_mid, sh_inter);
    default:
      return launch_moe_router_stage1_with_shared_gu_impl<4>(
          q, x, router_w, router_bias, logits_scratch, num_experts, hidden, shared_gu_qw,
          shared_gu_sc, shared_mid, sh_inter);
  }
}

// ---------------------------------------------------------------------------
// Kernel 11: Real Layer-1 PLE Gate + Norm + Dilated-3 Conv1D + Residual Add
// ---------------------------------------------------------------------------
sycl::event launch_real_ple_gate_conv_add(sycl::queue& q, const sycl::half* ple_key,
                                          const sycl::half* ple_val, sycl::half* x_hc_inout,
                                          const float* norm_key_w, const float* norm_query_w,
                                          const float* norm_conv_w, const float* conv_w,
                                          float* conv_hist, int hidden, int pos, float eps) {
  if (hidden <= 0 || (hidden % 32) != 0) {
    throw std::invalid_argument("launch_real_ple_gate_conv_add requires hidden%32==0");
  }
  constexpr int kLocal = 16;
  constexpr int kVec = 32;
  // SLM: [0..63] buf0, [64..127] buf1
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kLocal) * sizeof(float);
  const float inv_h = 1.0f / static_cast<float>(hidden);
  const size_t hc_h = 4u * static_cast<size_t>(hidden);
  const int slot_cur = pos % 10;
  const int slot_m3 = (pos >= 3) ? ((pos - 3) % 10) : -1;
  const int slot_m6 = (pos >= 6) ? ((pos - 6) % 10) : -1;
  const int slot_m9 = (pos >= 9) ? ((pos - 9) % 10) : -1;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(4, kLocal), sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        const size_t s_off = static_cast<size_t>(s) * static_cast<size_t>(hidden);
        const sycl::half* k_row = ple_key + s_off;
        sycl::half* q_row = x_hc_inout + s_off;
        const float* nk_w = norm_key_w + s_off;
        const float* nq_w = norm_query_w + s_off;
        const float* nc_w = norm_conv_w + s_off;

        // Pass 1: RMS of key[s] and query (x_hc[s])
        esimd::simd<float, kVec> k_ss = 0.0f;
        esimd::simd<float, kVec> q_ss = 0.0f;
        for (int c = tid * kVec; c < hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> kv =
              esimd::block_load<sycl::half, kVec>(k_row + c, kLoadProps);
          const esimd::simd<float, kVec> qv =
              esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps);
          k_ss += kv * kv;
          q_ss += qv * qv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(k_ss, std::plus<>{}));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kLocal + tid) * 4u,
                                       esimd::reduce<float>(q_ss, std::plus<>{}));
        esimd::barrier();

        const float inv_rms_k = esimd::rsqrt(
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) * inv_h +
            eps);
        const float inv_rms_q = esimd::rsqrt(
            esimd::reduce<float>(
                esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>(kLocal) * 4u),
                std::plus<>{}) *
                inv_h +
            eps);

        // Pass 2: dot(norm_key, norm_query)
        esimd::simd<float, kVec> dot_v = 0.0f;
        for (int c = tid * kVec; c < hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> kv =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(k_row + c, kLoadProps)) *
              inv_rms_k * esimd::block_load<float, kVec>(nk_w + c, kLoadProps);
          const esimd::simd<float, kVec> qv =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps)) *
              inv_rms_q * esimd::block_load<float, kVec>(nq_w + c, kLoadProps);
          dot_v += kv * qv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(dot_v, std::plus<>{}));
        esimd::barrier();

        const float dot =
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) *
            esimd::rsqrt(static_cast<float>(hidden));
        const float abs_dot = (dot < 0.0f) ? -dot : dot;
        const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        const float g = esimd::sqrt((abs_dot > 1e-6f) ? abs_dot : 1e-6f) * sgn;
        const float gc = (g < -60.0f) ? -60.0f : ((g > 60.0f) ? 60.0f : g);
        const float sig = 1.0f / (1.0f + esimd::exp(-gc));

        // Pass 3: RMS of gated = sig * ple_val
        esimd::simd<float, kVec> g_ss = 0.0f;
        for (int c = tid * kVec; c < hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> gv =
              esimd::simd<float, kVec>(
                  esimd::block_load<sycl::half, kVec>(ple_val + c, kLoadProps)) *
              sig;
          g_ss += gv * gv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(g_ss, std::plus<>{}));
        esimd::barrier();

        const float inv_rms_g = esimd::rsqrt(
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) * inv_h +
            eps);

        // Pass 4: norm_conv -> write conv_hist[slot_cur] -> dilated-3 conv1d -> SiLU -> residual add
        float* h_cur = conv_hist + static_cast<size_t>(slot_cur) * hc_h + s_off;
        const float* h_m3 =
            (slot_m3 >= 0) ? (conv_hist + static_cast<size_t>(slot_m3) * hc_h + s_off) : nullptr;
        const float* h_m6 =
            (slot_m6 >= 0) ? (conv_hist + static_cast<size_t>(slot_m6) * hc_h + s_off) : nullptr;
        const float* h_m9 =
            (slot_m9 >= 0) ? (conv_hist + static_cast<size_t>(slot_m9) * hc_h + s_off) : nullptr;
        const float* w0 = conv_w + 0u * hc_h + s_off;
        const float* w1 = conv_w + 1u * hc_h + s_off;
        const float* w2 = conv_w + 2u * hc_h + s_off;
        const float* w3 = conv_w + 3u * hc_h + s_off;

        for (int c = tid * kVec; c < hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> gated =
              esimd::simd<float, kVec>(
                  esimd::block_load<sycl::half, kVec>(ple_val + c, kLoadProps)) *
              sig;
          const esimd::simd<float, kVec> normed =
              gated * inv_rms_g * esimd::block_load<float, kVec>(nc_w + c, kLoadProps);
          esimd::block_store<float, kVec>(h_cur + c, normed, kStoreProps);

          esimd::simd<float, kVec> acc =
              esimd::block_load<float, kVec>(w3 + c, kLoadProps) * normed;
          if (h_m3 != nullptr) {
            acc += esimd::block_load<float, kVec>(w2 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m3 + c, kLoadProps);
          }
          if (h_m6 != nullptr) {
            acc += esimd::block_load<float, kVec>(w1 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m6 + c, kLoadProps);
          }
          if (h_m9 != nullptr) {
            acc += esimd::block_load<float, kVec>(w0 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m9 + c, kLoadProps);
          }
          const esimd::simd<float, kVec> y = gated + acc * esimd_sigmoid(acc);
          const esimd::simd<float, kVec> cur_x =
              esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps);
          esimd::block_store<sycl::half, kVec>(q_row + c, esimd::simd<sycl::half, kVec>(cur_x + y),
                                               kStoreProps);
        }
      });
}

sycl::event launch_qsa_indexer_prep_qk(sycl::queue& q, const sycl::half* qk_f16,
                                       const float* q_norm, const float* k_norm, float* q_idx_out,
                                       float* k_idx_cache, int m, int pos_start_imm,
                                       const int32_t* pos_start_dev, int num_q_heads, int head_dim,
                                       int compress, float eps) {
  if (m <= 0 || num_q_heads != kQsaIdxQHeads || head_dim != kQsaIdxHeadDim || compress <= 0) {
    throw std::invalid_argument("launch_qsa_indexer_prep_qk requires m>0, 4Q x 128, compress>0");
  }
  const int row_stride = (num_q_heads + 1) * head_dim;
  const float inv_compress = 1.0f / static_cast<float>(compress);
  const float inv_hd = 1.0f / static_cast<float>(head_dim);

  // 5 threads in 1 WG: threads 0..3 normalize q_idx[m-1, h], thread 4 updates k_idx_cache sequentially for t=0..m-1.
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(5u), sycl::range<1>(5u)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int tid = static_cast<int>(item.get_local_id(0));
        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        if (tid < kQsaIdxQHeads) {
          if (q_idx_out == nullptr) return;
          const sycl::half* src = qk_f16 + static_cast<size_t>(m - 1) * row_stride +
                                  static_cast<size_t>(tid) * kQsaIdxHeadDim;
          esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
          esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
          if (q_norm != nullptr) {
            const float ss = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
            const float inv_rms = esimd::rsqrt(ss * inv_hd + eps);
            v0 = v0 * inv_rms * esimd::block_load<float, 64>(q_norm + 0, kLoadProps);
            v1 = v1 * inv_rms * esimd::block_load<float, 64>(q_norm + 64, kLoadProps);
          }
          float* dst = q_idx_out + static_cast<size_t>(tid) * kQsaIdxHeadDim;
          esimd::block_store<float, 64>(dst + 0, v0, kStoreProps);
          esimd::block_store<float, 64>(dst + 64, v1, kStoreProps);
          return;
        }

        if (k_idx_cache == nullptr) return;
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        for (int t = 0; t < m; ++t) {
          const int pos = pos_base + t;
          const int bid = pos / compress;
          const int slot = pos % compress;
          const sycl::half* src = qk_f16 + static_cast<size_t>(t) * row_stride +
                                  static_cast<size_t>(kQsaIdxQHeads) * kQsaIdxHeadDim;
          esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
          esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
          if (k_norm != nullptr) {
            const float ss = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{});
            const float inv_rms = esimd::rsqrt(ss * inv_hd + eps);
            k0 = k0 * inv_rms * esimd::block_load<float, 64>(k_norm + 0, kLoadProps);
            k1 = k1 * inv_rms * esimd::block_load<float, 64>(k_norm + 64, kLoadProps);
          }
          k0 *= inv_compress;
          k1 *= inv_compress;
          float* dst = k_idx_cache + static_cast<size_t>(bid) * kQsaIdxHeadDim;
          if (slot != 0) {
            k0 += esimd::block_load<float, 64>(dst + 0, kLoadProps);
            k1 += esimd::block_load<float, 64>(dst + 64, kLoadProps);
          }
          esimd::block_store<float, 64>(dst + 0, k0, kStoreProps);
          esimd::block_store<float, 64>(dst + 64, k1, kStoreProps);
        }
      });
}

sycl::event launch_qsa_indexer_prep_qk_batched(sycl::queue& q, const sycl::half* qk_f16,
                                               const float* q_norm, const float* k_norm,
                                               float* q_idx_out, float* k_idx_cache,
                                               float* k_idx_causal_out, int m, int pos_start_imm,
                                               const int32_t* pos_start_dev, int num_q_heads,
                                               int head_dim, int compress, float eps) {
  if (m <= 0 || num_q_heads != kQsaIdxQHeads || head_dim != kQsaIdxHeadDim || compress <= 0) {
    throw std::invalid_argument(
        "launch_qsa_indexer_prep_qk_batched requires m>0, 4Q x 128, compress>0");
  }
  const int row_stride = (num_q_heads + 1) * head_dim;
  const float inv_compress = 1.0f / static_cast<float>(compress);
  const float inv_hd = 1.0f / static_cast<float>(head_dim);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(5u), sycl::range<1>(5u)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int tid = static_cast<int>(item.get_local_id(0));
        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        if (tid < kQsaIdxQHeads) {
          if (q_idx_out == nullptr) return;
          esimd::simd<float, 64> qn0 = 1.0f;
          esimd::simd<float, 64> qn1 = 1.0f;
          if (q_norm != nullptr) {
            qn0 = esimd::block_load<float, 64>(q_norm + 0, kLoadProps);
            qn1 = esimd::block_load<float, 64>(q_norm + 64, kLoadProps);
          }
          for (int t = 0; t < m; ++t) {
            const sycl::half* src = qk_f16 + static_cast<size_t>(t) * row_stride +
                                    static_cast<size_t>(tid) * kQsaIdxHeadDim;
            esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
            esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
            if (q_norm != nullptr) {
              const float ss = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
              const float inv_rms = esimd::rsqrt(ss * inv_hd + eps);
              v0 = v0 * inv_rms * qn0;
              v1 = v1 * inv_rms * qn1;
            }
            float* dst =
                q_idx_out + (static_cast<size_t>(t) * kQsaIdxQHeads + static_cast<size_t>(tid)) *
                                kQsaIdxHeadDim;
            esimd::block_store<float, 64>(dst + 0, v0, kStoreProps);
            esimd::block_store<float, 64>(dst + 64, v1, kStoreProps);
          }
          return;
        }

        if (k_idx_cache == nullptr) return;
        esimd::simd<float, 64> kn0 = 1.0f;
        esimd::simd<float, 64> kn1 = 1.0f;
        if (k_norm != nullptr) {
          kn0 = esimd::block_load<float, 64>(k_norm + 0, kLoadProps);
          kn1 = esimd::block_load<float, 64>(k_norm + 64, kLoadProps);
        }
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        for (int t = 0; t < m; ++t) {
          const int pos = pos_base + t;
          const int bid = pos / compress;
          const int slot = pos % compress;
          const sycl::half* src = qk_f16 + static_cast<size_t>(t) * row_stride +
                                  static_cast<size_t>(kQsaIdxQHeads) * kQsaIdxHeadDim;
          esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
          esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
          if (k_norm != nullptr) {
            const float ss = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{});
            const float inv_rms = esimd::rsqrt(ss * inv_hd + eps);
            k0 = k0 * inv_rms * kn0;
            k1 = k1 * inv_rms * kn1;
          }
          k0 *= inv_compress;
          k1 *= inv_compress;
          float* dst = k_idx_cache + static_cast<size_t>(bid) * kQsaIdxHeadDim;
          if (slot != 0) {
            k0 += esimd::block_load<float, 64>(dst + 0, kLoadProps);
            k1 += esimd::block_load<float, 64>(dst + 64, kLoadProps);
          }
          esimd::block_store<float, 64>(dst + 0, k0, kStoreProps);
          esimd::block_store<float, 64>(dst + 64, k1, kStoreProps);
          if (k_idx_causal_out != nullptr) {
            float* cdst = k_idx_causal_out + static_cast<size_t>(t) * kQsaIdxHeadDim;
            esimd::block_store<float, 64>(cdst + 0, k0, kStoreProps);
            esimd::block_store<float, 64>(cdst + 64, k1, kStoreProps);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 5c: Fused 2-Kernel Dynamic HC-4 Pipeline (5 -> 2 launches, 0 spill)
// ---------------------------------------------------------------------------
namespace {

template <int M_TILE, int STREAM_THREADS, bool IS_Q8>
SYCL_ESIMD_FUNCTION inline void dhc4_fused_norm_down_silu_body(
    sycl::nd_item<1> item, int hidden, int num_down_tiles, int up_k_pad, int lowrank,
    sycl::half* out_mid_pad, const sycl::half* x_hc, const float* hc_norm_w, sycl::half* out_normed,
    bool has_prev, const float* prev_h_post, const sycl::half* prev_block_out, bool write_prev,
    bool do_inject, sycl::half* x_hc_injected_out, float inv_h, float eps, int hc_h,
    const sycl::half* inject_w_f16, float* out_post, int num_k_groups, const uint32_t* down_w,
    const sycl::half* down_s) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "M_TILE must be in [1, 8]");
  static_assert(STREAM_THREADS == 8 || STREAM_THREADS == 10, "STREAM_THREADS must be 8 or 10");
  constexpr int kLocal = 4 * STREAM_THREADS;  // 32 or 40 threads/WG
  static_assert(Q8G128Spec::kTileN == W4A16G128Spec::kTileN, "W4 and Q8 must share kTileN");
  static_assert(Q8G128Spec::kGroupSize == W4A16G128Spec::kGroupSize,
                "W4 and Q8 must share kGroupSize");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr size_t kGroupU32 =
      IS_Q8 ? static_cast<size_t>(Q8G128Spec::kSubsPerGroup * Q8G128Spec::kTileN) : 256u;

  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSplitSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kRmsRedOff = kSplitSlmBytes;      // 8 * 4 * 16 * 4 = 2048 B
  constexpr uint32_t kInvRmsOff = kRmsRedOff + 2048u;  // 128 B
  constexpr uint32_t kTotalSlm = kInvRmsOff + 128u;

  esimd::slm_init<kTotalSlm>();
  const int wg = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));

  constexpr auto kScaleProps = kActProps;
  constexpr auto kInjWeightProps = xedeek::esimd_quant::kScaleProps;

  const size_t h_sz = static_cast<size_t>(hidden);

  // Role 2: For M_TILE==1 && do_inject, 4 WGs (1 per out_post[j] & stream j)
  // parallelize inject_w_f16 (64KB -> 16KB/WG) across 4 Xe-cores.
  // Otherwise M_TILE WGs (1 per token).
  if (wg >= num_down_tiles) {
    const int role2_idx = wg - num_down_tiles;
    const int tok = (M_TILE == 1) ? 0 : role2_idx;
    if (up_k_pad > lowrank && (M_TILE > 2 || role2_idx < M_TILE)) {
      const int pad_tiles = (up_k_pad - lowrank) / kTileN;
      const esimd::simd<sycl::half, kTileN> z16 = sycl::half(0.0f);
      for (int pt = lid; pt < pad_tiles; pt += kLocal) {
        esimd::block_store<sycl::half, kTileN>(
            out_mid_pad + static_cast<size_t>(tok) * static_cast<size_t>(up_k_pad) +
                static_cast<size_t>(lowrank + pt * kTileN),
            z16, kStoreProps);
      }
    }

    const int s = lid / STREAM_THREADS;
    const int ltid = lid % STREAM_THREADS;
    const size_t w_base = static_cast<size_t>(s) * h_sz;
    const size_t x_base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)) * h_sz;
    const sycl::half* x_row = x_hc + x_base;
    const float* w_row = hc_norm_w + w_base;
    sycl::half* y_row = out_normed + x_base;

    if (M_TILE > 2 || has_prev || hidden != STREAM_THREADS * 256) {
      esimd::simd<float, 32> ss_vec = 0.0f;
      if (!has_prev && (hidden % (STREAM_THREADS * 128)) == 0) {
        constexpr int kStep = STREAM_THREADS * 32;
        for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
          const esimd::simd<sycl::half, 32> h0 =
              esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
          const esimd::simd<sycl::half, 32> h1 =
              esimd::block_load<sycl::half, 32>(x_row + c + kStep, kActProps);
          const esimd::simd<sycl::half, 32> h2 =
              esimd::block_load<sycl::half, 32>(x_row + c + 2 * kStep, kActProps);
          const esimd::simd<sycl::half, 32> h3 =
              esimd::block_load<sycl::half, 32>(x_row + c + 3 * kStep, kActProps);
          const esimd::simd<float, 32> x0 = h0;
          ss_vec += x0 * x0;
          const esimd::simd<float, 32> x1 = h1;
          ss_vec += x1 * x1;
          const esimd::simd<float, 32> x2 = h2;
          ss_vec += x2 * x2;
          const esimd::simd<float, 32> x3 = h3;
          ss_vec += x3 * x3;
        }
      } else {
        for (int c = ltid * 32; c < hidden; c += STREAM_THREADS * 32) {
          esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
          if (has_prev) {
            const float hp = prev_h_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)];
            const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(tok) * h_sz + static_cast<size_t>(c),
                kActProps);
            const esimd::simd<sycl::half, 32> x_inj_h(xv + hp * bv);
            if (write_prev && (M_TILE > 1 || !do_inject || s == role2_idx)) {
              esimd::block_store<sycl::half, 32>(
                  x_hc_injected_out + x_base + static_cast<size_t>(c), x_inj_h, kStoreProps);
            }
            xv = esimd::simd<float, 32>(x_inj_h);
          }
          ss_vec += xv * xv;
        }
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss_vec, std::plus<>{}));
      esimd::barrier();

      esimd::simd<float, 16> all_ss =
          esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s * 64));
      if constexpr (STREAM_THREADS < 16) {
        const esimd::simd<int32_t, 16> lane16(0, 1);
        all_ss.merge(0.0f, lane16 >= STREAM_THREADS);
      }
      const float inv_rms = esimd::rsqrt(esimd::reduce<float>(all_ss, std::plus<>{}) * inv_h + eps);

      esimd::simd<float, 32> d0 = 0.0f;
      esimd::simd<float, 32> d1 = 0.0f;
      esimd::simd<float, 32> d2 = 0.0f;
      esimd::simd<float, 32> d3 = 0.0f;
      const size_t hc_h_sz = static_cast<size_t>(hc_h);

      for (int c = ltid * 32; c < hidden; c += STREAM_THREADS * 32) {
        esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
        if (has_prev) {
          const float hp = prev_h_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)];
          const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
              prev_block_out + static_cast<size_t>(tok) * h_sz + static_cast<size_t>(c), kActProps);
          xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
        }
        const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(w_row + c, kActProps);
        const esimd::simd<sycl::half, 32> yh(xv * inv_rms * wv);
        if (M_TILE > 1 || !do_inject || s == role2_idx) {
          esimd::block_store<sycl::half, 32>(y_row + c, yh, kStoreProps);
        }
        if (do_inject) {
          const esimd::simd<float, 32> yf(yh);
          const size_t c_full = w_base + static_cast<size_t>(c);
          if constexpr (M_TILE == 1) {
            d0 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + static_cast<size_t>(role2_idx) * hc_h_sz + c_full,
                           kInjWeightProps));
          } else {
            d0 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + c_full, kInjWeightProps));
            d1 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + hc_h_sz + c_full, kInjWeightProps));
            d2 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + 2u * hc_h_sz + c_full, kInjWeightProps));
            d3 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + 3u * hc_h_sz + c_full, kInjWeightProps));
          }
        }
      }

      if (do_inject) {
        if constexpr (M_TILE == 1) {
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(lid * 4),
                                         esimd::reduce<float>(d0, std::plus<>{}));
          esimd::barrier();
          if (lid == 0) {
            esimd::simd<float, 64> v0 = esimd::slm_block_load<float, 64>(256u);
            const esimd::simd<int32_t, 64> lane64(0, 1);
            v0.merge(0.0f, lane64 >= kLocal);
            const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
            const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
            out_post[static_cast<size_t>(role2_idx)] = 2.0f / (1.0f + esimd::exp(-c));
          }
        } else {
          constexpr uint32_t kInjStride = 64u;
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((0u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d0, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((1u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d1, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((2u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d2, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((3u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d3, std::plus<>{}));
          esimd::barrier();

          if (lid < 4) {
            esimd::simd<float, 64> v0 =
                esimd::slm_block_load<float, 64>(256u + static_cast<uint32_t>(lid * 256));
            const esimd::simd<int32_t, 64> lane64(0, 1);
            v0.merge(0.0f, lane64 >= kLocal);
            const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
            const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
            out_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(lid)] =
                2.0f / (1.0f + esimd::exp(-c));
          }
        }
      }
    } else if constexpr (M_TILE == 2) {
      if (!do_inject) {
        // Fast path: M_TILE==2, !do_inject (final_dhc), !has_prev, hidden == STREAM_THREADS * 256.
        // role2_wgs == 2 (tok = role2_idx).
        constexpr int kStep = STREAM_THREADS * 32;
        esimd::simd<float, 32> ss_vec = 0.0f;
        for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
          const esimd::simd<sycl::half, 32> h0 =
              esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
          const esimd::simd<sycl::half, 32> h1 =
              esimd::block_load<sycl::half, 32>(x_row + c + kStep, kActProps);
          const esimd::simd<sycl::half, 32> h2 =
              esimd::block_load<sycl::half, 32>(x_row + c + 2 * kStep, kActProps);
          const esimd::simd<sycl::half, 32> h3 =
              esimd::block_load<sycl::half, 32>(x_row + c + 3 * kStep, kActProps);
          const esimd::simd<float, 32> x0 = h0;
          ss_vec += x0 * x0;
          const esimd::simd<float, 32> x1 = h1;
          ss_vec += x1 * x1;
          const esimd::simd<float, 32> x2 = h2;
          ss_vec += x2 * x2;
          const esimd::simd<float, 32> x3 = h3;
          ss_vec += x3 * x3;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                       esimd::reduce<float>(ss_vec, std::plus<>{}));
        esimd::barrier();
        esimd::simd<float, 16> all_ss =
            esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s * 64));
        if constexpr (STREAM_THREADS < 16) {
          const esimd::simd<int32_t, 16> lane16(0, 1);
          all_ss.merge(0.0f, lane16 >= STREAM_THREADS);
        }
        const float inv_rms =
            esimd::rsqrt(esimd::reduce<float>(all_ss, std::plus<>{}) * inv_h + eps);
        for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
          const esimd::simd<float, 32> x0 = esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
          const esimd::simd<float, 32> x1 =
              esimd::block_load<sycl::half, 32>(x_row + c + kStep, kActProps);
          const esimd::simd<float, 32> x2 =
              esimd::block_load<sycl::half, 32>(x_row + c + 2 * kStep, kActProps);
          const esimd::simd<float, 32> x3 =
              esimd::block_load<sycl::half, 32>(x_row + c + 3 * kStep, kActProps);
          const esimd::simd<float, 32> w0 = esimd::block_load<float, 32>(w_row + c, kActProps);
          const esimd::simd<float, 32> w1 =
              esimd::block_load<float, 32>(w_row + c + kStep, kActProps);
          const esimd::simd<float, 32> w2 =
              esimd::block_load<float, 32>(w_row + c + 2 * kStep, kActProps);
          const esimd::simd<float, 32> w3 =
              esimd::block_load<float, 32>(w_row + c + 3 * kStep, kActProps);
          esimd::block_store<sycl::half, 32>(
              y_row + c, esimd::simd<sycl::half, 32>(x0 * inv_rms * w0), kStoreProps);
          esimd::block_store<sycl::half, 32>(
              y_row + c + kStep, esimd::simd<sycl::half, 32>(x1 * inv_rms * w1), kStoreProps);
          esimd::block_store<sycl::half, 32>(
              y_row + c + 2 * kStep, esimd::simd<sycl::half, 32>(x2 * inv_rms * w2), kStoreProps);
          esimd::block_store<sycl::half, 32>(
              y_row + c + 3 * kStep, esimd::simd<sycl::half, 32>(x3 * inv_rms * w3), kStoreProps);
        }
        return;
      }
      // Fast 4-WG Role-2 for M=2 && do_inject && !has_prev && hidden == STREAM_THREADS * 256.
      const size_t x_base0 = static_cast<size_t>(s) * h_sz;
      const size_t x_base1 = (4u + static_cast<size_t>(s)) * h_sz;
      const sycl::half* x_row0 = x_hc + x_base0;
      const sycl::half* x_row1 = x_hc + x_base1;
      sycl::half* y_row0 = out_normed + x_base0;
      sycl::half* y_row1 = out_normed + x_base1;

      constexpr int kStep = STREAM_THREADS * 32;  // 256
      esimd::simd<float, 32> ss0 = 0.0f;
      esimd::simd<float, 32> ss1 = 0.0f;
      for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
        const esimd::simd<sycl::half, 32> a0 =
            esimd::block_load<sycl::half, 32>(x_row0 + c, kActProps);
        const esimd::simd<sycl::half, 32> a1 =
            esimd::block_load<sycl::half, 32>(x_row0 + c + kStep, kActProps);
        const esimd::simd<sycl::half, 32> a2 =
            esimd::block_load<sycl::half, 32>(x_row0 + c + 2 * kStep, kActProps);
        const esimd::simd<sycl::half, 32> a3 =
            esimd::block_load<sycl::half, 32>(x_row0 + c + 3 * kStep, kActProps);
        const esimd::simd<float, 32> fa0 = a0;
        ss0 += fa0 * fa0;
        const esimd::simd<float, 32> fa1 = a1;
        ss0 += fa1 * fa1;
        const esimd::simd<float, 32> fa2 = a2;
        ss0 += fa2 * fa2;
        const esimd::simd<float, 32> fa3 = a3;
        ss0 += fa3 * fa3;

        const esimd::simd<sycl::half, 32> b0 =
            esimd::block_load<sycl::half, 32>(x_row1 + c, kActProps);
        const esimd::simd<sycl::half, 32> b1 =
            esimd::block_load<sycl::half, 32>(x_row1 + c + kStep, kActProps);
        const esimd::simd<sycl::half, 32> b2 =
            esimd::block_load<sycl::half, 32>(x_row1 + c + 2 * kStep, kActProps);
        const esimd::simd<sycl::half, 32> b3 =
            esimd::block_load<sycl::half, 32>(x_row1 + c + 3 * kStep, kActProps);
        const esimd::simd<float, 32> fb0 = b0;
        ss1 += fb0 * fb0;
        const esimd::simd<float, 32> fb1 = b1;
        ss1 += fb1 * fb1;
        const esimd::simd<float, 32> fb2 = b2;
        ss1 += fb2 * fb2;
        const esimd::simd<float, 32> fb3 = b3;
        ss1 += fb3 * fb3;
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss0, std::plus<>{}));
      esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss1, std::plus<>{}));
      esimd::barrier();

      esimd::simd<float, 16> all_ss0 =
          esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s * 64));
      esimd::simd<float, 16> all_ss1 =
          esimd::slm_block_load<float, 16>(256u + static_cast<uint32_t>(s * 64));
      if constexpr (STREAM_THREADS < 16) {
        const esimd::simd<int32_t, 16> lane16(0, 1);
        const auto mask = lane16 >= STREAM_THREADS;
        all_ss0.merge(0.0f, mask);
        all_ss1.merge(0.0f, mask);
      }
      const float inv_rms0 =
          esimd::rsqrt(esimd::reduce<float>(all_ss0, std::plus<>{}) * inv_h + eps);
      const float inv_rms1 =
          esimd::rsqrt(esimd::reduce<float>(all_ss1, std::plus<>{}) * inv_h + eps);

      esimd::simd<float, 32> d_t0 = 0.0f;
      esimd::simd<float, 32> d_t1 = 0.0f;
      const sycl::half* iw_row =
          inject_w_f16 + static_cast<size_t>(role2_idx) * static_cast<size_t>(hc_h) + w_base;
      for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
        const esimd::simd<float, 32> w0 = esimd::block_load<float, 32>(w_row + c, kActProps);
        const esimd::simd<float, 32> w1 =
            esimd::block_load<float, 32>(w_row + c + kStep, kActProps);
        const esimd::simd<float, 32> w2 =
            esimd::block_load<float, 32>(w_row + c + 2 * kStep, kActProps);
        const esimd::simd<float, 32> w3 =
            esimd::block_load<float, 32>(w_row + c + 3 * kStep, kActProps);
        const esimd::simd<float, 32> iw0 =
            esimd::block_load<sycl::half, 32>(iw_row + c, kInjWeightProps);
        const esimd::simd<float, 32> iw1 =
            esimd::block_load<sycl::half, 32>(iw_row + c + kStep, kInjWeightProps);
        const esimd::simd<float, 32> iw2 =
            esimd::block_load<sycl::half, 32>(iw_row + c + 2 * kStep, kInjWeightProps);
        const esimd::simd<float, 32> iw3 =
            esimd::block_load<sycl::half, 32>(iw_row + c + 3 * kStep, kInjWeightProps);

        {
          const esimd::simd<float, 32> x0 =
              esimd::block_load<sycl::half, 32>(x_row0 + c, kActProps);
          const esimd::simd<float, 32> x1 =
              esimd::block_load<sycl::half, 32>(x_row0 + c + kStep, kActProps);
          const esimd::simd<float, 32> x2 =
              esimd::block_load<sycl::half, 32>(x_row0 + c + 2 * kStep, kActProps);
          const esimd::simd<float, 32> x3 =
              esimd::block_load<sycl::half, 32>(x_row0 + c + 3 * kStep, kActProps);
          const esimd::simd<sycl::half, 32> yh0(x0 * inv_rms0 * w0);
          const esimd::simd<sycl::half, 32> yh1(x1 * inv_rms0 * w1);
          const esimd::simd<sycl::half, 32> yh2(x2 * inv_rms0 * w2);
          const esimd::simd<sycl::half, 32> yh3(x3 * inv_rms0 * w3);
          if (s == role2_idx) {
            esimd::block_store<sycl::half, 32>(y_row0 + c, yh0, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row0 + c + kStep, yh1, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row0 + c + 2 * kStep, yh2, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row0 + c + 3 * kStep, yh3, kStoreProps);
          }
          d_t0 += esimd::simd<float, 32>(yh0) * iw0;
          d_t0 += esimd::simd<float, 32>(yh1) * iw1;
          d_t0 += esimd::simd<float, 32>(yh2) * iw2;
          d_t0 += esimd::simd<float, 32>(yh3) * iw3;
        }
        {
          const esimd::simd<float, 32> x0 =
              esimd::block_load<sycl::half, 32>(x_row1 + c, kActProps);
          const esimd::simd<float, 32> x1 =
              esimd::block_load<sycl::half, 32>(x_row1 + c + kStep, kActProps);
          const esimd::simd<float, 32> x2 =
              esimd::block_load<sycl::half, 32>(x_row1 + c + 2 * kStep, kActProps);
          const esimd::simd<float, 32> x3 =
              esimd::block_load<sycl::half, 32>(x_row1 + c + 3 * kStep, kActProps);
          const esimd::simd<sycl::half, 32> yh0(x0 * inv_rms1 * w0);
          const esimd::simd<sycl::half, 32> yh1(x1 * inv_rms1 * w1);
          const esimd::simd<sycl::half, 32> yh2(x2 * inv_rms1 * w2);
          const esimd::simd<sycl::half, 32> yh3(x3 * inv_rms1 * w3);
          if (s == role2_idx) {
            esimd::block_store<sycl::half, 32>(y_row1 + c, yh0, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row1 + c + kStep, yh1, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row1 + c + 2 * kStep, yh2, kStoreProps);
            esimd::block_store<sycl::half, 32>(y_row1 + c + 3 * kStep, yh3, kStoreProps);
          }
          d_t1 += esimd::simd<float, 32>(yh0) * iw0;
          d_t1 += esimd::simd<float, 32>(yh1) * iw1;
          d_t1 += esimd::simd<float, 32>(yh2) * iw2;
          d_t1 += esimd::simd<float, 32>(yh3) * iw3;
        }
      }

      esimd::slm_scalar_store<float>(512u + static_cast<uint32_t>(lid * 4),
                                     esimd::reduce<float>(d_t0, std::plus<>{}));
      esimd::slm_scalar_store<float>(768u + static_cast<uint32_t>(lid * 4),
                                     esimd::reduce<float>(d_t1, std::plus<>{}));
      esimd::barrier();
      if (lid < 2) {
        esimd::simd<float, 64> v0 =
            esimd::slm_block_load<float, 64>(512u + static_cast<uint32_t>(lid * 256));
        const esimd::simd<int32_t, 64> lane64(0, 1);
        v0.merge(0.0f, lane64 >= kLocal);
        const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
        const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
        out_post[static_cast<size_t>(lid) * 4u + static_cast<size_t>(role2_idx)] =
            2.0f / (1.0f + esimd::exp(-c));
      }
    } else {
      // Exact 0-ULP match to original Role-2: keeps Pass 1's 2-iter 4-way loop and
      // unrolls Pass 2 into the same 2-iter 4-way parallel load loop (eliminating
      // 8 serial cold-L2 round-trips on inject_w_f16 and hc_norm_w).
      constexpr int kStep = STREAM_THREADS * 32;  // 256
      esimd::simd<float, 32> ss_vec = 0.0f;
      for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
        const esimd::simd<sycl::half, 32> h0 =
            esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
        const esimd::simd<sycl::half, 32> h1 =
            esimd::block_load<sycl::half, 32>(x_row + c + kStep, kActProps);
        const esimd::simd<sycl::half, 32> h2 =
            esimd::block_load<sycl::half, 32>(x_row + c + 2 * kStep, kActProps);
        const esimd::simd<sycl::half, 32> h3 =
            esimd::block_load<sycl::half, 32>(x_row + c + 3 * kStep, kActProps);
        const esimd::simd<float, 32> x0 = h0;
        ss_vec += x0 * x0;
        const esimd::simd<float, 32> x1 = h1;
        ss_vec += x1 * x1;
        const esimd::simd<float, 32> x2 = h2;
        ss_vec += x2 * x2;
        const esimd::simd<float, 32> x3 = h3;
        ss_vec += x3 * x3;
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss_vec, std::plus<>{}));
      esimd::barrier();

      esimd::simd<float, 16> all_ss =
          esimd::slm_block_load<float, 16>(static_cast<uint32_t>(s * 64));
      if constexpr (STREAM_THREADS < 16) {
        const esimd::simd<int32_t, 16> lane16(0, 1);
        all_ss.merge(0.0f, lane16 >= STREAM_THREADS);
      }
      const float inv_rms = esimd::rsqrt(esimd::reduce<float>(all_ss, std::plus<>{}) * inv_h + eps);

      esimd::simd<float, 32> d0 = 0.0f;
      const sycl::half* iw_row =
          inject_w_f16 + static_cast<size_t>(role2_idx) * static_cast<size_t>(hc_h) + w_base;
      for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
        const esimd::simd<float, 32> x0 = esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
        const esimd::simd<float, 32> x1 =
            esimd::block_load<sycl::half, 32>(x_row + c + kStep, kActProps);
        const esimd::simd<float, 32> x2 =
            esimd::block_load<sycl::half, 32>(x_row + c + 2 * kStep, kActProps);
        const esimd::simd<float, 32> x3 =
            esimd::block_load<sycl::half, 32>(x_row + c + 3 * kStep, kActProps);
        const esimd::simd<float, 32> w0 = esimd::block_load<float, 32>(w_row + c, kActProps);
        const esimd::simd<float, 32> w1 =
            esimd::block_load<float, 32>(w_row + c + kStep, kActProps);
        const esimd::simd<float, 32> w2 =
            esimd::block_load<float, 32>(w_row + c + 2 * kStep, kActProps);
        const esimd::simd<float, 32> w3 =
            esimd::block_load<float, 32>(w_row + c + 3 * kStep, kActProps);
        const esimd::simd<sycl::half, 32> yh0(x0 * inv_rms * w0);
        const esimd::simd<sycl::half, 32> yh1(x1 * inv_rms * w1);
        const esimd::simd<sycl::half, 32> yh2(x2 * inv_rms * w2);
        const esimd::simd<sycl::half, 32> yh3(x3 * inv_rms * w3);
        if (!do_inject || s == role2_idx) {
          esimd::block_store<sycl::half, 32>(y_row + c, yh0, kStoreProps);
          esimd::block_store<sycl::half, 32>(y_row + c + kStep, yh1, kStoreProps);
          esimd::block_store<sycl::half, 32>(y_row + c + 2 * kStep, yh2, kStoreProps);
          esimd::block_store<sycl::half, 32>(y_row + c + 3 * kStep, yh3, kStoreProps);
        }
        if (do_inject) {
          const esimd::simd<sycl::half, 32> iw0 =
              esimd::block_load<sycl::half, 32>(iw_row + c, kInjWeightProps);
          const esimd::simd<sycl::half, 32> iw1 =
              esimd::block_load<sycl::half, 32>(iw_row + c + kStep, kInjWeightProps);
          const esimd::simd<sycl::half, 32> iw2 =
              esimd::block_load<sycl::half, 32>(iw_row + c + 2 * kStep, kInjWeightProps);
          const esimd::simd<sycl::half, 32> iw3 =
              esimd::block_load<sycl::half, 32>(iw_row + c + 3 * kStep, kInjWeightProps);
          d0 += esimd::simd<float, 32>(yh0) * esimd::simd<float, 32>(iw0);
          d0 += esimd::simd<float, 32>(yh1) * esimd::simd<float, 32>(iw1);
          d0 += esimd::simd<float, 32>(yh2) * esimd::simd<float, 32>(iw2);
          d0 += esimd::simd<float, 32>(yh3) * esimd::simd<float, 32>(iw3);
        }
      }
      if (do_inject) {
        esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(lid * 4),
                                       esimd::reduce<float>(d0, std::plus<>{}));
        esimd::barrier();
        if (lid == 0) {
          esimd::simd<float, 64> v0 = esimd::slm_block_load<float, 64>(256u);
          const esimd::simd<int32_t, 64> lane64(0, 1);
          v0.merge(0.0f, lane64 >= kLocal);
          const float total = esimd::reduce<float>(v0, std::plus<>{}) * 0.25f;
          const float c = (total < -60.0f) ? -60.0f : ((total > 60.0f) ? 60.0f : total);
          out_post[static_cast<size_t>(role2_idx)] = 2.0f / (1.0f + esimd::exp(-c));
        }
      }
    }
    return;
  }

  // Role 1: wg in [0 .. num_down_tiles - 1] -> Split-K W4A16 down + SiLU(0.25*x).
  const int s_grp = lid / STREAM_THREADS;
  const int s_lane = lid % STREAM_THREADS;
  const bool fast_stream_aligned =
      (STREAM_THREADS == 10) || ((hidden % (STREAM_THREADS * 128)) == 0);
  float inv_r[M_TILE];
  esimd::simd<float, 32> inv_all = 0.0f;
  {
    esimd::simd<float, 32> ss_acc[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) ss_acc[r] = 0.0f;

    if (fast_stream_aligned) {
      if constexpr (STREAM_THREADS == 10) {
        if (!has_prev) {
          for (int c = s_lane * 128; c < hidden; c += STREAM_THREADS * 128) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const size_t off = (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                                 static_cast<size_t>(c);
              esimd::simd<sycl::half, 128> xh =
                  esimd::block_load<sycl::half, 128>(x_hc + off, kActProps);
              const esimd::simd<float, 32> x0 = xh.select<32, 1>(0);
              const esimd::simd<float, 32> x1 = xh.select<32, 1>(32);
              const esimd::simd<float, 32> x2 = xh.select<32, 1>(64);
              const esimd::simd<float, 32> x3 = xh.select<32, 1>(96);
              ss_acc[r] += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            }
          }
        } else {
          for (int c = s_lane * 32; c < hidden; c += STREAM_THREADS * 32) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const size_t off = (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                                 static_cast<size_t>(c);
              esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_hc + off, kActProps);
              const float hp =
                  prev_h_post[static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)];
              const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                  prev_block_out + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c),
                  kActProps);
              xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
              ss_acc[r] += xv * xv;
            }
          }
        }
      } else {
        if (!has_prev) {
          if constexpr (M_TILE <= 2) {
            if (hidden == STREAM_THREADS * 256) {
              // Contiguous 256-half slice matching this thread's exact 2 Phase-2 K-groups (L1-hot)
              // for both Qwen4 (STREAM_THREADS=8, H=2048) and 180B (STREAM_THREADS=10, H=2560).
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const size_t base =
                    (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                    static_cast<size_t>(s_lane * 256);
                esimd::simd<sycl::half, 64> h0 =
                    esimd::block_load<sycl::half, 64>(x_hc + base + 0, kActProps);
                esimd::simd<sycl::half, 64> h1 =
                    esimd::block_load<sycl::half, 64>(x_hc + base + 64, kActProps);
                esimd::simd<sycl::half, 64> h2 =
                    esimd::block_load<sycl::half, 64>(x_hc + base + 128, kActProps);
                esimd::simd<sycl::half, 64> h3 =
                    esimd::block_load<sycl::half, 64>(x_hc + base + 192, kActProps);
                const esimd::simd<float, 32> x0a = h0.select<32, 1>(0);
                const esimd::simd<float, 32> x0b = h0.select<32, 1>(32);
                const esimd::simd<float, 32> x1a = h1.select<32, 1>(0);
                const esimd::simd<float, 32> x1b = h1.select<32, 1>(32);
                const esimd::simd<float, 32> x2a = h2.select<32, 1>(0);
                const esimd::simd<float, 32> x2b = h2.select<32, 1>(32);
                const esimd::simd<float, 32> x3a = h3.select<32, 1>(0);
                const esimd::simd<float, 32> x3b = h3.select<32, 1>(32);
                ss_acc[r] += x0a * x0a + x0b * x0b + x1a * x1a + x1b * x1b + x2a * x2a + x2b * x2b +
                             x3a * x3a + x3b * x3b;
              }
            } else {
              constexpr int kStep = STREAM_THREADS * 32;
              for (int c = s_lane * 32; c < hidden; c += 4 * kStep) {
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  const size_t off =
                      (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                      static_cast<size_t>(c);
                  const esimd::simd<float, 32> x0 =
                      esimd::block_load<sycl::half, 32>(x_hc + off, kActProps);
                  const esimd::simd<float, 32> x1 =
                      esimd::block_load<sycl::half, 32>(x_hc + off + kStep, kActProps);
                  const esimd::simd<float, 32> x2 =
                      esimd::block_load<sycl::half, 32>(x_hc + off + 2 * kStep, kActProps);
                  const esimd::simd<float, 32> x3 =
                      esimd::block_load<sycl::half, 32>(x_hc + off + 3 * kStep, kActProps);
                  ss_acc[r] += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                }
              }
            }
          } else {
            constexpr int kStep = STREAM_THREADS * 32;
            for (int c = s_lane * 32; c < hidden; c += 4 * kStep) {
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const size_t off =
                    (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                    static_cast<size_t>(c);
                const esimd::simd<sycl::half, 32> h0 =
                    esimd::block_load<sycl::half, 32>(x_hc + off, kActProps);
                const esimd::simd<sycl::half, 32> h1 =
                    esimd::block_load<sycl::half, 32>(x_hc + off + kStep, kActProps);
                const esimd::simd<sycl::half, 32> h2 =
                    esimd::block_load<sycl::half, 32>(x_hc + off + 2 * kStep, kActProps);
                const esimd::simd<sycl::half, 32> h3 =
                    esimd::block_load<sycl::half, 32>(x_hc + off + 3 * kStep, kActProps);
                const esimd::simd<float, 32> x0 = h0;
                ss_acc[r] += x0 * x0;
                const esimd::simd<float, 32> x1 = h1;
                ss_acc[r] += x1 * x1;
                const esimd::simd<float, 32> x2 = h2;
                ss_acc[r] += x2 * x2;
                const esimd::simd<float, 32> x3 = h3;
                ss_acc[r] += x3 * x3;
              }
            }
          }
        } else {
          for (int c = s_lane * 32; c < hidden; c += STREAM_THREADS * 32) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const size_t off = (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                                 static_cast<size_t>(c);
              esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_hc + off, kActProps);
              const float hp =
                  prev_h_post[static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)];
              const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                  prev_block_out + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c),
                  kActProps);
              xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
              ss_acc[r] += xv * xv;
            }
          }
        }
      }

#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::slm_scalar_store<float>(
            kRmsRedOff + static_cast<uint32_t>(((r * 4 + s_grp) * 16 + s_lane) * 4),
            esimd::reduce<float>(ss_acc[r], std::plus<>{}));
      }
      esimd::barrier();

      const esimd::simd<int32_t, 16> lane16(0, 1);
      const auto tail_mask = lane16 >= STREAM_THREADS;
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::simd<float, 16> p16 = esimd::slm_block_load<float, 16>(
            kRmsRedOff + static_cast<uint32_t>((r * 4 + s_grp) * 64));
        p16.merge(0.0f, tail_mask);
        inv_r[r] = esimd::rsqrt(esimd::reduce<float>(p16, std::plus<>{}) * inv_h + eps);
      }
    } else {
      for (int c = s_lane * 32; c < hidden; c += STREAM_THREADS * 32) {
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          const size_t off = (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                             static_cast<size_t>(c);
          esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_hc + off, kActProps);
          if (has_prev) {
            const float hp = prev_h_post[static_cast<size_t>(r) * 4u + static_cast<size_t>(s_grp)];
            const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(r) * h_sz + static_cast<size_t>(c), kActProps);
            xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
          }
          ss_acc[r] += xv * xv;
        }
      }
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::slm_scalar_store<float>(kRmsRedOff + static_cast<uint32_t>((r * kLocal + lid) * 4),
                                       esimd::reduce<float>(ss_acc[r], std::plus<>{}));
      }
      esimd::barrier();
      for (int idx = lid; idx < M_TILE * 4; idx += kLocal) {
        const esimd::simd<float, 8> p8 =
            esimd::slm_block_load<float, 8>(kRmsRedOff + static_cast<uint32_t>(idx * 8 * 4));
        const float inv = esimd::rsqrt(esimd::reduce<float>(p8, std::plus<>{}) * inv_h + eps);
        esimd::slm_scalar_store<float>(kInvRmsOff + static_cast<uint32_t>(idx * 4), inv);
      }
      esimd::barrier();
      inv_all = esimd::slm_block_load<float, 32>(kInvRmsOff);
    }
  }

  const int nt = wg;
  const int kg_begin = (lid * num_k_groups) / kLocal;
  const int kg_end = ((lid + 1) * num_k_groups) / kLocal;
  const size_t tile_w_base =
      static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kGroupU32;
  const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;

  if constexpr (M_TILE == 1) {
    esimd::simd<float, kTileN> total_acc = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = down_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          down_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      esimd::simd<float, kTileN> grp_acc0 = 0.0f;
      esimd::simd<float, kTileN> grp_acc1 = 0.0f;

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int k_off = kg * kGroup + chunk * 32;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const float inv = fast_stream_aligned ? inv_r[0] : static_cast<float>(inv_all[s_cur]);
          const size_t hc_off = static_cast<size_t>(s_cur) * h_sz + static_cast<size_t>(h_cur);

          const esimd::simd<float, 32> nw =
              esimd::block_load<float, 32>(hc_norm_w + hc_off, kActProps);
          esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_hc + hc_off, kActProps);
          if (has_prev) {
            const float hp = prev_h_post[s_cur];
            const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(h_cur), kActProps);
            xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
          }
          const esimd::simd<float, 32> x_f(esimd::simd<sycl::half, 32>(xv * inv * nw));

          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);

          auto accum_q8_1 = [&](esimd::simd<uint32_t, 64>& w64,
                                int x_base_idx) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              auto pb = w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int8_t>();
              grp_acc0 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(0)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 0]);
              grp_acc1 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(1)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 1]);
              grp_acc0 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(2)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 2]);
              grp_acc1 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(3)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 3]);
            }
          };

          accum_q8_1(w64_0, 0);
          accum_q8_1(w64_1, 16);
        }
      } else {
        for (int half_g = 0; half_g < 2; ++half_g) {
          const int k_off = kg * kGroup + half_g * 64;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const float inv = fast_stream_aligned ? inv_r[0] : static_cast<float>(inv_all[s_cur]);

          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          const size_t hc_base = static_cast<size_t>(s_cur) * h_sz + static_cast<size_t>(h_cur);
          esimd::simd<float, 64> nw64 =
              esimd::block_load<float, 64>(hc_norm_w + hc_base, kActProps);
          esimd::simd<sycl::half, 64> xh64 =
              esimd::block_load<sycl::half, 64>(x_hc + hc_base, kActProps);

          auto accum_chunk1 = [&](esimd::simd<uint32_t, 64>& w64, int c_sub) SYCL_ESIMD_FUNCTION {
            esimd::simd<float, 32> xv = xh64.select<32, 1>(c_sub);
            if (has_prev) {
              const float hp = prev_h_post[s_cur];
              const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                  prev_block_out + static_cast<size_t>(h_cur + c_sub), kActProps);
              xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
            }
            const esimd::simd<float, 32> x_f(
                esimd::simd<sycl::half, 32>(xv * inv * nw64.select<32, 1>(c_sub)));

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
              esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

              esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
              esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

              grp_acc0 +=
                  (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
              grp_acc1 +=
                  (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
              grp_acc0 +=
                  (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
              grp_acc1 +=
                  (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
              grp_acc0 +=
                  (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
              grp_acc1 +=
                  (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
              grp_acc0 +=
                  (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
              grp_acc1 +=
                  (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
            }
          };

          accum_chunk1(w64_0, 0);
          accum_chunk1(w64_1, 32);
        }
      }

      total_acc += (grp_acc0 + grp_acc1) * esimd::simd<float, kTileN>(sf_h);
    }

    esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kRowBytes, total_acc);
    esimd::barrier();

    if (lid == 0) {
      esimd::simd<float, kTileN> sum0 = total_acc;
      esimd::simd<float, kTileN> sum1 = esimd::slm_block_load<float, kTileN>(1u * kRowBytes);
      esimd::simd<float, kTileN> sum2 = esimd::slm_block_load<float, kTileN>(2u * kRowBytes);
      esimd::simd<float, kTileN> sum3 = esimd::slm_block_load<float, kTileN>(3u * kRowBytes);
#pragma unroll
      for (int ks = 4; ks < kLocal; ks += 4) {
        sum0 += esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(ks + 0) * kRowBytes);
        sum1 += esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(ks + 1) * kRowBytes);
        sum2 += esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(ks + 2) * kRowBytes);
        sum3 += esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(ks + 3) * kRowBytes);
      }
      const esimd::simd<float, kTileN> sum = (sum0 + sum1) + (sum2 + sum3);
      const esimd::simd<sycl::half, kTileN> sum_h(sum);
      const esimd::simd<float, kTileN> v = esimd::simd<float, kTileN>(sum_h) * 0.25f;
      esimd::block_store<sycl::half, kTileN>(out_mid_pad + static_cast<size_t>(nt * kTileN),
                                             esimd::simd<sycl::half, kTileN>(v * esimd_sigmoid(v)),
                                             kStoreProps);
    }
  } else if constexpr (M_TILE == 2) {
    // Dual-Row M=2 FP32 unpack (0-ULP identical to M=1, eliminates
    // 4x padded XMX DPAS and VNNI unpack overhead).
    esimd::simd<float, kTileN> total_acc0 = 0.0f;
    esimd::simd<float, kTileN> total_acc1 = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = down_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          down_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      esimd::simd<float, kTileN> g0_t0 = 0.0f;
      esimd::simd<float, kTileN> g1_t0 = 0.0f;
      esimd::simd<float, kTileN> g0_t1 = 0.0f;
      esimd::simd<float, kTileN> g1_t1 = 0.0f;

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int k_off = kg * kGroup + chunk * 32;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const float inv0 = fast_stream_aligned ? inv_r[0] : static_cast<float>(inv_all[s_cur]);
          const float inv1 =
              fast_stream_aligned ? inv_r[1] : static_cast<float>(inv_all[4 + s_cur]);
          const size_t hc_off0 = static_cast<size_t>(s_cur) * h_sz + static_cast<size_t>(h_cur);
          const size_t hc_off1 =
              (4u + static_cast<size_t>(s_cur)) * h_sz + static_cast<size_t>(h_cur);

          const esimd::simd<float, 32> nw =
              esimd::block_load<float, 32>(hc_norm_w + hc_off0, kActProps);
          esimd::simd<float, 32> xv0 = esimd::block_load<sycl::half, 32>(x_hc + hc_off0, kActProps);
          esimd::simd<float, 32> xv1 = esimd::block_load<sycl::half, 32>(x_hc + hc_off1, kActProps);
          if (has_prev) {
            const float hp0 = prev_h_post[s_cur];
            const float hp1 = prev_h_post[4 + s_cur];
            const esimd::simd<float, 32> bv0 = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(h_cur), kActProps);
            const esimd::simd<float, 32> bv1 = esimd::block_load<sycl::half, 32>(
                prev_block_out + h_sz + static_cast<size_t>(h_cur), kActProps);
            xv0 = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv0 + hp0 * bv0));
            xv1 = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv1 + hp1 * bv1));
          }
          const esimd::simd<float, 32> x0_f(esimd::simd<sycl::half, 32>(xv0 * inv0 * nw));
          const esimd::simd<float, 32> x1_f(esimd::simd<sycl::half, 32>(xv1 * inv1 * nw));

          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);

          auto accum_q8_2 = [&](esimd::simd<uint32_t, 64>& w64,
                                int x_base_idx) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              auto pb = w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int8_t>();
              const esimd::simd<float, kTileN> f0(pb.select<kTileN, 4>(0));
              const esimd::simd<float, kTileN> f1(pb.select<kTileN, 4>(1));
              g0_t0 += f0 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 0]);
              g1_t0 += f1 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 1]);
              g0_t1 += f0 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 0]);
              g1_t1 += f1 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 1]);

              const esimd::simd<float, kTileN> f2(pb.select<kTileN, 4>(2));
              const esimd::simd<float, kTileN> f3(pb.select<kTileN, 4>(3));
              g0_t0 += f2 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 2]);
              g1_t0 += f3 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 3]);
              g0_t1 += f2 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 2]);
              g1_t1 += f3 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 3]);
            }
          };

          accum_q8_2(w64_0, 0);
          accum_q8_2(w64_1, 16);
        }
      } else {
        for (int half_g = 0; half_g < 2; ++half_g) {
          const int k_off = kg * kGroup + half_g * 64;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const float inv0 = fast_stream_aligned ? inv_r[0] : static_cast<float>(inv_all[s_cur]);
          const float inv1 =
              fast_stream_aligned ? inv_r[1] : static_cast<float>(inv_all[4 + s_cur]);

          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          const size_t hc_base0 = static_cast<size_t>(s_cur) * h_sz + static_cast<size_t>(h_cur);
          const size_t hc_base1 =
              (4u + static_cast<size_t>(s_cur)) * h_sz + static_cast<size_t>(h_cur);
          esimd::simd<float, 64> nw64 =
              esimd::block_load<float, 64>(hc_norm_w + hc_base0, kActProps);
          esimd::simd<sycl::half, 64> xh0_64 =
              esimd::block_load<sycl::half, 64>(x_hc + hc_base0, kActProps);
          esimd::simd<sycl::half, 64> xh1_64 =
              esimd::block_load<sycl::half, 64>(x_hc + hc_base1, kActProps);

          auto accum_chunk2 = [&](esimd::simd<uint32_t, 64>& w64, int c_sub) SYCL_ESIMD_FUNCTION {
            esimd::simd<float, 32> xv0 = xh0_64.select<32, 1>(c_sub);
            esimd::simd<float, 32> xv1 = xh1_64.select<32, 1>(c_sub);
            if (has_prev) {
              const float hp0 = prev_h_post[s_cur];
              const float hp1 = prev_h_post[4 + s_cur];
              const esimd::simd<float, 32> bv0 = esimd::block_load<sycl::half, 32>(
                  prev_block_out + static_cast<size_t>(h_cur + c_sub), kActProps);
              const esimd::simd<float, 32> bv1 = esimd::block_load<sycl::half, 32>(
                  prev_block_out + h_sz + static_cast<size_t>(h_cur + c_sub), kActProps);
              xv0 = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv0 + hp0 * bv0));
              xv1 = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv1 + hp1 * bv1));
            }
            const esimd::simd<float, 32> nw = nw64.select<32, 1>(c_sub);
            const esimd::simd<float, 32> x0_f(esimd::simd<sycl::half, 32>(xv0 * inv0 * nw));
            const esimd::simd<float, 32> x1_f(esimd::simd<sycl::half, 32>(xv1 * inv1 * nw));

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
              esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

              esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
              esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
              g0_t0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]);
              g1_t0 += f4 * static_cast<float>(x0_f[sub * 8 + 4]);
              g0_t1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]);
              g1_t1 += f4 * static_cast<float>(x1_f[sub * 8 + 4]);

              esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
              esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
              esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
              g0_t0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]);
              g1_t0 += f5 * static_cast<float>(x0_f[sub * 8 + 5]);
              g0_t1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]);
              g1_t1 += f5 * static_cast<float>(x1_f[sub * 8 + 5]);

              esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
              esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
              esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
              g0_t0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]);
              g1_t0 += f6 * static_cast<float>(x0_f[sub * 8 + 6]);
              g0_t1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]);
              g1_t1 += f6 * static_cast<float>(x1_f[sub * 8 + 6]);

              esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
              esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
              esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
              esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
              g0_t0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]);
              g1_t0 += f7 * static_cast<float>(x0_f[sub * 8 + 7]);
              g0_t1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]);
              g1_t1 += f7 * static_cast<float>(x1_f[sub * 8 + 7]);
            }
          };

          accum_chunk2(w64_0, 0);
          accum_chunk2(w64_1, 32);
        }
      }

      const esimd::simd<float, kTileN> sf_f(sf_h);
      total_acc0 += (g0_t0 + g1_t0) * sf_f;
      total_acc1 += (g0_t1 + g1_t1) * sf_f;
    }

    const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
    esimd::slm_block_store<float, kTileN>(my_base, total_acc0);
    esimd::slm_block_store<float, kTileN>(my_base + kRowBytes, total_acc1);
    esimd::barrier();

    if (lid < 2) {
      esimd::simd<float, kTileN> sum =
          esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(lid) * kRowBytes);
#pragma unroll
      for (int ks = 1; ks < kLocal; ++ks) {
        sum += esimd::slm_block_load<float, kTileN>(static_cast<uint32_t>(ks) * kThreadSlmBytes +
                                                    static_cast<uint32_t>(lid) * kRowBytes);
      }
      const esimd::simd<sycl::half, kTileN> sum_h(sum);
      const esimd::simd<float, kTileN> v = esimd::simd<float, kTileN>(sum_h) * 0.25f;
      esimd::block_store<sycl::half, kTileN>(
          out_mid_pad + static_cast<size_t>(lid) * static_cast<size_t>(up_k_pad) +
              static_cast<size_t>(nt * kTileN),
          esimd::simd<sycl::half, kTileN>(v * esimd_sigmoid(v)), kStoreProps);
    }
  } else {
    esimd::simd<float, 64> acc0 = 0.0f;
    esimd::simd<float, 64> acc1 = 0.0f;

    for (int kg = kg_begin; kg < kg_end; ++kg) {
      esimd::simd<float, 64> grp0 = 0.0f;
      esimd::simd<float, 64> grp1 = 0.0f;
      const uint32_t* w_ptr = down_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;

      for (int chunk = 0; chunk < 4; ++chunk) {
        const int k_off = kg * kGroup + chunk * 32;
        const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
        const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
        const size_t h_off = static_cast<size_t>(h_cur);

        const esimd::simd<float, 32> nw = esimd::block_load<float, 32>(
            hc_norm_w + static_cast<size_t>(s_cur) * h_sz + h_off, kActProps);

        esimd::simd<sycl::half, 128> A0;
        esimd::simd<sycl::half, 128> A1;
        if constexpr (M_TILE < 8) {
          A0 = sycl::half(0.0f);
          A1 = sycl::half(0.0f);
        }
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          const float inv =
              fast_stream_aligned ? inv_r[r] : static_cast<float>(inv_all[r * 4 + s_cur]);
          const size_t x_off =
              (static_cast<size_t>(r) * 4u + static_cast<size_t>(s_cur)) * h_sz + h_off;
          esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_hc + x_off, kActProps);
          if (has_prev) {
            const float hp = prev_h_post[static_cast<size_t>(r) * 4u + static_cast<size_t>(s_cur)];
            const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(r) * h_sz + h_off, kActProps);
            xv = esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
          }
          esimd::simd<sycl::half, 32> yh(xv * inv * nw);
          A0.select<16, 1>(r * 16) = yh.select<16, 1>(0);
          A1.select<16, 1>(r * 16) = yh.select<16, 1>(16);
        }

        if constexpr (IS_Q8) {
          {
            esimd::simd<uint32_t, 64> w64_0 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
            esimd::simd<sycl::half, 128> B0_lo;
            esimd::simd<sycl::half, 128> B1_lo;
            unpack_q8_k16_to_vnni(w64_0, B0_lo, B1_lo);
            grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
            grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);
          }
          {
            esimd::simd<uint32_t, 64> w64_1 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
            esimd::simd<sycl::half, 128> B0_hi;
            esimd::simd<sycl::half, 128> B1_hi;
            unpack_q8_k16_to_vnni(w64_1, B0_hi, B1_hi);
            grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
            grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
          }
        } else {
          const esimd::simd<sycl::half, 16> bias0 = sycl::half(-1032.0f);
          esimd::simd<uint32_t, 64> w64 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          esimd::simd<sycl::half, 128> B0_lo;
          esimd::simd<sycl::half, 128> B1_lo;
          unpack_w4_k16_to_vnni(w64.select<32, 1>(0), bias0, B0_lo, B1_lo);
          grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
          grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);

          esimd::simd<sycl::half, 128> B0_hi;
          esimd::simd<sycl::half, 128> B1_hi;
          unpack_w4_k16_to_vnni(w64.select<32, 1>(32), bias0, B0_hi, B1_hi);
          grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
          grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
        }
      }

      esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
          down_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
      const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        acc0.select<8, 1>(r * 8) += grp0.select<8, 1>(r * 8) * s0;
        acc1.select<8, 1>(r * 8) += grp1.select<8, 1>(r * 8) * s1;
      }
    }

    const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::simd<float, 16> out_f;
      out_f.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
      out_f.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
      esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes, out_f);
    }
    esimd::barrier();

    if (lid < M_TILE) {
      esimd::simd<float, 16> sum =
          esimd::slm_block_load<float, 16>(static_cast<uint32_t>(lid) * kRowBytes);
#pragma unroll
      for (int ks = 1; ks < kLocal; ++ks) {
        sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(ks) * kThreadSlmBytes +
                                                static_cast<uint32_t>(lid) * kRowBytes);
      }
      const esimd::simd<sycl::half, 16> sum_h(sum);
      const esimd::simd<float, 16> v = esimd::simd<float, 16>(sum_h) * 0.25f;
      esimd::block_store<sycl::half, 16>(
          out_mid_pad + static_cast<size_t>(lid) * static_cast<size_t>(up_k_pad) +
              static_cast<size_t>(nt * kTileN),
          esimd::simd<sycl::half, 16>(v * esimd_sigmoid(v)), kStoreProps);
    }
  }
}

template <int M_TILE, int STREAM_THREADS>
sycl::event launch_dhc4_fused_norm_down_silu_impl(
    sycl::queue& q, const sycl::half* x_hc, const float* hc_norm_w, const sycl::half* inject_w_f16,
    const uint32_t* down_w, const sycl::half* down_s, sycl::half* out_normed,
    sycl::half* out_mid_pad, float* out_post, int hidden, int lowrank, int up_k_pad, float eps,
    const sycl::half* prev_block_out, const float* prev_h_post, sycl::half* x_hc_injected_out) {
  constexpr int kLocal = 4 * STREAM_THREADS;
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  const int hc_h = 4 * hidden;
  const int num_down_tiles = lowrank / kTileN;
  const int num_k_groups = hc_h / kGroup;
  const bool do_inject = (inject_w_f16 != nullptr && out_post != nullptr);
  const bool has_prev = (prev_block_out != nullptr && prev_h_post != nullptr);
  const bool write_prev = (has_prev && x_hc_injected_out != nullptr);
  const bool fast_m2_role2 =
      (M_TILE == 2 && do_inject && !has_prev && hidden == STREAM_THREADS * 256);
  const int role2_wgs = ((M_TILE == 1 && do_inject) || fast_m2_role2) ? 4 : M_TILE;
  const int total_wgs = num_down_tiles + role2_wgs;
  const float inv_h = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          dhc4_fused_norm_down_silu_body<M_TILE, STREAM_THREADS, false>(
                              item, hidden, num_down_tiles, up_k_pad, lowrank, out_mid_pad, x_hc,
                              hc_norm_w, out_normed, has_prev, prev_h_post, prev_block_out,
                              write_prev, do_inject, x_hc_injected_out, inv_h, eps, hc_h,
                              inject_w_f16, out_post, num_k_groups, down_w, down_s);
                        });
}

template <int M_TILE, int STREAM_THREADS>
sycl::event launch_dhc4_q8_fused_norm_down_silu_impl(
    sycl::queue& q, const sycl::half* x_hc, const float* hc_norm_w, const sycl::half* inject_w_f16,
    const uint32_t* down_w, const sycl::half* down_s, sycl::half* out_normed,
    sycl::half* out_mid_pad, float* out_post, int hidden, int lowrank, int up_k_pad, float eps,
    const sycl::half* prev_block_out, const float* prev_h_post, sycl::half* x_hc_injected_out) {
  constexpr int kLocal = 4 * STREAM_THREADS;
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  const int hc_h = 4 * hidden;
  const int num_down_tiles = lowrank / kTileN;
  const int num_k_groups = hc_h / kGroup;
  const bool do_inject = (inject_w_f16 != nullptr && out_post != nullptr);
  const bool has_prev = (prev_block_out != nullptr && prev_h_post != nullptr);
  const bool write_prev = (has_prev && x_hc_injected_out != nullptr);
  const bool fast_m2_role2 =
      (M_TILE == 2 && do_inject && !has_prev && hidden == STREAM_THREADS * 256);
  const int role2_wgs = ((M_TILE == 1 && do_inject) || fast_m2_role2) ? 4 : M_TILE;
  const int total_wgs = num_down_tiles + role2_wgs;
  const float inv_h = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          dhc4_fused_norm_down_silu_body<M_TILE, STREAM_THREADS, true>(
                              item, hidden, num_down_tiles, up_k_pad, lowrank, out_mid_pad, x_hc,
                              hc_norm_w, out_normed, has_prev, prev_h_post, prev_block_out,
                              write_prev, do_inject, x_hc_injected_out, inv_h, eps, hc_h,
                              inject_w_f16, out_post, num_k_groups, down_w, down_s);
                        });
}

template <int M_TILE, int SPLIT_K, bool IS_Q8>
SYCL_ESIMD_FUNCTION inline void dhc4_fused_up_gated_mix_body(
    sycl::nd_item<1> item, int num_h_tiles, int num_k_groups, int hidden, const sycl::half* mid_pad,
    const uint32_t* up_w, [[maybe_unused]] int up_k_pad, const sycl::half* up_s,
    const sycl::half* hc_normed, sycl::half* out_mixed) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "M_TILE must be in [1, 8]");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 3, "SPLIT_K must be 1, 2, or 3");
  static_assert(Q8G128Spec::kTileN == W4A16G128Spec::kTileN, "W4 and Q8 must share kTileN");
  static_assert(Q8G128Spec::kGroupSize == W4A16G128Spec::kGroupSize,
                "W4 and Q8 must share kGroupSize");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr size_t kGroupU32 =
      IS_Q8 ? static_cast<size_t>(Q8G128Spec::kSubsPerGroup * Q8G128Spec::kTileN) : 256u;
  constexpr int kWgHTiles = (SPLIT_K == 1 || (M_TILE == 1 && SPLIT_K == 2)) ? 2 : 1;
  constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;  // 16 (M1/SK2), 12 (SK3), 8 (SK1 or M>1 SK2)
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(M_TILE * kLocal) * kRowBytes;

  esimd::slm_init<kSlmBytes>();
  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_ht = (kWgHTiles == 2) ? (lid / (4 * SPLIT_K)) : 0;
  const int rem = (kWgHTiles == 2) ? (lid % (4 * SPLIT_K)) : lid;
  const int s = (SPLIT_K > 1) ? (rem / SPLIT_K) : rem;
  const int ks = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
  const int ht = wg_id * kWgHTiles + local_ht;
  const int nt = s * num_h_tiles + ht;

  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kScaleProps = kActProps;

  const int kg_begin = (SPLIT_K > 1) ? ((ks * num_k_groups) / SPLIT_K) : 0;
  const int kg_end = (SPLIT_K > 1) ? (((ks + 1) * num_k_groups) / SPLIT_K) : num_k_groups;

  const size_t tile_w_base =
      static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kGroupU32;
  const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;
  const size_t h_sz = static_cast<size_t>(hidden);

  if constexpr (M_TILE == 1) {
    esimd::simd<float, kTileN> total_acc = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_ptr = mid_pad + static_cast<size_t>(kg * kGroup);
      const uint32_t* w_ptr = up_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          up_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

      esimd::simd<float, kTileN> grp_acc0 = 0.0f;
      esimd::simd<float, kTileN> grp_acc1 = 0.0f;

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
          const esimd::simd<float, 32> x_f =
              esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

          auto accum_q8_1 = [&](esimd::simd<uint32_t, 64>& w64,
                                int x_base_idx) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              auto pb = w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int8_t>();
              grp_acc0 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(0)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 0]);
              grp_acc1 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(1)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 1]);
              grp_acc0 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(2)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 2]);
              grp_acc1 += esimd::simd<float, kTileN>(pb.select<kTileN, 4>(3)) *
                          static_cast<float>(x_f[x_base_idx + sub * 4 + 3]);
            }
          };

          accum_q8_1(w64_0, 0);
          accum_q8_1(w64_1, 16);
        }
      } else {
        for (int half_g = 0; half_g < 2; ++half_g) {
          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          esimd::simd<sycl::half, 64> xh =
              esimd::block_load<sycl::half, 64>(x_ptr + half_g * 64, kActProps);

          auto accum_chunk1 = [&](esimd::simd<uint32_t, 64>& w64,
                                  const esimd::simd<float, 32>& x_f) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
              esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

              esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
              esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

              grp_acc0 +=
                  (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
              grp_acc1 +=
                  (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
              grp_acc0 +=
                  (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
              grp_acc1 +=
                  (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
              grp_acc0 +=
                  (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
              grp_acc1 +=
                  (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
              grp_acc0 +=
                  (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
              grp_acc1 +=
                  (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
            }
          };

          accum_chunk1(w64_0, esimd::simd<float, 32>(xh.select<32, 1>(0)));
          accum_chunk1(w64_1, esimd::simd<float, 32>(xh.select<32, 1>(32)));
        }
      }

      total_acc += (grp_acc0 + grp_acc1) * esimd::simd<float, kTileN>(sf_h);
    }

    if constexpr (SPLIT_K > 1) {
      esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kRowBytes, total_acc);
      esimd::barrier();

      if (lid < kWgHTiles) {
        const int out_ht = wg_id * kWgHTiles + lid;
        const size_t r_hc = static_cast<size_t>(out_ht * kTileN);
        const esimd::simd<float, kTileN> nv0 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc, kActProps);
        const esimd::simd<float, kTileN> nv1 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + h_sz, kActProps);
        const esimd::simd<float, kTileN> nv2 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + 2u * h_sz, kActProps);
        const esimd::simd<float, kTileN> nv3 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + 3u * h_sz, kActProps);

        esimd::simd<float, kTileN> g0;
        esimd::simd<float, kTileN> g1;
        esimd::simd<float, kTileN> g2;
        esimd::simd<float, kTileN> g3;
        if constexpr (SPLIT_K == 3) {
          g0 = esimd::slm_block_load<float, kTileN>(0u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(1u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(2u * kRowBytes);
          g1 = esimd::slm_block_load<float, kTileN>(3u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(4u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(5u * kRowBytes);
          g2 = esimd::slm_block_load<float, kTileN>(6u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(7u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(8u * kRowBytes);
          g3 = esimd::slm_block_load<float, kTileN>(9u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(10u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(11u * kRowBytes);
        } else {
          const uint32_t hb = static_cast<uint32_t>(lid * 8) * kRowBytes;
          g0 = esimd::slm_block_load<float, kTileN>(hb + 0u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(hb + 1u * kRowBytes);
          g1 = esimd::slm_block_load<float, kTileN>(hb + 2u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(hb + 3u * kRowBytes);
          g2 = esimd::slm_block_load<float, kTileN>(hb + 4u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(hb + 5u * kRowBytes);
          g3 = esimd::slm_block_load<float, kTileN>(hb + 6u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(hb + 7u * kRowBytes);
        }

        const esimd::simd<float, kTileN> mixed =
            (esimd_sigmoid(g0) * nv0 + esimd_sigmoid(g1) * nv1 + esimd_sigmoid(g2) * nv2 +
             esimd_sigmoid(g3) * nv3) *
            0.25f;
        esimd::block_store<sycl::half, kTileN>(out_mixed + r_hc,
                                               esimd::simd<sycl::half, kTileN>(mixed), kStoreProps);
      }
    } else {
      const esimd::simd<float, kTileN> nv = esimd::block_load<sycl::half, kTileN>(
          hc_normed + static_cast<size_t>(s) * h_sz + static_cast<size_t>(ht * kTileN), kActProps);
      const esimd::simd<float, kTileN> contrib = esimd_sigmoid(total_acc) * nv;
      esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(local_ht * 4 + s) * kRowBytes,
                                            contrib);
      esimd::barrier();

      if (s == 0) {
        const uint32_t base = static_cast<uint32_t>(local_ht * 4) * kRowBytes;
        const esimd::simd<float, kTileN> mixed =
            (esimd::slm_block_load<float, kTileN>(base) +
             esimd::slm_block_load<float, kTileN>(base + kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 2u * kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 3u * kRowBytes)) *
            0.25f;
        esimd::block_store<sycl::half, kTileN>(out_mixed + static_cast<size_t>(ht * kTileN),
                                               esimd::simd<sycl::half, kTileN>(mixed), kStoreProps);
      }
    }
  } else if constexpr (M_TILE == 2) {
    // Dual-Row M=2 FP32 unpack (0-ULP identical to M=1, eliminates
    // 4x padded XMX DPAS + VNNI unpack and enables SPLIT_K=2 on H=2048).
    esimd::simd<float, kTileN> total_acc0 = 0.0f;
    esimd::simd<float, kTileN> total_acc1 = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = up_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const sycl::half* x0_ptr = mid_pad + static_cast<size_t>(kg * kGroup);
      const sycl::half* x1_ptr =
          mid_pad + static_cast<size_t>(up_k_pad) + static_cast<size_t>(kg * kGroup);
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          up_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

      esimd::simd<float, kTileN> g0_t0 = 0.0f;
      esimd::simd<float, kTileN> g1_t0 = 0.0f;
      esimd::simd<float, kTileN> g0_t1 = 0.0f;
      esimd::simd<float, kTileN> g1_t1 = 0.0f;

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
          const esimd::simd<float, 32> x0_f =
              esimd::block_load<sycl::half, 32>(x0_ptr + chunk * 32, kActProps);
          const esimd::simd<float, 32> x1_f =
              esimd::block_load<sycl::half, 32>(x1_ptr + chunk * 32, kActProps);

          auto accum_q8_2 = [&](esimd::simd<uint32_t, 64>& w64,
                                int x_base_idx) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              auto pb = w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int8_t>();
              const esimd::simd<float, kTileN> f0(pb.select<kTileN, 4>(0));
              const esimd::simd<float, kTileN> f1(pb.select<kTileN, 4>(1));
              g0_t0 += f0 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 0]);
              g1_t0 += f1 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 1]);
              g0_t1 += f0 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 0]);
              g1_t1 += f1 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 1]);

              const esimd::simd<float, kTileN> f2(pb.select<kTileN, 4>(2));
              const esimd::simd<float, kTileN> f3(pb.select<kTileN, 4>(3));
              g0_t0 += f2 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 2]);
              g1_t0 += f3 * static_cast<float>(x0_f[x_base_idx + sub * 4 + 3]);
              g0_t1 += f2 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 2]);
              g1_t1 += f3 * static_cast<float>(x1_f[x_base_idx + sub * 4 + 3]);
            }
          };

          accum_q8_2(w64_0, 0);
          accum_q8_2(w64_1, 16);
        }
      } else {
        for (int half_g = 0; half_g < 2; ++half_g) {
          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          esimd::simd<sycl::half, 64> xh0 =
              esimd::block_load<sycl::half, 64>(x0_ptr + half_g * 64, kActProps);
          esimd::simd<sycl::half, 64> xh1 =
              esimd::block_load<sycl::half, 64>(x1_ptr + half_g * 64, kActProps);

          auto accum_chunk2 = [&](esimd::simd<uint32_t, 64>& w64,
                                  const esimd::simd<float, 32>& x0_f,
                                  const esimd::simd<float, 32>& x1_f) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
              esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

              esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
              esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
              esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
              g0_t0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]);
              g1_t0 += f4 * static_cast<float>(x0_f[sub * 8 + 4]);
              g0_t1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]);
              g1_t1 += f4 * static_cast<float>(x1_f[sub * 8 + 4]);

              esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
              esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
              esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
              esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
              g0_t0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]);
              g1_t0 += f5 * static_cast<float>(x0_f[sub * 8 + 5]);
              g0_t1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]);
              g1_t1 += f5 * static_cast<float>(x1_f[sub * 8 + 5]);

              esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
              esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
              esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
              esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
              g0_t0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]);
              g1_t0 += f6 * static_cast<float>(x0_f[sub * 8 + 6]);
              g0_t1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]);
              g1_t1 += f6 * static_cast<float>(x1_f[sub * 8 + 6]);

              esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
              esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
              esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
              esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
              g0_t0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]);
              g1_t0 += f7 * static_cast<float>(x0_f[sub * 8 + 7]);
              g0_t1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]);
              g1_t1 += f7 * static_cast<float>(x1_f[sub * 8 + 7]);
            }
          };

          accum_chunk2(w64_0, esimd::simd<float, 32>(xh0.select<32, 1>(0)),
                       esimd::simd<float, 32>(xh1.select<32, 1>(0)));
          accum_chunk2(w64_1, esimd::simd<float, 32>(xh0.select<32, 1>(32)),
                       esimd::simd<float, 32>(xh1.select<32, 1>(32)));
        }
      }

      const esimd::simd<float, kTileN> sf_f(sf_h);
      total_acc0 += (g0_t0 + g1_t0) * sf_f;
      total_acc1 += (g0_t1 + g1_t1) * sf_f;
    }

    if constexpr (SPLIT_K > 1) {
      esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kRowBytes, total_acc0);
      esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(kLocal + lid) * kRowBytes,
                                            total_acc1);
      esimd::barrier();

      if (lid < 2) {
        const size_t r_hc = static_cast<size_t>(lid) * 4u * h_sz + static_cast<size_t>(ht * kTileN);
        const esimd::simd<float, kTileN> nv0 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc, kActProps);
        const esimd::simd<float, kTileN> nv1 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + h_sz, kActProps);
        const esimd::simd<float, kTileN> nv2 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + 2u * h_sz, kActProps);
        const esimd::simd<float, kTileN> nv3 =
            esimd::block_load<sycl::half, kTileN>(hc_normed + r_hc + 3u * h_sz, kActProps);

        const uint32_t r_slm = static_cast<uint32_t>(lid * kLocal) * kRowBytes;
        esimd::simd<float, kTileN> g0;
        esimd::simd<float, kTileN> g1;
        esimd::simd<float, kTileN> g2;
        esimd::simd<float, kTileN> g3;
        if constexpr (SPLIT_K == 3) {
          g0 = esimd::slm_block_load<float, kTileN>(r_slm + 0u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 1u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 2u * kRowBytes);
          g1 = esimd::slm_block_load<float, kTileN>(r_slm + 3u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 4u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 5u * kRowBytes);
          g2 = esimd::slm_block_load<float, kTileN>(r_slm + 6u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 7u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 8u * kRowBytes);
          g3 = esimd::slm_block_load<float, kTileN>(r_slm + 9u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 10u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 11u * kRowBytes);
        } else {
          g0 = esimd::slm_block_load<float, kTileN>(r_slm + 0u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 1u * kRowBytes);
          g1 = esimd::slm_block_load<float, kTileN>(r_slm + 2u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 3u * kRowBytes);
          g2 = esimd::slm_block_load<float, kTileN>(r_slm + 4u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 5u * kRowBytes);
          g3 = esimd::slm_block_load<float, kTileN>(r_slm + 6u * kRowBytes) +
               esimd::slm_block_load<float, kTileN>(r_slm + 7u * kRowBytes);
        }

        const esimd::simd<float, kTileN> mixed =
            (esimd_sigmoid(g0) * nv0 + esimd_sigmoid(g1) * nv1 + esimd_sigmoid(g2) * nv2 +
             esimd_sigmoid(g3) * nv3) *
            0.25f;
        esimd::block_store<sycl::half, kTileN>(
            out_mixed + static_cast<size_t>(lid) * h_sz + static_cast<size_t>(ht * kTileN),
            esimd::simd<sycl::half, kTileN>(mixed), kStoreProps);
      }
    } else {
      const size_t c_off = static_cast<size_t>(ht * kTileN);
      const esimd::simd<float, kTileN> nv0 = esimd::block_load<sycl::half, kTileN>(
          hc_normed + static_cast<size_t>(s) * h_sz + c_off, kActProps);
      const esimd::simd<float, kTileN> nv1 = esimd::block_load<sycl::half, kTileN>(
          hc_normed + (4u + static_cast<size_t>(s)) * h_sz + c_off, kActProps);
      esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(local_ht * 4 + s) * kRowBytes,
                                            esimd_sigmoid(total_acc0) * nv0);
      esimd::slm_block_store<float, kTileN>(
          static_cast<uint32_t>(kLocal + local_ht * 4 + s) * kRowBytes,
          esimd_sigmoid(total_acc1) * nv1);
      esimd::barrier();

      if (s < 2) {
        const uint32_t base = static_cast<uint32_t>(s * kLocal + local_ht * 4) * kRowBytes;
        const esimd::simd<float, kTileN> mixed =
            (esimd::slm_block_load<float, kTileN>(base) +
             esimd::slm_block_load<float, kTileN>(base + kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 2u * kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 3u * kRowBytes)) *
            0.25f;
        esimd::block_store<sycl::half, kTileN>(out_mixed + static_cast<size_t>(s) * h_sz + c_off,
                                               esimd::simd<sycl::half, kTileN>(mixed), kStoreProps);
      }
    }
  } else {
    // Full 8-row XMX DPAS (dpas.8x8) with chunk-scoped A0/A1 (0 GRF spill).
    esimd::simd<float, 64> acc0 = 0.0f;
    esimd::simd<float, 64> acc1 = 0.0f;

    for (int kg = kg_begin; kg < kg_end; ++kg) {
      esimd::simd<float, 64> grp0 = 0.0f;
      esimd::simd<float, 64> grp1 = 0.0f;
      const uint32_t* w_ptr = up_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;

      for (int chunk = 0; chunk < 4; ++chunk) {
        const size_t k_off = static_cast<size_t>(kg * kGroup + chunk * 32);

        esimd::simd<sycl::half, 128> A0;
        esimd::simd<sycl::half, 128> A1;
        if constexpr (M_TILE < 8) {
          A0 = sycl::half(0.0f);
          A1 = sycl::half(0.0f);
        }
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          esimd::simd<sycl::half, 32> xr = esimd::block_load<sycl::half, 32>(
              mid_pad + static_cast<size_t>(r) * static_cast<size_t>(up_k_pad) + k_off, kActProps);
          A0.select<16, 1>(r * 16) = xr.select<16, 1>(0);
          A1.select<16, 1>(r * 16) = xr.select<16, 1>(16);
        }

        if constexpr (IS_Q8) {
          {
            esimd::simd<uint32_t, 64> w64_0 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
            esimd::simd<sycl::half, 128> B0_lo;
            esimd::simd<sycl::half, 128> B1_lo;
            unpack_q8_k16_to_vnni(w64_0, B0_lo, B1_lo);
            grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
            grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);
          }
          {
            esimd::simd<uint32_t, 64> w64_1 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
            esimd::simd<sycl::half, 128> B0_hi;
            esimd::simd<sycl::half, 128> B1_hi;
            unpack_q8_k16_to_vnni(w64_1, B0_hi, B1_hi);
            grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
            grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
          }
        } else {
          const esimd::simd<sycl::half, 16> bias0 = sycl::half(-1032.0f);
          esimd::simd<uint32_t, 64> w64 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          esimd::simd<sycl::half, 128> B0_lo;
          esimd::simd<sycl::half, 128> B1_lo;
          unpack_w4_k16_to_vnni(w64.select<32, 1>(0), bias0, B0_lo, B1_lo);
          grp0 = xmx::dpas<8, 8, float>(grp0, B0_lo, A0);
          grp1 = xmx::dpas<8, 8, float>(grp1, B1_lo, A0);

          esimd::simd<sycl::half, 128> B0_hi;
          esimd::simd<sycl::half, 128> B1_hi;
          unpack_w4_k16_to_vnni(w64.select<32, 1>(32), bias0, B0_hi, B1_hi);
          grp0 = xmx::dpas<8, 8, float>(grp0, B0_hi, A1);
          grp1 = xmx::dpas<8, 8, float>(grp1, B1_hi, A1);
        }
      }

      esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
          up_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
      const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        acc0.select<8, 1>(r * 8) += grp0.select<8, 1>(r * 8) * s0;
        acc1.select<8, 1>(r * 8) += grp1.select<8, 1>(r * 8) * s1;
      }
    }

    if constexpr (SPLIT_K > 1) {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::simd<float, 16> gate_r;
        gate_r.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
        gate_r.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
        esimd::slm_block_store<float, 16>(static_cast<uint32_t>(r * kLocal + lid) * kRowBytes,
                                          gate_r);
      }
      esimd::barrier();

      if (lid < M_TILE) {
        const size_t r_hc = static_cast<size_t>(lid) * 4u * h_sz + static_cast<size_t>(ht * kTileN);
        const esimd::simd<float, 16> nv0 =
            esimd::block_load<sycl::half, 16>(hc_normed + r_hc, kActProps);
        const esimd::simd<float, 16> nv1 =
            esimd::block_load<sycl::half, 16>(hc_normed + r_hc + h_sz, kActProps);
        const esimd::simd<float, 16> nv2 =
            esimd::block_load<sycl::half, 16>(hc_normed + r_hc + 2u * h_sz, kActProps);
        const esimd::simd<float, 16> nv3 =
            esimd::block_load<sycl::half, 16>(hc_normed + r_hc + 3u * h_sz, kActProps);

        const uint32_t r_slm = static_cast<uint32_t>(lid * kLocal) * kRowBytes;
        esimd::simd<float, 16> g0;
        esimd::simd<float, 16> g1;
        esimd::simd<float, 16> g2;
        esimd::simd<float, 16> g3;
        if constexpr (SPLIT_K == 3) {
          g0 = esimd::slm_block_load<float, 16>(r_slm + 0u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 1u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 2u * kRowBytes);
          g1 = esimd::slm_block_load<float, 16>(r_slm + 3u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 4u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 5u * kRowBytes);
          g2 = esimd::slm_block_load<float, 16>(r_slm + 6u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 7u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 8u * kRowBytes);
          g3 = esimd::slm_block_load<float, 16>(r_slm + 9u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 10u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 11u * kRowBytes);
        } else {
          g0 = esimd::slm_block_load<float, 16>(r_slm + 0u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 1u * kRowBytes);
          g1 = esimd::slm_block_load<float, 16>(r_slm + 2u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 3u * kRowBytes);
          g2 = esimd::slm_block_load<float, 16>(r_slm + 4u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 5u * kRowBytes);
          g3 = esimd::slm_block_load<float, 16>(r_slm + 6u * kRowBytes) +
               esimd::slm_block_load<float, 16>(r_slm + 7u * kRowBytes);
        }

        const esimd::simd<float, 16> mixed = (esimd_sigmoid(g0) * nv0 + esimd_sigmoid(g1) * nv1 +
                                              esimd_sigmoid(g2) * nv2 + esimd_sigmoid(g3) * nv3) *
                                             0.25f;
        esimd::block_store<sycl::half, 16>(
            out_mixed + static_cast<size_t>(lid) * h_sz + static_cast<size_t>(ht * kTileN),
            esimd::simd<sycl::half, 16>(mixed), kStoreProps);
      }
    } else {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::simd<float, 16> gate_r;
        gate_r.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
        gate_r.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
        const esimd::simd<float, 16> nv = esimd::block_load<sycl::half, 16>(
            hc_normed + (static_cast<size_t>(r) * 4u + static_cast<size_t>(s)) * h_sz +
                static_cast<size_t>(ht * kTileN),
            kActProps);
        const uint32_t slm_off = static_cast<uint32_t>((local_ht * M_TILE + r) * 4 + s) * kRowBytes;
        esimd::slm_block_store<float, 16>(slm_off, esimd_sigmoid(gate_r) * nv);
      }
      esimd::barrier();

      for (int r = s; r < M_TILE; r += 4) {
        const uint32_t base = static_cast<uint32_t>((local_ht * M_TILE + r) * 4) * kRowBytes;
        const esimd::simd<float, 16> mixed =
            (esimd::slm_block_load<float, 16>(base) +
             esimd::slm_block_load<float, kTileN>(base + kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 2u * kRowBytes) +
             esimd::slm_block_load<float, kTileN>(base + 3u * kRowBytes)) *
            0.25f;
        esimd::block_store<sycl::half, 16>(
            out_mixed + static_cast<size_t>(r) * h_sz + static_cast<size_t>(ht * kTileN),
            esimd::simd<sycl::half, 16>(mixed), kStoreProps);
      }
    }
  }
}

template <int M_TILE, int SPLIT_K>
sycl::event launch_dhc4_fused_up_gated_mix_impl(sycl::queue& q, const sycl::half* mid_pad,
                                                const sycl::half* hc_normed, const uint32_t* up_w,
                                                const sycl::half* up_s, sycl::half* out_mixed,
                                                int hidden, int up_k_pad) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgHTiles = (SPLIT_K == 1 || (M_TILE == 1 && SPLIT_K == 2)) ? 2 : 1;
  constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;
  const int num_h_tiles = hidden / kTileN;
  const int num_wgs = num_h_tiles / kWgHTiles;
  const int num_k_groups = up_k_pad / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (M_TILE == 1) {
          dhc4_fused_up_gated_mix_body<1, SPLIT_K, false>(item, num_h_tiles, num_k_groups, hidden,
                                                          mid_pad, up_w, 0, up_s, hc_normed,
                                                          out_mixed);
        } else {
          // Preserve exact lambda capture order for M_TILE > 1:
          // (num_h_tiles, num_k_groups, hidden, up_w, mid_pad, up_k_pad, up_s, hc_normed, out_mixed).
          const int h_tiles = num_h_tiles;
          const int k_groups = num_k_groups;
          const int hid = hidden;
          const uint32_t* w_arg = up_w;
          const sycl::half* m_arg = mid_pad;
          dhc4_fused_up_gated_mix_body<M_TILE, SPLIT_K, false>(
              item, h_tiles, k_groups, hid, m_arg, w_arg, up_k_pad, up_s, hc_normed, out_mixed);
        }
      });
}

template <int M_TILE, int SPLIT_K>
sycl::event launch_dhc4_q8_fused_up_gated_mix_impl(sycl::queue& q, const sycl::half* mid_pad,
                                                   const sycl::half* hc_normed,
                                                   const uint32_t* up_w, const sycl::half* up_s,
                                                   sycl::half* out_mixed, int hidden,
                                                   int up_k_pad) {
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  constexpr int kWgHTiles = (SPLIT_K == 1 || (M_TILE == 1 && SPLIT_K == 2)) ? 2 : 1;
  constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;
  const int num_h_tiles = hidden / kTileN;
  const int num_wgs = num_h_tiles / kWgHTiles;
  const int num_k_groups = up_k_pad / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (M_TILE == 1) {
          dhc4_fused_up_gated_mix_body<1, SPLIT_K, true>(item, num_h_tiles, num_k_groups, hidden,
                                                         mid_pad, up_w, 0, up_s, hc_normed,
                                                         out_mixed);
        } else {
          // Preserve exact lambda capture order for M_TILE > 1:
          // (num_h_tiles, num_k_groups, hidden, up_w, mid_pad, up_k_pad, up_s, hc_normed, out_mixed).
          const int h_tiles = num_h_tiles;
          const int k_groups = num_k_groups;
          const int hid = hidden;
          const uint32_t* w_arg = up_w;
          const sycl::half* m_arg = mid_pad;
          dhc4_fused_up_gated_mix_body<M_TILE, SPLIT_K, true>(
              item, h_tiles, k_groups, hid, m_arg, w_arg, up_k_pad, up_s, hc_normed, out_mixed);
        }
      });
}

}  // namespace

sycl::event launch_dhc4_fused_norm_down_silu(sycl::queue& q, const sycl::half* x_hc,
                                             const float* hc_norm_w, const sycl::half* inject_w_f16,
                                             const uint32_t* down_w, const sycl::half* down_s,
                                             sycl::half* out_normed, sycl::half* out_mid_pad,
                                             float* out_post, int hidden, int lowrank, int up_k_pad,
                                             float eps, int m, const sycl::half* prev_block_out,
                                             const float* prev_h_post,
                                             sycl::half* x_hc_injected_out) {
  if (hidden <= 0 || (hidden % 32) != 0 || lowrank <= 0 || (lowrank % 16) != 0 ||
      up_k_pad < lowrank || (up_k_pad % 16) != 0 || m <= 0) {
    throw std::invalid_argument(
        "launch_dhc4_fused_norm_down_silu: requires hidden%32==0, lowrank%16==0, "
        "up_k_pad>=lowrank, m>0");
  }
  const bool use_40t = ((hidden % 1280) == 0);
  if (use_40t && m <= 8) {
    switch (m) {
      case 1:
        return launch_dhc4_fused_norm_down_silu_impl<1, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 2:
        return launch_dhc4_fused_norm_down_silu_impl<2, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 3:
        return launch_dhc4_fused_norm_down_silu_impl<3, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 4:
        return launch_dhc4_fused_norm_down_silu_impl<4, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 5:
        return launch_dhc4_fused_norm_down_silu_impl<5, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 6:
        return launch_dhc4_fused_norm_down_silu_impl<6, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 7:
        return launch_dhc4_fused_norm_down_silu_impl<7, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      default:
        return launch_dhc4_fused_norm_down_silu_impl<8, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    }
  }
  switch (m) {
    case 1:
      return launch_dhc4_fused_norm_down_silu_impl<1, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 2:
      return launch_dhc4_fused_norm_down_silu_impl<2, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 3:
      return launch_dhc4_fused_norm_down_silu_impl<3, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 4:
      return launch_dhc4_fused_norm_down_silu_impl<4, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 5:
      return launch_dhc4_fused_norm_down_silu_impl<5, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 6:
      return launch_dhc4_fused_norm_down_silu_impl<6, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 7:
      return launch_dhc4_fused_norm_down_silu_impl<7, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 8:
      return launch_dhc4_fused_norm_down_silu_impl<8, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    default:
      throw std::invalid_argument("launch_dhc4_fused_norm_down_silu: requires m in [1, 8]");
  }
}

sycl::event launch_dhc4_fused_up_gated_mix(sycl::queue& q, const sycl::half* mid_pad,
                                           const sycl::half* hc_normed, const uint32_t* up_w,
                                           const sycl::half* up_s, sycl::half* out_mixed,
                                           int hidden, int up_k_pad, int m) {
  if (hidden <= 0 || (hidden % 32) != 0 || up_k_pad <= 0 || (up_k_pad % 128) != 0 || m <= 0) {
    throw std::invalid_argument(
        "launch_dhc4_fused_up_gated_mix: requires hidden%32==0, up_k_pad%128==0, m>0");
  }
  const bool use_sk3 = (((up_k_pad / 128) % 3) == 0);
  const bool use_sk2 = !use_sk3 && (((up_k_pad / 128) % 2) == 0);
  if (use_sk3 && m <= 8) {
    switch (m) {
      case 1:
        return launch_dhc4_fused_up_gated_mix_impl<1, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 2:
        return launch_dhc4_fused_up_gated_mix_impl<2, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 3:
        return launch_dhc4_fused_up_gated_mix_impl<3, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 4:
        return launch_dhc4_fused_up_gated_mix_impl<4, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 5:
        return launch_dhc4_fused_up_gated_mix_impl<5, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 6:
        return launch_dhc4_fused_up_gated_mix_impl<6, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 7:
        return launch_dhc4_fused_up_gated_mix_impl<7, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      default:
        return launch_dhc4_fused_up_gated_mix_impl<8, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
    }
  }
  if (use_sk2 && m <= 8) {
    switch (m) {
      case 1:
        return launch_dhc4_fused_up_gated_mix_impl<1, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 2:
        return launch_dhc4_fused_up_gated_mix_impl<2, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 3:
        return launch_dhc4_fused_up_gated_mix_impl<3, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 4:
        return launch_dhc4_fused_up_gated_mix_impl<4, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 5:
        return launch_dhc4_fused_up_gated_mix_impl<5, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 6:
        return launch_dhc4_fused_up_gated_mix_impl<6, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      case 7:
        return launch_dhc4_fused_up_gated_mix_impl<7, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
      default:
        return launch_dhc4_fused_up_gated_mix_impl<8, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                         out_mixed, hidden, up_k_pad);
    }
  }
  switch (m) {
    case 1:
      return launch_dhc4_fused_up_gated_mix_impl<1, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 2:
      return launch_dhc4_fused_up_gated_mix_impl<2, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 3:
      return launch_dhc4_fused_up_gated_mix_impl<3, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 4:
      return launch_dhc4_fused_up_gated_mix_impl<4, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 5:
      return launch_dhc4_fused_up_gated_mix_impl<5, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 6:
      return launch_dhc4_fused_up_gated_mix_impl<6, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 7:
      return launch_dhc4_fused_up_gated_mix_impl<7, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    case 8:
      return launch_dhc4_fused_up_gated_mix_impl<8, 1>(q, mid_pad, hc_normed, up_w, up_s, out_mixed,
                                                       hidden, up_k_pad);
    default:
      throw std::invalid_argument("launch_dhc4_fused_up_gated_mix: requires m in [1, 8]");
  }
}

sycl::event launch_dhc4_fused_2k(sycl::queue& q, const sycl::half* x_hc, const float* hc_norm_w,
                                 const sycl::half* inject_w_f16, const uint32_t* down_w,
                                 const sycl::half* down_s, const uint32_t* up_w,
                                 const sycl::half* up_s, sycl::half* hc_normed_scratch,
                                 sycl::half* hc_mid_pad_scratch, sycl::half* out_mixed,
                                 float* out_post, int hidden, int lowrank, int up_k_pad, float eps,
                                 int m, const sycl::half* prev_block_out, const float* prev_h_post,
                                 sycl::half* x_hc_injected_out) {
  launch_dhc4_fused_norm_down_silu(
      q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, hc_normed_scratch, hc_mid_pad_scratch,
      out_post, hidden, lowrank, up_k_pad, eps, m, prev_block_out, prev_h_post, x_hc_injected_out);
  return launch_dhc4_fused_up_gated_mix(q, hc_mid_pad_scratch, hc_normed_scratch, up_w, up_s,
                                        out_mixed, hidden, up_k_pad, m);
}

sycl::event launch_dhc4_q8_fused_norm_down_silu(
    sycl::queue& q, const sycl::half* x_hc, const float* hc_norm_w, const sycl::half* inject_w_f16,
    const uint32_t* down_w, const sycl::half* down_s, sycl::half* out_normed,
    sycl::half* out_mid_pad, float* out_post, int hidden, int lowrank, int up_k_pad, float eps,
    int m, const sycl::half* prev_block_out, const float* prev_h_post,
    sycl::half* x_hc_injected_out) {
  if (hidden <= 0 || (hidden % 32) != 0 || lowrank <= 0 || (lowrank % 16) != 0 ||
      up_k_pad < lowrank || (up_k_pad % 16) != 0 || m <= 0 || m > 8) {
    throw std::invalid_argument(
        "launch_dhc4_q8_fused_norm_down_silu: requires hidden%32==0, lowrank%16==0, "
        "up_k_pad>=lowrank, m in 1..8");
  }
  const bool use_40t = ((hidden % 1280) == 0);
  if (use_40t) {
    switch (m) {
      case 1:
        return launch_dhc4_q8_fused_norm_down_silu_impl<1, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 2:
        return launch_dhc4_q8_fused_norm_down_silu_impl<2, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 3:
        return launch_dhc4_q8_fused_norm_down_silu_impl<3, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 4:
        return launch_dhc4_q8_fused_norm_down_silu_impl<4, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 5:
        return launch_dhc4_q8_fused_norm_down_silu_impl<5, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 6:
        return launch_dhc4_q8_fused_norm_down_silu_impl<6, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      case 7:
        return launch_dhc4_q8_fused_norm_down_silu_impl<7, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
      default:
        return launch_dhc4_q8_fused_norm_down_silu_impl<8, 10>(
            q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
            hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    }
  }
  switch (m) {
    case 1:
      return launch_dhc4_q8_fused_norm_down_silu_impl<1, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 2:
      return launch_dhc4_q8_fused_norm_down_silu_impl<2, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 3:
      return launch_dhc4_q8_fused_norm_down_silu_impl<3, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 4:
      return launch_dhc4_q8_fused_norm_down_silu_impl<4, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 5:
      return launch_dhc4_q8_fused_norm_down_silu_impl<5, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 6:
      return launch_dhc4_q8_fused_norm_down_silu_impl<6, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    case 7:
      return launch_dhc4_q8_fused_norm_down_silu_impl<7, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
    default:
      return launch_dhc4_q8_fused_norm_down_silu_impl<8, 8>(
          q, x_hc, hc_norm_w, inject_w_f16, down_w, down_s, out_normed, out_mid_pad, out_post,
          hidden, lowrank, up_k_pad, eps, prev_block_out, prev_h_post, x_hc_injected_out);
  }
}

sycl::event launch_dhc4_q8_fused_up_gated_mix(sycl::queue& q, const sycl::half* mid_pad,
                                              const sycl::half* hc_normed, const uint32_t* up_w,
                                              const sycl::half* up_s, sycl::half* out_mixed,
                                              int hidden, int up_k_pad, int m) {
  if (hidden <= 0 || (hidden % 32) != 0 || up_k_pad <= 0 || (up_k_pad % 128) != 0 || m <= 0 ||
      m > 8) {
    throw std::invalid_argument(
        "launch_dhc4_q8_fused_up_gated_mix: requires hidden%32==0, up_k_pad%128==0, m in 1..8");
  }
  const bool use_sk3 = (((up_k_pad / 128) % 3) == 0);
  const bool use_sk2 = !use_sk3 && (((up_k_pad / 128) % 2) == 0);
  if (use_sk3) {
    switch (m) {
      case 1:
        return launch_dhc4_q8_fused_up_gated_mix_impl<1, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 2:
        return launch_dhc4_q8_fused_up_gated_mix_impl<2, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 3:
        return launch_dhc4_q8_fused_up_gated_mix_impl<3, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 4:
        return launch_dhc4_q8_fused_up_gated_mix_impl<4, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 5:
        return launch_dhc4_q8_fused_up_gated_mix_impl<5, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 6:
        return launch_dhc4_q8_fused_up_gated_mix_impl<6, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 7:
        return launch_dhc4_q8_fused_up_gated_mix_impl<7, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      default:
        return launch_dhc4_q8_fused_up_gated_mix_impl<8, 3>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
    }
  }
  if (use_sk2) {
    switch (m) {
      case 1:
        return launch_dhc4_q8_fused_up_gated_mix_impl<1, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 2:
        return launch_dhc4_q8_fused_up_gated_mix_impl<2, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 3:
        return launch_dhc4_q8_fused_up_gated_mix_impl<3, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 4:
        return launch_dhc4_q8_fused_up_gated_mix_impl<4, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 5:
        return launch_dhc4_q8_fused_up_gated_mix_impl<5, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 6:
        return launch_dhc4_q8_fused_up_gated_mix_impl<6, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      case 7:
        return launch_dhc4_q8_fused_up_gated_mix_impl<7, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
      default:
        return launch_dhc4_q8_fused_up_gated_mix_impl<8, 2>(q, mid_pad, hc_normed, up_w, up_s,
                                                            out_mixed, hidden, up_k_pad);
    }
  }
  switch (m) {
    case 1:
      return launch_dhc4_q8_fused_up_gated_mix_impl<1, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 2:
      return launch_dhc4_q8_fused_up_gated_mix_impl<2, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 3:
      return launch_dhc4_q8_fused_up_gated_mix_impl<3, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 4:
      return launch_dhc4_q8_fused_up_gated_mix_impl<4, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 5:
      return launch_dhc4_q8_fused_up_gated_mix_impl<5, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 6:
      return launch_dhc4_q8_fused_up_gated_mix_impl<6, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    case 7:
      return launch_dhc4_q8_fused_up_gated_mix_impl<7, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
    default:
      return launch_dhc4_q8_fused_up_gated_mix_impl<8, 1>(q, mid_pad, hc_normed, up_w, up_s,
                                                          out_mixed, hidden, up_k_pad);
  }
}

sycl::event launch_moe_router_stage1_shared_gu_gate_m1(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter) {
  if (num_experts <= 0 || num_experts > 512 || hidden <= 0 || (hidden % 128) != 0 ||
      sh_inter <= 0 || (sh_inter % 16) != 0) {
    throw std::invalid_argument(
        "launch_moe_router_stage1_shared_gu_gate_m1: invalid num_experts/hidden/sh_inter");
  }
  constexpr int kLocal = 16;
  constexpr int kExpertsPerWg = 8;
  constexpr int kRouterSplitK = 2;
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kSharedSplitK = 16;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 2u * kRowBytes;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;  // 2 KB

  const int router_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;
  const int num_k_groups = hidden / kGroup;
  const int num_sh_tiles = sh_inter / kTileN;
  const int total_wgs = router_wgs + num_sh_tiles;  // exact 64 WGs for E=256, sh_inter=512!

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        if (wg < router_wgs) {
          const int local_e = lid / kRouterSplitK;
          const int s = lid % kRouterSplitK;
          const int e = wg * kExpertsPerWg + local_e;
          const int k_begin = ((s * num_c32) / kRouterSplitK) * 32;
          const int k_end = (((s + 1) * num_c32) / kRouterSplitK) * 32;

          esimd::simd<float, 32> acc = 0.0f;
          if (e < num_experts) {
            const sycl::half* w_row =
                router_w + static_cast<size_t>(e) * static_cast<size_t>(hidden);
            if ((hidden % 256) == 0) {
              for (int c = k_begin; c + 128 <= k_end; c += 128) {
                esimd::simd<sycl::half, 128> wh =
                    esimd::block_load<sycl::half, 128>(w_row + c, kWeightProps);
                esimd::simd<sycl::half, 128> xh =
                    esimd::block_load<sycl::half, 128>(x + c, kActProps);
                acc += esimd::simd<float, 32>(wh.select<32, 1>(0)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(32)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(64)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(96)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(96));
              }
            } else {
              for (int c = s * 32; c < hidden; c += kRouterSplitK * 32) {
                const esimd::simd<float, 32> wv =
                    esimd::block_load<sycl::half, 32>(w_row + c, kWeightProps);
                const esimd::simd<float, 32> xv =
                    esimd::block_load<sycl::half, 32>(x + c, kActProps);
                acc += xv * wv;
              }
            }
          }

          esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u,
                                         esimd::reduce<float>(acc, std::plus<>{}));
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 16> parts = esimd::slm_block_load<float, 16>(0u);
            esimd::simd<float, 8> logits8 = parts.select<8, 2>(0) + parts.select<8, 2>(1);
            const int e_base = wg * kExpertsPerWg;
            float* dst = logits_scratch + static_cast<size_t>(e_base);
            if (e_base + 8 <= num_experts) {
              if (router_bias != nullptr) {
                logits8 += esimd::block_load<float, 8>(router_bias + e_base, kMetaProps);
              }
              esimd::block_store<float, 8>(dst, logits8, kLogitStoreProps);
            } else {
              const esimd::simd<int32_t, 8> lane(0, 1);
              const auto mask = (e_base + lane) < num_experts;
              const esimd::simd<uint32_t, 8> byte_off(0u, 4u);
              if (router_bias != nullptr) {
                logits8 += esimd::gather<float, 8>(router_bias + e_base, byte_off, mask);
              }
              esimd::scatter<float, 8>(dst, byte_off, logits8, mask);
            }
          }
          return;
        }

        // Shared-Expert W4A16_G128 Gate+Up+SiLU (1 tile/WG x 16 Split-K = 16 threads/WG)
        const int nt = wg - router_wgs;
        const int s = lid;
        const int kg_begin = (s * num_k_groups) / kSharedSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSharedSplitK;

        const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
        const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
        const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
        const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

        if (nt < num_sh_tiles && kg_begin < kg_end) {
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* gw_ptr = shared_gu_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = shared_gu_qw + up_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g_f0 = 0.0f;
            esimd::simd<float, kTileN> g_f1 = 0.0f;
            esimd::simd<float, kTileN> u_f0 = 0.0f;
            esimd::simd<float, kTileN> u_f1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> gw64 =
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
              esimd::simd<uint32_t, 64> uw64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
              const esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

              auto accum_w4 = [&](esimd::simd<uint32_t, 64>& w64, esimd::simd<float, kTileN>& f0,
                                  esimd::simd<float, kTileN>& f1) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                  esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                  f0 += (b0.bit_cast_view<float>() - 8388616.0f) *
                        static_cast<float>(x_f[sub * 8 + 0]);
                  f1 += (b4.bit_cast_view<float>() - 8388616.0f) *
                        static_cast<float>(x_f[sub * 8 + 4]);
                  f0 += (b1.bit_cast_view<float>() - 524296.0f) *
                        static_cast<float>(x_f[sub * 8 + 1]);
                  f1 += (b5.bit_cast_view<float>() - 524296.0f) *
                        static_cast<float>(x_f[sub * 8 + 5]);
                  f0 +=
                      (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                  f1 +=
                      (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                  f0 +=
                      (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                  f1 +=
                      (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
                }
              };
              accum_w4(gw64, g_f0, g_f1);
              accum_w4(uw64, u_f0, u_f1);
            }

            const esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                shared_gu_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            const esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                shared_gu_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            gate_acc += (g_f0 + g_f1) * gs;
            up_acc += (u_f0 + u_f1) * us;
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(s) * kThreadSlmBytes;
        esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
        esimd::slm_block_store<float, kTileN>(my_off + kRowBytes, up_acc);
        esimd::barrier();

        if (s == 0 && nt < num_sh_tiles) {
          esimd::simd<float, kTileN> g_sum = gate_acc;
          esimd::simd<float, kTileN> u_sum = up_acc;
#pragma unroll
          for (int ks = 1; ks < kSharedSplitK; ++ks) {
            const uint32_t off = static_cast<uint32_t>(ks) * kThreadSlmBytes;
            g_sum += esimd::slm_block_load<float, kTileN>(off);
            u_sum += esimd::slm_block_load<float, kTileN>(off + kRowBytes);
          }
          const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
          esimd::block_store<sycl::half, kTileN>(shared_mid + nt * kTileN,
                                                 esimd::simd<sycl::half, kTileN>(silu_g * u_sum),
                                                 kStoreProps);
        }
      });
}

sycl::event launch_moe_router_stage2_fast_256_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    const int16_t* slot_table_layer, int32_t* out_hot_slots, float* out_hot_wts) {
  if (num_experts <= 0 || num_experts > 256 || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      hidden <= 0 || (hidden % 32) != 0) {
    throw std::invalid_argument(
        "launch_moe_router_stage2_fast_256_m1: requires E in 1..256, top_k in 1..16, hidden%32==0");
  }
  constexpr int kLocal = 16;
  constexpr uint32_t kMaxOff = 0u;         // 64 B: 16 local maxes (or WG 1 shared_gate partials)
  constexpr uint32_t kSumOff = 64u;        // 64 B: 16 local exp sums
  constexpr uint32_t kChunkMaxOff = 128u;  // 64 B: 16 chunk max probs
  constexpr uint32_t kProbsOff = 192u;     // 1,024 B: 16 x 16 probs
  constexpr uint32_t kSlmBytes = kProbsOff + 256u * sizeof(float);  // 1,216 B

  const bool do_shared_gate = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int num_wgs = 1 + (do_shared_gate ? 1 : 0);
  const int num_c32 = hidden / 32;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        // WG 1 (optional, concurrent on a separate Xe-core): shared_gate_w @ x -> out_shared_hc_post.
        if (wg == 1) {
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign4;
          if (shared_gate_w == nullptr) {
            if (lid == 0) {
              esimd::block_store<float, 4>(out_shared_hc_post,
                                           esimd::block_load<float, 4>(mlp_hc_post, kPostProps),
                                           kPostProps);
            }
            return;
          }
          const int k_begin = ((lid * num_c32) / kLocal) * 32;
          const int k_end = (((lid + 1) * num_c32) / kLocal) * 32;
          esimd::simd<float, 32> acc = 0.0f;
          int c = k_begin;
          for (; c + 128 <= k_end; c += 128) {
            esimd::simd<sycl::half, 128> wh =
                esimd::block_load<sycl::half, 128>(shared_gate_w + c, kWeightProps);
            esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(x + c, kActProps);
            acc += esimd::simd<float, 32>(wh.select<32, 1>(0)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(32)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(64)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(96)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(96));
          }
          for (; c < k_end; c += 32) {
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(shared_gate_w + c, kWeightProps);
            const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x + c, kActProps);
            acc += xv * wv;
          }
          esimd::slm_scalar_store<float>(kMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::reduce<float>(acc, std::plus<>{}));
          esimd::barrier();
          if (lid == 0) {
            const float tot =
                esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(kMaxOff), std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(mlp_hc_post, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post, pv, kPostProps);
          }
          return;
        }

        // WG 0: 16-thread parallel SIMD16 Softmax/Sigmoid + 2-barrier lazy chunk-max Top-K + Hot-Pack.
        const esimd::simd<int32_t, 16> lane16(0, 1);
        const int base = lid * 16;
        const auto valid = (base + lane16) < num_experts;
        esimd::simd<float, 16> v = -1e30f;
        if (base + 16 <= num_experts) {
          v = esimd::block_load<float, 16>(logits_scratch + base, kMetaProps);
        } else if (base < num_experts) {
          const esimd::simd<uint32_t, 16> byte_off(0u, 4u);
          v.merge(esimd::gather<float, 16>(logits_scratch + base, byte_off, valid), valid);
        }

        esimd::simd<float, 16> p;
        if (use_sigmoid) {
          p = esimd_sigmoid<16>(v);
          p.merge(-2.0f, !valid);
          esimd::slm_scalar_store<float>(kChunkMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(p));
          esimd::slm_block_store<float, 16>(kProbsOff + static_cast<uint32_t>(lid) * 64u, p);
          esimd::barrier();
        } else {
          esimd::slm_scalar_store<float>(kMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(v));
          esimd::barrier();
          const float g_max = esimd::hmax<float>(esimd::slm_block_load<float, 16>(kMaxOff));
          p = esimd::exp(v - g_max);
          p.merge(0.0f, !valid);
          const float l_sum = esimd::reduce<float>(p, std::plus<>{});
          p.merge(-2.0f, !valid);
          esimd::slm_scalar_store<float>(kSumOff + static_cast<uint32_t>(lid) * 4u, l_sum);
          esimd::slm_scalar_store<float>(kChunkMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(p));
          esimd::slm_block_store<float, 16>(kProbsOff + static_cast<uint32_t>(lid) * 64u, p);
          esimd::barrier();
        }

        if (lid != 0) return;

        float inv_sum = 1.0f;
        if (!use_sigmoid) {
          const float sum_exp =
              esimd::reduce<float>(esimd::slm_block_load<float, 16>(kSumOff), std::plus<>{});
          inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        }

        esimd::simd<float, 16> cmax = esimd::slm_block_load<float, 16>(kChunkMaxOff);
        esimd::simd<int32_t, 16> sel_ids = -1;
        esimd::simd<float, 16> sel_wts = 0.0f;
        float topk_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
          const float g_p = esimd::hmax<float>(cmax);
          esimd::simd<int32_t, 16> cmask = 1024;
          cmask.merge(lane16, cmax == g_p);
          const int32_t best_c = esimd::hmin<int32_t>(cmask);

          const uint32_t ch_off = kProbsOff + static_cast<uint32_t>(best_c) * 64u;
          esimd::simd<float, 16> ch = esimd::slm_block_load<float, 16>(ch_off);
          esimd::simd<int32_t, 16> lmask = 1024;
          lmask.merge(lane16, ch == g_p);
          const int32_t best_l = esimd::hmin<int32_t>(lmask);

          ch.merge(-2.0f, lane16 == best_l);
          esimd::slm_block_store<float, 16>(ch_off, ch);
          cmax.merge(esimd::hmax<float>(ch), lane16 == best_c);

          const int32_t g_e = best_c * 16 + best_l;
          const float prob = g_p * inv_sum;
          const auto is_k = (lane16 == k);
          sel_ids.merge(g_e, is_k);
          sel_wts.merge(prob, is_k);
          topk_sum += prob;
        }

        int k_eff = top_k;
        const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
        if (!use_dyn) {
          const float mul =
              (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
          sel_wts *= mul;
        } else {
          const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
          const float target = moe_top_p * topk_sum;
          float kept_sum = 0.0f;
          k_eff = 0;
          for (int k = 0; k < top_k; ++k) {
            esimd::simd<float, 16> cur = 0.0f;
            cur.merge(sel_wts, lane16 == k);
            kept_sum += esimd::reduce<float>(cur, std::plus<>{});
            k_eff = k + 1;
            if (k_eff >= eff_min_k && kept_sum >= target) break;
          }
          const float mul =
              (kept_sum > 0.0f)
                  ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                  : route_scale;
          sel_wts *= mul;
          sel_ids.merge(-1, lane16 >= k_eff);
          sel_wts.merge(0.0f, lane16 >= k_eff);
        }

        const auto out_mask = lane16 < top_k;
        const esimd::simd<uint32_t, 16> out_off(0u, 4u);
        esimd::scatter<int32_t, 16>(out_ids, out_off, sel_ids, out_mask);
        esimd::scatter<float, 16>(out_wts, out_off, sel_wts, out_mask);
        if (out_k_eff != nullptr) out_k_eff[0] = k_eff;
        if (slot_table_layer != nullptr && out_hot_slots != nullptr && out_hot_wts != nullptr) {
          int32_t hot_cnt = 0;
          for (int i = 0; i < k_eff; ++i) {
            const int32_t eid = static_cast<int32_t>(sel_ids[i]);
            if (eid >= 0) {
              const int32_t slot = static_cast<int32_t>(slot_table_layer[eid]);
              if (slot >= 0) {
                out_hot_slots[hot_cnt] = slot;
                out_hot_wts[hot_cnt] = static_cast<float>(sel_wts[i]);
                ++hot_cnt;
              }
            }
          }
          for (int i = hot_cnt; i < top_k; ++i) {
            out_hot_slots[i] = -1;
            out_hot_wts[i] = 0.0f;
          }
        }
      });
}

sycl::event launch_moe_router_stage2_fast_512_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    const int16_t* slot_table_layer, int32_t* out_hot_slots, float* out_hot_wts) {
  if (num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16 || top_k > num_experts ||
      hidden <= 0 || (hidden % 32) != 0) {
    throw std::invalid_argument(
        "launch_moe_router_stage2_fast_512_m1: requires E in 1..512, top_k in 1..16, hidden%32==0");
  }
  constexpr int kLocal = 16;
  constexpr uint32_t kMaxOff = 0u;         // 64 B: 16 local maxes (or WG 1 shared_gate partials)
  constexpr uint32_t kSumOff = 64u;        // 64 B: 16 local exp sums
  constexpr uint32_t kChunkMaxOff = 128u;  // 64 B: 16 chunk max probs
  constexpr uint32_t kProbsOff = 192u;     // 2,048 B: 16 x 32 probs
  constexpr uint32_t kSlmBytes = kProbsOff + 512u * sizeof(float);  // 2,240 B

  const bool do_shared_gate = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int num_wgs = 1 + (do_shared_gate ? 1 : 0);
  const int num_c32 = hidden / 32;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        // WG 1 (optional, concurrent on a separate Xe-core): shared_gate_w @ x -> out_shared_hc_post.
        if (wg == 1) {
          constexpr auto kPostProps = xedeek::esimd_lsc::kAlign4;
          if (shared_gate_w == nullptr) {
            if (lid == 0) {
              esimd::block_store<float, 4>(out_shared_hc_post,
                                           esimd::block_load<float, 4>(mlp_hc_post, kPostProps),
                                           kPostProps);
            }
            return;
          }
          const int k_begin = ((lid * num_c32) / kLocal) * 32;
          const int k_end = (((lid + 1) * num_c32) / kLocal) * 32;
          esimd::simd<float, 32> acc = 0.0f;
          int c = k_begin;
          for (; c + 128 <= k_end; c += 128) {
            esimd::simd<sycl::half, 128> wh =
                esimd::block_load<sycl::half, 128>(shared_gate_w + c, kWeightProps);
            esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(x + c, kActProps);
            acc += esimd::simd<float, 32>(wh.select<32, 1>(0)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(32)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(64)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                   esimd::simd<float, 32>(wh.select<32, 1>(96)) *
                       esimd::simd<float, 32>(xh.select<32, 1>(96));
          }
          for (; c < k_end; c += 32) {
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(shared_gate_w + c, kWeightProps);
            const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x + c, kActProps);
            acc += xv * wv;
          }
          esimd::slm_scalar_store<float>(kMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::reduce<float>(acc, std::plus<>{}));
          esimd::barrier();
          if (lid == 0) {
            const float tot =
                esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(kMaxOff), std::plus<>{});
            const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
            const float gate = 1.0f / (1.0f + esimd::exp(-cl));
            const esimd::simd<float, 4> pv =
                esimd::block_load<float, 4>(mlp_hc_post, kPostProps) * gate;
            esimd::block_store<float, 4>(out_shared_hc_post, pv, kPostProps);
          }
          return;
        }

        // WG 0: 16-thread parallel SIMD32 Softmax/Sigmoid + 2-barrier lazy chunk-max Top-K + Hot-Pack.
        const esimd::simd<int32_t, 32> lane32(0, 1);
        const esimd::simd<int32_t, 16> lane16(0, 1);
        const int base = lid * 32;
        const auto valid = (base + lane32) < num_experts;
        esimd::simd<float, 32> v = -1e30f;
        if (base + 32 <= num_experts) {
          v = esimd::block_load<float, 32>(logits_scratch + base, kMetaProps);
        } else if (base < num_experts) {
          const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
          v.merge(esimd::gather<float, 32>(logits_scratch + base, byte_off, valid), valid);
        }

        esimd::simd<float, 32> p;
        if (use_sigmoid) {
          p = esimd_sigmoid<32>(v);
          p.merge(-2.0f, !valid);
          esimd::slm_scalar_store<float>(kChunkMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(p));
          esimd::slm_block_store<float, 32>(kProbsOff + static_cast<uint32_t>(lid) * 128u, p);
          esimd::barrier();
        } else {
          esimd::slm_scalar_store<float>(kMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(v));
          esimd::barrier();
          const float g_max = esimd::hmax<float>(esimd::slm_block_load<float, 16>(kMaxOff));
          p = esimd::exp(v - g_max);
          p.merge(0.0f, !valid);
          const float l_sum = esimd::reduce<float>(p, std::plus<>{});
          p.merge(-2.0f, !valid);
          esimd::slm_scalar_store<float>(kSumOff + static_cast<uint32_t>(lid) * 4u, l_sum);
          esimd::slm_scalar_store<float>(kChunkMaxOff + static_cast<uint32_t>(lid) * 4u,
                                         esimd::hmax<float>(p));
          esimd::slm_block_store<float, 32>(kProbsOff + static_cast<uint32_t>(lid) * 128u, p);
          esimd::barrier();
        }

        if (lid != 0) return;

        float inv_sum = 1.0f;
        if (!use_sigmoid) {
          const float sum_exp =
              esimd::reduce<float>(esimd::slm_block_load<float, 16>(kSumOff), std::plus<>{});
          inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        }

        esimd::simd<float, 16> cmax = esimd::slm_block_load<float, 16>(kChunkMaxOff);
        esimd::simd<int32_t, 16> sel_ids = -1;
        esimd::simd<float, 16> sel_wts = 0.0f;
        float topk_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
          const float g_p = esimd::hmax<float>(cmax);
          esimd::simd<int32_t, 16> cmask = 1024;
          cmask.merge(lane16, cmax == g_p);
          const int32_t best_c = esimd::hmin<int32_t>(cmask);

          const uint32_t ch_off = kProbsOff + static_cast<uint32_t>(best_c) * 128u;
          esimd::simd<float, 32> ch = esimd::slm_block_load<float, 32>(ch_off);
          esimd::simd<int32_t, 32> lmask = 1024;
          lmask.merge(lane32, ch == g_p);
          const int32_t best_l = esimd::hmin<int32_t>(lmask);

          ch.merge(-2.0f, lane32 == best_l);
          esimd::slm_block_store<float, 32>(ch_off, ch);
          cmax.merge(esimd::hmax<float>(ch), lane16 == best_c);

          const int32_t g_e = best_c * 32 + best_l;
          const float prob = g_p * inv_sum;
          const auto is_k = (lane16 == k);
          sel_ids.merge(g_e, is_k);
          sel_wts.merge(prob, is_k);
          topk_sum += prob;
        }

        int k_eff = top_k;
        const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
        if (!use_dyn) {
          const float mul =
              (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
          sel_wts *= mul;
        } else {
          const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
          const float target = moe_top_p * topk_sum;
          float kept_sum = 0.0f;
          k_eff = 0;
          for (int k = 0; k < top_k; ++k) {
            esimd::simd<float, 16> cur = 0.0f;
            cur.merge(sel_wts, lane16 == k);
            kept_sum += esimd::reduce<float>(cur, std::plus<>{});
            k_eff = k + 1;
            if (k_eff >= eff_min_k && kept_sum >= target) break;
          }
          const float mul =
              (kept_sum > 0.0f)
                  ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                  : route_scale;
          sel_wts *= mul;
          sel_ids.merge(-1, lane16 >= k_eff);
          sel_wts.merge(0.0f, lane16 >= k_eff);
        }

        const auto out_mask = lane16 < top_k;
        const esimd::simd<uint32_t, 16> out_off(0u, 4u);
        esimd::scatter<int32_t, 16>(out_ids, out_off, sel_ids, out_mask);
        esimd::scatter<float, 16>(out_wts, out_off, sel_wts, out_mask);
        if (out_k_eff != nullptr) out_k_eff[0] = k_eff;
        if (slot_table_layer != nullptr && out_hot_slots != nullptr && out_hot_wts != nullptr) {
          int32_t hot_cnt = 0;
          for (int i = 0; i < k_eff; ++i) {
            const int32_t eid = static_cast<int32_t>(sel_ids[i]);
            if (eid >= 0) {
              const int32_t slot = static_cast<int32_t>(slot_table_layer[eid]);
              if (slot >= 0) {
                out_hot_slots[hot_cnt] = slot;
                out_hot_wts[hot_cnt] = static_cast<float>(sel_wts[i]);
                ++hot_cnt;
              }
            }
          }
          for (int i = hot_cnt; i < top_k; ++i) {
            out_hot_slots[i] = -1;
            out_hot_wts[i] = 0.0f;
          }
        }
      });
}

}  // namespace xedeek
