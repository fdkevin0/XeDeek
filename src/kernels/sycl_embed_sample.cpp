#include "kernels/sycl_embed_sample.hpp"

#include <cstdint>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

// ---------------------------------------------------------------------------
// Kernel 1: Embedding Lookup (reads directly from Pinned Host embed_tokens
//           so 1.56 GB of Qwen3-14B embeddings uses 0 GB VRAM!)
// ---------------------------------------------------------------------------
sycl::event launch_embed_lookup(sycl::queue& q, const sycl::half* embed_table_host_or_dev,
                                const int32_t* token_ids_dev, sycl::half* out_dev, int m,
                                int hidden) {
  constexpr size_t kLocal = 256;
  const size_t total = static_cast<size_t>(m) * hidden;
  const size_t global = ((total + kLocal - 1) / kLocal) * kLocal;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                          const size_t idx = item.get_global_linear_id();
                          if (idx >= total) return;
                          const int tok = static_cast<int>(idx / static_cast<size_t>(hidden));
                          const int col = static_cast<int>(idx % static_cast<size_t>(hidden));
                          const int32_t tid = token_ids_dev[tok];
                          out_dev[idx] =
                              embed_table_host_or_dev[static_cast<size_t>(tid) * hidden + col];
                        });
}

// ---------------------------------------------------------------------------
// Kernel 8a: Q8_0 (g128) ESIMD Single-Kernel SLM Split-K LM Head
//   Computes logits_f32[M, vocab] = X_f16[M, hidden] * W_q8[vocab, hidden]^T
//   (Writes FP32 logits directly so GPU Argmax/Top-P never loses precision.)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_q8_lm_head_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const sycl::half* scales,
                                         float* logits_out, int m, int vocab, int hidden) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = Q8G128Spec::kTileN;        // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;    // 128
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;  // 32
  constexpr int kWgTiles = (SPLIT_K <= 8) ? (32 / SPLIT_K) : 4;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 32 threads/WG
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = vocab / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int row_m = static_cast<int>(item.get_group(0));
        const int wg_n = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_n * kWgTiles + local_nt;

        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> total_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x_row = x + static_cast<size_t>(row_m) * hidden;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_row + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr =
                qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);

            esimd::simd<float, kTileN> grp_acc = 0.0f;

            // 8 chunks of 16 K-elements (64 u32 = 256B LSC block load per chunk).
            // Uses unit-stride sign-extending shift instead of strided select<16,4>.
            for (int chunk = 0; chunk < 8; ++chunk) {
              esimd::simd<float, 16> xf =
                  esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<int32_t, kTileN> p =
                    w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                esimd::simd<float, kTileN> w0 = (p << 24) >> 24;
                esimd::simd<float, kTileN> w1 = (p << 16) >> 24;
                esimd::simd<float, kTileN> w2 = (p << 8) >> 24;
                esimd::simd<float, kTileN> w3 = p >> 24;
                grp_acc += w0 * static_cast<float>(xf[sub * 4 + 0]);
                grp_acc += w1 * static_cast<float>(xf[sub * 4 + 1]);
                grp_acc += w2 * static_cast<float>(xf[sub * 4 + 2]);
                grp_acc += w3 * static_cast<float>(xf[sub * 4 + 3]);
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            total_acc += grp_acc * sf;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            esimd::block_store<float, kTileN>(
                logits_out + static_cast<size_t>(row_m) * vocab + nt * kTileN, total_acc);
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, total_acc);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(ks) *
                                                                         kTileN * sizeof(float));
            }
            esimd::block_store<float, kTileN>(
                logits_out + static_cast<size_t>(row_m) * vocab + nt * kTileN, sum);
          }
        }
      });
}

// Multi-row weight-reuse Q8_0 (g128) LM Head for Speculative Verify (M in 2..8).
// Loads the 790 MB lm_head weight matrix ONCE instead of M times (5x traffic win!).
template <int M_TILE, int SPLIT_K>
inline sycl::event launch_q8_lm_head_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const sycl::half* scales,
                                                float* logits_out, int vocab, int hidden) {
  static_assert(M_TILE >= 2 && M_TILE <= 8, "M_TILE must be in 2..8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "Verify Q8 LM head SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = Q8G128Spec::kTileN;        // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;    // 128
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;  // 32
  constexpr int kWgTiles = (SPLIT_K <= 4) ? (16 / SPLIT_K) : 4;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = vocab / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg * kWgTiles + local_nt;

        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> total_acc[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) total_acc[r] = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr =
                qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);

            esimd::simd<float, kTileN> grp_acc[M_TILE];
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) grp_acc[r] = 0.0f;

            // 8 chunks of 16 K-elements (256B weight load reused across all M_TILE rows!)
            // k_off = kg*128 + chunk*16 is always 32B-aligned for sycl::half.
            for (int chunk = 0; chunk < 8; ++chunk) {
              const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 16;
              esimd::simd<float, 16> xf[M_TILE];
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                xf[r] = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(r) * hidden + k_off, kActProps);
              }
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<int32_t, kTileN> p =
                    w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                esimd::simd<float, kTileN> w0 = (p << 24) >> 24;
                esimd::simd<float, kTileN> w1 = (p << 16) >> 24;
                esimd::simd<float, kTileN> w2 = (p << 8) >> 24;
                esimd::simd<float, kTileN> w3 = p >> 24;

#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  grp_acc[r] += w0 * static_cast<float>(xf[r][sub * 4 + 0]);
                  grp_acc[r] += w1 * static_cast<float>(xf[r][sub * 4 + 1]);
                  grp_acc[r] += w2 * static_cast<float>(xf[r][sub * 4 + 2]);
                  grp_acc[r] += w3 * static_cast<float>(xf[r][sub * 4 + 3]);
                }
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              total_acc[r] += grp_acc[r] * sf;
            }
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              esimd::block_store<float, kTileN>(
                  logits_out + static_cast<size_t>(r) * vocab + nt * kTileN, total_acc[r]);
            }
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_block_store<float, kTileN>(my_base + r * kRowBytes, total_acc[r]);
          }
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              esimd::simd<float, kTileN> sum = total_acc[r];
#pragma unroll
              for (int ks = 1; ks < SPLIT_K; ++ks) {
                sum += esimd::slm_block_load<float, kTileN>(
                    nt_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + r * kRowBytes);
              }
              esimd::block_store<float, kTileN>(
                  logits_out + static_cast<size_t>(r) * vocab + nt * kTileN, sum);
            }
          }
        }
      });
}

sycl::event launch_q8_lm_head(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                              const sycl::half* scales, float* logits_out, int m, int vocab,
                              int hidden) {
  if (m >= 2 && m <= 8) {
    if (hidden >= 4096) {
      switch (m) {
        case 2:
          return launch_q8_lm_head_verify_slm<2, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        case 3:
          return launch_q8_lm_head_verify_slm<3, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        case 4:
          return launch_q8_lm_head_verify_slm<4, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        case 5:
          return launch_q8_lm_head_verify_slm<5, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        case 6:
          return launch_q8_lm_head_verify_slm<6, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        case 7:
          return launch_q8_lm_head_verify_slm<7, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
        default:
          return launch_q8_lm_head_verify_slm<8, 4>(q, x, qweight, scales, logits_out, vocab,
                                                    hidden);
      }
    }
    switch (m) {
      case 2:
        return launch_q8_lm_head_verify_slm<2, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      case 3:
        return launch_q8_lm_head_verify_slm<3, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      case 4:
        return launch_q8_lm_head_verify_slm<4, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      case 5:
        return launch_q8_lm_head_verify_slm<5, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      case 6:
        return launch_q8_lm_head_verify_slm<6, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      case 7:
        return launch_q8_lm_head_verify_slm<7, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
      default:
        return launch_q8_lm_head_verify_slm<8, 2>(q, x, qweight, scales, logits_out, vocab, hidden);
    }
  }
  if (hidden >= 4096) {
    return launch_q8_lm_head_slm<4>(q, x, qweight, scales, logits_out, m, vocab, hidden);
  }
  return launch_q8_lm_head_slm<2>(q, x, qweight, scales, logits_out, m, vocab, hidden);
}

// ---------------------------------------------------------------------------
// Kernel 8a-2: Q8_0 (g128) ESIMD Split-K Linear -> FP16 (for DHC2 hc_down / hc_up)
//   Computes out_f16[M, N] = X_f16[M, K] * W_q8[N, K]^T in FP32, storing FP16.
//   Exact Q8G128Spec layout; 0 B GRF spill.
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_q8_g128_linear_f16_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* out, int m, int out_features,
                                                 int in_features, const sycl::half* bias = nullptr,
                                                 const sycl::half* residual_add = nullptr) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = Q8G128Spec::kTileN;        // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;    // 128
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;  // 32
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG (2x WG occupancy across 32 Xe-cores)
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = out_features / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int row_m = static_cast<int>(item.get_group(0));
        const int wg_n = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_n * kWgTiles + local_nt;

        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> total_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x_row = x + static_cast<size_t>(row_m) * in_features;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_row + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr =
                qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);

            esimd::simd<float, kTileN> grp_acc = 0.0f;
            for (int chunk = 0; chunk < 8; ++chunk) {
              esimd::simd<float, 16> xf =
                  esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<int32_t, kTileN> p =
                    w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                esimd::simd<float, kTileN> w0 = (p << 24) >> 24;
                esimd::simd<float, kTileN> w1 = (p << 16) >> 24;
                esimd::simd<float, kTileN> w2 = (p << 8) >> 24;
                esimd::simd<float, kTileN> w3 = p >> 24;
                grp_acc += w0 * static_cast<float>(xf[sub * 4 + 0]);
                grp_acc += w1 * static_cast<float>(xf[sub * 4 + 1]);
                grp_acc += w2 * static_cast<float>(xf[sub * 4 + 2]);
                grp_acc += w3 * static_cast<float>(xf[sub * 4 + 3]);
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            total_acc += grp_acc * sf;
          }
        }

        constexpr auto kStoreProps = xedeek::esimd_lsc::kAlign32;
        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            const size_t out_off = static_cast<size_t>(row_m) * out_features + nt * kTileN;
            if (bias != nullptr) {
              total_acc += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(bias + nt * kTileN, kActProps));
            }
            if (residual_add != nullptr) {
              total_acc += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                out + out_off, esimd::simd<sycl::half, kTileN>(total_acc), kStoreProps);
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, total_acc);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(ks) *
                                                                         kTileN * sizeof(float));
            }
            const size_t out_off = static_cast<size_t>(row_m) * out_features + nt * kTileN;
            if (bias != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(bias + nt * kTileN, kActProps));
            }
            if (residual_add != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                out + out_off, esimd::simd<sycl::half, kTileN>(sum), kStoreProps);
          }
        }
      });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_q8_g128_linear_f16_verify_slm(sycl::queue& q, const sycl::half* x,
                                                        const uint32_t* qweight,
                                                        const sycl::half* scales, sycl::half* out,
                                                        int out_features, int in_features,
                                                        const sycl::half* bias = nullptr,
                                                        const sycl::half* residual_add = nullptr) {
  static_assert(M_TILE >= 2 && M_TILE <= 8, "Q8 verify M_TILE must be 2..8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = Q8G128Spec::kTileN;        // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;    // 128
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;  // 32
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = out_features / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg * kWgTiles + local_nt;

        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> total_acc[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) total_acc[r] = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr =
                qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);

            esimd::simd<float, kTileN> grp_acc[M_TILE];
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) grp_acc[r] = 0.0f;

            for (int chunk = 0; chunk < 8; ++chunk) {
              const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 16;
              esimd::simd<float, 16> xf[M_TILE];
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                xf[r] = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(r) * in_features + k_off, kActProps);
              }
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<int32_t, kTileN> p =
                    w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                esimd::simd<float, kTileN> w0 = (p << 24) >> 24;
                esimd::simd<float, kTileN> w1 = (p << 16) >> 24;
                esimd::simd<float, kTileN> w2 = (p << 8) >> 24;
                esimd::simd<float, kTileN> w3 = p >> 24;

#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  grp_acc[r] += w0 * static_cast<float>(xf[r][sub * 4 + 0]);
                  grp_acc[r] += w1 * static_cast<float>(xf[r][sub * 4 + 1]);
                  grp_acc[r] += w2 * static_cast<float>(xf[r][sub * 4 + 2]);
                  grp_acc[r] += w3 * static_cast<float>(xf[r][sub * 4 + 3]);
                }
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              total_acc[r] += grp_acc[r] * sf;
            }
          }
        }

        constexpr auto kStoreProps = xedeek::esimd_lsc::kAlign32;
        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            esimd::simd<float, kTileN> b_vec = 0.0f;
            if (bias != nullptr) {
              b_vec = esimd::block_load<sycl::half, kTileN>(bias + nt * kTileN, kActProps);
            }
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const size_t out_off = static_cast<size_t>(r) * out_features + nt * kTileN;
              esimd::simd<float, kTileN> sum = total_acc[r] + b_vec;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, kTileN>(
                    esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kActProps));
              }
              esimd::block_store<sycl::half, kTileN>(
                  out + out_off, esimd::simd<sycl::half, kTileN>(sum), kStoreProps);
            }
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_block_store<float, kTileN>(my_base + r * kRowBytes, total_acc[r]);
          }
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> b_vec = 0.0f;
            if (bias != nullptr) {
              b_vec = esimd::block_load<sycl::half, kTileN>(bias + nt * kTileN, kActProps);
            }
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              esimd::simd<float, kTileN> sum = total_acc[r] + b_vec;
#pragma unroll
              for (int ks = 1; ks < SPLIT_K; ++ks) {
                sum += esimd::slm_block_load<float, kTileN>(
                    nt_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + r * kRowBytes);
              }
              const size_t out_off = static_cast<size_t>(r) * out_features + nt * kTileN;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, kTileN>(
                    esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kActProps));
              }
              esimd::block_store<sycl::half, kTileN>(
                  out + out_off, esimd::simd<sycl::half, kTileN>(sum), kStoreProps);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 8a-DPAS: XMX DPAS Double-Buffered SLM Q8_0_G128 Prefill GEMM (M > 8)
//   32 threads/WG (4 tm x 8 tn) compute BM=128 x BN=128 output tile with BK=32
//   double-buffered 32 KiB SLM (1 barrier/chunk, 8x B dequant reuse, optional
//   fused bias + in-place residual_add, 0 B GRF spill on acm-g10 & bmg-g21).
// ---------------------------------------------------------------------------
inline sycl::event launch_q8_g128_dpas_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* qweight,
                                                   const sycl::half* scales, sycl::half* out, int m,
                                                   int out_features, int in_features,
                                                   const sycl::half* bias = nullptr,
                                                   const sycl::half* residual_add = nullptr) {
  constexpr int kTileN = Q8G128Spec::kTileN;      // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;  // 128
  constexpr int kBM = 128;
  constexpr int kBNTiles = 8;                                                 // BN = 128
  constexpr int kGM = 8;                                                      // L2 swizzle strip
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);             // 8192
  constexpr uint32_t kBSlmBytes = kBNTiles * 16u * 32u * sizeof(sycl::half);  // 8192
  constexpr uint32_t kStageBytes = kASlmBytes + kBSlmBytes;                   // 16384
  constexpr uint32_t kSlmBytes = 2u * kStageBytes;                            // 32768

  const int num_n_tiles = out_features / kTileN;
  const int num_k_groups = in_features / kGroup;
  const int total_chunks = num_k_groups * 4;
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_n_tiles + kBNTiles - 1) / kBNTiles;
  const int total_wgs = num_m_wgs * num_n_wgs;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 32u), sycl::range<1>(32)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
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

        const int tm = lid >> 3;      // 0..3 (32 rows/thread)
        const int tn = lid & 7;       // 0..7 (16 cols/thread)
        const int u_nt = lid >> 2;    // 0..7
        const int u_sub = lid & 3;    // 0..3 (each loads 2 subs = 8 K x 16 N = 32 u32)
        const int u_ks = u_sub >> 1;  // 0..1
        const int u_hd = u_sub & 1;   // 0..1

        const int m_wg_base = wg_m * kBM;
        const int nt_wg_base = wg_n * kBNTiles;
        const int my_nt = nt_wg_base + tn;
        const int unpack_nt = nt_wg_base + u_nt;
        const int safe_u_nt = (unpack_nt < num_n_tiles) ? unpack_nt : (num_n_tiles - 1);
        const int a_row0 = m_wg_base + lid * 4;
        const uint32_t r0_off =
            static_cast<uint32_t>(((a_row0 + 0 < m) ? (a_row0 + 0) : (m - 1)) * in_features);
        const uint32_t r1_off =
            static_cast<uint32_t>(((a_row0 + 1 < m) ? (a_row0 + 1) : (m - 1)) * in_features);
        const uint32_t r2_off =
            static_cast<uint32_t>(((a_row0 + 2 < m) ? (a_row0 + 2) : (m - 1)) * in_features);
        const uint32_t r3_off =
            static_cast<uint32_t>(((a_row0 + 3 < m) ? (a_row0 + 3) : (m - 1)) * in_features);

        esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f;
        esimd::simd<float, 64> c1_0 = 0.0f, c1_1 = 0.0f;
        esimd::simd<float, 64> c2_0 = 0.0f, c2_1 = 0.0f;
        esimd::simd<float, 64> c3_0 = 0.0f, c3_1 = 0.0f;

        const size_t u_w_base = static_cast<size_t>(safe_u_nt) * num_k_groups * 512u + u_sub * 32u;
        const size_t u_s_base = static_cast<size_t>(safe_u_nt) * num_k_groups * kTileN;
        const uint32_t u_b0_rel =
            kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 0) * 256 + u_hd * 128);
        const uint32_t u_b1_rel =
            kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 1) * 256 + u_hd * 128);
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

        auto store_stage_slm = [&](uint32_t stage_off, esimd::simd<sycl::half, 32>& xr0,
                                   esimd::simd<sycl::half, 32>& xr1,
                                   esimd::simd<sycl::half, 32>& xr2,
                                   esimd::simd<sycl::half, 32>& xr3, esimd::simd<uint32_t, 32> p32,
                                   const esimd::simd<sycl::half, 16>& sc_h) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 32> b0_h, b1_h;
          unpack_q8_ksub_scaled_vnni(p32, sc_h, b0_h, b1_h);
          esimd::slm_block_store<uint32_t, 32>(stage_off + u_b0_rel, b0_h);
          esimd::slm_block_store<uint32_t, 32>(stage_off + u_b1_rel, b1_h);

          esimd::simd<sycl::half, 64> a_ks0;
          esimd::simd<sycl::half, 64> a_ks1;
          a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
          a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
          a_ks0.select<16, 1>(32) = xr2.select<16, 1>(0);
          a_ks0.select<16, 1>(48) = xr3.select<16, 1>(0);
          a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
          a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
          a_ks1.select<16, 1>(32) = xr2.select<16, 1>(16);
          a_ks1.select<16, 1>(48) = xr3.select<16, 1>(16);
          esimd::slm_block_store<sycl::half, 64>(stage_off + a_slm_rel, a_ks0);
          esimd::slm_block_store<sycl::half, 64>(stage_off + 4096u + a_slm_rel, a_ks1);
        };

        auto compute_stage_dpas = [&](uint32_t stage_off) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const uint32_t b_base =
                stage_off + kASlmBytes + static_cast<uint32_t>((tn * 2 + ks) * 512);
            esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(b_base);
            esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(b_base + 256u);

            const uint32_t a_base = stage_off + static_cast<uint32_t>(ks * 128 + tm * 32) * 32u;
            esimd::simd<sycl::half, 128> A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 0u);
            esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 256u);

            c0_0 = xmx::dpas<8, 8, float>(c0_0, B0, A0);
            c0_1 = xmx::dpas<8, 8, float>(c0_1, B1, A0);

            A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 512u);
            c1_0 = xmx::dpas<8, 8, float>(c1_0, B0, A1);
            c1_1 = xmx::dpas<8, 8, float>(c1_1, B1, A1);

            A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 768u);
            c2_0 = xmx::dpas<8, 8, float>(c2_0, B0, A0);
            c2_1 = xmx::dpas<8, 8, float>(c2_1, B1, A0);

            c3_0 = xmx::dpas<8, 8, float>(c3_0, B0, A1);
            c3_1 = xmx::dpas<8, 8, float>(c3_1, B1, A1);
          }
        };

        // Prologue: load chunk 0 into SLM stage 0
        {
          esimd::simd<sycl::half, 16> s0 =
              esimd::block_load<sycl::half, 16>(scales + u_s_base, kActProps);
          esimd::simd<uint32_t, 32> p0 =
              esimd::block_load<uint32_t, 32>(qweight + u_w_base, kWeightProps);
          esimd::simd<sycl::half, 32> xr0 =
              esimd::block_load<sycl::half, 32>(x + r0_off, kActProps);
          esimd::simd<sycl::half, 32> xr1 =
              esimd::block_load<sycl::half, 32>(x + r1_off, kActProps);
          esimd::simd<sycl::half, 32> xr2 =
              esimd::block_load<sycl::half, 32>(x + r2_off, kActProps);
          esimd::simd<sycl::half, 32> xr3 =
              esimd::block_load<sycl::half, 32>(x + r3_off, kActProps);
          store_stage_slm(0u, xr0, xr1, xr2, xr3, p0, s0);
        }
        esimd::barrier();

#pragma nounroll
        for (int step = 0; step < total_chunks - 1; ++step) {
          const uint32_t nxt_step = static_cast<uint32_t>(step + 1);
          const uint32_t k_off = nxt_step * 32u;

          esimd::simd<uint32_t, 32> nxt_p32 = esimd::block_load<uint32_t, 32>(
              qweight + u_w_base + static_cast<size_t>(nxt_step) * 128u, kWeightProps);
          esimd::simd<sycl::half, 16> nxt_scale = esimd::block_load<sycl::half, 16>(
              scales + u_s_base + static_cast<size_t>(nxt_step >> 2) * kTileN, kActProps);
          esimd::simd<sycl::half, 32> xr0 =
              esimd::block_load<sycl::half, 32>(x + (r0_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr1 =
              esimd::block_load<sycl::half, 32>(x + (r1_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr2 =
              esimd::block_load<sycl::half, 32>(x + (r2_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr3 =
              esimd::block_load<sycl::half, 32>(x + (r3_off + k_off), kActProps);

          const uint32_t cur_stage_off = static_cast<uint32_t>(step & 1) * kStageBytes;
          const uint32_t nxt_stage_off = (nxt_step & 1u) * kStageBytes;

          compute_stage_dpas(cur_stage_off);
          store_stage_slm(nxt_stage_off, xr0, xr1, xr2, xr3, nxt_p32, nxt_scale);
          esimd::barrier();
        }

        // Epilogue: final chunk DPAS
        compute_stage_dpas(static_cast<uint32_t>((total_chunks - 1) & 1) * kStageBytes);

        if (my_nt < num_n_tiles) {
          esimd::simd<float, 16> b_vec = 0.0f;
          if (bias != nullptr) {
            b_vec = esimd::block_load<sycl::half, 16>(bias + my_nt * kTileN, kActProps);
          }
          const int row_base = m_wg_base + tm * 32;
          auto store_block = [&](int off_r, esimd::simd<float, 64>& a0,
                                 esimd::simd<float, 64>& a1) SYCL_ESIMD_FUNCTION {
            const int r0 = row_base + off_r;
            if (r0 >= m) return;
            const int valid = ((m - r0) < 8) ? (m - r0) : 8;
            for (int r = 0; r < valid; ++r) {
              esimd::simd<float, 16> sum;
              sum.select<8, 1>(0) = a0.select<8, 1>(r * 8);
              sum.select<8, 1>(8) = a1.select<8, 1>(r * 8);
              sum += b_vec;
              const size_t out_off = static_cast<size_t>(r0 + r) * out_features + my_nt * kTileN;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, 16>(
                    esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
              }
              esimd::block_store<sycl::half, 16>(out + out_off, esimd::simd<sycl::half, 16>(sum),
                                                 kStoreStreamingProps);
            }
          };
          store_block(0, c0_0, c0_1);
          store_block(8, c1_0, c1_1);
          store_block(16, c2_0, c2_1);
          store_block(24, c3_0, c3_1);
        }
      });
}

sycl::event launch_q8_g128_linear_f16(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                      const sycl::half* scales, sycl::half* out, int m,
                                      int out_features, int in_features, const sycl::half* bias,
                                      const sycl::half* residual_add) {
  if (m > 8) {
    return launch_q8_g128_dpas_prefill_slm(q, x, qweight, scales, out, m, out_features, in_features,
                                           bias, residual_add);
  }
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  if (m >= 2 && m <= 8) {
    if (num_k_groups >= 16) {
      switch (m) {
        case 2:
          return launch_q8_g128_linear_f16_verify_slm<2, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 3:
          return launch_q8_g128_linear_f16_verify_slm<3, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 4:
          return launch_q8_g128_linear_f16_verify_slm<4, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 5:
          return launch_q8_g128_linear_f16_verify_slm<5, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 6:
          return launch_q8_g128_linear_f16_verify_slm<6, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 7:
          return launch_q8_g128_linear_f16_verify_slm<7, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        default:
          return launch_q8_g128_linear_f16_verify_slm<8, 8>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
      }
    }
    if (num_k_groups >= 8) {
      switch (m) {
        case 2:
          return launch_q8_g128_linear_f16_verify_slm<2, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 3:
          return launch_q8_g128_linear_f16_verify_slm<3, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 4:
          return launch_q8_g128_linear_f16_verify_slm<4, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 5:
          return launch_q8_g128_linear_f16_verify_slm<5, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 6:
          return launch_q8_g128_linear_f16_verify_slm<6, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 7:
          return launch_q8_g128_linear_f16_verify_slm<7, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        default:
          return launch_q8_g128_linear_f16_verify_slm<8, 4>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
      }
    }
    if (num_k_groups >= 2) {
      switch (m) {
        case 2:
          return launch_q8_g128_linear_f16_verify_slm<2, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 3:
          return launch_q8_g128_linear_f16_verify_slm<3, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 4:
          return launch_q8_g128_linear_f16_verify_slm<4, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 5:
          return launch_q8_g128_linear_f16_verify_slm<5, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 6:
          return launch_q8_g128_linear_f16_verify_slm<6, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        case 7:
          return launch_q8_g128_linear_f16_verify_slm<7, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
        default:
          return launch_q8_g128_linear_f16_verify_slm<8, 2>(
              q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
      }
    }
    switch (m) {
      case 2:
        return launch_q8_g128_linear_f16_verify_slm<2, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      case 3:
        return launch_q8_g128_linear_f16_verify_slm<3, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      case 4:
        return launch_q8_g128_linear_f16_verify_slm<4, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      case 5:
        return launch_q8_g128_linear_f16_verify_slm<5, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      case 6:
        return launch_q8_g128_linear_f16_verify_slm<6, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      case 7:
        return launch_q8_g128_linear_f16_verify_slm<7, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
      default:
        return launch_q8_g128_linear_f16_verify_slm<8, 1>(q, x, qweight, scales, out, out_features,
                                                          in_features, bias, residual_add);
    }
  }
  if (num_k_groups >= 16) {
    return launch_q8_g128_linear_f16_slm<8>(q, x, qweight, scales, out, m, out_features,
                                            in_features, bias, residual_add);
  }
  if (num_k_groups >= 8) {
    return launch_q8_g128_linear_f16_slm<4>(q, x, qweight, scales, out, m, out_features,
                                            in_features, bias, residual_add);
  }
  if (num_k_groups >= 2) {
    return launch_q8_g128_linear_f16_slm<2>(q, x, qweight, scales, out, m, out_features,
                                            in_features, bias, residual_add);
  }
  return launch_q8_g128_linear_f16_slm<1>(q, x, qweight, scales, out, m, out_features, in_features,
                                          bias, residual_add);
}

// ---------------------------------------------------------------------------
// Kernel 8a-3: Fused Q8_0 (g128) Gate + Up + SiLU*Mul -> FP16
//   out[m, inter] = silu(x[m, K] * W_gate^T) * (x[m, K] * W_up^T)
//   Reads x once, eliminates up-projection & silu_mul launches and intermediate
//   VRAM traffic. 16 threads/WG for full 32 Xe-core occupancy; 0 B GRF spill.
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_q8_g128_gate_up_silu_f16_slm(sycl::queue& q, const sycl::half* x,
                                                       const uint32_t* gate_qw,
                                                       const sycl::half* gate_sc,
                                                       const uint32_t* up_qw,
                                                       const sycl::half* up_sc, sycl::half* out,
                                                       int m, int inter_features, int in_features) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = Q8G128Spec::kTileN;        // 16
  constexpr int kGroup = Q8G128Spec::kGroupSize;    // 128
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;  // 32
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kHalfSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));
  constexpr uint32_t kSlmBytes = (SPLIT_K > 1) ? (2u * kHalfSlmBytes) : 0u;

  const int num_n_tiles = inter_features / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int row_m = static_cast<int>(item.get_group(0));
        const int wg_n = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_n * kWgTiles + local_nt;

        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x_row = x + static_cast<size_t>(row_m) * in_features;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_row + static_cast<size_t>(kg) * kGroup;
            const size_t kg_w_off = tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);
            const uint32_t* gw_ptr = gate_qw + kg_w_off;
            const uint32_t* uw_ptr = up_qw + kg_w_off;

            esimd::simd<float, kTileN> g_grp = 0.0f;
            esimd::simd<float, kTileN> u_grp = 0.0f;
            for (int chunk = 0; chunk < 8; ++chunk) {
              esimd::simd<float, 16> xf =
                  esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
              esimd::simd<uint32_t, 64> g64 =
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
              esimd::simd<uint32_t, 64> u64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                const float x0 = static_cast<float>(xf[sub * 4 + 0]);
                const float x1 = static_cast<float>(xf[sub * 4 + 1]);
                const float x2 = static_cast<float>(xf[sub * 4 + 2]);
                const float x3 = static_cast<float>(xf[sub * 4 + 3]);

                esimd::simd<int32_t, kTileN> gp =
                    g64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                g_grp += esimd::simd<float, kTileN>((gp << 24) >> 24) * x0;
                g_grp += esimd::simd<float, kTileN>((gp << 16) >> 24) * x1;
                g_grp += esimd::simd<float, kTileN>((gp << 8) >> 24) * x2;
                g_grp += esimd::simd<float, kTileN>(gp >> 24) * x3;

                esimd::simd<int32_t, kTileN> up =
                    u64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
                u_grp += esimd::simd<float, kTileN>((up << 24) >> 24) * x0;
                u_grp += esimd::simd<float, kTileN>((up << 16) >> 24) * x1;
                u_grp += esimd::simd<float, kTileN>((up << 8) >> 24) * x2;
                u_grp += esimd::simd<float, kTileN>(up >> 24) * x3;
              }
            }

            const size_t s_off = tile_s_base + static_cast<size_t>(kg) * kTileN;
            const esimd::simd<float, kTileN> g_sf =
                esimd::block_load<sycl::half, kTileN>(gate_sc + s_off, kScaleProps);
            const esimd::simd<float, kTileN> u_sf =
                esimd::block_load<sycl::half, kTileN>(up_sc + s_off, kScaleProps);
            gate_acc += g_grp * g_sf;
            up_acc += u_grp * u_sf;
          }
        }

        constexpr auto kStoreProps = xedeek::esimd_lsc::kAlign32;
        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            const esimd::simd<float, kTileN> y =
                (gate_acc / (1.0f + esimd::exp(-gate_acc))) * up_acc;
            const size_t out_off = static_cast<size_t>(row_m) * inter_features + nt * kTileN;
            esimd::block_store<sycl::half, kTileN>(out + out_off,
                                                   esimd::simd<sycl::half, kTileN>(y), kStoreProps);
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(kHalfSlmBytes + my_off, up_acc);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              const uint32_t off = base_off + static_cast<uint32_t>(ks) * kTileN * sizeof(float);
              g_sum += esimd::slm_block_load<float, kTileN>(off);
              u_sum += esimd::slm_block_load<float, kTileN>(kHalfSlmBytes + off);
            }
            const esimd::simd<float, kTileN> y = (g_sum / (1.0f + esimd::exp(-g_sum))) * u_sum;
            const size_t out_off = static_cast<size_t>(row_m) * inter_features + nt * kTileN;
            esimd::block_store<sycl::half, kTileN>(out + out_off,
                                                   esimd::simd<sycl::half, kTileN>(y), kStoreProps);
          }
        }
      });
}

sycl::event launch_q8_g128_gate_up_silu_f16(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* gate_qw, const sycl::half* gate_sc,
                                            const uint32_t* up_qw, const sycl::half* up_sc,
                                            sycl::half* out, int m, int inter_features,
                                            int in_features) {
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  if (num_k_groups >= 16) {
    return launch_q8_g128_gate_up_silu_f16_slm<8>(q, x, gate_qw, gate_sc, up_qw, up_sc, out, m,
                                                  inter_features, in_features);
  }
  if (num_k_groups >= 8) {
    return launch_q8_g128_gate_up_silu_f16_slm<4>(q, x, gate_qw, gate_sc, up_qw, up_sc, out, m,
                                                  inter_features, in_features);
  }
  if (num_k_groups >= 2) {
    return launch_q8_g128_gate_up_silu_f16_slm<2>(q, x, gate_qw, gate_sc, up_qw, up_sc, out, m,
                                                  inter_features, in_features);
  }
  return launch_q8_g128_gate_up_silu_f16_slm<1>(q, x, gate_qw, gate_sc, up_qw, up_sc, out, m,
                                                inter_features, in_features);
}

// ---------------------------------------------------------------------------
// Kernel 8b-FP16: Direct FP16 Greedy Argmax (ESIMD 0 GRF spill)
//   Directly reduces [m, vocab] FP16 logits without f16_to_f32 widening,
//   preserving exact monotonic + smallest-index tie-break parity with FP32 argmax.
// ---------------------------------------------------------------------------
sycl::event launch_gpu_argmax_f16(sycl::queue& q, const sycl::half* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab) {
  if (m <= 0 || vocab <= 0 || logits == nullptr || out_token_ids == nullptr) {
    return sycl::event{};
  }

  const bool aligned_64 =
      (vocab >= 64) && ((vocab % 64) == 0) && ((reinterpret_cast<uintptr_t>(logits) % 64u) == 0u);

  if (!aligned_64) {
    throw std::invalid_argument(
        "launch_gpu_argmax_f16 requires vocab>=64, vocab%64==0, 64B logits");
  }
  {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    // Two-stage multi-WG ESIMD path when scratch is provided and vocab is large:
    // spreads even M=1 across all 32 Xe-cores with 128B LSC loads, followed by a
    // single 1-WG ESIMD finalize over [m, 32].
    if (scratch_vals != nullptr && scratch_idxs != nullptr && vocab >= 32768 && m <= 16) {
      constexpr int kBlocks = 32;
      constexpr int kThreads = 16;
      constexpr uint32_t kSlmValsOff = 0u;
      constexpr uint32_t kSlmIdxsOff = kThreads * sizeof(float);
      constexpr uint32_t kSlmBytes = kSlmIdxsOff + kThreads * sizeof(int32_t);

      q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kBlocks * kThreads),
                                       sycl::range<2>(1, kThreads)),
                     [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                       esimd::slm_init<kSlmBytes>();
                       const int row = static_cast<int>(item.get_group(0));
                       const int blk = static_cast<int>(item.get_group(1));
                       const int lid = static_cast<int>(item.get_local_id(1));
                       const sycl::half* row_ptr = logits + static_cast<size_t>(row) * vocab;

                       constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;

                       const esimd::simd<int32_t, 64> lanes64(0, 1);
                       esimd::simd<float, 64> best_vec = kNegInf;
                       esimd::simd<int32_t, 64> best_idx = vocab;

                       const int total_vec64 = vocab / 64;
                       const int stride_vec64 = kBlocks * kThreads;
                       for (int vidx = blk * kThreads + lid; vidx < total_vec64;
                            vidx += stride_vec64) {
                         const int base_id = vidx * 64;
                         const esimd::simd<float, 64> v =
                             esimd::block_load<sycl::half, 64>(row_ptr + base_id, kLoadProps);
                         const esimd::simd_mask<64> better = (v > best_vec);
                         best_vec.merge(v, better);
                         best_idx.merge(lanes64 + base_id, better);
                       }

                       const float my_max = esimd::hmax<float>(best_vec);
                       esimd::simd<int32_t, 64> cand_i = vocab;
                       cand_i.merge(best_idx, best_vec == my_max);
                       const int32_t my_idx = esimd::hmin<int32_t>(cand_i);

                       esimd::slm_scalar_store<float>(
                           kSlmValsOff + static_cast<uint32_t>(lid) * sizeof(float), my_max);
                       esimd::slm_scalar_store<int32_t>(
                           kSlmIdxsOff + static_cast<uint32_t>(lid) * sizeof(int32_t), my_idx);
                       esimd::barrier();

                       if (lid == 0) {
                         const auto all_v = esimd::slm_block_load<float, kThreads>(kSlmValsOff);
                         const auto all_i = esimd::slm_block_load<int32_t, kThreads>(kSlmIdxsOff);
                         const float win_v = esimd::hmax<float>(all_v);
                         esimd::simd<int32_t, kThreads> win_cands = vocab;
                         win_cands.merge(all_i, all_v == win_v);
                         const size_t off = static_cast<size_t>(row) * kBlocks + blk;
                         scratch_vals[off] = win_v;
                         scratch_idxs[off] = esimd::hmin<int32_t>(win_cands);
                       }
                     });

      return q.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
          [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int row = static_cast<int>(item.get_local_id(0));
            if (row >= m) return;
            const size_t off = static_cast<size_t>(row) * kBlocks;
            const auto all_v = esimd::block_load<float, kBlocks>(scratch_vals + off);
            const auto all_i = esimd::block_load<int32_t, kBlocks>(scratch_idxs + off);
            const float win_v = esimd::hmax<float>(all_v);
            esimd::simd<int32_t, kBlocks> win_cands = vocab;
            win_cands.merge(all_i, all_v == win_v);
            int32_t raw_id = esimd::hmin<int32_t>(win_cands);
            if (raw_id >= vocab) raw_id = 0;
            out_token_ids[row] = (draft_vocab_map != nullptr)
                                     ? static_cast<int32_t>(draft_vocab_map[raw_id])
                                     : raw_id;
          });
    }

    // Single-launch ESIMD path (1 WG of 64 ESIMD threads per row, zero scratch!):
    constexpr int kThreads = 64;
    constexpr uint32_t kSlmValsOff = 0u;
    constexpr uint32_t kSlmIdxsOff = kThreads * sizeof(float);
    constexpr uint32_t kSlmBytes = kSlmIdxsOff + kThreads * sizeof(int32_t);

    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreads),
                          sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int row = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(1));
          const sycl::half* row_ptr = logits + static_cast<size_t>(row) * vocab;

          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;

          const esimd::simd<int32_t, 64> lanes64(0, 1);
          esimd::simd<float, 64> best_vec = kNegInf;
          esimd::simd<int32_t, 64> best_idx = vocab;

          const int total_vec64 = vocab / 64;
          for (int vidx = lid; vidx < total_vec64; vidx += kThreads) {
            const int base_id = vidx * 64;
            const esimd::simd<float, 64> v =
                esimd::block_load<sycl::half, 64>(row_ptr + base_id, kLoadProps);
            const esimd::simd_mask<64> better = (v > best_vec);
            best_vec.merge(v, better);
            best_idx.merge(lanes64 + base_id, better);
          }

          const float my_max = esimd::hmax<float>(best_vec);
          esimd::simd<int32_t, 64> cand_i = vocab;
          cand_i.merge(best_idx, best_vec == my_max);
          const int32_t my_idx = esimd::hmin<int32_t>(cand_i);

          esimd::slm_scalar_store<float>(kSlmValsOff + static_cast<uint32_t>(lid) * sizeof(float),
                                         my_max);
          esimd::slm_scalar_store<int32_t>(
              kSlmIdxsOff + static_cast<uint32_t>(lid) * sizeof(int32_t), my_idx);
          esimd::barrier();

          if (lid == 0) {
            const auto all_v = esimd::slm_block_load<float, kThreads>(kSlmValsOff);
            const auto all_i = esimd::slm_block_load<int32_t, kThreads>(kSlmIdxsOff);
            const float win_v = esimd::hmax<float>(all_v);
            esimd::simd<int32_t, kThreads> win_cands = vocab;
            win_cands.merge(all_i, all_v == win_v);
            int32_t raw_id = esimd::hmin<int32_t>(win_cands);
            if (raw_id >= vocab) raw_id = 0;
            out_token_ids[row] = (draft_vocab_map != nullptr)
                                     ? static_cast<int32_t>(draft_vocab_map[raw_id])
                                     : raw_id;
          }
        });
  }
}

// ---------------------------------------------------------------------------
// Device-side graph control & FP16->FP32 conversion helpers
// ---------------------------------------------------------------------------
sycl::event launch_f16_to_f32(sycl::queue& q, const sycl::half* src, float* dst, size_t n_elems) {
  if ((n_elems % 8u) == 0u) {
    const size_t n_vec = n_elems / 8u;
    constexpr size_t kLocal = 256u;
    const size_t global = ((n_vec + kLocal - 1u) / kLocal) * kLocal;
    const auto* src_v = reinterpret_cast<const sycl::vec<sycl::half, 8>*>(src);
    auto* dst_v = reinterpret_cast<sycl::vec<float, 8>*>(dst);
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                          [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                            const size_t i = item.get_global_linear_id();
                            if (i < n_vec) {
                              dst_v[i] = src_v[i].convert<float>();
                            }
                          });
  }
  return q.parallel_for(sycl::range<1>(n_elems),
                        [=](sycl::id<1> i) { dst[i] = static_cast<float>(src[i]); });
}

}  // namespace xedeek::kernels
