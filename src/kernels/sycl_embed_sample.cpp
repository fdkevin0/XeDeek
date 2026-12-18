#include "kernels/sycl_embed_sample.hpp"

#include <cstdint>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

ESIMD_INLINE void q8_sub_accum16(esimd::simd<uint32_t, 16> raw, float x0, float x1, float x2,
                                 float x3, esimd::simd<float, 16>& grp_acc) {
  esimd::simd<int32_t, 16> p = raw.bit_cast_view<int32_t>();
  grp_acc += esimd::simd<float, 16>((p << 24) >> 24) * x0;
  grp_acc += esimd::simd<float, 16>((p << 16) >> 24) * x1;
  grp_acc += esimd::simd<float, 16>((p << 8) >> 24) * x2;
  grp_acc += esimd::simd<float, 16>(p >> 24) * x3;
}

template <int SPLIT_K, int kWgTiles>
ESIMD_INLINE bool q8_g128_slm_m1_accum(sycl::nd_item<2> item, int kg_per_split, int num_k_groups,
                                       int num_n_tiles, const sycl::half* x, int in_features,
                                       const uint32_t* qweight, const sycl::half* scales,
                                       int& row_m_out, int& nt_out,
                                       esimd::simd<float, 16>& sum_out) {
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
  }

  const int row_m = static_cast<int>(item.get_group(0));
  const int wg_n = static_cast<int>(item.get_group(1));
  const int lid = static_cast<int>(item.get_local_id(1));
  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_n * kWgTiles + local_nt;
  row_m_out = row_m;
  nt_out = nt;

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
      const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);
      esimd::simd<float, kTileN> grp_acc = 0.0f;
      for (int chunk = 0; chunk < 8; ++chunk) {
        esimd::simd<float, 16> xf =
            esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
        auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          q8_sub_accum16(w64.select<16, 1>(sub * 16), static_cast<float>(xf[sub * 4 + 0]),
                         static_cast<float>(xf[sub * 4 + 1]), static_cast<float>(xf[sub * 4 + 2]),
                         static_cast<float>(xf[sub * 4 + 3]), grp_acc);
        }
      }
      total_acc +=
          grp_acc * esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                        scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps));
    }
  }
  if constexpr (SPLIT_K > 1) {
    esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * 64u, total_acc);
    esimd::barrier();
    if (s != 0 || nt >= num_n_tiles) return false;
    const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * 64u;
#pragma unroll
    for (int ks = 1; ks < SPLIT_K; ++ks) {
      total_acc += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(ks) * 64u);
    }
    sum_out = total_acc;
    return true;
  }
  if (nt >= num_n_tiles) return false;
  sum_out = total_acc;
  return true;
}

template <int M_TILE, int SPLIT_K>
ESIMD_INLINE bool q8_g128_slm_verify_accum(sycl::nd_item<1> item, int kg_per_split,
                                           int num_k_groups, int num_n_tiles,
                                           const uint32_t* qweight, const sycl::half* x,
                                           int in_features, const sycl::half* scales, int& nt_out,
                                           esimd::simd<float, 16> (&total_acc)[M_TILE]) {
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kLocal) * kThreadSlmBytes>();
  }

  const int wg = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg * kWgTiles + local_nt;
  nt_out = nt;

  const int kg_begin = s * kg_per_split;
  int kg_end = kg_begin + kg_per_split;
  if (kg_end > num_k_groups) kg_end = num_k_groups;

#pragma unroll
  for (int r = 0; r < M_TILE; ++r) total_acc[r] = 0.0f;

  if (nt < num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);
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
        auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          esimd::simd<int32_t, kTileN> p =
              w64.select<kTileN, 1>(sub * kTileN).bit_cast_view<int32_t>();
          const esimd::simd<float, kTileN> w0 = (p << 24) >> 24, w1 = (p << 16) >> 24;
          const esimd::simd<float, kTileN> w2 = (p << 8) >> 24, w3 = p >> 24;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            grp_acc[r] += w0 * static_cast<float>(xf[r][sub * 4 + 0]) +
                          w1 * static_cast<float>(xf[r][sub * 4 + 1]) +
                          w2 * static_cast<float>(xf[r][sub * 4 + 2]) +
                          w3 * static_cast<float>(xf[r][sub * 4 + 3]);
          }
        }
      }
      const esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
          scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) total_acc[r] += grp_acc[r] * sf;
    }
  }
  if constexpr (SPLIT_K > 1) {
    const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::slm_block_store<float, kTileN>(my_base + r * kRowBytes, total_acc[r]);
    }
    esimd::barrier();
    if (s != 0 || nt >= num_n_tiles) return false;
    const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
#pragma unroll
      for (int ks = 1; ks < SPLIT_K; ++ks) {
        total_acc[r] += esimd::slm_block_load<float, kTileN>(
            nt_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + r * kRowBytes);
      }
    }
    return true;
  }
  return (nt < num_n_tiles);
}

template <int N>
ESIMD_INLINE void argmax_reduce_lanes(const esimd::simd<float, N>& vals,
                                      const esimd::simd<int32_t, N>& idxs, int vocab, float& win_v,
                                      int32_t& win_i) {
  win_v = esimd::hmax<float>(vals);
  esimd::simd<int32_t, N> cands = vocab;
  cands.merge(idxs, vals == win_v);
  win_i = esimd::hmin<int32_t>(cands);
}

template <typename LogitT, int kThreads, int kBlocks>
ESIMD_INLINE bool argmax_wg_reduce(sycl::nd_item<2> item, const LogitT* logits, int vocab,
                                   int& row_out, int& blk_out, float& win_v_out,
                                   int32_t& win_i_out) {
  constexpr uint32_t kSlmIdxsOff = kThreads * sizeof(float);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  esimd::slm_init<kSlmIdxsOff + kThreads * sizeof(int32_t)>();

  const int row = static_cast<int>(item.get_group(0));
  const int blk = (kBlocks > 1) ? static_cast<int>(item.get_group(1)) : 0;
  const int lid = static_cast<int>(item.get_local_id(1));
  const LogitT* row_ptr = logits + static_cast<size_t>(row) * vocab;
  row_out = row;
  blk_out = blk;

  const esimd::simd<int32_t, 64> lanes64(0, 1);
  esimd::simd<float, 64> best_vec = kNegInf;
  esimd::simd<int32_t, 64> best_idx = vocab;
  const int total_vec64 = vocab / 64;
  for (int vidx = blk * kThreads + lid; vidx < total_vec64; vidx += kBlocks * kThreads) {
    const int base_id = vidx * 64;
    esimd::simd<float, 64> v;
    if constexpr (std::is_same_v<LogitT, sycl::half>) {
      v = esimd::block_load<sycl::half, 64>(row_ptr + base_id, xedeek::esimd_lsc::kLoadStream64);
    } else {
      v.select<32, 1>(0) =
          esimd::block_load<float, 32>(row_ptr + base_id, xedeek::esimd_lsc::kLoadStream64);
      v.select<32, 1>(32) =
          esimd::block_load<float, 32>(row_ptr + base_id + 32, xedeek::esimd_lsc::kLoadStream64);
    }
    const esimd::simd_mask<64> better = (v > best_vec);
    best_vec.merge(v, better);
    best_idx.merge(lanes64 + base_id, better);
  }
  float my_max = kNegInf;
  int32_t my_idx = vocab;
  argmax_reduce_lanes<64>(best_vec, best_idx, vocab, my_max, my_idx);
  if constexpr (!std::is_same_v<LogitT, sycl::half>) {
    if (blk == 0 && lid == 0) {
      for (int id = total_vec64 * 64; id < vocab; ++id) {
        const float val = row_ptr[id];
        if (val > my_max || (val == my_max && id < my_idx)) {
          my_max = val;
          my_idx = id;
        }
      }
    }
  }
  esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * sizeof(float), my_max);
  esimd::slm_scalar_store<int32_t>(kSlmIdxsOff + static_cast<uint32_t>(lid) * sizeof(int32_t),
                                   my_idx);
  esimd::barrier();
  if (lid == 0) {
    argmax_reduce_lanes<kThreads>(esimd::slm_block_load<float, kThreads>(0u),
                                  esimd::slm_block_load<int32_t, kThreads>(kSlmIdxsOff), vocab,
                                  win_v_out, win_i_out);
    return true;
  }
  return false;
}

template <int... Vals, typename Fn>
inline sycl::event dispatch_m(int val, Fn&& fn) {
  sycl::event ev;
  bool matched = false;
  (void)((!matched && val == Vals ? (ev = fn(std::integral_constant<int, Vals>{}), matched = true)
                                  : false) ||
         ...);
  if (!matched) {
    constexpr int kLast = (Vals, ...);
    ev = fn(std::integral_constant<int, kLast>{});
  }
  return ev;
}

}  // namespace

sycl::event launch_embed_lookup(sycl::queue& q, const sycl::half* embed_table_host_or_dev,
                                const int32_t* token_ids_dev, sycl::half* out_dev, int m,
                                int hidden) {
  constexpr size_t kLocal = 256;
  const size_t total = static_cast<size_t>(m) * hidden;
  const size_t global = ((total + kLocal - 1) / kLocal) * kLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
      [total, hidden, token_ids_dev, out_dev, embed_table_host_or_dev](sycl::nd_item<1> item)
          [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const int tok = static_cast<int>(idx / static_cast<size_t>(hidden));
            const int col = static_cast<int>(idx % static_cast<size_t>(hidden));
            out_dev[idx] =
                embed_table_host_or_dev[static_cast<size_t>(token_ids_dev[tok]) * hidden + col];
          });
}

template <int SPLIT_K>
inline sycl::event launch_q8_lm_head_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const sycl::half* scales,
                                         float* logits_out, int m, int vocab, int hidden) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K <= 8) ? (32 / SPLIT_K) : 4;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = vocab / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / Q8G128Spec::kGroupSize;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        int row_m = 0, nt = 0;
        esimd::simd<float, kTileN> sum;
        if (q8_g128_slm_m1_accum<SPLIT_K, kWgTiles>(item, kg_per_split, num_k_groups, num_n_tiles,
                                                    x, hidden, qweight, scales, row_m, nt, sum)) {
          esimd::block_store<float, kTileN>(
              logits_out + static_cast<size_t>(row_m) * vocab + nt * kTileN, sum);
        }
      });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_q8_lm_head_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const sycl::half* scales,
                                                float* logits_out, int vocab, int hidden) {
  static_assert(M_TILE >= 2 && M_TILE <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = vocab / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / Q8G128Spec::kGroupSize;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int nt = 0;
        esimd::simd<float, kTileN> acc[M_TILE];
        if (q8_g128_slm_verify_accum<M_TILE, SPLIT_K>(item, kg_per_split, num_k_groups, num_n_tiles,
                                                      qweight, x, hidden, scales, nt, acc)) {
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::block_store<float, kTileN>(
                logits_out + static_cast<size_t>(r) * vocab + nt * kTileN, acc[r]);
          }
        }
      });
}

sycl::event launch_q8_lm_head(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                              const sycl::half* scales, float* logits_out, int m, int vocab,
                              int hidden) {
  if (m >= 2 && m <= 8) {
    return dispatch_m<2, 3, 4, 5, 6, 7, 8>(m, [&](auto mt) {
      return (hidden >= 4096) ? launch_q8_lm_head_verify_slm<decltype(mt)::value, 4>(
                                    q, x, qweight, scales, logits_out, vocab, hidden)
                              : launch_q8_lm_head_verify_slm<decltype(mt)::value, 2>(
                                    q, x, qweight, scales, logits_out, vocab, hidden);
    });
  }
  return (hidden >= 4096)
             ? launch_q8_lm_head_slm<4>(q, x, qweight, scales, logits_out, m, vocab, hidden)
             : launch_q8_lm_head_slm<2>(q, x, qweight, scales, logits_out, m, vocab, hidden);
}

template <int SPLIT_K>
inline sycl::event launch_q8_g128_linear_f16_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* out, int m, int out_features,
                                                 int in_features, const sycl::half* bias = nullptr,
                                                 const sycl::half* residual_add = nullptr) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = out_features / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        int row_m = 0, nt = 0;
        esimd::simd<float, kTileN> sum;
        if (q8_g128_slm_m1_accum<SPLIT_K, kWgTiles>(item, kg_per_split, num_k_groups, num_n_tiles,
                                                    x, in_features, qweight, scales, row_m, nt,
                                                    sum)) {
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
              out + out_off, esimd::simd<sycl::half, kTileN>(sum), xedeek::esimd_lsc::kAlign32);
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
  static_assert(M_TILE >= 2 && M_TILE <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = out_features / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int nt = 0;
        esimd::simd<float, kTileN> acc[M_TILE];
        if (q8_g128_slm_verify_accum<M_TILE, SPLIT_K>(item, kg_per_split, num_k_groups, num_n_tiles,
                                                      qweight, x, in_features, scales, nt, acc)) {
          esimd::simd<float, kTileN> b_vec = 0.0f;
          if (bias != nullptr) {
            b_vec = esimd::block_load<sycl::half, kTileN>(bias + nt * kTileN, kActProps);
          }
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const size_t out_off = static_cast<size_t>(r) * out_features + nt * kTileN;
            esimd::simd<float, kTileN> sum = acc[r] + b_vec;
            if (residual_add != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                out + out_off, esimd::simd<sycl::half, kTileN>(sum), xedeek::esimd_lsc::kAlign32);
          }
        }
      });
}

inline sycl::event launch_q8_g128_dpas_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* qweight,
                                                   const sycl::half* scales, sycl::half* out, int m,
                                                   int out_features, int in_features,
                                                   const sycl::half* bias = nullptr,
                                                   const sycl::half* residual_add = nullptr) {
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kBM = 128;
  constexpr int kBNTiles = 8;
  constexpr int kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kStageBytes = kASlmBytes + kBNTiles * 16u * 32u * sizeof(sycl::half);

  const int num_n_tiles = out_features / kTileN;
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  const int total_chunks = num_k_groups * 4;
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_n_tiles + kBNTiles - 1) / kBNTiles;
  const int total_wgs = num_m_wgs * num_n_wgs;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 32u), sycl::range<1>(32)),
      [num_n_wgs, num_m_wgs, num_n_tiles, m, in_features, num_k_groups, scales, qweight, x,
       total_chunks, bias, out_features, residual_add,
       out](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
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
        uint32_t r_off[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          r_off[i] =
              static_cast<uint32_t>(((a_row0 + i < m) ? (a_row0 + i) : (m - 1)) * in_features);
        }

        esimd::simd<float, 64> c[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i][0] = 0.0f, c[i][1] = 0.0f;

        const size_t u_w_base = static_cast<size_t>(safe_u_nt) * num_k_groups * 512u + u_sub * 32u;
        const size_t u_s_base = static_cast<size_t>(safe_u_nt) * num_k_groups * kTileN;
        const uint32_t u_b0_rel =
            kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 0) * 256 + u_hd * 128);
        const uint32_t u_b1_rel = u_b0_rel + 256u;
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

        auto load_x4 = [&](uint32_t k_off,
                           esimd::simd<sycl::half, 32>(&xr)[4]) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            xr[i] = esimd::block_load<sycl::half, 32>(x + (r_off[i] + k_off), kActProps);
          }
        };
        auto store_stage_slm = [&](uint32_t stage_off, esimd::simd<sycl::half, 32>(&xr)[4],
                                   esimd::simd<uint32_t, 32> p32,
                                   const esimd::simd<sycl::half, 16>& sc_h) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 32> b0_h, b1_h;
          unpack_q8_ksub_scaled_vnni(p32, sc_h, b0_h, b1_h);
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
            const uint32_t b_base =
                stage_off + kASlmBytes + static_cast<uint32_t>((tn * 2 + ks) * 512);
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
          const auto p0 = esimd::block_load<uint32_t, 32>(qweight + u_w_base, kWeightProps);
          esimd::simd<sycl::half, 32> xr[4];
          load_x4(0u, xr);
          store_stage_slm(0u, xr, p0, s0);
        }
        esimd::barrier();
#pragma nounroll
        for (int step = 0; step < total_chunks - 1; ++step) {
          const uint32_t nxt_step = static_cast<uint32_t>(step + 1);
          const auto nxt_p32 = esimd::block_load<uint32_t, 32>(
              qweight + u_w_base + static_cast<size_t>(nxt_step) * 128u, kWeightProps);
          const auto nxt_scale = esimd::block_load<sycl::half, 16>(
              scales + u_s_base + static_cast<size_t>(nxt_step >> 2) * kTileN, kActProps);
          esimd::simd<sycl::half, 32> xr[4];
          load_x4(nxt_step * 32u, xr);
          compute_stage_dpas(static_cast<uint32_t>(step & 1) * kStageBytes);
          store_stage_slm((nxt_step & 1u) * kStageBytes, xr, nxt_p32, nxt_scale);
          esimd::barrier();
        }
        compute_stage_dpas(static_cast<uint32_t>((total_chunks - 1) & 1) * kStageBytes);

        if (my_nt < num_n_tiles) {
          esimd::simd<float, 16> b_vec = 0.0f;
          if (bias != nullptr) {
            b_vec = esimd::block_load<sycl::half, 16>(bias + my_nt * kTileN, kActProps);
          }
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
              sum += b_vec;
              const size_t out_off = static_cast<size_t>(r0 + r) * out_features + my_nt * kTileN;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, 16>(
                    esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
              }
              esimd::block_store<sycl::half, 16>(out + out_off, esimd::simd<sycl::half, 16>(sum),
                                                 kStoreStreamingProps);
            }
          }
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
  const int sk = (num_k_groups >= 16) ? 8 : (num_k_groups >= 8 ? 4 : (num_k_groups >= 2 ? 2 : 1));
  if (m >= 2 && m <= 8) {
    return dispatch_m<8, 4, 2, 1>(sk, [&](auto sk_tag) {
      return dispatch_m<2, 3, 4, 5, 6, 7, 8>(m, [&](auto m_tag) {
        return launch_q8_g128_linear_f16_verify_slm<decltype(m_tag)::value,
                                                    decltype(sk_tag)::value>(
            q, x, qweight, scales, out, out_features, in_features, bias, residual_add);
      });
    });
  }
  return dispatch_m<8, 4, 2, 1>(sk, [&](auto sk_tag) {
    return launch_q8_g128_linear_f16_slm<decltype(sk_tag)::value>(
        q, x, qweight, scales, out, m, out_features, in_features, bias, residual_add);
  });
}

template <int SPLIT_K>
inline sycl::event launch_q8_g128_gate_up_silu_f16_slm(sycl::queue& q, const sycl::half* x,
                                                       const uint32_t* gate_qw,
                                                       const sycl::half* gate_sc,
                                                       const uint32_t* up_qw,
                                                       const sycl::half* up_sc, sycl::half* out,
                                                       int m, int inter_features, int in_features) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kHalfSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = inter_features / kTileN;
  const int num_wgs_n = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = in_features / kGroup;
  const int kg_per_split = (num_k_groups + SPLIT_K - 1) / SPLIT_K;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<2u * kHalfSlmBytes>();
        const int row_m = static_cast<int>(item.get_group(0));
        const int wg_n = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_n * kWgTiles + local_nt;
        const int kg_begin = s * kg_per_split;
        int kg_end = kg_begin + kg_per_split;
        if (kg_end > num_k_groups) kg_end = num_k_groups;

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x_row = x + static_cast<size_t>(row_m) * in_features;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_row + static_cast<size_t>(kg) * kGroup;
            const size_t kg_w_off = tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);
            esimd::simd<float, kTileN> g_grp = 0.0f, u_grp = 0.0f;
            for (int chunk = 0; chunk < 8; ++chunk) {
              esimd::simd<float, 16> xf =
                  esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
              auto g64 =
                  esimd::block_load<uint32_t, 64>(gate_qw + kg_w_off + chunk * 64, kWeightProps);
              auto u64 =
                  esimd::block_load<uint32_t, 64>(up_qw + kg_w_off + chunk * 64, kWeightProps);
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                const float x0 = static_cast<float>(xf[sub * 4 + 0]);
                const float x1 = static_cast<float>(xf[sub * 4 + 1]);
                const float x2 = static_cast<float>(xf[sub * 4 + 2]);
                const float x3 = static_cast<float>(xf[sub * 4 + 3]);
                q8_sub_accum16(g64.select<kTileN, 1>(sub * kTileN), x0, x1, x2, x3, g_grp);
                q8_sub_accum16(u64.select<kTileN, 1>(sub * kTileN), x0, x1, x2, x3, u_grp);
              }
            }
            const size_t s_off = tile_s_base + static_cast<size_t>(kg) * kTileN;
            gate_acc += g_grp * esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                                    gate_sc + s_off, kScaleProps));
            up_acc += u_grp * esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                                  up_sc + s_off, kScaleProps));
          }
        }
        if constexpr (SPLIT_K > 1) {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 64u;
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(kHalfSlmBytes + my_off, up_acc);
          esimd::barrier();
          if (s != 0) return;
          const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * 64u;
#pragma unroll
          for (int ks = 1; ks < SPLIT_K; ++ks) {
            const uint32_t off = base_off + static_cast<uint32_t>(ks) * 64u;
            gate_acc += esimd::slm_block_load<float, kTileN>(off);
            up_acc += esimd::slm_block_load<float, kTileN>(kHalfSlmBytes + off);
          }
        }
        if (nt < num_n_tiles) {
          const auto y = (gate_acc / (1.0f + esimd::exp(-gate_acc))) * up_acc;
          const size_t out_off = static_cast<size_t>(row_m) * inter_features + nt * kTileN;
          esimd::block_store<sycl::half, kTileN>(out + out_off, esimd::simd<sycl::half, kTileN>(y),
                                                 xedeek::esimd_lsc::kAlign32);
        }
      });
}

sycl::event launch_q8_g128_gate_up_silu_f16(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* gate_qw, const sycl::half* gate_sc,
                                            const uint32_t* up_qw, const sycl::half* up_sc,
                                            sycl::half* out, int m, int inter_features,
                                            int in_features) {
  const int num_k_groups = in_features / Q8G128Spec::kGroupSize;
  const int sk = (num_k_groups >= 16) ? 8 : (num_k_groups >= 8 ? 4 : (num_k_groups >= 2 ? 2 : 1));
  return dispatch_m<8, 4, 2, 1>(sk, [&](auto sk_tag) {
    return launch_q8_g128_gate_up_silu_f16_slm<decltype(sk_tag)::value>(
        q, x, gate_qw, gate_sc, up_qw, up_sc, out, m, inter_features, in_features);
  });
}

sycl::event launch_gpu_argmax_f16(sycl::queue& q, const sycl::half* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab) {
  if (m <= 0 || vocab <= 0 || logits == nullptr || out_token_ids == nullptr) return sycl::event{};
  if (vocab < 64 || (vocab % 64) != 0 || (reinterpret_cast<uintptr_t>(logits) % 64u) != 0u) {
    throw std::invalid_argument(
        "launch_gpu_argmax_f16 requires vocab>=64, vocab%64==0, 64B logits");
  }
  if (scratch_vals != nullptr && scratch_idxs != nullptr && vocab >= 32768 && m <= 16) {
    constexpr int kBlocks = 32;
    constexpr int kThreads = 16;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kBlocks * kThreads),
                                     sycl::range<2>(1, kThreads)),
                   [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                     int row = 0, blk = 0;
                     float win_v = 0.0f;
                     int32_t win_i = 0;
                     if (argmax_wg_reduce<sycl::half, kThreads, kBlocks>(item, logits, vocab, row,
                                                                         blk, win_v, win_i)) {
                       const size_t off = static_cast<size_t>(row) * kBlocks + blk;
                       scratch_vals[off] = win_v;
                       scratch_idxs[off] = win_i;
                     }
                   });
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int row = static_cast<int>(item.get_local_id(0));
          if (row >= m) return;
          const size_t off = static_cast<size_t>(row) * kBlocks;
          float win_v = 0.0f;
          int32_t raw_id = 0;
          argmax_reduce_lanes<kBlocks>(esimd::block_load<float, kBlocks>(scratch_vals + off),
                                       esimd::block_load<int32_t, kBlocks>(scratch_idxs + off),
                                       vocab, win_v, raw_id);
          if (raw_id >= vocab) raw_id = 0;
          out_token_ids[row] =
              (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[raw_id]) : raw_id;
        });
  }

  constexpr int kThreads = 64;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreads),
                                          sycl::range<2>(1, kThreads)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          int row = 0, blk = 0;
                          float win_v = 0.0f;
                          int32_t raw_id = 0;
                          if (argmax_wg_reduce<sycl::half, kThreads, 1>(item, logits, vocab, row,
                                                                        blk, win_v, raw_id)) {
                            if (raw_id >= vocab) raw_id = 0;
                            out_token_ids[row] = (draft_vocab_map != nullptr)
                                                     ? static_cast<int32_t>(draft_vocab_map[raw_id])
                                                     : raw_id;
                          }
                        });
}

sycl::event launch_gpu_argmax_f32(sycl::queue& q, const float* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab) {
  if (m <= 0 || vocab <= 0 || logits == nullptr || out_token_ids == nullptr) return sycl::event{};
  if ((reinterpret_cast<uintptr_t>(logits) % 64u) != 0u || (m > 1 && (vocab % 16) != 0)) {
    throw std::invalid_argument(
        "launch_gpu_argmax_f32 requires 64B logits (and vocab%16==0 for m>1)");
  }
  if (scratch_vals != nullptr && scratch_idxs != nullptr && vocab >= 32768 && m <= 16) {
    constexpr int kBlocks = 32;
    constexpr int kThreads = 16;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kBlocks * kThreads),
                                     sycl::range<2>(1, kThreads)),
                   [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                     int row = 0, blk = 0;
                     float win_v = 0.0f;
                     int32_t win_i = 0;
                     if (argmax_wg_reduce<float, kThreads, kBlocks>(item, logits, vocab, row, blk,
                                                                    win_v, win_i)) {
                       const size_t off = static_cast<size_t>(row) * kBlocks + blk;
                       scratch_vals[off] = win_v;
                       scratch_idxs[off] = win_i;
                     }
                   });
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int row = static_cast<int>(item.get_local_id(0));
          if (row >= m) return;
          const size_t off = static_cast<size_t>(row) * kBlocks;
          float win_v = 0.0f;
          int32_t raw_id = 0;
          argmax_reduce_lanes<kBlocks>(esimd::block_load<float, kBlocks>(scratch_vals + off),
                                       esimd::block_load<int32_t, kBlocks>(scratch_idxs + off),
                                       vocab, win_v, raw_id);
          if (raw_id >= vocab) raw_id = 0;
          out_token_ids[row] =
              (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[raw_id]) : raw_id;
        });
  }

  constexpr int kThreads = 64;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        int row = 0, blk = 0;
        float win_v = 0.0f;
        int32_t raw_id = 0;
        if (argmax_wg_reduce<float, kThreads, 1>(item, logits, vocab, row, blk, win_v, raw_id)) {
          if (raw_id >= vocab) raw_id = 0;
          out_token_ids[row] =
              (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[raw_id]) : raw_id;
        }
      });
}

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
                            if (i < n_vec) dst_v[i] = src_v[i].convert<float>();
                          });
  }
  return q.parallel_for(sycl::range<1>(n_elems),
                        [=](sycl::id<1> i) { dst[i] = static_cast<float>(src[i]); });
}

}  // namespace xedeek::kernels
