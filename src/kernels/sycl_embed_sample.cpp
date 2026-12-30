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
ESIMD_INLINE void q8_splitk_bounds(int wg_n, int lid, int kg_per_split, int num_k_groups,
                                   int& local_nt, int& s, int& nt, int& kg_begin, int& kg_end) {
  local_nt = lid / SPLIT_K;
  s = lid % SPLIT_K;
  nt = wg_n * kWgTiles + local_nt;
  kg_begin = s * kg_per_split;
  kg_end = kg_begin + kg_per_split;
  if (kg_end > num_k_groups) kg_end = num_k_groups;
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
  const int lid = static_cast<int>(item.get_local_id(1));
  int local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
  q8_splitk_bounds<SPLIT_K, kWgTiles>(static_cast<int>(item.get_group(1)), lid, kg_per_split,
                                      num_k_groups, local_nt, s, nt, kg_begin, kg_end);
  row_m_out = row_m;
  nt_out = nt;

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
                                           int in_features, const sycl::half* scales, int active_m,
                                           int& nt_out,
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

  const int lid = static_cast<int>(item.get_local_id(0));
  int local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
  q8_splitk_bounds<SPLIT_K, kWgTiles>(static_cast<int>(item.get_group(0)), lid, kg_per_split,
                                      num_k_groups, local_nt, s, nt, kg_begin, kg_end);
  nt_out = nt;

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
          const int rc = (r < active_m) ? r : 0;
          xf[r] = esimd::block_load<sycl::half, 16>(
              x + static_cast<size_t>(rc) * in_features + k_off, kActProps);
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

template <int N>
ESIMD_INLINE void argmax_softmax_reduce_lanes(const esimd::simd<float, N>& maxs,
                                              const esimd::simd<int32_t, N>& idxs,
                                              const esimd::simd<float, N>& sums, int vocab,
                                              float& win_v, int32_t& win_i, float& win_sum) {
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  argmax_reduce_lanes<N>(maxs, idxs, vocab, win_v, win_i);
  const esimd::simd_mask<N> valid = (sums > 0.0f) & (maxs > kNegInf);
  esimd::simd<float, N> diff = 0.0f;
  diff.merge(maxs - win_v, valid);
  esimd::simd<float, N> scaled = 0.0f;
  scaled.merge(sums * esimd::exp(diff), valid);
  win_sum = esimd::reduce<float>(scaled, std::plus<>{});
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

// Capture `dst` before `draft_vocab_map` to preserve L0 ABI `(out_token_ids, draft_vocab_map)`.
ESIMD_INLINE void store_mapped_argmax(int32_t raw_id, int vocab, int32_t* dst,
                                      const uint32_t* draft_vocab_map) {
  if (raw_id >= vocab) raw_id = 0;
  *dst = (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[raw_id]) : raw_id;
}

template <typename StoreProps>
ESIMD_INLINE void q8_store_linear_tile16(esimd::simd<float, 16> sum, const sycl::half* residual_add,
                                         sycl::half* out, size_t out_off, StoreProps store_props) {
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
  }
  esimd::block_store<sycl::half, 16>(out + out_off, esimd::simd<sycl::half, 16>(sum), store_props);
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
                                                float* logits_out, int m, int vocab, int hidden) {
  static_assert(M_TILE == 4 || M_TILE == 8);
  static_assert(SPLIT_K == 2 || SPLIT_K == 4);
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
      [kg_per_split, num_k_groups, num_n_tiles, qweight, x, hidden, scales, m, logits_out,
       vocab](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int active_m = (m < M_TILE) ? m : M_TILE;
        int nt = 0;
        esimd::simd<float, kTileN> acc[M_TILE];
        if (q8_g128_slm_verify_accum<M_TILE, SPLIT_K>(item, kg_per_split, num_k_groups, num_n_tiles,
                                                      qweight, x, hidden, scales, active_m, nt,
                                                      acc)) {
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            if (r < active_m) {
              esimd::block_store<float, kTileN>(
                  logits_out + static_cast<size_t>(r) * vocab + nt * kTileN, acc[r]);
            }
          }
        }
      });
}

template <int SPLIT_K>
inline sycl::event launch_q8_g128_linear_f16_slm(sycl::queue& q,
                                                 const ::xedeek::Q8G128LinearParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_wgs_n = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(p.m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        int row_m = 0, nt = 0;
        esimd::simd<float, kTileN> sum;
        if (q8_g128_slm_m1_accum<SPLIT_K, kWgTiles>(
                item, p.kg_per_split, p.num_k_groups, p.num_n_tiles,
                static_cast<const sycl::half*>(p.x), p.in_features, p.qweight,
                static_cast<const sycl::half*>(p.scales), row_m, nt, sum)) {
          const size_t out_off = static_cast<size_t>(row_m) * p.out_features + nt * kTileN;
          if (p.bias != nullptr) {
            sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                static_cast<const sycl::half*>(p.bias) + nt * kTileN, kActProps));
          }
          q8_store_linear_tile16(sum, static_cast<const sycl::half*>(p.residual_add),
                                 static_cast<sycl::half*>(p.out), out_off,
                                 xedeek::esimd_lsc::kAlign32);
        }
      });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_q8_g128_linear_f16_verify_slm(sycl::queue& q,
                                                        const ::xedeek::Q8G128LinearParams& p) {
  static_assert(M_TILE == 4 || M_TILE == 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          const int active_m = (p.m < M_TILE) ? p.m : M_TILE;
                          int nt = 0;
                          esimd::simd<float, kTileN> acc[M_TILE];
                          if (q8_g128_slm_verify_accum<M_TILE, SPLIT_K>(
                                  item, p.kg_per_split, p.num_k_groups, p.num_n_tiles, p.qweight,
                                  static_cast<const sycl::half*>(p.x), p.in_features,
                                  static_cast<const sycl::half*>(p.scales), active_m, nt, acc)) {
                            esimd::simd<float, kTileN> b_vec = 0.0f;
                            if (p.bias != nullptr) {
                              b_vec = esimd::block_load<sycl::half, kTileN>(
                                  static_cast<const sycl::half*>(p.bias) + nt * kTileN, kActProps);
                            }
                            const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
                            auto* out_p = static_cast<sycl::half*>(p.out);
#pragma unroll
                            for (int r = 0; r < M_TILE; ++r) {
                              if (r < active_m) {
                                const size_t out_off =
                                    static_cast<size_t>(r) * p.out_features + nt * kTileN;
                                q8_store_linear_tile16(acc[r] + b_vec, res_p, out_p, out_off,
                                                       xedeek::esimd_lsc::kAlign32);
                              }
                            }
                          }
                        });
}

inline sycl::event launch_q8_g128_dpas_prefill_slm(sycl::queue& q,
                                                   const ::xedeek::Q8G128LinearParams& p) {
  constexpr int kTileN = Q8G128Spec::kTileN;
  const int total_wgs = p.num_m_wgs * p.num_n_wgs;

  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(total_wgs), 32u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dpas_prefill_slm_128x128_pod<Q8PrefillSlmTrait>(
            item, p, p.in_features, p.num_k_groups, p.num_k_groups * 4,
            static_cast<const sycl::half*>(p.scales),
            [&](int row, int my_nt, esimd::simd<float, 16> sum) SYCL_ESIMD_FUNCTION {
              if (p.bias != nullptr) {
                sum += esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(
                    static_cast<const sycl::half*>(p.bias) + my_nt * kTileN, kActProps));
              }
              const size_t out_off = static_cast<size_t>(row) * p.out_features + my_nt * kTileN;
              q8_store_linear_tile16(sum, static_cast<const sycl::half*>(p.residual_add),
                                     static_cast<sycl::half*>(p.out), out_off,
                                     kStoreStreamingProps);
            });
      });
}

template <int SPLIT_K>
inline sycl::event launch_q8_g128_gate_up_silu_f16_slm(sycl::queue& q,
                                                       const ::xedeek::Q8GateUpSiluParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Q8G128Spec::kTileN;
  constexpr int kGroup = Q8G128Spec::kGroupSize;
  constexpr int kSubs = Q8G128Spec::kSubsPerGroup;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  static constexpr uint32_t kHalfSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_wgs_n = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(p.m), static_cast<size_t>(num_wgs_n) * kLocal),
          sycl::range<2>(1, kLocal)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<2u * kHalfSlmBytes>();
        const int row_m = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        int local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        q8_splitk_bounds<SPLIT_K, kWgTiles>(static_cast<int>(item.get_group(1)), lid,
                                            p.kg_per_split, p.num_k_groups, local_nt, s, nt,
                                            kg_begin, kg_end);

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (nt < p.num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x_row =
              static_cast<const sycl::half*>(p.x) + static_cast<size_t>(row_m) * p.in_features;
          const auto* gsc_p = static_cast<const sycl::half*>(p.gate_sc);
          const auto* usc_p = static_cast<const sycl::half*>(p.up_sc);
          const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * (kSubs * kTileN);
          const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * kTileN;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_row + static_cast<size_t>(kg) * kGroup;
            const size_t kg_w_off = tile_w_base + static_cast<size_t>(kg) * (kSubs * kTileN);
            esimd::simd<float, kTileN> g_grp = 0.0f, u_grp = 0.0f;
            for (int chunk = 0; chunk < 8; ++chunk) {
              esimd::simd<float, 16> xf =
                  esimd::block_load<sycl::half, 16>(x_ptr + chunk * 16, kActProps);
              auto g64 =
                  esimd::block_load<uint32_t, 64>(p.gate_qw + kg_w_off + chunk * 64, kWeightProps);
              auto u64 =
                  esimd::block_load<uint32_t, 64>(p.up_qw + kg_w_off + chunk * 64, kWeightProps);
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
                                    gsc_p + s_off, kScaleProps));
            up_acc += u_grp * esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                                  usc_p + s_off, kScaleProps));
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
        if (nt < p.num_n_tiles) {
          const auto y = (gate_acc / (1.0f + esimd::exp(-gate_acc))) * up_acc;
          const size_t out_off = static_cast<size_t>(row_m) * p.inter_features + nt * kTileN;
          esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.out) + out_off,
                                                 esimd::simd<sycl::half, kTileN>(y),
                                                 xedeek::esimd_lsc::kAlign32);
        }
      });
}

sycl::event launch_dense_f16(sycl::queue& q, const sycl::half* x, const sycl::half* weight,
                             const sycl::half* up, const sycl::half* bias,
                             const sycl::half* residual, sycl::half* out, float* logits, int m,
                             int n, int k) {
  constexpr int kRows = 8;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>((m + kRows - 1) / kRows, n), sycl::range<2>(1, 16)),
      [x, weight, up, bias, residual, out, logits, m, n, k](sycl::nd_item<2> item)
          SYCL_ESIMD_KERNEL {
            const size_t col = item.get_global_id(1);
            const int base = static_cast<int>(item.get_group(0)) * kRows;
            const int rows = (m - base < kRows) ? m - base : kRows;
            esimd::simd<float, kRows> acc = 0.0f, up_acc = 0.0f;
            if (rows == 1) {
              esimd::simd<float, 64> v_acc = 0.0f, v_up = 0.0f;
              const sycl::half* x_row = x + static_cast<size_t>(base) * k;
              for (int c = 0; c < k; c += 64) {
                const size_t off = col * k + c;
                const esimd::simd<float, 64> a =
                    esimd::block_load<sycl::half, 64>(x_row + c, kActProps);
                v_acc += a * esimd::simd<float, 64>(
                                 esimd::block_load<sycl::half, 64>(weight + off, kWeightProps));
                if (up != nullptr) {
                  v_up += a * esimd::simd<float, 64>(
                                  esimd::block_load<sycl::half, 64>(up + off, kWeightProps));
                }
              }
              acc[0] = esimd::reduce<float>(v_acc, std::plus<>{});
              if (up != nullptr) up_acc[0] = esimd::reduce<float>(v_up, std::plus<>{});
            } else {
              for (int c = 0; c < k; c += 64) {
                const size_t off = col * k + c;
                const esimd::simd<float, 64> w =
                    esimd::block_load<sycl::half, 64>(weight + off, kWeightProps);
                esimd::simd<float, 64> u;
                if (up != nullptr) u = esimd::block_load<sycl::half, 64>(up + off, kWeightProps);
                for (int t = 0; t < rows; ++t) {
                  const esimd::simd<float, 64> a = esimd::block_load<sycl::half, 64>(
                      x + static_cast<size_t>(base + t) * k + c, kActProps);
                  acc[t] = acc[t] + esimd::reduce<float>(a * w, std::plus<>{});
                  if (up != nullptr) {
                    up_acc[t] = up_acc[t] + esimd::reduce<float>(a * u, std::plus<>{});
                  }
                }
              }
            }
            if (up != nullptr) acc = acc * up_acc / (1.0f + esimd::exp(-acc));
            const float bias_val = (bias != nullptr) ? static_cast<float>(bias[col]) : 0.0f;
            for (int t = 0; t < rows; ++t) {
              const size_t dst = static_cast<size_t>(base + t) * n + col;
              const float y = acc[t] + bias_val;
              if (logits != nullptr) {
                logits[dst] = y;
              } else {
                out[dst] = sycl::half(y + (residual ? static_cast<float>(residual[dst]) : 0.0f));
              }
            }
          });
}

sycl::event launch_dense_f16_splitk(sycl::queue& q, const sycl::half* x, const sycl::half* weight,
                                    const sycl::half* up, const sycl::half* bias,
                                    const sycl::half* residual, sycl::half* out, float* logits,
                                    int m, int n, int k) {
  constexpr int kSplitK = 8;
  constexpr int kWgCols = 4;
  constexpr int kLocal = kWgCols * kSplitK;
  constexpr uint32_t kHalfSlm = static_cast<uint32_t>(kLocal) * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n / kWgCols) * kLocal),
          sycl::range<2>(1, kLocal)),
      [x, weight, up, bias, residual, out, logits, m, n,
       k](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2u * kHalfSlm>();
        const int row = static_cast<int>(item.get_group(0));
        if (row >= m) return;
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_c = lid / kSplitK;
        const int s = lid % kSplitK;
        const size_t col = static_cast<size_t>(item.get_group(1)) * kWgCols + local_c;
        const sycl::half* x_row = x + static_cast<size_t>(row) * k;
        const size_t w_base = col * k;
        esimd::simd<float, 64> v_acc = 0.0f, v_up = 0.0f;
        for (int c = s * 64; c < k; c += kSplitK * 64) {
          const esimd::simd<float, 64> a = esimd::block_load<sycl::half, 64>(x_row + c, kActProps);
          v_acc += a * esimd::simd<float, 64>(
                           esimd::block_load<sycl::half, 64>(weight + w_base + c, kWeightProps));
          if (up != nullptr) {
            v_up += a * esimd::simd<float, 64>(
                            esimd::block_load<sycl::half, 64>(up + w_base + c, kWeightProps));
          }
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u,
                                       esimd::reduce<float>(v_acc, std::plus<>{}));
        if (up != nullptr) {
          esimd::slm_scalar_store<float>(kHalfSlm + static_cast<uint32_t>(lid) * 4u,
                                         esimd::reduce<float>(v_up, std::plus<>{}));
        }
        esimd::barrier();
        if (s != 0) return;
        const uint32_t c_off = static_cast<uint32_t>(local_c * kSplitK) * 4u;
        float sum =
            esimd::reduce<float>(esimd::slm_block_load<float, kSplitK>(c_off), std::plus<>{});
        if (up != nullptr) {
          const float u_sum = esimd::reduce<float>(
              esimd::slm_block_load<float, kSplitK>(kHalfSlm + c_off), std::plus<>{});
          sum = sum * u_sum / (1.0f + esimd::exp(-sum));
        }
        const float y = sum + ((bias != nullptr) ? static_cast<float>(bias[col]) : 0.0f);
        const size_t dst = static_cast<size_t>(row) * n + col;
        if (logits != nullptr) {
          logits[dst] = y;
        } else {
          out[dst] = sycl::half(y + (residual ? static_cast<float>(residual[dst]) : 0.0f));
        }
      });
}

sycl::event launch_dense_f16_dpas_prefill(sycl::queue& q, const sycl::half* x,
                                          const sycl::half* weight, const sycl::half* up,
                                          const sycl::half* bias, const sycl::half* residual,
                                          sycl::half* out, int m, int n, int k) {
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  constexpr int kLocal = 16;
  constexpr uint32_t kASlmHalf = 1024u;
  constexpr uint32_t kWSlmOff = 2048u;
  constexpr uint32_t kTotalSlm = 4096u;
  const size_t wg_m = (static_cast<size_t>(m) + kBM - 1u) / kBM;
  const size_t wg_n = (static_cast<size_t>(n) + kBN - 1u) / kBN;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(wg_m, wg_n * kLocal), sycl::range<2>(1, kLocal)),
      [x, weight, up, bias, residual, out, m, n, k](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlm>();
        const int bm = static_cast<int>(item.get_group(0)) * kBM;
        const int bn = static_cast<int>(item.get_group(1)) * kBN;
        const int lid = static_cast<int>(item.get_local_id(1));
        const int tm = lid >> 2;
        const int tn = lid & 3;

        auto load_w_tile = [&](const sycl::half* mat, int kk) SYCL_ESIMD_FUNCTION {
          const esimd::simd<uint32_t, 8> d_offs = esimd::simd<uint32_t, 8>(0, 1) * 32u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int c_idx = lid * 2 + r;
            const int col = bn + c_idx;
            esimd::simd<uint32_t, 16> w_u32 =
                (col < n)
                    ? esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(
                                                          mat + static_cast<size_t>(col) * k + kk),
                                                      kWeightProps)
                    : esimd::simd<uint32_t, 16>(0u);
            const uint32_t sub_base = kWSlmOff + static_cast<uint32_t>(c_idx >> 3) * 256u +
                                      static_cast<uint32_t>(c_idx & 7) * 4u;
            esimd::slm_scatter<uint32_t, 8>(sub_base + d_offs, w_u32.select<8, 1>(0));
            esimd::slm_scatter<uint32_t, 8>(sub_base + kASlmHalf + d_offs, w_u32.select<8, 1>(8));
          }
        };

        esimd::simd<float, 64> acc = 0.0f, up_acc = 0.0f;
        for (int kk = 0; kk < k; kk += kBK) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int row_loc = lid * 2 + r;
            const int row = bm + row_loc;
            esimd::simd<sycl::half, 32> xv =
                (row < m) ? esimd::block_load<sycl::half, 32>(x + static_cast<size_t>(row) * k + kk,
                                                              kActProps)
                          : esimd::simd<sycl::half, 32>(0);
            const uint32_t a_off = static_cast<uint32_t>(row_loc) * 32u;
            esimd::slm_block_store<sycl::half, 16>(a_off, xv.select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(kASlmHalf + a_off, xv.select<16, 1>(16));
          }
          load_w_tile(weight, kk);
          esimd::barrier();
          const auto a0 = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(tm) * 256u);
          const auto a1 =
              esimd::slm_block_load<sycl::half, 128>(kASlmHalf + static_cast<uint32_t>(tm) * 256u);
          const auto b0 =
              esimd::slm_block_load<sycl::half, 128>(kWSlmOff + static_cast<uint32_t>(tn) * 256u);
          const auto b1 = esimd::slm_block_load<sycl::half, 128>(kWSlmOff + kASlmHalf +
                                                                 static_cast<uint32_t>(tn) * 256u);
          acc = xmx::dpas<8, 8, float>(acc, b0, a0);
          acc = xmx::dpas<8, 8, float>(acc, b1, a1);
          if (up != nullptr) {
            esimd::barrier();
            load_w_tile(up, kk);
            esimd::barrier();
            const auto u0 =
                esimd::slm_block_load<sycl::half, 128>(kWSlmOff + static_cast<uint32_t>(tn) * 256u);
            const auto u1 = esimd::slm_block_load<sycl::half, 128>(
                kWSlmOff + kASlmHalf + static_cast<uint32_t>(tn) * 256u);
            up_acc = xmx::dpas<8, 8, float>(up_acc, u0, a0);
            up_acc = xmx::dpas<8, 8, float>(up_acc, u1, a1);
          }
          esimd::barrier();
        }

        if (up != nullptr) acc = acc * up_acc / (1.0f + esimd::exp(-acc));
        const int col0 = bn + tn * 8;
        if (col0 >= n) return;
        const esimd::simd<float, 8> b_vec =
            (bias != nullptr)
                ? esimd::simd<float, 8>(esimd::block_load<sycl::half, 8>(bias + col0, kActProps))
                : esimd::simd<float, 8>(0.0f);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int row = bm + tm * 8 + r;
          if (row < m) {
            esimd::simd<float, 8> y = acc.select<8, 1>(r * 8) + b_vec;
            const size_t dst = static_cast<size_t>(row) * n + col0;
            if (residual != nullptr) {
              y += esimd::simd<float, 8>(
                  esimd::block_load<sycl::half, 8>(residual + dst, kActProps));
            }
            esimd::block_store<sycl::half, 8>(out + dst, esimd::simd<sycl::half, 8>(y),
                                              xedeek::esimd_lsc::kAlign16);
          }
        }
      });
}

void anchor_embed_sample_kernels(void (**out)()) {
  anchor_fns(out, &launch_dense_f16, &launch_dense_f16_splitk, &launch_dense_f16_dpas_prefill,
             &launch_q8_g128_dpas_prefill_slm);
  for_each_c<2, 4>([&](auto sk) { anchor_fns(out, &launch_q8_lm_head_slm<sk>); });
  for_each_c<1, 8>([&](auto sk) {
    anchor_fns(out, &launch_q8_g128_linear_f16_slm<sk>, &launch_q8_g128_gate_up_silu_f16_slm<sk>);
  });
  for_each_c<4, 8>([&](auto mb) {
    anchor_fns(out, &launch_q8_lm_head_verify_slm<mb, 4>);
    for_each_c<1, 8>(
        [&](auto sk) { anchor_fns(out, &launch_q8_g128_linear_f16_verify_slm<mb, sk>); });
  });
}

sycl::event launch_gpu_argmax_f16(sycl::queue& q, const sycl::half* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab) {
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
          store_mapped_argmax(raw_id, vocab, out_token_ids + row, draft_vocab_map);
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
                            store_mapped_argmax(raw_id, vocab, out_token_ids + row,
                                                draft_vocab_map);
                          }
                        });
}

sycl::event launch_gpu_argmax_f32(sycl::queue& q, const float* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab) {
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
          store_mapped_argmax(raw_id, vocab, out_token_ids + row, draft_vocab_map);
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
          store_mapped_argmax(raw_id, vocab, out_token_ids + row, draft_vocab_map);
        }
      });
}

sycl::event launch_gpu_argmax_top1_prob_f32_stage1(sycl::queue& q,
                                                   const ::xedeek::GpuArgmaxTop1ProbParams& p) {
  constexpr int kBlocks = 32;
  constexpr int kThreads = 32;
  constexpr int kVec = 32;
  constexpr uint32_t kSlmIdxsOff = kThreads * sizeof(float);
  constexpr uint32_t kSlmSumsOff = kSlmIdxsOff + kThreads * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kSlmSumsOff + kThreads * sizeof(float);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(p.m), kBlocks * kThreads),
                        sycl::range<2>(1, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int vocab = p.vocab;
        const float* row_ptr = p.logits + static_cast<size_t>(row) * vocab;

        const esimd::simd<int32_t, kVec> lanes(0, 1);
        float my_max = kNegInf;
        int32_t my_idx = vocab;
        float my_sum = 0.0f;

        const int total_vec = vocab / kVec;
        const int chunks_per_wg = (total_vec + kBlocks - 1) / kBlocks;
        const int wg_begin = blk * chunks_per_wg;
        int wg_end = wg_begin + chunks_per_wg;
        if (wg_end > total_vec) wg_end = total_vec;

        for (int vidx = wg_begin + lid; vidx < wg_end; vidx += kThreads) {
          const int base_id = vidx * kVec;
          const esimd::simd<float, kVec> v =
              esimd::block_load<float, kVec>(row_ptr + base_id, xedeek::esimd_lsc::kLoadStream64);
          const float chunk_max = esimd::hmax<float>(v);
          if (chunk_max > kNegInf) {
            if (chunk_max > my_max) {
              if (my_sum > 0.0f) {
                my_sum *= esimd::exp(my_max - chunk_max);
              }
              my_max = chunk_max;
              esimd::simd<int32_t, kVec> cands = vocab;
              cands.merge(lanes + base_id, v == chunk_max);
              my_idx = esimd::hmin<int32_t>(cands);
            }
            const esimd::simd_mask<kVec> finite_v = (v > kNegInf);
            esimd::simd<float, kVec> diff = 0.0f;
            diff.merge(v - my_max, finite_v);
            esimd::simd<float, kVec> e = 0.0f;
            e.merge(esimd::exp(diff), finite_v);
            my_sum += esimd::reduce<float>(e, std::plus<>{});
          }
        }

        if (blk == 0 && lid == 0) {
          for (int id = total_vec * kVec; id < vocab; ++id) {
            const float val = row_ptr[id];
            if (val > kNegInf) {
              if (val > my_max) {
                if (my_sum > 0.0f) {
                  my_sum *= esimd::exp(my_max - val);
                }
                my_max = val;
                my_idx = id;
                my_sum += 1.0f;
              } else {
                my_sum += esimd::exp(val - my_max);
              }
            }
          }
        }

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * sizeof(float), my_max);
        esimd::slm_scalar_store<int32_t>(kSlmIdxsOff + static_cast<uint32_t>(lid) * sizeof(int32_t),
                                         my_idx);
        esimd::slm_scalar_store<float>(kSlmSumsOff + static_cast<uint32_t>(lid) * sizeof(float),
                                       my_sum);
        esimd::barrier();

        if (lid == 0) {
          float wg_max = kNegInf;
          int32_t wg_idx = vocab;
          float wg_sum = 0.0f;
          argmax_softmax_reduce_lanes<kThreads>(
              esimd::slm_block_load<float, kThreads>(0u),
              esimd::slm_block_load<int32_t, kThreads>(kSlmIdxsOff),
              esimd::slm_block_load<float, kThreads>(kSlmSumsOff), vocab, wg_max, wg_idx, wg_sum);
          const size_t off = static_cast<size_t>(row) * kBlocks + blk;
          p.scratch_vals[off] = wg_max;
          p.scratch_idxs[off] = wg_idx;
          p.scratch_sums[off] = wg_sum;
        }
      });
}

sycl::event launch_gpu_argmax_top1_prob_f32_stage2(sycl::queue& q,
                                                   const ::xedeek::GpuArgmaxTop1ProbParams& p) {
  constexpr int kBlocks = 32;
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          const int row = static_cast<int>(item.get_local_id(0));
                          if (row >= p.m) return;
                          const size_t off = static_cast<size_t>(row) * kBlocks;
                          float win_v = 0.0f;
                          int32_t raw_id = 0;
                          float win_sum = 0.0f;
                          argmax_softmax_reduce_lanes<kBlocks>(
                              esimd::block_load<float, kBlocks>(p.scratch_vals + off),
                              esimd::block_load<int32_t, kBlocks>(p.scratch_idxs + off),
                              esimd::block_load<float, kBlocks>(p.scratch_sums + off), p.vocab,
                              win_v, raw_id, win_sum);
                          if (raw_id >= p.vocab) raw_id = 0;
                          const float top1_prob = (win_sum > 0.0f) ? (1.0f / win_sum) : 0.0f;
                          esimd::simd<float, 2> fvals;
                          fvals[0] = top1_prob;
                          fvals[1] = win_v;
                          const auto fbits = fvals.bit_cast_view<uint32_t>();
                          esimd::simd<uint32_t, 4> packed = 0u;
                          packed[0] = static_cast<uint32_t>(raw_id);
                          packed[1] = fbits[0];
                          packed[2] = fbits[1];
                          esimd::block_store<uint32_t, 4>(
                              static_cast<uint32_t*>(p.out_results) + static_cast<size_t>(row) * 4u,
                              packed);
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
