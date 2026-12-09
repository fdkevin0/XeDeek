#include "kernels/esimd_dflash2.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr int kHeadDim = 128;
constexpr int kHalfDim = 64;

ESIMD_INLINE int ring_wrap_pos(int pos, int ring_mask, int kv_ring_cap) {
  return (ring_mask > 0) ? (pos & ring_mask) : ((kv_ring_cap > 0) ? (pos % kv_ring_cap) : pos);
}

ESIMD_INLINE void load_head128_f32(const sycl::half* ptr, esimd::simd<float, kHalfDim>& lo,
                                   esimd::simd<float, kHalfDim>& hi) {
  lo = esimd::block_load<sycl::half, kHalfDim>(ptr, xedeek::esimd_lsc::kLoadCached64);
  hi = esimd::block_load<sycl::half, kHalfDim>(ptr + kHalfDim, xedeek::esimd_lsc::kLoadCached64);
}

ESIMD_INLINE void store_head128_f16(sycl::half* ptr, const esimd::simd<float, kHalfDim>& lo,
                                    const esimd::simd<float, kHalfDim>& hi) {
  esimd::block_store<sycl::half, kHalfDim>(ptr, esimd::simd<sycl::half, kHalfDim>(lo),
                                           xedeek::esimd_lsc::kStoreStream64);
  esimd::block_store<sycl::half, kHalfDim>(ptr + kHalfDim, esimd::simd<sycl::half, kHalfDim>(hi),
                                           xedeek::esimd_lsc::kStoreStream64);
}

ESIMD_INLINE void apply_optional_rmsnorm_rope_factored(esimd::simd<float, kHalfDim>& v0,
                                                       esimd::simd<float, kHalfDim>& v1,
                                                       const float* norm_w, const float* rope_lo,
                                                       const float* rope_hi, int pos,
                                                       float rms_eps) {
  constexpr auto kNormProps = xedeek::esimd_lsc::kLoadCached32;
  if (norm_w != nullptr) {
    const float rms_in =
        esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{}) * (1.0f / kHeadDim) + rms_eps;
    float inv_rms = esimd::rsqrt(rms_in);
    inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);
    v0 = v0 * inv_rms * esimd::block_load<float, kHalfDim>(norm_w, kNormProps);
    v1 = v1 * inv_rms * esimd::block_load<float, kHalfDim>(norm_w + kHalfDim, kNormProps);
  }
  if (rope_lo != nullptr && rope_hi != nullptr) {
    const size_t lo_off = static_cast<size_t>(pos & 1023) * (2u * kHalfDim);
    const size_t hi_off = static_cast<size_t>(pos >> 10) * (2u * kHalfDim);
    const auto c_lo = esimd::block_load<float, kHalfDim>(rope_lo + lo_off, kNormProps);
    const auto s_lo = esimd::block_load<float, kHalfDim>(rope_lo + lo_off + kHalfDim, kNormProps);
    const auto c_hi = esimd::block_load<float, kHalfDim>(rope_hi + hi_off, kNormProps);
    const auto s_hi = esimd::block_load<float, kHalfDim>(rope_hi + hi_off + kHalfDim, kNormProps);
    const auto c = c_hi * c_lo - s_hi * s_lo;
    const auto s = s_hi * c_lo + c_hi * s_lo;
    const auto r0 = v0 * c - v1 * s;
    const auto r1 = v1 * c + v0 * s;
    v0 = r0;
    v1 = r1;
  }
}

// Vectorized Top-16 maintenance in 2 SIMD16 registers (zero indirect GRF).
ESIMD_INLINE void top16_find_worst(const esimd::simd<float, 16>& tv,
                                   const esimd::simd<int32_t, 16>& ti, float& min_v,
                                   int32_t& worst_i, esimd::simd_mask<16>& worst_mask) {
  min_v = esimd::hmin<float>(tv);
  const esimd::simd_mask<16> is_min = (tv == min_v);
  const uint32_t min_bits = esimd::pack_mask(is_min);
  const esimd::simd<int32_t, 16> lane_ids(0, 1);
  esimd::simd<int32_t, 16> masked_i = -1;
  if ((min_bits & (min_bits - 1u)) == 0u) {
    worst_mask = (lane_ids == __builtin_ctz(min_bits));
    masked_i.merge(ti, worst_mask);
    worst_i = esimd::hmax<int32_t>(masked_i);
  } else {
    masked_i.merge(ti, is_min);
    worst_i = esimd::hmax<int32_t>(masked_i);
    worst_mask = (lane_ids == __builtin_ctz(esimd::pack_mask(is_min & (ti == worst_i))));
  }
}

ESIMD_INLINE void top16_insert(esimd::simd<float, 16>& tv, esimd::simd<int32_t, 16>& ti,
                               float& min_v, int32_t& worst_i, esimd::simd_mask<16>& worst_mask,
                               float cand_v, int32_t cand_i) {
  if (cand_v > min_v || (cand_v == min_v && cand_i < worst_i)) {
    tv.merge(cand_v, worst_mask);
    ti.merge(cand_i, worst_mask);
    top16_find_worst(tv, ti, min_v, worst_i, worst_mask);
  }
}

ESIMD_INLINE void top16_merge16(const esimd::simd<float, 16>& vals, int base_id,
                                const esimd::simd<int32_t, 16>* ids_ptr, bool check_hmax,
                                esimd::simd<float, 16>& top_v, esimd::simd<int32_t, 16>& top_i,
                                float& min_v, int32_t& worst_i, esimd::simd_mask<16>& worst_mask) {
  if (check_hmax && esimd::hmax<float>(vals) < min_v) return;
  uint32_t hits = esimd::pack_mask(vals >= min_v);
  while (hits != 0u) {
    const int j = __builtin_ctz(hits);
    hits &= (hits - 1u);
    const int32_t id = (ids_ptr != nullptr) ? static_cast<int32_t>((*ids_ptr)[j]) : (base_id + j);
    top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(vals[j]), id);
  }
}

ESIMD_INLINE void top16_slm_tree_reduce(int lid, uint32_t slm_vals_off, uint32_t slm_ids_off,
                                        esimd::simd<float, 16>& top_v,
                                        esimd::simd<int32_t, 16>& top_i, float& min_v,
                                        int32_t& worst_i, esimd::simd_mask<16>& worst_mask) {
  constexpr int kK = kDFlash2TopK;
  constexpr int kThreads = 16;
  const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
  esimd::slm_block_store<float, kK>(slm_vals_off + my_off, top_v);
  esimd::slm_block_store<int32_t, kK>(slm_ids_off + my_off, top_i);
  esimd::barrier();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (lid < stride) {
      const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
      const auto pv = esimd::slm_block_load<float, kK>(slm_vals_off + peer_off);
      const auto pi = esimd::slm_block_load<int32_t, kK>(slm_ids_off + peer_off);
      top16_merge16(pv, 0, &pi, false, top_v, top_i, min_v, worst_i, worst_mask);
      esimd::slm_block_store<float, kK>(slm_vals_off + my_off, top_v);
      esimd::slm_block_store<int32_t, kK>(slm_ids_off + my_off, top_i);
    }
    esimd::barrier();
  }
}

// Unified 2-half SIMD32 extreme selection with deterministic tie-breaking.
template <bool kFindMin>
ESIMD_INLINE void pick_extreme_half32(const esimd::simd<float, 32>& tv0,
                                      const esimd::simd<float, 32>& tv1,
                                      const esimd::simd<int32_t, 32>& ti0,
                                      const esimd::simd<int32_t, 32>& ti1, int32_t tie_sentinel,
                                      float& ext_v, int32_t& ext_i, int& ext_half,
                                      esimd::simd_mask<32>& ext_mask) {
  const float e0 = kFindMin ? esimd::hmin<float>(tv0) : esimd::hmax<float>(tv0);
  const float e1 = kFindMin ? esimd::hmin<float>(tv1) : esimd::hmax<float>(tv1);
  const esimd::simd<int32_t, 32> lane_ids(0, 1);
  auto tie_half = [&](const esimd::simd<float, 32>& tv, const esimd::simd<int32_t, 32>& ti,
                      float ev, esimd::simd_mask<32>& is_e) SYCL_ESIMD_FUNCTION -> int32_t {
    is_e = (tv == ev);
    esimd::simd<int32_t, 32> masked = tie_sentinel;
    masked.merge(ti, is_e);
    return kFindMin ? esimd::hmax<int32_t>(masked) : esimd::hmin<int32_t>(masked);
  };
  esimd::simd_mask<32> is_e0, is_e1;
  const bool p0 = kFindMin ? (e0 < e1) : (e0 > e1);
  const bool p1 = kFindMin ? (e1 < e0) : (e1 > e0);
  if (p0) {
    ext_v = e0;
    ext_half = 0;
    ext_i = tie_half(tv0, ti0, e0, is_e0);
    ext_mask = (lane_ids == __builtin_ctz(esimd::pack_mask(is_e0 & (ti0 == ext_i))));
  } else if (p1) {
    ext_v = e1;
    ext_half = 1;
    ext_i = tie_half(tv1, ti1, e1, is_e1);
    ext_mask = (lane_ids == __builtin_ctz(esimd::pack_mask(is_e1 & (ti1 == ext_i))));
  } else {
    ext_v = e0;
    const int32_t i0 = tie_half(tv0, ti0, e0, is_e0);
    const int32_t i1 = tie_half(tv1, ti1, e1, is_e1);
    const bool pick0 = kFindMin ? (i0 >= i1) : (i0 <= i1);
    ext_half = pick0 ? 0 : 1;
    ext_i = pick0 ? i0 : i1;
    ext_mask = (lane_ids == __builtin_ctz(pick0 ? esimd::pack_mask(is_e0 & (ti0 == i0))
                                                : esimd::pack_mask(is_e1 & (ti1 == i1))));
  }
}

ESIMD_INLINE void top64_insert(esimd::simd<float, 32>& tv0, esimd::simd<float, 32>& tv1,
                               esimd::simd<int32_t, 32>& ti0, esimd::simd<int32_t, 32>& ti1,
                               float& min_v, int32_t& worst_i, int& worst_half,
                               esimd::simd_mask<32>& worst_mask, float cand_v, int32_t cand_i) {
  if (cand_v > min_v || (cand_v == min_v && cand_i < worst_i)) {
    if (worst_half == 0) {
      tv0.merge(cand_v, worst_mask);
      ti0.merge(cand_i, worst_mask);
    } else {
      tv1.merge(cand_v, worst_mask);
      ti1.merge(cand_i, worst_mask);
    }
    pick_extreme_half32<true>(tv0, tv1, ti0, ti1, -1, min_v, worst_i, worst_half, worst_mask);
  }
}

ESIMD_INLINE void top64_merge_chunk32(const esimd::simd<float, 32>& c, int base_id,
                                      const esimd::simd<int32_t, 32>* ids_ptr,
                                      esimd::simd<float, 32>& tv0, esimd::simd<float, 32>& tv1,
                                      esimd::simd<int32_t, 32>& ti0, esimd::simd<int32_t, 32>& ti1,
                                      float& min_v, int32_t& worst_i, int& worst_half,
                                      esimd::simd_mask<32>& worst_mask) {
  if (esimd::hmax<float>(c) < min_v) return;
  uint32_t hits = esimd::pack_mask(c >= min_v);
  while (hits != 0u) {
    const int lane = __builtin_ctz(hits);
    hits &= (hits - 1u);
    const int32_t id =
        (ids_ptr != nullptr) ? static_cast<int32_t>((*ids_ptr)[lane]) : (base_id + lane);
    top64_insert(tv0, tv1, ti0, ti1, min_v, worst_i, worst_half, worst_mask,
                 static_cast<float>(c[lane]), id);
  }
}

template <typename LogitT>
ESIMD_INLINE void load_chunk64_pair32(const LogitT* ptr, esimd::simd<float, 32>& v0,
                                      esimd::simd<float, 32>& v1) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;
  if constexpr (std::is_same_v<LogitT, sycl::half>) {
    auto raw64 = esimd::block_load<sycl::half, 64>(ptr, kLoadProps);
    v0 = raw64.template select<32, 1>(0);
    v1 = raw64.template select<32, 1>(32);
  } else {
    v0 = esimd::block_load<float, 32>(ptr, kLoadProps);
    v1 = esimd::block_load<float, 32>(ptr + 32, kLoadProps);
  }
}

ESIMD_INLINE void slm_store_top64(uint32_t vals_off, uint32_t ids_off,
                                  const esimd::simd<float, 32>& v0,
                                  const esimd::simd<float, 32>& v1,
                                  const esimd::simd<int32_t, 32>& i0,
                                  const esimd::simd<int32_t, 32>& i1) {
  esimd::slm_block_store<float, 32>(vals_off, v0);
  esimd::slm_block_store<float, 32>(vals_off + 32u * sizeof(float), v1);
  esimd::slm_block_store<int32_t, 32>(ids_off, i0);
  esimd::slm_block_store<int32_t, 32>(ids_off + 32u * sizeof(int32_t), i1);
}

template <typename LogitT>
sycl::event launch_gpu_topk64_logits_impl(sycl::queue& q, const LogitT* d_logits,
                                          float* d_topk_vals, int32_t* d_topk_ids, int m,
                                          int vocab) {
  if (m <= 0 || m > kDFlash2MaxBlock || vocab <= 0 || d_logits == nullptr ||
      d_topk_vals == nullptr || d_topk_ids == nullptr) {
    throw std::invalid_argument("launch_gpu_topk64_logits: invalid arguments");
  }
  constexpr int kK = kGpuVerifyTopK;
  constexpr int kThreads = 64;
  constexpr uint32_t kSlmValsOff = 0u;
  constexpr uint32_t kSlmIdsOff = static_cast<uint32_t>(kThreads * kK) * sizeof(float);
  constexpr uint32_t kSlmBytes =
      kSlmIdsOff + static_cast<uint32_t>(kThreads * kK) * sizeof(int32_t);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const LogitT* row_logits = d_logits + static_cast<size_t>(row) * vocab;

        const esimd::simd<int32_t, 32> lanes32(0, 1);
        esimd::simd<float, 32> top_v0 = kNegInf, top_v1 = kNegInf;
        esimd::simd<int32_t, 32> top_i0 = vocab, top_i1 = vocab;
        float min_v = kNegInf;
        int32_t worst_i = vocab;
        int worst_half = 0;
        esimd::simd_mask<32> worst_mask = (lanes32 == 0);

        const int total_vec64 = vocab / 64;
        int vidx = lid;
        if (vidx < total_vec64) {
          const int base_id = vidx * 64;
          load_chunk64_pair32<LogitT>(row_logits + base_id, top_v0, top_v1);
          top_i0 = lanes32 + base_id;
          top_i1 = lanes32 + (base_id + 32);
          pick_extreme_half32<true>(top_v0, top_v1, top_i0, top_i1, -1, min_v, worst_i, worst_half,
                                    worst_mask);
          vidx += kThreads;
        }
        for (; vidx < total_vec64; vidx += kThreads) {
          const int base_id = vidx * 64;
          esimd::simd<float, 32> c0, c1;
          load_chunk64_pair32<LogitT>(row_logits + base_id, c0, c1);
          top64_merge_chunk32(c0, base_id, nullptr, top_v0, top_v1, top_i0, top_i1, min_v, worst_i,
                              worst_half, worst_mask);
          top64_merge_chunk32(c1, base_id + 32, nullptr, top_v0, top_v1, top_i0, top_i1, min_v,
                              worst_i, worst_half, worst_mask);
        }
        if (lid == 0) {
          for (int id = total_vec64 * 64; id < vocab; ++id) {
            top64_insert(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half, worst_mask,
                         static_cast<float>(row_logits[id]), id);
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        slm_store_top64(kSlmValsOff + my_off, kSlmIdsOff + my_off, top_v0, top_v1, top_i0, top_i1);
        esimd::barrier();
        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            for (int half = 0; half < 2; ++half) {
              const uint32_t h_off = peer_off + static_cast<uint32_t>(half * 32) * sizeof(float);
              const auto pv = esimd::slm_block_load<float, 32>(kSlmValsOff + h_off);
              const auto pi = esimd::slm_block_load<int32_t, 32>(kSlmIdsOff + h_off);
              top64_merge_chunk32(pv, 0, &pi, top_v0, top_v1, top_i0, top_i1, min_v, worst_i,
                                  worst_half, worst_mask);
            }
            slm_store_top64(kSlmValsOff + my_off, kSlmIdsOff + my_off, top_v0, top_v1, top_i0,
                            top_i1);
          }
          esimd::barrier();
        }

        if (lid == 0) {
          const int32_t sentinel_id = vocab + 1;
          for (int k = 0; k < kK; ++k) {
            float best_v = kNegInf;
            int32_t best_i = sentinel_id;
            int best_half = 0;
            esimd::simd_mask<32> pick;
            pick_extreme_half32<false>(top_v0, top_v1, top_i0, top_i1, sentinel_id, best_v, best_i,
                                       best_half, pick);
            if (best_half == 0) {
              top_v0.merge(kNegInf, pick);
              top_i0.merge(sentinel_id, pick);
            } else {
              top_v1.merge(kNegInf, pick);
              top_i1.merge(sentinel_id, pick);
            }
            esimd::slm_block_store<float, 1>(kSlmValsOff + static_cast<uint32_t>(k) * sizeof(float),
                                             esimd::simd<float, 1>(best_v));
            esimd::slm_block_store<int32_t, 1>(
                kSlmIdsOff + static_cast<uint32_t>(k) * sizeof(int32_t),
                esimd::simd<int32_t, 1>(best_i < vocab ? best_i : -1));
          }
          const size_t out_off = static_cast<size_t>(row) * kK;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t hb = static_cast<uint32_t>(h * 32) * sizeof(float);
            esimd::block_store<float, 32>(d_topk_vals + out_off + h * 32,
                                          esimd::slm_block_load<float, 32>(kSlmValsOff + hb));
            esimd::block_store<int32_t, 32>(d_topk_ids + out_off + h * 32,
                                            esimd::slm_block_load<int32_t, 32>(kSlmIdsOff + hb));
          }
        }
      });
}

template <typename LogitT>
ESIMD_INLINE void dflash2_topk16_stage1_body(sycl::nd_item<2> item, const LogitT* logits, int vocab,
                                             float* scratch_vals, int32_t* scratch_ids) {
  constexpr int kK = kDFlash2TopK;
  constexpr int kBlocks = kDFlash2TopKBlocks;
  constexpr int kThreads = 16;
  constexpr uint32_t kSlmValsOff = 0u;
  constexpr uint32_t kSlmIdsOff = static_cast<uint32_t>(kThreads * kK) * sizeof(float);
  constexpr uint32_t kSlmBytes =
      kSlmIdsOff + static_cast<uint32_t>(kThreads * kK) * sizeof(int32_t);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  esimd::slm_init<kSlmBytes>();
  const int row = static_cast<int>(item.get_group(0));
  const int blk = static_cast<int>(item.get_group(1));
  const int lid = static_cast<int>(item.get_local_id(1));
  const LogitT* row_logits = logits + static_cast<size_t>(row) * vocab;

  esimd::simd<float, kK> top_v = kNegInf;
  esimd::simd<int32_t, kK> top_i = vocab;
  float min_v = kNegInf;
  int32_t worst_i = vocab;
  const esimd::simd<int32_t, kK> init_lanes(0, 1);
  esimd::simd_mask<kK> worst_mask = (init_lanes == 0);

  const int total_vec64 = vocab / 64;
  constexpr int kStride = kBlocks * kThreads;
  int vidx = blk * kThreads + lid;
  if (vidx < total_vec64) {
    const int base_id = vidx * 64;
    esimd::simd<float, 64> chunk =
        esimd::block_load<LogitT, 64>(row_logits + base_id, xedeek::esimd_lsc::kLoadStream64);
    top_v = chunk.select<16, 1>(0);
    top_i = init_lanes + base_id;
    top16_find_worst(top_v, top_i, min_v, worst_i, worst_mask);
    for (int q_idx = 1; q_idx < 4; ++q_idx) {
      top16_merge16(chunk.select<16, 1>(q_idx * 16), base_id + q_idx * 16, nullptr, true, top_v,
                    top_i, min_v, worst_i, worst_mask);
    }
    vidx += kStride;
  }
  for (; vidx < total_vec64; vidx += kStride) {
    const int base_id = vidx * 64;
    esimd::simd<float, 64> chunk =
        esimd::block_load<LogitT, 64>(row_logits + base_id, xedeek::esimd_lsc::kLoadStream64);
    if (esimd::hmax<float>(chunk) < min_v) continue;
    for (int q_idx = 0; q_idx < 4; ++q_idx) {
      top16_merge16(chunk.select<16, 1>(q_idx * 16), base_id + q_idx * 16, nullptr, true, top_v,
                    top_i, min_v, worst_i, worst_mask);
    }
  }
  if (blk == 0 && lid == 0) {
    for (int id = total_vec64 * 64; id < vocab; ++id) {
      top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(row_logits[id]),
                   id);
    }
  }
  top16_slm_tree_reduce(lid, kSlmValsOff, kSlmIdsOff, top_v, top_i, min_v, worst_i, worst_mask);
  if (lid == 0) {
    const size_t dst_off = (static_cast<size_t>(row) * kBlocks + blk) * kK;
    esimd::block_store<float, kK>(scratch_vals + dst_off, top_v);
    esimd::block_store<int32_t, kK>(scratch_ids + dst_off, top_i);
  }
}

ESIMD_INLINE void dflash2_topk16_stage2_body(sycl::nd_item<2> item, float* scratch_vals,
                                             int32_t* scratch_ids, int vocab,
                                             const uint32_t* draft_vocab_map, float* out_vals,
                                             int32_t* out_ids) {
  constexpr int kK = kDFlash2TopK;
  constexpr int kBlocks = kDFlash2TopKBlocks;
  constexpr int kThreads = 16;
  constexpr uint32_t kSlmValsOff = 0u;
  constexpr uint32_t kSlmIdsOff = static_cast<uint32_t>(kThreads * kK) * sizeof(float);
  constexpr uint32_t kSlmBytes =
      kSlmIdsOff + static_cast<uint32_t>(kThreads * kK) * sizeof(int32_t);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  esimd::slm_init<kSlmBytes>();
  const int row = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(1));
  const size_t row_base = static_cast<size_t>(row) * kBlocks * kK;
  esimd::simd<float, kK> top_v =
      esimd::block_load<float, kK>(scratch_vals + row_base + static_cast<size_t>(lid) * kK);
  esimd::simd<int32_t, kK> top_i =
      esimd::block_load<int32_t, kK>(scratch_ids + row_base + static_cast<size_t>(lid) * kK);
  float min_v = kNegInf;
  int32_t worst_i = vocab;
  esimd::simd_mask<kK> worst_mask;
  top16_find_worst(top_v, top_i, min_v, worst_i, worst_mask);

  for (int b_off = kThreads; b_off < kBlocks; b_off += kThreads) {
    const auto pv2 = esimd::block_load<float, kK>(scratch_vals + row_base +
                                                  static_cast<size_t>(lid + b_off) * kK);
    const auto pi2 = esimd::block_load<int32_t, kK>(scratch_ids + row_base +
                                                    static_cast<size_t>(lid + b_off) * kK);
    top16_merge16(pv2, 0, &pi2, true, top_v, top_i, min_v, worst_i, worst_mask);
  }
  top16_slm_tree_reduce(lid, kSlmValsOff, kSlmIdsOff, top_v, top_i, min_v, worst_i, worst_mask);
  if (lid == 0) {
    for (int i = 0; i < kK - 1; ++i) {
      int best = i;
      float best_v = static_cast<float>(top_v[i]);
      int32_t best_i = static_cast<int32_t>(top_i[i]);
      for (int j = i + 1; j < kK; ++j) {
        const float vj = static_cast<float>(top_v[j]);
        const int32_t ij = static_cast<int32_t>(top_i[j]);
        if (vj > best_v || (vj == best_v && ij < best_i)) {
          best = j;
          best_v = vj;
          best_i = ij;
        }
      }
      if (best != i) {
        const float tmp_v = static_cast<float>(top_v[i]);
        const int32_t tmp_i = static_cast<int32_t>(top_i[i]);
        top_v[i] = best_v;
        top_i[i] = best_i;
        top_v[best] = tmp_v;
        top_i[best] = tmp_i;
      }
    }
    if (draft_vocab_map != nullptr) {
      for (int i = 0; i < kK; ++i) {
        top_i[i] = static_cast<int32_t>(draft_vocab_map[static_cast<int32_t>(top_i[i])]);
      }
    }
    const size_t out_off = static_cast<size_t>(row) * kK;
    esimd::block_store<float, kK>(out_vals + out_off, top_v);
    esimd::block_store<int32_t, kK>(out_ids + out_off, top_i);
  }
}

template <int kThreadsPerRow, int kMaxChunks>
ESIMD_INLINE void dflash2_rmsnorm_slm_store(const esimd::simd<float, 64>& rf0,
                                            const esimd::simd<float, 64>& wf0,
                                            const esimd::simd<float, 64>& rf1,
                                            const esimd::simd<float, 64>& wf1, bool has0, bool has1,
                                            int lid, float inv_hidden, float eps,
                                            sycl::half* o_row) {
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;
  float local_sq = 0.0f;
  if (has0) {
    esimd::simd<float, 64> sq = rf0 * rf0;
    if constexpr (kMaxChunks == 2) {
      if (has1) sq += rf1 * rf1;
    }
    local_sq = esimd::reduce<float>(sq, std::plus<>{});
  }
  esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * sizeof(float), local_sq);
  esimd::barrier();
  const auto all_sq = esimd::slm_block_load<float, kThreadsPerRow>(0u);
  const float inv_rms =
      esimd::rsqrt(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps);
  if (has0) {
    esimd::block_store<sycl::half, 64>(
        o_row + lid * 64, esimd::simd<sycl::half, 64>((rf0 * inv_rms) * wf0), kStoreProps);
  }
  if constexpr (kMaxChunks == 2) {
    if (has1) {
      esimd::block_store<sycl::half, 64>(o_row + (lid + kThreadsPerRow) * 64,
                                         esimd::simd<sycl::half, 64>((rf1 * inv_rms) * wf1),
                                         kStoreProps);
    }
  }
}

template <int kThreadsPerRow, int kMaxChunks>
sycl::event launch_dflash2_rmsnorm_f32_to_f16_fast(sycl::queue& q, const float* x_f32,
                                                   const float* weight, sycl::half* out_f16, int m,
                                                   int hidden, float eps) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreadsPerRow),
                                          sycl::range<2>(1, kThreadsPerRow)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kSlmBytes>();
                          const int row = static_cast<int>(item.get_group(0));
                          const int lid = static_cast<int>(item.get_local_id(1));
                          const float* x_row = x_f32 + static_cast<size_t>(row) * hidden;
                          sycl::half* o_row = out_f16 + static_cast<size_t>(row) * hidden;
                          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
                          esimd::simd<float, 64> xf0 = 0.0f, wf0 = 0.0f, xf1 = 0.0f, wf1 = 0.0f;
                          const bool has0 = (lid < chunks);
                          const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks);
                          if (has0) {
                            xf0 = esimd::block_load<float, 64>(x_row + lid * 64, kLoadProps);
                            wf0 = esimd::block_load<float, 64>(weight + lid * 64, kLoadProps);
                          }
                          if constexpr (kMaxChunks == 2) {
                            if (has1) {
                              const int c1 = lid + kThreadsPerRow;
                              xf1 = esimd::block_load<float, 64>(x_row + c1 * 64, kLoadProps);
                              wf1 = esimd::block_load<float, 64>(weight + c1 * 64, kLoadProps);
                            }
                          }
                          dflash2_rmsnorm_slm_store<kThreadsPerRow, kMaxChunks>(
                              xf0, wf0, xf1, wf1, has0, has1, lid, inv_hidden, eps, o_row);
                        });
}

// Unified device body for `fused_rmsnorm_conv_prep` (kInlineRms=true) and
// `fused_conv_proj_prep` (kInlineRms=false).
template <int M_TILE, bool kInlineRms>
ESIMD_INLINE void dflash2_conv_prep_body(sycl::nd_item<1> item, int ng_tiles, int hidden,
                                         int chunks64, const float* residual_f32, float inv_hidden,
                                         float eps, int num_k_groups, const sycl::half* norm_x,
                                         const uint32_t* conv_proj_w, const float* norm_w,
                                         const sycl::half* conv_proj_s, int num_groups,
                                         sycl::half* out_delta_kernels, const sycl::half* conv_base,
                                         bool write_norm, sycl::half* out_norm_f16,
                                         sycl::half* out_conv_f16) {
  constexpr int kG = kDFlash2ConvGroupSize;
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 16;
  constexpr int kLocal = 2 * kSplitK;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmRmsOff = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kSlmDeltaOff =
      kInlineRms ? (kSlmRmsOff + 8u * 64u * sizeof(float)) : kSlmRmsOff;
  constexpr uint32_t kSlmBytes = kSlmDeltaOff + 2u * 8u * 16u * sizeof(float);

  esimd::slm_init<kSlmBytes>();
  const int wg = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int role = wg / ng_tiles;
  const int gt = wg % ng_tiles;
  const bool active_split = (role == 0) || (lid < kSplitK);
  const int local_tap = lid / kSplitK;
  const int s = lid % kSplitK;
  const int tap_idx = (role == 0) ? local_tap : (role + 1);
  const int nt = tap_idx * ng_tiles + gt;

  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;
  const size_t h_sz = static_cast<size_t>(hidden);

  float inv_r[M_TILE];
  if constexpr (kInlineRms) {
    for (int ch = lid; ch < 64; ch += kLocal) {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        float sq = 0.0f;
        if (ch < chunks64) {
          auto rf = esimd::block_load<float, 64>(
              residual_f32 + static_cast<size_t>(r) * h_sz + ch * 64, kActProps);
          esimd::simd<float, 64> sq_vec = rf * rf;
          for (int extra = ch + 64; extra < chunks64; extra += 64) {
            const auto rf2 = esimd::block_load<float, 64>(
                residual_f32 + static_cast<size_t>(r) * h_sz + extra * 64, kActProps);
            sq_vec += rf2 * rf2;
          }
          sq = esimd::reduce<float>(sq_vec, std::plus<>{});
        }
        esimd::slm_scalar_store<float>(kSlmRmsOff + static_cast<uint32_t>((r * 64 + ch) * 4), sq);
      }
    }
    esimd::barrier();
    auto finish_inv_rms = [&](auto n_tag) SYCL_ESIMD_FUNCTION {
      constexpr int kN = decltype(n_tag)::value;
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        const auto all_sq =
            esimd::slm_block_load<float, kN>(kSlmRmsOff + static_cast<uint32_t>(r * 64 * 4));
        inv_r[r] = esimd::rsqrt(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps);
      }
    };
    if (hidden <= 2048) {
      finish_inv_rms(std::integral_constant<int, 32>{});
    } else {
      finish_inv_rms(std::integral_constant<int, 64>{});
    }
  }

  const int kg_begin = active_split ? ((s * num_k_groups) / kSplitK) : 0;
  const int kg_end = active_split ? (((s + 1) * num_k_groups) / kSplitK) : 0;
  const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;

  if constexpr (!kInlineRms && M_TILE == 1) {
    esimd::simd<float, kTileN> total_acc = 0.0f;
    if (kg_begin < kg_end) {
      const size_t tile_w_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * 256u;
      const size_t tile_s_base =
          static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        const sycl::half* x_ptr = norm_x + static_cast<size_t>(kg) * kGroup;
        const uint32_t* w_ptr = conv_proj_w + tile_w_base + static_cast<size_t>(kg) * 256u;
        esimd::simd<float, kTileN> grp0 = 0.0f, grp1 = 0.0f;
        for (int chunk = 0; chunk < 4; ++chunk) {
          auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          const esimd::simd<float, 32> xf =
              esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
#pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
            const esimd::simd<uint32_t, kTileN> p_hi = p >> 16;
            constexpr uint32_t kMasks[4] = {0x0000000Fu, 0x000000F0u, 0x00000F00u, 0x0000F000u};
            constexpr uint32_t kExps[4] = {0x4B000000u, 0x49000000u, 0x47000000u, 0x45000000u};
            constexpr float kBiases[4] = {8388616.0f, 524296.0f, 32776.0f, 2056.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              esimd::simd<uint32_t, kTileN> blo = (p & kMasks[j]) | kExps[j];
              esimd::simd<uint32_t, kTileN> bhi = (p_hi & kMasks[j]) | kExps[j];
              grp0 +=
                  (blo.bit_cast_view<float>() - kBiases[j]) * static_cast<float>(xf[sub * 8 + j]);
              grp1 += (bhi.bit_cast_view<float>() - kBiases[j]) *
                      static_cast<float>(xf[sub * 8 + j + 4]);
            }
          }
        }
        const esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
            conv_proj_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
        total_acc += (grp0 + grp1) * sf;
      }
    }
    esimd::slm_block_store<float, 16>(my_base, total_acc);
  } else {
    esimd::simd<float, M_TILE * 8> acc0 = 0.0f, acc1 = 0.0f;
    if (kg_begin < kg_end) {
      const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
      const size_t tile_w_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * 256u;
      const size_t tile_s_base =
          static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        esimd::simd<float, M_TILE * 8> grp0 = 0.0f, grp1 = 0.0f;
        const uint32_t* w_ptr = conv_proj_w + tile_w_base + static_cast<size_t>(kg) * 256u;
        for (int chunk = 0; chunk < 4; ++chunk) {
          const size_t k_off = static_cast<size_t>(kg * kGroup + chunk * 32);
          auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          [[maybe_unused]] esimd::simd<float, 32> nw;
          if constexpr (kInlineRms) nw = esimd::block_load<float, 32>(norm_w + k_off, kActProps);
          esimd::simd<sycl::half, M_TILE * 16> A0, A1;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::simd<sycl::half, 32> xh;
            if constexpr (kInlineRms) {
              const auto rf = esimd::block_load<float, 32>(
                  residual_f32 + static_cast<size_t>(r) * h_sz + k_off, kActProps);
              xh = (rf * inv_r[r]) * nw;
            } else {
              xh = esimd::block_load<sycl::half, 32>(norm_x + static_cast<size_t>(r) * h_sz + k_off,
                                                     kActProps);
            }
            A0.template select<16, 1>(r * 16) = xh.template select<16, 1>(0);
            A1.template select<16, 1>(r * 16) = xh.template select<16, 1>(16);
          }
          esimd::simd<sycl::half, 128> B0, B1;
          esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(0), kBias, B0, B1);
          grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A0);
          grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A0);
          esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(32), kBias, B0, B1);
          grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A1);
          grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A1);
        }
        auto sh = esimd::block_load<sycl::half, 16>(
            conv_proj_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
        const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
        const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          acc0.template select<8, 1>(r * 8) += grp0.template select<8, 1>(r * 8) * s0;
          acc1.template select<8, 1>(r * 8) += grp1.template select<8, 1>(r * 8) * s1;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::simd<float, 16> out_f;
      out_f.select<8, 1>(0) = acc0.template select<8, 1>(r * 8);
      out_f.select<8, 1>(8) = acc1.template select<8, 1>(r * 8);
      esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes, out_f);
    }
  }
  esimd::barrier();

  if (active_split && s < M_TILE) {
    const int r = s;
    const uint32_t tap_slm_base = static_cast<uint32_t>(local_tap * kSplitK) * kThreadSlmBytes +
                                  static_cast<uint32_t>(r) * kRowBytes;
    esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(tap_slm_base);
#pragma unroll
    for (int ks = 1; ks < kSplitK; ++ks) {
      sum += esimd::slm_block_load<float, 16>(tap_slm_base +
                                              static_cast<uint32_t>(ks) * kThreadSlmBytes);
    }
    const esimd::simd<sycl::half, 16> dh(sum);
    const size_t delta_off = static_cast<size_t>(r) * static_cast<size_t>(4 * num_groups) +
                             static_cast<size_t>(tap_idx * num_groups + gt * kTileN);
    esimd::block_store<sycl::half, 16>(out_delta_kernels + delta_off, dh, kStoreProps);
    if (role == 0) {
      esimd::slm_block_store<float, 16>(
          kSlmDeltaOff + static_cast<uint32_t>((local_tap * M_TILE + r) * kRowBytes),
          esimd::simd<float, 16>(dh));
    }
  }
  if (role != 0) return;
  esimd::barrier();
  if (lid >= kTileN) return;

  const size_t c = static_cast<size_t>((gt * kTileN + lid) * kG);
  const esimd::simd<float, kG> b0 = esimd::block_load<sycl::half, kG>(conv_base + c, kActProps);
  const esimd::simd<float, kG> b1 =
      esimd::block_load<sycl::half, kG>(conv_base + h_sz + c, kActProps);
  [[maybe_unused]] esimd::simd<float, kG> nw;
  if constexpr (kInlineRms) nw = esimd::block_load<float, kG>(norm_w + c, kActProps);

  esimd::simd<float, kG> x_prev = 0.0f;
  for (int t = 0; t < M_TILE; ++t) {
    const size_t row_off = static_cast<size_t>(t) * h_sz + c;
    esimd::simd<float, kG> x_cur;
    if constexpr (kInlineRms) {
      const auto rf = esimd::block_load<float, kG>(residual_f32 + row_off, kActProps);
      const esimd::simd<sycl::half, kG> xh((rf * inv_r[t]) * nw);
      if (write_norm) esimd::block_store<sycl::half, kG>(out_norm_f16 + row_off, xh, kStoreProps);
      x_cur = xh;
    } else {
      x_cur = esimd::block_load<sycl::half, kG>(norm_x + row_off, kActProps);
    }
    const float d0 = esimd::slm_scalar_load<float>(
        kSlmDeltaOff + static_cast<uint32_t>((0 * M_TILE + t) * kTileN + lid) * sizeof(float));
    const float d1 = esimd::slm_scalar_load<float>(
        kSlmDeltaOff + static_cast<uint32_t>((1 * M_TILE + t) * kTileN + lid) * sizeof(float));
    esimd::simd<float, kG> y = (b0 + d0) * x_cur;
    if (t > 0) y += (b1 + d1) * x_prev;
    esimd::block_store<sycl::half, kG>(out_conv_f16 + row_off, esimd::simd<sycl::half, kG>(y),
                                       kStoreProps);
    x_prev = x_cur;
  }
}

template <int M_TILE>
sycl::event launch_dflash2_fused_rmsnorm_conv_prep_impl(
    sycl::queue& q, const float* residual_f32, const float* norm_w, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int hidden, float eps, sycl::half* out_norm_f16) {
  static_assert(M_TILE >= 1 && M_TILE <= 8);
  constexpr int kLocal = 32;
  const int num_groups = hidden / kDFlash2ConvGroupSize;
  const int ng_tiles = num_groups / W4A16G128Spec::kTileN;
  const int total_wgs = 3 * ng_tiles;
  const int num_k_groups = hidden / W4A16G128Spec::kGroupSize;
  const int chunks64 = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const bool write_norm = (out_norm_f16 != nullptr);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          dflash2_conv_prep_body<M_TILE, true>(
                              item, ng_tiles, hidden, chunks64, residual_f32, inv_hidden, eps,
                              num_k_groups, nullptr, conv_proj_w, norm_w, conv_proj_s, num_groups,
                              out_delta_kernels, conv_base, write_norm, out_norm_f16, out_conv_f16);
                        });
}

template <int M_TILE>
sycl::event launch_dflash2_fused_conv_proj_prep_impl(sycl::queue& q, const sycl::half* norm_x,
                                                     const sycl::half* conv_base,
                                                     const uint32_t* conv_proj_w,
                                                     const sycl::half* conv_proj_s,
                                                     sycl::half* out_delta_kernels,
                                                     sycl::half* out_conv_f16, int hidden) {
  static_assert(M_TILE >= 1 && M_TILE <= 8);
  constexpr int kLocal = 32;
  const int num_groups = hidden / kDFlash2ConvGroupSize;
  const int ng_tiles = num_groups / W4A16G128Spec::kTileN;
  const int total_wgs = 3 * ng_tiles;
  const int num_k_groups = hidden / W4A16G128Spec::kGroupSize;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          const int ngt = ng_tiles;
                          const int hid = hidden;
                          const int nkg = num_k_groups;
                          const sycl::half* nx = nullptr;
                          const uint32_t* cw = nullptr;
                          if constexpr (M_TILE == 1) {
                            nx = norm_x;
                            cw = conv_proj_w;
                          } else {
                            cw = conv_proj_w;
                            nx = norm_x;
                          }
                          dflash2_conv_prep_body<M_TILE, false>(
                              item, ngt, hid, 0, nullptr, 0.0f, 0.0f, nkg, nx, cw, nullptr,
                              conv_proj_s, num_groups, out_delta_kernels, conv_base, false, nullptr,
                              out_conv_f16);
                        });
}

ESIMD_INLINE esimd::simd<float, 64> load_delta_broadcast64(const sycl::half* delta_kernels,
                                                           size_t base_off) {
  esimd::simd<float, 64> d_vec;
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    d_vec.select<16, 1>(sub * 16) = static_cast<float>(delta_kernels[base_off + sub]);
  }
  return d_vec;
}

template <bool HAS_CONV>
ESIMD_INLINE esimd::simd<float, 64> finish_conv_chunk64(const sycl::half* x_in,
                                                        const sycl::half* base_kernel_finish,
                                                        const sycl::half* delta_kernels,
                                                        float* residual_f32, int t, int ch,
                                                        size_t h_sz, size_t ng_sz) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  const size_t c = static_cast<size_t>(ch * 64);
  const size_t row_off = static_cast<size_t>(t) * h_sz + c;
  const esimd::simd<float, 64> x_cur =
      esimd::block_load<sycl::half, 64>(x_in + row_off, kLoadProps);
  esimd::simd<float, 64> y = x_cur;
  if constexpr (HAS_CONV) {
    const esimd::simd<float, 64> b0 =
        esimd::block_load<sycl::half, 64>(base_kernel_finish + c, kLoadProps);
    const size_t d_row = static_cast<size_t>(t) * (4u * ng_sz) + static_cast<size_t>(ch * 4);
    y = (b0 + load_delta_broadcast64(delta_kernels, d_row + 2u * ng_sz)) * x_cur;
    if (t > 0) {
      const esimd::simd<float, 64> x_prev = esimd::block_load<sycl::half, 64>(
          x_in + static_cast<size_t>(t - 1) * h_sz + c, kLoadProps);
      const esimd::simd<float, 64> b1 =
          esimd::block_load<sycl::half, 64>(base_kernel_finish + h_sz + c, kLoadProps);
      y += (b1 + load_delta_broadcast64(delta_kernels, d_row + 3u * ng_sz)) * x_prev;
    }
  }
  const esimd::simd<float, 64> r_new =
      esimd::block_load<float, 64>(residual_f32 + row_off, kLoadProps) + y;
  esimd::block_store<float, 64>(residual_f32 + row_off, r_new, xedeek::esimd_lsc::kStoreWb32);
  return r_new;
}

template <int kThreadsPerRow, int kMaxChunks, bool HAS_CONV>
sycl::event launch_dflash2_fused_conv_finish_rmsnorm_fast(sycl::queue& q, const sycl::half* x_in,
                                                          const sycl::half* base_kernel_finish,
                                                          const sycl::half* delta_kernels,
                                                          float* residual_f32, const float* norm_w,
                                                          sycl::half* out_norm_f16, int block_size,
                                                          int hidden, float eps,
                                                          int norm_row_offset, int eff_norm_rows) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks64 = hidden / 64;
  const int num_groups = hidden / kDFlash2ConvGroupSize;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size), kThreadsPerRow),
                        sycl::range<2>(1, kThreadsPerRow)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int t = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const size_t h_sz = static_cast<size_t>(hidden);
        const size_t ng_sz = static_cast<size_t>(num_groups);
        const bool do_norm = (t >= norm_row_offset) && (t < norm_row_offset + eff_norm_rows);

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        const bool has0 = (lid < chunks64);
        const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks64);
        esimd::simd<float, 64> rf0 = 0.0f, wf0 = 0.0f, rf1 = 0.0f, wf1 = 0.0f;
        if (has0) {
          rf0 = finish_conv_chunk64<HAS_CONV>(x_in, base_kernel_finish, delta_kernels, residual_f32,
                                              t, lid, h_sz, ng_sz);
          if (do_norm) wf0 = esimd::block_load<float, 64>(norm_w + lid * 64, kLoadProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            rf1 = finish_conv_chunk64<HAS_CONV>(x_in, base_kernel_finish, delta_kernels,
                                                residual_f32, t, c1, h_sz, ng_sz);
            if (do_norm) wf1 = esimd::block_load<float, 64>(norm_w + c1 * 64, kLoadProps);
          }
        }
        if (!do_norm) return;
        const float ih = inv_hidden;
        const float ep = eps;
        sycl::half* o_row = out_norm_f16 + static_cast<size_t>(t - norm_row_offset) * h_sz;
        dflash2_rmsnorm_slm_store<kThreadsPerRow, kMaxChunks>(rf0, wf0, rf1, wf1, has0, has1, lid,
                                                              ih, ep, o_row);
      });
}

template <int... Vals, typename Fn>
inline sycl::event dispatch_1_to_8(int val, Fn&& fn) {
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

sycl::event launch_dflash2_topk_candidates(sycl::queue& q, const float* logits, float* out_vals,
                                           int32_t* out_ids, const uint32_t* draft_vocab_map,
                                           float* scratch_vals, int32_t* scratch_ids,
                                           int block_size, int vocab,
                                           sycl::event* stage1_event_out) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || vocab < kDFlash2TopK ||
      logits == nullptr || out_vals == nullptr || out_ids == nullptr || scratch_vals == nullptr ||
      scratch_ids == nullptr) {
    throw std::invalid_argument("launch_dflash2_topk_candidates: invalid arguments");
  }
  constexpr int kThreads = 16;
  sycl::event ev1 = q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size),
                                       static_cast<size_t>(kDFlash2TopKBlocks) * kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        dflash2_topk16_stage1_body<float>(item, logits, vocab, scratch_vals, scratch_ids);
      });
  if (stage1_event_out != nullptr) *stage1_event_out = ev1;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size), kThreads),
                                          sycl::range<2>(1, kThreads)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          dflash2_topk16_stage2_body(item, scratch_vals, scratch_ids, vocab,
                                                     draft_vocab_map, out_vals, out_ids);
                        });
}

sycl::event launch_dflash2_rmsnorm_f32_to_f16(sycl::queue& q, const float* x_f32,
                                              const float* weight, sycl::half* out_f16, int m,
                                              int hidden, float eps) {
  if (m <= 0 || hidden < 64 || (hidden % 32) != 0) {
    throw std::invalid_argument("launch_dflash2_rmsnorm_f32_to_f16: invalid m or hidden");
  }
  if ((hidden % 64) == 0 && hidden <= 8192 && (reinterpret_cast<uintptr_t>(x_f32) % 32u) == 0u &&
      (reinterpret_cast<uintptr_t>(weight) % 32u) == 0u &&
      (reinterpret_cast<uintptr_t>(out_f16) % 32u) == 0u) {
    if (hidden <= 2048) {
      return launch_dflash2_rmsnorm_f32_to_f16_fast<32, 1>(q, x_f32, weight, out_f16, m, hidden,
                                                           eps);
    }
    if (hidden <= 4096) {
      return launch_dflash2_rmsnorm_f32_to_f16_fast<64, 1>(q, x_f32, weight, out_f16, m, hidden,
                                                           eps);
    }
    return launch_dflash2_rmsnorm_f32_to_f16_fast<64, 2>(q, x_f32, weight, out_f16, m, hidden, eps);
  }
  throw std::invalid_argument(
      "launch_dflash2_rmsnorm_f32_to_f16 requires hidden%64==0, hidden<=8192, and 32B alignment");
}

sycl::event launch_dflash2_kv_append(sycl::queue& q, const sycl::half* kv_in, const float* k_norm,
                                     const float* rope_lo, const float* rope_hi, sycl::half* k_ctx,
                                     sycl::half* v_ctx, int m, int pos_start, int n_kv_heads,
                                     int kv_ring_cap, float rms_eps) {
  if (m <= 0 || n_kv_heads <= 0 || kv_ring_cap < 0) {
    throw std::invalid_argument("launch_dflash2_kv_append: invalid m, n_kv_heads, or kv_ring_cap");
  }
  const int kv_dim = n_kv_heads * kHeadDim;
  const int ring_mask =
      (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0) ? (kv_ring_cap - 1) : 0;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(n_kv_heads)),
                        sycl::range<2>(1, 1)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(item.get_group(0));
        const int kvh = static_cast<int>(item.get_group(1));
        const int logical_pos = pos_start + row;
        const int phys_pos = ring_wrap_pos(logical_pos, ring_mask, kv_ring_cap);
        const size_t in_base = static_cast<size_t>(row) * (2u * kv_dim);
        const size_t head_off = static_cast<size_t>(kvh) * kHeadDim;
        const size_t dst_off = (static_cast<size_t>(phys_pos) * n_kv_heads + kvh) * kHeadDim;

        esimd::simd<float, kHalfDim> k0, k1;
        load_head128_f32(kv_in + in_base + head_off, k0, k1);
        apply_optional_rmsnorm_rope_factored(k0, k1, k_norm, rope_lo, rope_hi, logical_pos,
                                             rms_eps);
        store_head128_f16(k_ctx + dst_off, k0, k1);

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
        const sycl::half* v_src = kv_in + in_base + kv_dim + head_off;
        esimd::block_store<sycl::half, kHalfDim>(
            v_ctx + dst_off, esimd::block_load<sycl::half, kHalfDim>(v_src, kLoadProps),
            kStoreProps);
        esimd::block_store<sycl::half, kHalfDim>(
            v_ctx + dst_off + kHalfDim,
            esimd::block_load<sycl::half, kHalfDim>(v_src + kHalfDim, kLoadProps), kStoreProps);
      });
}

sycl::event launch_dflash2_topk_candidates_f16(sycl::queue& q, const sycl::half* logits_f16,
                                               float* out_vals, int32_t* out_ids,
                                               const uint32_t* draft_vocab_map, float* scratch_vals,
                                               int32_t* scratch_ids, int block_size, int vocab) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || vocab < kDFlash2TopK ||
      logits_f16 == nullptr || out_vals == nullptr || out_ids == nullptr ||
      scratch_vals == nullptr || scratch_ids == nullptr) {
    throw std::invalid_argument("launch_dflash2_topk_candidates_f16: invalid arguments");
  }
  constexpr int kThreads = 16;
  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size),
                                       static_cast<size_t>(kDFlash2TopKBlocks) * kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        dflash2_topk16_stage1_body<sycl::half>(item, logits_f16, vocab, scratch_vals, scratch_ids);
      });
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size), kThreads),
                                          sycl::range<2>(1, kThreads)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          dflash2_topk16_stage2_body(item, scratch_vals, scratch_ids, vocab,
                                                     draft_vocab_map, out_vals, out_ids);
                        });
}

sycl::event launch_dflash2_selector_gates(sycl::queue& q, const sycl::half* final_hidden,
                                          const sycl::half* h_proj, float* out_gates, int steps,
                                          int rank, int hidden) {
  if (steps <= 0 || steps > kDFlash2MaxBlock || rank <= 0 || hidden < 64 || (hidden % 64) != 0) {
    throw std::invalid_argument("launch_dflash2_selector_gates: invalid args");
  }
  constexpr int kLocal = 16;
  const int global_r = ((rank + kLocal - 1) / kLocal) * kLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(global_r)), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_global_linear_id());
        if (r >= rank) return;
        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        const sycl::half* w_row = h_proj + static_cast<size_t>(r) * hidden;
        esimd::simd<float, kDFlash2MaxBlock> acc = 0.0f;
        for (int c = 0; c < hidden; c += 64) {
          const esimd::simd<float, 64> w = esimd::block_load<sycl::half, 64>(w_row + c, kLoadProps);
          for (int t = 0; t < steps; ++t) {
            const esimd::simd<float, 64> x = esimd::block_load<sycl::half, 64>(
                final_hidden + static_cast<size_t>(t) * hidden + c, kLoadProps);
            acc[t] = acc[t] + esimd::reduce<float>(w * x, std::plus<>{});
          }
        }
        for (int t = 0; t < steps; ++t) out_gates[static_cast<size_t>(t) * rank + r] = acc[t];
      });
}

sycl::event launch_gpu_topk64_logits_f16(sycl::queue& q, const sycl::half* d_logits_f16,
                                         float* d_topk_vals, int32_t* d_topk_ids, int m,
                                         int vocab) {
  return launch_gpu_topk64_logits_impl<sycl::half>(q, d_logits_f16, d_topk_vals, d_topk_ids, m,
                                                   vocab);
}

sycl::event launch_gpu_topk64_logits_f32(sycl::queue& q, const float* d_logits_f32,
                                         float* d_topk_vals, int32_t* d_topk_ids, int m,
                                         int vocab) {
  return launch_gpu_topk64_logits_impl<float>(q, d_logits_f32, d_topk_vals, d_topk_ids, m, vocab);
}

sycl::event launch_dflash2_fused_conv_proj_prep(
    sycl::queue& q, const sycl::half* norm_x, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int block_size, int hidden) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || hidden < 64 || (hidden % 64) != 0 ||
      norm_x == nullptr || conv_base == nullptr || conv_proj_w == nullptr ||
      conv_proj_s == nullptr || out_delta_kernels == nullptr || out_conv_f16 == nullptr) {
    throw std::invalid_argument("launch_dflash2_fused_conv_proj_prep: invalid arguments");
  }
  if (block_size <= 8 && (hidden % 256) == 0) {
    return dispatch_1_to_8<1, 2, 3, 4, 5, 6, 7, 8>(block_size, [&](auto mt) {
      return launch_dflash2_fused_conv_proj_prep_impl<decltype(mt)::value>(
          q, norm_x, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels, out_conv_f16, hidden);
    });
  }
  throw std::invalid_argument(
      "launch_dflash2_fused_conv_proj_prep: requires block_size <= 8 and hidden % 128 == 0");
}

sycl::event launch_dflash2_fused_rmsnorm_conv_prep(
    sycl::queue& q, const float* residual_f32, const float* norm_w, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int block_size, int hidden, float eps, sycl::half* out_norm_f16) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || hidden < 64 || (hidden % 64) != 0 ||
      residual_f32 == nullptr || norm_w == nullptr || out_conv_f16 == nullptr) {
    throw std::invalid_argument("launch_dflash2_fused_rmsnorm_conv_prep: invalid arguments");
  }
  if (conv_base == nullptr || conv_proj_w == nullptr || conv_proj_s == nullptr) {
    sycl::event ev = launch_dflash2_rmsnorm_f32_to_f16(q, residual_f32, norm_w, out_conv_f16,
                                                       block_size, hidden, eps);
    if (out_norm_f16 != nullptr && out_norm_f16 != out_conv_f16) {
      ev = q.memcpy(
          out_norm_f16, out_conv_f16,
          static_cast<size_t>(block_size) * static_cast<size_t>(hidden) * sizeof(sycl::half));
    }
    return ev;
  }
  if (out_delta_kernels == nullptr) {
    throw std::invalid_argument(
        "launch_dflash2_fused_rmsnorm_conv_prep: out_delta_kernels required");
  }
  if (out_norm_f16 != nullptr && out_norm_f16 != out_conv_f16) {
    launch_dflash2_rmsnorm_f32_to_f16(q, residual_f32, norm_w, out_norm_f16, block_size, hidden,
                                      eps);
    return launch_dflash2_fused_conv_proj_prep(q, out_norm_f16, conv_base, conv_proj_w, conv_proj_s,
                                               out_delta_kernels, out_conv_f16, block_size, hidden);
  }
  if (block_size <= 8 && (hidden % 256) == 0) {
    return dispatch_1_to_8<1, 2, 3, 4, 5, 6, 7, 8>(block_size, [&](auto mt) {
      return launch_dflash2_fused_rmsnorm_conv_prep_impl<decltype(mt)::value>(
          q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
          out_conv_f16, hidden, eps, out_norm_f16);
    });
  }
  throw std::invalid_argument(
      "launch_dflash2_fused_rmsnorm_conv_prep: B>8 or hidden%256!=0 requires distinct "
      "out_norm_f16");
}

sycl::event launch_dflash2_fused_qkv_bidir_attn_dev(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_lo, const float* rope_hi, const sycl::half* k_ctx, const sycl::half* v_ctx,
    sycl::half* attn_out, const int32_t* pos_ctx_dev, int block_size, int n_heads, int n_kv_heads,
    int head_dim, int sliding_window, bool causal_block, int kv_ring_cap, float rms_eps) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || n_heads <= 0 || n_kv_heads <= 0 ||
      (n_heads % n_kv_heads) != 0 || head_dim != kHeadDim || qkv == nullptr ||
      attn_out == nullptr || pos_ctx_dev == nullptr || kv_ring_cap < 0) {
    throw std::invalid_argument("launch_dflash2_fused_qkv_bidir_attn_dev: invalid args");
  }
  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const int eff_window =
      (kv_ring_cap > 0)
          ? ((sliding_window > 0 && sliding_window < kv_ring_cap) ? sliding_window : kv_ring_cap)
          : sliding_window;
  const int ring_mask =
      (kv_ring_cap > 0 && (kv_ring_cap & (kv_ring_cap - 1)) == 0) ? (kv_ring_cap - 1) : 0;

  constexpr int kSplits = 16;
  constexpr uint32_t kOffM = 0u;
  constexpr uint32_t kOffL = kSplits * sizeof(float);
  constexpr uint32_t kOffO = 2u * kSplits * sizeof(float);
  constexpr uint32_t kSlmBytes = kOffO + static_cast<uint32_t>(kSplits * kHeadDim) * sizeof(float);

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(n_heads), static_cast<size_t>(block_size) * kSplits),
          sycl::range<2>(1, kSplits)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int h = static_cast<int>(item.get_group(0));
        const int qb = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kvh = h / gqa_ratio;

        const int pos_start = pos_ctx_dev[0];
        const int ctx_len = pos_ctx_dev[1];
        const int ctx_begin = (eff_window > 0 && ctx_len > eff_window) ? (ctx_len - eff_window) : 0;
        const int ctx_eff = ctx_len - ctx_begin;
        const int total_kv = ctx_eff + (causal_block ? (qb + 1) : block_size);

        esimd::simd<float, kHalfDim> q0, q1;
        load_head128_f32(
            qkv + static_cast<size_t>(qb) * qkv_dim + static_cast<size_t>(h) * kHeadDim, q0, q1);
        apply_optional_rmsnorm_rope_factored(q0, q1, q_norm, rope_lo, rope_hi, pos_start + qb,
                                             rms_eps);
        q0 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(q0)) * inv_sqrt_d;
        q1 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(q1)) * inv_sqrt_d;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kHalfDim> o0 = 0.0f, o1 = 0.0f;

        for (int idx = lid; idx < total_kv; idx += kSplits) {
          esimd::simd<float, kHalfDim> k0, k1, v0, v1;
          if (idx < ctx_eff) {
            const int phys_pos = ring_wrap_pos(ctx_begin + idx, ring_mask, kv_ring_cap);
            const size_t kv_off = (static_cast<size_t>(phys_pos) * n_kv_heads + kvh) * kHeadDim;
            load_head128_f32(k_ctx + kv_off, k0, k1);
            load_head128_f32(v_ctx + kv_off, v0, v1);
          } else {
            const int kb = idx - ctx_eff;
            const sycl::half* kb_row = qkv + static_cast<size_t>(kb) * qkv_dim;
            const size_t k_off = static_cast<size_t>(q_dim) + static_cast<size_t>(kvh) * kHeadDim;
            const size_t v_off = k_off + static_cast<size_t>(kv_dim);
            load_head128_f32(kb_row + k_off, k0, k1);
            apply_optional_rmsnorm_rope_factored(k0, k1, k_norm, rope_lo, rope_hi, pos_start + kb,
                                                 rms_eps);
            k0 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(k0));
            k1 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(k1));
            load_head128_f32(kb_row + v_off, v0, v1);
          }
          const float score = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
          const float new_max = (score > m_max) ? score : m_max;
          const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
          const float p = esimd::exp(score - new_max);
          o0 = o0 * exp_old + v0 * p;
          o1 = o1 * exp_old + v1 * p;
          l_sum = l_sum * exp_old + p;
          m_max = new_max;
        }

        esimd::slm_block_store<float, 1>(kOffM + static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(m_max));
        esimd::slm_block_store<float, 1>(kOffL + static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(l_sum));
        const uint32_t my_o_off = kOffO + static_cast<uint32_t>(lid * kHeadDim) * sizeof(float);
        esimd::slm_block_store<float, kHalfDim>(my_o_off, o0);
        esimd::slm_block_store<float, kHalfDim>(my_o_off + kHalfDim * sizeof(float), o1);
        esimd::barrier();

        constexpr int kSlice = kHeadDim / kSplits;
        const auto m_all = esimd::slm_block_load<float, kSplits>(kOffM);
        const auto l_all = esimd::slm_block_load<float, kSplits>(kOffL);
        const float global_max = esimd::hmax<float>(m_all);
        esimd::simd<float, kSplits> scale_all = esimd::exp(m_all - global_max);
        scale_all.merge(0.0f, l_all <= 0.0f);
        const float global_l = esimd::reduce<float>(l_all * scale_all, std::plus<>{});
        const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

        esimd::simd<float, kSlice> out_acc = 0.0f;
        const uint32_t col_off = static_cast<uint32_t>(lid * kSlice) * sizeof(float);
        for (int s = 0; s < kSplits; ++s) {
          const float w = static_cast<float>(scale_all[s]);
          if (w > 0.0f) {
            out_acc += esimd::slm_block_load<float, kSlice>(
                           kOffO + static_cast<uint32_t>(s * kHeadDim) * sizeof(float) + col_off) *
                       w;
          }
        }
        const size_t q_out_off = (static_cast<size_t>(qb) * n_heads + h) * kHeadDim;
        esimd::block_store<sycl::half, kSlice>(attn_out + q_out_off + lid * kSlice,
                                               esimd::simd<sycl::half, kSlice>(out_acc * inv_l),
                                               xedeek::esimd_lsc::kStoreStream16);
      });
}

sycl::event launch_dflash2_fused_conv_finish_rmsnorm(sycl::queue& q, const sycl::half* x_in,
                                                     const sycl::half* base_kernel_finish,
                                                     const sycl::half* delta_kernels,
                                                     float* residual_f32, const float* norm_w,
                                                     sycl::half* out_norm_f16, int block_size,
                                                     int hidden, float eps, int norm_row_offset,
                                                     int norm_rows) {
  const int eff_norm_rows = (norm_rows < 0) ? (block_size - norm_row_offset) : norm_rows;
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || hidden < 64 || (hidden % 64) != 0 ||
      x_in == nullptr || residual_f32 == nullptr || norm_w == nullptr || out_norm_f16 == nullptr ||
      norm_row_offset < 0 || eff_norm_rows < 0 || norm_row_offset + eff_norm_rows > block_size) {
    throw std::invalid_argument("launch_dflash2_fused_conv_finish_rmsnorm: invalid arguments");
  }
  const bool has_conv = (base_kernel_finish != nullptr && delta_kernels != nullptr);
  if (hidden <= 8192 && (reinterpret_cast<uintptr_t>(x_in) % 32u) == 0u &&
      (reinterpret_cast<uintptr_t>(residual_f32) % 32u) == 0u &&
      (reinterpret_cast<uintptr_t>(norm_w) % 32u) == 0u &&
      (reinterpret_cast<uintptr_t>(out_norm_f16) % 32u) == 0u &&
      (!has_conv || (reinterpret_cast<uintptr_t>(base_kernel_finish) % 32u) == 0u)) {
    auto call = [&](auto t, auto c) {
      return has_conv ? launch_dflash2_fused_conv_finish_rmsnorm_fast<decltype(t)::value,
                                                                      decltype(c)::value, true>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows)
                      : launch_dflash2_fused_conv_finish_rmsnorm_fast<decltype(t)::value,
                                                                      decltype(c)::value, false>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows);
    };
    if (hidden <= 2048) {
      return call(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
    }
    if (hidden <= 4096) {
      return call(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
    }
    return call(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
  }
  throw std::invalid_argument(
      "launch_dflash2_fused_conv_finish_rmsnorm: requires hidden <= 8192 and hidden % 64 == 0");
}

}  // namespace xedeek::kernels
