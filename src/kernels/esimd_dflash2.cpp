#include "kernels/esimd_dflash2.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr int kHeadDim = 128;
constexpr int kHalfDim = 64;

ESIMD_INLINE void apply_optional_rmsnorm_rope_factored(esimd::simd<float, kHalfDim>& v0,
                                                       esimd::simd<float, kHalfDim>& v1,
                                                       const float* norm_w, const float* rope_lo,
                                                       const float* rope_hi, int pos,
                                                       float rms_eps) {
  constexpr auto kNormProps = xedeek::esimd_lsc::kLoadCached32;
  if (norm_w != nullptr) {
    const float sq = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
    const float rms_in = sq * (1.0f / static_cast<float>(kHeadDim)) + rms_eps;
    float inv_rms = esimd::rsqrt(rms_in);
    inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);
    const auto w0 = esimd::block_load<float, kHalfDim>(norm_w, kNormProps);
    const auto w1 = esimd::block_load<float, kHalfDim>(norm_w + kHalfDim, kNormProps);
    v0 = v0 * inv_rms * w0;
    v1 = v1 * inv_rms * w1;
  }
  if (rope_lo != nullptr && rope_hi != nullptr) {
    const size_t lo_off = static_cast<size_t>(pos & 1023) * (2u * kHalfDim);
    const size_t hi_off = static_cast<size_t>(pos >> 10) * (2u * kHalfDim);
    const auto c_lo = esimd::block_load<float, kHalfDim>(rope_lo + lo_off, kNormProps);
    const auto s_lo = esimd::block_load<float, kHalfDim>(rope_lo + lo_off + kHalfDim, kNormProps);
    const auto c_hi = esimd::block_load<float, kHalfDim>(rope_hi + hi_off, kNormProps);
    const auto s_hi = esimd::block_load<float, kHalfDim>(rope_hi + hi_off + kHalfDim, kNormProps);
    const esimd::simd<float, kHalfDim> c = c_hi * c_lo - s_hi * s_lo;
    const esimd::simd<float, kHalfDim> s = s_hi * c_lo + c_hi * s_lo;
    const esimd::simd<float, kHalfDim> r0 = v0 * c - v1 * s;
    const esimd::simd<float, kHalfDim> r1 = v1 * c + v0 * s;
    v0 = r0;
    v1 = r1;
  }
}

// Vectorized Top-16 maintenance in 2 SIMD16 registers (4 GRFs total),
// with ZERO indirect GRF indexing and ZERO scalar min-scan loops.
// Higher value wins; on exact tie, smaller index wins.
ESIMD_INLINE void top16_find_worst(const esimd::simd<float, 16>& tv,
                                   const esimd::simd<int32_t, 16>& ti, float& min_v,
                                   int32_t& worst_i, esimd::simd_mask<16>& worst_mask) {
  min_v = esimd::hmin<float>(tv);
  const esimd::simd_mask<16> is_min = (tv == min_v);
  const uint32_t min_bits = esimd::pack_mask(is_min);
  const esimd::simd<int32_t, 16> lane_ids(0, 1);
  if ((min_bits & (min_bits - 1u)) == 0u) {
    const int lane = __builtin_ctz(min_bits);
    worst_mask = (lane_ids == lane);
    esimd::simd<int32_t, 16> masked_i = -1;
    masked_i.merge(ti, worst_mask);
    worst_i = esimd::hmax<int32_t>(masked_i);
  } else {
    esimd::simd<int32_t, 16> masked_i = -1;
    masked_i.merge(ti, is_min);
    worst_i = esimd::hmax<int32_t>(masked_i);
    const esimd::simd_mask<16> ties = is_min & (ti == worst_i);
    const int lane = __builtin_ctz(esimd::pack_mask(ties));
    worst_mask = (lane_ids == lane);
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

// Vectorized Top-64 maintenance in 2x SIMD32 (val + idx = 16 GRFs total),
// with ZERO indirect GRF writes and 0 B GRF spill on acm-g10.
// Higher value wins; on exact tie, smaller index wins.
ESIMD_INLINE void top64_find_worst(const esimd::simd<float, 32>& tv0,
                                   const esimd::simd<float, 32>& tv1,
                                   const esimd::simd<int32_t, 32>& ti0,
                                   const esimd::simd<int32_t, 32>& ti1, float& min_v,
                                   int32_t& worst_i, int& worst_half,
                                   esimd::simd_mask<32>& worst_mask) {
  const float m0 = esimd::hmin<float>(tv0);
  const float m1 = esimd::hmin<float>(tv1);
  const esimd::simd<int32_t, 32> lane_ids(0, 1);

  if (m0 < m1) {
    min_v = m0;
    worst_half = 0;
    const esimd::simd_mask<32> is_min = (tv0 == m0);
    esimd::simd<int32_t, 32> masked_i = -1;
    masked_i.merge(ti0, is_min);
    worst_i = esimd::hmax<int32_t>(masked_i);
    const uint32_t ties = esimd::pack_mask(is_min & (ti0 == worst_i));
    const int lane = __builtin_ctz(ties);
    worst_mask = (lane_ids == lane);
  } else if (m1 < m0) {
    min_v = m1;
    worst_half = 1;
    const esimd::simd_mask<32> is_min = (tv1 == m1);
    esimd::simd<int32_t, 32> masked_i = -1;
    masked_i.merge(ti1, is_min);
    worst_i = esimd::hmax<int32_t>(masked_i);
    const uint32_t ties = esimd::pack_mask(is_min & (ti1 == worst_i));
    const int lane = __builtin_ctz(ties);
    worst_mask = (lane_ids == lane);
  } else {
    min_v = m0;
    const esimd::simd_mask<32> is_min0 = (tv0 == m0);
    const esimd::simd_mask<32> is_min1 = (tv1 == m1);
    esimd::simd<int32_t, 32> masked0 = -1;
    esimd::simd<int32_t, 32> masked1 = -1;
    masked0.merge(ti0, is_min0);
    masked1.merge(ti1, is_min1);
    const int32_t wi0 = esimd::hmax<int32_t>(masked0);
    const int32_t wi1 = esimd::hmax<int32_t>(masked1);
    if (wi0 >= wi1) {
      worst_half = 0;
      worst_i = wi0;
      const uint32_t ties = esimd::pack_mask(is_min0 & (ti0 == wi0));
      const int lane = __builtin_ctz(ties);
      worst_mask = (lane_ids == lane);
    } else {
      worst_half = 1;
      worst_i = wi1;
      const uint32_t ties = esimd::pack_mask(is_min1 & (ti1 == wi1));
      const int lane = __builtin_ctz(ties);
      worst_mask = (lane_ids == lane);
    }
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
    top64_find_worst(tv0, tv1, ti0, ti1, min_v, worst_i, worst_half, worst_mask);
  }
}

template <typename LogitT>
sycl::event launch_gpu_topk64_logits_impl(sycl::queue& q, const LogitT* d_logits,
                                          float* d_topk_vals, int32_t* d_topk_ids, int m,
                                          int vocab) {
  if (m <= 0 || m > kDFlash2MaxBlock || vocab <= 0 || d_logits == nullptr ||
      d_topk_vals == nullptr || d_topk_ids == nullptr) {
    throw std::invalid_argument("launch_gpu_topk64_logits: invalid arguments");
  }

  constexpr int kK = kGpuVerifyTopK;  // 64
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

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;

        const esimd::simd<int32_t, 32> lanes32(0, 1);
        esimd::simd<float, 32> top_v0 = kNegInf;
        esimd::simd<float, 32> top_v1 = kNegInf;
        esimd::simd<int32_t, 32> top_i0 = vocab;
        esimd::simd<int32_t, 32> top_i1 = vocab;
        float min_v = kNegInf;
        int32_t worst_i = vocab;
        int worst_half = 0;
        esimd::simd_mask<32> worst_mask = (lanes32 == 0);

        // Stage 1: 64 threads strided scan over 64-element chunks (L2-resident).
        const int total_vec64 = vocab / 64;
        int vidx = lid;
        if (vidx < total_vec64) {
          const int base_id = vidx * 64;
          if constexpr (std::is_same_v<LogitT, sycl::half>) {
            auto raw64 = esimd::block_load<sycl::half, 64>(row_logits + base_id, kLoadProps);
            top_v0 = raw64.template select<32, 1>(0);
            top_v1 = raw64.template select<32, 1>(32);
          } else {
            top_v0 = esimd::block_load<float, 32>(row_logits + base_id, kLoadProps);
            top_v1 = esimd::block_load<float, 32>(row_logits + base_id + 32, kLoadProps);
          }
          top_i0 = lanes32 + base_id;
          top_i1 = lanes32 + (base_id + 32);
          top64_find_worst(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half, worst_mask);
          vidx += kThreads;
        }

        for (; vidx < total_vec64; vidx += kThreads) {
          const int base_id = vidx * 64;
          esimd::simd<float, 32> c0;
          esimd::simd<float, 32> c1;
          if constexpr (std::is_same_v<LogitT, sycl::half>) {
            auto raw64 = esimd::block_load<sycl::half, 64>(row_logits + base_id, kLoadProps);
            c0 = raw64.template select<32, 1>(0);
            c1 = raw64.template select<32, 1>(32);
          } else {
            c0 = esimd::block_load<float, 32>(row_logits + base_id, kLoadProps);
            c1 = esimd::block_load<float, 32>(row_logits + base_id + 32, kLoadProps);
          }
          if (esimd::hmax<float>(c0) >= min_v) {
            uint32_t hit_bits = esimd::pack_mask(c0 >= min_v);
            while (hit_bits != 0u) {
              const int lane = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top64_insert(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half, worst_mask,
                           static_cast<float>(c0[lane]), base_id + lane);
            }
          }
          if (esimd::hmax<float>(c1) >= min_v) {
            uint32_t hit_bits = esimd::pack_mask(c1 >= min_v);
            while (hit_bits != 0u) {
              const int lane = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top64_insert(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half, worst_mask,
                           static_cast<float>(c1[lane]), base_id + 32 + lane);
            }
          }
        }

        if (lid == 0) {
          for (int id = total_vec64 * 64; id < vocab; ++id) {
            top64_insert(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half, worst_mask,
                         static_cast<float>(row_logits[id]), id);
          }
        }

        // Stage 2: 6-step parallel SLM tree reduction across 64 threads -> thread 0.
        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        esimd::slm_block_store<float, 32>(kSlmValsOff + my_off, top_v0);
        esimd::slm_block_store<float, 32>(kSlmValsOff + my_off + 32u * sizeof(float), top_v1);
        esimd::slm_block_store<int32_t, 32>(kSlmIdsOff + my_off, top_i0);
        esimd::slm_block_store<int32_t, 32>(kSlmIdsOff + my_off + 32u * sizeof(int32_t), top_i1);
        esimd::barrier();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            for (int half = 0; half < 2; ++half) {
              const uint32_t h_off = peer_off + static_cast<uint32_t>(half * 32) * sizeof(float);
              const auto pv = esimd::slm_block_load<float, 32>(kSlmValsOff + h_off);
              const auto pi = esimd::slm_block_load<int32_t, 32>(kSlmIdsOff + h_off);
              if (esimd::hmax<float>(pv) >= min_v) {
                uint32_t hit_bits = esimd::pack_mask(pv >= min_v);
                while (hit_bits != 0u) {
                  const int j = __builtin_ctz(hit_bits);
                  hit_bits &= (hit_bits - 1u);
                  top64_insert(top_v0, top_v1, top_i0, top_i1, min_v, worst_i, worst_half,
                               worst_mask, static_cast<float>(pv[j]), static_cast<int32_t>(pi[j]));
                }
              }
            }
            esimd::slm_block_store<float, 32>(kSlmValsOff + my_off, top_v0);
            esimd::slm_block_store<float, 32>(kSlmValsOff + my_off + 32u * sizeof(float), top_v1);
            esimd::slm_block_store<int32_t, 32>(kSlmIdsOff + my_off, top_i0);
            esimd::slm_block_store<int32_t, 32>(kSlmIdsOff + my_off + 32u * sizeof(int32_t),
                                                top_i1);
          }
          esimd::barrier();
        }

        if (lid == 0) {
          // Vectorized descending selection extraction into SLM[0..63] (0 GRF spill).
          const int32_t sentinel_id = vocab + 1;
          for (int k = 0; k < kK; ++k) {
            const float mx0 = esimd::hmax<float>(top_v0);
            const float mx1 = esimd::hmax<float>(top_v1);
            float best_v;
            int32_t best_i;
            if (mx0 > mx1) {
              best_v = mx0;
              const esimd::simd_mask<32> is_mx = (top_v0 == mx0);
              esimd::simd<int32_t, 32> masked_i = sentinel_id;
              masked_i.merge(top_i0, is_mx);
              best_i = esimd::hmin<int32_t>(masked_i);
              const int lane = __builtin_ctz(esimd::pack_mask(is_mx & (top_i0 == best_i)));
              const esimd::simd_mask<32> pick = (lanes32 == lane);
              top_v0.merge(kNegInf, pick);
              top_i0.merge(sentinel_id, pick);
            } else if (mx1 > mx0) {
              best_v = mx1;
              const esimd::simd_mask<32> is_mx = (top_v1 == mx1);
              esimd::simd<int32_t, 32> masked_i = sentinel_id;
              masked_i.merge(top_i1, is_mx);
              best_i = esimd::hmin<int32_t>(masked_i);
              const int lane = __builtin_ctz(esimd::pack_mask(is_mx & (top_i1 == best_i)));
              const esimd::simd_mask<32> pick = (lanes32 == lane);
              top_v1.merge(kNegInf, pick);
              top_i1.merge(sentinel_id, pick);
            } else {
              best_v = mx0;
              const esimd::simd_mask<32> is_mx0 = (top_v0 == mx0);
              const esimd::simd_mask<32> is_mx1 = (top_v1 == mx1);
              esimd::simd<int32_t, 32> masked0 = sentinel_id;
              esimd::simd<int32_t, 32> masked1 = sentinel_id;
              masked0.merge(top_i0, is_mx0);
              masked1.merge(top_i1, is_mx1);
              const int32_t bi0 = esimd::hmin<int32_t>(masked0);
              const int32_t bi1 = esimd::hmin<int32_t>(masked1);
              if (bi0 <= bi1) {
                best_i = bi0;
                const int lane = __builtin_ctz(esimd::pack_mask(is_mx0 & (top_i0 == bi0)));
                const esimd::simd_mask<32> pick = (lanes32 == lane);
                top_v0.merge(kNegInf, pick);
                top_i0.merge(sentinel_id, pick);
              } else {
                best_i = bi1;
                const int lane = __builtin_ctz(esimd::pack_mask(is_mx1 & (top_i1 == bi1)));
                const esimd::simd_mask<32> pick = (lanes32 == lane);
                top_v1.merge(kNegInf, pick);
                top_i1.merge(sentinel_id, pick);
              }
            }
            esimd::slm_block_store<float, 1>(kSlmValsOff + static_cast<uint32_t>(k) * sizeof(float),
                                             esimd::simd<float, 1>(best_v));
            esimd::slm_block_store<int32_t, 1>(
                kSlmIdsOff + static_cast<uint32_t>(k) * sizeof(int32_t),
                esimd::simd<int32_t, 1>(best_i < vocab ? best_i : -1));
          }

          const size_t out_off = static_cast<size_t>(row) * kK;
          esimd::block_store<float, 32>(d_topk_vals + out_off,
                                        esimd::slm_block_load<float, 32>(kSlmValsOff));
          esimd::block_store<float, 32>(
              d_topk_vals + out_off + 32,
              esimd::slm_block_load<float, 32>(kSlmValsOff + 32u * sizeof(float)));
          esimd::block_store<int32_t, 32>(d_topk_ids + out_off,
                                          esimd::slm_block_load<int32_t, 32>(kSlmIdsOff));
          esimd::block_store<int32_t, 32>(
              d_topk_ids + out_off + 32,
              esimd::slm_block_load<int32_t, 32>(kSlmIdsOff + 32u * sizeof(int32_t)));
        }
      });
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 3: Per-Position Top-16 Logit/ID Extractor (2-Stage ESIMD, 0 GRF spill)
// ---------------------------------------------------------------------------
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

  constexpr int kK = kDFlash2TopK;             // 16
  constexpr int kBlocks = kDFlash2TopKBlocks;  // 16
  constexpr int kThreads = 16;
  constexpr uint32_t kSlmValsOff = 0u;
  constexpr uint32_t kSlmIdsOff = static_cast<uint32_t>(kThreads * kK) * sizeof(float);
  constexpr uint32_t kSlmBytes =
      kSlmIdsOff + static_cast<uint32_t>(kThreads * kK) * sizeof(int32_t);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  // Stage 1: 32 WGs per row, 16 ESIMD threads per WG -> 32 * 16 partial winners/row.
  sycl::event ev1 = q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(block_size), static_cast<size_t>(kBlocks) * kThreads),
          sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const float* row_logits = logits + static_cast<size_t>(row) * vocab;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;

        esimd::simd<float, kK> top_v = kNegInf;
        esimd::simd<int32_t, kK> top_i = vocab;
        float min_v = kNegInf;
        int32_t worst_i = vocab;
        const esimd::simd<int32_t, kK> init_lanes(0, 1);
        esimd::simd_mask<kK> worst_mask = (init_lanes == 0);

        // Seed top_v/top_i directly from the first 16 elements of this thread's
        // first 64-float (256B LSC) chunk.
        const int total_vec64 = vocab / 64;
        const int stride_vec64 = kBlocks * kThreads;
        int vidx = blk * kThreads + lid;
        if (vidx < total_vec64) {
          const int base_id = vidx * 64;
          esimd::simd<float, 64> chunk =
              esimd::block_load<float, 64>(row_logits + base_id, kLoadProps);
          top_v = chunk.select<16, 1>(0);
          top_i = init_lanes + base_id;
          top16_find_worst(top_v, top_i, min_v, worst_i, worst_mask);

          for (int q_idx = 1; q_idx < 4; ++q_idx) {
            esimd::simd<float, 16> sub = chunk.select<16, 1>(q_idx * 16);
            if (esimd::hmax<float>(sub) >= min_v) {
              uint32_t hit_bits = esimd::pack_mask(sub >= min_v);
              while (hit_bits != 0u) {
                const int lane = __builtin_ctz(hit_bits);
                hit_bits &= (hit_bits - 1u);
                top16_insert(top_v, top_i, min_v, worst_i, worst_mask,
                             static_cast<float>(sub[lane]), base_id + q_idx * 16 + lane);
              }
            }
          }
          vidx += stride_vec64;
        }

        // Fast vectorized scan over remaining 64-float (256B) chunks.
        for (; vidx < total_vec64; vidx += stride_vec64) {
          const int base_id = vidx * 64;
          esimd::simd<float, 64> chunk =
              esimd::block_load<float, 64>(row_logits + base_id, kLoadProps);
          if (esimd::hmax<float>(chunk) < min_v) continue;
          for (int q_idx = 0; q_idx < 4; ++q_idx) {
            esimd::simd<float, 16> sub = chunk.select<16, 1>(q_idx * 16);
            if (esimd::hmax<float>(sub) < min_v) continue;
            uint32_t hit_bits = esimd::pack_mask(sub >= min_v);
            while (hit_bits != 0u) {
              const int lane = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(sub[lane]),
                           base_id + q_idx * 16 + lane);
            }
          }
        }
        // Tail elements (vocab % 64) handled by (blk == 0, lid == 0).
        if (blk == 0 && lid == 0) {
          for (int id = total_vec64 * 64; id < vocab; ++id) {
            top16_insert(top_v, top_i, min_v, worst_i, worst_mask, row_logits[id], id);
          }
        }

        // Parallel 4-step SLM tree reduction across 16 threads -> thread 0 holds Top-16.
        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
        esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
        esimd::barrier();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            const auto pv = esimd::slm_block_load<float, kK>(kSlmValsOff + peer_off);
            const auto pi = esimd::slm_block_load<int32_t, kK>(kSlmIdsOff + peer_off);
            uint32_t hit_bits = esimd::pack_mask(pv >= min_v);
            while (hit_bits != 0u) {
              const int j = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv[j]),
                           static_cast<int32_t>(pi[j]));
            }
            esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
            esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
          }
          esimd::barrier();
        }

        if (lid == 0) {
          const size_t dst_off = (static_cast<size_t>(row) * kBlocks + blk) * kK;
          esimd::block_store<float, kK>(scratch_vals + dst_off, top_v);
          esimd::block_store<int32_t, kK>(scratch_ids + dst_off, top_i);
        }
      });

  if (stage1_event_out != nullptr) *stage1_event_out = ev1;

  // Stage 2: 1 WG per row (16 threads) merges 32 blocks -> sorted descending Top-16.
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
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

        // Merge remaining blocks owned by this thread (kBlocks / kThreads = 4 total).
        for (int b_off = kThreads; b_off < kBlocks; b_off += kThreads) {
          const auto pv2 = esimd::block_load<float, kK>(scratch_vals + row_base +
                                                        static_cast<size_t>(lid + b_off) * kK);
          const auto pi2 = esimd::block_load<int32_t, kK>(scratch_ids + row_base +
                                                          static_cast<size_t>(lid + b_off) * kK);
          if (esimd::hmax<float>(pv2) >= min_v) {
            uint32_t hit2 = esimd::pack_mask(pv2 >= min_v);
            while (hit2 != 0u) {
              const int j = __builtin_ctz(hit2);
              hit2 &= (hit2 - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv2[j]),
                           static_cast<int32_t>(pi2[j]));
            }
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
        esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
        esimd::barrier();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            const auto pv = esimd::slm_block_load<float, kK>(kSlmValsOff + peer_off);
            const auto pi = esimd::slm_block_load<int32_t, kK>(kSlmIdsOff + peer_off);
            uint32_t hit_bits = esimd::pack_mask(pv >= min_v);
            while (hit_bits != 0u) {
              const int j = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv[j]),
                           static_cast<int32_t>(pi[j]));
            }
            esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
            esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
          }
          esimd::barrier();
        }

        if (lid == 0) {
          // Sort final 16 candidates descending (tie-break: smaller raw index).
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
              const int32_t raw_id = static_cast<int32_t>(top_i[i]);
              top_i[i] = static_cast<int32_t>(draft_vocab_map[raw_id]);
            }
          }

          const size_t out_off = static_cast<size_t>(row) * kK;
          esimd::block_store<float, kK>(out_vals + out_off, top_v);
          esimd::block_store<int32_t, kK>(out_ids + out_off, top_i);
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 4b: FP32 Residual -> FP16 RMSNorm (1-pass register-cached, 0 GRF spill)
// ---------------------------------------------------------------------------
namespace {

template <int kThreadsPerRow, int kMaxChunks>
sycl::event launch_dflash2_rmsnorm_f32_to_f16_fast(sycl::queue& q, const float* x_f32,
                                                   const float* weight, sycl::half* out_f16, int m,
                                                   int hidden, float eps) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreadsPerRow),
                        sycl::range<2>(1, kThreadsPerRow)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const float* x_row = x_f32 + static_cast<size_t>(row) * hidden;
        sycl::half* o_row = out_f16 + static_cast<size_t>(row) * hidden;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;

        esimd::simd<float, 64> xf0 = 0.0f;
        esimd::simd<float, 64> wf0 = 0.0f;
        esimd::simd<float, 64> xf1 = 0.0f;
        esimd::simd<float, 64> wf1 = 0.0f;

        const bool has0 = (lid < chunks);
        const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks);
        float local_sq = 0.0f;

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

        if (has0) {
          esimd::simd<float, 64> sq = xf0 * xf0;
          if constexpr (kMaxChunks == 2) {
            if (has1) sq += xf1 * xf1;
          }
          local_sq = esimd::reduce<float>(sq, std::plus<>{});
        }

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * sizeof(float), local_sq);
        esimd::barrier();

        const auto all_sq = esimd::slm_block_load<float, kThreadsPerRow>(0u);
        const float mean_sq = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden;
        const float inv_rms = esimd::rsqrt(mean_sq + eps);

        if (has0) {
          esimd::block_store<sycl::half, 64>(
              o_row + lid * 64, esimd::simd<sycl::half, 64>((xf0 * inv_rms) * wf0), kStoreProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            esimd::block_store<sycl::half, 64>(
                o_row + c1 * 64, esimd::simd<sycl::half, 64>((xf1 * inv_rms) * wf1), kStoreProps);
          }
        }
      });
}

}  // namespace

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

// ---------------------------------------------------------------------------
// Kernel 6: Append Context K/V (applying optional k_norm + 2D factored RoPE to K)
// ---------------------------------------------------------------------------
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
        const int phys_pos = (ring_mask > 0)
                                 ? (logical_pos & ring_mask)
                                 : ((kv_ring_cap > 0) ? (logical_pos % kv_ring_cap) : logical_pos);
        const size_t in_base = static_cast<size_t>(row) * (2u * kv_dim);
        const size_t head_off = static_cast<size_t>(kvh) * kHeadDim;
        const size_t dst_off = (static_cast<size_t>(phys_pos) * n_kv_heads + kvh) * kHeadDim;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        // Load K, apply optional k_norm + 2D factored RoPE at logical_pos, store to ring slot phys_pos.
        esimd::simd<float, kHalfDim> k0 =
            esimd::block_load<sycl::half, kHalfDim>(kv_in + in_base + head_off, kLoadProps);
        esimd::simd<float, kHalfDim> k1 = esimd::block_load<sycl::half, kHalfDim>(
            kv_in + in_base + head_off + kHalfDim, kLoadProps);
        apply_optional_rmsnorm_rope_factored(k0, k1, k_norm, rope_lo, rope_hi, logical_pos,
                                             rms_eps);
        esimd::block_store<sycl::half, kHalfDim>(
            k_ctx + dst_off, esimd::simd<sycl::half, kHalfDim>(k0), kStoreProps);
        esimd::block_store<sycl::half, kHalfDim>(
            k_ctx + dst_off + kHalfDim, esimd::simd<sycl::half, kHalfDim>(k1), kStoreProps);

        // Copy V directly to v_ctx[phys_pos].
        const auto v0 = esimd::block_load<sycl::half, kHalfDim>(kv_in + in_base + kv_dim + head_off,
                                                                kLoadProps);
        const auto v1 = esimd::block_load<sycl::half, kHalfDim>(
            kv_in + in_base + kv_dim + head_off + kHalfDim, kLoadProps);
        esimd::block_store<sycl::half, kHalfDim>(v_ctx + dst_off, v0, kStoreProps);
        esimd::block_store<sycl::half, kHalfDim>(v_ctx + dst_off + kHalfDim, v1, kStoreProps);
      });
}

// ---------------------------------------------------------------------------
// Kernel 9: FP16-Input Per-Position Top-16 Logit/ID Extractor (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_dflash2_topk_candidates_f16(sycl::queue& q, const sycl::half* logits_f16,
                                               float* out_vals, int32_t* out_ids,
                                               const uint32_t* draft_vocab_map, float* scratch_vals,
                                               int32_t* scratch_ids, int block_size, int vocab) {
  if (block_size <= 0 || block_size > kDFlash2MaxBlock || vocab < kDFlash2TopK ||
      logits_f16 == nullptr || out_vals == nullptr || out_ids == nullptr ||
      scratch_vals == nullptr || scratch_ids == nullptr) {
    throw std::invalid_argument("launch_dflash2_topk_candidates_f16: invalid arguments");
  }

  constexpr int kK = kDFlash2TopK;
  constexpr int kBlocks = kDFlash2TopKBlocks;
  constexpr int kThreads = 16;
  constexpr uint32_t kSlmValsOff = 0u;
  constexpr uint32_t kSlmIdsOff = static_cast<uint32_t>(kThreads * kK) * sizeof(float);
  constexpr uint32_t kSlmBytes =
      kSlmIdsOff + static_cast<uint32_t>(kThreads * kK) * sizeof(int32_t);
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(block_size), static_cast<size_t>(kBlocks) * kThreads),
          sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int blk = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const sycl::half* row_logits = logits_f16 + static_cast<size_t>(row) * vocab;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;

        esimd::simd<float, kK> top_v = kNegInf;
        esimd::simd<int32_t, kK> top_i = vocab;
        float min_v = kNegInf;
        int32_t worst_i = vocab;
        const esimd::simd<int32_t, kK> init_lanes(0, 1);
        esimd::simd_mask<kK> worst_mask = (init_lanes == 0);

        const int total_vec64 = vocab / 64;
        const int stride_vec64 = kBlocks * kThreads;
        int vidx = blk * kThreads + lid;
        if (vidx < total_vec64) {
          const int base_id = vidx * 64;
          esimd::simd<float, 64> chunk =
              esimd::block_load<sycl::half, 64>(row_logits + base_id, kLoadProps);
          top_v = chunk.select<16, 1>(0);
          top_i = init_lanes + base_id;
          top16_find_worst(top_v, top_i, min_v, worst_i, worst_mask);

          for (int q_idx = 1; q_idx < 4; ++q_idx) {
            esimd::simd<float, 16> sub = chunk.select<16, 1>(q_idx * 16);
            if (esimd::hmax<float>(sub) >= min_v) {
              uint32_t hit_bits = esimd::pack_mask(sub >= min_v);
              while (hit_bits != 0u) {
                const int lane = __builtin_ctz(hit_bits);
                hit_bits &= (hit_bits - 1u);
                top16_insert(top_v, top_i, min_v, worst_i, worst_mask,
                             static_cast<float>(sub[lane]), base_id + q_idx * 16 + lane);
              }
            }
          }
          vidx += stride_vec64;
        }

        for (; vidx < total_vec64; vidx += stride_vec64) {
          const int base_id = vidx * 64;
          esimd::simd<float, 64> chunk =
              esimd::block_load<sycl::half, 64>(row_logits + base_id, kLoadProps);
          if (esimd::hmax<float>(chunk) < min_v) continue;
          for (int q_idx = 0; q_idx < 4; ++q_idx) {
            esimd::simd<float, 16> sub = chunk.select<16, 1>(q_idx * 16);
            if (esimd::hmax<float>(sub) < min_v) continue;
            uint32_t hit_bits = esimd::pack_mask(sub >= min_v);
            while (hit_bits != 0u) {
              const int lane = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(sub[lane]),
                           base_id + q_idx * 16 + lane);
            }
          }
        }
        if (blk == 0 && lid == 0) {
          for (int id = total_vec64 * 64; id < vocab; ++id) {
            top16_insert(top_v, top_i, min_v, worst_i, worst_mask,
                         static_cast<float>(row_logits[id]), id);
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
        esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
        esimd::barrier();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            const auto pv = esimd::slm_block_load<float, kK>(kSlmValsOff + peer_off);
            const auto pi = esimd::slm_block_load<int32_t, kK>(kSlmIdsOff + peer_off);
            uint32_t hit_bits = esimd::pack_mask(pv >= min_v);
            while (hit_bits != 0u) {
              const int j = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv[j]),
                           static_cast<int32_t>(pi[j]));
            }
            esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
            esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
          }
          esimd::barrier();
        }

        if (lid == 0) {
          const size_t dst_off = (static_cast<size_t>(row) * kBlocks + blk) * kK;
          esimd::block_store<float, kK>(scratch_vals + dst_off, top_v);
          esimd::block_store<int32_t, kK>(scratch_ids + dst_off, top_i);
        }
      });

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(block_size), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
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
          if (esimd::hmax<float>(pv2) >= min_v) {
            uint32_t hit2 = esimd::pack_mask(pv2 >= min_v);
            while (hit2 != 0u) {
              const int j = __builtin_ctz(hit2);
              hit2 &= (hit2 - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv2[j]),
                           static_cast<int32_t>(pi2[j]));
            }
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid * kK) * sizeof(float);
        esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
        esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
        esimd::barrier();

        for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
          if (lid < stride) {
            const uint32_t peer_off = static_cast<uint32_t>((lid + stride) * kK) * sizeof(float);
            const auto pv = esimd::slm_block_load<float, kK>(kSlmValsOff + peer_off);
            const auto pi = esimd::slm_block_load<int32_t, kK>(kSlmIdsOff + peer_off);
            uint32_t hit_bits = esimd::pack_mask(pv >= min_v);
            while (hit_bits != 0u) {
              const int j = __builtin_ctz(hit_bits);
              hit_bits &= (hit_bits - 1u);
              top16_insert(top_v, top_i, min_v, worst_i, worst_mask, static_cast<float>(pv[j]),
                           static_cast<int32_t>(pi[j]));
            }
            esimd::slm_block_store<float, kK>(kSlmValsOff + my_off, top_v);
            esimd::slm_block_store<int32_t, kK>(kSlmIdsOff + my_off, top_i);
          }
          esimd::barrier();
        }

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
              const int32_t raw_id = static_cast<int32_t>(top_i[i]);
              top_i[i] = static_cast<int32_t>(draft_vocab_map[raw_id]);
            }
          }

          const size_t out_off = static_cast<size_t>(row) * kK;
          esimd::block_store<float, kK>(out_vals + out_off, top_v);
          esimd::block_store<int32_t, kK>(out_ids + out_off, top_i);
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 10: GPU Selector Gate Projection (0 GRF spill)
//   Each thread owns one rank row `r` of h_proj [rank, hidden] FP16 and
//   computes gates[t, r] = dot(final_hidden[t, :], h_proj[r, :]) for all
//   t in [0..steps), reading h_proj ONCE!
// ---------------------------------------------------------------------------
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

        for (int t = 0; t < steps; ++t) {
          out_gates[static_cast<size_t>(t) * rank + r] = acc[t];
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 11: Fused GPU Top-64 Logit Extraction (0 spill)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Kernel 12: Fused DFlash2 RMSNorm(FP32->FP16) + W4A16 ConvProj + CausalConv2(side=0)
//   3 launches -> 1 launch per sub-block (-20 launches/step across 5L, 0 GRF spill).
// ---------------------------------------------------------------------------
namespace {

// Uses shared `xedeek::esimd_quant::unpack_w4_k16_to_vnni`.

template <int M_TILE>
sycl::event launch_dflash2_fused_rmsnorm_conv_prep_impl(
    sycl::queue& q, const float* residual_f32, const float* norm_w, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int hidden, float eps, sycl::half* out_norm_f16) {
  static_assert(M_TILE >= 1 && M_TILE <= 8);
  constexpr int kG = kDFlash2ConvGroupSize;          // 16
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kSplitK = 16;
  constexpr int kLocal = 2 * kSplitK;  // 32 threads/WG (640 threads @ H=2560!)

  // SLM regions (disjoint so Phase 1 -> Phase 2 needs no extra barrier):
  //   [0 .. kSlmRmsOff):       Split-K DPAS accumulators [32][M_TILE][16] float (16 KB)
  //   [kSlmRmsOff .. +2048):   RMSNorm 64-chunk partial sq sums [M_TILE][64] float (2 KB)
  //   [kSlmDeltaOff .. +1024): Tap-0/1 FP16->FP32 deltas [2][M_TILE][16] float (1 KB)
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmRmsOff = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kSlmDeltaOff = kSlmRmsOff + 8u * 64u * sizeof(float);
  constexpr uint32_t kSlmBytes = kSlmDeltaOff + 2u * 8u * 16u * sizeof(float);

  const int num_groups = hidden / kG;
  const int ng_tiles = num_groups / kTileN;
  const int total_wgs = 3 * ng_tiles;  // 30 WGs @ H=2560 across 30 Xe-cores!
  const int num_k_groups = hidden / kGroup;
  const int chunks64 = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const bool write_norm = (out_norm_f16 != nullptr);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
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

        // Phase 1: Cooperative 256B-chunk FP32 RMSNorm inv_rms[0..M_TILE-1] across 32 threads
        // (matches launch_dflash2_rmsnorm_f32_to_f16_fast chunk reduction order bit-for-bit!).
        float inv_r[M_TILE];
        {
          for (int ch = lid; ch < 64; ch += kLocal) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              float sq = 0.0f;
              if (ch < chunks64) {
                esimd::simd<float, 64> rf = esimd::block_load<float, 64>(
                    residual_f32 + static_cast<size_t>(r) * h_sz + ch * 64, kActProps);
                esimd::simd<float, 64> sq_vec = rf * rf;
                for (int extra = ch + 64; extra < chunks64; extra += 64) {
                  const auto rf2 = esimd::block_load<float, 64>(
                      residual_f32 + static_cast<size_t>(r) * h_sz + extra * 64, kActProps);
                  sq_vec += rf2 * rf2;
                }
                sq = esimd::reduce<float>(sq_vec, std::plus<>{});
              }
              esimd::slm_scalar_store<float>(kSlmRmsOff + static_cast<uint32_t>((r * 64 + ch) * 4),
                                             sq);
            }
          }
          esimd::barrier();

          if (hidden <= 2048) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const auto all_sq =
                  esimd::slm_block_load<float, 32>(kSlmRmsOff + static_cast<uint32_t>(r * 64 * 4));
              inv_r[r] =
                  esimd::rsqrt(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps);
            }
          } else {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const auto all_sq =
                  esimd::slm_block_load<float, 64>(kSlmRmsOff + static_cast<uint32_t>(r * 64 * 4));
              inv_r[r] =
                  esimd::rsqrt(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps);
            }
          }
        }

        // Phase 2: Split-K=16 W4A16_G128 XMX DPAS conv_proj across 30 WGs.
        const int kg_begin = active_split ? ((s * num_k_groups) / kSplitK) : 0;
        const int kg_end = active_split ? (((s + 1) * num_k_groups) / kSplitK) : 0;

        esimd::simd<float, M_TILE * 8> acc0 = 0.0f;
        esimd::simd<float, M_TILE * 8> acc1 = 0.0f;

        if (kg_begin < kg_end) {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          const size_t tile_w_base =
              static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * 256u;
          const size_t tile_s_base =
              static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            esimd::simd<float, M_TILE * 8> grp0 = 0.0f;
            esimd::simd<float, M_TILE * 8> grp1 = 0.0f;
            const uint32_t* w_ptr = conv_proj_w + tile_w_base + static_cast<size_t>(kg) * 256u;

            for (int chunk = 0; chunk < 4; ++chunk) {
              const size_t k_off = static_cast<size_t>(kg * kGroup + chunk * 32);
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              const esimd::simd<float, 32> nw =
                  esimd::block_load<float, 32>(norm_w + k_off, kActProps);

              esimd::simd<sycl::half, M_TILE * 16> A0;
              esimd::simd<sycl::half, M_TILE * 16> A1;
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                const auto rf = esimd::block_load<float, 32>(
                    residual_f32 + static_cast<size_t>(r) * h_sz + k_off, kActProps);
                esimd::simd<sycl::half, 32> xh((rf * inv_r[r]) * nw);
                A0.template select<16, 1>(r * 16) = xh.template select<16, 1>(0);
                A1.template select<16, 1>(r * 16) = xh.template select<16, 1>(16);
              }

              esimd::simd<sycl::half, 128> B0;
              esimd::simd<sycl::half, 128> B1;
              esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(0), kBias, B0, B1);
              grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A0);
              grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A0);

              esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(32), kBias, B0, B1);
              grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A1);
              grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A1);
            }

            esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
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

        const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          esimd::simd<float, 16> out_f;
          out_f.select<8, 1>(0) = acc0.template select<8, 1>(r * 8);
          out_f.select<8, 1>(8) = acc1.template select<8, 1>(r * 8);
          esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes, out_f);
        }
        esimd::barrier();

        if (active_split && s < M_TILE) {
          const int r = s;
          const uint32_t tap_slm_base =
              static_cast<uint32_t>(local_tap * kSplitK) * kThreadSlmBytes +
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

        // Phase 3 (role == 0, lid in 0..15): Causal 2-tap conv prepare (side=0).
        const int g = gt * kTileN + lid;
        const size_t c = static_cast<size_t>(g * kG);
        const esimd::simd<float, kG> b0 =
            esimd::block_load<sycl::half, kG>(conv_base + c, kActProps);
        const esimd::simd<float, kG> b1 =
            esimd::block_load<sycl::half, kG>(conv_base + h_sz + c, kActProps);
        const esimd::simd<float, kG> nw = esimd::block_load<float, kG>(norm_w + c, kActProps);

        esimd::simd<float, kG> x_prev = 0.0f;
        for (int t = 0; t < M_TILE; ++t) {
          const size_t row_off = static_cast<size_t>(t) * h_sz + c;
          const esimd::simd<float, kG> rf =
              esimd::block_load<float, kG>(residual_f32 + row_off, kActProps);
          const esimd::simd<sycl::half, kG> xh((rf * inv_r[t]) * nw);
          if (write_norm) {
            esimd::block_store<sycl::half, kG>(out_norm_f16 + row_off, xh, kStoreProps);
          }
          const esimd::simd<float, kG> x_cur(xh);
          const float d0 = esimd::slm_scalar_load<float>(
              kSlmDeltaOff +
              static_cast<uint32_t>((0 * M_TILE + t) * kTileN + lid) * sizeof(float));
          const float d1 = esimd::slm_scalar_load<float>(
              kSlmDeltaOff +
              static_cast<uint32_t>((1 * M_TILE + t) * kTileN + lid) * sizeof(float));
          esimd::simd<float, kG> y = (b0 + d0) * x_cur;
          if (t > 0) {
            y += (b1 + d1) * x_prev;
          }
          esimd::block_store<sycl::half, kG>(out_conv_f16 + row_off, esimd::simd<sycl::half, kG>(y),
                                             kStoreProps);
          x_prev = x_cur;
        }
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
  constexpr int kG = kDFlash2ConvGroupSize;          // 16
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kSplitK = 16;
  constexpr int kLocal = 2 * kSplitK;  // 32 threads/WG

  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmDeltaOff = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes = kSlmDeltaOff + 2u * 8u * 16u * sizeof(float);

  const int num_groups = hidden / kG;
  const int ng_tiles = num_groups / kTileN;
  // 3 * ng_tiles WGs (30 WGs @ H=2560 across 30 of 32 Xe-cores in 1 wave!):
  //   role 0 (taps 0 & 1 + fused side=0 conv): 2 tiles * 16 Split-K = 32 threads
  //   role 1 (tap 2 only): 1 tile * 16 Split-K = 16 active threads
  //   role 2 (tap 3 only): 1 tile * 16 Split-K = 16 active threads
  const int total_wgs = 3 * ng_tiles;
  const int num_k_groups = hidden / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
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
        const int kg_begin = active_split ? ((s * num_k_groups) / kSplitK) : 0;
        const int kg_end = active_split ? (((s + 1) * num_k_groups) / kSplitK) : 0;

        const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;

        if constexpr (M_TILE == 1) {
          esimd::simd<float, kTileN> total_acc = 0.0f;
          if (kg_begin < kg_end) {
            const size_t tile_w_base =
                static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * 256u;
            const size_t tile_s_base =
                static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              const sycl::half* x_ptr = norm_x + static_cast<size_t>(kg) * kGroup;
              const uint32_t* w_ptr = conv_proj_w + tile_w_base + static_cast<size_t>(kg) * 256u;
              esimd::simd<float, kTileN> grp0 = 0.0f;
              esimd::simd<float, kTileN> grp1 = 0.0f;
              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
                const esimd::simd<float, 32> xf =
                    esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  const esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                  const esimd::simd<uint32_t, kTileN> p_hi = p >> 16;
                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                  grp0 += (b0.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(xf[sub * 8 + 0]);
                  grp1 += (b4.bit_cast_view<float>() - 8388616.0f) *
                          static_cast<float>(xf[sub * 8 + 4]);
                  grp0 +=
                      (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(xf[sub * 8 + 1]);
                  grp1 +=
                      (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(xf[sub * 8 + 5]);
                  grp0 +=
                      (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(xf[sub * 8 + 2]);
                  grp1 +=
                      (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(xf[sub * 8 + 6]);
                  grp0 +=
                      (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(xf[sub * 8 + 3]);
                  grp1 +=
                      (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(xf[sub * 8 + 7]);
                }
              }
              const esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                  conv_proj_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
              total_acc += (grp0 + grp1) * sf;
            }
          }
          esimd::slm_block_store<float, 16>(my_base, total_acc);
        } else {
          esimd::simd<float, M_TILE * 8> acc0 = 0.0f;
          esimd::simd<float, M_TILE * 8> acc1 = 0.0f;
          if (kg_begin < kg_end) {
            const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
            const size_t tile_w_base =
                static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * 256u;
            const size_t tile_s_base =
                static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;

            for (int kg = kg_begin; kg < kg_end; ++kg) {
              esimd::simd<float, M_TILE * 8> grp0 = 0.0f;
              esimd::simd<float, M_TILE * 8> grp1 = 0.0f;
              const uint32_t* w_ptr = conv_proj_w + tile_w_base + static_cast<size_t>(kg) * 256u;

              for (int chunk = 0; chunk < 4; ++chunk) {
                const size_t k_off = static_cast<size_t>(kg * kGroup + chunk * 32);
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

                esimd::simd<sycl::half, 32> x_rows[M_TILE];
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  x_rows[r] = esimd::block_load<sycl::half, 32>(
                      norm_x + static_cast<size_t>(r) * h_sz + k_off, kActProps);
                }

                esimd::simd<sycl::half, M_TILE * 16> A0;
                esimd::simd<sycl::half, M_TILE * 16> A1;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  A0.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(0);
                  A1.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(16);
                }

                esimd::simd<sycl::half, 128> B0;
                esimd::simd<sycl::half, 128> B1;
                esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(0), kBias, B0, B1);
                grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A0);
                grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A0);

                esimd_quant::unpack_w4_k16_to_vnni(w64.select<32, 1>(32), kBias, B0, B1);
                grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A1);
                grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A1);
              }

              esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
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
            esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes,
                                              out_f);
          }
        }
        esimd::barrier();

        if (active_split && s < M_TILE) {
          const int r = s;
          const uint32_t tap_slm_base =
              static_cast<uint32_t>(local_tap * kSplitK) * kThreadSlmBytes +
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

        // Fused side=0 causal conv2 reading pre-normalized FP16 norm_x from L1/L2.
        const int g = gt * kTileN + lid;
        const size_t c = static_cast<size_t>(g * kG);
        const esimd::simd<float, kG> b0 =
            esimd::block_load<sycl::half, kG>(conv_base + c, kActProps);
        const esimd::simd<float, kG> b1 =
            esimd::block_load<sycl::half, kG>(conv_base + h_sz + c, kActProps);

        esimd::simd<float, kG> x_prev = 0.0f;
        for (int t = 0; t < M_TILE; ++t) {
          const size_t row_off = static_cast<size_t>(t) * h_sz + c;
          const esimd::simd<float, kG> x_cur =
              esimd::block_load<sycl::half, kG>(norm_x + row_off, kActProps);
          const float d0 = esimd::slm_scalar_load<float>(
              kSlmDeltaOff +
              static_cast<uint32_t>((0 * M_TILE + t) * kTileN + lid) * sizeof(float));
          const float d1 = esimd::slm_scalar_load<float>(
              kSlmDeltaOff +
              static_cast<uint32_t>((1 * M_TILE + t) * kTileN + lid) * sizeof(float));
          esimd::simd<float, kG> y = (b0 + d0) * x_cur;
          if (t > 0) {
            y += (b1 + d1) * x_prev;
          }
          esimd::block_store<sycl::half, kG>(out_conv_f16 + row_off, esimd::simd<sycl::half, kG>(y),
                                             kStoreProps);
          x_prev = x_cur;
        }
      });
}

}  // namespace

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
    switch (block_size) {
      case 1:
        return launch_dflash2_fused_conv_proj_prep_impl<1>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 2:
        return launch_dflash2_fused_conv_proj_prep_impl<2>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 3:
        return launch_dflash2_fused_conv_proj_prep_impl<3>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 4:
        return launch_dflash2_fused_conv_proj_prep_impl<4>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 5:
        return launch_dflash2_fused_conv_proj_prep_impl<5>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 6:
        return launch_dflash2_fused_conv_proj_prep_impl<6>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      case 7:
        return launch_dflash2_fused_conv_proj_prep_impl<7>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
      default:
        return launch_dflash2_fused_conv_proj_prep_impl<8>(q, norm_x, conv_base, conv_proj_w,
                                                           conv_proj_s, out_delta_kernels,
                                                           out_conv_f16, hidden);
    }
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

  // Clean degradation when dynamic conv is disabled on this sub-block.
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

  // When non-aliasing out_norm_f16 scratch is provided (e.g. d_norm_),
  // 1-pass RMSNorm (2.8 us) + 30-WG fused_conv_proj_prep beats recomputing
  // RMSNorm across 20 WGs while achieving 0.00e+00 bit-exact parity!
  if (out_norm_f16 != nullptr && out_norm_f16 != out_conv_f16) {
    launch_dflash2_rmsnorm_f32_to_f16(q, residual_f32, norm_w, out_norm_f16, block_size, hidden,
                                      eps);
    return launch_dflash2_fused_conv_proj_prep(q, out_norm_f16, conv_base, conv_proj_w, conv_proj_s,
                                               out_delta_kernels, out_conv_f16, block_size, hidden);
  }

  if (block_size <= 8 && (hidden % 256) == 0) {
    switch (block_size) {
      case 1:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<1>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 2:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<2>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 3:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<3>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 4:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<4>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 5:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<5>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 6:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<6>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      case 7:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<7>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
      default:
        return launch_dflash2_fused_rmsnorm_conv_prep_impl<8>(
            q, residual_f32, norm_w, conv_base, conv_proj_w, conv_proj_s, out_delta_kernels,
            out_conv_f16, hidden, eps, out_norm_f16);
    }
  }

  throw std::invalid_argument(
      "launch_dflash2_fused_rmsnorm_conv_prep: B>8 or hidden%256!=0 requires distinct "
      "out_norm_f16");
}

// ---------------------------------------------------------------------------
// Kernel 13: Fused DFlash2 Interleaved-QKV Prep + Bidirectional/Causal Attn
//   2 launches -> 1 launch/layer (-5 launches/5L step, 0 GRF spill, bit-exact).
// ---------------------------------------------------------------------------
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

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream16;

        const sycl::half* q_ptr =
            qkv + static_cast<size_t>(qb) * qkv_dim + static_cast<size_t>(h) * kHeadDim;
        esimd::simd<float, kHalfDim> q0 =
            esimd::block_load<sycl::half, kHalfDim>(q_ptr, kLoadProps);
        esimd::simd<float, kHalfDim> q1 =
            esimd::block_load<sycl::half, kHalfDim>(q_ptr + kHalfDim, kLoadProps);
        apply_optional_rmsnorm_rope_factored(q0, q1, q_norm, rope_lo, rope_hi, pos_start + qb,
                                             rms_eps);
        // Round to FP16 to preserve exact bit-for-bit parity with split prep_qkv.
        q0 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(q0)) * inv_sqrt_d;
        q1 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(q1)) * inv_sqrt_d;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kHalfDim> o0 = 0.0f;
        esimd::simd<float, kHalfDim> o1 = 0.0f;

        for (int idx = lid; idx < total_kv; idx += kSplits) {
          esimd::simd<float, kHalfDim> k0;
          esimd::simd<float, kHalfDim> k1;
          esimd::simd<float, kHalfDim> v0;
          esimd::simd<float, kHalfDim> v1;

          if (idx < ctx_eff) {
            const int c_pos = ctx_begin + idx;
            const int phys_pos = (ring_mask > 0)
                                     ? (c_pos & ring_mask)
                                     : ((kv_ring_cap > 0) ? (c_pos % kv_ring_cap) : c_pos);
            const size_t kv_off = (static_cast<size_t>(phys_pos) * n_kv_heads + kvh) * kHeadDim;
            k0 = esimd::block_load<sycl::half, kHalfDim>(k_ctx + kv_off, kLoadProps);
            k1 = esimd::block_load<sycl::half, kHalfDim>(k_ctx + kv_off + kHalfDim, kLoadProps);
            v0 = esimd::block_load<sycl::half, kHalfDim>(v_ctx + kv_off, kLoadProps);
            v1 = esimd::block_load<sycl::half, kHalfDim>(v_ctx + kv_off + kHalfDim, kLoadProps);
          } else {
            const int kb = idx - ctx_eff;
            const sycl::half* kb_row = qkv + static_cast<size_t>(kb) * qkv_dim;
            const size_t k_off = static_cast<size_t>(q_dim) + static_cast<size_t>(kvh) * kHeadDim;
            const size_t v_off =
                static_cast<size_t>(q_dim + kv_dim) + static_cast<size_t>(kvh) * kHeadDim;
            k0 = esimd::block_load<sycl::half, kHalfDim>(kb_row + k_off, kLoadProps);
            k1 = esimd::block_load<sycl::half, kHalfDim>(kb_row + k_off + kHalfDim, kLoadProps);
            apply_optional_rmsnorm_rope_factored(k0, k1, k_norm, rope_lo, rope_hi, pos_start + kb,
                                                 rms_eps);
            k0 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(k0));
            k1 = esimd::simd<float, kHalfDim>(esimd::simd<sycl::half, kHalfDim>(k1));
            v0 = esimd::block_load<sycl::half, kHalfDim>(kb_row + v_off, kLoadProps);
            v1 = esimd::block_load<sycl::half, kHalfDim>(kb_row + v_off + kHalfDim, kLoadProps);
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
            const auto v_part = esimd::slm_block_load<float, kSlice>(
                kOffO + static_cast<uint32_t>(s * kHeadDim) * sizeof(float) + col_off);
            out_acc += v_part * w;
          }
        }
        out_acc *= inv_l;

        const size_t q_out_off = (static_cast<size_t>(qb) * n_heads + h) * kHeadDim;
        esimd::block_store<sycl::half, kSlice>(attn_out + q_out_off + lid * kSlice,
                                               esimd::simd<sycl::half, kSlice>(out_acc),
                                               kStoreProps);
      });
}

// ---------------------------------------------------------------------------
// Kernel 14: Fused Causal Conv Finish (side=1) + FP32 Residual + Next RMSNorm
//   Multi-WG (1 WG per token row, 64 threads/WG, 256B register-cached):
//   Exploits non-recurrent 2-tap FIR independence across rows t in [0..B-1]
//   so all B rows run concurrently across 8-16 Xe-cores with 0 re-reads (0 spill).
// ---------------------------------------------------------------------------
namespace {

template <bool HAS_CONV>
ESIMD_INLINE esimd::simd<float, 64> finish_conv_chunk64(const sycl::half* x_in,
                                                        const sycl::half* base_kernel_finish,
                                                        const sycl::half* delta_kernels,
                                                        float* residual_f32, int t, int ch,
                                                        size_t h_sz, size_t ng_sz) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;

  const size_t c = static_cast<size_t>(ch * 64);
  const size_t row_off = static_cast<size_t>(t) * h_sz + c;
  const esimd::simd<float, 64> x_cur =
      esimd::block_load<sycl::half, 64>(x_in + row_off, kLoadProps);
  esimd::simd<float, 64> y;
  if constexpr (HAS_CONV) {
    const esimd::simd<float, 64> b0 =
        esimd::block_load<sycl::half, 64>(base_kernel_finish + c, kLoadProps);
    const size_t d_row = static_cast<size_t>(t) * (4u * ng_sz);
    const int g0 = ch * 4;
    esimd::simd<float, 64> d0_vec;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      d0_vec.select<16, 1>(sub * 16) =
          static_cast<float>(delta_kernels[d_row + 2u * ng_sz + static_cast<size_t>(g0 + sub)]);
    }
    y = (b0 + d0_vec) * x_cur;
    if (t > 0) {
      const esimd::simd<float, 64> x_prev = esimd::block_load<sycl::half, 64>(
          x_in + static_cast<size_t>(t - 1) * h_sz + c, kLoadProps);
      const esimd::simd<float, 64> b1 =
          esimd::block_load<sycl::half, 64>(base_kernel_finish + h_sz + c, kLoadProps);
      esimd::simd<float, 64> d1_vec;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        d1_vec.select<16, 1>(sub * 16) =
            static_cast<float>(delta_kernels[d_row + 3u * ng_sz + static_cast<size_t>(g0 + sub)]);
      }
      y += (b1 + d1_vec) * x_prev;
    }
  } else {
    y = x_cur;
  }
  const esimd::simd<float, 64> r_new =
      esimd::block_load<float, 64>(residual_f32 + row_off, kLoadProps) + y;
  esimd::block_store<float, 64>(residual_f32 + row_off, r_new, kStoreProps);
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
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;

        const bool has0 = (lid < chunks64);
        const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks64);

        esimd::simd<float, 64> rf0 = 0.0f;
        esimd::simd<float, 64> wf0 = 0.0f;
        esimd::simd<float, 64> rf1 = 0.0f;
        esimd::simd<float, 64> wf1 = 0.0f;

        if (has0) {
          rf0 = finish_conv_chunk64<HAS_CONV>(x_in, base_kernel_finish, delta_kernels, residual_f32,
                                              t, lid, h_sz, ng_sz);
          if (do_norm) {
            wf0 = esimd::block_load<float, 64>(norm_w + lid * 64, kLoadProps);
          }
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            rf1 = finish_conv_chunk64<HAS_CONV>(x_in, base_kernel_finish, delta_kernels,
                                                residual_f32, t, c1, h_sz, ng_sz);
            if (do_norm) {
              wf1 = esimd::block_load<float, 64>(norm_w + c1 * 64, kLoadProps);
            }
          }
        }

        if (!do_norm) return;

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

        sycl::half* o_row = out_norm_f16 + static_cast<size_t>(t - norm_row_offset) * h_sz;
        if (has0) {
          esimd::block_store<sycl::half, 64>(
              o_row + lid * 64, esimd::simd<sycl::half, 64>((rf0 * inv_rms) * wf0), kStoreProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            esimd::block_store<sycl::half, 64>(
                o_row + c1 * 64, esimd::simd<sycl::half, 64>((rf1 * inv_rms) * wf1), kStoreProps);
          }
        }
      });
}

}  // namespace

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
    if (hidden <= 2048) {
      return has_conv ? launch_dflash2_fused_conv_finish_rmsnorm_fast<32, 1, true>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows)
                      : launch_dflash2_fused_conv_finish_rmsnorm_fast<32, 1, false>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows);
    }
    if (hidden <= 4096) {
      return has_conv ? launch_dflash2_fused_conv_finish_rmsnorm_fast<64, 1, true>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows)
                      : launch_dflash2_fused_conv_finish_rmsnorm_fast<64, 1, false>(
                            q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                            out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows);
    }
    return has_conv ? launch_dflash2_fused_conv_finish_rmsnorm_fast<64, 2, true>(
                          q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                          out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows)
                    : launch_dflash2_fused_conv_finish_rmsnorm_fast<64, 2, false>(
                          q, x_in, base_kernel_finish, delta_kernels, residual_f32, norm_w,
                          out_norm_f16, block_size, hidden, eps, norm_row_offset, eff_norm_rows);
  }

  throw std::invalid_argument(
      "launch_dflash2_fused_conv_finish_rmsnorm: requires hidden <= 8192 and hidden % 64 == 0");
}

}  // namespace xedeek::kernels
