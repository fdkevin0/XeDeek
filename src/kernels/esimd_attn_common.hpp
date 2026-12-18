#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels::attn_detail {

namespace esimd = sycl::ext::intel::esimd;

// Clamped or raw elementwise sigmoid.
template <int kN, bool kClamp = false>
ESIMD_INLINE esimd::simd<float, kN> esimd_sigmoid(esimd::simd<float, kN> x) {
  if constexpr (kClamp) {
    x = esimd::min(esimd::max(x, -60.0f), 60.0f);
  }
  return 1.0f / (1.0f + esimd::exp(-x));
}

// Elementwise tanh via exp(-2|x|).
template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_tanh(esimd::simd<float, kN> x) {
  const esimd::simd<float, kN> ax = esimd::abs(x);
  const esimd::simd<float, kN> e = esimd::exp(-2.0f * ax);
  esimd::simd<float, kN> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, x < 0.0f);
  return t;
}

// One-step Newton-Raphson refined rsqrt(x) for FP32 RMSNorm/L2Norm parity.
ESIMD_INLINE float rsqrt_nr(float x) {
  const float inv = esimd::rsqrt(x);
  return inv * (1.5f - 0.5f * x * inv * inv);
}

// Reduce `kThreads` per-thread sum-of-squares from SLM into `inv_rms`.
template <int kThreads, bool kUseNr = false>
ESIMD_INLINE float slm_reduce_inv_rms(uint32_t slm_off, float inv_dim, float eps) {
  float sum_sq = 0.0f;
  if constexpr (kThreads == 36) {
    sum_sq = esimd::reduce<float>(esimd::slm_block_load<float, 32>(slm_off), std::plus<>{}) +
             esimd::reduce<float>(esimd::slm_block_load<float, 4>(slm_off + 32u * sizeof(float)),
                                  std::plus<>{});
  } else {
    sum_sq = esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(slm_off), std::plus<>{});
  }
  const float val = sum_sq * inv_dim + eps;
  if constexpr (kUseNr) return rsqrt_nr(val);
  return esimd::rsqrt(val);
}

// Optional fused attention output gate (Swish or Sigmoid).
template <AttnGateType kGateType, bool kHasGate, int kWidth, typename Props>
ESIMD_INLINE void apply_attn_gate(esimd::simd<float, kWidth>& acc, const sycl::half* gate_ptr,
                                  Props load_props) {
  if constexpr (kHasGate) {
    const esimd::simd<float, kWidth> gv =
        esimd::block_load<sycl::half, kWidth>(gate_ptr, load_props);
    if constexpr (kGateType == AttnGateType::kSwish) {
      acc *= gv / (1.0f + esimd::exp(-gv));
    } else if constexpr (kGateType == AttnGateType::kSigmoid) {
      acc *= 1.0f / (1.0f + esimd::exp(-gv));
    }
  } else {
    (void)acc;
    (void)gate_ptr;
    (void)load_props;
  }
}

template <AttnGateType kGateType, bool kHasGate, int kWidth>
ESIMD_INLINE void apply_attn_gate(esimd::simd<float, kWidth>& acc, const sycl::half* gate_ptr) {
  if constexpr (kHasGate) {
    const esimd::simd<float, kWidth> gv = esimd::block_load<sycl::half, kWidth>(gate_ptr);
    if constexpr (kGateType == AttnGateType::kSwish) {
      acc *= gv / (1.0f + esimd::exp(-gv));
    } else if constexpr (kGateType == AttnGateType::kSigmoid) {
      acc *= 1.0f / (1.0f + esimd::exp(-gv));
    }
  } else {
    (void)acc;
    (void)gate_ptr;
  }
}

// Final softmax normalization scale with optional learned attention sink logit.
ESIMD_INLINE float compute_sink_out_scale(float m_max, float l_sum, bool has_sink,
                                          float sink_logit) {
  if (has_sink) {
    const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
    const float exp_o = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
    const float denom = l_sum * exp_o + esimd::exp(sink_logit - final_max);
    return (denom > 0.0f) ? (exp_o / denom) : 0.0f;
  }
  return (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
}

// Half-split RoPE for head_dim=64 (32 cos/sin pairs per position).
ESIMD_INLINE esimd::simd<float, 64> apply_rope_64(esimd::simd<float, 64> x,
                                                  const sycl::half* rope_cos,
                                                  const sycl::half* rope_sin, int pos) {
  const size_t off = static_cast<size_t>(pos) * 32u;
  const esimd::simd<float, 32> c =
      esimd::block_load<sycl::half, 32>(rope_cos + off, esimd_lsc::kLoadCached32);
  const esimd::simd<float, 32> s =
      esimd::block_load<sycl::half, 32>(rope_sin + off, esimd_lsc::kLoadCached32);
  const esimd::simd<float, 32> x0 = x.select<32, 1>(0);
  const esimd::simd<float, 32> x1 = x.select<32, 1>(32);
  esimd::simd<float, 64> rot;
  rot.select<32, 1>(0) = x0 * c - x1 * s;
  rot.select<32, 1>(32) = x1 * c + x0 * s;
  return rot;
}

// Partition `seq_len` into 4-token-aligned split-KV ranges `[kv_begin, kv_end)`.
ESIMD_INLINE void compute_split_range(int seq_len, int split_id, int total_splits, int& kv_begin,
                                      int& kv_end) {
  const int total_blks = (seq_len + 3) / 4;
  const int blks_per_split = (total_blks + total_splits - 1) / total_splits;
  const int blk_begin = split_id * blks_per_split;
  int blk_end = blk_begin + blks_per_split;
  if (blk_end > total_blks) blk_end = total_blks;
  kv_begin = blk_begin * 4;
  kv_end = blk_end * 4;
  if (kv_end > seq_len) kv_end = seq_len;
}

// Scalar 1-token online softmax update; returns `exp_old` for rescaling O.
ESIMD_INLINE float online_softmax_step_scalar(float score, float& m_max, float& l_sum,
                                              float& p_out) {
  const float new_max = (score > m_max) ? score : m_max;
  const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
  p_out = esimd::exp(score - new_max);
  l_sum = l_sum * exp_old + p_out;
  m_max = new_max;
  return exp_old;
}

// Vector N-token online softmax update; returns `exp_old` for rescaling O.
template <int kN, bool kPartial>
ESIMD_INLINE float online_softmax_update_vec(const esimd::simd<float, kN>& dots,
                                             const esimd::simd_mask<kN>& invalid, float& m_max,
                                             float& l_sum, esimd::simd<float, kN>& p_out) {
  const float blk_max = esimd::hmax<float>(dots);
  const float new_max = (blk_max > m_max) ? blk_max : m_max;
  const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
  p_out = esimd::exp(dots - new_max);
  if constexpr (kPartial) {
    p_out.merge(0.0f, invalid);
  }
  l_sum = l_sum * exp_old + esimd::reduce<float>(p_out, std::plus<>{});
  m_max = new_max;
  return exp_old;
}

// Compute normalized split-KV merge weights from SLM `m_all`/`l_all` with optional sink logit.
template <int kSplitKv, bool kHasSink>
ESIMD_INLINE esimd::simd<float, kSplitKv> attn_slm_compute_weights(uint32_t slm_m_off,
                                                                   uint32_t slm_l_off,
                                                                   bool has_sink,
                                                                   float sink_logit) {
  const esimd::simd<float, kSplitKv> m_all = esimd::slm_block_load<float, kSplitKv>(slm_m_off);
  const esimd::simd<float, kSplitKv> l_all = esimd::slm_block_load<float, kSplitKv>(slm_l_off);
  float g_max = esimd::hmax<float>(m_all);
  if constexpr (kHasSink) {
    if (has_sink && sink_logit > g_max) g_max = sink_logit;
  } else {
    (void)has_sink;
    (void)sink_logit;
  }
  esimd::simd<float, kSplitKv> w_all = esimd::exp(m_all - g_max);
  w_all.merge(0.0f, l_all <= 0.0f);
  float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
  if constexpr (kHasSink) {
    if (has_sink) g_l += esimd::exp(sink_logit - g_max);
  }
  w_all *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  return w_all;
}

// Weighted SLM reduction over `kSplitKv` partial O slices for one thread's `kChunkD` slice.
template <int kSplitKv, int kChunkD>
ESIMD_INLINE esimd::simd<float, kChunkD> attn_slm_weighted_accum(
    uint32_t slm_o_off, uint32_t split_o_bytes, uint32_t d_byte_off,
    const esimd::simd<float, kSplitKv>& w_all) {
  esimd::simd<float, kChunkD> acc = 0.0f;
  for (int ks_id = 0; ks_id < kSplitKv; ++ks_id) {
    const float w = static_cast<float>(w_all[ks_id]);
    if (w > 0.0f) {
      acc += esimd::slm_block_load<float, kChunkD>(
                 slm_o_off + static_cast<uint32_t>(ks_id) * split_o_bytes + d_byte_off) *
             w;
    }
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Shared XMX DPAS FlashPrefill Primitives (HeadDim = 64 / 128 / 256)
// ---------------------------------------------------------------------------

// Stage Q[kMQ, kHeadDim] into SLM in DPAS A-ready layout (`kHeadDim/16` steps of `kMQ*16` halves).
template <int kHeadDim, int kMQ>
ESIMD_INLINE void prefill_stage_q_slm(const sycl::half* q_rot, int m_thr, int valid_q, int q_dim,
                                      int head, uint32_t q_thr_base) {
  constexpr int kDSteps = kHeadDim / 16;
  constexpr uint32_t kStepBytes = static_cast<uint32_t>(kMQ * 16) * sizeof(sycl::half);
  if (valid_q <= 0) return;
  esimd::simd<sycl::half, kHeadDim> qr[kMQ];
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    qr[r] = (r < valid_q) ? esimd::block_load<sycl::half, kHeadDim>(
                                q_rot + static_cast<size_t>(m_thr + r) * q_dim + head * kHeadDim,
                                esimd_lsc::kLoadCached64)
                          : esimd::simd<sycl::half, kHeadDim>(0);
  }
#pragma unroll
  for (int dstep = 0; dstep < kDSteps; ++dstep) {
    esimd::simd<sycl::half, kMQ * 16> a_blk;
#pragma unroll
    for (int r = 0; r < kMQ; ++r) {
      a_blk.template select<16, 1>(r * 16) = qr[r].template select<16, 1>(dstep * 16);
    }
    esimd::slm_block_store<sycl::half, kMQ * 16>(
        q_thr_base + static_cast<uint32_t>(dstep) * kStepBytes, a_blk);
  }
}

// Interleave 2 K tokens (16 halves each) into VNNI-2 SLM block via 8x 64-bit scatter.
ESIMD_INLINE void scatter_k_vnni_16(esimd::simd<sycl::half, 16> ka, esimd::simd<sycl::half, 16> kb,
                                    const esimd::simd<uint32_t, 8>& p_offs, uint32_t blk_base) {
  esimd::simd<uint32_t, 16> pairs;
  pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
  pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
  esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
}

// Pack 2 V tokens (`va_h`, `vb_h`, each `kNumDb * 8` halves) into VNNI-2 SLM blocks.
template <int kNumDb>
ESIMD_INLINE void pack_store_v_vnni_slm(esimd::simd<sycl::half, kNumDb * 8>& va_h,
                                        esimd::simd<sycl::half, kNumDb * 8>& vb_h,
                                        uint32_t v_half_base) {
#pragma unroll
  for (int db = 0; db < kNumDb; ++db) {
    esimd::simd<sycl::half, 16> vpack;
    vpack.select<8, 2>(0) = va_h.template select<8, 1>(db * 8);
    vpack.select<8, 2>(1) = vb_h.template select<8, 1>(db * 8);
    esimd::slm_block_store<sycl::half, 16>(v_half_base + static_cast<uint32_t>(db) * 256u, vpack);
  }
}

// Per-row masked online softmax update for XMX DPAS prefill tiles, rescaling `o_tile[0..kNumDb)`.
template <int kBN, int kMQ, int kNumDb>
ESIMD_INLINE esimd::simd<float, kBN> prefill_online_softmax_row(
    esimd::simd<float, kBN> sc, const esimd::simd_mask<kBN>& invalid, int r, float (&m_max)[kMQ],
    float (&l_sum)[kMQ], esimd::simd<float, kMQ * 8> (&o_tile)[kNumDb]) {
  sc.merge(-1e30f, invalid);
  esimd::simd<float, kBN> p;
  const float exp_old = online_softmax_update_vec<kBN, true>(sc, invalid, m_max[r], l_sum[r], p);
#pragma unroll
  for (int db = 0; db < kNumDb; ++db) {
    o_tile[db].template select<8, 1>(r * 8) *= exp_old;
  }
  return p;
}

}  // namespace xedeek::kernels::attn_detail
