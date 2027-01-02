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

// Optional fused attention output gate (Swish or Sigmoid) selected at runtime via `gate_flags`
// (0 = kNone, 1 = kSigmoid, 2 = kSwish). Checked once in the post-loop epilogue.
template <int kN>
ESIMD_INLINE esimd::simd<float, kN> apply_gate_vec_runtime(const esimd::simd<float, kN>& z,
                                                           uint32_t gate_flags) {
  if (gate_flags == static_cast<uint32_t>(AttnGateType::kSwish)) {
    return z / (1.0f + esimd::exp(-z));
  }
  if (gate_flags == static_cast<uint32_t>(AttnGateType::kSigmoid)) {
    return 1.0f / (1.0f + esimd::exp(-z));
  }
  return esimd::simd<float, kN>(1.0f);
}

template <int kWidth, typename Props>
ESIMD_INLINE void apply_attn_gate_runtime(esimd::simd<float, kWidth>& acc, uint32_t gate_flags,
                                          const sycl::half* gate_ptr, Props load_props) {
  if (gate_flags != 0u && gate_ptr != nullptr) {
    const esimd::simd<float, kWidth> gv =
        esimd::block_load<sycl::half, kWidth>(gate_ptr, load_props);
    acc *= apply_gate_vec_runtime(gv, gate_flags);
  }
}

template <int kWidth>
ESIMD_INLINE void apply_attn_gate_runtime(esimd::simd<float, kWidth>& acc, uint32_t gate_flags,
                                          const sycl::half* gate_ptr) {
  if (gate_flags != 0u && gate_ptr != nullptr) {
    const esimd::simd<float, kWidth> gv = esimd::block_load<sycl::half, kWidth>(gate_ptr);
    acc *= apply_gate_vec_runtime(gv, gate_flags);
  }
}

// Q4_0 128-element nibble dot product (2x 64-elem halves, 4x 32-elem sub-blocks with affine scale+min).
template <typename QElem>
ESIMD_INLINE float q4_dot_128(esimd::simd<QElem, 64> q_lo, esimd::simd<QElem, 64> q_hi,
                              const esimd::simd<float, 4>& q_sum,
                              const esimd::simd<uint8_t, 64>& kb,
                              const esimd::simd<sycl::half, 8>& sz_h) {
  esimd::simd<uint8_t, 64> lo = kb & uint8_t(0x0F);
  esimd::simd<uint8_t, 64> hi = kb >> uint8_t(4);
  const esimd::simd<float, 8> sz = sz_h;
  const esimd::simd<float, 32> acc =
      esimd::simd<float, 32>(q_lo.template select<32, 1>(0)) *
          esimd::simd<float, 32>(lo.select<32, 1>(0)) * static_cast<float>(sz[0]) +
      esimd::simd<float, 32>(q_lo.template select<32, 1>(32)) *
          esimd::simd<float, 32>(lo.select<32, 1>(32)) * static_cast<float>(sz[1]) +
      esimd::simd<float, 32>(q_hi.template select<32, 1>(0)) *
          esimd::simd<float, 32>(hi.select<32, 1>(0)) * static_cast<float>(sz[2]) +
      esimd::simd<float, 32>(q_hi.template select<32, 1>(32)) *
          esimd::simd<float, 32>(hi.select<32, 1>(32)) * static_cast<float>(sz[3]);
  return esimd::reduce<float>(acc, std::plus<>{}) +
         static_cast<float>(q_sum[0]) * static_cast<float>(sz[4]) +
         static_cast<float>(q_sum[1]) * static_cast<float>(sz[5]) +
         static_cast<float>(q_sum[2]) * static_cast<float>(sz[6]) +
         static_cast<float>(q_sum[3]) * static_cast<float>(sz[7]);
}

// Q4_0 128-element nibble V accumulation (updates 2x 64-elem O halves and 4-elem deferred min bias).
ESIMD_INLINE void q4_accum_v_128(esimd::simd<float, 64>& o_lo, esimd::simd<float, 64>& o_hi,
                                 esimd::simd<float, 4>& o_bias, const esimd::simd<uint8_t, 64>& vb,
                                 const esimd::simd<sycl::half, 8>& sz_h, float pt) {
  esimd::simd<float, 8> sz = sz_h;
  const esimd::simd<float, 4> ws = sz.select<4, 1>(0) * pt;
  o_bias += sz.select<4, 1>(4) * pt;
  esimd::simd<uint8_t, 64> vlo = vb & uint8_t(0x0F);
  esimd::simd<uint8_t, 64> vhi = vb >> uint8_t(4);
  o_lo.select<32, 1>(0) += esimd::simd<float, 32>(vlo.select<32, 1>(0)) * static_cast<float>(ws[0]);
  o_lo.select<32, 1>(32) +=
      esimd::simd<float, 32>(vlo.select<32, 1>(32)) * static_cast<float>(ws[1]);
  o_hi.select<32, 1>(0) += esimd::simd<float, 32>(vhi.select<32, 1>(0)) * static_cast<float>(ws[2]);
  o_hi.select<32, 1>(32) +=
      esimd::simd<float, 32>(vhi.select<32, 1>(32)) * static_cast<float>(ws[3]);
}

// Initialize online-softmax `(m_max, l_sum)` with optional learned attention sink logit.
// For multi-split Split-KV, pass `apply_sink = (split_id == 0)` so the sink logit is folded
// exactly once before cross-split log-sum-exp reduction (zero extra `exp()` calls).
ESIMD_INLINE void init_online_softmax(const float* sinks, int head, bool apply_sink, float& m_max,
                                      float& l_sum) {
  if (apply_sink && sinks != nullptr) {
    m_max = sinks[head];
    l_sum = 1.0f;
  } else {
    m_max = -1e30f;
    l_sum = 0.0f;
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

// Weighted global-memory Stage-2 reduction over `kSplitKv` partial `(m, l, O)` split-KV slices.
template <int kSplitKv, int kHeadDim, int kChunkD>
ESIMD_INLINE esimd::simd<float, kChunkD> gqa_split_s2_reduce(const float* split_scratch, int tok,
                                                             int head, int m, int n_heads,
                                                             int d_off) {
  constexpr auto kL2Props = xedeek::esimd_lsc::kLoadCached32;
  const size_t ml_stride = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kSplitKv;
  const size_t base_ml = (static_cast<size_t>(tok) * n_heads + head) * kSplitKv;

  const esimd::simd<float, kSplitKv> m_all =
      esimd::block_load<float, kSplitKv>(split_scratch + base_ml, kL2Props);
  const esimd::simd<float, kSplitKv> l_all =
      esimd::block_load<float, kSplitKv>(split_scratch + ml_stride + base_ml, kL2Props);
  const float g_max = esimd::hmax<float>(m_all);
  esimd::simd<float, kSplitKv> w_all = esimd::exp(m_all - g_max);
  w_all.merge(0.0f, l_all <= 0.0f);
  const float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
  w_all *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

  esimd::simd<float, kChunkD> acc = 0.0f;
  const float* o_head_base = split_scratch + 2u * ml_stride + base_ml * kHeadDim + d_off;
#pragma unroll
  for (int p = 0; p < kSplitKv; p += 4) {
    const esimd::simd<float, kChunkD> v0 = esimd::block_load<float, kChunkD>(
        o_head_base + static_cast<size_t>(p + 0) * kHeadDim, kL2Props);
    const esimd::simd<float, kChunkD> v1 = esimd::block_load<float, kChunkD>(
        o_head_base + static_cast<size_t>(p + 1) * kHeadDim, kL2Props);
    const esimd::simd<float, kChunkD> v2 = esimd::block_load<float, kChunkD>(
        o_head_base + static_cast<size_t>(p + 2) * kHeadDim, kL2Props);
    const esimd::simd<float, kChunkD> v3 = esimd::block_load<float, kChunkD>(
        o_head_base + static_cast<size_t>(p + 3) * kHeadDim, kL2Props);
    acc += v0 * static_cast<float>(w_all[p + 0]) + v1 * static_cast<float>(w_all[p + 1]) +
           v2 * static_cast<float>(w_all[p + 2]) + v3 * static_cast<float>(w_all[p + 3]);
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

// Shared WG/thread coordinate computation for XMX DPAS FlashPrefill.
ESIMD_INLINE void prefill_wg_bounds(int wg, int lid, int q_wg_tiles, int gqa_ratio, int m,
                                    int pos_start, int bm, int mq, int& head, int& kvh, int& wg_m0,
                                    int& wg_max_kv, int& m_thr, int& valid_q) {
  head = wg / q_wg_tiles;
  const int qb_wg = wg % q_wg_tiles;
  kvh = head / gqa_ratio;
  wg_m0 = qb_wg * bm;
  const int wg_valid_m = ((m - wg_m0) < bm) ? (m - wg_m0) : bm;
  wg_max_kv = pos_start + wg_m0 + wg_valid_m;
  m_thr = wg_m0 + lid * mq;
  valid_q = m - m_thr;
  if (valid_q < 0) valid_q = 0;
  if (valid_q > mq) valid_q = mq;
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

// Gather 4x8 DPAS score tiles into one 32-element row, apply scale, online softmax, and pack P_h.
template <int kMQ, int kNumDb, bool kScaleKs>
ESIMD_INLINE void prefill_softmax_pack32_row(
    int r, esimd::simd<float, kMQ * 8>& s0, esimd::simd<float, kMQ * 8>& s1,
    esimd::simd<float, kMQ * 8>& s2, esimd::simd<float, kMQ * 8>& s3,
    const esimd::simd<float, 32>& ks_all, const esimd::simd_mask<32>& invalid, float (&m_max)[kMQ],
    float (&l_sum)[kMQ], esimd::simd<float, kMQ * 8> (&o_tile)[kNumDb],
    esimd::simd<sycl::half, kMQ * 16>& p_lo, esimd::simd<sycl::half, kMQ * 16>& p_hi) {
  esimd::simd<float, 32> sc;
  sc.select<8, 1>(0) = s0.template select<8, 1>(r * 8);
  sc.select<8, 1>(8) = s1.template select<8, 1>(r * 8);
  sc.select<8, 1>(16) = s2.template select<8, 1>(r * 8);
  sc.select<8, 1>(24) = s3.template select<8, 1>(r * 8);
  if constexpr (kScaleKs) sc *= ks_all;
  esimd::simd<float, 32> p =
      prefill_online_softmax_row<32, kMQ, kNumDb>(sc, invalid, r, m_max, l_sum, o_tile);
  p_lo.template select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(0));
  p_hi.template select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(16));
}

// Final normalization (with optional learned sink) + coalesced FP16 store for XMX DPAS prefill.
template <int kHeadDim, int kMQ, int kNumDb>
ESIMD_INLINE void prefill_final_norm_store(esimd::simd<float, kMQ * 8> (&o_tile)[kNumDb],
                                           const float (&m_max)[kMQ], const float (&l_sum)[kMQ],
                                           bool has_sink, float sink_logit, int m_thr, int valid_q,
                                           int q_dim, int head, sycl::half* out_p) {
  if (valid_q <= 0) return;
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    if (r < valid_q) {
      const float out_scale = compute_sink_out_scale(m_max[r], l_sum[r], has_sink, sink_logit);
      esimd::simd<sycl::half, kHeadDim> out_h;
#pragma unroll
      for (int db = 0; db < kNumDb; ++db) {
        out_h.template select<8, 1>(db * 8) =
            esimd::simd<sycl::half, 8>(o_tile[db].template select<8, 1>(r * 8) * out_scale);
      }
      const size_t q_off =
          static_cast<size_t>(m_thr + r) * q_dim + static_cast<size_t>(head) * kHeadDim;
      esimd::block_store<sycl::half, kHeadDim>(out_p + q_off, out_h, esimd_lsc::kStoreStream64);
    }
  }
}

// Construct canonical `FusedQknormRopeKvwriteParams` for head_dim=128 or 256.
template <int kHeadDim>
inline ::xedeek::FusedQknormRopeKvwriteParams make_kvwrite_params(
    const sycl::half* qkv, const float* q_norm, const float* k_norm, const float* rope_cos,
    const float* rope_sin, sycl::half* q_out, int8_t* k_pages, sycl::half* k_scales,
    int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps, uint32_t kv_flags) {
  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim, kv_dim = n_kv_heads * kHeadDim;
  return ::xedeek::FusedQknormRopeKvwriteParams{
      qkv,         q_norm,        k_norm,
      rope_cos,    rope_sin,      q_out,
      page_table,  k_pages,       k_scales,
      v_pages,     v_scales,      pos_start_dev,
      total_heads, pos_start_imm, q_dim + 2 * kv_dim,
      n_heads,     q_dim,         n_kv_heads,
      kv_dim,      eps,           kv_flags,
      0u,
  };
}

// Accumulate one QSA indexer key token (load -> optional RMSNorm -> scaled cache accumulate).
template <typename LoadProps, typename StoreProps>
ESIMD_INLINE void qsa_indexer_load_norm_accum_k(const sycl::half* src, int pos, int compress,
                                                float inv_compress, bool has_norm,
                                                const esimd::simd<float, 64>& kn0,
                                                const esimd::simd<float, 64>& kn1, float eps,
                                                float* k_idx_cache, float* k_idx_causal_out, int t,
                                                LoadProps load_props, StoreProps store_props) {
  esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(src + 0, load_props);
  esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(src + 64, load_props);
  if (has_norm) {
    const float inv_rms = esimd::rsqrt(
        esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) * (1.0f / 128.0f) + eps);
    k0 = k0 * inv_rms * kn0;
    k1 = k1 * inv_rms * kn1;
  }
  const int bid = pos / compress;
  const int slot = pos % compress;
  k0 *= inv_compress;
  k1 *= inv_compress;
  float* dst = k_idx_cache + static_cast<size_t>(bid) * 128u;
  if (slot != 0) {
    k0 += esimd::block_load<float, 64>(dst + 0, load_props);
    k1 += esimd::block_load<float, 64>(dst + 64, load_props);
  }
  esimd::block_store<float, 64>(dst + 0, k0, store_props);
  esimd::block_store<float, 64>(dst + 64, k1, store_props);
  if (k_idx_causal_out != nullptr) {
    float* cdst = k_idx_causal_out + static_cast<size_t>(t) * 128u;
    esimd::block_store<float, 64>(cdst + 0, k0, store_props);
    esimd::block_store<float, 64>(cdst + 64, k1, store_props);
  }
}

// Combined WG state for XMX DPAS FlashPrefill (reduces local setup boilerplate).
template <int kMQ, int kNumDb>
struct PrefillWgState {
  int lid, head, kvh, wg_m0, wg_max_kv, m_thr, valid_q;
  int k_nb, v_ks, v_p;
  float m_max[kMQ], l_sum[kMQ];
  esimd::simd<float, kMQ * 8> o_tile[kNumDb];
  esimd::simd<uint32_t, 8> p_offs;
};

template <int kHeadDim, int kBM, int kMQ, int kNumDb, uint32_t kSlmBytes, typename Params>
ESIMD_INLINE PrefillWgState<kMQ, kNumDb> prefill_init_wg(sycl::nd_item<1> item, const Params& prm) {
  if constexpr (kSlmBytes > 0u) esimd::slm_init<kSlmBytes>();
  PrefillWgState<kMQ, kNumDb> st;
  const int wg = static_cast<int>(item.get_group(0));
  st.lid = static_cast<int>(item.get_local_id(0));
  prefill_wg_bounds(wg, st.lid, prm.q_wg_tiles, prm.gqa_ratio, prm.m, prm.pos_start, kBM, kMQ,
                    st.head, st.kvh, st.wg_m0, st.wg_max_kv, st.m_thr, st.valid_q);
  const uint32_t q_thr_base = static_cast<uint32_t>(st.lid * (kHeadDim / 16)) * 128u;
  prefill_stage_q_slm<kHeadDim, kMQ>(static_cast<const sycl::half*>(prm.q_rot), st.m_thr,
                                     st.valid_q, prm.q_dim, st.head, q_thr_base);
  float init_m = -1e30f;
  float init_l = 0.0f;
  init_online_softmax(prm.sinks, st.head, true, init_m, init_l);
#pragma unroll
  for (int r = 0; r < kMQ; ++r) {
    st.m_max[r] = init_m;
    st.l_sum[r] = init_l;
  }
#pragma unroll
  for (int db = 0; db < kNumDb; ++db) st.o_tile[db] = 0.0f;
  st.k_nb = st.lid >> 2;
  st.v_ks = st.lid >> 3;
  st.v_p = st.lid & 7;
  st.p_offs = esimd::simd<uint32_t, 8>(static_cast<uint32_t>(st.lid & 3) * 8u, 32u);
  return st;
}

// Compute paged KV slot range and base token offset for page `p_idx`.
ESIMD_INLINE size_t paged_kv_page_bounds(const int32_t* page_table, int p_idx, int kv_begin,
                                         int kv_end, int page_tokens, int n_kv_heads, int kvh,
                                         int& slot_begin, int& slot_end) {
  const int page_id = page_table[p_idx];
  const int page_tok0 = p_idx * page_tokens;
  slot_begin = (kv_begin > page_tok0) ? (kv_begin - page_tok0) : 0;
  slot_end = (kv_end < page_tok0 + page_tokens) ? (kv_end - page_tok0) : page_tokens;
  return (static_cast<size_t>(page_id) * n_kv_heads + kvh) * page_tokens;
}

// Shared GDN a/b FP16 projection dot loop + SLM scalar reduction stores (used by fused & standalone).
template <int M_TILE, int kVec, int kSlmStride, typename WProps, typename AProps>
ESIMD_INLINE void gdn_ab_proj_dot_slm(const sycl::half* wa_row, const sycl::half* wb_row,
                                      const sycl::half* x, size_t h_sz, int active_m, int c_begin,
                                      int c_end, int c_step, int tid, WProps w_props,
                                      AProps a_props) {
  esimd::simd<float, kVec> acc_a[M_TILE];
  esimd::simd<float, kVec> acc_b[M_TILE];
#pragma unroll
  for (int t = 0; t < M_TILE; ++t) {
    acc_a[t] = 0.0f;
    acc_b[t] = 0.0f;
  }
  int c = c_begin;
  if constexpr (kVec == 32) {
    if (c_step == 32) {
      for (; c + 64 <= c_end; c += 64) {
        esimd::simd<sycl::half, 64> wah = esimd::block_load<sycl::half, 64>(wa_row + c, w_props);
        esimd::simd<sycl::half, 64> wbh = esimd::block_load<sycl::half, 64>(wb_row + c, w_props);
        const esimd::simd<float, 32> a0 = wah.select<32, 1>(0), a1 = wah.select<32, 1>(32);
        const esimd::simd<float, 32> b0 = wbh.select<32, 1>(0), b1 = wbh.select<32, 1>(32);
#pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
          const int row = (t < active_m) ? t : 0;
          esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
              x + static_cast<size_t>(row) * h_sz + static_cast<size_t>(c), a_props);
          const esimd::simd<float, 32> x0 = xh.select<32, 1>(0), x1 = xh.select<32, 1>(32);
          acc_a[t] += x0 * a0 + x1 * a1;
          acc_b[t] += x0 * b0 + x1 * b1;
        }
      }
    }
  }
  for (; c < c_end; c += c_step) {
    const esimd::simd<float, kVec> av = esimd::block_load<sycl::half, kVec>(wa_row + c, w_props);
    const esimd::simd<float, kVec> bv = esimd::block_load<sycl::half, kVec>(wb_row + c, w_props);
#pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
      const int row = (t < active_m) ? t : 0;
      const esimd::simd<float, kVec> xv = esimd::block_load<sycl::half, kVec>(
          x + static_cast<size_t>(row) * h_sz + static_cast<size_t>(c), a_props);
      acc_a[t] += xv * av;
      acc_b[t] += xv * bv;
    }
  }
#pragma unroll
  for (int t = 0; t < M_TILE; ++t) {
    esimd::slm_scalar_store<float>(static_cast<uint32_t>(t * kSlmStride + tid) * 4u,
                                   esimd::reduce<float>(acc_a[t], std::plus<>{}));
    esimd::slm_scalar_store<float>(static_cast<uint32_t>((M_TILE + t) * kSlmStride + tid) * 4u,
                                   esimd::reduce<float>(acc_b[t], std::plus<>{}));
  }
}

// Shared causal depthwise conv1d (k=4) + optional bias + SiLU + 4-slot ring update for 64 channels.
// Supports strided inputs (`in_stride`, `in_col_off`) for Mamba-2 and contiguous inputs for GDN.
template <int kFixedM>
ESIMD_INLINE void conv4_silu_ring_chunk(int cid, int m, int channels, size_t in_stride,
                                        size_t in_col_off, int pos0, const sycl::half* x_in,
                                        const float* conv_w, const float* conv_bias,
                                        sycl::half* conv_state, sycl::half* x_out) {
  const size_t c_off = static_cast<size_t>(cid) * 64u;
  const size_t c_stride = static_cast<size_t>(channels);
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

  const esimd::simd<float, 64> w0 =
      esimd::block_load<float, 64>(conv_w + 0u * c_stride + c_off, kLoadProps);
  const esimd::simd<float, 64> w1 =
      esimd::block_load<float, 64>(conv_w + 1u * c_stride + c_off, kLoadProps);
  const esimd::simd<float, 64> w2 =
      esimd::block_load<float, 64>(conv_w + 2u * c_stride + c_off, kLoadProps);
  const esimd::simd<float, 64> w3 =
      esimd::block_load<float, 64>(conv_w + 3u * c_stride + c_off, kLoadProps);
  esimd::simd<sycl::half, 64> s0 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 3) & 3) * c_stride + c_off, kLoadProps);
  esimd::simd<sycl::half, 64> s1 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 2) & 3) * c_stride + c_off, kLoadProps);
  esimd::simd<sycl::half, 64> s2 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 1) & 3) * c_stride + c_off, kLoadProps);

  const bool has_bias = (conv_bias != nullptr);
  esimd::simd<float, 64> bf = 0.0f;
  if (has_bias) {
    bf = esimd::block_load<float, 64>(conv_bias + c_off, kLoadProps);
  }

  const int n_tok = (kFixedM > 0) ? kFixedM : m;
  for (int tok = 0; tok < n_tok; ++tok) {
    const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
        x_in + static_cast<size_t>(tok) * in_stride + in_col_off + c_off, kLoadProps);
    if (kFixedM > 0 || tok >= m - 4) {
      const int slot_cur = (pos0 + tok) & 3;
      esimd::block_store<sycl::half, 64>(
          conv_state + static_cast<size_t>(slot_cur) * c_stride + c_off, xh, kStoreProps);
    }
    esimd::simd<float, 64> acc = w0 * esimd::simd<float, 64>(s0) + w1 * esimd::simd<float, 64>(s1) +
                                 w2 * esimd::simd<float, 64>(s2) + w3 * esimd::simd<float, 64>(xh);
    if (has_bias) acc += bf;
    const esimd::simd<float, 64> y = acc / (1.0f + esimd::exp(-acc));
    esimd::block_store<sycl::half, 64>(x_out + static_cast<size_t>(tok) * c_stride + c_off,
                                       esimd::simd<sycl::half, 64>(y), kStoreProps);
    s0 = s1;
    s1 = s2;
    s2 = xh;
  }
}

}  // namespace xedeek::kernels::attn_detail
