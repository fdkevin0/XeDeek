#pragma once

// Shared ESIMD device helpers for Inkling-2-Mini looped-depth & DSpark MTP kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_attn_common.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

inline constexpr int kInklingCrossPassRank = 64;
inline constexpr int kInklingDsparkCands = 256;

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Shared ESIMD Device Helpers for Inkling-2-Mini & DSpark MTP Drafter
// ---------------------------------------------------------------------------

namespace {

#define LOOP_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline

constexpr float kInvSqrt5 = 0.4472135954999579f;
constexpr float kInvSqrt9 = 0.3333333333333333f;

template <typename T>
LOOP_INLINE T select3(int s, T a0, T a1, T a2) {
  return (s == 0) ? a0 : ((s == 1) ? a1 : a2);
}

using attn_detail::esimd_tanh;
using attn_detail::rsqrt_nr;

LOOP_INLINE float l2_clip_fac(float norm, float clip) {
  float fac = clip / (norm + 1e-6f);
  return (fac > 1.0f) ? 1.0f : fac;
}

template <int kN>
LOOP_INLINE esimd::simd<float, kN> esimd_sigmoid60(esimd::simd<float, kN> x) {
  return attn_detail::esimd_sigmoid<kN, true>(x);
}

template <int kN>
LOOP_INLINE esimd::simd<sycl::half, kN> eval_softcap_swiglu(esimd::simd<float, kN> g_raw,
                                                            esimd::simd<float, kN> u_raw,
                                                            float gate_cap, float up_cap) {
  const esimd::simd<float, kN> g_cap =
      (gate_cap > 0.0f) ? (esimd_tanh(g_raw * (1.0f / gate_cap)) * gate_cap) : g_raw;
  const esimd::simd<float, kN> u_cap =
      (up_cap > 0.0f) ? (esimd_tanh(u_raw * (1.0f / up_cap)) * up_cap) : u_raw;
  return esimd::simd<sycl::half, kN>((g_cap * esimd_sigmoid60(g_raw)) * u_cap);
}

LOOP_INLINE void slm_put_f32(uint32_t byte_off, float v) {
  esimd::slm_block_store<float, 1>(byte_off, esimd::simd<float, 1>(v));
}

template <int kThreads>
LOOP_INLINE float reduce_slm_sum(uint32_t base_off) {
  if constexpr (kThreads == 36) {
    return esimd::reduce<float>(esimd::slm_block_load<float, 32>(base_off), std::plus<>{}) +
           esimd::reduce<float>(esimd::slm_block_load<float, 4>(base_off + 32u * sizeof(float)),
                                std::plus<>{});
  } else {
    return esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(base_off), std::plus<>{});
  }
}

template <int kThreads, bool kUseNr = true>
LOOP_INLINE float slm_rmsnorm_inv(int lid, float sq, uint32_t base_off, float inv_hidden,
                                  float eps) {
  slm_put_f32(base_off + static_cast<uint32_t>(lid) * sizeof(float), sq);
  esimd::barrier();
  return attn_detail::slm_reduce_inv_rms<kThreads, kUseNr>(base_off, inv_hidden, eps);
}

template <int kThreads, int kSlmStride, int kMaxCand>
LOOP_INLINE void depth_norm_softmax_slm(int lid, int n_blocks, uint32_t off_dot, uint32_t off_alpha,
                                        float inv_rms, float inv_sqrt_hidden) {
  const int n_cand = n_blocks + 1;
  if (lid == 0) {
    float lvals[kMaxCand];
    float max_l = -1e30f;
#pragma unroll
    for (int b = 0; b < kMaxCand; ++b) {
      lvals[b] = -1e30f;
      if (b < n_cand) {
        float dot = reduce_slm_sum<kThreads>(off_dot +
                                             static_cast<uint32_t>(b * kSlmStride) * sizeof(float));
        if (b == n_blocks) dot *= inv_rms;
        lvals[b] = dot * inv_sqrt_hidden;
        if (lvals[b] > max_l) max_l = lvals[b];
      }
    }
    esimd::simd<float, 8> probs = 0.0f;
    float sum_e = 0.0f;
#pragma unroll
    for (int b = 0; b < kMaxCand; ++b) {
      if (b < n_cand) {
        const float e = esimd::exp(lvals[b] - max_l);
        probs[b] = e;
        sum_e += e;
      }
    }
    esimd::slm_block_store<float, 8>(off_alpha, probs * (1.0f / sum_e));
  }
  esimd::barrier();
}

template <bool kUnroll4, typename AProps, typename BProps>
LOOP_INLINE float dot_f16_vec64(const sycl::half* a, const sycl::half* b, int k_begin, int k_end,
                                AProps a_props, BProps b_props) {
  esimd::simd<float, 64> acc = 0.0f;
  int k = k_begin;
  if constexpr (kUnroll4) {
    for (; k + 256 <= k_end; k += 256) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(a + k + u * 64, a_props)) *
               esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(b + k + u * 64, b_props));
      }
    }
  }
  for (; k < k_end; k += 64) {
    acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(a + k, a_props)) *
           esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(b + k, b_props));
  }
  return esimd::reduce<float>(acc, std::plus<>{});
}

template <int kVec>
LOOP_INLINE void load_sconv4_weights(const float* w_static, int stride, int c,
                                     esimd::simd<float, kVec>& w0, esimd::simd<float, kVec>& w1,
                                     esimd::simd<float, kVec>& w2, esimd::simd<float, kVec>& w3) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  w0 = esimd::block_load<float, kVec>(w_static + c, kLoadProps);
  w1 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(stride) + c, kLoadProps);
  w2 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(2 * stride) + c, kLoadProps);
  w3 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(3 * stride) + c, kLoadProps);
}

template <int kN>
LOOP_INLINE int32_t argmax_idx_tie_low(const esimd::simd<float, kN>& vals,
                                       const esimd::simd<int32_t, kN>& idxs, float max_val,
                                       int32_t sentinel = 0x7FFFFFFF) {
  esimd::simd<int32_t, kN> masked = sentinel;
  masked.merge(idxs, vals == max_val);
  return esimd::hmin<int32_t>(masked);
}

template <int kVec>
LOOP_INLINE float dot_f16_dual(const sycl::half* a, const sycl::half* b, int c_begin, int c_end,
                               auto a_props, auto b_props) {
  esimd::simd<float, kVec> acc0 = 0.0f, acc1 = 0.0f;
  int c = c_begin;
  for (; c + 2 * kVec <= c_end; c += 2 * kVec) {
    esimd::simd<sycl::half, 2 * kVec> xh = esimd::block_load<sycl::half, 2 * kVec>(a + c, a_props);
    esimd::simd<sycl::half, 2 * kVec> wh = esimd::block_load<sycl::half, 2 * kVec>(b + c, b_props);
    acc0 += esimd::simd<float, kVec>(xh.template select<kVec, 1>(0)) *
            esimd::simd<float, kVec>(wh.template select<kVec, 1>(0));
    acc1 += esimd::simd<float, kVec>(xh.template select<kVec, 1>(kVec)) *
            esimd::simd<float, kVec>(wh.template select<kVec, 1>(kVec));
  }
  for (; c < c_end; c += kVec) {
    acc0 += esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(a + c, a_props)) *
            esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(b + c, b_props));
  }
  return esimd::reduce<float>(acc0 + acc1, std::plus<>{});
}

// Dual-pipe FP32-FMA W4A16_G128 nibble dequant + accumulate (1-token or 2-token shared weight load).
template <bool kDualTok>
LOOP_INLINE void w4a16_accum_chunk(esimd::simd<uint32_t, 64>& w64,
                                   const esimd::simd<float, 32>& xf0,
                                   const esimd::simd<float, 32>& xf1, bool has1,
                                   esimd::simd<float, 16>& f0_a, esimd::simd<float, 16>& f0_b,
                                   esimd::simd<float, 16>& f1_a, esimd::simd<float, 16>& f1_b) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
    esimd::simd<uint32_t, kTileN> p_hi = p >> 16;
    auto pair_fma = [&](uint32_t mask, uint32_t exp_bits, float bias, int k_lo, int k_hi)
                        SYCL_ESIMD_FUNCTION {
                          esimd::simd<uint32_t, kTileN> b_lo = (p & mask) | exp_bits;
                          esimd::simd<uint32_t, kTileN> b_hi = (p_hi & mask) | exp_bits;
                          esimd::simd<float, kTileN> w_lo = b_lo.bit_cast_view<float>() - bias;
                          esimd::simd<float, kTileN> w_hi = b_hi.bit_cast_view<float>() - bias;
                          f0_a += w_lo * static_cast<float>(xf0[k_lo]);
                          f0_b += w_hi * static_cast<float>(xf0[k_hi]);
                          if constexpr (kDualTok) {
                            if (has1) {
                              f1_a += w_lo * static_cast<float>(xf1[k_lo]);
                              f1_b += w_hi * static_cast<float>(xf1[k_hi]);
                            }
                          }
                        };
    pair_fma(0x0000000Fu, 0x4B000000u, 8388616.0f, sub * 8 + 0, sub * 8 + 4);
    pair_fma(0x000000F0u, 0x49000000u, 524296.0f, sub * 8 + 1, sub * 8 + 5);
    pair_fma(0x00000F00u, 0x47000000u, 32776.0f, sub * 8 + 2, sub * 8 + 6);
    pair_fma(0x0000F000u, 0x45000000u, 2056.0f, sub * 8 + 3, sub * 8 + 7);
  }
}

template <bool kDualTok, bool kGateUp>
LOOP_INLINE void w4a16_accum_kgroup(const uint32_t* w0_ptr, const uint32_t* w1_ptr,
                                    const sycl::half* x0_ptr, const sycl::half* x1_ptr,
                                    const sycl::half* s0_ptr, const sycl::half* s1_ptr, bool has1,
                                    esimd::simd<float, 16>& acc0_0, esimd::simd<float, 16>& acc0_1,
                                    esimd::simd<float, 16>& acc1_0,
                                    esimd::simd<float, 16>& acc1_1) {
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
  esimd::simd<float, 16> f0_a = 0.0f, f0_b = 0.0f, f1_a = 0.0f, f1_b = 0.0f;
  esimd::simd<float, 16> g0_a = 0.0f, g0_b = 0.0f, g1_a = 0.0f, g1_b = 0.0f;
  for (int chunk = 0; chunk < 4; ++chunk) {
    esimd::simd<uint32_t, 64> w0 =
        esimd::block_load<uint32_t, 64>(w0_ptr + chunk * 64, kWeightProps);
    [[maybe_unused]] esimd::simd<uint32_t, 64> w1;
    if constexpr (kGateUp) {
      w1 = esimd::block_load<uint32_t, 64>(w1_ptr + chunk * 64, kWeightProps);
    }
    esimd::simd<float, 32> xf0 = esimd::block_load<sycl::half, 32>(x0_ptr + chunk * 32, kActProps);
    esimd::simd<float, 32> xf1 = 0.0f;
    if constexpr (kDualTok) {
      if (has1) xf1 = esimd::block_load<sycl::half, 32>(x1_ptr + chunk * 32, kActProps);
    }
    w4a16_accum_chunk<kDualTok>(w0, xf0, xf1, has1, f0_a, f0_b, f1_a, f1_b);
    if constexpr (kGateUp) {
      w4a16_accum_chunk<kDualTok>(w1, xf0, xf1, has1, g0_a, g0_b, g1_a, g1_b);
    }
  }
  const esimd::simd<float, 16> s0 = esimd::block_load<sycl::half, 16>(s0_ptr, kWeightProps);
  acc0_0 += (f0_a + f0_b) * s0;
  if constexpr (kDualTok) {
    if (has1) acc1_0 += (f1_a + f1_b) * s0;
  }
  if constexpr (kGateUp) {
    const esimd::simd<float, 16> s1 = esimd::block_load<sycl::half, 16>(s1_ptr, kWeightProps);
    acc0_1 += (g0_a + g0_b) * s1;
    if constexpr (kDualTok) {
      if (has1) acc1_1 += (g1_a + g1_b) * s1;
    }
  }
}

LOOP_INLINE void w4a16_accum_kgroups_1tok(const uint32_t* w_base, const sycl::half* x,
                                          const sycl::half* s_base, int kg_begin, int kg_end,
                                          esimd::simd<float, 16>& acc) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  esimd::simd<float, 16> d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  for (int kg = kg_begin; kg < kg_end; ++kg) {
    w4a16_accum_kgroup<false, false>(
        w_base + static_cast<size_t>(kg) * 256u, nullptr, x + static_cast<size_t>(kg) * kGroup,
        nullptr, s_base + static_cast<size_t>(kg) * kTileN, nullptr, false, acc, d0, d1, d2);
  }
}

template <int kThreads, int kTileN>
LOOP_INLINE esimd::simd<float, kTileN> slm_store_reduce1(int lid, int local_group, int s,
                                                         const esimd::simd<float, kTileN>& val) {
  esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kTileN * sizeof(float), val);
  esimd::barrier();
  esimd::simd<float, kTileN> sum = val;
  if (s == 0) {
    const uint32_t base_off =
        static_cast<uint32_t>(local_group * kThreads) * kTileN * sizeof(float);
#pragma unroll
    for (int t = 1; t < kThreads; ++t) {
      sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) * kTileN *
                                                                 sizeof(float));
    }
  }
  return sum;
}

template <int kThreads, int kVec>
LOOP_INLINE void slm_store_reduce2(int lid, int local_group, int s, esimd::simd<float, kVec>& a,
                                   esimd::simd<float, kVec>& b, bool do_b = true) {
  const uint32_t my_off = static_cast<uint32_t>(lid * 2 * kVec) * sizeof(float);
  esimd::slm_block_store<float, kVec>(my_off, a);
  esimd::slm_block_store<float, kVec>(my_off + kVec * sizeof(float), b);
  esimd::barrier();
  if (s == 0) {
    const uint32_t base_off =
        static_cast<uint32_t>(local_group * kThreads * 2 * kVec) * sizeof(float);
#pragma unroll
    for (int t = 1; t < kThreads; ++t) {
      const uint32_t off = base_off + static_cast<uint32_t>(t * 2 * kVec) * sizeof(float);
      a += esimd::slm_block_load<float, kVec>(off);
      if (do_b) b += esimd::slm_block_load<float, kVec>(off + kVec * sizeof(float));
    }
  }
}

template <int kVec>
LOOP_INLINE esimd::simd<float, kVec> load_ring_tap(const sycl::half* ring, int stride, int c, int p,
                                                   int lag) {
  return (p >= lag) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                          ring + static_cast<size_t>((p - lag) & 15) * stride + c,
                          xedeek::esimd_lsc::kLoadCached32))
                    : esimd::simd<float, kVec>(0.0f);
}

template <int kVec>
LOOP_INLINE void load_ring_taps3(const sycl::half* ring, int stride, int c, int p,
                                 esimd::simd<float, kVec>& h1, esimd::simd<float, kVec>& h2,
                                 esimd::simd<float, kVec>& h3) {
  h1 = load_ring_tap<kVec>(ring, stride, c, p, 1);
  h2 = load_ring_tap<kVec>(ring, stride, c, p, 2);
  h3 = load_ring_tap<kVec>(ring, stride, c, p, 3);
}

template <int kVec>
LOOP_INLINE void sconv4_apply_res_store(
    const esimd::simd<sycl::half, kVec>& cur_h, const esimd::simd<float, kVec>& cur,
    const esimd::simd<float, kVec>& h1, const esimd::simd<float, kVec>& h2,
    const esimd::simd<float, kVec>& h3, const esimd::simd<float, kVec>& w0,
    const esimd::simd<float, kVec>& w1, const esimd::simd<float, kVec>& w2,
    const esimd::simd<float, kVec>& w3, sycl::half* ring_dst, const sycl::half* res_in,
    sycl::half* out) {
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
  esimd::block_store<sycl::half, kVec>(ring_dst, cur_h, kStoreProps);
  esimd::simd<float, kVec> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
  if (res_in != nullptr) {
    y += esimd::simd<float, kVec>(
        esimd::block_load<sycl::half, kVec>(res_in, xedeek::esimd_lsc::kLoadCached32));
  }
  esimd::block_store<sycl::half, kVec>(out, esimd::simd<sycl::half, kVec>(y), kStoreProps);
}

// 4-tap static sconv using 16-slot ring buffer + optional residual add + FP16 store.
// Parameter order matches baseline lambda capture order (ring, hidden, w_static, res_in, out).
template <int kVec>
LOOP_INLINE void sconv4_static_res_store(const esimd::simd<float, kVec>& sum, sycl::half* ring,
                                         int stride, const float* w_static,
                                         const sycl::half* res_in, sycl::half* out, int c, int p) {
  const esimd::simd<sycl::half, kVec> cur_h = sum;
  const esimd::simd<float, kVec> cur = cur_h;
  esimd::simd<float, kVec> h1, h2, h3, w0, w1, w2, w3;
  load_ring_taps3<kVec>(ring, stride, c, p, h1, h2, h3);
  load_sconv4_weights<kVec>(w_static, stride, c, w0, w1, w2, w3);
  sconv4_apply_res_store<kVec>(cur_h, cur, h1, h2, h3, w0, w1, w2, w3,
                               ring + static_cast<size_t>(p & 15) * stride + c,
                               (res_in != nullptr) ? (res_in + c) : nullptr, out + c);
}

// Per-head 128-dim RMSNorm + NeoX RoPE (pair i, i+64) -> store FP16.
// Parameter order preserves baseline lambda capture order (eps, norm_w, rope_cos, half_d, rope_sin).
LOOP_INLINE void dspark_head_rmsnorm_rope128(const sycl::half* src, sycl::half* dst, int head_dim,
                                             float eps, const float* norm_w, const float* rope_cos,
                                             int pos, int half_d, const float* rope_sin) {
  esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src);
  esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64);
  const float inv_rms = esimd::rsqrt(
      esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{}) / static_cast<float>(head_dim) + eps);
  v0 *= inv_rms * esimd::block_load<float, 64>(norm_w);
  v1 *= inv_rms * esimd::block_load<float, 64>(norm_w + 64);
  const esimd::simd<float, 64> cs =
      esimd::block_load<float, 64>(rope_cos + static_cast<size_t>(pos) * half_d);
  const esimd::simd<float, 64> sn =
      esimd::block_load<float, 64>(rope_sin + static_cast<size_t>(pos) * half_d);
  esimd::block_store<sycl::half, 64>(dst, esimd::simd<sycl::half, 64>(v0 * cs - v1 * sn));
  esimd::block_store<sycl::half, 64>(dst + 64, esimd::simd<sycl::half, 64>(v0 * sn + v1 * cs));
}

}  // namespace

}  // namespace xedeek::kernels
