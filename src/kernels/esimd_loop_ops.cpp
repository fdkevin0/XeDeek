#include "kernels/esimd_loop_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Shared ESIMD Device Helpers for Inkling-2-Mini & DSpark MTP Drafter
// ---------------------------------------------------------------------------

namespace {

constexpr float kInvSqrt5 = 0.4472135954999579f;
constexpr float kInvSqrt9 = 0.3333333333333333f;

template <typename T>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline T select3(int s, T a0, T a1, T a2) {
  return (s == 0) ? a0 : ((s == 1) ? a1 : a2);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float rsqrt_nr(float x) {
  float inv = esimd::rsqrt(x);
  return inv * (1.5f - 0.5f * x * inv * inv);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float l2_clip_fac(float norm,
                                                                            float clip) {
  float fac = clip / (norm + 1e-6f);
  return (fac > 1.0f) ? 1.0f : fac;
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kN> esimd_sigmoid60(
    esimd::simd<float, kN> x) {
  return 1.0f / (1.0f + esimd::exp(-esimd::min(esimd::max(x, -60.0f), 60.0f)));
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kN> esimd_tanh(
    esimd::simd<float, kN> x) {
  const esimd::simd<float, kN> ax = esimd::abs(x);
  const esimd::simd<float, kN> e = esimd::exp(-2.0f * ax);
  esimd::simd<float, kN> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, x < 0.0f);
  return t;
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<sycl::half, kN>
eval_softcap_swiglu(esimd::simd<float, kN> g_raw, esimd::simd<float, kN> u_raw, float gate_cap,
                    float up_cap) {
  const esimd::simd<float, kN> g_cap =
      (gate_cap > 0.0f) ? (esimd_tanh(g_raw * (1.0f / gate_cap)) * gate_cap) : g_raw;
  const esimd::simd<float, kN> u_cap =
      (up_cap > 0.0f) ? (esimd_tanh(u_raw * (1.0f / up_cap)) * up_cap) : u_raw;
  return esimd::simd<sycl::half, kN>((g_cap * esimd_sigmoid60(g_raw)) * u_cap);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void slm_put_f32(uint32_t byte_off,
                                                                           float v) {
  esimd::slm_block_store<float, 1>(byte_off, esimd::simd<float, 1>(v));
}

template <int kThreads>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float reduce_slm_sum(uint32_t base_off) {
  if constexpr (kThreads == 36) {
    return esimd::reduce<float>(esimd::slm_block_load<float, 32>(base_off), std::plus<>{}) +
           esimd::reduce<float>(esimd::slm_block_load<float, 4>(base_off + 32u * sizeof(float)),
                                std::plus<>{});
  } else {
    return esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(base_off), std::plus<>{});
  }
}

template <int kThreads, bool kUseNr = true>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float slm_rmsnorm_inv(int lid, float sq,
                                                                                uint32_t base_off,
                                                                                float inv_hidden,
                                                                                float eps) {
  slm_put_f32(base_off + static_cast<uint32_t>(lid) * sizeof(float), sq);
  esimd::barrier();
  const float val = reduce_slm_sum<kThreads>(base_off) * inv_hidden + eps;
  if constexpr (kUseNr) return rsqrt_nr(val);
  return esimd::rsqrt(val);
}

template <int kThreads, int kSlmStride, int kMaxCand>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void depth_norm_softmax_slm(
    int lid, int n_blocks, uint32_t off_dot, uint32_t off_alpha, float inv_rms,
    float inv_sqrt_hidden) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float dot_f16_vec64(
    const sycl::half* a, const sycl::half* b, int k_begin, int k_end, AProps a_props,
    BProps b_props) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void load_sconv4_weights(
    const float* w_static, int stride, int c, esimd::simd<float, kVec>& w0,
    esimd::simd<float, kVec>& w1, esimd::simd<float, kVec>& w2, esimd::simd<float, kVec>& w3) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  w0 = esimd::block_load<float, kVec>(w_static + c, kLoadProps);
  w1 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(stride) + c, kLoadProps);
  w2 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(2 * stride) + c, kLoadProps);
  w3 = esimd::block_load<float, kVec>(w_static + static_cast<size_t>(3 * stride) + c, kLoadProps);
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline int32_t argmax_idx_tie_low(
    const esimd::simd<float, kN>& vals, const esimd::simd<int32_t, kN>& idxs, float max_val,
    int32_t sentinel = 0x7FFFFFFF) {
  esimd::simd<int32_t, kN> masked = sentinel;
  masked.merge(idxs, vals == max_val);
  return esimd::hmin<int32_t>(masked);
}

template <int kVec>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float dot_f16_dual(
    const sycl::half* a, const sycl::half* b, int c_begin, int c_end, auto a_props, auto b_props) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void w4a16_accum_chunk(
    esimd::simd<uint32_t, 64>& w64, const esimd::simd<float, 32>& xf0,
    const esimd::simd<float, 32>& xf1, bool has1, esimd::simd<float, 16>& f0_a,
    esimd::simd<float, 16>& f0_b, esimd::simd<float, 16>& f1_a, esimd::simd<float, 16>& f1_b) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void w4a16_accum_kgroup(
    const uint32_t* w0_ptr, const uint32_t* w1_ptr, const sycl::half* x0_ptr,
    const sycl::half* x1_ptr, const sycl::half* s0_ptr, const sycl::half* s1_ptr, bool has1,
    esimd::simd<float, 16>& acc0_0, esimd::simd<float, 16>& acc0_1, esimd::simd<float, 16>& acc1_0,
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

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void w4a16_accum_kgroup_1tok(
    const uint32_t* w_ptr, const sycl::half* x_ptr, const sycl::half* sc_ptr,
    esimd::simd<float, 16>& acc) {
  esimd::simd<float, 16> d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
  w4a16_accum_kgroup<false, false>(w_ptr, nullptr, x_ptr, nullptr, sc_ptr, nullptr, false, acc, d0,
                                   d1, d2);
}

template <int kThreads, int kTileN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kTileN>
slm_store_reduce1(int lid, int local_group, int s, const esimd::simd<float, kTileN>& val) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void slm_store_reduce2(
    int lid, int local_group, int s, esimd::simd<float, kVec>& a, esimd::simd<float, kVec>& b,
    bool do_b = true) {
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
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kVec> load_ring_tap(
    const sycl::half* ring, int stride, int c, int p, int lag) {
  return (p >= lag) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                          ring + static_cast<size_t>((p - lag) & 15) * stride + c,
                          xedeek::esimd_lsc::kLoadCached32))
                    : esimd::simd<float, kVec>(0.0f);
}

// 4-tap static sconv using 16-slot ring buffer + optional residual add + FP16 store.
// Parameter order matches baseline lambda capture order (ring, hidden, w_static, res_in, out).
template <int kVec>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void sconv4_static_res_store(
    const esimd::simd<float, kVec>& sum, sycl::half* ring, int stride, const float* w_static,
    const sycl::half* res_in, sycl::half* out, int c, int p) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

  const esimd::simd<sycl::half, kVec> cur_h = sum;
  const esimd::simd<float, kVec> cur = cur_h;
  const esimd::simd<float, kVec> h1 = load_ring_tap<kVec>(ring, stride, c, p, 1);
  const esimd::simd<float, kVec> h2 = load_ring_tap<kVec>(ring, stride, c, p, 2);
  const esimd::simd<float, kVec> h3 = load_ring_tap<kVec>(ring, stride, c, p, 3);
  esimd::block_store<sycl::half, kVec>(ring + static_cast<size_t>(p & 15) * stride + c, cur_h,
                                       kStoreProps);

  esimd::simd<float, kVec> w0, w1, w2, w3;
  load_sconv4_weights<kVec>(w_static, stride, c, w0, w1, w2, w3);

  esimd::simd<float, kVec> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
  if (res_in != nullptr) {
    y += esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(res_in + c, kLoadProps));
  }
  esimd::block_store<sycl::half, kVec>(out + c, esimd::simd<sycl::half, kVec>(y), kStoreProps);
}

// Per-head 128-dim RMSNorm + NeoX RoPE (pair i, i+64) -> store FP16.
// Parameter order preserves baseline lambda capture order (eps, norm_w, rope_cos, half_d, rope_sin).
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void dspark_head_rmsnorm_rope128(
    const sycl::half* src, sycl::half* dst, int head_dim, float eps, const float* norm_w,
    const float* rope_cos, int pos, int half_d, const float* rope_sin) {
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

template <int SPLIT_K>
sycl::event launch_inkling_moe_gate_up_swiglu_impl(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* experts_qw,
                                                   const sycl::half* experts_sc,
                                                   const int32_t* active_expert_ids,
                                                   sycl::half* out_mid, int num_active, int inter,
                                                   int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 8 : ((SPLIT_K == 2) ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int linear_tile = wg_id * kWgTiles + local_t;

        const int expert_idx = linear_tile / num_tiles;
        const int nt = linear_tile - expert_idx * num_tiles;
        const bool valid_tile = (linear_tile < total_tiles);
        const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;
        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;

        if (slot >= 0 && kg_begin < kg_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;
          esimd::simd<float, kTileN> d0 = 0.0f, d1 = 0.0f;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            w4a16_accum_kgroup<false, true>(
                slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u,
                slot_qw + up_w_base + static_cast<size_t>(kg) * 256u, x_ptr, nullptr,
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN,
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, false, gate_acc, up_acc, d0,
                d1);
          }
        }

        if constexpr (SPLIT_K > 1) {
          slm_store_reduce2<SPLIT_K, kTileN>(lid, local_t, s, gate_acc, up_acc);
          if (s != 0) return;
        }
        if (valid_tile && slot >= 0) {
          const auto mid = eval_softcap_swiglu<kTileN>(gate_acc, up_acc, gate_cap, up_cap);
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN, mid);
        }
      });
}

}  // namespace

sycl::event launch_inkling_depth_norm(sycl::queue& q, const sycl::half* x, const sycl::half* blocks,
                                      int n_blocks, const float* queries, const float* norm0,
                                      const float* norm1, const float* norm2, sycl::half* out0,
                                      sycl::half* out1, sycl::half* out2, sycl::half* partial_out,
                                      int n_out, int hidden, float eps, int batch_m) {
  if (hidden == 2304 && n_blocks >= 0 && n_blocks <= 4) {
    constexpr int kThreads = 36;
    constexpr int kVec = 64;
    constexpr int kMaxCand = 5;
    constexpr int kSlmStride = 40;
    constexpr uint32_t kOffSq = 0u;
    constexpr uint32_t kOffDot = kSlmStride * sizeof(float);
    constexpr uint32_t kOffAlpha = kOffDot + kMaxCand * kSlmStride * sizeof(float);
    constexpr uint32_t kSlmBytes = kOffAlpha + 8u * sizeof(float);

    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));
    const size_t blk_stride = static_cast<size_t>(batch_m) * static_cast<size_t>(hidden);

    auto run_fast = [&](auto batched_tag) -> sycl::event {
      constexpr bool kBatched = decltype(batched_tag)::value;
      return q.parallel_for(
          sycl::nd_range<2>(
              sycl::range<2>(static_cast<size_t>(batch_m) * static_cast<size_t>(n_out), kThreads),
              sycl::range<2>(1, kThreads)),
          [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int wg = static_cast<int>(item.get_group(0));
            if constexpr (!kBatched) {
              // Keep n_out live in payload_arguments matching Rust launch ABI.
              if (n_out <= 0) return;
            }
            const int tok = kBatched ? (wg / n_out) : 0;
            const int s = kBatched ? (wg - tok * n_out) : wg;
            const int lid = static_cast<int>(item.get_local_id(1));
            const int c = lid * kVec;
            const size_t tok_off =
                kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : 0u;

            constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
            constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
            const float* nw = select3(s, norm0, norm1, norm2);
            sycl::half* dst_base = select3(s, out0, out1, out2);
            sycl::half* dst = (dst_base != nullptr) ? (dst_base + tok_off) : nullptr;
            const sycl::half* x_tok = x + tok_off;
            const sycl::half* blocks_tok = (blocks != nullptr) ? (blocks + tok_off) : nullptr;
            sycl::half* partial_tok = (partial_out != nullptr) ? (partial_out + tok_off) : nullptr;
            const float* q_ptr =
                (queries != nullptr) ? (queries + static_cast<size_t>(s) * hidden) : nullptr;

            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(x_tok + c, kLoadProps);
            slm_put_f32(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                        esimd::reduce<float>(xv * xv, std::plus<>{}));

            esimd::simd<sycl::half, kVec> bh[4];
            if (q_ptr != nullptr) {
              const esimd::simd<float, kVec> qv =
                  esimd::block_load<float, kVec>(q_ptr + c, kLoadProps);
              slm_put_f32(
                  kOffDot + static_cast<uint32_t>(n_blocks * kSlmStride + lid) * sizeof(float),
                  esimd::reduce<float>(qv * xv, std::plus<>{}));
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                if (n_blocks >= b + 1) {
                  bh[b] = esimd::block_load<sycl::half, kVec>(
                      blocks_tok + static_cast<size_t>(b) * blk_stride + c, kLoadProps);
                  slm_put_f32(
                      kOffDot + static_cast<uint32_t>(b * kSlmStride + lid) * sizeof(float),
                      esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh[b]), std::plus<>{}));
                }
              }
            }
            esimd::barrier();

            const float inv_rms = rsqrt_nr(reduce_slm_sum<kThreads>(kOffSq) * inv_hidden + eps);
            if (s == 0 && partial_tok != nullptr) {
              esimd::block_store<sycl::half, kVec>(
                  partial_tok + c, esimd::simd<sycl::half, kVec>(xv * inv_rms), kStoreProps);
            }
            if (q_ptr == nullptr) {
              esimd::simd<float, kVec> v = xv * inv_rms;
              if (nw != nullptr) v *= esimd::block_load<float, kVec>(nw + c, kLoadProps);
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
              return;
            }

            depth_norm_softmax_slm<kThreads, kSlmStride, kMaxCand>(
                lid, n_blocks, kOffDot, kOffAlpha, inv_rms, inv_sqrt_hidden);

            const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
            esimd::simd<float, kVec> v = xv * (inv_rms * static_cast<float>(alpha[n_blocks]));
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (n_blocks >= b + 1) {
                v += static_cast<float>(alpha[b]) * esimd::simd<float, kVec>(bh[b]);
              }
            }

            if (nw == nullptr) {
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
              return;
            }

            const float inv_orms = slm_rmsnorm_inv<kThreads>(
                lid, esimd::reduce<float>(v * v, std::plus<>{}), kOffSq, inv_hidden, eps);
            esimd::block_store<sycl::half, kVec>(
                dst + c,
                esimd::simd<sycl::half, kVec>((v * inv_orms) *
                                              esimd::block_load<float, kVec>(nw + c, kLoadProps)),
                kStoreProps);
          });
    };
    return (batch_m == 1) ? run_fast(std::false_type{}) : run_fast(std::true_type{});
  }

  constexpr int kThreads = 32;
  constexpr int kVec = 32;
  constexpr int kMaxCand = 6;
  constexpr uint32_t kOffSq = 0u;
  constexpr uint32_t kOffDot = kThreads * sizeof(float);
  constexpr uint32_t kOffAlpha = kOffDot + kMaxCand * kThreads * sizeof(float);
  constexpr uint32_t kSlmBytes = kOffAlpha + 8u * sizeof(float);

  const int chunks = hidden / kVec;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_out), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
        const float* nw = select3(s, norm0, norm1, norm2);
        sycl::half* dst = select3(s, out0, out1, out2);

        constexpr int kMaxRegChunks = 3;
        esimd::simd<float, kVec> x_reg[kMaxRegChunks];
        float sq = 0.0f;
        float dots[kMaxCand] = {};
        const float* q_ptr =
            (queries != nullptr) ? (queries + static_cast<size_t>(s) * hidden) : nullptr;

        int reg_i = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads, ++reg_i) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> xv =
              esimd::block_load<sycl::half, kVec>(x + c, kLoadProps);
          if (reg_i < kMaxRegChunks) x_reg[reg_i] = xv;
          sq += esimd::reduce<float>(xv * xv, std::plus<>{});
          if (q_ptr != nullptr) {
            const esimd::simd<float, kVec> qv =
                esimd::block_load<float, kVec>(q_ptr + c, kLoadProps);
            dots[n_blocks] += esimd::reduce<float>(qv * xv, std::plus<>{});
            for (int b = 0; b < n_blocks; ++b) {
              const esimd::simd<float, kVec> bv = esimd::block_load<sycl::half, kVec>(
                  blocks + static_cast<size_t>(b) * hidden + c, kLoadProps);
              dots[b] += esimd::reduce<float>(qv * bv, std::plus<>{});
            }
          }
        }

        auto load_x_cached = [&](int ri, int c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kVec> {
          return (ri < kMaxRegChunks) ? x_reg[ri]
                                      : esimd::simd<float, kVec>(
                                            esimd::block_load<sycl::half, kVec>(x + c, kLoadProps));
        };

        slm_put_f32(kOffSq + static_cast<uint32_t>(lid) * sizeof(float), sq);
        if (q_ptr != nullptr) {
          for (int b = 0; b <= n_blocks; ++b) {
            slm_put_f32(kOffDot + static_cast<uint32_t>(b * kThreads + lid) * sizeof(float),
                        dots[b]);
          }
        }
        esimd::barrier();

        const float inv_rms = rsqrt_nr(reduce_slm_sum<kThreads>(kOffSq) * inv_hidden + eps);

        if (s == 0 && partial_out != nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < chunks; chunk += kThreads, ++ri) {
            const int c = chunk * kVec;
            esimd::block_store<sycl::half, kVec>(
                partial_out + c, esimd::simd<sycl::half, kVec>(load_x_cached(ri, c) * inv_rms),
                kStoreProps);
          }
        }

        if (q_ptr == nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < chunks; chunk += kThreads, ++ri) {
            const int c = chunk * kVec;
            esimd::simd<float, kVec> v = load_x_cached(ri, c) * inv_rms;
            if (nw != nullptr) v *= esimd::block_load<float, kVec>(nw + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
          }
          return;
        }

        depth_norm_softmax_slm<kThreads, kThreads, kMaxCand>(lid, n_blocks, kOffDot, kOffAlpha,
                                                             inv_rms, inv_sqrt_hidden);

        const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
        const float w_last = alpha[n_blocks];

        float out_sq = 0.0f;
        int ri = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads, ++ri) {
          const int c = chunk * kVec;
          esimd::simd<float, kVec> v = load_x_cached(ri, c) * (inv_rms * w_last);
          for (int b = 0; b < n_blocks; ++b) {
            v += static_cast<float>(alpha[b]) *
                 esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                     blocks + static_cast<size_t>(b) * hidden + c, kLoadProps));
          }
          if (nw == nullptr) {
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
          } else {
            out_sq += esimd::reduce<float>(v * v, std::plus<>{});
            if (ri < kMaxRegChunks) {
              x_reg[ri] = v;
            } else {
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
            }
          }
        }
        if (nw == nullptr) return;

        const float inv_orms = slm_rmsnorm_inv<kThreads>(lid, out_sq, kOffSq, inv_hidden, eps);

        ri = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads, ++ri) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> v =
              (ri < kMaxRegChunks) ? x_reg[ri]
                                   : esimd::simd<float, kVec>(
                                         esimd::block_load<sycl::half, kVec>(dst + c, kLoadProps));
          esimd::block_store<sycl::half, kVec>(
              dst + c,
              esimd::simd<sycl::half, kVec>((v * inv_orms) *
                                            esimd::block_load<float, kVec>(nw + c, kLoadProps)),
              kStoreProps);
        }
      });
}

namespace {

template <bool kIsGlobal, bool kIsQ8, typename CacheT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void inkling_attn_prep_store_body(
    int kind_id, int lid, int p, int num_heads, int head_dim, sycl::half* qrgs,
    const float* q_clip_scale, float qk_clip, int r_wgs, int d_rel, int q_dim,
    const float* rel_clip_scale, float rel_clip, int num_kv_heads, const sycl::half* k_proj,
    const sycl::half* v_proj, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, const sycl::half* in_k,
    const sycl::half* in_v, sycl::half* k_ring, sycl::half* v_ring, CacheT* k_cache,
    CacheT* v_cache, float* k_scales, float* v_scales, int hidden, int kv_dim, float eps,
    int max_kv_slots) {
  constexpr int kThreads = 4;
  constexpr int kVec = 32;
  constexpr uint32_t kDynOff = kIsQ8 ? 8u : 4u;

  float tau = 1.0f;
  if constexpr (kIsGlobal) {
    float ratio = static_cast<float>(p + 1) * (1.0f / 8192.0f);
    if (ratio < 1.0f) ratio = 1.0f;
    tau = 1.0f + 0.1f * esimd::log(ratio);
  }

  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

  if (kind_id < num_heads) {
    const int off = kind_id * head_dim + lid * kVec;
    esimd::simd<float, kVec> val =
        esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(qrgs + off, kLoadProps)) *
        esimd::block_load<float, kVec>(q_clip_scale + off, kLoadProps);
    slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float),
                esimd::reduce<float>(val * val, std::plus<>{}));
    esimd::barrier();
    const float norm =
        esimd::sqrt(esimd::reduce<float>(esimd::slm_block_load<float, 4>(0u), std::plus<>{}));
    esimd::block_store<sycl::half, kVec>(
        qrgs + off, esimd::simd<sycl::half, kVec>(val * (l2_clip_fac(norm, qk_clip) * tau)),
        kStoreProps);
    return;
  }

  if (kind_id < num_heads + r_wgs) {
    const int h = (kind_id - num_heads) * kThreads + lid;
    if (h < num_heads) {
      const int off = h * d_rel;
      esimd::simd<float, 16> val =
          esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(qrgs + q_dim + off)) *
          esimd::block_load<float, 16>(rel_clip_scale + off);
      const float norm = esimd::sqrt(esimd::reduce<float>(val * val, std::plus<>{}));
      esimd::block_store<sycl::half, 16>(
          qrgs + q_dim + off,
          esimd::simd<sycl::half, 16>(val * (l2_clip_fac(norm, rel_clip) * tau)));
    }
    return;
  }

  const int kv_id = kind_id - num_heads - r_wgs;
  const bool is_k = (kv_id < num_kv_heads);
  const int h = is_k ? kv_id : (kv_id - num_kv_heads);
  const sycl::half* proj_in = is_k ? k_proj : v_proj;
  const float* sw = is_k ? k_sconv_w : v_sconv_w;
  const sycl::half* dp = is_k ? k_sconv_proj : v_sconv_proj;
  const sycl::half* dyn_x = is_k ? in_k : in_v;
  sycl::half* ring = is_k ? k_ring : v_ring;
  CacheT* cache = is_k ? k_cache : v_cache;

  if constexpr (kIsGlobal) {
    if (dp != nullptr && dyn_x != nullptr) {
      const sycl::half* row = dp + static_cast<size_t>(h * 4 + lid) * hidden;
      slm_put_f32((kDynOff + static_cast<uint32_t>(lid)) * sizeof(float),
                  dot_f16_dual<kVec>(dyn_x, row, 0, hidden, kLoadProps, kWeightProps));
      esimd::barrier();
    }
  }

  const int c = h * head_dim + lid * kVec;
  const esimd::simd<sycl::half, kVec> cur_h =
      esimd::block_load<sycl::half, kVec>(proj_in + c, kLoadProps);
  const esimd::simd<float, kVec> cur = cur_h;
  const esimd::simd<float, kVec> h1 = load_ring_tap<kVec>(ring, kv_dim, c, p, 1);
  const esimd::simd<float, kVec> h2 = load_ring_tap<kVec>(ring, kv_dim, c, p, 2);
  const esimd::simd<float, kVec> h3 = load_ring_tap<kVec>(ring, kv_dim, c, p, 3);
  esimd::block_store<sycl::half, kVec>(ring + static_cast<size_t>(p & 15) * kv_dim + c, cur_h,
                                       kStoreProps);

  esimd::simd<float, kVec> w0, w1, w2, w3;
  load_sconv4_weights<kVec>(sw, kv_dim, c, w0, w1, w2, w3);

  float scale_sconv = kInvSqrt5;
  if constexpr (kIsGlobal) {
    if (dp != nullptr && dyn_x != nullptr) {
      const auto dt4 = esimd::slm_block_load<float, 4>(kDynOff * sizeof(float));
      w0 += static_cast<float>(dt4[0]);
      w1 += static_cast<float>(dt4[1]);
      w2 += static_cast<float>(dt4[2]);
      w3 += static_cast<float>(dt4[3]);
      scale_sconv = kInvSqrt9;
    }
  }

  const esimd::simd<float, kVec> val = (cur * w0 + h1 * w1 + h2 * w2 + h3 * w3 + cur) * scale_sconv;
  slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float),
              esimd::reduce<float>(val * val, std::plus<>{}));
  if constexpr (kIsQ8) {
    slm_put_f32((4u + static_cast<uint32_t>(lid)) * sizeof(float),
                esimd::hmax<float>(esimd::abs(val)));
  }
  esimd::barrier();

  const float tot_sq = esimd::reduce<float>(esimd::slm_block_load<float, 4>(0u), std::plus<>{});
  const float fac = is_k ? l2_clip_fac(esimd::sqrt(tot_sq), qk_clip)
                         : rsqrt_nr(tot_sq * (1.0f / static_cast<float>(head_dim)) + eps);

  const int slot = kIsGlobal ? p : (p % max_kv_slots);
  if constexpr (kIsQ8) {
    float* scales = is_k ? k_scales : v_scales;
    const float max_abs =
        esimd::hmax<float>(esimd::slm_block_load<float, 4>(4u * sizeof(float))) * fac;
    const float sc_f = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
    const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    esimd::simd<int8_t, kVec> qb =
        esimd::max(esimd::min(esimd::rnde<int32_t>((val * fac) * inv_s), 127), -127);
    esimd::block_store<uint32_t, 8>(
        reinterpret_cast<uint32_t*>(cache + static_cast<size_t>(slot) * kv_dim + c),
        qb.bit_cast_view<uint32_t>(), kStoreProps);
    if (lid == 0) {
      scales[static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) +
             static_cast<size_t>(h)] = sc_f;
    }
  } else {
    esimd::block_store<sycl::half, kVec>(cache + static_cast<size_t>(slot) * kv_dim + c,
                                         esimd::simd<sycl::half, kVec>(val * fac), kStoreProps);
  }
}

template <bool kIsGlobal>
sycl::event launch_inkling_attn_prep_store_impl(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, sycl::half* k_cache,
    sycl::half* v_cache, int num_heads, int num_kv_heads, int head_dim, int d_rel, int hidden,
    int max_kv_slots, float qk_clip, float rel_clip, float eps, int pos_imm,
    const int32_t* pos_dev) {
  constexpr int kThreads = 4;
  constexpr uint32_t kSlmBytes = kIsGlobal ? (8u * sizeof(float)) : (4u * sizeof(float));
  const int r_wgs = (num_heads + kThreads - 1) / kThreads;
  const int total_wgs = num_heads + r_wgs + 2 * num_kv_heads;
  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_wgs), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int kind_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
        if constexpr (!kIsGlobal) {
          inkling_attn_prep_store_body<false, false>(
              kind_id, lid, p, num_heads, head_dim, qrgs, q_clip_scale, qk_clip, r_wgs, d_rel,
              q_dim, rel_clip_scale, rel_clip, num_kv_heads, k_proj, v_proj, k_sconv_w, v_sconv_w,
              nullptr, nullptr, nullptr, nullptr, k_ring, v_ring, k_cache, v_cache, nullptr,
              nullptr, 0, kv_dim, eps, max_kv_slots);
        } else {
          inkling_attn_prep_store_body<true, false>(
              kind_id, lid, p, num_heads, head_dim, qrgs, q_clip_scale, qk_clip, r_wgs, d_rel,
              q_dim, rel_clip_scale, rel_clip, num_kv_heads, k_proj, v_proj, k_sconv_w, v_sconv_w,
              k_sconv_proj, v_sconv_proj, in_k, in_v, k_ring, v_ring, k_cache, v_cache, nullptr,
              nullptr, hidden, kv_dim, eps, max_kv_slots);
        }
      });
}

template <bool kIsGlobal>
sycl::event launch_inkling_attn_prep_store_q8_impl(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, int8_t* k_cache,
    float* k_scales, int8_t* v_cache, float* v_scales, int num_heads, int num_kv_heads,
    int head_dim, int d_rel, int hidden, int max_kv_slots, float qk_clip, float rel_clip, float eps,
    int pos_imm, const int32_t* pos_dev) {
  constexpr int kThreads = 4;
  constexpr uint32_t kSlmBytes = kIsGlobal ? (12u * sizeof(float)) : (8u * sizeof(float));
  const int r_wgs = (num_heads + kThreads - 1) / kThreads;
  const int total_wgs = num_heads + r_wgs + 2 * num_kv_heads;
  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_wgs), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int kind_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
        if constexpr (!kIsGlobal) {
          inkling_attn_prep_store_body<false, true>(
              kind_id, lid, p, num_heads, head_dim, qrgs, q_clip_scale, qk_clip, r_wgs, d_rel,
              q_dim, rel_clip_scale, rel_clip, num_kv_heads, k_proj, v_proj, k_sconv_w, v_sconv_w,
              k_sconv_proj, v_sconv_proj, in_k, in_v, k_ring, v_ring, k_cache, v_cache, k_scales,
              v_scales, 0, kv_dim, eps, max_kv_slots);
        } else {
          inkling_attn_prep_store_body<true, true>(
              kind_id, lid, p, num_heads, head_dim, qrgs, q_clip_scale, qk_clip, r_wgs, d_rel,
              q_dim, rel_clip_scale, rel_clip, num_kv_heads, k_proj, v_proj, k_sconv_w, v_sconv_w,
              k_sconv_proj, v_sconv_proj, in_k, in_v, k_ring, v_ring, k_cache, v_cache, k_scales,
              v_scales, hidden, kv_dim, eps, max_kv_slots);
        }
      });
}

}  // namespace

sycl::event launch_inkling_attn_prep_store(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, sycl::half* k_cache,
    sycl::half* v_cache, int num_heads, int num_kv_heads, int head_dim, int d_rel, int hidden,
    int max_kv_slots, bool is_global, float qk_clip, float rel_clip, float eps, int pos_imm,
    const int32_t* pos_dev) {
  return is_global ? launch_inkling_attn_prep_store_impl<true>(
                         q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj,
                         v_sconv_proj, k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache,
                         v_cache, num_heads, num_kv_heads, head_dim, d_rel, hidden, max_kv_slots,
                         qk_clip, rel_clip, eps, pos_imm, pos_dev)
                   : launch_inkling_attn_prep_store_impl<false>(
                         q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj,
                         v_sconv_proj, k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache,
                         v_cache, num_heads, num_kv_heads, head_dim, d_rel, hidden, max_kv_slots,
                         qk_clip, rel_clip, eps, pos_imm, pos_dev);
}

sycl::event launch_inkling_attn_prep_store_q8(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, int8_t* k_cache,
    float* k_scales, int8_t* v_cache, float* v_scales, int num_heads, int num_kv_heads,
    int head_dim, int d_rel, int hidden, int max_kv_slots, bool is_global, float qk_clip,
    float rel_clip, float eps, int pos_imm, const int32_t* pos_dev) {
  return is_global ? launch_inkling_attn_prep_store_q8_impl<true>(
                         q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj,
                         v_sconv_proj, k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache,
                         k_scales, v_cache, v_scales, num_heads, num_kv_heads, head_dim, d_rel,
                         hidden, max_kv_slots, qk_clip, rel_clip, eps, pos_imm, pos_dev)
                   : launch_inkling_attn_prep_store_q8_impl<false>(
                         q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj,
                         v_sconv_proj, k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache,
                         k_scales, v_cache, v_scales, num_heads, num_kv_heads, head_dim, d_rel,
                         hidden, max_kv_slots, qk_clip, rel_clip, eps, pos_imm, pos_dev);
}

namespace {

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void controller_v2_depth2_weights(
    float t0, float t1, float inv_sqrt_hidden, float& w0, float& w1) {
  const float l0 = t0 * inv_sqrt_hidden;
  const float l1 = t1 * inv_sqrt_hidden;
  const float mx = (l0 > l1) ? l0 : l1;
  const float e0 = esimd::exp(l0 - mx);
  const float e1 = esimd::exp(l1 - mx);
  w0 = e0 / (e0 + e1);
  w1 = e1 / (e0 + e1);
}

template <int kVec, int kCount, bool kUnroll>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void controller_v2_up_accum(
    const sycl::half* wuf, const sycl::half* wug, const esimd::simd<float, kCount>& dv, int r_begin,
    int hidden, int c, esimd::simd<float, kVec>& af, esimd::simd<float, kVec>& ag) {
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;
  auto step4 = [&](int ri) SYCL_ESIMD_FUNCTION {
    esimd::simd<sycl::half, kVec> wf[4], wg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const size_t off = static_cast<size_t>(r_begin + ri + j) * hidden + c;
      wf[j] = esimd::block_load<sycl::half, kVec>(wuf + off, kWeightProps);
      wg[j] = esimd::block_load<sycl::half, kVec>(wug + off, kWeightProps);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = static_cast<float>(dv[ri + j]);
      af += d * esimd::simd<float, kVec>(wf[j]);
      ag += d * esimd::simd<float, kVec>(wg[j]);
    }
  };
  if constexpr (kUnroll) {
#pragma unroll
    for (int ri = 0; ri < kCount; ri += 4) step4(ri);
  } else {
    for (int ri = 0; ri < kCount; ri += 4) step4(ri);
  }
}

template <bool kBatched>
sycl::event launch_controller_v2_tail_2304(
    sycl::queue& q, const sycl::half* x0, const sycl::half* x1, const sycl::half* x2,
    const sycl::half* w_down, const sycl::half* w_up_forget, const sycl::half* w_up_gain,
    const float* norm0, const float* norm1, const float* norm2, sycl::half* out0, sycl::half* out1,
    sycl::half* out2, const sycl::half* msg_scratch, const sycl::half* cat_scratch,
    float* d_scratch, int n_streams, int hidden, float eps, int batch_m) {
  constexpr int kRank = kInklingCrossPassRank;
  const int cat_dim = 2 * hidden;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const size_t total_groups = kBatched
                                  ? (static_cast<size_t>(batch_m) * static_cast<size_t>(n_streams))
                                  : static_cast<size_t>(n_streams);

  // Kernel 2: Split-K=8 down-proj d[tok, s, r] = w_down[s, r, :] @ cat[tok, s, :]
  {
    constexpr int kSplitK = 8, kRanksPerWg = 2, kLocal = kRanksPerWg * kSplitK, kVec = 32;
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
    const int k_slice = cat_dim / kSplitK;

    q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(total_groups, static_cast<size_t>((kRank / kRanksPerWg) * kLocal)),
            sycl::range<2>(1, kLocal)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          const int tok = kBatched ? (grp / n_streams) : 0;
          const int s = kBatched ? (grp - tok * n_streams) : grp;
          const int lid = static_cast<int>(item.get_local_id(1));
          const int local_r = lid / kSplitK;
          const int ks = lid % kSplitK;
          const int r = static_cast<int>(item.get_group(1)) * kRanksPerWg + local_r;

          const sycl::half* cat_s = cat_scratch + static_cast<size_t>(grp) * cat_dim;
          const sycl::half* wd_row = w_down + static_cast<size_t>(s * kRank + r) * cat_dim;
          slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float),
                      dot_f16_dual<kVec>(cat_s, wd_row, ks * k_slice, (ks + 1) * k_slice,
                                         xedeek::esimd_lsc::kLoadCached64,
                                         xedeek::esimd_lsc::kLoadStream64));
          esimd::barrier();

          if (ks == 0) {
            const auto p8 = esimd::slm_block_load<float, kSplitK>(
                static_cast<uint32_t>(local_r * kSplitK) * sizeof(float));
            esimd::block_store<float, 1>(
                d_scratch + grp * kRank + r,
                esimd::simd<float, 1>(esimd::reduce<float>(p8, std::plus<>{})));
          }
        });
  }

  // Kernel 3a: Split-R=4 up-project + (1 - tanh(af))*x + tanh(ag)*msg
  {
    constexpr int kSplitR = 4, kVec = 32;
    const int chunks = hidden / kVec;
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSplitR * 2 * kVec) * sizeof(float);

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(total_groups, static_cast<size_t>(chunks * kSplitR)),
                          sycl::range<2>(1, kSplitR)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          if constexpr (!kBatched) {
            // Keep n_streams live in payload_arguments matching Rust launch ABI.
            if (n_streams <= 0) return;
          }
          const int tok = kBatched ? (grp / n_streams) : 0;
          const int s = kBatched ? (grp - tok * n_streams) : grp;
          const int c = static_cast<int>(item.get_group(1)) * kVec;
          const int ks = static_cast<int>(item.get_local_id(1));
          const size_t tok_off =
              kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : 0u;

          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
          const sycl::half* wuf = w_up_forget + static_cast<size_t>(s * kRank) * hidden;
          const sycl::half* wug = w_up_gain + static_cast<size_t>(s * kRank) * hidden;

          const int r_begin = ks * (kRank / kSplitR);
          const esimd::simd<float, 16> dv =
              esimd::block_load<float, 16>(d_scratch + grp * kRank + r_begin, kActProps);
          esimd::simd<float, kVec> af = 0.0f, ag = 0.0f;
          controller_v2_up_accum<kVec, 16, true>(wuf, wug, dv, r_begin, hidden, c, af, ag);

          slm_store_reduce2<kSplitR, kVec>(ks, 0, ks, af, ag);

          if (ks == 0) {
            const sycl::half* xs = select3(s, x0, x1, x2) + tok_off;
            sycl::half* dst = select3(s, out0, out1, out2) + tok_off;
            const sycl::half* msg_s = msg_scratch + static_cast<size_t>(grp) * hidden;
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kActProps);
            const esimd::simd<float, kVec> mv =
                esimd::block_load<sycl::half, kVec>(msg_s + c, kActProps);
            esimd::block_store<sycl::half, kVec>(
                dst + c,
                esimd::simd<sycl::half, kVec>((1.0f - esimd_tanh(af)) * xv + esimd_tanh(ag) * mv),
                kStoreProps);
          }
        });
  }

  // Kernel 3b: zero-loop register-resident RMSNorm(norm_w)
  constexpr int kThreads = 36, kVec = 64;
  constexpr uint32_t kSlmSqBytes = 40u * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(total_groups, kThreads), sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmSqBytes>();
        const int grp = static_cast<int>(item.get_group(0));
        const int tok = kBatched ? (grp / n_streams) : 0;
        const int s = kBatched ? (grp - tok * n_streams) : grp;
        const int lid = static_cast<int>(item.get_local_id(1));
        const int c = lid * kVec;
        const size_t tok_off =
            kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : 0u;

        const float* nw = select3(s, norm0, norm1, norm2);
        if (nw == nullptr) return;
        sycl::half* dst = select3(s, out0, out1, out2) + tok_off;

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
        const esimd::simd<float, kVec> v = esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
        const float inv_rms = slm_rmsnorm_inv<kThreads>(
            lid, esimd::reduce<float>(v * v, std::plus<>{}), 0u, inv_hidden, eps);
        esimd::block_store<sycl::half, kVec>(
            dst + c,
            esimd::simd<sycl::half, kVec>((v * inv_rms) *
                                          esimd::block_load<float, kVec>(nw + c, kActProps)),
            kStoreProps);
      });
}

}  // namespace

sycl::event launch_inkling_controller_v2(
    sycl::queue& q, const sycl::half* x0, const sycl::half* x1, const sycl::half* x2,
    const sycl::half* saved, const sycl::half* prior_last, const float* cp_q0, const float* cp_q1,
    const float* cp_q2, const sycl::half* w_down, const sycl::half* w_up_forget,
    const sycl::half* w_up_gain, const float* norm0, const float* norm1, const float* norm2,
    sycl::half* out0, sycl::half* out1, sycl::half* out2, sycl::half* msg_scratch,
    sycl::half* cat_scratch, float* d_scratch, int n_streams, int hidden, float eps, int batch_m) {
  constexpr int kRank = kInklingCrossPassRank;
  const int cat_dim = 2 * hidden;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));

  if (hidden == 2304) {
    {
      constexpr int kThreads = 36, kVec = 64, kSlmStride = 40;
      constexpr uint32_t kSlmBytes = 3u * kSlmStride * sizeof(float);
      const size_t total_groups = static_cast<size_t>(batch_m) * static_cast<size_t>(n_streams);
      q.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(total_groups, kThreads), sycl::range<2>(1, kThreads)),
          [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int grp = static_cast<int>(item.get_group(0));
            const int tok = grp / n_streams;
            const int s = grp - tok * n_streams;
            const int lid = static_cast<int>(item.get_local_id(1));
            const int c = lid * kVec;
            const size_t tok_off = static_cast<size_t>(tok) * static_cast<size_t>(hidden);

            constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
            constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
            const sycl::half* xs = select3(s, x0, x1, x2) + tok_off;
            const float* qp = select3(s, cp_q0, cp_q1, cp_q2);

            const esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qp + c, kLoadProps);
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved + tok_off + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_last + tok_off + c, kLoadProps);
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kLoadProps);

            slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float),
                        esimd::reduce<float>(qv * sv, std::plus<>{}));
            slm_put_f32(static_cast<uint32_t>(kSlmStride + lid) * sizeof(float),
                        esimd::reduce<float>(qv * pv, std::plus<>{}));
            slm_put_f32(static_cast<uint32_t>(2 * kSlmStride + lid) * sizeof(float),
                        esimd::reduce<float>(xv * xv, std::plus<>{}));
            esimd::barrier();

            float w0, w1;
            controller_v2_depth2_weights(reduce_slm_sum<kThreads>(0u),
                                         reduce_slm_sum<kThreads>(kSlmStride * sizeof(float)),
                                         inv_sqrt_hidden, w0, w1);
            const float inv_x = rsqrt_nr(
                reduce_slm_sum<kThreads>(2u * kSlmStride * sizeof(float)) * inv_hidden + eps);

            sycl::half* msg_s = msg_scratch + static_cast<size_t>(grp) * hidden;
            sycl::half* cat_s = cat_scratch + static_cast<size_t>(grp) * cat_dim;
            const esimd::simd<float, kVec> mv = w0 * sv + w1 * pv;
            esimd::block_store<sycl::half, kVec>(msg_s + c, esimd::simd<sycl::half, kVec>(mv),
                                                 kStoreProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + c, esimd::simd<sycl::half, kVec>(xv * inv_x), kStoreProps);
            const float inv_m = slm_rmsnorm_inv<kThreads>(
                lid, esimd::reduce<float>(mv * mv, std::plus<>{}), 0u, inv_hidden, eps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          });
    }

    return (batch_m == 1)
               ? launch_controller_v2_tail_2304<false>(
                     q, x0, x1, x2, w_down, w_up_forget, w_up_gain, norm0, norm1, norm2, out0, out1,
                     out2, msg_scratch, cat_scratch, d_scratch, n_streams, hidden, eps, 1)
               : launch_controller_v2_tail_2304<true>(
                     q, x0, x1, x2, w_down, w_up_forget, w_up_gain, norm0, norm1, norm2, out0, out1,
                     out2, msg_scratch, cat_scratch, d_scratch, n_streams, hidden, eps, batch_m);
  }

  constexpr int kThreads = 32, kVec = 32;
  const int chunks = hidden / kVec;

  {
    constexpr uint32_t kSlmBytes = 3u * kThreads * sizeof(float);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), kThreads),
                          sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int s = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(1));
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
          const sycl::half* xs = select3(s, x0, x1, x2);
          const float* qp = select3(s, cp_q0, cp_q1, cp_q2);

          float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qp + c, kLoadProps);
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_last + c, kLoadProps);
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kLoadProps);
            d0 += esimd::reduce<float>(qv * sv, std::plus<>{});
            d1 += esimd::reduce<float>(qv * pv, std::plus<>{});
            xsq += esimd::reduce<float>(xv * xv, std::plus<>{});
          }
          slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float), d0);
          slm_put_f32(static_cast<uint32_t>(kThreads + lid) * sizeof(float), d1);
          slm_put_f32(static_cast<uint32_t>(2 * kThreads + lid) * sizeof(float), xsq);
          esimd::barrier();

          float w0, w1;
          controller_v2_depth2_weights(reduce_slm_sum<kThreads>(0u),
                                       reduce_slm_sum<kThreads>(kThreads * sizeof(float)),
                                       inv_sqrt_hidden, w0, w1);
          const float inv_x =
              rsqrt_nr(reduce_slm_sum<kThreads>(2u * kThreads * sizeof(float)) * inv_hidden + eps);

          sycl::half* msg_s = msg_scratch + static_cast<size_t>(s) * hidden;
          sycl::half* cat_s = cat_scratch + static_cast<size_t>(s) * cat_dim;
          float msq = 0.0f;
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_last + c, kLoadProps);
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kLoadProps);
            const esimd::simd<float, kVec> mv = w0 * sv + w1 * pv;
            msq += esimd::reduce<float>(mv * mv, std::plus<>{});
            esimd::block_store<sycl::half, kVec>(msg_s + c, esimd::simd<sycl::half, kVec>(mv),
                                                 kStoreProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + c, esimd::simd<sycl::half, kVec>(xv * inv_x), kStoreProps);
          }
          const float inv_m = slm_rmsnorm_inv<kThreads>(lid, msq, 0u, inv_hidden, eps);
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> mv =
                esimd::block_load<sycl::half, kVec>(msg_s + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          }
        });
  }

  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(kRank)),
                        sycl::range<2>(1, 2)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int r = static_cast<int>(item.get_global_id(1));
        const sycl::half* cat_s = cat_scratch + static_cast<size_t>(s) * cat_dim;
        const sycl::half* wd_row = w_down + static_cast<size_t>(s * kRank + r) * cat_dim;
        esimd::block_store<float, 1>(
            d_scratch + s * kRank + r,
            esimd::simd<float, 1>(dot_f16_dual<kVec>(cat_s, wd_row, 0, cat_dim,
                                                     xedeek::esimd_lsc::kLoadCached32,
                                                     xedeek::esimd_lsc::kLoadStream32)));
      });

  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(chunks)),
                        sycl::range<2>(1, 1)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int c = static_cast<int>(item.get_group(1)) * kVec;
        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        const sycl::half* xs = select3(s, x0, x1, x2);
        sycl::half* dst = select3(s, out0, out1, out2);
        const sycl::half* msg_s = msg_scratch + static_cast<size_t>(s) * hidden;
        const sycl::half* wuf = w_up_forget + static_cast<size_t>(s * kRank) * hidden;
        const sycl::half* wug = w_up_gain + static_cast<size_t>(s * kRank) * hidden;
        const esimd::simd<float, kRank> dv =
            esimd::block_load<float, kRank>(d_scratch + s * kRank, kActProps);

        esimd::simd<float, kVec> af = 0.0f, ag = 0.0f;
        controller_v2_up_accum<kVec, kRank, false>(wuf, wug, dv, 0, hidden, c, af, ag);

        const esimd::simd<float, kVec> xv = esimd::block_load<sycl::half, kVec>(xs + c, kActProps);
        const esimd::simd<float, kVec> mv =
            esimd::block_load<sycl::half, kVec>(msg_s + c, kActProps);
        esimd::block_store<sycl::half, kVec>(
            dst + c,
            esimd::simd<sycl::half, kVec>((1.0f - esimd_tanh(af)) * xv + esimd_tanh(ag) * mv),
            kStoreProps);
      });

  constexpr uint32_t kSlmSqBytes = kThreads * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmSqBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const float* nw = select3(s, norm0, norm1, norm2);
        if (nw == nullptr) return;
        sycl::half* dst = select3(s, out0, out1, out2);

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
        float sq = 0.0f;
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const esimd::simd<float, kVec> v =
              esimd::block_load<sycl::half, kVec>(dst + chunk * kVec, kActProps);
          sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        const float inv_rms = slm_rmsnorm_inv<kThreads>(lid, sq, 0u, inv_hidden, eps);
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> v =
              esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
          esimd::block_store<sycl::half, kVec>(
              dst + c,
              esimd::simd<sycl::half, kVec>((v * inv_rms) *
                                            esimd::block_load<float, kVec>(nw + c, kActProps)),
              kStoreProps);
        }
      });
}

sycl::event launch_inkling_moe_router_topk(sycl::queue& q, const sycl::half* x,
                                           const sycl::half* router_weight,
                                           const float* router_bias, int32_t* out_expert_ids,
                                           float* out_expert_weights, int num_experts, int hidden,
                                           int top_k, float route_scale, float* logits_scratch,
                                           int batch_m, float top_p, int min_k,
                                           int32_t* k_eff_accum) {
  if ((hidden % 256) == 0) {
    constexpr int kExpertsPerWg = 4, kSplitK = 4, kLocal = kExpertsPerWg * kSplitK;
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
    const int num_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
    const int k_slice = hidden / kSplitK;

    auto run_k1 = [&](auto batched_tag) {
      constexpr bool kBatched = decltype(batched_tag)::value;
      q.parallel_for(
          sycl::nd_range<1>(
              sycl::range<1>(static_cast<size_t>(batch_m) * static_cast<size_t>(num_wgs) * kLocal),
              sycl::range<1>(kLocal)),
          [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int wg_flat = static_cast<int>(item.get_group(0));
            const int tok = kBatched ? (wg_flat / num_wgs) : 0;
            const int wg = kBatched ? (wg_flat - tok * num_wgs) : wg_flat;
            const int lid = static_cast<int>(item.get_local_id(0));
            const int local_e = lid / kSplitK;
            const int ks = lid % kSplitK;
            const int e = wg * kExpertsPerWg + local_e;
            const sycl::half* x_tok =
                kBatched ? (x + static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : x;

            float part = 0.0f;
            if (e < num_experts) {
              const sycl::half* w_row = router_weight + static_cast<size_t>(e) * hidden;
              const int k_begin = ks * k_slice;
              part = dot_f16_vec64<true>(x_tok, w_row, k_begin, k_begin + k_slice,
                                         xedeek::esimd_lsc::kLoadCached64,
                                         xedeek::esimd_lsc::kLoadStream64);
            }
            slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float), part);
            esimd::barrier();

            if (ks == 0 && e < num_experts) {
              const auto p4 = esimd::slm_block_load<float, kSplitK>(
                  static_cast<uint32_t>(local_e * kSplitK) * sizeof(float));
              esimd::block_store<float, 1>(
                  logits_scratch + static_cast<size_t>(tok) * num_experts + e,
                  esimd::simd<float, 1>(esimd::reduce<float>(p4, std::plus<>{})));
            }
          });
    };
    if (batch_m == 1)
      run_k1(std::false_type{});
    else
      run_k1(std::true_type{});
  } else {
    constexpr int kExpertsPerWg = 4;
    const int num_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kExpertsPerWg),
                                     sycl::range<1>(kExpertsPerWg)),
                   [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                     const int e = static_cast<int>(item.get_global_linear_id());
                     if (e >= num_experts) return;
                     const sycl::half* w_row = router_weight + static_cast<size_t>(e) * hidden;
                     const float dot =
                         dot_f16_vec64<false>(x, w_row, 0, hidden, xedeek::esimd_lsc::kLoadCached64,
                                              xedeek::esimd_lsc::kLoadStream64);
                     esimd::block_store<float, 1>(logits_scratch + e, esimd::simd<float, 1>(dot));
                   });
  }

  if (num_experts == 128 && top_k == 8) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch_m)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int tok = static_cast<int>(item.get_group(0));
          const float* logits_tok = logits_scratch + static_cast<size_t>(tok) * 128u;
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;

          esimd::simd<float, 32> raw[4], bi[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const esimd::simd<float, 32> lg =
                esimd::block_load<float, 32>(logits_tok + b * 32, kLoadProps);
            const esimd::simd<float, 32> rb =
                (router_bias != nullptr)
                    ? esimd::block_load<float, 32>(router_bias + b * 32, kLoadProps)
                    : esimd::simd<float, 32>(0.0f);
            raw[b] = esimd_sigmoid60(lg);
            bi[b] = raw[b] + rb;
          }

          esimd::simd<int32_t, 8> sel_ids = 0;
          esimd::simd<float, 8> sel_raw = 0.0f;
          float topk_sum = 0.0f;

#pragma unroll
          for (int k = 0; k < 8; ++k) {
            int best_blk = 0;
            float best_bi = esimd::hmax<float>(bi[0]);
#pragma unroll
            for (int b = 1; b < 4; ++b) {
              const float mb = esimd::hmax<float>(bi[b]);
              if (mb > best_bi) {
                best_bi = mb;
                best_blk = b;
              }
            }

            int32_t best_e = 0;
            float raw_val = 0.0f;
            auto pick = [&](esimd::simd<float, 32>& bi_v, const esimd::simd<float, 32>& raw_v,
                            int32_t base) SYCL_ESIMD_FUNCTION {
              const esimd::simd<int32_t, 32> idx(base, 1);
              best_e = argmax_idx_tie_low<32>(bi_v, idx, best_bi, 1024);
              bi_v.merge(-1e30f, idx == best_e);
              raw_val = static_cast<float>(raw_v[best_e - base]);
            };
            if (best_blk == 0)
              pick(bi[0], raw[0], 0);
            else if (best_blk == 1)
              pick(bi[1], raw[1], 32);
            else if (best_blk == 2)
              pick(bi[2], raw[2], 64);
            else
              pick(bi[3], raw[3], 96);

            sel_ids[k] = best_e;
            sel_raw[k] = raw_val;
            topk_sum += raw_val;
          }

          int32_t k_eff = 8;
          float kept_sum = topk_sum;
          if (top_p < 1.0f && min_k < 8) {
            const int eff_min = (min_k < 1) ? 1 : min_k;
            const float thresh = top_p * topk_sum;
            float cum = 0.0f;
            for (int k = 0; k < 8; ++k) {
              cum += static_cast<float>(sel_raw[k]);
              if ((k + 1) >= eff_min && cum >= thresh) {
                k_eff = k + 1;
                break;
              }
            }
            kept_sum = cum;
            for (int k = k_eff; k < 8; ++k) {
              sel_ids[k] = -1;
              sel_raw[k] = 0.0f;
            }
          }
          const float inv = route_scale / (kept_sum + 1e-20f);
          esimd::block_store<int32_t, 8>(out_expert_ids + static_cast<size_t>(tok) * 8u, sel_ids);
          esimd::block_store<float, 8>(out_expert_weights + static_cast<size_t>(tok) * 8u,
                                       sel_raw * inv);
          if (k_eff_accum != nullptr) {
            esimd::atomic_update<esimd::atomic_op::add>(k_eff_accum, esimd::simd<uint32_t, 1>(0u),
                                                        esimd::simd<int32_t, 1>(k_eff),
                                                        esimd::simd_mask<1>(1));
          }
        });
  }

  constexpr uint32_t kMaxExperts = 256u, kMaxTopK = 16u;
  constexpr uint32_t kOffRaw = 0u, kOffBi = kMaxExperts * sizeof(float);
  constexpr uint32_t kOffIds = 2u * kMaxExperts * sizeof(float);
  constexpr uint32_t kOffWts = kOffIds + kMaxTopK * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kOffWts + kMaxTopK * sizeof(float);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
      [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int num_chunks = (num_experts + 31) / 32;

        for (int c = 0; c < num_chunks; ++c) {
          const int base = c * 32;
          esimd::simd<float, 32> lg = -60.0f, rb = 0.0f;
          if (base + 32 <= num_experts) {
            lg = esimd::block_load<float, 32>(logits_scratch + base);
            if (router_bias != nullptr) rb = esimd::block_load<float, 32>(router_bias + base);
          } else {
            for (int i = 0; i < num_experts - base; ++i) {
              lg[i] = logits_scratch[base + i];
              if (router_bias != nullptr) rb[i] = router_bias[base + i];
            }
          }
          esimd::simd<float, 32> raw = esimd_sigmoid60(lg);
          esimd::simd<float, 32> bi = raw + rb;
          if (base + 32 > num_experts) {
            bi.merge(-1e30f, esimd::simd<int32_t, 32>(base, 1) >= num_experts);
          }
          esimd::slm_block_store<float, 32>(kOffRaw + static_cast<uint32_t>(base) * sizeof(float),
                                            raw);
          esimd::slm_block_store<float, 32>(kOffBi + static_cast<uint32_t>(base) * sizeof(float),
                                            bi);
        }

        float topk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
          int32_t best_e = 0;
          float best_bi = -1e30f;
          for (int c = 0; c < num_chunks; ++c) {
            const esimd::simd<float, 32> v = esimd::slm_block_load<float, 32>(
                kOffBi + static_cast<uint32_t>(c * 32) * sizeof(float));
            const float cm = esimd::hmax<float>(v);
            if (cm > best_bi) {
              best_bi = cm;
              best_e = argmax_idx_tie_low<32>(v, esimd::simd<int32_t, 32>(c * 32, 1), cm, 1024);
            }
          }
          slm_put_f32(kOffBi + static_cast<uint32_t>(best_e) * sizeof(float), -1e30f);
          const float raw_val = esimd::slm_block_load<float, 1>(
              kOffRaw + static_cast<uint32_t>(best_e) * sizeof(float))[0];
          esimd::slm_block_store<int32_t, 1>(kOffIds + static_cast<uint32_t>(k) * sizeof(int32_t),
                                             esimd::simd<int32_t, 1>(best_e));
          slm_put_f32(kOffWts + static_cast<uint32_t>(k) * sizeof(float), raw_val);
          topk_sum += raw_val;
        }

        const float inv = route_scale / (topk_sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
          out_expert_ids[k] = esimd::slm_block_load<int32_t, 1>(kOffIds + static_cast<uint32_t>(k) *
                                                                              sizeof(int32_t))[0];
          out_expert_weights[k] = esimd::slm_block_load<float, 1>(
                                      kOffWts + static_cast<uint32_t>(k) * sizeof(float))[0] *
                                  inv;
        }
      });
}

sycl::event launch_inkling_qrgs_kv_w4a16(sycl::queue& q, const sycl::half* in_q,
                                         const sycl::half* in_k, const sycl::half* in_v,
                                         const uint32_t* qrgs_w, const sycl::half* qrgs_s,
                                         const uint32_t* wk_w, const sycl::half* wk_s,
                                         const uint32_t* wv_w, const sycl::half* wv_s,
                                         sycl::half* qrgs_out, sycl::half* k_out, sycl::half* v_out,
                                         int qrgs_rows, int kv_dim, int hidden) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 3, kWgTiles = 4, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int qrgs_tiles = qrgs_rows / kTileN;
  const int kv_tiles = kv_dim / kTileN;
  const int total_tiles = qrgs_tiles + 2 * kv_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int linear_tile = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        const bool valid_tile = (linear_tile < total_tiles);
        int nt = linear_tile;
        const sycl::half* x_base = in_q;
        const uint32_t* w_mat = qrgs_w;
        const sycl::half* s_mat = qrgs_s;
        sycl::half* dst_mat = qrgs_out;
        if (linear_tile >= qrgs_tiles) {
          if (linear_tile < qrgs_tiles + kv_tiles) {
            nt = linear_tile - qrgs_tiles;
            x_base = in_k;
            w_mat = wk_w;
            s_mat = wk_s;
            dst_mat = k_out;
          } else {
            nt = linear_tile - qrgs_tiles - kv_tiles;
            x_base = in_v;
            w_mat = wv_w;
            s_mat = wv_s;
            dst_mat = v_out;
          }
        }

        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc = 0.0f;
        if (valid_tile && kg_begin < kg_end) {
          const uint32_t* w_base = w_mat + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = s_mat + static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            w4a16_accum_kgroup_1tok(w_base + static_cast<size_t>(kg) * 256u,
                                    x_base + static_cast<size_t>(kg) * kGroup,
                                    s_base + static_cast<size_t>(kg) * kTileN, acc);
          }
        }

        const auto sum = slm_store_reduce1<kSplitK, kTileN>(lid, local_t, s, acc);
        if (s == 0 && valid_tile) {
          esimd::block_store<sycl::half, kTileN>(dst_mat + nt * kTileN,
                                                 esimd::simd<sycl::half, kTileN>(sum));
        }
      });
}

sycl::event launch_inkling_o_proj_sconv_res(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* o_w, const sycl::half* o_s,
                                            const float* w_static, sycl::half* ring,
                                            const sycl::half* res_in, sycl::half* out, int hidden,
                                            int q_dim, int pos_imm, const int32_t* pos_dev) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 6, kWgTiles = 2, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = q_dim / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          const uint32_t* w_base = o_w + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = o_s + static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            w4a16_accum_kgroup_1tok(w_base + static_cast<size_t>(kg) * 256u,
                                    x + static_cast<size_t>(kg) * kGroup,
                                    s_base + static_cast<size_t>(kg) * kTileN, acc);
          }
        }

        const auto sum = slm_store_reduce1<kSplitK, kTileN>(lid, local_t, s, acc);
        if (s == 0 && nt < num_n_tiles) {
          const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
          sconv4_static_res_store<kTileN>(sum, ring, hidden, w_static, res_in, out, nt * kTileN, p);
        }
      });
}

sycl::event launch_inkling_moe_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kExpertThreads = 8, kWgTiles = 2, kLocal = kWgTiles * kExpertThreads;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kExpertThreads;
        const int e_tid = lid - local_nt * kExpertThreads;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_nt;

        esimd::simd<float, kTileN> weighted_acc = 0.0f;
        if (nt < num_n_tiles) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int e = e_tid; e < num_active; e += kExpertThreads) {
            const int32_t slot = active_expert_ids[e];
            if (slot < 0) continue;
            const float rw = active_expert_weights[e];
            const sycl::half* x_e = x_mid + static_cast<size_t>(e) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
            esimd::simd<float, kTileN> exp_acc = 0.0f;
            for (int kg = 0; kg < num_k_groups; ++kg) {
              w4a16_accum_kgroup_1tok(slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                                      x_e + static_cast<size_t>(kg) * kGroup,
                                      slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN,
                                      exp_acc);
            }
            weighted_acc += exp_acc * rw;
          }
        }

        const auto sum =
            slm_store_reduce1<kExpertThreads, kTileN>(lid, local_nt, e_tid, weighted_acc);
        if (e_tid == 0 && nt < num_n_tiles) {
          const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
          sconv4_static_res_store<kTileN>(sum, ring, hidden, w_static, res_in, out, nt * kTileN, p);
        }
      });
}

sycl::event launch_inkling_moe_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                              const uint32_t* experts_qw,
                                              const sycl::half* experts_sc,
                                              const int32_t* active_expert_ids, sycl::half* out_mid,
                                              int num_active, int inter, int hidden, float gate_cap,
                                              float up_cap) {
  const int total_tiles = num_active * (inter / W4A16G128Spec::kTileN);
  const int num_k_groups = hidden / W4A16G128Spec::kGroupSize;
  if (total_tiles <= 1024 && num_k_groups >= 8) {
    return launch_inkling_moe_gate_up_swiglu_impl<2>(q, x, experts_qw, experts_sc,
                                                     active_expert_ids, out_mid, num_active, inter,
                                                     hidden, gate_cap, up_cap);
  }
  return launch_inkling_moe_gate_up_swiglu_impl<1>(q, x, experts_qw, experts_sc, active_expert_ids,
                                                   out_mid, num_active, inter, hidden, gate_cap,
                                                   up_cap);
}

sycl::event launch_inkling_f16_softcap_argmax(sycl::queue& q, const sycl::half* logits_f16,
                                              float* logits_f32_out, int32_t* out_token,
                                              const uint32_t* draft_vocab_map, float* argmax_vals,
                                              int32_t* argmax_idxs, int active_vocab,
                                              int argmax_vocab, float softcap) {
  constexpr int kNumWgs = 64, kThreads = 16, kVec = 32;
  constexpr uint32_t kSlmBytes =
      static_cast<uint32_t>(kThreads) * (sizeof(float) + sizeof(int32_t));
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
  const bool do_softcap = (softcap > 0.0f);
  const bool write_f32 = (logits_f32_out != nullptr);
  const int total_elems = write_f32 ? active_vocab : argmax_vocab;

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(kNumWgs * kThreads), sycl::range<1>(kThreads)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   esimd::slm_init<kSlmBytes>();
                   const int wg = static_cast<int>(item.get_group(0));
                   const int lid = static_cast<int>(item.get_local_id(0));
                   const int gid = wg * kThreads + lid;
                   constexpr int kStride = kNumWgs * kThreads * kVec;
                   constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;
                   constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

                   float best_val = -1e30f;
                   int32_t best_idx = 0;

                   for (int base = gid * kVec; base < total_elems; base += kStride) {
                     if (base + kVec <= total_elems) {
                       esimd::simd<float, kVec> v =
                           esimd::block_load<sycl::half, kVec>(logits_f16 + base, kLoadProps);
                       if (do_softcap) {
                         const esimd::simd<float, kVec> u = v * inv_cap;
                         const esimd::simd<float, kVec> a = esimd::abs(u);
                         const esimd::simd<float, kVec> e = esimd::exp(-2.0f * a);
                         const esimd::simd<float, kVec> mag = (1.0f - e) / (1.0f + e);
                         esimd::simd<float, kVec> t = esimd::merge(-mag, mag, u < 0.0f);
                         t = esimd::merge(u * (1.0f - (u * u) * (1.0f / 3.0f)), t, a < 1.0e-3f);
                         v = softcap * t;
                       }
                       if (write_f32)
                         esimd::block_store<float, kVec>(logits_f32_out + base, v, kStoreProps);
                       if (base < argmax_vocab) {
                         const esimd::simd<int32_t, kVec> idx(base, 1);
                         if (base + kVec > argmax_vocab) v.merge(-1e30f, idx >= argmax_vocab);
                         const float cm = esimd::hmax<float>(v);
                         if (cm > best_val) {
                           best_val = cm;
                           best_idx = argmax_idx_tie_low<kVec>(v, idx, cm);
                         }
                       }
                     } else {
                       for (int i = base; i < total_elems; ++i) {
                         float v = static_cast<float>(logits_f16[i]);
                         if (do_softcap) {
                           const float u = v * inv_cap;
                           const float a = (u < 0.0f) ? -u : u;
                           const float e = esimd::exp(-2.0f * a);
                           const float mag = (1.0f - e) / (1.0f + e);
                           const float t = (a < 1.0e-3f) ? (u * (1.0f - (u * u) * (1.0f / 3.0f)))
                                                         : ((u < 0.0f) ? -mag : mag);
                           v = softcap * t;
                         }
                         if (write_f32) logits_f32_out[i] = v;
                         if (i < argmax_vocab && v > best_val) {
                           best_val = v;
                           best_idx = i;
                         }
                       }
                     }
                   }

                   slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float), best_val);
                   esimd::slm_block_store<int32_t, 1>(
                       static_cast<uint32_t>(kThreads) * sizeof(float) +
                           static_cast<uint32_t>(lid) * sizeof(int32_t),
                       esimd::simd<int32_t, 1>(best_idx));
                   esimd::barrier();

                   if (lid == 0) {
                     const auto vals = esimd::slm_block_load<float, kThreads>(0u);
                     const auto idxs = esimd::slm_block_load<int32_t, kThreads>(
                         static_cast<uint32_t>(kThreads) * sizeof(float));
                     const float m = esimd::hmax<float>(vals);
                     argmax_vals[wg] = m;
                     argmax_idxs[wg] = argmax_idx_tie_low<kThreads>(vals, idxs, m);
                   }
                 });

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
      [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
        const auto vals = esimd::block_load<float, kNumWgs>(argmax_vals);
        const auto idxs = esimd::block_load<int32_t, kNumWgs>(argmax_idxs);
        const int32_t best = argmax_idx_tie_low<kNumWgs>(vals, idxs, esimd::hmax<float>(vals));
        out_token[0] =
            (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[best]) : best;
      });
}

// --- Batched Speculative Verify (M = 1..8) Kernels for Real Inkling-2-Mini ---

template <int kSplitK>
sycl::event launch_inkling_w4a16_batched_f32_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* qweight, const sycl::half* scales,
                                                  sycl::half* y, int m, int n, int k) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (kSplitK == 1) ? 16 : ((kSplitK == 3) ? 4 : ((kSplitK == 6) ? 2 : 4));
  constexpr int kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes =
      (kSplitK > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;
  const int num_pairs = (m + 1) / 2;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(num_pairs), static_cast<size_t>(num_wgs) * kLocal),
          sycl::range<2>(1, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (kSplitK > 1) esimd::slm_init<kSlmBytes>();
        const int pair_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int nt = static_cast<int>(item.get_group(1)) * kWgTiles + local_t;

        const int tok0 = pair_id * 2, tok1 = tok0 + 1;
        const bool has1 = (tok1 < m);
        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc0 = 0.0f, acc1 = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const sycl::half* x0_base = x + static_cast<size_t>(tok0) * static_cast<size_t>(k);
          const sycl::half* x1_base =
              x + static_cast<size_t>(has1 ? tok1 : tok0) * static_cast<size_t>(k);
          const uint32_t* w_base = qweight + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = scales + static_cast<size_t>(nt) * num_k_groups * kTileN;
          esimd::simd<float, kTileN> d0 = 0.0f, d1 = 0.0f;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            w4a16_accum_kgroup<true, false>(w_base + static_cast<size_t>(kg) * 256u, nullptr,
                                            x0_base + static_cast<size_t>(kg) * kGroup,
                                            x1_base + static_cast<size_t>(kg) * kGroup,
                                            s_base + static_cast<size_t>(kg) * kTileN, nullptr,
                                            has1, acc0, d0, acc1, d1);
          }
        }

        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
        if constexpr (kSplitK > 1) {
          slm_store_reduce2<kSplitK, kTileN>(lid, local_t, s, acc0, acc1, has1);
          if (s != 0) return;
        }
        if (nt < num_n_tiles) {
          esimd::block_store<sycl::half, kTileN>(
              y + static_cast<size_t>(tok0) * static_cast<size_t>(n) + nt * kTileN,
              esimd::simd<sycl::half, kTileN>(acc0), kStoreProps);
          if (has1) {
            esimd::block_store<sycl::half, kTileN>(
                y + static_cast<size_t>(tok1) * static_cast<size_t>(n) + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(acc1), kStoreProps);
          }
        }
      });
}

sycl::event launch_inkling_w4a16_batched_f32(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const sycl::half* scales,
                                             sycl::half* y, int m, int n, int k, int split_k) {
  switch (split_k) {
    case 1:
      return launch_inkling_w4a16_batched_f32_impl<1>(q, x, qweight, scales, y, m, n, k);
    case 3:
      return launch_inkling_w4a16_batched_f32_impl<3>(q, x, qweight, scales, y, m, n, k);
    default:
      return launch_inkling_w4a16_batched_f32_impl<4>(q, x, qweight, scales, y, m, n, k);
  }
}

sycl::event launch_inkling_moe_group_experts(sycl::queue& q, const int32_t* expert_ids, int m,
                                             int top_k, int32_t* uniq_expert_id, int32_t* uniq_cnt,
                                             int32_t* uniq_pair_idx, int32_t* num_uniq) {
  const int total_pairs = m * top_k;
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          int32_t n_u = 0;
                          for (int p = 0; p < total_pairs; ++p) {
                            const int32_t eid = expert_ids[p];
                            if (eid < 0) continue;
                            int32_t found = -1;
                            for (int32_t u = 0; u < n_u; ++u) {
                              if (uniq_expert_id[u] == eid && uniq_cnt[u] < 2) {
                                found = u;
                                break;
                              }
                            }
                            if (found >= 0) {
                              uniq_pair_idx[found * 8 + 1] = p;
                              uniq_cnt[found] = 2;
                            } else {
                              uniq_expert_id[n_u] = eid;
                              uniq_cnt[n_u] = 1;
                              uniq_pair_idx[n_u * 8] = p;
                              ++n_u;
                            }
                          }
                          num_uniq[0] = n_u;
                        });
}

sycl::event launch_inkling_moe_gate_up_swiglu_batched(
    sycl::queue& q, const sycl::half* x_batch, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* uniq_expert_id, const int32_t* uniq_cnt,
    const int32_t* uniq_pair_idx, const int32_t* num_uniq, sycl::half* out_mid, int max_uniq,
    int top_k, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 2, kWgTiles = 8, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * 4 * kTileN * sizeof(float));

  const int num_tiles = inter / kTileN;
  const int total_tiles = max_uniq * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int linear_tile = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        bool valid = (linear_tile < total_tiles);
        int u = 0, nt = 0;
        int32_t slot = -1, cnt = 0;
        if (valid) {
          u = linear_tile / num_tiles;
          if (u >= num_uniq[0]) {
            valid = false;
          } else {
            nt = linear_tile - u * num_tiles;
            slot = uniq_expert_id[u];
            cnt = uniq_cnt[u];
            if (slot < 0 || cnt <= 0) valid = false;
          }
        }

        const bool has1 = valid && (cnt > 1);
        const int32_t pair0 = valid ? uniq_pair_idx[u * 8] : 0;
        const int32_t pair1 = has1 ? uniq_pair_idx[u * 8 + 1] : pair0;
        esimd::simd<float, kTileN> gate_acc0 = 0.0f, up_acc0 = 0.0f, gate_acc1 = 0.0f,
                                   up_acc1 = 0.0f;

        if (valid) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

          const int tok0 = pair0 / top_k;
          const int tok1 = pair1 / top_k;
          const sycl::half* x0_base =
              x_batch + static_cast<size_t>(tok0) * static_cast<size_t>(hidden);
          const sycl::half* x1_base =
              x_batch + static_cast<size_t>(tok1) * static_cast<size_t>(hidden);
          const int kg_begin = (s * num_k_groups) / kSplitK;
          const int kg_end = ((s + 1) * num_k_groups) / kSplitK;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            w4a16_accum_kgroup<true, true>(slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u,
                                           slot_qw + up_w_base + static_cast<size_t>(kg) * 256u,
                                           x0_base + static_cast<size_t>(kg) * kGroup,
                                           x1_base + static_cast<size_t>(kg) * kGroup,
                                           slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN,
                                           slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN,
                                           has1, gate_acc0, up_acc0, gate_acc1, up_acc1);
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid * 4 * kTileN) * sizeof(float);
        esimd::slm_block_store<float, kTileN>(my_off, gate_acc0);
        esimd::slm_block_store<float, kTileN>(my_off + kTileN * sizeof(float), up_acc0);
        esimd::slm_block_store<float, kTileN>(my_off + 2 * kTileN * sizeof(float), gate_acc1);
        esimd::slm_block_store<float, kTileN>(my_off + 3 * kTileN * sizeof(float), up_acc1);
        esimd::barrier();

        if (valid && s == 0) {
          const uint32_t off1 =
              static_cast<uint32_t>((local_t * kSplitK + 1) * 4 * kTileN) * sizeof(float);
          gate_acc0 += esimd::slm_block_load<float, kTileN>(off1);
          up_acc0 += esimd::slm_block_load<float, kTileN>(off1 + kTileN * sizeof(float));
          if (has1) {
            gate_acc1 += esimd::slm_block_load<float, kTileN>(off1 + 2 * kTileN * sizeof(float));
            up_acc1 += esimd::slm_block_load<float, kTileN>(off1 + 3 * kTileN * sizeof(float));
          }
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
          const auto mid0 = eval_softcap_swiglu<kTileN>(gate_acc0, up_acc0, gate_cap, up_cap);
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(pair0) * inter + nt * kTileN, mid0, kStoreProps);
          if (has1) {
            const auto mid1 = eval_softcap_swiglu<kTileN>(gate_acc1, up_acc1, gate_cap, up_cap);
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(pair1) * inter + nt * kTileN, mid1, kStoreProps);
          }
        }
      });
}

// --- Built-in Official DSpark MTP Drafter Kernels for Inkling-2-Mini ---

sycl::event launch_inkling_dspark_mix(sycl::queue& q, const sycl::half* taps, int b_count,
                                      int tap_stride, const float* fuse_alpha, const float* n0,
                                      const float* n1, const float* n2, const float* n3,
                                      sycl::half* out_mix, sycl::half* f_ring, int hidden,
                                      float eps, int pos_start) {
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(b_count * 4) * kLocal),
                        sycl::range<1>(kLocal)),
      [fuse_alpha, n0, n1, n2, n3, taps, tap_stride, hidden, eps, f_ring, pos_start, out_mix,
       b_count](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int b = wg / 4, m = wg - b * 4;

        const float a0 = fuse_alpha[m * 4 + 0], a1 = fuse_alpha[m * 4 + 1],
                    a2 = fuse_alpha[m * 4 + 2], a3 = fuse_alpha[m * 4 + 3];
        const float* nw = (m == 0) ? n0 : ((m == 1) ? n1 : ((m == 2) ? n2 : n3));
        const sycl::half* t0 = taps + static_cast<size_t>(b) * hidden;
        const sycl::half* t1 = taps + static_cast<size_t>(tap_stride + b) * hidden;
        const sycl::half* t2 = taps + static_cast<size_t>(2 * tap_stride + b) * hidden;
        const sycl::half* t3 = taps + static_cast<size_t>(3 * tap_stride + b) * hidden;

        auto load_mix = [&](int c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 16> {
          return a0 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t0 + c)) +
                 a1 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t1 + c)) +
                 a2 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t2 + c)) +
                 a3 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t3 + c));
        };

        float local_sq = 0.0f;
        for (int c = lid * 16; c < hidden; c += kLocal * 16) {
          const esimd::simd<float, 16> v = load_mix(c);
          local_sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        const float inv_rms = slm_rmsnorm_inv<kLocal, false>(
            lid, local_sq, 0u, 1.0f / static_cast<float>(hidden), eps);

        sycl::half* dst = (m == 3) ? (f_ring + static_cast<size_t>((pos_start + b) & 15) * hidden)
                                   : (out_mix + static_cast<size_t>(m * b_count + b) * hidden);
        for (int c = lid * 16; c < hidden; c += kLocal * 16) {
          esimd::block_store<sycl::half, 16>(
              dst + c, esimd::simd<sycl::half, 16>(
                           load_mix(c) * (inv_rms * esimd::block_load<float, 16>(nw + c))));
        }
      });
}

sycl::event launch_inkling_dspark_store_ctx_kv(sycl::queue& q, const sycl::half* kv_in,
                                               const float* k_norm_ctx, const float* rope_cos,
                                               const float* rope_sin, sycl::half* k_cache,
                                               sycl::half* v_cache, int b_count, int n_kv,
                                               int head_dim, int cap, float eps, int pos_start) {
  const int kv_dim = n_kv * head_dim, half_d = head_dim / 2;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(b_count * n_kv)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int b = idx / n_kv, h = idx - b * n_kv;
        const int pos = pos_start + b, slot = pos % cap;

        const sycl::half* kp = kv_in + static_cast<size_t>(b) * (2 * kv_dim) + h * head_dim;
        const sycl::half* vp = kp + kv_dim;
        sycl::half* k_dst = k_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
        sycl::half* v_dst = v_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

        esimd::block_store<sycl::half, 64>(v_dst, esimd::block_load<sycl::half, 64>(vp));
        esimd::block_store<sycl::half, 64>(v_dst + 64, esimd::block_load<sycl::half, 64>(vp + 64));
        dspark_head_rmsnorm_rope128(kp, k_dst, head_dim, eps, k_norm_ctx, rope_cos, pos, half_d,
                                    rope_sin);
      });
}

sycl::event launch_inkling_dspark_init_block(sycl::queue& q, const sycl::half* h_embed_tokens,
                                             const float* embed_norm, const sycl::half* mask_embed,
                                             int32_t anchor_tok, sycl::half* block_x,
                                             int block_size, int hidden, float eps) {
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int r = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        sycl::half* dst = block_x + static_cast<size_t>(r) * hidden;
        if (r == 0) {
          const sycl::half* emb = h_embed_tokens + static_cast<size_t>(anchor_tok) * hidden;
          float local_sq = 0.0f;
          for (int c = lid * 16; c < hidden; c += kLocal * 16) {
            esimd::simd<float, 16> v = esimd::block_load<sycl::half, 16>(emb + c);
            local_sq += esimd::reduce<float>(v * v, std::plus<>{});
          }
          const float inv_rms = slm_rmsnorm_inv<kLocal, false>(
              lid, local_sq, 0u, 1.0f / static_cast<float>(hidden), eps);
          for (int c = lid * 16; c < hidden; c += kLocal * 16) {
            esimd::simd<float, 16> v = esimd::block_load<sycl::half, 16>(emb + c);
            esimd::block_store<sycl::half, 16>(
                dst + c, esimd::simd<sycl::half, 16>(
                             v * (inv_rms * esimd::block_load<float, 16>(embed_norm + c))));
          }
        } else {
          for (int c = lid * 16; c < hidden; c += kLocal * 16) {
            esimd::block_store<sycl::half, 16>(dst + c,
                                               esimd::block_load<sycl::half, 16>(mask_embed + c));
          }
        }
      });
}

sycl::event launch_inkling_dspark_block_qk_rope(sycl::queue& q, sycl::half* qkv,
                                                const float* q_norm, const float* k_norm,
                                                const float* rope_cos, const float* rope_sin,
                                                int block_size, int n_heads, int n_kv, int head_dim,
                                                float eps, int pos_start) {
  const int q_dim = n_heads * head_dim, kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim, half_d = head_dim / 2, total_h = n_heads + n_kv;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * total_h),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / total_h, h = idx - r * total_h, pos = pos_start + r;
        const bool is_q = (h < n_heads);
        sycl::half* vec =
            is_q ? (qkv + static_cast<size_t>(r) * qkv_stride + h * head_dim)
                 : (qkv + static_cast<size_t>(r) * qkv_stride + q_dim + (h - n_heads) * head_dim);
        const float* nw = is_q ? q_norm : k_norm;
        dspark_head_rmsnorm_rope128(vec, vec, head_dim, eps, nw, rope_cos, pos, half_d, rope_sin);
      });
}

sycl::event launch_inkling_dspark_attn(sycl::queue& q, const sycl::half* qkv,
                                       const sycl::half* k_cache, const sycl::half* v_cache,
                                       sycl::half* attn_out, int block_size, int n_heads, int n_kv,
                                       int head_dim, int cap, int max_win, int pos_start) {
  const int q_dim = n_heads * head_dim, kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim, gqa_ratio = n_heads / n_kv;
  constexpr float kScale = 0.08838834764831845f;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * n_heads),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / n_heads, h = idx - r * n_heads, kvh = h / gqa_ratio;

        const sycl::half* qp = qkv + static_cast<size_t>(r) * qkv_stride + h * head_dim;
        const esimd::simd<float, 64> q0 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp)) * kScale;
        const esimd::simd<float, 64> q1 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp + 64)) * kScale;

        float m_val = -1e30f, d_val = 0.0f;
        esimd::simd<float, 64> o0 = 0.0f, o1 = 0.0f;
        auto attend_kv = [&](const sycl::half* kp, const sycl::half* vp) SYCL_ESIMD_FUNCTION {
          const esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(kp);
          const esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(kp + 64);
          const float score = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
          const float m_new = (score > m_val) ? score : m_val;
          const float alpha = esimd::exp(m_val - m_new);
          const float w = esimd::exp(score - m_new);
          d_val = d_val * alpha + w;
          m_val = m_new;
          o0 = o0 * alpha + esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(vp)) * w;
          o1 = o1 * alpha + esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(vp + 64)) * w;
        };

        const int first = (pos_start > max_win) ? (pos_start - max_win) : 0;
        for (int t = first; t < pos_start; ++t) {
          const size_t off = (static_cast<size_t>(t % cap) * n_kv + kvh) * head_dim;
          attend_kv(k_cache + off, v_cache + off);
        }
        for (int w = 0; w < block_size; ++w) {
          const sycl::half* kp = qkv + static_cast<size_t>(w) * qkv_stride + q_dim + kvh * head_dim;
          attend_kv(kp, kp + kv_dim);
        }

        const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        sycl::half* out_p = attn_out + static_cast<size_t>(r) * q_dim + h * head_dim;
        esimd::block_store<sycl::half, 64>(out_p, esimd::simd<sycl::half, 64>(o0 * inv_d));
        esimd::block_store<sycl::half, 64>(out_p + 64, esimd::simd<sycl::half, 64>(o1 * inv_d));
      });
}

sycl::event launch_inkling_dspark_swiglu(sycl::queue& q, const sycl::half* gu, sycl::half* out,
                                         int block_size, int inter) {
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>((block_size * inter) / 64)),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(item.get_group(0));
        const int chunks_per_row = inter / 64;
        const int b = cid / chunks_per_row, j = (cid - b * chunks_per_row) * 64;
        const sycl::half* row = gu + static_cast<size_t>(b) * (2 * inter);
        const esimd::simd<float, 64> g = esimd::block_load<sycl::half, 64>(row + j);
        const esimd::simd<float, 64> u = esimd::block_load<sycl::half, 64>(row + inter + j);
        esimd::block_store<sycl::half, 64>(
            out + static_cast<size_t>(b) * inter + j,
            esimd::simd<sycl::half, 64>((g * esimd_sigmoid60(g)) * u));
      });
}

sycl::event launch_inkling_dspark_markov_pre(sycl::queue& q, const sycl::half* f_ring,
                                             const sycl::half* normed_h, const sycl::half* rnn_w_f,
                                             const sycl::half* rnn_w_h, float* c_f, float* c_h,
                                             float* state, int num_drafts, int hidden, int rank,
                                             int pos_start) {
  const int out_dim = 3 * rank;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        if (r < rank) state[r] = 0.0f;

        float acc_f = 0.0f;
        if (pos_start > 0) {
          const sycl::half* f_prev = f_ring + static_cast<size_t>((pos_start - 1) & 15) * hidden;
          acc_f = dot_f16_vec64<false>(rnn_w_f + static_cast<size_t>(r) * hidden, f_prev, 0, hidden,
                                       esimd::properties{}, esimd::properties{});
        }
        c_f[r] = acc_f;

        const sycl::half* wh = rnn_w_h + static_cast<size_t>(r) * hidden;
        for (int i = 0; i < num_drafts; ++i) {
          const sycl::half* hi = normed_h + static_cast<size_t>(i) * hidden;
          c_h[static_cast<size_t>(i) * out_dim + r] =
              dot_f16_vec64<false>(wh, hi, 0, hidden, esimd::properties{}, esimd::properties{});
        }
      });
}

sycl::event launch_inkling_dspark_topk256_f16(sycl::queue& q, const sycl::half* base_logits_f16,
                                              float* cand_val, int32_t* cand_tok, int num_drafts,
                                              int vocab_stride, int argmax_vocab) {
  constexpr int kSlices = 32, kPerSlice = 8;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_drafts) * kSlices),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int d = wg / kSlices, s = wg - d * kSlices;
        const sycl::half* row = base_logits_f16 + static_cast<size_t>(d) * vocab_stride;

        float best_v[kPerSlice];
        int32_t best_i[kPerSlice];
#pragma unroll
        for (int k = 0; k < kPerSlice; ++k) {
          best_v[k] = -1e30f;
          best_i[k] = 0;
        }
        float min_v = -1e30f;
        int min_pos = 0;

        for (int idx = s; idx < argmax_vocab; idx += kSlices) {
          const float v = static_cast<float>(row[idx]);
          if (v > min_v) {
            best_v[min_pos] = v;
            best_i[min_pos] = idx;
            min_v = best_v[0];
            min_pos = 0;
#pragma unroll
            for (int k = 1; k < kPerSlice; ++k) {
              if (best_v[k] < min_v) {
                min_v = best_v[k];
                min_pos = k;
              }
            }
          }
        }

        const size_t base_out = static_cast<size_t>(d) * kInklingDsparkCands + s * kPerSlice;
#pragma unroll
        for (int k = 0; k < kPerSlice; ++k) {
          cand_val[base_out + k] = best_v[k];
          cand_tok[base_out + k] = best_i[k];
        }
      });
}

sycl::event launch_inkling_dspark_markov_step(
    sycl::queue& q, const sycl::half* h_markov_w1, const sycl::half* rnn_w_sp,
    const float* rnn_bias, const float* c_h_i, const float* c_f, const sycl::half* hidden_out_w,
    const float* hidden_out_b, const int32_t* prev_tok_dev, float* state, float* raw_rnn,
    sycl::half* delta_h, int hidden, int rank) {
  const int out_dim = 3 * rank;
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [prev_tok_dev, h_markov_w1, rank, rnn_w_sp, state, raw_rnn, rnn_bias, c_h_i,
       c_f](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        const sycl::half* w1_row = h_markov_w1 + static_cast<size_t>(prev_tok_dev[0]) * rank;
        const sycl::half* wr = rnn_w_sp + static_cast<size_t>(r) * (2 * rank);
        esimd::simd<float, 64> acc = 0.0f;
        for (int k = 0; k < rank; k += 64) {
          acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + k)) *
                 esimd::block_load<float, 64>(state + k);
          acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + rank + k)) *
                 esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(w1_row + k));
        }
        raw_rnn[r] = esimd::reduce<float>(acc, std::plus<>{}) + rnn_bias[r] + c_h_i[r] + c_f[r];
      });

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rank / 64)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int c = static_cast<int>(item.get_group(0)) * 64;
        const esimd::simd<float, 64> g_in = esimd::block_load<float, 64>(raw_rnn + c);
        const esimd::simd<float, 64> c_in = esimd::block_load<float, 64>(raw_rnn + rank + c);
        const esimd::simd<float, 64> l_in = esimd::block_load<float, 64>(raw_rnn + 2 * rank + c);
        const esimd::simd<float, 64> st = esimd::block_load<float, 64>(state + c);

        const esimd::simd<float, 64> gate = esimd_sigmoid60(g_in);
        auto tanh20 = [](const esimd::simd<float, 64>& x) SYCL_ESIMD_FUNCTION {
          const esimd::simd<float, 64> e2 =
              esimd::exp(2.0f * esimd::min(esimd::max(x, -20.0f), 20.0f));
          return (e2 - 1.0f) / (e2 + 1.0f);
        };
        esimd::block_store<float, 64>(state + c, gate * st + (1.0f - gate) * tanh20(c_in));
        esimd::block_store<float, 64>(raw_rnn + 2 * rank + c, tanh20(l_in));
      });

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(hidden / 4)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r0 = static_cast<int>(item.get_group(0)) * 4;
        const float* lf = raw_rnn + 2 * rank;
        esimd::simd<float, 64> lf_v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) lf_v[j] = esimd::block_load<float, 64>(lf + j * 64);
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
          const int r = r0 + dr;
          const sycl::half* wr = hidden_out_w + static_cast<size_t>(r) * rank;
          esimd::simd<float, 64> acc = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + j * 64)) * lf_v[j];
          }
          delta_h[r] =
              static_cast<sycl::half>(esimd::reduce<float>(acc, std::plus<>{}) + hidden_out_b[r]);
        }
      });
}

sycl::event launch_inkling_dspark_markov_rerank_argmax(sycl::queue& q, const uint32_t* lm_head_w,
                                                       const sycl::half* lm_head_s,
                                                       const sycl::half* delta_h,
                                                       const float* cand_val,
                                                       const int32_t* cand_tok, float* cand_scores,
                                                       int32_t* out_tok, int hidden) {
  constexpr int kGroup = W4A16G128Spec::kGroupSize, kTileN = W4A16G128Spec::kTileN;
  const int num_kg = hidden / kGroup;

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kInklingDsparkCands)),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int k = static_cast<int>(item.get_group(0));
        const int32_t tok = cand_tok[k];
        const int nt = tok >> 4, lane = tok & 15;
        const size_t tile_w_base = static_cast<size_t>(nt) * num_kg * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * num_kg * kTileN;

        float dot = 0.0f;
        for (int kg = 0; kg < num_kg; ++kg) {
          const float sc =
              static_cast<float>(lm_head_s[tile_s_base + static_cast<size_t>(kg) * kTileN + lane]);
          const uint32_t* w_base = lm_head_w + tile_w_base + static_cast<size_t>(kg) * 256u + lane;
          const sycl::half* x_base = delta_h + static_cast<size_t>(kg) * kGroup;
          float g_acc = 0.0f;
#pragma unroll
          for (int sub = 0; sub < 16; ++sub) {
            const uint32_t p = w_base[sub * kTileN];
            const esimd::simd<float, 8> xv = esimd::block_load<sycl::half, 8>(x_base + sub * 8);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              g_acc += static_cast<float>(static_cast<int>((p >> (n * 4)) & 0xFu) - 8) *
                       static_cast<float>(xv[n]);
            }
          }
          dot += g_acc * sc;
        }
        cand_scores[k] = cand_val[k] + dot;
      });

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          float best_v = -1e30f;
                          int32_t best_t = 0;
                          for (int k = 0; k < kInklingDsparkCands; ++k) {
                            const float v = cand_scores[k];
                            const int32_t t = cand_tok[k];
                            if (v > best_v || (v == best_v && t < best_t)) {
                              best_v = v;
                              best_t = t;
                            }
                          }
                          out_tok[0] = best_t;
                        });
}

sycl::event launch_inkling_sconv_res_batched(sycl::queue& q, const sycl::half* cur_in,
                                             const float* w_static, sycl::half* ring,
                                             const sycl::half* res_in, sycl::half* out, int hidden,
                                             int batch_m, int pos_imm, const int32_t* pos_dev) {
  constexpr int kTileN = 16, kLocal = 16;
  const int num_tiles = hidden / kTileN;
  const int num_wgs = (num_tiles + kLocal - 1) / kLocal;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int nt = static_cast<int>(item.get_global_id(0));
        if (nt >= num_tiles) return;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
        const int c = nt * kTileN;
        const int pos_base = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;

        esimd::simd<float, kTileN> w0, w1, w2, w3;
        load_sconv4_weights<kTileN>(w_static, hidden, c, w0, w1, w2, w3);

        esimd::simd<float, kTileN> h1 = load_ring_tap<kTileN>(ring, hidden, c, pos_base, 1);
        esimd::simd<float, kTileN> h2 = load_ring_tap<kTileN>(ring, hidden, c, pos_base, 2);
        esimd::simd<float, kTileN> h3 = load_ring_tap<kTileN>(ring, hidden, c, pos_base, 3);

        for (int t = 0; t < batch_m; ++t) {
          const int p = pos_base + t;
          const size_t tok_off = static_cast<size_t>(t) * hidden + c;
          const esimd::simd<sycl::half, kTileN> cur_h =
              esimd::block_load<sycl::half, kTileN>(cur_in + tok_off, kLoadProps);
          const esimd::simd<float, kTileN> cur = cur_h;
          esimd::block_store<sycl::half, kTileN>(ring + static_cast<size_t>(p & 15) * hidden + c,
                                                 cur_h, kStoreProps);
          esimd::simd<float, kTileN> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
          if (res_in != nullptr) {
            y += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(res_in + tok_off, kLoadProps));
          }
          esimd::block_store<sycl::half, kTileN>(out + tok_off, esimd::simd<sycl::half, kTileN>(y),
                                                 kStoreProps);
          h3 = h2;
          h2 = h1;
          h1 = cur;
        }
      });
}

}  // namespace xedeek::kernels
