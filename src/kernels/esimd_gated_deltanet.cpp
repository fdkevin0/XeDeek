#include <algorithm>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_attn_common.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

using ::xedeek::GdnReplayLayerPtrs;

namespace esimd = sycl::ext::intel::esimd;

namespace detail {

ESIMD_INLINE float stable_softplus_f32(float x) {
  return (x > 20.0f) ? x : esimd::log(1.0f + esimd::exp(x));
}

ESIMD_INLINE float sigmoid_f32(float x) { return 1.0f / (1.0f + esimd::exp(-x)); }

ESIMD_INLINE float rsqrt_newton_f32(float x) { return attn_detail::rsqrt_nr(x); }

template <int N>
ESIMD_INLINE esimd::simd<float, N> apply_gate_vec(const esimd::simd<float, N>& z,
                                                  AttnGateType gate_type) {
  if (gate_type == AttnGateType::kSwish) {
    return z / (1.0f + esimd::exp(-z));
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return 1.0f / (1.0f + esimd::exp(-z));
  }
  return esimd::simd<float, N>(1.0f);
}

// L2-normalize a 128-dim FP16 vector into two 64-wide FP32 halves (with optional scale).
ESIMD_INLINE void load_l2_norm_128_f32(const sycl::half* ptr, float eps, float scale,
                                       esimd::simd<float, 64>& v0, esimd::simd<float, 64>& v1) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  esimd::simd<sycl::half, 128> vh = esimd::block_load<sycl::half, 128>(ptr, kLoadProps);
  v0 = vh.select<64, 1>(0);
  v1 = vh.select<64, 1>(64);
  const float sq = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{}) + eps;
  const float inv = rsqrt_newton_f32(sq) * scale;
  v0 *= inv;
  v1 *= inv;
}

ESIMD_INLINE void gdn_compute_g_beta(float a_val, float b_val, float neg_exp_a, float dtb, float& g,
                                     float& beta) {
  g = esimd::exp(neg_exp_a * stable_softplus_f32(a_val + dtb));
  beta = sigmoid_f32(b_val);
}

ESIMD_INLINE void load_vec128_f32(const float* ptr, esimd::simd<float, 64>& lo,
                                  esimd::simd<float, 64>& hi) {
  lo = esimd::block_load<float, 64>(ptr, xedeek::esimd_lsc::kLoadStream64);
  hi = esimd::block_load<float, 64>(ptr + 64, xedeek::esimd_lsc::kLoadStream64);
}

ESIMD_INLINE void store_vec128_f32(float* ptr, const esimd::simd<float, 64>& lo,
                                   const esimd::simd<float, 64>& hi) {
  esimd::block_store<float, 64>(ptr, lo, xedeek::esimd_lsc::kStoreStream64);
  esimd::block_store<float, 64>(ptr + 64, hi, xedeek::esimd_lsc::kStoreStream64);
}

ESIMD_INLINE void load_slm_vec128(uint32_t off, esimd::simd<float, 64>& lo,
                                  esimd::simd<float, 64>& hi) {
  lo = esimd::slm_block_load<float, 64>(off);
  hi = esimd::slm_block_load<float, 64>(off + 256u);
}

ESIMD_INLINE void store_slm_vec128(uint32_t off, const esimd::simd<float, 64>& lo,
                                   const esimd::simd<float, 64>& hi) {
  esimd::slm_block_store<float, 64>(off, lo);
  esimd::slm_block_store<float, 64>(off + 256u, hi);
}

ESIMD_INLINE void load_l2_norm_128_to_slm(const sycl::half* ptr, float eps, float scale,
                                          uint32_t slm_off) {
  esimd::simd<float, 64> v0, v1;
  load_l2_norm_128_f32(ptr, eps, scale, v0, v1);
  store_slm_vec128(slm_off, v0, v1);
}

ESIMD_INLINE void gdn_state_row_update(esimd::simd<float, 64>& s0, esimd::simd<float, 64>& s1,
                                       const esimd::simd<float, 64>& k0,
                                       const esimd::simd<float, 64>& k1, float g, float beta,
                                       float v_val) {
  using sycl::ext::intel::experimental::esimd::fma;
  const esimd::simd<float, 64> decay = g;
  const esimd::simd<float, 64> zero = 0.0f;
  // Match the hoisted M=1 decay. Explicit FMA fixes where K*g rounds in verify and replay.
  const auto kg0 = fma(k0, decay, zero);
  const auto kg1 = fma(k1, decay, zero);
  const float kv_mem = esimd::reduce<float>(fma(s1, kg1, s0 * kg0), std::plus<>{});
  s0 *= g;
  s1 *= g;
  const float delta = (v_val - kv_mem) * beta;
  s0 += delta * k0;
  s1 += delta * k1;
}

ESIMD_INLINE float gdn_state_row_step_store(esimd::simd<float, 64>& s0, esimd::simd<float, 64>& s1,
                                            const esimd::simd<float, 64>& k0,
                                            const esimd::simd<float, 64>& k1,
                                            const esimd::simd<float, 64>& q0,
                                            const esimd::simd<float, 64>& q1, float g, float beta,
                                            float v_val, float* dst_row) {
  gdn_state_row_update(s0, s1, k0, k1, g, beta, v_val);
  store_vec128_f32(dst_row, s0, s1);
  return esimd::reduce<float>(s0 * q0 + s1 * q1, std::plus<>{});
}

template <int kThreads>
ESIMD_INLINE float slm_rmsnorm_inv128(uint32_t slm_off, float eps) {
  return attn_detail::slm_reduce_inv_rms<kThreads, true>(slm_off, 1.0f / 128.0f, eps);
}

template <int kN, AttnGateType kGateType, bool kHasGate, typename LoadProps, typename StoreProps>
ESIMD_INLINE void gdn_norm_gate_store(const esimd::simd<float, kN>& o_loc, float inv_rms,
                                      const esimd::simd<float, kN>& nw, const sycl::half* z_ptr,
                                      sycl::half* out_ptr, LoadProps lp, StoreProps sp) {
  esimd::simd<float, kN> y = (o_loc * inv_rms) * nw;
  if constexpr (kHasGate) {
    const esimd::simd<float, kN> zv = esimd::block_load<sycl::half, kN>(z_ptr, lp);
    y *= apply_gate_vec(zv, kGateType);
  }
  esimd::block_store<sycl::half, kN>(out_ptr, esimd::simd<sycl::half, kN>(y), sp);
}

ESIMD_INLINE void load_conv4_w_and_ring(const float* conv_w, const sycl::half* conv_state,
                                        size_t c_stride, size_t c_off, int pos0,
                                        esimd::simd<float, 64>& w0, esimd::simd<float, 64>& w1,
                                        esimd::simd<float, 64>& w2, esimd::simd<float, 64>& w3,
                                        esimd::simd<sycl::half, 64>& s0,
                                        esimd::simd<sycl::half, 64>& s1,
                                        esimd::simd<sycl::half, 64>& s2) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  w0 = esimd::block_load<float, 64>(conv_w + 0u * c_stride + c_off, kLoadProps);
  w1 = esimd::block_load<float, 64>(conv_w + 1u * c_stride + c_off, kLoadProps);
  w2 = esimd::block_load<float, 64>(conv_w + 2u * c_stride + c_off, kLoadProps);
  w3 = esimd::block_load<float, 64>(conv_w + 3u * c_stride + c_off, kLoadProps);
  s0 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 3) & 3) * c_stride + c_off, kLoadProps);
  s1 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 2) & 3) * c_stride + c_off, kLoadProps);
  s2 = esimd::block_load<sycl::half, 64>(
      conv_state + static_cast<size_t>((pos0 - 1) & 3) * c_stride + c_off, kLoadProps);
}

// Shared causal depthwise conv1d (k=4) + SiLU + 4-slot ring state update for 64 channels.
// kFixedM == 0 uses runtime `m`; kFixedM in 1..4 unrolls the token loop and writes every slot.
template <bool kHasBias, int kFixedM>
ESIMD_INLINE void gdn_conv1d_silu_chunk(int cid, int m, int channels, int pos0,
                                        const sycl::half* qkv_in, const float* conv_w,
                                        const float* conv_bias, sycl::half* conv_state,
                                        sycl::half* qkv_out) {
  const size_t c_off = static_cast<size_t>(cid) * 64u;
  const size_t c_stride = static_cast<size_t>(channels);
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

  esimd::simd<float, 64> w0, w1, w2, w3;
  esimd::simd<sycl::half, 64> s0, s1, s2;
  load_conv4_w_and_ring(conv_w, conv_state, c_stride, c_off, pos0, w0, w1, w2, w3, s0, s1, s2);
  [[maybe_unused]] esimd::simd<float, 64> bf = 0.0f;
  if constexpr (kHasBias) {
    bf = esimd::block_load<float, 64>(conv_bias + c_off, kLoadProps);
  }

  const int n_tok = (kFixedM > 0) ? kFixedM : m;
  for (int tok = 0; tok < n_tok; ++tok) {
    const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
        qkv_in + static_cast<size_t>(tok) * c_stride + c_off, kLoadProps);
    if (kFixedM > 0 || tok >= m - 4) {
      const int slot_cur = (pos0 + tok) & 3;
      esimd::block_store<sycl::half, 64>(
          conv_state + static_cast<size_t>(slot_cur) * c_stride + c_off, xh, kStoreProps);
    }
    esimd::simd<float, 64> acc = w0 * esimd::simd<float, 64>(s0) + w1 * esimd::simd<float, 64>(s1) +
                                 w2 * esimd::simd<float, 64>(s2) + w3 * esimd::simd<float, 64>(xh);
    if constexpr (kHasBias) acc += bf;
    const esimd::simd<float, 64> y = acc / (1.0f + esimd::exp(-acc));
    esimd::block_store<sycl::half, 64>(qkv_out + static_cast<size_t>(tok) * c_stride + c_off,
                                       esimd::simd<sycl::half, 64>(y), kStoreProps);
    s0 = s1;
    s1 = s2;
    s2 = xh;
  }
}

template <bool kHasBias>
inline sycl::event launch_gdn_conv1d_silu_impl(sycl::queue& q, const sycl::half* qkv_in,
                                               const float* conv_w, const float* conv_bias,
                                               sycl::half* conv_state, sycl::half* qkv_out, int m,
                                               int channels, int ring_pos_imm,
                                               const int32_t* ring_pos_dev) {
  const int num_chunks = channels / 64;
  constexpr size_t kLocal = 16u;
  const size_t global = ((static_cast<size_t>(num_chunks) + kLocal - 1u) / kLocal) * kLocal;

#define GDN_LAUNCH_CONV1D_SILU(HAS_BIAS, BIAS_ARG, ...)                                      \
  return q.parallel_for(                                                                     \
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),                     \
      [__VA_ARGS__](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                               \
        const int cid = static_cast<int>(item.get_global_linear_id());                       \
        if (cid >= num_chunks) return;                                                       \
        const int pos0 = (ring_pos_dev != nullptr) ? ring_pos_dev[0] : ring_pos_imm;         \
        gdn_conv1d_silu_chunk<HAS_BIAS, 0>(cid, m, channels, pos0, qkv_in, conv_w, BIAS_ARG, \
                                           conv_state, qkv_out);                             \
      })

  if constexpr (kHasBias) {
    GDN_LAUNCH_CONV1D_SILU(true, conv_bias, num_chunks, channels, ring_pos_dev, ring_pos_imm,
                           conv_w, conv_bias, conv_state, m, qkv_in, qkv_out);
  } else {
    GDN_LAUNCH_CONV1D_SILU(false, nullptr, num_chunks, channels, ring_pos_dev, ring_pos_imm, conv_w,
                           conv_state, m, qkv_in, qkv_out);
  }
#undef GDN_LAUNCH_CONV1D_SILU
}

// Heterogeneous WG-fused GDN a/b FP16 projection + causal depthwise conv1d + SiLU
// for M_TILE in {1..4}. wg < num_v_heads computes ab_proj; wg >= num_v_heads
// computes conv1d_silu. Zero cross-WG sync, <=512B SLM, 0 B GRF spill.
template <int M_TILE>
ESIMD_INLINE void gdn_ab_proj_wg(int wg, int tid, int num_v_heads, int hidden, const sycl::half* x,
                                 const sycl::half* wa, const sycl::half* wb, sycl::half* out_a,
                                 sycl::half* out_b) {
  constexpr int kLocal = 16;
  constexpr auto kAbActProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kAbWeightProps = xedeek::esimd_lsc::kLoadStream32;

  const size_t h_sz = static_cast<size_t>(hidden);
  const size_t row_off = static_cast<size_t>(wg) * h_sz;
  const sycl::half* wa_row = wa + row_off;
  const sycl::half* wb_row = wb + row_off;

  esimd::simd<float, 32> acc_a[M_TILE];
  esimd::simd<float, 32> acc_b[M_TILE];
#pragma unroll
  for (int t = 0; t < M_TILE; ++t) {
    acc_a[t] = 0.0f;
    acc_b[t] = 0.0f;
  }

  for (int c = tid * 32; c < hidden; c += kLocal * 32) {
    const esimd::simd<float, 32> av = esimd::block_load<sycl::half, 32>(wa_row + c, kAbWeightProps);
    const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(wb_row + c, kAbWeightProps);
#pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
      const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
          x + static_cast<size_t>(t) * h_sz + static_cast<size_t>(c), kAbActProps);
      acc_a[t] += xv * av;
      acc_b[t] += xv * bv;
    }
  }

#pragma unroll
  for (int t = 0; t < M_TILE; ++t) {
    esimd::slm_scalar_store<float>(static_cast<uint32_t>(t * kLocal + tid) * 4u,
                                   esimd::reduce<float>(acc_a[t], std::plus<>{}));
    esimd::slm_scalar_store<float>(static_cast<uint32_t>((M_TILE + t) * kLocal + tid) * 4u,
                                   esimd::reduce<float>(acc_b[t], std::plus<>{}));
  }
  esimd::barrier();

  if (tid < M_TILE) {
    const esimd::simd<float, kLocal> va =
        esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>(tid * kLocal) * 4u);
    const esimd::simd<float, kLocal> vb =
        esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>((M_TILE + tid) * kLocal) * 4u);
    const size_t out_idx =
        static_cast<size_t>(tid) * static_cast<size_t>(num_v_heads) + static_cast<size_t>(wg);
    out_a[out_idx] = static_cast<sycl::half>(esimd::reduce<float>(va, std::plus<>{}));
    out_b[out_idx] = static_cast<sycl::half>(esimd::reduce<float>(vb, std::plus<>{}));
  }
}

template <int M_TILE, bool kHasBias>
inline sycl::event launch_gdn_ab_conv1d_silu_fused_impl(
    sycl::queue& q, const sycl::half* x, const sycl::half* wa, const sycl::half* wb,
    sycl::half* out_a, sycl::half* out_b, int num_v_heads, int hidden, const sycl::half* qkv_in,
    const float* conv_w, const float* conv_bias, sycl::half* conv_state, sycl::half* qkv_out,
    int channels, int ring_pos_imm, const int32_t* ring_pos_dev) {
  static_assert(M_TILE >= 1 && M_TILE <= 4, "M_TILE must be in 1..4");
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * M_TILE * kLocal) * sizeof(float);
  const int num_chunks = channels / 64;
  const int conv_wgs = (num_chunks + kLocal - 1) / kLocal;
  const int total_wgs = num_v_heads + conv_wgs;
  const ::xedeek::GdnAbConv1dSiluParams p{
      x,          wa,         wb,           out_a,
      out_b,      qkv_in,     conv_w,       kHasBias ? conv_bias : nullptr,
      conv_state, qkv_out,    ring_pos_dev, num_v_heads,
      hidden,     num_chunks, channels,     ring_pos_imm,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        if (wg < p.num_v_heads) {
          gdn_ab_proj_wg<M_TILE>(
              wg, tid, p.num_v_heads, p.hidden, static_cast<const sycl::half*>(p.x),
              static_cast<const sycl::half*>(p.wa), static_cast<const sycl::half*>(p.wb),
              static_cast<sycl::half*>(p.out_a), static_cast<sycl::half*>(p.out_b));
        } else {
          const int cid = (wg - p.num_v_heads) * kLocal + tid;
          if (cid >= p.num_chunks) return;
          const int pos0 = (p.ring_pos_dev != nullptr) ? p.ring_pos_dev[0] : p.ring_pos_imm;
          gdn_conv1d_silu_chunk<kHasBias, M_TILE>(
              cid, M_TILE, p.channels, pos0, static_cast<const sycl::half*>(p.qkv_in), p.conv_w,
              kHasBias ? p.conv_bias : nullptr, static_cast<sycl::half*>(p.conv_state),
              static_cast<sycl::half*>(p.qkv_out));
        }
      });
}

// M=1 reduces adjacent groups of eight rows. Keep this reduction tree when
// 32 threads share the same 128-row head during verification.
constexpr int kNormThreads = 16;
constexpr uint32_t kNormStride = kNormThreads * sizeof(float);
ESIMD_INLINE void gdn_norm_partials(int lid, int m, uint32_t out_off, uint32_t sq_off) {
  esimd::barrier();
  for (int i = lid; i < m * kNormThreads; i += 32) {
    const auto row = esimd::slm_block_load<float, 8>(out_off + static_cast<uint32_t>(i) * 32u);
    esimd::slm_scalar_store<float>(sq_off + static_cast<uint32_t>(i) * 4u,
                                   esimd::reduce<float>(row * row, std::plus<>{}));
  }
  esimd::barrier();
}

// Fast M=1 decode path: Q and K live in registers (32 GRFs), S streams 1 row (16 GRFs)
// at a time -> ~60 GRFs total, 0 spills, single VRAM read+write pass over S.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_m1(sycl::queue& q, const sycl::half* qkv_conv,
                                           const sycl::half* z, const sycl::half* a,
                                           const sycl::half* b, const float* a_log,
                                           const float* dt_bias, const float* norm_w,
                                           float* rec_state, sycl::half* out, int num_k_heads,
                                           int num_v_heads, float eps, float q_scale) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kThreads = kNormThreads;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8
  constexpr uint32_t kSlmBytes = kThreads * sizeof(float);

  const int kv_ratio = num_v_heads / num_k_heads;
  const uint64_t q_dim = static_cast<uint64_t>(num_k_heads) * kHeadDim;
  const uint64_t v_dim = static_cast<uint64_t>(num_v_heads) * kHeadDim;
  const ::xedeek::GdnRecurrentBatchedParams p{
      qkv_conv,
      kHasGate ? z : nullptr,
      a,
      b,
      a_log,
      dt_bias,
      norm_w,
      rec_state,
      rec_state,
      out,
      q_dim,
      v_dim,
      2u * q_dim + v_dim,
      kv_ratio,
      1,
      num_v_heads,
      eps,
      q_scale,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / p.kv_ratio;

        const sycl::half* qkv_p = static_cast<const sycl::half*>(p.qkv_conv);
        const sycl::half* a_p = static_cast<const sycl::half*>(p.a);
        const sycl::half* b_p = static_cast<const sycl::half*>(p.b);
        const sycl::half* q_ptr = qkv_p + static_cast<size_t>(kh) * kHeadDim;
        const sycl::half* k_ptr = qkv_p + p.q_dim + static_cast<size_t>(kh) * kHeadDim;
        esimd::simd<float, kHalfDim> q0, q1, k0, k1;
        load_l2_norm_128_f32(q_ptr, p.eps, p.q_scale, q0, q1);
        load_l2_norm_128_f32(k_ptr, p.eps, 1.0f, k0, k1);

        float g = 0.0f, beta = 0.0f;
        gdn_compute_g_beta(static_cast<float>(a_p[vh]), static_cast<float>(b_p[vh]),
                           -esimd::exp(p.a_log[vh]), p.dt_bias[vh], g, beta);

        const int row0 = lid * kRowsPerThr;
        const esimd::simd<float, kRowsPerThr> v_loc = esimd::block_load<sycl::half, kRowsPerThr>(
            qkv_p + 2u * p.q_dim + static_cast<size_t>(vh) * kHeadDim + row0);

        float* s_base = p.rec_dst + static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        esimd::simd<float, kRowsPerThr> o_loc = 0.0f;

        for (int r = 0; r < kRowsPerThr; ++r) {
          float* s_row = s_base + static_cast<size_t>(row0 + r) * kHeadDim;
          esimd::simd<float, kHalfDim> s0, s1;
          load_vec128_f32(s_row, s0, s1);
          o_loc[r] = gdn_state_row_step_store(s0, s1, k0, k1, q0, q1, g, beta,
                                              static_cast<float>(v_loc[r]), s_row);
        }

        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u,
                                       esimd::reduce<float>(o_loc * o_loc, std::plus<>{}));
        esimd::barrier();

        const float inv_rms = slm_rmsnorm_inv128<kThreads>(0u, p.eps);
        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(p.norm_w + row0);
        const size_t out_off = static_cast<size_t>(vh) * kHeadDim + row0;
        const sycl::half* z_p = nullptr;
        if constexpr (kHasGate) z_p = static_cast<const sycl::half*>(p.z) + out_off;
        gdn_norm_gate_store<kRowsPerThr, kGateType, kHasGate>(
            o_loc, inv_rms, nw, z_p, static_cast<sycl::half*>(p.out) + out_off, esimd::properties{},
            esimd::properties{});
      });
}

// Fast M=2 zero-copy ping-pong decode/verify path:
//   Reads S_0 once from rec_cur, computes tok=0 -> stores S_1 in-place to rec_cur,
//   computes tok=1 in registers -> stores S_2 to rec_spec. 0-ULP identical to 2x M=1,
//   single VRAM read + 2 writes (195 MiB total for 30L), 0 B GRF spill.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_m2_pingpong(sycl::queue& q, const sycl::half* qkv_conv,
                                                    const sycl::half* z, const sycl::half* a,
                                                    const sycl::half* b, const float* a_log,
                                                    const float* dt_bias, const float* norm_w,
                                                    float* rec_cur, float* rec_spec,
                                                    sycl::half* out, int num_k_heads,
                                                    int num_v_heads, float eps, float q_scale) {
  static constexpr int kHeadDim = 128;
  static constexpr int kHalfDim = 64;
  static constexpr int kThreads = 32;
  static constexpr int kRowsPerThr = kHeadDim / kThreads;  // 4
  static constexpr uint32_t kRowBytes = kHeadDim * sizeof(float);
  static constexpr uint32_t kSqSlmOff = 2u * kRowBytes;
  static constexpr uint32_t kSlmBytes = kSqSlmOff + 2u * kNormStride;

  const int kv_ratio = num_v_heads / num_k_heads;
  const uint64_t q_dim = static_cast<uint64_t>(num_k_heads) * kHeadDim;
  const uint64_t v_dim = static_cast<uint64_t>(num_v_heads) * kHeadDim;
  const ::xedeek::GdnRecurrentBatchedParams p{
      qkv_conv,
      kHasGate ? z : nullptr,
      a,
      b,
      a_log,
      dt_bias,
      norm_w,
      rec_cur,
      rec_spec,
      out,
      q_dim,
      v_dim,
      2u * q_dim + v_dim,
      kv_ratio,
      2,
      num_v_heads,
      eps,
      q_scale,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / p.kv_ratio;

        // kRowsPerThr = 4 halfs = 8 B; odd threads are 8 B (not 16 B OWORD) aligned.
        constexpr auto kRowLoadProps = xedeek::esimd_lsc::kAlign8;
        constexpr auto kRowStoreProps = xedeek::esimd_lsc::kStoreStream8;

        const sycl::half* qkv0 = static_cast<const sycl::half*>(p.qkv_conv);
        const sycl::half* qkv1 = qkv0 + p.qkv_stride;
        const size_t kh_off = static_cast<size_t>(kh) * kHeadDim;
        const sycl::half* k0_ptr = qkv0 + p.q_dim + kh_off;

        esimd::simd<float, kHalfDim> q0_t0, q1_t0, k0_t0, k1_t0;
        esimd::simd<float, kHalfDim> q0_t1, q1_t1, k0_t1, k1_t1;
        load_l2_norm_128_f32(qkv0 + kh_off, p.eps, p.q_scale, q0_t0, q1_t0);
        load_l2_norm_128_f32(k0_ptr, p.eps, 1.0f, k0_t0, k1_t0);
        load_l2_norm_128_f32(qkv1 + kh_off, p.eps, p.q_scale, q0_t1, q1_t1);
        load_l2_norm_128_f32(qkv1 + p.q_dim + kh_off, p.eps, 1.0f, k0_t1, k1_t1);

        const sycl::half* a_p = static_cast<const sycl::half*>(p.a);
        const sycl::half* b_p = static_cast<const sycl::half*>(p.b);
        const float neg_exp_a = -esimd::exp(p.a_log[vh]);
        const float dtb = p.dt_bias[vh];
        float g0 = 0.0f, beta0 = 0.0f, g1 = 0.0f, beta1 = 0.0f;
        gdn_compute_g_beta(static_cast<float>(a_p[vh]), static_cast<float>(b_p[vh]), neg_exp_a, dtb,
                           g0, beta0);
        gdn_compute_g_beta(static_cast<float>(a_p[p.num_v_heads + vh]),
                           static_cast<float>(b_p[p.num_v_heads + vh]), neg_exp_a, dtb, g1, beta1);

        const int row0 = lid * kRowsPerThr;
        const size_t v_row_off = 2u * p.q_dim + static_cast<size_t>(vh) * kHeadDim + row0;
        const esimd::simd<float, kRowsPerThr> v_loc0 =
            esimd::block_load<sycl::half, kRowsPerThr>(qkv0 + v_row_off, kRowLoadProps);
        const esimd::simd<float, kRowsPerThr> v_loc1 =
            esimd::block_load<sycl::half, kRowsPerThr>(qkv1 + v_row_off, kRowLoadProps);

        const size_t head_s_off = static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        float* s_cur_base = const_cast<float*>(p.rec_src) + head_s_off;
        float* s_spec_base = p.rec_dst + head_s_off;
        esimd::simd<float, kRowsPerThr> o_loc0 = 0.0f;
        esimd::simd<float, kRowsPerThr> o_loc1 = 0.0f;

        for (int r = 0; r < kRowsPerThr; ++r) {
          const size_t row_off = static_cast<size_t>(row0 + r) * kHeadDim;
          float* s_cur_row = s_cur_base + row_off;
          float* s_spec_row = s_spec_base + row_off;
          esimd::simd<float, kHalfDim> s0, s1;
          load_vec128_f32(s_cur_row, s0, s1);
          o_loc0[r] = gdn_state_row_step_store(s0, s1, k0_t0, k1_t0, q0_t0, q1_t0, g0, beta0,
                                               static_cast<float>(v_loc0[r]), s_cur_row);
          o_loc1[r] = gdn_state_row_step_store(s0, s1, k0_t1, k1_t1, q0_t1, q1_t1, g1, beta1,
                                               static_cast<float>(v_loc1[r]), s_spec_row);
        }

        esimd::slm_block_store<float, kRowsPerThr>(static_cast<uint32_t>(row0) * 4u, o_loc0);
        esimd::slm_block_store<float, kRowsPerThr>(kRowBytes + static_cast<uint32_t>(row0) * 4u,
                                                   o_loc1);
        gdn_norm_partials(lid, 2, 0u, kSqSlmOff);
        const float inv_rms0 = slm_rmsnorm_inv128<kNormThreads>(kSqSlmOff, p.eps);
        const float inv_rms1 = slm_rmsnorm_inv128<kNormThreads>(kSqSlmOff + kNormStride, p.eps);
        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(p.norm_w + row0);
        const size_t out_row_off = static_cast<size_t>(vh) * kHeadDim + row0;
        const size_t out_row1_off = p.v_dim + out_row_off;
        const sycl::half* z0_p = nullptr;
        const sycl::half* z1_p = nullptr;
        if constexpr (kHasGate) {
          const sycl::half* z_base = static_cast<const sycl::half*>(p.z);
          z0_p = z_base + out_row_off;
          z1_p = z_base + out_row1_off;
        }
        sycl::half* out_base = static_cast<sycl::half*>(p.out);
        gdn_norm_gate_store<kRowsPerThr, kGateType, kHasGate>(
            o_loc0, inv_rms0, nw, z0_p, out_base + out_row_off, kRowLoadProps, kRowStoreProps);
        gdn_norm_gate_store<kRowsPerThr, kGateType, kHasGate>(
            o_loc1, inv_rms1, nw, z1_p, out_base + out_row1_off, kRowLoadProps, kRowStoreProps);
      });
}

// Shared batched M=2..8 body used by both in-place (`rec_src == rec_dst`) and
// out-of-place ping-pong (`rec_cur -> rec_spec`) verify paths.
template <AttnGateType kGateType, bool kHasGate>
ESIMD_INLINE void gdn_recurrent_batched_body(
    int vh, int lid, int kv_ratio, int m, size_t q_dim, size_t v_dim, size_t qkv_stride,
    int num_v_heads, float eps, float q_scale, const sycl::half* qkv_conv, const sycl::half* z,
    const sycl::half* a, const sycl::half* b, const float* a_log, const float* dt_bias,
    const float* norm_w, const float* rec_src, float* rec_dst, sycl::half* out) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMaxM = 8;
  constexpr int kThreads = 32;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 4

  // kRowsPerThr = 4 halfs = 8 B; odd threads are 8 B (not 16 B OWORD) aligned.
  constexpr auto kRowLoadProps = xedeek::esimd_lsc::kAlign8;
  constexpr auto kRowStoreProps = xedeek::esimd_lsc::kStoreStream8;

  constexpr uint32_t kQSlmOff = 0u;
  constexpr uint32_t kKSlmOff = kQSlmOff + kMaxM * kHeadDim * sizeof(float);  // 4096
  constexpr uint32_t kOSlmOff = kKSlmOff + kMaxM * kHeadDim * sizeof(float);  // 8192
  constexpr uint32_t kGSlmOff = kOSlmOff + kMaxM * kHeadDim * sizeof(float);  // 12288
  constexpr uint32_t kBSlmOff = kGSlmOff + kMaxM * sizeof(float);             // 12320
  constexpr uint32_t kSqSlmOff = kBSlmOff + kMaxM * sizeof(float);            // 12352
  constexpr uint32_t kTotalSlmBytes = kSqSlmOff + kMaxM * kNormStride;

  esimd::slm_init<kTotalSlmBytes>();
  const int kh = vh / kv_ratio;

  // Stage 1: Threads 0..m-1 normalize Q[tok] and K[tok] into SLM, compute g/beta.
  if (lid < m) {
    const sycl::half* row_qkv = qkv_conv + static_cast<size_t>(lid) * qkv_stride;
    const uint32_t t_off = static_cast<uint32_t>(lid) * 512u;
    load_l2_norm_128_to_slm(row_qkv + static_cast<size_t>(kh) * kHeadDim, eps, q_scale,
                            kQSlmOff + t_off);
    load_l2_norm_128_to_slm(row_qkv + q_dim + static_cast<size_t>(kh) * kHeadDim, eps, 1.0f,
                            kKSlmOff + t_off);

    float g = 0.0f, beta = 0.0f;
    gdn_compute_g_beta(static_cast<float>(a[static_cast<size_t>(lid) * num_v_heads + vh]),
                       static_cast<float>(b[static_cast<size_t>(lid) * num_v_heads + vh]),
                       -esimd::exp(a_log[vh]), dt_bias[vh], g, beta);
    esimd::slm_scalar_store<float>(kGSlmOff + static_cast<uint32_t>(lid) * 4u, g);
    esimd::slm_scalar_store<float>(kBSlmOff + static_cast<uint32_t>(lid) * 4u, beta);
  }
  esimd::barrier();

  const esimd::simd<float, kMaxM> g_vec = esimd::slm_block_load<float, kMaxM>(kGSlmOff);
  const esimd::simd<float, kMaxM> b_vec = esimd::slm_block_load<float, kMaxM>(kBSlmOff);

  // Stage 2: Single VRAM read+write pass over S[vh, row_v, 0..127] across all M tokens.
  const int row0 = lid * kRowsPerThr;
  const size_t head_off = static_cast<size_t>(vh) * kHeadDim * kHeadDim;
  const float* s_src_base = rec_src + head_off;
  float* s_dst_base = rec_dst + head_off;

  for (int r = 0; r < kRowsPerThr; ++r) {
    const int rv = row0 + r;
    const size_t row_off = static_cast<size_t>(rv) * kHeadDim;
    esimd::simd<float, kHalfDim> s0, s1;
    load_vec128_f32(s_src_base + row_off, s0, s1);

    for (int tok = 0; tok < m; ++tok) {
      const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;
      esimd::simd<float, kHalfDim> k0, k1, q0, q1;
      load_slm_vec128(kKSlmOff + t_off, k0, k1);
      const float v_val =
          static_cast<float>(qkv_conv[static_cast<size_t>(tok) * qkv_stride + 2u * q_dim +
                                      static_cast<size_t>(vh) * kHeadDim + rv]);
      gdn_state_row_update(s0, s1, k0, k1, static_cast<float>(g_vec[tok]),
                           static_cast<float>(b_vec[tok]), v_val);

      load_slm_vec128(kQSlmOff + t_off, q0, q1);
      const float o_val = esimd::reduce<float>(s0 * q0 + s1 * q1, std::plus<>{});
      esimd::slm_scalar_store<float>(kOSlmOff + t_off + static_cast<uint32_t>(rv) * 4u, o_val);
    }
    store_vec128_f32(s_dst_base + row_off, s0, s1);
  }

  gdn_norm_partials(lid, m, kOSlmOff, kSqSlmOff);
  const esimd::simd<float, kRowsPerThr> nw = esimd::block_load<float, kRowsPerThr>(norm_w + row0);
  for (int tok = 0; tok < m; ++tok) {
    const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;
    const esimd::simd<float, kRowsPerThr> o_loc = esimd::slm_block_load<float, kRowsPerThr>(
        kOSlmOff + t_off + static_cast<uint32_t>(row0) * 4u);
    const float inv_rms =
        slm_rmsnorm_inv128<kNormThreads>(kSqSlmOff + static_cast<uint32_t>(tok) * kNormStride, eps);
    const size_t out_off = static_cast<size_t>(tok) * v_dim + static_cast<size_t>(vh) * kHeadDim +
                           static_cast<size_t>(row0);
    const sycl::half* z_ptr = kHasGate ? (z + out_off) : nullptr;
    gdn_norm_gate_store<kRowsPerThr, kGateType, kHasGate>(o_loc, inv_rms, nw, z_ptr, out + out_off,
                                                          kRowLoadProps, kRowStoreProps);
  }
}

template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_batched(sycl::queue& q, const sycl::half* qkv_conv,
                                                const sycl::half* z, const sycl::half* a,
                                                const sycl::half* b, const float* a_log,
                                                const float* dt_bias, const float* norm_w,
                                                float* rec_state, sycl::half* out, int m,
                                                int num_k_heads, int num_v_heads, float eps,
                                                float q_scale) {
  constexpr int kHeadDim = 128, kThreads = 32;
  const int kv_ratio = num_v_heads / num_k_heads;
  const uint64_t q_dim = static_cast<uint64_t>(num_k_heads) * kHeadDim;
  const uint64_t v_dim = static_cast<uint64_t>(num_v_heads) * kHeadDim;
  const uint64_t qkv_stride = 2u * q_dim + v_dim;
  const ::xedeek::GdnRecurrentBatchedParams p{
      qkv_conv,   kHasGate ? z : nullptr,
      a,          b,
      a_log,      dt_bias,
      norm_w,     rec_state,
      rec_state,  out,
      q_dim,      v_dim,
      qkv_stride, kv_ratio,
      m,          num_v_heads,
      eps,        q_scale,
      0u,
  };
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        gdn_recurrent_batched_body<kGateType, kHasGate>(
            static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(1)), p.kv_ratio,
            p.m, p.q_dim, p.v_dim, p.qkv_stride, p.num_v_heads, p.eps, p.q_scale,
            static_cast<const sycl::half*>(p.qkv_conv),
            kHasGate ? static_cast<const sycl::half*>(p.z) : nullptr,
            static_cast<const sycl::half*>(p.a), static_cast<const sycl::half*>(p.b), p.a_log,
            p.dt_bias, p.norm_w, p.rec_src, p.rec_dst, static_cast<sycl::half*>(p.out));
      });
}

template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_batched_pingpong(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    const float* rec_cur, float* rec_spec, sycl::half* out, int m, int num_k_heads, int num_v_heads,
    float eps, float q_scale) {
  constexpr int kHeadDim = 128, kThreads = 32;
  const int kv_ratio = num_v_heads / num_k_heads;
  const uint64_t q_dim = static_cast<uint64_t>(num_k_heads) * kHeadDim;
  const uint64_t v_dim = static_cast<uint64_t>(num_v_heads) * kHeadDim;
  const uint64_t qkv_stride = 2u * q_dim + v_dim;
  const ::xedeek::GdnRecurrentBatchedParams p{
      qkv_conv,   kHasGate ? z : nullptr,
      a,          b,
      a_log,      dt_bias,
      norm_w,     rec_cur,
      rec_spec,   out,
      q_dim,      v_dim,
      qkv_stride, kv_ratio,
      m,          num_v_heads,
      eps,        q_scale,
      0u,
  };
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        gdn_recurrent_batched_body<kGateType, kHasGate>(
            static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(1)), p.kv_ratio,
            p.m, p.q_dim, p.v_dim, p.qkv_stride, p.num_v_heads, p.eps, p.q_scale,
            static_cast<const sycl::half*>(p.qkv_conv),
            kHasGate ? static_cast<const sycl::half*>(p.z) : nullptr,
            static_cast<const sycl::half*>(p.a), static_cast<const sycl::half*>(p.b), p.a_log,
            p.dt_bias, p.norm_w, p.rec_src, p.rec_dst, static_cast<sycl::half*>(p.out));
      });
}

// 16-Token WY-Form Chunked GDN Prefill (0-spill 96-WG FP32 SIMD64 + 19.6 KiB SLM):
//   Stage A: 2 WGs per V-head (96 WGs = 3.0 WGs/Xe-core on A770), 32 threads/WG.
//   Stage B: fused per-V-head RMSNorm(O, norm_w, eps) * gate(z) in-place.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_chunked_prefill_impl(sycl::queue& q, const sycl::half* qkv_conv,
                                                   const sycl::half* z, const sycl::half* a,
                                                   const sycl::half* b, const float* a_log,
                                                   const float* dt_bias, const float* norm_w,
                                                   float* rec_state, sycl::half* out, int m,
                                                   int num_k_heads, int num_v_heads, float eps,
                                                   float q_scale) {
  static constexpr int kHeadDim = 128;
  static constexpr int kHalfDim = 64;
  static constexpr int kChunk = 16;
  static constexpr int kThreads = 32;
  static constexpr int kVStripes = 2;  // 2 WGs per V-head (96 WGs = 3 WGs/Xe-core)
  static constexpr int kRowsPerWg = kHeadDim / kVStripes;    // 64
  static constexpr int kRowsPerThr = kRowsPerWg / kThreads;  // 2

  static constexpr uint32_t kKRawOff = 0u;
  static constexpr uint32_t kQRawOff = 8192u;
  static constexpr uint32_t kASlmOff = 16384u;
  static constexpr uint32_t kTSlmOff = 17408u;
  static constexpr uint32_t kPSlmOff = 18432u;
  static constexpr uint32_t kGammaOff = 19456u;
  static constexpr uint32_t kBetaOff = 19520u;
  static constexpr uint32_t kTotalSlmBytes = 19584u;

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t qkv_stride = 2u * q_dim + v_dim;
  const size_t total_heads = static_cast<size_t>(m) * static_cast<size_t>(num_v_heads);
  const ::xedeek::GdnChunkedPrefillParams p{
      qkv_conv,    kHasGate ? z : nullptr,
      a,           b,
      a_log,       dt_bias,
      norm_w,      rec_state,
      out,         q_dim,
      v_dim,       qkv_stride,
      total_heads, kv_ratio,
      m,           num_v_heads,
      eps,         q_scale,
      0u,
  };

  // Stage A: WY-form 16-token chunked scan (96 WGs x 32 threads, 32 GRFs for S).
  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads * kVStripes), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int vh = wg / kVStripes;
        const int stripe = wg % kVStripes;
        const int kh = vh / p.kv_ratio;
        const int rv0 = stripe * kRowsPerWg + lid * kRowsPerThr;
        const sycl::half* qkv_conv_p = static_cast<const sycl::half*>(p.qkv_conv);
        const sycl::half* a_p = static_cast<const sycl::half*>(p.a);
        const sycl::half* b_p = static_cast<const sycl::half*>(p.b);
        sycl::half* out_p = static_cast<sycl::half*>(p.out);

        const float exp_a_log = esimd::exp(p.a_log[vh]);
        const float dt_bias_v = p.dt_bias[vh];

        float* s_base = p.rec_state + static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        esimd::simd<float, kHalfDim> s0_lo, s0_hi, s1_lo, s1_hi;
        load_vec128_f32(s_base + static_cast<size_t>(rv0 + 0) * kHeadDim, s0_lo, s0_hi);
        load_vec128_f32(s_base + static_cast<size_t>(rv0 + 1) * kHeadDim, s1_lo, s1_hi);

        for (int tok_base = 0; tok_base < p.m; tok_base += kChunk) {
          const int c_len = ((p.m - tok_base) < kChunk) ? (p.m - tok_base) : kChunk;

          // Phase 1: Threads 0..15 normalize K[t] + gamma/beta; Threads 16..31 normalize Q[t].
          if (lid < kChunk) {
            const int t = lid;
            const uint32_t row_byte = static_cast<uint32_t>(t) * 512u;
            if (t < c_len) {
              const sycl::half* row_qkv =
                  qkv_conv_p + static_cast<size_t>(tok_base + t) * p.qkv_stride;
              load_l2_norm_128_to_slm(row_qkv + p.q_dim + static_cast<size_t>(kh) * kHeadDim, p.eps,
                                      1.0f, kKRawOff + row_byte);
              const float a_val =
                  static_cast<float>(a_p[static_cast<size_t>(tok_base + t) * p.num_v_heads + vh]);
              const float b_val =
                  static_cast<float>(b_p[static_cast<size_t>(tok_base + t) * p.num_v_heads + vh]);
              esimd::slm_scalar_store<float>(kGammaOff + static_cast<uint32_t>(t) * 4u,
                                             -exp_a_log * stable_softplus_f32(a_val + dt_bias_v));
              esimd::slm_scalar_store<float>(kBetaOff + static_cast<uint32_t>(t) * 4u,
                                             sigmoid_f32(b_val));
            } else {
              const esimd::simd<float, kHalfDim> z64 = 0.0f;
              esimd::slm_block_store<float, kHalfDim>(kKRawOff + row_byte, z64);
              esimd::slm_block_store<float, kHalfDim>(kKRawOff + row_byte + 256u, z64);
              esimd::slm_scalar_store<float>(kGammaOff + static_cast<uint32_t>(t) * 4u, 0.0f);
              esimd::slm_scalar_store<float>(kBetaOff + static_cast<uint32_t>(t) * 4u, 0.0f);
            }
          } else {
            const int t = lid - kChunk;
            const uint32_t row_byte = static_cast<uint32_t>(t) * 512u;
            if (t < c_len) {
              const sycl::half* row_qkv =
                  qkv_conv_p + static_cast<size_t>(tok_base + t) * p.qkv_stride;
              load_l2_norm_128_to_slm(row_qkv + static_cast<size_t>(kh) * kHeadDim, p.eps,
                                      p.q_scale, kQRawOff + row_byte);
            } else {
              const esimd::simd<float, kHalfDim> z64 = 0.0f;
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte, z64);
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte + 256u, z64);
            }
          }
          esimd::barrier();

          const esimd::simd<float, kChunk> gamma_vec =
              esimd::slm_block_load<float, kChunk>(kGammaOff);
          const esimd::simd<float, kChunk> beta_vec =
              esimd::slm_block_load<float, kChunk>(kBetaOff);
          esimd::simd<float, kChunk> l_vec = 0.0f;
          float l_run = 0.0f;
#pragma unroll
          for (int t = 0; t < kChunk; ++t) {
            l_run += static_cast<float>(gamma_vec[t]);
            l_vec[t] = l_run;
          }
          const float l_last = static_cast<float>(l_vec[c_len - 1]);
          const esimd::simd<float, kChunk> e_vec = esimd::exp(l_vec);
          esimd::simd<float, kChunk> f_vec = esimd::exp(l_last - l_vec);
          const float e_last = static_cast<float>(e_vec[c_len - 1]);
          if (c_len < kChunk) {
            const esimd::simd<int32_t, kChunk> lanes16(0, 1);
            f_vec.merge(0.0f, lanes16 >= c_len);
          }

          // Phase 2: Threads 0..15 compute A[16,16]; Threads 16..31 compute P[16,16].
          const bool is_a = (lid < kChunk);
          const int t_idx = is_a ? lid : (lid - kChunk);
          const float lt = static_cast<float>(l_vec[t_idx]);
          const float row_scale = is_a ? static_cast<float>(beta_vec[t_idx]) : 1.0f;
          const uint32_t src_base = is_a ? kKRawOff : kQRawOff;
          const esimd::simd<float, kHalfDim> vt0 = esimd::slm_block_load<float, kHalfDim>(
              src_base + static_cast<uint32_t>(t_idx) * 512u);
          const esimd::simd<float, kHalfDim> vt1 = esimd::slm_block_load<float, kHalfDim>(
              src_base + static_cast<uint32_t>(t_idx) * 512u + 256u);
          esimd::simd<float, kChunk> mat_row = 0.0f;
          const int j_end = is_a ? t_idx : (t_idx + 1);
          for (int j = 0; j < j_end; ++j) {
            const esimd::simd<float, kHalfDim> kj0 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + static_cast<uint32_t>(j) * 512u);
            const esimd::simd<float, kHalfDim> kj1 = esimd::slm_block_load<float, kHalfDim>(
                kKRawOff + static_cast<uint32_t>(j) * 512u + 256u);
            const float dot = esimd::reduce<float>(vt0 * kj0 + vt1 * kj1, std::plus<>{});
            mat_row[j] = row_scale * esimd::exp(lt - static_cast<float>(l_vec[j])) * dot;
          }
          esimd::slm_block_store<float, kChunk>(
              (is_a ? kASlmOff : kPSlmOff) + static_cast<uint32_t>(t_idx) * 64u, mat_row);
          esimd::barrier();

          // Phase 3: Threads 0..15 solve T = (I + A)^-1 (column-major).
          if (lid < kChunk) {
            const int j = lid;
            esimd::simd<float, kChunk> t_col = 0.0f;
            t_col[j] = 1.0f;
            for (int t = j + 1; t < kChunk; ++t) {
              const esimd::simd<float, kChunk> a_row =
                  esimd::slm_block_load<float, kChunk>(kASlmOff + static_cast<uint32_t>(t) * 64u);
              t_col[t] = -esimd::reduce<float>(a_row * t_col, std::plus<>{});
            }
            esimd::slm_block_store<float, kChunk>(kTSlmOff + static_cast<uint32_t>(j) * 64u, t_col);
          }
          esimd::barrier();

          // Phase 4: Pure FP32 WY-form chunk evaluation + state update.
          esimd::simd<float, kChunk> y0 = 0.0f, y1 = 0.0f, o0 = 0.0f, o1 = 0.0f;
          const size_t v_head_off =
              2u * p.q_dim + static_cast<size_t>(vh) * kHeadDim + static_cast<size_t>(rv0);

          for (int t = 0; t < c_len; ++t) {
            const uint32_t t_off = static_cast<uint32_t>(t) * 512u;
            esimd::simd<float, kHalfDim> k0, k1, q0, q1;
            load_slm_vec128(kKRawOff + t_off, k0, k1);
            const float x0_t = esimd::reduce<float>(s0_lo * k0 + s0_hi * k1, std::plus<>{});
            const float x1_t = esimd::reduce<float>(s1_lo * k0 + s1_hi * k1, std::plus<>{});

            const sycl::half* vp =
                qkv_conv_p + static_cast<size_t>(tok_base + t) * p.qkv_stride + v_head_off;
            const float et = static_cast<float>(e_vec[t]);
            const float bt = static_cast<float>(beta_vec[t]);
            y0[t] = bt * (static_cast<float>(vp[0]) - et * x0_t);
            y1[t] = bt * (static_cast<float>(vp[1]) - et * x1_t);

            load_slm_vec128(kQRawOff + t_off, q0, q1);
            o0[t] = et * esimd::reduce<float>(s0_lo * q0 + s0_hi * q1, std::plus<>{});
            o1[t] = et * esimd::reduce<float>(s1_lo * q0 + s1_hi * q1, std::plus<>{});
          }

          esimd::simd<float, kChunk> d0 = 0.0f, d1 = 0.0f;
          for (int j = 0; j < c_len; ++j) {
            const esimd::simd<float, kChunk> t_col =
                esimd::slm_block_load<float, kChunk>(kTSlmOff + static_cast<uint32_t>(j) * 64u);
            d0 += t_col * static_cast<float>(y0[j]);
            d1 += t_col * static_cast<float>(y1[j]);
          }

          s0_lo *= e_last;
          s0_hi *= e_last;
          s1_lo *= e_last;
          s1_hi *= e_last;
          for (int t = 0; t < c_len; ++t) {
            const esimd::simd<float, kChunk> p_row =
                esimd::slm_block_load<float, kChunk>(kPSlmOff + static_cast<uint32_t>(t) * 64u);
            sycl::half* op = out_p + static_cast<size_t>(tok_base + t) * p.v_dim +
                             static_cast<size_t>(vh) * kHeadDim + static_cast<size_t>(rv0);
            op[0] = sycl::half(static_cast<float>(o0[t]) +
                               esimd::reduce<float>(p_row * d0, std::plus<>{}));
            op[1] = sycl::half(static_cast<float>(o1[t]) +
                               esimd::reduce<float>(p_row * d1, std::plus<>{}));

            const uint32_t t_off = static_cast<uint32_t>(t) * 512u;
            esimd::simd<float, kHalfDim> k0, k1;
            load_slm_vec128(kKRawOff + t_off, k0, k1);
            const float ft = static_cast<float>(f_vec[t]);
            const float fd0 = ft * static_cast<float>(d0[t]);
            const float fd1 = ft * static_cast<float>(d1[t]);
            s0_lo += fd0 * k0;
            s0_hi += fd0 * k1;
            s1_lo += fd1 * k0;
            s1_hi += fd1 * k1;
          }
          esimd::barrier();
        }

        store_vec128_f32(s_base + static_cast<size_t>(rv0 + 0) * kHeadDim, s0_lo, s0_hi);
        store_vec128_f32(s_base + static_cast<size_t>(rv0 + 1) * kHeadDim, s1_lo, s1_hi);
      });

  // Stage B: Fused per-V-head RMSNorm(O, norm_w, eps) * gate(z) in-place (0 spill).
  constexpr size_t kNormLocal = 16u;
  const size_t global_h = ((total_heads + kNormLocal - 1u) / kNormLocal) * kNormLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global_h), sycl::range<1>(kNormLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const size_t idx = item.get_global_linear_id();
        if (idx >= p.total_heads) return;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
        sycl::half* out_p = static_cast<sycl::half*>(p.out);

        const size_t off = idx * kHeadDim;
        esimd::simd<float, kHalfDim> o0 =
            esimd::block_load<sycl::half, kHalfDim>(out_p + off, kLoadProps);
        esimd::simd<float, kHalfDim> o1 =
            esimd::block_load<sycl::half, kHalfDim>(out_p + off + kHalfDim, kLoadProps);
        const float inv_rms =
            rsqrt_newton_f32(esimd::reduce<float>(o0 * o0 + o1 * o1, std::plus<>{}) *
                                 (1.0f / static_cast<float>(kHeadDim)) +
                             p.eps);

        const esimd::simd<float, kHalfDim> nw0 =
            esimd::block_load<float, kHalfDim>(p.norm_w, kLoadProps);
        const esimd::simd<float, kHalfDim> nw1 =
            esimd::block_load<float, kHalfDim>(p.norm_w + kHalfDim, kLoadProps);
        o0 = (o0 * inv_rms) * nw0;
        o1 = (o1 * inv_rms) * nw1;
        if constexpr (kHasGate) {
          const sycl::half* z_p = static_cast<const sycl::half*>(p.z);
          const esimd::simd<float, kHalfDim> z0 =
              esimd::block_load<sycl::half, kHalfDim>(z_p + off, kLoadProps);
          const esimd::simd<float, kHalfDim> z1 =
              esimd::block_load<sycl::half, kHalfDim>(z_p + off + kHalfDim, kLoadProps);
          o0 *= apply_gate_vec(z0, kGateType);
          o1 *= apply_gate_vec(z1, kGateType);
        }
        esimd::block_store<sycl::half, kHalfDim>(out_p + off, esimd::simd<sycl::half, kHalfDim>(o0),
                                                 kStoreProps);
        esimd::block_store<sycl::half, kHalfDim>(
            out_p + off + kHalfDim, esimd::simd<sycl::half, kHalfDim>(o1), kStoreProps);
      });
}

template <bool kUsePtrTable>
inline sycl::event launch_gdn_restore_and_replay_36l_impl(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const GdnReplayLayerPtrs* d_layer_weights, const float* conv_w_all,
    const float* a_log_all, const float* dt_bias_all, int num_layers, int n_valid, int replay_max_m,
    int pos_start, int num_k_heads, int num_v_heads, int head_dim, float eps) {
  (void)head_dim;
  (void)conv_w_all;
  (void)a_log_all;
  (void)dt_bias_all;
  static_assert(kUsePtrTable, "GdnRestoreReplay36lParams requires pointer-table mode");

  static constexpr int kHeadDim = 128;
  static constexpr int kHalfDim = 64;
  static constexpr int kMaxM = 8;
  static constexpr int kThreads = 16;
  static constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8

  static constexpr uint32_t kKSlmOff = 0u;
  static constexpr uint32_t kVSlmOff = 4096u;
  static constexpr uint32_t kGSlmOff = 8192u;
  static constexpr uint32_t kBSlmOff = 8224u;
  static constexpr uint32_t kTotalSlmBytes = 8256u;

  int slot_src[4] = {-1, -1, -1, -1};
  for (int tok = std::max(0, n_valid - 4); tok < n_valid; ++tok) {
    slot_src[(pos_start + tok) & 3] = tok;
  }

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t channels = 2u * q_dim + v_dim;
  const int num_conv_chunks = static_cast<int>(channels / 64u);
  const size_t total_v_heads = static_cast<size_t>(num_layers) * static_cast<size_t>(num_v_heads);
  const ::xedeek::GdnRestoreReplay36lParams p{
      d_layer_weights,
      conv_snap,
      conv_base,
      rec_snap,
      rec_base,
      replay_qkv,
      replay_a,
      replay_b,
      channels,
      q_dim,
      num_v_heads,
      kv_ratio,
      replay_max_m,
      n_valid,
      num_conv_chunks,
      pos_start,
      slot_src[0],
      slot_src[1],
      slot_src[2],
      slot_src[3],
      eps,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(total_v_heads, kThreads), sycl::range<2>(1u, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int gvh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int gl = gvh / p.num_v_heads;
        const int vh = gvh % p.num_v_heads;
        const int kh = vh / p.kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const size_t conv_layer_stride = 4u * p.channels;
        const size_t rqkv_layer_stride = static_cast<size_t>(p.replay_max_m) * p.channels;
        const size_t rab_layer_stride =
            static_cast<size_t>(p.replay_max_m) * static_cast<size_t>(p.num_v_heads);

        const float* l_conv_w = nullptr;
        const float* l_a_log = nullptr;
        const float* l_dt_bias = nullptr;
        if (p.n_valid > 0) {
          const auto* layer_ptrs = static_cast<const GdnReplayLayerPtrs*>(p.d_layer_weights);
          l_conv_w = layer_ptrs[gl].conv_w;
          l_a_log = layer_ptrs[gl].a_log;
          l_dt_bias = layer_ptrs[gl].dt_bias;
        }

        const sycl::half* l_conv_snap = (p.conv_snap != nullptr)
                                            ? (static_cast<const sycl::half*>(p.conv_snap) +
                                               static_cast<size_t>(gl) * conv_layer_stride)
                                            : nullptr;
        sycl::half* l_conv_base = (p.conv_base != nullptr)
                                      ? (static_cast<sycl::half*>(p.conv_base) +
                                         static_cast<size_t>(gl) * conv_layer_stride)
                                      : nullptr;
        const sycl::half* l_rqkv = (p.replay_qkv != nullptr)
                                       ? (static_cast<const sycl::half*>(p.replay_qkv) +
                                          static_cast<size_t>(gl) * rqkv_layer_stride)
                                       : nullptr;

        // 1. Restore/update 4-slot conv1d ring state across all Q/K/V channels.
        if (l_conv_snap != nullptr && l_conv_base != nullptr) {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) {
            const int st = (sl == 0)   ? p.slot_src0
                           : (sl == 1) ? p.slot_src1
                           : (sl == 2) ? p.slot_src2
                                       : p.slot_src3;
            for (int cid = vh * kThreads + lid; cid < p.num_conv_chunks;
                 cid += p.num_v_heads * kThreads) {
              const size_t c_off = static_cast<size_t>(cid) * 64u;
              const sycl::half* src_ptr =
                  (st >= 0) ? (l_rqkv + static_cast<size_t>(st) * p.channels + c_off)
                            : (l_conv_snap + static_cast<size_t>(sl) * p.channels + c_off);
              const esimd::simd<sycl::half, 64> cv =
                  esimd::block_load<sycl::half, 64>(src_ptr, kLoadProps);
              esimd::block_store<sycl::half, 64>(
                  l_conv_base + static_cast<size_t>(sl) * p.channels + c_off, cv, kStoreProps);
            }
          }
        }

        // 2. Compute K & V causal conv1d_silu + L2-normalized K + g/beta in SLM.
        if (p.n_valid > 0) {
          if (lid < 4) {
            const bool is_v = (lid >= 2);
            const int half_idx = lid & 1;
            const size_t c_off = (is_v ? (2u * p.q_dim + static_cast<size_t>(vh) * kHeadDim)
                                       : (p.q_dim + static_cast<size_t>(kh) * kHeadDim)) +
                                 static_cast<size_t>(half_idx * kHalfDim);
            const uint32_t slm_base =
                (is_v ? kVSlmOff : kKSlmOff) + static_cast<uint32_t>(half_idx) * 256u;

            esimd::simd<float, 64> w0, w1, w2, w3;
            esimd::simd<sycl::half, 64> cs0, cs1, cs2;
            load_conv4_w_and_ring(l_conv_w, l_conv_snap, p.channels, c_off, p.pos_start, w0, w1, w2,
                                  w3, cs0, cs1, cs2);

            for (int tok = 0; tok < p.n_valid; ++tok) {
              const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
                  l_rqkv + static_cast<size_t>(tok) * p.channels + c_off, kLoadProps);
              const esimd::simd<float, 64> acc =
                  w0 * esimd::simd<float, 64>(cs0) + w1 * esimd::simd<float, 64>(cs1) +
                  w2 * esimd::simd<float, 64>(cs2) + w3 * esimd::simd<float, 64>(xh);
              const esimd::simd<sycl::half, 64> yh(acc / (1.0f + esimd::exp(-acc)));
              esimd::slm_block_store<float, 64>(slm_base + static_cast<uint32_t>(tok) * 512u,
                                                esimd::simd<float, 64>(yh));
              cs0 = cs1;
              cs1 = cs2;
              cs2 = xh;
            }
          }
          esimd::barrier();

          if (lid < p.n_valid) {
            const uint32_t t_off = static_cast<uint32_t>(lid) * 512u;
            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off + 256u);
            const float k_inv =
                rsqrt_newton_f32(esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + p.eps);
            esimd::slm_block_store<float, kHalfDim>(kKSlmOff + t_off, k0 * k_inv);
            esimd::slm_block_store<float, kHalfDim>(kKSlmOff + t_off + 256u, k1 * k_inv);

            const size_t ab_idx = static_cast<size_t>(lid) * static_cast<size_t>(p.num_v_heads) +
                                  static_cast<size_t>(vh);
            const float a_val = static_cast<float>(static_cast<const sycl::half*>(
                p.replay_a)[static_cast<size_t>(gl) * rab_layer_stride + ab_idx]);
            const float b_val = static_cast<float>(static_cast<const sycl::half*>(
                p.replay_b)[static_cast<size_t>(gl) * rab_layer_stride + ab_idx]);
            esimd::slm_scalar_store<float>(
                kGSlmOff + static_cast<uint32_t>(lid) * 4u,
                esimd::exp(-esimd::exp(l_a_log[vh]) * stable_softplus_f32(a_val + l_dt_bias[vh])));
            esimd::slm_scalar_store<float>(kBSlmOff + static_cast<uint32_t>(lid) * 4u,
                                           sigmoid_f32(b_val));
          }
          esimd::barrier();
        }

        // 3. Stream S_0 in 4-row (2 KiB) pipelined blocks, replay 0..n_valid-1, write S_{n_valid}.
        const esimd::simd<float, kMaxM> g_vec = (p.n_valid > 0)
                                                    ? esimd::slm_block_load<float, kMaxM>(kGSlmOff)
                                                    : esimd::simd<float, kMaxM>(0.0f);
        const esimd::simd<float, kMaxM> b_vec = (p.n_valid > 0)
                                                    ? esimd::slm_block_load<float, kMaxM>(kBSlmOff)
                                                    : esimd::simd<float, kMaxM>(0.0f);

        const int row0 = lid * kRowsPerThr;
        const size_t vh_state_off =
            static_cast<size_t>(gvh) * static_cast<size_t>(kHeadDim * kHeadDim);
        const float* s_src = p.rec_snap + vh_state_off;
        float* s_dst = p.rec_base + vh_state_off;

        for (int r_blk = 0; r_blk < kRowsPerThr; r_blk += 4) {
          const int rv0 = row0 + r_blk;
          esimd::simd<float, kHalfDim> s_lo[4], s_hi[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            load_vec128_f32(s_src + static_cast<size_t>(rv0 + i) * kHeadDim, s_lo[i], s_hi[i]);
          }
          for (int tok = 0; tok < p.n_valid; ++tok) {
            const float gt = static_cast<float>(g_vec[tok]);
            const float bt = static_cast<float>(b_vec[tok]);
            const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;
            esimd::simd<float, kHalfDim> k0, k1;
            load_slm_vec128(kKSlmOff + t_off, k0, k1);
            const esimd::simd<float, 4> v4 =
                esimd::slm_block_load<float, 4>(kVSlmOff + t_off + static_cast<uint32_t>(rv0) * 4u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              gdn_state_row_update(s_lo[i], s_hi[i], k0, k1, gt, bt, static_cast<float>(v4[i]));
            }
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            store_vec128_f32(s_dst + static_cast<size_t>(rv0 + i) * kHeadDim, s_lo[i], s_hi[i]);
          }
        }
      });
}

template <AttnGateType G, bool H>
void anchor_gdn_gate(void (**&out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_gdn_recurrent_m1<G, H>);
  *out++ = reinterpret_cast<void (*)()>(&launch_gdn_recurrent_m2_pingpong<G, H>);
  *out++ = reinterpret_cast<void (*)()>(&launch_gdn_recurrent_batched<G, H>);
  *out++ = reinterpret_cast<void (*)()>(&launch_gdn_recurrent_batched_pingpong<G, H>);
  *out++ = reinterpret_cast<void (*)()>(&launch_gdn_chunked_prefill_impl<G, H>);
}

template <int... Ms>
void anchor_gdn_ab_conv(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_gdn_ab_conv1d_silu_fused_impl<Ms, false>),
    *out++ = reinterpret_cast<void (*)()>(&launch_gdn_ab_conv1d_silu_fused_impl<Ms, true>)),
   ...);
}

}  // namespace detail

void anchor_gated_deltanet_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&detail::launch_gdn_conv1d_silu_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&detail::launch_gdn_conv1d_silu_impl<true>);
  detail::anchor_gdn_ab_conv<1, 2, 3, 4>(out);
  detail::anchor_gdn_gate<AttnGateType::kNone, false>(out);
  detail::anchor_gdn_gate<AttnGateType::kSigmoid, true>(out);
  detail::anchor_gdn_gate<AttnGateType::kSwish, true>(out);
  *out++ = reinterpret_cast<void (*)()>(&detail::launch_gdn_restore_and_replay_36l_impl<true>);
}

sycl::event launch_gdn_state_copy(sycl::queue& q, const sycl::half* src_conv, const float* src_rec,
                                  sycl::half* dst_conv, float* dst_rec, int channels,
                                  int num_v_heads, int head_dim) {
  const size_t conv_bytes =
      (src_conv != nullptr && dst_conv != nullptr)
          ? static_cast<size_t>(4) * static_cast<size_t>(channels) * sizeof(sycl::half)
          : 0u;
  const size_t rec_bytes = (src_rec != nullptr && dst_rec != nullptr)
                               ? static_cast<size_t>(num_v_heads) * static_cast<size_t>(head_dim) *
                                     static_cast<size_t>(head_dim) * sizeof(float)
                               : 0u;
  const size_t conv_chunks = conv_bytes / 256u;
  const size_t rec_chunks = rec_bytes / 256u;
  const size_t total_chunks = conv_chunks + rec_chunks;
  constexpr size_t kLocal = 32u;
  const size_t global = ((total_chunks + kLocal - 1u) / kLocal) * kLocal;

  const auto* src_conv_u32 = reinterpret_cast<const uint32_t*>(src_conv);
  auto* dst_conv_u32 = reinterpret_cast<uint32_t*>(dst_conv);
  const auto* src_rec_u32 = reinterpret_cast<const uint32_t*>(src_rec);
  auto* dst_rec_u32 = reinterpret_cast<uint32_t*>(dst_rec);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          const size_t cid = item.get_global_linear_id();
                          if (cid >= total_chunks) return;

                          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;
                          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

                          if (cid < conv_chunks) {
                            const size_t u32_off = cid * 64u;
                            esimd::simd<uint32_t, 64> v =
                                esimd::block_load<uint32_t, 64>(src_conv_u32 + u32_off, kLoadProps);
                            esimd::block_store<uint32_t, 64>(dst_conv_u32 + u32_off, v,
                                                             kStoreProps);
                          } else {
                            const size_t u32_off = (cid - conv_chunks) * 64u;
                            esimd::simd<uint32_t, 64> v =
                                esimd::block_load<uint32_t, 64>(src_rec_u32 + u32_off, kLoadProps);
                            esimd::block_store<uint32_t, 64>(dst_rec_u32 + u32_off, v, kStoreProps);
                          }
                        });
}

}  // namespace xedeek::kernels
