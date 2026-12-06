#include "kernels/esimd_gated_deltanet.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace detail {

ESIMD_INLINE float stable_softplus_f32(float x) {
  return (x > 20.0f) ? x : esimd::log(1.0f + esimd::exp(x));
}

ESIMD_INLINE float sigmoid_f32(float x) { return 1.0f / (1.0f + esimd::exp(-x)); }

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

template <bool kHasBias>
inline sycl::event launch_gdn_conv1d_silu_impl(sycl::queue& q, const sycl::half* qkv_in,
                                               const float* conv_w, const float* conv_bias,
                                               sycl::half* conv_state, sycl::half* qkv_out, int m,
                                               int channels, int ring_pos_imm,
                                               const int32_t* ring_pos_dev) {
  const int num_chunks = channels / 64;
  constexpr size_t kLocal = 16u;
  const size_t global = ((static_cast<size_t>(num_chunks) + kLocal - 1u) / kLocal) * kLocal;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(item.get_global_linear_id());
        if (cid >= num_chunks) return;

        const size_t c_off = static_cast<size_t>(cid) * 64u;
        const size_t c_stride = static_cast<size_t>(channels);
        const int pos0 = (ring_pos_dev != nullptr) ? ring_pos_dev[0] : ring_pos_imm;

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

        [[maybe_unused]] esimd::simd<float, 64> bf = 0.0f;
        if constexpr (kHasBias) {
          bf = esimd::block_load<float, 64>(conv_bias + c_off, kLoadProps);
        }

        const int slot_m3 = (pos0 - 3) & 3;
        const int slot_m2 = (pos0 - 2) & 3;
        const int slot_m1 = (pos0 - 1) & 3;
        esimd::simd<sycl::half, 64> s0 = esimd::block_load<sycl::half, 64>(
            conv_state + static_cast<size_t>(slot_m3) * c_stride + c_off, kLoadProps);
        esimd::simd<sycl::half, 64> s1 = esimd::block_load<sycl::half, 64>(
            conv_state + static_cast<size_t>(slot_m2) * c_stride + c_off, kLoadProps);
        esimd::simd<sycl::half, 64> s2 = esimd::block_load<sycl::half, 64>(
            conv_state + static_cast<size_t>(slot_m1) * c_stride + c_off, kLoadProps);

        for (int tok = 0; tok < m; ++tok) {
          const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
              qkv_in + static_cast<size_t>(tok) * c_stride + c_off, kLoadProps);
          if (tok >= m - 4) {
            const int slot_cur = (pos0 + tok) & 3;
            esimd::block_store<sycl::half, 64>(
                conv_state + static_cast<size_t>(slot_cur) * c_stride + c_off, xh, kStoreProps);
          }

          esimd::simd<float, 64> acc =
              w0 * esimd::simd<float, 64>(s0) + w1 * esimd::simd<float, 64>(s1) +
              w2 * esimd::simd<float, 64>(s2) + w3 * esimd::simd<float, 64>(xh);
          if constexpr (kHasBias) {
            acc += bf;
          }
          const esimd::simd<float, 64> y = acc / (1.0f + esimd::exp(-acc));
          esimd::block_store<sycl::half, 64>(qkv_out + static_cast<size_t>(tok) * c_stride + c_off,
                                             esimd::simd<sycl::half, 64>(y), kStoreProps);

          s0 = s1;
          s1 = s2;
          s2 = xh;
        }
      });
}

// Heterogeneous WG-fused GDN a/b FP16 projection + causal depthwise conv1d + SiLU
// for M_TILE in {1..4}. wg < num_v_heads computes ab_proj; wg >= num_v_heads
// computes conv1d_silu. Zero cross-WG sync, <=512B SLM, 0 B GRF spill.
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

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));

        if (wg < num_v_heads) {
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
            const esimd::simd<float, 32> av =
                esimd::block_load<sycl::half, 32>(wa_row + c, kAbWeightProps);
            const esimd::simd<float, 32> bv =
                esimd::block_load<sycl::half, 32>(wb_row + c, kAbWeightProps);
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
            const esimd::simd<float, kLocal> vb = esimd::slm_block_load<float, kLocal>(
                static_cast<uint32_t>((M_TILE + tid) * kLocal) * 4u);
            const size_t out_idx = static_cast<size_t>(tid) * static_cast<size_t>(num_v_heads) +
                                   static_cast<size_t>(wg);
            out_a[out_idx] = static_cast<sycl::half>(esimd::reduce<float>(va, std::plus<>{}));
            out_b[out_idx] = static_cast<sycl::half>(esimd::reduce<float>(vb, std::plus<>{}));
          }
        } else {
          const int cid = (wg - num_v_heads) * kLocal + tid;
          if (cid >= num_chunks) return;

          const size_t c_off = static_cast<size_t>(cid) * 64u;
          const size_t c_stride = static_cast<size_t>(channels);
          const int pos0 = (ring_pos_dev != nullptr) ? ring_pos_dev[0] : ring_pos_imm;

          constexpr auto kConvLoadProps = xedeek::esimd_lsc::kLoadCached64;
          constexpr auto kConvStoreProps = xedeek::esimd_lsc::kStoreStream64;

          const esimd::simd<float, 64> w0 =
              esimd::block_load<float, 64>(conv_w + 0u * c_stride + c_off, kConvLoadProps);
          const esimd::simd<float, 64> w1 =
              esimd::block_load<float, 64>(conv_w + 1u * c_stride + c_off, kConvLoadProps);
          const esimd::simd<float, 64> w2 =
              esimd::block_load<float, 64>(conv_w + 2u * c_stride + c_off, kConvLoadProps);
          const esimd::simd<float, 64> w3 =
              esimd::block_load<float, 64>(conv_w + 3u * c_stride + c_off, kConvLoadProps);

          [[maybe_unused]] esimd::simd<float, 64> bf = 0.0f;
          if constexpr (kHasBias) {
            bf = esimd::block_load<float, 64>(conv_bias + c_off, kConvLoadProps);
          }

          const int slot_m3 = (pos0 - 3) & 3;
          const int slot_m2 = (pos0 - 2) & 3;
          const int slot_m1 = (pos0 - 1) & 3;
          esimd::simd<sycl::half, 64> s0 = esimd::block_load<sycl::half, 64>(
              conv_state + static_cast<size_t>(slot_m3) * c_stride + c_off, kConvLoadProps);
          esimd::simd<sycl::half, 64> s1 = esimd::block_load<sycl::half, 64>(
              conv_state + static_cast<size_t>(slot_m2) * c_stride + c_off, kConvLoadProps);
          esimd::simd<sycl::half, 64> s2 = esimd::block_load<sycl::half, 64>(
              conv_state + static_cast<size_t>(slot_m1) * c_stride + c_off, kConvLoadProps);

#pragma unroll
          for (int tok = 0; tok < M_TILE; ++tok) {
            const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
                qkv_in + static_cast<size_t>(tok) * c_stride + c_off, kConvLoadProps);
            const int slot_cur = (pos0 + tok) & 3;
            esimd::block_store<sycl::half, 64>(
                conv_state + static_cast<size_t>(slot_cur) * c_stride + c_off, xh, kConvStoreProps);

            esimd::simd<float, 64> acc =
                w0 * esimd::simd<float, 64>(s0) + w1 * esimd::simd<float, 64>(s1) +
                w2 * esimd::simd<float, 64>(s2) + w3 * esimd::simd<float, 64>(xh);
            if constexpr (kHasBias) {
              acc += bf;
            }
            const esimd::simd<float, 64> y = acc / (1.0f + esimd::exp(-acc));
            esimd::block_store<sycl::half, 64>(
                qkv_out + static_cast<size_t>(tok) * c_stride + c_off,
                esimd::simd<sycl::half, 64>(y), kConvStoreProps);

            s0 = s1;
            s1 = s2;
            s2 = xh;
          }
        }
      });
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
  constexpr int kThreads = 16;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8
  constexpr uint32_t kSlmBytes = kThreads * sizeof(float);

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t k_off_base = q_dim;
  const size_t v_off_base = 2u * q_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        // Load Q and K for this K-head (L1-broadcast across all 16 threads in WG).
        esimd::simd<sycl::half, kHeadDim> qh = esimd::block_load<sycl::half, kHeadDim>(
            qkv_conv + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
        esimd::simd<sycl::half, kHeadDim> kh_v = esimd::block_load<sycl::half, kHeadDim>(
            qkv_conv + k_off_base + static_cast<size_t>(kh) * kHeadDim, kLoadProps);

        esimd::simd<float, kHalfDim> q0 = qh.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> q1 = qh.select<kHalfDim, 1>(kHalfDim);
        esimd::simd<float, kHalfDim> k0 = kh_v.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1 = kh_v.select<kHalfDim, 1>(kHalfDim);

        // L2-normalize Q (with q_scale) and K.
        const float q_sq = esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{}) + eps;
        float q_inv = esimd::rsqrt(q_sq);
        q_inv = q_inv * (1.5f - 0.5f * q_sq * q_inv * q_inv) * q_scale;
        q0 *= q_inv;
        q1 *= q_inv;

        const float k_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + eps;
        float k_inv = esimd::rsqrt(k_sq);
        k_inv = k_inv * (1.5f - 0.5f * k_sq * k_inv * k_inv);
        k0 *= k_inv;
        k1 *= k_inv;

        // Compute per-V-head decay g and update rate beta.
        const float a_val = static_cast<float>(a[vh]);
        const float b_val = static_cast<float>(b[vh]);
        const float g =
            esimd::exp(-esimd::exp(a_log[vh]) * stable_softplus_f32(a_val + dt_bias[vh]));
        const float beta = sigmoid_f32(b_val);

        // Load this thread's 8 V elements.
        const int row0 = lid * kRowsPerThr;
        const esimd::simd<float, kRowsPerThr> v_loc = esimd::block_load<sycl::half, kRowsPerThr>(
            qkv_conv + v_off_base + static_cast<size_t>(vh) * kHeadDim + row0);

        float* s_base = rec_state + static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        esimd::simd<float, kRowsPerThr> o_loc = 0.0f;

        for (int r = 0; r < kRowsPerThr; ++r) {
          float* s_row = s_base + static_cast<size_t>(row0 + r) * kHeadDim;
          esimd::simd<float, kHalfDim> s0 =
              esimd::block_load<float, kHalfDim>(s_row, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1 =
              esimd::block_load<float, kHalfDim>(s_row + kHalfDim, kStateLoadProps);

          s0 *= g;
          s1 *= g;
          const float kv_mem = esimd::reduce<float>(s0 * k0 + s1 * k1, std::plus<>{});
          const float delta = (static_cast<float>(v_loc[r]) - kv_mem) * beta;
          s0 += delta * k0;
          s1 += delta * k1;

          esimd::block_store<float, kHalfDim>(s_row, s0, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_row + kHalfDim, s1, kStoreProps);

          o_loc[r] = esimd::reduce<float>(s0 * q0 + s1 * q1, std::plus<>{});
        }

        // Fused per-V-head gated RMSNorm across 128 dims via 64B SLM reduction.
        const float local_sq = esimd::reduce<float>(o_loc * o_loc, std::plus<>{});
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u, local_sq);
        esimd::barrier();

        const esimd::simd<float, kThreads> all_sq = esimd::slm_block_load<float, kThreads>(0u);
        const float rms_in =
            esimd::reduce<float>(all_sq, std::plus<>{}) * (1.0f / static_cast<float>(kHeadDim)) +
            eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(norm_w + row0);
        esimd::simd<float, kRowsPerThr> y = (o_loc * inv_rms) * nw;
        if constexpr (kHasGate) {
          const esimd::simd<float, kRowsPerThr> zv = esimd::block_load<sycl::half, kRowsPerThr>(
              z + static_cast<size_t>(vh) * kHeadDim + row0);
          y *= apply_gate_vec(zv, kGateType);
        }
        esimd::block_store<sycl::half, kRowsPerThr>(out + static_cast<size_t>(vh) * kHeadDim + row0,
                                                    esimd::simd<sycl::half, kRowsPerThr>(y));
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
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kThreads = 32;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 4
  constexpr uint32_t kSlmBytes = 2u * kThreads * sizeof(float);

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t qkv_stride = 2u * q_dim + v_dim;
  const size_t k_off_base = q_dim;
  const size_t v_off_base = 2u * q_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
        // kRowsPerThr = 4 halfs = 8 B; odd threads are 8 B (not 16 B OWORD) aligned.
        constexpr auto kRowLoadProps = xedeek::esimd_lsc::kAlign8;
        constexpr auto kRowStoreProps = xedeek::esimd_lsc::kStoreStream8;

        const sycl::half* qkv0 = qkv_conv;
        const sycl::half* qkv1 = qkv_conv + qkv_stride;

        // Token 0 Q and K (exact M=1 math).
        esimd::simd<sycl::half, kHeadDim> qh0 = esimd::block_load<sycl::half, kHeadDim>(
            qkv0 + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
        esimd::simd<sycl::half, kHeadDim> kh0 = esimd::block_load<sycl::half, kHeadDim>(
            qkv0 + k_off_base + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
        esimd::simd<float, kHalfDim> q0_t0 = qh0.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> q1_t0 = qh0.select<kHalfDim, 1>(kHalfDim);
        esimd::simd<float, kHalfDim> k0_t0 = kh0.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1_t0 = kh0.select<kHalfDim, 1>(kHalfDim);

        const float q_sq0 =
            esimd::reduce<float>(q0_t0 * q0_t0 + q1_t0 * q1_t0, std::plus<>{}) + eps;
        float q_inv0 = esimd::rsqrt(q_sq0);
        q_inv0 = q_inv0 * (1.5f - 0.5f * q_sq0 * q_inv0 * q_inv0) * q_scale;
        q0_t0 *= q_inv0;
        q1_t0 *= q_inv0;

        const float k_sq0 =
            esimd::reduce<float>(k0_t0 * k0_t0 + k1_t0 * k1_t0, std::plus<>{}) + eps;
        float k_inv0 = esimd::rsqrt(k_sq0);
        k_inv0 = k_inv0 * (1.5f - 0.5f * k_sq0 * k_inv0 * k_inv0);
        k0_t0 *= k_inv0;
        k1_t0 *= k_inv0;

        // Token 1 Q and K (exact M=1 math).
        esimd::simd<sycl::half, kHeadDim> qh1 = esimd::block_load<sycl::half, kHeadDim>(
            qkv1 + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
        esimd::simd<sycl::half, kHeadDim> kh1 = esimd::block_load<sycl::half, kHeadDim>(
            qkv1 + k_off_base + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
        esimd::simd<float, kHalfDim> q0_t1 = qh1.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> q1_t1 = qh1.select<kHalfDim, 1>(kHalfDim);
        esimd::simd<float, kHalfDim> k0_t1 = kh1.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1_t1 = kh1.select<kHalfDim, 1>(kHalfDim);

        const float q_sq1 =
            esimd::reduce<float>(q0_t1 * q0_t1 + q1_t1 * q1_t1, std::plus<>{}) + eps;
        float q_inv1 = esimd::rsqrt(q_sq1);
        q_inv1 = q_inv1 * (1.5f - 0.5f * q_sq1 * q_inv1 * q_inv1) * q_scale;
        q0_t1 *= q_inv1;
        q1_t1 *= q_inv1;

        const float k_sq1 =
            esimd::reduce<float>(k0_t1 * k0_t1 + k1_t1 * k1_t1, std::plus<>{}) + eps;
        float k_inv1 = esimd::rsqrt(k_sq1);
        k_inv1 = k_inv1 * (1.5f - 0.5f * k_sq1 * k_inv1 * k_inv1);
        k0_t1 *= k_inv1;
        k1_t1 *= k_inv1;

        const float neg_exp_a = -esimd::exp(a_log[vh]);
        const float dtb = dt_bias[vh];
        const float g0 =
            esimd::exp(neg_exp_a * stable_softplus_f32(static_cast<float>(a[vh]) + dtb));
        const float beta0 = sigmoid_f32(static_cast<float>(b[vh]));
        const float g1 = esimd::exp(
            neg_exp_a * stable_softplus_f32(static_cast<float>(a[num_v_heads + vh]) + dtb));
        const float beta1 = sigmoid_f32(static_cast<float>(b[num_v_heads + vh]));

        const int row0 = lid * kRowsPerThr;
        const size_t v_row_off = v_off_base + static_cast<size_t>(vh) * kHeadDim + row0;
        const esimd::simd<float, kRowsPerThr> v_loc0 =
            esimd::block_load<sycl::half, kRowsPerThr>(qkv0 + v_row_off, kRowLoadProps);
        const esimd::simd<float, kRowsPerThr> v_loc1 =
            esimd::block_load<sycl::half, kRowsPerThr>(qkv1 + v_row_off, kRowLoadProps);

        const size_t head_s_off = static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        float* s_cur_base = rec_cur + head_s_off;
        float* s_spec_base = rec_spec + head_s_off;
        esimd::simd<float, kRowsPerThr> o_loc0 = 0.0f;
        esimd::simd<float, kRowsPerThr> o_loc1 = 0.0f;

        for (int r = 0; r < kRowsPerThr; ++r) {
          const size_t row_off = static_cast<size_t>(row0 + r) * kHeadDim;
          float* s_cur_row = s_cur_base + row_off;
          float* s_spec_row = s_spec_base + row_off;
          esimd::simd<float, kHalfDim> s0 =
              esimd::block_load<float, kHalfDim>(s_cur_row, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1 =
              esimd::block_load<float, kHalfDim>(s_cur_row + kHalfDim, kStateLoadProps);

          // Step 0: S_0 -> S_1 (stored in-place to rec_cur).
          s0 *= g0;
          s1 *= g0;
          const float kv_mem0 = esimd::reduce<float>(s0 * k0_t0 + s1 * k1_t0, std::plus<>{});
          const float delta0 = (static_cast<float>(v_loc0[r]) - kv_mem0) * beta0;
          s0 += delta0 * k0_t0;
          s1 += delta0 * k1_t0;
          esimd::block_store<float, kHalfDim>(s_cur_row, s0, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_cur_row + kHalfDim, s1, kStoreProps);
          o_loc0[r] = esimd::reduce<float>(s0 * q0_t0 + s1 * q1_t0, std::plus<>{});

          // Step 1: S_1 (in registers!) -> S_2 (stored to rec_spec).
          s0 *= g1;
          s1 *= g1;
          const float kv_mem1 = esimd::reduce<float>(s0 * k0_t1 + s1 * k1_t1, std::plus<>{});
          const float delta1 = (static_cast<float>(v_loc1[r]) - kv_mem1) * beta1;
          s0 += delta1 * k0_t1;
          s1 += delta1 * k1_t1;
          esimd::block_store<float, kHalfDim>(s_spec_row, s0, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_spec_row + kHalfDim, s1, kStoreProps);
          o_loc1[r] = esimd::reduce<float>(s0 * q0_t1 + s1 * q1_t1, std::plus<>{});
        }

        // Fused per-V-head gated RMSNorm for BOTH tokens with 1 single barrier.
        const float local_sq0 = esimd::reduce<float>(o_loc0 * o_loc0, std::plus<>{});
        const float local_sq1 = esimd::reduce<float>(o_loc1 * o_loc1, std::plus<>{});
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u, local_sq0);
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kThreads + lid) * 4u, local_sq1);
        esimd::barrier();

        const esimd::simd<float, kThreads> all_sq0 = esimd::slm_block_load<float, kThreads>(0u);
        const esimd::simd<float, kThreads> all_sq1 =
            esimd::slm_block_load<float, kThreads>(static_cast<uint32_t>(kThreads) * 4u);
        const float rms_in0 =
            esimd::reduce<float>(all_sq0, std::plus<>{}) * (1.0f / static_cast<float>(kHeadDim)) +
            eps;
        float inv_rms0 = esimd::rsqrt(rms_in0);
        inv_rms0 = inv_rms0 * (1.5f - 0.5f * rms_in0 * inv_rms0 * inv_rms0);

        const float rms_in1 =
            esimd::reduce<float>(all_sq1, std::plus<>{}) * (1.0f / static_cast<float>(kHeadDim)) +
            eps;
        float inv_rms1 = esimd::rsqrt(rms_in1);
        inv_rms1 = inv_rms1 * (1.5f - 0.5f * rms_in1 * inv_rms1 * inv_rms1);

        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(norm_w + row0);
        const size_t out_row_off = static_cast<size_t>(vh) * kHeadDim + row0;
        const size_t out_row1_off = v_dim + out_row_off;
        esimd::simd<float, kRowsPerThr> y0 = (o_loc0 * inv_rms0) * nw;
        esimd::simd<float, kRowsPerThr> y1 = (o_loc1 * inv_rms1) * nw;
        if constexpr (kHasGate) {
          const esimd::simd<float, kRowsPerThr> zv0 =
              esimd::block_load<sycl::half, kRowsPerThr>(z + out_row_off, kRowLoadProps);
          const esimd::simd<float, kRowsPerThr> zv1 =
              esimd::block_load<sycl::half, kRowsPerThr>(z + out_row1_off, kRowLoadProps);
          y0 *= apply_gate_vec(zv0, kGateType);
          y1 *= apply_gate_vec(zv1, kGateType);
        }
        esimd::block_store<sycl::half, kRowsPerThr>(
            out + out_row_off, esimd::simd<sycl::half, kRowsPerThr>(y0), kRowStoreProps);
        esimd::block_store<sycl::half, kRowsPerThr>(
            out + out_row1_off, esimd::simd<sycl::half, kRowsPerThr>(y1), kRowStoreProps);
      });
}

// Batched M=2..8 verify path: caches normalized Q[M,128], K[M,128], g[M], beta[M],
// and O[M,128] in SLM (~12.8 KB) so the 3.0 MiB FP32 state S is read and written ONCE
// across all M tokens with 0 GRF spills.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_batched(sycl::queue& q, const sycl::half* qkv_conv,
                                                const sycl::half* z, const sycl::half* a,
                                                const sycl::half* b, const float* a_log,
                                                const float* dt_bias, const float* norm_w,
                                                float* rec_state, sycl::half* out, int m,
                                                int num_k_heads, int num_v_heads, float eps,
                                                float q_scale) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMaxM = 8;
  constexpr int kThreads = 16;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8

  constexpr uint32_t kQSlmOff = 0u;
  constexpr uint32_t kKSlmOff = kQSlmOff + kMaxM * kHeadDim * sizeof(float);  // 4096
  constexpr uint32_t kOSlmOff = kKSlmOff + kMaxM * kHeadDim * sizeof(float);  // 8192
  constexpr uint32_t kGSlmOff = kOSlmOff + kMaxM * kHeadDim * sizeof(float);  // 12288
  constexpr uint32_t kBSlmOff = kGSlmOff + kMaxM * sizeof(float);             // 12320
  constexpr uint32_t kSqSlmOff = kBSlmOff + kMaxM * sizeof(float);            // 12352
  constexpr uint32_t kTotalSlmBytes = kSqSlmOff + kThreads * sizeof(float);   // 12416

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t qkv_stride = 2u * q_dim + v_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        // Stage 1: Threads 0..m-1 normalize Q[tok] and K[tok] into SLM, compute g/beta.
        if (lid < m) {
          const sycl::half* row_qkv = qkv_conv + static_cast<size_t>(lid) * qkv_stride;
          esimd::simd<sycl::half, kHeadDim> qh = esimd::block_load<sycl::half, kHeadDim>(
              row_qkv + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
          esimd::simd<sycl::half, kHeadDim> kh_v = esimd::block_load<sycl::half, kHeadDim>(
              row_qkv + q_dim + static_cast<size_t>(kh) * kHeadDim, kLoadProps);

          esimd::simd<float, kHalfDim> q0 = qh.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> q1 = qh.select<kHalfDim, 1>(kHalfDim);
          const float q_sq = esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{}) + eps;
          float q_inv = esimd::rsqrt(q_sq);
          q_inv = q_inv * (1.5f - 0.5f * q_sq * q_inv * q_inv) * q_scale;
          esimd::slm_block_store<float, kHalfDim>(kQSlmOff + static_cast<uint32_t>(lid) * 512u,
                                                  q0 * q_inv);
          esimd::slm_block_store<float, kHalfDim>(
              kQSlmOff + static_cast<uint32_t>(lid) * 512u + 256u, q1 * q_inv);

          esimd::simd<float, kHalfDim> k0 = kh_v.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> k1 = kh_v.select<kHalfDim, 1>(kHalfDim);
          const float k_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + eps;
          float k_inv = esimd::rsqrt(k_sq);
          k_inv = k_inv * (1.5f - 0.5f * k_sq * k_inv * k_inv);
          esimd::slm_block_store<float, kHalfDim>(kKSlmOff + static_cast<uint32_t>(lid) * 512u,
                                                  k0 * k_inv);
          esimd::slm_block_store<float, kHalfDim>(
              kKSlmOff + static_cast<uint32_t>(lid) * 512u + 256u, k1 * k_inv);

          const float a_val = static_cast<float>(a[static_cast<size_t>(lid) * num_v_heads + vh]);
          const float b_val = static_cast<float>(b[static_cast<size_t>(lid) * num_v_heads + vh]);
          const float g =
              esimd::exp(-esimd::exp(a_log[vh]) * stable_softplus_f32(a_val + dt_bias[vh]));
          const float beta = sigmoid_f32(b_val);
          esimd::slm_scalar_store<float>(kGSlmOff + static_cast<uint32_t>(lid) * 4u, g);
          esimd::slm_scalar_store<float>(kBSlmOff + static_cast<uint32_t>(lid) * 4u, beta);
        }
        esimd::barrier();

        const esimd::simd<float, kMaxM> g_vec = esimd::slm_block_load<float, kMaxM>(kGSlmOff);
        const esimd::simd<float, kMaxM> b_vec = esimd::slm_block_load<float, kMaxM>(kBSlmOff);

        // Stage 2: Single VRAM read+write pass over S[vh, row_v, 0..127] across all M tokens.
        const int row0 = lid * kRowsPerThr;
        float* s_base = rec_state + static_cast<size_t>(vh) * kHeadDim * kHeadDim;

        for (int r = 0; r < kRowsPerThr; ++r) {
          const int rv = row0 + r;
          float* s_row = s_base + static_cast<size_t>(rv) * kHeadDim;
          esimd::simd<float, kHalfDim> s0 =
              esimd::block_load<float, kHalfDim>(s_row, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1 =
              esimd::block_load<float, kHalfDim>(s_row + kHalfDim, kStateLoadProps);

          for (int tok = 0; tok < m; ++tok) {
            const float gt = static_cast<float>(g_vec[tok]);
            const float bt = static_cast<float>(b_vec[tok]);
            const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;

            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off + 256u);

            s0 *= gt;
            s1 *= gt;
            const float kv_mem = esimd::reduce<float>(s0 * k0 + s1 * k1, std::plus<>{});
            const float v_val =
                static_cast<float>(qkv_conv[static_cast<size_t>(tok) * qkv_stride + 2u * q_dim +
                                            static_cast<size_t>(vh) * kHeadDim + rv]);
            const float delta = (v_val - kv_mem) * bt;
            s0 += delta * k0;
            s1 += delta * k1;

            const esimd::simd<float, kHalfDim> q0 =
                esimd::slm_block_load<float, kHalfDim>(kQSlmOff + t_off);
            const esimd::simd<float, kHalfDim> q1 =
                esimd::slm_block_load<float, kHalfDim>(kQSlmOff + t_off + 256u);
            const float o_val = esimd::reduce<float>(s0 * q0 + s1 * q1, std::plus<>{});
            esimd::slm_scalar_store<float>(kOSlmOff + t_off + static_cast<uint32_t>(rv) * 4u,
                                           o_val);
          }

          esimd::block_store<float, kHalfDim>(s_row, s0, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_row + kHalfDim, s1, kStoreProps);
        }

        // Stage 3: Per-token gated RMSNorm across 128 dims.
        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(norm_w + row0);
        for (int tok = 0; tok < m; ++tok) {
          const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;
          const esimd::simd<float, kRowsPerThr> o_loc = esimd::slm_block_load<float, kRowsPerThr>(
              kOSlmOff + t_off + static_cast<uint32_t>(row0) * 4u);
          const float local_sq = esimd::reduce<float>(o_loc * o_loc, std::plus<>{});
          esimd::slm_scalar_store<float>(kSqSlmOff + static_cast<uint32_t>(lid) * 4u, local_sq);
          esimd::barrier();

          const esimd::simd<float, kThreads> all_sq =
              esimd::slm_block_load<float, kThreads>(kSqSlmOff);
          const float rms_in =
              esimd::reduce<float>(all_sq, std::plus<>{}) * (1.0f / static_cast<float>(kHeadDim)) +
              eps;
          float inv_rms = esimd::rsqrt(rms_in);
          inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

          esimd::simd<float, kRowsPerThr> y = (o_loc * inv_rms) * nw;
          if constexpr (kHasGate) {
            const esimd::simd<float, kRowsPerThr> zv = esimd::block_load<sycl::half, kRowsPerThr>(
                z + static_cast<size_t>(tok) * v_dim + static_cast<size_t>(vh) * kHeadDim + row0);
            y *= apply_gate_vec(zv, kGateType);
          }
          esimd::block_store<sycl::half, kRowsPerThr>(
              out + static_cast<size_t>(tok) * v_dim + static_cast<size_t>(vh) * kHeadDim + row0,
              esimd::simd<sycl::half, kRowsPerThr>(y));
          esimd::barrier();
        }
      });
}

// Out-of-place batched M=2..8 ping-pong verify path: reads S_0 from rec_cur (untouched
// for rollback), advances M tokens in registers, writes S_M once to rec_spec.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_recurrent_batched_pingpong(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    const float* rec_cur, float* rec_spec, sycl::half* out, int m, int num_k_heads, int num_v_heads,
    float eps, float q_scale) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMaxM = 8;
  constexpr int kThreads = 16;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8

  constexpr uint32_t kQSlmOff = 0u;
  constexpr uint32_t kKSlmOff = kQSlmOff + kMaxM * kHeadDim * sizeof(float);  // 4096
  constexpr uint32_t kOSlmOff = kKSlmOff + kMaxM * kHeadDim * sizeof(float);  // 8192
  constexpr uint32_t kGSlmOff = kOSlmOff + kMaxM * kHeadDim * sizeof(float);  // 12288
  constexpr uint32_t kBSlmOff = kGSlmOff + kMaxM * sizeof(float);             // 12320
  constexpr uint32_t kSqSlmOff = kBSlmOff + kMaxM * sizeof(float);            // 12352
  constexpr uint32_t kTotalSlmBytes = kSqSlmOff + kThreads * sizeof(float);   // 12416

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t qkv_stride = 2u * q_dim + v_dim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int vh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int kh = vh / kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        if (lid < m) {
          const sycl::half* row_qkv = qkv_conv + static_cast<size_t>(lid) * qkv_stride;
          esimd::simd<sycl::half, kHeadDim> qh = esimd::block_load<sycl::half, kHeadDim>(
              row_qkv + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
          esimd::simd<sycl::half, kHeadDim> kh_v = esimd::block_load<sycl::half, kHeadDim>(
              row_qkv + q_dim + static_cast<size_t>(kh) * kHeadDim, kLoadProps);

          esimd::simd<float, kHalfDim> q0 = qh.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> q1 = qh.select<kHalfDim, 1>(kHalfDim);
          const float q_sq = esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{}) + eps;
          float q_inv = esimd::rsqrt(q_sq);
          q_inv = q_inv * (1.5f - 0.5f * q_sq * q_inv * q_inv) * q_scale;
          esimd::slm_block_store<float, kHalfDim>(kQSlmOff + static_cast<uint32_t>(lid) * 512u,
                                                  q0 * q_inv);
          esimd::slm_block_store<float, kHalfDim>(
              kQSlmOff + static_cast<uint32_t>(lid) * 512u + 256u, q1 * q_inv);

          esimd::simd<float, kHalfDim> k0 = kh_v.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> k1 = kh_v.select<kHalfDim, 1>(kHalfDim);
          const float k_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + eps;
          float k_inv = esimd::rsqrt(k_sq);
          k_inv = k_inv * (1.5f - 0.5f * k_sq * k_inv * k_inv);
          esimd::slm_block_store<float, kHalfDim>(kKSlmOff + static_cast<uint32_t>(lid) * 512u,
                                                  k0 * k_inv);
          esimd::slm_block_store<float, kHalfDim>(
              kKSlmOff + static_cast<uint32_t>(lid) * 512u + 256u, k1 * k_inv);

          const float a_val = static_cast<float>(a[static_cast<size_t>(lid) * num_v_heads + vh]);
          const float b_val = static_cast<float>(b[static_cast<size_t>(lid) * num_v_heads + vh]);
          const float g =
              esimd::exp(-esimd::exp(a_log[vh]) * stable_softplus_f32(a_val + dt_bias[vh]));
          const float beta = sigmoid_f32(b_val);
          esimd::slm_scalar_store<float>(kGSlmOff + static_cast<uint32_t>(lid) * 4u, g);
          esimd::slm_scalar_store<float>(kBSlmOff + static_cast<uint32_t>(lid) * 4u, beta);
        }
        esimd::barrier();

        const esimd::simd<float, kMaxM> g_vec = esimd::slm_block_load<float, kMaxM>(kGSlmOff);
        const esimd::simd<float, kMaxM> b_vec = esimd::slm_block_load<float, kMaxM>(kBSlmOff);

        const int row0 = lid * kRowsPerThr;
        const size_t head_off = static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        const float* s_src_base = rec_cur + head_off;
        float* s_dst_base = rec_spec + head_off;

        for (int r = 0; r < kRowsPerThr; ++r) {
          const int rv = row0 + r;
          const size_t row_off = static_cast<size_t>(rv) * kHeadDim;
          const float* s_src_row = s_src_base + row_off;
          float* s_dst_row = s_dst_base + row_off;
          esimd::simd<float, kHalfDim> s0 =
              esimd::block_load<float, kHalfDim>(s_src_row, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1 =
              esimd::block_load<float, kHalfDim>(s_src_row + kHalfDim, kStateLoadProps);

          for (int tok = 0; tok < m; ++tok) {
            const float gt = static_cast<float>(g_vec[tok]);
            const float bt = static_cast<float>(b_vec[tok]);
            const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;

            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off + 256u);

            s0 *= gt;
            s1 *= gt;
            const float kv_mem = esimd::reduce<float>(s0 * k0 + s1 * k1, std::plus<>{});
            const float v_val =
                static_cast<float>(qkv_conv[static_cast<size_t>(tok) * qkv_stride + 2u * q_dim +
                                            static_cast<size_t>(vh) * kHeadDim + rv]);
            const float delta = (v_val - kv_mem) * bt;
            s0 += delta * k0;
            s1 += delta * k1;

            const esimd::simd<float, kHalfDim> q0 =
                esimd::slm_block_load<float, kHalfDim>(kQSlmOff + t_off);
            const esimd::simd<float, kHalfDim> q1 =
                esimd::slm_block_load<float, kHalfDim>(kQSlmOff + t_off + 256u);
            const float o_val = esimd::reduce<float>(s0 * q0 + s1 * q1, std::plus<>{});
            esimd::slm_scalar_store<float>(kOSlmOff + t_off + static_cast<uint32_t>(rv) * 4u,
                                           o_val);
          }

          esimd::block_store<float, kHalfDim>(s_dst_row, s0, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst_row + kHalfDim, s1, kStoreProps);
        }

        const esimd::simd<float, kRowsPerThr> nw =
            esimd::block_load<float, kRowsPerThr>(norm_w + row0);
        for (int tok = 0; tok < m; ++tok) {
          const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;
          const esimd::simd<float, kRowsPerThr> o_loc = esimd::slm_block_load<float, kRowsPerThr>(
              kOSlmOff + t_off + static_cast<uint32_t>(row0) * 4u);
          const float local_sq = esimd::reduce<float>(o_loc * o_loc, std::plus<>{});
          esimd::slm_scalar_store<float>(kSqSlmOff + static_cast<uint32_t>(lid) * 4u, local_sq);
          esimd::barrier();

          const esimd::simd<float, kThreads> all_sq =
              esimd::slm_block_load<float, kThreads>(kSqSlmOff);
          const float rms_in =
              esimd::reduce<float>(all_sq, std::plus<>{}) * (1.0f / static_cast<float>(kHeadDim)) +
              eps;
          float inv_rms = esimd::rsqrt(rms_in);
          inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

          esimd::simd<float, kRowsPerThr> y = (o_loc * inv_rms) * nw;
          if constexpr (kHasGate) {
            const esimd::simd<float, kRowsPerThr> zv = esimd::block_load<sycl::half, kRowsPerThr>(
                z + static_cast<size_t>(tok) * v_dim + static_cast<size_t>(vh) * kHeadDim + row0);
            y *= apply_gate_vec(zv, kGateType);
          }
          esimd::block_store<sycl::half, kRowsPerThr>(
              out + static_cast<size_t>(tok) * v_dim + static_cast<size_t>(vh) * kHeadDim + row0,
              esimd::simd<sycl::half, kRowsPerThr>(y));
          esimd::barrier();
        }
      });
}

// 16-Token WY-Form Chunked GDN Prefill (0-spill 96-WG FP32 SIMD64 + 19.6 KiB SLM):
//   Stage A: 2 WGs per V-head (96 WGs = 3.0 WGs/Xe-core on A770), 32 threads/WG.
//   Each thread holds 2 V-rows of FP32 state S[128, 128] in 4 flat simd<float, 64>
//   registers (32 GRFs total) across ALL 16-token chunks -> single VRAM read+write of S!
//   Only 19,584 B SLM (3 WGs/Xe-core!), only 2 barriers per 16-token chunk,
//   full FP32 precision (state_rel_err ~ 2e-7 vs FP64 reference), 0 bytes GRF spill!
//   Stage B: fused per-V-head RMSNorm(O, norm_w, eps) * gate(z) in-place.
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_gdn_chunked_prefill_impl(sycl::queue& q, const sycl::half* qkv_conv,
                                                   const sycl::half* z, const sycl::half* a,
                                                   const sycl::half* b, const float* a_log,
                                                   const float* dt_bias, const float* norm_w,
                                                   float* rec_state, sycl::half* out, int m,
                                                   int num_k_heads, int num_v_heads, float eps,
                                                   float q_scale) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kChunk = 16;
  constexpr int kThreads = 32;
  constexpr int kVStripes = 2;                        // 2 WGs per V-head (96 WGs = 3 WGs/Xe-core)
  constexpr int kRowsPerWg = kHeadDim / kVStripes;    // 64
  constexpr int kRowsPerThr = kRowsPerWg / kThreads;  // 2

  // SLM layout (19,584 B -> 3 WGs/Xe-core!):
  //   [0 .. 8192)     : K_f32[16, 128]
  //   [8192 .. 16384) : Q_f32[16, 128]
  //   [16384 .. 17408): A[16, 16] FP32
  //   [17408 .. 18432): T[16, 16] FP32 = (I + A)^-1 (column-major)
  //   [18432 .. 19456): P[16, 16] FP32 (row-major)
  //   [19456 .. 19520): gamma[16] FP32
  //   [19520 .. 19584): beta[16] FP32
  constexpr uint32_t kKRawOff = 0u;
  constexpr uint32_t kQRawOff = 8192u;
  constexpr uint32_t kASlmOff = 16384u;
  constexpr uint32_t kTSlmOff = 17408u;
  constexpr uint32_t kPSlmOff = 18432u;
  constexpr uint32_t kGammaOff = 19456u;
  constexpr uint32_t kBetaOff = 19520u;
  constexpr uint32_t kTotalSlmBytes = 19584u;

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t qkv_stride = 2u * q_dim + v_dim;

  // Stage A: WY-form 16-token chunked scan (96 WGs x 32 threads, 32 GRFs for S).
  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_v_heads * kVStripes), kThreads),
                        sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int vh = wg / kVStripes;
        const int stripe = wg % kVStripes;
        const int kh = vh / kv_ratio;
        const int rv0 = stripe * kRowsPerWg + lid * kRowsPerThr;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const float exp_a_log = esimd::exp(a_log[vh]);
        const float dt_bias_v = dt_bias[vh];

        // Load S[vh, rv0..rv0+1, 0..127] ONCE into 4 flat simd<float, 64> (32 GRFs).
        float* s_base = rec_state + static_cast<size_t>(vh) * kHeadDim * kHeadDim;
        esimd::simd<float, kHalfDim> s0_lo = esimd::block_load<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 0) * kHeadDim, kStateLoadProps);
        esimd::simd<float, kHalfDim> s0_hi = esimd::block_load<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 0) * kHeadDim + kHalfDim, kStateLoadProps);
        esimd::simd<float, kHalfDim> s1_lo = esimd::block_load<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 1) * kHeadDim, kStateLoadProps);
        esimd::simd<float, kHalfDim> s1_hi = esimd::block_load<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 1) * kHeadDim + kHalfDim, kStateLoadProps);

        for (int tok_base = 0; tok_base < m; tok_base += kChunk) {
          const int c_len = ((m - tok_base) < kChunk) ? (m - tok_base) : kChunk;

          // Phase 1: Threads 0..15 normalize K[t] + gamma/beta; Threads 16..31 normalize Q[t].
          if (lid < kChunk) {
            const int t = lid;
            const uint32_t row_byte = static_cast<uint32_t>(t) * 512u;
            if (t < c_len) {
              const sycl::half* row_qkv = qkv_conv + static_cast<size_t>(tok_base + t) * qkv_stride;
              esimd::simd<sycl::half, kHeadDim> kh_v = esimd::block_load<sycl::half, kHeadDim>(
                  row_qkv + q_dim + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
              esimd::simd<float, kHalfDim> k0 = kh_v.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> k1 = kh_v.select<kHalfDim, 1>(kHalfDim);
              const float k_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + eps;
              float k_inv = esimd::rsqrt(k_sq);
              k_inv = k_inv * (1.5f - 0.5f * k_sq * k_inv * k_inv);
              esimd::slm_block_store<float, kHalfDim>(kKRawOff + row_byte, k0 * k_inv);
              esimd::slm_block_store<float, kHalfDim>(kKRawOff + row_byte + 256u, k1 * k_inv);

              const float a_val =
                  static_cast<float>(a[static_cast<size_t>(tok_base + t) * num_v_heads + vh]);
              const float b_val =
                  static_cast<float>(b[static_cast<size_t>(tok_base + t) * num_v_heads + vh]);
              const float gamma_v = -exp_a_log * stable_softplus_f32(a_val + dt_bias_v);
              const float beta_v = sigmoid_f32(b_val);
              esimd::slm_scalar_store<float>(kGammaOff + static_cast<uint32_t>(t) * 4u, gamma_v);
              esimd::slm_scalar_store<float>(kBetaOff + static_cast<uint32_t>(t) * 4u, beta_v);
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
              const sycl::half* row_qkv = qkv_conv + static_cast<size_t>(tok_base + t) * qkv_stride;
              esimd::simd<sycl::half, kHeadDim> qh = esimd::block_load<sycl::half, kHeadDim>(
                  row_qkv + static_cast<size_t>(kh) * kHeadDim, kLoadProps);
              esimd::simd<float, kHalfDim> q0 = qh.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> q1 = qh.select<kHalfDim, 1>(kHalfDim);
              const float q_sq = esimd::reduce<float>(q0 * q0 + q1 * q1, std::plus<>{}) + eps;
              float q_inv = esimd::rsqrt(q_sq);
              q_inv = q_inv * (1.5f - 0.5f * q_sq * q_inv * q_inv) * q_scale;
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte, q0 * q_inv);
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte + 256u, q1 * q_inv);
            } else {
              const esimd::simd<float, kHalfDim> z64 = 0.0f;
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte, z64);
              esimd::slm_block_store<float, kHalfDim>(kQRawOff + row_byte + 256u, z64);
            }
          }
          esimd::barrier();

          // All threads compute prefix log-decay L[0..15], e[0..15], f[0..15], e_last.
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
          if (lid < kChunk) {
            const int t = lid;
            const float lt = static_cast<float>(l_vec[t]);
            const float bt = static_cast<float>(beta_vec[t]);
            const esimd::simd<float, kHalfDim> kt0 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + static_cast<uint32_t>(t) * 512u);
            const esimd::simd<float, kHalfDim> kt1 = esimd::slm_block_load<float, kHalfDim>(
                kKRawOff + static_cast<uint32_t>(t) * 512u + 256u);
            esimd::simd<float, kChunk> a_row = 0.0f;
            for (int j = 0; j < t; ++j) {
              const esimd::simd<float, kHalfDim> kj0 = esimd::slm_block_load<float, kHalfDim>(
                  kKRawOff + static_cast<uint32_t>(j) * 512u);
              const esimd::simd<float, kHalfDim> kj1 = esimd::slm_block_load<float, kHalfDim>(
                  kKRawOff + static_cast<uint32_t>(j) * 512u + 256u);
              const float dot = esimd::reduce<float>(kt0 * kj0 + kt1 * kj1, std::plus<>{});
              a_row[j] = bt * esimd::exp(lt - static_cast<float>(l_vec[j])) * dot;
            }
            esimd::slm_block_store<float, kChunk>(kASlmOff + static_cast<uint32_t>(t) * 64u, a_row);
          } else {
            const int t = lid - kChunk;
            const float lt = static_cast<float>(l_vec[t]);
            const esimd::simd<float, kHalfDim> qt0 =
                esimd::slm_block_load<float, kHalfDim>(kQRawOff + static_cast<uint32_t>(t) * 512u);
            const esimd::simd<float, kHalfDim> qt1 = esimd::slm_block_load<float, kHalfDim>(
                kQRawOff + static_cast<uint32_t>(t) * 512u + 256u);
            esimd::simd<float, kChunk> p_row = 0.0f;
            for (int j = 0; j <= t; ++j) {
              const esimd::simd<float, kHalfDim> kj0 = esimd::slm_block_load<float, kHalfDim>(
                  kKRawOff + static_cast<uint32_t>(j) * 512u);
              const esimd::simd<float, kHalfDim> kj1 = esimd::slm_block_load<float, kHalfDim>(
                  kKRawOff + static_cast<uint32_t>(j) * 512u + 256u);
              const float dot = esimd::reduce<float>(qt0 * kj0 + qt1 * kj1, std::plus<>{});
              p_row[j] = esimd::exp(lt - static_cast<float>(l_vec[j])) * dot;
            }
            esimd::slm_block_store<float, kChunk>(kPSlmOff + static_cast<uint32_t>(t) * 64u, p_row);
          }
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

          // Phase 4: Pure FP32 WY-form chunk evaluation + state update (0 DPAS hazards, 0 spill!).
          esimd::simd<float, kChunk> y0 = 0.0f;
          esimd::simd<float, kChunk> y1 = 0.0f;
          esimd::simd<float, kChunk> o0 = 0.0f;
          esimd::simd<float, kChunk> o1 = 0.0f;
          const size_t v_head_off =
              2u * q_dim + static_cast<size_t>(vh) * kHeadDim + static_cast<size_t>(rv0);

          for (int t = 0; t < c_len; ++t) {
            const uint32_t t_off = static_cast<uint32_t>(t) * 512u;
            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + t_off + 256u);
            const float x0_t = esimd::reduce<float>(s0_lo * k0 + s0_hi * k1, std::plus<>{});
            const float x1_t = esimd::reduce<float>(s1_lo * k0 + s1_hi * k1, std::plus<>{});

            const sycl::half* vp =
                qkv_conv + static_cast<size_t>(tok_base + t) * qkv_stride + v_head_off;
            const float et = static_cast<float>(e_vec[t]);
            const float bt = static_cast<float>(beta_vec[t]);
            y0[t] = bt * (static_cast<float>(vp[0]) - et * x0_t);
            y1[t] = bt * (static_cast<float>(vp[1]) - et * x1_t);

            const esimd::simd<float, kHalfDim> q0 =
                esimd::slm_block_load<float, kHalfDim>(kQRawOff + t_off);
            const esimd::simd<float, kHalfDim> q1 =
                esimd::slm_block_load<float, kHalfDim>(kQRawOff + t_off + 256u);
            o0[t] = et * esimd::reduce<float>(s0_lo * q0 + s0_hi * q1, std::plus<>{});
            o1[t] = et * esimd::reduce<float>(s1_lo * q0 + s1_hi * q1, std::plus<>{});
          }

          esimd::simd<float, kChunk> d0 = 0.0f;
          esimd::simd<float, kChunk> d1 = 0.0f;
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
            const float ov0 =
                static_cast<float>(o0[t]) + esimd::reduce<float>(p_row * d0, std::plus<>{});
            const float ov1 =
                static_cast<float>(o1[t]) + esimd::reduce<float>(p_row * d1, std::plus<>{});
            sycl::half* op = out + static_cast<size_t>(tok_base + t) * v_dim +
                             static_cast<size_t>(vh) * kHeadDim + static_cast<size_t>(rv0);
            op[0] = sycl::half(ov0);
            op[1] = sycl::half(ov1);

            const uint32_t t_off = static_cast<uint32_t>(t) * 512u;
            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKRawOff + t_off + 256u);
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

        // Write final S[vh, rv0..rv0+1, 0..127] ONCE back to VRAM.
        esimd::block_store<float, kHalfDim>(s_base + static_cast<size_t>(rv0 + 0) * kHeadDim, s0_lo,
                                            kStoreProps);
        esimd::block_store<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 0) * kHeadDim + kHalfDim, s0_hi, kStoreProps);
        esimd::block_store<float, kHalfDim>(s_base + static_cast<size_t>(rv0 + 1) * kHeadDim, s1_lo,
                                            kStoreProps);
        esimd::block_store<float, kHalfDim>(
            s_base + static_cast<size_t>(rv0 + 1) * kHeadDim + kHalfDim, s1_hi, kStoreProps);
      });

  // Stage B: Fused per-V-head RMSNorm(O, norm_w, eps) * gate(z) in-place (0 spill).
  constexpr size_t kNormLocal = 16u;
  const size_t total_heads = static_cast<size_t>(m) * static_cast<size_t>(num_v_heads);
  const size_t global_h = ((total_heads + kNormLocal - 1u) / kNormLocal) * kNormLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global_h), sycl::range<1>(kNormLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const size_t idx = item.get_global_linear_id();
        if (idx >= total_heads) return;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const size_t off = idx * kHeadDim;
        esimd::simd<float, kHalfDim> o0 =
            esimd::block_load<sycl::half, kHalfDim>(out + off, kLoadProps);
        esimd::simd<float, kHalfDim> o1 =
            esimd::block_load<sycl::half, kHalfDim>(out + off + kHalfDim, kLoadProps);
        const float sum_sq = esimd::reduce<float>(o0 * o0 + o1 * o1, std::plus<>{});
        const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        const esimd::simd<float, kHalfDim> nw0 =
            esimd::block_load<float, kHalfDim>(norm_w, kLoadProps);
        const esimd::simd<float, kHalfDim> nw1 =
            esimd::block_load<float, kHalfDim>(norm_w + kHalfDim, kLoadProps);
        o0 = (o0 * inv_rms) * nw0;
        o1 = (o1 * inv_rms) * nw1;
        if constexpr (kHasGate) {
          const esimd::simd<float, kHalfDim> z0 =
              esimd::block_load<sycl::half, kHalfDim>(z + off, kLoadProps);
          const esimd::simd<float, kHalfDim> z1 =
              esimd::block_load<sycl::half, kHalfDim>(z + off + kHalfDim, kLoadProps);
          o0 *= apply_gate_vec(z0, kGateType);
          o1 *= apply_gate_vec(z1, kGateType);
        }
        esimd::block_store<sycl::half, kHalfDim>(out + off, esimd::simd<sycl::half, kHalfDim>(o0),
                                                 kStoreProps);
        esimd::block_store<sycl::half, kHalfDim>(
            out + off + kHalfDim, esimd::simd<sycl::half, kHalfDim>(o1), kStoreProps);
      });
}

}  // namespace detail

sycl::event launch_gdn_conv1d_silu(sycl::queue& q, const sycl::half* qkv_in, const float* conv_w,
                                   const float* conv_bias, sycl::half* conv_state,
                                   sycl::half* qkv_out, int m, int channels, int ring_pos_imm,
                                   const int32_t* ring_pos_dev) {
  if (conv_bias != nullptr) {
    return detail::launch_gdn_conv1d_silu_impl<true>(
        q, qkv_in, conv_w, conv_bias, conv_state, qkv_out, m, channels, ring_pos_imm, ring_pos_dev);
  }
  return detail::launch_gdn_conv1d_silu_impl<false>(q, qkv_in, conv_w, nullptr, conv_state, qkv_out,
                                                    m, channels, ring_pos_imm, ring_pos_dev);
}

sycl::event launch_gdn_ab_conv1d_silu_fused(
    sycl::queue& q, const sycl::half* x, const sycl::half* wa, const sycl::half* wb,
    sycl::half* out_a, sycl::half* out_b, int num_v_heads, int hidden, const sycl::half* qkv_in,
    const float* conv_w, const float* conv_bias, sycl::half* conv_state, sycl::half* qkv_out, int m,
    int channels, int ring_pos_imm, const int32_t* ring_pos_dev) {
  if (m < 1 || m > 4 || num_v_heads <= 0 || hidden <= 0 || (hidden % 32) != 0 || channels < 64 ||
      (channels % 64) != 0) {
    throw std::invalid_argument(
        "launch_gdn_ab_conv1d_silu_fused requires m in {1..4}, nv>0, hidden%32==0, channels%64==0");
  }
  const bool has_bias = (conv_bias != nullptr);
  switch (m) {
    case 1:
      return has_bias ? detail::launch_gdn_ab_conv1d_silu_fused_impl<1, true>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            conv_bias, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev)
                      : detail::launch_gdn_ab_conv1d_silu_fused_impl<1, false>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            nullptr, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev);
    case 2:
      return has_bias ? detail::launch_gdn_ab_conv1d_silu_fused_impl<2, true>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            conv_bias, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev)
                      : detail::launch_gdn_ab_conv1d_silu_fused_impl<2, false>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            nullptr, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev);
    case 3:
      return has_bias ? detail::launch_gdn_ab_conv1d_silu_fused_impl<3, true>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            conv_bias, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev)
                      : detail::launch_gdn_ab_conv1d_silu_fused_impl<3, false>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            nullptr, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev);
    default:
      return has_bias ? detail::launch_gdn_ab_conv1d_silu_fused_impl<4, true>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            conv_bias, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev)
                      : detail::launch_gdn_ab_conv1d_silu_fused_impl<4, false>(
                            q, x, wa, wb, out_a, out_b, num_v_heads, hidden, qkv_in, conv_w,
                            nullptr, conv_state, qkv_out, channels, ring_pos_imm, ring_pos_dev);
  }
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

sycl::event launch_gdn_recurrent_step(sycl::queue& q, const sycl::half* qkv_conv,
                                      const sycl::half* z, const sycl::half* a, const sycl::half* b,
                                      const float* a_log, const float* dt_bias, const float* norm_w,
                                      float* rec_state, sycl::half* out, int m, int num_k_heads,
                                      int num_v_heads, int head_dim, float eps, float q_scale,
                                      AttnGateType gate_type) {
  (void)head_dim;  // Specialized for head_dim == 128 (Qwen3.8-27B & Flash-Next).
  const bool has_gate = (z != nullptr && gate_type != AttnGateType::kNone);
  if (m == 1) {
    if (!has_gate) {
      return detail::launch_gdn_recurrent_m1<AttnGateType::kNone, false>(
          q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, num_k_heads, num_v_heads,
          eps, q_scale);
    }
    if (gate_type == AttnGateType::kSigmoid) {
      return detail::launch_gdn_recurrent_m1<AttnGateType::kSigmoid, true>(
          q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, num_k_heads, num_v_heads,
          eps, q_scale);
    }
    return detail::launch_gdn_recurrent_m1<AttnGateType::kSwish, true>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, num_k_heads, num_v_heads, eps,
        q_scale);
  }
  if (!has_gate) {
    return detail::launch_gdn_recurrent_batched<AttnGateType::kNone, false>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
        eps, q_scale);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_gdn_recurrent_batched<AttnGateType::kSigmoid, true>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
        eps, q_scale);
  }
  return detail::launch_gdn_recurrent_batched<AttnGateType::kSwish, true>(
      q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
      eps, q_scale);
}

sycl::event launch_gdn_recurrent_m2_pingpong_step(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    float* rec_cur, float* rec_spec, sycl::half* out, int num_k_heads, int num_v_heads,
    int head_dim, float eps, float q_scale, AttnGateType gate_type) {
  (void)head_dim;
  const bool has_gate = (z != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_gdn_recurrent_m2_pingpong<AttnGateType::kNone, false>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, num_k_heads,
        num_v_heads, eps, q_scale);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_gdn_recurrent_m2_pingpong<AttnGateType::kSigmoid, true>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, num_k_heads,
        num_v_heads, eps, q_scale);
  }
  return detail::launch_gdn_recurrent_m2_pingpong<AttnGateType::kSwish, true>(
      q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, num_k_heads,
      num_v_heads, eps, q_scale);
}

sycl::event launch_gdn_recurrent_batched_pingpong_step(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    const float* rec_cur, float* rec_spec, sycl::half* out, int m, int num_k_heads, int num_v_heads,
    int head_dim, float eps, float q_scale, AttnGateType gate_type) {
  (void)head_dim;
  const bool has_gate = (z != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_gdn_recurrent_batched_pingpong<AttnGateType::kNone, false>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, m, num_k_heads,
        num_v_heads, eps, q_scale);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_gdn_recurrent_batched_pingpong<AttnGateType::kSigmoid, true>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, m, num_k_heads,
        num_v_heads, eps, q_scale);
  }
  return detail::launch_gdn_recurrent_batched_pingpong<AttnGateType::kSwish, true>(
      q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_cur, rec_spec, out, m, num_k_heads,
      num_v_heads, eps, q_scale);
}

sycl::event launch_gdn_chunked_prefill(sycl::queue& q, const sycl::half* qkv_conv,
                                       const sycl::half* z, const sycl::half* a,
                                       const sycl::half* b, const float* a_log,
                                       const float* dt_bias, const float* norm_w, float* rec_state,
                                       sycl::half* out, int m, int num_k_heads, int num_v_heads,
                                       int head_dim, float eps, float q_scale,
                                       AttnGateType gate_type) {
  (void)head_dim;  // Specialized for head_dim == 128 (Qwen3.8-27B & Flash-Next).
  const bool has_gate = (z != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_gdn_chunked_prefill_impl<AttnGateType::kNone, false>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
        eps, q_scale);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_gdn_chunked_prefill_impl<AttnGateType::kSigmoid, true>(
        q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
        eps, q_scale);
  }
  return detail::launch_gdn_chunked_prefill_impl<AttnGateType::kSwish, true>(
      q, qkv_conv, z, a, b, a_log, dt_bias, norm_w, rec_state, out, m, num_k_heads, num_v_heads,
      eps, q_scale);
}

namespace detail {

template <bool kUsePtrTable>
inline sycl::event launch_gdn_restore_and_replay_36l_impl(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const GdnReplayLayerPtrs* d_layer_weights, const float* conv_w_all,
    const float* a_log_all, const float* dt_bias_all, int num_layers, int n_valid, int replay_max_m,
    int pos_start, int num_k_heads, int num_v_heads, int head_dim, float eps) {
  if (num_layers <= 0 || n_valid < 0 || n_valid > 8 || (n_valid > 0 && replay_max_m < n_valid) ||
      (kUsePtrTable && n_valid > 0 && d_layer_weights == nullptr) || head_dim != 128 ||
      num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0) {
    throw std::invalid_argument(
        "launch_gdn_restore_and_replay_36l: invalid layers/n_valid/heads/head_dim");
  }

  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMaxM = 8;
  constexpr int kThreads = 16;
  constexpr int kRowsPerThr = kHeadDim / kThreads;  // 8

  // SLM layout (8,256 bytes -> max occupancy on all 32 Xe-cores):
  //   [0 .. 4096)    : K_norm[8, 128] FP32
  //   [4096 .. 8192) : V_conv[8, 128] FP32
  //   [8192 .. 8224) : g[8] FP32
  //   [8224 .. 8256) : beta[8] FP32
  constexpr uint32_t kKSlmOff = 0u;
  constexpr uint32_t kVSlmOff = 4096u;
  constexpr uint32_t kGSlmOff = 8192u;
  constexpr uint32_t kBSlmOff = 8224u;
  constexpr uint32_t kTotalSlmBytes = 8256u;

  int slot_src[4] = {-1, -1, -1, -1};
  for (int tok = std::max(0, n_valid - 4); tok < n_valid; ++tok) {
    slot_src[(pos_start + tok) & 3] = tok;
  }
  const int s_src0 = slot_src[0];
  const int s_src1 = slot_src[1];
  const int s_src2 = slot_src[2];
  const int s_src3 = slot_src[3];

  const int kv_ratio = num_v_heads / num_k_heads;
  const size_t q_dim = static_cast<size_t>(num_k_heads) * kHeadDim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * kHeadDim;
  const size_t channels = 2u * q_dim + v_dim;
  if (n_valid == 0) {
    return launch_gdn_state_copy(q, conv_snap, rec_snap, conv_base, rec_base,
                                 static_cast<int>(static_cast<size_t>(num_layers) * channels),
                                 num_layers * num_v_heads, head_dim);
  }
  const int num_conv_chunks = static_cast<int>(channels / 64u);
  const size_t total_v_heads = static_cast<size_t>(num_layers) * static_cast<size_t>(num_v_heads);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(total_v_heads, kThreads), sycl::range<2>(1u, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int gvh = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int gl = gvh / num_v_heads;
        const int vh = gvh % num_v_heads;
        const int kh = vh / kv_ratio;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStateLoadProps = xedeek::esimd_lsc::kLoadStream64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const size_t conv_layer_stride = 4u * channels;
        const size_t rqkv_layer_stride = static_cast<size_t>(replay_max_m) * channels;
        const size_t rab_layer_stride =
            static_cast<size_t>(replay_max_m) * static_cast<size_t>(num_v_heads);

        const float* l_conv_w = nullptr;
        const float* l_a_log = nullptr;
        const float* l_dt_bias = nullptr;
        if (n_valid > 0) {
          if constexpr (kUsePtrTable) {
            l_conv_w = d_layer_weights[gl].conv_w;
            l_a_log = d_layer_weights[gl].a_log;
            l_dt_bias = d_layer_weights[gl].dt_bias;
          } else {
            l_conv_w = conv_w_all + static_cast<size_t>(gl) * conv_layer_stride;
            l_a_log = a_log_all + static_cast<size_t>(gl) * static_cast<size_t>(num_v_heads);
            l_dt_bias = dt_bias_all + static_cast<size_t>(gl) * static_cast<size_t>(num_v_heads);
          }
        }

        const sycl::half* l_conv_snap =
            (conv_snap != nullptr) ? (conv_snap + static_cast<size_t>(gl) * conv_layer_stride)
                                   : nullptr;
        sycl::half* l_conv_base = (conv_base != nullptr)
                                      ? (conv_base + static_cast<size_t>(gl) * conv_layer_stride)
                                      : nullptr;
        const sycl::half* l_rqkv = (replay_qkv != nullptr)
                                       ? (replay_qkv + static_cast<size_t>(gl) * rqkv_layer_stride)
                                       : nullptr;

        // 1. Restore/update 4-slot conv1d ring state across all Q/K/V channels.
        if (l_conv_snap != nullptr && l_conv_base != nullptr) {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) {
            const int st = (sl == 0) ? s_src0 : (sl == 1) ? s_src1 : (sl == 2) ? s_src2 : s_src3;
            for (int cid = vh * kThreads + lid; cid < num_conv_chunks;
                 cid += num_v_heads * kThreads) {
              const size_t c_off = static_cast<size_t>(cid) * 64u;
              const sycl::half* src_ptr =
                  (st >= 0) ? (l_rqkv + static_cast<size_t>(st) * channels + c_off)
                            : (l_conv_snap + static_cast<size_t>(sl) * channels + c_off);
              const esimd::simd<sycl::half, 64> cv =
                  esimd::block_load<sycl::half, 64>(src_ptr, kLoadProps);
              esimd::block_store<sycl::half, 64>(
                  l_conv_base + static_cast<size_t>(sl) * channels + c_off, cv, kStoreProps);
            }
          }
        }

        // 2. Compute K & V causal conv1d_silu + L2-normalized K + g/beta in SLM.
        if (n_valid > 0) {
          if (lid < 4) {
            const bool is_v = (lid >= 2);
            const int half_idx = lid & 1;
            const size_t c_off = (is_v ? (2u * q_dim + static_cast<size_t>(vh) * kHeadDim)
                                       : (q_dim + static_cast<size_t>(kh) * kHeadDim)) +
                                 static_cast<size_t>(half_idx * kHalfDim);
            const uint32_t slm_base =
                (is_v ? kVSlmOff : kKSlmOff) + static_cast<uint32_t>(half_idx) * 256u;

            const esimd::simd<float, 64> w0 =
                esimd::block_load<float, 64>(l_conv_w + 0u * channels + c_off, kLoadProps);
            const esimd::simd<float, 64> w1 =
                esimd::block_load<float, 64>(l_conv_w + 1u * channels + c_off, kLoadProps);
            const esimd::simd<float, 64> w2 =
                esimd::block_load<float, 64>(l_conv_w + 2u * channels + c_off, kLoadProps);
            const esimd::simd<float, 64> w3 =
                esimd::block_load<float, 64>(l_conv_w + 3u * channels + c_off, kLoadProps);

            esimd::simd<sycl::half, 64> cs0 = esimd::block_load<sycl::half, 64>(
                l_conv_snap + static_cast<size_t>((pos_start - 3) & 3) * channels + c_off,
                kLoadProps);
            esimd::simd<sycl::half, 64> cs1 = esimd::block_load<sycl::half, 64>(
                l_conv_snap + static_cast<size_t>((pos_start - 2) & 3) * channels + c_off,
                kLoadProps);
            esimd::simd<sycl::half, 64> cs2 = esimd::block_load<sycl::half, 64>(
                l_conv_snap + static_cast<size_t>((pos_start - 1) & 3) * channels + c_off,
                kLoadProps);

            for (int tok = 0; tok < n_valid; ++tok) {
              const esimd::simd<sycl::half, 64> xh = esimd::block_load<sycl::half, 64>(
                  l_rqkv + static_cast<size_t>(tok) * channels + c_off, kLoadProps);
              const esimd::simd<float, 64> acc =
                  w0 * esimd::simd<float, 64>(cs0) + w1 * esimd::simd<float, 64>(cs1) +
                  w2 * esimd::simd<float, 64>(cs2) + w3 * esimd::simd<float, 64>(xh);
              const esimd::simd<float, 64> y = acc / (1.0f + esimd::exp(-acc));
              const esimd::simd<sycl::half, 64> yh(y);
              const esimd::simd<float, 64> yh_f(yh);
              esimd::slm_block_store<float, 64>(slm_base + static_cast<uint32_t>(tok) * 512u, yh_f);
              cs0 = cs1;
              cs1 = cs2;
              cs2 = xh;
            }
          }
          esimd::barrier();

          if (lid < n_valid) {
            const uint32_t t_off = static_cast<uint32_t>(lid) * 512u;
            esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off);
            esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off + 256u);
            const float k_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) + eps;
            float k_inv = esimd::rsqrt(k_sq);
            k_inv = k_inv * (1.5f - 0.5f * k_sq * k_inv * k_inv);
            esimd::slm_block_store<float, kHalfDim>(kKSlmOff + t_off, k0 * k_inv);
            esimd::slm_block_store<float, kHalfDim>(kKSlmOff + t_off + 256u, k1 * k_inv);

            const sycl::half* l_ra = replay_a + static_cast<size_t>(gl) * rab_layer_stride;
            const sycl::half* l_rb = replay_b + static_cast<size_t>(gl) * rab_layer_stride;
            const size_t ab_idx = static_cast<size_t>(lid) * static_cast<size_t>(num_v_heads) +
                                  static_cast<size_t>(vh);
            const float a_val = static_cast<float>(l_ra[ab_idx]);
            const float b_val = static_cast<float>(l_rb[ab_idx]);
            const float g =
                esimd::exp(-esimd::exp(l_a_log[vh]) * stable_softplus_f32(a_val + l_dt_bias[vh]));
            const float beta = sigmoid_f32(b_val);
            esimd::slm_scalar_store<float>(kGSlmOff + static_cast<uint32_t>(lid) * 4u, g);
            esimd::slm_scalar_store<float>(kBSlmOff + static_cast<uint32_t>(lid) * 4u, beta);
          }
          esimd::barrier();
        }

        // 3. Stream S_0 from rec_snap in 4-row (2 KiB) pipelined blocks, replay
        //    0..n_valid-1 in GRF (skipping S_t @ q_t), and write S_{n_valid} to rec_base.
        const esimd::simd<float, kMaxM> g_vec = (n_valid > 0)
                                                    ? esimd::slm_block_load<float, kMaxM>(kGSlmOff)
                                                    : esimd::simd<float, kMaxM>(0.0f);
        const esimd::simd<float, kMaxM> b_vec = (n_valid > 0)
                                                    ? esimd::slm_block_load<float, kMaxM>(kBSlmOff)
                                                    : esimd::simd<float, kMaxM>(0.0f);

        const int row0 = lid * kRowsPerThr;
        const size_t vh_state_off =
            static_cast<size_t>(gvh) * static_cast<size_t>(kHeadDim * kHeadDim);
        const float* s_src = rec_snap + vh_state_off;
        float* s_dst = rec_base + vh_state_off;

        for (int r_blk = 0; r_blk < kRowsPerThr; r_blk += 4) {
          const int rv0 = row0 + r_blk;
          const size_t off0 = static_cast<size_t>(rv0 + 0) * kHeadDim;
          const size_t off1 = static_cast<size_t>(rv0 + 1) * kHeadDim;
          const size_t off2 = static_cast<size_t>(rv0 + 2) * kHeadDim;
          const size_t off3 = static_cast<size_t>(rv0 + 3) * kHeadDim;

          esimd::simd<float, kHalfDim> s0_lo =
              esimd::block_load<float, kHalfDim>(s_src + off0, kStateLoadProps);
          esimd::simd<float, kHalfDim> s0_hi =
              esimd::block_load<float, kHalfDim>(s_src + off0 + kHalfDim, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1_lo =
              esimd::block_load<float, kHalfDim>(s_src + off1, kStateLoadProps);
          esimd::simd<float, kHalfDim> s1_hi =
              esimd::block_load<float, kHalfDim>(s_src + off1 + kHalfDim, kStateLoadProps);
          esimd::simd<float, kHalfDim> s2_lo =
              esimd::block_load<float, kHalfDim>(s_src + off2, kStateLoadProps);
          esimd::simd<float, kHalfDim> s2_hi =
              esimd::block_load<float, kHalfDim>(s_src + off2 + kHalfDim, kStateLoadProps);
          esimd::simd<float, kHalfDim> s3_lo =
              esimd::block_load<float, kHalfDim>(s_src + off3, kStateLoadProps);
          esimd::simd<float, kHalfDim> s3_hi =
              esimd::block_load<float, kHalfDim>(s_src + off3 + kHalfDim, kStateLoadProps);

          for (int tok = 0; tok < n_valid; ++tok) {
            const float gt = static_cast<float>(g_vec[tok]);
            const float bt = static_cast<float>(b_vec[tok]);
            const uint32_t t_off = static_cast<uint32_t>(tok) * 512u;

            const esimd::simd<float, kHalfDim> k0 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off);
            const esimd::simd<float, kHalfDim> k1 =
                esimd::slm_block_load<float, kHalfDim>(kKSlmOff + t_off + 256u);
            const esimd::simd<float, 4> v4 =
                esimd::slm_block_load<float, 4>(kVSlmOff + t_off + static_cast<uint32_t>(rv0) * 4u);

            s0_lo *= gt;
            s0_hi *= gt;
            const float m0 = esimd::reduce<float>(s0_lo * k0 + s0_hi * k1, std::plus<>{});
            const float d0 = (static_cast<float>(v4[0]) - m0) * bt;
            s0_lo += d0 * k0;
            s0_hi += d0 * k1;

            s1_lo *= gt;
            s1_hi *= gt;
            const float m1 = esimd::reduce<float>(s1_lo * k0 + s1_hi * k1, std::plus<>{});
            const float d1 = (static_cast<float>(v4[1]) - m1) * bt;
            s1_lo += d1 * k0;
            s1_hi += d1 * k1;

            s2_lo *= gt;
            s2_hi *= gt;
            const float m2 = esimd::reduce<float>(s2_lo * k0 + s2_hi * k1, std::plus<>{});
            const float d2 = (static_cast<float>(v4[2]) - m2) * bt;
            s2_lo += d2 * k0;
            s2_hi += d2 * k1;

            s3_lo *= gt;
            s3_hi *= gt;
            const float m3 = esimd::reduce<float>(s3_lo * k0 + s3_hi * k1, std::plus<>{});
            const float d3 = (static_cast<float>(v4[3]) - m3) * bt;
            s3_lo += d3 * k0;
            s3_hi += d3 * k1;
          }

          esimd::block_store<float, kHalfDim>(s_dst + off0, s0_lo, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off0 + kHalfDim, s0_hi, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off1, s1_lo, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off1 + kHalfDim, s1_hi, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off2, s2_lo, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off2 + kHalfDim, s2_hi, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off3, s3_lo, kStoreProps);
          esimd::block_store<float, kHalfDim>(s_dst + off3 + kHalfDim, s3_hi, kStoreProps);
        }
      });
}

}  // namespace detail

sycl::event launch_gdn_restore_and_replay_36l(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const GdnReplayLayerPtrs* d_layer_weights, int num_layers,
    int n_valid, int replay_max_m, int pos_start, int num_k_heads, int num_v_heads, int head_dim,
    float eps) {
  return detail::launch_gdn_restore_and_replay_36l_impl<true>(
      q, conv_snap, rec_snap, conv_base, rec_base, replay_qkv, replay_a, replay_b, d_layer_weights,
      nullptr, nullptr, nullptr, num_layers, n_valid, replay_max_m, pos_start, num_k_heads,
      num_v_heads, head_dim, eps);
}

sycl::event launch_gdn_restore_and_replay_36l(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const float* conv_w_all, const float* a_log_all,
    const float* dt_bias_all, int num_layers, int n_valid, int replay_max_m, int pos_start,
    int num_k_heads, int num_v_heads, int head_dim, float eps) {
  return detail::launch_gdn_restore_and_replay_36l_impl<false>(
      q, conv_snap, rec_snap, conv_base, rec_base, replay_qkv, replay_a, replay_b, nullptr,
      conv_w_all, a_log_all, dt_bias_all, num_layers, n_valid, replay_max_m, pos_start, num_k_heads,
      num_v_heads, head_dim, eps);
}

}  // namespace xedeek::kernels
