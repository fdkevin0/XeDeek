#pragma once

// Kernel 11: Real Layer-1 PLE gate + RMSNorm + dilated-3 Conv1D + residual add.

#include "kernels/esimd_hc.hpp"

namespace xedeek {

// ---------------------------------------------------------------------------
// Kernel 11: Real Layer-1 PLE Gate + Norm + Dilated-3 Conv1D + Residual Add
// ---------------------------------------------------------------------------
sycl::event launch_real_ple_gate_conv_add(sycl::queue& q, const sycl::half* ple_key,
                                          const sycl::half* ple_val, sycl::half* x_hc_inout,
                                          const float* norm_key_w, const float* norm_query_w,
                                          const float* norm_conv_w, const float* conv_w,
                                          float* conv_hist, int hidden, int pos, float eps) {
  constexpr int kLocal = 16;
  constexpr int kVec = 32;
  // SLM: [0..63] buf0, [64..127] buf1
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(2 * kLocal) * sizeof(float);
  const RealPleGateConvAddParams p{
      ple_key,
      ple_val,
      x_hc_inout,
      norm_key_w,
      norm_query_w,
      norm_conv_w,
      conv_w,
      conv_hist,
      4u * static_cast<uint64_t>(hidden),
      hidden,
      pos % 10,
      (pos >= 3) ? ((pos - 3) % 10) : -1,
      (pos >= 6) ? ((pos - 6) % 10) : -1,
      (pos >= 9) ? ((pos - 9) % 10) : -1,
      1.0f / static_cast<float>(hidden),
      eps,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(4, kLocal), sycl::range<2>(1, kLocal)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(1));

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        const size_t s_off = static_cast<size_t>(s) * static_cast<size_t>(p.hidden);
        const sycl::half* k_row = static_cast<const sycl::half*>(p.ple_key) + s_off;
        const sycl::half* v_row = static_cast<const sycl::half*>(p.ple_val);
        sycl::half* q_row = static_cast<sycl::half*>(p.x_hc_inout) + s_off;
        const float* nk_w = p.norm_key_w + s_off;
        const float* nq_w = p.norm_query_w + s_off;
        const float* nc_w = p.norm_conv_w + s_off;

        // Pass 1: RMS of key[s] and query (x_hc[s])
        esimd::simd<float, kVec> k_ss = 0.0f;
        esimd::simd<float, kVec> q_ss = 0.0f;
        for (int c = tid * kVec; c < p.hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> kv =
              esimd::block_load<sycl::half, kVec>(k_row + c, kLoadProps);
          const esimd::simd<float, kVec> qv =
              esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps);
          k_ss += kv * kv;
          q_ss += qv * qv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(k_ss, std::plus<>{}));
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(kLocal + tid) * 4u,
                                       esimd::reduce<float>(q_ss, std::plus<>{}));
        esimd::barrier();

        const float inv_rms_k = esimd::rsqrt(
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) *
                p.inv_h +
            p.eps);
        const float inv_rms_q = esimd::rsqrt(
            esimd::reduce<float>(
                esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>(kLocal) * 4u),
                std::plus<>{}) *
                p.inv_h +
            p.eps);

        // Pass 2: dot(norm_key, norm_query)
        esimd::simd<float, kVec> dot_v = 0.0f;
        for (int c = tid * kVec; c < p.hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> kv =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(k_row + c, kLoadProps)) *
              inv_rms_k * esimd::block_load<float, kVec>(nk_w + c, kLoadProps);
          const esimd::simd<float, kVec> qv =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps)) *
              inv_rms_q * esimd::block_load<float, kVec>(nq_w + c, kLoadProps);
          dot_v += kv * qv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(dot_v, std::plus<>{}));
        esimd::barrier();

        const float dot =
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) *
            esimd::rsqrt(static_cast<float>(p.hidden));
        const float abs_dot = (dot < 0.0f) ? -dot : dot;
        const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        const float g = esimd::sqrt((abs_dot > 1e-6f) ? abs_dot : 1e-6f) * sgn;
        const float gc = (g < -60.0f) ? -60.0f : ((g > 60.0f) ? 60.0f : g);
        const float sig = 1.0f / (1.0f + esimd::exp(-gc));

        // Pass 3: RMS of gated = sig * ple_val
        esimd::simd<float, kVec> g_ss = 0.0f;
        for (int c = tid * kVec; c < p.hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> gv =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(v_row + c, kLoadProps)) *
              sig;
          g_ss += gv * gv;
        }
        esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid) * 4u,
                                       esimd::reduce<float>(g_ss, std::plus<>{}));
        esimd::barrier();

        const float inv_rms_g = esimd::rsqrt(
            esimd::reduce<float>(esimd::slm_block_load<float, kLocal>(0u), std::plus<>{}) *
                p.inv_h +
            p.eps);

        // Pass 4: norm_conv -> write conv_hist[slot_cur] -> dilated-3 conv1d -> SiLU -> residual add
        const size_t hc_h = static_cast<size_t>(p.hc_h);
        float* h_cur = p.conv_hist + static_cast<size_t>(p.slot_cur) * hc_h + s_off;
        const float* h_m3 = (p.slot_m3 >= 0)
                                ? (p.conv_hist + static_cast<size_t>(p.slot_m3) * hc_h + s_off)
                                : nullptr;
        const float* h_m6 = (p.slot_m6 >= 0)
                                ? (p.conv_hist + static_cast<size_t>(p.slot_m6) * hc_h + s_off)
                                : nullptr;
        const float* h_m9 = (p.slot_m9 >= 0)
                                ? (p.conv_hist + static_cast<size_t>(p.slot_m9) * hc_h + s_off)
                                : nullptr;
        const float* w0 = p.conv_w + 0u * hc_h + s_off;
        const float* w1 = p.conv_w + 1u * hc_h + s_off;
        const float* w2 = p.conv_w + 2u * hc_h + s_off;
        const float* w3 = p.conv_w + 3u * hc_h + s_off;

        for (int c = tid * kVec; c < p.hidden; c += kLocal * kVec) {
          const esimd::simd<float, kVec> gated =
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(v_row + c, kLoadProps)) *
              sig;
          const esimd::simd<float, kVec> normed =
              gated * inv_rms_g * esimd::block_load<float, kVec>(nc_w + c, kLoadProps);
          esimd::block_store<float, kVec>(h_cur + c, normed, kStoreProps);

          esimd::simd<float, kVec> acc =
              esimd::block_load<float, kVec>(w3 + c, kLoadProps) * normed;
          if (h_m3 != nullptr) {
            acc += esimd::block_load<float, kVec>(w2 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m3 + c, kLoadProps);
          }
          if (h_m6 != nullptr) {
            acc += esimd::block_load<float, kVec>(w1 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m6 + c, kLoadProps);
          }
          if (h_m9 != nullptr) {
            acc += esimd::block_load<float, kVec>(w0 + c, kLoadProps) *
                   esimd::block_load<float, kVec>(h_m9 + c, kLoadProps);
          }
          const esimd::simd<float, kVec> y = gated + acc * esimd_sigmoid(acc);
          const esimd::simd<float, kVec> cur_x =
              esimd::block_load<sycl::half, kVec>(q_row + c, kLoadProps);
          esimd::block_store<sycl::half, kVec>(q_row + c, esimd::simd<sycl::half, kVec>(cur_x + y),
                                               kStoreProps);
        }
      });
}

}  // namespace xedeek
