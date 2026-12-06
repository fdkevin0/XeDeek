#include "kernels/esimd_norms_rope.hpp"

#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_kv_quant_detail.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Kernel 2a: Cooperative Multi-Thread ESIMD RMSNorm (register-cached, 1-pass)
//   out[m, :] = rmsnorm(x[m, :], weight[:], eps)
//   Key optimizations for Arc A770:
//     1. 64-element (128B half / 256B float) LSC block loads with L1/L2 caching
//     2. Register-caches x in FP16 and preloads weight BEFORE esimd::barrier(),
//        eliminating the second global read of x and hiding weight fetch latency
//        behind the SLM barrier (0 global loads after barrier for hidden<=8192).
//     3. Scales threads/row to hidden size (16 for 1024, 32 for 2048, 64 for 4096-8192).
// ---------------------------------------------------------------------------
namespace detail {

template <int kThreadsPerRow, int kMaxChunks>
inline sycl::event launch_rmsnorm_fast(sycl::queue& q, const sycl::half* x, const float* weight,
                                       sycl::half* out, int m, int hidden, float eps) {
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

        const sycl::half* x_row = x + static_cast<size_t>(row) * hidden;
        sycl::half* o_row = out + static_cast<size_t>(row) * hidden;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        esimd::simd<sycl::half, 64> xh0 = 0;
        esimd::simd<float, 64> wf0 = 0.0f;
        esimd::simd<sycl::half, 64> xh1 = 0;
        esimd::simd<float, 64> wf1 = 0.0f;

        float local_sq = 0.0f;
        const bool has0 = (lid < chunks);
        const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks);

        if (has0) {
          xh0 = esimd::block_load<sycl::half, 64>(x_row + lid * 64, kLoadProps);
          wf0 = esimd::block_load<float, 64>(weight + lid * 64, kLoadProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            xh1 = esimd::block_load<sycl::half, 64>(x_row + c1 * 64, kLoadProps);
            wf1 = esimd::block_load<float, 64>(weight + c1 * 64, kLoadProps);
          }
        }

        if (has0) {
          const esimd::simd<float, 64> xf0 = xh0;
          esimd::simd<float, 64> sq = xf0 * xf0;
          if constexpr (kMaxChunks == 2) {
            if (has1) {
              const esimd::simd<float, 64> xf1 = xh1;
              sq += xf1 * xf1;
            }
          }
          local_sq = esimd::reduce<float>(sq, std::plus<>{});
        }

        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sq));
        esimd::barrier();

        const esimd::simd<float, kThreadsPerRow> all_sq =
            esimd::slm_block_load<float, kThreadsPerRow>(0u);
        const float rms_in = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        if (has0) {
          const esimd::simd<float, 64> xf0 = xh0;
          esimd::block_store<sycl::half, 64>(
              o_row + lid * 64, esimd::simd<sycl::half, 64>((xf0 * inv_rms) * wf0), kStoreProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            const esimd::simd<float, 64> xf1 = xh1;
            esimd::block_store<sycl::half, 64>(
                o_row + c1 * 64, esimd::simd<sycl::half, 64>((xf1 * inv_rms) * wf1), kStoreProps);
          }
        }
      });
}

}  // namespace detail

sycl::event launch_rmsnorm(sycl::queue& q, const sycl::half* x, const float* weight,
                           sycl::half* out, int m, int hidden, float eps) {
  if ((hidden % 64) == 0) {
    if (hidden <= 1024) {
      return detail::launch_rmsnorm_fast<16, 1>(q, x, weight, out, m, hidden, eps);
    }
    if (hidden <= 2048) {
      return detail::launch_rmsnorm_fast<32, 1>(q, x, weight, out, m, hidden, eps);
    }
    if (hidden <= 4096) {
      return detail::launch_rmsnorm_fast<64, 1>(q, x, weight, out, m, hidden, eps);
    }
    if (hidden <= 8192) {
      return detail::launch_rmsnorm_fast<64, 2>(q, x, weight, out, m, hidden, eps);
    }
  }

  constexpr int kThreadsPerRow = 32;
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks = hidden / 32;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreadsPerRow),
                        sycl::range<2>(1, kThreadsPerRow)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));

        const sycl::half* x_row = x + static_cast<size_t>(row) * hidden;
        sycl::half* o_row = out + static_cast<size_t>(row) * hidden;

        esimd::simd<float, 32> sum_sq = 0.0f;
        for (int c = lid; c < chunks; c += kThreadsPerRow) {
          esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(x_row + c * 32);
          sum_sq += xf * xf;
        }
        const float local_sq = esimd::reduce<float>(sum_sq, std::plus<>{});
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sq));
        esimd::barrier();

        esimd::simd<float, kThreadsPerRow> all_sq =
            esimd::slm_block_load<float, kThreadsPerRow>(0u);
        const float mean_sq =
            esimd::reduce<float>(all_sq, std::plus<>{}) / static_cast<float>(hidden);
        const float inv_rms = esimd::rsqrt(mean_sq + eps);

        for (int c = lid; c < chunks; c += kThreadsPerRow) {
          esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(x_row + c * 32);
          esimd::simd<float, 32> wf = esimd::block_load<float, 32>(weight + c * 32);
          esimd::simd<sycl::half, 32> yh = (xf * inv_rms) * wf;
          esimd::block_store<sycl::half, 32>(o_row + c * 32, yh);
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Per-Head QK-Norm + Neox RoPE + Q8_0 Paged KV Write
//   Reads `pos_start` from device USM pointer `pos_start_dev` (when non-null)
//   so static SYCL Graphs never need re-recording as decode position advances!
//   Key optimizations for Arc A770:
//     1. 2D nd_range(m, total_heads) with kLocal=8: eliminates 64-bit software
//        division (__vc_builtin_udiv_i64) and spreads homogeneous Q/K/V WGs
//        across 4-7 Xe-cores at M=1 (and 35+ WGs at M=5).
//     2. Template-specialized kHasKvWindow eliminates __vc_builtin_srem_i32
//        subroutine call on non-windowed models (14B/8B) and uses bitmask for
//        power-of-two DraftKvWindow sizes (e.g. 4096).
//     3. Overlaps all 5-6 loads upfront (256B qkv + norm_w + cos/sin + page_table)
//        before reduce/rsqrt; single 64-wide reduce/hmax; single 256B/128B
//        L2-coherent (L1::streaming, L2::write_back) stores.
// ---------------------------------------------------------------------------
namespace detail {

template <bool kHasKvWindow, bool kHasQkNorm = true, bool kIsQ4 = false>
inline sycl::event launch_fused_qknorm_rope_kvwrite_impl(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps,
    int kv_sink, int kv_window) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kPageTokens = 64;

  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  constexpr size_t kLocal = 8u;
  const size_t global_h = ((static_cast<size_t>(total_heads) + kLocal - 1u) / kLocal) * kLocal;
  const bool pow2_window = kHasKvWindow && (kv_window > 0) && ((kv_window & (kv_window - 1)) == 0);
  const int kv_window_mask = kv_window - 1;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), global_h),
                        sycl::range<2>(1u, kLocal)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int h = static_cast<int>(item.get_global_id(1));
        if (h >= total_heads) return;

        const int tok = static_cast<int>(item.get_group(0));
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        const int pos = pos_base + tok;

        const sycl::half* qkv_row = qkv + static_cast<size_t>(tok) * qkv_dim;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        if (h < n_heads) {
          const sycl::half* src = qkv_row + h * kHeadDim;
          // Issue all loads (256B Q + optional norm weights + RoPE cos/sin) concurrently!
          esimd::simd<sycl::half, kHeadDim> vh =
              esimd::block_load<sycl::half, kHeadDim>(src, kLoadProps);
          [[maybe_unused]] esimd::simd<float, kHalfDim> w0;
          [[maybe_unused]] esimd::simd<float, kHalfDim> w1;
          if constexpr (kHasQkNorm) {
            w0 = esimd::block_load<float, kHalfDim>(q_norm, kLoadProps);
            w1 = esimd::block_load<float, kHalfDim>(q_norm + kHalfDim, kLoadProps);
          }
          const esimd::simd<float, kHalfDim> c = esimd::block_load<float, kHalfDim>(
              rope_cos + static_cast<size_t>(pos) * kHalfDim, kLoadProps);
          const esimd::simd<float, kHalfDim> s = esimd::block_load<float, kHalfDim>(
              rope_sin + static_cast<size_t>(pos) * kHalfDim, kLoadProps);

          esimd::simd<float, kHalfDim> v0 = vh.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> v1 = vh.select<kHalfDim, 1>(kHalfDim);

          if constexpr (kHasQkNorm) {
            const float mean_sq = (esimd::reduce<float>(v0 * v0, std::plus<>{}) +
                                   esimd::reduce<float>(v1 * v1, std::plus<>{})) *
                                  (1.0f / static_cast<float>(kHeadDim));
            const float rms_in = mean_sq + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * w0;
            v1 = (v1 * inv_rms) * w1;
          }

          const esimd::simd<float, kHalfDim> r0 = v0 * c - v1 * s;
          const esimd::simd<float, kHalfDim> r1 = v1 * c + v0 * s;

          esimd::simd<sycl::half, kHeadDim> out_h;
          out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(r0);
          out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(r1);
          sycl::half* dst = q_out + static_cast<size_t>(tok) * q_dim + h * kHeadDim;
          esimd::block_store<sycl::half, kHeadDim>(dst, out_h, kStoreProps);
        } else if (h < n_heads + n_kv_heads) {
          const int kvh = h - n_heads;
          const sycl::half* src = qkv_row + q_dim + kvh * kHeadDim;
          int phys_pos = pos;
          if constexpr (kHasKvWindow) {
            if (pos >= kv_sink) {
              const int rel = pos - kv_sink;
              phys_pos = kv_sink + (pow2_window ? (rel & kv_window_mask) : (rel % kv_window));
            }
          }

          // Issue all loads (256B K + optional norm weights + RoPE + page_table) concurrently!
          esimd::simd<sycl::half, kHeadDim> vh =
              esimd::block_load<sycl::half, kHeadDim>(src, kLoadProps);
          [[maybe_unused]] esimd::simd<float, kHalfDim> w0;
          [[maybe_unused]] esimd::simd<float, kHalfDim> w1;
          if constexpr (kHasQkNorm) {
            w0 = esimd::block_load<float, kHalfDim>(k_norm, kLoadProps);
            w1 = esimd::block_load<float, kHalfDim>(k_norm + kHalfDim, kLoadProps);
          }
          const esimd::simd<float, kHalfDim> c = esimd::block_load<float, kHalfDim>(
              rope_cos + static_cast<size_t>(pos) * kHalfDim, kLoadProps);
          const esimd::simd<float, kHalfDim> s = esimd::block_load<float, kHalfDim>(
              rope_sin + static_cast<size_t>(pos) * kHalfDim, kLoadProps);
          const int page_id = page_table[phys_pos / kPageTokens];

          esimd::simd<float, kHalfDim> v0 = vh.select<kHalfDim, 1>(0);
          esimd::simd<float, kHalfDim> v1 = vh.select<kHalfDim, 1>(kHalfDim);

          if constexpr (kHasQkNorm) {
            const float mean_sq = (esimd::reduce<float>(v0 * v0, std::plus<>{}) +
                                   esimd::reduce<float>(v1 * v1, std::plus<>{})) *
                                  (1.0f / static_cast<float>(kHeadDim));
            const float rms_in = mean_sq + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * w0;
            v1 = (v1 * inv_rms) * w1;
          }

          const esimd::simd<float, kHalfDim> r0 = v0 * c - v1 * s;
          const esimd::simd<float, kHalfDim> r1 = v1 * c + v0 * s;

          const int slot = phys_pos % kPageTokens;
          const size_t scale_off =
              (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens + slot;

          if constexpr (kIsQ4) {
            quantize_store_kv_q4_head128(r0, r1, k_pages, k_scales, scale_off);
          } else {
            const float max_abs = esimd::hmax<float>(esimd::max(esimd::abs(r0), esimd::abs(r1)));
            const sycl::half scale_h = sycl::half((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
            const float scale_f = static_cast<float>(scale_h);
            const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

            esimd::simd<int32_t, kHalfDim> q0 = esimd::rnde<int32_t>(r0 * inv_s);
            esimd::simd<int32_t, kHalfDim> q1 = esimd::rnde<int32_t>(r1 * inv_s);
            q0 = esimd::max(esimd::min(q0, 127), -127);
            q1 = esimd::max(esimd::min(q1, 127), -127);

            esimd::simd<int8_t, kHeadDim> q_out_i8;
            q_out_i8.select<kHalfDim, 1>(0) = esimd::simd<int8_t, kHalfDim>(q0);
            q_out_i8.select<kHalfDim, 1>(kHalfDim) = esimd::simd<int8_t, kHalfDim>(q1);

            const size_t data_off = scale_off * kHeadDim;
            k_scales[scale_off] = scale_h;
            esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(k_pages + data_off),
                                             q_out_i8.bit_cast_view<uint32_t>(), kStoreProps);
          }
        } else {
          const int kvh = h - n_heads - n_kv_heads;
          const sycl::half* src = qkv_row + q_dim + kv_dim + kvh * kHeadDim;
          int phys_pos = pos;
          if constexpr (kHasKvWindow) {
            if (pos >= kv_sink) {
              const int rel = pos - kv_sink;
              phys_pos = kv_sink + (pow2_window ? (rel & kv_window_mask) : (rel % kv_window));
            }
          }

          // Issue V load (256B) + page_table lookup concurrently!
          esimd::simd<sycl::half, kHeadDim> vh =
              esimd::block_load<sycl::half, kHeadDim>(src, kLoadProps);
          const int page_id = page_table[phys_pos / kPageTokens];

          const esimd::simd<float, kHalfDim> v0 = vh.select<kHalfDim, 1>(0);
          const esimd::simd<float, kHalfDim> v1 = vh.select<kHalfDim, 1>(kHalfDim);

          const int slot = phys_pos % kPageTokens;
          const size_t scale_off =
              (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens + slot;

          if constexpr (kIsQ4) {
            quantize_store_kv_q4_head128(v0, v1, v_pages, v_scales, scale_off);
          } else {
            const float max_abs = esimd::hmax<float>(esimd::max(esimd::abs(v0), esimd::abs(v1)));
            const sycl::half scale_h = sycl::half((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
            const float scale_f = static_cast<float>(scale_h);
            const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

            esimd::simd<int32_t, kHalfDim> q0 = esimd::rnde<int32_t>(v0 * inv_s);
            esimd::simd<int32_t, kHalfDim> q1 = esimd::rnde<int32_t>(v1 * inv_s);
            q0 = esimd::max(esimd::min(q0, 127), -127);
            q1 = esimd::max(esimd::min(q1, 127), -127);

            esimd::simd<int8_t, kHeadDim> q_out_i8;
            q_out_i8.select<kHalfDim, 1>(0) = esimd::simd<int8_t, kHalfDim>(q0);
            q_out_i8.select<kHalfDim, 1>(kHalfDim) = esimd::simd<int8_t, kHalfDim>(q1);

            const size_t data_off = scale_off * kHeadDim;
            v_scales[scale_off] = scale_h;
            esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(v_pages + data_off),
                                             q_out_i8.bit_cast_view<uint32_t>(), kStoreProps);
          }
        }
      });
}

template <int kThreadsPerRow, int kMaxChunks>
inline sycl::event launch_eagle3_dual_rmsnorm_concat_fast(
    sycl::queue& q, const sycl::half* embed, const sycl::half* h_state, const float* input_ln_w,
    const float* hidden_ln_w, sycl::half* qkv_in_2h, sycl::half* residual_out, int m, int hidden,
    float eps, bool norm_before_residual) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(
      sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(m), 2u, kThreadsPerRow),
                        sycl::range<3>(1u, 1u, kThreadsPerRow)),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int half_id = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const bool is_h = (half_id != 0);

        const sycl::half* x_row = (is_h ? h_state : embed) + static_cast<size_t>(tok) * hidden;
        const float* w_ptr = is_h ? hidden_ln_w : input_ln_w;
        sycl::half* o_row =
            qkv_in_2h + (static_cast<size_t>(tok) * 2u + static_cast<size_t>(half_id)) * hidden;
        sycl::half* r_row = residual_out + static_cast<size_t>(tok) * hidden;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        esimd::simd<sycl::half, 64> xh0 = 0;
        esimd::simd<float, 64> wf0 = 0.0f;
        esimd::simd<sycl::half, 64> xh1 = 0;
        esimd::simd<float, 64> wf1 = 0.0f;

        float local_sq = 0.0f;
        const bool has0 = (lid < chunks);
        const bool has1 = (kMaxChunks == 2) && (lid + kThreadsPerRow < chunks);

        if (has0) {
          xh0 = esimd::block_load<sycl::half, 64>(x_row + lid * 64, kLoadProps);
          wf0 = esimd::block_load<float, 64>(w_ptr + lid * 64, kLoadProps);
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            xh1 = esimd::block_load<sycl::half, 64>(x_row + c1 * 64, kLoadProps);
            wf1 = esimd::block_load<float, 64>(w_ptr + c1 * 64, kLoadProps);
          }
        }

        if (has0) {
          const esimd::simd<float, 64> xf0 = xh0;
          esimd::simd<float, 64> sq = xf0 * xf0;
          if constexpr (kMaxChunks == 2) {
            if (has1) {
              const esimd::simd<float, 64> xf1 = xh1;
              sq += xf1 * xf1;
            }
          }
          local_sq = esimd::reduce<float>(sq, std::plus<>{});
        }

        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sq));
        esimd::barrier();

        const esimd::simd<float, kThreadsPerRow> all_sq =
            esimd::slm_block_load<float, kThreadsPerRow>(0u);
        const float rms_in = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        if (has0) {
          const esimd::simd<float, 64> xf0 = xh0;
          const esimd::simd<sycl::half, 64> yh0 = (xf0 * inv_rms) * wf0;
          esimd::block_store<sycl::half, 64>(o_row + lid * 64, yh0, kStoreProps);
          if (is_h && residual_out != nullptr) {
            if (norm_before_residual) {
              esimd::block_store<sycl::half, 64>(r_row + lid * 64, yh0, kStoreProps);
            } else {
              esimd::block_store<sycl::half, 64>(r_row + lid * 64, xh0, kStoreProps);
            }
          }
        }
        if constexpr (kMaxChunks == 2) {
          if (has1) {
            const int c1 = lid + kThreadsPerRow;
            const esimd::simd<float, 64> xf1 = xh1;
            const esimd::simd<sycl::half, 64> yh1 = (xf1 * inv_rms) * wf1;
            esimd::block_store<sycl::half, 64>(o_row + c1 * 64, yh1, kStoreProps);
            if (is_h && residual_out != nullptr) {
              if (norm_before_residual) {
                esimd::block_store<sycl::half, 64>(r_row + c1 * 64, yh1, kStoreProps);
              } else {
                esimd::block_store<sycl::half, 64>(r_row + c1 * 64, xh1, kStoreProps);
              }
            }
          }
        }
      });
}

}  // namespace detail

sycl::event launch_fused_qknorm_rope_kvwrite(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps,
    int kv_sink, int kv_window, KvQuantMode kv_quant) {
  const bool has_qk_norm = (q_norm != nullptr && k_norm != nullptr);
  const bool is_q4 = (kv_quant == KvQuantMode::kQ4_0);
  if (is_q4) {
    if (kv_window > 0) {
      if (has_qk_norm) {
        return detail::launch_fused_qknorm_rope_kvwrite_impl<true, true, true>(
            q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
            page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, kv_sink,
            kv_window);
      }
      return detail::launch_fused_qknorm_rope_kvwrite_impl<true, false, true>(
          q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
          page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, kv_sink,
          kv_window);
    }
    if (has_qk_norm) {
      return detail::launch_fused_qknorm_rope_kvwrite_impl<false, true, true>(
          q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
          page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, 0, 0);
    }
    return detail::launch_fused_qknorm_rope_kvwrite_impl<false, false, true>(
        q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
        page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, 0, 0);
  }
  if (kv_window > 0) {
    if (has_qk_norm) {
      return detail::launch_fused_qknorm_rope_kvwrite_impl<true, true, false>(
          q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
          page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, kv_sink,
          kv_window);
    }
    return detail::launch_fused_qknorm_rope_kvwrite_impl<true, false, false>(
        q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
        page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, kv_sink, kv_window);
  }
  if (has_qk_norm) {
    return detail::launch_fused_qknorm_rope_kvwrite_impl<false, true, false>(
        q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
        page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, 0, 0);
  }
  return detail::launch_fused_qknorm_rope_kvwrite_impl<false, false, false>(
      q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
      page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps, 0, 0);
}

// ---------------------------------------------------------------------------
// Kernel 2c: EAGLE-3 Target Aux Hidden-State Slice Capture
//   aux_hidden[tok * (num_aux * hidden) + aux_slot * hidden + col] =
//       residual[tok * hidden + col]
//   256B vectorized LSC block copy (128 FP16 elems/thread) with zero division.
// ---------------------------------------------------------------------------
sycl::event launch_capture_aux_slice(sycl::queue& q, const sycl::half* residual,
                                     sycl::half* aux_hidden, int m, int hidden, int num_aux,
                                     int aux_slot) {
  if ((hidden % 128) == 0) {
    const int chunks = hidden / 128;
    constexpr size_t kLocal = 8u;
    const size_t global_c = ((static_cast<size_t>(chunks) + kLocal - 1u) / kLocal) * kLocal;

    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), global_c),
                          sycl::range<2>(1u, kLocal)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          const int c = static_cast<int>(item.get_global_id(1));
          if (c >= chunks) return;

          const int tok = static_cast<int>(item.get_group(0));
          const size_t src_off = static_cast<size_t>(tok) * static_cast<size_t>(hidden) +
                                 static_cast<size_t>(c) * 128u;
          const size_t dst_off = (static_cast<size_t>(tok) * static_cast<size_t>(num_aux) +
                                  static_cast<size_t>(aux_slot)) *
                                     static_cast<size_t>(hidden) +
                                 static_cast<size_t>(c) * 128u;

          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

          const esimd::simd<sycl::half, 128> v =
              esimd::block_load<sycl::half, 128>(residual + src_off, kLoadProps);
          esimd::block_store<sycl::half, 128>(aux_hidden + dst_off, v, kStoreProps);
        });
  }

  constexpr size_t kLocal = 256u;
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(hidden);
  const size_t global = ((total + kLocal - 1u) / kLocal) * kLocal;
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                          const size_t idx = item.get_global_linear_id();
                          if (idx >= total) return;
                          const size_t tok = idx / static_cast<size_t>(hidden);
                          const size_t col = idx % static_cast<size_t>(hidden);
                          const size_t dst_off =
                              (tok * static_cast<size_t>(num_aux) + static_cast<size_t>(aux_slot)) *
                                  static_cast<size_t>(hidden) +
                              col;
                          aux_hidden[dst_off] = residual[idx];
                        });
}

// ---------------------------------------------------------------------------
// Kernel 2d: EAGLE-3 Fused Dual RMSNorm + 2H Concat + Residual Select
//   qkv_in_2h[tok, 0..H)    = RMSNorm(embed[tok], input_ln_w, eps)
//   qkv_in_2h[tok, H..2H)   = RMSNorm(h_state[tok], hidden_ln_w, eps)
//   residual_out[tok, 0..H) = norm_before_residual ? h_norm : h_state[tok]
//   Runs the two independent norms per token in parallel across 2 workgroups
//   with register-cached 1-pass SLM reduction (0 GRF spills, NR-refined rsqrt).
// ---------------------------------------------------------------------------
sycl::event launch_eagle3_dual_rmsnorm_concat(sycl::queue& q, const sycl::half* embed,
                                              const sycl::half* h_state, const float* input_ln_w,
                                              const float* hidden_ln_w, sycl::half* qkv_in_2h,
                                              sycl::half* residual_out, int m, int hidden,
                                              float eps, bool norm_before_residual) {
  if ((hidden % 64) == 0) {
    if (hidden <= 1024) {
      return detail::launch_eagle3_dual_rmsnorm_concat_fast<16, 1>(
          q, embed, h_state, input_ln_w, hidden_ln_w, qkv_in_2h, residual_out, m, hidden, eps,
          norm_before_residual);
    }
    if (hidden <= 2048) {
      return detail::launch_eagle3_dual_rmsnorm_concat_fast<32, 1>(
          q, embed, h_state, input_ln_w, hidden_ln_w, qkv_in_2h, residual_out, m, hidden, eps,
          norm_before_residual);
    }
    if (hidden <= 4096) {
      return detail::launch_eagle3_dual_rmsnorm_concat_fast<64, 1>(
          q, embed, h_state, input_ln_w, hidden_ln_w, qkv_in_2h, residual_out, m, hidden, eps,
          norm_before_residual);
    }
    if (hidden <= 8192) {
      return detail::launch_eagle3_dual_rmsnorm_concat_fast<64, 2>(
          q, embed, h_state, input_ln_w, hidden_ln_w, qkv_in_2h, residual_out, m, hidden, eps,
          norm_before_residual);
    }
  }

  constexpr int kThreadsPerRow = 32;
  constexpr uint32_t kSlmBytes = kThreadsPerRow * sizeof(float);
  const int chunks = hidden / 32;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  return q.parallel_for(
      sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(m), 2u, kThreadsPerRow),
                        sycl::range<3>(1u, 1u, kThreadsPerRow)),
      [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int half_id = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const bool is_h = (half_id != 0);

        const sycl::half* x_row = (is_h ? h_state : embed) + static_cast<size_t>(tok) * hidden;
        const float* w_ptr = is_h ? hidden_ln_w : input_ln_w;
        sycl::half* o_row =
            qkv_in_2h + (static_cast<size_t>(tok) * 2u + static_cast<size_t>(half_id)) * hidden;
        sycl::half* r_row = residual_out + static_cast<size_t>(tok) * hidden;

        esimd::simd<float, 32> sum_sq = 0.0f;
        for (int c = lid; c < chunks; c += kThreadsPerRow) {
          const esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(x_row + c * 32);
          sum_sq += xf * xf;
        }
        const float local_sq = esimd::reduce<float>(sum_sq, std::plus<>{});
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sq));
        esimd::barrier();

        const esimd::simd<float, kThreadsPerRow> all_sq =
            esimd::slm_block_load<float, kThreadsPerRow>(0u);
        const float rms_in = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        for (int c = lid; c < chunks; c += kThreadsPerRow) {
          const esimd::simd<sycl::half, 32> xh = esimd::block_load<sycl::half, 32>(x_row + c * 32);
          const esimd::simd<float, 32> xf = xh;
          const esimd::simd<float, 32> wf = esimd::block_load<float, 32>(w_ptr + c * 32);
          const esimd::simd<sycl::half, 32> yh = (xf * inv_rms) * wf;
          esimd::block_store<sycl::half, 32>(o_row + c * 32, yh);
          if (is_h && residual_out != nullptr) {
            if (norm_before_residual) {
              esimd::block_store<sycl::half, 32>(r_row + c * 32, yh);
            } else {
              esimd::block_store<sycl::half, 32>(r_row + c * 32, xh);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// Kernel 2e: Vectorized FP16 Residual Add (FP32 accumulation parity)
//   out[i] = half(float(a[i]) + float(b[i]))
//   256B LSC block loads/stores (128 FP16 elems/thread), safe for in-place out.
// ---------------------------------------------------------------------------
sycl::event launch_residual_add_f16(sycl::queue& q, const sycl::half* a, const sycl::half* b,
                                    sycl::half* out, int m, int hidden) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(hidden);
  if ((total % 128u) == 0u) {
    const size_t chunks = total / 128u;
    constexpr size_t kLocal = 8u;
    const size_t global = ((chunks + kLocal - 1u) / kLocal) * kLocal;

    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const size_t idx = item.get_global_linear_id();
          if (idx >= chunks) return;

          const size_t off = idx * 128u;
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

          esimd::simd<sycl::half, 128> ah = esimd::block_load<sycl::half, 128>(a + off, kLoadProps);
          esimd::simd<sycl::half, 128> bh = esimd::block_load<sycl::half, 128>(b + off, kLoadProps);

          esimd::simd<sycl::half, 128> oh;
          oh.select<64, 1>(0) =
              esimd::simd<sycl::half, 64>(esimd::simd<float, 64>(ah.select<64, 1>(0)) +
                                          esimd::simd<float, 64>(bh.select<64, 1>(0)));
          oh.select<64, 1>(64) =
              esimd::simd<sycl::half, 64>(esimd::simd<float, 64>(ah.select<64, 1>(64)) +
                                          esimd::simd<float, 64>(bh.select<64, 1>(64)));

          esimd::block_store<sycl::half, 128>(out + off, oh, kStoreProps);
        });
  }

  constexpr size_t kLocal = 256u;
  const size_t global = ((total + kLocal - 1u) / kLocal) * kLocal;
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                          const size_t idx = item.get_global_linear_id();
                          if (idx >= total) return;
                          out[idx] =
                              sycl::half(static_cast<float>(a[idx]) + static_cast<float>(b[idx]));
                        });
}

}  // namespace xedeek::kernels
