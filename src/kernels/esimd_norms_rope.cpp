#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_kv_quant_detail.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace detail {

ESIMD_INLINE float rsqrt_nr(float x) {
  float r = esimd::rsqrt(x);
  return r * (1.5f - 0.5f * x * r * r);
}

template <int kThreadsPerRow, int kMaxChunks, bool kWithResidual>
ESIMD_INLINE void rmsnorm_fast_row(const sycl::half* x_row, const float* w_ptr, sycl::half* o_row,
                                   sycl::half* r_row, int chunks, float inv_hidden, float eps,
                                   int lid, bool write_res, bool norm_before_residual) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
  esimd::simd<sycl::half, 64> xh0 = 0, xh1 = 0;
  esimd::simd<float, 64> wf0 = 0.0f, wf1 = 0.0f;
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
  const auto all_sq = esimd::slm_block_load<float, kThreadsPerRow>(0u);
  const float inv_rms = rsqrt_nr(esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps);

  auto store_chunk = [&](int idx, const esimd::simd<sycl::half, 64>& xh,
                         const esimd::simd<float, 64>& wf) SYCL_ESIMD_FUNCTION {
    const esimd::simd<sycl::half, 64> yh = (esimd::simd<float, 64>(xh) * inv_rms) * wf;
    esimd::block_store<sycl::half, 64>(o_row + idx * 64, yh, kStoreProps);
    if constexpr (kWithResidual) {
      if (write_res) {
        esimd::block_store<sycl::half, 64>(r_row + idx * 64, norm_before_residual ? yh : xh,
                                           kStoreProps);
      }
    }
  };
  if (has0) store_chunk(lid, xh0, wf0);
  if constexpr (kMaxChunks == 2) {
    if (has1) store_chunk(lid + kThreadsPerRow, xh1, wf1);
  }
}

template <bool kNrRefine, bool kWithResidual>
ESIMD_INLINE void rmsnorm_fallback_row(const sycl::half* x_row, const float* w_ptr,
                                       sycl::half* o_row, sycl::half* r_row, int chunks,
                                       float inv_scale, float eps, int lid, bool write_res,
                                       bool norm_before_residual) {
  constexpr int kThreadsPerRow = 32;
  esimd::simd<float, 32> sum_sq = 0.0f;
  for (int c = lid; c < chunks; c += kThreadsPerRow) {
    const esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(x_row + c * 32);
    sum_sq += xf * xf;
  }
  esimd::slm_block_store<float, 1>(
      static_cast<uint32_t>(lid) * sizeof(float),
      esimd::simd<float, 1>(esimd::reduce<float>(sum_sq, std::plus<>{})));
  esimd::barrier();
  const auto all_sq = esimd::slm_block_load<float, kThreadsPerRow>(0u);
  const float rms_in = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_scale + eps;
  const float inv_rms = kNrRefine ? rsqrt_nr(rms_in) : esimd::rsqrt(rms_in);
  for (int c = lid; c < chunks; c += kThreadsPerRow) {
    const esimd::simd<sycl::half, 32> xh = esimd::block_load<sycl::half, 32>(x_row + c * 32);
    const esimd::simd<float, 32> wf = esimd::block_load<float, 32>(w_ptr + c * 32);
    const esimd::simd<sycl::half, 32> yh = (esimd::simd<float, 32>(xh) * inv_rms) * wf;
    esimd::block_store<sycl::half, 32>(o_row + c * 32, yh);
    if constexpr (kWithResidual) {
      if (write_res) {
        esimd::block_store<sycl::half, 32>(r_row + c * 32, norm_before_residual ? yh : xh);
      }
    }
  }
}

ESIMD_INLINE void apply_qknorm_head128(esimd::simd<float, 64>& v0, esimd::simd<float, 64>& v1,
                                       const esimd::simd<float, 64>& w0,
                                       const esimd::simd<float, 64>& w1, float eps) {
  const float mean_sq = (esimd::reduce<float>(v0 * v0, std::plus<>{}) +
                         esimd::reduce<float>(v1 * v1, std::plus<>{})) *
                        (1.0f / 128.0f);
  const float inv_rms = rsqrt_nr(mean_sq + eps);
  v0 = (v0 * inv_rms) * w0;
  v1 = (v1 * inv_rms) * w1;
}

ESIMD_INLINE void apply_rope_head128(const esimd::simd<float, 64>& v0,
                                     const esimd::simd<float, 64>& v1,
                                     const esimd::simd<float, 64>& c,
                                     const esimd::simd<float, 64>& s, esimd::simd<float, 64>& r0,
                                     esimd::simd<float, 64>& r1) {
  r0 = v0 * c - v1 * s;
  r1 = v1 * c + v0 * s;
}

ESIMD_INLINE void quantize_store_kv_i8_head128(const esimd::simd<float, 64>& r0,
                                               const esimd::simd<float, 64>& r1, sycl::half* scales,
                                               int8_t* pages, size_t scale_off) {
  const float max_abs = esimd::hmax<float>(esimd::max(esimd::abs(r0), esimd::abs(r1)));
  const sycl::half scale_h = sycl::half((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
  const float scale_f = static_cast<float>(scale_h);
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
  esimd::simd<int8_t, 128> q_out_i8;
  q_out_i8.select<64, 1>(0) =
      esimd::simd<int8_t, 64>(esimd::max(esimd::min(esimd::rnde<int32_t>(r0 * inv_s), 127), -127));
  q_out_i8.select<64, 1>(64) =
      esimd::simd<int8_t, 64>(esimd::max(esimd::min(esimd::rnde<int32_t>(r1 * inv_s), 127), -127));
  scales[scale_off] = scale_h;
  esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(pages + scale_off * 128u),
                                   q_out_i8.bit_cast_view<uint32_t>(),
                                   xedeek::esimd_lsc::kStoreStream64);
}

template <bool kHasQkNorm>
ESIMD_INLINE void load_qknorm_rope_head128(const sycl::half* src, const float* norm_w,
                                           const float* rope_cos, const float* rope_sin, int pos,
                                           float eps, esimd::simd<float, 64>& r0,
                                           esimd::simd<float, 64>& r1) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  auto vh = esimd::block_load<sycl::half, 128>(src, kLoadProps);
  esimd::simd<float, 64> v0 = vh.select<64, 1>(0), v1 = vh.select<64, 1>(64);
  if constexpr (kHasQkNorm) {
    apply_qknorm_head128(v0, v1, esimd::block_load<float, 64>(norm_w, kLoadProps),
                         esimd::block_load<float, 64>(norm_w + 64, kLoadProps), eps);
  }
  const auto c =
      esimd::block_load<float, 64>(rope_cos + static_cast<size_t>(pos) * 64u, kLoadProps);
  const auto s =
      esimd::block_load<float, 64>(rope_sin + static_cast<size_t>(pos) * 64u, kLoadProps);
  apply_rope_head128(v0, v1, c, s, r0, r1);
}

template <bool kIsQ4>
ESIMD_INLINE void quantize_store_paged_kv_head128(const esimd::simd<float, 64>& r0,
                                                  const esimd::simd<float, 64>& r1,
                                                  const int32_t* page_table, int phys_pos, int kvh,
                                                  int n_kv_heads, int8_t* pages,
                                                  sycl::half* scales) {
  const int page_id = page_table[phys_pos / 64];
  const size_t scale_off =
      (static_cast<size_t>(page_id) * n_kv_heads + kvh) * 64u + (phys_pos % 64);
  if constexpr (kIsQ4) {
    quantize_store_kv_q4_head128(r0, r1, pages, scales, scale_off);
  } else {
    quantize_store_kv_i8_head128(r0, r1, scales, pages, scale_off);
  }
}

template <int kThreadsPerRow, int kMaxChunks>
inline sycl::event launch_rmsnorm_fast(sycl::queue& q, const sycl::half* x, const float* weight,
                                       sycl::half* out, int m, int hidden, float eps) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  const int chunks = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreadsPerRow),
                        sycl::range<2>(1, kThreadsPerRow)),
      [x, hidden, out, chunks, weight, inv_hidden, eps](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kThreadsPerRow * sizeof(float)>();
        const int row = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        rmsnorm_fast_row<kThreadsPerRow, kMaxChunks, false>(
            x + static_cast<size_t>(row) * hidden, weight, out + static_cast<size_t>(row) * hidden,
            nullptr, chunks, inv_hidden, eps, lid, false, false);
      });
}

template <bool kHasQkNorm, bool kIsQ4>
ESIMD_INLINE void fused_qknorm_rope_kvwrite_head(
    sycl::nd_item<2> item, int total_heads, const int32_t* pos_start_dev, int pos_start_imm,
    const sycl::half* qkv, int qkv_dim, int n_heads, const float* q_norm, const float* rope_cos,
    const float* rope_sin, float eps, sycl::half* q_out, int q_dim, int n_kv_heads,
    const float* k_norm, const int32_t* page_table, int8_t* k_pages, sycl::half* k_scales,
    int kv_dim, int8_t* v_pages, sycl::half* v_scales) {
  const int h = static_cast<int>(item.get_global_id(1));
  if (h >= total_heads) return;
  const int tok = static_cast<int>(item.get_group(0));
  const int pos = ((pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm) + tok;
  const sycl::half* qkv_row = qkv + static_cast<size_t>(tok) * qkv_dim;
  constexpr int kHeadDim = 128, kHalfDim = 64;
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
  if constexpr (!kHasQkNorm) {
    (void)q_norm;
    (void)k_norm;
    (void)eps;
  }

  if (h < n_heads) {
    esimd::simd<float, kHalfDim> r0, r1;
    if constexpr (kHasQkNorm) {
      load_qknorm_rope_head128<true>(qkv_row + h * kHeadDim, q_norm, rope_cos, rope_sin, pos, eps,
                                     r0, r1);
    } else {
      load_qknorm_rope_head128<false>(qkv_row + h * kHeadDim, nullptr, rope_cos, rope_sin, pos,
                                      0.0f, r0, r1);
    }
    esimd::simd<sycl::half, kHeadDim> out_h;
    out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(r0);
    out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(r1);
    esimd::block_store<sycl::half, kHeadDim>(
        q_out + static_cast<size_t>(tok) * q_dim + h * kHeadDim, out_h, kStoreProps);
  } else if (h < n_heads + n_kv_heads) {
    const int kvh = h - n_heads;
    esimd::simd<float, kHalfDim> r0, r1;
    if constexpr (kHasQkNorm) {
      load_qknorm_rope_head128<true>(qkv_row + q_dim + kvh * kHeadDim, k_norm, rope_cos, rope_sin,
                                     pos, eps, r0, r1);
    } else {
      load_qknorm_rope_head128<false>(qkv_row + q_dim + kvh * kHeadDim, nullptr, rope_cos, rope_sin,
                                      pos, 0.0f, r0, r1);
    }
    quantize_store_paged_kv_head128<kIsQ4>(r0, r1, page_table, pos, kvh, n_kv_heads, k_pages,
                                           k_scales);
  } else {
    const int kvh = h - n_heads - n_kv_heads;
    auto vh = esimd::block_load<sycl::half, kHeadDim>(qkv_row + q_dim + kv_dim + kvh * kHeadDim,
                                                      kLoadProps);
    quantize_store_paged_kv_head128<kIsQ4>(vh.select<kHalfDim, 1>(0),
                                           vh.select<kHalfDim, 1>(kHalfDim), page_table, pos, kvh,
                                           n_kv_heads, v_pages, v_scales);
  }
}

template <bool kHasKvWindow, bool kHasQkNorm = true, bool kIsQ4 = false>
inline sycl::event launch_fused_qknorm_rope_kvwrite_impl(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps,
    int kv_sink, int kv_window) {
  static_assert(!kHasKvWindow, "SWA KV-window path uses dedicated esimd_swa_attn kernels");
  (void)kv_sink;
  (void)kv_window;
  constexpr int kHeadDim = 128;
  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim, kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  constexpr size_t kLocal = 8u;
  const size_t global_h = ((static_cast<size_t>(total_heads) + kLocal - 1u) / kLocal) * kLocal;
  const sycl::nd_range<2> grid(sycl::range<2>(static_cast<size_t>(m), global_h),
                               sycl::range<2>(1u, kLocal));

  // Explicit capture lists lock all 4 variants' `.ze_info` payload_arguments order to canonical
  // `(page_table, k_pages, k_scales, kv_dim, v_pages, v_scales)` matching `paged.rs`.
  if constexpr (kHasQkNorm && !kIsQ4) {
    return q.parallel_for(grid, [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads,
                                 q_norm, rope_cos, rope_sin, eps, q_out, q_dim, n_kv_heads, k_norm,
                                 page_table, k_pages, k_scales, kv_dim, v_pages,
                                 v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
      fused_qknorm_rope_kvwrite_head<true, false>(item, total_heads, pos_start_dev, pos_start_imm,
                                                  qkv, qkv_dim, n_heads, q_norm, rope_cos, rope_sin,
                                                  eps, q_out, q_dim, n_kv_heads, k_norm, page_table,
                                                  k_pages, k_scales, kv_dim, v_pages, v_scales);
    });
  } else if constexpr (!kHasQkNorm && !kIsQ4) {
    (void)q_norm;
    (void)k_norm;
    (void)eps;
    return q.parallel_for(
        grid, [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, rope_cos, rope_sin,
               q_out, q_dim, n_kv_heads, page_table, k_pages, k_scales, kv_dim, v_pages,
               v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          fused_qknorm_rope_kvwrite_head<false, false>(
              item, total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, nullptr,
              rope_cos, rope_sin, 0.0f, q_out, q_dim, n_kv_heads, nullptr, page_table, k_pages,
              k_scales, kv_dim, v_pages, v_scales);
        });
  } else if constexpr (kHasQkNorm && kIsQ4) {
    return q.parallel_for(grid, [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads,
                                 q_norm, rope_cos, rope_sin, eps, q_out, q_dim, n_kv_heads, k_norm,
                                 page_table, k_pages, k_scales, kv_dim, v_pages,
                                 v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
      fused_qknorm_rope_kvwrite_head<true, true>(item, total_heads, pos_start_dev, pos_start_imm,
                                                 qkv, qkv_dim, n_heads, q_norm, rope_cos, rope_sin,
                                                 eps, q_out, q_dim, n_kv_heads, k_norm, page_table,
                                                 k_pages, k_scales, kv_dim, v_pages, v_scales);
    });
  } else {
    (void)q_norm;
    (void)k_norm;
    (void)eps;
    return q.parallel_for(
        grid, [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, rope_cos, rope_sin,
               q_out, q_dim, n_kv_heads, page_table, k_pages, k_scales, kv_dim, v_pages,
               v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          fused_qknorm_rope_kvwrite_head<false, true>(
              item, total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, nullptr,
              rope_cos, rope_sin, 0.0f, q_out, q_dim, n_kv_heads, nullptr, page_table, k_pages,
              k_scales, kv_dim, v_pages, v_scales);
        });
  }
}

template <int kThreadsPerRow, int kMaxChunks>
inline sycl::event launch_eagle3_dual_rmsnorm_concat_fast(
    sycl::queue& q, const sycl::half* embed, const sycl::half* h_state, const float* input_ln_w,
    const float* hidden_ln_w, sycl::half* qkv_in_2h, sycl::half* residual_out, int m, int hidden,
    float eps, bool norm_before_residual) {
  static_assert(kMaxChunks == 1 || kMaxChunks == 2);
  const int chunks = hidden / 64;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  return q.parallel_for(
      sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(m), 2u, kThreadsPerRow),
                        sycl::range<3>(1u, 1u, kThreadsPerRow)),
      [h_state, embed, hidden, hidden_ln_w, input_ln_w, qkv_in_2h, residual_out, chunks, inv_hidden,
       eps, norm_before_residual](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kThreadsPerRow * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int half_id = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const bool is_h = (half_id != 0);
        const sycl::half* x_row = (is_h ? h_state : embed) + static_cast<size_t>(tok) * hidden;
        const float* w_ptr = is_h ? hidden_ln_w : input_ln_w;
        sycl::half* o_row =
            qkv_in_2h + (static_cast<size_t>(tok) * 2u + static_cast<size_t>(half_id)) * hidden;
        sycl::half* r_row = residual_out + static_cast<size_t>(tok) * hidden;
        rmsnorm_fast_row<kThreadsPerRow, kMaxChunks, true>(
            x_row, w_ptr, o_row, r_row, chunks, inv_hidden, eps, lid,
            is_h && residual_out != nullptr, norm_before_residual);
      });
}

template <typename Fn>
inline bool dispatch_rmsnorm_fast_64(int hidden, sycl::event& ev, Fn&& fn) {
  if ((hidden % 64) != 0 || hidden > 8192) return false;
  if (hidden <= 1024)
    ev = fn(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
  else if (hidden <= 2048)
    ev = fn(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
  else if (hidden <= 4096)
    ev = fn(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});
  else
    ev = fn(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
  return true;
}

}  // namespace detail

sycl::event launch_rmsnorm(sycl::queue& q, const sycl::half* x, const float* weight,
                           sycl::half* out, int m, int hidden, float eps) {
  sycl::event ev;
  if (detail::dispatch_rmsnorm_fast_64(hidden, ev, [&](auto t, auto c) {
        return detail::launch_rmsnorm_fast<decltype(t)::value, decltype(c)::value>(
            q, x, weight, out, m, hidden, eps);
      })) {
    return ev;
  }
  constexpr int kThreadsPerRow = 32;
  const int chunks = hidden / 32;
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), kThreadsPerRow),
                        sycl::range<2>(1, kThreadsPerRow)),
      [x, hidden, out, chunks, eps, weight](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kThreadsPerRow * sizeof(float)>();
        const int row = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        detail::rmsnorm_fallback_row<false, false>(
            x + static_cast<size_t>(row) * hidden, weight, out + static_cast<size_t>(row) * hidden,
            nullptr, chunks, 1.0f / static_cast<float>(hidden), eps, lid, false, false);
      });
}

void anchor_norms_rope_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(
      &detail::launch_fused_qknorm_rope_kvwrite_impl<false, false, false>);
  *out++ = reinterpret_cast<void (*)()>(
      &detail::launch_fused_qknorm_rope_kvwrite_impl<false, true, false>);
  *out++ = reinterpret_cast<void (*)()>(
      &detail::launch_fused_qknorm_rope_kvwrite_impl<false, false, true>);
  *out++ = reinterpret_cast<void (*)()>(
      &detail::launch_fused_qknorm_rope_kvwrite_impl<false, true, true>);
}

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
        [chunks, hidden, num_aux, aux_slot, residual, aux_hidden](sycl::nd_item<2> item)
            SYCL_ESIMD_KERNEL {
              const int c = static_cast<int>(item.get_global_id(1));
              if (c >= chunks) return;
              const int tok = static_cast<int>(item.get_group(0));
              const size_t src_off = static_cast<size_t>(tok) * static_cast<size_t>(hidden) +
                                     static_cast<size_t>(c) * 128u;
              const size_t dst_off = (static_cast<size_t>(tok) * static_cast<size_t>(num_aux) +
                                      static_cast<size_t>(aux_slot)) *
                                         static_cast<size_t>(hidden) +
                                     static_cast<size_t>(c) * 128u;
              esimd::block_store<sycl::half, 128>(
                  aux_hidden + dst_off,
                  esimd::block_load<sycl::half, 128>(residual + src_off,
                                                     xedeek::esimd_lsc::kLoadCached64),
                  xedeek::esimd_lsc::kStoreStream64);
            });
  }
  constexpr size_t kLocal = 256u;
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(hidden);
  const size_t global = ((total + kLocal - 1u) / kLocal) * kLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
      [total, hidden, num_aux, aux_slot, aux_hidden, residual](sycl::nd_item<1> item)
          [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const size_t tok = idx / static_cast<size_t>(hidden);
            const size_t col = idx % static_cast<size_t>(hidden);
            aux_hidden[(tok * static_cast<size_t>(num_aux) + static_cast<size_t>(aux_slot)) *
                           static_cast<size_t>(hidden) +
                       col] = residual[idx];
          });
}

sycl::event launch_eagle3_dual_rmsnorm_concat(sycl::queue& q, const sycl::half* embed,
                                              const sycl::half* h_state, const float* input_ln_w,
                                              const float* hidden_ln_w, sycl::half* qkv_in_2h,
                                              sycl::half* residual_out, int m, int hidden,
                                              float eps, bool norm_before_residual) {
  sycl::event ev;
  if (detail::dispatch_rmsnorm_fast_64(hidden, ev, [&](auto t, auto c) {
        return detail::launch_eagle3_dual_rmsnorm_concat_fast<decltype(t)::value,
                                                              decltype(c)::value>(
            q, embed, h_state, input_ln_w, hidden_ln_w, qkv_in_2h, residual_out, m, hidden, eps,
            norm_before_residual);
      })) {
    return ev;
  }
  constexpr int kThreadsPerRow = 32;
  const int chunks = hidden / 32;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  return q.parallel_for(
      sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(m), 2u, kThreadsPerRow),
                        sycl::range<3>(1u, 1u, kThreadsPerRow)),
      [h_state, embed, hidden, hidden_ln_w, input_ln_w, qkv_in_2h, residual_out, chunks, inv_hidden,
       eps, norm_before_residual](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kThreadsPerRow * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int half_id = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(2));
        const bool is_h = (half_id != 0);
        const sycl::half* x_row = (is_h ? h_state : embed) + static_cast<size_t>(tok) * hidden;
        const float* w_ptr = is_h ? hidden_ln_w : input_ln_w;
        sycl::half* o_row =
            qkv_in_2h + (static_cast<size_t>(tok) * 2u + static_cast<size_t>(half_id)) * hidden;
        sycl::half* r_row = residual_out + static_cast<size_t>(tok) * hidden;
        detail::rmsnorm_fallback_row<true, true>(x_row, w_ptr, o_row, r_row, chunks, inv_hidden,
                                                 eps, lid, is_h && residual_out != nullptr,
                                                 norm_before_residual);
      });
}

sycl::event launch_residual_add_f16(sycl::queue& q, const sycl::half* a, const sycl::half* b,
                                    sycl::half* out, int m, int hidden) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(hidden);
  if ((total % 128u) == 0u) {
    const size_t chunks = total / 128u;
    constexpr size_t kLocal = 8u;
    const size_t global = ((chunks + kLocal - 1u) / kLocal) * kLocal;
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
        [chunks, a, b, out](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const size_t idx = item.get_global_linear_id();
          if (idx >= chunks) return;
          const size_t off = idx * 128u;
          auto ah = esimd::block_load<sycl::half, 128>(a + off, xedeek::esimd_lsc::kLoadCached64);
          auto bh = esimd::block_load<sycl::half, 128>(b + off, xedeek::esimd_lsc::kLoadCached64);
          esimd::simd<sycl::half, 128> oh;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            oh.select<64, 1>(h * 64) =
                esimd::simd<sycl::half, 64>(esimd::simd<float, 64>(ah.select<64, 1>(h * 64)) +
                                            esimd::simd<float, 64>(bh.select<64, 1>(h * 64)));
          }
          esimd::block_store<sycl::half, 128>(out + off, oh, xedeek::esimd_lsc::kStoreStream64);
        });
  }
  constexpr size_t kLocal = 256u;
  const size_t global = ((total + kLocal - 1u) / kLocal) * kLocal;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
      [total, out, a, b](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        const size_t idx = item.get_global_linear_id();
        if (idx >= total) return;
        out[idx] = sycl::half(static_cast<float>(a[idx]) + static_cast<float>(b[idx]));
      });
}

}  // namespace xedeek::kernels
