#include "kernels/esimd_gqa_rope.hpp"

#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace detail {

ESIMD_INLINE void quant_store_i8_chunk64(const esimd::simd<float, 64>& vf, float inv_s,
                                         int8_t* dst_ptr) {
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
  esimd::simd<int32_t, 64> qi = esimd::rnde<int32_t>(vf * inv_s);
  qi = esimd::max(esimd::min(qi, 127), -127);
  esimd::simd<int8_t, 64> qb = qi;
  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(dst_ptr),
                                   qb.bit_cast_view<uint32_t>(), kStoreProps);
}

ESIMD_INLINE void quant_store_i8_256(const esimd::simd<float, 64>& v0,
                                     const esimd::simd<float, 64>& v1,
                                     const esimd::simd<float, 64>& v2,
                                     const esimd::simd<float, 64>& v3, int8_t* pages,
                                     sycl::half* scales, const int32_t* page_table, int n_kv_heads,
                                     int kvh, int pos) {
  constexpr int kHeadDim = 256;
  constexpr int kPageTokens = 64;
  const int page_id = page_table[pos / kPageTokens];
  const int slot = pos % kPageTokens;
  const size_t scale_off = (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens + slot;

  const esimd::simd<float, 64> m01 = esimd::max(esimd::abs(v0), esimd::abs(v1));
  const esimd::simd<float, 64> m23 = esimd::max(esimd::abs(v2), esimd::abs(v3));
  const float max_abs = esimd::hmax<float>(esimd::max(m01, m23));
  const sycl::half scale_h = sycl::half((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
  const float scale_f = static_cast<float>(scale_h);
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

  const size_t data_off = scale_off * kHeadDim;
  scales[scale_off] = scale_h;
  quant_store_i8_chunk64(v0, inv_s, pages + data_off + 0u);
  quant_store_i8_chunk64(v1, inv_s, pages + data_off + 64u);
  quant_store_i8_chunk64(v2, inv_s, pages + data_off + 128u);
  quant_store_i8_chunk64(v3, inv_s, pages + data_off + 192u);
}

template <bool kHasQkNorm>
ESIMD_INLINE void apply_qknorm_prope_256(esimd::simd<float, 64>& v0, esimd::simd<float, 64>& v1,
                                         esimd::simd<float, 64>& v2, esimd::simd<float, 64>& v3,
                                         const float* norm_w, const float* rope_cos,
                                         const float* rope_sin, int pos, float eps) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfRot = 32;  // 25% partial RoPE: n_rot = 64, half = 32
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  if constexpr (kHasQkNorm) {
    const float sum_sq = esimd::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
    const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
    float inv_rms = esimd::rsqrt(rms_in);
    inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);
    v0 = (v0 * inv_rms) * esimd::block_load<float, kChunk>(norm_w + 0, kLoadProps);
    v1 = (v1 * inv_rms) * esimd::block_load<float, kChunk>(norm_w + 64, kLoadProps);
    v2 = (v2 * inv_rms) * esimd::block_load<float, kChunk>(norm_w + 128, kLoadProps);
    v3 = (v3 * inv_rms) * esimd::block_load<float, kChunk>(norm_w + 192, kLoadProps);
  } else {
    (void)norm_w;
    (void)eps;
  }
  const esimd::simd<float, kHalfRot> c = esimd::block_load<float, kHalfRot>(
      rope_cos + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
  const esimd::simd<float, kHalfRot> s = esimd::block_load<float, kHalfRot>(
      rope_sin + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
  const esimd::simd<float, kHalfRot> x0 = v0.select<kHalfRot, 1>(0);
  const esimd::simd<float, kHalfRot> x1 = v0.select<kHalfRot, 1>(kHalfRot);
  v0.select<kHalfRot, 1>(0) = x0 * c - x1 * s;
  v0.select<kHalfRot, 1>(kHalfRot) = x1 * c + x0 * s;
}

template <bool kHasQkNorm>
ESIMD_INLINE void qknorm_prope_kvwrite_head(int tok, int h, int pos, int n_heads, int n_kv_heads,
                                            int q_dim, int kv_dim, int qkv_dim, float eps,
                                            const sycl::half* qkv, const float* q_norm,
                                            const float* k_norm, const float* rope_cos,
                                            const float* rope_sin, sycl::half* q_out,
                                            int8_t* k_pages, sycl::half* k_scales, int8_t* v_pages,
                                            sycl::half* v_scales, const int32_t* page_table) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
  const sycl::half* qkv_row = qkv + static_cast<size_t>(tok) * qkv_dim;
  const sycl::half* src = qkv_row + static_cast<size_t>(h) * kHeadDim;
  if (h >= n_heads) {
    src =
        (h < n_heads + n_kv_heads)
            ? (qkv_row + q_dim + static_cast<size_t>(h - n_heads) * kHeadDim)
            : (qkv_row + q_dim + kv_dim + static_cast<size_t>(h - n_heads - n_kv_heads) * kHeadDim);
  }
  esimd::simd<float, kChunk> v0 = esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
  esimd::simd<float, kChunk> v1 = esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
  esimd::simd<float, kChunk> v2 = esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
  esimd::simd<float, kChunk> v3 = esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

  if (h < n_heads) {
    apply_qknorm_prope_256<kHasQkNorm>(v0, v1, v2, v3, q_norm, rope_cos, rope_sin, pos, eps);
    sycl::half* dst = q_out + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(h) * kHeadDim;
    esimd::block_store<sycl::half, kChunk>(dst + 0, esimd::simd<sycl::half, kChunk>(v0),
                                           kStoreProps);
    esimd::block_store<sycl::half, kChunk>(dst + 64, esimd::simd<sycl::half, kChunk>(v1),
                                           kStoreProps);
    esimd::block_store<sycl::half, kChunk>(dst + 128, esimd::simd<sycl::half, kChunk>(v2),
                                           kStoreProps);
    esimd::block_store<sycl::half, kChunk>(dst + 192, esimd::simd<sycl::half, kChunk>(v3),
                                           kStoreProps);
  } else if (h < n_heads + n_kv_heads) {
    apply_qknorm_prope_256<kHasQkNorm>(v0, v1, v2, v3, k_norm, rope_cos, rope_sin, pos, eps);
    quant_store_i8_256(v0, v1, v2, v3, k_pages, k_scales, page_table, n_kv_heads, h - n_heads, pos);
  } else {
    quant_store_i8_256(v0, v1, v2, v3, v_pages, v_scales, page_table, n_kv_heads,
                       h - n_heads - n_kv_heads, pos);
  }
}

template <bool kHasQkNorm>
inline sycl::event launch_qwen38_qknorm_prope_kvwrite_impl(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps) {
  constexpr int kHeadDim = 256;
  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  constexpr size_t kLocal = 8u;
  const size_t global_h = ((static_cast<size_t>(total_heads) + kLocal - 1u) / kLocal) * kLocal;

  // Explicit capture order preserves baseline Level Zero payload_arguments ABI verbatim.
  if constexpr (kHasQkNorm) {
    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), global_h),
                          sycl::range<2>(1u, kLocal)),
        [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, eps, q_norm, rope_cos,
         rope_sin, q_out, q_dim, n_kv_heads, k_norm, k_pages, k_scales, page_table, kv_dim, v_pages,
         v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          const int h = static_cast<int>(item.get_global_id(1));
          if (h >= total_heads) return;
          const int tok = static_cast<int>(item.get_group(0));
          const int pos = ((pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm) + tok;
          qknorm_prope_kvwrite_head<true>(tok, h, pos, n_heads, n_kv_heads, q_dim, kv_dim, qkv_dim,
                                          eps, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out,
                                          k_pages, k_scales, v_pages, v_scales, page_table);
        });
  } else {
    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), global_h),
                          sycl::range<2>(1u, kLocal)),
        [total_heads, pos_start_dev, pos_start_imm, qkv, qkv_dim, n_heads, rope_cos, rope_sin,
         q_out, q_dim, n_kv_heads, k_pages, k_scales, page_table, kv_dim, v_pages,
         v_scales](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          const int h = static_cast<int>(item.get_global_id(1));
          if (h >= total_heads) return;
          const int tok = static_cast<int>(item.get_group(0));
          const int pos = ((pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm) + tok;
          qknorm_prope_kvwrite_head<false>(tok, h, pos, n_heads, n_kv_heads, q_dim, kv_dim, qkv_dim,
                                           0.0f, qkv, nullptr, nullptr, rope_cos, rope_sin, q_out,
                                           k_pages, k_scales, v_pages, v_scales, page_table);
        });
  }
}

ESIMD_INLINE void qsa_indexer_prep_wg(int lid, int pos_base, int m, int idx_compress,
                                      float inv_compress, float eps, const sycl::half* idx_qk_f16,
                                      const float* idx_q_norm, const float* idx_k_norm,
                                      float* q_idx_out, float* k_idx_cache) {
  constexpr int kIdxQHeads = 4;
  constexpr int kIdxHeadDim = 128;
  constexpr int kIdxRowStride = (kIdxQHeads + 1) * kIdxHeadDim;
  constexpr float kInvIdxHd = 1.0f / static_cast<float>(kIdxHeadDim);
  constexpr auto kIdxLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kIdxStoreProps = xedeek::esimd_lsc::kStoreStream32;

  auto norm_128 = [&](esimd::simd<float, 64>& a, esimd::simd<float, 64>& b, const float* nw) {
    if (nw != nullptr) {
      const float ss = esimd::reduce<float>(a * a + b * b, std::plus<>{});
      const float inv_rms = esimd::rsqrt(ss * kInvIdxHd + eps);
      a = a * inv_rms * esimd::block_load<float, 64>(nw + 0, kIdxLoadProps);
      b = b * inv_rms * esimd::block_load<float, 64>(nw + 64, kIdxLoadProps);
    }
  };

  if (lid < kIdxQHeads) {
    if (q_idx_out == nullptr) return;
    const sycl::half* src = idx_qk_f16 + static_cast<size_t>(m - 1) * kIdxRowStride +
                            static_cast<size_t>(lid) * kIdxHeadDim;
    esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src + 0, kIdxLoadProps);
    esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64, kIdxLoadProps);
    norm_128(v0, v1, idx_q_norm);
    float* dst = q_idx_out + static_cast<size_t>(lid) * kIdxHeadDim;
    esimd::block_store<float, 64>(dst + 0, v0, kIdxStoreProps);
    esimd::block_store<float, 64>(dst + 64, v1, kIdxStoreProps);
    return;
  }

  if (lid == kIdxQHeads) {
    if (k_idx_cache == nullptr) return;
    for (int t = 0; t < m; ++t) {
      const int pos = pos_base + t;
      const int bid = pos / idx_compress;
      const int slot = pos % idx_compress;
      const sycl::half* src = idx_qk_f16 + static_cast<size_t>(t) * kIdxRowStride +
                              static_cast<size_t>(kIdxQHeads) * kIdxHeadDim;
      esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(src + 0, kIdxLoadProps);
      esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(src + 64, kIdxLoadProps);
      norm_128(k0, k1, idx_k_norm);
      k0 *= inv_compress;
      k1 *= inv_compress;
      float* dst = k_idx_cache + static_cast<size_t>(bid) * kIdxHeadDim;
      if (slot != 0) {
        k0 += esimd::block_load<float, 64>(dst + 0, kIdxLoadProps);
        k1 += esimd::block_load<float, 64>(dst + 64, kIdxLoadProps);
      }
      esimd::block_store<float, 64>(dst + 0, k0, kIdxStoreProps);
      esimd::block_store<float, 64>(dst + 64, k1, kIdxStoreProps);
    }
  }
}

template <bool kHasQkNorm>
inline sycl::event launch_qwen38_qknorm_prope_kvwrite_with_idx_impl(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table,
    const sycl::half* idx_qk_f16, const float* idx_q_norm, const float* idx_k_norm,
    float* q_idx_out, float* k_idx_cache, int idx_compress, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps) {
  constexpr int kHeadDim = 256;
  constexpr int kLocal = 8;

  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int head_wgs = (total_heads + kLocal - 1) / kLocal;
  const int qkv_wgs = m * head_wgs;
  const float inv_compress = 1.0f / static_cast<float>(idx_compress);

  if constexpr (kHasQkNorm) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(qkv_wgs + 1) * kLocal),
                          sycl::range<1>(static_cast<size_t>(kLocal))),
        [pos_start_dev, pos_start_imm, qkv_wgs, q_idx_out, idx_qk_f16, m, idx_q_norm, eps,
         k_idx_cache, idx_compress, idx_k_norm, inv_compress, head_wgs, total_heads, qkv, qkv_dim,
         n_heads, q_norm, rope_cos, rope_sin, q_out, q_dim, n_kv_heads, k_norm, k_pages, k_scales,
         page_table, kv_dim, v_pages, v_scales](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int wg = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(0));
          const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
          if (wg == qkv_wgs) {
            qsa_indexer_prep_wg(lid, pos_base, m, idx_compress, inv_compress, eps, idx_qk_f16,
                                idx_q_norm, idx_k_norm, q_idx_out, k_idx_cache);
            return;
          }
          const int tok = wg / head_wgs;
          const int h = (wg % head_wgs) * kLocal + lid;
          if (h >= total_heads) return;
          qknorm_prope_kvwrite_head<true>(
              tok, h, pos_base + tok, n_heads, n_kv_heads, q_dim, kv_dim, qkv_dim, eps, qkv, q_norm,
              k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales, page_table);
        });
  } else {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(qkv_wgs + 1) * kLocal),
                          sycl::range<1>(static_cast<size_t>(kLocal))),
        [pos_start_dev, pos_start_imm, qkv_wgs, q_idx_out, idx_qk_f16, m, idx_q_norm, eps,
         k_idx_cache, idx_compress, idx_k_norm, inv_compress, head_wgs, total_heads, qkv, qkv_dim,
         n_heads, rope_cos, rope_sin, q_out, q_dim, n_kv_heads, k_pages, k_scales, page_table,
         kv_dim, v_pages, v_scales](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int wg = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(0));
          const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
          if (wg == qkv_wgs) {
            qsa_indexer_prep_wg(lid, pos_base, m, idx_compress, inv_compress, eps, idx_qk_f16,
                                idx_q_norm, idx_k_norm, q_idx_out, k_idx_cache);
            return;
          }
          const int tok = wg / head_wgs;
          const int h = (wg % head_wgs) * kLocal + lid;
          if (h >= total_heads) return;
          qknorm_prope_kvwrite_head<false>(tok, h, pos_base + tok, n_heads, n_kv_heads, q_dim,
                                           kv_dim, qkv_dim, eps, qkv, nullptr, nullptr, rope_cos,
                                           rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
                                           page_table);
        });
  }
}

ESIMD_INLINE float dot_k_from_raw_256(const esimd::simd<float, 64>& qf0,
                                      const esimd::simd<float, 64>& qf1,
                                      const esimd::simd<float, 64>& qf2,
                                      const esimd::simd<float, 64>& qf3,
                                      esimd::simd<uint32_t, 64> raw) {
  auto kb = raw.bit_cast_view<int8_t>();
  esimd::simd<float, 64> acc = qf0 * esimd::simd<float, 64>(kb.select<64, 1>(0)) +
                               qf1 * esimd::simd<float, 64>(kb.select<64, 1>(64)) +
                               qf2 * esimd::simd<float, 64>(kb.select<64, 1>(128)) +
                               qf3 * esimd::simd<float, 64>(kb.select<64, 1>(192));
  return esimd::reduce<float>(acc, std::plus<>{});
}

ESIMD_INLINE void accum_v_from_raw_256(esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
                                       esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3,
                                       esimd::simd<uint32_t, 64> raw, float w) {
  auto vb = raw.bit_cast_view<int8_t>();
  o0 += esimd::simd<float, 64>(vb.select<64, 1>(0)) * w;
  o1 += esimd::simd<float, 64>(vb.select<64, 1>(64)) * w;
  o2 += esimd::simd<float, 64>(vb.select<64, 1>(128)) * w;
  o3 += esimd::simd<float, 64>(vb.select<64, 1>(192)) * w;
}

ESIMD_INLINE float dot_k_from_raw_halfq_256(esimd::simd<sycl::half, 64> qh0,
                                            esimd::simd<sycl::half, 64> qh1,
                                            esimd::simd<sycl::half, 64> qh2,
                                            esimd::simd<sycl::half, 64> qh3,
                                            esimd::simd<uint32_t, 64> raw) {
  auto kb = raw.bit_cast_view<int8_t>();
  esimd::simd<float, 32> acc =
      esimd::simd<float, 32>(qh0.select<32, 1>(0)) * esimd::simd<float, 32>(kb.select<32, 1>(0));
  acc +=
      esimd::simd<float, 32>(qh0.select<32, 1>(32)) * esimd::simd<float, 32>(kb.select<32, 1>(32));
  acc +=
      esimd::simd<float, 32>(qh1.select<32, 1>(0)) * esimd::simd<float, 32>(kb.select<32, 1>(64));
  acc +=
      esimd::simd<float, 32>(qh1.select<32, 1>(32)) * esimd::simd<float, 32>(kb.select<32, 1>(96));
  acc +=
      esimd::simd<float, 32>(qh2.select<32, 1>(0)) * esimd::simd<float, 32>(kb.select<32, 1>(128));
  acc +=
      esimd::simd<float, 32>(qh2.select<32, 1>(32)) * esimd::simd<float, 32>(kb.select<32, 1>(160));
  acc +=
      esimd::simd<float, 32>(qh3.select<32, 1>(0)) * esimd::simd<float, 32>(kb.select<32, 1>(192));
  acc +=
      esimd::simd<float, 32>(qh3.select<32, 1>(32)) * esimd::simd<float, 32>(kb.select<32, 1>(224));
  return esimd::reduce<float>(acc, std::plus<>{});
}

ESIMD_INLINE float dot_k_tok_256(esimd::simd<sycl::half, 64> qh0, esimd::simd<sycl::half, 64> qh1,
                                 esimd::simd<sycl::half, 64> qh2, esimd::simd<sycl::half, 64> qh3,
                                 const int8_t* k_tok_ptr) {
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  esimd::simd<uint32_t, 64> raw =
      esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(k_tok_ptr), kKvProps);
  return dot_k_from_raw_halfq_256(qh0, qh1, qh2, qh3, raw);
}

ESIMD_INLINE void accum_v_tok_256(esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
                                  esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3,
                                  const int8_t* v_tok_ptr, float w) {
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  esimd::simd<uint32_t, 64> raw =
      esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(v_tok_ptr), kKvProps);
  accum_v_from_raw_256(o0, o1, o2, o3, raw, w);
}

// Shared online-softmax 4-token update (rescaling o0..o3 and returning w = p * vs4).
template <bool kIsFull4>
ESIMD_INLINE esimd::simd<float, 4> online_softmax_update_4(
    esimd::simd<float, 4> dots, esimd::simd<float, 4> ks4, esimd::simd<float, 4> vs4,
    esimd::simd_mask<4> invalid, float& m_max, float& l_sum, esimd::simd<float, 64>& o0,
    esimd::simd<float, 64>& o1, esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  dots *= ks4;
  if constexpr (!kIsFull4) dots.merge(-1e30f, invalid);
  const float blk_max = esimd::hmax<float>(dots);
  const float new_max = (blk_max > m_max) ? blk_max : m_max;
  const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
  esimd::simd<float, 4> p = esimd::exp(dots - new_max);
  if constexpr (!kIsFull4) p.merge(0.0f, invalid);
  o0 *= exp_old;
  o1 *= exp_old;
  o2 *= exp_old;
  o3 *= exp_old;
  l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
  m_max = new_max;
  return p * vs4;
}

// 2-deep pipelined 4-token FP32 online softmax over 4 K/V pointers (head_dim=256).
template <bool kIsFull4>
ESIMD_INLINE void gqa_online_softmax_4_raw(
    const esimd::simd<float, 64>& qf0, const esimd::simd<float, 64>& qf1,
    const esimd::simd<float, 64>& qf2, const esimd::simd<float, 64>& qf3, const int8_t* kp0_b,
    const int8_t* kp1_b, const int8_t* kp2_b, const int8_t* kp3_b, const int8_t* vp0_b,
    const int8_t* vp1_b, const int8_t* vp2_b, const int8_t* vp3_b, esimd::simd<float, 4> ks4,
    esimd::simd<float, 4> vs4, int rem, float& m_max, float& l_sum, esimd::simd<float, 64>& o0,
    esimd::simd<float, 64>& o1, esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  constexpr float kInvSqrt256 = 0.0625f;
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  ks4 *= kInvSqrt256;

  if constexpr (kIsFull4) {
    (void)rem;
    esimd::simd<uint32_t, 64> kr0 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp0_b), kKvProps);
    esimd::simd<uint32_t, 64> kr1 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp1_b), kKvProps);
    esimd::simd<float, 4> dots;
    dots[0] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr0);
    esimd::simd<uint32_t, 64> kr2 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp2_b), kKvProps);
    dots[1] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr1);
    esimd::simd<uint32_t, 64> kr3 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp3_b), kKvProps);
    dots[2] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr2);
    dots[3] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr3);
    const esimd::simd<float, 4> w = online_softmax_update_4<true>(
        dots, ks4, vs4, esimd::simd_mask<4>(0), m_max, l_sum, o0, o1, o2, o3);

    esimd::simd<uint32_t, 64> vr0 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp0_b), kKvProps);
    esimd::simd<uint32_t, 64> vr1 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp1_b), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr0, static_cast<float>(w[0]));
    esimd::simd<uint32_t, 64> vr2 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp2_b), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr1, static_cast<float>(w[1]));
    esimd::simd<uint32_t, 64> vr3 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp3_b), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr2, static_cast<float>(w[2]));
    accum_v_from_raw_256(o0, o1, o2, o3, vr3, static_cast<float>(w[3]));
  } else {
    esimd::simd<int32_t, 4> lanes(0, 1);
    const esimd::simd_mask<4> invalid = (lanes >= rem);
    ks4.merge(0.0f, invalid);
    vs4.merge(0.0f, invalid);

    esimd::simd<float, 4> dots = 0.0f;
    dots[0] = dot_k_from_raw_256(
        qf0, qf1, qf2, qf3,
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp0_b), kKvProps));
    if (rem > 1) {
      dots[1] = dot_k_from_raw_256(
          qf0, qf1, qf2, qf3,
          esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp1_b), kKvProps));
    }
    if (rem > 2) {
      dots[2] = dot_k_from_raw_256(
          qf0, qf1, qf2, qf3,
          esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp2_b), kKvProps));
    }
    const esimd::simd<float, 4> w =
        online_softmax_update_4<false>(dots, ks4, vs4, invalid, m_max, l_sum, o0, o1, o2, o3);

    accum_v_from_raw_256(
        o0, o1, o2, o3,
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp0_b), kKvProps),
        static_cast<float>(w[0]));
    if (rem > 1) {
      accum_v_from_raw_256(
          o0, o1, o2, o3,
          esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp1_b), kKvProps),
          static_cast<float>(w[1]));
    }
    if (rem > 2) {
      accum_v_from_raw_256(
          o0, o1, o2, o3,
          esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp2_b), kKvProps),
          static_cast<float>(w[2]));
    }
  }
}

// FP16-Q low-GRF variant used by single-stage sparse decode (qh0..qh3 in 16 GRFs).
template <bool kIsFull4>
ESIMD_INLINE void sparse_online_softmax_step_256(
    const esimd::simd<sycl::half, 64>& qh0, const esimd::simd<sycl::half, 64>& qh1,
    const esimd::simd<sycl::half, 64>& qh2, const esimd::simd<sycl::half, 64>& qh3,
    const int8_t* kp0, const int8_t* kp1, const int8_t* kp2, const int8_t* kp3, const int8_t* vp0,
    const int8_t* vp1, const int8_t* vp2, const int8_t* vp3, esimd::simd<float, 4> ks4,
    esimd::simd<float, 4> vs4, int rem, float& m_max, float& l_sum, esimd::simd<float, 64>& o0,
    esimd::simd<float, 64>& o1, esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  constexpr float kInvSqrt256 = 0.0625f;
  ks4 *= kInvSqrt256;
  if constexpr (kIsFull4) {
    (void)rem;
    constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
    esimd::simd<uint32_t, 64> kr0 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp0), kKvProps);
    esimd::simd<uint32_t, 64> kr1 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp1), kKvProps);
    esimd::simd<float, 4> dots;
    dots[0] = dot_k_from_raw_halfq_256(qh0, qh1, qh2, qh3, kr0);
    esimd::simd<uint32_t, 64> kr2 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp2), kKvProps);
    dots[1] = dot_k_from_raw_halfq_256(qh0, qh1, qh2, qh3, kr1);
    esimd::simd<uint32_t, 64> kr3 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(kp3), kKvProps);
    dots[2] = dot_k_from_raw_halfq_256(qh0, qh1, qh2, qh3, kr2);
    dots[3] = dot_k_from_raw_halfq_256(qh0, qh1, qh2, qh3, kr3);
    const esimd::simd<float, 4> w = online_softmax_update_4<true>(
        dots, ks4, vs4, esimd::simd_mask<4>(0), m_max, l_sum, o0, o1, o2, o3);
    esimd::simd<uint32_t, 64> vr0 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp0), kKvProps);
    esimd::simd<uint32_t, 64> vr1 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp1), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr0, static_cast<float>(w[0]));
    esimd::simd<uint32_t, 64> vr2 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp2), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr1, static_cast<float>(w[1]));
    esimd::simd<uint32_t, 64> vr3 =
        esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(vp3), kKvProps);
    accum_v_from_raw_256(o0, o1, o2, o3, vr2, static_cast<float>(w[2]));
    accum_v_from_raw_256(o0, o1, o2, o3, vr3, static_cast<float>(w[3]));
  } else {
    esimd::simd<int32_t, 4> lanes(0, 1);
    const esimd::simd_mask<4> invalid = (lanes >= rem);
    ks4.merge(0.0f, invalid);
    vs4.merge(0.0f, invalid);
    esimd::simd<float, 4> dots = 0.0f;
    dots[0] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp0);
    if (rem > 1) dots[1] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp1);
    if (rem > 2) dots[2] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp2);
    const esimd::simd<float, 4> w =
        online_softmax_update_4<false>(dots, ks4, vs4, invalid, m_max, l_sum, o0, o1, o2, o3);
    accum_v_tok_256(o0, o1, o2, o3, vp0, static_cast<float>(w[0]));
    if (rem > 1) accum_v_tok_256(o0, o1, o2, o3, vp1, static_cast<float>(w[1]));
    if (rem > 2) accum_v_tok_256(o0, o1, o2, o3, vp2, static_cast<float>(w[2]));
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

// Shared SPLIT_KV SLM merge + fused output gate + store epilogue for head_dim=256 decode.
template <AttnGateType kGateType, bool kHasGate, int kSplitKv = 16>
ESIMD_INLINE void gqa_decode_256_slm_merge_and_store(
    int s, int tok, int head, int q_dim, float m_max, float l_sum, const esimd::simd<float, 64>& o0,
    const esimd::simd<float, 64>& o1, const esimd::simd<float, 64>& o2,
    const esimd::simd<float, 64>& o3, const sycl::half* attn_gate, sycl::half* attn_out) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kChunkD = kHeadDim / kSplitKv;  // 16 (SK=16) or 8 (SK=32) floats/thread
  constexpr uint32_t kSlmMOff = 0u;
  constexpr uint32_t kSlmLOff = static_cast<uint32_t>(kSplitKv) * 4u;
  constexpr uint32_t kSlmOOff = static_cast<uint32_t>(kSplitKv) * 8u;
  constexpr uint32_t kSplitOBytes = kHeadDim * sizeof(float);  // 1024B

  esimd::slm_block_store<float, 1>(kSlmMOff + static_cast<uint32_t>(s) * 4u,
                                   esimd::simd<float, 1>(m_max));
  esimd::slm_block_store<float, 1>(kSlmLOff + static_cast<uint32_t>(s) * 4u,
                                   esimd::simd<float, 1>(l_sum));
  if (l_sum > 0.0f) {
    const uint32_t o_off = kSlmOOff + static_cast<uint32_t>(s) * kSplitOBytes;
    esimd::slm_block_store<float, kChunk>(o_off + 0u, o0);
    esimd::slm_block_store<float, kChunk>(o_off + 256u, o1);
    esimd::slm_block_store<float, kChunk>(o_off + 512u, o2);
    esimd::slm_block_store<float, kChunk>(o_off + 768u, o3);
  }
  esimd::barrier();

  const esimd::simd<float, kSplitKv> m_all = esimd::slm_block_load<float, kSplitKv>(kSlmMOff);
  const esimd::simd<float, kSplitKv> l_all = esimd::slm_block_load<float, kSplitKv>(kSlmLOff);
  const float g_max = esimd::hmax<float>(m_all);
  esimd::simd<float, kSplitKv> w_all = esimd::exp(m_all - g_max);
  w_all.merge(0.0f, l_all <= 0.0f);
  const float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
  w_all *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

  esimd::simd<float, kChunkD> acc = 0.0f;
  const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
  for (int ks_id = 0; ks_id < kSplitKv; ++ks_id) {
    const float w = static_cast<float>(w_all[ks_id]);
    if (w > 0.0f) {
      acc += esimd::slm_block_load<float, kChunkD>(
                 kSlmOOff + static_cast<uint32_t>(ks_id) * kSplitOBytes + d_byte_off) *
             w;
    }
  }

  const size_t head_off = static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
  apply_attn_gate<kGateType, kHasGate, kChunkD>(acc, attn_gate + head_off + s * kChunkD);
  esimd::block_store<sycl::half, kChunkD>(attn_out + head_off + s * kChunkD,
                                          esimd::simd<sycl::half, kChunkD>(acc));
}

// Shared 2-pass 128-dim intra-WG SLM merge across `kSubSplits` for GQA-grouped Split-KV S1.
template <int kSplitKv, int kSubSplits>
ESIMD_INLINE void gqa_split_s1_slm_merge_256(
    int q_local, int sub, int tok, int head, int p, int m, int n_heads, float m_max, float l_sum,
    const esimd::simd<float, 64>& o0, const esimd::simd<float, 64>& o1,
    const esimd::simd<float, 64>& o2, const esimd::simd<float, 64>& o3, float* split_scratch) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kSlmMOff = 0u;
  constexpr uint32_t kSlmLOff = static_cast<uint32_t>(kMaxLocal) * 4u;
  constexpr uint32_t kSlmOOff = static_cast<uint32_t>(kMaxLocal) * 8u;
  constexpr uint32_t kSlmHalfOBytes = static_cast<uint32_t>(kHalfDim) * sizeof(float);
  constexpr auto kScratchStoreProps = xedeek::esimd_lsc::kStoreStream64;

  const uint32_t slot_idx = static_cast<uint32_t>(q_local * kSubSplits + sub);
  esimd::slm_scalar_store<float>(kSlmMOff + slot_idx * 4u, m_max);
  esimd::slm_scalar_store<float>(kSlmLOff + slot_idx * 4u, l_sum);
  const uint32_t my_o_slm = kSlmOOff + slot_idx * kSlmHalfOBytes;
  esimd::slm_block_store<float, kChunk>(my_o_slm + 0u, o0);
  esimd::slm_block_store<float, kChunk>(my_o_slm + 256u, o1);
  esimd::barrier();

  const uint32_t q_ml_base = static_cast<uint32_t>(q_local * kSubSplits) * 4u;
  const esimd::simd<float, kSubSplits> m_sub =
      esimd::slm_block_load<float, kSubSplits>(kSlmMOff + q_ml_base);
  const esimd::simd<float, kSubSplits> l_sub =
      esimd::slm_block_load<float, kSubSplits>(kSlmLOff + q_ml_base);
  const float wg_max = esimd::hmax<float>(m_sub);
  esimd::simd<float, kSubSplits> w_sub = esimd::exp(m_sub - wg_max);
  w_sub.merge(0.0f, l_sub <= 0.0f);
  const float wg_l = esimd::reduce<float>(l_sub * w_sub, std::plus<>{});

  constexpr int kMergeD = kHalfDim / kSubSplits;
  const uint32_t q_o_base = kSlmOOff + static_cast<uint32_t>(q_local * kSubSplits) * kSlmHalfOBytes;
  const uint32_t d_byte = static_cast<uint32_t>(sub * kMergeD) * sizeof(float);

  esimd::simd<float, kMergeD> acc_lo = 0.0f;
  for (int ks = 0; ks < kSubSplits; ++ks) {
    acc_lo += esimd::slm_block_load<float, kMergeD>(
                  q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
              static_cast<float>(w_sub[ks]);
  }

  const size_t ml_stride = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kSplitKv;
  const size_t ml_idx = (static_cast<size_t>(tok) * n_heads + head) * kSplitKv + p;
  float* o_dst = split_scratch + 2u * ml_stride + ml_idx * kHeadDim;
  if (sub == 0) {
    split_scratch[ml_idx] = wg_max;
    split_scratch[ml_stride + ml_idx] = wg_l;
  }
  esimd::block_store<float, kMergeD>(o_dst + sub * kMergeD, acc_lo, kScratchStoreProps);

  esimd::barrier();
  esimd::slm_block_store<float, kChunk>(my_o_slm + 0u, o2);
  esimd::slm_block_store<float, kChunk>(my_o_slm + 256u, o3);
  esimd::barrier();

  esimd::simd<float, kMergeD> acc_hi = 0.0f;
  for (int ks = 0; ks < kSubSplits; ++ks) {
    acc_hi += esimd::slm_block_load<float, kMergeD>(
                  q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
              static_cast<float>(w_sub[ks]);
  }
  esimd::block_store<float, kMergeD>(o_dst + kHalfDim + sub * kMergeD, acc_hi, kScratchStoreProps);
}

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

// Shared dense paged-KV 4-token loop used by both single-stage and 2-stage split-KV GQA decode.
template <bool kHalfQ = false>
ESIMD_INLINE void gqa_dense_kv_loop_256(int kv_begin, int kv_end, int tok, int head, int kvh,
                                        int q_dim, int n_kv_heads, const sycl::half* q_rot,
                                        const int8_t* k_pages, const sycl::half* k_scales,
                                        const int8_t* v_pages, const sycl::half* v_scales,
                                        const int32_t* page_table, float& m_max, float& l_sum,
                                        esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
                                        esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  if (kv_begin >= kv_end) return;
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kPageTokens = 64;
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;

  const sycl::half* q_ptr =
      q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
  using QElem = std::conditional_t<kHalfQ, sycl::half, float>;
  const esimd::simd<QElem, kChunk> q0 = esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
  const esimd::simd<QElem, kChunk> q1 = esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
  const esimd::simd<QElem, kChunk> q2 =
      esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
  const esimd::simd<QElem, kChunk> q3 =
      esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

  const int p_end = (kv_end - 1) / kPageTokens;
  for (int p_idx = kv_begin / kPageTokens; p_idx <= p_end; ++p_idx) {
    const int page_id = page_table[p_idx];
    const int page_tok0 = p_idx * kPageTokens;
    const int slot_begin = (kv_begin > page_tok0) ? (kv_begin - page_tok0) : 0;
    const int slot_end =
        (kv_end < page_tok0 + kPageTokens) ? (kv_end - page_tok0) : kPageTokens;
    const size_t page_scale_base =
        (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens;
    const size_t page_data_base = page_scale_base * kHeadDim;
    for (int slot = slot_begin; slot < slot_end; slot += 4) {
      const int rem = slot_end - slot;
      const size_t scale_off = page_scale_base + static_cast<size_t>(slot);
      const size_t blk_off = page_data_base + static_cast<size_t>(slot) * kHeadDim;
      esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(k_scales + scale_off), kScaleProps);
      esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(v_scales + scale_off), kScaleProps);
      const esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
      const esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
      const int8_t* kp0 = k_pages + blk_off;
      const int8_t* vp0 = v_pages + blk_off;
      if (rem >= 4) {
        if constexpr (kHalfQ) {
          sparse_online_softmax_step_256<true>(q0, q1, q2, q3, kp0, kp0 + 256u, kp0 + 512u,
                                               kp0 + 768u, vp0, vp0 + 256u, vp0 + 512u, vp0 + 768u,
                                               ks4, vs4, rem, m_max, l_sum, o0, o1, o2, o3);
        } else {
          gqa_online_softmax_4_raw<true>(q0, q1, q2, q3, kp0, kp0 + 256u, kp0 + 512u, kp0 + 768u,
                                         vp0, vp0 + 256u, vp0 + 512u, vp0 + 768u, ks4, vs4, rem,
                                         m_max, l_sum, o0, o1, o2, o3);
        }
      } else {
        if constexpr (kHalfQ) {
          sparse_online_softmax_step_256<false>(q0, q1, q2, q3, kp0, kp0 + 256u, kp0 + 512u,
                                                nullptr, vp0, vp0 + 256u, vp0 + 512u, nullptr, ks4,
                                                vs4, rem, m_max, l_sum, o0, o1, o2, o3);
        } else {
          gqa_online_softmax_4_raw<false>(q0, q1, q2, q3, kp0, kp0 + 256u, kp0 + 512u, nullptr, vp0,
                                          vp0 + 256u, vp0 + 512u, nullptr, ks4, vs4, rem, m_max,
                                          l_sum, o0, o1, o2, o3);
        }
      }
    }
  }
}

template <AttnGateType kGateType, bool kHasGate, int kSplitKv>
ESIMD_INLINE void gqa_decode_256_run(int wg, int s, int n_heads, int gqa_ratio,
                                     const int32_t* pos_start_dev, int pos_start_imm,
                                     const sycl::half* q_rot, int q_dim, const int32_t* page_table,
                                     int n_kv_heads, const sycl::half* k_scales,
                                     const sycl::half* v_scales, const int8_t* k_pages,
                                     const int8_t* v_pages, const sycl::half* attn_gate,
                                     sycl::half* attn_out) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kSplitKv) * (8u + kHeadDim * sizeof(float));
  esimd::slm_init<kTotalSlmBytes>();
  const int tok = wg / n_heads;
  const int head = wg % n_heads;
  const int kvh = head / gqa_ratio;
  const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
  int kv_begin = 0, kv_end = 0;
  compute_split_range(pos_base + tok + 1, s, kSplitKv, kv_begin, kv_end);
  float m_max = -1e30f, l_sum = 0.0f;
  esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  gqa_dense_kv_loop_256(kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, q_rot, k_pages,
                        k_scales, v_pages, v_scales, page_table, m_max, l_sum, o0, o1, o2, o3);
  gqa_decode_256_slm_merge_and_store<kGateType, kHasGate, kSplitKv>(
      s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, attn_gate, attn_out);
}

template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_qwen38_gqa_decode_256_impl(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, sycl::half* attn_out, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kSplitKv = 32;

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  if constexpr (kHasGate) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, pos_start_dev, pos_start_imm, q_rot, q_dim, page_table, n_kv_heads,
         k_scales, v_scales, k_pages, v_pages, attn_gate, attn_out](sycl::nd_item<1> item)
            SYCL_ESIMD_KERNEL {
              gqa_decode_256_run<kGateType, true, kSplitKv>(
                  static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(0)),
                  n_heads, gqa_ratio, pos_start_dev, pos_start_imm, q_rot, q_dim, page_table,
                  n_kv_heads, k_scales, v_scales, k_pages, v_pages, attn_gate, attn_out);
            });
  } else {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, pos_start_dev, pos_start_imm, q_rot, q_dim, page_table, n_kv_heads,
         k_scales, v_scales, k_pages, v_pages, attn_out](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          gqa_decode_256_run<kGateType, false, kSplitKv>(
              static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(0)), n_heads,
              gqa_ratio, pos_start_dev, pos_start_imm, q_rot, q_dim, page_table, n_kv_heads,
              k_scales, v_scales, k_pages, v_pages, nullptr, attn_out);
        });
  }
}

template <int kSplitKv, int kSubSplits>
inline sycl::event launch_qwen38_gqa_decode_256_split_s1_impl(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    float* split_scratch, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kMaxLocal) * (8u + static_cast<uint32_t>(kHalfDim) * sizeof(float));

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [gqa_ratio, n_kv_heads, pos_start_dev, pos_start_imm, q_rot, q_dim, page_table, k_scales,
       v_scales, k_pages, v_pages, m, n_heads,
       split_scratch](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sub = lid / gqa_ratio;
        const int q_local = lid % gqa_ratio;
        const int p = wg % kSplitKv;
        const int wg_kv = wg / kSplitKv;
        const int tok = wg_kv / n_kv_heads;
        const int kvh = wg_kv % n_kv_heads;
        const int head = kvh * gqa_ratio + q_local;

        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        int kv_begin = 0, kv_end = 0;
        compute_split_range(pos_base + tok + 1, p * kSubSplits + sub, kTotalSplits, kv_begin,
                            kv_end);
        float m_max = -1e30f, l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        gqa_dense_kv_loop_256<true>(kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, q_rot,
                                    k_pages, k_scales, v_pages, v_scales, page_table, m_max, l_sum,
                                    o0, o1, o2, o3);
        gqa_split_s1_slm_merge_256<kSplitKv, kSubSplits>(
            q_local, sub, tok, head, p, m, n_heads, m_max, l_sum, o0, o1, o2, o3, split_scratch);
      });
}

template <AttnGateType kGateType, bool kHasGate, int kSplitKv>
inline sycl::event launch_qwen38_gqa_decode_256_split_s2_impl(sycl::queue& q,
                                                              const float* split_scratch,
                                                              const sycl::half* attn_gate,
                                                              sycl::half* attn_out, int m,
                                                              int n_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kLocal = 8;
  constexpr int kChunkD = 8;

  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * 4u;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int qtr_id = wg & 3;
        const int th = wg >> 2;
        const int tok = th / n_heads;
        const int head = th % n_heads;
        const int d_off = qtr_id * 64 + lid * kChunkD;

        constexpr auto kL2Props = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kOutStoreProps = xedeek::esimd_lsc::kStoreStream16;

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

        const size_t head_off =
            static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
        if constexpr (kHasGate) {
          apply_attn_gate<kGateType, true, kChunkD>(acc, attn_gate + head_off + d_off);
        }
        esimd::block_store<sycl::half, kChunkD>(
            attn_out + head_off + d_off, esimd::simd<sycl::half, kChunkD>(acc), kOutStoreProps);
      });
}

ESIMD_INLINE size_t sparse_tok_scale_off(const int32_t* page_table, int pos, size_t kv_page_stride,
                                         size_t kv_head_base) {
  return static_cast<size_t>(page_table[pos >> 6]) * kv_page_stride + kv_head_base +
         static_cast<size_t>(pos & 63);
}

template <bool kDualSource>
ESIMD_INLINE void resolve_sparse_tok_ptr(int pos, int vram_cap_tokens, size_t kv_page_stride,
                                         size_t kv_head_base, const int32_t* page_table_v,
                                         const int8_t* k_pages_v, const sycl::half* k_scales_v,
                                         const int8_t* v_pages_v, const sycl::half* v_scales_v,
                                         const int32_t* page_table_h, const int8_t* k_pages_h,
                                         const sycl::half* k_scales_h, const int8_t* v_pages_h,
                                         const sycl::half* v_scales_h, const int8_t*& kp_out,
                                         const int8_t*& vp_out, float& ks_out, float& vs_out) {
  const bool use_h = kDualSource && (pos >= vram_cap_tokens);
  const int32_t* pt = use_h ? page_table_h : page_table_v;
  const int8_t* kp = use_h ? k_pages_h : k_pages_v;
  const sycl::half* ks = use_h ? k_scales_h : k_scales_v;
  const int8_t* vp = use_h ? v_pages_h : v_pages_v;
  const sycl::half* vs = use_h ? v_scales_h : v_scales_v;
  const size_t s_off = sparse_tok_scale_off(pt, pos, kv_page_stride, kv_head_base);
  const size_t data_off = s_off * 256u;
  kp_out = kp + data_off;
  vp_out = vp + data_off;
  ks_out = static_cast<float>(ks[s_off]);
  vs_out = static_cast<float>(vs[s_off]);
}

template <bool kSplitFp32Q, bool kIsFull4, typename QElem>
ESIMD_INLINE void sparse_step_dispatch(
    const esimd::simd<QElem, 64>& q0, const esimd::simd<QElem, 64>& q1,
    const esimd::simd<QElem, 64>& q2, const esimd::simd<QElem, 64>& q3, const int8_t* kp0,
    const int8_t* kp1, const int8_t* kp2, const int8_t* kp3, const int8_t* vp0, const int8_t* vp1,
    const int8_t* vp2, const int8_t* vp3, esimd::simd<float, 4> ks4, esimd::simd<float, 4> vs4,
    int rem, float& m_max, float& l_sum, esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
    esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  if constexpr (kSplitFp32Q) {
    gqa_online_softmax_4_raw<kIsFull4>(q0, q1, q2, q3, kp0, kp1, kp2, kp3, vp0, vp1, vp2, vp3, ks4,
                                       vs4, rem, m_max, l_sum, o0, o1, o2, o3);
  } else {
    sparse_online_softmax_step_256<kIsFull4>(q0, q1, q2, q3, kp0, kp1, kp2, kp3, vp0, vp1, vp2, vp3,
                                             ks4, vs4, rem, m_max, l_sum, o0, o1, o2, o3);
  }
}

// Unified sparse KV attention loop covering all 4 variants:
//   - kDualSource = false/true (single VRAM vs VRAM+Host USM dual-tier)
//   - kSplitFp32Q = false (single-stage FP16 Q, 16 GRFs) vs true (split-S1 FP32 Q + contiguous-4 fast path)
template <bool kDualSource, bool kSplitFp32Q>
ESIMD_INLINE void gqa_sparse_kv_loop_256(
    int kv_begin, int kv_end, int tok, int head, int kvh, int q_dim, int n_kv_heads,
    int row_slot_stride, int vram_cap_tokens, const sycl::half* q_rot, const int32_t* row_slots,
    const int8_t* k_pages_v, const sycl::half* k_scales_v, const int8_t* v_pages_v,
    const sycl::half* v_scales_v, const int32_t* page_table_v, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, float& m_max, float& l_sum, esimd::simd<float, 64>& o0,
    esimd::simd<float, 64>& o1, esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3) {
  if (kv_begin >= kv_end) return;
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kPageTokens = 64;
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;
  constexpr auto kIdxProps = xedeek::esimd_lsc::kLoadCached4;

  const sycl::half* q_ptr =
      q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
  using QElem = std::conditional_t<kSplitFp32Q, float, sycl::half>;
  const esimd::simd<QElem, kChunk> q0 = esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
  const esimd::simd<QElem, kChunk> q1 = esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
  const esimd::simd<QElem, kChunk> q2 =
      esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
  const esimd::simd<QElem, kChunk> q3 =
      esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

  const int32_t* row_ptr = row_slots + static_cast<size_t>(tok) * row_slot_stride;
  const size_t kv_head_base = static_cast<size_t>(kvh) * kPageTokens;
  const size_t kv_page_stride = static_cast<size_t>(n_kv_heads) * kPageTokens;

  for (int idx = kv_begin; idx < kv_end; idx += 4) {
    const int rem = kv_end - idx;
    const int8_t *kp0 = nullptr, *kp1 = nullptr, *kp2 = nullptr, *kp3 = nullptr;
    const int8_t *vp0 = nullptr, *vp1 = nullptr, *vp2 = nullptr, *vp3 = nullptr;
    esimd::simd<float, 4> ks4 = 0.0f, vs4 = 0.0f;
    float ks_t = 0.0f, vs_t = 0.0f;

    if (rem >= 4) {
      int t0, t1, t2, t3;
      if constexpr (kSplitFp32Q) {
        const esimd::simd<int32_t, 4> t4 = esimd::block_load<int32_t, 4>(row_ptr + idx, kIdxProps);
        t0 = static_cast<int>(t4[0]);
        t1 = static_cast<int>(t4[1]);
        t2 = static_cast<int>(t4[2]);
        t3 = static_cast<int>(t4[3]);
        const bool same_tier = !kDualSource || ((t0 < vram_cap_tokens) == (t3 < vram_cap_tokens));
        if (same_tier && ((t0 & 3) == 0) && (t1 == t0 + 1) && (t2 == t0 + 2) && (t3 == t0 + 3)) {
          const bool use_h = kDualSource && (t0 >= vram_cap_tokens);
          const int32_t* pt = use_h ? page_table_h : page_table_v;
          const int8_t* kp = use_h ? k_pages_h : k_pages_v;
          const sycl::half* ks = use_h ? k_scales_h : k_scales_v;
          const int8_t* vp = use_h ? v_pages_h : v_pages_v;
          const sycl::half* vs = use_h ? v_scales_h : v_scales_v;
          const size_t s0 = sparse_tok_scale_off(pt, t0, kv_page_stride, kv_head_base);
          esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
              reinterpret_cast<const uint32_t*>(ks + s0), kScaleProps);
          esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
              reinterpret_cast<const uint32_t*>(vs + s0), kScaleProps);
          const size_t d0 = s0 * kHeadDim;
          sparse_step_dispatch<kSplitFp32Q, true>(
              q0, q1, q2, q3, kp + d0, kp + d0 + 256u, kp + d0 + 512u, kp + d0 + 768u, vp + d0,
              vp + d0 + 256u, vp + d0 + 512u, vp + d0 + 768u, ks_raw.bit_cast_view<sycl::half>(),
              vs_raw.bit_cast_view<sycl::half>(), rem, m_max, l_sum, o0, o1, o2, o3);
          continue;
        }
      } else {
        t0 = row_ptr[idx + 0];
        t1 = row_ptr[idx + 1];
        t2 = row_ptr[idx + 2];
        t3 = row_ptr[idx + 3];
      }
      resolve_sparse_tok_ptr<kDualSource>(t0, vram_cap_tokens, kv_page_stride, kv_head_base,
                                          page_table_v, k_pages_v, k_scales_v, v_pages_v,
                                          v_scales_v, page_table_h, k_pages_h, k_scales_h,
                                          v_pages_h, v_scales_h, kp0, vp0, ks_t, vs_t);
      ks4[0] = ks_t;
      vs4[0] = vs_t;
      resolve_sparse_tok_ptr<kDualSource>(t1, vram_cap_tokens, kv_page_stride, kv_head_base,
                                          page_table_v, k_pages_v, k_scales_v, v_pages_v,
                                          v_scales_v, page_table_h, k_pages_h, k_scales_h,
                                          v_pages_h, v_scales_h, kp1, vp1, ks_t, vs_t);
      ks4[1] = ks_t;
      vs4[1] = vs_t;
      resolve_sparse_tok_ptr<kDualSource>(t2, vram_cap_tokens, kv_page_stride, kv_head_base,
                                          page_table_v, k_pages_v, k_scales_v, v_pages_v,
                                          v_scales_v, page_table_h, k_pages_h, k_scales_h,
                                          v_pages_h, v_scales_h, kp2, vp2, ks_t, vs_t);
      ks4[2] = ks_t;
      vs4[2] = vs_t;
      resolve_sparse_tok_ptr<kDualSource>(t3, vram_cap_tokens, kv_page_stride, kv_head_base,
                                          page_table_v, k_pages_v, k_scales_v, v_pages_v,
                                          v_scales_v, page_table_h, k_pages_h, k_scales_h,
                                          v_pages_h, v_scales_h, kp3, vp3, ks_t, vs_t);
      ks4[3] = ks_t;
      vs4[3] = vs_t;
      sparse_step_dispatch<kSplitFp32Q, true>(q0, q1, q2, q3, kp0, kp1, kp2, kp3, vp0, vp1, vp2,
                                              vp3, ks4, vs4, rem, m_max, l_sum, o0, o1, o2, o3);
    } else {
      resolve_sparse_tok_ptr<kDualSource>(row_ptr[idx + 0], vram_cap_tokens, kv_page_stride,
                                          kv_head_base, page_table_v, k_pages_v, k_scales_v,
                                          v_pages_v, v_scales_v, page_table_h, k_pages_h,
                                          k_scales_h, v_pages_h, v_scales_h, kp0, vp0, ks_t, vs_t);
      ks4[0] = ks_t;
      vs4[0] = vs_t;
      if (rem > 1) {
        resolve_sparse_tok_ptr<kDualSource>(
            row_ptr[idx + 1], vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
            k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h, k_pages_h, k_scales_h,
            v_pages_h, v_scales_h, kp1, vp1, ks_t, vs_t);
        ks4[1] = ks_t;
        vs4[1] = vs_t;
      }
      if (rem > 2) {
        resolve_sparse_tok_ptr<kDualSource>(
            row_ptr[idx + 2], vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
            k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h, k_pages_h, k_scales_h,
            v_pages_h, v_scales_h, kp2, vp2, ks_t, vs_t);
        ks4[2] = ks_t;
        vs4[2] = vs_t;
      }
      sparse_step_dispatch<kSplitFp32Q, false>(q0, q1, q2, q3, kp0, kp1, kp2, nullptr, vp0, vp1,
                                               vp2, nullptr, ks4, vs4, rem, m_max, l_sum, o0, o1,
                                               o2, o3);
    }
  }
}

template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_qwen38_gqa_sparse_decode_256_impl(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kSplitKv = 16;
  constexpr uint32_t kTotalSlmBytes = 128u + static_cast<uint32_t>(kSplitKv) * kHeadDim * 4u;

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  if constexpr (kHasGate) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, row_counts, q_rot, q_dim, row_slots, row_slot_stride, n_kv_heads,
         page_table, k_scales, v_scales, k_pages, v_pages, attn_gate,
         attn_out](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kTotalSlmBytes>();
          const int wg = static_cast<int>(item.get_group(0));
          const int s = static_cast<int>(item.get_local_id(0));
          const int tok = wg / n_heads, head = wg % n_heads, kvh = head / gqa_ratio;
          int kv_begin = 0, kv_end = 0;
          compute_split_range(row_counts[tok], s, kSplitKv, kv_begin, kv_end);
          float m_max = -1e30f, l_sum = 0.0f;
          esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
          gqa_sparse_kv_loop_256<false, false>(
              kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride, 0, q_rot,
              row_slots, k_pages, k_scales, v_pages, v_scales, page_table, nullptr, nullptr,
              nullptr, nullptr, nullptr, m_max, l_sum, o0, o1, o2, o3);
          gqa_decode_256_slm_merge_and_store<kGateType, true>(s, tok, head, q_dim, m_max, l_sum, o0,
                                                              o1, o2, o3, attn_gate, attn_out);
        });
  } else {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, row_counts, q_rot, q_dim, row_slots, row_slot_stride, n_kv_heads,
         page_table, k_scales, v_scales, k_pages, v_pages, attn_out](sycl::nd_item<1> item)
            SYCL_ESIMD_KERNEL {
              esimd::slm_init<kTotalSlmBytes>();
              const int wg = static_cast<int>(item.get_group(0));
              const int s = static_cast<int>(item.get_local_id(0));
              const int tok = wg / n_heads, head = wg % n_heads, kvh = head / gqa_ratio;
              int kv_begin = 0, kv_end = 0;
              compute_split_range(row_counts[tok], s, kSplitKv, kv_begin, kv_end);
              float m_max = -1e30f, l_sum = 0.0f;
              esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
              gqa_sparse_kv_loop_256<false, false>(
                  kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride, 0, q_rot,
                  row_slots, k_pages, k_scales, v_pages, v_scales, page_table, nullptr, nullptr,
                  nullptr, nullptr, nullptr, m_max, l_sum, o0, o1, o2, o3);
              gqa_decode_256_slm_merge_and_store<AttnGateType::kNone, false>(
                  s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, nullptr, attn_out);
            });
  }
}

template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_qwen38_gqa_usm_sparse_decode_256_impl(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kSplitKv = 16;
  constexpr uint32_t kTotalSlmBytes = 128u + static_cast<uint32_t>(kSplitKv) * kHeadDim * 4u;

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  if constexpr (kHasGate) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, row_counts, q_rot, q_dim, row_slots, row_slot_stride, n_kv_heads,
         vram_cap_tokens, page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
         k_pages_h, k_scales_h, v_pages_h, v_scales_h, attn_gate, attn_out](sycl::nd_item<1> item)
            SYCL_ESIMD_KERNEL {
              esimd::slm_init<kTotalSlmBytes>();
              const int wg = static_cast<int>(item.get_group(0));
              const int s = static_cast<int>(item.get_local_id(0));
              const int tok = wg / n_heads, head = wg % n_heads, kvh = head / gqa_ratio;
              int kv_begin = 0, kv_end = 0;
              compute_split_range(row_counts[tok], s, kSplitKv, kv_begin, kv_end);
              float m_max = -1e30f, l_sum = 0.0f;
              esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
              gqa_sparse_kv_loop_256<true, false>(
                  kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride,
                  vram_cap_tokens, q_rot, row_slots, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                  page_table_v, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, m_max,
                  l_sum, o0, o1, o2, o3);
              gqa_decode_256_slm_merge_and_store<kGateType, true>(
                  s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, attn_gate, attn_out);
            });
  } else {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
        [n_heads, gqa_ratio, row_counts, q_rot, q_dim, row_slots, row_slot_stride, n_kv_heads,
         vram_cap_tokens, page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
         k_pages_h, k_scales_h, v_pages_h, v_scales_h, attn_out](sycl::nd_item<1> item)
            SYCL_ESIMD_KERNEL {
              esimd::slm_init<kTotalSlmBytes>();
              const int wg = static_cast<int>(item.get_group(0));
              const int s = static_cast<int>(item.get_local_id(0));
              const int tok = wg / n_heads, head = wg % n_heads, kvh = head / gqa_ratio;
              int kv_begin = 0, kv_end = 0;
              compute_split_range(row_counts[tok], s, kSplitKv, kv_begin, kv_end);
              float m_max = -1e30f, l_sum = 0.0f;
              esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
              gqa_sparse_kv_loop_256<true, false>(
                  kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride,
                  vram_cap_tokens, q_rot, row_slots, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                  page_table_v, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, m_max,
                  l_sum, o0, o1, o2, o3);
              gqa_decode_256_slm_merge_and_store<AttnGateType::kNone, false>(
                  s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, nullptr, attn_out);
            });
  }
}

template <int kSplitKv, int kSubSplits>
inline sycl::event launch_qwen38_gqa_sparse_decode_256_split_s1_impl(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    const int32_t* row_slots, const int32_t* row_counts, int row_slot_stride, float* split_scratch,
    int m, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kMaxLocal) * (8u + static_cast<uint32_t>(kHalfDim) * sizeof(float));

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [gqa_ratio, n_kv_heads, row_counts, q_rot, q_dim, row_slots, row_slot_stride, page_table,
       k_scales, v_scales, k_pages, v_pages, m, n_heads,
       split_scratch](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sub = lid / gqa_ratio, q_local = lid % gqa_ratio;
        const int p = wg % kSplitKv, wg_kv = wg / kSplitKv;
        const int tok = wg_kv / n_kv_heads, kvh = wg_kv % n_kv_heads;
        const int head = kvh * gqa_ratio + q_local;
        int kv_begin = 0, kv_end = 0;
        compute_split_range(row_counts[tok], p * kSubSplits + sub, kTotalSplits, kv_begin, kv_end);
        float m_max = -1e30f, l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        gqa_sparse_kv_loop_256<false, true>(
            kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride, 0, q_rot,
            row_slots, k_pages, k_scales, v_pages, v_scales, page_table, nullptr, nullptr, nullptr,
            nullptr, nullptr, m_max, l_sum, o0, o1, o2, o3);
        gqa_split_s1_slm_merge_256<kSplitKv, kSubSplits>(
            q_local, sub, tok, head, p, m, n_heads, m_max, l_sum, o0, o1, o2, o3, split_scratch);
      });
}

template <int kSplitKv, int kSubSplits>
inline sycl::event launch_qwen38_gqa_usm_sparse_decode_256_split_s1_impl(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages_v, const sycl::half* k_scales_v,
    const int8_t* v_pages_v, const sycl::half* v_scales_v, const int32_t* page_table_v,
    int vram_cap_tokens, const int8_t* k_pages_h, const sycl::half* k_scales_h,
    const int8_t* v_pages_h, const sycl::half* v_scales_h, const int32_t* page_table_h,
    const int32_t* row_slots, const int32_t* row_counts, int row_slot_stride, float* split_scratch,
    int m, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kMaxLocal) * (8u + static_cast<uint32_t>(kHalfDim) * sizeof(float));

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [gqa_ratio, n_kv_heads, row_counts, q_rot, q_dim, row_slots, row_slot_stride, vram_cap_tokens,
       page_table_v, page_table_h, k_pages_v, k_pages_h, k_scales_v, k_scales_h, v_pages_v,
       v_pages_h, v_scales_v, v_scales_h, m, n_heads,
       split_scratch](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sub = lid / gqa_ratio, q_local = lid % gqa_ratio;
        const int p = wg % kSplitKv, wg_kv = wg / kSplitKv;
        const int tok = wg_kv / n_kv_heads, kvh = wg_kv % n_kv_heads;
        const int head = kvh * gqa_ratio + q_local;
        int kv_begin = 0, kv_end = 0;
        compute_split_range(row_counts[tok], p * kSubSplits + sub, kTotalSplits, kv_begin, kv_end);
        float m_max = -1e30f, l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        gqa_sparse_kv_loop_256<true, true>(
            kv_begin, kv_end, tok, head, kvh, q_dim, n_kv_heads, row_slot_stride, vram_cap_tokens,
            q_rot, row_slots, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v, k_pages_h,
            k_scales_h, v_pages_h, v_scales_h, page_table_h, m_max, l_sum, o0, o1, o2, o3);
        gqa_split_s1_slm_merge_256<kSplitKv, kSubSplits>(
            q_local, sub, tok, head, p, m, n_heads, m_max, l_sum, o0, o1, o2, o3, split_scratch);
      });
}

// 0-spill head_dim=256 XMX DPAS Causal Prefill Attention over INT8 Paged KV
// with fused output gate (BM=32 queries/WG, BN=16 KV tokens/tile, 16 threads/WG,
// 24.64 KiB SLM -> 2 WGs/Xe-core, 64 GRFs for O accumulator).
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_qwen38_gqa_prefill_256_impl(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, sycl::half* attn_out, int m, int pos_start, int n_heads,
    int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kPageTokens = 64;
  constexpr int kWgThreads = 16;
  constexpr int kMQ = 2;
  constexpr int kBM = kWgThreads * kMQ;  // 32 queries/WG
  constexpr int kBN = 16;                // 16 KV tokens/tile (quarter page)
  constexpr float kInvSqrt256 = 0.0625f;

  constexpr uint32_t kQSlmOff = 0u;
  constexpr uint32_t kQSlmBytes = kBM * kHeadDim * sizeof(sycl::half);
  constexpr uint32_t kKsSlmOff = kQSlmOff + kQSlmBytes;
  constexpr uint32_t kKsSlmBytes = kBN * sizeof(float);
  constexpr uint32_t kKvSlmOff = kKsSlmOff + kKsSlmBytes;
  constexpr uint32_t kKvSlmBytes = kBN * kHeadDim * sizeof(sycl::half);
  constexpr uint32_t kTotalSlmBytes = kKvSlmOff + kKvSlmBytes;

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int q_wg_tiles = (m + kBM - 1) / kBM;
  const size_t num_wgs = static_cast<size_t>(n_heads) * static_cast<size_t>(q_wg_tiles);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kWgThreads), sycl::range<1>(kWgThreads)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int head = wg / q_wg_tiles;
        const int qb_wg = wg % q_wg_tiles;
        const int kvh = head / gqa_ratio;

        const int wg_m0 = qb_wg * kBM;
        const int wg_valid_m = ((m - wg_m0) < kBM) ? (m - wg_m0) : kBM;
        const int wg_max_kv = pos_start + wg_m0 + wg_valid_m;

        const int m_thr = wg_m0 + lid * kMQ;
        int valid_q = m - m_thr;
        if (valid_q < 0) valid_q = 0;
        if (valid_q > kMQ) valid_q = kMQ;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 16) * 64u;
        if (valid_q > 0) {
          const sycl::half* q0_ptr = q_rot + static_cast<size_t>(m_thr) * q_dim + head * kHeadDim;
          const sycl::half* q1_ptr =
              q_rot + static_cast<size_t>(m_thr + 1) * q_dim + head * kHeadDim;
          for (int qchunk = 0; qchunk < 4; ++qchunk) {
            esimd::simd<sycl::half, 64> r0 =
                esimd::block_load<sycl::half, 64>(q0_ptr + qchunk * 64, kLoadProps);
            esimd::simd<sycl::half, 64> r1 = 0;
            if (valid_q > 1) {
              r1 = esimd::block_load<sycl::half, 64>(q1_ptr + qchunk * 64, kLoadProps);
            }
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              const int dstep = qchunk * 4 + sub;
              esimd::simd<sycl::half, kMQ * 16> a_blk;
              a_blk.select<16, 1>(0) = r0.select<16, 1>(sub * 16);
              a_blk.select<16, 1>(16) = r1.select<16, 1>(sub * 16);
              esimd::slm_block_store<sycl::half, kMQ * 16>(
                  q_thr_base + static_cast<uint32_t>(dstep) * 64u, a_blk);
            }
          }
        }

        float m_max[kMQ] = {-1e30f, -1e30f};
        float l_sum[kMQ] = {0.0f, 0.0f};
        esimd::simd<float, kMQ * 8> o_tile[32];
#pragma unroll
        for (int db = 0; db < 32; ++db) {
          o_tile[db] = 0.0f;
        }

        const int k_nb = lid >> 3;
        const int k_n = lid & 7;
        const int v_p = lid >> 1;
        const int v_half = lid & 1;
        const esimd::simd<uint32_t, 8> k_poffs(static_cast<uint32_t>(k_n) * 4u, 32u);
        const esimd::simd<int32_t, kBN> lanes16(0, 1);

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          const int pid = page_table[kv0 / kPageTokens];
          const int slot0 = kv0 & (kPageTokens - 1);
          const size_t page_sc_base = (static_cast<size_t>(pid) * n_kv_heads + kvh) * kPageTokens;

          const int kt = kv0 + lid;
          const size_t my_k_sc = page_sc_base + static_cast<size_t>(slot0 + lid);
          const float ks_val =
              (kt < wg_max_kv) ? (static_cast<float>(k_scales[my_k_sc]) * kInvSqrt256) : 0.0f;
          esimd::slm_block_store<float, 1>(kKsSlmOff + static_cast<uint32_t>(lid) * 4u,
                                           esimd::simd<float, 1>(ks_val));

          esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
              reinterpret_cast<const uint32_t*>(k_pages + my_k_sc * kHeadDim), kLoadProps);
          auto k_b = k_raw.bit_cast_view<int8_t>();
          for (int dstep = 0; dstep < 16; ++dstep) {
            esimd::simd<sycl::half, 16> kh = k_b.select<16, 1>(dstep * 16);
            const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 16 + dstep) * 256u;
            esimd::slm_scatter<uint32_t, 8>(k_poffs + blk_base, kh.bit_cast_view<uint32_t>());
          }
          esimd::barrier();

          esimd::simd<float, kMQ * 8> s0 = 0.0f;
          esimd::simd<float, kMQ * 8> s1 = 0.0f;
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            for (int dstep = 0; dstep < 16; ++dstep) {
              const esimd::simd<sycl::half, kMQ * 16> A =
                  esimd::slm_block_load<sycl::half, kMQ * 16>(q_thr_base +
                                                              static_cast<uint32_t>(dstep) * 64u);
              const esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(dstep) * 256u);
              const esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(16 + dstep) * 256u);
              s0 = esimd::xmx::dpas<8, kMQ, float>(s0, B0, A);
              s1 = esimd::xmx::dpas<8, kMQ, float>(s1, B1, A);
            }
          }

          const int vt0 = kv0 + 2 * v_p;
          const int vt1 = vt0 + 1;
          const size_t v_sc0 = page_sc_base + static_cast<size_t>(slot0 + 2 * v_p);
          const size_t v_sc1 = v_sc0 + 1u;
          const size_t v_d_off = static_cast<size_t>(v_half * 128);
          esimd::simd<uint32_t, 32> v_raw0 = esimd::block_load<uint32_t, 32>(
              reinterpret_cast<const uint32_t*>(v_pages + v_sc0 * kHeadDim + v_d_off), kLoadProps);
          esimd::simd<uint32_t, 32> v_raw1 = esimd::block_load<uint32_t, 32>(
              reinterpret_cast<const uint32_t*>(v_pages + v_sc1 * kHeadDim + v_d_off), kLoadProps);
          const float vs0 = (vt0 < wg_max_kv) ? static_cast<float>(v_scales[v_sc0]) : 0.0f;
          const float vs1 = (vt1 < wg_max_kv) ? static_cast<float>(v_scales[v_sc1]) : 0.0f;

          esimd::simd<sycl::half, kMQ * 16> p_h = 0;
          if (valid_q > 0) {
            const esimd::simd<float, kBN> ks_all = esimd::slm_block_load<float, kBN>(kKsSlmOff);
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              if (r < valid_q && kv0 <= q_pos) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = s0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = s1.select<8, 1>(r * 8);
                sc *= ks_all;
                const esimd::simd_mask<kBN> invalid = (kv0 + lanes16) > q_pos;
                sc.merge(-1e30f, invalid);
                const float blk_max = esimd::hmax<float>(sc);
                const float new_max = (blk_max > m_max[r]) ? blk_max : m_max[r];
                const float exp_old = (l_sum[r] > 0.0f) ? esimd::exp(m_max[r] - new_max) : 0.0f;
                esimd::simd<float, kBN> p = esimd::exp(sc - new_max);
                p.merge(0.0f, invalid);
#pragma unroll
                for (int db = 0; db < 32; ++db) {
                  o_tile[db].select<8, 1>(r * 8) *= exp_old;
                }
                l_sum[r] = l_sum[r] * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max[r] = new_max;
                p_h.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p);
              }
            }
          }

          esimd::barrier();
          auto vb0 = v_raw0.bit_cast_view<int8_t>();
          auto vb1 = v_raw1.bit_cast_view<int8_t>();
          const uint32_t v_base = kKvSlmOff + static_cast<uint32_t>(v_half * 16) * 256u +
                                  static_cast<uint32_t>(v_p) * 32u;
          for (int h = 0; h < 2; ++h) {
            esimd::simd<sycl::half, 64> va_h =
                esimd::simd<float, 64>(vb0.select<64, 1>(h * 64)) * vs0;
            esimd::simd<sycl::half, 64> vb_h =
                esimd::simd<float, 64>(vb1.select<64, 1>(h * 64)) * vs1;
#pragma unroll
            for (int db_sub = 0; db_sub < 8; ++db_sub) {
              esimd::simd<sycl::half, 16> vpack;
              vpack.select<8, 2>(0) = va_h.select<8, 1>(db_sub * 8);
              vpack.select<8, 2>(1) = vb_h.select<8, 1>(db_sub * 8);
              esimd::slm_block_store<sycl::half, 16>(
                  v_base + static_cast<uint32_t>(h * 8 + db_sub) * 256u, vpack);
            }
          }
          esimd::barrier();

          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
#pragma unroll
            for (int db = 0; db < 32; ++db) {
              const esimd::simd<sycl::half, 128> Bv = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(db) * 256u);
              o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_h);
            }
          }
          esimd::barrier();
        }

        if (valid_q > 0) {
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            if (r < valid_q) {
              const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
              const size_t head_off = static_cast<size_t>(m_thr + r) * q_dim + head * kHeadDim;
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                esimd::simd<float, 64> out_f;
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                  out_f.select<8, 1>(sub * 8) = o_tile[c * 8 + sub].select<8, 1>(r * 8) * inv_l;
                }
                if constexpr (kHasGate) {
                  const esimd::simd<float, 64> gv =
                      esimd::block_load<sycl::half, 64>(attn_gate + head_off + c * 64, kLoadProps);
                  if constexpr (kGateType == AttnGateType::kSwish) {
                    out_f *= gv / (1.0f + esimd::exp(-gv));
                  } else if constexpr (kGateType == AttnGateType::kSigmoid) {
                    out_f *= 1.0f / (1.0f + esimd::exp(-gv));
                  }
                }
                esimd::block_store<sycl::half, 64>(attn_out + head_off + c * 64,
                                                   esimd::simd<sycl::half, 64>(out_f), kStoreProps);
              }
            }
          }
        }
      });
}

template <typename Fn>
inline sycl::event dispatch_gate(const sycl::half* attn_gate, AttnGateType gate_type, Fn&& fn) {
  if (attn_gate == nullptr || gate_type == AttnGateType::kNone) {
    return fn.template operator()<AttnGateType::kNone, false>();
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return fn.template operator()<AttnGateType::kSigmoid, true>();
  }
  return fn.template operator()<AttnGateType::kSwish, true>();
}

}  // namespace detail

sycl::event launch_qwen38_qknorm_prope_kvwrite(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps) {
  if (q_norm != nullptr && k_norm != nullptr) {
    return detail::launch_qwen38_qknorm_prope_kvwrite_impl<true>(
        q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
        page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps);
  }
  return detail::launch_qwen38_qknorm_prope_kvwrite_impl<false>(
      q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
      page_table, m, pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps);
}

sycl::event launch_qwen38_qknorm_prope_kvwrite_with_idx(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table,
    const sycl::half* idx_qk_f16, const float* idx_q_norm, const float* idx_k_norm,
    float* q_idx_out, float* k_idx_cache, int idx_compress, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps) {
  if (q_norm != nullptr && k_norm != nullptr) {
    return detail::launch_qwen38_qknorm_prope_kvwrite_with_idx_impl<true>(
        q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
        page_table, idx_qk_f16, idx_q_norm, idx_k_norm, q_idx_out, k_idx_cache, idx_compress, m,
        pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps);
  }
  return detail::launch_qwen38_qknorm_prope_kvwrite_with_idx_impl<false>(
      q, qkv, q_norm, k_norm, rope_cos, rope_sin, q_out, k_pages, k_scales, v_pages, v_scales,
      page_table, idx_qk_f16, idx_q_norm, idx_k_norm, q_idx_out, k_idx_cache, idx_compress, m,
      pos_start_imm, pos_start_dev, n_heads, n_kv_heads, eps);
}

sycl::event launch_qwen38_gqa_decode_256(sycl::queue& q, const sycl::half* q_rot,
                                         const sycl::half* attn_gate, const int8_t* k_pages,
                                         const sycl::half* k_scales, const int8_t* v_pages,
                                         const sycl::half* v_scales, const int32_t* page_table,
                                         sycl::half* attn_out, int m, int pos_start_imm,
                                         const int32_t* pos_start_dev, int n_heads, int n_kv_heads,
                                         AttnGateType gate_type) {
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_decode_256_impl<G, H>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
        pos_start_imm, pos_start_dev, n_heads, n_kv_heads);
  });
}

sycl::event launch_qwen38_gqa_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, float* split_scratch, sycl::half* attn_out, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, AttnGateType gate_type) {
  if (n_heads / n_kv_heads <= 8) {
    detail::launch_qwen38_gqa_decode_256_split_s1_impl<16, 8>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, split_scratch, m, pos_start_imm,
        pos_start_dev, n_heads, n_kv_heads);
  } else {
    detail::launch_qwen38_gqa_decode_256_split_s1_impl<16, 4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, split_scratch, m, pos_start_imm,
        pos_start_dev, n_heads, n_kv_heads);
  }
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<G, H, 16>(q, split_scratch, attn_gate,
                                                                        attn_out, m, n_heads);
  });
}

sycl::event launch_qwen38_gqa_sparse_decode_256(sycl::queue& q, const sycl::half* q_rot,
                                                const sycl::half* attn_gate, const int8_t* k_pages,
                                                const sycl::half* k_scales, const int8_t* v_pages,
                                                const sycl::half* v_scales,
                                                const int32_t* page_table, const int32_t* row_slots,
                                                const int32_t* row_counts, int row_slot_stride,
                                                sycl::half* attn_out, int m, int n_heads,
                                                int n_kv_heads, AttnGateType gate_type) {
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_sparse_decode_256_impl<G, H>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  });
}

sycl::event launch_qwen38_gqa_usm_sparse_decode_256(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads,
    AttnGateType gate_type) {
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_usm_sparse_decode_256_impl<G, H>(
        q, q_rot, attn_gate, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v,
        vram_cap_tokens, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  });
}

sycl::event launch_qwen38_gqa_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type) {
  if (n_heads / n_kv_heads <= 8) {
    detail::launch_qwen38_gqa_sparse_decode_256_split_s1_impl<16, 8>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  } else {
    detail::launch_qwen38_gqa_sparse_decode_256_split_s1_impl<16, 4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  }
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<G, H, 16>(q, split_scratch, attn_gate,
                                                                        attn_out, m, n_heads);
  });
}

sycl::event launch_qwen38_gqa_usm_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type) {
  if (n_heads / n_kv_heads <= 8) {
    detail::launch_qwen38_gqa_usm_sparse_decode_256_split_s1_impl<16, 8>(
        q, q_rot, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v, vram_cap_tokens,
        k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  } else {
    detail::launch_qwen38_gqa_usm_sparse_decode_256_split_s1_impl<16, 4>(
        q, q_rot, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v, vram_cap_tokens,
        k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  }
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<G, H, 16>(q, split_scratch, attn_gate,
                                                                        attn_out, m, n_heads);
  });
}

sycl::event launch_qwen38_gqa_prefill_256(sycl::queue& q, const sycl::half* q_rot,
                                          const sycl::half* attn_gate, const int8_t* k_pages,
                                          const sycl::half* k_scales, const int8_t* v_pages,
                                          const sycl::half* v_scales, const int32_t* page_table,
                                          sycl::half* attn_out, int m, int pos_start, int n_heads,
                                          int n_kv_heads, AttnGateType gate_type) {
  return detail::dispatch_gate(attn_gate, gate_type, [&]<AttnGateType G, bool H>() {
    return detail::launch_qwen38_gqa_prefill_256_impl<G, H>(q, q_rot, attn_gate, k_pages, k_scales,
                                                            v_pages, v_scales, page_table, attn_out,
                                                            m, pos_start, n_heads, n_kv_heads);
  });
}

}  // namespace xedeek::kernels
