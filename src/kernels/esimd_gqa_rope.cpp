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
inline sycl::event launch_qwen38_qknorm_prope_kvwrite_impl(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfRot = 32;  // 25% partial RoPE: n_rot = 64, half = 32

  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  constexpr size_t kLocal = 8u;
  const size_t global_h = ((static_cast<size_t>(total_heads) + kLocal - 1u) / kLocal) * kLocal;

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
          const sycl::half* src = qkv_row + static_cast<size_t>(h) * kHeadDim;
          esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          if constexpr (kHasQkNorm) {
            const float sum_sq =
                esimd::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
            const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 0, kLoadProps);
            v1 = (v1 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 64, kLoadProps);
            v2 = (v2 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 128, kLoadProps);
            v3 = (v3 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 192, kLoadProps);
          }

          // Partial RoPE on dims [0..63] only; dims [64..255] pass through untouched.
          const esimd::simd<float, kHalfRot> c = esimd::block_load<float, kHalfRot>(
              rope_cos + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> s = esimd::block_load<float, kHalfRot>(
              rope_sin + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> x0 = v0.select<kHalfRot, 1>(0);
          const esimd::simd<float, kHalfRot> x1 = v0.select<kHalfRot, 1>(kHalfRot);
          v0.select<kHalfRot, 1>(0) = x0 * c - x1 * s;
          v0.select<kHalfRot, 1>(kHalfRot) = x1 * c + x0 * s;

          sycl::half* dst =
              q_out + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(h) * kHeadDim;
          esimd::block_store<sycl::half, kChunk>(dst + 0, esimd::simd<sycl::half, kChunk>(v0),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 64, esimd::simd<sycl::half, kChunk>(v1),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 128, esimd::simd<sycl::half, kChunk>(v2),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 192, esimd::simd<sycl::half, kChunk>(v3),
                                                 kStoreProps);
        } else if (h < n_heads + n_kv_heads) {
          const int kvh = h - n_heads;
          const sycl::half* src = qkv_row + q_dim + static_cast<size_t>(kvh) * kHeadDim;
          esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          if constexpr (kHasQkNorm) {
            const float sum_sq =
                esimd::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
            const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 0, kLoadProps);
            v1 = (v1 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 64, kLoadProps);
            v2 = (v2 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 128, kLoadProps);
            v3 = (v3 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 192, kLoadProps);
          }

          const esimd::simd<float, kHalfRot> c = esimd::block_load<float, kHalfRot>(
              rope_cos + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> s = esimd::block_load<float, kHalfRot>(
              rope_sin + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> x0 = v0.select<kHalfRot, 1>(0);
          const esimd::simd<float, kHalfRot> x1 = v0.select<kHalfRot, 1>(kHalfRot);
          v0.select<kHalfRot, 1>(0) = x0 * c - x1 * s;
          v0.select<kHalfRot, 1>(kHalfRot) = x1 * c + x0 * s;

          quant_store_i8_256(v0, v1, v2, v3, k_pages, k_scales, page_table, n_kv_heads, kvh, pos);
        } else {
          const int kvh = h - n_heads - n_kv_heads;
          const sycl::half* src = qkv_row + q_dim + kv_dim + static_cast<size_t>(kvh) * kHeadDim;
          const esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          const esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          const esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          const esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          quant_store_i8_256(v0, v1, v2, v3, v_pages, v_scales, page_table, n_kv_heads, kvh, pos);
        }
      });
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
  constexpr int kChunk = 64;
  constexpr int kHalfRot = 32;  // 25% partial RoPE: n_rot = 64, half = 32
  constexpr int kLocal = 8;
  constexpr int kIdxQHeads = 4;
  constexpr int kIdxHeadDim = 128;
  constexpr int kIdxRowStride = (kIdxQHeads + 1) * kIdxHeadDim;
  constexpr float kInvIdxHd = 1.0f / static_cast<float>(kIdxHeadDim);

  const int total_heads = n_heads + 2 * n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv_heads * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int head_wgs = (total_heads + kLocal - 1) / kLocal;
  const int qkv_wgs = m * head_wgs;
  const float inv_compress = 1.0f / static_cast<float>(idx_compress);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(qkv_wgs + 1) * kLocal),
                        sycl::range<1>(static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;

        if (wg == qkv_wgs) {
          // Heterogeneous WG: QSA indexer Q/K RMSNorm + compressed FP32 K-cache update.
          constexpr auto kIdxLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kIdxStoreProps = xedeek::esimd_lsc::kStoreStream32;

          if (lid < kIdxQHeads) {
            if (q_idx_out == nullptr) return;
            const sycl::half* src = idx_qk_f16 + static_cast<size_t>(m - 1) * kIdxRowStride +
                                    static_cast<size_t>(lid) * kIdxHeadDim;
            esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src + 0, kIdxLoadProps);
            esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64, kIdxLoadProps);
            if (idx_q_norm != nullptr) {
              const float ss = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
              const float inv_rms = esimd::rsqrt(ss * kInvIdxHd + eps);
              v0 = v0 * inv_rms * esimd::block_load<float, 64>(idx_q_norm + 0, kIdxLoadProps);
              v1 = v1 * inv_rms * esimd::block_load<float, 64>(idx_q_norm + 64, kIdxLoadProps);
            }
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
              esimd::simd<float, 64> k1 =
                  esimd::block_load<sycl::half, 64>(src + 64, kIdxLoadProps);
              if (idx_k_norm != nullptr) {
                const float ss = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{});
                const float inv_rms = esimd::rsqrt(ss * kInvIdxHd + eps);
                k0 = k0 * inv_rms * esimd::block_load<float, 64>(idx_k_norm + 0, kIdxLoadProps);
                k1 = k1 * inv_rms * esimd::block_load<float, 64>(idx_k_norm + 64, kIdxLoadProps);
              }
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
          return;
        }

        const int tok = wg / head_wgs;
        const int h = (wg % head_wgs) * kLocal + lid;
        if (h >= total_heads) return;

        const int pos = pos_base + tok;
        const sycl::half* qkv_row = qkv + static_cast<size_t>(tok) * qkv_dim;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        if (h < n_heads) {
          const sycl::half* src = qkv_row + static_cast<size_t>(h) * kHeadDim;
          esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          if constexpr (kHasQkNorm) {
            const float sum_sq =
                esimd::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
            const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 0, kLoadProps);
            v1 = (v1 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 64, kLoadProps);
            v2 = (v2 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 128, kLoadProps);
            v3 = (v3 * inv_rms) * esimd::block_load<float, kChunk>(q_norm + 192, kLoadProps);
          }

          const esimd::simd<float, kHalfRot> c = esimd::block_load<float, kHalfRot>(
              rope_cos + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> s = esimd::block_load<float, kHalfRot>(
              rope_sin + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> x0 = v0.select<kHalfRot, 1>(0);
          const esimd::simd<float, kHalfRot> x1 = v0.select<kHalfRot, 1>(kHalfRot);
          v0.select<kHalfRot, 1>(0) = x0 * c - x1 * s;
          v0.select<kHalfRot, 1>(kHalfRot) = x1 * c + x0 * s;

          sycl::half* dst =
              q_out + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(h) * kHeadDim;
          esimd::block_store<sycl::half, kChunk>(dst + 0, esimd::simd<sycl::half, kChunk>(v0),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 64, esimd::simd<sycl::half, kChunk>(v1),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 128, esimd::simd<sycl::half, kChunk>(v2),
                                                 kStoreProps);
          esimd::block_store<sycl::half, kChunk>(dst + 192, esimd::simd<sycl::half, kChunk>(v3),
                                                 kStoreProps);
        } else if (h < n_heads + n_kv_heads) {
          const int kvh = h - n_heads;
          const sycl::half* src = qkv_row + q_dim + static_cast<size_t>(kvh) * kHeadDim;
          esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          if constexpr (kHasQkNorm) {
            const float sum_sq =
                esimd::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
            const float rms_in = sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            v0 = (v0 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 0, kLoadProps);
            v1 = (v1 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 64, kLoadProps);
            v2 = (v2 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 128, kLoadProps);
            v3 = (v3 * inv_rms) * esimd::block_load<float, kChunk>(k_norm + 192, kLoadProps);
          }

          const esimd::simd<float, kHalfRot> c = esimd::block_load<float, kHalfRot>(
              rope_cos + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> s = esimd::block_load<float, kHalfRot>(
              rope_sin + static_cast<size_t>(pos) * kHalfRot, kLoadProps);
          const esimd::simd<float, kHalfRot> x0 = v0.select<kHalfRot, 1>(0);
          const esimd::simd<float, kHalfRot> x1 = v0.select<kHalfRot, 1>(kHalfRot);
          v0.select<kHalfRot, 1>(0) = x0 * c - x1 * s;
          v0.select<kHalfRot, 1>(kHalfRot) = x1 * c + x0 * s;

          quant_store_i8_256(v0, v1, v2, v3, k_pages, k_scales, page_table, n_kv_heads, kvh, pos);
        } else {
          const int kvh = h - n_heads - n_kv_heads;
          const sycl::half* src = qkv_row + q_dim + kv_dim + static_cast<size_t>(kvh) * kHeadDim;
          const esimd::simd<float, kChunk> v0 =
              esimd::block_load<sycl::half, kChunk>(src + 0, kLoadProps);
          const esimd::simd<float, kChunk> v1 =
              esimd::block_load<sycl::half, kChunk>(src + 64, kLoadProps);
          const esimd::simd<float, kChunk> v2 =
              esimd::block_load<sycl::half, kChunk>(src + 128, kLoadProps);
          const esimd::simd<float, kChunk> v3 =
              esimd::block_load<sycl::half, kChunk>(src + 192, kLoadProps);

          quant_store_i8_256(v0, v1, v2, v3, v_pages, v_scales, page_table, n_kv_heads, kvh, pos);
        }
      });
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

ESIMD_INLINE float dot_k_tok_256(const esimd::simd<sycl::half, 64>& qh0,
                                 const esimd::simd<sycl::half, 64>& qh1,
                                 const esimd::simd<sycl::half, 64>& qh2,
                                 const esimd::simd<sycl::half, 64>& qh3, const int8_t* k_tok_ptr) {
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  esimd::simd<uint32_t, 64> raw =
      esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(k_tok_ptr), kKvProps);
  auto kb = raw.bit_cast_view<int8_t>();
  esimd::simd<float, 64> acc =
      esimd::simd<float, 64>(qh0) * esimd::simd<float, 64>(kb.select<64, 1>(0)) +
      esimd::simd<float, 64>(qh1) * esimd::simd<float, 64>(kb.select<64, 1>(64)) +
      esimd::simd<float, 64>(qh2) * esimd::simd<float, 64>(kb.select<64, 1>(128)) +
      esimd::simd<float, 64>(qh3) * esimd::simd<float, 64>(kb.select<64, 1>(192));
  return esimd::reduce<float>(acc, std::plus<>{});
}

ESIMD_INLINE void accum_v_tok_256(esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
                                  esimd::simd<float, 64>& o2, esimd::simd<float, 64>& o3,
                                  const int8_t* v_tok_ptr, float w) {
  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  esimd::simd<uint32_t, 64> raw =
      esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(v_tok_ptr), kKvProps);
  auto vb = raw.bit_cast_view<int8_t>();
  o0 += esimd::simd<float, 64>(vb.select<64, 1>(0)) * w;
  o1 += esimd::simd<float, 64>(vb.select<64, 1>(64)) * w;
  o2 += esimd::simd<float, 64>(vb.select<64, 1>(128)) * w;
  o3 += esimd::simd<float, 64>(vb.select<64, 1>(192)) * w;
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
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  w_all *= inv_l;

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
  if constexpr (kHasGate) {
    const esimd::simd<float, kChunkD> gv =
        esimd::block_load<sycl::half, kChunkD>(attn_gate + head_off + s * kChunkD);
    if constexpr (kGateType == AttnGateType::kSwish) {
      acc *= gv / (1.0f + esimd::exp(-gv));
    } else if constexpr (kGateType == AttnGateType::kSigmoid) {
      acc *= 1.0f / (1.0f + esimd::exp(-gv));
    }
  }
  esimd::block_store<sycl::half, kChunkD>(attn_out + head_off + s * kChunkD,
                                          esimd::simd<sycl::half, kChunkD>(acc));
}

// 0-spill head_dim=256 FlashDecoding (SPLIT_KV=32 SLM merge + fused output gate).
// Key GRF discipline for acm-g10 (128 GRFs/thread):
//   - Q pre-converted to FP32 once before KV loop (32 GRFs); inv_sqrt_d = 1/16 folded into ks4.
//   - O accumulators o0..o3 in FP32 (32 GRFs).
//   - 2-deep software-pipelined K and V token loads (2x256B = 16 GRFs) inside a 4-token
//     SIMD4 online-softmax block -> ~84 GRFs peak, 0 bytes GRF spill!
template <AttnGateType kGateType, bool kHasGate>
inline sycl::event launch_qwen38_gqa_decode_256_impl(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, sycl::half* attn_out, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kPageTokens = 64;
  constexpr int kSplitKv = 32;
  constexpr uint32_t kSlmOOff = static_cast<uint32_t>(kSplitKv) * 8u;  // 256B
  constexpr uint32_t kSplitOBytes = kHeadDim * sizeof(float);          // 1024B
  constexpr uint32_t kTotalSlmBytes =
      kSlmOOff + static_cast<uint32_t>(kSplitKv) * kSplitOBytes;  // 33024B

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(0));
        const int tok = wg / n_heads;
        const int head = wg % n_heads;
        const int kvh = head / gqa_ratio;

        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        const int seq_len = pos_base + tok + 1;

        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kSplitKv - 1) / kSplitKv;
        const int blk_begin = s * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<float, kChunk> qf0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<float, kChunk> qf1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<float, kChunk> qf2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<float, kChunk> qf3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          constexpr float kInvSqrt256 = 0.0625f;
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
              const size_t blk_off = page_data_base + static_cast<size_t>(slot) * kHeadDim;

              esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
                  reinterpret_cast<const uint32_t*>(k_scales + page_scale_base + slot),
                  kScaleProps);
              esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
                  reinterpret_cast<const uint32_t*>(v_scales + page_scale_base + slot),
                  kScaleProps);
              esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
              esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
              ks4 *= kInvSqrt256;

              if (rem >= 4) {
                const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(k_pages + blk_off);
                esimd::simd<uint32_t, 64> kr0 = esimd::block_load<uint32_t, 64>(kp0, kKvProps);
                esimd::simd<uint32_t, 64> kr1 = esimd::block_load<uint32_t, 64>(kp0 + 64, kKvProps);
                esimd::simd<float, 4> dots;
                dots[0] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr0);
                esimd::simd<uint32_t, 64> kr2 =
                    esimd::block_load<uint32_t, 64>(kp0 + 128, kKvProps);
                dots[1] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr1);
                esimd::simd<uint32_t, 64> kr3 =
                    esimd::block_load<uint32_t, 64>(kp0 + 192, kKvProps);
                dots[2] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr2);
                dots[3] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr3);
                dots *= ks4;

                const float blk_max = esimd::hmax<float>(dots);
                const float new_max = (blk_max > m_max) ? blk_max : m_max;
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
                const esimd::simd<float, 4> p = esimd::exp(dots - new_max);
                o0 *= exp_old;
                o1 *= exp_old;
                o2 *= exp_old;
                o3 *= exp_old;
                l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max = new_max;
                const esimd::simd<float, 4> w = p * vs4;

                const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(v_pages + blk_off);
                esimd::simd<uint32_t, 64> vr0 = esimd::block_load<uint32_t, 64>(vp0, kKvProps);
                esimd::simd<uint32_t, 64> vr1 = esimd::block_load<uint32_t, 64>(vp0 + 64, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr0, static_cast<float>(w[0]));
                esimd::simd<uint32_t, 64> vr2 =
                    esimd::block_load<uint32_t, 64>(vp0 + 128, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr1, static_cast<float>(w[1]));
                esimd::simd<uint32_t, 64> vr3 =
                    esimd::block_load<uint32_t, 64>(vp0 + 192, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr2, static_cast<float>(w[2]));
                accum_v_from_raw_256(o0, o1, o2, o3, vr3, static_cast<float>(w[3]));
              } else {
                esimd::simd<int32_t, 4> lanes(0, 1);
                const esimd::simd_mask<4> invalid = (lanes >= rem);
                ks4.merge(0.0f, invalid);
                vs4.merge(0.0f, invalid);

                const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(k_pages + blk_off);
                esimd::simd<float, 4> dots = 0.0f;
                dots[0] = dot_k_from_raw_256(qf0, qf1, qf2, qf3,
                                             esimd::block_load<uint32_t, 64>(kp0, kKvProps));
                if (rem > 1) {
                  dots[1] = dot_k_from_raw_256(qf0, qf1, qf2, qf3,
                                               esimd::block_load<uint32_t, 64>(kp0 + 64, kKvProps));
                }
                if (rem > 2) {
                  dots[2] = dot_k_from_raw_256(
                      qf0, qf1, qf2, qf3, esimd::block_load<uint32_t, 64>(kp0 + 128, kKvProps));
                }
                dots *= ks4;
                dots.merge(-1e30f, invalid);

                const float blk_max = esimd::hmax<float>(dots);
                const float new_max = (blk_max > m_max) ? blk_max : m_max;
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
                esimd::simd<float, 4> p = esimd::exp(dots - new_max);
                p.merge(0.0f, invalid);
                o0 *= exp_old;
                o1 *= exp_old;
                o2 *= exp_old;
                o3 *= exp_old;
                l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max = new_max;
                const esimd::simd<float, 4> w = p * vs4;

                const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(v_pages + blk_off);
                accum_v_from_raw_256(o0, o1, o2, o3, esimd::block_load<uint32_t, 64>(vp0, kKvProps),
                                     static_cast<float>(w[0]));
                if (rem > 1) {
                  accum_v_from_raw_256(o0, o1, o2, o3,
                                       esimd::block_load<uint32_t, 64>(vp0 + 64, kKvProps),
                                       static_cast<float>(w[1]));
                }
                if (rem > 2) {
                  accum_v_from_raw_256(o0, o1, o2, o3,
                                       esimd::block_load<uint32_t, 64>(vp0 + 128, kKvProps),
                                       static_cast<float>(w[2]));
                }
              }
            }
          }
        }

        // SLM merge across SPLIT_KV=32 splits + fused output gate (all 32 threads active).
        if constexpr (kHasGate) {
          gqa_decode_256_slm_merge_and_store<kGateType, true, kSplitKv>(
              s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, attn_gate, attn_out);
        } else {
          gqa_decode_256_slm_merge_and_store<AttnGateType::kNone, false, kSplitKv>(
              s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, nullptr, attn_out);
        }
      });
}

// Stage 1 of 2-Stage GQA-Grouped Split-KV FlashDecoding (head_dim=256, P=16 WGs/KV-head x 8 sub-splits).
// Each WG owns (tok, kvh, p) with `gqa_ratio * 8` threads (64 threads/WG for gqa_ratio=8 -> 32 WGs x 64 = 2048 HW threads,
// 100% ACM-G10 thread occupancy!). All `gqa_ratio` Q-heads share K/V in Xe-core L1 cache, then 2-pass 128-dim
// SLM merge (33.3 KiB) reduces the 8 sub-splits into 1 partial (m, l, O) per (tok, head, p) in L2 cache.
template <int kSplitKv, int kSubSplits>
inline sycl::event launch_qwen38_gqa_decode_256_split_s1_impl(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    float* split_scratch, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kPageTokens = 64;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;  // 16 * 8 = 128
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kSlmMOff = 0u;
  constexpr uint32_t kSlmLOff = static_cast<uint32_t>(kMaxLocal) * 4u;                  // 256 B
  constexpr uint32_t kSlmOOff = static_cast<uint32_t>(kMaxLocal) * 8u;                  // 512 B
  constexpr uint32_t kSlmHalfOBytes = static_cast<uint32_t>(kHalfDim) * sizeof(float);  // 512 B
  constexpr uint32_t kTotalSlmBytes =
      kSlmOOff + static_cast<uint32_t>(kMaxLocal) * kSlmHalfOBytes;  // 33280 B

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int sub = lid / gqa_ratio;      // 0..kSubSplits-1
        const int q_local = lid % gqa_ratio;  // 0..gqa_ratio-1
        const int p = wg % kSplitKv;
        const int wg_kv = wg / kSplitKv;
        const int tok = wg_kv / n_kv_heads;
        const int kvh = wg_kv % n_kv_heads;
        const int head = kvh * gqa_ratio + q_local;
        const int global_split = p * kSubSplits + sub;

        const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
        const int seq_len = pos_base + tok + 1;

        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kTotalSplits - 1) / kTotalSplits;
        const int blk_begin = global_split * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;
        constexpr auto kScratchStoreProps = xedeek::esimd_lsc::kStoreStream64;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<float, kChunk> qf0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<float, kChunk> qf1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<float, kChunk> qf2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<float, kChunk> qf3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          constexpr float kInvSqrt256 = 0.0625f;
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
              const size_t blk_off = page_data_base + static_cast<size_t>(slot) * kHeadDim;

              esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
                  reinterpret_cast<const uint32_t*>(k_scales + page_scale_base + slot),
                  kScaleProps);
              esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
                  reinterpret_cast<const uint32_t*>(v_scales + page_scale_base + slot),
                  kScaleProps);
              esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
              esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
              ks4 *= kInvSqrt256;

              if (rem >= 4) {
                const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(k_pages + blk_off);
                esimd::simd<uint32_t, 64> kr0 = esimd::block_load<uint32_t, 64>(kp0, kKvProps);
                esimd::simd<uint32_t, 64> kr1 = esimd::block_load<uint32_t, 64>(kp0 + 64, kKvProps);
                esimd::simd<float, 4> dots;
                dots[0] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr0);
                esimd::simd<uint32_t, 64> kr2 =
                    esimd::block_load<uint32_t, 64>(kp0 + 128, kKvProps);
                dots[1] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr1);
                esimd::simd<uint32_t, 64> kr3 =
                    esimd::block_load<uint32_t, 64>(kp0 + 192, kKvProps);
                dots[2] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr2);
                dots[3] = dot_k_from_raw_256(qf0, qf1, qf2, qf3, kr3);
                dots *= ks4;

                const float blk_max = esimd::hmax<float>(dots);
                const float new_max = (blk_max > m_max) ? blk_max : m_max;
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
                const esimd::simd<float, 4> p_w = esimd::exp(dots - new_max);
                o0 *= exp_old;
                o1 *= exp_old;
                o2 *= exp_old;
                o3 *= exp_old;
                l_sum = l_sum * exp_old + esimd::reduce<float>(p_w, std::plus<>{});
                m_max = new_max;
                const esimd::simd<float, 4> w = p_w * vs4;

                const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(v_pages + blk_off);
                esimd::simd<uint32_t, 64> vr0 = esimd::block_load<uint32_t, 64>(vp0, kKvProps);
                esimd::simd<uint32_t, 64> vr1 = esimd::block_load<uint32_t, 64>(vp0 + 64, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr0, static_cast<float>(w[0]));
                esimd::simd<uint32_t, 64> vr2 =
                    esimd::block_load<uint32_t, 64>(vp0 + 128, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr1, static_cast<float>(w[1]));
                esimd::simd<uint32_t, 64> vr3 =
                    esimd::block_load<uint32_t, 64>(vp0 + 192, kKvProps);
                accum_v_from_raw_256(o0, o1, o2, o3, vr2, static_cast<float>(w[2]));
                accum_v_from_raw_256(o0, o1, o2, o3, vr3, static_cast<float>(w[3]));
              } else {
                esimd::simd<int32_t, 4> lanes(0, 1);
                const esimd::simd_mask<4> invalid = (lanes >= rem);
                ks4.merge(0.0f, invalid);
                vs4.merge(0.0f, invalid);

                const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(k_pages + blk_off);
                esimd::simd<float, 4> dots = 0.0f;
                dots[0] = dot_k_from_raw_256(qf0, qf1, qf2, qf3,
                                             esimd::block_load<uint32_t, 64>(kp0, kKvProps));
                if (rem > 1) {
                  dots[1] = dot_k_from_raw_256(qf0, qf1, qf2, qf3,
                                               esimd::block_load<uint32_t, 64>(kp0 + 64, kKvProps));
                }
                if (rem > 2) {
                  dots[2] = dot_k_from_raw_256(
                      qf0, qf1, qf2, qf3, esimd::block_load<uint32_t, 64>(kp0 + 128, kKvProps));
                }
                dots *= ks4;
                dots.merge(-1e30f, invalid);

                const float blk_max = esimd::hmax<float>(dots);
                const float new_max = (blk_max > m_max) ? blk_max : m_max;
                const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
                esimd::simd<float, 4> p_w = esimd::exp(dots - new_max);
                p_w.merge(0.0f, invalid);
                o0 *= exp_old;
                o1 *= exp_old;
                o2 *= exp_old;
                o3 *= exp_old;
                l_sum = l_sum * exp_old + esimd::reduce<float>(p_w, std::plus<>{});
                m_max = new_max;
                const esimd::simd<float, 4> w = p_w * vs4;

                const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(v_pages + blk_off);
                accum_v_from_raw_256(o0, o1, o2, o3, esimd::block_load<uint32_t, 64>(vp0, kKvProps),
                                     static_cast<float>(w[0]));
                if (rem > 1) {
                  accum_v_from_raw_256(o0, o1, o2, o3,
                                       esimd::block_load<uint32_t, 64>(vp0 + 64, kKvProps),
                                       static_cast<float>(w[1]));
                }
                if (rem > 2) {
                  accum_v_from_raw_256(o0, o1, o2, o3,
                                       esimd::block_load<uint32_t, 64>(vp0 + 128, kKvProps),
                                       static_cast<float>(w[2]));
                }
              }
            }
          }
        }

        // Intra-WG merge across kSubSplits=8 for each Q-head (2-pass 128-dim SLM, 33.3 KiB).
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

        constexpr int kMergeD = kHalfDim / kSubSplits;  // 16 floats/thread
        const uint32_t q_o_base =
            kSlmOOff + static_cast<uint32_t>(q_local * kSubSplits) * kSlmHalfOBytes;
        const uint32_t d_byte = static_cast<uint32_t>(sub * kMergeD) * sizeof(float);

        esimd::simd<float, kMergeD> acc_lo = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kSubSplits; ++ks) {
          const float wk = static_cast<float>(w_sub[ks]);
          acc_lo += esimd::slm_block_load<float, kMergeD>(
                        q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
                    wk;
        }

        const size_t ml_stride = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * kSplitKv;
        const size_t ml_idx = (static_cast<size_t>(tok) * n_heads + head) * kSplitKv + p;
        float* o_dst = split_scratch + 2u * ml_stride + ml_idx * kHeadDim;
        if (sub == 0) {
          split_scratch[ml_idx] = wg_max;
          split_scratch[ml_stride + ml_idx] = wg_l;
        }
        esimd::block_store<float, kMergeD>(o_dst + sub * kMergeD, acc_lo, kScratchStoreProps);

        // Pass 2: upper 128 dims (o2, o3).
        esimd::barrier();
        esimd::slm_block_store<float, kChunk>(my_o_slm + 0u, o2);
        esimd::slm_block_store<float, kChunk>(my_o_slm + 256u, o3);
        esimd::barrier();

        esimd::simd<float, kMergeD> acc_hi = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kSubSplits; ++ks) {
          const float wk = static_cast<float>(w_sub[ks]);
          acc_hi += esimd::slm_block_load<float, kMergeD>(
                        q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
                    wk;
        }
        esimd::block_store<float, kMergeD>(o_dst + kHalfDim + sub * kMergeD, acc_hi,
                                           kScratchStoreProps);
      });
}

// Stage 2 of 2-Stage GQA-Grouped Split-KV FlashDecoding (head_dim=256, P=16).
// Launches `m * n_heads * 4` WGs (64 WGs for m=1, n_heads=16) x 8 threads/WG (8 dims/thread = 512 threads),
// branchless 4-deep pipelined L2 reduction + fused output gate.
template <AttnGateType kGateType, bool kHasGate, int kSplitKv>
inline sycl::event launch_qwen38_gqa_decode_256_split_s2_impl(sycl::queue& q,
                                                              const float* split_scratch,
                                                              const sycl::half* attn_gate,
                                                              sycl::half* attn_out, int m,
                                                              int n_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kLocal = 8;
  constexpr int kChunkD = 8;  // 8 threads * 8 = 64 dims/WG; 4 WGs/head = 256 dims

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
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        w_all *= inv_l;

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
          const esimd::simd<float, kChunkD> gv =
              esimd::block_load<sycl::half, kChunkD>(attn_gate + head_off + d_off);
          if constexpr (kGateType == AttnGateType::kSwish) {
            acc *= gv / (1.0f + esimd::exp(-gv));
          } else if constexpr (kGateType == AttnGateType::kSigmoid) {
            acc *= 1.0f / (1.0f + esimd::exp(-gv));
          }
        }
        esimd::block_store<sycl::half, kChunkD>(
            attn_out + head_off + d_off, esimd::simd<sycl::half, kChunkD>(acc), kOutStoreProps);
      });
}

// Gather-free indirect Sparse GQA FlashDecoding (head_dim=256, SPLIT_KV=16 SLM merge).
// Uses the exact 4-token SIMD4 online-softmax block order as `gqa_decode_256` -> 0-ULP equivalent.
ESIMD_INLINE size_t sparse_tok_scale_off(const int32_t* page_table, int pos, size_t kv_page_stride,
                                         size_t kv_head_base) {
  const int page_id = page_table[pos >> 6];
  const int slot = pos & 63;
  return static_cast<size_t>(page_id) * kv_page_stride + kv_head_base + static_cast<size_t>(slot);
}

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
    esimd::simd<float, 4> dots;
    dots[0] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp0);
    dots[1] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp1);
    dots[2] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp2);
    dots[3] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp3);
    dots *= ks4;

    const float blk_max = esimd::hmax<float>(dots);
    const float new_max = (blk_max > m_max) ? blk_max : m_max;
    const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
    const esimd::simd<float, 4> p = esimd::exp(dots - new_max);
    o0 *= exp_old;
    o1 *= exp_old;
    o2 *= exp_old;
    o3 *= exp_old;
    l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
    m_max = new_max;
    const esimd::simd<float, 4> w = p * vs4;

    accum_v_tok_256(o0, o1, o2, o3, vp0, static_cast<float>(w[0]));
    accum_v_tok_256(o0, o1, o2, o3, vp1, static_cast<float>(w[1]));
    accum_v_tok_256(o0, o1, o2, o3, vp2, static_cast<float>(w[2]));
    accum_v_tok_256(o0, o1, o2, o3, vp3, static_cast<float>(w[3]));
  } else {
    esimd::simd<int32_t, 4> lanes(0, 1);
    const esimd::simd_mask<4> invalid = (lanes >= rem);
    ks4.merge(0.0f, invalid);
    vs4.merge(0.0f, invalid);

    esimd::simd<float, 4> dots = 0.0f;
    dots[0] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp0);
    if (rem > 1) dots[1] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp1);
    if (rem > 2) dots[2] = dot_k_tok_256(qh0, qh1, qh2, qh3, kp2);
    dots *= ks4;
    dots.merge(-1e30f, invalid);

    const float blk_max = esimd::hmax<float>(dots);
    const float new_max = (blk_max > m_max) ? blk_max : m_max;
    const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
    esimd::simd<float, 4> p = esimd::exp(dots - new_max);
    p.merge(0.0f, invalid);
    o0 *= exp_old;
    o1 *= exp_old;
    o2 *= exp_old;
    o3 *= exp_old;
    l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
    m_max = new_max;
    const esimd::simd<float, 4> w = p * vs4;

    accum_v_tok_256(o0, o1, o2, o3, vp0, static_cast<float>(w[0]));
    if (rem > 1) accum_v_tok_256(o0, o1, o2, o3, vp1, static_cast<float>(w[1]));
    if (rem > 2) accum_v_tok_256(o0, o1, o2, o3, vp2, static_cast<float>(w[2]));
  }
}

ESIMD_INLINE void usm_sparse_tok_ptrs(int pos, int vram_cap_tokens, size_t kv_page_stride,
                                      size_t kv_head_base, const int32_t* page_table_v,
                                      const int8_t* k_pages_v, const sycl::half* k_scales_v,
                                      const int8_t* v_pages_v, const sycl::half* v_scales_v,
                                      const int32_t* page_table_h, const int8_t* k_pages_h,
                                      const sycl::half* k_scales_h, const int8_t* v_pages_h,
                                      const sycl::half* v_scales_h, const int8_t*& kp_out,
                                      const int8_t*& vp_out, float& ks_out, float& vs_out) {
  if (pos < vram_cap_tokens) {
    const size_t s_off = sparse_tok_scale_off(page_table_v, pos, kv_page_stride, kv_head_base);
    const size_t data_off = s_off * 256u;
    kp_out = k_pages_v + data_off;
    vp_out = v_pages_v + data_off;
    ks_out = static_cast<float>(k_scales_v[s_off]);
    vs_out = static_cast<float>(v_scales_v[s_off]);
  } else {
    const size_t s_off = sparse_tok_scale_off(page_table_h, pos, kv_page_stride, kv_head_base);
    const size_t data_off = s_off * 256u;
    kp_out = k_pages_h + data_off;
    vp_out = v_pages_h + data_off;
    ks_out = static_cast<float>(k_scales_h[s_off]);
    vs_out = static_cast<float>(v_scales_h[s_off]);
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
  constexpr int kPageTokens = 64;
  constexpr int kSplitKv = 16;
  constexpr uint32_t kSlmOOff = 128u;
  constexpr uint32_t kSplitOBytes = kHeadDim * sizeof(float);  // 1024B
  constexpr uint32_t kTotalSlmBytes =
      kSlmOOff + static_cast<uint32_t>(kSplitKv) * kSplitOBytes;  // 16512B

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(0));
        const int tok = wg / n_heads;
        const int head = wg % n_heads;
        const int kvh = head / gqa_ratio;

        const int seq_len = row_counts[tok];
        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kSplitKv - 1) / kSplitKv;
        const int blk_begin = s * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<sycl::half, kChunk> qh0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          const int32_t* row_ptr = row_slots + static_cast<size_t>(tok) * row_slot_stride;
          const size_t kv_head_base = static_cast<size_t>(kvh) * kPageTokens;
          const size_t kv_page_stride = static_cast<size_t>(n_kv_heads) * kPageTokens;

          for (int idx = kv_begin; idx < kv_end; idx += 4) {
            const int rem = kv_end - idx;
            if (rem >= 4) {
              const size_t s0 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 0], kv_page_stride, kv_head_base);
              const size_t s1 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 1], kv_page_stride, kv_head_base);
              const size_t s2 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 2], kv_page_stride, kv_head_base);
              const size_t s3 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 3], kv_page_stride, kv_head_base);

              esimd::simd<float, 4> ks4;
              ks4[0] = static_cast<float>(k_scales[s0]);
              ks4[1] = static_cast<float>(k_scales[s1]);
              ks4[2] = static_cast<float>(k_scales[s2]);
              ks4[3] = static_cast<float>(k_scales[s3]);
              esimd::simd<float, 4> vs4;
              vs4[0] = static_cast<float>(v_scales[s0]);
              vs4[1] = static_cast<float>(v_scales[s1]);
              vs4[2] = static_cast<float>(v_scales[s2]);
              vs4[3] = static_cast<float>(v_scales[s3]);

              sparse_online_softmax_step_256<true>(
                  qh0, qh1, qh2, qh3, k_pages + s0 * kHeadDim, k_pages + s1 * kHeadDim,
                  k_pages + s2 * kHeadDim, k_pages + s3 * kHeadDim, v_pages + s0 * kHeadDim,
                  v_pages + s1 * kHeadDim, v_pages + s2 * kHeadDim, v_pages + s3 * kHeadDim, ks4,
                  vs4, rem, m_max, l_sum, o0, o1, o2, o3);
            } else {
              const size_t s0 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 0], kv_page_stride, kv_head_base);
              const size_t s1 = (rem > 1) ? sparse_tok_scale_off(page_table, row_ptr[idx + 1],
                                                                 kv_page_stride, kv_head_base)
                                          : 0u;
              const size_t s2 = (rem > 2) ? sparse_tok_scale_off(page_table, row_ptr[idx + 2],
                                                                 kv_page_stride, kv_head_base)
                                          : 0u;
              esimd::simd<float, 4> ks4 = 0.0f;
              esimd::simd<float, 4> vs4 = 0.0f;
              ks4[0] = static_cast<float>(k_scales[s0]);
              vs4[0] = static_cast<float>(v_scales[s0]);
              if (rem > 1) {
                ks4[1] = static_cast<float>(k_scales[s1]);
                vs4[1] = static_cast<float>(v_scales[s1]);
              }
              if (rem > 2) {
                ks4[2] = static_cast<float>(k_scales[s2]);
                vs4[2] = static_cast<float>(v_scales[s2]);
              }

              sparse_online_softmax_step_256<false>(
                  qh0, qh1, qh2, qh3, k_pages + s0 * kHeadDim, k_pages + s1 * kHeadDim,
                  k_pages + s2 * kHeadDim, nullptr, v_pages + s0 * kHeadDim,
                  v_pages + s1 * kHeadDim, v_pages + s2 * kHeadDim, nullptr, ks4, vs4, rem, m_max,
                  l_sum, o0, o1, o2, o3);
            }
          }
        }

        if constexpr (kHasGate) {
          gqa_decode_256_slm_merge_and_store<kGateType, true>(s, tok, head, q_dim, m_max, l_sum, o0,
                                                              o1, o2, o3, attn_gate, attn_out);
        } else {
          gqa_decode_256_slm_merge_and_store<AttnGateType::kNone, false>(
              s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, nullptr, attn_out);
        }
      });
}

// Gather-free dual-source (VRAM + Host USM) indirect Sparse GQA FlashDecoding
// (head_dim=256, SPLIT_KV=16 SLM merge).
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
  constexpr int kPageTokens = 64;
  constexpr int kSplitKv = 16;
  constexpr uint32_t kSlmOOff = 128u;
  constexpr uint32_t kSplitOBytes = kHeadDim * sizeof(float);  // 1024B
  constexpr uint32_t kTotalSlmBytes =
      kSlmOOff + static_cast<uint32_t>(kSplitKv) * kSplitOBytes;  // 16512B

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const size_t num_wgs = static_cast<size_t>(m) * n_heads;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kSplitKv), sycl::range<1>(kSplitKv)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(0));
        const int tok = wg / n_heads;
        const int head = wg % n_heads;
        const int kvh = head / gqa_ratio;

        const int seq_len = row_counts[tok];
        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kSplitKv - 1) / kSplitKv;
        const int blk_begin = s * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<sycl::half, kChunk> qh0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<sycl::half, kChunk> qh3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          const int32_t* row_ptr = row_slots + static_cast<size_t>(tok) * row_slot_stride;
          const size_t kv_head_base = static_cast<size_t>(kvh) * kPageTokens;
          const size_t kv_page_stride = static_cast<size_t>(n_kv_heads) * kPageTokens;

          for (int idx = kv_begin; idx < kv_end; idx += 4) {
            const int rem = kv_end - idx;
            const int8_t* kp0 = nullptr;
            const int8_t* kp1 = nullptr;
            const int8_t* kp2 = nullptr;
            const int8_t* kp3 = nullptr;
            const int8_t* vp0 = nullptr;
            const int8_t* vp1 = nullptr;
            const int8_t* vp2 = nullptr;
            const int8_t* vp3 = nullptr;
            esimd::simd<float, 4> ks4 = 0.0f;
            esimd::simd<float, 4> vs4 = 0.0f;
            float ks_t = 0.0f;
            float vs_t = 0.0f;

            if (rem >= 4) {
              usm_sparse_tok_ptrs(row_ptr[idx + 0], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp0,
                                  vp0, ks_t, vs_t);
              ks4[0] = ks_t;
              vs4[0] = vs_t;
              usm_sparse_tok_ptrs(row_ptr[idx + 1], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp1,
                                  vp1, ks_t, vs_t);
              ks4[1] = ks_t;
              vs4[1] = vs_t;
              usm_sparse_tok_ptrs(row_ptr[idx + 2], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp2,
                                  vp2, ks_t, vs_t);
              ks4[2] = ks_t;
              vs4[2] = vs_t;
              usm_sparse_tok_ptrs(row_ptr[idx + 3], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp3,
                                  vp3, ks_t, vs_t);
              ks4[3] = ks_t;
              vs4[3] = vs_t;

              sparse_online_softmax_step_256<true>(qh0, qh1, qh2, qh3, kp0, kp1, kp2, kp3, vp0, vp1,
                                                   vp2, vp3, ks4, vs4, rem, m_max, l_sum, o0, o1,
                                                   o2, o3);
            } else {
              usm_sparse_tok_ptrs(row_ptr[idx + 0], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp0,
                                  vp0, ks_t, vs_t);
              ks4[0] = ks_t;
              vs4[0] = vs_t;
              if (rem > 1) {
                usm_sparse_tok_ptrs(row_ptr[idx + 1], vram_cap_tokens, kv_page_stride, kv_head_base,
                                    page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                    page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp1,
                                    vp1, ks_t, vs_t);
                ks4[1] = ks_t;
                vs4[1] = vs_t;
              }
              if (rem > 2) {
                usm_sparse_tok_ptrs(row_ptr[idx + 2], vram_cap_tokens, kv_page_stride, kv_head_base,
                                    page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                    page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp2,
                                    vp2, ks_t, vs_t);
                ks4[2] = ks_t;
                vs4[2] = vs_t;
              }

              sparse_online_softmax_step_256<false>(qh0, qh1, qh2, qh3, kp0, kp1, kp2, nullptr, vp0,
                                                    vp1, vp2, nullptr, ks4, vs4, rem, m_max, l_sum,
                                                    o0, o1, o2, o3);
            }
          }
        }

        if constexpr (kHasGate) {
          gqa_decode_256_slm_merge_and_store<kGateType, true>(s, tok, head, q_dim, m_max, l_sum, o0,
                                                              o1, o2, o3, attn_gate, attn_out);
        } else {
          gqa_decode_256_slm_merge_and_store<AttnGateType::kNone, false>(
              s, tok, head, q_dim, m_max, l_sum, o0, o1, o2, o3, nullptr, attn_out);
        }
      });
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
  constexpr uint32_t kSlmLOff = static_cast<uint32_t>(kMaxLocal) * 4u;                  // 256 B
  constexpr uint32_t kSlmOOff = static_cast<uint32_t>(kMaxLocal) * 8u;                  // 512 B
  constexpr uint32_t kSlmHalfOBytes = static_cast<uint32_t>(kHalfDim) * sizeof(float);  // 512 B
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

  constexpr int kMergeD = kHalfDim / kSubSplits;  // 16 (Sub=8) or 32 (Sub=4) floats/thread
  const uint32_t q_o_base = kSlmOOff + static_cast<uint32_t>(q_local * kSubSplits) * kSlmHalfOBytes;
  const uint32_t d_byte = static_cast<uint32_t>(sub * kMergeD) * sizeof(float);

  esimd::simd<float, kMergeD> acc_lo = 0.0f;
#pragma unroll
  for (int ks = 0; ks < kSubSplits; ++ks) {
    const float wk = static_cast<float>(w_sub[ks]);
    acc_lo += esimd::slm_block_load<float, kMergeD>(
                  q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
              wk;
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
#pragma unroll
  for (int ks = 0; ks < kSubSplits; ++ks) {
    const float wk = static_cast<float>(w_sub[ks]);
    acc_hi += esimd::slm_block_load<float, kMergeD>(
                  q_o_base + static_cast<uint32_t>(ks) * kSlmHalfOBytes + d_byte) *
              wk;
  }
  esimd::block_store<float, kMergeD>(o_dst + kHalfDim + sub * kMergeD, acc_hi, kScratchStoreProps);
}

// 2-deep pipelined 4-token FP32 online softmax over 4 K/V pointers (head_dim=256).
template <bool kIsFull4>
ESIMD_INLINE void sparse_split_online_softmax_4_raw(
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
    dots *= ks4;

    const float blk_max = esimd::hmax<float>(dots);
    const float new_max = (blk_max > m_max) ? blk_max : m_max;
    const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
    const esimd::simd<float, 4> p_w = esimd::exp(dots - new_max);
    o0 *= exp_old;
    o1 *= exp_old;
    o2 *= exp_old;
    o3 *= exp_old;
    l_sum = l_sum * exp_old + esimd::reduce<float>(p_w, std::plus<>{});
    m_max = new_max;
    const esimd::simd<float, 4> w = p_w * vs4;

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
    dots *= ks4;
    dots.merge(-1e30f, invalid);

    const float blk_max = esimd::hmax<float>(dots);
    const float new_max = (blk_max > m_max) ? blk_max : m_max;
    const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
    esimd::simd<float, 4> p_w = esimd::exp(dots - new_max);
    p_w.merge(0.0f, invalid);
    o0 *= exp_old;
    o1 *= exp_old;
    o2 *= exp_old;
    o3 *= exp_old;
    l_sum = l_sum * exp_old + esimd::reduce<float>(p_w, std::plus<>{});
    m_max = new_max;
    const esimd::simd<float, 4> w = p_w * vs4;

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

// Stage 1 of 2-Stage GQA-Grouped Split-KV Sparse FlashDecoding (head_dim=256).
// Groups all `gqa_ratio` Q-heads sharing 1 KV-head inside one WG (L1-shared KV) and uses a
// contiguous-4 fast path when `(t0 & 3) == 0 && t[1..3] == t0 + 1..3` (100% hit for compress=4).
template <int kSplitKv, int kSubSplits>
inline sycl::event launch_qwen38_gqa_sparse_decode_256_split_s1_impl(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    const int32_t* row_slots, const int32_t* row_counts, int row_slot_stride, float* split_scratch,
    int m, int n_heads, int n_kv_heads) {
  constexpr int kHeadDim = 256;
  constexpr int kChunk = 64;
  constexpr int kHalfDim = 128;
  constexpr int kPageTokens = 64;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kMaxLocal) * 8u +
      static_cast<uint32_t>(kMaxLocal) * static_cast<uint32_t>(kHalfDim) * sizeof(float);

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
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
        const int global_split = p * kSubSplits + sub;

        const int seq_len = row_counts[tok];
        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kTotalSplits - 1) / kTotalSplits;
        const int blk_begin = global_split * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;
        constexpr auto kIdxProps = xedeek::esimd_lsc::kLoadCached4;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<float, kChunk> qf0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<float, kChunk> qf1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<float, kChunk> qf2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<float, kChunk> qf3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          const int32_t* row_ptr = row_slots + static_cast<size_t>(tok) * row_slot_stride;
          const size_t kv_head_base = static_cast<size_t>(kvh) * kPageTokens;
          const size_t kv_page_stride = static_cast<size_t>(n_kv_heads) * kPageTokens;

          for (int idx = kv_begin; idx < kv_end; idx += 4) {
            const int rem = kv_end - idx;
            if (rem >= 4) {
              const esimd::simd<int32_t, 4> t4 =
                  esimd::block_load<int32_t, 4>(row_ptr + idx, kIdxProps);
              const int t0 = static_cast<int>(t4[0]);
              const int t1 = static_cast<int>(t4[1]);
              const int t2 = static_cast<int>(t4[2]);
              const int t3 = static_cast<int>(t4[3]);

              if (((t0 & 3) == 0) && (t1 == t0 + 1) && (t2 == t0 + 2) && (t3 == t0 + 3)) {
                const size_t s0 =
                    sparse_tok_scale_off(page_table, t0, kv_page_stride, kv_head_base);
                esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
                    reinterpret_cast<const uint32_t*>(k_scales + s0), kScaleProps);
                esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
                    reinterpret_cast<const uint32_t*>(v_scales + s0), kScaleProps);
                const esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
                const esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
                const size_t d0 = s0 * kHeadDim;
                sparse_split_online_softmax_4_raw<true>(
                    qf0, qf1, qf2, qf3, k_pages + d0, k_pages + d0 + 256u, k_pages + d0 + 512u,
                    k_pages + d0 + 768u, v_pages + d0, v_pages + d0 + 256u, v_pages + d0 + 512u,
                    v_pages + d0 + 768u, ks4, vs4, rem, m_max, l_sum, o0, o1, o2, o3);
              } else {
                const size_t s0 =
                    sparse_tok_scale_off(page_table, t0, kv_page_stride, kv_head_base);
                const size_t s1 =
                    sparse_tok_scale_off(page_table, t1, kv_page_stride, kv_head_base);
                const size_t s2 =
                    sparse_tok_scale_off(page_table, t2, kv_page_stride, kv_head_base);
                const size_t s3 =
                    sparse_tok_scale_off(page_table, t3, kv_page_stride, kv_head_base);
                esimd::simd<float, 4> ks4;
                ks4[0] = static_cast<float>(k_scales[s0]);
                ks4[1] = static_cast<float>(k_scales[s1]);
                ks4[2] = static_cast<float>(k_scales[s2]);
                ks4[3] = static_cast<float>(k_scales[s3]);
                esimd::simd<float, 4> vs4;
                vs4[0] = static_cast<float>(v_scales[s0]);
                vs4[1] = static_cast<float>(v_scales[s1]);
                vs4[2] = static_cast<float>(v_scales[s2]);
                vs4[3] = static_cast<float>(v_scales[s3]);
                sparse_split_online_softmax_4_raw<true>(
                    qf0, qf1, qf2, qf3, k_pages + s0 * kHeadDim, k_pages + s1 * kHeadDim,
                    k_pages + s2 * kHeadDim, k_pages + s3 * kHeadDim, v_pages + s0 * kHeadDim,
                    v_pages + s1 * kHeadDim, v_pages + s2 * kHeadDim, v_pages + s3 * kHeadDim, ks4,
                    vs4, rem, m_max, l_sum, o0, o1, o2, o3);
              }
            } else {
              const size_t s0 =
                  sparse_tok_scale_off(page_table, row_ptr[idx + 0], kv_page_stride, kv_head_base);
              const size_t s1 = (rem > 1) ? sparse_tok_scale_off(page_table, row_ptr[idx + 1],
                                                                 kv_page_stride, kv_head_base)
                                          : 0u;
              const size_t s2 = (rem > 2) ? sparse_tok_scale_off(page_table, row_ptr[idx + 2],
                                                                 kv_page_stride, kv_head_base)
                                          : 0u;
              esimd::simd<float, 4> ks4 = 0.0f;
              esimd::simd<float, 4> vs4 = 0.0f;
              ks4[0] = static_cast<float>(k_scales[s0]);
              vs4[0] = static_cast<float>(v_scales[s0]);
              if (rem > 1) {
                ks4[1] = static_cast<float>(k_scales[s1]);
                vs4[1] = static_cast<float>(v_scales[s1]);
              }
              if (rem > 2) {
                ks4[2] = static_cast<float>(k_scales[s2]);
                vs4[2] = static_cast<float>(v_scales[s2]);
              }
              sparse_split_online_softmax_4_raw<false>(
                  qf0, qf1, qf2, qf3, k_pages + s0 * kHeadDim, k_pages + s1 * kHeadDim,
                  k_pages + s2 * kHeadDim, nullptr, v_pages + s0 * kHeadDim,
                  v_pages + s1 * kHeadDim, v_pages + s2 * kHeadDim, nullptr, ks4, vs4, rem, m_max,
                  l_sum, o0, o1, o2, o3);
            }
          }
        }

        gqa_split_s1_slm_merge_256<kSplitKv, kSubSplits>(
            q_local, sub, tok, head, p, m, n_heads, m_max, l_sum, o0, o1, o2, o3, split_scratch);
      });
}

// Stage 1 of 2-Stage GQA-Grouped Split-KV Dual-Source (VRAM + Host USM) Sparse FlashDecoding.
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
  constexpr int kPageTokens = 64;
  constexpr int kTotalSplits = kSplitKv * kSubSplits;
  constexpr int kMaxLocal = 64;
  constexpr uint32_t kTotalSlmBytes =
      static_cast<uint32_t>(kMaxLocal) * 8u +
      static_cast<uint32_t>(kMaxLocal) * static_cast<uint32_t>(kHalfDim) * sizeof(float);

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const int local_size = gqa_ratio * kSubSplits;
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads * kSplitKv;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * static_cast<size_t>(local_size)),
                        sycl::range<1>(static_cast<size_t>(local_size))),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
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
        const int global_split = p * kSubSplits + sub;

        const int seq_len = row_counts[tok];
        const int total_blks = (seq_len + 3) / 4;
        const int blks_per_split = (total_blks + kTotalSplits - 1) / kTotalSplits;
        const int blk_begin = global_split * blks_per_split;
        int blk_end = blk_begin + blks_per_split;
        if (blk_end > total_blks) blk_end = total_blks;
        const int kv_begin = blk_begin * 4;
        int kv_end = blk_end * 4;
        if (kv_end > seq_len) kv_end = seq_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kChunk> o0 = 0.0f;
        esimd::simd<float, kChunk> o1 = 0.0f;
        esimd::simd<float, kChunk> o2 = 0.0f;
        esimd::simd<float, kChunk> o3 = 0.0f;

        constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;
        constexpr auto kIdxProps = xedeek::esimd_lsc::kLoadCached4;

        if (kv_begin < kv_end) {
          const sycl::half* q_ptr =
              q_rot + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(head) * kHeadDim;
          const esimd::simd<float, kChunk> qf0 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 0, kKvProps);
          const esimd::simd<float, kChunk> qf1 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 64, kKvProps);
          const esimd::simd<float, kChunk> qf2 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 128, kKvProps);
          const esimd::simd<float, kChunk> qf3 =
              esimd::block_load<sycl::half, kChunk>(q_ptr + 192, kKvProps);

          const int32_t* row_ptr = row_slots + static_cast<size_t>(tok) * row_slot_stride;
          const size_t kv_head_base = static_cast<size_t>(kvh) * kPageTokens;
          const size_t kv_page_stride = static_cast<size_t>(n_kv_heads) * kPageTokens;

          for (int idx = kv_begin; idx < kv_end; idx += 4) {
            const int rem = kv_end - idx;
            if (rem >= 4) {
              const esimd::simd<int32_t, 4> t4 =
                  esimd::block_load<int32_t, 4>(row_ptr + idx, kIdxProps);
              const int t0 = static_cast<int>(t4[0]);
              const int t1 = static_cast<int>(t4[1]);
              const int t2 = static_cast<int>(t4[2]);
              const int t3 = static_cast<int>(t4[3]);

              const bool same_tier = (t0 < vram_cap_tokens) == (t3 < vram_cap_tokens);
              if (same_tier && ((t0 & 3) == 0) && (t1 == t0 + 1) && (t2 == t0 + 2) &&
                  (t3 == t0 + 3)) {
                const bool in_vram = (t0 < vram_cap_tokens);
                const int32_t* pt = in_vram ? page_table_v : page_table_h;
                const int8_t* kp = in_vram ? k_pages_v : k_pages_h;
                const sycl::half* ks = in_vram ? k_scales_v : k_scales_h;
                const int8_t* vp = in_vram ? v_pages_v : v_pages_h;
                const sycl::half* vs = in_vram ? v_scales_v : v_scales_h;
                const size_t s0 = sparse_tok_scale_off(pt, t0, kv_page_stride, kv_head_base);
                esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
                    reinterpret_cast<const uint32_t*>(ks + s0), kScaleProps);
                esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
                    reinterpret_cast<const uint32_t*>(vs + s0), kScaleProps);
                const esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
                const esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
                const size_t d0 = s0 * kHeadDim;
                sparse_split_online_softmax_4_raw<true>(
                    qf0, qf1, qf2, qf3, kp + d0, kp + d0 + 256u, kp + d0 + 512u, kp + d0 + 768u,
                    vp + d0, vp + d0 + 256u, vp + d0 + 512u, vp + d0 + 768u, ks4, vs4, rem, m_max,
                    l_sum, o0, o1, o2, o3);
              } else {
                const int8_t* kp0 = nullptr;
                const int8_t* kp1 = nullptr;
                const int8_t* kp2 = nullptr;
                const int8_t* kp3 = nullptr;
                const int8_t* vp0 = nullptr;
                const int8_t* vp1 = nullptr;
                const int8_t* vp2 = nullptr;
                const int8_t* vp3 = nullptr;
                esimd::simd<float, 4> ks4 = 0.0f;
                esimd::simd<float, 4> vs4 = 0.0f;
                float ks_t = 0.0f;
                float vs_t = 0.0f;
                usm_sparse_tok_ptrs(t0, vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
                                    k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
                                    k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp0, vp0, ks_t,
                                    vs_t);
                ks4[0] = ks_t;
                vs4[0] = vs_t;
                usm_sparse_tok_ptrs(t1, vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
                                    k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
                                    k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp1, vp1, ks_t,
                                    vs_t);
                ks4[1] = ks_t;
                vs4[1] = vs_t;
                usm_sparse_tok_ptrs(t2, vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
                                    k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
                                    k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp2, vp2, ks_t,
                                    vs_t);
                ks4[2] = ks_t;
                vs4[2] = vs_t;
                usm_sparse_tok_ptrs(t3, vram_cap_tokens, kv_page_stride, kv_head_base, page_table_v,
                                    k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_h,
                                    k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp3, vp3, ks_t,
                                    vs_t);
                ks4[3] = ks_t;
                vs4[3] = vs_t;
                sparse_split_online_softmax_4_raw<true>(qf0, qf1, qf2, qf3, kp0, kp1, kp2, kp3, vp0,
                                                        vp1, vp2, vp3, ks4, vs4, rem, m_max, l_sum,
                                                        o0, o1, o2, o3);
              }
            } else {
              const int8_t* kp0 = nullptr;
              const int8_t* kp1 = nullptr;
              const int8_t* kp2 = nullptr;
              const int8_t* vp0 = nullptr;
              const int8_t* vp1 = nullptr;
              const int8_t* vp2 = nullptr;
              esimd::simd<float, 4> ks4 = 0.0f;
              esimd::simd<float, 4> vs4 = 0.0f;
              float ks_t = 0.0f;
              float vs_t = 0.0f;
              usm_sparse_tok_ptrs(row_ptr[idx + 0], vram_cap_tokens, kv_page_stride, kv_head_base,
                                  page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                  page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp0,
                                  vp0, ks_t, vs_t);
              ks4[0] = ks_t;
              vs4[0] = vs_t;
              if (rem > 1) {
                usm_sparse_tok_ptrs(row_ptr[idx + 1], vram_cap_tokens, kv_page_stride, kv_head_base,
                                    page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                    page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp1,
                                    vp1, ks_t, vs_t);
                ks4[1] = ks_t;
                vs4[1] = vs_t;
              }
              if (rem > 2) {
                usm_sparse_tok_ptrs(row_ptr[idx + 2], vram_cap_tokens, kv_page_stride, kv_head_base,
                                    page_table_v, k_pages_v, k_scales_v, v_pages_v, v_scales_v,
                                    page_table_h, k_pages_h, k_scales_h, v_pages_h, v_scales_h, kp2,
                                    vp2, ks_t, vs_t);
                ks4[2] = ks_t;
                vs4[2] = vs_t;
              }
              sparse_split_online_softmax_4_raw<false>(qf0, qf1, qf2, qf3, kp0, kp1, kp2, nullptr,
                                                       vp0, vp1, vp2, nullptr, ks4, vs4, rem, m_max,
                                                       l_sum, o0, o1, o2, o3);
            }
          }
        }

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
  constexpr uint32_t kQSlmBytes = kBM * kHeadDim * sizeof(sycl::half);   // 16384B
  constexpr uint32_t kKsSlmOff = kQSlmOff + kQSlmBytes;                  // 16384B
  constexpr uint32_t kKsSlmBytes = kBN * sizeof(float);                  // 64B
  constexpr uint32_t kKvSlmOff = kKsSlmOff + kKsSlmBytes;                // 16448B
  constexpr uint32_t kKvSlmBytes = kBN * kHeadDim * sizeof(sycl::half);  // 8192B
  constexpr uint32_t kTotalSlmBytes = kKvSlmOff + kKvSlmBytes;           // 24640B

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

        // Load Q[2, 256] ONCE into Q_slm in DPAS A-ready layout:
        //   Q_slm[(lid * 16 + dstep) * 64B] = A[2, 16] for d = dstep*16..+15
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

        const int k_nb = lid >> 3;   // 0..1 (8-token K block)
        const int k_n = lid & 7;     // 0..7 (column in K block)
        const int v_p = lid >> 1;    // 0..7 (VNNI-2 token pair)
        const int v_half = lid & 1;  // 0..1 (0..127 or 128..255)
        const esimd::simd<uint32_t, 8> k_poffs(static_cast<uint32_t>(k_n) * 4u, 32u);
        const esimd::simd<int32_t, kBN> lanes16(0, 1);

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          const int pid = page_table[kv0 / kPageTokens];
          const int slot0 = kv0 & (kPageTokens - 1);
          const size_t page_sc_base = (static_cast<size_t>(pid) * n_kv_heads + kvh) * kPageTokens;

          // Phase 1: Cooperative load of K[16, 256] (1 token/thread) -> VNNI-2 K_slm.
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

          // Phase 2: S[2, 16] = Q_slm[2, 256] * K_slm[16, 256]^T via 32x dpas<8, 2>.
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

          // Issue V global loads (128B x 2 per thread) while softmax runs!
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

          // Phase 3: Vectorized SIMD16 online softmax + causal mask -> P_h[2, 16].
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

          // Pack V[16, 256] into VNNI-2 V_slm in two 64-element halves (0 scatter, low GRF).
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

          // Phase 4: O[2, 256] += P_h[2, 16] * V_slm[16, 256] via 32x dpas<8, 2>.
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

        // Epilogue: normalize + fused output gate + coalesced stores (unrolled for 0 spill).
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
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_decode_256_impl<AttnGateType::kNone, false>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
        pos_start_imm, pos_start_dev, n_heads, n_kv_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_decode_256_impl<AttnGateType::kSigmoid, true>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
        pos_start_imm, pos_start_dev, n_heads, n_kv_heads);
  }
  return detail::launch_qwen38_gqa_decode_256_impl<AttnGateType::kSwish, true>(
      q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
      pos_start_imm, pos_start_dev, n_heads, n_kv_heads);
}

sycl::event launch_qwen38_gqa_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, float* split_scratch, sycl::half* attn_out, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, AttnGateType gate_type) {
  const int gqa_ratio = n_heads / n_kv_heads;
  if (gqa_ratio <= 8) {
    detail::launch_qwen38_gqa_decode_256_split_s1_impl<16, 8>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, split_scratch, m, pos_start_imm,
        pos_start_dev, n_heads, n_kv_heads);
  } else {
    detail::launch_qwen38_gqa_decode_256_split_s1_impl<16, 4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, split_scratch, m, pos_start_imm,
        pos_start_dev, n_heads, n_kv_heads);
  }
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kNone, false, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSigmoid, true, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSwish, true, 16>(
      q, split_scratch, attn_gate, attn_out, m, n_heads);
}

sycl::event launch_qwen38_gqa_sparse_decode_256(sycl::queue& q, const sycl::half* q_rot,
                                                const sycl::half* attn_gate, const int8_t* k_pages,
                                                const sycl::half* k_scales, const int8_t* v_pages,
                                                const sycl::half* v_scales,
                                                const int32_t* page_table, const int32_t* row_slots,
                                                const int32_t* row_counts, int row_slot_stride,
                                                sycl::half* attn_out, int m, int n_heads,
                                                int n_kv_heads, AttnGateType gate_type) {
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_sparse_decode_256_impl<AttnGateType::kNone, false>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_sparse_decode_256_impl<AttnGateType::kSigmoid, true>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  }
  return detail::launch_qwen38_gqa_sparse_decode_256_impl<AttnGateType::kSwish, true>(
      q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, row_slots, row_counts,
      row_slot_stride, attn_out, m, n_heads, n_kv_heads);
}

sycl::event launch_qwen38_gqa_usm_sparse_decode_256(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads,
    AttnGateType gate_type) {
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_usm_sparse_decode_256_impl<AttnGateType::kNone, false>(
        q, q_rot, attn_gate, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v,
        vram_cap_tokens, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_usm_sparse_decode_256_impl<AttnGateType::kSigmoid, true>(
        q, q_rot, attn_gate, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v,
        vram_cap_tokens, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots,
        row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
  }
  return detail::launch_qwen38_gqa_usm_sparse_decode_256_impl<AttnGateType::kSwish, true>(
      q, q_rot, attn_gate, k_pages_v, k_scales_v, v_pages_v, v_scales_v, page_table_v,
      vram_cap_tokens, k_pages_h, k_scales_h, v_pages_h, v_scales_h, page_table_h, row_slots,
      row_counts, row_slot_stride, attn_out, m, n_heads, n_kv_heads);
}

sycl::event launch_qwen38_gqa_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type) {
  const int gqa_ratio = n_heads / n_kv_heads;
  if (gqa_ratio <= 8) {
    detail::launch_qwen38_gqa_sparse_decode_256_split_s1_impl<16, 8>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  } else {
    detail::launch_qwen38_gqa_sparse_decode_256_split_s1_impl<16, 4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, row_slots, row_counts,
        row_slot_stride, split_scratch, m, n_heads, n_kv_heads);
  }
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kNone, false, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSigmoid, true, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSwish, true, 16>(
      q, split_scratch, attn_gate, attn_out, m, n_heads);
}

sycl::event launch_qwen38_gqa_usm_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type) {
  const int gqa_ratio = n_heads / n_kv_heads;
  if (gqa_ratio <= 8) {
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
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kNone, false, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSigmoid, true, 16>(
        q, split_scratch, attn_gate, attn_out, m, n_heads);
  }
  return detail::launch_qwen38_gqa_decode_256_split_s2_impl<AttnGateType::kSwish, true, 16>(
      q, split_scratch, attn_gate, attn_out, m, n_heads);
}

sycl::event launch_qwen38_gqa_prefill_256(sycl::queue& q, const sycl::half* q_rot,
                                          const sycl::half* attn_gate, const int8_t* k_pages,
                                          const sycl::half* k_scales, const int8_t* v_pages,
                                          const sycl::half* v_scales, const int32_t* page_table,
                                          sycl::half* attn_out, int m, int pos_start, int n_heads,
                                          int n_kv_heads, AttnGateType gate_type) {
  const bool has_gate = (attn_gate != nullptr && gate_type != AttnGateType::kNone);
  if (!has_gate) {
    return detail::launch_qwen38_gqa_prefill_256_impl<AttnGateType::kNone, false>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
        pos_start, n_heads, n_kv_heads);
  }
  if (gate_type == AttnGateType::kSigmoid) {
    return detail::launch_qwen38_gqa_prefill_256_impl<AttnGateType::kSigmoid, true>(
        q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m,
        pos_start, n_heads, n_kv_heads);
  }
  return detail::launch_qwen38_gqa_prefill_256_impl<AttnGateType::kSwish, true>(
      q, q_rot, attn_gate, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_start,
      n_heads, n_kv_heads);
}

}  // namespace xedeek::kernels
