#pragma once

// Inkling-2-Mini AttnRes depth norm, attention QKV prep/KV store, and
// controller v2 ESIMD kernels.

#include "kernels/esimd_loop_common.hpp"

namespace xedeek::kernels {

sycl::event launch_inkling_depth_norm(sycl::queue& q, const sycl::half* x, const sycl::half* blocks,
                                      int n_blocks, const float* queries, const float* norm0,
                                      const float* norm1, const float* norm2, sycl::half* out0,
                                      sycl::half* out1, sycl::half* out2, sycl::half* partial_out,
                                      int n_out, int hidden, float eps, int batch_m) {
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));
  const ::xedeek::InklingDepthNormParams p{
      x,
      blocks,
      queries,
      norm0,
      norm1,
      norm2,
      out0,
      out1,
      out2,
      partial_out,
      static_cast<uint64_t>(batch_m) * static_cast<uint64_t>(hidden),
      n_blocks,
      n_out,
      hidden,
      hidden / 32,
      inv_hidden,
      inv_sqrt_hidden,
      eps,
      0u,
  };

  if (hidden == 2304 && n_blocks >= 0 && n_blocks <= 4) {
    static constexpr int kThreads = 36;
    static constexpr int kVec = 64;
    static constexpr int kMaxCand = 5;
    static constexpr int kSlmStride = 40;
    static constexpr uint32_t kOffSq = 0u;
    static constexpr uint32_t kOffDot = kSlmStride * sizeof(float);
    static constexpr uint32_t kOffAlpha = kOffDot + kMaxCand * kSlmStride * sizeof(float);
    static constexpr uint32_t kSlmBytes = kOffAlpha + 8u * sizeof(float);

    auto run_fast = [&](auto batched_tag) -> sycl::event {
      constexpr bool kBatched = decltype(batched_tag)::value;
      return q.parallel_for(
          sycl::nd_range<2>(
              sycl::range<2>(static_cast<size_t>(batch_m) * static_cast<size_t>(n_out), kThreads),
              sycl::range<2>(1, kThreads)),
          [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int wg = static_cast<int>(item.get_group(0));
            const int tok = kBatched ? (wg / p.n_out) : 0;
            const int s = kBatched ? (wg - tok * p.n_out) : wg;
            const int lid = static_cast<int>(item.get_local_id(1));
            const int c = lid * kVec;
            const size_t tok_off =
                kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(p.hidden)) : 0u;

            constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
            constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
            const float* nw = select3(s, p.norm0, p.norm1, p.norm2);
            sycl::half* dst_base = static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2));
            sycl::half* dst = (dst_base != nullptr) ? (dst_base + tok_off) : nullptr;
            const sycl::half* x_tok = static_cast<const sycl::half*>(p.x) + tok_off;
            const sycl::half* blocks_tok =
                (p.blocks != nullptr) ? (static_cast<const sycl::half*>(p.blocks) + tok_off)
                                      : nullptr;
            sycl::half* partial_tok = (p.partial_out != nullptr)
                                          ? (static_cast<sycl::half*>(p.partial_out) + tok_off)
                                          : nullptr;
            const float* q_ptr =
                (p.queries != nullptr) ? (p.queries + static_cast<size_t>(s) * p.hidden) : nullptr;

            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(x_tok + c, kLoadProps);
            slm_put_f32(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                        esimd::reduce<float>(xv * xv, std::plus<>{}));

            esimd::simd<sycl::half, kVec> bh[4];
            if (q_ptr != nullptr) {
              const esimd::simd<float, kVec> qv =
                  esimd::block_load<float, kVec>(q_ptr + c, kLoadProps);
              slm_put_f32(
                  kOffDot + static_cast<uint32_t>(p.n_blocks * kSlmStride + lid) * sizeof(float),
                  esimd::reduce<float>(qv * xv, std::plus<>{}));
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                if (p.n_blocks >= b + 1) {
                  bh[b] = esimd::block_load<sycl::half, kVec>(
                      blocks_tok + static_cast<size_t>(b) * p.blk_stride + c, kLoadProps);
                  slm_put_f32(
                      kOffDot + static_cast<uint32_t>(b * kSlmStride + lid) * sizeof(float),
                      esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh[b]), std::plus<>{}));
                }
              }
            }
            esimd::barrier();

            const float inv_rms = rsqrt_nr(reduce_slm_sum<kThreads>(kOffSq) * p.inv_hidden + p.eps);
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
                lid, p.n_blocks, kOffDot, kOffAlpha, inv_rms, p.inv_sqrt_hidden);

            const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
            esimd::simd<float, kVec> v = xv * (inv_rms * static_cast<float>(alpha[p.n_blocks]));
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              if (p.n_blocks >= b + 1) {
                v += static_cast<float>(alpha[b]) * esimd::simd<float, kVec>(bh[b]);
              }
            }

            if (nw == nullptr) {
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
              return;
            }

            const float inv_orms = slm_rmsnorm_inv<kThreads>(
                lid, esimd::reduce<float>(v * v, std::plus<>{}), kOffSq, p.inv_hidden, p.eps);
            esimd::block_store<sycl::half, kVec>(
                dst + c,
                esimd::simd<sycl::half, kVec>((v * inv_orms) *
                                              esimd::block_load<float, kVec>(nw + c, kLoadProps)),
                kStoreProps);
          });
    };
    return (batch_m == 1) ? run_fast(std::false_type{}) : run_fast(std::true_type{});
  }

  static constexpr int kThreads = 32;
  static constexpr int kVec = 32;
  static constexpr int kMaxCand = 6;
  static constexpr uint32_t kOffSq = 0u;
  static constexpr uint32_t kOffDot = kThreads * sizeof(float);
  static constexpr uint32_t kOffAlpha = kOffDot + kMaxCand * kThreads * sizeof(float);
  static constexpr uint32_t kSlmBytes = kOffAlpha + 8u * sizeof(float);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_out), kThreads),
                        sycl::range<2>(1, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
        const float* nw = select3(s, p.norm0, p.norm1, p.norm2);
        sycl::half* dst = static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2));
        const sycl::half* xp = static_cast<const sycl::half*>(p.x);
        const sycl::half* bp = static_cast<const sycl::half*>(p.blocks);
        sycl::half* part_out = static_cast<sycl::half*>(p.partial_out);

        constexpr int kMaxRegChunks = 3;
        esimd::simd<float, kVec> x_reg[kMaxRegChunks];
        float sq = 0.0f;
        float dots[kMaxCand] = {};
        const float* q_ptr =
            (p.queries != nullptr) ? (p.queries + static_cast<size_t>(s) * p.hidden) : nullptr;

        int reg_i = 0;
        for (int chunk = lid; chunk < p.chunks; chunk += kThreads, ++reg_i) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> xv =
              esimd::block_load<sycl::half, kVec>(xp + c, kLoadProps);
          if (reg_i < kMaxRegChunks) x_reg[reg_i] = xv;
          sq += esimd::reduce<float>(xv * xv, std::plus<>{});
          if (q_ptr != nullptr) {
            const esimd::simd<float, kVec> qv =
                esimd::block_load<float, kVec>(q_ptr + c, kLoadProps);
            dots[p.n_blocks] += esimd::reduce<float>(qv * xv, std::plus<>{});
            for (int b = 0; b < p.n_blocks; ++b) {
              const esimd::simd<float, kVec> bv = esimd::block_load<sycl::half, kVec>(
                  bp + static_cast<size_t>(b) * p.hidden + c, kLoadProps);
              dots[b] += esimd::reduce<float>(qv * bv, std::plus<>{});
            }
          }
        }

        auto load_x_cached = [&](int ri, int c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kVec> {
          return (ri < kMaxRegChunks)
                     ? x_reg[ri]
                     : esimd::simd<float, kVec>(
                           esimd::block_load<sycl::half, kVec>(xp + c, kLoadProps));
        };

        slm_put_f32(kOffSq + static_cast<uint32_t>(lid) * sizeof(float), sq);
        if (q_ptr != nullptr) {
          for (int b = 0; b <= p.n_blocks; ++b) {
            slm_put_f32(kOffDot + static_cast<uint32_t>(b * kThreads + lid) * sizeof(float),
                        dots[b]);
          }
        }
        esimd::barrier();

        const float inv_rms = rsqrt_nr(reduce_slm_sum<kThreads>(kOffSq) * p.inv_hidden + p.eps);

        if (s == 0 && part_out != nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < p.chunks; chunk += kThreads, ++ri) {
            const int c = chunk * kVec;
            esimd::block_store<sycl::half, kVec>(
                part_out + c, esimd::simd<sycl::half, kVec>(load_x_cached(ri, c) * inv_rms),
                kStoreProps);
          }
        }

        if (q_ptr == nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < p.chunks; chunk += kThreads, ++ri) {
            const int c = chunk * kVec;
            esimd::simd<float, kVec> v = load_x_cached(ri, c) * inv_rms;
            if (nw != nullptr) v *= esimd::block_load<float, kVec>(nw + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
          }
          return;
        }

        depth_norm_softmax_slm<kThreads, kThreads, kMaxCand>(lid, p.n_blocks, kOffDot, kOffAlpha,
                                                             inv_rms, p.inv_sqrt_hidden);

        const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
        const float w_last = alpha[p.n_blocks];

        float out_sq = 0.0f;
        int ri = 0;
        for (int chunk = lid; chunk < p.chunks; chunk += kThreads, ++ri) {
          const int c = chunk * kVec;
          esimd::simd<float, kVec> v = load_x_cached(ri, c) * (inv_rms * w_last);
          for (int b = 0; b < p.n_blocks; ++b) {
            v += static_cast<float>(alpha[b]) *
                 esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                     bp + static_cast<size_t>(b) * p.hidden + c, kLoadProps));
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

        const float inv_orms = slm_rmsnorm_inv<kThreads>(lid, out_sq, kOffSq, p.inv_hidden, p.eps);

        ri = 0;
        for (int chunk = lid; chunk < p.chunks; chunk += kThreads, ++ri) {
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
  esimd::simd<float, kVec> h1, h2, h3, w0, w1, w2, w3;
  load_ring_taps3<kVec>(ring, kv_dim, c, p, h1, h2, h3);
  esimd::block_store<sycl::half, kVec>(ring + static_cast<size_t>(p & 15) * kv_dim + c, cur_h,
                                       kStoreProps);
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
  const ::xedeek::InklingAttnPrepStoreQ8Params p{
      qrgs,
      k_proj,
      v_proj,
      in_k,
      in_v,
      k_sconv_w,
      v_sconv_w,
      k_sconv_proj,
      v_sconv_proj,
      k_ring,
      v_ring,
      q_clip_scale,
      rel_clip_scale,
      k_cache,
      k_scales,
      v_cache,
      v_scales,
      pos_dev,
      num_heads,
      num_kv_heads,
      head_dim,
      d_rel,
      r_wgs,
      num_heads * head_dim,
      num_kv_heads * head_dim,
      hidden,
      max_kv_slots,
      pos_imm,
      qk_clip,
      rel_clip,
      eps,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(total_wgs), kThreads),
                        sycl::range<2>(1, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int kind_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int pos = (p.pos_dev != nullptr) ? p.pos_dev[0] : p.pos_imm;
        inkling_attn_prep_store_body<kIsGlobal, true>(
            kind_id, lid, pos, p.num_heads, p.head_dim, static_cast<sycl::half*>(p.qrgs),
            p.q_clip_scale, p.qk_clip, p.r_wgs, p.d_rel, p.q_dim, p.rel_clip_scale, p.rel_clip,
            p.num_kv_heads, static_cast<const sycl::half*>(p.k_proj),
            static_cast<const sycl::half*>(p.v_proj), p.k_sconv_w, p.v_sconv_w,
            static_cast<const sycl::half*>(p.k_sconv_proj),
            static_cast<const sycl::half*>(p.v_sconv_proj), static_cast<const sycl::half*>(p.in_k),
            static_cast<const sycl::half*>(p.in_v), static_cast<sycl::half*>(p.k_ring),
            static_cast<sycl::half*>(p.v_ring), p.k_cache, p.v_cache, p.k_scales, p.v_scales,
            kIsGlobal ? p.hidden : 0, p.kv_dim, p.eps, p.max_kv_slots);
      });
}

}  // namespace

namespace {

LOOP_INLINE void controller_v2_depth2_weights(float t0, float t1, float inv_sqrt_hidden, float& w0,
                                              float& w1) {
  const float l0 = t0 * inv_sqrt_hidden;
  const float l1 = t1 * inv_sqrt_hidden;
  const float mx = (l0 > l1) ? l0 : l1;
  const float e0 = esimd::exp(l0 - mx);
  const float e1 = esimd::exp(l1 - mx);
  w0 = e0 / (e0 + e1);
  w1 = e1 / (e0 + e1);
}

template <int kVec, int kCount, bool kUnroll>
LOOP_INLINE void controller_v2_up_accum(const sycl::half* wuf, const sycl::half* wug,
                                        const esimd::simd<float, kCount>& dv, int r_begin,
                                        int hidden, int c, esimd::simd<float, kVec>& af,
                                        esimd::simd<float, kVec>& ag) {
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

template <int kVec>
LOOP_INLINE void controller_v2_store_tanh_blend(const sycl::half* xs_c, const sycl::half* msg_c,
                                                sycl::half* dst_c,
                                                const esimd::simd<float, kVec>& af,
                                                const esimd::simd<float, kVec>& ag) {
  constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
  const esimd::simd<float, kVec> xv = esimd::block_load<sycl::half, kVec>(xs_c, kActProps);
  const esimd::simd<float, kVec> mv = esimd::block_load<sycl::half, kVec>(msg_c, kActProps);
  esimd::block_store<sycl::half, kVec>(
      dst_c, esimd::simd<sycl::half, kVec>((1.0f - esimd_tanh(af)) * xv + esimd_tanh(ag) * mv),
      xedeek::esimd_lsc::kStoreStream32);
}

template <int kThreads, int kVec, bool kSingleChunk>
LOOP_INLINE void controller_v2_rmsnorm_inplace(sycl::half* dst, const float* nw, int lid,
                                               int chunks, float inv_hidden, float eps) {
  if constexpr (kSingleChunk) {
    constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
    const int c = lid * kVec;
    const esimd::simd<float, kVec> v = esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
    const float inv_rms = slm_rmsnorm_inv<kThreads>(lid, esimd::reduce<float>(v * v, std::plus<>{}),
                                                    0u, inv_hidden, eps);
    esimd::block_store<sycl::half, kVec>(
        dst + c,
        esimd::simd<sycl::half, kVec>((v * inv_rms) *
                                      esimd::block_load<float, kVec>(nw + c, kActProps)),
        xedeek::esimd_lsc::kStoreStream64);
  } else {
    constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
    float sq = 0.0f;
    for (int chunk = lid; chunk < chunks; chunk += kThreads) {
      const esimd::simd<float, kVec> v =
          esimd::block_load<sycl::half, kVec>(dst + chunk * kVec, kActProps);
      sq += esimd::reduce<float>(v * v, std::plus<>{});
    }
    const float inv_rms = slm_rmsnorm_inv<kThreads>(lid, sq, 0u, inv_hidden, eps);
    for (int chunk = lid; chunk < chunks; chunk += kThreads) {
      const int c = chunk * kVec;
      const esimd::simd<float, kVec> v = esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
      esimd::block_store<sycl::half, kVec>(
          dst + c,
          esimd::simd<sycl::half, kVec>((v * inv_rms) *
                                        esimd::block_load<float, kVec>(nw + c, kActProps)),
          xedeek::esimd_lsc::kStoreStream32);
    }
  }
}

template <bool kBatched>
sycl::event launch_controller_v2_tail_2304(sycl::queue& q,
                                           const ::xedeek::InklingControllerV2Params& p,
                                           int batch_m) {
  constexpr int kRank = kInklingCrossPassRank;
  const size_t total_groups =
      kBatched ? (static_cast<size_t>(batch_m) * static_cast<size_t>(p.n_streams))
               : static_cast<size_t>(p.n_streams);

  // Kernel 2: Split-K=8 down-proj d[tok, s, r] = w_down[s, r, :] @ cat[tok, s, :]
  {
    constexpr int kSplitK = 8, kRanksPerWg = 2, kLocal = kRanksPerWg * kSplitK, kVec = 32;
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);

    q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(total_groups, static_cast<size_t>((kRank / kRanksPerWg) * kLocal)),
            sycl::range<2>(1, kLocal)),
        [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          const int tok = kBatched ? (grp / p.n_streams) : 0;
          const int s = kBatched ? (grp - tok * p.n_streams) : grp;
          const int lid = static_cast<int>(item.get_local_id(1));
          const int local_r = lid / kSplitK;
          const int ks = lid % kSplitK;
          const int r = static_cast<int>(item.get_group(1)) * kRanksPerWg + local_r;

          const sycl::half* cat_s =
              static_cast<const sycl::half*>(p.cat_scratch) + static_cast<size_t>(grp) * p.cat_dim;
          const sycl::half* wd_row = static_cast<const sycl::half*>(p.w_down) +
                                     static_cast<size_t>(s * kRank + r) * p.cat_dim;
          slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float),
                      dot_f16_dual<kVec>(cat_s, wd_row, ks * p.k_slice, (ks + 1) * p.k_slice,
                                         xedeek::esimd_lsc::kLoadCached64,
                                         xedeek::esimd_lsc::kLoadStream64));
          esimd::barrier();

          if (ks == 0) {
            const auto p8 = esimd::slm_block_load<float, kSplitK>(
                static_cast<uint32_t>(local_r * kSplitK) * sizeof(float));
            esimd::block_store<float, 1>(
                p.d_scratch + grp * kRank + r,
                esimd::simd<float, 1>(esimd::reduce<float>(p8, std::plus<>{})));
          }
        });
  }

  // Kernel 3a: Split-R=4 up-project + (1 - tanh(af))*x + tanh(ag)*msg
  {
    constexpr int kSplitR = 4, kVec = 32;
    const int chunks = p.hidden / kVec;
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSplitR * 2 * kVec) * sizeof(float);

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(total_groups, static_cast<size_t>(chunks * kSplitR)),
                          sycl::range<2>(1, kSplitR)),
        [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          const int tok = kBatched ? (grp / p.n_streams) : 0;
          const int s = kBatched ? (grp - tok * p.n_streams) : grp;
          const int c = static_cast<int>(item.get_group(1)) * kVec;
          const int ks = static_cast<int>(item.get_local_id(1));
          const size_t tok_off =
              kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(p.hidden)) : 0u;

          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
          const sycl::half* wuf = static_cast<const sycl::half*>(p.w_up_forget) +
                                  static_cast<size_t>(s * kRank) * p.hidden;
          const sycl::half* wug = static_cast<const sycl::half*>(p.w_up_gain) +
                                  static_cast<size_t>(s * kRank) * p.hidden;

          const int r_begin = ks * (kRank / kSplitR);
          const esimd::simd<float, 16> dv =
              esimd::block_load<float, 16>(p.d_scratch + grp * kRank + r_begin, kActProps);
          esimd::simd<float, kVec> af = 0.0f, ag = 0.0f;
          controller_v2_up_accum<kVec, 16, true>(wuf, wug, dv, r_begin, p.hidden, c, af, ag);

          slm_store_reduce2<kSplitR, kVec>(ks, 0, ks, af, ag);

          if (ks == 0) {
            const sycl::half* xs =
                static_cast<const sycl::half*>(select3(s, p.x0, p.x1, p.x2)) + tok_off;
            sycl::half* dst =
                static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2)) + tok_off;
            const sycl::half* msg_s =
                static_cast<const sycl::half*>(p.msg_scratch) + static_cast<size_t>(grp) * p.hidden;
            controller_v2_store_tanh_blend<kVec>(xs + c, msg_s + c, dst + c, af, ag);
          }
        });
  }

  // Kernel 3b: zero-loop register-resident RMSNorm(norm_w)
  constexpr int kThreads = 36, kVec = 64;
  constexpr uint32_t kSlmSqBytes = 40u * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(total_groups, kThreads), sycl::range<2>(1, kThreads)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmSqBytes>();
        const int grp = static_cast<int>(item.get_group(0));
        const int tok = kBatched ? (grp / p.n_streams) : 0;
        const int s = kBatched ? (grp - tok * p.n_streams) : grp;
        const int lid = static_cast<int>(item.get_local_id(1));
        const size_t tok_off =
            kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(p.hidden)) : 0u;

        const float* nw = select3(s, p.norm0, p.norm1, p.norm2);
        if (nw == nullptr) return;
        sycl::half* dst = static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2)) + tok_off;
        controller_v2_rmsnorm_inplace<kThreads, kVec, true>(dst, nw, lid, 0, p.inv_hidden, p.eps);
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
  const int chunks = hidden / 32;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));
  const ::xedeek::InklingControllerV2Params p{
      x0,     x1,      x2,          saved,       prior_last,  cp_q0,           cp_q1,
      cp_q2,  w_down,  w_up_forget, w_up_gain,   norm0,       norm1,           norm2,
      out0,   out1,    out2,        msg_scratch, cat_scratch, d_scratch,       n_streams,
      hidden, cat_dim, cat_dim / 8, chunks,      inv_hidden,  inv_sqrt_hidden, eps,
  };

  if (hidden == 2304) {
    {
      constexpr int kThreads = 36, kVec = 64, kSlmStride = 40;
      constexpr uint32_t kSlmBytes = 3u * kSlmStride * sizeof(float);
      const size_t total_groups = static_cast<size_t>(batch_m) * static_cast<size_t>(n_streams);
      q.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(total_groups, kThreads), sycl::range<2>(1, kThreads)),
          [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int grp = static_cast<int>(item.get_group(0));
            const int tok = grp / p.n_streams;
            const int s = grp - tok * p.n_streams;
            const int lid = static_cast<int>(item.get_local_id(1));
            const int c = lid * kVec;
            const size_t tok_off = static_cast<size_t>(tok) * static_cast<size_t>(p.hidden);

            constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
            constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
            const sycl::half* xs =
                static_cast<const sycl::half*>(select3(s, p.x0, p.x1, p.x2)) + tok_off;
            const float* qp = select3(s, p.cp_q0, p.cp_q1, p.cp_q2);

            const esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qp + c, kLoadProps);
            const esimd::simd<float, kVec> sv = esimd::block_load<sycl::half, kVec>(
                static_cast<const sycl::half*>(p.saved) + tok_off + c, kLoadProps);
            const esimd::simd<float, kVec> pv = esimd::block_load<sycl::half, kVec>(
                static_cast<const sycl::half*>(p.prior_last) + tok_off + c, kLoadProps);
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
                                         p.inv_sqrt_hidden, w0, w1);
            const float inv_x = rsqrt_nr(
                reduce_slm_sum<kThreads>(2u * kSlmStride * sizeof(float)) * p.inv_hidden + p.eps);

            sycl::half* msg_s =
                static_cast<sycl::half*>(p.msg_scratch) + static_cast<size_t>(grp) * p.hidden;
            sycl::half* cat_s =
                static_cast<sycl::half*>(p.cat_scratch) + static_cast<size_t>(grp) * p.cat_dim;
            const esimd::simd<float, kVec> mv = w0 * sv + w1 * pv;
            esimd::block_store<sycl::half, kVec>(msg_s + c, esimd::simd<sycl::half, kVec>(mv),
                                                 kStoreProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + c, esimd::simd<sycl::half, kVec>(xv * inv_x), kStoreProps);
            const float inv_m = slm_rmsnorm_inv<kThreads>(
                lid, esimd::reduce<float>(mv * mv, std::plus<>{}), 0u, p.inv_hidden, p.eps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + p.hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          });
    }

    return (batch_m == 1) ? launch_controller_v2_tail_2304<false>(q, p, 1)
                          : launch_controller_v2_tail_2304<true>(q, p, batch_m);
  }

  constexpr int kThreads = 32, kVec = 32;

  {
    constexpr uint32_t kSlmBytes = 3u * kThreads * sizeof(float);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), kThreads),
                          sycl::range<2>(1, kThreads)),
        [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int s = static_cast<int>(item.get_group(0));
          const int lid = static_cast<int>(item.get_local_id(1));
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;
          const sycl::half* xs = static_cast<const sycl::half*>(select3(s, p.x0, p.x1, p.x2));
          const float* qp = select3(s, p.cp_q0, p.cp_q1, p.cp_q2);
          const sycl::half* saved_p = static_cast<const sycl::half*>(p.saved);
          const sycl::half* prior_p = static_cast<const sycl::half*>(p.prior_last);

          float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
          for (int chunk = lid; chunk < p.chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qp + c, kLoadProps);
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved_p + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_p + c, kLoadProps);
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
                                       p.inv_sqrt_hidden, w0, w1);
          const float inv_x = rsqrt_nr(
              reduce_slm_sum<kThreads>(2u * kThreads * sizeof(float)) * p.inv_hidden + p.eps);

          sycl::half* msg_s =
              static_cast<sycl::half*>(p.msg_scratch) + static_cast<size_t>(s) * p.hidden;
          sycl::half* cat_s =
              static_cast<sycl::half*>(p.cat_scratch) + static_cast<size_t>(s) * p.cat_dim;
          float msq = 0.0f;
          for (int chunk = lid; chunk < p.chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved_p + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_p + c, kLoadProps);
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kLoadProps);
            const esimd::simd<float, kVec> mv = w0 * sv + w1 * pv;
            msq += esimd::reduce<float>(mv * mv, std::plus<>{});
            esimd::block_store<sycl::half, kVec>(msg_s + c, esimd::simd<sycl::half, kVec>(mv),
                                                 kStoreProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + c, esimd::simd<sycl::half, kVec>(xv * inv_x), kStoreProps);
          }
          const float inv_m = slm_rmsnorm_inv<kThreads>(lid, msq, 0u, p.inv_hidden, p.eps);
          for (int chunk = lid; chunk < p.chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> mv =
                esimd::block_load<sycl::half, kVec>(msg_s + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + p.hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          }
        });
  }

  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(kRank)),
                        sycl::range<2>(1, 2)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int r = static_cast<int>(item.get_global_id(1));
        const sycl::half* cat_s =
            static_cast<const sycl::half*>(p.cat_scratch) + static_cast<size_t>(s) * p.cat_dim;
        const sycl::half* wd_row = static_cast<const sycl::half*>(p.w_down) +
                                   static_cast<size_t>(s * kRank + r) * p.cat_dim;
        esimd::block_store<float, 1>(
            p.d_scratch + s * kRank + r,
            esimd::simd<float, 1>(dot_f16_dual<kVec>(cat_s, wd_row, 0, p.cat_dim,
                                                     xedeek::esimd_lsc::kLoadCached32,
                                                     xedeek::esimd_lsc::kLoadStream32)));
      });

  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(chunks)),
                        sycl::range<2>(1, 1)),
      [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int c = static_cast<int>(item.get_group(1)) * kVec;
        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

        const sycl::half* xs = static_cast<const sycl::half*>(select3(s, p.x0, p.x1, p.x2));
        sycl::half* dst = static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2));
        const sycl::half* msg_s =
            static_cast<const sycl::half*>(p.msg_scratch) + static_cast<size_t>(s) * p.hidden;
        const sycl::half* wuf = static_cast<const sycl::half*>(p.w_up_forget) +
                                static_cast<size_t>(s * kRank) * p.hidden;
        const sycl::half* wug =
            static_cast<const sycl::half*>(p.w_up_gain) + static_cast<size_t>(s * kRank) * p.hidden;
        const esimd::simd<float, kRank> dv =
            esimd::block_load<float, kRank>(p.d_scratch + s * kRank, kActProps);

        esimd::simd<float, kVec> af = 0.0f, ag = 0.0f;
        controller_v2_up_accum<kVec, kRank, false>(wuf, wug, dv, 0, p.hidden, c, af, ag);
        controller_v2_store_tanh_blend<kVec>(xs + c, msg_s + c, dst + c, af, ag);
      });

  constexpr uint32_t kSlmSqBytes = kThreads * sizeof(float);
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), kThreads),
                                          sycl::range<2>(1, kThreads)),
                        [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kSlmSqBytes>();
                          const int s = static_cast<int>(item.get_group(0));
                          const int lid = static_cast<int>(item.get_local_id(1));
                          const float* nw = select3(s, p.norm0, p.norm1, p.norm2);
                          if (nw == nullptr) return;
                          sycl::half* dst =
                              static_cast<sycl::half*>(select3(s, p.out0, p.out1, p.out2));
                          controller_v2_rmsnorm_inplace<kThreads, kVec, false>(
                              dst, nw, lid, p.chunks, p.inv_hidden, p.eps);
                        });
}

}  // namespace xedeek::kernels
