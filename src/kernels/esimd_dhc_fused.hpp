#pragma once

// Kernel 5c: Fused 2-Kernel Dynamic HC-4 W4A16 & Q8_0 ESIMD pipeline.

#include "kernels/esimd_hc.hpp"

namespace xedeek {

// ---------------------------------------------------------------------------
// Kernel 5c: Fused 2-Kernel Dynamic HC-4 Pipeline (5 -> 2 launches, 0 spill)
// ---------------------------------------------------------------------------
namespace {

// Shared 4-way strided sum-of-squares helper for DHC4 Role-2 / Role-1 RMSNorm.
template <int kStep>
ESIMD_INLINE void dhc4_sum_sq_4way(const sycl::half* row, int ltid, int hidden,
                                   esimd::simd<float, 32>& ss_vec) {
  for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
    const esimd::simd<sycl::half, 32> h0 = esimd::block_load<sycl::half, 32>(row + c, kActProps);
    const esimd::simd<sycl::half, 32> h1 =
        esimd::block_load<sycl::half, 32>(row + c + kStep, kActProps);
    const esimd::simd<sycl::half, 32> h2 =
        esimd::block_load<sycl::half, 32>(row + c + 2 * kStep, kActProps);
    const esimd::simd<sycl::half, 32> h3 =
        esimd::block_load<sycl::half, 32>(row + c + 3 * kStep, kActProps);
    const esimd::simd<float, 32> x0 = h0;
    ss_vec += x0 * x0;
    const esimd::simd<float, 32> x1 = h1;
    ss_vec += x1 * x1;
    const esimd::simd<float, 32> x2 = h2;
    ss_vec += x2 * x2;
    const esimd::simd<float, 32> x3 = h3;
    ss_vec += x3 * x3;
  }
}

template <int STREAM_THREADS>
ESIMD_INLINE float dhc4_reduce_inv_rms(uint32_t slm_off, float inv_h, float eps) {
  esimd::simd<float, 16> all_ss = esimd::slm_block_load<float, 16>(slm_off);
  if constexpr (STREAM_THREADS < 16) {
    const esimd::simd<int32_t, 16> lane16(0, 1);
    all_ss.merge(0.0f, lane16 >= STREAM_THREADS);
  }
  return esimd::rsqrt(esimd::reduce<float>(all_ss, std::plus<>{}) * inv_h + eps);
}

template <int kLocal>
ESIMD_INLINE float dhc4_inject_post_from_slm(uint32_t slm_off) {
  return dhc4_inject_post_from_slm_w<64, kLocal>(slm_off);
}

ESIMD_INLINE esimd::simd<float, 32> dhc4_apply_prev_inject32(esimd::simd<float, 32> xv,
                                                             const sycl::half* prev_block_out,
                                                             const float* prev_h_post, int tok,
                                                             int s, size_t h_sz, size_t c_off,
                                                             bool has_prev) {
  if (!has_prev) return xv;
  const float hp = prev_h_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)];
  const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
      prev_block_out + static_cast<size_t>(tok) * h_sz + c_off, kActProps);
  return esimd::simd<float, 32>(esimd::simd<sycl::half, 32>(xv + hp * bv));
}

ESIMD_INLINE void dhc4_store_silu_quarter(sycl::half* dst, const esimd::simd<float, 16>& sum) {
  const esimd::simd<sycl::half, 16> sum_h(sum);
  const esimd::simd<float, 16> v = esimd::simd<float, 16>(sum_h) * 0.25f;
  esimd::block_store<sycl::half, 16>(dst, esimd::simd<sycl::half, 16>(v * esimd_sigmoid(v)),
                                     kStoreProps);
}

template <int kLocal>
ESIMD_INLINE void dhc4_down_slm_reduce_store(int lid, int active_m, int nt, int up_k_pad,
                                             uint32_t kRowBytes, uint32_t kThreadSlmBytes,
                                             sycl::half* out_mid_pad) {
  esimd::barrier();
  if (lid < active_m) {
    esimd::simd<float, 16> sum =
        esimd::slm_block_load<float, 16>(static_cast<uint32_t>(lid) * kRowBytes);
#pragma unroll
    for (int ks = 1; ks < kLocal; ++ks) {
      sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(ks) * kThreadSlmBytes +
                                              static_cast<uint32_t>(lid) * kRowBytes);
    }
    dhc4_store_silu_quarter(out_mid_pad + static_cast<size_t>(lid) * static_cast<size_t>(up_k_pad) +
                                static_cast<size_t>(nt * 16),
                            sum);
  }
}

template <int M_TILE>
ESIMD_INLINE void dhc4_dpas_scale_accum(const sycl::half* scale_ptr, esimd::simd<float, 64>& grp0,
                                        esimd::simd<float, 64>& grp1, esimd::simd<float, 64>& acc0,
                                        esimd::simd<float, 64>& acc1) {
  esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(scale_ptr, kActProps);
  const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
  const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    acc0.select<8, 1>(r * 8) += grp0.select<8, 1>(r * 8) * s0;
    acc1.select<8, 1>(r * 8) += grp1.select<8, 1>(r * 8) * s1;
  }
}

ESIMD_INLINE void dhc4_up_4stream_avg_store(uint32_t base, uint32_t kRowBytes, sycl::half* dst) {
  const esimd::simd<float, 16> mixed =
      (esimd::slm_block_load<float, 16>(base) + esimd::slm_block_load<float, 16>(base + kRowBytes) +
       esimd::slm_block_load<float, 16>(base + 2u * kRowBytes) +
       esimd::slm_block_load<float, 16>(base + 3u * kRowBytes)) *
      0.25f;
  esimd::block_store<sycl::half, 16>(dst, esimd::simd<sycl::half, 16>(mixed), kStoreProps);
}

template <int SPLIT_K>
ESIMD_INLINE void dhc4_up_splitk_reduce_mix(uint32_t slm_base, const sycl::half* hc_normed_row,
                                            size_t h_sz, sycl::half* out_dst) {
  constexpr uint32_t kRowBytes = 16u * sizeof(float);
  const esimd::simd<float, 16> nv0 = esimd::block_load<sycl::half, 16>(hc_normed_row, kActProps);
  const esimd::simd<float, 16> nv1 =
      esimd::block_load<sycl::half, 16>(hc_normed_row + h_sz, kActProps);
  const esimd::simd<float, 16> nv2 =
      esimd::block_load<sycl::half, 16>(hc_normed_row + 2u * h_sz, kActProps);
  const esimd::simd<float, 16> nv3 =
      esimd::block_load<sycl::half, 16>(hc_normed_row + 3u * h_sz, kActProps);
  esimd::simd<float, 16> g[4];
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    g[st] = esimd::slm_block_load<float, 16>(slm_base +
                                             static_cast<uint32_t>(st * SPLIT_K) * kRowBytes);
#pragma unroll
    for (int ks = 1; ks < SPLIT_K; ++ks) {
      g[st] += esimd::slm_block_load<float, 16>(
          slm_base + static_cast<uint32_t>(st * SPLIT_K + ks) * kRowBytes);
    }
  }
  const esimd::simd<float, 16> mixed = (esimd_sigmoid(g[0]) * nv0 + esimd_sigmoid(g[1]) * nv1 +
                                        esimd_sigmoid(g[2]) * nv2 + esimd_sigmoid(g[3]) * nv3) *
                                       0.25f;
  esimd::block_store<sycl::half, 16>(out_dst, esimd::simd<sycl::half, 16>(mixed), kStoreProps);
}

template <int M_TILE, int STREAM_THREADS, bool IS_Q8, int kSlmM = M_TILE>
SYCL_ESIMD_FUNCTION inline void dhc4_fused_norm_down_silu_body(
    sycl::nd_item<1> item, int hidden, int num_down_tiles, int up_k_pad, int lowrank,
    sycl::half* out_mid_pad, const sycl::half* x_hc, const float* hc_norm_w, sycl::half* out_normed,
    bool has_prev, const float* prev_h_post, const sycl::half* prev_block_out, bool write_prev,
    bool do_inject, sycl::half* x_hc_injected_out, float inv_h, float eps, int hc_h,
    const sycl::half* inject_w_f16, float* out_post, int num_k_groups, const uint32_t* down_w,
    const sycl::half* down_s, int m_in) {
  static_assert(M_TILE == 1 || M_TILE == 2 || M_TILE == 4 || M_TILE == 8,
                "M_TILE must be 1, 2, 4, or 8");
  static_assert(STREAM_THREADS == 8 || STREAM_THREADS == 10, "STREAM_THREADS must be 8 or 10");
  const int active_m = (M_TILE == 1) ? 1 : m_in;
  constexpr int kLocal = 4 * STREAM_THREADS;  // 32 or 40 threads/WG
  static_assert(Q8G128Spec::kTileN == W4A16G128Spec::kTileN, "W4 and Q8 must share kTileN");
  static_assert(Q8G128Spec::kGroupSize == W4A16G128Spec::kGroupSize,
                "W4 and Q8 must share kGroupSize");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr size_t kGroupU32 =
      IS_Q8 ? static_cast<size_t>(Q8G128Spec::kSubsPerGroup * Q8G128Spec::kTileN) : 256u;

  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSplitSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kRmsRedOff = kSplitSlmBytes;      // 8 * 4 * 16 * 4 = 2048 B
  constexpr uint32_t kInvRmsOff = kRmsRedOff + 2048u;  // 128 B
  constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kLocal * kSlmM) * kRowBytes + 2048u + 128u;

  if constexpr (M_TILE == kSlmM) esimd::slm_init<kTotalSlm>();
  const int wg = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));

  constexpr auto kScaleProps = kActProps;
  constexpr auto kInjWeightProps = xedeek::esimd_quant::kScaleProps;
  constexpr int kStep = STREAM_THREADS * 32;
  const size_t h_sz = static_cast<size_t>(hidden);

  if (wg >= num_down_tiles) {
    const int role2_idx = wg - num_down_tiles;
    const int tok = (M_TILE == 1) ? 0 : role2_idx;
    if (up_k_pad > lowrank && role2_idx < active_m) {
      const int pad_tiles = (up_k_pad - lowrank) / kTileN;
      const esimd::simd<sycl::half, kTileN> z16 = sycl::half(0.0f);
      for (int pt = lid; pt < pad_tiles; pt += kLocal) {
        esimd::block_store<sycl::half, kTileN>(
            out_mid_pad + static_cast<size_t>(tok) * static_cast<size_t>(up_k_pad) +
                static_cast<size_t>(lowrank + pt * kTileN),
            z16, kStoreProps);
      }
    }

    const int s = lid / STREAM_THREADS;
    const int ltid = lid % STREAM_THREADS;
    const size_t w_base = static_cast<size_t>(s) * h_sz;
    const size_t x_base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)) * h_sz;
    const sycl::half* x_row = x_hc + x_base;
    const float* w_row = hc_norm_w + w_base;
    sycl::half* y_row = out_normed + x_base;

    // One token per normalization group keeps the batched RMS reduction in decode order.
    if (M_TILE > 1 || has_prev || hidden != STREAM_THREADS * 256) {
      esimd::simd<float, 32> ss_vec = 0.0f;
      if (!has_prev && (hidden % (STREAM_THREADS * 128)) == 0) {
        dhc4_sum_sq_4way<kStep>(x_row, ltid, hidden, ss_vec);
      } else {
        for (int c = ltid * 32; c < hidden; c += kStep) {
          esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(x_row + c, kActProps);
          if (has_prev) {
            const float hp = prev_h_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(s)];
            const esimd::simd<float, 32> bv = esimd::block_load<sycl::half, 32>(
                prev_block_out + static_cast<size_t>(tok) * h_sz + static_cast<size_t>(c),
                kActProps);
            const esimd::simd<sycl::half, 32> x_inj_h(xv + hp * bv);
            if (write_prev && (M_TILE > 1 || !do_inject || s == role2_idx)) {
              esimd::block_store<sycl::half, 32>(
                  x_hc_injected_out + x_base + static_cast<size_t>(c), x_inj_h, kStoreProps);
            }
            xv = esimd::simd<float, 32>(x_inj_h);
          }
          ss_vec += xv * xv;
        }
      }
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss_vec, std::plus<>{}));
      esimd::barrier();
      const float inv_rms =
          dhc4_reduce_inv_rms<STREAM_THREADS>(static_cast<uint32_t>(s * 64), inv_h, eps);

      esimd::simd<float, 32> d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      const size_t hc_h_sz = static_cast<size_t>(hc_h);
      for (int c = ltid * 32; c < hidden; c += kStep) {
        const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
            esimd::block_load<sycl::half, 32>(x_row + c, kActProps), prev_block_out, prev_h_post,
            tok, s, h_sz, static_cast<size_t>(c), has_prev);
        const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(w_row + c, kActProps);
        const esimd::simd<sycl::half, 32> yh(xv * inv_rms * wv);
        if (M_TILE > 1 || !do_inject || s == role2_idx) {
          esimd::block_store<sycl::half, 32>(y_row + c, yh, kStoreProps);
        }
        if (do_inject) {
          const esimd::simd<float, 32> yf(yh);
          const size_t c_full = w_base + static_cast<size_t>(c);
          if constexpr (M_TILE == 1) {
            d0 += yf * esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                           inject_w_f16 + static_cast<size_t>(role2_idx) * hc_h_sz + c_full,
                           kInjWeightProps));
          } else {
            dhc4_accum_inject_dots4(yf, inject_w_f16, hc_h_sz, c_full, kInjWeightProps, d0, d1, d2,
                                    d3);
          }
        }
      }

      if (do_inject) {
        if constexpr (M_TILE == 1) {
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(lid * 4),
                                         esimd::reduce<float>(d0, std::plus<>{}));
          esimd::barrier();
          if (lid == 0) {
            out_post[static_cast<size_t>(role2_idx)] = dhc4_inject_post_from_slm<kLocal>(256u);
          }
        } else {
          constexpr uint32_t kInjStride = 64u;
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((0u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d0, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((1u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d1, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((2u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d2, std::plus<>{}));
          esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>((3u * kInjStride + lid) * 4u),
                                         esimd::reduce<float>(d3, std::plus<>{}));
          esimd::barrier();
          if (lid < 4) {
            out_post[static_cast<size_t>(tok) * 4u + static_cast<size_t>(lid)] =
                dhc4_inject_post_from_slm<kLocal>(256u + static_cast<uint32_t>(lid * 256));
          }
        }
      }
    } else {
      esimd::simd<float, 32> ss_vec = 0.0f;
      dhc4_sum_sq_4way<kStep>(x_row, ltid, hidden, ss_vec);
      esimd::slm_scalar_store<float>(static_cast<uint32_t>((s * 16 + ltid) * 4),
                                     esimd::reduce<float>(ss_vec, std::plus<>{}));
      esimd::barrier();
      const float inv_rms =
          dhc4_reduce_inv_rms<STREAM_THREADS>(static_cast<uint32_t>(s * 64), inv_h, eps);

      esimd::simd<float, 32> d0 = 0.0f;
      const sycl::half* iw_row =
          inject_w_f16 + static_cast<size_t>(role2_idx) * static_cast<size_t>(hc_h) + w_base;
      for (int c = ltid * 32; c < hidden; c += 4 * kStep) {
        esimd::simd<float, 32> xv[4], wv[4];
        esimd::simd<sycl::half, 32> yh[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
          xv[k] = esimd::block_load<sycl::half, 32>(x_row + c + k * kStep, kActProps);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          wv[k] = esimd::block_load<float, 32>(w_row + c + k * kStep, kActProps);
#pragma unroll
        for (int k = 0; k < 4; ++k) yh[k] = esimd::simd<sycl::half, 32>(xv[k] * inv_rms * wv[k]);
        if (!do_inject || s == role2_idx) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            esimd::block_store<sycl::half, 32>(y_row + c + k * kStep, yh[k], kStoreProps);
          }
        }
        if (do_inject) {
          esimd::simd<sycl::half, 32> iw[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            iw[k] = esimd::block_load<sycl::half, 32>(iw_row + c + k * kStep, kInjWeightProps);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            d0 += esimd::simd<float, 32>(yh[k]) * esimd::simd<float, 32>(iw[k]);
          }
        }
      }
      if (do_inject) {
        esimd::slm_scalar_store<float>(256u + static_cast<uint32_t>(lid * 4),
                                       esimd::reduce<float>(d0, std::plus<>{}));
        esimd::barrier();
        if (lid == 0) {
          out_post[static_cast<size_t>(role2_idx)] = dhc4_inject_post_from_slm<kLocal>(256u);
        }
      }
    }
    return;
  }

  // Role 1: wg in [0 .. num_down_tiles - 1] -> Split-K W4A16/Q8 down + SiLU(0.25*x).
  const int s_grp = lid / STREAM_THREADS;
  const int s_lane = lid % STREAM_THREADS;
  const bool fast_stream_aligned =
      (STREAM_THREADS == 10) || ((hidden % (STREAM_THREADS * 128)) == 0);
  float inv_r[M_TILE];
  esimd::simd<float, 32> inv_all = 0.0f;
  {
    esimd::simd<float, 32> ss_acc[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) ss_acc[r] = 0.0f;

    if (fast_stream_aligned) {
      if (!has_prev) {
        if constexpr (STREAM_THREADS == 10) {
          for (int c = s_lane * 128; c < hidden; c += STREAM_THREADS * 128) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const int rr = (r < active_m) ? r : 0;
              const size_t off =
                  (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                  static_cast<size_t>(c);
              esimd::simd<sycl::half, 128> xh =
                  esimd::block_load<sycl::half, 128>(x_hc + off, kActProps);
              const esimd::simd<float, 32> x0 = xh.select<32, 1>(0);
              const esimd::simd<float, 32> x1 = xh.select<32, 1>(32);
              const esimd::simd<float, 32> x2 = xh.select<32, 1>(64);
              const esimd::simd<float, 32> x3 = xh.select<32, 1>(96);
              ss_acc[r] += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            }
          }
        } else if (M_TILE <= 4 && hidden == STREAM_THREADS * 256) {
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            const size_t base = (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                                static_cast<size_t>(s_lane * 256);
            esimd::simd<sycl::half, 64> h0 =
                esimd::block_load<sycl::half, 64>(x_hc + base + 0, kActProps);
            esimd::simd<sycl::half, 64> h1 =
                esimd::block_load<sycl::half, 64>(x_hc + base + 64, kActProps);
            esimd::simd<sycl::half, 64> h2 =
                esimd::block_load<sycl::half, 64>(x_hc + base + 128, kActProps);
            esimd::simd<sycl::half, 64> h3 =
                esimd::block_load<sycl::half, 64>(x_hc + base + 192, kActProps);
            const esimd::simd<float, 32> x0a = h0.select<32, 1>(0), x0b = h0.select<32, 1>(32);
            const esimd::simd<float, 32> x1a = h1.select<32, 1>(0), x1b = h1.select<32, 1>(32);
            const esimd::simd<float, 32> x2a = h2.select<32, 1>(0), x2b = h2.select<32, 1>(32);
            const esimd::simd<float, 32> x3a = h3.select<32, 1>(0), x3b = h3.select<32, 1>(32);
            ss_acc[r] += x0a * x0a + x0b * x0b + x1a * x1a + x1b * x1b + x2a * x2a + x2b * x2b +
                         x3a * x3a + x3b * x3b;
          }
        } else {
          for (int c = s_lane * 32; c < hidden; c += 4 * kStep) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const int rr = (r < active_m) ? r : 0;
              const size_t off =
                  (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                  static_cast<size_t>(c);
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const esimd::simd<float, 32> xk =
                    esimd::block_load<sycl::half, 32>(x_hc + off + k * kStep, kActProps);
                ss_acc[r] += xk * xk;
              }
            }
          }
        }
      } else {
        for (int c = s_lane * 32; c < hidden; c += kStep) {
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            const size_t off = (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                               static_cast<size_t>(c);
            const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
                esimd::block_load<sycl::half, 32>(x_hc + off, kActProps), prev_block_out,
                prev_h_post, rr, s_grp, h_sz, static_cast<size_t>(c), true);
            ss_acc[r] += xv * xv;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::slm_scalar_store<float>(
            kRmsRedOff + static_cast<uint32_t>(((r * 4 + s_grp) * 16 + s_lane) * 4),
            esimd::reduce<float>(ss_acc[r], std::plus<>{}));
      }
      esimd::barrier();
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        inv_r[r] = dhc4_reduce_inv_rms<STREAM_THREADS>(
            kRmsRedOff + static_cast<uint32_t>((r * 4 + s_grp) * 64), inv_h, eps);
      }
    } else {
      for (int c = s_lane * 32; c < hidden; c += kStep) {
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          const int rr = (r < active_m) ? r : 0;
          const size_t off = (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_grp)) * h_sz +
                             static_cast<size_t>(c);
          const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
              esimd::block_load<sycl::half, 32>(x_hc + off, kActProps), prev_block_out, prev_h_post,
              rr, s_grp, h_sz, static_cast<size_t>(c), has_prev);
          ss_acc[r] += xv * xv;
        }
      }
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::slm_scalar_store<float>(kRmsRedOff + static_cast<uint32_t>((r * kLocal + lid) * 4),
                                       esimd::reduce<float>(ss_acc[r], std::plus<>{}));
      }
      esimd::barrier();
      for (int idx = lid; idx < M_TILE * 4; idx += kLocal) {
        const esimd::simd<float, 8> p8 =
            esimd::slm_block_load<float, 8>(kRmsRedOff + static_cast<uint32_t>(idx * 8 * 4));
        esimd::slm_scalar_store<float>(
            kInvRmsOff + static_cast<uint32_t>(idx * 4),
            esimd::rsqrt(esimd::reduce<float>(p8, std::plus<>{}) * inv_h + eps));
      }
      esimd::barrier();
      inv_all = esimd::slm_block_load<float, 32>(kInvRmsOff);
    }
  }

  const int nt = wg;
  const int kg_begin = (lid * num_k_groups) / kLocal;
  const int kg_end = ((lid + 1) * num_k_groups) / kLocal;
  const size_t tile_w_base =
      static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kGroupU32;
  const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;

  if constexpr (M_TILE <= 4) {
    esimd::simd<float, kTileN> total_acc[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) total_acc[r] = 0.0f;

    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = down_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          down_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      esimd::simd<float, kTileN> g0[M_TILE], g1[M_TILE];
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        g0[r] = 0.0f;
        g1[r] = 0.0f;
      }

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int k_off = kg * kGroup + chunk * 32;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const size_t h_off = static_cast<size_t>(h_cur);
          const esimd::simd<float, 32> nw = esimd::block_load<float, 32>(
              hc_norm_w + static_cast<size_t>(s_cur) * h_sz + h_off, kActProps);
          esimd::simd<float, 32> xf[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            const float inv =
                fast_stream_aligned ? inv_r[r] : static_cast<float>(inv_all[r * 4 + s_cur]);
            const size_t x_off =
                (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_cur)) * h_sz + h_off;
            const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
                esimd::block_load<sycl::half, 32>(x_hc + x_off, kActProps), prev_block_out,
                prev_h_post, rr, s_cur, h_sz, h_off, has_prev);
            xf[r] = esimd::simd<sycl::half, 32>(xv * inv * nw);
          }
          {
            esimd::simd<uint32_t, 64> w64_0 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
            q8_accum_m<M_TILE>(w64_0, xf, 0, g0, g1);
          }
          {
            esimd::simd<uint32_t, 64> w64_1 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
            q8_accum_m<M_TILE>(w64_1, xf, 16, g0, g1);
          }
        }
      } else if constexpr (M_TILE <= 2) {
        for (int half_g = 0; half_g < 2; ++half_g) {
          const int k_off = kg * kGroup + half_g * 64;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const size_t h_off = static_cast<size_t>(h_cur);

          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          esimd::simd<float, 64> nw64 = esimd::block_load<float, 64>(
              hc_norm_w + static_cast<size_t>(s_cur) * h_sz + h_off, kActProps);
          esimd::simd<sycl::half, 64> xh64[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            xh64[r] = esimd::block_load<sycl::half, 64>(
                x_hc + (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_cur)) * h_sz + h_off,
                kActProps);
          }

          auto step_m12 = [&](esimd::simd<uint32_t, 64>& w64, int c_sub) SYCL_ESIMD_FUNCTION {
            const esimd::simd<float, 32> nw = nw64.select<32, 1>(c_sub);
            esimd::simd<float, 32> xf[M_TILE];
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              const int rr = (r < active_m) ? r : 0;
              const float inv =
                  fast_stream_aligned ? inv_r[r] : static_cast<float>(inv_all[r * 4 + s_cur]);
              const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
                  esimd::simd<float, 32>(xh64[r].template select<32, 1>(c_sub)), prev_block_out,
                  prev_h_post, rr, s_cur, h_sz, static_cast<size_t>(h_cur + c_sub), has_prev);
              xf[r] = esimd::simd<sycl::half, 32>(xv * inv * nw);
            }
            w4_accum_m<M_TILE>(w64, xf, g0, g1);
          };
          step_m12(w64_0, 0);
          step_m12(w64_1, 32);
        }
      } else {
        for (int chunk = 0; chunk < 4; ++chunk) {
          const int k_off = kg * kGroup + chunk * 32;
          const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
          const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
          const size_t h_off = static_cast<size_t>(h_cur);
          const esimd::simd<float, 32> nw = esimd::block_load<float, 32>(
              hc_norm_w + static_cast<size_t>(s_cur) * h_sz + h_off, kActProps);
          esimd::simd<sycl::half, 32> xh[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            const float inv =
                fast_stream_aligned ? inv_r[r] : static_cast<float>(inv_all[r * 4 + s_cur]);
            const size_t x_off =
                (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_cur)) * h_sz + h_off;
            const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
                esimd::block_load<sycl::half, 32>(x_hc + x_off, kActProps), prev_block_out,
                prev_h_post, rr, s_cur, h_sz, h_off, has_prev);
            xh[r] = esimd::simd<sycl::half, 32>(xv * inv * nw);
          }
          esimd::simd<uint32_t, 64> w64 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          w4_accum_m<M_TILE>(w64, xh, g0, g1);
        }
      }
      const esimd::simd<float, kTileN> sf_f(sf_h);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) total_acc[r] += (g0[r] + g1[r]) * sf_f;
    }

    const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::slm_block_store<float, kTileN>(my_base + static_cast<uint32_t>(r) * kRowBytes,
                                            total_acc[r]);
    }
    dhc4_down_slm_reduce_store<kLocal>(lid, active_m, nt, up_k_pad, kRowBytes, kThreadSlmBytes,
                                       out_mid_pad);
  } else {
    esimd::simd<float, 64> acc0 = 0.0f, acc1 = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      esimd::simd<float, 64> grp0 = 0.0f, grp1 = 0.0f;
      const uint32_t* w_ptr = down_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      for (int chunk = 0; chunk < 4; ++chunk) {
        const int k_off = kg * kGroup + chunk * 32;
        const int s_cur = fast_stream_aligned ? s_grp : (k_off / hidden);
        const int h_cur = fast_stream_aligned ? (k_off - s_grp * hidden) : (k_off % hidden);
        const size_t h_off = static_cast<size_t>(h_cur);
        const esimd::simd<float, 32> nw = esimd::block_load<float, 32>(
            hc_norm_w + static_cast<size_t>(s_cur) * h_sz + h_off, kActProps);

        esimd::simd<sycl::half, 128> A0, A1;
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          const int rr = (r < active_m) ? r : 0;
          const float inv =
              fast_stream_aligned ? inv_r[r] : static_cast<float>(inv_all[r * 4 + s_cur]);
          const size_t x_off =
              (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s_cur)) * h_sz + h_off;
          const esimd::simd<float, 32> xv = dhc4_apply_prev_inject32(
              esimd::block_load<sycl::half, 32>(x_hc + x_off, kActProps), prev_block_out,
              prev_h_post, rr, s_cur, h_sz, h_off, has_prev);
          esimd::simd<sycl::half, 32> yh(xv * inv * nw);
          A0.select<16, 1>(r * 16) = yh.select<16, 1>(0);
          A1.select<16, 1>(r * 16) = yh.select<16, 1>(16);
        }
        dpas_q8_or_w4_k32<IS_Q8>(w_ptr, chunk, A0, A1, grp0, grp1);
      }

      dhc4_dpas_scale_accum<M_TILE>(down_s + tile_s_base + static_cast<size_t>(kg) * kTileN, grp0,
                                    grp1, acc0, acc1);
    }

    const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::simd<float, 16> out_f;
      out_f.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
      out_f.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
      esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes, out_f);
    }
    dhc4_down_slm_reduce_store<kLocal>(lid, active_m, nt, up_k_pad, kRowBytes, kThreadSlmBytes,
                                       out_mid_pad);
  }
}

#define XEDEEK_DHC4_LAUNCH_DOWN(FN_NAME, SPEC, IS_Q8)                                              \
  template <int M_TILE, int STREAM_THREADS>                                                        \
  sycl::event FN_NAME(sycl::queue& q, const sycl::half* x_hc, const float* hc_norm_w,              \
                      const sycl::half* inject_w_f16, const uint32_t* down_w,                      \
                      const sycl::half* down_s, sycl::half* out_normed, sycl::half* out_mid_pad,   \
                      float* out_post, int hidden, int lowrank, int up_k_pad, float eps,           \
                      const sycl::half* prev_block_out, const float* prev_h_post,                  \
                      sycl::half* x_hc_injected_out, int m) {                                      \
    constexpr int kLocal = 4 * STREAM_THREADS;                                                     \
    const int hc_h = 4 * hidden;                                                                   \
    const int num_down_tiles = lowrank / SPEC::kTileN;                                             \
    const int num_k_groups = hc_h / SPEC::kGroupSize;                                              \
    const bool do_inject = (inject_w_f16 != nullptr && out_post != nullptr);                       \
    const bool has_prev = (prev_block_out != nullptr && prev_h_post != nullptr);                   \
    const bool write_prev = (has_prev && x_hc_injected_out != nullptr);                            \
    const int role2_wgs = (M_TILE == 1 && do_inject) ? 4 : m;                                      \
    const int total_wgs = num_down_tiles + role2_wgs;                                              \
    const float inv_h = 1.0f / static_cast<float>(hidden);                                         \
    const ::xedeek::Dhc4NormDownSiluParams p{                                                      \
        x_hc,                                                                                      \
        hc_norm_w,                                                                                 \
        inject_w_f16,                                                                              \
        down_w,                                                                                    \
        down_s,                                                                                    \
        out_normed,                                                                                \
        out_mid_pad,                                                                               \
        out_post,                                                                                  \
        prev_block_out,                                                                            \
        prev_h_post,                                                                               \
        x_hc_injected_out,                                                                         \
        hidden,                                                                                    \
        num_down_tiles,                                                                            \
        up_k_pad,                                                                                  \
        lowrank,                                                                                   \
        hc_h,                                                                                      \
        num_k_groups,                                                                              \
        has_prev ? 1u : 0u,                                                                        \
        write_prev ? 1u : 0u,                                                                      \
        do_inject ? 1u : 0u,                                                                       \
        inv_h,                                                                                     \
        eps,                                                                                       \
        m,                                                                                         \
    };                                                                                             \
    return q.parallel_for(                                                                         \
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),                 \
                          sycl::range<1>(kLocal)),                                                 \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          if constexpr (M_TILE == 4) {                                                             \
            constexpr uint32_t kMaxSlm =                                                           \
                static_cast<uint32_t>(4 * STREAM_THREADS * 4 * 16) * sizeof(float) + 2176u;        \
            esimd::slm_init<kMaxSlm>();                                                            \
            if (p.m <= 2) {                                                                        \
              dhc4_fused_norm_down_silu_body<2, STREAM_THREADS, IS_Q8, 4>(                         \
                  item, p.hidden, p.num_down_tiles, p.up_k_pad, p.lowrank,                         \
                  static_cast<sycl::half*>(p.out_mid_pad), static_cast<const sycl::half*>(p.x_hc), \
                  p.hc_norm_w, static_cast<sycl::half*>(p.out_normed), p.has_prev != 0u,           \
                  p.prev_h_post, static_cast<const sycl::half*>(p.prev_block_out),                 \
                  p.write_prev != 0u, p.do_inject != 0u,                                           \
                  static_cast<sycl::half*>(p.x_hc_injected_out), p.inv_h, p.eps, p.hc_h,           \
                  static_cast<const sycl::half*>(p.inject_w_f16), p.out_post, p.num_k_groups,      \
                  p.down_w, static_cast<const sycl::half*>(p.down_s), p.m);                        \
              return;                                                                              \
            }                                                                                      \
            dhc4_fused_norm_down_silu_body<4, STREAM_THREADS, IS_Q8, 8>(                           \
                item, p.hidden, p.num_down_tiles, p.up_k_pad, p.lowrank,                           \
                static_cast<sycl::half*>(p.out_mid_pad), static_cast<const sycl::half*>(p.x_hc),   \
                p.hc_norm_w, static_cast<sycl::half*>(p.out_normed), p.has_prev != 0u,             \
                p.prev_h_post, static_cast<const sycl::half*>(p.prev_block_out),                   \
                p.write_prev != 0u, p.do_inject != 0u,                                             \
                static_cast<sycl::half*>(p.x_hc_injected_out), p.inv_h, p.eps, p.hc_h,             \
                static_cast<const sycl::half*>(p.inject_w_f16), p.out_post, p.num_k_groups,        \
                p.down_w, static_cast<const sycl::half*>(p.down_s), p.m);                          \
          } else {                                                                                 \
            dhc4_fused_norm_down_silu_body<M_TILE, STREAM_THREADS, IS_Q8>(                         \
                item, p.hidden, p.num_down_tiles, p.up_k_pad, p.lowrank,                           \
                static_cast<sycl::half*>(p.out_mid_pad), static_cast<const sycl::half*>(p.x_hc),   \
                p.hc_norm_w, static_cast<sycl::half*>(p.out_normed), p.has_prev != 0u,             \
                p.prev_h_post, static_cast<const sycl::half*>(p.prev_block_out),                   \
                p.write_prev != 0u, p.do_inject != 0u,                                             \
                static_cast<sycl::half*>(p.x_hc_injected_out), p.inv_h, p.eps, p.hc_h,             \
                static_cast<const sycl::half*>(p.inject_w_f16), p.out_post, p.num_k_groups,        \
                p.down_w, static_cast<const sycl::half*>(p.down_s), p.m);                          \
          }                                                                                        \
        });                                                                                        \
  }

XEDEEK_DHC4_LAUNCH_DOWN(launch_dhc4_fused_norm_down_silu_rows, W4A16G128Spec, false)
XEDEEK_DHC4_LAUNCH_DOWN(launch_dhc4_q8_fused_norm_down_silu_rows, Q8G128Spec, true)
#undef XEDEEK_DHC4_LAUNCH_DOWN

template <int M_TILE, int SPLIT_K, bool IS_Q8, int kSlmM = M_TILE>
SYCL_ESIMD_FUNCTION inline void dhc4_fused_up_gated_mix_body(
    sycl::nd_item<1> item, int num_h_tiles, int num_k_groups, int hidden, const sycl::half* mid_pad,
    const uint32_t* up_w, [[maybe_unused]] int up_k_pad, const sycl::half* up_s,
    const sycl::half* hc_normed, sycl::half* out_mixed, int m_in) {
  static_assert(M_TILE == 1 || M_TILE == 2 || M_TILE == 4 || M_TILE == 8,
                "M_TILE must be 1, 2, 4, or 8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 3, "SPLIT_K must be 1, 2, or 3");
  const int active_m = (M_TILE == 1) ? 1 : m_in;
  static_assert(Q8G128Spec::kTileN == W4A16G128Spec::kTileN, "W4 and Q8 must share kTileN");
  static_assert(Q8G128Spec::kGroupSize == W4A16G128Spec::kGroupSize,
                "W4 and Q8 must share kGroupSize");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr size_t kGroupU32 =
      IS_Q8 ? static_cast<size_t>(Q8G128Spec::kSubsPerGroup * Q8G128Spec::kTileN) : 256u;
  constexpr int kWgHTiles = (SPLIT_K == 1 || (M_TILE == 1 && SPLIT_K == 2)) ? 2 : 1;
  constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSlmM * kLocal) * kRowBytes;

  if constexpr (M_TILE == kSlmM) esimd::slm_init<kSlmBytes>();
  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_ht = (kWgHTiles == 2) ? (lid / (4 * SPLIT_K)) : 0;
  const int rem = (kWgHTiles == 2) ? (lid % (4 * SPLIT_K)) : lid;
  const int s = (SPLIT_K > 1) ? (rem / SPLIT_K) : rem;
  const int ks = (SPLIT_K > 1) ? (rem % SPLIT_K) : 0;
  const int ht = wg_id * kWgHTiles + local_ht;
  const int nt = s * num_h_tiles + ht;

  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
  constexpr auto kScaleProps = kActProps;

  const int kg_begin = (SPLIT_K > 1) ? ((ks * num_k_groups) / SPLIT_K) : 0;
  const int kg_end = (SPLIT_K > 1) ? (((ks + 1) * num_k_groups) / SPLIT_K) : num_k_groups;
  const size_t tile_w_base =
      static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kGroupU32;
  const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(num_k_groups) * kTileN;
  const size_t h_sz = static_cast<size_t>(hidden);

  if constexpr (M_TILE <= 4) {
    esimd::simd<float, kTileN> total_acc[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) total_acc[r] = 0.0f;

    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = up_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
          up_s + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      esimd::simd<float, kTileN> g0[M_TILE], g1[M_TILE];
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        g0[r] = 0.0f;
        g1[r] = 0.0f;
      }

      if constexpr (IS_Q8) {
        for (int chunk = 0; chunk < 4; ++chunk) {
          esimd::simd<float, 32> xf[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            xf[r] = esimd::block_load<sycl::half, 32>(
                mid_pad + static_cast<size_t>(rr) * static_cast<size_t>(up_k_pad) +
                    static_cast<size_t>(kg * kGroup + chunk * 32),
                kActProps);
          }
          {
            esimd::simd<uint32_t, 64> w64_0 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 0, kWeightProps);
            q8_accum_m<M_TILE>(w64_0, xf, 0, g0, g1);
          }
          {
            esimd::simd<uint32_t, 64> w64_1 =
                esimd::block_load<uint32_t, 64>(w_ptr + chunk * 128 + 64, kWeightProps);
            q8_accum_m<M_TILE>(w64_1, xf, 16, g0, g1);
          }
        }
      } else if constexpr (M_TILE == 1) {
        for (int half_g = 0; half_g < 2; ++half_g) {
          esimd::simd<uint32_t, 64> w64_0 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 0, kWeightProps);
          esimd::simd<uint32_t, 64> w64_1 =
              esimd::block_load<uint32_t, 64>(w_ptr + half_g * 128 + 64, kWeightProps);
          esimd::simd<sycl::half, 64> xh[1];
          esimd::simd<float, 32> xf0[1], xf1[1];
          xh[0] = esimd::block_load<sycl::half, 64>(
              mid_pad + static_cast<size_t>(kg * kGroup + half_g * 64), kActProps);
          xf0[0] = xh[0].select<32, 1>(0);
          xf1[0] = xh[0].select<32, 1>(32);
          w4_accum_m<1>(w64_0, xf0, g0, g1);
          w4_accum_m<1>(w64_1, xf1, g0, g1);
        }
      } else {
        for (int chunk = 0; chunk < 4; ++chunk) {
          esimd::simd<uint32_t, 64> w64 =
              esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
          esimd::simd<sycl::half, 32> xh[M_TILE];
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            const int rr = (r < active_m) ? r : 0;
            xh[r] = esimd::block_load<sycl::half, 32>(
                mid_pad + static_cast<size_t>(rr) * static_cast<size_t>(up_k_pad) +
                    static_cast<size_t>(kg * kGroup + chunk * 32),
                kActProps);
          }
          w4_accum_m<M_TILE>(w64, xh, g0, g1);
        }
      }
      const esimd::simd<float, kTileN> sf_f(sf_h);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) total_acc[r] += (g0[r] + g1[r]) * sf_f;
    }

    if constexpr (SPLIT_K > 1) {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(r * kLocal + lid) * kRowBytes,
                                              total_acc[r]);
      }
      esimd::barrier();
      if constexpr (M_TILE == 1) {
        if (lid < kWgHTiles) {
          const size_t r_hc = static_cast<size_t>((wg_id * kWgHTiles + lid) * kTileN);
          const uint32_t slm_base =
              (SPLIT_K == 3) ? 0u : (static_cast<uint32_t>(lid * 8) * kRowBytes);
          dhc4_up_splitk_reduce_mix<SPLIT_K>(slm_base, hc_normed + r_hc, h_sz, out_mixed + r_hc);
        }
      } else {
        if (lid < active_m) {
          const size_t r_hc =
              static_cast<size_t>(lid) * 4u * h_sz + static_cast<size_t>(ht * kTileN);
          dhc4_up_splitk_reduce_mix<SPLIT_K>(
              static_cast<uint32_t>(lid * kLocal) * kRowBytes, hc_normed + r_hc, h_sz,
              out_mixed + static_cast<size_t>(lid) * h_sz + static_cast<size_t>(ht * kTileN));
        }
      }
    } else {
      const size_t c_off = static_cast<size_t>(ht * kTileN);
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        const int rr = (r < active_m) ? r : 0;
        const esimd::simd<float, kTileN> nv = esimd::block_load<sycl::half, kTileN>(
            hc_normed + (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s)) * h_sz + c_off,
            kActProps);
        esimd::slm_block_store<float, kTileN>(
            static_cast<uint32_t>(r * kLocal + local_ht * 4 + s) * kRowBytes,
            esimd_sigmoid(total_acc[r]) * nv);
      }
      esimd::barrier();
      if (s < active_m) {
        dhc4_up_4stream_avg_store(static_cast<uint32_t>(s * kLocal + local_ht * 4) * kRowBytes,
                                  kRowBytes, out_mixed + static_cast<size_t>(s) * h_sz + c_off);
      }
    }
  } else {
    esimd::simd<float, 64> acc0 = 0.0f, acc1 = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      esimd::simd<float, 64> grp0 = 0.0f, grp1 = 0.0f;
      const uint32_t* w_ptr = up_w + tile_w_base + static_cast<size_t>(kg) * kGroupU32;
      for (int chunk = 0; chunk < 4; ++chunk) {
        const size_t k_off = static_cast<size_t>(kg * kGroup + chunk * 32);
        esimd::simd<sycl::half, 128> A0, A1;
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          const int rr = (r < active_m) ? r : 0;
          esimd::simd<sycl::half, 32> xr = esimd::block_load<sycl::half, 32>(
              mid_pad + static_cast<size_t>(rr) * static_cast<size_t>(up_k_pad) + k_off, kActProps);
          A0.select<16, 1>(r * 16) = xr.select<16, 1>(0);
          A1.select<16, 1>(r * 16) = xr.select<16, 1>(16);
        }
        dpas_q8_or_w4_k32<IS_Q8>(w_ptr, chunk, A0, A1, grp0, grp1);
      }

      dhc4_dpas_scale_accum<M_TILE>(up_s + tile_s_base + static_cast<size_t>(kg) * kTileN, grp0,
                                    grp1, acc0, acc1);
    }

    if constexpr (SPLIT_K > 1) {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        esimd::simd<float, 16> gate_r;
        gate_r.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
        gate_r.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
        esimd::slm_block_store<float, 16>(static_cast<uint32_t>(r * kLocal + lid) * kRowBytes,
                                          gate_r);
      }
      esimd::barrier();
      if (lid < active_m) {
        const size_t r_hc = static_cast<size_t>(lid) * 4u * h_sz + static_cast<size_t>(ht * kTileN);
        dhc4_up_splitk_reduce_mix<SPLIT_K>(
            static_cast<uint32_t>(lid * kLocal) * kRowBytes, hc_normed + r_hc, h_sz,
            out_mixed + static_cast<size_t>(lid) * h_sz + static_cast<size_t>(ht * kTileN));
      }
    } else {
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) {
        const int rr = (r < active_m) ? r : 0;
        esimd::simd<float, 16> gate_r;
        gate_r.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
        gate_r.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
        const esimd::simd<float, 16> nv = esimd::block_load<sycl::half, 16>(
            hc_normed + (static_cast<size_t>(rr) * 4u + static_cast<size_t>(s)) * h_sz +
                static_cast<size_t>(ht * kTileN),
            kActProps);
        esimd::slm_block_store<float, 16>(
            static_cast<uint32_t>((local_ht * M_TILE + r) * 4 + s) * kRowBytes,
            esimd_sigmoid(gate_r) * nv);
      }
      esimd::barrier();
      for (int r = s; r < active_m; r += 4) {
        dhc4_up_4stream_avg_store(
            static_cast<uint32_t>((local_ht * M_TILE + r) * 4) * kRowBytes, kRowBytes,
            out_mixed + static_cast<size_t>(r) * h_sz + static_cast<size_t>(ht * kTileN));
      }
    }
  }
}

template <int SPLIT_K, bool IS_Q8>
SYCL_ESIMD_FUNCTION inline void dhc4_fused_up_gated_mix_m4(
    sycl::nd_item<1> item, int num_h_tiles, int num_k_groups, int hidden, const sycl::half* mid_pad,
    const uint32_t* up_w, int up_k_pad, const sycl::half* up_s, const sycl::half* hc_normed,
    sycl::half* out_mixed, int m) {
  constexpr int kWgHTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;
  esimd::slm_init<static_cast<uint32_t>(4 * kLocal * 16) * sizeof(float)>();
  if (m <= 2) {
    dhc4_fused_up_gated_mix_body<2, SPLIT_K, IS_Q8, 4>(item, num_h_tiles, num_k_groups, hidden,
                                                       mid_pad, up_w, up_k_pad, up_s, hc_normed,
                                                       out_mixed, m);
  } else {
    dhc4_fused_up_gated_mix_body<4, SPLIT_K, IS_Q8, 8>(item, num_h_tiles, num_k_groups, hidden,
                                                       mid_pad, up_w, up_k_pad, up_s, hc_normed,
                                                       out_mixed, m);
  }
}

#define XEDEEK_DHC4_LAUNCH_UP(FN_NAME, SPEC, IS_Q8)                                                \
  template <int M_TILE, int SPLIT_K>                                                               \
  sycl::event FN_NAME(sycl::queue& q, const sycl::half* mid_pad, const sycl::half* hc_normed,      \
                      const uint32_t* up_w, const sycl::half* up_s, sycl::half* out_mixed,         \
                      int hidden, int up_k_pad, int m) {                                           \
    constexpr int kWgHTiles = (SPLIT_K == 1 || (M_TILE == 1 && SPLIT_K == 2)) ? 2 : 1;             \
    constexpr int kLocal = kWgHTiles * 4 * SPLIT_K;                                                \
    const int num_h_tiles = hidden / SPEC::kTileN;                                                 \
    const int num_wgs = num_h_tiles / kWgHTiles;                                                   \
    const int num_k_groups = up_k_pad / SPEC::kGroupSize;                                          \
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal), \
                                            sycl::range<1>(kLocal)),                               \
                          [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            if constexpr (M_TILE == 1) {                                           \
                              dhc4_fused_up_gated_mix_body<1, SPLIT_K, IS_Q8>(                     \
                                  item, num_h_tiles, num_k_groups, hidden, mid_pad, up_w, 0, up_s, \
                                  hc_normed, out_mixed, 1);                                        \
                            } else if constexpr (M_TILE == 4) {                                    \
                              dhc4_fused_up_gated_mix_m4<SPLIT_K, IS_Q8>(                          \
                                  item, num_h_tiles, num_k_groups, hidden, mid_pad, up_w,          \
                                  up_k_pad, up_s, hc_normed, out_mixed, m);                        \
                            } else {                                                               \
                              dhc4_fused_up_gated_mix_body<M_TILE, SPLIT_K, IS_Q8>(                \
                                  item, num_h_tiles, num_k_groups, hidden, mid_pad, up_w,          \
                                  up_k_pad, up_s, hc_normed, out_mixed, m);                        \
                            }                                                                      \
                          });                                                                      \
  }

XEDEEK_DHC4_LAUNCH_UP(launch_dhc4_fused_up_gated_mix_impl, W4A16G128Spec, false)
XEDEEK_DHC4_LAUNCH_UP(launch_dhc4_q8_fused_up_gated_mix_impl, Q8G128Spec, true)
#undef XEDEEK_DHC4_LAUNCH_UP

}  // namespace

}  // namespace xedeek
