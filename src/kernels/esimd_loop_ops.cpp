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

namespace {

// Stable sigmoid for ESIMD vectors, clamped to [-20, 20] to prevent exp overflow.
template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_sigmoid(esimd::simd<float, kN> x) {
  esimd::simd<float, kN> clamped = esimd::min(esimd::max(x, -20.0f), 20.0f);
  return 1.0f / (1.0f + esimd::exp(-clamped));
}

}  // namespace

// ---------------------------------------------------------------------------
// Real Inkling-2-Mini Exact Parity Kernels
// ---------------------------------------------------------------------------

namespace {

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_tanh(esimd::simd<float, kN> x) {
  const esimd::simd<float, kN> ax = esimd::abs(x);
  const esimd::simd<float, kN> e = esimd::exp(-2.0f * ax);
  esimd::simd<float, kN> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, x < 0.0f);
  return t;
}

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_softcap_vec(esimd::simd<float, kN> v, float cap) {
  return esimd_tanh(v * (1.0f / cap)) * cap;
}

template <int SPLIT_K>
sycl::event launch_inkling_moe_gate_up_swiglu_impl(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* experts_qw,
                                                   const sycl::half* experts_sc,
                                                   const int32_t* active_expert_ids,
                                                   sycl::half* out_mid, int num_active, int inter,
                                                   int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (SPLIT_K == 1) ? 8 : ((SPLIT_K == 2) ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 8 (SK=1) or 16 (SK>=2)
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
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }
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

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

        if (slot >= 0 && kg_begin < kg_end) {
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g_f0 = 0.0f;
            esimd::simd<float, kTileN> g_f1 = 0.0f;
            esimd::simd<float, kTileN> u_f0 = 0.0f;
            esimd::simd<float, kTileN> u_f1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> gw64 =
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
              esimd::simd<uint32_t, 64> uw64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = gw64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                g_f0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                g_f1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                g_f0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                g_f1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
                g_f0 +=
                    (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                g_f1 +=
                    (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                g_f0 +=
                    (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                g_f1 +=
                    (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
              }

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = uw64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                u_f0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                u_f1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                u_f0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                u_f1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
                u_f0 +=
                    (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                u_f1 +=
                    (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                u_f0 +=
                    (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                u_f1 +=
                    (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
              }
            }

            esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            gate_acc += (g_f0 + g_f1) * gs;
            up_acc += (u_f0 + u_f1) * us;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (valid_tile && slot >= 0) {
            const esimd::simd<float, kTileN> g_raw = gate_acc;
            const esimd::simd<float, kTileN> g_cap =
                (gate_cap > 0.0f) ? esimd_softcap_vec(g_raw, gate_cap) : g_raw;
            const esimd::simd<float, kTileN> u_cap =
                (up_cap > 0.0f) ? esimd_softcap_vec(up_acc, up_cap) : up_acc;
            const esimd::simd<float, kTileN> g_clamped =
                esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
            const esimd::simd<float, kTileN> sig_g = 1.0f / (1.0f + esimd::exp(-g_clamped));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>((g_cap * sig_g) * u_cap));
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 2u * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + kTileN * sizeof(float), up_acc);
          esimd::barrier();

          if (s == 0 && valid_tile && slot >= 0) {
            esimd::simd<float, kTileN> g_raw = gate_acc;
            esimd::simd<float, kTileN> u_raw = up_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_t * SPLIT_K) * 2u * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              const uint32_t off =
                  base_off + static_cast<uint32_t>(ks) * 2u * kTileN * sizeof(float);
              g_raw += esimd::slm_block_load<float, kTileN>(off);
              u_raw += esimd::slm_block_load<float, kTileN>(off + kTileN * sizeof(float));
            }
            const esimd::simd<float, kTileN> g_cap =
                (gate_cap > 0.0f) ? esimd_softcap_vec(g_raw, gate_cap) : g_raw;
            const esimd::simd<float, kTileN> u_cap =
                (up_cap > 0.0f) ? esimd_softcap_vec(u_raw, up_cap) : u_raw;
            const esimd::simd<float, kTileN> g_clamped =
                esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
            const esimd::simd<float, kTileN> sig_g = 1.0f / (1.0f + esimd::exp(-g_clamped));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>((g_cap * sig_g) * u_cap));
          }
        }
      });
}

}  // namespace

sycl::event launch_inkling_depth_norm(sycl::queue& q, const sycl::half* x, const sycl::half* blocks,
                                      int n_blocks, const float* queries, const float* norm0,
                                      const float* norm1, const float* norm2, sycl::half* out0,
                                      sycl::half* out1, sycl::half* out2, sycl::half* partial_out,
                                      int n_out, int hidden, float eps, int batch_m) {
  // Fast zero-loop, register-resident path for real Inkling-2-Mini (hidden=2304, n_blocks<=4):
  // 36 threads x 64 elems = 2304 -> 1 chunk/thread, blocks[0..3] cached in FP16 GRFs (16 GRFs)
  // so Phase 2 performs 0 global re-reads and 0 runtime-indexed local arrays.
  if (hidden == 2304 && n_blocks >= 0 && n_blocks <= 4) {
    constexpr int kThreads = 36;
    constexpr int kVec = 64;
    constexpr int kMaxCand = 5;     // n_blocks <= 4 -> max 5 candidates
    constexpr int kSlmStride = 40;  // 36 threads padded to 40 (32 + 8)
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
            const int tok = kBatched ? (wg / n_out) : 0;
            const int s = kBatched ? (wg - tok * n_out) : wg;
            const int lid = static_cast<int>(item.get_local_id(1));
            const int c = lid * kVec;
            const size_t tok_off =
                kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : 0u;

            constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
            constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

            const float* nw = (s == 0) ? norm0 : ((s == 1) ? norm1 : norm2);
            sycl::half* dst_base = (s == 0) ? out0 : ((s == 1) ? out1 : out2);
            sycl::half* dst = (dst_base != nullptr) ? (dst_base + tok_off) : nullptr;
            const sycl::half* x_tok = x + tok_off;
            const sycl::half* blocks_tok = (blocks != nullptr) ? (blocks + tok_off) : nullptr;
            sycl::half* partial_tok = (partial_out != nullptr) ? (partial_out + tok_off) : nullptr;
            const float* q_ptr =
                (queries != nullptr) ? (queries + static_cast<size_t>(s) * hidden) : nullptr;

            auto reduce_slm36 = [](uint32_t base_off) SYCL_ESIMD_FUNCTION -> float {
              const auto v32 = esimd::slm_block_load<float, 32>(base_off);
              const auto v4 = esimd::slm_block_load<float, 4>(base_off + 32u * sizeof(float));
              return esimd::reduce<float>(v32, std::plus<>{}) +
                     esimd::reduce<float>(v4, std::plus<>{});
            };

            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(x_tok + c, kLoadProps);
            const float sq = esimd::reduce<float>(xv * xv, std::plus<>{});
            esimd::slm_block_store<float, 1>(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(sq));

            esimd::simd<sycl::half, kVec> bh0 = 0, bh1 = 0, bh2 = 0, bh3 = 0;
            if (q_ptr != nullptr) {
              const esimd::simd<float, kVec> qv =
                  esimd::block_load<float, kVec>(q_ptr + c, kLoadProps);
              const float d_last = esimd::reduce<float>(qv * xv, std::plus<>{});
              esimd::slm_block_store<float, 1>(
                  kOffDot + static_cast<uint32_t>(n_blocks * kSlmStride + lid) * sizeof(float),
                  esimd::simd<float, 1>(d_last));
              if (n_blocks >= 1) {
                bh0 = esimd::block_load<sycl::half, kVec>(blocks_tok + c, kLoadProps);
                const float d0 =
                    esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh0), std::plus<>{});
                esimd::slm_block_store<float, 1>(
                    kOffDot + static_cast<uint32_t>(lid) * sizeof(float),
                    esimd::simd<float, 1>(d0));
              }
              if (n_blocks >= 2) {
                bh1 = esimd::block_load<sycl::half, kVec>(blocks_tok + blk_stride + c, kLoadProps);
                const float d1 =
                    esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh1), std::plus<>{});
                esimd::slm_block_store<float, 1>(
                    kOffDot + static_cast<uint32_t>(kSlmStride + lid) * sizeof(float),
                    esimd::simd<float, 1>(d1));
              }
              if (n_blocks >= 3) {
                bh2 = esimd::block_load<sycl::half, kVec>(blocks_tok + 2u * blk_stride + c,
                                                          kLoadProps);
                const float d2 =
                    esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh2), std::plus<>{});
                esimd::slm_block_store<float, 1>(
                    kOffDot + static_cast<uint32_t>(2 * kSlmStride + lid) * sizeof(float),
                    esimd::simd<float, 1>(d2));
              }
              if (n_blocks >= 4) {
                bh3 = esimd::block_load<sycl::half, kVec>(blocks_tok + 3u * blk_stride + c,
                                                          kLoadProps);
                const float d3 =
                    esimd::reduce<float>(qv * esimd::simd<float, kVec>(bh3), std::plus<>{});
                esimd::slm_block_store<float, 1>(
                    kOffDot + static_cast<uint32_t>(3 * kSlmStride + lid) * sizeof(float),
                    esimd::simd<float, 1>(d3));
              }
            }
            esimd::barrier();

            const float rms_in = reduce_slm36(kOffSq) * inv_hidden + eps;
            float inv_rms = esimd::rsqrt(rms_in);
            inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

            if (s == 0 && partial_tok != nullptr) {
              esimd::block_store<sycl::half, kVec>(
                  partial_tok + c, esimd::simd<sycl::half, kVec>(xv * inv_rms), kStoreProps);
            }

            if (q_ptr == nullptr) {
              esimd::simd<float, kVec> v = xv * inv_rms;
              if (nw != nullptr) {
                v *= esimd::block_load<float, kVec>(nw + c, kLoadProps);
              }
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
              return;
            }

            const int n_cand = n_blocks + 1;
            if (lid == 0) {
              float l0 = -1e30f, l1 = -1e30f, l2 = -1e30f, l3 = -1e30f, l4 = -1e30f;
              float max_l = -1e30f;
              for (int b = 0; b < n_cand; ++b) {
                float dot =
                    reduce_slm36(kOffDot + static_cast<uint32_t>(b * kSlmStride) * sizeof(float));
                if (b == n_blocks) dot *= inv_rms;
                const float lv = dot * inv_sqrt_hidden;
                if (b == 0)
                  l0 = lv;
                else if (b == 1)
                  l1 = lv;
                else if (b == 2)
                  l2 = lv;
                else if (b == 3)
                  l3 = lv;
                else
                  l4 = lv;
                if (lv > max_l) max_l = lv;
              }
              esimd::simd<float, 8> probs = 0.0f;
              float sum_e = 0.0f;
              if (n_cand >= 1) {
                const float e = esimd::exp(l0 - max_l);
                probs[0] = e;
                sum_e += e;
              }
              if (n_cand >= 2) {
                const float e = esimd::exp(l1 - max_l);
                probs[1] = e;
                sum_e += e;
              }
              if (n_cand >= 3) {
                const float e = esimd::exp(l2 - max_l);
                probs[2] = e;
                sum_e += e;
              }
              if (n_cand >= 4) {
                const float e = esimd::exp(l3 - max_l);
                probs[3] = e;
                sum_e += e;
              }
              if (n_cand >= 5) {
                const float e = esimd::exp(l4 - max_l);
                probs[4] = e;
                sum_e += e;
              }
              probs *= (1.0f / sum_e);
              esimd::slm_block_store<float, 8>(kOffAlpha, probs);
            }
            esimd::barrier();

            const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
            const float w_last = alpha[n_blocks];

            esimd::simd<float, kVec> v = xv * (inv_rms * w_last);
            if (n_blocks >= 1) v += static_cast<float>(alpha[0]) * esimd::simd<float, kVec>(bh0);
            if (n_blocks >= 2) v += static_cast<float>(alpha[1]) * esimd::simd<float, kVec>(bh1);
            if (n_blocks >= 3) v += static_cast<float>(alpha[2]) * esimd::simd<float, kVec>(bh2);
            if (n_blocks >= 4) v += static_cast<float>(alpha[3]) * esimd::simd<float, kVec>(bh3);

            if (nw == nullptr) {
              esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                   kStoreProps);
              return;
            }

            const float out_sq = esimd::reduce<float>(v * v, std::plus<>{});
            esimd::slm_block_store<float, 1>(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(out_sq));
            esimd::barrier();

            const float orms = reduce_slm36(kOffSq) * inv_hidden + eps;
            float inv_orms = esimd::rsqrt(orms);
            inv_orms = inv_orms * (1.5f - 0.5f * orms * inv_orms * inv_orms);

            const esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(nw + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(
                dst + c, esimd::simd<sycl::half, kVec>((v * inv_orms) * wv), kStoreProps);
          });
    };
    if (batch_m == 1) return run_fast(std::false_type{});
    return run_fast(std::true_type{});
  }

  constexpr int kThreads = 32;
  constexpr int kVec = 32;
  constexpr int kMaxCand = 6;  // max n_blocks (4) + 1 = 5 <= 6
  constexpr uint32_t kOffSq = 0u;
  constexpr uint32_t kOffDot = kThreads * sizeof(float);  // [kMaxCand][kThreads]
  constexpr uint32_t kOffAlpha = kOffDot + kMaxCand * kThreads * sizeof(float);  // [8]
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

        const float* nw = (s == 0) ? norm0 : ((s == 1) ? norm1 : norm2);
        sycl::half* dst = (s == 0) ? out0 : ((s == 1) ? out1 : out2);

        // 1. Single pass: cache x in registers (max 3 chunks/thread for H<=3072) + sum(x^2) + all dots!
        constexpr int kMaxRegChunks = 3;
        esimd::simd<float, kVec> x_reg[kMaxRegChunks];
        float sq = 0.0f;
        float dots[kMaxCand] = {};
        const float* q_ptr =
            (queries != nullptr) ? (queries + static_cast<size_t>(s) * hidden) : nullptr;

        int reg_i = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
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
          ++reg_i;
        }

        esimd::slm_block_store<float, 1>(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(sq));
        if (q_ptr != nullptr) {
          for (int b = 0; b <= n_blocks; ++b) {
            esimd::slm_block_store<float, 1>(
                kOffDot + static_cast<uint32_t>(b * kThreads + lid) * sizeof(float),
                esimd::simd<float, 1>(dots[b]));
          }
        }
        esimd::barrier();

        const auto all_sq = esimd::slm_block_load<float, kThreads>(kOffSq);
        const float rms_in = esimd::reduce<float>(all_sq, std::plus<>{}) * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        if (s == 0 && partial_out != nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> xv =
                (ri < kMaxRegChunks) ? x_reg[ri]
                                     : esimd::simd<float, kVec>(
                                           esimd::block_load<sycl::half, kVec>(x + c, kLoadProps));
            esimd::block_store<sycl::half, kVec>(
                partial_out + c, esimd::simd<sycl::half, kVec>(xv * inv_rms), kStoreProps);
            ++ri;
          }
        }

        if (q_ptr == nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            esimd::simd<float, kVec> v =
                ((ri < kMaxRegChunks)
                     ? x_reg[ri]
                     : esimd::simd<float, kVec>(
                           esimd::block_load<sycl::half, kVec>(x + c, kLoadProps))) *
                inv_rms;
            if (nw != nullptr) {
              v *= esimd::block_load<float, kVec>(nw + c, kLoadProps);
            }
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
            ++ri;
          }
          return;
        }

        // 2. Softmax over all candidates
        const int n_cand = n_blocks + 1;
        if (lid == 0) {
          float logits[kMaxCand];
          float max_l = -1e30f;
          for (int b = 0; b < n_cand; ++b) {
            const auto all_d = esimd::slm_block_load<float, kThreads>(
                kOffDot + static_cast<uint32_t>(b * kThreads) * sizeof(float));
            float dot = esimd::reduce<float>(all_d, std::plus<>{});
            if (b == n_blocks) dot *= inv_rms;
            logits[b] = dot * inv_sqrt_hidden;
            if (logits[b] > max_l) max_l = logits[b];
          }
          esimd::simd<float, 8> probs = 0.0f;
          float sum_e = 0.0f;
          for (int b = 0; b < n_cand; ++b) {
            const float e = esimd::exp(logits[b] - max_l);
            probs[b] = e;
            sum_e += e;
          }
          probs *= (1.0f / sum_e);
          esimd::slm_block_store<float, 8>(kOffAlpha, probs);
        }
        esimd::barrier();

        const auto alpha = esimd::slm_block_load<float, 8>(kOffAlpha);
        const float w_last = alpha[n_blocks];

        if (nw == nullptr) {
          int ri = 0;
          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            esimd::simd<float, kVec> v =
                ((ri < kMaxRegChunks)
                     ? x_reg[ri]
                     : esimd::simd<float, kVec>(
                           esimd::block_load<sycl::half, kVec>(x + c, kLoadProps))) *
                (inv_rms * w_last);
            for (int b = 0; b < n_blocks; ++b) {
              v += static_cast<float>(alpha[b]) *
                   esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                       blocks + static_cast<size_t>(b) * hidden + c, kLoadProps));
            }
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
            ++ri;
          }
          return;
        }

        // Weighted sum kept in x_reg[] + output RMSNorm(nw) with 0 dst roundtrip!
        float out_sq = 0.0f;
        int ri = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const int c = chunk * kVec;
          esimd::simd<float, kVec> v =
              ((ri < kMaxRegChunks) ? x_reg[ri]
                                    : esimd::simd<float, kVec>(
                                          esimd::block_load<sycl::half, kVec>(x + c, kLoadProps))) *
              (inv_rms * w_last);
          for (int b = 0; b < n_blocks; ++b) {
            v += static_cast<float>(alpha[b]) *
                 esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                     blocks + static_cast<size_t>(b) * hidden + c, kLoadProps));
          }
          out_sq += esimd::reduce<float>(v * v, std::plus<>{});
          if (ri < kMaxRegChunks) {
            x_reg[ri] = v;
          } else {
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(v),
                                                 kStoreProps);
          }
          ++ri;
        }
        esimd::slm_block_store<float, 1>(kOffSq + static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(out_sq));
        esimd::barrier();

        const auto all_osq = esimd::slm_block_load<float, kThreads>(kOffSq);
        const float orms = esimd::reduce<float>(all_osq, std::plus<>{}) * inv_hidden + eps;
        float inv_orms = esimd::rsqrt(orms);
        inv_orms = inv_orms * (1.5f - 0.5f * orms * inv_orms * inv_orms);

        ri = 0;
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> v =
              (ri < kMaxRegChunks) ? x_reg[ri]
                                   : esimd::simd<float, kVec>(
                                         esimd::block_load<sycl::half, kVec>(dst + c, kLoadProps));
          const esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(nw + c, kLoadProps);
          esimd::block_store<sycl::half, kVec>(
              dst + c, esimd::simd<sycl::half, kVec>((v * inv_orms) * wv), kStoreProps);
          ++ri;
        }
      });
}

namespace {

template <bool kIsGlobal>
sycl::event launch_inkling_attn_prep_store_impl(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, sycl::half* k_cache,
    sycl::half* v_cache, int num_heads, int num_kv_heads, int head_dim, int d_rel, int hidden,
    int max_kv_slots, float qk_clip, float rel_clip, float eps, int pos_imm,
    const int32_t* pos_dev) {
  constexpr int kThreads =
      4;  // 4 threads/WG: 32 dims/thread for 128-dim head, 1 thread/tap for 4 dynamic taps
  constexpr int kVec = 32;
  constexpr uint32_t kSlmBytes = kIsGlobal ? (8u * sizeof(float)) : (4u * sizeof(float));
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  constexpr float kInvSqrt9 = 0.3333333333333333f;

  // Pack 4 R-heads per WG (1 R-head per thread, 0 idle threads!)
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
          // Q head: val = q * q_clip_scale, L2 clip * tau
          const int h = kind_id;
          const int off = h * head_dim + lid * kVec;
          esimd::simd<float, kVec> val =
              esimd::simd<float, kVec>(
                  esimd::block_load<sycl::half, kVec>(qrgs + off, kLoadProps)) *
              esimd::block_load<float, kVec>(q_clip_scale + off, kLoadProps);
          const float lsq = esimd::reduce<float>(val * val, std::plus<>{});
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(lsq));
          esimd::barrier();
          const auto sq4 = esimd::slm_block_load<float, 4>(0u);
          const float norm = esimd::sqrt(esimd::reduce<float>(sq4, std::plus<>{}));
          float fac = qk_clip / (norm + 1e-6f);
          if (fac > 1.0f) fac = 1.0f;
          esimd::block_store<sycl::half, kVec>(
              qrgs + off, esimd::simd<sycl::half, kVec>(val * (fac * tau)), kStoreProps);
        } else if (kind_id < num_heads + r_wgs) {
          // 4 packed R heads per WG (1 per thread, d_rel = 16)
          const int h = (kind_id - num_heads) * kThreads + lid;
          if (h < num_heads) {
            const int off = h * d_rel;
            esimd::simd<float, 16> val =
                esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(qrgs + q_dim + off)) *
                esimd::block_load<float, 16>(rel_clip_scale + off);
            const float norm = esimd::sqrt(esimd::reduce<float>(val * val, std::plus<>{}));
            float fac = rel_clip / (norm + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
            esimd::block_store<sycl::half, 16>(qrgs + q_dim + off,
                                               esimd::simd<sycl::half, 16>(val * (fac * tau)));
          }
        } else {
          // K or V kv_head
          const int kv_id = kind_id - num_heads - r_wgs;
          const bool is_k = (kv_id < num_kv_heads);
          const int h = is_k ? kv_id : (kv_id - num_kv_heads);
          const sycl::half* proj_in = is_k ? k_proj : v_proj;
          const float* sw = is_k ? k_sconv_w : v_sconv_w;
          const sycl::half* dp = is_k ? k_sconv_proj : v_sconv_proj;
          const sycl::half* dyn_x = is_k ? in_k : in_v;
          sycl::half* ring = is_k ? k_ring : v_ring;
          sycl::half* cache = is_k ? k_cache : v_cache;

          if constexpr (kIsGlobal) {
            if (dp != nullptr && dyn_x != nullptr) {
              const sycl::half* row = dp + static_cast<size_t>(h * 4 + lid) * hidden;
              esimd::simd<float, kVec> dacc0 = 0.0f;
              esimd::simd<float, kVec> dacc1 = 0.0f;
              int c = 0;
              for (; c + 2 * kVec <= hidden; c += 2 * kVec) {
                esimd::simd<sycl::half, 2 * kVec> xh =
                    esimd::block_load<sycl::half, 2 * kVec>(dyn_x + c, kLoadProps);
                esimd::simd<sycl::half, 2 * kVec> wh =
                    esimd::block_load<sycl::half, 2 * kVec>(row + c, kWeightProps);
                dacc0 += esimd::simd<float, kVec>(xh.select<kVec, 1>(0)) *
                         esimd::simd<float, kVec>(wh.select<kVec, 1>(0));
                dacc1 += esimd::simd<float, kVec>(xh.select<kVec, 1>(kVec)) *
                         esimd::simd<float, kVec>(wh.select<kVec, 1>(kVec));
              }
              for (; c < hidden; c += kVec) {
                const esimd::simd<float, kVec> xv =
                    esimd::block_load<sycl::half, kVec>(dyn_x + c, kLoadProps);
                const esimd::simd<float, kVec> wv =
                    esimd::block_load<sycl::half, kVec>(row + c, kWeightProps);
                dacc0 += xv * wv;
              }
              const float dt_val = esimd::reduce<float>(dacc0 + dacc1, std::plus<>{});
              esimd::slm_block_store<float, 1>((4u + static_cast<uint32_t>(lid)) * sizeof(float),
                                               esimd::simd<float, 1>(dt_val));
              esimd::barrier();
            }
          }

          const int c = h * head_dim + lid * kVec;
          const int s0 = p & 15;
          const int s1 = (p - 1) & 15;
          const int s2 = (p - 2) & 15;
          const int s3 = (p - 3) & 15;

          const esimd::simd<sycl::half, kVec> cur_h =
              esimd::block_load<sycl::half, kVec>(proj_in + c, kLoadProps);
          const esimd::simd<float, kVec> cur = cur_h;
          const esimd::simd<float, kVec> h1 =
              (p >= 1) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s1) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          const esimd::simd<float, kVec> h2 =
              (p >= 2) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s2) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          const esimd::simd<float, kVec> h3 =
              (p >= 3) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s3) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          esimd::block_store<sycl::half, kVec>(ring + static_cast<size_t>(s0) * kv_dim + c, cur_h,
                                               kStoreProps);

          esimd::simd<float, kVec> w0 = esimd::block_load<float, kVec>(sw + c, kLoadProps);
          esimd::simd<float, kVec> w1 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(kv_dim) + c, kLoadProps);
          esimd::simd<float, kVec> w2 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(2 * kv_dim) + c, kLoadProps);
          esimd::simd<float, kVec> w3 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(3 * kv_dim) + c, kLoadProps);

          float scale_sconv = kInvSqrt5;
          if constexpr (kIsGlobal) {
            if (dp != nullptr && dyn_x != nullptr) {
              const auto dt4 = esimd::slm_block_load<float, 4>(4u * sizeof(float));
              w0 += static_cast<float>(dt4[0]);
              w1 += static_cast<float>(dt4[1]);
              w2 += static_cast<float>(dt4[2]);
              w3 += static_cast<float>(dt4[3]);
              scale_sconv = kInvSqrt9;
            }
          }

          const esimd::simd<float, kVec> val =
              (cur * w0 + h1 * w1 + h2 * w2 + h3 * w3 + cur) * scale_sconv;
          const float lsq = esimd::reduce<float>(val * val, std::plus<>{});
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(lsq));
          esimd::barrier();

          const auto sq4 = esimd::slm_block_load<float, 4>(0u);
          const float tot_sq = esimd::reduce<float>(sq4, std::plus<>{});
          float fac = 1.0f;
          if (is_k) {
            fac = qk_clip / (esimd::sqrt(tot_sq) + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
          } else {
            const float rms_in = tot_sq * (1.0f / static_cast<float>(head_dim)) + eps;
            fac = esimd::rsqrt(rms_in);
            fac = fac * (1.5f - 0.5f * rms_in * fac * fac);
          }

          const int slot = kIsGlobal ? p : (p % max_kv_slots);
          esimd::block_store<sycl::half, kVec>(cache + static_cast<size_t>(slot) * kv_dim + c,
                                               esimd::simd<sycl::half, kVec>(val * fac),
                                               kStoreProps);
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
  if (is_global) {
    return launch_inkling_attn_prep_store_impl<true>(
        q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj,
        k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache, v_cache, num_heads, num_kv_heads,
        head_dim, d_rel, hidden, max_kv_slots, qk_clip, rel_clip, eps, pos_imm, pos_dev);
  }
  return launch_inkling_attn_prep_store_impl<false>(
      q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj, k_ring,
      v_ring, q_clip_scale, rel_clip_scale, k_cache, v_cache, num_heads, num_kv_heads, head_dim,
      d_rel, hidden, max_kv_slots, qk_clip, rel_clip, eps, pos_imm, pos_dev);
}

namespace {

template <bool kIsGlobal>
sycl::event launch_inkling_attn_prep_store_q8_impl(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, int8_t* k_cache,
    float* k_scales, int8_t* v_cache, float* v_scales, int num_heads, int num_kv_heads,
    int head_dim, int d_rel, int hidden, int max_kv_slots, float qk_clip, float rel_clip, float eps,
    int pos_imm, const int32_t* pos_dev) {
  constexpr int kThreads = 4;  // 4 threads/WG: 32 dims/thread across 128-dim per-head Q8_0
  constexpr int kVec = 32;
  constexpr uint32_t kSlmBytes = kIsGlobal ? (12u * sizeof(float)) : (8u * sizeof(float));
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  constexpr float kInvSqrt9 = 0.3333333333333333f;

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
          const int h = kind_id;
          const int off = h * head_dim + lid * kVec;
          esimd::simd<float, kVec> val =
              esimd::simd<float, kVec>(
                  esimd::block_load<sycl::half, kVec>(qrgs + off, kLoadProps)) *
              esimd::block_load<float, kVec>(q_clip_scale + off, kLoadProps);
          const float lsq = esimd::reduce<float>(val * val, std::plus<>{});
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(lsq));
          esimd::barrier();
          const auto sq4 = esimd::slm_block_load<float, 4>(0u);
          const float norm = esimd::sqrt(esimd::reduce<float>(sq4, std::plus<>{}));
          float fac = qk_clip / (norm + 1e-6f);
          if (fac > 1.0f) fac = 1.0f;
          esimd::block_store<sycl::half, kVec>(
              qrgs + off, esimd::simd<sycl::half, kVec>(val * (fac * tau)), kStoreProps);
        } else if (kind_id < num_heads + r_wgs) {
          const int h = (kind_id - num_heads) * kThreads + lid;
          if (h < num_heads) {
            const int off = h * d_rel;
            esimd::simd<float, 16> val =
                esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(qrgs + q_dim + off)) *
                esimd::block_load<float, 16>(rel_clip_scale + off);
            const float norm = esimd::sqrt(esimd::reduce<float>(val * val, std::plus<>{}));
            float fac = rel_clip / (norm + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
            esimd::block_store<sycl::half, 16>(qrgs + q_dim + off,
                                               esimd::simd<sycl::half, 16>(val * (fac * tau)));
          }
        } else {
          const int kv_id = kind_id - num_heads - r_wgs;
          const bool is_k = (kv_id < num_kv_heads);
          const int h = is_k ? kv_id : (kv_id - num_kv_heads);
          const sycl::half* proj_in = is_k ? k_proj : v_proj;
          const float* sw = is_k ? k_sconv_w : v_sconv_w;
          const sycl::half* dp = is_k ? k_sconv_proj : v_sconv_proj;
          const sycl::half* dyn_x = is_k ? in_k : in_v;
          sycl::half* ring = is_k ? k_ring : v_ring;
          int8_t* cache = is_k ? k_cache : v_cache;
          float* scales = is_k ? k_scales : v_scales;

          if constexpr (kIsGlobal) {
            if (dp != nullptr && dyn_x != nullptr) {
              const sycl::half* row = dp + static_cast<size_t>(h * 4 + lid) * hidden;
              esimd::simd<float, kVec> dacc0 = 0.0f;
              esimd::simd<float, kVec> dacc1 = 0.0f;
              int c = 0;
              for (; c + 2 * kVec <= hidden; c += 2 * kVec) {
                esimd::simd<sycl::half, 2 * kVec> xh =
                    esimd::block_load<sycl::half, 2 * kVec>(dyn_x + c, kLoadProps);
                esimd::simd<sycl::half, 2 * kVec> wh =
                    esimd::block_load<sycl::half, 2 * kVec>(row + c, kWeightProps);
                dacc0 += esimd::simd<float, kVec>(xh.select<kVec, 1>(0)) *
                         esimd::simd<float, kVec>(wh.select<kVec, 1>(0));
                dacc1 += esimd::simd<float, kVec>(xh.select<kVec, 1>(kVec)) *
                         esimd::simd<float, kVec>(wh.select<kVec, 1>(kVec));
              }
              for (; c < hidden; c += kVec) {
                const esimd::simd<float, kVec> xv =
                    esimd::block_load<sycl::half, kVec>(dyn_x + c, kLoadProps);
                const esimd::simd<float, kVec> wv =
                    esimd::block_load<sycl::half, kVec>(row + c, kWeightProps);
                dacc0 += xv * wv;
              }
              const float dt_val = esimd::reduce<float>(dacc0 + dacc1, std::plus<>{});
              esimd::slm_block_store<float, 1>((8u + static_cast<uint32_t>(lid)) * sizeof(float),
                                               esimd::simd<float, 1>(dt_val));
              esimd::barrier();
            }
          }

          const int c = h * head_dim + lid * kVec;
          const int s0 = p & 15;
          const int s1 = (p - 1) & 15;
          const int s2 = (p - 2) & 15;
          const int s3 = (p - 3) & 15;

          const esimd::simd<sycl::half, kVec> cur_h =
              esimd::block_load<sycl::half, kVec>(proj_in + c, kLoadProps);
          const esimd::simd<float, kVec> cur = cur_h;
          const esimd::simd<float, kVec> h1 =
              (p >= 1) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s1) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          const esimd::simd<float, kVec> h2 =
              (p >= 2) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s2) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          const esimd::simd<float, kVec> h3 =
              (p >= 3) ? esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(
                             ring + static_cast<size_t>(s3) * kv_dim + c, kLoadProps))
                       : esimd::simd<float, kVec>(0.0f);
          esimd::block_store<sycl::half, kVec>(ring + static_cast<size_t>(s0) * kv_dim + c, cur_h,
                                               kStoreProps);

          esimd::simd<float, kVec> w0 = esimd::block_load<float, kVec>(sw + c, kLoadProps);
          esimd::simd<float, kVec> w1 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(kv_dim) + c, kLoadProps);
          esimd::simd<float, kVec> w2 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(2 * kv_dim) + c, kLoadProps);
          esimd::simd<float, kVec> w3 =
              esimd::block_load<float, kVec>(sw + static_cast<size_t>(3 * kv_dim) + c, kLoadProps);

          float scale_sconv = kInvSqrt5;
          if constexpr (kIsGlobal) {
            if (dp != nullptr && dyn_x != nullptr) {
              const auto dt4 = esimd::slm_block_load<float, 4>(8u * sizeof(float));
              w0 += static_cast<float>(dt4[0]);
              w1 += static_cast<float>(dt4[1]);
              w2 += static_cast<float>(dt4[2]);
              w3 += static_cast<float>(dt4[3]);
              scale_sconv = kInvSqrt9;
            }
          }

          const esimd::simd<float, kVec> val =
              (cur * w0 + h1 * w1 + h2 * w2 + h3 * w3 + cur) * scale_sconv;
          const float lsq = esimd::reduce<float>(val * val, std::plus<>{});
          const float local_max = esimd::hmax<float>(esimd::abs(val));
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(lsq));
          esimd::slm_block_store<float, 1>((4u + static_cast<uint32_t>(lid)) * sizeof(float),
                                           esimd::simd<float, 1>(local_max));
          esimd::barrier();

          const auto sq4 = esimd::slm_block_load<float, 4>(0u);
          const auto max4 = esimd::slm_block_load<float, 4>(4u * sizeof(float));
          const float tot_sq = esimd::reduce<float>(sq4, std::plus<>{});
          float fac = 1.0f;
          if (is_k) {
            fac = qk_clip / (esimd::sqrt(tot_sq) + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
          } else {
            const float rms_in = tot_sq * (1.0f / static_cast<float>(head_dim)) + eps;
            fac = esimd::rsqrt(rms_in);
            fac = fac * (1.5f - 0.5f * rms_in * fac * fac);
          }

          // Quantize 128-dim head to symmetric per-head Q8_0 (int8_t[128] + 1 FP32 scale).
          // FP32 scales guarantee 32-bit aligned per-WG stores (zero sub-dword contention across
          // concurrent KV-head WGs) and zero FP16 scale underflow.
          // fac >= 0 is uniform across the head, so max(|val * fac|) == max(|val|) * fac.
          const esimd::simd<float, kVec> q_in = val * fac;
          const float max_abs = esimd::hmax<float>(max4) * fac;
          const float sc_f = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
          const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
          esimd::simd<int32_t, kVec> qi = esimd::rnde<int32_t>(q_in * inv_s);
          qi = esimd::max(esimd::min(qi, 127), -127);
          esimd::simd<int8_t, kVec> qb = qi;

          const int slot = kIsGlobal ? p : (p % max_kv_slots);
          esimd::block_store<uint32_t, 8>(
              reinterpret_cast<uint32_t*>(cache + static_cast<size_t>(slot) * kv_dim + c),
              qb.bit_cast_view<uint32_t>(), kStoreProps);
          if (lid == 0) {
            scales[static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) +
                   static_cast<size_t>(h)] = sc_f;
          }
        }
      });
}

}  // namespace

sycl::event launch_inkling_attn_prep_store_q8(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, int8_t* k_cache,
    float* k_scales, int8_t* v_cache, float* v_scales, int num_heads, int num_kv_heads,
    int head_dim, int d_rel, int hidden, int max_kv_slots, bool is_global, float qk_clip,
    float rel_clip, float eps, int pos_imm, const int32_t* pos_dev) {
  if (is_global) {
    return launch_inkling_attn_prep_store_q8_impl<true>(
        q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj,
        k_ring, v_ring, q_clip_scale, rel_clip_scale, k_cache, k_scales, v_cache, v_scales,
        num_heads, num_kv_heads, head_dim, d_rel, hidden, max_kv_slots, qk_clip, rel_clip, eps,
        pos_imm, pos_dev);
  }
  return launch_inkling_attn_prep_store_q8_impl<false>(
      q, qrgs, k_proj, v_proj, in_k, in_v, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj, k_ring,
      v_ring, q_clip_scale, rel_clip_scale, k_cache, k_scales, v_cache, v_scales, num_heads,
      num_kv_heads, head_dim, d_rel, hidden, max_kv_slots, qk_clip, rel_clip, eps, pos_imm,
      pos_dev);
}

namespace {

template <bool kBatched>
sycl::event launch_controller_v2_tail_2304(
    sycl::queue& q, const sycl::half* x0, const sycl::half* x1, const sycl::half* x2,
    const sycl::half* w_down, const sycl::half* w_up_forget, const sycl::half* w_up_gain,
    const float* norm0, const float* norm1, const float* norm2, sycl::half* out0, sycl::half* out1,
    sycl::half* out2, const sycl::half* msg_scratch, const sycl::half* cat_scratch,
    float* d_scratch, int n_streams, int hidden, float eps, int batch_m) {
  constexpr int kRank = kInklingCrossPassRank;  // 64
  const int cat_dim = 2 * hidden;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const size_t total_groups = kBatched
                                  ? (static_cast<size_t>(batch_m) * static_cast<size_t>(n_streams))
                                  : static_cast<size_t>(n_streams);

  // Kernel 2: Split-K=8 down-proj d[tok, s, r] = w_down[s, r, :] @ cat[tok, s, :] (K = 4608, k_slice = 576)
  {
    constexpr int kSplitK = 8;
    constexpr int kRanksPerWg = 2;
    constexpr int kLocal = kRanksPerWg * kSplitK;  // 16
    constexpr int kVec = 32;
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
    const int k_slice = cat_dim / kSplitK;  // 576 (9 * 64)

    q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(total_groups, static_cast<size_t>((kRank / kRanksPerWg) * kLocal)),
            sycl::range<2>(1, kLocal)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          const int tok = kBatched ? (grp / n_streams) : 0;
          const int s = kBatched ? (grp - tok * n_streams) : grp;
          const int wg_r = static_cast<int>(item.get_group(1));
          const int lid = static_cast<int>(item.get_local_id(1));
          const int local_r = lid / kSplitK;
          const int ks = lid % kSplitK;
          const int r = wg_r * kRanksPerWg + local_r;

          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;

          const sycl::half* cat_s = cat_scratch + static_cast<size_t>(grp) * cat_dim;
          const sycl::half* wd_row = w_down + static_cast<size_t>(s * kRank + r) * cat_dim;

          const int c_begin = ks * k_slice;
          const int c_end = c_begin + k_slice;
          esimd::simd<float, kVec> acc0 = 0.0f;
          esimd::simd<float, kVec> acc1 = 0.0f;
          for (int c = c_begin; c < c_end; c += 2 * kVec) {
            esimd::simd<sycl::half, 2 * kVec> xh =
                esimd::block_load<sycl::half, 2 * kVec>(cat_s + c, kActProps);
            esimd::simd<sycl::half, 2 * kVec> wh =
                esimd::block_load<sycl::half, 2 * kVec>(wd_row + c, kWeightProps);
            acc0 += esimd::simd<float, kVec>(xh.select<kVec, 1>(0)) *
                    esimd::simd<float, kVec>(wh.select<kVec, 1>(0));
            acc1 += esimd::simd<float, kVec>(xh.select<kVec, 1>(kVec)) *
                    esimd::simd<float, kVec>(wh.select<kVec, 1>(kVec));
          }
          const float part = esimd::reduce<float>(acc0 + acc1, std::plus<>{});
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(part));
          esimd::barrier();

          if (ks == 0) {
            const auto p8 = esimd::slm_block_load<float, kSplitK>(
                static_cast<uint32_t>(local_r * kSplitK) * sizeof(float));
            const float d_val = esimd::reduce<float>(p8, std::plus<>{});
            esimd::block_store<float, 1>(d_scratch + grp * kRank + r, esimd::simd<float, 1>(d_val));
          }
        });
  }

  // Kernel 3a: Split-R=4 up-project + (1 - tanh(af))*x + tanh(ag)*msg
  {
    constexpr int kSplitR = 4;
    constexpr int kVec = 32;
    const int chunks = hidden / kVec;  // 72
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kSplitR * 2 * kVec) * sizeof(float);

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(total_groups, static_cast<size_t>(chunks * kSplitR)),
                          sycl::range<2>(1, kSplitR)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();
          const int grp = static_cast<int>(item.get_group(0));
          const int tok = kBatched ? (grp / n_streams) : 0;
          const int s = kBatched ? (grp - tok * n_streams) : grp;
          const int ch = static_cast<int>(item.get_group(1));
          const int ks = static_cast<int>(item.get_local_id(1));
          const int c = ch * kVec;
          const size_t tok_off =
              kBatched ? (static_cast<size_t>(tok) * static_cast<size_t>(hidden)) : 0u;

          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

          const sycl::half* wuf = w_up_forget + static_cast<size_t>(s * kRank) * hidden;
          const sycl::half* wug = w_up_gain + static_cast<size_t>(s * kRank) * hidden;

          const int r_begin = ks * (kRank / kSplitR);
          const esimd::simd<float, 16> dv =
              esimd::block_load<float, 16>(d_scratch + grp * kRank + r_begin, kActProps);

          esimd::simd<float, kVec> af = 0.0f;
          esimd::simd<float, kVec> ag = 0.0f;
#pragma unroll
          for (int ri = 0; ri < 16; ri += 4) {
            const int r = r_begin + ri;
            const size_t o0 = static_cast<size_t>(r) * hidden + c;
            const size_t o1 = static_cast<size_t>(r + 1) * hidden + c;
            const size_t o2 = static_cast<size_t>(r + 2) * hidden + c;
            const size_t o3 = static_cast<size_t>(r + 3) * hidden + c;
            const auto wf0 = esimd::block_load<sycl::half, kVec>(wuf + o0, kWeightProps);
            const auto wg0 = esimd::block_load<sycl::half, kVec>(wug + o0, kWeightProps);
            const auto wf1 = esimd::block_load<sycl::half, kVec>(wuf + o1, kWeightProps);
            const auto wg1 = esimd::block_load<sycl::half, kVec>(wug + o1, kWeightProps);
            const auto wf2 = esimd::block_load<sycl::half, kVec>(wuf + o2, kWeightProps);
            const auto wg2 = esimd::block_load<sycl::half, kVec>(wug + o2, kWeightProps);
            const auto wf3 = esimd::block_load<sycl::half, kVec>(wuf + o3, kWeightProps);
            const auto wg3 = esimd::block_load<sycl::half, kVec>(wug + o3, kWeightProps);
            af += static_cast<float>(dv[ri]) * esimd::simd<float, kVec>(wf0);
            ag += static_cast<float>(dv[ri]) * esimd::simd<float, kVec>(wg0);
            af += static_cast<float>(dv[ri + 1]) * esimd::simd<float, kVec>(wf1);
            ag += static_cast<float>(dv[ri + 1]) * esimd::simd<float, kVec>(wg1);
            af += static_cast<float>(dv[ri + 2]) * esimd::simd<float, kVec>(wf2);
            ag += static_cast<float>(dv[ri + 2]) * esimd::simd<float, kVec>(wg2);
            af += static_cast<float>(dv[ri + 3]) * esimd::simd<float, kVec>(wf3);
            ag += static_cast<float>(dv[ri + 3]) * esimd::simd<float, kVec>(wg3);
          }

          const uint32_t my_off = static_cast<uint32_t>(ks * 2 * kVec) * sizeof(float);
          esimd::slm_block_store<float, kVec>(my_off, af);
          esimd::slm_block_store<float, kVec>(my_off + kVec * sizeof(float), ag);
          esimd::barrier();

          if (ks == 0) {
#pragma unroll
            for (int k = 1; k < kSplitR; ++k) {
              const uint32_t off = static_cast<uint32_t>(k * 2 * kVec) * sizeof(float);
              af += esimd::slm_block_load<float, kVec>(off);
              ag += esimd::slm_block_load<float, kVec>(off + kVec * sizeof(float));
            }
            const sycl::half* xs = ((s == 0) ? x0 : ((s == 1) ? x1 : x2)) + tok_off;
            sycl::half* dst = ((s == 0) ? out0 : ((s == 1) ? out1 : out2)) + tok_off;
            const sycl::half* msg_s = msg_scratch + static_cast<size_t>(grp) * hidden;
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kActProps);
            const esimd::simd<float, kVec> mv =
                esimd::block_load<sycl::half, kVec>(msg_s + c, kActProps);
            const esimd::simd<float, kVec> merged =
                (1.0f - esimd_tanh(af)) * xv + esimd_tanh(ag) * mv;
            esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(merged),
                                                 kStoreProps);
          }
        });
  }

  // Kernel 3b: zero-loop register-resident RMSNorm(norm_w) across batch_m * n_streams
  constexpr int kThreads = 36;
  constexpr int kVec = 64;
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

        const float* nw = (s == 0) ? norm0 : ((s == 1) ? norm1 : norm2);
        if (nw == nullptr) return;
        sycl::half* dst = ((s == 0) ? out0 : ((s == 1) ? out1 : out2)) + tok_off;

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

        const esimd::simd<float, kVec> v = esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
        const float sq = esimd::reduce<float>(v * v, std::plus<>{});
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(sq));
        esimd::barrier();

        const float tot_sq =
            esimd::reduce<float>(esimd::slm_block_load<float, 32>(0u), std::plus<>{}) +
            esimd::reduce<float>(esimd::slm_block_load<float, 4>(32u * sizeof(float)),
                                 std::plus<>{});
        const float rms_in = tot_sq * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        const esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(nw + c, kActProps);
        esimd::block_store<sycl::half, kVec>(
            dst + c, esimd::simd<sycl::half, kVec>((v * inv_rms) * wv), kStoreProps);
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
  constexpr int kRank = kInklingCrossPassRank;  // 64
  const int cat_dim = 2 * hidden;
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  const float inv_sqrt_hidden = 1.0f / std::sqrt(static_cast<float>(hidden));

  // Fast zero-loop, split-K/split-R path for real Inkling-2-Mini (hidden == 2304):
  if (hidden == 2304) {
    // Kernel 1: 36 threads x 64 elems = 2304 -> 0 loop, 0 global re-reads!
    {
      constexpr int kThreads = 36;
      constexpr int kVec = 64;
      constexpr int kSlmStride = 40;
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

            auto reduce_slm36 = [](uint32_t base_off) SYCL_ESIMD_FUNCTION -> float {
              const auto v32 = esimd::slm_block_load<float, 32>(base_off);
              const auto v4 = esimd::slm_block_load<float, 4>(base_off + 32u * sizeof(float));
              return esimd::reduce<float>(v32, std::plus<>{}) +
                     esimd::reduce<float>(v4, std::plus<>{});
            };

            const sycl::half* xs = ((s == 0) ? x0 : ((s == 1) ? x1 : x2)) + tok_off;
            const float* qp = (s == 0) ? cp_q0 : ((s == 1) ? cp_q1 : cp_q2);

            const esimd::simd<float, kVec> qv = esimd::block_load<float, kVec>(qp + c, kLoadProps);
            const esimd::simd<float, kVec> sv =
                esimd::block_load<sycl::half, kVec>(saved + tok_off + c, kLoadProps);
            const esimd::simd<float, kVec> pv =
                esimd::block_load<sycl::half, kVec>(prior_last + tok_off + c, kLoadProps);
            const esimd::simd<float, kVec> xv =
                esimd::block_load<sycl::half, kVec>(xs + c, kLoadProps);

            const float d0 = esimd::reduce<float>(qv * sv, std::plus<>{});
            const float d1 = esimd::reduce<float>(qv * pv, std::plus<>{});
            const float xsq = esimd::reduce<float>(xv * xv, std::plus<>{});

            esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(d0));
            esimd::slm_block_store<float, 1>(
                static_cast<uint32_t>(kSlmStride + lid) * sizeof(float), esimd::simd<float, 1>(d1));
            esimd::slm_block_store<float, 1>(
                static_cast<uint32_t>(2 * kSlmStride + lid) * sizeof(float),
                esimd::simd<float, 1>(xsq));
            esimd::barrier();

            const float t0 = reduce_slm36(0u);
            const float t1 = reduce_slm36(kSlmStride * sizeof(float));
            const float tx = reduce_slm36(2u * kSlmStride * sizeof(float));

            const float l0 = t0 * inv_sqrt_hidden;
            const float l1 = t1 * inv_sqrt_hidden;
            const float mx = (l0 > l1) ? l0 : l1;
            const float e0 = esimd::exp(l0 - mx);
            const float e1 = esimd::exp(l1 - mx);
            const float w0 = e0 / (e0 + e1);
            const float w1 = e1 / (e0 + e1);

            const float xrms = tx * inv_hidden + eps;
            float inv_x = esimd::rsqrt(xrms);
            inv_x = inv_x * (1.5f - 0.5f * xrms * inv_x * inv_x);

            sycl::half* msg_s = msg_scratch + static_cast<size_t>(grp) * hidden;
            sycl::half* cat_s = cat_scratch + static_cast<size_t>(grp) * cat_dim;

            const esimd::simd<float, kVec> mv = w0 * sv + w1 * pv;
            const float msq = esimd::reduce<float>(mv * mv, std::plus<>{});
            esimd::block_store<sycl::half, kVec>(msg_s + c, esimd::simd<sycl::half, kVec>(mv),
                                                 kStoreProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + c, esimd::simd<sycl::half, kVec>(xv * inv_x), kStoreProps);

            esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(msq));
            esimd::barrier();

            const float tm = reduce_slm36(0u);
            const float mrms = tm * inv_hidden + eps;
            float inv_m = esimd::rsqrt(mrms);
            inv_m = inv_m * (1.5f - 0.5f * mrms * inv_m * inv_m);

            esimd::block_store<sycl::half, kVec>(
                cat_s + hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          });
    }

    if (batch_m == 1) {
      return launch_controller_v2_tail_2304<false>(
          q, x0, x1, x2, w_down, w_up_forget, w_up_gain, norm0, norm1, norm2, out0, out1, out2,
          msg_scratch, cat_scratch, d_scratch, n_streams, hidden, eps, 1);
    }
    return launch_controller_v2_tail_2304<true>(
        q, x0, x1, x2, w_down, w_up_forget, w_up_gain, norm0, norm1, norm2, out0, out1, out2,
        msg_scratch, cat_scratch, d_scratch, n_streams, hidden, eps, batch_m);
  }

  constexpr int kThreads = 32;
  constexpr int kVec = 32;
  const int chunks = hidden / kVec;

  // Kernel 1: 2-way depth attention -> msg[s], cat[s] = [rmsnorm(x[s]), rmsnorm(msg[s])]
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

          const sycl::half* xs = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
          const float* qp = (s == 0) ? cp_q0 : ((s == 1) ? cp_q1 : cp_q2);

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
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(d0));
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(kThreads + lid) * sizeof(float),
                                           esimd::simd<float, 1>(d1));
          esimd::slm_block_store<float, 1>(
              static_cast<uint32_t>(2 * kThreads + lid) * sizeof(float),
              esimd::simd<float, 1>(xsq));
          esimd::barrier();

          const float t0 =
              esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(0u), std::plus<>{});
          const float t1 = esimd::reduce<float>(
              esimd::slm_block_load<float, kThreads>(kThreads * sizeof(float)), std::plus<>{});
          const float tx = esimd::reduce<float>(
              esimd::slm_block_load<float, kThreads>(2u * kThreads * sizeof(float)), std::plus<>{});

          const float l0 = t0 * inv_sqrt_hidden;
          const float l1 = t1 * inv_sqrt_hidden;
          const float mx = (l0 > l1) ? l0 : l1;
          const float e0 = esimd::exp(l0 - mx);
          const float e1 = esimd::exp(l1 - mx);
          const float w0 = e0 / (e0 + e1);
          const float w1 = e1 / (e0 + e1);

          const float xrms = tx * inv_hidden + eps;
          float inv_x = esimd::rsqrt(xrms);
          inv_x = inv_x * (1.5f - 0.5f * xrms * inv_x * inv_x);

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
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(msq));
          esimd::barrier();

          const float tm =
              esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(0u), std::plus<>{});
          const float mrms = tm * inv_hidden + eps;
          float inv_m = esimd::rsqrt(mrms);
          inv_m = inv_m * (1.5f - 0.5f * mrms * inv_m * inv_m);

          for (int chunk = lid; chunk < chunks; chunk += kThreads) {
            const int c = chunk * kVec;
            const esimd::simd<float, kVec> mv =
                esimd::block_load<sycl::half, kVec>(msg_s + c, kLoadProps);
            esimd::block_store<sycl::half, kVec>(
                cat_s + hidden + c, esimd::simd<sycl::half, kVec>(mv * inv_m), kStoreProps);
          }
        });
  }

  // Kernel 2: d[s, r] = w_down[s, r, :] @ cat[s, :] (K = 2*hidden, NO SiLU)
  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(kRank)),
                        sycl::range<2>(1, 2)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int r = static_cast<int>(item.get_global_id(1));

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;

        const sycl::half* cat_s = cat_scratch + static_cast<size_t>(s) * cat_dim;
        const sycl::half* wd_row = w_down + static_cast<size_t>(s * kRank + r) * cat_dim;

        esimd::simd<float, kVec> acc = 0.0f;
        for (int c = 0; c < cat_dim; c += 2 * kVec) {
          esimd::simd<sycl::half, 2 * kVec> xh =
              esimd::block_load<sycl::half, 2 * kVec>(cat_s + c, kActProps);
          esimd::simd<sycl::half, 2 * kVec> wh =
              esimd::block_load<sycl::half, 2 * kVec>(wd_row + c, kWeightProps);
          acc += esimd::simd<float, kVec>(xh.select<kVec, 1>(0)) *
                 esimd::simd<float, kVec>(wh.select<kVec, 1>(0));
          acc += esimd::simd<float, kVec>(xh.select<kVec, 1>(kVec)) *
                 esimd::simd<float, kVec>(wh.select<kVec, 1>(kVec));
        }
        const float d_val = esimd::reduce<float>(acc, std::plus<>{});
        esimd::block_store<float, 1>(d_scratch + s * kRank + r, esimd::simd<float, 1>(d_val));
      });

  // Kernel 3a: multi-WG up-project + (1 - tanh(af))*x + tanh(ag)*msg across all 32 Xe-cores!
  q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), static_cast<size_t>(chunks)),
                        sycl::range<2>(1, 1)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int s = static_cast<int>(item.get_group(0));
        const int ch = static_cast<int>(item.get_group(1));
        const int c = ch * kVec;

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        const sycl::half* xs = (s == 0) ? x0 : ((s == 1) ? x1 : x2);
        sycl::half* dst = (s == 0) ? out0 : ((s == 1) ? out1 : out2);
        const sycl::half* msg_s = msg_scratch + static_cast<size_t>(s) * hidden;
        const sycl::half* wuf = w_up_forget + static_cast<size_t>(s * kRank) * hidden;
        const sycl::half* wug = w_up_gain + static_cast<size_t>(s * kRank) * hidden;

        const esimd::simd<float, kRank> dv =
            esimd::block_load<float, kRank>(d_scratch + s * kRank, kActProps);

        esimd::simd<float, kVec> af = 0.0f;
        esimd::simd<float, kVec> ag = 0.0f;
        for (int r = 0; r < kRank; r += 4) {
          const size_t o0 = static_cast<size_t>(r) * hidden + c;
          const size_t o1 = static_cast<size_t>(r + 1) * hidden + c;
          const size_t o2 = static_cast<size_t>(r + 2) * hidden + c;
          const size_t o3 = static_cast<size_t>(r + 3) * hidden + c;
          af +=
              static_cast<float>(dv[r]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wuf + o0, kWeightProps));
          ag +=
              static_cast<float>(dv[r]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wug + o0, kWeightProps));
          af +=
              static_cast<float>(dv[r + 1]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wuf + o1, kWeightProps));
          ag +=
              static_cast<float>(dv[r + 1]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wug + o1, kWeightProps));
          af +=
              static_cast<float>(dv[r + 2]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wuf + o2, kWeightProps));
          ag +=
              static_cast<float>(dv[r + 2]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wug + o2, kWeightProps));
          af +=
              static_cast<float>(dv[r + 3]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wuf + o3, kWeightProps));
          ag +=
              static_cast<float>(dv[r + 3]) *
              esimd::simd<float, kVec>(esimd::block_load<sycl::half, kVec>(wug + o3, kWeightProps));
        }
        const esimd::simd<float, kVec> xv = esimd::block_load<sycl::half, kVec>(xs + c, kActProps);
        const esimd::simd<float, kVec> mv =
            esimd::block_load<sycl::half, kVec>(msg_s + c, kActProps);
        const esimd::simd<float, kVec> merged = (1.0f - esimd_tanh(af)) * xv + esimd_tanh(ag) * mv;
        esimd::block_store<sycl::half, kVec>(dst + c, esimd::simd<sycl::half, kVec>(merged),
                                             kStoreProps);
      });

  // Kernel 3b: batched in-place RMSNorm(norm_w) across n_streams
  constexpr uint32_t kSlmSqBytes = kThreads * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_streams), kThreads),
                        sycl::range<2>(1, kThreads)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmSqBytes>();
        const int s = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));

        const float* nw = (s == 0) ? norm0 : ((s == 1) ? norm1 : norm2);
        if (nw == nullptr) return;
        sycl::half* dst = (s == 0) ? out0 : ((s == 1) ? out1 : out2);

        constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        float sq = 0.0f;
        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const esimd::simd<float, kVec> v =
              esimd::block_load<sycl::half, kVec>(dst + chunk * kVec, kActProps);
          sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(sq));
        esimd::barrier();

        const float tot_sq =
            esimd::reduce<float>(esimd::slm_block_load<float, kThreads>(0u), std::plus<>{});
        const float rms_in = tot_sq * inv_hidden + eps;
        float inv_rms = esimd::rsqrt(rms_in);
        inv_rms = inv_rms * (1.5f - 0.5f * rms_in * inv_rms * inv_rms);

        for (int chunk = lid; chunk < chunks; chunk += kThreads) {
          const int c = chunk * kVec;
          const esimd::simd<float, kVec> v =
              esimd::block_load<sycl::half, kVec>(dst + c, kActProps);
          const esimd::simd<float, kVec> wv = esimd::block_load<float, kVec>(nw + c, kActProps);
          esimd::block_store<sycl::half, kVec>(
              dst + c, esimd::simd<sycl::half, kVec>((v * inv_rms) * wv), kStoreProps);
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
  // Kernel 1: unbiased logits = router_weight @ x
  // Split-K=4 when hidden % 256 == 0 saturates all 32 Xe-cores (512 threads = 16/Xe-core).
  if ((hidden % 256) == 0) {
    constexpr int kExpertsPerWg = 4;
    constexpr int kSplitK = 4;
    constexpr int kLocal = kExpertsPerWg * kSplitK;  // 16
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
    const int num_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
    const int k_slice = hidden / kSplitK;  // 576 for hidden=2304 (9 * 64)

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
              constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
              constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;

              const sycl::half* w_row = router_weight + static_cast<size_t>(e) * hidden;
              const int k_begin = ks * k_slice;
              const int k_end = k_begin + k_slice;
              esimd::simd<float, 64> acc = 0.0f;
              int k = k_begin;
              for (; k + 256 <= k_end; k += 256) {
                const auto xh0 = esimd::block_load<sycl::half, 64>(x_tok + k, kActProps);
                const auto wh0 = esimd::block_load<sycl::half, 64>(w_row + k, kWeightProps);
                const auto xh1 = esimd::block_load<sycl::half, 64>(x_tok + k + 64, kActProps);
                const auto wh1 = esimd::block_load<sycl::half, 64>(w_row + k + 64, kWeightProps);
                const auto xh2 = esimd::block_load<sycl::half, 64>(x_tok + k + 128, kActProps);
                const auto wh2 = esimd::block_load<sycl::half, 64>(w_row + k + 128, kWeightProps);
                const auto xh3 = esimd::block_load<sycl::half, 64>(x_tok + k + 192, kActProps);
                const auto wh3 = esimd::block_load<sycl::half, 64>(w_row + k + 192, kWeightProps);
                acc += esimd::simd<float, 64>(xh0) * esimd::simd<float, 64>(wh0);
                acc += esimd::simd<float, 64>(xh1) * esimd::simd<float, 64>(wh1);
                acc += esimd::simd<float, 64>(xh2) * esimd::simd<float, 64>(wh2);
                acc += esimd::simd<float, 64>(xh3) * esimd::simd<float, 64>(wh3);
              }
              for (; k < k_end; k += 64) {
                const esimd::simd<float, 64> xv =
                    esimd::block_load<sycl::half, 64>(x_tok + k, kActProps);
                const esimd::simd<float, 64> wv =
                    esimd::block_load<sycl::half, 64>(w_row + k, kWeightProps);
                acc += xv * wv;
              }
              part = esimd::reduce<float>(acc, std::plus<>{});
            }
            esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                             esimd::simd<float, 1>(part));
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

                     constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached64;
                     constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;

                     const sycl::half* w_row = router_weight + static_cast<size_t>(e) * hidden;
                     esimd::simd<float, 64> acc = 0.0f;
                     for (int k = 0; k < hidden; k += 64) {
                       const esimd::simd<float, 64> xv =
                           esimd::block_load<sycl::half, 64>(x + k, kActProps);
                       const esimd::simd<float, 64> wv =
                           esimd::block_load<sycl::half, 64>(w_row + k, kWeightProps);
                       acc += xv * wv;
                     }
                     const float logit = esimd::reduce<float>(acc, std::plus<>{});
                     esimd::block_store<float, 1>(logits_scratch + e, esimd::simd<float, 1>(logit));
                   });
  }

  // Kernel 2: fast register-only top-k for num_experts == 128 && top_k == 8 (0 SLM!)
  if (num_experts == 128 && top_k == 8) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch_m)), sycl::range<1>(1)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int tok = static_cast<int>(item.get_group(0));
          const float* logits_tok = logits_scratch + static_cast<size_t>(tok) * 128u;
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;

          auto load_sig = [&](int base, esimd::simd<float, 32>& raw_out,
                              esimd::simd<float, 32>& bi_out) SYCL_ESIMD_FUNCTION {
            const esimd::simd<float, 32> lg =
                esimd::block_load<float, 32>(logits_tok + base, kLoadProps);
            const esimd::simd<float, 32> rb =
                (router_bias != nullptr)
                    ? esimd::block_load<float, 32>(router_bias + base, kLoadProps)
                    : esimd::simd<float, 32>(0.0f);
            raw_out = 1.0f / (1.0f + esimd::exp(-esimd::min(esimd::max(lg, -60.0f), 60.0f)));
            bi_out = raw_out + rb;
          };

          esimd::simd<float, 32> raw0, raw1, raw2, raw3;
          esimd::simd<float, 32> bi0, bi1, bi2, bi3;
          load_sig(0, raw0, bi0);
          load_sig(32, raw1, bi1);
          load_sig(64, raw2, bi2);
          load_sig(96, raw3, bi3);

          const esimd::simd<int32_t, 32> idx0(0, 1);
          const esimd::simd<int32_t, 32> idx1(32, 1);
          const esimd::simd<int32_t, 32> idx2(64, 1);
          const esimd::simd<int32_t, 32> idx3(96, 1);

          esimd::simd<int32_t, 8> sel_ids = 0;
          esimd::simd<float, 8> sel_raw = 0.0f;
          float topk_sum = 0.0f;

#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float m0 = esimd::hmax<float>(bi0);
            const float m1 = esimd::hmax<float>(bi1);
            const float m2 = esimd::hmax<float>(bi2);
            const float m3 = esimd::hmax<float>(bi3);

            int best_blk = 0;
            float best_bi = m0;
            if (m1 > best_bi) {
              best_bi = m1;
              best_blk = 1;
            }
            if (m2 > best_bi) {
              best_bi = m2;
              best_blk = 2;
            }
            if (m3 > best_bi) {
              best_bi = m3;
              best_blk = 3;
            }

            int32_t best_e = 0;
            float raw_val = 0.0f;
            if (best_blk == 0) {
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(idx0, bi0 == best_bi);
              best_e = esimd::hmin<int32_t>(masked);
              bi0.merge(-1e30f, idx0 == best_e);
              raw_val = static_cast<float>(raw0[best_e]);
            } else if (best_blk == 1) {
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(idx1, bi1 == best_bi);
              best_e = esimd::hmin<int32_t>(masked);
              bi1.merge(-1e30f, idx1 == best_e);
              raw_val = static_cast<float>(raw1[best_e - 32]);
            } else if (best_blk == 2) {
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(idx2, bi2 == best_bi);
              best_e = esimd::hmin<int32_t>(masked);
              bi2.merge(-1e30f, idx2 == best_e);
              raw_val = static_cast<float>(raw2[best_e - 64]);
            } else {
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(idx3, bi3 == best_bi);
              best_e = esimd::hmin<int32_t>(masked);
              bi3.merge(-1e30f, idx3 == best_e);
              raw_val = static_cast<float>(raw3[best_e - 96]);
            }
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
            k_eff = 8;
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

  // Kernel 2: raw = sigmoid(logit), bi = raw + bias, top-k by bi, weights from raw
  constexpr uint32_t kMaxExperts = 256u;
  constexpr uint32_t kMaxTopK = 16u;
  constexpr uint32_t kOffRaw = 0u;
  constexpr uint32_t kOffBi = kMaxExperts * sizeof(float);
  constexpr uint32_t kOffIds = 2u * kMaxExperts * sizeof(float);
  constexpr uint32_t kOffWts = kOffIds + kMaxTopK * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kOffWts + kMaxTopK * sizeof(float);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
      [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int padded_e = ((num_experts + 31) / 32) * 32;
        const int num_chunks = padded_e / 32;

        for (int c = 0; c < num_chunks; ++c) {
          const int base = c * 32;
          esimd::simd<float, 32> lg = -60.0f;
          esimd::simd<float, 32> rb = 0.0f;
          if (base + 32 <= num_experts) {
            lg = esimd::block_load<float, 32>(logits_scratch + base);
            if (router_bias != nullptr) {
              rb = esimd::block_load<float, 32>(router_bias + base);
            }
          } else {
            for (int i = 0; i < num_experts - base; ++i) {
              lg[i] = logits_scratch[base + i];
              if (router_bias != nullptr) rb[i] = router_bias[base + i];
            }
          }
          esimd::simd<float, 32> raw =
              1.0f / (1.0f + esimd::exp(-esimd::min(esimd::max(lg, -60.0f), 60.0f)));
          esimd::simd<float, 32> bi = raw + rb;
          if (base + 32 > num_experts) {
            esimd::simd<int32_t, 32> idx(base, 1);
            bi.merge(-1e30f, idx >= num_experts);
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
            const uint32_t off = kOffBi + static_cast<uint32_t>(c * 32) * sizeof(float);
            const esimd::simd<float, 32> v = esimd::slm_block_load<float, 32>(off);
            const float cm = esimd::hmax<float>(v);
            if (cm > best_bi) {
              best_bi = cm;
              esimd::simd<int32_t, 32> lane_idx(c * 32, 1);
              esimd::simd<int32_t, 32> masked = 1024;
              masked.merge(lane_idx, v == cm);
              best_e = esimd::hmin<int32_t>(masked);
            }
          }
          esimd::slm_block_store<float, 1>(kOffBi + static_cast<uint32_t>(best_e) * sizeof(float),
                                           esimd::simd<float, 1>(-1e30f));
          const float raw_val = esimd::slm_block_load<float, 1>(
              kOffRaw + static_cast<uint32_t>(best_e) * sizeof(float))[0];
          esimd::slm_block_store<int32_t, 1>(kOffIds + static_cast<uint32_t>(k) * sizeof(int32_t),
                                             esimd::simd<int32_t, 1>(best_e));
          esimd::slm_block_store<float, 1>(kOffWts + static_cast<uint32_t>(k) * sizeof(float),
                                           esimd::simd<float, 1>(raw_val));
          topk_sum += raw_val;
        }

        const float inv = route_scale / (topk_sum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
          out_expert_ids[k] = esimd::slm_block_load<int32_t, 1>(kOffIds + static_cast<uint32_t>(k) *
                                                                              sizeof(int32_t))[0];
          const float w = esimd::slm_block_load<float, 1>(kOffWts + static_cast<uint32_t>(k) *
                                                                        sizeof(float))[0];
          out_expert_weights[k] = w * inv;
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
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kSplitK = 3;                         // 18 k-groups / 3 = 6 groups exact!
  constexpr int kWgTiles = 4;
  constexpr int kLocal = kWgTiles * kSplitK;  // 12 threads/WG, 135 WGs -> 1620 threads!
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
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK;
        const int s = lid % kSplitK;
        const int linear_tile = wg_id * kWgTiles + local_t;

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
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

          const uint32_t* w_base = w_mat + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = s_mat + static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_base + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr = w_base + static_cast<size_t>(kg) * 256u;
            esimd::simd<float, kTileN> f0 = 0.0f;
            esimd::simd<float, kTileN> f1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;
                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                f0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                f1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                f0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                f1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
                f0 += (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                f1 += (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                f0 += (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                f1 += (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
              }
            }
            esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
                s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            acc += (f0 + f1) * sc;
          }
        }

        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kTileN * sizeof(float),
                                              acc);
        esimd::barrier();

        if (s == 0 && valid_tile) {
          esimd::simd<float, kTileN> sum = acc;
          const uint32_t base_off =
              static_cast<uint32_t>(local_t * kSplitK) * kTileN * sizeof(float);
#pragma unroll
          for (int ks = 1; ks < kSplitK; ++ks) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(ks) *
                                                                       kTileN * sizeof(float));
          }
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
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kSplitK = 6;                         // 24 k-groups / 6 = 4 groups exact!
  constexpr int kWgTiles = 2;
  constexpr int kLocal = kWgTiles * kSplitK;  // 12 threads/WG, 72 WGs -> 864 threads
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));
  constexpr float kInvSqrt5 = 0.4472135954999579f;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = q_dim / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK;
        const int s = lid % kSplitK;
        const int nt = wg_id * kWgTiles + local_t;

        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;

        esimd::simd<float, kTileN> acc = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

          const uint32_t* w_base = o_w + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = o_s + static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr = w_base + static_cast<size_t>(kg) * 256u;
            esimd::simd<float, kTileN> f0 = 0.0f;
            esimd::simd<float, kTileN> f1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;
                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                f0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                f1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                f0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                f1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
                f0 += (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                f1 += (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                f0 += (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                f1 += (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
              }
            }
            esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
                s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            acc += (f0 + f1) * sc;
          }
        }

        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kTileN * sizeof(float),
                                              acc);
        esimd::barrier();

        if (s == 0 && nt < num_n_tiles) {
          esimd::simd<float, kTileN> sum = acc;
          const uint32_t base_off =
              static_cast<uint32_t>(local_t * kSplitK) * kTileN * sizeof(float);
#pragma unroll
          for (int ks = 1; ks < kSplitK; ++ks) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(ks) *
                                                                       kTileN * sizeof(float));
          }

          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

          const int c = nt * kTileN;
          const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
          const int s0 = p & 15;
          const int s1 = (p - 1) & 15;
          const int s2 = (p - 2) & 15;
          const int s3 = (p - 3) & 15;

          const esimd::simd<sycl::half, kTileN> cur_h = sum;
          const esimd::simd<float, kTileN> cur = cur_h;
          const esimd::simd<float, kTileN> h1 =
              (p >= 1) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s1) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h2 =
              (p >= 2) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s2) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h3 =
              (p >= 3) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s3) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          esimd::block_store<sycl::half, kTileN>(ring + static_cast<size_t>(s0) * hidden + c, cur_h,
                                                 kStoreProps);

          const esimd::simd<float, kTileN> w0 =
              esimd::block_load<float, kTileN>(w_static + c, kLoadProps);
          const esimd::simd<float, kTileN> w1 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(hidden) + c, kLoadProps);
          const esimd::simd<float, kTileN> w2 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(2 * hidden) + c, kLoadProps);
          const esimd::simd<float, kTileN> w3 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(3 * hidden) + c, kLoadProps);

          esimd::simd<float, kTileN> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
          if (res_in != nullptr) {
            y += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(res_in + c, kLoadProps));
          }
          esimd::block_store<sycl::half, kTileN>(out + c, esimd::simd<sycl::half, kTileN>(y),
                                                 kStoreProps);
        }
      });
}

sycl::event launch_inkling_moe_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kExpertThreads = 8;
  constexpr int kWgTiles = 2;
  constexpr int kLocal = kWgTiles * kExpertThreads;  // 16 threads/WG, 72 WGs -> 1152 threads
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));
  constexpr float kInvSqrt5 = 0.4472135954999579f;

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
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kExpertThreads;
        const int e_tid = lid - local_nt * kExpertThreads;
        const int nt = wg_id * kWgTiles + local_nt;

        esimd::simd<float, kTileN> weighted_acc = 0.0f;
        if (nt < num_n_tiles) {
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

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
              const sycl::half* x_ptr = x_e + static_cast<size_t>(kg) * kGroup;
              const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u;

              esimd::simd<float, kTileN> grp_acc0 = 0.0f;
              esimd::simd<float, kTileN> grp_acc1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
                esimd::simd<float, 32> x_f =
                    esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                  esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;

                  grp_acc0 += (b0.bit_cast_view<float>() - 8388616.0f) *
                              static_cast<float>(x_f[sub * 8 + 0]);
                  grp_acc1 += (b4.bit_cast_view<float>() - 8388616.0f) *
                              static_cast<float>(x_f[sub * 8 + 4]);
                  grp_acc0 += (b1.bit_cast_view<float>() - 524296.0f) *
                              static_cast<float>(x_f[sub * 8 + 1]);
                  grp_acc1 += (b5.bit_cast_view<float>() - 524296.0f) *
                              static_cast<float>(x_f[sub * 8 + 5]);
                  grp_acc0 +=
                      (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
                  grp_acc1 +=
                      (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
                  grp_acc0 +=
                      (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
                  grp_acc1 +=
                      (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
                }
              }

              esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                  slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              exp_acc += (grp_acc0 + grp_acc1) * sf;
            }
            weighted_acc += exp_acc * rw;
          }
        }

        esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * kTileN * sizeof(float),
                                              weighted_acc);
        esimd::barrier();

        if (e_tid == 0 && nt < num_n_tiles) {
          esimd::simd<float, kTileN> sum = weighted_acc;
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kExpertThreads) * kTileN * sizeof(float);
#pragma unroll
          for (int t = 1; t < kExpertThreads; ++t) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                       kTileN * sizeof(float));
          }

          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

          const int c = nt * kTileN;
          const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
          const int s0 = p & 15;
          const int s1 = (p - 1) & 15;
          const int s2 = (p - 2) & 15;
          const int s3 = (p - 3) & 15;

          const esimd::simd<sycl::half, kTileN> cur_h = sum;
          const esimd::simd<float, kTileN> cur = cur_h;
          const esimd::simd<float, kTileN> h1 =
              (p >= 1) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s1) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h2 =
              (p >= 2) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s2) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h3 =
              (p >= 3) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s3) * hidden + c, kLoadProps))
                       : esimd::simd<float, kTileN>(0.0f);
          esimd::block_store<sycl::half, kTileN>(ring + static_cast<size_t>(s0) * hidden + c, cur_h,
                                                 kStoreProps);

          const esimd::simd<float, kTileN> w0 =
              esimd::block_load<float, kTileN>(w_static + c, kLoadProps);
          const esimd::simd<float, kTileN> w1 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(hidden) + c, kLoadProps);
          const esimd::simd<float, kTileN> w2 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(2 * hidden) + c, kLoadProps);
          const esimd::simd<float, kTileN> w3 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(3 * hidden) + c, kLoadProps);

          esimd::simd<float, kTileN> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
          if (res_in != nullptr) {
            y += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(res_in + c, kLoadProps));
          }
          esimd::block_store<sycl::half, kTileN>(out + c, esimd::simd<sycl::half, kTileN>(y),
                                                 kStoreProps);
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
  constexpr int kNumWgs = 64;
  constexpr int kThreads = 16;
  constexpr int kVec = 32;
  constexpr uint32_t kSlmBytes =
      static_cast<uint32_t>(kThreads) * (sizeof(float) + sizeof(int32_t));
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
  const bool do_softcap = (softcap > 0.0f);
  const bool write_f32 = (logits_f32_out != nullptr);
  const int total_elems = write_f32 ? active_vocab : argmax_vocab;

  // Stage 1: 64 WGs x 16 threads = 1024 threads streaming 32 FP16s/iter.
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kNumWgs * kThreads), sycl::range<1>(kThreads)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int gid = wg * kThreads + lid;
        constexpr int kStride = kNumWgs * kThreads * kVec;  // 32768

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
              const esimd::simd<float, kVec> taylor = u * (1.0f - (u * u) * (1.0f / 3.0f));
              t = esimd::merge(taylor, t, a < 1.0e-3f);
              v = softcap * t;
            }
            if (write_f32) {
              esimd::block_store<float, kVec>(logits_f32_out + base, v, kStoreProps);
            }
            if (base < argmax_vocab) {
              if (base + kVec > argmax_vocab) {
                esimd::simd<int32_t, kVec> idx(base, 1);
                v.merge(-1e30f, idx >= argmax_vocab);
              }
              const float cm = esimd::hmax<float>(v);
              if (cm > best_val) {
                best_val = cm;
                esimd::simd<int32_t, kVec> lane_idx(base, 1);
                esimd::simd<int32_t, kVec> masked = 0x7FFFFFFF;
                masked.merge(lane_idx, v == cm);
                best_idx = esimd::hmin<int32_t>(masked);
              }
            }
          } else {
            for (int i = base; i < total_elems; ++i) {
              float v = static_cast<float>(logits_f16[i]);
              if (do_softcap) {
                const float u = v * inv_cap;
                const float a = (u < 0.0f) ? -u : u;
                float t = 0.0f;
                if (a < 1.0e-3f) {
                  t = u * (1.0f - (u * u) * (1.0f / 3.0f));
                } else {
                  const float e = esimd::exp(-2.0f * a);
                  const float mag = (1.0f - e) / (1.0f + e);
                  t = (u < 0.0f) ? -mag : mag;
                }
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

        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(best_val));
        esimd::slm_block_store<int32_t, 1>(static_cast<uint32_t>(kThreads) * sizeof(float) +
                                               static_cast<uint32_t>(lid) * sizeof(int32_t),
                                           esimd::simd<int32_t, 1>(best_idx));
        esimd::barrier();

        if (lid == 0) {
          const auto vals = esimd::slm_block_load<float, kThreads>(0u);
          const auto idxs = esimd::slm_block_load<int32_t, kThreads>(
              static_cast<uint32_t>(kThreads) * sizeof(float));
          const float m = esimd::hmax<float>(vals);
          esimd::simd<int32_t, kThreads> masked = 0x7FFFFFFF;
          masked.merge(idxs, vals == m);
          const int32_t win_idx = esimd::hmin<int32_t>(masked);
          argmax_vals[wg] = m;
          argmax_idxs[wg] = win_idx;
        }
      });

  // Stage 2: 1-thread reduction across 64 WGs -> out_token[0]
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          const auto vals = esimd::block_load<float, kNumWgs>(argmax_vals);
                          const auto idxs = esimd::block_load<int32_t, kNumWgs>(argmax_idxs);
                          const float m = esimd::hmax<float>(vals);
                          esimd::simd<int32_t, kNumWgs> masked = 0x7FFFFFFF;
                          masked.merge(idxs, vals == m);
                          const int32_t best = esimd::hmin<int32_t>(masked);
                          out_token[0] = (draft_vocab_map != nullptr)
                                             ? static_cast<int32_t>(draft_vocab_map[best])
                                             : best;
                        });
}

// --- Batched Speculative Verify (M = 1..8) Kernels for Real Inkling-2-Mini ---

template <int kSplitK>
sycl::event launch_inkling_w4a16_batched_f32_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* qweight, const sycl::half* scales,
                                                  sycl::half* y, int m, int n, int k) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (kSplitK == 1) ? 16 : ((kSplitK == 3) ? 4 : ((kSplitK == 6) ? 2 : 4));
  constexpr int kLocal = kWgTiles * kSplitK;  // 12 or 16 threads/WG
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
        if constexpr (kSplitK > 1) {
          esimd::slm_init<kSlmBytes>();
        }
        const int pair_id = static_cast<int>(item.get_group(0));
        const int wg_id = static_cast<int>(item.get_group(1));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int local_t = lid / kSplitK;
        const int s = lid % kSplitK;
        const int nt = wg_id * kWgTiles + local_t;

        const int tok0 = pair_id * 2;
        const int tok1 = tok0 + 1;
        const bool has1 = (tok1 < m);

        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;

        esimd::simd<float, kTileN> acc0 = 0.0f;
        esimd::simd<float, kTileN> acc1 = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

          const sycl::half* x0_base = x + static_cast<size_t>(tok0) * static_cast<size_t>(k);
          const sycl::half* x1_base =
              x + static_cast<size_t>(has1 ? tok1 : tok0) * static_cast<size_t>(k);
          const uint32_t* w_base = qweight + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* s_base = scales + static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x0_ptr = x0_base + static_cast<size_t>(kg) * kGroup;
            const sycl::half* x1_ptr = x1_base + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr = w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> f0_a = 0.0f;
            esimd::simd<float, kTileN> f0_b = 0.0f;
            esimd::simd<float, kTileN> f1_a = 0.0f;
            esimd::simd<float, kTileN> f1_b = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> xf0 =
                  esimd::block_load<sycl::half, 32>(x0_ptr + chunk * 32, kActProps);
              esimd::simd<float, 32> xf1 =
                  has1 ? esimd::simd<float, 32>(
                             esimd::block_load<sycl::half, 32>(x1_ptr + chunk * 32, kActProps))
                       : esimd::simd<float, 32>(0.0f);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> w0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> w4 = b4.bit_cast_view<float>() - 8388616.0f;
                f0_a += w0 * static_cast<float>(xf0[sub * 8 + 0]);
                f0_b += w4 * static_cast<float>(xf0[sub * 8 + 4]);
                if (has1) {
                  f1_a += w0 * static_cast<float>(xf1[sub * 8 + 0]);
                  f1_b += w4 * static_cast<float>(xf1[sub * 8 + 4]);
                }

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> w1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> w5 = b5.bit_cast_view<float>() - 524296.0f;
                f0_a += w1 * static_cast<float>(xf0[sub * 8 + 1]);
                f0_b += w5 * static_cast<float>(xf0[sub * 8 + 5]);
                if (has1) {
                  f1_a += w1 * static_cast<float>(xf1[sub * 8 + 1]);
                  f1_b += w5 * static_cast<float>(xf1[sub * 8 + 5]);
                }

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> w2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> w6 = b6.bit_cast_view<float>() - 32776.0f;
                f0_a += w2 * static_cast<float>(xf0[sub * 8 + 2]);
                f0_b += w6 * static_cast<float>(xf0[sub * 8 + 6]);
                if (has1) {
                  f1_a += w2 * static_cast<float>(xf1[sub * 8 + 2]);
                  f1_b += w6 * static_cast<float>(xf1[sub * 8 + 6]);
                }

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> w3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> w7 = b7.bit_cast_view<float>() - 2056.0f;
                f0_a += w3 * static_cast<float>(xf0[sub * 8 + 3]);
                f0_b += w7 * static_cast<float>(xf0[sub * 8 + 7]);
                if (has1) {
                  f1_a += w3 * static_cast<float>(xf1[sub * 8 + 3]);
                  f1_b += w7 * static_cast<float>(xf1[sub * 8 + 7]);
                }
              }
            }

            esimd::simd<float, kTileN> sc = esimd::block_load<sycl::half, kTileN>(
                s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            acc0 += (f0_a + f0_b) * sc;
            if (has1) {
              acc1 += (f1_a + f1_b) * sc;
            }
          }
        }

        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        if constexpr (kSplitK == 1) {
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
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid * 2 * kTileN) * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, acc0);
          esimd::slm_block_store<float, kTileN>(my_off + kTileN * sizeof(float), acc1);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum0 = acc0;
            esimd::simd<float, kTileN> sum1 = acc1;
            const uint32_t base_off =
                static_cast<uint32_t>(local_t * kSplitK * 2 * kTileN) * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < kSplitK; ++ks) {
              const uint32_t off =
                  base_off + static_cast<uint32_t>(ks * 2 * kTileN) * sizeof(float);
              sum0 += esimd::slm_block_load<float, kTileN>(off);
              if (has1) {
                sum1 += esimd::slm_block_load<float, kTileN>(off + kTileN * sizeof(float));
              }
            }
            esimd::block_store<sycl::half, kTileN>(
                y + static_cast<size_t>(tok0) * static_cast<size_t>(n) + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(sum0), kStoreProps);
            if (has1) {
              esimd::block_store<sycl::half, kTileN>(
                  y + static_cast<size_t>(tok1) * static_cast<size_t>(n) + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sum1), kStoreProps);
            }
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
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kSplitK = 2;  // Matches M=1 launch_inkling_moe_gate_up_swiglu_impl<2>
  constexpr int kWgTiles = 8;
  constexpr int kLocal = kWgTiles * kSplitK;  // 16 threads/WG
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
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK;
        const int s = lid % kSplitK;
        const int linear_tile = wg_id * kWgTiles + local_t;

        bool valid = (linear_tile < total_tiles);
        int u = 0;
        int nt = 0;
        int32_t slot = -1;
        int32_t cnt = 0;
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

        esimd::simd<float, kTileN> gate_acc0 = 0.0f;
        esimd::simd<float, kTileN> up_acc0 = 0.0f;
        esimd::simd<float, kTileN> gate_acc1 = 0.0f;
        esimd::simd<float, kTileN> up_acc1 = 0.0f;

        if (valid) {
          constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadStream64;
          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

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
            const sycl::half* x0_ptr = x0_base + static_cast<size_t>(kg) * kGroup;
            const sycl::half* x1_ptr = x1_base + static_cast<size_t>(kg) * kGroup;
            const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g0 = 0.0f;
            esimd::simd<float, kTileN> g0_b = 0.0f;
            esimd::simd<float, kTileN> g1 = 0.0f;
            esimd::simd<float, kTileN> g1_b = 0.0f;
            esimd::simd<float, kTileN> u0 = 0.0f;
            esimd::simd<float, kTileN> u0_b = 0.0f;
            esimd::simd<float, kTileN> u1 = 0.0f;
            esimd::simd<float, kTileN> u1_b = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> gw64 =
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
              esimd::simd<uint32_t, 64> uw64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> xf0 =
                  esimd::block_load<sycl::half, 32>(x0_ptr + chunk * 32, kActProps);
              esimd::simd<float, 32> xf1 =
                  has1 ? esimd::simd<float, 32>(
                             esimd::block_load<sycl::half, 32>(x1_ptr + chunk * 32, kActProps))
                       : esimd::simd<float, 32>(0.0f);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = gw64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> w0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> w4 = b4.bit_cast_view<float>() - 8388616.0f;
                g0 += w0 * static_cast<float>(xf0[sub * 8 + 0]);
                g0_b += w4 * static_cast<float>(xf0[sub * 8 + 4]);
                if (has1) {
                  g1 += w0 * static_cast<float>(xf1[sub * 8 + 0]);
                  g1_b += w4 * static_cast<float>(xf1[sub * 8 + 4]);
                }

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> w1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> w5 = b5.bit_cast_view<float>() - 524296.0f;
                g0 += w1 * static_cast<float>(xf0[sub * 8 + 1]);
                g0_b += w5 * static_cast<float>(xf0[sub * 8 + 5]);
                if (has1) {
                  g1 += w1 * static_cast<float>(xf1[sub * 8 + 1]);
                  g1_b += w5 * static_cast<float>(xf1[sub * 8 + 5]);
                }

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> w2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> w6 = b6.bit_cast_view<float>() - 32776.0f;
                g0 += w2 * static_cast<float>(xf0[sub * 8 + 2]);
                g0_b += w6 * static_cast<float>(xf0[sub * 8 + 6]);
                if (has1) {
                  g1 += w2 * static_cast<float>(xf1[sub * 8 + 2]);
                  g1_b += w6 * static_cast<float>(xf1[sub * 8 + 6]);
                }

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> w3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> w7 = b7.bit_cast_view<float>() - 2056.0f;
                g0 += w3 * static_cast<float>(xf0[sub * 8 + 3]);
                g0_b += w7 * static_cast<float>(xf0[sub * 8 + 7]);
                if (has1) {
                  g1 += w3 * static_cast<float>(xf1[sub * 8 + 3]);
                  g1_b += w7 * static_cast<float>(xf1[sub * 8 + 7]);
                }
              }

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = uw64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> w0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> w4 = b4.bit_cast_view<float>() - 8388616.0f;
                u0 += w0 * static_cast<float>(xf0[sub * 8 + 0]);
                u0_b += w4 * static_cast<float>(xf0[sub * 8 + 4]);
                if (has1) {
                  u1 += w0 * static_cast<float>(xf1[sub * 8 + 0]);
                  u1_b += w4 * static_cast<float>(xf1[sub * 8 + 4]);
                }

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> w1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> w5 = b5.bit_cast_view<float>() - 524296.0f;
                u0 += w1 * static_cast<float>(xf0[sub * 8 + 1]);
                u0_b += w5 * static_cast<float>(xf0[sub * 8 + 5]);
                if (has1) {
                  u1 += w1 * static_cast<float>(xf1[sub * 8 + 1]);
                  u1_b += w5 * static_cast<float>(xf1[sub * 8 + 5]);
                }

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> w2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> w6 = b6.bit_cast_view<float>() - 32776.0f;
                u0 += w2 * static_cast<float>(xf0[sub * 8 + 2]);
                u0_b += w6 * static_cast<float>(xf0[sub * 8 + 6]);
                if (has1) {
                  u1 += w2 * static_cast<float>(xf1[sub * 8 + 2]);
                  u1_b += w6 * static_cast<float>(xf1[sub * 8 + 6]);
                }

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> w3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> w7 = b7.bit_cast_view<float>() - 2056.0f;
                u0 += w3 * static_cast<float>(xf0[sub * 8 + 3]);
                u0_b += w7 * static_cast<float>(xf0[sub * 8 + 7]);
                if (has1) {
                  u1 += w3 * static_cast<float>(xf1[sub * 8 + 3]);
                  u1_b += w7 * static_cast<float>(xf1[sub * 8 + 7]);
                }
              }
            }

            esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            gate_acc0 += (g0 + g0_b) * gs;
            up_acc0 += (u0 + u0_b) * us;
            if (has1) {
              gate_acc1 += (g1 + g1_b) * gs;
              up_acc1 += (u1 + u1_b) * us;
            }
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

          auto eval_swiglu = [&](esimd::simd<float, kTileN> gv,
                                 esimd::simd<float, kTileN> uv) SYCL_ESIMD_FUNCTION {
            esimd::simd<float, kTileN> sig =
                1.0f / (1.0f + esimd::exp(-esimd::min(esimd::max(gv, -60.0f), 60.0f)));
            esimd::simd<float, kTileN> g_cap =
                (gate_cap > 0.0f) ? esimd_softcap_vec(gv, gate_cap) : gv;
            esimd::simd<float, kTileN> u_cap = (up_cap > 0.0f) ? esimd_softcap_vec(uv, up_cap) : uv;
            return esimd::simd<sycl::half, kTileN>((g_cap * sig) * u_cap);
          };

          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(pair0) * inter + nt * kTileN,
              eval_swiglu(gate_acc0, up_acc0), kStoreProps);
          if (has1) {
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(pair1) * inter + nt * kTileN,
                eval_swiglu(gate_acc1, up_acc1), kStoreProps);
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
  const int total_wgs = b_count * 4;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int b = wg / 4;
        const int m = wg - b * 4;

        const float a0 = fuse_alpha[m * 4 + 0];
        const float a1 = fuse_alpha[m * 4 + 1];
        const float a2 = fuse_alpha[m * 4 + 2];
        const float a3 = fuse_alpha[m * 4 + 3];
        const float* nw = (m == 0) ? n0 : ((m == 1) ? n1 : ((m == 2) ? n2 : n3));

        const sycl::half* t0 = taps + (static_cast<size_t>(0 * tap_stride + b)) * hidden;
        const sycl::half* t1 = taps + (static_cast<size_t>(1 * tap_stride + b)) * hidden;
        const sycl::half* t2 = taps + (static_cast<size_t>(2 * tap_stride + b)) * hidden;
        const sycl::half* t3 = taps + (static_cast<size_t>(3 * tap_stride + b)) * hidden;

        float local_sq = 0.0f;
        for (int c = lid * 16; c < hidden; c += kLocal * 16) {
          esimd::simd<float, 16> v =
              a0 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t0 + c)) +
              a1 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t1 + c)) +
              a2 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t2 + c)) +
              a3 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t3 + c));
          local_sq += esimd::reduce<float>(v * v, std::plus<>{});
        }
        esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                         esimd::simd<float, 1>(local_sq));
        esimd::barrier();
        const auto partials = esimd::slm_block_load<float, kLocal>(0u);
        const float sum_sq = esimd::reduce<float>(partials, std::plus<>{});
        const float inv_rms = esimd::rsqrt(sum_sq / static_cast<float>(hidden) + eps);

        sycl::half* dst = (m == 3) ? (f_ring + static_cast<size_t>((pos_start + b) & 15) * hidden)
                                   : (out_mix + (static_cast<size_t>(m * b_count + b)) * hidden);
        for (int c = lid * 16; c < hidden; c += kLocal * 16) {
          esimd::simd<float, 16> v =
              a0 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t0 + c)) +
              a1 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t1 + c)) +
              a2 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t2 + c)) +
              a3 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t3 + c));
          esimd::simd<float, 16> w = esimd::block_load<float, 16>(nw + c);
          esimd::block_store<sycl::half, 16>(dst + c,
                                             esimd::simd<sycl::half, 16>(v * (inv_rms * w)));
        }
      });
}

sycl::event launch_inkling_dspark_store_ctx_kv(sycl::queue& q, const sycl::half* kv_in,
                                               const float* k_norm_ctx, const float* rope_cos,
                                               const float* rope_sin, sycl::half* k_cache,
                                               sycl::half* v_cache, int b_count, int n_kv,
                                               int head_dim, int cap, float eps, int pos_start) {
  const int kv_dim = n_kv * head_dim;
  const int half_d = head_dim / 2;  // 64
  const int total = b_count * n_kv;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int b = idx / n_kv;
        const int h = idx - b * n_kv;
        const int pos = pos_start + b;
        const int slot = pos % cap;

        const sycl::half* kp = kv_in + static_cast<size_t>(b) * (2 * kv_dim) + h * head_dim;
        const sycl::half* vp =
            kv_in + static_cast<size_t>(b) * (2 * kv_dim) + kv_dim + h * head_dim;
        sycl::half* k_dst = k_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
        sycl::half* v_dst = v_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

        // Store V directly (128 halfs = 2x64)
        esimd::block_store<sycl::half, 64>(v_dst, esimd::block_load<sycl::half, 64>(vp));
        esimd::block_store<sycl::half, 64>(v_dst + 64, esimd::block_load<sycl::half, 64>(vp + 64));

        // Per-head K RMSNorm + NeoX RoPE (pair i, i+64)
        esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(kp);
        esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(kp + 64);
        const float sum_sq = esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{});
        const float inv_rms = esimd::rsqrt(sum_sq / static_cast<float>(head_dim) + eps);
        const esimd::simd<float, 64> w0 = esimd::block_load<float, 64>(k_norm_ctx);
        const esimd::simd<float, 64> w1 = esimd::block_load<float, 64>(k_norm_ctx + 64);
        k0 = k0 * (inv_rms * w0);
        k1 = k1 * (inv_rms * w1);

        const esimd::simd<float, 64> cs =
            esimd::block_load<float, 64>(rope_cos + static_cast<size_t>(pos) * half_d);
        const esimd::simd<float, 64> sn =
            esimd::block_load<float, 64>(rope_sin + static_cast<size_t>(pos) * half_d);
        const esimd::simd<float, 64> r0 = k0 * cs - k1 * sn;
        const esimd::simd<float, 64> r1 = k0 * sn + k1 * cs;
        esimd::block_store<sycl::half, 64>(k_dst, esimd::simd<sycl::half, 64>(r0));
        esimd::block_store<sycl::half, 64>(k_dst + 64, esimd::simd<sycl::half, 64>(r1));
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
          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(lid) * sizeof(float),
                                           esimd::simd<float, 1>(local_sq));
          esimd::barrier();
          const auto partials = esimd::slm_block_load<float, kLocal>(0u);
          const float inv_rms = esimd::rsqrt(
              esimd::reduce<float>(partials, std::plus<>{}) / static_cast<float>(hidden) + eps);
          for (int c = lid * 16; c < hidden; c += kLocal * 16) {
            esimd::simd<float, 16> v = esimd::block_load<sycl::half, 16>(emb + c);
            esimd::simd<float, 16> w = esimd::block_load<float, 16>(embed_norm + c);
            esimd::block_store<sycl::half, 16>(dst + c,
                                               esimd::simd<sycl::half, 16>(v * (inv_rms * w)));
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
  const int q_dim = n_heads * head_dim;
  const int kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half_d = head_dim / 2;
  const int total_h = n_heads + n_kv;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * total_h),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / total_h;
        const int h = idx - r * total_h;
        const int pos = pos_start + r;
        const bool is_q = (h < n_heads);
        sycl::half* vec =
            is_q ? (qkv + static_cast<size_t>(r) * qkv_stride + h * head_dim)
                 : (qkv + static_cast<size_t>(r) * qkv_stride + q_dim + (h - n_heads) * head_dim);
        const float* nw = is_q ? q_norm : k_norm;

        esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(vec);
        esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(vec + 64);
        const float sum_sq = esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{});
        const float inv_rms = esimd::rsqrt(sum_sq / static_cast<float>(head_dim) + eps);
        const esimd::simd<float, 64> w0 = esimd::block_load<float, 64>(nw);
        const esimd::simd<float, 64> w1 = esimd::block_load<float, 64>(nw + 64);
        v0 = v0 * (inv_rms * w0);
        v1 = v1 * (inv_rms * w1);

        const esimd::simd<float, 64> cs =
            esimd::block_load<float, 64>(rope_cos + static_cast<size_t>(pos) * half_d);
        const esimd::simd<float, 64> sn =
            esimd::block_load<float, 64>(rope_sin + static_cast<size_t>(pos) * half_d);
        esimd::block_store<sycl::half, 64>(vec, esimd::simd<sycl::half, 64>(v0 * cs - v1 * sn));
        esimd::block_store<sycl::half, 64>(vec + 64,
                                           esimd::simd<sycl::half, 64>(v0 * sn + v1 * cs));
      });
}

sycl::event launch_inkling_dspark_attn(sycl::queue& q, const sycl::half* qkv,
                                       const sycl::half* k_cache, const sycl::half* v_cache,
                                       sycl::half* attn_out, int block_size, int n_heads, int n_kv,
                                       int head_dim, int cap, int max_win, int pos_start) {
  const int q_dim = n_heads * head_dim;
  const int kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int gqa_ratio = n_heads / n_kv;
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * n_heads),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / n_heads;
        const int h = idx - r * n_heads;
        const int kvh = h / gqa_ratio;

        const sycl::half* qp = qkv + static_cast<size_t>(r) * qkv_stride + h * head_dim;
        const esimd::simd<float, 64> q0 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp)) * kScale;
        const esimd::simd<float, 64> q1 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp + 64)) * kScale;

        float m_val = -1e30f;
        float d_val = 0.0f;
        esimd::simd<float, 64> o0 = 0.0f;
        esimd::simd<float, 64> o1 = 0.0f;

        auto attend_kv = [&](const sycl::half* kp, const sycl::half* vp) SYCL_ESIMD_FUNCTION {
          const esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(kp);
          const esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(kp + 64);
          const float score = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
          const float m_new = (score > m_val) ? score : m_val;
          const float alpha = esimd::exp(m_val - m_new);
          const float w = esimd::exp(score - m_new);
          d_val = d_val * alpha + w;
          m_val = m_new;
          const esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(vp);
          const esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(vp + 64);
          o0 = o0 * alpha + v0 * w;
          o1 = o1 * alpha + v1 * w;
        };

        // 1. Cached context KV [first .. pos_start - 1]
        const int first = (pos_start > max_win) ? (pos_start - max_win) : 0;
        for (int t = first; t < pos_start; ++t) {
          const int slot = t % cap;
          const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * head_dim;
          attend_kv(k_cache + off, v_cache + off);
        }

        // 2. Bidirectional block KV (all block_size rows)
        for (int w = 0; w < block_size; ++w) {
          const sycl::half* kp = qkv + static_cast<size_t>(w) * qkv_stride + q_dim + kvh * head_dim;
          const sycl::half* vp =
              qkv + static_cast<size_t>(w) * qkv_stride + q_dim + kv_dim + kvh * head_dim;
          attend_kv(kp, vp);
        }

        const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        sycl::half* out_p = attn_out + static_cast<size_t>(r) * q_dim + h * head_dim;
        esimd::block_store<sycl::half, 64>(out_p, esimd::simd<sycl::half, 64>(o0 * inv_d));
        esimd::block_store<sycl::half, 64>(out_p + 64, esimd::simd<sycl::half, 64>(o1 * inv_d));
      });
}

sycl::event launch_inkling_dspark_swiglu(sycl::queue& q, const sycl::half* gu, sycl::half* out,
                                         int block_size, int inter) {
  const int chunks = (block_size * inter) / 64;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(chunks)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(item.get_group(0));
        const int chunks_per_row = inter / 64;
        const int b = cid / chunks_per_row;
        const int j = (cid - b * chunks_per_row) * 64;
        const sycl::half* row = gu + static_cast<size_t>(b) * (2 * inter);
        const esimd::simd<float, 64> g = esimd::block_load<sycl::half, 64>(row + j);
        const esimd::simd<float, 64> u = esimd::block_load<sycl::half, 64>(row + inter + j);
        const esimd::simd<float, 64> gc = esimd::min(esimd::max(g, -60.0f), 60.0f);
        const esimd::simd<float, 64> sig = 1.0f / (1.0f + esimd::exp(-gc));
        esimd::block_store<sycl::half, 64>(out + static_cast<size_t>(b) * inter + j,
                                           esimd::simd<sycl::half, 64>((g * sig) * u));
      });
}

sycl::event launch_inkling_dspark_markov_pre(sycl::queue& q, const sycl::half* f_ring,
                                             const sycl::half* normed_h, const sycl::half* rnn_w_f,
                                             const sycl::half* rnn_w_h, float* c_f, float* c_h,
                                             float* state, int num_drafts, int hidden, int rank,
                                             int pos_start) {
  const int out_dim = 3 * rank;  // 768
  // Total WGs: out_dim (each computes c_f[r] and c_h[0..num_drafts-1, r], and zeroes state[r] if r < rank)
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        if (r < rank) {
          state[r] = 0.0f;
        }
        // c_f[r] = dot(rnn_w_f[r], f_prev)
        float acc_f = 0.0f;
        if (pos_start > 0) {
          const sycl::half* f_prev = f_ring + static_cast<size_t>((pos_start - 1) & 15) * hidden;
          const sycl::half* wf = rnn_w_f + static_cast<size_t>(r) * hidden;
          esimd::simd<float, 64> vsum = 0.0f;
          for (int k = 0; k < hidden; k += 64) {
            vsum += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wf + k)) *
                    esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(f_prev + k));
          }
          acc_f = esimd::reduce<float>(vsum, std::plus<>{});
        }
        c_f[r] = acc_f;

        // c_h[i, r] = dot(rnn_w_h[r], normed_h[i]) for i in 0..num_drafts-1
        const sycl::half* wh = rnn_w_h + static_cast<size_t>(r) * hidden;
        for (int i = 0; i < num_drafts; ++i) {
          const sycl::half* hi = normed_h + static_cast<size_t>(i) * hidden;
          esimd::simd<float, 64> vsum = 0.0f;
          for (int k = 0; k < hidden; k += 64) {
            vsum += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wh + k)) *
                    esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(hi + k));
          }
          c_h[static_cast<size_t>(i) * out_dim + r] = esimd::reduce<float>(vsum, std::plus<>{});
        }
      });
}

sycl::event launch_inkling_dspark_topk256_f16(sycl::queue& q, const sycl::half* base_logits_f16,
                                              float* cand_val, int32_t* cand_tok, int num_drafts,
                                              int vocab_stride, int argmax_vocab) {
  constexpr int kSlices = 32;
  constexpr int kPerSlice = 8;  // 32 * 8 = 256 candidates
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_drafts) * kSlices),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int d = wg / kSlices;
        const int s = wg - d * kSlices;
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
  const int out_dim = 3 * rank;  // 768
  // Kernel 1: raw_rnn[768] = rnn_bias + c_h_i + c_f + rnn_w_sp @ [state, w1[prev_tok]]
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        const int32_t prev_tok = prev_tok_dev[0];
        const sycl::half* w1_row = h_markov_w1 + static_cast<size_t>(prev_tok) * rank;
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

  // Kernel 2: update state[256] + compute lf = tanh(raw_rnn[512..767]) in-place at raw_rnn[512..767]
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rank / 64)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int c = static_cast<int>(item.get_group(0)) * 64;
        const esimd::simd<float, 64> g_in = esimd::block_load<float, 64>(raw_rnn + c);
        const esimd::simd<float, 64> c_in = esimd::block_load<float, 64>(raw_rnn + rank + c);
        const esimd::simd<float, 64> l_in = esimd::block_load<float, 64>(raw_rnn + 2 * rank + c);
        const esimd::simd<float, 64> st = esimd::block_load<float, 64>(state + c);

        const esimd::simd<float, 64> gate =
            1.0f / (1.0f + esimd::exp(-esimd::min(esimd::max(g_in, -60.0f), 60.0f)));
        const esimd::simd<float, 64> e2c =
            esimd::exp(2.0f * esimd::min(esimd::max(c_in, -20.0f), 20.0f));
        const esimd::simd<float, 64> cand = (e2c - 1.0f) / (e2c + 1.0f);
        esimd::block_store<float, 64>(state + c, gate * st + (1.0f - gate) * cand);

        const esimd::simd<float, 64> e2l =
            esimd::exp(2.0f * esimd::min(esimd::max(l_in, -20.0f), 20.0f));
        const esimd::simd<float, 64> lf = (e2l - 1.0f) / (e2l + 1.0f);
        esimd::block_store<float, 64>(raw_rnn + 2 * rank + c, lf);
      });

  // Kernel 3: delta_h[hidden] = hidden_out_w @ lf + hidden_out_b
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(hidden / 4)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r0 = static_cast<int>(item.get_group(0)) * 4;
        const float* lf = raw_rnn + 2 * rank;
        esimd::simd<float, 64> lf0 = esimd::block_load<float, 64>(lf);
        esimd::simd<float, 64> lf1 = esimd::block_load<float, 64>(lf + 64);
        esimd::simd<float, 64> lf2 = esimd::block_load<float, 64>(lf + 128);
        esimd::simd<float, 64> lf3 = esimd::block_load<float, 64>(lf + 192);
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
          const int r = r0 + dr;
          const sycl::half* wr = hidden_out_w + static_cast<size_t>(r) * rank;
          esimd::simd<float, 64> acc =
              esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr)) * lf0 +
              esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + 64)) * lf1 +
              esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + 128)) * lf2 +
              esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + 192)) * lf3;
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
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  const int num_kg = hidden / kGroup;

  // Kernel 1: 256 WGs (1 per candidate) compute cand_scores[k] = cand_val[k] + dot(lm_head[tok], delta_h)
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kInklingDsparkCands)),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int k = static_cast<int>(item.get_group(0));
        const int32_t tok = cand_tok[k];
        const int nt = tok >> 4;
        const int lane = tok & 15;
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
            const float n0 = static_cast<float>(static_cast<int>(p & 0xFu) - 8);
            const float n1 = static_cast<float>(static_cast<int>((p >> 4) & 0xFu) - 8);
            const float n2 = static_cast<float>(static_cast<int>((p >> 8) & 0xFu) - 8);
            const float n3 = static_cast<float>(static_cast<int>((p >> 12) & 0xFu) - 8);
            const float n4 = static_cast<float>(static_cast<int>((p >> 16) & 0xFu) - 8);
            const float n5 = static_cast<float>(static_cast<int>((p >> 20) & 0xFu) - 8);
            const float n6 = static_cast<float>(static_cast<int>((p >> 24) & 0xFu) - 8);
            const float n7 = static_cast<float>(static_cast<int>((p >> 28) & 0xFu) - 8);
            g_acc += n0 * static_cast<float>(xv[0]) + n1 * static_cast<float>(xv[1]) +
                     n2 * static_cast<float>(xv[2]) + n3 * static_cast<float>(xv[3]) +
                     n4 * static_cast<float>(xv[4]) + n5 * static_cast<float>(xv[5]) +
                     n6 * static_cast<float>(xv[6]) + n7 * static_cast<float>(xv[7]);
          }
          dot += g_acc * sc;
        }
        cand_scores[k] = cand_val[k] + dot;
      });

  // Kernel 2: 1 WG reduces 256 candidate scores -> argmax token ID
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
  constexpr int kTileN = 16;
  constexpr int kLocal = 16;
  constexpr float kInvSqrt5 = 0.4472135954999579f;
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

        const esimd::simd<float, kTileN> w0 =
            esimd::block_load<float, kTileN>(w_static + c, kLoadProps);
        const esimd::simd<float, kTileN> w1 = esimd::block_load<float, kTileN>(
            w_static + static_cast<size_t>(hidden) + c, kLoadProps);
        const esimd::simd<float, kTileN> w2 = esimd::block_load<float, kTileN>(
            w_static + static_cast<size_t>(2 * hidden) + c, kLoadProps);
        const esimd::simd<float, kTileN> w3 = esimd::block_load<float, kTileN>(
            w_static + static_cast<size_t>(3 * hidden) + c, kLoadProps);

        esimd::simd<float, kTileN> h1 =
            (pos_base >= 1)
                ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                      ring + static_cast<size_t>((pos_base - 1) & 15) * hidden + c, kLoadProps))
                : esimd::simd<float, kTileN>(0.0f);
        esimd::simd<float, kTileN> h2 =
            (pos_base >= 2)
                ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                      ring + static_cast<size_t>((pos_base - 2) & 15) * hidden + c, kLoadProps))
                : esimd::simd<float, kTileN>(0.0f);
        esimd::simd<float, kTileN> h3 =
            (pos_base >= 3)
                ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                      ring + static_cast<size_t>((pos_base - 3) & 15) * hidden + c, kLoadProps))
                : esimd::simd<float, kTileN>(0.0f);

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
