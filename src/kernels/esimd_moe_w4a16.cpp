#include "kernels/esimd_moe_w4a16.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

// Overflow-safe vectorized softcap: cap * tanh(v / cap) computed via native hardware exp.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_softcap16(esimd::simd<float, 16> v,
                                                                  float cap) {
  const esimd::simd<float, 16> z = v * (1.0f / cap);
  const esimd::simd<float, 16> az = esimd::abs(z);
  const esimd::simd<float, 16> e = esimd::exp(-2.0f * az);
  esimd::simd<float, 16> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, z < 0.0f);
  return t * cap;
}

// ---------------------------------------------------------------------------
// 2. Batched Active-Expert W4A16_G128 Fused Gate + Up + (Softcapped) SwiGLU
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_gate_up_swiglu_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* experts_qw,
                                                  const sycl::half* experts_sc,
                                                  const int32_t* active_expert_ids,
                                                  sycl::half* out_mid, int num_active, int inter,
                                                  int hidden, float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "MoE gate_up SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 32 (SK<=2) or 16 (SK>=4)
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
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightUncachedProps);
              esimd::simd<uint32_t, 64> uw64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightUncachedProps);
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
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            gate_acc += (g_f0 + g_f1) * gs;
            up_acc += (u_f0 + u_f1) * us;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (valid_tile && slot >= 0) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 2u * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + kTileN * sizeof(float), up_acc);
          esimd::barrier();

          if (s == 0 && valid_tile && slot >= 0) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_t * SPLIT_K) * 2u * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              const uint32_t off =
                  base_off + static_cast<uint32_t>(ks) * 2u * kTileN * sizeof(float);
              g_sum += esimd::slm_block_load<float, kTileN>(off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kTileN * sizeof(float));
            }
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 3. Batched Active-Expert W4A16_G128 Down-Projection + Weighted Accumulation
//    Single-kernel lock-free SLM reduction across active experts & SPLIT_K.
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_down_accum_impl(sycl::queue& q, const sycl::half* x_mid,
                                              const uint32_t* experts_qw,
                                              const sycl::half* experts_sc,
                                              const int32_t* active_expert_ids,
                                              const float* active_expert_weights, sycl::half* y,
                                              int num_active, int hidden, int inter,
                                              const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_accum SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;  // 8, 16, or 32
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;  // 16 (SK=1,2) or 32 (SK=4)
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kTileN * sizeof(float);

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
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid - local_nt * kThreadsPerTile;
        const int e_tid = rem / SPLIT_K;
        const int s = rem - e_tid * SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> weighted_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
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
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              const sycl::half* x_ptr = x_e + static_cast<size_t>(kg) * kGroup;
              const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u;

              esimd::simd<float, kTileN> grp_acc0 = 0.0f;
              esimd::simd<float, kTileN> grp_acc1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightUncachedProps);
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
                  slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              exp_acc += (grp_acc0 + grp_acc1) * sf;
            }
            weighted_acc += exp_acc * rw;
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
        esimd::slm_block_store<float, kTileN>(my_off, weighted_acc);
        esimd::barrier();

        if (rem == 0 && nt < num_n_tiles) {
          esimd::simd<float, kTileN> sum = weighted_acc;
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kThreadsPerTile) * kTileN * sizeof(float);
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                       kTileN * sizeof(float));
          }
          if (residual_add != nullptr) {
            sum += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kActProps));
          }
          esimd::block_store<sycl::half, kTileN>(y + nt * kTileN,
                                                 esimd::simd<sycl::half, kTileN>(sum));
        }
      });
}

// ---------------------------------------------------------------------------
// 3b. Batched Active-Expert W4A16_G128 Down-Projection + Fused 4-Stream HC Inject
//     Eliminates moe_out DRAM write/read and hc_dual_block_inject launch (M=1).
// ---------------------------------------------------------------------------
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> w4a16_g128_kgroup_dot16(const sycl::half* x_ptr,
                                                                          const uint32_t* w_ptr,
                                                                          const sycl::half* s_ptr) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  esimd::simd<float, kTileN> grp_acc0 = 0.0f;
  esimd::simd<float, kTileN> grp_acc1 = 0.0f;

  for (int chunk = 0; chunk < 4; ++chunk) {
    esimd::simd<uint32_t, 64> w64 =
        esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightUncachedProps);
    esimd::simd<float, 32> x_f = esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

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

      grp_acc0 += (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
      grp_acc1 += (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
      grp_acc0 += (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
      grp_acc1 += (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
      grp_acc0 += (b2.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 2]);
      grp_acc1 += (b6.bit_cast_view<float>() - 32776.0f) * static_cast<float>(x_f[sub * 8 + 6]);
      grp_acc0 += (b3.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 3]);
      grp_acc1 += (b7.bit_cast_view<float>() - 2056.0f) * static_cast<float>(x_f[sub * 8 + 7]);
    }
  }

  esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(s_ptr, kScaleProps);
  return (grp_acc0 + grp_acc1) * sf;
}

template <int SPLIT_K>
inline sycl::event launch_moe_down_accum_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* x_hc, const float* mlp_post,
    const sycl::half* shared_out, const float* sh_post, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_active, int hidden,
    int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_accum_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;  // 8, 16, or 32
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;  // 16 (SK=1,2) or 32 (SK=4)
  constexpr int kShSlots = 4;                         // 4-way K-group split for folded shared_dn
  constexpr uint32_t kMoeSlmBytes = static_cast<uint32_t>(kLocal) * kTileN * sizeof(float);
  constexpr uint32_t kShSlmBytes =
      static_cast<uint32_t>(kWgTiles * kShSlots) * kTileN * sizeof(float);
  constexpr uint32_t kSlmBytes = kMoeSlmBytes + kShSlmBytes;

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
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid - local_nt * kThreadsPerTile;
        const int e_tid = rem / SPLIT_K;
        const int s = rem - e_tid * SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> weighted_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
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
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              exp_acc +=
                  w4a16_g128_kgroup_dot16(x_e + static_cast<size_t>(kg) * kGroup,
                                          slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                                          slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN);
            }
            weighted_acc += exp_acc * rw;
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
        esimd::slm_block_store<float, kTileN>(my_off, weighted_acc);

        const bool has_fused_sh = (shared_mid != nullptr && shared_dn_qw != nullptr &&
                                   shared_dn_sc != nullptr && sh_post != nullptr);
        if (has_fused_sh && nt < num_n_tiles && rem < kShSlots) {
          esimd::simd<float, kTileN> sh_acc = 0.0f;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = rem; kg < num_k_groups; kg += kShSlots) {
            sh_acc += w4a16_g128_kgroup_dot16(
                shared_mid + static_cast<size_t>(kg) * kGroup,
                shared_dn_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                shared_dn_sc + tile_s_base + static_cast<size_t>(kg) * kTileN);
          }
          const uint32_t sh_off = kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots + rem) *
                                                     kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(sh_off, sh_acc);
        }

        esimd::barrier();

        if (rem == 0 && nt < num_n_tiles) {
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kThreadsPerTile) * kTileN * sizeof(float);
          esimd::simd<float, kTileN> sum = esimd::slm_block_load<float, kTileN>(base_off);
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                       kTileN * sizeof(float));
          }
          const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(mlp_post, kMetaProps);
          const bool has_sh = has_fused_sh || (shared_out != nullptr && sh_post != nullptr);
          esimd::simd<float, kTileN> sh_v = 0.0f;
          esimd::simd<float, 4> sp = 0.0f;
          if (has_fused_sh) {
            const uint32_t sh_base =
                kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots) * kTileN * sizeof(float);
            sh_v = esimd::slm_block_load<float, kTileN>(sh_base);
            const int sh_red = (num_k_groups < kShSlots) ? num_k_groups : kShSlots;
            for (int t = 1; t < sh_red; ++t) {
              sh_v += esimd::slm_block_load<float, kTileN>(sh_base + static_cast<uint32_t>(t) *
                                                                         kTileN * sizeof(float));
            }
            sp = esimd::block_load<float, 4>(sh_post, kMetaProps);
          } else if (has_sh) {
            sh_v = esimd::block_load<sycl::half, kTileN>(shared_out + nt * kTileN, kActProps);
            sp = esimd::block_load<float, 4>(sh_post, kMetaProps);
          }
          const size_t h_stride = static_cast<size_t>(hidden);
          sycl::half* base = x_hc + nt * kTileN;
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            sycl::half* p = base + static_cast<size_t>(st) * h_stride;
            esimd::simd<float, kTileN> xs = esimd::block_load<sycl::half, kTileN>(p, kActProps);
            xs += static_cast<float>(mp[st]) * sum;
            if (has_sh) {
              xs += static_cast<float>(sp[st]) * sh_v;
            }
            esimd::block_store<sycl::half, kTileN>(p, esimd::simd<sycl::half, kTileN>(xs),
                                                   kStoreProps);
          }
        }
      });
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Fused Router GEMV + Bias + Softmax/Sigmoid + Route Scale + Top-K
// ---------------------------------------------------------------------------
namespace {}  // namespace

sycl::event launch_moe_w4a16_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw,
                                            const sycl::half* experts_sc,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int num_kg = hidden / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    // Prefer largest even divisor in {8, 4, 2, 1} to avoid K-group tail imbalance.
    if ((num_kg % 8) == 0) {
      sk = 8;
    } else if ((num_kg % 4) == 0) {
      sk = 4;
    } else {
      sk = 1;
    }
  }
  if (sk > 8) sk = 8;
  while (sk > 1 && num_kg < sk) sk /= 2;

  const bool use_softcap = (gate_cap > 0.0f) || (up_cap > 0.0f);
  if (use_softcap) {
    switch (sk) {
      case 1:
        return launch_moe_gate_up_swiglu_impl<1, true>(q, x, experts_qw, experts_sc,
                                                       active_expert_ids, out_mid, num_active,
                                                       inter, hidden, gate_cap, up_cap);
      case 4:
        return launch_moe_gate_up_swiglu_impl<4, true>(q, x, experts_qw, experts_sc,
                                                       active_expert_ids, out_mid, num_active,
                                                       inter, hidden, gate_cap, up_cap);
      default:
        return launch_moe_gate_up_swiglu_impl<8, true>(q, x, experts_qw, experts_sc,
                                                       active_expert_ids, out_mid, num_active,
                                                       inter, hidden, gate_cap, up_cap);
    }
  }
  switch (sk) {
    case 1:
      return launch_moe_gate_up_swiglu_impl<1, false>(q, x, experts_qw, experts_sc,
                                                      active_expert_ids, out_mid, num_active, inter,
                                                      hidden, gate_cap, up_cap);
    case 4:
      return launch_moe_gate_up_swiglu_impl<4, false>(q, x, experts_qw, experts_sc,
                                                      active_expert_ids, out_mid, num_active, inter,
                                                      hidden, gate_cap, up_cap);
    default:
      return launch_moe_gate_up_swiglu_impl<8, false>(q, x, experts_qw, experts_sc,
                                                      active_expert_ids, out_mid, num_active, inter,
                                                      hidden, gate_cap, up_cap);
  }
}

sycl::event launch_moe_w4a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  const int num_kg = inter / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    sk = ((num_kg % 2) == 0) ? 2 : 1;
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  switch (sk) {
    case 1:
      return launch_moe_down_accum_impl<1>(q, x_mid, experts_qw, experts_sc, active_expert_ids,
                                           active_expert_weights, y, num_active, hidden, inter,
                                           residual_add);
    case 2:
      return launch_moe_down_accum_impl<2>(q, x_mid, experts_qw, experts_sc, active_expert_ids,
                                           active_expert_weights, y, num_active, hidden, inter,
                                           residual_add);
    default:
      return launch_moe_down_accum_impl<4>(q, x_mid, experts_qw, experts_sc, active_expert_ids,
                                           active_expert_weights, y, num_active, hidden, inter,
                                           residual_add);
  }
}

sycl::event launch_moe_w4a16_down_accum_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* x_hc, const float* mlp_post,
    const sycl::half* shared_out, const float* sh_post, int num_active, int hidden, int inter,
    int split_k, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc) {
  const int num_kg = inter / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    sk = ((num_kg % 2) == 0) ? 2 : 1;
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  switch (sk) {
    case 1:
      return launch_moe_down_accum_hc_inject_impl<1>(
          q, x_mid, experts_qw, experts_sc, active_expert_ids, active_expert_weights, x_hc,
          mlp_post, shared_out, sh_post, shared_mid, shared_dn_qw, shared_dn_sc, num_active, hidden,
          inter);
    case 2:
      return launch_moe_down_accum_hc_inject_impl<2>(
          q, x_mid, experts_qw, experts_sc, active_expert_ids, active_expert_weights, x_hc,
          mlp_post, shared_out, sh_post, shared_mid, shared_dn_qw, shared_dn_sc, num_active, hidden,
          inter);
    default:
      return launch_moe_down_accum_hc_inject_impl<4>(
          q, x_mid, experts_qw, experts_sc, active_expert_ids, active_expert_weights, x_hc,
          mlp_post, shared_out, sh_post, shared_mid, shared_dn_qw, shared_dn_sc, num_active, hidden,
          inter);
  }
}

// ---------------------------------------------------------------------------
// 5. Grouped Multi-Token W4A16_G128 Gate + Up + SwiGLU (Speculative Verify)
//    Loads each unique hot expert's weights ONCE per up-to-4 routed tokens
//    with SPLIT_K SLM reduction and paired 2x256B LSC block loads (0 B spill).
// ---------------------------------------------------------------------------
template <int BN>
SYCL_ESIMD_FUNCTION inline void w4a16_g128_gate_up_range_ntok(
    const sycl::half* x, int hidden, int32_t tok0, int32_t tok1, int32_t tok2, int32_t tok3,
    const uint32_t* slot_qw, const sycl::half* slot_sc, size_t gate_w_base, size_t up_w_base,
    size_t gate_s_base, size_t up_s_base, int kg_begin, int kg_end,
    esimd::simd<float, BN * 16>& out_g, esimd::simd<float, BN * 16>& out_u) {
  static_assert(BN >= 1 && BN <= 4, "BN must be 1..4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  const sycl::half* x_p0 = x + static_cast<size_t>(tok0) * hidden;
  const sycl::half* x_p1 = x + static_cast<size_t>(tok1) * hidden;
  const sycl::half* x_p2 = x + static_cast<size_t>(tok2) * hidden;
  const sycl::half* x_p3 = x + static_cast<size_t>(tok3) * hidden;
  out_g = 0.0f;
  out_u = 0.0f;

  for (int kg = kg_begin; kg < kg_end; ++kg) {
    const size_t kg_off = static_cast<size_t>(kg) * kGroup;
    const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
    const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * 256u;
    const esimd::simd<sycl::half, kTileN> gs_h = esimd::block_load<sycl::half, kTileN>(
        slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
    const esimd::simd<sycl::half, kTileN> us_h = esimd::block_load<sycl::half, kTileN>(
        slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

    esimd::simd<float, BN * kTileN> ga = 0.0f;
    esimd::simd<float, BN * kTileN> gb = 0.0f;
    esimd::simd<float, BN * kTileN> ua = 0.0f;
    esimd::simd<float, BN * kTileN> ub = 0.0f;

    for (int chunk = 0; chunk < 4; ++chunk) {
      const size_t c_off = kg_off + static_cast<size_t>(chunk) * 32u;
      esimd::simd<uint32_t, 64> gw64 =
          esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightUncachedProps);
      esimd::simd<uint32_t, 64> uw64 =
          esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightUncachedProps);
      esimd::simd<sycl::half, BN * 32> xh;
      xh.template select<32, 1>(0) = esimd::block_load<sycl::half, 32>(x_p0 + c_off, kActProps);
      if constexpr (BN > 1) {
        xh.template select<32, 1>(32) = esimd::block_load<sycl::half, 32>(x_p1 + c_off, kActProps);
      }
      if constexpr (BN > 2) {
        xh.template select<32, 1>(64) = esimd::block_load<sycl::half, 32>(x_p2 + c_off, kActProps);
      }
      if constexpr (BN > 3) {
        xh.template select<32, 1>(96) = esimd::block_load<sycl::half, 32>(x_p3 + c_off, kActProps);
      }

      auto accum_w64 = [&](esimd::simd<uint32_t, 64>& w64, esimd::simd<float, BN * kTileN>& acc_a,
                           esimd::simd<float, BN * kTileN>& acc_b) SYCL_ESIMD_FUNCTION {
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

          const esimd::simd<float, kTileN> w0 = b0.bit_cast_view<float>() - 8388616.0f;
          const esimd::simd<float, kTileN> w4 = b4.bit_cast_view<float>() - 8388616.0f;
          const esimd::simd<float, kTileN> w1 = b1.bit_cast_view<float>() - 524296.0f;
          const esimd::simd<float, kTileN> w5 = b5.bit_cast_view<float>() - 524296.0f;
          const esimd::simd<float, kTileN> w2 = b2.bit_cast_view<float>() - 32776.0f;
          const esimd::simd<float, kTileN> w6 = b6.bit_cast_view<float>() - 32776.0f;
          const esimd::simd<float, kTileN> w3 = b3.bit_cast_view<float>() - 2056.0f;
          const esimd::simd<float, kTileN> w7 = b7.bit_cast_view<float>() - 2056.0f;

#pragma unroll
          for (int r = 0; r < BN; ++r) {
            const esimd::simd<float, 8> xf = xh.template select<8, 1>(r * 32 + sub * 8);
            auto a_r = acc_a.template select<kTileN, 1>(r * kTileN);
            auto b_r = acc_b.template select<kTileN, 1>(r * kTileN);
            a_r += w0 * static_cast<float>(xf[0]);
            b_r += w4 * static_cast<float>(xf[4]);
            a_r += w1 * static_cast<float>(xf[1]);
            b_r += w5 * static_cast<float>(xf[5]);
            a_r += w2 * static_cast<float>(xf[2]);
            b_r += w6 * static_cast<float>(xf[6]);
            a_r += w3 * static_cast<float>(xf[3]);
            b_r += w7 * static_cast<float>(xf[7]);
          }
        }
      };

      accum_w64(gw64, ga, gb);
      accum_w64(uw64, ua, ub);
    }

    const esimd::simd<float, kTileN> gs = gs_h;
    const esimd::simd<float, kTileN> us = us_h;
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      out_g.template select<kTileN, 1>(r * kTileN) +=
          (ga.template select<kTileN, 1>(r * kTileN) + gb.template select<kTileN, 1>(r * kTileN)) *
          gs;
      out_u.template select<kTileN, 1>(r * kTileN) +=
          (ua.template select<kTileN, 1>(r * kTileN) + ub.template select<kTileN, 1>(r * kTileN)) *
          us;
    }
  }
}

template <bool SOFTCAP>
SYCL_ESIMD_FUNCTION inline void run_w4_gate_up_xmx_bundle(
    const sycl::half* x, const uint32_t* slot_qw, const sycl::half* slot_sc,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    const esimd::simd<int32_t, 8>& bundle_g, const esimd::simd<int32_t, 8>& bundle_pref, int n_grp,
    int total_toks, int base_in_g, int group_stride, int lid, int wg_in_b, int num_tiles,
    int num_k_groups, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = 4;

  const int nt_wg_base = wg_in_b * kWgTiles;
  if (nt_wg_base >= num_tiles) return;

  auto lookup_tok_off = [&](int pos) SYCL_ESIMD_FUNCTION -> uint32_t {
    if (pos >= total_toks) pos = 0;
    int gk = 0;
    for (int k = 1; k < n_grp; ++k) {
      if (pos >= bundle_pref[k]) gk = k;
    }
    const int in_g = base_in_g + (pos - bundle_pref[gk]);
    const int32_t tid =
        group_tok_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                      static_cast<size_t>(in_g)];
    return static_cast<uint32_t>(tid) * static_cast<uint32_t>(hidden);
  };

  auto emit_swiglu_row = [&](int my_nt, int pos, esimd::simd<float, kTileN> g_sum,
                             esimd::simd<float, kTileN> u_sum) SYCL_ESIMD_FUNCTION {
    int gk = 0;
    for (int k = 1; k < n_grp; ++k) {
      if (pos >= bundle_pref[k]) gk = k;
    }
    const int in_g = base_in_g + (pos - bundle_pref[gk]);
    const int32_t pair_id =
        group_pair_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                       static_cast<size_t>(in_g)];
    if constexpr (SOFTCAP) {
      if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
      if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
    }
    const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
    esimd::block_store<sycl::half, kTileN>(
        out_mid + static_cast<size_t>(pair_id) * inter + my_nt * kTileN,
        esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
  };

  const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
  esimd::simd<float, 64> g0_0 = 0.0f, g0_1 = 0.0f, g1_0 = 0.0f, g1_1 = 0.0f;
  esimd::simd<float, 64> u0_0 = 0.0f, u0_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

  if ((num_k_groups & 1) == 0 && num_k_groups >= 2 && total_toks <= 16) {
    const int tk = lid >> 3;      // 0..1 (SK=2)
    const int sub_lid = lid & 7;  // 0..7
    const int tm = sub_lid >> 2;  // 0..1 (8 rows/thread, BM=16)
    const int tn = sub_lid & 3;   // 0..3 (4 inter-tiles)
    const int my_nt = nt_wg_base + tn;

    const uint32_t r0_off = lookup_tok_off(sub_lid * 2 + 0);
    const uint32_t r1_off = lookup_tok_off(sub_lid * 2 + 1);

    const int unpack_wt = 2 * nt_wg_base + sub_lid;
    const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
    const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * 256u;
    const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kTileN;

    const uint32_t a_store_off = static_cast<uint32_t>(lid) * 64u;
    const uint32_t a_load_off = static_cast<uint32_t>(tk * 2 + tm) * 256u;
    const uint32_t b_tk_base = 2048u + static_cast<uint32_t>(tk) * 4096u;
    const uint32_t u_b_base = b_tk_base + static_cast<uint32_t>(sub_lid) * 512u;

    const int kg_begin = (tk * num_k_groups) >> 1;
    const int kg_end = ((tk + 1) * num_k_groups) >> 1;

#pragma nounroll
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
          slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
      const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * 256u;

#pragma nounroll
      for (int kstep = 0; kstep < 8; ++kstep) {
        const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + kstep * 16);

        esimd::simd<sycl::half, 32> a_32;
        a_32.select<16, 1>(0) = esimd::block_load<sycl::half, 16>(x + (r0_off + k_off), kActProps);
        a_32.select<16, 1>(16) = esimd::block_load<sycl::half, 16>(x + (r1_off + k_off), kActProps);
        esimd::slm_block_store<sycl::half, 32>(a_store_off, a_32);

        esimd::simd<uint32_t, 32> w32 =
            esimd::block_load<uint32_t, 32>(w_kg + kstep * 32, kWeightCachedProps);
#pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
          esimd::simd<uint32_t, 32> b0_h, b1_h;
          unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(hd * 16), kBias, scale_h, b0_h, b1_h);
          esimd::slm_block_store<uint32_t, 32>(u_b_base + static_cast<uint32_t>(hd) * 128u, b0_h);
          esimd::slm_block_store<uint32_t, 32>(u_b_base + 256u + static_cast<uint32_t>(hd) * 128u,
                                               b1_h);
        }
        esimd::barrier();

        esimd::simd<sycl::half, 128> A = esimd::slm_block_load<sycl::half, 128>(a_load_off);
        const uint32_t bg_off = b_tk_base + static_cast<uint32_t>((2 * tn) * 512);
        esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(bg_off);
        esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(bg_off + 256u);
        g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A);
        g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A);

        const uint32_t bu_off = b_tk_base + static_cast<uint32_t>((2 * tn + 1) * 512);
        B0 = esimd::slm_block_load<sycl::half, 128>(bu_off);
        B1 = esimd::slm_block_load<sycl::half, 128>(bu_off + 256u);
        u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A);
        u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A);
        esimd::barrier();
      }
    }

    for (int half_r = 0; half_r < 2; ++half_r) {
      const uint32_t my_red_base = static_cast<uint32_t>(lid) * 512u;
#pragma unroll
      for (int r4 = 0; r4 < 4; ++r4) {
        const int r = half_r * 4 + r4;
        esimd::simd<float, kTileN> g_part, u_part;
        g_part.select<8, 1>(0) = g0_0.select<8, 1>(r * 8);
        g_part.select<8, 1>(8) = g0_1.select<8, 1>(r * 8);
        u_part.select<8, 1>(0) = u0_0.select<8, 1>(r * 8);
        u_part.select<8, 1>(8) = u0_1.select<8, 1>(r * 8);
        esimd::slm_block_store<float, kTileN>(my_red_base + static_cast<uint32_t>(r4) * 128u,
                                              g_part);
        esimd::slm_block_store<float, kTileN>(my_red_base + static_cast<uint32_t>(r4) * 128u + 64u,
                                              u_part);
      }
      esimd::barrier();

      if (my_nt < num_tiles) {
        for (int r4 = tk; r4 < 4; r4 += 2) {
          const int pos = tm * 8 + half_r * 4 + r4;
          if (pos < total_toks) {
            const uint32_t row_off = static_cast<uint32_t>(r4) * 128u;
            const uint32_t s0 = static_cast<uint32_t>(sub_lid) * 512u + row_off;
            const uint32_t s1 = static_cast<uint32_t>(8 + sub_lid) * 512u + row_off;
            esimd::simd<float, kTileN> g_sum =
                esimd::slm_block_load<float, kTileN>(s0) + esimd::slm_block_load<float, kTileN>(s1);
            esimd::simd<float, kTileN> u_sum = esimd::slm_block_load<float, kTileN>(s0 + 64u) +
                                               esimd::slm_block_load<float, kTileN>(s1 + 64u);
            emit_swiglu_row(my_nt, pos, g_sum, u_sum);
          }
        }
      }
      if (half_r == 0) {
        esimd::barrier();
      }
    }
    return;
  }

  const int tm = lid >> 2;    // 0..3 (8 rows in [0..31] + 8 rows in [32..63])
  const int tn = lid & 3;     // 0..3 (4 inter-tiles)
  const int u_wt = lid >> 1;  // 0..7 (8 weight tiles)
  const int u_ks = lid & 1;   // 0..1 (2 ksteps in BK=32)
  const int my_nt = nt_wg_base + tn;

  const uint32_t r0_off = lookup_tok_off(lid * 4 + 0);
  const uint32_t r1_off = lookup_tok_off(lid * 4 + 1);
  const uint32_t r2_off = lookup_tok_off(lid * 4 + 2);
  const uint32_t r3_off = lookup_tok_off(lid * 4 + 3);
  const bool need_a_load = (lid * 4 < total_toks);

  const int unpack_wt = 2 * nt_wg_base + u_wt;
  const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
  const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * 256u;
  const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kTileN;

  const uint32_t u_b0_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
  const uint32_t u_b1_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 1) * 256);
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

#pragma nounroll
  for (int kg = 0; kg < num_k_groups; ++kg) {
    const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
        slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
    const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * 256u;

#pragma nounroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + chunk * 32);

      esimd::simd<uint32_t, 32> w32 =
          esimd::block_load<uint32_t, 32>(w_kg + chunk * 64 + u_ks * 32, kWeightCachedProps);

      if (need_a_load) {
        esimd::simd<sycl::half, 32> xr0 =
            esimd::block_load<sycl::half, 32>(x + (r0_off + k_off), kActProps);
        esimd::simd<sycl::half, 32> xr1 =
            esimd::block_load<sycl::half, 32>(x + (r1_off + k_off), kActProps);
        esimd::simd<sycl::half, 32> xr2 =
            esimd::block_load<sycl::half, 32>(x + (r2_off + k_off), kActProps);
        esimd::simd<sycl::half, 32> xr3 =
            esimd::block_load<sycl::half, 32>(x + (r3_off + k_off), kActProps);

        esimd::simd<sycl::half, 64> a_ks0, a_ks1;
        a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
        a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
        a_ks0.select<16, 1>(32) = xr2.select<16, 1>(0);
        a_ks0.select<16, 1>(48) = xr3.select<16, 1>(0);
        a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
        a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
        a_ks1.select<16, 1>(32) = xr2.select<16, 1>(16);
        a_ks1.select<16, 1>(48) = xr3.select<16, 1>(16);
        esimd::slm_block_store<sycl::half, 64>(a_slm_rel, a_ks0);
        esimd::slm_block_store<sycl::half, 64>(2048u + a_slm_rel, a_ks1);
      }

#pragma unroll
      for (int hd = 0; hd < 2; ++hd) {
        esimd::simd<uint32_t, 32> b0_h, b1_h;
        unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(hd * 16), kBias, scale_h, b0_h, b1_h);
        esimd::slm_block_store<uint32_t, 32>(u_b0_off + static_cast<uint32_t>(hd) * 128u, b0_h);
        esimd::slm_block_store<uint32_t, 32>(u_b1_off + static_cast<uint32_t>(hd) * 128u, b1_h);
      }
      esimd::barrier();

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t a0_off = static_cast<uint32_t>(ks * 64 + tm * 8) * 32u;
        esimd::simd<sycl::half, 128> A0 = esimd::slm_block_load<sycl::half, 128>(a0_off);

        const uint32_t bg_off = 4096u + static_cast<uint32_t>(((2 * tn) * 2 + ks) * 512);
        esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(bg_off);
        esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(bg_off + 256u);
        g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A0);
        g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A0);
        if (total_toks > 32) {
          esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a0_off + 1024u);
          g1_0 = xmx::dpas<8, 8, float>(g1_0, B0, A1);
          g1_1 = xmx::dpas<8, 8, float>(g1_1, B1, A1);
        }

        const uint32_t bu_off = 4096u + static_cast<uint32_t>(((2 * tn + 1) * 2 + ks) * 512);
        B0 = esimd::slm_block_load<sycl::half, 128>(bu_off);
        B1 = esimd::slm_block_load<sycl::half, 128>(bu_off + 256u);
        u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A0);
        u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A0);
        if (total_toks > 32) {
          esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a0_off + 1024u);
          u1_0 = xmx::dpas<8, 8, float>(u1_0, B0, A1);
          u1_1 = xmx::dpas<8, 8, float>(u1_1, B1, A1);
        }
      }
      esimd::barrier();
    }
  }

  if (my_nt < num_tiles) {
    auto flush_blk = [&](int row_base, esimd::simd<float, 64>& ga0, esimd::simd<float, 64>& ga1,
                         esimd::simd<float, 64>& ua0,
                         esimd::simd<float, 64>& ua1) SYCL_ESIMD_FUNCTION {
      if (row_base >= total_toks) return;
      const int valid_r = ((total_toks - row_base) < 8) ? (total_toks - row_base) : 8;
      for (int r = 0; r < valid_r; ++r) {
        esimd::simd<float, kTileN> g_sum, u_sum;
        g_sum.select<8, 1>(0) = ga0.select<8, 1>(r * 8);
        g_sum.select<8, 1>(8) = ga1.select<8, 1>(r * 8);
        u_sum.select<8, 1>(0) = ua0.select<8, 1>(r * 8);
        u_sum.select<8, 1>(8) = ua1.select<8, 1>(r * 8);
        emit_swiglu_row(my_nt, row_base + r, g_sum, u_sum);
      }
    };
    flush_blk(tm * 8, g0_0, g0_1, u0_0, u0_1);
    flush_blk(32 + tm * 8, g1_0, g1_1, u1_0, u1_1);
  }
}

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_gate_up_swiglu_grouped_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                "Grouped W4A16 gate_up SPLIT_K must be 1, 4, or 8");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kVecBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 8u * kVecBytes;  // 4 tokens * (g, u) = 512 B
  constexpr uint32_t kTileSlmBytes = static_cast<uint32_t>(SPLIT_K) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K >= 4) ? 12288u
                     : ((SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u);

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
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
        const int g = wg_id / wgs_per_group;
        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        if (slot < 0 || cnt <= 0) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int wg_in_g = wg_id - g * wgs_per_group;

        if constexpr (SPLIT_K >= 4) {
          int my_before = 0;
          for (int j = lid; j < g; j += 16) {
            if (group_slots[j] == slot && group_tok_cnt[j] > 0) {
              ++my_before;
            }
          }
          esimd::simd<int32_t, 4> mb_v = 0;
          mb_v[0] = my_before;
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(lid) * 16u, mb_v);
          esimd::barrier();
          const int occ_before = esimd::reduce<int32_t>(
              esimd::slm_block_load<int32_t, 64>(0u).select<16, 4>(0), std::plus<>{});
          if ((occ_before & 7) != 0) return;
          esimd::barrier();

          esimd::simd<int32_t, 8> bundle_g = 0;
          esimd::simd<int32_t, 8> bundle_pref = 0;
          bundle_g[0] = g;
          int n_grp = 1;
          int total_toks = cnt;
          const esimd::simd<uint32_t, 16> idx16(0u, 1u);
          for (int base = g + 1; base < num_groups && n_grp < 8; base += 16) {
            const uint32_t rem =
                static_cast<uint32_t>(((num_groups - base) < 16) ? (num_groups - base) : 16);
            const esimd::simd_mask<16> m16 = idx16 < rem;
            const esimd::simd<int32_t, 16> s16 =
                esimd::gather<int32_t, 16>(group_slots + base, idx16 * 4u, m16, -1);
            const esimd::simd_mask<16> eq = (s16 == slot);
            if (!eq.any()) continue;
#pragma nounroll
            for (int lane = 0; lane < 16 && n_grp < 8; ++lane) {
              if (s16[lane] == slot) {
                const int cj = group_tok_cnt[base + lane];
                if (cj > 0) {
                  bundle_g[n_grp] = base + lane;
                  bundle_pref[n_grp] = total_toks;
                  total_toks += cj;
                  ++n_grp;
                }
              }
            }
          }

          if (n_grp >= 2) {
            run_w4_gate_up_xmx_bundle<SOFTCAP>(
                x, experts_qw + static_cast<size_t>(slot) * expert_qw_stride,
                experts_sc + static_cast<size_t>(slot) * expert_sc_stride, group_tok_ids,
                group_pair_ids, out_mid, bundle_g, bundle_pref, n_grp, total_toks, 0, 8, lid,
                wg_in_g, num_tiles, num_k_groups, inter, hidden, gate_cap, up_cap);
            return;
          }
        }

        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_in_g * kWgTiles + local_t;
        const bool valid_tile = (nt < num_tiles);

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

        const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
        const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
        const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
        const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

        const int32_t* g_toks = group_tok_ids + static_cast<size_t>(g) * 8u;
        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * 8u;

        auto store_swiglu = [&](int r, esimd::simd<float, kTileN> g_sum,
                                esimd::simd<float, kTileN> u_sum, int base) SYCL_ESIMD_FUNCTION {
          if constexpr (SOFTCAP) {
            if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
            if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
          }
          esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
          const int32_t pair_id = g_pairs[base + r];
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(pair_id) * inter + nt * kTileN,
              esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
        };

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        for (int base = 0; base < cnt; base += 4) {
          const int bn = ((cnt - base) < 4) ? (cnt - base) : 4;
          const int32_t tok0 = g_toks[base + 0];
          const int32_t tok1 = (bn > 1) ? g_toks[base + 1] : tok0;
          const int32_t tok2 = (bn > 2) ? g_toks[base + 2] : tok0;
          const int32_t tok3 = (bn > 3) ? g_toks[base + 3] : tok0;

          esimd::simd<float, 4 * kTileN> sg = 0.0f;
          esimd::simd<float, 4 * kTileN> su = 0.0f;

          if (valid_tile) {
            if (bn == 1) {
              esimd::simd<float, kTileN> sg1_v, su1_v;
              w4a16_g128_gate_up_range_ntok<1>(x, hidden, tok0, tok0, tok0, tok0, slot_qw, slot_sc,
                                               gate_w_base, up_w_base, gate_s_base, up_s_base,
                                               kg_begin, kg_end, sg1_v, su1_v);
              sg.select<kTileN, 1>(0) = sg1_v;
              su.select<kTileN, 1>(0) = su1_v;
            } else if (bn == 2) {
              esimd::simd<float, 2 * kTileN> sg2_v, su2_v;
              w4a16_g128_gate_up_range_ntok<2>(x, hidden, tok0, tok1, tok0, tok0, slot_qw, slot_sc,
                                               gate_w_base, up_w_base, gate_s_base, up_s_base,
                                               kg_begin, kg_end, sg2_v, su2_v);
              sg.select<2 * kTileN, 1>(0) = sg2_v;
              su.select<2 * kTileN, 1>(0) = su2_v;
            } else if (bn == 3) {
              esimd::simd<float, 3 * kTileN> sg3_v, su3_v;
              w4a16_g128_gate_up_range_ntok<3>(x, hidden, tok0, tok1, tok2, tok0, slot_qw, slot_sc,
                                               gate_w_base, up_w_base, gate_s_base, up_s_base,
                                               kg_begin, kg_end, sg3_v, su3_v);
              sg.select<3 * kTileN, 1>(0) = sg3_v;
              su.select<3 * kTileN, 1>(0) = su3_v;
            } else {
              w4a16_g128_gate_up_range_ntok<4>(x, hidden, tok0, tok1, tok2, tok3, slot_qw, slot_sc,
                                               gate_w_base, up_w_base, gate_s_base, up_s_base,
                                               kg_begin, kg_end, sg, su);
            }
          }

          if constexpr (SPLIT_K == 1) {
            if (valid_tile) {
              store_swiglu(0, sg.select<kTileN, 1>(0), su.select<kTileN, 1>(0), base);
              if (bn > 1) store_swiglu(1, sg.select<kTileN, 1>(16), su.select<kTileN, 1>(16), base);
              if (bn > 2) store_swiglu(2, sg.select<kTileN, 1>(32), su.select<kTileN, 1>(32), base);
              if (bn > 3) store_swiglu(3, sg.select<kTileN, 1>(48), su.select<kTileN, 1>(48), base);
            }
          } else {
            if (valid_tile) {
              const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
              esimd::slm_block_store<float, kTileN>(my_off + 0u * kVecBytes,
                                                    sg.select<kTileN, 1>(0));
              esimd::slm_block_store<float, kTileN>(my_off + 1u * kVecBytes,
                                                    su.select<kTileN, 1>(0));
              if (bn > 1) {
                esimd::slm_block_store<float, kTileN>(my_off + 2u * kVecBytes,
                                                      sg.select<kTileN, 1>(16));
                esimd::slm_block_store<float, kTileN>(my_off + 3u * kVecBytes,
                                                      su.select<kTileN, 1>(16));
              }
              if (bn > 2) {
                esimd::slm_block_store<float, kTileN>(my_off + 4u * kVecBytes,
                                                      sg.select<kTileN, 1>(32));
                esimd::slm_block_store<float, kTileN>(my_off + 5u * kVecBytes,
                                                      su.select<kTileN, 1>(32));
              }
              if (bn > 3) {
                esimd::slm_block_store<float, kTileN>(my_off + 6u * kVecBytes,
                                                      sg.select<kTileN, 1>(48));
                esimd::slm_block_store<float, kTileN>(my_off + 7u * kVecBytes,
                                                      su.select<kTileN, 1>(48));
              }
            }
            esimd::barrier();

            if (valid_tile && s < bn) {
              const uint32_t tile_base = static_cast<uint32_t>(local_t) * kTileSlmBytes;
              const uint32_t tok_vec_off = static_cast<uint32_t>(s) * 2u * kVecBytes;
              esimd::simd<float, kTileN> g_sum =
                  esimd::slm_block_load<float, kTileN>(tile_base + tok_vec_off);
              esimd::simd<float, kTileN> u_sum =
                  esimd::slm_block_load<float, kTileN>(tile_base + tok_vec_off + kVecBytes);
#pragma unroll
              for (int ks = 1; ks < SPLIT_K; ++ks) {
                const uint32_t off =
                    tile_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + tok_vec_off;
                g_sum += esimd::slm_block_load<float, kTileN>(off);
                u_sum += esimd::slm_block_load<float, kTileN>(off + kVecBytes);
              }
              store_swiglu(s, g_sum, u_sum, base);
            }

            if (base + 4 < cnt) {
              esimd::barrier();
            }
          }
        }
      });
}

template <bool SOFTCAP>
inline sycl::event launch_moe_w4a16_gate_up_swiglu_xmx_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = 4;
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = 12288u;

  const int num_tiles = inter / kTileN;
  const int wgs_per_bundle = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 64) ? ((group_stride + 63) / 64) : 1;
  const int k_merge = (group_stride > 32)   ? 1
                      : (group_stride > 16) ? 2
                      : (group_stride > 8)  ? 4
                                            : 8;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int gm_idx = wg_id / wgs_per_bundle;
        const int wg_in_b = wg_id - gm_idx * wgs_per_bundle;
        const int g = (m_chunks == 1) ? gm_idx : (gm_idx / m_chunks);
        const int m_sub = (m_chunks == 1) ? 0 : (gm_idx % m_chunks);

        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        const int base_in_g = m_sub * 64;
        if (slot < 0 || cnt <= base_in_g) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        esimd::simd<int32_t, 8> bundle_g = 0;
        esimd::simd<int32_t, 8> bundle_pref = 0;
        bundle_g[0] = g;
        int n_grp = 1;
        int total_toks = ((cnt - base_in_g) < 64) ? (cnt - base_in_g) : 64;

        if (k_merge > 1) {
          int my_before = 0;
          for (int j = lid; j < g; j += 16) {
            if (group_slots[j] == slot && group_tok_cnt[j] > 0) {
              ++my_before;
            }
          }
          esimd::simd<int32_t, 4> mb_v = 0;
          mb_v[0] = my_before;
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(lid) * 16u, mb_v);
          esimd::barrier();
          const int occ_before = esimd::reduce<int32_t>(
              esimd::slm_block_load<int32_t, 64>(0u).select<16, 4>(0), std::plus<>{});
          if ((occ_before & (k_merge - 1)) != 0) return;
          esimd::barrier();

          const esimd::simd<uint32_t, 16> idx16(0u, 1u);
          for (int base = g + 1; base < num_groups && n_grp < k_merge; base += 16) {
            const uint32_t rem =
                static_cast<uint32_t>(((num_groups - base) < 16) ? (num_groups - base) : 16);
            const esimd::simd_mask<16> m16 = idx16 < rem;
            const esimd::simd<int32_t, 16> s16 =
                esimd::gather<int32_t, 16>(group_slots + base, idx16 * 4u, m16, -1);
            const esimd::simd_mask<16> eq = (s16 == slot);
            if (!eq.any()) continue;
#pragma nounroll
            for (int lane = 0; lane < 16 && n_grp < k_merge; ++lane) {
              if (s16[lane] == slot) {
                const int cj = group_tok_cnt[base + lane];
                if (cj > 0) {
                  bundle_g[n_grp] = base + lane;
                  bundle_pref[n_grp] = total_toks;
                  total_toks += cj;
                  ++n_grp;
                }
              }
            }
          }
        }

        run_w4_gate_up_xmx_bundle<SOFTCAP>(
            x, experts_qw + static_cast<size_t>(slot) * expert_qw_stride,
            experts_sc + static_cast<size_t>(slot) * expert_sc_stride, group_tok_ids,
            group_pair_ids, out_mid, bundle_g, bundle_pref, n_grp, total_toks, base_in_g,
            group_stride, lid, wg_in_b, num_tiles, num_k_groups, inter, hidden, gate_cap, up_cap);
      });
}

sycl::event launch_moe_w4a16_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  if (num_groups <= 0) {
    return sycl::event{};
  }
  const bool use_softcap = (gate_cap > 0.0f || up_cap > 0.0f);
  if (num_groups > 128) {
    if (use_softcap) {
      return launch_moe_w4a16_gate_up_swiglu_xmx_impl<true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
    }
    return launch_moe_w4a16_gate_up_swiglu_xmx_impl<false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
  }

  const int num_kg = hidden / W4A16G128Spec::kGroupSize;
  const int sk = ((num_kg % 8) == 0) ? 8 : (((num_kg % 4) == 0) ? 4 : 1);
  if (use_softcap) {
    if (sk == 8) {
      return launch_moe_gate_up_swiglu_grouped_impl<8, true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    }
    if (sk == 4) {
      return launch_moe_gate_up_swiglu_grouped_impl<4, true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    }
    return launch_moe_gate_up_swiglu_grouped_impl<1, true>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  if (sk == 8) {
    return launch_moe_gate_up_swiglu_grouped_impl<8, false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  if (sk == 4) {
    return launch_moe_gate_up_swiglu_grouped_impl<4, false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  return launch_moe_gate_up_swiglu_grouped_impl<1, false>(
      q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
      out_mid, num_groups, inter, hidden, gate_cap, up_cap);
}

// ---------------------------------------------------------------------------
// 6. Grouped Multi-Token W4A16_G128 Down-Projection + Deterministic Reduction
// ---------------------------------------------------------------------------
template <int BN>
SYCL_ESIMD_FUNCTION inline void w4a16_g128_down_range_ntok(
    const sycl::half* x_mid, int inter, int32_t pid0, int32_t pid1, int32_t pid2, int32_t pid3,
    const uint32_t* slot_qw, const sycl::half* slot_sc, size_t tile_w_base, size_t tile_s_base,
    int kg_begin, int kg_end, esimd::simd<float, BN * 16>& out_sp) {
  static_assert(BN >= 1 && BN <= 4, "BN must be 1..4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  const sycl::half* x_p0 = x_mid + static_cast<size_t>(pid0) * inter;
  const sycl::half* x_p1 = x_mid + static_cast<size_t>(pid1) * inter;
  const sycl::half* x_p2 = x_mid + static_cast<size_t>(pid2) * inter;
  const sycl::half* x_p3 = x_mid + static_cast<size_t>(pid3) * inter;
  out_sp = 0.0f;

  for (int kg = kg_begin; kg < kg_end; ++kg) {
    const size_t kg_off = static_cast<size_t>(kg) * kGroup;
    const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u;
    const esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
        slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

    esimd::simd<float, BN * kTileN> ga = 0.0f;
    esimd::simd<float, BN * kTileN> gb = 0.0f;

    // Paired 2x256B LSC block loads per half-group (512B in flight per thread).
    for (int half_g = 0; half_g < 2; ++half_g) {
      const size_t h_off = kg_off + static_cast<size_t>(half_g) * 64u;
      const uint32_t* hw_ptr = w_ptr + half_g * 128;
      esimd::simd<uint32_t, 64> w64_0 =
          esimd::block_load<uint32_t, 64>(hw_ptr + 0, kWeightUncachedProps);
      esimd::simd<uint32_t, 64> w64_1 =
          esimd::block_load<uint32_t, 64>(hw_ptr + 64, kWeightUncachedProps);
      esimd::simd<sycl::half, BN * 64> xh;
      xh.template select<64, 1>(0) = esimd::block_load<sycl::half, 64>(x_p0 + h_off, kActProps);
      if constexpr (BN > 1) {
        xh.template select<64, 1>(64) = esimd::block_load<sycl::half, 64>(x_p1 + h_off, kActProps);
      }
      if constexpr (BN > 2) {
        xh.template select<64, 1>(128) = esimd::block_load<sycl::half, 64>(x_p2 + h_off, kActProps);
      }
      if constexpr (BN > 3) {
        xh.template select<64, 1>(192) = esimd::block_load<sycl::half, 64>(x_p3 + h_off, kActProps);
      }

      auto accum_chunk = [&](esimd::simd<uint32_t, 64>& w64, int x_base) SYCL_ESIMD_FUNCTION {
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

          const esimd::simd<float, kTileN> w0 = b0.bit_cast_view<float>() - 8388616.0f;
          const esimd::simd<float, kTileN> w4 = b4.bit_cast_view<float>() - 8388616.0f;
          const esimd::simd<float, kTileN> w1 = b1.bit_cast_view<float>() - 524296.0f;
          const esimd::simd<float, kTileN> w5 = b5.bit_cast_view<float>() - 524296.0f;
          const esimd::simd<float, kTileN> w2 = b2.bit_cast_view<float>() - 32776.0f;
          const esimd::simd<float, kTileN> w6 = b6.bit_cast_view<float>() - 32776.0f;
          const esimd::simd<float, kTileN> w3 = b3.bit_cast_view<float>() - 2056.0f;
          const esimd::simd<float, kTileN> w7 = b7.bit_cast_view<float>() - 2056.0f;

#pragma unroll
          for (int r = 0; r < BN; ++r) {
            const esimd::simd<float, 8> xf = xh.template select<8, 1>(r * 64 + x_base + sub * 8);
            auto a_r = ga.template select<kTileN, 1>(r * kTileN);
            auto b_r = gb.template select<kTileN, 1>(r * kTileN);
            a_r += w0 * static_cast<float>(xf[0]);
            b_r += w4 * static_cast<float>(xf[4]);
            a_r += w1 * static_cast<float>(xf[1]);
            b_r += w5 * static_cast<float>(xf[5]);
            a_r += w2 * static_cast<float>(xf[2]);
            b_r += w6 * static_cast<float>(xf[6]);
            a_r += w3 * static_cast<float>(xf[3]);
            b_r += w7 * static_cast<float>(xf[7]);
          }
        }
      };

      accum_chunk(w64_0, 0);
      accum_chunk(w64_1, 32);
    }

    const esimd::simd<float, kTileN> sf = sf_h;
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      out_sp.template select<kTileN, 1>(r * kTileN) +=
          (ga.template select<kTileN, 1>(r * kTileN) + gb.template select<kTileN, 1>(r * kTileN)) *
          sf;
    }
  }
}

template <int SPLIT_K>
inline void launch_moe_w4a16_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int hidden, int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 5,
                "Grouped W4A16 down Stage 1 SPLIT_K must be 1, 2, 4, or 5");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 (SK=1,2,4) or 20 (SK=5)
  constexpr uint32_t kVecBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 4u * kVecBytes;  // 4 tokens = 256 B
  constexpr uint32_t kTileSlmBytes = static_cast<uint32_t>(SPLIT_K) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;  // 4 KB

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(hidden, inter);

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int wg_id = static_cast<int>(item.get_group(0));
        const int g = wg_id / wgs_per_group;
        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        if (slot < 0 || cnt <= 0) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int wg_in_g = wg_id - g * wgs_per_group;
        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_in_g * kWgTiles + local_t;
        const bool valid_tile = (nt < num_n_tiles);

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
        const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * 8u;
        const float* g_wts = group_tok_wts + static_cast<size_t>(g) * 8u;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        for (int base = 0; base < cnt; base += 4) {
          const int bn = ((cnt - base) < 4) ? (cnt - base) : 4;
          const int32_t pid0 = g_pairs[base + 0];
          const int32_t pid1 = (bn > 1) ? g_pairs[base + 1] : pid0;
          const int32_t pid2 = (bn > 2) ? g_pairs[base + 2] : pid0;
          const int32_t pid3 = (bn > 3) ? g_pairs[base + 3] : pid0;

          esimd::simd<float, 4 * kTileN> sp = 0.0f;
          if (valid_tile) {
            if (bn == 1) {
              esimd::simd<float, kTileN> sp1_v;
              w4a16_g128_down_range_ntok<1>(x_mid, inter, pid0, pid0, pid0, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp1_v);
              sp.select<kTileN, 1>(0) = sp1_v;
            } else if (bn == 2) {
              esimd::simd<float, 2 * kTileN> sp2_v;
              w4a16_g128_down_range_ntok<2>(x_mid, inter, pid0, pid1, pid0, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp2_v);
              sp.select<2 * kTileN, 1>(0) = sp2_v;
            } else if (bn == 3) {
              esimd::simd<float, 3 * kTileN> sp3_v;
              w4a16_g128_down_range_ntok<3>(x_mid, inter, pid0, pid1, pid2, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp3_v);
              sp.select<3 * kTileN, 1>(0) = sp3_v;
            } else {
              w4a16_g128_down_range_ntok<4>(x_mid, inter, pid0, pid1, pid2, pid3, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp);
            }
          }

          if constexpr (SPLIT_K == 1) {
            if (valid_tile) {
              esimd::block_store<sycl::half, kTileN>(
                  pair_out_half + static_cast<size_t>(pid0) * hidden + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(0) * g_wts[base + 0]),
                  kStoreProps);
              if (bn > 1) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid1) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(16) * g_wts[base + 1]),
                    kStoreProps);
              }
              if (bn > 2) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid2) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(32) * g_wts[base + 2]),
                    kStoreProps);
              }
              if (bn > 3) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid3) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(48) * g_wts[base + 3]),
                    kStoreProps);
              }
            }
          } else {
            if (valid_tile) {
              const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
              esimd::slm_block_store<float, kTileN>(my_off + 0u * kVecBytes,
                                                    sp.select<kTileN, 1>(0));
              if (bn > 1) {
                esimd::slm_block_store<float, kTileN>(my_off + 1u * kVecBytes,
                                                      sp.select<kTileN, 1>(16));
              }
              if (bn > 2) {
                esimd::slm_block_store<float, kTileN>(my_off + 2u * kVecBytes,
                                                      sp.select<kTileN, 1>(32));
              }
              if (bn > 3) {
                esimd::slm_block_store<float, kTileN>(my_off + 3u * kVecBytes,
                                                      sp.select<kTileN, 1>(48));
              }
            }
            esimd::barrier();

            if (valid_tile) {
              const uint32_t tile_base = static_cast<uint32_t>(local_t) * kTileSlmBytes;
              for (int r = s; r < bn; r += SPLIT_K) {
                const uint32_t r_off = static_cast<uint32_t>(r) * kVecBytes;
                esimd::simd<float, kTileN> sum =
                    esimd::slm_block_load<float, kTileN>(tile_base + r_off);
#pragma unroll
                for (int ks = 1; ks < SPLIT_K; ++ks) {
                  sum += esimd::slm_block_load<float, kTileN>(
                      tile_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + r_off);
                }
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(g_pairs[base + r]) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sum * g_wts[base + r]), kStoreProps);
              }
            }

            if (base + 4 < cnt) {
              esimd::barrier();
            }
          }
        }
      });
}

inline void launch_moe_w4a16_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = 16;                       // BN = 256
  constexpr int kLocal = 16;                         // 1 in M x 16 in N
  constexpr uint32_t kSlmBytes = 2048u;              // 2 KB A_slm (32 rows x 32 halfs)

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_bundle = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 32) ? ((group_stride + 31) / 32) : 1;
  const int k_merge = (group_stride > 16) ? 1 : (group_stride > 8) ? 2 : 4;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(hidden, inter);

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int gm_idx = wg_id / wgs_per_bundle;
        const int wg_in_b = wg_id - gm_idx * wgs_per_bundle;
        const int g = (m_chunks == 1) ? gm_idx : (gm_idx / m_chunks);
        const int m_sub = (m_chunks == 1) ? 0 : (gm_idx % m_chunks);

        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        const int base_in_g = m_sub * 32;
        if (slot < 0 || cnt <= base_in_g) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        esimd::simd<int32_t, 8> bundle_g = 0;
        esimd::simd<int32_t, 8> bundle_pref = 0;
        bundle_g[0] = g;
        int n_grp = 1;
        int total_toks = ((cnt - base_in_g) < 32) ? (cnt - base_in_g) : 32;

        if (k_merge > 1) {
          int my_before = 0;
          for (int j = lid; j < g; j += 16) {
            if (group_slots[j] == slot && group_tok_cnt[j] > 0) {
              ++my_before;
            }
          }
          esimd::simd<int32_t, 4> mb_v = 0;
          mb_v[0] = my_before;
          esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(lid) * 16u, mb_v);
          esimd::barrier();
          const int occ_before = esimd::reduce<int32_t>(
              esimd::slm_block_load<int32_t, 64>(0u).select<16, 4>(0), std::plus<>{});
          if ((occ_before & (k_merge - 1)) != 0) return;
          esimd::barrier();

          const esimd::simd<uint32_t, 16> idx16(0u, 1u);
          for (int base = g + 1; base < num_groups && n_grp < k_merge; base += 16) {
            const uint32_t rem =
                static_cast<uint32_t>(((num_groups - base) < 16) ? (num_groups - base) : 16);
            const esimd::simd_mask<16> m16 = idx16 < rem;
            const esimd::simd<int32_t, 16> s16 =
                esimd::gather<int32_t, 16>(group_slots + base, idx16 * 4u, m16, -1);
            const esimd::simd_mask<16> eq = (s16 == slot);
            if (!eq.any()) continue;
#pragma nounroll
            for (int lane = 0; lane < 16 && n_grp < k_merge; ++lane) {
              if (s16[lane] == slot) {
                const int cj = group_tok_cnt[base + lane];
                if (cj > 0) {
                  bundle_g[n_grp] = base + lane;
                  bundle_pref[n_grp] = total_toks;
                  total_toks += cj;
                  ++n_grp;
                }
              }
            }
          }
        }

        const int my_nt = wg_in_b * kWgTiles + lid;
        const int safe_nt = (my_nt < num_n_tiles) ? my_nt : (num_n_tiles - 1);

        auto lookup_pair_off = [&](int pos) SYCL_ESIMD_FUNCTION -> uint32_t {
          if (pos >= total_toks) pos = 0;
          int gk = 0;
          for (int k = 1; k < n_grp; ++k) {
            if (pos >= bundle_pref[k]) gk = k;
          }
          const int in_g = base_in_g + (pos - bundle_pref[gk]);
          const int32_t pid =
              group_pair_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                             static_cast<size_t>(in_g)];
          return static_cast<uint32_t>(pid) * static_cast<uint32_t>(inter);
        };

        const uint32_t r0_off = lookup_pair_off(lid * 2 + 0);
        const uint32_t r1_off = lookup_pair_off(lid * 2 + 1);
        const bool need_a_load = (lid * 2 < total_toks);
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 64u;

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
        const size_t u_w_base = static_cast<size_t>(safe_nt) * num_k_groups * 256u;
        const size_t u_s_base = static_cast<size_t>(safe_nt) * num_k_groups * kTileN;
        const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);

        esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f;
        esimd::simd<float, 64> c1_0 = 0.0f, c1_1 = 0.0f;
        esimd::simd<float, 64> c2_0 = 0.0f, c2_1 = 0.0f;
        esimd::simd<float, 64> c3_0 = 0.0f, c3_1 = 0.0f;

#pragma nounroll
        for (int kg = 0; kg < num_k_groups; ++kg) {
          const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
              slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
          const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * 256u;

#pragma nounroll
          for (int chunk = 0; chunk < 4; ++chunk) {
            const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + chunk * 32);

            if (need_a_load) {
              esimd::simd<sycl::half, 32> xr0 =
                  esimd::block_load<sycl::half, 32>(x_mid + (r0_off + k_off), kActProps);
              esimd::simd<sycl::half, 32> xr1 =
                  esimd::block_load<sycl::half, 32>(x_mid + (r1_off + k_off), kActProps);
              esimd::simd<sycl::half, 32> a_ks0, a_ks1;
              a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
              a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
              a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
              a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
              esimd::slm_block_store<sycl::half, 32>(a_slm_rel, a_ks0);
              esimd::slm_block_store<sycl::half, 32>(1024u + a_slm_rel, a_ks1);
            }
            esimd::barrier();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              esimd::simd<uint32_t, 32> w32 =
                  esimd::block_load<uint32_t, 32>(w_kg + chunk * 64 + ks * 32, kWeightCachedProps);
              esimd::simd<uint32_t, 64> b0_u32, b1_u32;
#pragma unroll
              for (int hd = 0; hd < 2; ++hd) {
                esimd::simd<uint32_t, 32> b0_h, b1_h;
                unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(hd * 16), kBias, scale_h, b0_h, b1_h);
                b0_u32.select<32, 1>(hd * 32) = b0_h;
                b1_u32.select<32, 1>(hd * 32) = b1_h;
              }
              esimd::simd<sycl::half, 128> B0 = b0_u32.bit_cast_view<sycl::half>();
              esimd::simd<sycl::half, 128> B1 = b1_u32.bit_cast_view<sycl::half>();

              const uint32_t a_ks_base = static_cast<uint32_t>(ks) * 1024u;
              esimd::simd<sycl::half, 128> A = esimd::slm_block_load<sycl::half, 128>(a_ks_base);
              c0_0 = xmx::dpas<8, 8, float>(c0_0, B0, A);
              c0_1 = xmx::dpas<8, 8, float>(c0_1, B1, A);
              if (total_toks > 8) {
                A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 256u);
                c1_0 = xmx::dpas<8, 8, float>(c1_0, B0, A);
                c1_1 = xmx::dpas<8, 8, float>(c1_1, B1, A);
              }
              if (total_toks > 16) {
                A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 512u);
                c2_0 = xmx::dpas<8, 8, float>(c2_0, B0, A);
                c2_1 = xmx::dpas<8, 8, float>(c2_1, B1, A);
              }
              if (total_toks > 24) {
                A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 768u);
                c3_0 = xmx::dpas<8, 8, float>(c3_0, B0, A);
                c3_1 = xmx::dpas<8, 8, float>(c3_1, B1, A);
              }
            }
            esimd::barrier();
          }
        }

        if (my_nt < num_n_tiles) {
          auto store_down_block = [&](int r0, esimd::simd<float, 64>& a0,
                                      esimd::simd<float, 64>& a1) SYCL_ESIMD_FUNCTION {
            if (r0 >= total_toks) return;
            const int valid = ((total_toks - r0) < 8) ? (total_toks - r0) : 8;
            for (int r = 0; r < valid; ++r) {
              const int pos = r0 + r;
              int gk = 0;
              for (int k = 1; k < n_grp; ++k) {
                if (pos >= bundle_pref[k]) gk = k;
              }
              const size_t idx_g =
                  static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                  static_cast<size_t>(base_in_g + (pos - bundle_pref[gk]));
              const int32_t pid = group_pair_ids[idx_g];
              const float wt = group_tok_wts[idx_g];
              esimd::simd<float, kTileN> sum;
              sum.select<8, 1>(0) = a0.select<8, 1>(r * 8);
              sum.select<8, 1>(8) = a1.select<8, 1>(r * 8);
              esimd::block_store<sycl::half, kTileN>(
                  pair_out_half + static_cast<size_t>(pid) * hidden + my_nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sum * wt), kStoreProps);
            }
          };
          store_down_block(0, c0_0, c0_1);
          store_down_block(8, c1_0, c1_1);
          store_down_block(16, c2_0, c2_1);
          store_down_block(24, c3_0, c3_1);
        }
      });
}

inline sycl::event launch_moe_w4a16_down_reduce_stage2(sycl::queue& q,
                                                       const sycl::half* pair_out_half,
                                                       const int32_t* tok_hot_cnt,
                                                       const int32_t* tok_hot_pair_ids,
                                                       sycl::half* y, int m, int top_k, int hidden,
                                                       const sycl::half* residual_add) {
  if ((hidden % 64) == 0) {
    constexpr int kRedVec = 64;
    constexpr int kRedWg = 8;
    const int num_vec_tiles = hidden / kRedVec;
    const int red_wgs = (num_vec_tiles + kRedWg - 1) / kRedWg;
    return q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kRedWg),
            sycl::range<2>(1, kRedWg)),
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
          const int tok = static_cast<int>(item.get_group(0));
          const int vt = static_cast<int>(item.get_global_id(1));
          if (vt >= num_vec_tiles) return;

          const int col = vt * kRedVec;
          esimd::simd<float, kRedVec> sum = 0.0f;
          const int h_cnt = tok_hot_cnt[tok];
          const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(tok) * top_k;
          for (int c = 0; c < h_cnt; c += 16) {
            const int rem = ((h_cnt - c) < 16) ? (h_cnt - c) : 16;
            const esimd::simd<uint32_t, 16> idx(0u, 1u);
            const esimd::simd<int32_t, 16> pids = esimd::gather<int32_t, 16>(
                t_pairs + c, idx * static_cast<uint32_t>(sizeof(int32_t)),
                idx < static_cast<uint32_t>(rem));
            for (int j = 0; j < rem; ++j) {
              const int32_t pid = pids[j];
              sum += esimd::simd<float, kRedVec>(esimd::block_load<sycl::half, kRedVec>(
                  pair_out_half + static_cast<size_t>(pid) * hidden + col, kActProps));
            }
          }
          if (residual_add != nullptr) {
            sum += esimd::simd<float, kRedVec>(esimd::block_load<sycl::half, kRedVec>(
                residual_add + static_cast<size_t>(tok) * hidden + col, kActProps));
          }
          esimd::block_store<sycl::half, kRedVec>(y + static_cast<size_t>(tok) * hidden + col,
                                                  esimd::simd<sycl::half, kRedVec>(sum),
                                                  kStoreProps);
        });
  }

  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kWgTiles = 16;
  const int num_n_tiles = hidden / kTileN;
  const int red_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kWgTiles),
          sycl::range<2>(1, kWgTiles)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int nt = static_cast<int>(item.get_global_id(1));
        if (nt >= num_n_tiles) return;

        esimd::simd<float, kTileN> sum = 0.0f;
        const int h_cnt = tok_hot_cnt[tok];
        const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(tok) * top_k;
        for (int j = 0; j < h_cnt; ++j) {
          const int32_t pid = t_pairs[j];
          sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              pair_out_half + static_cast<size_t>(pid) * hidden + nt * kTileN, kActProps));
        }
        if (residual_add != nullptr) {
          sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              residual_add + static_cast<size_t>(tok) * hidden + nt * kTileN, kActProps));
        }
        esimd::block_store<sycl::half, kTileN>(y + static_cast<size_t>(tok) * hidden + nt * kTileN,
                                               esimd::simd<sycl::half, kTileN>(sum));
      });
}

sycl::event launch_moe_w4a16_down_grouped_accum(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, float* pair_out_scratch, sycl::half* y, int m, int top_k,
    int num_groups, int hidden, int inter, const sycl::half* residual_add) {
  auto* pair_out_half = reinterpret_cast<sycl::half*>(pair_out_scratch);

  if (num_groups > 0) {
    if (m > 8) {
      launch_moe_w4a16_down_grouped_xmx_stage1(q, x_mid, experts_qw, experts_sc, group_slots,
                                               group_tok_cnt, group_pair_ids, group_tok_wts,
                                               pair_out_half, num_groups, 8, hidden, inter);
    } else {
      const int num_kg = inter / W4A16G128Spec::kGroupSize;
      if ((num_kg % 4) == 0 && num_kg >= 8) {
        launch_moe_w4a16_down_grouped_stage1<4>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      } else if ((num_kg % 5) == 0) {
        launch_moe_w4a16_down_grouped_stage1<5>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      } else if (num_kg >= 4) {
        launch_moe_w4a16_down_grouped_stage1<2>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      } else {
        launch_moe_w4a16_down_grouped_stage1<1>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      }
    }
  }

  return launch_moe_w4a16_down_reduce_stage2(q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, y, m,
                                             top_k, hidden, residual_add);
}

template <int VEC_W, int LOCAL_W>
inline sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_impl(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const sycl::half* shared_out, const float* sh_post, int sh_post_stride, int m, int top_k,
    int hidden) {
  const int num_vec_tiles = hidden / VEC_W;
  const int red_wgs = (num_vec_tiles + LOCAL_W - 1) / LOCAL_W;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * LOCAL_W),
          sycl::range<2>(1, LOCAL_W)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int vt = static_cast<int>(item.get_global_id(1));
        if (vt >= num_vec_tiles) return;

        const int col = vt * VEC_W;
        esimd::simd<float, VEC_W> sum = 0.0f;
        const int h_cnt = tok_hot_cnt[tok];
        const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(tok) * top_k;
        for (int c = 0; c < h_cnt; c += 16) {
          const int rem = ((h_cnt - c) < 16) ? (h_cnt - c) : 16;
          const esimd::simd<uint32_t, 16> idx(0u, 1u);
          const esimd::simd<int32_t, 16> pids =
              esimd::gather<int32_t, 16>(t_pairs + c, idx * static_cast<uint32_t>(sizeof(int32_t)),
                                         idx < static_cast<uint32_t>(rem));
          for (int j = 0; j < rem; ++j) {
            const int32_t pid = pids[j];
            sum += esimd::simd<float, VEC_W>(esimd::block_load<sycl::half, VEC_W>(
                pair_out_half + static_cast<size_t>(pid) * hidden + col, kActProps));
          }
        }

        const size_t h_stride = static_cast<size_t>(hidden);
        const size_t tok_h = static_cast<size_t>(tok) * h_stride;
        const size_t hc_tok_base = tok_h * 4u;
        const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
            mlp_post + static_cast<size_t>(tok) * static_cast<size_t>(mlp_post_stride), kMetaProps);
        const bool has_sh = (shared_out != nullptr && sh_post != nullptr);
        esimd::simd<float, VEC_W> sh_v = 0.0f;
        esimd::simd<float, 4> sp = 0.0f;
        if (has_sh) {
          sh_v = esimd::block_load<sycl::half, VEC_W>(shared_out + tok_h + col, kActProps);
          sp = esimd::block_load<float, 4>(
              sh_post + static_cast<size_t>(tok) * static_cast<size_t>(sh_post_stride), kMetaProps);
        }
        sycl::half* base = x_hc + hc_tok_base + col;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          sycl::half* p = base + static_cast<size_t>(st) * h_stride;
          esimd::simd<float, VEC_W> xs = esimd::block_load<sycl::half, VEC_W>(p, kActProps);
          xs += static_cast<float>(mp[st]) * sum;
          if (has_sh) {
            xs += static_cast<float>(sp[st]) * sh_v;
          }
          esimd::block_store<sycl::half, VEC_W>(p, esimd::simd<sycl::half, VEC_W>(xs), kStoreProps);
        }
      });
}

sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const sycl::half* shared_out, const float* sh_post, int sh_post_stride, int m, int top_k,
    int hidden) {
  if ((hidden % 64) == 0) {
    return launch_moe_w4a16_down_reduce_stage2_hc_inject_impl<64, 8>(
        q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, x_hc, mlp_post, mlp_post_stride,
        shared_out, sh_post, sh_post_stride, m, top_k, hidden);
  }
  return launch_moe_w4a16_down_reduce_stage2_hc_inject_impl<16, 16>(
      q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, x_hc, mlp_post, mlp_post_stride, shared_out,
      sh_post, sh_post_stride, m, top_k, hidden);
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const float* sh_post, int sh_post_stride, int m, int top_k, int hidden, int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "Stage2 shared_dn SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 4u * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;
        const bool valid_tile = (nt < num_n_tiles);

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, 4 * kTileN> sp = 0.0f;
        if (valid_tile && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          if (m >= 4) {
            w4a16_g128_down_range_ntok<4>(shared_mid, inter, 0, 1, 2, 3, shared_dn_qw, shared_dn_sc,
                                          tile_w_base, tile_s_base, kg_begin, kg_end, sp);
          } else if (m == 3) {
            esimd::simd<float, 3 * kTileN> sp3;
            w4a16_g128_down_range_ntok<3>(shared_mid, inter, 0, 1, 2, 0, shared_dn_qw, shared_dn_sc,
                                          tile_w_base, tile_s_base, kg_begin, kg_end, sp3);
            sp.select<3 * kTileN, 1>(0) = sp3;
          } else if (m == 2) {
            esimd::simd<float, 2 * kTileN> sp2;
            w4a16_g128_down_range_ntok<2>(shared_mid, inter, 0, 1, 0, 0, shared_dn_qw, shared_dn_sc,
                                          tile_w_base, tile_s_base, kg_begin, kg_end, sp2);
            sp.select<2 * kTileN, 1>(0) = sp2;
          } else {
            esimd::simd<float, kTileN> sp1;
            w4a16_g128_down_range_ntok<1>(shared_mid, inter, 0, 0, 0, 0, shared_dn_qw, shared_dn_sc,
                                          tile_w_base, tile_s_base, kg_begin, kg_end, sp1);
            sp.select<kTileN, 1>(0) = sp1;
          }
        }

        auto reduce_and_inject_tok =
            [&](int r, const esimd::simd<float, kTileN>& sh_v) SYCL_ESIMD_FUNCTION {
              const int col = nt * kTileN;
              esimd::simd<float, kTileN> moe_sum = 0.0f;
              const int h_cnt = tok_hot_cnt[r];
              const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(r) * top_k;
              for (int c = 0; c < h_cnt; c += 16) {
                const int rem = ((h_cnt - c) < 16) ? (h_cnt - c) : 16;
                const esimd::simd<uint32_t, 16> idx(0u, 1u);
                const esimd::simd<int32_t, 16> pids = esimd::gather<int32_t, 16>(
                    t_pairs + c, idx * static_cast<uint32_t>(sizeof(int32_t)),
                    idx < static_cast<uint32_t>(rem));
                for (int j = 0; j < rem; ++j) {
                  const int32_t pid = pids[j];
                  moe_sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                      pair_out_half + static_cast<size_t>(pid) * hidden + col, kActProps));
                }
              }

              const size_t h_stride = static_cast<size_t>(hidden);
              const size_t hc_tok_base = static_cast<size_t>(r) * h_stride * 4u;
              const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
                  mlp_post + static_cast<size_t>(r) * static_cast<size_t>(mlp_post_stride),
                  kMetaProps);
              const esimd::simd<float, 4> sp_w = esimd::block_load<float, 4>(
                  sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride),
                  kMetaProps);
              sycl::half* base = x_hc + hc_tok_base + col;
#pragma unroll
              for (int st = 0; st < 4; ++st) {
                sycl::half* p = base + static_cast<size_t>(st) * h_stride;
                esimd::simd<float, kTileN> xs = esimd::block_load<sycl::half, kTileN>(p, kActProps);
                xs += static_cast<float>(mp[st]) * moe_sum + static_cast<float>(sp_w[st]) * sh_v;
                esimd::block_store<sycl::half, kTileN>(p, esimd::simd<sycl::half, kTileN>(xs),
                                                       kStoreProps);
              }
            };

        if constexpr (SPLIT_K == 1) {
          if (valid_tile) {
            reduce_and_inject_tok(0, sp.select<kTileN, 1>(0));
            if (m > 1) {
              reduce_and_inject_tok(1, sp.select<kTileN, 1>(kTileN));
            }
            if (m > 2) {
              reduce_and_inject_tok(2, sp.select<kTileN, 1>(2 * kTileN));
            }
            if (m > 3) {
              reduce_and_inject_tok(3, sp.select<kTileN, 1>(3 * kTileN));
            }
          }
        } else {
          if (valid_tile) {
            const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
            esimd::slm_block_store<float, kTileN>(my_base, sp.select<kTileN, 1>(0));
            if (m > 1) {
              esimd::slm_block_store<float, kTileN>(my_base + kRowBytes,
                                                    sp.select<kTileN, 1>(kTileN));
            }
            if (m > 2) {
              esimd::slm_block_store<float, kTileN>(my_base + 2u * kRowBytes,
                                                    sp.select<kTileN, 1>(2 * kTileN));
            }
            if (m > 3) {
              esimd::slm_block_store<float, kTileN>(my_base + 3u * kRowBytes,
                                                    sp.select<kTileN, 1>(3 * kTileN));
            }
          }
          esimd::barrier();

          if (valid_tile) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
            for (int r = s; r < m; r += SPLIT_K) {
              const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
              esimd::simd<float, kTileN> sh_sum =
                  esimd::slm_block_load<float, kTileN>(nt_base + r_off);
#pragma unroll
              for (int ks = 1; ks < SPLIT_K; ++ks) {
                sh_sum += esimd::slm_block_load<float, kTileN>(
                    nt_base + static_cast<uint32_t>(ks) * kThreadSlmBytes + r_off);
              }
              reduce_and_inject_tok(r, sh_sum);
            }
          }
        }
      });
}

sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const float* sh_post, int sh_post_stride, int m, int top_k, int hidden, int inter,
    int split_k) {
  const int num_kg = inter / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    if ((num_kg % 4) == 0) {
      sk = 4;
    } else if ((num_kg % 2) == 0) {
      sk = 2;
    } else {
      sk = 1;
    }
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  switch (sk) {
    case 1:
      return launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl<1>(
          q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, shared_mid, shared_dn_qw, shared_dn_sc,
          x_hc, mlp_post, mlp_post_stride, sh_post, sh_post_stride, m, top_k, hidden, inter);
    case 2:
      return launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl<2>(
          q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, shared_mid, shared_dn_qw, shared_dn_sc,
          x_hc, mlp_post, mlp_post_stride, sh_post, sh_post_stride, m, top_k, hidden, inter);
    default:
      return launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl<4>(
          q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, shared_mid, shared_dn_qw, shared_dn_sc,
          x_hc, mlp_post, mlp_post_stride, sh_post, sh_post_stride, m, top_k, hidden, inter);
  }
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_m2_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_m2_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;  // 8, 16, or 32
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;  // 16 (SK=1,2) or 32 (SK=4)
  constexpr int kShSlots = 4;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 2u * kRowBytes;
  constexpr uint32_t kMoeSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kShSlmBytes = static_cast<uint32_t>(kWgTiles * kShSlots) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes = kMoeSlmBytes + kShSlmBytes;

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
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid - local_nt * kThreadsPerTile;
        const int e_tid = rem / SPLIT_K;
        const int s = rem - e_tid * SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> acc0 = 0.0f;
        esimd::simd<float, kTileN> acc1 = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int g = e_tid; g < num_groups; g += kExpertThreads) {
            const int32_t slot = group_slots[g];
            const int cnt = group_tok_cnt[g];
            if (slot < 0 || cnt <= 0) continue;

            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
            const size_t g_off = static_cast<size_t>(g) * 8u;
            const int32_t pid0 = group_pair_ids[g_off + 0];
            const int32_t tok0 = group_tok_ids[g_off + 0];
            const float w0 = group_tok_wts[g_off + 0];

            if (cnt == 1) {
              esimd::simd<float, kTileN> exp_acc = 0.0f;
              const sycl::half* x_e = x_mid + static_cast<size_t>(pid0) * inter;
              for (int kg = kg_begin; kg < kg_end; ++kg) {
                exp_acc += w4a16_g128_kgroup_dot16(
                    x_e + static_cast<size_t>(kg) * kGroup,
                    slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                    slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN);
              }
              if (tok0 == 0) {
                acc0 += exp_acc * w0;
              } else {
                acc1 += exp_acc * w0;
              }
            } else {
              const int32_t pid1 = group_pair_ids[g_off + 1];
              const int32_t tok1 = group_tok_ids[g_off + 1];
              const float w1 = group_tok_wts[g_off + 1];
              esimd::simd<float, 2 * kTileN> sp2;
              w4a16_g128_down_range_ntok<2>(x_mid, inter, pid0, pid1, pid0, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp2);
              const esimd::simd<float, kTileN> v0 = sp2.select<kTileN, 1>(0) * w0;
              const esimd::simd<float, kTileN> v1 = sp2.select<kTileN, 1>(kTileN) * w1;
              if (tok0 == 0) {
                acc0 += v0;
              } else {
                acc1 += v0;
              }
              if (tok1 == 0) {
                acc0 += v1;
              } else {
                acc1 += v1;
              }
            }
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
        esimd::slm_block_store<float, kTileN>(my_off, acc0);
        esimd::slm_block_store<float, kTileN>(my_off + kRowBytes, acc1);

        const bool has_fused_sh = (shared_mid != nullptr && shared_dn_qw != nullptr &&
                                   shared_dn_sc != nullptr && sh_post != nullptr);
        if (has_fused_sh && nt < num_n_tiles && rem < kShSlots) {
          esimd::simd<float, 2 * kTileN> sh_acc = 0.0f;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = rem; kg < num_k_groups; kg += kShSlots) {
            esimd::simd<float, 2 * kTileN> sh_tmp;
            w4a16_g128_down_range_ntok<2>(shared_mid, inter, 0, 1, 0, 0, shared_dn_qw, shared_dn_sc,
                                          tile_w_base, tile_s_base, kg, kg + 1, sh_tmp);
            sh_acc += sh_tmp;
          }
          const uint32_t sh_off =
              kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots + rem) * kThreadSlmBytes;
          esimd::slm_block_store<float, kTileN>(sh_off, sh_acc.select<kTileN, 1>(0));
          esimd::slm_block_store<float, kTileN>(sh_off + kRowBytes,
                                                sh_acc.select<kTileN, 1>(kTileN));
        }

        esimd::barrier();

        if (rem < 2 && nt < num_n_tiles) {
          const int r = rem;
          const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kThreadsPerTile) * kThreadSlmBytes + r_off;
          esimd::simd<float, kTileN> moe_sum = esimd::slm_block_load<float, kTileN>(base_off);
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            moe_sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                           kThreadSlmBytes);
          }

          const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
              mlp_post + static_cast<size_t>(r) * static_cast<size_t>(mlp_post_stride), kMetaProps);
          const bool has_sh = has_fused_sh || (shared_out != nullptr && sh_post != nullptr);
          esimd::simd<float, kTileN> sh_v = 0.0f;
          esimd::simd<float, 4> sp_w = 0.0f;
          if (has_fused_sh) {
            const uint32_t sh_base =
                kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots) * kThreadSlmBytes + r_off;
            sh_v = esimd::slm_block_load<float, kTileN>(sh_base);
            const int sh_red = (num_k_groups < kShSlots) ? num_k_groups : kShSlots;
            for (int t = 1; t < sh_red; ++t) {
              sh_v += esimd::slm_block_load<float, kTileN>(sh_base + static_cast<uint32_t>(t) *
                                                                         kThreadSlmBytes);
            }
            sp_w = esimd::block_load<float, 4>(
                sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
          } else if (has_sh) {
            sh_v = esimd::block_load<sycl::half, kTileN>(
                shared_out + static_cast<size_t>(r) * hidden + nt * kTileN, kActProps);
            sp_w = esimd::block_load<float, 4>(
                sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
          }

          const size_t h_stride = static_cast<size_t>(hidden);
          sycl::half* base = x_hc + static_cast<size_t>(r) * h_stride * 4u + nt * kTileN;
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            sycl::half* p = base + static_cast<size_t>(st) * h_stride;
            esimd::simd<float, kTileN> xs = esimd::block_load<sycl::half, kTileN>(p, kActProps);
            xs += static_cast<float>(mp[st]) * moe_sum;
            if (has_sh) {
              xs += static_cast<float>(sp_w[st]) * sh_v;
            }
            esimd::block_store<sycl::half, kTileN>(p, esimd::simd<sycl::half, kTileN>(xs),
                                                   kStoreProps);
          }
        }
      });
}

sycl::event launch_moe_w4a16_down_m2_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter, int split_k) {
  const int num_kg = inter / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    if ((num_kg % 4) == 0) {
      sk = 4;
    } else if ((num_kg % 2) == 0) {
      sk = 2;
    } else {
      sk = 1;
    }
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  switch (sk) {
    case 1:
      return launch_moe_w4a16_down_m2_hc_inject_impl<1>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    case 2:
      return launch_moe_w4a16_down_m2_hc_inject_impl<2>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    default:
      return launch_moe_w4a16_down_m2_hc_inject_impl<4>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
  }
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_mb_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter) {
  static_assert(M_TILE == 3 || M_TILE == 4, "M_TILE must be 3 or 4");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_mb_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;  // 8, 16, or 32
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;  // 16 (SK=1,2) or 32 (SK=4)
  constexpr int kShSlots = 4;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kMoeSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;
  constexpr uint32_t kShSlmBytes = static_cast<uint32_t>(kWgTiles * kShSlots) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes = kMoeSlmBytes + kShSlmBytes;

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
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid - local_nt * kThreadsPerTile;
        const int e_tid = rem / SPLIT_K;
        const int s = rem - e_tid * SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> acc[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

        auto accum_tok = [&](int32_t tok, const esimd::simd<float, kTileN>& val)
                             SYCL_ESIMD_FUNCTION {
                               if (tok == 0) {
                                 acc[0] += val;
                               } else if (tok == 1) {
                                 acc[1] += val;
                               } else if (tok == 2) {
                                 acc[2] += val;
                               } else if constexpr (M_TILE > 3) {
                                 acc[3] += val;
                               }
                             };

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int g = e_tid; g < num_groups; g += kExpertThreads) {
            const int32_t slot = group_slots[g];
            const int cnt = group_tok_cnt[g];
            if (slot < 0 || cnt <= 0) continue;

            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
            const size_t g_off = static_cast<size_t>(g) * 8u;
            const int32_t pid0 = group_pair_ids[g_off + 0];
            const int32_t tok0 = group_tok_ids[g_off + 0];
            const float w0 = group_tok_wts[g_off + 0];

            if (cnt == 1) {
              esimd::simd<float, kTileN> exp_acc = 0.0f;
              const sycl::half* x_e = x_mid + static_cast<size_t>(pid0) * inter;
              for (int kg = kg_begin; kg < kg_end; ++kg) {
                exp_acc += w4a16_g128_kgroup_dot16(
                    x_e + static_cast<size_t>(kg) * kGroup,
                    slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                    slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN);
              }
              accum_tok(tok0, exp_acc * w0);
            } else if (cnt == 2) {
              const int32_t pid1 = group_pair_ids[g_off + 1];
              const int32_t tok1 = group_tok_ids[g_off + 1];
              const float w1 = group_tok_wts[g_off + 1];
              esimd::simd<float, 2 * kTileN> sp2;
              w4a16_g128_down_range_ntok<2>(x_mid, inter, pid0, pid1, pid0, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp2);
              accum_tok(tok0, sp2.select<kTileN, 1>(0) * w0);
              accum_tok(tok1, sp2.select<kTileN, 1>(kTileN) * w1);
            } else if (cnt == 3) {
              const int32_t pid1 = group_pair_ids[g_off + 1];
              const int32_t pid2 = group_pair_ids[g_off + 2];
              const int32_t tok1 = group_tok_ids[g_off + 1];
              const int32_t tok2 = group_tok_ids[g_off + 2];
              const float w1 = group_tok_wts[g_off + 1];
              const float w2 = group_tok_wts[g_off + 2];
              esimd::simd<float, 3 * kTileN> sp3;
              w4a16_g128_down_range_ntok<3>(x_mid, inter, pid0, pid1, pid2, pid0, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp3);
              accum_tok(tok0, sp3.select<kTileN, 1>(0) * w0);
              accum_tok(tok1, sp3.select<kTileN, 1>(kTileN) * w1);
              accum_tok(tok2, sp3.select<kTileN, 1>(2 * kTileN) * w2);
            } else {
              const int32_t pid1 = group_pair_ids[g_off + 1];
              const int32_t pid2 = group_pair_ids[g_off + 2];
              const int32_t pid3 = group_pair_ids[g_off + 3];
              const int32_t tok1 = group_tok_ids[g_off + 1];
              const int32_t tok2 = group_tok_ids[g_off + 2];
              const int32_t tok3 = group_tok_ids[g_off + 3];
              const float w1 = group_tok_wts[g_off + 1];
              const float w2 = group_tok_wts[g_off + 2];
              const float w3 = group_tok_wts[g_off + 3];
              esimd::simd<float, 4 * kTileN> sp4;
              w4a16_g128_down_range_ntok<4>(x_mid, inter, pid0, pid1, pid2, pid3, slot_qw, slot_sc,
                                            tile_w_base, tile_s_base, kg_begin, kg_end, sp4);
              accum_tok(tok0, sp4.select<kTileN, 1>(0) * w0);
              accum_tok(tok1, sp4.select<kTileN, 1>(kTileN) * w1);
              accum_tok(tok2, sp4.select<kTileN, 1>(2 * kTileN) * w2);
              accum_tok(tok3, sp4.select<kTileN, 1>(3 * kTileN) * w3);
            }
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          esimd::slm_block_store<float, kTileN>(my_off + static_cast<uint32_t>(r) * kRowBytes,
                                                acc[r]);
        }

        const bool has_fused_sh = (shared_mid != nullptr && shared_dn_qw != nullptr &&
                                   shared_dn_sc != nullptr && sh_post != nullptr);
        if (has_fused_sh && nt < num_n_tiles && rem < kShSlots) {
          esimd::simd<float, M_TILE * kTileN> sh_acc = 0.0f;
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          for (int kg = rem; kg < num_k_groups; kg += kShSlots) {
            esimd::simd<float, M_TILE * kTileN> sh_tmp;
            w4a16_g128_down_range_ntok<M_TILE>(shared_mid, inter, 0, 1, 2, (M_TILE > 3) ? 3 : 0,
                                               shared_dn_qw, shared_dn_sc, tile_w_base, tile_s_base,
                                               kg, kg + 1, sh_tmp);
            sh_acc += sh_tmp;
          }
          const uint32_t sh_off =
              kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots + rem) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_block_store<float, kTileN>(sh_off + static_cast<uint32_t>(r) * kRowBytes,
                                                  sh_acc.template select<kTileN, 1>(r * kTileN));
          }
        }

        esimd::barrier();

        if (rem < M_TILE && nt < num_n_tiles) {
          const int r = rem;
          const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kThreadsPerTile) * kThreadSlmBytes + r_off;
          esimd::simd<float, kTileN> moe_sum = esimd::slm_block_load<float, kTileN>(base_off);
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            moe_sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                           kThreadSlmBytes);
          }

          const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
              mlp_post + static_cast<size_t>(r) * static_cast<size_t>(mlp_post_stride), kMetaProps);
          const bool has_sh = has_fused_sh || (shared_out != nullptr && sh_post != nullptr);
          esimd::simd<float, kTileN> sh_v = 0.0f;
          esimd::simd<float, 4> sp_w = 0.0f;
          if (has_fused_sh) {
            const uint32_t sh_base =
                kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots) * kThreadSlmBytes + r_off;
            sh_v = esimd::slm_block_load<float, kTileN>(sh_base);
            const int sh_red = (num_k_groups < kShSlots) ? num_k_groups : kShSlots;
            for (int t = 1; t < sh_red; ++t) {
              sh_v += esimd::slm_block_load<float, kTileN>(sh_base + static_cast<uint32_t>(t) *
                                                                         kThreadSlmBytes);
            }
            sp_w = esimd::block_load<float, 4>(
                sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
          } else if (has_sh) {
            sh_v = esimd::block_load<sycl::half, kTileN>(
                shared_out + static_cast<size_t>(r) * hidden + nt * kTileN, kActProps);
            sp_w = esimd::block_load<float, 4>(
                sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
          }

          const size_t h_stride = static_cast<size_t>(hidden);
          sycl::half* base = x_hc + static_cast<size_t>(r) * h_stride * 4u + nt * kTileN;
#pragma unroll
          for (int st = 0; st < 4; ++st) {
            sycl::half* p = base + static_cast<size_t>(st) * h_stride;
            esimd::simd<float, kTileN> xs = esimd::block_load<sycl::half, kTileN>(p, kActProps);
            xs += static_cast<float>(mp[st]) * moe_sum;
            if (has_sh) {
              xs += static_cast<float>(sp_w[st]) * sh_v;
            }
            esimd::block_store<sycl::half, kTileN>(p, esimd::simd<sycl::half, kTileN>(xs),
                                                   kStoreProps);
          }
        }
      });
}

sycl::event launch_moe_w4a16_down_mb_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int m, int num_groups, int hidden,
    int inter, int split_k) {
  if (m == 2) {
    return launch_moe_w4a16_down_m2_hc_inject(
        q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post, sh_post_stride,
        shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter, split_k);
  }
  if (m != 3 && m != 4) {
    throw std::invalid_argument("launch_moe_w4a16_down_mb_hc_inject requires m in {2, 3, 4}");
  }
  const int num_kg = inter / W4A16G128Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    if ((num_kg % 4) == 0) {
      sk = 4;
    } else if ((num_kg % 2) == 0) {
      sk = 2;
    } else {
      sk = 1;
    }
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  if (m == 3) {
    switch (sk) {
      case 1:
        return launch_moe_w4a16_down_mb_hc_inject_impl<3, 1>(
            q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
            group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
            sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
      case 2:
        return launch_moe_w4a16_down_mb_hc_inject_impl<3, 2>(
            q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
            group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
            sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
      default:
        return launch_moe_w4a16_down_mb_hc_inject_impl<3, 4>(
            q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
            group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
            sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    }
  }
  switch (sk) {
    case 1:
      return launch_moe_w4a16_down_mb_hc_inject_impl<4, 1>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    case 2:
      return launch_moe_w4a16_down_mb_hc_inject_impl<4, 2>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    default:
      return launch_moe_w4a16_down_mb_hc_inject_impl<4, 4>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
  }
}

sycl::event launch_moe_build_hot_pack_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                          const float* d_routed_wts, const int32_t* d_k_eff,
                                          const int16_t* d_slot_table_layer, int32_t* d_hot_slots,
                                          float* d_hot_wts, int32_t* d_hot_cnt, int top_k) {
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          if (top_k <= 0) {
                            if (d_hot_cnt != nullptr) {
                              d_hot_cnt[0] = 0;
                            }
                            return;
                          }
                          int k_eff = (d_k_eff != nullptr) ? d_k_eff[0] : top_k;
                          if (k_eff < 0) k_eff = 0;
                          if (k_eff > top_k) k_eff = top_k;

                          int32_t hot_cnt = 0;
                          for (int i = 0; i < k_eff; ++i) {
                            const int32_t eid = d_routed_ids[i];
                            if (eid >= 0) {
                              const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
                              if (slot >= 0) {
                                d_hot_slots[hot_cnt] = slot;
                                d_hot_wts[hot_cnt] = d_routed_wts[i];
                                ++hot_cnt;
                              }
                            }
                          }
                          for (int i = hot_cnt; i < top_k; ++i) {
                            d_hot_slots[i] = -1;
                            d_hot_wts[i] = 0.0f;
                          }
                          if (d_hot_cnt != nullptr) {
                            d_hot_cnt[0] = hot_cnt;
                          }
                        });
}

sycl::event launch_moe_build_batch_hot_meta_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                                const float* d_routed_wts, const int32_t* d_k_eff,
                                                const int16_t* d_slot_table_layer,
                                                DeviceHotBatchMeta* d_out_meta, int m, int top_k) {
  constexpr int kWg = 32;
  constexpr int kMaxM = DeviceHotBatchMeta::kMaxM;                                        // 8
  constexpr int kMaxTopK = DeviceHotBatchMeta::kMaxTopK;                                  // 16
  constexpr int kMaxGroups = DeviceHotBatchMeta::kMaxGroups;                              // 128
  constexpr uint32_t kVec128Bytes = static_cast<uint32_t>(kMaxGroups) * sizeof(int32_t);  // 512 B
  constexpr uint32_t kGroupArrBytes =
      static_cast<uint32_t>(kMaxGroups * kMaxM) * sizeof(int32_t);  // 4096 B

  // 128B-aligned SLM layout (< 16 KB total) for 32-thread parallel grouping.
  constexpr uint32_t kSlmSlotsOff = 0u;                                  // 512 B
  constexpr uint32_t kSlmWtsOff = kSlmSlotsOff + kVec128Bytes;           // 512 B
  constexpr uint32_t kSlmLeaderOff = kSlmWtsOff + kVec128Bytes;          // 512 B
  constexpr uint32_t kSlmGSlotsOff = kSlmLeaderOff + kVec128Bytes;       // 512 B
  constexpr uint32_t kSlmGCntOff = kSlmGSlotsOff + kVec128Bytes;         // 512 B
  constexpr uint32_t kSlmTokCntOff = kSlmGCntOff + kVec128Bytes;         // 128 B
  constexpr uint32_t kSlmTokPairsOff = kSlmTokCntOff + 128u;             // 512 B
  constexpr uint32_t kSlmGTokIdsOff = kSlmTokPairsOff + kVec128Bytes;    // 4096 B
  constexpr uint32_t kSlmGPairIdsOff = kSlmGTokIdsOff + kGroupArrBytes;  // 4096 B
  constexpr uint32_t kSlmGWtsOff = kSlmGPairIdsOff + kGroupArrBytes;     // 4096 B
  constexpr uint32_t kSlmBytes = kSlmGWtsOff + kGroupArrBytes;           // 15488 B

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        constexpr auto kSlmAlign4 = xedeek::esimd_lsc::kAlign4;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int eff_m = (m < 0) ? 0 : ((m > kMaxM) ? kMaxM : m);
        const int eff_top_k = (top_k < 0) ? 0 : ((top_k > kMaxTopK) ? kMaxTopK : top_k);
        const int total_entries = eff_m * eff_top_k;

        // Phase 1: Parallel SLM zero/sentinel init + 4-way SIMD32 USM gather.
        if (lid < 4) {
          const uint32_t off128 = static_cast<uint32_t>(lid) * 128u;
          esimd::slm_block_store<int32_t, 32>(kSlmGSlotsOff + off128, esimd::simd<int32_t, 32>(-1));
          esimd::slm_block_store<int32_t, 32>(kSlmLeaderOff + off128, esimd::simd<int32_t, 32>(0));

          const int c = lid * 32;
          esimd::simd<int32_t, 32> s32(-1);
          esimd::simd<float, 32> w32(0.0f);
          if (c < total_entries && eff_top_k > 0) {
            const esimd::simd<uint32_t, 32> idx(static_cast<uint32_t>(c), 1u);
            auto valid_k = idx < static_cast<uint32_t>(total_entries);
            if (d_k_eff != nullptr) {
              const esimd::simd<uint32_t, 32> t_v = idx / static_cast<uint32_t>(eff_top_k);
              const esimd::simd<uint32_t, 32> k_v = idx - t_v * static_cast<uint32_t>(eff_top_k);
              esimd::simd<int32_t, 32> keff_v = esimd::gather<int32_t, 32>(
                  d_k_eff, t_v * static_cast<uint32_t>(sizeof(int32_t)), valid_k);
              keff_v = esimd::max<int32_t>(keff_v, esimd::simd<int32_t, 32>(0));
              keff_v = esimd::min<int32_t>(keff_v, esimd::simd<int32_t, 32>(eff_top_k));
              valid_k = valid_k & (k_v < keff_v.bit_cast_view<uint32_t>());
            }

            const esimd::simd<uint32_t, 32> byte_off = idx * static_cast<uint32_t>(sizeof(int32_t));
            esimd::simd<int32_t, 32> eids =
                esimd::gather<int32_t, 32>(d_routed_ids, byte_off, valid_k);
            w32 = esimd::gather<float, 32>(d_routed_wts, byte_off, valid_k);

            const auto valid_eid = valid_k & (eids >= 0);
            esimd::simd<uint32_t, 32> safe_eid = 0u;
            safe_eid.merge(eids.bit_cast_view<uint32_t>(), valid_eid);
            const esimd::simd<int16_t, 32> raw_slots = esimd::gather<int16_t, 32>(
                d_slot_table_layer, safe_eid * static_cast<uint32_t>(sizeof(int16_t)), valid_eid);
            s32.merge(esimd::simd<int32_t, 32>(raw_slots), valid_eid);
          }
          esimd::slm_block_store<int32_t, 32>(kSlmSlotsOff + off128, s32);
          esimd::slm_block_store<float, 32>(kSlmWtsOff + off128, w32);
        } else if (lid < 8) {
          esimd::slm_block_store<int32_t, 32>(kSlmGCntOff + static_cast<uint32_t>(lid - 4) * 128u,
                                              esimd::simd<int32_t, 32>(0));
        } else if (lid < 12) {
          esimd::slm_block_store<int32_t, 32>(
              kSlmTokPairsOff + static_cast<uint32_t>(lid - 8) * 128u, esimd::simd<int32_t, 32>(0));
        } else if (lid == 12) {
          esimd::slm_block_store<int32_t, kMaxM>(kSlmTokCntOff, esimd::simd<int32_t, kMaxM>(0));
        }
        esimd::barrier();

        auto popcnt_before = [](uint64_t lo, uint64_t hi, int idx) SYCL_ESIMD_FUNCTION -> int32_t {
          if (idx <= 0) return 0;
          if (idx < 64) {
            return __builtin_popcountll(lo & ((1ull << idx) - 1ull));
          }
          if (idx == 64) {
            return __builtin_popcountll(lo);
          }
          if (idx < 128) {
            return __builtin_popcountll(lo) +
                   __builtin_popcountll(hi & ((1ull << (idx - 64)) - 1ull));
          }
          return __builtin_popcountll(lo) + __builtin_popcountll(hi);
        };

        // Phase 2: Parallel first-appearance leader election + kMaxM cap check.
        if (total_entries > 0) {
          const esimd::simd<int32_t, 32> s0 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 0u);
          const esimd::simd<int32_t, 32> s1 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 128u);
          const esimd::simd<int32_t, 32> s2 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 256u);
          const esimd::simd<int32_t, 32> s3 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 384u);

          for (int c = 0; c < total_entries; c += kWg) {
            const int i = c + lid;
            if (i < total_entries) {
              const uint32_t i_off = static_cast<uint32_t>(i) * sizeof(int32_t);
              const int32_t my_slot =
                  esimd::slm_block_load<int32_t, 1>(kSlmSlotsOff + i_off, kSlmAlign4)[0];
              if (my_slot >= 0) {
                const uint64_t eq_lo =
                    static_cast<uint64_t>(esimd::pack_mask(s0 == my_slot)) |
                    (static_cast<uint64_t>(esimd::pack_mask(s1 == my_slot)) << 32);
                const uint64_t eq_hi =
                    (total_entries > 64)
                        ? (static_cast<uint64_t>(esimd::pack_mask(s2 == my_slot)) |
                           (static_cast<uint64_t>(esimd::pack_mask(s3 == my_slot)) << 32))
                        : 0ull;
                const int32_t occ_rank = popcnt_before(eq_lo, eq_hi, i);
                if (occ_rank == 0) {
                  esimd::slm_block_store<int32_t, 1>(kSlmLeaderOff + i_off,
                                                     esimd::simd<int32_t, 1>(1), kSlmAlign4);
                } else if (occ_rank >= kMaxM) {
                  esimd::slm_block_store<int32_t, 1>(kSlmSlotsOff + i_off,
                                                     esimd::simd<int32_t, 1>(-1), kSlmAlign4);
                }
              }
            }
          }
        }
        esimd::barrier();

        // Phase 3: Parallel bitmask rank assignment + SLM scatter + 128B flush.
        int32_t n_groups = 0;
        if (total_entries > 0 && eff_top_k > 0) {
          const esimd::simd<int32_t, 32> s0 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 0u);
          const esimd::simd<int32_t, 32> s1 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 128u);
          const esimd::simd<int32_t, 32> s2 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 256u);
          const esimd::simd<int32_t, 32> s3 =
              esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 384u);

          const esimd::simd<int32_t, 32> l0 =
              esimd::slm_block_load<int32_t, 32>(kSlmLeaderOff + 0u);
          const esimd::simd<int32_t, 32> l1 =
              esimd::slm_block_load<int32_t, 32>(kSlmLeaderOff + 128u);
          const esimd::simd<int32_t, 32> l2 =
              esimd::slm_block_load<int32_t, 32>(kSlmLeaderOff + 256u);
          const esimd::simd<int32_t, 32> l3 =
              esimd::slm_block_load<int32_t, 32>(kSlmLeaderOff + 384u);

          const uint64_t hm_lo = static_cast<uint64_t>(esimd::pack_mask(s0 >= 0)) |
                                 (static_cast<uint64_t>(esimd::pack_mask(s1 >= 0)) << 32);
          const uint64_t hm_hi = (total_entries > 64)
                                     ? (static_cast<uint64_t>(esimd::pack_mask(s2 >= 0)) |
                                        (static_cast<uint64_t>(esimd::pack_mask(s3 >= 0)) << 32))
                                     : 0ull;
          const uint64_t lm_lo = static_cast<uint64_t>(esimd::pack_mask(l0 > 0)) |
                                 (static_cast<uint64_t>(esimd::pack_mask(l1 > 0)) << 32);
          const uint64_t lm_hi = (total_entries > 64)
                                     ? (static_cast<uint64_t>(esimd::pack_mask(l2 > 0)) |
                                        (static_cast<uint64_t>(esimd::pack_mask(l3 > 0)) << 32))
                                     : 0ull;

          n_groups = popcnt_before(lm_lo, lm_hi, total_entries);

          if (lid < eff_m) {
            const int r0 = lid * eff_top_k;
            const int32_t th_cnt =
                popcnt_before(hm_lo, hm_hi, r0 + eff_top_k) - popcnt_before(hm_lo, hm_hi, r0);
            esimd::slm_block_store<int32_t, 1>(
                kSlmTokCntOff + static_cast<uint32_t>(lid) * sizeof(int32_t),
                esimd::simd<int32_t, 1>(th_cnt), kSlmAlign4);
          }

          for (int c = 0; c < total_entries; c += kWg) {
            const int i = c + lid;
            if (i < total_entries) {
              const uint32_t i_off = static_cast<uint32_t>(i) * sizeof(int32_t);
              const int32_t my_slot =
                  esimd::slm_block_load<int32_t, 1>(kSlmSlotsOff + i_off, kSlmAlign4)[0];
              if (my_slot >= 0) {
                const uint64_t eq_lo =
                    static_cast<uint64_t>(esimd::pack_mask(s0 == my_slot)) |
                    (static_cast<uint64_t>(esimd::pack_mask(s1 == my_slot)) << 32);
                const uint64_t eq_hi =
                    (total_entries > 64)
                        ? (static_cast<uint64_t>(esimd::pack_mask(s2 == my_slot)) |
                           (static_cast<uint64_t>(esimd::pack_mask(s3 == my_slot)) << 32))
                        : 0ull;
                const int first_i =
                    (eq_lo != 0ull) ? __builtin_ctzll(eq_lo) : (64 + __builtin_ctzll(eq_hi));
                const int32_t g = popcnt_before(lm_lo, lm_hi, first_i);
                const int32_t pos = popcnt_before(eq_lo, eq_hi, i);
                const int32_t pid = popcnt_before(hm_lo, hm_hi, i);
                const int32_t t = i / eff_top_k;
                const int32_t row_start = t * eff_top_k;
                const int32_t tok_hot_idx = pid - popcnt_before(hm_lo, hm_hi, row_start);

                if (first_i == i) {
                  const int32_t g_cnt = __builtin_popcountll(eq_lo) + __builtin_popcountll(eq_hi);
                  const uint32_t g_off = static_cast<uint32_t>(g) * sizeof(int32_t);
                  esimd::slm_block_store<int32_t, 1>(kSlmGSlotsOff + g_off,
                                                     esimd::simd<int32_t, 1>(my_slot), kSlmAlign4);
                  esimd::slm_block_store<int32_t, 1>(kSlmGCntOff + g_off,
                                                     esimd::simd<int32_t, 1>(g_cnt), kSlmAlign4);
                }

                const float my_wt =
                    esimd::slm_block_load<float, 1>(kSlmWtsOff + i_off, kSlmAlign4)[0];
                const uint32_t gp_off = static_cast<uint32_t>(g * kMaxM + pos) * sizeof(int32_t);
                esimd::slm_block_store<int32_t, 1>(kSlmGTokIdsOff + gp_off,
                                                   esimd::simd<int32_t, 1>(t), kSlmAlign4);
                esimd::slm_block_store<int32_t, 1>(kSlmGPairIdsOff + gp_off,
                                                   esimd::simd<int32_t, 1>(pid), kSlmAlign4);
                esimd::slm_block_store<float, 1>(kSlmGWtsOff + gp_off, esimd::simd<float, 1>(my_wt),
                                                 kSlmAlign4);
                esimd::slm_block_store<int32_t, 1>(
                    kSlmTokPairsOff +
                        static_cast<uint32_t>(row_start + tok_hot_idx) * sizeof(int32_t),
                    esimd::simd<int32_t, 1>(pid), kSlmAlign4);
              }
            }
          }
        }
        esimd::barrier();

        // Single-wave coalesced 128B flush across all 32 threads (0 loops).
        const int active_g_elems = n_groups * kMaxM;
        const int c32 = lid * 32;
        if (c32 < active_g_elems) {
          const uint32_t byte_off = static_cast<uint32_t>(c32) * sizeof(int32_t);
          esimd::block_store<int32_t, 32>(
              d_out_meta->group_tok_ids + c32,
              esimd::slm_block_load<int32_t, 32>(kSlmGTokIdsOff + byte_off));
          esimd::block_store<int32_t, 32>(
              d_out_meta->group_pair_ids + c32,
              esimd::slm_block_load<int32_t, 32>(kSlmGPairIdsOff + byte_off));
          esimd::block_store<float, 32>(d_out_meta->group_tok_wts + c32,
                                        esimd::slm_block_load<float, 32>(kSlmGWtsOff + byte_off));
        }

        if (lid < 4) {
          esimd::block_store<int32_t, 32>(d_out_meta->group_slots + c32,
                                          esimd::slm_block_load<int32_t, 32>(
                                              kSlmGSlotsOff + static_cast<uint32_t>(lid) * 128u));
        } else if (lid < 8) {
          const int g_off = (lid - 4) * 32;
          esimd::block_store<int32_t, 32>(d_out_meta->group_tok_cnt + g_off,
                                          esimd::slm_block_load<int32_t, 32>(
                                              kSlmGCntOff + static_cast<uint32_t>(lid - 4) * 128u));
        } else if (lid < 12) {
          const int tp_off = (lid - 8) * 32;
          if (tp_off < total_entries) {
            esimd::block_store<int32_t, 32>(
                d_out_meta->tok_hot_pair_ids + tp_off,
                esimd::slm_block_load<int32_t, 32>(kSlmTokPairsOff +
                                                   static_cast<uint32_t>(lid - 8) * 128u));
          }
        } else if (lid == 12) {
          esimd::block_store<int32_t, kMaxM>(d_out_meta->tok_hot_cnt,
                                             esimd::slm_block_load<int32_t, kMaxM>(kSlmTokCntOff));
          esimd::block_store<int32_t, 1>(&d_out_meta->num_groups,
                                         esimd::simd<int32_t, 1>(n_groups));
        }
      });
}

sycl::event launch_moe_build_prefill_hot_meta_dev(
    sycl::queue& q, const int32_t* d_routed_ids, const float* d_routed_wts, const int32_t* d_k_eff,
    const int16_t* d_slot_table_layer, int32_t* group_slots, int32_t* group_tok_cnt,
    int32_t* group_tok_ids, int32_t* group_pair_ids, float* group_tok_wts, int32_t* tok_hot_cnt,
    int32_t* tok_hot_pair_ids, int m, int num_experts, int top_k, int max_groups_bound) {
  constexpr int kWg = 32;
  constexpr int kMaxExperts = 512;
  constexpr int kMaxM = 512;
  constexpr int kMaxTopK = 16;
  constexpr uint32_t kSlmExpCntOff = 0u;
  constexpr uint32_t kSlmExpGrpBaseOff = kSlmExpCntOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmExpCurOff = kSlmExpGrpBaseOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmTokPairBaseOff = kSlmExpCurOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kSlmTokPairBaseOff + kMaxM * sizeof(int32_t);  // 8192 B

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int eff_m = (m < 0) ? 0 : ((m > kMaxM) ? kMaxM : m);
        const int eff_e =
            (num_experts < 0) ? 0 : ((num_experts > kMaxExperts) ? kMaxExperts : num_experts);
        const int eff_top_k = (top_k < 0) ? 0 : ((top_k > kMaxTopK) ? kMaxTopK : top_k);

        // Phase 1: Parallel SLM zero init + global group_slots/cnt clear.
        const uint32_t off16 = static_cast<uint32_t>(lid * 16) * sizeof(int32_t);
        esimd::slm_block_store<int32_t, 16>(kSlmExpCntOff + off16, esimd::simd<int32_t, 16>(0));
        esimd::slm_block_store<int32_t, 16>(kSlmExpCurOff + off16, esimd::simd<int32_t, 16>(0));
        esimd::slm_block_store<int32_t, 16>(kSlmTokPairBaseOff + off16,
                                            esimd::simd<int32_t, 16>(0));
        for (int g = lid; g < max_groups_bound; g += kWg) {
          group_slots[g] = -1;
          group_tok_cnt[g] = 0;
        }
        esimd::barrier();

        // Phase 2: Parallel count of per-expert and per-token hot pairs.
        const esimd::simd_mask<1> m1(1);
        for (int t = lid; t < eff_m; t += kWg) {
          int k_eff = (d_k_eff != nullptr) ? d_k_eff[t] : eff_top_k;
          if (k_eff < 0) k_eff = 0;
          if (k_eff > eff_top_k) k_eff = eff_top_k;
          int32_t hot_cnt = 0;
          const int row = t * eff_top_k;
          for (int j = 0; j < k_eff; ++j) {
            const int32_t eid = d_routed_ids[row + j];
            if (eid >= 0 && eid < eff_e) {
              const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
              if (slot >= 0) {
                ++hot_cnt;
                esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(
                    esimd::simd<uint32_t, 1>(kSlmExpCntOff + static_cast<uint32_t>(eid) * 4u), m1);
              }
            }
          }
          tok_hot_cnt[t] = hot_cnt;
          esimd::slm_scalar_store<int32_t>(kSlmTokPairBaseOff + static_cast<uint32_t>(t) * 4u,
                                           hot_cnt);
        }
        esimd::barrier();

        // Phase 3: Concurrent exclusive prefix sums (thread 0: expert groups, thread 1: token pairs).
        if (lid == 0) {
          int32_t g_acc = 0;
          for (int e = 0; e < eff_e; ++e) {
            const uint32_t e_off = static_cast<uint32_t>(e) * 4u;
            const int32_t c = esimd::slm_scalar_load<int32_t>(kSlmExpCntOff + e_off);
            esimd::slm_scalar_store<int32_t>(kSlmExpGrpBaseOff + e_off, g_acc);
            if (c > 0) {
              g_acc += (c + 7) >> 3;
            }
          }
        } else if (lid == 1) {
          int32_t p_acc = 0;
          for (int t = 0; t < eff_m; ++t) {
            const uint32_t t_off = static_cast<uint32_t>(t) * 4u;
            const int32_t hc = esimd::slm_scalar_load<int32_t>(kSlmTokPairBaseOff + t_off);
            esimd::slm_scalar_store<int32_t>(kSlmTokPairBaseOff + t_off, p_acc);
            p_acc += hc;
          }
        }
        esimd::barrier();

        // Phase 4: Populate group_slots & group_tok_cnt across all 32 threads.
        for (int e = lid; e < eff_e; e += kWg) {
          const uint32_t e_off = static_cast<uint32_t>(e) * 4u;
          const int32_t c = esimd::slm_scalar_load<int32_t>(kSlmExpCntOff + e_off);
          if (c > 0) {
            const int32_t slot = static_cast<int32_t>(d_slot_table_layer[e]);
            const int32_t gb = esimd::slm_scalar_load<int32_t>(kSlmExpGrpBaseOff + e_off);
            const int32_t ng = (c + 7) >> 3;
            for (int32_t gi = 0; gi < ng; ++gi) {
              const int32_t g = gb + gi;
              if (g < max_groups_bound) {
                const int32_t rem = c - gi * 8;
                group_slots[g] = slot;
                group_tok_cnt[g] = (rem < 8) ? rem : 8;
              }
            }
          }
        }

        // Phase 5: Scatter group_tok_ids, group_pair_ids, group_tok_wts, and tok_hot_pair_ids.
        for (int t = lid; t < eff_m; t += kWg) {
          int32_t pid =
              esimd::slm_scalar_load<int32_t>(kSlmTokPairBaseOff + static_cast<uint32_t>(t) * 4u);
          int k_eff = (d_k_eff != nullptr) ? d_k_eff[t] : eff_top_k;
          if (k_eff < 0) k_eff = 0;
          if (k_eff > eff_top_k) k_eff = eff_top_k;
          int32_t hc = 0;
          const int row = t * eff_top_k;
          for (int j = 0; j < k_eff; ++j) {
            const int32_t eid = d_routed_ids[row + j];
            if (eid < 0 || eid >= eff_e) continue;
            const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
            if (slot < 0) continue;
            const float wt = d_routed_wts[row + j];
            const uint32_t e_off = static_cast<uint32_t>(eid) * 4u;
            const int32_t pos_in_e = esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(
                esimd::simd<uint32_t, 1>(kSlmExpCurOff + e_off), m1)[0];
            const int32_t g =
                esimd::slm_scalar_load<int32_t>(kSlmExpGrpBaseOff + e_off) + (pos_in_e >> 3);
            const int32_t in_g = pos_in_e & 7;
            if (g < max_groups_bound) {
              const size_t goff = static_cast<size_t>(g) * 8u + static_cast<size_t>(in_g);
              group_tok_ids[goff] = t;
              group_pair_ids[goff] = pid;
              group_tok_wts[goff] = wt;
              tok_hot_pair_ids[t * kMaxTopK + hc] = pid;
              ++hc;
              ++pid;
            }
          }
        }
      });
}

}  // namespace xedeek::kernels
