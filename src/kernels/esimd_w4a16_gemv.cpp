#include <algorithm>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_gemv.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;
using namespace moe_detail;

namespace {

template <int M_TILE>
ESIMD_INLINE void dpas_w64_branch_2ks(const sycl::half* x, int hidden, size_t kg_k_off,
                                      esimd::simd<uint32_t, 64>& w64,
                                      const esimd::simd<sycl::half, 16>& kBias,
                                      esimd::simd<float, M_TILE * 8>& acc0,
                                      esimd::simd<float, M_TILE * 8>& acc1, int active_m) {
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    dpas_w32_tile<M_TILE>(w64.select<32, 1>(ks * 32), kBias,
                          dpas_load_a_1ks<M_TILE>(x, hidden, kg_k_off + ks * 16, active_m), acc0,
                          acc1);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Single-Kernel SLM Split-K W4A16_G128 ESIMD GEMV (M = 1, runtime split)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const sycl::half* scales,
                                         const sycl::half* residual_add, PlanarSplit3 split_arg,
                                         int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [num_k_groups, num_n_tiles, x, qweight, scales, residual_add,
                         split_arg](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          w4a16_gemv_m1_kernel<SPLIT_K>(
                              item, num_k_groups, num_n_tiles, x, qweight, scales,
                              [&](int nt, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
                                emit_linear_tile16_runtime<false>(split_arg, residual_add, 0, nt,
                                                                  sum);
                              });
                        });
}

// ---------------------------------------------------------------------------
// 2. Single-Kernel SLM Split-K W4A16_G128 XMX DPAS Verify GEMM (M_TILE in {4, 8})
// ---------------------------------------------------------------------------
template <int M_TILE, int SPLIT_K>
inline sycl::event launch_w4a16_dpas_verify_slm(sycl::queue& q,
                                                const ::xedeek::W4a16DpasPrefillSlmParams& p,
                                                PlanarSplit3 split_arg) {
  static_assert(M_TILE == 4 || M_TILE == 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes = (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * M_TILE) * 64u : 0u;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p, split_arg](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        splitk_tile_bounds<SPLIT_K, kWgTiles>(item, p.num_k_groups, lid, local_nt, s, nt, kg_begin,
                                              kg_end);

        const int active_m = (p.m < M_TILE) ? p.m : M_TILE;
        const auto* x_p = static_cast<const sycl::half*>(p.x);
        const auto* sc_p = static_cast<const sycl::half*>(p.scales);
        esimd::simd<float, kTileN> rows[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) rows[r] = 0.0f;
        esimd::simd<float, M_TILE * 8> acc0 = 0.0f, acc1 = 0.0f;

        if (nt < p.num_n_tiles && kg_begin < kg_end) {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr = p.qweight + tile_w_base + static_cast<size_t>(kg) * 256u;
            if constexpr (M_TILE <= 4) {
              w4a16_mtile_accumulate<M_TILE>(x_p, static_cast<size_t>(p.k),
                                             static_cast<size_t>(kg) * kGroup, w_ptr,
                                             sc_p + tile_s_base + static_cast<size_t>(kg) * kTileN,
                                             kWeightProps, rows, active_m);
            } else {
              esimd::simd<float, M_TILE * 8> grp0 = 0.0f, grp1 = 0.0f;
              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<sycl::half, M_TILE * 16> A0, A1;
                dpas_load_a_2ks<M_TILE>(x_p, p.k, k_off, A0, A1, active_m);
                dpas_w32_tile<M_TILE>(w64.select<32, 1>(0), kBias, A0, grp0, grp1);
                dpas_w32_tile<M_TILE>(w64.select<32, 1>(32), kBias, A1, grp0, grp1);
              }
              esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
                  sc_p + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              dpas_scale_accum<M_TILE>(acc0, acc1, grp0, grp1, sh);
            }
          }
        }

        const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
        slm_reduce_rows_splitk<M_TILE, SPLIT_K>(
            lid, local_nt, s, nt < p.num_n_tiles, active_m, false,
            [&](int r) XEDEEK_ESIMD_LAMBDA {
              if constexpr (M_TILE <= 4)
                return rows[r];
              else
                return join_dpas_row16(acc0, acc1, r);
            },
            [&](int r, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
              emit_linear_tile16_runtime<false>(split_arg, res_p, r, nt, sum);
            });
      });
}

// ---------------------------------------------------------------------------
// 3. Arbitrary-M W4A16_G128 XMX DPAS Prefill GEMM (single kernel, runtime split)
// ---------------------------------------------------------------------------
inline sycl::event launch_w4a16_dpas_prefill(sycl::queue& q,
                                             const ::xedeek::W4a16DpasPrefillSlmParams& p,
                                             PlanarSplit3 split_arg) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  const int m_blocks = (p.m + 7) / 8;
  constexpr size_t kLocalN = 16;
  const size_t global_n = ((p.num_n_tiles + kLocalN - 1) / kLocalN) * kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m_blocks), global_n),
                        sycl::range<2>(1, kLocalN)),
      [p, split_arg](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int mb = static_cast<int>(item.get_global_id(0));
        const int nt = static_cast<int>(item.get_global_id(1));
        if (nt >= p.num_n_tiles) return;

        const int m0 = mb * 8;
        const int valid_rows = ((p.m - m0) < 8) ? (p.m - m0) : 8;
        esimd::simd<float, 64> acc0 = 0.0f, acc1 = 0.0f;
        const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * kTileN;

        w4a16_dpas8_tile_kloop<false>(static_cast<const sycl::half*>(p.x), p.qweight,
                                      static_cast<const sycl::half*>(p.scales), tile_w_base,
                                      tile_s_base, m0, p.m, valid_rows, p.k, p.num_k_groups, acc0,
                                      acc1);

        const auto* res_p = static_cast<const sycl::half*>(p.residual_add);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r < valid_rows) {
            emit_linear_tile16_runtime<false>(split_arg, res_p, m0 + r, nt,
                                              join_dpas_row16(acc0, acc1, r));
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 4. GM-Swizzled Double-Buffered SLM W4A16_G128 XMX DPAS Prefill GEMM (M >= 32)
// ---------------------------------------------------------------------------
inline sycl::event launch_w4a16_dpas_prefill_slm(sycl::queue& q,
                                                 const ::xedeek::W4a16DpasPrefillSlmParams& p,
                                                 PlanarSplit3 split_arg) {
  const int total_wgs = p.num_m_wgs * p.num_n_wgs;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(total_wgs), 32u),
      [p, split_arg](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dpas_prefill_slm_128x128_pod<W4PrefillSlmTrait>(
            item, p, p.k, p.num_k_groups, p.total_chunks, static_cast<const sycl::half*>(p.scales),
            [&](int row, int my_nt, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
              emit_linear_tile16_runtime<true>(
                  split_arg, static_cast<const sycl::half*>(p.residual_add), row, my_nt, sum);
            });
      });
}

// ---------------------------------------------------------------------------
// 5. W4A16_G128 M=1..4 Linear with Fused 4-Stream HC Post-Injection Epilogue
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_gemv_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* qweight,
                                                   const sycl::half* scales, sycl::half* x_hc,
                                                   const float* hc_post, int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          w4a16_gemv_m1_kernel<SPLIT_K>(
                              item, num_k_groups, num_n_tiles, x, qweight, scales,
                              [&](int nt, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
                                hc4_inject_tile16(x_hc, hc_post, 0, 0, n, nt, sum);
                              });
                        });
}

template <int SPLIT_K>
inline sycl::event launch_w4a16_mb_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* x_hc, const float* hc_post,
                                                 int hc_post_stride, int m, int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [num_k_groups, num_n_tiles, k, qweight, x, scales, x_hc, hc_post,
                         hc_post_stride, n, m](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          w4a16_mtile_hc_inject_kernel<4, SPLIT_K>(item, num_k_groups, num_n_tiles,
                                                                   k, qweight, x, scales, x_hc,
                                                                   hc_post, hc_post_stride, n, m);
                        });
}

// ---------------------------------------------------------------------------
// 6. Fused W4A16_G128 Gate + Up Projection + SiLU(gate) * up
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_fused_gate_up_silu_m1(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qw_interleaved,
                                                const sycl::half* sc_interleaved,
                                                sycl::half* out_mid, int inter, int hidden) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 4) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int num_wgs = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        splitk_tile_bounds<SPLIT_K, kWgTiles>(item, num_k_groups, lid, local_nt, s, nt, kg_begin,
                                              kg_end);

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (nt < num_tiles && kg_begin < kg_end) {
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            W4A16MoeTrait::kgroup_dot16_pair(
                x + static_cast<size_t>(kg) * kGroup,
                qw_interleaved + gate_w_base + static_cast<size_t>(kg) * 256u,
                qw_interleaved + up_w_base + static_cast<size_t>(kg) * 256u,
                sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN,
                sc_interleaved + up_s_base + static_cast<size_t>(kg) * kTileN, gate_acc, up_acc,
                kWeightProps, kWeightProps);
          }
        }

        slm_reduce_pair_swiglu_m1<SPLIT_K>(lid, local_nt, s, nt < num_tiles, gate_acc, up_acc, 0.0f,
                                           0.0f, out_mid + nt * kTileN);
      });
}

inline sycl::event launch_fused_gate_up_silu_dpas(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* qw_interleaved,
                                                  const sycl::half* sc_interleaved,
                                                  sycl::half* out_mid, int m, int inter,
                                                  int hidden) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  const int m_blocks = (m + 7) / 8;
  const int num_tiles = inter / kTileN;
  const int num_k_groups = hidden / kGroup;

  constexpr size_t kLocalN = 16;
  const size_t global_n = ((num_tiles + kLocalN - 1) / kLocalN) * kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m_blocks), global_n),
                        sycl::range<2>(1, kLocalN)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int mb = static_cast<int>(item.get_global_id(0));
        const int nt = static_cast<int>(item.get_global_id(1));
        if (nt >= num_tiles) return;

        const int m0 = mb * 8;
        const int valid_rows = ((m - m0) < 8) ? (m - m0) : 8;
        esimd::simd<float, 64> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

        for (int branch = 0; branch < 2; ++branch) {
          const int tile_idx = 2 * nt + branch;
          esimd::simd<float, 64> out0 = 0.0f, out1 = 0.0f;
          const size_t w_base = static_cast<size_t>(tile_idx) * num_k_groups * 256u;
          const size_t s_base = static_cast<size_t>(tile_idx) * num_k_groups * kTileN;
          w4a16_dpas8_tile_kloop<true>(x, qw_interleaved, sc_interleaved, w_base, s_base, m0, m,
                                       valid_rows, hidden, num_k_groups, out0, out1);
          if (branch == 0) {
            g0 = out0;
            g1 = out1;
          } else {
            u0 = out0;
            u1 = out1;
          }
        }

        for (int r = 0; r < valid_rows; ++r) {
          esimd::block_store<sycl::half, 16>(
              out_mid + static_cast<size_t>(m0 + r) * inter + nt * kTileN,
              eval_swiglu16(join_dpas_row16(g0, g1, r), join_dpas_row16(u0, u1, r), 0.0f, 0.0f));
        }
      });
}

inline sycl::event launch_fused_gate_up_silu_prefill_slm(
    sycl::queue& q, const ::xedeek::FusedGateUpSiluPrefillSlmParams& p) {
  const int total_wgs = p.num_m_wgs * p.num_n_wgs;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(total_wgs), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const auto* sc_p = static_cast<const sycl::half*>(p.sc_interleaved);
        fused_gate_up_silu_prefill_slm_body(
            item, p, 4, W4A16G128Spec::kGroupSize,
            [&](int safe_u_wt, int u_ks, int kg, int, int k_group, const sycl::half* x_p, size_t r0,
                size_t r1, size_t r2, size_t r3, uint32_t a_slm_rel, uint32_t u_b0_off,
                uint32_t u_b1_off, auto&& dpas_step) XEDEEK_ESIMD_LAMBDA {
              const size_t u_w_base = static_cast<size_t>(safe_u_wt) * p.num_k_groups * 256u;
              const size_t u_s_base = static_cast<size_t>(safe_u_wt) * p.num_k_groups * 16u;
              esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
                  sc_p + u_s_base + static_cast<size_t>(kg) * 16u, kActProps);
#pragma nounroll
              for (int chunk = 0; chunk < 4; ++chunk) {
                const size_t k_off = static_cast<size_t>(kg) * k_group + chunk * 32;
                esimd::simd<uint32_t, 32> w32 = esimd::block_load<uint32_t, 32>(
                    p.qw_interleaved + u_w_base + static_cast<size_t>(kg) * 256u + chunk * 64 +
                        u_ks * 32,
                    kWeightProps);
                esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
                load_4_rows_32(x_p, r0, r1, r2, r3, k_off, xr0, xr1, xr2, xr3);
                W4A16MoeTrait::store_w4_vnni_slm(w32, scale_h, u_b0_off, u_b1_off);
                pack_4x32_to_slm_ks01(a_slm_rel, 2048u + a_slm_rel, xr0, xr1, xr2, xr3);
                dpas_step();
              }
            });
      });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_fused_gate_up_silu_verify_slm(
    sycl::queue& q, const ::xedeek::FusedGateUpSiluPrefillSlmParams& p) {
  static_assert(M_TILE == 4 || M_TILE == 8);
  static_assert(SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * M_TILE) * 64u : 0u;
  const int num_wgs = (p.num_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        splitk_init_bounds<SPLIT_K, kWgTiles, kSlmBytes>(item, p.num_k_groups, lid, local_nt, s, nt,
                                                         kg_begin, kg_end);
        const int active_m = (p.m < M_TILE) ? p.m : M_TILE;
        const auto* x_p = static_cast<const sycl::half*>(p.x);
        const auto* sc_p = static_cast<const sycl::half*>(p.sc_interleaved);
        auto* out_p = static_cast<sycl::half*>(p.out_mid);

        if constexpr (M_TILE <= 4) {
          w4a16_shared_gu_rows<M_TILE, SPLIT_K>(lid, local_nt, s, nt, p.num_k_groups, p.num_tiles,
                                                p.qw_interleaved, x_p, p.hidden, sc_p, out_p,
                                                p.inter, kWeightProps, active_m);
          return;
        }
        esimd::simd<float, M_TILE * 8> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

        if (nt < p.num_tiles && kg_begin < kg_end) {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * p.num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * p.num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * p.num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * p.num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* gw_ptr =
                p.qw_interleaved + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = p.qw_interleaved + up_w_base + static_cast<size_t>(kg) * 256u;
            esimd::simd<float, M_TILE * 8> gg0 = 0.0f, gg1 = 0.0f, gu0 = 0.0f, gu1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              const size_t chunk_k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
              {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                dpas_w64_branch_2ks<M_TILE>(x_p, p.hidden, chunk_k_off, gw64, kBias, gg0, gg1,
                                            active_m);
              }
              {
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                dpas_w64_branch_2ks<M_TILE>(x_p, p.hidden, chunk_k_off, uw64, kBias, gu0, gu1,
                                            active_m);
              }
            }

            esimd::simd<sycl::half, 16> gsh = esimd::block_load<sycl::half, 16>(
                sc_p + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<sycl::half, 16> ush = esimd::block_load<sycl::half, 16>(
                sc_p + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            dpas_scale_accum<M_TILE>(g0, g1, gg0, gg1, gsh);
            dpas_scale_accum<M_TILE>(u0, u1, gu0, gu1, ush);
          }
        }

        slm_reduce_pair_rows_splitk<M_TILE, SPLIT_K>(
            lid, local_nt, s, nt < p.num_tiles, active_m, false,
            [&](int r, esimd::simd<float, 16>& gv, esimd::simd<float, 16>& uv) XEDEEK_ESIMD_LAMBDA {
              gv = join_dpas_row16(g0, g1, r);
              uv = join_dpas_row16(u0, u1, r);
            },
            [&](int r, esimd::simd<float, 16> gv, esimd::simd<float, 16> uv) XEDEEK_ESIMD_LAMBDA {
              esimd::block_store<sycl::half, 16>(
                  out_p + static_cast<size_t>(r) * p.inter + nt * kTileN,
                  eval_swiglu16(gv, uv, 0.0f, 0.0f));
            });
      });
}

void anchor_w4a16_gemv_kernels(void (**out)()) {
  for_each_c<1, 8, 16>([&](auto sk) {
    anchor_fns(out, &launch_w4a16_gemv_slm<sk>, &launch_w4a16_gemv_hc_inject_slm<sk>,
               &launch_w4a16_mb_hc_inject_slm<sk>, &launch_fused_gate_up_silu_m1<sk>);
  });
  for_each_c<4, 8>([&](auto mb) {
    for_each_c<1, 8>([&](auto sk) { anchor_fns(out, &launch_w4a16_dpas_verify_slm<mb, sk>); });
    anchor_fns(out, &launch_fused_gate_up_silu_verify_slm<mb, 8>);
  });
  anchor_fns(out, &launch_w4a16_dpas_verify_slm<4, 16>,
             &launch_fused_gate_up_silu_verify_slm<4, 16>, &launch_w4a16_dpas_prefill,
             &launch_w4a16_dpas_prefill_slm, &launch_fused_gate_up_silu_dpas,
             &launch_fused_gate_up_silu_prefill_slm);
}

}  // namespace xedeek::kernels
