#include "kernels/esimd_w4a16_gemv.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_common.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;
using namespace moe_detail;

namespace {

[[nodiscard]] inline int select_w4a16_split_k(int n, int k, bool allow_large_n_sk16) noexcept {
  const int num_kg = k / W4A16G128Spec::kGroupSize;
  const int num_n_tiles = n / W4A16G128Spec::kTileN;
  const int desired = (num_n_tiles >= 4096)                             ? 1
                      : (num_n_tiles <= 128 && num_kg >= 16)            ? 16
                      : (num_n_tiles >= 256 && num_kg >= 96)            ? 4
                      : (allow_large_n_sk16 && n >= 12288 && k <= 8192) ? 16
                                                                        : 8;
  return clamp_split_k(desired, 16, num_kg);
}

template <bool SPLIT_OUT>
[[nodiscard]] inline auto select_out_arg(sycl::half* y, PlanarSplit3 split_arg) noexcept {
  if constexpr (SPLIT_OUT) {
    (void)y;
    return split_arg;
  } else {
    (void)split_arg;
    return y;
  }
}

template <bool SPLIT_OUT>
[[nodiscard]] inline auto select_res_arg(const sycl::half* residual_add) noexcept {
  if constexpr (SPLIT_OUT) {
    (void)residual_add;
    return EmptyPlanarSplit{};
  } else {
    return residual_add;
  }
}

template <int M_TILE>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void dpas_w64_branch_2ks(
    const sycl::half* x, int hidden, size_t kg_k_off, esimd::simd<uint32_t, 64>& w64,
    const esimd::simd<sycl::half, 16>& kBias, esimd::simd<float, M_TILE * 8>& acc0,
    esimd::simd<float, M_TILE * 8>& acc1) {
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    dpas_w32_tile<M_TILE>(w64.select<32, 1>(ks * 32), kBias,
                          dpas_load_a_1ks<M_TILE>(x, hidden, kg_k_off + ks * 16), acc0, acc1);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Single-Kernel SLM Split-K W4A16_G128 ESIMD GEMV (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const sycl::half* scales,
                                         sycl::half* y, int n, int k,
                                         const sycl::half* residual_add = nullptr,
                                         PlanarSplit3 split_arg = PlanarSplit3{}) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;
  const auto out_arg = select_out_arg<SPLIT_OUT>(y, split_arg);
  const auto res_arg = select_res_arg<SPLIT_OUT>(residual_add);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          w4a16_gemv_m1_kernel<SPLIT_K>(
                              item, num_k_groups, num_n_tiles, x, qweight, scales,
                              [&](int nt, esimd::simd<float, kTileN> sum) SYCL_ESIMD_FUNCTION
                              __attribute__((always_inline)) {
                                if constexpr (SPLIT_OUT) {
                                  emit_linear_tile16<true>(out_arg, EmptyPlanarSplit{}, 0, 0, nt,
                                                           sum);
                                } else {
                                  const auto* ra = res_arg;
                                  emit_linear_tile16<false>(out_arg, ra, 0, 0, nt, sum);
                                }
                              });
                        });
}

sycl::event launch_w4a16_gemv_splitk(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add) {
  return dispatch_sk_1_2_4_8_16(split_k, [&](auto sk_c) {
    return launch_w4a16_gemv_slm<sk_c.value>(q, x, qweight, scales, y, n, k, residual_add);
  });
}

// ---------------------------------------------------------------------------
// 2. Single-Kernel SLM Split-K W4A16_G128 XMX DPAS Verify GEMM (M in 1..8)
// ---------------------------------------------------------------------------
template <int M_TILE, int SPLIT_K, bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_dpas_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const sycl::half* scales,
                                                sycl::half* y, int n, int k,
                                                const sycl::half* residual_add = nullptr,
                                                PlanarSplit3 split_arg = PlanarSplit3{}) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "Alchemist DPAS rcount is 1..8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "DPAS SPLIT_K must be 1, 2, 4, 8, or 16");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 16) ? (16 / SPLIT_K) : 1;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes = (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * M_TILE) * 64u : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;
  const auto out_arg = select_out_arg<SPLIT_OUT>(y, split_arg);
  const auto res_arg = select_res_arg<SPLIT_OUT>(residual_add);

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

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, M_TILE * 8> acc0 = 0.0f;
        esimd::simd<float, M_TILE * 8> acc1 = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

            if constexpr (M_TILE == 2) {
              esimd::simd<float, kTileN> r0, r1;
              w4a16_m2_kgroup_dot(x, static_cast<size_t>(k), static_cast<size_t>(kg) * kGroup,
                                  w_ptr, scales + tile_s_base + static_cast<size_t>(kg) * kTileN,
                                  kWeightProps, r0, r1);
              acc0.template select<8, 1>(0) += r0.select<8, 1>(0);
              acc1.template select<8, 1>(0) += r0.select<8, 1>(8);
              acc0.template select<8, 1>(8) += r1.select<8, 1>(0);
              acc1.template select<8, 1>(8) += r1.select<8, 1>(8);
            } else {
              esimd::simd<float, M_TILE * 8> grp0 = 0.0f;
              esimd::simd<float, M_TILE * 8> grp1 = 0.0f;
              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<sycl::half, M_TILE * 16> A0, A1;
                dpas_load_a_2ks<M_TILE>(x, k, k_off, A0, A1);
                dpas_w32_tile<M_TILE>(w64.select<32, 1>(0), kBias, A0, grp0, grp1);
                dpas_w32_tile<M_TILE>(w64.select<32, 1>(32), kBias, A1, grp0, grp1);
              }
              esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
                  scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              dpas_scale_accum<M_TILE>(acc0, acc1, grp0, grp1, sh);
            }
          }
        }

        auto emit_row = [&](int r, esimd::simd<float, 16> sum) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) {
              if constexpr (SPLIT_OUT) {
                emit_linear_tile16<true>(out_arg, EmptyPlanarSplit{}, r, 0, nt, sum);
              } else {
                const int stride_n = n;
                const auto* ra = res_arg;
                emit_linear_tile16<false>(out_arg, ra, r, stride_n, nt, sum);
              }
            };

        slm_reduce_rows_splitk<M_TILE, SPLIT_K>(
            lid, local_nt, s, nt < num_n_tiles, M_TILE, false,
            [&](int r) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) { return join_dpas_row16(acc0, acc1, r); },
            emit_row);
      });
}

template <int M_TILE>
sycl::event launch_w4a16_dpas_verify(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add) {
  return dispatch_sk_1_2_4_8_16(split_k, [&](auto sk_c) {
    return launch_w4a16_dpas_verify_slm<M_TILE, sk_c.value>(q, x, qweight, scales, y, n, k,
                                                            residual_add);
  });
}

// ---------------------------------------------------------------------------
// 3. Arbitrary-M W4A16_G128 XMX DPAS Prefill GEMM (single kernel for M > 8)
// ---------------------------------------------------------------------------
template <bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_dpas_prefill(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const sycl::half* scales,
                                             sycl::half* y, int m, int n, int k,
                                             const sycl::half* residual_add = nullptr,
                                             PlanarSplit3 split_arg = PlanarSplit3{}) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  const int m_blocks = (m + 7) / 8;
  const int num_n_tiles = n / kTileN;
  const int num_k_groups = k / kGroup;

  constexpr size_t kLocalN = 16;
  const size_t global_n = ((num_n_tiles + kLocalN - 1) / kLocalN) * kLocalN;
  const auto out_arg = select_out_arg<SPLIT_OUT>(y, split_arg);
  const auto res_arg = select_res_arg<SPLIT_OUT>(residual_add);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m_blocks), global_n),
                        sycl::range<2>(1, kLocalN)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int mb = static_cast<int>(item.get_global_id(0));
        const int nt = static_cast<int>(item.get_global_id(1));
        if (nt >= num_n_tiles) return;

        const int m0 = mb * 8;
        const int valid_rows = ((m - m0) < 8) ? (m - m0) : 8;
        esimd::simd<float, 64> acc0 = 0.0f;
        esimd::simd<float, 64> acc1 = 0.0f;
        const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

        const uint32_t* qw = qweight;
        const sycl::half* xp = x;
        const int k_dim = k;
        w4a16_dpas8_tile_kloop<false>(xp, qw, scales, tile_w_base, tile_s_base, m0, m, valid_rows,
                                      k_dim, num_k_groups, acc0, acc1);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r < valid_rows) {
            const esimd::simd<float, 16> sum = join_dpas_row16(acc0, acc1, r);
            if constexpr (SPLIT_OUT) {
              emit_linear_tile16<true>(out_arg, EmptyPlanarSplit{}, m0 + r, 0, nt, sum);
            } else {
              const int stride_n = n;
              const auto* ra = res_arg;
              emit_linear_tile16<false>(out_arg, ra, m0 + r, stride_n, nt, sum);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 4. GM-Swizzled Double-Buffered SLM W4A16_G128 XMX DPAS Prefill GEMM (M >= 32)
// ---------------------------------------------------------------------------
template <bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_dpas_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* y, int m, int n, int k,
                                                 const sycl::half* residual_add = nullptr,
                                                 PlanarSplit3 split_arg = PlanarSplit3{}) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kBM = 128;
  constexpr int kBNTiles = 8;
  constexpr int kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kBSlmBytes = kBNTiles * 16u * 32u * sizeof(sycl::half);
  constexpr uint32_t kStageBytes = kASlmBytes + kBSlmBytes;
  constexpr uint32_t kSlmBytes = 2u * kStageBytes;

  const int num_n_tiles = n / kTileN;
  const int num_k_groups = k / kGroup;
  const int total_chunks = num_k_groups * 4;
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_n_tiles + kBNTiles - 1) / kBNTiles;
  const int total_wgs = num_m_wgs * num_n_wgs;
  const auto out_arg = select_out_arg<SPLIT_OUT>(y, split_arg);
  const auto res_arg = select_res_arg<SPLIT_OUT>(residual_add);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 32u), sycl::range<1>(32)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int group_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        const int nnw = num_n_wgs;
        const int nmw = num_m_wgs;
        int wg_m = 0, wg_n = 0;
        gm_strip_swizzle(group_id, nmw, nnw, kGM, wg_m, wg_n);

        const int tm = lid >> 3;
        const int tn = lid & 7;
        const int u_nt = lid >> 2;
        const int u_sub = lid & 3;
        const int u_ks = u_sub >> 1;
        const int u_hd = u_sub & 1;

        const int m_wg_base = wg_m * kBM;
        const int nt_wg_base = wg_n * kBNTiles;
        const int my_nt = nt_wg_base + tn;
        const int unpack_nt = nt_wg_base + u_nt;
        const int safe_u_nt = (unpack_nt < num_n_tiles) ? unpack_nt : (num_n_tiles - 1);
        size_t r0_off = 0, r1_off = 0, r2_off = 0, r3_off = 0;
        clamp_4_row_offsets(m_wg_base + lid * 4, m, static_cast<size_t>(k), r0_off, r1_off, r2_off,
                            r3_off);

        esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f;
        esimd::simd<float, 64> c1_0 = 0.0f, c1_1 = 0.0f;
        esimd::simd<float, 64> c2_0 = 0.0f, c2_1 = 0.0f;
        esimd::simd<float, 64> c3_0 = 0.0f, c3_1 = 0.0f;

        const size_t u_w_base = static_cast<size_t>(safe_u_nt) * num_k_groups * 256u + u_sub * 16u;
        const size_t u_s_base = static_cast<size_t>(safe_u_nt) * num_k_groups * kTileN;
        const uint32_t u_b0_rel =
            kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 0) * 256 + u_hd * 128);
        const uint32_t u_b1_rel =
            kASlmBytes + static_cast<uint32_t>(((u_nt * 2 + u_ks) * 2 + 1) * 256 + u_hd * 128);
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

        auto store_stage_slm = [&](uint32_t stage_off, esimd::simd<sycl::half, 32>& xr0,
                                   esimd::simd<sycl::half, 32>& xr1,
                                   esimd::simd<sycl::half, 32>& xr2,
                                   esimd::simd<sycl::half, 32>& xr3, esimd::simd<uint32_t, 16> p32,
                                   const esimd::simd<sycl::half, 16>& sc_h) SYCL_ESIMD_FUNCTION {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          esimd::simd<uint32_t, 32> b0_h, b1_h;
          unpack_w4_ksub_scaled_vnni(p32, kBias, sc_h, b0_h, b1_h);
          esimd::slm_block_store<uint32_t, 32>(stage_off + u_b0_rel, b0_h);
          esimd::slm_block_store<uint32_t, 32>(stage_off + u_b1_rel, b1_h);
          pack_4x32_to_slm_ks01(stage_off + a_slm_rel, stage_off + 4096u + a_slm_rel, xr0, xr1, xr2,
                                xr3);
        };

        auto compute_stage_dpas = [&](uint32_t stage_off) SYCL_ESIMD_FUNCTION {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const uint32_t b_base =
                stage_off + kASlmBytes + static_cast<uint32_t>((tn * 2 + ks) * 512);
            esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(b_base);
            esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(b_base + 256u);

            const uint32_t a_base = stage_off + static_cast<uint32_t>(ks * 128 + tm * 32) * 32u;
            esimd::simd<sycl::half, 128> A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 0u);
            esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 256u);

            c0_0 = xmx::dpas<8, 8, float>(c0_0, B0, A0);
            c0_1 = xmx::dpas<8, 8, float>(c0_1, B1, A0);

            A0 = esimd::slm_block_load<sycl::half, 128>(a_base + 512u);
            c1_0 = xmx::dpas<8, 8, float>(c1_0, B0, A1);
            c1_1 = xmx::dpas<8, 8, float>(c1_1, B1, A1);

            A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 768u);
            c2_0 = xmx::dpas<8, 8, float>(c2_0, B0, A0);
            c2_1 = xmx::dpas<8, 8, float>(c2_1, B1, A0);

            c3_0 = xmx::dpas<8, 8, float>(c3_0, B0, A1);
            c3_1 = xmx::dpas<8, 8, float>(c3_1, B1, A1);
          }
        };

        {
          esimd::simd<sycl::half, 16> s0 =
              esimd::block_load<sycl::half, 16>(scales + u_s_base, kActProps);
          esimd::simd<uint32_t, 16> p0 =
              esimd::block_load<uint32_t, 16>(qweight + u_w_base, kWeightProps);
          esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
          load_4_rows_32(x, r0_off, r1_off, r2_off, r3_off, 0u, xr0, xr1, xr2, xr3);
          store_stage_slm(0u, xr0, xr1, xr2, xr3, p0, s0);
        }
        esimd::barrier();

#pragma nounroll
        for (int step = 0; step < total_chunks - 1; ++step) {
          const uint32_t nxt_step = static_cast<uint32_t>(step + 1);
          const uint32_t k_off = nxt_step * 32u;

          esimd::simd<uint32_t, 16> nxt_p32 = esimd::block_load<uint32_t, 16>(
              qweight + u_w_base + static_cast<size_t>(nxt_step) * 64u, kWeightProps);
          esimd::simd<sycl::half, 16> nxt_scale = esimd::block_load<sycl::half, 16>(
              scales + u_s_base + static_cast<size_t>(nxt_step >> 2) * kTileN, kActProps);
          esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
          load_4_rows_32(x, r0_off, r1_off, r2_off, r3_off, k_off, xr0, xr1, xr2, xr3);

          compute_stage_dpas(static_cast<uint32_t>(step & 1) * kStageBytes);
          store_stage_slm((nxt_step & 1u) * kStageBytes, xr0, xr1, xr2, xr3, nxt_p32, nxt_scale);
          esimd::barrier();
        }

        compute_stage_dpas(static_cast<uint32_t>((total_chunks - 1) & 1) * kStageBytes);

        if (my_nt < num_n_tiles) {
          const int row_base = m_wg_base + tm * 32;
          auto store_block = [&](int off_r, esimd::simd<float, 64>& a0,
                                 esimd::simd<float, 64>& a1) SYCL_ESIMD_FUNCTION {
            const int r0 = row_base + off_r;
            if (r0 >= m) return;
            const int valid = ((m - r0) < 8) ? (m - r0) : 8;
            for (int r = 0; r < valid; ++r) {
              const esimd::simd<float, 16> sum = join_dpas_row16(a0, a1, r);
              if constexpr (SPLIT_OUT) {
                emit_linear_tile16<true, true>(out_arg, EmptyPlanarSplit{}, r0 + r, 0, my_nt, sum);
              } else {
                const int stride_n = n;
                const auto* ra = res_arg;
                emit_linear_tile16<false, true>(out_arg, ra, r0 + r, stride_n, my_nt, sum);
              }
            }
          };
          store_block(0, c0_0, c0_1);
          store_block(8, c1_0, c1_1);
          store_block(16, c2_0, c2_1);
          store_block(24, c3_0, c3_1);
        }
      });
}

namespace {

template <int M_TILE>
inline sycl::event launch_w4a16_dpas_verify_split_dispatch(sycl::queue& q, const sycl::half* x,
                                                           const uint32_t* qweight,
                                                           const sycl::half* scales, int n, int k,
                                                           int split_k, PlanarSplit3 split) {
  return dispatch_sk_1_2_4_8_16(split_k, [&](auto sk_c) {
    return launch_w4a16_dpas_verify_slm<M_TILE, sk_c.value, true>(q, x, qweight, scales, nullptr, n,
                                                                  k, nullptr, split);
  });
}

}  // namespace

sycl::event launch_w4a16_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const sycl::half* scales, sycl::half* y, int m, int n, int k,
                                const sycl::half* residual_add) {
  if (m == 1) {
    return launch_w4a16_gemv_splitk(q, x, qweight, scales, y, n, k,
                                    select_w4a16_split_k(n, k, true), residual_add);
  }
  if (m <= 8) {
    const int sk = select_w4a16_split_k(n, k, false);
    return dispatch_mtile_2_8(m, [&](auto m_c) {
      return launch_w4a16_dpas_verify<m_c.value>(q, x, qweight, scales, y, n, k, sk, residual_add);
    });
  }
  if (m >= 32) {
    return launch_w4a16_dpas_prefill_slm(q, x, qweight, scales, y, m, n, k, residual_add);
  }
  return launch_w4a16_dpas_prefill(q, x, qweight, scales, y, m, n, k, residual_add);
}

// ---------------------------------------------------------------------------
// 5. W4A16_G128 M=1..4 Linear with Fused 4-Stream HC Post-Injection Epilogue
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_gemv_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* qweight,
                                                   const sycl::half* scales, sycl::half* x_hc,
                                                   const float* hc_post, int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        w4a16_gemv_m1_kernel<SPLIT_K>(
            item, num_k_groups, num_n_tiles, x, qweight, scales,
            [&](int nt, esimd::simd<float, kTileN> sum) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) { hc4_inject_tile16(x_hc, hc_post, 0, 0, n, nt, sum); });
      });
}

template <int SPLIT_K>
inline sycl::event launch_w4a16_m2_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* x_hc, const float* hc_post,
                                                 int hc_post_stride, int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 16) ? (16 / SPLIT_K) : 1;
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          // Preserve baseline capture order: num_k_groups, num_n_tiles, qweight, x, k, scales, ...
                          const int nkg = num_k_groups;
                          const int nnt = num_n_tiles;
                          const uint32_t* qw = qweight;
                          const sycl::half* xp = x;
                          const int k_dim = k;
                          w4a16_mtile_hc_inject_kernel<2, SPLIT_K>(item, nkg, nnt, k_dim, qw, xp,
                                                                   scales, x_hc, hc_post,
                                                                   hc_post_stride, n);
                        });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_w4a16_mb_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* x_hc, const float* hc_post,
                                                 int hc_post_stride, int n, int k) {
  static_assert(M_TILE == 3 || M_TILE == 4, "M_TILE must be 3 or 4");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 16) ? (16 / SPLIT_K) : 1;
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          w4a16_mtile_hc_inject_kernel<M_TILE, SPLIT_K>(
                              item, num_k_groups, num_n_tiles, k, qweight, x, scales, x_hc, hc_post,
                              hc_post_stride, n);
                        });
}

sycl::event launch_w4a16_linear_hc_inject(sycl::queue& q, const sycl::half* x,
                                          const uint32_t* qweight, const sycl::half* scales,
                                          sycl::half* x_hc, const float* hc_post,
                                          int hc_post_stride, int m, int n, int k) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  if (m < 1 || m > 4 || n <= 0 || (n % kTileN) != 0 || k <= 0 || (k % kGroup) != 0 ||
      x == nullptr || qweight == nullptr || scales == nullptr || x_hc == nullptr ||
      hc_post == nullptr) {
    throw std::invalid_argument("launch_w4a16_linear_hc_inject: invalid arguments");
  }
  const int sk = select_w4a16_split_k(n, k, false);
  if (m == 1) {
    return dispatch_sk_1_2_4_8_16(
        sk,
        [&](auto sk_c) {
          return launch_w4a16_gemv_hc_inject_slm<sk_c.value>(q, x, qweight, scales, x_hc, hc_post,
                                                             n, k);
        },
        16);
  }
  if (m == 2) {
    return dispatch_sk_1_2_4_8_16(
        sk,
        [&](auto sk_c) {
          return launch_w4a16_m2_hc_inject_slm<sk_c.value>(q, x, qweight, scales, x_hc, hc_post,
                                                           hc_post_stride, n, k);
        },
        16);
  }
  return dispatch_bool(m == 3, [&](auto is_m3) {
    constexpr int kM = is_m3.value ? 3 : 4;
    return dispatch_sk_1_2_4_8_16(
        sk,
        [&](auto sk_c) {
          return launch_w4a16_mb_hc_inject_slm<kM, sk_c.value>(q, x, qweight, scales, x_hc, hc_post,
                                                               hc_post_stride, n, k);
        },
        16);
  });
}

sycl::event launch_w4a16_linear_split(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                      const sycl::half* scales, sycl::half* y0, int n0,
                                      sycl::half* y1, int n1, sycl::half* y2, int n2, int m,
                                      int k) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  if (m <= 0 || n0 <= 0 || n1 < 0 || n2 < 0 || (n0 % kTileN) != 0 || (n1 % kTileN) != 0 ||
      (n2 % kTileN) != 0 || y0 == nullptr || (n1 > 0 && y1 == nullptr) ||
      (n2 > 0 && y2 == nullptr)) {
    throw std::invalid_argument("launch_w4a16_linear_split: invalid arguments");
  }
  if (n1 == 0 && n2 == 0) {
    return launch_w4a16_linear(q, x, qweight, scales, y0, m, n0, k, nullptr);
  }
  if (n1 == 0) {
    y1 = y2;
    n1 = n2;
    y2 = nullptr;
    n2 = 0;
  }

  const int n = n0 + n1 + n2;
  const PlanarSplit3 split{y0, y1, y2, n0, n1, n2, 0u};
  const int sk = select_w4a16_split_k(n, k, false);

  if (m == 1) {
    return dispatch_sk_1_2_4_8_16(sk, [&](auto sk_c) {
      return launch_w4a16_gemv_slm<sk_c.value, true>(q, x, qweight, scales, nullptr, n, k, nullptr,
                                                     split);
    });
  }
  if (m <= 8) {
    return dispatch_mtile_2_8(m, [&](auto m_c) {
      return launch_w4a16_dpas_verify_split_dispatch<m_c.value>(q, x, qweight, scales, n, k, sk,
                                                                split);
    });
  }
  if (m >= 32) {
    return launch_w4a16_dpas_prefill_slm<true>(q, x, qweight, scales, nullptr, m, n, k, nullptr,
                                               split);
  }
  return launch_w4a16_dpas_prefill<true>(q, x, qweight, scales, nullptr, m, n, k, nullptr, split);
}

// ---------------------------------------------------------------------------
// 6. Fused W4A16_G128 Gate + Up Projection + SiLU(gate) * up
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_fused_gate_up_silu_m1(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qw_interleaved,
                                                const sycl::half* sc_interleaved,
                                                sycl::half* out_mid, int inter, int hidden) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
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
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<kSlmBytes>();
        }

        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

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

        slm_reduce_pair_swiglu_m1<SPLIT_K, false>(lid, local_nt, s, nt < num_tiles, gate_acc,
                                                  up_acc, 0.0f, 0.0f, out_mid + nt * kTileN);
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

  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m_blocks), global_n),
                                          sycl::range<2>(1, kLocalN)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          const int mb = static_cast<int>(item.get_global_id(0));
                          const int nt = static_cast<int>(item.get_global_id(1));
                          if (nt >= num_tiles) return;

                          const int m0 = mb * 8;
                          const int valid_rows = ((m - m0) < 8) ? (m - m0) : 8;

                          esimd::simd<float, 64> g0 = 0.0f, g1 = 0.0f;
                          esimd::simd<float, 64> u0 = 0.0f, u1 = 0.0f;

                          const int nkg = num_k_groups;
                          const uint32_t* qw = qw_interleaved;
                          const sycl::half* xp = x;
                          const int hid = hidden;
                          const sycl::half* sc = sc_interleaved;
                          for (int branch = 0; branch < 2; ++branch) {
                            const int tile_idx = 2 * nt + branch;
                            esimd::simd<float, 64> out0 = 0.0f, out1 = 0.0f;
                            const size_t w_base = static_cast<size_t>(tile_idx) * nkg * 256u;
                            const size_t s_base = static_cast<size_t>(tile_idx) * nkg * kTileN;
                            w4a16_dpas8_tile_kloop<true>(xp, qw, sc, w_base, s_base, m0, m,
                                                         valid_rows, hid, nkg, out0, out1);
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
                                eval_swiglu16<false>(join_dpas_row16(g0, g1, r),
                                                     join_dpas_row16(u0, u1, r), 0.0f, 0.0f));
                          }
                        });
}

inline sycl::event launch_fused_gate_up_silu_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                         const uint32_t* qw_interleaved,
                                                         const sycl::half* sc_interleaved,
                                                         sycl::half* out_mid, int m, int inter,
                                                         int hidden) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kBM = 64;
  constexpr int kBNInter = 4;
  constexpr int kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kBSlmBytes = 8u * 16u * 32u * sizeof(sycl::half);
  constexpr uint32_t kSlmBytes = kASlmBytes + kBSlmBytes;

  const int num_tiles = inter / kTileN;
  const int num_k_groups = hidden / kGroup;
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_tiles + kBNInter - 1) / kBNInter;
  const int total_wgs = num_m_wgs * num_n_wgs;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 16u), sycl::range<1>(16)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int group_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        const int nnw = num_n_wgs;
        const int nmw = num_m_wgs;
        int wg_m = 0, wg_n = 0;
        gm_strip_swizzle(group_id, nmw, nnw, kGM, wg_m, wg_n);

        const int tm = lid >> 2;
        const int tn = lid & 3;
        const int u_wt = lid >> 1;
        const int u_ks = lid & 1;

        const int m_wg_base = wg_m * kBM;
        const int nt_wg_base = wg_n * kBNInter;
        const int my_nt = nt_wg_base + tn;
        const int unpack_wt = 2 * nt_wg_base + u_wt;
        const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
        const int a_row0 = m_wg_base + lid * 4;
        const int r0_c = (a_row0 + 0 < m) ? (a_row0 + 0) : (m - 1);
        const int r1_c = (a_row0 + 1 < m) ? (a_row0 + 1) : (m - 1);
        const int r2_c = (a_row0 + 2 < m) ? (a_row0 + 2) : (m - 1);
        const int r3_c = (a_row0 + 3 < m) ? (a_row0 + 3) : (m - 1);

        esimd::simd<float, 64> g0_0 = 0.0f, g0_1 = 0.0f;
        esimd::simd<float, 64> g1_0 = 0.0f, g1_1 = 0.0f;
        esimd::simd<float, 64> u0_0 = 0.0f, u0_1 = 0.0f;
        esimd::simd<float, 64> u1_0 = 0.0f, u1_1 = 0.0f;

        const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * 256u;
        const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kTileN;
        const uint32_t u_b0_off =
            kASlmBytes + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
        const uint32_t u_b1_off =
            kASlmBytes + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 1) * 256);
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

#pragma nounroll
        for (int kg = 0; kg < num_k_groups; ++kg) {
          esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
              sc_interleaved + u_s_base + static_cast<size_t>(kg) * kTileN, kActProps);
#pragma nounroll
          for (int chunk = 0; chunk < 4; ++chunk) {
            const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
            esimd::simd<uint32_t, 32> w32 = esimd::block_load<uint32_t, 32>(
                qw_interleaved + u_w_base + static_cast<size_t>(kg) * 256u + chunk * 64 + u_ks * 32,
                kWeightProps);

            esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
            load_4_rows_32(x, static_cast<size_t>(r0_c) * hidden,
                           static_cast<size_t>(r1_c) * hidden, static_cast<size_t>(r2_c) * hidden,
                           static_cast<size_t>(r3_c) * hidden, k_off, xr0, xr1, xr2, xr3);
            W4A16MoeTrait::store_w4_vnni_slm(w32, scale_h, u_b0_off, u_b1_off);
            pack_4x32_to_slm_ks01(a_slm_rel, 2048u + a_slm_rel, xr0, xr1, xr2, xr3);
            esimd::barrier();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              const uint32_t a_base = static_cast<uint32_t>(ks * 64 + tm * 16) * 32u;
              esimd::simd<sycl::half, 128> A0 = esimd::slm_block_load<sycl::half, 128>(a_base);
              esimd::simd<sycl::half, 128> A1 =
                  esimd::slm_block_load<sycl::half, 128>(a_base + 256u);

              const uint32_t bg_base =
                  kASlmBytes + static_cast<uint32_t>(((2 * tn) * 2 + ks) * 512);
              esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(bg_base);
              esimd::simd<sycl::half, 128> B1 =
                  esimd::slm_block_load<sycl::half, 128>(bg_base + 256u);
              g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A0);
              g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A0);
              g1_0 = xmx::dpas<8, 8, float>(g1_0, B0, A1);
              g1_1 = xmx::dpas<8, 8, float>(g1_1, B1, A1);

              const uint32_t bu_base =
                  kASlmBytes + static_cast<uint32_t>(((2 * tn + 1) * 2 + ks) * 512);
              B0 = esimd::slm_block_load<sycl::half, 128>(bu_base);
              B1 = esimd::slm_block_load<sycl::half, 128>(bu_base + 256u);
              u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A0);
              u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A0);
              u1_0 = xmx::dpas<8, 8, float>(u1_0, B0, A1);
              u1_1 = xmx::dpas<8, 8, float>(u1_1, B1, A1);
            }
            esimd::barrier();
          }
        }

        if (my_nt < num_tiles) {
          const int row_base = m_wg_base + tm * 16;
          auto store_silu_block = [&](int off_r, esimd::simd<float, 64>& ga0,
                                      esimd::simd<float, 64>& ga1, esimd::simd<float, 64>& ua0,
                                      esimd::simd<float, 64>& ua1) SYCL_ESIMD_FUNCTION {
            const int r0 = row_base + off_r;
            if (r0 >= m) return;
            const int valid = ((m - r0) < 8) ? (m - r0) : 8;
            for (int r = 0; r < valid; ++r) {
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r0 + r) * inter + my_nt * kTileN,
                  eval_swiglu16<false>(join_dpas_row16(ga0, ga1, r), join_dpas_row16(ua0, ua1, r),
                                       0.0f, 0.0f));
            }
          };
          store_silu_block(0, g0_0, g0_1, u0_0, u0_1);
          store_silu_block(8, g1_0, g1_1, u1_0, u1_1);
        }
      });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_fused_gate_up_silu_verify_slm(sycl::queue& q, const sycl::half* x,
                                                        const uint32_t* qw_interleaved,
                                                        const sycl::half* sc_interleaved,
                                                        sycl::half* out_mid, int inter,
                                                        int hidden) {
  static_assert(M_TILE >= 2 && M_TILE <= 8, "Alchemist DPAS rcount is 2..8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be 1, 2, 4, 8, or 16");
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * M_TILE) * 64u : 0u;

  const int num_tiles = inter / kTileN;
  const int num_wgs = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;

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

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, M_TILE * 8> g0 = 0.0f, g1 = 0.0f;
        esimd::simd<float, M_TILE * 8> u0 = 0.0f, u1 = 0.0f;

        if (nt < num_tiles && kg_begin < kg_end) {
          const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* gw_ptr = qw_interleaved + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = qw_interleaved + up_w_base + static_cast<size_t>(kg) * 256u;

            if constexpr (M_TILE == 2) {
              esimd::simd<float, kTileN> gg_t0 = 0.0f, gg_t1 = 0.0f, gu_t0 = 0.0f, gu_t1 = 0.0f;
              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                const esimd::simd<float, 32> x0_f =
                    esimd::block_load<sycl::half, 32>(x + k_off, kActProps);
                const esimd::simd<float, 32> x1_f = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(hidden) + k_off, kActProps);
                w4a16_accum_m2_fused(gw64, x0_f, x1_f, gg_t0, gg_t1);
                w4a16_accum_m2_fused(uw64, x0_f, x1_f, gu_t0, gu_t1);
              }
              const esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                  sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              const esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                  sc_interleaved + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              esimd::simd<float, kTileN> gr0 = gg_t0 * gs;
              esimd::simd<float, kTileN> gr1 = gg_t1 * gs;
              esimd::simd<float, kTileN> ur0 = gu_t0 * us;
              esimd::simd<float, kTileN> ur1 = gu_t1 * us;
              g0.template select<8, 1>(0) += gr0.select<8, 1>(0);
              g1.template select<8, 1>(0) += gr0.select<8, 1>(8);
              g0.template select<8, 1>(8) += gr1.select<8, 1>(0);
              g1.template select<8, 1>(8) += gr1.select<8, 1>(8);
              u0.template select<8, 1>(0) += ur0.select<8, 1>(0);
              u1.template select<8, 1>(0) += ur0.select<8, 1>(8);
              u0.template select<8, 1>(8) += ur1.select<8, 1>(0);
              u1.template select<8, 1>(8) += ur1.select<8, 1>(8);
              continue;
            }

            esimd::simd<float, M_TILE * 8> gg0 = 0.0f, gg1 = 0.0f;
            esimd::simd<float, M_TILE * 8> gu0 = 0.0f, gu1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              const size_t chunk_k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
              if constexpr (M_TILE <= 4) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                esimd::simd<sycl::half, M_TILE * 16> A0, A1;
                dpas_load_a_2ks<M_TILE>(x, hidden, chunk_k_off, A0, A1);
                dpas_w32_tile<M_TILE>(gw64.select<32, 1>(0), kBias, A0, gg0, gg1);
                dpas_w32_tile<M_TILE>(uw64.select<32, 1>(0), kBias, A0, gu0, gu1);
                dpas_w32_tile<M_TILE>(gw64.select<32, 1>(32), kBias, A1, gg0, gg1);
                dpas_w32_tile<M_TILE>(uw64.select<32, 1>(32), kBias, A1, gu0, gu1);
              } else if constexpr (M_TILE <= 6) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                  const auto A = dpas_load_a_1ks<M_TILE>(x, hidden, chunk_k_off + ks * 16);
                  dpas_w32_tile<M_TILE>(gw64.select<32, 1>(ks * 32), kBias, A, gg0, gg1);
                  dpas_w32_tile<M_TILE>(uw64.select<32, 1>(ks * 32), kBias, A, gu0, gu1);
                }
              } else {
                {
                  esimd::simd<uint32_t, 64> gw64 =
                      esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                  dpas_w64_branch_2ks<M_TILE>(x, hidden, chunk_k_off, gw64, kBias, gg0, gg1);
                }
                {
                  esimd::simd<uint32_t, 64> uw64 =
                      esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                  dpas_w64_branch_2ks<M_TILE>(x, hidden, chunk_k_off, uw64, kBias, gu0, gu1);
                }
              }
            }

            esimd::simd<sycl::half, 16> gsh = esimd::block_load<sycl::half, 16>(
                sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<sycl::half, 16> ush = esimd::block_load<sycl::half, 16>(
                sc_interleaved + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            dpas_scale_accum<M_TILE>(g0, g1, gg0, gg1, gsh);
            dpas_scale_accum<M_TILE>(u0, u1, gu0, gu1, ush);
          }
        }

        slm_reduce_pair_rows_splitk<M_TILE, SPLIT_K>(
            lid, local_nt, s, nt < num_tiles, M_TILE, false,
            [&](int r, esimd::simd<float, 16>& gv, esimd::simd<float, 16>& uv) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) {
              gv = join_dpas_row16(g0, g1, r);
              uv = join_dpas_row16(u0, u1, r);
            },
            [&](int r, esimd::simd<float, 16> gv, esimd::simd<float, 16> uv) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) {
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r) * inter + nt * kTileN,
                  eval_swiglu16<false>(gv, uv, 0.0f, 0.0f));
            });
      });
}

sycl::event launch_fused_w4a16_gate_up_silu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* qw_interleaved,
                                            const sycl::half* sc_interleaved, sycl::half* out_mid,
                                            int m, int inter, int hidden) {
  const int num_kg = hidden / W4A16G128Spec::kGroupSize;
  if (m == 1) {
    const int sk = clamp_split_k((inter <= 512 && num_kg >= 16) ? 16 : 8, 16, num_kg);
    return dispatch_sk_1_2_4_8_16(sk, [&](auto sk_c) {
      return launch_fused_gate_up_silu_m1<sk_c.value>(q, x, qw_interleaved, sc_interleaved, out_mid,
                                                      inter, hidden);
    });
  }
  if (m <= 8) {
    if (m == 2 && inter <= 512 && num_kg >= 16) {
      return launch_fused_gate_up_silu_verify_slm<2, 16>(q, x, qw_interleaved, sc_interleaved,
                                                         out_mid, inter, hidden);
    }
    const int sk = clamp_split_k(8, 8, num_kg);
    if (sk == 8 || sk == 4) {
      return dispatch_bool(sk == 8, [&](auto is_sk8) {
        constexpr int kSk = is_sk8.value ? 8 : 4;
        return dispatch_mtile_2_8(m, [&](auto m_c) {
          return launch_fused_gate_up_silu_verify_slm<m_c.value, kSk>(
              q, x, qw_interleaved, sc_interleaved, out_mid, inter, hidden);
        });
      });
    }
    return launch_fused_gate_up_silu_dpas(q, x, qw_interleaved, sc_interleaved, out_mid, m, inter,
                                          hidden);
  }
  if (m >= 24) {
    return launch_fused_gate_up_silu_prefill_slm(q, x, qw_interleaved, sc_interleaved, out_mid, m,
                                                 inter, hidden);
  }
  return launch_fused_gate_up_silu_dpas(q, x, qw_interleaved, sc_interleaved, out_mid, m, inter,
                                        hidden);
}

template sycl::event launch_w4a16_dpas_verify<2>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<3>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<4>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<5>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<6>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<7>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);
template sycl::event launch_w4a16_dpas_verify<8>(sycl::queue&, const sycl::half*, const uint32_t*,
                                                 const sycl::half*, sycl::half*, int, int, int,
                                                 const sycl::half*);

}  // namespace xedeek::kernels
