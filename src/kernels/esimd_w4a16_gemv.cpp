#include "kernels/esimd_w4a16_gemv.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

struct EmptyPlanarSplit {};

SYCL_ESIMD_FUNCTION inline sycl::half* planar_split3_dst_ptr(const PlanarSplit3& split, int row,
                                                             int nt) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  const int col = nt * kTileN;
  if (col < split.n0) {
    return static_cast<sycl::half*>(split.y0) +
           static_cast<size_t>(row) * static_cast<size_t>(split.n0) + col;
  }
  if (col < split.n0 + split.n1) {
    return static_cast<sycl::half*>(split.y1) +
           static_cast<size_t>(row) * static_cast<size_t>(split.n1) + (col - split.n0);
  }
  return static_cast<sycl::half*>(split.y2) +
         static_cast<size_t>(row) * static_cast<size_t>(split.n2) + (col - split.n0 - split.n1);
}

SYCL_ESIMD_FUNCTION inline void hc4_inject_tile16(sycl::half* x_hc, const float* hc_post, int row,
                                                  int hc_post_stride, int n, int nt,
                                                  esimd::simd<float, 16> sum) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  const esimd::simd<float, 4> hp = esimd::block_load<float, 4>(
      hc_post + static_cast<size_t>(row) * static_cast<size_t>(hc_post_stride), kMetaProps);
  const size_t h_stride = static_cast<size_t>(n);
  sycl::half* base =
      x_hc + static_cast<size_t>(row) * 4u * h_stride + static_cast<size_t>(nt) * kTileN;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    sycl::half* p = base + static_cast<size_t>(s) * h_stride;
    const esimd::simd<float, kTileN> xs = esimd::block_load<sycl::half, kTileN>(p, kActProps);
    esimd::block_store<sycl::half, kTileN>(
        p, esimd::simd<sycl::half, kTileN>(xs + static_cast<float>(hp[s]) * sum), kStoreProps);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 2. Single-Kernel SLM Split-K W4A16_G128 ESIMD GEMV (M = 1)
//    Measured 334-375 GB/s (74%-83% of raw copy BW) on Intel Arc A770 16GB
//    with 0 bytes GRF spill on acm-g10 AOT.
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const sycl::half* scales,
                                         sycl::half* y, int n, int k,
                                         const sycl::half* residual_add = nullptr,
                                         PlanarSplit3 split_arg = PlanarSplit3{}) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  // Use 16 threads/WG for SPLIT_K>=4 so 320/448/64 N-tile shapes get >=80 WGs
  // on 32 Xe-cores (halving tail-wave imbalance on 14B down 320-tile SK=4).
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 32 (SK<=2) or 16 (SK>=4)
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;
  using OutArg = std::conditional_t<SPLIT_OUT, PlanarSplit3, sycl::half*>;
  using ResArg = std::conditional_t<SPLIT_OUT, EmptyPlanarSplit, const sycl::half*>;
  const OutArg out_arg = [&]() -> OutArg {
    if constexpr (SPLIT_OUT) {
      return split_arg;
    } else {
      return y;
    }
  }();
  const ResArg res_arg = [&]() -> ResArg {
    if constexpr (SPLIT_OUT) {
      return EmptyPlanarSplit{};
    } else {
      return residual_add;
    }
  }();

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

        esimd::simd<float, kTileN> total_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

            // FP32 intra-group accumulation matches M>=2 XMX DPAS FP32 accuracy
            // (eliminating FP16 rounding ties between M=1 decode and M=5 verify).
            esimd::simd<float, kTileN> grp_acc0 = 0.0f;
            esimd::simd<float, kTileN> grp_acc1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

// Zero-shift IEEE-754 FP32 magic unpack (p>>16 + 0x4B/49/47/45):
// produces bit-exact float(u - 8) directly in FP32, eliminating all
// 64 split-SIMD8 hf->f converts and 73% of shifts per 256B load.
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

                grp_acc0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                grp_acc1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                grp_acc0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                grp_acc1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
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
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            total_acc += (grp_acc0 + grp_acc1) * sf;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc;
            if constexpr (SPLIT_OUT) {
              (void)res_arg;
              esimd::simd<sycl::half, kTileN> out_h = sum;
              esimd::block_store<sycl::half, kTileN>(planar_split3_dst_ptr(out_arg, 0, nt), out_h);
            } else {
              if (res_arg != nullptr) {
                sum += esimd::simd<float, kTileN>(
                    esimd::block_load<sycl::half, kTileN>(res_arg + nt * kTileN, kActProps));
              }
              esimd::simd<sycl::half, kTileN> out_h = sum;
              esimd::block_store<sycl::half, kTileN>(out_arg + nt * kTileN, out_h);
            }
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, total_acc);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * kTileN * sizeof(float);
#pragma unroll
            for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
              sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(k_s) *
                                                                         kTileN * sizeof(float));
            }
            if constexpr (SPLIT_OUT) {
              (void)res_arg;
              esimd::simd<sycl::half, kTileN> out_h = sum;
              esimd::block_store<sycl::half, kTileN>(planar_split3_dst_ptr(out_arg, 0, nt), out_h);
            } else {
              if (res_arg != nullptr) {
                sum += esimd::simd<float, kTileN>(
                    esimd::block_load<sycl::half, kTileN>(res_arg + nt * kTileN, kActProps));
              }
              esimd::simd<sycl::half, kTileN> out_h = sum;
              esimd::block_store<sycl::half, kTileN>(out_arg + nt * kTileN, out_h);
            }
          }
        }
      });
}

sycl::event launch_w4a16_gemv_splitk(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add) {
  switch (split_k) {
    case 1:
      return launch_w4a16_gemv_slm<1>(q, x, qweight, scales, y, n, k, residual_add);
    case 2:
      return launch_w4a16_gemv_slm<2>(q, x, qweight, scales, y, n, k, residual_add);
    case 4:
      return launch_w4a16_gemv_slm<4>(q, x, qweight, scales, y, n, k, residual_add);
    case 8:
      return launch_w4a16_gemv_slm<8>(q, x, qweight, scales, y, n, k, residual_add);
    case 16:
      return launch_w4a16_gemv_slm<16>(q, x, qweight, scales, y, n, k, residual_add);
    default:
      return launch_w4a16_gemv_slm<8>(q, x, qweight, scales, y, n, k, residual_add);
  }
}

// ---------------------------------------------------------------------------
// 3. Single-Kernel SLM Split-K W4A16_G128 XMX DPAS Verify GEMM (M in 1..8)
//    256B LSC weight loads + concurrent 64B activation loads + 1-shift VNNI unpack.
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
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;
  using OutArg = std::conditional_t<SPLIT_OUT, PlanarSplit3, sycl::half*>;
  using ResArg = std::conditional_t<SPLIT_OUT, EmptyPlanarSplit, const sycl::half*>;
  const OutArg out_arg = [&]() -> OutArg {
    if constexpr (SPLIT_OUT) {
      return split_arg;
    } else {
      return y;
    }
  }();
  const ResArg res_arg = [&]() -> ResArg {
    if constexpr (SPLIT_OUT) {
      return EmptyPlanarSplit{};
    } else {
      return residual_add;
    }
  }();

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
              // Dual-Row M=2 FP32 magic unpack (0-ULP identical to M=1 GEMV,
              // reads each 256B weight block ONCE and eliminates XMX DPAS + VNNI unpack).
              esimd::simd<float, kTileN> g0_t0 = 0.0f;
              esimd::simd<float, kTileN> g1_t0 = 0.0f;
              esimd::simd<float, kTileN> g0_t1 = 0.0f;
              esimd::simd<float, kTileN> g1_t1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<float, 32> x0_f =
                    esimd::block_load<sycl::half, 32>(x + k_off, kActProps);
                esimd::simd<float, 32> x1_f = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(k) + k_off, kActProps);

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                  esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                  esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                  esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                  esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
                  g0_t0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]);
                  g1_t0 += f4 * static_cast<float>(x0_f[sub * 8 + 4]);
                  g0_t1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]);
                  g1_t1 += f4 * static_cast<float>(x1_f[sub * 8 + 4]);

                  esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                  esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                  esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                  esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
                  g0_t0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]);
                  g1_t0 += f5 * static_cast<float>(x0_f[sub * 8 + 5]);
                  g0_t1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]);
                  g1_t1 += f5 * static_cast<float>(x1_f[sub * 8 + 5]);

                  esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                  esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                  esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                  esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
                  g0_t0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]);
                  g1_t0 += f6 * static_cast<float>(x0_f[sub * 8 + 6]);
                  g0_t1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]);
                  g1_t1 += f6 * static_cast<float>(x1_f[sub * 8 + 6]);

                  esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                  esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                  esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                  esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
                  g0_t0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]);
                  g1_t0 += f7 * static_cast<float>(x0_f[sub * 8 + 7]);
                  g0_t1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]);
                  g1_t1 += f7 * static_cast<float>(x1_f[sub * 8 + 7]);
                }
              }

              esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                  scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              esimd::simd<float, kTileN> r0 = (g0_t0 + g1_t0) * sf;
              esimd::simd<float, kTileN> r1 = (g0_t1 + g1_t1) * sf;
              acc0.template select<8, 1>(0) += r0.select<8, 1>(0);
              acc1.template select<8, 1>(0) += r0.select<8, 1>(8);
              acc0.template select<8, 1>(8) += r1.select<8, 1>(0);
              acc1.template select<8, 1>(8) += r1.select<8, 1>(8);
            } else {
              esimd::simd<float, M_TILE * 8> grp0 = 0.0f;
              esimd::simd<float, M_TILE * 8> grp1 = 0.0f;

              for (int chunk = 0; chunk < 4; ++chunk) {
                // Issue 256B weight load and all M_TILE 64B activation loads into
                // distinct register arrays so all LSC loads fly concurrently (no
                // register-reuse serialization, no dynamic branch inside chunk).
                esimd::simd<uint32_t, 64> w64 =
                    esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);

                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<sycl::half, 32> x_rows[M_TILE];
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  x_rows[r] = esimd::block_load<sycl::half, 32>(
                      x + static_cast<size_t>(r) * k + k_off, kActProps);
                }

                esimd::simd<sycl::half, M_TILE * 16> A0;
                esimd::simd<sycl::half, M_TILE * 16> A1;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  A0.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(0);
                  A1.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(16);
                }

                esimd::simd<sycl::half, 128> B0;
                esimd::simd<sycl::half, 128> B1;
                unpack_w4_k16_to_vnni(w64.select<32, 1>(0), kBias, B0, B1);
                grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A0);
                grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A0);

                unpack_w4_k16_to_vnni(w64.select<32, 1>(32), kBias, B0, B1);
                grp0 = xmx::dpas<8, M_TILE, float>(grp0, B0, A1);
                grp1 = xmx::dpas<8, M_TILE, float>(grp1, B1, A1);
              }

              esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
                  scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
              esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                acc0.template select<8, 1>(r * 8) += grp0.template select<8, 1>(r * 8) * s0;
                acc1.template select<8, 1>(r * 8) += grp1.template select<8, 1>(r * 8) * s1;
              }
            }
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              esimd::simd<float, 16> sum;
              sum.select<8, 1>(0) = acc0.template select<8, 1>(r * 8);
              sum.select<8, 1>(8) = acc1.template select<8, 1>(r * 8);
              if constexpr (SPLIT_OUT) {
                (void)res_arg;
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(planar_split3_dst_ptr(out_arg, r, nt), out_h);
              } else {
                const size_t out_off = static_cast<size_t>(r) * n + nt * kTileN;
                if (res_arg != nullptr) {
                  sum += esimd::simd<float, 16>(
                      esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
                }
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(out_arg + out_off, out_h);
              }
            }
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::simd<float, 16> out_f;
            out_f.select<8, 1>(0) = acc0.template select<8, 1>(r * 8);
            out_f.select<8, 1>(8) = acc1.template select<8, 1>(r * 8);
            esimd::slm_block_store<float, 16>(my_base + r * kRowBytes, out_f);
          }
          esimd::barrier();

          if (nt < num_n_tiles) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
            // Distribute M_TILE rows across SPLIT_K threads (5x-8x faster SLM reduction
            // + parallel residual_add loads + frees acc0/acc1 before barrier).
            for (int r = s; r < M_TILE; r += SPLIT_K) {
              esimd::simd<float, 16> sum =
                  esimd::slm_block_load<float, 16>(nt_base + static_cast<uint32_t>(r) * kRowBytes);
#pragma unroll
              for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
                sum += esimd::slm_block_load<float, 16>(
                    nt_base + static_cast<uint32_t>(k_s) * kThreadSlmBytes +
                    static_cast<uint32_t>(r) * kRowBytes);
              }
              if constexpr (SPLIT_OUT) {
                (void)res_arg;
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(planar_split3_dst_ptr(out_arg, r, nt), out_h);
              } else {
                const size_t out_off = static_cast<size_t>(r) * n + nt * kTileN;
                if (res_arg != nullptr) {
                  sum += esimd::simd<float, 16>(
                      esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
                }
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(out_arg + out_off, out_h);
              }
            }
          }
        }
      });
}

template <int M_TILE>
sycl::event launch_w4a16_dpas_verify(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const sycl::half* scales, sycl::half* y, int n, int k,
                                     int split_k, const sycl::half* residual_add) {
  switch (split_k) {
    case 1:
      return launch_w4a16_dpas_verify_slm<M_TILE, 1>(q, x, qweight, scales, y, n, k, residual_add);
    case 2:
      return launch_w4a16_dpas_verify_slm<M_TILE, 2>(q, x, qweight, scales, y, n, k, residual_add);
    case 4:
      return launch_w4a16_dpas_verify_slm<M_TILE, 4>(q, x, qweight, scales, y, n, k, residual_add);
    case 8:
      return launch_w4a16_dpas_verify_slm<M_TILE, 8>(q, x, qweight, scales, y, n, k, residual_add);
    case 16:
      return launch_w4a16_dpas_verify_slm<M_TILE, 16>(q, x, qweight, scales, y, n, k, residual_add);
    default:
      return launch_w4a16_dpas_verify_slm<M_TILE, 8>(q, x, qweight, scales, y, n, k, residual_add);
  }
}

// ---------------------------------------------------------------------------
// 3b. Arbitrary-M W4A16_G128 XMX DPAS Prefill GEMM (single kernel for M > 8)
//     2D grid of [ceil(M/8), N/16] threads using xmx::dpas<8, 8>.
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
  using OutArg = std::conditional_t<SPLIT_OUT, PlanarSplit3, sycl::half*>;
  using ResArg = std::conditional_t<SPLIT_OUT, EmptyPlanarSplit, const sycl::half*>;
  const OutArg out_arg = [&]() -> OutArg {
    if constexpr (SPLIT_OUT) {
      return split_arg;
    } else {
      return y;
    }
  }();
  const ResArg res_arg = [&]() -> ResArg {
    if constexpr (SPLIT_OUT) {
      return EmptyPlanarSplit{};
    } else {
      return residual_add;
    }
  }();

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
        const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);

        const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

        for (int kg = 0; kg < num_k_groups; ++kg) {
          esimd::simd<float, 64> grp0 = 0.0f;
          esimd::simd<float, 64> grp1 = 0.0f;
          const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

          for (int kstep = 0; kstep < 8; ++kstep) {
            esimd::simd<sycl::half, 128> A = sycl::half(0.0f);
            const size_t k_off = static_cast<size_t>(kg) * kGroup + kstep * 16;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              if (r < valid_rows) {
                A.select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(m0 + r) * k + k_off, kActProps);
              }
            }

            esimd::simd<uint32_t, 32> w32 =
                esimd::block_load<uint32_t, 32>(w_ptr + kstep * 32, kWeightProps);
            esimd::simd<sycl::half, 128> B0;
            esimd::simd<sycl::half, 128> B1;
            esimd_quant::unpack_w4_k16_to_vnni(w32, kBias, B0, B1);
            grp0 = xmx::dpas<8, 8, float>(grp0, B0, A);
            grp1 = xmx::dpas<8, 8, float>(grp1, B1, A);
          }

          esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
              scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
          esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
          esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            acc0.select<8, 1>(r * 8) += grp0.select<8, 1>(r * 8) * s0;
            acc1.select<8, 1>(r * 8) += grp1.select<8, 1>(r * 8) * s1;
          }
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r < valid_rows) {
            esimd::simd<float, 16> sum;
            sum.select<8, 1>(0) = acc0.select<8, 1>(r * 8);
            sum.select<8, 1>(8) = acc1.select<8, 1>(r * 8);
            if constexpr (SPLIT_OUT) {
              (void)res_arg;
              esimd::simd<sycl::half, 16> out_h = sum;
              esimd::block_store<sycl::half, 16>(planar_split3_dst_ptr(out_arg, m0 + r, nt), out_h);
            } else {
              const size_t out_off = static_cast<size_t>(m0 + r) * n + nt * kTileN;
              if (res_arg != nullptr) {
                sum += esimd::simd<float, 16>(
                    esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
              }
              esimd::simd<sycl::half, 16> out_h = sum;
              esimd::block_store<sycl::half, 16>(out_arg + out_off, out_h);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 3c. GM-Swizzled Double-Buffered SLM W4A16_G128 XMX DPAS Prefill GEMM (M >= 32)
//     BM=128, BN=128, BK=32, 32 threads/WG (4 in M x 8 in N), 32x16/thread.
//     - GM=8 L2 strip swizzling shares B tiles across concurrent M-tiles and A
//       tiles across concurrent N-tiles in A770's 16 MB L2 cache.
//     - 32 KB ping-pong SLM (2 x [8 KB A_slm + 8 KB VNNI B_slm] = 2 WGs/Xe-core)
//       overlaps branchless global LSC loads with 16 xmx::dpas<8,8> per stage and
//       halves SLM barriers (1 barrier/chunk, 2x128B coalesced A SLM stores,
//       8x B dequant reuse, 0 B GRF spill on acm-g10).
// ---------------------------------------------------------------------------
template <bool SPLIT_OUT = false>
inline sycl::event launch_w4a16_dpas_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                 const uint32_t* qweight, const sycl::half* scales,
                                                 sycl::half* y, int m, int n, int k,
                                                 const sycl::half* residual_add = nullptr,
                                                 PlanarSplit3 split_arg = PlanarSplit3{}) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kBM = 128;
  constexpr int kBNTiles = 8;                                      // BN = 128
  constexpr int kGM = 8;                                           // L2 row-strip swizzle height
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);  // 8192
  constexpr uint32_t kBSlmBytes = kBNTiles * 16u * 32u * sizeof(sycl::half);  // 8192
  constexpr uint32_t kStageBytes = kASlmBytes + kBSlmBytes;                   // 16384
  constexpr uint32_t kSlmBytes = 2u * kStageBytes;                            // 32768

  const int num_n_tiles = n / kTileN;
  const int num_k_groups = k / kGroup;
  const int total_chunks = num_k_groups * 4;
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_n_tiles + kBNTiles - 1) / kBNTiles;
  const int total_wgs = num_m_wgs * num_n_wgs;
  using OutArg = std::conditional_t<SPLIT_OUT, PlanarSplit3, sycl::half*>;
  using ResArg = std::conditional_t<SPLIT_OUT, EmptyPlanarSplit, const sycl::half*>;
  const OutArg out_arg = [&]() -> OutArg {
    if constexpr (SPLIT_OUT) {
      return split_arg;
    } else {
      return y;
    }
  }();
  const ResArg res_arg = [&]() -> ResArg {
    if constexpr (SPLIT_OUT) {
      return EmptyPlanarSplit{};
    } else {
      return residual_add;
    }
  }();

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 32u), sycl::range<1>(32)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int group_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        // GM-strip L2 tile swizzle: group concurrent WGs into [gm_eff x BN] strips
        // so all 32 Xe-cores share both A strips and B column tiles in 16 MB L2.
        const int strip_wgs = kGM * num_n_wgs;
        const int strip_idx = group_id / strip_wgs;
        const int m_strip_base = strip_idx * kGM;
        const int rem_m = num_m_wgs - m_strip_base;
        const int gm_eff = (rem_m < kGM) ? rem_m : kGM;
        const int in_strip = group_id - strip_idx * strip_wgs;
        const int wg_n = in_strip / gm_eff;
        const int wg_m = m_strip_base + (in_strip - wg_n * gm_eff);

        const int tm = lid >> 3;      // 0..3 (32 rows per thread)
        const int tn = lid & 7;       // 0..7 (16 cols per thread)
        const int u_nt = lid >> 2;    // 0..7 (which N-tile to unpack)
        const int u_sub = lid & 3;    // 0..3 (which k_sub in BK=32)
        const int u_ks = u_sub >> 1;  // 0..1
        const int u_hd = u_sub & 1;   // 0..1

        const int m_wg_base = wg_m * kBM;
        const int nt_wg_base = wg_n * kBNTiles;
        const int my_nt = nt_wg_base + tn;
        const int unpack_nt = nt_wg_base + u_nt;
        const int safe_u_nt = (unpack_nt < num_n_tiles) ? unpack_nt : (num_n_tiles - 1);
        const int a_row0 = m_wg_base + lid * 4;
        const uint32_t r0_off =
            static_cast<uint32_t>(((a_row0 + 0 < m) ? (a_row0 + 0) : (m - 1)) * k);
        const uint32_t r1_off =
            static_cast<uint32_t>(((a_row0 + 1 < m) ? (a_row0 + 1) : (m - 1)) * k);
        const uint32_t r2_off =
            static_cast<uint32_t>(((a_row0 + 2 < m) ? (a_row0 + 2) : (m - 1)) * k);
        const uint32_t r3_off =
            static_cast<uint32_t>(((a_row0 + 3 < m) ? (a_row0 + 3) : (m - 1)) * k);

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

          esimd::simd<sycl::half, 64> a_ks0;
          esimd::simd<sycl::half, 64> a_ks1;
          a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
          a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
          a_ks0.select<16, 1>(32) = xr2.select<16, 1>(0);
          a_ks0.select<16, 1>(48) = xr3.select<16, 1>(0);
          a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
          a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
          a_ks1.select<16, 1>(32) = xr2.select<16, 1>(16);
          a_ks1.select<16, 1>(48) = xr3.select<16, 1>(16);
          esimd::slm_block_store<sycl::half, 64>(stage_off + a_slm_rel, a_ks0);
          esimd::slm_block_store<sycl::half, 64>(stage_off + 4096u + a_slm_rel, a_ks1);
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

        // Prologue: load step 0 into SLM stage 0
        {
          esimd::simd<sycl::half, 16> s0 =
              esimd::block_load<sycl::half, 16>(scales + u_s_base, kActProps);
          esimd::simd<uint32_t, 16> p0 =
              esimd::block_load<uint32_t, 16>(qweight + u_w_base, kWeightProps);
          esimd::simd<sycl::half, 32> xr0 =
              esimd::block_load<sycl::half, 32>(x + r0_off, kActProps);
          esimd::simd<sycl::half, 32> xr1 =
              esimd::block_load<sycl::half, 32>(x + r1_off, kActProps);
          esimd::simd<sycl::half, 32> xr2 =
              esimd::block_load<sycl::half, 32>(x + r2_off, kActProps);
          esimd::simd<sycl::half, 32> xr3 =
              esimd::block_load<sycl::half, 32>(x + r3_off, kActProps);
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
          esimd::simd<sycl::half, 32> xr0 =
              esimd::block_load<sycl::half, 32>(x + (r0_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr1 =
              esimd::block_load<sycl::half, 32>(x + (r1_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr2 =
              esimd::block_load<sycl::half, 32>(x + (r2_off + k_off), kActProps);
          esimd::simd<sycl::half, 32> xr3 =
              esimd::block_load<sycl::half, 32>(x + (r3_off + k_off), kActProps);

          const uint32_t cur_stage_off = static_cast<uint32_t>(step & 1) * kStageBytes;
          const uint32_t nxt_stage_off = (nxt_step & 1u) * kStageBytes;

          compute_stage_dpas(cur_stage_off);
          store_stage_slm(nxt_stage_off, xr0, xr1, xr2, xr3, nxt_p32, nxt_scale);
          esimd::barrier();
        }

        // Epilogue: final chunk DPAS
        compute_stage_dpas(static_cast<uint32_t>((total_chunks - 1) & 1) * kStageBytes);

        if (my_nt < num_n_tiles) {
          const int row_base = m_wg_base + tm * 32;
          auto store_block = [&](int off_r, esimd::simd<float, 64>& a0,
                                 esimd::simd<float, 64>& a1) SYCL_ESIMD_FUNCTION {
            const int r0 = row_base + off_r;
            if (r0 >= m) return;
            const int valid = ((m - r0) < 8) ? (m - r0) : 8;
            for (int r = 0; r < valid; ++r) {
              esimd::simd<float, 16> sum;
              sum.select<8, 1>(0) = a0.select<8, 1>(r * 8);
              sum.select<8, 1>(8) = a1.select<8, 1>(r * 8);
              if constexpr (SPLIT_OUT) {
                (void)res_arg;
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(planar_split3_dst_ptr(out_arg, r0 + r, my_nt),
                                                   out_h, kStoreStreamingProps);
              } else {
                const size_t out_off = static_cast<size_t>(r0 + r) * n + my_nt * kTileN;
                if (res_arg != nullptr) {
                  sum += esimd::simd<float, 16>(
                      esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
                }
                esimd::simd<sycl::half, 16> out_h = sum;
                esimd::block_store<sycl::half, 16>(out_arg + out_off, out_h, kStoreStreamingProps);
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
  switch (split_k) {
    case 1:
      return launch_w4a16_dpas_verify_slm<M_TILE, 1, true>(q, x, qweight, scales, nullptr, n, k,
                                                           nullptr, split);
    case 2:
      return launch_w4a16_dpas_verify_slm<M_TILE, 2, true>(q, x, qweight, scales, nullptr, n, k,
                                                           nullptr, split);
    case 4:
      return launch_w4a16_dpas_verify_slm<M_TILE, 4, true>(q, x, qweight, scales, nullptr, n, k,
                                                           nullptr, split);
    case 8:
      return launch_w4a16_dpas_verify_slm<M_TILE, 8, true>(q, x, qweight, scales, nullptr, n, k,
                                                           nullptr, split);
    case 16:
      return launch_w4a16_dpas_verify_slm<M_TILE, 16, true>(q, x, qweight, scales, nullptr, n, k,
                                                            nullptr, split);
    default:
      return launch_w4a16_dpas_verify_slm<M_TILE, 8, true>(q, x, qweight, scales, nullptr, n, k,
                                                           nullptr, split);
  }
}

}  // namespace

// Unified W4A16_G128 linear dispatcher across Decode (M=1), Verify (M=2..8), and Prefill (M>8).
// Optional `residual_add` (may alias `y` for in-place `y += x * W^T`) fuses residual add in FP32.
sycl::event launch_w4a16_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const sycl::half* scales, sycl::half* y, int m, int n, int k,
                                const sycl::half* residual_add) {
  const int num_kg = k / W4A16G128Spec::kGroupSize;
  auto clamp_sk = [&](int desired, int max_sk) {
    int sk = std::min(desired, max_sk);
    while (sk > 1 && num_kg < sk) sk /= 2;
    return sk;
  };

  if (m == 1) {
    const int num_n_tiles = n / W4A16G128Spec::kTileN;
    // Huge-N W4 lm_head (9496 tiles) saturates all 4096 HW threads at SK=1 (0 barriers);
    // narrow-N 0.6B layers (64 tiles) use SK=16 (64 WGs = 2/Xe-core);
    // tall-K down proj (14B 5120x17408, 8B 4096x12288) prefers SK=4 (353.7 GB/s, better
    // DRAM row locality over 34 k_groups/thread); large N>=12288 gate/up uses SK=16;
    // medium shapes (qkv/o) use SK=8 with kLocal=16 (exact multiples of 32 Xe-cores).
    const int desired = (num_n_tiles >= 4096)                  ? 1
                        : (num_n_tiles <= 128 && num_kg >= 16) ? 16
                        : (num_n_tiles >= 256 && num_kg >= 96) ? 4
                        : (n >= 12288 && k <= 8192)            ? 16
                                                               : 8;
    return launch_w4a16_gemv_splitk(q, x, qweight, scales, y, n, k, clamp_sk(desired, 16),
                                    residual_add);
  }
  if (m <= 8) {
    const int num_n_tiles = n / W4A16G128Spec::kTileN;
    // Huge-N W4 lm_head uses SK=1; narrow 0.6B layers (<=128 tiles) use SK=16;
    // tall-K down proj (14B 5120x17408, 8B 4096x12288) prefers SK=4 (248.7 vs 234.5 GB/s,
    // 2x longer contiguous DRAM streaming & half SLM reduction overhead);
    // medium shapes (qkv=448, o=320 tiles) use SK=8.
    const int desired = (num_n_tiles >= 4096)                  ? 1
                        : (num_n_tiles <= 128 && num_kg >= 16) ? 16
                        : (num_n_tiles >= 256 && num_kg >= 96) ? 4
                                                               : 8;
    const int sk = clamp_sk(desired, 16);
    switch (m) {
      case 2:
        return launch_w4a16_dpas_verify<2>(q, x, qweight, scales, y, n, k, sk, residual_add);
      case 3:
        return launch_w4a16_dpas_verify<3>(q, x, qweight, scales, y, n, k, sk, residual_add);
      case 4:
        return launch_w4a16_dpas_verify<4>(q, x, qweight, scales, y, n, k, sk, residual_add);
      case 5:
        return launch_w4a16_dpas_verify<5>(q, x, qweight, scales, y, n, k, sk, residual_add);
      case 6:
        return launch_w4a16_dpas_verify<6>(q, x, qweight, scales, y, n, k, sk, residual_add);
      case 7:
        return launch_w4a16_dpas_verify<7>(q, x, qweight, scales, y, n, k, sk, residual_add);
      default:
        return launch_w4a16_dpas_verify<8>(q, x, qweight, scales, y, n, k, sk, residual_add);
    }
  }
  if (m >= 32) {
    return launch_w4a16_dpas_prefill_slm(q, x, qweight, scales, y, m, n, k, residual_add);
  }
  return launch_w4a16_dpas_prefill(q, x, qweight, scales, y, m, n, k, residual_add);
}

// ---------------------------------------------------------------------------
// 3c. W4A16_G128 M=1 & M=2 Linear with Fused 4-Stream HC Post-Injection Epilogue
//     Zero intermediate DRAM write/read and eliminates hc_block_inject launch.
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_gemv_hc_inject_slm(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* qweight,
                                                   const sycl::half* scales, sycl::half* x_hc,
                                                   const float* hc_post, int n, int k) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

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

        esimd::simd<float, kTileN> total_acc = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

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

                grp_acc0 +=
                    (b0.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 0]);
                grp_acc1 +=
                    (b4.bit_cast_view<float>() - 8388616.0f) * static_cast<float>(x_f[sub * 8 + 4]);
                grp_acc0 +=
                    (b1.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 1]);
                grp_acc1 +=
                    (b5.bit_cast_view<float>() - 524296.0f) * static_cast<float>(x_f[sub * 8 + 5]);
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
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            total_acc += (grp_acc0 + grp_acc1) * sf;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            hc4_inject_tile16(x_hc, hc_post, 0, 0, n, nt, total_acc);
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, total_acc);
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * kTileN * sizeof(float);
#pragma unroll
            for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
              sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(k_s) *
                                                                         kTileN * sizeof(float));
            }
            hc4_inject_tile16(x_hc, hc_post, 0, 0, n, nt, sum);
          }
        }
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
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 2u * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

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

        esimd::simd<float, kTileN> acc_t0 = 0.0f;
        esimd::simd<float, kTileN> acc_t1 = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g0_t0 = 0.0f;
            esimd::simd<float, kTileN> g1_t0 = 0.0f;
            esimd::simd<float, kTileN> g0_t1 = 0.0f;
            esimd::simd<float, kTileN> g1_t1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
              esimd::simd<float, 32> x0_f = esimd::block_load<sycl::half, 32>(x + k_off, kActProps);
              esimd::simd<float, 32> x1_f =
                  esimd::block_load<sycl::half, 32>(x + static_cast<size_t>(k) + k_off, kActProps);

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
                g0_t0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]);
                g1_t0 += f4 * static_cast<float>(x0_f[sub * 8 + 4]);
                g0_t1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]);
                g1_t1 += f4 * static_cast<float>(x1_f[sub * 8 + 4]);

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
                g0_t0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]);
                g1_t0 += f5 * static_cast<float>(x0_f[sub * 8 + 5]);
                g0_t1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]);
                g1_t1 += f5 * static_cast<float>(x1_f[sub * 8 + 5]);

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
                g0_t0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]);
                g1_t0 += f6 * static_cast<float>(x0_f[sub * 8 + 6]);
                g0_t1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]);
                g1_t1 += f6 * static_cast<float>(x1_f[sub * 8 + 6]);

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
                g0_t0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]);
                g1_t0 += f7 * static_cast<float>(x0_f[sub * 8 + 7]);
                g0_t1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]);
                g1_t1 += f7 * static_cast<float>(x1_f[sub * 8 + 7]);
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            acc_t0 += (g0_t0 + g1_t0) * sf;
            acc_t1 += (g0_t1 + g1_t1) * sf;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            hc4_inject_tile16(x_hc, hc_post, 0, hc_post_stride, n, nt, acc_t0);
            hc4_inject_tile16(x_hc, hc_post, 1, hc_post_stride, n, nt, acc_t1);
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
          esimd::slm_block_store<float, kTileN>(my_base, acc_t0);
          esimd::slm_block_store<float, kTileN>(my_base + kRowBytes, acc_t1);
          esimd::barrier();

          if (nt < num_n_tiles) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
            for (int r = s; r < 2; r += SPLIT_K) {
              esimd::simd<float, kTileN> sum = esimd::slm_block_load<float, kTileN>(
                  nt_base + static_cast<uint32_t>(r) * kRowBytes);
#pragma unroll
              for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
                sum += esimd::slm_block_load<float, kTileN>(
                    nt_base + static_cast<uint32_t>(k_s) * kThreadSlmBytes +
                    static_cast<uint32_t>(r) * kRowBytes);
              }
              hc4_inject_tile16(x_hc, hc_post, r, hc_post_stride, n, nt, sum);
            }
          }
        }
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
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = k / kGroup;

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

        esimd::simd<float, kTileN> acc[M_TILE];
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          const size_t k_sz = static_cast<size_t>(k);

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g_acc[M_TILE];
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) g_acc[r] = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              esimd::simd<uint32_t, 64> w64 =
                  esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
              const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
              esimd::simd<float, 32> x_f[M_TILE];
#pragma unroll
              for (int r = 0; r < M_TILE; ++r) {
                x_f[r] = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(r) * k_sz + k_off, kActProps);
              }

#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  g_acc[r] += f0 * static_cast<float>(x_f[r][sub * 8 + 0]) +
                              f4 * static_cast<float>(x_f[r][sub * 8 + 4]);
                }

                esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  g_acc[r] += f1 * static_cast<float>(x_f[r][sub * 8 + 1]) +
                              f5 * static_cast<float>(x_f[r][sub * 8 + 5]);
                }

                esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  g_acc[r] += f2 * static_cast<float>(x_f[r][sub * 8 + 2]) +
                              f6 * static_cast<float>(x_f[r][sub * 8 + 6]);
                }

                esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  g_acc[r] += f3 * static_cast<float>(x_f[r][sub * 8 + 3]) +
                              f7 * static_cast<float>(x_f[r][sub * 8 + 7]);
                }
              }
            }

            esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                scales + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              acc[r] += g_acc[r] * sf;
            }
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              hc4_inject_tile16(x_hc, hc_post, r, hc_post_stride, n, nt, acc[r]);
            }
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::slm_block_store<float, kTileN>(my_base + static_cast<uint32_t>(r) * kRowBytes,
                                                  acc[r]);
          }
          esimd::barrier();

          if (nt < num_n_tiles) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
            for (int r = s; r < M_TILE; r += SPLIT_K) {
              esimd::simd<float, kTileN> sum = esimd::slm_block_load<float, kTileN>(
                  nt_base + static_cast<uint32_t>(r) * kRowBytes);
#pragma unroll
              for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
                sum += esimd::slm_block_load<float, kTileN>(
                    nt_base + static_cast<uint32_t>(k_s) * kThreadSlmBytes +
                    static_cast<uint32_t>(r) * kRowBytes);
              }
              hc4_inject_tile16(x_hc, hc_post, r, hc_post_stride, n, nt, sum);
            }
          }
        }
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
  const int num_kg = k / kGroup;
  const int num_n_tiles = n / kTileN;
  auto clamp_sk = [&](int desired, int max_sk) {
    int sk = std::min(desired, max_sk);
    while (sk > 1 && num_kg < sk) sk /= 2;
    return sk;
  };
  const int desired = (num_n_tiles >= 4096)                  ? 1
                      : (num_n_tiles <= 128 && num_kg >= 16) ? 16
                      : (num_n_tiles >= 256 && num_kg >= 96) ? 4
                                                             : 8;
  const int sk = clamp_sk(desired, 16);
  if (m == 1) {
    switch (sk) {
      case 1:
        return launch_w4a16_gemv_hc_inject_slm<1>(q, x, qweight, scales, x_hc, hc_post, n, k);
      case 2:
        return launch_w4a16_gemv_hc_inject_slm<2>(q, x, qweight, scales, x_hc, hc_post, n, k);
      case 4:
        return launch_w4a16_gemv_hc_inject_slm<4>(q, x, qweight, scales, x_hc, hc_post, n, k);
      case 8:
        return launch_w4a16_gemv_hc_inject_slm<8>(q, x, qweight, scales, x_hc, hc_post, n, k);
      default:
        return launch_w4a16_gemv_hc_inject_slm<16>(q, x, qweight, scales, x_hc, hc_post, n, k);
    }
  }
  if (m == 2) {
    switch (sk) {
      case 1:
        return launch_w4a16_m2_hc_inject_slm<1>(q, x, qweight, scales, x_hc, hc_post,
                                                hc_post_stride, n, k);
      case 2:
        return launch_w4a16_m2_hc_inject_slm<2>(q, x, qweight, scales, x_hc, hc_post,
                                                hc_post_stride, n, k);
      case 4:
        return launch_w4a16_m2_hc_inject_slm<4>(q, x, qweight, scales, x_hc, hc_post,
                                                hc_post_stride, n, k);
      case 8:
        return launch_w4a16_m2_hc_inject_slm<8>(q, x, qweight, scales, x_hc, hc_post,
                                                hc_post_stride, n, k);
      default:
        return launch_w4a16_m2_hc_inject_slm<16>(q, x, qweight, scales, x_hc, hc_post,
                                                 hc_post_stride, n, k);
    }
  }
  if (m == 3) {
    switch (sk) {
      case 1:
        return launch_w4a16_mb_hc_inject_slm<3, 1>(q, x, qweight, scales, x_hc, hc_post,
                                                   hc_post_stride, n, k);
      case 2:
        return launch_w4a16_mb_hc_inject_slm<3, 2>(q, x, qweight, scales, x_hc, hc_post,
                                                   hc_post_stride, n, k);
      case 4:
        return launch_w4a16_mb_hc_inject_slm<3, 4>(q, x, qweight, scales, x_hc, hc_post,
                                                   hc_post_stride, n, k);
      case 8:
        return launch_w4a16_mb_hc_inject_slm<3, 8>(q, x, qweight, scales, x_hc, hc_post,
                                                   hc_post_stride, n, k);
      default:
        return launch_w4a16_mb_hc_inject_slm<3, 16>(q, x, qweight, scales, x_hc, hc_post,
                                                    hc_post_stride, n, k);
    }
  }
  switch (sk) {
    case 1:
      return launch_w4a16_mb_hc_inject_slm<4, 1>(q, x, qweight, scales, x_hc, hc_post,
                                                 hc_post_stride, n, k);
    case 2:
      return launch_w4a16_mb_hc_inject_slm<4, 2>(q, x, qweight, scales, x_hc, hc_post,
                                                 hc_post_stride, n, k);
    case 4:
      return launch_w4a16_mb_hc_inject_slm<4, 4>(q, x, qweight, scales, x_hc, hc_post,
                                                 hc_post_stride, n, k);
    case 8:
      return launch_w4a16_mb_hc_inject_slm<4, 8>(q, x, qweight, scales, x_hc, hc_post,
                                                 hc_post_stride, n, k);
    default:
      return launch_w4a16_mb_hc_inject_slm<4, 16>(q, x, qweight, scales, x_hc, hc_post,
                                                  hc_post_stride, n, k);
  }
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
  const int num_kg = k / W4A16G128Spec::kGroupSize;
  const int num_n_tiles = n / kTileN;
  auto clamp_sk = [&](int desired, int max_sk) {
    int sk = std::min(desired, max_sk);
    while (sk > 1 && num_kg < sk) sk /= 2;
    return sk;
  };
  const int desired = (num_n_tiles >= 4096)                  ? 1
                      : (num_n_tiles <= 128 && num_kg >= 16) ? 16
                      : (num_n_tiles >= 256 && num_kg >= 96) ? 4
                                                             : 8;
  const int sk = clamp_sk(desired, 16);

  if (m == 1) {
    switch (sk) {
      case 1:
        return launch_w4a16_gemv_slm<1, true>(q, x, qweight, scales, nullptr, n, k, nullptr, split);
      case 2:
        return launch_w4a16_gemv_slm<2, true>(q, x, qweight, scales, nullptr, n, k, nullptr, split);
      case 4:
        return launch_w4a16_gemv_slm<4, true>(q, x, qweight, scales, nullptr, n, k, nullptr, split);
      case 8:
        return launch_w4a16_gemv_slm<8, true>(q, x, qweight, scales, nullptr, n, k, nullptr, split);
      case 16:
        return launch_w4a16_gemv_slm<16, true>(q, x, qweight, scales, nullptr, n, k, nullptr,
                                               split);
      default:
        return launch_w4a16_gemv_slm<8, true>(q, x, qweight, scales, nullptr, n, k, nullptr, split);
    }
  }
  if (m <= 8) {
    switch (m) {
      case 2:
        return launch_w4a16_dpas_verify_split_dispatch<2>(q, x, qweight, scales, n, k, sk, split);
      case 3:
        return launch_w4a16_dpas_verify_split_dispatch<3>(q, x, qweight, scales, n, k, sk, split);
      case 4:
        return launch_w4a16_dpas_verify_split_dispatch<4>(q, x, qweight, scales, n, k, sk, split);
      case 5:
        return launch_w4a16_dpas_verify_split_dispatch<5>(q, x, qweight, scales, n, k, sk, split);
      case 6:
        return launch_w4a16_dpas_verify_split_dispatch<6>(q, x, qweight, scales, n, k, sk, split);
      case 7:
        return launch_w4a16_dpas_verify_split_dispatch<7>(q, x, qweight, scales, n, k, sk, split);
      default:
        return launch_w4a16_dpas_verify_split_dispatch<8>(q, x, qweight, scales, n, k, sk, split);
    }
  }
  if (m >= 32) {
    return launch_w4a16_dpas_prefill_slm<true>(q, x, qweight, scales, nullptr, m, n, k, nullptr,
                                               split);
  }
  return launch_w4a16_dpas_prefill<true>(q, x, qweight, scales, nullptr, m, n, k, nullptr, split);
}

// ---------------------------------------------------------------------------
// 4. Kernel 7: Fused W4A16_G128 Gate + Up Projection + SiLU(gate) * up
//    Consumes interleaved W_gate_up ([gate_tile_t, up_tile_t]) so each thread
//    loads x ONCE, computes both gate and up, and writes SiLU(gate)*up in FP16
//    directly without materializing 2x intermediate_size buffers in VRAM!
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
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 32 (SK<=4) or 16 (SK>=8)
  // Store both gate[16] and up[16] per thread in SLM = 128 bytes/thread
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
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            const uint32_t* gw_ptr = qw_interleaved + gate_w_base + static_cast<size_t>(kg) * 256u;
            const uint32_t* uw_ptr = qw_interleaved + up_w_base + static_cast<size_t>(kg) * 256u;

            esimd::simd<float, kTileN> g_f0 = 0.0f;
            esimd::simd<float, kTileN> g_f1 = 0.0f;
            esimd::simd<float, kTileN> u_f0 = 0.0f;
            esimd::simd<float, kTileN> u_f1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              // Issue both 256B weight loads (gate + up) and 64B activation load
              // concurrently so up weights arrive while gate unpack+FMA runs!
              esimd::simd<uint32_t, 64> gw64 =
                  esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
              esimd::simd<uint32_t, 64> uw64 =
                  esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
              esimd::simd<float, 32> x_f =
                  esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);

// Zero-shift IEEE-754 FP32 magic unpack (eliminates 128 split-SIMD8
// hf->f converts and 73% of shifts per 512B gate+up chunk!).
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
                sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                sc_interleaved + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            gate_acc += (g_f0 + g_f1) * gs;
            up_acc += (u_f0 + u_f1) * us;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_tiles) {
            esimd::simd<float, kTileN> silu_g = gate_acc / (1.0f + esimd::exp(-gate_acc));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + nt * kTileN, esimd::simd<sycl::half, kTileN>(silu_g * up_acc));
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 2 * kTileN * sizeof(float);
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + kTileN * sizeof(float), up_acc);
          esimd::barrier();

          if (s == 0 && nt < num_tiles) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
            const uint32_t base_off =
                static_cast<uint32_t>(local_nt * SPLIT_K) * 2 * kTileN * sizeof(float);
#pragma unroll
            for (int ks = 1; ks < SPLIT_K; ++ks) {
              const uint32_t off =
                  base_off + static_cast<uint32_t>(ks) * 2 * kTileN * sizeof(float);
              g_sum += esimd::slm_block_load<float, kTileN>(off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kTileN * sizeof(float));
            }
            esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(out_mid + nt * kTileN,
                                                   esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
          }
        }
      });
}

// Multi-token (Verify / Prefill) fused Gate+Up+SiLU using 2D DPAS<8, 8>.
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

        const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);

        esimd::simd<float, 64> g0 = 0.0f;
        esimd::simd<float, 64> g1 = 0.0f;
        esimd::simd<float, 64> u0 = 0.0f;
        esimd::simd<float, 64> u1 = 0.0f;

        for (int branch = 0; branch < 2; ++branch) {
          const int tile_idx = 2 * nt + branch;
          esimd::simd<float, 64> out0 = 0.0f;
          esimd::simd<float, 64> out1 = 0.0f;
          const size_t w_base = static_cast<size_t>(tile_idx) * num_k_groups * 256u;
          const size_t s_base = static_cast<size_t>(tile_idx) * num_k_groups * kTileN;

          for (int kg = 0; kg < num_k_groups; ++kg) {
            esimd::simd<float, 64> grp0 = 0.0f;
            esimd::simd<float, 64> grp1 = 0.0f;
            const uint32_t* w_ptr = qw_interleaved + w_base + static_cast<size_t>(kg) * 256u;

            for (int kstep = 0; kstep < 8; ++kstep) {
              esimd::simd<sycl::half, 128> A = sycl::half(0.0f);
              const size_t k_off = static_cast<size_t>(kg) * kGroup + kstep * 16;
#pragma unroll
              for (int r = 0; r < 8; ++r) {
                const int rc = (m0 + r < m) ? (m0 + r) : (m - 1);
                A.select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(rc) * hidden + k_off, kActProps);
              }

              esimd::simd<uint32_t, 32> w32 =
                  esimd::block_load<uint32_t, 32>(w_ptr + kstep * 32, kWeightProps);
              esimd::simd<sycl::half, 128> B0;
              esimd::simd<sycl::half, 128> B1;
              esimd_quant::unpack_w4_k16_to_vnni(w32, kBias, B0, B1);
              grp0 = xmx::dpas<8, 8, float>(grp0, B0, A);
              grp1 = xmx::dpas<8, 8, float>(grp1, B1, A);
            }

            esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
                sc_interleaved + s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
            esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              out0.select<8, 1>(r * 8) += grp0.select<8, 1>(r * 8) * s0;
              out1.select<8, 1>(r * 8) += grp1.select<8, 1>(r * 8) * s1;
            }
          }

          if (branch == 0) {
            g0 = out0;
            g1 = out1;
          } else {
            u0 = out0;
            u1 = out1;
          }
        }

        for (int r = 0; r < valid_rows; ++r) {
          esimd::simd<float, 8> gv0 = g0.select<8, 1>(r * 8);
          esimd::simd<float, 8> gv1 = g1.select<8, 1>(r * 8);
          esimd::simd<float, 8> uv0 = u0.select<8, 1>(r * 8);
          esimd::simd<float, 8> uv1 = u1.select<8, 1>(r * 8);

          esimd::simd<sycl::half, 16> out_h;
          out_h.select<8, 1>(0) = (gv0 / (1.0f + esimd::exp(-gv0))) * uv0;
          out_h.select<8, 1>(8) = (gv1 / (1.0f + esimd::exp(-gv1))) * uv1;
          esimd::block_store<sycl::half, 16>(
              out_mid + static_cast<size_t>(m0 + r) * inter + nt * kTileN, out_h);
        }
      });
}

// GM-Swizzled SLM-Tiled Cooperative Fused Gate+Up+SiLU DPAS for Prefill (M >= 24).
// BM=64, BN_inter=64 (4 gate + 4 up tiles = 8 weight tiles), BK=32, 16 threads/WG.
// 12 KB SLM (4 KB A_slm + 8 KB B_slm) + GM=8 L2 strip swizzling + 64B coalesced SLM A stores.
inline sycl::event launch_fused_gate_up_silu_prefill_slm(sycl::queue& q, const sycl::half* x,
                                                         const uint32_t* qw_interleaved,
                                                         const sycl::half* sc_interleaved,
                                                         sycl::half* out_mid, int m, int inter,
                                                         int hidden) {
  constexpr int kTileN = W4A16G128Spec::kTileN;      // 16
  constexpr int kGroup = W4A16G128Spec::kGroupSize;  // 128
  constexpr int kBM = 64;
  constexpr int kBNInter = 4;  // 4 inter tiles = 4 gate + 4 up = 8 weight tiles
  constexpr int kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);       // 4096
  constexpr uint32_t kBSlmBytes = 8u * 16u * 32u * sizeof(sycl::half);  // 8192
  constexpr uint32_t kSlmBytes = kASlmBytes + kBSlmBytes;               // 12288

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

        const int strip_wgs = kGM * num_n_wgs;
        const int strip_idx = group_id / strip_wgs;
        const int m_strip_base = strip_idx * kGM;
        const int rem_m = num_m_wgs - m_strip_base;
        const int gm_eff = (rem_m < kGM) ? rem_m : kGM;
        const int in_strip = group_id - strip_idx * strip_wgs;
        const int wg_n = in_strip / gm_eff;
        const int wg_m = m_strip_base + (in_strip - wg_n * gm_eff);

        const int tm = lid >> 2;    // 0..3 (16 rows per thread)
        const int tn = lid & 3;     // 0..3 (1 inter tile = gate + up)
        const int u_wt = lid >> 1;  // 0..7 (interleaved weight tile in WG)
        const int u_ks = lid & 1;   // 0..1 (kstep in BK=32)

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

        const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);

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

            esimd::simd<sycl::half, 32> xr0 = esimd::block_load<sycl::half, 32>(
                x + static_cast<size_t>(r0_c) * hidden + k_off, kActProps);
            esimd::simd<sycl::half, 32> xr1 = esimd::block_load<sycl::half, 32>(
                x + static_cast<size_t>(r1_c) * hidden + k_off, kActProps);
            esimd::simd<sycl::half, 32> xr2 = esimd::block_load<sycl::half, 32>(
                x + static_cast<size_t>(r2_c) * hidden + k_off, kActProps);
            esimd::simd<sycl::half, 32> xr3 = esimd::block_load<sycl::half, 32>(
                x + static_cast<size_t>(r3_c) * hidden + k_off, kActProps);

            esimd::simd<uint32_t, 32> b0_h, b1_h;
            unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(0), kBias, scale_h, b0_h, b1_h);
            esimd::slm_block_store<uint32_t, 32>(u_b0_off, b0_h);
            esimd::slm_block_store<uint32_t, 32>(u_b1_off, b1_h);

            unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(16), kBias, scale_h, b0_h, b1_h);
            esimd::slm_block_store<uint32_t, 32>(u_b0_off + 128u, b0_h);
            esimd::slm_block_store<uint32_t, 32>(u_b1_off + 128u, b1_h);

            esimd::simd<sycl::half, 64> a_ks0;
            esimd::simd<sycl::half, 64> a_ks1;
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
              esimd::simd<float, 8> gv0 = ga0.select<8, 1>(r * 8);
              esimd::simd<float, 8> gv1 = ga1.select<8, 1>(r * 8);
              esimd::simd<float, 8> uv0 = ua0.select<8, 1>(r * 8);
              esimd::simd<float, 8> uv1 = ua1.select<8, 1>(r * 8);
              esimd::simd<sycl::half, 16> out_h;
              out_h.select<8, 1>(0) = (gv0 / (1.0f + esimd::exp(-gv0))) * uv0;
              out_h.select<8, 1>(8) = (gv1 / (1.0f + esimd::exp(-gv1))) * uv1;
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r0 + r) * inter + my_nt * kTileN, out_h);
            }
          };
          store_silu_block(0, g0_0, g0_1, u0_0, u0_1);
          store_silu_block(8, g1_0, g1_1, u1_0, u1_1);
        }
      });
}

// Single-Kernel SLM Split-K Fused Gate+Up+SiLU DPAS for Speculative Verify (M in 2..8).
// Single-pass kg loop loads activations A ONCE per 32-K chunk and overlaps 256B gate+up
// weight loads with 16-bit VNNI unpack + exact xmx::dpas<8, M_TILE>.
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
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  // Store gate[M_TILE][16] + up[M_TILE][16] per thread in SLM
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kBranchBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kThreadSlmBytes = 2u * kBranchBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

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

        esimd::simd<float, M_TILE * 8> g0 = 0.0f;
        esimd::simd<float, M_TILE * 8> g1 = 0.0f;
        esimd::simd<float, M_TILE * 8> u0 = 0.0f;
        esimd::simd<float, M_TILE * 8> u1 = 0.0f;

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
              // Dual-Row M=2 FP32 magic unpack for fused gate+up+SiLU (0-ULP vs M=1).
              esimd::simd<float, kTileN> gg_t0 = 0.0f;
              esimd::simd<float, kTileN> gg_t1 = 0.0f;
              esimd::simd<float, kTileN> gu_t0 = 0.0f;
              esimd::simd<float, kTileN> gu_t1 = 0.0f;

              auto accum_dual =
                  [](esimd::simd<uint32_t, 64>& w64, const esimd::simd<float, 32>& x0_f,
                     const esimd::simd<float, 32>& x1_f, esimd::simd<float, kTileN>& a0,
                     esimd::simd<float, kTileN>& a1) SYCL_ESIMD_FUNCTION {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                      esimd::simd<uint32_t, kTileN> p = w64.select<kTileN, 1>(sub * kTileN);
                      esimd::simd<uint32_t, kTileN> p_hi = p >> 16;

                      esimd::simd<uint32_t, kTileN> b0 = (p & 0x0000000Fu) | 0x4B000000u;
                      esimd::simd<uint32_t, kTileN> b4 = (p_hi & 0x0000000Fu) | 0x4B000000u;
                      esimd::simd<float, kTileN> f0 = b0.bit_cast_view<float>() - 8388616.0f;
                      esimd::simd<float, kTileN> f4 = b4.bit_cast_view<float>() - 8388616.0f;
                      a0 += f0 * static_cast<float>(x0_f[sub * 8 + 0]) +
                            f4 * static_cast<float>(x0_f[sub * 8 + 4]);
                      a1 += f0 * static_cast<float>(x1_f[sub * 8 + 0]) +
                            f4 * static_cast<float>(x1_f[sub * 8 + 4]);

                      esimd::simd<uint32_t, kTileN> b1 = (p & 0x000000F0u) | 0x49000000u;
                      esimd::simd<uint32_t, kTileN> b5 = (p_hi & 0x000000F0u) | 0x49000000u;
                      esimd::simd<float, kTileN> f1 = b1.bit_cast_view<float>() - 524296.0f;
                      esimd::simd<float, kTileN> f5 = b5.bit_cast_view<float>() - 524296.0f;
                      a0 += f1 * static_cast<float>(x0_f[sub * 8 + 1]) +
                            f5 * static_cast<float>(x0_f[sub * 8 + 5]);
                      a1 += f1 * static_cast<float>(x1_f[sub * 8 + 1]) +
                            f5 * static_cast<float>(x1_f[sub * 8 + 5]);

                      esimd::simd<uint32_t, kTileN> b2 = (p & 0x00000F00u) | 0x47000000u;
                      esimd::simd<uint32_t, kTileN> b6 = (p_hi & 0x00000F00u) | 0x47000000u;
                      esimd::simd<float, kTileN> f2 = b2.bit_cast_view<float>() - 32776.0f;
                      esimd::simd<float, kTileN> f6 = b6.bit_cast_view<float>() - 32776.0f;
                      a0 += f2 * static_cast<float>(x0_f[sub * 8 + 2]) +
                            f6 * static_cast<float>(x0_f[sub * 8 + 6]);
                      a1 += f2 * static_cast<float>(x1_f[sub * 8 + 2]) +
                            f6 * static_cast<float>(x1_f[sub * 8 + 6]);

                      esimd::simd<uint32_t, kTileN> b3 = (p & 0x0000F000u) | 0x45000000u;
                      esimd::simd<uint32_t, kTileN> b7 = (p_hi & 0x0000F000u) | 0x45000000u;
                      esimd::simd<float, kTileN> f3 = b3.bit_cast_view<float>() - 2056.0f;
                      esimd::simd<float, kTileN> f7 = b7.bit_cast_view<float>() - 2056.0f;
                      a0 += f3 * static_cast<float>(x0_f[sub * 8 + 3]) +
                            f7 * static_cast<float>(x0_f[sub * 8 + 7]);
                      a1 += f3 * static_cast<float>(x1_f[sub * 8 + 3]) +
                            f7 * static_cast<float>(x1_f[sub * 8 + 7]);
                    }
                  };

              for (int chunk = 0; chunk < 4; ++chunk) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<float, 32> x0_f =
                    esimd::block_load<sycl::half, 32>(x + k_off, kActProps);
                esimd::simd<float, 32> x1_f = esimd::block_load<sycl::half, 32>(
                    x + static_cast<size_t>(hidden) + k_off, kActProps);
                accum_dual(gw64, x0_f, x1_f, gg_t0, gg_t1);
                accum_dual(uw64, x0_f, x1_f, gu_t0, gu_t1);
              }

              esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                  sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
              esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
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

            esimd::simd<float, M_TILE * 8> gg0 = 0.0f;
            esimd::simd<float, M_TILE * 8> gg1 = 0.0f;
            esimd::simd<float, M_TILE * 8> gu0 = 0.0f;
            esimd::simd<float, M_TILE * 8> gu1 = 0.0f;

            for (int chunk = 0; chunk < 4; ++chunk) {
              if constexpr (M_TILE <= 4) {
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);

                const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32;
                esimd::simd<sycl::half, 32> x_rows[M_TILE];
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  x_rows[r] = esimd::block_load<sycl::half, 32>(
                      x + static_cast<size_t>(r) * hidden + k_off, kActProps);
                }
                esimd::simd<sycl::half, M_TILE * 16> A0;
                esimd::simd<sycl::half, M_TILE * 16> A1;
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                  A0.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(0);
                  A1.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(16);
                }

                esimd::simd<sycl::half, 128> B0;
                esimd::simd<sycl::half, 128> B1;
                unpack_w4_k16_to_vnni(gw64.select<32, 1>(0), kBias, B0, B1);
                gg0 = xmx::dpas<8, M_TILE, float>(gg0, B0, A0);
                gg1 = xmx::dpas<8, M_TILE, float>(gg1, B1, A0);

                unpack_w4_k16_to_vnni(uw64.select<32, 1>(0), kBias, B0, B1);
                gu0 = xmx::dpas<8, M_TILE, float>(gu0, B0, A0);
                gu1 = xmx::dpas<8, M_TILE, float>(gu1, B1, A0);

                unpack_w4_k16_to_vnni(gw64.select<32, 1>(32), kBias, B0, B1);
                gg0 = xmx::dpas<8, M_TILE, float>(gg0, B0, A1);
                gg1 = xmx::dpas<8, M_TILE, float>(gg1, B1, A1);

                unpack_w4_k16_to_vnni(uw64.select<32, 1>(32), kBias, B0, B1);
                gu0 = xmx::dpas<8, M_TILE, float>(gu0, B0, A1);
                gu1 = xmx::dpas<8, M_TILE, float>(gu1, B1, A1);
              } else if constexpr (M_TILE <= 6) {
                // Full 256B coalesced gw64+uw64 loads + per-ks A (0 GRF spills on IGC 2.43.9).
                esimd::simd<uint32_t, 64> gw64 =
                    esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
                esimd::simd<uint32_t, 64> uw64 =
                    esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                  esimd::simd<sycl::half, M_TILE * 16> A;
                  const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32 + ks * 16;
#pragma unroll
                  for (int r = 0; r < M_TILE; ++r) {
                    A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                        x + static_cast<size_t>(r) * hidden + k_off, kActProps);
                  }
                  esimd::simd<sycl::half, 128> B0;
                  esimd::simd<sycl::half, 128> B1;
                  unpack_w4_k16_to_vnni(gw64.select<32, 1>(ks * 32), kBias, B0, B1);
                  gg0 = xmx::dpas<8, M_TILE, float>(gg0, B0, A);
                  gg1 = xmx::dpas<8, M_TILE, float>(gg1, B1, A);

                  unpack_w4_k16_to_vnni(uw64.select<32, 1>(ks * 32), kBias, B0, B1);
                  gu0 = xmx::dpas<8, M_TILE, float>(gu0, B0, A);
                  gu1 = xmx::dpas<8, M_TILE, float>(gu1, B1, A);
                }
              } else {
                // For M=7..8: keep full 256B coalesced weight loads (gw64 then uw64)
                // sequentially so only 8 weight GRFs are live at once (0 GRF spills on IGC 2.43.9)
                // while L1-resident x (70-80 KB) hits 192KB L1 cache!
                {
                  esimd::simd<uint32_t, 64> gw64 =
                      esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
#pragma unroll
                  for (int ks = 0; ks < 2; ++ks) {
                    esimd::simd<sycl::half, M_TILE * 16> A;
                    const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32 + ks * 16;
#pragma unroll
                    for (int r = 0; r < M_TILE; ++r) {
                      A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                          x + static_cast<size_t>(r) * hidden + k_off, kActProps);
                    }
                    esimd::simd<sycl::half, 128> B0;
                    esimd::simd<sycl::half, 128> B1;
                    unpack_w4_k16_to_vnni(gw64.select<32, 1>(ks * 32), kBias, B0, B1);
                    gg0 = xmx::dpas<8, M_TILE, float>(gg0, B0, A);
                    gg1 = xmx::dpas<8, M_TILE, float>(gg1, B1, A);
                  }
                }
                {
                  esimd::simd<uint32_t, 64> uw64 =
                      esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
#pragma unroll
                  for (int ks = 0; ks < 2; ++ks) {
                    esimd::simd<sycl::half, M_TILE * 16> A;
                    const size_t k_off = static_cast<size_t>(kg) * kGroup + chunk * 32 + ks * 16;
#pragma unroll
                    for (int r = 0; r < M_TILE; ++r) {
                      A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                          x + static_cast<size_t>(r) * hidden + k_off, kActProps);
                    }
                    esimd::simd<sycl::half, 128> B0;
                    esimd::simd<sycl::half, 128> B1;
                    unpack_w4_k16_to_vnni(uw64.select<32, 1>(ks * 32), kBias, B0, B1);
                    gu0 = xmx::dpas<8, M_TILE, float>(gu0, B0, A);
                    gu1 = xmx::dpas<8, M_TILE, float>(gu1, B1, A);
                  }
                }
              }
            }

            esimd::simd<sycl::half, 16> gsh = esimd::block_load<sycl::half, 16>(
                sc_interleaved + gate_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<sycl::half, 16> ush = esimd::block_load<sycl::half, 16>(
                sc_interleaved + up_s_base + static_cast<size_t>(kg) * kTileN, kWeightProps);
            esimd::simd<float, 8> gs0 = gsh.select<8, 1>(0);
            esimd::simd<float, 8> gs1 = gsh.select<8, 1>(8);
            esimd::simd<float, 8> us0 = ush.select<8, 1>(0);
            esimd::simd<float, 8> us1 = ush.select<8, 1>(8);
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              g0.template select<8, 1>(r * 8) += gg0.template select<8, 1>(r * 8) * gs0;
              g1.template select<8, 1>(r * 8) += gg1.template select<8, 1>(r * 8) * gs1;
              u0.template select<8, 1>(r * 8) += gu0.template select<8, 1>(r * 8) * us0;
              u1.template select<8, 1>(r * 8) += gu1.template select<8, 1>(r * 8) * us1;
            }
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_tiles) {
#pragma unroll
            for (int r = 0; r < M_TILE; ++r) {
              esimd::simd<float, 8> gv0 = g0.template select<8, 1>(r * 8);
              esimd::simd<float, 8> gv1 = g1.template select<8, 1>(r * 8);
              esimd::simd<float, 8> uv0 = u0.template select<8, 1>(r * 8);
              esimd::simd<float, 8> uv1 = u1.template select<8, 1>(r * 8);
              esimd::simd<sycl::half, 16> out_h;
              out_h.select<8, 1>(0) = (gv0 / (1.0f + esimd::exp(-gv0))) * uv0;
              out_h.select<8, 1>(8) = (gv1 / (1.0f + esimd::exp(-gv1))) * uv1;
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r) * inter + nt * kTileN, out_h);
            }
          }
        } else {
          const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < M_TILE; ++r) {
            esimd::simd<float, 16> gf, uf;
            gf.select<8, 1>(0) = g0.template select<8, 1>(r * 8);
            gf.select<8, 1>(8) = g1.template select<8, 1>(r * 8);
            uf.select<8, 1>(0) = u0.template select<8, 1>(r * 8);
            uf.select<8, 1>(8) = u1.template select<8, 1>(r * 8);
            esimd::slm_block_store<float, 16>(my_base + r * kRowBytes, gf);
            esimd::slm_block_store<float, 16>(my_base + kBranchBytes + r * kRowBytes, uf);
          }
          esimd::barrier();

          if (nt < num_tiles) {
            const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
            // Distribute M_TILE rows across SPLIT_K threads (frees g0/g1/u0/u1 before barrier).
            for (int r = s; r < M_TILE; r += SPLIT_K) {
              esimd::simd<float, 16> gsum =
                  esimd::slm_block_load<float, 16>(nt_base + static_cast<uint32_t>(r) * kRowBytes);
              esimd::simd<float, 16> usum = esimd::slm_block_load<float, 16>(
                  nt_base + kBranchBytes + static_cast<uint32_t>(r) * kRowBytes);
#pragma unroll
              for (int ks = 1; ks < SPLIT_K; ++ks) {
                const uint32_t off = nt_base + static_cast<uint32_t>(ks) * kThreadSlmBytes;
                gsum +=
                    esimd::slm_block_load<float, 16>(off + static_cast<uint32_t>(r) * kRowBytes);
                usum += esimd::slm_block_load<float, 16>(off + kBranchBytes +
                                                         static_cast<uint32_t>(r) * kRowBytes);
              }
              esimd::simd<float, 16> silu_g = gsum / (1.0f + esimd::exp(-gsum));
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r) * inter + nt * kTileN,
                  esimd::simd<sycl::half, 16>(silu_g * usum));
            }
          }
        }
      });
}

sycl::event launch_fused_w4a16_gate_up_silu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* qw_interleaved,
                                            const sycl::half* sc_interleaved, sycl::half* out_mid,
                                            int m, int inter, int hidden) {
  const int num_kg = hidden / W4A16G128Spec::kGroupSize;
  if (m == 1) {
    // Target SK=16 when inter<=512 (<=32 tiles) and num_kg>=16 so 32 WGs x 16 thr
    // saturate all 32 Xe-cores instead of leaving half idle at SK=8 (16 WGs).
    int sk = (inter <= 512 && num_kg >= 16) ? 16 : 8;
    while (sk > 1 && num_kg < sk) sk /= 2;
    switch (sk) {
      case 1:
        return launch_fused_gate_up_silu_m1<1>(q, x, qw_interleaved, sc_interleaved, out_mid, inter,
                                               hidden);
      case 2:
        return launch_fused_gate_up_silu_m1<2>(q, x, qw_interleaved, sc_interleaved, out_mid, inter,
                                               hidden);
      case 4:
        return launch_fused_gate_up_silu_m1<4>(q, x, qw_interleaved, sc_interleaved, out_mid, inter,
                                               hidden);
      case 16:
        return launch_fused_gate_up_silu_m1<16>(q, x, qw_interleaved, sc_interleaved, out_mid,
                                                inter, hidden);
      default:
        return launch_fused_gate_up_silu_m1<8>(q, x, qw_interleaved, sc_interleaved, out_mid, inter,
                                               hidden);
    }
  }
  if (m <= 8) {
    if (m == 2 && inter <= 512 && num_kg >= 16) {
      return launch_fused_gate_up_silu_verify_slm<2, 16>(q, x, qw_interleaved, sc_interleaved,
                                                         out_mid, inter, hidden);
    }
    int sk = 8;
    while (sk > 1 && num_kg < sk) sk /= 2;
    if (sk == 8) {
      switch (m) {
        case 2:
          return launch_fused_gate_up_silu_verify_slm<2, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 3:
          return launch_fused_gate_up_silu_verify_slm<3, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 4:
          return launch_fused_gate_up_silu_verify_slm<4, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 5:
          return launch_fused_gate_up_silu_verify_slm<5, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 6:
          return launch_fused_gate_up_silu_verify_slm<6, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 7:
          return launch_fused_gate_up_silu_verify_slm<7, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        default:
          return launch_fused_gate_up_silu_verify_slm<8, 8>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
      }
    }
    if (sk == 4) {
      switch (m) {
        case 2:
          return launch_fused_gate_up_silu_verify_slm<2, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 3:
          return launch_fused_gate_up_silu_verify_slm<3, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 4:
          return launch_fused_gate_up_silu_verify_slm<4, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 5:
          return launch_fused_gate_up_silu_verify_slm<5, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 6:
          return launch_fused_gate_up_silu_verify_slm<6, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        case 7:
          return launch_fused_gate_up_silu_verify_slm<7, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
        default:
          return launch_fused_gate_up_silu_verify_slm<8, 4>(q, x, qw_interleaved, sc_interleaved,
                                                            out_mid, inter, hidden);
      }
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
