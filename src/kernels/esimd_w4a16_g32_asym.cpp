#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_common.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

namespace {

template <int MB>
ESIMD_INLINE void dpas_w4_g32_asym_group_accum(const uint32_t* w64_ptr, const sycl::half* sm32_ptr,
                                               const sycl::half* x, int k_stride, size_t k_off,
                                               esimd::simd<float, MB * 8>& C0,
                                               esimd::simd<float, MB * 8>& C1) {
  esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(sm32_ptr, kScaleProps);
  const esimd::simd<sycl::half, 16> d_h = sm32.select<16, 1>(0);
  const esimd::simd<sycl::half, 16> m_h = sm32.select<16, 1>(16);
  esimd::simd<uint32_t, 64> w64 = esimd::block_load<uint32_t, 64>(w64_ptr, kWeightProps);

#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const auto A =
        moe_detail::dpas_load_a_1ks<MB>(x, k_stride, k_off + static_cast<size_t>(ks * 16));
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_w4_g32_asym_k16_to_vnni(w64.select<32, 1>(ks * 32), d_h, m_h, B0, B1);
    C0 = xmx::dpas<8, MB, float>(C0, B0, A);
    C1 = xmx::dpas<8, MB, float>(C1, B1, A);
  }
}

ESIMD_INLINE void dpas8_w4_g32_asym_slm_a(const uint32_t* w64_ptr, const sycl::half* sm32_ptr,
                                          esimd::simd<float, 64>& C0, esimd::simd<float, 64>& C1) {
  esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(sm32_ptr, kScaleProps);
  const esimd::simd<sycl::half, 16> d_h = sm32.select<16, 1>(0);
  const esimd::simd<sycl::half, 16> m_h = sm32.select<16, 1>(16);

#pragma nounroll
  for (int ks = 0; ks < 2; ++ks) {
    const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(ks) * 256u);
    const auto w32 = esimd::block_load<uint32_t, 32>(w64_ptr + ks * 32, kWeightProps);
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_w4_g32_asym_k16_to_vnni(w32, d_h, m_h, B0, B1);
    C0 = xmx::dpas<8, 8, float>(C0, B0, A);
    C1 = xmx::dpas<8, 8, float>(C1, B1, A);
  }
}

ESIMD_INLINE void stage_a_8x32_slm(const sycl::half* x, int a_row_clamped, int k_stride, int kg,
                                   int lid) {
  const int row_rel = lid >> 1;
  const int ks_half = lid & 1;
  const auto a16 = esimd::block_load<sycl::half, 16>(
      x + static_cast<size_t>(a_row_clamped) * static_cast<size_t>(k_stride) +
          static_cast<size_t>(kg) * 32u + static_cast<size_t>(ks_half * 16),
      kActProps);
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((ks_half * 8 + row_rel) * 32), a16);
}

template <bool kStreaming = false>
ESIMD_INLINE void store_linear_tile16(esimd::simd<float, 16> sum, const sycl::half* residual_add,
                                      sycl::half* y, size_t out_off) {
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, kActProps));
  }
  const esimd::simd<sycl::half, 16> out_h = sum;
  if constexpr (kStreaming) {
    esimd::block_store<sycl::half, 16>(y + out_off, out_h, kStoreStreamingProps);
  } else {
    esimd::block_store<sycl::half, 16>(y + out_off, out_h, kStoreProps);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. M = 1 SLM Split-K W4A16_G32_ASYM GEMV
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_g32_asym_gemv_slm(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* qweight,
                                                  const sycl::half* scale_min, sycl::half* y, int n,
                                                  int k, const sycl::half* residual_add = nullptr) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int active_kg = k / kGroup;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(k));

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [active_kg, padded_kg, num_n_tiles, x, qweight, scale_min, residual_add,
       y](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
        }
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, active_kg, lid, local_nt, s, nt,
                                                          kg_begin, kg_end);

        esimd::simd<float, kTileN> total_acc = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * static_cast<size_t>(padded_kg) * 64u;
          const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(padded_kg) * 32u;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            total_acc += w4_g32_asym_kgroup_dot16(
                x + static_cast<size_t>(kg) * kGroup,
                qweight + tile_w_base + static_cast<size_t>(kg) * 64u,
                scale_min + tile_s_base + static_cast<size_t>(kg) * 32u, kWeightProps, kScaleProps);
          }
        }
        if constexpr (SPLIT_K > 1) {
          esimd::slm_block_store<float, kTileN>(static_cast<uint32_t>(lid) * 64u, total_acc);
          esimd::barrier();
          if (s != 0) return;
          total_acc = moe_detail::slm_reduce_splitk_vec16<SPLIT_K>(
              static_cast<uint32_t>(local_nt * SPLIT_K) * 64u, 64u);
        }
        if (nt < num_n_tiles) {
          store_linear_tile16(total_acc, residual_add, y, static_cast<size_t>(nt) * kTileN);
        }
      });
}

// ---------------------------------------------------------------------------
// 2. M = 2..8 SLM Split-K W4A16_G32_ASYM XMX DPAS Verify (pre-scaled B)
// ---------------------------------------------------------------------------
template <int MB, int SPLIT_K>
inline sycl::event launch_w4a16_g32_asym_dpas_verify_slm(sycl::queue& q, const sycl::half* x,
                                                         const uint32_t* qweight,
                                                         const sycl::half* scale_min, sycl::half* y,
                                                         int n, int k,
                                                         const sycl::half* residual_add = nullptr) {
  static_assert(MB >= 2 && MB <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * MB * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int active_kg = k / kGroup;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(k));

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [active_kg, padded_kg, num_n_tiles, x, k, qweight, scale_min, residual_add, n,
       y](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, active_kg, lid, local_nt, s, nt,
                                                          kg_begin, kg_end);

        esimd::simd<float, MB * 8> acc0 = 0.0f, acc1 = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * static_cast<size_t>(padded_kg) * 64u;
          const size_t tile_s_base = static_cast<size_t>(nt) * static_cast<size_t>(padded_kg) * 32u;
          for (int kg = kg_begin; kg < kg_end; ++kg) {
            dpas_w4_g32_asym_group_accum<MB>(
                qweight + tile_w_base + static_cast<size_t>(kg) * 64u,
                scale_min + tile_s_base + static_cast<size_t>(kg) * 32u, x, k,
                static_cast<size_t>(kg) * kGroup, acc0, acc1);
          }
        }

        moe_detail::slm_reduce_rows_splitk<MB, SPLIT_K>(
            lid, local_nt, s, nt < num_n_tiles, MB, false,
            [&](int r) XEDEEK_ESIMD_LAMBDA { return moe_detail::join_dpas_row16(acc0, acc1, r); },
            [&](int r, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
              store_linear_tile16(sum, residual_add, y,
                                  static_cast<size_t>(r) * static_cast<size_t>(n) + nt * kTileN);
            });
      });
}

// ---------------------------------------------------------------------------
// 3. M = 9..31 2D SLM-A XMX DPAS Prefill & M >= 32 128x128 SLM XMX Prefill
// ---------------------------------------------------------------------------
inline sycl::event launch_w4a16_g32_asym_dpas_prefill_small(
    sycl::queue& q, const sycl::half* x, const uint32_t* qweight, const sycl::half* scale_min,
    sycl::half* y, int m, int n, int k, const sycl::half* residual_add = nullptr) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kLocalN = 16;
  const int num_n_tiles = n / kTileN;
  const int active_kg = k / W4A16G32AsymSpec::kGroupSize;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(k));
  const int m_blocks = (m + 7) / 8;
  const int n_wgs = (num_n_tiles + kLocalN - 1) / kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m_blocks), static_cast<size_t>(n_wgs) * kLocalN),
          sycl::range<2>(1, kLocalN)),
      [num_n_tiles, m, active_kg, padded_kg, k, x, qweight, scale_min, n, residual_add,
       y](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<512u>();
        const int mb = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
        const int m_base = mb * 8;
        const bool valid_nt = (nt < num_n_tiles);
        const int row_rel = lid >> 1;
        const int a_row_clamped = ((m_base + row_rel) < m) ? (m_base + row_rel) : (m - 1);

        esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
        const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
        const size_t tile_w_base = safe_nt * static_cast<size_t>(padded_kg) * 64u;
        const size_t tile_s_base = safe_nt * static_cast<size_t>(padded_kg) * 32u;

#pragma nounroll
        for (int kg = 0; kg < active_kg; ++kg) {
          stage_a_8x32_slm(x, a_row_clamped, k, kg, lid);
          esimd::barrier();
          if (valid_nt) {
            dpas8_w4_g32_asym_slm_a(qweight + tile_w_base + static_cast<size_t>(kg) * 64u,
                                    scale_min + tile_s_base + static_cast<size_t>(kg) * 32u, C0,
                                    C1);
          }
          esimd::barrier();
        }

        if (valid_nt) {
          const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
          for (int r = 0; r < valid_m; ++r) {
            store_linear_tile16(moe_detail::join_dpas_row16(C0, C1, r), residual_add, y,
                                static_cast<size_t>(m_base + r) * static_cast<size_t>(n) +
                                    static_cast<size_t>(nt) * kTileN);
          }
        }
      });
}

inline sycl::event launch_w4a16_g32_asym_dpas_prefill_slm(
    sycl::queue& q, const sycl::half* x, const uint32_t* qweight, const sycl::half* scale_min,
    sycl::half* y, int m, int n, int k, const sycl::half* residual_add = nullptr) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kBM = 128;
  constexpr int kBNTiles = 8;

  const int num_n_tiles = n / kTileN;
  const int active_kg = k / W4A16G32AsymSpec::kGroupSize;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(k));
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_n_tiles + kBNTiles - 1) / kBNTiles;
  const int total_wgs = num_m_wgs * num_n_wgs;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 32u), sycl::range<1>(32)),
      [num_n_wgs, num_m_wgs, num_n_tiles, m, k, padded_kg, active_kg, x, qweight, scale_min, n,
       residual_add, y](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dpas_prefill_slm_128x128_kernel<W4G32AsymPrefillSlmTrait>(
            item, num_m_wgs, num_n_wgs, num_n_tiles, m, k, padded_kg, active_kg, x, qweight,
            scale_min, [&](int row, int my_nt, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
              store_linear_tile16<true>(sum, residual_add, y,
                                        static_cast<size_t>(row) * static_cast<size_t>(n) +
                                            static_cast<size_t>(my_nt) * kTileN);
            });
      });
}

// ---------------------------------------------------------------------------
// 4. Fused Tile-Interleaved Gate + Up + SwiGLU (2*nt = gate, 2*nt + 1 = up)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_w4a16_g32_asym_gate_up_silu_m1(sycl::queue& q, const sycl::half* x,
                                                         const uint32_t* qw_interleaved,
                                                         const sycl::half* sm_interleaved,
                                                         sycl::half* out_mid, int inter,
                                                         int hidden) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K <= 4) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int num_wgs = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int active_kg = hidden / kGroup;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden));

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [active_kg, padded_kg, num_tiles, x, qw_interleaved, sm_interleaved,
       out_mid](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, active_kg, lid, local_nt, s, nt,
                                                          kg_begin, kg_end);

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (nt < num_tiles && kg_begin < kg_end) {
          const size_t p_kg = static_cast<size_t>(padded_kg);
#pragma nounroll
          for (int branch = 0; branch < 2; ++branch) {
            const size_t tile_idx = static_cast<size_t>(2 * nt + branch);
            const size_t w_base = tile_idx * p_kg * 64u;
            const size_t s_base = tile_idx * p_kg * 32u;
            esimd::simd<float, kTileN> acc = 0.0f;
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              acc +=
                  w4_g32_asym_kgroup_dot16(x + static_cast<size_t>(kg) * kGroup,
                                           qw_interleaved + w_base + static_cast<size_t>(kg) * 64u,
                                           sm_interleaved + s_base + static_cast<size_t>(kg) * 32u,
                                           kWeightProps, kScaleProps);
            }
            if (branch == 0) {
              gate_acc = acc;
            } else {
              up_acc = acc;
            }
          }
        }
        moe_detail::slm_reduce_pair_swiglu_m1<SPLIT_K, false>(
            lid, local_nt, s, nt < num_tiles, gate_acc, up_acc, 0.0f, 0.0f, out_mid + nt * kTileN);
      });
}

template <int MB, int SPLIT_K>
inline sycl::event launch_w4a16_g32_asym_gate_up_silu_verify_slm(
    sycl::queue& q, const sycl::half* x, const uint32_t* qw_interleaved,
    const sycl::half* sm_interleaved, sycl::half* out_mid, int inter, int hidden) {
  static_assert(MB >= 2 && MB <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * MB * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int num_wgs = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int active_kg = hidden / kGroup;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden));

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [active_kg, padded_kg, num_tiles, x, hidden, qw_interleaved, sm_interleaved, inter,
       out_mid](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        int lid = 0, local_nt = 0, s = 0, nt = 0, kg_begin = 0, kg_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, active_kg, lid, local_nt, s, nt,
                                                          kg_begin, kg_end);

        esimd::simd<float, MB * 8> g0 = 0.0f, g1 = 0.0f;
        esimd::simd<float, MB * 8> u0 = 0.0f, u1 = 0.0f;
        if (nt < num_tiles && kg_begin < kg_end) {
          const size_t p_kg = static_cast<size_t>(padded_kg);
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * p_kg * 64u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * p_kg * 64u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * p_kg * 32u;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * p_kg * 32u;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const size_t k_off = static_cast<size_t>(kg) * kGroup;
            dpas_w4_g32_asym_group_accum<MB>(
                qw_interleaved + gate_w_base + static_cast<size_t>(kg) * 64u,
                sm_interleaved + gate_s_base + static_cast<size_t>(kg) * 32u, x, hidden, k_off, g0,
                g1);
            dpas_w4_g32_asym_group_accum<MB>(
                qw_interleaved + up_w_base + static_cast<size_t>(kg) * 64u,
                sm_interleaved + up_s_base + static_cast<size_t>(kg) * 32u, x, hidden, k_off, u0,
                u1);
          }
        }

        moe_detail::slm_reduce_pair_rows_splitk<MB, SPLIT_K>(
            lid, local_nt, s, nt < num_tiles, MB, false,
            [&](int r, esimd::simd<float, 16>& gv, esimd::simd<float, 16>& uv) XEDEEK_ESIMD_LAMBDA {
              gv = moe_detail::join_dpas_row16(g0, g1, r);
              uv = moe_detail::join_dpas_row16(u0, u1, r);
            },
            [&](int r, esimd::simd<float, 16> gv, esimd::simd<float, 16> uv) XEDEEK_ESIMD_LAMBDA {
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(r) * static_cast<size_t>(inter) + nt * kTileN,
                  moe_detail::eval_swiglu16<false>(gv, uv, 0.0f, 0.0f), kStoreProps);
            });
      });
}

inline sycl::event launch_w4a16_g32_asym_gate_up_silu_prefill_small(
    sycl::queue& q, const sycl::half* x, const uint32_t* qw_interleaved,
    const sycl::half* sm_interleaved, sycl::half* out_mid, int m, int inter, int hidden) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kLocalN = 16;
  const int num_tiles = inter / kTileN;
  const int active_kg = hidden / W4A16G32AsymSpec::kGroupSize;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden));
  const int m_blocks = (m + 7) / 8;
  const int n_wgs = (num_tiles + kLocalN - 1) / kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m_blocks), static_cast<size_t>(n_wgs) * kLocalN),
          sycl::range<2>(1, kLocalN)),
      [num_tiles, m, active_kg, padded_kg, hidden, x, qw_interleaved, sm_interleaved, inter,
       out_mid](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<512u>();
        const int mb = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
        const int m_base = mb * 8;
        const bool valid_nt = (nt < num_tiles);
        const int row_rel = lid >> 1;
        const int a_row_clamped = ((m_base + row_rel) < m) ? (m_base + row_rel) : (m - 1);

        esimd::simd<float, 64> g0 = 0.0f, g1 = 0.0f;
        esimd::simd<float, 64> u0 = 0.0f, u1 = 0.0f;
        const size_t safe_nt = static_cast<size_t>(valid_nt ? nt : 0);
        const size_t p_kg = static_cast<size_t>(padded_kg);

#pragma nounroll
        for (int kg = 0; kg < active_kg; ++kg) {
          stage_a_8x32_slm(x, a_row_clamped, hidden, kg, lid);
          esimd::barrier();
          if (valid_nt) {
#pragma nounroll
            for (int branch = 0; branch < 2; ++branch) {
              const size_t t_idx = 2u * safe_nt + static_cast<size_t>(branch);
              esimd::simd<float, 64> b0 = (branch == 0) ? g0 : u0;
              esimd::simd<float, 64> b1 = (branch == 0) ? g1 : u1;
              dpas8_w4_g32_asym_slm_a(
                  qw_interleaved + t_idx * p_kg * 64u + static_cast<size_t>(kg) * 64u,
                  sm_interleaved + t_idx * p_kg * 32u + static_cast<size_t>(kg) * 32u, b0, b1);
              if (branch == 0) {
                g0 = b0;
                g1 = b1;
              } else {
                u0 = b0;
                u1 = b1;
              }
            }
          }
          esimd::barrier();
        }

        if (valid_nt) {
          const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
          for (int r = 0; r < valid_m; ++r) {
            esimd::block_store<sycl::half, 16>(
                out_mid + static_cast<size_t>(m_base + r) * static_cast<size_t>(inter) +
                    static_cast<size_t>(nt) * kTileN,
                moe_detail::eval_swiglu16<false>(moe_detail::join_dpas_row16(g0, g1, r),
                                                 moe_detail::join_dpas_row16(u0, u1, r), 0.0f,
                                                 0.0f),
                kStoreProps);
          }
        }
      });
}

inline sycl::event launch_w4a16_g32_asym_gate_up_silu_prefill_slm(
    sycl::queue& q, const sycl::half* x, const uint32_t* qw_interleaved,
    const sycl::half* sm_interleaved, sycl::half* out_mid, int m, int inter, int hidden) {
  constexpr int kTileN = W4A16G32AsymSpec::kTileN;
  constexpr int kGroup = W4A16G32AsymSpec::kGroupSize;
  constexpr int kBM = 64;
  constexpr int kBNInter = 4;
  constexpr int kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kBSlmBytes = 8u * 16u * 32u * sizeof(sycl::half);
  constexpr uint32_t kSlmBytes = kASlmBytes + kBSlmBytes;

  const int num_tiles = inter / kTileN;
  const int active_kg = hidden / kGroup;
  const int padded_kg = static_cast<int>(W4A16G32AsymSpec::padded_k_groups(hidden));
  const int num_m_wgs = (m + kBM - 1) / kBM;
  const int num_n_wgs = (num_tiles + kBNInter - 1) / kBNInter;
  const int total_wgs = num_m_wgs * num_n_wgs;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * 16u), sycl::range<1>(16)),
      [num_n_wgs, num_m_wgs, num_tiles, m, hidden, active_kg, padded_kg, x, qw_interleaved,
       sm_interleaved, inter, out_mid](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int group_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        int wg_m = 0, wg_n = 0;
        moe_detail::gm_strip_swizzle(group_id, num_m_wgs, num_n_wgs, kGM, wg_m, wg_n);

        const int tm = lid >> 2, tn = lid & 3;
        const int u_wt = lid >> 1, u_ks = lid & 1;

        const int m_wg_base = wg_m * kBM;
        const int nt_wg_base = wg_n * kBNInter;
        const int my_nt = nt_wg_base + tn;
        const int unpack_wt = 2 * nt_wg_base + u_wt;
        const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
        const int a_row0 = m_wg_base + lid * 4;
        size_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        moe_detail::clamp_4_row_offsets(a_row0, m, static_cast<size_t>(hidden), r0, r1, r2, r3);

        esimd::simd<float, 64> g0_0 = 0.0f, g0_1 = 0.0f, g1_0 = 0.0f, g1_1 = 0.0f;
        esimd::simd<float, 64> u0_0 = 0.0f, u0_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

        const size_t p_kg = static_cast<size_t>(padded_kg);
        const size_t u_w_base = static_cast<size_t>(safe_u_wt) * p_kg * 64u + u_ks * 32u;
        const size_t u_s_base = static_cast<size_t>(safe_u_wt) * p_kg * 32u;
        const uint32_t u_b0_off =
            kASlmBytes + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
        const uint32_t u_b1_off = u_b0_off + 256u;
        const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

#pragma nounroll
        for (int kg = 0; kg < active_kg; ++kg) {
          esimd::simd<sycl::half, 32> sm32 = esimd::block_load<sycl::half, 32>(
              sm_interleaved + u_s_base + static_cast<size_t>(kg) * 32u, kActProps);
          esimd::simd<uint32_t, 32> w32 = esimd::block_load<uint32_t, 32>(
              qw_interleaved + u_w_base + static_cast<size_t>(kg) * 64u, kWeightProps);

          esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
          moe_detail::load_4_rows_32(x, r0, r1, r2, r3, static_cast<size_t>(kg) * kGroup, xr0, xr1,
                                     xr2, xr3);
          {
            esimd::simd<sycl::half, 128> B0, B1;
            unpack_w4_g32_asym_k16_to_vnni(w32, sm32.select<16, 1>(0), sm32.select<16, 1>(16), B0,
                                           B1);
            esimd::slm_block_store<sycl::half, 128>(u_b0_off, B0);
            esimd::slm_block_store<sycl::half, 128>(u_b1_off, B1);
          }
          moe_detail::pack_4x32_to_slm_ks01(a_slm_rel, 2048u + a_slm_rel, xr0, xr1, xr2, xr3);
          esimd::barrier();

#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const uint32_t a_base = static_cast<uint32_t>(ks * 64 + tm * 16) * 32u;
            const auto A0 = esimd::slm_block_load<sycl::half, 128>(a_base);
            const auto A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 256u);

            const uint32_t bg_base = kASlmBytes + static_cast<uint32_t>(((2 * tn) * 2 + ks) * 512);
            auto B0 = esimd::slm_block_load<sycl::half, 128>(bg_base);
            auto B1 = esimd::slm_block_load<sycl::half, 128>(bg_base + 256u);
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

        if (my_nt < num_tiles) {
          const int row_base = m_wg_base + tm * 16;
          auto store_silu_block = [&](int off_r, esimd::simd<float, 64>& ga0,
                                      esimd::simd<float, 64>& ga1, esimd::simd<float, 64>& ua0,
                                      esimd::simd<float, 64>& ua1) SYCL_ESIMD_FUNCTION {
            const int rr0 = row_base + off_r;
            if (rr0 >= m) return;
            const int valid = ((m - rr0) < 8) ? (m - rr0) : 8;
            for (int r = 0; r < valid; ++r) {
              esimd::block_store<sycl::half, 16>(
                  out_mid + static_cast<size_t>(rr0 + r) * static_cast<size_t>(inter) +
                      static_cast<size_t>(my_nt) * kTileN,
                  moe_detail::eval_swiglu16<false>(moe_detail::join_dpas_row16(ga0, ga1, r),
                                                   moe_detail::join_dpas_row16(ua0, ua1, r), 0.0f,
                                                   0.0f),
                  kStoreProps);
            }
          };
          store_silu_block(0, g0_0, g0_1, u0_0, u0_1);
          store_silu_block(8, g1_0, g1_1, u1_0, u1_1);
        }
      });
}

namespace {

template <int... SKs>
void anchor_gemv_and_gu_m1(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_gemv_slm<SKs>),
    *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_gate_up_silu_m1<SKs>)),
   ...);
}

template <int MB, int... SKs>
void anchor_verify_row(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_dpas_verify_slm<MB, SKs>),
    *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_gate_up_silu_verify_slm<MB, SKs>)),
   ...);
}

template <int... MBs>
void anchor_verify_all(void (**&out)()) {
  (anchor_verify_row<MBs, 1, 2, 4, 8>(out), ...);
}

}  // namespace

void anchor_w4a16_g32_asym_kernels(void (**out)()) {
  anchor_gemv_and_gu_m1<1, 2, 4, 8, 16>(out);
  anchor_verify_all<2, 3, 4, 5, 6, 7, 8>(out);
  *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_dpas_prefill_small);
  *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_dpas_prefill_slm);
  *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_gate_up_silu_prefill_small);
  *out++ = reinterpret_cast<void (*)()>(&launch_w4a16_g32_asym_gate_up_silu_prefill_slm);
}

}  // namespace xedeek::kernels
