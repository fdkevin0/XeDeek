#include "kernels/esimd_mxfp4.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

inline constexpr auto kMxWeightProps = xedeek::esimd_lsc::kLoadUncached64;
inline constexpr auto kMxScale32Props = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kMxScale16Props = xedeek::esimd_lsc::kLoadCached16;
inline constexpr auto kMxActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kMxStoreProps = xedeek::esimd_lsc::kStoreWb32;

// Bit-exact branchless E2M1 nibble (low 4 bits of uint16_t) -> FP16 (SIMD32).
SYCL_ESIMD_FUNCTION inline esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(
    esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

// Bit-exact OCP UE8M0 -> IEEE-754 FP32 (SIMD16): 2^(e - 127), 0x00 -> 2^-127, 0xFF -> 0.0.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> decode_ue8m0_to_f32(
    esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint32_t, 16> u = raw;
  esimd::simd<uint32_t, 16> bits = u << 23;
  bits.merge(uint32_t(0x00400000u), u == uint32_t(0u));
  bits.merge(uint32_t(0u), u == uint32_t(0xFFu));
  return bits.bit_cast_view<float>();
}

// Unscaled dot product for 16 K-elements x 16 N-rows (2 u32 sub-blocks).
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> mxfp4_half_group_dot16(
    esimd::simd<uint32_t, 16> w_sub0, esimd::simd<uint32_t, 16> w_sub1,
    const esimd::simd<float, 16>& xf) {
  esimd::simd<float, 16> acc0 = 0.0f;
  esimd::simd<float, 16> acc1 = 0.0f;

  esimd::simd<uint16_t, 32> p0_16 = w_sub0.bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, 32> p1_16 = w_sub1.bit_cast_view<uint16_t>();

  esimd::simd<uint16_t, 32> lo_pair;
  lo_pair.select<16, 1>(0) = p0_16.select<16, 2>(0);
  lo_pair.select<16, 1>(16) = p1_16.select<16, 2>(0);

  esimd::simd<uint16_t, 32> hi_pair;
  hi_pair.select<16, 1>(0) = p0_16.select<16, 2>(1);
  hi_pair.select<16, 1>(16) = p1_16.select<16, 2>(1);

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    esimd::simd<sycl::half, 32> w_lo = decode_e2m1_nib32_to_f16(lo_pair);
    acc0 += esimd::simd<float, 16>(w_lo.select<16, 1>(0)) * static_cast<float>(xf[j]);
    acc1 += esimd::simd<float, 16>(w_lo.select<16, 1>(16)) * static_cast<float>(xf[j + 8]);
    esimd::simd<sycl::half, 32> w_hi = decode_e2m1_nib32_to_f16(hi_pair);
    acc0 += esimd::simd<float, 16>(w_hi.select<16, 1>(0)) * static_cast<float>(xf[j + 4]);
    acc1 += esimd::simd<float, 16>(w_hi.select<16, 1>(16)) * static_cast<float>(xf[j + 12]);
    if (j < 3) {
      lo_pair >>= 4;
      hi_pair >>= 4;
    }
  }
  return acc0 + acc1;
}

// Full K_BLOCK=64 (2 MXFP4_G32 groups of 32) dot product for 16 N-rows.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> mxfp4_kblk64_dot16(
    const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
  esimd::simd<uint8_t, 32> sc32 = esimd::block_load<uint8_t, 32>(s_ptr, kMxScale32Props);

  esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    esimd::simd<uint32_t, 64> w64 = esimd::block_load<uint32_t, 64>(w_ptr + g * 64, kMxWeightProps);
    const esimd::simd<float, 16> sf = decode_ue8m0_to_f32(sc32.select<16, 1>(g * 16));
    const esimd::simd<float, 16> xf0 = esimd::simd<float, 16>(x_h.select<16, 1>(g * 32));
    const esimd::simd<float, 16> xf1 = esimd::simd<float, 16>(x_h.select<16, 1>(g * 32 + 16));
    esimd::simd<float, 16> g_acc =
        mxfp4_half_group_dot16(w64.select<16, 1>(0), w64.select<16, 1>(16), xf0);
    g_acc += mxfp4_half_group_dot16(w64.select<16, 1>(32), w64.select<16, 1>(48), xf1);
    sum += g_acc * sf;
  }
  return sum;
}

// Unpack 16 K x 16 N unscaled E2M1 weights (32 u32) into XMX DPAS VNNI-2 B0 (N 0..7) & B1 (N 8..15).
SYCL_ESIMD_FUNCTION inline void unpack_mxfp4_g16_unscaled_to_vnni(
    esimd::simd<uint32_t, 32> w32, esimd::simd<sycl::half, 128>& B0,
    esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<uint32_t, 64> B0_u32;
  esimd::simd<uint32_t, 64> B1_u32;

#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    esimd::simd<uint32_t, 16> p32 = w32.select<16, 1>(half_sub * 16);
    esimd::simd<uint16_t, 32> p16 = p32.bit_cast_view<uint16_t>();
    esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);

#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
      const int d1 = d0 + 1;

      {
        esimd::simd<uint16_t, 32> nib0;
        nib0.select<16, 2>(0) = src;
        nib0.select<16, 2>(1) = src >> 4;
        esimd::simd<sycl::half, 32> pair0 = decode_e2m1_nib32_to_f16(nib0);
        auto p0_u32 = pair0.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
      }
      {
        esimd::simd<uint16_t, 16> src_hi = src >> 8;
        esimd::simd<uint16_t, 32> nib1;
        nib1.select<16, 2>(0) = src_hi;
        nib1.select<16, 2>(1) = src_hi >> 4;
        esimd::simd<sycl::half, 32> pair1 = decode_e2m1_nib32_to_f16(nib1);
        auto p1_u32 = pair1.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
      }
    }
  }

  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

// GptOss clamped SwiGLU (`limit > 0`): g = min(g, limit), u = clamp(u, -limit, limit),
// act = (u + 1) * g * sigmoid(alpha * g). Standard SwiGLU when `limit <= 0`.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> apply_gpt_oss_swiglu16(
    esimd::simd<float, 16> g_sum, esimd::simd<float, 16> u_sum, float alpha, float limit) {
  if (limit > 0.0f) {
    g_sum = esimd::min(g_sum, limit);
    u_sum = esimd::min(esimd::max(u_sum, -limit), limit);
    const esimd::simd<float, 16> ag = esimd::min(esimd::max(g_sum * alpha, -60.0f), 60.0f);
    const esimd::simd<float, 16> glu = g_sum / (1.0f + esimd::exp(-ag));
    return (u_sum + 1.0f) * glu;
  }
  const esimd::simd<float, 16> gc = esimd::min(esimd::max(g_sum, -60.0f), 60.0f);
  return (g_sum / (1.0f + esimd::exp(-gc))) * u_sum;
}

// Accumulates a single 32-element MXFP4 group (2 DPAS K=16 steps) into FP32 C0[8x8], C1[8x8]
// scaled in FP32 by exact UE8M0 exponents `sf[0..15]`.
SYCL_ESIMD_FUNCTION inline void dpas_mxfp4_g32_accum(const uint32_t* w64_ptr,
                                                     const uint8_t* sc16_ptr,
                                                     const esimd::simd<sycl::half, 128>& A0,
                                                     const esimd::simd<sycl::half, 128>& A1,
                                                     esimd::simd<float, 64>& C0,
                                                     esimd::simd<float, 64>& C1) {
  esimd::simd<float, 16> sf =
      decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(sc16_ptr, kMxScale16Props));
  const esimd::simd<float, 8> sf0 = sf.select<8, 1>(0);
  const esimd::simd<float, 8> sf1 = sf.select<8, 1>(8);

  esimd::simd<float, 64> tmp0 = 0.0f;
  esimd::simd<float, 64> tmp1 = 0.0f;
  {
    const esimd::simd<uint32_t, 32> w0 = esimd::block_load<uint32_t, 32>(w64_ptr, kMxWeightProps);
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_mxfp4_g16_unscaled_to_vnni(w0, B0, B1);
    tmp0 = xmx::dpas<8, 8, float>(tmp0, B0, A0);
    tmp1 = xmx::dpas<8, 8, float>(tmp1, B1, A0);
  }
  {
    const esimd::simd<uint32_t, 32> w1 =
        esimd::block_load<uint32_t, 32>(w64_ptr + 32, kMxWeightProps);
    esimd::simd<sycl::half, 128> B0, B1;
    unpack_mxfp4_g16_unscaled_to_vnni(w1, B0, B1);
    tmp0 = xmx::dpas<8, 8, float>(tmp0, B0, A1);
    tmp1 = xmx::dpas<8, 8, float>(tmp1, B1, A1);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    C0.select<8, 1>(r * 8) += tmp0.select<8, 1>(r * 8) * sf0;
    C1.select<8, 1>(r * 8) += tmp1.select<8, 1>(r * 8) * sf1;
  }
}

// ---------------------------------------------------------------------------
// 1. MoE MXFP4_G32 Active-Expert Fused Gate+Up+SwiGLU (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float alpha, float limit) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE MXFP4 gate_up SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = Mxfp4G32Spec::kTileN;   // 16
  constexpr int kBlock = Mxfp4G32Spec::kKBlock;  // 64
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (SPLIT_K == 2 ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
  const size_t expert_bias_stride = static_cast<size_t>(2 * inter);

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
        const int tile_idx = wg_id * kWgTiles + local_t;
        const bool valid_tile = (tile_idx < total_tiles);

        const int expert_idx = valid_tile ? (tile_idx / num_tiles) : 0;
        const int nt = valid_tile ? (tile_idx % num_tiles) : 0;
        const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;

        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

        if (valid_tile && slot >= 0 && kb_begin < kb_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_blocks * 128u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 128u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_blocks * 32u;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 32u;

          for (int kb = kb_begin; kb < kb_end; ++kb) {
            esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                x + static_cast<size_t>(kb) * kBlock, kMxActProps);
            gate_acc +=
                mxfp4_kblk64_dot16(slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u,
                                   slot_sc + gate_s_base + static_cast<size_t>(kb) * 32u, x_h);
            up_acc += mxfp4_kblk64_dot16(slot_qw + up_w_base + static_cast<size_t>(kb) * 128u,
                                         slot_sc + up_s_base + static_cast<size_t>(kb) * 32u, x_h);
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (valid_tile && slot >= 0) {
            if (experts_bias != nullptr) {
              const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
              gate_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  eb + static_cast<size_t>(2 * nt) * kTileN, kMxActProps));
              up_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  eb + static_cast<size_t>(2 * nt + 1) * kTileN, kMxActProps));
            }
            const esimd::simd<float, kTileN> act =
                apply_gpt_oss_swiglu16(gate_acc, up_acc, alpha, limit);
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(act), kMxStoreProps);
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
            for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
              const uint32_t off =
                  base_off + static_cast<uint32_t>(k_s) * 2u * kTileN * sizeof(float);
              g_sum += esimd::slm_block_load<float, kTileN>(off);
              u_sum += esimd::slm_block_load<float, kTileN>(off + kTileN * sizeof(float));
            }
            if (experts_bias != nullptr) {
              const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
              g_sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  eb + static_cast<size_t>(2 * nt) * kTileN, kMxActProps));
              u_sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  eb + static_cast<size_t>(2 * nt + 1) * kTileN, kMxActProps));
            }
            const esimd::simd<float, kTileN> act =
                apply_gpt_oss_swiglu16(g_sum, u_sum, alpha, limit);
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(act), kMxStoreProps);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 2. MoE MXFP4_G32 Active-Expert Down-Projection + Per-Expert Bias + Reduce (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE MXFP4 down SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = Mxfp4G32Spec::kTileN;   // 16
  constexpr int kBlock = Mxfp4G32Spec::kKBlock;  // 64
  constexpr int kExpertThreads = 4;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kThreadsPerTile;
        const int rem = lid % kThreadsPerTile;
        const int e_lane = rem / SPLIT_K;
        const int s = rem % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;

        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> accum = 0.0f;

        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 32u;

          for (int a = e_lane; a < num_active; a += kExpertThreads) {
            const int32_t slot = active_expert_ids[a];
            if (slot < 0) continue;
            const float wt = active_expert_weights[a];
            const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

            esimd::simd<float, kTileN> e_acc = 0.0f;
            for (int kb = kb_begin; kb < kb_end; ++kb) {
              esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                  xm_a + static_cast<size_t>(kb) * kBlock, kMxActProps);
              e_acc +=
                  mxfp4_kblk64_dot16(slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
                                     slot_sc + tile_s_base + static_cast<size_t>(kb) * 32u, x_h);
            }
            if (s == 0 && experts_bias != nullptr) {
              e_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                  experts_bias + static_cast<size_t>(slot) * hidden + nt * kTileN, kMxActProps));
            }
            accum += e_acc * wt;
          }
        }

        const uint32_t my_off = static_cast<uint32_t>(lid) * kTileN * sizeof(float);
        esimd::slm_block_store<float, kTileN>(my_off, accum);
        esimd::barrier();

        if (rem == 0 && nt < num_n_tiles) {
          esimd::simd<float, kTileN> sum = accum;
          const uint32_t base_off =
              static_cast<uint32_t>(local_nt * kThreadsPerTile) * kTileN * sizeof(float);
#pragma unroll
          for (int t = 1; t < kThreadsPerTile; ++t) {
            sum += esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(t) *
                                                                       kTileN * sizeof(float));
          }
          if (residual_add != nullptr) {
            sum += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kMxActProps));
          }
          esimd::block_store<sycl::half, kTileN>(
              y + nt * kTileN, esimd::simd<sycl::half, kTileN>(sum), kMxStoreProps);
        }
      });
}

// ---------------------------------------------------------------------------
// 3. MoE MXFP4_G32 Grouped Multi-Token Gate+Up+SwiGLU via XMX DPAS (M >= 2)
// ---------------------------------------------------------------------------
inline sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit) {
  constexpr int kTileN = Mxfp4G32Spec::kTileN;   // 16
  constexpr int kBlock = Mxfp4G32Spec::kKBlock;  // 64
  constexpr int kLocal = 16;

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
  const size_t expert_bias_stride = static_cast<size_t>(2 * inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024u>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int g = wg_id / wgs_per_group;
        const int wg_in_g = wg_id - g * wgs_per_group;
        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        if (slot < 0 || cnt <= 0) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int nt = wg_in_g * kLocal + lid;
        const bool valid_nt = (nt < num_tiles);

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

        const int safe_nt = valid_nt ? nt : 0;
        const size_t gate_w_base = static_cast<size_t>(2 * safe_nt) * num_k_blocks * 128u;
        const size_t up_w_base = static_cast<size_t>(2 * safe_nt + 1) * num_k_blocks * 128u;
        const size_t gate_s_base = static_cast<size_t>(2 * safe_nt) * num_k_blocks * 32u;
        const size_t up_s_base = static_cast<size_t>(2 * safe_nt + 1) * num_k_blocks * 32u;

        const int32_t* g_toks = group_tok_ids + static_cast<size_t>(g) * group_stride;
        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;

        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int g_base = (lid & 1) * 2;

        esimd::simd<float, kTileN> g_bias = 0.0f;
        esimd::simd<float, kTileN> u_bias = 0.0f;
        if (valid_nt && experts_bias != nullptr) {
          const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
          g_bias = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt) * kTileN,
                                                         kMxActProps);
          u_bias = esimd::block_load<sycl::half, kTileN>(
              eb + static_cast<size_t>(2 * nt + 1) * kTileN, kMxActProps);
        }

        for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
          const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
          const int a_idx = (a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base;
          const int32_t a_tok = g_toks[a_idx];

          esimd::simd<float, 64> cg0 = 0.0f;
          esimd::simd<float, 64> cg1 = 0.0f;
          esimd::simd<float, 64> cu0 = 0.0f;
          esimd::simd<float, 64> cu1 = 0.0f;

#pragma nounroll
          for (int kb = 0; kb < num_k_blocks; ++kb) {
            const size_t a_src =
                static_cast<size_t>(a_tok) * hidden + static_cast<size_t>(kb) * kBlock + a_col_off;
            esimd::simd<sycl::half, 32> a32 =
                esimd::block_load<sycl::half, 32>(x + a_src, kMxActProps);
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
            esimd::barrier();

            if (valid_nt) {
              const uint8_t* gs_kb = slot_sc + gate_s_base + static_cast<size_t>(kb) * 32u;
              const uint8_t* us_kb = slot_sc + up_s_base + static_cast<size_t>(kb) * 32u;
              const uint32_t* gw_kb = slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u;
              const uint32_t* uw_kb = slot_qw + up_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
              for (int grp = 0; grp < 2; ++grp) {
                const esimd::simd<sycl::half, 128> A0 =
                    esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2) * 256u);
                const esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(
                    static_cast<uint32_t>(grp * 2 + 1) * 256u);
                dpas_mxfp4_g32_accum(gw_kb + grp * 64, gs_kb + grp * 16, A0, A1, cg0, cg1);
                dpas_mxfp4_g32_accum(uw_kb + grp * 64, us_kb + grp * 16, A0, A1, cu0, cu1);
              }
            }
            esimd::barrier();
          }

          if (valid_nt) {
            for (int r = 0; r < valid_m; ++r) {
              esimd::simd<float, kTileN> g_sum;
              esimd::simd<float, kTileN> u_sum;
              g_sum.select<8, 1>(0) = cg0.select<8, 1>(r * 8);
              g_sum.select<8, 1>(8) = cg1.select<8, 1>(r * 8);
              u_sum.select<8, 1>(0) = cu0.select<8, 1>(r * 8);
              u_sum.select<8, 1>(8) = cu1.select<8, 1>(r * 8);
              g_sum += g_bias;
              u_sum += u_bias;
              const esimd::simd<float, kTileN> act =
                  apply_gpt_oss_swiglu16(g_sum, u_sum, alpha, limit);
              const int32_t pid = g_pairs[tok_base + r];
              esimd::block_store<sycl::half, kTileN>(
                  out_mid + static_cast<size_t>(pid) * inter + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(act), kMxStoreProps);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 4. MoE MXFP4_G32 Grouped Multi-Token Down-Projection Stage 1 via XMX DPAS
// ---------------------------------------------------------------------------
inline sycl::event launch_moe_mxfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = Mxfp4G32Spec::kTileN;   // 16
  constexpr int kBlock = Mxfp4G32Spec::kKBlock;  // 64
  constexpr int kLocal = 16;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Mxfp4G32Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Mxfp4G32Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024u>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int g = wg_id / wgs_per_group;
        const int wg_in_g = wg_id - g * wgs_per_group;
        const int32_t slot = group_slots[g];
        const int cnt = group_tok_cnt[g];
        if (slot < 0 || cnt <= 0) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int nt = wg_in_g * kLocal + lid;
        const bool valid_nt = (nt < num_n_tiles);

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

        const int safe_nt = valid_nt ? nt : 0;
        const size_t tile_w_base = static_cast<size_t>(safe_nt) * num_k_blocks * 128u;
        const size_t tile_s_base = static_cast<size_t>(safe_nt) * num_k_blocks * 32u;

        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
        const float* g_wts = group_tok_wts + static_cast<size_t>(g) * group_stride;

        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int g_base = (lid & 1) * 2;

        esimd::simd<float, kTileN> d_bias = 0.0f;
        if (valid_nt && experts_bias != nullptr) {
          d_bias = esimd::block_load<sycl::half, kTileN>(
              experts_bias + static_cast<size_t>(slot) * hidden + nt * kTileN, kMxActProps);
        }

        for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
          const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
          const int a_idx = (a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base;
          const int32_t a_pid = g_pairs[a_idx];

          esimd::simd<float, 64> C0 = 0.0f;
          esimd::simd<float, 64> C1 = 0.0f;

#pragma nounroll
          for (int kb = 0; kb < num_k_blocks; ++kb) {
            const size_t a_src =
                static_cast<size_t>(a_pid) * inter + static_cast<size_t>(kb) * kBlock + a_col_off;
            esimd::simd<sycl::half, 32> a32 =
                esimd::block_load<sycl::half, 32>(x_mid + a_src, kMxActProps);
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
            esimd::barrier();

            if (valid_nt) {
              const uint8_t* s_kb = slot_sc + tile_s_base + static_cast<size_t>(kb) * 32u;
              const uint32_t* w_kb = slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
              for (int grp = 0; grp < 2; ++grp) {
                const esimd::simd<sycl::half, 128> A0 =
                    esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2) * 256u);
                const esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(
                    static_cast<uint32_t>(grp * 2 + 1) * 256u);
                dpas_mxfp4_g32_accum(w_kb + grp * 64, s_kb + grp * 16, A0, A1, C0, C1);
              }
            }
            esimd::barrier();
          }

          if (valid_nt) {
            for (int r = 0; r < valid_m; ++r) {
              esimd::simd<float, kTileN> sum;
              sum.select<8, 1>(0) = C0.select<8, 1>(r * 8);
              sum.select<8, 1>(8) = C1.select<8, 1>(r * 8);
              sum += d_bias;
              const int32_t pid = g_pairs[tok_base + r];
              const float wt = g_wts[tok_base + r];
              esimd::block_store<sycl::half, kTileN>(
                  pair_out_half + static_cast<size_t>(pid) * hidden + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sum * wt), kMxStoreProps);
            }
          }
        }
      });
}

}  // namespace

sycl::event launch_moe_mxfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const sycl::half* experts_bias,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float alpha,
                                            float limit) {
  const int num_k_blocks = hidden / Mxfp4G32Spec::kKBlock;
  const int sk = (num_k_blocks >= 4 && num_active <= 8) ? 4 : (num_k_blocks >= 2 ? 2 : 1);
  switch (sk) {
    case 1:
      return launch_moe_mxfp4_gate_up_swiglu_impl<1>(q, x, experts_qw, experts_sc, experts_bias,
                                                     active_expert_ids, out_mid, num_active, inter,
                                                     hidden, alpha, limit);
    case 2:
      return launch_moe_mxfp4_gate_up_swiglu_impl<2>(q, x, experts_qw, experts_sc, experts_bias,
                                                     active_expert_ids, out_mid, num_active, inter,
                                                     hidden, alpha, limit);
    default:
      return launch_moe_mxfp4_gate_up_swiglu_impl<4>(q, x, experts_qw, experts_sc, experts_bias,
                                                     active_expert_ids, out_mid, num_active, inter,
                                                     hidden, alpha, limit);
  }
}

sycl::event launch_moe_mxfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const sycl::half* experts_bias,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add) {
  const int num_k_blocks = inter / Mxfp4G32Spec::kKBlock;
  const int sk = (num_k_blocks >= 4) ? 4 : (num_k_blocks >= 2 ? 2 : 1);
  switch (sk) {
    case 1:
      return launch_moe_mxfp4_down_accum_impl<1>(q, x_mid, experts_qw, experts_sc, experts_bias,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
    case 2:
      return launch_moe_mxfp4_down_accum_impl<2>(q, x_mid, experts_qw, experts_sc, experts_bias,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
    default:
      return launch_moe_mxfp4_down_accum_impl<4>(q, x_mid, experts_qw, experts_sc, experts_bias,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
  }
}

sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit) {
  return launch_moe_mxfp4_gate_up_swiglu_grouped_xmx(
      q, x, experts_qw, experts_sc, experts_bias, group_slots, group_tok_cnt, group_tok_ids,
      group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, alpha, limit);
}

sycl::event launch_moe_mxfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  return launch_moe_mxfp4_down_grouped_xmx_stage1(
      q, x_mid, experts_qw, experts_sc, experts_bias, group_slots, group_tok_cnt, group_pair_ids,
      group_tok_wts, pair_out_half, num_groups, group_stride, hidden, inter);
}

// ---------------------------------------------------------------------------
// 5. GptOss Router GEMV + Bias + Top-K + Softmax(Top-K) (E <= 64, top_k <= 16)
// ---------------------------------------------------------------------------
sycl::event launch_gpt_oss_router_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const sycl::half* router_bias,
                                       int32_t* out_ids, float* out_wts, int num_experts,
                                       int hidden, int top_k, int m) {
  constexpr int kLocal = 32;
  constexpr uint32_t kSlmBytes = 64u * sizeof(float);  // up to 64 expert logits
  const int num_c32 = hidden / 32;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        for (int e = lid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = router_w + static_cast<size_t>(e) * hidden;
          esimd::simd<float, 32> acc = 0.0f;
          for (int c = 0; c < num_c32; ++c) {
            const esimd::simd<float, 32> xv =
                esimd::block_load<sycl::half, 32>(x_row + c * 32, kMxActProps);
            const esimd::simd<float, 32> wv =
                esimd::block_load<sycl::half, 32>(w_row + c * 32, kMxActProps);
            acc += xv * wv;
          }
          float logit = esimd::reduce<float>(acc, std::plus<>{});
          if (router_bias != nullptr) {
            logit += static_cast<float>(router_bias[e]);
          }
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(e) * sizeof(float), logit);
        }
        esimd::barrier();

        if (lid == 0) {
          float logits[64];
          for (int e = 0; e < num_experts; ++e) {
            logits[e] = esimd::slm_scalar_load<float>(static_cast<uint32_t>(e) * sizeof(float));
          }
          int32_t best_ids[16];
          float best_vals[16];
          for (int k = 0; k < top_k; ++k) {
            float mx = -1e30f;
            int idx = 0;
            for (int e = 0; e < num_experts; ++e) {
              if (logits[e] > mx) {
                mx = logits[e];
                idx = e;
              }
            }
            best_ids[k] = idx;
            best_vals[k] = mx;
            logits[idx] = -1e38f;
          }
          const float max_v = best_vals[0];
          float sum_exp = 0.0f;
          for (int k = 0; k < top_k; ++k) {
            best_vals[k] = esimd::exp(best_vals[k] - max_v);
            sum_exp += best_vals[k];
          }
          const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
          int32_t* id_dst = out_ids + static_cast<size_t>(tok) * top_k;
          float* wt_dst = out_wts + static_cast<size_t>(tok) * top_k;
          for (int k = 0; k < top_k; ++k) {
            id_dst[k] = best_ids[k];
            wt_dst[k] = best_vals[k] * inv_sum;
          }
        }
      });
}

}  // namespace xedeek::kernels
