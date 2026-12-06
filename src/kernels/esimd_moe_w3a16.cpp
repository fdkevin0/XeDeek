#include "kernels/esimd_moe_w3a16.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

// Bit-exact IEEE-754 binary16 VNNI-2 unpack of 8 K steps x 16 N cols from
// W3A16_G64 split-plane (lo16: 8 x 2-bit low planes/col; hi8: 8 x 1-bit high
// planes/col). Uses dual exponent magic biases:
//   even K: ((lo & 0x3) | ((hi & 0x1) << 2) | 0x6400) -> 1024 + u, + (-1028) = u - 4
//   odd  K: ((lo & 0xC) | ((hi & 0x2) << 3) | 0x5C00) -> 256  + u, + (-260)  = u - 4
SYCL_ESIMD_FUNCTION inline void unpack_w3_g64_oct_scaled_vnni(
    esimd::simd<uint16_t, 16> lo16, esimd::simd<uint16_t, 16> hi8,
    const esimd::simd<sycl::half, 16>& scale_h, esimd::simd<uint32_t, 32>& B0_half,
    esimd::simd<uint32_t, 32>& B1_half) {
  const esimd::simd<sycl::half, 16> kBiasEven = sycl::half(-1028.0f);
  const esimd::simd<sycl::half, 16> kBiasOdd = sycl::half(-260.0f);
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    esimd::simd<uint16_t, 16> b_ev =
        (lo16 & uint16_t(0x0003u)) | ((hi8 & uint16_t(0x0001u)) << 2) | uint16_t(0x6400u);
    esimd::simd<uint16_t, 16> b_od =
        (lo16 & uint16_t(0x000Cu)) | ((hi8 & uint16_t(0x0002u)) << 3) | uint16_t(0x5C00u);
    esimd::simd<sycl::half, 32> pair_d;
    pair_d.select<16, 2>(0) = (b_ev.bit_cast_view<sycl::half>() + kBiasEven) * scale_h;
    pair_d.select<16, 2>(1) = (b_od.bit_cast_view<sycl::half>() + kBiasOdd) * scale_h;
    auto p_u32 = pair_d.bit_cast_view<uint32_t>();
    B0_half.select<8, 1>(d * 8) = p_u32.select<8, 1>(0);
    B1_half.select<8, 1>(d * 8) = p_u32.select<8, 1>(8);
    lo16 >>= 4;
    hi8 >>= 2;
  }
}

// Overflow-safe vectorized softcap: cap * tanh(v / cap) computed via native hardware exp.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_w3_softcap16(esimd::simd<float, 16> v,
                                                                     float cap) {
  const esimd::simd<float, 16> z = v * (1.0f / cap);
  const esimd::simd<float, 16> az = esimd::abs(z);
  const esimd::simd<float, 16> e = esimd::exp(-2.0f * az);
  esimd::simd<float, 16> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, z < 0.0f);
  return t * cap;
}

// Zero-LUT 2+1 split-plane W3A16_G64 dot product for 16 rows x 64 cols (pre-scale).
// Mathematical identity:
//   u = lo2 + 4 * hi1  =>  (u - 4) = (lo2 - 4) + 4 * hi1
// Pass 1 loads lo2 in a single 256 B LSC block load and decodes 2-bit lanes via
// IEEE-754 exponent bias. Pass 2 loads hi1 in a single 128 B LSC block load after
// lo2 is dead and decodes 1-bit lanes directly at weight +4.0f into the same
// accumulators. Non-unrolled loops keep peak live GRFs under 128 (0 B spill on acm-g10).
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> w3a16_g64_dot16(
    const uint32_t* w_ptr, esimd::simd<sycl::half, 64>& x_h) {
  constexpr int kTileN = W3A16G64Spec::kTileN;  // 16
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadUncached64;

  esimd::simd<float, kTileN> acc0 = 0.0f;
  esimd::simd<float, kTileN> acc1 = 0.0f;

  // Pass 1: lo2 plane [0..63] u32 (1 x 256 B LSC block load).
  {
    esimd::simd<uint32_t, 64> lo2 = esimd::block_load<uint32_t, 64>(w_ptr, kWeightProps);

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
      esimd::simd<uint32_t, kTileN> w = lo2.select<kTileN, 1>(p * kTileN);
      esimd::simd<uint32_t, kTileN> w_hi = w >> 16;
      esimd::simd<float, 16> xf = x_h.select<16, 1>(p * 16);

      esimd::simd<uint32_t, kTileN> b0 = (w & 0x00000003u) | 0x4B000000u;
      esimd::simd<uint32_t, kTileN> b8 = (w_hi & 0x00000003u) | 0x4B000000u;
      acc0 += (b0.bit_cast_view<float>() - 8388612.0f) * static_cast<float>(xf[0]);
      acc1 += (b8.bit_cast_view<float>() - 8388612.0f) * static_cast<float>(xf[8]);

      b0 = (w & 0x0000000Cu) | 0x4A000000u;
      b8 = (w_hi & 0x0000000Cu) | 0x4A000000u;
      acc0 += (b0.bit_cast_view<float>() - 2097156.0f) * static_cast<float>(xf[1]);
      acc1 += (b8.bit_cast_view<float>() - 2097156.0f) * static_cast<float>(xf[9]);

      b0 = (w & 0x00000030u) | 0x49000000u;
      b8 = (w_hi & 0x00000030u) | 0x49000000u;
      acc0 += (b0.bit_cast_view<float>() - 524292.0f) * static_cast<float>(xf[2]);
      acc1 += (b8.bit_cast_view<float>() - 524292.0f) * static_cast<float>(xf[10]);

      b0 = (w & 0x000000C0u) | 0x48000000u;
      b8 = (w_hi & 0x000000C0u) | 0x48000000u;
      acc0 += (b0.bit_cast_view<float>() - 131076.0f) * static_cast<float>(xf[3]);
      acc1 += (b8.bit_cast_view<float>() - 131076.0f) * static_cast<float>(xf[11]);

      b0 = (w & 0x00000300u) | 0x47000000u;
      b8 = (w_hi & 0x00000300u) | 0x47000000u;
      acc0 += (b0.bit_cast_view<float>() - 32772.0f) * static_cast<float>(xf[4]);
      acc1 += (b8.bit_cast_view<float>() - 32772.0f) * static_cast<float>(xf[12]);

      b0 = (w & 0x00000C00u) | 0x46000000u;
      b8 = (w_hi & 0x00000C00u) | 0x46000000u;
      acc0 += (b0.bit_cast_view<float>() - 8196.0f) * static_cast<float>(xf[5]);
      acc1 += (b8.bit_cast_view<float>() - 8196.0f) * static_cast<float>(xf[13]);

      b0 = (w & 0x00003000u) | 0x45000000u;
      b8 = (w_hi & 0x00003000u) | 0x45000000u;
      acc0 += (b0.bit_cast_view<float>() - 2052.0f) * static_cast<float>(xf[6]);
      acc1 += (b8.bit_cast_view<float>() - 2052.0f) * static_cast<float>(xf[14]);

      b0 = (w & 0x0000C000u) | 0x44000000u;
      b8 = (w_hi & 0x0000C000u) | 0x44000000u;
      acc0 += (b0.bit_cast_view<float>() - 516.0f) * static_cast<float>(xf[7]);
      acc1 += (b8.bit_cast_view<float>() - 516.0f) * static_cast<float>(xf[15]);
    }
  }

  // Pass 2: hi1 plane [64..95] u32 (1 x 128 B LSC block load).
  // IEEE-754 exponents 2^25..2^22 map single bits [0..3] directly to {0.0f, 4.0f}.
  {
    esimd::simd<uint32_t, 32> hi_blk =
        esimd::block_load<uint32_t, 32>(w_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);

#pragma nounroll
    for (int q = 0; q < 2; ++q) {
      esimd::simd<uint32_t, kTileN> h = hi_blk.select<kTileN, 1>(q * kTileN);
      esimd::simd<uint32_t, kTileN> h_hi = h >> 16;
      esimd::simd<float, 16> xf_lo = x_h.select<16, 1>(q * 32);
      esimd::simd<float, 16> xf_hi = x_h.select<16, 1>(q * 32 + 16);

#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        esimd::simd<uint32_t, kTileN> b0 = (h & 1u) | 0x4C000000u;
        esimd::simd<uint32_t, kTileN> b1 = (h_hi & 1u) | 0x4C000000u;
        acc0 += (b0.bit_cast_view<float>() - 33554432.0f) * static_cast<float>(xf_lo[sub * 4 + 0]);
        acc1 += (b1.bit_cast_view<float>() - 33554432.0f) * static_cast<float>(xf_hi[sub * 4 + 0]);

        b0 = (h & 2u) | 0x4B800000u;
        b1 = (h_hi & 2u) | 0x4B800000u;
        acc0 += (b0.bit_cast_view<float>() - 16777216.0f) * static_cast<float>(xf_lo[sub * 4 + 1]);
        acc1 += (b1.bit_cast_view<float>() - 16777216.0f) * static_cast<float>(xf_hi[sub * 4 + 1]);

        b0 = (h & 4u) | 0x4B000000u;
        b1 = (h_hi & 4u) | 0x4B000000u;
        acc0 += (b0.bit_cast_view<float>() - 8388608.0f) * static_cast<float>(xf_lo[sub * 4 + 2]);
        acc1 += (b1.bit_cast_view<float>() - 8388608.0f) * static_cast<float>(xf_hi[sub * 4 + 2]);

        b0 = (h & 8u) | 0x4A800000u;
        b1 = (h_hi & 8u) | 0x4A800000u;
        acc0 += (b0.bit_cast_view<float>() - 4194304.0f) * static_cast<float>(xf_lo[sub * 4 + 3]);
        acc1 += (b1.bit_cast_view<float>() - 4194304.0f) * static_cast<float>(xf_hi[sub * 4 + 3]);

        h >>= 4;
        h_hi >>= 4;
      }
    }
  }

  return acc0 + acc1;
}

// Paired gate+up W3A16_G64 dot product for 16 rows x 64 cols (pre-scale).
// Issues gw and uw LSC block loads back-to-back in each split-plane pass for 2x MLP
// on acm-g10 while sharing FP16->FP32 activation conversions across gate and up.
// Non-unrolled loops keep peak live GRFs under 128 (0 B spill on acm-g10).
SYCL_ESIMD_FUNCTION inline void w3a16_g64_dot16_pair(const uint32_t* gw_ptr, const uint32_t* uw_ptr,
                                                     esimd::simd<sycl::half, 64>& x_h,
                                                     esimd::simd<float, 16>& out_g,
                                                     esimd::simd<float, 16>& out_u) {
  constexpr int kTileN = W3A16G64Spec::kTileN;  // 16
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadUncached64;

  esimd::simd<float, kTileN> g_acc0 = 0.0f;
  esimd::simd<float, kTileN> g_acc1 = 0.0f;
  esimd::simd<float, kTileN> u_acc0 = 0.0f;
  esimd::simd<float, kTileN> u_acc1 = 0.0f;

  // Pass 1: interleaved lo2 plane loads [0..63] u32 (2 x 256 B LSC block loads).
  {
    esimd::simd<uint32_t, 64> g_lo2 = esimd::block_load<uint32_t, 64>(gw_ptr, kWeightProps);
    esimd::simd<uint32_t, 64> u_lo2 = esimd::block_load<uint32_t, 64>(uw_ptr, kWeightProps);

    auto accum_lo2 = [](esimd::simd<uint32_t, kTileN> w, const esimd::simd<float, 16>& xf,
                        esimd::simd<float, kTileN>& acc0,
                        esimd::simd<float, kTileN>& acc1) SYCL_ESIMD_FUNCTION {
      esimd::simd<uint32_t, kTileN> w_hi = w >> 16;

      esimd::simd<uint32_t, kTileN> b0 = (w & 0x00000003u) | 0x4B000000u;
      esimd::simd<uint32_t, kTileN> b8 = (w_hi & 0x00000003u) | 0x4B000000u;
      acc0 += (b0.bit_cast_view<float>() - 8388612.0f) * static_cast<float>(xf[0]);
      acc1 += (b8.bit_cast_view<float>() - 8388612.0f) * static_cast<float>(xf[8]);

      b0 = (w & 0x0000000Cu) | 0x4A000000u;
      b8 = (w_hi & 0x0000000Cu) | 0x4A000000u;
      acc0 += (b0.bit_cast_view<float>() - 2097156.0f) * static_cast<float>(xf[1]);
      acc1 += (b8.bit_cast_view<float>() - 2097156.0f) * static_cast<float>(xf[9]);

      b0 = (w & 0x00000030u) | 0x49000000u;
      b8 = (w_hi & 0x00000030u) | 0x49000000u;
      acc0 += (b0.bit_cast_view<float>() - 524292.0f) * static_cast<float>(xf[2]);
      acc1 += (b8.bit_cast_view<float>() - 524292.0f) * static_cast<float>(xf[10]);

      b0 = (w & 0x000000C0u) | 0x48000000u;
      b8 = (w_hi & 0x000000C0u) | 0x48000000u;
      acc0 += (b0.bit_cast_view<float>() - 131076.0f) * static_cast<float>(xf[3]);
      acc1 += (b8.bit_cast_view<float>() - 131076.0f) * static_cast<float>(xf[11]);

      b0 = (w & 0x00000300u) | 0x47000000u;
      b8 = (w_hi & 0x00000300u) | 0x47000000u;
      acc0 += (b0.bit_cast_view<float>() - 32772.0f) * static_cast<float>(xf[4]);
      acc1 += (b8.bit_cast_view<float>() - 32772.0f) * static_cast<float>(xf[12]);

      b0 = (w & 0x00000C00u) | 0x46000000u;
      b8 = (w_hi & 0x00000C00u) | 0x46000000u;
      acc0 += (b0.bit_cast_view<float>() - 8196.0f) * static_cast<float>(xf[5]);
      acc1 += (b8.bit_cast_view<float>() - 8196.0f) * static_cast<float>(xf[13]);

      b0 = (w & 0x00003000u) | 0x45000000u;
      b8 = (w_hi & 0x00003000u) | 0x45000000u;
      acc0 += (b0.bit_cast_view<float>() - 2052.0f) * static_cast<float>(xf[6]);
      acc1 += (b8.bit_cast_view<float>() - 2052.0f) * static_cast<float>(xf[14]);

      b0 = (w & 0x0000C000u) | 0x44000000u;
      b8 = (w_hi & 0x0000C000u) | 0x44000000u;
      acc0 += (b0.bit_cast_view<float>() - 516.0f) * static_cast<float>(xf[7]);
      acc1 += (b8.bit_cast_view<float>() - 516.0f) * static_cast<float>(xf[15]);
    };

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
      const esimd::simd<float, 16> xf = x_h.select<16, 1>(p * 16);
      accum_lo2(g_lo2.select<kTileN, 1>(p * kTileN), xf, g_acc0, g_acc1);
      accum_lo2(u_lo2.select<kTileN, 1>(p * kTileN), xf, u_acc0, u_acc1);
    }
  }

  // Pass 2: interleaved hi1 plane loads [64..95] u32 (2 x 128 B LSC block loads).
  {
    esimd::simd<uint32_t, 32> g_hi =
        esimd::block_load<uint32_t, 32>(gw_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);
    esimd::simd<uint32_t, 32> u_hi =
        esimd::block_load<uint32_t, 32>(uw_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);

    auto accum_hi1 = [](esimd::simd<uint32_t, kTileN> h, const esimd::simd<float, 16>& xf_lo,
                        const esimd::simd<float, 16>& xf_hi, esimd::simd<float, kTileN>& acc0,
                        esimd::simd<float, kTileN>& acc1) SYCL_ESIMD_FUNCTION {
      esimd::simd<uint32_t, kTileN> h_hi = h >> 16;

#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        esimd::simd<uint32_t, kTileN> b0 = (h & 1u) | 0x4C000000u;
        esimd::simd<uint32_t, kTileN> b1 = (h_hi & 1u) | 0x4C000000u;
        acc0 += (b0.bit_cast_view<float>() - 33554432.0f) * static_cast<float>(xf_lo[sub * 4 + 0]);
        acc1 += (b1.bit_cast_view<float>() - 33554432.0f) * static_cast<float>(xf_hi[sub * 4 + 0]);

        b0 = (h & 2u) | 0x4B800000u;
        b1 = (h_hi & 2u) | 0x4B800000u;
        acc0 += (b0.bit_cast_view<float>() - 16777216.0f) * static_cast<float>(xf_lo[sub * 4 + 1]);
        acc1 += (b1.bit_cast_view<float>() - 16777216.0f) * static_cast<float>(xf_hi[sub * 4 + 1]);

        b0 = (h & 4u) | 0x4B000000u;
        b1 = (h_hi & 4u) | 0x4B000000u;
        acc0 += (b0.bit_cast_view<float>() - 8388608.0f) * static_cast<float>(xf_lo[sub * 4 + 2]);
        acc1 += (b1.bit_cast_view<float>() - 8388608.0f) * static_cast<float>(xf_hi[sub * 4 + 2]);

        b0 = (h & 8u) | 0x4A800000u;
        b1 = (h_hi & 8u) | 0x4A800000u;
        acc0 += (b0.bit_cast_view<float>() - 4194304.0f) * static_cast<float>(xf_lo[sub * 4 + 3]);
        acc1 += (b1.bit_cast_view<float>() - 4194304.0f) * static_cast<float>(xf_hi[sub * 4 + 3]);

        h >>= 4;
        h_hi >>= 4;
      }
    };

#pragma nounroll
    for (int q = 0; q < 2; ++q) {
      const esimd::simd<float, 16> xf_lo = x_h.select<16, 1>(q * 32);
      const esimd::simd<float, 16> xf_hi = x_h.select<16, 1>(q * 32 + 16);
      accum_hi1(g_hi.select<kTileN, 1>(q * kTileN), xf_lo, xf_hi, g_acc0, g_acc1);
      accum_hi1(u_hi.select<kTileN, 1>(q * kTileN), xf_lo, xf_hi, u_acc0, u_acc1);
    }
  }

  out_g = g_acc0 + g_acc1;
  out_u = u_acc0 + u_acc1;
}

// ---------------------------------------------------------------------------
// 1. Batched Active-Expert W3A16_G64 Fused Gate + Up + (Softcapped) SwiGLU
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_w3a16_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "MoE W3A16 gate_up SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 32 (SK<=2) or 16 (SK>=4)
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(2 * inter, hidden);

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
          constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadStream32;

          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * kU32PerBlk;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kU32PerBlk;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

          constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            esimd::simd<sycl::half, kGroup> x_h = esimd::block_load<sycl::half, kGroup>(
                x + static_cast<size_t>(kg) * kGroup, kActProps);
            const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * kU32PerBlk;
            const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * kU32PerBlk;

            esimd::simd<float, kTileN> g_raw;
            esimd::simd<float, kTileN> u_raw;
            w3a16_g64_dot16_pair(gw_ptr, uw_ptr, x_h, g_raw, u_raw);
            const esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            const esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
            gate_acc += g_raw * gs;
            up_acc += u_raw * us;
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (valid_tile && slot >= 0) {
            esimd::simd<float, kTileN> g_sum = gate_acc;
            esimd::simd<float, kTileN> u_sum = up_acc;
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_w3_softcap16(g_sum, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_w3_softcap16(u_sum, up_cap);
            }
            const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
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
              if (gate_cap > 0.0f) g_sum = esimd_w3_softcap16(g_sum, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_w3_softcap16(u_sum, up_cap);
            }
            const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 2. Batched Active-Expert W3A16_G64 Down-Projection + Weighted Accumulation
//    Single-kernel lock-free SLM reduction across active experts & SPLIT_K.
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_w3a16_down_accum_impl(sycl::queue& q, const sycl::half* x_mid,
                                                    const uint32_t* experts_qw,
                                                    const sycl::half* experts_sc,
                                                    const int32_t* active_expert_ids,
                                                    const float* active_expert_weights,
                                                    sycl::half* y, int num_active, int hidden,
                                                    int inter, const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE W3A16 down_accum SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;  // 8, 16, or 32
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;  // 16 (SK=1,2) or 32 (SK=4)
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kTileN * sizeof(float);

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(hidden, inter);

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
          constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadStream32;

          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * kU32PerBlk;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;

          for (int e = e_tid; e < num_active; e += kExpertThreads) {
            const int32_t slot = active_expert_ids[e];
            if (slot < 0) continue;
            const float rw = active_expert_weights[e];

            const sycl::half* x_e = x_mid + static_cast<size_t>(e) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

            constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

            esimd::simd<float, kTileN> exp_acc = 0.0f;
            for (int kg = kg_begin; kg < kg_end; ++kg) {
              esimd::simd<sycl::half, kGroup> x_h = esimd::block_load<sycl::half, kGroup>(
                  x_e + static_cast<size_t>(kg) * kGroup, kActProps);
              const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * kU32PerBlk;

              const esimd::simd<float, kTileN> raw = w3a16_g64_dot16(w_ptr, x_h);
              const esimd::simd<float, kTileN> sf = esimd::block_load<sycl::half, kTileN>(
                  slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
              exp_acc += raw * sf;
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
            constexpr auto kResProps = xedeek::esimd_lsc::kLoadCached32;
            sum += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kResProps));
          }
          esimd::block_store<sycl::half, kTileN>(y + nt * kTileN,
                                                 esimd::simd<sycl::half, kTileN>(sum));
        }
      });
}

// ---------------------------------------------------------------------------
// 3. Grouped Multi-Token W3A16_G64 Gate + Up + SwiGLU (Verify & Prefill)
//    Unrolled zero-indirect-GRF lo2/hi1 decode, 6-way concurrent LSC prefetch
//    (2x256B lo2 + 2x128B hi1 + 2x32B scales = 832 B in flight), 4-token reuse
//    (base += 4), and SPLIT_K=8/4 SLM reduction (0 B GRF spill on acm-g10).
// ---------------------------------------------------------------------------
template <int BN>
SYCL_ESIMD_FUNCTION inline void w3a16_g64_gate_up_range_ntok(
    const sycl::half* x, int hidden, int32_t tok0, int32_t tok1, int32_t tok2, int32_t tok3,
    const uint32_t* slot_qw, const sycl::half* slot_sc, size_t gate_w_base, size_t up_w_base,
    size_t gate_s_base, size_t up_s_base, int kg_begin, int kg_end,
    esimd::simd<float, BN * 16>& out_g, esimd::simd<float, BN * 16>& out_u) {
  static_assert(BN >= 1 && BN <= 4, "BN must be 1..4");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadUncached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadStream32;
  constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

  const sycl::half* x_p0 = x + static_cast<size_t>(tok0) * hidden;
  const sycl::half* x_p1 = x + static_cast<size_t>(tok1) * hidden;
  const sycl::half* x_p2 = x + static_cast<size_t>(tok2) * hidden;
  const sycl::half* x_p3 = x + static_cast<size_t>(tok3) * hidden;
  out_g = 0.0f;
  out_u = 0.0f;

  for (int kg = kg_begin; kg < kg_end; ++kg) {
    const size_t kg_off = static_cast<size_t>(kg) * kGroup;
    const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * kU32PerBlk;
    const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * kU32PerBlk;

    esimd::simd<sycl::half, BN * kGroup> x_h;
    x_h.template select<kGroup, 1>(0) =
        esimd::block_load<sycl::half, kGroup>(x_p0 + kg_off, kActProps);
    if constexpr (BN > 1) {
      x_h.template select<kGroup, 1>(64) =
          esimd::block_load<sycl::half, kGroup>(x_p1 + kg_off, kActProps);
    }
    if constexpr (BN > 2) {
      x_h.template select<kGroup, 1>(128) =
          esimd::block_load<sycl::half, kGroup>(x_p2 + kg_off, kActProps);
    }
    if constexpr (BN > 3) {
      x_h.template select<kGroup, 1>(192) =
          esimd::block_load<sycl::half, kGroup>(x_p3 + kg_off, kActProps);
    }

    esimd::simd<float, BN * kTileN> ga = 0.0f;
    esimd::simd<float, BN * kTileN> gb = 0.0f;
    esimd::simd<float, BN * kTileN> ua = 0.0f;
    esimd::simd<float, BN * kTileN> ub = 0.0f;

    // Pass 1: paired 2x256B lo2 block loads; g_lo2/u_lo2 die before Pass 2.
    {
      esimd::simd<uint32_t, 64> g_lo2 = esimd::block_load<uint32_t, 64>(gw_ptr, kWeightProps);
      esimd::simd<uint32_t, 64> u_lo2 = esimd::block_load<uint32_t, 64>(uw_ptr, kWeightProps);

      auto accum_lo2 = [&](esimd::simd<uint32_t, kTileN> w, const esimd::simd<float, BN * 16>& xf,
                           esimd::simd<float, BN * kTileN>& acc_a,
                           esimd::simd<float, BN * kTileN>& acc_b) SYCL_ESIMD_FUNCTION {
        esimd::simd<uint32_t, kTileN> w_hi = w >> 16;
        auto step = [&](uint32_t mask, uint32_t exp_bits, float bias, int i0, int i1)
                        SYCL_ESIMD_FUNCTION {
                          esimd::simd<uint32_t, kTileN> b0 = (w & mask) | exp_bits;
                          esimd::simd<uint32_t, kTileN> b1 = (w_hi & mask) | exp_bits;
                          const esimd::simd<float, kTileN> v0 = b0.bit_cast_view<float>() - bias;
                          const esimd::simd<float, kTileN> v1 = b1.bit_cast_view<float>() - bias;
#pragma unroll
                          for (int r = 0; r < BN; ++r) {
                            acc_a.template select<kTileN, 1>(r * kTileN) +=
                                v0 * static_cast<float>(xf[r * 16 + i0]);
                            acc_b.template select<kTileN, 1>(r * kTileN) +=
                                v1 * static_cast<float>(xf[r * 16 + i1]);
                          }
                        };
        step(0x00000003u, 0x4B000000u, 8388612.0f, 0, 8);
        step(0x0000000Cu, 0x4A000000u, 2097156.0f, 1, 9);
        step(0x00000030u, 0x49000000u, 524292.0f, 2, 10);
        step(0x000000C0u, 0x48000000u, 131076.0f, 3, 11);
        step(0x00000300u, 0x47000000u, 32772.0f, 4, 12);
        step(0x00000C00u, 0x46000000u, 8196.0f, 5, 13);
        step(0x00003000u, 0x45000000u, 2052.0f, 6, 14);
        step(0x0000C000u, 0x44000000u, 516.0f, 7, 15);
      };

#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        esimd::simd<float, BN * 16> xf;
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          const esimd::simd<float, 16> xf_r = x_h.template select<16, 1>(r * 64 + p * 16);
          xf.template select<16, 1>(r * 16) = xf_r;
        }
        accum_lo2(g_lo2.select<kTileN, 1>(p * kTileN), xf, ga, gb);
        accum_lo2(u_lo2.select<kTileN, 1>(p * kTileN), xf, ua, ub);
      }
    }

    // Pass 2: paired 2x128B hi1 + 2x32B scale loads (320B concurrent LSC).
    esimd::simd<sycl::half, kTileN> gs_h;
    esimd::simd<sycl::half, kTileN> us_h;
    {
      esimd::simd<uint32_t, 32> g_hi =
          esimd::block_load<uint32_t, 32>(gw_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);
      esimd::simd<uint32_t, 32> u_hi =
          esimd::block_load<uint32_t, 32>(uw_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);
      gs_h = esimd::block_load<sycl::half, kTileN>(
          slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      us_h = esimd::block_load<sycl::half, kTileN>(
          slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

      auto accum_hi1 = [&](esimd::simd<uint32_t, kTileN> h,
                           const esimd::simd<float, BN * 16>& xf_lo,
                           const esimd::simd<float, BN * 16>& xf_hi,
                           esimd::simd<float, BN * kTileN>& acc_a,
                           esimd::simd<float, BN * kTileN>& acc_b) SYCL_ESIMD_FUNCTION {
        esimd::simd<uint32_t, kTileN> h_hi = h >> 16;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          auto step1 = [&](uint32_t mask, uint32_t exp_bits, float bias, int idx)
                           SYCL_ESIMD_FUNCTION {
                             esimd::simd<uint32_t, kTileN> b0 = (h & mask) | exp_bits;
                             esimd::simd<uint32_t, kTileN> b1 = (h_hi & mask) | exp_bits;
                             const esimd::simd<float, kTileN> v0 = b0.bit_cast_view<float>() - bias;
                             const esimd::simd<float, kTileN> v1 = b1.bit_cast_view<float>() - bias;
#pragma unroll
                             for (int r = 0; r < BN; ++r) {
                               acc_a.template select<kTileN, 1>(r * kTileN) +=
                                   v0 * static_cast<float>(xf_lo[r * 16 + sub * 4 + idx]);
                               acc_b.template select<kTileN, 1>(r * kTileN) +=
                                   v1 * static_cast<float>(xf_hi[r * 16 + sub * 4 + idx]);
                             }
                           };
          step1(1u, 0x4C000000u, 33554432.0f, 0);
          step1(2u, 0x4B800000u, 16777216.0f, 1);
          step1(4u, 0x4B000000u, 8388608.0f, 2);
          step1(8u, 0x4A800000u, 4194304.0f, 3);
          h >>= 4;
          h_hi >>= 4;
        }
      };

#pragma nounroll
      for (int q_idx = 0; q_idx < 2; ++q_idx) {
        esimd::simd<float, BN * 16> xf_lo;
        esimd::simd<float, BN * 16> xf_hi;
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          const esimd::simd<float, 16> xfl_r = x_h.template select<16, 1>(r * 64 + q_idx * 32);
          const esimd::simd<float, 16> xfh_r = x_h.template select<16, 1>(r * 64 + q_idx * 32 + 16);
          xf_lo.template select<16, 1>(r * 16) = xfl_r;
          xf_hi.template select<16, 1>(r * 16) = xfh_r;
        }
        accum_hi1(g_hi.select<kTileN, 1>(q_idx * kTileN), xf_lo, xf_hi, ga, gb);
        accum_hi1(u_hi.select<kTileN, 1>(q_idx * kTileN), xf_lo, xf_hi, ua, ub);
      }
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

template <int BN>
SYCL_ESIMD_FUNCTION inline void w3a16_g64_down_range_ntok(
    const sycl::half* x_mid, int inter, int32_t pid0, int32_t pid1, int32_t pid2, int32_t pid3,
    const uint32_t* slot_qw, const sycl::half* slot_sc, size_t tile_w_base, size_t tile_s_base,
    int kg_begin, int kg_end, esimd::simd<float, BN * 16>& out_sp) {
  static_assert(BN >= 1 && BN <= 4, "BN must be 1..4");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr auto kWeightProps = xedeek::esimd_lsc::kLoadUncached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadStream32;
  constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;

  const sycl::half* x_p0 = x_mid + static_cast<size_t>(pid0) * inter;
  const sycl::half* x_p1 = x_mid + static_cast<size_t>(pid1) * inter;
  const sycl::half* x_p2 = x_mid + static_cast<size_t>(pid2) * inter;
  const sycl::half* x_p3 = x_mid + static_cast<size_t>(pid3) * inter;
  out_sp = 0.0f;

  for (int kg = kg_begin; kg < kg_end; ++kg) {
    const size_t kg_off = static_cast<size_t>(kg) * kGroup;
    const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * kU32PerBlk;

    esimd::simd<uint32_t, 64> lo2 = esimd::block_load<uint32_t, 64>(w_ptr, kWeightProps);
    esimd::simd<uint32_t, 32> hi1 =
        esimd::block_load<uint32_t, 32>(w_ptr + W3A16G64Spec::kLo2U32PerGroup, kWeightProps);
    esimd::simd<sycl::half, kTileN> sf_h = esimd::block_load<sycl::half, kTileN>(
        slot_sc + tile_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);

    esimd::simd<sycl::half, BN * kGroup> x_h;
    x_h.template select<kGroup, 1>(0) =
        esimd::block_load<sycl::half, kGroup>(x_p0 + kg_off, kActProps);
    if constexpr (BN > 1) {
      x_h.template select<kGroup, 1>(64) =
          esimd::block_load<sycl::half, kGroup>(x_p1 + kg_off, kActProps);
    }
    if constexpr (BN > 2) {
      x_h.template select<kGroup, 1>(128) =
          esimd::block_load<sycl::half, kGroup>(x_p2 + kg_off, kActProps);
    }
    if constexpr (BN > 3) {
      x_h.template select<kGroup, 1>(192) =
          esimd::block_load<sycl::half, kGroup>(x_p3 + kg_off, kActProps);
    }

    esimd::simd<float, BN * kTileN> ga = 0.0f;
    esimd::simd<float, BN * kTileN> gb = 0.0f;

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
      esimd::simd<uint32_t, kTileN> w = lo2.select<kTileN, 1>(p * kTileN);
      esimd::simd<uint32_t, kTileN> w_hi = w >> 16;
      esimd::simd<float, BN * 16> xf;
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        const esimd::simd<float, 16> xf_r = x_h.template select<16, 1>(r * 64 + p * 16);
        xf.template select<16, 1>(r * 16) = xf_r;
      }

      auto step = [&](uint32_t mask, uint32_t exp_bits, float bias, int i0,
                      int i1) SYCL_ESIMD_FUNCTION {
        esimd::simd<uint32_t, kTileN> b0 = (w & mask) | exp_bits;
        esimd::simd<uint32_t, kTileN> b1 = (w_hi & mask) | exp_bits;
        const esimd::simd<float, kTileN> v0 = b0.bit_cast_view<float>() - bias;
        const esimd::simd<float, kTileN> v1 = b1.bit_cast_view<float>() - bias;
#pragma unroll
        for (int r = 0; r < BN; ++r) {
          ga.template select<kTileN, 1>(r * kTileN) += v0 * static_cast<float>(xf[r * 16 + i0]);
          gb.template select<kTileN, 1>(r * kTileN) += v1 * static_cast<float>(xf[r * 16 + i1]);
        }
      };
      step(0x00000003u, 0x4B000000u, 8388612.0f, 0, 8);
      step(0x0000000Cu, 0x4A000000u, 2097156.0f, 1, 9);
      step(0x00000030u, 0x49000000u, 524292.0f, 2, 10);
      step(0x000000C0u, 0x48000000u, 131076.0f, 3, 11);
      step(0x00000300u, 0x47000000u, 32772.0f, 4, 12);
      step(0x00000C00u, 0x46000000u, 8196.0f, 5, 13);
      step(0x00003000u, 0x45000000u, 2052.0f, 6, 14);
      step(0x0000C000u, 0x44000000u, 516.0f, 7, 15);
    }

#pragma nounroll
    for (int q_idx = 0; q_idx < 2; ++q_idx) {
      esimd::simd<uint32_t, kTileN> h = hi1.select<kTileN, 1>(q_idx * kTileN);
      esimd::simd<uint32_t, kTileN> h_hi = h >> 16;
      esimd::simd<float, BN * 16> xf_lo;
      esimd::simd<float, BN * 16> xf_hi;
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        const esimd::simd<float, 16> xfl_r = x_h.template select<16, 1>(r * 64 + q_idx * 32);
        const esimd::simd<float, 16> xfh_r = x_h.template select<16, 1>(r * 64 + q_idx * 32 + 16);
        xf_lo.template select<16, 1>(r * 16) = xfl_r;
        xf_hi.template select<16, 1>(r * 16) = xfh_r;
      }

#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        auto step1 = [&](uint32_t mask, uint32_t exp_bits, float bias, int idx)
                         SYCL_ESIMD_FUNCTION {
                           esimd::simd<uint32_t, kTileN> b0 = (h & mask) | exp_bits;
                           esimd::simd<uint32_t, kTileN> b1 = (h_hi & mask) | exp_bits;
                           const esimd::simd<float, kTileN> v0 = b0.bit_cast_view<float>() - bias;
                           const esimd::simd<float, kTileN> v1 = b1.bit_cast_view<float>() - bias;
#pragma unroll
                           for (int r = 0; r < BN; ++r) {
                             ga.template select<kTileN, 1>(r * kTileN) +=
                                 v0 * static_cast<float>(xf_lo[r * 16 + sub * 4 + idx]);
                             gb.template select<kTileN, 1>(r * kTileN) +=
                                 v1 * static_cast<float>(xf_hi[r * 16 + sub * 4 + idx]);
                           }
                         };
        step1(1u, 0x4C000000u, 33554432.0f, 0);
        step1(2u, 0x4B800000u, 16777216.0f, 1);
        step1(4u, 0x4B000000u, 8388608.0f, 2);
        step1(8u, 0x4A800000u, 4194304.0f, 3);
        h >>= 4;
        h_hi >>= 4;
      }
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

// Adaptive Split-K (SK = 2 for M_e <= 16, SK = 1 BK=32 for M_e > 16 with M<=32
// fast-skip) Cooperative SLM XMX DPAS W3A16_G64 Gate+Up+SwiGLU bundle executor
// (16 threads/WG, kWgTiles=4 -> 10 WGs/bundle = 80 WGs/8-experts = 1 wave,
// 12 KB SLM <= 16 KB HW chunk, 0 B spill).
template <bool SOFTCAP>
SYCL_ESIMD_FUNCTION inline void run_w3_gate_up_xmx_bundle(
    const sycl::half* x, const uint32_t* slot_qw, const sycl::half* slot_sc,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    const esimd::simd<int32_t, 8>& bundle_g, const esimd::simd<int32_t, 8>& bundle_pref, int n_grp,
    int total_toks, int base_in_g, int group_stride, int lid, int wg_in_b, int num_tiles,
    int num_k_groups, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kWgTiles = 4;

  const int nt_wg_base = wg_in_b * kWgTiles;
  if (nt_wg_base >= num_tiles) return;

  constexpr auto kXmxWeightProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kXmxActProps = xedeek::esimd_lsc::kLoadCached32;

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
      if (gate_cap > 0.0f) g_sum = esimd_w3_softcap16(g_sum, gate_cap);
      if (up_cap > 0.0f) u_sum = esimd_w3_softcap16(u_sum, up_cap);
    }
    const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
    esimd::block_store<sycl::half, kTileN>(
        out_mid + static_cast<size_t>(pair_id) * inter + my_nt * kTileN,
        esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
  };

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
    const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kU32PerBlk;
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
          slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kXmxActProps);
      const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk;

#pragma nounroll
      for (int q_sub = 0; q_sub < 2; ++q_sub) {
        const esimd::simd<uint32_t, 16> hi_u32 =
            esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kXmxWeightProps);
#pragma unroll
        for (int ks_bit = 0; ks_bit < 2; ++ks_bit) {
          const int p_sub = 2 * q_sub + ks_bit;
          const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + p_sub * 16);

          esimd::simd<sycl::half, 32> a_32;
          a_32.select<16, 1>(0) =
              esimd::block_load<sycl::half, 16>(x + (r0_off + k_off), kXmxActProps);
          a_32.select<16, 1>(16) =
              esimd::block_load<sycl::half, 16>(x + (r1_off + k_off), kXmxActProps);
          esimd::slm_block_store<sycl::half, 32>(a_store_off, a_32);

          const esimd::simd<uint32_t, 16> lo_u32 =
              esimd::block_load<uint32_t, 16>(w_kg + p_sub * 16, kXmxWeightProps);
#pragma unroll
          for (int hd = 0; hd < 2; ++hd) {
            const esimd::simd<uint16_t, 16> lo16 = lo_u32 >> (hd * 16);
            const esimd::simd<uint16_t, 16> hi8 = (hi_u32 >> (((ks_bit << 1) | hd) * 8)) & 0xFFu;
            esimd::simd<uint32_t, 32> b0_h, b1_h;
            unpack_w3_g64_oct_scaled_vnni(lo16, hi8, scale_h, b0_h, b1_h);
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
  const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kU32PerBlk;
  const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kTileN;

  const uint32_t u_b0_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
  const uint32_t u_b1_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 1) * 256);
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

#pragma nounroll
  for (int kg = 0; kg < num_k_groups; ++kg) {
    const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
        slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kXmxActProps);
    const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk;

#pragma nounroll
    for (int q_sub = 0; q_sub < 2; ++q_sub) {
      const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + q_sub * 32);

      const esimd::simd<uint32_t, 16> lo_u32 =
          esimd::block_load<uint32_t, 16>(w_kg + (2 * q_sub + u_ks) * 16, kXmxWeightProps);
      const esimd::simd<uint32_t, 16> hi_u32 =
          esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kXmxWeightProps);

      if (need_a_load) {
        esimd::simd<sycl::half, 32> xr0 =
            esimd::block_load<sycl::half, 32>(x + (r0_off + k_off), kXmxActProps);
        esimd::simd<sycl::half, 32> xr1 =
            esimd::block_load<sycl::half, 32>(x + (r1_off + k_off), kXmxActProps);
        esimd::simd<sycl::half, 32> xr2 =
            esimd::block_load<sycl::half, 32>(x + (r2_off + k_off), kXmxActProps);
        esimd::simd<sycl::half, 32> xr3 =
            esimd::block_load<sycl::half, 32>(x + (r3_off + k_off), kXmxActProps);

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
        const esimd::simd<uint16_t, 16> lo16 = lo_u32 >> (hd * 16);
        const esimd::simd<uint16_t, 16> hi8 = (hi_u32 >> (((u_ks << 1) | hd) * 8)) & 0xFFu;
        esimd::simd<uint32_t, 32> b0_h, b1_h;
        unpack_w3_g64_oct_scaled_vnni(lo16, hi8, scale_h, b0_h, b1_h);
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
inline sycl::event launch_moe_w3a16_gate_up_swiglu_grouped_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                "Grouped W3A16 gate_up SPLIT_K must be 1, 4, or 8");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 threads/WG
  constexpr uint32_t kVecBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 8u * kVecBytes;  // 4 tokens * (g, u) = 512 B
  constexpr uint32_t kTileSlmBytes = static_cast<uint32_t>(SPLIT_K) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(2 * inter, hidden);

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

        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_in_g * kWgTiles + local_t;
        const bool valid_tile = (nt < num_tiles);

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

        const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * kU32PerBlk;
        const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kU32PerBlk;
        const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
        const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

        const int32_t* g_toks = group_tok_ids + static_cast<size_t>(g) * 8u;
        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * 8u;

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
              w3a16_g64_gate_up_range_ntok<1>(x, hidden, tok0, tok0, tok0, tok0, slot_qw, slot_sc,
                                              gate_w_base, up_w_base, gate_s_base, up_s_base,
                                              kg_begin, kg_end, sg1_v, su1_v);
              sg.select<kTileN, 1>(0) = sg1_v;
              su.select<kTileN, 1>(0) = su1_v;
            } else if (bn == 2) {
              esimd::simd<float, 2 * kTileN> sg2_v, su2_v;
              w3a16_g64_gate_up_range_ntok<2>(x, hidden, tok0, tok1, tok0, tok0, slot_qw, slot_sc,
                                              gate_w_base, up_w_base, gate_s_base, up_s_base,
                                              kg_begin, kg_end, sg2_v, su2_v);
              sg.select<2 * kTileN, 1>(0) = sg2_v;
              su.select<2 * kTileN, 1>(0) = su2_v;
            } else if (bn == 3) {
              esimd::simd<float, 3 * kTileN> sg3_v, su3_v;
              w3a16_g64_gate_up_range_ntok<3>(x, hidden, tok0, tok1, tok2, tok0, slot_qw, slot_sc,
                                              gate_w_base, up_w_base, gate_s_base, up_s_base,
                                              kg_begin, kg_end, sg3_v, su3_v);
              sg.select<3 * kTileN, 1>(0) = sg3_v;
              su.select<3 * kTileN, 1>(0) = su3_v;
            } else {
              w3a16_g64_gate_up_range_ntok<4>(x, hidden, tok0, tok1, tok2, tok3, slot_qw, slot_sc,
                                              gate_w_base, up_w_base, gate_s_base, up_s_base,
                                              kg_begin, kg_end, sg, su);
            }
          }

          auto store_swiglu = [&](int r, esimd::simd<float, kTileN> g_sum,
                                  esimd::simd<float, kTileN> u_sum,
                                  int base_i) SYCL_ESIMD_FUNCTION {
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_w3_softcap16(g_sum, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_w3_softcap16(u_sum, up_cap);
            }
            const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
            const int32_t pair_id = g_pairs[base_i + r];
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(pair_id) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum));
          };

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

template <int SPLIT_K>
inline void launch_moe_w3a16_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int hidden, int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 5,
                "Grouped W3A16 down Stage 1 SPLIT_K must be 1, 2, 4, or 5");
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16 (SK=1,2,4) or 20 (SK=5)
  constexpr uint32_t kVecBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 4u * kVecBytes;  // 256 B
  constexpr uint32_t kTileSlmBytes = static_cast<uint32_t>(SPLIT_K) * kThreadSlmBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;  // 4 KB

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(hidden, inter);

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

        constexpr auto kPairStoreProps = xedeek::esimd_lsc::kStoreWb32;

        const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
        const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
        const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * kU32PerBlk;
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
              w3a16_g64_down_range_ntok<1>(x_mid, inter, pid0, pid0, pid0, pid0, slot_qw, slot_sc,
                                           tile_w_base, tile_s_base, kg_begin, kg_end, sp1_v);
              sp.select<kTileN, 1>(0) = sp1_v;
            } else if (bn == 2) {
              esimd::simd<float, 2 * kTileN> sp2_v;
              w3a16_g64_down_range_ntok<2>(x_mid, inter, pid0, pid1, pid0, pid0, slot_qw, slot_sc,
                                           tile_w_base, tile_s_base, kg_begin, kg_end, sp2_v);
              sp.select<2 * kTileN, 1>(0) = sp2_v;
            } else if (bn == 3) {
              esimd::simd<float, 3 * kTileN> sp3_v;
              w3a16_g64_down_range_ntok<3>(x_mid, inter, pid0, pid1, pid2, pid0, slot_qw, slot_sc,
                                           tile_w_base, tile_s_base, kg_begin, kg_end, sp3_v);
              sp.select<3 * kTileN, 1>(0) = sp3_v;
            } else {
              w3a16_g64_down_range_ntok<4>(x_mid, inter, pid0, pid1, pid2, pid3, slot_qw, slot_sc,
                                           tile_w_base, tile_s_base, kg_begin, kg_end, sp);
            }
          }

          if constexpr (SPLIT_K == 1) {
            if (valid_tile) {
              esimd::block_store<sycl::half, kTileN>(
                  pair_out_half + static_cast<size_t>(pid0) * hidden + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(0) * g_wts[base + 0]),
                  kPairStoreProps);
              if (bn > 1) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid1) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(16) * g_wts[base + 1]),
                    kPairStoreProps);
              }
              if (bn > 2) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid2) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(32) * g_wts[base + 2]),
                    kPairStoreProps);
              }
              if (bn > 3) {
                esimd::block_store<sycl::half, kTileN>(
                    pair_out_half + static_cast<size_t>(pid3) * hidden + nt * kTileN,
                    esimd::simd<sycl::half, kTileN>(sp.select<kTileN, 1>(48) * g_wts[base + 3]),
                    kPairStoreProps);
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
                    esimd::simd<sycl::half, kTileN>(sum * g_wts[base + r]), kPairStoreProps);
              }
            }

            if (base + 4 < cnt) {
              esimd::barrier();
            }
          }
        }
      });
}

// Pure Cooperative SLM XMX DPAS W3A16_G64 Gate+Up+SwiGLU for Prefill (BM=64,
// kWgTiles=2, 16 threads/WG, 8 KB SLM, 0 B GRF spill). Supports arbitrary
// group_stride >= 8 and auto-coalesces up to k_merge groups sharing the same slot.
template <bool SOFTCAP>
inline sycl::event launch_moe_w3a16_gate_up_swiglu_xmx_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W3A16G64Spec::kTileN;      // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;  // 64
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
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(2 * inter, hidden);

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

        run_w3_gate_up_xmx_bundle<SOFTCAP>(
            x, experts_qw + static_cast<size_t>(slot) * expert_qw_stride,
            experts_sc + static_cast<size_t>(slot) * expert_sc_stride, group_tok_ids,
            group_pair_ids, out_mid, bundle_g, bundle_pref, n_grp, total_toks, base_in_g,
            group_stride, lid, wg_in_b, num_tiles, num_k_groups, inter, hidden, gate_cap, up_cap);
      });
}

// Cooperative A_slm + In-Register B XMX DPAS W3A16_G64 Down-Projection Stage 1
// (BM=32, BN=256 [kWgTiles=16], BK=32, 16 threads/WG [1 in M x 16 in N],
// 2 KB A_slm -> 80 WGs/8-experts = 1 single wave, 0 B spill).
inline void launch_moe_w3a16_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = W3A16G64Spec::kTileN;                   // 16
  constexpr int kGroup = W3A16G64Spec::kGroupSize;               // 64
  constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;  // 96
  constexpr int kWgTiles = 16;                                   // BN = 256
  constexpr int kLocal = 16;                                     // 1 in M x 16 in N
  constexpr uint32_t kSlmBytes = 2048u;                          // 2 KB A_slm (32 rows x 32 halfs)

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_bundle = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 32) ? ((group_stride + 31) / 32) : 1;
  const int k_merge = (group_stride > 16) ? 1 : (group_stride > 8) ? 2 : 4;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16G64Spec::qweights_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16G64Spec::scales_f16_count(hidden, inter);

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

        constexpr auto kXmxWeightProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kXmxActProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kPairStoreProps = xedeek::esimd_lsc::kStoreWb32;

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
        const size_t u_w_base = static_cast<size_t>(safe_nt) * num_k_groups * kU32PerBlk;
        const size_t u_s_base = static_cast<size_t>(safe_nt) * num_k_groups * kTileN;

        esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f;
        esimd::simd<float, 64> c1_0 = 0.0f, c1_1 = 0.0f;
        esimd::simd<float, 64> c2_0 = 0.0f, c2_1 = 0.0f;
        esimd::simd<float, 64> c3_0 = 0.0f, c3_1 = 0.0f;

#pragma nounroll
        for (int kg = 0; kg < num_k_groups; ++kg) {
          const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
              slot_sc + u_s_base + static_cast<size_t>(kg) * kTileN, kXmxActProps);
          const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk;

#pragma nounroll
          for (int q_sub = 0; q_sub < 2; ++q_sub) {
            const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + q_sub * 32);

            if (need_a_load) {
              esimd::simd<sycl::half, 32> xr0 =
                  esimd::block_load<sycl::half, 32>(x_mid + (r0_off + k_off), kXmxActProps);
              esimd::simd<sycl::half, 32> xr1 =
                  esimd::block_load<sycl::half, 32>(x_mid + (r1_off + k_off), kXmxActProps);
              esimd::simd<sycl::half, 32> a_ks0, a_ks1;
              a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
              a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
              a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
              a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
              esimd::slm_block_store<sycl::half, 32>(a_slm_rel, a_ks0);
              esimd::slm_block_store<sycl::half, 32>(1024u + a_slm_rel, a_ks1);
            }
            const esimd::simd<uint32_t, 16> hi_u32 =
                esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kXmxWeightProps);
            esimd::barrier();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              const esimd::simd<uint32_t, 16> lo_u32 =
                  esimd::block_load<uint32_t, 16>(w_kg + (2 * q_sub + ks) * 16, kXmxWeightProps);
              esimd::simd<uint32_t, 64> b0_u32, b1_u32;
#pragma unroll
              for (int hd = 0; hd < 2; ++hd) {
                const esimd::simd<uint16_t, 16> lo16 = lo_u32 >> (hd * 16);
                const esimd::simd<uint16_t, 16> hi8 = (hi_u32 >> (((ks << 1) | hd) * 8)) & 0xFFu;
                esimd::simd<uint32_t, 32> b0_h, b1_h;
                unpack_w3_g64_oct_scaled_vnni(lo16, hi8, scale_h, b0_h, b1_h);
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
                  esimd::simd<sycl::half, kTileN>(sum * wt), kPairStoreProps);
            }
          };
          store_down_block(0, c0_0, c0_1);
          store_down_block(8, c1_0, c1_1);
          store_down_block(16, c2_0, c2_1);
          store_down_block(24, c3_0, c3_1);
        }
      });
}

inline sycl::event launch_moe_w3a16_down_reduce_stage2(sycl::queue& q,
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

          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
          constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;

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
                  pair_out_half + static_cast<size_t>(pid) * hidden + col, kLoadProps));
            }
          }
          if (residual_add != nullptr) {
            sum += esimd::simd<float, kRedVec>(esimd::block_load<sycl::half, kRedVec>(
                residual_add + static_cast<size_t>(tok) * hidden + col, kLoadProps));
          }
          esimd::block_store<sycl::half, kRedVec>(y + static_cast<size_t>(tok) * hidden + col,
                                                  esimd::simd<sycl::half, kRedVec>(sum),
                                                  kStoreProps);
        });
  }

  constexpr int kTileN = W3A16G64Spec::kTileN;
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

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;

        esimd::simd<float, kTileN> sum = 0.0f;
        const int h_cnt = tok_hot_cnt[tok];
        const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(tok) * top_k;
        for (int j = 0; j < h_cnt; ++j) {
          const int32_t pid = t_pairs[j];
          sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              pair_out_half + static_cast<size_t>(pid) * hidden + nt * kTileN, kLoadProps));
        }
        if (residual_add != nullptr) {
          sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              residual_add + static_cast<size_t>(tok) * hidden + nt * kTileN, kLoadProps));
        }
        esimd::block_store<sycl::half, kTileN>(y + static_cast<size_t>(tok) * hidden + nt * kTileN,
                                               esimd::simd<sycl::half, kTileN>(sum));
      });
}

}  // namespace

sycl::event launch_moe_w3a16_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw,
                                            const sycl::half* experts_sc,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int num_kg = hidden / W3A16G64Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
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
        return launch_moe_w3a16_gate_up_swiglu_impl<1, true>(q, x, experts_qw, experts_sc,
                                                             active_expert_ids, out_mid, num_active,
                                                             inter, hidden, gate_cap, up_cap);
      case 4:
        return launch_moe_w3a16_gate_up_swiglu_impl<4, true>(q, x, experts_qw, experts_sc,
                                                             active_expert_ids, out_mid, num_active,
                                                             inter, hidden, gate_cap, up_cap);
      default:
        return launch_moe_w3a16_gate_up_swiglu_impl<8, true>(q, x, experts_qw, experts_sc,
                                                             active_expert_ids, out_mid, num_active,
                                                             inter, hidden, gate_cap, up_cap);
    }
  }
  switch (sk) {
    case 1:
      return launch_moe_w3a16_gate_up_swiglu_impl<1, false>(q, x, experts_qw, experts_sc,
                                                            active_expert_ids, out_mid, num_active,
                                                            inter, hidden, gate_cap, up_cap);
    case 4:
      return launch_moe_w3a16_gate_up_swiglu_impl<4, false>(q, x, experts_qw, experts_sc,
                                                            active_expert_ids, out_mid, num_active,
                                                            inter, hidden, gate_cap, up_cap);
    default:
      return launch_moe_w3a16_gate_up_swiglu_impl<8, false>(q, x, experts_qw, experts_sc,
                                                            active_expert_ids, out_mid, num_active,
                                                            inter, hidden, gate_cap, up_cap);
  }
}

sycl::event launch_moe_w3a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  const int num_kg = inter / W3A16G64Spec::kGroupSize;
  int sk = split_k;
  if (sk <= 0) {
    sk = ((num_kg % 2) == 0) ? 2 : 1;
  }
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kg < sk) sk /= 2;

  switch (sk) {
    case 1:
      return launch_moe_w3a16_down_accum_impl<1>(q, x_mid, experts_qw, experts_sc,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
    case 2:
      return launch_moe_w3a16_down_accum_impl<2>(q, x_mid, experts_qw, experts_sc,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
    default:
      return launch_moe_w3a16_down_accum_impl<4>(q, x_mid, experts_qw, experts_sc,
                                                 active_expert_ids, active_expert_weights, y,
                                                 num_active, hidden, inter, residual_add);
  }
}

sycl::event launch_moe_w3a16_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  if (num_groups <= 0) {
    return sycl::event{};
  }
  const bool use_softcap = (gate_cap > 0.0f || up_cap > 0.0f);
  // DeviceHotBatchMeta (M <= 8 Verify) caps num_groups <= 128; any call with
  // num_groups > 128 is guaranteed Prefill -> dispatch directly to pure XMX!
  if (num_groups > 128) {
    if (use_softcap) {
      return launch_moe_w3a16_gate_up_swiglu_xmx_impl<true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
    }
    return launch_moe_w3a16_gate_up_swiglu_xmx_impl<false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
  }

  const int num_kg = hidden / W3A16G64Spec::kGroupSize;
  const int sk = ((num_kg % 8) == 0) ? 8 : (((num_kg % 4) == 0) ? 4 : 1);
  if (use_softcap) {
    if (sk == 8) {
      return launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    }
    if (sk == 4) {
      return launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, true>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    }
    return launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, true>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  if (sk == 8) {
    return launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  if (sk == 4) {
    return launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, false>(
        q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        out_mid, num_groups, inter, hidden, gate_cap, up_cap);
  }
  return launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, false>(
      q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
      out_mid, num_groups, inter, hidden, gate_cap, up_cap);
}

// ---------------------------------------------------------------------------
// 4. Grouped Multi-Token W3A16_G64 Down-Projection + Deterministic Reduction
// ---------------------------------------------------------------------------
sycl::event launch_moe_w3a16_down_grouped_accum(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, float* pair_out_scratch, sycl::half* y, int m, int top_k,
    int num_groups, int hidden, int inter, const sycl::half* residual_add) {
  auto* pair_out_half = reinterpret_cast<sycl::half*>(pair_out_scratch);

  if (num_groups > 0) {
    if (m > 8) {
      launch_moe_w3a16_down_grouped_xmx_stage1(q, x_mid, experts_qw, experts_sc, group_slots,
                                               group_tok_cnt, group_pair_ids, group_tok_wts,
                                               pair_out_half, num_groups, 8, hidden, inter);
    } else {
      const int num_kg = inter / W3A16G64Spec::kGroupSize;
      if ((num_kg % 4) == 0 && num_kg >= 8) {
        launch_moe_w3a16_down_grouped_stage1<4>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      } else if (num_kg >= 4) {
        launch_moe_w3a16_down_grouped_stage1<2>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      } else {
        launch_moe_w3a16_down_grouped_stage1<1>(q, x_mid, experts_qw, experts_sc, group_slots,
                                                group_tok_cnt, group_pair_ids, group_tok_wts,
                                                pair_out_half, num_groups, hidden, inter);
      }
    }
  }

  return launch_moe_w3a16_down_reduce_stage2(q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, y, m,
                                             top_k, hidden, residual_add);
}

}  // namespace xedeek::kernels
