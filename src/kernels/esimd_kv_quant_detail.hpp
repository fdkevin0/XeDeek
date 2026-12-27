#pragma once

#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels::detail {

namespace esimd = sycl::ext::intel::esimd;

ESIMD_INLINE void quantize_store_kv_q4_block128(esimd::simd<float, 64> r0,
                                                esimd::simd<float, 64> r1, int8_t* data_dst,
                                                sycl::half* scale_dst) {
  esimd::simd<sycl::half, 8> sz_h;
  esimd::simd<uint8_t, 32> u[4];

  auto quant_grp = [&](int g, const esimd::simd<float, 32>& v) {
    const float mn = esimd::hmin<float>(v);
    const float mx = esimd::hmax<float>(v);
    const sycl::half z_h = sycl::half(mn);
    const float z_f = static_cast<float>(z_h);
    const float range = mx - z_f;
    const sycl::half s_h = sycl::half((range > 0.0f) ? (range * (1.0f / 15.0f)) : 0.0f);
    const float s_f = static_cast<float>(s_h);
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
    sz_h[g] = s_h;
    sz_h[4 + g] = z_h;
    esimd::simd<int32_t, 32> qi = esimd::rnde<int32_t>((v - z_f) * inv_s);
    qi = esimd::max(esimd::min(qi, 15), 0);
    u[g] = esimd::simd<uint8_t, 32>(qi);
  };

  quant_grp(0, r0.select<32, 1>(0));
  quant_grp(1, r0.select<32, 1>(32));
  quant_grp(2, r1.select<32, 1>(0));
  quant_grp(3, r1.select<32, 1>(32));

  esimd::simd<uint8_t, 64> packed;
  packed.select<32, 1>(0) = u[0] | (u[2] << uint8_t(4));
  packed.select<32, 1>(32) = u[1] | (u[3] << uint8_t(4));

  esimd::block_store<sycl::half, 8>(scale_dst, sz_h, esimd_lsc::kStoreStream16);
  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(data_dst),
                                   packed.bit_cast_view<uint32_t>(), esimd_lsc::kStoreStream64);
}

ESIMD_INLINE void quantize_store_kv_q4_head128(esimd::simd<float, 64> r0, esimd::simd<float, 64> r1,
                                               int8_t* pages, sycl::half* scales,
                                               size_t tok_slot_off) {
  quantize_store_kv_q4_block128(r0, r1, pages + tok_slot_off * 64u, scales + tok_slot_off * 8u);
}

// head_dim=256 Q4_G32: two contiguous 128-dim Q4_G32 blocks (128B data + 16 FP16 scale/zeros).
ESIMD_INLINE void quantize_store_kv_q4_head256(const esimd::simd<float, 64>& r0,
                                               const esimd::simd<float, 64>& r1,
                                               const esimd::simd<float, 64>& r2,
                                               const esimd::simd<float, 64>& r3, int8_t* pages,
                                               sycl::half* scales, size_t tok_slot_off) {
  int8_t* data_base = pages + tok_slot_off * 128u;
  sycl::half* scale_base = scales + tok_slot_off * 16u;
  quantize_store_kv_q4_block128(r0, r1, data_base + 0u, scale_base + 0u);
  quantize_store_kv_q4_block128(r2, r3, data_base + 64u, scale_base + 8u);
}

template <bool kApplyScale>
ESIMD_INLINE esimd::simd<sycl::half, 128> dequant_kv_q4_block128(esimd::simd<uint8_t, 64> bytes,
                                                                 esimd::simd<float, 8> sz,
                                                                 float scale) {
  esimd::simd<uint8_t, 64> lo = bytes & uint8_t(0x0F);
  esimd::simd<uint8_t, 64> hi = bytes >> uint8_t(4);
  esimd::simd<sycl::half, 128> out;
  auto deq32 = [&](const esimd::simd<uint8_t, 32>& qv, int g) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, 32> f =
        esimd::simd<float, 32>(qv) * static_cast<float>(sz[g]) + static_cast<float>(sz[g + 4]);
    if constexpr (kApplyScale) f *= scale;
    return esimd::simd<sycl::half, 32>(f);
  };
  out.select<32, 1>(0) = deq32(lo.select<32, 1>(0), 0);
  out.select<32, 1>(32) = deq32(lo.select<32, 1>(32), 1);
  out.select<32, 1>(64) = deq32(hi.select<32, 1>(0), 2);
  out.select<32, 1>(96) = deq32(hi.select<32, 1>(32), 3);
  return out;
}

}  // namespace xedeek::kernels::detail
