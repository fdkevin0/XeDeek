#pragma once

#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels::detail {

namespace esimd = sycl::ext::intel::esimd;

ESIMD_INLINE void quantize_store_kv_q4_head128(esimd::simd<float, 64> r0, esimd::simd<float, 64> r1,
                                               int8_t* pages, sycl::half* scales,
                                               size_t tok_slot_off) {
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

  esimd::block_store<sycl::half, 8>(scales + tok_slot_off * 8u, sz_h, esimd_lsc::kStoreStream16);
  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(pages + tok_slot_off * 64u),
                                   packed.bit_cast_view<uint32_t>(), esimd_lsc::kStoreStream64);
}

}  // namespace xedeek::kernels::detail
