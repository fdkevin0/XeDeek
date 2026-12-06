#include "kernels/esimd_nvfp4.hpp"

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

inline constexpr auto kNvWeightProps = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kNvWeightUncachedProps = xedeek::esimd_lsc::kLoadUncached64;
inline constexpr auto kNvScale64Props = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kNvActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kNvStoreProps = xedeek::esimd_lsc::kStoreWb32;

// Bit-exact branchless OCP FP8_E4M3FN -> IEEE-754 binary16 decoder.
// Zero subnormals emitted on either branch (FTZ-safe on Alchemist/Battlemage).
SYCL_ESIMD_FUNCTION inline esimd::simd<sycl::half, 16> decode_fp8_e4m3_to_f16(
    esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint16_t, 16> u = raw;
  esimd::simd<uint16_t, 16> sign = (u & uint16_t(0x0080u)) << 8;
  esimd::simd<uint16_t, 16> mag = u & uint16_t(0x007Fu);
  esimd::simd<uint16_t, 16> norm_bits = sign | ((mag << 7) + uint16_t(0x2000u));
  esimd::simd<sycl::half, 16> res = norm_bits.bit_cast_view<sycl::half>();
  // Subnormal & zero (exp == 0, mag < 8): (-1)^sign * mag * 2^-9 (normal in FP16).
  esimd::simd<sycl::half, 16> sub_f = esimd::simd<sycl::half, 16>(mag) * sycl::half(1.0f / 512.0f);
  esimd::simd<uint16_t, 16> sub_u = sub_f.bit_cast_view<uint16_t>() | sign;
  res.merge(sub_u.bit_cast_view<sycl::half>(), mag < uint16_t(8u));
  return res;
}

// Bit-exact branchless E2M1 nibble (low 4 bits of uint16_t) -> FP16 (SIMD32).
// Single flag predicate (m < 2), zero subnormals, 0-ULP exact across all 16 E2M1 values.
SYCL_ESIMD_FUNCTION inline esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(
    esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

// Overflow-safe vectorized softcap: cap * tanh(v / cap).
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_nvfp4_softcap16(esimd::simd<float, 16> v,
                                                                        float cap) {
  const esimd::simd<float, 16> z = v * (1.0f / cap);
  const esimd::simd<float, 16> az = esimd::abs(z);
  const esimd::simd<float, 16> e = esimd::exp(-2.0f * az);
  esimd::simd<float, 16> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, z < 0.0f);
  return t * cap;
}

// Dot product for one NVFP4_G16 group (16 K-elements x 16 N-rows) scaled by FP8 block scale.
// Fully unrolled with compile-time constant GRF indices and 1-predicate SIMD32 INT16 E2M1 decode.
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> nvfp4_g16_dot16(
    esimd::simd<uint32_t, 16> w_sub0, esimd::simd<uint32_t, 16> w_sub1,
    const esimd::simd<float, 16>& xf, const esimd::simd<float, 16>& sf) {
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
  return (acc0 + acc1) * sf;
}

// Full K_BLOCK=64 (4 NVFP4 groups) dot product for 16 N-rows (pre-global_scale).
template <bool UNCACHED_W = false>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> nvfp4_kblk64_dot16(
    const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
  esimd::simd<uint8_t, 64> sc64 = esimd::block_load<uint8_t, 64>(s_ptr, kNvScale64Props);

  esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    esimd::simd<uint32_t, 64> w64;
    if constexpr (UNCACHED_W) {
      w64 = esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kNvWeightUncachedProps);
    } else {
      w64 = esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kNvWeightProps);
    }
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = hb * 2 + gi;
      const esimd::simd<float, 16> sf =
          esimd::simd<float, 16>(decode_fp8_e4m3_to_f16(sc64.select<16, 1>(g * 16)));
      const esimd::simd<float, 16> xf = esimd::simd<float, 16>(x_h.select<16, 1>(g * 16));
      sum += nvfp4_g16_dot16(w64.select<16, 1>(gi * 32), w64.select<16, 1>(gi * 32 + 16), xf, sf);
    }
  }
  return sum;
}

// Unpack one NVFP4_G16 group (32 u32 = 16 K x 16 N) multiplied by FP16 block scale_h
// (0-ULP exact in FP16 for every finite E2M1 x FP8_E4M3FN pair) into XMX DPAS VNNI-2
// B0 (N 0..7) and B1 (N 8..15).
SYCL_ESIMD_FUNCTION inline void unpack_nvfp4_g16_scaled_to_vnni(
    esimd::simd<uint32_t, 32> w32, const esimd::simd<sycl::half, 16>& scale_h,
    esimd::simd<sycl::half, 128>& B0, esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<sycl::half, 32> scale_pair;
  scale_pair.select<16, 2>(0) = scale_h;
  scale_pair.select<16, 2>(1) = scale_h;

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
        esimd::simd<sycl::half, 32> pair0 = decode_e2m1_nib32_to_f16(nib0) * scale_pair;
        auto p0_u32 = pair0.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d0 * 8) = p0_u32.select<8, 1>(8);
      }
      {
        esimd::simd<uint16_t, 16> src_hi = src >> 8;
        esimd::simd<uint16_t, 32> nib1;
        nib1.select<16, 2>(0) = src_hi;
        nib1.select<16, 2>(1) = src_hi >> 4;
        esimd::simd<sycl::half, 32> pair1 = decode_e2m1_nib32_to_f16(nib1) * scale_pair;
        auto p1_u32 = pair1.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(0);
        B1_u32.select<8, 1>(d1 * 8) = p1_u32.select<8, 1>(8);
      }
    }
  }

  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Dense NVFP4_G16 SLM Split-K GEMV (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_nvfp4_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const uint8_t* scales,
                                         float global_scale, sycl::half* y, int n, int k,
                                         const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16,
                "NVFP4 GEMV SPLIT_K must be power of two in [1, 16]");
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * kTileN * sizeof(float)) : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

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

        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> total_acc = 0.0f;

        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;

          for (int kb = kb_begin; kb < kb_end; ++kb) {
            esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                x + static_cast<size_t>(kb) * kBlock, kNvActProps);
            total_acc += nvfp4_kblk64_dot16<false>(
                qweight + tile_w_base + static_cast<size_t>(kb) * 128u,
                scales + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
            esimd::simd<float, kTileN> sum = total_acc * global_scale;
            if (residual_add != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kNvActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                y + nt * kTileN, esimd::simd<sycl::half, kTileN>(sum), kNvStoreProps);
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
            sum *= global_scale;
            if (residual_add != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kNvActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                y + nt * kTileN, esimd::simd<sycl::half, kTileN>(sum), kNvStoreProps);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 2. Dense NVFP4_G16 SLM Split-K XMX DPAS Verify/Batch GEMM (M in 2..8)
// ---------------------------------------------------------------------------
template <int MB, int SPLIT_K>
inline sycl::event launch_nvfp4_dpas_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const uint8_t* scales,
                                                float global_scale, sycl::half* y, int n, int k,
                                                const sycl::half* residual_add) {
  static_assert(MB >= 2 && MB <= 8, "MB must be in 2..8");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "NVFP4 verify SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;  // 16
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(MB) * kRowBytes;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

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

        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, MB * 8> C0 = 0.0f;
        esimd::simd<float, MB * 8> C1 = 0.0f;

        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;

          for (int kb = kb_begin; kb < kb_end; ++kb) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              const esimd::simd<uint32_t, 32> w32 =
                  esimd::block_load<uint32_t, 32>(w_kb + g * 32, kNvWeightProps);
              const esimd::simd<sycl::half, 16> scale_h = decode_fp8_e4m3_to_f16(
                  esimd::block_load<uint8_t, 16>(s_kb + g * 16, kNvActProps));
              esimd::simd<sycl::half, 128> B0, B1;
              unpack_nvfp4_g16_scaled_to_vnni(w32, scale_h, B0, B1);

              esimd::simd<sycl::half, MB * 16> A;
              const size_t k_off = static_cast<size_t>(kb) * kBlock + static_cast<size_t>(g) * 16u;
#pragma unroll
              for (int r = 0; r < MB; ++r) {
                A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(r) * k + k_off, kNvActProps);
              }
              C0 = xmx::dpas<8, MB, float>(C0, B0, A);
              C1 = xmx::dpas<8, MB, float>(C1, B1, A);
            }
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (nt < num_n_tiles) {
#pragma unroll
            for (int r = 0; r < MB; ++r) {
              esimd::simd<float, kTileN> sum;
              sum.select<8, 1>(0) = C0.template select<8, 1>(r * 8);
              sum.select<8, 1>(8) = C1.template select<8, 1>(r * 8);
              sum *= global_scale;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                    residual_add + static_cast<size_t>(r) * n + nt * kTileN, kNvActProps));
              }
              esimd::block_store<sycl::half, kTileN>(y + static_cast<size_t>(r) * n + nt * kTileN,
                                                     esimd::simd<sycl::half, kTileN>(sum),
                                                     kNvStoreProps);
            }
          }
        } else {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < MB; ++r) {
            esimd::simd<float, kTileN> row_v;
            row_v.select<8, 1>(0) = C0.template select<8, 1>(r * 8);
            row_v.select<8, 1>(8) = C1.template select<8, 1>(r * 8);
            esimd::slm_block_store<float, kTileN>(my_off + static_cast<uint32_t>(r) * kRowBytes,
                                                  row_v);
          }
          esimd::barrier();

          if (s == 0 && nt < num_n_tiles) {
            const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
#pragma unroll
            for (int r = 0; r < MB; ++r) {
              esimd::simd<float, kTileN> sum;
              sum.select<8, 1>(0) = C0.template select<8, 1>(r * 8);
              sum.select<8, 1>(8) = C1.template select<8, 1>(r * 8);
#pragma unroll
              for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
                sum += esimd::slm_block_load<float, kTileN>(
                    base_off + static_cast<uint32_t>(k_s) * kThreadSlmBytes +
                    static_cast<uint32_t>(r) * kRowBytes);
              }
              sum *= global_scale;
              if (residual_add != nullptr) {
                sum += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                    residual_add + static_cast<size_t>(r) * n + nt * kTileN, kNvActProps));
              }
              esimd::block_store<sycl::half, kTileN>(y + static_cast<size_t>(r) * n + nt * kTileN,
                                                     esimd::simd<sycl::half, kTileN>(sum),
                                                     kNvStoreProps);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 3. Dense NVFP4_G16 Prefill XMX DPAS GEMM (arbitrary M >= 1, 8-row tiles)
// ---------------------------------------------------------------------------
inline sycl::event launch_nvfp4_dpas_prefill(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const uint8_t* scales,
                                             float global_scale, sycl::half* y, int m, int n, int k,
                                             const sycl::half* residual_add) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kLocalN = 16;

  const int num_n_tiles = n / kTileN;
  const int num_k_blocks = k / kBlock;
  const int m_blocks = (m + 7) / 8;
  const int n_wgs = (num_n_tiles + kLocalN - 1) / kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m_blocks), static_cast<size_t>(n_wgs) * kLocalN),
          sycl::range<2>(1, kLocalN)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        // 1024 B SLM for cooperative A[8, 64] FP16 sharing across all 16 N-tiles in the WG.
        esimd::slm_init<1024u>();

        const int mb = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
        const int m_base = mb * 8;
        const bool valid_nt = (nt < num_n_tiles);

        // Each of the 16 threads loads 32 halfs (64B) of A[8, 64]: row = lid/2, col = (lid%2)*32.
        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int a_row_clamped = ((m_base + a_row_rel) < m) ? (m_base + a_row_rel) : (m - 1);

        esimd::simd<float, 64> C0 = 0.0f;
        esimd::simd<float, 64> C1 = 0.0f;

        const size_t tile_w_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 128u;
        const size_t tile_s_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 64u;

#pragma nounroll
        for (int kb = 0; kb < num_k_blocks; ++kb) {
          // Cooperative A[8, 64] load -> SLM stored in group-major layout [4 groups][8 rows][16].
          const size_t a_src =
              static_cast<size_t>(a_row_clamped) * k + static_cast<size_t>(kb) * kBlock + a_col_off;
          esimd::simd<sycl::half, 32> a32 =
              esimd::block_load<sycl::half, 32>(x + a_src, kNvActProps);
          const int g_base = (lid & 1) * 2;
          esimd::slm_block_store<sycl::half, 16>(
              static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
          esimd::slm_block_store<sycl::half, 16>(
              static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
          esimd::barrier();

          if (valid_nt) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              const esimd::simd<uint32_t, 32> w32 =
                  esimd::block_load<uint32_t, 32>(w_kb + g * 32, kNvWeightProps);
              const esimd::simd<sycl::half, 16> scale_h = decode_fp8_e4m3_to_f16(
                  esimd::block_load<uint8_t, 16>(s_kb + g * 16, kNvActProps));
              esimd::simd<sycl::half, 128> B0, B1;
              unpack_nvfp4_g16_scaled_to_vnni(w32, scale_h, B0, B1);
              const esimd::simd<sycl::half, 128> A =
                  esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(g) * 256u);
              C0 = xmx::dpas<8, 8, float>(C0, B0, A);
              C1 = xmx::dpas<8, 8, float>(C1, B1, A);
            }
          }
          esimd::barrier();
        }

        if (valid_nt) {
          const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
          for (int r = 0; r < valid_m; ++r) {
            esimd::simd<float, kTileN> sum;
            sum.select<8, 1>(0) = C0.select<8, 1>(r * 8);
            sum.select<8, 1>(8) = C1.select<8, 1>(r * 8);
            sum *= global_scale;
            const size_t out_off = static_cast<size_t>(m_base + r) * n + nt * kTileN;
            if (residual_add != nullptr) {
              sum += esimd::simd<float, kTileN>(
                  esimd::block_load<sycl::half, kTileN>(residual_add + out_off, kNvActProps));
            }
            esimd::block_store<sycl::half, kTileN>(
                y + out_off, esimd::simd<sycl::half, kTileN>(sum), kNvStoreProps);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 4. MoE NVFP4_G16 Active-Expert Fused Gate + Up + (Softcapped) SwiGLU (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                "MoE NVFP4 gate_up SPLIT_K must be 1, 4, or 8");
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(2 * inter, hidden);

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

        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> gate_acc = 0.0f;
        esimd::simd<float, kTileN> up_acc = 0.0f;

        if (slot >= 0 && kb_begin < kb_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_blocks * 128u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 128u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_blocks * 64u;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 64u;

          for (int kb = kb_begin; kb < kb_end; ++kb) {
            esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                x + static_cast<size_t>(kb) * kBlock, kNvActProps);
            gate_acc += nvfp4_kblk64_dot16<true>(
                slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u,
                slot_sc + gate_s_base + static_cast<size_t>(kb) * 64u, x_h);
            up_acc +=
                nvfp4_kblk64_dot16<true>(slot_qw + up_w_base + static_cast<size_t>(kb) * 128u,
                                         slot_sc + up_s_base + static_cast<size_t>(kb) * 64u, x_h);
          }
        }

        if constexpr (SPLIT_K == 1) {
          if (valid_tile && slot >= 0) {
            const float g_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
            const float u_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
            const esimd::simd<float, kTileN> g_raw = gate_acc * g_s2;
            esimd::simd<float, kTileN> g_sum = g_raw;
            esimd::simd<float, kTileN> u_sum = up_acc * u_s2;
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_nvfp4_softcap16(g_raw, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_nvfp4_softcap16(u_sum, up_cap);
            }
            const esimd::simd<float, kTileN> g_clamped =
                esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
            const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_clamped));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kNvStoreProps);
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
            const float g_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
            const float u_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
            g_sum *= g_s2;
            u_sum *= u_s2;
            const esimd::simd<float, kTileN> g_raw = g_sum;
            if constexpr (SOFTCAP) {
              if (gate_cap > 0.0f) g_sum = esimd_nvfp4_softcap16(g_raw, gate_cap);
              if (up_cap > 0.0f) u_sum = esimd_nvfp4_softcap16(u_sum, up_cap);
            }
            const esimd::simd<float, kTileN> g_clamped =
                esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
            const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_clamped));
            esimd::block_store<sycl::half, kTileN>(
                out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
                esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kNvStoreProps);
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 5. MoE NVFP4_G16 Active-Expert Down-Projection + Weighted SLM Reduce (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE NVFP4 down SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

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
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;

          for (int a = e_lane; a < num_active; a += kExpertThreads) {
            const int32_t slot = active_expert_ids[a];
            if (slot < 0) continue;
            const float eff_wt =
                active_expert_weights[a] * experts_global_scales[static_cast<size_t>(slot)];
            const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

            esimd::simd<float, kTileN> e_acc = 0.0f;
            for (int kb = kb_begin; kb < kb_end; ++kb) {
              esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                  xm_a + static_cast<size_t>(kb) * kBlock, kNvActProps);
              e_acc += nvfp4_kblk64_dot16<true>(
                  slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
                  slot_sc + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
            }
            accum += e_acc * eff_wt;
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
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kNvActProps));
          }
          esimd::block_store<sycl::half, kTileN>(
              y + nt * kTileN, esimd::simd<sycl::half, kTileN>(sum), kNvStoreProps);
        }
      });
}

// ---------------------------------------------------------------------------
// 5b. MoE NVFP4_G16 Active-Expert Down-Projection + Fused 4-Tap SConv + Residual (M = 1)
// ---------------------------------------------------------------------------
template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_sconv_res_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE NVFP4 down sconv SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));
  constexpr float kInvSqrt5 = 0.4472135954999579f;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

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
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;

          for (int a = e_lane; a < num_active; a += kExpertThreads) {
            const int32_t slot = active_expert_ids[a];
            if (slot < 0) continue;
            const float eff_wt =
                active_expert_weights[a] * experts_global_scales[static_cast<size_t>(slot)];
            const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
            const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
            const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;

            esimd::simd<float, kTileN> e_acc = 0.0f;
            for (int kb = kb_begin; kb < kb_end; ++kb) {
              esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(
                  xm_a + static_cast<size_t>(kb) * kBlock, kNvActProps);
              e_acc += nvfp4_kblk64_dot16<true>(
                  slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
                  slot_sc + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
            }
            accum += e_acc * eff_wt;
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
                             ring + static_cast<size_t>(s1) * hidden + c, kNvActProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h2 =
              (p >= 2) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s2) * hidden + c, kNvActProps))
                       : esimd::simd<float, kTileN>(0.0f);
          const esimd::simd<float, kTileN> h3 =
              (p >= 3) ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                             ring + static_cast<size_t>(s3) * hidden + c, kNvActProps))
                       : esimd::simd<float, kTileN>(0.0f);
          esimd::block_store<sycl::half, kTileN>(ring + static_cast<size_t>(s0) * hidden + c, cur_h,
                                                 kNvStoreProps);

          const esimd::simd<float, kTileN> w0 =
              esimd::block_load<float, kTileN>(w_static + c, kNvActProps);
          const esimd::simd<float, kTileN> w1 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(hidden) + c, kNvActProps);
          const esimd::simd<float, kTileN> w2 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(2 * hidden) + c, kNvActProps);
          const esimd::simd<float, kTileN> w3 = esimd::block_load<float, kTileN>(
              w_static + static_cast<size_t>(3 * hidden) + c, kNvActProps);

          esimd::simd<float, kTileN> y = (w0 * cur + w1 * h1 + w2 * h2 + w3 * h3 + cur) * kInvSqrt5;
          if (res_in != nullptr) {
            y += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(res_in + c, kNvActProps));
          }
          esimd::block_store<sycl::half, kTileN>(out + c, esimd::simd<sycl::half, kTileN>(y),
                                                 kNvStoreProps);
        }
      });
}

// ---------------------------------------------------------------------------
// 6. MoE NVFP4_G16 Grouped Multi-Token Fused Gate+Up+SwiGLU via XMX DPAS
//    (SLM-cooperative A[8, 64] sharing across 16 N-tiles; handles M=2..512)
// ---------------------------------------------------------------------------
template <bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kLocal = 16;

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(2 * inter, hidden);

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
        const float g_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
        const float u_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];

        const int safe_nt = valid_nt ? nt : 0;
        const size_t gate_w_base = static_cast<size_t>(2 * safe_nt) * num_k_blocks * 128u;
        const size_t up_w_base = static_cast<size_t>(2 * safe_nt + 1) * num_k_blocks * 128u;
        const size_t gate_s_base = static_cast<size_t>(2 * safe_nt) * num_k_blocks * 64u;
        const size_t up_s_base = static_cast<size_t>(2 * safe_nt + 1) * num_k_blocks * 64u;

        const int32_t* g_toks = group_tok_ids + static_cast<size_t>(g) * group_stride;
        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;

        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int g_base = (lid & 1) * 2;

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
                esimd::block_load<sycl::half, 32>(x + a_src, kNvActProps);
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
            esimd::barrier();

            if (valid_nt) {
              const uint8_t* gs_kb = slot_sc + gate_s_base + static_cast<size_t>(kb) * 64u;
              const uint8_t* us_kb = slot_sc + up_s_base + static_cast<size_t>(kb) * 64u;
              const uint32_t* gw_kb = slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u;
              const uint32_t* uw_kb = slot_qw + up_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
              for (int grp = 0; grp < 4; ++grp) {
                const esimd::simd<sycl::half, 128> A =
                    esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp) * 256u);
                {
                  const esimd::simd<uint32_t, 32> gw32 =
                      esimd::block_load<uint32_t, 32>(gw_kb + grp * 32, kNvWeightUncachedProps);
                  const esimd::simd<sycl::half, 16> g_scale_h = decode_fp8_e4m3_to_f16(
                      esimd::block_load<uint8_t, 16>(gs_kb + grp * 16, kNvActProps));
                  esimd::simd<sycl::half, 128> B0, B1;
                  unpack_nvfp4_g16_scaled_to_vnni(gw32, g_scale_h, B0, B1);
                  cg0 = xmx::dpas<8, 8, float>(cg0, B0, A);
                  cg1 = xmx::dpas<8, 8, float>(cg1, B1, A);
                }
                {
                  const esimd::simd<uint32_t, 32> uw32 =
                      esimd::block_load<uint32_t, 32>(uw_kb + grp * 32, kNvWeightUncachedProps);
                  const esimd::simd<sycl::half, 16> u_scale_h = decode_fp8_e4m3_to_f16(
                      esimd::block_load<uint8_t, 16>(us_kb + grp * 16, kNvActProps));
                  esimd::simd<sycl::half, 128> B0, B1;
                  unpack_nvfp4_g16_scaled_to_vnni(uw32, u_scale_h, B0, B1);
                  cu0 = xmx::dpas<8, 8, float>(cu0, B0, A);
                  cu1 = xmx::dpas<8, 8, float>(cu1, B1, A);
                }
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
              g_sum *= g_s2;
              u_sum *= u_s2;
              const esimd::simd<float, kTileN> g_raw = g_sum;
              if constexpr (SOFTCAP) {
                if (gate_cap > 0.0f) g_sum = esimd_nvfp4_softcap16(g_raw, gate_cap);
                if (up_cap > 0.0f) u_sum = esimd_nvfp4_softcap16(u_sum, up_cap);
              }
              const esimd::simd<float, kTileN> g_clamped =
                  esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
              const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_clamped));
              const int32_t pid = g_pairs[tok_base + r];
              esimd::block_store<sycl::half, kTileN>(
                  out_mid + static_cast<size_t>(pid) * inter + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kNvStoreProps);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// 7. MoE NVFP4_G16 Grouped Multi-Token Down-Projection Stage 1 via XMX DPAS
//    (SLM-cooperative A[8, 64] sharing across 16 N-tiles; handles M=2..512)
// ---------------------------------------------------------------------------
inline sycl::event launch_moe_nvfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;   // 16
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;  // 64
  constexpr int kLocal = 16;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = inter / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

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
        const float dn_s2 = experts_global_scales[static_cast<size_t>(slot)];

        const int safe_nt = valid_nt ? nt : 0;
        const size_t tile_w_base = static_cast<size_t>(safe_nt) * num_k_blocks * 128u;
        const size_t tile_s_base = static_cast<size_t>(safe_nt) * num_k_blocks * 64u;

        const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
        const float* g_wts = group_tok_wts + static_cast<size_t>(g) * group_stride;

        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int g_base = (lid & 1) * 2;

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
                esimd::block_load<sycl::half, 32>(x_mid + a_src, kNvActProps);
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32), a32.select<16, 1>(0));
            esimd::slm_block_store<sycl::half, 16>(
                static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32), a32.select<16, 1>(16));
            esimd::barrier();

            if (valid_nt) {
              const uint8_t* s_kb = slot_sc + tile_s_base + static_cast<size_t>(kb) * 64u;
              const uint32_t* w_kb = slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u;

#pragma nounroll
              for (int grp = 0; grp < 4; ++grp) {
                const esimd::simd<uint32_t, 32> w32 =
                    esimd::block_load<uint32_t, 32>(w_kb + grp * 32, kNvWeightUncachedProps);
                const esimd::simd<sycl::half, 16> scale_h = decode_fp8_e4m3_to_f16(
                    esimd::block_load<uint8_t, 16>(s_kb + grp * 16, kNvActProps));
                esimd::simd<sycl::half, 128> B0, B1;
                unpack_nvfp4_g16_scaled_to_vnni(w32, scale_h, B0, B1);
                const esimd::simd<sycl::half, 128> A =
                    esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp) * 256u);
                C0 = xmx::dpas<8, 8, float>(C0, B0, A);
                C1 = xmx::dpas<8, 8, float>(C1, B1, A);
              }
            }
            esimd::barrier();
          }

          if (valid_nt) {
            for (int r = 0; r < valid_m; ++r) {
              esimd::simd<float, kTileN> sum;
              sum.select<8, 1>(0) = C0.select<8, 1>(r * 8);
              sum.select<8, 1>(8) = C1.select<8, 1>(r * 8);
              const int32_t pid = g_pairs[tok_base + r];
              const float eff_wt = g_wts[tok_base + r] * dn_s2;
              esimd::block_store<sycl::half, kTileN>(
                  pair_out_half + static_cast<size_t>(pid) * hidden + nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(sum * eff_wt), kNvStoreProps);
            }
          }
        }
      });
}

// ---------------------------------------------------------------------------
// Public Dispatchers (force AOT template instantiation into .zebin)
// ---------------------------------------------------------------------------

namespace {

int select_nvfp4_split_k(int n, int k, int max_sk) {
  const int num_n_tiles = n / Nvfp4G16Spec::kTileN;
  const int num_k_blocks = k / Nvfp4G16Spec::kKBlock;
  int sk = (num_n_tiles < 128) ? 16 : (num_n_tiles < 256 ? 8 : (num_n_tiles < 512 ? 4 : 2));
  if (sk > max_sk) sk = max_sk;
  while (sk > 1 && num_k_blocks < sk) sk /= 2;
  return sk;
}

template <int MB>
sycl::event dispatch_nvfp4_verify_mb(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                     const uint8_t* scales, float global_scale, sycl::half* y,
                                     int n, int k, int sk, const sycl::half* residual_add) {
  switch (sk) {
    case 1:
      return launch_nvfp4_dpas_verify_slm<MB, 1>(q, x, qweight, scales, global_scale, y, n, k,
                                                 residual_add);
    case 2:
      return launch_nvfp4_dpas_verify_slm<MB, 2>(q, x, qweight, scales, global_scale, y, n, k,
                                                 residual_add);
    case 4:
      return launch_nvfp4_dpas_verify_slm<MB, 4>(q, x, qweight, scales, global_scale, y, n, k,
                                                 residual_add);
    default:
      return launch_nvfp4_dpas_verify_slm<MB, 8>(q, x, qweight, scales, global_scale, y, n, k,
                                                 residual_add);
  }
}

}  // namespace

sycl::event launch_nvfp4_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const uint8_t* scales, float global_scale, sycl::half* y, int m,
                                int n, int k, const sycl::half* residual_add) {
  if (m == 1) {
    const int sk = select_nvfp4_split_k(n, k, 16);
    switch (sk) {
      case 1:
        return launch_nvfp4_gemv_slm<1>(q, x, qweight, scales, global_scale, y, n, k, residual_add);
      case 2:
        return launch_nvfp4_gemv_slm<2>(q, x, qweight, scales, global_scale, y, n, k, residual_add);
      case 4:
        return launch_nvfp4_gemv_slm<4>(q, x, qweight, scales, global_scale, y, n, k, residual_add);
      case 8:
        return launch_nvfp4_gemv_slm<8>(q, x, qweight, scales, global_scale, y, n, k, residual_add);
      default:
        return launch_nvfp4_gemv_slm<16>(q, x, qweight, scales, global_scale, y, n, k,
                                         residual_add);
    }
  }
  if (m <= 8) {
    const int sk = select_nvfp4_split_k(n, k, 8);
    switch (m) {
      case 2:
        return dispatch_nvfp4_verify_mb<2>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      case 3:
        return dispatch_nvfp4_verify_mb<3>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      case 4:
        return dispatch_nvfp4_verify_mb<4>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      case 5:
        return dispatch_nvfp4_verify_mb<5>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      case 6:
        return dispatch_nvfp4_verify_mb<6>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      case 7:
        return dispatch_nvfp4_verify_mb<7>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
      default:
        return dispatch_nvfp4_verify_mb<8>(q, x, qweight, scales, global_scale, y, n, k, sk,
                                           residual_add);
    }
  }
  return launch_nvfp4_dpas_prefill(q, x, qweight, scales, global_scale, y, m, n, k, residual_add);
}

sycl::event launch_moe_nvfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const float* experts_global_scales,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int num_kb = hidden / Nvfp4G16Spec::kKBlock;
  int sk = (split_k <= 0) ? ((num_kb % 8 == 0) ? 8 : ((num_kb % 4 == 0) ? 4 : 1)) : split_k;
  if (sk > 8) sk = 8;
  if (sk != 1 && sk != 4 && sk != 8) sk = (sk >= 4) ? 4 : 1;
  while (sk > 1 && num_kb < sk) sk = (sk == 8) ? 4 : 1;

  const bool softcap = (gate_cap > 0.0f) || (up_cap > 0.0f);
  if (softcap) {
    if (sk == 8) {
      return launch_moe_nvfp4_gate_up_swiglu_impl<8, true>(
          q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid,
          num_active, inter, hidden, gate_cap, up_cap);
    }
    if (sk == 4) {
      return launch_moe_nvfp4_gate_up_swiglu_impl<4, true>(
          q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid,
          num_active, inter, hidden, gate_cap, up_cap);
    }
    return launch_moe_nvfp4_gate_up_swiglu_impl<1, true>(
        q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid, num_active,
        inter, hidden, gate_cap, up_cap);
  }
  if (sk == 8) {
    return launch_moe_nvfp4_gate_up_swiglu_impl<8, false>(
        q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid, num_active,
        inter, hidden, gate_cap, up_cap);
  }
  if (sk == 4) {
    return launch_moe_nvfp4_gate_up_swiglu_impl<4, false>(
        q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid, num_active,
        inter, hidden, gate_cap, up_cap);
  }
  return launch_moe_nvfp4_gate_up_swiglu_impl<1, false>(
      q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid, num_active,
      inter, hidden, gate_cap, up_cap);
}

sycl::event launch_moe_nvfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const float* experts_global_scales,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  const int num_kb = inter / Nvfp4G16Spec::kKBlock;
  int sk = (split_k <= 0) ? ((num_kb % 2 == 0) ? 2 : 1) : split_k;
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kb < sk) sk /= 2;

  if (sk == 4) {
    return launch_moe_nvfp4_down_accum_impl<4>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, y, num_active, hidden, inter, residual_add);
  }
  if (sk == 2) {
    return launch_moe_nvfp4_down_accum_impl<2>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, y, num_active, hidden, inter, residual_add);
  }
  return launch_moe_nvfp4_down_accum_impl<1>(
      q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
      active_expert_weights, y, num_active, hidden, inter, residual_add);
}

sycl::event launch_moe_nvfp4_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev, int split_k) {
  const int num_kb = inter / Nvfp4G16Spec::kKBlock;
  int sk = (split_k <= 0) ? ((num_kb % 2 == 0) ? 2 : 1) : split_k;
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kb < sk) sk /= 2;

  if (sk == 4) {
    return launch_moe_nvfp4_down_sconv_res_impl<4>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, w_static, ring, res_in, out, num_active, hidden, inter, pos_imm,
        pos_dev);
  }
  if (sk == 2) {
    return launch_moe_nvfp4_down_sconv_res_impl<2>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, w_static, ring, res_in, out, num_active, hidden, inter, pos_imm,
        pos_dev);
  }
  return launch_moe_nvfp4_down_sconv_res_impl<1>(q, x_mid, experts_qw, experts_sc,
                                                 experts_global_scales, active_expert_ids,
                                                 active_expert_weights, w_static, ring, res_in, out,
                                                 num_active, hidden, inter, pos_imm, pos_dev);
}

sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {
  const bool softcap = (gate_cap > 0.0f) || (up_cap > 0.0f);
  if (softcap) {
    return launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<true>(
        q, x, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
        group_tok_ids, group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, gate_cap,
        up_cap);
  }
  return launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<false>(
      q, x, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
      group_tok_ids, group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, gate_cap,
      up_cap);
}

sycl::event launch_moe_nvfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  return launch_moe_nvfp4_down_grouped_xmx_stage1(
      q, x_mid, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
      group_pair_ids, group_tok_wts, pair_out_half, num_groups, group_stride, hidden, inter);
}

}  // namespace xedeek::kernels
