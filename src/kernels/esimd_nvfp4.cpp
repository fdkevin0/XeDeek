#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_fp4_common.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

inline constexpr auto kNvScale64Props = xedeek::esimd_lsc::kLoadStream64;

// Bit-exact branchless OCP FP8_E4M3FN -> IEEE-754 binary16 decoder (FTZ-safe).
ESIMD_INLINE esimd::simd<sycl::half, 16> decode_fp8_e4m3_to_f16(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint16_t, 16> u = raw;
  esimd::simd<uint16_t, 16> sign = (u & uint16_t(0x0080u)) << 8;
  esimd::simd<uint16_t, 16> mag = u & uint16_t(0x007Fu);
  esimd::simd<uint16_t, 16> norm_bits = sign | ((mag << 7) + uint16_t(0x2000u));
  esimd::simd<sycl::half, 16> res = norm_bits.bit_cast_view<sycl::half>();
  esimd::simd<sycl::half, 16> sub_f = esimd::simd<sycl::half, 16>(mag) * sycl::half(1.0f / 512.0f);
  esimd::simd<uint16_t, 16> sub_u = sub_f.bit_cast_view<uint16_t>() | sign;
  res.merge(sub_u.bit_cast_view<sycl::half>(), mag < uint16_t(8u));
  return res;
}

template <bool UNCACHED_W = false>
ESIMD_INLINE esimd::simd<float, 16> nvfp4_kblk64_dot16(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                                       esimd::simd<sycl::half, 64>& x_h) {
  auto sc64 = esimd::block_load<uint8_t, 64>(s_ptr, kNvScale64Props);
  esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    auto w64 = UNCACHED_W
                   ? esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, fp4::kWeightUncachedProps)
                   : esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, fp4::kWeightStreamProps);
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = hb * 2 + gi;
      const esimd::simd<float, 16> sf = decode_fp8_e4m3_to_f16(sc64.select<16, 1>(g * 16));
      const esimd::simd<float, 16> xf = x_h.select<16, 1>(g * 16);
      sum += fp4::fp4_g16_unscaled_dot16(w64.select<16, 1>(gi * 32),
                                         w64.select<16, 1>(gi * 32 + 16), xf) *
             sf;
    }
  }
  return sum;
}

template <int MB, bool UNCACHED_W>
ESIMD_INLINE void dpas_nvfp4_g16_accum(const uint32_t* w32_ptr, const uint8_t* sc16_ptr,
                                       const esimd::simd<sycl::half, MB * 16>& A,
                                       esimd::simd<float, MB * 8>& C0,
                                       esimd::simd<float, MB * 8>& C1) {
  const auto w32 = UNCACHED_W ? esimd::block_load<uint32_t, 32>(w32_ptr, fp4::kWeightUncachedProps)
                              : esimd::block_load<uint32_t, 32>(w32_ptr, fp4::kWeightStreamProps);
  const auto scale_h =
      decode_fp8_e4m3_to_f16(esimd::block_load<uint8_t, 16>(sc16_ptr, fp4::kActProps));
  esimd::simd<sycl::half, 128> B0, B1;
  fp4::unpack_fp4_g16_to_vnni<true>(w32, scale_h, B0, B1);
  C0 = xmx::dpas<8, MB, float>(C0, B0, A);
  C1 = xmx::dpas<8, MB, float>(C1, B1, A);
}

ESIMD_INLINE void store_nvfp4_tile16(esimd::simd<float, 16> sum, float global_scale,
                                     const sycl::half* residual_add, sycl::half* y,
                                     size_t out_off) {
  sum *= global_scale;
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, fp4::kActProps));
  }
  esimd::block_store<sycl::half, 16>(y + out_off, esimd::simd<sycl::half, 16>(sum),
                                     fp4::kStoreProps);
}

struct Nvfp4Trait : fp4::Fp4MoeTraitBase<Nvfp4Trait, 64u, false, true> {
  ESIMD_INLINE static esimd::simd<float, 16> kblk64_dot16_uncached(
      const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
    return nvfp4_kblk64_dot16<true>(w_ptr, s_ptr, x_h);
  }

  template <bool kIsGateUp>
  ESIMD_INLINE static void dpas_kblk64(const uint32_t* w0, const uint8_t* s0, const uint32_t* w1,
                                       const uint8_t* s1, esimd::simd<float, 64>& c0_0,
                                       esimd::simd<float, 64>& c0_1, esimd::simd<float, 64>& c1_0,
                                       esimd::simd<float, 64>& c1_1) {
#pragma nounroll
    for (int grp = 0; grp < 4; ++grp) {
      const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp) * 256u);
      dpas_nvfp4_g16_accum<8, true>(w0 + grp * 32, s0 + grp * 16, A, c0_0, c0_1);
      if constexpr (kIsGateUp) {
        dpas_nvfp4_g16_accum<8, true>(w1 + grp * 32, s1 + grp * 16, A, c1_0, c1_1);
      }
    }
  }

  template <bool SOFTCAP>
  ESIMD_INLINE static esimd::simd<float, 16> swiglu(esimd::simd<float, 16> g_raw,
                                                    esimd::simd<float, 16> u_sum, float gate_cap,
                                                    float up_cap) {
    return moe_detail::inkling_swiglu16<SOFTCAP>(g_raw, u_sum, gate_cap, up_cap);
  }
};

}  // namespace

template <int SPLIT_K>
inline sycl::event launch_nvfp4_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const uint8_t* scales,
                                         float global_scale, sycl::half* y, int n, int k,
                                         const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
        }
        int lid = 0, local_nt = 0, s = 0, nt = 0, kb_begin = 0, kb_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, num_k_blocks, lid, local_nt, s, nt,
                                                          kb_begin, kb_end);

        esimd::simd<float, kTileN> total_acc = 0.0f;
        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock,
                                                         fp4::kActProps);
            total_acc += nvfp4_kblk64_dot16<false>(
                qweight + tile_w_base + static_cast<size_t>(kb) * 128u,
                scales + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
          }
        }
        if constexpr (SPLIT_K > 1) {
          if (!fp4::slm_reduce_tile16<SPLIT_K>(lid, local_nt * SPLIT_K, s, total_acc)) return;
        }
        if (nt < num_n_tiles) {
          store_nvfp4_tile16(total_acc, global_scale, residual_add, y,
                             static_cast<size_t>(nt) * kTileN);
        }
      });
}

template <int MB, int SPLIT_K>
inline sycl::event launch_nvfp4_dpas_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const uint8_t* scales,
                                                float global_scale, sycl::half* y, int n, int k,
                                                const sycl::half* residual_add) {
  static_assert(MB >= 2 && MB <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = 16 / SPLIT_K, kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(MB * kTileN * sizeof(float));
  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal) * kThreadSlmBytes>();
        }
        int lid = 0, local_nt = 0, s = 0, nt = 0, kb_begin = 0, kb_end = 0;
        moe_detail::splitk_tile_bounds<SPLIT_K, kWgTiles>(item, num_k_blocks, lid, local_nt, s, nt,
                                                          kb_begin, kb_end);

        esimd::simd<float, MB * 8> C0 = 0.0f, C1 = 0.0f;
        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              esimd::simd<sycl::half, MB * 16> A;
              const size_t k_off = static_cast<size_t>(kb) * kBlock + static_cast<size_t>(g) * 16u;
#pragma unroll
              for (int r = 0; r < MB; ++r) {
                A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(r) * k + k_off, fp4::kActProps);
              }
              dpas_nvfp4_g16_accum<MB, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
            }
          }
        }

        moe_detail::slm_reduce_rows_splitk<MB, SPLIT_K>(
            lid, local_nt, s, nt < num_n_tiles, MB, false,
            [&](int r) XEDEEK_ESIMD_LAMBDA { return moe_detail::join_dpas_row16(C0, C1, r); },
            [&](int r, esimd::simd<float, kTileN> sum) XEDEEK_ESIMD_LAMBDA {
              const float gs = global_scale;
              const sycl::half* res = residual_add;
              const size_t y_off = static_cast<size_t>(r) * n + nt * kTileN;
              store_nvfp4_tile16(sum, gs, res, y, y_off);
            });
      });
}

inline sycl::event launch_nvfp4_dpas_prefill(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const uint8_t* scales,
                                             float global_scale, sycl::half* y, int m, int n, int k,
                                             const sycl::half* residual_add) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN, kLocalN = 16;
  const int num_n_tiles = n / kTileN;
  const int num_k_blocks = k / Nvfp4G16Spec::kKBlock;
  const int m_blocks = (m + 7) / 8;
  const int n_wgs = (num_n_tiles + kLocalN - 1) / kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m_blocks), static_cast<size_t>(n_wgs) * kLocalN),
          sycl::range<2>(1, kLocalN)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024u>();
        const int mb = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
        const int m_base = mb * 8;
        const bool valid_nt = (nt < num_n_tiles);
        const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;
        const int a_row_clamped = ((m_base + a_row_rel) < m) ? (m_base + a_row_rel) : (m - 1);

        esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
        const size_t tile_w_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 128u;
        const size_t tile_s_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 64u;
#pragma nounroll
        for (int kb = 0; kb < num_k_blocks; ++kb) {
          const int kk = k;
          fp4::slm_stage_a_8x64(x, a_row_clamped, kk, kb, a_col_off, g_base, a_row_rel);
          esimd::barrier();
          if (valid_nt) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              const auto A =
                  esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(g) * 256u);
              dpas_nvfp4_g16_accum<8, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
            }
          }
          esimd::barrier();
        }
        if (valid_nt) {
          const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
          for (int r = 0; r < valid_m; ++r) {
            const float gs = global_scale;
            const size_t y_off = static_cast<size_t>(m_base + r) * n + nt * kTileN;
            store_nvfp4_tile16(moe_detail::join_dpas_row16(C0, C1, r), gs, residual_add, y, y_off);
          }
        }
      });
}

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_tiles = inter / Nvfp4G16Spec::kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1GateUpParams p{
      x,
      experts_qw,
      experts_sc,
      experts_global_scales,
      nullptr,
      active_expert_ids,
      out_mid,
      Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden),
      Nvfp4G16Spec::scale_u8_count(2 * inter, hidden),
      0u,
      num_tiles,
      total_tiles,
      hidden / Nvfp4G16Spec::kKBlock,
      0,
      inter,
      SOFTCAP ? gate_cap : 0.0f,
      SOFTCAP ? up_cap : 0.0f,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_detail::moe_gate_up_swiglu_kernel<Nvfp4Trait, SPLIT_K, SOFTCAP, kWgTiles>(
            item, p.num_tiles, p.total_tiles, p.active_expert_ids, p.num_k_groups, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<const sycl::half*>(p.x), SOFTCAP ? p.act_p0 : 0.0f,
            SOFTCAP ? p.act_p1 : 0.0f, static_cast<sycl::half*>(p.out_mid), p.inter,
            p.experts_global_scales);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * 8 * SPLIT_K;
  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1DownAccumParams p{
      x_mid,
      experts_qw,
      experts_sc,
      experts_global_scales,
      nullptr,
      active_expert_ids,
      active_expert_weights,
      residual_add,
      y,
      Nvfp4G16Spec::qweight_u32_count(hidden, inter),
      Nvfp4G16Spec::scale_u8_count(hidden, inter),
      inter / Nvfp4G16Spec::kKBlock,
      0,
      num_n_tiles,
      num_active,
      hidden,
      inter,
  };

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_detail::moe_down_accum_kernel<Nvfp4Trait, SPLIT_K, 8, kWgTiles>(
                              item, p.num_k_groups, p.num_n_tiles, p.num_active,
                              p.active_expert_ids, p.active_expert_weights,
                              static_cast<const sycl::half*>(p.x_mid), p.inter, p.experts_qw,
                              p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc),
                              p.expert_sc_stride, static_cast<const sycl::half*>(p.residual_add),
                              static_cast<sycl::half*>(p.y), p.experts_global_scales);
                        });
}

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_sconv_res_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * 8 * SPLIT_K;
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeDownSconvResParams p{
      x_mid,
      experts_qw,
      experts_sc,
      experts_global_scales,
      active_expert_ids,
      active_expert_weights,
      w_static,
      ring,
      res_in,
      out,
      pos_dev,
      Nvfp4G16Spec::qweight_u32_count(hidden, inter),
      Nvfp4G16Spec::scale_u8_count(hidden, inter),
      inter / Nvfp4G16Spec::kKBlock,
      num_n_tiles,
      num_active,
      hidden,
      inter,
      pos_imm,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int nt = 0;
        esimd::simd<float, kTileN> sum;
        if (!moe_detail::moe_down_compute_reduce<Nvfp4Trait, SPLIT_K, 8, kWgTiles>(
                item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,
                p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter,
                p.experts_qw, p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc),
                p.expert_sc_stride, nt, sum, p.experts_global_scales)) {
          return;
        }
        const int c = nt * kTileN;
        const int pos = (p.pos_dev != nullptr) ? p.pos_dev[0] : p.pos_imm;
        const esimd::simd<sycl::half, kTileN> cur_h = sum;
        const esimd::simd<float, kTileN> cur = cur_h;
        sycl::half* ring_p = static_cast<sycl::half*>(p.ring);
        esimd::simd<float, kTileN> h_taps[3];
#pragma unroll
        for (int lag = 1; lag <= 3; ++lag) {
          h_taps[lag - 1] = (pos >= lag)
                                ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                                      ring_p + static_cast<size_t>((pos - lag) & 15) * p.hidden + c,
                                      fp4::kActProps))
                                : esimd::simd<float, kTileN>(0.0f);
        }
        esimd::block_store<sycl::half, kTileN>(
            ring_p + static_cast<size_t>(pos & 15) * p.hidden + c, cur_h, fp4::kStoreProps);

        esimd::simd<float, kTileN> conv =
            esimd::block_load<float, kTileN>(p.w_static + c, fp4::kActProps) * cur + cur;
#pragma unroll
        for (int lag = 1; lag <= 3; ++lag) {
          conv += esimd::block_load<float, kTileN>(
                      p.w_static + static_cast<size_t>(lag * p.hidden) + c, fp4::kActProps) *
                  h_taps[lag - 1];
        }
        esimd::simd<float, kTileN> y = conv * kInvSqrt5;
        if (p.res_in != nullptr) {
          y += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              static_cast<const sycl::half*>(p.res_in) + c, fp4::kActProps));
        }
        esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.out) + c,
                                               esimd::simd<sycl::half, kTileN>(y),
                                               fp4::kStoreProps);
      });
}

template <bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / Nvfp4G16Spec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedGateUpParams p{
      x,
      experts_qw,
      experts_sc,
      experts_global_scales,
      nullptr,
      group_slots,
      group_tok_cnt,
      group_tok_ids,
      group_pair_ids,
      out_mid,
      Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden),
      Nvfp4G16Spec::scale_u8_count(2 * inter, hidden),
      0u,
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_tiles,
      hidden / Nvfp4G16Spec::kKBlock,
      0,
      inter,
      hidden,
      SOFTCAP ? gate_cap : 0.0f,
      SOFTCAP ? up_cap : 0.0f,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        fp4::moe_fp4_grouped_xmx_body<Nvfp4Trait, true, SOFTCAP>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            p.experts_global_scales, p.num_k_groups, p.group_tok_ids, p.group_stride,
            p.group_pair_ids, nullptr, nullptr, 0u, p.hidden, static_cast<const sycl::half*>(p.x),
            SOFTCAP ? p.act_p0 : 0.0f, SOFTCAP ? p.act_p1 : 0.0f,
            static_cast<sycl::half*>(p.out_mid), p.inter);
      });
}

inline sycl::event launch_moe_nvfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kLocal = 16;
  const int num_n_tiles = hidden / Nvfp4G16Spec::kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedDownStage1Params p{
      x_mid,
      experts_qw,
      experts_sc,
      experts_global_scales,
      nullptr,
      group_slots,
      group_tok_cnt,
      group_pair_ids,
      group_tok_wts,
      pair_out_half,
      Nvfp4G16Spec::qweight_u32_count(hidden, inter),
      Nvfp4G16Spec::scale_u8_count(hidden, inter),
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_n_tiles,
      inter / Nvfp4G16Spec::kKBlock,
      0,
      hidden,
      inter,
  };

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::moe_fp4_grouped_xmx_body<Nvfp4Trait, false, false>(
                              item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles,
                              p.experts_qw, p.expert_qw_stride,
                              static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
                              p.experts_global_scales, p.num_k_groups, p.group_pair_ids,
                              p.group_stride, p.group_pair_ids, p.group_tok_wts, nullptr, 0u,
                              p.inter, static_cast<const sycl::half*>(p.x_mid), 0.0f, 0.0f,
                              static_cast<sycl::half*>(p.pair_out_half), p.hidden);
                        });
}

namespace {

template <int... SKs>
void anchor_gemv(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_nvfp4_gemv_slm<SKs>)), ...);
}

template <int MB, int... SKs>
void anchor_verify_row(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_nvfp4_dpas_verify_slm<MB, SKs>)), ...);
}

template <int... MBs>
void anchor_verify_all(void (**&out)()) {
  (anchor_verify_row<MBs, 1, 2, 4, 8>(out), ...);
}

template <int... SKs>
void anchor_moe_gu(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_gate_up_swiglu_impl<SKs, false>),
    *out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_gate_up_swiglu_impl<SKs, true>)),
   ...);
}

template <int... SKs>
void anchor_moe_down(void (**&out)()) {
  ((*out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_down_accum_impl<SKs>),
    *out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_down_sconv_res_impl<SKs>)),
   ...);
}

}  // namespace

void anchor_nvfp4_kernels(void (**out)()) {
  anchor_gemv<1, 2, 4, 8, 16>(out);
  anchor_verify_all<2, 3, 4, 5, 6, 7, 8>(out);
  *out++ = reinterpret_cast<void (*)()>(&launch_nvfp4_dpas_prefill);
  anchor_moe_gu<1, 4, 8>(out);
  anchor_moe_down<1, 2, 4>(out);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_nvfp4_down_grouped_xmx_stage1);
}

}  // namespace xedeek::kernels
