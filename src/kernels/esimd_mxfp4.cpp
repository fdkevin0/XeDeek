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

inline constexpr auto kMxScale32Props = xedeek::esimd_lsc::kLoadStream32;
inline constexpr auto kMxScale16Props = xedeek::esimd_lsc::kLoadCached16;

ESIMD_INLINE esimd::simd<float, 16> decode_ue8m0_to_f32(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint32_t, 16> u = raw;
  esimd::simd<uint32_t, 16> bits = u << 23;
  bits.merge(uint32_t(0x00400000u), u == uint32_t(0u));
  bits.merge(uint32_t(0u), u == uint32_t(0xFFu));
  return bits.bit_cast_view<float>();
}

ESIMD_INLINE void dpas_mxfp4_g32_accum(const uint32_t* w64_ptr, const uint8_t* sc16_ptr,
                                       const esimd::simd<sycl::half, 128>& A0,
                                       const esimd::simd<sycl::half, 128>& A1,
                                       esimd::simd<float, 64>& C0, esimd::simd<float, 64>& C1) {
  auto sf = decode_ue8m0_to_f32(esimd::block_load<uint8_t, 16>(sc16_ptr, kMxScale16Props));
  const esimd::simd<float, 8> sf0 = sf.select<8, 1>(0), sf1 = sf.select<8, 1>(8);
  const esimd::simd<sycl::half, 16> unused_sc = sycl::half(1.0f);
  esimd::simd<float, 64> tmp0 = 0.0f, tmp1 = 0.0f;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    esimd::simd<sycl::half, 128> B0, B1;
    fp4::unpack_fp4_g16_to_vnni<false>(
        esimd::block_load<uint32_t, 32>(w64_ptr + p * 32, fp4::kWeightUncachedProps), unused_sc, B0,
        B1);
    const auto& A = (p == 0) ? A0 : A1;
    tmp0 = xmx::dpas<8, 8, float>(tmp0, B0, A);
    tmp1 = xmx::dpas<8, 8, float>(tmp1, B1, A);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    C0.select<8, 1>(r * 8) += tmp0.select<8, 1>(r * 8) * sf0;
    C1.select<8, 1>(r * 8) += tmp1.select<8, 1>(r * 8) * sf1;
  }
}

struct Mxfp4Trait : fp4::Fp4MoeTraitBase<Mxfp4Trait, 32u, true, false> {
  ESIMD_INLINE static esimd::simd<float, 16> kblk64_dot16_uncached(
      const uint32_t* w_ptr, const uint8_t* s_ptr, esimd::simd<sycl::half, 64>& x_h) {
    auto sc32 = esimd::block_load<uint8_t, 32>(s_ptr, kMxScale32Props);
    esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      auto w64 = esimd::block_load<uint32_t, 64>(w_ptr + g * 64, fp4::kWeightUncachedProps);
      const auto sf = decode_ue8m0_to_f32(sc32.select<16, 1>(g * 16));
      const esimd::simd<float, 16> xf0 = x_h.select<16, 1>(g * 32);
      const esimd::simd<float, 16> xf1 = x_h.select<16, 1>(g * 32 + 16);
      sum += (fp4::fp4_g16_unscaled_dot16(w64.select<16, 1>(0), w64.select<16, 1>(16), xf0) +
              fp4::fp4_g16_unscaled_dot16(w64.select<16, 1>(32), w64.select<16, 1>(48), xf1)) *
             sf;
    }
    return sum;
  }

  template <bool kIsGateUp>
  ESIMD_INLINE static void dpas_kblk64(const uint32_t* w0, const uint8_t* s0, const uint32_t* w1,
                                       const uint8_t* s1, esimd::simd<float, 64>& c0_0,
                                       esimd::simd<float, 64>& c0_1, esimd::simd<float, 64>& c1_0,
                                       esimd::simd<float, 64>& c1_1) {
#pragma nounroll
    for (int grp = 0; grp < 2; ++grp) {
      const auto A0 = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2) * 256u);
      const auto A1 =
          esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp * 2 + 1) * 256u);
      dpas_mxfp4_g32_accum(w0 + grp * 64, s0 + grp * 16, A0, A1, c0_0, c0_1);
      if constexpr (kIsGateUp) {
        dpas_mxfp4_g32_accum(w1 + grp * 64, s1 + grp * 16, A0, A1, c1_0, c1_1);
      }
    }
  }

  template <bool>
  ESIMD_INLINE static esimd::simd<float, 16> swiglu(esimd::simd<float, 16> g_sum,
                                                    esimd::simd<float, 16> u_sum, float alpha,
                                                    float limit) {
    if (limit > 0.0f) {
      g_sum = esimd::min(g_sum, limit);
      u_sum = esimd::min(esimd::max(u_sum, -limit), limit);
      const auto ag = esimd::min(esimd::max(g_sum * alpha, -60.0f), 60.0f);
      return (u_sum + 1.0f) * (g_sum / (1.0f + esimd::exp(-ag)));
    }
    const auto gc = esimd::min(esimd::max(g_sum, -60.0f), 60.0f);
    return (g_sum / (1.0f + esimd::exp(-gc))) * u_sum;
  }
};

// Exact clamped squared-ReLU: relu(clamp_scale * tanh(x / clamp_scale))^2.
// Uses exp(-2u) for u > 0 so exp argument is always <= 0 (overflow-free).
ESIMD_INLINE esimd::simd<float, 16> clamped_relu2_16(esimd::simd<float, 16> x, float clamp_scale) {
  esimd::simd<float, 16> y = esimd::max(x, 0.0f);
  if (clamp_scale > 0.0f) {
    const esimd::simd<float, 16> e = esimd::exp((-2.0f / clamp_scale) * y);
    y = clamp_scale * ((1.0f - e) / (1.0f + e));
  }
  return y * y;
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float alpha, float limit) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (SPLIT_K == 2 ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_tiles = inter / Mxfp4G32Spec::kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1GateUpParams p{
      x,
      experts_qw,
      experts_sc,
      nullptr,
      experts_bias,
      active_expert_ids,
      out_mid,
      Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden),
      Mxfp4G32Spec::scale_u8_count(2 * inter, hidden),
      static_cast<uint64_t>(2 * inter),
      num_tiles,
      total_tiles,
      hidden / Mxfp4G32Spec::kKBlock,
      0,
      inter,
      alpha,
      limit,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_detail::moe_gate_up_swiglu_kernel<Mxfp4Trait, SPLIT_K, false, kWgTiles>(
            item, p.num_tiles, p.total_tiles, p.active_expert_ids, p.num_k_groups, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
            static_cast<sycl::half*>(p.out_mid), p.inter, nullptr,
            static_cast<const sycl::half*>(p.experts_bias), p.expert_bias_stride);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Mxfp4G32Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? 2 : 1;
  constexpr int kLocal = kWgTiles * 4 * SPLIT_K;
  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1DownAccumParams p{
      x_mid,
      experts_qw,
      experts_sc,
      nullptr,
      experts_bias,
      active_expert_ids,
      active_expert_weights,
      residual_add,
      y,
      Mxfp4G32Spec::qweight_u32_count(hidden, inter),
      Mxfp4G32Spec::scale_u8_count(hidden, inter),
      inter / Mxfp4G32Spec::kKBlock,
      0,
      num_n_tiles,
      num_active,
      hidden,
      inter,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_detail::moe_down_accum_kernel<Mxfp4Trait, SPLIT_K, 4, kWgTiles>(
            item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,
            p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<const sycl::half*>(p.residual_add), static_cast<sycl::half*>(p.y), nullptr,
            static_cast<const sycl::half*>(p.experts_bias), p.hidden);
      });
}

inline sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / Mxfp4G32Spec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedGateUpParams p{
      x,
      experts_qw,
      experts_sc,
      nullptr,
      experts_bias,
      group_slots,
      group_tok_cnt,
      group_tok_ids,
      group_pair_ids,
      out_mid,
      Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden),
      Mxfp4G32Spec::scale_u8_count(2 * inter, hidden),
      static_cast<uint64_t>(2 * inter),
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_tiles,
      hidden / Mxfp4G32Spec::kKBlock,
      0,
      inter,
      hidden,
      alpha,
      limit,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        fp4::moe_fp4_grouped_xmx_body<Mxfp4Trait, true, false>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            nullptr, p.num_k_groups, p.group_tok_ids, p.group_stride, p.group_pair_ids, nullptr,
            static_cast<const sycl::half*>(p.experts_bias), p.expert_bias_stride, p.hidden,
            static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
            static_cast<sycl::half*>(p.out_mid), p.inter);
      });
}

inline sycl::event launch_moe_mxfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kLocal = 16;
  const int num_n_tiles = hidden / Mxfp4G32Spec::kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedDownStage1Params p{
      x_mid,
      experts_qw,
      experts_sc,
      nullptr,
      experts_bias,
      group_slots,
      group_tok_cnt,
      group_pair_ids,
      group_tok_wts,
      pair_out_half,
      Mxfp4G32Spec::qweight_u32_count(hidden, inter),
      Mxfp4G32Spec::scale_u8_count(hidden, inter),
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_n_tiles,
      inter / Mxfp4G32Spec::kKBlock,
      0,
      hidden,
      inter,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        fp4::moe_fp4_grouped_xmx_body<Mxfp4Trait, false, false>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            nullptr, p.num_k_groups, p.group_pair_ids, p.group_stride, p.group_pair_ids,
            p.group_tok_wts, static_cast<const sycl::half*>(p.experts_bias),
            static_cast<size_t>(p.hidden), p.inter, static_cast<const sycl::half*>(p.x_mid), 0.0f,
            0.0f, static_cast<sycl::half*>(p.pair_out_half), p.hidden);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_up_relu2_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* experts_qw,
                                                  const uint8_t* experts_sc,
                                                  const int32_t* active_expert_ids,
                                                  sycl::half* out_mid, int num_active, int inter,
                                                  int hidden, float clamp_scale) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (SPLIT_K == 2 ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_tiles = inter / Mxfp4G32Spec::kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeM1GateUpParams p{
      x,
      experts_qw,
      experts_sc,
      nullptr,
      nullptr,
      active_expert_ids,
      out_mid,
      Mxfp4G32Spec::qweight_u32_count(inter, hidden),
      Mxfp4G32Spec::scale_u8_count(inter, hidden),
      0u,
      num_tiles,
      total_tiles,
      hidden / Mxfp4G32Spec::kKBlock,
      0,
      inter,
      clamp_scale,
      0.0f,
      0u,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kWgTiles * SPLIT_K) * 64u>();
        }
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int tile_in_wg = lid / SPLIT_K;
        const int sk_lane = lid - tile_in_wg * SPLIT_K;
        const int g_tile = wg_id * kWgTiles + tile_in_wg;
        const bool valid = (g_tile < p.total_tiles);

        esimd::simd<float, 16> acc = 0.0f;
        if (valid) {
          const int a = g_tile / p.num_tiles;
          const int nt = g_tile - a * p.num_tiles;
          const int32_t slot = p.active_expert_ids[a];
          if (slot >= 0) {
            const int kb_per = (p.num_k_groups + SPLIT_K - 1) / SPLIT_K;
            const int kb_start = sk_lane * kb_per;
            const int kb_end =
                (kb_start + kb_per < p.num_k_groups) ? (kb_start + kb_per) : p.num_k_groups;
            const uint32_t* w_base =
                p.experts_qw + static_cast<size_t>(slot) * p.expert_qw_stride +
                static_cast<size_t>(nt) * static_cast<size_t>(p.num_k_groups) * 128u;
            const uint8_t* s_base =
                static_cast<const uint8_t*>(p.experts_sc) +
                static_cast<size_t>(slot) * p.expert_sc_stride +
                static_cast<size_t>(nt) * static_cast<size_t>(p.num_k_groups) * 32u;
            const sycl::half* x_ptr = static_cast<const sycl::half*>(p.x);
            for (int kb = kb_start; kb < kb_end; ++kb) {
              acc += Mxfp4Trait::kgroup_dot16(x_ptr + static_cast<size_t>(kb) * 64u,
                                              w_base + static_cast<size_t>(kb) * 128u,
                                              s_base + static_cast<size_t>(kb) * 32u);
            }
          }
        }
        if constexpr (SPLIT_K > 1) {
          if (!fp4::slm_reduce_tile16<SPLIT_K>(lid, tile_in_wg * SPLIT_K, sk_lane, acc)) return;
        }
        if (!valid) return;
        const int a = g_tile / p.num_tiles;
        const int nt = g_tile - a * p.num_tiles;
        esimd::block_store<sycl::half, 16>(
            static_cast<sycl::half*>(p.out_mid) + static_cast<size_t>(a) * p.inter + nt * 16,
            esimd::simd<sycl::half, 16>(clamped_relu2_16(acc, p.act_p0)), fp4::kStoreProps);
      });
}

inline sycl::event launch_moe_mxfp4_up_relu2_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float clamp_scale) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / Mxfp4G32Spec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const ::xedeek::MoeGroupedGateUpParams p{
      x,
      experts_qw,
      experts_sc,
      nullptr,
      nullptr,
      group_slots,
      group_tok_cnt,
      group_tok_ids,
      group_pair_ids,
      out_mid,
      Mxfp4G32Spec::qweight_u32_count(inter, hidden),
      Mxfp4G32Spec::scale_u8_count(inter, hidden),
      0u,
      wgs_per_group,
      1,
      0,
      num_groups,
      group_stride,
      num_tiles,
      hidden / Mxfp4G32Spec::kKBlock,
      0,
      inter,
      hidden,
      clamp_scale,
      0.0f,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        constexpr int kTileN = 16;
        esimd::slm_init<1024u>();

        const int wg_id = static_cast<int>(item.get_group(0));
        const int g = wg_id / p.wgs_per_group;
        const int wg_in_g = wg_id - g * p.wgs_per_group;
        const int32_t slot = p.group_slots[g];
        const int cnt = p.group_tok_cnt[g];
        if (slot < 0 || cnt <= 0) return;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int nt = wg_in_g * kLocal + lid;
        const bool valid_nt = (nt < p.num_tiles);
        const int safe_nt = valid_nt ? nt : 0;

        const uint32_t* slot_qw = p.experts_qw + static_cast<size_t>(slot) * p.expert_qw_stride;
        const uint8_t* slot_sc = static_cast<const uint8_t*>(p.experts_sc) +
                                 static_cast<size_t>(slot) * p.expert_sc_stride;
        const size_t w0_base =
            static_cast<size_t>(safe_nt) * static_cast<size_t>(p.num_k_groups) * 128u;
        const size_t s0_base =
            static_cast<size_t>(safe_nt) * static_cast<size_t>(p.num_k_groups) * 32u;

        const int32_t* g_in = p.group_tok_ids + static_cast<size_t>(g) * p.group_stride;
        const int32_t* g_pairs = p.group_pair_ids + static_cast<size_t>(g) * p.group_stride;
        const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;

        for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
          const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
          const int32_t a_row = g_in[(a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base];
          esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, unused0 = 0.0f, unused1 = 0.0f;

#pragma nounroll
          for (int kb = 0; kb < p.num_k_groups; ++kb) {
            fp4::slm_stage_a_8x64(static_cast<const sycl::half*>(p.x), a_row, p.hidden, kb,
                                  a_col_off, g_base, a_row_rel);
            esimd::barrier();
            if (valid_nt) {
              const size_t kb_w = static_cast<size_t>(kb) * 128u;
              const size_t kb_s = static_cast<size_t>(kb) * 32u;
              Mxfp4Trait::template dpas_kblk64<false>(slot_qw + w0_base + kb_w,
                                                      slot_sc + s0_base + kb_s, nullptr, nullptr,
                                                      c0_0, c0_1, unused0, unused1);
            }
            esimd::barrier();
          }
          if (valid_nt) {
            for (int r = 0; r < valid_m; ++r) {
              const esimd::simd<float, kTileN> v0 = moe_detail::join_dpas_row16(c0_0, c0_1, r);
              const int32_t pid = g_pairs[tok_base + r];
              esimd::block_store<sycl::half, kTileN>(
                  static_cast<sycl::half*>(p.out_mid) + static_cast<size_t>(pid) * p.inter +
                      nt * kTileN,
                  esimd::simd<sycl::half, kTileN>(clamped_relu2_16(v0, p.act_p0)),
                  fp4::kStoreProps);
            }
          }
        }
      });
}

}  // namespace

void anchor_mxfp4_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_gate_up_swiglu_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_gate_up_swiglu_impl<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_gate_up_swiglu_impl<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_down_accum_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_down_accum_impl<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_down_accum_impl<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_gate_up_swiglu_grouped_xmx);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_down_grouped_xmx_stage1);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_up_relu2_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_up_relu2_impl<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_up_relu2_impl<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_mxfp4_up_relu2_grouped_xmx);
}

sycl::event launch_gpt_oss_router_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const sycl::half* router_bias,
                                       int32_t* out_ids, float* out_wts, int num_experts,
                                       int hidden, int top_k, int m) {
  constexpr int kLocal = 32;
  const int num_c32 = hidden / 32;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<64u * sizeof(float)>();
        const int tok = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const sycl::half* x_row = x + static_cast<size_t>(tok) * hidden;

        for (int e = lid; e < num_experts; e += kLocal) {
          const sycl::half* w_row = router_w + static_cast<size_t>(e) * hidden;
          esimd::simd<float, 32> acc = 0.0f;
          for (int c = 0; c < num_c32; ++c) {
            acc += esimd::simd<float, 32>(
                       esimd::block_load<sycl::half, 32>(x_row + c * 32, fp4::kActProps)) *
                   esimd::simd<float, 32>(
                       esimd::block_load<sycl::half, 32>(w_row + c * 32, fp4::kActProps));
          }
          float logit = esimd::reduce<float>(acc, std::plus<>{});
          if (router_bias != nullptr) logit += static_cast<float>(router_bias[e]);
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(e) * sizeof(float), logit);
        }
        esimd::barrier();
        if (lid == 0) {
          float logits[64], best_vals[16];
          int32_t best_ids[16];
          for (int e = 0; e < num_experts; ++e) {
            logits[e] = esimd::slm_scalar_load<float>(static_cast<uint32_t>(e) * sizeof(float));
          }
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
