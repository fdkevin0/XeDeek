#include "kernels/esimd_moe_w3a16.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_common.hpp"

namespace xedeek::kernels {

using namespace moe_detail;

namespace {

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_w3a16_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "MoE W3A16 gate_up SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SOFTCAP) {
          moe_gate_up_swiglu_kernel<W3A16MoeTrait, SPLIT_K, true>(
              item, num_tiles, total_tiles, active_expert_ids, num_k_groups, experts_qw,
              expert_qw_stride, experts_sc, expert_sc_stride, x, gate_cap, up_cap, out_mid, inter);
        } else {
          moe_gate_up_swiglu_kernel<W3A16MoeTrait, SPLIT_K, false>(
              item, num_tiles, total_tiles, active_expert_ids, num_k_groups, experts_qw,
              expert_qw_stride, experts_sc, expert_sc_stride, x, 0.0f, 0.0f, out_mid, inter);
        }
      });
}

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
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_down_accum_kernel<W3A16MoeTrait, SPLIT_K>(
                              item, num_k_groups, num_n_tiles, num_active, active_expert_ids,
                              active_expert_weights, x_mid, inter, experts_qw, expert_qw_stride,
                              experts_sc, expert_sc_stride, residual_add, y);
                        });
}

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_w3a16_gate_up_swiglu_grouped_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                "Grouped W3A16 gate_up SPLIT_K must be 1, 4, or 8");
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          // Preserve exact baseline capture order for W3A16 grouped gate_up.
                          const int wpg = wgs_per_group;
                          const int32_t* gs = group_slots;
                          const int32_t* gtc = group_tok_cnt;
                          const int nt = num_tiles;
                          const uint32_t* eqw = experts_qw;
                          const size_t eqs = expert_qw_stride;
                          const sycl::half* esc = experts_sc;
                          const size_t ess = expert_sc_stride;
                          const int nkg = num_k_groups;
                          const int32_t* gt_ids = group_tok_ids;
                          const int32_t* gpi = group_pair_ids;
                          const sycl::half* xp = x;
                          const int hid = hidden;
                          if constexpr (SOFTCAP) {
                            const float gc = gate_cap;
                            const float uc = up_cap;
                            moe_gate_up_swiglu_grouped_kernel<W3A16MoeTrait, SPLIT_K, true>(
                                item, wpg, gs, gtc, 0, xp, eqw, eqs, esc, ess, gt_ids, gpi, out_mid,
                                nt, nkg, inter, hid, gc, uc);
                          } else {
                            moe_gate_up_swiglu_grouped_kernel<W3A16MoeTrait, SPLIT_K, false>(
                                item, wpg, gs, gtc, 0, xp, eqw, eqs, esc, ess, gt_ids, gpi, out_mid,
                                nt, nkg, inter, hid, 0.0f, 0.0f);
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
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(hidden, inter);

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                   sycl::range<1>(kLocal)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   moe_down_grouped_stage1_kernel<W3A16MoeTrait, SPLIT_K>(
                       item, wgs_per_group, group_slots, group_tok_cnt, num_n_tiles, experts_qw,
                       expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups, group_pair_ids,
                       group_tok_wts, x_mid, inter, pair_out_half, hidden);
                 });
}

template <bool SOFTCAP>
inline sycl::event launch_moe_w3a16_gate_up_swiglu_xmx_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kWgTiles = 4;
  constexpr int kLocal = 16;

  const int num_tiles = inter / kTileN;
  const int wgs_per_bundle = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 64) ? ((group_stride + 63) / 64) : 1;
  const int k_merge = (group_stride > 32)   ? 1
                      : (group_stride > 16) ? 2
                      : (group_stride > 8)  ? 4
                                            : 8;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          if constexpr (SOFTCAP) {
                            moe_gate_up_swiglu_xmx_kernel<W3A16MoeTrait, true>(
                                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                                num_groups, x, experts_qw, expert_qw_stride, experts_sc,
                                expert_sc_stride, group_tok_ids, group_pair_ids, out_mid,
                                group_stride, num_tiles, num_k_groups, inter, hidden, gate_cap,
                                up_cap);
                          } else {
                            moe_gate_up_swiglu_xmx_kernel<W3A16MoeTrait, false>(
                                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                                num_groups, x, experts_qw, expert_qw_stride, experts_sc,
                                expert_sc_stride, group_tok_ids, group_pair_ids, out_mid,
                                group_stride, num_tiles, num_k_groups, inter, hidden, 0.0f, 0.0f);
                          }
                        });
}

inline void launch_moe_w3a16_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kGroup = W3A16MoeTrait::kGroup;
  constexpr int kWgTiles = 16;
  constexpr int kLocal = 16;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_bundle = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 32) ? ((group_stride + 31) / 32) : 1;
  const int k_merge = (group_stride > 16) ? 1 : (group_stride > 8) ? 2 : 4;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W3A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W3A16MoeTrait::scale_f16_count(hidden, inter);

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                   sycl::range<1>(kLocal)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   moe_down_grouped_xmx_stage1_kernel<W3A16MoeTrait>(
                       item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                       num_groups, num_n_tiles, group_pair_ids, group_stride, inter, experts_qw,
                       expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups, x_mid,
                       group_tok_wts, pair_out_half, hidden);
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
    return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m),
                                                           static_cast<size_t>(red_wgs) * kRedWg),
                                            sycl::range<2>(1, kRedWg)),
                          [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                            moe_down_reduce_stage2_residual_kernel<kRedVec, true, true>(
                                item, num_vec_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k,
                                pair_out_half, hidden, residual_add, y);
                          });
  }

  constexpr int kTileN = W3A16MoeTrait::kTileN;
  constexpr int kWgTiles = 16;
  const int num_n_tiles = hidden / kTileN;
  const int red_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m),
                                                         static_cast<size_t>(red_wgs) * kWgTiles),
                                          sycl::range<2>(1, kWgTiles)),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          moe_down_reduce_stage2_residual_kernel<kTileN, false, false>(
                              item, num_n_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k,
                              pair_out_half, hidden, residual_add, y);
                        });
}

}  // namespace

sycl::event launch_moe_w3a16_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw,
                                            const sycl::half* experts_sc,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int sk = auto_split_k_148(split_k, hidden / W3A16MoeTrait::kGroup);
  const bool use_softcap = (gate_cap > 0.0f) || (up_cap > 0.0f);
  return dispatch_bool(use_softcap, [&](auto softcap_c) {
    return dispatch_sk_1_4_8(sk, [&](auto sk_c) {
      return launch_moe_w3a16_gate_up_swiglu_impl<sk_c.value, softcap_c.value>(
          q, x, experts_qw, experts_sc, active_expert_ids, out_mid, num_active, inter, hidden,
          gate_cap, up_cap);
    });
  });
}

sycl::event launch_moe_w3a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  const int sk = auto_split_k_124(split_k, inter / W3A16MoeTrait::kGroup, false);
  return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
    return launch_moe_w3a16_down_accum_impl<sk_c.value>(q, x_mid, experts_qw, experts_sc,
                                                        active_expert_ids, active_expert_weights, y,
                                                        num_active, hidden, inter, residual_add);
  });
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
  if (num_groups > 128) {
    return dispatch_bool(use_softcap, [&](auto softcap_c) {
      return launch_moe_w3a16_gate_up_swiglu_xmx_impl<softcap_c.value>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
    });
  }

  const int num_kg = hidden / W3A16MoeTrait::kGroup;
  const int sk = ((num_kg % 8) == 0) ? 8 : (((num_kg % 4) == 0) ? 4 : 1);
  return dispatch_bool(use_softcap, [&](auto softcap_c) {
    return dispatch_sk_1_4_8(sk, [&](auto sk_c) {
      return launch_moe_w3a16_gate_up_swiglu_grouped_impl<sk_c.value, softcap_c.value>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    });
  });
}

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
      const int num_kg = inter / W3A16MoeTrait::kGroup;
      const int sk = ((num_kg % 4) == 0 && num_kg >= 8) ? 4 : ((num_kg >= 4) ? 2 : 1);
      dispatch_sk_1_2_4(sk, [&](auto sk_c) {
        launch_moe_w3a16_down_grouped_stage1<sk_c.value>(
            q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_pair_ids,
            group_tok_wts, pair_out_half, num_groups, hidden, inter);
        return sycl::event{};
      });
    }
  }

  return launch_moe_w3a16_down_reduce_stage2(q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, y, m,
                                             top_k, hidden, residual_add);
}

}  // namespace xedeek::kernels
