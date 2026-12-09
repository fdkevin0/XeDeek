#include "kernels/esimd_moe_w4a16.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_common.hpp"

namespace xedeek::kernels {

using namespace moe_detail;

namespace {

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_gate_up_swiglu_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* experts_qw,
                                                  const sycl::half* experts_sc,
                                                  const int32_t* active_expert_ids,
                                                  sycl::half* out_mid, int num_active, int inter,
                                                  int hidden, float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8,
                "MoE gate_up SPLIT_K must be 1, 2, 4, or 8");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SOFTCAP) {
          moe_gate_up_swiglu_kernel<W4A16MoeTrait, SPLIT_K, true>(
              item, num_tiles, total_tiles, active_expert_ids, num_k_groups, experts_qw,
              expert_qw_stride, experts_sc, expert_sc_stride, x, gate_cap, up_cap, out_mid, inter);
        } else {
          moe_gate_up_swiglu_kernel<W4A16MoeTrait, SPLIT_K, false>(
              item, num_tiles, total_tiles, active_expert_ids, num_k_groups, experts_qw,
              expert_qw_stride, experts_sc, expert_sc_stride, x, 0.0f, 0.0f, out_mid, inter);
        }
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_down_accum_impl(sycl::queue& q, const sycl::half* x_mid,
                                              const uint32_t* experts_qw,
                                              const sycl::half* experts_sc,
                                              const int32_t* active_expert_ids,
                                              const float* active_expert_weights, sycl::half* y,
                                              int num_active, int hidden, int inter,
                                              const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_accum SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_down_accum_kernel<W4A16MoeTrait, SPLIT_K>(
                              item, num_k_groups, num_n_tiles, num_active, active_expert_ids,
                              active_expert_weights, x_mid, inter, experts_qw, expert_qw_stride,
                              experts_sc, expert_sc_stride, residual_add, y);
                        });
}

template <int SPLIT_K>
inline sycl::event launch_moe_down_accum_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* x_hc, const float* mlp_post,
    const sycl::half* shared_out, const float* sh_post, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_active, int hidden,
    int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_accum_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr int kShSlots = 4;
  constexpr uint32_t kMoeSlmBytes = static_cast<uint32_t>(kLocal) * kTileN * sizeof(float);
  constexpr uint32_t kShSlmBytes =
      static_cast<uint32_t>(kWgTiles * kShSlots) * kTileN * sizeof(float);
  constexpr uint32_t kSlmBytes = kMoeSlmBytes + kShSlmBytes;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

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

        esimd::simd<float, kTileN> acc[1] = {moe_down_m1_accum_loop<W4A16MoeTrait, SPLIT_K>(
            nt, e_tid, s, num_k_groups, num_n_tiles, num_active, active_expert_ids,
            active_expert_weights, x_mid, inter, experts_qw, expert_qw_stride, experts_sc,
            expert_sc_stride)};

        moe_w4a16_folded_shared_dn_hc_epilogue<1, SPLIT_K>(
            lid, local_nt, rem, nt, num_n_tiles, num_k_groups, inter, acc, shared_mid, shared_dn_qw,
            shared_dn_sc, sh_post, mlp_post, 0, shared_out, 0, hidden, x_hc);
      });
}

}  // namespace

sycl::event launch_moe_w4a16_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw,
                                            const sycl::half* experts_sc,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int sk = auto_split_k_148(split_k, hidden / W4A16MoeTrait::kGroup);
  const bool use_softcap = (gate_cap > 0.0f) || (up_cap > 0.0f);
  return dispatch_bool(use_softcap, [&](auto softcap_c) {
    return dispatch_sk_1_4_8(sk, [&](auto sk_c) {
      return launch_moe_gate_up_swiglu_impl<sk_c.value, softcap_c.value>(
          q, x, experts_qw, experts_sc, active_expert_ids, out_mid, num_active, inter, hidden,
          gate_cap, up_cap);
    });
  });
}

sycl::event launch_moe_w4a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  const int sk = auto_split_k_124(split_k, inter / W4A16MoeTrait::kGroup, false);
  return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
    return launch_moe_down_accum_impl<sk_c.value>(q, x_mid, experts_qw, experts_sc,
                                                  active_expert_ids, active_expert_weights, y,
                                                  num_active, hidden, inter, residual_add);
  });
}

sycl::event launch_moe_w4a16_down_accum_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* x_hc, const float* mlp_post,
    const sycl::half* shared_out, const float* sh_post, int num_active, int hidden, int inter,
    int split_k, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc) {
  const int sk = auto_split_k_124(split_k, inter / W4A16MoeTrait::kGroup, false);
  return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
    return launch_moe_down_accum_hc_inject_impl<sk_c.value>(
        q, x_mid, experts_qw, experts_sc, active_expert_ids, active_expert_weights, x_hc, mlp_post,
        shared_out, sh_post, shared_mid, shared_dn_qw, shared_dn_sc, num_active, hidden, inter);
  });
}

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_gate_up_swiglu_grouped_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                "Grouped W4A16 gate_up SPLIT_K must be 1, 4, or 8");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int wgs_per_group = (num_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K >= 4) {
          if constexpr (SOFTCAP) {
            moe_gate_up_swiglu_grouped_kernel<W4A16MoeTrait, SPLIT_K, true>(
                item, wgs_per_group, group_slots, group_tok_cnt, num_groups, x, experts_qw,
                expert_qw_stride, experts_sc, expert_sc_stride, group_tok_ids, group_pair_ids,
                out_mid, num_tiles, num_k_groups, inter, hidden, gate_cap, up_cap);
          } else {
            moe_gate_up_swiglu_grouped_kernel<W4A16MoeTrait, SPLIT_K, false>(
                item, wgs_per_group, group_slots, group_tok_cnt, num_groups, x, experts_qw,
                expert_qw_stride, experts_sc, expert_sc_stride, group_tok_ids, group_pair_ids,
                out_mid, num_tiles, num_k_groups, inter, hidden, 0.0f, 0.0f);
          }
        } else {
          // Preserve exact baseline capture order for SPLIT_K == 1 (no num_groups capture).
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
          if constexpr (SOFTCAP) {
            const float gc = gate_cap;
            const float uc = up_cap;
            sycl::half* om = out_mid;
            const int it = inter;
            moe_gate_up_swiglu_grouped_kernel<W4A16MoeTrait, SPLIT_K, true>(
                item, wpg, gs, gtc, 0, x, eqw, eqs, esc, ess, gt_ids, gpi, om, nt, nkg, it, hidden,
                gc, uc);
          } else {
            sycl::half* om = out_mid;
            const int it = inter;
            moe_gate_up_swiglu_grouped_kernel<W4A16MoeTrait, SPLIT_K, false>(
                item, wpg, gs, gtc, 0, x, eqw, eqs, esc, ess, gt_ids, gpi, om, nt, nkg, it, hidden,
                0.0f, 0.0f);
          }
        }
      });
}

template <bool SOFTCAP>
inline sycl::event launch_moe_w4a16_gate_up_swiglu_xmx_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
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
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          if constexpr (SOFTCAP) {
                            moe_gate_up_swiglu_xmx_kernel<W4A16MoeTrait, true>(
                                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                                num_groups, x, experts_qw, expert_qw_stride, experts_sc,
                                expert_sc_stride, group_tok_ids, group_pair_ids, out_mid,
                                group_stride, num_tiles, num_k_groups, inter, hidden, gate_cap,
                                up_cap);
                          } else {
                            moe_gate_up_swiglu_xmx_kernel<W4A16MoeTrait, false>(
                                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                                num_groups, x, experts_qw, expert_qw_stride, experts_sc,
                                expert_sc_stride, group_tok_ids, group_pair_ids, out_mid,
                                group_stride, num_tiles, num_k_groups, inter, hidden, 0.0f, 0.0f);
                          }
                        });
}

sycl::event launch_moe_w4a16_gate_up_swiglu_grouped(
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
      return launch_moe_w4a16_gate_up_swiglu_xmx_impl<softcap_c.value>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, 8, inter, hidden, gate_cap, up_cap);
    });
  }

  const int num_kg = hidden / W4A16MoeTrait::kGroup;
  const int sk = ((num_kg % 8) == 0) ? 8 : (((num_kg % 4) == 0) ? 4 : 1);
  return dispatch_bool(use_softcap, [&](auto softcap_c) {
    return dispatch_sk_1_4_8(sk, [&](auto sk_c) {
      return launch_moe_gate_up_swiglu_grouped_impl<sk_c.value, softcap_c.value>(
          q, x, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
          out_mid, num_groups, inter, hidden, gate_cap, up_cap);
    });
  });
}

template <int SPLIT_K>
inline void launch_moe_w4a16_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int hidden, int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 5,
                "Grouped W4A16 down Stage 1 SPLIT_K must be 1, 2, 4, or 5");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_group = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                   sycl::range<1>(kLocal)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   moe_down_grouped_stage1_kernel<W4A16MoeTrait, SPLIT_K>(
                       item, wgs_per_group, group_slots, group_tok_cnt, num_n_tiles, experts_qw,
                       expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups, group_pair_ids,
                       group_tok_wts, x_mid, inter, pair_out_half, hidden);
                 });
}

inline void launch_moe_w4a16_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kWgTiles = 16;
  constexpr int kLocal = 16;

  const int num_n_tiles = hidden / kTileN;
  const int wgs_per_bundle = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int m_chunks = (group_stride > 32) ? ((group_stride + 31) / 32) : 1;
  const int k_merge = (group_stride > 16) ? 1 : (group_stride > 8) ? 2 : 4;
  const int num_wgs = num_groups * m_chunks * wgs_per_bundle;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                   sycl::range<1>(kLocal)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   moe_down_grouped_xmx_stage1_kernel<W4A16MoeTrait>(
                       item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,
                       num_groups, num_n_tiles, group_pair_ids, group_stride, inter, experts_qw,
                       expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups, x_mid,
                       group_tok_wts, pair_out_half, hidden);
                 });
}

inline sycl::event launch_moe_w4a16_down_reduce_stage2(sycl::queue& q,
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

  constexpr int kTileN = W4A16MoeTrait::kTileN;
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

sycl::event launch_moe_w4a16_down_grouped_accum(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, float* pair_out_scratch, sycl::half* y, int m, int top_k,
    int num_groups, int hidden, int inter, const sycl::half* residual_add) {
  auto* pair_out_half = reinterpret_cast<sycl::half*>(pair_out_scratch);

  if (num_groups > 0) {
    if (m > 8) {
      launch_moe_w4a16_down_grouped_xmx_stage1(q, x_mid, experts_qw, experts_sc, group_slots,
                                               group_tok_cnt, group_pair_ids, group_tok_wts,
                                               pair_out_half, num_groups, 8, hidden, inter);
    } else {
      const int num_kg = inter / W4A16MoeTrait::kGroup;
      const int sk = ((num_kg % 4) == 0 && num_kg >= 8) ? 4
                     : ((num_kg % 5) == 0)              ? 5
                     : (num_kg >= 4)                    ? 2
                                                        : 1;
      auto run_s1 = [&](auto sk_c) {
        launch_moe_w4a16_down_grouped_stage1<sk_c.value>(
            q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_pair_ids,
            group_tok_wts, pair_out_half, num_groups, hidden, inter);
      };
      if (sk == 4)
        run_s1(std::integral_constant<int, 4>{});
      else if (sk == 5)
        run_s1(std::integral_constant<int, 5>{});
      else if (sk == 2)
        run_s1(std::integral_constant<int, 2>{});
      else
        run_s1(std::integral_constant<int, 1>{});
    }
  }

  return launch_moe_w4a16_down_reduce_stage2(q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, y, m,
                                             top_k, hidden, residual_add);
}

template <int VEC_W, int LOCAL_W>
inline sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_impl(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const sycl::half* shared_out, const float* sh_post, int sh_post_stride, int m, int top_k,
    int hidden) {
  const int num_vec_tiles = hidden / VEC_W;
  const int red_wgs = (num_vec_tiles + LOCAL_W - 1) / LOCAL_W;
  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * LOCAL_W),
          sycl::range<2>(1, LOCAL_W)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        moe_down_reduce_stage2_hc_inject_kernel<VEC_W>(
            item, num_vec_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k, pair_out_half, hidden,
            mlp_post, mlp_post_stride, shared_out, sh_post, sh_post_stride, x_hc);
      });
}

sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const sycl::half* shared_out, const float* sh_post, int sh_post_stride, int m, int top_k,
    int hidden) {
  if ((hidden % 64) == 0) {
    return launch_moe_w4a16_down_reduce_stage2_hc_inject_impl<64, 8>(
        q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, x_hc, mlp_post, mlp_post_stride,
        shared_out, sh_post, sh_post_stride, m, top_k, hidden);
  }
  return launch_moe_w4a16_down_reduce_stage2_hc_inject_impl<16, 16>(
      q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, x_hc, mlp_post, mlp_post_stride, shared_out,
      sh_post, sh_post_stride, m, top_k, hidden);
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const float* sh_post, int sh_post_stride, int m, int top_k, int hidden, int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "Stage2 shared_dn SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes = (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * 4u * 64u : 0u;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;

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
        const bool valid_tile = (nt < num_n_tiles);

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

        esimd::simd<float, 4 * kTileN> sp = 0.0f;
        if (valid_tile && kg_begin < kg_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kTileN;
          const int eff_m = (m >= 4) ? 4 : m;
          dispatch_down_range_bn<W4A16MoeTrait>(
              eff_m, shared_mid, inter, 0, (m > 1) ? 1 : 0, (m > 2) ? 2 : 0, (m > 3) ? 3 : 0,
              shared_dn_qw, shared_dn_sc, tile_w_base, tile_s_base, kg_begin, kg_end, sp);
        }

        auto reduce_and_inject_tok =
            [&](int r, const esimd::simd<float, kTileN>& sh_v) SYCL_ESIMD_FUNCTION {
              const int col = nt * kTileN;
              const int32_t* thc = tok_hot_cnt;
              const int32_t* thp = tok_hot_pair_ids;
              const int tk = top_k;
              const esimd::simd<float, kTileN> moe_sum =
                  reduce_tok_hot_pairs<kTileN, true>(pair_out_half, thc, thp, r, tk, hidden, col);
              const size_t h_stride = static_cast<size_t>(hidden);
              const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
                  mlp_post + static_cast<size_t>(r) * static_cast<size_t>(mlp_post_stride),
                  kMetaProps);
              const esimd::simd<float, 4> sp_w = esimd::block_load<float, 4>(
                  sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride),
                  kMetaProps);
              hc4_dual_inject_vec<kTileN>(x_hc + static_cast<size_t>(r) * h_stride * 4u + col,
                                          h_stride, mp, moe_sum, true, sp_w, sh_v);
            };

        slm_reduce_rows_splitk<4, SPLIT_K>(
            lid, local_nt, s, valid_tile, m, false,
            [&](int r) SYCL_ESIMD_FUNCTION
            __attribute__((always_inline)) { return sp.select<kTileN, 1>(r * kTileN); },
            reduce_and_inject_tok);
      });
}

sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const float* sh_post, int sh_post_stride, int m, int top_k, int hidden, int inter,
    int split_k) {
  const int sk = auto_split_k_124(split_k, inter / W4A16MoeTrait::kGroup, true);
  return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
    return launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl<sk_c.value>(
        q, pair_out_half, tok_hot_cnt, tok_hot_pair_ids, shared_mid, shared_dn_qw, shared_dn_sc,
        x_hc, mlp_post, mlp_post_stride, sh_post, sh_post_stride, m, top_k, hidden, inter);
  });
}

template <int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_m2_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_m2_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_w4a16_down_mtile_hc_inject_kernel<2, SPLIT_K>(
                              item, num_k_groups, num_n_tiles, num_groups, group_slots,
                              group_tok_cnt, experts_qw, expert_qw_stride, experts_sc,
                              expert_sc_stride, group_pair_ids, group_tok_ids, group_tok_wts, x_mid,
                              inter, shared_mid, shared_dn_qw, shared_dn_sc, sh_post, mlp_post,
                              mlp_post_stride, shared_out, sh_post_stride, hidden, x_hc);
                        });
}

sycl::event launch_moe_w4a16_down_m2_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter, int split_k) {
  const int sk = auto_split_k_124(split_k, inter / W4A16MoeTrait::kGroup, true);
  return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
    return launch_moe_w4a16_down_m2_hc_inject_impl<sk_c.value>(
        q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post, sh_post_stride,
        shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
  });
}

template <int M_TILE, int SPLIT_K>
inline sycl::event launch_moe_w4a16_down_mb_hc_inject_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter) {
  static_assert(M_TILE == 3 || M_TILE == 4, "M_TILE must be 3 or 4");
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                "MoE down_mb_hc_inject SPLIT_K must be 1, 2, or 4");
  constexpr int kTileN = W4A16MoeTrait::kTileN;
  constexpr int kGroup = W4A16MoeTrait::kGroup;
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = inter / kGroup;
  const size_t expert_qw_stride = W4A16MoeTrait::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = W4A16MoeTrait::scale_f16_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_w4a16_down_mtile_hc_inject_kernel<M_TILE, SPLIT_K>(
                              item, num_k_groups, num_n_tiles, num_groups, group_slots,
                              group_tok_cnt, experts_qw, expert_qw_stride, experts_sc,
                              expert_sc_stride, group_pair_ids, group_tok_ids, group_tok_wts, x_mid,
                              inter, shared_mid, shared_dn_qw, shared_dn_sc, sh_post, mlp_post,
                              mlp_post_stride, shared_out, sh_post_stride, hidden, x_hc);
                        });
}

sycl::event launch_moe_w4a16_down_mb_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int m, int num_groups, int hidden,
    int inter, int split_k) {
  if (m == 2) {
    return launch_moe_w4a16_down_m2_hc_inject(
        q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids, group_pair_ids,
        group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post, sh_post_stride,
        shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter, split_k);
  }
  if (m != 3 && m != 4) {
    throw std::invalid_argument("launch_moe_w4a16_down_mb_hc_inject requires m in {2, 3, 4}");
  }
  const int sk = auto_split_k_124(split_k, inter / W4A16MoeTrait::kGroup, true);
  return dispatch_bool(m == 3, [&](auto is_m3) {
    constexpr int kM = is_m3.value ? 3 : 4;
    return dispatch_sk_1_2_4(sk, [&](auto sk_c) {
      return launch_moe_w4a16_down_mb_hc_inject_impl<kM, sk_c.value>(
          q, x_mid, experts_qw, experts_sc, group_slots, group_tok_cnt, group_tok_ids,
          group_pair_ids, group_tok_wts, x_hc, mlp_post, mlp_post_stride, shared_out, sh_post,
          sh_post_stride, shared_mid, shared_dn_qw, shared_dn_sc, num_groups, hidden, inter);
    });
  });
}

sycl::event launch_moe_build_hot_pack_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                          const float* d_routed_wts, const int32_t* d_k_eff,
                                          const int16_t* d_slot_table_layer, int32_t* d_hot_slots,
                                          float* d_hot_wts, int32_t* d_hot_cnt, int top_k) {
  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          if (top_k <= 0) {
                            if (d_hot_cnt != nullptr) {
                              d_hot_cnt[0] = 0;
                            }
                            return;
                          }
                          int k_eff = (d_k_eff != nullptr) ? d_k_eff[0] : top_k;
                          if (k_eff < 0) k_eff = 0;
                          if (k_eff > top_k) k_eff = top_k;

                          int32_t hot_cnt = 0;
                          for (int i = 0; i < k_eff; ++i) {
                            const int32_t eid = d_routed_ids[i];
                            if (eid >= 0) {
                              const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
                              if (slot >= 0) {
                                d_hot_slots[hot_cnt] = slot;
                                d_hot_wts[hot_cnt] = d_routed_wts[i];
                                ++hot_cnt;
                              }
                            }
                          }
                          for (int i = hot_cnt; i < top_k; ++i) {
                            d_hot_slots[i] = -1;
                            d_hot_wts[i] = 0.0f;
                          }
                          if (d_hot_cnt != nullptr) {
                            d_hot_cnt[0] = hot_cnt;
                          }
                        });
}

sycl::event launch_moe_build_batch_hot_meta_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                                const float* d_routed_wts, const int32_t* d_k_eff,
                                                const int16_t* d_slot_table_layer,
                                                DeviceHotBatchMeta* d_out_meta, int m, int top_k) {
  constexpr int kWg = 32;
  constexpr int kMaxM = DeviceHotBatchMeta::kMaxM;
  constexpr int kMaxTopK = DeviceHotBatchMeta::kMaxTopK;
  constexpr int kMaxGroups = DeviceHotBatchMeta::kMaxGroups;
  constexpr uint32_t kVec128Bytes = static_cast<uint32_t>(kMaxGroups) * sizeof(int32_t);
  constexpr uint32_t kGroupArrBytes = static_cast<uint32_t>(kMaxGroups * kMaxM) * sizeof(int32_t);

  constexpr uint32_t kSlmSlotsOff = 0u;
  constexpr uint32_t kSlmWtsOff = kSlmSlotsOff + kVec128Bytes;
  constexpr uint32_t kSlmLeaderOff = kSlmWtsOff + kVec128Bytes;
  constexpr uint32_t kSlmGSlotsOff = kSlmLeaderOff + kVec128Bytes;
  constexpr uint32_t kSlmGCntOff = kSlmGSlotsOff + kVec128Bytes;
  constexpr uint32_t kSlmTokCntOff = kSlmGCntOff + kVec128Bytes;
  constexpr uint32_t kSlmTokPairsOff = kSlmTokCntOff + 128u;
  constexpr uint32_t kSlmGTokIdsOff = kSlmTokPairsOff + kVec128Bytes;
  constexpr uint32_t kSlmGPairIdsOff = kSlmGTokIdsOff + kGroupArrBytes;
  constexpr uint32_t kSlmGWtsOff = kSlmGPairIdsOff + kGroupArrBytes;
  constexpr uint32_t kSlmBytes = kSlmGWtsOff + kGroupArrBytes;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        constexpr auto kSlmAlign4 = xedeek::esimd_lsc::kAlign4;

        const int lid = static_cast<int>(item.get_local_id(0));
        const int eff_m = (m < 0) ? 0 : ((m > kMaxM) ? kMaxM : m);
        const int eff_top_k = (top_k < 0) ? 0 : ((top_k > kMaxTopK) ? kMaxTopK : top_k);
        const int total_entries = eff_m * eff_top_k;

        if (lid < 4) {
          const uint32_t off128 = static_cast<uint32_t>(lid) * 128u;
          esimd::slm_block_store<int32_t, 32>(kSlmGSlotsOff + off128, esimd::simd<int32_t, 32>(-1));
          esimd::slm_block_store<int32_t, 32>(kSlmLeaderOff + off128, esimd::simd<int32_t, 32>(0));

          const int c = lid * 32;
          esimd::simd<int32_t, 32> s32(-1);
          esimd::simd<float, 32> w32(0.0f);
          if (c < total_entries && eff_top_k > 0) {
            const esimd::simd<uint32_t, 32> idx(static_cast<uint32_t>(c), 1u);
            auto valid_k = idx < static_cast<uint32_t>(total_entries);
            if (d_k_eff != nullptr) {
              const esimd::simd<uint32_t, 32> t_v = idx / static_cast<uint32_t>(eff_top_k);
              const esimd::simd<uint32_t, 32> k_v = idx - t_v * static_cast<uint32_t>(eff_top_k);
              esimd::simd<int32_t, 32> keff_v = esimd::gather<int32_t, 32>(
                  d_k_eff, t_v * static_cast<uint32_t>(sizeof(int32_t)), valid_k);
              keff_v = esimd::max<int32_t>(keff_v, esimd::simd<int32_t, 32>(0));
              keff_v = esimd::min<int32_t>(keff_v, esimd::simd<int32_t, 32>(eff_top_k));
              valid_k = valid_k & (k_v < keff_v.bit_cast_view<uint32_t>());
            }

            const esimd::simd<uint32_t, 32> byte_off = idx * static_cast<uint32_t>(sizeof(int32_t));
            esimd::simd<int32_t, 32> eids =
                esimd::gather<int32_t, 32>(d_routed_ids, byte_off, valid_k);
            w32 = esimd::gather<float, 32>(d_routed_wts, byte_off, valid_k);

            const auto valid_eid = valid_k & (eids >= 0);
            esimd::simd<uint32_t, 32> safe_eid = 0u;
            safe_eid.merge(eids.bit_cast_view<uint32_t>(), valid_eid);
            const esimd::simd<int16_t, 32> raw_slots = esimd::gather<int16_t, 32>(
                d_slot_table_layer, safe_eid * static_cast<uint32_t>(sizeof(int16_t)), valid_eid);
            s32.merge(esimd::simd<int32_t, 32>(raw_slots), valid_eid);
          }
          esimd::slm_block_store<int32_t, 32>(kSlmSlotsOff + off128, s32);
          esimd::slm_block_store<float, 32>(kSlmWtsOff + off128, w32);
        } else if (lid < 8) {
          esimd::slm_block_store<int32_t, 32>(kSlmGCntOff + static_cast<uint32_t>(lid - 4) * 128u,
                                              esimd::simd<int32_t, 32>(0));
        } else if (lid < 12) {
          esimd::slm_block_store<int32_t, 32>(
              kSlmTokPairsOff + static_cast<uint32_t>(lid - 8) * 128u, esimd::simd<int32_t, 32>(0));
        } else if (lid == 12) {
          esimd::slm_block_store<int32_t, kMaxM>(kSlmTokCntOff, esimd::simd<int32_t, kMaxM>(0));
        }
        esimd::barrier();

        auto popcnt_before = [](uint64_t lo, uint64_t hi, int idx) SYCL_ESIMD_FUNCTION -> int32_t {
          if (idx <= 0) return 0;
          if (idx < 64) return __builtin_popcountll(lo & ((1ull << idx) - 1ull));
          if (idx == 64) return __builtin_popcountll(lo);
          if (idx < 128) {
            return __builtin_popcountll(lo) +
                   __builtin_popcountll(hi & ((1ull << (idx - 64)) - 1ull));
          }
          return __builtin_popcountll(lo) + __builtin_popcountll(hi);
        };

        auto pack_eq = [&](const esimd::simd<int32_t, 32>& a0, const esimd::simd<int32_t, 32>& a1,
                           const esimd::simd<int32_t, 32>& a2, const esimd::simd<int32_t, 32>& a3,
                           int32_t val, uint64_t& lo, uint64_t& hi) SYCL_ESIMD_FUNCTION {
          lo = static_cast<uint64_t>(esimd::pack_mask(a0 == val)) |
               (static_cast<uint64_t>(esimd::pack_mask(a1 == val)) << 32);
          hi = (total_entries > 64) ? (static_cast<uint64_t>(esimd::pack_mask(a2 == val)) |
                                       (static_cast<uint64_t>(esimd::pack_mask(a3 == val)) << 32))
                                    : 0ull;
        };

        auto pack_ge = [&](uint32_t slm_base, int32_t thr, uint64_t& lo,
                           uint64_t& hi) SYCL_ESIMD_FUNCTION {
          const auto v0 = esimd::slm_block_load<int32_t, 32>(slm_base + 0u);
          const auto v1 = esimd::slm_block_load<int32_t, 32>(slm_base + 128u);
          lo = static_cast<uint64_t>(esimd::pack_mask(v0 >= thr)) |
               (static_cast<uint64_t>(esimd::pack_mask(v1 >= thr)) << 32);
          hi = (total_entries > 64)
                   ? (static_cast<uint64_t>(esimd::pack_mask(
                          esimd::slm_block_load<int32_t, 32>(slm_base + 256u) >= thr)) |
                      (static_cast<uint64_t>(esimd::pack_mask(
                           esimd::slm_block_load<int32_t, 32>(slm_base + 384u) >= thr))
                       << 32))
                   : 0ull;
        };

        auto slm_st_i32 = [](uint32_t off, int32_t v) SYCL_ESIMD_FUNCTION {
          esimd::slm_block_store<int32_t, 1>(off, esimd::simd<int32_t, 1>(v),
                                             xedeek::esimd_lsc::kAlign4);
        };

        auto load_slots4 = [](esimd::simd<int32_t, 32>& a0, esimd::simd<int32_t, 32>& a1,
                              esimd::simd<int32_t, 32>& a2, esimd::simd<int32_t, 32>& a3)
                               SYCL_ESIMD_FUNCTION {
                                 a0 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 0u);
                                 a1 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 128u);
                                 a2 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 256u);
                                 a3 = esimd::slm_block_load<int32_t, 32>(kSlmSlotsOff + 384u);
                               };

        if (total_entries > 0) {
          esimd::simd<int32_t, 32> s0, s1, s2, s3;
          load_slots4(s0, s1, s2, s3);
          for (int c = 0; c < total_entries; c += kWg) {
            const int i = c + lid;
            if (i < total_entries) {
              const uint32_t i_off = static_cast<uint32_t>(i) * sizeof(int32_t);
              const int32_t my_slot =
                  esimd::slm_block_load<int32_t, 1>(kSlmSlotsOff + i_off, kSlmAlign4)[0];
              if (my_slot >= 0) {
                uint64_t eq_lo = 0, eq_hi = 0;
                pack_eq(s0, s1, s2, s3, my_slot, eq_lo, eq_hi);
                const int32_t occ_rank = popcnt_before(eq_lo, eq_hi, i);
                if (occ_rank == 0)
                  slm_st_i32(kSlmLeaderOff + i_off, 1);
                else if (occ_rank >= kMaxM)
                  slm_st_i32(kSlmSlotsOff + i_off, -1);
              }
            }
          }
        }
        esimd::barrier();

        int32_t n_groups = 0;
        if (total_entries > 0 && eff_top_k > 0) {
          esimd::simd<int32_t, 32> s0, s1, s2, s3;
          load_slots4(s0, s1, s2, s3);
          uint64_t hm_lo = 0, hm_hi = 0, lm_lo = 0, lm_hi = 0;
          pack_ge(kSlmSlotsOff, 0, hm_lo, hm_hi);
          pack_ge(kSlmLeaderOff, 1, lm_lo, lm_hi);
          n_groups = popcnt_before(lm_lo, lm_hi, total_entries);

          if (lid < eff_m) {
            const int r0 = lid * eff_top_k;
            slm_st_i32(
                kSlmTokCntOff + static_cast<uint32_t>(lid) * sizeof(int32_t),
                popcnt_before(hm_lo, hm_hi, r0 + eff_top_k) - popcnt_before(hm_lo, hm_hi, r0));
          }

          for (int c = 0; c < total_entries; c += kWg) {
            const int i = c + lid;
            if (i < total_entries) {
              const uint32_t i_off = static_cast<uint32_t>(i) * sizeof(int32_t);
              const int32_t my_slot =
                  esimd::slm_block_load<int32_t, 1>(kSlmSlotsOff + i_off, kSlmAlign4)[0];
              if (my_slot >= 0) {
                uint64_t eq_lo = 0, eq_hi = 0;
                pack_eq(s0, s1, s2, s3, my_slot, eq_lo, eq_hi);
                const int first_i =
                    (eq_lo != 0ull) ? __builtin_ctzll(eq_lo) : (64 + __builtin_ctzll(eq_hi));
                const int32_t g = popcnt_before(lm_lo, lm_hi, first_i);
                const int32_t pos = popcnt_before(eq_lo, eq_hi, i);
                const int32_t pid = popcnt_before(hm_lo, hm_hi, i);
                const int32_t t = i / eff_top_k;
                const int32_t row_start = t * eff_top_k;
                const int32_t tok_hot_idx = pid - popcnt_before(hm_lo, hm_hi, row_start);

                if (first_i == i) {
                  const uint32_t g_off = static_cast<uint32_t>(g) * sizeof(int32_t);
                  slm_st_i32(kSlmGSlotsOff + g_off, my_slot);
                  slm_st_i32(kSlmGCntOff + g_off,
                             __builtin_popcountll(eq_lo) + __builtin_popcountll(eq_hi));
                }

                const float my_wt =
                    esimd::slm_block_load<float, 1>(kSlmWtsOff + i_off, kSlmAlign4)[0];
                const uint32_t gp_off = static_cast<uint32_t>(g * kMaxM + pos) * sizeof(int32_t);
                slm_st_i32(kSlmGTokIdsOff + gp_off, t);
                slm_st_i32(kSlmGPairIdsOff + gp_off, pid);
                esimd::slm_block_store<float, 1>(kSlmGWtsOff + gp_off, esimd::simd<float, 1>(my_wt),
                                                 kSlmAlign4);
                slm_st_i32(kSlmTokPairsOff +
                               static_cast<uint32_t>(row_start + tok_hot_idx) * sizeof(int32_t),
                           pid);
              }
            }
          }
        }
        esimd::barrier();

        const int active_g_elems = n_groups * kMaxM;
        const int c32 = lid * 32;
        if (c32 < active_g_elems) {
          const uint32_t byte_off = static_cast<uint32_t>(c32) * sizeof(int32_t);
          esimd::block_store<int32_t, 32>(
              d_out_meta->group_tok_ids + c32,
              esimd::slm_block_load<int32_t, 32>(kSlmGTokIdsOff + byte_off));
          esimd::block_store<int32_t, 32>(
              d_out_meta->group_pair_ids + c32,
              esimd::slm_block_load<int32_t, 32>(kSlmGPairIdsOff + byte_off));
          esimd::block_store<float, 32>(d_out_meta->group_tok_wts + c32,
                                        esimd::slm_block_load<float, 32>(kSlmGWtsOff + byte_off));
        }

        if (lid < 4) {
          esimd::block_store<int32_t, 32>(d_out_meta->group_slots + c32,
                                          esimd::slm_block_load<int32_t, 32>(
                                              kSlmGSlotsOff + static_cast<uint32_t>(lid) * 128u));
        } else if (lid < 8) {
          const int g_off = (lid - 4) * 32;
          esimd::block_store<int32_t, 32>(d_out_meta->group_tok_cnt + g_off,
                                          esimd::slm_block_load<int32_t, 32>(
                                              kSlmGCntOff + static_cast<uint32_t>(lid - 4) * 128u));
        } else if (lid < 12) {
          const int tp_off = (lid - 8) * 32;
          if (tp_off < total_entries) {
            esimd::block_store<int32_t, 32>(
                d_out_meta->tok_hot_pair_ids + tp_off,
                esimd::slm_block_load<int32_t, 32>(kSlmTokPairsOff +
                                                   static_cast<uint32_t>(lid - 8) * 128u));
          }
        } else if (lid == 12) {
          esimd::block_store<int32_t, kMaxM>(d_out_meta->tok_hot_cnt,
                                             esimd::slm_block_load<int32_t, kMaxM>(kSlmTokCntOff));
          esimd::block_store<int32_t, 1>(&d_out_meta->num_groups,
                                         esimd::simd<int32_t, 1>(n_groups));
        }
      });
}

sycl::event launch_moe_build_prefill_hot_meta_dev(
    sycl::queue& q, const int32_t* d_routed_ids, const float* d_routed_wts, const int32_t* d_k_eff,
    const int16_t* d_slot_table_layer, int32_t* group_slots, int32_t* group_tok_cnt,
    int32_t* group_tok_ids, int32_t* group_pair_ids, float* group_tok_wts, int32_t* tok_hot_cnt,
    int32_t* tok_hot_pair_ids, int m, int num_experts, int top_k, int max_groups_bound) {
  constexpr int kWg = 32;
  constexpr int kMaxExperts = 512;
  constexpr int kMaxM = 512;
  constexpr int kMaxTopK = 16;
  constexpr uint32_t kSlmExpCntOff = 0u;
  constexpr uint32_t kSlmExpGrpBaseOff = kSlmExpCntOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmExpCurOff = kSlmExpGrpBaseOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmTokPairBaseOff = kSlmExpCurOff + kMaxExperts * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kSlmTokPairBaseOff + kMaxM * sizeof(int32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kWg), sycl::range<1>(kWg)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int eff_m = (m < 0) ? 0 : ((m > kMaxM) ? kMaxM : m);
        const int eff_e =
            (num_experts < 0) ? 0 : ((num_experts > kMaxExperts) ? kMaxExperts : num_experts);
        const int eff_top_k = (top_k < 0) ? 0 : ((top_k > kMaxTopK) ? kMaxTopK : top_k);

        const uint32_t off16 = static_cast<uint32_t>(lid * 16) * sizeof(int32_t);
        esimd::slm_block_store<int32_t, 16>(kSlmExpCntOff + off16, esimd::simd<int32_t, 16>(0));
        esimd::slm_block_store<int32_t, 16>(kSlmExpCurOff + off16, esimd::simd<int32_t, 16>(0));
        esimd::slm_block_store<int32_t, 16>(kSlmTokPairBaseOff + off16,
                                            esimd::simd<int32_t, 16>(0));
        for (int g = lid; g < max_groups_bound; g += kWg) {
          group_slots[g] = -1;
          group_tok_cnt[g] = 0;
        }
        esimd::barrier();

        const esimd::simd_mask<1> m1(1);
        for (int t = lid; t < eff_m; t += kWg) {
          int k_eff = (d_k_eff != nullptr) ? d_k_eff[t] : eff_top_k;
          if (k_eff < 0) k_eff = 0;
          if (k_eff > eff_top_k) k_eff = eff_top_k;
          int32_t hot_cnt = 0;
          const int row = t * eff_top_k;
          for (int j = 0; j < k_eff; ++j) {
            const int32_t eid = d_routed_ids[row + j];
            if (eid >= 0 && eid < eff_e) {
              const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
              if (slot >= 0) {
                ++hot_cnt;
                esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(
                    esimd::simd<uint32_t, 1>(kSlmExpCntOff + static_cast<uint32_t>(eid) * 4u), m1);
              }
            }
          }
          tok_hot_cnt[t] = hot_cnt;
          esimd::slm_scalar_store<int32_t>(kSlmTokPairBaseOff + static_cast<uint32_t>(t) * 4u,
                                           hot_cnt);
        }
        esimd::barrier();

        if (lid == 0) {
          int32_t g_acc = 0;
          for (int e = 0; e < eff_e; ++e) {
            const uint32_t e_off = static_cast<uint32_t>(e) * 4u;
            const int32_t c = esimd::slm_scalar_load<int32_t>(kSlmExpCntOff + e_off);
            esimd::slm_scalar_store<int32_t>(kSlmExpGrpBaseOff + e_off, g_acc);
            if (c > 0) {
              g_acc += (c + 7) >> 3;
            }
          }
        } else if (lid == 1) {
          int32_t p_acc = 0;
          for (int t = 0; t < eff_m; ++t) {
            const uint32_t t_off = static_cast<uint32_t>(t) * 4u;
            const int32_t hc = esimd::slm_scalar_load<int32_t>(kSlmTokPairBaseOff + t_off);
            esimd::slm_scalar_store<int32_t>(kSlmTokPairBaseOff + t_off, p_acc);
            p_acc += hc;
          }
        }
        esimd::barrier();

        for (int e = lid; e < eff_e; e += kWg) {
          const uint32_t e_off = static_cast<uint32_t>(e) * 4u;
          const int32_t c = esimd::slm_scalar_load<int32_t>(kSlmExpCntOff + e_off);
          if (c > 0) {
            const int32_t slot = static_cast<int32_t>(d_slot_table_layer[e]);
            const int32_t gb = esimd::slm_scalar_load<int32_t>(kSlmExpGrpBaseOff + e_off);
            const int32_t ng = (c + 7) >> 3;
            for (int32_t gi = 0; gi < ng; ++gi) {
              const int32_t g = gb + gi;
              if (g < max_groups_bound) {
                const int32_t rem = c - gi * 8;
                group_slots[g] = slot;
                group_tok_cnt[g] = (rem < 8) ? rem : 8;
              }
            }
          }
        }

        for (int t = lid; t < eff_m; t += kWg) {
          int32_t pid =
              esimd::slm_scalar_load<int32_t>(kSlmTokPairBaseOff + static_cast<uint32_t>(t) * 4u);
          int k_eff = (d_k_eff != nullptr) ? d_k_eff[t] : eff_top_k;
          if (k_eff < 0) k_eff = 0;
          if (k_eff > eff_top_k) k_eff = eff_top_k;
          int32_t hc = 0;
          const int row = t * eff_top_k;
          for (int j = 0; j < k_eff; ++j) {
            const int32_t eid = d_routed_ids[row + j];
            if (eid < 0 || eid >= eff_e) continue;
            const int32_t slot = static_cast<int32_t>(d_slot_table_layer[eid]);
            if (slot < 0) continue;
            const float wt = d_routed_wts[row + j];
            const uint32_t e_off = static_cast<uint32_t>(eid) * 4u;
            const int32_t pos_in_e = esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(
                esimd::simd<uint32_t, 1>(kSlmExpCurOff + e_off), m1)[0];
            const int32_t g =
                esimd::slm_scalar_load<int32_t>(kSlmExpGrpBaseOff + e_off) + (pos_in_e >> 3);
            const int32_t in_g = pos_in_e & 7;
            if (g < max_groups_bound) {
              const size_t goff = static_cast<size_t>(g) * 8u + static_cast<size_t>(in_g);
              group_tok_ids[goff] = t;
              group_pair_ids[goff] = pid;
              group_tok_wts[goff] = wt;
              tok_hot_pair_ids[t * kMaxTopK + hc] = pid;
              ++hc;
              ++pid;
            }
          }
        }
      });
}

}  // namespace xedeek::kernels
