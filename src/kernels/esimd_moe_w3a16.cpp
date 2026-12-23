#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_moe_dispatch.hpp"

namespace xedeek::kernels::moe_slots_v1_abi {

using namespace moe_detail;

namespace {

XEDEEK_DEFINE_MOE_M1_LAUNCHERS(W3A16MoeTrait, launch_moe_w3a16_gate_up_swiglu_impl,
                               launch_moe_w3a16_down_accum_impl)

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

XEDEEK_DEFINE_MOE_GROUPED_LAUNCHERS(W3A16MoeTrait, launch_moe_w3a16_gate_up_swiglu_xmx_impl,
                                    launch_moe_w3a16_down_grouped_stage1,
                                    launch_moe_w3a16_down_grouped_xmx_stage1,
                                    launch_moe_w3a16_down_reduce_stage2)

}  // namespace

void anchor_moe_w3a16_kernels(void (**out)()) {
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<1, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<4, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<8, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<1, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<4, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_impl<8, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_accum_impl<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_xmx_impl<false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_xmx_impl<true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, false>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<1, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<4, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_gate_up_swiglu_grouped_impl<8, true>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_xmx_stage1);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<1>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<2>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_grouped_stage1<4>);
  *out++ = reinterpret_cast<void (*)()>(&launch_moe_w3a16_down_reduce_stage2);
}

}  // namespace xedeek::kernels::moe_slots_v1_abi
