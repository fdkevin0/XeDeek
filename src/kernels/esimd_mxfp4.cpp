#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_fp4_common.hpp"

namespace xedeek::kernels {

namespace {

XEDEEK_DEFINE_FP4_MOE_CORE_LAUNCHERS(mxfp4, MxFp4Policy,
                                     SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4,
                                     const sycl::half* experts_bias, nullptr, experts_bias)

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp4_up_relu2_impl(sycl::queue& q, const sycl::half* x,
                                                  const uint32_t* experts_qw,
                                                  const uint8_t* experts_sc,
                                                  const int32_t* active_expert_ids,
                                                  sycl::half* out_mid, int num_active, int inter,
                                                  int hidden, float clamp_scale) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kWgTiles = fp4::MxFp4Policy::gu_wg_tiles(SPLIT_K), kLocal = kWgTiles * SPLIT_K;
  const auto p = fp4::make_moe_m1_gu_params<fp4::MxFp4Policy>(
      x, experts_qw, experts_sc, nullptr, nullptr, active_expert_ids, out_mid, num_active, inter,
      hidden, clamp_scale, 0.0f, true);
  const int num_wgs = (p.total_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::moe_fp4_up_relu2_body<fp4::MxFp4Policy, SPLIT_K>(item, p);
                        });
}

inline sycl::event launch_moe_mxfp4_up_relu2_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int group_stride, int inter,
    int hidden, float clamp_scale) {
  const auto p = fp4::make_moe_grp_gu_params<fp4::MxFp4Policy>(
      x, experts_qw, experts_sc, nullptr, nullptr, group_slots, group_tok_cnt, group_tok_ids,
      group_pair_ids, out_mid, num_groups, group_stride, inter, hidden, clamp_scale, 0.0f, true);
  const size_t n_wgs = static_cast<size_t>(num_groups) * p.wgs_per_group;
  return q.parallel_for(esimd_lsc::nd_range_1d(n_wgs, 16u),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::moe_fp4_grouped_gu_dispatch<fp4::MxFp4Policy, true>(item, p);
                        });
}

}  // namespace

void anchor_mxfp4_kernels(void (**out)()) {
  for_each_c<1, 4>([&](auto sk) {
    anchor_fns(out, &launch_moe_mxfp4_gate_up_swiglu_impl<sk>,
               &launch_moe_mxfp4_down_accum_impl<sk>, &launch_moe_mxfp4_up_relu2_impl<sk>);
  });
  anchor_fns(out, &launch_moe_mxfp4_gate_up_swiglu_grouped_xmx,
             &launch_moe_mxfp4_down_grouped_xmx_stage1, &launch_moe_mxfp4_up_relu2_grouped_xmx,
             &launch_moe_mxfp4_gate_up_swiglu_grouped_verify<8>,
             &launch_moe_mxfp4_up_relu2_grouped_verify<8>,
             &launch_moe_mxfp4_down_grouped_verify_stage1<4>);
}

sycl::event launch_gpt_oss_router_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const sycl::half* router_bias,
                                       int32_t* out_ids, float* out_wts, int num_experts,
                                       int hidden, int top_k, int m) {
  const int num_c32 = hidden / 32;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(m), 32u),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::gpt_oss_router_topk_body(item, x, router_w, router_bias, out_ids,
                                                        out_wts, num_experts, hidden, num_c32,
                                                        top_k);
                        });
}

}  // namespace xedeek::kernels
