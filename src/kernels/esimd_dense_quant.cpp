#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_dense_quant_common.hpp"

namespace xedeek::kernels {

template <typename Policy, int SPLIT_K>
inline sycl::event launch_dense_quant_gemv_slm(sycl::queue& q,
                                               const ::xedeek::DenseQuantLinearParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          dense_quant::dense_gemv_slm_body<Policy, SPLIT_K>(item, p);
                        });
}

template <typename Policy, int MB, int SPLIT_K>
inline sycl::event launch_dense_quant_dpas_verify_slm(sycl::queue& q,
                                                      const ::xedeek::DenseQuantLinearParams& p) {
  static_assert(MB == 4 || MB == 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          dense_quant::dense_dpas_verify_slm_body<Policy, MB, SPLIT_K>(item, p);
                        });
}

template <typename Policy>
inline sycl::event launch_dense_quant_dpas_prefill(sycl::queue& q,
                                                   const ::xedeek::DenseQuantLinearParams& p) {
  if constexpr (std::is_same_v<Policy, dense_quant::MxFp8G32Policy>) {
    const int total_wgs = ((p.m + 127) / 128) * ((p.num_n_tiles + 7) / 8);
    return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(total_wgs), 32u),
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                            dense_quant::dense_dpas_prefill_128x128_mxfp8(item, p);
                          });
  } else {
    const int m_blocks = (p.m + 7) / 8;
    const int n_wgs = (p.num_n_tiles + 15) / 16;
    return q.parallel_for(esimd_lsc::nd_range_2d(static_cast<size_t>(m_blocks),
                                                 static_cast<size_t>(n_wgs) * 16u, 1u, 16u),
                          [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                            dense_quant::dense_dpas_prefill_body<Policy>(item, p);
                          });
  }
}

template <typename Policy>
inline sycl::event launch_dense_quant_gate_up_dpas(sycl::queue& q,
                                                   const ::xedeek::DenseQuantLinearParams& p) {
  const int m_blocks = (p.m + 7) / 8;
  const int n_wgs = (p.num_n_tiles + 15) / 16;
  return q.parallel_for(esimd_lsc::nd_range_2d(static_cast<size_t>(m_blocks),
                                               static_cast<size_t>(n_wgs) * 16u, 1u, 16u),
                        [p](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          dense_quant::dense_gate_up_dpas_body<Policy>(item, p);
                        });
}

template <typename Policy, int SPLIT_K>
inline sycl::event launch_dense_quant_gate_up_silu_slm(sycl::queue& q,
                                                       const ::xedeek::DenseQuantLinearParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int n_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(
      esimd_lsc::nd_range_2d(static_cast<size_t>(p.m), static_cast<size_t>(n_wgs) * kLocal, 1u,
                             static_cast<size_t>(kLocal)),
      [p](sycl::nd_item<2> item)
          SYCL_ESIMD_KERNEL { dense_quant::dense_gate_up_silu_body<Policy, SPLIT_K>(item, p); });
}

template <typename Policy, int SK_HI>
inline void anchor_dense_quant_policy(void (**&out)()) {
  for_each_c<1, SK_HI>([&](auto sk) {
    anchor_fns(out, &launch_dense_quant_gemv_slm<Policy, sk>,
               &launch_dense_quant_gate_up_silu_slm<Policy, sk>);
  });
  for_each_c<4, 8>([&](auto mb) {
    for_each_c<1, SK_HI>(
        [&](auto sk) { anchor_fns(out, &launch_dense_quant_dpas_verify_slm<Policy, mb, sk>); });
  });
  anchor_fns(out, &launch_dense_quant_dpas_prefill<Policy>,
             &launch_dense_quant_gate_up_dpas<Policy>);
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp8_gate_up_swiglu_impl(sycl::queue& q,
                                                        const ::xedeek::MoeM1GateUpParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8);
  constexpr int kWgTiles = 16 / SPLIT_K;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>((p.total_tiles + kWgTiles - 1) / kWgTiles), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_detail::moe_gate_up_swiglu_kernel<dense_quant::MxFp8MoeTrait, SPLIT_K, kWgTiles>(
            item, p.num_tiles, p.total_tiles, p.active_expert_ids, p.num_k_groups, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,
            static_cast<sycl::half*>(p.out_mid), p.inter);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp8_down_accum_impl(sycl::queue& q,
                                                    const ::xedeek::MoeM1DownAccumParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2);
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>((p.num_n_tiles + kWgTiles - 1) / kWgTiles), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_detail::moe_down_accum_kernel<dense_quant::MxFp8MoeTrait, SPLIT_K>(
            item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,
            p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter, p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<const sycl::half*>(p.residual_add), static_cast<sycl::half*>(p.y));
      });
}

inline sycl::event launch_moe_mxfp8_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dense_quant::moe_mxfp8_grouped_xmx_body<true>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.group_tok_ids,
            p.group_pair_ids, nullptr, p.num_tiles, p.num_k_groups, p.group_stride, p.inter,
            p.hidden, static_cast<const sycl::half*>(p.x), p.experts_qw, p.expert_qw_stride,
            static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<sycl::half*>(p.out_mid), p.act_p0, p.act_p1);
      });
}

inline sycl::event launch_moe_mxfp8_down_grouped_xmx_stage1(
    sycl::queue& q, const ::xedeek::MoeGroupedDownStage1Params& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dense_quant::moe_mxfp8_grouped_xmx_body<false>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.group_pair_ids,
            p.group_pair_ids, p.group_tok_wts, p.num_n_tiles, p.num_k_groups, p.group_stride,
            p.hidden, p.inter, static_cast<const sycl::half*>(p.x_mid), p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<sycl::half*>(p.pair_out_half), 0.0f, 0.0f);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp8_gate_up_swiglu_grouped_verify(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dense_quant::moe_mxfp8_grouped_verify_body<true, SPLIT_K>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.group_tok_ids,
            p.group_pair_ids, nullptr, p.num_tiles, p.num_k_groups, p.group_stride, p.inter,
            p.hidden, static_cast<const sycl::half*>(p.x), p.experts_qw, p.expert_qw_stride,
            static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<sycl::half*>(p.out_mid), p.act_p0, p.act_p1);
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_mxfp8_down_grouped_verify_stage1(
    sycl::queue& q, const ::xedeek::MoeGroupedDownStage1Params& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        dense_quant::moe_mxfp8_grouped_verify_body<false, SPLIT_K>(
            item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.group_pair_ids,
            p.group_pair_ids, p.group_tok_wts, p.num_n_tiles, p.num_k_groups, p.group_stride,
            p.hidden, p.inter, static_cast<const sycl::half*>(p.x_mid), p.experts_qw,
            p.expert_qw_stride, static_cast<const uint8_t*>(p.experts_sc), p.expert_sc_stride,
            static_cast<sycl::half*>(p.pair_out_half), 0.0f, 0.0f);
      });
}

void anchor_dense_quant_kernels(void (**out)()) {
  anchor_dense_quant_policy<dense_quant::MxFp8G32Policy, 8>(out);
  anchor_dense_quant_policy<dense_quant::Q6KPolicy, 4>(out);
  anchor_dense_quant_policy<dense_quant::Q5KPolicy, 4>(out);
  anchor_fns(out, &launch_moe_mxfp8_gate_up_swiglu_impl<1>,
             &launch_moe_mxfp8_gate_up_swiglu_impl<8>, &launch_moe_mxfp8_down_accum_impl<1>,
             &launch_moe_mxfp8_down_accum_impl<2>, &launch_moe_mxfp8_gate_up_swiglu_grouped_xmx,
             &launch_moe_mxfp8_down_grouped_xmx_stage1,
             &launch_moe_mxfp8_gate_up_swiglu_grouped_verify<8>,
             &launch_moe_mxfp8_down_grouped_verify_stage1<4>);
}

}  // namespace xedeek::kernels
