#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lowbit_common.hpp"

namespace xedeek::kernels::moe_slots_v1_abi {

template <typename Policy, int SPLIT_K>
inline sycl::event launch_moe_lowbit_gate_up_swiglu(sycl::queue& q,
                                                    const ::xedeek::MoeLowBitM1Params& p) {
  const int wg = 16 / SPLIT_K;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>((p.total_tiles + wg - 1) / wg), 16u),
      [p](sycl::nd_item<1> it)
          SYCL_ESIMD_KERNEL { lowbit::moe_lowbit_m1_gate_up_body<Policy, SPLIT_K>(it, p); });
}

template <typename Policy, int SPLIT_K>
inline sycl::event launch_moe_lowbit_down_accum(sycl::queue& q,
                                                const ::xedeek::MoeLowBitM1Params& p) {
  const int wg = (SPLIT_K == 1) ? 2 : 1;
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>((p.num_n_tiles + wg - 1) / wg), 16u),
      [p](sycl::nd_item<1> it)
          SYCL_ESIMD_KERNEL { lowbit::moe_lowbit_m1_down_accum_body<Policy, SPLIT_K>(it, p); });
}

template <typename Policy>
inline sycl::event launch_moe_lowbit_gate_up_grouped_xmx(
    sycl::queue& q, const ::xedeek::MoeLowBitGroupedParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> it)
          SYCL_ESIMD_KERNEL { lowbit::moe_lowbit_grouped_xmx_body<Policy, true>(it, p); });
}

template <typename Policy>
inline sycl::event launch_moe_lowbit_down_grouped_xmx_stage1(
    sycl::queue& q, const ::xedeek::MoeLowBitGroupedParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> it)
          SYCL_ESIMD_KERNEL { lowbit::moe_lowbit_grouped_xmx_body<Policy, false>(it, p); });
}

template <typename Policy, int SPLIT_K>
inline sycl::event launch_moe_lowbit_gate_up_grouped_verify(
    sycl::queue& q, const ::xedeek::MoeLowBitGroupedParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        lowbit::moe_lowbit_grouped_verify_body<Policy, true, SPLIT_K>(it, p);
      });
}

template <typename Policy, int SPLIT_K>
inline sycl::event launch_moe_lowbit_down_grouped_verify_stage1(
    sycl::queue& q, const ::xedeek::MoeLowBitGroupedParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups * p.wgs_per_group), 16u),
      [p](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        lowbit::moe_lowbit_grouped_verify_body<Policy, false, SPLIT_K>(it, p);
      });
}

template <typename Policy>
inline void anchor_moe_lowbit_policy(void (**&out)()) {
  anchor_fns(out, &launch_moe_lowbit_gate_up_swiglu<Policy, 1>,
             &launch_moe_lowbit_gate_up_swiglu<Policy, 8>, &launch_moe_lowbit_down_accum<Policy, 1>,
             &launch_moe_lowbit_down_accum<Policy, 2>,
             &launch_moe_lowbit_gate_up_grouped_xmx<Policy>,
             &launch_moe_lowbit_down_grouped_xmx_stage1<Policy>,
             &launch_moe_lowbit_gate_up_grouped_verify<Policy, 8>,
             &launch_moe_lowbit_down_grouped_verify_stage1<Policy, 2>);
}

void anchor_moe_lowbit_kernels(void (**out)()) {
  anchor_moe_lowbit_policy<lowbit::Iq4XsPolicy>(out);
  anchor_moe_lowbit_policy<lowbit::Q3KPolicy>(out);
  anchor_moe_lowbit_policy<lowbit::Iq3XxsPolicy>(out);
  anchor_moe_lowbit_policy<lowbit::Iq3SPolicy>(out);
  anchor_moe_lowbit_policy<lowbit::Q2KPolicy>(out);
  anchor_moe_lowbit_policy<lowbit::Iq2Policy>(out);
}

}  // namespace xedeek::kernels::moe_slots_v1_abi
