#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lowbit_common.hpp"

namespace xedeek::kernels {

template <typename Policy, int SPLIT_K>
inline sycl::event launch_lowbit_dense_gemv_slm(sycl::queue& q,
                                                const ::xedeek::LowBitLinearParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8);
  const size_t wgs = static_cast<size_t>((p.num_n_tiles + (16 / SPLIT_K) - 1) / (16 / SPLIT_K));
  return q.parallel_for(esimd_lsc::nd_range_1d(wgs, 16u),
                        [p](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                          lowbit::lowbit_dense_gemv_slm_body<Policy, SPLIT_K>(it, p);
                        });
}

template <typename Policy, int MB, int SPLIT_K>
inline sycl::event launch_lowbit_dense_dpas_verify_slm(sycl::queue& q,
                                                       const ::xedeek::LowBitLinearParams& p) {
  static_assert((MB == 4 || MB == 8) && (SPLIT_K == 1 || SPLIT_K == 8));
  const size_t wgs = static_cast<size_t>((p.num_n_tiles + (16 / SPLIT_K) - 1) / (16 / SPLIT_K));
  return q.parallel_for(esimd_lsc::nd_range_1d(wgs, 16u),
                        [p](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                          lowbit::lowbit_dense_dpas_verify_slm_body<Policy, MB, SPLIT_K>(it, p);
                        });
}

template <typename Policy>
inline sycl::event launch_lowbit_dense_dpas_prefill(sycl::queue& q,
                                                    const ::xedeek::LowBitLinearParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_2d(static_cast<size_t>((p.m + 7) / 8),
                             static_cast<size_t>((p.num_n_tiles + 15) / 16) * 16u, 1u, 16u),
      [p](sycl::nd_item<2> it)
          SYCL_ESIMD_KERNEL { lowbit::lowbit_dense_dpas_prefill_body<Policy>(it, p); });
}

template <typename Policy, int SPLIT_K>
inline sycl::event launch_lowbit_dense_gate_up_silu_slm(sycl::queue& q,
                                                        const ::xedeek::LowBitLinearParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8);
  const size_t wgs = static_cast<size_t>((p.num_n_tiles + (16 / SPLIT_K) - 1) / (16 / SPLIT_K));
  return q.parallel_for(esimd_lsc::nd_range_2d(static_cast<size_t>(p.m), wgs * 16u, 1u, 16u),
                        [p](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                          lowbit::lowbit_dense_gate_up_silu_body<Policy, SPLIT_K>(it, p);
                        });
}

template <typename Policy>
inline sycl::event launch_lowbit_dense_gate_up_dpas(sycl::queue& q,
                                                    const ::xedeek::LowBitLinearParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_2d(static_cast<size_t>((p.m + 7) / 8),
                             static_cast<size_t>((p.num_n_tiles + 15) / 16) * 16u, 1u, 16u),
      [p](sycl::nd_item<2> it)
          SYCL_ESIMD_KERNEL { lowbit::lowbit_dense_gate_up_dpas_body<Policy>(it, p); });
}

template <typename Policy>
inline void anchor_lowbit_dense_policy(void (**&out)()) {
  anchor_fns(
      out, &launch_lowbit_dense_gemv_slm<Policy, 1>, &launch_lowbit_dense_gemv_slm<Policy, 8>,
      &launch_lowbit_dense_dpas_verify_slm<Policy, 4, 1>,
      &launch_lowbit_dense_dpas_verify_slm<Policy, 4, 8>,
      &launch_lowbit_dense_dpas_verify_slm<Policy, 8, 1>,
      &launch_lowbit_dense_dpas_verify_slm<Policy, 8, 8>, &launch_lowbit_dense_dpas_prefill<Policy>,
      &launch_lowbit_dense_gate_up_silu_slm<Policy, 1>,
      &launch_lowbit_dense_gate_up_silu_slm<Policy, 8>, &launch_lowbit_dense_gate_up_dpas<Policy>);
}

void anchor_lowbit_dense_kernels(void (**out)()) {
  anchor_lowbit_dense_policy<lowbit::Iq4XsPolicy>(out);
  anchor_lowbit_dense_policy<lowbit::Q3KPolicy>(out);
  anchor_lowbit_dense_policy<lowbit::Iq3XxsPolicy>(out);
  anchor_lowbit_dense_policy<lowbit::Iq3SPolicy>(out);
}

}  // namespace xedeek::kernels
