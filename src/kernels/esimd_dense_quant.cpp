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

void anchor_dense_quant_kernels(void (**out)()) {
  anchor_dense_quant_policy<dense_quant::MxFp8G32Policy, 8>(out);
  anchor_dense_quant_policy<dense_quant::Q6KPolicy, 4>(out);
  anchor_dense_quant_policy<dense_quant::Q5KPolicy, 4>(out);
}

}  // namespace xedeek::kernels
