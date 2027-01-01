#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_fp4_common.hpp"

namespace xedeek::kernels {

template <int SPLIT_K>
inline sycl::event launch_nvfp4_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const uint8_t* scales,
                                         float global_scale, sycl::half* y, int n, int k,
                                         const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K),
                kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = n / Nvfp4G16Spec::kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / Nvfp4G16Spec::kKBlock;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::nvfp4_gemv_slm_body<SPLIT_K>(item, num_k_blocks, num_n_tiles, x,
                                                            qweight, scales, global_scale,
                                                            residual_add, y);
                        });
}

template <int MB, int SPLIT_K>
inline sycl::event launch_nvfp4_dpas_verify_slm(sycl::queue& q,
                                                const ::xedeek::Nvfp4DpasPrefillParams& p) {
  static_assert(MB == 4 || MB == 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kWgTiles = 16 / SPLIT_K, kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::nvfp4_dpas_verify_slm_body<MB, SPLIT_K>(item, p);
                        });
}

inline sycl::event launch_nvfp4_dpas_prefill(sycl::queue& q, ::xedeek::Nvfp4DpasPrefillParams p) {
  const int m_blocks = (p.m + 7) / 8, n_wgs = (p.num_n_tiles + 15) / 16;
  return q.parallel_for(esimd_lsc::nd_range_2d(static_cast<size_t>(m_blocks),
                                               static_cast<size_t>(n_wgs) * 16u, 1u, 16u),
                        [p](sycl::nd_item<2> item)
                            SYCL_ESIMD_KERNEL { fp4::nvfp4_dpas_prefill_body(item, p); });
}

XEDEEK_DEFINE_FP4_MOE_CORE_LAUNCHERS(nvfp4, NvFp4Policy,
                                     SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,
                                     const float* experts_global_scales, experts_global_scales,
                                     nullptr)

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_sconv_res_impl(sycl::queue& q,
                                                        const ::xedeek::MoeDownSconvResParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kWgTiles = fp4::NvFp4Policy::down_wg_tiles(SPLIT_K),
                kLocal = kWgTiles * 8 * SPLIT_K;
  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::moe_nvfp4_down_sconv_res_body<SPLIT_K>(item, p);
                        });
}

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_up_relu2_impl(sycl::queue& q,
                                                  const ::xedeek::MoeM1GateUpParams& p) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 8);
  constexpr int kWgTiles = fp4::NvFp4Policy::gu_wg_tiles(SPLIT_K), kLocal = kWgTiles * SPLIT_K;
  const int num_wgs = (p.total_tiles + kWgTiles - 1) / kWgTiles;
  return q.parallel_for(esimd_lsc::nd_range_1d(static_cast<size_t>(num_wgs), kLocal),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          fp4::moe_fp4_up_relu2_body<fp4::NvFp4Policy, SPLIT_K>(item, p);
                        });
}

inline sycl::event launch_moe_nvfp4_up_relu2_grouped_xmx(
    sycl::queue& q, const ::xedeek::MoeGroupedGateUpParams& p) {
  return q.parallel_for(
      esimd_lsc::nd_range_1d(static_cast<size_t>(p.num_groups) * p.wgs_per_group, 16u),
      [p](sycl::nd_item<1> item)
          SYCL_ESIMD_KERNEL { fp4::moe_fp4_grouped_gu_dispatch<fp4::NvFp4Policy, true>(item, p); });
}

void anchor_nvfp4_kernels(void (**out)()) {
  for_each_c<1, 8, 16>([&](auto sk) { anchor_fns(out, &launch_nvfp4_gemv_slm<sk>); });
  for_each_c<4, 8>([&](auto mb) {
    for_each_c<1, 8>([&](auto sk) { anchor_fns(out, &launch_nvfp4_dpas_verify_slm<mb, sk>); });
  });
  for_each_c<1, 8>([&](auto sk) {
    anchor_fns(out, &launch_moe_nvfp4_gate_up_swiglu_impl<sk>, &launch_moe_nvfp4_up_relu2_impl<sk>);
  });
  for_each_c<1, 2>([&](auto sk) {
    anchor_fns(out, &launch_moe_nvfp4_down_accum_impl<sk>,
               &launch_moe_nvfp4_down_sconv_res_impl<sk>);
  });
  anchor_fns(out, &launch_nvfp4_dpas_prefill, &launch_moe_nvfp4_gate_up_swiglu_grouped_xmx,
             &launch_moe_nvfp4_up_relu2_grouped_xmx, &launch_moe_nvfp4_down_grouped_xmx_stage1,
             &launch_moe_nvfp4_gate_up_swiglu_grouped_verify<8>,
             &launch_moe_nvfp4_up_relu2_grouped_verify<8>,
             &launch_moe_nvfp4_down_grouped_verify_stage1<4>);
}

}  // namespace xedeek::kernels
