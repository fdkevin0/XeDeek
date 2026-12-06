#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels {

sycl::event launch_rmsnorm(sycl::queue& q, const sycl::half* x, const float* weight,
                           sycl::half* out, int m, int hidden, float eps);

sycl::event launch_fused_qknorm_rope_kvwrite(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps,
    int kv_sink = 0, int kv_window = 0, KvQuantMode kv_quant = KvQuantMode::kQ8_0);

sycl::event launch_capture_aux_slice(sycl::queue& q, const sycl::half* residual,
                                     sycl::half* aux_hidden, int m, int hidden, int num_aux,
                                     int aux_slot);

sycl::event launch_eagle3_dual_rmsnorm_concat(sycl::queue& q, const sycl::half* embed,
                                              const sycl::half* h_state, const float* input_ln_w,
                                              const float* hidden_ln_w, sycl::half* qkv_in_2h,
                                              sycl::half* residual_out, int m, int hidden,
                                              float eps, bool norm_before_residual);

sycl::event launch_residual_add_f16(sycl::queue& q, const sycl::half* a, const sycl::half* b,
                                    sycl::half* out, int m, int hidden);

}  // namespace xedeek::kernels
