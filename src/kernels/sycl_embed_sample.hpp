#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

sycl::event launch_embed_lookup(sycl::queue& q, const sycl::half* embed_table_host_or_dev,
                                const int32_t* token_ids_dev, sycl::half* out_dev, int m,
                                int hidden);

sycl::event launch_q8_lm_head(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                              const sycl::half* scales, float* logits_out, int m, int vocab,
                              int hidden);

sycl::event launch_q8_g128_linear_f16(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                      const sycl::half* scales, sycl::half* out, int m,
                                      int out_features, int in_features,
                                      const sycl::half* bias = nullptr,
                                      const sycl::half* residual_add = nullptr);

sycl::event launch_q8_g128_gate_up_silu_f16(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* gate_qw, const sycl::half* gate_sc,
                                            const uint32_t* up_qw, const sycl::half* up_sc,
                                            sycl::half* out, int m, int inter_features,
                                            int in_features);

sycl::event launch_gpu_argmax_f16(sycl::queue& q, const sycl::half* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab);

inline sycl::event launch_gpu_argmax_f16(sycl::queue& q, const sycl::half* logits,
                                         int32_t* out_token_ids, int m, int vocab,
                                         const uint32_t* draft_vocab_map = nullptr) {
  return launch_gpu_argmax_f16(q, logits, out_token_ids, draft_vocab_map, nullptr, nullptr, m,
                               vocab);
}

sycl::event launch_gpu_argmax_f32(sycl::queue& q, const float* logits, int32_t* out_token_ids,
                                  const uint32_t* draft_vocab_map, float* scratch_vals,
                                  int32_t* scratch_idxs, int m, int vocab);

inline sycl::event launch_gpu_argmax_f32(sycl::queue& q, const float* logits,
                                         int32_t* out_token_ids, int m, int vocab,
                                         const uint32_t* draft_vocab_map = nullptr) {
  return launch_gpu_argmax_f32(q, logits, out_token_ids, draft_vocab_map, nullptr, nullptr, m,
                               vocab);
}

// FP16->FP32 conversion helper.
sycl::event launch_f16_to_f32(sycl::queue& q, const sycl::half* src, float* dst, size_t n_elems);

}  // namespace xedeek::kernels
