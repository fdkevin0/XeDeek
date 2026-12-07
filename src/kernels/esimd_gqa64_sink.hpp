#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

// QKV optional FP16 bias + full head_dim=64 NeoX/YaRN RoPE + Q8_0 paged/ring KV write.
// When `swa_ring_cap > 0` (multiple of 64, e.g. 128), writes to ring slot `pos % swa_ring_cap`
// (`page_id = ring_slot / 64`, `in_page = ring_slot % 64`, ignoring `page_table`).
// When `swa_ring_cap == 0`, uses `page_table[pos / 64]` and `pos % 64`.
sycl::event launch_qkv_bias_rope_kvwrite_64(sycl::queue& q, const sycl::half* qkv,
                                            const sycl::half* qkv_bias, const sycl::half* rope_cos,
                                            const sycl::half* rope_sin, sycl::half* q_out,
                                            int8_t* k_pages, sycl::half* k_scales, int8_t* v_pages,
                                            sycl::half* v_scales, const int32_t* page_table, int m,
                                            int pos_start, int n_heads, int n_kv, int swa_ring_cap);

// Head-dim=64 GQA Decode (M=1) over Q8_0 paged/ring KV with optional SWA window + learned
// per-head attention sinks (`sinks[head]` FP32 logit contributing 0 value).
sycl::event launch_gqa64_sink_decode(sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages,
                                     const sycl::half* k_scales, const int8_t* v_pages,
                                     const sycl::half* v_scales, const int32_t* page_table,
                                     const float* sinks, sycl::half* out, int pos, int n_heads,
                                     int n_kv, int swa_window, int swa_ring_cap);

// Head-dim=64 GQA Causal Prefill (M >= 1) over Q8_0 paged/ring KV with optional SWA window +
// learned per-head attention sinks (`sinks[head]` FP32 logit).
sycl::event launch_gqa64_sink_prefill(sycl::queue& q, const sycl::half* q_rot,
                                      const int8_t* k_pages, const sycl::half* k_scales,
                                      const int8_t* v_pages, const sycl::half* v_scales,
                                      const int32_t* page_table, const float* sinks,
                                      sycl::half* out, int m, int pos_start, int n_heads, int n_kv,
                                      int swa_window, int swa_ring_cap);

// Fused FP16 `out[t, c] = y[t, c] + bias[c] + residual[t, c]` (either `bias` or `residual` optional).
sycl::event launch_add_bias_residual_f16(sycl::queue& q, const sycl::half* y,
                                         const sycl::half* bias, const sycl::half* residual,
                                         sycl::half* out, int m, int hidden);

// Copies `[m, src_cols]` FP16 rows into `[m, dst_cols]` FP16 rows with zero-padding on `[src_cols..dst_cols]`.
sycl::event launch_zero_pad_rows_f16(sycl::queue& q, const sycl::half* src, sycl::half* dst, int m,
                                     int src_cols, int dst_cols);

}  // namespace xedeek::kernels
