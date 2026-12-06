#pragma once

#include <sycl/sycl.hpp>

namespace xedeek {

struct InklingAttnParams {
  int num_heads;     // 24
  int num_kv_heads;  // 8
  int head_dim;      // 128
  int d_rel;  // 16 (projected mode when r_in!=nullptr) or rel_buckets (direct-table mode when r_in==nullptr)
  int swa_window;         // 1024 (0 or <0 for global visit)
  int max_kv_slots;       // swa_window for local ring, max_ctx for global
  int kv_len;             // total tokens written so far (pos + 1)
  int pos;                // current token position (0-based)
  float qk_clip;          // 22.627f (<=0 disables)
  float rel_clip;         // 8.0f (<=0 disables)
  float log_scale_floor;  // 8192.0f (<=1 disables; real Inkling-2-Mini folds tau into Q/R in prep)
  float log_scale_alpha;  // 0.1f
  bool is_global;
  int rel_extent =
      0;  // >0 overrides swa_window as projected rel-bias extent (1024 on both local & global)
};

// Single-token (M=1) Inkling Attention:
//   - QK-clip (clamps both Q and K to [-qk_clip, qk_clip] when qk_clip > 0)
//   - Relative position bias:
//       * Direct table mode (r_in == nullptr && rel_logits_proj != nullptr):
//         rel_logits_proj is [num_heads, num_buckets] FP16 where
//         num_buckets = (d_rel > 0) ? d_rel : swa_window;
//         bucket = min(pos - kv_pos, num_buckets - 1), clipped to [-rel_clip, rel_clip].
//         Matches tools/inkling_ref.py 100%.
//       * Projected mode (r_in != nullptr && rel_logits_proj != nullptr && d_rel > 0):
//         dot(r_in[head, :d_rel], rel_logits_proj[:d_rel, dist]) for dist < swa_window
//         (0 otherwise), clipped to [-rel_clip, rel_clip].
//   - Global log-scale: max(1.0f, log(win_len) / log(log_scale_floor)) when is_global && win_len > 1
//   - Learned attention sinks (extra softmax logit with zero value contribution)
//   - Sigmoid output gate (attn_out * sigmoid(gate_in))
sycl::event launch_inkling_attn_decode(
    sycl::queue& q,
    const sycl::half* q_in,          // [num_heads * head_dim]
    const sycl::half* r_in,          // [num_heads * d_rel] (nullptr -> direct table or disabled)
    const sycl::half* gate_in,       // [num_heads * head_dim] (nullptr if no gate)
    const sycl::half* k_cache,       // [max_kv_slots, num_kv_heads, head_dim]
    const sycl::half* v_cache,       // [max_kv_slots, num_kv_heads, head_dim]
    const sycl::half* q_clip_scale,  // [num_heads] (nullptr = 1.0)
    const sycl::half*
        rel_logits_proj,  // [d_rel, swa_window] if r_in!=nullptr, else [num_heads, num_buckets]
    const sycl::half* rel_clip_scale,  // [num_heads] (nullptr = 1.0)
    const sycl::half* sinks,           // [num_heads] (nullptr = no sink)
    sycl::half* out,                   // [num_heads * head_dim]
    const InklingAttnParams& p, const int32_t* pos_dev = nullptr, int force_split_kv = 0);

// Batched causal (M = 1..8) Inkling Attention for speculative verify.
// Each token i in [0, m) sits at position (p.pos + i) and attends causally to
// [start_t(i), p.pos + i]. Strides between consecutive tokens are `q_stride`,
// `r_stride`, `gate_stride`, `sinks_stride` (all equal to qrgs_rows for real
// Inkling-2-Mini). Output `out` is [m, num_heads * head_dim] contiguous.
sycl::event launch_inkling_attn_verify(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv = 0);

// Q8_0 (per-head int8 + float scale) variants of Inkling decode & batched causal verify attention.
// k_cache/v_cache: int8_t[max_kv_slots, num_kv_heads, 128]
// k_scales/v_scales: float[max_kv_slots, num_kv_heads]
sycl::event launch_inkling_attn_decode_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, const int32_t* pos_dev = nullptr, int force_split_kv = 0);

sycl::event launch_inkling_attn_verify_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv = 0);

}  // namespace xedeek
