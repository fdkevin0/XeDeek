#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

inline constexpr int kDFlash2MaxBlock = 16;
inline constexpr int kDFlash2ConvGroupSize = 16;
inline constexpr int kDFlash2TopK = 16;
inline constexpr int kDFlash2TopKBlocks = 32;
inline constexpr int kDFlash2DefaultSlidingWindow = 2048;

// 1. DFlash2 grouped 2-tap bidirectional dynamic depthwise convolution
//    (attention_conv / mlp_conv) strictly within the B-token draft block.
//
//   x:           [block_size, hidden] FP16 input
//   base_kernel: [2, 2, hidden] FP16 static base weights laid out as:
//                  dir 0 (left  2-tap): [0,0,:]=x[t-1], [0,1,:]=x[t]
//                  dir 1 (right 2-tap): [1,0,:]=x[t],   [1,1,:]=x[t+1]
//                (out-of-block neighbors t-1 < 0 and t+1 >= block_size are 0)
//   kernel_proj: optional [num_groups, 4, conv_group_size] FP16 grouped linear
// 3. Per-position Top-16 logit/ID extractor (M=B, V=151936) using a 2-stage
//    parallel ESIMD reduction into a tiny [B, 16] output for host readback.
//
//   logits:          [block_size, vocab] FP32 logits
//   out_vals:        [block_size, 16] FP32 top-16 logits (sorted descending)
//   out_ids:         [block_size, 16] int32_t top-16 token IDs (tie-break: smaller raw index)
//   draft_vocab_map: optional [vocab] uint32_t mapping raw IDs -> target vocab IDs (nullptr -> identity)
//   scratch_vals:    [block_size * kDFlash2TopKBlocks * kDFlash2TopK] FP32 device scratch
//   scratch_ids:     [block_size * kDFlash2TopKBlocks * kDFlash2TopK] int32_t device scratch
//   block_size:      B in [1, kDFlash2MaxBlock]
//   vocab:           vocabulary size (>= 16)
sycl::event launch_dflash2_topk_candidates(sycl::queue& q, const float* logits, float* out_vals,
                                           int32_t* out_ids, const uint32_t* draft_vocab_map,
                                           float* scratch_vals, int32_t* scratch_ids,
                                           int block_size, int vocab,
                                           sycl::event* stage1_event_out = nullptr);

// 4b. FP32 residual -> FP16 RMSNorm (prevents BF16 outlier overflow in residual stream).
sycl::event launch_dflash2_rmsnorm_f32_to_f16(sycl::queue& q, const float* x_f32,
                                              const float* weight, sycl::half* out_f16, int m,
                                              int hidden, float eps);

// 6. Append m context K/V rows (from kv_proj(fc_out)) into per-layer FP16
//    circular context cache k_ctx / v_ctx at logical [pos_start .. pos_start + m - 1]
//    (wrapped modulo kv_ring_cap when kv_ring_cap > 0), applying optional k_norm
//    and 2D factored RoPE (rope_lo[pos&1023], rope_hi[pos>>10]) to K.
sycl::event launch_dflash2_kv_append(sycl::queue& q, const sycl::half* kv_in, const float* k_norm,
                                     const float* rope_lo, const float* rope_hi, sycl::half* k_ctx,
                                     sycl::half* v_ctx, int m, int pos_start, int n_kv_heads,
                                     int kv_ring_cap = 0, float rms_eps = 1e-6f);

// 9. FP16-input Top-16 logit/ID extractor (eliminates FP16->FP32 logits widening
//    when Target lm_head outputs FP16).
sycl::event launch_dflash2_topk_candidates_f16(sycl::queue& q, const sycl::half* logits_f16,
                                               float* out_vals, int32_t* out_ids,
                                               const uint32_t* draft_vocab_map, float* scratch_vals,
                                               int32_t* scratch_ids, int block_size, int vocab);

// 10. GPU selector gate projection: gates[t, r] = dot(hidden[t, :], h_proj[r, :])
//     Reads h_proj [rank, hidden] FP16 ONCE across all t in [0..steps).
sycl::event launch_dflash2_selector_gates(sycl::queue& q, const sycl::half* final_hidden,
                                          const sycl::half* h_proj, float* out_gates, int steps,
                                          int rank, int hidden);

// 11. Fused GPU Top-64 logit extraction (0 GRF spill).
//     For each row r in [0..m-1] (m <= 8), extracts the exact top-64 (val, id)
//     pairs sorted descending (tie-break: smaller token ID) across `vocab`.
//     Total output <= 4.0 KB (replaces 5.96 MB full-vocab unpinned D2H).
inline constexpr int kGpuVerifyTopK = 64;

sycl::event launch_gpu_topk64_logits_f16(sycl::queue& q, const sycl::half* d_logits_f16,
                                         float* d_topk_vals, int32_t* d_topk_ids, int m, int vocab);

sycl::event launch_gpu_topk64_logits_f32(sycl::queue& q, const float* d_logits_f32,
                                         float* d_topk_vals, int32_t* d_topk_ids, int m, int vocab);

// 12. Fused DFlash2 Sub-Block Entry (3 -> 1 launch/sub-block, -20 launches/5L step, 0 spill):
//     Fuses FP32->FP16 RMSNorm + W4A16_G128 dynamic conv kernel projection +
//     causal 2-tap conv prepare (side=0). Writes all 4 tap deltas into
//     out_delta_kernels [block_size, 4 * (hidden/16)] so subsequent side=1 finish
//     conv reads exact tap-2/3 deltas, and writes prepared activations into
//     out_conv_f16 [block_size, hidden] (plus optional out_norm_f16 when non-null).
//     When conv_base/conv_proj_w/conv_proj_s is nullptr, degrades cleanly to
//     launch_dflash2_rmsnorm_f32_to_f16 into out_conv_f16.
sycl::event launch_dflash2_fused_rmsnorm_conv_prep(
    sycl::queue& q, const float* residual_f32, const float* norm_w, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int block_size, int hidden, float eps,
    sycl::half* out_norm_f16 = nullptr);

// 12b. Fused DFlash2 Dynamic Conv Kernel Projection + Causal 2-Tap Conv Prepare
//      (2 -> 1 launch/sub-block, 0 GRF spill, bit-exact with w4a16_linear + causal_conv2):
//      Consumes pre-normalized FP16 norm_x [block_size, hidden] (e.g. produced by
//      launch_dflash2_fused_conv_finish_rmsnorm at the end of the previous sub-block),
//      writes all 4 tap deltas into out_delta_kernels [block_size, 4 * (hidden/16)],
//      and writes prepared side=0 conv activations into out_conv_f16 [block_size, hidden].
sycl::event launch_dflash2_fused_conv_proj_prep(
    sycl::queue& q, const sycl::half* norm_x, const sycl::half* conv_base,
    const uint32_t* conv_proj_w, const sycl::half* conv_proj_s, sycl::half* out_delta_kernels,
    sycl::half* out_conv_f16, int block_size, int hidden);

// 13. Fused DFlash2 Interleaved-QKV Prep + Bidirectional/Causal Block Attention
//     (2 -> 1 launch/layer, -5 launches/5L step, 0 GRF spill):
//     Reads interleaved qkv [block_size, q_dim + 2*kv_dim] directly, applies
//     optional q_norm/k_norm + 2D factored RoPE (pos_ctx_dev[0]=pos_start,
//     pos_ctx_dev[1]=ctx_len) in registers, and attends over ring context KV +
//     draft block KV without materializing q_block/k_block/v_block buffers.
sycl::event launch_dflash2_fused_qkv_bidir_attn_dev(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_lo, const float* rope_hi, const sycl::half* k_ctx, const sycl::half* v_ctx,
    sycl::half* attn_out, const int32_t* pos_ctx_dev, int block_size, int n_heads, int n_kv_heads,
    int head_dim = 128, int sliding_window = kDFlash2DefaultSlidingWindow,
    bool causal_block = false, int kv_ring_cap = 0, float rms_eps = 1e-6f);

// 14. Fused DFlash2 Causal Conv Finish (side=1) + FP32 Residual Accum + Next RMSNorm
//     (2 -> 1 launch, eliminates global residual_f32 re-read for final_norm / non-conv
//     sub-blocks, 0 GRF spill):
//     Updates residual_f32[0..block_size-1, :] += causal_conv2_side1(x_in) in-place
//     and normalizes rows [norm_row_offset .. norm_row_offset + norm_rows) into
//     out_norm_f16 (norm_rows < 0 normalizes block_size - norm_row_offset rows).
sycl::event launch_dflash2_fused_conv_finish_rmsnorm(sycl::queue& q, const sycl::half* x_in,
                                                     const sycl::half* base_kernel_finish,
                                                     const sycl::half* delta_kernels,
                                                     float* residual_f32, const float* norm_w,
                                                     sycl::half* out_norm_f16, int block_size,
                                                     int hidden, float eps, int norm_row_offset = 0,
                                                     int norm_rows = -1);

}  // namespace xedeek::kernels
