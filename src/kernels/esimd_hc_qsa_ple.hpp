#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek {

// QsaStepBuffer is defined in `kernels/esimd_abi_types.hpp` (16 B).

struct QsaIndexerParams {
  int num_q_heads = 4;  // Qwen3.8-Flash-Next QSA indexer: 4Q / 1KV
  int head_dim = 128;   // Indexer head dim
  int compress = 4;     // Tokens per compressed indexer key block
  int budget = 2048;    // Max sparse KV tokens selected
  int kv_len = 0;       // Active KV length (overridden by step_buf->n_kv when non-null)
  int max_blocks = 0;   // Launch upper bound when step_buf != nullptr (0 -> ceil(kv_len/compress))
  float scale = 0.0883883476f;  // 1 / sqrt(128)
  bool use_relu = true;         // ReLU(dot * scale) before head-weighted sum
};

struct QsaSparseAttnParams {
  int num_heads = 24;  // Qwen3.8-Flash-Next QSA: 24Q / 2KV
  int num_kv_heads = 2;
  int head_dim = 256;        // head_dim = 256
  int max_kv_slots = 32768;  // Allocated KV cache capacity
  int num_selected = 0;  // Selected sparse KV count (overridden by step_buf->width when non-null)
  float attn_scale = 0.0625f;  // 1 / sqrt(256)
};

// ---------------------------------------------------------------------------
// 1. 4-Stream Hyper-Connections Input Aggregation (0 GRF spill)
//    x_in[m, h] = sum_{s=0}^{3} h_pre[m, s] * x_hc[m, s, h]
//    Optionally also computes stream-mixed residual when h_res && x_hc_out != nullptr:
//    x_hc_out[m, s, h] = sum_{r=0}^{3} h_res[m, s*4 + r] * x_hc[m, r, h]
//    (safe for in-place x_hc_out == x_hc).
// ---------------------------------------------------------------------------
sycl::event launch_hc_input_mix(sycl::queue& q,
                                const sycl::half* x_hc,  // [m, hc_count, hidden]
                                const float* h_pre,      // [m, hc_count]
                                sycl::half* x_in,        // [m, hidden]
                                int hidden, int hc_count = 4, int m = 1,
                                const float* h_res = nullptr,  // optional [m, hc_count * hc_count]
                                sycl::half* x_hc_out = nullptr);  // optional [m, hc_count, hidden]

// ---------------------------------------------------------------------------
// 2. 4-Stream Hyper-Connections Block Residual Injection (0 GRF spill)
//    When h_res == nullptr:
//      x_hc_out[m, s, h] = x_hc[m, s, h] + h_post[m, s] * block_out[m, h]
//    When h_res != nullptr (fused stream mixing + residual injection):
//      x_hc_out[m, s, h] = sum_{r=0}^{3} h_res[m, s*4 + r] * x_hc[m, r, h]
//                        + h_post[m, s] * block_out[m, h]
//    (safe for in-place x_hc_out == x_hc in both modes).
// ---------------------------------------------------------------------------
sycl::event launch_hc_block_inject(
    sycl::queue& q,
    const sycl::half* x_hc,       // [m, hc_count, hidden]
    const sycl::half* block_out,  // [m, hidden]
    const float* h_post,          // [m, hc_count]
    sycl::half* x_hc_out,         // [m, hc_count, hidden] (may alias x_hc)
    int hidden, int hc_count = 4, int m = 1,
    const float* h_res = nullptr);  // optional [m, hc_count * hc_count]

// Fused dual block residual injection (MoE routed + Shared Expert in 1 pass, 0 spill):
//   x_hc_out[tok, s, h] = x_hc[tok, s, h] + h_post_a[tok, s] * out_a[tok, h]
//                                         + h_post_b[tok, s] * out_b[tok, h]
sycl::event launch_hc_dual_block_inject(sycl::queue& q, const sycl::half* x_hc,
                                        const sycl::half* out_a, const float* h_post_a,
                                        const sycl::half* out_b, const float* h_post_b,
                                        sycl::half* x_hc_out, int hidden, int m = 1);

// Fused dual block residual injection + optional CPU cold-MoE residual add (0 spill):
//   va = out_a[tok, h] + (d_y_cpu != nullptr ? d_y_cpu[tok, h] : 0)
//   x_hc_out[tok, s, h] = x_hc[tok, s, h] + h_post_a[tok, s] * va
//                       + (out_b != nullptr && h_post_b != nullptr
//                              ? h_post_b[tok, s] * out_b[tok, h]
//                              : 0)
// Eliminates 48 separate residual_add launches/step and keeps x_hc hot in L1/L2.
// When d_y_cpu == nullptr (and out_b != nullptr), behaves identically to
// launch_hc_dual_block_inject.
sycl::event launch_hc_dual_block_inject_with_residual(
    sycl::queue& q, const sycl::half* x_hc, const sycl::half* out_a, const float* h_post_a,
    const sycl::half* out_b, const float* h_post_b, sycl::half* x_hc_out, int hidden, int m = 1,
    const sycl::half* d_y_cpu = nullptr);

// ---------------------------------------------------------------------------
// 3. FP32 QSA Indexer Scoring + Exact GPU Radix Top-K Selection (0 GRF spill)
//    - Keeps compressed indexer keys in FP32 to preserve exact top-2048
//      selection boundaries (Strata pitfall).
//    - Emits up to p.budget selected KV token indices in ascending order.
//    - Writes selected count into out_count[0] (if non-null) and
//      step_buf->width (if non-null).
// ---------------------------------------------------------------------------
sycl::event launch_qsa_indexer_score_topk(
    sycl::queue& q,
    const float* q_idx,         // [num_q_heads, head_dim] FP32
    const float* k_idx,         // [max_blocks, head_dim] FP32
    const float* head_weights,  // optional [num_q_heads] FP32 (nullptr -> 1.0f)
    float* scores_scratch,      // [max_blocks] FP32 device scratch
    int32_t* out_indices,       // [budget] ascending selected KV token indices
    int32_t* out_count,         // optional [1] selected token count
    const QsaIndexerParams& p, QsaStepBuffer* step_buf = nullptr);

// Batched m-row causal QSA indexer scoring + exact GPU radix Top-K selection.
// Row r attends causally over [0 .. pos_base + r] (using k_idx_causal[r] for
// its active block n_bid_r - 1 when non-null) and ensures cur_tok = pos_base + r
// is present in out_indices[r * out_stride ..].
sycl::event launch_qsa_indexer_score_topk_batched(
    sycl::queue& q,
    const float* q_idx,         // [m, num_q_heads, head_dim] FP32
    const float* k_idx,         // [max_blocks, head_dim] FP32
    const float* k_idx_causal,  // optional [m, head_dim] FP32
    const float* head_weights,  // optional [num_q_heads] FP32 (nullptr -> 1.0f)
    float* scores_scratch,      // [m, score_stride] FP32 device scratch
    int32_t* out_indices,       // [m, out_stride] ascending selected KV token indices
    int32_t* out_count,         // [m] selected token counts
    int m, int score_stride, int out_stride, int pos_start_imm, const int32_t* pos_start_dev,
    const QsaIndexerParams& p);

// ---------------------------------------------------------------------------
// 3b. QSA Indexer Q/K RMSNorm + Compressed FP32 K-Cache Update (0 GRF spill)
//     - Writes RMSNorm(k_idx[tok], k_norm) / compress into k_idx_cache[bid]
//       (overwriting when pos % compress == 0, accumulating otherwise).
//     - Writes RMSNorm(q_idx[last_tok, h], q_norm) into q_idx_out[h] (when non-null).
//     - Supports device-side pos_start_dev for static SYCL Graph capture.
// ---------------------------------------------------------------------------
sycl::event launch_qsa_indexer_prep_qk(
    sycl::queue& q,
    const sycl::half* qk_f16,  // [m, (num_q_heads + 1) * 128] FP16
    const float* q_norm,       // optional [128] FP32
    const float* k_norm,       // optional [128] FP32
    float* q_idx_out,          // optional [num_q_heads, 128] FP32 (for last token m-1)
    float* k_idx_cache,        // [max_blocks, 128] FP32
    int m, int pos_start_imm, const int32_t* pos_start_dev, int num_q_heads, int head_dim,
    int compress, float eps = 1e-6f);

// Batched m-row QSA Indexer Q/K RMSNorm + Compressed FP32 K-Cache Update:
// writes q_idx_out[r, 0..3, 0..127] for every row r in 0..m-1 and captures
// per-row causal k_idx_cache[pos_r / compress] snapshot into k_idx_causal_out[r, 0..127].
sycl::event launch_qsa_indexer_prep_qk_batched(
    sycl::queue& q,
    const sycl::half* qk_f16,  // [m, (num_q_heads + 1) * 128] FP16
    const float* q_norm,       // optional [128] FP32
    const float* k_norm,       // optional [128] FP32
    float* q_idx_out,          // optional [m, num_q_heads, 128] FP32
    float* k_idx_cache,        // [max_blocks, 128] FP32
    float* k_idx_causal_out,   // optional [m, 128] FP32
    int m, int pos_start_imm, const int32_t* pos_start_dev, int num_q_heads, int head_dim,
    int compress, float eps = 1e-6f);

// ---------------------------------------------------------------------------
// 6. Dynamic HC-4 SiLU(0.25 * x) + Zero-Pad to up_k_pad (0 GRF spill)
// ---------------------------------------------------------------------------
sycl::event launch_dhc_silu_pad(sycl::queue& q,
                                const sycl::half* hc_mid,  // [m, lowrank]
                                sycl::half* hc_mid_pad,    // [m, up_k_pad]
                                int lowrank, int up_k_pad, int m = 1);

// ---------------------------------------------------------------------------
// 8. Dynamic HC-4 Gated Stream Mix: 0.25 * sum_s(sigmoid(gate[s]) * normed[s])
// ---------------------------------------------------------------------------
sycl::event launch_dhc_gated_mix(sycl::queue& q,
                                 const sycl::half* hc_gate,    // [m, 4, hidden]
                                 const sycl::half* hc_normed,  // [m, 4, hidden]
                                 sycl::half* out_mixed,        // [m, hidden]
                                 int hidden, int m = 1);

// ---------------------------------------------------------------------------
// 5b. Fused Dynamic HC-4 4-Stream RMSNorm + FP16 Inject Post-Scale (0 spill)
//     Computes out_normed[m, 4, hidden] = RMSNorm(x_hc, hc_norm_w) AND
//     (when inject_w_f16 && out_post != nullptr) in the same pass:
//     out_post[m, 4] = 2 * sigmoid(0.25 * inject_w_f16 @ out_normed)
// ---------------------------------------------------------------------------
sycl::event launch_dhc_4stream_rmsnorm_inject_post(
    sycl::queue& q,
    const sycl::half* x_hc,          // [m, 4, hidden]
    const float* hc_norm_w,          // [4, hidden] FP32 (already 1+w)
    const sycl::half* inject_w_f16,  // optional [4, 4 * hidden] FP16
    sycl::half* out_normed,          // [m, 4, hidden]
    float* out_post,                 // optional [m, 4] FP32
    int hidden, float eps, int m = 1);

// ---------------------------------------------------------------------------
// 5c. Fused 2-Kernel Dynamic HC-4 Pipeline (5 -> 2 launches/block, 0 GRF spill)
//   - Kernel 1 (launch_dhc4_fused_norm_down_silu):
//       Fuses 4-stream RMSNorm(1+w) + optional FP16 inject_post +
//       W4A16_G128 down[lowrank, 4*hidden] + SiLU(0.25 * x) + zero-pad to
//       out_mid_pad[m, up_k_pad] (and writes out_normed[m, 4, hidden]).
//       Optionally fuses prior block residual injection when prev_block_out,
//       prev_h_post, and non-aliasing x_hc_injected_out are provided.
//   - Kernel 2 (launch_dhc4_fused_up_gated_mix):
//       Fuses W4A16_G128 up[4*hidden, up_k_pad] + 4-stream sigmoid gated mix
//       into out_mixed[m, hidden], eliminating d_hc_gate_[m, 4*hidden] R+W.
// ---------------------------------------------------------------------------
sycl::event launch_dhc4_fused_norm_down_silu(
    sycl::queue& q,
    const sycl::half* x_hc,          // [m, 4, hidden] FP16
    const float* hc_norm_w,          // [4, hidden] FP32 (already 1+w)
    const sycl::half* inject_w_f16,  // optional [4, 4 * hidden] FP16
    const uint32_t* down_w,          // W4A16_G128 [lowrank, 4 * hidden]
    const sycl::half* down_s,        // W4A16_G128 scales
    sycl::half* out_normed,          // [m, 4, hidden] FP16
    sycl::half* out_mid_pad,         // [m, up_k_pad] FP16
    float* out_post,                 // optional [m, 4] FP32
    int hidden, int lowrank, int up_k_pad, float eps, int m = 1,
    const sycl::half* prev_block_out = nullptr, const float* prev_h_post = nullptr,
    sycl::half* x_hc_injected_out = nullptr);

sycl::event launch_dhc4_fused_up_gated_mix(
    sycl::queue& q,
    const sycl::half* mid_pad,    // [m, up_k_pad] FP16
    const sycl::half* hc_normed,  // [m, 4, hidden] FP16
    const uint32_t* up_w,         // W4A16_G128 [4 * hidden, up_k_pad]
    const sycl::half* up_s,       // W4A16_G128 scales
    sycl::half* out_mixed,        // [m, hidden] FP16
    int hidden, int up_k_pad, int m = 1);

sycl::event launch_dhc4_fused_2k(sycl::queue& q,
                                 const sycl::half* x_hc,          // [m, 4, hidden] FP16
                                 const float* hc_norm_w,          // [4, hidden] FP32 (already 1+w)
                                 const sycl::half* inject_w_f16,  // optional [4, 4 * hidden] FP16
                                 const uint32_t* down_w,    // W4A16_G128 [lowrank, 4 * hidden]
                                 const sycl::half* down_s,  // W4A16_G128 scales
                                 const uint32_t* up_w,      // W4A16_G128 [4 * hidden, up_k_pad]
                                 const sycl::half* up_s,    // W4A16_G128 scales
                                 sycl::half* hc_normed_scratch,   // [m, 4, hidden] FP16
                                 sycl::half* hc_mid_pad_scratch,  // [m, up_k_pad] FP16
                                 sycl::half* out_mixed,           // [m, hidden] FP16
                                 float* out_post,                 // optional [m, 4] FP32
                                 int hidden, int lowrank, int up_k_pad, float eps, int m = 1,
                                 const sycl::half* prev_block_out = nullptr,
                                 const float* prev_h_post = nullptr,
                                 sycl::half* x_hc_injected_out = nullptr);

// Fused 2-Kernel Q8_0_G128 Dynamic HC-4 Pipeline (DHC2: 5 -> 2 launches/block, 0 GRF spill)
sycl::event launch_dhc4_q8_fused_norm_down_silu(
    sycl::queue& q,
    const sycl::half* x_hc,          // [m, 4, hidden] FP16
    const float* hc_norm_w,          // [4, hidden] FP32 (already 1+w)
    const sycl::half* inject_w_f16,  // optional [4, 4 * hidden] FP16
    const uint32_t* down_w,          // Q8_0_G128 [lowrank, 4 * hidden]
    const sycl::half* down_s,        // Q8_0_G128 scales
    sycl::half* out_normed,          // [m, 4, hidden] FP16
    sycl::half* out_mid_pad,         // [m, up_k_pad] FP16
    float* out_post,                 // optional [m, 4] FP32
    int hidden, int lowrank, int up_k_pad, float eps, int m = 1,
    const sycl::half* prev_block_out = nullptr, const float* prev_h_post = nullptr,
    sycl::half* x_hc_injected_out = nullptr);

sycl::event launch_dhc4_q8_fused_up_gated_mix(
    sycl::queue& q,
    const sycl::half* mid_pad,    // [m, up_k_pad] FP16
    const sycl::half* hc_normed,  // [m, 4, hidden] FP16
    const uint32_t* up_w,         // Q8_0_G128 [4 * hidden, up_k_pad]
    const sycl::half* up_s,       // Q8_0_G128 scales
    sycl::half* out_mixed,        // [m, hidden] FP16
    int hidden, int up_k_pad, int m = 1);

// ---------------------------------------------------------------------------
// 9. GDN a/b FP16 Projections on GPU (eliminates 36L host sync + scalar CPU)
// ---------------------------------------------------------------------------
sycl::event launch_gdn_ab_proj_f16(sycl::queue& q,
                                   const sycl::half* x,   // [m, hidden]
                                   const sycl::half* wa,  // [num_v_heads, hidden] FP16
                                   const sycl::half* wb,  // [num_v_heads, hidden] FP16
                                   sycl::half* out_a,     // [m, num_v_heads]
                                   sycl::half* out_b,     // [m, num_v_heads]
                                   int num_v_heads, int hidden, int m = 1);

// ---------------------------------------------------------------------------
// 10. 512E MoE Router GEMV + Exact Top-K + Optional Shared Gate on GPU
//     Supports num_experts <= 512, top_k <= 16, hidden % 32 == 0, m >= 1 (0 GRF spill).
//     Optionally computes out_shared_hc_post[tok, s] = mlp_hc_post[tok, s] * sigmoid(dot(x[tok], shared_gate_w))
//     in the same Stage-1 launch when out_shared_hc_post != nullptr.
// ---------------------------------------------------------------------------
sycl::event launch_moe_router_512_topk(
    sycl::queue& q,
    const sycl::half* x,         // [m, hidden]
    const sycl::half* router_w,  // [num_experts, hidden] FP16
    const float* router_bias,    // optional [num_experts] FP32
    float* logits_scratch,       // [m, num_experts] FP32
    int32_t* out_ids,            // [m, top_k]
    float* out_wts,              // [m, top_k]
    int32_t* out_k_eff,          // [m]
    int num_experts, int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob,
    float route_scale, float moe_top_p = 1.0f, int moe_min_k = 0,
    const sycl::half* shared_gate_w = nullptr,  // optional [hidden] FP16
    const float* mlp_hc_post = nullptr,         // optional [m, 4] FP32 (or [4] if broadcast)
    float* out_shared_hc_post = nullptr,        // optional [m, 4] FP32
    int m = 1, bool broadcast_mlp_post = false);

// Chunk-batched 512E MoE Router GEMM + Exact Top-K + Optional Shared Gate for prefill (m <= 512).
// Launches 1 Stage-1 GEMM kernel + 1 Stage-2 Top-K/Shared-Gate kernel (replacing up to 128 tiles).
sycl::event launch_moe_router_512_topk_prefill(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff, int num_experts,
    int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob, float route_scale,
    float moe_top_p = 1.0f, int moe_min_k = 0, const sycl::half* shared_gate_w = nullptr,
    const float* mlp_hc_post = nullptr, float* out_shared_hc_post = nullptr, int m = 1,
    bool broadcast_mlp_post = false);

// Fused M=2 Stage-2 Top-K + shared gate + DeviceHotBatchMeta builder (1 WG for both tokens).
// Eliminates the standalone moe_build_batch_hot_meta_dev launch on the M=2 verify hot path.
sycl::event launch_moe_router_512_topk_m2_stage2_meta(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta);

// Fused M=2..4 Stage-2 Top-K + shared gate + DeviceHotBatchMeta builder (1 WG for all tokens).
sycl::event launch_moe_router_512_topk_mb_stage2_meta(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta, int m);

// Heterogeneous-WG fused MoE Router Stage-1 GEMV + Shared-Expert W4A16 Gate+Up+SiLU (M=1..4).
// Unified GroupSize=16: WGs [0..router_wgs) run router logits (4 experts/WG x 4 Split-K),
// WGs [router_wgs..router_wgs+shared_wgs) run shared_gu (1 tile/WG x 16 Split-K).
sycl::event launch_moe_router_stage1_with_shared_gu(
    sycl::queue& q,
    const sycl::half* x,         // [m, hidden]
    const sycl::half* router_w,  // [num_experts, hidden] FP16
    const float* router_bias,    // optional [num_experts] FP32
    float* logits_scratch,       // [m, num_experts] FP32
    int num_experts, int hidden,
    const uint32_t* shared_gu_qw,    // interleaved W4A16_G128 gate+up weights
    const sycl::half* shared_gu_sc,  // interleaved W4A16_G128 gate+up scales
    sycl::half* shared_mid,          // [m, sh_inter] FP16
    int sh_inter, int m);

// Heterogeneous-WG M=1 MoE Router Stage-1 GEMV (8 experts/WG x 2 Split-K -> 32 WGs for E=256)
// + Shared-Expert Gate+Up+SiLU (32 WGs) = exact 64 WGs (2 full waves on 32 Xe-cores, 0 spill).
sycl::event launch_moe_router_stage1_shared_gu_gate_m1(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter);

// 2-Barrier 16-thread parallel SIMD16 M=1 Top-K + Hot-Pack (WG 0) with concurrent optional
// shared_gate_w @ x -> out_shared_hc_post (WG 1, 16 threads) for E <= 256 (0 spill).
sycl::event launch_moe_router_stage2_fast_256_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p = 1.0f, int moe_min_k = 0,
    const sycl::half* shared_gate_w = nullptr, const float* mlp_hc_post = nullptr,
    float* out_shared_hc_post = nullptr, const int16_t* slot_table_layer = nullptr,
    int32_t* out_hot_slots = nullptr, float* out_hot_wts = nullptr);

// 2-Barrier 16-thread parallel SIMD32 M=1 Top-K + Hot-Pack (WG 0) with concurrent optional
// shared_gate_w @ x -> out_shared_hc_post (WG 1, 16 threads) for E <= 512 (0 spill).
sycl::event launch_moe_router_stage2_fast_512_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p = 1.0f, int moe_min_k = 0,
    const sycl::half* shared_gate_w = nullptr, const float* mlp_hc_post = nullptr,
    float* out_shared_hc_post = nullptr, const int16_t* slot_table_layer = nullptr,
    int32_t* out_hot_slots = nullptr, float* out_hot_wts = nullptr);

// ---------------------------------------------------------------------------
// 11. Real Layer-1 PLE Gate + Norm + Dilated-3 Conv1D + Residual Add on GPU
//     Eliminates all GPU->CPU copies and scalar CPU loops in run_real_ple_block.
// ---------------------------------------------------------------------------
sycl::event launch_real_ple_gate_conv_add(sycl::queue& q,
                                          const sycl::half* ple_key,  // [4, hidden]
                                          const sycl::half* ple_val,  // [hidden]
                                          sycl::half* x_hc_inout,  // [4, hidden] (updated in-place)
                                          const float* norm_key_w,    // [4, hidden] FP32
                                          const float* norm_query_w,  // [4, hidden] FP32
                                          const float* norm_conv_w,   // [4, hidden] FP32
                                          const float* conv_w,        // [4, 4 * hidden] FP32
                                          float* conv_hist,  // [10, 4 * hidden] FP32 ring buffer
                                          int hidden, int pos, float eps);

}  // namespace xedeek
