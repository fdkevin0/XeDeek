#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

// MoE MXFP4_G32 active-expert fused Gate+Up+Clamped-SwiGLU (M=1 decode).
// `experts_bias` is optional `[num_experts, 2 * inter]` FP16 stored tile-interleaved
// matching `pack_mxfp4_gate_up_from_hf_blocks` (tile `2*nt` = gate bias, `2*nt+1` = up bias).
// When `limit > 0.0f`: GptOss clamped SwiGLU (`g = min(g, limit)`, `u = clamp(u, -limit, limit)`,
// `out = (u + 1.0f) * g * sigmoid(alpha * g)`).
sycl::event launch_moe_mxfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const sycl::half* experts_bias,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float alpha,
                                            float limit);

// MoE MXFP4_G32 active-expert Down-Projection + per-expert bias + weighted SLM reduce (M=1).
// Adds `experts_bias[slot]` inside each expert BEFORE multiplying by `active_expert_weights[a]`.
sycl::event launch_moe_mxfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const sycl::half* experts_bias,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add);

// MoE MXFP4_G32 grouped multi-token fused Gate+Up+Clamped-SwiGLU via XMX DPAS (M >= 2).
sycl::event launch_moe_mxfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float alpha, float limit);

// MoE MXFP4_G32 grouped multi-token Down-Projection Stage 1 via XMX DPAS (M >= 2).
// Adds per-expert `experts_bias[slot]` before multiplying by `group_tok_wts`.
// Outputs `[total_pairs, hidden]` FP16 for reduction by `MoeW4a16DownReduceStage2`.
sycl::event launch_moe_mxfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const sycl::half* experts_bias, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter);

// GptOss MoE router: `logits = x @ router_w^T + router_bias`, `top_k` selection, then
// `softmax(top_k_logits)` (handles `num_experts <= 64`, `top_k <= 16`, `M >= 1`).
sycl::event launch_gpt_oss_router_topk(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* router_w, const sycl::half* router_bias,
                                       int32_t* out_ids, float* out_wts, int num_experts,
                                       int hidden, int top_k, int m);

}  // namespace xedeek::kernels
