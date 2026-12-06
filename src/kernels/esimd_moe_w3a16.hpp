#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

// Batched active-expert W3A16_G64 (2+1 split-plane, 3.250 bpw) fused gate + up + SwiGLU
// (M = 1 decode). Mirrors launch_moe_w4a16_gate_up_swiglu signature & semantics.
//   x:                 [hidden] FP16 shared input activation
//   experts_qw:        [num_slots, W3A16G64Spec::qweights_u32_count(2*inter, hidden)]
//                      tile-interleaved gate/up (TILE_N=16)
//   experts_sc:        [num_slots, W3A16G64Spec::scales_f16_count(2*inter, hidden)]
//                      tile-interleaved FP16 scales
//   active_expert_ids: [num_active] int32 indirect slot indices (< 0 skips slot)
//   out_mid:           [num_active, inter] FP16 per-expert SwiGLU activations
//   gate_cap / up_cap: optional softcap (> 0 enables cap * tanh(v / cap))
//   split_k:           0 = auto, or explicit power of two in {1, 2, 4, 8}
sycl::event launch_moe_w3a16_gate_up_swiglu(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float gate_cap = 0.0f, float up_cap = 0.0f, int split_k = 0);

// Batched active-expert W3A16_G64 down-projection with routing-weight weighted accumulation
// into y[hidden] (plus optional residual_add[hidden]) in a single lock-free SLM-reduced kernel.
// Mirrors launch_moe_w4a16_down_accum signature & semantics.
//   x_mid:                 [num_active, inter] FP16 per-expert activations
//   experts_qw:            [num_slots, W3A16G64Spec::qweights_u32_count(hidden, inter)]
//   experts_sc:            [num_slots, W3A16G64Spec::scales_f16_count(hidden, inter)]
//   active_expert_ids:     [num_active] int32 indirect slot indices (< 0 skips slot)
//   active_expert_weights: [num_active] float routing weights
//   y:                     [hidden] FP16 weighted sum output
//   residual_add:          optional [hidden] FP16 residual tensor (nullptr if unused)
//   split_k:               0 = auto, or explicit power of two in {1, 2, 4}
sycl::event launch_moe_w3a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add = nullptr, int split_k = 0);

// Grouped multi-token W3A16_G64 fused gate + up + SwiGLU for speculative verify (M in 2..8)
// and grouped prefill (M = 128). Mirrors launch_moe_w4a16_gate_up_swiglu_grouped.
//   x:              [m, hidden] FP16
//   experts_qw/sc:  [hot_cap, ...] tile-interleaved W3A16_G64 hot expert slabs
//   group_slots:    [num_groups] int32 VRAM slot per unique hot expert
//   group_tok_cnt:  [num_groups] int32 number of tokens (1..8) routed to this expert
//   group_tok_ids:  [num_groups * 8] int32 token indices (0..m-1)
//   group_pair_ids: [num_groups * 8] int32 destination row in out_mid
//   out_mid:        [total_hot_pairs, inter] FP16 per-(token, expert) SwiGLU output
sycl::event launch_moe_w3a16_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap = 0.0f, float up_cap = 0.0f);

// Grouped multi-token W3A16_G64 down-projection + deterministic FP32 reduction into y[m, hidden].
// Stage 1 writes weighted FP16 partials into pair_out_scratch (reinterpreted as sycl::half*);
// Stage 2 reduces per-token hot pairs in deterministic FP32 order. Mirrors launch_moe_w4a16_down_grouped_accum.
sycl::event launch_moe_w3a16_down_grouped_accum(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, float* pair_out_scratch, sycl::half* y, int m, int top_k,
    int num_groups, int hidden, int inter, const sycl::half* residual_add = nullptr);

}  // namespace xedeek::kernels
