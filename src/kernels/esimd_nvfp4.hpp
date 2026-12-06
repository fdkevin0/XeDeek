#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

// Dense NVFP4_G16 (E2M1 nibbles + FP8_E4M3FN group-16 scales + per-tensor FP32 scale_2)
// linear projection: Y[m, n] = (X[m, k] * W_nvfp4^T) * global_scale + residual_add.
//   x:            [m, k] FP16
//   qweight:      [Nvfp4G16Spec::qweight_u32_count(n, k)] tiled u32
//   scales:       [Nvfp4G16Spec::scale_u8_count(n, k)] tiled FP8_E4M3FN u8
//   global_scale: per-tensor FP32 weight_scale_2 multiplier
//   y:            [m, n] FP16
//   residual_add: optional [m, n] FP16 residual tensor (nullptr if unused)
sycl::event launch_nvfp4_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const uint8_t* scales, float global_scale, sycl::half* y, int m,
                                int n, int k, const sycl::half* residual_add = nullptr);

// Active-expert NVFP4_G16 fused Gate + Up + (Softcapped) SwiGLU for M = 1 decode.
//   x:                     [hidden] FP16 shared input activation
//   experts_qw:            [num_slots, Nvfp4G16Spec::qweight_u32_count(2*inter, hidden)]
//                          TILE_N=16 interleaved gate/up packed E2M1 u32
//   experts_sc:            [num_slots, Nvfp4G16Spec::scale_u8_count(2*inter, hidden)]
//                          TILE_N=16 interleaved FP8_E4M3FN scales
//   experts_global_scales: [num_slots, 2] FP32 ([slot*2+0] = gate scale_2, [slot*2+1] = up scale_2)
//   active_expert_ids:     [num_active] int32 slot indices (< 0 skips slot)
//   out_mid:               [num_active, inter] FP16
sycl::event launch_moe_nvfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const float* experts_global_scales,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden,
                                            float gate_cap = 0.0f, float up_cap = 0.0f,
                                            int split_k = 0);

// Active-expert NVFP4_G16 down-projection with routing-weight weighted SLM reduction (M = 1).
//   x_mid:                 [num_active, inter] FP16
//   experts_qw:            [num_slots, Nvfp4G16Spec::qweight_u32_count(hidden, inter)]
//   experts_sc:            [num_slots, Nvfp4G16Spec::scale_u8_count(hidden, inter)]
//   experts_global_scales: [num_slots] FP32 per-expert down scale_2
//   active_expert_ids:     [num_active] int32 slot indices (< 0 skips slot)
//   active_expert_weights: [num_active] FP32 routing weights
//   y:                     [hidden] FP16
//   residual_add:          optional [hidden] FP16 residual tensor (nullptr if unused)
sycl::event launch_moe_nvfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const float* experts_global_scales,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add = nullptr, int split_k = 0);

// Active-expert NVFP4_G16 down-projection fused with Inkling static 4-tap sconv + optional
// residual add (M = 1, zero host round-trips, zero intermediate VRAM write/read).
sycl::event launch_moe_nvfp4_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev = nullptr, int split_k = 0);

// Grouped multi-token NVFP4_G16 fused Gate + Up + (Softcapped) SwiGLU via SLM-cooperative
// XMX DPAS (supports both M = 2..8 verify and M >= 16 prefill with arbitrary group_stride).
sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap = 0.0f,
    float up_cap = 0.0f);

// Grouped multi-token NVFP4_G16 down-projection Stage 1 via SLM-cooperative XMX DPAS.
// Writes weighted FP16 partials scaled by (group_tok_wts * experts_global_scales[slot]) into
// pair_out_half; follow with Stage 2 deterministic FP32 reducer (`MoeW4a16DownReduceStage2`).
sycl::event launch_moe_nvfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter);

}  // namespace xedeek::kernels
