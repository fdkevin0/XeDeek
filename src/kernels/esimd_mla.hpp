#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

// ---------------------------------------------------------------------------
// Unified Multi-Head Latent Attention (MLA) & noaux_tc MoE Router Kernels
// (GLM-4.7-Flash `glm4_moe_lite` and DeepSeek-V3 / R1 `deepseek_v3`).
// Compressed KV cache layout: planar Q8_0_G32 `c_kv[512]` (512B i8 + 32B f16
// scales) + FP16 `k_pe[64]` (128B) = 672 B / token / layer.
// ---------------------------------------------------------------------------

// 1. Fused kv_a RMSNorm + Q8_0_G32 c_kv quantize-write + interleaved/half-split
//    RoPE on k_pe[64] and in-place q_pe[H, 64] inside q_b[M, H * (d_nope + 64)].
sycl::event launch_mla_rope_kv_write(sycl::queue& q, const sycl::half* kv_a,
                                     const sycl::half* kv_a_norm_w, sycl::half* q_b,
                                     const sycl::half* rope_cos, const sycl::half* rope_sin,
                                     int8_t* c_kv_i8, sycl::half* c_kv_sc, sycl::half* k_pe_f16,
                                     int m, int pos_start, int n_heads, int d_nope, float eps,
                                     int rope_interleave);

// 2. Per-head batched Q absorption GEMV:
//    q_abs[m, h, 512] = W_uk_T[h, 512, d_nope] @ q_nope[m, h, d_nope]
//    where q_nope lives at q_b[(m * H + h) * (d_nope + 64) + 0..d_nope] and
//    W_uk_T is Q8_0_G64 row-major [H, 512, d_nope] with FP16 scales [H, 512, d_nope/64].
sycl::event launch_mla_absorb_q(sycl::queue& q, const sycl::half* q_b, const int8_t* w_uk_t_q8,
                                const sycl::half* w_uk_t_sc, sycl::half* q_abs, int m, int n_heads,
                                int d_nope);

// 3. Latent-sliced Split-KV Absorbed FlashDecoding (M = 1..8, G_H = 4 head reuse).
//    When num_splits == 1, writes normalized FP16 directly to `o_latent`;
//    when num_splits > 1, writes FP32 partials `(part_o, part_m, part_l)`.
sycl::event launch_mla_absorbed_decode(sycl::queue& q, const sycl::half* q_abs,
                                       const sycl::half* q_b, const int8_t* c_kv_i8,
                                       const sycl::half* c_kv_sc, const sycl::half* k_pe_f16,
                                       sycl::half* o_latent, float* part_o, float* part_m,
                                       float* part_l, int m, int pos_start, int n_heads, int d_nope,
                                       float softmax_scale, int num_splits);

// 4. Online-softmax split reduction: [M, H, S, 512] FP32 -> [M, H, 512] FP16.
sycl::event launch_mla_split_reduce(sycl::queue& q, const float* part_o, const float* part_m,
                                    const float* part_l, sycl::half* o_latent, int m, int n_heads,
                                    int num_splits);

// 5. Per-head batched V expansion GEMV:
//    o_h[m, h, d_v] = W_uv[h, d_v, 512] @ o_latent[m, h, 512]
//    Reads W_uv[h] directly from tiled `kv_b_proj` (`W4A16_G128` or `Q8_G128`)
//    at tile offset `h * ((d_nope + d_v) / 16) + (d_nope / 16)` (zero duplicate VRAM).
sycl::event launch_mla_expand_v(sycl::queue& q, const sycl::half* o_latent, const uint32_t* kv_b_qw,
                                const sycl::half* kv_b_sc, sycl::half* o_h, int m, int n_heads,
                                int d_nope, int d_v, int is_q8);

// 6. XMX DPAS Absorbed Causal FlashPrefill over compressed 672 B/tok KV cache.
//    Writes `o_latent[M, H, 512]` FP16 for any `M >= 1` and `pos_start >= 0`.
sycl::event launch_mla_flash_prefill(sycl::queue& q, const sycl::half* q_abs, const sycl::half* q_b,
                                     const int8_t* c_kv_i8, const sycl::half* c_kv_sc,
                                     const sycl::half* k_pe_f16, sycl::half* o_latent, int m,
                                     int pos_start, int n_heads, int d_nope, float softmax_scale);

// 7. MLA `noaux_tc` MoE Router (FP32 sigmoid + e_score_correction_bias + group top-2
//    masking + top-k + unbiased norm_topk_prob (+1e-20) * routed_scaling_factor).
sycl::event launch_mla_router_noaux_tc(sycl::queue& q, const sycl::half* x,
                                       const sycl::half* gate_w, const float* e_bias,
                                       int32_t* out_ids, float* out_wts, int32_t* out_keff, int m,
                                       int hidden, int num_experts, int top_k, int n_group,
                                       int topk_group, int norm_topk_prob,
                                       float routed_scaling_factor);

// 7b. Multi-WG M=1 MLA Router Stage 1 (all 32 Xe-cores compute expert logits[E] FP32)
//     + Stage 2 (single-thread SIMD sigmoid/bias/top-k selection from L2-hot logits).
sycl::event launch_mla_router_logits_m1(sycl::queue& q, const sycl::half* x,
                                        const sycl::half* gate_w, float* out_logits, int hidden,
                                        int num_experts);
sycl::event launch_mla_router_select_m1(sycl::queue& q, const float* logits, const float* e_bias,
                                        int32_t* out_ids, float* out_wts, int32_t* out_keff,
                                        int num_experts, int top_k, int n_group, int topk_group,
                                        int norm_topk_prob, float routed_scaling_factor);

// 8. Elementwise FP16 SwiGLU activation: `out = silu(gate) * up` (for Q8 dense/shared MLPs).
sycl::event launch_mla_silu_mul_f16(sycl::queue& q, const sycl::half* gate, const sycl::half* up,
                                    sycl::half* out, int m, int inter);

// 9. Dequantize compressed MLA Q8_0_G32 `c_kv[kv_start..kv_start+n, 512]` -> FP16 `[n, 512]`
//    for un-absorbed `kv_b_proj` XMX prefill slabs.
sycl::event launch_mla_dequant_c_kv(sycl::queue& q, const int8_t* c_kv_i8,
                                    const sycl::half* c_kv_sc, sycl::half* out_f16, int kv_start,
                                    int n_tokens);

// 10. Un-absorbed XMX DPAS Causal FlashPrefill over one expanded `kv_b[slab_len, H*(d_nope+d_v)]`
//     slab (BM=64, BN=16, supports GLM-4.7-Flash `<192,256>` and DeepSeek-V3 `<128,128>`).
//     Streams multi-slab running FP32 state `(state_o, state_m, state_l)` and writes final
//     normalized FP16 `o_h[m, H, d_v]` on `is_last_slab != 0`.
sycl::event launch_mla_unabsorbed_flash_prefill_slab(
    sycl::queue& q, const sycl::half* q_b, const sycl::half* kv_b, const sycl::half* k_pe_f16,
    float* state_o, float* state_m, float* state_l, sycl::half* o_h, int m, int pos_start,
    int kv_slab_start, int slab_len, int n_heads, int d_nope, int d_v, float softmax_scale,
    int is_last_slab);

}  // namespace xedeek::kernels
