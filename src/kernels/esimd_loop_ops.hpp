#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xedeek::kernels {

inline constexpr int kInklingSconvTaps = 4;
inline constexpr int kInklingSconvRingSlots = 16;
inline constexpr int kInklingSconvDynGroups = 8;
inline constexpr int kInklingSconvDynRows = kInklingSconvTaps * kInklingSconvDynGroups;  // 32
inline constexpr int kInklingCrossPassRank = 64;
inline constexpr int kInklingAttnResMaxBlocks = 16;

// --- Real Inkling-2-Mini Exact Parity Kernels ---

// Fused RMSNorm(x, no_gamma) -> optional partial_out + multi-stream AttnRes depth attention
// over [blocks[0..n_blocks-1], r_part] using queries[s] (scale 1/sqrt(hidden)) + optional
// per-stream output RMSNorm(norms[s]). If queries == nullptr (layer 0), outputs r_part * norms[0].
sycl::event launch_inkling_depth_norm(sycl::queue& q, const sycl::half* x, const sycl::half* blocks,
                                      int n_blocks, const float* queries, const float* norm0,
                                      const float* norm1, const float* norm2, sycl::half* out0,
                                      sycl::half* out1, sycl::half* out2, sycl::half* partial_out,
                                      int n_out, int hidden, float eps, int batch_m = 1);

// Fused Q/R L2-clip * scale * tau + K/V static/dynamic 4-tap sconv + K L2-clip + V RMSNorm + KV cache store.
// Modifies qrgs[0..q_dim+r_dim-1] in-place and stores K/V into k_cache/v_cache at slot = is_global ? p : p % max_kv_slots.
sycl::event launch_inkling_attn_prep_store(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, sycl::half* k_cache,
    sycl::half* v_cache, int num_heads, int num_kv_heads, int head_dim, int d_rel, int hidden,
    int max_kv_slots, bool is_global, float qk_clip, float rel_clip, float eps, int pos_imm,
    const int32_t* pos_dev = nullptr);

// Q8_0 (per-head int8 + float scale) variant of launch_inkling_attn_prep_store.
// Stores K/V as int8_t[max_kv_slots, num_kv_heads, head_dim] and scales as
// float[max_kv_slots, num_kv_heads] (1 FP32 scale per 128-dim head, 1.94x smaller than FP16).
sycl::event launch_inkling_attn_prep_store_q8(
    sycl::queue& q, sycl::half* qrgs, const sycl::half* k_proj, const sycl::half* v_proj,
    const sycl::half* in_k, const sycl::half* in_v, const float* k_sconv_w, const float* v_sconv_w,
    const sycl::half* k_sconv_proj, const sycl::half* v_sconv_proj, sycl::half* k_ring,
    sycl::half* v_ring, const float* q_clip_scale, const float* rel_clip_scale, int8_t* k_cache,
    float* k_scales, int8_t* v_cache, float* v_scales, int num_heads, int num_kv_heads,
    int head_dim, int d_rel, int hidden, int max_kv_slots, bool is_global, float qk_clip,
    float rel_clip, float eps, int pos_imm, const int32_t* pos_dev = nullptr);

// Exact Inkling-2-Mini cross-pass controller for loop passes 1..2 (n_streams = 1 or 3):
//   1. msg = depth_attn([saved, prior_last], cp_q[s], scale=1/sqrt(hidden))
//   2. cat = concat(rmsnorm(x[s], null), rmsnorm(msg, null)) [2*hidden]
//   3. d = w_down[s] @ cat [64] (no SiLU)
//   4. merged = (1 - tanh(w_up_forget[s] @ d)) * x[s] + tanh(w_up_gain[s] @ d) * msg
//   5. out[s] = rmsnorm(merged, norm_w[s], eps)
sycl::event launch_inkling_controller_v2(
    sycl::queue& q, const sycl::half* x0, const sycl::half* x1, const sycl::half* x2,
    const sycl::half* saved, const sycl::half* prior_last, const float* cp_q0, const float* cp_q1,
    const float* cp_q2, const sycl::half* w_down, const sycl::half* w_up_forget,
    const sycl::half* w_up_gain, const float* norm0, const float* norm1, const float* norm2,
    sycl::half* out0, sycl::half* out1, sycl::half* out2, sycl::half* msg_scratch,
    sycl::half* cat_scratch, float* d_scratch, int n_streams, int hidden, float eps,
    int batch_m = 1);

// Exact Inkling-2-Mini MoE router: raw = sigmoid(W @ x), top-k selected by (raw + bias),
// routing weights normalized from UNBIASED raw * (route_scale / (sum(raw) + 1e-20)).
// Optional dynamic top-p truncation: when top_p < 1.0f && min_k < top_k, keeps the
// fewest experts k_eff in [min_k, top_k] whose cumulative raw mass >= top_p * sum(raw),
// writes -1 to truncated expert_id slots, and renormalizes kept weights.
// Default (top_p = 1.0f, min_k = 8) is 100% bit-identical to fixed top-k.
sycl::event launch_inkling_moe_router_topk(sycl::queue& q, const sycl::half* x,
                                           const sycl::half* router_weight,
                                           const float* router_bias, int32_t* out_expert_ids,
                                           float* out_expert_weights, int num_experts, int hidden,
                                           int top_k, float route_scale, float* logits_scratch,
                                           int batch_m = 1, float top_p = 1.0f, int min_k = 8,
                                           int32_t* k_eff_accum = nullptr);

// Fused 3-stream W4A16_G128 GEMV for Inkling QRGS + K + V in a single launch:
//   qrgs_out = qrgs_w @ in_q, k_out = wk_w @ in_k, v_out = wv_w @ in_v.
// Eliminates 48 launches/token and tail-wave under-utilization across 48 visits.
sycl::event launch_inkling_qrgs_kv_w4a16(sycl::queue& q, const sycl::half* in_q,
                                         const sycl::half* in_k, const sycl::half* in_v,
                                         const uint32_t* qrgs_w, const sycl::half* qrgs_s,
                                         const uint32_t* wk_w, const sycl::half* wk_s,
                                         const uint32_t* wv_w, const sycl::half* wv_s,
                                         sycl::half* qrgs_out, sycl::half* k_out, sycl::half* v_out,
                                         int qrgs_rows, int kv_dim, int hidden);

// Exact Inkling-2-Mini MoE softcapped SwiGLU:
//   g_cap = gate_cap * tanh(gate / gate_cap), u_cap = up_cap * tanh(up / up_cap)
//   mid = (g_cap * sigmoid(gate)) * u_cap  (un-capped gate inside sigmoid!)
sycl::event launch_inkling_moe_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                              const uint32_t* experts_qw,
                                              const sycl::half* experts_sc,
                                              const int32_t* active_expert_ids, sycl::half* out_mid,
                                              int num_active, int inter, int hidden, float gate_cap,
                                              float up_cap);

// Fused O-projection W4A16_G128 GEMV + post-attention static 4-tap sconv + optional residual add.
// Eliminates 48 post_sconv_res launches and d_o_proj_ global memory roundtrips per token.
sycl::event launch_inkling_o_proj_sconv_res(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* o_w, const sycl::half* o_s,
                                            const float* w_static, sycl::half* ring,
                                            const sycl::half* res_in, sycl::half* out, int hidden,
                                            int q_dim, int pos_imm,
                                            const int32_t* pos_dev = nullptr);

// Fused MoE active-expert down-projection + post-MLP static 4-tap sconv + residual add.
// Eliminates 48 post_sconv_res launches and d_moe_down_ global memory roundtrips per token.
sycl::event launch_inkling_moe_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev = nullptr);

// Fused FP16 logits -> optional softcapped FP32 write + exact GPU argmax in 2 tiny launches
// (eliminates 2 full-vocab 800 KB global passes for f16_to_f32 + logit_softcap + argmax).
sycl::event launch_inkling_f16_softcap_argmax(sycl::queue& q, const sycl::half* logits_f16,
                                              float* logits_f32_out, int32_t* out_token,
                                              const uint32_t* draft_vocab_map, float* argmax_vals,
                                              int32_t* argmax_idxs, int active_vocab,
                                              int argmax_vocab, float softcap);

// --- Batched Speculative Verify (M = 1..8) Kernels for Real Inkling-2-Mini ---

// Exact FP32-FMA batched W4A16_G128 linear projection for Inkling verify (M=2..8).
// Uses the exact same dual-pipe FP32 nibble dequant + FMA math and split_k as M=1
// GEMV so 48-visit looped Inkling-2-Mini achieves 0-ULP bit-identical parity.
sycl::event launch_inkling_w4a16_batched_f32(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const sycl::half* scales,
                                             sycl::half* y, int m, int n, int k, int split_k = 4);

// Group M * top_k (<= 64) active expert assignments into unique expert buckets
// so W4A16 MoE weights are loaded once per unique expert across the verify batch.
sycl::event launch_inkling_moe_group_experts(sycl::queue& q, const int32_t* expert_ids, int m,
                                             int top_k, int32_t* uniq_expert_id, int32_t* uniq_cnt,
                                             int32_t* uniq_pair_idx, int32_t* num_uniq);

// Deduplicated batched MoE gate+up+softcapped SwiGLU for M verify tokens.
// Processes up to 2 tokens per W4A16 weight load (0 GRF spill, kSplitK=2 matches M=1).
sycl::event launch_inkling_moe_gate_up_swiglu_batched(
    sycl::queue& q, const sycl::half* x_batch, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* uniq_expert_id, const int32_t* uniq_cnt,
    const int32_t* uniq_pair_idx, const int32_t* num_uniq, sycl::half* out_mid, int max_uniq,
    int top_k, int inter, int hidden, float gate_cap, float up_cap);

// --- Built-in Official DSpark MTP Drafter Kernels for Inkling-2-Mini ---

inline constexpr int kInklingDsparkLayers = 3;
inline constexpr int kInklingDsparkBlockSize = 8;
inline constexpr int kInklingDsparkMaxDrafts = 7;
inline constexpr int kInklingDsparkMarkovRank = 256;
inline constexpr int kInklingDsparkCands = 256;

// Mix 4 target tap hidden states [4, tap_stride, hidden] using fuse_alpha [4, 4] + RMSNorm(dflare_norm[m]):
// m = 0..2 -> out_mix [3, b_count, hidden] FP16; m = 3 -> f_ring[(pos_start + b) & 15] FP16.
sycl::event launch_inkling_dspark_mix(sycl::queue& q, const sycl::half* taps, int b_count,
                                      int tap_stride, const float* fuse_alpha, const float* n0,
                                      const float* n1, const float* n2, const float* n3,
                                      sycl::half* out_mix, sycl::half* f_ring, int hidden,
                                      float eps, int pos_start);

// Per-head K RMSNorm + NeoX RoPE -> store ctx K & V into draft KV cache at slot = (pos_start + b) % cap.
sycl::event launch_inkling_dspark_store_ctx_kv(sycl::queue& q, const sycl::half* kv_in,
                                               const float* k_norm_ctx, const float* rope_cos,
                                               const float* rope_sin, sycl::half* k_cache,
                                               sycl::half* v_cache, int b_count, int n_kv,
                                               int head_dim, int cap, float eps, int pos_start);

// Initialize 8-row draft block: row 0 = rmsnorm(embed[anchor_tok], embed_norm), rows 1..7 = mask_embed.
sycl::event launch_inkling_dspark_init_block(sycl::queue& q, const sycl::half* h_embed_tokens,
                                             const float* embed_norm, const sycl::half* mask_embed,
                                             int32_t anchor_tok, sycl::half* block_x,
                                             int block_size, int hidden, float eps);

// In-place per-head Q/K RMSNorm + NeoX RoPE on 8-row block qkv [B, q_dim + 2*kv_dim].
sycl::event launch_inkling_dspark_block_qk_rope(sycl::queue& q, sycl::half* qkv,
                                                const float* q_norm, const float* k_norm,
                                                const float* rope_cos, const float* rope_sin,
                                                int block_size, int n_heads, int n_kv, int head_dim,
                                                float eps, int pos_start);

// DSpark block attention: attends all B rows over context KV [first..pos_start-1] + all B block rows.
sycl::event launch_inkling_dspark_attn(sycl::queue& q, const sycl::half* qkv,
                                       const sycl::half* k_cache, const sycl::half* v_cache,
                                       sycl::half* attn_out, int block_size, int n_heads, int n_kv,
                                       int head_dim, int cap, int max_win, int pos_start);

// Standard SwiGLU on contiguous [B, 2 * inter] -> [B, inter].
sycl::event launch_inkling_dspark_swiglu(sycl::queue& q, const sycl::half* gu, sycl::half* out,
                                         int block_size, int inter);

// Precompute Markov RNN inputs: zero state[256], c_f = rnn_w_f @ f_ring[(pos-1)&15],
// c_h[i] = rnn_w_h @ normed_h[i] for i in [0..num_drafts).
sycl::event launch_inkling_dspark_markov_pre(sycl::queue& q, const sycl::half* f_ring,
                                             const sycl::half* normed_h, const sycl::half* rnn_w_f,
                                             const sycl::half* rnn_w_h, float* c_f, float* c_h,
                                             float* state, int num_drafts, int hidden, int rank,
                                             int pos_start);

// 1-pass striped Top-256 candidate extractor (32 slices x top-8) from FP16 base_logits [num_drafts, vocab_stride].
sycl::event launch_inkling_dspark_topk256_f16(sycl::queue& q, const sycl::half* base_logits_f16,
                                              float* cand_val, int32_t* cand_tok, int num_drafts,
                                              int vocab_stride, int argmax_vocab);

// Sequential Markov RNN step i: reads markov_w1[prev_tok] from Pinned Host DDR5,
// updates GRU-like state[256], and computes delta_h[hidden] = hidden_out_w @ tanh(lf) + hidden_out_b.
sycl::event launch_inkling_dspark_markov_step(
    sycl::queue& q, const sycl::half* h_markov_w1, const sycl::half* rnn_w_sp,
    const float* rnn_bias, const float* c_h_i, const float* c_f, const sycl::half* hidden_out_w,
    const float* hidden_out_b, const int32_t* prev_tok_dev, float* state, float* raw_rnn,
    sycl::half* delta_h, int hidden, int rank);

// Rerank 256 candidates using Target W4A16 lm_head dot(row[tok], delta_h) + cand_val[k] -> argmax token.
sycl::event launch_inkling_dspark_markov_rerank_argmax(sycl::queue& q, const uint32_t* lm_head_w,
                                                       const sycl::half* lm_head_s,
                                                       const sycl::half* delta_h,
                                                       const float* cand_val,
                                                       const int32_t* cand_tok, float* cand_scores,
                                                       int32_t* out_tok, int hidden);

// Standalone GPU static 4-tap sconv + optional residual add for batched [batch_m, hidden] FP16
// outputs (eliminates host sconv fallback when dense o_proj uses NVFP4_G16).
sycl::event launch_inkling_sconv_res_batched(sycl::queue& q, const sycl::half* cur_in,
                                             const float* w_static, sycl::half* ring,
                                             const sycl::half* res_in, sycl::half* out, int hidden,
                                             int batch_m, int pos_imm,
                                             const int32_t* pos_dev = nullptr);

}  // namespace xedeek::kernels
