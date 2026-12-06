#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels {

using ::xedeek::DeviceHotBatchMeta;

// Batched active-expert W4A16_G128 fused gate + up + SwiGLU (M = 1 decode).
// Supports both standard SwiGLU (gate_cap == 0, up_cap == 0, e.g. Qwen3-30B-A3B)
// and Softcapped SwiGLU (gate_cap > 0 / up_cap > 0, e.g. Inkling-2-Mini 4.0 / 25.0).
//   x:                 [hidden] FP16 shared input activation
//   experts_qw:        [num_slots, qweight_u32_count(2*inter, hidden)] tile-interleaved gate/up
//   experts_sc:        [num_slots, scale_f16_count(2*inter, hidden)] tile-interleaved FP16 scales
//   active_expert_ids: [num_active] int32 indirect slot indices (< 0 skips slot)
//   out_mid:           [num_active, inter] FP16 per-expert SwiGLU activations
//   split_k:           0 = auto, or explicit power of two in {1, 2, 4, 8}
sycl::event launch_moe_w4a16_gate_up_swiglu(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* active_expert_ids, sycl::half* out_mid, int num_active, int inter, int hidden,
    float gate_cap = 0.0f, float up_cap = 0.0f, int split_k = 0);

// Batched active-expert W4A16_G128 down-projection with routing-weight weighted accumulation
// into y[hidden] (plus optional residual_add[hidden]) in a single lock-free SLM-reduced kernel.
//   x_mid:                 [num_active, inter] FP16 per-expert activations
//   experts_qw:            [num_slots, qweight_u32_count(hidden, inter)] W4A16_G128 packed
//   experts_sc:            [num_slots, scale_f16_count(hidden, inter)] FP16 scales
//   active_expert_ids:     [num_active] int32 indirect slot indices (< 0 skips slot)
//   active_expert_weights: [num_active] float routing weights
//   y:                     [hidden] FP16 weighted sum output
//   residual_add:          optional [hidden] FP16 residual tensor (nullptr if unused)
//   split_k:               0 = auto, or explicit power of two in {1, 2, 4}
sycl::event launch_moe_w4a16_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const sycl::half* experts_sc,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add = nullptr, int split_k = 0);

// Grouped multi-token W4A16_G128 fused gate + up + SwiGLU for speculative verify (M in 2..8).
// Loads each unique hot expert's weights ONCE per up-to-4 routed tokens instead of M times.
//   x:              [m, hidden] FP16
//   experts_qw/sc:  [hot_cap, ...] tile-interleaved W4A16_G128 hot expert slabs
//   group_slots:    [num_groups] int32 VRAM slot per unique hot expert
//   group_tok_cnt:  [num_groups] int32 number of tokens (1..8) routed to this expert
//   group_tok_ids:  [num_groups * 8] int32 token indices (0..m-1)
//   group_pair_ids: [num_groups * 8] int32 destination row in out_mid
//   out_mid:        [total_hot_pairs, inter] FP16 per-(token, expert) SwiGLU output
sycl::event launch_moe_w4a16_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const sycl::half* experts_sc,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const int32_t* group_tok_ids,
    const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, int inter, int hidden,
    float gate_cap = 0.0f, float up_cap = 0.0f);

// Grouped multi-token W4A16_G128 down-projection + deterministic FP32 reduction into y[m, hidden].
// Stage 1 loads each unique hot expert's down weights ONCE per up-to-4 routed tokens and writes
// weighted FP16 partials into pair_out_scratch (reinterpreted as sycl::half[total_hot_pairs, hidden],
// L2-resident, <= 256 KB for M<=8). Stage 2 reduces each token's hot pairs + optional residual_add
// in deterministic FP32 order -> FP16.
sycl::event launch_moe_w4a16_down_grouped_accum(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, float* pair_out_scratch, sycl::half* y, int m, int top_k,
    int num_groups, int hidden, int inter, const sycl::half* residual_add = nullptr);

// Lightweight device-side hot-expert DispatchPack builder (< 1 us, 0 GRF spill).
// Maps router output (d_routed_ids[0..k_eff-1], d_routed_wts[0..k_eff-1]) through
// d_slot_table_layer[eid] (>= 0: VRAM hot slot, < 0: cold), compacting hot hits into
// d_hot_slots[0..hot_cnt-1] / d_hot_wts[0..hot_cnt-1], padding [hot_cnt..top_k-1] with
// slot=-1 / weight=0.0f so existing W4A16/W3A16 MoE kernels can be enqueued immediately
// with num_active=top_k (skipping slot < 0), and writing *d_hot_cnt = hot_cnt if non-null.
//   d_routed_ids:       [top_k] int32 routed expert IDs (< 0 skipped)
//   d_routed_wts:       [top_k] float routing weights
//   d_k_eff:            optional [1] int32 effective routed count (nullptr => top_k)
//   d_slot_table_layer: [num_experts] int16 residency table (>= 0 VRAM slot, < 0 cold)
//   d_hot_slots:        [top_k] int32 output hot VRAM slots (-1 for unused/cold)
//   d_hot_wts:          [top_k] float output hot routing weights (0.0f for unused/cold)
//   d_hot_cnt:          optional [1] int32 output hot-hit count (nullptr if unused)
//   top_k:              maximum routed experts per token
sycl::event launch_moe_build_hot_pack_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                          const float* d_routed_wts, const int32_t* d_k_eff,
                                          const int16_t* d_slot_table_layer, int32_t* d_hot_slots,
                                          float* d_hot_wts, int32_t* d_hot_cnt, int top_k);

// DeviceHotBatchMeta is defined in `kernels/esimd_abi_types.hpp` (13,860 B).

// Lightweight 32-thread parallel ESIMD kernel (0 B GRF spill) that groups
// hot (tok, expert) pairs across m <= 8 tokens by unique VRAM slot directly in
// device memory so GPU hot gate_up_swiglu_grouped + down_grouped_accum can be
// enqueued with max_groups = m * top_k BEFORE route_ev.wait().
//   d_routed_ids:       [m, top_k] int32 routed expert IDs (< 0 skipped)
//   d_routed_wts:       [m, top_k] float routing weights
//   d_k_eff:            optional [m] int32 per-token effective count (nullptr => top_k)
//   d_slot_table_layer: [num_experts] int16 residency table (>= 0 VRAM slot, < 0 cold)
//   d_out_meta:         [1] DeviceHotBatchMeta output in device memory
//   m:                  number of tokens in microbatch (1 <= m <= 8)
//   top_k:              maximum routed experts per token (1 <= top_k <= 16)
sycl::event launch_moe_build_batch_hot_meta_dev(sycl::queue& q, const int32_t* d_routed_ids,
                                                const float* d_routed_wts, const int32_t* d_k_eff,
                                                const int16_t* d_slot_table_layer,
                                                DeviceHotBatchMeta* d_out_meta, int m, int top_k);

// Zero-sync 32-thread parallel device-side PrefillMoeMeta builder for full-resident chunks
// (m <= 512, num_experts <= 512, top_k <= 16, group_stride == 8).
// Packs all hot (tok, expert) pairs by expert into contiguous groups in [0..max_groups_bound)
// and clears unused tail slots (< 0) so grouped gate_up + down_accum can launch immediately
// with zero host readback or ev_route.wait().
sycl::event launch_moe_build_prefill_hot_meta_dev(
    sycl::queue& q, const int32_t* d_routed_ids, const float* d_routed_wts, const int32_t* d_k_eff,
    const int16_t* d_slot_table_layer, int32_t* group_slots, int32_t* group_tok_cnt,
    int32_t* group_tok_ids, int32_t* group_pair_ids, float* group_tok_wts, int32_t* tok_hot_cnt,
    int32_t* tok_hot_pair_ids, int m, int num_experts, int top_k, int max_groups_bound);

// M=1 Batched active-expert W4A16_G128 down-projection with fused 4-stream HC
// dual-block post-injection epilogue and optional folded W4A16_G128 shared_dn:
//   x_hc[s, n..n+16] += mlp_post[s] * moe_out + sh_post[s] * sh_out
// where sh_out is computed directly from (shared_mid, shared_dn_qw, shared_dn_sc)
// when shared_dn_qw != nullptr, or loaded from shared_out otherwise.
sycl::event launch_moe_w4a16_down_accum_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* x_hc, const float* mlp_post,
    const sycl::half* shared_out, const float* sh_post, int num_active, int hidden, int inter,
    int split_k = 0, const sycl::half* shared_mid = nullptr, const uint32_t* shared_dn_qw = nullptr,
    const sycl::half* shared_dn_sc = nullptr);

// Multi-token grouped Stage 2 reduction with fused 4-stream HC dual-block post-injection:
//   x_hc[tok, s, col..] += mlp_post[tok * mlp_post_stride + s] * moe_out
//                        + sh_post[tok * sh_post_stride + s] * shared_out (if shared_out != nullptr).
sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const sycl::half* shared_out, const float* sh_post, int sh_post_stride, int m, int top_k,
    int hidden);

// M=1..2 grouped Stage 2 reduction with folded W4A16_G128 shared_dn GEMV and
// fused 4-stream HC dual-block post-injection (loads shared_dn weights once
// across M=2 tokens, eliminating standalone shared_dn launch and shared_out DRAM roundtrip).
sycl::event launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
    sycl::queue& q, const sycl::half* pair_out_half, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, sycl::half* x_hc, const float* mlp_post, int mlp_post_stride,
    const float* sh_post, int sh_post_stride, int m, int top_k, int hidden, int inter,
    int split_k = 0);

// 1-Stage M=2 grouped W4A16_G128 MoE Down + folded shared_dn + 4-stream HC post-inject.
// Eliminates intermediate pair_out_half DRAM roundtrip and Stage-2 kernel launch.
sycl::event launch_moe_w4a16_down_m2_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int num_groups, int hidden,
    int inter, int split_k = 0);

// 1-Stage M=2..4 grouped W4A16_G128 MoE Down + folded shared_dn + 4-stream HC post-inject.
sycl::event launch_moe_w4a16_down_mb_hc_inject(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, const float* group_tok_wts,
    sycl::half* x_hc, const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out,
    const float* sh_post, int sh_post_stride, const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, int m, int num_groups, int hidden,
    int inter, int split_k = 0);

}  // namespace xedeek::kernels
