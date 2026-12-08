#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels {

// Qwen3.8 head_dim=256 Q/K RMSNorm + Partial-RoPE (25%, n_rot=64: dims 0..63 rotated,
// dims 64..255 pass-through) + INT8 per-head-token Paged KV write (page_tokens = 64).
//   qkv:           [m, (n_heads + 2*n_kv_heads) * 256] FP16
//   q_norm:        optional [256] FP32 Q RMSNorm weight (nullptr -> skip)
//   k_norm:        optional [256] FP32 K RMSNorm weight (nullptr -> skip)
//   rope_cos/sin:  [max_pos, 32] FP32 (n_rot / 2 = 32)
//   q_out:         [m, n_heads * 256] FP16
//   k_pages/v_pages:   [num_pages, n_kv_heads, 64, 256] INT8
//   k_scales/v_scales: [num_pages, n_kv_heads, 64] FP16
//   page_table:    [max_pages] INT32
//   pos_start_dev: optional device pointer to int32 step index (for SYCL Graph capture)
sycl::event launch_qwen38_qknorm_prope_kvwrite(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table, int m,
    int pos_start_imm, const int32_t* pos_start_dev, int n_heads, int n_kv_heads,
    float eps = 1e-6f);

// Heterogeneous WG fusion of `launch_qwen38_qknorm_prope_kvwrite` +
// `launch_qsa_indexer_prep_qk` (4Q x 128 compressed FP32 K-cache update).
// Dispatches `m * ceil(total_heads / 8) + 1` WGs of 8 ESIMD threads each:
//   - WGs `0 .. m * head_wgs - 1`: Q/K RMSNorm + 25% Partial-RoPE + INT8 Paged KV write.
//   - WG `m * head_wgs`: QSA indexer Q/K RMSNorm + compress-N FP32 `k_idx_cache` update
//     (and optional `q_idx_out` for last token `m - 1`).
// Zero cross-WG synchronization, 0 B SLM, 0 B GRF spill.
sycl::event launch_qwen38_qknorm_prope_kvwrite_with_idx(
    sycl::queue& q, const sycl::half* qkv, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, sycl::half* q_out, int8_t* k_pages,
    sycl::half* k_scales, int8_t* v_pages, sycl::half* v_scales, const int32_t* page_table,
    const sycl::half* idx_qk_f16, const float* idx_q_norm, const float* idx_k_norm,
    float* q_idx_out, float* k_idx_cache, int idx_compress, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads, float eps = 1e-6f);

// Qwen3.8 head_dim=256 GQA (24Q/4KV for 27B & 24Q/2KV for Flash-Next) FlashDecoding
// with SPLIT_KV=16 SLM merge + fused output gate (swish for 27B, sigmoid for Flash-Next).
//   q_rot:         [m, n_heads * 256] FP16
//   attn_gate:     optional [m, n_heads * 256] FP16 output gate (nullptr -> ungated)
//   k_pages/v_pages:   [num_pages, n_kv_heads, 64, 256] INT8
//   k_scales/v_scales: [num_pages, n_kv_heads, 64] FP16
//   page_table:    [max_pages] INT32
//   attn_out:      [m, n_heads * 256] FP16
//   pos_start_dev: optional device pointer to int32 step index (for SYCL Graph capture)
sycl::event launch_qwen38_gqa_decode_256(sycl::queue& q, const sycl::half* q_rot,
                                         const sycl::half* attn_gate, const int8_t* k_pages,
                                         const sycl::half* k_scales, const int8_t* v_pages,
                                         const sycl::half* v_scales, const int32_t* page_table,
                                         sycl::half* attn_out, int m, int pos_start_imm,
                                         const int32_t* pos_start_dev, int n_heads, int n_kv_heads,
                                         AttnGateType gate_type = AttnGateType::kSwish);

// 2-Stage GQA-Grouped Split-KV FlashDecoding (head_dim=256, SPLIT_KV=32):
// Stage 1 groups all `gqa_ratio` Q-heads sharing 1 KV-head inside one WG (1x L1-shared KV read,
// 0 B SLM, 0 barriers, `m * n_kv_heads * 32` WGs -> 64 WGs on 32 Xe-cores).
// Stage 2 merges the 32 partial (m, l, O) splits from L2 cache across `m * n_heads * 2` WGs (32 WGs)
// and applies the fused output gate.
//   split_scratch: [m * n_heads * 32 * (2 + 256)] FP32 (>= 528 KiB for m=1, n_heads=16)
sycl::event launch_qwen38_gqa_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, float* split_scratch, sycl::half* attn_out, int m, int pos_start_imm,
    const int32_t* pos_start_dev, int n_heads, int n_kv_heads,
    AttnGateType gate_type = AttnGateType::kSwish);

// Gather-free indirect Sparse Qwen3.8 head_dim=256 GQA FlashDecoding
// (SPLIT_KV=16 SLM merge + fused output gate; 0-ULP equivalent to gathered decode).
//   row_slots:       [m, row_slot_stride] INT32 logical KV positions
//   row_counts:      [m] INT32 active selected token count per row
//   row_slot_stride: stride (in int32 elements) between rows of `row_slots`
sycl::event launch_qwen38_gqa_sparse_decode_256(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads,
    AttnGateType gate_type = AttnGateType::kSwish);

// Gather-free dual-source (VRAM + Host USM) indirect Sparse Qwen3.8 head_dim=256
// GQA FlashDecoding (SPLIT_KV=16 SLM merge + fused output gate; 0-ULP equivalent).
//   pos < vram_cap_tokens  -> reads VRAM `*_v` via `page_table_v`
//   pos >= vram_cap_tokens -> reads GPU-mapped Host USM `*_h` via `page_table_h`
sycl::event launch_qwen38_gqa_usm_sparse_decode_256(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, sycl::half* attn_out, int m, int n_heads, int n_kv_heads,
    AttnGateType gate_type = AttnGateType::kSwish);

// 2-Stage GQA-Grouped Split-KV Sparse FlashDecoding (head_dim=256, P=16 WGs/KV-head).
// Groups all `gqa_ratio` Q-heads sharing 1 KV-head inside one WG (L1-shared KV,
// contiguous-4 fast path for compress=4 blocks) and reuses Split-KV Stage 2.
sycl::event launch_qwen38_gqa_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type = AttnGateType::kSwish);

// 2-Stage GQA-Grouped Split-KV Dual-Source (VRAM + Host USM) Sparse FlashDecoding (head_dim=256).
sycl::event launch_qwen38_gqa_usm_sparse_decode_256_split(
    sycl::queue& q, const sycl::half* q_rot, const sycl::half* attn_gate, const int8_t* k_pages_v,
    const sycl::half* k_scales_v, const int8_t* v_pages_v, const sycl::half* v_scales_v,
    const int32_t* page_table_v, int vram_cap_tokens, const int8_t* k_pages_h,
    const sycl::half* k_scales_h, const int8_t* v_pages_h, const sycl::half* v_scales_h,
    const int32_t* page_table_h, const int32_t* row_slots, const int32_t* row_counts,
    int row_slot_stride, float* split_scratch, sycl::half* attn_out, int m, int n_heads,
    int n_kv_heads, AttnGateType gate_type = AttnGateType::kSwish);

// Qwen3.8 head_dim=256 Causal XMX DPAS Prefill Attention over INT8 Paged KV
// with fused output gate (swish for 27B, sigmoid for Flash-Next).
//   BM=32 queries/WG (16 threads x 2 queries/thread), BN=16 KV tokens/tile,
//   24.6 KiB SLM (<32 KiB -> 2 WGs/Xe-core), 0 bytes GRF spill.
sycl::event launch_qwen38_gqa_prefill_256(sycl::queue& q, const sycl::half* q_rot,
                                          const sycl::half* attn_gate, const int8_t* k_pages,
                                          const sycl::half* k_scales, const int8_t* v_pages,
                                          const sycl::half* v_scales, const int32_t* page_table,
                                          sycl::half* attn_out, int m, int pos_start, int n_heads,
                                          int n_kv_heads,
                                          AttnGateType gate_type = AttnGateType::kSwish);

}  // namespace xedeek::kernels
