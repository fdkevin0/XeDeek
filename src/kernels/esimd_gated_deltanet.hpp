#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels {

// Causal depthwise conv1d (kernel_size=4) + SiLU + 4-slot ring state update
// for Gated DeltaNet fused QKV ([m, channels], channels = 10240 for 16K/48V x 128).
//   qkv_in:       [m, channels] FP16 input (m >= 1)
//   conv_w:       [4, channels] FP32 tap-major weights (tap 0 = t-3 .. tap 3 = t)
//   conv_bias:    optional [channels] FP32 bias (nullptr -> 0)
//   conv_state:   [4, channels] FP16 4-slot ring buffer (updated in-place)
//   qkv_out:      [m, channels] FP16 SiLU(conv1d(qkv_in))
//   ring_pos_imm: ring slot index for tok=0 when ring_pos_dev == nullptr
//   ring_pos_dev: optional device pointer to int32 step index (for SYCL Graph capture)
// Requires: channels >= 64 && (channels % 64) == 0, m >= 1.
sycl::event launch_gdn_conv1d_silu(sycl::queue& q, const sycl::half* qkv_in, const float* conv_w,
                                   const float* conv_bias, sycl::half* conv_state,
                                   sycl::half* qkv_out, int m, int channels, int ring_pos_imm,
                                   const int32_t* ring_pos_dev = nullptr);

// Heterogeneous WG-fused GDN a/b FP16 projection + causal depthwise conv1d (k=4) + SiLU
// for M in {1..4}. Dispatches wg < num_v_heads to ab_proj and wg >= num_v_heads to
// conv1d_silu in a single kernel launch (zero cross-WG sync, 0 B GRF spill).
// Requires: m in {1..4}, num_v_heads > 0, hidden > 0 && (hidden % 32) == 0,
//           channels >= 64 && (channels % 64) == 0.
sycl::event launch_gdn_ab_conv1d_silu_fused(
    sycl::queue& q, const sycl::half* x, const sycl::half* wa, const sycl::half* wb,
    sycl::half* out_a, sycl::half* out_b, int num_v_heads, int hidden, const sycl::half* qkv_in,
    const float* conv_w, const float* conv_bias, sycl::half* conv_state, sycl::half* qkv_out, int m,
    int channels, int ring_pos_imm, const int32_t* ring_pos_dev = nullptr);

// Vectorized 256B LSC copy for GDN state snapshot (live -> snap) and restore (snap -> live)
// during speculative verify (M = 2..8). Either conv or rec pointers may be nullptr to skip.
sycl::event launch_gdn_state_copy(sycl::queue& q, const sycl::half* src_conv, const float* src_rec,
                                  sycl::half* dst_conv, float* dst_rec, int channels,
                                  int num_v_heads, int head_dim);

// Fused Gated DeltaNet recurrent step + gated per-V-head RMSNorm (16K/48V x 128):
//   1. L2-normalizes Q (scaled by q_scale) and K across head_dim=128 (3:1 K->V broadcast).
//   2. Computes g = exp(-exp(a_log) * softplus(a + dt_bias)), beta = sigmoid(b).
//   3. Updates FP32 recurrent state S[vh, row_v, col_k] in-place:
//        S_dec = g * S_{t-1}
//        kv_mem = S_dec @ k_t
//        S_t = S_dec + beta * (v_t - kv_mem) k_t^T
//        o_t = S_t @ q_t
//   4. Fused per-V-head RMSNorm(o_t, norm_w, eps) * gate(z_t) (swish / sigmoid / none).
//   For M = 2..8, caches normalized Q/K in SLM and streams S from VRAM ONCE (M x BW saving).
// Requires: head_dim == 128, (num_v_heads % num_k_heads) == 0, 1 <= m <= 8.
sycl::event launch_gdn_recurrent_step(sycl::queue& q, const sycl::half* qkv_conv,
                                      const sycl::half* z, const sycl::half* a, const sycl::half* b,
                                      const float* a_log, const float* dt_bias, const float* norm_w,
                                      float* rec_state, sycl::half* out, int m, int num_k_heads,
                                      int num_v_heads, int head_dim, float eps = 1e-6f,
                                      float q_scale = 0.08838834764831845f,
                                      AttnGateType gate_type = AttnGateType::kSwish);

// Fused M=2 zero-copy ping-pong GDN recurrent step (0-ULP identical to 2x M=1):
//   Reads S_0 once from rec_cur, applies tok=0 -> writes S_1 in-place to rec_cur,
//   applies tok=1 in registers -> writes S_2 to rec_spec, and writes out[0..1].
sycl::event launch_gdn_recurrent_m2_pingpong_step(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    float* rec_cur, float* rec_spec, sycl::half* out, int num_k_heads, int num_v_heads,
    int head_dim, float eps = 1e-6f, float q_scale = 0.08838834764831845f,
    AttnGateType gate_type = AttnGateType::kSwish);

// Out-of-place batched M=2..8 ping-pong GDN recurrent step:
//   Reads S_0 from rec_cur (leaving S_0 untouched for rollback), applies tokens 0..m-1
//   in registers, writes S_m to rec_spec, and writes gated RMSNorm output out[0..m-1].
sycl::event launch_gdn_recurrent_batched_pingpong_step(
    sycl::queue& q, const sycl::half* qkv_conv, const sycl::half* z, const sycl::half* a,
    const sycl::half* b, const float* a_log, const float* dt_bias, const float* norm_w,
    const float* rec_cur, float* rec_spec, sycl::half* out, int m, int num_k_heads, int num_v_heads,
    int head_dim, float eps = 1e-6f, float q_scale = 0.08838834764831845f,
    AttnGateType gate_type = AttnGateType::kSwish);

// 16-Token WY-Form Chunked GDN Prefill (0-spill XMX DPAS + hi-lo FP16 split):
//   Processes arbitrary m >= 1 tokens in 16-token WY chunks while keeping the
//   FP32 recurrent state S[vh, 128, 128] resident in registers across ALL chunks
//   (single VRAM read+write of S per call). Uses 3-term hi-lo FP16 xmx::dpas
//   on state-updating products so state_rel_err stays ~1e-5 vs FP64 reference.
// Requires: head_dim == 128, (num_v_heads % num_k_heads) == 0, m >= 1.
sycl::event launch_gdn_chunked_prefill(sycl::queue& q, const sycl::half* qkv_conv,
                                       const sycl::half* z, const sycl::half* a,
                                       const sycl::half* b, const float* a_log,
                                       const float* dt_bias, const float* norm_w, float* rec_state,
                                       sycl::half* out, int m, int num_k_heads, int num_v_heads,
                                       int head_dim, float eps = 1e-6f,
                                       float q_scale = 0.08838834764831845f,
                                       AttnGateType gate_type = AttnGateType::kSwish);

using ::xedeek::GdnReplayLayerPtrs;

// Single-Launch Multi-Layer Fused GDN Snapshot Restore + Speculative Replay (0 spill):
//   Replaces launch_gdn_state_copy (216 MiB D2D) + 2*num_layers per-layer conv1d/recurrent
//   launches (226 MiB D2D) during commit_verify(n_valid) for n_valid in [0, 8]:
//     1. Restores/updates 4-slot conv_base[num_layers, 4, channels] from conv_snap & replay_qkv.
//     2. Computes causal conv1d_silu on the fly for K & V only (skipping Q conv1d).
//     3. Streams S_0 directly from rec_snap[num_layers, num_v_heads, 128, 128], replays
//        n_valid steps in GRF (skipping S_t @ q_t and RMSNorm output), and writes S_{n_valid}
//        once to rec_base (-50% GDDR6 traffic, 73 -> 1 launch for 36 GDN layers).
//   `d_layer_weights` is a USM (device or host-pinned) array of [num_layers] GdnReplayLayerPtrs.
sycl::event launch_gdn_restore_and_replay_36l(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const GdnReplayLayerPtrs* d_layer_weights, int num_layers,
    int n_valid, int replay_max_m, int pos_start, int num_k_heads, int num_v_heads, int head_dim,
    float eps = 1e-6f);

sycl::event launch_gdn_restore_and_replay_36l(
    sycl::queue& q, const sycl::half* conv_snap, const float* rec_snap, sycl::half* conv_base,
    float* rec_base, const sycl::half* replay_qkv, const sycl::half* replay_a,
    const sycl::half* replay_b, const float* conv_w_all, const float* a_log_all,
    const float* dt_bias_all, int num_layers, int n_valid, int replay_max_m, int pos_start,
    int num_k_heads, int num_v_heads, int head_dim, float eps = 1e-6f);

}  // namespace xedeek::kernels
