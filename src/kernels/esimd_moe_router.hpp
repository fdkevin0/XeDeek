#pragma once

// MoE 256/512-expert Top-K routers (decode, batched meta, prefill, and fused
// shared-expert gate+up+SiLU variants).

#include "kernels/esimd_hc.hpp"
#include "kernels/esimd_moe_gemv.hpp"

namespace xedeek {

namespace {

// Shared Top-K dynamic top-p truncation, renormalization, scatter, and optional hot-slot pack.
ESIMD_INLINE int moe_router_finalize_topk(esimd::simd<int32_t, 16>& sel_ids,
                                          esimd::simd<float, 16>& sel_wts, float topk_sum,
                                          int top_k, float moe_top_p, int moe_min_k,
                                          bool norm_topk_prob, float route_scale, int32_t* tok_ids,
                                          float* tok_wts, int32_t* out_k_eff, int tok) {
  const esimd::simd<int32_t, 16> k_idx(0, 1);
  int k_eff = top_k;
  const bool use_dyn = (moe_top_p < 1.0f) && (moe_min_k < top_k);
  if (!use_dyn) {
    const float mul = (norm_topk_prob && topk_sum > 0.0f) ? (route_scale / topk_sum) : route_scale;
    sel_wts *= mul;
  } else {
    const int eff_min_k = (moe_min_k > 1) ? moe_min_k : 1;
    const float target = moe_top_p * topk_sum;
    float kept_sum = 0.0f;
    k_eff = 0;
    for (int k = 0; k < top_k; ++k) {
      esimd::simd<float, 16> cur = 0.0f;
      cur.merge(sel_wts, k_idx == k);
      kept_sum += esimd::reduce<float>(cur, std::plus<>{});
      k_eff = k + 1;
      if (k_eff >= eff_min_k && kept_sum >= target) break;
    }
    const float mul = (kept_sum > 0.0f)
                          ? ((norm_topk_prob ? route_scale : (route_scale * topk_sum)) / kept_sum)
                          : route_scale;
    sel_wts *= mul;
    sel_ids.merge(-1, k_idx >= k_eff);
    sel_wts.merge(0.0f, k_idx >= k_eff);
  }
  const auto out_mask = k_idx < top_k;
  const esimd::simd<uint32_t, 16> out_off(0u, 4u);
  esimd::scatter<int32_t, 16>(tok_ids, out_off, sel_ids, out_mask);
  esimd::scatter<float, 16>(tok_wts, out_off, sel_wts, out_mask);
  if (out_k_eff != nullptr) out_k_eff[tok] = k_eff;
  return k_eff;
}

ESIMD_INLINE void moe_router_pack_hot_slots(const esimd::simd<int32_t, 16>& sel_ids,
                                            const esimd::simd<float, 16>& sel_wts, int k_eff,
                                            int top_k, const int16_t* slot_table_layer,
                                            int32_t* h_slots, float* h_wts) {
  int32_t hot_cnt = 0;
  for (int i = 0; i < k_eff; ++i) {
    const int32_t eid = static_cast<int32_t>(sel_ids[i]);
    if (eid >= 0) {
      const int32_t slot = static_cast<int32_t>(slot_table_layer[eid]);
      if (slot >= 0) {
        h_slots[hot_cnt] = slot;
        h_wts[hot_cnt] = static_cast<float>(sel_wts[i]);
        ++hot_cnt;
      }
    }
  }
  for (int i = hot_cnt; i < top_k; ++i) {
    h_slots[i] = -1;
    h_wts[i] = 0.0f;
  }
}

// Prefill 16-thread cooperative SIMD32 Softmax/Sigmoid + 1-barrier ping-pong Top-K per token.
ESIMD_INLINE void moe_router_pingpong_topk_16t(int tid, uint32_t tok_slm, const float* tok_logits,
                                               int num_experts, bool use_sigmoid, int top_k,
                                               esimd::simd<int32_t, 16>& sel_ids,
                                               esimd::simd<float, 16>& sel_wts, float& topk_sum) {
  const int base = tid * 32;
  const esimd::simd<int32_t, 32> lane_idx(base, 1);
  esimd::simd<float, 32> v = -1e30f;
  if (base + 32 <= num_experts) {
    v = esimd::block_load<float, 32>(tok_logits + base, kMetaProps);
  } else if (base < num_experts) {
    const esimd::simd<uint32_t, 32> byte_off(0u, 4u);
    v.merge(esimd::gather<float, 32>(tok_logits + base, byte_off, lane_idx < num_experts),
            lane_idx < num_experts);
  }

  esimd::simd<float, 32> p = -2.0f;
  if (use_sigmoid) {
    p = esimd_sigmoid<32>(v);
    if (base + 32 > num_experts) p.merge(-2.0f, lane_idx >= num_experts);
  } else {
    const float my_max = (base < num_experts) ? esimd::hmax<float>(v) : -1e30f;
    esimd::slm_scalar_store<float>(tok_slm + 256u + static_cast<uint32_t>(tid) * 4u, my_max);
    esimd::barrier();
    const float max_v = esimd::hmax<float>(esimd::slm_block_load<float, 16>(tok_slm + 256u));
    p = esimd::exp(v - max_v);
    if (base + 32 > num_experts) p.merge(0.0f, lane_idx >= num_experts);
    esimd::slm_scalar_store<float>(tok_slm + 320u + static_cast<uint32_t>(tid) * 4u,
                                   esimd::reduce<float>(p, std::plus<>{}));
    esimd::barrier();
    const float sum_exp =
        esimd::reduce<float>(esimd::slm_block_load<float, 16>(tok_slm + 320u), std::plus<>{});
    p *= (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    if (base + 32 > num_experts) p.merge(-2.0f, lane_idx >= num_experts);
  }

  const esimd::simd<int32_t, 16> k_idx(0, 1);
  sel_ids = -1;
  sel_wts = 0.0f;
  topk_sum = 0.0f;

  for (int k = 0; k < top_k; ++k) {
    const uint32_t bank = tok_slm + static_cast<uint32_t>(k & 1) * 128u;
    float my_p = -2.0f;
    int32_t my_e = 1024;
    if (base < num_experts) {
      my_p = esimd::hmax<float>(p);
      esimd::simd<int32_t, 32> masked = 1024;
      masked.merge(lane_idx, p == my_p);
      my_e = esimd::hmin<int32_t>(masked);
    }
    esimd::slm_scalar_store<float>(bank + static_cast<uint32_t>(tid) * 4u, my_p);
    esimd::slm_scalar_store<int32_t>(bank + 64u + static_cast<uint32_t>(tid) * 4u, my_e);
    esimd::barrier();
    const esimd::simd<float, 16> all_p = esimd::slm_block_load<float, 16>(bank);
    const esimd::simd<int32_t, 16> all_e = esimd::slm_block_load<int32_t, 16>(bank + 64u);
    const float g_p = esimd::hmax<float>(all_p);
    esimd::simd<int32_t, 16> g_masked = 1024;
    g_masked.merge(all_e, all_p == g_p);
    const int32_t g_e = esimd::hmin<int32_t>(g_masked);
    if ((g_e >> 5) == tid) p.merge(-2.0f, lane_idx == g_e);
    if (tid == 0) {
      const auto is_k = (k_idx == k);
      sel_ids.merge(g_e, is_k);
      sel_wts.merge(g_p, is_k);
      topk_sum += g_p;
    }
  }
}

template <int M_TILE, int kSharedSplitK = 16>
ESIMD_INLINE void moe_shared_gu_reduce_silu(int s, int nt, int num_sh_tiles, uint32_t kRowBytes,
                                            uint32_t kBranchBytes, uint32_t kThreadSlmBytes,
                                            sycl::half* shared_mid, int sh_inter) {
  constexpr int kTileN = 16;
  esimd::barrier();
  if (s < M_TILE && nt < num_sh_tiles) {
    const uint32_t r_off = static_cast<uint32_t>(s) * kRowBytes;
    esimd::simd<float, kTileN> g_sum = esimd::slm_block_load<float, kTileN>(r_off);
    esimd::simd<float, kTileN> u_sum = esimd::slm_block_load<float, kTileN>(kBranchBytes + r_off);
#pragma unroll
    for (int ks = 1; ks < kSharedSplitK; ++ks) {
      const uint32_t off = static_cast<uint32_t>(ks) * kThreadSlmBytes;
      g_sum += esimd::slm_block_load<float, kTileN>(off + r_off);
      u_sum += esimd::slm_block_load<float, kTileN>(off + kBranchBytes + r_off);
    }
    const esimd::simd<float, kTileN> silu_g = g_sum / (1.0f + esimd::exp(-g_sum));
    esimd::block_store<sycl::half, kTileN>(
        shared_mid + static_cast<size_t>(s) * static_cast<size_t>(sh_inter) + nt * kTileN,
        esimd::simd<sycl::half, kTileN>(silu_g * u_sum), kStoreProps);
  }
}

// Shared W4A16_G128 Gate+Up+SiLU shared-expert WG for M=1 (16 Split-K threads/WG).
ESIMD_INLINE void moe_shared_gu_m1_wg(int nt, int s, int num_k_groups, int num_sh_tiles,
                                      const sycl::half* x, const uint32_t* shared_gu_qw,
                                      const sycl::half* shared_gu_sc, sycl::half* shared_mid) {
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kSharedSplitK = 16;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 2u * kRowBytes;

  const int kg_begin = (s * num_k_groups) / kSharedSplitK;
  const int kg_end = ((s + 1) * num_k_groups) / kSharedSplitK;
  const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
  const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
  const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
  const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;

  esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
  if (nt < num_sh_tiles && kg_begin < kg_end) {
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
      const uint32_t* gw_ptr = shared_gu_qw + gate_w_base + static_cast<size_t>(kg) * 256u;
      const uint32_t* uw_ptr = shared_gu_qw + up_w_base + static_cast<size_t>(kg) * 256u;
      esimd::simd<float, kTileN> g_f0 = 0.0f, g_f1 = 0.0f, u_f0 = 0.0f, u_f1 = 0.0f;
      for (int chunk = 0; chunk < 4; ++chunk) {
        esimd::simd<uint32_t, 64> gw64 =
            esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightProps);
        esimd::simd<uint32_t, 64> uw64 =
            esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightProps);
        const esimd::simd<float, 32> x_f =
            esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
        w4_accum_m1(gw64, x_f, g_f0, g_f1);
        w4_accum_m1(uw64, x_f, u_f0, u_f1);
      }
      const esimd::simd<float, kTileN> gs = esimd::block_load<sycl::half, kTileN>(
          shared_gu_sc + gate_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      const esimd::simd<float, kTileN> us = esimd::block_load<sycl::half, kTileN>(
          shared_gu_sc + up_s_base + static_cast<size_t>(kg) * kTileN, kScaleProps);
      gate_acc += (g_f0 + g_f1) * gs;
      up_acc += (u_f0 + u_f1) * us;
    }
  }
  const uint32_t my_off = static_cast<uint32_t>(s) * kThreadSlmBytes;
  esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
  esimd::slm_block_store<float, kTileN>(my_off + kRowBytes, up_acc);
  moe_shared_gu_reduce_silu<1>(s, nt, num_sh_tiles, kRowBytes, kRowBytes, kThreadSlmBytes,
                               shared_mid, 0);
}

// Shared concurrent shared_gate_w WG helper across all 5 Stage-2 router variants.
template <int kM, int kLocal, bool kDynamicM>
ESIMD_INLINE void moe_router_shared_gate_wg(int tid, int tok_base, int valid_m, int hidden,
                                            int num_c32, const sycl::half* x,
                                            const sycl::half* shared_gate_w,
                                            const float* mlp_hc_post, float* out_shared_hc_post,
                                            bool broadcast_mlp_post) {
  constexpr auto kPostProps = xedeek::esimd_lsc::kAlign4;
  constexpr auto kGateProps = xedeek::esimd_lsc::kLoadUncached32;
  const int active_m = kDynamicM ? valid_m : kM;
  if (shared_gate_w == nullptr) {
    if (tid < active_m) {
      const int t = tok_base + tid;
      const float* post_in =
          broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(t) * 4u);
      esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(t) * 4u,
                                   esimd::block_load<float, 4>(post_in, kPostProps), kPostProps);
    }
    return;
  }

  // Use 16 lanes per row in both the single-token and batch-meta kernels.
  constexpr int kLanes = 16;
  constexpr int kRows = kLocal == kLanes ? kM : 1;
  const int lane = tid % kLanes;
  const int first = tid / kLanes;
  if (first < active_m) {
    const size_t h_sz = static_cast<size_t>(hidden);
    esimd::simd<float, 32> acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

    const int rows = kDynamicM ? active_m : kRows;
    if (!kDynamicM && (hidden >= 2048 || kRows == 1)) {
      const int k_begin = ((lane * num_c32) / kLanes) * 32;
      const int k_end = (((lane + 1) * num_c32) / kLanes) * 32;
      int c = k_begin;
      for (; c + 128 <= k_end; c += 128) {
        esimd::simd<sycl::half, 128> wh =
            esimd::block_load<sycl::half, 128>(shared_gate_w + c, kGateProps);
        const esimd::simd<float, 32> w0 = wh.select<32, 1>(0), w1 = wh.select<32, 1>(32),
                                     w2 = wh.select<32, 1>(64), w3 = wh.select<32, 1>(96);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
              x + static_cast<size_t>(tok_base + first + r) * h_sz + static_cast<size_t>(c),
              kActProps);
          acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                    w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                    w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                    w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
        }
      }
      for (; c < k_end; c += 32) {
        const esimd::simd<float, 32> wv =
            esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          acc[r] +=
              esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                  x + static_cast<size_t>(tok_base + first + r) * h_sz + static_cast<size_t>(c),
                  kActProps)) *
              wv;
        }
      }
    } else {
      for (int c = lane * 32; c < hidden; c += kLanes * 32) {
        const esimd::simd<float, 32> wv =
            esimd::block_load<sycl::half, 32>(shared_gate_w + c, kGateProps);
        for (int r = 0; r < rows; ++r) {
          acc[r] +=
              esimd::simd<float, 32>(esimd::block_load<sycl::half, 32>(
                  x + static_cast<size_t>(tok_base + first + r) * h_sz + static_cast<size_t>(c),
                  kActProps)) *
              wv;
        }
      }
    }

    for (int r = 0; r < rows; ++r) {
      esimd::slm_scalar_store<float>(static_cast<uint32_t>(((first + r) * kLanes + lane) * 4),
                                     esimd::reduce<float>(acc[r], std::plus<>{}));
    }
  }
  esimd::barrier();
  if (tid < active_m) {
    const float tot = esimd::reduce<float>(
        esimd::slm_block_load<float, kLanes>(static_cast<uint32_t>(tid * kLanes * 4)),
        std::plus<>{});
    const float cl = (tot < -60.0f) ? -60.0f : ((tot > 60.0f) ? 60.0f : tot);
    const float gate = 1.0f / (1.0f + esimd::exp(-cl));
    const int t = tok_base + tid;
    const float* post_in =
        broadcast_mlp_post ? mlp_hc_post : (mlp_hc_post + static_cast<size_t>(t) * 4u);
    esimd::block_store<float, 4>(out_shared_hc_post + static_cast<size_t>(t) * 4u,
                                 esimd::block_load<float, 4>(post_in, kPostProps) * gate,
                                 kPostProps);
  }
}

// Shared Stage-1 router GEMV + SLM reduction + bias/store across decode, prefill, and shared-GU.
template <int kM, int kExpertsPerWg, int kSplitK, bool kDynamicM>
ESIMD_INLINE void moe_router_stage1_gemv_wg(int wg_e, int lid, int tok_base, int valid_m,
                                            int num_c32, int num_experts, int hidden,
                                            const sycl::half* router_w, const sycl::half* x,
                                            float* logits_scratch, const float* router_bias) {
  constexpr int kLocal = kExpertsPerWg * kSplitK;
  // Four-expert shared-GU groups still have 16 threads. Use the second half for
  // more rows so each expert has the same two partial sums as the fast M=1 router.
  constexpr int kRowGroups = kSplitK == 2 ? 2 : 1;
  constexpr int kRows = (kM + kRowGroups - 1) / kRowGroups;
  const int lane = lid % kLocal;
  const int start = (lid / kLocal) * kRows;
  const int local_e = lane / kSplitK;
  const int s = lid % kSplitK;
  const int e = wg_e * kExpertsPerWg + local_e;
  const int active_m = kDynamicM ? valid_m : kM;
  const int rows = kDynamicM ? valid_m : kRows;
  const int k_begin = ((s * num_c32) / kSplitK) * 32;
  const int k_end = (((s + 1) * num_c32) / kSplitK) * 32;

  esimd::simd<float, 32> acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

  if (e < num_experts) {
    const size_t h_sz = static_cast<size_t>(hidden);
    const sycl::half* w_row = router_w + static_cast<size_t>(e) * h_sz;
    if ((hidden % (128 * kSplitK)) == 0) {
      for (int c = k_begin; c + 128 <= k_end; c += 128) {
        esimd::simd<sycl::half, 128> wh =
            esimd::block_load<sycl::half, 128>(w_row + c, kScaleProps);
        const esimd::simd<float, 32> w0 = wh.select<32, 1>(0), w1 = wh.select<32, 1>(32),
                                     w2 = wh.select<32, 1>(64), w3 = wh.select<32, 1>(96);
        for (int r = 0; r < rows; ++r) {
          esimd::simd<sycl::half, 128> xh = esimd::block_load<sycl::half, 128>(
              x + static_cast<size_t>(tok_base + ((start + r < active_m) ? start + r : 0)) * h_sz +
                  static_cast<size_t>(c),
              kActProps);
          acc[r] += w0 * esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                    w1 * esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                    w2 * esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                    w3 * esimd::simd<float, 32>(xh.select<32, 1>(96));
        }
      }
    } else {
      for (int c = s * 32; c < hidden; c += kSplitK * 32) {
        const esimd::simd<float, 32> wv = esimd::block_load<sycl::half, 32>(w_row + c, kScaleProps);
        for (int r = 0; r < rows; ++r) {
          const esimd::simd<float, 32> xv = esimd::block_load<sycl::half, 32>(
              x + static_cast<size_t>(tok_base + ((start + r < active_m) ? start + r : 0)) * h_sz +
                  static_cast<size_t>(c),
              kActProps);
          acc[r] += xv * wv;
        }
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    esimd::slm_scalar_store<float>(static_cast<uint32_t>(((start + r) * kLocal + lane) * 4),
                                   esimd::reduce<float>(acc[r], std::plus<>{}));
  }
  esimd::barrier();

  if (lid < active_m) {
    esimd::simd<float, kLocal> parts =
        esimd::slm_block_load<float, kLocal>(static_cast<uint32_t>(lid * kLocal * 4));
    esimd::simd<float, kExpertsPerWg> logits = parts.template select<kExpertsPerWg, kSplitK>(0);
#pragma unroll
    for (int part = 1; part < kSplitK; ++part)
      logits += parts.template select<kExpertsPerWg, kSplitK>(part);
    const int e_base = wg_e * kExpertsPerWg;
    float* dst = logits_scratch +
                 static_cast<size_t>(tok_base + lid) * static_cast<size_t>(num_experts) +
                 static_cast<size_t>(e_base);
    if (e_base + kExpertsPerWg <= num_experts) {
      if (router_bias != nullptr) {
        logits += esimd::block_load<float, kExpertsPerWg>(router_bias + e_base, kMetaProps);
      }
      esimd::block_store<float, kExpertsPerWg>(dst, logits, kLogitStoreProps);
    } else {
      const esimd::simd<int32_t, kExpertsPerWg> lane(0, 1);
      const auto mask = (e_base + lane) < num_experts;
      const esimd::simd<uint32_t, kExpertsPerWg> byte_off(0u, 4u);
      if (router_bias != nullptr) {
        logits += esimd::gather<float, kExpertsPerWg>(router_bias + e_base, byte_off, mask);
      }
      esimd::scatter<float, kExpertsPerWg>(dst, byte_off, logits, mask);
    }
  }
}

// Shared 16-thread SLM-backed Softmax/Sigmoid + chunk-max Top-K (1-2 barriers, thread 0 selects).
template <int kChunkWidth>
ESIMD_INLINE void moe_router_slm_topk_16t(int tid, const float* tok_logits, int num_experts,
                                          bool use_sigmoid, int top_k, uint32_t max_off,
                                          uint32_t sum_off, uint32_t cmax_off, uint32_t probs_off,
                                          esimd::simd<int32_t, 16>& sel_ids,
                                          esimd::simd<float, 16>& sel_wts, float& topk_sum) {
  constexpr uint32_t kChunkBytes = static_cast<uint32_t>(kChunkWidth) * sizeof(float);
  const esimd::simd<int32_t, kChunkWidth> lane_w(0, 1);
  const esimd::simd<int32_t, 16> lane16(0, 1);
  const int base = tid * kChunkWidth;
  const auto valid = (base + lane_w) < num_experts;
  esimd::simd<float, kChunkWidth> v = -1e30f;
  if (base + kChunkWidth <= num_experts) {
    v = esimd::block_load<float, kChunkWidth>(tok_logits + base, kMetaProps);
  } else if (base < num_experts) {
    const esimd::simd<uint32_t, kChunkWidth> byte_off(0u, 4u);
    v.merge(esimd::gather<float, kChunkWidth>(tok_logits + base, byte_off, valid), valid);
  }

  esimd::simd<float, kChunkWidth> p;
  if (use_sigmoid) {
    p = esimd_sigmoid<kChunkWidth>(v);
    p.merge(-2.0f, !valid);
    esimd::slm_scalar_store<float>(cmax_off + static_cast<uint32_t>(tid) * 4u,
                                   esimd::hmax<float>(p));
    esimd::slm_block_store<float, kChunkWidth>(probs_off + static_cast<uint32_t>(tid) * kChunkBytes,
                                               p);
    esimd::barrier();
  } else {
    esimd::slm_scalar_store<float>(max_off + static_cast<uint32_t>(tid) * 4u,
                                   esimd::hmax<float>(v));
    esimd::barrier();
    const float g_max = esimd::hmax<float>(esimd::slm_block_load<float, 16>(max_off));
    p = esimd::exp(v - g_max);
    p.merge(0.0f, !valid);
    const float l_sum = esimd::reduce<float>(p, std::plus<>{});
    p.merge(-2.0f, !valid);
    esimd::slm_scalar_store<float>(sum_off + static_cast<uint32_t>(tid) * 4u, l_sum);
    esimd::slm_scalar_store<float>(cmax_off + static_cast<uint32_t>(tid) * 4u,
                                   esimd::hmax<float>(p));
    esimd::slm_block_store<float, kChunkWidth>(probs_off + static_cast<uint32_t>(tid) * kChunkBytes,
                                               p);
    esimd::barrier();
  }

  if (tid != 0) return;

  float inv_sum = 1.0f;
  if (!use_sigmoid) {
    const float sum_exp =
        esimd::reduce<float>(esimd::slm_block_load<float, 16>(sum_off), std::plus<>{});
    inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  }

  esimd::simd<float, 16> cmax = esimd::slm_block_load<float, 16>(cmax_off);
  sel_ids = -1;
  sel_wts = 0.0f;
  topk_sum = 0.0f;

  for (int k = 0; k < top_k; ++k) {
    const float g_p = esimd::hmax<float>(cmax);
    esimd::simd<int32_t, 16> cmask = 1024;
    cmask.merge(lane16, cmax == g_p);
    const int32_t best_c = esimd::hmin<int32_t>(cmask);

    const uint32_t ch_off = probs_off + static_cast<uint32_t>(best_c) * kChunkBytes;
    esimd::simd<float, kChunkWidth> ch = esimd::slm_block_load<float, kChunkWidth>(ch_off);
    esimd::simd<int32_t, kChunkWidth> lmask = 1024;
    lmask.merge(lane_w, ch == g_p);
    const int32_t best_l = esimd::hmin<int32_t>(lmask);

    ch.merge(-2.0f, lane_w == best_l);
    esimd::slm_block_store<float, kChunkWidth>(ch_off, ch);
    cmax.merge(esimd::hmax<float>(ch), lane16 == best_c);

    const int32_t g_e = best_c * kChunkWidth + best_l;
    const float prob = g_p * inv_sum;
    const auto is_k = (lane16 == k);
    sel_ids.merge(g_e, is_k);
    sel_wts.merge(prob, is_k);
    topk_sum += prob;
  }
}

ESIMD_INLINE void moe_router_select_16t(int tid, const float* row, int num_experts,
                                        bool use_sigmoid, int top_k, uint32_t base, uint32_t probs,
                                        esimd::simd<int32_t, 16>& sel_ids,
                                        esimd::simd<float, 16>& sel_wts, float& topk_sum) {
  // Match the fast M=1 softmax reduction and break ties before scaling probabilities.
  if (num_experts <= 256) {
    moe_router_slm_topk_16t<16>(tid, row, num_experts, use_sigmoid, top_k, base + 256u, base + 320u,
                                base, probs, sel_ids, sel_wts, topk_sum);
  } else {
    moe_router_slm_topk_16t<32>(tid, row, num_experts, use_sigmoid, top_k, base + 256u, base + 320u,
                                base, probs, sel_ids, sel_wts, topk_sum);
  }
}

// Shared DeviceHotBatchMeta builder for M_TILE in {2, 3, 4} on thread 0.
template <int M_TILE>
ESIMD_INLINE void moe_router_build_batch_meta(int top_k, uint32_t ids_slm_off, uint32_t wts_slm_off,
                                              uint32_t keff_slm_off,
                                              const int16_t* slot_table_layer,
                                              int32_t* out_batch_meta) {
  constexpr size_t kOffGroupSlots = offsetof(DeviceHotBatchMeta, group_slots) / sizeof(int32_t);
  constexpr size_t kOffGroupCnt = offsetof(DeviceHotBatchMeta, group_tok_cnt) / sizeof(int32_t);
  constexpr size_t kOffGroupToks = offsetof(DeviceHotBatchMeta, group_tok_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupPairs = offsetof(DeviceHotBatchMeta, group_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffGroupWts = offsetof(DeviceHotBatchMeta, group_tok_wts) / sizeof(int32_t);
  constexpr size_t kOffTokCnt = offsetof(DeviceHotBatchMeta, tok_hot_cnt) / sizeof(int32_t);
  constexpr size_t kOffTokPairs = offsetof(DeviceHotBatchMeta, tok_hot_pair_ids) / sizeof(int32_t);
  constexpr size_t kOffNumGroups = offsetof(DeviceHotBatchMeta, num_groups) / sizeof(int32_t);

  int32_t* g_slots_out = out_batch_meta + kOffGroupSlots;
  int32_t* g_cnt_out = out_batch_meta + kOffGroupCnt;
  int32_t* g_toks_out = out_batch_meta + kOffGroupToks;
  int32_t* g_pairs_out = out_batch_meta + kOffGroupPairs;
  float* g_wts_out = reinterpret_cast<float*>(out_batch_meta + kOffGroupWts);
  int32_t* tok_cnt_out = out_batch_meta + kOffTokCnt;
  int32_t* tok_pairs_out = out_batch_meta + kOffTokPairs;

  esimd::simd<int32_t, 32> g_slots0(-1), g_cnts0(0);
  esimd::simd<int32_t, 32> g_slots1(-1), g_cnts1(0);
  const esimd::simd<int32_t, 16> lane16(0, 1);
  const esimd::simd<uint32_t, 16> tp_off(0u, 4u);
  int32_t num_g = 0, pid = 0;

  for (int r = 0; r < M_TILE; ++r) {
    esimd::simd<int32_t, 16> ids =
        esimd::slm_block_load<int32_t, 16>(ids_slm_off + static_cast<uint32_t>(r) * 64u);
    const esimd::simd<float, 16> wts =
        esimd::slm_block_load<float, 16>(wts_slm_off + static_cast<uint32_t>(r) * 64u);
    const int32_t keff =
        esimd::slm_scalar_load<int32_t>(keff_slm_off + static_cast<uint32_t>(r) * 4u);

    const auto vr = (lane16 < keff) & (ids >= 0);
    esimd::simd<uint32_t, 16> safe = 0u;
    safe.merge(ids.bit_cast_view<uint32_t>(), vr);
    esimd::simd<int32_t, 16> slots(-1);
    slots.merge(
        esimd::simd<int32_t, 16>(esimd::gather<int16_t, 16>(slot_table_layer, safe * 2u, vr)), vr);

    esimd::simd<int32_t, 16> tpr(0);
    int32_t thc = 0;
    for (int k = 0; k < keff; ++k) {
      const int32_t slot = static_cast<int32_t>(slots[k]);
      if (slot < 0) continue;
      tpr[thc++] = pid;

      const uint32_t eq0 = esimd::pack_mask(g_slots0 == slot);
      const uint32_t eq1 = (M_TILE > 2 && num_g > 32) ? esimd::pack_mask(g_slots1 == slot) : 0u;
      int32_t found = -1;
      if (eq0 != 0u) {
        found = __builtin_ctz(eq0);
      } else if constexpr (M_TILE > 2) {
        if (eq1 != 0u) found = 32 + __builtin_ctz(eq1);
      }
      int32_t g_idx, pos;
      if (found >= 0) {
        g_idx = found;
        if constexpr (M_TILE <= 2) {
          pos = static_cast<int32_t>(g_cnts0[found]);
          g_cnts0[found] = pos + 1;
        } else if (found < 32) {
          pos = static_cast<int32_t>(g_cnts0[found]);
          g_cnts0[found] = pos + 1;
        } else {
          pos = static_cast<int32_t>(g_cnts1[found - 32]);
          g_cnts1[found - 32] = pos + 1;
        }
      } else {
        g_idx = num_g++;
        pos = 0;
        if constexpr (M_TILE <= 2) {
          g_slots0[g_idx] = slot;
          g_cnts0[g_idx] = 1;
        } else if (g_idx < 32) {
          g_slots0[g_idx] = slot;
          g_cnts0[g_idx] = 1;
        } else {
          g_slots1[g_idx - 32] = slot;
          g_cnts1[g_idx - 32] = 1;
        }
      }
      const size_t gp = static_cast<size_t>(g_idx) * 8u + static_cast<size_t>(pos);
      g_toks_out[gp] = r;
      g_pairs_out[gp] = pid;
      g_wts_out[gp] = static_cast<float>(wts[k]);
      ++pid;
    }
    esimd::scatter<int32_t, 16>(tok_pairs_out + r * top_k, tp_off, tpr, lane16 < thc);
    tok_cnt_out[r] = thc;
  }

  esimd::block_store<int32_t, 32>(g_slots_out, g_slots0);
  esimd::block_store<int32_t, 32>(g_cnt_out, g_cnts0);
  if constexpr (M_TILE > 2) {
    esimd::block_store<int32_t, 32>(g_slots_out + 32, g_slots1);
    esimd::block_store<int32_t, 32>(g_cnt_out + 32, g_cnts1);
  }
  out_batch_meta[kOffNumGroups] = num_g;
}

// Per row: Top-K scratch, 16 IDs, 16 weights and up to 512 probabilities.
// The workgroup also shares one 64-byte line of effective K values.
constexpr uint32_t kMetaRowBytes = 512u + 512u * sizeof(float);
template <int M_TILE>
ESIMD_INLINE void moe_router_stage2_meta(int lid, const float* logits, int num_experts,
                                         bool use_sigmoid, int top_k, float moe_top_p,
                                         int moe_min_k, bool norm_topk_prob, float route_scale,
                                         int32_t* out_ids, float* out_wts, int32_t* out_k_eff,
                                         const int16_t* slot_table_layer, int32_t* out_batch_meta) {
  constexpr uint32_t slots = M_TILE == 2 ? 2u : 4u;
  constexpr uint32_t ids_slm_off = slots * 384u;
  constexpr uint32_t wts_slm_off = ids_slm_off + slots * 64u;
  constexpr uint32_t keff_slm_off = wts_slm_off + slots * 64u;
  const int tok = lid / 16;
  const int tid = lid % 16;
  const bool active = tok < M_TILE;
  // The padded fourth row at M=3 participates in barriers but never commits results.
  const float* row = logits + static_cast<size_t>(active ? tok : 0) * num_experts;
  const uint32_t base = static_cast<uint32_t>(tok) * 384u;
  const uint32_t probs = keff_slm_off + 64u + static_cast<uint32_t>(tok) * 512u * sizeof(float);
  esimd::simd<int32_t, 16> sel_ids;
  esimd::simd<float, 16> sel_wts;
  float topk_sum = 0.0f;
  moe_router_select_16t(tid, row, num_experts, use_sigmoid, top_k, base, probs, sel_ids, sel_wts,
                        topk_sum);
  if (active && tid == 0) {
    const int k_eff = moe_router_finalize_topk(
        sel_ids, sel_wts, topk_sum, top_k, moe_top_p, moe_min_k, norm_topk_prob, route_scale,
        out_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k),
        out_wts + static_cast<size_t>(tok) * static_cast<size_t>(top_k), out_k_eff, tok);
    esimd::slm_block_store<int32_t, 16>(ids_slm_off + static_cast<uint32_t>(tok) * 64u, sel_ids);
    esimd::slm_block_store<float, 16>(wts_slm_off + static_cast<uint32_t>(tok) * 64u, sel_wts);
    esimd::slm_scalar_store<int32_t>(keff_slm_off + static_cast<uint32_t>(tok) * 4u, k_eff);
  }
  esimd::barrier();
  if (lid == 0 && slot_table_layer != nullptr && out_batch_meta != nullptr) {
    moe_router_build_batch_meta<M_TILE>(top_k, ids_slm_off, wts_slm_off, keff_slm_off,
                                        slot_table_layer, out_batch_meta);
  }
}

// Unified Stage 2 fast M=1 body for both E<=256 (kChunkWidth=16) and E<=512 (kChunkWidth=32).
template <int kChunkWidth>
ESIMD_INLINE void moe_router_stage2_fast_m1_body(
    int wg, int lid, int num_c32, int num_experts, int top_k, bool use_sigmoid, bool norm_topk_prob,
    float route_scale, float moe_top_p, int moe_min_k, const sycl::half* x,
    const float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    const int16_t* slot_table_layer, int32_t* out_hot_slots, float* out_hot_wts) {
  constexpr int kLocal = 16;
  constexpr uint32_t kProbsOff = 192u;
  constexpr uint32_t kSlmBytes =
      kProbsOff + static_cast<uint32_t>(kLocal * kChunkWidth) * sizeof(float);
  esimd::slm_init<kSlmBytes>();

  if (wg == 1) {
    moe_router_shared_gate_wg<1, kLocal, false>(lid, 0, 1, num_c32 * 32, num_c32, x, shared_gate_w,
                                                mlp_hc_post, out_shared_hc_post, true);
    return;
  }

  esimd::simd<int32_t, 16> sel_ids;
  esimd::simd<float, 16> sel_wts;
  float topk_sum = 0.0f;
  moe_router_slm_topk_16t<kChunkWidth>(lid, logits_scratch, num_experts, use_sigmoid, top_k, 0u,
                                       64u, 128u, kProbsOff, sel_ids, sel_wts, topk_sum);
  if (lid != 0) return;

  const int k_eff =
      moe_router_finalize_topk(sel_ids, sel_wts, topk_sum, top_k, moe_top_p, moe_min_k,
                               norm_topk_prob, route_scale, out_ids, out_wts, out_k_eff, 0);
  if (slot_table_layer != nullptr && out_hot_slots != nullptr && out_hot_wts != nullptr) {
    moe_router_pack_hot_slots(sel_ids, sel_wts, k_eff, top_k, slot_table_layer, out_hot_slots,
                              out_hot_wts);
  }
}

template <int M_TILE>
sycl::event launch_moe_router_512_topk_impl(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff, int num_experts,
    int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob, float route_scale,
    float moe_top_p, int moe_min_k, const sycl::half* shared_gate_w, const float* mlp_hc_post,
    float* out_shared_hc_post, bool broadcast_mlp_post, const int16_t* slot_table_layer = nullptr,
    int32_t* out_hot_slots = nullptr, float* out_hot_wts = nullptr) {
  static_assert(M_TILE >= 1 && M_TILE <= 8, "M_TILE must be in 1..8");
  constexpr int kExpertsPerWg = 8;
  constexpr int kSplitK = 4;
  constexpr int kStage1Local = kExpertsPerWg * kSplitK;
  constexpr uint32_t kStage1Slm = static_cast<uint32_t>(M_TILE * kStage1Local) * sizeof(float);

  const int n_stage1_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;

  sycl::event stage1_ev = q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage1_wgs) * kStage1Local),
                        sycl::range<1>(kStage1Local)),
      [num_c32, num_experts, hidden, router_w, x, logits_scratch,
       router_bias](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage1Slm>();
        moe_router_stage1_gemv_wg<M_TILE, kExpertsPerWg, kSplitK, false>(
            static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(0)), 0, M_TILE,
            num_c32, num_experts, hidden, router_w, x, logits_scratch, router_bias);
      });

  constexpr int kStage2Local = 16;
  constexpr uint32_t kStage2Slm = 384u + 512u * sizeof(float);
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int n_stage2_wgs = M_TILE + (do_shared ? 1 : 0);

  const ::xedeek::MoeRouter512Stage2Params p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      slot_table_layer,
      out_hot_slots,
      out_hot_wts,
      num_experts,
      hidden,
      num_c32,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      broadcast_mlp_post ? 1u : 0u,
      route_scale,
      moe_top_p,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage2_wgs) * kStage2Local),
                        sycl::range<1>(kStage2Local)),
      stage1_ev, [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage2Slm>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        if (wg == M_TILE) {
          moe_router_shared_gate_wg<M_TILE, kStage2Local, false>(
              tid, 0, M_TILE, p.hidden, p.num_c32, static_cast<const sycl::half*>(p.x),
              static_cast<const sycl::half*>(p.shared_gate_w), p.mlp_hc_post, p.out_shared_hc_post,
              p.broadcast_mlp_post != 0u);
          return;
        }
        const int tok = wg;
        esimd::simd<int32_t, 16> sel_ids;
        esimd::simd<float, 16> sel_wts;
        float topk_sum = 0.0f;
        moe_router_select_16t(tid, p.logits_scratch + static_cast<size_t>(tok) * p.num_experts,
                              p.num_experts, p.use_sigmoid != 0u, p.top_k, 0u, 384u, sel_ids,
                              sel_wts, topk_sum);
        if (tid == 0) {
          const int k_eff = moe_router_finalize_topk(
              sel_ids, sel_wts, topk_sum, p.top_k, p.moe_top_p, p.moe_min_k, p.norm_topk_prob != 0u,
              p.route_scale, p.out_ids + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k),
              p.out_wts + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k), p.out_k_eff,
              tok);
          if (p.slot_table_layer != nullptr && p.out_hot_slots != nullptr &&
              p.out_hot_wts != nullptr) {
            moe_router_pack_hot_slots(
                sel_ids, sel_wts, k_eff, p.top_k, p.slot_table_layer,
                p.out_hot_slots + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k),
                p.out_hot_wts + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k));
          }
        }
      });
}

}  // namespace

sycl::event launch_moe_router_512_topk_m2_stage2_meta(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta) {
  constexpr int kLocal = 32;
  constexpr uint32_t kSlmBytes = (kLocal / 16) * kMetaRowBytes + 64u;
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const size_t num_wgs = do_shared ? 2u : 1u;

  const ::xedeek::MoeRouter512Stage2MetaParams p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      slot_table_layer,
      out_batch_meta,
      num_experts,
      hidden,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      broadcast_mlp_post ? 1u : 0u,
      route_scale,
      moe_top_p,
      0u,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        if (wg == 1) {
          moe_router_shared_gate_wg<2, kLocal, false>(
              lid, 0, 2, p.hidden, p.hidden / 32, static_cast<const sycl::half*>(p.x),
              static_cast<const sycl::half*>(p.shared_gate_w), p.mlp_hc_post, p.out_shared_hc_post,
              p.broadcast_mlp_post != 0u);
          return;
        }
        moe_router_stage2_meta<2>(lid, p.logits_scratch, p.num_experts, p.use_sigmoid != 0u,
                                  p.top_k, p.moe_top_p, p.moe_min_k, p.norm_topk_prob != 0u,
                                  p.route_scale, p.out_ids, p.out_wts, p.out_k_eff,
                                  p.slot_table_layer, p.out_batch_meta);
      });
}

namespace {

template <int M_TILE>
sycl::event launch_moe_router_512_topk_mb_stage2_meta_impl(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    bool broadcast_mlp_post, const int16_t* slot_table_layer, int32_t* out_batch_meta) {
  static_assert(M_TILE == 3 || M_TILE == 4, "M_TILE must be 3 or 4");
  constexpr int kLocal = 64;
  constexpr uint32_t kSlmBytes = (kLocal / 16) * kMetaRowBytes + 64u;
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const size_t num_wgs = do_shared ? 2u : 1u;

  const ::xedeek::MoeRouter512Stage2MetaParams p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      slot_table_layer,
      out_batch_meta,
      num_experts,
      hidden,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      broadcast_mlp_post ? 1u : 0u,
      route_scale,
      moe_top_p,
      0u,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        if (wg == 1) {
          moe_router_shared_gate_wg<M_TILE, kLocal, false>(
              lid, 0, M_TILE, p.hidden, p.hidden / 32, static_cast<const sycl::half*>(p.x),
              static_cast<const sycl::half*>(p.shared_gate_w), p.mlp_hc_post, p.out_shared_hc_post,
              p.broadcast_mlp_post != 0u);
          return;
        }
        moe_router_stage2_meta<M_TILE>(lid, p.logits_scratch, p.num_experts, p.use_sigmoid != 0u,
                                       p.top_k, p.moe_top_p, p.moe_min_k, p.norm_topk_prob != 0u,
                                       p.route_scale, p.out_ids, p.out_wts, p.out_k_eff,
                                       p.slot_table_layer, p.out_batch_meta);
      });
}

}  // namespace

sycl::event launch_moe_router_512_topk_prefill(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int32_t* out_ids, float* out_wts, int32_t* out_k_eff, int num_experts,
    int hidden, int top_k, bool use_sigmoid, bool norm_topk_prob, float route_scale,
    float moe_top_p, int moe_min_k, const sycl::half* shared_gate_w, const float* mlp_hc_post,
    float* out_shared_hc_post, int m, bool broadcast_mlp_post) {
  constexpr int kTileM = 8;
  constexpr int kExpertsPerWg = 8;
  constexpr int kSplitK = 4;
  constexpr int kStage1Local = kExpertsPerWg * kSplitK;
  constexpr uint32_t kStage1Slm = static_cast<uint32_t>(kTileM * kStage1Local) * sizeof(float);

  const int n_m_tiles = (m + kTileM - 1) / kTileM;
  const int n_e_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;

  sycl::event stage1_ev = q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_m_tiles),
                                       static_cast<size_t>(n_e_wgs) * kStage1Local),
                        sycl::range<2>(1u, kStage1Local)),
      [m, num_c32, num_experts, hidden, router_w, x, logits_scratch,
       router_bias](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage1Slm>();
        const int tok_base = static_cast<int>(item.get_group(0)) * kTileM;
        const int valid_m = ((m - tok_base) < kTileM) ? (m - tok_base) : kTileM;
        moe_router_stage1_gemv_wg<kTileM, kExpertsPerWg, kSplitK, true>(
            static_cast<int>(item.get_group(1)), static_cast<int>(item.get_local_id(1)), tok_base,
            valid_m, num_c32, num_experts, hidden, router_w, x, logits_scratch, router_bias);
      });

  constexpr int kStage2Local = 16;
  constexpr uint32_t kStage2Slm = 512u;
  const bool do_shared = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int n_stage2_wgs = m + (do_shared ? n_m_tiles : 0);
  const ::xedeek::MoeRouter512PrefillParams p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      m,
      num_experts,
      hidden,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      broadcast_mlp_post ? 1u : 0u,
      route_scale,
      moe_top_p,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_stage2_wgs) * kStage2Local),
                        sycl::range<1>(kStage2Local)),
      stage1_ev, [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kStage2Slm>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        if (wg >= p.m) {
          const int tok_base = (wg - p.m) * kTileM;
          const int valid_m = ((p.m - tok_base) < kTileM) ? (p.m - tok_base) : kTileM;
          moe_router_shared_gate_wg<kTileM, kStage2Local, true>(
              tid, tok_base, valid_m, p.hidden, 0, static_cast<const sycl::half*>(p.x),
              static_cast<const sycl::half*>(p.shared_gate_w), p.mlp_hc_post, p.out_shared_hc_post,
              p.broadcast_mlp_post != 0u);
          return;
        }
        const int tok = wg;
        esimd::simd<int32_t, 16> sel_ids;
        esimd::simd<float, 16> sel_wts;
        float topk_sum = 0.0f;
        moe_router_pingpong_topk_16t(
            tid, 0u,
            p.logits_scratch + static_cast<size_t>(tok) * static_cast<size_t>(p.num_experts),
            p.num_experts, p.use_sigmoid != 0u, p.top_k, sel_ids, sel_wts, topk_sum);
        if (tid == 0) {
          moe_router_finalize_topk(
              sel_ids, sel_wts, topk_sum, p.top_k, p.moe_top_p, p.moe_min_k, p.norm_topk_prob != 0u,
              p.route_scale, p.out_ids + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k),
              p.out_wts + static_cast<size_t>(tok) * static_cast<size_t>(p.top_k), p.out_k_eff,
              tok);
        }
      });
}

namespace {

template <int M_TILE>
sycl::event launch_moe_router_stage1_with_shared_gu_impl(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter) {
  static_assert(M_TILE >= 1 && M_TILE <= 4, "M_TILE must be in 1..4");
  constexpr int kLocal = 16;
  constexpr int kExpertsPerWg = 4;
  constexpr int kRouterSplitK = M_TILE == 1 ? 4 : 2;
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr int kSharedSplitK = 16;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kBranchBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kThreadSlmBytes = 2u * kBranchBytes;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;

  const int router_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;
  const int num_k_groups = hidden / kGroup;
  const int num_sh_tiles = sh_inter / kTileN;
  const int total_wgs = router_wgs + num_sh_tiles;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kSlmBytes>();
                          const int wg = static_cast<int>(item.get_group(0));
                          const int lid = static_cast<int>(item.get_local_id(0));

                          if (wg < router_wgs) {
                            moe_router_stage1_gemv_wg<M_TILE, kExpertsPerWg, kRouterSplitK, false>(
                                wg, lid, 0, M_TILE, num_c32, num_experts, hidden, router_w, x,
                                logits_scratch, router_bias);
                            return;
                          }

                          const int nt = wg - router_wgs;
                          const int s = lid;
                          if constexpr (M_TILE == 1) {
                            moe_shared_gu_m1_wg(nt, s, num_k_groups, num_sh_tiles, x, shared_gu_qw,
                                                shared_gu_sc, shared_mid);
                          } else {
                            kernels::moe_detail::w4a16_shared_gu_rows<M_TILE, kSharedSplitK>(
                                lid, 0, s, nt, num_k_groups, num_sh_tiles, shared_gu_qw, x, hidden,
                                shared_gu_sc, shared_mid, sh_inter, kScaleProps);
                          }
                        });
}

}  // namespace

sycl::event launch_moe_router_stage1_shared_gu_gate_m1(
    sycl::queue& q, const sycl::half* x, const sycl::half* router_w, const float* router_bias,
    float* logits_scratch, int num_experts, int hidden, const uint32_t* shared_gu_qw,
    const sycl::half* shared_gu_sc, sycl::half* shared_mid, int sh_inter) {
  constexpr int kLocal = 16;
  constexpr int kExpertsPerWg = 8;
  constexpr int kRouterSplitK = 2;
  constexpr int kTileN = 16;
  constexpr int kGroup = 128;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = 2u * kRowBytes;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;  // 2 KB

  const int router_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const int num_c32 = hidden / 32;
  const int num_k_groups = hidden / kGroup;
  const int num_sh_tiles = sh_inter / kTileN;
  const int total_wgs = router_wgs + num_sh_tiles;  // exact 64 WGs for E=256, sh_inter=512!

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));

        if (wg < router_wgs) {
          const int local_e = lid / kRouterSplitK;
          const int s = lid % kRouterSplitK;
          const int e = wg * kExpertsPerWg + local_e;
          const int k_begin = ((s * num_c32) / kRouterSplitK) * 32;
          const int k_end = (((s + 1) * num_c32) / kRouterSplitK) * 32;

          esimd::simd<float, 32> acc = 0.0f;
          if (e < num_experts) {
            const sycl::half* w_row =
                router_w + static_cast<size_t>(e) * static_cast<size_t>(hidden);
            if ((hidden % 256) == 0) {
              for (int c = k_begin; c + 128 <= k_end; c += 128) {
                esimd::simd<sycl::half, 128> wh =
                    esimd::block_load<sycl::half, 128>(w_row + c, kWeightProps);
                esimd::simd<sycl::half, 128> xh =
                    esimd::block_load<sycl::half, 128>(x + c, kActProps);
                acc += esimd::simd<float, 32>(wh.select<32, 1>(0)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(0)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(32)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(32)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(64)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(64)) +
                       esimd::simd<float, 32>(wh.select<32, 1>(96)) *
                           esimd::simd<float, 32>(xh.select<32, 1>(96));
              }
            } else {
              for (int c = s * 32; c < hidden; c += kRouterSplitK * 32) {
                const esimd::simd<float, 32> wv =
                    esimd::block_load<sycl::half, 32>(w_row + c, kWeightProps);
                const esimd::simd<float, 32> xv =
                    esimd::block_load<sycl::half, 32>(x + c, kActProps);
                acc += xv * wv;
              }
            }
          }

          esimd::slm_scalar_store<float>(static_cast<uint32_t>(lid) * 4u,
                                         esimd::reduce<float>(acc, std::plus<>{}));
          esimd::barrier();

          if (lid == 0) {
            esimd::simd<float, 16> parts = esimd::slm_block_load<float, 16>(0u);
            esimd::simd<float, 8> logits8 = parts.select<8, 2>(0) + parts.select<8, 2>(1);
            const int e_base = wg * kExpertsPerWg;
            float* dst = logits_scratch + static_cast<size_t>(e_base);
            if (e_base + 8 <= num_experts) {
              if (router_bias != nullptr) {
                logits8 += esimd::block_load<float, 8>(router_bias + e_base, kMetaProps);
              }
              esimd::block_store<float, 8>(dst, logits8, kLogitStoreProps);
            } else {
              const esimd::simd<int32_t, 8> lane(0, 1);
              const auto mask = (e_base + lane) < num_experts;
              const esimd::simd<uint32_t, 8> byte_off(0u, 4u);
              if (router_bias != nullptr) {
                logits8 += esimd::gather<float, 8>(router_bias + e_base, byte_off, mask);
              }
              esimd::scatter<float, 8>(dst, byte_off, logits8, mask);
            }
          }
          return;
        }

        // Shared-Expert W4A16_G128 Gate+Up+SiLU (1 tile/WG x 16 Split-K = 16 threads/WG)
        moe_shared_gu_m1_wg(wg - router_wgs, lid, num_k_groups, num_sh_tiles, x, shared_gu_qw,
                            shared_gu_sc, shared_mid);
      });
}

sycl::event launch_moe_router_stage2_fast_256_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    const int16_t* slot_table_layer, int32_t* out_hot_slots, float* out_hot_wts) {
  constexpr int kLocal = 16;
  const bool do_shared_gate = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int num_wgs = 1 + (do_shared_gate ? 1 : 0);
  const int num_c32 = hidden / 32;

  const ::xedeek::MoeRouter512Stage2Params p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      slot_table_layer,
      out_hot_slots,
      out_hot_wts,
      num_experts,
      hidden,
      num_c32,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      0u,
      route_scale,
      moe_top_p,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_router_stage2_fast_m1_body<16>(
            static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(0)), p.num_c32,
            p.num_experts, p.top_k, p.use_sigmoid != 0u, p.norm_topk_prob != 0u, p.route_scale,
            p.moe_top_p, p.moe_min_k, static_cast<const sycl::half*>(p.x), p.logits_scratch,
            p.out_ids, p.out_wts, p.out_k_eff, static_cast<const sycl::half*>(p.shared_gate_w),
            p.mlp_hc_post, p.out_shared_hc_post, p.slot_table_layer, p.out_hot_slots,
            p.out_hot_wts);
      });
}

sycl::event launch_moe_router_stage2_fast_512_m1(
    sycl::queue& q, const sycl::half* x, const float* logits_scratch, int32_t* out_ids,
    float* out_wts, int32_t* out_k_eff, int num_experts, int hidden, int top_k, bool use_sigmoid,
    bool norm_topk_prob, float route_scale, float moe_top_p, int moe_min_k,
    const sycl::half* shared_gate_w, const float* mlp_hc_post, float* out_shared_hc_post,
    const int16_t* slot_table_layer, int32_t* out_hot_slots, float* out_hot_wts) {
  constexpr int kLocal = 16;
  const bool do_shared_gate = (out_shared_hc_post != nullptr && mlp_hc_post != nullptr);
  const int num_wgs = 1 + (do_shared_gate ? 1 : 0);
  const int num_c32 = hidden / 32;

  const ::xedeek::MoeRouter512Stage2Params p{
      x,
      logits_scratch,
      out_ids,
      out_wts,
      out_k_eff,
      shared_gate_w,
      mlp_hc_post,
      out_shared_hc_post,
      slot_table_layer,
      out_hot_slots,
      out_hot_wts,
      num_experts,
      hidden,
      num_c32,
      top_k,
      moe_min_k,
      use_sigmoid ? 1u : 0u,
      norm_topk_prob ? 1u : 0u,
      0u,
      route_scale,
      moe_top_p,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        moe_router_stage2_fast_m1_body<32>(
            static_cast<int>(item.get_group(0)), static_cast<int>(item.get_local_id(0)), p.num_c32,
            p.num_experts, p.top_k, p.use_sigmoid != 0u, p.norm_topk_prob != 0u, p.route_scale,
            p.moe_top_p, p.moe_min_k, static_cast<const sycl::half*>(p.x), p.logits_scratch,
            p.out_ids, p.out_wts, p.out_k_eff, static_cast<const sycl::half*>(p.shared_gate_w),
            p.mlp_hc_post, p.out_shared_hc_post, p.slot_table_layer, p.out_hot_slots,
            p.out_hot_wts);
      });
}

}  // namespace xedeek
