#pragma once

// Unified MoE routed/grouped/XMX ESIMD device kernel bodies and launcher macros
// shared across W4A16, W3A16, NVFP4, and MXFP4.

#include "kernels/esimd_moe_gemv.hpp"

namespace xedeek::kernels::moe_detail {

// ---------------------------------------------------------------------------
// Unified MoE Device Kernel Bodies (shared across W4A16, W3A16, NVFP4, MXFP4)
// ---------------------------------------------------------------------------

template <bool kHasBias, bool kHasGlobalScales>
XEDEEK_ESIMD_INLINE void apply_moe_gu_bias_scales(int32_t slot, int nt,
                                                  const sycl::half* experts_bias,
                                                  size_t expert_bias_stride,
                                                  const float* experts_global_scales,
                                                  esimd::simd<float, 16>& gate_acc,
                                                  esimd::simd<float, 16>& up_acc) {
  if constexpr (kHasBias) {
    if (experts_bias != nullptr) {
      const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
      gate_acc += esimd::simd<float, 16>(
          esimd::block_load<sycl::half, 16>(eb + static_cast<size_t>(2 * nt) * 16u, kActProps));
      up_acc += esimd::simd<float, 16>(
          esimd::block_load<sycl::half, 16>(eb + static_cast<size_t>(2 * nt + 1) * 16u, kActProps));
    }
  }
  if constexpr (kHasGlobalScales) {
    gate_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
    up_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
  }
}

template <typename Trait, int SPLIT_K,
          int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K)>
XEDEEK_ESIMD_INLINE void moe_gate_up_swiglu_kernel(
    sycl::nd_item<1> item, int num_tiles, int total_tiles, const int32_t* active_expert_ids,
    int num_k_groups, const uint32_t* experts_qw, size_t expert_qw_stride,
    const typename Trait::ScaleT* experts_sc, size_t expert_sc_stride, const sycl::half* x,
    float p0, float p1, sycl::half* out_mid, int inter,
    const float* experts_global_scales = nullptr, const sycl::half* experts_bias = nullptr,
    size_t expert_bias_stride = 0u) {
  constexpr int kGroup = Trait::kGroup;
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  constexpr size_t kScalesPerBlk = Trait::kScalesPerBlk;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kPairBytes = 2u * 16u * sizeof(float);
  if constexpr (SPLIT_K > 1) esimd::slm_init<static_cast<uint32_t>(kLocal) * kPairBytes>();

  int lid = 0, local_t = 0, s = 0, linear_tile = 0, kg_begin = 0, kg_end = 0;
  splitk_tile_bounds<SPLIT_K, kWgTiles>(item, num_k_groups, lid, local_t, s, linear_tile, kg_begin,
                                        kg_end);
  const bool valid_tile = (linear_tile < total_tiles);
  const int expert_idx = valid_tile ? (linear_tile / num_tiles) : 0;
  const int nt = valid_tile ? (linear_tile - expert_idx * num_tiles) : 0;
  const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;

  esimd::simd<float, 16> gate_acc = 0.0f, up_acc = 0.0f;
  if (valid_tile && slot >= 0 && kg_begin < kg_end) {
    const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
    const typename Trait::ScaleT* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
    const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * kU32PerBlk;
    const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kU32PerBlk;
    const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kScalesPerBlk;
    const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kScalesPerBlk;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      Trait::kgroup_dot16_pair(x + static_cast<size_t>(kg) * kGroup,
                               slot_qw + gate_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                               slot_qw + up_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                               slot_sc + gate_s_base + static_cast<size_t>(kg) * kScalesPerBlk,
                               slot_sc + up_s_base + static_cast<size_t>(kg) * kScalesPerBlk,
                               gate_acc, up_acc);
    }
  }
  if constexpr (SPLIT_K > 1) {
    const uint32_t my_off = static_cast<uint32_t>(lid) * kPairBytes;
    esimd::slm_block_store<float, 16>(my_off, gate_acc);
    esimd::slm_block_store<float, 16>(my_off + 64u, up_acc);
    esimd::barrier();
    if (s != 0) return;
    const uint32_t base_off = static_cast<uint32_t>(local_t * SPLIT_K) * kPairBytes;
#pragma unroll
    for (int ks = 1; ks < SPLIT_K; ++ks) {
      const uint32_t off = base_off + static_cast<uint32_t>(ks) * kPairBytes;
      gate_acc += esimd::slm_block_load<float, 16>(off);
      up_acc += esimd::slm_block_load<float, 16>(off + 64u);
    }
  }
  if (valid_tile && slot >= 0) {
    apply_moe_gu_bias_scales<Trait::kHasBias, Trait::kHasGlobalScales>(
        slot, nt, experts_bias, expert_bias_stride, experts_global_scales, gate_acc, up_acc);
    const auto act = Trait::eval_act(gate_acc, up_acc, p0, p1);
    sycl::half* dst = out_mid + static_cast<size_t>(expert_idx) * inter + nt * 16;
    if constexpr (Trait::kUseStoreProps) {
      esimd::block_store<sycl::half, 16>(dst, act, kStoreProps);
    } else {
      esimd::block_store<sycl::half, 16>(dst, act);
    }
  }
}

template <typename Trait, int SPLIT_K, int kExpertThreads = 8>
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> moe_down_m1_accum_loop(
    int nt, int e_tid, int s, int num_k_groups, int num_n_tiles, int num_active,
    const int32_t* active_expert_ids, const float* active_expert_weights, const sycl::half* x_mid,
    int inter, const uint32_t* experts_qw, size_t expert_qw_stride,
    const typename Trait::ScaleT* experts_sc, size_t expert_sc_stride,
    const float* experts_global_scales = nullptr, const sycl::half* experts_bias = nullptr,
    int hidden = 0) {
  constexpr int kGroup = Trait::kGroup;
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  constexpr size_t kScalesPerBlk = Trait::kScalesPerBlk;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  esimd::simd<float, 16> weighted_acc = 0.0f;
  if (nt < num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * kU32PerBlk;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * kScalesPerBlk;
    for (int e = e_tid; e < num_active; e += kExpertThreads) {
      const int32_t slot = active_expert_ids[e];
      if (slot < 0) continue;
      const float rw =
          Trait::kHasGlobalScales
              ? (active_expert_weights[e] * experts_global_scales[static_cast<size_t>(slot)])
              : active_expert_weights[e];
      const sycl::half* x_e = x_mid + static_cast<size_t>(e) * inter;
      const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
      const typename Trait::ScaleT* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
      esimd::simd<float, 16> exp_acc = 0.0f;
      for (int kg = kg_begin; kg < kg_end; ++kg) {
        exp_acc +=
            Trait::kgroup_dot16(x_e + static_cast<size_t>(kg) * kGroup,
                                slot_qw + tile_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                                slot_sc + tile_s_base + static_cast<size_t>(kg) * kScalesPerBlk);
      }
      if constexpr (Trait::kHasBias) {
        if (s == 0 && experts_bias != nullptr) {
          exp_acc += esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(
              experts_bias + static_cast<size_t>(slot) * hidden + nt * 16, kActProps));
        }
      }
      weighted_acc += exp_acc * rw;
    }
  }
  return weighted_acc;
}

template <typename Trait, int SPLIT_K, int kExpertThreads = 8,
          int kWgTiles = (SPLIT_K == 1) ? 2 : 1>
XEDEEK_ESIMD_INLINE bool moe_down_compute_reduce(
    sycl::nd_item<1> item, int num_k_groups, int num_n_tiles, int num_active,
    const int32_t* active_expert_ids, const float* active_expert_weights, const sycl::half* x_mid,
    int inter, const uint32_t* experts_qw, size_t expert_qw_stride,
    const typename Trait::ScaleT* experts_sc, size_t expert_sc_stride, int& nt_out,
    esimd::simd<float, 16>& sum_out, const float* experts_global_scales = nullptr,
    const sycl::half* experts_bias = nullptr, int hidden = 0) {
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  esimd::slm_init<static_cast<uint32_t>(kLocal) * 64u>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / kThreadsPerTile;
  const int rem = lid - local_nt * kThreadsPerTile;
  const int e_tid = rem / SPLIT_K;
  const int s = rem - e_tid * SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  nt_out = nt;

  const esimd::simd<float, 16> weighted_acc =
      moe_down_m1_accum_loop<Trait, SPLIT_K, kExpertThreads>(
          nt, e_tid, s, num_k_groups, num_n_tiles, num_active, active_expert_ids,
          active_expert_weights, x_mid, inter, experts_qw, expert_qw_stride, experts_sc,
          expert_sc_stride, experts_global_scales, experts_bias, hidden);

  esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid) * 64u, weighted_acc);
  esimd::barrier();
  if (rem != 0 || nt >= num_n_tiles) return false;
  const uint32_t base_off = static_cast<uint32_t>(local_nt * kThreadsPerTile) * 64u;
  esimd::simd<float, 16> sum = weighted_acc;
#pragma unroll
  for (int t = 1; t < kThreadsPerTile; ++t) {
    sum += esimd::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(t) * 64u);
  }
  sum_out = sum;
  return true;
}

template <typename Trait, int SPLIT_K, int kExpertThreads = 8,
          int kWgTiles = (SPLIT_K == 1) ? 2 : 1>
XEDEEK_ESIMD_INLINE void moe_down_accum_kernel(
    sycl::nd_item<1> item, int num_k_groups, int num_n_tiles, int num_active,
    const int32_t* active_expert_ids, const float* active_expert_weights, const sycl::half* x_mid,
    int inter, const uint32_t* experts_qw, size_t expert_qw_stride,
    const typename Trait::ScaleT* experts_sc, size_t expert_sc_stride,
    const sycl::half* residual_add, sycl::half* y, const float* experts_global_scales = nullptr,
    const sycl::half* experts_bias = nullptr, int hidden = 0) {
  int nt = 0;
  esimd::simd<float, 16> sum;
  if (!moe_down_compute_reduce<Trait, SPLIT_K, kExpertThreads, kWgTiles>(
          item, num_k_groups, num_n_tiles, num_active, active_expert_ids, active_expert_weights,
          x_mid, inter, experts_qw, expert_qw_stride, experts_sc, expert_sc_stride, nt, sum,
          experts_global_scales, experts_bias, hidden)) {
    return;
  }
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + nt * 16, kActProps));
  }
  if constexpr (Trait::kUseStoreProps) {
    esimd::block_store<sycl::half, 16>(y + nt * 16, esimd::simd<sycl::half, 16>(sum), kStoreProps);
  } else {
    esimd::block_store<sycl::half, 16>(y + nt * 16, esimd::simd<sycl::half, 16>(sum));
  }
}

template <typename Trait>
XEDEEK_ESIMD_INLINE void run_moe_gate_up_xmx_bundle(
    const sycl::half* x, const uint32_t* slot_qw, const sycl::half* slot_sc,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    const esimd::simd<int32_t, 8>& bundle_g, const esimd::simd<int32_t, 8>& bundle_pref, int n_grp,
    int total_toks, int base_in_g, int group_stride, int lid, int wg_in_b, int num_tiles,
    int num_k_groups, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kGroup = Trait::kGroup;
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  const int nt_wg_base = wg_in_b * 4;
  if (nt_wg_base >= num_tiles) return;

  auto lookup_tok_off = [&](int pos) XEDEEK_ESIMD_LAMBDA -> uint32_t {
    if (pos >= total_toks) pos = 0;
    const int gk = bundle_find_group(pos, n_grp, bundle_pref);
    const int32_t tid =
        group_tok_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                      static_cast<size_t>(base_in_g + (pos - bundle_pref[gk]))];
    return static_cast<uint32_t>(tid) * static_cast<uint32_t>(hidden);
  };

  auto emit_swiglu_row = [&](int my_nt, int pos, esimd::simd<float, 16> g_sum,
                             esimd::simd<float, 16> u_sum) XEDEEK_ESIMD_LAMBDA {
    const int gk = bundle_find_group(pos, n_grp, bundle_pref);
    const int32_t pair_id =
        group_pair_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                       static_cast<size_t>(base_in_g + (pos - bundle_pref[gk]))];
    esimd::block_store<sycl::half, 16>(out_mid + static_cast<size_t>(pair_id) * inter + my_nt * 16,
                                       Trait::eval_act(g_sum, u_sum, gate_cap, up_cap));
  };

  esimd::simd<float, 64> g0_0 = 0.0f, g0_1 = 0.0f, g1_0 = 0.0f, g1_1 = 0.0f;
  esimd::simd<float, 64> u0_0 = 0.0f, u0_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

  if ((num_k_groups & 1) == 0 && num_k_groups >= 2 && total_toks <= 16) {
    const int tk = lid >> 3;
    const int sub_lid = lid & 7;
    const int tm = sub_lid >> 2;
    const int tn = sub_lid & 3;
    const int my_nt = nt_wg_base + tn;
    const uint32_t r0_off = lookup_tok_off(sub_lid * 2 + 0);
    const uint32_t r1_off = lookup_tok_off(sub_lid * 2 + 1);
    const int unpack_wt = 2 * nt_wg_base + sub_lid;
    const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
    const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kU32PerBlk;
    const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * 16u;
    const uint32_t a_store_off = static_cast<uint32_t>(lid) * 64u;
    const uint32_t a_load_off = static_cast<uint32_t>(tk * 2 + tm) * 256u;
    const uint32_t b_tk_base = 2048u + static_cast<uint32_t>(tk) * 4096u;
    const uint32_t u_b_base = b_tk_base + static_cast<uint32_t>(sub_lid) * 512u;

    struct Sk2Step {
      const sycl::half* x;
      uint32_t r0_off, r1_off, a_store_off, a_load_off, b_tk_base;
      int tn;
      esimd::simd<float, 64>& g0_0;
      esimd::simd<float, 64>& g0_1;
      esimd::simd<float, 64>& u0_0;
      esimd::simd<float, 64>& u0_1;
      XEDEEK_ESIMD_INLINE void load_a(uint32_t k_off) const {
        esimd::simd<sycl::half, 32> a_32;
        a_32.select<16, 1>(0) = esimd::block_load<sycl::half, 16>(x + (r0_off + k_off), kActProps);
        a_32.select<16, 1>(16) = esimd::block_load<sycl::half, 16>(x + (r1_off + k_off), kActProps);
        esimd::slm_block_store<sycl::half, 32>(a_store_off, a_32);
      }
      XEDEEK_ESIMD_INLINE void dpas() const {
        esimd::barrier();
        esimd::simd<sycl::half, 128> A = esimd::slm_block_load<sycl::half, 128>(a_load_off);
        const uint32_t bg_off = b_tk_base + static_cast<uint32_t>((2 * tn) * 512);
        esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(bg_off);
        esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(bg_off + 256u);
        g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A);
        g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A);
        const uint32_t bu_off = b_tk_base + static_cast<uint32_t>((2 * tn + 1) * 512);
        B0 = esimd::slm_block_load<sycl::half, 128>(bu_off);
        B1 = esimd::slm_block_load<sycl::half, 128>(bu_off + 256u);
        u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A);
        u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A);
        esimd::barrier();
      }
    };
    Sk2Step step{x, r0_off, r1_off, a_store_off, a_load_off, b_tk_base, tn, g0_0, g0_1, u0_0, u0_1};

#pragma nounroll
    for (int kg = (tk * num_k_groups) >> 1; kg < ((tk + 1) * num_k_groups) >> 1; ++kg) {
      const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
          slot_sc + u_s_base + static_cast<size_t>(kg) * 16u, kActProps);
      Trait::xmx_sk2_kgroup(slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk, scale_h, kg,
                            u_b_base, step);
    }

    for (int half_r = 0; half_r < 2; ++half_r) {
      const uint32_t my_red_base = static_cast<uint32_t>(lid) * 512u;
#pragma unroll
      for (int r4 = 0; r4 < 4; ++r4) {
        const int r = half_r * 4 + r4;
        esimd::slm_block_store<float, 16>(my_red_base + static_cast<uint32_t>(r4) * 128u,
                                          join_dpas_row16(g0_0, g0_1, r));
        esimd::slm_block_store<float, 16>(my_red_base + static_cast<uint32_t>(r4) * 128u + 64u,
                                          join_dpas_row16(u0_0, u0_1, r));
      }
      esimd::barrier();
      if (my_nt < num_tiles) {
        for (int r4 = tk; r4 < 4; r4 += 2) {
          const int pos = tm * 8 + half_r * 4 + r4;
          if (pos < total_toks) {
            const uint32_t row_off = static_cast<uint32_t>(r4) * 128u;
            const uint32_t s0 = static_cast<uint32_t>(sub_lid) * 512u + row_off;
            const uint32_t s1 = static_cast<uint32_t>(8 + sub_lid) * 512u + row_off;
            emit_swiglu_row(
                my_nt, pos,
                esimd::slm_block_load<float, 16>(s0) + esimd::slm_block_load<float, 16>(s1),
                esimd::slm_block_load<float, 16>(s0 + 64u) +
                    esimd::slm_block_load<float, 16>(s1 + 64u));
          }
        }
      }
      if (half_r == 0) esimd::barrier();
    }
    return;
  }

  const int tm = lid >> 2;
  const int tn = lid & 3;
  const int u_wt = lid >> 1;
  const int u_ks = lid & 1;
  const int my_nt = nt_wg_base + tn;
  const uint32_t r0_off = lookup_tok_off(lid * 4 + 0);
  const uint32_t r1_off = lookup_tok_off(lid * 4 + 1);
  const uint32_t r2_off = lookup_tok_off(lid * 4 + 2);
  const uint32_t r3_off = lookup_tok_off(lid * 4 + 3);
  const bool need_a_load = (lid * 4 < total_toks);

  const int unpack_wt = 2 * nt_wg_base + u_wt;
  const int safe_u_wt = (unpack_wt < 2 * num_tiles) ? unpack_wt : (2 * num_tiles - 1);
  const size_t u_w_base = static_cast<size_t>(safe_u_wt) * num_k_groups * kU32PerBlk;
  const size_t u_s_base = static_cast<size_t>(safe_u_wt) * num_k_groups * 16u;
  const uint32_t u_b0_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
  const uint32_t u_b1_off = 4096u + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 1) * 256);
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;

#pragma nounroll
  for (int kg = 0; kg < num_k_groups; ++kg) {
    const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
        slot_sc + u_s_base + static_cast<size_t>(kg) * 16u, kActProps);
    const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk;
#pragma nounroll
    for (int chunk = 0; chunk < Trait::kBk32ChunksPerGroup; ++chunk) {
      const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + chunk * 32);
      Trait::xmx_bk32_store_b_and_a(
          w_kg, scale_h, chunk, u_ks, u_b0_off, u_b1_off, [&]() XEDEEK_ESIMD_LAMBDA {
            if (need_a_load) {
              esimd::simd<sycl::half, 32> xr0, xr1, xr2, xr3;
              load_4_rows_32(x, r0_off, r1_off, r2_off, r3_off, k_off, xr0, xr1, xr2, xr3);
              pack_4x32_to_slm_ks01(a_slm_rel, 2048u + a_slm_rel, xr0, xr1, xr2, xr3);
            }
          });
      esimd::barrier();
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t a0_off = static_cast<uint32_t>(ks * 64 + tm * 8) * 32u;
        esimd::simd<sycl::half, 128> A0 = esimd::slm_block_load<sycl::half, 128>(a0_off);
        const uint32_t bg_off = 4096u + static_cast<uint32_t>(((2 * tn) * 2 + ks) * 512);
        esimd::simd<sycl::half, 128> B0 = esimd::slm_block_load<sycl::half, 128>(bg_off);
        esimd::simd<sycl::half, 128> B1 = esimd::slm_block_load<sycl::half, 128>(bg_off + 256u);
        g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A0);
        g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A0);
        if (total_toks > 32) {
          esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a0_off + 1024u);
          g1_0 = xmx::dpas<8, 8, float>(g1_0, B0, A1);
          g1_1 = xmx::dpas<8, 8, float>(g1_1, B1, A1);
        }
        const uint32_t bu_off = 4096u + static_cast<uint32_t>(((2 * tn + 1) * 2 + ks) * 512);
        B0 = esimd::slm_block_load<sycl::half, 128>(bu_off);
        B1 = esimd::slm_block_load<sycl::half, 128>(bu_off + 256u);
        u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A0);
        u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A0);
        if (total_toks > 32) {
          esimd::simd<sycl::half, 128> A1 = esimd::slm_block_load<sycl::half, 128>(a0_off + 1024u);
          u1_0 = xmx::dpas<8, 8, float>(u1_0, B0, A1);
          u1_1 = xmx::dpas<8, 8, float>(u1_1, B1, A1);
        }
      }
      esimd::barrier();
    }
  }

  if (my_nt < num_tiles) {
    auto flush_blk = [&](int row_base, esimd::simd<float, 64>& ga0, esimd::simd<float, 64>& ga1,
                         esimd::simd<float, 64>& ua0,
                         esimd::simd<float, 64>& ua1) XEDEEK_ESIMD_LAMBDA {
      if (row_base >= total_toks) return;
      const int valid_r = ((total_toks - row_base) < 8) ? (total_toks - row_base) : 8;
      for (int r = 0; r < valid_r; ++r) {
        emit_swiglu_row(my_nt, row_base + r, join_dpas_row16(ga0, ga1, r),
                        join_dpas_row16(ua0, ua1, r));
      }
    };
    flush_blk(tm * 8, g0_0, g0_1, u0_0, u0_1);
    flush_blk(32 + tm * 8, g1_0, g1_1, u1_0, u1_1);
  }
}

template <typename Trait, int SPLIT_K>
XEDEEK_ESIMD_INLINE void moe_gate_up_swiglu_grouped_kernel(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_groups, const sycl::half* x, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sc, size_t expert_sc_stride,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid, int num_tiles,
    int num_k_groups, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kThreadSlmBytes = 8u * 64u;
  constexpr uint32_t kSlmBytes =
      (Trait::kHasGroupedGateUpBundleFuse && SPLIT_K >= 4)
          ? 12288u
          : ((SPLIT_K > 1) ? static_cast<uint32_t>(kLocal) * kThreadSlmBytes : 0u);
  if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int g = wg_id / wgs_per_group;
  const int32_t slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  const int lid = static_cast<int>(item.get_local_id(0));
  const int wg_in_g = wg_id - g * wgs_per_group;

  if constexpr (Trait::kHasGroupedGateUpBundleFuse && SPLIT_K >= 4) {
    esimd::simd<int32_t, 8> bundle_g = 0, bundle_pref = 0;
    bundle_g[0] = g;
    int n_grp = 1, total_toks = cnt;
    if (!coalesce_slot_bundle(group_slots, group_tok_cnt, g, slot, num_groups, lid, 8, bundle_g,
                              bundle_pref, n_grp, total_toks)) {
      return;
    }
    if (n_grp >= 2) {
      run_moe_gate_up_xmx_bundle<Trait>(x, expert_plane(experts_qw, slot, expert_qw_stride),
                                        expert_plane(experts_sc, slot, expert_sc_stride),
                                        group_tok_ids, group_pair_ids, out_mid, bundle_g,
                                        bundle_pref, n_grp, total_toks, 0, 8, lid, wg_in_g,
                                        num_tiles, num_k_groups, inter, hidden, gate_cap, up_cap);
      return;
    }
  } else {
    (void)num_groups;
  }

  const int local_t = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_in_g * kWgTiles + local_t;
  const bool valid_tile = (nt < num_tiles);
  const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
  const sycl::half* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
  const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * kU32PerBlk;
  const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kU32PerBlk;
  const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * 16u;
  const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 16u;
  const int32_t* g_toks = group_tok_ids + static_cast<size_t>(g) * 8u;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * 8u;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  auto store_swiglu = [&](int r, esimd::simd<float, 16> g_sum, esimd::simd<float, 16> u_sum,
                          int base) XEDEEK_ESIMD_LAMBDA {
    esimd::block_store<sycl::half, 16>(
        out_mid + static_cast<size_t>(g_pairs[base + r]) * inter + nt * 16,
        Trait::eval_act(g_sum, u_sum, gate_cap, up_cap));
  };

  for (int base = 0; base < cnt; base += 4) {
    const int bn = ((cnt - base) < 4) ? (cnt - base) : 4;
    const int32_t tok0 = g_toks[base + 0];
    const int32_t tok1 = (bn > 1) ? g_toks[base + 1] : tok0;
    const int32_t tok2 = (bn > 2) ? g_toks[base + 2] : tok0;
    const int32_t tok3 = (bn > 3) ? g_toks[base + 3] : tok0;
    // Reduce and store inside each WG-uniform `kBn` arm instead of merging into a shared
    // 64-float `sg`/`su` PHI across `bn=1..4`: oneAPI 2026.2.1 IGC emits a WAR-clobbering
    // register copy (`r68 <- r78` before `r76 <- r68`) at the `BN=4, SPLIT_K=1` join,
    // overwriting `r=0` gate with up.
    dispatch_bn_1_4(bn, [&](auto bn_c) XEDEEK_ESIMD_LAMBDA {
      constexpr int kBn = bn_c.value;
      esimd::simd<float, kBn * 16> sgn = 0.0f, sun = 0.0f;
      if (valid_tile) {
        Trait::template gate_up_range_ntok<kBn>(x, hidden, tok0, (kBn > 1) ? tok1 : tok0,
                                                (kBn > 2) ? tok2 : tok0, (kBn > 3) ? tok3 : tok0,
                                                slot_qw, slot_sc, gate_w_base, up_w_base,
                                                gate_s_base, up_s_base, kg_begin, kg_end, sgn, sun);
      }
      slm_reduce_pair_rows_splitk<kBn, SPLIT_K>(
          lid, local_t, s, valid_tile, kBn, base + 4 < cnt,
          [&](int r, esimd::simd<float, 16>& gv, esimd::simd<float, 16>& uv) XEDEEK_ESIMD_LAMBDA {
            gv = sgn.template select<16, 1>(r * 16);
            uv = sun.template select<16, 1>(r * 16);
          },
          [&](int r, esimd::simd<float, 16> g_sum, esimd::simd<float, 16> u_sum)
              XEDEEK_ESIMD_LAMBDA { store_swiglu(r, g_sum, u_sum, base); });
    });
  }
}

template <typename Trait>
XEDEEK_ESIMD_INLINE void moe_gate_up_swiglu_xmx_kernel(
    sycl::nd_item<1> item, int wgs_per_bundle, int m_chunks, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int k_merge, int num_groups, const sycl::half* x,
    const uint32_t* experts_qw, size_t expert_qw_stride, const sycl::half* experts_sc,
    size_t expert_sc_stride, const int32_t* group_tok_ids, const int32_t* group_pair_ids,
    sycl::half* out_mid, int group_stride, int num_tiles, int num_k_groups, int inter, int hidden,
    float gate_cap, float up_cap) {
  esimd::slm_init<12288u>();
  const int lid = static_cast<int>(item.get_local_id(0));
  int wg_in_b = 0, base_in_g = 0, n_grp = 0, total_toks = 0;
  int32_t slot = -1;
  esimd::simd<int32_t, 8> bundle_g, bundle_pref;
  if (!init_xmx_bundle<64>(static_cast<int>(item.get_group(0)), wgs_per_bundle, m_chunks,
                           group_slots, group_tok_cnt, k_merge, num_groups, lid, wg_in_b, slot,
                           base_in_g, bundle_g, bundle_pref, n_grp, total_toks)) {
    return;
  }
  run_moe_gate_up_xmx_bundle<Trait>(x, expert_plane(experts_qw, slot, expert_qw_stride),
                                    expert_plane(experts_sc, slot, expert_sc_stride), group_tok_ids,
                                    group_pair_ids, out_mid, bundle_g, bundle_pref, n_grp,
                                    total_toks, base_in_g, group_stride, lid, wg_in_b, num_tiles,
                                    num_k_groups, inter, hidden, gate_cap, up_cap);
}

template <typename Trait, int SPLIT_K>
XEDEEK_ESIMD_INLINE void moe_down_grouped_stage1_kernel(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_n_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sc, size_t expert_sc_stride,
    int num_k_groups, const int32_t* group_pair_ids, const float* group_tok_wts,
    const sycl::half* x_mid, int inter, sycl::half* pair_out_half, int hidden) {
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kThreadSlmBytes = 4u * 64u;
  if constexpr (SPLIT_K > 1) esimd::slm_init<static_cast<uint32_t>(kLocal) * kThreadSlmBytes>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int g = wg_id / wgs_per_group;
  const int32_t slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  const int lid = static_cast<int>(item.get_local_id(0));
  const int wg_in_g = wg_id - g * wgs_per_group;
  const int local_t = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_in_g * kWgTiles + local_t;
  const bool valid_tile = (nt < num_n_tiles);
  const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
  const sycl::half* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
  const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * kU32PerBlk;
  const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * 16u;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * 8u;
  const float* g_wts = group_tok_wts + static_cast<size_t>(g) * 8u;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  for (int base = 0; base < cnt; base += 4) {
    const int bn = ((cnt - base) < 4) ? (cnt - base) : 4;
    const int32_t pid0 = g_pairs[base + 0];
    const int32_t pid1 = (bn > 1) ? g_pairs[base + 1] : pid0;
    const int32_t pid2 = (bn > 2) ? g_pairs[base + 2] : pid0;
    const int32_t pid3 = (bn > 3) ? g_pairs[base + 3] : pid0;
    esimd::simd<float, 64> sp = 0.0f;
    if (valid_tile) {
      dispatch_down_range_bn<Trait>(bn, x_mid, inter, pid0, pid1, pid2, pid3, slot_qw, slot_sc,
                                    tile_w_base, tile_s_base, kg_begin, kg_end, sp);
    }

    slm_reduce_rows_splitk<4, SPLIT_K>(
        lid, local_t, s, valid_tile, bn, base + 4 < cnt,
        [&](int r) XEDEEK_ESIMD_LAMBDA { return sp.select<16, 1>(r * 16); },
        [&](int r, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA {
          esimd::block_store<sycl::half, 16>(
              pair_out_half + static_cast<size_t>(g_pairs[base + r]) * hidden + nt * 16,
              esimd::simd<sycl::half, 16>(sum * g_wts[base + r]), kStoreProps);
        });
  }
}

template <typename Trait>
XEDEEK_ESIMD_INLINE void moe_down_grouped_xmx_stage1_kernel(
    sycl::nd_item<1> item, int wgs_per_bundle, int m_chunks, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int k_merge, int num_groups, int num_n_tiles,
    const int32_t* group_pair_ids, int group_stride, int inter, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sc, size_t expert_sc_stride,
    int num_k_groups, const sycl::half* x_mid, const float* group_tok_wts,
    sycl::half* pair_out_half, int hidden) {
  constexpr int kGroup = Trait::kGroup;
  constexpr size_t kU32PerBlk = Trait::kU32PerBlk;
  esimd::slm_init<2048u>();

  const int lid = static_cast<int>(item.get_local_id(0));
  int wg_in_b = 0, base_in_g = 0, n_grp = 0, total_toks = 0;
  int32_t slot = -1;
  esimd::simd<int32_t, 8> bundle_g, bundle_pref;
  if (!init_xmx_bundle<32>(static_cast<int>(item.get_group(0)), wgs_per_bundle, m_chunks,
                           group_slots, group_tok_cnt, k_merge, num_groups, lid, wg_in_b, slot,
                           base_in_g, bundle_g, bundle_pref, n_grp, total_toks)) {
    return;
  }

  const int my_nt = wg_in_b * 16 + lid;
  const int safe_nt = (my_nt < num_n_tiles) ? my_nt : (num_n_tiles - 1);
  auto lookup_pair_off = [&](int pos) XEDEEK_ESIMD_LAMBDA -> uint32_t {
    if (pos >= total_toks) pos = 0;
    const int gk = bundle_find_group(pos, n_grp, bundle_pref);
    const int32_t pid =
        group_pair_ids[static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                       static_cast<size_t>(base_in_g + (pos - bundle_pref[gk]))];
    return static_cast<uint32_t>(pid) * static_cast<uint32_t>(inter);
  };

  const uint32_t r0_off = lookup_pair_off(lid * 2 + 0);
  const uint32_t r1_off = lookup_pair_off(lid * 2 + 1);
  const bool need_a_load = (lid * 2 < total_toks);
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 64u;
  const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
  const sycl::half* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
  const size_t u_w_base = static_cast<size_t>(safe_nt) * num_k_groups * kU32PerBlk;
  const size_t u_s_base = static_cast<size_t>(safe_nt) * num_k_groups * 16u;

  esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;
  esimd::simd<float, 64> c2_0 = 0.0f, c2_1 = 0.0f, c3_0 = 0.0f, c3_1 = 0.0f;

#pragma nounroll
  for (int kg = 0; kg < num_k_groups; ++kg) {
    const esimd::simd<sycl::half, 16> scale_h = esimd::block_load<sycl::half, 16>(
        slot_sc + u_s_base + static_cast<size_t>(kg) * 16u, kActProps);
    const uint32_t* w_kg = slot_qw + u_w_base + static_cast<size_t>(kg) * kU32PerBlk;
#pragma nounroll
    for (int chunk = 0; chunk < Trait::kBk32ChunksPerGroup; ++chunk) {
      const uint32_t k_off = static_cast<uint32_t>(kg * kGroup + chunk * 32);
      if (need_a_load) {
        esimd::simd<sycl::half, 32> xr0 =
            esimd::block_load<sycl::half, 32>(x_mid + (r0_off + k_off), kActProps);
        esimd::simd<sycl::half, 32> xr1 =
            esimd::block_load<sycl::half, 32>(x_mid + (r1_off + k_off), kActProps);
        esimd::simd<sycl::half, 32> a_ks0, a_ks1;
        a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
        a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
        a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
        a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
        esimd::slm_block_store<sycl::half, 32>(a_slm_rel, a_ks0);
        esimd::slm_block_store<sycl::half, 32>(1024u + a_slm_rel, a_ks1);
      }
      Trait::xmx_down_bk32_compute(w_kg, scale_h, chunk,
                                   [&](int ks, const esimd::simd<sycl::half, 128>& B0,
                                       const esimd::simd<sycl::half, 128>& B1) XEDEEK_ESIMD_LAMBDA {
                                     const uint32_t a_ks_base = static_cast<uint32_t>(ks) * 1024u;
                                     esimd::simd<sycl::half, 128> A =
                                         esimd::slm_block_load<sycl::half, 128>(a_ks_base);
                                     c0_0 = xmx::dpas<8, 8, float>(c0_0, B0, A);
                                     c0_1 = xmx::dpas<8, 8, float>(c0_1, B1, A);
                                     if (total_toks > 8) {
                                       A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 256u);
                                       c1_0 = xmx::dpas<8, 8, float>(c1_0, B0, A);
                                       c1_1 = xmx::dpas<8, 8, float>(c1_1, B1, A);
                                     }
                                     if (total_toks > 16) {
                                       A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 512u);
                                       c2_0 = xmx::dpas<8, 8, float>(c2_0, B0, A);
                                       c2_1 = xmx::dpas<8, 8, float>(c2_1, B1, A);
                                     }
                                     if (total_toks > 24) {
                                       A = esimd::slm_block_load<sycl::half, 128>(a_ks_base + 768u);
                                       c3_0 = xmx::dpas<8, 8, float>(c3_0, B0, A);
                                       c3_1 = xmx::dpas<8, 8, float>(c3_1, B1, A);
                                     }
                                   });
      esimd::barrier();
    }
  }

  if (my_nt < num_n_tiles) {
    auto store_down_block = [&](int r0, esimd::simd<float, 64>& a0,
                                esimd::simd<float, 64>& a1) XEDEEK_ESIMD_LAMBDA {
      if (r0 >= total_toks) return;
      const int valid = ((total_toks - r0) < 8) ? (total_toks - r0) : 8;
      for (int r = 0; r < valid; ++r) {
        const int pos = r0 + r;
        const int gk = bundle_find_group(pos, n_grp, bundle_pref);
        const size_t idx_g = static_cast<size_t>(bundle_g[gk]) * static_cast<size_t>(group_stride) +
                             static_cast<size_t>(base_in_g + (pos - bundle_pref[gk]));
        esimd::block_store<sycl::half, 16>(
            pair_out_half + static_cast<size_t>(group_pair_ids[idx_g]) * hidden + my_nt * 16,
            esimd::simd<sycl::half, 16>(join_dpas_row16(a0, a1, r) * group_tok_wts[idx_g]),
            kStoreProps);
      }
    };
    store_down_block(0, c0_0, c0_1);
    store_down_block(8, c1_0, c1_1);
    store_down_block(16, c2_0, c2_1);
    store_down_block(24, c3_0, c3_1);
  }
}

template <int VEC_W, bool GATHER16>
XEDEEK_ESIMD_INLINE esimd::simd<float, VEC_W> reduce_tok_hot_pairs(const sycl::half* pair_out_half,
                                                                   const int32_t* tok_hot_cnt,
                                                                   const int32_t* tok_hot_pair_ids,
                                                                   int tok, int top_k, int hidden,
                                                                   int col) {
  esimd::simd<float, VEC_W> sum = 0.0f;
  const int h_cnt = tok_hot_cnt[tok];
  const int32_t* t_pairs = tok_hot_pair_ids + static_cast<size_t>(tok) * top_k;
  if constexpr (GATHER16) {
    for (int c = 0; c < h_cnt; c += 16) {
      const int rem = ((h_cnt - c) < 16) ? (h_cnt - c) : 16;
      const esimd::simd<uint32_t, 16> idx(0u, 1u);
      const esimd::simd<int32_t, 16> pids =
          esimd::gather<int32_t, 16>(t_pairs + c, idx * 4u, idx < static_cast<uint32_t>(rem));
      for (int j = 0; j < rem; ++j) {
        sum += esimd::simd<float, VEC_W>(esimd::block_load<sycl::half, VEC_W>(
            pair_out_half + static_cast<size_t>(pids[j]) * hidden + col, kActProps));
      }
    }
  } else {
    for (int j = 0; j < h_cnt; ++j) {
      sum += esimd::simd<float, VEC_W>(esimd::block_load<sycl::half, VEC_W>(
          pair_out_half + static_cast<size_t>(t_pairs[j]) * hidden + col, kActProps));
    }
  }
  return sum;
}

template <int VEC_W, bool GATHER16, bool USE_STORE_PROPS>
XEDEEK_ESIMD_INLINE void moe_down_reduce_stage2_residual_kernel(
    sycl::nd_item<2> item, int num_tiles, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, int top_k, const sycl::half* pair_out_half, int hidden,
    const sycl::half* residual_add, sycl::half* y) {
  const int tok = static_cast<int>(item.get_group(0));
  const int vt = static_cast<int>(item.get_global_id(1));
  if (vt >= num_tiles) return;
  const int col = vt * VEC_W;
  esimd::simd<float, VEC_W> sum = reduce_tok_hot_pairs<VEC_W, GATHER16>(
      pair_out_half, tok_hot_cnt, tok_hot_pair_ids, tok, top_k, hidden, col);
  if (residual_add != nullptr) {
    sum += esimd::simd<float, VEC_W>(esimd::block_load<sycl::half, VEC_W>(
        residual_add + static_cast<size_t>(tok) * hidden + col, kActProps));
  }
  if constexpr (USE_STORE_PROPS) {
    esimd::block_store<sycl::half, VEC_W>(y + static_cast<size_t>(tok) * hidden + col,
                                          esimd::simd<sycl::half, VEC_W>(sum), kStoreProps);
  } else {
    esimd::block_store<sycl::half, VEC_W>(y + static_cast<size_t>(tok) * hidden + col,
                                          esimd::simd<sycl::half, VEC_W>(sum));
  }
}

template <int VEC_W>
XEDEEK_ESIMD_INLINE void moe_down_reduce_stage2_hc_inject_kernel(
    sycl::nd_item<2> item, int num_vec_tiles, const int32_t* tok_hot_cnt,
    const int32_t* tok_hot_pair_ids, int top_k, const sycl::half* pair_out_half, int hidden,
    const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out, const float* sh_post,
    int sh_post_stride, sycl::half* x_hc) {
  const int tok = static_cast<int>(item.get_group(0));
  const int vt = static_cast<int>(item.get_global_id(1));
  if (vt >= num_vec_tiles) return;
  const int col = vt * VEC_W;
  const esimd::simd<float, VEC_W> sum = reduce_tok_hot_pairs<VEC_W, true>(
      pair_out_half, tok_hot_cnt, tok_hot_pair_ids, tok, top_k, hidden, col);
  const size_t h_stride = static_cast<size_t>(hidden);
  const size_t tok_h = static_cast<size_t>(tok) * h_stride;
  const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
      mlp_post + static_cast<size_t>(tok) * static_cast<size_t>(mlp_post_stride), kMetaProps);
  const bool has_sh = (shared_out != nullptr && sh_post != nullptr);
  esimd::simd<float, VEC_W> sh_v = 0.0f;
  esimd::simd<float, 4> sp = 0.0f;
  if (has_sh) {
    sh_v = esimd::block_load<sycl::half, VEC_W>(shared_out + tok_h + col, kActProps);
    sp = esimd::block_load<float, 4>(
        sh_post + static_cast<size_t>(tok) * static_cast<size_t>(sh_post_stride), kMetaProps);
  }
  hc4_dual_inject_vec<VEC_W>(x_hc + tok_h * 4u + col, h_stride, mp, sum, has_sh, sp, sh_v);
}

// Shared folded shared_dn + SLM reduction + 4-stream HC dual-block inject epilogue for M=1..4.
template <int M_TILE, int SPLIT_K>
XEDEEK_ESIMD_INLINE void moe_w4a16_folded_shared_dn_hc_epilogue(
    int lid, int local_nt, int rem, int nt, int num_n_tiles, int num_k_groups, int inter,
    const esimd::simd<float, 16> (&acc)[M_TILE], const sycl::half* shared_mid,
    const uint32_t* shared_dn_qw, const sycl::half* shared_dn_sc, const float* sh_post,
    const float* mlp_post, int mlp_post_stride, const sycl::half* shared_out, int sh_post_stride,
    int hidden, sycl::half* x_hc, int active_m = M_TILE) {
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr int kShSlots = 4;
  constexpr uint32_t kRowBytes = 64u;
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  constexpr uint32_t kMoeSlmBytes = static_cast<uint32_t>(kLocal) * kThreadSlmBytes;

  const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    esimd::slm_block_store<float, 16>(my_off + static_cast<uint32_t>(r) * kRowBytes, acc[r]);
  }

  const bool has_fused_sh = (shared_mid != nullptr && shared_dn_qw != nullptr &&
                             shared_dn_sc != nullptr && sh_post != nullptr);
  if (has_fused_sh && nt < num_n_tiles && rem < kShSlots) {
    esimd::simd<float, M_TILE * 16> sh_acc = 0.0f;
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * 16u;
    for (int kg = rem; kg < num_k_groups; kg += kShSlots) {
      if constexpr (M_TILE == 1) {
        sh_acc +=
            W4A16MoeTrait::kgroup_dot16(shared_mid + static_cast<size_t>(kg) * 128u,
                                        shared_dn_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                                        shared_dn_sc + tile_s_base + static_cast<size_t>(kg) * 16u);
      } else {
        esimd::simd<float, M_TILE * 16> sh_tmp;
        W4A16MoeTrait::down_range_ntok<M_TILE>(shared_mid, inter, 0, (active_m > 1) ? 1 : 0,
                                               (active_m > 2) ? 2 : 0, (active_m > 3) ? 3 : 0,
                                               shared_dn_qw, shared_dn_sc, tile_w_base, tile_s_base,
                                               kg, kg + 1, sh_tmp);
        sh_acc += sh_tmp;
      }
    }
    const uint32_t sh_off =
        kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots + rem) * kThreadSlmBytes;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::slm_block_store<float, 16>(sh_off + static_cast<uint32_t>(r) * kRowBytes,
                                        sh_acc.template select<16, 1>(r * 16));
    }
  }
  esimd::barrier();

  if (rem < active_m && nt < num_n_tiles) {
    const int r = rem;
    const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
    const uint32_t base_off =
        static_cast<uint32_t>(local_nt * kThreadsPerTile) * kThreadSlmBytes + r_off;
    const esimd::simd<float, 16> moe_sum =
        slm_reduce_splitk_vec16<kThreadsPerTile>(base_off, kThreadSlmBytes);
    const esimd::simd<float, 4> mp = esimd::block_load<float, 4>(
        mlp_post + static_cast<size_t>(r) * static_cast<size_t>(mlp_post_stride), kMetaProps);
    const bool has_sh = has_fused_sh || (shared_out != nullptr && sh_post != nullptr);
    esimd::simd<float, 16> sh_v = 0.0f;
    esimd::simd<float, 4> sp_w = 0.0f;
    if (has_fused_sh) {
      const uint32_t sh_base =
          kMoeSlmBytes + static_cast<uint32_t>(local_nt * kShSlots) * kThreadSlmBytes + r_off;
      sh_v = esimd::slm_block_load<float, 16>(sh_base);
      const int sh_red = (num_k_groups < kShSlots) ? num_k_groups : kShSlots;
      for (int t = 1; t < sh_red; ++t) {
        sh_v +=
            esimd::slm_block_load<float, 16>(sh_base + static_cast<uint32_t>(t) * kThreadSlmBytes);
      }
      sp_w = esimd::block_load<float, 4>(
          sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
    } else if (has_sh) {
      sh_v = esimd::block_load<sycl::half, 16>(
          shared_out + static_cast<size_t>(r) * hidden + nt * 16, kActProps);
      sp_w = esimd::block_load<float, 4>(
          sh_post + static_cast<size_t>(r) * static_cast<size_t>(sh_post_stride), kMetaProps);
    }
    const size_t h_stride = static_cast<size_t>(hidden);
    hc4_dual_inject_vec<16>(x_hc + static_cast<size_t>(r) * h_stride * 4u + nt * 16, h_stride, mp,
                            moe_sum, has_sh, sp_w, sh_v);
  }
}

template <int M_TILE, int SPLIT_K>
XEDEEK_ESIMD_INLINE void moe_w4a16_down_mtile_hc_inject_kernel(
    sycl::nd_item<1> item, int num_k_groups, int num_n_tiles, int num_groups,
    const int32_t* group_slots, const int32_t* group_tok_cnt, const uint32_t* experts_qw,
    size_t expert_qw_stride, const sycl::half* experts_sc, size_t expert_sc_stride,
    const int32_t* group_pair_ids, const int32_t* tok_hot_cnt, const float* group_tok_wts,
    const sycl::half* x_mid, int inter, const sycl::half* shared_mid, const uint32_t* shared_dn_qw,
    const sycl::half* shared_dn_sc, const float* sh_post, const float* mlp_post,
    int mlp_post_stride, const sycl::half* shared_out, int sh_post_stride, int hidden,
    sycl::half* x_hc, int active_m = M_TILE) {
  constexpr int kThreadsPerTile = 8 * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * 64u;
  constexpr int kPairs = M_TILE * DeviceHotBatchMeta::kMaxTopK;
  constexpr uint32_t kPartialsOff = static_cast<uint32_t>(kLocal + kWgTiles * 4) * kThreadSlmBytes;
  constexpr uint32_t kWeightsOff = kPartialsOff + kWgTiles * kPairs * SPLIT_K * 64u;
  esimd::slm_init<kWeightsOff + kPairs * 4u>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / kThreadsPerTile;
  const int rem = lid - local_nt * kThreadsPerTile;
  const int e_tid = rem / SPLIT_K;
  const int s = rem - e_tid * SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  // Both metadata builders assign dense pair IDs in token and then hot-rank order.
  // Grouping may fold a later row into any earlier expert. Keep the products separate
  // until they can be accumulated by the same lanes as in single-token decode.
  const uint32_t partial_base = kPartialsOff + (local_nt * kPairs * SPLIT_K + s) * 64u;
  auto store_pair = [&](size_t i, const esimd::simd<float, 16>& val) XEDEEK_ESIMD_LAMBDA {
    const int pid = group_pair_ids[i];
    esimd::slm_block_store<float, 16>(partial_base + pid * SPLIT_K * 64u, val);
    if (s == 0 && local_nt == 0)
      esimd::slm_scalar_store<float>(kWeightsOff + pid * 4u, group_tok_wts[i]);
  };

  if (nt < num_n_tiles) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * 16u;
    for (int g = e_tid; g < num_groups; g += 8) {
      const int32_t slot = group_slots[g];
      const int cnt = group_tok_cnt[g];
      if (slot < 0 || cnt <= 0) continue;
      const uint32_t* slot_qw = expert_plane(experts_qw, slot, expert_qw_stride);
      const sycl::half* slot_sc = expert_plane(experts_sc, slot, expert_sc_stride);
      const size_t g_off = static_cast<size_t>(g) * 8u;
      const int32_t pid0 = group_pair_ids[g_off + 0];
      if (cnt == 1) {
        esimd::simd<float, 16> exp_acc = 0.0f;
        const sycl::half* x_e = x_mid + static_cast<size_t>(pid0) * inter;
        for (int kg = kg_begin; kg < kg_end; ++kg) {
          exp_acc +=
              W4A16MoeTrait::kgroup_dot16(x_e + static_cast<size_t>(kg) * 128u,
                                          slot_qw + tile_w_base + static_cast<size_t>(kg) * 256u,
                                          slot_sc + tile_s_base + static_cast<size_t>(kg) * 16u);
        }
        store_pair(g_off, exp_acc);
      } else {
        const int eff_cnt = (M_TILE == 2) ? 2 : ((cnt < M_TILE) ? cnt : M_TILE);
        const int32_t pid1 = group_pair_ids[g_off + 1];
        const int32_t pid2 = (eff_cnt > 2) ? group_pair_ids[g_off + 2] : pid0;
        const int32_t pid3 = (eff_cnt > 3) ? group_pair_ids[g_off + 3] : pid0;
        esimd::simd<float, 64> sp;
        dispatch_down_range_bn<W4A16MoeTrait>(eff_cnt, x_mid, inter, pid0, pid1, pid2, pid3,
                                              slot_qw, slot_sc, tile_w_base, tile_s_base, kg_begin,
                                              kg_end, sp);
#pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
          if (r < eff_cnt) {
            store_pair(g_off + r, sp.select<16, 1>(r * 16));
          }
        }
      }
    }
  }

  esimd::barrier();
  esimd::simd<float, 16> acc[M_TILE];
  int first = 0;
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    acc[r] = 0.0f;
    const int count = (r < active_m) ? tok_hot_cnt[r] : 0;
    for (int e = e_tid; e < count && nt < num_n_tiles; e += 8) {
      const int pid = first + e;
      acc[r] += esimd::slm_block_load<float, 16>(partial_base + pid * SPLIT_K * 64u) *
                esimd::slm_scalar_load<float>(kWeightsOff + pid * 4u);
    }
    first += count;
  }

  moe_w4a16_folded_shared_dn_hc_epilogue<M_TILE, SPLIT_K>(
      lid, local_nt, rem, nt, num_n_tiles, num_k_groups, inter, acc, shared_mid, shared_dn_qw,
      shared_dn_sc, sh_post, mlp_post, mlp_post_stride, shared_out, sh_post_stride, hidden, x_hc,
      active_m);
}

[[nodiscard]] constexpr int moe_xmx_k_merge(int group_stride) noexcept {
  if (group_stride > 32) return 1;
  if (group_stride > 16) return 2;
  if (group_stride > 8) return 4;
  return 8;
}

}  // namespace xedeek::kernels::moe_detail

#define XEDEEK_DEFINE_MOE_M1_LAUNCHERS(TRAIT, GU_FN, DN_FN)                                        \
  template <int SPLIT_K>                                                                           \
  inline sycl::event GU_FN(sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw,        \
                           const sycl::half* experts_sc, const int32_t* active_expert_ids,         \
                           sycl::half* out_mid, int num_active, int inter, int hidden,             \
                           float gate_cap, float up_cap) {                                         \
    static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);                   \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup;                                  \
    constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);                     \
    constexpr int kLocal = kWgTiles * SPLIT_K;                                                     \
    const int num_tiles = inter / kTileN, total_tiles = num_active * num_tiles;                    \
    const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;                                   \
    const ::xedeek::MoeM1GateUpParams p{                                                           \
        x,                                                                                         \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        active_expert_ids,                                                                         \
        out_mid,                                                                                   \
        TRAIT::qweight_u32_count(2 * inter, hidden),                                               \
        TRAIT::scale_f16_count(2 * inter, hidden),                                                 \
        0u,                                                                                        \
        num_tiles,                                                                                 \
        total_tiles,                                                                               \
        hidden / kGroup,                                                                           \
        0,                                                                                         \
        inter,                                                                                     \
        gate_cap,                                                                                  \
        up_cap,                                                                                    \
        0u,                                                                                        \
    };                                                                                             \
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal), \
                                            sycl::range<1>(kLocal)),                               \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            moe_gate_up_swiglu_kernel<TRAIT, SPLIT_K>(                             \
                                item, p.num_tiles, p.total_tiles, p.active_expert_ids,             \
                                p.num_k_groups, p.experts_qw, p.expert_qw_stride,                  \
                                static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,  \
                                static_cast<const sycl::half*>(p.x), p.act_p0, p.act_p1,           \
                                static_cast<sycl::half*>(p.out_mid), p.inter);                     \
                          });                                                                      \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline sycl::event DN_FN(sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,    \
                           const sycl::half* experts_sc, const int32_t* active_expert_ids,         \
                           const float* active_expert_weights, sycl::half* y, int num_active,      \
                           int hidden, int inter, const sycl::half* residual_add) {                \
    static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);                                   \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup;                                  \
    constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1, kLocal = kWgTiles * 8 * SPLIT_K;              \
    const int num_n_tiles = hidden / kTileN;                                                       \
    const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;                                   \
    const ::xedeek::MoeM1DownAccumParams p{                                                        \
        x_mid,                                                                                     \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        active_expert_ids,                                                                         \
        active_expert_weights,                                                                     \
        residual_add,                                                                              \
        y,                                                                                         \
        TRAIT::qweight_u32_count(hidden, inter),                                                   \
        TRAIT::scale_f16_count(hidden, inter),                                                     \
        inter / kGroup,                                                                            \
        0,                                                                                         \
        num_n_tiles,                                                                               \
        num_active,                                                                                \
        hidden,                                                                                    \
        inter,                                                                                     \
    };                                                                                             \
    return q.parallel_for(                                                                         \
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),                   \
                          sycl::range<1>(kLocal)),                                                 \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          moe_down_accum_kernel<TRAIT, SPLIT_K>(                                                   \
              item, p.num_k_groups, p.num_n_tiles, p.num_active, p.active_expert_ids,              \
              p.active_expert_weights, static_cast<const sycl::half*>(p.x_mid), p.inter,           \
              p.experts_qw, p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc),      \
              p.expert_sc_stride, static_cast<const sycl::half*>(p.residual_add),                  \
              static_cast<sycl::half*>(p.y));                                                      \
        });                                                                                        \
  }

#define XEDEEK_DEFINE_MOE_GROUPED_LAUNCHERS(TRAIT, GU_GRP_FN, XMX_GU_FN, DN_S1_FN, XMX_DN_FN)      \
  template <int SPLIT_K>                                                                           \
  inline sycl::event GU_GRP_FN(sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw,    \
                               const sycl::half* experts_sc, const int32_t* group_slots,           \
                               const int32_t* group_tok_cnt, const int32_t* group_tok_ids,         \
                               const int32_t* group_pair_ids, sycl::half* out_mid, int num_groups, \
                               int inter, int hidden, float gate_cap, float up_cap) {              \
    static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8,                                    \
                  "Grouped MoE gate_up SPLIT_K must be 1, 4, or 8");                               \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup;                                  \
    constexpr int kWgTiles = (SPLIT_K == 1) ? 16 : (16 / SPLIT_K), kLocal = kWgTiles * SPLIT_K;    \
    const int num_tiles = inter / kTileN;                                                          \
    const int wgs_per_group = (num_tiles + kWgTiles - 1) / kWgTiles;                               \
    const int num_wgs = num_groups * wgs_per_group;                                                \
    const ::xedeek::MoeGroupedGateUpParams p{                                                      \
        x,                                                                                         \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        group_slots,                                                                               \
        group_tok_cnt,                                                                             \
        group_tok_ids,                                                                             \
        group_pair_ids,                                                                            \
        out_mid,                                                                                   \
        TRAIT::qweight_u32_count(2 * inter, hidden),                                               \
        TRAIT::scale_f16_count(2 * inter, hidden),                                                 \
        0u,                                                                                        \
        wgs_per_group,                                                                             \
        1,                                                                                         \
        0,                                                                                         \
        num_groups,                                                                                \
        8,                                                                                         \
        num_tiles,                                                                                 \
        hidden / kGroup,                                                                           \
        0,                                                                                         \
        inter,                                                                                     \
        hidden,                                                                                    \
        gate_cap,                                                                                  \
        up_cap,                                                                                    \
    };                                                                                             \
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal), \
                                            sycl::range<1>(kLocal)),                               \
                          [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            moe_gate_up_swiglu_grouped_kernel<TRAIT, SPLIT_K>(                     \
                                item, p.wgs_per_group, p.group_slots, p.group_tok_cnt,             \
                                p.num_groups, static_cast<const sycl::half*>(p.x), p.experts_qw,   \
                                p.expert_qw_stride, static_cast<const sycl::half*>(p.experts_sc),  \
                                p.expert_sc_stride, p.group_tok_ids, p.group_pair_ids,             \
                                static_cast<sycl::half*>(p.out_mid), p.num_tiles, p.num_k_groups,  \
                                p.inter, p.hidden, p.act_p0, p.act_p1);                            \
                          });                                                                      \
  }                                                                                                \
  inline sycl::event XMX_GU_FN(                                                                    \
      sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw,                             \
      const sycl::half* experts_sc, const int32_t* group_slots, const int32_t* group_tok_cnt,      \
      const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,            \
      int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {     \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup, kWgTiles = 4, kLocal = 16;       \
    const int num_tiles = inter / kTileN;                                                          \
    const int wgs_per_bundle = (num_tiles + kWgTiles - 1) / kWgTiles;                              \
    const int m_chunks = (group_stride > 64) ? ((group_stride + 63) / 64) : 1;                     \
    const int k_merge = moe_xmx_k_merge(group_stride);                                             \
    const int num_wgs = num_groups * m_chunks * wgs_per_bundle;                                    \
    const ::xedeek::MoeGroupedGateUpParams p{                                                      \
        x,                                                                                         \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        group_slots,                                                                               \
        group_tok_cnt,                                                                             \
        group_tok_ids,                                                                             \
        group_pair_ids,                                                                            \
        out_mid,                                                                                   \
        TRAIT::qweight_u32_count(2 * inter, hidden),                                               \
        TRAIT::scale_f16_count(2 * inter, hidden),                                                 \
        0u,                                                                                        \
        wgs_per_bundle,                                                                            \
        m_chunks,                                                                                  \
        k_merge,                                                                                   \
        num_groups,                                                                                \
        group_stride,                                                                              \
        num_tiles,                                                                                 \
        hidden / kGroup,                                                                           \
        0,                                                                                         \
        inter,                                                                                     \
        hidden,                                                                                    \
        gate_cap,                                                                                  \
        up_cap,                                                                                    \
    };                                                                                             \
    return q.parallel_for(                                                                         \
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),                   \
                          sycl::range<1>(kLocal)),                                                 \
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          moe_gate_up_swiglu_xmx_kernel<TRAIT>(                                                    \
              item, p.wgs_per_group, p.m_chunks, p.group_slots, p.group_tok_cnt, p.k_merge,        \
              p.num_groups, static_cast<const sycl::half*>(p.x), p.experts_qw, p.expert_qw_stride, \
              static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride, p.group_tok_ids,   \
              p.group_pair_ids, static_cast<sycl::half*>(p.out_mid), p.group_stride, p.num_tiles,  \
              p.num_k_groups, p.inter, p.hidden, p.act_p0, p.act_p1);                              \
        });                                                                                        \
  }                                                                                                \
  template <int SPLIT_K>                                                                           \
  inline void DN_S1_FN(sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,        \
                       const sycl::half* experts_sc, const int32_t* group_slots,                   \
                       const int32_t* group_tok_cnt, const int32_t* group_pair_ids,                \
                       const float* group_tok_wts, sycl::half* pair_out_half, int num_groups,      \
                       int hidden, int inter) {                                                    \
    static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 5);                   \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup;                                  \
    constexpr int kWgTiles = (SPLIT_K == 5) ? 4 : (16 / SPLIT_K), kLocal = kWgTiles * SPLIT_K;     \
    const int num_n_tiles = hidden / kTileN;                                                       \
    const int wgs_per_group = (num_n_tiles + kWgTiles - 1) / kWgTiles;                             \
    const int num_wgs = num_groups * wgs_per_group;                                                \
    const ::xedeek::MoeGroupedDownStage1Params p{                                                  \
        x_mid,                                                                                     \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        group_slots,                                                                               \
        group_tok_cnt,                                                                             \
        group_pair_ids,                                                                            \
        group_tok_wts,                                                                             \
        pair_out_half,                                                                             \
        TRAIT::qweight_u32_count(hidden, inter),                                                   \
        TRAIT::scale_f16_count(hidden, inter),                                                     \
        wgs_per_group,                                                                             \
        1,                                                                                         \
        0,                                                                                         \
        num_groups,                                                                                \
        8,                                                                                         \
        num_n_tiles,                                                                               \
        inter / kGroup,                                                                            \
        0,                                                                                         \
        hidden,                                                                                    \
        inter,                                                                                     \
    };                                                                                             \
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),        \
                                     sycl::range<1>(kLocal)),                                      \
                   [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                  \
                     moe_down_grouped_stage1_kernel<TRAIT, SPLIT_K>(                               \
                         item, p.wgs_per_group, p.group_slots, p.group_tok_cnt, p.num_n_tiles,     \
                         p.experts_qw, p.expert_qw_stride,                                         \
                         static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,         \
                         p.num_k_groups, p.group_pair_ids, p.group_tok_wts,                        \
                         static_cast<const sycl::half*>(p.x_mid), p.inter,                         \
                         static_cast<sycl::half*>(p.pair_out_half), p.hidden);                     \
                   });                                                                             \
  }                                                                                                \
  inline void XMX_DN_FN(sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,       \
                        const sycl::half* experts_sc, const int32_t* group_slots,                  \
                        const int32_t* group_tok_cnt, const int32_t* group_pair_ids,               \
                        const float* group_tok_wts, sycl::half* pair_out_half, int num_groups,     \
                        int group_stride, int hidden, int inter) {                                 \
    constexpr int kTileN = TRAIT::kTileN, kGroup = TRAIT::kGroup, kWgTiles = 16, kLocal = 16;      \
    const int num_n_tiles = hidden / kTileN;                                                       \
    const int wgs_per_bundle = (num_n_tiles + kWgTiles - 1) / kWgTiles;                            \
    const int m_chunks = (group_stride > 32) ? ((group_stride + 31) / 32) : 1;                     \
    const int k_merge = (group_stride > 16) ? 1 : (group_stride > 8) ? 2 : 4;                      \
    const int num_wgs = num_groups * m_chunks * wgs_per_bundle;                                    \
    const ::xedeek::MoeGroupedDownStage1Params p{                                                  \
        x_mid,                                                                                     \
        experts_qw,                                                                                \
        experts_sc,                                                                                \
        nullptr,                                                                                   \
        nullptr,                                                                                   \
        group_slots,                                                                               \
        group_tok_cnt,                                                                             \
        group_pair_ids,                                                                            \
        group_tok_wts,                                                                             \
        pair_out_half,                                                                             \
        TRAIT::qweight_u32_count(hidden, inter),                                                   \
        TRAIT::scale_f16_count(hidden, inter),                                                     \
        wgs_per_bundle,                                                                            \
        m_chunks,                                                                                  \
        k_merge,                                                                                   \
        num_groups,                                                                                \
        group_stride,                                                                              \
        num_n_tiles,                                                                               \
        inter / kGroup,                                                                            \
        0,                                                                                         \
        hidden,                                                                                    \
        inter,                                                                                     \
    };                                                                                             \
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),        \
                                     sycl::range<1>(kLocal)),                                      \
                   [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                  \
                     moe_down_grouped_xmx_stage1_kernel<TRAIT>(                                    \
                         item, p.wgs_per_group, p.m_chunks, p.group_slots, p.group_tok_cnt,        \
                         p.k_merge, p.num_groups, p.num_n_tiles, p.group_pair_ids, p.group_stride, \
                         p.inter, p.experts_qw, p.expert_qw_stride,                                \
                         static_cast<const sycl::half*>(p.experts_sc), p.expert_sc_stride,         \
                         p.num_k_groups, static_cast<const sycl::half*>(p.x_mid), p.group_tok_wts, \
                         static_cast<sycl::half*>(p.pair_out_half), p.hidden);                     \
                   });                                                                             \
  }

#define XEDEEK_DEFINE_MOE_DOWN_REDUCE_STAGE2(TRAIT, RED_S2_FN)                                    \
  inline sycl::event RED_S2_FN(sycl::queue& q, const sycl::half* pair_out_half,                   \
                               const int32_t* tok_hot_cnt, const int32_t* tok_hot_pair_ids,       \
                               sycl::half* y, int m, int top_k, int hidden,                       \
                               const sycl::half* residual_add) {                                  \
    if ((hidden % 64) == 0) {                                                                     \
      constexpr int kRedVec = 64, kRedWg = 8;                                                     \
      const int num_vec_tiles = hidden / kRedVec;                                                 \
      const int red_wgs = (num_vec_tiles + kRedWg - 1) / kRedWg;                                  \
      return q.parallel_for(                                                                      \
          sycl::nd_range<2>(                                                                      \
              sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kRedWg),      \
              sycl::range<2>(1, kRedWg)),                                                         \
          [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {                                          \
            moe_down_reduce_stage2_residual_kernel<kRedVec, true, true>(                          \
                item, num_vec_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k, pair_out_half, hidden, \
                residual_add, y);                                                                 \
          });                                                                                     \
    }                                                                                             \
    constexpr int kTileN = TRAIT::kTileN, kWgTiles = 16;                                          \
    const int num_n_tiles = hidden / kTileN;                                                      \
    const int red_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;                                  \
    return q.parallel_for(                                                                        \
        sycl::nd_range<2>(                                                                        \
            sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kWgTiles),      \
            sycl::range<2>(1, kWgTiles)),                                                         \
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {                                            \
          moe_down_reduce_stage2_residual_kernel<kTileN, false, false>(                           \
              item, num_n_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k, pair_out_half, hidden,     \
              residual_add, y);                                                                   \
        });                                                                                       \
  }
