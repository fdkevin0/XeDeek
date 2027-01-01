#pragma once

// Shared BN=1..4 dispatch, SLM Split-K reduction helpers, and W4A16_G128
// dense GEMV / shared-GU / verify / prefill ESIMD device bodies.

#include "kernels/esimd_moe_unpack.hpp"

namespace xedeek::kernels::moe_detail {

// ---------------------------------------------------------------------------
// Shared BN=1..4 Dispatch & SLM Split-K Reduction Helpers
// ---------------------------------------------------------------------------

template <typename Fn>
XEDEEK_ESIMD_INLINE void dispatch_bn_1_4(int bn, Fn&& fn) {
  if (bn == 1)
    fn(std::integral_constant<int, 1>{});
  else if (bn == 2)
    fn(std::integral_constant<int, 2>{});
  else if (bn == 3)
    fn(std::integral_constant<int, 3>{});
  else
    fn(std::integral_constant<int, 4>{});
}

template <typename Trait>
XEDEEK_ESIMD_INLINE void dispatch_down_range_bn(int bn, const sycl::half* x_mid, int inter,
                                                int32_t pid0, int32_t pid1, int32_t pid2,
                                                int32_t pid3, const uint32_t* slot_qw,
                                                const sycl::half* slot_sc, size_t tile_w_base,
                                                size_t tile_s_base, int kg_begin, int kg_end,
                                                esimd::simd<float, 64>& sp) {
  dispatch_bn_1_4(bn, [&](auto bn_c) XEDEEK_ESIMD_LAMBDA {
    constexpr int kBn = bn_c.value;
    esimd::simd<float, kBn * 16> spn;
    Trait::template down_range_ntok<kBn>(x_mid, inter, pid0, (kBn > 1) ? pid1 : pid0,
                                         (kBn > 2) ? pid2 : pid0, (kBn > 3) ? pid3 : pid0, slot_qw,
                                         slot_sc, tile_w_base, tile_s_base, kg_begin, kg_end, spn);
    sp.template select<kBn * 16, 1>(0) = spn;
  });
}

template <int MAX_M, int SPLIT_K, typename GetRowFn, typename EmitRowFn>
XEDEEK_ESIMD_INLINE void slm_reduce_rows_splitk(int lid, int local_nt, int s, bool valid_tile,
                                                int active_m, bool post_barrier, GetRowFn&& get_row,
                                                EmitRowFn&& emit_row) {
  constexpr uint32_t kRowBytes = 64u;
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(MAX_M) * kRowBytes;
  if constexpr (SPLIT_K == 1) {
    if (valid_tile) {
#pragma unroll
      for (int r = 0; r < MAX_M; ++r) {
        if (r < active_m) emit_row(r, get_row(r));
      }
    }
  } else {
    if (valid_tile) {
      const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
      for (int r = 0; r < MAX_M; ++r) {
        if (r < active_m) {
          esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes,
                                            get_row(r));
        }
      }
    }
    esimd::barrier();
    if (valid_tile) {
      const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
      for (int r = s; r < active_m; r += SPLIT_K) {
        emit_row(r, slm_reduce_splitk_vec16<SPLIT_K>(nt_base + static_cast<uint32_t>(r) * kRowBytes,
                                                     kThreadSlmBytes));
      }
    }
    if (post_barrier) esimd::barrier();
  }
}

template <int MAX_M, int SPLIT_K, typename GetPairFn, typename EmitPairFn>
XEDEEK_ESIMD_INLINE void slm_reduce_pair_rows_splitk(int lid, int local_nt, int s, bool valid_tile,
                                                     int active_m, bool post_barrier,
                                                     GetPairFn&& get_pair, EmitPairFn&& emit_pair) {
  constexpr uint32_t kRowBytes = 64u;
  constexpr uint32_t kBranchBytes = static_cast<uint32_t>(MAX_M) * kRowBytes;
  constexpr uint32_t kThreadSlmBytes = 2u * kBranchBytes;
  if constexpr (SPLIT_K == 1) {
    if (valid_tile) {
#pragma unroll
      for (int r = 0; r < MAX_M; ++r) {
        if (r < active_m) {
          esimd::simd<float, 16> gv, uv;
          get_pair(r, gv, uv);
          emit_pair(r, gv, uv);
        }
      }
    }
  } else {
    if (valid_tile) {
      const uint32_t my_base = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
      for (int r = 0; r < MAX_M; ++r) {
        if (r < active_m) {
          esimd::simd<float, 16> gv, uv;
          get_pair(r, gv, uv);
          esimd::slm_block_store<float, 16>(my_base + static_cast<uint32_t>(r) * kRowBytes, gv);
          esimd::slm_block_store<float, 16>(
              my_base + kBranchBytes + static_cast<uint32_t>(r) * kRowBytes, uv);
        }
      }
    }
    esimd::barrier();
    if (valid_tile) {
      const uint32_t nt_base = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
      for (int r = s; r < active_m; r += SPLIT_K) {
        const uint32_t r_off = static_cast<uint32_t>(r) * kRowBytes;
        emit_pair(
            r, slm_reduce_splitk_vec16<SPLIT_K>(nt_base + r_off, kThreadSlmBytes),
            slm_reduce_splitk_vec16<SPLIT_K>(nt_base + kBranchBytes + r_off, kThreadSlmBytes));
      }
    }
    if (post_barrier) esimd::barrier();
  }
}

template <int SPLIT_K>
XEDEEK_ESIMD_INLINE void slm_reduce_pair_swiglu_m1(int lid, int local_t, int s, bool do_store,
                                                   esimd::simd<float, 16> gate_acc,
                                                   esimd::simd<float, 16> up_acc, float gate_cap,
                                                   float up_cap, sycl::half* dst) {
  constexpr uint32_t kPairBytes = 2u * 16u * sizeof(float);
  if constexpr (SPLIT_K == 1) {
    if (do_store) {
      esimd::block_store<sycl::half, 16>(dst, eval_swiglu16(gate_acc, up_acc, gate_cap, up_cap));
    }
  } else {
    const uint32_t my_off = static_cast<uint32_t>(lid) * kPairBytes;
    esimd::slm_block_store<float, 16>(my_off, gate_acc);
    esimd::slm_block_store<float, 16>(my_off + 64u, up_acc);
    esimd::barrier();
    if (s == 0 && do_store) {
      const uint32_t base_off = static_cast<uint32_t>(local_t * SPLIT_K) * kPairBytes;
      esimd::simd<float, 16> g_sum = gate_acc;
      esimd::simd<float, 16> u_sum = up_acc;
#pragma unroll
      for (int ks = 1; ks < SPLIT_K; ++ks) {
        const uint32_t off = base_off + static_cast<uint32_t>(ks) * kPairBytes;
        g_sum += esimd::slm_block_load<float, 16>(off);
        u_sum += esimd::slm_block_load<float, 16>(off + 64u);
      }
      esimd::block_store<sycl::half, 16>(dst, eval_swiglu16(g_sum, u_sum, gate_cap, up_cap));
    }
  }
}

// Unified 0..cnt Split-K Grouped GEMV verify skeleton shared across LowBit, FP4, and W4A16G32Asym.
template <int SPLIT_K, bool kIsGateUp, uint32_t kLutBytes = 0u, typename InitLutFn,
          typename AccumSingleGuFn, typename AccumBranchFn, typename EmitGuFn,
          typename EmitSingleFn>
XEDEEK_ESIMD_INLINE void moe_grouped_verify_skeleton(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, const int32_t* group_in_ids, const int32_t* group_pair_ids,
    int group_stride, int num_tiles, int num_k_groups, int k_dim, const sycl::half* x_in,
    InitLutFn&& init_lut, AccumSingleGuFn&& accum_single_gu, AccumBranchFn&& accum_branch,
    EmitGuFn&& emit_gu, EmitSingleFn&& emit_single) {
  static_assert(SPLIT_K > 1 && (16 % SPLIT_K) == 0);
  if constexpr (kIsGateUp) static_assert(SPLIT_K >= 4);
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr uint32_t kThreadBytes = 256u;
  esimd::slm_init<kLutBytes + 16u * kThreadBytes>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int g = wg_id / wgs_per_group;
  const int wg_in_g = wg_id - g * wgs_per_group;
  const int32_t slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  const int lid = static_cast<int>(item.get_local_id(0));
  if constexpr (kLutBytes > 0u) init_lut(lid);

  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_in_g * kWgTiles + local_nt;
  const bool valid_nt = (nt < num_tiles);
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * static_cast<size_t>(group_stride);
  const int32_t* g_pairs =
      group_pair_ids + static_cast<size_t>(g) * static_cast<size_t>(group_stride);
  const uint32_t my_slm = kLutBytes + static_cast<uint32_t>(lid) * kThreadBytes;
  const uint32_t grp_slm = kLutBytes + static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadBytes;

  if (cnt == 1) {
    const sycl::half* x0 = x_in + static_cast<size_t>(g_in[0]) * static_cast<size_t>(k_dim);
    const int32_t pair0 = g_pairs[0];
    if constexpr (kIsGateUp) {
      esimd::simd<float, 16> g_acc = 0.0f, u_acc = 0.0f;
      if (valid_nt && kg_begin < kg_end) {
        accum_single_gu(slot, nt, x0, kg_begin, kg_end, g_acc, u_acc);
      }
      if (valid_nt) {
        esimd::slm_block_store<float, 16>(my_slm, g_acc);
        esimd::slm_block_store<float, 16>(my_slm + 64u, u_acc);
      }
      esimd::barrier();
      if (valid_nt && s == 0) {
        const auto g_sum = slm_reduce_splitk_vec16<SPLIT_K>(grp_slm, kThreadBytes);
        const auto u_sum = slm_reduce_splitk_vec16<SPLIT_K>(grp_slm + 64u, kThreadBytes);
        emit_gu(slot, nt, pair0, g_sum, u_sum);
      }
    } else {
      esimd::simd<float, 16> acc[1] = {0.0f};
      const sycl::half* xp[1] = {x0};
      if (valid_nt && kg_begin < kg_end) {
        accum_branch(std::integral_constant<int, 1>{}, slot, nt, 0, xp, kg_begin, kg_end, acc);
      }
      if (valid_nt) esimd::slm_block_store<float, 16>(my_slm, acc[0]);
      esimd::barrier();
      if (valid_nt && s == 0) {
        const auto sum = slm_reduce_splitk_vec16<SPLIT_K>(grp_slm, kThreadBytes);
        emit_single(slot, nt, g, 0, pair0, sum);
      }
    }
    return;
  }

  for (int tok_base = 0; tok_base < cnt; tok_base += 4) {
    const int valid_m = ((cnt - tok_base) < 4) ? (cnt - tok_base) : 4;
    const sycl::half* r0 = x_in + static_cast<size_t>(g_in[tok_base]) * static_cast<size_t>(k_dim);
    const sycl::half* r1 =
        (valid_m > 1)
            ? (x_in + static_cast<size_t>(g_in[tok_base + 1]) * static_cast<size_t>(k_dim))
            : r0;
    const sycl::half* r2 =
        (valid_m > 2)
            ? (x_in + static_cast<size_t>(g_in[tok_base + 2]) * static_cast<size_t>(k_dim))
            : r0;
    const sycl::half* r3 =
        (valid_m > 3)
            ? (x_in + static_cast<size_t>(g_in[tok_base + 3]) * static_cast<size_t>(k_dim))
            : r0;

    auto run_branch = [&](int branch) XEDEEK_ESIMD_LAMBDA {
      if (valid_m == 1) {
        esimd::simd<float, 16> acc[1] = {0.0f};
        const sycl::half* xp[1] = {r0};
        if (valid_nt && kg_begin < kg_end) {
          accum_branch(std::integral_constant<int, 1>{}, slot, nt, branch, xp, kg_begin, kg_end,
                       acc);
        }
        if (valid_nt) esimd::slm_block_store<float, 16>(my_slm, acc[0]);
      } else if (valid_m <= 2) {
        esimd::simd<float, 16> acc[2] = {0.0f, 0.0f};
        const sycl::half* xp[2] = {r0, r1};
        if (valid_nt && kg_begin < kg_end) {
          accum_branch(std::integral_constant<int, 2>{}, slot, nt, branch, xp, kg_begin, kg_end,
                       acc);
        }
        if (valid_nt) {
          esimd::slm_block_store<float, 16>(my_slm, acc[0]);
          esimd::slm_block_store<float, 16>(my_slm + 64u, acc[1]);
        }
      } else {
        esimd::simd<float, 16> acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const sycl::half* xp[4] = {r0, r1, r2, r3};
        if (valid_nt && kg_begin < kg_end) {
          accum_branch(std::integral_constant<int, 4>{}, slot, nt, branch, xp, kg_begin, kg_end,
                       acc);
        }
        if (valid_nt) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            if (r < valid_m) {
              esimd::slm_block_store<float, 16>(my_slm + static_cast<uint32_t>(r) * 64u, acc[r]);
            }
          }
        }
      }
    };

    if constexpr (kIsGateUp) {
      run_branch(0);
      esimd::barrier();
      esimd::simd<float, 16> g_sum = 0.0f;
      if (valid_nt && s < valid_m) {
        g_sum = slm_reduce_splitk_vec16<SPLIT_K>(grp_slm + static_cast<uint32_t>(s) * 64u,
                                                 kThreadBytes);
      }
      esimd::barrier();
      run_branch(1);
      esimd::barrier();
      if (valid_nt && s < valid_m) {
        const auto u_sum = slm_reduce_splitk_vec16<SPLIT_K>(
            grp_slm + static_cast<uint32_t>(s) * 64u, kThreadBytes);
        emit_gu(slot, nt, g_pairs[tok_base + s], g_sum, u_sum);
      }
    } else {
      run_branch(0);
      esimd::barrier();
      if (valid_nt) {
        for (int r = s; r < valid_m; r += SPLIT_K) {
          const auto sum = slm_reduce_splitk_vec16<SPLIT_K>(
              grp_slm + static_cast<uint32_t>(r) * 64u, kThreadBytes);
          emit_single(slot, nt, g, tok_base + r, g_pairs[tok_base + r], sum);
        }
      }
    }
    if (tok_base + 4 < cnt) esimd::barrier();
  }
}

// ---------------------------------------------------------------------------
// Unified W4A16_G128 Dense GEMV / Verify / Prefill Device Bodies
// ---------------------------------------------------------------------------

// Keep the same even/odd reduction as single-row GEMV while sharing each weight load.
template <int M_TILE, typename SProps>
XEDEEK_ESIMD_INLINE void w4a16_mtile_accumulate(const sycl::half* x, size_t k_stride, size_t kg_off,
                                                const uint32_t* w_ptr, const sycl::half* s_ptr,
                                                SProps s_props,
                                                esimd::simd<float, 16> (&out)[M_TILE],
                                                int active_m = M_TILE) {
  esimd::simd<float, 16> even[M_TILE], odd[M_TILE];
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) even[r] = odd[r] = 0.0f;
  for (int chunk = 0; chunk < 4; ++chunk) {
    esimd::simd<uint32_t, 64> w64 =
        esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
    const size_t k_off = kg_off + chunk * 32;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      const int rc = (r < active_m) ? r : 0;
      esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(
          x + static_cast<size_t>(rc) * k_stride + k_off, kActProps);
      w4a16_accum_w64_1tok(w64, xf, even[r], odd[r]);
    }
  }
  const esimd::simd<float, 16> sf = esimd::block_load<sycl::half, 16>(s_ptr, s_props);
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    // Keep the single-row FMA even when the caller packs the result into two halves.
    out[r] = sycl::ext::intel::experimental::esimd::fma(even[r] + odd[r], sf, out[r]);
  }
}

// Store one branch at a time so gate and up partial sums never compete for registers.
template <int M_TILE, int SPLIT_K, typename SProps>
XEDEEK_ESIMD_INLINE void w4a16_shared_gu_rows(int lid, int local_nt, int s, int nt,
                                              int num_k_groups, int num_tiles, const uint32_t* qw,
                                              const sycl::half* x, int hidden, const sycl::half* sc,
                                              sycl::half* mid, int inter, SProps props,
                                              int active_m = M_TILE) {
  static_assert(M_TILE <= SPLIT_K);
  auto run_mtile = [&](auto run_m_c) XEDEEK_ESIMD_LAMBDA {
    constexpr int kRunM = run_m_c.value;
    constexpr uint32_t kRowBytes = 16u * sizeof(float);
    constexpr uint32_t kBranchBytes = kRunM * kRowBytes;
    constexpr uint32_t kThreadBytes = 2u * kBranchBytes;
    if (nt < num_tiles) {
      const int begin = (s * num_k_groups) / SPLIT_K;
      const int end = ((s + 1) * num_k_groups) / SPLIT_K;
#pragma nounroll
      for (int branch = 0; branch < 2; ++branch) {
        const size_t base = static_cast<size_t>(2 * nt + branch) * num_k_groups;
        esimd::simd<float, 16> acc[kRunM];
#pragma unroll
        for (int r = 0; r < kRunM; ++r) acc[r] = 0.0f;
        for (int kg = begin; kg < end; ++kg) {
          w4a16_mtile_accumulate<kRunM>(x, hidden, static_cast<size_t>(kg) * 128u,
                                        qw + (base + kg) * 256u, sc + (base + kg) * 16u, props, acc,
                                        active_m);
        }
        const uint32_t off = lid * kThreadBytes + branch * kBranchBytes;
#pragma unroll
        for (int r = 0; r < kRunM; ++r)
          esimd::slm_block_store<float, 16>(off + r * kRowBytes, acc[r]);
      }
    }
    esimd::barrier();
    if (s < active_m && nt < num_tiles) {
      const uint32_t off = local_nt * SPLIT_K * kThreadBytes + s * kRowBytes;
      const auto gate = slm_reduce_splitk_vec16<SPLIT_K>(off, kThreadBytes);
      const auto up = slm_reduce_splitk_vec16<SPLIT_K>(off + kBranchBytes, kThreadBytes);
      esimd::block_store<sycl::half, 16>(mid + static_cast<size_t>(s) * inter + nt * 16,
                                         eval_swiglu16(gate, up, 0.0f, 0.0f));
    }
  };
  if constexpr (M_TILE == 4) {
    if (active_m <= 2) {
      run_mtile(std::integral_constant<int, 2>{});
      return;
    }
  }
  run_mtile(std::integral_constant<int, M_TILE>{});
}

template <int SPLIT_K, typename EpilogueFn>
XEDEEK_ESIMD_INLINE void w4a16_gemv_m1_kernel(sycl::nd_item<1> item, int num_k_groups,
                                              int num_n_tiles, const sycl::half* x,
                                              const uint32_t* qweight, const sycl::half* scales,
                                              EpilogueFn&& epilogue) {
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  if constexpr (SPLIT_K > 1) esimd::slm_init<static_cast<uint32_t>(kLocal) * 64u>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  esimd::simd<float, 16> total_acc = 0.0f;
  if (nt < num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * 16u;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      total_acc += W4A16MoeTrait::kgroup_dot16(
          x + static_cast<size_t>(kg) * 128u,
          qweight + tile_w_base + static_cast<size_t>(kg) * 256u,
          scales + tile_s_base + static_cast<size_t>(kg) * 16u, kWeightProps, kScaleProps);
    }
  }

  if constexpr (SPLIT_K == 1) {
    if (nt < num_n_tiles) epilogue(nt, total_acc);
  } else {
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid) * 64u, total_acc);
    esimd::barrier();
    if (s == 0 && nt < num_n_tiles) {
      const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * 64u;
      esimd::simd<float, 16> sum = total_acc;
#pragma unroll
      for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
        sum += esimd::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(k_s) * 64u);
      }
      epilogue(nt, sum);
    }
  }
}

template <int M_TILE, int SPLIT_K>
XEDEEK_ESIMD_INLINE void w4a16_mtile_hc_inject_kernel(sycl::nd_item<1> item, int num_k_groups,
                                                      int num_n_tiles, int k,
                                                      const uint32_t* qweight, const sycl::half* x,
                                                      const sycl::half* scales, sycl::half* x_hc,
                                                      const float* hc_post, int hc_post_stride,
                                                      int n, int active_m = M_TILE) {
  constexpr int kWgTiles = (SPLIT_K <= 16) ? (16 / SPLIT_K) : 1;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kRowBytes = 64u;
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(M_TILE) * kRowBytes;
  if constexpr (SPLIT_K > 1) esimd::slm_init<static_cast<uint32_t>(kLocal) * kThreadSlmBytes>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / SPLIT_K;
  const int s = lid % SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  const int kg_begin = (s * num_k_groups) / SPLIT_K;
  const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;

  esimd::simd<float, 16> acc[M_TILE];
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;

  if (nt < num_n_tiles && kg_begin < kg_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_groups * 256u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_groups * 16u;
    const size_t k_sz = static_cast<size_t>(k);
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;
      w4a16_mtile_accumulate<M_TILE>(x, k_sz, static_cast<size_t>(kg) * 128u, w_ptr,
                                     scales + tile_s_base + static_cast<size_t>(kg) * 16u,
                                     kScaleProps, acc, active_m);
    }
  }

  slm_reduce_rows_splitk<M_TILE, SPLIT_K>(
      lid, local_nt, s, nt < num_n_tiles, active_m, false,
      [&](int r) XEDEEK_ESIMD_LAMBDA { return acc[r]; },
      [&](int r, esimd::simd<float, 16> sum)
          XEDEEK_ESIMD_LAMBDA { hc4_inject_tile16(x_hc, hc_post, r, hc_post_stride, n, nt, sum); });
}

// Shared 64x64 SLM-tiled XMX DPAS fused Gate+Up+SwiGLU prefill kernel body
// parameterized by a k-group loader/unpacker policy (`W4A16_G128` or `W4A16_G32_ASYM`).
template <bool kUseStoreProps = false, typename StageBFn>
XEDEEK_ESIMD_INLINE void fused_gate_up_silu_prefill_slm_body(
    sycl::nd_item<1> item, const ::xedeek::FusedGateUpSiluPrefillSlmParams& p, int chunks_per_kg,
    int k_group_size, StageBFn&& stage_b_and_a) {
  constexpr int kTileN = 16, kBM = 64, kBNInter = 4, kGM = 8;
  constexpr uint32_t kASlmBytes = kBM * 32u * sizeof(sycl::half);
  constexpr uint32_t kBSlmBytes = 8u * 16u * 32u * sizeof(sycl::half);
  esimd::slm_init<kASlmBytes + kBSlmBytes>();

  const int group_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  int wg_m = 0, wg_n = 0;
  gm_strip_swizzle(group_id, p.num_m_wgs, p.num_n_wgs, kGM, wg_m, wg_n);

  const int tm = lid >> 2, tn = lid & 3;
  const int u_wt = lid >> 1, u_ks = lid & 1;
  const int m_wg_base = wg_m * kBM;
  const int nt_wg_base = wg_n * kBNInter;
  const int my_nt = nt_wg_base + tn;
  const int unpack_wt = 2 * nt_wg_base + u_wt;
  const int safe_u_wt = (unpack_wt < 2 * p.num_tiles) ? unpack_wt : (2 * p.num_tiles - 1);
  size_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  clamp_4_row_offsets(m_wg_base + lid * 4, p.m, static_cast<size_t>(p.hidden), r0, r1, r2, r3);

  esimd::simd<float, 64> g0_0 = 0.0f, g0_1 = 0.0f, g1_0 = 0.0f, g1_1 = 0.0f;
  esimd::simd<float, 64> u0_0 = 0.0f, u0_1 = 0.0f, u1_0 = 0.0f, u1_1 = 0.0f;

  const uint32_t u_b0_off = kASlmBytes + static_cast<uint32_t>(((u_wt * 2 + u_ks) * 2 + 0) * 256);
  const uint32_t u_b1_off = u_b0_off + 256u;
  const uint32_t a_slm_rel = static_cast<uint32_t>(lid) * 128u;
  const auto* x_p = static_cast<const sycl::half*>(p.x);

  auto dpas_64x64_step = [&]() XEDEEK_ESIMD_LAMBDA {
    esimd::barrier();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t a_base = static_cast<uint32_t>(ks * 64 + tm * 16) * 32u;
      const auto A0 = esimd::slm_block_load<sycl::half, 128>(a_base);
      const auto A1 = esimd::slm_block_load<sycl::half, 128>(a_base + 256u);
      const uint32_t bg_base = kASlmBytes + static_cast<uint32_t>(((2 * tn) * 2 + ks) * 512);
      auto B0 = esimd::slm_block_load<sycl::half, 128>(bg_base);
      auto B1 = esimd::slm_block_load<sycl::half, 128>(bg_base + 256u);
      g0_0 = xmx::dpas<8, 8, float>(g0_0, B0, A0);
      g0_1 = xmx::dpas<8, 8, float>(g0_1, B1, A0);
      g1_0 = xmx::dpas<8, 8, float>(g1_0, B0, A1);
      g1_1 = xmx::dpas<8, 8, float>(g1_1, B1, A1);
      const uint32_t bu_base = kASlmBytes + static_cast<uint32_t>(((2 * tn + 1) * 2 + ks) * 512);
      B0 = esimd::slm_block_load<sycl::half, 128>(bu_base);
      B1 = esimd::slm_block_load<sycl::half, 128>(bu_base + 256u);
      u0_0 = xmx::dpas<8, 8, float>(u0_0, B0, A0);
      u0_1 = xmx::dpas<8, 8, float>(u0_1, B1, A0);
      u1_0 = xmx::dpas<8, 8, float>(u1_0, B0, A1);
      u1_1 = xmx::dpas<8, 8, float>(u1_1, B1, A1);
    }
    esimd::barrier();
  };

#pragma nounroll
  for (int kg = 0; kg < p.num_k_groups; ++kg) {
    stage_b_and_a(safe_u_wt, u_ks, kg, chunks_per_kg, k_group_size, x_p, r0, r1, r2, r3, a_slm_rel,
                  u_b0_off, u_b1_off, dpas_64x64_step);
  }

  if (my_nt < p.num_tiles) {
    const int row_base = m_wg_base + tm * 16;
    auto* out_p = static_cast<sycl::half*>(p.out_mid);
    auto store_silu_block = [&](int off_r, esimd::simd<float, 64>& ga0, esimd::simd<float, 64>& ga1,
                                esimd::simd<float, 64>& ua0,
                                esimd::simd<float, 64>& ua1) SYCL_ESIMD_FUNCTION {
      const int rr0 = row_base + off_r;
      if (rr0 >= p.m) return;
      const int valid = ((p.m - rr0) < 8) ? (p.m - rr0) : 8;
      for (int r = 0; r < valid; ++r) {
        const auto act =
            eval_swiglu16(join_dpas_row16(ga0, ga1, r), join_dpas_row16(ua0, ua1, r), 0.0f, 0.0f);
        sycl::half* dst = out_p + static_cast<size_t>(rr0 + r) * static_cast<size_t>(p.inter) +
                          static_cast<size_t>(my_nt) * kTileN;
        if constexpr (kUseStoreProps) {
          esimd::block_store<sycl::half, 16>(dst, act, kStoreProps);
        } else {
          esimd::block_store<sycl::half, 16>(dst, act);
        }
      }
    };
    store_silu_block(0, g0_0, g0_1, u0_0, u0_1);
    store_silu_block(8, g1_0, g1_1, u1_0, u1_1);
  }
}

template <bool CLAMP_ROWS>
XEDEEK_ESIMD_INLINE void w4a16_dpas8_tile_kloop(const sycl::half* x, const uint32_t* qweight,
                                                const sycl::half* scales, size_t tile_w_base,
                                                size_t tile_s_base, int m0, int m, int valid_rows,
                                                int k, int num_k_groups,
                                                esimd::simd<float, 64>& acc0,
                                                esimd::simd<float, 64>& acc1) {
  const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
  for (int kg = 0; kg < num_k_groups; ++kg) {
    esimd::simd<float, 64> grp0 = 0.0f, grp1 = 0.0f;
    const uint32_t* w_ptr = qweight + tile_w_base + static_cast<size_t>(kg) * 256u;
    for (int kstep = 0; kstep < 8; ++kstep) {
      esimd::simd<sycl::half, 128> A = sycl::half(0.0f);
      const size_t k_off = static_cast<size_t>(kg) * 128u + kstep * 16;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if constexpr (CLAMP_ROWS) {
          const int rc = (m0 + r < m) ? (m0 + r) : (m - 1);
          A.select<16, 1>(r * 16) =
              esimd::block_load<sycl::half, 16>(x + static_cast<size_t>(rc) * k + k_off, kActProps);
        } else if (r < valid_rows) {
          A.select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
              x + static_cast<size_t>(m0 + r) * k + k_off, kActProps);
        }
      }
      dpas_w32_tile<8>(esimd::block_load<uint32_t, 32>(w_ptr + kstep * 32, kWeightProps), kBias, A,
                       grp0, grp1);
    }
    esimd::simd<sycl::half, 16> sh = esimd::block_load<sycl::half, 16>(
        scales + tile_s_base + static_cast<size_t>(kg) * 16u, kWeightProps);
    dpas_scale_accum<8>(acc0, acc1, grp0, grp1, sh);
  }
}

}  // namespace xedeek::kernels::moe_detail
