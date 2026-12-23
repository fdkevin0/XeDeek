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

template <int SPLIT_K, bool SOFTCAP>
XEDEEK_ESIMD_INLINE void slm_reduce_pair_swiglu_m1(int lid, int local_t, int s, bool do_store,
                                                   esimd::simd<float, 16> gate_acc,
                                                   esimd::simd<float, 16> up_acc, float gate_cap,
                                                   float up_cap, sycl::half* dst) {
  constexpr uint32_t kPairBytes = 2u * 16u * sizeof(float);
  if constexpr (SPLIT_K == 1) {
    if (do_store) {
      esimd::block_store<sycl::half, 16>(
          dst, eval_swiglu16<SOFTCAP>(gate_acc, up_acc, gate_cap, up_cap));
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
      esimd::block_store<sycl::half, 16>(dst,
                                         eval_swiglu16<SOFTCAP>(g_sum, u_sum, gate_cap, up_cap));
    }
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
                                                esimd::simd<float, 16> (&out)[M_TILE]) {
  esimd::simd<float, 16> even[M_TILE], odd[M_TILE];
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) even[r] = odd[r] = 0.0f;
  for (int chunk = 0; chunk < 4; ++chunk) {
    esimd::simd<uint32_t, 64> w64 =
        esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, kWeightProps);
    const size_t k_off = kg_off + chunk * 32;
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
      esimd::simd<float, 32> xf = esimd::block_load<sycl::half, 32>(
          x + static_cast<size_t>(r) * k_stride + k_off, kActProps);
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
                                              sycl::half* mid, int inter, SProps props) {
  static_assert(M_TILE <= SPLIT_K);
  constexpr uint32_t kRowBytes = 16u * sizeof(float);
  constexpr uint32_t kBranchBytes = M_TILE * kRowBytes;
  constexpr uint32_t kThreadBytes = 2u * kBranchBytes;
  if (nt < num_tiles) {
    const int begin = (s * num_k_groups) / SPLIT_K;
    const int end = ((s + 1) * num_k_groups) / SPLIT_K;
#pragma nounroll
    for (int branch = 0; branch < 2; ++branch) {
      const size_t base = static_cast<size_t>(2 * nt + branch) * num_k_groups;
      esimd::simd<float, 16> acc[M_TILE];
#pragma unroll
      for (int r = 0; r < M_TILE; ++r) acc[r] = 0.0f;
      for (int kg = begin; kg < end; ++kg) {
        w4a16_mtile_accumulate<M_TILE>(x, hidden, static_cast<size_t>(kg) * 128u,
                                       qw + (base + kg) * 256u, sc + (base + kg) * 16u, props, acc);
      }
      const uint32_t off = lid * kThreadBytes + branch * kBranchBytes;
#pragma unroll
      for (int r = 0; r < M_TILE; ++r)
        esimd::slm_block_store<float, 16>(off + r * kRowBytes, acc[r]);
    }
  }
  esimd::barrier();
  if (s < M_TILE && nt < num_tiles) {
    const uint32_t off = local_nt * SPLIT_K * kThreadBytes + s * kRowBytes;
    const auto gate = slm_reduce_splitk_vec16<SPLIT_K>(off, kThreadBytes);
    const auto up = slm_reduce_splitk_vec16<SPLIT_K>(off + kBranchBytes, kThreadBytes);
    esimd::block_store<sycl::half, 16>(mid + static_cast<size_t>(s) * inter + nt * 16,
                                       eval_swiglu16<false>(gate, up, 0.0f, 0.0f));
  }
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
                                                      int n) {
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
                                     kScaleProps, acc);
    }
  }

  slm_reduce_rows_splitk<M_TILE, SPLIT_K>(
      lid, local_nt, s, nt < num_n_tiles, M_TILE, false,
      [&](int r) XEDEEK_ESIMD_LAMBDA { return acc[r]; },
      [&](int r, esimd::simd<float, 16> sum)
          XEDEEK_ESIMD_LAMBDA { hc4_inject_tile16(x_hc, hc_post, r, hc_post_stride, n, nt, sum); });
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
