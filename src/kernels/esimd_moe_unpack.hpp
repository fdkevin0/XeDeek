#pragma once

// Shared ESIMD MoE/GEMV device primitives, W4A16_G128 & W3A16_G64 unpackers,
// and constexpr quantization traits.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"
#include "kernels/esimd_quant_primitives.hpp"

#ifndef XEDEEK_ESIMD_INLINE
#define XEDEEK_ESIMD_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline
#endif
#ifndef XEDEEK_ESIMD_LAMBDA
#define XEDEEK_ESIMD_LAMBDA SYCL_ESIMD_FUNCTION __attribute__((always_inline))
#endif

namespace xedeek::kernels::moe_detail {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

struct EmptyPlanarSplit {};

// ---------------------------------------------------------------------------
// Shared device activation / epilogue / addressing / SLM / DPAS primitives
// ---------------------------------------------------------------------------

// Tagged slots index an immutable array of per-plane USM addresses.
template <typename T>
XEDEEK_ESIMD_INLINE const T* expert_plane(const T* bank, int32_t slot, size_t stride) {
  constexpr int32_t kIndirect = 0x4000;
  if (slot >= kIndirect) {
    return reinterpret_cast<const T*>(reinterpret_cast<const uint64_t*>(bank)[slot - kIndirect]);
  }
  return bank + static_cast<size_t>(slot) * stride;
}

XEDEEK_ESIMD_INLINE esimd::simd<float, 16> esimd_softcap16(esimd::simd<float, 16> v, float cap) {
  const esimd::simd<float, 16> z = v * (1.0f / cap);
  const esimd::simd<float, 16> e = esimd::exp(-2.0f * esimd::abs(z));
  esimd::simd<float, 16> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, z < 0.0f);
  return t * cap;
}

// Inkling bounds the two linear factors only. The sigmoid always sees the original gate.
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> inkling_swiglu16(esimd::simd<float, 16> g_raw,
                                                            esimd::simd<float, 16> u,
                                                            float gate_cap, float up_cap) {
  esimd::simd<float, 16> g = g_raw;
  if (gate_cap > 0.0f) g = esimd_softcap16(g_raw, gate_cap);
  if (up_cap > 0.0f) u = esimd_softcap16(u, up_cap);
  const auto g_clamped = esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
  return (g / (1.0f + esimd::exp(-g_clamped))) * u;
}

XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_swiglu16(esimd::simd<float, 16> g_sum,
                                                              esimd::simd<float, 16> u_sum,
                                                              float gate_cap, float up_cap) {
  if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
  if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
  return esimd::simd<sycl::half, 16>((g_sum / (1.0f + esimd::exp(-g_sum))) * u_sum);
}

// Exact (clamped) squared-ReLU: relu(x)^2 when clamp_scale <= 0, else relu(c*tanh(x/c))^2.
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> clamped_relu2_16(esimd::simd<float, 16> x,
                                                            float clamp_scale) {
  esimd::simd<float, 16> y = esimd::max(x, 0.0f);
  if (clamp_scale > 0.0f) {
    const esimd::simd<float, 16> e = esimd::exp((-2.0f / clamp_scale) * y);
    y = clamp_scale * ((1.0f - e) / (1.0f + e));
  }
  return y * y;
}

XEDEEK_ESIMD_INLINE sycl::half* planar_split3_dst_ptr(const PlanarSplit3& split, int row, int nt) {
  const int col = nt * W4A16G128Spec::kTileN;
  if (col < split.n0) {
    return static_cast<sycl::half*>(split.y0) +
           static_cast<size_t>(row) * static_cast<size_t>(split.n0) + col;
  }
  if (col < split.n0 + split.n1) {
    return static_cast<sycl::half*>(split.y1) +
           static_cast<size_t>(row) * static_cast<size_t>(split.n1) + (col - split.n0);
  }
  return static_cast<sycl::half*>(split.y2) +
         static_cast<size_t>(row) * static_cast<size_t>(split.n2) + (col - split.n0 - split.n1);
}

template <int VEC_W>
XEDEEK_ESIMD_INLINE void hc4_dual_inject_vec(sycl::half* base, size_t h_stride,
                                             const esimd::simd<float, 4>& mp,
                                             const esimd::simd<float, VEC_W>& moe_sum, bool has_sh,
                                             const esimd::simd<float, 4>& sp,
                                             const esimd::simd<float, VEC_W>& sh_v) {
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    sycl::half* p = base + static_cast<size_t>(st) * h_stride;
    esimd::simd<float, VEC_W> xs = esimd::block_load<sycl::half, VEC_W>(p, kActProps);
    xs += static_cast<float>(mp[st]) * moe_sum;
    if (has_sh) xs += static_cast<float>(sp[st]) * sh_v;
    esimd::block_store<sycl::half, VEC_W>(p, esimd::simd<sycl::half, VEC_W>(xs), kStoreProps);
  }
}

XEDEEK_ESIMD_INLINE void hc4_inject_tile16(sycl::half* x_hc, const float* hc_post, int row,
                                           int hc_post_stride, int n, int nt,
                                           esimd::simd<float, 16> sum) {
  const esimd::simd<float, 4> hp = esimd::block_load<float, 4>(
      hc_post + static_cast<size_t>(row) * static_cast<size_t>(hc_post_stride), kMetaProps);
  const size_t h_stride = static_cast<size_t>(n);
  hc4_dual_inject_vec<16>(
      x_hc + static_cast<size_t>(row) * 4u * h_stride + static_cast<size_t>(nt) * 16u, h_stride, hp,
      sum, false, esimd::simd<float, 4>(0.0f), esimd::simd<float, 16>(0.0f));
}

template <bool STREAM_STORE = false>
XEDEEK_ESIMD_INLINE void emit_linear_tile16_runtime(const PlanarSplit3& split,
                                                    const sycl::half* res_arg, int row, int nt,
                                                    esimd::simd<float, 16> sum) {
  sycl::half* dst = nullptr;
  if (split.n1 == 0 && split.n2 == 0) {
    const size_t out_off = static_cast<size_t>(row) * static_cast<size_t>(split.n0) + nt * 16;
    if (res_arg != nullptr) {
      sum +=
          esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
    }
    dst = static_cast<sycl::half*>(split.y0) + out_off;
  } else {
    dst = planar_split3_dst_ptr(split, row, nt);
  }
  const esimd::simd<sycl::half, 16> out_h = sum;
  if constexpr (STREAM_STORE) {
    esimd::block_store<sycl::half, 16>(dst, out_h, kStoreStreamingProps);
  } else {
    esimd::block_store<sycl::half, 16>(dst, out_h);
  }
}

template <bool SPLIT_OUT, bool STREAM_STORE = false, typename OutArg, typename ResArg>
XEDEEK_ESIMD_INLINE void emit_linear_tile16(const OutArg& out_arg, const ResArg& res_arg, int row,
                                            int n, int nt, esimd::simd<float, 16> sum) {
  sycl::half* dst = nullptr;
  if constexpr (SPLIT_OUT) {
    (void)res_arg;
    (void)n;
    dst = planar_split3_dst_ptr(out_arg, row, nt);
  } else {
    const size_t out_off = static_cast<size_t>(row) * n + nt * 16;
    if (res_arg != nullptr) {
      sum +=
          esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(res_arg + out_off, kActProps));
    }
    dst = out_arg + out_off;
  }
  const esimd::simd<sycl::half, 16> out_h = sum;
  if constexpr (STREAM_STORE) {
    esimd::block_store<sycl::half, 16>(dst, out_h, kStoreStreamingProps);
  } else {
    esimd::block_store<sycl::half, 16>(dst, out_h);
  }
}

XEDEEK_ESIMD_INLINE void gm_strip_swizzle(int group_id, int num_m_wgs, int num_n_wgs, int kGM,
                                          int& wg_m, int& wg_n) {
  const int strip_wgs = kGM * num_n_wgs;
  const int strip_idx = group_id / strip_wgs;
  const int m_strip_base = strip_idx * kGM;
  const int rem_m = num_m_wgs - m_strip_base;
  const int gm_eff = (rem_m < kGM) ? rem_m : kGM;
  const int in_strip = group_id - strip_idx * strip_wgs;
  wg_n = in_strip / gm_eff;
  wg_m = m_strip_base + (in_strip - wg_n * gm_eff);
}

XEDEEK_ESIMD_INLINE void clamp_4_row_offsets(int row0, int m, size_t stride, size_t& r0, size_t& r1,
                                             size_t& r2, size_t& r3) {
  r0 = static_cast<size_t>((row0 + 0 < m) ? (row0 + 0) : (m - 1)) * stride;
  r1 = static_cast<size_t>((row0 + 1 < m) ? (row0 + 1) : (m - 1)) * stride;
  r2 = static_cast<size_t>((row0 + 2 < m) ? (row0 + 2) : (m - 1)) * stride;
  r3 = static_cast<size_t>((row0 + 3 < m) ? (row0 + 3) : (m - 1)) * stride;
}

XEDEEK_ESIMD_INLINE void load_4_rows_32(const sycl::half* x, size_t r0, size_t r1, size_t r2,
                                        size_t r3, size_t k_off, esimd::simd<sycl::half, 32>& xr0,
                                        esimd::simd<sycl::half, 32>& xr1,
                                        esimd::simd<sycl::half, 32>& xr2,
                                        esimd::simd<sycl::half, 32>& xr3) {
  xr0 = esimd::block_load<sycl::half, 32>(x + r0 + k_off, kActProps);
  xr1 = esimd::block_load<sycl::half, 32>(x + r1 + k_off, kActProps);
  xr2 = esimd::block_load<sycl::half, 32>(x + r2 + k_off, kActProps);
  xr3 = esimd::block_load<sycl::half, 32>(x + r3 + k_off, kActProps);
}

template <int N>
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> join_dpas_row16(esimd::simd<float, N>& a0,
                                                           esimd::simd<float, N>& a1, int r) {
  esimd::simd<float, 16> out;
  out.select<8, 1>(0) = a0.template select<8, 1>(r * 8);
  out.select<8, 1>(8) = a1.template select<8, 1>(r * 8);
  return out;
}

template <typename EmitRowFn>
XEDEEK_ESIMD_INLINE void emit_dpas8_rows(esimd::simd<float, 64>& c0, esimd::simd<float, 64>& c1,
                                         int m, int m_base, EmitRowFn&& emit_row) {
  const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
  for (int r = 0; r < valid_m; ++r) {
    emit_row(m_base + r, join_dpas_row16(c0, c1, r));
  }
}

template <int MB, int SPLIT_K, typename EmitRowFn>
XEDEEK_ESIMD_INLINE void slm_reduce_dpas_rows(int lid, int local_nt, int s, bool valid_nt,
                                              int active_m, esimd::simd<float, MB * 8>& c0,
                                              esimd::simd<float, MB * 8>& c1,
                                              EmitRowFn&& emit_row) {
  slm_reduce_rows_splitk<MB, SPLIT_K>(
      lid, local_nt, s, valid_nt, active_m, false,
      [&](int r) XEDEEK_ESIMD_LAMBDA { return join_dpas_row16(c0, c1, r); },
      [&](int r, esimd::simd<float, 16> sum) XEDEEK_ESIMD_LAMBDA { emit_row(r, sum); });
}

XEDEEK_ESIMD_INLINE void pack_4x32_to_slm_ks01(uint32_t off_ks0, uint32_t off_ks1,
                                               esimd::simd<sycl::half, 32>& xr0,
                                               esimd::simd<sycl::half, 32>& xr1,
                                               esimd::simd<sycl::half, 32>& xr2,
                                               esimd::simd<sycl::half, 32>& xr3) {
  esimd::simd<sycl::half, 64> a_ks0, a_ks1;
  a_ks0.select<16, 1>(0) = xr0.select<16, 1>(0);
  a_ks0.select<16, 1>(16) = xr1.select<16, 1>(0);
  a_ks0.select<16, 1>(32) = xr2.select<16, 1>(0);
  a_ks0.select<16, 1>(48) = xr3.select<16, 1>(0);
  a_ks1.select<16, 1>(0) = xr0.select<16, 1>(16);
  a_ks1.select<16, 1>(16) = xr1.select<16, 1>(16);
  a_ks1.select<16, 1>(32) = xr2.select<16, 1>(16);
  a_ks1.select<16, 1>(48) = xr3.select<16, 1>(16);
  esimd::slm_block_store<sycl::half, 64>(off_ks0, a_ks0);
  esimd::slm_block_store<sycl::half, 64>(off_ks1, a_ks1);
}

template <int BN, int W>
XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, BN * W> load_ntok_half(const sycl::half* p0,
                                                                   const sycl::half* p1,
                                                                   const sycl::half* p2,
                                                                   const sycl::half* p3,
                                                                   size_t off) {
  esimd::simd<sycl::half, BN * W> xh;
  xh.template select<W, 1>(0) = esimd::block_load<sycl::half, W>(p0 + off, kActProps);
  if constexpr (BN > 1)
    xh.template select<W, 1>(W) = esimd::block_load<sycl::half, W>(p1 + off, kActProps);
  if constexpr (BN > 2)
    xh.template select<W, 1>(2 * W) = esimd::block_load<sycl::half, W>(p2 + off, kActProps);
  if constexpr (BN > 3)
    xh.template select<W, 1>(3 * W) = esimd::block_load<sycl::half, W>(p3 + off, kActProps);
  return xh;
}

template <int BN>
XEDEEK_ESIMD_INLINE void scale_accum_ntok(esimd::simd<float, BN * 16>& out,
                                          esimd::simd<float, BN * 16>& ga,
                                          esimd::simd<float, BN * 16>& gb,
                                          const esimd::simd<float, 16>& scale) {
#pragma unroll
  for (int r = 0; r < BN; ++r) {
    out.template select<16, 1>(r * 16) +=
        (ga.template select<16, 1>(r * 16) + gb.template select<16, 1>(r * 16)) * scale;
  }
}

template <int SPLIT_K, int kWgTiles>
XEDEEK_ESIMD_INLINE void splitk_tile_bounds(sycl::nd_item<1> item, int num_k_groups, int& lid,
                                            int& local_nt, int& s, int& nt, int& kg_begin,
                                            int& kg_end) {
  lid = static_cast<int>(item.get_local_id(0));
  local_nt = lid / SPLIT_K;
  s = lid % SPLIT_K;
  nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_nt;
  kg_begin = (s * num_k_groups) / SPLIT_K;
  kg_end = ((s + 1) * num_k_groups) / SPLIT_K;
}

template <int SPLIT_K, int kWgTiles, uint32_t kSlmBytes>
XEDEEK_ESIMD_INLINE void splitk_init_bounds(sycl::nd_item<1> item, int num_k_groups, int& lid,
                                            int& local_nt, int& s, int& nt, int& kg_begin,
                                            int& kg_end) {
  if constexpr (SPLIT_K > 1 && kSlmBytes > 0u) esimd::slm_init<kSlmBytes>();
  splitk_tile_bounds<SPLIT_K, kWgTiles>(item, num_k_groups, lid, local_nt, s, nt, kg_begin, kg_end);
}

template <int SPLIT_K>
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> slm_reduce_splitk_vec16(uint32_t base_off,
                                                                   uint32_t stride_bytes) {
  esimd::simd<float, 16> sum = esimd::slm_block_load<float, 16>(base_off);
#pragma unroll
  for (int ks = 1; ks < SPLIT_K; ++ks) {
    sum += esimd::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(ks) * stride_bytes);
  }
  return sum;
}

template <int M_TILE>
XEDEEK_ESIMD_INLINE void dpas_w32_tile(esimd::simd<uint32_t, 32> w32,
                                       const esimd::simd<sycl::half, 16>& kBias,
                                       const esimd::simd<sycl::half, M_TILE * 16>& A,
                                       esimd::simd<float, M_TILE * 8>& acc0,
                                       esimd::simd<float, M_TILE * 8>& acc1) {
  esimd::simd<sycl::half, 128> B0, B1;
  unpack_w4_k16_to_vnni(w32, kBias, B0, B1);
  acc0 = xmx::dpas<8, M_TILE, float>(acc0, B0, A);
  acc1 = xmx::dpas<8, M_TILE, float>(acc1, B1, A);
}

template <int M_TILE>
XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, M_TILE * 16> dpas_load_a_1ks(const sycl::half* x,
                                                                         int stride_k, size_t k_off,
                                                                         int active_m = M_TILE) {
  esimd::simd<sycl::half, M_TILE * 16> A;
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    const int rc = (r < active_m) ? r : 0;
    A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
        x + static_cast<size_t>(rc) * stride_k + k_off, kActProps);
  }
  return A;
}

template <int M_TILE>
XEDEEK_ESIMD_INLINE void dpas_load_a_2ks(const sycl::half* x, int stride_k, size_t k_off,
                                         esimd::simd<sycl::half, M_TILE * 16>& A0,
                                         esimd::simd<sycl::half, M_TILE * 16>& A1,
                                         int active_m = M_TILE) {
  esimd::simd<sycl::half, 32> x_rows[M_TILE];
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    const int rc = (r < active_m) ? r : 0;
    x_rows[r] = esimd::block_load<sycl::half, 32>(x + static_cast<size_t>(rc) * stride_k + k_off,
                                                  kActProps);
  }
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    A0.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(0);
    A1.template select<16, 1>(r * 16) = x_rows[r].template select<16, 1>(16);
  }
}

template <int M_TILE>
XEDEEK_ESIMD_INLINE void dpas_scale_accum(esimd::simd<float, M_TILE * 8>& acc0,
                                          esimd::simd<float, M_TILE * 8>& acc1,
                                          esimd::simd<float, M_TILE * 8>& grp0,
                                          esimd::simd<float, M_TILE * 8>& grp1,
                                          esimd::simd<sycl::half, 16>& sh) {
  esimd_quant::dpas_scale_accum<M_TILE>(acc0, acc1, grp0, grp1, sh);
}

// Common grouped-XMX MoE WG header: resolves group `g`, expert `slot`, token count `cnt`,
// and per-lane output tile `(lid, nt, valid_nt, safe_nt)`. Returns false if inactive.
template <int kLocal = 16>
XEDEEK_ESIMD_INLINE bool grouped_xmx_header(sycl::nd_item<1> item, int wgs_per_group,
                                            const int32_t* group_slots,
                                            const int32_t* group_tok_cnt, int num_tiles, int& g,
                                            int32_t& slot, int& cnt, int& lid, int& nt,
                                            bool& valid_nt, int& safe_nt) {
  const int wg_id = static_cast<int>(item.get_group(0));
  g = wg_id / wgs_per_group;
  const int wg_in_g = wg_id - g * wgs_per_group;
  slot = group_slots[g];
  cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return false;
  lid = static_cast<int>(item.get_local_id(0));
  nt = wg_in_g * kLocal + lid;
  valid_nt = (nt < num_tiles);
  safe_nt = valid_nt ? nt : 0;
  return true;
}

XEDEEK_ESIMD_INLINE bool coalesce_slot_bundle(const int32_t* group_slots,
                                              const int32_t* group_tok_cnt, int g, int32_t slot,
                                              int num_groups, int lid, int k_merge,
                                              esimd::simd<int32_t, 8>& bundle_g,
                                              esimd::simd<int32_t, 8>& bundle_pref, int& n_grp,
                                              int& total_toks) {
  int my_before = 0;
  for (int j = lid; j < g; j += 16) {
    if (group_slots[j] == slot && group_tok_cnt[j] > 0) ++my_before;
  }
  esimd::simd<int32_t, 4> mb_v = 0;
  mb_v[0] = my_before;
  esimd::slm_block_store<int32_t, 4>(static_cast<uint32_t>(lid) * 16u, mb_v);
  esimd::barrier();
  const int occ_before = esimd::reduce<int32_t>(
      esimd::slm_block_load<int32_t, 64>(0u).select<16, 4>(0), std::plus<>{});
  if ((occ_before & (k_merge - 1)) != 0) return false;
  esimd::barrier();

  const esimd::simd<uint32_t, 16> idx16(0u, 1u);
  for (int base = g + 1; base < num_groups && n_grp < k_merge; base += 16) {
    const uint32_t rem =
        static_cast<uint32_t>(((num_groups - base) < 16) ? (num_groups - base) : 16);
    const esimd::simd<int32_t, 16> s16 =
        esimd::gather<int32_t, 16>(group_slots + base, idx16 * 4u, idx16 < rem, -1);
    if (!(s16 == slot).any()) continue;
#pragma nounroll
    for (int lane = 0; lane < 16 && n_grp < k_merge; ++lane) {
      if (s16[lane] == slot) {
        const int cj = group_tok_cnt[base + lane];
        if (cj > 0) {
          bundle_g[n_grp] = base + lane;
          bundle_pref[n_grp] = total_toks;
          total_toks += cj;
          ++n_grp;
        }
      }
    }
  }
  return true;
}

XEDEEK_ESIMD_INLINE int bundle_find_group(int pos, int n_grp,
                                          const esimd::simd<int32_t, 8>& bundle_pref) {
  int gk = 0;
  for (int k = 1; k < n_grp; ++k) {
    if (pos >= bundle_pref[k]) gk = k;
  }
  return gk;
}

template <int kChunkRows>
XEDEEK_ESIMD_INLINE bool init_xmx_bundle(int wg_id, int wgs_per_bundle, int m_chunks,
                                         const int32_t* group_slots, const int32_t* group_tok_cnt,
                                         int k_merge, int num_groups, int lid, int& wg_in_b,
                                         int32_t& slot, int& base_in_g,
                                         esimd::simd<int32_t, 8>& bundle_g,
                                         esimd::simd<int32_t, 8>& bundle_pref, int& n_grp,
                                         int& total_toks) {
  const int gm_idx = wg_id / wgs_per_bundle;
  wg_in_b = wg_id - gm_idx * wgs_per_bundle;
  const int g = (m_chunks == 1) ? gm_idx : (gm_idx / m_chunks);
  const int m_sub = (m_chunks == 1) ? 0 : (gm_idx % m_chunks);
  slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  base_in_g = m_sub * kChunkRows;
  if (slot < 0 || cnt <= base_in_g) return false;

  bundle_g = 0;
  bundle_pref = 0;
  bundle_g[0] = g;
  n_grp = 1;
  total_toks = ((cnt - base_in_g) < kChunkRows) ? (cnt - base_in_g) : kChunkRows;
  if (k_merge > 1) {
    return coalesce_slot_bundle(group_slots, group_tok_cnt, g, slot, num_groups, lid, k_merge,
                                bundle_g, bundle_pref, n_grp, total_toks);
  }
  return true;
}

// ---------------------------------------------------------------------------
// W4A16_G128 Zero-Shift IEEE-754 FP32 Magic Unpack Primitives
// ---------------------------------------------------------------------------

XEDEEK_ESIMD_INLINE esimd::simd<float, 16> u32_mask_to_f32(const esimd::simd<uint32_t, 16>& w,
                                                           uint32_t mask, uint32_t exp_bits,
                                                           float bias) {
  esimd::simd<uint32_t, 16> b = (w & mask) | exp_bits;
  return b.bit_cast_view<float>() - bias;
}

template <typename StepFn>
XEDEEK_ESIMD_INLINE void w4a16_for_each_nibble_pair_sub(const esimd::simd<uint32_t, 16>& p,
                                                        StepFn&& fn) {
  const esimd::simd<uint32_t, 16> p_hi = p >> 16;
  auto emit = [&](uint32_t mask, uint32_t exp_bits, float bias, int i0, int i1)
                  XEDEEK_ESIMD_LAMBDA {
                    fn(i0, i1, u32_mask_to_f32(p, mask, exp_bits, bias),
                       u32_mask_to_f32(p_hi, mask, exp_bits, bias));
                  };
  emit(0x0000000Fu, 0x4B000000u, 8388616.0f, 0, 4);
  emit(0x000000F0u, 0x49000000u, 524296.0f, 1, 5);
  emit(0x00000F00u, 0x47000000u, 32776.0f, 2, 6);
  emit(0x0000F000u, 0x45000000u, 2056.0f, 3, 7);
}

template <typename StepFn>
XEDEEK_ESIMD_INLINE void w4a16_for_each_nibble_pair(esimd::simd<uint32_t, 64>& w64, StepFn&& fn) {
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    w4a16_for_each_nibble_pair_sub(
        w64.select<16, 1>(sub * 16),
        [&](int i0, int i1, const esimd::simd<float, 16>& f0, const esimd::simd<float, 16>& f1)
            XEDEEK_ESIMD_LAMBDA { fn(sub, i0, i1, f0, f1); });
  }
}

XEDEEK_ESIMD_INLINE void w4a16_accum_w64_1tok(esimd::simd<uint32_t, 64>& w64,
                                              const esimd::simd<float, 32>& x_f,
                                              esimd::simd<float, 16>& acc0,
                                              esimd::simd<float, 16>& acc1) {
  w4a16_for_each_nibble_pair(w64, [&](int sub, int i0, int i1, const esimd::simd<float, 16>& f0,
                                      const esimd::simd<float, 16>& f1) XEDEEK_ESIMD_LAMBDA {
    acc0 += f0 * static_cast<float>(x_f[sub * 8 + i0]);
    acc1 += f1 * static_cast<float>(x_f[sub * 8 + i1]);
  });
}

template <int BN, int XStride>
XEDEEK_ESIMD_INLINE void w4a16_accum_w64_ntok_half(esimd::simd<uint32_t, 64>& w64,
                                                   esimd::simd<sycl::half, BN * XStride>& xh,
                                                   int x_base, esimd::simd<float, BN * 16>& acc_a,
                                                   esimd::simd<float, BN * 16>& acc_b) {
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    esimd::simd<float, 8> xf[BN];
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      xf[r] = xh.template select<8, 1>(r * XStride + x_base + sub * 8);
    }
    w4a16_for_each_nibble_pair_sub(
        w64.select<16, 1>(sub * 16), [&](int i0, int i1, const esimd::simd<float, 16>& f0,
                                         const esimd::simd<float, 16>& f1) XEDEEK_ESIMD_LAMBDA {
#pragma unroll
          for (int r = 0; r < BN; ++r) {
            acc_a.template select<16, 1>(r * 16) += f0 * static_cast<float>(xf[r][i0]);
            acc_b.template select<16, 1>(r * 16) += f1 * static_cast<float>(xf[r][i1]);
          }
        });
  }
}

// ---------------------------------------------------------------------------
// W3A16_G64 (2+1 Split-Plane) Decode & VNNI Unpack Primitives
// ---------------------------------------------------------------------------

XEDEEK_ESIMD_INLINE void unpack_w3_g64_oct_scaled_vnni(esimd::simd<uint16_t, 16> lo16,
                                                       esimd::simd<uint16_t, 16> hi8,
                                                       const esimd::simd<sycl::half, 16>& scale_h,
                                                       esimd::simd<uint32_t, 32>& B0_half,
                                                       esimd::simd<uint32_t, 32>& B1_half) {
  const esimd::simd<sycl::half, 16> kBiasEven = sycl::half(-1028.0f);
  const esimd::simd<sycl::half, 16> kBiasOdd = sycl::half(-260.0f);
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    esimd::simd<uint16_t, 16> b_ev =
        (lo16 & uint16_t(0x0003u)) | ((hi8 & uint16_t(0x0001u)) << 2) | uint16_t(0x6400u);
    esimd::simd<uint16_t, 16> b_od =
        (lo16 & uint16_t(0x000Cu)) | ((hi8 & uint16_t(0x0002u)) << 3) | uint16_t(0x5C00u);
    esimd::simd<sycl::half, 32> pair_d;
    pair_d.select<16, 2>(0) = (b_ev.bit_cast_view<sycl::half>() + kBiasEven) * scale_h;
    pair_d.select<16, 2>(1) = (b_od.bit_cast_view<sycl::half>() + kBiasOdd) * scale_h;
    auto p_u32 = pair_d.bit_cast_view<uint32_t>();
    B0_half.select<8, 1>(d * 8) = p_u32.select<8, 1>(0);
    B1_half.select<8, 1>(d * 8) = p_u32.select<8, 1>(8);
    lo16 >>= 4;
    hi8 >>= 2;
  }
}

template <int BN>
XEDEEK_ESIMD_INLINE void w3a16_accum_lo2_ntok(esimd::simd<uint32_t, 16> w,
                                              const esimd::simd<float, BN * 16>& xf,
                                              esimd::simd<float, BN * 16>& acc_a,
                                              esimd::simd<float, BN * 16>& acc_b) {
  const esimd::simd<uint32_t, 16> w_hi = w >> 16;
  auto step = [&](uint32_t mask, uint32_t exp_bits, float bias, int i0,
                  int i1) XEDEEK_ESIMD_LAMBDA {
    const esimd::simd<float, 16> v0 = u32_mask_to_f32(w, mask, exp_bits, bias);
    const esimd::simd<float, 16> v1 = u32_mask_to_f32(w_hi, mask, exp_bits, bias);
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      acc_a.template select<16, 1>(r * 16) += v0 * static_cast<float>(xf[r * 16 + i0]);
      acc_b.template select<16, 1>(r * 16) += v1 * static_cast<float>(xf[r * 16 + i1]);
    }
  };
  step(0x00000003u, 0x4B000000u, 8388612.0f, 0, 8);
  step(0x0000000Cu, 0x4A000000u, 2097156.0f, 1, 9);
  step(0x00000030u, 0x49000000u, 524292.0f, 2, 10);
  step(0x000000C0u, 0x48000000u, 131076.0f, 3, 11);
  step(0x00000300u, 0x47000000u, 32772.0f, 4, 12);
  step(0x00000C00u, 0x46000000u, 8196.0f, 5, 13);
  step(0x00003000u, 0x45000000u, 2052.0f, 6, 14);
  step(0x0000C000u, 0x44000000u, 516.0f, 7, 15);
}

template <int BN>
XEDEEK_ESIMD_INLINE void w3a16_accum_hi1_ntok(esimd::simd<uint32_t, 16> h,
                                              const esimd::simd<float, BN * 16>& xf_lo,
                                              const esimd::simd<float, BN * 16>& xf_hi,
                                              esimd::simd<float, BN * 16>& acc_a,
                                              esimd::simd<float, BN * 16>& acc_b) {
  esimd::simd<uint32_t, 16> h_hi = h >> 16;
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    auto step1 = [&](uint32_t mask, uint32_t exp_bits, float bias, int idx) XEDEEK_ESIMD_LAMBDA {
      const esimd::simd<float, 16> v0 = u32_mask_to_f32(h, mask, exp_bits, bias);
      const esimd::simd<float, 16> v1 = u32_mask_to_f32(h_hi, mask, exp_bits, bias);
#pragma unroll
      for (int r = 0; r < BN; ++r) {
        acc_a.template select<16, 1>(r * 16) +=
            v0 * static_cast<float>(xf_lo[r * 16 + sub * 4 + idx]);
        acc_b.template select<16, 1>(r * 16) +=
            v1 * static_cast<float>(xf_hi[r * 16 + sub * 4 + idx]);
      }
    };
    step1(1u, 0x4C000000u, 33554432.0f, 0);
    step1(2u, 0x4B800000u, 16777216.0f, 1);
    step1(4u, 0x4B000000u, 8388608.0f, 2);
    step1(8u, 0x4A800000u, 4194304.0f, 3);
    h >>= 4;
    h_hi >>= 4;
  }
}

template <int BN>
XEDEEK_ESIMD_INLINE esimd::simd<float, BN * 16> gather_xf16_ntok(
    esimd::simd<sycl::half, BN * 64>& x_h, int col_off) {
  esimd::simd<float, BN * 16> xf;
#pragma unroll
  for (int r = 0; r < BN; ++r) {
    const esimd::simd<float, 16> xf_r = x_h.template select<16, 1>(r * 64 + col_off);
    xf.template select<16, 1>(r * 16) = xf_r;
  }
  return xf;
}

// ---------------------------------------------------------------------------
// Constexpr Quantization Traits: W4A16MoeTrait & W3A16MoeTrait
// ---------------------------------------------------------------------------

struct W4A16MoeTrait {
  using ScaleT = sycl::half;
  static constexpr int kTileN = W4A16G128Spec::kTileN;
  static constexpr int kGroup = W4A16G128Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = 256u;
  static constexpr size_t kScalesPerBlk = 16u;
  static constexpr int kBk32ChunksPerGroup = 4;
  static constexpr bool kHasGroupedGateUpBundleFuse = true;
  static constexpr bool kHasBias = false;
  static constexpr bool kHasGlobalScales = false;
  static constexpr bool kUseStoreProps = false;

  static XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                                  esimd::simd<float, 16> u,
                                                                  float p0, float p1) {
    if (p0 > 0.0f || p1 > 0.0f) {
      return esimd::simd<sycl::half, 16>(inkling_swiglu16(g, u, p0, p1));
    }
    return eval_swiglu16(g, u, 0.0f, 0.0f);
  }

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return W4A16G128Spec::qweight_u32_count(n, k);
  }
  [[nodiscard]] static constexpr size_t scale_f16_count(int n, int k) noexcept {
    return W4A16G128Spec::scale_f16_count(n, k);
  }

  template <typename WProps = decltype(kWeightUncachedProps),
            typename SProps = decltype(kScaleProps)>
  static XEDEEK_ESIMD_INLINE esimd::simd<float, 16> kgroup_dot16(
      const sycl::half* x_ptr, const uint32_t* w_ptr, const sycl::half* s_ptr,
      WProps w_props = kWeightUncachedProps, SProps s_props = kScaleProps) {
    esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
    for (int chunk = 0; chunk < 4; ++chunk) {
      esimd::simd<uint32_t, 64> w64 = esimd::block_load<uint32_t, 64>(w_ptr + chunk * 64, w_props);
      esimd::simd<float, 32> x_f = esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
      w4a16_accum_w64_1tok(w64, x_f, acc0, acc1);
    }
    return (acc0 + acc1) *
           esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(s_ptr, s_props));
  }

  template <typename WProps = decltype(kWeightUncachedProps),
            typename SProps = decltype(kScaleProps)>
  static XEDEEK_ESIMD_INLINE void kgroup_dot16_pair(
      const sycl::half* x_ptr, const uint32_t* gw_ptr, const uint32_t* uw_ptr,
      const sycl::half* gs_ptr, const sycl::half* us_ptr, esimd::simd<float, 16>& gate_acc,
      esimd::simd<float, 16>& up_acc, WProps w_props = kWeightUncachedProps,
      SProps s_props = kScaleProps) {
    esimd::simd<float, 16> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int chunk = 0; chunk < 4; ++chunk) {
      esimd::simd<uint32_t, 64> gw64 =
          esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, w_props);
      esimd::simd<uint32_t, 64> uw64 =
          esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, w_props);
      esimd::simd<float, 32> x_f = esimd::block_load<sycl::half, 32>(x_ptr + chunk * 32, kActProps);
      w4a16_accum_w64_1tok(gw64, x_f, g0, g1);
      w4a16_accum_w64_1tok(uw64, x_f, u0, u1);
    }
    gate_acc +=
        (g0 + g1) * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(gs_ptr, s_props));
    up_acc +=
        (u0 + u1) * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(us_ptr, s_props));
  }

  template <int BN>
  static XEDEEK_ESIMD_INLINE void gate_up_range_ntok(
      const sycl::half* x, int hidden, int32_t tok0, int32_t tok1, int32_t tok2, int32_t tok3,
      const uint32_t* slot_qw, const sycl::half* slot_sc, size_t gate_w_base, size_t up_w_base,
      size_t gate_s_base, size_t up_s_base, int kg_begin, int kg_end,
      esimd::simd<float, BN * 16>& out_g, esimd::simd<float, BN * 16>& out_u) {
    const sycl::half* x_p0 = x + static_cast<size_t>(tok0) * hidden;
    const sycl::half* x_p1 = x + static_cast<size_t>(tok1) * hidden;
    const sycl::half* x_p2 = x + static_cast<size_t>(tok2) * hidden;
    const sycl::half* x_p3 = x + static_cast<size_t>(tok3) * hidden;
    out_g = 0.0f;
    out_u = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t kg_off = static_cast<size_t>(kg) * kGroup;
      const uint32_t* gw_ptr = slot_qw + gate_w_base + static_cast<size_t>(kg) * kU32PerBlk;
      const uint32_t* uw_ptr = slot_qw + up_w_base + static_cast<size_t>(kg) * kU32PerBlk;
      const esimd::simd<sycl::half, 16> gs_h = esimd::block_load<sycl::half, 16>(
          slot_sc + gate_s_base + static_cast<size_t>(kg) * 16u, kScaleProps);
      const esimd::simd<sycl::half, 16> us_h = esimd::block_load<sycl::half, 16>(
          slot_sc + up_s_base + static_cast<size_t>(kg) * 16u, kScaleProps);
      esimd::simd<float, BN * 16> ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
      for (int chunk = 0; chunk < 4; ++chunk) {
        esimd::simd<uint32_t, 64> gw64 =
            esimd::block_load<uint32_t, 64>(gw_ptr + chunk * 64, kWeightUncachedProps);
        esimd::simd<uint32_t, 64> uw64 =
            esimd::block_load<uint32_t, 64>(uw_ptr + chunk * 64, kWeightUncachedProps);
        auto xh = load_ntok_half<BN, 32>(x_p0, x_p1, x_p2, x_p3, kg_off + chunk * 32u);
        w4a16_accum_w64_ntok_half<BN, 32>(gw64, xh, 0, ga, gb);
        w4a16_accum_w64_ntok_half<BN, 32>(uw64, xh, 0, ua, ub);
      }
      scale_accum_ntok<BN>(out_g, ga, gb, esimd::simd<float, 16>(gs_h));
      scale_accum_ntok<BN>(out_u, ua, ub, esimd::simd<float, 16>(us_h));
    }
  }

  template <int BN>
  static XEDEEK_ESIMD_INLINE void down_range_ntok(const sycl::half* x_mid, int inter, int32_t pid0,
                                                  int32_t pid1, int32_t pid2, int32_t pid3,
                                                  const uint32_t* slot_qw,
                                                  const sycl::half* slot_sc, size_t tile_w_base,
                                                  size_t tile_s_base, int kg_begin, int kg_end,
                                                  esimd::simd<float, BN * 16>& out_sp) {
    const sycl::half* x_p0 = x_mid + static_cast<size_t>(pid0) * inter;
    const sycl::half* x_p1 = x_mid + static_cast<size_t>(pid1) * inter;
    const sycl::half* x_p2 = x_mid + static_cast<size_t>(pid2) * inter;
    const sycl::half* x_p3 = x_mid + static_cast<size_t>(pid3) * inter;
    out_sp = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      const size_t kg_off = static_cast<size_t>(kg) * kGroup;
      const uint32_t* w_ptr = slot_qw + tile_w_base + static_cast<size_t>(kg) * kU32PerBlk;
      const esimd::simd<sycl::half, 16> sf_h = esimd::block_load<sycl::half, 16>(
          slot_sc + tile_s_base + static_cast<size_t>(kg) * 16u, kScaleProps);
      esimd::simd<float, BN * 16> ga = 0.0f, gb = 0.0f;
      // Paired 2x256B LSC block loads per half-group (512B in flight per thread).
      for (int half_g = 0; half_g < 2; ++half_g) {
        const uint32_t* hw_ptr = w_ptr + half_g * 128;
        esimd::simd<uint32_t, 64> w64_0 =
            esimd::block_load<uint32_t, 64>(hw_ptr + 0, kWeightUncachedProps);
        esimd::simd<uint32_t, 64> w64_1 =
            esimd::block_load<uint32_t, 64>(hw_ptr + 64, kWeightUncachedProps);
        auto xh = load_ntok_half<BN, 64>(x_p0, x_p1, x_p2, x_p3, kg_off + half_g * 64u);
        w4a16_accum_w64_ntok_half<BN, 64>(w64_0, xh, 0, ga, gb);
        w4a16_accum_w64_ntok_half<BN, 64>(w64_1, xh, 32, ga, gb);
      }
      scale_accum_ntok<BN>(out_sp, ga, gb, esimd::simd<float, 16>(sf_h));
    }
  }

  static XEDEEK_ESIMD_INLINE void store_w4_vnni_slm(esimd::simd<uint32_t, 32>& w32,
                                                    const esimd::simd<sycl::half, 16>& scale_h,
                                                    uint32_t u_b0_off, uint32_t u_b1_off) {
    const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      esimd::simd<uint32_t, 32> b0_h, b1_h;
      unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(hd * 16), kBias, scale_h, b0_h, b1_h);
      esimd::slm_block_store<uint32_t, 32>(u_b0_off + static_cast<uint32_t>(hd) * 128u, b0_h);
      esimd::slm_block_store<uint32_t, 32>(u_b1_off + static_cast<uint32_t>(hd) * 128u, b1_h);
    }
  }

  template <typename LoadAAndDpasFn>
  static XEDEEK_ESIMD_INLINE void xmx_sk2_kgroup(const uint32_t* w_kg,
                                                 const esimd::simd<sycl::half, 16>& scale_h, int kg,
                                                 uint32_t u_b_base, LoadAAndDpasFn&& step_fn) {
#pragma nounroll
    for (int kstep = 0; kstep < 8; ++kstep) {
      step_fn.load_a(static_cast<uint32_t>(kg * kGroup + kstep * 16));
      esimd::simd<uint32_t, 32> w32 =
          esimd::block_load<uint32_t, 32>(w_kg + kstep * 32, kWeightCachedProps);
      store_w4_vnni_slm(w32, scale_h, u_b_base, u_b_base + 256u);
      step_fn.dpas();
    }
  }

  template <typename LoadAFn>
  static XEDEEK_ESIMD_INLINE void xmx_bk32_store_b_and_a(const uint32_t* w_kg,
                                                         const esimd::simd<sycl::half, 16>& scale_h,
                                                         int chunk, int u_ks, uint32_t u_b0_off,
                                                         uint32_t u_b1_off, LoadAFn&& load_a_fn) {
    esimd::simd<uint32_t, 32> w32 =
        esimd::block_load<uint32_t, 32>(w_kg + chunk * 64 + u_ks * 32, kWeightCachedProps);
    load_a_fn();
    store_w4_vnni_slm(w32, scale_h, u_b0_off, u_b1_off);
  }

  template <typename DpasFn>
  static XEDEEK_ESIMD_INLINE void xmx_down_bk32_compute(const uint32_t* w_kg,
                                                        const esimd::simd<sycl::half, 16>& scale_h,
                                                        int chunk, DpasFn&& dpas_fn) {
    const esimd::simd<sycl::half, 16> kBias = sycl::half(-1032.0f);
    esimd::barrier();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      esimd::simd<uint32_t, 32> w32 =
          esimd::block_load<uint32_t, 32>(w_kg + chunk * 64 + ks * 32, kWeightCachedProps);
      esimd::simd<uint32_t, 64> b0_u32, b1_u32;
#pragma unroll
      for (int hd = 0; hd < 2; ++hd) {
        esimd::simd<uint32_t, 32> b0_h, b1_h;
        unpack_w4_ksub_scaled_vnni(w32.select<16, 1>(hd * 16), kBias, scale_h, b0_h, b1_h);
        b0_u32.select<32, 1>(hd * 32) = b0_h;
        b1_u32.select<32, 1>(hd * 32) = b1_h;
      }
      dpas_fn(ks, b0_u32.bit_cast_view<sycl::half>(), b1_u32.bit_cast_view<sycl::half>());
    }
  }
};

struct W3A16MoeTrait {
  using ScaleT = sycl::half;
  static constexpr int kTileN = W3A16G64Spec::kTileN;
  static constexpr int kGroup = W3A16G64Spec::kGroupSize;
  static constexpr size_t kU32PerBlk = W3A16G64Spec::kU32PerTileGroup;
  static constexpr size_t kScalesPerBlk = 16u;
  static constexpr int kBk32ChunksPerGroup = 2;
  static constexpr bool kHasGroupedGateUpBundleFuse = false;
  static constexpr bool kHasBias = false;
  static constexpr bool kHasGlobalScales = false;
  static constexpr bool kUseStoreProps = false;

  static XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                                  esimd::simd<float, 16> u,
                                                                  float p0, float p1) {
    return eval_swiglu16(g, u, p0, p1);
  }

  [[nodiscard]] static constexpr size_t qweight_u32_count(int n, int k) noexcept {
    return W3A16G64Spec::qweights_u32_count(n, k);
  }
  [[nodiscard]] static constexpr size_t scale_f16_count(int n, int k) noexcept {
    return W3A16G64Spec::scales_f16_count(n, k);
  }

  template <int BN, typename WProps = decltype(kWeightUncachedProps),
            typename SProps = decltype(kScaleProps)>
  static XEDEEK_ESIMD_INLINE void kgroup_dot_ntok(esimd::simd<sycl::half, BN * 64>& x_h,
                                                  const uint32_t* w_ptr, const sycl::half* s_ptr,
                                                  esimd::simd<float, BN * 16>& out,
                                                  WProps w_props = kWeightUncachedProps,
                                                  SProps s_props = kScaleProps) {
    esimd::simd<float, BN * 16> ga = 0.0f, gb = 0.0f;
    {
      esimd::simd<uint32_t, 64> lo2 = esimd::block_load<uint32_t, 64>(w_ptr, w_props);
#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        w3a16_accum_lo2_ntok<BN>(lo2.select<16, 1>(p * 16), gather_xf16_ntok<BN>(x_h, p * 16), ga,
                                 gb);
      }
    }
    {
      esimd::simd<uint32_t, 32> hi1 =
          esimd::block_load<uint32_t, 32>(w_ptr + W3A16G64Spec::kLo2U32PerGroup, w_props);
#pragma nounroll
      for (int q = 0; q < 2; ++q) {
        w3a16_accum_hi1_ntok<BN>(hi1.select<16, 1>(q * 16), gather_xf16_ntok<BN>(x_h, q * 32),
                                 gather_xf16_ntok<BN>(x_h, q * 32 + 16), ga, gb);
      }
    }
    const esimd::simd<float, 16> sf = esimd::block_load<sycl::half, 16>(s_ptr, s_props);
    scale_accum_ntok<BN>(out, ga, gb, sf);
  }

  template <int BN, typename WProps = decltype(kWeightUncachedProps),
            typename SProps = decltype(kScaleProps)>
  static XEDEEK_ESIMD_INLINE void kgroup_pair_ntok(
      esimd::simd<sycl::half, BN * 64>& x_h, const uint32_t* gw_ptr, const uint32_t* uw_ptr,
      const sycl::half* gs_ptr, const sycl::half* us_ptr, esimd::simd<float, BN * 16>& out_g,
      esimd::simd<float, BN * 16>& out_u, WProps w_props = kWeightUncachedProps,
      SProps s_props = kScaleProps) {
    esimd::simd<float, BN * 16> ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
    {
      esimd::simd<uint32_t, 64> g_lo2 = esimd::block_load<uint32_t, 64>(gw_ptr, w_props);
      esimd::simd<uint32_t, 64> u_lo2 = esimd::block_load<uint32_t, 64>(uw_ptr, w_props);
#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        const auto xf = gather_xf16_ntok<BN>(x_h, p * 16);
        w3a16_accum_lo2_ntok<BN>(g_lo2.select<16, 1>(p * 16), xf, ga, gb);
        w3a16_accum_lo2_ntok<BN>(u_lo2.select<16, 1>(p * 16), xf, ua, ub);
      }
    }
    {
      esimd::simd<uint32_t, 32> g_hi =
          esimd::block_load<uint32_t, 32>(gw_ptr + W3A16G64Spec::kLo2U32PerGroup, w_props);
      esimd::simd<uint32_t, 32> u_hi =
          esimd::block_load<uint32_t, 32>(uw_ptr + W3A16G64Spec::kLo2U32PerGroup, w_props);
#pragma nounroll
      for (int q = 0; q < 2; ++q) {
        const auto xf_lo = gather_xf16_ntok<BN>(x_h, q * 32);
        const auto xf_hi = gather_xf16_ntok<BN>(x_h, q * 32 + 16);
        w3a16_accum_hi1_ntok<BN>(g_hi.select<16, 1>(q * 16), xf_lo, xf_hi, ga, gb);
        w3a16_accum_hi1_ntok<BN>(u_hi.select<16, 1>(q * 16), xf_lo, xf_hi, ua, ub);
      }
    }
    const esimd::simd<float, 16> gs = esimd::block_load<sycl::half, 16>(gs_ptr, s_props);
    const esimd::simd<float, 16> us = esimd::block_load<sycl::half, 16>(us_ptr, s_props);
    scale_accum_ntok<BN>(out_g, ga, gb, gs);
    scale_accum_ntok<BN>(out_u, ua, ub, us);
  }

  static XEDEEK_ESIMD_INLINE esimd::simd<float, 16> kgroup_dot16(const sycl::half* x_ptr,
                                                                 const uint32_t* w_ptr,
                                                                 const sycl::half* s_ptr) {
    esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(x_ptr, kActProps);
    esimd::simd<float, 16> out = 0.0f;
    kgroup_dot_ntok<1>(x_h, w_ptr, s_ptr, out);
    return out;
  }

  static XEDEEK_ESIMD_INLINE void kgroup_dot16_pair(const sycl::half* x_ptr, const uint32_t* gw_ptr,
                                                    const uint32_t* uw_ptr,
                                                    const sycl::half* gs_ptr,
                                                    const sycl::half* us_ptr,
                                                    esimd::simd<float, 16>& gate_acc,
                                                    esimd::simd<float, 16>& up_acc) {
    esimd::simd<sycl::half, 64> x_h = esimd::block_load<sycl::half, 64>(x_ptr, kActProps);
    kgroup_pair_ntok<1>(x_h, gw_ptr, uw_ptr, gs_ptr, us_ptr, gate_acc, up_acc);
  }

  template <int BN>
  static XEDEEK_ESIMD_INLINE void gate_up_range_ntok(
      const sycl::half* x, int hidden, int32_t tok0, int32_t tok1, int32_t tok2, int32_t tok3,
      const uint32_t* slot_qw, const sycl::half* slot_sc, size_t gate_w_base, size_t up_w_base,
      size_t gate_s_base, size_t up_s_base, int kg_begin, int kg_end,
      esimd::simd<float, BN * 16>& out_g, esimd::simd<float, BN * 16>& out_u) {
    const sycl::half* x_p0 = x + static_cast<size_t>(tok0) * hidden;
    const sycl::half* x_p1 = x + static_cast<size_t>(tok1) * hidden;
    const sycl::half* x_p2 = x + static_cast<size_t>(tok2) * hidden;
    const sycl::half* x_p3 = x + static_cast<size_t>(tok3) * hidden;
    out_g = 0.0f;
    out_u = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      auto x_h =
          load_ntok_half<BN, kGroup>(x_p0, x_p1, x_p2, x_p3, static_cast<size_t>(kg) * kGroup);
      kgroup_pair_ntok<BN>(x_h, slot_qw + gate_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                           slot_qw + up_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                           slot_sc + gate_s_base + static_cast<size_t>(kg) * 16u,
                           slot_sc + up_s_base + static_cast<size_t>(kg) * 16u, out_g, out_u);
    }
  }

  template <int BN>
  static XEDEEK_ESIMD_INLINE void down_range_ntok(const sycl::half* x_mid, int inter, int32_t pid0,
                                                  int32_t pid1, int32_t pid2, int32_t pid3,
                                                  const uint32_t* slot_qw,
                                                  const sycl::half* slot_sc, size_t tile_w_base,
                                                  size_t tile_s_base, int kg_begin, int kg_end,
                                                  esimd::simd<float, BN * 16>& out_sp) {
    const sycl::half* x_p0 = x_mid + static_cast<size_t>(pid0) * inter;
    const sycl::half* x_p1 = x_mid + static_cast<size_t>(pid1) * inter;
    const sycl::half* x_p2 = x_mid + static_cast<size_t>(pid2) * inter;
    const sycl::half* x_p3 = x_mid + static_cast<size_t>(pid3) * inter;
    out_sp = 0.0f;
    for (int kg = kg_begin; kg < kg_end; ++kg) {
      auto x_h =
          load_ntok_half<BN, kGroup>(x_p0, x_p1, x_p2, x_p3, static_cast<size_t>(kg) * kGroup);
      kgroup_dot_ntok<BN>(x_h, slot_qw + tile_w_base + static_cast<size_t>(kg) * kU32PerBlk,
                          slot_sc + tile_s_base + static_cast<size_t>(kg) * 16u, out_sp);
    }
  }

  template <typename EmitFn>
  static XEDEEK_ESIMD_INLINE void unpack_w3_hd2(const esimd::simd<uint32_t, 16>& lo_u32,
                                                const esimd::simd<uint32_t, 16>& hi_u32,
                                                const esimd::simd<sycl::half, 16>& scale_h,
                                                int ks_bit, EmitFn&& emit_fn) {
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      const esimd::simd<uint16_t, 16> lo16 = lo_u32 >> (hd * 16);
      const esimd::simd<uint16_t, 16> hi8 = (hi_u32 >> (((ks_bit << 1) | hd) * 8)) & 0xFFu;
      esimd::simd<uint32_t, 32> b0_h, b1_h;
      unpack_w3_g64_oct_scaled_vnni(lo16, hi8, scale_h, b0_h, b1_h);
      emit_fn(hd, b0_h, b1_h);
    }
  }

  template <typename LoadAAndDpasFn>
  static XEDEEK_ESIMD_INLINE void xmx_sk2_kgroup(const uint32_t* w_kg,
                                                 const esimd::simd<sycl::half, 16>& scale_h, int kg,
                                                 uint32_t u_b_base, LoadAAndDpasFn&& step_fn) {
#pragma nounroll
    for (int q_sub = 0; q_sub < 2; ++q_sub) {
      const esimd::simd<uint32_t, 16> hi_u32 =
          esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kWeightCachedProps);
#pragma unroll
      for (int ks_bit = 0; ks_bit < 2; ++ks_bit) {
        const int p_sub = 2 * q_sub + ks_bit;
        step_fn.load_a(static_cast<uint32_t>(kg * kGroup + p_sub * 16));
        const esimd::simd<uint32_t, 16> lo_u32 =
            esimd::block_load<uint32_t, 16>(w_kg + p_sub * 16, kWeightCachedProps);
        unpack_w3_hd2(lo_u32, hi_u32, scale_h, ks_bit,
                      [&](int hd, const esimd::simd<uint32_t, 32>& b0_h,
                          const esimd::simd<uint32_t, 32>& b1_h) XEDEEK_ESIMD_LAMBDA {
                        esimd::slm_block_store<uint32_t, 32>(
                            u_b_base + static_cast<uint32_t>(hd) * 128u, b0_h);
                        esimd::slm_block_store<uint32_t, 32>(
                            u_b_base + 256u + static_cast<uint32_t>(hd) * 128u, b1_h);
                      });
        step_fn.dpas();
      }
    }
  }

  template <typename LoadAFn>
  static XEDEEK_ESIMD_INLINE void xmx_bk32_store_b_and_a(const uint32_t* w_kg,
                                                         const esimd::simd<sycl::half, 16>& scale_h,
                                                         int q_sub, int u_ks, uint32_t u_b0_off,
                                                         uint32_t u_b1_off, LoadAFn&& load_a_fn) {
    const esimd::simd<uint32_t, 16> lo_u32 =
        esimd::block_load<uint32_t, 16>(w_kg + (2 * q_sub + u_ks) * 16, kWeightCachedProps);
    const esimd::simd<uint32_t, 16> hi_u32 =
        esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kWeightCachedProps);
    load_a_fn();
    unpack_w3_hd2(
        lo_u32, hi_u32, scale_h, u_ks,
        [&](int hd, const esimd::simd<uint32_t, 32>& b0_h,
            const esimd::simd<uint32_t, 32>& b1_h) XEDEEK_ESIMD_LAMBDA {
          esimd::slm_block_store<uint32_t, 32>(u_b0_off + static_cast<uint32_t>(hd) * 128u, b0_h);
          esimd::slm_block_store<uint32_t, 32>(u_b1_off + static_cast<uint32_t>(hd) * 128u, b1_h);
        });
  }

  template <typename DpasFn>
  static XEDEEK_ESIMD_INLINE void xmx_down_bk32_compute(const uint32_t* w_kg,
                                                        const esimd::simd<sycl::half, 16>& scale_h,
                                                        int q_sub, DpasFn&& dpas_fn) {
    const esimd::simd<uint32_t, 16> hi_u32 =
        esimd::block_load<uint32_t, 16>(w_kg + 64 + q_sub * 16, kWeightCachedProps);
    esimd::barrier();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const esimd::simd<uint32_t, 16> lo_u32 =
          esimd::block_load<uint32_t, 16>(w_kg + (2 * q_sub + ks) * 16, kWeightCachedProps);
      esimd::simd<uint32_t, 64> b0_u32, b1_u32;
      unpack_w3_hd2(lo_u32, hi_u32, scale_h, ks,
                    [&](int hd, const esimd::simd<uint32_t, 32>& b0_h,
                        const esimd::simd<uint32_t, 32>& b1_h) XEDEEK_ESIMD_LAMBDA {
                      b0_u32.select<32, 1>(hd * 32) = b0_h;
                      b1_u32.select<32, 1>(hd * 32) = b1_h;
                    });
      dpas_fn(ks, b0_u32.bit_cast_view<sycl::half>(), b1_u32.bit_cast_view<sycl::half>());
    }
  }
};

}  // namespace xedeek::kernels::moe_detail
