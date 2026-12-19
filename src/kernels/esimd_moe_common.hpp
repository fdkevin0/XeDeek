#pragma once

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

namespace xedeek::kernels::moe_detail {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace xedeek::esimd_quant;

#define XEDEEK_ESIMD_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline
#define XEDEEK_ESIMD_LAMBDA SYCL_ESIMD_FUNCTION __attribute__((always_inline))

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
template <bool SOFTCAP>
XEDEEK_ESIMD_INLINE esimd::simd<float, 16> inkling_swiglu16(esimd::simd<float, 16> g_raw,
                                                            esimd::simd<float, 16> u,
                                                            float gate_cap, float up_cap) {
  esimd::simd<float, 16> g = g_raw;
  if constexpr (SOFTCAP) {
    if (gate_cap > 0.0f) g = esimd_softcap16(g_raw, gate_cap);
    if (up_cap > 0.0f) u = esimd_softcap16(u, up_cap);
  }
  const auto g_clamped = esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
  return (g / (1.0f + esimd::exp(-g_clamped))) * u;
}

template <bool SOFTCAP>
XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_swiglu16(esimd::simd<float, 16> g_sum,
                                                              esimd::simd<float, 16> u_sum,
                                                              float gate_cap, float up_cap) {
  if constexpr (SOFTCAP) {
    if (gate_cap > 0.0f) g_sum = esimd_softcap16(g_sum, gate_cap);
    if (up_cap > 0.0f) u_sum = esimd_softcap16(u_sum, up_cap);
  } else {
    (void)gate_cap;
    (void)up_cap;
  }
  return esimd::simd<sycl::half, 16>((g_sum / (1.0f + esimd::exp(-g_sum))) * u_sum);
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
                                                                         int stride_k,
                                                                         size_t k_off) {
  esimd::simd<sycl::half, M_TILE * 16> A;
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    A.template select<16, 1>(r * 16) =
        esimd::block_load<sycl::half, 16>(x + static_cast<size_t>(r) * stride_k + k_off, kActProps);
  }
  return A;
}

template <int M_TILE>
XEDEEK_ESIMD_INLINE void dpas_load_a_2ks(const sycl::half* x, int stride_k, size_t k_off,
                                         esimd::simd<sycl::half, M_TILE * 16>& A0,
                                         esimd::simd<sycl::half, M_TILE * 16>& A1) {
  esimd::simd<sycl::half, 32> x_rows[M_TILE];
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    x_rows[r] =
        esimd::block_load<sycl::half, 32>(x + static_cast<size_t>(r) * stride_k + k_off, kActProps);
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
  const esimd::simd<float, 8> s0 = sh.select<8, 1>(0);
  const esimd::simd<float, 8> s1 = sh.select<8, 1>(8);
#pragma unroll
  for (int r = 0; r < M_TILE; ++r) {
    acc0.template select<8, 1>(r * 8) += grp0.template select<8, 1>(r * 8) * s0;
    acc1.template select<8, 1>(r * 8) += grp1.template select<8, 1>(r * 8) * s1;
  }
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

  template <bool SOFTCAP>
  static XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                                  esimd::simd<float, 16> u,
                                                                  float p0, float p1) {
    if constexpr (SOFTCAP) {
      return esimd::simd<sycl::half, 16>(inkling_swiglu16<true>(g, u, p0, p1));
    }
    return eval_swiglu16<false>(g, u, p0, p1);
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

  template <bool SOFTCAP>
  static XEDEEK_ESIMD_INLINE esimd::simd<sycl::half, 16> eval_act(esimd::simd<float, 16> g,
                                                                  esimd::simd<float, 16> u,
                                                                  float p0, float p1) {
    return eval_swiglu16<SOFTCAP>(g, u, p0, p1);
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
// Unified MoE Device Kernel Bodies (shared across W4A16, W3A16, NVFP4, MXFP4)
// ---------------------------------------------------------------------------

template <typename Trait, int SPLIT_K, bool SOFTCAP,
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
    if constexpr (Trait::kHasBias) {
      if (experts_bias != nullptr) {
        const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
        gate_acc += esimd::simd<float, 16>(
            esimd::block_load<sycl::half, 16>(eb + static_cast<size_t>(2 * nt) * 16u, kActProps));
        up_acc += esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(
            eb + static_cast<size_t>(2 * nt + 1) * 16u, kActProps));
      }
    }
    if constexpr (Trait::kHasGlobalScales) {
      gate_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
      up_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
    }
    const auto act = Trait::template eval_act<SOFTCAP>(gate_acc, up_acc, p0, p1);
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

template <typename Trait, bool SOFTCAP>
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
    esimd::block_store<sycl::half, 16>(
        out_mid + static_cast<size_t>(pair_id) * inter + my_nt * 16,
        Trait::template eval_act<SOFTCAP>(g_sum, u_sum, gate_cap, up_cap));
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

template <typename Trait, int SPLIT_K, bool SOFTCAP>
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
      run_moe_gate_up_xmx_bundle<Trait, SOFTCAP>(
          x, expert_plane(experts_qw, slot, expert_qw_stride),
          expert_plane(experts_sc, slot, expert_sc_stride), group_tok_ids, group_pair_ids, out_mid,
          bundle_g, bundle_pref, n_grp, total_toks, 0, 8, lid, wg_in_g, num_tiles, num_k_groups,
          inter, hidden, gate_cap, up_cap);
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
        Trait::template eval_act<SOFTCAP>(g_sum, u_sum, gate_cap, up_cap));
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

template <typename Trait, bool SOFTCAP>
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
  run_moe_gate_up_xmx_bundle<Trait, SOFTCAP>(
      x, expert_plane(experts_qw, slot, expert_qw_stride),
      expert_plane(experts_sc, slot, expert_sc_stride), group_tok_ids, group_pair_ids, out_mid,
      bundle_g, bundle_pref, n_grp, total_toks, base_in_g, group_stride, lid, wg_in_b, num_tiles,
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
    int hidden, sycl::half* x_hc) {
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
        W4A16MoeTrait::down_range_ntok<M_TILE>(shared_mid, inter, 0, 1, (M_TILE > 2) ? 2 : 0,
                                               (M_TILE > 3) ? 3 : 0, shared_dn_qw, shared_dn_sc,
                                               tile_w_base, tile_s_base, kg, kg + 1, sh_tmp);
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

  if (rem < M_TILE && nt < num_n_tiles) {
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
    sycl::half* x_hc) {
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
    const int count = tok_hot_cnt[r];
    for (int e = e_tid; e < count && nt < num_n_tiles; e += 8) {
      const int pid = first + e;
      acc[r] += esimd::slm_block_load<float, 16>(partial_base + pid * SPLIT_K * 64u) *
                esimd::slm_scalar_load<float>(kWeightsOff + pid * 4u);
    }
    first += count;
  }

  moe_w4a16_folded_shared_dn_hc_epilogue<M_TILE, SPLIT_K>(
      lid, local_nt, rem, nt, num_n_tiles, num_k_groups, inter, acc, shared_mid, shared_dn_qw,
      shared_dn_sc, sh_post, mlp_post, mlp_post_stride, shared_out, sh_post_stride, hidden, x_hc);
}

// ---------------------------------------------------------------------------
// Unified W4A16_G128 Dense GEMV / Verify / Prefill Device Bodies
// ---------------------------------------------------------------------------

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

[[nodiscard]] constexpr int moe_xmx_k_merge(int group_stride) noexcept {
  if (group_stride > 32) return 1;
  if (group_stride > 16) return 2;
  if (group_stride > 8) return 4;
  return 8;
}

#undef XEDEEK_ESIMD_INLINE

}  // namespace xedeek::kernels::moe_detail

#define XEDEEK_DEFINE_MOE_M1_LAUNCHERS(TRAIT, GU_FN, DN_FN)                                        \
  template <int SPLIT_K, bool SOFTCAP>                                                             \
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
    const int num_k_groups = hidden / kGroup;                                                      \
    const size_t expert_qw_stride = TRAIT::qweight_u32_count(2 * inter, hidden);                   \
    const size_t expert_sc_stride = TRAIT::scale_f16_count(2 * inter, hidden);                     \
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal), \
                                            sycl::range<1>(kLocal)),                               \
                          [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            if constexpr (SOFTCAP) {                                               \
                              moe_gate_up_swiglu_kernel<TRAIT, SPLIT_K, true>(                     \
                                  item, num_tiles, total_tiles, active_expert_ids, num_k_groups,   \
                                  experts_qw, expert_qw_stride, experts_sc, expert_sc_stride, x,   \
                                  gate_cap, up_cap, out_mid, inter);                               \
                            } else {                                                               \
                              moe_gate_up_swiglu_kernel<TRAIT, SPLIT_K, false>(                    \
                                  item, num_tiles, total_tiles, active_expert_ids, num_k_groups,   \
                                  experts_qw, expert_qw_stride, experts_sc, expert_sc_stride, x,   \
                                  0.0f, 0.0f, out_mid, inter);                                     \
                            }                                                                      \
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
    const int num_k_groups = inter / kGroup;                                                       \
    const size_t expert_qw_stride = TRAIT::qweight_u32_count(hidden, inter);                       \
    const size_t expert_sc_stride = TRAIT::scale_f16_count(hidden, inter);                         \
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal), \
                                            sycl::range<1>(kLocal)),                               \
                          [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                           \
                            moe_down_accum_kernel<TRAIT, SPLIT_K>(                                 \
                                item, num_k_groups, num_n_tiles, num_active, active_expert_ids,    \
                                active_expert_weights, x_mid, inter, experts_qw, expert_qw_stride, \
                                experts_sc, expert_sc_stride, residual_add, y);                    \
                          });                                                                      \
  }

#define XEDEEK_DEFINE_MOE_GROUPED_LAUNCHERS(TRAIT, XMX_GU_FN, DN_S1_FN, XMX_DN_FN, RED_S2_FN)      \
  template <bool SOFTCAP>                                                                          \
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
    const int num_k_groups = hidden / kGroup;                                                      \
    const size_t expert_qw_stride = TRAIT::qweight_u32_count(2 * inter, hidden);                   \
    const size_t expert_sc_stride = TRAIT::scale_f16_count(2 * inter, hidden);                     \
    return q.parallel_for(                                                                         \
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),                   \
                          sycl::range<1>(kLocal)),                                                 \
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                             \
          if constexpr (SOFTCAP) {                                                                 \
            moe_gate_up_swiglu_xmx_kernel<TRAIT, true>(                                            \
                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge, num_groups,   \
                x, experts_qw, expert_qw_stride, experts_sc, expert_sc_stride, group_tok_ids,      \
                group_pair_ids, out_mid, group_stride, num_tiles, num_k_groups, inter, hidden,     \
                gate_cap, up_cap);                                                                 \
          } else {                                                                                 \
            moe_gate_up_swiglu_xmx_kernel<TRAIT, false>(                                           \
                item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge, num_groups,   \
                x, experts_qw, expert_qw_stride, experts_sc, expert_sc_stride, group_tok_ids,      \
                group_pair_ids, out_mid, group_stride, num_tiles, num_k_groups, inter, hidden,     \
                0.0f, 0.0f);                                                                       \
          }                                                                                        \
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
    const int num_k_groups = inter / kGroup;                                                       \
    const size_t expert_qw_stride = TRAIT::qweight_u32_count(hidden, inter);                       \
    const size_t expert_sc_stride = TRAIT::scale_f16_count(hidden, inter);                         \
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),        \
                                     sycl::range<1>(kLocal)),                                      \
                   [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                  \
                     moe_down_grouped_stage1_kernel<TRAIT, SPLIT_K>(                               \
                         item, wgs_per_group, group_slots, group_tok_cnt, num_n_tiles, experts_qw, \
                         expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups,             \
                         group_pair_ids, group_tok_wts, x_mid, inter, pair_out_half, hidden);      \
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
    const int num_k_groups = inter / kGroup;                                                       \
    const size_t expert_qw_stride = TRAIT::qweight_u32_count(hidden, inter);                       \
    const size_t expert_sc_stride = TRAIT::scale_f16_count(hidden, inter);                         \
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),        \
                                     sycl::range<1>(kLocal)),                                      \
                   [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {                                  \
                     moe_down_grouped_xmx_stage1_kernel<TRAIT>(                                    \
                         item, wgs_per_bundle, m_chunks, group_slots, group_tok_cnt, k_merge,      \
                         num_groups, num_n_tiles, group_pair_ids, group_stride, inter, experts_qw, \
                         expert_qw_stride, experts_sc, expert_sc_stride, num_k_groups, x_mid,      \
                         group_tok_wts, pair_out_half, hidden);                                    \
                   });                                                                             \
  }                                                                                                \
  inline sycl::event RED_S2_FN(sycl::queue& q, const sycl::half* pair_out_half,                    \
                               const int32_t* tok_hot_cnt, const int32_t* tok_hot_pair_ids,        \
                               sycl::half* y, int m, int top_k, int hidden,                        \
                               const sycl::half* residual_add) {                                   \
    if ((hidden % 64) == 0) {                                                                      \
      constexpr int kRedVec = 64, kRedWg = 8;                                                      \
      const int num_vec_tiles = hidden / kRedVec;                                                  \
      const int red_wgs = (num_vec_tiles + kRedWg - 1) / kRedWg;                                   \
      return q.parallel_for(                                                                       \
          sycl::nd_range<2>(                                                                       \
              sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kRedWg),       \
              sycl::range<2>(1, kRedWg)),                                                          \
          [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {                                           \
            moe_down_reduce_stage2_residual_kernel<kRedVec, true, true>(                           \
                item, num_vec_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k, pair_out_half, hidden,  \
                residual_add, y);                                                                  \
          });                                                                                      \
    }                                                                                              \
    constexpr int kTileN = TRAIT::kTileN, kWgTiles = 16;                                           \
    const int num_n_tiles = hidden / kTileN;                                                       \
    const int red_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;                                   \
    return q.parallel_for(                                                                         \
        sycl::nd_range<2>(                                                                         \
            sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(red_wgs) * kWgTiles),       \
            sycl::range<2>(1, kWgTiles)),                                                          \
        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {                                             \
          moe_down_reduce_stage2_residual_kernel<kTileN, false, false>(                            \
              item, num_n_tiles, tok_hot_cnt, tok_hot_pair_ids, top_k, pair_out_half, hidden,      \
              residual_add, y);                                                                    \
        });                                                                                        \
  }
