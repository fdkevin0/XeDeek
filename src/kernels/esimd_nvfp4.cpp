#include "kernels/esimd_nvfp4.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

inline constexpr auto kNvWeightProps = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kNvWeightUncachedProps = xedeek::esimd_lsc::kLoadUncached64;
inline constexpr auto kNvScale64Props = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kNvActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kNvStoreProps = xedeek::esimd_lsc::kStoreWb32;

// Bit-exact branchless OCP FP8_E4M3FN -> IEEE-754 binary16 decoder (FTZ-safe).
ESIMD_INLINE esimd::simd<sycl::half, 16> decode_fp8_e4m3_to_f16(esimd::simd<uint8_t, 16> raw) {
  esimd::simd<uint16_t, 16> u = raw;
  esimd::simd<uint16_t, 16> sign = (u & uint16_t(0x0080u)) << 8;
  esimd::simd<uint16_t, 16> mag = u & uint16_t(0x007Fu);
  esimd::simd<uint16_t, 16> norm_bits = sign | ((mag << 7) + uint16_t(0x2000u));
  esimd::simd<sycl::half, 16> res = norm_bits.bit_cast_view<sycl::half>();
  esimd::simd<sycl::half, 16> sub_f = esimd::simd<sycl::half, 16>(mag) * sycl::half(1.0f / 512.0f);
  esimd::simd<uint16_t, 16> sub_u = sub_f.bit_cast_view<uint16_t>() | sign;
  res.merge(sub_u.bit_cast_view<sycl::half>(), mag < uint16_t(8u));
  return res;
}

// Bit-exact branchless E2M1 nibble (low 4 bits of uint16_t) -> FP16 (SIMD32).
ESIMD_INLINE esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

ESIMD_INLINE esimd::simd<float, 16> esimd_nvfp4_softcap16(esimd::simd<float, 16> v, float cap) {
  const esimd::simd<float, 16> z = v * (1.0f / cap);
  const esimd::simd<float, 16> e = esimd::exp(-2.0f * esimd::abs(z));
  esimd::simd<float, 16> t = (1.0f - e) / (1.0f + e);
  t.merge(-t, z < 0.0f);
  return t * cap;
}

template <bool SOFTCAP>
ESIMD_INLINE esimd::simd<float, 16> apply_nvfp4_swiglu16(esimd::simd<float, 16> g_raw,
                                                         esimd::simd<float, 16> u_sum,
                                                         float gate_cap, float up_cap) {
  esimd::simd<float, 16> g_sum = g_raw;
  if constexpr (SOFTCAP) {
    if (gate_cap > 0.0f) g_sum = esimd_nvfp4_softcap16(g_raw, gate_cap);
    if (up_cap > 0.0f) u_sum = esimd_nvfp4_softcap16(u_sum, up_cap);
  }
  const auto g_clamped = esimd::min(esimd::max(g_raw, -60.0f), 60.0f);
  return (g_sum / (1.0f + esimd::exp(-g_clamped))) * u_sum;
}

ESIMD_INLINE esimd::simd<float, 16> nvfp4_g16_dot16(esimd::simd<uint32_t, 16> w_sub0,
                                                    esimd::simd<uint32_t, 16> w_sub1,
                                                    const esimd::simd<float, 16>& xf,
                                                    const esimd::simd<float, 16>& sf) {
  esimd::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
  auto p0_16 = w_sub0.bit_cast_view<uint16_t>();
  auto p1_16 = w_sub1.bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, 32> lo_pair, hi_pair;
  lo_pair.select<16, 1>(0) = p0_16.select<16, 2>(0);
  lo_pair.select<16, 1>(16) = p1_16.select<16, 2>(0);
  hi_pair.select<16, 1>(0) = p0_16.select<16, 2>(1);
  hi_pair.select<16, 1>(16) = p1_16.select<16, 2>(1);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    auto w_lo = decode_e2m1_nib32_to_f16(lo_pair);
    acc0 += esimd::simd<float, 16>(w_lo.select<16, 1>(0)) * static_cast<float>(xf[j]);
    acc1 += esimd::simd<float, 16>(w_lo.select<16, 1>(16)) * static_cast<float>(xf[j + 8]);
    auto w_hi = decode_e2m1_nib32_to_f16(hi_pair);
    acc0 += esimd::simd<float, 16>(w_hi.select<16, 1>(0)) * static_cast<float>(xf[j + 4]);
    acc1 += esimd::simd<float, 16>(w_hi.select<16, 1>(16)) * static_cast<float>(xf[j + 12]);
    if (j < 3) {
      lo_pair >>= 4;
      hi_pair >>= 4;
    }
  }
  return (acc0 + acc1) * sf;
}

template <bool UNCACHED_W = false>
ESIMD_INLINE esimd::simd<float, 16> nvfp4_kblk64_dot16(const uint32_t* w_ptr, const uint8_t* s_ptr,
                                                       esimd::simd<sycl::half, 64>& x_h) {
  auto sc64 = esimd::block_load<uint8_t, 64>(s_ptr, kNvScale64Props);
  esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    auto w64 = UNCACHED_W ? esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kNvWeightUncachedProps)
                          : esimd::block_load<uint32_t, 64>(w_ptr + hb * 64, kNvWeightProps);
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int g = hb * 2 + gi;
      const esimd::simd<float, 16> sf = decode_fp8_e4m3_to_f16(sc64.select<16, 1>(g * 16));
      const esimd::simd<float, 16> xf = x_h.select<16, 1>(g * 16);
      sum += nvfp4_g16_dot16(w64.select<16, 1>(gi * 32), w64.select<16, 1>(gi * 32 + 16), xf, sf);
    }
  }
  return sum;
}

ESIMD_INLINE void unpack_nvfp4_g16_scaled_to_vnni(esimd::simd<uint32_t, 32> w32,
                                                  const esimd::simd<sycl::half, 16>& scale_h,
                                                  esimd::simd<sycl::half, 128>& B0,
                                                  esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<sycl::half, 32> scale_pair;
  scale_pair.select<16, 2>(0) = scale_h;
  scale_pair.select<16, 2>(1) = scale_h;
  esimd::simd<uint32_t, 64> B0_u32, B1_u32;
#pragma unroll
  for (int half_sub = 0; half_sub < 2; ++half_sub) {
    auto p16 = w32.select<16, 1>(half_sub * 16).bit_cast_view<uint16_t>();
    const esimd::simd<uint16_t, 16> lo = p16.select<16, 2>(0);
    const esimd::simd<uint16_t, 16> hi = p16.select<16, 2>(1);
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const esimd::simd<uint16_t, 16> src = (k2 == 0) ? lo : hi;
      const int d0 = half_sub * 4 + k2 * 2;
#pragma unroll
      for (int byte = 0; byte < 2; ++byte) {
        const esimd::simd<uint16_t, 16> s_b =
            (byte == 0) ? src : esimd::simd<uint16_t, 16>(src >> 8);
        esimd::simd<uint16_t, 32> nib;
        nib.select<16, 2>(0) = s_b;
        nib.select<16, 2>(1) = s_b >> 4;
        auto pair = decode_e2m1_nib32_to_f16(nib) * scale_pair;
        auto p_u32 = pair.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
        B1_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
      }
    }
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

template <int MB, bool UNCACHED_W>
ESIMD_INLINE void dpas_nvfp4_g16_accum(const uint32_t* w32_ptr, const uint8_t* sc16_ptr,
                                       const esimd::simd<sycl::half, MB * 16>& A,
                                       esimd::simd<float, MB * 8>& C0,
                                       esimd::simd<float, MB * 8>& C1) {
  const auto w32 = UNCACHED_W ? esimd::block_load<uint32_t, 32>(w32_ptr, kNvWeightUncachedProps)
                              : esimd::block_load<uint32_t, 32>(w32_ptr, kNvWeightProps);
  const auto scale_h =
      decode_fp8_e4m3_to_f16(esimd::block_load<uint8_t, 16>(sc16_ptr, kNvActProps));
  esimd::simd<sycl::half, 128> B0, B1;
  unpack_nvfp4_g16_scaled_to_vnni(w32, scale_h, B0, B1);
  C0 = xmx::dpas<8, MB, float>(C0, B0, A);
  C1 = xmx::dpas<8, MB, float>(C1, B1, A);
}

ESIMD_INLINE void slm_stage_a_8x64(const sycl::half* src_mat, int32_t row_id, int k_dim, int kb,
                                   int a_col_off, int g_base, int a_row_rel) {
  const size_t a_src = static_cast<size_t>(row_id) * k_dim +
                       static_cast<size_t>(kb) * Nvfp4G16Spec::kKBlock + a_col_off;
  auto a32 = esimd::block_load<sycl::half, 32>(src_mat + a_src, kNvActProps);
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>((g_base * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(0));
  esimd::slm_block_store<sycl::half, 16>(static_cast<uint32_t>(((g_base + 1) * 8 + a_row_rel) * 32),
                                         a32.select<16, 1>(16));
}

template <int kStrides>
ESIMD_INLINE bool slm_reduce_tile16(int lid, int group_base_tid, int lane_in_group,
                                    esimd::simd<float, 16>& val) {
  esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid) * 64u, val);
  esimd::barrier();
  if (lane_in_group != 0) return false;
  const uint32_t base_off = static_cast<uint32_t>(group_base_tid) * 64u;
#pragma unroll
  for (int t = 1; t < kStrides; ++t) {
    val += esimd::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(t) * 64u);
  }
  return true;
}

ESIMD_INLINE void store_nvfp4_tile16(esimd::simd<float, 16> sum, float global_scale,
                                     const sycl::half* residual_add, sycl::half* y,
                                     size_t out_off) {
  sum *= global_scale;
  if (residual_add != nullptr) {
    sum += esimd::simd<float, 16>(
        esimd::block_load<sycl::half, 16>(residual_add + out_off, kNvActProps));
  }
  esimd::block_store<sycl::half, 16>(y + out_off, esimd::simd<sycl::half, 16>(sum), kNvStoreProps);
}

template <int SPLIT_K>
ESIMD_INLINE bool moe_nvfp4_down_compute_reduce(
    sycl::nd_item<1> item, int num_k_blocks, int num_n_tiles, int num_active,
    const int32_t* active_expert_ids, const float* active_expert_weights,
    const float* experts_global_scales, const sycl::half* x_mid, int inter,
    const uint32_t* experts_qw, size_t expert_qw_stride, const uint8_t* experts_sc,
    size_t expert_sc_stride, int& nt_out, esimd::simd<float, 16>& sum_out) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kExpertThreads = 8;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / kThreadsPerTile;
  const int rem = lid % kThreadsPerTile;
  const int e_lane = rem / SPLIT_K;
  const int s = rem % SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  nt_out = nt;

  const int kb_begin = (s * num_k_blocks) / SPLIT_K;
  const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;
  esimd::simd<float, kTileN> accum = 0.0f;
  if (nt < num_n_tiles && kb_begin < kb_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
    for (int a = e_lane; a < num_active; a += kExpertThreads) {
      const int32_t slot = active_expert_ids[a];
      if (slot < 0) continue;
      const float eff_wt =
          active_expert_weights[a] * experts_global_scales[static_cast<size_t>(slot)];
      const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
      const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
      const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
      esimd::simd<float, kTileN> e_acc = 0.0f;
      for (int kb = kb_begin; kb < kb_end; ++kb) {
        auto x_h =
            esimd::block_load<sycl::half, 64>(xm_a + static_cast<size_t>(kb) * kBlock, kNvActProps);
        e_acc +=
            nvfp4_kblk64_dot16<true>(slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
                                     slot_sc + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
      }
      accum += e_acc * eff_wt;
    }
  }
  if (!slm_reduce_tile16<kThreadsPerTile>(lid, local_nt * kThreadsPerTile, rem, accum)) {
    return false;
  }
  if (nt >= num_n_tiles) return false;
  sum_out = accum;
  return true;
}

template <bool kIsGateUp, bool kSoftcap>
ESIMD_INLINE void moe_nvfp4_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const uint8_t* experts_sc, size_t expert_sc_stride,
    const float* experts_global_scales, int num_k_blocks, const int32_t* group_in_ids,
    int group_stride, const int32_t* group_pair_ids, const float* group_tok_wts, int k_dim,
    const sycl::half* x_in, float gate_cap, float up_cap, sycl::half* out_mat, int out_dim) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kLocal = 16;
  esimd::slm_init<1024u>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int g = wg_id / wgs_per_group;
  const int wg_in_g = wg_id - g * wgs_per_group;
  const int32_t slot = group_slots[g];
  const int cnt = group_tok_cnt[g];
  if (slot < 0 || cnt <= 0) return;

  const int lid = static_cast<int>(item.get_local_id(0));
  const int nt = wg_in_g * kLocal + lid;
  const bool valid_nt = (nt < num_tiles);
  const int safe_nt = valid_nt ? nt : 0;

  const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
  const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
  const float s2_0 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 0u]
                               : experts_global_scales[static_cast<size_t>(slot)];
  const float s2_1 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 1u] : 0.0f;

  const size_t w_kb = static_cast<size_t>(num_k_blocks) * 128u;
  const size_t s_kb = static_cast<size_t>(num_k_blocks) * 64u;
  const size_t w0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * w_kb;
  const size_t s0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * s_kb;
  const size_t w1_base = static_cast<size_t>(2 * safe_nt + 1) * w_kb;
  const size_t s1_base = static_cast<size_t>(2 * safe_nt + 1) * s_kb;

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * group_stride;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
  const float* g_wts =
      kIsGateUp ? nullptr : (group_tok_wts + static_cast<size_t>(g) * group_stride);

  const int a_row_rel = lid / 2;
  const int a_col_off = (lid & 1) * 32;
  const int g_base = (lid & 1) * 2;

  for (int tok_base = 0; tok_base < cnt; tok_base += 8) {
    const int valid_m = ((cnt - tok_base) < 8) ? (cnt - tok_base) : 8;
    const int32_t a_row = g_in[(a_row_rel < valid_m) ? (tok_base + a_row_rel) : tok_base];
    esimd::simd<float, 64> c0_0 = 0.0f, c0_1 = 0.0f, c1_0 = 0.0f, c1_1 = 0.0f;

#pragma nounroll
    for (int kb = 0; kb < num_k_blocks; ++kb) {
      slm_stage_a_8x64(x_in, a_row, k_dim, kb, a_col_off, g_base, a_row_rel);
      esimd::barrier();
      if (valid_nt) {
        const size_t kb_w = static_cast<size_t>(kb) * 128u;
        const size_t kb_s = static_cast<size_t>(kb) * 64u;
#pragma nounroll
        for (int grp = 0; grp < 4; ++grp) {
          const auto A = esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(grp) * 256u);
          dpas_nvfp4_g16_accum<8, true>(slot_qw + w0_base + kb_w + grp * 32,
                                        slot_sc + s0_base + kb_s + grp * 16, A, c0_0, c0_1);
          if constexpr (kIsGateUp) {
            dpas_nvfp4_g16_accum<8, true>(slot_qw + w1_base + kb_w + grp * 32,
                                          slot_sc + s1_base + kb_s + grp * 16, A, c1_0, c1_1);
          }
        }
      }
      esimd::barrier();
    }

    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        esimd::simd<float, kTileN> v0;
        v0.select<8, 1>(0) = c0_0.select<8, 1>(r * 8);
        v0.select<8, 1>(8) = c0_1.select<8, 1>(r * 8);
        const int32_t pid = g_pairs[tok_base + r];
        esimd::simd<float, kTileN> out_v;
        if constexpr (kIsGateUp) {
          esimd::simd<float, kTileN> v1;
          v1.select<8, 1>(0) = c1_0.select<8, 1>(r * 8);
          v1.select<8, 1>(8) = c1_1.select<8, 1>(r * 8);
          out_v = apply_nvfp4_swiglu16<kSoftcap>(v0 * s2_0, v1 * s2_1, gate_cap, up_cap);
        } else {
          out_v = v0 * (g_wts[tok_base + r] * s2_0);
        }
        esimd::block_store<sycl::half, kTileN>(
            out_mat + static_cast<size_t>(pid) * out_dim + nt * kTileN,
            esimd::simd<sycl::half, kTileN>(out_v), kNvStoreProps);
      }
    }
  }
}

}  // namespace

template <int SPLIT_K>
inline sycl::event launch_nvfp4_gemv_slm(sycl::queue& q, const sycl::half* x,
                                         const uint32_t* qweight, const uint8_t* scales,
                                         float global_scale, sycl::half* y, int n, int k,
                                         const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8 || SPLIT_K == 16);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = (SPLIT_K <= 2) ? (32 / SPLIT_K) : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();
        }
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;
        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> total_acc = 0.0f;
        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock,
                                                         kNvActProps);
            total_acc += nvfp4_kblk64_dot16<false>(
                qweight + tile_w_base + static_cast<size_t>(kb) * 128u,
                scales + tile_s_base + static_cast<size_t>(kb) * 64u, x_h);
          }
        }
        if constexpr (SPLIT_K > 1) {
          if (!slm_reduce_tile16<SPLIT_K>(lid, local_nt * SPLIT_K, s, total_acc)) return;
        }
        if (nt < num_n_tiles) {
          store_nvfp4_tile16(total_acc, global_scale, residual_add, y,
                             static_cast<size_t>(nt) * kTileN);
        }
      });
}

template <int MB, int SPLIT_K>
inline sycl::event launch_nvfp4_dpas_verify_slm(sycl::queue& q, const sycl::half* x,
                                                const uint32_t* qweight, const uint8_t* scales,
                                                float global_scale, sycl::half* y, int n, int k,
                                                const sycl::half* residual_add) {
  static_assert(MB >= 2 && MB <= 8);
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = 16 / SPLIT_K;
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileN * sizeof(float));
  constexpr uint32_t kThreadSlmBytes = static_cast<uint32_t>(MB) * kRowBytes;

  const int num_n_tiles = n / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = k / kBlock;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal) * kThreadSlmBytes>();
        }
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int nt = wg_id * kWgTiles + local_nt;
        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, MB * 8> C0 = 0.0f, C1 = 0.0f;
        if (nt < num_n_tiles && kb_begin < kb_end) {
          const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
          const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * 64u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              esimd::simd<sycl::half, MB * 16> A;
              const size_t k_off = static_cast<size_t>(kb) * kBlock + static_cast<size_t>(g) * 16u;
#pragma unroll
              for (int r = 0; r < MB; ++r) {
                A.template select<16, 1>(r * 16) = esimd::block_load<sycl::half, 16>(
                    x + static_cast<size_t>(r) * k + k_off, kNvActProps);
              }
              dpas_nvfp4_g16_accum<MB, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
            }
          }
        }

        if constexpr (SPLIT_K > 1) {
          const uint32_t my_off = static_cast<uint32_t>(lid) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < MB; ++r) {
            esimd::simd<float, kTileN> row_v;
            row_v.select<8, 1>(0) = C0.template select<8, 1>(r * 8);
            row_v.select<8, 1>(8) = C1.template select<8, 1>(r * 8);
            esimd::slm_block_store<float, kTileN>(my_off + static_cast<uint32_t>(r) * kRowBytes,
                                                  row_v);
          }
          esimd::barrier();
          if (s != 0) return;
        }
        if (nt < num_n_tiles) {
          const uint32_t base_off = static_cast<uint32_t>(local_nt * SPLIT_K) * kThreadSlmBytes;
#pragma unroll
          for (int r = 0; r < MB; ++r) {
            esimd::simd<float, kTileN> sum;
            sum.select<8, 1>(0) = C0.template select<8, 1>(r * 8);
            sum.select<8, 1>(8) = C1.template select<8, 1>(r * 8);
            if constexpr (SPLIT_K > 1) {
#pragma unroll
              for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
                sum += esimd::slm_block_load<float, kTileN>(
                    base_off + static_cast<uint32_t>(k_s) * kThreadSlmBytes +
                    static_cast<uint32_t>(r) * kRowBytes);
              }
            }
            const float gs = global_scale;
            const sycl::half* res = residual_add;
            const size_t y_off = static_cast<size_t>(r) * n + nt * kTileN;
            store_nvfp4_tile16(sum, gs, res, y, y_off);
          }
        }
      });
}

inline sycl::event launch_nvfp4_dpas_prefill(sycl::queue& q, const sycl::half* x,
                                             const uint32_t* qweight, const uint8_t* scales,
                                             float global_scale, sycl::half* y, int m, int n, int k,
                                             const sycl::half* residual_add) {
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kLocalN = 16;
  const int num_n_tiles = n / kTileN;
  const int num_k_blocks = k / Nvfp4G16Spec::kKBlock;
  const int m_blocks = (m + 7) / 8;
  const int n_wgs = (num_n_tiles + kLocalN - 1) / kLocalN;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m_blocks), static_cast<size_t>(n_wgs) * kLocalN),
          sycl::range<2>(1, kLocalN)),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<1024u>();
        const int mb = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(1));
        const int nt = static_cast<int>(item.get_group(1)) * kLocalN + lid;
        const int m_base = mb * 8;
        const bool valid_nt = (nt < num_n_tiles);
        const int a_row_rel = lid / 2;
        const int a_col_off = (lid & 1) * 32;
        const int g_base = (lid & 1) * 2;
        const int a_row_clamped = ((m_base + a_row_rel) < m) ? (m_base + a_row_rel) : (m - 1);

        esimd::simd<float, 64> C0 = 0.0f, C1 = 0.0f;
        const size_t tile_w_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 128u;
        const size_t tile_s_base = static_cast<size_t>(valid_nt ? nt : 0) * num_k_blocks * 64u;
#pragma nounroll
        for (int kb = 0; kb < num_k_blocks; ++kb) {
          const int kk = k;
          slm_stage_a_8x64(x, a_row_clamped, kk, kb, a_col_off, g_base, a_row_rel);
          esimd::barrier();
          if (valid_nt) {
            const uint8_t* s_kb = scales + tile_s_base + static_cast<size_t>(kb) * 64u;
            const uint32_t* w_kb = qweight + tile_w_base + static_cast<size_t>(kb) * 128u;
#pragma nounroll
            for (int g = 0; g < 4; ++g) {
              const auto A =
                  esimd::slm_block_load<sycl::half, 128>(static_cast<uint32_t>(g) * 256u);
              dpas_nvfp4_g16_accum<8, false>(w_kb + g * 32, s_kb + g * 16, A, C0, C1);
            }
          }
          esimd::barrier();
        }
        if (valid_nt) {
          const int valid_m = ((m - m_base) < 8) ? (m - m_base) : 8;
          for (int r = 0; r < valid_m; ++r) {
            esimd::simd<float, kTileN> sum;
            sum.select<8, 1>(0) = C0.select<8, 1>(r * 8);
            sum.select<8, 1>(8) = C1.select<8, 1>(r * 8);
            const float gs = global_scale;
            const size_t y_off = static_cast<size_t>(m_base + r) * n + nt * kTileN;
            store_nvfp4_tile16(sum, gs, residual_add, y, y_off);
          }
        }
      });
}

template <int SPLIT_K, bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_impl(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids, sycl::half* out_mid,
    int num_active, int inter, int hidden, float gate_cap, float up_cap) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 4 || SPLIT_K == 8);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kBlock = Nvfp4G16Spec::kKBlock;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 32 : (16 / SPLIT_K);
  constexpr int kLocal = kWgTiles * SPLIT_K;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = hidden / kBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) {
          esimd::slm_init<static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float))>();
        }
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int linear_tile = wg_id * kWgTiles + local_t;
        const int expert_idx = linear_tile / num_tiles;
        const int nt = linear_tile - expert_idx * num_tiles;
        const bool valid_tile = (linear_tile < total_tiles);
        const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;
        const int kb_begin = (s * num_k_blocks) / SPLIT_K;
        const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
        if (slot >= 0 && kb_begin < kb_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_blocks * 128u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 128u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_blocks * 64u;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 64u;
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock,
                                                         kNvActProps);
            gate_acc += nvfp4_kblk64_dot16<true>(
                slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u,
                slot_sc + gate_s_base + static_cast<size_t>(kb) * 64u, x_h);
            up_acc +=
                nvfp4_kblk64_dot16<true>(slot_qw + up_w_base + static_cast<size_t>(kb) * 128u,
                                         slot_sc + up_s_base + static_cast<size_t>(kb) * 64u, x_h);
          }
        }
        if constexpr (SPLIT_K > 1) {
          const uint32_t my_off = static_cast<uint32_t>(lid) * 128u;
          esimd::slm_block_store<float, kTileN>(my_off, gate_acc);
          esimd::slm_block_store<float, kTileN>(my_off + 64u, up_acc);
          esimd::barrier();
          if (s != 0) return;
          const uint32_t base_off = static_cast<uint32_t>(local_t * SPLIT_K) * 128u;
#pragma unroll
          for (int k_s = 1; k_s < SPLIT_K; ++k_s) {
            gate_acc +=
                esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(k_s) * 128u);
            up_acc += esimd::slm_block_load<float, kTileN>(base_off +
                                                           static_cast<uint32_t>(k_s) * 128u + 64u);
          }
        }
        if (valid_tile && slot >= 0) {
          const float g_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
          const float u_s2 = experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
          esimd::simd<float, kTileN> act;
          if constexpr (SOFTCAP) {
            act = apply_nvfp4_swiglu16<true>(gate_acc * g_s2, up_acc * u_s2, gate_cap, up_cap);
          } else {
            act = apply_nvfp4_swiglu16<false>(gate_acc * g_s2, up_acc * u_s2, 0.0f, 0.0f);
          }
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
              esimd::simd<sycl::half, kTileN>(act), kNvStoreProps);
        }
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_accum_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, sycl::half* y, int num_active, int hidden, int inter,
    const sycl::half* residual_add) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * 8 * SPLIT_K;
  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / Nvfp4G16Spec::kKBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int nt = 0;
        esimd::simd<float, kTileN> sum;
        if (moe_nvfp4_down_compute_reduce<SPLIT_K>(
                item, num_k_blocks, num_n_tiles, num_active, active_expert_ids,
                active_expert_weights, experts_global_scales, x_mid, inter, experts_qw,
                expert_qw_stride, experts_sc, expert_sc_stride, nt, sum)) {
          if (residual_add != nullptr) {
            sum += esimd::simd<float, kTileN>(
                esimd::block_load<sycl::half, kTileN>(residual_add + nt * kTileN, kNvActProps));
          }
          esimd::block_store<sycl::half, kTileN>(
              y + nt * kTileN, esimd::simd<sycl::half, kTileN>(sum), kNvStoreProps);
        }
      });
}

template <int SPLIT_K>
inline sycl::event launch_moe_nvfp4_down_sconv_res_impl(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  static_assert(SPLIT_K == 1 || SPLIT_K == 2 || SPLIT_K == 4);
  constexpr int kTileN = Nvfp4G16Spec::kTileN;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 2 : 1;
  constexpr int kLocal = kWgTiles * 8 * SPLIT_K;
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_blocks = inter / Nvfp4G16Spec::kKBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        int nt = 0;
        esimd::simd<float, kTileN> sum;
        if (!moe_nvfp4_down_compute_reduce<SPLIT_K>(
                item, num_k_blocks, num_n_tiles, num_active, active_expert_ids,
                active_expert_weights, experts_global_scales, x_mid, inter, experts_qw,
                expert_qw_stride, experts_sc, expert_sc_stride, nt, sum)) {
          return;
        }
        const int c = nt * kTileN;
        const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
        const esimd::simd<sycl::half, kTileN> cur_h = sum;
        const esimd::simd<float, kTileN> cur = cur_h;
        esimd::simd<float, kTileN> h_taps[3];
#pragma unroll
        for (int lag = 1; lag <= 3; ++lag) {
          h_taps[lag - 1] =
              (p >= lag)
                  ? esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
                        ring + static_cast<size_t>((p - lag) & 15) * hidden + c, kNvActProps))
                  : esimd::simd<float, kTileN>(0.0f);
        }
        esimd::block_store<sycl::half, kTileN>(ring + static_cast<size_t>(p & 15) * hidden + c,
                                               cur_h, kNvStoreProps);

        esimd::simd<float, kTileN> conv =
            esimd::block_load<float, kTileN>(w_static + c, kNvActProps) * cur + cur;
#pragma unroll
        for (int lag = 1; lag <= 3; ++lag) {
          conv += esimd::block_load<float, kTileN>(w_static + static_cast<size_t>(lag * hidden) + c,
                                                   kNvActProps) *
                  h_taps[lag - 1];
        }
        esimd::simd<float, kTileN> y = conv * kInvSqrt5;
        if (res_in != nullptr) {
          y += esimd::simd<float, kTileN>(
              esimd::block_load<sycl::half, kTileN>(res_in + c, kNvActProps));
        }
        esimd::block_store<sycl::half, kTileN>(out + c, esimd::simd<sycl::half, kTileN>(y),
                                               kNvStoreProps);
      });
}

template <bool SOFTCAP>
inline sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped_xmx(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {
  constexpr int kLocal = 16;
  const int num_tiles = inter / Nvfp4G16Spec::kTileN;
  const int wgs_per_group = (num_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = hidden / Nvfp4G16Spec::kKBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(2 * inter, hidden);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          if constexpr (SOFTCAP) {
                            moe_nvfp4_grouped_xmx_body<true, true>(
                                item, wgs_per_group, group_slots, group_tok_cnt, num_tiles,
                                experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                                experts_global_scales, num_k_blocks, group_tok_ids, group_stride,
                                group_pair_ids, nullptr, hidden, x, gate_cap, up_cap, out_mid,
                                inter);
                          } else {
                            moe_nvfp4_grouped_xmx_body<true, false>(
                                item, wgs_per_group, group_slots, group_tok_cnt, num_tiles,
                                experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                                experts_global_scales, num_k_blocks, group_tok_ids, group_stride,
                                group_pair_ids, nullptr, hidden, x, 0.0f, 0.0f, out_mid, inter);
                          }
                        });
}

inline sycl::event launch_moe_nvfp4_down_grouped_xmx_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  constexpr int kLocal = 16;
  const int num_n_tiles = hidden / Nvfp4G16Spec::kTileN;
  const int wgs_per_group = (num_n_tiles + kLocal - 1) / kLocal;
  const int num_wgs = num_groups * wgs_per_group;
  const int num_k_blocks = inter / Nvfp4G16Spec::kKBlock;
  const size_t expert_qw_stride = Nvfp4G16Spec::qweight_u32_count(hidden, inter);
  const size_t expert_sc_stride = Nvfp4G16Spec::scale_u8_count(hidden, inter);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          moe_nvfp4_grouped_xmx_body<false, false>(
                              item, wgs_per_group, group_slots, group_tok_cnt, num_n_tiles,
                              experts_qw, expert_qw_stride, experts_sc, expert_sc_stride,
                              experts_global_scales, num_k_blocks, group_pair_ids, group_stride,
                              group_pair_ids, group_tok_wts, inter, x_mid, 0.0f, 0.0f,
                              pair_out_half, hidden);
                        });
}

namespace {

int select_nvfp4_split_k(int n, int k, int max_sk) {
  const int num_n_tiles = n / Nvfp4G16Spec::kTileN;
  const int num_k_blocks = k / Nvfp4G16Spec::kKBlock;
  int sk = (num_n_tiles < 128) ? 16 : (num_n_tiles < 256 ? 8 : (num_n_tiles < 512 ? 4 : 2));
  if (sk > max_sk) sk = max_sk;
  while (sk > 1 && num_k_blocks < sk) sk /= 2;
  return sk;
}

int select_moe_down_sk(int inter, int split_k) {
  const int num_kb = inter / Nvfp4G16Spec::kKBlock;
  int sk = (split_k <= 0) ? ((num_kb % 2 == 0) ? 2 : 1) : split_k;
  if (sk > 4) sk = 4;
  while (sk > 1 && num_kb < sk) sk /= 2;
  return sk;
}

template <int... Ks, typename Fn>
inline sycl::event dispatch_int(int val, Fn&& fn) {
  sycl::event ev;
  bool matched = false;
  (void)((!matched && val == Ks ? (ev = fn(std::integral_constant<int, Ks>{}), matched = true)
                                : false) ||
         ...);
  if (!matched) {
    constexpr int kLast = (Ks, ...);
    ev = fn(std::integral_constant<int, kLast>{});
  }
  return ev;
}

}  // namespace

sycl::event launch_nvfp4_linear(sycl::queue& q, const sycl::half* x, const uint32_t* qweight,
                                const uint8_t* scales, float global_scale, sycl::half* y, int m,
                                int n, int k, const sycl::half* residual_add) {
  if (m == 1) {
    return dispatch_int<1, 2, 4, 8, 16>(select_nvfp4_split_k(n, k, 16), [&](auto sk) {
      return launch_nvfp4_gemv_slm<decltype(sk)::value>(q, x, qweight, scales, global_scale, y, n,
                                                        k, residual_add);
    });
  }
  if (m <= 8) {
    const int sk = select_nvfp4_split_k(n, k, 8);
    return dispatch_int<2, 3, 4, 5, 6, 7, 8>(m, [&](auto mb) {
      return dispatch_int<1, 2, 4, 8>(sk, [&](auto sk_t) {
        return launch_nvfp4_dpas_verify_slm<decltype(mb)::value, decltype(sk_t)::value>(
            q, x, qweight, scales, global_scale, y, n, k, residual_add);
      });
    });
  }
  return launch_nvfp4_dpas_prefill(q, x, qweight, scales, global_scale, y, m, n, k, residual_add);
}

sycl::event launch_moe_nvfp4_gate_up_swiglu(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* experts_qw, const uint8_t* experts_sc,
                                            const float* experts_global_scales,
                                            const int32_t* active_expert_ids, sycl::half* out_mid,
                                            int num_active, int inter, int hidden, float gate_cap,
                                            float up_cap, int split_k) {
  const int num_kb = hidden / Nvfp4G16Spec::kKBlock;
  int sk = (split_k <= 0) ? ((num_kb % 8 == 0) ? 8 : ((num_kb % 4 == 0) ? 4 : 1)) : split_k;
  if (sk > 8) sk = 8;
  if (sk != 1 && sk != 4 && sk != 8) sk = (sk >= 4) ? 4 : 1;
  while (sk > 1 && num_kb < sk) sk = (sk == 8) ? 4 : 1;

  auto call = [&](auto sc_tag) {
    return dispatch_int<8, 4, 1>(sk, [&](auto sk_tag) {
      return launch_moe_nvfp4_gate_up_swiglu_impl<decltype(sk_tag)::value, decltype(sc_tag)::value>(
          q, x, experts_qw, experts_sc, experts_global_scales, active_expert_ids, out_mid,
          num_active, inter, hidden, gate_cap, up_cap);
    });
  };
  return ((gate_cap > 0.0f) || (up_cap > 0.0f)) ? call(std::true_type{}) : call(std::false_type{});
}

sycl::event launch_moe_nvfp4_down_accum(sycl::queue& q, const sycl::half* x_mid,
                                        const uint32_t* experts_qw, const uint8_t* experts_sc,
                                        const float* experts_global_scales,
                                        const int32_t* active_expert_ids,
                                        const float* active_expert_weights, sycl::half* y,
                                        int num_active, int hidden, int inter,
                                        const sycl::half* residual_add, int split_k) {
  return dispatch_int<4, 2, 1>(select_moe_down_sk(inter, split_k), [&](auto sk_tag) {
    return launch_moe_nvfp4_down_accum_impl<decltype(sk_tag)::value>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, y, num_active, hidden, inter, residual_add);
  });
}

sycl::event launch_moe_nvfp4_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev, int split_k) {
  return dispatch_int<4, 2, 1>(select_moe_down_sk(inter, split_k), [&](auto sk_tag) {
    return launch_moe_nvfp4_down_sconv_res_impl<decltype(sk_tag)::value>(
        q, x_mid, experts_qw, experts_sc, experts_global_scales, active_expert_ids,
        active_expert_weights, w_static, ring, res_in, out, num_active, hidden, inter, pos_imm,
        pos_dev);
  });
}

sycl::event launch_moe_nvfp4_gate_up_swiglu_grouped(
    sycl::queue& q, const sycl::half* x, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_tok_ids, const int32_t* group_pair_ids, sycl::half* out_mid,
    int num_groups, int group_stride, int inter, int hidden, float gate_cap, float up_cap) {
  return ((gate_cap > 0.0f) || (up_cap > 0.0f))
             ? launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<true>(
                   q, x, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
                   group_tok_ids, group_pair_ids, out_mid, num_groups, group_stride, inter, hidden,
                   gate_cap, up_cap)
             : launch_moe_nvfp4_gate_up_swiglu_grouped_xmx<false>(
                   q, x, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
                   group_tok_ids, group_pair_ids, out_mid, num_groups, group_stride, inter, hidden,
                   gate_cap, up_cap);
}

sycl::event launch_moe_nvfp4_down_grouped_stage1(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw, const uint8_t* experts_sc,
    const float* experts_global_scales, const int32_t* group_slots, const int32_t* group_tok_cnt,
    const int32_t* group_pair_ids, const float* group_tok_wts, sycl::half* pair_out_half,
    int num_groups, int group_stride, int hidden, int inter) {
  return launch_moe_nvfp4_down_grouped_xmx_stage1(
      q, x_mid, experts_qw, experts_sc, experts_global_scales, group_slots, group_tok_cnt,
      group_pair_ids, group_tok_wts, pair_out_half, num_groups, group_stride, hidden, inter);
}

}  // namespace xedeek::kernels
