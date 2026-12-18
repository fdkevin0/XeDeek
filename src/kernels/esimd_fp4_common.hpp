#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels::fp4 {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

inline constexpr auto kActProps = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreWb32;
inline constexpr auto kWeightStreamProps = xedeek::esimd_lsc::kLoadStream64;
inline constexpr auto kWeightUncachedProps = xedeek::esimd_lsc::kLoadUncached64;

// Bit-exact branchless E2M1 nibble (low 4 bits of uint16_t) -> FP16 (SIMD32).
ESIMD_INLINE esimd::simd<sycl::half, 32> decode_e2m1_nib32_to_f16(esimd::simd<uint16_t, 32> nib) {
  esimd::simd<uint16_t, 32> m = nib & uint16_t(0x0007u);
  esimd::simd<uint16_t, 32> mag = (m << 9) + uint16_t(0x3800u);
  esimd::simd<uint16_t, 32> sub_mag = (uint16_t(0u) - m) & uint16_t(0x3800u);
  mag.merge(sub_mag, m < uint16_t(2u));
  esimd::simd<uint16_t, 32> bits = mag | ((nib << 12) & uint16_t(0x8000u));
  return bits.bit_cast_view<sycl::half>();
}

// Unscaled 16-element K-group E2M1 dot product across 16 output channels.
ESIMD_INLINE esimd::simd<float, 16> fp4_g16_unscaled_dot16(esimd::simd<uint32_t, 16> w_sub0,
                                                           esimd::simd<uint32_t, 16> w_sub1,
                                                           const esimd::simd<float, 16>& xf) {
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
  return acc0 + acc1;
}

template <bool kScaled>
ESIMD_INLINE void unpack_fp4_g16_to_vnni(esimd::simd<uint32_t, 32> w32,
                                         const esimd::simd<sycl::half, 16>& scale_h,
                                         esimd::simd<sycl::half, 128>& B0,
                                         esimd::simd<sycl::half, 128>& B1) {
  esimd::simd<sycl::half, 32> scale_pair;
  if constexpr (kScaled) {
    scale_pair.select<16, 2>(0) = scale_h;
    scale_pair.select<16, 2>(1) = scale_h;
  }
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
        auto pair = decode_e2m1_nib32_to_f16(nib);
        if constexpr (kScaled) pair *= scale_pair;
        auto p_u32 = pair.bit_cast_view<uint32_t>();
        B0_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(0);
        B1_u32.select<8, 1>((d0 + byte) * 8) = p_u32.select<8, 1>(8);
      }
    }
  }
  B0 = B0_u32.bit_cast_view<sycl::half>();
  B1 = B1_u32.bit_cast_view<sycl::half>();
}

ESIMD_INLINE void slm_stage_a_8x64(const sycl::half* src_mat, int32_t row_id, int k_dim, int kb,
                                   int a_col_off, int g_base, int a_row_rel) {
  auto a32 = esimd::block_load<sycl::half, 32>(
      src_mat + static_cast<size_t>(row_id) * k_dim + static_cast<size_t>(kb) * 64u + a_col_off,
      kActProps);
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

template <typename Trait, bool kIsGateUp, bool kSoftcap>
ESIMD_INLINE void moe_fp4_grouped_xmx_body(
    sycl::nd_item<1> item, int wgs_per_group, const int32_t* group_slots,
    const int32_t* group_tok_cnt, int num_tiles, const uint32_t* experts_qw,
    size_t expert_qw_stride, const uint8_t* experts_sc, size_t expert_sc_stride,
    const float* experts_global_scales, int num_k_blocks, const int32_t* group_in_ids,
    int group_stride, const int32_t* group_pair_ids, const float* group_tok_wts,
    const sycl::half* experts_bias, size_t expert_bias_stride, int k_dim, const sycl::half* x_in,
    float p0, float p1, sycl::half* out_mat, int out_dim) {
  constexpr int kTileN = 16, kLocal = 16;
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
  float s2_0 = 1.0f, s2_1 = 1.0f;
  if constexpr (Trait::kHasGlobalScales) {
    s2_0 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 0u]
                     : experts_global_scales[static_cast<size_t>(slot)];
    s2_1 = kIsGateUp ? experts_global_scales[static_cast<size_t>(slot) * 2u + 1u] : 0.0f;
  }

  const size_t w_kb = static_cast<size_t>(num_k_blocks) * 128u;
  const size_t s_kb = static_cast<size_t>(num_k_blocks) * Trait::kScalesPerKb;
  const size_t w0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * w_kb;
  const size_t s0_base = static_cast<size_t>(kIsGateUp ? (2 * safe_nt) : safe_nt) * s_kb;
  const size_t w1_base = static_cast<size_t>(2 * safe_nt + 1) * w_kb;
  const size_t s1_base = static_cast<size_t>(2 * safe_nt + 1) * s_kb;

  const int32_t* g_in = group_in_ids + static_cast<size_t>(g) * group_stride;
  const int32_t* g_pairs = group_pair_ids + static_cast<size_t>(g) * group_stride;
  const float* g_wts =
      kIsGateUp ? nullptr : (group_tok_wts + static_cast<size_t>(g) * group_stride);
  const int a_row_rel = lid / 2, a_col_off = (lid & 1) * 32, g_base = (lid & 1) * 2;

  esimd::simd<float, kTileN> bias0 = 0.0f, bias1 = 0.0f;
  if constexpr (Trait::kHasBias) {
    if (valid_nt && experts_bias != nullptr) {
      const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
      if constexpr (kIsGateUp) {
        bias0 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt) * kTileN,
                                                      kActProps);
        bias1 = esimd::block_load<sycl::half, kTileN>(eb + static_cast<size_t>(2 * nt + 1) * kTileN,
                                                      kActProps);
      } else {
        bias0 = esimd::block_load<sycl::half, kTileN>(eb + nt * kTileN, kActProps);
      }
    }
  }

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
        const size_t kb_s = static_cast<size_t>(kb) * Trait::kScalesPerKb;
        Trait::template dpas_kblk64<kIsGateUp>(slot_qw + w0_base + kb_w, slot_sc + s0_base + kb_s,
                                               slot_qw + w1_base + kb_w, slot_sc + s1_base + kb_s,
                                               c0_0, c0_1, c1_0, c1_1);
      }
      esimd::barrier();
    }
    if (valid_nt) {
      for (int r = 0; r < valid_m; ++r) {
        esimd::simd<float, kTileN> v0;
        v0.select<8, 1>(0) = c0_0.select<8, 1>(r * 8);
        v0.select<8, 1>(8) = c0_1.select<8, 1>(r * 8);
        if constexpr (Trait::kHasBias) v0 += bias0;
        const int32_t pid = g_pairs[tok_base + r];
        esimd::simd<float, kTileN> out_v;
        if constexpr (kIsGateUp) {
          esimd::simd<float, kTileN> v1;
          v1.select<8, 1>(0) = c1_0.select<8, 1>(r * 8);
          v1.select<8, 1>(8) = c1_1.select<8, 1>(r * 8);
          if constexpr (Trait::kHasBias) v1 += bias1;
          if constexpr (Trait::kHasGlobalScales) {
            v0 *= s2_0;
            v1 *= s2_1;
          }
          out_v = Trait::template swiglu<kSoftcap>(v0, v1, p0, p1);
        } else {
          out_v = v0 * (g_wts[tok_base + r] * s2_0);
        }
        esimd::block_store<sycl::half, kTileN>(
            out_mat + static_cast<size_t>(pid) * out_dim + nt * kTileN,
            esimd::simd<sycl::half, kTileN>(out_v), kStoreProps);
      }
    }
  }
}

template <typename Trait, int SPLIT_K, int kWgTiles, bool kSoftcap>
ESIMD_INLINE void moe_fp4_gate_up_swiglu_body(sycl::nd_item<1> item, int total_tiles, int num_tiles,
                                              int num_k_blocks, const int32_t* active_expert_ids,
                                              const uint32_t* experts_qw, size_t expert_qw_stride,
                                              const uint8_t* experts_sc, size_t expert_sc_stride,
                                              const float* experts_global_scales,
                                              const sycl::half* experts_bias,
                                              size_t expert_bias_stride, const sycl::half* x,
                                              int inter, float p0, float p1, sycl::half* out_mid) {
  constexpr int kTileN = 16, kBlock = 64, kLocal = kWgTiles * SPLIT_K;
  if constexpr (SPLIT_K > 1) {
    esimd::slm_init<static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float))>();
  }
  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_t = lid / SPLIT_K, s = lid % SPLIT_K;
  const int tile_idx = wg_id * kWgTiles + local_t;
  const bool valid_tile = (tile_idx < total_tiles);
  const int expert_idx = valid_tile ? (tile_idx / num_tiles) : 0;
  const int nt = valid_tile ? (tile_idx % num_tiles) : 0;
  const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;
  const int kb_begin = (s * num_k_blocks) / SPLIT_K;
  const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;

  esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;
  if (valid_tile && slot >= 0 && kb_begin < kb_end) {
    const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
    const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
    const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_blocks * 128u;
    const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * 128u;
    const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_blocks * Trait::kScalesPerKb;
    const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_blocks * Trait::kScalesPerKb;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
      auto x_h = esimd::block_load<sycl::half, 64>(x + static_cast<size_t>(kb) * kBlock, kActProps);
      gate_acc += Trait::kblk64_dot16_uncached(
          slot_qw + gate_w_base + static_cast<size_t>(kb) * 128u,
          slot_sc + gate_s_base + static_cast<size_t>(kb) * Trait::kScalesPerKb, x_h);
      up_acc += Trait::kblk64_dot16_uncached(
          slot_qw + up_w_base + static_cast<size_t>(kb) * 128u,
          slot_sc + up_s_base + static_cast<size_t>(kb) * Trait::kScalesPerKb, x_h);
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
      up_acc +=
          esimd::slm_block_load<float, kTileN>(base_off + static_cast<uint32_t>(k_s) * 128u + 64u);
    }
  }
  if (valid_tile && slot >= 0) {
    if constexpr (Trait::kHasBias) {
      if (experts_bias != nullptr) {
        const sycl::half* eb = experts_bias + static_cast<size_t>(slot) * expert_bias_stride;
        gate_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
            eb + static_cast<size_t>(2 * nt) * kTileN, kActProps));
        up_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
            eb + static_cast<size_t>(2 * nt + 1) * kTileN, kActProps));
      }
    }
    if constexpr (Trait::kHasGlobalScales) {
      gate_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 0u];
      up_acc *= experts_global_scales[static_cast<size_t>(slot) * 2u + 1u];
    }
    const auto act = Trait::template swiglu<kSoftcap>(gate_acc, up_acc, p0, p1);
    esimd::block_store<sycl::half, kTileN>(
        out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN,
        esimd::simd<sycl::half, kTileN>(act), kStoreProps);
  }
}

template <typename Trait, int SPLIT_K, int kExpertThreads, int kWgTiles>
ESIMD_INLINE bool moe_fp4_down_compute_reduce(
    sycl::nd_item<1> item, int num_k_blocks, int num_n_tiles, int num_active,
    const int32_t* active_expert_ids, const float* active_expert_weights,
    const float* experts_global_scales, const sycl::half* experts_bias, int hidden,
    const sycl::half* x_mid, int inter, const uint32_t* experts_qw, size_t expert_qw_stride,
    const uint8_t* experts_sc, size_t expert_sc_stride, int& nt_out,
    esimd::simd<float, 16>& sum_out) {
  constexpr int kTileN = 16, kBlock = 64;
  constexpr int kThreadsPerTile = kExpertThreads * SPLIT_K;
  constexpr int kLocal = kWgTiles * kThreadsPerTile;
  esimd::slm_init<static_cast<uint32_t>(kLocal * kTileN * sizeof(float))>();

  const int wg_id = static_cast<int>(item.get_group(0));
  const int lid = static_cast<int>(item.get_local_id(0));
  const int local_nt = lid / kThreadsPerTile, rem = lid % kThreadsPerTile;
  const int e_lane = rem / SPLIT_K, s = rem % SPLIT_K;
  const int nt = wg_id * kWgTiles + local_nt;
  nt_out = nt;

  const int kb_begin = (s * num_k_blocks) / SPLIT_K;
  const int kb_end = ((s + 1) * num_k_blocks) / SPLIT_K;
  esimd::simd<float, kTileN> accum = 0.0f;
  if (nt < num_n_tiles && kb_begin < kb_end) {
    const size_t tile_w_base = static_cast<size_t>(nt) * num_k_blocks * 128u;
    const size_t tile_s_base = static_cast<size_t>(nt) * num_k_blocks * Trait::kScalesPerKb;
    for (int a = e_lane; a < num_active; a += kExpertThreads) {
      const int32_t slot = active_expert_ids[a];
      if (slot < 0) continue;
      const float eff_wt =
          Trait::kHasGlobalScales
              ? (active_expert_weights[a] * experts_global_scales[static_cast<size_t>(slot)])
              : active_expert_weights[a];
      const sycl::half* xm_a = x_mid + static_cast<size_t>(a) * inter;
      const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
      const uint8_t* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
      esimd::simd<float, kTileN> e_acc = 0.0f;
      for (int kb = kb_begin; kb < kb_end; ++kb) {
        auto x_h =
            esimd::block_load<sycl::half, 64>(xm_a + static_cast<size_t>(kb) * kBlock, kActProps);
        e_acc += Trait::kblk64_dot16_uncached(
            slot_qw + tile_w_base + static_cast<size_t>(kb) * 128u,
            slot_sc + tile_s_base + static_cast<size_t>(kb) * Trait::kScalesPerKb, x_h);
      }
      if constexpr (Trait::kHasBias) {
        if (s == 0 && experts_bias != nullptr) {
          e_acc += esimd::simd<float, kTileN>(esimd::block_load<sycl::half, kTileN>(
              experts_bias + static_cast<size_t>(slot) * hidden + nt * kTileN, kActProps));
        }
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

}  // namespace xedeek::kernels::fp4
