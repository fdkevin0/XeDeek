#pragma once

// Shared 32-thread 4-pass 8-bit IEEE-754 FP32 Radix-Select primitive (SLM-backed).
// Used by QSA block-compressed indexer and NemoChonk DSA token indexer.

#include <bit>
#include <cstdint>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>

#include "kernels/esimd_abi_types.hpp"

namespace xedeek::kernels::radix_detail {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr int kRadixThreads = 32;
inline constexpr uint32_t kRadixHistBytes = 256u * kRadixThreads * sizeof(uint32_t);  // 32,768 B
inline constexpr uint32_t kRadixBinTotOff = kRadixHistBytes;                          //  1,024 B
inline constexpr uint32_t kRadixMetaOff = kRadixBinTotOff + 256u * sizeof(uint32_t);
inline constexpr uint32_t kRadixSlmBytes = kRadixMetaOff + 128u * sizeof(uint32_t);

// Order-preserving IEEE-754 float32 -> uint32_t mapping (higher finite float -> higher u32).
ESIMD_INLINE uint32_t float_to_ordered_u32(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

// Vectorized 16-lane IEEE-754 float32 -> ordered uint32_t conversion.
ESIMD_INLINE esimd::simd<uint32_t, 16> float16_to_ordered_u32(esimd::simd<float, 16> sv) {
  const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
  const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
  esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
  keys.merge(~uv, neg);
  return keys;
}

// Runs exact 4-pass 8-bit FP32 radix-select for `top_k` largest items in `scores[0..n_items)`
// and computes each thread's contiguous slice `[b_start, b_end)`, `thresh_key`, `my_gt_off`,
// `eq_before`, and `my_eq_budget` for deterministic ascending emission.
template <typename LoadProps>
ESIMD_INLINE void radix_select_f32_32t(int tid, const float* scores, int n_items, int top_k,
                                       LoadProps load_props, uint32_t& thresh_key, int& b_start,
                                       int& b_end, uint32_t& my_gt_off, uint32_t& eq_before,
                                       uint32_t& my_eq_budget) {
  if (tid == 0) {
    esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 0u, 0u);  // prefix_val
    esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 4u, 0u);  // prefix_mask
    esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 8u, static_cast<uint32_t>(top_k));
    esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 12u, 0u);  // caller scratch (last_block_sel)
    esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 16u, 0u);  // early_done
  }
  esimd::barrier();

  const esimd::simd<uint32_t, 32> zero32 = 0u;
  for (int pass = 0; pass < 4; ++pass) {
    if (pass > 0 && esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 16u) != 0u) break;
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix_val = esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 0u);
    const uint32_t prefix_mask = esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 4u);

    const int bin_start = tid * 8;
    for (int b = bin_start; b < bin_start + 8; ++b) {
      esimd::slm_block_store<uint32_t, 32>(static_cast<uint32_t>(b) * 128u, zero32);
    }
    esimd::barrier();

    const int n_vec = (n_items / 16) * 16;
    for (int base = tid * 16; base < n_vec; base += kRadixThreads * 16) {
      const auto sv = esimd::block_load<float, 16>(scores + base, load_props);
      const auto keys = float16_to_ordered_u32(sv);
      uint32_t mask = esimd::pack_mask((keys & prefix_mask) == prefix_val);
      while (mask != 0u) {
        const int lane = __builtin_ctz(mask);
        mask &= (mask - 1u);
        const uint32_t bin = (static_cast<uint32_t>(keys[lane]) >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        esimd::slm_scalar_store<uint32_t>(addr, esimd::slm_scalar_load<uint32_t>(addr) + 1u);
      }
    }
    for (int i = n_vec + tid; i < n_items; i += kRadixThreads) {
      const uint32_t key = float_to_ordered_u32(scores[i]);
      if ((key & prefix_mask) == prefix_val) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        esimd::slm_scalar_store<uint32_t>(addr, esimd::slm_scalar_load<uint32_t>(addr) + 1u);
      }
    }
    esimd::barrier();

    esimd::simd<uint32_t, 8> my_bins;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t b = static_cast<uint32_t>(bin_start + j);
      my_bins[j] =
          esimd::reduce<uint32_t>(esimd::slm_block_load<uint32_t, 32>(b * 128u), std::plus<>{});
    }
    esimd::slm_block_store<uint32_t, 8>(kRadixBinTotOff + static_cast<uint32_t>(tid) * 32u,
                                        my_bins);
    esimd::barrier();

    if (tid == 0) {
      uint32_t rem_k = esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 8u);
      uint32_t chosen_bin = 0u;
      uint32_t chosen_cnt = 0u;
      for (int g = 15; g >= 0; --g) {
        const auto chunk16 =
            esimd::slm_block_load<uint32_t, 16>(kRadixBinTotOff + static_cast<uint32_t>(g) * 64u);
        const uint32_t grp_sum = esimd::reduce<uint32_t>(chunk16, std::plus<>{});
        if (grp_sum >= rem_k) {
          for (int lane = 15; lane >= 0; --lane) {
            const uint32_t c = static_cast<uint32_t>(chunk16[lane]);
            if (c >= rem_k) {
              chosen_bin = static_cast<uint32_t>(g * 16 + lane);
              chosen_cnt = c;
              break;
            }
            rem_k -= c;
          }
          break;
        }
        rem_k -= grp_sum;
      }
      esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 0u, prefix_val | (chosen_bin << shift));
      esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 4u, prefix_mask | (0xFFu << shift));
      esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 8u, rem_k);
      if (chosen_cnt == rem_k) {
        esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + 16u, 1u);
      }
    }
    esimd::barrier();
  }

  thresh_key = esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 0u);
  const uint32_t rem_eq = esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + 8u);
  const int chunk = (n_items + kRadixThreads - 1) / kRadixThreads;
  b_start = tid * chunk;
  b_end = (b_start + chunk < n_items) ? (b_start + chunk) : n_items;

  uint32_t my_gt = 0u;
  uint32_t my_eq = 0u;
  int i = b_start;
  for (; i + 16 <= b_end; i += 16) {
    const auto keys = float16_to_ordered_u32(esimd::block_load<float, 16>(scores + i, load_props));
    my_gt += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys > thresh_key)));
    my_eq += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys == thresh_key)));
  }
  for (; i < b_end; ++i) {
    const uint32_t key = float_to_ordered_u32(scores[i]);
    if (key > thresh_key) {
      ++my_gt;
    } else if (key == thresh_key) {
      ++my_eq;
    }
  }
  esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + static_cast<uint32_t>(16 + tid) * 4u, my_gt);
  esimd::slm_scalar_store<uint32_t>(kRadixMetaOff + static_cast<uint32_t>(48 + tid) * 4u, my_eq);
  esimd::barrier();

  if (tid == 0) {
    const auto g_vec = esimd::slm_block_load<uint32_t, 32>(kRadixMetaOff + 16u * 4u);
    const auto e_vec = esimd::slm_block_load<uint32_t, 32>(kRadixMetaOff + 48u * 4u);
    esimd::simd<uint32_t, 32> g_off, e_off;
    uint32_t gt_acc = 0u, eq_acc = 0u;
#pragma unroll
    for (int t = 0; t < kRadixThreads; ++t) {
      g_off[t] = gt_acc;
      e_off[t] = eq_acc;
      gt_acc += static_cast<uint32_t>(g_vec[t]);
      eq_acc += static_cast<uint32_t>(e_vec[t]);
    }
    esimd::slm_block_store<uint32_t, 32>(kRadixMetaOff + 80u * 4u, g_off);
    esimd::slm_block_store<uint32_t, 32>(kRadixMetaOff + 16u * 4u, e_off);
  }
  esimd::barrier();

  my_gt_off =
      esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + static_cast<uint32_t>(80 + tid) * 4u);
  const uint32_t my_eq_off =
      esimd::slm_scalar_load<uint32_t>(kRadixMetaOff + static_cast<uint32_t>(16 + tid) * 4u);
  eq_before = (my_eq_off < rem_eq) ? my_eq_off : rem_eq;
  my_eq_budget =
      (my_eq_off < rem_eq) ? (((rem_eq - my_eq_off) < my_eq) ? (rem_eq - my_eq_off) : my_eq) : 0u;
}

}  // namespace xedeek::kernels::radix_detail
