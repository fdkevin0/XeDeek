#pragma once

// QSA Indexer Q/K preparation and FP32 scoring + exact GPU radix Top-K kernels.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"
#include "kernels/esimd_quant_primitives.hpp"

namespace xedeek {

struct QsaIndexerParams {
  int num_q_heads = 4;
  int head_dim = 128;
  int compress = 4;
  int budget = 2048;
  int kv_len = 0;
  int max_blocks = 0;
  float scale = 0.0883883476f;
  bool use_relu = true;
};

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kQsaIdxHeadDim = 128;
constexpr int kQsaIdxQHeads = 4;
constexpr int kQsaIdxChunk = 32;

// Order-preserving IEEE-754 float32 -> uint32_t mapping for exact radix-select.
// Higher finite float32 maps strictly to higher uint32_t.
ESIMD_INLINE uint32_t float_to_ordered_u32(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

}  // namespace

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Kernel 3: FP32 QSA Indexer Scoring + Exact GPU Radix Top-K (0 GRF spill)
// ---------------------------------------------------------------------------
namespace {

ESIMD_INLINE float qsa_score_block_kvecs(const float* q_row,
                                         const esimd::simd<float, kQsaIdxChunk>& k0,
                                         const esimd::simd<float, kQsaIdxChunk>& k1,
                                         const esimd::simd<float, kQsaIdxChunk>& k2,
                                         const esimd::simd<float, kQsaIdxChunk>& k3,
                                         const esimd::simd<float, 4>& hw, bool has_hw, float scale,
                                         bool use_relu) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  esimd::simd<float, 4> s;
#pragma unroll
  for (int h = 0; h < kQsaIdxQHeads; ++h) {
    const float* qh = q_row + static_cast<size_t>(h) * kQsaIdxHeadDim;
    const esimd::simd<float, kQsaIdxChunk> d =
        k0 * esimd::block_load<float, kQsaIdxChunk>(qh + 0, kLoadProps) +
        k1 * esimd::block_load<float, kQsaIdxChunk>(qh + 32, kLoadProps) +
        k2 * esimd::block_load<float, kQsaIdxChunk>(qh + 64, kLoadProps) +
        k3 * esimd::block_load<float, kQsaIdxChunk>(qh + 96, kLoadProps);
    float sh = esimd::reduce<float>(d, std::plus<>{}) * scale;
    if (use_relu && sh < 0.0f) sh = 0.0f;
    if (has_hw) sh *= static_cast<float>(hw[h]);
    s[h] = sh;
  }
  return esimd::reduce<float>(s, std::plus<>{});
}

ESIMD_INLINE float qsa_score_block(const float* q_row, const float* k_row,
                                   const float* head_weights, float scale, bool use_relu) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kHwProps = xedeek::esimd_lsc::kLoadCached4;
  const bool has_hw = (head_weights != nullptr);
  const esimd::simd<float, 4> hw =
      has_hw ? esimd::block_load<float, 4>(head_weights, kHwProps) : esimd::simd<float, 4>(1.0f);
  return qsa_score_block_kvecs(q_row, esimd::block_load<float, kQsaIdxChunk>(k_row + 0, kLoadProps),
                               esimd::block_load<float, kQsaIdxChunk>(k_row + 32, kLoadProps),
                               esimd::block_load<float, kQsaIdxChunk>(k_row + 64, kLoadProps),
                               esimd::block_load<float, kQsaIdxChunk>(k_row + 96, kLoadProps), hw,
                               has_hw, scale, use_relu);
}

template <bool kForceCurTok>
ESIMD_INLINE int qsa_radix_select_row(int tid, int n_kv, int n_bid, int compress, int budget,
                                      const float* scores_scratch, int32_t* out_indices) {
  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);  // 32,768 B
  constexpr uint32_t kBinTotOff = kHistBytes;                               // 1,024 B
  constexpr uint32_t kMetaOff = kBinTotOff + 256u * sizeof(uint32_t);       // 512 B

  if (n_kv <= budget) {
    for (int i = tid; i < n_kv; i += kRadixThreads) {
      out_indices[i] = i;
    }
    return n_kv;
  }

  int top_blocks = (budget + compress - 1) / compress;
  if (top_blocks > n_bid) top_blocks = n_bid;

  if (tid == 0) {
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, 0u);  // prefix_val
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, 0u);  // prefix_mask
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, static_cast<uint32_t>(top_blocks));
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 12u, 0u);  // last_block_sel
    esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 0u);  // early_done
  }
  esimd::barrier();

  constexpr auto kScoreUnalignedProps = xedeek::esimd_lsc::kLoadCached4;
  constexpr auto kIdxStoreProps = xedeek::esimd_lsc::kAlign4;
  const esimd::simd<uint32_t, 32> zero32 = 0u;

  for (int pass = 0; pass < 4; ++pass) {
    if (pass > 0 && esimd::slm_scalar_load<uint32_t>(kMetaOff + 16u) != 0u) {
      break;
    }
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t prefix_val = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
    const uint32_t prefix_mask = esimd::slm_scalar_load<uint32_t>(kMetaOff + 4u);

    const int bin_start = tid * 8;
    for (int b = bin_start; b < bin_start + 8; ++b) {
      esimd::slm_block_store<uint32_t, 32>(static_cast<uint32_t>(b) * 128u, zero32);
    }
    esimd::barrier();

    const int n_vec = (n_bid / 16) * 16;
    for (int base = tid * 16; base < n_vec; base += kRadixThreads * 16) {
      esimd::simd<float, 16> sv =
          esimd::block_load<float, 16>(scores_scratch + base, kScoreUnalignedProps);
      const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
      const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
      esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
      keys.merge(~uv, neg);
      uint32_t m = esimd::pack_mask((keys & prefix_mask) == prefix_val);
      while (m != 0u) {
        const int lane = __builtin_ctz(m);
        m &= (m - 1u);
        const uint32_t key = keys[lane];
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        const uint32_t prev = esimd::slm_scalar_load<uint32_t>(addr);
        esimd::slm_scalar_store<uint32_t>(addr, prev + 1u);
      }
    }
    for (int i = n_vec + tid; i < n_bid; i += kRadixThreads) {
      const uint32_t key = float_to_ordered_u32(scores_scratch[i]);
      if ((key & prefix_mask) == prefix_val) {
        const uint32_t bin = (key >> shift) & 0xFFu;
        const uint32_t addr = (bin * 32u + static_cast<uint32_t>(tid)) * 4u;
        const uint32_t prev = esimd::slm_scalar_load<uint32_t>(addr);
        esimd::slm_scalar_store<uint32_t>(addr, prev + 1u);
      }
    }
    esimd::barrier();

    // Parallel 32-thread bin reduction: each thread reduces 8 bins (32x less serial latency).
    esimd::simd<uint32_t, 8> my_bins;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t b = static_cast<uint32_t>(bin_start + j);
      my_bins[j] =
          esimd::reduce<uint32_t>(esimd::slm_block_load<uint32_t, 32>(b * 128u), std::plus<>{});
    }
    esimd::slm_block_store<uint32_t, 8>(kBinTotOff + static_cast<uint32_t>(tid) * 32u, my_bins);
    esimd::barrier();

    if (tid == 0) {
      uint32_t rem_k = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);
      uint32_t chosen_bin = 0u;
      uint32_t chosen_cnt = 0u;
      for (int g = 15; g >= 0; --g) {
        const esimd::simd<uint32_t, 16> chunk16 =
            esimd::slm_block_load<uint32_t, 16>(kBinTotOff + static_cast<uint32_t>(g) * 64u);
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
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 0u, prefix_val | (chosen_bin << shift));
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 4u, prefix_mask | (0xFFu << shift));
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 8u, rem_k);
      if (chosen_cnt == rem_k) {
        esimd::slm_scalar_store<uint32_t>(kMetaOff + 16u, 1u);
      }
    }
    esimd::barrier();
  }

  const uint32_t thresh_key = esimd::slm_scalar_load<uint32_t>(kMetaOff + 0u);
  const uint32_t rem_eq = esimd::slm_scalar_load<uint32_t>(kMetaOff + 8u);

  const int chunk = (n_bid + kRadixThreads - 1) / kRadixThreads;
  const int b_start = tid * chunk;
  const int b_end = (b_start + chunk < n_bid) ? (b_start + chunk) : n_bid;

  uint32_t my_gt = 0u;
  uint32_t my_eq = 0u;
  int i = b_start;
  for (; i + 16 <= b_end; i += 16) {
    esimd::simd<float, 16> sv =
        esimd::block_load<float, 16>(scores_scratch + i, kScoreUnalignedProps);
    const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
    const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
    esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
    keys.merge(~uv, neg);
    my_gt += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys > thresh_key)));
    my_eq += static_cast<uint32_t>(__builtin_popcount(esimd::pack_mask(keys == thresh_key)));
  }
  for (; i < b_end; ++i) {
    const uint32_t key = float_to_ordered_u32(scores_scratch[i]);
    if (key > thresh_key) {
      ++my_gt;
    } else if (key == thresh_key) {
      ++my_eq;
    }
  }
  esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u, my_gt);
  esimd::slm_scalar_store<uint32_t>(kMetaOff + static_cast<uint32_t>(48 + tid) * 4u, my_eq);
  esimd::barrier();

  if (tid == 0) {
    const esimd::simd<uint32_t, 32> g_vec =
        esimd::slm_block_load<uint32_t, 32>(kMetaOff + 16u * 4u);
    const esimd::simd<uint32_t, 32> e_vec =
        esimd::slm_block_load<uint32_t, 32>(kMetaOff + 48u * 4u);
    esimd::simd<uint32_t, 32> g_off;
    esimd::simd<uint32_t, 32> e_off;
    uint32_t gt_acc = 0u;
    uint32_t eq_acc = 0u;
#pragma unroll
    for (int t = 0; t < kRadixThreads; ++t) {
      g_off[t] = gt_acc;
      e_off[t] = eq_acc;
      gt_acc += static_cast<uint32_t>(g_vec[t]);
      eq_acc += static_cast<uint32_t>(e_vec[t]);
    }
    esimd::slm_block_store<uint32_t, 32>(kMetaOff + 80u * 4u, g_off);
    esimd::slm_block_store<uint32_t, 32>(kMetaOff + 16u * 4u, e_off);
  }
  esimd::barrier();

  const uint32_t my_gt_off =
      esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(80 + tid) * 4u);
  const uint32_t my_eq_off =
      esimd::slm_scalar_load<uint32_t>(kMetaOff + static_cast<uint32_t>(16 + tid) * 4u);
  const uint32_t eq_before = (my_eq_off < rem_eq) ? my_eq_off : rem_eq;
  uint32_t my_eq_budget =
      (my_eq_off < rem_eq) ? (((rem_eq - my_eq_off) < my_eq) ? (rem_eq - my_eq_off) : my_eq) : 0u;

  int tok_out = static_cast<int>(my_gt_off + eq_before) * compress;
  auto emit_block = [&](int blk) SYCL_ESIMD_FUNCTION {
    if (blk == n_bid - 1) {
      esimd::slm_scalar_store<uint32_t>(kMetaOff + 12u, 1u);
    }
    const int tok_base = blk * compress;
    if (compress == 4 && tok_base + 4 <= n_kv && tok_out + 4 <= budget) {
      esimd::block_store<int32_t, 4>(out_indices + tok_out, esimd::simd<int32_t, 4>(tok_base, 1),
                                     kIdxStoreProps);
      tok_out += 4;
    } else {
      for (int c = 0; c < compress; ++c) {
        const int tok = tok_base + c;
        if (tok < n_kv && tok_out < budget) {
          out_indices[tok_out++] = tok;
        }
      }
    }
  };

  int j = b_start;
  for (; j + 16 <= b_end; j += 16) {
    esimd::simd<float, 16> sv =
        esimd::block_load<float, 16>(scores_scratch + j, kScoreUnalignedProps);
    const esimd::simd<uint32_t, 16> uv = sv.bit_cast_view<uint32_t>();
    const esimd::simd_mask<16> neg = (uv & 0x80000000u) != 0u;
    esimd::simd<uint32_t, 16> keys = uv ^ 0x80000000u;
    keys.merge(~uv, neg);
    const uint32_t gt_bits = esimd::pack_mask(keys > thresh_key);
    const uint32_t eq_bits = (my_eq_budget > 0u) ? esimd::pack_mask(keys == thresh_key) : 0u;
    uint32_t take_bits = gt_bits | eq_bits;
    while (take_bits != 0u) {
      const int lane = __builtin_ctz(take_bits);
      take_bits &= (take_bits - 1u);
      const uint32_t bit = 1u << lane;
      if ((gt_bits & bit) != 0u) {
        emit_block(j + lane);
      } else if (my_eq_budget > 0u) {
        --my_eq_budget;
        emit_block(j + lane);
      }
    }
  }
  for (; j < b_end; ++j) {
    const uint32_t key = float_to_ordered_u32(scores_scratch[j]);
    if (key > thresh_key) {
      emit_block(j);
    } else if (key == thresh_key && my_eq_budget > 0u) {
      --my_eq_budget;
      emit_block(j);
    }
  }
  esimd::barrier();

  if (tid != 0) return 0;

  const uint32_t last_sel = esimd::slm_scalar_load<uint32_t>(kMetaOff + 12u);
  const int tail_pad = (last_sel != 0u) ? (n_bid * compress - n_kv) : 0;
  int total_toks = top_blocks * compress - tail_pad;
  if (total_toks > budget) total_toks = budget;
  if constexpr (kForceCurTok) {
    const int cur_tok = n_kv - 1;
    if (total_toks <= 0) {
      out_indices[0] = cur_tok;
      total_toks = 1;
    } else if (out_indices[total_toks - 1] != cur_tok) {
      if (total_toks < budget) {
        out_indices[total_toks++] = cur_tok;
      } else {
        out_indices[budget - 1] = cur_tok;
      }
    }
  }
  return total_toks;
}

}  // namespace

sycl::event launch_qsa_indexer_score_topk(sycl::queue& q, const float* q_idx, const float* k_idx,
                                          const float* head_weights, float* scores_scratch,
                                          int32_t* out_indices, int32_t* out_count,
                                          const QsaIndexerParams& p, QsaStepBuffer* step_buf) {
  const int n_kv_imm = p.kv_len;
  const int n_bid_imm = (n_kv_imm + p.compress - 1) / p.compress;
  const int launch_blocks = (p.max_blocks > 0) ? p.max_blocks : n_bid_imm;
  const ::xedeek::QsaIndexerScoreTopkParams prm{
      q_idx,
      k_idx,
      nullptr,
      head_weights,
      scores_scratch,
      out_indices,
      out_count,
      step_buf,
      nullptr,
      1,
      0,
      n_kv_imm,
      n_bid_imm,
      p.compress,
      p.budget,
      0,
      0,
      p.use_relu ? 1u : 0u,
      p.scale,
  };

  // Stage 1: Score all compressed FP32 indexer keys [0 .. n_bid - 1].
  constexpr int kScoreLocal = 16;
  const int score_wgs = (launch_blocks + kScoreLocal - 1) / kScoreLocal;
  sycl::event score_ev =
      q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(score_wgs) * kScoreLocal),
                                       sycl::range<1>(kScoreLocal)),
                     [prm](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                       const auto* sb = static_cast<const QsaStepBuffer*>(prm.step_buf);
                       const int n_bid = (sb != nullptr) ? sb->n_bid : prm.n_bid_imm;
                       const int b = static_cast<int>(item.get_global_linear_id());
                       if (b >= n_bid) return;
                       const float* k_row = prm.k_idx + static_cast<size_t>(b) * kQsaIdxHeadDim;
                       prm.scores_scratch[b] = qsa_score_block(prm.q_idx, k_row, prm.head_weights,
                                                               prm.scale, prm.use_relu != 0u);
                     });

  // Stage 2: Exact 4-pass 8-bit FP32 Radix-Select + Ascending Compact & Expand.
  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);  // 32768
  constexpr uint32_t kSlmBytes = kHistBytes + (256u + 128u) * sizeof(uint32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kRadixThreads), sycl::range<1>(kRadixThreads)), score_ev,
      [prm](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int tid = static_cast<int>(item.get_local_id(0));
        auto* sb = static_cast<QsaStepBuffer*>(prm.step_buf);
        const int n_kv = (sb != nullptr) ? sb->n_kv : prm.kv_len_imm;
        const int n_bid = (sb != nullptr) ? sb->n_bid : prm.n_bid_imm;
        const int total_toks = qsa_radix_select_row<false>(
            tid, n_kv, n_bid, prm.compress, prm.budget, prm.scores_scratch, prm.out_indices);
        if (tid == 0) {
          if (prm.out_count != nullptr) prm.out_count[0] = total_toks;
          if (sb != nullptr) sb->width = total_toks;
        }
      });
}

sycl::event launch_qsa_indexer_score_topk_batched(sycl::queue& q, const float* q_idx,
                                                  const float* k_idx, const float* k_idx_causal,
                                                  const float* head_weights, float* scores_scratch,
                                                  int32_t* out_indices, int32_t* out_count, int m,
                                                  int score_stride, int out_stride,
                                                  int pos_start_imm, const int32_t* pos_start_dev,
                                                  const QsaIndexerParams& p) {
  const int max_kv_imm = pos_start_imm + m;
  const int max_bid_imm = (max_kv_imm + p.compress - 1) / p.compress;
  const int launch_blocks = (p.max_blocks > 0) ? p.max_blocks : max_bid_imm;
  const ::xedeek::QsaIndexerScoreTopkParams prm{
      q_idx,
      k_idx,
      k_idx_causal,
      head_weights,
      scores_scratch,
      out_indices,
      out_count,
      nullptr,
      pos_start_dev,
      m,
      pos_start_imm,
      0,
      0,
      p.compress,
      p.budget,
      score_stride,
      out_stride,
      p.use_relu ? 1u : 0u,
      p.scale,
  };

  constexpr int kScoreLocal = 16;
  const int score_wgs = (launch_blocks + kScoreLocal - 1) / kScoreLocal;
  sycl::event score_ev = q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(score_wgs) * kScoreLocal),
                        sycl::range<1>(kScoreLocal)),
      [prm](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int b = static_cast<int>(item.get_global_linear_id());
        const int pos_base =
            (prm.pos_start_dev != nullptr) ? prm.pos_start_dev[0] : prm.pos_start_imm;
        const int n_bid_max = (pos_base + prm.m + prm.compress - 1) / prm.compress;
        if (b >= n_bid_max) return;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
        constexpr auto kHwProps = xedeek::esimd_lsc::kLoadCached4;
        const bool has_hw = (prm.head_weights != nullptr);
        const esimd::simd<float, 4> hw =
            has_hw ? esimd::block_load<float, 4>(prm.head_weights, kHwProps)
                   : esimd::simd<float, 4>(1.0f);

        esimd::simd<float, kQsaIdxChunk> k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (prm.k_idx_causal == nullptr || b < n_bid_max - 1) {
          const float* k_row = prm.k_idx + static_cast<size_t>(b) * kQsaIdxHeadDim;
          k0 = esimd::block_load<float, kQsaIdxChunk>(k_row + 0, kLoadProps);
          k1 = esimd::block_load<float, kQsaIdxChunk>(k_row + 32, kLoadProps);
          k2 = esimd::block_load<float, kQsaIdxChunk>(k_row + 64, kLoadProps);
          k3 = esimd::block_load<float, kQsaIdxChunk>(k_row + 96, kLoadProps);
        }

        const bool use_relu = (prm.use_relu != 0u);
        for (int row = 0; row < prm.m; ++row) {
          const int n_kv = pos_base + row + 1;
          const int n_bid = (n_kv + prm.compress - 1) / prm.compress;
          if (b >= n_bid) continue;
          const float* q_row =
              prm.q_idx + static_cast<size_t>(row) * kQsaIdxQHeads * kQsaIdxHeadDim;
          float score = 0.0f;
          if (prm.k_idx_causal != nullptr && b == n_bid - 1) {
            const float* kc = prm.k_idx_causal + static_cast<size_t>(row) * kQsaIdxHeadDim;
            score = qsa_score_block_kvecs(
                q_row, esimd::block_load<float, kQsaIdxChunk>(kc + 0, kLoadProps),
                esimd::block_load<float, kQsaIdxChunk>(kc + 32, kLoadProps),
                esimd::block_load<float, kQsaIdxChunk>(kc + 64, kLoadProps),
                esimd::block_load<float, kQsaIdxChunk>(kc + 96, kLoadProps), hw, has_hw, prm.scale,
                use_relu);
          } else {
            score = qsa_score_block_kvecs(q_row, k0, k1, k2, k3, hw, has_hw, prm.scale, use_relu);
          }
          prm.scores_scratch[static_cast<size_t>(row) * prm.score_stride + b] = score;
        }
      });

  constexpr int kRadixThreads = 32;
  constexpr uint32_t kHistBytes = 256u * kRadixThreads * sizeof(uint32_t);
  constexpr uint32_t kSlmBytes = kHistBytes + (256u + 128u) * sizeof(uint32_t);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(m) * kRadixThreads),
                        sycl::range<1>(kRadixThreads)),
      score_ev, [prm](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int row = static_cast<int>(item.get_group(0));
        const int tid = static_cast<int>(item.get_local_id(0));
        const int pos_base =
            (prm.pos_start_dev != nullptr) ? prm.pos_start_dev[0] : prm.pos_start_imm;
        const int n_kv = pos_base + row + 1;
        const int n_bid = (n_kv + prm.compress - 1) / prm.compress;
        const float* row_scores = prm.scores_scratch + static_cast<size_t>(row) * prm.score_stride;
        int32_t* row_out = prm.out_indices + static_cast<size_t>(row) * prm.out_stride;
        const int total_toks = qsa_radix_select_row<true>(tid, n_kv, n_bid, prm.compress,
                                                          prm.budget, row_scores, row_out);
        if (tid == 0 && prm.out_count != nullptr) {
          prm.out_count[row] = total_toks;
        }
      });
}

namespace {

template <bool kBatched>
ESIMD_INLINE void qsa_indexer_prep_qk_body(int tid, const sycl::half* qk_f16, const float* q_norm,
                                           const float* k_norm, float* q_idx_out,
                                           float* k_idx_cache, float* k_idx_causal_out, int m,
                                           int pos_start_imm, const int32_t* pos_start_dev,
                                           int row_stride, int compress, float inv_compress,
                                           float inv_hd, float eps) {
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

  if (tid < kQsaIdxQHeads) {
    if (q_idx_out == nullptr) return;
    esimd::simd<float, 64> qn0 = 1.0f, qn1 = 1.0f;
    if (q_norm != nullptr) {
      qn0 = esimd::block_load<float, 64>(q_norm + 0, kLoadProps);
      qn1 = esimd::block_load<float, 64>(q_norm + 64, kLoadProps);
    }
    const int t0 = kBatched ? 0 : (m - 1);
    for (int t = t0; t < m; ++t) {
      const sycl::half* src =
          qk_f16 + static_cast<size_t>(t) * row_stride + static_cast<size_t>(tid) * kQsaIdxHeadDim;
      esimd::simd<float, 64> v0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
      esimd::simd<float, 64> v1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
      if (q_norm != nullptr) {
        const float inv_rms =
            esimd::rsqrt(esimd::reduce<float>(v0 * v0 + v1 * v1, std::plus<>{}) * inv_hd + eps);
        v0 = v0 * inv_rms * qn0;
        v1 = v1 * inv_rms * qn1;
      }
      float* dst = q_idx_out + ((kBatched ? static_cast<size_t>(t) * kQsaIdxQHeads : 0u) +
                                static_cast<size_t>(tid)) *
                                   kQsaIdxHeadDim;
      esimd::block_store<float, 64>(dst + 0, v0, kStoreProps);
      esimd::block_store<float, 64>(dst + 64, v1, kStoreProps);
    }
    return;
  }

  if (k_idx_cache == nullptr) return;
  esimd::simd<float, 64> kn0 = 1.0f, kn1 = 1.0f;
  if (k_norm != nullptr) {
    kn0 = esimd::block_load<float, 64>(k_norm + 0, kLoadProps);
    kn1 = esimd::block_load<float, 64>(k_norm + 64, kLoadProps);
  }
  const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
  for (int t = 0; t < m; ++t) {
    const int pos = pos_base + t;
    const int bid = pos / compress;
    const int slot = pos % compress;
    const sycl::half* src = qk_f16 + static_cast<size_t>(t) * row_stride +
                            static_cast<size_t>(kQsaIdxQHeads) * kQsaIdxHeadDim;
    esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(src + 0, kLoadProps);
    esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(src + 64, kLoadProps);
    if (k_norm != nullptr) {
      const float inv_rms =
          esimd::rsqrt(esimd::reduce<float>(k0 * k0 + k1 * k1, std::plus<>{}) * inv_hd + eps);
      k0 = k0 * inv_rms * kn0;
      k1 = k1 * inv_rms * kn1;
    }
    k0 *= inv_compress;
    k1 *= inv_compress;
    float* dst = k_idx_cache + static_cast<size_t>(bid) * kQsaIdxHeadDim;
    if (slot != 0) {
      k0 += esimd::block_load<float, 64>(dst + 0, kLoadProps);
      k1 += esimd::block_load<float, 64>(dst + 64, kLoadProps);
    }
    esimd::block_store<float, 64>(dst + 0, k0, kStoreProps);
    esimd::block_store<float, 64>(dst + 64, k1, kStoreProps);
    if constexpr (kBatched) {
      if (k_idx_causal_out != nullptr) {
        float* cdst = k_idx_causal_out + static_cast<size_t>(t) * kQsaIdxHeadDim;
        esimd::block_store<float, 64>(cdst + 0, k0, kStoreProps);
        esimd::block_store<float, 64>(cdst + 64, k1, kStoreProps);
      }
    }
  }
}

}  // namespace

sycl::event launch_qsa_indexer_prep_qk(sycl::queue& q, const sycl::half* qk_f16,
                                       const float* q_norm, const float* k_norm, float* q_idx_out,
                                       float* k_idx_cache, int m, int pos_start_imm,
                                       const int32_t* pos_start_dev, int num_q_heads, int head_dim,
                                       int compress, float eps) {
  const int row_stride = (num_q_heads + 1) * head_dim;
  const float inv_compress = 1.0f / static_cast<float>(compress);
  const float inv_hd = 1.0f / static_cast<float>(head_dim);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(5u), sycl::range<1>(5u)),
      [q_idx_out, qk_f16, m, row_stride, q_norm, inv_hd, eps, k_idx_cache, pos_start_dev,
       pos_start_imm, compress, k_norm, inv_compress](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        qsa_indexer_prep_qk_body<false>(static_cast<int>(item.get_local_id(0)), qk_f16, q_norm,
                                        k_norm, q_idx_out, k_idx_cache, nullptr, m, pos_start_imm,
                                        pos_start_dev, row_stride, compress, inv_compress, inv_hd,
                                        eps);
      });
}

sycl::event launch_qsa_indexer_prep_qk_batched(sycl::queue& q, const sycl::half* qk_f16,
                                               const float* q_norm, const float* k_norm,
                                               float* q_idx_out, float* k_idx_cache,
                                               float* k_idx_causal_out, int m, int pos_start_imm,
                                               const int32_t* pos_start_dev, int num_q_heads,
                                               int head_dim, int compress, float eps) {
  const int row_stride = (num_q_heads + 1) * head_dim;
  const float inv_compress = 1.0f / static_cast<float>(compress);
  const float inv_hd = 1.0f / static_cast<float>(head_dim);

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(5u), sycl::range<1>(5u)),
                        [q_idx_out, q_norm, m, qk_f16, row_stride, inv_hd, eps, k_idx_cache, k_norm,
                         pos_start_dev, pos_start_imm, compress, inv_compress,
                         k_idx_causal_out](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          qsa_indexer_prep_qk_body<true>(
                              static_cast<int>(item.get_local_id(0)), qk_f16, q_norm, k_norm,
                              q_idx_out, k_idx_cache, k_idx_causal_out, m, pos_start_imm,
                              pos_start_dev, row_stride, compress, inv_compress, inv_hd, eps);
                        });
}

}  // namespace xedeek
