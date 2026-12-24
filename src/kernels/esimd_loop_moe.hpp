#pragma once

// Inkling-2-Mini MoE gate-up/router/down, QRGS KV, sconv residual, and
// softcap argmax ESIMD kernels.

#include "kernels/esimd_loop_common.hpp"

namespace xedeek::kernels {

namespace {

template <int SPLIT_K>
sycl::event launch_inkling_moe_gate_up_swiglu_impl(sycl::queue& q, const sycl::half* x,
                                                   const uint32_t* experts_qw,
                                                   const sycl::half* experts_sc,
                                                   const int32_t* active_expert_ids,
                                                   sycl::half* out_mid, int num_active, int inter,
                                                   int hidden, float gate_cap, float up_cap) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 8 : ((SPLIT_K == 2) ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_tiles = inter / kTileN;
  const int total_tiles = num_active * num_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = hidden / kGroup;
  const size_t expert_qw_stride = W4A16G128Spec::qweight_u32_count(2 * inter, hidden);
  const size_t expert_sc_stride = W4A16G128Spec::scale_f16_count(2 * inter, hidden);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int linear_tile = wg_id * kWgTiles + local_t;

        const int expert_idx = linear_tile / num_tiles;
        const int nt = linear_tile - expert_idx * num_tiles;
        const bool valid_tile = (linear_tile < total_tiles);
        const int32_t slot = valid_tile ? active_expert_ids[expert_idx] : -1;

        const int kg_begin = (s * num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * num_k_groups) / SPLIT_K;
        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;

        if (slot >= 0 && kg_begin < kg_end) {
          const uint32_t* slot_qw = experts_qw + static_cast<size_t>(slot) * expert_qw_stride;
          const sycl::half* slot_sc = experts_sc + static_cast<size_t>(slot) * expert_sc_stride;
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * num_k_groups * kTileN;
          esimd::simd<float, kTileN> d0 = 0.0f, d1 = 0.0f;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x + static_cast<size_t>(kg) * kGroup;
            w4a16_accum_kgroup<false, true>(
                slot_qw + gate_w_base + static_cast<size_t>(kg) * 256u,
                slot_qw + up_w_base + static_cast<size_t>(kg) * 256u, x_ptr, nullptr,
                slot_sc + gate_s_base + static_cast<size_t>(kg) * kTileN,
                slot_sc + up_s_base + static_cast<size_t>(kg) * kTileN, false, gate_acc, up_acc, d0,
                d1);
          }
        }

        if constexpr (SPLIT_K > 1) {
          slm_store_reduce2<SPLIT_K, kTileN>(lid, local_t, s, gate_acc, up_acc);
          if (s != 0) return;
        }
        if (valid_tile && slot >= 0) {
          const auto mid = eval_softcap_swiglu<kTileN>(gate_acc, up_acc, gate_cap, up_cap);
          esimd::block_store<sycl::half, kTileN>(
              out_mid + static_cast<size_t>(expert_idx) * inter + nt * kTileN, mid);
        }
      });
}

}  // namespace

sycl::event launch_inkling_moe_router_topk(sycl::queue& q, const sycl::half* x,
                                           const sycl::half* router_weight,
                                           const float* router_bias, int32_t* out_expert_ids,
                                           float* out_expert_weights, int num_experts, int hidden,
                                           int top_k, float route_scale, float* logits_scratch,
                                           int batch_m, float top_p, int min_k,
                                           int32_t* k_eff_accum) {
  constexpr int kExpertsPerWg = 4, kSplitK = 4, kLocal = kExpertsPerWg * kSplitK;
  const int num_wgs = (num_experts + kExpertsPerWg - 1) / kExpertsPerWg;
  const ::xedeek::InklingMoeRouterTopkParams p{
      x,           router_weight, router_bias, logits_scratch, out_expert_ids,   out_expert_weights,
      k_eff_accum, num_wgs,       num_experts, hidden,         hidden / kSplitK, top_k,
      min_k,       top_p,         route_scale,
  };

  if ((hidden % 256) == 0) {
    constexpr uint32_t kSlmBytes = kLocal * sizeof(float);

    auto run_k1 = [&](auto batched_tag) {
      constexpr bool kBatched = decltype(batched_tag)::value;
      q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch_m) *
                                                      static_cast<size_t>(num_wgs) * kLocal),
                                       sycl::range<1>(kLocal)),
                     [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                       esimd::slm_init<kSlmBytes>();
                       const int wg_flat = static_cast<int>(item.get_group(0));
                       const int tok = kBatched ? (wg_flat / p.num_wgs) : 0;
                       const int wg = kBatched ? (wg_flat - tok * p.num_wgs) : wg_flat;
                       const int lid = static_cast<int>(item.get_local_id(0));
                       const int local_e = lid / kSplitK;
                       const int ks = lid % kSplitK;
                       const int e = wg * kExpertsPerWg + local_e;
                       const sycl::half* x_base = static_cast<const sycl::half*>(p.x);
                       const sycl::half* x_tok =
                           kBatched
                               ? (x_base + static_cast<size_t>(tok) * static_cast<size_t>(p.hidden))
                               : x_base;

                       float part = 0.0f;
                       if (e < p.num_experts) {
                         const sycl::half* w_row = static_cast<const sycl::half*>(p.router_weight) +
                                                   static_cast<size_t>(e) * p.hidden;
                         const int k_begin = ks * p.k_slice;
                         part = dot_f16_vec64<true>(x_tok, w_row, k_begin, k_begin + p.k_slice,
                                                    xedeek::esimd_lsc::kLoadCached64,
                                                    xedeek::esimd_lsc::kLoadStream64);
                       }
                       slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float), part);
                       esimd::barrier();

                       if (ks == 0 && e < p.num_experts) {
                         const auto p4 = esimd::slm_block_load<float, kSplitK>(
                             static_cast<uint32_t>(local_e * kSplitK) * sizeof(float));
                         esimd::block_store<float, 1>(
                             p.logits_scratch + static_cast<size_t>(tok) * p.num_experts + e,
                             esimd::simd<float, 1>(esimd::reduce<float>(p4, std::plus<>{})));
                       }
                     });
    };
    if (batch_m == 1)
      run_k1(std::false_type{});
    else
      run_k1(std::true_type{});
  } else {
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kExpertsPerWg),
                                     sycl::range<1>(kExpertsPerWg)),
                   [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                     const int e = static_cast<int>(item.get_global_linear_id());
                     if (e >= p.num_experts) return;
                     const sycl::half* w_row = static_cast<const sycl::half*>(p.router_weight) +
                                               static_cast<size_t>(e) * p.hidden;
                     const float dot = dot_f16_vec64<false>(
                         static_cast<const sycl::half*>(p.x), w_row, 0, p.hidden,
                         xedeek::esimd_lsc::kLoadCached64, xedeek::esimd_lsc::kLoadStream64);
                     esimd::block_store<float, 1>(p.logits_scratch + e, esimd::simd<float, 1>(dot));
                   });
  }

  if (num_experts == 128 && top_k == 8) {
    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch_m)), sycl::range<1>(1)),
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int tok = static_cast<int>(item.get_group(0));
          const float* logits_tok = p.logits_scratch + static_cast<size_t>(tok) * 128u;
          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;

          esimd::simd<float, 32> raw[4], bi[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const esimd::simd<float, 32> lg =
                esimd::block_load<float, 32>(logits_tok + b * 32, kLoadProps);
            const esimd::simd<float, 32> rb =
                (p.router_bias != nullptr)
                    ? esimd::block_load<float, 32>(p.router_bias + b * 32, kLoadProps)
                    : esimd::simd<float, 32>(0.0f);
            raw[b] = esimd_sigmoid60(lg);
            bi[b] = raw[b] + rb;
          }

          esimd::simd<int32_t, 8> sel_ids = 0;
          esimd::simd<float, 8> sel_raw = 0.0f;
          float topk_sum = 0.0f;

#pragma unroll
          for (int k = 0; k < 8; ++k) {
            int best_blk = 0;
            float best_bi = esimd::hmax<float>(bi[0]);
#pragma unroll
            for (int b = 1; b < 4; ++b) {
              const float mb = esimd::hmax<float>(bi[b]);
              if (mb > best_bi) {
                best_bi = mb;
                best_blk = b;
              }
            }

            int32_t best_e = 0;
            float raw_val = 0.0f;
            auto pick = [&](esimd::simd<float, 32>& bi_v, const esimd::simd<float, 32>& raw_v,
                            int32_t base) SYCL_ESIMD_FUNCTION {
              const esimd::simd<int32_t, 32> idx(base, 1);
              best_e = argmax_idx_tie_low<32>(bi_v, idx, best_bi, 1024);
              bi_v.merge(-1e30f, idx == best_e);
              raw_val = static_cast<float>(raw_v[best_e - base]);
            };
            if (best_blk == 0)
              pick(bi[0], raw[0], 0);
            else if (best_blk == 1)
              pick(bi[1], raw[1], 32);
            else if (best_blk == 2)
              pick(bi[2], raw[2], 64);
            else
              pick(bi[3], raw[3], 96);

            sel_ids[k] = best_e;
            sel_raw[k] = raw_val;
            topk_sum += raw_val;
          }

          int32_t k_eff = 8;
          float kept_sum = topk_sum;
          if (p.top_p < 1.0f && p.min_k < 8) {
            const int eff_min = (p.min_k < 1) ? 1 : p.min_k;
            const float thresh = p.top_p * topk_sum;
            float cum = 0.0f;
            for (int k = 0; k < 8; ++k) {
              cum += static_cast<float>(sel_raw[k]);
              if ((k + 1) >= eff_min && cum >= thresh) {
                k_eff = k + 1;
                break;
              }
            }
            kept_sum = cum;
            for (int k = k_eff; k < 8; ++k) {
              sel_ids[k] = -1;
              sel_raw[k] = 0.0f;
            }
          }
          const float inv = p.route_scale / (kept_sum + 1e-20f);
          esimd::block_store<int32_t, 8>(p.out_expert_ids + static_cast<size_t>(tok) * 8u, sel_ids);
          esimd::block_store<float, 8>(p.out_expert_weights + static_cast<size_t>(tok) * 8u,
                                       sel_raw * inv);
          if (p.k_eff_accum != nullptr) {
            esimd::atomic_update<esimd::atomic_op::add>(p.k_eff_accum, esimd::simd<uint32_t, 1>(0u),
                                                        esimd::simd<int32_t, 1>(k_eff),
                                                        esimd::simd_mask<1>(1));
          }
        });
  }

  constexpr uint32_t kMaxExperts = 256u, kMaxTopK = 16u;
  constexpr uint32_t kOffRaw = 0u, kOffBi = kMaxExperts * sizeof(float);
  constexpr uint32_t kOffIds = 2u * kMaxExperts * sizeof(float);
  constexpr uint32_t kOffWts = kOffIds + kMaxTopK * sizeof(int32_t);
  constexpr uint32_t kSlmBytes = kOffWts + kMaxTopK * sizeof(float);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
      [p](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int num_chunks = (p.num_experts + 31) / 32;

        for (int c = 0; c < num_chunks; ++c) {
          const int base = c * 32;
          esimd::simd<float, 32> lg = -60.0f, rb = 0.0f;
          if (base + 32 <= p.num_experts) {
            lg = esimd::block_load<float, 32>(p.logits_scratch + base);
            if (p.router_bias != nullptr) rb = esimd::block_load<float, 32>(p.router_bias + base);
          } else {
            for (int i = 0; i < p.num_experts - base; ++i) {
              lg[i] = p.logits_scratch[base + i];
              if (p.router_bias != nullptr) rb[i] = p.router_bias[base + i];
            }
          }
          esimd::simd<float, 32> raw = esimd_sigmoid60(lg);
          esimd::simd<float, 32> bi = raw + rb;
          if (base + 32 > p.num_experts) {
            bi.merge(-1e30f, esimd::simd<int32_t, 32>(base, 1) >= p.num_experts);
          }
          esimd::slm_block_store<float, 32>(kOffRaw + static_cast<uint32_t>(base) * sizeof(float),
                                            raw);
          esimd::slm_block_store<float, 32>(kOffBi + static_cast<uint32_t>(base) * sizeof(float),
                                            bi);
        }

        float topk_sum = 0.0f;
        for (int k = 0; k < p.top_k; ++k) {
          int32_t best_e = 0;
          float best_bi = -1e30f;
          for (int c = 0; c < num_chunks; ++c) {
            const esimd::simd<float, 32> v = esimd::slm_block_load<float, 32>(
                kOffBi + static_cast<uint32_t>(c * 32) * sizeof(float));
            const float cm = esimd::hmax<float>(v);
            if (cm > best_bi) {
              best_bi = cm;
              best_e = argmax_idx_tie_low<32>(v, esimd::simd<int32_t, 32>(c * 32, 1), cm, 1024);
            }
          }
          slm_put_f32(kOffBi + static_cast<uint32_t>(best_e) * sizeof(float), -1e30f);
          const float raw_val = esimd::slm_block_load<float, 1>(
              kOffRaw + static_cast<uint32_t>(best_e) * sizeof(float))[0];
          esimd::slm_block_store<int32_t, 1>(kOffIds + static_cast<uint32_t>(k) * sizeof(int32_t),
                                             esimd::simd<int32_t, 1>(best_e));
          slm_put_f32(kOffWts + static_cast<uint32_t>(k) * sizeof(float), raw_val);
          topk_sum += raw_val;
        }

        const float inv = p.route_scale / (topk_sum + 1e-20f);
        for (int k = 0; k < p.top_k; ++k) {
          p.out_expert_ids[k] = esimd::slm_block_load<int32_t, 1>(
              kOffIds + static_cast<uint32_t>(k) * sizeof(int32_t))[0];
          p.out_expert_weights[k] = esimd::slm_block_load<float, 1>(
                                        kOffWts + static_cast<uint32_t>(k) * sizeof(float))[0] *
                                    inv;
        }
      });
}

sycl::event launch_inkling_qrgs_kv_w4a16(sycl::queue& q, const sycl::half* in_q,
                                         const sycl::half* in_k, const sycl::half* in_v,
                                         const uint32_t* qrgs_w, const sycl::half* qrgs_s,
                                         const uint32_t* wk_w, const sycl::half* wk_s,
                                         const uint32_t* wv_w, const sycl::half* wv_s,
                                         sycl::half* qrgs_out, sycl::half* k_out, sycl::half* v_out,
                                         int qrgs_rows, int kv_dim, int hidden) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 3, kWgTiles = 4, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int qrgs_tiles = qrgs_rows / kTileN;
  const int kv_tiles = kv_dim / kTileN;
  const int total_tiles = qrgs_tiles + 2 * kv_tiles;
  const int num_wgs = (total_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::InklingQrgsKvW4a16Params p{
      in_q, in_k,     in_v,  qrgs_w, qrgs_s,     wk_w,     wk_s,        wv_w,
      wv_s, qrgs_out, k_out, v_out,  qrgs_tiles, kv_tiles, total_tiles, hidden / kGroup,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int linear_tile = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        const bool valid_tile = (linear_tile < p.total_tiles);
        int nt = linear_tile;
        const sycl::half* x_base = static_cast<const sycl::half*>(p.in_q);
        const uint32_t* w_mat = p.qrgs_w;
        const sycl::half* s_mat = static_cast<const sycl::half*>(p.qrgs_s);
        sycl::half* dst_mat = static_cast<sycl::half*>(p.qrgs_out);
        if (linear_tile >= p.qrgs_tiles) {
          if (linear_tile < p.qrgs_tiles + p.kv_tiles) {
            nt = linear_tile - p.qrgs_tiles;
            x_base = static_cast<const sycl::half*>(p.in_k);
            w_mat = p.wk_w;
            s_mat = static_cast<const sycl::half*>(p.wk_s);
            dst_mat = static_cast<sycl::half*>(p.k_out);
          } else {
            nt = linear_tile - p.qrgs_tiles - p.kv_tiles;
            x_base = static_cast<const sycl::half*>(p.in_v);
            w_mat = p.wv_w;
            s_mat = static_cast<const sycl::half*>(p.wv_s);
            dst_mat = static_cast<sycl::half*>(p.v_out);
          }
        }

        const int kg_begin = (s * p.num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * p.num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc = 0.0f;
        if (valid_tile && kg_begin < kg_end) {
          w4a16_accum_kgroups_1tok(w_mat + static_cast<size_t>(nt) * p.num_k_groups * 256u, x_base,
                                   s_mat + static_cast<size_t>(nt) * p.num_k_groups * kTileN,
                                   kg_begin, kg_end, acc);
        }

        const auto sum = slm_store_reduce1<kSplitK, kTileN>(lid, local_t, s, acc);
        if (s == 0 && valid_tile) {
          esimd::block_store<sycl::half, kTileN>(dst_mat + nt * kTileN,
                                                 esimd::simd<sycl::half, kTileN>(sum));
        }
      });
}

sycl::event launch_inkling_o_proj_sconv_res(sycl::queue& q, const sycl::half* x,
                                            const uint32_t* o_w, const sycl::half* o_s,
                                            const float* w_static, sycl::half* ring,
                                            const sycl::half* res_in, sycl::half* out, int hidden,
                                            int q_dim, int pos_imm, const int32_t* pos_dev) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kSplitK = 6, kWgTiles = 2, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const int num_k_groups = q_dim / kGroup;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        const int kg_begin = (s * num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc = 0.0f;
        if (nt < num_n_tiles && kg_begin < kg_end) {
          // Capture `o_s` before `x` to preserve L0 ABI `(o_w, o_s, x)`.
          const uint32_t* ow_tile = o_w + static_cast<size_t>(nt) * num_k_groups * 256u;
          const sycl::half* os_tile = o_s + static_cast<size_t>(nt) * num_k_groups * kTileN;
          w4a16_accum_kgroups_1tok(ow_tile, x, os_tile, kg_begin, kg_end, acc);
        }

        const auto sum = slm_store_reduce1<kSplitK, kTileN>(lid, local_t, s, acc);
        if (s == 0 && nt < num_n_tiles) {
          const int p = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;
          sconv4_static_res_store<kTileN>(sum, ring, hidden, w_static, res_in, out, nt * kTileN, p);
        }
      });
}

sycl::event launch_inkling_moe_down_sconv_res(
    sycl::queue& q, const sycl::half* x_mid, const uint32_t* experts_qw,
    const sycl::half* experts_sc, const int32_t* active_expert_ids,
    const float* active_expert_weights, const float* w_static, sycl::half* ring,
    const sycl::half* res_in, sycl::half* out, int num_active, int hidden, int inter, int pos_imm,
    const int32_t* pos_dev) {
  constexpr int kTileN = W4A16G128Spec::kTileN, kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kExpertThreads = 8, kWgTiles = 2, kLocal = kWgTiles * kExpertThreads;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_n_tiles = hidden / kTileN;
  const int num_wgs = (num_n_tiles + kWgTiles - 1) / kWgTiles;
  const ::xedeek::MoeDownSconvResParams p{
      x_mid,
      experts_qw,
      experts_sc,
      nullptr,
      active_expert_ids,
      active_expert_weights,
      w_static,
      ring,
      res_in,
      out,
      pos_dev,
      W4A16G128Spec::qweight_u32_count(hidden, inter),
      W4A16G128Spec::scale_f16_count(hidden, inter),
      inter / kGroup,
      num_n_tiles,
      num_active,
      hidden,
      inter,
      pos_imm,
  };

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_nt = lid / kExpertThreads;
        const int e_tid = lid - local_nt * kExpertThreads;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_nt;

        esimd::simd<float, kTileN> weighted_acc = 0.0f;
        if (nt < p.num_n_tiles) {
          const size_t tile_w_base = static_cast<size_t>(nt) * p.num_k_groups * 256u;
          const size_t tile_s_base = static_cast<size_t>(nt) * p.num_k_groups * kTileN;
          const sycl::half* xm_base = static_cast<const sycl::half*>(p.x_mid);
          const sycl::half* sc_base = static_cast<const sycl::half*>(p.experts_sc);
          for (int e = e_tid; e < p.num_active; e += kExpertThreads) {
            const int32_t slot = p.active_expert_ids[e];
            if (slot < 0) continue;
            const float rw = p.active_expert_weights[e];
            const sycl::half* x_e = xm_base + static_cast<size_t>(e) * p.inter;
            const uint32_t* slot_qw = p.experts_qw + static_cast<size_t>(slot) * p.expert_qw_stride;
            const sycl::half* slot_sc = sc_base + static_cast<size_t>(slot) * p.expert_sc_stride;
            esimd::simd<float, kTileN> exp_acc = 0.0f;
            w4a16_accum_kgroups_1tok(slot_qw + tile_w_base, x_e, slot_sc + tile_s_base, 0,
                                     p.num_k_groups, exp_acc);
            weighted_acc += exp_acc * rw;
          }
        }

        const auto sum =
            slm_store_reduce1<kExpertThreads, kTileN>(lid, local_nt, e_tid, weighted_acc);
        if (e_tid == 0 && nt < p.num_n_tiles) {
          const int pos = (p.pos_dev != nullptr) ? p.pos_dev[0] : p.pos_imm;
          sconv4_static_res_store<kTileN>(sum, static_cast<sycl::half*>(p.ring), p.hidden,
                                          p.w_static, static_cast<const sycl::half*>(p.res_in),
                                          static_cast<sycl::half*>(p.out), nt * kTileN, pos);
        }
      });
}

sycl::event launch_inkling_f16_softcap_argmax(sycl::queue& q, const sycl::half* logits_f16,
                                              float* logits_f32_out, int32_t* out_token,
                                              const uint32_t* draft_vocab_map, float* argmax_vals,
                                              int32_t* argmax_idxs, int active_vocab,
                                              int argmax_vocab, float softcap) {
  constexpr int kNumWgs = 64, kThreads = 16, kVec = 32;
  constexpr uint32_t kSlmBytes =
      static_cast<uint32_t>(kThreads) * (sizeof(float) + sizeof(int32_t));
  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
  const bool do_softcap = (softcap > 0.0f);
  const bool write_f32 = (logits_f32_out != nullptr);
  const int total_elems = write_f32 ? active_vocab : argmax_vocab;

  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(kNumWgs * kThreads), sycl::range<1>(kThreads)),
                 [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                   esimd::slm_init<kSlmBytes>();
                   const int wg = static_cast<int>(item.get_group(0));
                   const int lid = static_cast<int>(item.get_local_id(0));
                   const int gid = wg * kThreads + lid;
                   constexpr int kStride = kNumWgs * kThreads * kVec;
                   constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadStream64;
                   constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;

                   float best_val = -1e30f;
                   int32_t best_idx = 0;

                   for (int base = gid * kVec; base < total_elems; base += kStride) {
                     if (base + kVec <= total_elems) {
                       esimd::simd<float, kVec> v =
                           esimd::block_load<sycl::half, kVec>(logits_f16 + base, kLoadProps);
                       if (do_softcap) {
                         const esimd::simd<float, kVec> u = v * inv_cap;
                         const esimd::simd<float, kVec> a = esimd::abs(u);
                         const esimd::simd<float, kVec> e = esimd::exp(-2.0f * a);
                         const esimd::simd<float, kVec> mag = (1.0f - e) / (1.0f + e);
                         esimd::simd<float, kVec> t = esimd::merge(-mag, mag, u < 0.0f);
                         t = esimd::merge(u * (1.0f - (u * u) * (1.0f / 3.0f)), t, a < 1.0e-3f);
                         v = softcap * t;
                       }
                       if (write_f32)
                         esimd::block_store<float, kVec>(logits_f32_out + base, v, kStoreProps);
                       if (base < argmax_vocab) {
                         const esimd::simd<int32_t, kVec> idx(base, 1);
                         if (base + kVec > argmax_vocab) v.merge(-1e30f, idx >= argmax_vocab);
                         const float cm = esimd::hmax<float>(v);
                         if (cm > best_val) {
                           best_val = cm;
                           best_idx = argmax_idx_tie_low<kVec>(v, idx, cm);
                         }
                       }
                     } else {
                       for (int i = base; i < total_elems; ++i) {
                         float v = static_cast<float>(logits_f16[i]);
                         if (do_softcap) {
                           const float u = v * inv_cap;
                           const float a = (u < 0.0f) ? -u : u;
                           const float e = esimd::exp(-2.0f * a);
                           const float mag = (1.0f - e) / (1.0f + e);
                           const float t = (a < 1.0e-3f) ? (u * (1.0f - (u * u) * (1.0f / 3.0f)))
                                                         : ((u < 0.0f) ? -mag : mag);
                           v = softcap * t;
                         }
                         if (write_f32) logits_f32_out[i] = v;
                         if (i < argmax_vocab && v > best_val) {
                           best_val = v;
                           best_idx = i;
                         }
                       }
                     }
                   }

                   slm_put_f32(static_cast<uint32_t>(lid) * sizeof(float), best_val);
                   esimd::slm_block_store<int32_t, 1>(
                       static_cast<uint32_t>(kThreads) * sizeof(float) +
                           static_cast<uint32_t>(lid) * sizeof(int32_t),
                       esimd::simd<int32_t, 1>(best_idx));
                   esimd::barrier();

                   if (lid == 0) {
                     const auto vals = esimd::slm_block_load<float, kThreads>(0u);
                     const auto idxs = esimd::slm_block_load<int32_t, kThreads>(
                         static_cast<uint32_t>(kThreads) * sizeof(float));
                     const float m = esimd::hmax<float>(vals);
                     argmax_vals[wg] = m;
                     argmax_idxs[wg] = argmax_idx_tie_low<kThreads>(vals, idxs, m);
                   }
                 });

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
      [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
        const auto vals = esimd::block_load<float, kNumWgs>(argmax_vals);
        const auto idxs = esimd::block_load<int32_t, kNumWgs>(argmax_idxs);
        const int32_t best = argmax_idx_tie_low<kNumWgs>(vals, idxs, esimd::hmax<float>(vals));
        out_token[0] =
            (draft_vocab_map != nullptr) ? static_cast<int32_t>(draft_vocab_map[best]) : best;
      });
}

sycl::event launch_inkling_sconv_res_batched(sycl::queue& q, const sycl::half* cur_in,
                                             const float* w_static, sycl::half* ring,
                                             const sycl::half* res_in, sycl::half* out, int hidden,
                                             int batch_m, int pos_imm, const int32_t* pos_dev) {
  constexpr int kTileN = 16, kLocal = 16;
  const int num_tiles = hidden / kTileN;
  const int num_wgs = (num_tiles + kLocal - 1) / kLocal;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                                          sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          const int nt = static_cast<int>(item.get_global_id(0));
                          if (nt >= num_tiles) return;

                          constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached32;
                          const int c = nt * kTileN;
                          const int pos_base = (pos_dev != nullptr) ? pos_dev[0] : pos_imm;

                          esimd::simd<float, kTileN> w0, w1, w2, w3, h1, h2, h3;
                          load_sconv4_weights<kTileN>(w_static, hidden, c, w0, w1, w2, w3);
                          load_ring_taps3<kTileN>(ring, hidden, c, pos_base, h1, h2, h3);

                          for (int t = 0; t < batch_m; ++t) {
                            const int p = pos_base + t;
                            const size_t tok_off = static_cast<size_t>(t) * hidden + c;
                            const esimd::simd<sycl::half, kTileN> cur_h =
                                esimd::block_load<sycl::half, kTileN>(cur_in + tok_off, kLoadProps);
                            const esimd::simd<float, kTileN> cur = cur_h;
                            sconv4_apply_res_store<kTileN>(
                                cur_h, cur, h1, h2, h3, w0, w1, w2, w3,
                                ring + static_cast<size_t>(p & 15) * hidden + c,
                                (res_in != nullptr) ? (res_in + tok_off) : nullptr, out + tok_off);
                            h3 = h2;
                            h2 = h1;
                            h1 = cur;
                          }
                        });
}

}  // namespace xedeek::kernels
