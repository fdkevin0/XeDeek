#pragma once

// Inkling-2-Mini MoE gate-up/router/down, QRGS KV, sconv residual, and
// softcap argmax ESIMD kernels.

#include "kernels/esimd_loop_common.hpp"

namespace xedeek::kernels {

namespace {

template <int SPLIT_K>
sycl::event launch_inkling_moe_gate_up_swiglu_impl(sycl::queue& q,
                                                   const ::xedeek::MoeM1GateUpParams& p) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kGroup = W4A16G128Spec::kGroupSize;
  constexpr int kWgTiles = (SPLIT_K == 1) ? 8 : ((SPLIT_K == 2) ? 8 : 4);
  constexpr int kLocal = kWgTiles * SPLIT_K;
  constexpr uint32_t kSlmBytes =
      (SPLIT_K > 1) ? static_cast<uint32_t>(kLocal * 2 * kTileN * sizeof(float)) : 0u;

  const int num_wgs = (p.total_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_K > 1) esimd::slm_init<kSlmBytes>();
        const int wg_id = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / SPLIT_K;
        const int s = lid % SPLIT_K;
        const int linear_tile = wg_id * kWgTiles + local_t;

        const int expert_idx = linear_tile / p.num_tiles;
        const int nt = linear_tile - expert_idx * p.num_tiles;
        const bool valid_tile = (linear_tile < p.total_tiles);
        const int32_t slot = valid_tile ? p.active_expert_ids[expert_idx] : -1;

        const int kg_begin = (s * p.num_k_groups) / SPLIT_K;
        const int kg_end = ((s + 1) * p.num_k_groups) / SPLIT_K;
        esimd::simd<float, kTileN> gate_acc = 0.0f, up_acc = 0.0f;

        if (slot >= 0 && kg_begin < kg_end) {
          const uint32_t* slot_qw = p.experts_qw + static_cast<size_t>(slot) * p.expert_qw_stride;
          const sycl::half* slot_sc = static_cast<const sycl::half*>(p.experts_sc) +
                                      static_cast<size_t>(slot) * p.expert_sc_stride;
          const auto* x_p = static_cast<const sycl::half*>(p.x);
          const size_t gate_w_base = static_cast<size_t>(2 * nt) * p.num_k_groups * 256u;
          const size_t up_w_base = static_cast<size_t>(2 * nt + 1) * p.num_k_groups * 256u;
          const size_t gate_s_base = static_cast<size_t>(2 * nt) * p.num_k_groups * kTileN;
          const size_t up_s_base = static_cast<size_t>(2 * nt + 1) * p.num_k_groups * kTileN;
          esimd::simd<float, kTileN> d0 = 0.0f, d1 = 0.0f;

          for (int kg = kg_begin; kg < kg_end; ++kg) {
            const sycl::half* x_ptr = x_p + static_cast<size_t>(kg) * kGroup;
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
          const auto mid = eval_softcap_swiglu<kTileN>(gate_acc, up_acc, p.act_p0, p.act_p1);
          esimd::block_store<sycl::half, kTileN>(static_cast<sycl::half*>(p.out_mid) +
                                                     static_cast<size_t>(expert_idx) * p.inter +
                                                     nt * kTileN,
                                                 mid);
        }
      });
}

}  // namespace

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

sycl::event launch_inkling_o_proj_sconv_res(sycl::queue& q,
                                            const ::xedeek::InklingOProjSconvResParams& p) {
  constexpr int kTileN = W4A16G128Spec::kTileN;
  constexpr int kSplitK = 6, kWgTiles = 2, kLocal = kWgTiles * kSplitK;
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kLocal * kTileN * sizeof(float));

  const int num_wgs = (p.num_n_tiles + kWgTiles - 1) / kWgTiles;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wgs) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int local_t = lid / kSplitK, s = lid % kSplitK;
        const int nt = static_cast<int>(item.get_group(0)) * kWgTiles + local_t;

        const int kg_begin = (s * p.num_k_groups) / kSplitK;
        const int kg_end = ((s + 1) * p.num_k_groups) / kSplitK;
        esimd::simd<float, kTileN> acc = 0.0f;
        if (nt < p.num_n_tiles && kg_begin < kg_end) {
          const uint32_t* ow_tile = p.o_w + static_cast<size_t>(nt) * p.num_k_groups * 256u;
          const sycl::half* os_tile = static_cast<const sycl::half*>(p.o_s) +
                                      static_cast<size_t>(nt) * p.num_k_groups * kTileN;
          w4a16_accum_kgroups_1tok(ow_tile, static_cast<const sycl::half*>(p.x), os_tile, kg_begin,
                                   kg_end, acc);
        }

        const auto sum = slm_store_reduce1<kSplitK, kTileN>(lid, local_t, s, acc);
        if (s == 0 && nt < p.num_n_tiles) {
          const int pos = (p.pos_dev != nullptr) ? p.pos_dev[0] : p.pos_imm;
          sconv4_static_res_store<kTileN>(sum, static_cast<sycl::half*>(p.ring), p.hidden,
                                          p.w_static, static_cast<const sycl::half*>(p.res_in),
                                          static_cast<sycl::half*>(p.out), nt * kTileN, pos);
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
