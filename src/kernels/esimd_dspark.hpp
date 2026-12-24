#pragma once

// Built-in 3L DSpark MTP drafter ESIMD kernels for Inkling-2-Mini.

#include "kernels/esimd_loop_common.hpp"

namespace xedeek::kernels {

namespace {

template <typename LoadFn>
LOOP_INLINE void dspark_rmsnorm16_store(int lid, int hidden, float eps, const float* nw,
                                        sycl::half* dst, LoadFn&& load_fn) {
  constexpr int kLocal = 16;
  float local_sq = 0.0f;
  for (int c = lid * 16; c < hidden; c += kLocal * 16) {
    const esimd::simd<float, 16> v = load_fn(c);
    local_sq += esimd::reduce<float>(v * v, std::plus<>{});
  }
  const float inv_rms =
      slm_rmsnorm_inv<kLocal, false>(lid, local_sq, 0u, 1.0f / static_cast<float>(hidden), eps);
  for (int c = lid * 16; c < hidden; c += kLocal * 16) {
    esimd::block_store<sycl::half, 16>(
        dst + c,
        esimd::simd<sycl::half, 16>(load_fn(c) * (inv_rms * esimd::block_load<float, 16>(nw + c))));
  }
}

}  // namespace

// --- Built-in Official DSpark MTP Drafter Kernels for Inkling-2-Mini ---

sycl::event launch_inkling_dspark_mix(sycl::queue& q, const sycl::half* taps, int b_count,
                                      int tap_stride, const float* fuse_alpha, const float* n0,
                                      const float* n1, const float* n2, const float* n3,
                                      sycl::half* out_mix, sycl::half* f_ring, int hidden,
                                      float eps, int pos_start) {
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(b_count * 4) * kLocal),
                        sycl::range<1>(kLocal)),
      [fuse_alpha, n0, n1, n2, n3, taps, tap_stride, hidden, eps, f_ring, pos_start, out_mix,
       b_count](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int b = wg / 4, m = wg - b * 4;

        const float a0 = fuse_alpha[m * 4 + 0], a1 = fuse_alpha[m * 4 + 1],
                    a2 = fuse_alpha[m * 4 + 2], a3 = fuse_alpha[m * 4 + 3];
        const float* nw = (m == 0) ? n0 : ((m == 1) ? n1 : ((m == 2) ? n2 : n3));
        const sycl::half* t0 = taps + static_cast<size_t>(b) * hidden;
        const sycl::half* t1 = taps + static_cast<size_t>(tap_stride + b) * hidden;
        const sycl::half* t2 = taps + static_cast<size_t>(2 * tap_stride + b) * hidden;
        const sycl::half* t3 = taps + static_cast<size_t>(3 * tap_stride + b) * hidden;

        auto load_mix = [&](int c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 16> {
          return a0 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t0 + c)) +
                 a1 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t1 + c)) +
                 a2 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t2 + c)) +
                 a3 * esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(t3 + c));
        };

        sycl::half* dst = (m == 3) ? (f_ring + static_cast<size_t>((pos_start + b) & 15) * hidden)
                                   : (out_mix + static_cast<size_t>(m * b_count + b) * hidden);
        dspark_rmsnorm16_store(lid, hidden, eps, nw, dst, load_mix);
      });
}

sycl::event launch_inkling_dspark_store_ctx_kv(sycl::queue& q, const sycl::half* kv_in,
                                               const float* k_norm_ctx, const float* rope_cos,
                                               const float* rope_sin, sycl::half* k_cache,
                                               sycl::half* v_cache, int b_count, int n_kv,
                                               int head_dim, int cap, float eps, int pos_start) {
  const int kv_dim = n_kv * head_dim, half_d = head_dim / 2;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(b_count * n_kv)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int b = idx / n_kv, h = idx - b * n_kv;
        const int pos = pos_start + b, slot = pos % cap;

        const sycl::half* kp = kv_in + static_cast<size_t>(b) * (2 * kv_dim) + h * head_dim;
        const sycl::half* vp = kp + kv_dim;
        sycl::half* k_dst = k_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;
        sycl::half* v_dst = v_cache + (static_cast<size_t>(slot) * n_kv + h) * head_dim;

        esimd::block_store<sycl::half, 64>(v_dst, esimd::block_load<sycl::half, 64>(vp));
        esimd::block_store<sycl::half, 64>(v_dst + 64, esimd::block_load<sycl::half, 64>(vp + 64));
        dspark_head_rmsnorm_rope128(kp, k_dst, head_dim, eps, k_norm_ctx, rope_cos, pos, half_d,
                                    rope_sin);
      });
}

sycl::event launch_inkling_dspark_init_block(sycl::queue& q, const sycl::half* h_embed_tokens,
                                             const float* embed_norm, const sycl::half* mask_embed,
                                             int32_t anchor_tok, sycl::half* block_x,
                                             int block_size, int hidden, float eps) {
  constexpr int kLocal = 16;
  constexpr uint32_t kSlmBytes = kLocal * sizeof(float);
  const ::xedeek::DsparkInitBlockParams p{
      h_embed_tokens, embed_norm, mask_embed, block_x, anchor_tok, hidden, eps, 0u,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * kLocal),
                        sycl::range<1>(kLocal)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int r = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        sycl::half* dst = static_cast<sycl::half*>(p.block_x) + static_cast<size_t>(r) * p.hidden;
        if (r == 0) {
          const sycl::half* emb = static_cast<const sycl::half*>(p.h_embed_tokens) +
                                  static_cast<size_t>(p.anchor_tok) * p.hidden;
          dspark_rmsnorm16_store(lid, p.hidden, p.eps, p.embed_norm, dst,
                                 [&](int c) SYCL_ESIMD_FUNCTION -> esimd::simd<float, 16> {
                                   return esimd::block_load<sycl::half, 16>(emb + c);
                                 });
        } else {
          const sycl::half* mask_p = static_cast<const sycl::half*>(p.mask_embed);
          for (int c = lid * 16; c < p.hidden; c += kLocal * 16) {
            esimd::block_store<sycl::half, 16>(dst + c,
                                               esimd::block_load<sycl::half, 16>(mask_p + c));
          }
        }
      });
}

sycl::event launch_inkling_dspark_block_qk_rope(sycl::queue& q, sycl::half* qkv,
                                                const float* q_norm, const float* k_norm,
                                                const float* rope_cos, const float* rope_sin,
                                                int block_size, int n_heads, int n_kv, int head_dim,
                                                float eps, int pos_start) {
  const int q_dim = n_heads * head_dim, kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim, half_d = head_dim / 2, total_h = n_heads + n_kv;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * total_h),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / total_h, h = idx - r * total_h, pos = pos_start + r;
        const bool is_q = (h < n_heads);
        sycl::half* vec =
            is_q ? (qkv + static_cast<size_t>(r) * qkv_stride + h * head_dim)
                 : (qkv + static_cast<size_t>(r) * qkv_stride + q_dim + (h - n_heads) * head_dim);
        const float* nw = is_q ? q_norm : k_norm;
        dspark_head_rmsnorm_rope128(vec, vec, head_dim, eps, nw, rope_cos, pos, half_d, rope_sin);
      });
}

sycl::event launch_inkling_dspark_attn(sycl::queue& q, const sycl::half* qkv,
                                       const sycl::half* k_cache, const sycl::half* v_cache,
                                       sycl::half* attn_out, int block_size, int n_heads, int n_kv,
                                       int head_dim, int cap, int max_win, int pos_start) {
  const int q_dim = n_heads * head_dim, kv_dim = n_kv * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim, gqa_ratio = n_heads / n_kv;
  constexpr float kScale = 0.08838834764831845f;
  const ::xedeek::DsparkAttnParams p{
      qkv,      k_cache, v_cache, attn_out,   block_size, n_heads, n_kv,      gqa_ratio,
      head_dim, q_dim,   kv_dim,  qkv_stride, cap,        max_win, pos_start, 0u,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(block_size) * n_heads),
                        sycl::range<1>(1)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int idx = static_cast<int>(item.get_group(0));
        const int r = idx / p.n_heads, h = idx - r * p.n_heads, kvh = h / p.gqa_ratio;
        const sycl::half* qkv_p = static_cast<const sycl::half*>(p.qkv);
        const sycl::half* k_cache_p = static_cast<const sycl::half*>(p.k_cache);
        const sycl::half* v_cache_p = static_cast<const sycl::half*>(p.v_cache);

        const sycl::half* qp = qkv_p + static_cast<size_t>(r) * p.qkv_stride + h * p.head_dim;
        const esimd::simd<float, 64> q0 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp)) * kScale;
        const esimd::simd<float, 64> q1 =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(qp + 64)) * kScale;

        float m_val = -1e30f, d_val = 0.0f;
        esimd::simd<float, 64> o0 = 0.0f, o1 = 0.0f;
        auto attend_kv = [&](const sycl::half* kp, const sycl::half* vp) SYCL_ESIMD_FUNCTION {
          const esimd::simd<float, 64> k0 = esimd::block_load<sycl::half, 64>(kp);
          const esimd::simd<float, 64> k1 = esimd::block_load<sycl::half, 64>(kp + 64);
          const float score = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
          const float m_new = (score > m_val) ? score : m_val;
          const float alpha = esimd::exp(m_val - m_new);
          const float w = esimd::exp(score - m_new);
          d_val = d_val * alpha + w;
          m_val = m_new;
          o0 = o0 * alpha + esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(vp)) * w;
          o1 = o1 * alpha + esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(vp + 64)) * w;
        };

        const int first = (p.pos_start > p.max_win) ? (p.pos_start - p.max_win) : 0;
        for (int t = first; t < p.pos_start; ++t) {
          const size_t off = (static_cast<size_t>(t % p.cap) * p.n_kv + kvh) * p.head_dim;
          attend_kv(k_cache_p + off, v_cache_p + off);
        }
        for (int w = 0; w < p.block_size; ++w) {
          const sycl::half* kp =
              qkv_p + static_cast<size_t>(w) * p.qkv_stride + p.q_dim + kvh * p.head_dim;
          attend_kv(kp, kp + p.kv_dim);
        }

        const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        sycl::half* out_p = static_cast<sycl::half*>(p.attn_out) +
                            static_cast<size_t>(r) * p.q_dim + h * p.head_dim;
        esimd::block_store<sycl::half, 64>(out_p, esimd::simd<sycl::half, 64>(o0 * inv_d));
        esimd::block_store<sycl::half, 64>(out_p + 64, esimd::simd<sycl::half, 64>(o1 * inv_d));
      });
}

sycl::event launch_inkling_dspark_swiglu(sycl::queue& q, const sycl::half* gu, sycl::half* out,
                                         int block_size, int inter) {
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>((block_size * inter) / 64)),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int cid = static_cast<int>(item.get_group(0));
        const int chunks_per_row = inter / 64;
        const int b = cid / chunks_per_row, j = (cid - b * chunks_per_row) * 64;
        const sycl::half* row = gu + static_cast<size_t>(b) * (2 * inter);
        const esimd::simd<float, 64> g = esimd::block_load<sycl::half, 64>(row + j);
        const esimd::simd<float, 64> u = esimd::block_load<sycl::half, 64>(row + inter + j);
        esimd::block_store<sycl::half, 64>(
            out + static_cast<size_t>(b) * inter + j,
            esimd::simd<sycl::half, 64>((g * esimd_sigmoid60(g)) * u));
      });
}

sycl::event launch_inkling_dspark_markov_pre(sycl::queue& q, const sycl::half* f_ring,
                                             const sycl::half* normed_h, const sycl::half* rnn_w_f,
                                             const sycl::half* rnn_w_h, float* c_f, float* c_h,
                                             float* state, int num_drafts, int hidden, int rank,
                                             int pos_start) {
  const int out_dim = 3 * rank;
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        if (r < rank) state[r] = 0.0f;

        float acc_f = 0.0f;
        if (pos_start > 0) {
          const sycl::half* f_prev = f_ring + static_cast<size_t>((pos_start - 1) & 15) * hidden;
          acc_f = dot_f16_vec64<false>(rnn_w_f + static_cast<size_t>(r) * hidden, f_prev, 0, hidden,
                                       esimd::properties{}, esimd::properties{});
        }
        c_f[r] = acc_f;

        const sycl::half* wh = rnn_w_h + static_cast<size_t>(r) * hidden;
        for (int i = 0; i < num_drafts; ++i) {
          const sycl::half* hi = normed_h + static_cast<size_t>(i) * hidden;
          c_h[static_cast<size_t>(i) * out_dim + r] =
              dot_f16_vec64<false>(wh, hi, 0, hidden, esimd::properties{}, esimd::properties{});
        }
      });
}

sycl::event launch_inkling_dspark_topk256_f16(sycl::queue& q, const sycl::half* base_logits_f16,
                                              float* cand_val, int32_t* cand_tok, int num_drafts,
                                              int vocab_stride, int argmax_vocab) {
  constexpr int kSlices = 32, kPerSlice = 8;
  const ::xedeek::DsparkTopk256F16Params p{
      base_logits_f16, cand_val, cand_tok, vocab_stride, argmax_vocab,
  };
  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_drafts) * kSlices),
                        sycl::range<1>(1)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int d = wg / kSlices, s = wg - d * kSlices;
        const sycl::half* row = static_cast<const sycl::half*>(p.base_logits_f16) +
                                static_cast<size_t>(d) * p.vocab_stride;

        float best_v[kPerSlice];
        int32_t best_i[kPerSlice];
#pragma unroll
        for (int k = 0; k < kPerSlice; ++k) {
          best_v[k] = -1e30f;
          best_i[k] = 0;
        }
        float min_v = -1e30f;
        int min_pos = 0;

        for (int idx = s; idx < p.argmax_vocab; idx += kSlices) {
          const float v = static_cast<float>(row[idx]);
          if (v > min_v) {
            best_v[min_pos] = v;
            best_i[min_pos] = idx;
            min_v = best_v[0];
            min_pos = 0;
#pragma unroll
            for (int k = 1; k < kPerSlice; ++k) {
              if (best_v[k] < min_v) {
                min_v = best_v[k];
                min_pos = k;
              }
            }
          }
        }

        const size_t base_out = static_cast<size_t>(d) * kInklingDsparkCands + s * kPerSlice;
#pragma unroll
        for (int k = 0; k < kPerSlice; ++k) {
          p.cand_val[base_out + k] = best_v[k];
          p.cand_tok[base_out + k] = best_i[k];
        }
      });
}

sycl::event launch_inkling_dspark_markov_step(
    sycl::queue& q, const sycl::half* h_markov_w1, const sycl::half* rnn_w_sp,
    const float* rnn_bias, const float* c_h_i, const float* c_f, const sycl::half* hidden_out_w,
    const float* hidden_out_b, const int32_t* prev_tok_dev, float* state, float* raw_rnn,
    sycl::half* delta_h, int hidden, int rank) {
  const int out_dim = 3 * rank;
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(out_dim)), sycl::range<1>(1)),
      [prev_tok_dev, h_markov_w1, rank, rnn_w_sp, state, raw_rnn, rnn_bias, c_h_i,
       c_f](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(item.get_group(0));
        const sycl::half* w1_row = h_markov_w1 + static_cast<size_t>(prev_tok_dev[0]) * rank;
        const sycl::half* wr = rnn_w_sp + static_cast<size_t>(r) * (2 * rank);
        esimd::simd<float, 64> acc = 0.0f;
        for (int k = 0; k < rank; k += 64) {
          acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + k)) *
                 esimd::block_load<float, 64>(state + k);
          acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + rank + k)) *
                 esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(w1_row + k));
        }
        raw_rnn[r] = esimd::reduce<float>(acc, std::plus<>{}) + rnn_bias[r] + c_h_i[r] + c_f[r];
      });

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rank / 64)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int c = static_cast<int>(item.get_group(0)) * 64;
        const esimd::simd<float, 64> g_in = esimd::block_load<float, 64>(raw_rnn + c);
        const esimd::simd<float, 64> c_in = esimd::block_load<float, 64>(raw_rnn + rank + c);
        const esimd::simd<float, 64> l_in = esimd::block_load<float, 64>(raw_rnn + 2 * rank + c);
        const esimd::simd<float, 64> st = esimd::block_load<float, 64>(state + c);

        const esimd::simd<float, 64> gate = esimd_sigmoid60(g_in);
        auto tanh20 = [](const esimd::simd<float, 64>& x) SYCL_ESIMD_FUNCTION {
          const esimd::simd<float, 64> e2 =
              esimd::exp(2.0f * esimd::min(esimd::max(x, -20.0f), 20.0f));
          return (e2 - 1.0f) / (e2 + 1.0f);
        };
        esimd::block_store<float, 64>(state + c, gate * st + (1.0f - gate) * tanh20(c_in));
        esimd::block_store<float, 64>(raw_rnn + 2 * rank + c, tanh20(l_in));
      });

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(hidden / 4)), sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int r0 = static_cast<int>(item.get_group(0)) * 4;
        const float* lf = raw_rnn + 2 * rank;
        esimd::simd<float, 64> lf_v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) lf_v[j] = esimd::block_load<float, 64>(lf + j * 64);
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
          const int r = r0 + dr;
          const sycl::half* wr = hidden_out_w + static_cast<size_t>(r) * rank;
          esimd::simd<float, 64> acc = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            acc += esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(wr + j * 64)) * lf_v[j];
          }
          delta_h[r] =
              static_cast<sycl::half>(esimd::reduce<float>(acc, std::plus<>{}) + hidden_out_b[r]);
        }
      });
}

sycl::event launch_inkling_dspark_markov_rerank_argmax(sycl::queue& q, const uint32_t* lm_head_w,
                                                       const sycl::half* lm_head_s,
                                                       const sycl::half* delta_h,
                                                       const float* cand_val,
                                                       const int32_t* cand_tok, float* cand_scores,
                                                       int32_t* out_tok, int hidden) {
  constexpr int kGroup = W4A16G128Spec::kGroupSize, kTileN = W4A16G128Spec::kTileN;
  const int num_kg = hidden / kGroup;

  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kInklingDsparkCands)),
                        sycl::range<1>(1)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int k = static_cast<int>(item.get_group(0));
        const int32_t tok = cand_tok[k];
        const int nt = tok >> 4, lane = tok & 15;
        const size_t tile_w_base = static_cast<size_t>(nt) * num_kg * 256u;
        const size_t tile_s_base = static_cast<size_t>(nt) * num_kg * kTileN;

        float dot = 0.0f;
        for (int kg = 0; kg < num_kg; ++kg) {
          const float sc =
              static_cast<float>(lm_head_s[tile_s_base + static_cast<size_t>(kg) * kTileN + lane]);
          const uint32_t* w_base = lm_head_w + tile_w_base + static_cast<size_t>(kg) * 256u + lane;
          const sycl::half* x_base = delta_h + static_cast<size_t>(kg) * kGroup;
          float g_acc = 0.0f;
#pragma unroll
          for (int sub = 0; sub < 16; ++sub) {
            const uint32_t p = w_base[sub * kTileN];
            const esimd::simd<float, 8> xv = esimd::block_load<sycl::half, 8>(x_base + sub * 8);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
              g_acc += static_cast<float>(static_cast<int>((p >> (n * 4)) & 0xFu) - 8) *
                       static_cast<float>(xv[n]);
            }
          }
          dot += g_acc * sc;
        }
        cand_scores[k] = cand_val[k] + dot;
      });

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
                        [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
                          float best_v = -1e30f;
                          int32_t best_t = 0;
                          for (int k = 0; k < kInklingDsparkCands; ++k) {
                            const float v = cand_scores[k];
                            const int32_t t = cand_tok[k];
                            if (v > best_v || (v == best_v && t < best_t)) {
                              best_v = v;
                              best_t = t;
                            }
                          }
                          out_tok[0] = best_t;
                        });
}

}  // namespace xedeek::kernels
