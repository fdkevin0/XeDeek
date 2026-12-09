#include "kernels/esimd_swa_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kHeadDim = 128;
constexpr int kHalfDim = 64;

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float clamp_scalar(float x, float clip) {
  if (clip <= 0.0f) return x;
  return (x > clip) ? clip : ((x < -clip) ? -clip : x);
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kN> clamp_vec(
    esimd::simd<float, kN> x, float clip) {
  if (clip <= 0.0f) return x;
  return esimd::min(esimd::max(x, -clip), clip);
}

template <int kN>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<float, kN> esimd_sigmoid(
    esimd::simd<float, kN> x) {
  esimd::simd<float, kN> c = esimd::min(esimd::max(x, -60.0f), 60.0f);
  return 1.0f / (1.0f + esimd::exp(-c));
}

template <bool kProjectedRel>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float eval_rel_bias(
    int dist, int head, int d_rel, int swa_window, int num_buckets, float rel_scale, float rel_clip,
    const sycl::half* r_in, const sycl::half* rel_logits_proj) {
  if (rel_logits_proj == nullptr) return 0.0f;
  if constexpr (kProjectedRel) {
    if (dist < 0 || dist >= swa_window) return 0.0f;
    const sycl::half* r_row = r_in + static_cast<size_t>(head) * d_rel;
    float acc = 0.0f;
    for (int k = 0; k < d_rel; ++k) {
      acc += static_cast<float>(r_row[k]) *
             static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * swa_window + dist]);
    }
    return clamp_scalar(acc * rel_scale, rel_clip);
  } else {
    if (num_buckets <= 0) return 0.0f;
    int b = dist;
    if (b < 0) b = 0;
    if (b >= num_buckets) b = num_buckets - 1;
    const float raw =
        static_cast<float>(rel_logits_proj[static_cast<size_t>(head) * num_buckets + b]);
    return clamp_scalar(raw * rel_scale, rel_clip);
  }
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float compute_log_attn_scale(
    bool is_global, int win_len, float inv_log_floor, float inv_sqrt_d) {
  float log_mult = 1.0f;
  if (is_global && win_len > 1 && inv_log_floor > 0.0f) {
    const float ratio = esimd::log(static_cast<float>(win_len)) * inv_log_floor;
    if (ratio > 1.0f) log_mult = ratio;
  }
  return inv_sqrt_d * log_mult;
}

template <int SPLIT_KV, bool kProjectedRel, bool kIsQ8, typename KvT>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void inkling_attn_core(
    int head, int s, int kvh, int pos, int win_len, int start_t, float attn_scale, bool is_local,
    const sycl::half* q_tok, const sycl::half* q_clip_scale, float qk_clip,
    const sycl::half* rel_clip_scale, const sycl::half* rel_logits_proj, int d_rel,
    const sycl::half* r_tok_p, int max_kv_slots, int rel_ext, float rel_clip_p, int num_buckets_p,
    int num_buckets_np, float rel_clip_np, const sycl::half* r_tok_np, size_t slot_stride,
    size_t scale_slot_stride, const KvT* k_cache, const KvT* v_cache, const float* k_scales,
    const float* v_scales, sycl::half* dst, const sycl::half* sinks_tok,
    const sycl::half* gate_tok) {
  const sycl::half* r_tok = kProjectedRel ? r_tok_p : r_tok_np;
  const float rel_clip = kProjectedRel ? rel_clip_p : rel_clip_np;
  const int num_buckets = kProjectedRel ? num_buckets_p : num_buckets_np;
  constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

  esimd::simd<float, kHalfDim> q0;
  esimd::simd<float, kHalfDim> q1;
  {
    esimd::simd<sycl::half, kHeadDim> qh = esimd::block_load<sycl::half, kHeadDim>(
        q_tok + static_cast<size_t>(head) * kHeadDim, kLoadProps);
    q0 = qh.select<kHalfDim, 1>(0);
    q1 = qh.select<kHalfDim, 1>(kHalfDim);
    if (q_clip_scale != nullptr) {
      const float qs = static_cast<float>(q_clip_scale[head]);
      q0 *= qs;
      q1 *= qs;
    }
    if (qk_clip > 0.0f) {
      q0 = clamp_vec(q0, qk_clip);
      q1 = clamp_vec(q1, qk_clip);
    }
    q0 *= attn_scale;
    q1 *= attn_scale;
  }

  const float rel_scale =
      (rel_clip_scale != nullptr) ? static_cast<float>(rel_clip_scale[head]) : 1.0f;

  esimd::simd<float, 16> r_scaled = 0.0f;
  const bool fast_proj16 =
      kProjectedRel && (rel_logits_proj != nullptr) && (d_rel > 0) && (d_rel <= 16);
  if constexpr (kProjectedRel) {
    if (fast_proj16) {
      const sycl::half* r_row = r_tok + static_cast<size_t>(head) * d_rel;
      if (d_rel == 16) {
        r_scaled = esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(r_row)) * rel_scale;
      } else {
        for (int k = 0; k < d_rel; ++k) {
          r_scaled[k] = static_cast<float>(r_row[k]) * rel_scale;
        }
      }
    }
  }

  const int chunk = (win_len + SPLIT_KV - 1) / SPLIT_KV;
  const int local_begin = s * chunk;
  const int local_end = (local_begin + chunk < win_len) ? (local_begin + chunk) : win_len;
  const int t_begin = start_t + local_begin;
  const int t_end = start_t + local_end;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  esimd::simd<float, kHalfDim> o0 = 0.0f;
  esimd::simd<float, kHalfDim> o1 = 0.0f;

  if (t_begin < t_end) {
    int slot = is_local ? (t_begin % max_kv_slots) : t_begin;
    const size_t kvh_off = static_cast<size_t>(kvh) * kHeadDim;
    const size_t kvh_sc_off = static_cast<size_t>(kvh);

    int t = t_begin;
    constexpr auto kRelLoadProps = xedeek::esimd_lsc::kLoadCached32;
    esimd::simd<float, 16> rb_blk = 0.0f;
    int rb_blk_dist = -1;

    auto get_rel_bias = [&](int cur_t) SYCL_ESIMD_FUNCTION -> float {
      if constexpr (kProjectedRel) {
        if (fast_proj16) {
          const int dist = pos - cur_t;
          if (dist < 0 || dist >= rel_ext) return 0.0f;
          const int dist_blk = dist & ~15;
          if (dist_blk + 16 <= rel_ext && (rel_ext & 15) == 0) {
            if (dist_blk != rb_blk_dist) {
              esimd::simd<float, 16> acc = 0.0f;
              if (d_rel == 16) {
#pragma unroll
                for (int k = 0; k < 16; k += 4) {
                  esimd::simd<sycl::half, 16> pv[4];
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    pv[j] = esimd::block_load<sycl::half, 16>(
                        rel_logits_proj + static_cast<size_t>(k + j) * rel_ext + dist_blk,
                        kRelLoadProps);
                  }
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    acc += static_cast<float>(r_scaled[k + j]) * esimd::simd<float, 16>(pv[j]);
                  }
                }
              } else {
                for (int k = 0; k < d_rel; ++k) {
                  const esimd::simd<float, 16> pv = esimd::block_load<sycl::half, 16>(
                      rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk, kRelLoadProps);
                  acc += static_cast<float>(r_scaled[k]) * pv;
                }
              }
              rb_blk = clamp_vec(acc, rel_clip);
              rb_blk_dist = dist_blk;
            }
            return rb_blk[dist & 15];
          }
          float acc = 0.0f;
          for (int k = 0; k < d_rel; ++k) {
            acc += static_cast<float>(r_scaled[k]) *
                   static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * rel_ext + dist]);
          }
          return clamp_scalar(acc, rel_clip);
        }
      }
      return eval_rel_bias<kProjectedRel>(pos - cur_t, head, d_rel, rel_ext, num_buckets, rel_scale,
                                          rel_clip, r_tok, rel_logits_proj);
    };

    auto dot_qk = [&](auto& kv, float ks) SYCL_ESIMD_FUNCTION -> float {
      if constexpr (kIsQ8) {
        auto kb = kv.template bit_cast_view<int8_t>();
        esimd::simd<float, kHalfDim> k0 = kb.template select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1 = kb.template select<kHalfDim, 1>(kHalfDim);
        if (qk_clip > 0.0f) {
          k0 = clamp_vec(k0 * ks, qk_clip);
          k1 = clamp_vec(k1 * ks, qk_clip);
          return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
        }
        return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) * ks;
      } else {
        esimd::simd<float, kHalfDim> k0 = kv.template select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1 = kv.template select<kHalfDim, 1>(kHalfDim);
        if (qk_clip > 0.0f) {
          k0 = clamp_vec(k0, qk_clip);
          k1 = clamp_vec(k1, qk_clip);
        }
        return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      }
    };

    auto load_kv = [&](const KvT* base, size_t off) SYCL_ESIMD_FUNCTION {
      if constexpr (kIsQ8) {
        return esimd::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(base + off),
                                               kLoadProps);
      } else {
        return esimd::block_load<sycl::half, kHeadDim>(base + off, kLoadProps);
      }
    };

    auto v_half = [](auto& vv, int half_idx) SYCL_ESIMD_FUNCTION -> esimd::simd<float, kHalfDim> {
      const uint16_t off = static_cast<uint16_t>(half_idx * kHalfDim);
      if constexpr (kIsQ8) {
        return vv.template bit_cast_view<int8_t>().template select<kHalfDim, 1>(off);
      } else {
        return vv.template select<kHalfDim, 1>(off);
      }
    };

    // 2-token unrolled main loop: issues 2 K + 2 V LSC loads concurrently and
    // performs 1 online-softmax update per 2 tokens.
    for (; t + 1 < t_end; t += 2) {
      const int slot0 = slot;
      int slot1 = slot + 1;
      if (is_local && slot1 == max_kv_slots) slot1 = 0;

      const size_t off0 = static_cast<size_t>(slot0) * slot_stride + kvh_off;
      const size_t off1 = static_cast<size_t>(slot1) * slot_stride + kvh_off;

      auto k0_raw = load_kv(k_cache, off0);
      auto k1_raw = load_kv(k_cache, off1);
      auto v0_raw = load_kv(v_cache, off0);
      auto v1_raw = load_kv(v_cache, off1);

      float ks0 = 1.0f, ks1 = 1.0f, vs0 = 1.0f, vs1 = 1.0f;
      if constexpr (kIsQ8) {
        const size_t sc0 = static_cast<size_t>(slot0) * scale_slot_stride + kvh_sc_off;
        const size_t sc1 = static_cast<size_t>(slot1) * scale_slot_stride + kvh_sc_off;
        ks0 = k_scales[sc0];
        ks1 = k_scales[sc1];
        vs0 = v_scales[sc0];
        vs1 = v_scales[sc1];
      }

      const float s0 = dot_qk(k0_raw, ks0) + get_rel_bias(t);
      const float s1 = dot_qk(k1_raw, ks1) + get_rel_bias(t + 1);

      const float blk_max = (s0 > s1) ? s0 : s1;
      const float new_max = (blk_max > m_max) ? blk_max : m_max;
      const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
      const float p0 = esimd::exp(s0 - new_max);
      const float p1 = esimd::exp(s1 - new_max);
      const float w0 = kIsQ8 ? (p0 * vs0) : p0;
      const float w1 = kIsQ8 ? (p1 * vs1) : p1;

      o0 = o0 * exp_old + v_half(v0_raw, 0) * w0 + v_half(v1_raw, 0) * w1;
      o1 = o1 * exp_old + v_half(v0_raw, 1) * w0 + v_half(v1_raw, 1) * w1;
      l_sum = l_sum * exp_old + p0 + p1;
      m_max = new_max;

      slot = slot1 + 1;
      if (is_local && slot == max_kv_slots) slot = 0;
    }

    // Remainder single token if (t_end - t_begin) is odd.
    if (t < t_end) {
      const size_t off = static_cast<size_t>(slot) * slot_stride + kvh_off;
      auto k_raw = load_kv(k_cache, off);
      auto v_raw = load_kv(v_cache, off);
      float ks = 1.0f, vs = 1.0f;
      if constexpr (kIsQ8) {
        const size_t sc = static_cast<size_t>(slot) * scale_slot_stride + kvh_sc_off;
        ks = k_scales[sc];
        vs = v_scales[sc];
      }
      const float s0 = dot_qk(k_raw, ks) + get_rel_bias(t);
      const float new_max = (s0 > m_max) ? s0 : m_max;
      const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
      const float p0 = esimd::exp(s0 - new_max);
      const float w0 = kIsQ8 ? (p0 * vs) : p0;

      o0 = o0 * exp_old + v_half(v_raw, 0) * w0;
      o1 = o1 * exp_old + v_half(v_raw, 1) * w0;
      l_sum = l_sum * exp_old + p0;
      m_max = new_max;
    }
  }

  if constexpr (SPLIT_KV == 1) {
    float out_scale = 0.0f;
    if (sinks_tok != nullptr) {
      const float sink_logit = static_cast<float>(sinks_tok[head]);
      const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
      const float kv_exp = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
      const float final_l = l_sum * kv_exp + esimd::exp(sink_logit - final_max);
      out_scale = (final_l > 0.0f) ? (kv_exp / final_l) : 0.0f;
    } else {
      out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    o0 *= out_scale;
    o1 *= out_scale;

    if (gate_tok != nullptr) {
      esimd::simd<sycl::half, kHeadDim> gh = esimd::block_load<sycl::half, kHeadDim>(
          gate_tok + static_cast<size_t>(head) * kHeadDim, kLoadProps);
      o0 *= esimd_sigmoid(esimd::simd<float, kHalfDim>(gh.select<kHalfDim, 1>(0)));
      o1 *= esimd_sigmoid(esimd::simd<float, kHalfDim>(gh.select<kHalfDim, 1>(kHalfDim)));
    }

    esimd::simd<sycl::half, kHeadDim> out_h;
    out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(o0);
    out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(o1);
    esimd::block_store<sycl::half, kHeadDim>(dst, out_h, kStoreProps);
  } else {
    constexpr int kMergeThreads = (SPLIT_KV >= 8) ? 8 : SPLIT_KV;
    constexpr int kChunkD = kHeadDim / kMergeThreads;

    esimd::slm_block_store<float, 1>(static_cast<uint32_t>(s) * 4u, esimd::simd<float, 1>(m_max));
    esimd::slm_block_store<float, 1>(64u + static_cast<uint32_t>(s) * 4u,
                                     esimd::simd<float, 1>(l_sum));
    if (l_sum > 0.0f) {
      esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u, o0);
      esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u + 256u, o1);
    }
    esimd::barrier();

    if (s < kMergeThreads) {
      const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(0u);
      const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(64u);
      float g_max = esimd::hmax<float>(m_all);
      const bool has_sink = (sinks_tok != nullptr);
      const float sink_logit = has_sink ? static_cast<float>(sinks_tok[head]) : -1e30f;
      if (has_sink && sink_logit > g_max) g_max = sink_logit;

      esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
      w_all.merge(0.0f, l_all <= 0.0f);
      float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
      if (has_sink) g_l += esimd::exp(sink_logit - g_max);
      w_all *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

      esimd::simd<float, kChunkD> acc = 0.0f;
      const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
      for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
        const float w = static_cast<float>(w_all[ks_id]);
        if (w > 0.0f) {
          acc += esimd::slm_block_load<float, kChunkD>(128u + static_cast<uint32_t>(ks_id) * 512u +
                                                       d_byte_off) *
                 w;
        }
      }

      if (gate_tok != nullptr) {
        const sycl::half* g_ptr =
            gate_tok + static_cast<size_t>(head) * kHeadDim + static_cast<size_t>(s * kChunkD);
        acc *= esimd_sigmoid(
            esimd::simd<float, kChunkD>(esimd::block_load<sycl::half, kChunkD>(g_ptr)));
      }

      esimd::block_store<sycl::half, kChunkD>(dst + static_cast<size_t>(s * kChunkD),
                                              esimd::simd<sycl::half, kChunkD>(acc), kStoreProps);
    }
  }
}

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_decode_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int win_len_imm, int start_t_imm,
    float attn_scale_imm, const int32_t* pos_dev, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16);
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  const int gqa_ratio = p.num_heads / p.num_kv_heads;
  const int d_rel = p.d_rel, swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots, pos_imm = p.pos;
  const float qk_clip = p.qk_clip, rel_clip = p.rel_clip;
  const bool is_global = p.is_global, is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(p.num_kv_heads) * kHeadDim;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(p.num_heads), static_cast<size_t>(SPLIT_KV)),
          sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) esimd::slm_init<kHeadSlmBytes>();
        const int head = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;
        int pos = pos_imm, win_len = win_len_imm, start_t = start_t_imm;
        float attn_scale = attn_scale_imm;
        if (pos_dev != nullptr) {
          pos = pos_dev[0];
          const int cur_kv_len = pos + 1;
          win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
          start_t = cur_kv_len - win_len;
          attn_scale = compute_log_attn_scale(is_global, win_len, inv_log_floor, inv_sqrt_d);
        }
        if constexpr (kProjectedRel) {
          inkling_attn_core<SPLIT_KV, true, false>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_in, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, r_in, max_kv_slots, rel_ext,
              rel_clip, num_buckets, 0, 0.0f, nullptr, slot_stride, 0u, k_cache, v_cache, nullptr,
              nullptr, out + static_cast<size_t>(head) * kHeadDim, sinks, gate_in);
        } else {
          inkling_attn_core<SPLIT_KV, false, false>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_in, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, nullptr, max_kv_slots, rel_ext, 0.0f,
              0, num_buckets, rel_clip, r_in, slot_stride, 0u, k_cache, v_cache, nullptr, nullptr,
              out + static_cast<size_t>(head) * kHeadDim, sinks, gate_in);
        }
      });
}

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_verify_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16);
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  const int num_heads = p.num_heads, gqa_ratio = num_heads / p.num_kv_heads;
  const int d_rel = p.d_rel, swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots, pos_start = p.pos;
  const float qk_clip = p.qk_clip, rel_clip = p.rel_clip;
  const bool is_global = p.is_global, is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(p.num_kv_heads) * kHeadDim;
  const size_t out_tok_stride = static_cast<size_t>(num_heads) * kHeadDim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m) * static_cast<size_t>(num_heads),
                                       static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) esimd::slm_init<kHeadSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tok_idx = wg / num_heads, head = wg - tok_idx * num_heads;
        const int s = static_cast<int>(item.get_local_id(1)), kvh = head / gqa_ratio;
        const int pos = pos_start + tok_idx, cur_kv_len = pos + 1;
        const int win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
        const int start_t = cur_kv_len - win_len;
        const float attn_scale =
            compute_log_attn_scale(is_global, win_len, inv_log_floor, inv_sqrt_d);
        const auto* q_tok = q_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(q_stride);
        const auto* r_tok =
            r_in ? (r_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(r_stride)) : nullptr;
        const auto* gate_tok =
            gate_in ? (gate_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(gate_stride))
                    : nullptr;
        const auto* sinks_tok =
            sinks ? (sinks + static_cast<size_t>(tok_idx) * static_cast<size_t>(sinks_stride))
                  : nullptr;
        if constexpr (kProjectedRel) {
          inkling_attn_core<SPLIT_KV, true, false>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_tok, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, r_tok, max_kv_slots, rel_ext,
              rel_clip, num_buckets, 0, 0.0f, nullptr, slot_stride, 0u, k_cache, v_cache, nullptr,
              nullptr,
              out + static_cast<size_t>(tok_idx) * out_tok_stride +
                  static_cast<size_t>(head) * kHeadDim,
              sinks_tok, gate_tok);
        } else {
          inkling_attn_core<SPLIT_KV, false, false>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_tok, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, nullptr, max_kv_slots, rel_ext, 0.0f,
              0, num_buckets, rel_clip, r_tok, slot_stride, 0u, k_cache, v_cache, nullptr, nullptr,
              out + static_cast<size_t>(tok_idx) * out_tok_stride +
                  static_cast<size_t>(head) * kHeadDim,
              sinks_tok, gate_tok);
        }
      });
}

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_decode_q8_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int win_len_imm, int start_t_imm, float attn_scale_imm,
    const int32_t* pos_dev, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16);
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  const int gqa_ratio = p.num_heads / p.num_kv_heads;
  const int d_rel = p.d_rel, swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots, pos_imm = p.pos;
  const float qk_clip = p.qk_clip, rel_clip = p.rel_clip;
  const bool is_global = p.is_global, is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(p.num_kv_heads) * kHeadDim;
  const size_t scale_slot_stride = static_cast<size_t>(p.num_kv_heads);

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(p.num_heads), static_cast<size_t>(SPLIT_KV)),
          sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) esimd::slm_init<kHeadSlmBytes>();
        const int head = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;
        int pos = pos_imm, win_len = win_len_imm, start_t = start_t_imm;
        float attn_scale = attn_scale_imm;
        if (pos_dev != nullptr) {
          pos = pos_dev[0];
          const int cur_kv_len = pos + 1;
          win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
          start_t = cur_kv_len - win_len;
          attn_scale = compute_log_attn_scale(is_global, win_len, inv_log_floor, inv_sqrt_d);
        }
        if constexpr (kProjectedRel) {
          inkling_attn_core<SPLIT_KV, true, true>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_in, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, r_in, max_kv_slots, rel_ext,
              rel_clip, num_buckets, 0, 0.0f, nullptr, slot_stride, scale_slot_stride, k_cache,
              v_cache, k_scales, v_scales, out + static_cast<size_t>(head) * kHeadDim, sinks,
              gate_in);
        } else {
          inkling_attn_core<SPLIT_KV, false, true>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_in, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, nullptr, max_kv_slots, rel_ext, 0.0f,
              0, num_buckets, rel_clip, r_in, slot_stride, scale_slot_stride, k_cache, v_cache,
              k_scales, v_scales, out + static_cast<size_t>(head) * kHeadDim, sinks, gate_in);
        }
      });
}

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_verify_q8_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16);
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  const int num_heads = p.num_heads, gqa_ratio = num_heads / p.num_kv_heads;
  const int d_rel = p.d_rel, swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots, pos_start = p.pos;
  const float qk_clip = p.qk_clip, rel_clip = p.rel_clip;
  const bool is_global = p.is_global, is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(p.num_kv_heads) * kHeadDim;
  const size_t scale_slot_stride = static_cast<size_t>(p.num_kv_heads);
  const size_t out_tok_stride = static_cast<size_t>(num_heads) * kHeadDim;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m) * static_cast<size_t>(num_heads),
                                       static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) esimd::slm_init<kHeadSlmBytes>();
        const int wg = static_cast<int>(item.get_group(0));
        const int tok_idx = wg / num_heads, head = wg - tok_idx * num_heads;
        const int s = static_cast<int>(item.get_local_id(1)), kvh = head / gqa_ratio;
        const int pos = pos_start + tok_idx, cur_kv_len = pos + 1;
        const int win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
        const int start_t = cur_kv_len - win_len;
        const float attn_scale =
            compute_log_attn_scale(is_global, win_len, inv_log_floor, inv_sqrt_d);
        const auto* q_tok = q_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(q_stride);
        const auto* r_tok =
            r_in ? (r_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(r_stride)) : nullptr;
        const auto* gate_tok =
            gate_in ? (gate_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(gate_stride))
                    : nullptr;
        const auto* sinks_tok =
            sinks ? (sinks + static_cast<size_t>(tok_idx) * static_cast<size_t>(sinks_stride))
                  : nullptr;
        if constexpr (kProjectedRel) {
          inkling_attn_core<SPLIT_KV, true, true>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_tok, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, r_tok, max_kv_slots, rel_ext,
              rel_clip, num_buckets, 0, 0.0f, nullptr, slot_stride, scale_slot_stride, k_cache,
              v_cache, k_scales, v_scales,
              out + static_cast<size_t>(tok_idx) * out_tok_stride +
                  static_cast<size_t>(head) * kHeadDim,
              sinks_tok, gate_tok);
        } else {
          inkling_attn_core<SPLIT_KV, false, true>(
              head, s, kvh, pos, win_len, start_t, attn_scale, is_local, q_tok, q_clip_scale,
              qk_clip, rel_clip_scale, rel_logits_proj, d_rel, nullptr, max_kv_slots, rel_ext, 0.0f,
              0, num_buckets, rel_clip, r_tok, slot_stride, scale_slot_stride, k_cache, v_cache,
              k_scales, v_scales,
              out + static_cast<size_t>(tok_idx) * out_tok_stride +
                  static_cast<size_t>(head) * kHeadDim,
              sinks_tok, gate_tok);
        }
      });
}

struct InklingHostSetup {
  int win_len, start_t;
  float inv_sqrt_d, inv_log_floor, attn_scale;
  bool use_projected_rel;
  int sk;
};

InklingHostSetup prepare_inkling_attn_host(const InklingAttnParams& p, const sycl::half* r_in,
                                           const sycl::half* rel_logits_proj, int kv_len_eff,
                                           int force_split_kv) {
  const bool is_local = (!p.is_global && p.swa_window > 0);
  const int win_len = is_local ? std::min(kv_len_eff, p.swa_window) : kv_len_eff;
  const int start_t = kv_len_eff - win_len;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(p.head_dim));
  const float inv_log_floor =
      (p.log_scale_floor > 1.0f) ? (1.0f / std::log(p.log_scale_floor)) : 0.0f;
  float log_mult = 1.0f;
  if (p.is_global && win_len > 1 && inv_log_floor > 0.0f) {
    const float ratio = std::log(static_cast<float>(win_len)) * inv_log_floor;
    if (ratio > 1.0f) log_mult = ratio;
  }
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : p.swa_window;
  return {win_len,
          start_t,
          inv_sqrt_d,
          inv_log_floor,
          inv_sqrt_d * log_mult,
          (r_in != nullptr && rel_logits_proj != nullptr && p.d_rel > 0 && rel_ext > 0),
          (force_split_kv > 0) ? force_split_kv : ((win_len <= 24) ? 1 : 16)};
}

template <typename Fn>
sycl::event dispatch_inkling_sk_proj(int sk, bool use_projected_rel, Fn&& fn) {
  auto run = [&](auto proj_tag) -> sycl::event {
    if (sk <= 1) return fn(std::integral_constant<int, 1>{}, proj_tag);
    if (sk <= 4) return fn(std::integral_constant<int, 4>{}, proj_tag);
    if (sk <= 8) return fn(std::integral_constant<int, 8>{}, proj_tag);
    return fn(std::integral_constant<int, 16>{}, proj_tag);
  };
  return use_projected_rel ? run(std::true_type{}) : run(std::false_type{});
}

void validate_inkling_params(const InklingAttnParams& p, bool require_valid_kv_len, int m_min,
                             const char* msg) {
  if (m_min <= 0 || p.head_dim != kHeadDim || p.num_heads <= 0 || p.num_kv_heads <= 0 ||
      (p.num_heads % p.num_kv_heads) != 0 || p.max_kv_slots <= 0 ||
      (require_valid_kv_len && p.kv_len < 0)) {
    throw std::invalid_argument(msg);
  }
}

}  // namespace

sycl::event launch_inkling_attn_decode(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, const int32_t* pos_dev, int force_split_kv) {
  validate_inkling_params(p, pos_dev == nullptr, 1,
                          "launch_inkling_attn_decode: invalid InklingAttnParams");
  const auto cfg = prepare_inkling_attn_host(p, r_in, rel_logits_proj, p.kv_len, force_split_kv);
  return dispatch_inkling_sk_proj(cfg.sk, cfg.use_projected_rel, [&](auto sk_tag, auto proj_tag) {
    return launch_inkling_attn_decode_impl<decltype(sk_tag)::value, decltype(proj_tag)::value>(
        q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
        sinks, out, p, cfg.win_len, cfg.start_t, cfg.attn_scale, pos_dev, cfg.inv_sqrt_d,
        cfg.inv_log_floor);
  });
}

sycl::event launch_inkling_attn_verify(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv) {
  validate_inkling_params(p, false, m,
                          "launch_inkling_attn_verify: invalid InklingAttnParams or m");
  const auto cfg = prepare_inkling_attn_host(p, r_in, rel_logits_proj, p.pos + m, force_split_kv);
  return dispatch_inkling_sk_proj(cfg.sk, cfg.use_projected_rel, [&](auto sk_tag, auto proj_tag) {
    return launch_inkling_attn_verify_impl<decltype(sk_tag)::value, decltype(proj_tag)::value>(
        q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
        sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride, cfg.inv_sqrt_d,
        cfg.inv_log_floor);
  });
}

sycl::event launch_inkling_attn_decode_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, const int32_t* pos_dev, int force_split_kv) {
  validate_inkling_params(p, pos_dev == nullptr, 1,
                          "launch_inkling_attn_decode_q8: invalid InklingAttnParams");
  const auto cfg = prepare_inkling_attn_host(p, r_in, rel_logits_proj, p.kv_len, force_split_kv);
  return dispatch_inkling_sk_proj(cfg.sk, cfg.use_projected_rel, [&](auto sk_tag, auto proj_tag) {
    return launch_inkling_attn_decode_q8_impl<decltype(sk_tag)::value, decltype(proj_tag)::value>(
        q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale, rel_logits_proj,
        rel_clip_scale, sinks, out, p, cfg.win_len, cfg.start_t, cfg.attn_scale, pos_dev,
        cfg.inv_sqrt_d, cfg.inv_log_floor);
  });
}

sycl::event launch_inkling_attn_verify_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv) {
  validate_inkling_params(p, false, m,
                          "launch_inkling_attn_verify_q8: invalid InklingAttnParams or m");
  const auto cfg = prepare_inkling_attn_host(p, r_in, rel_logits_proj, p.pos + m, force_split_kv);
  return dispatch_inkling_sk_proj(cfg.sk, cfg.use_projected_rel, [&](auto sk_tag, auto proj_tag) {
    return launch_inkling_attn_verify_q8_impl<decltype(sk_tag)::value, decltype(proj_tag)::value>(
        q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale, rel_logits_proj,
        rel_clip_scale, sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride,
        cfg.inv_sqrt_d, cfg.inv_log_floor);
  });
}

}  // namespace xedeek
