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

ESIMD_INLINE float clamp_scalar(float x, float clip) {
  if (clip <= 0.0f) return x;
  return (x > clip) ? clip : ((x < -clip) ? -clip : x);
}

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> clamp_vec(esimd::simd<float, kN> x, float clip) {
  if (clip <= 0.0f) return x;
  return esimd::min(esimd::max(x, -clip), clip);
}

template <int kN>
ESIMD_INLINE esimd::simd<float, kN> esimd_sigmoid(esimd::simd<float, kN> x) {
  esimd::simd<float, kN> c = esimd::min(esimd::max(x, -60.0f), 60.0f);
  return 1.0f / (1.0f + esimd::exp(-c));
}

template <bool kProjectedRel>
ESIMD_INLINE float eval_rel_bias(int dist, int head, int d_rel, int swa_window, int num_buckets,
                                 float rel_scale, float rel_clip, const sycl::half* r_in,
                                 const sycl::half* rel_logits_proj) {
  if (rel_logits_proj == nullptr) return 0.0f;
  if constexpr (kProjectedRel) {
    if (dist < 0 || dist >= swa_window) return 0.0f;
    const sycl::half* r_row = r_in + static_cast<size_t>(head) * d_rel;
    float acc = 0.0f;
    for (int k = 0; k < d_rel; ++k) {
      const float rv = static_cast<float>(r_row[k]);
      const float pv =
          static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * swa_window + dist]);
      acc += rv * pv;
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

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_decode_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int win_len_imm, int start_t_imm,
    float attn_scale_imm, const int32_t* pos_dev, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "SPLIT_KV must be 1, 4, 8, or 16");
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;

  const int num_heads = p.num_heads;
  const int num_kv_heads = p.num_kv_heads;
  const int gqa_ratio = num_heads / num_kv_heads;
  const int d_rel = p.d_rel;
  const int swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots;
  const int pos_imm = p.pos;
  const float qk_clip = p.qk_clip;
  const float rel_clip = p.rel_clip;
  const bool is_global = p.is_global;
  const bool is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;

  const size_t num_wgs = static_cast<size_t>(num_heads);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(num_wgs, static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) {
          esimd::slm_init<kHeadSlmBytes>();
        }

        const int head = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;

        int pos = pos_imm;
        int win_len = win_len_imm;
        int start_t = start_t_imm;
        float attn_scale = attn_scale_imm;
        if (pos_dev != nullptr) {
          pos = pos_dev[0];
          const int cur_kv_len = pos + 1;
          win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
          start_t = cur_kv_len - win_len;
          float log_mult = 1.0f;
          if (is_global && win_len > 1 && inv_log_floor > 0.0f) {
            const float ratio = esimd::log(static_cast<float>(win_len)) * inv_log_floor;
            if (ratio > 1.0f) log_mult = ratio;
          }
          attn_scale = inv_sqrt_d * log_mult;
        }

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        // Load Q[head], apply optional q_clip_scale, QK-clip, and attn_scale.
        esimd::simd<float, kHalfDim> q0;
        esimd::simd<float, kHalfDim> q1;
        {
          const sycl::half* q_ptr = q_in + static_cast<size_t>(head) * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kLoadProps);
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

        // Preload r_in[head, 0..d_rel-1] * rel_scale once per thread for fast
        // vectorized projected relative-position bias (d_rel <= 16).
        esimd::simd<float, 16> r_scaled = 0.0f;
        const bool fast_proj16 =
            kProjectedRel && (rel_logits_proj != nullptr) && (d_rel > 0) && (d_rel <= 16);
        if constexpr (kProjectedRel) {
          if (fast_proj16) {
            const sycl::half* r_row = r_in + static_cast<size_t>(head) * d_rel;
            if (d_rel == 16) {
              r_scaled =
                  esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(r_row)) * rel_scale;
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

          int t = t_begin;
          // For projected rel-bias, cache 16-element aligned distance blocks
          // [dist_blk .. dist_blk+15] (32B aligned) via coalesced SIMD16 loads.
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
                        const esimd::simd<sycl::half, 16> p0 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p1 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 1) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p2 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 2) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p3 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 3) * rel_ext + dist_blk,
                            kRelLoadProps);
                        acc += static_cast<float>(r_scaled[k]) * esimd::simd<float, 16>(p0);
                        acc += static_cast<float>(r_scaled[k + 1]) * esimd::simd<float, 16>(p1);
                        acc += static_cast<float>(r_scaled[k + 2]) * esimd::simd<float, 16>(p2);
                        acc += static_cast<float>(r_scaled[k + 3]) * esimd::simd<float, 16>(p3);
                      }
                    } else {
                      for (int k = 0; k < d_rel; ++k) {
                        const esimd::simd<float, 16> pv = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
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
                  acc +=
                      static_cast<float>(r_scaled[k]) *
                      static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * rel_ext + dist]);
                }
                return clamp_scalar(acc, rel_clip);
              }
            }
            return eval_rel_bias<kProjectedRel>(pos - cur_t, head, d_rel, rel_ext, num_buckets,
                                                rel_scale, rel_clip, r_in, rel_logits_proj);
          };

          // 2-token unrolled main loop: issues 2 K + 2 V (4 x 256B) LSC loads
          // concurrently and performs 1 vectorized online-softmax update per 2 tokens.
          for (; t + 1 < t_end; t += 2) {
            const int slot0 = slot;
            int slot1 = slot + 1;
            if (is_local && slot1 == max_kv_slots) slot1 = 0;

            const size_t off0 = static_cast<size_t>(slot0) * slot_stride + kvh_off;
            const size_t off1 = static_cast<size_t>(slot1) * slot_stride + kvh_off;

            esimd::simd<sycl::half, kHeadDim> kh0 =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off0, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> kh1 =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off1, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh0 =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off0, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh1 =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off1, kLoadProps);

            float s0;
            {
              esimd::simd<float, kHalfDim> k0 = kh0.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> k1 = kh0.select<kHalfDim, 1>(kHalfDim);
              if (qk_clip > 0.0f) {
                k0 = clamp_vec(k0, qk_clip);
                k1 = clamp_vec(k1, qk_clip);
              }
              s0 = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t);
            }

            float s1;
            {
              esimd::simd<float, kHalfDim> k0 = kh1.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> k1 = kh1.select<kHalfDim, 1>(kHalfDim);
              if (qk_clip > 0.0f) {
                k0 = clamp_vec(k0, qk_clip);
                k1 = clamp_vec(k1, qk_clip);
              }
              s1 = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t + 1);
            }

            const float blk_max = (s0 > s1) ? s0 : s1;
            const float new_max = (blk_max > m_max) ? blk_max : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p1 = esimd::exp(s1 - new_max);

            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vh0.select<kHalfDim, 1>(0)) * p0 +
                 esimd::simd<float, kHalfDim>(vh1.select<kHalfDim, 1>(0)) * p1;
            o1 = o1 * exp_old +
                 esimd::simd<float, kHalfDim>(vh0.select<kHalfDim, 1>(kHalfDim)) * p0 +
                 esimd::simd<float, kHalfDim>(vh1.select<kHalfDim, 1>(kHalfDim)) * p1;
            l_sum = l_sum * exp_old + p0 + p1;
            m_max = new_max;

            slot = slot1 + 1;
            if (is_local && slot == max_kv_slots) slot = 0;
          }

          // Remainder single token if (t_end - t_begin) is odd.
          if (t < t_end) {
            const size_t off = static_cast<size_t>(slot) * slot_stride + kvh_off;
            esimd::simd<sycl::half, kHeadDim> kh =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off, kLoadProps);

            esimd::simd<float, kHalfDim> k0 = kh.select<kHalfDim, 1>(0);
            esimd::simd<float, kHalfDim> k1 = kh.select<kHalfDim, 1>(kHalfDim);
            if (qk_clip > 0.0f) {
              k0 = clamp_vec(k0, qk_clip);
              k1 = clamp_vec(k1, qk_clip);
            }
            const float s0 =
                esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t);

            const float new_max = (s0 > m_max) ? s0 : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);

            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vh.select<kHalfDim, 1>(0)) * p0;
            o1 = o1 * exp_old + esimd::simd<float, kHalfDim>(vh.select<kHalfDim, 1>(kHalfDim)) * p0;
            l_sum = l_sum * exp_old + p0;
            m_max = new_max;
          }
        }

        sycl::half* dst = out + static_cast<size_t>(head) * kHeadDim;

        if constexpr (SPLIT_KV == 1) {
          float out_scale = 0.0f;
          if (sinks != nullptr) {
            const float sink_logit = static_cast<float>(sinks[head]);
            const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
            const float kv_exp = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
            const float sink_exp = esimd::exp(sink_logit - final_max);
            const float final_l = l_sum * kv_exp + sink_exp;
            out_scale = (final_l > 0.0f) ? (kv_exp / final_l) : 0.0f;
          } else {
            out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
          }
          o0 *= out_scale;
          o1 *= out_scale;

          if (gate_in != nullptr) {
            const sycl::half* g_ptr = gate_in + static_cast<size_t>(head) * kHeadDim;
            esimd::simd<sycl::half, kHeadDim> gh =
                esimd::block_load<sycl::half, kHeadDim>(g_ptr, kLoadProps);
            o0 *= esimd_sigmoid(esimd::simd<float, kHalfDim>(gh.select<kHalfDim, 1>(0)));
            o1 *= esimd_sigmoid(esimd::simd<float, kHalfDim>(gh.select<kHalfDim, 1>(kHalfDim)));
          }

          esimd::simd<sycl::half, kHeadDim> out_h;
          out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(o0);
          out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(o1);
          esimd::block_store<sycl::half, kHeadDim>(dst, out_h, kStoreProps);
        } else {
          // SLM reduction across SPLIT_KV threads + sink + optional output gate.
          constexpr int kMergeThreads = (SPLIT_KV >= 8) ? 8 : SPLIT_KV;
          constexpr int kChunkD = kHeadDim / kMergeThreads;

          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(m_max));
          esimd::slm_block_store<float, 1>(64u + static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(l_sum));
          if (l_sum > 0.0f) {
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u, o0);
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u + 256u,
                                                    o1);
          }
          esimd::barrier();

          if (s < kMergeThreads) {
            const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(0u);
            const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(64u);
            float g_max = esimd::hmax<float>(m_all);
            const bool has_sink = (sinks != nullptr);
            const float sink_logit = has_sink ? static_cast<float>(sinks[head]) : -1e30f;
            if (has_sink && sink_logit > g_max) {
              g_max = sink_logit;
            }

            esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
            w_all.merge(0.0f, l_all <= 0.0f);
            float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
            if (has_sink) {
              g_l += esimd::exp(sink_logit - g_max);
            }
            const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            w_all *= inv_l;

            esimd::simd<float, kChunkD> acc = 0.0f;
            const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
            for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
              const float w = static_cast<float>(w_all[ks_id]);
              if (w > 0.0f) {
                acc += esimd::slm_block_load<float, kChunkD>(
                           128u + static_cast<uint32_t>(ks_id) * 512u + d_byte_off) *
                       w;
              }
            }

            if (gate_in != nullptr) {
              const sycl::half* g_ptr =
                  gate_in + static_cast<size_t>(head) * kHeadDim + static_cast<size_t>(s * kChunkD);
              esimd::simd<float, kChunkD> g = esimd::block_load<sycl::half, kChunkD>(g_ptr);
              acc *= esimd_sigmoid(g);
            }

            esimd::block_store<sycl::half, kChunkD>(dst + static_cast<size_t>(s * kChunkD),
                                                    esimd::simd<sycl::half, kChunkD>(acc),
                                                    kStoreProps);
          }
        }
      });
}

}  // namespace

sycl::event launch_inkling_attn_decode(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, const int32_t* pos_dev, int force_split_kv) {
  if (p.head_dim != kHeadDim || p.num_heads <= 0 || p.num_kv_heads <= 0 ||
      (p.num_heads % p.num_kv_heads) != 0 || p.max_kv_slots <= 0 ||
      (pos_dev == nullptr && p.kv_len < 0)) {
    throw std::invalid_argument("launch_inkling_attn_decode: invalid InklingAttnParams");
  }

  const bool is_local = (!p.is_global && p.swa_window > 0);
  const int win_len = is_local ? std::min(p.kv_len, p.swa_window) : p.kv_len;
  const int start_t = p.kv_len - win_len;

  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(p.head_dim));
  const float inv_log_floor =
      (p.log_scale_floor > 1.0f) ? (1.0f / std::log(p.log_scale_floor)) : 0.0f;
  float log_mult = 1.0f;
  if (p.is_global && win_len > 1 && inv_log_floor > 0.0f) {
    const float ratio = std::log(static_cast<float>(win_len)) * inv_log_floor;
    if (ratio > 1.0f) log_mult = ratio;
  }
  const float attn_scale = inv_sqrt_d * log_mult;

  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : p.swa_window;
  const bool use_projected_rel =
      (r_in != nullptr && rel_logits_proj != nullptr && p.d_rel > 0 && rel_ext > 0);

  const int sk = (force_split_kv > 0) ? force_split_kv : ((win_len <= 24) ? 1 : 16);

  auto dispatch = [&](auto proj_tag) -> sycl::event {
    constexpr bool kProj = decltype(proj_tag)::value;
    if (sk <= 1) {
      return launch_inkling_attn_decode_impl<1, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, win_len, start_t, attn_scale, pos_dev, inv_sqrt_d, inv_log_floor);
    } else if (sk <= 4) {
      return launch_inkling_attn_decode_impl<4, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, win_len, start_t, attn_scale, pos_dev, inv_sqrt_d, inv_log_floor);
    } else if (sk <= 8) {
      return launch_inkling_attn_decode_impl<8, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, win_len, start_t, attn_scale, pos_dev, inv_sqrt_d, inv_log_floor);
    } else {
      return launch_inkling_attn_decode_impl<16, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, win_len, start_t, attn_scale, pos_dev, inv_sqrt_d, inv_log_floor);
    }
  };

  if (use_projected_rel) {
    return dispatch(std::true_type{});
  } else {
    return dispatch(std::false_type{});
  }
}

namespace {

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_verify_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "SPLIT_KV must be 1, 4, 8, or 16");
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;

  const int num_heads = p.num_heads;
  const int num_kv_heads = p.num_kv_heads;
  const int gqa_ratio = num_heads / num_kv_heads;
  const int d_rel = p.d_rel;
  const int swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots;
  const int pos_start = p.pos;
  const float qk_clip = p.qk_clip;
  const float rel_clip = p.rel_clip;
  const bool is_global = p.is_global;
  const bool is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
  const size_t out_tok_stride = static_cast<size_t>(num_heads) * kHeadDim;

  const size_t num_wgs = static_cast<size_t>(m) * static_cast<size_t>(num_heads);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(num_wgs, static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) {
          esimd::slm_init<kHeadSlmBytes>();
        }

        const int wg = static_cast<int>(item.get_group(0));
        const int tok_idx = wg / num_heads;
        const int head = wg - tok_idx * num_heads;
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;

        const int pos = pos_start + tok_idx;
        const int cur_kv_len = pos + 1;
        const int win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
        const int start_t = cur_kv_len - win_len;
        float log_mult = 1.0f;
        if (is_global && win_len > 1 && inv_log_floor > 0.0f) {
          const float ratio = esimd::log(static_cast<float>(win_len)) * inv_log_floor;
          if (ratio > 1.0f) log_mult = ratio;
        }
        const float attn_scale = inv_sqrt_d * log_mult;

        const sycl::half* q_tok =
            q_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(q_stride);
        const sycl::half* r_tok =
            (r_in != nullptr)
                ? (r_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(r_stride))
                : nullptr;
        const sycl::half* gate_tok =
            (gate_in != nullptr)
                ? (gate_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(gate_stride))
                : nullptr;
        const sycl::half* sinks_tok =
            (sinks != nullptr)
                ? (sinks + static_cast<size_t>(tok_idx) * static_cast<size_t>(sinks_stride))
                : nullptr;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        esimd::simd<float, kHalfDim> q0;
        esimd::simd<float, kHalfDim> q1;
        {
          const sycl::half* q_ptr = q_tok + static_cast<size_t>(head) * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kLoadProps);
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
              r_scaled =
                  esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(r_row)) * rel_scale;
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
                        const esimd::simd<sycl::half, 16> p0 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p1 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 1) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p2 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 2) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p3 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 3) * rel_ext + dist_blk,
                            kRelLoadProps);
                        acc += static_cast<float>(r_scaled[k]) * esimd::simd<float, 16>(p0);
                        acc += static_cast<float>(r_scaled[k + 1]) * esimd::simd<float, 16>(p1);
                        acc += static_cast<float>(r_scaled[k + 2]) * esimd::simd<float, 16>(p2);
                        acc += static_cast<float>(r_scaled[k + 3]) * esimd::simd<float, 16>(p3);
                      }
                    } else {
                      for (int k = 0; k < d_rel; ++k) {
                        const esimd::simd<float, 16> pv = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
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
                  acc +=
                      static_cast<float>(r_scaled[k]) *
                      static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * rel_ext + dist]);
                }
                return clamp_scalar(acc, rel_clip);
              }
            }
            return eval_rel_bias<kProjectedRel>(pos - cur_t, head, d_rel, rel_ext, num_buckets,
                                                rel_scale, rel_clip, r_tok, rel_logits_proj);
          };

          for (; t + 1 < t_end; t += 2) {
            const int slot0 = slot;
            int slot1 = slot + 1;
            if (is_local && slot1 == max_kv_slots) slot1 = 0;

            const size_t off0 = static_cast<size_t>(slot0) * slot_stride + kvh_off;
            const size_t off1 = static_cast<size_t>(slot1) * slot_stride + kvh_off;

            esimd::simd<sycl::half, kHeadDim> kh0 =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off0, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> kh1 =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off1, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh0 =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off0, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh1 =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off1, kLoadProps);

            float s0;
            {
              esimd::simd<float, kHalfDim> k0 = kh0.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> k1 = kh0.select<kHalfDim, 1>(kHalfDim);
              if (qk_clip > 0.0f) {
                k0 = clamp_vec(k0, qk_clip);
                k1 = clamp_vec(k1, qk_clip);
              }
              s0 = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t);
            }

            float s1;
            {
              esimd::simd<float, kHalfDim> k0 = kh1.select<kHalfDim, 1>(0);
              esimd::simd<float, kHalfDim> k1 = kh1.select<kHalfDim, 1>(kHalfDim);
              if (qk_clip > 0.0f) {
                k0 = clamp_vec(k0, qk_clip);
                k1 = clamp_vec(k1, qk_clip);
              }
              s1 = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t + 1);
            }

            const float blk_max = (s0 > s1) ? s0 : s1;
            const float new_max = (blk_max > m_max) ? blk_max : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p1 = esimd::exp(s1 - new_max);

            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vh0.select<kHalfDim, 1>(0)) * p0 +
                 esimd::simd<float, kHalfDim>(vh1.select<kHalfDim, 1>(0)) * p1;
            o1 = o1 * exp_old +
                 esimd::simd<float, kHalfDim>(vh0.select<kHalfDim, 1>(kHalfDim)) * p0 +
                 esimd::simd<float, kHalfDim>(vh1.select<kHalfDim, 1>(kHalfDim)) * p1;
            l_sum = l_sum * exp_old + p0 + p1;
            m_max = new_max;

            slot = slot1 + 1;
            if (is_local && slot == max_kv_slots) slot = 0;
          }

          if (t < t_end) {
            const size_t off = static_cast<size_t>(slot) * slot_stride + kvh_off;
            esimd::simd<sycl::half, kHeadDim> kh =
                esimd::block_load<sycl::half, kHeadDim>(k_cache + off, kLoadProps);
            esimd::simd<sycl::half, kHeadDim> vh =
                esimd::block_load<sycl::half, kHeadDim>(v_cache + off, kLoadProps);

            esimd::simd<float, kHalfDim> k0 = kh.select<kHalfDim, 1>(0);
            esimd::simd<float, kHalfDim> k1 = kh.select<kHalfDim, 1>(kHalfDim);
            if (qk_clip > 0.0f) {
              k0 = clamp_vec(k0, qk_clip);
              k1 = clamp_vec(k1, qk_clip);
            }
            const float s0 =
                esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) + get_rel_bias(t);

            const float new_max = (s0 > m_max) ? s0 : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);

            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vh.select<kHalfDim, 1>(0)) * p0;
            o1 = o1 * exp_old + esimd::simd<float, kHalfDim>(vh.select<kHalfDim, 1>(kHalfDim)) * p0;
            l_sum = l_sum * exp_old + p0;
            m_max = new_max;
          }
        }

        sycl::half* dst = out + static_cast<size_t>(tok_idx) * out_tok_stride +
                          static_cast<size_t>(head) * kHeadDim;

        if constexpr (SPLIT_KV == 1) {
          float out_scale = 0.0f;
          if (sinks_tok != nullptr) {
            const float sink_logit = static_cast<float>(sinks_tok[head]);
            const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
            const float kv_exp = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
            const float sink_exp = esimd::exp(sink_logit - final_max);
            const float final_l = l_sum * kv_exp + sink_exp;
            out_scale = (final_l > 0.0f) ? (kv_exp / final_l) : 0.0f;
          } else {
            out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
          }
          o0 *= out_scale;
          o1 *= out_scale;

          if (gate_tok != nullptr) {
            const sycl::half* g_ptr = gate_tok + static_cast<size_t>(head) * kHeadDim;
            esimd::simd<sycl::half, kHeadDim> gh =
                esimd::block_load<sycl::half, kHeadDim>(g_ptr, kLoadProps);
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

          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(m_max));
          esimd::slm_block_store<float, 1>(64u + static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(l_sum));
          if (l_sum > 0.0f) {
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u, o0);
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u + 256u,
                                                    o1);
          }
          esimd::barrier();

          if (s < kMergeThreads) {
            const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(0u);
            const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(64u);
            float g_max = esimd::hmax<float>(m_all);
            const bool has_sink = (sinks_tok != nullptr);
            const float sink_logit = has_sink ? static_cast<float>(sinks_tok[head]) : -1e30f;
            if (has_sink && sink_logit > g_max) {
              g_max = sink_logit;
            }

            esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
            w_all.merge(0.0f, l_all <= 0.0f);
            float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
            if (has_sink) {
              g_l += esimd::exp(sink_logit - g_max);
            }
            const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            w_all *= inv_l;

            esimd::simd<float, kChunkD> acc = 0.0f;
            const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
            for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
              const float w = static_cast<float>(w_all[ks_id]);
              if (w > 0.0f) {
                acc += esimd::slm_block_load<float, kChunkD>(
                           128u + static_cast<uint32_t>(ks_id) * 512u + d_byte_off) *
                       w;
              }
            }

            if (gate_tok != nullptr) {
              const sycl::half* g_ptr = gate_tok + static_cast<size_t>(head) * kHeadDim +
                                        static_cast<size_t>(s * kChunkD);
              esimd::simd<float, kChunkD> g = esimd::block_load<sycl::half, kChunkD>(g_ptr);
              acc *= esimd_sigmoid(g);
            }

            esimd::block_store<sycl::half, kChunkD>(dst + static_cast<size_t>(s * kChunkD),
                                                    esimd::simd<sycl::half, kChunkD>(acc),
                                                    kStoreProps);
          }
        }
      });
}

}  // namespace

sycl::event launch_inkling_attn_verify(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const sycl::half* k_cache, const sycl::half* v_cache, const sycl::half* q_clip_scale,
    const sycl::half* rel_logits_proj, const sycl::half* rel_clip_scale, const sycl::half* sinks,
    sycl::half* out, const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv) {
  if (m <= 0 || p.head_dim != kHeadDim || p.num_heads <= 0 || p.num_kv_heads <= 0 ||
      (p.num_heads % p.num_kv_heads) != 0 || p.max_kv_slots <= 0) {
    throw std::invalid_argument("launch_inkling_attn_verify: invalid InklingAttnParams or m");
  }

  const bool is_local = (!p.is_global && p.swa_window > 0);
  const int max_kv_len = p.pos + m;
  const int win_len = is_local ? std::min(max_kv_len, p.swa_window) : max_kv_len;

  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(p.head_dim));
  const float inv_log_floor =
      (p.log_scale_floor > 1.0f) ? (1.0f / std::log(p.log_scale_floor)) : 0.0f;

  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : p.swa_window;
  const bool use_projected_rel =
      (r_in != nullptr && rel_logits_proj != nullptr && p.d_rel > 0 && rel_ext > 0);

  const int sk = (force_split_kv > 0) ? force_split_kv : ((win_len <= 24) ? 1 : 16);

  auto dispatch = [&](auto proj_tag) -> sycl::event {
    constexpr bool kProj = decltype(proj_tag)::value;
    if (sk <= 1) {
      return launch_inkling_attn_verify_impl<1, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride, inv_sqrt_d,
          inv_log_floor);
    } else if (sk <= 4) {
      return launch_inkling_attn_verify_impl<4, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride, inv_sqrt_d,
          inv_log_floor);
    } else if (sk <= 8) {
      return launch_inkling_attn_verify_impl<8, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride, inv_sqrt_d,
          inv_log_floor);
    } else {
      return launch_inkling_attn_verify_impl<16, kProj>(
          q, q_in, r_in, gate_in, k_cache, v_cache, q_clip_scale, rel_logits_proj, rel_clip_scale,
          sinks, out, p, m, q_stride, r_stride, gate_stride, sinks_stride, inv_sqrt_d,
          inv_log_floor);
    }
  };

  if (use_projected_rel) {
    return dispatch(std::true_type{});
  } else {
    return dispatch(std::false_type{});
  }
}

namespace {

template <int SPLIT_KV, bool kProjectedRel>
sycl::event launch_inkling_attn_decode_q8_impl(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int win_len_imm, int start_t_imm, float attn_scale_imm,
    const int32_t* pos_dev, float inv_sqrt_d, float inv_log_floor) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "SPLIT_KV must be 1, 4, 8, or 16");
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;

  const int num_heads = p.num_heads;
  const int num_kv_heads = p.num_kv_heads;
  const int gqa_ratio = num_heads / num_kv_heads;
  const int d_rel = p.d_rel;
  const int swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots;
  const int pos_imm = p.pos;
  const float qk_clip = p.qk_clip;
  const float rel_clip = p.rel_clip;
  const bool is_global = p.is_global;
  const bool is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
  const size_t scale_slot_stride = static_cast<size_t>(num_kv_heads);

  const size_t num_wgs = static_cast<size_t>(num_heads);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(num_wgs, static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) {
          esimd::slm_init<kHeadSlmBytes>();
        }

        const int head = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;

        int pos = pos_imm;
        int win_len = win_len_imm;
        int start_t = start_t_imm;
        float attn_scale = attn_scale_imm;
        if (pos_dev != nullptr) {
          pos = pos_dev[0];
          const int cur_kv_len = pos + 1;
          win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
          start_t = cur_kv_len - win_len;
          float log_mult = 1.0f;
          if (is_global && win_len > 1 && inv_log_floor > 0.0f) {
            const float ratio = esimd::log(static_cast<float>(win_len)) * inv_log_floor;
            if (ratio > 1.0f) log_mult = ratio;
          }
          attn_scale = inv_sqrt_d * log_mult;
        }

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        esimd::simd<float, kHalfDim> q0;
        esimd::simd<float, kHalfDim> q1;
        {
          const sycl::half* q_ptr = q_in + static_cast<size_t>(head) * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kLoadProps);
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
            const sycl::half* r_row = r_in + static_cast<size_t>(head) * d_rel;
            if (d_rel == 16) {
              r_scaled =
                  esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(r_row)) * rel_scale;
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
                        const esimd::simd<sycl::half, 16> p0 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p1 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 1) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p2 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 2) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p3 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 3) * rel_ext + dist_blk,
                            kRelLoadProps);
                        acc += static_cast<float>(r_scaled[k]) * esimd::simd<float, 16>(p0);
                        acc += static_cast<float>(r_scaled[k + 1]) * esimd::simd<float, 16>(p1);
                        acc += static_cast<float>(r_scaled[k + 2]) * esimd::simd<float, 16>(p2);
                        acc += static_cast<float>(r_scaled[k + 3]) * esimd::simd<float, 16>(p3);
                      }
                    } else {
                      for (int k = 0; k < d_rel; ++k) {
                        const esimd::simd<float, 16> pv = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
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
                  acc +=
                      static_cast<float>(r_scaled[k]) *
                      static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * rel_ext + dist]);
                }
                return clamp_scalar(acc, rel_clip);
              }
            }
            return eval_rel_bias<kProjectedRel>(pos - cur_t, head, d_rel, rel_ext, num_buckets,
                                                rel_scale, rel_clip, r_in, rel_logits_proj);
          };

          auto dot_qk_q8 = [&](esimd::simd<uint32_t, 32>& kw, float ks)
                               SYCL_ESIMD_FUNCTION -> float {
            auto kb = kw.bit_cast_view<int8_t>();
            esimd::simd<float, kHalfDim> k0 = kb.select<kHalfDim, 1>(0);
            esimd::simd<float, kHalfDim> k1 = kb.select<kHalfDim, 1>(kHalfDim);
            if (qk_clip > 0.0f) {
              k0 = clamp_vec(k0 * ks, qk_clip);
              k1 = clamp_vec(k1 * ks, qk_clip);
              return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
            }
            return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) * ks;
          };

          for (; t + 1 < t_end; t += 2) {
            const int slot0 = slot;
            int slot1 = slot + 1;
            if (is_local && slot1 == max_kv_slots) slot1 = 0;

            const size_t off0 = static_cast<size_t>(slot0) * slot_stride + kvh_off;
            const size_t off1 = static_cast<size_t>(slot1) * slot_stride + kvh_off;
            const size_t sc0 = static_cast<size_t>(slot0) * scale_slot_stride + kvh_sc_off;
            const size_t sc1 = static_cast<size_t>(slot1) * scale_slot_stride + kvh_sc_off;

            esimd::simd<uint32_t, 32> kw0 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off0), kLoadProps);
            esimd::simd<uint32_t, 32> kw1 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off1), kLoadProps);
            esimd::simd<uint32_t, 32> vw0 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off0), kLoadProps);
            esimd::simd<uint32_t, 32> vw1 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off1), kLoadProps);
            const float ks0 = k_scales[sc0];
            const float ks1 = k_scales[sc1];
            const float vs0 = v_scales[sc0];
            const float vs1 = v_scales[sc1];

            const float s0 = dot_qk_q8(kw0, ks0) + get_rel_bias(t);
            const float s1 = dot_qk_q8(kw1, ks1) + get_rel_bias(t + 1);

            const float blk_max = (s0 > s1) ? s0 : s1;
            const float new_max = (blk_max > m_max) ? blk_max : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p1 = esimd::exp(s1 - new_max);
            const float p0v = p0 * vs0;
            const float p1v = p1 * vs1;

            auto vb0 = vw0.bit_cast_view<int8_t>();
            auto vb1 = vw1.bit_cast_view<int8_t>();
            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vb0.select<kHalfDim, 1>(0)) * p0v +
                 esimd::simd<float, kHalfDim>(vb1.select<kHalfDim, 1>(0)) * p1v;
            o1 = o1 * exp_old +
                 esimd::simd<float, kHalfDim>(vb0.select<kHalfDim, 1>(kHalfDim)) * p0v +
                 esimd::simd<float, kHalfDim>(vb1.select<kHalfDim, 1>(kHalfDim)) * p1v;
            l_sum = l_sum * exp_old + p0 + p1;
            m_max = new_max;

            slot = slot1 + 1;
            if (is_local && slot == max_kv_slots) slot = 0;
          }

          if (t < t_end) {
            const size_t off = static_cast<size_t>(slot) * slot_stride + kvh_off;
            const size_t sc = static_cast<size_t>(slot) * scale_slot_stride + kvh_sc_off;
            esimd::simd<uint32_t, 32> kw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off), kLoadProps);
            esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off), kLoadProps);
            const float ks = k_scales[sc];
            const float vs = v_scales[sc];

            const float s0 = dot_qk_q8(kw, ks) + get_rel_bias(t);
            const float new_max = (s0 > m_max) ? s0 : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p0v = p0 * vs;

            auto vb = vw.bit_cast_view<int8_t>();
            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vb.select<kHalfDim, 1>(0)) * p0v;
            o1 =
                o1 * exp_old + esimd::simd<float, kHalfDim>(vb.select<kHalfDim, 1>(kHalfDim)) * p0v;
            l_sum = l_sum * exp_old + p0;
            m_max = new_max;
          }
        }

        sycl::half* dst = out + static_cast<size_t>(head) * kHeadDim;

        if constexpr (SPLIT_KV == 1) {
          float out_scale = 0.0f;
          if (sinks != nullptr) {
            const float sink_logit = static_cast<float>(sinks[head]);
            const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
            const float kv_exp = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
            const float sink_exp = esimd::exp(sink_logit - final_max);
            const float final_l = l_sum * kv_exp + sink_exp;
            out_scale = (final_l > 0.0f) ? (kv_exp / final_l) : 0.0f;
          } else {
            out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
          }
          o0 *= out_scale;
          o1 *= out_scale;

          if (gate_in != nullptr) {
            const sycl::half* g_ptr = gate_in + static_cast<size_t>(head) * kHeadDim;
            esimd::simd<sycl::half, kHeadDim> gh =
                esimd::block_load<sycl::half, kHeadDim>(g_ptr, kLoadProps);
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

          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(m_max));
          esimd::slm_block_store<float, 1>(64u + static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(l_sum));
          if (l_sum > 0.0f) {
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u, o0);
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u + 256u,
                                                    o1);
          }
          esimd::barrier();

          if (s < kMergeThreads) {
            const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(0u);
            const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(64u);
            float g_max = esimd::hmax<float>(m_all);
            const bool has_sink = (sinks != nullptr);
            const float sink_logit = has_sink ? static_cast<float>(sinks[head]) : -1e30f;
            if (has_sink && sink_logit > g_max) {
              g_max = sink_logit;
            }

            esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
            w_all.merge(0.0f, l_all <= 0.0f);
            float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
            if (has_sink) {
              g_l += esimd::exp(sink_logit - g_max);
            }
            const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            w_all *= inv_l;

            esimd::simd<float, kChunkD> acc = 0.0f;
            const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
            for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
              const float w = static_cast<float>(w_all[ks_id]);
              if (w > 0.0f) {
                acc += esimd::slm_block_load<float, kChunkD>(
                           128u + static_cast<uint32_t>(ks_id) * 512u + d_byte_off) *
                       w;
              }
            }

            if (gate_in != nullptr) {
              const sycl::half* g_ptr =
                  gate_in + static_cast<size_t>(head) * kHeadDim + static_cast<size_t>(s * kChunkD);
              esimd::simd<float, kChunkD> g = esimd::block_load<sycl::half, kChunkD>(g_ptr);
              acc *= esimd_sigmoid(g);
            }

            esimd::block_store<sycl::half, kChunkD>(dst + static_cast<size_t>(s * kChunkD),
                                                    esimd::simd<sycl::half, kChunkD>(acc),
                                                    kStoreProps);
          }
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
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "SPLIT_KV must be 1, 4, 8, or 16");
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;

  const int num_heads = p.num_heads;
  const int num_kv_heads = p.num_kv_heads;
  const int gqa_ratio = num_heads / num_kv_heads;
  const int d_rel = p.d_rel;
  const int swa_window = p.swa_window;
  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : swa_window;
  const int max_kv_slots = p.max_kv_slots;
  const int pos_start = p.pos;
  const float qk_clip = p.qk_clip;
  const float rel_clip = p.rel_clip;
  const bool is_global = p.is_global;
  const bool is_local = (!is_global && swa_window > 0);
  const int num_buckets = (d_rel > 0) ? d_rel : rel_ext;
  const size_t slot_stride = static_cast<size_t>(num_kv_heads) * kHeadDim;
  const size_t scale_slot_stride = static_cast<size_t>(num_kv_heads);
  const size_t out_tok_stride = static_cast<size_t>(num_heads) * kHeadDim;

  const size_t num_wgs = static_cast<size_t>(m) * static_cast<size_t>(num_heads);

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(num_wgs, static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) {
          esimd::slm_init<kHeadSlmBytes>();
        }

        const int wg = static_cast<int>(item.get_group(0));
        const int tok_idx = wg / num_heads;
        const int head = wg - tok_idx * num_heads;
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;

        const int pos = pos_start + tok_idx;
        const int cur_kv_len = pos + 1;
        const int win_len = (is_local && cur_kv_len > swa_window) ? swa_window : cur_kv_len;
        const int start_t = cur_kv_len - win_len;
        float log_mult = 1.0f;
        if (is_global && win_len > 1 && inv_log_floor > 0.0f) {
          const float ratio = esimd::log(static_cast<float>(win_len)) * inv_log_floor;
          if (ratio > 1.0f) log_mult = ratio;
        }
        const float attn_scale = inv_sqrt_d * log_mult;

        const sycl::half* q_tok =
            q_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(q_stride);
        const sycl::half* r_tok =
            (r_in != nullptr)
                ? (r_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(r_stride))
                : nullptr;
        const sycl::half* gate_tok =
            (gate_in != nullptr)
                ? (gate_in + static_cast<size_t>(tok_idx) * static_cast<size_t>(gate_stride))
                : nullptr;
        const sycl::half* sinks_tok =
            (sinks != nullptr)
                ? (sinks + static_cast<size_t>(tok_idx) * static_cast<size_t>(sinks_stride))
                : nullptr;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream32;

        esimd::simd<float, kHalfDim> q0;
        esimd::simd<float, kHalfDim> q1;
        {
          const sycl::half* q_ptr = q_tok + static_cast<size_t>(head) * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kLoadProps);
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
              r_scaled =
                  esimd::simd<float, 16>(esimd::block_load<sycl::half, 16>(r_row)) * rel_scale;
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
                        const esimd::simd<sycl::half, 16> p0 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p1 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 1) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p2 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 2) * rel_ext + dist_blk,
                            kRelLoadProps);
                        const esimd::simd<sycl::half, 16> p3 = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k + 3) * rel_ext + dist_blk,
                            kRelLoadProps);
                        acc += static_cast<float>(r_scaled[k]) * esimd::simd<float, 16>(p0);
                        acc += static_cast<float>(r_scaled[k + 1]) * esimd::simd<float, 16>(p1);
                        acc += static_cast<float>(r_scaled[k + 2]) * esimd::simd<float, 16>(p2);
                        acc += static_cast<float>(r_scaled[k + 3]) * esimd::simd<float, 16>(p3);
                      }
                    } else {
                      for (int k = 0; k < d_rel; ++k) {
                        const esimd::simd<float, 16> pv = esimd::block_load<sycl::half, 16>(
                            rel_logits_proj + static_cast<size_t>(k) * rel_ext + dist_blk,
                            kRelLoadProps);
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
                  acc +=
                      static_cast<float>(r_scaled[k]) *
                      static_cast<float>(rel_logits_proj[static_cast<size_t>(k) * rel_ext + dist]);
                }
                return clamp_scalar(acc, rel_clip);
              }
            }
            return eval_rel_bias<kProjectedRel>(pos - cur_t, head, d_rel, rel_ext, num_buckets,
                                                rel_scale, rel_clip, r_tok, rel_logits_proj);
          };

          auto dot_qk_q8 = [&](esimd::simd<uint32_t, 32>& kw, float ks)
                               SYCL_ESIMD_FUNCTION -> float {
            auto kb = kw.bit_cast_view<int8_t>();
            esimd::simd<float, kHalfDim> k0 = kb.select<kHalfDim, 1>(0);
            esimd::simd<float, kHalfDim> k1 = kb.select<kHalfDim, 1>(kHalfDim);
            if (qk_clip > 0.0f) {
              k0 = clamp_vec(k0 * ks, qk_clip);
              k1 = clamp_vec(k1 * ks, qk_clip);
              return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
            }
            return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{}) * ks;
          };

          for (; t + 1 < t_end; t += 2) {
            const int slot0 = slot;
            int slot1 = slot + 1;
            if (is_local && slot1 == max_kv_slots) slot1 = 0;

            const size_t off0 = static_cast<size_t>(slot0) * slot_stride + kvh_off;
            const size_t off1 = static_cast<size_t>(slot1) * slot_stride + kvh_off;
            const size_t sc0 = static_cast<size_t>(slot0) * scale_slot_stride + kvh_sc_off;
            const size_t sc1 = static_cast<size_t>(slot1) * scale_slot_stride + kvh_sc_off;

            esimd::simd<uint32_t, 32> kw0 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off0), kLoadProps);
            esimd::simd<uint32_t, 32> kw1 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off1), kLoadProps);
            esimd::simd<uint32_t, 32> vw0 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off0), kLoadProps);
            esimd::simd<uint32_t, 32> vw1 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off1), kLoadProps);
            const float ks0 = k_scales[sc0];
            const float ks1 = k_scales[sc1];
            const float vs0 = v_scales[sc0];
            const float vs1 = v_scales[sc1];

            const float s0 = dot_qk_q8(kw0, ks0) + get_rel_bias(t);
            const float s1 = dot_qk_q8(kw1, ks1) + get_rel_bias(t + 1);

            const float blk_max = (s0 > s1) ? s0 : s1;
            const float new_max = (blk_max > m_max) ? blk_max : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p1 = esimd::exp(s1 - new_max);
            const float p0v = p0 * vs0;
            const float p1v = p1 * vs1;

            auto vb0 = vw0.bit_cast_view<int8_t>();
            auto vb1 = vw1.bit_cast_view<int8_t>();
            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vb0.select<kHalfDim, 1>(0)) * p0v +
                 esimd::simd<float, kHalfDim>(vb1.select<kHalfDim, 1>(0)) * p1v;
            o1 = o1 * exp_old +
                 esimd::simd<float, kHalfDim>(vb0.select<kHalfDim, 1>(kHalfDim)) * p0v +
                 esimd::simd<float, kHalfDim>(vb1.select<kHalfDim, 1>(kHalfDim)) * p1v;
            l_sum = l_sum * exp_old + p0 + p1;
            m_max = new_max;

            slot = slot1 + 1;
            if (is_local && slot == max_kv_slots) slot = 0;
          }

          if (t < t_end) {
            const size_t off = static_cast<size_t>(slot) * slot_stride + kvh_off;
            const size_t sc = static_cast<size_t>(slot) * scale_slot_stride + kvh_sc_off;
            esimd::simd<uint32_t, 32> kw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_cache + off), kLoadProps);
            esimd::simd<uint32_t, 32> vw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_cache + off), kLoadProps);
            const float ks = k_scales[sc];
            const float vs = v_scales[sc];

            const float s0 = dot_qk_q8(kw, ks) + get_rel_bias(t);
            const float new_max = (s0 > m_max) ? s0 : m_max;
            const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
            const float p0 = esimd::exp(s0 - new_max);
            const float p0v = p0 * vs;

            auto vb = vw.bit_cast_view<int8_t>();
            o0 = o0 * exp_old + esimd::simd<float, kHalfDim>(vb.select<kHalfDim, 1>(0)) * p0v;
            o1 =
                o1 * exp_old + esimd::simd<float, kHalfDim>(vb.select<kHalfDim, 1>(kHalfDim)) * p0v;
            l_sum = l_sum * exp_old + p0;
            m_max = new_max;
          }
        }

        sycl::half* dst = out + static_cast<size_t>(tok_idx) * out_tok_stride +
                          static_cast<size_t>(head) * kHeadDim;

        if constexpr (SPLIT_KV == 1) {
          float out_scale = 0.0f;
          if (sinks_tok != nullptr) {
            const float sink_logit = static_cast<float>(sinks_tok[head]);
            const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
            const float kv_exp = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
            const float sink_exp = esimd::exp(sink_logit - final_max);
            const float final_l = l_sum * kv_exp + sink_exp;
            out_scale = (final_l > 0.0f) ? (kv_exp / final_l) : 0.0f;
          } else {
            out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
          }
          o0 *= out_scale;
          o1 *= out_scale;

          if (gate_tok != nullptr) {
            const sycl::half* g_ptr = gate_tok + static_cast<size_t>(head) * kHeadDim;
            esimd::simd<sycl::half, kHeadDim> gh =
                esimd::block_load<sycl::half, kHeadDim>(g_ptr, kLoadProps);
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

          esimd::slm_block_store<float, 1>(static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(m_max));
          esimd::slm_block_store<float, 1>(64u + static_cast<uint32_t>(s) * 4u,
                                           esimd::simd<float, 1>(l_sum));
          if (l_sum > 0.0f) {
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u, o0);
            esimd::slm_block_store<float, kHalfDim>(128u + static_cast<uint32_t>(s) * 512u + 256u,
                                                    o1);
          }
          esimd::barrier();

          if (s < kMergeThreads) {
            const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(0u);
            const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(64u);
            float g_max = esimd::hmax<float>(m_all);
            const bool has_sink = (sinks_tok != nullptr);
            const float sink_logit = has_sink ? static_cast<float>(sinks_tok[head]) : -1e30f;
            if (has_sink && sink_logit > g_max) {
              g_max = sink_logit;
            }

            esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
            w_all.merge(0.0f, l_all <= 0.0f);
            float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
            if (has_sink) {
              g_l += esimd::exp(sink_logit - g_max);
            }
            const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
            w_all *= inv_l;

            esimd::simd<float, kChunkD> acc = 0.0f;
            const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
            for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
              const float w = static_cast<float>(w_all[ks_id]);
              if (w > 0.0f) {
                acc += esimd::slm_block_load<float, kChunkD>(
                           128u + static_cast<uint32_t>(ks_id) * 512u + d_byte_off) *
                       w;
              }
            }

            if (gate_tok != nullptr) {
              const sycl::half* g_ptr = gate_tok + static_cast<size_t>(head) * kHeadDim +
                                        static_cast<size_t>(s * kChunkD);
              esimd::simd<float, kChunkD> g = esimd::block_load<sycl::half, kChunkD>(g_ptr);
              acc *= esimd_sigmoid(g);
            }

            esimd::block_store<sycl::half, kChunkD>(dst + static_cast<size_t>(s * kChunkD),
                                                    esimd::simd<sycl::half, kChunkD>(acc),
                                                    kStoreProps);
          }
        }
      });
}

}  // namespace

sycl::event launch_inkling_attn_decode_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, const int32_t* pos_dev, int force_split_kv) {
  if (p.head_dim != kHeadDim || p.num_heads <= 0 || p.num_kv_heads <= 0 ||
      (p.num_heads % p.num_kv_heads) != 0 || p.max_kv_slots <= 0 ||
      (pos_dev == nullptr && p.kv_len < 0)) {
    throw std::invalid_argument("launch_inkling_attn_decode_q8: invalid InklingAttnParams");
  }

  const bool is_local = (!p.is_global && p.swa_window > 0);
  const int win_len = is_local ? std::min(p.kv_len, p.swa_window) : p.kv_len;
  const int start_t = p.kv_len - win_len;

  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(p.head_dim));
  const float inv_log_floor =
      (p.log_scale_floor > 1.0f) ? (1.0f / std::log(p.log_scale_floor)) : 0.0f;
  float log_mult = 1.0f;
  if (p.is_global && win_len > 1 && inv_log_floor > 0.0f) {
    const float ratio = std::log(static_cast<float>(win_len)) * inv_log_floor;
    if (ratio > 1.0f) log_mult = ratio;
  }
  const float attn_scale = inv_sqrt_d * log_mult;

  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : p.swa_window;
  const bool use_projected_rel =
      (r_in != nullptr && rel_logits_proj != nullptr && p.d_rel > 0 && rel_ext > 0);

  const int sk = (force_split_kv > 0) ? force_split_kv : ((win_len <= 24) ? 1 : 16);

  auto dispatch = [&](auto proj_tag) -> sycl::event {
    constexpr bool kProj = decltype(proj_tag)::value;
    if (sk <= 1) {
      return launch_inkling_attn_decode_q8_impl<1, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, win_len, start_t, attn_scale, pos_dev,
          inv_sqrt_d, inv_log_floor);
    } else if (sk <= 4) {
      return launch_inkling_attn_decode_q8_impl<4, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, win_len, start_t, attn_scale, pos_dev,
          inv_sqrt_d, inv_log_floor);
    } else if (sk <= 8) {
      return launch_inkling_attn_decode_q8_impl<8, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, win_len, start_t, attn_scale, pos_dev,
          inv_sqrt_d, inv_log_floor);
    } else {
      return launch_inkling_attn_decode_q8_impl<16, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, win_len, start_t, attn_scale, pos_dev,
          inv_sqrt_d, inv_log_floor);
    }
  };

  if (use_projected_rel) {
    return dispatch(std::true_type{});
  } else {
    return dispatch(std::false_type{});
  }
}

sycl::event launch_inkling_attn_verify_q8(
    sycl::queue& q, const sycl::half* q_in, const sycl::half* r_in, const sycl::half* gate_in,
    const int8_t* k_cache, const float* k_scales, const int8_t* v_cache, const float* v_scales,
    const sycl::half* q_clip_scale, const sycl::half* rel_logits_proj,
    const sycl::half* rel_clip_scale, const sycl::half* sinks, sycl::half* out,
    const InklingAttnParams& p, int m, int q_stride, int r_stride, int gate_stride,
    int sinks_stride, int force_split_kv) {
  if (m <= 0 || p.head_dim != kHeadDim || p.num_heads <= 0 || p.num_kv_heads <= 0 ||
      (p.num_heads % p.num_kv_heads) != 0 || p.max_kv_slots <= 0) {
    throw std::invalid_argument("launch_inkling_attn_verify_q8: invalid InklingAttnParams or m");
  }

  const bool is_local = (!p.is_global && p.swa_window > 0);
  const int max_kv_len = p.pos + m;
  const int win_len = is_local ? std::min(max_kv_len, p.swa_window) : max_kv_len;

  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(p.head_dim));
  const float inv_log_floor =
      (p.log_scale_floor > 1.0f) ? (1.0f / std::log(p.log_scale_floor)) : 0.0f;

  const int rel_ext = (p.rel_extent > 0) ? p.rel_extent : p.swa_window;
  const bool use_projected_rel =
      (r_in != nullptr && rel_logits_proj != nullptr && p.d_rel > 0 && rel_ext > 0);

  const int sk = (force_split_kv > 0) ? force_split_kv : ((win_len <= 24) ? 1 : 16);

  auto dispatch = [&](auto proj_tag) -> sycl::event {
    constexpr bool kProj = decltype(proj_tag)::value;
    if (sk <= 1) {
      return launch_inkling_attn_verify_q8_impl<1, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, m, q_stride, r_stride, gate_stride,
          sinks_stride, inv_sqrt_d, inv_log_floor);
    } else if (sk <= 4) {
      return launch_inkling_attn_verify_q8_impl<4, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, m, q_stride, r_stride, gate_stride,
          sinks_stride, inv_sqrt_d, inv_log_floor);
    } else if (sk <= 8) {
      return launch_inkling_attn_verify_q8_impl<8, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, m, q_stride, r_stride, gate_stride,
          sinks_stride, inv_sqrt_d, inv_log_floor);
    } else {
      return launch_inkling_attn_verify_q8_impl<16, kProj>(
          q, q_in, r_in, gate_in, k_cache, k_scales, v_cache, v_scales, q_clip_scale,
          rel_logits_proj, rel_clip_scale, sinks, out, p, m, q_stride, r_stride, gate_stride,
          sinks_stride, inv_sqrt_d, inv_log_floor);
    }
  };

  if (use_projected_rel) {
    return dispatch(std::true_type{});
  } else {
    return dispatch(std::false_type{});
  }
}

}  // namespace xedeek
