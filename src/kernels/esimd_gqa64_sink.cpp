#include "kernels/esimd_gqa64_sink.hpp"

#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int kHeadDim = 64;
constexpr int kHalfDim = 32;
constexpr int kPageTokens = 64;
constexpr float kAttnScale64 = 0.125f;  // exact 1 / sqrt(64)

inline constexpr auto kLoadProps64 = xedeek::esimd_lsc::kLoadCached64;
inline constexpr auto kLoadProps32 = xedeek::esimd_lsc::kLoadCached32;
inline constexpr auto kStoreProps64 = xedeek::esimd_lsc::kStoreStream64;
inline constexpr auto kStoreProps32 = xedeek::esimd_lsc::kStoreStream32;
inline constexpr auto kScaleLoad8 = xedeek::esimd_lsc::kLoadCached8;

ESIMD_INLINE void quantize_store_q8_hd64(const esimd::simd<float, 64>& v, int8_t* dst_data,
                                         sycl::half* dst_scale) {
  const esimd::simd<float, 64> av = esimd::abs(v);
  const float amax = esimd::hmax<float>(av);
  const float scale = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : (1.0f / 127.0f);
  const float inv_scale = 1.0f / scale;
  esimd::simd<float, 64> qf = v * inv_scale;
  qf = esimd::min(esimd::max(qf, -127.0f), 127.0f);
  esimd::simd<int32_t, 64> qi = esimd::rnde<int32_t>(qf);
  esimd::simd<int8_t, 64> qb = qi;
  esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(dst_data),
                                   qb.bit_cast_view<uint32_t>(), kStoreProps64);
  dst_scale[0] = static_cast<sycl::half>(scale);
}

ESIMD_INLINE void attn64_scalar_step(const esimd::simd<float, 64>& q, const int8_t* k_pages,
                                     const sycl::half* k_scales, const int8_t* v_pages,
                                     const sycl::half* v_scales, size_t page_scale_base,
                                     size_t page_data_base, int slot, float& m_max, float& l_sum,
                                     esimd::simd<float, 64>& o) {
  const size_t off = page_data_base + static_cast<size_t>(slot) * kHeadDim;
  esimd::simd<uint32_t, 16> k_raw = esimd::block_load<uint32_t, 16>(
      reinterpret_cast<const uint32_t*>(k_pages + off), kLoadProps64);
  esimd::simd<uint32_t, 16> v_raw = esimd::block_load<uint32_t, 16>(
      reinterpret_cast<const uint32_t*>(v_pages + off), kLoadProps64);
  const float ks = static_cast<float>(k_scales[page_scale_base + slot]);
  const float vs = static_cast<float>(v_scales[page_scale_base + slot]);
  const float score =
      esimd::reduce<float>(q * esimd::simd<float, 64>(k_raw.bit_cast_view<int8_t>()),
                           std::plus<>{}) *
      ks;
  const float new_max = (score > m_max) ? score : m_max;
  const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
  const float p = esimd::exp(score - new_max);
  o = o * exp_old + esimd::simd<float, 64>(v_raw.bit_cast_view<int8_t>()) * (p * vs);
  l_sum = l_sum * exp_old + p;
  m_max = new_max;
}

// Accumulates Q*K^T online softmax + V for one head (hd=64) across logical positions `[kv_begin, kv_end)`.
ESIMD_INLINE void attn64_accumulate_range(const esimd::simd<float, 64>& q, const int8_t* k_pages,
                                          const sycl::half* k_scales, const int8_t* v_pages,
                                          const sycl::half* v_scales, const int32_t* page_table,
                                          int n_kv, int kvh, int kv_begin, int kv_end,
                                          int swa_ring_cap, float& m_max, float& l_sum,
                                          esimd::simd<float, 64>& o) {
  if (kv_begin >= kv_end) return;

  int t = kv_begin;
  while (t < kv_end) {
    const int eff_t = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    const int p_idx = eff_t / kPageTokens;
    const int slot_begin = eff_t % kPageTokens;
    const int page_rem = kPageTokens - slot_begin;
    const int seg_len = ((kv_end - t) < page_rem) ? (kv_end - t) : page_rem;
    const int page_id = (swa_ring_cap > 0) ? p_idx : page_table[p_idx];

    const size_t page_scale_base = (static_cast<size_t>(page_id) * n_kv + kvh) * kPageTokens;
    const size_t page_data_base = page_scale_base * kHeadDim;

    int s = 0;
    // Peel unaligned prefix until `(slot_begin + s) % 4 == 0` so `kScaleLoad8` (8B-aligned)
    // never truncates low pointer bits on SWA or SPLIT_KV boundaries.
    for (; s < seg_len && ((slot_begin + s) & 3) != 0; ++s) {
      attn64_scalar_step(q, k_pages, k_scales, v_pages, v_scales, page_scale_base, page_data_base,
                         slot_begin + s, m_max, l_sum, o);
    }
    // 4-token aligned vector inner loop (4 * 64B = 256B K + 256B V + 8B-aligned scales).
    for (; s + 4 <= seg_len; s += 4) {
      const int slot = slot_begin + s;
      const size_t off = page_data_base + static_cast<size_t>(slot) * kHeadDim;

      esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(k_pages + off), kLoadProps64);
      esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(k_scales + page_scale_base + slot), kScaleLoad8);
      esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(v_scales + page_scale_base + slot), kScaleLoad8);
      esimd::simd<uint32_t, 64> v_raw = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(v_pages + off), kLoadProps64);

      auto kb = k_raw.bit_cast_view<int8_t>();
      esimd::simd<float, 4> dots;
      dots[0] =
          esimd::reduce<float>(q * esimd::simd<float, 64>(kb.select<64, 1>(0)), std::plus<>{});
      dots[1] =
          esimd::reduce<float>(q * esimd::simd<float, 64>(kb.select<64, 1>(64)), std::plus<>{});
      dots[2] =
          esimd::reduce<float>(q * esimd::simd<float, 64>(kb.select<64, 1>(128)), std::plus<>{});
      dots[3] =
          esimd::reduce<float>(q * esimd::simd<float, 64>(kb.select<64, 1>(192)), std::plus<>{});

      const esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
      const esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
      dots *= ks4;

      const float blk_max = esimd::hmax<float>(dots);
      const float new_max = (blk_max > m_max) ? blk_max : m_max;
      const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
      const esimd::simd<float, 4> p = esimd::exp(dots - new_max);
      o *= exp_old;
      l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
      m_max = new_max;
      const esimd::simd<float, 4> w = p * vs4;

      auto vb = v_raw.bit_cast_view<int8_t>();
      o += esimd::simd<float, 64>(vb.select<64, 1>(0)) * static_cast<float>(w[0]);
      o += esimd::simd<float, 64>(vb.select<64, 1>(64)) * static_cast<float>(w[1]);
      o += esimd::simd<float, 64>(vb.select<64, 1>(128)) * static_cast<float>(w[2]);
      o += esimd::simd<float, 64>(vb.select<64, 1>(192)) * static_cast<float>(w[3]);
    }
    for (; s < seg_len; ++s) {
      attn64_scalar_step(q, k_pages, k_scales, v_pages, v_scales, page_scale_base, page_data_base,
                         slot_begin + s, m_max, l_sum, o);
    }

    t += seg_len;
  }
}

// ---------------------------------------------------------------------------
// 2. Head-dim=64 GQA Decode with SWA + Learned Softmax Sink
// ---------------------------------------------------------------------------
template <int SPLIT_KV>
inline sycl::event launch_gqa64_sink_decode_impl(sycl::queue& q, const sycl::half* q_rot,
                                                 const int8_t* k_pages, const sycl::half* k_scales,
                                                 const int8_t* v_pages, const sycl::half* v_scales,
                                                 const int32_t* page_table, const float* sinks,
                                                 sycl::half* out, int pos, int n_heads, int n_kv,
                                                 int swa_window, int swa_ring_cap) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "GQA64 decode SPLIT_KV must be 1, 4, 8, or 16");
  constexpr uint32_t kSlmBytes =
      (SPLIT_KV > 1) ? (128u + static_cast<uint32_t>(SPLIT_KV) * 256u) : 0u;
  const int gqa_ratio = n_heads / n_kv;
  const int kv_len = pos + 1;
  const int kv_start = (swa_window > 0 && kv_len > swa_window) ? (kv_len - swa_window) : 0;
  const int win_len = kv_len - kv_start;

  return q.parallel_for(
      sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_heads), static_cast<size_t>(SPLIT_KV)),
                        sycl::range<2>(1u, static_cast<size_t>(SPLIT_KV))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        if constexpr (SPLIT_KV > 1) {
          esimd::slm_init<kSlmBytes>();
        }
        const int head = static_cast<int>(item.get_group(0));
        const int s = static_cast<int>(item.get_local_id(1));
        const int kvh = head / gqa_ratio;

        const esimd::simd<float, 64> qv =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(
                q_rot + static_cast<size_t>(head) * kHeadDim, kLoadProps64)) *
            kAttnScale64;

        const int chunk = (((win_len + SPLIT_KV - 1) / SPLIT_KV) + 3) & ~3;
        const int b0 = kv_start + s * chunk;
        const int e0 = (b0 + chunk < kv_len) ? (b0 + chunk) : kv_len;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, 64> o = 0.0f;

        if (b0 < e0) {
          attn64_accumulate_range(qv, k_pages, k_scales, v_pages, v_scales, page_table, n_kv, kvh,
                                  b0, e0, swa_ring_cap, m_max, l_sum, o);
        }

        if constexpr (SPLIT_KV == 1) {
          float out_scale = 0.0f;
          if (sinks != nullptr) {
            const float sink_logit = sinks[head];
            const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
            const float exp_o = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
            const float denom = l_sum * exp_o + esimd::exp(sink_logit - final_max);
            out_scale = (denom > 0.0f) ? (exp_o / denom) : 0.0f;
          } else if (l_sum > 0.0f) {
            out_scale = 1.0f / l_sum;
          }
          esimd::block_store<sycl::half, 64>(out + static_cast<size_t>(head) * kHeadDim,
                                             esimd::simd<sycl::half, 64>(o * out_scale),
                                             kStoreProps64);
        } else {
          esimd::slm_scalar_store<float>(static_cast<uint32_t>(s) * 4u, m_max);
          esimd::slm_scalar_store<float>(64u + static_cast<uint32_t>(s) * 4u, l_sum);
          esimd::slm_block_store<float, 64>(128u + static_cast<uint32_t>(s) * 256u, o);
          esimd::barrier();

          if (s == 0) {
            float g_max = -1e30f;
            for (int i = 0; i < SPLIT_KV; ++i) {
              const float li = esimd::slm_scalar_load<float>(64u + static_cast<uint32_t>(i) * 4u);
              if (li > 0.0f) {
                const float mi = esimd::slm_scalar_load<float>(static_cast<uint32_t>(i) * 4u);
                if (mi > g_max) g_max = mi;
              }
            }
            if (sinks != nullptr) {
              const float sink_logit = sinks[head];
              if (sink_logit > g_max) g_max = sink_logit;
            }
            float g_sum = (sinks != nullptr) ? esimd::exp(sinks[head] - g_max) : 0.0f;
            esimd::simd<float, 64> g_o = 0.0f;
            for (int i = 0; i < SPLIT_KV; ++i) {
              const float li = esimd::slm_scalar_load<float>(64u + static_cast<uint32_t>(i) * 4u);
              if (li > 0.0f) {
                const float mi = esimd::slm_scalar_load<float>(static_cast<uint32_t>(i) * 4u);
                const float w = esimd::exp(mi - g_max);
                g_sum += li * w;
                g_o += esimd::slm_block_load<float, 64>(128u + static_cast<uint32_t>(i) * 256u) * w;
              }
            }
            const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            esimd::block_store<sycl::half, 64>(out + static_cast<size_t>(head) * kHeadDim,
                                               esimd::simd<sycl::half, 64>(g_o * inv),
                                               kStoreProps64);
          }
        }
      });
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. QKV Bias + Full Head-Dim=64 RoPE + Q8_0 KV Cache Write
// ---------------------------------------------------------------------------
sycl::event launch_qkv_bias_rope_kvwrite_64(sycl::queue& q, const sycl::half* qkv,
                                            const sycl::half* qkv_bias, const sycl::half* rope_cos,
                                            const sycl::half* rope_sin, sycl::half* q_out,
                                            int8_t* k_pages, sycl::half* k_scales, int8_t* v_pages,
                                            sycl::half* v_scales, const int32_t* page_table, int m,
                                            int pos_start, int n_heads, int n_kv,
                                            int swa_ring_cap) {
  const int q_dim = n_heads * kHeadDim;
  const int kv_dim = n_kv * kHeadDim;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int total_heads = n_heads + 2 * n_kv;
  constexpr int kLocal = 16;
  const int num_wgs_x = (total_heads + kLocal - 1) / kLocal;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(m), static_cast<size_t>(num_wgs_x) * kLocal),
          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int tok = static_cast<int>(item.get_group(0));
        const int hid = static_cast<int>(item.get_global_id(1));
        if (hid >= total_heads) return;

        const int pos = pos_start + tok;
        const size_t tok_qkv_off = static_cast<size_t>(tok) * qkv_dim;
        const size_t head_col = static_cast<size_t>(hid) * kHeadDim;

        esimd::simd<float, 64> x =
            esimd::block_load<sycl::half, 64>(qkv + tok_qkv_off + head_col, kLoadProps64);
        if (qkv_bias != nullptr) {
          x += esimd::simd<float, 64>(
              esimd::block_load<sycl::half, 64>(qkv_bias + head_col, kLoadProps64));
        }

        if (hid < n_heads) {
          const esimd::simd<float, 32> c = esimd::block_load<sycl::half, 32>(
              rope_cos + static_cast<size_t>(pos) * kHalfDim, kLoadProps32);
          const esimd::simd<float, 32> s = esimd::block_load<sycl::half, 32>(
              rope_sin + static_cast<size_t>(pos) * kHalfDim, kLoadProps32);
          const esimd::simd<float, 32> x0 = x.select<32, 1>(0);
          const esimd::simd<float, 32> x1 = x.select<32, 1>(32);
          esimd::simd<float, 64> rot;
          rot.select<32, 1>(0) = x0 * c - x1 * s;
          rot.select<32, 1>(32) = x1 * c + x0 * s;
          esimd::block_store<sycl::half, 64>(
              q_out + static_cast<size_t>(tok) * q_dim + static_cast<size_t>(hid) * kHeadDim,
              esimd::simd<sycl::half, 64>(rot), kStoreProps64);
          return;
        }

        const int eff_pos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
        const int page_id =
            (swa_ring_cap > 0) ? (eff_pos / kPageTokens) : page_table[eff_pos / kPageTokens];
        const int slot = eff_pos % kPageTokens;

        if (hid < n_heads + n_kv) {
          const int kvh = hid - n_heads;
          const esimd::simd<float, 32> c = esimd::block_load<sycl::half, 32>(
              rope_cos + static_cast<size_t>(pos) * kHalfDim, kLoadProps32);
          const esimd::simd<float, 32> s = esimd::block_load<sycl::half, 32>(
              rope_sin + static_cast<size_t>(pos) * kHalfDim, kLoadProps32);
          const esimd::simd<float, 32> x0 = x.select<32, 1>(0);
          const esimd::simd<float, 32> x1 = x.select<32, 1>(32);
          esimd::simd<float, 64> rot;
          rot.select<32, 1>(0) = x0 * c - x1 * s;
          rot.select<32, 1>(32) = x1 * c + x0 * s;

          const size_t sc_idx = (static_cast<size_t>(page_id) * n_kv + kvh) * kPageTokens + slot;
          quantize_store_q8_hd64(rot, k_pages + sc_idx * kHeadDim, k_scales + sc_idx);
        } else {
          const int kvh = hid - n_heads - n_kv;
          const size_t sc_idx = (static_cast<size_t>(page_id) * n_kv + kvh) * kPageTokens + slot;
          quantize_store_q8_hd64(x, v_pages + sc_idx * kHeadDim, v_scales + sc_idx);
        }
      });
}

sycl::event launch_gqa64_sink_decode(sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages,
                                     const sycl::half* k_scales, const int8_t* v_pages,
                                     const sycl::half* v_scales, const int32_t* page_table,
                                     const float* sinks, sycl::half* out, int pos, int n_heads,
                                     int n_kv, int swa_window, int swa_ring_cap) {
  const int kv_len = pos + 1;
  const int win_len = (swa_window > 0 && kv_len > swa_window) ? swa_window : kv_len;
  const int sk = (win_len >= 1024) ? 16 : (win_len >= 256 ? 8 : (win_len >= 64 ? 4 : 1));
  switch (sk) {
    case 1:
      return launch_gqa64_sink_decode_impl<1>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                              page_table, sinks, out, pos, n_heads, n_kv,
                                              swa_window, swa_ring_cap);
    case 4:
      return launch_gqa64_sink_decode_impl<4>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                              page_table, sinks, out, pos, n_heads, n_kv,
                                              swa_window, swa_ring_cap);
    case 8:
      return launch_gqa64_sink_decode_impl<8>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                              page_table, sinks, out, pos, n_heads, n_kv,
                                              swa_window, swa_ring_cap);
    default:
      return launch_gqa64_sink_decode_impl<16>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                               page_table, sinks, out, pos, n_heads, n_kv,
                                               swa_window, swa_ring_cap);
  }
}

// ---------------------------------------------------------------------------
// 3. Head-dim=64 GQA Causal Prefill with SWA + Learned Softmax Sink
// ---------------------------------------------------------------------------
sycl::event launch_gqa64_sink_prefill(sycl::queue& q, const sycl::half* q_rot,
                                      const int8_t* k_pages, const sycl::half* k_scales,
                                      const int8_t* v_pages, const sycl::half* v_scales,
                                      const int32_t* page_table, const float* sinks,
                                      sycl::half* out, int m, int pos_start, int n_heads, int n_kv,
                                      int swa_window, int swa_ring_cap) {
  constexpr int kLocal = 16;
  const int num_q_tiles = (m + kLocal - 1) / kLocal;
  const int gqa_ratio = n_heads / n_kv;
  const int q_dim = n_heads * kHeadDim;

  return q.parallel_for(
      sycl::nd_range<2>(
          sycl::range<2>(static_cast<size_t>(n_heads), static_cast<size_t>(num_q_tiles) * kLocal),
          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
      [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
        const int head = static_cast<int>(item.get_group(0));
        const int qi = static_cast<int>(item.get_global_id(1));
        if (qi >= m) return;
        const int kvh = head / gqa_ratio;
        const int pos = pos_start + qi;
        const int kv_end = pos + 1;
        const int kv_begin = (swa_window > 0 && kv_end > swa_window) ? (kv_end - swa_window) : 0;

        const size_t q_off = static_cast<size_t>(qi) * q_dim + static_cast<size_t>(head) * kHeadDim;
        const esimd::simd<float, 64> qv =
            esimd::simd<float, 64>(esimd::block_load<sycl::half, 64>(q_rot + q_off, kLoadProps64)) *
            kAttnScale64;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, 64> o = 0.0f;

        attn64_accumulate_range(qv, k_pages, k_scales, v_pages, v_scales, page_table, n_kv, kvh,
                                kv_begin, kv_end, swa_ring_cap, m_max, l_sum, o);

        float out_scale = 0.0f;
        if (sinks != nullptr) {
          const float sink_logit = sinks[head];
          const float final_max = (sink_logit > m_max) ? sink_logit : m_max;
          const float exp_o = (l_sum > 0.0f) ? esimd::exp(m_max - final_max) : 0.0f;
          const float denom = l_sum * exp_o + esimd::exp(sink_logit - final_max);
          out_scale = (denom > 0.0f) ? (exp_o / denom) : 0.0f;
        } else if (l_sum > 0.0f) {
          out_scale = 1.0f / l_sum;
        }

        esimd::block_store<sycl::half, 64>(out + q_off, esimd::simd<sycl::half, 64>(o * out_scale),
                                           kStoreProps64);
      });
}

// ---------------------------------------------------------------------------
// 4. Fused FP16 Bias + Residual Add (`out = y + bias + residual`)
// ---------------------------------------------------------------------------
sycl::event launch_add_bias_residual_f16(sycl::queue& q, const sycl::half* y,
                                         const sycl::half* bias, const sycl::half* residual,
                                         sycl::half* out, int m, int hidden) {
  constexpr int kChunk = 32;
  constexpr int kLocal = 16;
  const int num_chunks = hidden / kChunk;
  const int num_wgs_x = (num_chunks + kLocal - 1) / kLocal;

  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m),
                                                         static_cast<size_t>(num_wgs_x) * kLocal),
                                          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          const int tok = static_cast<int>(item.get_group(0));
                          const int cid = static_cast<int>(item.get_global_id(1));
                          if (cid >= num_chunks) return;
                          const int col = cid * kChunk;
                          const size_t off = static_cast<size_t>(tok) * hidden + col;
                          esimd::simd<float, kChunk> acc =
                              esimd::block_load<sycl::half, kChunk>(y + off, kLoadProps32);
                          if (bias != nullptr) {
                            acc += esimd::simd<float, kChunk>(
                                esimd::block_load<sycl::half, kChunk>(bias + col, kLoadProps32));
                          }
                          if (residual != nullptr) {
                            acc += esimd::simd<float, kChunk>(esimd::block_load<sycl::half, kChunk>(
                                residual + off, kLoadProps32));
                          }
                          esimd::block_store<sycl::half, kChunk>(
                              out + off, esimd::simd<sycl::half, kChunk>(acc), kStoreProps32);
                        });
}

// ---------------------------------------------------------------------------
// 5. Row Zero-Padding (`[m, src_cols] -> [m, dst_cols]` FP16, multiples of 32)
// ---------------------------------------------------------------------------
sycl::event launch_zero_pad_rows_f16(sycl::queue& q, const sycl::half* src, sycl::half* dst, int m,
                                     int src_cols, int dst_cols) {
  constexpr int kChunk = 32;
  constexpr int kLocal = 16;
  const int num_chunks = dst_cols / kChunk;
  const int num_wgs_x = (num_chunks + kLocal - 1) / kLocal;

  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m),
                                                         static_cast<size_t>(num_wgs_x) * kLocal),
                                          sycl::range<2>(1u, static_cast<size_t>(kLocal))),
                        [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                          const int tok = static_cast<int>(item.get_group(0));
                          const int cid = static_cast<int>(item.get_global_id(1));
                          if (cid >= num_chunks) return;
                          const int col = cid * kChunk;
                          esimd::simd<sycl::half, kChunk> val = sycl::half(0.0f);
                          if (col < src_cols) {
                            val = esimd::block_load<sycl::half, kChunk>(
                                src + static_cast<size_t>(tok) * src_cols + col, kLoadProps32);
                          }
                          esimd::block_store<sycl::half, kChunk>(
                              dst + static_cast<size_t>(tok) * dst_cols + col, val, kStoreProps32);
                        });
}

}  // namespace xedeek::kernels
