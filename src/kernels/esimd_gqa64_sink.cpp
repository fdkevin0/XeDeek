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
// 3. Head-dim=64 GQA Causal XMX DPAS FlashPrefill with SWA + Learned Sink
//    16 threads/WG x 4 queries/thread (BM=64) x BN=32 KV tile (half-page aligned).
//    SLM = 12.1 KiB (8 KiB Q_slm + 128 B K_scales + 4 KiB K/V_vnni), 0 B GRF spill.
// ---------------------------------------------------------------------------
sycl::event launch_gqa64_sink_prefill(sycl::queue& q, const sycl::half* q_rot,
                                      const int8_t* k_pages, const sycl::half* k_scales,
                                      const int8_t* v_pages, const sycl::half* v_scales,
                                      const int32_t* page_table, const float* sinks,
                                      sycl::half* out, int m, int pos_start, int n_heads, int n_kv,
                                      int swa_window, int swa_ring_cap) {
  constexpr int kWgThreads = 16;
  constexpr int kMQ = 4;
  constexpr int kBM = kWgThreads * kMQ;                                  // 64 queries/WG
  constexpr int kBN = 32;                                                // 32 KV tokens/tile
  constexpr uint32_t kQSlmOff = 0u;                                      // 8192 B
  constexpr uint32_t kQSlmBytes = kBM * kHeadDim * sizeof(sycl::half);   // 8192 B
  constexpr uint32_t kKsSlmOff = kQSlmOff + kQSlmBytes;                  // 8192 B
  constexpr uint32_t kKsSlmBytes = kBN * sizeof(float);                  //  128 B
  constexpr uint32_t kKvSlmOff = kKsSlmOff + kKsSlmBytes;                // 8320 B
  constexpr uint32_t kKvSlmBytes = kBN * kHeadDim * sizeof(sycl::half);  // 4096 B
  constexpr uint32_t kTotalSlmBytes = kKvSlmOff + kKvSlmBytes;           // 12416 B

  const int gqa_ratio = n_heads / n_kv;
  const int q_dim = n_heads * kHeadDim;
  const int q_wg_tiles = (m + kBM - 1) / kBM;
  const size_t num_wgs = static_cast<size_t>(n_heads) * q_wg_tiles;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kWgThreads), sycl::range<1>(kWgThreads)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int head = wg / q_wg_tiles;
        const int qb_wg = wg % q_wg_tiles;
        const int kvh = head / gqa_ratio;

        const int wg_m0 = qb_wg * kBM;
        const int wg_valid_m = ((m - wg_m0) < kBM) ? (m - wg_m0) : kBM;
        const int wg_max_kv = pos_start + wg_m0 + wg_valid_m;
        const int wg_min_raw = (swa_window > 0 && (pos_start + wg_m0 + 1) > swa_window)
                                   ? (pos_start + wg_m0 + 1 - swa_window)
                                   : 0;
        const int kv_start_aligned = wg_min_raw & ~31;

        const int m_thr = wg_m0 + lid * kMQ;
        int valid_q = m - m_thr;
        if (valid_q < 0) valid_q = 0;
        if (valid_q > kMQ) valid_q = kMQ;

        // Stage Q[4, 64] into Q_slm in DPAS A-ready layout (4 dsteps x 128B).
        const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 4) * 128u;
        if (valid_q > 0) {
          esimd::simd<sycl::half, kHeadDim> qr0 = 0;
          esimd::simd<sycl::half, kHeadDim> qr1 = 0;
          esimd::simd<sycl::half, kHeadDim> qr2 = 0;
          esimd::simd<sycl::half, kHeadDim> qr3 = 0;
          qr0 = esimd::block_load<sycl::half, kHeadDim>(
              q_rot + static_cast<size_t>(m_thr + 0) * q_dim + head * kHeadDim, kLoadProps64);
          if (valid_q > 1) {
            qr1 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 1) * q_dim + head * kHeadDim, kLoadProps64);
          }
          if (valid_q > 2) {
            qr2 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 2) * q_dim + head * kHeadDim, kLoadProps64);
          }
          if (valid_q > 3) {
            qr3 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 3) * q_dim + head * kHeadDim, kLoadProps64);
          }
#pragma unroll
          for (int dstep = 0; dstep < 4; ++dstep) {
            const int d0 = dstep * 16;
            esimd::simd<sycl::half, kMQ * 16> a_blk;
            a_blk.select<16, 1>(0) = qr0.select<16, 1>(d0);
            a_blk.select<16, 1>(16) = qr1.select<16, 1>(d0);
            a_blk.select<16, 1>(32) = qr2.select<16, 1>(d0);
            a_blk.select<16, 1>(48) = qr3.select<16, 1>(d0);
            esimd::slm_block_store<sycl::half, kMQ * 16>(
                q_thr_base + static_cast<uint32_t>(dstep) * 128u, a_blk);
          }
        }

        float m_max[kMQ];
        float l_sum[kMQ];
#pragma unroll
        for (int r = 0; r < kMQ; ++r) {
          m_max[r] = -1e30f;
          l_sum[r] = 0.0f;
        }
        esimd::simd<float, kMQ * 8> o_tile[8];
#pragma unroll
        for (int db = 0; db < 8; ++db) {
          o_tile[db] = 0.0f;
        }

        const int k_nb = lid >> 2;    // 0..3 (8-token K block)
        const int k_jpair = lid & 3;  // 0..3 (pair of columns)
        const int v_ks = lid >> 3;    // 0..1 (16-token V half)
        const int v_p = lid & 7;      // 0..7 (VNNI-2 pair index)
        const esimd::simd<int32_t, kBN> lanes32(0, 1);
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);
        const int thr_min_kv = (swa_window > 0 && (pos_start + m_thr + 1) > swa_window)
                                   ? (pos_start + m_thr + 1 - swa_window)
                                   : 0;

        for (int kv0 = kv_start_aligned; kv0 < wg_max_kv; kv0 += kBN) {
          const int eff_kv0 = (swa_ring_cap > 0) ? (kv0 % swa_ring_cap) : kv0;
          const int p_idx = eff_kv0 / kPageTokens;
          const int pid = (swa_ring_cap > 0) ? p_idx : page_table[p_idx];
          const int slot0 = eff_kv0 & (kPageTokens - 1);
          const int my_slot = slot0 + lid * 2;
          const size_t my_sc_off = (static_cast<size_t>(pid) * n_kv + kvh) * kPageTokens + my_slot;
          const size_t my_data_off = my_sc_off * kHeadDim;
          const int t0 = kv0 + lid * 2;
          const int t1 = t0 + 1;

          // Phase 1: Cooperative load K[32, 64] -> VNNI-2 K_slm (4 KiB).
          esimd::simd<uint32_t, 32> k_raw = esimd::block_load<uint32_t, 32>(
              reinterpret_cast<const uint32_t*>(k_pages + my_data_off), kLoadProps64);
          const float ks0 =
              (t0 < wg_max_kv) ? (static_cast<float>(k_scales[my_sc_off]) * kAttnScale64) : 0.0f;
          const float ks1 = (t1 < wg_max_kv)
                                ? (static_cast<float>(k_scales[my_sc_off + 1]) * kAttnScale64)
                                : 0.0f;
          esimd::simd<float, 2> ks2;
          ks2[0] = ks0;
          ks2[1] = ks1;
          esimd::slm_block_store<float, 2>(kKsSlmOff + static_cast<uint32_t>(lid) * 8u, ks2,
                                           esimd::properties{esimd::alignment<8>});

          auto k_b = k_raw.bit_cast_view<int8_t>();
#pragma unroll
          for (int dstep = 0; dstep < 4; ++dstep) {
            const int d0 = dstep * 16;
            esimd::simd<sycl::half, 16> ka = k_b.select<16, 1>(d0);
            esimd::simd<sycl::half, 16> kb = k_b.select<16, 1>(kHeadDim + d0);
            esimd::simd<uint32_t, 16> pairs;
            pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
            pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
            const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 4 + dstep) * 256u;
            esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
          }

          esimd::barrier();

          // Phase 2: S[4, 32] = Q_slm[4, 64] * K_slm[32, 64]^T via 16x dpas<8,4>.
          const bool thr_active =
              valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1) && (kv0 + kBN) > thr_min_kv;
          esimd::simd<float, kMQ * 8> s0 = 0.0f;
          esimd::simd<float, kMQ * 8> s1 = 0.0f;
          esimd::simd<float, kMQ * 8> s2 = 0.0f;
          esimd::simd<float, kMQ * 8> s3 = 0.0f;
          if (thr_active) {
#pragma unroll
            for (int dstep = 0; dstep < 4; ++dstep) {
              const esimd::simd<sycl::half, kMQ * 16> Aa =
                  esimd::slm_block_load<sycl::half, kMQ * 16>(q_thr_base +
                                                              static_cast<uint32_t>(dstep) * 128u);
              const uint32_t d_off = static_cast<uint32_t>(dstep) * 256u;
              const esimd::simd<sycl::half, 128> B0 =
                  esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 0u * 256u + d_off);
              const esimd::simd<sycl::half, 128> B1 =
                  esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 4u * 256u + d_off);
              const esimd::simd<sycl::half, 128> B2 =
                  esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 8u * 256u + d_off);
              const esimd::simd<sycl::half, 128> B3 =
                  esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 12u * 256u + d_off);
              s0 = esimd::xmx::dpas<8, kMQ, float>(s0, B0, Aa);
              s1 = esimd::xmx::dpas<8, kMQ, float>(s1, B1, Aa);
              s2 = esimd::xmx::dpas<8, kMQ, float>(s2, B2, Aa);
              s3 = esimd::xmx::dpas<8, kMQ, float>(s3, B3, Aa);
            }
          }

          // Issue V global load + scales now so memory fetch overlaps online softmax.
          esimd::simd<uint32_t, 32> v_raw = esimd::block_load<uint32_t, 32>(
              reinterpret_cast<const uint32_t*>(v_pages + my_data_off), kLoadProps64);
          const float vs0 = (t0 < wg_max_kv) ? static_cast<float>(v_scales[my_sc_off]) : 0.0f;
          const float vs1 = (t1 < wg_max_kv) ? static_cast<float>(v_scales[my_sc_off + 1]) : 0.0f;

          // Phase 3: Vectorized SIMD32 online softmax + causal & SWA mask -> P_h[4, 32].
          esimd::simd<sycl::half, kMQ * 16> p_lo = 0;
          esimd::simd<sycl::half, kMQ * 16> p_hi = 0;
          if (thr_active) {
            const esimd::simd<float, kBN> ks_all = esimd::slm_block_load<float, kBN>(kKsSlmOff);
            const esimd::simd<int32_t, kBN> kv_pos = kv0 + lanes32;
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              const int q_kv_begin =
                  (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
              if (r < valid_q && kv0 <= q_pos && (kv0 + kBN) > q_kv_begin) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = s0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = s1.select<8, 1>(r * 8);
                sc.select<8, 1>(16) = s2.select<8, 1>(r * 8);
                sc.select<8, 1>(24) = s3.select<8, 1>(r * 8);
                sc *= ks_all;

                const esimd::simd_mask<kBN> invalid = (kv_pos > q_pos) | (kv_pos < q_kv_begin);
                sc.merge(-1e30f, invalid);

                const float blk_max = esimd::hmax<float>(sc);
                const float new_max = (blk_max > m_max[r]) ? blk_max : m_max[r];
                const float exp_old = (l_sum[r] > 0.0f) ? esimd::exp(m_max[r] - new_max) : 0.0f;
                esimd::simd<float, kBN> p = esimd::exp(sc - new_max);
                p.merge(0.0f, invalid);

#pragma unroll
                for (int db = 0; db < 8; ++db) {
                  o_tile[db].select<8, 1>(r * 8) *= exp_old;
                }
                l_sum[r] = l_sum[r] * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max[r] = new_max;

                p_lo.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(0));
                p_hi.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(16));
              }
            }
          }

          esimd::barrier();

          // Pack V[32, 64] -> VNNI-2 V_slm (4 KiB).
          auto v_b = v_raw.bit_cast_view<int8_t>();
          esimd::simd<sycl::half, kHeadDim> va_h =
              esimd::simd<float, kHeadDim>(v_b.select<kHeadDim, 1>(0)) * vs0;
          esimd::simd<sycl::half, kHeadDim> vb_h =
              esimd::simd<float, kHeadDim>(v_b.select<kHeadDim, 1>(kHeadDim)) * vs1;
          const uint32_t v_half_base =
              kKvSlmOff + static_cast<uint32_t>(v_ks * 8) * 256u + static_cast<uint32_t>(v_p) * 32u;
#pragma unroll
          for (int db = 0; db < 8; ++db) {
            esimd::simd<sycl::half, 16> vpack;
            vpack.select<8, 2>(0) = va_h.select<8, 1>(db * 8);
            vpack.select<8, 2>(1) = vb_h.select<8, 1>(db * 8);
            esimd::slm_block_store<sycl::half, 16>(v_half_base + static_cast<uint32_t>(db) * 256u,
                                                   vpack);
          }

          esimd::barrier();

          // Phase 4: O[4, 64] += P_h[4, 32] * V_slm[32, 64] via 16x dpas<8,4>.
          if (thr_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
              const esimd::simd<sycl::half, 128> Bv = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(db) * 256u);
              o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_lo);
            }
            if (kv0 + 16 < wg_max_kv) {
#pragma unroll
              for (int db = 0; db < 8; ++db) {
                const esimd::simd<sycl::half, 128> Bv = esimd::slm_block_load<sycl::half, 128>(
                    kKvSlmOff + static_cast<uint32_t>(8 + db) * 256u);
                o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Bv, p_hi);
              }
            }
          }

          esimd::barrier();
        }

        // Final normalization with optional learned softmax sink.
        if (valid_q > 0) {
          const bool has_sink = (sinks != nullptr);
          const float sink_logit = has_sink ? sinks[head] : 0.0f;
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            if (r < valid_q) {
              float out_scale = 0.0f;
              if (has_sink) {
                const float final_max = (sink_logit > m_max[r]) ? sink_logit : m_max[r];
                const float exp_o = (l_sum[r] > 0.0f) ? esimd::exp(m_max[r] - final_max) : 0.0f;
                const float denom = l_sum[r] * exp_o + esimd::exp(sink_logit - final_max);
                out_scale = (denom > 0.0f) ? (exp_o / denom) : 0.0f;
              } else if (l_sum[r] > 0.0f) {
                out_scale = 1.0f / l_sum[r];
              }
              esimd::simd<sycl::half, kHeadDim> out_h;
#pragma unroll
              for (int db = 0; db < 8; ++db) {
                out_h.select<8, 1>(db * 8) =
                    esimd::simd<sycl::half, 8>(o_tile[db].select<8, 1>(r * 8) * out_scale);
              }
              const size_t q_off =
                  static_cast<size_t>(m_thr + r) * q_dim + static_cast<size_t>(head) * kHeadDim;
              esimd::block_store<sycl::half, kHeadDim>(out + q_off, out_h, kStoreProps64);
            }
          }
        }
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
