#include "kernels/esimd_flash_attn.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string_view>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;

// ---------------------------------------------------------------------------
// Kernel 5a: ESIMD FlashDecoding over Q8_0 / Q4_0 Paged KV Cache
// ---------------------------------------------------------------------------
namespace detail {

template <bool kPartial>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float online_softmax_step4(
    const esimd::simd<float, 4>& dots, const esimd::simd_mask<4>& invalid, float& m_max,
    float& l_sum, esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1,
    esimd::simd<float, 4>& p_out) {
  const float blk_max = esimd::hmax<float>(dots);
  const float new_max = (blk_max > m_max) ? blk_max : m_max;
  const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
  p_out = esimd::exp(dots - new_max);
  if constexpr (kPartial) {
    p_out.merge(0.0f, invalid);
  }
  o0 *= exp_old;
  o1 *= exp_old;
  l_sum = l_sum * exp_old + esimd::reduce<float>(p_out, std::plus<>{});
  m_max = new_max;
  return exp_old;
}

ESIMD_INLINE void attn_accumulate_kv_range(const esimd::simd<float, 64>& q0,
                                           const esimd::simd<float, 64>& q1, const int8_t* k_pages,
                                           const sycl::half* k_scales, const int8_t* v_pages,
                                           const sycl::half* v_scales, const int32_t* page_table,
                                           int n_kv_heads, int kvh, int kv_begin, int kv_end,
                                           float& m_max, float& l_sum, esimd::simd<float, 64>& o0,
                                           esimd::simd<float, 64>& o1) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kPageTokens = 64;
  if (kv_begin >= kv_end) return;

  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;

  const int p_end = (kv_end - 1) / kPageTokens;
  for (int p_idx = kv_begin / kPageTokens; p_idx <= p_end; ++p_idx) {
    const int page_id = page_table[p_idx];
    const int page_tok0 = p_idx * kPageTokens;
    const int slot_begin = (kv_begin > page_tok0) ? (kv_begin - page_tok0) : 0;
    const int slot_end = (kv_end < page_tok0 + kPageTokens) ? (kv_end - page_tok0) : kPageTokens;

    const size_t page_scale_base = (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens;
    const size_t page_data_base = page_scale_base * kHeadDim;

    for (int slot = slot_begin; slot < slot_end; slot += 4) {
      const int rem = slot_end - slot;
      const size_t blk_off = page_data_base + static_cast<size_t>(slot) * kHeadDim;

      // Issue 4 K tokens + 4 V tokens (4 x 256B) and scales concurrently.
      esimd::simd<uint32_t, 64> k_raw0 = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(k_pages + blk_off), kKvProps);
      esimd::simd<uint32_t, 64> k_raw1 = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(k_pages + blk_off + 256), kKvProps);
      esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(k_scales + page_scale_base + slot), kScaleProps);
      esimd::simd<uint32_t, 2> vs_raw = esimd::block_load<uint32_t, 2>(
          reinterpret_cast<const uint32_t*>(v_scales + page_scale_base + slot), kScaleProps);
      esimd::simd<uint32_t, 64> v_raw0 = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(v_pages + blk_off), kKvProps);
      esimd::simd<uint32_t, 64> v_raw1 = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(v_pages + blk_off + 256), kKvProps);

      auto k_b0 = k_raw0.bit_cast_view<int8_t>();
      auto k_b1 = k_raw1.bit_cast_view<int8_t>();
      auto dot_k = [&](auto& kb, uint16_t off) SYCL_ESIMD_FUNCTION -> float {
        esimd::simd<float, kHalfDim> k0 = kb.template select<kHalfDim, 1>(off);
        esimd::simd<float, kHalfDim> k1 = kb.template select<kHalfDim, 1>(off + kHalfDim);
        return esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      };

      esimd::simd<float, 4> dots;
      dots[0] = dot_k(k_b0, 0);
      dots[1] = dot_k(k_b0, 128);
      dots[2] = dot_k(k_b1, 0);
      dots[3] = dot_k(k_b1, 128);

      esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
      esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();
      auto v_b0 = v_raw0.bit_cast_view<int8_t>();
      auto v_b1 = v_raw1.bit_cast_view<int8_t>();
      auto accum_v = [&](auto& vb, uint16_t off, float wt) SYCL_ESIMD_FUNCTION {
        o0 += esimd::simd<float, kHalfDim>(vb.template select<kHalfDim, 1>(off)) * wt;
        o1 += esimd::simd<float, kHalfDim>(vb.template select<kHalfDim, 1>(off + kHalfDim)) * wt;
      };

      esimd::simd<float, 4> p;
      if (rem >= 4) {
        dots *= ks4;
        online_softmax_step4<false>(dots, esimd::simd_mask<4>(0), m_max, l_sum, o0, o1, p);
        const esimd::simd<float, 4> w = p * vs4;
        accum_v(v_b0, 0, static_cast<float>(w[0]));
        accum_v(v_b0, 128, static_cast<float>(w[1]));
        accum_v(v_b1, 0, static_cast<float>(w[2]));
        accum_v(v_b1, 128, static_cast<float>(w[3]));
      } else {
        // NaN-safe partial tail (rem in 1..3): mask uninitialized tail scales first.
        const esimd::simd<int32_t, 4> lanes(0, 1);
        const esimd::simd_mask<4> invalid = (lanes >= rem);
        ks4.merge(0.0f, invalid);
        vs4.merge(0.0f, invalid);
        dots *= ks4;
        dots.merge(-1e30f, invalid);
        online_softmax_step4<true>(dots, invalid, m_max, l_sum, o0, o1, p);
        const esimd::simd<float, 4> w = p * vs4;
        accum_v(v_b0, 0, static_cast<float>(w[0]));
        if (rem > 1) accum_v(v_b0, 128, static_cast<float>(w[1]));
        if (rem > 2) accum_v(v_b1, 0, static_cast<float>(w[2]));
      }
    }
  }
}

ESIMD_INLINE void attn_accumulate_kv_range_q4(esimd::simd<float, 64> q0, esimd::simd<float, 64> q1,
                                              const int8_t* k_pages, const sycl::half* k_scales,
                                              const int8_t* v_pages, const sycl::half* v_scales,
                                              const int32_t* page_table, int n_kv_heads, int kvh,
                                              int kv_begin, int kv_end, float& m_max, float& l_sum,
                                              esimd::simd<float, 64>& o0,
                                              esimd::simd<float, 64>& o1) {
  constexpr int kPageTokens = 64;
  constexpr int kDataBytes = 64;
  constexpr int kScaleHalfs = 8;
  if (kv_begin >= kv_end) return;

  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  const float q_sum0 =
      esimd::reduce<float>(esimd::simd<float, 32>(q0.select<32, 1>(0)), std::plus<>{});
  const float q_sum1 =
      esimd::reduce<float>(esimd::simd<float, 32>(q0.select<32, 1>(32)), std::plus<>{});
  const float q_sum2 =
      esimd::reduce<float>(esimd::simd<float, 32>(q1.select<32, 1>(0)), std::plus<>{});
  const float q_sum3 =
      esimd::reduce<float>(esimd::simd<float, 32>(q1.select<32, 1>(32)), std::plus<>{});
  esimd::simd<float, 4> o_bias = 0.0f;

  const int p_end = (kv_end - 1) / kPageTokens;
  for (int p_idx = kv_begin / kPageTokens; p_idx <= p_end; ++p_idx) {
    const int page_id = page_table[p_idx];
    const int page_tok0 = p_idx * kPageTokens;
    const int slot_begin = (kv_begin > page_tok0) ? (kv_begin - page_tok0) : 0;
    const int slot_end = (kv_end < page_tok0 + kPageTokens) ? (kv_end - page_tok0) : kPageTokens;

    const size_t page_tok_base = (static_cast<size_t>(page_id) * n_kv_heads + kvh) * kPageTokens;
    const size_t page_data_base = page_tok_base * kDataBytes;
    const size_t page_scale_base = page_tok_base * kScaleHalfs;

    for (int slot = slot_begin; slot < slot_end; slot += 4) {
      const int rem = slot_end - slot;
      const size_t blk_data_off = page_data_base + static_cast<size_t>(slot) * kDataBytes;
      const size_t blk_scale_off = page_scale_base + static_cast<size_t>(slot) * kScaleHalfs;

      esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(k_pages + blk_data_off), kKvProps);
      esimd::simd<sycl::half, 32> ks_h =
          esimd::block_load<sycl::half, 32>(k_scales + blk_scale_off, kKvProps);
      esimd::simd<sycl::half, 32> vs_h =
          esimd::block_load<sycl::half, 32>(v_scales + blk_scale_off, kKvProps);
      esimd::simd<uint32_t, 64> v_raw = esimd::block_load<uint32_t, 64>(
          reinterpret_cast<const uint32_t*>(v_pages + blk_data_off), kKvProps);

      auto k_u8 = k_raw.bit_cast_view<uint8_t>();
      auto v_u8 = v_raw.bit_cast_view<uint8_t>();

      auto dot_tok = [&](int t) -> float {
        esimd::simd<uint8_t, 64> kb = k_u8.select<64, 1>(t * 64);
        esimd::simd<uint8_t, 64> lo = kb & uint8_t(0x0F);
        esimd::simd<uint8_t, 64> hi = kb >> uint8_t(4);
        esimd::simd<float, 8> ks_t = ks_h.select<8, 1>(t * 8);
        esimd::simd<float, 32> acc =
            q0.select<32, 1>(0) * esimd::simd<float, 32>(lo.select<32, 1>(0)) *
                static_cast<float>(ks_t[0]) +
            q0.select<32, 1>(32) * esimd::simd<float, 32>(lo.select<32, 1>(32)) *
                static_cast<float>(ks_t[1]) +
            q1.select<32, 1>(0) * esimd::simd<float, 32>(hi.select<32, 1>(0)) *
                static_cast<float>(ks_t[2]) +
            q1.select<32, 1>(32) * esimd::simd<float, 32>(hi.select<32, 1>(32)) *
                static_cast<float>(ks_t[3]);
        return esimd::reduce<float>(acc, std::plus<>{}) + q_sum0 * static_cast<float>(ks_t[4]) +
               q_sum1 * static_cast<float>(ks_t[5]) + q_sum2 * static_cast<float>(ks_t[6]) +
               q_sum3 * static_cast<float>(ks_t[7]);
      };

      auto accum_v_tok = [&](int t, float pt) {
        esimd::simd<float, 8> vs_t = vs_h.select<8, 1>(t * 8);
        esimd::simd<float, 4> ws = vs_t.select<4, 1>(0) * pt;
        o_bias += vs_t.select<4, 1>(4) * pt;
        esimd::simd<uint8_t, 64> vb = v_u8.select<64, 1>(t * 64);
        esimd::simd<uint8_t, 64> vlo = vb & uint8_t(0x0F);
        esimd::simd<uint8_t, 64> vhi = vb >> uint8_t(4);
        o0.select<32, 1>(0) +=
            esimd::simd<float, 32>(vlo.select<32, 1>(0)) * static_cast<float>(ws[0]);
        o0.select<32, 1>(32) +=
            esimd::simd<float, 32>(vlo.select<32, 1>(32)) * static_cast<float>(ws[1]);
        o1.select<32, 1>(0) +=
            esimd::simd<float, 32>(vhi.select<32, 1>(0)) * static_cast<float>(ws[2]);
        o1.select<32, 1>(32) +=
            esimd::simd<float, 32>(vhi.select<32, 1>(32)) * static_cast<float>(ws[3]);
      };

      esimd::simd<float, 4> p;
      if (rem >= 4) {
        esimd::simd<float, 4> dots;
#pragma unroll
        for (int t = 0; t < 4; ++t) dots[t] = dot_tok(t);
        o_bias *=
            online_softmax_step4<false>(dots, esimd::simd_mask<4>(0), m_max, l_sum, o0, o1, p);
#pragma unroll
        for (int t = 0; t < 4; ++t) accum_v_tok(t, static_cast<float>(p[t]));
      } else {
        esimd::simd<float, 4> dots = -1e30f;
        dots[0] = dot_tok(0);
        if (rem > 1) dots[1] = dot_tok(1);
        if (rem > 2) dots[2] = dot_tok(2);
        const esimd::simd<int32_t, 4> lanes(0, 1);
        o_bias *= online_softmax_step4<true>(dots, lanes >= rem, m_max, l_sum, o0, o1, p);
        accum_v_tok(0, static_cast<float>(p[0]));
        if (rem > 1) accum_v_tok(1, static_cast<float>(p[1]));
        if (rem > 2) accum_v_tok(2, static_cast<float>(p[2]));
      }
    }
  }

  o0.select<32, 1>(0) += static_cast<float>(o_bias[0]);
  o0.select<32, 1>(32) += static_cast<float>(o_bias[1]);
  o1.select<32, 1>(0) += static_cast<float>(o_bias[2]);
  o1.select<32, 1>(32) += static_cast<float>(o_bias[3]);
}

template <bool kIsQ4>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void load_q_and_accum_range(
    const sycl::half* q_rot, int tok, int head, int q_dim, float inv_sqrt_d, const int8_t* k_pages,
    const sycl::half* k_scales, const int8_t* v_pages, const sycl::half* v_scales,
    const int32_t* page_table, int n_kv_heads, int kvh, int kv_begin, int kv_end, float& m_max,
    float& l_sum, esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  const sycl::half* q_ptr = q_rot + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
  esimd::simd<sycl::half, kHeadDim> qh =
      esimd::block_load<sycl::half, kHeadDim>(q_ptr, xedeek::esimd_lsc::kLoadCached64);
  const esimd::simd<float, kHalfDim> q0 =
      esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(0)) * inv_sqrt_d;
  const esimd::simd<float, kHalfDim> q1 =
      esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(kHalfDim)) * inv_sqrt_d;

  if constexpr (kIsQ4) {
    attn_accumulate_kv_range_q4(q0, q1, k_pages, k_scales, v_pages, v_scales, page_table,
                                n_kv_heads, kvh, kv_begin, kv_end, m_max, l_sum, o0, o1);
  } else {
    attn_accumulate_kv_range(q0, q1, k_pages, k_scales, v_pages, v_scales, page_table, n_kv_heads,
                             kvh, kv_begin, kv_end, m_max, l_sum, o0, o1);
  }
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void store_head128_norm(
    sycl::half* dst, float l_sum, const esimd::simd<float, 64>& o0,
    const esimd::simd<float, 64>& o1) {
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  esimd::simd<sycl::half, 128> out_h;
  out_h.select<64, 1>(0) = esimd::simd<sycl::half, 64>(o0 * inv_l);
  out_h.select<64, 1>(64) = esimd::simd<sycl::half, 64>(o1 * inv_l);
  esimd::block_store<sycl::half, 128>(dst, out_h);
}

template <int SPLIT_KV>
ESIMD_INLINE void attn_slm_merge_and_store(uint32_t h_slm, int s, int total_blks, float m_max,
                                           float l_sum, const esimd::simd<float, 64>& o0,
                                           const esimd::simd<float, 64>& o1, sycl::half* dst) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMergeThreads = (SPLIT_KV >= 8) ? 8 : SPLIT_KV;
  constexpr int kChunkD = kHeadDim / kMergeThreads;

  if (total_blks <= 1) {
    if (s == 0) store_head128_norm(dst, l_sum, o0, o1);
    return;
  }

  esimd::slm_block_store<float, 1>(h_slm + static_cast<uint32_t>(s) * 4u,
                                   esimd::simd<float, 1>(m_max));
  esimd::slm_block_store<float, 1>(h_slm + 64u + static_cast<uint32_t>(s) * 4u,
                                   esimd::simd<float, 1>(l_sum));
  if (l_sum > 0.0f) {
    esimd::slm_block_store<float, kHalfDim>(h_slm + 128u + static_cast<uint32_t>(s) * 512u, o0);
    esimd::slm_block_store<float, kHalfDim>(h_slm + 128u + static_cast<uint32_t>(s) * 512u + 256u,
                                            o1);
  }
  esimd::barrier();

  if (s < kMergeThreads) {
    const esimd::simd<float, SPLIT_KV> m_all = esimd::slm_block_load<float, SPLIT_KV>(h_slm);
    const esimd::simd<float, SPLIT_KV> l_all = esimd::slm_block_load<float, SPLIT_KV>(h_slm + 64u);
    const float g_max = esimd::hmax<float>(m_all);
    esimd::simd<float, SPLIT_KV> w_all = esimd::exp(m_all - g_max);
    w_all.merge(0.0f, l_all <= 0.0f);
    const float g_l = esimd::reduce<float>(l_all * w_all, std::plus<>{});
    w_all *= (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    esimd::simd<float, kChunkD> acc = 0.0f;
    const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
    for (int ks_id = 0; ks_id < SPLIT_KV; ++ks_id) {
      const float w = static_cast<float>(w_all[ks_id]);
      if (w > 0.0f) {
        acc += esimd::slm_block_load<float, kChunkD>(
                   h_slm + 128u + static_cast<uint32_t>(ks_id) * 512u + d_byte_off) *
               w;
      }
    }
    esimd::block_store<sycl::half, kChunkD>(dst + s * kChunkD,
                                            esimd::simd<sycl::half, kChunkD>(acc));
  }
}

template <int SPLIT_KV, bool kIsQ4>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void gqa_flash_split_body(
    int tok, int head, int kvh, int s, uint32_t h_slm, const int32_t* pos_start_dev,
    int pos_start_imm, int kv_cap, const sycl::half* q_rot, int q_dim, float inv_sqrt_d,
    const int8_t* k_pages, const sycl::half* k_scales, const int8_t* v_pages,
    const sycl::half* v_scales, const int32_t* page_table, int n_kv_heads, sycl::half* attn_out) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
  const int raw_seq = pos_base + tok + 1;
  const int seq_len = (kv_cap > 0 && raw_seq > kv_cap) ? kv_cap : raw_seq;

  const int total_blks = (seq_len + 3) / 4;
  const int blks_per_split = (total_blks + SPLIT_KV - 1) / SPLIT_KV;
  const int blk_begin = s * blks_per_split;
  int blk_end = blk_begin + blks_per_split;
  if (blk_end > total_blks) blk_end = total_blks;
  const int kv_begin = blk_begin * 4;
  int kv_end = blk_end * 4;
  if (kv_end > seq_len) kv_end = seq_len;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  esimd::simd<float, kHalfDim> o0 = 0.0f;
  esimd::simd<float, kHalfDim> o1 = 0.0f;

  if (kv_begin < kv_end) {
    load_q_and_accum_range<kIsQ4>(q_rot, tok, head, q_dim, inv_sqrt_d, k_pages, k_scales, v_pages,
                                  v_scales, page_table, n_kv_heads, kvh, kv_begin, kv_end, m_max,
                                  l_sum, o0, o1);
  }

  sycl::half* dst = attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
  attn_slm_merge_and_store<SPLIT_KV>(h_slm, s, total_blks, m_max, l_sum, o0, o1, dst);
}

}  // namespace detail

template <int SPLIT_KV, bool kIsQ4 = false>
inline sycl::event launch_gqa_flash_decoding_slm(sycl::queue& q, const sycl::half* q_rot,
                                                 const int8_t* k_pages, const sycl::half* k_scales,
                                                 const int8_t* v_pages, const sycl::half* v_scales,
                                                 const int32_t* page_table, sycl::half* attn_out,
                                                 int m, int pos_start_imm,
                                                 const int32_t* pos_start_dev, int n_heads,
                                                 int n_kv_heads, int kv_cap = 0) {
  static_assert(SPLIT_KV == 1 || SPLIT_KV == 4 || SPLIT_KV == 8 || SPLIT_KV == 16,
                "SPLIT_KV must be 1, 4, 8, or 16");
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;

  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  if constexpr (SPLIT_KV == 1) {
    const size_t total_items = static_cast<size_t>(m) * n_heads;
    constexpr size_t kLocal = 16;
    const size_t global = ((total_items + kLocal - 1) / kLocal) * kLocal;

    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const size_t tid = item.get_global_linear_id();
          if (tid >= total_items) return;

          const int head = static_cast<int>(tid / static_cast<size_t>(m));
          const int tok = static_cast<int>(tid % static_cast<size_t>(m));
          const int kvh = head / gqa_ratio;
          const int pos_base = (pos_start_dev != nullptr) ? pos_start_dev[0] : pos_start_imm;
          const int raw_seq = pos_base + tok + 1;
          const int seq_len = (kv_cap > 0 && raw_seq > kv_cap) ? kv_cap : raw_seq;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          esimd::simd<float, kHalfDim> o0 = 0.0f;
          esimd::simd<float, kHalfDim> o1 = 0.0f;

          detail::load_q_and_accum_range<kIsQ4>(q_rot, tok, head, q_dim, inv_sqrt_d, k_pages,
                                                k_scales, v_pages, v_scales, page_table, n_kv_heads,
                                                kvh, 0, seq_len, m_max, l_sum, o0, o1);

          detail::store_head128_norm(attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim,
                                     l_sum, o0, o1);
        });
  } else {
    const size_t num_wgs = static_cast<size_t>(m) * n_heads;

    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * SPLIT_KV), sycl::range<1>(SPLIT_KV)),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kHeadSlmBytes>();
          const int wg = static_cast<int>(item.get_group(0));
          const int s = static_cast<int>(item.get_local_id(0));
          const int tok = wg / n_heads;
          const int head = wg % n_heads;
          const int kvh = head / gqa_ratio;
          detail::gqa_flash_split_body<SPLIT_KV, kIsQ4>(
              tok, head, kvh, s, 0u, pos_start_dev, pos_start_imm, kv_cap, q_rot, q_dim, inv_sqrt_d,
              k_pages, k_scales, v_pages, v_scales, page_table, n_kv_heads, attn_out);
        });
  }
}

// GQA-Group Cooperative FlashDecoding for Speculative Verify (M >= 4).
template <int GQA_RATIO, int SPLIT_KV, bool kIsQ4 = false>
inline sycl::event launch_gqa_group_flash_decoding(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    sycl::half* attn_out, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads, int kv_cap = 0) {
  static_assert(SPLIT_KV == 4 || SPLIT_KV == 8, "GQA-group SPLIT_KV must be 4 or 8");
  constexpr int kHeadDim = 128;
  constexpr int kLocal = GQA_RATIO * SPLIT_KV;
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  constexpr uint32_t kTotalSlmBytes = static_cast<uint32_t>(GQA_RATIO) * kHeadSlmBytes;

  const int q_dim = n_heads * kHeadDim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads;

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
                        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kTotalSlmBytes>();
                          const int wg = static_cast<int>(item.get_group(0));
                          const int lid = static_cast<int>(item.get_local_id(0));
                          const int kvh = wg / m;
                          const int tok = wg % m;
                          const int head_local = lid / SPLIT_KV;
                          const int s = lid % SPLIT_KV;
                          const int head = kvh * GQA_RATIO + head_local;
                          const uint32_t h_slm = static_cast<uint32_t>(head_local) * kHeadSlmBytes;
                          detail::gqa_flash_split_body<SPLIT_KV, kIsQ4>(
                              tok, head, kvh, s, h_slm, pos_start_dev, pos_start_imm, kv_cap, q_rot,
                              q_dim, inv_sqrt_d, k_pages, k_scales, v_pages, v_scales, page_table,
                              n_kv_heads, attn_out);
                        });
}

template <bool kIsQ4>
inline sycl::event launch_gqa_flash_decoding_dispatch(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    sycl::half* attn_out, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads, int kv_cap = 0) {
  const int gqa_ratio = n_heads / n_kv_heads;
  const int pos_imm = (pos_start_dev != nullptr) ? 0 : pos_start_imm;
  auto call_slm = [&](auto sk_tag, const int32_t* pdev) {
    return launch_gqa_flash_decoding_slm<decltype(sk_tag)::value, kIsQ4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_imm, pdev,
        n_heads, n_kv_heads, kv_cap);
  };
  auto call_grp = [&](auto gqa_tag) {
    return launch_gqa_group_flash_decoding<decltype(gqa_tag)::value, 8, kIsQ4>(
        q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_imm,
        pos_start_dev, n_heads, n_kv_heads, kv_cap);
  };

  if (pos_start_dev == nullptr) {
    const int raw_seq = pos_start_imm + m;
    const int max_seq = (kv_cap > 0 && raw_seq > kv_cap) ? kv_cap : raw_seq;
    if (max_seq <= 16) return call_slm(std::integral_constant<int, 1>{}, nullptr);
  }
  if (m == 1) return call_slm(std::integral_constant<int, 16>{}, pos_start_dev);
  if (m * n_kv_heads >= 32) {
    if (gqa_ratio == 5) return call_grp(std::integral_constant<int, 5>{});
    if (gqa_ratio == 4) return call_grp(std::integral_constant<int, 4>{});
    if (gqa_ratio == 2) return call_grp(std::integral_constant<int, 2>{});
  }
  return call_slm(std::integral_constant<int, 8>{}, pos_start_dev);
}

sycl::event launch_gqa_flash_decoding(sycl::queue& q, const sycl::half* q_rot,
                                      const int8_t* k_pages, const sycl::half* k_scales,
                                      const int8_t* v_pages, const sycl::half* v_scales,
                                      const int32_t* page_table, sycl::half* attn_out, int m,
                                      int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
                                      int n_kv_heads, int kv_cap, KvQuantMode kv_quant) {
  if (kv_quant == KvQuantMode::kQ4_0) {
    return launch_gqa_flash_decoding_dispatch<true>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                    page_table, attn_out, m, pos_start_imm,
                                                    pos_start_dev, n_heads, n_kv_heads, kv_cap);
  }
  return launch_gqa_flash_decoding_dispatch<false>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                   page_table, attn_out, m, pos_start_imm,
                                                   pos_start_dev, n_heads, n_kv_heads, kv_cap);
}

sycl::event EsimdPagedPrefillAttention::forward(sycl::queue& q, const PrefillAttentionArgs& a) {
  if (a.kv_quant == KvQuantMode::kQ4_0) {
    return launch_gqa_flash_decoding_slm<1, true>(q, a.q_rot, a.k_pages, a.k_scales, a.v_pages,
                                                  a.v_scales, a.page_table, a.attn_out, a.m,
                                                  a.pos_start, nullptr, a.n_heads, a.n_kv_heads);
  }
  return launch_gqa_flash_decoding_slm<1, false>(q, a.q_rot, a.k_pages, a.k_scales, a.v_pages,
                                                 a.v_scales, a.page_table, a.attn_out, a.m,
                                                 a.pos_start, nullptr, a.n_heads, a.n_kv_heads);
}

// Pluggable FlashAttention-2 Cooperative SLM-Tiled XMX DPAS Prefill backend
// reading Q8_0 or Q4_0 Paged KV directly (0 extra VRAM scratch, 0 GRF spills):
namespace detail {

template <bool kApplyScale>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline esimd::simd<sycl::half, 128>
dequant_kv_q4_head128(esimd::simd<uint8_t, 64> bytes, esimd::simd<float, 8> sz, float scale) {
  esimd::simd<uint8_t, 64> lo = bytes & uint8_t(0x0F);
  esimd::simd<uint8_t, 64> hi = bytes >> uint8_t(4);
  esimd::simd<sycl::half, 128> out;
  auto deq32 = [&](const esimd::simd<uint8_t, 32>& qv, int g) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, 32> f =
        esimd::simd<float, 32>(qv) * static_cast<float>(sz[g]) + static_cast<float>(sz[g + 4]);
    if constexpr (kApplyScale) f *= scale;
    return esimd::simd<sycl::half, 32>(f);
  };
  out.select<32, 1>(0) = deq32(lo.select<32, 1>(0), 0);
  out.select<32, 1>(32) = deq32(lo.select<32, 1>(32), 1);
  out.select<32, 1>(64) = deq32(hi.select<32, 1>(0), 2);
  out.select<32, 1>(96) = deq32(hi.select<32, 1>(32), 3);
  return out;
}

template <int kMQ>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void dpas_pv_half128(
    uint32_t v_slm_base, const esimd::simd<sycl::half, kMQ * 16>& p_half,
    esimd::simd<float, kMQ * 8> (&o_tile)[16]) {
  esimd::simd<sycl::half, 128> Ba = esimd::slm_block_load<sycl::half, 128>(v_slm_base);
  esimd::simd<sycl::half, 128> Bb;
#pragma unroll
  for (int db = 0; db < 16; db += 2) {
    Bb = esimd::slm_block_load<sycl::half, 128>(v_slm_base + static_cast<uint32_t>(db + 1) * 256u);
    o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Ba, p_half);
    if (db + 2 < 16) {
      Ba =
          esimd::slm_block_load<sycl::half, 128>(v_slm_base + static_cast<uint32_t>(db + 2) * 256u);
    }
    o_tile[db + 1] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db + 1], Bb, p_half);
  }
}

template <bool kIsQ4>
static sycl::event xmx_prefill_forward_impl(sycl::queue& q, const PrefillAttentionArgs& a) {
  constexpr int kHeadDim = 128;
  constexpr int kPageTokens = 64;
  constexpr int kWgThreads = 16;
  constexpr int kMQ = 4;
  constexpr int kBM = kWgThreads * kMQ;  // 64 queries/WG
  constexpr int kBN = 32;                // 32 KV tokens/tile (half page)

  constexpr uint32_t kQSlmOff = 0u;
  constexpr uint32_t kQSlmBytes = kBM * kHeadDim * sizeof(sycl::half);   // 16384B
  constexpr uint32_t kKsSlmOff = kQSlmOff + kQSlmBytes;                  // 16384B
  constexpr uint32_t kKsSlmBytes = kBN * sizeof(float);                  // 128B
  constexpr uint32_t kKvSlmOff = kKsSlmOff + kKsSlmBytes;                // 16512B
  constexpr uint32_t kKvSlmBytes = kBN * kHeadDim * sizeof(sycl::half);  // 8192B
  constexpr uint32_t kTotalSlmBytes = kKvSlmOff + kKvSlmBytes;           // 24704B

  const int m = a.m;
  const int pos_start = a.pos_start;
  const int n_heads = a.n_heads;
  const int n_kv_heads = a.n_kv_heads;
  const int gqa_ratio = n_heads / n_kv_heads;
  const int q_dim = n_heads * kHeadDim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  const int q_wg_tiles = (m + kBM - 1) / kBM;
  const size_t num_wgs = static_cast<size_t>(n_heads) * q_wg_tiles;

  const sycl::half* q_rot = a.q_rot;
  const int8_t* k_pages = a.k_pages;
  const sycl::half* k_scales = a.k_scales;
  const int8_t* v_pages = a.v_pages;
  const sycl::half* v_scales = a.v_scales;
  const int32_t* page_table = a.page_table;
  sycl::half* attn_out = a.attn_out;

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

        const int m_thr = wg_m0 + lid * kMQ;
        int valid_q = m - m_thr;
        if (valid_q < 0) valid_q = 0;
        if (valid_q > kMQ) valid_q = kMQ;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        constexpr auto kStoreProps = xedeek::esimd_lsc::kStoreStream64;
        const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 8) * 128u;

        // Load Q[4, 128] ONCE into Q_slm in DPAS A-ready layout.
        if (valid_q > 0) {
          esimd::simd<sycl::half, kHeadDim> qr[kMQ];
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            qr[r] = (r < valid_q)
                        ? esimd::block_load<sycl::half, kHeadDim>(
                              q_rot + static_cast<size_t>(m_thr + r) * q_dim + head * kHeadDim,
                              kLoadProps)
                        : esimd::simd<sycl::half, kHeadDim>(0);
          }
#pragma unroll
          for (int dstep = 0; dstep < 8; ++dstep) {
            const int d0 = dstep * 16;
            esimd::simd<sycl::half, kMQ * 16> a_blk;
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              a_blk.select<16, 1>(r * 16) = qr[r].select<16, 1>(d0);
            }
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
        esimd::simd<float, kMQ * 8> o_tile[16];
#pragma unroll
        for (int db = 0; db < 16; ++db) o_tile[db] = 0.0f;

        const int k_nb = lid >> 2;
        const int k_jpair = lid & 3;
        const int v_ks = lid >> 3;
        const int v_p = lid & 7;
        const esimd::simd<int32_t, kBN> lanes32(0, 1);
        const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);

        auto scatter_k_vnni = [&](esimd::simd<sycl::half, 16> ka, esimd::simd<sycl::half, 16> kb,
                                  int dstep) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 16> pairs;
          pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
          pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
          const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 8 + dstep) * 256u;
          esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
        };

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          const int pid = page_table[kv0 / kPageTokens];
          const int slot0 = kv0 & (kPageTokens - 1);
          const int my_slot = slot0 + lid * 2;
          const size_t my_sc_off =
              (static_cast<size_t>(pid) * n_kv_heads + kvh) * kPageTokens + my_slot;
          const int t0 = kv0 + lid * 2;
          const int t1 = t0 + 1;

          // Phase 1: Cooperative load of K[32, 128] and pack into VNNI-2 K_slm.
          if constexpr (kIsQ4) {
            constexpr auto kScaleLoadProps = xedeek::esimd_lsc::kLoadCached32;
            esimd::simd<uint32_t, 32> k_raw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(k_pages + my_sc_off * 64u), kLoadProps);
            esimd::simd<sycl::half, 16> ks_h =
                esimd::block_load<sycl::half, 16>(k_scales + my_sc_off * 8u, kScaleLoadProps);
            auto k_u8 = k_raw.bit_cast_view<uint8_t>();

            esimd::simd<sycl::half, kHeadDim> ka_h =
                (t0 < wg_max_kv) ? dequant_kv_q4_head128<true>(k_u8.select<64, 1>(0),
                                                               ks_h.select<8, 1>(0), inv_sqrt_d)
                                 : esimd::simd<sycl::half, kHeadDim>(0);
            esimd::simd<sycl::half, kHeadDim> kb_h =
                (t1 < wg_max_kv) ? dequant_kv_q4_head128<true>(k_u8.select<64, 1>(64),
                                                               ks_h.select<8, 1>(8), inv_sqrt_d)
                                 : esimd::simd<sycl::half, kHeadDim>(0);
#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              scatter_k_vnni(ka_h.select<16, 1>(dstep * 16), kb_h.select<16, 1>(dstep * 16), dstep);
            }
          } else {
            const size_t my_data_off = my_sc_off * kHeadDim;
            esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(k_pages + my_data_off), kLoadProps);
            esimd::simd<float, 2> ks2;
            ks2[0] =
                (t0 < wg_max_kv) ? (static_cast<float>(k_scales[my_sc_off]) * inv_sqrt_d) : 0.0f;
            ks2[1] = (t1 < wg_max_kv) ? (static_cast<float>(k_scales[my_sc_off + 1]) * inv_sqrt_d)
                                      : 0.0f;
            esimd::slm_block_store<float, 2>(kKsSlmOff + static_cast<uint32_t>(lid) * 8u, ks2,
                                             esimd::properties{esimd::alignment<8>});

            auto k_b = k_raw.bit_cast_view<int8_t>();
#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              scatter_k_vnni(k_b.select<16, 1>(dstep * 16), k_b.select<16, 1>(128 + dstep * 16),
                             dstep);
            }
          }

          esimd::barrier();

          // Phase 2: S[4, 32] = Q_slm[4, 128] * K_slm[32, 128]^T via 32x dpas<8,4>.
          esimd::simd<float, kMQ * 8> s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            esimd::simd<sycl::half, kMQ * 16> Aa =
                esimd::slm_block_load<sycl::half, kMQ * 16>(q_thr_base);
            esimd::simd<sycl::half, kMQ * 16> Ab;
            esimd::simd<sycl::half, 128> Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff);
            esimd::simd<sycl::half, 128> Bb =
                esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 8u * 256u);

#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              auto& A_cur = (dstep & 1) ? Ab : Aa;
              auto& A_nxt = (dstep & 1) ? Aa : Ab;
              const uint32_t d_off = static_cast<uint32_t>(dstep) * 256u;
              const uint32_t dn_off = static_cast<uint32_t>(dstep + 1) * 256u;
              if (dstep + 1 < 8) {
                A_nxt = esimd::slm_block_load<sycl::half, kMQ * 16>(
                    q_thr_base + static_cast<uint32_t>(dstep + 1) * 128u);
              }
              s0 = esimd::xmx::dpas<8, kMQ, float>(s0, Ba, A_cur);
              Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 16u * 256u + d_off);
              s1 = esimd::xmx::dpas<8, kMQ, float>(s1, Bb, A_cur);
              Bb = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 24u * 256u + d_off);
              s2 = esimd::xmx::dpas<8, kMQ, float>(s2, Ba, A_cur);
              if (dstep + 1 < 8) {
                Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + dn_off);
              }
              s3 = esimd::xmx::dpas<8, kMQ, float>(s3, Bb, A_cur);
              if (dstep + 1 < 8) {
                Bb = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 8u * 256u + dn_off);
              }
            }
          }

          // Issue V global load + scales now so fetch overlaps Phase 3 softmax.
          [[maybe_unused]] esimd::simd<uint32_t, 64> v_raw_q8;
          [[maybe_unused]] float vs0 = 0.0f, vs1 = 0.0f;
          [[maybe_unused]] esimd::simd<uint32_t, 32> v_raw_q4;
          [[maybe_unused]] esimd::simd<sycl::half, 16> vs_h_q4;
          if constexpr (kIsQ4) {
            constexpr auto kScaleLoadProps = xedeek::esimd_lsc::kLoadCached32;
            v_raw_q4 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(v_pages + my_sc_off * 64u), kLoadProps);
            vs_h_q4 = esimd::block_load<sycl::half, 16>(v_scales + my_sc_off * 8u, kScaleLoadProps);
          } else {
            const size_t my_data_off = my_sc_off * kHeadDim;
            v_raw_q8 = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(v_pages + my_data_off), kLoadProps);
            vs0 = (t0 < wg_max_kv) ? static_cast<float>(v_scales[my_sc_off]) : 0.0f;
            vs1 = (t1 < wg_max_kv) ? static_cast<float>(v_scales[my_sc_off + 1]) : 0.0f;
          }

          // Phase 3: Vectorized SIMD32 online softmax + causal mask -> P_h[4, 32].
          esimd::simd<sycl::half, kMQ * 16> p_lo = 0;
          esimd::simd<sycl::half, kMQ * 16> p_hi = 0;
          if (valid_q > 0) {
            [[maybe_unused]] esimd::simd<float, kBN> ks_all;
            if constexpr (!kIsQ4) ks_all = esimd::slm_block_load<float, kBN>(kKsSlmOff);
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              if (r < valid_q && kv0 <= q_pos) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = s0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = s1.select<8, 1>(r * 8);
                sc.select<8, 1>(16) = s2.select<8, 1>(r * 8);
                sc.select<8, 1>(24) = s3.select<8, 1>(r * 8);
                if constexpr (!kIsQ4) sc *= ks_all;

                const esimd::simd_mask<kBN> invalid = (kv0 + lanes32) > q_pos;
                sc.merge(-1e30f, invalid);

                const float blk_max = esimd::hmax<float>(sc);
                const float new_max = (blk_max > m_max[r]) ? blk_max : m_max[r];
                const float exp_old = (l_sum[r] > 0.0f) ? esimd::exp(m_max[r] - new_max) : 0.0f;
                esimd::simd<float, kBN> p = esimd::exp(sc - new_max);
                p.merge(0.0f, invalid);

#pragma unroll
                for (int db = 0; db < 16; ++db) o_tile[db].select<8, 1>(r * 8) *= exp_old;
                l_sum[r] = l_sum[r] * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max[r] = new_max;

                p_lo.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(0));
                p_hi.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(16));
              }
            }
          }

          esimd::barrier();

          // Unpack V[2*lid, 2*lid+1] into VNNI-2 V_slm.
          esimd::simd<sycl::half, kHeadDim> va_h = 0;
          esimd::simd<sycl::half, kHeadDim> vb_h = 0;
          if constexpr (kIsQ4) {
            auto v_u8 = v_raw_q4.bit_cast_view<uint8_t>();
            if (t0 < wg_max_kv) {
              va_h = dequant_kv_q4_head128<false>(v_u8.select<64, 1>(0), vs_h_q4.select<8, 1>(0),
                                                  1.0f);
            }
            if (t1 < wg_max_kv) {
              vb_h = dequant_kv_q4_head128<false>(v_u8.select<64, 1>(64), vs_h_q4.select<8, 1>(8),
                                                  1.0f);
            }
          } else {
            auto v_b = v_raw_q8.bit_cast_view<int8_t>();
            va_h.select<64, 1>(0) = esimd::simd<float, 64>(v_b.select<64, 1>(0)) * vs0;
            va_h.select<64, 1>(64) = esimd::simd<float, 64>(v_b.select<64, 1>(64)) * vs0;
            vb_h.select<64, 1>(0) = esimd::simd<float, 64>(v_b.select<64, 1>(128)) * vs1;
            vb_h.select<64, 1>(64) = esimd::simd<float, 64>(v_b.select<64, 1>(192)) * vs1;
          }

          const uint32_t v_half_base = kKvSlmOff + static_cast<uint32_t>(v_ks * 16) * 256u +
                                       static_cast<uint32_t>(v_p) * 32u;
#pragma unroll
          for (int db = 0; db < 16; ++db) {
            esimd::simd<sycl::half, 16> vpack;
            vpack.select<8, 2>(0) = va_h.select<8, 1>(db * 8);
            vpack.select<8, 2>(1) = vb_h.select<8, 1>(db * 8);
            esimd::slm_block_store<sycl::half, 16>(v_half_base + static_cast<uint32_t>(db) * 256u,
                                                   vpack);
          }

          esimd::barrier();

          // Phase 4: O[4, 128] += P_h[4, 32] * V_slm[32, 128] via 32x dpas<8,4>.
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            dpas_pv_half128<kMQ>(kKvSlmOff, p_lo, o_tile);
            if (kv0 + 16 < wg_max_kv) {
              dpas_pv_half128<kMQ>(kKvSlmOff + 16u * 256u, p_hi, o_tile);
            }
          }

          esimd::barrier();
        }

        // Final normalization & single 256B coalesced L2-coherent store per query.
        if (valid_q > 0) {
#pragma unroll
          for (int r = 0; r < kMQ; ++r) {
            if (r < valid_q) {
              const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
              esimd::simd<sycl::half, kHeadDim> out_h;
#pragma unroll
              for (int db = 0; db < 16; ++db) {
                out_h.select<8, 1>(db * 8) =
                    esimd::simd<sycl::half, 8>(o_tile[db].select<8, 1>(r * 8) * inv_l);
              }
              sycl::half* dst = attn_out + static_cast<size_t>(m_thr + r) * q_dim + head * kHeadDim;
              esimd::block_store<sycl::half, kHeadDim>(dst, out_h, kStoreProps);
            }
          }
        }
      });
}

}  // namespace detail

sycl::event EsimdXmxPrefillAttention::forward(sycl::queue& q, const PrefillAttentionArgs& a) {
  if (a.kv_quant == KvQuantMode::kQ4_0) {
    return detail::xmx_prefill_forward_impl<true>(q, a);
  }
  return detail::xmx_prefill_forward_impl<false>(q, a);
}

}  // namespace xedeek::kernels
