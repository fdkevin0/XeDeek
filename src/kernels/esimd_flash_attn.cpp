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
// Kernel 5a: ESIMD FlashDecoding over Q8_0 Paged KV Cache
//   Used for BOTH Decode (M = 1) AND Speculative Verify (M = k+1) with causal
//   masking (query m attends to kv_pos in [0 .. pos_start + m]).
//   Key optimizations for Intel Arc A770 (acm-g10, 32 Xe-cores, 192KB L1, 16MB L2):
//     1. Page-aligned 4-token blocks with page-hoisted page_table lookup
//     2. Concurrent 4 x 256B LSC block loads (K[0..3] + V[0..3] in flight together)
//     3. Vectorized SIMD4 online softmax (1 SIMD4 exp + 1 O-rescale per 4 tokens)
//     4. Parallel SLM reduction (head_dim split across threads, 1 SIMD exp, skips empty splits)
//     5. L1/L2 cached KV hints + GQA-group cooperative WGs for Verify (M>=4)
// ---------------------------------------------------------------------------
namespace detail {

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

      // Issue 4 K tokens + 4 V tokens (4 x 256B) and their scales concurrently
      // so V memory latency overlaps with Q*K dot products and online softmax.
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

      esimd::simd<float, 4> dots;
      {
        esimd::simd<float, kHalfDim> k0 = k_b0.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1 = k_b0.select<kHalfDim, 1>(kHalfDim);
        dots[0] = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      }
      {
        esimd::simd<float, kHalfDim> k0 = k_b0.select<kHalfDim, 1>(128);
        esimd::simd<float, kHalfDim> k1 = k_b0.select<kHalfDim, 1>(192);
        dots[1] = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      }
      {
        esimd::simd<float, kHalfDim> k0 = k_b1.select<kHalfDim, 1>(0);
        esimd::simd<float, kHalfDim> k1 = k_b1.select<kHalfDim, 1>(kHalfDim);
        dots[2] = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      }
      {
        esimd::simd<float, kHalfDim> k0 = k_b1.select<kHalfDim, 1>(128);
        esimd::simd<float, kHalfDim> k1 = k_b1.select<kHalfDim, 1>(192);
        dots[3] = esimd::reduce<float>(q0 * k0 + q1 * k1, std::plus<>{});
      }

      esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
      esimd::simd<float, 4> vs4 = vs_raw.bit_cast_view<sycl::half>();

      if (rem >= 4) {
        dots *= ks4;
        const float blk_max = esimd::hmax<float>(dots);
        const float new_max = (blk_max > m_max) ? blk_max : m_max;
        const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
        const esimd::simd<float, 4> p = esimd::exp(dots - new_max);
        o0 *= exp_old;
        o1 *= exp_old;
        l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
        m_max = new_max;
        const esimd::simd<float, 4> w = p * vs4;

        auto v_b0 = v_raw0.bit_cast_view<int8_t>();
        auto v_b1 = v_raw1.bit_cast_view<int8_t>();
        o0 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(0)) * static_cast<float>(w[0]);
        o1 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(kHalfDim)) *
              static_cast<float>(w[0]);
        o0 +=
            esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(128)) * static_cast<float>(w[1]);
        o1 +=
            esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(192)) * static_cast<float>(w[1]);
        o0 += esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(0)) * static_cast<float>(w[2]);
        o1 += esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(kHalfDim)) *
              static_cast<float>(w[2]);
        o0 +=
            esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(128)) * static_cast<float>(w[3]);
        o1 +=
            esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(192)) * static_cast<float>(w[3]);
      } else {
        // NaN-safe partial tail (rem in 1..3): mask uninitialized tail scales
        // before multiplying so garbage FP16 bits past seq_len cannot poison dots/w.
        esimd::simd<int32_t, 4> lanes(0, 1);
        const esimd::simd_mask<4> invalid = (lanes >= rem);
        ks4.merge(0.0f, invalid);
        vs4.merge(0.0f, invalid);
        dots *= ks4;
        dots.merge(-1e30f, invalid);

        const float blk_max = esimd::hmax<float>(dots);
        const float new_max = (blk_max > m_max) ? blk_max : m_max;
        const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
        esimd::simd<float, 4> p = esimd::exp(dots - new_max);
        p.merge(0.0f, invalid);
        o0 *= exp_old;
        o1 *= exp_old;
        l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
        m_max = new_max;
        const esimd::simd<float, 4> w = p * vs4;

        auto v_b0 = v_raw0.bit_cast_view<int8_t>();
        auto v_b1 = v_raw1.bit_cast_view<int8_t>();
        o0 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(0)) * static_cast<float>(w[0]);
        o1 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(kHalfDim)) *
              static_cast<float>(w[0]);
        if (rem > 1) {
          o0 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(128)) *
                static_cast<float>(w[1]);
          o1 += esimd::simd<float, kHalfDim>(v_b0.select<kHalfDim, 1>(192)) *
                static_cast<float>(w[1]);
        }
        if (rem > 2) {
          o0 +=
              esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(0)) * static_cast<float>(w[2]);
          o1 += esimd::simd<float, kHalfDim>(v_b1.select<kHalfDim, 1>(kHalfDim)) *
                static_cast<float>(w[2]);
        }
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

      // Issue 4 K tokens (256B) + 4 V tokens (256B) + K/V scales+zeros (2 x 64B) concurrently.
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

      if (rem >= 4) {
        esimd::simd<float, 4> dots;
        dots[0] = dot_tok(0);
        dots[1] = dot_tok(1);
        dots[2] = dot_tok(2);
        dots[3] = dot_tok(3);

        const float blk_max = esimd::hmax<float>(dots);
        const float new_max = (blk_max > m_max) ? blk_max : m_max;
        const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
        const esimd::simd<float, 4> p = esimd::exp(dots - new_max);
        o0 *= exp_old;
        o1 *= exp_old;
        o_bias *= exp_old;
        l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
        m_max = new_max;

        accum_v_tok(0, static_cast<float>(p[0]));
        accum_v_tok(1, static_cast<float>(p[1]));
        accum_v_tok(2, static_cast<float>(p[2]));
        accum_v_tok(3, static_cast<float>(p[3]));
      } else {
        // NaN-safe partial tail (rem in 1..3): only read valid scales/zeros.
        esimd::simd<float, 4> dots = -1e30f;
        dots[0] = dot_tok(0);
        if (rem > 1) dots[1] = dot_tok(1);
        if (rem > 2) dots[2] = dot_tok(2);

        esimd::simd<int32_t, 4> lanes(0, 1);
        const esimd::simd_mask<4> invalid = (lanes >= rem);
        const float blk_max = esimd::hmax<float>(dots);
        const float new_max = (blk_max > m_max) ? blk_max : m_max;
        const float exp_old = (l_sum > 0.0f) ? esimd::exp(m_max - new_max) : 0.0f;
        esimd::simd<float, 4> p = esimd::exp(dots - new_max);
        p.merge(0.0f, invalid);
        o0 *= exp_old;
        o1 *= exp_old;
        o_bias *= exp_old;
        l_sum = l_sum * exp_old + esimd::reduce<float>(p, std::plus<>{});
        m_max = new_max;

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

template <int SPLIT_KV>
ESIMD_INLINE void attn_slm_merge_and_store(uint32_t h_slm, int s, int total_blks, float m_max,
                                           float l_sum, const esimd::simd<float, 64>& o0,
                                           const esimd::simd<float, 64>& o1, sycl::half* dst) {
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kMergeThreads = (SPLIT_KV >= 8) ? 8 : SPLIT_KV;
  constexpr int kChunkD = kHeadDim / kMergeThreads;

  if (total_blks <= 1) {
    if (s == 0) {
      const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
      esimd::simd<sycl::half, kHeadDim> out_h;
      out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(o0 * inv_l);
      out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(o1 * inv_l);
      esimd::block_store<sycl::half, kHeadDim>(dst, out_h);
    }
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
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    w_all *= inv_l;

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
    // Pack 16 consecutive queries of the SAME head into each WG so all 16 threads
    // share the exact same KV pages in the 192KB Xe-core L1 cache!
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

          constexpr auto kQProps = xedeek::esimd_lsc::kLoadCached64;
          const sycl::half* q_ptr = q_rot + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kQProps);
          const esimd::simd<float, kHalfDim> q0 =
              esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(0)) * inv_sqrt_d;
          const esimd::simd<float, kHalfDim> q1 =
              esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(kHalfDim)) * inv_sqrt_d;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          esimd::simd<float, kHalfDim> o0 = 0.0f;
          esimd::simd<float, kHalfDim> o1 = 0.0f;

          if constexpr (kIsQ4) {
            detail::attn_accumulate_kv_range_q4(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                                page_table, n_kv_heads, kvh, 0, seq_len, m_max,
                                                l_sum, o0, o1);
          } else {
            detail::attn_accumulate_kv_range(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                             page_table, n_kv_heads, kvh, 0, seq_len, m_max, l_sum,
                                             o0, o1);
          }

          const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
          sycl::half* dst = attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> out_h;
          out_h.select<kHalfDim, 1>(0) = esimd::simd<sycl::half, kHalfDim>(o0 * inv_l);
          out_h.select<kHalfDim, 1>(kHalfDim) = esimd::simd<sycl::half, kHalfDim>(o1 * inv_l);
          esimd::block_store<sycl::half, kHeadDim>(dst, out_h);
        });
  } else {
    // Order WGs with head-inner (or kvh-grouped) so all GQA heads sharing the same
    // KV head co-schedule concurrently and share the 16MB L2 cache!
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
            constexpr auto kQProps = xedeek::esimd_lsc::kLoadCached64;
            const sycl::half* q_ptr = q_rot + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
            esimd::simd<sycl::half, kHeadDim> qh =
                esimd::block_load<sycl::half, kHeadDim>(q_ptr, kQProps);
            const esimd::simd<float, kHalfDim> q0 =
                esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(0)) * inv_sqrt_d;
            const esimd::simd<float, kHalfDim> q1 =
                esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(kHalfDim)) * inv_sqrt_d;

            if constexpr (kIsQ4) {
              detail::attn_accumulate_kv_range_q4(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                                  page_table, n_kv_heads, kvh, kv_begin, kv_end,
                                                  m_max, l_sum, o0, o1);
            } else {
              detail::attn_accumulate_kv_range(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                               page_table, n_kv_heads, kvh, kv_begin, kv_end, m_max,
                                               l_sum, o0, o1);
            }
          }

          sycl::half* dst = attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
          detail::attn_slm_merge_and_store<SPLIT_KV>(0u, s, total_blks, m_max, l_sum, o0, o1, dst);
        });
  }
}

// GQA-Group Cooperative FlashDecoding for Speculative Verify (M >= 4):
//   1 WG = 1 (kvh, tok), with GQA_RATIO * SPLIT_KV threads on the SAME Xe-core!
//   - All GQA_RATIO Q heads for (kvh, tok) execute in lockstep and share KV in L1 (192KB).
//   - Adjacent WGs (wg = kvh * m + tok) process all M tokens of the same kvh and share L2 (16MB).
//   - Launches m * n_kv_heads WGs (40 WGs for M=5 on 14B/8B/0.6B -> saturates all 32 Xe-cores).
template <int GQA_RATIO, int SPLIT_KV, bool kIsQ4 = false>
inline sycl::event launch_gqa_group_flash_decoding(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    sycl::half* attn_out, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads, int kv_cap = 0) {
  static_assert(SPLIT_KV == 4 || SPLIT_KV == 8, "GQA-group SPLIT_KV must be 4 or 8");
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  constexpr int kLocal = GQA_RATIO * SPLIT_KV;
  constexpr uint32_t kHeadSlmBytes = 128u + static_cast<uint32_t>(SPLIT_KV) * 512u;
  constexpr uint32_t kTotalSlmBytes = static_cast<uint32_t>(GQA_RATIO) * kHeadSlmBytes;

  const int q_dim = n_heads * kHeadDim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  const size_t num_wgs = static_cast<size_t>(m) * n_kv_heads;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();

        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int kvh = wg / m;
        const int tok = wg % m;
        const int head_local = lid / SPLIT_KV;
        const int s = lid % SPLIT_KV;
        const int head = kvh * GQA_RATIO + head_local;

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
          constexpr auto kQProps = xedeek::esimd_lsc::kLoadCached64;
          const sycl::half* q_ptr = q_rot + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
          esimd::simd<sycl::half, kHeadDim> qh =
              esimd::block_load<sycl::half, kHeadDim>(q_ptr, kQProps);
          const esimd::simd<float, kHalfDim> q0 =
              esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(0)) * inv_sqrt_d;
          const esimd::simd<float, kHalfDim> q1 =
              esimd::simd<float, kHalfDim>(qh.select<kHalfDim, 1>(kHalfDim)) * inv_sqrt_d;

          if constexpr (kIsQ4) {
            detail::attn_accumulate_kv_range_q4(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                                page_table, n_kv_heads, kvh, kv_begin, kv_end,
                                                m_max, l_sum, o0, o1);
          } else {
            detail::attn_accumulate_kv_range(q0, q1, k_pages, k_scales, v_pages, v_scales,
                                             page_table, n_kv_heads, kvh, kv_begin, kv_end, m_max,
                                             l_sum, o0, o1);
          }
        }

        sycl::half* dst = attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
        const uint32_t h_slm = static_cast<uint32_t>(head_local) * kHeadSlmBytes;
        detail::attn_slm_merge_and_store<SPLIT_KV>(h_slm, s, total_blks, m_max, l_sum, o0, o1, dst);
      });
}

template <bool kIsQ4>
inline sycl::event launch_gqa_flash_decoding_dispatch(
    sycl::queue& q, const sycl::half* q_rot, const int8_t* k_pages, const sycl::half* k_scales,
    const int8_t* v_pages, const sycl::half* v_scales, const int32_t* page_table,
    sycl::half* attn_out, int m, int pos_start_imm, const int32_t* pos_start_dev, int n_heads,
    int n_kv_heads, int kv_cap = 0) {
  const int gqa_ratio = n_heads / n_kv_heads;

  if (pos_start_dev != nullptr) {
    if (m == 1) {
      return launch_gqa_flash_decoding_slm<16, kIsQ4>(q, q_rot, k_pages, k_scales, v_pages,
                                                      v_scales, page_table, attn_out, m, 0,
                                                      pos_start_dev, n_heads, n_kv_heads, kv_cap);
    }
    if (m * n_kv_heads >= 32) {
      if (gqa_ratio == 5) {
        return launch_gqa_group_flash_decoding<5, 8, kIsQ4>(
            q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, 0,
            pos_start_dev, n_heads, n_kv_heads, kv_cap);
      }
      if (gqa_ratio == 4) {
        return launch_gqa_group_flash_decoding<4, 8, kIsQ4>(
            q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, 0,
            pos_start_dev, n_heads, n_kv_heads, kv_cap);
      }
      if (gqa_ratio == 2) {
        return launch_gqa_group_flash_decoding<2, 8, kIsQ4>(
            q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, 0,
            pos_start_dev, n_heads, n_kv_heads, kv_cap);
      }
    }
    return launch_gqa_flash_decoding_slm<8, kIsQ4>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                   page_table, attn_out, m, 0, pos_start_dev,
                                                   n_heads, n_kv_heads, kv_cap);
  }

  const int raw_seq = pos_start_imm + m;
  const int max_seq = (kv_cap > 0 && raw_seq > kv_cap) ? kv_cap : raw_seq;
  if (max_seq <= 16) {
    return launch_gqa_flash_decoding_slm<1, kIsQ4>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                   page_table, attn_out, m, pos_start_imm, nullptr,
                                                   n_heads, n_kv_heads, kv_cap);
  }
  if (m == 1) {
    return launch_gqa_flash_decoding_slm<16, kIsQ4>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                    page_table, attn_out, m, pos_start_imm, nullptr,
                                                    n_heads, n_kv_heads, kv_cap);
  }
  if (m * n_kv_heads >= 32) {
    if (gqa_ratio == 5) {
      return launch_gqa_group_flash_decoding<5, 8, kIsQ4>(
          q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_start_imm,
          nullptr, n_heads, n_kv_heads, kv_cap);
    }
    if (gqa_ratio == 4) {
      return launch_gqa_group_flash_decoding<4, 8, kIsQ4>(
          q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_start_imm,
          nullptr, n_heads, n_kv_heads, kv_cap);
    }
    if (gqa_ratio == 2) {
      return launch_gqa_group_flash_decoding<2, 8, kIsQ4>(
          q, q_rot, k_pages, k_scales, v_pages, v_scales, page_table, attn_out, m, pos_start_imm,
          nullptr, n_heads, n_kv_heads, kv_cap);
    }
  }
  return launch_gqa_flash_decoding_slm<8, kIsQ4>(q, q_rot, k_pages, k_scales, v_pages, v_scales,
                                                 page_table, attn_out, m, pos_start_imm, nullptr,
                                                 n_heads, n_kv_heads, kv_cap);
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

// Default built-in backend: ESIMD causal paged attention (zero external deps,
// exact numerical parity with Decode/Verify FlashDecoding).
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
        // Order WGs by (head, qb_wg) so consecutive WGs share kvh in L2 cache!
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

        // Load Q[4, 128] ONCE into Q_slm in DPAS A-ready layout:
        //   Q_slm[(lid * 8 + dstep) * 128B] = A[4, 16] for d = dstep*16..+15
        if (valid_q > 0) {
          esimd::simd<sycl::half, kHeadDim> qr0 = 0;
          esimd::simd<sycl::half, kHeadDim> qr1 = 0;
          esimd::simd<sycl::half, kHeadDim> qr2 = 0;
          esimd::simd<sycl::half, kHeadDim> qr3 = 0;
          qr0 = esimd::block_load<sycl::half, kHeadDim>(
              q_rot + static_cast<size_t>(m_thr + 0) * q_dim + head * kHeadDim, kLoadProps);
          if (valid_q > 1) {
            qr1 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 1) * q_dim + head * kHeadDim, kLoadProps);
          }
          if (valid_q > 2) {
            qr2 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 2) * q_dim + head * kHeadDim, kLoadProps);
          }
          if (valid_q > 3) {
            qr3 = esimd::block_load<sycl::half, kHeadDim>(
                q_rot + static_cast<size_t>(m_thr + 3) * q_dim + head * kHeadDim, kLoadProps);
          }
          const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 8) * 128u;
#pragma unroll
          for (int dstep = 0; dstep < 8; ++dstep) {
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
        // O accumulator: 16 DPAS output tiles of [4, 8] floats (= 4 x 128 = 64 GRFs)
        esimd::simd<float, kMQ * 8> o_tile[16];
#pragma unroll
        for (int db = 0; db < 16; ++db) {
          o_tile[db] = 0.0f;
        }

        const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 8) * 128u;
        const int k_nb = lid >> 2;    // 0..3 (8-token K block)
        const int k_jpair = lid & 3;  // 0..3 (pair of j columns)
        const int v_ks = lid >> 3;    // 0..1 (16-token V half)
        const int v_p = lid & 7;      // 0..7 (VNNI-2 pair index)
        const esimd::simd<int32_t, kBN> lanes32(0, 1);

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          // Every 32-token tile lies inside a single 64-token page!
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

            esimd::simd<sycl::half, kHeadDim> ka_h = 0;
            esimd::simd<sycl::half, kHeadDim> kb_h = 0;
            if (t0 < wg_max_kv) {
              esimd::simd<uint8_t, 64> b0 = k_u8.select<64, 1>(0);
              esimd::simd<uint8_t, 64> lo = b0 & uint8_t(0x0F);
              esimd::simd<uint8_t, 64> hi = b0 >> uint8_t(4);
              esimd::simd<float, 8> sz = ks_h.select<8, 1>(0);
              ka_h.select<32, 1>(0) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(lo.select<32, 1>(0)) * static_cast<float>(sz[0]) +
                   static_cast<float>(sz[4])) *
                  inv_sqrt_d);
              ka_h.select<32, 1>(32) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(lo.select<32, 1>(32)) * static_cast<float>(sz[1]) +
                   static_cast<float>(sz[5])) *
                  inv_sqrt_d);
              ka_h.select<32, 1>(64) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(hi.select<32, 1>(0)) * static_cast<float>(sz[2]) +
                   static_cast<float>(sz[6])) *
                  inv_sqrt_d);
              ka_h.select<32, 1>(96) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(hi.select<32, 1>(32)) * static_cast<float>(sz[3]) +
                   static_cast<float>(sz[7])) *
                  inv_sqrt_d);
            }
            if (t1 < wg_max_kv) {
              esimd::simd<uint8_t, 64> b1 = k_u8.select<64, 1>(64);
              esimd::simd<uint8_t, 64> lo = b1 & uint8_t(0x0F);
              esimd::simd<uint8_t, 64> hi = b1 >> uint8_t(4);
              esimd::simd<float, 8> sz = ks_h.select<8, 1>(8);
              kb_h.select<32, 1>(0) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(lo.select<32, 1>(0)) * static_cast<float>(sz[0]) +
                   static_cast<float>(sz[4])) *
                  inv_sqrt_d);
              kb_h.select<32, 1>(32) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(lo.select<32, 1>(32)) * static_cast<float>(sz[1]) +
                   static_cast<float>(sz[5])) *
                  inv_sqrt_d);
              kb_h.select<32, 1>(64) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(hi.select<32, 1>(0)) * static_cast<float>(sz[2]) +
                   static_cast<float>(sz[6])) *
                  inv_sqrt_d);
              kb_h.select<32, 1>(96) = esimd::simd<sycl::half, 32>(
                  (esimd::simd<float, 32>(hi.select<32, 1>(32)) * static_cast<float>(sz[3]) +
                   static_cast<float>(sz[7])) *
                  inv_sqrt_d);
            }
            const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);
#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              const int d0 = dstep * 16;
              esimd::simd<sycl::half, 16> ka = ka_h.select<16, 1>(d0);
              esimd::simd<sycl::half, 16> kb = kb_h.select<16, 1>(d0);
              esimd::simd<uint32_t, 16> pairs;
              pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
              pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
              const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 8 + dstep) * 256u;
              esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
            }
          } else {
            const size_t my_data_off = my_sc_off * kHeadDim;
            esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(k_pages + my_data_off), kLoadProps);
            const float ks0 =
                (t0 < wg_max_kv) ? (static_cast<float>(k_scales[my_sc_off]) * inv_sqrt_d) : 0.0f;
            const float ks1 = (t1 < wg_max_kv)
                                  ? (static_cast<float>(k_scales[my_sc_off + 1]) * inv_sqrt_d)
                                  : 0.0f;
            esimd::simd<float, 2> ks2;
            ks2[0] = ks0;
            ks2[1] = ks1;
            esimd::slm_block_store<float, 2>(kKsSlmOff + static_cast<uint32_t>(lid) * 8u, ks2,
                                             esimd::properties{esimd::alignment<8>});

            auto k_b = k_raw.bit_cast_view<int8_t>();
            const esimd::simd<uint32_t, 8> p_offs(static_cast<uint32_t>(k_jpair) * 8u, 32u);
#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              const int d0 = dstep * 16;
              esimd::simd<sycl::half, 16> ka = k_b.select<16, 1>(d0);
              esimd::simd<sycl::half, 16> kb = k_b.select<16, 1>(128 + d0);
              esimd::simd<uint32_t, 16> pairs;
              pairs.select<8, 2>(0) = ka.bit_cast_view<uint32_t>();
              pairs.select<8, 2>(1) = kb.bit_cast_view<uint32_t>();
              const uint32_t blk_base = kKvSlmOff + static_cast<uint32_t>(k_nb * 8 + dstep) * 256u;
              esimd::slm_scatter<uint64_t, 8>(p_offs + blk_base, pairs.bit_cast_view<uint64_t>());
            }
          }

          esimd::barrier();

          // Phase 2: S[4, 32] = Q_slm[4, 128] * K_slm[32, 128]^T via 32x dpas<8,4>
          //   Double-buffer BOTH K_slm (Ba/Bb) and Q_slm (Aa/Ab) across dsteps so
          //   every 256B/128B SLM load overlaps behind dpas.8x4, plus causal-skip
          //   threads whose queries all lie strictly before kv0!
          esimd::simd<float, kMQ * 8> s0 = 0.0f;
          esimd::simd<float, kMQ * 8> s1 = 0.0f;
          esimd::simd<float, kMQ * 8> s2 = 0.0f;
          esimd::simd<float, kMQ * 8> s3 = 0.0f;

          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            esimd::simd<sycl::half, kMQ * 16> Aa =
                esimd::slm_block_load<sycl::half, kMQ * 16>(q_thr_base);
            esimd::simd<sycl::half, kMQ * 16> Ab;
            esimd::simd<sycl::half, 128> Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff);
            esimd::simd<sycl::half, 128> Bb =
                esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 8u * 256u);

#pragma unroll
            for (int dstep = 0; dstep < 8; dstep += 2) {
              // Even dstep: consume Aa, prefetch Ab for dstep+1
              const uint32_t d0_off = static_cast<uint32_t>(dstep) * 256u;
              Ab = esimd::slm_block_load<sycl::half, kMQ * 16>(
                  q_thr_base + static_cast<uint32_t>(dstep + 1) * 128u);
              s0 = esimd::xmx::dpas<8, kMQ, float>(s0, Ba, Aa);
              Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 16u * 256u + d0_off);
              s1 = esimd::xmx::dpas<8, kMQ, float>(s1, Bb, Aa);
              Bb = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 24u * 256u + d0_off);
              s2 = esimd::xmx::dpas<8, kMQ, float>(s2, Ba, Aa);
              Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff +
                                                          static_cast<uint32_t>(dstep + 1) * 256u);
              s3 = esimd::xmx::dpas<8, kMQ, float>(s3, Bb, Aa);
              Bb = esimd::slm_block_load<sycl::half, 128>(
                  kKvSlmOff + static_cast<uint32_t>(8 + dstep + 1) * 256u);

              // Odd dstep+1: consume Ab, prefetch Aa for dstep+2
              const uint32_t d1_off = static_cast<uint32_t>(dstep + 1) * 256u;
              if (dstep + 2 < 8) {
                Aa = esimd::slm_block_load<sycl::half, kMQ * 16>(
                    q_thr_base + static_cast<uint32_t>(dstep + 2) * 128u);
              }
              s0 = esimd::xmx::dpas<8, kMQ, float>(s0, Ba, Ab);
              Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 16u * 256u + d1_off);
              s1 = esimd::xmx::dpas<8, kMQ, float>(s1, Bb, Ab);
              Bb = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 24u * 256u + d1_off);
              s2 = esimd::xmx::dpas<8, kMQ, float>(s2, Ba, Ab);
              if (dstep + 2 < 8) {
                Ba = esimd::slm_block_load<sycl::half, 128>(
                    kKvSlmOff + static_cast<uint32_t>(dstep + 2) * 256u);
              }
              s3 = esimd::xmx::dpas<8, kMQ, float>(s3, Bb, Ab);
              if (dstep + 2 < 8) {
                Bb = esimd::slm_block_load<sycl::half, 128>(
                    kKvSlmOff + static_cast<uint32_t>(8 + dstep + 2) * 256u);
              }
            }
          }

          // Issue V global load + scales NOW so GDDR/L2 fetch overlaps
          // with Phase 3 vectorized online softmax!
          [[maybe_unused]] esimd::simd<uint32_t, 64> v_raw_q8;
          [[maybe_unused]] float vs0 = 0.0f;
          [[maybe_unused]] float vs1 = 0.0f;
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

          // Phase 3: Vectorized SIMD32 online softmax + causal mask -> P_h[4, 32]
          esimd::simd<sycl::half, kMQ * 16> p_lo = 0;
          esimd::simd<sycl::half, kMQ * 16> p_hi = 0;
          if (valid_q > 0) {
            [[maybe_unused]] esimd::simd<float, kBN> ks_all;
            if constexpr (!kIsQ4) {
              ks_all = esimd::slm_block_load<float, kBN>(kKsSlmOff);
            }

#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = pos_start + m_thr + r;
              if (r < valid_q && kv0 <= q_pos) {
                esimd::simd<float, kBN> sc;
                sc.select<8, 1>(0) = s0.select<8, 1>(r * 8);
                sc.select<8, 1>(8) = s1.select<8, 1>(r * 8);
                sc.select<8, 1>(16) = s2.select<8, 1>(r * 8);
                sc.select<8, 1>(24) = s3.select<8, 1>(r * 8);
                if constexpr (!kIsQ4) {
                  sc *= ks_all;
                }

                const esimd::simd_mask<kBN> invalid = (kv0 + lanes32) > q_pos;
                sc.merge(-1e30f, invalid);

                const float blk_max = esimd::hmax<float>(sc);
                const float new_max = (blk_max > m_max[r]) ? blk_max : m_max[r];
                const float exp_old = (l_sum[r] > 0.0f) ? esimd::exp(m_max[r] - new_max) : 0.0f;
                esimd::simd<float, kBN> p = esimd::exp(sc - new_max);
                p.merge(0.0f, invalid);

#pragma unroll
                for (int db = 0; db < 16; ++db) {
                  o_tile[db].select<8, 1>(r * 8) *= exp_old;
                }
                l_sum[r] = l_sum[r] * exp_old + esimd::reduce<float>(p, std::plus<>{});
                m_max[r] = new_max;

                p_lo.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(0));
                p_hi.select<16, 1>(r * 16) = esimd::simd<sycl::half, 16>(p.select<16, 1>(16));
              }
            }
          }

          // Ensure all threads finished reading K_slm before reusing KV_slm for V!
          esimd::barrier();

          // Unpack V[2*lid, 2*lid+1] into VNNI-2 V_slm (contiguous 32B stores!)
          esimd::simd<sycl::half, kHeadDim> va_h = 0;
          esimd::simd<sycl::half, kHeadDim> vb_h = 0;
          if constexpr (kIsQ4) {
            auto v_u8 = v_raw_q4.bit_cast_view<uint8_t>();
            if (t0 < wg_max_kv) {
              esimd::simd<uint8_t, 64> b0 = v_u8.select<64, 1>(0);
              esimd::simd<uint8_t, 64> lo = b0 & uint8_t(0x0F);
              esimd::simd<uint8_t, 64> hi = b0 >> uint8_t(4);
              esimd::simd<float, 8> sz = vs_h_q4.select<8, 1>(0);
              va_h.select<32, 1>(0) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(lo.select<32, 1>(0)) * static_cast<float>(sz[0]) +
                  static_cast<float>(sz[4]));
              va_h.select<32, 1>(32) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(lo.select<32, 1>(32)) * static_cast<float>(sz[1]) +
                  static_cast<float>(sz[5]));
              va_h.select<32, 1>(64) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(hi.select<32, 1>(0)) * static_cast<float>(sz[2]) +
                  static_cast<float>(sz[6]));
              va_h.select<32, 1>(96) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(hi.select<32, 1>(32)) * static_cast<float>(sz[3]) +
                  static_cast<float>(sz[7]));
            }
            if (t1 < wg_max_kv) {
              esimd::simd<uint8_t, 64> b1 = v_u8.select<64, 1>(64);
              esimd::simd<uint8_t, 64> lo = b1 & uint8_t(0x0F);
              esimd::simd<uint8_t, 64> hi = b1 >> uint8_t(4);
              esimd::simd<float, 8> sz = vs_h_q4.select<8, 1>(8);
              vb_h.select<32, 1>(0) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(lo.select<32, 1>(0)) * static_cast<float>(sz[0]) +
                  static_cast<float>(sz[4]));
              vb_h.select<32, 1>(32) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(lo.select<32, 1>(32)) * static_cast<float>(sz[1]) +
                  static_cast<float>(sz[5]));
              vb_h.select<32, 1>(64) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(hi.select<32, 1>(0)) * static_cast<float>(sz[2]) +
                  static_cast<float>(sz[6]));
              vb_h.select<32, 1>(96) = esimd::simd<sycl::half, 32>(
                  esimd::simd<float, 32>(hi.select<32, 1>(32)) * static_cast<float>(sz[3]) +
                  static_cast<float>(sz[7]));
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

          // Phase 4: O[4, 128] += P_h[4, 32] * V_slm[32, 128] via 32x dpas<8,4>
          //   Ping-pong Ba/Bb SLM loads so each 256B V tile arrives behind dpas.8x4.
          if (valid_q > 0 && kv0 <= (pos_start + m_thr + valid_q - 1)) {
            esimd::simd<sycl::half, 128> Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff);
            esimd::simd<sycl::half, 128> Bb;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
              Bb = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff +
                                                          static_cast<uint32_t>(db + 1) * 256u);
              o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Ba, p_lo);
              if (db + 2 < 16) {
                Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff +
                                                            static_cast<uint32_t>(db + 2) * 256u);
              }
              o_tile[db + 1] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db + 1], Bb, p_lo);
            }
            if (kv0 + 16 < wg_max_kv) {
              Ba = esimd::slm_block_load<sycl::half, 128>(kKvSlmOff + 16u * 256u);
#pragma unroll
              for (int db = 0; db < 16; db += 2) {
                Bb = esimd::slm_block_load<sycl::half, 128>(
                    kKvSlmOff + static_cast<uint32_t>(16 + db + 1) * 256u);
                o_tile[db] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db], Ba, p_hi);
                if (db + 2 < 16) {
                  Ba = esimd::slm_block_load<sycl::half, 128>(
                      kKvSlmOff + static_cast<uint32_t>(16 + db + 2) * 256u);
                }
                o_tile[db + 1] = esimd::xmx::dpas<8, kMQ, float>(o_tile[db + 1], Bb, p_hi);
              }
            }
          }

          // Ensure all threads finished reading V_slm before next tile writes K_slm!
          esimd::barrier();
        }

        // Final normalization & single 256B coalesced L2-coherent store per query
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
