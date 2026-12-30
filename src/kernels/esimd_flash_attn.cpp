#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "kernels/esimd_abi_types.hpp"
#include "kernels/esimd_attn_common.hpp"
#include "kernels/esimd_kv_quant_detail.hpp"
#include "kernels/esimd_lsc_props.hpp"

namespace xedeek::kernels {

namespace esimd = sycl::ext::intel::esimd;
namespace ad = attn_detail;

// ---------------------------------------------------------------------------
// Kernel 5a: ESIMD FlashDecoding over Q8_0 / Q4_0 Paged KV Cache
// ---------------------------------------------------------------------------
namespace detail {

template <bool kPartial>
ESIMD_INLINE float online_softmax_step4(const esimd::simd<float, 4>& dots,
                                        const esimd::simd_mask<4>& invalid, float& m_max,
                                        float& l_sum, esimd::simd<float, 64>& o0,
                                        esimd::simd<float, 64>& o1, esimd::simd<float, 4>& p_out) {
  const float exp_old =
      ad::online_softmax_update_vec<4, kPartial>(dots, invalid, m_max, l_sum, p_out);
  o0 *= exp_old;
  o1 *= exp_old;
  return exp_old;
}

template <KvQuantMode kKvQuant>
ESIMD_INLINE void attn_accumulate_kv_range(esimd::simd<float, 64> q0, esimd::simd<float, 64> q1,
                                           const int8_t* k_pages, const sycl::half* k_scales,
                                           const int8_t* v_pages, const sycl::half* v_scales,
                                           const int32_t* page_table, int n_kv_heads, int kvh,
                                           int kv_begin, int kv_end, float& m_max, float& l_sum,
                                           esimd::simd<float, 64>& o0, esimd::simd<float, 64>& o1) {
  constexpr int kHalfDim = 64, kPageTokens = 64;
  constexpr bool kKIsQ4 = (kKvQuant == KvQuantMode::kQ4_0);
  constexpr bool kVIsQ4 = (kKvQuant != KvQuantMode::kQ8_0);
  constexpr int kKDataBytes = kKIsQ4 ? 64 : 128;
  constexpr int kKScaleHalfs = kKIsQ4 ? 8 : 1;
  constexpr int kVDataBytes = kVIsQ4 ? 64 : 128;
  constexpr int kVScaleHalfs = kVIsQ4 ? 8 : 1;
  if (kv_begin >= kv_end) return;

  constexpr auto kKvProps = xedeek::esimd_lsc::kLoadCached64;
  constexpr auto kScaleProps = xedeek::esimd_lsc::kLoadCached8;

  [[maybe_unused]] esimd::simd<float, 4> q_sum = 0.0f;
  [[maybe_unused]] esimd::simd<float, 4> o_bias = 0.0f;
  if constexpr (kKIsQ4) {
    q_sum[0] = esimd::reduce<float>(esimd::simd<float, 32>(q0.select<32, 1>(0)), std::plus<>{});
    q_sum[1] = esimd::reduce<float>(esimd::simd<float, 32>(q0.select<32, 1>(32)), std::plus<>{});
    q_sum[2] = esimd::reduce<float>(esimd::simd<float, 32>(q1.select<32, 1>(0)), std::plus<>{});
    q_sum[3] = esimd::reduce<float>(esimd::simd<float, 32>(q1.select<32, 1>(32)), std::plus<>{});
  }

  const int p_end = (kv_end - 1) / kPageTokens;
  for (int p_idx = kv_begin / kPageTokens; p_idx <= p_end; ++p_idx) {
    int slot_begin = 0, slot_end = 0;
    const size_t page_tok_base = ad::paged_kv_page_bounds(
        page_table, p_idx, kv_begin, kv_end, kPageTokens, n_kv_heads, kvh, slot_begin, slot_end);
    const size_t page_k_data_base = page_tok_base * kKDataBytes;
    const size_t page_k_scale_base = page_tok_base * kKScaleHalfs;
    const size_t page_v_data_base = page_tok_base * kVDataBytes;
    const size_t page_v_scale_base = page_tok_base * kVScaleHalfs;

    for (int slot = slot_begin; slot < slot_end; slot += 4) {
      const int rem = slot_end - slot;
      const size_t k_blk_off = page_k_data_base + static_cast<size_t>(slot) * kKDataBytes;
      const size_t k_sc_off = page_k_scale_base + static_cast<size_t>(slot) * kKScaleHalfs;
      const size_t v_blk_off = page_v_data_base + static_cast<size_t>(slot) * kVDataBytes;
      const size_t v_sc_off = page_v_scale_base + static_cast<size_t>(slot) * kVScaleHalfs;

      [[maybe_unused]] esimd::simd<uint32_t, 64> v_raw0_q8, v_raw1_q8;
      [[maybe_unused]] esimd::simd<uint32_t, 2> vs_raw_q8;
      [[maybe_unused]] esimd::simd<uint32_t, 64> v_raw_q4;
      [[maybe_unused]] esimd::simd<sycl::half, 32> vs_h_q4;

      esimd::simd<float, 4> dots = -1e30f;
      if constexpr (!kKIsQ4) {
        esimd::simd<uint32_t, 64> k_raw0 = esimd::block_load<uint32_t, 64>(
            reinterpret_cast<const uint32_t*>(k_pages + k_blk_off), kKvProps);
        esimd::simd<uint32_t, 64> k_raw1 = esimd::block_load<uint32_t, 64>(
            reinterpret_cast<const uint32_t*>(k_pages + k_blk_off + 256), kKvProps);
        esimd::simd<uint32_t, 2> ks_raw = esimd::block_load<uint32_t, 2>(
            reinterpret_cast<const uint32_t*>(k_scales + k_sc_off), kScaleProps);
        if constexpr (!kVIsQ4) {
          vs_raw_q8 = esimd::block_load<uint32_t, 2>(
              reinterpret_cast<const uint32_t*>(v_scales + v_sc_off), kScaleProps);
          v_raw0_q8 = esimd::block_load<uint32_t, 64>(
              reinterpret_cast<const uint32_t*>(v_pages + v_blk_off), kKvProps);
          v_raw1_q8 = esimd::block_load<uint32_t, 64>(
              reinterpret_cast<const uint32_t*>(v_pages + v_blk_off + 256), kKvProps);
        } else {
          vs_h_q4 = esimd::block_load<sycl::half, 32>(v_scales + v_sc_off, kKvProps);
          v_raw_q4 = esimd::block_load<uint32_t, 64>(
              reinterpret_cast<const uint32_t*>(v_pages + v_blk_off), kKvProps);
        }
        auto k_b0 = k_raw0.bit_cast_view<int8_t>(), k_b1 = k_raw1.bit_cast_view<int8_t>();
        auto dot_k = [&](auto& kb, uint16_t off) SYCL_ESIMD_FUNCTION -> float {
          return esimd::reduce<float>(
              q0 * esimd::simd<float, kHalfDim>(kb.template select<kHalfDim, 1>(off)) +
                  q1 *
                      esimd::simd<float, kHalfDim>(kb.template select<kHalfDim, 1>(off + kHalfDim)),
              std::plus<>{});
        };
        dots[0] = dot_k(k_b0, 0);
        dots[1] = dot_k(k_b0, 128);
        dots[2] = dot_k(k_b1, 0);
        dots[3] = dot_k(k_b1, 128);
        esimd::simd<float, 4> ks4 = ks_raw.bit_cast_view<sycl::half>();
        if (rem < 4) {
          const esimd::simd_mask<4> invalid = (esimd::simd<int32_t, 4>(0, 1) >= rem);
          ks4.merge(0.0f, invalid);
          dots *= ks4;
          dots.merge(-1e30f, invalid);
        } else {
          dots *= ks4;
        }
      } else {
        esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
            reinterpret_cast<const uint32_t*>(k_pages + k_blk_off), kKvProps);
        esimd::simd<sycl::half, 32> ks_h =
            esimd::block_load<sycl::half, 32>(k_scales + k_sc_off, kKvProps);
        vs_h_q4 = esimd::block_load<sycl::half, 32>(v_scales + v_sc_off, kKvProps);
        v_raw_q4 = esimd::block_load<uint32_t, 64>(
            reinterpret_cast<const uint32_t*>(v_pages + v_blk_off), kKvProps);
        auto k_u8 = k_raw.bit_cast_view<uint8_t>();
        auto dot_tok = [&](int t) -> float {
          return ad::q4_dot_128(q0, q1, q_sum, k_u8.select<64, 1>(t * 64),
                                ks_h.select<8, 1>(t * 8));
        };
        if (rem >= 4) {
#pragma unroll
          for (int t = 0; t < 4; ++t) dots[t] = dot_tok(t);
        } else {
          dots[0] = dot_tok(0);
          if (rem > 1) dots[1] = dot_tok(1);
          if (rem > 2) dots[2] = dot_tok(2);
        }
      }

      esimd::simd<float, 4> p;
      const esimd::simd_mask<4> invalid = (esimd::simd<int32_t, 4>(0, 1) >= rem);
      const float exp_old =
          (rem >= 4)
              ? online_softmax_step4<false>(dots, esimd::simd_mask<4>(0), m_max, l_sum, o0, o1, p)
              : online_softmax_step4<true>(dots, invalid, m_max, l_sum, o0, o1, p);
      if constexpr (kVIsQ4) o_bias *= exp_old;

      if constexpr (!kVIsQ4) {
        auto v_b0 = v_raw0_q8.bit_cast_view<int8_t>(), v_b1 = v_raw1_q8.bit_cast_view<int8_t>();
        auto accum_v = [&](auto& vb, uint16_t off, float wt) SYCL_ESIMD_FUNCTION {
          o0 += esimd::simd<float, kHalfDim>(vb.template select<kHalfDim, 1>(off)) * wt;
          o1 += esimd::simd<float, kHalfDim>(vb.template select<kHalfDim, 1>(off + kHalfDim)) * wt;
        };
        esimd::simd<float, 4> vs4 = vs_raw_q8.bit_cast_view<sycl::half>();
        if (rem < 4) vs4.merge(0.0f, invalid);
        const esimd::simd<float, 4> w = p * vs4;
        accum_v(v_b0, 0, static_cast<float>(w[0]));
        if (rem >= 4) {
          accum_v(v_b0, 128, static_cast<float>(w[1]));
          accum_v(v_b1, 0, static_cast<float>(w[2]));
          accum_v(v_b1, 128, static_cast<float>(w[3]));
        } else {
          if (rem > 1) accum_v(v_b0, 128, static_cast<float>(w[1]));
          if (rem > 2) accum_v(v_b1, 0, static_cast<float>(w[2]));
        }
      } else {
        auto v_u8 = v_raw_q4.bit_cast_view<uint8_t>();
        auto accum_v_tok = [&](int t, float pt) {
          ad::q4_accum_v_128(o0, o1, o_bias, v_u8.select<64, 1>(t * 64),
                             vs_h_q4.select<8, 1>(t * 8), pt);
        };
        if (rem >= 4) {
#pragma unroll
          for (int t = 0; t < 4; ++t) accum_v_tok(t, static_cast<float>(p[t]));
        } else {
          accum_v_tok(0, static_cast<float>(p[0]));
          if (rem > 1) accum_v_tok(1, static_cast<float>(p[1]));
          if (rem > 2) accum_v_tok(2, static_cast<float>(p[2]));
        }
      }
    }
  }
  if constexpr (kVIsQ4) {
    o0.select<32, 1>(0) += static_cast<float>(o_bias[0]);
    o0.select<32, 1>(32) += static_cast<float>(o_bias[1]);
    o1.select<32, 1>(0) += static_cast<float>(o_bias[2]);
    o1.select<32, 1>(32) += static_cast<float>(o_bias[3]);
  }
}

template <KvQuantMode kKvQuant>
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

  attn_accumulate_kv_range<kKvQuant>(q0, q1, k_pages, k_scales, v_pages, v_scales, page_table,
                                     n_kv_heads, kvh, kv_begin, kv_end, m_max, l_sum, o0, o1);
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
    const esimd::simd<float, SPLIT_KV> w_all =
        ad::attn_slm_compute_weights<SPLIT_KV, false>(h_slm, h_slm + 64u, false, 0.0f);
    const uint32_t d_byte_off = static_cast<uint32_t>(s * kChunkD) * sizeof(float);
    const esimd::simd<float, kChunkD> acc =
        ad::attn_slm_weighted_accum<SPLIT_KV, kChunkD>(h_slm + 128u, 512u, d_byte_off, w_all);
    esimd::block_store<sycl::half, kChunkD>(dst + s * kChunkD,
                                            esimd::simd<sycl::half, kChunkD>(acc));
  }
}

template <int SPLIT_KV, KvQuantMode kKvQuant>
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
  int kv_begin = 0, kv_end = 0;
  ad::compute_split_range(seq_len, s, SPLIT_KV, kv_begin, kv_end);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  esimd::simd<float, kHalfDim> o0 = 0.0f;
  esimd::simd<float, kHalfDim> o1 = 0.0f;

  if (kv_begin < kv_end) {
    load_q_and_accum_range<kKvQuant>(q_rot, tok, head, q_dim, inv_sqrt_d, k_pages, k_scales,
                                     v_pages, v_scales, page_table, n_kv_heads, kvh, kv_begin,
                                     kv_end, m_max, l_sum, o0, o1);
  }

  sycl::half* dst = attn_out + static_cast<size_t>(tok) * q_dim + head * kHeadDim;
  attn_slm_merge_and_store<SPLIT_KV>(h_slm, s, total_blks, m_max, l_sum, o0, o1, dst);
}

}  // namespace detail

template <int SPLIT_KV, KvQuantMode kKvQuant = KvQuantMode::kQ8_0>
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
  const size_t total_items = static_cast<size_t>(m) * n_heads;
  const ::xedeek::GqaFlashDecodeParams p{
      q_rot,      k_pages,       k_scales,    v_pages, v_scales,      page_table,
      attn_out,   pos_start_dev, total_items, m,       pos_start_imm, n_heads,
      n_kv_heads, gqa_ratio,     q_dim,       kv_cap,  inv_sqrt_d,
  };

  if constexpr (SPLIT_KV == 1) {
    constexpr size_t kLocal = 16;
    const size_t global = ((total_items + kLocal - 1) / kLocal) * kLocal;

    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const size_t tid = item.get_global_linear_id();
          if (tid >= p.total_items) return;

          const int head = static_cast<int>(tid / static_cast<size_t>(p.m));
          const int tok = static_cast<int>(tid % static_cast<size_t>(p.m));
          const int kvh = head / p.gqa_ratio;
          const int pos_base = (p.pos_start_dev != nullptr) ? p.pos_start_dev[0] : p.pos_start_imm;
          const int raw_seq = pos_base + tok + 1;
          const int seq_len = (p.kv_cap > 0 && raw_seq > p.kv_cap) ? p.kv_cap : raw_seq;

          float m_max = -1e30f;
          float l_sum = 0.0f;
          esimd::simd<float, kHalfDim> o0 = 0.0f;
          esimd::simd<float, kHalfDim> o1 = 0.0f;

          detail::load_q_and_accum_range<kKvQuant>(
              static_cast<const sycl::half*>(p.q_rot), tok, head, p.q_dim, p.inv_sqrt_d, p.k_pages,
              static_cast<const sycl::half*>(p.k_scales), p.v_pages,
              static_cast<const sycl::half*>(p.v_scales), p.page_table, p.n_kv_heads, kvh, 0,
              seq_len, m_max, l_sum, o0, o1);

          detail::store_head128_norm(static_cast<sycl::half*>(p.attn_out) +
                                         static_cast<size_t>(tok) * p.q_dim + head * kHeadDim,
                                     l_sum, o0, o1);
        });
  } else {
    const size_t num_wgs = static_cast<size_t>(m) * n_heads;

    return q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_wgs * SPLIT_KV), sycl::range<1>(SPLIT_KV)),
        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kHeadSlmBytes>();
          const int wg = static_cast<int>(item.get_group(0));
          const int s = static_cast<int>(item.get_local_id(0));
          const int tok = wg / p.n_heads;
          const int head = wg % p.n_heads;
          const int kvh = head / p.gqa_ratio;
          detail::gqa_flash_split_body<SPLIT_KV, kKvQuant>(
              tok, head, kvh, s, 0u, p.pos_start_dev, p.pos_start_imm, p.kv_cap,
              static_cast<const sycl::half*>(p.q_rot), p.q_dim, p.inv_sqrt_d, p.k_pages,
              static_cast<const sycl::half*>(p.k_scales), p.v_pages,
              static_cast<const sycl::half*>(p.v_scales), p.page_table, p.n_kv_heads,
              static_cast<sycl::half*>(p.attn_out));
        });
  }
}

// GQA-Group Cooperative FlashDecoding for Speculative Verify (M >= 4).
template <int GQA_RATIO, int SPLIT_KV, KvQuantMode kKvQuant = KvQuantMode::kQ8_0>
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
  const ::xedeek::GqaFlashDecodeParams p{
      q_rot,      k_pages,       k_scales,
      v_pages,    v_scales,      page_table,
      attn_out,   pos_start_dev, static_cast<uint64_t>(m) * static_cast<uint64_t>(n_heads),
      m,          pos_start_imm, n_heads,
      n_kv_heads, GQA_RATIO,     q_dim,
      kv_cap,     inv_sqrt_d,
  };

  return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
                        [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                          esimd::slm_init<kTotalSlmBytes>();
                          const int wg = static_cast<int>(item.get_group(0));
                          const int lid = static_cast<int>(item.get_local_id(0));
                          const int kvh = wg / p.m;
                          const int tok = wg % p.m;
                          const int head_local = lid / SPLIT_KV;
                          const int s = lid % SPLIT_KV;
                          const int head = kvh * GQA_RATIO + head_local;
                          const uint32_t h_slm = static_cast<uint32_t>(head_local) * kHeadSlmBytes;
                          detail::gqa_flash_split_body<SPLIT_KV, kKvQuant>(
                              tok, head, kvh, s, h_slm, p.pos_start_dev, p.pos_start_imm, p.kv_cap,
                              static_cast<const sycl::half*>(p.q_rot), p.q_dim, p.inv_sqrt_d,
                              p.k_pages, static_cast<const sycl::half*>(p.k_scales), p.v_pages,
                              static_cast<const sycl::half*>(p.v_scales), p.page_table,
                              p.n_kv_heads, static_cast<sycl::half*>(p.attn_out));
                        });
}

// 2-stage GQA-grouped Split-KV (kSplitKv=32) FlashDecoding for M=1 long-context decode.
// All `gqa_ratio` query heads sharing one KV head execute in the same WG (same Xe-core L1),
// slashing GDDR6 KV bandwidth by `gqa_ratio`x (e.g. 8x on Qwen3-Coder 32Q/4KV) with 0 SLM.
template <KvQuantMode kKvQuant = KvQuantMode::kQ8_0>
inline sycl::event launch_gqa_decode_128_split_s1(sycl::queue& q,
                                                  ::xedeek::GqaFlashDecodeParams p) {
  constexpr int kSplitKv = 32;
  constexpr int kHeadDim = 128;
  constexpr int kHalfDim = 64;
  const size_t num_wgs = static_cast<size_t>(p.m) * p.n_kv_heads * kSplitKv;
  const size_t local = static_cast<size_t>(p.gqa_ratio);

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * local), sycl::range<1>(local)),
      [p](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int q_local = static_cast<int>(item.get_local_id(0));
        const int sp = wg % kSplitKv;
        const int wg_kv = wg / kSplitKv;
        const int tok = wg_kv / p.n_kv_heads;
        const int kvh = wg_kv % p.n_kv_heads;
        const int head = kvh * p.gqa_ratio + q_local;

        const int pos_base = (p.pos_start_dev != nullptr) ? p.pos_start_dev[0] : p.pos_start_imm;
        const int raw_seq = pos_base + tok + 1;
        const int seq_len = (p.kv_cap > 0 && raw_seq > p.kv_cap) ? p.kv_cap : raw_seq;
        int kv_begin = 0, kv_end = 0;
        ad::compute_split_range(seq_len, sp, kSplitKv, kv_begin, kv_end);

        float m_max = -1e30f;
        float l_sum = 0.0f;
        esimd::simd<float, kHalfDim> o0 = 0.0f;
        esimd::simd<float, kHalfDim> o1 = 0.0f;
        if (kv_begin < kv_end) {
          detail::load_q_and_accum_range<kKvQuant>(
              static_cast<const sycl::half*>(p.q_rot), tok, head, p.q_dim, p.inv_sqrt_d, p.k_pages,
              static_cast<const sycl::half*>(p.k_scales), p.v_pages,
              static_cast<const sycl::half*>(p.v_scales), p.page_table, p.n_kv_heads, kvh, kv_begin,
              kv_end, m_max, l_sum, o0, o1);
        }

        auto* scratch = static_cast<float*>(p.attn_out);
        const size_t ml_stride =
            static_cast<size_t>(p.m) * static_cast<size_t>(p.n_heads) * kSplitKv;
        const size_t base_ml = (static_cast<size_t>(tok) * p.n_heads + head) * kSplitKv + sp;
        scratch[base_ml] = m_max;
        scratch[ml_stride + base_ml] = l_sum;
        float* o_dst = scratch + 2u * ml_stride + base_ml * kHeadDim;
        esimd::block_store<float, kHalfDim>(o_dst, o0, xedeek::esimd_lsc::kStoreStream64);
        esimd::block_store<float, kHalfDim>(o_dst + kHalfDim, o1,
                                            xedeek::esimd_lsc::kStoreStream64);
      });
}

inline sycl::event launch_gqa_decode_128_split_s2(sycl::queue& q, const float* split_scratch,
                                                  sycl::half* attn_out, int m, int n_heads) {
  constexpr int kSplitKv = 32;
  constexpr int kHeadDim = 128;
  constexpr int kLocal = 8;
  constexpr int kChunkD = 8;
  const size_t num_wgs = static_cast<size_t>(m) * static_cast<size_t>(n_heads) * 2u;

  return q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(num_wgs * kLocal), sycl::range<1>(kLocal)),
      [split_scratch, attn_out, m, n_heads](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const int wg = static_cast<int>(item.get_group(0));
        const int lid = static_cast<int>(item.get_local_id(0));
        const int half_id = wg & 1;
        const int th = wg >> 1;
        const int tok = th / n_heads;
        const int head = th % n_heads;
        const int d_off = half_id * 64 + lid * kChunkD;
        const esimd::simd<float, kChunkD> acc =
            ad::gqa_split_s2_reduce<kSplitKv, kHeadDim, kChunkD>(split_scratch, tok, head, m,
                                                                 n_heads, d_off);
        const size_t dst = (static_cast<size_t>(tok) * n_heads + head) * kHeadDim + d_off;
        esimd::block_store<sycl::half, kChunkD>(attn_out + dst,
                                                esimd::simd<sycl::half, kChunkD>(acc),
                                                xedeek::esimd_lsc::kStoreStream16);
      });
}

// Pluggable FlashAttention-2 Cooperative SLM-Tiled XMX DPAS Prefill backend
// reading Q8_0, Q4_0, or K8V4 Paged KV directly (0 extra VRAM scratch, 0 GRF spills):
namespace detail {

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

template <KvQuantMode kKvQuant>
static sycl::event xmx_prefill_forward_impl(sycl::queue& q, ::xedeek::GqaXmxPrefill128Params prm) {
  constexpr bool kKIsQ4 = (kKvQuant == KvQuantMode::kQ4_0);
  constexpr bool kVIsQ4 = (kKvQuant != KvQuantMode::kQ8_0);
  constexpr int kHeadDim = 128;
  constexpr int kPageTokens = 64;
  constexpr int kWgThreads = 16;
  constexpr int kMQ = 4;
  constexpr int kBM = kWgThreads * kMQ;  // 64 queries/WG
  constexpr int kBN = 32;                // 32 KV tokens/tile (half page)

  static constexpr uint32_t kQSlmOff = 0u;
  static constexpr uint32_t kQSlmBytes = kBM * kHeadDim * sizeof(sycl::half);   // 16384B
  static constexpr uint32_t kKsSlmOff = kQSlmOff + kQSlmBytes;                  // 16384B
  static constexpr uint32_t kKsSlmBytes = kBN * sizeof(float);                  // 128B
  static constexpr uint32_t kKvSlmOff = kKsSlmOff + kKsSlmBytes;                // 16512B
  static constexpr uint32_t kKvSlmBytes = kBN * kHeadDim * sizeof(sycl::half);  // 8192B
  static constexpr uint32_t kTotalSlmBytes = kKvSlmOff + kKvSlmBytes;           // 24704B

  const size_t num_wgs = static_cast<size_t>(prm.n_heads) * prm.q_wg_tiles;

  return q.parallel_for(
      esimd_lsc::nd_range_1d(num_wgs, kWgThreads), [prm](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        auto st = ad::prefill_init_wg<kHeadDim, kBM, kMQ, 16, kTotalSlmBytes>(item, prm);
        auto& [lid, head, kvh, wg_m0, wg_max_kv, m_thr, valid_q, k_nb, v_ks, v_p, m_max, l_sum,
               o_tile, p_offs] = st;

        constexpr auto kLoadProps = xedeek::esimd_lsc::kLoadCached64;
        const auto* k_sc_p = static_cast<const sycl::half*>(prm.k_scales);
        const auto* v_sc_p = static_cast<const sycl::half*>(prm.v_scales);
        const uint32_t q_thr_base = kQSlmOff + static_cast<uint32_t>(lid * 8) * 128u;
        const esimd::simd<int32_t, kBN> lanes32(0, 1);

        auto scatter_k_vnni = [&](esimd::simd<sycl::half, 16> ka, esimd::simd<sycl::half, 16> kb,
                                  int dstep) SYCL_ESIMD_FUNCTION {
          ad::scatter_k_vnni_16(ka, kb, p_offs,
                                kKvSlmOff + static_cast<uint32_t>(k_nb * 8 + dstep) * 256u);
        };

        for (int kv0 = 0; kv0 < wg_max_kv; kv0 += kBN) {
          const int pid = prm.page_table[kv0 / kPageTokens];
          const int slot0 = kv0 & (kPageTokens - 1);
          const int my_slot = slot0 + lid * 2;
          const size_t my_sc_off =
              (static_cast<size_t>(pid) * prm.n_kv_heads + kvh) * kPageTokens + my_slot;
          const int t0 = kv0 + lid * 2;
          const int t1 = t0 + 1;

          // Phase 1: Cooperative load of K[32, 128] and pack into VNNI-2 K_slm.
          if constexpr (kKIsQ4) {
            constexpr auto kScaleLoadProps = xedeek::esimd_lsc::kLoadCached32;
            esimd::simd<uint32_t, 32> k_raw = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(prm.k_pages + my_sc_off * 64u), kLoadProps);
            esimd::simd<sycl::half, 16> ks_h =
                esimd::block_load<sycl::half, 16>(k_sc_p + my_sc_off * 8u, kScaleLoadProps);
            auto k_u8 = k_raw.bit_cast_view<uint8_t>();

            esimd::simd<sycl::half, kHeadDim> ka_h =
                (t0 < wg_max_kv) ? dequant_kv_q4_block128<true>(
                                       k_u8.select<64, 1>(0), ks_h.select<8, 1>(0), prm.inv_sqrt_d)
                                 : esimd::simd<sycl::half, kHeadDim>(0);
            esimd::simd<sycl::half, kHeadDim> kb_h =
                (t1 < wg_max_kv) ? dequant_kv_q4_block128<true>(
                                       k_u8.select<64, 1>(64), ks_h.select<8, 1>(8), prm.inv_sqrt_d)
                                 : esimd::simd<sycl::half, kHeadDim>(0);
#pragma unroll
            for (int dstep = 0; dstep < 8; ++dstep) {
              scatter_k_vnni(ka_h.select<16, 1>(dstep * 16), kb_h.select<16, 1>(dstep * 16), dstep);
            }
          } else {
            const size_t my_data_off = my_sc_off * kHeadDim;
            esimd::simd<uint32_t, 64> k_raw = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(prm.k_pages + my_data_off), kLoadProps);
            esimd::simd<float, 2> ks2;
            ks2[0] =
                (t0 < wg_max_kv) ? (static_cast<float>(k_sc_p[my_sc_off]) * prm.inv_sqrt_d) : 0.0f;
            ks2[1] = (t1 < wg_max_kv) ? (static_cast<float>(k_sc_p[my_sc_off + 1]) * prm.inv_sqrt_d)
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
          if (valid_q > 0 && kv0 <= (prm.pos_start + m_thr + valid_q - 1)) {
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
          if constexpr (kVIsQ4) {
            constexpr auto kScaleLoadProps = xedeek::esimd_lsc::kLoadCached32;
            v_raw_q4 = esimd::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(prm.v_pages + my_sc_off * 64u), kLoadProps);
            vs_h_q4 = esimd::block_load<sycl::half, 16>(v_sc_p + my_sc_off * 8u, kScaleLoadProps);
          } else {
            const size_t my_data_off = my_sc_off * kHeadDim;
            v_raw_q8 = esimd::block_load<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(prm.v_pages + my_data_off), kLoadProps);
            vs0 = (t0 < wg_max_kv) ? static_cast<float>(v_sc_p[my_sc_off]) : 0.0f;
            vs1 = (t1 < wg_max_kv) ? static_cast<float>(v_sc_p[my_sc_off + 1]) : 0.0f;
          }

          // Phase 3: Vectorized SIMD32 online softmax + causal mask -> P_h[4, 32].
          esimd::simd<sycl::half, kMQ * 16> p_lo = 0;
          esimd::simd<sycl::half, kMQ * 16> p_hi = 0;
          if (valid_q > 0) {
            esimd::simd<float, kBN> ks_all = 1.0f;
            if constexpr (!kKIsQ4) ks_all = esimd::slm_block_load<float, kBN>(kKsSlmOff);
#pragma unroll
            for (int r = 0; r < kMQ; ++r) {
              const int q_pos = prm.pos_start + m_thr + r;
              if (r < valid_q && kv0 <= q_pos) {
                ad::prefill_softmax_pack32_row<kMQ, 16, !kKIsQ4>(r, s0, s1, s2, s3, ks_all,
                                                                 (kv0 + lanes32) > q_pos, m_max,
                                                                 l_sum, o_tile, p_lo, p_hi);
              }
            }
          }

          esimd::barrier();

          // Unpack V[2*lid, 2*lid+1] into VNNI-2 V_slm.
          esimd::simd<sycl::half, kHeadDim> va_h = 0;
          esimd::simd<sycl::half, kHeadDim> vb_h = 0;
          if constexpr (kVIsQ4) {
            auto v_u8 = v_raw_q4.bit_cast_view<uint8_t>();
            if (t0 < wg_max_kv) {
              va_h = dequant_kv_q4_block128<false>(v_u8.select<64, 1>(0), vs_h_q4.select<8, 1>(0),
                                                   1.0f);
            }
            if (t1 < wg_max_kv) {
              vb_h = dequant_kv_q4_block128<false>(v_u8.select<64, 1>(64), vs_h_q4.select<8, 1>(8),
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
          ad::pack_store_v_vnni_slm<16>(va_h, vb_h, v_half_base);

          esimd::barrier();

          // Phase 4: O[4, 128] += P_h[4, 32] * V_slm[32, 128] via 32x dpas<8,4>.
          if (valid_q > 0 && kv0 <= (prm.pos_start + m_thr + valid_q - 1)) {
            dpas_pv_half128<kMQ>(kKvSlmOff, p_lo, o_tile);
            if (kv0 + 16 < wg_max_kv) {
              dpas_pv_half128<kMQ>(kKvSlmOff + 16u * 256u, p_hi, o_tile);
            }
          }

          esimd::barrier();
        }

        // Final normalization & single 256B coalesced L2-coherent store per query.
        ad::prefill_final_norm_store<kHeadDim, kMQ, 16>(o_tile, m_max, l_sum, false, 0.0f, m_thr,
                                                        valid_q, prm.q_dim, head,
                                                        static_cast<sycl::half*>(prm.attn_out));
      });
}

}  // namespace detail

void anchor_flash_attn_kernels(void (**out)()) {
  anchor_fns(out, &launch_gqa_decode_128_split_s2);
  auto anchor_q = [&](auto kv_tag) {
    constexpr KvQuantMode kKv = decltype(kv_tag)::value;
    anchor_fns(out, &launch_gqa_flash_decoding_slm<1, kKv>, &launch_gqa_flash_decoding_slm<16, kKv>,
               &launch_gqa_group_flash_decoding<2, 8, kKv>,
               &launch_gqa_group_flash_decoding<4, 8, kKv>,
               &launch_gqa_group_flash_decoding<5, 8, kKv>, &launch_gqa_decode_128_split_s1<kKv>,
               &detail::xmx_prefill_forward_impl<kKv>);
  };
  anchor_q(std::integral_constant<KvQuantMode, KvQuantMode::kQ8_0>{});
  anchor_q(std::integral_constant<KvQuantMode, KvQuantMode::kQ4_0>{});
  anchor_q(std::integral_constant<KvQuantMode, KvQuantMode::kK8V4>{});
}

}  // namespace xedeek::kernels
